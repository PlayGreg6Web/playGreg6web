import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createWorkerTelemetryRouter } from '../web/bootstrap/worker_telemetry_router.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const LOADER_PATH = path.join(repoRoot, 'web/loader.js');

// Minimal valid WebAssembly module (magic + version) for shared-module tests.
const MINIMAL_WASM_BYTES = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

function createRouterHarness() {
  const hudUpdates = [];
  const state = {
    destroyed: false,
    session: null,
    bootOrchestrator: null,
    wgpuFramesPresented: 0,
    validationErrorCount: 0,
    sawExplicitVisibleFrameGate: false,
    latestIoWorkerStats: null,
    latestRuntimeDiagnostics: null,
    gpuTelemetry: {
      presentCount: 0,
      realPackDrawCount: 0,
      hasVisibleContent: false,
      lastSampledMaxLuma: null,
      suppressedBlackFrames: 0,
      swapchainProbeErrorCount: 0,
    },
    perfTelemetry: {
      fps30ComplianceRate: null,
      dominantBottleneck: null,
      frameJitterMs: null,
      jsHeapUsedMb: null,
      jsHeapUsedBytes: null,
      jsHeapTotalMb: null,
      vramBudgetUtilization: null,
      bindGroupHitRate: null,
      mailboxLanes: null,
    },
    audioTelemetry: {
      hasReceivedStats: false,
      outputState: 'idle',
      framesDrained: 0,
      underruns: 0,
      overruns: 0,
    },
    audioRingTelemetry: {
      audioRingAttached: false,
      audioRingAttachAttempts: 0,
      audioRingLastReason: null,
    },
    loaderTelemetry: {
      indirectDispatch: 'unknown',
      pthreadSpawnedCount: 0,
      pthreadActiveCount: 0,
      pthreadPeakCount: 0,
      pthreadLoadQueueDepth: 0,
      preferredShaderPackUrl: null,
    },
    fastBootMilestones: {
      START_SCREEN: null,
      INTRO_VIDEO: null,
      MAIN_MENU: null,
      IN_GAME: null,
    },
  };
  const hud = {
    updateLoaderStats(payload) {
      hudUpdates.push(payload);
    },
  };
  const router = createWorkerTelemetryRouter({
    windowObj: {},
    hud,
    perfMonitor: null,
    bootTracer: null,
    splashOverlay: null,
    gpuBootPanel: null,
    now: () => 0,
    bootStartedAtMs: 0,
    isHudHidden: () => false,
    resolveHudTargets: () => [hud],
    resolveSanitizedPreferredShaderPackUrl: () => state.loaderTelemetry.preferredShaderPackUrl,
    state,
    actions: {
      sampleJsHeapMemory: () => null,
      safeUpdateGpuBootPanel: () => {},
      notifyAudioRingGuestMilestone: () => {},
      recordGpuAdapter: () => {},
      notifyFirstPresent: () => {},
      notifyFirstVisibleFrame: () => {},
      handleGpuTelemetryMessage: () => true,
      handleGpuStatsMessage: () => true,
      handleGpuValidationErrorMessage: () => true,
      handleSplashFramePresentedMessage: () => true,
      ingestGpuAdapterFromPayload: () => {},
      recordRealWasmPerfUpdate: () => {},
      syncVisibleFrameFromTelemetry: () => {},
      forwardGpuStatsToObservers: () => {},
      buildGpuStatsPayload: () => ({}),
      reclaimSoftMemory: () => {},
    },
  });
  return { router, state, hudUpdates };
}

function createLoaderWorkerHarness({ onMainMessage = null, fetchImpl = null, runtimeBootHook = null } = {}) {
  const mainMessages = [];
  const progressMessages = [];
  const consoleLogs = [];
  const spawnedWorkers = [];
  let nowMs = 10_000;
  let nextTimerId = 1;
  const timers = new Map();

  class FakeDate {
    static now() {
      return nowMs;
    }
  }

  function fakeSetTimeout(fn, delay = 0) {
    const id = nextTimerId++;
    const handle = {
      id,
      fn,
      runAt: nowMs + Math.max(0, Number(delay) || 0),
      unreffed: false,
      unref() {
        this.unreffed = true;
      },
    };
    timers.set(id, handle);
    return handle;
  }

  function fakeClearTimeout(handle) {
    if (handle && typeof handle === 'object' && handle.id !== undefined) {
      timers.delete(handle.id);
    } else {
      timers.delete(handle);
    }
  }

  function advanceTime(ms) {
    nowMs += ms;
    const due = [];
    for (const [id, entry] of timers.entries()) {
      if (entry.runAt <= nowMs) {
        due.push(entry);
        timers.delete(id);
      }
    }
    due.sort((a, b) => a.runAt - b.runAt);
    for (const entry of due) {
      entry.fn();
    }
  }

  class MockBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
    }
    postMessage(msg) {
      if (this.name === 'game-progress') {
        progressMessages.push(msg);
      }
    }
    close() {}
  }

  class MockWorker {
    constructor(url, opts) {
      this.url = url;
      this.opts = opts || {};
      this.name = this.opts.name || '';
      this.onmessage = null;
      this.onerror = null;
      this.listeners = { message: [], error: [] };
      this.received = [];
      this.terminated = false;
      spawnedWorkers.push(this);
    }
    addEventListener(type, fn) {
      if (!this.listeners[type]) this.listeners[type] = [];
      this.listeners[type].push(fn);
    }
    removeEventListener(type, fn) {
      const list = this.listeners[type];
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    }
    postMessage(msg, transfer) {
      this.received.push({ msg, transfer });
    }
    emitMessage(data) {
      const ev = { data };
      for (const fn of (this.listeners.message || []).slice()) {
        fn.call(this, ev);
      }
      if (typeof this.onmessage === 'function') {
        this.onmessage(ev);
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  const workerSelf = {
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    Worker: MockWorker,
    BroadcastChannel: MockBroadcastChannel,
    WebAssembly,
    Response,
    fetch:
      fetchImpl ||
      (async () => ({
        ok: false,
        status: 404,
      })),
    onmessage: null,
    postMessage(msg) {
      mainMessages.push(msg);
      if (typeof onMainMessage === 'function') {
        onMainMessage(msg);
      }
    },
  };

  const sandbox = {
    self: workerSelf,
    globalThis: null,
    console: {
      log: (...args) => consoleLogs.push(args.join(' ')),
      warn: () => {},
      error: () => {},
    },
    Worker: MockWorker,
    BroadcastChannel: MockBroadcastChannel,
    indexedDB: null,
    Uint8Array,
    Int32Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    BigInt,
    TextEncoder,
    TextDecoder,
    URL,
    URLSearchParams,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    Reflect,
    Proxy,
    Symbol,
    WebAssembly,
    Response,
    Date: FakeDate,
    setTimeout: fakeSetTimeout,
    clearTimeout: fakeClearTimeout,
    setInterval: () => ({ unref() {} }),
    clearInterval: () => {},
    fetch: (...args) => workerSelf.fetch(...args),
    importScripts(scriptPath) {
      if (scriptPath === './dist/runtime.js' && typeof runtimeBootHook === 'function') {
        runtimeBootHook(sandbox, workerSelf);
        return;
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), context, { filename: resolved });
    },
  };
  sandbox.globalThis = sandbox;
  const context = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), context, { filename: LOADER_PATH });

  return {
    sandbox,
    workerSelf,
    api: sandbox.PlayGta6Loader,
    mainMessages,
    progressMessages,
    consoleLogs,
    spawnedWorkers,
    timers,
    advanceTime,
    getNow: () => nowMs,
  };
}

test('live coordinatorPthreadPool telemetry pushes rate-limited pthread-stats to main thread / worker_telemetry_router without request polling', async () => {
  const { router, state, hudUpdates } = createRouterHarness();
  const h = createLoaderWorkerHarness({
    onMainMessage: (msg) => router.handleWorkerMessage(msg),
  });

  // Boot coordinator with 4 MiB preloaded wasmBinary + 1 precompiled shared module and maxConcurrentPthreadLoads=4.
  const sharedMod = await WebAssembly.compile(MINIMAL_WASM_BYTES);
  const preloadedBinary = new Uint8Array(4 * 1024 * 1024);
  h.workerSelf.onmessage({
    data: {
      canvas: { width: 1280, height: 720 },
      maxConcurrentPthreadLoads: 4,
      wasmBinary: preloadedBinary,
      sharedModules: [{ name: 'guest_part_0.wasm', module: sharedMod }],
    },
  });

  // Zero spurious pthread-stats before any pthread spawns.
  const initialPthreadMsgs = h.mainMessages.filter((m) => m && m.type === 'pthread-stats');
  assert.equal(initialPthreadMsgs.length, 0, 'no pthread-stats should emit while pool is idle');

  // Spawn 12 em-pthread workers in a tight burst and dispatch Emscripten 7.0.1 numeric CMD_LOAD=1.
  const pthreads = [];
  for (let i = 0; i < 12; i += 1) {
    const w = new h.workerSelf.Worker('./dist/runtime.js', { name: 'em-pthread' });
    w.postMessage({ cmd: 1, wasmModule: sharedMod });
    pthreads.push(w);
  }

  // Leading-edge emit fired immediately, while the remaining burst was rate-limited / coalesced.
  const burstMsgs = h.mainMessages.filter((m) => m && m.type === 'pthread-stats');
  assert.equal(burstMsgs.length, 1, 'tight 12-pthread spawn burst must coalesce to 1 leading emit');
  assert.equal(burstMsgs[0].pthreadSpawnedCount, 1);
  assert.equal(h.timers.size, 1, 'trailing coalesce timer must be scheduled');

  // Advance clock by 100ms -> trailing coalesce timer delivers full live queue depth & active counts.
  h.advanceTime(100);
  const afterCoalesceMsgs = h.mainMessages.filter((m) => m && m.type === 'pthread-stats');
  assert.equal(afterCoalesceMsgs.length, 2, 'trailing timer emits coalesced snapshot');
  const mid = afterCoalesceMsgs[1];
  assert.equal(mid.pthreadSpawnedCount, 12);
  assert.equal(mid.pthreadActiveCount, 12);
  assert.equal(mid.pthreadPeakCount, 12);
  assert.equal(mid.pthreadLoadQueueDepth, 8, '4 loading + 8 queued when cap=4');
  assert.equal(mid.pthreadLoadedCount, 0);
  assert.ok(mid.sharedHits >= 4, `expected sharedHits >= 4 from delivered shared modules, got ${mid.sharedHits}`);
  assert.equal(mid.sharedMisses, 0);

  // Verify worker_telemetry_router ingested the live values into boot_state.loader without any poll!
  assert.equal(state.loaderTelemetry.pthreadSpawnedCount, 12);
  assert.equal(state.loaderTelemetry.pthreadActiveCount, 12);
  assert.equal(state.loaderTelemetry.pthreadPeakCount, 12);
  assert.equal(state.loaderTelemetry.pthreadLoadQueueDepth, 8);
  assert.ok(hudUpdates.length >= 2, 'HUD loader hooks receive live pthread updates');

  // Unchanged call must be a zero-alloc no-op returning false with no extra postMessage.
  const countBeforeNoop = h.mainMessages.length;
  assert.equal(h.api.emitPthreadTelemetry(false), false);
  assert.equal(h.mainMessages.length, countBeforeNoop, 'unchanged telemetry must not emit');

  // Complete all 12 pthreads with Emscripten 7.0.1 numeric CMD_LOADED=3 -> triggers onInitialPthreadsHydrated.
  h.advanceTime(25); // still inside 100ms rate-limit window to prove hydration forces immediate flush!
  for (const w of pthreads) {
    w.emitMessage({ cmd: 3 });
  }

  const hydratedMsgs = h.mainMessages.filter((m) => m && m.type === 'pthread-stats');
  const hydrated = hydratedMsgs[hydratedMsgs.length - 1];
  assert.equal(hydrated.initialPthreadsHydrated, true, 'hydration must force an immediate pthread-stats push');
  assert.equal(hydrated.pthreadSpawnedCount, 12);
  assert.equal(hydrated.pthreadActiveCount, 12);
  assert.equal(hydrated.pthreadPeakCount, 12);
  assert.equal(hydrated.pthreadLoadQueueDepth, 0);
  assert.equal(hydrated.pthreadLoadedCount, 12);
  assert.equal(hydrated.sharedHits, 12, '12 pthreads x 1 shared module delivered');
  assert.ok(
    hydrated.wireBytesReleased >= 4 * 1024 * 1024,
    `expected >= 4 MiB released wire bytes, got ${hydrated.wireBytesReleased}`,
  );
  assert.equal(hydrated.releasedWireBytesTotal, hydrated.wireBytesReleased);
  assert.equal(hydrated.retainedWireBytesEstimate, 0);
  assert.equal(h.timers.size, 0, 'forced hydration emit clears pending trailing timer');

  // Verify boot_state / worker_telemetry_router now reflects drained queue depth = 0.
  assert.equal(state.loaderTelemetry.pthreadSpawnedCount, 12);
  assert.equal(state.loaderTelemetry.pthreadActiveCount, 12);
  assert.equal(state.loaderTelemetry.pthreadPeakCount, 12);
  assert.equal(state.loaderTelemetry.pthreadLoadQueueDepth, 0);

  // Verify exactly ONE concise once-per-boot HUD + console log line reporting MiB released.
  const hudHydrationLines = h.progressMessages.filter(
    (m) => m && typeof m.label === 'string' && m.label.includes('Initial pthreads hydrated'),
  );
  const consoleHydrationLines = h.consoleLogs.filter((l) => l.includes('Initial pthreads hydrated'));
  assert.equal(hudHydrationLines.length, 1, 'HUD hydration log must emit exactly once per boot');
  assert.equal(consoleHydrationLines.length, 1, 'console hydration log must emit exactly once per boot');
  assert.match(hudHydrationLines[0].label, /\(12\): released 4\.00 MiB preloaded wire bytes/);

  // Terminate 2 pthreads after rate-limit window -> active drops to 10 while peak remains 12.
  h.advanceTime(120);
  pthreads[0].terminate();
  h.advanceTime(120);
  pthreads[1].terminate();
  assert.equal(state.loaderTelemetry.pthreadActiveCount, 10);
  assert.equal(state.loaderTelemetry.pthreadPeakCount, 12);

  // Teardown clears timers and resets counters cleanly.
  h.workerSelf.onmessage({ data: { type: 'teardown' } });
  assert.equal(h.timers.size, 0);
  assert.equal(h.api.getPthreadTelemetry().sharedMisses, 0);
});

test('coordinator shared-module guard tracks live sharedHits and sharedMisses into getPthreadTelemetry, getLoaderStatus, and pthread-stats', async () => {
  const sharedMod = await WebAssembly.compile(MINIMAL_WASM_BYTES);
  const { router } = createRouterHarness();
  let capturedRuntimeMod = null;

  const h = createLoaderWorkerHarness({
    onMainMessage: (msg) => router.handleWorkerMessage(msg),
    fetchImpl: async (url) => {
      if (String(url).includes('runtime.js')) {
        return { ok: true, status: 200 };
      }
      return {
        ok: true,
        status: 200,
        url: String(url),
        arrayBuffer: async () => MINIMAL_WASM_BYTES.buffer.slice(0),
      };
    },
    runtimeBootHook: (_sandbox, workerSelf) => {
      workerSelf.createRuntimeModule = async () => {
        capturedRuntimeMod = { ready: true };
        return capturedRuntimeMod;
      };
    },
  });

  h.workerSelf.onmessage({
    data: {
      canvas: { width: 1280, height: 720 },
      sharedModules: [{ name: 'guest_part_0.wasm', module: sharedMod }],
    },
  });

  // Mark io_worker, wgpu_worker, and audio_worker ready so tryBootWasmRuntime installs the shared-module guard.
  const subWorkers = h.spawnedWorkers.slice(0, 3);
  assert.equal(subWorkers.length, 3);
  for (const w of subWorkers) {
    w.emitMessage({ ready: true });
  }
  // Wait for async tryBootWasmRuntime microtasks to finish installing guard + runtime.
  for (let i = 0; i < 10 && !capturedRuntimeMod; i += 1) {
    await new Promise((r) => setImmediate(r));
  }
  assert.ok(capturedRuntimeMod, 'mock runtime module should boot');

  // Trigger 1 coordinator shared-module hit (guest_part_0.wasm) and 1 miss (guest_part_99.wasm).
  await h.sandbox.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
  h.advanceTime(120);
  await h.sandbox.fetch('http://127.0.0.1:8080/dist/guest_part_99.wasm');

  const pt = h.api.getPthreadTelemetry();
  const status = h.api.getLoaderStatus();
  assert.equal(pt.sharedHits, 1);
  assert.equal(pt.sharedMisses, 1);
  assert.equal(status.sharedHits, 1);
  assert.equal(status.sharedMisses, 1);

  const statsMsgs = h.mainMessages.filter((m) => m && m.type === 'pthread-stats');
  assert.ok(statsMsgs.length >= 2, 'hit and miss transitions must push pthread-stats');
  const latest = statsMsgs[statsMsgs.length - 1];
  assert.equal(latest.sharedHits, 1);
  assert.equal(latest.sharedMisses, 1);

  h.workerSelf.onmessage({ data: { type: 'teardown' } });
});
