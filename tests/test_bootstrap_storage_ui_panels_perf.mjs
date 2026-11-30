import test from 'node:test';
import assert from 'node:assert/strict';

import {
  BrowserStorageManager,
  DEFAULT_OPFS_CACHE_DIR,
  encodeBase64,
  decodeBase64,
} from '../web/storage/storage_manager.js';
import {
  validateDataManifest,
  verifyLiveEndpoints,
} from '../web/storage/manifest_verifier.js';
import {
  createCapabilityProbe,
  detectFastBootMilestonesFromLog,
  detectWasm64,
  extractGpuAdapterFromLogLine,
  parseBootUrlOptions,
  parseWebGpuFramePresentedLabel,
  pickFirstBooleanField,
  pickFirstDefinedField,
  sanitizeDiagnosticText,
} from '../web/bootstrap/config_and_urls.js';
import { createWorkerTelemetryRouter } from '../web/bootstrap/worker_telemetry_router.js';
import {
  createAudioAndLifecycleController,
  createAudioRingManager,
  resolveAudioRingPtrFromModule,
} from '../web/bootstrap/audio_and_lifecycle.js';
import {
  createDisplayAndPerfController,
  resolveBootstrapPerfProfile,
} from '../web/bootstrap/display_and_perf.js';
import {
  formatConciseHudStatus,
  sanitizeGpuAdapterLabel,
  sanitizeValidationErrorMessage,
} from '../web/ui/hud_formatters.js';
import {
  applyStructuredTelemetryState,
  buildTelemetrySnapshot,
  createHudPlayabilityState,
  extractBootMilestoneFromText,
  normalizeValidationErrorType,
} from '../web/ui/hud_playability.js';
import {
  GPU_OPCODES,
  SmokeCommandBuilder,
  SmokeSceneController,
  evaluateFramePacing,
  summarizeDrawBatch,
} from '../web/demo/smoke_scene.js';

function createCountingMockIdb({ omitClear = false, blockOpen = false } = {}) {
  const databases = new Map();
  let transactionCount = 0;
  let openCount = 0;
  const openRequests = [];
  const createdTxs = [];

  function schedule(fn) {
    queueMicrotask(fn);
  }

  function makeStore(recordsMap) {
    const store = {
      put(record) {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          recordsMap.set(record.path, {
            ...record,
            data: record.data instanceof Uint8Array ? record.data.slice() : record.data,
          });
          req.result = record.path;
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
      delete(key) {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          recordsMap.delete(key);
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
      getAll() {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          req.result = Array.from(recordsMap.values()).map((r) => ({
            ...r,
            data: r.data instanceof Uint8Array ? r.data.slice() : r.data,
          }));
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
    };
    if (!omitClear) {
      store.clear = () => {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          recordsMap.clear();
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      };
    }
    return store;
  }

  return {
    getTransactionCount: () => transactionCount,
    getOpenCount: () => openCount,
    openRequests,
    createdTxs,
    open(dbName) {
      openCount += 1;
      const req = {
        result: null,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };
      openRequests.push(req);
      schedule(() => {
        if (blockOpen) {
          if (req.onblocked) req.onblocked({ target: req });
          return;
        }
        let entry = databases.get(dbName);
        if (!entry) {
          entry = { stores: new Map() };
          databases.set(dbName, entry);
        }
        const db = {
          name: dbName,
          objectStoreNames: { contains: (name) => entry.stores.has(name) },
          createObjectStore(name) {
            if (!entry.stores.has(name)) {
              entry.stores.set(name, new Map());
            }
            return makeStore(entry.stores.get(name));
          },
          transaction(storeName) {
            transactionCount += 1;
            let scheduledComplete = false;
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore(name) {
                const map = entry.stores.get(name);
                const inner = makeStore(map);
                const wrap = (fn) => (...args) => {
                  const r = fn(...args);
                  if (!scheduledComplete) {
                    scheduledComplete = true;
                    schedule(() => {
                      schedule(() => {
                        if (tx.oncomplete) tx.oncomplete({ target: tx });
                      });
                    });
                  }
                  return r;
                };
                const wrapped = {
                  put: wrap(inner.put),
                  delete: wrap(inner.delete),
                  getAll: wrap(inner.getAll),
                };
                if (inner.clear) wrapped.clear = wrap(inner.clear);
                return wrapped;
              },
            };
            createdTxs.push(tx);
            return tx;
          },
          close() {},
        };
        req.result = db;
        if (req.onupgradeneeded) req.onupgradeneeded({ target: req });
        if (req.onsuccess) req.onsuccess({ target: req });
      });
      return req;
    },
  };
}

function createFakeEventTarget() {
  const listeners = new Map();
  let addCount = 0;
  let removeCount = 0;
  return {
    addEventListener(type, fn) {
      addCount += 1;
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type, fn) {
      removeCount += 1;
      const set = listeners.get(type);
      if (set) set.delete(fn);
    },
    dispatch(type, ev = { type }) {
      const set = listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) {
        fn(ev);
      }
    },
    listenerCount(type) {
      if (type !== undefined) {
        const set = listeners.get(type);
        return set ? set.size : 0;
      }
      let total = 0;
      for (const set of listeners.values()) total += set.size;
      return total;
    },
    get addCount() {
      return addCount;
    },
    get removeCount() {
      return removeCount;
    },
  };
}

test('BrowserStorageManager coalesces concurrent quota polls, caches OPFS root, and tears down cleanly on destroy()', async () => {
  let estimateCalls = 0;
  let persistedCalls = 0;
  let getDirectoryCalls = 0;
  let usage = 128 * 1024 * 1024;
  let releaseEstimate;

  const mockDir = {
    kind: 'directory',
    name: DEFAULT_OPFS_CACHE_DIR,
    async *entries() {},
  };
  const mockRoot = {
    async getDirectoryHandle(name) {
      if (name === DEFAULT_OPFS_CACHE_DIR) return mockDir;
      const err = new Error('not found');
      err.name = 'NotFoundError';
      throw err;
    },
  };

  const storageObj = {
    estimate() {
      estimateCalls += 1;
      return new Promise((resolve) => {
        releaseEstimate = () => resolve({ usage, quota: 1024 * 1024 * 1024 });
      });
    },
    async persisted() {
      persistedCalls += 1;
      return true;
    },
    async getDirectory() {
      getDirectoryCalls += 1;
      return mockRoot;
    },
  };

  const mgr = new BrowserStorageManager({ storageObj });

  // Concurrent quota polls share one in-flight browser IPC round-trip.
  const p1 = mgr.getQuotaEstimate();
  const p2 = mgr.getQuotaEstimate();
  const p3 = mgr.getQuotaEstimate();
  assert.equal(estimateCalls, 1);
  assert.equal(persistedCalls, 1);
  releaseEstimate();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1.usageBytes, usage);
  assert.equal(r2.usageBytes, usage);
  assert.equal(r3.persisted, true);
  // Defensive copy per caller: mutating r1 never corrupts r2.
  r1.usageBytes = 0;
  assert.equal(r2.usageBytes, usage);

  // Subsequent sequential poll queries fresh quota.
  usage = 256 * 1024 * 1024;
  const p4 = mgr.getQuotaEstimate();
  releaseEstimate();
  const r4 = await p4;
  assert.equal(estimateCalls, 2);
  assert.equal(r4.usageBytes, usage);

  // OPFS root handle is cached across repeated inspections.
  await mgr.inspectOpfsCache();
  await mgr.inspectOpfsCache();
  await mgr.inspectOpfsCache();
  assert.equal(getDirectoryCalls, 1);

  // Idempotent destroy() releases cached handle and metadata cleanly.
  mgr.destroy();
  mgr.destroy();
  assert.equal(mgr._cachedOpfsRoot, null);
  assert.equal(mgr._cacheEntries.size, 0);
  assert.equal(mgr.opfsCache, null);
});

test('BrowserStorageManager batches IndexedDB import/clear, handles onblocked, and preserves large Base64 parity', async () => {
  // Large multi-block Base64 round-trip across 24 KiB chunk boundaries.
  for (const len of [0, 1, 2, 3, 24575, 24576, 24577, 80003]) {
    const src = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) {
      src[i] = (i * 131 + 17) & 0xff;
    }
    const b64 = encodeBase64(src);
    assert.deepEqual(decodeBase64(b64), src);
    if (len > 0) {
      assert.deepEqual(decodeBase64(`  ${b64.slice(0, 4)}\n${b64.slice(4)}\t `), src);
    }
  }

  // Batched importUserdataSnapshot uses a single readwrite transaction for 10 files.
  const idb = createCountingMockIdb({ omitClear: true });
  const mgr = new BrowserStorageManager({ indexedDBFactory: idb, storageObj: null });
  const files = [];
  for (let i = 0; i < 10; i += 1) {
    const bytes = new Uint8Array([i, i + 1, i + 2, i + 3]);
    files.push({
      path: `/userdata/slot_${i}.sav`,
      encoding: 'base64',
      dataBase64: encodeBase64(bytes),
      byteLength: bytes.byteLength,
      updatedAt: 1000 + i,
    });
  }

  const imported = await mgr.importUserdataSnapshot({
    format: 'playgta6-userdata-snapshot',
    version: 1,
    files,
  });
  assert.equal(imported.supported, true);
  assert.equal(imported.importedCount, 10);
  assert.equal(idb.getTransactionCount(), 1, 'all 10 puts batched into 1 readwrite transaction');

  // Verify request/tx handlers are detached after transaction settles.
  assert.equal(idb.openRequests[0].onsuccess, null);
  assert.equal(idb.openRequests[0].onerror, null);
  assert.equal(idb.openRequests[0].onblocked, null);
  assert.equal(idb.createdTxs[0].oncomplete, null);

  // Batched clearUserdata fallback (when store.clear is omitted) uses 1 read + 1 clear-probe + 1 batched delete tx (vs 12 unbatched).
  const txBeforeClear = idb.getTransactionCount();
  const cleared = await mgr.clearUserdata();
  assert.equal(cleared.clearedCount, 10);
  assert.equal(cleared.freedBytes, 40);
  assert.equal(idb.getTransactionCount() - txBeforeClear, 3);

  // Blocked IDB open rejects cleanly instead of hanging.
  const blockedIdb = createCountingMockIdb({ blockOpen: true });
  const blockedMgr = new BrowserStorageManager({ indexedDBFactory: blockedIdb, storageObj: null });
  const listed = await blockedMgr.listUserdataFiles();
  assert.equal(listed.supported, false);
  assert.equal(blockedIdb.openRequests[0].onblocked, null);
});

test('manifest_verifier.js fast-path sanitization strictly redacts host & tilde paths and preserves header lookup', async () => {
  const res = validateDataManifest({
    abi_version: 1,
    file_count: 1,
    total_bytes: 4,
    files: [
      { path: 'C:\\Users\\Alice\\gta6\\data.rpf', size: 4 },
      { path: '~/private/keys.bin', size: 4 },
      { path: '/home/bob/game.xvd', size: 4 },
    ],
  });
  assert.equal(res.ok, false);
  const allDiagText = res.schemaDiagnostics.map((d) => `${d.path || ''} ${d.message || ''}`).join(' ');
  assert.ok(!allDiagText.includes('Alice'));
  assert.ok(!allDiagText.includes('keys.bin'));
  assert.ok(!allDiagText.includes('/home/bob'));
  assert.ok(allDiagText.includes('<redacted-path>'));

  // Verify plain-object case-insensitive headers and error path redaction in verifyLiveEndpoints.
  const manifest = {
    abi_version: 1,
    file_count: 1,
    total_bytes: 4,
    files: [{ path: 'common.rpf', size: 4, etag: '"abc123"' }],
  };
  const errLive = await verifyLiveEndpoints({
    manifest,
    dataBase: '/data/',
    fetchImpl: async () => {
      throw new Error('ENOENT reading ~/secret/dir/file.rpf and C:\\Users\\Bob\\dump.bin');
    },
  });
  assert.equal(errLive.ok, false);
  const errJoined = [...errLive.errors, ...(errLive.results[0]?.errors || [])].join(' ');
  assert.ok(!errJoined.includes('secret/dir'));
  assert.ok(!errJoined.includes('Bob'));
  assert.ok(errJoined.includes('<redacted-path>'));

  const live = await verifyLiveEndpoints({
    manifest,
    dataBase: '/data/',
    fetchImpl: async (_url, opts) => {
      if (opts && opts.method === 'HEAD') {
        return {
          ok: true,
          status: 200,
          headers: {
            'Content-Length': '4',
            'Accept-Ranges': 'bytes',
            ETag: '"abc123"',
            'Cross-Origin-Opener-Policy': 'same-origin',
            'Cross-Origin-Embedder-Policy': 'require-corp',
          },
        };
      }
      return {
        ok: true,
        status: 206,
        headers: {
          'Content-Length': '1',
          'Content-Range': 'bytes 0-0/4',
          'Accept-Ranges': 'bytes',
          ETag: '"abc123"',
          'Cross-Origin-Opener-Policy': 'same-origin',
          'Cross-Origin-Embedder-Policy': 'require-corp',
          'Cross-Origin-Resource-Policy': 'same-origin',
        },
        async arrayBuffer() {
          return new Uint8Array([0x52]).buffer;
        },
      };
    },
  });
  assert.deepEqual(live.results[0].errors, []);
  assert.equal(live.ok, true);
  assert.equal(live.probed, 1);
});

test('config_and_urls.js capability probe guards throwing getters, sanitizes host/tilde paths, and fast-paths log parsers', () => {
  // Throwing getters on sandboxed window/navigator never crash capability probe.
  const hostileWin = {};
  Object.defineProperty(hostileWin, 'crossOriginIsolated', {
    get() {
      throw new Error('SecurityError');
    },
  });
  Object.defineProperty(hostileWin, 'AudioContext', {
    get() {
      throw new Error('Blocked');
    },
  });
  const hostileNav = {};
  Object.defineProperty(hostileNav, 'gpu', {
    get() {
      throw new Error('Blocked');
    },
  });
  Object.defineProperty(hostileNav, 'storage', {
    get() {
      throw new Error('Blocked');
    },
  });
  const probe = createCapabilityProbe({ windowObj: hostileWin, navigatorObj: hostileNav });
  const caps = probe();
  assert.equal(caps.crossOriginIsolated, false);
  assert.equal(caps.webgpu, false);
  assert.equal(caps.opfs, false);
  assert.equal(caps.audioWorklet, false);
  assert.equal(typeof caps.wasm64, 'boolean');

  // Native WebAssembly.Memory result is consistent across repeated probes.
  const nativeFirst = detectWasm64(globalThis.WebAssembly);
  const nativeSecond = detectWasm64(globalThis.WebAssembly);
  assert.equal(nativeFirst, nativeSecond);

  // Host path + stack + tilde redaction.
  const sanitized = sanitizeDiagnosticText(
    'Failed loading ~/dev/secret/game.rpf and C:\\Users\\Marc\\dump.bin\n    at boot (file:///C:/Users/Marc/app.js:10:4)'
  );
  assert.ok(!sanitized.includes('secret/game.rpf'));
  assert.ok(!sanitized.includes('Marc'));
  assert.ok(!sanitized.includes('at boot'));

  // Fast-path log parsers parity.
  assert.equal(parseWebGpuFramePresentedLabel('short'), null);
  assert.equal(parseWebGpuFramePresentedLabel('WebGPU frame #42 presented'), 42);
  assert.equal(extractGpuAdapterFromLogLine('ordinary log line without delimiters'), null);
  assert.equal(
    extractGpuAdapterFromLogLine('[wgpu_worker] WebGPU adapter: NVIDIA / Ada'),
    'nvidia / ada'
  );
  assert.deepEqual(detectFastBootMilestonesFromLog('normal shader compile ok'), []);
  assert.deepEqual(detectFastBootMilestonesFromLog('Reached MAIN_MENU state'), ['MAIN_MENU']);
  assert.deepEqual(detectFastBootMilestonesFromLog('ERROR: MAIN_MENU failed'), []);

  // Shared frozen miss sentinel and empty boot URL options.
  assert.equal(pickFirstDefinedField([{}], ['a']), pickFirstDefinedField([{}], ['b']));
  assert.equal(pickFirstBooleanField([{}], ['a']), pickFirstBooleanField([{}], ['b']));
  assert.equal(parseBootUrlOptions(''), parseBootUrlOptions(null));
});

test('bootstrap lifecycle & display controllers are idempotent on re-attach, zero-churn on unchanged bounds, and leak-free on destroy()', async () => {
  const win = createFakeEventTarget();
  const doc = createFakeEventTarget();
  doc.visibilityState = 'visible';
  doc.pointerLockElement = null;
  const canvas = createFakeEventTarget();
  canvas.clientWidth = 1280;
  canvas.clientHeight = 720;
  let resolvePointerLock;
  canvas.requestPointerLock = () =>
    new Promise((resolve) => {
      resolvePointerLock = resolve;
    });

  let getGamepadsCalls = 0;
  let padPressed = false;
  const nav = {
    getGamepads() {
      getGamepadsCalls += 1;
      return [{ connected: true, buttons: [{ pressed: padPressed, value: padPressed ? 1 : 0 }], axes: [0, 0] }];
    },
  };

  let intervalCb = null;
  let clearedIntervals = 0;
  const timers = {
    setInterval(fn) {
      intervalCb = fn;
      return 77;
    },
    clearInterval() {
      clearedIntervals += 1;
      intervalCb = null;
    },
  };

  let unlockCalls = 0;
  const audioEngine = {
    state: 'suspended',
    unlockedOnGesture: false,
    async unlockOnUserGesture() {
      unlockCalls += 1;
      this.state = 'running';
      this.unlockedOnGesture = true;
      return { ok: true, unlocked: true };
    },
  };

  const state = {
    destroyed: false,
    canvas,
    session: null,
    activeWasmHandle: null,
    activeSmokeRunner: null,
    viewportWidth: 1280,
    viewportHeight: 720,
    viewportDpr: 1,
    activeDisplayBounds: null,
    activePerfProfile: null,
    lastSentDisplayBoundsKey: '',
    audioRingTelemetry: { audioRingAttached: false, audioRingAttachAttempts: 0, audioRingLastReason: null },
  };

  const lifecycle = createAudioAndLifecycleController({
    options: {},
    windowObj: win,
    documentObj: doc,
    navigatorObj: nav,
    hud: null,
    inputBridge: null,
    audioEngine,
    hasExplicitAudioEngine: true,
    hasWebAudioSupport: true,
    resolvedSetInterval: timers.setInterval,
    resolvedClearInterval: timers.clearInterval,
    state,
  });

  // Re-attaching lifecycle listeners must not duplicate listeners.
  lifecycle.attachVisibilityAndPointerLockLifecycle();
  const initialWinListeners = win.listenerCount();
  const initialDocListeners = doc.listenerCount();
  const initialCanvasListeners = canvas.listenerCount();
  lifecycle.attachVisibilityAndPointerLockLifecycle();
  assert.equal(win.listenerCount(), initialWinListeners);
  assert.equal(doc.listenerCount(), initialDocListeners);
  assert.equal(canvas.listenerCount(), initialCanvasListeners);

  // Gamepad audio unlock poll calls navigator.getGamepads() ONCE per tick.
  lifecycle.startGamepadAudioUnlockPoll();
  assert.equal(typeof intervalCb, 'function');
  const callsAfterStart = getGamepadsCalls;
  intervalCb();
  assert.equal(getGamepadsCalls - callsAfterStart, 1, 'single getGamepads() call per poll tick');
  assert.equal(unlockCalls, 0);

  // Active button triggers unlock and stops poll.
  padPressed = true;
  intervalCb();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(unlockCalls, 1);
  assert.equal(clearedIntervals, 1);

  // In-flight requestPointerLock settling after destroy() returns destroyed cleanly.
  const lockPromise = lifecycle.requestPointerLock({ unlockAudio: false });
  state.destroyed = true;
  lifecycle.destroy();
  lifecycle.destroy(); // idempotent
  assert.equal(win.listenerCount(), 0);
  assert.equal(doc.listenerCount(), 0);
  assert.equal(canvas.listenerCount(), 0);
  resolvePointerLock();
  const lockResult = await lockPromise;
  assert.equal(lockResult.ok, false);
  assert.equal(lockResult.reason, 'destroyed');

  // AudioRingManager: duplicate attachExternalWorkerListeners() does not leak & destroy() clears module ref.
  const fakeWorker = createFakeEventTarget();
  const ringState = {
    destroyed: false,
    audioRingTelemetry: { audioRingAttached: false, audioRingAttachAttempts: 0, audioRingLastReason: null },
  };
  const ringMgr = createAudioRingManager({
    options: { gpuWorker: fakeWorker, wasmModule: { _playgta6_audio_ring: () => 0x1234 } },
    windowObj: win,
    globalObj: {},
    state: ringState,
    actions: { handleWorkerMessage() {}, ingestAudioRingTelemetry() {} },
  });
  assert.deepEqual(resolveAudioRingPtrFromModule({ _playgta6_audio_ring: () => 0x400 }), {
    hasExport: true,
    ptr: 0x400,
  });
  ringMgr.attachExternalWorkerListeners();
  ringMgr.attachExternalWorkerListeners();
  assert.equal(fakeWorker.listenerCount('message'), 1);
  ringMgr.destroy();
  ringMgr.destroy();
  assert.equal(fakeWorker.listenerCount('message'), 0);

  // DisplayAndPerfController: zero-churn unchanged display bounds & duplicate attachResizeListeners guard.
  const displayWin = createFakeEventTarget();
  displayWin.devicePixelRatio = 1;
  displayWin.screen = { width: 1920, height: 1080 };
  const observers = [];
  displayWin.ResizeObserver = class {
    constructor(cb) {
      this.cb = cb;
      this.disconnected = 0;
      observers.push(this);
    }
    observe() {}
    disconnect() {
      this.disconnected += 1;
    }
  };
  const posted = [];
  const resolved = resolveBootstrapPerfProfile({ windowObj: displayWin });
  const displayState = {
    destroyed: false,
    canvas,
    activeDisplayBounds: resolved.displayBounds,
    activePerfProfile: resolved.perfProfile,
    lastSentDisplayBoundsKey: '',
    activeWasmHandle: { worker: { postMessage: (m) => posted.push(m) }, resize: () => true },
    activeSmokeRunner: null,
    viewportWidth: 1280,
    viewportHeight: 720,
    viewportDpr: 1,
  };
  const displayCtrl = createDisplayAndPerfController({
    options: {},
    windowObj: displayWin,
    navigatorObj: null,
    externalIoWorker: null,
    externalGpuWorker: null,
    maxDevicePixelRatio: 2,
    state: displayState,
  });

  // First sync posts bounds; second unchanged sync does zero worker posts & keeps exact perfProfile reference.
  assert.equal(displayCtrl.syncDisplayBoundsFromWindow(), true);
  assert.equal(posted.length, 1);
  const profileRef = displayState.activePerfProfile;
  assert.equal(displayCtrl.syncDisplayBoundsFromWindow(), false);
  assert.equal(posted.length, 1);
  assert.equal(displayState.activePerfProfile, profileRef);

  // Re-attaching resize listeners disconnects previous observer and keeps exactly 1 window listener.
  displayCtrl.attachResizeListeners();
  displayCtrl.attachResizeListeners();
  assert.equal(displayWin.listenerCount('resize'), 1);
  assert.equal(observers.length, 2);
  assert.equal(observers[0].disconnected, 1);
  assert.equal(observers[1].disconnected, 0);
  displayCtrl.detachResizeListeners();
  displayCtrl.detachResizeListeners();
  assert.equal(displayWin.listenerCount('resize'), 0);
  assert.equal(observers[1].disconnected, 1);
});

test('worker_telemetry_router.js routes 60 Hz perf/audio/loader/log messages cleanly and resets without leaks', () => {
  const perfCalls = [];
  const hudAudioCalls = [];
  const panelPatches = [];
  let nowMs = 1000;
  const state = {
    destroyed: false,
    session: null,
    bootOrchestrator: null,
    wgpuFramesPresented: 0,
    validationErrorCount: 0,
    sawExplicitVisibleFrameGate: false,
    latestIoWorkerStats: null,
    latestRuntimeDiagnostics: null,
    gpuTelemetry: { presentCount: 0, realPackDrawCount: 0, hasVisibleContent: false },
    perfTelemetry: {
      fps30ComplianceRate: null,
      dominantBottleneck: null,
      frameJitterMs: null,
      jsHeapUsedMb: null,
      jsHeapTotalMb: null,
      vramBudgetUtilization: null,
      bindGroupHitRate: null,
      mailboxLanes: null,
    },
    audioTelemetry: { hasReceivedStats: false, outputState: 'unknown', framesDrained: 0, underruns: 0, overruns: 0 },
    audioRingTelemetry: { audioRingAttached: false, audioRingAttachAttempts: 0, audioRingLastReason: null },
    loaderTelemetry: {
      indirectDispatch: 'unknown',
      pthreadSpawnedCount: 0,
      pthreadActiveCount: 0,
      pthreadPeakCount: 0,
      pthreadLoadQueueDepth: 0,
      preferredShaderPackUrl: null,
    },
    fastBootMilestones: { START_SCREEN: null, INTRO_VIDEO: null, MAIN_MENU: null, IN_GAME: null },
  };

  const router = createWorkerTelemetryRouter({
    windowObj: null,
    hud: {
      updatePerfStats: (p) => perfCalls.push(p),
      updateAudioStats: (a) => hudAudioCalls.push(a),
    },
    perfMonitor: null,
    bootTracer: null,
    splashOverlay: null,
    gpuBootPanel: {},
    now: () => nowMs,
    bootStartedAtMs: 0,
    isHudHidden: () => true,
    resolveHudTargets: () => [
      {
        updatePerfStats: (p) => perfCalls.push(p),
        updateAudioStats: (a) => hudAudioCalls.push(a),
      },
    ],
    resolveSanitizedPreferredShaderPackUrl: () => '/shaders/game.wgsl.pack',
    state,
    actions: {
      sampleJsHeapMemory: () => null,
      safeUpdateGpuBootPanel: (patch) => panelPatches.push(patch),
      recordGpuAdapter() {},
      notifyFirstVisibleFrame() {},
      notifyFirstPresent() {},
      notifyAudioRingGuestMilestone() {},
      ingestGpuAdapterFromPayload() {},
      recordRealWasmPerfUpdate() {},
      syncVisibleFrameFromTelemetry() {},
      forwardGpuStatsToObservers() {},
      buildGpuStatsPayload: () => ({}),
      handleGpuTelemetryMessage: () => true,
      handleGpuStatsMessage: () => true,
      handleGpuValidationErrorMessage: () => true,
      handleSplashFramePresentedMessage: () => true,
      reclaimSoftMemory: () => Promise.resolve(),
    },
  });

  // Burst 60 frame-presented messages.
  for (let i = 1; i <= 60; i += 1) {
    nowMs += 16;
    assert.equal(
      router.handleWorkerMessage({
        type: 'frame-presented',
        presentCount: i,
        realPackDrawCount: i * 10,
        fps30ComplianceRate: 0.98,
        dominantBottleneck: 'within_budget',
      }),
      true
    );
  }
  assert.equal(state.wgpuFramesPresented, 60);
  assert.equal(state.gpuTelemetry.realPackDrawCount, 600);
  assert.equal(perfCalls.length, 60);
  assert.equal(panelPatches.length, 60);

  // Audio ring log line fast-path and match path.
  assert.equal(router.ingestAudioRingLogLine('plain log line with no key value'), false);
  assert.equal(router.ingestAudioRingLogLine('[audio] audio_ring_attached=true attempts=3'), true);
  assert.equal(state.audioRingTelemetry.audioRingAttached, true);
  assert.equal(state.audioRingTelemetry.audioRingAttachAttempts, 3);

  // Audio stats message forwarding.
  assert.equal(
    router.handleWorkerMessage({ type: 'audio-stats', outputState: 'running', framesDrained: 960 }),
    true
  );
  assert.equal(hudAudioCalls.length, 1);
  assert.equal(hudAudioCalls[0].framesDrained, 960);

  // Idempotent reset/destroy.
  router.reset();
  router.destroy();
});

test('hud_formatters.js and hud_playability.js sanitize paths, cache stage regexes, and reduce telemetry accurately', () => {
  // Host-path + tilde redaction in HUD validation errors and GPU adapter labels.
  const errMsg = sanitizeValidationErrorMessage(
    'BindGroup failed for ~/private/shader.wgsl at C:\\Users\\Dev\\file.rpf and /var/tmp/dump/a.bin'
  );
  assert.ok(!errMsg.includes('private/shader.wgsl'));
  assert.ok(!errMsg.includes('Dev'));
  assert.ok(!errMsg.includes('/var/tmp/dump'));

  const adapter = sanitizeGpuAdapterLabel('NVIDIA / Ada ~/secret/driver <script>alert(1)</script>');
  assert.equal(adapter, 'nvidia / ada');

  // Cached stage regex in formatConciseHudStatus suppresses duplicate external status cleanly.
  const suppressed = formatConciseHudStatus({
    gpuTelemetry: { realPackDrawCount: 0, fallbackDrawCount: 0 },
    validation: { hasErrors: false },
    bootMode: 'real-wasm64',
    bootStage: 'MAIN_MENU',
    lastExternalHudStatus: 'Reached main_menu cleanly',
  });
  assert.equal(suppressed, null);
  const emitted = formatConciseHudStatus({
    gpuTelemetry: { realPackDrawCount: 0, fallbackDrawCount: 0 },
    validation: { hasErrors: false },
    bootMode: 'real-wasm64',
    bootStage: 'MAIN_MENU',
    lastExternalHudStatus: 'Booting',
  });
  assert.deepEqual(emitted, { text: 'Boot 100%: MAIN_MENU', level: 'ok' });

  // Fast-path milestone extraction without '_' skips regexes safely.
  assert.equal(extractBootMilestoneFromText('Frame presented cleanly without underscore'), null);
  assert.deepEqual(extractBootMilestoneFromText('Reached IN_GAME after MAIN_MENU'), {
    stage: 'IN_GAME',
    progressPct: 100,
  });

  // Validation error type classification without array allocation.
  assert.equal(normalizeValidationErrorType({ error: { name: 'GPUOutOfMemoryError' } }), 'out-of-memory');
  assert.equal(normalizeValidationErrorType({ type: 'internal' }), 'internal');
  assert.equal(normalizeValidationErrorType({}), 'validation');

  // Structured telemetry reducer parity across all sections.
  const hudState = createHudPlayabilityState({ now: () => 5000, bootMode: 'real-wasm64' });
  const changed = applyStructuredTelemetryState(hudState, {
    gpu: { realPackDrawCount: 42, presentCount: 12, swapchainFormat: 'bgra8unorm' },
    audio: { outputState: 'running', framesDrained: 48000, guestRingAttached: true },
    pthread: { pthreadActiveCount: 8, pthreadPeakCount: 12, indirectDispatch: 'shard' },
    frameBudget: { fps30ComplianceRate: 0.96, dominantBottleneck: 'within_budget' },
    memory: { jsHeapUsedMb: 128, liveBufferBytes: 1024, liveTextureBytes: 2048 },
    io: { mailboxLanes: 8, activeMailboxLanes: 4, rangeCacheHitRatePct: 92.5 },
    opfs: { opfsHits: 9, opfsMisses: 1, bytesFromOpfs: 4096 },
  });
  assert.equal(changed, true);
  const snap = buildTelemetrySnapshot(hudState);
  assert.equal(snap.gpu.realPackDrawCount, 42);
  assert.equal(snap.audio.outputState, 'active');
  assert.equal(snap.pthread.indirectDispatch, 'shard');
  assert.equal(snap.memory.totalLiveGpuBytes, 3072);
  assert.equal(snap.io.mailboxLanes, 8);
  assert.equal(snap.opfs.opfsHitRatePct, 90);
});

test('smoke_scene.js growable SmokeCommandBuilder and SmokeSceneController reuse scratch cleanly across 120 frames', () => {
  // Verify growable builder produces exact packets across capacity doubling (> 16 KiB).
  const builder = new SmokeCommandBuilder(64);
  const bigPayload = new Uint8Array(20000);
  bigPayload[0] = 0xaa;
  bigPayload[19999] = 0x55;
  builder.beginFrame().writeBuffer(5, 0, bigPayload).drawIndexed(6, 1, 0, 0, 0).present();
  const encoded = builder.finish();
  const summary = summarizeDrawBatch(encoded);
  assert.equal(summary.truncated, false);
  assert.equal(summary.packetCount, 4);
  assert.equal(summary.beginFrameCount, 1);
  assert.equal(summary.drawIndexedCount, 1);
  assert.equal(summary.presentCount, 1);
  assert.equal(summary.opcodeCounts.WRITE_BUFFER, 1);

  // SmokeSceneController reuses internal builder across 120 frames while returning independent buffers.
  const ctrl = new SmokeSceneController({ textureSize: 16 });
  const initBytes = ctrl.buildInitCommandBuffer();
  assert.equal(summarizeDrawBatch(initBytes).truncated, false);

  const frame0 = ctrl.buildFrameCommandBuffer(0, 0.0, { rightTrigger: 0.25 });
  const frame0Copy = frame0.slice();
  let lastBytes = frame0;
  for (let i = 1; i < 120; i += 1) {
    lastBytes = ctrl.buildFrameCommandBuffer(i, i / 60, { leftStickX: 0.5, rightTrigger: 0.5 });
  }
  // Frame 0 buffer was NOT mutated by subsequent frame builds.
  assert.deepEqual(frame0, frame0Copy);
  assert.equal(ctrl.frameCount, 120);
  const lastSummary = summarizeDrawBatch(lastBytes);
  assert.equal(lastSummary.hasRenderWork, true);
  assert.equal(lastSummary.truncated, false);

  // In-place sort in evaluateFramePacing preserves exact percentile math.
  const pacing = evaluateFramePacing([16, 33, 12, 20, 40, 18, 16, 16, 16, 16]);
  assert.equal(pacing.sampleCount, 10);
  assert.equal(pacing.minMs, 12);
  assert.equal(pacing.maxMs, 40);
  assert.equal(pacing.overBudgetCount, 1);

  ctrl.destroy();
  ctrl.destroy();
  assert.equal(ctrl.initialized, false);
  assert.equal(ctrl.getLastBatchSummary(), null);
});
