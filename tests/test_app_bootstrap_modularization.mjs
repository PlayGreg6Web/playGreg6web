// Unit and parity tests for the modularization of web/app_bootstrap.js into
// cohesive single-purpose ES submodules under web/bootstrap/ (Issue #2320).

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import * as appBootstrap from '../web/app_bootstrap.js';
import * as configAndUrls from '../web/bootstrap/config_and_urls.js';
import * as displayAndPerf from '../web/bootstrap/display_and_perf.js';
import * as gpuTelemetryMod from '../web/bootstrap/gpu_telemetry.js';
import * as workerTelemetryRouterMod from '../web/bootstrap/worker_telemetry_router.js';
import * as diagnosticsSnapshotsMod from '../web/bootstrap/diagnostics_snapshots.js';
import * as audioAndLifecycleMod from '../web/bootstrap/audio_and_lifecycle.js';
import * as runtimeLaunchersMod from '../web/bootstrap/runtime_launchers.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

function createMockEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) {
        listeners.set(type, new Set());
      }
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (set) {
        set.delete(fn);
      }
    },
    dispatchEvent(ev) {
      const set = listeners.get(ev.type);
      if (set) {
        for (const fn of [...set]) {
          fn(ev);
        }
      }
      return true;
    },
    listenerCount(type) {
      return listeners.has(type) ? listeners.get(type).size : 0;
    },
  };
}

function createMemoryStorage() {
  const store = new Map();
  return {
    getItem(k) {
      return store.has(k) ? store.get(k) : null;
    },
    setItem(k, v) {
      store.set(k, String(v));
    },
    removeItem(k) {
      store.delete(k);
    },
    clear() {
      store.clear();
    },
  };
}

test('all web/bootstrap/*.js submodules import cleanly in Node ESM with expected factory/helper exports', () => {
  assert.equal(typeof configAndUrls.parseBootUrlOptions, 'function');
  assert.equal(typeof configAndUrls.shouldRelaunchGuest, 'function');
  assert.equal(typeof configAndUrls.resetGuestRelaunchCount, 'function');
  assert.equal(typeof configAndUrls.detectWasm64, 'function');
  assert.equal(typeof configAndUrls.createCapabilityProbe, 'function');

  assert.equal(typeof displayAndPerf.resolveDisplayBounds, 'function');
  assert.equal(typeof displayAndPerf.resolveBootstrapPerfProfile, 'function');
  assert.equal(typeof displayAndPerf.buildWorkerPerfInitPayloads, 'function');
  assert.equal(typeof displayAndPerf.createDisplayAndPerfController, 'function');

  assert.equal(typeof gpuTelemetryMod.createGpuTelemetryController, 'function');

  assert.equal(typeof workerTelemetryRouterMod.createWorkerTelemetryRouter, 'function');
  assert.equal(typeof workerTelemetryRouterMod.looksLikeAudioStatsPayload, 'function');

  assert.equal(typeof diagnosticsSnapshotsMod.createDiagnosticsSnapshotsController, 'function');

  assert.equal(typeof audioAndLifecycleMod.resolveAudioRingPtrFromModule, 'function');
  assert.equal(typeof audioAndLifecycleMod.createAudioRingManager, 'function');
  assert.equal(typeof audioAndLifecycleMod.createAudioAndLifecycleController, 'function');

  assert.equal(typeof runtimeLaunchersMod.createSplashOverlayAdapter, 'function');
  assert.equal(typeof runtimeLaunchersMod.PlayGta6AppHandle, 'function');
  assert.equal(typeof runtimeLaunchersMod.createRuntimeLaunchers, 'function');
});

test('web/app_bootstrap.js preserves all 33 exports with exact === reference identity to web/bootstrap/* submodules', () => {
  const expectedExports = [
    'DEFAULT_CANVAS_FORMAT',
    'DEFAULT_DUMP_ENDPOINT',
    'DEFAULT_LOADER_URL',
    'DEFAULT_MAX_VALIDATION_ERRORS',
    'DEFAULT_SHADER_PACK_URL',
    'DEFAULT_SPLASH_FADE_OUT_MS',
    'DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES',
    'DEFAULT_STREAM_SHADERS_THRESHOLD_MB',
    'DEFAULT_VIEWPORT_HEIGHT',
    'DEFAULT_VIEWPORT_WIDTH',
    'GUEST_RELAUNCH_MESSAGE_TYPE',
    'MAX_GUEST_RELAUNCHES',
    'MAX_STREAM_THRESHOLD_BYTES',
    'MAX_STREAM_THRESHOLD_MB',
    'MIN_STREAM_THRESHOLD_BYTES',
    'PlayGta6AppHandle',
    'bootstrapPlayGta6App',
    'buildWorkerPerfInitPayloads',
    'default',
    'detectWasm64',
    'extractBootAssetUrls',
    'extractGpuAdapterFromLogLine',
    'parseBcpackTablesOption',
    'parseBcpackTablesQuery',
    'parseBootUrlOptions',
    'parseSplashHoldQuery',
    'parseWebGpuFramePresentedLabel',
    'resetGuestRelaunchCount',
    'resolveBootstrapPerfProfile',
    'resolveDefaultGameBase',
    'resolveDisplayBounds',
    'sanitizeInputScriptPreset',
    'sanitizeSideModuleUrls',
    'shouldLogWebGpuPresentedFrame',
    'shouldRelaunchGuest',
  ];

  assert.deepEqual(Object.keys(appBootstrap).sort(), expectedExports);
  assert.strictEqual(appBootstrap.default, appBootstrap.bootstrapPlayGta6App);

  const configExports = [
    'DEFAULT_CANVAS_FORMAT',
    'DEFAULT_DUMP_ENDPOINT',
    'DEFAULT_LOADER_URL',
    'DEFAULT_MAX_VALIDATION_ERRORS',
    'DEFAULT_SHADER_PACK_URL',
    'DEFAULT_SPLASH_FADE_OUT_MS',
    'DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES',
    'DEFAULT_STREAM_SHADERS_THRESHOLD_MB',
    'DEFAULT_VIEWPORT_HEIGHT',
    'DEFAULT_VIEWPORT_WIDTH',
    'GUEST_RELAUNCH_MESSAGE_TYPE',
    'MAX_GUEST_RELAUNCHES',
    'MAX_STREAM_THRESHOLD_BYTES',
    'MAX_STREAM_THRESHOLD_MB',
    'MIN_STREAM_THRESHOLD_BYTES',
    'detectWasm64',
    'extractBootAssetUrls',
    'extractGpuAdapterFromLogLine',
    'parseBcpackTablesOption',
    'parseBcpackTablesQuery',
    'parseBootUrlOptions',
    'parseSplashHoldQuery',
    'parseWebGpuFramePresentedLabel',
    'resetGuestRelaunchCount',
    'resolveDefaultGameBase',
    'sanitizeInputScriptPreset',
    'sanitizeSideModuleUrls',
    'shouldLogWebGpuPresentedFrame',
    'shouldRelaunchGuest',
  ];
  for (const name of configExports) {
    assert.strictEqual(
      appBootstrap[name],
      configAndUrls[name],
      `export ${name} must have === identity with web/bootstrap/config_and_urls.js`
    );
  }

  const displayPerfExports = [
    'resolveDisplayBounds',
    'resolveBootstrapPerfProfile',
    'buildWorkerPerfInitPayloads',
  ];
  for (const name of displayPerfExports) {
    assert.strictEqual(
      appBootstrap[name],
      displayAndPerf[name],
      `export ${name} must have === identity with web/bootstrap/display_and_perf.js`
    );
  }

  assert.strictEqual(
    appBootstrap.PlayGta6AppHandle,
    runtimeLaunchersMod.PlayGta6AppHandle,
    'PlayGta6AppHandle must have === identity with web/bootstrap/runtime_launchers.js'
  );
});

test('DEFAULT_LOADER_URL resolves identically to web/loader.js from web/bootstrap/config_and_urls.js', () => {
  const expectedUrl = new URL('../web/loader.js', import.meta.url).href;
  assert.strictEqual(appBootstrap.DEFAULT_LOADER_URL, expectedUrl);
  assert.strictEqual(configAndUrls.DEFAULT_LOADER_URL, expectedUrl);
  assert.ok(appBootstrap.DEFAULT_LOADER_URL.endsWith('/web/loader.js'));
  assert.ok(!appBootstrap.DEFAULT_LOADER_URL.includes('/bootstrap/loader.js'));
});

test('config, URL query, relaunch budget, and adapter log parsing parity', () => {
  const parsed = appBootstrap.parseBootUrlOptions(
    '?inputScript=START-SCREEN&streamShaders=1&streamThresholdMb=128&dumpPipelines=true&allowDumpWrites=1'
  );
  assert.deepEqual(parsed, {
    inputScript: 'start-screen',
    streamShaders: true,
    streamThresholdMb: 128,
    streamThresholdBytes: 128 * 1024 * 1024,
    dumpPipelines: true,
    allowDumpWrites: true,
    dumpEndpoint: appBootstrap.DEFAULT_DUMP_ENDPOINT,
  });

  assert.equal(appBootstrap.parseSplashHoldQuery('?splashHold=1&holdUntilVisible=0'), false);
  assert.equal(appBootstrap.parseSplashHoldQuery('?splashHold=false&holdUntilVisible=true'), true);
  assert.equal(appBootstrap.parseSplashHoldQuery('?other=1'), null);

  assert.equal(
    appBootstrap.parseWebGpuFramePresentedLabel('WebGPU frame #42 presented'),
    42
  );
  assert.equal(appBootstrap.shouldLogWebGpuPresentedFrame(1), true);
  assert.equal(appBootstrap.shouldLogWebGpuPresentedFrame(10), true);
  assert.equal(appBootstrap.shouldLogWebGpuPresentedFrame(60), true);
  assert.equal(appBootstrap.shouldLogWebGpuPresentedFrame(11), false);
  assert.equal(
    appBootstrap.shouldLogWebGpuPresentedFrame(360, { lastLoggedFrame: 60, lastLoggedAtMs: 0, nowMs: 100 }),
    true
  );

  assert.equal(
    appBootstrap.extractGpuAdapterFromLogLine('[wgpu_worker] WebGPU adapter: NVIDIA / Ada Lovelace'),
    'nvidia / ada lovelace'
  );

  assert.deepEqual(
    appBootstrap.sanitizeSideModuleUrls([
      '/boot/shard_0.wasm',
      '/boot/shard_0.wasm',
      '/etc/passwd.wasm',
      '../escape.wasm',
      'https://cdn.example.com/boot/shard_1.wasm?v=1',
    ]),
    ['/boot/shard_0.wasm', 'https://cdn.example.com/boot/shard_1.wasm']
  );

  const mockWin = { sessionStorage: createMemoryStorage() };
  assert.equal(appBootstrap.shouldRelaunchGuest(mockWin), true);
  assert.equal(appBootstrap.shouldRelaunchGuest(mockWin), true);
  assert.equal(appBootstrap.shouldRelaunchGuest(mockWin), true);
  assert.equal(appBootstrap.shouldRelaunchGuest(mockWin), false);
  appBootstrap.resetGuestRelaunchCount(mockWin);
  assert.equal(appBootstrap.shouldRelaunchGuest(mockWin), true);
});

test('display-bounds, perf-profile, and worker perf init payload parity', () => {
  const bounds = appBootstrap.resolveDisplayBounds({
    screenWidth: 1920,
    screenHeight: 1080,
    devicePixelRatio: 2,
    maxTextureDimension2D: 2048,
  });
  assert.ok(bounds);
  assert.equal(bounds.width, 2048);
  assert.equal(bounds.height, 2048);
  assert.equal(bounds.maxDisplayWidth, 2048);
  assert.equal(bounds.maxDisplayHeight, 2048);
  assert.equal(bounds.clampedToMaxTextureDimension, true);
  assert.equal(displayAndPerf.displayBoundsKey(bounds), '2048x2048@2:1920x1080');

  const { perfProfile, displayBounds } = appBootstrap.resolveBootstrapPerfProfile({
    screenWidth: 1280,
    screenHeight: 720,
    devicePixelRatio: 1,
    perfProfile: 'balanced',
  });
  assert.equal(perfProfile.textureMipCap, 0);
  assert.equal(perfProfile.preserveFullQuality, true);
  assert.equal(displayBounds.width, 1280);
  assert.equal(displayBounds.height, 720);

  const initPayloads = appBootstrap.buildWorkerPerfInitPayloads(perfProfile, displayBounds, {
    wgslSubgroupsPackUrl: '/shaders/subgroups.wgsl.pack',
    preferSubgroups: true,
  });
  assert.equal(initPayloads.ioWorker.perfProfile.textureMipCap, 0);
  assert.equal(initPayloads.gpuWorker.displayBounds.width, 1280);
  assert.equal(initPayloads.gpuWorker.wgslSubgroupsPackUrl, '/shaders/subgroups.wgsl.pack');
  assert.equal(initPayloads.gpuWorker.preferSubgroups, true);
});

test('extracted helper parity: resolveAudioRingPtrFromModule, looksLikeAudioStatsPayload, createSplashOverlayAdapter', () => {
  assert.deepEqual(
    audioAndLifecycleMod.resolveAudioRingPtrFromModule({ _playgta6_audio_ring: () => 0x1234n }),
    { hasExport: true, ptr: 0x1234n }
  );
  assert.deepEqual(audioAndLifecycleMod.resolveAudioRingPtrFromModule({}), {
    hasExport: false,
    ptr: null,
  });

  assert.equal(workerTelemetryRouterMod.looksLikeAudioStatsPayload({ outputState: 'running' }), true);
  assert.equal(workerTelemetryRouterMod.looksLikeAudioStatsPayload({ presentCount: 5 }), false);

  const calls = [];
  const overlay = {
    show() {
      calls.push(['show']);
    },
    updateBootState(patch) {
      calls.push(['updateBootState', patch]);
    },
    notifyFirstVisibleFrame(meta) {
      calls.push(['notifyFirstVisibleFrame', meta]);
    },
  };
  const adapter = runtimeLaunchersMod.createSplashOverlayAdapter(overlay);
  adapter.update({ phase: 'PRELOADING', progress: { asset: 'pgim', pct: 50 } });
  adapter.notifyFirstVisibleFrame({ source: 'test' });
  assert.equal(calls[0][0], 'updateBootState');
  assert.equal(calls[0][1].stage, 'PGIM_LOAD');
  assert.equal(calls[0][1].phaseProgress, 0.5);
  assert.deepEqual(calls[1], ['notifyFirstVisibleFrame', { source: 'test' }]);
});

test('end-to-end modularized bootstrapPlayGta6App preserves telemetry, worker routing, relaunch, display bounds, and teardown', async () => {
  const winEvents = createMockEventTarget();
  const docEvents = createMockEventTarget();
  const storage = createMemoryStorage();
  let reloads = 0;

  const windowObj = {
    ...winEvents,
    crossOriginIsolated: true,
    SharedArrayBuffer,
    location: {
      origin: 'http://127.0.0.1:8080',
      search: '?streamShaders=1&streamThresholdMb=64',
      reload() {
        reloads += 1;
      },
    },
    screen: { width: 1920, height: 1080 },
    innerWidth: 1280,
    innerHeight: 720,
    devicePixelRatio: 1,
    sessionStorage: storage,
    localStorage: createMemoryStorage(),
  };
  const documentObj = {
    ...docEvents,
    visibilityState: 'visible',
    hidden: false,
    pointerLockElement: null,
    getElementById() {
      return null;
    },
  };
  const canvas = {
    ...createMockEventTarget(),
    width: 1280,
    height: 720,
    clientWidth: 1280,
    clientHeight: 720,
    dataset: {},
  };

  const posted = [];
  const workerEvents = createMockEventTarget();
  const fakeWorker = {
    ...workerEvents,
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {},
  };

  let clock = 100;
  const app = appBootstrap.bootstrapPlayGta6App({
    windowObj,
    documentObj,
    navigatorObj: { hardwareConcurrency: 8, deviceMemory: 8, gpu: {} },
    capabilityProbe: () => ({
      crossOriginIsolated: true,
      sharedArrayBuffer: true,
      webgpu: true,
      wasm64: true,
      opfs: true,
      gamepad: true,
      audioWorklet: true,
    }),
    canvas,
    now: () => clock,
    epochNow: () => 1700000000000 + clock,
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      async json() {
        return {
          hasWasmBinary: true,
          bootBase: '/boot/',
          gameBase: '/game/',
          shaderPackUrl: '/shaders/real.wgsl.pack',
        };
      },
    }),
    createWasmWorker: async () => fakeWorker,
  });

  try {
    assert.ok(app instanceof appBootstrap.PlayGta6AppHandle);
    assert.ok(windowObj.__playgta6 && typeof windowObj.__playgta6.getDiagnosticsSnapshot === 'function');
    assert.ok(windowObj.__playgta6BootState);

    const startRes = await app.start();
    assert.equal(startRes.ok, true);
    assert.equal(app.getWasmWorker(), fakeWorker);

    // Emit worker messages covering GPU stats, validation error, audio stats, loader stats, milestone, and relaunch.
    clock += 16;
    workerEvents.dispatchEvent({
      type: 'message',
      data: {
        type: 'gpu-stats',
        gpuAdapter: 'AMD / RDNA2',
        realPackDrawCount: 12,
        presentCount: 3,
        firstVisibleFrame: true,
      },
    });
    workerEvents.dispatchEvent({
      type: 'message',
      data: {
        type: 'gpu-validation-error',
        seq: 1,
        errorType: 'validation',
        message: 'binding mismatch',
      },
    });
    workerEvents.dispatchEvent({
      type: 'message',
      data: {
        type: 'audio-stats',
        outputState: 'running',
        framesDrained: 2048,
        underruns: 0,
        overruns: 0,
      },
    });
    workerEvents.dispatchEvent({
      type: 'message',
      data: {
        type: 'loader-stats',
        indirectDispatch: 'shard',
        pthreadSpawnedCount: 4,
        pthreadActiveCount: 3,
      },
    });
    workerEvents.dispatchEvent({
      type: 'message',
      data: {
        type: 'boot-milestone',
        milestone: 'START_SCREEN',
        elapsedMs: 420,
      },
    });

    const diag = app.getDiagnosticsSnapshot();
    const bootTel = app.getBootTelemetry();
    assert.equal(diag.gpuAdapter, 'amd / rdna2');
    assert.equal(diag.hasVisibleContent, true);
    assert.equal(diag.validationErrorCount, 1);
    assert.equal(diag.bootToStartScreenMs, 420);
    assert.equal(bootTel.gpu.realPackDrawCount, 12);
    assert.equal(bootTel.audio.framesDrained, 2048);
    assert.equal(bootTel.loader.indirectDispatch, 'shard');
    assert.equal(bootTel.loader.pthreadSpawnedCount, 4);

    // Display bounds update forwards to worker.
    const nextBounds = app.setDisplayBounds(2560, 1440, 1);
    assert.equal(nextBounds.width, 2560);
    assert.ok(
      posted.some((m) => m && m.type === 'set-display-bounds' && m.displayBounds.width === 2560)
    );

    // Guest relaunch message triggers reload within budget.
    workerEvents.dispatchEvent({
      type: 'message',
      data: { type: appBootstrap.GUEST_RELAUNCH_MESSAGE_TYPE },
    });
    assert.equal(reloads, 1);
  } finally {
    await app.destroy();
  }

  assert.equal(app.destroyed, true);
  assert.equal('__playgta6' in windowObj, false);
  assert.equal('__playgta6BootState' in windowObj, false);
});

test('web/app_bootstrap.js is genuinely reduced and delegates to cohesive web/bootstrap/*.js submodules', () => {
  const bootstrapSrc = fs.readFileSync(path.join(REPO_ROOT, 'web', 'app_bootstrap.js'), 'utf8');
  const lineCount = bootstrapSrc.split(/\r?\n/).length;
  assert.ok(
    lineCount < 3500,
    `expected web/app_bootstrap.js to be < 3500 lines after modularization, got ${lineCount}`
  );

  const expectedSubmodules = [
    'audio_and_lifecycle.js',
    'config_and_urls.js',
    'diagnostics_snapshots.js',
    'display_and_perf.js',
    'gpu_telemetry.js',
    'runtime_launchers.js',
    'worker_telemetry_router.js',
  ];
  for (const file of expectedSubmodules) {
    assert.equal(
      fs.existsSync(path.join(REPO_ROOT, 'web', 'bootstrap', file)),
      true,
      `missing extracted submodule web/bootstrap/${file}`
    );
    assert.ok(
      bootstrapSrc.includes(`./bootstrap/${file}`),
      `web/app_bootstrap.js should import ./bootstrap/${file}`
    );
  }
});
