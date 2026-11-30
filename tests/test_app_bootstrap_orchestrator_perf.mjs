// Focused performance, hardening, redaction, and leak-free lifecycle unit tests for:
// - web/telemetry/crash_report.js
// - web/bootstrap/gpu_telemetry.js
// - web/bootstrap/diagnostics_snapshots.js
// - web/bootstrap/runtime_launchers.js
// - web/app_bootstrap.js
// - web/runtime/boot_orchestrator.js
// - web/runtime/pgim_preloader.js
// - web/demo/run_smoke_demo.js

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

import { bootstrapPlayGta6App } from '../web/app_bootstrap.js';
import { createGpuTelemetryController } from '../web/bootstrap/gpu_telemetry.js';
import { createDiagnosticsSnapshotsController } from '../web/bootstrap/diagnostics_snapshots.js';
import { createRuntimeLaunchers } from '../web/bootstrap/runtime_launchers.js';
import {
  SmokeDemoRunner,
  computeFrameBudgetSummary,
} from '../web/demo/run_smoke_demo.js';

const require = createRequire(import.meta.url);
const {
  CrashReporter,
  sanitizeString,
  sanitizeValue,
} = require('../web/telemetry/crash_report.js');
const {
  BootOrchestrator,
  BOOT_PHASE,
} = require('../web/runtime/boot_orchestrator.js');
const {
  PgimPreloader,
  PGIM_HEADER_BYTES,
  PGIM_SECTION_ENTRY_BYTES,
  PGIM_PAGE_SIZE,
  pgimFnv1a64,
} = require('../web/runtime/pgim_preloader.js');

// ---------------------------------------------------------------------------
// Minimal binary fixture builders (PGIM v1 + WGPK v1)
// ---------------------------------------------------------------------------

function buildValidPgimBytes(payloadLen = 256) {
  const payloadOffset = PGIM_PAGE_SIZE;
  const totalBytes = payloadOffset + payloadLen;
  const bytes = new Uint8Array(totalBytes);
  const view = new DataView(bytes.buffer);
  // Magic "PGIM"
  bytes[0] = 0x50;
  bytes[1] = 0x47;
  bytes[2] = 0x49;
  bytes[3] = 0x4d;
  view.setUint32(4, 1, true); // version
  view.setUint32(8, PGIM_HEADER_BYTES, true); // header_bytes
  view.setUint32(12, PGIM_SECTION_ENTRY_BYTES, true); // section_entry_bytes
  view.setUint32(16, 0, true); // flags
  view.setUint32(20, PGIM_PAGE_SIZE, true); // page_size
  view.setBigUint64(24, 0x140000000n, true); // imageBase
  view.setUint32(32, PGIM_PAGE_SIZE * 2, true); // sizeOfImage
  view.setUint32(36, PGIM_PAGE_SIZE, true); // sectionAlignment
  view.setUint32(40, PGIM_PAGE_SIZE, true); // entryPointRva
  view.setUint32(44, 1, true); // sectionCount
  view.setUint32(48, 0, true); // dir64Count
  view.setUint32(52, 0, true); // highlowCount
  view.setBigUint64(56, BigInt(totalBytes), true); // fileSize

  // Fill section payload with deterministic pattern
  for (let i = 0; i < payloadLen; i += 1) {
    bytes[payloadOffset + i] = (i * 31 + 7) & 0xff;
  }
  const checksum = pgimFnv1a64(bytes.subarray(payloadOffset, payloadOffset + payloadLen));

  // Section 0 entry at offset 64
  const s = PGIM_HEADER_BYTES;
  const secName = '.text';
  for (let i = 0; i < secName.length; i += 1) bytes[s + i] = secName.charCodeAt(i);
  view.setUint32(s + 16, PGIM_PAGE_SIZE, true); // rva
  view.setUint32(s + 20, payloadLen, true); // virtualSize
  view.setUint32(s + 24, 0b101, true); // READ | EXECUTE
  view.setUint32(s + 28, 0, true); // flags
  view.setBigUint64(s + 32, BigInt(payloadOffset), true); // payloadOffset
  view.setBigUint64(s + 40, BigInt(payloadLen), true); // payloadLength
  view.setBigUint64(s + 48, checksum, true); // checksum
  view.setUint32(s + 56, 0, true); // reserved
  view.setUint32(s + 60, 0, true); // reserved
  return bytes;
}

function buildValidWgpkBytes() {
  const bytes = new Uint8Array(16 + 20);
  const view = new DataView(bytes.buffer);
  bytes[0] = 0x57; // W
  bytes[1] = 0x47; // G
  bytes[2] = 0x50; // P
  bytes[3] = 0x4b; // K
  view.setUint32(4, 1, true); // version
  view.setUint32(8, 1, true); // entryCount
  view.setUint32(12, 0, true); // reserved
  return bytes;
}

function makeMockResponse(bytes, { status = 200, headers = {} } = {}) {
  const lower = new Map();
  for (const [k, v] of Object.entries(headers)) {
    lower.set(k.toLowerCase(), String(v));
  }
  if (!lower.has('content-length') && bytes) {
    lower.set('content-length', String(bytes.byteLength));
  }
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {
      get(name) {
        const val = lower.get(String(name).toLowerCase());
        return val !== undefined ? val : null;
      },
    },
    async arrayBuffer() {
      if (!bytes) return new ArrayBuffer(0);
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
    async json() {
      const text = new TextDecoder().decode(bytes);
      return JSON.parse(text);
    },
    async text() {
      return new TextDecoder().decode(bytes);
    },
  };
}

function createMockEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (set) set.delete(fn);
    },
    dispatchEvent(ev) {
      const set = listeners.get(ev.type);
      if (set) {
        for (const fn of [...set]) fn(ev);
      }
      return true;
    },
    listenerCount(type) {
      return listeners.has(type) ? listeners.get(type).size : 0;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. CrashReport strict redaction (including ~/..., ~\..., UNC, DEL) & clone isolation
// ---------------------------------------------------------------------------

test('crash_report strictly redacts tilde home paths (POSIX & Windows), UNC, drive paths, file://, secrets, and DEL chars', () => {
  const samples = [
    ['POSIX tilde', 'failed reading ~/secrets/game.bin on boot', '[REDACTED_PATH]'],
    ['Named tilde', 'cannot open ~alice/.config/token.json', '[REDACTED_PATH]'],
    ['Windows tilde backslash', 'failed opening ~\\Documents\\private\\key.pem', '[REDACTED_PATH]'],
    ['Windows named tilde backslash', 'path ~bob\\AppData\\Roaming\\creds.dat', '[REDACTED_PATH]'],
    ['Quoted tilde with spaces', 'error at "~/My Private Folder/secret key.txt" line 4', '[REDACTED_PATH]'],
    ['Quoted Windows tilde with spaces', 'error at "~\\My Private Folder\\secret.txt" line 9', '[REDACTED_PATH]'],
    ['Windows drive path', 'load failed: C:\\Users\\marcb\\Games\\dump.rpf', '[REDACTED_PATH]'],
    ['Windows UNC path', 'mount \\\\corpserver\\private_share\\build.xvd failed', '[REDACTED_PATH]'],
    ['Forward-slash UNC path', 'mount //corpserver/private_share/build.xvd failed', '[REDACTED_PATH]'],
    ['POSIX home path', 'at /Users/alice/workspace/secret.js:42:10', '[REDACTED_PATH]'],
    ['file:// URL', 'loaded from file:///C:/Users/alice/secret/game.bin', '[REDACTED_FILE_URL]'],
    ['URL userinfo', 'proxy https://alice:superpass@internal.example.com/api', '[REDACTED]@'],
    ['Bearer token', 'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123', '[REDACTED'],
    ['Secret key=value', 'config api_key=my_ultra_secret_token_9911 failed', '[REDACTED'],
  ];

  for (const [label, raw, expectedMarker] of samples) {
    const out = sanitizeString(raw);
    assert.ok(out.includes(expectedMarker), `${label}: expected ${expectedMarker} in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('alice'), `${label}: leaked username in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('marcb'), `${label}: leaked username in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('superpass'), `${label}: leaked password in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('corpserver'), `${label}: leaked UNC host in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('my_ultra_secret_token_9911'), `${label}: leaked secret in ${JSON.stringify(out)}`);
    assert.ok(!out.includes('My Private Folder'), `${label}: leaked quoted path in ${JSON.stringify(out)}`);
  }

  // Single-pass binary control run & DEL (0x7f) redaction
  const withCtrlRun = 'ok\x00\x01\x07\x7ftail';
  const cleanedCtrl = sanitizeString(withCtrlRun);
  assert.ok(cleanedCtrl.includes('[REDACTED_BUFFER]'));
  assert.ok(!/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(cleanedCtrl));
  assert.ok(cleanedCtrl.includes('ok') && cleanedCtrl.includes('tail'));
  assert.equal(sanitizeString('\x7f'.repeat(10)), '[REDACTED_BUFFER]');

  // Bounded clean-string cache FIFO eviction (>300 unique clean strings)
  for (let i = 0; i < 320; i += 1) {
    const clean = `frame_metric_bucket_${i}`;
    assert.equal(sanitizeString(clean), clean);
  }
  assert.equal(sanitizeValue({ nested: 'ok_after_evict' }).nested, 'ok_after_evict');
});

test('CrashReporter getter/setter snapshots stay strictly isolated via cloneSanitizedJson', () => {
  const reporter = new CrashReporter({ appVersion: 'test-1.0' });

  reporter.setBootPhase({ phase: 'PRELOADING', stage: 'PRELOADING', elapsedMs: 12 });
  const phase1 = reporter.getBootPhaseContext();
  assert.ok(phase1);
  phase1.phase = 'MUTATED';
  phase1.elapsedMs = 99999;
  assert.equal(reporter.getBootPhaseContext().phase, 'PRELOADING');
  assert.equal(reporter.getBootPhaseContext().elapsedMs, 12);

  reporter.setGpuTelemetry({
    adapter: 'Test GPU',
    framesPresented: 42,
    gpuMemory: { totalBytes: 4096, activeResources: 5 },
    recentValidationErrors: [{ message: 'validation warning ~/secret/file.wgsl' }],
  });
  const gpu1 = reporter.getGpuTelemetry();
  assert.ok(gpu1);
  if (Array.isArray(gpu1.recentValidationErrors) && gpu1.recentValidationErrors.length > 0) {
    assert.ok(!gpu1.recentValidationErrors[0].message.includes('~/secret'));
    gpu1.recentValidationErrors.push({ message: 'injected' });
    assert.equal(reporter.getGpuTelemetry().recentValidationErrors.length, 1);
  }
  if (gpu1.gpuMemory) {
    gpu1.gpuMemory.totalBytes = 0;
    assert.equal(reporter.getGpuTelemetry().gpuMemory.totalBytes, 4096);
  }

  reporter.setFrameBudget({ presentFpsAvg: 60, avgFrameMs: 16.6, budgetCompliancePct: 100 });
  const fb1 = reporter.getFrameBudget();
  assert.ok(fb1);
  fb1.presentFpsAvg = 1;
  assert.equal(reporter.getFrameBudget().presentFpsAvg, 60);

  reporter.setIoWorkerStats({ mailboxAttached: true, readsCompleted: 10, bytesTransferred: 1024, cacheHits: 9 });
  const io1 = reporter.getIoWorkerStats();
  assert.ok(io1);
  io1.bytesTransferred = 0;
  assert.equal(reporter.getIoWorkerStats().bytesTransferred, 1024);

  reporter.setRuntimeDiagnostics({ blocked_waits: { count: 3, lastReason: 'fence' } });
  const rd1 = reporter.getRuntimeDiagnostics();
  assert.ok(rd1);
  rd1.blocked_waits.count = 999;
  assert.equal(reporter.getRuntimeDiagnostics().blocked_waits.count, 3);
});

// ---------------------------------------------------------------------------
// 2. 60 Hz GPU telemetry & single-read diagnostics snapshots parity
// ---------------------------------------------------------------------------

test('gpu_telemetry + diagnostics_snapshots handle 180-frame 60Hz burst with frozen gpuMemory reuse and single-read tracer/perf calls', () => {
  const recordedBatches = [];
  const recordedFrames = [];
  let tracerSummaryReads = 0;
  let perfSnapshotReads = 0;

  const bootTracer = {
    getSummary() {
      tracerSummaryReads += 1;
      return {
        stage: 'PRESENTING',
        currentPhase: 'PRESENTING',
        bootComplete: true,
        milestones: { FIRST_PRESENT: 120 },
        lastError: null,
      };
    },
    getElapsedMs() {
      return 120;
    },
  };

  const perfMonitor = {
    recordGpuBatch(batch) {
      recordedBatches.push(batch);
    },
    recordFrame(opts) {
      recordedFrames.push(opts);
    },
    getSnapshot() {
      perfSnapshotReads += 1;
      return {
        fps: 60,
        frameTimeMs: 16.6,
        avgFrameMs: 16.6,
        p95FrameMs: 17.2,
        p99FrameMs: 18.0,
        framesPresented: recordedFrames.length,
        drawCalls: 128,
        jankCount: 0,
      };
    },
  };

  const crashReporter = new CrashReporter({ appVersion: 'perf-test' });
  const hudSnapshots = [];
  const state = {
    destroyed: false,
    bootMode: 'wasm-guest',
    activeMode: 'wasm-guest',
    session: null,
    bootOrchestrator: null,
    canvasWidth: 1920,
    canvasHeight: 1080,
    viewportWidth: 1920,
    viewportHeight: 1080,
    viewportDpr: 1,
    canvasFormat: 'bgra8unorm',
    displayScale: 1,
    gpuValidationErrors: [],
    gpuValidationErrorTotal: 0,
    gpuTelemetry: {
      gpuAdapter: null,
      adapter: null,
      backend: 'webgpu',
      deviceLostCount: 0,
      deviceRecoveredCount: 0,
      lastDeviceLostReason: null,
      validationErrorCount: 0,
      lastValidationErrorCode: null,
      lastValidationErrorMessage: null,
      recentValidationErrors: [],
      realPackDrawCount: 0,
      fallbackDrawCount: 0,
      presentCount: 0,
      unboundBindGroupCount: 0,
      skippedDrawCount: 0,
      hasVisibleContent: false,
      swapchainProbeCount: 0,
      swapchainProbeInFlight: false,
      swapchainProbeSupported: null,
      swapchainProbeErrorCount: 0,
      swapchainProbeTimeoutCount: 0,
      lastSampledMaxLuma: null,
      suppressedBlackFrames: 0,
      coalescedPresents: 0,
      oversizedWgslFallbacks: 0,
      gpuStallWarnCount: 0,
      rangedPackActive: false,
      rangedShaderReady: false,
      rangedShaderFetches: 0,
      rangedShaderErrors: 0,
      asyncShaderPendingCount: 0,
      hasSubgroups: false,
      subgroupMinSize: null,
      subgroupMaxSize: null,
      firstVisibleFrameMs: null,
      blackLoadingMs: null,
      framesPresented: 0,
      drawCalls: 0,
      batchesProcessed: 0,
      commandsProcessed: 0,
      commandsPerSec: 0,
      bufferUploads: 0,
      bytesUploaded: 0,
      pipelineCompiles: 0,
      pipelineCacheHits: 0,
      pipelineCacheMisses: 0,
      shaderModulesCompiled: 0,
      avgFrameMs: null,
      p95FrameMs: null,
      lastFrameMs: null,
      presentMode: null,
      gpuMemory: null,
      lastStatsAtMs: null,
      lastStatsRaw: null,
    },
    validationErrorCount: 0,
    perfTelemetry: {},
    loaderTelemetry: {},
    binkTelemetry: { activeDecoders: 0 },
    audioTelemetry: { activeVoices: 0 },
    ioWorkerStats: { requests: 0 },
    runtimeDiagnostics: null,
    latestDiscoveredBootAssets: { sideModuleCount: 0, sideModuleUrls: [] },
    capabilities: { webgpu: true, wasm64: true },
    fastBootStoragePlan: null,
    wasmHandle: null,
    smokeHandle: null,
    visibleFrameSignaled: false,
    activeProfile: 'balanced',
    activeInputPreset: null,
    bootPreloadStats: null,
    splashTelemetry: null,
    bootDiagnostics: {},
    bootStage: 'PRESENTING',
    sessionPhase: 'running',
    audioRingTelemetry: { audioRingAttached: false },
    recentValidationErrors: [],
    perfProfile: 'balanced',
    displayBounds: null,
    activeStreamConfig: null,
    activeDumpConfig: null,
    latestFastBootPlan: null,
    latestQuotaEviction: null,
    fallbackReclaimRuns: 0,
    fallbackReclaimFailures: 0,
    fallbackLastReclaimReason: null,
    fallbackLastReclaimAtMs: null,
    guestRelaunchCount: 0,
    configuredInputScript: null,
    activeInputScript: null,
    fastBootMilestones: { START_SCREEN: null, FIRST_GAMEPLAY: null },
    latestIoWorkerStats: null,
    latestRuntimeDiagnostics: null,
    latestPanelFallbackStats: null,
    latestPanelFrameStats: null,
    latestPanelMissingShaders: null,
    activeSmokeRunner: null,
    splashFramesPresented: 0,
    wgpuFramesPresented: 0,
  };

  const options = {
    maxValidationErrors: 16,
    performanceObj: {
      now: () => 1000,
      memory: { usedJSHeapSize: 1000, totalJSHeapSize: 2000, jsHeapSizeLimit: 4000 },
    },
  };

  let diagCtrl = null;
  const gpuCtrl = createGpuTelemetryController({
    options,
    hud: null,
    perfMonitor,
    crashReporter,
    sessionCrashAdapter: null,
    inputBridge: null,
    bootTracer,
    splashOverlay: null,
    gpuBootPanel: null,
    resolvedHoldUntilVisible: false,
    now: () => 1000,
    epochNow: () => 1700000000000,
    resolveHudTargets: () => [
      {
        updateGpuStats(p) {
          hudSnapshots.push(p);
        },
        updateMetrics() {},
      },
    ],
    state,
    actions: {
      syncCrashReporterDiagnostics: () => diagCtrl && diagCtrl.syncCrashReporterDiagnostics(),
      onRuntimeFirstPresentSignal: () => {},
      ingestPerfAndIoTelemetry: () => ({ panelPatch: null }),
      resolveFramesPresented: () => state.gpuTelemetry.presentCount,
      resolveCurrentBootMode: () => 'wasm-guest',
      recordVisibleFrameMilestone: () => {},
      notifyFirstVisibleFrame: () => {},
    },
  });

  diagCtrl = createDiagnosticsSnapshotsController({
    options,
    windowObj: {},
    perfMonitor,
    crashReporter,
    inputBridge: null,
    audioEngine: null,
    bootTracer,
    splashOverlay: null,
    pgimPreloader: null,
    resolvedHoldUntilVisible: false,
    resolvedSplashFadeOutMs: 200,
    resolveSanitizedPreferredShaderPackUrl: () => null,
    state,
    actions: {
      buildGpuStatsPayload: () => gpuCtrl.buildGpuStatsPayload(),
      resolveEffectiveDisplayScale: () => 1,
      resolveAudioRingTelemetrySnapshot: () => null,
      syncFastBootMilestonesFromTracer: () => {},
      getAudioRingController: () => null,
      isSplashOverlayHolding: () => false,
    },
  });

  // 180 frames at 60Hz (3 seconds)
  for (let frame = 1; frame <= 180; frame += 1) {
    gpuCtrl.handleGpuStatsMessage({
      type: 'gpu-stats',
      gpuAdapter: 'Mock WebGPU Adapter',
      presentCount: frame,
      framesPresented: frame,
      realPackDrawCount: frame * 10,
      drawCalls: frame * 10,
      batchesProcessed: frame,
      commandsProcessed: frame * 40,
      bufferUploads: frame * 2,
      bytesUploaded: frame * 4096,
      pipelineCompiles: 3,
      pipelineCacheHits: frame * 5,
      pipelineCacheMisses: 3,
      lastFrameMs: 16.5,
      gpuMemory: {
        totalBytes: 64 * 1024 * 1024,
        activeBuffers: 12,
        activeTextures: 8,
      },
    });
  }

  assert.equal(state.gpuTelemetry.presentCount, 180);
  assert.equal(state.gpuTelemetry.realPackDrawCount, 1800);
  assert.equal(recordedBatches.length, 180);
  assert.equal(recordedFrames.length, 180);
  assert.equal(hudSnapshots.length, 180);
  // Ensure prior batch payloads were NOT mutated/aliased by scratch reuse
  assert.equal(recordedBatches[0].drawCalls, 10);
  assert.equal(recordedBatches[179].drawCalls, 10); // delta per frame = 10

  // Frozen gpuMemory object is shared without per-snapshot re-cloning
  assert.ok(Object.isFrozen(state.gpuTelemetry.gpuMemory));
  const payloadMem = gpuCtrl.buildGpuStatsPayload().gpuMemory;
  const diagSnapBefore = diagCtrl.getDiagnosticsSnapshot();
  assert.equal(payloadMem, state.gpuTelemetry.gpuMemory);
  assert.equal(diagSnapBefore.gpuMemory, state.gpuTelemetry.gpuMemory);

  // Single-read check: each public diagnostics method reads bootTracer.getSummary() & perfMonitor.getSnapshot() at most once
  tracerSummaryReads = 0;
  perfSnapshotReads = 0;
  diagCtrl.getDiagnosticsSnapshot();
  assert.equal(tracerSummaryReads, 1);
  assert.equal(perfSnapshotReads, 1);

  tracerSummaryReads = 0;
  perfSnapshotReads = 0;
  diagCtrl.getBootTelemetry();
  assert.equal(tracerSummaryReads, 1);
  assert.equal(perfSnapshotReads, 1);

  tracerSummaryReads = 0;
  perfSnapshotReads = 0;
  diagCtrl.syncCrashReporterDiagnostics();
  assert.equal(tracerSummaryReads, 1);
  assert.equal(perfSnapshotReads, 1);
});

// ---------------------------------------------------------------------------
// 3. PgimPreloader: double-HEAD elimination, single cold OPFS meta read, dispose/destroy abort
// ---------------------------------------------------------------------------

test('PgimPreloader consumes one-shot probeShaderPackSize result so preloadBootBundle issues 1 HEAD + 1 GET (no double HEAD)', async () => {
  const pgimBytes = buildValidPgimBytes(256);
  const wgpkBytes = buildValidWgpkBytes();
  const requests = [];

  const fetchImpl = async (url, init = {}) => {
    const method = (init.method || 'GET').toUpperCase();
    requests.push({ url, method });
    if (url.endsWith('.wgsl.pack')) {
      if (method === 'HEAD') {
        return makeMockResponse(null, {
          status: 200,
          headers: { 'content-length': String(wgpkBytes.byteLength), 'accept-ranges': 'bytes' },
        });
      }
      return makeMockResponse(wgpkBytes, {
        status: 200,
        headers: { 'content-length': String(wgpkBytes.byteLength), 'accept-ranges': 'bytes' },
      });
    }
    if (url.endsWith('.pgim')) {
      if (method === 'HEAD') {
        return makeMockResponse(null, {
          status: 200,
          headers: {
            'content-length': String(pgimBytes.byteLength),
            'accept-ranges': 'none',
            etag: '"pgim-v1"',
          },
        });
      }
      return makeMockResponse(pgimBytes, {
        status: 200,
        headers: { 'content-length': String(pgimBytes.byteLength), etag: '"pgim-v1"' },
      });
    }
    return makeMockResponse(null, { status: 404 });
  };

  const preloader = new PgimPreloader({ fetchImpl, opfsCache: false });
  const probedSize = await preloader.probeShaderPackSize('/assets/boot.wgsl.pack');
  assert.equal(probedSize, wgpkBytes.byteLength);

  const bundle = await preloader.preloadBootBundle({
    pgimUrl: '/assets/game.pgim',
    shaderPackUrl: '/assets/boot.wgsl.pack',
  });
  assert.equal(bundle.shaderPackBytes.byteLength, wgpkBytes.byteLength);

  const shaderMethods = requests.filter((r) => r.url === '/assets/boot.wgsl.pack').map((r) => r.method);
  assert.deepEqual(shaderMethods, ['HEAD', 'GET']);

  // Second call after one-shot cache is consumed must probe freshly
  await preloader.preloadShaderPack('/assets/boot.wgsl.pack');
  const shaderMethodsAfter = requests.filter((r) => r.url === '/assets/boot.wgsl.pack').map((r) => r.method);
  assert.deepEqual(shaderMethodsAfter, ['HEAD', 'GET', 'HEAD', 'GET']);
});

test('PgimPreloader avoids duplicate OPFS meta read on cold boot with opfsValidateWithHead=false', async () => {
  const pgimBytes = buildValidPgimBytes(256);
  const opfsReads = [];
  const opfsStore = {
    async read(key, meta) {
      opfsReads.push({ key, kind: meta && meta.kind });
      return null; // Cold cache
    },
    async write() {
      return true;
    },
    async delete() {},
  };

  const fetchImpl = async (url, init = {}) => {
    const method = (init.method || 'GET').toUpperCase();
    if (method === 'HEAD') {
      return makeMockResponse(null, {
        status: 200,
        headers: { 'content-length': String(pgimBytes.byteLength), 'accept-ranges': 'none', etag: '"cold-v1"' },
      });
    }
    return makeMockResponse(pgimBytes, {
      status: 200,
      headers: { 'content-length': String(pgimBytes.byteLength), etag: '"cold-v1"' },
    });
  };

  const preloader = new PgimPreloader({
    fetchImpl,
    opfsCache: opfsStore,
    opfsValidateWithHead: false,
  });

  const res = await preloader.preloadGuestImage('/assets/cold.pgim');
  assert.equal(res.opfsCacheHit, false);
  assert.equal(res.totalBytes, pgimBytes.byteLength);
  // Cold boot should read the OPFS meta key exactly ONCE (not twice!)
  assert.equal(opfsReads.length, 1);
  assert.equal(opfsReads[0].kind, 'pgim-meta');
  assert.equal(preloader.getStats().opfsMisses, 1);
  await preloader.flushOpfsWrites();
});

test('PgimPreloader dispose() and destroy() abort in-flight transfers idempotently with zero leaked controllers', async () => {
  const observedSignals = [];
  const fetchImpl = (_url, init = {}) =>
    new Promise((_resolve, reject) => {
      const sig = init.signal;
      observedSignals.push(sig);
      if (sig) {
        if (sig.aborted) {
          reject(sig.reason);
          return;
        }
        sig.addEventListener('abort', () => reject(sig.reason), { once: true });
      }
    });

  const preloader = new PgimPreloader({ fetchImpl, opfsCache: false, maxRetries: 0 });
  const p1 = preloader.preloadGuestImage('/assets/hang1.pgim');
  const p2 = preloader.preloadShaderPack('/assets/hang2.wgsl.pack');

  // Let both requests enter fetchImpl
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(observedSignals.length, 2);
  assert.equal(preloader._activeControllers.size, 2);

  // First dispose aborts all in-flight transfers
  preloader.dispose();
  // Second call via destroy() alias is completely idempotent
  const second = preloader.destroy();
  assert.equal(second.releasedBytes, 0);
  assert.equal(preloader._activeControllers.size, 0);
  assert.ok(observedSignals.every((s) => s && s.aborted === true));

  await assert.rejects(p1, (err) => err && err.name === 'AbortError');
  await assert.rejects(p2, (err) => err && err.name === 'AbortError');
});

// ---------------------------------------------------------------------------
// 4. BootOrchestrator: reset/start signal isolation, mid-launch destroy, redaction
// ---------------------------------------------------------------------------

test('BootOrchestrator isolates AbortSignal across reset()+start(), suppresses post-destroy overlay updates, and redacts ~/ & //unc', async () => {
  let statusCalls = 0;
  let resolveHangingStatus;
  let secondSignal = null;

  const fetchImpl = (url, init = {}) => {
    statusCalls += 1;
    if (statusCalls === 1) {
      return new Promise((resolve) => {
        resolveHangingStatus = resolve;
      });
    }
    secondSignal = init.signal || null;
    return new Promise((_resolve, reject) => {
      if (secondSignal) {
        if (secondSignal.aborted) {
          reject(secondSignal.reason);
          return;
        }
        secondSignal.addEventListener('abort', () => reject(secondSignal.reason), { once: true });
      }
    });
  };

  let overlayUpdates = 0;
  let overlayDestroys = 0;
  const overlay = {
    update() {
      overlayUpdates += 1;
    },
    destroy() {
      overlayDestroys += 1;
    },
  };

  const orch = new BootOrchestrator({
    fetchImpl,
    splashOverlay: overlay,
    statusUrl: '/api/status',
  });

  // Start #1 hangs on fetch #1
  const ac1 = new AbortController();
  const start1 = orch.start({ signal: ac1.signal });
  await new Promise((r) => setTimeout(r, 5));

  // Reset and start #2 with a fresh external AbortController ac2
  orch.reset();
  const ac2 = new AbortController();
  const start2 = orch.start({ signal: ac2.signal });
  await new Promise((r) => setTimeout(r, 5));

  // Settle start #1's hanging fetch so start1's .finally() runs AFTER start #2 began!
  resolveHangingStatus(makeMockResponse(new TextEncoder().encode('{}'), { status: 200 }));
  await start1;

  // Now abort ac2 — if start1's .finally() had clobbered _abortUnlink, ac2 would fail to abort start2!
  ac2.abort(new DOMException('cancel session 2', 'AbortError'));
  const res2 = await start2;
  assert.equal(res2.ok, false);
  assert.equal(res2.phase, BOOT_PHASE.CANCELLED);

  // Verify mid-launch destroy() prevents post-destroy overlay updates and is idempotent
  let resolveLaunch;
  let updatesAfterDestroy = 0;
  let destroyedFlag = false;
  const overlay2 = {
    update() {
      if (destroyedFlag) updatesAfterDestroy += 1;
    },
    destroy() {
      destroyedFlag = true;
      overlayDestroys += 1;
    },
  };
  const orch2 = new BootOrchestrator({
    fetchImpl: async () =>
      makeMockResponse(
        new TextEncoder().encode(
          JSON.stringify({
            hasWasmBinary: false,
          })
        ),
        { status: 200 }
      ),
    splashOverlay: overlay2,
    onFallbackSmokeDemo: () =>
      new Promise((resolve) => {
        resolveLaunch = resolve;
      }),
  });

  const launchPromise = orch2.start();
  await new Promise((r) => setTimeout(r, 10));
  orch2.destroy();
  orch2.destroy(); // idempotent
  resolveLaunch();
  const launchRes = await launchPromise;
  assert.equal(launchRes.destroyed, true);
  assert.equal(launchRes.phase, BOOT_PHASE.DESTROYED);
  assert.equal(updatesAfterDestroy, 0);
  // overlay2.destroy() called exactly once despite double orch2.destroy()
  assert.equal(overlayDestroys, 1);
  assert.ok(overlayUpdates >= 0);

  // Verify strict sanitization in getDiagnosticSnapshot() for ~/..., ~\..., //unc, user@host
  const orch3 = new BootOrchestrator({
    fetchImpl: async () => {
      throw new Error(
        'open ~/secrets/key.pem and ~\\docs\\a.txt and //fileserver/share/x and https://alice@host.local/a'
      );
    },
  });
  await orch3.start();
  const snap = orch3.getDiagnosticSnapshot();
  assert.ok(snap.error);
  assert.ok(!snap.error.includes('secrets/key.pem'));
  assert.ok(!snap.error.includes('fileserver'));
  assert.ok(!snap.error.includes('alice@'));
  assert.ok(snap.error.includes('[REDACTED_PATH]'));
  assert.ok(snap.error.includes('[REDACTED]@'));
});

// ---------------------------------------------------------------------------
// 5. runtime_launchers, app_bootstrap, and run_smoke_demo teardown & perf parity
// ---------------------------------------------------------------------------

test('runtime_launchers cleans up worker, listeners, and BroadcastChannel if postMessage throws, and stop() is idempotent', async () => {
  let terminateCalls = 0;
  let channelClosed = 0;
  let shouldThrowOnPost = true;
  let lastWorker = null;

  class MockWorker {
    constructor() {
      this._et = createMockEventTarget();
      this.posted = [];
      lastWorker = this;
    }
    addEventListener(type, fn) {
      this._et.addEventListener(type, fn);
    }
    removeEventListener(type, fn) {
      this._et.removeEventListener(type, fn);
    }
    postMessage(msg) {
      if (shouldThrowOnPost) {
        throw new Error('DataCloneError: transfer failed');
      }
      this.posted.push(msg);
    }
    terminate() {
      terminateCalls += 1;
    }
  }

  class MockBroadcastChannel {
    constructor() {
      this.onmessage = null;
    }
    close() {
      channelClosed += 1;
    }
  }

  const state = {
    destroyed: false,
    canvas: { width: 1280, height: 720, clientWidth: 1280, clientHeight: 720 },
    viewportWidth: 1280,
    viewportHeight: 720,
    viewportDpr: 1,
    canvasFormat: 'bgra8unorm',
    activeWasmWorker: null,
    activeWasmStop: null,
    activeSmokeRunner: null,
    activeMode: null,
    bootMode: 'wasm-guest',
    gpuTelemetry: {
      adapter: null,
      framesPresented: 0,
      recentValidationErrors: [],
    },
    bootAssets: null,
    fastBootStoragePlan: null,
    streamShaders: false,
    streamThresholdBytes: 0,
    audioRingManager: null,
    latestDiscoveredBootAssets: {},
  };

  const launchers = createRuntimeLaunchers({
    options: {},
    windowObj: { BroadcastChannel: MockBroadcastChannel, devicePixelRatio: 1 },
    navigatorObj: {},
    hud: null,
    perfMonitor: { recordFramePresented() {}, recordGpuBatch() {}, recordIoBytes() {} },
    crashReporter: new CrashReporter(),
    inputBridge: { sab: null, reset() {} },
    audioEngine: { sab: null, stop() {} },
    webgpuAdapterFactory: null,
    createWasmWorker: () => new MockWorker(),
    loaderUrl: '/loader.js',
    dataBase: '',
    externalIoWorker: null,
    externalGpuWorker: null,
    smokeDemoOptions: {},
    maxDevicePixelRatio: 2,
    swapchainOptions: {},
    resolvedRaf: (cb) => setTimeout(cb, 16),
    resolvedCancelRaf: (id) => clearTimeout(id),
    now: () => 1000,
    isHudHidden: () => false,
    recordDiscoveredBootAssets: () => {},
    resolveBootForwardFields: () => ({}),
    state,
    actions: {
      resetWasmPerfTracking: () => {},
      resolvePreferredShaderPackUrl: () => null,
      createWorkerMessageHandler: () => () => {},
      syncAudioRingToWorker: () => {},
      ensureAudioWorkletUnlocked: () => {},
      recordGpuValidationError: () => {},
      recordDeviceLost: () => {},
      syncCrashReporterDiagnostics: () => {},
      syncCanvasOverlayDisplaySize: () => {},
      onRuntimeFirstPresentSignal: () => {},
      resolveHudTargets: () => [],
      updateAudioStatus: () => {},
      applyPerformanceProfile: () => {},
      handleWorkerMessage: () => {},
      attachWorkerTelemetry: () => {},
      ensureAudioRingAttached: () => null,
      recordWorkerError: () => {},
      reportGpuAdapter: () => {},
      registerReclaimHook: () => () => {},
      onGpuStatsMessage: () => {},
    },
  });

  // Case A: postMessage throws -> full cleanup of listeners, channel, worker
  await assert.rejects(
    () => launchers.startWasmRuntime({ serverStatus: {}, preloadBundle: null }),
    /DataCloneError/
  );
  assert.equal(terminateCalls, 1);
  assert.equal(channelClosed, 1);
  assert.equal(lastWorker._et.listenerCount('message'), 0);
  assert.equal(lastWorker._et.listenerCount('error'), 0);
  assert.equal(lastWorker._et.listenerCount('messageerror'), 0);

  // Case B: normal launch -> concurrent handle.stop() is async-idempotent
  shouldThrowOnPost = false;
  terminateCalls = 0;
  channelClosed = 0;
  const handle = await launchers.startWasmRuntime({ serverStatus: {}, preloadBundle: null });
  await Promise.all([handle.stop(), handle.stop(), handle.stop()]);
  assert.equal(terminateCalls, 1);
  assert.equal(channelClosed, 1);
  assert.equal(lastWorker._et.listenerCount('message'), 0);
});

test('app_bootstrap disposes owned PgimPreloader, honors reclaim unregister, and aborts start() if destroyed mid-boot', async () => {
  const winEt = createMockEventTarget();
  const docEt = createMockEventTarget();
  const windowObj = {
    location: { href: 'http://localhost:8080/', search: '' },
    navigator: {},
    innerWidth: 1280,
    innerHeight: 720,
    devicePixelRatio: 1,
    addEventListener: winEt.addEventListener,
    removeEventListener: winEt.removeEventListener,
    dispatchEvent: winEt.dispatchEvent,
    playgta6HudController: { id: 'hud-1', updateMetrics() {}, updateGpuStats() {} },
  };
  const canvas = {
    width: 1280,
    height: 720,
    style: {},
    getBoundingClientRect: () => ({ width: 1280, height: 720 }),
    getContext: () => null,
  };
  const documentObj = {
    visibilityState: 'visible',
    addEventListener: docEt.addEventListener,
    removeEventListener: docEt.removeEventListener,
    getElementById: () => null,
    querySelector: () => canvas,
    createElement: () => ({ style: {}, appendChild() {}, remove() {}, setAttribute() {} }),
    body: { appendChild() {} },
    head: { appendChild() {} },
  };

  let disposeCalls = 0;
  let sessionStarts = 0;
  let resolveOrchestratorStart;
  let reclaimRunCount = 0;

  class MockPreloader {
    dispose() {
      disposeCalls += 1;
    }
    getStats() {
      return { state: 'idle', bytesLoaded: 0, totalBytes: 0 };
    }
  }

  class MockOrchestrator {
    start() {
      return new Promise((resolve) => {
        resolveOrchestratorStart = resolve;
      });
    }
    destroy() {}
    getState() {
      return { phase: 'IDLE' };
    }
  }

  class MockSession {
    start() {
      sessionStarts += 1;
      return Promise.resolve({ mode: 'smoke-demo' });
    }
    destroy() {}
    getState() {
      return { state: 'idle' };
    }
  }

  const app = bootstrapPlayGta6App({
    canvas,
    windowObj,
    documentObj,
    fetchImpl: async () => makeMockResponse(new TextEncoder().encode('{}'), { status: 200 }),
    PgimPreloaderCtor: MockPreloader,
    BootOrchestratorCtor: MockOrchestrator,
    enableBootOrchestrator: true,
    SessionControllerCtor: MockSession,
    autoStart: false,
  });

  // Register a reclaim hook and manually unregister it before destroy()
  const unregister = app.registerReclaimHook(() => {
    reclaimRunCount += 1;
  });
  unregister();
  // Calling unregister twice is safe
  unregister();

  // Start boot, then destroy while BootOrchestrator.start() is still pending
  const startPromise = app.start();
  await new Promise((r) => setTimeout(r, 5));
  await app.destroy();
  // Idempotent second destroy()
  await app.destroy();

  resolveOrchestratorStart({ phase: 'LAUNCHING_RUNTIME', status: {} });
  await startPromise;

  // Owned PgimPreloader disposed; session.start() never called after destroy; unregistered hook never ran
  assert.ok(disposeCalls >= 1);
  assert.equal(sessionStarts, 0);
  assert.equal(reclaimRunCount, 0);
});

test('run_smoke_demo computeFrameBudgetSummary uses Float64Array sort accurately and handles re-entrant stop inside rAF', () => {
  const samples = [20.5, 16.0, 16.6, 15.2, 33.4, 16.7, 16.1, 16.4, 17.0, 16.2];
  const summary = computeFrameBudgetSummary(samples, { frameBudgetMs: 16.6667 });
  assert.equal(summary.sampleCount, 10);
  assert.equal(summary.minFrameMs, 15.2);
  assert.equal(summary.maxFrameMs, 33.4);
  assert.equal(summary.p95FrameMs, 33.4);
  assert.ok(summary.avgFrameMs > 18 && summary.avgFrameMs < 19);
  assert.equal(summary.framesOverBudget, 4); // 16.7, 17.0, 20.5, 33.4 exceed 16.6667
  assert.equal(summary.framesWithinBudget, 6);

  // Also test Float64Array typed-array input directly
  const typedSummary = computeFrameBudgetSummary(new Float64Array(samples), { frameBudgetMs: 16.6667 });
  assert.deepEqual(typedSummary, summary);

  // Re-entrant stop inside requestAnimationFrame must leave _rafId === null
  const device = {
    limits: { maxTextureDimension2D: 4096 },
    lost: new Promise(() => {}),
    createBuffer: () => ({ destroy() {} }),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {},
        setBindGroup() {},
        setVertexBuffer() {},
        setIndexBuffer() {},
        setViewport() {},
        setScissorRect() {},
        draw() {},
        drawIndexed() {},
        end() {},
      }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const canvas = {
    width: 640,
    height: 360,
    getContext: () => ({
      configure() {},
      unconfigure() {},
      getCurrentTexture: () => ({ createView: () => ({}) }),
    }),
  };

  let runner;
  runner = new SmokeDemoRunner({
    device,
    canvas,
    width: 640,
    height: 360,
    raf(cb) {
      // Simulate synchronous re-entrant callback that stops the runner immediately
      runner.stop();
      void cb;
      return 42;
    },
    cancelRaf() {},
  });
  runner.start();
  assert.equal(runner._rafHandle, null);
  assert.equal(runner._running, false);
  runner.destroy();
  runner.destroy(); // idempotent
});
