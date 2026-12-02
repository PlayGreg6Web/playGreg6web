import test from 'node:test';
import assert from 'node:assert/strict';

import { createDiagnosticsSnapshotsController } from '../web/bootstrap/diagnostics_snapshots.js';
import { createGpuTelemetryController } from '../web/bootstrap/gpu_telemetry.js';
import { createWorkerTelemetryRouter } from '../web/bootstrap/worker_telemetry_router.js';
import {
  BootTracer,
  DEFAULT_MAX_TRAP_SIGNATURES,
  DEFAULT_MAX_UNRESOLVED_IMPORTS,
  TRAP_KIND,
} from '../web/telemetry/boot_tracer.js';
import {
  CrashReporter,
  formatGitHubIssueMarkdown,
  sanitizeString,
  sanitizeValue,
} from '../web/telemetry/crash_report.js';
import { PerfMonitor } from '../web/telemetry/perf_monitor.js';

function createBootstrapHarness({ performanceObj = null, nowMs = 1000 } = {}) {
  let clockMs = nowMs;
  const now = () => clockMs;
  const epochNow = () => 1700000000000 + clockMs;
  const setClock = (ms) => {
    clockMs = ms;
  };

  const state = {
    session: null,
    bootOrchestrator: null,
    destroyed: false,
    activeSmokeRunner: null,
    latestDiscoveredBootAssets: { sideModuleCount: 0, sideModuleUrls: [] },
    activeDumpConfig: { dumpPipelines: false, allowDumpWrites: false },
    configuredInputScript: null,
    activeInputScript: null,
    validationErrorCount: 0,
    recentValidationErrors: [],
    latestPanelFrameStats: undefined,
    latestPanelFallbackStats: undefined,
    latestPanelMissingShaders: undefined,
    latestPanelRenderStateStats: undefined,
    latestPanelPipelineDiagnostics: undefined,
    wgpuFramesPresented: 0,
    splashFramesPresented: 0,
    firstPresentNotified: false,
    firstVisibleFrameNotified: false,
    sawExplicitVisibleFrameGate: false,
    latestFastBootPlan: null,
    latestQuotaEviction: null,
    latestIoWorkerStats: null,
    latestRuntimeDiagnostics: null,
    fallbackReclaimRuns: 0,
    fallbackReclaimFailures: 0,
    fallbackLastReclaimReason: null,
    fallbackLastReclaimAtMs: null,
    gpuTelemetry: {
      realPackDrawCount: 0,
      fallbackDrawCount: 0,
      presentCount: 0,
      unboundBindGroupCount: 0,
      skippedDrawCount: 0,
      lastValidationErrorCode: null,
      lastValidationErrorMessage: null,
      gpuAdapter: null,
      hasVisibleContent: false,
      firstVisibleFrameMs: null,
      blackLoadingMs: null,
      loadingAssets: false,
      swapchainProbeCount: 0,
      swapchainProbeInFlight: false,
      swapchainProbeSupported: null,
      swapchainProbeErrorCount: 0,
      swapchainProbeTimeoutCount: 0,
      lastSampledMaxLuma: 0,
      suppressedBlackFrames: 0,
      coalescedPresents: 0,
      oversizedWgslFallbacks: 0,
      deviceLostCount: 0,
      deviceRecoveredCount: 0,
      gpuStallWarnCount: 0,
      rangedPackActive: null,
      rangedShaderReady: 0,
      rangedShaderFetches: 0,
      rangedShaderErrors: 0,
      asyncShaderPendingCount: 0,
      hasSubgroups: null,
      subgroupMinSize: null,
      subgroupMaxSize: null,
      gpuMemory: null,
    },
    audioTelemetry: {
      hasReceivedStats: false,
      outputState: 'unknown',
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
      preferredShaderPackUrl: '/shaders/fallback.wgsl.pack',
    },
    perfTelemetry: {
      fps30ComplianceRate: null,
      dominantBottleneck: null,
      frameJitterMs: null,
      vramBudgetUtilization: null,
      bindGroupHitRate: null,
      jsHeapUsedMb: null,
      jsHeapTotalMb: null,
      mailboxLanes: null,
    },
    fastBootMilestones: {
      START_SCREEN: null,
      INTRO_VIDEO: null,
      MAIN_MENU: null,
      IN_GAME: null,
    },
  };

  const perfMonitor = new PerfMonitor({ now });
  const crashReporter = new CrashReporter({ now: epochNow });
  const bootTracer = new BootTracer({ now, emitConsoleError: false });
  const actions = {};
  const hudTargets = [];

  const diagnosticsCtrl = createDiagnosticsSnapshotsController({
    options: { performanceObj, attachGlobalHook: false },
    windowObj: {},
    perfMonitor,
    crashReporter,
    inputBridge: null,
    audioEngine: null,
    bootTracer,
    splashOverlay: null,
    pgimPreloader: null,
    resolvedHoldUntilVisible: false,
    resolvedSplashFadeOutMs: 220,
    resolveSanitizedPreferredShaderPackUrl: () => state.loaderTelemetry.preferredShaderPackUrl,
    state,
    actions,
  });

  const gpuTelemetryCtrl = createGpuTelemetryController({
    options: {},
    hud: null,
    perfMonitor,
    crashReporter,
    sessionCrashAdapter: null,
    inputBridge: null,
    bootTracer,
    splashOverlay: null,
    gpuBootPanel: null,
    resolvedHoldUntilVisible: false,
    now,
    epochNow,
    resolveHudTargets: () => hudTargets,
    state,
    actions,
  });

  const workerRouter = createWorkerTelemetryRouter({
    windowObj: {},
    hud: null,
    perfMonitor,
    bootTracer,
    splashOverlay: null,
    gpuBootPanel: null,
    now,
    bootStartedAtMs: 0,
    isHudHidden: () => false,
    resolveHudTargets: () => hudTargets,
    resolveSanitizedPreferredShaderPackUrl: () => state.loaderTelemetry.preferredShaderPackUrl,
    state,
    actions,
  });

  Object.assign(actions, {
    resolveFramesPresented: diagnosticsCtrl.resolveFramesPresented,
    sampleJsHeapMemory: diagnosticsCtrl.sampleJsHeapMemory,
    notifyFirstPresent: () => {
      state.firstPresentNotified = true;
    },
    notifyFirstVisibleFrame: () => {
      state.firstVisibleFrameNotified = true;
      state.gpuTelemetry.hasVisibleContent = true;
    },
    reclaimSoftMemory: async () => ({ ok: true }),
    safeUpdateGpuBootPanel: gpuTelemetryCtrl.safeUpdateGpuBootPanel,
    resetWasmPerfTracking: gpuTelemetryCtrl.resetWasmPerfTracking,
    recordRealWasmPerfUpdate: gpuTelemetryCtrl.recordRealWasmPerfUpdate,
    recordValidationError: gpuTelemetryCtrl.recordValidationError,
    handleGpuValidationErrorMessage: gpuTelemetryCtrl.handleGpuValidationErrorMessage,
    isSplashOverlayHolding: gpuTelemetryCtrl.isSplashOverlayHolding,
    recordGpuAdapter: gpuTelemetryCtrl.recordGpuAdapter,
    ingestGpuAdapterFromPayload: gpuTelemetryCtrl.ingestGpuAdapterFromPayload,
    updateSplashLoadingAssetsProgress: gpuTelemetryCtrl.updateSplashLoadingAssetsProgress,
    syncVisibleFrameFromTelemetry: gpuTelemetryCtrl.syncVisibleFrameFromTelemetry,
    handleSplashFramePresentedMessage: gpuTelemetryCtrl.handleSplashFramePresentedMessage,
    buildGpuStatsPayload: gpuTelemetryCtrl.buildGpuStatsPayload,
    forwardGpuStatsToObservers: gpuTelemetryCtrl.forwardGpuStatsToObservers,
    applyGpuStatsFields: gpuTelemetryCtrl.applyGpuStatsFields,
    handleGpuStatsMessage: gpuTelemetryCtrl.handleGpuStatsMessage,
    handleGpuTelemetryMessage: gpuTelemetryCtrl.handleGpuTelemetryMessage,
    ingestPerfAndIoTelemetry: workerRouter.ingestPerfAndIoTelemetry,
    ingestAudioRingTelemetry: workerRouter.ingestAudioRingTelemetry,
    ingestLoaderTelemetry: workerRouter.ingestLoaderTelemetry,
    ingestIoWorkerTelemetry: workerRouter.ingestIoWorkerTelemetry,
    handleWorkerMessage: workerRouter.handleWorkerMessage,
    syncFastBootMilestonesFromTracer: workerRouter.syncFastBootMilestonesFromTracer,
    recordFastBootMilestone: workerRouter.recordFastBootMilestone,
    feedBootLog: workerRouter.feedBootLog,
    notifyAudioRingGuestMilestone: () => {},
    getAudioRingController: () => null,
  });

  return {
    state,
    perfMonitor,
    crashReporter,
    bootTracer,
    diagnosticsCtrl,
    gpuTelemetryCtrl,
    workerRouter,
    setClock,
  };
}

test('#2419/#663 Iter 4: enriches worker memory_timeline jsHeapUsedBytes: 0 from main-thread performance.memory and preserves per-sample history', () => {
  const heapState = {
    usedJSHeapSize: 18 * 1024 * 1024,
    totalJSHeapSize: 32 * 1024 * 1024,
    jsHeapSizeLimit: 2048 * 1024 * 1024,
  };
  const h = createBootstrapHarness({
    performanceObj: { memory: heapState },
    nowMs: 1000,
  });

  // Tick 1: worker emits sample 0 with jsHeapUsedBytes: 0 (no performance.memory in Web Worker).
  const sample0 = {
    tMs: 1000,
    frame: 1,
    liveBindGroups: 4,
    liveTextures: 10,
    liveBuffers: 20,
    liveViews: 10,
    liveDummies: 1,
    vramBytes: 64 * 1024 * 1024,
    jsHeapUsedBytes: 0,
  };
  assert.equal(
    h.workerRouter.handleWorkerMessage({
      type: 'gpu-telemetry',
      pipelineDiagnostics: {
        liveRenderPipelines: 3,
        memory_timeline: {
          capacity: 64,
          sampleCount: 1,
          totalSamplesRecorded: 1,
          thinnedCount: 0,
          intervalMs: 1000,
          frameStride: 60,
          peak: { ...sample0 },
          latest: { ...sample0 },
          samples: [{ ...sample0 }],
          taggedSamples: [{ ...sample0, tag: 'first_present' }],
        },
      },
    }),
    true
  );

  // Tick 2: main-thread JS heap grows to 24.0 MiB / 40.5 MiB total; worker sends sample 0 + sample 1 (both still 0).
  h.setClock(5000);
  heapState.usedJSHeapSize = 24 * 1024 * 1024;
  heapState.totalJSHeapSize = Math.round(40.5 * 1024 * 1024);

  const sample1 = {
    tMs: 5000,
    frame: 60,
    liveBindGroups: 8,
    liveTextures: 14,
    liveBuffers: 28,
    liveViews: 14,
    liveDummies: 1,
    vramBytes: 64 * 1024 * 1024, // tied VRAM with sample0 -> peak should advance to higher JS heap!
    jsHeapUsedBytes: 0,
  };
  h.workerRouter.handleWorkerMessage({
    type: 'gpu-telemetry',
    pipelineDiagnostics: {
      liveRenderPipelines: 5,
      memory_timeline: {
        capacity: 64,
        sampleCount: 2,
        totalSamplesRecorded: 2,
        thinnedCount: 0,
        intervalMs: 1000,
        frameStride: 60,
        peak: { ...sample0 },
        latest: { ...sample1 },
        samples: [{ ...sample0 }, { ...sample1 }],
        taggedSamples: [{ ...sample0, tag: 'first_present' }],
      },
    },
  });

  const diag = h.diagnosticsCtrl.getDiagnosticsSnapshot();
  const bootTel = h.diagnosticsCtrl.getBootTelemetry();

  assert.equal(diag.jsHeapUsedMb, 24);
  assert.equal(diag.jsHeapTotalMb, 40.5);
  assert.equal(bootTel.jsHeapUsedMb, 24);
  assert.equal(bootTel.jsHeapTotalMb, 40.5);

  const mt = diag.memory_timeline;
  assert.ok(mt);
  assert.equal(mt.samples.length, 2);
  assert.equal(mt.samples[0].jsHeapUsedBytes, 18 * 1024 * 1024);
  assert.equal(mt.samples[1].jsHeapUsedBytes, 24 * 1024 * 1024);
  assert.equal(mt.latest.jsHeapUsedBytes, 24 * 1024 * 1024);
  assert.equal(mt.peak.jsHeapUsedBytes, 24 * 1024 * 1024);
  assert.equal(mt.peak.frame, 60);
  assert.equal(mt.taggedSamples[0].jsHeapUsedBytes, 18 * 1024 * 1024);
  assert.deepEqual(bootTel.gpu.memory_timeline, mt);
  assert.deepEqual(diag.pipelineDiagnostics.memory_timeline, mt);

  // Sync into CrashReporter and verify memory_timeline flows cleanly with real jsHeapUsedBytes.
  h.diagnosticsCtrl.syncCrashReporterDiagnostics();
  const report = h.crashReporter.buildReport();
  const crMt = report.bootDiagnostics.gpuTelemetry.memory_timeline;
  assert.ok(crMt);
  assert.equal(crMt.samples[0].jsHeapUsedBytes, 18 * 1024 * 1024);
  assert.equal(crMt.samples[1].jsHeapUsedBytes, 24 * 1024 * 1024);
  assert.equal(crMt.peak.jsHeapUsedBytes, 24 * 1024 * 1024);
  assert.equal(report.bootDiagnostics.gpuTelemetry.pipelineDiagnostics.memory_timeline.latest.jsHeapUsedBytes, 24 * 1024 * 1024);
});

test('#2419/#663 memory_timeline preserves positive worker jsHeapUsedBytes without unnecessary clones and handles non-Chromium/throwing performance.memory safely', () => {
  // Non-Chromium / throwing getter
  const throwingPerf = {
    get memory() {
      throw new Error('restricted');
    },
  };
  const hNoMem = createBootstrapHarness({ performanceObj: throwingPerf });
  const zeroTimeline = Object.freeze({
    capacity: 32,
    sampleCount: 1,
    totalSamplesRecorded: 1,
    thinnedCount: 0,
    intervalMs: 1000,
    frameStride: 60,
    peak: Object.freeze({ tMs: 500, frame: 1, vramBytes: 1024, jsHeapUsedBytes: 0 }),
    latest: Object.freeze({ tMs: 500, frame: 1, vramBytes: 1024, jsHeapUsedBytes: 0 }),
    samples: Object.freeze([Object.freeze({ tMs: 500, frame: 1, vramBytes: 1024, jsHeapUsedBytes: 0 })]),
  });
  hNoMem.workerRouter.handleWorkerMessage({
    type: 'gpu-telemetry',
    pipelineDiagnostics: { memory_timeline: zeroTimeline },
  });
  // Exact same object reference -> zero allocation when unavailable!
  assert.equal(hNoMem.diagnosticsCtrl.getDiagnosticsSnapshot().memory_timeline, zeroTimeline);
  assert.equal(hNoMem.diagnosticsCtrl.getDiagnosticsSnapshot().jsHeapUsedMb, null);

  // Worker already provides real positive jsHeapUsedBytes -> preserved verbatim with zero alloc!
  const hWithMem = createBootstrapHarness({
    performanceObj: { memory: { usedJSHeapSize: 99 * 1024 * 1024, totalJSHeapSize: 128 * 1024 * 1024 } },
  });
  const realTimeline = Object.freeze({
    capacity: 32,
    sampleCount: 1,
    totalSamplesRecorded: 1,
    thinnedCount: 0,
    intervalMs: 1000,
    frameStride: 60,
    peak: Object.freeze({ tMs: 500, frame: 1, vramBytes: 2048, jsHeapUsedBytes: 12345678 }),
    latest: Object.freeze({ tMs: 500, frame: 1, vramBytes: 2048, jsHeapUsedBytes: 12345678 }),
    samples: Object.freeze([Object.freeze({ tMs: 500, frame: 1, vramBytes: 2048, jsHeapUsedBytes: 12345678 })]),
  });
  hWithMem.workerRouter.handleWorkerMessage({
    type: 'gpu-telemetry',
    pipelineDiagnostics: { memory_timeline: realTimeline },
  });
  assert.equal(hWithMem.diagnosticsCtrl.getDiagnosticsSnapshot().memory_timeline, realTimeline);
  assert.equal(hWithMem.diagnosticsCtrl.getDiagnosticsSnapshot().memory_timeline.latest.jsHeapUsedBytes, 12345678);

  // Worker sending jsHeapUsedBytes: 0 on perf-stats must NOT suppress main-thread performance.memory sampling.
  hWithMem.workerRouter.handleWorkerMessage({
    type: 'perf-stats',
    jsHeapUsedBytes: 0,
    jsHeapTotalBytes: 0,
  });
  assert.equal(hWithMem.diagnosticsCtrl.getDiagnosticsSnapshot().jsHeapUsedMb, 99);
  assert.equal(hWithMem.diagnosticsCtrl.getDiagnosticsSnapshot().jsHeapTotalMb, 128);
});

test('#2419/#663 Native-grade diagnostics parity: layoutOverLimit, shaderModuleLru, texture_budget, binding_fallbacks, gpu_drop_table, ro_pack, st_spill, rect_list, bcpack, and swapchain_probe flow with zero drops', () => {
  const h = createBootstrapHarness({ nowMs: 2000 });

  // 1) Deliver gpu-telemetry with swapchain_probe, full renderStateDiagnostics, layoutOverLimit, shaderModuleLru, gpuMemory.
  h.workerRouter.handleWorkerMessage({
    type: 'gpu-telemetry',
    swapchainProbeCount: 14,
    swapchainProbeInFlight: false,
    swapchainProbeSupported: true,
    swapchainProbeErrorCount: 1,
    swapchainProbeTimeoutCount: 2,
    lastSampledMaxLuma: 196,
    suppressedBlackFrames: 4,
    coalescedPresents: 3,
    oversizedWgslFallbacks: 1,
    deviceLostCount: 0,
    deviceRecoveredCount: 0,
    gpuStallWarnCount: 2,
    rangedPackActive: true,
    hasSubgroups: true,
    subgroupMinSize: 32,
    subgroupMaxSize: 32,
    gpuMemory: {
      liveBufferBytes: 12 * 1024 * 1024,
      liveTextureBytes: 48 * 1024 * 1024,
      stagingPoolBytes: 4 * 1024 * 1024,
    },
    renderStateDiagnostics: {
      computeDispatchCount: 25,
      stageLimitLayoutSkips: 3,
      overLimitBindGroupLayouts: 4,
      overLimitPipelineLayouts: 2,
      remapLayoutsOverLimits: 1,
      remapOverLimitSkips: 5,
    },
    pipelineDiagnostics: {
      liveRenderPipelines: 10,
      drawnRenderPipelines: 7,
      layoutOverLimit: {
        layoutOverLimitPipelines: 3,
        overLimitBindGroupLayouts: 4,
        overLimitPipelineLayouts: 2,
        remapLayoutsOverLimits: 1,
        remapOverLimitSkips: 5,
        rowsDropped: 0,
        maxRows: 64,
        rows: [
          {
            vsHash: '0x1111222233334444',
            fsHash: '0x5555666677778888',
            csHash: null,
            stage: 'fragment',
            resourceType: 'sampled_textures',
            needed: 20,
            limit: 16,
            pipelines: 2,
            wgslSource: 'must-be-dropped',
          },
        ],
      },
      shaderModuleLru: {
        live: 128,
        evicted: 16,
        maxEntries: 256,
        hits: 900,
        misses: 144,
        liveWgslBytes: 512000,
        peakLive: 200,
        pinned: 8,
        rematerializations: 3,
        wgsl: 'must-be-dropped',
      },
    },
  });

  // 2) Deliver standalone runtime-diagnostics message with all Native-parity sections (including bridge_stats hoisting & bcpack).
  assert.equal(
    h.workerRouter.handleWorkerMessage({
      type: 'runtime-diagnostics',
      dstorage: {
        requests_completed: 50,
        bcpackRequests: 17,
        bcpackDecoded: 15,
        bcpack_tables_loaded: true,
        bcpack_formats: 'BC1, BC7',
      },
      texture_budget: { budget_mb: 2048, used_mb: 512, lru_evictions: 3 },
      binding_fallbacks: {
        total: 42,
        tracked: 2,
        unresolved_reasons: { no_descriptor_table: 30, shader_call_clobber: 12 },
      },
      gpu_drop_table: { tracked: 1, evicted: 0, entries: [{ hash: '0xabcdef01', draws: 9 }] },
      bridge_stats: {
        ro_pack: { slices_allocated: 33, live_slabs: 2, live_bytes: 2 * 1024 * 1024 },
        st_spill: { slices_allocated: 7, live_slabs: 1, live_bytes: 4 * 1024 * 1024 },
        rect_list_expanded: { pipeline_states: 4, draws_expanded: 19, draws_skipped: 1, draws_dropped: 0 },
      },
    }),
    true
  );

  // Verify diagnostics snapshot + boot telemetry before syncing CrashReporter.
  const diag = h.diagnosticsCtrl.getDiagnosticsSnapshot();
  const bootTel = h.diagnosticsCtrl.getBootTelemetry();

  assert.deepEqual(diag.swapchain_probe, {
    count: 14,
    inFlight: false,
    supported: true,
    errorCount: 1,
    timeoutCount: 2,
    lastSampledMaxLuma: 196,
    suppressedBlackFrames: 4,
  });
  assert.deepEqual(bootTel.gpu.swapchain_probe, diag.swapchain_probe);
  assert.equal(diag.layoutOverLimit.layoutOverLimitPipelines, 3);
  assert.equal(bootTel.gpu.layoutOverLimit.rows[0].vsHash, '0x1111222233334444');
  assert.equal(diag.shaderModuleLru.liveWgslBytes, 512000);
  assert.equal(bootTel.gpu.shaderModuleLru.rematerializations, 3);

  assert.equal(diag.runtimeDiagnostics.dstorage.bcpack_requests, 17);
  assert.equal(diag.runtimeDiagnostics.dstorage.bcpack_decoded, 15);
  assert.equal(diag.runtimeDiagnostics.texture_budget.used_mb, 512);
  assert.equal(diag.runtimeDiagnostics.binding_fallbacks.unresolved_reasons.no_descriptor_table, 30);
  assert.equal(diag.runtimeDiagnostics.binding_fallbacks.unresolved_reasons.shader_call_clobber, 12);
  assert.equal(diag.runtimeDiagnostics.gpu_drop_table.tracked, 1);
  assert.equal(diag.runtimeDiagnostics.ro_pack.slices_allocated, 33);
  assert.equal(diag.runtimeDiagnostics.st_spill.slices_allocated, 7);
  assert.equal(diag.runtimeDiagnostics.rect_list.pipelines, 4);
  assert.equal(diag.runtimeDiagnostics.rect_list.draws_expanded, 19);

  // 3) Sync into CrashReporter (even when framesPresented === 0!) and verify ZERO silent field drops!
  h.diagnosticsCtrl.syncCrashReporterDiagnostics();
  const report = h.crashReporter.buildReport();
  const gpuTel = report.bootDiagnostics.gpuTelemetry;
  const rtDiag = report.bootDiagnostics.runtimeDiagnostics;

  assert.ok(gpuTel, 'gpuTelemetry must be synced even before first present when diagnostics exist');
  assert.equal(gpuTel.swapchainProbeCount, 14);
  assert.equal(gpuTel.swapchainProbeSupported, true);
  assert.equal(gpuTel.swapchainProbeErrorCount, 1);
  assert.equal(gpuTel.swapchainProbeTimeoutCount, 2);
  assert.equal(gpuTel.lastSampledMaxLuma, 196);
  assert.equal(gpuTel.suppressedBlackFrames, 4);
  assert.deepEqual(gpuTel.swapchain_probe, diag.swapchain_probe);
  assert.equal(gpuTel.coalescedPresents, 3);
  assert.equal(gpuTel.oversizedWgslFallbacks, 1);
  assert.equal(gpuTel.gpuStallWarnCount, 2);
  assert.equal(gpuTel.rangedPackActive, true);
  assert.equal(gpuTel.hasSubgroups, true);
  assert.equal(gpuTel.subgroupMinSize, 32);
  assert.equal(gpuTel.gpuMemory.totalLiveGpuBytes, 64 * 1024 * 1024);

  assert.equal(gpuTel.renderStateStats.stageLimitLayoutSkips, 3);
  assert.equal(gpuTel.renderStateStats.overLimitBindGroupLayouts, 4);
  assert.equal(gpuTel.renderStateStats.overLimitPipelineLayouts, 2);
  assert.equal(gpuTel.renderStateStats.remapLayoutsOverLimits, 1);
  assert.equal(gpuTel.renderStateStats.remapOverLimitSkips, 5);

  assert.equal(gpuTel.layoutOverLimit.layoutOverLimitPipelines, 3);
  assert.equal(gpuTel.layoutOverLimit.rows[0].vsHash, '0x1111222233334444');
  assert.equal('wgslSource' in gpuTel.layoutOverLimit.rows[0], false);
  assert.equal(gpuTel.pipelineDiagnostics.layoutOverLimit.layoutOverLimitPipelines, 3);

  assert.equal(gpuTel.shaderModuleLru.live, 128);
  assert.equal(gpuTel.shaderModuleLru.evicted, 16);
  assert.equal(gpuTel.shaderModuleLru.liveWgslBytes, 512000);
  assert.equal('wgsl' in gpuTel.shaderModuleLru, false);
  assert.equal(gpuTel.pipelineDiagnostics.shaderModuleLru.rematerializations, 3);

  assert.equal(rtDiag.dstorage.bcpack_requests, 17);
  assert.equal(rtDiag.dstorage.bcpack_decoded, 15);
  assert.equal(rtDiag.texture_budget.budget_mb, 2048);
  assert.equal(rtDiag.binding_fallbacks.unresolved_reasons.no_descriptor_table, 30);
  assert.equal(rtDiag.binding_fallbacks.unresolved_reasons.shader_call_clobber, 12);
  assert.equal(rtDiag.gpu_drop_table.tracked, 1);
  assert.equal(rtDiag.ro_pack.slices_allocated, 33);
  assert.equal(rtDiag.st_spill.slices_allocated, 7);
  assert.equal(rtDiag.rect_list.pipelines, 4);
  assert.equal(rtDiag.rect_list.draws_expanded, 19);

  // Markdown report surfaces swapchain_probe, layoutOverLimit, and shaderModuleLru cleanly.
  const md = formatGitHubIssueMarkdown(report);
  assert.ok(md.includes('swapchainProbes=14'));
  assert.ok(md.includes('maxLuma=196'));
  assert.ok(md.includes('layoutOverLimitPipelines=3'));
  assert.ok(md.includes('shaderLru=128/256'));
  assert.ok(!md.includes('must-be-dropped'));
});

test('#2419/#663 CrashReporter strict sanitization: zero host paths, zero usernames, zero raw game WGSL/IR while preserving benign diagnostics', () => {
  // 1) Raw WGSL snippets in strings are redacted
  const wgslErr =
    'Shader compile failed: @group(0) @binding(1) var<storage, read_write> g_buf: array<u32>; @compute @workgroup_size(64, 1, 1) fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) { g_buf[id.x] = 42u; }';
  const cleanWgsl = sanitizeString(wgslErr);
  assert.ok(cleanWgsl.includes('[REDACTED_WGSL]'));
  assert.ok(!cleanWgsl.includes('g_buf'));
  assert.ok(!cleanWgsl.includes('cs_main'));

  const wgslStruct = 'struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };';
  const cleanStruct = sanitizeString(wgslStruct);
  assert.ok(cleanStruct.includes('[REDACTED_WGSL]'));
  assert.ok(!cleanStruct.includes('VSOut'));

  // 2) Raw LLVM IR is redacted
  const irDump =
    'target triple = "wasm64-unknown-emscripten"\ndefine internal void @sub_140001000(ptr %state) { entry: ret void }';
  const cleanIr = sanitizeString(irDump);
  assert.ok(cleanIr.includes('[REDACTED_IR]'));
  assert.ok(!cleanIr.includes('sub_140001000'));
  assert.ok(!cleanIr.includes('wasm64-unknown-emscripten'));

  // 3) Usernames and host env vars are redacted
  const envLeak = 'USERPROFILE=C:\\Users\\marcb LOGNAME=marcb HOMEPATH=\\Users\\marcb os_username=marcb';
  const cleanEnv = sanitizeString(envLeak);
  assert.ok(!cleanEnv.includes('marcb'));

  // 4) Benign short diagnostic strings remain intact!
  assert.equal(
    sanitizeString('Error while parsing WGSL: unknown identifier at 0x140001000'),
    'Error while parsing WGSL: unknown identifier at 0x140001000'
  );
  assert.equal(
    sanitizeString('@location(0) mismatch between vertex and fragment stages'),
    '@location(0) mismatch between vertex and fragment stages'
  );

  // 5) Sensitive/shader/IR keys in sanitizeValue() are redacted (plain objects & Maps)
  const sanitizedExtra = sanitizeValue({
    wgsl: '@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
    shaderSource: 'raw game shader body',
    llvmIr: 'define void @fn() { ret void }',
    disassembly: 'v_add_f32 v0, v1, v2',
    userprofile: 'C:\\Users\\secretuser',
    logname: 'secretuser',
    safeHash: '0xdeadbeefcafebabe',
  });
  assert.equal(sanitizedExtra.wgsl, '[REDACTED_WGSL]');
  assert.equal(sanitizedExtra.shaderSource, '[REDACTED_WGSL]');
  assert.equal(sanitizedExtra.llvmIr, '[REDACTED_IR]');
  assert.equal(sanitizedExtra.disassembly, '[REDACTED_IR]');
  assert.equal(sanitizedExtra.userprofile, '[REDACTED]');
  assert.equal(sanitizedExtra.logname, '[REDACTED]');
  assert.equal(sanitizedExtra.safeHash, '0xdeadbeefcafebabe');

  // 6) Oversized arrays and objects are bounded safely in sanitizeValue()
  const hugeArr = new Array(5000).fill(1);
  assert.equal(sanitizeValue(hugeArr).length, 2048);
  const hugeObj = {};
  for (let i = 0; i < 800; i += 1) hugeObj[`k${i}`] = i;
  assert.equal(Object.keys(sanitizeValue(hugeObj)).length, 512);

  // 7) Binary buffer summary works cleanly on Node 20 and Node 24 without .detached/.transfer()
  const buf = new Uint8Array(64);
  assert.deepEqual(sanitizeValue(buf), { type: 'Uint8Array', byteLength: 64 });
});

test('#2419/#663 Bounded history and clean lifecycle teardown across BootTracer, PerfMonitor, CrashReporter, and bootstrap controllers', () => {
  // 1) BootTracer bounds _signatures & _imports, prunes empty listener sets, and tears down on destroy()
  assert.equal(DEFAULT_MAX_TRAP_SIGNATURES, 1024);
  assert.equal(DEFAULT_MAX_UNRESOLVED_IMPORTS, 512);
  const tracer = new BootTracer({
    maxTraps: 8,
    maxTrapSignatures: 16,
    maxUnresolvedImports: 12,
    emitConsoleError: false,
  });
  for (let i = 0; i < 40; i += 1) {
    tracer.recordTrap({
      kind: TRAP_KIND.UNRESOLVED_IMPORT,
      guestVa: 0x140000000 + i * 4,
      dll: 'kernel32.dll',
      symbol: `MissingFn_${i}`,
      message: `unresolved kernel32.dll!MissingFn_${i}`,
    });
  }
  const summary = tracer.getSummary();
  assert.equal(summary.recentTraps.length, 8);
  assert.ok(summary.uniqueTrapCount <= 16, `expected <= 16 signatures, got ${summary.uniqueTrapCount}`);
  assert.ok(
    summary.unresolvedImports.length <= 12,
    `expected <= 12 imports, got ${summary.unresolvedImports.length}`
  );

  let receivedEvents = 0;
  const listener = () => {
    receivedEvents += 1;
  };
  tracer.addEventListener('custom', listener);
  tracer.dispatchEvent({ type: 'custom' });
  assert.equal(receivedEvents, 1);
  tracer.removeEventListener('custom', listener);
  assert.equal(tracer._eventListeners.has('custom'), false);

  tracer.addEventListener('custom', listener);
  tracer.destroy();
  assert.equal(tracer._eventListeners.size, 0);
  tracer.dispatchEvent({ type: 'custom' });
  assert.equal(receivedEvents, 1);

  // 2) PerfMonitor handles non-finite clock ticks, throwing HUD callback, and destroy()
  let perfClock = 100;
  let clearedId = null;
  let scheduledFn = null;
  const perf = new PerfMonitor({
    now: () => perfClock,
    setInterval: (fn) => {
      scheduledFn = fn;
      return 77;
    },
    clearInterval: (id) => {
      clearedId = id;
    },
  });
  perf.recordFrame(100);
  perfClock = Number.NaN;
  perf.recordFrame(); // non-finite clock must not poison _lastFrameTimestamp!
  const dt = perf.recordFrame(116);
  assert.equal(dt, 16);

  perf.attachHud({
    updateMetrics() {
      throw new Error('hud exploded');
    },
  });
  assert.doesNotThrow(() => scheduledFn());
  perf.destroy();
  assert.equal(clearedId, 77);
  assert.equal(perf.isHudAttached, false);
  assert.equal(perf.getTotalFrames(), 0);

  // 3) CrashReporter destroy() detaches global handlers and clears buffered logs/errors
  const listeners = new Map();
  const fakeTarget = {
    addEventListener: (k, fn) => listeners.set(k, fn),
    removeEventListener: (k, fn) => {
      if (listeners.get(k) === fn) listeners.delete(k);
    },
  };
  const cr = new CrashReporter();
  cr.attachGlobalHandlers(fakeTarget);
  cr.recordLog('info', 'test', 'hello');
  cr.recordError('runtime', new Error('boom'));
  assert.equal(listeners.size, 2);
  cr.destroy();
  assert.equal(listeners.size, 0);
  assert.equal(cr.isGlobalHandlersAttached, false);
  assert.equal(cr.logCount, 0);
  assert.equal(cr.errorCount, 0);

  // 4) Zero-alloc no-op ingestPerfAndIoTelemetry & post-destroy message rejection
  const h = createBootstrapHarness({
    performanceObj: { memory: { usedJSHeapSize: 16 * 1024 * 1024, totalJSHeapSize: 32 * 1024 * 1024 } },
    nowMs: 1000,
  });
  // First call samples heap; second call within throttle window with no perf fields returns frozen empty result.
  h.workerRouter.ingestPerfAndIoTelemetry({ type: 'frame-presented' }, { notifyHud: false, updatePanel: false });
  h.setClock(1016);
  const noopRes = h.workerRouter.ingestPerfAndIoTelemetry(
    { type: 'frame-presented' },
    { notifyHud: false, updatePanel: false }
  );
  assert.equal(noopRes.updated, false);
  assert.equal(noopRes.panelFieldUpdated, false);
  assert.equal(Object.isFrozen(noopRes), true);

  // Destroy state rejects late worker messages cleanly.
  h.state.destroyed = true;
  h.gpuTelemetryCtrl.destroy();
  h.workerRouter.destroy();
  assert.equal(
    h.workerRouter.handleWorkerMessage({
      type: 'gpu-telemetry',
      frameStats: { framesPresented: 999 },
    }),
    false
  );
  assert.equal(
    h.workerRouter.handleWorkerMessage({
      type: 'runtime-diagnostics',
      dstorage: { requests_completed: 999 },
    }),
    false
  );
  assert.equal(h.state.wgpuFramesPresented, 0);
  assert.equal(h.state.latestRuntimeDiagnostics, null);
});
