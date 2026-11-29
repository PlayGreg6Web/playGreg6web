import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import * as hudConstants from '../web/ui/hud_constants.js';
import * as hudFormatters from '../web/ui/hud_formatters.js';
import * as hudPlayability from '../web/ui/hud_playability.js';
import * as hudControllerMod from '../web/ui/hud_controller.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const UI_DIR = path.join(REPO_ROOT, 'web', 'ui');

test('extracted ESM modules exist, form a strict acyclic DAG, and substantially shrink hud_controller.js', () => {
  const constantsSrc = fs.readFileSync(path.join(UI_DIR, 'hud_constants.js'), 'utf8');
  const formattersSrc = fs.readFileSync(path.join(UI_DIR, 'hud_formatters.js'), 'utf8');
  const playabilitySrc = fs.readFileSync(path.join(UI_DIR, 'hud_playability.js'), 'utf8');
  const controllerSrc = fs.readFileSync(path.join(UI_DIR, 'hud_controller.js'), 'utf8');

  // hud_constants.js has zero imports.
  assert.doesNotMatch(constantsSrc, /\bimport\s+/);

  // hud_formatters.js imports hud_constants.js, never hud_playability.js or hud_controller.js.
  assert.match(formattersSrc, /from\s+['"]\.\/hud_constants\.js['"]/);
  assert.doesNotMatch(formattersSrc, /hud_playability\.js/);
  assert.doesNotMatch(formattersSrc, /hud_controller\.js/);

  // hud_playability.js imports hud_constants.js and hud_formatters.js, never hud_controller.js.
  assert.match(playabilitySrc, /from\s+['"]\.\/hud_constants\.js['"]/);
  assert.match(playabilitySrc, /from\s+['"]\.\/hud_formatters\.js['"]/);
  assert.doesNotMatch(playabilitySrc, /hud_controller\.js/);

  // hud_controller.js imports all three submodules and stays substantially reduced from 9,692 lines.
  assert.match(controllerSrc, /from\s+['"]\.\/hud_constants\.js['"]/);
  assert.match(controllerSrc, /from\s+['"]\.\/hud_formatters\.js['"]/);
  assert.match(controllerSrc, /from\s+['"]\.\/hud_playability\.js['"]/);
  assert.match(controllerSrc, /export class HudController\b/);

  const controllerLineCount = controllerSrc.split(/\r?\n/).length;
  assert.ok(
    controllerLineCount < 6000,
    `Expected hud_controller.js to be < 6000 lines after modularization, got ${controllerLineCount}`
  );
});

test('hud_controller.js preserves every named and default export with exact === reference identity', () => {
  const expectedConstantExports = [
    'AUDIO_OUTPUT_STATE',
    'BOOT_MODE',
    'DEFAULT_FILENAMES',
    'DEFAULT_MAX_VALIDATION_ERRORS',
    'DEFAULT_MIN_RENDER_INTERVAL_MS',
    'DEFAULT_TOGGLE_KEY',
    'DOMINANT_BOTTLENECK',
    'HIDDEN_HUD_MIN_RENDER_INTERVAL_MS',
    'HUD_ACTIONS',
    'INDIRECT_DISPATCH_MODE',
    'MAX_GPU_ADAPTER_LABEL_LENGTH',
    'MAX_VALIDATION_ERROR_MESSAGE_LENGTH',
    'PLAYABILITY_STATE',
  ];

  const expectedFormatterExports = [
    'formatAudioDrainedDurationSec',
    'formatAudioFrameCount',
    'formatAudioRingSummary',
    'formatAudioStatus',
    'formatBlackLoadingMs',
    'formatDiagnosticsSummary',
    'formatFirstVisibleFrameMs',
    'formatFpsDisplay',
    'formatFrameBudgetStatus',
    'formatGpuAdapter',
    'formatGuestAudioStatus',
    'formatIoMailboxLanes',
    'formatLoadingStatus',
    'formatMemoryStats',
    'formatOnePercentLowFps',
    'formatOpfsWarmBootStatus',
    'formatP99FrameMs',
    'formatPerfMetricsSummary',
    'formatZeroCopyUploads',
    'normalizeSwapchainColorMode',
    'safeJsonStringify',
    'sanitizeForJson',
    'sanitizeFps30ComplianceRate',
    'sanitizeGpuAdapterLabel',
    'sanitizeMailboxLanes',
    'sanitizePercentage',
    'sanitizeScriptedInputPreset',
    'sanitizeValidationErrorMessage',
  ];

  const expectedPlayabilityExports = [
    'normalizeAudioOutputState',
    'normalizeBootMode',
    'normalizeDominantBottleneck',
    'normalizeIndirectDispatchMode',
    'parseSideModuleProgressLabel',
  ];

  const expectedDirectExports = ['HudController', 'default', 'setTextIfChanged'];

  for (const name of expectedConstantExports) {
    assert.ok(name in hudConstants, `Missing ${name} in hud_constants.js`);
    assert.strictEqual(
      hudControllerMod[name],
      hudConstants[name],
      `Export identity mismatch for constant ${name}`
    );
  }

  for (const name of expectedFormatterExports) {
    assert.ok(name in hudFormatters, `Missing ${name} in hud_formatters.js`);
    assert.strictEqual(
      hudControllerMod[name],
      hudFormatters[name],
      `Export identity mismatch for formatter ${name}`
    );
  }

  for (const name of expectedPlayabilityExports) {
    assert.ok(name in hudPlayability, `Missing ${name} in hud_playability.js`);
    assert.strictEqual(
      hudControllerMod[name],
      hudPlayability[name],
      `Export identity mismatch for playability helper ${name}`
    );
  }

  assert.strictEqual(hudControllerMod.default, hudControllerMod.HudController);
  assert.strictEqual(typeof hudControllerMod.setTextIfChanged, 'function');

  const expectedAll = [
    ...expectedConstantExports,
    ...expectedFormatterExports,
    ...expectedPlayabilityExports,
    ...expectedDirectExports,
  ].sort();
  assert.deepStrictEqual(Object.keys(hudControllerMod).sort(), expectedAll);
});

test('hud_constants.js exports frozen enums, limits, field key lists, and canonical metadata', () => {
  const frozenObjects = [
    hudConstants.BOOT_MODE,
    hudConstants.AUDIO_OUTPUT_STATE,
    hudConstants.INDIRECT_DISPATCH_MODE,
    hudConstants.DOMINANT_BOTTLENECK,
    hudConstants.PLAYABILITY_STATE,
    hudConstants.HUD_ACTIONS,
    hudConstants.DEFAULT_FILENAMES,
    hudConstants.BOOT_MODE_META,
    hudConstants.BOOT_MODE_META[hudConstants.BOOT_MODE.IDLE],
    hudConstants.BOOT_MODE_META[hudConstants.BOOT_MODE.SMOKE],
    hudConstants.BOOT_MODE_META[hudConstants.BOOT_MODE.REAL_WASM64],
    hudConstants.BOOT_MODE_ALIASES,
    hudConstants.AUDIO_OUTPUT_STATE_ALIASES,
    hudConstants.INDIRECT_DISPATCH_MODE_ALIASES,
    hudConstants.CORE_BOOT_MILESTONES,
    hudConstants.POST_PRESENT_BOOT_MILESTONES,
    hudConstants.BOOT_MILESTONES,
    hudConstants.BOOT_MILESTONE_TIMING_KEYS,
    hudConstants.SUPPORTED_DISPLAY_ELEMENTS,
    hudConstants.SUPPORTED_BUTTON_BINDINGS,
    hudConstants.FRAME_BUDGET_TELEMETRY_FIELD_KEYS,
    hudConstants.MEMORY_TELEMETRY_FIELD_KEYS,
    hudConstants.IO_TELEMETRY_FIELD_KEYS,
    hudConstants.OPFS_TELEMETRY_FIELD_KEYS,
    hudConstants.GPU_TELEMETRY_FIELD_KEYS,
    hudConstants.GUEST_AUDIO_TELEMETRY_FIELD_KEYS,
    hudConstants.AUDIO_TELEMETRY_FIELD_KEYS,
    hudConstants.PTHREAD_TELEMETRY_FIELD_KEYS,
  ];

  for (const obj of frozenObjects) {
    assert.strictEqual(Object.isFrozen(obj), true);
  }

  assert.throws(() => {
    hudConstants.BOOT_MODE.IDLE = 'tampered';
  }, TypeError);
  assert.throws(() => {
    hudConstants.PLAYABILITY_STATE.IN_GAME = 'tampered';
  }, TypeError);

  assert.strictEqual(hudConstants.DEFAULT_MAX_VALIDATION_ERRORS, 32);
  assert.strictEqual(hudConstants.MAX_VALIDATION_ERROR_MESSAGE_LENGTH, 256);
  assert.strictEqual(hudConstants.MAX_GPU_ADAPTER_LABEL_LENGTH, 96);
  assert.strictEqual(hudConstants.DEFAULT_TOGGLE_KEY, 'F3');
  assert.strictEqual(hudConstants.DEFAULT_MIN_RENDER_INTERVAL_MS, 0);
  assert.strictEqual(hudConstants.HIDDEN_HUD_MIN_RENDER_INTERVAL_MS, 500);
  assert.strictEqual(
    hudConstants.BOOT_MILESTONES.length,
    hudConstants.CORE_BOOT_MILESTONES.length + hudConstants.POST_PRESENT_BOOT_MILESTONES.length
  );
  assert.strictEqual(hudConstants.BOOT_MILESTONE_INDEX.get('PGIM_LOAD'), 0);
  assert.strictEqual(
    hudConstants.BOOT_MILESTONE_INDEX.get('IN_GAME'),
    hudConstants.BOOT_MILESTONES.length - 1
  );
});

test('hud_formatters.js sanitizes swapchain/tonemap tokens, JSON payloads, GPU labels, and validation errors', () => {
  // Swapchain / tonemap token formatting & derivation
  assert.strictEqual(hudFormatters.sanitizeSwapchainFormatToken(' BGRA8UNORM '), 'bgra8unorm');
  assert.strictEqual(hudFormatters.sanitizeSwapchainFormatToken('evil-format'), null);
  assert.strictEqual(hudFormatters.sanitizeToneMapModeToken(' ACES '), 'aces');
  assert.strictEqual(hudFormatters.sanitizeToneMapModeToken('filmic'), null);

  assert.strictEqual(hudFormatters.normalizeSwapchainColorMode('HDR_TONEMAP ACES'), 'hdr-tonemap-aces');
  assert.strictEqual(
    hudFormatters.normalizeSwapchainColorMode(null, { toneMapActive: true, toneMapMode: 'reinhard' }),
    'hdr-tonemap-reinhard'
  );
  assert.strictEqual(
    hudFormatters.normalizeSwapchainColorMode(null, { swapchainFormat: 'rgba16float' }),
    'hdr-linear'
  );
  assert.strictEqual(
    hudFormatters.normalizeSwapchainColorMode(null, { applySrgbEncode: true }),
    'srgb-encode'
  );
  assert.strictEqual(
    hudFormatters.normalizeSwapchainColorMode(null, { swapchainFormat: 'bgra8unorm-srgb' }),
    'sdr-srgb'
  );
  assert.strictEqual(
    hudFormatters.normalizeSwapchainColorMode(null, { swapchainFormat: 'bgra8unorm' }),
    'sdr-passthrough'
  );
  assert.strictEqual(hudFormatters.normalizeSwapchainColorMode('not-allowed', {}), null);

  // sanitizeForJson & safeJsonStringify handle BigInt, circular refs, TypedArray, Error, Date, throwing getters
  const cyclic = { ok: true, count: 42n, buf: new Uint8Array(8), when: new Date(0) };
  cyclic.self = cyclic;
  Object.defineProperty(cyclic, 'boom', {
    enumerable: true,
    get() {
      throw new Error('secret getter boom');
    },
  });
  const parsed = JSON.parse(hudFormatters.safeJsonStringify(cyclic, 0));
  assert.strictEqual(parsed.ok, true);
  assert.strictEqual(parsed.count, '42');
  assert.strictEqual(parsed.buf, '[TypedArray byteLength=8]');
  assert.strictEqual(parsed.when, '1970-01-01T00:00:00.000Z');
  assert.strictEqual(parsed.self, '[Circular]');
  assert.strictEqual(parsed.boom, '[Unreadable]');

  // Validation error & GPU adapter sanitization
  const rawErr = 'Error at /Users/dev/secret/path/shader.wgsl blob=0x' + 'ab'.repeat(32);
  const cleanErr = hudFormatters.sanitizeValidationErrorMessage(rawErr, 80);
  assert.ok(!cleanErr.includes('/Users/dev/secret'));
  assert.ok(cleanErr.includes('[REDACTED_BUFFER]'));
  assert.ok(cleanErr.length <= 80);

  assert.strictEqual(
    hudFormatters.sanitizeGpuAdapterLabel({ vendor: 'NVIDIA', architecture: 'Ada-Lovelace' }),
    'nvidia / ada-lovelace'
  );
  assert.strictEqual(
    hudFormatters.sanitizeGpuAdapterLabel('<script>alert(1)</script> Intel / Gen-12LP C:\\secret\\drv'),
    'intel / gen-12lp'
  );
  assert.strictEqual(hudFormatters.sanitizeScriptedInputPreset('menu_flow-5'), 'menu_flow-5');
  assert.strictEqual(hudFormatters.sanitizeScriptedInputPreset('../evil'), null);
});

test('hud_formatters.js formats bytes, rates, percentages, audio, perf, and snapshot payloads cleanly', () => {
  assert.strictEqual(hudFormatters.formatMemoryByteSize(512), '512 B');
  assert.strictEqual(hudFormatters.formatMemoryByteSize(2048), '2.0 KiB');
  assert.strictEqual(hudFormatters.formatMemoryByteSize(3 * 1024 * 1024), '3.0 MiB');
  assert.strictEqual(hudFormatters.formatMemoryByteSize(2 * 1024 * 1024 * 1024), '2.00 GiB');
  assert.strictEqual(hudFormatters.formatMemoryByteSize(-1), '');

  assert.strictEqual(
    hudFormatters.formatFrameBudgetStatus({ fps30ComplianceRate: 0.964, dominantBottleneck: 'gpu_bound' }),
    '30 FPS budget: 96.4% (gpu_bound)'
  );
  assert.strictEqual(
    hudFormatters.formatFrameBudgetStatus({ fps30ComplianceRate: 1.5, dominantBottleneck: 'bad_val' }),
    '30 FPS budget: 100%'
  );
  assert.strictEqual(hudFormatters.formatMemoryStats({ jsHeapUsedMb: 256, jsHeapTotalMb: 512 }), 'JS heap: 256 / 512 MB');
  assert.strictEqual(
    hudFormatters.formatIoMailboxLanes({ mailboxLanes: 8, activeMailboxLanes: 4, peakMailboxLanes: 8, rangeCacheHitRate: 0.942 }),
    'I/O: 4/8 lanes (peak 8, cache 94.2%)'
  );
  assert.strictEqual(
    hudFormatters.formatOpfsWarmBootStatus({ opfsHits: 18, opfsMisses: 2, bytesFromOpfs: 128 * 1024 * 1024 }),
    'OPFS warm-boot: 90% (18/20 hits, 128 MiB cached)'
  );
  assert.strictEqual(hudFormatters.formatAudioFrameCount(12_600_000), '12.6M frames');
  assert.strictEqual(hudFormatters.formatAudioDrainedDurationSec(480_000), 10);
  assert.strictEqual(
    hudFormatters.formatAudioRingSummary({ guestRingAttached: true, guestFramesDrained: 480_000, outputState: 'running' }),
    'Audio: ring attached (480.0K frames / 10.0s, active)'
  );
  assert.strictEqual(hudFormatters.formatFpsDisplay(0), '0.0');
  assert.strictEqual(hudFormatters.formatFpsDisplay(8.46), '8.5');
  assert.strictEqual(hudFormatters.formatFpsDisplay(59.6), '60');
  assert.strictEqual(
    hudFormatters.formatPerfMetricsSummary({ onePercentLowFps: 54, p99FrameMs: 18.4, zeroCopyUploads: 120 }),
    '1% low: 54 fps · p99: 18.4 ms · Bink2 zero-copy: 120'
  );

  // Crash report extra payload formatter merges HUD telemetry + panel fallback + sanitized caller extra
  const extra = hudFormatters.buildCrashReportExtraPayload({
    telemetrySnap: {
      memory: {
        jsHeapUsedMb: 128,
        jsHeapTotalMb: 512,
        liveBufferBytes: 1024,
        liveTextureBytes: null,
        peakBufferBytes: null,
        peakTextureBytes: null,
        stagingPoolBytes: null,
        totalLiveGpuBytes: null,
        vramBytes: null,
        wasmLinearMemoryBytes: 65536,
      },
      gpu: {
        swapchainFormat: 'bgra8unorm',
        swapchainColorMode: 'sdr-passthrough',
        rangedShaderReady: 12,
        rangedShaderFetches: 15,
        rangedShaderErrors: 0,
        asyncShaderPendingCount: 1,
        rangedPackActive: true,
      },
    },
    panelState: {
      gpuMemoryStats: { liveTextureBytes: 4096, totalLiveGpuBytes: 5120 },
      memoryStats: { vramBudgetUtilization: 0.25 },
    },
    validationErrorCount: 2,
    deduplicatedErrors: [{ type: 'validation', message: 'oops', occurrences: 2 }],
    callerExtra: { note: 99n },
  });
  assert.strictEqual(extra.memory_stats.liveBufferBytes, 1024);
  assert.strictEqual(extra.memory_stats.liveTextureBytes, 4096);
  assert.strictEqual(extra.memory_stats.vramBudgetUtilization, 0.25);
  assert.strictEqual(extra.gpuValidationErrors.totalCount, 2);
  assert.strictEqual(extra.gpuValidationErrors.uniqueCount, 1);
  assert.strictEqual(extra.note, '99');
});

test('hud_playability.js classifies playability states, bottlenecks, modes, and resists prototype keys', () => {
  // Mode & bottleneck normalizers including prototype-key safety
  assert.strictEqual(hudPlayability.normalizeBootMode('real-game'), hudConstants.BOOT_MODE.REAL_WASM64);
  assert.strictEqual(hudPlayability.normalizeBootMode('smoke-demo'), hudConstants.BOOT_MODE.SMOKE);
  assert.strictEqual(hudPlayability.normalizeBootMode('constructor'), hudConstants.BOOT_MODE.IDLE);
  assert.strictEqual(hudPlayability.normalizeBootMode('toString'), hudConstants.BOOT_MODE.IDLE);
  assert.strictEqual(hudPlayability.normalizeBootMode('__proto__'), hudConstants.BOOT_MODE.IDLE);

  assert.strictEqual(hudPlayability.normalizeDominantBottleneck('shader-compile-bound'), 'shader_compile_bound');
  assert.strictEqual(hudPlayability.normalizeDominantBottleneck('GPU BOUND'), 'gpu_bound');
  assert.strictEqual(hudPlayability.normalizeDominantBottleneck('constructor'), null);
  assert.strictEqual(hudPlayability.normalizeDominantBottleneck('unknown_thing'), null);

  assert.strictEqual(hudPlayability.normalizeAudioOutputState('playing'), 'active');
  assert.strictEqual(hudPlayability.normalizeAudioOutputState('headless_drain'), 'headless-drain');
  assert.strictEqual(hudPlayability.normalizeAudioOutputState('constructor'), 'suspended');

  assert.strictEqual(hudPlayability.normalizeIndirectDispatchMode('pg6-shard'), 'shard');
  assert.strictEqual(hudPlayability.normalizeIndirectDispatchMode('wasm_table'), 'table');
  assert.strictEqual(hudPlayability.normalizeIndirectDispatchMode('hasOwnProperty'), 'unknown');

  // Playability state classification
  assert.strictEqual(hudPlayability.resolvePlayabilityState(null), hudConstants.PLAYABILITY_STATE.BOOTING);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('D3D12_CREATE_DEVICE'), hudConstants.PLAYABILITY_STATE.BOOTING);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('FIRST_PRESENT'), hudConstants.PLAYABILITY_STATE.FIRST_PRESENT);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('FIRST_VISIBLE_FRAME'), hudConstants.PLAYABILITY_STATE.FIRST_PRESENT);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('START_SCREEN'), hudConstants.PLAYABILITY_STATE.START_SCREEN);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('INTRO_VIDEO'), hudConstants.PLAYABILITY_STATE.INTRO_VIDEO);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('MAIN_MENU'), hudConstants.PLAYABILITY_STATE.MAIN_MENU);
  assert.strictEqual(hudPlayability.resolvePlayabilityState('IN_GAME'), hudConstants.PLAYABILITY_STATE.IN_GAME);

  // Bottleneck & diagnostics threshold state resolvers
  assert.strictEqual(hudPlayability.resolveFrameBudgetState(null, null), '');
  assert.strictEqual(hudPlayability.resolveFrameBudgetState(0.5, 'gpu_bound'), 'err');
  assert.strictEqual(hudPlayability.resolveFrameBudgetState(0.9, 'within_budget'), 'warn');
  assert.strictEqual(hudPlayability.resolveFrameBudgetState(0.99, 'io_bound'), 'warn');
  assert.strictEqual(hudPlayability.resolveFrameBudgetState(0.99, 'within_budget'), 'ok');

  assert.strictEqual(hudPlayability.resolveMemoryState(null, null), '');
  assert.strictEqual(hudPlayability.resolveMemoryState(512, 2048), 'ok');
  assert.strictEqual(hudPlayability.resolveMemoryState(1024, 2048), 'warn');

  assert.strictEqual(hudPlayability.resolveIoMailboxState(null, null), '');
  assert.strictEqual(hudPlayability.resolveIoMailboxState(1, 90), 'warn');
  assert.strictEqual(hudPlayability.resolveIoMailboxState(8, 90), 'ok');
  assert.strictEqual(hudPlayability.resolveIoMailboxState(null, 40), 'info');
  assert.strictEqual(hudPlayability.resolveIoMailboxState(null, 65), 'ok');

  assert.strictEqual(hudPlayability.resolveOpfsWarmBootState(null, 0, 0), '');
  assert.strictEqual(hudPlayability.resolveOpfsWarmBootState(0, 0, 1), 'warn');
  assert.strictEqual(hudPlayability.resolveOpfsWarmBootState(25, 1, 0), 'info');
  assert.strictEqual(hudPlayability.resolveOpfsWarmBootState(80, 4, 0), 'ok');

  // Milestone & progress log parsers
  assert.deepStrictEqual(
    hudPlayability.extractBootMilestoneFromText('Boot 66.7%: D3D12_CREATE_DEVICE'),
    { stage: 'D3D12_CREATE_DEVICE', progressPct: 66.7 }
  );
  assert.strictEqual(hudPlayability.extractBootMilestoneFromText('MAIN_MENU failed with error'), null);
  assert.deepStrictEqual(
    hudPlayability.parseSideModuleProgressLabel('Split-module Wasm64 layout detected (5 side modules).'),
    { kind: 'layout', sideModuleCount: 5 }
  );
  assert.deepStrictEqual(
    hudPlayability.parseSideModuleProgressLabel('Loading Wasm side module (/abs/host/guest_part_2.wasm?v=1)...'),
    { kind: 'module', moduleName: 'guest_part_2.wasm' }
  );
});

test('hud_playability.js standalone state & validation reducers produce exact telemetry and boot snapshots', () => {
  let now = 1000;
  const state = hudPlayability.createHudPlayabilityState({ now: () => now, bootMode: 'real-wasm64' });

  // Deduplication & summary reducers
  const e1 = hudPlayability.normalizeValidationErrorRecord(
    { type: 'out-of-memory', message: 'OOM on texture', timestampMs: 100 },
    1,
    128,
    () => now
  );
  const e2 = hudPlayability.normalizeValidationErrorRecord(
    { type: 'validation', message: 'Bind group mismatch', timestampMs: 200 },
    2,
    128,
    () => now
  );
  const e3 = hudPlayability.normalizeValidationErrorRecord(
    { type: 'validation', message: 'Bind group mismatch', timestampMs: 350 },
    3,
    128,
    () => now
  );
  const dedup = hudPlayability.deduplicateValidationErrors([e1, e2, e3]);
  assert.strictEqual(dedup.length, 2);
  assert.strictEqual(dedup[0].message, 'Bind group mismatch');
  assert.strictEqual(dedup[0].occurrences, 2);
  assert.strictEqual(dedup[0].firstSeenMs, 200);
  assert.strictEqual(dedup[0].lastSeenMs, 350);

  const valSummary = hudPlayability.buildValidationSummary([e1, e2, e3], 3, 32);
  assert.strictEqual(valSummary.hasErrors, true);
  assert.strictEqual(valSummary.count, 3);
  assert.strictEqual(valSummary.latestMessage, 'Bind group mismatch');

  // Structured telemetry ingestion + boot milestone advancement + rolling FPS
  assert.strictEqual(
    hudPlayability.applyBootStageState(state, { stage: 'FIRST_PRESENT', elapsedMs: 1200 }),
    true
  );
  assert.strictEqual(
    hudPlayability.applyBootStageState(state, { stage: 'MAIN_MENU', elapsedMs: 4200 }),
    true
  );
  // Regression to earlier milestone is ignored without allowReset
  assert.strictEqual(hudPlayability.applyBootStageState(state, { stage: 'TLS_INIT' }), false);

  hudPlayability.recordLiveFramesState(state, 10, { timestampMs: 1000 });
  now = 2000;
  hudPlayability.recordLiveFramesState(state, 70, { timestampMs: 2000 });

  const changed = hudPlayability.applyStructuredTelemetryState(state, {
    gpu: {
      realPackDrawCount: 150,
      fallbackDrawCount: 2,
      gpuAdapter: 'AMD / RDNA3',
      swapchainFormat: 'rgba16float',
      toneMapMode: 'aces',
      toneMapActive: true,
    },
    frameBudget: { fps30ComplianceRate: 0.98, dominantBottleneck: 'within_budget' },
    memory: { jsHeapUsedMb: 320, jsHeapTotalMb: 1024, liveBufferBytes: 1048576, liveTextureBytes: 2097152 },
    io: { mailboxLanes: 8, activeMailboxLanes: 6, rangeCacheHitRate: 0.85 },
    opfs: { opfsHits: 9, opfsMisses: 1, bytesFromOpfs: 10 * 1024 * 1024 },
    audio: { outputState: 'active', guestRingAttached: true, guestFramesDrained: 96000 },
    pthread: { pthreadActiveCount: 8, pthreadPeakCount: 16, indirectDispatch: 'shard' },
  });
  assert.strictEqual(changed, true);

  const telemetry = hudPlayability.buildTelemetrySnapshot(state);
  assert.strictEqual(telemetry.gpu.fps, 60);
  assert.strictEqual(telemetry.gpu.swapchainColorMode, 'hdr-tonemap-aces');
  assert.strictEqual(telemetry.gpu.gpuAdapter, 'amd / rdna3');
  assert.strictEqual(telemetry.frameBudget.state, 'ok');
  assert.strictEqual(telemetry.memory.totalLiveGpuBytes, 3145728);
  assert.strictEqual(telemetry.io.state, 'ok');
  assert.strictEqual(telemetry.opfs.opfsHitRatePct, 90);
  assert.strictEqual(telemetry.pthread.statusText, 'Threads: 8/16 [shard]');

  const sideModules = hudFormatters.formatSideModuleProgressSnapshot({
    sideModuleCount: 4,
    loadedSideModuleCount: 4,
    loadedSideModuleNames: ['a.wasm', 'b.wasm', 'c.wasm', 'd.wasm'],
    currentSideModule: 'd.wasm',
  });
  const bootStatus = hudPlayability.buildBootStatusSnapshot(state, {
    bootMode: hudConstants.BOOT_MODE.REAL_WASM64,
    sideModules,
    validation: hudPlayability.buildValidationSummary([], 0, 32),
    telemetry,
  });
  assert.strictEqual(bootStatus.playabilityState, hudConstants.PLAYABILITY_STATE.MAIN_MENU);
  assert.strictEqual(bootStatus.bootMilestoneTimings.firstPresentMs, 1200);
  assert.strictEqual(bootStatus.bootMilestoneTimings.bootToMainMenuMs, 4200);
  assert.strictEqual(bootStatus.isRealWasm64, true);
  assert.strictEqual(bootStatus.statusLevel, 'ok');
});
