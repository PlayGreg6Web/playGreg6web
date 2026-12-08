// Unified browser application bootstrapper for playgta6web.
// Instantiates and connects CrashReporter, PerfMonitor, InputProfileManager,
// InputBridge, BrowserStorageManager, AudioEngine, RuntimeSessionController,
// SmokeDemoRunner (WebGPU G5 fallback), and Wasm64 loader worker lifecycle.
// Zero external dependencies; ES module compatible with Browser and Node.js.

import {
  DEFAULT_STATUS_URL,
  RuntimeSessionController,
  SESSION_MODE,
  SESSION_STATE,
} from './runtime/session_controller.js';
import { InputBridge } from './input/input_bridge.js';
import { InputProfileManager } from './input/input_profiles.js';
import { AudioEngine } from './audio/audio_engine.js';
import { BrowserStorageManager } from './storage/storage_manager.js';
import { PerfMonitor } from './telemetry/perf_monitor.js';
import { CrashReporter } from './telemetry/crash_report.js';
import { BootTracer } from './telemetry/boot_tracer.js';
import './workers/perf_profile.js';
import './bootstrap/gpu_budget_policy.js';

import {
  CONSOLE_WASM_LOG_PREFIX,
  DEFAULT_CANVAS_FORMAT,
  DEFAULT_DUMP_ENDPOINT,
  DEFAULT_LOADER_URL,
  DEFAULT_MAX_VALIDATION_ERRORS,
  DEFAULT_SHADER_PACK_URL,
  DEFAULT_SPLASH_FADE_OUT_MS,
  DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
  DEFAULT_STREAM_SHADERS_THRESHOLD_MB,
  DEFAULT_VIEWPORT_HEIGHT,
  DEFAULT_VIEWPORT_WIDTH,
  GUEST_RELAUNCH_MESSAGE_TYPE,
  MAX_GUEST_RELAUNCHES,
  MAX_STREAM_THRESHOLD_BYTES,
  MAX_STREAM_THRESHOLD_MB,
  MIN_STREAM_THRESHOLD_BYTES,
  buildPreloaderStreamOptions,
  createCapabilityProbe,
  defaultEpochNow,
  defaultNow,
  detectWasm64,
  extractBootAssetUrls,
  extractGpuAdapterFromLogLine,
  getQueryParamInsensitive,
  invokeFirstHook,
  isEventTargetLike,
  isPositiveFinite,
  normalizeIndirectDispatch,
  parseBcpackTablesOption,
  parseBcpackTablesQuery,
  parseBooleanQueryFlag,
  parseBootUrlOptions,
  parseConsoleWasmLogQuery,
  parseSplashHoldQuery,
  parseWebGpuFramePresentedLabel,
  pickBootUrl,
  resetGuestRelaunchCount,
  resolveBooleanOverride,
  resolveDefaultBootBase,
  resolveDefaultDataBase,
  resolveDefaultDocument,
  resolveDefaultFetch,
  resolveDefaultGameBase,
  resolveDefaultNavigator,
  resolveDefaultStorage,
  resolveDefaultWindow,
  resolveDumpConfigOverride,
  resolveInputScriptOverride,
  resolveInputScriptStartOptions,
  resolveStreamConfigOverride,
  sanitizeDiagnosticText,
  sanitizeFastBootPressureLevel,
  sanitizeInputScriptPreset,
  sanitizePositiveInt,
  sanitizeSideModuleUrls,
  sanitizeTelemetryUrl,
  shouldLogWebGpuPresentedFrame,
  shouldRelaunchGuest,
  shouldStreamConsoleWasmLogLine,
  toNonNegativeInt,
  toSafeNonNegativeInt,
} from './bootstrap/config_and_urls.js';
import {
  DEFAULT_MAX_DEVICE_PIXEL_RATIO,
  buildWorkerPerfInitPayloads,
  createDisplayAndPerfController,
  displayBoundsKey,
  resolveBootstrapPerfProfile,
  resolveDisplayBounds,
  resolveViewportMetrics,
} from './bootstrap/display_and_perf.js';
import { createGpuTelemetryController } from './bootstrap/gpu_telemetry.js';
import { createWorkerTelemetryRouter } from './bootstrap/worker_telemetry_router.js';
import { createDiagnosticsSnapshotsController } from './bootstrap/diagnostics_snapshots.js';
import {
  createAudioAndLifecycleController,
  createAudioRingManager,
} from './bootstrap/audio_and_lifecycle.js';
import {
  PlayGta6AppHandle,
  createRuntimeLaunchers,
  createSplashOverlayAdapter,
} from './bootstrap/runtime_launchers.js';

export {
  DEFAULT_CANVAS_FORMAT,
  DEFAULT_DUMP_ENDPOINT,
  DEFAULT_LOADER_URL,
  DEFAULT_MAX_VALIDATION_ERRORS,
  DEFAULT_SHADER_PACK_URL,
  DEFAULT_SPLASH_FADE_OUT_MS,
  DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
  DEFAULT_STREAM_SHADERS_THRESHOLD_MB,
  DEFAULT_VIEWPORT_HEIGHT,
  DEFAULT_VIEWPORT_WIDTH,
  GUEST_RELAUNCH_MESSAGE_TYPE,
  MAX_GUEST_RELAUNCHES,
  MAX_STREAM_THRESHOLD_BYTES,
  MAX_STREAM_THRESHOLD_MB,
  MIN_STREAM_THRESHOLD_BYTES,
  PlayGta6AppHandle,
  buildWorkerPerfInitPayloads,
  detectWasm64,
  extractBootAssetUrls,
  extractGpuAdapterFromLogLine,
  parseBcpackTablesOption,
  parseBcpackTablesQuery,
  parseBootUrlOptions,
  parseSplashHoldQuery,
  parseWebGpuFramePresentedLabel,
  resetGuestRelaunchCount,
  resolveBootstrapPerfProfile,
  resolveDefaultGameBase,
  resolveDisplayBounds,
  sanitizeInputScriptPreset,
  sanitizeSideModuleUrls,
  shouldLogWebGpuPresentedFrame,
  shouldRelaunchGuest,
};

const SIDE_MODULE_HOOKS = Object.freeze([
  'setSideModules',
  'updateSideModules',
  'onSideModulesDiscovered',
  'recordSideModules',
  'setSplitModuleInfo',
  'updateSplitModuleStatus',
]);
const FAST_BOOT_PLAN_HOOKS = Object.freeze(['setFastBootPlan', 'updateFastBootPlan']);

function hasOwnKeys(obj) {
  for (const key in obj) {
    if (Object.prototype.hasOwnProperty.call(obj, key)) {
      return true;
    }
  }
  return false;
}

/**
 * Bootstraps all core browser client subsystems for playgta6web and wires them into
 * a single testable `PlayGta6AppHandle`.
 *
 * @param {object} [options]
 * @param {Window|object|null} [options.windowObj]
 * @param {Document|object|null} [options.documentObj]
 * @param {Navigator|object|null} [options.navigatorObj]
 * @param {typeof fetch|null} [options.fetchImpl]
 * @param {HTMLCanvasElement|OffscreenCanvas|object|null} [options.canvas]
 * @param {object|null} [options.hud]
 * @param {Function|null} [options.webgpuAdapterFactory]
 * @param {Function|null} [options.createWasmWorker]
 * @param {string} [options.statusUrl='/api/status']
 * @param {string} [options.loaderUrl]
 * @param {string} [options.dataBase]
 * @param {string} [options.bootBase]
 * @param {string} [options.gameBase]
 * @param {string} [options.shaderPackUrl]
 * @param {string} [options.programManifestUrl]
 * @param {object|null} [options.gpuBootPanel]
 * @param {Element|object|null} [options.gpuBootPanelRoot]
 * @param {Function|null} [options.GpuBootPanelCtor]
 * @param {object} [options.gpuBootPanelOptions]
 * @param {boolean} [options.enableGpuBootPanel=true]
 * @param {string} [options.appVersion]
 * @param {string} [options.activeProfileId]
 * @param {boolean} [options.attachGlobalErrorHandlers=true]
 * @param {boolean} [options.autoResize=true]
 * @param {number} [options.hudIntervalMs]
 * @param {() => number} [options.now]
 * @param {() => number} [options.epochNow]
 * @param {(cb: (ts: number) => void) => any} [options.raf]
 * @param {(handle: any) => void} [options.cancelRaf]
 * @param {(fn: () => void, ms: number) => any} [options.setInterval]
 * @param {(id: any) => void} [options.clearInterval]
 * @param {Function|null} [options.capabilityProbe]
 * @param {object} [options.crashReporterOptions]
 * @param {object} [options.perfMonitorOptions]
 * @param {object} [options.inputProfileOptions]
 * @param {object} [options.inputBridgeOptions]
 * @param {object} [options.storageOptions]
 * @param {object} [options.audioOptions]
 * @param {object|null} [options.audioEngine]
 * @param {boolean} [options.holdUntilVisible]
 * @param {boolean} [options.defaultHoldUntilVisible=false]
 * @param {object} [options.smokeDemoOptions]
 * @returns {PlayGta6AppHandle}
 */
export function bootstrapPlayGta6App(options = {}) {
  if (options !== undefined && (options === null || typeof options !== 'object')) {
    throw new TypeError('bootstrapPlayGta6App options must be an object');
  }

  const hasExplicitWindow = options.windowObj !== undefined;
  const windowObj = resolveDefaultWindow(options);
  const documentObj = resolveDefaultDocument(options, windowObj);
  const navigatorObj = resolveDefaultNavigator(options, windowObj);
  const fetchImpl = resolveDefaultFetch(options, windowObj);

  const initialCanvas =
    options.canvas !== undefined
      ? options.canvas
      : documentObj && typeof documentObj.getElementById === 'function'
        ? documentObj.getElementById('viewport')
        : null;

  const hud =
    options.hud !== undefined
      ? options.hud
      : windowObj && windowObj.playgta6Hud
        ? windowObj.playgta6Hud
        : null;

  const webgpuAdapterFactory =
    options.webgpuAdapterFactory !== undefined ? options.webgpuAdapterFactory : null;
  const createWasmWorker =
    options.createWasmWorker !== undefined ? options.createWasmWorker : null;

  if (webgpuAdapterFactory !== null && typeof webgpuAdapterFactory !== 'function') {
    throw new TypeError('webgpuAdapterFactory must be a function or null');
  }
  if (createWasmWorker !== null && typeof createWasmWorker !== 'function') {
    throw new TypeError('createWasmWorker must be a function or null');
  }

  const now = typeof options.now === 'function' ? options.now : defaultNow;
  const epochNow =
    typeof options.epochNow === 'function'
      ? options.epochNow
      : typeof options.now === 'function'
        ? options.now
        : defaultEpochNow;

  const loaderUrl =
    typeof options.loaderUrl === 'string' && options.loaderUrl.length > 0
      ? options.loaderUrl
      : DEFAULT_LOADER_URL;
  const statusUrl =
    typeof options.statusUrl === 'string' && options.statusUrl.length > 0
      ? options.statusUrl
      : DEFAULT_STATUS_URL;
  const dataBase = resolveDefaultDataBase(options, windowObj);
  const explicitBootBase =
    typeof options.bootBase === 'string' && options.bootBase.length > 0 ? options.bootBase : null;
  const defaultBootBase = resolveDefaultBootBase(options, windowObj);
  const explicitGameBase =
    typeof options.gameBase === 'string' && options.gameBase.length > 0 ? options.gameBase : null;
  const defaultGameBase = resolveDefaultGameBase(options, windowObj);
  const explicitShaderPackUrl = pickBootUrl(
    options.shaderPackUrl,
    options.preferredShaderPackUrl,
    options.shaderPack,
    options.wgslPack
  );
  const explicitWgslSubgroupsPackUrl = pickBootUrl(
    options.wgslSubgroupsPackUrl,
    options.subgroupsShaderPackUrl,
    options.subgroupsPackUrl,
    options.wgslSubgroupsPack
  );
  const initialBootAssets = extractBootAssetUrls(options);
  let lastNotifiedSideModuleKey = null;

  const rawUrlSearch =
    options.urlSearch !== undefined
      ? options.urlSearch
      : windowObj && windowObj.location
        ? typeof windowObj.location.search === 'string'
          ? windowObj.location.search
          : typeof windowObj.location.href === 'string'
            ? windowObj.location.href
            : ''
        : '';
  const parsedUrlOptions = parseBootUrlOptions(rawUrlSearch);
  // The boot launcher sets ramProfile=low. Restrict it to the profiles supported
  // by both GPU resource owners before crossing the worker boundary.
  const memoryProfile = (() => {
    try {
      const qs = String(rawUrlSearch || '');
      const q = qs.indexOf('?');
      const params = new URLSearchParams(q >= 0 ? qs.slice(q + 1) : qs);
      const raw = options.memoryProfile ?? getQueryParamInsensitive(params, 'ramProfile');
      const name = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
      return ['default', 'balanced', 'high', 'low', 'low-ram', '16gb'].includes(name)
        ? name : null;
    } catch {
      return null;
    }
  })();
  const parsedSplashHold = parseSplashHoldQuery(rawUrlSearch);
  const parsedConsoleWasmLog = parseConsoleWasmLogQuery(rawUrlSearch);
  const consoleWasmLogEnabled =
    Object.prototype.hasOwnProperty.call(options, 'consoleWasmLog') &&
    options.consoleWasmLog !== undefined &&
    options.consoleWasmLog !== null
      ? resolveBooleanOverride(options.consoleWasmLog, parsedConsoleWasmLog)
      : parsedConsoleWasmLog;
  const bootLogConsole =
    options.consoleObj && typeof options.consoleObj.info === 'function'
      ? options.consoleObj
      : windowObj && windowObj.console && typeof windowObj.console.info === 'function'
        ? windowObj.console
        : typeof console !== 'undefined' && console && typeof console.info === 'function'
          ? console
          : null;
  const initialPerfResolution = resolveBootstrapPerfProfile({
    options,
    windowObj,
    navigatorObj,
    urlSearch: rawUrlSearch,
  });
  const externalIoWorker =
    options.ioWorker && typeof options.ioWorker === 'object' ? options.ioWorker : null;
  const externalGpuWorker =
    options.gpuWorker && typeof options.gpuWorker === 'object' ? options.gpuWorker : null;
  // #1077: `?opfsL2=0` bypasses the io_worker OPFS L2 hot-file cache (#1238). Off by default.
  const opfsL2Disabled = (() => {
    try {
      const qs = String(rawUrlSearch || '');
      const q = qs.indexOf('?');
      const params = new URLSearchParams(q >= 0 ? qs.slice(q + 1) : qs);
      return parseBooleanQueryFlag(getQueryParamInsensitive(params, 'opfsL2')) === false;
    } catch {
      return false;
    }
  })();
  const parsedBcpackTables = parseBcpackTablesQuery(rawUrlSearch);
  const resolvedBcpackTables =
    options.bcpackTables !== undefined
      ? parseBcpackTablesOption(options.bcpackTables)
      : parsedBcpackTables;
  // #2419: `?skipShaders=` / `?safeSkips=` (run_browser_boot.py --skip-shader / --safe-skips) feed the
  // GPU worker's shader quarantine. loader.js runs in a worker and cannot see the page URL, so they
  // travel in the init message (loader.js applySkipShadersToGpuInit); hashes are normalized there.
  const skipShaderQuery = (() => {
    try {
      const qs = String(rawUrlSearch || '');
      const q = qs.indexOf('?');
      const params = new URLSearchParams(q >= 0 ? qs.slice(q + 1) : qs);
      const hashes = [];
      let safeSkips = null;
      // #2419: browser pipeline warm list (web/workers/pipeline_warm_list.js) options for the GPU worker.
      let pipelineWarm = null;
      let pipelineWarmExport = null;
      let pipelineWarmPack = null; // ?pipelineWarmPack=0: skip the shader pack's <pack>.prewarm.pg6w list
      let pipelineWarmUrl = null;
      // #2419: opt-in lazy PSO compile (web/workers/lazy_pso_compile.js): 1/true or a DEMAND slot count 2..4.
      let lazyPso = null;
      // #2419: opt-in GPU submit breadcrumbs (web/workers/gpu_submit_breadcrumbs.js): 1/true or dispatches per submit.
      let gpuBreadcrumbs = null;
      // #2419: opt-in bind-group id lifecycle trace (web/workers/bind_group_lifecycle_trace.js).
      let bgTrace = null;
      // #2419: opt-in read-back / ring-drain stall trace (web/workers/readback_stall_trace.js).
      let rbTrace = null;
      // #2419: ?bgFastPath=0 turns off the worker's setBindGroup dedup and lazy replay-log bind groups.
      let bgFastPath = null;
      // #2419: ring drain slice in ms (web/workers/ring_drain_slicer.js); 0 turns slicing off.
      let drainSliceMs = null;
      // Opt-in 3D-world frame visual probe (web/workers/frame_visual_probe.js): ?visualProbe=1 / ?visual_probe=1.
      let visualProbe = null;
      // #2419: opt-in synchronous build of pending compute pipelines instead of skipping dispatches.
      let computeNoSkip = null;
      // #2419: opt-in WebGPU call timing (web/workers/gpu_call_timing.js).
      let gpuCallTiming = null, gpuObjLog = null, pipelineBudget = null, compilePriority = null; // #2419 gpu_call_timing / gpu_object_census / pipeline_memory_budget / compile_demand_priority
      // #2419: opt-in submit-size cap (web/workers/gpu_submit_cap.js): dispatches per submit, 1..64.
      let submitCap = null;
      let submitBatch = null; // gpu_submit_batch.js: chunk command buffers per submit, 2..64 (default 8, 0 = off)
      // #2419: opt-in per-pass GPU timestamps (web/workers/gpu_pass_timestamps.js): slow-pass threshold in ms.
      let gpuPassTime = null;
      // #2419: opt-in 1-frame backwards swapchain tracer (web/workers/frame_graph_tracer.js): ?frameGraphTrace=N.
      let frameGraphTrace = null;
      // #2419: opt-in shader-module churn counters (shader_module_churn.js) and worker WGSL budget in MiB.
      let shaderChurn = null;
      let shaderModuleMb = null;
      let wgslPackMeta = null;
      let remapCache = null, twinLazy = null; // #2419 ?twinLazy=0: eager texture-twin refresh instead of the default lazy one (web/workers/wgpu_twin_lazy_refresh.js)
      for (const [k, v] of params.entries()) {
        const lower = k.toLowerCase();
        if (['skipshaders', 'skip_shaders', 'skipshader', 'skip_shader'].includes(lower)) {
          hashes.push(v);
        } else if (lower === 'safeskips' || lower === 'safe_skips') {
          safeSkips = parseBooleanQueryFlag(v);
        } else if (lower === 'pipelinewarm') {
          pipelineWarm = parseBooleanQueryFlag(v);
        } else if (lower === 'pipelinewarmexport') {
          pipelineWarmExport = parseBooleanQueryFlag(v);
        } else if (lower === 'pipelinewarmpack') {
          pipelineWarmPack = parseBooleanQueryFlag(v);
        } else if (lower === 'lazypso') {
          lazyPso = /^[2-4]$/.test(v) ? Number(v) : parseBooleanQueryFlag(v);
        } else if (lower === 'gpubreadcrumbs') {
          gpuBreadcrumbs = /^\d{1,2}$/.test(v) && Number(v) > 1 ? Number(v) : parseBooleanQueryFlag(v);
        } else if (lower === 'bgtrace') {
          bgTrace = parseBooleanQueryFlag(v);
        } else if (lower === 'rbtrace') {
          rbTrace = parseBooleanQueryFlag(v);
        } else if (lower === 'bgfastpath') {
          bgFastPath = parseBooleanQueryFlag(v);
        } else if (lower === 'drainslicems' && /^\d{1,3}(\.\d+)?$/.test(v)) {
          drainSliceMs = Number(v);
        } else if (lower === 'visualprobe' || lower === 'visual_probe') {
          visualProbe = parseBooleanQueryFlag(v);
        } else if (lower === 'computenoskip' || lower === 'compute_no_skip') {
          computeNoSkip = parseBooleanQueryFlag(v);
        } else if (lower === 'gpucalltiming' || lower === 'gpu_call_timing') {
          gpuCallTiming = parseBooleanQueryFlag(v);
        } else if (lower === 'gpuobjlog') {
          gpuObjLog = parseBooleanQueryFlag(v);
        } else if (lower === 'compilepriority') {
          compilePriority = String(v).trim().toLowerCase() === 'demand' ? 'demand' : null;
        } else if (lower === 'pipelinebudget') {
          pipelineBudget = /^\d{1,6}$/.test(v) ? Number(v) : (parseBooleanQueryFlag(v) === false ? 0 : null);
        } else if (lower === 'submitcap' && /^\d{1,2}$/.test(v)) {
          submitCap = Number(v); // 0 = off (default 8, gpu_submit_cap.js)
        } else if (lower === 'submitbatch' && /^\d{1,2}$/.test(v)) {
          submitBatch = Number(v); // 0 / 1 = off (default 8, gpu_submit_batch.js)
        } else if (lower === 'gpupasstime' && /^\d{1,5}$/.test(v) && Number(v) > 0) {
          gpuPassTime = Number(v);
        } else if (lower === 'framegraphtrace' || lower === 'frame_graph_trace') {
          frameGraphTrace = /^\d{1,8}$/.test(v) && Number(v) > 0 ? Number(v) : parseBooleanQueryFlag(v);
        } else if (lower === 'twinlazy') { twinLazy = parseBooleanQueryFlag(v);
        } else if (lower === 'shaderchurn') {
          shaderChurn = parseBooleanQueryFlag(v);
        } else if (lower === 'shadermodulemb' && /^\d{1,4}$/.test(v) && Number(v) > 0) {
          shaderModuleMb = Number(v);
        } else if (lower === 'wgslpackmeta' && /^(0|1|verify)$/.test(v)) {
          wgslPackMeta = v;
        } else if (lower === 'remapcache' && /^\d{3,5}$/.test(v) && Number(v) >= 256 && Number(v) <= 65536) {
          remapCache = Number(v);
        } else if (lower === 'pipelinewarmurl' && /^\/[A-Za-z0-9._\/-]{1,200}$/.test(v) && !v.startsWith('//')) {
          pipelineWarmUrl = v;
        }
      }
      return { skipShaders: hashes.join(','), safeSkips, pipelineWarm, pipelineWarmExport, pipelineWarmPack, pipelineWarmUrl, lazyPso, gpuBreadcrumbs, bgTrace, rbTrace, bgFastPath, drainSliceMs, visualProbe, computeNoSkip, gpuCallTiming, gpuObjLog, pipelineBudget, compilePriority, submitCap, submitBatch, gpuPassTime, frameGraphTrace, shaderChurn, shaderModuleMb, wgslPackMeta, remapCache, twinLazy };
    } catch {
      return { skipShaders: '', safeSkips: null, pipelineWarm: null, pipelineWarmExport: null, pipelineWarmPack: null, pipelineWarmUrl: null, lazyPso: null, gpuBreadcrumbs: null, bgTrace: null, rbTrace: null, bgFastPath: null, drainSliceMs: null, visualProbe: null, computeNoSkip: null, gpuCallTiming: null, gpuObjLog: null, pipelineBudget: null, compilePriority: null, submitCap: null, submitBatch: null, gpuPassTime: null, frameGraphTrace: null, shaderChurn: null, shaderModuleMb: null, wgslPackMeta: null, remapCache: null, twinLazy: null };
    }
  })();
  const splashOverlayOptions =
    options.splashOverlayOptions && typeof options.splashOverlayOptions === 'object'
      ? options.splashOverlayOptions
      : {};
  let holdUntilVisibleExplicit = false;
  const resolvedHoldUntilVisible = (() => {
    if (
      Object.prototype.hasOwnProperty.call(options, 'holdUntilVisible') &&
      options.holdUntilVisible !== undefined &&
      options.holdUntilVisible !== null
    ) {
      holdUntilVisibleExplicit = true;
      return resolveBooleanOverride(options.holdUntilVisible, false);
    }
    if (
      Object.prototype.hasOwnProperty.call(splashOverlayOptions, 'holdUntilVisible') &&
      splashOverlayOptions.holdUntilVisible !== undefined &&
      splashOverlayOptions.holdUntilVisible !== null
    ) {
      holdUntilVisibleExplicit = true;
      return resolveBooleanOverride(splashOverlayOptions.holdUntilVisible, false);
    }
    if (parsedSplashHold !== null) {
      holdUntilVisibleExplicit = true;
      return parsedSplashHold;
    }
    if (
      Object.prototype.hasOwnProperty.call(options, 'defaultHoldUntilVisible') &&
      options.defaultHoldUntilVisible !== undefined &&
      options.defaultHoldUntilVisible !== null
    ) {
      return resolveBooleanOverride(options.defaultHoldUntilVisible, false);
    }
    return false;
  })();
  const baseInputScript = resolveInputScriptOverride(options, parsedUrlOptions.inputScript);
  const baseStreamConfig = resolveStreamConfigOverride(options, parsedUrlOptions);
  const baseDumpConfig = resolveDumpConfigOverride(options, parsedUrlOptions);
  const resolvedBootUrlOptions = Object.freeze({
    inputScript: baseInputScript,
    streamThresholdMb: baseStreamConfig.streamThresholdMb,
    streamThresholdBytes: baseStreamConfig.streamThresholdBytes,
    dumpPipelines: baseDumpConfig.dumpPipelines,
    allowDumpWrites: baseDumpConfig.allowDumpWrites,
    dumpEndpoint: baseDumpConfig.dumpEndpoint,
    splashHold: parsedSplashHold,
    holdUntilVisible: resolvedHoldUntilVisible,
    bcpackTables: resolvedBcpackTables,
    consoleWasmLog: consoleWasmLogEnabled,
  });

  const smokeDemoOptions =
    options.smokeDemoOptions && typeof options.smokeDemoOptions === 'object'
      ? options.smokeDemoOptions
      : {};
  const maxDevicePixelRatio = isPositiveFinite(options.maxDevicePixelRatio)
    ? options.maxDevicePixelRatio
    : isPositiveFinite(smokeDemoOptions.maxDevicePixelRatio)
      ? smokeDemoOptions.maxDevicePixelRatio
      : DEFAULT_MAX_DEVICE_PIXEL_RATIO;
  const swapchainOptions =
    options.swapchainOptions &&
    typeof options.swapchainOptions === 'object' &&
    !Array.isArray(options.swapchainOptions)
      ? { ...options.swapchainOptions }
      : null;
  const initialViewport = resolveViewportMetrics(initialCanvas, windowObj, {
    ...smokeDemoOptions,
    maxDevicePixelRatio,
  });

  // Shared mutable state container passed across extracted bootstrap controllers.
  const state = {
    canvas: initialCanvas,
    session: null,
    bootOrchestrator: null,
    destroyed: false,
    activeSmokeRunner: null,
    activeWasmHandle: null,
    activeWasmWorker: null,
    pendingPgimHandoff: null,
    canvasTransferredToOffscreen: false,
    transferredOffscreenCanvas: null,
    viewportWidth: initialViewport.width,
    viewportHeight: initialViewport.height,
    viewportDpr: initialViewport.dpr,
    activePerfProfile: initialPerfResolution.perfProfile,
    activeDisplayBounds: initialPerfResolution.displayBounds,
    lastSentDisplayBoundsKey: displayBoundsKey(initialPerfResolution.displayBounds),
    startOverrideShaderPackUrl: null,
    startOverrideWgslSubgroupsPackUrl: null,
    latestDiscoveredBootAssets: { ...initialBootAssets },
    activeStreamConfig: baseStreamConfig,
    activeDumpConfig: baseDumpConfig,
    configuredInputScript: baseInputScript,
    activeInputScript: null,
    validationErrorCount: 0,
    recentValidationErrors: [],
    latestPanelFrameStats: undefined,
    latestPanelFallbackStats: undefined,
    latestPanelMissingShaders: undefined,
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
      indirectDispatch: normalizeIndirectDispatch(
        options.indirectDispatch ?? options.dispatchMode ?? null
      ),
      pthreadSpawnedCount: toSafeNonNegativeInt(options.pthreadSpawnedCount, 0),
      pthreadActiveCount: toSafeNonNegativeInt(options.pthreadActiveCount, 0),
      pthreadPeakCount: toSafeNonNegativeInt(options.pthreadPeakCount, 0),
      pthreadLoadQueueDepth: toSafeNonNegativeInt(options.pthreadLoadQueueDepth, 0),
      preferredShaderPackUrl: sanitizeTelemetryUrl(
        pickBootUrl(options.preferredShaderPackUrl, options.shaderPackUrl)
      ),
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

  const bootStartedAtMs = now();

  function isHudHidden() {
    const ctrl =
      options.hudController ||
      (windowObj && typeof windowObj === 'object' ? windowObj.playgta6HudController : null);
    if (ctrl && typeof ctrl === 'object') {
      if (typeof ctrl.isVisible === 'function') {
        try {
          return ctrl.isVisible() === false;
        } catch {
          // Ignore optional visibility checks.
        }
      }
      if (typeof ctrl.visible === 'boolean') {
        return ctrl.visible === false;
      }
    }
    if (hud && typeof hud === 'object') {
      if (typeof hud.isVisible === 'function') {
        try {
          return hud.isVisible() === false;
        } catch {
          // Ignore optional visibility checks.
        }
      }
      if (typeof hud.visible === 'boolean') {
        return hud.visible === false;
      }
    }
    return false;
  }

  function resolveSanitizedPreferredShaderPackUrl() {
    let clean = sanitizeTelemetryUrl(state.startOverrideShaderPackUrl);
    if (clean) return clean;
    clean = sanitizeTelemetryUrl(explicitShaderPackUrl);
    if (clean) return clean;
    clean = sanitizeTelemetryUrl(state.loaderTelemetry.preferredShaderPackUrl);
    if (clean) return clean;
    clean = sanitizeTelemetryUrl(state.latestDiscoveredBootAssets.shaderPackUrl);
    if (clean) return clean;
    clean = sanitizeTelemetryUrl(DEFAULT_SHADER_PACK_URL);
    return clean || DEFAULT_SHADER_PACK_URL;
  }

  let cachedWinHudController = undefined;
  let cachedHudTargets = null;

  function resolveHudTargets() {
    const winCtrl =
      windowObj && typeof windowObj === 'object' ? windowObj.playgta6HudController : null;
    if (cachedHudTargets !== null && winCtrl === cachedWinHudController) {
      return cachedHudTargets;
    }
    cachedWinHudController = winCtrl;
    const targets = [];
    if (hud && typeof hud === 'object') {
      targets.push(hud);
    }
    if (
      options.hudController &&
      typeof options.hudController === 'object' &&
      !targets.includes(options.hudController)
    ) {
      targets.push(options.hudController);
    }
    if (winCtrl && typeof winCtrl === 'object' && !targets.includes(winCtrl)) {
      targets.push(winCtrl);
    }
    cachedHudTargets = targets;
    return targets;
  }

  function notifySideModulePreflight(assets) {
    if (state.destroyed || !assets || typeof assets !== 'object') {
      return;
    }
    const hasUrls = Array.isArray(assets.sideModuleUrls);
    const hasCount =
      typeof assets.sideModuleCount === 'number' && Number.isFinite(assets.sideModuleCount);
    if (!hasUrls && !hasCount) {
      return;
    }
    const urls = hasUrls ? assets.sideModuleUrls.slice() : [];
    const count = hasCount ? Math.max(0, Math.floor(assets.sideModuleCount)) : urls.length;
    const signature = `${count}|${urls.join(',')}`;
    if (signature === lastNotifiedSideModuleKey) {
      return;
    }
    lastNotifiedSideModuleKey = signature;

    const payload = Object.freeze({
      sideModuleCount: count,
      sideModuleUrls: Object.freeze(urls.slice()),
    });

    if (state.session) {
      invokeFirstHook(state.session, SIDE_MODULE_HOOKS, payload);
    }

    const hudTargets = resolveHudTargets();
    for (let i = 0; i < hudTargets.length; i += 1) {
      const target = hudTargets[i];
      const handled = invokeFirstHook(target, SIDE_MODULE_HOOKS, payload);
      if (!handled && target === hud && typeof target.updateMetrics === 'function') {
        try {
          target.updateMetrics({ sideModuleCount: count, sideModuleUrls: urls.slice() });
        } catch {
          // Ignore HUD metrics errors.
        }
      }
    }
  }

  // Forward-declared cross-controller dispatch table populated right after controllers are built.
  const actions = {};

  function recordDiscoveredBootAssets(payload) {
    if (!payload || typeof payload !== 'object') {
      return;
    }
    const fromDirect = extractBootAssetUrls(payload);
    const fromAssets = extractBootAssetUrls(payload.assets);
    const fromStatus = extractBootAssetUrls(payload.status || payload.serverStatus);
    const merged = { ...fromDirect, ...fromAssets, ...fromStatus };
    if (hasOwnKeys(merged)) {
      state.latestDiscoveredBootAssets = { ...state.latestDiscoveredBootAssets, ...merged };
      if (merged.sideModuleUrls !== undefined || merged.sideModuleCount !== undefined) {
        notifySideModulePreflight(state.latestDiscoveredBootAssets);
      }
    }
    const preferredFromPayload = sanitizeTelemetryUrl(
      pickBootUrl(
        payload.preferredShaderPackUrl,
        payload.status && payload.status.preferredShaderPackUrl,
        payload.serverStatus && payload.serverStatus.preferredShaderPackUrl,
        payload.assets && payload.assets.preferredShaderPackUrl,
        merged.shaderPackUrl
      )
    );
    if (preferredFromPayload) {
      state.loaderTelemetry.preferredShaderPackUrl = preferredFromPayload;
    }
    if (typeof actions.ingestLoaderTelemetry === 'function') {
      actions.ingestLoaderTelemetry(payload, { notify: false, parseLabel: false });
    }
  }

  function clearPendingPgimHandoff() {
    const pending = state.pendingPgimHandoff;
    state.pendingPgimHandoff = null;
    if (Array.isArray(pending)) {
      for (let i = 0; i < pending.length; i += 1) {
        if (pending[i] && typeof pending[i] === 'object') {
          pending[i].buffer = null;
        }
      }
    }
  }

  function resolveBootForwardFields(launchContext) {
    let fromOrchestrator = {};
    if (state.bootOrchestrator && typeof state.bootOrchestrator.getState === 'function') {
      try {
        const orchState = state.bootOrchestrator.getState();
        if (orchState && typeof orchState === 'object') {
          fromOrchestrator = {
            ...extractBootAssetUrls(orchState.assets),
            ...extractBootAssetUrls(orchState.status),
          };
        }
      } catch {
        // Ignore orchestrator state errors.
      }
    }
    const fromLaunchStatus = extractBootAssetUrls(launchContext && launchContext.serverStatus);
    const merged = {
      ...initialBootAssets,
      ...state.latestDiscoveredBootAssets,
      ...fromOrchestrator,
      ...fromLaunchStatus,
    };
    const fields = {
      ...(memoryProfile ? { memoryProfile } : {}),
      bootBase: explicitBootBase || merged.bootBase || defaultBootBase,
      gameBase: explicitGameBase || merged.gameBase || defaultGameBase,
      shaderPackUrl:
        state.startOverrideShaderPackUrl ||
        explicitShaderPackUrl ||
        merged.shaderPackUrl ||
        DEFAULT_SHADER_PACK_URL,
    };
    const wgslSubgroupsPackUrl =
      state.startOverrideWgslSubgroupsPackUrl ||
      explicitWgslSubgroupsPackUrl ||
      merged.wgslSubgroupsPackUrl ||
      null;
    if (wgslSubgroupsPackUrl) {
      fields.wgslSubgroupsPackUrl = wgslSubgroupsPackUrl;
    }
    if (typeof options.preferSubgroups === 'boolean') {
      fields.preferSubgroups = options.preferSubgroups;
    }
    if (merged.reflectionManifestUrl) {
      fields.reflectionManifestUrl = merged.reflectionManifestUrl;
    }
    if (merged.pgimUrl) {
      fields.pgimUrl = merged.pgimUrl;
    }
    if (merged.programManifestUrl) {
      fields.programManifestUrl = merged.programManifestUrl;
    }
    if (Array.isArray(merged.sideModuleUrls)) {
      fields.sideModuleUrls = merged.sideModuleUrls.slice();
    }
    if (typeof merged.sideModuleCount === 'number' && Number.isFinite(merged.sideModuleCount)) {
      fields.sideModuleCount = Math.max(0, Math.floor(merged.sideModuleCount));
    } else if (Array.isArray(fields.sideModuleUrls)) {
      fields.sideModuleCount = fields.sideModuleUrls.length;
    }
    if (
      state.activeStreamConfig &&
      isPositiveFinite(state.activeStreamConfig.streamThresholdBytes)
    ) {
      fields.streamThresholdBytes = state.activeStreamConfig.streamThresholdBytes;
    }
    if (state.activeDumpConfig && state.activeDumpConfig.dumpPipelines === true) {
      fields.dumpPipelines = true;
    }
    if (state.activeDumpConfig && state.activeDumpConfig.allowDumpWrites === true) {
      fields.allowDumpWrites = true;
      fields.dumpEndpoint = state.activeDumpConfig.dumpEndpoint || DEFAULT_DUMP_ENDPOINT;
    }
    if (state.latestFastBootPlan && state.latestFastBootPlan.recommendedSlabMaxBytes > 0) {
      fields.recommendedSlabMaxBytes = state.latestFastBootPlan.recommendedSlabMaxBytes;
    }
    const audioRingRetryOpts =
      options.audioRingRetry && typeof options.audioRingRetry === 'object'
        ? options.audioRingRetry
        : null;
    const resolvedAudioRingIntervalMs = sanitizePositiveInt(
      options.audioRingRetryIntervalMs !== undefined
        ? options.audioRingRetryIntervalMs
        : audioRingRetryOpts && audioRingRetryOpts.retryIntervalMs !== undefined
          ? audioRingRetryOpts.retryIntervalMs
          : undefined
    );
    const resolvedAudioRingMaxRetries = toNonNegativeInt(
      options.audioRingMaxRetries !== undefined
        ? options.audioRingMaxRetries
        : audioRingRetryOpts && audioRingRetryOpts.maxRetries !== undefined
          ? audioRingRetryOpts.maxRetries
          : undefined,
      null
    );
    const hasExplicitAudioRingAutoRetry =
      typeof options.audioRingAutoRetry === 'boolean' ||
      Boolean(audioRingRetryOpts && typeof audioRingRetryOpts.autoRetry === 'boolean');
    const resolvedAudioRingAutoRetry =
      typeof options.audioRingAutoRetry === 'boolean'
        ? options.audioRingAutoRetry
        : audioRingRetryOpts && typeof audioRingRetryOpts.autoRetry === 'boolean'
          ? audioRingRetryOpts.autoRetry
          : undefined;
    const hasExplicitAudioRingRetryOnNoExport =
      typeof options.audioRingRetryOnNoExport === 'boolean' ||
      Boolean(audioRingRetryOpts && typeof audioRingRetryOpts.retryOnNoExport === 'boolean');
    const resolvedAudioRingRetryOnNoExport =
      typeof options.audioRingRetryOnNoExport === 'boolean'
        ? options.audioRingRetryOnNoExport
        : audioRingRetryOpts && typeof audioRingRetryOpts.retryOnNoExport === 'boolean'
          ? audioRingRetryOpts.retryOnNoExport
          : undefined;
    if (resolvedAudioRingIntervalMs !== null) {
      fields.audioRingRetryIntervalMs = resolvedAudioRingIntervalMs;
    }
    if (resolvedAudioRingMaxRetries !== null) {
      fields.audioRingMaxRetries = resolvedAudioRingMaxRetries;
    }
    if (hasExplicitAudioRingAutoRetry) {
      fields.audioRingAutoRetry = resolvedAudioRingAutoRetry;
    }
    if (hasExplicitAudioRingRetryOnNoExport) {
      fields.audioRingRetryOnNoExport = resolvedAudioRingRetryOnNoExport;
    }
    if (typeof options.audioRingAutoPump === 'boolean') {
      fields.audioRingAutoPump = options.audioRingAutoPump;
    }
    if (opfsL2Disabled) {
      fields.opfsL2Enabled = false;
    }
    if (resolvedBcpackTables !== null) {
      fields.bcpackTables = resolvedBcpackTables;
    }
    if (skipShaderQuery.skipShaders) fields.skipShaders = skipShaderQuery.skipShaders;
    if (typeof skipShaderQuery.safeSkips === 'boolean') fields.safeSkips = skipShaderQuery.safeSkips;
    for (const k of ['pipelineWarm', 'pipelineWarmExport', 'pipelineWarmPack']) if (typeof skipShaderQuery[k] === 'boolean') fields[k] = skipShaderQuery[k];
    if (skipShaderQuery.pipelineWarmUrl) fields.pipelineWarmUrl = skipShaderQuery.pipelineWarmUrl;
    if (typeof skipShaderQuery.lazyPso === 'boolean' || typeof skipShaderQuery.lazyPso === 'number') fields.lazyPso = skipShaderQuery.lazyPso;
    if (typeof skipShaderQuery.gpuBreadcrumbs === 'boolean' || typeof skipShaderQuery.gpuBreadcrumbs === 'number') fields.gpuBreadcrumbs = skipShaderQuery.gpuBreadcrumbs;
    if (skipShaderQuery.bgTrace === true) fields.bgTrace = true;
    if (skipShaderQuery.rbTrace === true) fields.rbTrace = true;
    if (skipShaderQuery.bgFastPath === false) fields.bgFastPath = false;
    if (typeof skipShaderQuery.drainSliceMs === 'number') fields.drainSliceMs = skipShaderQuery.drainSliceMs;
    if (skipShaderQuery.computeNoSkip === true) fields.computeNoSkip = true;
    if (typeof skipShaderQuery.submitCap === 'number') fields.submitCap = skipShaderQuery.submitCap;
    if (typeof skipShaderQuery.submitBatch === 'number') fields.submitBatch = skipShaderQuery.submitBatch;
    if (skipShaderQuery.shaderChurn === true) fields.shaderChurn = true; if (skipShaderQuery.twinLazy === false) fields.twinLazy = false;
    if (typeof skipShaderQuery.gpuPassTime === 'number') fields.gpuPassTime = skipShaderQuery.gpuPassTime;
    if (typeof skipShaderQuery.frameGraphTrace === 'number' || skipShaderQuery.frameGraphTrace === true) fields.frameGraphTrace = skipShaderQuery.frameGraphTrace;
    if (typeof skipShaderQuery.shaderModuleMb === 'number') fields.shaderModuleMb = skipShaderQuery.shaderModuleMb;
    if (typeof skipShaderQuery.wgslPackMeta === 'string') fields.wgslPackMeta = skipShaderQuery.wgslPackMeta; // #2419 ?wgslPackMeta=0|1|verify
    if (typeof skipShaderQuery.remapCache === 'number') fields.remapCache = skipShaderQuery.remapCache;
    if (skipShaderQuery.gpuCallTiming === true) fields.gpuCallTiming = true;
    if (skipShaderQuery.gpuObjLog === true) fields.gpuObjLog = true; if (typeof skipShaderQuery.pipelineBudget === 'number') fields.pipelineBudget = skipShaderQuery.pipelineBudget;
    if (skipShaderQuery.compilePriority === 'demand') fields.compilePriority = 'demand'; // #2419 ?compilePriority=demand
    // #2419 ?presentPolicy=always|lastGood|lastGoodAny, ?presentHoldMs=N, ?presentHoldFrames=N, ?pipelineWaitMs=X, ?pipelineWaitAll=1.
    try {
      const qs = String(rawUrlSearch || '');
      const urlParams = new URLSearchParams(qs.indexOf('?') >= 0 ? qs.slice(qs.indexOf('?') + 1) : qs);
      const presentMode = urlParams.get('presentPolicy');
      const presentHoldMs = urlParams.get('presentHoldMs');
      const presentHoldFrames = urlParams.get('presentHoldFrames');
      if (presentMode && /^[A-Za-z_-]{1,16}$/.test(presentMode)) {
        fields.presentPolicy = { mode: presentMode };
        if (presentHoldMs && /^\d{1,5}$/.test(presentHoldMs)) fields.presentPolicy.maxHoldMs = Number(presentHoldMs);
        if (presentHoldFrames && /^\d{1,6}$/.test(presentHoldFrames)) fields.presentPolicy.maxHoldFrames = Number(presentHoldFrames);
      }
      const waitMs = urlParams.get('pipelineWaitMs');
      if (waitMs && /^\d{1,4}$/.test(waitMs) && Number(waitMs) >= 0) fields.pipelineWaitMs = Number(waitMs);
      if (urlParams.get('pipelineWaitAll') === '1') fields.pipelineWaitAll = true;
    } catch {}
    if (globalThis.PlayGta6GpuBudgetPolicy) globalThis.PlayGta6GpuBudgetPolicy.applyGpuBudgetQueryFields(fields, rawUrlSearch, options);
    const resolvedVisualProbe =
      typeof options.visualProbe === 'boolean' ? options.visualProbe : skipShaderQuery.visualProbe;
    if (resolvedVisualProbe === true) {
      fields.visualProbe = true;
    }
    if (options.visualProbeOptions && typeof options.visualProbeOptions === 'object') {
      fields.visualProbeOptions = options.visualProbeOptions;
    }
    if (typeof options.requireNonBlackFrame === 'boolean') {
      fields.requireNonBlackFrame = options.requireNonBlackFrame;
    } else if (holdUntilVisibleExplicit && resolvedHoldUntilVisible === false) {
      fields.requireNonBlackFrame = false;
    }
    if (state.activePerfProfile) {
      fields.perfProfile = state.activePerfProfile;
    }
    if (state.activeDisplayBounds) {
      fields.displayBounds = state.activeDisplayBounds;
    }
    return fields;
  }

  // 1. CrashReporter (sanitized diagnostics + global window error handlers).
  const crashReporterOptions =
    options.crashReporterOptions && typeof options.crashReporterOptions === 'object'
      ? options.crashReporterOptions
      : {};
  const crashReporterGlobalObj =
    crashReporterOptions.globalObj !== undefined
      ? crashReporterOptions.globalObj
      : windowObj || (typeof globalThis !== 'undefined' ? globalThis : undefined);
  const crashReporter = new CrashReporter({
    ...crashReporterOptions,
    ...(options.appVersion !== undefined ? { appVersion: options.appVersion } : {}),
    now: crashReporterOptions.now || epochNow,
    navigatorObj:
      crashReporterOptions.navigatorObj !== undefined
        ? crashReporterOptions.navigatorObj
        : navigatorObj || undefined,
    globalObj: crashReporterGlobalObj,
  });

  const crashReporterCleanupFns = [];
  if (typeof crashReporter.collectCapabilities === 'function') {
    const hasOwnCollect = Object.prototype.hasOwnProperty.call(
      crashReporter,
      'collectCapabilities'
    );
    const originalCollectCapabilities = crashReporter.collectCapabilities;
    const wrappedCollectCapabilities = function collectCapabilitiesWithWasm64() {
      const caps = originalCollectCapabilities.apply(this, arguments);
      if (!caps || typeof caps !== 'object') {
        return caps;
      }
      const wasmApi =
        crashReporterGlobalObj &&
        typeof crashReporterGlobalObj === 'object' &&
        'WebAssembly' in crashReporterGlobalObj
          ? crashReporterGlobalObj.WebAssembly
          : typeof WebAssembly !== 'undefined'
            ? WebAssembly
            : null;
      return {
        ...caps,
        wasm64: detectWasm64(wasmApi),
      };
    };
    crashReporter.collectCapabilities = wrappedCollectCapabilities;
    crashReporterCleanupFns.push(() => {
      if (crashReporter.collectCapabilities === wrappedCollectCapabilities) {
        if (hasOwnCollect) {
          crashReporter.collectCapabilities = originalCollectCapabilities;
        } else {
          delete crashReporter.collectCapabilities;
        }
      }
    });
  }

  let syncCrashReporterDiagnosticsRef = null;
  let syncingCrashReport = false;
  if (typeof crashReporter.buildReport === 'function') {
    const hasOwnBuildReport = Object.prototype.hasOwnProperty.call(crashReporter, 'buildReport');
    const originalBuildReport = crashReporter.buildReport;
    const wrappedBuildReport = function buildReportWithLiveTelemetry(...args) {
      if (!syncingCrashReport && typeof syncCrashReporterDiagnosticsRef === 'function') {
        syncingCrashReport = true;
        try {
          syncCrashReporterDiagnosticsRef();
        } catch {
          // Live diagnostic sync must never prevent crash report export.
        } finally {
          syncingCrashReport = false;
        }
      }
      return originalBuildReport.apply(this, args);
    };
    crashReporter.buildReport = wrappedBuildReport;
    crashReporterCleanupFns.push(() => {
      if (crashReporter.buildReport === wrappedBuildReport) {
        if (hasOwnBuildReport) {
          crashReporter.buildReport = originalBuildReport;
        } else {
          delete crashReporter.buildReport;
        }
      }
    });
  }

  if (options.attachGlobalErrorHandlers !== false && isEventTargetLike(windowObj)) {
    crashReporter.attachGlobalHandlers(windowObj);
  }

  // Adapter matching RuntimeSessionController._reportError(err, context) -> CrashReporter.recordError(category, err, context).
  const sessionCrashAdapter = (err, context) => {
    const preferredCategory =
      context && typeof context === 'object' && typeof context.category === 'string'
        ? context.category
        : null;
    crashReporter.recordError(preferredCategory, err, context);
  };

  // 2. PerfMonitor (rolling frame/GPU/IO/audio telemetry).
  const perfMonitorOptions =
    options.perfMonitorOptions && typeof options.perfMonitorOptions === 'object'
      ? options.perfMonitorOptions
      : {};
  const resolvedSetInterval =
    options.setInterval ||
    perfMonitorOptions.setInterval ||
    (windowObj && typeof windowObj.setInterval === 'function'
      ? windowObj.setInterval.bind(windowObj)
      : undefined);
  const resolvedClearInterval =
    options.clearInterval ||
    perfMonitorOptions.clearInterval ||
    (windowObj && typeof windowObj.clearInterval === 'function'
      ? windowObj.clearInterval.bind(windowObj)
      : undefined);

  const perfMonitor =
    options.perfMonitor && typeof options.perfMonitor === 'object'
      ? options.perfMonitor
      : new PerfMonitor({
          ...perfMonitorOptions,
          now: perfMonitorOptions.now || now,
          ...(resolvedSetInterval ? { setInterval: resolvedSetInterval } : {}),
          ...(resolvedClearInterval ? { clearInterval: resolvedClearInterval } : {}),
        });

  // 3. InputProfileManager (load persisted profile safely) + InputBridge.
  const inputProfileOptions =
    options.inputProfileOptions && typeof options.inputProfileOptions === 'object'
      ? options.inputProfileOptions
      : {};
  const profileStorage = resolveDefaultStorage(options, windowObj, hasExplicitWindow);
  const inputProfiles = new InputProfileManager({
    ...inputProfileOptions,
    ...(profileStorage !== undefined ? { storage: profileStorage } : {}),
    autoLoad: false,
  });

  try {
    inputProfiles.load();
  } catch (err) {
    crashReporter.recordError('io_error', err, {
      source: 'inputProfiles',
      phase: 'load',
    });
    if (hud && typeof hud.appendLog === 'function') {
      try {
        hud.appendLog(
          `Failed to load saved input profile; using defaults: ${err?.message || err}`,
          'warn'
        );
      } catch {
        // Ignore HUD errors.
      }
    }
  }

  if (typeof options.activeProfileId === 'string' && options.activeProfileId.length > 0) {
    try {
      inputProfiles.setActiveProfile(options.activeProfileId);
    } catch (err) {
      crashReporter.recordError('runtime', err, {
        source: 'inputProfiles',
        phase: 'setActiveProfile',
        profileId: options.activeProfileId,
      });
    }
  }

  const inputBridgeOptions =
    options.inputBridgeOptions && typeof options.inputBridgeOptions === 'object'
      ? options.inputBridgeOptions
      : {};
  const userPointerLockCb =
    typeof inputBridgeOptions.onPointerLockChange === 'function'
      ? inputBridgeOptions.onPointerLockChange
      : null;

  const mergedInputBridgeOptions = inputProfiles.toInputBridgeOptions(undefined, {
    ...inputBridgeOptions,
    windowObj,
    documentObj,
    navigatorObj,
    onPointerLockChange: (locked) => {
      if (hud && typeof hud.updateMetrics === 'function') {
        try {
          hud.updateMetrics({ pointerLock: locked });
        } catch {
          // Ignore HUD errors.
        }
      }
      if (userPointerLockCb) {
        userPointerLockCb(locked);
      }
    },
  });
  const inputBridge = new InputBridge(state.canvas, mergedInputBridgeOptions);

  // 4. BrowserStorageManager (quota, OPFS cache, IndexedDB /userdata).
  const storageOptions =
    options.storageOptions && typeof options.storageOptions === 'object'
      ? options.storageOptions
      : {};
  const storageObj =
    storageOptions.storageObj !== undefined
      ? storageOptions.storageObj
      : navigatorObj && navigatorObj.storage
        ? navigatorObj.storage
        : null;
  const indexedDBFactory =
    storageOptions.indexedDBFactory !== undefined
      ? storageOptions.indexedDBFactory
      : storageOptions.indexedDB !== undefined
        ? storageOptions.indexedDB
        : windowObj && 'indexedDB' in windowObj
          ? windowObj.indexedDB
          : undefined;

  const storageManager =
    options.storageManager && typeof options.storageManager === 'object'
      ? options.storageManager
      : new BrowserStorageManager({
          ...storageOptions,
          storageObj,
          ...(indexedDBFactory !== undefined ? { indexedDBFactory } : {}),
          now: storageOptions.now || epochNow,
        });

  // 5. AudioEngine (WebAudio + AudioWorklet + SAB ring).
  const audioOptions =
    options.audioOptions && typeof options.audioOptions === 'object' ? options.audioOptions : {};
  const userAudioOnError =
    typeof audioOptions.onError === 'function' ? audioOptions.onError : null;
  const resolvedAudioContextCtor =
    audioOptions.AudioContextCtor !== undefined
      ? audioOptions.AudioContextCtor
      : hasExplicitWindow
        ? (windowObj && (windowObj.AudioContext || windowObj.webkitAudioContext)) || null
        : undefined;
  const resolvedAudioWorkletNodeCtor =
    audioOptions.AudioWorkletNodeCtor !== undefined
      ? audioOptions.AudioWorkletNodeCtor
      : hasExplicitWindow
        ? (windowObj && windowObj.AudioWorkletNode) || null
        : undefined;
  const effectiveAudioContextCtor =
    resolvedAudioContextCtor !== undefined
      ? resolvedAudioContextCtor
      : (windowObj && (windowObj.AudioContext || windowObj.webkitAudioContext)) ||
        (typeof globalThis !== 'undefined' &&
          (globalThis.AudioContext || globalThis.webkitAudioContext)) ||
        null;
  const effectiveAudioWorkletNodeCtor =
    resolvedAudioWorkletNodeCtor !== undefined
      ? resolvedAudioWorkletNodeCtor
      : (windowObj && windowObj.AudioWorkletNode) ||
        (typeof globalThis !== 'undefined' && globalThis.AudioWorkletNode) ||
        null;
  const hasWebAudioSupport =
    typeof effectiveAudioContextCtor === 'function' &&
    typeof effectiveAudioWorkletNodeCtor === 'function';

  const userAudioOnStateChange =
    typeof audioOptions.onStateChange === 'function' ? audioOptions.onStateChange : null;
  let notifyRuntimeAudioContextState = () => {};

  const hasExplicitAudioEngine =
    options.audioEngine !== undefined && options.audioEngine !== null;
  const audioEngine = hasExplicitAudioEngine
    ? options.audioEngine
    : new AudioEngine({
        ...audioOptions,
        ...(audioOptions.audioWorker === undefined &&
        audioOptions.worker === undefined &&
        audioOptions.bridge === undefined &&
        options.audioWorker
          ? { audioWorker: options.audioWorker }
          : {}),
        ...(resolvedAudioContextCtor !== undefined
          ? { AudioContextCtor: resolvedAudioContextCtor }
          : {}),
        ...(resolvedAudioWorkletNodeCtor !== undefined
          ? { AudioWorkletNodeCtor: resolvedAudioWorkletNodeCtor }
          : {}),
        onStateChange: (nextState) => {
          if (nextState === 'running') {
            notifyRuntimeAudioContextState('active');
          } else if (nextState === 'suspended' || nextState === 'interrupted') {
            notifyRuntimeAudioContextState('suspended');
          }
          if (userAudioOnStateChange) {
            userAudioOnStateChange(nextState);
          }
        },
        onError: (err) => {
          crashReporter.recordError('runtime', err, { source: 'audioEngine' });
          if (userAudioOnError) {
            userAudioOnError(err);
          }
        },
      });

  // 5b. BootTracer (W40), optional SplashOverlay (W42), PgimPreloader (W41) & BootOrchestrator (W44).
  const bootTracerOptions =
    options.bootTracerOptions && typeof options.bootTracerOptions === 'object'
      ? options.bootTracerOptions
      : {};
  const bootTracer =
    options.bootTracer !== undefined
      ? options.bootTracer
      : new BootTracer({
          ...bootTracerOptions,
          crashReporter,
          hud,
          now: bootTracerOptions.now || now,
        });

  const globalObj =
    windowObj && typeof windowObj === 'object'
      ? windowObj
      : typeof globalThis !== 'undefined'
        ? globalThis
        : {};

  const splashContainer =
    options.splashContainer !== undefined ? options.splashContainer : null;
  const SplashOverlayCtor =
    options.SplashOverlayCtor ||
    (globalObj.PlayGta6SplashOverlay && globalObj.PlayGta6SplashOverlay.SplashOverlayController) ||
    (typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6SplashOverlay &&
      globalThis.PlayGta6SplashOverlay.SplashOverlayController) ||
    null;

  let hasExplicitSplashFadeOutMs = false;
  const resolvedSplashFadeOutMs = (() => {
    const candidates = [
      options.splashFadeOutMs,
      options.fadeOutMs,
      splashOverlayOptions.fadeOutMs,
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      const value = candidates[i];
      if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
        hasExplicitSplashFadeOutMs = true;
        return value;
      }
    }
    return DEFAULT_SPLASH_FADE_OUT_MS;
  })();
  const hasExplicitVisibleFrameFadeMs =
    typeof splashOverlayOptions.visibleFrameFadeMs === 'number' &&
    Number.isFinite(splashOverlayOptions.visibleFrameFadeMs) &&
    splashOverlayOptions.visibleFrameFadeMs >= 0;

  let splashOverlay = null;
  let ownsSplashOverlay = false;
  if (options.splashOverlay !== undefined) {
    splashOverlay = options.splashOverlay;
  } else if (
    options.enableSplashOverlay !== false &&
    splashContainer &&
    typeof SplashOverlayCtor === 'function'
  ) {
    splashOverlay = new SplashOverlayCtor({
      ...splashOverlayOptions,
      fadeOutMs: resolvedSplashFadeOutMs,
      ...(!hasExplicitVisibleFrameFadeMs && !hasExplicitSplashFadeOutMs
        ? { visibleFrameFadeMs: 450 }
        : {}),
      nowFn: splashOverlayOptions.nowFn || now,
      holdUntilVisible: resolvedHoldUntilVisible,
      ...(splashOverlayOptions.locationSearch === undefined &&
      splashOverlayOptions.search === undefined &&
      rawUrlSearch
        ? { locationSearch: rawUrlSearch }
        : {}),
      parent: splashContainer,
      documentObj: documentObj || undefined,
      windowObj: windowObj || undefined,
    });
    ownsSplashOverlay = true;
  }

  const gpuBootPanelRoot =
    options.gpuBootPanelRoot !== undefined ? options.gpuBootPanelRoot : null;
  const GpuBootPanelCtor =
    options.GpuBootPanelCtor ||
    (globalObj.PlayGta6GpuBootPanel && globalObj.PlayGta6GpuBootPanel.GpuBootPanelController) ||
    (typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6GpuBootPanel &&
      globalThis.PlayGta6GpuBootPanel.GpuBootPanelController) ||
    null;

  let gpuBootPanel = null;
  let ownsGpuBootPanel = false;
  if (options.gpuBootPanel !== undefined) {
    gpuBootPanel = options.gpuBootPanel;
  } else if (
    options.enableGpuBootPanel !== false &&
    gpuBootPanelRoot &&
    typeof GpuBootPanelCtor === 'function'
  ) {
    const gpuBootPanelOptions =
      options.gpuBootPanelOptions && typeof options.gpuBootPanelOptions === 'object'
        ? options.gpuBootPanelOptions
        : {};
    gpuBootPanel = new GpuBootPanelCtor({
      ...gpuBootPanelOptions,
      container: gpuBootPanelRoot,
      documentObj: documentObj || undefined,
      now: gpuBootPanelOptions.now || epochNow,
    });
    ownsGpuBootPanel = true;
  }

  const PgimPreloaderCtor =
    options.PgimPreloaderCtor ||
    (globalObj.PlayGta6PgimPreloader && globalObj.PlayGta6PgimPreloader.PgimPreloader) ||
    (typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6PgimPreloader &&
      globalThis.PlayGta6PgimPreloader.PgimPreloader) ||
    null;
  const pgimPreloaderOptions =
    options.pgimPreloaderOptions && typeof options.pgimPreloaderOptions === 'object'
      ? options.pgimPreloaderOptions
      : {};
  const resolvedPgimOpfsCache =
    options.opfsCache !== undefined ? options.opfsCache : pgimPreloaderOptions.opfsCache;
  const resolvedPgimOpfsCacheVersion =
    options.opfsCacheVersion !== undefined
      ? options.opfsCacheVersion
      : pgimPreloaderOptions.opfsCacheVersion;
  const resolvedPgimOpfsCacheDirName =
    options.opfsCacheDirName !== undefined
      ? options.opfsCacheDirName
      : pgimPreloaderOptions.opfsCacheDirName;
  const resolvedPgimOpfsValidateWithHead =
    options.opfsValidateWithHead !== undefined
      ? options.opfsValidateWithHead
      : pgimPreloaderOptions.opfsValidateWithHead;
  const resolvedPgimOpfsStorageObj =
    options.opfsStorageObj !== undefined
      ? options.opfsStorageObj
      : pgimPreloaderOptions.opfsStorageObj !== undefined
        ? pgimPreloaderOptions.opfsStorageObj
        : resolvedPgimOpfsCache === true && storageObj
          ? storageObj
          : undefined;
  let ownsPgimPreloader = false;
  const pgimPreloader =
    options.pgimPreloader !== undefined
      ? options.pgimPreloader
      : typeof PgimPreloaderCtor === 'function'
        ? ((ownsPgimPreloader = true),
          new PgimPreloaderCtor({
            ...buildPreloaderStreamOptions(baseStreamConfig),
            ...pgimPreloaderOptions,
            ...(resolvedPgimOpfsCache !== undefined ? { opfsCache: resolvedPgimOpfsCache } : {}),
            ...(resolvedPgimOpfsCacheVersion !== undefined
              ? { opfsCacheVersion: resolvedPgimOpfsCacheVersion }
              : {}),
            ...(resolvedPgimOpfsCacheDirName !== undefined
              ? { opfsCacheDirName: resolvedPgimOpfsCacheDirName }
              : {}),
            ...(resolvedPgimOpfsValidateWithHead !== undefined
              ? { opfsValidateWithHead: resolvedPgimOpfsValidateWithHead }
              : {}),
            ...(resolvedPgimOpfsStorageObj !== undefined
              ? { opfsStorageObj: resolvedPgimOpfsStorageObj }
              : {}),
            nowFn: pgimPreloaderOptions.nowFn || now,
            fetchImpl: fetchImpl || undefined,
          }))
        : null;

  const BootOrchestratorCtor =
    options.BootOrchestratorCtor ||
    (globalObj.PlayGta6BootOrchestrator && globalObj.PlayGta6BootOrchestrator.BootOrchestrator) ||
    (typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6BootOrchestrator &&
      globalThis.PlayGta6BootOrchestrator.BootOrchestrator) ||
    null;

  let ownsBootOrchestrator = false;

  function setCanvasBootState(bootState) {
    if (
      state.canvas &&
      typeof state.canvas === 'object' &&
      state.canvas.dataset &&
      typeof state.canvas.dataset === 'object'
    ) {
      try {
        state.canvas.dataset.bootState = bootState;
      } catch {
        // Ignore read-only mock dataset objects.
      }
    }
  }
  setCanvasBootState('loading');

  // Instantiate modularized controllers.
  const gpuTelemetryCtrl = createGpuTelemetryController({
    options,
    hud,
    perfMonitor,
    crashReporter,
    sessionCrashAdapter,
    inputBridge,
    bootTracer,
    splashOverlay,
    gpuBootPanel,
    resolvedHoldUntilVisible,
    now,
    epochNow,
    resolveHudTargets,
    state,
    actions,
  });

  const workerRouter = createWorkerTelemetryRouter({
    windowObj,
    hud,
    perfMonitor,
    bootTracer,
    splashOverlay,
    gpuBootPanel,
    now,
    bootStartedAtMs,
    isHudHidden,
    resolveHudTargets,
    resolveSanitizedPreferredShaderPackUrl,
    state,
    actions,
  });

  const diagnosticsCtrl = createDiagnosticsSnapshotsController({
    options,
    windowObj,
    perfMonitor,
    crashReporter,
    inputBridge,
    audioEngine,
    bootTracer,
    splashOverlay,
    pgimPreloader,
    resolvedHoldUntilVisible,
    resolvedSplashFadeOutMs,
    resolveSanitizedPreferredShaderPackUrl,
    state,
    actions,
  });
  syncCrashReporterDiagnosticsRef = diagnosticsCtrl.syncCrashReporterDiagnostics;

  const audioRingMgr = createAudioRingManager({
    options,
    windowObj,
    globalObj,
    state,
    actions,
  });

  const displayPerfCtrl = createDisplayAndPerfController({
    options,
    windowObj,
    navigatorObj,
    externalIoWorker,
    externalGpuWorker,
    maxDevicePixelRatio,
    state,
  });

  const audioLifecycleCtrl = createAudioAndLifecycleController({
    options,
    windowObj,
    documentObj,
    navigatorObj,
    hud,
    inputBridge,
    audioEngine,
    hasExplicitAudioEngine,
    hasWebAudioSupport,
    resolvedSetInterval,
    resolvedClearInterval,
    state,
  });
  notifyRuntimeAudioContextState = audioLifecycleCtrl.notifyRuntimeAudioContextState;

  const resolvedRaf =
    options.raf ||
    smokeDemoOptions.raf ||
    (windowObj && typeof windowObj.requestAnimationFrame === 'function'
      ? windowObj.requestAnimationFrame.bind(windowObj)
      : undefined);
  const resolvedCancelRaf =
    options.cancelRaf ||
    smokeDemoOptions.cancelRaf ||
    (windowObj && typeof windowObj.cancelAnimationFrame === 'function'
      ? windowObj.cancelAnimationFrame.bind(windowObj)
      : undefined);

  const launchers = createRuntimeLaunchers({
    options,
    windowObj,
    navigatorObj,
    hud,
    perfMonitor,
    crashReporter,
    inputBridge,
    audioEngine,
    webgpuAdapterFactory,
    createWasmWorker,
    loaderUrl,
    dataBase,
    externalIoWorker,
    externalGpuWorker,
    smokeDemoOptions,
    maxDevicePixelRatio,
    swapchainOptions,
    resolvedRaf,
    resolvedCancelRaf,
    now,
    isHudHidden,
    recordDiscoveredBootAssets,
    resolveBootForwardFields,
    state,
    actions,
  });

  function notifyFirstPresent(meta = {}) {
    if (state.destroyed) {
      return { ok: false, destroyed: true };
    }
    if (state.firstPresentNotified) {
      return { ok: true, alreadyPresented: true };
    }
    // The boot made it to a frame: a later self-relaunch starts a fresh relaunch budget.
    resetGuestRelaunchCount(windowObj);
    state.firstPresentNotified = true;
    setCanvasBootState('presenting');
    audioRingMgr.notifyAudioRingGuestMilestone('first_present');
    if (inputBridge && typeof inputBridge.notifyFirstPresent === 'function') {
      try {
        if (typeof state.gpuTelemetry.swapchainProbeSupported === 'boolean') {
          inputBridge.notifyFirstPresent({
            swapchainProbeSupported: state.gpuTelemetry.swapchainProbeSupported,
          });
        } else {
          inputBridge.notifyFirstPresent();
        }
      } catch {
        // InputBridge milestone sync must never interrupt presentation.
      }
    }
    if (state.bootOrchestrator && typeof state.bootOrchestrator.notifyFirstPresent === 'function') {
      try {
        const result = state.bootOrchestrator.notifyFirstPresent(meta);
        state.gpuTelemetry.loadingAssets = gpuTelemetryCtrl.isSplashOverlayHolding();
        diagnosticsCtrl.syncCrashReporterDiagnostics();
        return result;
      } catch {
        // Fall through to direct overlay dismissal.
      }
    }
    if (bootTracer && typeof bootTracer.markMilestone === 'function') {
      try {
        bootTracer.markMilestone('FIRST_PRESENT', meta);
      } catch {
        // Ignore duplicate/validation errors.
      }
    }
    if (splashOverlay) {
      try {
        if (typeof splashOverlay.onFirstPresent === 'function') {
          splashOverlay.onFirstPresent(meta);
        } else if (typeof splashOverlay.dismiss === 'function') {
          splashOverlay.dismiss(meta);
        }
      } catch {
        // Overlay errors must never interrupt rendering.
      }
    }
    state.gpuTelemetry.loadingAssets = gpuTelemetryCtrl.isSplashOverlayHolding();
    diagnosticsCtrl.syncCrashReporterDiagnostics();
    return { ok: true, alreadyPresented: false };
  }

  function notifyFirstVisibleFrame(meta = {}) {
    if (state.destroyed) {
      return { ok: false, destroyed: true };
    }
    if (state.firstVisibleFrameNotified) {
      return {
        ok: true,
        alreadyVisible: true,
        firstVisibleFrameMs: state.gpuTelemetry.firstVisibleFrameMs,
        blackLoadingMs: state.gpuTelemetry.blackLoadingMs,
      };
    }
    state.firstVisibleFrameNotified = true;
    setCanvasBootState('visible');
    state.gpuTelemetry.hasVisibleContent = true;
    state.gpuTelemetry.loadingAssets = false;

    const safeMeta = meta && typeof meta === 'object' && !Array.isArray(meta) ? meta : {};
    if (safeMeta.gpuAdapter !== undefined || safeMeta.adapterInfo !== undefined) {
      gpuTelemetryCtrl.recordGpuAdapter(safeMeta.gpuAdapter ?? safeMeta.adapterInfo);
    }
    const providedBlackLoadingMs =
      typeof safeMeta.blackLoadingMs === 'number' &&
      Number.isFinite(safeMeta.blackLoadingMs) &&
      safeMeta.blackLoadingMs >= 0
        ? safeMeta.blackLoadingMs
        : null;
    const providedFirstVisibleFrameMs =
      typeof safeMeta.firstVisibleFrameMs === 'number' &&
      Number.isFinite(safeMeta.firstVisibleFrameMs) &&
      safeMeta.firstVisibleFrameMs >= 0
        ? safeMeta.firstVisibleFrameMs
        : null;

    if (bootTracer && typeof bootTracer.recordFirstVisibleFrame === 'function') {
      try {
        const tracerOpts = {};
        if (
          typeof safeMeta.elapsedMs === 'number' &&
          Number.isFinite(safeMeta.elapsedMs) &&
          safeMeta.elapsedMs >= 0
        ) {
          tracerOpts.elapsedMs = safeMeta.elapsedMs;
        } else if (
          providedBlackLoadingMs !== null &&
          typeof bootTracer.getSummary === 'function'
        ) {
          try {
            const preSummary = bootTracer.getSummary();
            if (
              preSummary &&
              typeof preSummary.firstPresentMs === 'number' &&
              Number.isFinite(preSummary.firstPresentMs) &&
              preSummary.firstPresentMs >= 0
            ) {
              tracerOpts.elapsedMs = preSummary.firstPresentMs + providedBlackLoadingMs;
            } else if (providedFirstVisibleFrameMs !== null) {
              tracerOpts.elapsedMs = providedFirstVisibleFrameMs;
            }
          } catch {
            // Fall through to tracer default clock.
          }
        } else if (providedFirstVisibleFrameMs !== null) {
          tracerOpts.elapsedMs = providedFirstVisibleFrameMs;
        }
        if (typeof safeMeta.source === 'string' && safeMeta.source.trim().length > 0) {
          tracerOpts.source = sanitizeDiagnosticText(safeMeta.source, 64);
        }
        if (safeMeta.detail !== undefined) {
          tracerOpts.detail = safeMeta.detail;
        }
        const rec = bootTracer.recordFirstVisibleFrame(tracerOpts);
        if (rec && typeof rec === 'object') {
          if (
            typeof rec.firstVisibleFrameMs === 'number' &&
            Number.isFinite(rec.firstVisibleFrameMs)
          ) {
            state.gpuTelemetry.firstVisibleFrameMs = rec.firstVisibleFrameMs;
          }
          if (typeof rec.blackLoadingMs === 'number' && Number.isFinite(rec.blackLoadingMs)) {
            state.gpuTelemetry.blackLoadingMs = rec.blackLoadingMs;
          }
        }
      } catch {
        // Tracer errors must never interrupt rendering.
      }
    } else if (bootTracer && typeof bootTracer.markMilestone === 'function') {
      try {
        bootTracer.markMilestone('FIRST_VISIBLE_FRAME', safeMeta);
      } catch {
        // Ignore stub tracers without optional milestones.
      }
    }

    if (
      (state.gpuTelemetry.firstVisibleFrameMs === null ||
        state.gpuTelemetry.blackLoadingMs === null) &&
      bootTracer &&
      typeof bootTracer.getSummary === 'function'
    ) {
      try {
        const summary = bootTracer.getSummary();
        if (summary && typeof summary === 'object') {
          if (
            state.gpuTelemetry.firstVisibleFrameMs === null &&
            typeof summary.firstVisibleFrameMs === 'number' &&
            Number.isFinite(summary.firstVisibleFrameMs)
          ) {
            state.gpuTelemetry.firstVisibleFrameMs = summary.firstVisibleFrameMs;
          }
          if (
            state.gpuTelemetry.blackLoadingMs === null &&
            typeof summary.blackLoadingMs === 'number' &&
            Number.isFinite(summary.blackLoadingMs)
          ) {
            state.gpuTelemetry.blackLoadingMs = summary.blackLoadingMs;
          }
        }
      } catch {
        // Ignore tracer errors.
      }
    }

    if (state.gpuTelemetry.firstVisibleFrameMs === null && providedFirstVisibleFrameMs !== null) {
      state.gpuTelemetry.firstVisibleFrameMs = providedFirstVisibleFrameMs;
    }
    if (state.gpuTelemetry.blackLoadingMs === null && providedBlackLoadingMs !== null) {
      state.gpuTelemetry.blackLoadingMs = providedBlackLoadingMs;
    }

    if (splashOverlay) {
      try {
        const splashMeta = { ...safeMeta };
        delete splashMeta._deferObserverForward;
        if (state.gpuTelemetry.firstVisibleFrameMs !== null) {
          splashMeta.firstVisibleFrameMs = state.gpuTelemetry.firstVisibleFrameMs;
        }
        if (state.gpuTelemetry.blackLoadingMs !== null) {
          splashMeta.blackLoadingMs = state.gpuTelemetry.blackLoadingMs;
        }
        if (state.gpuTelemetry.gpuAdapter !== null) {
          splashMeta.gpuAdapter = state.gpuTelemetry.gpuAdapter;
        }
        if (typeof splashOverlay.notifyFirstVisibleFrame === 'function') {
          splashOverlay.notifyFirstVisibleFrame(splashMeta);
        } else if (typeof splashOverlay.dismiss === 'function') {
          splashOverlay.dismiss(splashMeta);
        }
      } catch {
        // Overlay errors must never interrupt rendering.
      }
    }

    if (inputBridge && typeof inputBridge.notifyFirstVisibleFrame === 'function') {
      try {
        inputBridge.notifyFirstVisibleFrame();
      } catch {
        // InputBridge milestone sync must never interrupt rendering.
      }
    }

    if (safeMeta._deferObserverForward !== true) {
      gpuTelemetryCtrl.forwardGpuStatsToObservers(gpuTelemetryCtrl.buildGpuStatsPayload(), {
        allowHudMetricsFallback: false,
      });
    }
    diagnosticsCtrl.syncCrashReporterDiagnostics();

    return {
      ok: true,
      alreadyVisible: false,
      firstVisibleFrameMs: state.gpuTelemetry.firstVisibleFrameMs,
      blackLoadingMs: state.gpuTelemetry.blackLoadingMs,
    };
  }

  // 7. RuntimeSessionController wiring all subsystems together.
  const capabilityProbe =
    typeof options.capabilityProbe === 'function'
      ? options.capabilityProbe
      : createCapabilityProbe({ windowObj, navigatorObj, webgpuAdapterFactory });

  const fallbackReclaimHooks = new Set();
  const reclaimUnregisters = new Set();

  const userMemoryReclaimHooks = [];
  if (typeof options.onMemoryReclaim === 'function') {
    userMemoryReclaimHooks.push(options.onMemoryReclaim);
  }
  if (typeof options.onMemoryPressure === 'function') {
    userMemoryReclaimHooks.push(options.onMemoryPressure);
  }
  if (Array.isArray(options.memoryPressureCallbacks)) {
    for (let i = 0; i < options.memoryPressureCallbacks.length; i += 1) {
      if (typeof options.memoryPressureCallbacks[i] === 'function') {
        userMemoryReclaimHooks.push(options.memoryPressureCallbacks[i]);
      }
    }
  }
  if (Array.isArray(options.reclaimHooks)) {
    for (let i = 0; i < options.reclaimHooks.length; i += 1) {
      if (typeof options.reclaimHooks[i] === 'function') {
        userMemoryReclaimHooks.push(options.reclaimHooks[i]);
      }
    }
  }

  async function runBuiltinSoftMemoryReclaim(context) {
    if (state.destroyed) {
      return;
    }
    if (
      state.bootOrchestrator &&
      typeof state.bootOrchestrator.releasePreloadBuffers === 'function'
    ) {
      try {
        state.bootOrchestrator.releasePreloadBuffers();
      } catch {
        // Preload buffer release must never interrupt soft memory reclaim.
      }
    }
    const reason =
      context && typeof context.reason === 'string' ? context.reason : 'memory-pressure';
    const shouldEvictOnReclaim =
      options.reclaimEvictsOpfs !== false &&
      (reason !== 'restart' ||
        Boolean(state.latestFastBootPlan && state.latestFastBootPlan.shouldEvictColdChunks));
    if (
      shouldEvictOnReclaim &&
      storageManager &&
      typeof storageManager.runQuotaPressureEviction === 'function'
    ) {
      try {
        const rawEviction = await storageManager.runQuotaPressureEviction();
        if (!state.destroyed && rawEviction && typeof rawEviction === 'object') {
          state.latestQuotaEviction = Object.freeze({
            triggered: true,
            ok: rawEviction.ok !== false,
            evictedBytes: toSafeNonNegativeInt(rawEviction.evictedBytes, 0),
            evictedEntries: toSafeNonNegativeInt(rawEviction.evictedEntries, 0),
          });
        }
      } catch {
        // Storage quota eviction errors must never interrupt soft memory reclaim.
      }
    }
  }

  async function reclaimSoftMemory(reason = 'memory-pressure') {
    const rawReason =
      typeof reason === 'string' && reason.trim().length > 0
        ? reason.trim()
        : reason &&
            typeof reason === 'object' &&
            typeof reason.reason === 'string' &&
            reason.reason.trim().length > 0
          ? reason.reason.trim()
          : 'memory-pressure';
    const sanitizedReason = sanitizeDiagnosticText(rawReason, 128) || 'memory-pressure';
    if (state.destroyed) {
      return Object.freeze({
        ok: false,
        destroyed: true,
        reason: sanitizedReason,
        hooksInvoked: 0,
        hooksSucceeded: 0,
        hooksFailed: 0,
        reclaimRuns: state.fallbackReclaimRuns,
        reclaimFailures: state.fallbackReclaimFailures,
      });
    }
    if (state.session && typeof state.session.reclaimSoftMemory === 'function') {
      try {
        return await state.session.reclaimSoftMemory(sanitizedReason);
      } catch (err) {
        crashReporter.recordError('runtime', err, {
          source: 'session',
          phase: 'reclaimSoftMemory',
          reason: sanitizedReason,
        });
        return Object.freeze({
          ok: false,
          reason: sanitizedReason,
          error: sanitizeDiagnosticText(err && err.message ? err.message : String(err)),
        });
      }
    }
    if (state.session && typeof state.session.requestMemoryReclaim === 'function') {
      try {
        return await state.session.requestMemoryReclaim(sanitizedReason);
      } catch (err) {
        crashReporter.recordError('runtime', err, {
          source: 'session',
          phase: 'requestMemoryReclaim',
          reason: sanitizedReason,
        });
        return Object.freeze({
          ok: false,
          reason: sanitizedReason,
          error: sanitizeDiagnosticText(err && err.message ? err.message : String(err)),
        });
      }
    }
    const timestampMs = now();
    state.fallbackReclaimRuns += 1;
    state.fallbackLastReclaimReason = sanitizedReason;
    state.fallbackLastReclaimAtMs = timestampMs;
    const hooks = [runBuiltinSoftMemoryReclaim, ...fallbackReclaimHooks];
    let hooksInvoked = 0;
    let hooksSucceeded = 0;
    let hooksFailed = 0;
    for (let i = 0; i < hooks.length; i += 1) {
      hooksInvoked += 1;
      try {
        await hooks[i]({
          reason: sanitizedReason,
          state: diagnosticsCtrl.resolveSessionStateText(),
          bootMode: diagnosticsCtrl.resolveCurrentBootMode(),
          timestampMs,
        });
        hooksSucceeded += 1;
      } catch (err) {
        hooksFailed += 1;
        state.fallbackReclaimFailures += 1;
        crashReporter.recordError('runtime', err, {
          source: 'memoryReclaim',
          reason: sanitizedReason,
        });
      }
    }
    return Object.freeze({
      ok: hooksFailed === 0,
      reason: sanitizedReason,
      hooksInvoked,
      hooksSucceeded,
      hooksFailed,
      reclaimRuns: state.fallbackReclaimRuns,
      reclaimFailures: state.fallbackReclaimFailures,
      timestampMs,
    });
  }

  function emitConsoleWasmLogIfEnabled(line) {
    if (!consoleWasmLogEnabled || state.destroyed || !bootLogConsole) {
      return;
    }
    if (shouldStreamConsoleWasmLogLine(line)) {
      try {
        bootLogConsole.info(CONSOLE_WASM_LOG_PREFIX + line);
      } catch {
        // Console streaming must never disrupt runtime boot logs.
      }
    }
  }

  function feedBootLogWithConsoleStream(line) {
    emitConsoleWasmLogIfEnabled(line);
    return workerRouter.feedBootLog(line);
  }

  function handleWorkerMessageWithConsoleStream(data) {
    if (
      consoleWasmLogEnabled &&
      data &&
      typeof data === 'object' &&
      (data.type === 'log' || data.type === 'worker-log')
    ) {
      const text =
        typeof data.message === 'string'
          ? data.message
          : typeof data.line === 'string'
            ? data.line
            : typeof data.text === 'string'
              ? data.text
              : typeof data.label === 'string'
                ? data.label
                : null;
      if (text) {
        emitConsoleWasmLogIfEnabled(text);
      }
    }
    return workerRouter.handleWorkerMessage(data);
  }

  // Populate cross-controller action dispatch table before attaching listeners or launching.
  Object.assign(actions, {
    resolveFramesPresented: diagnosticsCtrl.resolveFramesPresented,
    sampleJsHeapMemory: diagnosticsCtrl.sampleJsHeapMemory,
    notifyFirstPresent,
    notifyFirstVisibleFrame,
    reclaimSoftMemory,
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
    handleGpuStatsMessage: gpuTelemetryCtrl.handleGpuStatsMessage,
    handleGpuTelemetryMessage: gpuTelemetryCtrl.handleGpuTelemetryMessage,
    ingestPerfAndIoTelemetry: workerRouter.ingestPerfAndIoTelemetry,
    ingestAudioRingTelemetry: workerRouter.ingestAudioRingTelemetry,
    ingestLoaderTelemetry: workerRouter.ingestLoaderTelemetry,
    handleWorkerMessage: consoleWasmLogEnabled
      ? handleWorkerMessageWithConsoleStream
      : workerRouter.handleWorkerMessage,
    syncFastBootMilestonesFromTracer: workerRouter.syncFastBootMilestonesFromTracer,
    recordFastBootMilestone: workerRouter.recordFastBootMilestone,
    feedBootLog: consoleWasmLogEnabled
      ? feedBootLogWithConsoleStream
      : workerRouter.feedBootLog,
    notifyAudioRingGuestMilestone: audioRingMgr.notifyAudioRingGuestMilestone,
    getAudioRingController: audioRingMgr.getController,
  });

  audioRingMgr.attachExternalWorkerListeners();
  gpuTelemetryCtrl.hookBootTracerForPanel();

  state.session = new RuntimeSessionController({
    fetchImpl,
    statusUrl,
    hud,
    inputBridge,
    audioEngine,
    storageManager,
    perfMonitor,
    crashReporter: sessionCrashAdapter,
    startWasmRuntime: launchers.startWasmRuntime,
    startSmokeDemo: launchers.startSmokeDemo,
    capabilityProbe,
    now,
    ...(options.hudIntervalMs !== undefined ? { hudIntervalMs: options.hudIntervalMs } : {}),
    audioGestureTarget:
      options.audioGestureTarget !== undefined ? options.audioGestureTarget : windowObj || undefined,
    onMemoryReclaim: runBuiltinSoftMemoryReclaim,
  });

  function registerReclaimHook(hook) {
    if (typeof hook !== 'function') {
      throw new TypeError('registerReclaimHook requires a hook function');
    }
    if (state.destroyed) {
      return () => {};
    }
    if (state.session && typeof state.session.registerReclaimHook === 'function') {
      const innerUnregister = state.session.registerReclaimHook(hook);
      let active = true;
      const unregister = () => {
        if (!active) return;
        active = false;
        reclaimUnregisters.delete(unregister);
        if (typeof innerUnregister === 'function') {
          innerUnregister();
        }
      };
      reclaimUnregisters.add(unregister);
      return unregister;
    }
    fallbackReclaimHooks.add(hook);
    let active = true;
    const unregister = () => {
      if (!active) return;
      active = false;
      reclaimUnregisters.delete(unregister);
      fallbackReclaimHooks.delete(hook);
    };
    reclaimUnregisters.add(unregister);
    return unregister;
  }

  for (let i = 0; i < userMemoryReclaimHooks.length; i += 1) {
    registerReclaimHook(userMemoryReclaimHooks[i]);
  }

  if (
    initialBootAssets.sideModuleUrls !== undefined ||
    initialBootAssets.sideModuleCount !== undefined
  ) {
    notifySideModulePreflight(initialBootAssets);
  }

  // 7b. Optional BootOrchestrator (W44/W309) wired when splash overlay or explicit flag is enabled.
  const useBootOrchestrator =
    options.bootOrchestrator !== undefined ||
    options.enableBootOrchestrator === true ||
    Boolean(splashOverlay && options.enableBootOrchestrator !== false);

  let lastBootSessionResult = null;
  let pendingStartOpts = undefined;

  if (options.bootOrchestrator !== undefined) {
    state.bootOrchestrator = options.bootOrchestrator;
  } else if (useBootOrchestrator && typeof BootOrchestratorCtor === 'function') {
    const splashAdapter = createSplashOverlayAdapter(splashOverlay);
    const bootOrchestratorOptions =
      options.bootOrchestratorOptions && typeof options.bootOrchestratorOptions === 'object'
        ? options.bootOrchestratorOptions
        : {};
    const orchestratorConfig = {
      ...bootOrchestratorOptions,
      ...(options.parallelPreload !== undefined
        ? { parallelPreload: options.parallelPreload }
        : {}),
      ...(options.preloadConcurrency !== undefined
        ? { preloadConcurrency: options.preloadConcurrency }
        : {}),
      ...(options.releasePreloadBuffers !== undefined
        ? { releasePreloadBuffers: options.releasePreloadBuffers }
        : {}),
      ...(options.stageTimeoutMs !== undefined ? { stageTimeoutMs: options.stageTimeoutMs } : {}),
      ...(options.preloadRuntimeWasm !== undefined
        ? { preloadRuntimeWasm: options.preloadRuntimeWasm }
        : {}),
      ...(options.opfsProbe !== undefined ? { opfsProbe: options.opfsProbe } : {}),
      ...(options.preloadShaderPackHeader !== undefined
        ? { preloadShaderPackHeader: options.preloadShaderPackHeader }
        : {}),
      ...(options.preloadReflectionSidecar !== undefined
        ? { preloadReflectionSidecar: options.preloadReflectionSidecar }
        : {}),
      ...(options.preloadTasks !== undefined ? { preloadTasks: options.preloadTasks } : {}),
      ...(options.onPhaseChange !== undefined ? { onPhaseChange: options.onPhaseChange } : {}),
      ...(options.onFirstPresent !== undefined ? { onFirstPresent: options.onFirstPresent } : {}),
      ...(options.onStageStall !== undefined ? { onStageStall: options.onStageStall } : {}),
      pgimHandoff:
        options.pgimHandoff !== undefined
          ? options.pgimHandoff !== false
          : bootOrchestratorOptions.pgimHandoff !== undefined
            ? bootOrchestratorOptions.pgimHandoff !== false
            : true,
      ...(options.pgimHandoffOptions !== undefined
        ? { pgimHandoffOptions: options.pgimHandoffOptions }
        : {}),
      fetchImpl,
      statusUrl,
      splashOverlay: splashAdapter,
      preloader: pgimPreloader,
      bootTracer,
      nowFn: bootOrchestratorOptions.nowFn || now,
      ...(bootOrchestratorOptions.getStreamConfig === undefined
        ? {
            getStreamConfig: () => buildPreloaderStreamOptions(state.activeStreamConfig),
          }
        : {}),
      onLaunchRuntime: async (bootPayload) => {
        recordDiscoveredBootAssets(bootPayload);
        clearPendingPgimHandoff();
        const claimed =
          bootPayload && typeof bootPayload.claimPgimHandoff === 'function'
            ? bootPayload.claimPgimHandoff()
            : null;
        state.pendingPgimHandoff = Array.isArray(claimed) && claimed.length > 0 ? claimed : null;
        try {
          lastBootSessionResult = await state.session.start(pendingStartOpts);
        } finally {
          clearPendingPgimHandoff();
        }
      },
      onFallbackSmokeDemo: async (bootPayload) => {
        recordDiscoveredBootAssets(bootPayload);
        clearPendingPgimHandoff();
        const fallbackOpts =
          pendingStartOpts && typeof pendingStartOpts === 'object'
            ? { preferSmoke: true, ...pendingStartOpts }
            : { preferSmoke: true };
        lastBootSessionResult = await state.session.start(fallbackOpts);
      },
    };
    state.bootOrchestrator = new BootOrchestratorCtor(orchestratorConfig);
    ownsBootOrchestrator = true;
  }

  // 8. Attach resize listeners, audio gesture unlock, visibility/pointer-lock, and global hooks.
  displayPerfCtrl.attachResizeListeners();
  audioLifecycleCtrl.armAudioGestureUnlock();
  audioLifecycleCtrl.attachVisibilityAndPointerLockLifecycle();
  diagnosticsCtrl.attachGlobalDiagnosticHooks();

  function stopActiveInputScript() {
    const hasRunningScript =
      state.activeInputScript !== null ||
      (inputBridge &&
        ((typeof inputBridge.getScriptState === 'function' &&
          Boolean(inputBridge.getScriptState()?.active)) ||
          (typeof inputBridge.getStats === 'function' &&
            Boolean(inputBridge.getStats()?.scriptPending))));
    state.activeInputScript = null;
    if (!hasRunningScript || !inputBridge || typeof inputBridge.stopScript !== 'function') {
      return;
    }
    try {
      inputBridge.stopScript();
    } catch (err) {
      crashReporter.recordError('runtime', err, {
        source: 'inputBridge',
        phase: 'stopScript',
      });
    }
  }

  function startActiveInputScript(preset) {
    if (state.destroyed || !preset) {
      return false;
    }
    if (!inputBridge || typeof inputBridge.startScript !== 'function') {
      return false;
    }
    try {
      if (
        typeof state.gpuTelemetry.swapchainProbeSupported === 'boolean' &&
        typeof inputBridge.setSwapchainProbeSupported === 'function'
      ) {
        inputBridge.setSwapchainProbeSupported(state.gpuTelemetry.swapchainProbeSupported);
      }
      const scriptOptions = resolveInputScriptStartOptions(preset, options.inputScriptOptions);
      if (scriptOptions) {
        inputBridge.startScript(preset, scriptOptions);
      } else {
        inputBridge.startScript(preset);
      }
      state.activeInputScript = preset;
      if (hud && typeof hud.appendLog === 'function') {
        try {
          hud.appendLog(`Input script active: ${preset}`, 'info');
        } catch {
          // Ignore HUD errors.
        }
      }
      return true;
    } catch (err) {
      state.activeInputScript = null;
      crashReporter.recordError('runtime', err, {
        source: 'inputBridge',
        phase: 'startScript',
        preset,
      });
      return false;
    }
  }

  async function initializeFastBootStoragePlan() {
    if (
      state.destroyed ||
      !storageManager ||
      typeof storageManager.getFastBootPlan !== 'function'
    ) {
      return null;
    }
    state.latestFastBootPlan = null;
    state.latestQuotaEviction = null;

    const planOpts = {};
    let hasPlanOpts = false;
    const rawMemory = diagnosticsCtrl.readRawPerformanceMemory();
    if (rawMemory) {
      planOpts.memory = rawMemory;
      hasPlanOpts = true;
    }
    if (
      navigatorObj &&
      typeof navigatorObj === 'object' &&
      typeof navigatorObj.deviceMemory === 'number' &&
      Number.isFinite(navigatorObj.deviceMemory) &&
      navigatorObj.deviceMemory > 0
    ) {
      planOpts.deviceMemoryGb = navigatorObj.deviceMemory;
      hasPlanOpts = true;
    }

    let rawPlan = null;
    try {
      rawPlan = hasPlanOpts
        ? await storageManager.getFastBootPlan(planOpts)
        : await storageManager.getFastBootPlan();
    } catch {
      return null;
    }

    if (state.destroyed || !rawPlan || typeof rawPlan !== 'object') {
      return null;
    }

    state.latestFastBootPlan = Object.freeze({
      warmCacheReady: Boolean(rawPlan.warmCacheReady),
      recommendedSlabMaxBytes: toSafeNonNegativeInt(rawPlan.recommendedSlabMaxBytes, 0),
      recommendedOpfsBudgetBytes: toSafeNonNegativeInt(rawPlan.recommendedOpfsBudgetBytes, 0),
      quotaHeadroomBytes: toSafeNonNegativeInt(rawPlan.quotaHeadroomBytes, 0),
      pressureLevel: sanitizeFastBootPressureLevel(rawPlan.pressureLevel),
      shouldEvictColdChunks: Boolean(rawPlan.shouldEvictColdChunks),
    });

    if (
      state.latestFastBootPlan.shouldEvictColdChunks &&
      typeof storageManager.runQuotaPressureEviction === 'function'
    ) {
      try {
        const rawEviction = await storageManager.runQuotaPressureEviction();
        if (!state.destroyed && rawEviction && typeof rawEviction === 'object') {
          state.latestQuotaEviction = Object.freeze({
            triggered: true,
            ok: rawEviction.ok !== false,
            evictedBytes: toSafeNonNegativeInt(rawEviction.evictedBytes, 0),
            evictedEntries: toSafeNonNegativeInt(rawEviction.evictedEntries, 0),
          });
        }
      } catch {
        if (!state.destroyed) {
          state.latestQuotaEviction = Object.freeze({
            triggered: true,
            ok: false,
            evictedBytes: 0,
            evictedEntries: 0,
          });
        }
      }
    }

    if (!state.destroyed) {
      const hudTargets = resolveHudTargets();
      for (let i = 0; i < hudTargets.length; i += 1) {
        invokeFirstHook(hudTargets[i], FAST_BOOT_PLAN_HOOKS, state.latestFastBootPlan);
      }
    }

    return state.latestFastBootPlan;
  }

  async function start(startOpts) {
    if (state.destroyed) {
      return {
        ok: false,
        destroyed: true,
        state: SESSION_STATE.STOPPED,
        mode: SESSION_MODE.NONE,
        error: new Error('PlayGta6AppHandle has been destroyed'),
      };
    }
    stopActiveInputScript();
    state.activeStreamConfig = resolveStreamConfigOverride(startOpts, baseStreamConfig);
    state.activeDumpConfig = resolveDumpConfigOverride(startOpts, baseDumpConfig);
    const desiredInputScript = resolveInputScriptOverride(startOpts, baseInputScript);
    state.configuredInputScript = desiredInputScript;
    lastNotifiedSideModuleKey = null;
    state.startOverrideShaderPackUrl =
      startOpts && typeof startOpts === 'object'
        ? pickBootUrl(
            startOpts.shaderPackUrl,
            startOpts.preferredShaderPackUrl,
            startOpts.shaderPack,
            startOpts.wgslPack
          )
        : null;
    state.startOverrideWgslSubgroupsPackUrl =
      startOpts && typeof startOpts === 'object'
        ? pickBootUrl(
            startOpts.wgslSubgroupsPackUrl,
            startOpts.subgroupsShaderPackUrl,
            startOpts.subgroupsPackUrl,
            startOpts.wgslSubgroupsPack
          )
        : null;
    await initializeFastBootStoragePlan();
    if (state.destroyed) {
      return {
        ok: false,
        destroyed: true,
        state: SESSION_STATE.STOPPED,
        mode: SESSION_MODE.NONE,
        error: new Error('PlayGta6AppHandle has been destroyed'),
      };
    }
    let result;
    if (state.bootOrchestrator && typeof state.bootOrchestrator.start === 'function') {
      pendingStartOpts = startOpts;
      lastBootSessionResult = null;
      state.latestDiscoveredBootAssets = { ...initialBootAssets };
      state.loaderTelemetry.preferredShaderPackUrl = sanitizeTelemetryUrl(
        pickBootUrl(options.preferredShaderPackUrl, options.shaderPackUrl)
      );
      const bootResult = await state.bootOrchestrator.start();
      if (state.destroyed) {
        return {
          ok: false,
          destroyed: true,
          state: SESSION_STATE.STOPPED,
          mode: SESSION_MODE.NONE,
          error: new Error('PlayGta6AppHandle has been destroyed'),
        };
      }
      recordDiscoveredBootAssets(bootResult);
      if (lastBootSessionResult) {
        if (lastBootSessionResult.serverStatus) {
          recordDiscoveredBootAssets(lastBootSessionResult.serverStatus);
        }
        result = lastBootSessionResult;
      } else {
        const fallbackResult = await state.session.start(startOpts);
        if (fallbackResult && fallbackResult.serverStatus) {
          recordDiscoveredBootAssets(fallbackResult.serverStatus);
        }
        result = fallbackResult;
      }
    } else {
      state.latestDiscoveredBootAssets = { ...initialBootAssets };
      state.loaderTelemetry.preferredShaderPackUrl = sanitizeTelemetryUrl(
        pickBootUrl(options.preferredShaderPackUrl, options.shaderPackUrl)
      );
      const sessionResult = await state.session.start(startOpts);
      if (sessionResult && sessionResult.serverStatus) {
        recordDiscoveredBootAssets(sessionResult.serverStatus);
      }
      result = sessionResult;
    }
    if (!state.destroyed && result && result.ok) {
      if (desiredInputScript) {
        startActiveInputScript(desiredInputScript);
      }
      if (audioRingMgr.shouldAutoAttachOnStart()) {
        audioRingMgr.attachAudioRing(null);
      }
      if (
        audioLifecycleCtrl.isAudioNeedsUnlock() &&
        audioLifecycleCtrl.readConnectedGamepads().length > 0
      ) {
        audioLifecycleCtrl.startGamepadAudioUnlockPoll();
      }
    }
    return result;
  }

  async function stop() {
    stopActiveInputScript();
    clearPendingPgimHandoff();
    audioLifecycleCtrl.stopGamepadAudioUnlockPoll();
    state.firstPresentNotified = false;
    state.firstVisibleFrameNotified = false;
    state.sawExplicitVisibleFrameGate = false;
    setCanvasBootState('loading');
    audioRingMgr.stop();
    if (state.destroyed) {
      return {
        ok: true,
        alreadyStopped: true,
        destroyed: true,
        state: state.session.getState(),
        mode: state.session.getMode(),
      };
    }
    return state.session.stop();
  }

  let destroyPromise = null;

  async function destroy() {
    if (destroyPromise) {
      return destroyPromise;
    }
    if (state.destroyed) {
      return;
    }

    state.destroyed = true;
    cachedHudTargets = null;
    cachedWinHudController = undefined;
    pendingStartOpts = undefined;
    lastBootSessionResult = null;
    destroyPromise = (async () => {
      audioRingMgr.destroy();

      if (reclaimUnregisters.size > 0) {
        const pendingUnregisters = Array.from(reclaimUnregisters);
        reclaimUnregisters.clear();
        for (let i = pendingUnregisters.length - 1; i >= 0; i -= 1) {
          try {
            pendingUnregisters[i]();
          } catch {
            // Ignore reclaim hook unregister errors.
          }
        }
      }
      fallbackReclaimHooks.clear();

      diagnosticsCtrl.detachGlobalDiagnosticHooks();
      displayPerfCtrl.detachResizeListeners();
      audioLifecycleCtrl.destroy();
      stopActiveInputScript();
      clearPendingPgimHandoff();

      try {
        await state.session.stop();
      } catch {
        // Ensure remaining subsystems still tear down cleanly.
      }

      if (state.activeSmokeRunner) {
        const runner = state.activeSmokeRunner;
        state.activeSmokeRunner = null;
        try {
          if (!runner.destroyed) {
            runner.destroy();
          }
        } catch {
          // Ignore teardown errors.
        }
      }

      if (state.activeWasmHandle) {
        const wasmHandle = state.activeWasmHandle;
        state.activeWasmHandle = null;
        state.activeWasmWorker = null;
        try {
          await wasmHandle.stop();
        } catch {
          // Ignore teardown errors.
        }
      }

      try {
        if (perfMonitor && typeof perfMonitor.detachHud === 'function') {
          perfMonitor.detachHud();
        }
      } catch {
        // Ignore teardown errors.
      }

      try {
        inputBridge.destroy();
      } catch {
        // Ignore teardown errors.
      }

      try {
        if (audioEngine && typeof audioEngine.destroy === 'function') {
          await audioEngine.destroy();
        }
      } catch {
        // Ignore teardown errors.
      }

      gpuTelemetryCtrl.cleanupBootTracerHooks();

      try {
        if (ownsGpuBootPanel && gpuBootPanel && typeof gpuBootPanel.destroy === 'function') {
          gpuBootPanel.destroy();
        }
      } catch {
        // Ignore teardown errors.
      }

      try {
        if (
          ownsBootOrchestrator &&
          state.bootOrchestrator &&
          typeof state.bootOrchestrator.destroy === 'function'
        ) {
          state.bootOrchestrator.destroy();
        }
      } catch {
        // Ignore teardown errors.
      }

      try {
        if (ownsPgimPreloader && pgimPreloader && typeof pgimPreloader.dispose === 'function') {
          pgimPreloader.dispose();
        }
      } catch {
        // Ignore teardown errors.
      }

      try {
        if (ownsSplashOverlay && splashOverlay && typeof splashOverlay.destroy === 'function') {
          splashOverlay.destroy();
        }
      } catch {
        // Ignore teardown errors.
      }

      syncCrashReporterDiagnosticsRef = null;
      while (crashReporterCleanupFns.length > 0) {
        const cleanup = crashReporterCleanupFns.pop();
        try {
          cleanup();
        } catch {
          // Ignore CrashReporter hook teardown errors.
        }
      }

      try {
        crashReporter.detachGlobalHandlers();
      } catch {
        // Ignore teardown errors.
      }
    })();

    return destroyPromise;
  }

  return new PlayGta6AppHandle({
    session: state.session,
    perfMonitor,
    crashReporter,
    inputProfiles,
    inputBridge,
    audioEngine,
    storageManager,
    bootTracer,
    splashOverlay,
    gpuBootPanel,
    pgimPreloader,
    bootOrchestrator: state.bootOrchestrator,
    bootUrlOptions: resolvedBootUrlOptions,
    perfProfile: state.activePerfProfile,
    displayBounds: state.activeDisplayBounds,
    getPerfProfile: () => state.activePerfProfile,
    getDisplayBounds: () => state.activeDisplayBounds,
    setPerfProfile: displayPerfCtrl.setPerfProfile,
    setDisplayBounds: displayPerfCtrl.setDisplayBounds,
    getSmokeRunner: () => state.activeSmokeRunner,
    getWasmWorker: () => state.activeWasmWorker,
    getDiagnosticsSnapshot: diagnosticsCtrl.getDiagnosticsSnapshot,
    getBootTelemetry: diagnosticsCtrl.getBootTelemetry,
    getFastBootPlan: () => state.latestFastBootPlan,
    getPhaseTelemetry: diagnosticsCtrl.getPhaseTelemetry,
    reclaimSoftMemory,
    registerReclaimHook,
    attachAudioRing: audioRingMgr.attachAudioRing,
    unlockAudio: audioLifecycleCtrl.unlockAudio,
    getAudioStatus: audioLifecycleCtrl.getAudioStatus,
    requestPointerLock: audioLifecycleCtrl.requestPointerLock,
    exitPointerLock: audioLifecycleCtrl.exitPointerLock,
    togglePointerLock: audioLifecycleCtrl.togglePointerLock,
    isPointerLocked: audioLifecycleCtrl.isPointerLocked,
    notifyFirstPresent,
    notifyFirstVisibleFrame,
    recordFastBootMilestone: workerRouter.recordFastBootMilestone,
    start,
    stop,
    resize: displayPerfCtrl.resize,
    destroy,
    isDestroyed: () => state.destroyed,
  });
}

export default bootstrapPlayGta6App;
