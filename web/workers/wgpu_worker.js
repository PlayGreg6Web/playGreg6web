'use strict';

// Dedicated OffscreenCanvas WebGPU worker consuming binary GpuPacketHeader streams.
// Opcode contract: docs/gpu_commands.md & runtime/abi/playgta6_abi.h.
const OPCODES = Object.freeze({
  NOP: 0,
  BEGIN_FRAME: 1,
  CLEAR_COLOR: 2,
  CREATE_BUFFER: 3,
  WRITE_BUFFER: 4,
  CREATE_SHADER_MODULE: 5,
  DRAW: 6,
  PRESENT: 7,
  CREATE_RENDER_PIPELINE: 8,
  SET_PIPELINE: 9,
  SET_VERTEX_BUFFER: 10,
  DESTROY_RESOURCE: 11,
  CREATE_TEXTURE: 12,
  WRITE_TEXTURE: 13,
  CREATE_SAMPLER: 14,
  CREATE_BIND_GROUP: 15,
  SET_BIND_GROUP: 16,
  SET_INDEX_BUFFER: 17,
  DRAW_INDEXED: 18,
  CREATE_COMPUTE_PIPELINE: 19,
  SET_COMPUTE_PIPELINE: 20,
  DISPATCH_COMPUTE: 21,
  CREATE_BIND_GROUP_LAYOUT: 22,
  CREATE_PIPELINE_LAYOUT: 23,
  CREATE_RENDER_PIPELINE2: 24,
  CREATE_COMPUTE_PIPELINE2: 25,
  BEGIN_RENDER_PASS: 26,
  END_RENDER_PASS: 27,
  SET_VIEWPORT: 28,
  SET_SCISSOR_RECT: 29,
  SET_BLEND_CONSTANT: 30,
  SET_STENCIL_REFERENCE: 31,
  CREATE_BIND_GROUP2: 32,
  SET_BIND_GROUP2: 33,
  CREATE_SAMPLER2: 34,
  CREATE_TEXTURE2: 35,
  DRAW_INDIRECT: 36,
  DRAW_INDEXED_INDIRECT: 37,
  DISPATCH_INDIRECT: 38,
  READBACK_BUFFER: 39,
  READBACK_TEXTURE: 40,
});

// Native-executor extension opcodes outside GpuOpcode (runtime/abi/playgta6_abi.h
// kGpuOpcodeCopyTexture = 62, kGpuOpcodeClearTexture = 63). Kept separate from OPCODES so
// tools/repo_health.py GpuOpcode enum parity stays exact.
const OPCODE_COPY_TEXTURE = 62;
const COPY_TEXTURE_PAYLOAD_BYTES = 56;
const OPCODE_CLEAR_TEXTURE = 63;
const CLEAR_TEXTURE_PAYLOAD_BYTES = 8;

function resolveWgpuSiblingModule(globalKey, scriptRelPath) {
  if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
    return globalThis[globalKey];
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts(scriptRelPath);
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
    } catch (_) {
      // Optional sibling module unavailable in isolated worker mock.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require(scriptRelPath);
      if (mod) {
        return mod;
      }
    } catch (_) {
      // Optional sibling module unavailable in Node context.
    }
  }
  return null;
}

resolveWgpuSiblingModule('PlayGta6StagingShadowBatcher', './staging_shadow_batcher.js');
resolveWgpuSiblingModule('PlayGta6WgpuAuxPoolTrimmer', './wgpu_aux_pool_trimmer.js');
resolveWgpuSiblingModule('PlayGta6ResourceKindIndex', './resource_kind_index.js');
resolveWgpuSiblingModule('PlayGta6RetireBatchQueue', './retire_batch_queue.js');
const wgpuStagingPoolMod = resolveWgpuSiblingModule('PlayGta6WgpuStagingPool', './wgpu_staging_pool.js') || {};
const wgpuPresentSurfaceMod = resolveWgpuSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
const wgpuFallbackShadersMod = resolveWgpuSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
const wgpuDeviceRecoveryMod = resolveWgpuSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
const wgpuRecoveryGenMod = resolveWgpuSiblingModule('PlayGta6WgpuRecoveryGen', './wgpu_recovery_gen.js') || null;
resolveWgpuSiblingModule('PlayGta6WgpuReplayLog', './wgpu_replay_log.js');
const wgpuResourceOpsMod = resolveWgpuSiblingModule('PlayGta6WgpuResourceOps', './wgpu_resource_ops.js') || {};
const textureCopyTranscodeMod = resolveWgpuSiblingModule('PlayGta6TextureCopyTranscode', './texture_copy_transcode.js') || null;
resolveWgpuSiblingModule('PlayGta6TextureWriteChunker', './texture_write_chunker.js');
const wgpuTextureTwinsMod = resolveWgpuSiblingModule('PlayGta6WgpuTextureTwins', './wgpu_texture_twins.js') || {};
resolveWgpuSiblingModule('PlayGta6WgpuBindGroupAliasSummary', './wgpu_bindgroup_alias_summary.js');
resolveWgpuSiblingModule('PlayGta6WgpuPassBindGroupFastPath', './wgpu_pass_bindgroup_fastpath.js');
resolveWgpuSiblingModule('PlayGta6WgpuPassCopyHoist', './wgpu_pass_copy_hoist.js');
const wgpuPassAliasResolverMod = resolveWgpuSiblingModule('PlayGta6WgpuPassAliasResolver', './wgpu_pass_alias_resolver.js') || {};
const wgpuPassDispatchMod = resolveWgpuSiblingModule('PlayGta6WgpuPassDispatch', './wgpu_pass_dispatch.js') || {};
const pipelineWarmListMod = resolveWgpuSiblingModule('PlayGta6PipelineWarmList', './pipeline_warm_list.js') || null;
resolveWgpuSiblingModule('PlayGta6WgpuFrameBreakdown', './wgpu_frame_breakdown.js');
const wgpuDiagnosticsSummaryMod = resolveWgpuSiblingModule('PlayGta6WgpuDiagnosticsSummary', './wgpu_diagnostics_summary.js') || {};
const wgpuBindGroupBudgetMod =
  resolveWgpuSiblingModule('PlayGta6WgpuBindGroupBudget', './wgpu_bind_group_budget.js') || {};
const shaderModuleLruMod =
  resolveWgpuSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js') || {};
const textureClearTrackerMod =
  resolveWgpuSiblingModule('PlayGta6TextureClearTracker', './texture_clear_tracker.js') || {};
const compileConcurrencyGateMod =
  resolveWgpuSiblingModule('PlayGta6CompileConcurrencyGate', './compile_concurrency_gate.js') || null;
const WgpuDiagnosticsTracker = wgpuDiagnosticsSummaryMod.WgpuDiagnosticsTracker || null;
const extractFullRenderStateStats = wgpuDiagnosticsSummaryMod.extractFullRenderStateStats || null;
const buildShaderModuleLruSummary = wgpuDiagnosticsSummaryMod.buildShaderModuleLruSummary || null;
const {
  WgpuBindGroupBudget, resolveLiveBindGroupBudget, attachBindGroupBudgetToProcessor,
  ensureBindGroupLiveForBind, registerBindGroupMemoryPressurePools,
  applyPerfProfileBindGroupBudget, dispatchBindGroupExtensionPacket, destroyBindGroupAndClearTrackers,
} = wgpuBindGroupBudgetMod;
const {
  ShaderModuleLru, attachShaderModuleLruToProcessor, noteShaderModuleLiveForProcessor,
  evictColdShaderModulesForProcessor, rematerializeEvictedShaderEntry,
  pinProcessorShaderIds, unpinProcessorShaderIds, registerShaderModuleMemoryPressurePool,
} = shaderModuleLruMod;
const {
  TextureClearTracker, noteTextureWriteForProcessor,
  noteTextureWritePacketForProcessor, flushPendingTextureClearsForProcessor,
} = textureClearTrackerMod;
const {
  TextureTwinManager, attachTextureTwinsToProcessor,
  destroyTextureTwinsForProcessor, noteClearResultForTextureTwins,
} = wgpuTextureTwinsMod;

const {
  WgpuStagingPool,
  CLEAR_TEXTURE_ROW_ALIGN,
  CLEAR_TEXTURE_ZERO_BUFFER_BYTES,
  CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS,
  MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
  TEXTURE_FORMAT_BPP,
  TEXTURE_BLOCK_FORMAT_BYTES,
  planClearTextureCopies,
  estimateTextureBytes,
  getTrimmableStagingBytes,
  trimIdleStagingPool,
} = wgpuStagingPoolMod;

const {
  WgpuPresentSurface,
  SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS,
  SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS,
  SWAPCHAIN_PROBE_BYTES_PER_ROW,
  SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD,
  SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS,
  SWAPCHAIN_PROBE_STRIPS,
  SWAPCHAIN_PROBE_BUFFER_SIZE,
  SWAPCHAIN_SDR_BASE_FORMATS,
  normalizeWgpuDisplayBounds,
  normalizeSwapchainAlphaMode,
  normalizeSwapchainToneMapMode,
  normalizeSwapchainHdrMode,
  normalizeSwapchainExposure,
  sanitizeSwapchainFormatToken,
  configureCanvasContextWithCopySrc,
  configureCanvasContextWithViewFormats,
  configureSwapchainWithCopySrc,
  buildMergedBinkPresenterOptions,
  decodeReadbackPayload,
  readbackStagingLayout,
  readbackPieces,
  deliverReadback,
  resolveSwapchainTelemetry,
} = wgpuPresentSurfaceMod;

const {
  WgpuFallbackShaders,
  FALLBACK_PROFILE,
  TEXTURED_QUAD_24B_STRIDE,
  FALLBACK_VERTEX_LAYOUT_24B,
  FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B,
  COMPACT_WGSL_THRESHOLD_CHARS,
  U64_MASK,
  INLINE_RT_BVH_PRELUDE_VERSION,
  DEFAULT_MISSING_SUMMARY_LIMIT,
  wgslDeclaresGroup0,
  compactWgslForMetadata,
  fnv1a64Hex,
  extractWgslEntryPoint,
  stageCodeToName,
  normalizeFallbackProfileName,
  selectFallbackShaderProfile,
  callFallbackRouterResolve,
  ensureRtBvhPreludeLoaded,
  applyRtBvhPreludeIfNeeded,
  sanitizeMissingShaderRecord,
  sanitizeMissingShaderSummary,
  resolveFallbackSamplerTelemetry,
} = wgpuFallbackShadersMod;

const {
  WgpuDeviceRecovery,
  DEFAULT_MAX_VALIDATION_ERROR_HISTORY,
  DEFAULT_MAX_VALIDATION_ERROR_POSTS,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  MAX_GPU_ADAPTER_FIELD_LENGTH,
  OPTIONAL_ADAPTER_FEATURES,
  OPTIONAL_ADAPTER_LIMIT_SPECS,
  SUBGROUPS_FEATURE_NAME,
  REPLAY_SHADOW_BUFFER_MAX_BYTES,
  REPLAY_SHADOW_TOTAL_MAX_BYTES,
  REPLAY_LOG_MAX_ENTRIES,
  REPLAY_LOG_MAX_BYTES,
  REPLAY_LOG_MAX_BIND_GROUPS,
  LOW_RAM_REPLAY_LOG_MAX_ENTRIES,
  LOW_RAM_REPLAY_LOG_MAX_BYTES,
  LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
  resolveReplayLogLimitsForProfile,
  MAX_DEVICE_RECOVERY_ATTEMPTS,
  DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS,
  normalizeValidationErrorType,
  sanitizeValidationErrorMessage,
  sanitizeGpuErrorDetail,
  sanitizeGpuAdapterField,
  sanitizeGpuAdapterInfo,
  extractSanitizedGpuAdapter,
  selectSupportedAdapterFeatures,
  selectSupportedAdapterLimits,
  deviceSupportsTimestampQuery,
  adapterSupportsSubgroups,
  sanitizeSubgroupSize,
  extractSubgroupCapabilities,
  requestNegotiatedDevice,
  resolvePositiveIntOption,
  resolveDeviceLossTelemetry,
  recoverGpuDeviceWithAdapter,
} = wgpuDeviceRecoveryMod;

const {
  WgpuResourceOps,
  SHADER_STAGE,
  PRIMITIVE_TOPOLOGY,
  TOPOLOGY_NAMES,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_FORMAT_NAMES,
  TEXTURE_FORMAT_NAMES_V2,
  TEXTURE_DIMENSION,
  TEXTURE_DIMENSION_NAMES,
  ADDRESS_MODE,
  ADDRESS_MODE_NAMES,
  FILTER_MODE,
  FILTER_MODE_NAMES,
  BIND_RESOURCE_TYPE,
  TEXTURE_SRGB_TO_LINEAR,
  MAX_CACHED_VIEWS_PER_TEXTURE,
  MAX_CACHED_BIND_GROUPS,
  DEFAULT_MAX_DEFERRED_GPU_DESTROYS,
  DEFAULT_MAX_DEFERRED_GPU_DESTROY_BYTES,
  DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES,
  DEFAULT_OVERSIZED_RT_RECLAIM_INTERVAL_FRAMES,
  DEFAULT_MAX_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_CONCURRENT_SHADER_COMPILES,
  DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS,
  DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS,
  DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS,
  DEFAULT_MAX_PENDING_RANGED_PIPELINES,
  DEFAULT_HEAVY_SHADER_YIELD_BYTES,
  DEFAULT_HEAVY_SHADER_YIELD_MS,
  MAX_OVERSIZED_SHADER_HASHES,
  deviceSupportsComputeDetile,
  toUint8ArrayView,
} = wgpuResourceOpsMod;

const {
  WgpuPassDispatch,
  INDEX_FORMAT,
  INDEX_FORMAT_NAMES,
  DEFAULT_CLEAR_COLOR,
  MAX_PASS_COMMAND_POOL_SIZE,
  MAX_ZERO_ALLOC_RING_DRAIN_BATCHES,
  DEFAULT_GPU_STALL_WARN_MS,
  DEFAULT_GPU_STALL_WARN_MIN_INTERVAL_MS,
  WGPU_META_BEGIN_RENDER_PASS,
  WGPU_META_END_RENDER_PASS,
  SENTINEL_BOUND_BIND_GROUP,
  DRAIN_DEFERRED_OPTS_IMMEDIATE,
  DRAIN_DEFERRED_OPTS_DEFERRED,
  DRAIN_RING_REUSE_OPTS,
  DRAIN_RING_REUSE_COALESCE_OPTS,
  DRAIN_RING_REUSE_NO_COALESCE_OPTS,
  OPCODE_NAMES,
  opcodeLabel,
  readUint64AsNumber,
  createPassCommandSlot,
  createInitialActivePassState,
  createInitialRedundantStateBreakdown,
  createInitialPresentState,
} = wgpuPassDispatchMod;

const wgpuWorkerResolversMod =
  resolveWgpuSiblingModule('PlayGta6WgpuWorkerResolvers', './wgpu_worker_resolvers.js') || {};
const wgpuShaderPackBridgeMod =
  resolveWgpuSiblingModule('PlayGta6WgpuShaderPackBridge', './wgpu_shader_pack_bridge.js') || {};
const wgpuTelemetrySnapshotMod =
  resolveWgpuSiblingModule('PlayGta6WgpuTelemetrySnapshot', './wgpu_telemetry_snapshot.js') || {};
const wgpuProcessorLifecycleMod =
  resolveWgpuSiblingModule('PlayGta6WgpuProcessorLifecycle', './wgpu_processor_lifecycle.js') || {};
const wgpuWorkerInitMod =
  resolveWgpuSiblingModule('PlayGta6WgpuWorkerInit', './wgpu_worker_init.js') || {};
const wgpuWorkerMessageHandlerMod =
  resolveWgpuSiblingModule('PlayGta6WgpuWorkerMessageHandler', './wgpu_worker_message_handler.js') || {};

const {
  isPlainArrayBuffer,
  RECYCLE_CMD_BUFFER_MIN_BYTES = 256 * 1024,
  RECYCLE_CMD_BUFFER_MAX_BYTES = 32 * 1024 * 1024,
  defaultNowMs,
  resolveSubsystemCtor,
  resolvePrewarmBridgeApi,
  resolvePerfProfileApi,
  resolveGpuDetilerApi,
  resolveWorkerModuleApi,
  resolveMemoryPressureApi,
  resolveReplayShadowsApi,
  resolveWgpuStagingPoolApi,
  resolveWgpuPresentSurfaceApi,
  resolveWgpuFallbackShadersApi,
  resolveWgpuDeviceRecoveryApi,
  resolveWgpuResourceOpsApi,
  resolveWgpuPassDispatchApi,
  coerceWgpuPerfProfile,
  resolvePipelineCacheHelper,
  DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES = 2,
  resolveGpuRingBuffer,
  resolveMaxConcurrentCompilesOption,
} = wgpuWorkerResolversMod;

const {
  WGPK_MAGIC_BYTES,
  WGPK_VERSION = 1,
  WGPK_HEADER_BYTES = 16,
  WGPK_ENTRY_BYTES = 20,
  WGPK_STAGE_NAMES,
  DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES = 64 * 1024 * 1024,
  DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES = 64 * 1024 * 1024,
  INLINE_WGSL_PACK_MAX_DECODED_BYTES = 16 * 1024 * 1024,
  normalizeShaderHashBigInt,
  formatShaderHashHex,
  parseHashOnlyShaderPayload,
  unwrapPackLookupResult,
  lookupFromPackCache,
  resolvePackCacheHasKey,
  readFetchResponseHeader,
  parseNonNegativeHeaderInt,
  buildHeadFetchInit,
  resolveStreamThresholdOption,
  resolveShaderPackStreamThresholdBytes,
  loadWgslPackIntoCache,
  InlineWgslPackCache,
  registerShaderModuleWithPipelineCache,
  ensureReflectionRegistry,
  loadReflectionManifest: loadReflectionManifestForProcessor,
  loadStageReflection: loadStageReflectionForProcessor,
  registerShaderReflectionKey: registerShaderReflectionKeyForProcessor,
  loadWgslPack: loadWgslPackForProcessor,
  loadShaderPackUrl: loadShaderPackUrlForProcessor,
  getMissingShaders: getMissingShadersForProcessor,
  getShaderFallbackStats: getShaderFallbackStatsForProcessor,
  getMissingShaderSummary: getMissingShaderSummaryForProcessor,
} = wgpuShaderPackBridgeMod;

const {
  DEFAULT_TELEMETRY_INTERVAL_MS = 250,
  DEFAULT_TELEMETRY_MISSING_LIMIT = 64,
  toNonNegativeInt,
  toNonNegativeFinite,
  toClampedUnitRate,
  readOptionalStatsObject,
  resolve30FpsTelemetry,
  resolveGpuTimerTelemetry,
  resolveGpuTimeStats,
  resolvePrewarmStats,
  resolveGpuRecorderTelemetry,
  buildGpuTelemetrySnapshot,
  resolveTextureTelemetry,
  resolveShaderPackTelemetry,
  resolveAsyncPipelineTelemetry,
  resolveAsyncPipelineCompileTelemetry,
  resolveMissingShaderSummaryTelemetry,
  resolveRenderStateTelemetry,
  buildGpuStatsReply,
} = wgpuTelemetrySnapshotMod;

const {
  applyPerfProfileToProcessor,
  registerMemoryPressurePoolsForProcessor,
  getMemoryPressureStatsForProcessor,
  applyMemoryPressureForProcessor,
  collectProcessorStats,
  destroyProcessorResources,
} = wgpuProcessorLifecycleMod;

const { createWgpuWorkerHandler } = wgpuWorkerMessageHandlerMod;

class WgpuCommandProcessor {
  constructor(device, ctx, options = {}) {
    this.device = device;
    this.ctx = ctx;
    this.format = options.format || 'bgra8unorm';
    this._preferredSdrCanvasFormat = SWAPCHAIN_SDR_BASE_FORMATS.has(this.format)
      ? this.format
      : 'bgra8unorm';
    this._streamSwapchainFormat = null;
    this._swapchainViewFormat = null;
    this._alphaMode = normalizeSwapchainAlphaMode(
      options.alphaMode ?? (options.swapchainOptions && options.swapchainOptions.alphaMode)
    );
    this._swapchainHdrMode = normalizeSwapchainHdrMode(
      options.hdrMode ??
        options.swapchainHdrMode ??
        (options.swapchainOptions && options.swapchainOptions.hdrMode),
      'auto'
    );
    this._directSrgbView = Boolean(
      options.directSrgbView === true ||
        (options.swapchainOptions && options.swapchainOptions.directSrgbView === true)
    );
    this._swapchainToneMapMode = normalizeSwapchainToneMapMode(
      options.toneMapMode ?? (options.swapchainOptions && options.swapchainOptions.toneMapMode)
    );
    this._swapchainExposure = normalizeSwapchainExposure(
      options.exposure ?? (options.swapchainOptions && options.swapchainOptions.exposure),
      1.0
    );
    this._swapchainApplySrgbEncode =
      typeof options.applySrgbEncode === 'boolean'
        ? options.applySrgbEncode
        : options.swapchainOptions && typeof options.swapchainOptions.applySrgbEncode === 'boolean'
          ? options.swapchainOptions.applySrgbEncode
          : null;
    this._swapchainRgb10a2Transfer =
      (options.rgb10a2Transfer ??
        (options.swapchainOptions && options.swapchainOptions.rgb10a2Transfer)) === 'linear'
        ? 'linear'
        : 'sdr';
    this._activeToneMapMode = 'none';
    this._activeApplySrgbEncode = false;
    this.buffers = new Map();
    this.textures = new Map();
    this.textureViews = new Map();
    // G66 read-back: runtime memory (attachGuestMemory), copies recorded this frame, and counters.
    this._guestMemory = options.guestMemory || null;
    this._recordedReadbacks = [];
    this._readbackFlushWanted = false;
    this._hasPendingBlockingReadback = false;
    this._inFlightBlockingReadbackMaps = 0;
    this._inFlightNonBlockingReadbackMaps = 0;
    this._earlyFlushedThisFrame = false;
    this._earlyReadbackFlushes = 0;
    this.readbackStats = { requested: 0, delivered: 0, failed: 0, bytes: 0 };
    this.samplers = new Map();
    this.bindGroups = new Map();
    this._bindGroupKinds = new Map();
    this.shaderModules = new Map();
    this.pipelines = new Map();
    this.computePipelines = new Map();
    this._pipelineBindGroupLayouts = new Map();
    this._computePipelineBindGroupLayouts = new Map();
    this._pipelineReflectionGroups = new Map();
    this._computePipelineReflectionGroups = new Map();
    this._defaultFallbackSamplers = new Map();
    this._fallbackSamplersCreated = 0;
    this._fallbackSamplerBindingsSynthesized = 0;
    this._shaderReflectionKeys = new Map();
    this.frameCount = 0;
    this.ring = null;
    this._GpuRingBuffer = typeof options.GpuRingBuffer === 'function' ? options.GpuRingBuffer : null;
    this._decoder = new TextDecoder('utf-8');
    this._destroyed = false;

    // Viewport & splash/first-present tracking
    this._viewportWidth =
      typeof options.width === 'number' && Number.isFinite(options.width) && options.width > 0
        ? Math.floor(options.width)
        : 0;
    this._viewportHeight =
      typeof options.height === 'number' && Number.isFinite(options.height) && options.height > 0
        ? Math.floor(options.height)
        : 0;
    this._onFirstPresent =
      typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
    this._firstPresentNotified = false;
    this._firstPresentMs = null;
    this._onFirstVisibleFrame =
      typeof options.onFirstVisibleFrame === 'function' ? options.onFirstVisibleFrame : null;
    this._firstVisibleFrameListeners = new Set();
    this._firstVisibleFrameNotified = false;
    this._firstVisibleFrameMs = null;
    this._blackLoadingMs = null;
    this._requireNonBlackFrameExplicit =
      options.requireNonBlackFrame === false || options.requireNonBlackPixels === false
        ? false
        : options.requireNonBlackFrame === true || options.requireNonBlackPixels === true
          ? true
          : null;
    this._requireNonBlackFrame = this._requireNonBlackFrameExplicit === true;
    this._minVisibleLuma =
      typeof options.minVisibleLuma === 'number' &&
      Number.isFinite(options.minVisibleLuma) &&
      options.minVisibleLuma >= 0 &&
      options.minVisibleLuma <= 255
        ? options.minVisibleLuma
        : SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD;
    this._minVisiblePixels = resolvePositiveIntOption(options.minVisiblePixels, 4);
    this._nonBlackPixelProbe =
      typeof options.nonBlackPixelProbe === 'function'
        ? options.nonBlackPixelProbe
        : typeof options.pixelProbe === 'function'
          ? options.pixelProbe
          : null;
    this._suppressedBlackFrames = 0;
    this._lastSampledMaxLuma = 0;
    this._pendingFrameLuminance = null;
    this._lumaProbeScratch = {
      visible: false,
      maxLuma: 0,
      visiblePixels: 0,
      sampledPixels: 0,
    };
    // W338: Throttled, non-overlapping async swapchain luminance readback probe state.
    this._swapchainProbeIntervalMs =
      typeof options.swapchainProbeIntervalMs === 'number' &&
      Number.isFinite(options.swapchainProbeIntervalMs) &&
      options.swapchainProbeIntervalMs >= 0
        ? options.swapchainProbeIntervalMs
        : SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS;
    this._swapchainProbeTimeoutMs =
      options.swapchainProbeTimeoutMs === 0
        ? 0
        : typeof options.swapchainProbeTimeoutMs === 'number' &&
            Number.isFinite(options.swapchainProbeTimeoutMs) &&
            options.swapchainProbeTimeoutMs > 0
          ? Math.floor(options.swapchainProbeTimeoutMs)
          : SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS;
    this._swapchainProbeTimeoutTimer = null;
    this._swapchainProbeTimeoutCount = 0;
    this._swapchainProbeBuffer = null;
    this._swapchainProbeBufferDevice = null;
    this._swapchainProbeSupported = null;
    this._swapchainProbeInFlight = false;
    this._swapchainProbeLastStartMs = -Infinity;
    this._swapchainProbeCount = 0;
    this._swapchainProbeErrorCount = 0;
    this._swapchainProbeConsecutiveErrors = 0;
    this._swapchainProbeFallbackWarned = false;
    this._swapchainProbeGeneration = 0;
    this._uniformRingFrameIndex = -1;
    this._stagingSceneTransitionTrimBytes = 0;
    this._frameStartMs = null;
    this._gpuAdapter =
      options.gpuAdapter && typeof options.gpuAdapter === 'object'
        ? Object.freeze(sanitizeGpuAdapterInfo(options.gpuAdapter))
        : null;
    const initialSubgroupCaps = extractSubgroupCapabilities({
      adapter: options.adapter,
      device,
      enabledFeatures: options.enabledFeatures,
      gpuAdapter: options.gpuAdapter,
      hasSubgroups: options.hasSubgroups,
      subgroupMinSize: options.subgroupMinSize,
      subgroupMaxSize: options.subgroupMaxSize,
    });
    this._hasSubgroups = initialSubgroupCaps.hasSubgroups;
    this._subgroupMinSize = initialSubgroupCaps.subgroupMinSize;
    this._subgroupMaxSize = initialSubgroupCaps.subgroupMaxSize;
    this._activeShaderPackVariant = 'workgroup-lds';
    this._textureViewCache = new WeakMap();
    this._textureViewCacheHits = 0;
    this._textureViewCacheMisses = 0;
    this._gpuObjectIds = new WeakMap();
    this._nextGpuObjectId = 1;
    this._bindGroupReuseCache = new Map();
    this._bindGroupDeps = new Map();
    this._bindGroupReuseHits = 0;
    this._ownsDrawExecutor = false;
    this.drawExecutor =
      options.drawExecutor && typeof options.drawExecutor === 'object'
        ? options.drawExecutor
        : null;
    this._reuseDrawResult = options.reuseDrawResult !== false;
    if (this.drawExecutor && this._reuseDrawResult) {
      try {
        if (typeof this.drawExecutor.setReuseDrawResult === 'function') {
          this.drawExecutor.setReuseDrawResult(true);
        } else if ('_reuseDrawResult' in this.drawExecutor) {
          this.drawExecutor._reuseDrawResult = true;
        }
      } catch (_) {
        // Ignore frozen or read-only custom DrawExecutor mocks.
      }
    }
    this._frameDrawSummaryOpts = Object.freeze({ reuse: true });
    this._frameSummaryScratch = {
      hasNonClearDraw: false,
      realPackDrawsThisFrame: 0,
      fallbackDrawsThisFrame: 0,
      drawsThisFrame: 0,
    };
    this.resourceTable =
      options.resourceTable && typeof options.resourceTable === 'object'
        ? options.resourceTable
        : null;
    this._zeroAllocDrains = 0;
    this._zeroAllocDrainOpts = { reuseResult: true, directView: true, stopAtWrap: true };
    this._zeroAllocDrainPresents = 0;
    this._zeroAllocDrainSpanBytes = 0;
    this._preferDrainInto = options.preferDrainInto === true;
    this._drainIntoDrains = 0;
    this._drainIntoOpts = { reuseResult: true, directView: true };
    this._drainIntoPresents = 0;
    this._cachedCmdBuffer = null;
    this._cachedCmdView = null;
    this._drainRingResultScratch = { frameCount: 0, presents: 0, bytesDrained: 0 };
    this._executeResultScratch = { frameCount: 0, presents: 0 };
    // Wave-11 Track 4 (#2309): Extracted staging-pool & present-surface helpers.
    const StagingHelperCtor =
      typeof options.WgpuStagingPool === 'function' ? options.WgpuStagingPool : WgpuStagingPool;
    const profileName = typeof options.memoryProfile === 'string'
      ? options.memoryProfile.trim().toLowerCase() : 'default';
    const profiles = wgpuStagingPoolMod.MEMORY_PROFILES || {};
    const memoryProfile = Object.prototype.hasOwnProperty.call(profiles, profileName)
      ? profileName : 'default';
    this._memoryProfile = memoryProfile;
    if (options.memoryProfile !== undefined && this.resourceTable && typeof this.resourceTable.setMemoryProfile === 'function') {
      this.resourceTable.setMemoryProfile(memoryProfile);
    }
    this._stagingHelper =
      options.wgpuStagingPool && typeof options.wgpuStagingPool === 'object'
        ? options.wgpuStagingPool
        : typeof StagingHelperCtor === 'function'
          ? new StagingHelperCtor({ device, memoryProfile })
          : null;
    if (options.memoryProfile !== undefined && options.wgpuStagingPool && typeof this._stagingHelper.setMemoryProfile === 'function') {
      this._stagingHelper.setMemoryProfile(memoryProfile);
    }
    const PresentSurfaceCtor =
      typeof options.WgpuPresentSurface === 'function'
        ? options.WgpuPresentSurface
        : WgpuPresentSurface;
    this._presentSurface =
      options.wgpuPresentSurface && typeof options.wgpuPresentSurface === 'object'
        ? options.wgpuPresentSurface
        : typeof PresentSurfaceCtor === 'function'
          ? new PresentSurfaceCtor({
              device,
              ctx,
              format: this.format,
              width: this._viewportWidth,
              height: this._viewportHeight,
            })
          : null;
    const FallbackShadersCtor =
      typeof options.WgpuFallbackShaders === 'function'
        ? options.WgpuFallbackShaders
        : WgpuFallbackShaders;
    this._fallbackShaders =
      options.wgpuFallbackShaders && typeof options.wgpuFallbackShaders === 'object'
        ? options.wgpuFallbackShaders
        : typeof FallbackShadersCtor === 'function'
          ? new FallbackShadersCtor()
          : null;
    const DeviceRecoveryCtor =
      typeof options.WgpuDeviceRecovery === 'function'
        ? options.WgpuDeviceRecovery
        : WgpuDeviceRecovery;
    this._deviceRecovery =
      options.wgpuDeviceRecovery && typeof options.wgpuDeviceRecovery === 'object'
        ? options.wgpuDeviceRecovery
        : typeof DeviceRecoveryCtor === 'function'
          ? new DeviceRecoveryCtor({
              normalizeSwapchainAlphaMode,
              configureCanvasContextWithCopySrc,
            })
          : null;
    this._diagnosticsTracker =
      typeof WgpuDiagnosticsTracker === 'function'
        ? new WgpuDiagnosticsTracker({
            skipShaders: options.skipShaders, safeSkips: options.safeSkips === true,
            enableDetailedPacketTiming: options.enableDetailedPacketTiming,
            packetTimingSampleStride: options.packetTimingSampleStride, processor: this,
          })
        : null;
    const ResourceOpsCtor =
      typeof options.WgpuResourceOps === 'function' ? options.WgpuResourceOps : WgpuResourceOps;
    this._resourceOps =
      options.wgpuResourceOps && typeof options.wgpuResourceOps === 'object'
        ? options.wgpuResourceOps
        : typeof ResourceOpsCtor === 'function'
          ? new ResourceOpsCtor({
              estimateTextureBytes,
              sanitizeGpuErrorDetail,
              applyRtBvhPreludeIfNeeded,
              compactWgslForMetadata,
              fnv1a64Hex,
              extractWgslEntryPoint,
              stageCodeToName,
              normalizeFallbackProfileName,
              selectFallbackShaderProfile,
              callFallbackRouterResolve,
              wgslDeclaresGroup0,
              FALLBACK_PROFILE,
              TEXTURED_QUAD_24B_STRIDE,
              FALLBACK_VERTEX_LAYOUT_24B,
              FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B,
              COMPACT_WGSL_THRESHOLD_CHARS,
              CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS,
              TEXTURE_FORMAT_BPP,
              TEXTURE_BLOCK_FORMAT_BYTES,
              DRAIN_DEFERRED_OPTS_IMMEDIATE,
              DRAIN_DEFERRED_OPTS_DEFERRED,
              resolveSubsystemCtor,
              resolveGpuDetilerApi,
              normalizeShaderHashBigInt,
              formatShaderHashHex,
              parseHashOnlyShaderPayload,
              unwrapPackLookupResult,
              lookupFromPackCache,
              resolvePackCacheHasKey,
              textureCopyTranscodeApi:
                options.textureCopyTranscodeApi || textureCopyTranscodeMod,
            })
          : null;
    const PassDispatchCtor =
      typeof options.WgpuPassDispatch === 'function' ? options.WgpuPassDispatch : WgpuPassDispatch;
    this._passDispatch =
      options.wgpuPassDispatch && typeof options.wgpuPassDispatch === 'object'
        ? options.wgpuPassDispatch
        : typeof PassDispatchCtor === 'function'
          ? new PassDispatchCtor({
              processorProto: WgpuCommandProcessor.prototype,
              sanitizeGpuErrorDetail,
              sanitizeValidationErrorMessage,
              wgslDeclaresGroup0,
              FALLBACK_PROFILE,
              resolveGpuRingBuffer,
            })
          : null;
    this._wtParamsScratch = {
      mipLevel: 0,
      originX: 0,
      originY: 0,
      originZ: 0,
      width: 0,
      height: 0,
      depthOrArrayLayers: 1,
      bytesPerRow: 0,
      rowsPerImage: 0,
    };
    this._presentTargetScratch = {
      activeSwapchain: null,
      useSwapchainBlitFallback: false,
      canvasTexture: null,
      canvasView: null,
      swapchainTexture: null,
      swapchainView: null,
    };
    this._retireGpuResourceBound = (res, bytes) => this._retireOrDestroyGpuResource(res, bytes);
    this._probeCopyOriginScratch = { x: 0, y: 0, z: 0 };
    this._probeCopySrcScratch = {
      texture: null,
      mipLevel: 0,
      origin: this._probeCopyOriginScratch,
    };
    this._probeCopyDstScratch = {
      buffer: null,
      offset: 0,
      bytesPerRow: SWAPCHAIN_PROBE_BYTES_PER_ROW,
      rowsPerImage: 1,
    };
    this._probeCopySizeScratch = {
      width: 1,
      height: 1,
      depthOrArrayLayers: 1,
    };
    this._splashTargetSizeScratch = { width: 1280, height: 720 };
    this._binkDirectPresentOptsScratch = {};
    this._uniformRingEndFrameOptsScratch = { fence: null };
    this._onWorkDoneFenceResolved = () => undefined;
    this._onWorkDoneFenceRejected = (err) => {
      this._noteWorkDoneFenceFailure(err);
      return undefined;
    };
    this._onZeroAllocDrainSpan = (bytesView, byteOffset, byteLength, span) => {
      this._zeroAllocDrainSpanBytes = byteLength;
      const coalesceRing = this._coalescePresentsEnabled !== false;
      if (this.executeCommandBuffer !== WgpuCommandProcessor.prototype.executeCommandBuffer) {
        const viewBytes =
          byteOffset === 0 && byteLength === bytesView.byteLength
            ? bytesView
            : bytesView.subarray(byteOffset, byteOffset + byteLength);
        const execRes = this.executeCommandBuffer(viewBytes, DRAIN_RING_REUSE_OPTS);
        this._zeroAllocDrainPresents += execRes.presents;
        return;
      }
      if (span && span.dataView instanceof DataView) {
        const viewStart = typeof span.viewOffset === 'number' ? span.viewOffset : 0;
        this._zeroAllocDrainPresents += this._executeCommandView(
          span.dataView,
          viewStart,
          viewStart + byteLength,
          coalesceRing,
          false
        );
        return;
      }
      const view = this._getCachedDataView(bytesView.buffer);
      const viewStart = bytesView.byteOffset + byteOffset;
      this._zeroAllocDrainPresents += this._executeCommandView(
        view,
        viewStart,
        viewStart + byteLength,
        coalesceRing,
        false
      );
    };
    this._onDrainIntoPacket = (packetView, meta, _index, altOpcode, _altFlags, altMeta) => {
      // Support both real GpuRingBuffer.drainInto(packetView, meta, index) and
      // alternate (dataView, offset, length, opcode, flags, meta) callback shapes.
      if (packetView instanceof DataView && typeof meta === 'number') {
        const pktStart = meta;
        const pktLen = typeof _index === 'number' ? _index : 0;
        const opcode = typeof altOpcode === 'number' ? altOpcode : packetView.getUint16(pktStart, true);
        const payloadBytes =
          altMeta && typeof altMeta.payloadBytes === 'number'
            ? altMeta.payloadBytes
            : pktLen >= 8
              ? pktLen - 8
              : packetView.getUint32(pktStart + 4, true);
        return this._dispatchSingleRingPacket(packetView, pktStart, opcode, payloadBytes);
      }
      if (this.executeCommandBuffer !== WgpuCommandProcessor.prototype.executeCommandBuffer) {
        const byteOff = meta && typeof meta.byteOffset === 'number' ? meta.byteOffset : 0;
        const byteLen =
          meta && typeof meta.byteLength === 'number'
            ? meta.byteLength
            : packetView
              ? packetView.byteLength - byteOff
              : 0;
        const viewBytes =
          byteOff === 0 && byteLen === packetView.byteLength
            ? packetView
            : packetView.subarray(byteOff, byteOff + byteLen);
        const execRes = this.executeCommandBuffer(viewBytes, DRAIN_RING_REUSE_OPTS);
        this._drainIntoPresents += execRes.presents;
        return true;
      }
      let view;
      let pktStart;
      if (meta && meta.dataView instanceof DataView) {
        view = meta.dataView;
        pktStart = typeof meta.viewOffset === 'number' ? meta.viewOffset : 0;
      } else if (packetView && packetView.buffer) {
        view = this._getCachedDataView(packetView.buffer);
        const relOff = meta && typeof meta.byteOffset === 'number' ? meta.byteOffset : 0;
        pktStart = packetView.byteOffset + relOff;
      } else {
        return true;
      }
      const opcode =
        meta && typeof meta.opcode === 'number' ? meta.opcode : view.getUint16(pktStart, true);
      const payloadBytes =
        meta && typeof meta.payloadBytes === 'number'
          ? meta.payloadBytes
          : view.getUint32(pktStart + 4, true);
      return this._dispatchSingleRingPacket(view, pktStart, opcode, payloadBytes);
    };
    // W359: Reusable per-frame pass command pool, binding maps/slots, and present scratch state
    // so steady-state 60 Hz draw & present loops incur zero per-packet/per-frame JS allocations.
    this._clearColor = DEFAULT_CLEAR_COLOR;
    this._lastCustomClearColor = null;
    this._reusablePassCommands = [];
    this._passCommands = this._reusablePassCommands;
    this._passCommandPool = [];
    this._passCommandPoolUsed = 0;
    this._setBindGroup2MetaPool = [];
    this._setBindGroup2MetaPoolUsed = 0;
    this._boundBindGroups = new Map();
    this._boundVertexBuffers = new Map();
    this._boundBindGroupSlots = new Map();
    this._boundVertexBufferSlots = new Map();
    // #2177: Zero-alloc per-pass WebGPU state-diff tracker (reset on every pass begin/end/split).
    this._activePassState = createInitialActivePassState();
    this._redundantStateCallsSkipped = 0;
    this._redundantStateSkippedBreakdown = createInitialRedundantStateBreakdown();
    this._perfProfileApi = options.perfProfileApi || null;
    this._perfProfile = null;
    this._perfProfileName = null;
    this._displayBounds = null;
    this._hasExplicitMaxConcurrentShaderCompiles =
      options.maxConcurrentShaderCompiles !== undefined;
    this._hasExplicitPipelineCacheSourceProvider = Boolean(
      options.pipelineCacheOptions &&
        options.pipelineCacheOptions.wgslSourceProvider !== undefined
    );
    this._fallbackProfileStateScratch = {
      vertexCount: 0,
      instanceCount: 0,
      vertexStride: 0,
      bindGroups: this._boundBindGroups,
      vertexBuffers: this._boundVertexBuffers,
    };
    this._frameHintsScratch = {
      sceneTransition: false,
      resolutionChanged: false,
      isIdleFrame: false,
    };
    this._markFrameContentScratch = {
      hasNonClearDraw: false,
      nonClearDraw: false,
      hasVisibleContent: false,
      hasDraws: false,
      realPackDraws: 0,
      fallbackDraws: 0,
      drawsThisFrame: 0,
      timestampMs: 0,
    };
    this._presentState = createInitialPresentState();
    const presentState = this._presentState;
    this._passControl = {
      encoder: null,
      swapchainTexture: null,
      swapchainView: null,
      canvasWidth: undefined,
      canvasHeight: undefined,
      swapchainWidth: undefined,
      swapchainHeight: undefined,
      get pass() {
        return presentState.activePass;
      },
      get passKind() {
        return presentState.activePassKind;
      },
      endPass: () => this._endPresentActivePass(),
      beginRenderPass: (descriptor) => this._beginExtensionRenderPass(descriptor),
    };
    this._reclaimedOversizedBytes = 0;
    this._oversizedRtReclaimIdleFrames = resolvePositiveIntOption(
      options.oversizedRtReclaimIdleFrames,
      DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES
    );
    this._oversizedRtReclaimIntervalFrames = resolvePositiveIntOption(
      options.oversizedRtReclaimIntervalFrames,
      DEFAULT_OVERSIZED_RT_RECLAIM_INTERVAL_FRAMES
    );
    this._lastPresentSource = null;
    this._lastPresentWidth = 0;
    this._lastPresentHeight = 0;
    this._pendingSceneTransition = false;
    this._frameDrawsThisFrame = 0;
    this._frameRealPackDrawsThisFrame = 0;
    this._frameFallbackDrawsThisFrame = 0;
    this._frameNonClearDrawsThisFrame = 0;
    this._splashFramesPresented = 0;
    this._lastSplashPresentMs = null;

    // Telemetry counters
    this._packetCount = 0;
    this._drawCallCount = 0;
    this._realPackDrawCount = 0;
    this._fallbackDrawCount = 0;
    this._presentCount = 0;
    this._unboundBindGroupCount = 0;
    this._skippedDrawCount = 0;
    this._computeDispatchCount = 0;
    this._bytesProcessed = 0;
    this._chunkedWriteBufferUploads = 0;
    // W99: torn-down/lost GPU instance hardening counters (fence + present submit failures).
    this._workDoneFenceFailures = 0;
    this._presentSubmitFailures = 0;
    // W100: device-loss detection / recovery state (hooked at the end of the constructor).
    this._deviceGeneration = 0;
    this._deviceLostGeneration = -1;
    this._deviceLostHookedDevice = null;
    this._deviceLostCount = 0;
    this._deviceRecoveredCount = 0;
    this._deviceRecoveryFailedCount = 0;
    this._lastDeviceLostReason = null;
    this._deviceLost = false;
    this._deviceRecovering = false;
    this._droppedWhileRecoveringCount = 0;
    this._deviceLossListener =
      typeof options.onDeviceLost === 'function' ? options.onDeviceLost : null;
    this._logger =
      options.logger !== undefined ? options.logger : typeof console !== 'undefined' ? console : null;
    this._ownedSubsystemFactories = {};
    this._v2BindGroupLayouts = new Map();
    this._v2PipelineLayouts = new Map();

    // W104: live-resource replay log + bounded buffer shadow cache for device-loss recovery.
    this._resourceReplayEnabled = options.enableResourceReplay !== false;
    this._shadowBufferReplayEnabled =
      options.enableShadowBufferReplay !== undefined
        ? options.enableShadowBufferReplay !== false
        : true;
    this._replayingResources = false;
    this._replayAsyncActive = false;
    this._replayAsyncDeltaKeys = new Set();
    this._replayAsyncDestroyedIds = new Set();
    this._replayAsyncShadowIds = new Set();
    this._deviceRecovery.initReplayLogState(this, options, memoryProfile);
    this._replayBindGroupEvictions = 0;
    this._replayEvictionWarnNext = 1;
    this._replayOverflowWarnNext = 1;
    this._shadowBufferMaxBytes = resolvePositiveIntOption(
      options.shadowBufferMaxBytes,
      REPLAY_SHADOW_BUFFER_MAX_BYTES
    );
    this._shadowBufferTotalMaxBytes = Math.max(
      this._shadowBufferMaxBytes,
      resolvePositiveIntOption(options.shadowBufferTotalMaxBytes, REPLAY_SHADOW_TOTAL_MAX_BYTES)
    );
    this._ownsReplayShadows = false;
    if (
      options.replayShadows &&
      typeof options.replayShadows === 'object' &&
      typeof options.replayShadows.recordWrite === 'function'
    ) {
      this.replayShadows = options.replayShadows;
    } else {
      const shadowsApi = resolveReplayShadowsApi(
        options.WgpuReplayShadows !== undefined
          ? options.WgpuReplayShadows
          : options.replayShadowsApi
      );
      if (shadowsApi && typeof shadowsApi.WgpuReplayShadows === 'function') {
        this.replayShadows = new shadowsApi.WgpuReplayShadows({
          maxEntryBytes: this._shadowBufferMaxBytes,
          maxTotalBytes: this._shadowBufferTotalMaxBytes,
        });
        this._ownsReplayShadows = true;
      } else if (shadowsApi && typeof shadowsApi.createWgpuReplayShadows === 'function') {
        this.replayShadows = shadowsApi.createWgpuReplayShadows({
          maxEntryBytes: this._shadowBufferMaxBytes,
          maxTotalBytes: this._shadowBufferTotalMaxBytes,
        });
        this._ownsReplayShadows = true;
      } else {
        this.replayShadows = null;
      }
    }
    this._shadowBuffers = this.replayShadows && this.replayShadows.map ? this.replayShadows.map : new Map();
    this._fallbackShadowBufferBytes = 0;
    this._fallbackShadowBufferEvictions = 0;
    this._replayedResourceCount = 0;
    this._replayedBufferWriteCount = 0;
    this._replayFailedCount = 0;
    this._lastResourceReplay = null;

    // W106: lazy GPUShaderModule compilation — defer device.createShaderModule({ code })
    // until a pipeline actually references the shader id so 4,000+ preload shaders never stall
    // Chrome's GPU process or trigger watchdog loss during boot or device recovery.
    // Values: false (eager), 'pack' (defer pack-resolved WGSL), true (defer all shaders).
    this._lazyShaderCompile =
      options.lazyShaderCompile === 'pack' ? 'pack' : Boolean(options.lazyShaderCompile);
    this._lazyRangedShaderCompile = Boolean(options.lazyRangedShaderCompile);
    this._deferredShaderCount = 0;
    this._liveDeferredRangedShaderCount = 0;
    this._materializedShaderCount = 0;
    this._cachedBuiltinShaderModules = new Map();

    // Wave-4 (#663, #1077): Hard WGSL single-shader byte-size cap, bounded/time-sliced ranged
    // createShaderModule compilation, deferred ranged fallback pipelines, and Present coalescing.
    this._maxWgslCompileBytes =
      options.maxWgslCompileBytes === 0
        ? 0
        : resolvePositiveIntOption(options.maxWgslCompileBytes, DEFAULT_MAX_WGSL_COMPILE_BYTES);
    this._maxGraphicsWgslCompileBytes =
      options.maxGraphicsWgslCompileBytes === 0
        ? 0
        : options.maxGraphicsWgslCompileBytes !== undefined
          ? resolvePositiveIntOption(
              options.maxGraphicsWgslCompileBytes,
              DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES
            )
          : this._maxWgslCompileBytes;
    this._promoteStorageBufferUniform = options.promoteStorageBufferUniform === true;
    this._oversizedWgslFallbacks = 0;
    this._oversizedShaderHashes = new Set();
    this._maxConcurrentShaderCompiles =
      options.maxConcurrentShaderCompiles === 0
        ? 0
        : resolvePositiveIntOption(
            options.maxConcurrentShaderCompiles,
            DEFAULT_MAX_CONCURRENT_SHADER_COMPILES
          );
    this._shaderCompileSliceBudgetMs =
      options.shaderCompileSliceBudgetMs === 0
        ? 0
        : resolvePositiveIntOption(
            options.shaderCompileSliceBudgetMs,
            DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS
          );
    this._shaderCompileInfoTimeoutMs =
      options.shaderCompileInfoTimeoutMs === 0
        ? 0
        : resolvePositiveIntOption(
            options.shaderCompileInfoTimeoutMs,
            DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS
          );
    this._maxPipelineCapacityYieldMs =
      options.maxPipelineCapacityYieldMs === 0
        ? 0
        : resolvePositiveIntOption(
            options.maxPipelineCapacityYieldMs,
            DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS
          );
    this._maxPendingRangedPipelines = resolvePositiveIntOption(
      options.maxPendingRangedPipelines,
      DEFAULT_MAX_PENDING_RANGED_PIPELINES
    );
    this._deferRangedFallbackPipelines = options.deferRangedFallbackPipelines !== false;
    this._rangedShaderCompileQueue = [];
    this._rangedShaderCompileSeq = 0;
    this._rangedShaderCompileQueueGen = 0;
    this._activeRangedShaderCompiles = 0;
    this._peakConcurrentRangedShaderCompiles = 0;
    this._rangedShaderCompileYields = 0;
    this._rangedShaderCompileTimeouts = 0;
    this._rangedShaderPipelineYieldStartMs = 0;
    this._rangedShaderCompilePumpTimer = null;
    this._rangedShaderCompileActiveTimers = new Set();
    this._rangedShaderCompileMicrotaskPending = false;
    this._rangedShaderWaitingForPipelineIdle = false;
    this._coalescePresentsEnabled = options.coalescePresents !== false;
    this._coalescedPresents = 0;
    this._presentScanScratch = { count: 0, lastOffset: -1 };
    // Wave-5 (#663, #1077): Rate-limited GPU stall / hang attribution warnings.
    this._gpuStallWarnMs =
      options.gpuStallWarnMs === 0
        ? 0
        : typeof options.gpuStallWarnMs === 'number' &&
            Number.isFinite(options.gpuStallWarnMs) &&
            options.gpuStallWarnMs > 0
          ? options.gpuStallWarnMs
          : DEFAULT_GPU_STALL_WARN_MS;
    this._gpuStallWarnMinIntervalMs =
      options.gpuStallWarnMinIntervalMs === 0
        ? 0
        : typeof options.gpuStallWarnMinIntervalMs === 'number' &&
            Number.isFinite(options.gpuStallWarnMinIntervalMs) &&
            options.gpuStallWarnMinIntervalMs > 0
          ? options.gpuStallWarnMinIntervalMs
          : DEFAULT_GPU_STALL_WARN_MIN_INTERVAL_MS;
    this._gpuStallWarnCount = 0;
    this._gpuStallWarnLastByOp = new Map();
    // Zero-allocation per-opcode timing scratch for executeCommandBuffer stall attribution.
    this._stallProfileActive = false;
    this._stallProfileDetailed = false;
    this._stallExecStartMs = 0;
    this._stallLastProgressMs = 0;
    this._stallOpCount = new Uint32Array(65);
    this._stallOpMs = new Float64Array(65);
    this._stallOpMaxMs = new Float64Array(65);
    this._stallOpBytes = new Float64Array(65);
    this._stallBatchPackets = 0;
    this._stallBatchBytes = 0;
    this._stallReplayMs = 0;
    this._stallSlowPacketLogs = 0;
    this._stallPresentBreakdown = {
      count: 0,
      getTexMs: 0,
      cmdsMs: 0,
      blitMs: 0,
      probeMs: 0,
      finishMs: 0,
      submitMs: 0,
      otherMs: 0,
    };

    // W136 / W159: on-demand HTTP 206 Range shader resolution + deferred/upgradable pipelines.
    this._nextShaderModuleGen = 0;
    this._shaderModuleGenerations = new Map();
    this._inFlightRangedShaders = new Map();
    this._pendingRangedPipelines = new Map();
    this._rangedShaderFetches = 0;
    this._rangedShaderReady = 0;
    this._rangedShaderErrors = 0;

    // Pending staging upload encoder & frame lifecycle tracking
    this._pendingEncoder = null;
    this._hasPendingUploadCommands = false;
    this._hasPendingBatchedCopyOrClear = false;
    this._frameBegunForIndex = -1;
    this._lastPassTimings = null;
    this._pendingTimerReadbacks = new Set();

    this._bindGroupBudget = typeof attachBindGroupBudgetToProcessor === 'function' ? attachBindGroupBudgetToProcessor(this, options, memoryProfile) : null;
    this.bindGroupBudget = this._bindGroupBudget;
    this._shaderModuleLru = typeof attachShaderModuleLruToProcessor === 'function' ? attachShaderModuleLruToProcessor(this, options) : null;
    this.shaderModuleLru = this._shaderModuleLru;
    this._shaderModuleLruHits = 0;
    this._shaderModuleLruMisses = 0;
    this._skipCleanTextureClears = options.skipCleanTextureClears !== false;
    this._textureClearTracker = (options.textureClearTracker && typeof options.textureClearTracker === 'object')
      ? options.textureClearTracker
      : (typeof TextureClearTracker === 'function' ? new TextureClearTracker({ skipCleanClears: this._skipCleanTextureClears, fullSubresourceElisionOnly: options.fullSubresourceClearElisionOnly !== false }) : null);
    this.textureClearTracker = this._textureClearTracker;
    this._disableTextureReusePool = options.disableTextureReusePool === true || options.textureReusePool === false || options.deferredDestroyEnabled === false;
    this._textureReusePool = options.textureReusePool && typeof options.textureReusePool === 'object' ? options.textureReusePool : null; this._textureReusePoolOptions = options.textureReusePoolOptions && typeof options.textureReusePoolOptions === 'object' ? { ...options.textureReusePoolOptions } : null;
    if (typeof attachTextureTwinsToProcessor === 'function') attachTextureTwinsToProcessor(this, options);
    const _PassAliasResolver = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasResolver && globalThis.PlayGta6WgpuPassAliasResolver.PassAliasResolver) || wgpuPassAliasResolverMod.PassAliasResolver || null;
    this._passAliasResolver = (options.passAliasResolver && typeof options.passAliasResolver === 'object') ? options.passAliasResolver : (typeof _PassAliasResolver === 'function' ? new _PassAliasResolver(this.device) : null);

    // W342: Mid-frame deferred GPU destroy queue (drained after queue.submit / onSubmittedWorkDone)
    // and 1D -> 2D LUT texture promotion (enabled by default; opt-out via options.promote1DTo2D === false).
    this._deferredGpuDestroys = [];
    this._deferredGpuDestroysSet = new Set();
    this._inFlightDeferredDestroys = new Set();
    this._deferredResourceBytes = typeof WeakMap === 'function' ? new WeakMap() : null;
    this._deferredDestroyCount = 0;
    this._pendingDeferredDestroyBytes = 0;
    this._deferredHighWaterFlushes = 0;
    this._stallTextureChurnOps = 0;
    this._stallVramReclaimPasses = 0;
    this._stallVramPressureBytes = resolvePositiveIntOption(options.stallVramPressureBytes, wgpuResourceOpsMod.STALL_VRAM_PRESSURE_BYTES || Math.floor(1.25 * 1024 * 1024 * 1024));
    this._stallTextureChurnInterval = resolvePositiveIntOption(options.stallTextureChurnInterval, wgpuResourceOpsMod.STALL_TEXTURE_CHURN_INTERVAL || 64);
    this._maxDeferredGpuDestroys = resolvePositiveIntOption(
      options.maxDeferredGpuDestroys,
      DEFAULT_MAX_DEFERRED_GPU_DESTROYS
    );
    this._maxDeferredGpuDestroyBytes = resolvePositiveIntOption(
      options.maxDeferredGpuDestroyBytes,
      DEFAULT_MAX_DEFERRED_GPU_DESTROY_BYTES
    );
    // W371 (#1077): Accurate live & peak GPU buffer/texture byte accounting even without resourceRegistry.
    this._liveBufferBytes = 0;
    this._peakBufferBytes = 0;
    this._liveTextureBytes = 0;
    this._peakTextureBytes = 0;
    this._textureMeta = new Map();
    this._textureObjMeta = new WeakMap();
    this._clearTextureStats = {
      cleared: 0,
      missing: 0,
      invalid: 0,
      renderPassClears: 0,
      copyClears: 0,
      writeTextureClears: 0,
      copies: 0,
      skippedClean: 0,
      bytesSkipped: 0,
      deferredClears: 0,
      batchedClears: 0,
      elidedByWrite: 0,
    };
    this._copyTextureStats = {
      copied: 0,
      transcoded: 0,
      batched: 0,
      noop: 0,
      missing: 0,
      invalid: 0,
    };
    this._transcodeScratchPool = null;
    this._promote1DTo2D = options.promote1DTo2D !== false;
    this._promoted1DTo2DCount = 0;

    // #2269: Cross-GPU WebGPU compute-shader GFX10 2D texture detiler (lazily instantiated).
    this._gpuDetilerEnabled =
      options.enableGpuDetiler !== false && options.gpuDetilerEnabled !== false;
    this._gpuDetilerApi =
      options.gpuDetilerApi && typeof options.gpuDetilerApi === 'object'
        ? options.gpuDetilerApi
        : null;
    this._GpuTextureDetilerCtor =
      typeof options.GpuTextureDetiler === 'function' ? options.GpuTextureDetiler : null;
    this._gpuDetilerOptions =
      options.gpuDetilerOptions && typeof options.gpuDetilerOptions === 'object'
        ? { ...options.gpuDetilerOptions }
        : null;
    this._gpuDetiler =
      options.gpuDetiler && typeof options.gpuDetiler === 'object' ? options.gpuDetiler : null;
    this._ownsGpuDetiler = false;
    this._hasPendingGpuDetile = false;
    this._gpuDetileDispatches = 0;
    this._gpuDetileBytes = 0;
    this._gpuDetileFallbackCount = 0;

    // Optional WebGpuPipelineCache for reflection layout deduplication & W167 fallback sampler synthesis
    this._ownsPipelineCache = false;
    this.pipelineCache = null;
    this._ownsPrewarmBridge = false;
    this.prewarmBridge =
      options.prewarmBridge && typeof options.prewarmBridge === 'object'
        ? options.prewarmBridge
        : null;
    this._shaderPackOverride = undefined;
    this._computePipelineMeta = new Map();
    if (options.pipelineCache && typeof options.pipelineCache === 'object') {
      this.pipelineCache = options.pipelineCache;
    } else if (options.enablePipelineCache === true && device && typeof device === 'object') {
      const PipelineCacheCtor = resolveSubsystemCtor(
        options.WebGpuPipelineCache,
        'PlayGta6PipelineCache',
        'WebGpuPipelineCache',
        './pipeline_cache.js'
      );
      if (PipelineCacheCtor) {
        const pipeOpts = compileConcurrencyGateMod && typeof compileConcurrencyGateMod.buildPipelineCacheInitOptions === 'function'
          ? compileConcurrencyGateMod.buildPipelineCacheInitOptions(options, device)
          : { ...(options.pipelineCacheOptions || {}), device };
        this.pipelineCache = new PipelineCacheCtor(pipeOpts);
        this._ownsPipelineCache = true;
      }
    }

    // W103 / W168: priority-scheduled, bounded-concurrency async PSO compilation.
    // render_state_packets.js routes CreateRenderPipeline2 / CreateComputePipeline2 / v1
    // CreateComputePipeline through it when the device exposes create*PipelineAsync, compiling
    // graphics pipelines ahead of background compute during shader bursts.
    this._pendingAsyncPipelineSkips = 0;
    this.asyncPipelineCache = null;
    if (options.asyncPipelineCache && typeof options.asyncPipelineCache === 'object') {
      this.asyncPipelineCache = options.asyncPipelineCache;
    } else if (options.enableAsyncPipelines !== false) {
      const AsyncPipelineCacheCtor = resolveSubsystemCtor(
        options.AsyncPipelineCache,
        'PlayGta6AsyncPipelineCache',
        'AsyncPipelineCache',
        './async_pipeline_cache.js'
      );
      if (AsyncPipelineCacheCtor) {
        const maxConcurrentCompiles = resolveMaxConcurrentCompilesOption(options);
        const prioritizeGraphics = options.prioritizeGraphics !== false;
        const asyncCacheOpts = {
          device,
          maxConcurrentCompiles,
          prioritizeGraphics,
          failRetry: options.pipelineFailRetry !== false, // #2419 retry a failed compile once on queue idle
          logger: this._logger ? this._createAsyncPipelineLogger() : null,
          onStall: (ev) => {
            if (!ev || this._gpuStallWarnMs <= 0 || ev.elapsedMs <= this._gpuStallWarnMs) {
              return;
            }
            this._logDiagnostic(
              'warn',
              `[wgpu_worker] GPU stall: op=asyncPipeline(${ev.kind}) durationMs=${Math.round(ev.elapsedMs)} id=${ev.id} failed=${Boolean(ev.failed)} retried=${Boolean(ev.retried)} frame=${this.frameCount} shaders=${ev.shaders || '?'} wgslBytes=${ev.wgslBytes ?? '?'}`
            );
          },
        };
        if (maxConcurrentCompiles > 0) {
          asyncCacheOpts.maxConcurrent = maxConcurrentCompiles;
        }
        if (typeof options.now === 'function') {
          asyncCacheOpts.nowFn = options.now;
        }
        if (compileConcurrencyGateMod && typeof compileConcurrencyGateMod.applyWorkerAsyncCachePacing === 'function') compileConcurrencyGateMod.applyWorkerAsyncCachePacing(asyncCacheOpts, options, this);
        this.asyncPipelineCache = new AsyncPipelineCacheCtor(asyncCacheOpts);
      }
    }

    // Saved subsystem options / constructors for lazy construction where supported
    this._reflectionRegistryOptions = options.reflectionRegistryOptions || null;
    this._ReflectionRegistryCtor = options.ReflectionRegistry || null;
    this._rtPoolOptions = options.rtPoolOptions || null;
    this._RenderTargetPoolCtor = options.RenderTargetPool || null;
    this._rtPoolExplicitlyDisabled = options.enableRtPool === false;

    // 1. GpuStagingPool (G14)
    this._ownsStagingPool = false;
    this.stagingPool = null;
    if (options.stagingPool && typeof options.stagingPool === 'object') {
      this.stagingPool = options.stagingPool;
    } else if (
      options.enableStagingPool === true &&
      device &&
      typeof device.createBuffer === 'function'
    ) {
      const StagingCtor = resolveSubsystemCtor(
        options.GpuStagingPool,
        'PlayGta6StagingPool',
        'GpuStagingPool',
        './staging_pool.js'
      );
      if (StagingCtor) {
        const lowRam = memoryProfile === 'low' || memoryProfile === 'low-ram' || memoryProfile === '16gb';
        const suppliedPoolOptions = options.stagingPoolOptions || {};
        const poolOptions = {
          ...(lowRam ? { chunkSize: 1024 * 1024,
            ...(suppliedPoolOptions.maxPooledBytes === undefined ? { maxPoolBytes: 16 * 1024 * 1024 } : {}),
            maxWriteChunkBytes: 1024 * 1024 } : {}),
          ...suppliedPoolOptions,
        };
        // Capture the options for recreation after device loss.
        this._ownedSubsystemFactories.stagingPool = (dev) =>
          new StagingCtor({ ...poolOptions, device: dev });
        this.stagingPool = this._ownedSubsystemFactories.stagingPool(device);
        this._ownsStagingPool = true;
      }
    }

    // 2. DynamicUniformRing (G18)
    this._ownsUniformRing = false;
    this.uniformRing = null;
    if (options.uniformRing && typeof options.uniformRing === 'object') {
      this.uniformRing = options.uniformRing;
    } else if (
      options.enableUniformRing === true &&
      device &&
      typeof device.createBuffer === 'function'
    ) {
      const UniformRingCtor = resolveSubsystemCtor(
        options.DynamicUniformRing,
        'PlayGta6UniformRing',
        'DynamicUniformRing',
        './uniform_ring.js'
      );
      if (UniformRingCtor) {
        this._ownedSubsystemFactories.uniformRing = (dev) =>
          new UniformRingCtor({ ...(options.uniformRingOptions || {}), device: dev });
        this.uniformRing = this._ownedSubsystemFactories.uniformRing(device);
        this._ownsUniformRing = true;
      }
    }

    // 3. GpuPassTimer (G16 / W324)
    this._ownsPassTimer = false;
    this.passTimer = null;
    const injectedPassTimer =
      options.passTimer && typeof options.passTimer === 'object'
        ? options.passTimer
        : options.gpuTimer && typeof options.gpuTimer === 'object'
          ? options.gpuTimer
          : null;
    const enablePassTimerOpt =
      options.enablePassTimer !== undefined ? options.enablePassTimer : options.enableGpuTimer;
    const passTimerOpts = options.passTimerOptions || options.gpuTimerOptions || null;
    if (injectedPassTimer) {
      this.passTimer = injectedPassTimer;
    } else if (
      enablePassTimerOpt === true ||
      (enablePassTimerOpt !== false && deviceSupportsTimestampQuery(device))
    ) {
      const PassTimerCtor = resolveSubsystemCtor(options.GpuPassTimer, 'PlayGta6GpuTimer', 'GpuPassTimer', './gpu_timer.js');
      if (PassTimerCtor) {
        const autoStride = enablePassTimerOpt === true || (passTimerOpts && passTimerOpts.sampleStride !== undefined) ? null : 60;
        this._ownedSubsystemFactories.passTimer = (dev) =>
          new PassTimerCtor({ ...(autoStride ? { sampleStride: autoStride } : {}), ...(passTimerOpts || {}), device: dev });
        this.passTimer = this._ownedSubsystemFactories.passTimer(device);
        this._ownsPassTimer = true;
      }
    }

    // 3b. GpuFrameRecorder (W325 30 FPS spike auto-capture)
    this._ownsGpuRecorder = false;
    this.gpuRecorder = null;
    if (options.gpuRecorder && typeof options.gpuRecorder === 'object') {
      this.gpuRecorder = options.gpuRecorder;
    } else if (options.recorder && typeof options.recorder === 'object') {
      this.gpuRecorder = options.recorder;
    } else if (options.enableGpuRecorder === true) {
      const RecorderCtor = resolveSubsystemCtor(
        options.GpuFrameRecorder,
        'PlayGta6GpuRecorder',
        'GpuFrameRecorder',
        './gpu_recorder.js'
      );
      if (RecorderCtor) {
        this.gpuRecorder = new RecorderCtor(options.gpuRecorderOptions || {});
        this._ownsGpuRecorder = true;
      }
    }

    // 4. ReflectionRegistry (G17)
    this._ownsReflectionRegistry = false;
    this.reflectionRegistry = null;
    if (options.reflectionRegistry && typeof options.reflectionRegistry === 'object') {
      this.reflectionRegistry = options.reflectionRegistry;
    } else if (options.enableReflectionRegistry === true) {
      const ReflectionCtor = resolveSubsystemCtor(
        options.ReflectionRegistry,
        'PlayGta6ReflectionLoader',
        'ReflectionRegistry',
        './reflection_loader.js'
      );
      if (ReflectionCtor) {
        this.reflectionRegistry = new ReflectionCtor(options.reflectionRegistryOptions || {});
        this._ownsReflectionRegistry = true;
      }
    }
    this._syncPipelineCacheReflectionRegistry();

    // 5. GpuResourceRegistry (G21)
    this._ownsResourceRegistry = false;
    this.resourceRegistry = null;
    if (options.resourceRegistry && typeof options.resourceRegistry === 'object') {
      this.resourceRegistry = options.resourceRegistry;
    } else if (options.enableResourceRegistry === true) {
      const RegistryCtor = resolveSubsystemCtor(
        options.GpuResourceRegistry,
        'PlayGta6ResourceRegistry',
        'GpuResourceRegistry',
        './resource_registry.js'
      );
      if (RegistryCtor) {
        this.resourceRegistry = new RegistryCtor(options.resourceRegistryOptions || {});
        this._ownsResourceRegistry = true;
      }
    }

    // 6. RenderTargetPool (G22)
    this._ownsRtPool = false;
    this.rtPool = null;
    if (options.rtPool && typeof options.rtPool === 'object') {
      this.rtPool = options.rtPool;
    } else if (
      options.enableRtPool === true &&
      device &&
      typeof device.createTexture === 'function'
    ) {
      const RtPoolCtor = resolveSubsystemCtor(
        options.RenderTargetPool,
        'PlayGta6RenderTargetPool',
        'RenderTargetPool',
        './rt_pool.js'
      );
      if (RtPoolCtor) {
        this._ownedSubsystemFactories.rtPool = (dev) =>
          new RtPoolCtor({ ...(options.rtPoolOptions || {}), device: dev });
        this.rtPool = this._ownedSubsystemFactories.rtPool(device);
        this._ownsRtPool = true;
      }
    }

    if (options.reflectionManifest !== undefined && options.reflectionManifest !== null) {
      this.loadReflectionManifest(options.reflectionManifest);
    }

    // 7. WgslPackCache + ShaderFallbackRouter (G28 / S12 / W109 / W121 / W159)
    this._shaderPackStreamThresholdBytes = resolveShaderPackStreamThresholdBytes(options, null);
    this._activeShaderPackStreamThresholdBytes = this._shaderPackStreamThresholdBytes;
    this._ownsWgslPackCache = false;
    this.wgslPackCache = null;
    if (options.wgslPackCache && typeof options.wgslPackCache === 'object') {
      this.wgslPackCache = options.wgslPackCache;
    } else {
      this.wgslPackCache = new InlineWgslPackCache();
      this._ownsWgslPackCache = true;
    }
    if (
      this.wgslPackCache &&
      typeof this.wgslPackCache.setSubgroupsSupport === 'function'
    ) {
      this.wgslPackCache.setSubgroupsSupport(this._hasSubgroups);
    }
    this._syncPipelineCacheWgslSourceProvider();

    this._ownsShaderFallbackRouter = false;
    this.shaderFallbackRouter = null;
    if (options.shaderFallbackRouter && typeof options.shaderFallbackRouter === 'object') {
      this.shaderFallbackRouter = options.shaderFallbackRouter;
      if (
        options.wgslPackCache &&
        this.shaderFallbackRouter._packLoader == null &&
        typeof this.shaderFallbackRouter.setPackLoader === 'function'
      ) {
        this.shaderFallbackRouter.setPackLoader(this.wgslPackCache);
      }
    } else if (options.enableShaderFallback !== false) {
      const FallbackRouterCtor = resolveSubsystemCtor(
        options.ShaderFallbackRouter,
        'PlayGta6ShaderFallbackRouter',
        'ShaderFallbackRouter',
        './shader_fallback_router.js'
      );
      if (FallbackRouterCtor) {
        const routerOpts = {
          ...(options.shaderFallbackRouterOptions || {}),
          packLoader: this.wgslPackCache,
        };
        if (
          options.fallbackShaderHashes &&
          typeof options.fallbackShaderHashes === 'object' &&
          routerOpts.fallbackHashes === undefined
        ) {
          routerOpts.fallbackHashes = options.fallbackShaderHashes;
        }
        this.shaderFallbackRouter = new FallbackRouterCtor(routerOpts);
        this._ownsShaderFallbackRouter = true;
      }
    }

    // 7b. Lossless MemoryPressureController (Wave-10 Track 1 / Issue #2293, refs #1077)
    this._ownsMemoryPressure = false;
    this.memoryPressure = null;
    const injectedMemoryPressure =
      options.memoryPressure && typeof options.memoryPressure === 'object'
        ? options.memoryPressure
        : options.memoryPressureController && typeof options.memoryPressureController === 'object'
          ? options.memoryPressureController
          : null;
    if (injectedMemoryPressure && typeof injectedMemoryPressure.applyPressure === 'function') {
      this.memoryPressure = injectedMemoryPressure;
    } else {
      const mpApi = resolveMemoryPressureApi(
        options.MemoryPressureController !== undefined
          ? options.MemoryPressureController
          : options.memoryPressureApi
      );
      if (mpApi) {
        const rawMpOpts =
          options.memoryPressureOptions && typeof options.memoryPressureOptions === 'object'
            ? { ...options.memoryPressureOptions }
            : {};
        if (
          rawMpOpts.softLimitBytes === undefined &&
          options.memoryPressureSoftLimitBytes !== undefined
        ) {
          rawMpOpts.softLimitBytes = options.memoryPressureSoftLimitBytes;
        }
        if (
          rawMpOpts.hardLimitBytes === undefined &&
          options.memoryPressureHardLimitBytes !== undefined
        ) {
          rawMpOpts.hardLimitBytes = options.memoryPressureHardLimitBytes;
        }
        if (
          rawMpOpts.softLimitBytes === undefined &&
          this._shadowBufferTotalMaxBytes > REPLAY_SHADOW_TOTAL_MAX_BYTES
        ) {
          rawMpOpts.softLimitBytes = this._shadowBufferTotalMaxBytes;
        }
        if (
          rawMpOpts.hardLimitBytes === undefined &&
          rawMpOpts.softLimitBytes !== undefined &&
          rawMpOpts.softLimitBytes > 96 * 1024 * 1024
        ) {
          rawMpOpts.hardLimitBytes = rawMpOpts.softLimitBytes;
        }
        if (typeof mpApi.MemoryPressureController === 'function') {
          this.memoryPressure = new mpApi.MemoryPressureController(rawMpOpts);
          this._ownsMemoryPressure = true;
        } else if (typeof mpApi.createMemoryPressureController === 'function') {
          this.memoryPressure = mpApi.createMemoryPressureController(rawMpOpts);
          this._ownsMemoryPressure = true;
        }
      }
    }
    this._registerMemoryPressurePools();

    // W282: Optional owned DrawExecutor configured with reuseDrawResult: true for zero-alloc draws.
    if (
      !this.drawExecutor &&
      options.enableDrawExecutor === true &&
      device &&
      typeof device === 'object'
    ) {
      const DrawExecutorCtor = resolveSubsystemCtor(
        options.DrawExecutor,
        'PlayGta6DrawExecutor',
        'DrawExecutor',
        './draw_executor.js'
      );
      if (DrawExecutorCtor) {
        const execOpts =
          options.drawExecutorOptions && typeof options.drawExecutorOptions === 'object'
            ? { ...options.drawExecutorOptions }
            : {};
        if (execOpts.reuseDrawResult === undefined) {
          execOpts.reuseDrawResult = this._reuseDrawResult;
        }
        execOpts.device = device;
        execOpts.format = execOpts.format || this.format;
        if (execOpts.pipelineCache === undefined && this.pipelineCache) {
          execOpts.pipelineCache = this.pipelineCache;
        }
        if (execOpts.shaderFallbackRouter === undefined && this.shaderFallbackRouter) {
          execOpts.shaderFallbackRouter = this.shaderFallbackRouter;
        }
        this.drawExecutor = new DrawExecutorCtor(execOpts);
        this._ownsDrawExecutor = true;
      }
    }

    if (options.wgslPackBuffer !== undefined && options.wgslPackBuffer !== null) {
      this.loadWgslPack(options.wgslPackBuffer);
    }

    // 8. BinkVideoPresenter (W38 / W165) + SplashFrameBridge (G26)
    this._BinkVideoPresenterCtor =
      options.BinkVideoPresenter !== undefined ? options.BinkVideoPresenter : undefined;
    this._SplashFrameBridgeCtor =
      options.SplashFrameBridge !== undefined ? options.SplashFrameBridge : undefined;
    const topLevelBinkOpts = {};
    const initBinkChromaOrder =
      options.binkChromaOrder !== undefined ? options.binkChromaOrder : options.chromaOrder;
    if (initBinkChromaOrder !== undefined && initBinkChromaOrder !== null) {
      topLevelBinkOpts.chromaOrder = initBinkChromaOrder;
    }
    const initBinkLoadOp =
      options.binkLoadOp !== undefined ? options.binkLoadOp : options.loadOp;
    if (initBinkLoadOp !== undefined && initBinkLoadOp !== null) {
      topLevelBinkOpts.loadOp = initBinkLoadOp;
    }
    if (options.enableTripleBuffering !== undefined) {
      topLevelBinkOpts.enableTripleBuffering = Boolean(options.enableTripleBuffering);
    }
    this._binkPresenterOptions = buildMergedBinkPresenterOptions(
      topLevelBinkOpts,
      options.binkPresenterOptions
    );
    this._splashBridgeOptions =
      options.splashFrameBridgeOptions || options.splashBridgeOptions || null;
    this._splashBridgeExplicitlyDisabled = options.enableSplashBridge === false;

    this._ownsBinkPresenter = false;
    this.binkPresenter = null;
    if (options.binkPresenter && typeof options.binkPresenter === 'object') {
      this.binkPresenter = options.binkPresenter;
      if (this._binkPresenterOptions) {
        if (
          this._binkPresenterOptions.chromaOrder !== undefined &&
          typeof this.binkPresenter.setChromaOrder === 'function'
        ) {
          this.binkPresenter.setChromaOrder(this._binkPresenterOptions.chromaOrder);
        }
        if (
          this._binkPresenterOptions.loadOp !== undefined &&
          typeof this.binkPresenter.setLoadOp === 'function'
        ) {
          this.binkPresenter.setLoadOp(this._binkPresenterOptions.loadOp);
        }
      }
    }

    this._ownsSplashFrameBridge = false;
    this.splashFrameBridge = null;
    if (options.splashFrameBridge && typeof options.splashFrameBridge === 'object') {
      this.splashFrameBridge = options.splashFrameBridge;
      if (!this.binkPresenter && this.splashFrameBridge.presenter) {
        this.binkPresenter = this.splashFrameBridge.presenter;
      }
    } else if (
      options.enableSplashBridge === true &&
      device &&
      typeof device.createTexture === 'function'
    ) {
      this._ensureSplashBridge();
    }

    // Packet ABI v2 handler ({ handlePacket, destroyResource }), see render_state_packets.js.
    this.extension = null;

    // 9. Frame-1 fallback shader profile tracking & cross-buffer specialization (G34 / G38 / G44)
    this._defaultFallbackProfile = normalizeFallbackProfileName(options.defaultFallbackProfile);
    this._explicitFallbackDrawContext = null;
    this._bufferMeta = new Map();
    this._pipelineMeta = new Map();
    this._bindGroupMeta = new Map();
    this._specializedFallbackPipelines = new Map();
    this._specializedFallbackBindGroups = new Map();
    this._specializedFallbackShaderModules = new Map();
    this._pendingCommandStreamShaderProfiles = null;
    this._pendingCommandStreamView = null;
    this._pendingCommandStreamStartOffset = 0;
    this._pendingCommandStreamEndOffset = 0;
    this._pendingCommandStreamScanned = true;
    this._fallbackProfileScanCount = 0;
    this._fallbackProfileCounts = {
      [FALLBACK_PROFILE.DEFAULT]: 0,
      [FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV]: 0,
      [FALLBACK_PROFILE.TEXTURED_QUAD_24B]: 0,
      [FALLBACK_PROFILE.SPLASH_RECT_24B]: 0,
    };
    this._lastFallbackProfile = null;

    // 10. Live WebGPU validation error capture (G35 / G44)
    this._validationNow = typeof options.now === 'function' ? options.now : defaultNowMs;
    const rawMaxErrHistory =
      options.maxValidationErrorHistory !== undefined
        ? options.maxValidationErrorHistory
        : options.maxErrorHistory !== undefined
          ? options.maxErrorHistory
          : DEFAULT_MAX_VALIDATION_ERROR_HISTORY;
    this._maxValidationErrorHistory =
      Number.isInteger(rawMaxErrHistory) && rawMaxErrHistory >= 1
        ? rawMaxErrHistory
        : DEFAULT_MAX_VALIDATION_ERROR_HISTORY;
    const rawMaxErrPosts = options.maxValidationErrorPosts;
    this._maxValidationErrorPosts =
      Number.isInteger(rawMaxErrPosts) && rawMaxErrPosts >= 1
        ? rawMaxErrPosts
        : DEFAULT_MAX_VALIDATION_ERROR_POSTS;
    this._validationErrors = [];
    this._validationErrorCount = 0;
    this._validationErrorSeq = 0;
    this._validationErrorPostedCount = 0;
    this._validationErrorSuppressedCount = 0;
    this._validationErrorDedup = new Map();
    this._validationErrorCallbacks = new Set();
    if (typeof options.onValidationError === 'function') {
      this._validationErrorCallbacks.add(options.onValidationError);
    }
    this._captureValidationErrors = Boolean(
      options.captureValidationErrors === true ||
      options.enableValidationErrors === true ||
      typeof options.onValidationError === 'function' ||
      (options.swapchain && typeof options.swapchain === 'object')
    );
    this._validationErrorHookedDevice = null;
    this._boundDeviceUncapturedErrorHandler = null;
    this._swapchain = null;
    this._ownsSwapchain = false;
    this._swapchainValidationAttached = false;
    this._swapchainOriginalOnValidationError = null;
    this._swapchainWrappedOnValidationError = null;

    if (options.swapchain && typeof options.swapchain === 'object') {
      this.attachSwapchain(options.swapchain, { owned: options.ownsSwapchain === true });
    } else if (this._captureValidationErrors) {
      this._hookDeviceUncapturedError(this.device);
    }

    if (options.displayBounds !== undefined && options.displayBounds !== null) {
      this.setDisplayBounds(options.displayBounds);
    }
    if (options.perfProfile !== undefined && options.perfProfile !== null) {
      this.applyPerfProfile(options.perfProfile);
    }

    // W100: observe `device.lost` for the initial device.
    this._hookDeviceLost(this.device);

    this._resetFrameState();
  }

  get destroyed() {
    return this._destroyed;
  }

  get _directWriteScratch() {
    return this._stagingHelper ? this._stagingHelper._directWriteScratch : null;
  }

  set _directWriteScratch(value) {
    if (this._stagingHelper) {
      this._stagingHelper._directWriteScratch = value;
    }
  }

  get _clearZeroBuffer() {
    return this._stagingHelper ? this._stagingHelper._clearZeroBuffer : null;
  }

  set _clearZeroBuffer(value) {
    if (this._stagingHelper) {
      this._stagingHelper._clearZeroBuffer = value;
    }
  }

  get _clearZeroBufferBytes() {
    return this._stagingHelper ? this._stagingHelper._clearZeroBufferBytes : 0;
  }

  set _clearZeroBufferBytes(value) {
    if (this._stagingHelper) {
      this._stagingHelper._clearZeroBufferBytes = value;
    }
  }

  get _clearZeroScratch() {
    return this._stagingHelper ? this._stagingHelper._clearZeroScratch : null;
  }

  set _clearZeroScratch(value) {
    if (this._stagingHelper) {
      this._stagingHelper._clearZeroScratch = value;
    }
  }

  get _gpuDetileSrcBuffer() {
    return this._stagingHelper ? this._stagingHelper._gpuDetileSrcBuffer : null;
  }

  set _gpuDetileSrcBuffer(value) {
    if (this._stagingHelper) {
      this._stagingHelper._gpuDetileSrcBuffer = value;
    }
  }

  get _gpuDetileSrcBufferBytes() {
    return this._stagingHelper ? this._stagingHelper._gpuDetileSrcBufferBytes : 0;
  }

  set _gpuDetileSrcBufferBytes(value) {
    if (this._stagingHelper) {
      this._stagingHelper._gpuDetileSrcBufferBytes = value;
    }
  }

  get _wtOriginScratch() {
    return this._stagingHelper ? this._stagingHelper._wtOriginScratch : null;
  }

  get _wtDstScratch() {
    return this._stagingHelper ? this._stagingHelper._wtDstScratch : null;
  }

  get _wtSizeScratch() {
    return this._stagingHelper ? this._stagingHelper._wtSizeScratch : null;
  }

  get _wtLayoutOffsetOnlyScratch() {
    return this._stagingHelper ? this._stagingHelper._wtLayoutOffsetOnlyScratch : null;
  }

  get _wtLayoutBprScratch() {
    return this._stagingHelper ? this._stagingHelper._wtLayoutBprScratch : null;
  }

  get _wtLayoutRpiScratch() {
    return this._stagingHelper ? this._stagingHelper._wtLayoutRpiScratch : null;
  }

  get _wtLayoutFullScratch() {
    return this._stagingHelper ? this._stagingHelper._wtLayoutFullScratch : null;
  }

  get _wtStageLayoutScratch() {
    return this._stagingHelper ? this._stagingHelper._wtStageLayoutScratch : null;
  }

  get framesPresented() {
    return this.frameCount;
  }

  get presentCount() {
    return this._presentCount;
  }

  get realPackDrawCount() {
    return this._realPackDrawCount;
  }

  get fallbackDrawCount() {
    return this._fallbackDrawCount;
  }

  get unboundBindGroupCount() {
    return this._unboundBindGroupCount;
  }

  get skippedDrawCount() {
    return this._skippedDrawCount;
  }

  get swapchain() {
    return this._swapchain;
  }

  get firstVisibleFrame() {
    return this._firstVisibleFrameNotified;
  }

  get firstVisibleFrameMs() {
    return this._firstVisibleFrameMs;
  }

  get firstPresentMs() {
    return this._firstPresentMs;
  }

  get blackLoadingMs() {
    return this._blackLoadingMs;
  }

  get gpuTimer() {
    return this.passTimer;
  }

  set gpuTimer(timer) {
    this.passTimer = timer;
  }

  get shaderPack() {
    return this._shaderPackOverride !== undefined ? this._shaderPackOverride : this.wgslPackCache;
  }

  set shaderPack(pack) {
    this._shaderPackOverride = pack;
  }

  /**
   * #2085 / #2113: Synchronize the active ReflectionRegistry into WebGpuPipelineCache so
   * graphics pipeline creation automatically resolves FSSM `vs_outputs`/`ps_inputs` remaps.
   */
  _syncPipelineCacheReflectionRegistry() {
    if (
      this.pipelineCache &&
      typeof this.pipelineCache.setReflectionRegistry === 'function'
    ) {
      try {
        this.pipelineCache.setReflectionRegistry(this.reflectionRegistry || null);
      } catch (_) {
        // Non-fatal: ignore custom mock pipelineCache registry errors.
      }
    }
  }

  /**
   * #2170 / #2177: Wire `wgslPackCache` as `wgslSourceProvider` on `WebGpuPipelineCache`
   * so post-compile WGSL text eviction can lazily re-decode raw WGSL on demand whenever
   * inter-stage `@location` / `@interpolate(flat)` patching needs source text.
   */
  _syncPipelineCacheWgslSourceProvider(force = false) {
    if (
      !this.pipelineCache ||
      typeof this.pipelineCache.setWgslSourceProvider !== 'function'
    ) {
      return;
    }
    if (!force && this._hasExplicitPipelineCacheSourceProvider) {
      return;
    }
    if (
      !force &&
      this.pipelineCache._wgslSourceProvider !== undefined &&
      this.pipelineCache._wgslSourceProvider !== null &&
      this.pipelineCache._wgslSourceProvider !== this.wgslPackCache &&
      !this._ownsPipelineCache
    ) {
      return;
    }
    try {
      this.pipelineCache.setWgslSourceProvider(this.wgslPackCache || null);
    } catch (_) {
      // Non-fatal: ignore custom mock pipelineCache provider errors.
    }
  }

  /**
   * #2177: Apply a lossless hardware-adaptive performance profile across `rtPool`,
   * `resourceRegistry`, `prewarmBridge`, and display-native swapchain bounds (if present).
   */
  applyPerfProfile(profileOrName) {
    return applyPerfProfileToProcessor(this, profileOrName);
  }

  /**
   * #2177: Update display-native physical pixel bounds and forward them to `swapchain.setDisplayBounds(...)`.
   */
  setDisplayBounds(boundsOrWidth, screenHeight, dpr = 1) {
    return this._presentSurface.setDisplayBounds(this, boundsOrWidth, screenHeight, dpr);
  }

  /**
   * #2085 / #2113: Register a compiled GPUShaderModule's ID, WGSL source, and stage reflection
   * metadata (including FSSM `vs_outputs` / `ps_inputs`) with WebGpuPipelineCache so
   * `_applyInterstageCompatibility` can apply SPI_PS_INPUT_CNTL `@location` remaps automatically.
   */
  _registerShaderModuleWithPipelineCache(id, entry, wgslCode = null) {
    return registerShaderModuleWithPipelineCache(this, id, entry, wgslCode);
  }

  /**
   * #1613 / #2054 / #2116: Return true when the processor has no live frame uploads, pass
   * commands, or active shader/pipeline compiles so background prewarm work may proceed.
   */
  isPrewarmIdle() {
    if (this._destroyed || this._deviceLost || this._deviceRecovering) {
      return false;
    }
    if (this._hasPendingUploadCommands || (this._presentState && this._presentState.activePass)) {
      return false;
    }
    const rsExt = this._renderStateExt;
    if (rsExt && ((rsExt.pendingAsyncRenderPipelines && rsExt.pendingAsyncRenderPipelines.size > 0) || (rsExt.pendingAsyncComputePipelines && rsExt.pendingAsyncComputePipelines.size > 0))) {
      return false;
    }
    if (Array.isArray(this._passCommands) && this._passCommands.length > 0) {
      return false;
    }
    if (typeof this._pendingShaderCompiles === 'number' && this._pendingShaderCompiles > 0) {
      return false;
    }
    if (typeof this._inFlightPipelineCompiles === 'number' && this._inFlightPipelineCompiles > 0) {
      return false;
    }
    if (
      this._compileQueue &&
      typeof this._compileQueue.length === 'number' &&
      this._compileQueue.length > 0
    ) {
      return false;
    }
    if (this._activeRangedShaderCompiles > 0) {
      return false;
    }
    if (
      Array.isArray(this._rangedShaderCompileQueue) &&
      this._rangedShaderCompileQueue.length > 0
    ) {
      return false;
    }
    if (this._inFlightRangedShaders && this._inFlightRangedShaders.size > 0) {
      return false;
    }
    if (this.asyncPipelineCache && typeof this.asyncPipelineCache.getStats === 'function') {
      try {
        const st = this.asyncPipelineCache.getStats();
        if (st && ((st.inFlight || 0) > 0 || (st.queued || 0) > 0)) {
          return false;
        }
      } catch (_) {
        // Ignore custom mock asyncPipelineCache errors.
      }
    }
    return true;
  }

  _pumpPrewarmBridge() {
    if (
      !this._destroyed &&
      this.prewarmBridge &&
      typeof this.prewarmBridge.pump === 'function'
    ) {
      try {
        this.prewarmBridge.pump();
      } catch (_) {
        // Non-fatal: prewarm pump errors must never disrupt frame completion.
      }
    }
  }

  /**
   * #1608 / #2116: Resolve a 64-bit shader hash (`string | bigint`) for an active render or
   * compute pipeline ID to attribute WebGPU pass timestamps in `GpuTimeTable`.
   */
  _resolveShaderHashForPipeline(pipelineId, kind) {
    if (pipelineId === null || pipelineId === undefined) {
      return 0n;
    }
    if (kind === 'compute') {
      const cMeta = this._computePipelineMeta ? this._computePipelineMeta.get(pipelineId) : null;
      const csId = cMeta && cMeta.csShaderId !== undefined ? cMeta.csShaderId : null;
      const csEntry = csId !== null ? this.shaderModules.get(csId) : null;
      if (csEntry) {
        return csEntry.resolvedHash || csEntry.requestedHash || csEntry.hashHex || 0n;
      }
      return 0n;
    }
    const rMeta = this._pipelineMeta.get(pipelineId);
    if (!rMeta) {
      return 0n;
    }
    const fsEntry = rMeta.fsShaderId ? this.shaderModules.get(rMeta.fsShaderId) : null;
    if (fsEntry) {
      const fsHash = fsEntry.resolvedHash || fsEntry.requestedHash || fsEntry.hashHex;
      if (fsHash) return fsHash;
    }
    const vsEntry = rMeta.vsShaderId ? this.shaderModules.get(rMeta.vsShaderId) : null;
    if (vsEntry) {
      const vsHash = vsEntry.resolvedHash || vsEntry.requestedHash || vsEntry.hashHex;
      if (vsHash) return vsHash;
    }
    return 0n;
  }

  get requireNonBlackFrame() {
    return this._requireNonBlackFrame;
  }

  get suppressedBlackFrames() {
    return this._suppressedBlackFrames;
  }

  get lastSampledMaxLuma() {
    return this._lastSampledMaxLuma;
  }

  get swapchainProbeCount() {
    return this._swapchainProbeCount;
  }

  get swapchainProbeInFlight() {
    return this._swapchainProbeInFlight;
  }

  get swapchainProbeSupported() {
    return this._swapchainProbeSupported;
  }

  get swapchainProbeErrorCount() {
    return this._swapchainProbeErrorCount;
  }

  get swapchainProbeConsecutiveErrors() {
    return this._swapchainProbeConsecutiveErrors;
  }

  get swapchainProbeTimeoutCount() {
    return this._swapchainProbeTimeoutCount;
  }

  get gpuStallWarnCount() {
    return this._gpuStallWarnCount;
  }

  setFrameLuminanceMeta(meta) {
    this._pendingFrameLuminance = meta !== undefined ? meta : null;
  }

  get gpuAdapter() {
    return this._gpuAdapter;
  }

  get chunkedWriteBufferUploads() {
    return this._chunkedWriteBufferUploads;
  }

  setGpuAdapter(adapterInfo) {
    this._gpuAdapter =
      adapterInfo && typeof adapterInfo === 'object'
        ? Object.freeze(sanitizeGpuAdapterInfo(adapterInfo))
        : null;
  }

  addFirstVisibleFrameListener(listener) {
    if (typeof listener !== 'function') {
      return () => {};
    }
    this._firstVisibleFrameListeners.add(listener);
    return () => {
      this._firstVisibleFrameListeners.delete(listener);
    };
  }

  get validationErrorCount() {
    return this._validationErrorCount;
  }

  get rangedShaderFetches() {
    return this._rangedShaderFetches;
  }

  get rangedShaderReady() {
    return this._rangedShaderReady;
  }

  get rangedShaderErrors() {
    return this._rangedShaderErrors;
  }

  get rangedPackThresholdBytes() {
    return this._activeShaderPackStreamThresholdBytes;
  }

  get rangedPackActive() {
    const cacheStats =
      this.wgslPackCache && typeof this.wgslPackCache.getStats === 'function'
        ? this.wgslPackCache.getStats()
        : null;
    const mode =
      cacheStats && typeof cacheStats.mode === 'string'
        ? cacheStats.mode.trim().toLowerCase()
        : 'buffer';
    return mode === 'ranged' || mode === 'mixed';
  }

  get asyncShaderPendingCount() {
    return this._inFlightRangedShaders.size;
  }

  get deferredShaderCount() {
    return this._liveDeferredRangedShaderCount;
  }

  get rangedShaderQueuedCount() {
    return this._rangedShaderCompileQueue.length;
  }

  get rangedShaderCompileTimeouts() {
    return this._rangedShaderCompileTimeouts;
  }

  _ensureValidationErrorHooked() {
    return this._deviceRecovery.ensureValidationErrorHooked(this);
  }

  addValidationErrorListener(callback) {
    return this._deviceRecovery.addValidationErrorListener(this, callback);
  }

  getValidationErrors() {
    return this._deviceRecovery.getValidationErrors(this);
  }

  clearValidationErrors() {
    return this._deviceRecovery.clearValidationErrors(this);
  }

  _unhookDeviceUncapturedError() {
    return this._deviceRecovery.unhookDeviceUncapturedError(this);
  }

  _hookDeviceUncapturedError(device) {
    return this._deviceRecovery.hookDeviceUncapturedError(this, device);
  }

  _unhookSwapchainValidation() {
    return this._deviceRecovery.unhookSwapchainValidation(this);
  }

  attachSwapchain(swapchain, opts = {}) {
    return this._deviceRecovery.attachSwapchain(this, swapchain, opts);
  }

  bindDevice(newDevice, opts = {}) {
    return this._deviceRecovery.bindDevice(this, newDevice, opts);
  }

  _recordValidationError(eventOrRecord) {
    return this._deviceRecovery.recordValidationError(this, eventOrRecord);
  }

  _recordOpValidationError(operation, errOrMessage, errorType = 'validation') {
    return this._deviceRecovery.recordOpValidationError(this, operation, errOrMessage, errorType);
  }

  _getRenderStateExtension() {
    let ext = this.extension;
    while (ext) {
      if (ext.bindGroupLayouts instanceof Map && ext.pipelineLayouts instanceof Map) {
        return ext;
      }
      ext = ext.next || null;
    }
    return null;
  }

  _getTexturePacketsExtension() {
    let ext = this.extension;
    while (ext) {
      if (
        typeof ext.getStats === 'function' &&
        (ext._bc3dFallbackTextures instanceof Set ||
          (ext.stats &&
            typeof ext.stats === 'object' &&
            ext.stats.bc3dFallbacks !== undefined))
      ) {
        return ext;
      }
      ext = ext.next || null;
    }
    return null;
  }

  _getRenderTargetFormat() {
    if (
      this._swapchain &&
      !this._swapchain.isDestroyed &&
      this._swapchain.usesBlitFallback === true &&
      typeof this._swapchain.streamFormat === 'string' &&
      this._swapchain.streamFormat.length > 0
    ) {
      return this._swapchain.streamFormat;
    }
    return this._swapchainViewFormat || this.format;
  }

  selectFallbackShaderProfile(drawState) {
    return selectFallbackShaderProfile(drawState);
  }

  setFallbackDrawContext(drawState) {
    return this._fallbackShaders.setFallbackDrawContext(this, drawState);
  }

  resolveFallbackShader(hash, stage, drawStateOrOptions) {
    return this._fallbackShaders.resolveFallbackShader(this, hash, stage, drawStateOrOptions);
  }

  _recordFallbackProfileUsage(profile) {
    return this._fallbackShaders.recordFallbackProfileUsage(this, profile);
  }

  _invalidateSpecializedPipelinesFor(pipelineId) {
    return this._fallbackShaders.invalidateSpecializedPipelinesFor(this, pipelineId);
  }

  _invalidateSpecializedBindGroupsFor(bindGroupId) {
    return this._fallbackShaders.invalidateSpecializedBindGroupsFor(this, bindGroupId);
  }

  _ensureCommandStreamFallbackProfiles() {
    return this._fallbackShaders.ensureCommandStreamFallbackProfiles(this);
  }

  _scanCommandBufferFallbackProfiles(view, startOffset = 0, endOffset = view.byteLength) {
    return this._fallbackShaders.scanCommandBufferFallbackProfiles(
      this,
      view,
      startOffset,
      endOffset
    );
  }

  _getOrCreateSpecializedFallbackPipeline(pipeMeta, profile) {
    return this._fallbackShaders.getOrCreateSpecializedFallbackPipeline(this, pipeMeta, profile);
  }

  _getOrCreateSpecializedBindGroup(pipeId, profile, specPipeline, groupIndex, bgMeta) {
    return this._fallbackShaders.getOrCreateSpecializedBindGroup(
      this,
      pipeId,
      profile,
      specPipeline,
      groupIndex,
      bgMeta
    );
  }

  _getNowMs() {
    const val = typeof this._validationNow === 'function' ? this._validationNow() : defaultNowMs();
    return typeof val === 'number' && Number.isFinite(val) ? val : Date.now();
  }

  _resetPerFrameDrawCounters() {
    this._frameDrawsThisFrame = 0;
    this._frameRealPackDrawsThisFrame = 0;
    this._frameFallbackDrawsThisFrame = 0;
    this._frameNonClearDrawsThisFrame = 0;
  }

  _notifyFirstPresent(info = {}) {
    if (this._firstPresentNotified) {
      return false;
    }
    this._firstPresentNotified = true;
    const ts =
      typeof info.timestampMs === 'number' && Number.isFinite(info.timestampMs)
        ? info.timestampMs
        : this._getNowMs();
    if (this._firstPresentMs === null) {
      this._firstPresentMs = ts;
    }
    const payload =
      info && typeof info === 'object'
        ? {
            ...info,
            timestampMs: ts,
            gpuAdapter:
              info.gpuAdapter !== undefined ? info.gpuAdapter : this._gpuAdapter,
          }
        : {
            timestampMs: ts,
            gpuAdapter: this._gpuAdapter,
          };
    if (typeof this._onFirstPresent === 'function') {
      try {
        this._onFirstPresent(payload);
      } catch (_) {
        // Telemetry hooks must never break frame presentation.
      }
    }
    return true;
  }

  _notifyFirstVisibleFrame(info = {}) {
    if (this._firstVisibleFrameNotified) {
      return false;
    }
    this._firstVisibleFrameNotified = true;
    // W338: Destroy the pre-allocated swapchain luminance probe buffer immediately
    // once first-visible-frame fires so there is zero steady-state overhead.
    this._destroySwapchainProbeBuffer();
    // Keep swapchain visible-frame state in sync (e.g. when first-visible-frame fires from
    // Bink2 / splash presentation) so WgpuSwapchain can drop COPY_SRC and never re-probe.
    if (
      this._swapchain &&
      !this._swapchain.isDestroyed &&
      this._swapchain.hasVisibleContent !== true &&
      this._swapchain.hasFirstVisibleFrame !== true &&
      typeof this._swapchain.confirmVisibleFrame === 'function'
    ) {
      try {
        const visibleTs =
          info &&
          typeof info.firstVisibleFrameMs === 'number' &&
          Number.isFinite(info.firstVisibleFrameMs)
            ? info.firstVisibleFrameMs
            : this._firstVisibleFrameMs !== null
              ? this._firstVisibleFrameMs
              : this._getNowMs();
        this._swapchain.confirmVisibleFrame({
          timestampMs: visibleTs,
          realPackDraws:
            info && typeof info.realPackDrawsThisFrame === 'number'
              ? info.realPackDrawsThisFrame
              : this._realPackDrawCount,
        });
      } catch (_) {
        // Swapchain telemetry must never break frame presentation.
      }
    }
    if (typeof this._onFirstVisibleFrame === 'function') {
      try {
        this._onFirstVisibleFrame(info);
      } catch (_) {
        // Telemetry hooks must never break frame presentation.
      }
    }
    if (this._firstVisibleFrameListeners && this._firstVisibleFrameListeners.size > 0) {
      for (const listener of this._firstVisibleFrameListeners) {
        try {
          listener(info);
        } catch (_) {
          // Telemetry listeners must never break frame presentation.
        }
      }
    }
    return true;
  }

  _resolveBinkPresenterCtor() {
    if (this._BinkVideoPresenterCtor === null || this._BinkVideoPresenterCtor === false) {
      return null;
    }
    return resolveSubsystemCtor(
      this._BinkVideoPresenterCtor,
      'PlayGta6BinkPresenter',
      'BinkVideoPresenter',
      './bink_presenter.js'
    );
  }

  _resolveSplashFrameBridgeCtor() {
    if (this._SplashFrameBridgeCtor === null || this._SplashFrameBridgeCtor === false) {
      return null;
    }
    return resolveSubsystemCtor(
      this._SplashFrameBridgeCtor,
      'PlayGta6SplashFrameBridge',
      'SplashFrameBridge',
      './splash_frame_bridge.js'
    );
  }

  _syncBinkPresentationFormat(targetFormat = this.format) {
    return this._presentSurface.syncBinkPresentationFormat(this, targetFormat);
  }

  _ensureSplashBridge() {
    return this._presentSurface.ensureSplashBridge(this);
  }

  _resolveSplashTargetSize(swapTexture, framePayload, extraOptions) {
    return this._presentSurface.resolveSplashTargetSize(this, swapTexture, framePayload, extraOptions);
  }

  presentSplashFrame(framePayload, options = {}) {
    return this._presentSurface.presentSplashFrame(this, framePayload, options);
  }

  /** G66: the runtime's memory, where read-back results are written. */
  attachGuestMemory(buffer) {
    this._guestMemory = buffer || null;
  }

  _handleReadback(opcode, view, payloadOffset, payloadBytes, nonBlocking = false) {
    const req = decodeReadbackPayload(opcode, view, payloadOffset, payloadBytes);
    if (!req) {
      this._recordOpValidationError(opcode === OPCODES.READBACK_BUFFER ? 'ReadbackBuffer' : 'ReadbackTexture', `truncated payload (${payloadBytes}B)`);
      return;
    }
    req.nonBlocking = nonBlocking === true;
    this.readbackStats.requested += 1;
    if (!req.nonBlocking) { this._readbackFlushWanted = true; this._hasPendingBlockingReadback = true; }
    this._passCommands.push({ type: 'readback', nonBlocking: req.nonBlocking, run: (pc) => this._recordReadbackCopy(pc, req) });
  }

  /**
   * G66: the title may block on a fence guarding a read-back, and in the browser a read-back only
   * completes once its copy is submitted and mapped. Submit everything recorded up to the last
   * blocking read-back now (no present) so the maps start without waiting for a Present packet.
   * @returns {boolean} True when a flush ran.
   */
  _flushReadbacksNow() {
    this._readbackFlushWanted = false;
    this._hasPendingBlockingReadback = false;
    if (this._destroyed || !this.device || !this.ctx || this._deviceRecovering) return false;
    const cmds = this._passCommands;
    let last = -1;
    let lastAny = -1;
    for (let i = cmds.length - 1; i >= 0; i -= 1) {
      if (cmds[i] && cmds[i].type === 'readback') {
        if (lastAny < 0) lastAny = i;
        if (cmds[i].nonBlocking !== true) { last = i; break; }
      }
    }
    if (last < 0) last = lastAny;
    if (last < 0) return false;
    const tailLen = cmds.length - (last + 1);
    if (tailLen === 0) {
      // Common path: read-back is the last recorded command, so no tail references remain in
      // `_passCommandPool`. Reset the pool cleanly after submit so multi-readback loading phases
      // without Present never accumulate pooled slots or retain old pipeline/bindGroup refs.
      try {
        this._flushPresent({ readbackOnly: true });
      } finally {
        this._clearPassCommands();
      }
    } else {
      // Preserve tail commands (and keep `_passCommandPoolUsed` intact so any pooled slots in
      // `tail` are never overwritten before the frame's Present calls `_clearPassCommands()`).
      const tail = cmds.slice(last + 1);
      cmds.length = last + 1;
      try {
        this._flushPresent({ readbackOnly: true });
      } finally {
        cmds.length = tail.length;
        for (let i = 0; i < tail.length; i += 1) {
          cmds[i] = tail[i];
        }
        this._passCommands = cmds;
      }
    }
    this._earlyReadbackFlushes = (this._earlyReadbackFlushes || 0) + 1;
    return true;
  }

  _recordReadbackCopy(pc, req) {
    return this._presentSurface.recordReadbackCopy(this, pc, req);
  }

  _startRecordedReadbacks(submitted) {
    return this._presentSurface.startRecordedReadbacks(this, submitted);
  }

  _acquirePassCommand(type) {
    return this._passDispatch.acquirePassCommand(this, type);
  }

  _acquireSetBindGroup2Meta(groupIndex, bindGroupId) {
    return this._passDispatch.acquireSetBindGroup2Meta(this, groupIndex, bindGroupId);
  }

  _clearPassCommands() {
    return this._passDispatch.clearPassCommands(this);
  }

  _getCachedDataView(buffer) {
    return this._passDispatch.getCachedDataView(this, buffer);
  }

  _resetFrameState() {
    return this._passDispatch.resetFrameState(this);
  }

  _ensurePendingEncoder() {
    return this._passDispatch.ensurePendingEncoder(this);
  }

  _flushPendingUploads(retireStaging = true) {
    return this._stagingHelper.flushPendingUploads(this, retireStaging);
  }

  _advanceUniformRingForFrame(frameIndex) {
    return this._passDispatch.advanceUniformRingForFrame(this, frameIndex);
  }

  _evaluateNonBlackLuminance(input, fallbackWidth, fallbackHeight, extraOpts = null) {
    return this._presentSurface.evaluateNonBlackLuminance(
      this,
      input,
      fallbackWidth,
      fallbackHeight,
      extraOpts
    );
  }

  _evaluateCommandBufferNonBlackGate(markResult, activeSwapchain, width, height, summary) {
    return this._presentSurface.evaluateCommandBufferNonBlackGate(
      this,
      markResult,
      activeSwapchain,
      width,
      height,
      summary
    );
  }

  _clearSwapchainProbeTimeout() {
    return this._presentSurface.clearSwapchainProbeTimeout(this);
  }

  _destroySwapchainProbeBuffer() {
    return this._presentSurface.destroySwapchainProbeBuffer(this);
  }

  _ensureSwapchainProbeBuffer() {
    return this._presentSurface.ensureSwapchainProbeBuffer(this);
  }

  _resolveSwapchainProbeCapability(encoder, texture) {
    return this._presentSurface.resolveSwapchainProbeCapability(this, encoder, texture);
  }

  _recordSwapchainProbeError(stage, err, probeTarget = null, opts = null) {
    return this._presentSurface.recordSwapchainProbeError(this, stage, err, probeTarget, opts);
  }

  _encodeSwapchainProbeCopies(encoder, texture, probeCap, startMs, summary) {
    return this._presentSurface.encodeSwapchainProbeCopies(
      this,
      encoder,
      texture,
      probeCap,
      startMs,
      summary
    );
  }

  _startSwapchainProbeReadback(probeTarget) {
    return this._presentSurface.startSwapchainProbeReadback(this, probeTarget);
  }

  _beginSubsystemsForFrame(frameIndex) {
    return this._passDispatch.beginSubsystemsForFrame(this, frameIndex);
  }

  _ensureFrameBegun() {
    return this._passDispatch.ensureFrameBegun(this);
  }

  _endSubsystemsForFrame(workDoneFence = null, frameHints = null) {
    const completedFrame =
      this._frameBegunForIndex >= 0
        ? this._frameBegunForIndex
        : Math.max(0, this.frameCount - 1);
    const res = this._passDispatch.endSubsystemsForFrame(this, workDoneFence, frameHints);
    this._enforceBindGroupBudgetEndOfFrame(completedFrame);
    this._evictColdShaderModules();
    return res;
  }

  _getWorkDoneFence() {
    return this._passDispatch.getWorkDoneFence(this);
  }

  _noteWorkDoneFenceFailure(err) {
    return this._passDispatch.noteWorkDoneFenceFailure(this, err);
  }

  _notePresentSubmitFailure(err) {
    return this._passDispatch.notePresentSubmitFailure(this, err);
  }

  _logDiagnostic(level, message) {
    return this._passDispatch.logDiagnostic(this, level, message);
  }

  _resetStallProfileScratch() {
    return this._passDispatch.resetStallProfileScratch(this);
  }

  _formatStallProfileSummary() {
    return this._passDispatch.formatStallProfileSummary(this);
  }

  _maybeWarnGpuStall(opName, startMs, shaderHash = null, drawsCount = null, dispatchesCount = null, detail = null) {
    return this._passDispatch.maybeWarnGpuStall(
      this,
      opName,
      startMs,
      shaderHash,
      drawsCount,
      dispatchesCount,
      detail
    );
  }

  /**
   * W100: attach a `device.lost` observer to `device` once. Losses of a device that is no longer
   * current (replaced by recovery) and intentional `device.destroy()` (`reason: 'destroyed'`) or
   * processor teardown are ignored.
   *
   * @param {GPUDevice | null | undefined} device
   * @returns {boolean}
   */
  _hookDeviceLost(device) {
    return this._deviceRecovery.hookDeviceLost(this, device);
  }

  _handleDeviceLostInfo(info, device, generation) {
    return this._deviceRecovery.handleDeviceLostInfo(this, info, device, generation);
  }

  _maybeSignalDeviceLostFromError(err, source) {
    return this._deviceRecovery.maybeSignalDeviceLostFromError(this, err, source);
  }

  _signalDeviceLost(reason, source) {
    return this._deviceRecovery.signalDeviceLost(this, reason, source);
  }

  setDeviceLossListener(listener) {
    return this._deviceRecovery.setDeviceLossListener(this, listener);
  }

  get isDeviceLost() {
    return this._deviceLost;
  }

  get isDeviceRecovering() {
    return this._deviceRecovering;
  }

  /** W103: adapt the processor logger to AsyncPipelineCache's { warn, debug }(message, detail). */
  _createAsyncPipelineLogger() {
    const log = (level) => (message, detail) => {
      const suffix = detail && typeof detail.message === 'string' ? `: ${detail.message}` : '';
      this._logDiagnostic(level, `[wgpu_worker] ${message}${suffix}`);
    };
    return { warn: log('warn'), debug: log('debug') };
  }

  /** W103: point the async pipeline cache at `device`, settling pending compiles as stale. */
  _resetAsyncPipelineCache(device) {
    const cache = this.asyncPipelineCache;
    if (!cache || typeof cache.reset !== 'function') {
      return;
    }
    try {
      cache.reset(device || null);
    } catch (err) {
      this._logDiagnostic(
        'warn',
        `[wgpu_worker] async pipeline cache reset failed: ${sanitizeGpuErrorDetail(err)}`
      );
    }
  }

  /**
   * W103: whether pipeline `id` is still compiling asynchronously (draws/dispatches that use it
   * are skipped without a validation error until it is ready).
   *
   * @param {number} id
   * @returns {boolean}
   */
  isAsyncPipelinePending(id) {
    const hasLivePipeline = this.pipelines.has(id) || this.computePipelines.has(id);
    if (!hasLivePipeline) {
      if (this._releasedPipelines && this._releasedPipelines.size > 0 && this._releasedPipelines.has(id)) {
        this._requestReleasedPipelineRebuild(id);
        return true;
      }
      if (this._pendingRangedPipelines && this._pendingRangedPipelines.has(id)) {
        return true;
      }
      const renderStateExt = this._getRenderStateExtension();
      if (
        renderStateExt &&
        ((renderStateExt.pendingAsyncRenderPipelines &&
          renderStateExt.pendingAsyncRenderPipelines.has(id)) ||
          (renderStateExt.pendingAsyncComputePipelines &&
            renderStateExt.pendingAsyncComputePipelines.has(id)))
      ) {
        return true;
      }
    }
    const cache = this.asyncPipelineCache;
    if (!cache || typeof cache.isPending !== 'function') {
      return false;
    }
    try {
      return cache.isPending(id) === true;
    } catch (_) {
      return false;
    }
  }

  /**
   * W103: AsyncPipelineCache counters plus draws/dispatches skipped while a pipeline compiled,
   * or null when async pipeline compilation is disabled.
   */
  getAsyncPipelineStats() {
    const cache = this.asyncPipelineCache;
    if (!cache || typeof cache.getStats !== 'function') {
      return null;
    }
    let stats;
    try {
      stats = cache.getStats();
    } catch (_) {
      return null;
    }
    let renderStateSkips = 0;
    const ext = this.extension;
    if (ext && ext.telemetry && Number.isInteger(ext.telemetry.pendingAsyncPipelineSkips)) {
      renderStateSkips = ext.telemetry.pendingAsyncPipelineSkips;
    }
    return {
      ...(stats && typeof stats === 'object' ? stats : {}),
      prioritizeGraphics:
        stats && typeof stats.prioritizeGraphics === 'boolean'
          ? stats.prioritizeGraphics
          : typeof cache.prioritizeGraphics === 'boolean'
            ? cache.prioritizeGraphics
            : true,
      maxConcurrentCompiles:
        stats && Number.isInteger(stats.maxConcurrentCompiles)
          ? stats.maxConcurrentCompiles
          : Number.isInteger(cache.maxConcurrentCompiles)
            ? cache.maxConcurrentCompiles
            : stats && Number.isInteger(stats.maxConcurrent)
              ? stats.maxConcurrent
              : DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES,
      pendingAsyncPipelineSkips: this._pendingAsyncPipelineSkips + renderStateSkips,
    };
  }

  getDeviceLossStats() {
    return this._deviceRecovery.getDeviceLossStats(this);
  }

  beginDeviceRecovery() {
    return this._deviceRecovery.beginDeviceRecovery(this);
  }

  endDeviceRecovery(success) {
    return this._deviceRecovery.endDeviceRecovery(this, success);
  }

  setEnableResourceReplay(enabled, opts = null) {
    return this._deviceRecovery.setEnableResourceReplay(this, enabled, opts);
  }

  get resourceReplayEnabled() {
    return this._resourceReplayEnabled;
  }

  setEnableShadowBufferReplay(enabled, opts = null) {
    return this._deviceRecovery.setEnableShadowBufferReplay(this, enabled, opts);
  }

  get shadowBufferReplayEnabled() {
    return this._shadowBufferReplayEnabled;
  }

  get _shadowBufferBytes() {
    if (this.replayShadows) {
      return this.replayShadows.totalBytes;
    }
    return this._fallbackShadowBufferBytes;
  }

  set _shadowBufferBytes(value) {
    const next =
      typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
    if (this.replayShadows) {
      this.replayShadows._totalBytes = next;
    } else {
      this._fallbackShadowBufferBytes = next;
    }
  }

  get _shadowBufferEvictions() {
    if (this.replayShadows) {
      return this.replayShadows.evictions;
    }
    return this._fallbackShadowBufferEvictions;
  }

  set _shadowBufferEvictions(value) {
    const next =
      typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
    if (this.replayShadows) {
      this.replayShadows._evictions = next;
    } else {
      this._fallbackShadowBufferEvictions = next;
    }
  }

  _clearShadowBuffers() {
    return this._deviceRecovery.clearShadowBuffers(this);
  }

  _onBindGroupCreated(id, layoutId = 0) { if (this._recreatingEvictedBindGroupId !== id && this._bindGroupBudget) this._bindGroupBudget.recordCreate(id, layoutId, this.frameCount); }
  _onBindGroupDestroyed(id) { if (this._bindGroupBudget) this._bindGroupBudget.recordDestroy(id); }
  _ensureBindGroupLiveForBind(bindGroupId) { return typeof ensureBindGroupLiveForBind === 'function' ? ensureBindGroupLiveForBind(this, bindGroupId) : false; }
  _enforceBindGroupBudgetEndOfFrame(completedFrame) { const b = this._bindGroupBudget; return b && !b.destroyed && b.live > b.budget ? b.evictOverBudget(completedFrame, this._bindGroupBudgetEvictOpts) : null; }
  getBindGroupBudgetStats(topLimit) { return this._bindGroupBudget ? this._bindGroupBudget.getStats(topLimit) : null; }
  _noteShaderModuleLive(id, entry) {
    if (typeof noteShaderModuleLiveForProcessor !== 'function') return false;
    if (entry && typeof entry.code === 'string' && !entry._wasCompacted && entry.code.length > 0) {
      entry._compiledWgslBytes = entry.code.length;
    }
    const wasLive = Boolean(this._shaderModuleLru && this._shaderModuleLru.has(id));
    const tracked = noteShaderModuleLiveForProcessor(this, id, entry);
    if (tracked) { if (wasLive) this._shaderModuleLruHits += 1; else this._shaderModuleLruMisses += 1; }
    return tracked;
  }
  _evictColdShaderModules(maxLive) { return typeof evictColdShaderModulesForProcessor === 'function' ? evictColdShaderModulesForProcessor(this, maxLive) : 0; }
  _rematerializeEvictedShaderEntry(id, entry) { return typeof rematerializeEvictedShaderEntry === 'function' ? rematerializeEvictedShaderEntry(this, this._resourceOps, id, entry) : null; }
  _pinShaderModuleIds(idA, idB) { if (typeof pinProcessorShaderIds === 'function') pinProcessorShaderIds(this, idA, idB); }
  _unpinShaderModuleIds(idA, idB) { if (typeof unpinProcessorShaderIds === 'function') unpinProcessorShaderIds(this, idA, idB); }
  getShaderModuleLruStats() { return this._shaderModuleLru ? this._shaderModuleLru.getStats() : null; }
  getTextureClearStats() { return this._textureClearTracker ? this._textureClearTracker.getStats() : null; }
  getTextureTwinStats() { return this._textureTwins && typeof this._textureTwins.getStats === 'function' ? this._textureTwins.getStats() : null; }
  trimReplayBindGroupsToBytes(targetBytes = 0) { return this._deviceRecovery.trimReplayBindGroupsToBytes(this, targetBytes); }
  _noteTextureWrite(textureId, mipLevel, originX, originY, originZ, width, height, depthOrArrayLayers) { if (typeof noteTextureWriteForProcessor === 'function') noteTextureWriteForProcessor(this, textureId, mipLevel, originX, originY, originZ, width, height, depthOrArrayLayers); if (this._textureTwins) { if (typeof this._textureTwins.markTextureSubresourceWritten === 'function' && Number.isInteger(mipLevel) && mipLevel >= 0) this._textureTwins.markTextureSubresourceWritten(textureId, mipLevel, Number.isInteger(originZ) && originZ >= 0 ? originZ : 0, Number.isInteger(depthOrArrayLayers) && depthOrArrayLayers > 0 ? depthOrArrayLayers : 1); else this._textureTwins.markTextureWritten(textureId); } }
  _flushPendingTextureClearsForIds(idA, idB = undefined, submitImmediately = false) { return typeof flushPendingTextureClearsForProcessor === 'function' ? flushPendingTextureClearsForProcessor(this, idA, idB, submitImmediately) : 0; }

  _touchReplayBindGroup(id) {
    this._ensureBindGroupLiveForBind(id);
    if (this._bindGroupBudget) this._bindGroupBudget.touch(id, this.frameCount);
    return this._deviceRecovery.touchReplayBindGroup(this, id);
  }

  clearReplayLog() { return this._deviceRecovery.clearReplayLog(this); }
  _evictOldestReplayBindGroup() { return this._deviceRecovery.evictOldestReplayBindGroup(this); }
  _recordReplayPacket(opcode, view, payloadOffset, payloadBytes) { return this._deviceRecovery.recordReplayPacket(this, opcode, view, payloadOffset, payloadBytes); }
  _recordReplayPacketsFrom(view, offset, endOffset = view.byteLength) { return this._deviceRecovery.recordReplayPacketsFrom(this, view, offset, endOffset); }
  _forgetReplayResource(id) { return this._deviceRecovery.forgetReplayResource(this, id); }
  _dropShadowBuffer(id) { return this._deviceRecovery.dropShadowBuffer(this, id); }
  _recordShadowBufferWrite(view, payloadOffset, payloadBytes) { return this._deviceRecovery.recordShadowBufferWrite(this, view, payloadOffset, payloadBytes); }
  _shadowWriteLength(shadow) { return this._deviceRecovery.shadowWriteLength(this, shadow); }

  _collectOrderedReplayEntries() {
    return this._deviceRecovery.collectOrderedReplayEntries(this);
  }

  replayRecordedResources() {
    return this._deviceRecovery.replayRecordedResources(this);
  }

  _collectOrderedReplayEntriesForKeys(keys) {
    return this._deviceRecovery.collectOrderedReplayEntriesForKeys(this, keys);
  }

  _hasAnyLiveReplayEntryForId(id) {
    return this._deviceRecovery.hasAnyLiveReplayEntryForId(this, id);
  }

  _runSyncReplayChunk(fn) {
    return this._deviceRecovery.runSyncReplayChunk(this, fn);
  }

  async replayRecordedResourcesAsync(opts = {}) {
    return this._deviceRecovery.replayRecordedResourcesAsync(this, opts);
  }

  _replayOneEntry(entry) {
    return this._deviceRecovery.replayOneEntry(this, entry);
  }

  _replayShadowBufferWrites(onlyIds = null) {
    return this._deviceRecovery.replayShadowBufferWrites(this, onlyIds);
  }

  getResourceReplayStats() {
    return this._deviceRecovery.getResourceReplayStats(this);
  }

  /**
   * Wave-10 Track 1 (#2293, refs #1077): return trimmable idle staging bytes with zero
   * steady-state allocations when GpuStagingPool exposes internal counters.
   *
   * @returns {number}
   */
  _getTrimmableStagingBytes() {
    return getTrimmableStagingBytes(this.stagingPool, 0);
  }

  /**
   * Wave-10 Track 1 (#2293, refs #1077): reclaim only idle/recycled staging slabs and upload
   * scratch already finished on the GPU. Never touches active/in-flight uploads or VRAM quality.
   *
   * @param {number} targetBytes
   * @param {string} [level]
   * @returns {number}
   */
  _trimIdleStagingToBytes(targetBytes, level) {
    const reclaimedBytes = trimIdleStagingPool(this.stagingPool, targetBytes, level);
    if (reclaimedBytes > 0) {
      this._stagingSceneTransitionTrimBytes += reclaimedBytes;
    }
    return reclaimedBytes;
  }

  /**
   * Register lossless CPU-trimmable pools with `this.memoryPressure`:
   * 1. `replay-shadows` (priority 100): redundant CPU shadow copies already uploaded to VRAM.
   * 2. `remapped-bind-groups` (priority 85): derived auto-layout remapped GPUBindGroup cache.
   * 3. `presentx-bind-groups` (priority 80): derived PresentX plane GPUBindGroup cache.
   * 4. `replay-bind-groups` (priority 75): retained device-loss replay bind-group payloads.
   * 5. `staging-pool-idle` (priority 50): idle/recycled staging slabs already completed on GPU.
   */
  _registerMemoryPressurePools() {
    return registerMemoryPressurePoolsForProcessor(this);
  }

  getMemoryPressureStats() {
    return getMemoryPressureStatsForProcessor(this);
  }

  applyMemoryPressure(level, options) {
    return applyMemoryPressureForProcessor(this, level, options);
  }

  _resetDeviceResources() {
    if (this._passAliasResolver && typeof this._passAliasResolver.onDeviceLost === 'function') { try { this._passAliasResolver.onDeviceLost(); } catch (_) {} }
    return this._deviceRecovery.resetDeviceResources(this);
  }

  _recreateOwnedSubsystems(device) {
    return this._deviceRecovery.recreateOwnedSubsystems(this, device);
  }

  /**
   * #663 / #709 / W112 / W121: Configure the WebGPU canvas context / swapchain to match the
   * swapchain attachment format declared by the command stream with console-accurate color
   * presentation:
   * - `bgra8unorm-srgb` / `rgba8unorm-srgb`: prefers zero-copy direct sRGB canvas views via
   *   `viewFormats` (`usesBlitFallback = false`); if the browser rejects `viewFormats`, falls back
   *   to an offscreen sRGB intermediate with `applySrgbEncode: true` so linear samples are
   *   re-encoded to sRGB before writing to the non-sRGB SDR canvas (preventing double-darkened
   *   gamma).
   * - `rgba16float` / `rg11b10ufloat` / `rgba32float` (linear HDR / scRGB): guards optional
   *   device features (`rg11b10ufloat-renderable`, `float32-filterable`) and by default renders
   *   to an offscreen linear HDR intermediate + ACES/Reinhard tonemapped linear->sRGB blit onto
   *   the SDR canvas (`hdrMode: 'extended'` with `toneMapMode: 'none'` preserves direct
   *   `rgba16float` canvas output).
   * - `rgb10a2unorm`: uses offscreen intermediate blit with `applySrgbEncode: false` by default
   *   (10-bit SDR) or linear tonemapping when explicitly configured via `rgb10a2Transfer: 'linear'`.
   * - `bgra8unorm` / `rgba8unorm`: direct zero-overhead SDR canvas path.
   *
   * @param {string} declaredFormat
   * @returns {boolean}
   */
  setSwapchainFormat(declaredFormat) {
    return this._presentSurface.setSwapchainFormat(this, declaredFormat);
  }

  setSwapchainToneMapOptions(opts = {}) {
    return this._presentSurface.setSwapchainToneMapOptions(this, opts);
  }

  /**
   * W121: Configure the swapchain for a stream-declared back-buffer format
   * (alias for `setSwapchainFormat(declaredFormat)`).
   *
   * @param {string} declaredFormat
   * @returns {boolean}
   */
  configureForStreamFormat(declaredFormat) {
    return this.setSwapchainFormat(declaredFormat);
  }

  rebindDevice(newDevice, newCtx, opts = {}) {
    const _rebound = this._deviceRecovery.rebindDevice(this, newDevice, newCtx, opts); if (this._passAliasResolver && typeof this._passAliasResolver.setDevice === 'function') { try { this._passAliasResolver.setDevice(newDevice); } catch (_) {} } return _rebound;
  }

  /**
   * Begin a frame epoch across enabled subsystems (staging pool, uniform ring,
   * pass timer, and deferred resource GC) and reset transient pass state.
   *
   * @param {number} [frameIndex]
   */
  beginFrame(frameIndex) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    // Submit any out-of-frame staged uploads (e.g. init buffer writes) before rotating epochs.
    if (this._pendingEncoder && this._frameBegunForIndex === -1) {
      this._flushPendingUploads(true);
    }
    this._resetFrameState();
    const targetFrame = frameIndex !== undefined ? frameIndex : this.frameCount;
    this._beginSubsystemsForFrame(targetFrame);
  }

  /**
   * End the current frame epoch cleanly: flushes any uncommitted upload/uniform data,
   * retires staging chunks and deferred resources, and advances the RT pool epoch.
   */
  endFrame() {
    if (this._destroyed) {
      return;
    }
    if (
      this.uniformRing &&
      !this.uniformRing._destroyed &&
      typeof this.uniformRing.flush === 'function'
    ) {
      this.uniformRing.flush();
    }
    this._flushPendingUploads(false);
    const workDoneFence = this._getWorkDoneFence();
    this._drainDeferredGpuDestroys(workDoneFence, { immediate: workDoneFence === null });
    this._endSubsystemsForFrame(workDoneFence);
  }

  /**
   * Append a per-draw constant payload into the active DynamicUniformRing slot.
   * Flushed automatically in a single queue.writeBuffer before command submission.
   *
   * @param {ArrayBufferView | ArrayBuffer | SharedArrayBuffer} data
   * @returns {{ buffer: GPUBuffer, dynamicOffset: number, size: number, alignedSize: number }}
   */
  pushDrawConstants(data) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    if (!this.uniformRing || this.uniformRing._destroyed) {
      throw new Error(
        'DynamicUniformRing is not enabled; pass { uniformRing } or { enableUniformRing: true }'
      );
    }
    this._ensureFrameBegun();
    return this.uniformRing.pushConstants(data);
  }

  /**
   * Return the most recently resolved GPU pass timings from GpuPassTimer, or null
   * when timestamp queries are unsupported or no readback has completed yet.
   *
   * @returns {{ totalGpuMs: number, passes: Array<{ name: string, durationMs: number }> } | null}
   */
  getLastPassTimings() {
    if (!this._lastPassTimings) {
      return null;
    }
    return {
      totalGpuMs: this._lastPassTimings.totalGpuMs,
      passes: this._lastPassTimings.passes.map((p) => ({ name: p.name, durationMs: p.durationMs })),
    };
  }

  /**
   * Await any in-flight GPU pass timer readbacks (and collect one pending slot if queued),
   * updating and returning the latest pass timings snapshot.
   */
  async collectPassTimings() {
    if (this._destroyed || !this.passTimer || !this.passTimer.supported) {
      return this.getLastPassTimings();
    }
    if (this._pendingTimerReadbacks.size > 0) {
      await Promise.all(Array.from(this._pendingTimerReadbacks));
    }
    if (!this._destroyed) {
      if (typeof this.passTimer.flushReadbacks === 'function') {
        const results = await this.passTimer.flushReadbacks();
        if (Array.isArray(results) && results.length > 0 && !this._destroyed) {
          const latest = results[results.length - 1];
          if (latest) {
            this._lastPassTimings = latest;
          }
        }
      } else if (typeof this.passTimer.collectCompletedReadback === 'function') {
        const timing = await this.passTimer.collectCompletedReadback();
        if (timing && !this._destroyed) {
          this._lastPassTimings = timing;
        }
      }
    }
    return this.getLastPassTimings();
  }

  /**
   * Ensure `this.reflectionRegistry` is initialized (lazy construction when not injected).
   *
   * @returns {object}
   */
  _ensureReflectionRegistry() {
    return ensureReflectionRegistry(this);
  }

  loadReflectionManifest(jsonOrObj) {
    return loadReflectionManifestForProcessor(this, jsonOrObj);
  }

  loadStageReflection(jsonOrObj) {
    return loadStageReflectionForProcessor(this, jsonOrObj);
  }

  registerShaderReflectionKey(shaderId, hashOrName) {
    return registerShaderReflectionKeyForProcessor(this, shaderId, hashOrName);
  }

  loadWgslPack(buffer, packName) {
    return loadWgslPackForProcessor(this, buffer, packName);
  }

  loadShaderPackUrl(url, opts = {}) {
    return loadShaderPackUrlForProcessor(this, url, opts);
  }

  loadShaderPack(url, opts = {}) {
    return this.loadShaderPackUrl(url, opts);
  }

  getMissingShaders(opts) {
    return getMissingShadersForProcessor(this, opts);
  }

  getShaderFallbackStats() {
    return getShaderFallbackStatsForProcessor(this);
  }

  getMissingShaderSummary(opts) {
    return getMissingShaderSummaryForProcessor(this, opts);
  }

  getOrCreateDefaultSampler(kind = 'filtering') {
    return this._fallbackShaders.getOrCreateDefaultSampler(this, kind);
  }

  synthesizeFallbackSamplerEntries(reflectionGroupOrEntries, existingEntries = []) {
    return this._fallbackShaders.synthesizeFallbackSamplerEntries(
      this,
      reflectionGroupOrEntries,
      existingEntries
    );
  }

  _getBindGroupLayoutEntriesForSynthesis(pipelineId, groupIndex, pipeMeta, renderStateExt) {
    return this._fallbackShaders.getBindGroupLayoutEntriesForSynthesis(
      this,
      pipelineId,
      groupIndex,
      pipeMeta,
      renderStateExt
    );
  }

  /**
   * Resolve the GPUBindGroupLayout for a pipeline handle and group index, preferring
   * S6-reflected layouts built during pipeline creation and falling back to
   * `pipeline.getBindGroupLayout(groupIndex)`.
   *
   * @param {number} pipelineId
   * @param {number} groupIndex
   * @returns {GPUBindGroupLayout | null}
   */
  getBindGroupLayout(pipelineId, groupIndex) {
    return this._resourceOps.getBindGroupLayout(this, pipelineId, groupIndex);
  }

  acquireRenderTarget(desc, label) {
    return this._resourceOps.acquireRenderTarget(this, desc, label);
  }

  releaseRenderTarget(entry) {
    return this._resourceOps.releaseRenderTarget(this, entry);
  }

  /**
   * Notify the processor of a swapchain/viewport resize so idle transient render targets
   * in RenderTargetPool are invalidated cleanly.
   *
   * @param {number} [width]
   * @param {number} [height]
   * @returns {number} Number of invalidated idle render targets
   */
  onResize(width, height) {
    return this._presentSurface.resize(width, height, {
      host: this,
      skipCanvasResize: true,
      skipSwapchainResize: true,
    }).invalidatedRenderTargets;
  }

  handleResize(width, height) {
    return this.onResize(width, height);
  }

  reclaimOversizedRenderTargets(maxIdleFrames = this._oversizedRtReclaimIdleFrames) {
    return this._resourceOps.reclaimOversizedRenderTargets(this, maxIdleFrames);
  }

  trimTransientMemory(options = {}) {
    return this._resourceOps.trimTransientMemory(this, options);
  }

  notifySceneTransition(maxIdleFrames = this._oversizedRtReclaimIdleFrames) {
    return this._resourceOps.notifySceneTransition(this, maxIdleFrames);
  }

  _resolveShaderReflection(shaderId, shaderEntry, stageName) {
    return this._resourceOps.resolveShaderReflection(this, shaderId, shaderEntry, stageName);
  }

  _buildReflectedPipelineLayout(reflections, label) {
    return this._resourceOps.buildReflectedPipelineLayout(this, reflections, label);
  }

  _isFrameOrBatchActive() {
    return this._resourceOps.isFrameOrBatchActive(this);
  }

  _retireOrDestroyGpuResource(resource, byteSize = 0) {
    return this._resourceOps.retireOrDestroyGpuResource(this, resource, byteSize);
  }

  _decrementDeferredDestroyBytes(res) {
    return this._resourceOps.decrementDeferredDestroyBytes(this, res);
  }

  _drainDeferredGpuDestroys(workDoneFence = null, opts) {
    return this._resourceOps.drainDeferredGpuDestroys(this, workDoneFence, opts);
  }

  flushDeferredDestroys(options = {}) { return this._resourceOps.flushDeferredDestroys(this, options); }
  reclaimStallTimeVram(options = null) { return this._resourceOps.reclaimStallTimeVram(this, options); }
  getCompileGateStats() { return this.pipelineCache && typeof this.pipelineCache.getCompileGateStats === 'function' ? this.pipelineCache.getCompileGateStats() : null; }

  _flushAllDeferredGpuDestroysImmediate(alreadyDestroyed = null) {
    return this._resourceOps.flushAllDeferredGpuDestroysImmediate(this, alreadyDestroyed);
  }

  getDeviceCapabilities() {
    return {
      hasSubgroups: this._hasSubgroups,
      subgroupMinSize: this._subgroupMinSize,
      subgroupMaxSize: this._subgroupMaxSize,
    };
  }

  _getGpuObjectId(obj) {
    return this._resourceOps.getGpuObjectId(this, obj);
  }

  _clearBindGroupReuseCache() {
    return this._resourceOps.clearBindGroupReuseCache(this);
  }

  _evictBindGroupReuseKey(sigKey) {
    return this._resourceOps.evictBindGroupReuseKey(this, sigKey);
  }

  _invalidateBindGroupReuseFor(depKey, obj = null) {
    return this._resourceOps.invalidateBindGroupReuseFor(this, depKey, obj);
  }

  _buildBindGroupReuseSignature(layout, finalEntries) {
    return this._resourceOps.buildBindGroupReuseSignature(this, layout, finalEntries);
  }

  _isBindGroupCacheEntryLive(cached, layout, finalEntries) {
    return this._resourceOps.isBindGroupCacheEntryLive(this, cached, layout, finalEntries);
  }

  _storeBindGroupReuseEntry(sigKey, bindGroup, layout, entriesSnapshot, depKeys) {
    return this._resourceOps.storeBindGroupReuseEntry(
      this,
      sigKey,
      bindGroup,
      layout,
      entriesSnapshot,
      depKeys
    );
  }

  _destroyBufferIfPresent(id) {
    return this._resourceOps.destroyBufferIfPresent(this, id);
  }

  _destroyTextureIfPresent(id) {
    return this._resourceOps.destroyTextureIfPresent(this, id);
  }

  _acquireDirectWriteScratch(requiredBytes) {
    return this._stagingHelper.acquireDirectWriteScratch(requiredBytes);
  }

  _handleCreateBuffer(view, payloadOffset) {
    return this._resourceOps.handleCreateBuffer(this, view, payloadOffset);
  }

  _handleWriteBuffer(view, payloadOffset, payloadBytes) {
    return this._resourceOps.handleWriteBuffer(this, view, payloadOffset, payloadBytes);
  }

  _resolveShaderPayload(id, stage, rawCode, trimmed, hashOnlyHex) {
    return this._resourceOps.resolveShaderPayload(this, id, stage, rawCode, trimmed, hashOnlyHex);
  }

  _recordOversizedShaderHash(hashHex) {
    return this._resourceOps.recordOversizedShaderHash(this, hashHex);
  }

  _clearRangedShaderCompileQueue() {
    return this._resourceOps.clearRangedShaderCompileQueue(this);
  }

  _isAsyncPipelineCacheAtCapacity() {
    return this._resourceOps.isAsyncPipelineCacheAtCapacity(this);
  }

  _scheduleRangedShaderCompilePump(useMacrotask, delayMs = 0) {
    return this._resourceOps.scheduleRangedShaderCompilePump(this, useMacrotask, delayMs);
  }

  _enqueueRangedShaderCompile(runCompile, meta = null) {
    return this._resourceOps.enqueueRangedShaderCompile(this, runCompile, meta);
  }

  _dequeueNextRangedShaderCompileJob() {
    return this._resourceOps.dequeueNextRangedShaderCompileJob(this);
  }

  _drainRangedShaderCompileQueue() {
    return this._resourceOps.pumpRangedShaderCompileQueue(this);
  }

  _pumpRangedShaderCompileQueue() {
    return this._resourceOps.pumpRangedShaderCompileQueue(this);
  }

  _compileShaderModuleEntry(id, entry, allowDirectThrowOnEmpty) {
    return this._resourceOps.compileShaderModuleEntry(this, id, entry, allowDirectThrowOnEmpty);
  }

  _triggerLazyRangedShaderResolve(id, entry) {
    return this._resourceOps.triggerLazyRangedShaderResolve(this, id, entry);
  }

  ensureShaderModule(id) {
    return this._resourceOps.ensureShaderModule(this, id);
  }

  async flushPendingRangedShaders() {
    return this._resourceOps.flushPendingRangedShaders(this);
  }

  _isRangedShaderPending(shaderId) {
    return this._resourceOps.isRangedShaderPending(this, shaderId);
  }

  _copyPacketPayload(view, payloadOffset, payloadBytes) {
    return this._resourceOps.copyPacketPayload(view, payloadOffset, payloadBytes);
  }

  _registerPendingRangedPipeline(id, kind, opcode, shaderIds, view, payloadOffset, payloadBytes) {
    return this._resourceOps.registerPendingRangedPipeline(
      this,
      id,
      kind,
      opcode,
      shaderIds,
      view,
      payloadOffset,
      payloadBytes
    );
  }

  _onRangedShaderSettled(shaderId, succeeded) {
    return this._resourceOps.onRangedShaderSettled(this, shaderId, succeeded);
  }

  _invalidatePipelinesReferencingShader(shaderId) {
    return this._resourceOps.invalidatePipelinesReferencingShader(this, shaderId);
  }

  _scheduleRangedShaderResolve(id, stage, lookupHashHex, shaderGen, packCache, lookupKey) {
    return this._resourceOps.scheduleRangedShaderResolve(
      this,
      id,
      stage,
      lookupHashHex,
      shaderGen,
      packCache,
      lookupKey
    );
  }

  _handleCreateShaderModule(view, payloadOffset, payloadBytes) {
    return this._resourceOps.handleCreateShaderModule(this, view, payloadOffset, payloadBytes);
  }

  _handleCreateRenderPipeline(view, payloadOffset) {
    return this._resourceOps.handleCreateRenderPipeline(this, view, payloadOffset);
  }

  _normalizeTextureDescriptor(descriptor) {
    return this._resourceOps.normalizeTextureDescriptor(this, descriptor);
  }

  _createSafeTextureView(texture, viewDescriptor = null, textureId = null) {
    return this._resourceOps.createSafeTextureView(this, texture, viewDescriptor, textureId);
  }

  _createTrackedTexture(id, descriptor, was1D = false) {
    return this._resourceOps.createTrackedTexture(this, id, descriptor, was1D);
  }

  _recordTextureByteAccounting(id, texture, meta) {
    return this._resourceOps.recordTextureByteAccounting(this, id, texture, meta);
  }

  _reconcileTrackedTextureAfterExternalCreate(id, view, payloadOffset, isV2) {
    return this._resourceOps.reconcileTrackedTextureAfterExternalCreate(
      this,
      id,
      view,
      payloadOffset,
      isV2
    );
  }

  _handleCreateTexture(view, payloadOffset) {
    return this._resourceOps.handleCreateTexture(this, view, payloadOffset);
  }

  _handleCreateTexture2(view, payloadOffset) {
    return this._resourceOps.handleCreateTexture2(this, view, payloadOffset);
  }

  _handleWriteTexture(view, payloadOffset, payloadBytes) {
    return this._resourceOps.handleWriteTexture(this, view, payloadOffset, payloadBytes);
  }

  get gpuDetiler() {
    return this._gpuDetiler;
  }

  _getGpuDetilerApi() {
    return this._resourceOps.getGpuDetilerApi(this);
  }

  _resolveGpuDetilerCtor() {
    return this._resourceOps.resolveGpuDetilerCtor(this);
  }

  _isGpuDetilerAvailable() {
    return this._resourceOps.isGpuDetilerAvailable(this);
  }

  _ensureGpuDetiler() {
    return this._resourceOps.ensureGpuDetiler(this);
  }

  _acquireGpuDetileSrcBuffer(requiredBytes) {
    return this._stagingHelper.acquireGpuDetileSrcBuffer(
      this.device,
      requiredBytes,
      this._retireGpuResourceBound
    );
  }

  writeTiledTextureToGpu(texId, tiledBytes, layoutDesc = {}, options = {}) {
    return this._resourceOps.writeTiledTextureToGpu(this, texId, tiledBytes, layoutDesc, options);
  }

  detileTiledTextureUpload(params) {
    return this._resourceOps.detileTiledTextureUpload(this, params);
  }

  _acquireClearZeroBuffer(requiredBytes, minChunkBytes = CLEAR_TEXTURE_ROW_ALIGN) {
    return this._stagingHelper.acquireClearZeroBuffer(
      this.device,
      requiredBytes,
      minChunkBytes,
      this._retireGpuResourceBound
    );
  }

  _acquireClearZeroScratch(requiredBytes, minChunkBytes = CLEAR_TEXTURE_ROW_ALIGN) {
    return this._stagingHelper.acquireClearZeroScratch(requiredBytes, minChunkBytes);
  }

  _resolveClearTextureInfo(textureId, extMeta = null) {
    return this._stagingHelper.resolveClearTextureInfo(this, textureId, extMeta);
  }

  _clearTextureById(textureId, extMeta = null) {
    const res = this._stagingHelper.clearTextureById(this, textureId, extMeta);
    return typeof noteClearResultForTextureTwins === 'function' ? noteClearResultForTextureTwins(this, textureId, res) : res;
  }

  _handleClearTexture(view, payloadOffset) {
    return this._resourceOps.handleClearTexture(this, view, payloadOffset);
  }

  _resolveCopyTextureInfo(textureId, extTextureMetaMap = null) {
    return this._resourceOps.resolveCopyTextureInfo(this, textureId, extTextureMetaMap);
  }

  _encodeCopyTextureOnEncoder(encoder, copyParams) {
    return this._resourceOps.encodeCopyTextureOnEncoder(encoder, copyParams, this);
  }

  _copyTextureFromView(view, payloadOffset, extTextureMetaMap = null) {
    return this._resourceOps.copyTextureFromView(this, view, payloadOffset, extTextureMetaMap);
  }

  _handleCopyTexture(view, payloadOffset) {
    return this._resourceOps.handleCopyTexture(this, view, payloadOffset);
  }

  _handleCreateSampler(view, payloadOffset) {
    return this._resourceOps.handleCreateSampler(this, view, payloadOffset);
  }

  _handleCreateComputePipeline(view, payloadOffset) {
    return this._resourceOps.handleCreateComputePipeline(this, view, payloadOffset);
  }

  _buildComputePipelineDescriptorV1(view, payloadOffset) {
    return this._resourceOps.buildComputePipelineDescriptorV1(this, view, payloadOffset);
  }

  _registerComputePipelineV1(id, pipeline) {
    return this._resourceOps.registerComputePipelineV1(this, id, pipeline);
  }

  _handleCreateBindGroup(view, payloadOffset, payloadBytes) {
    return this._resourceOps.handleCreateBindGroup(this, view, payloadOffset, payloadBytes);
  }

  _dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes) {
    return typeof dispatchBindGroupExtensionPacket === 'function'
      ? dispatchBindGroupExtensionPacket(this, opcode, view, payloadOffset, payloadBytes, OPCODES)
      : this._passDispatch.dispatchExtensionPacket(this, opcode, view, payloadOffset, payloadBytes);
  }

  _handleDestroyResource(id) {
    return this._resourceOps.handleDestroyResource(this, id);
  }

  /** W103: reflected bind group layout of a pipeline that is still compiling asynchronously. */
  _pendingAsyncPipelineBindGroupLayout(pipelineId, groupIndex) {
    return this._passDispatch.pendingAsyncPipelineBindGroupLayout(this, pipelineId, groupIndex);
  }

  _resetActivePassState() {
    return this._passDispatch.resetActivePassState(this);
  }

  _invalidateActivePassBindGroup(slot) {
    return this._passDispatch.invalidateActivePassBindGroup(this, slot);
  }

  /** pipeline_memory_budget.js: a draw needs a released pipeline; rebuild it from its create packet. */
  _requestReleasedPipelineRebuild(id) {
    const mod = typeof globalThis !== 'undefined' ? globalThis.PlayGta6PipelineMemoryBudget : null;
    return Boolean(mod && mod.requestRebuild(this, id));
  }

  _passSetPipeline(pass, pipeline) {
    return this._passDispatch.passSetPipeline(this, pass, pipeline);
  }

  _passSetBindGroup(pass, slot, bindGroup, dynamicOffsets) {
    return this._passDispatch.passSetBindGroup(this, pass, slot, bindGroup, dynamicOffsets);
  }

  _passSetVertexBuffer(pass, slot, buffer, offset, size) {
    return this._passDispatch.passSetVertexBuffer(this, pass, slot, buffer, offset, size);
  }

  _passSetIndexBuffer(pass, buffer, format, offset, size) {
    return this._passDispatch.passSetIndexBuffer(this, pass, buffer, format, offset, size);
  }

  _passSetViewport(pass, x, y, w, h, minDepth, maxDepth) {
    return this._passDispatch.passSetViewport(this, pass, x, y, w, h, minDepth, maxDepth);
  }

  _passSetScissorRect(pass, x, y, w, h) {
    return this._passDispatch.passSetScissorRect(this, pass, x, y, w, h);
  }

  _passSetStencilReference(pass, ref) {
    return this._passDispatch.passSetStencilReference(this, pass, ref);
  }

  _passSetBlendConstant(pass, r, g, b, a) {
    return this._passDispatch.passSetBlendConstant(this, pass, r, g, b, a);
  }

  _clearPresentPassBindings() {
    return this._passDispatch.clearPresentPassBindings(this);
  }

  _bindPresentVertexBuffer(slot, bufferId, buffer, offset) {
    return this._passDispatch.bindPresentVertexBuffer(this, slot, bufferId, buffer, offset);
  }

  _bindPresentBindGroup(groupIndex, bindGroupId, bindGroup, bgMeta) {
    return this._passDispatch.bindPresentBindGroup(this, groupIndex, bindGroupId, bindGroup, bgMeta);
  }

  _endPresentActivePass() {
    return this._passDispatch.endPresentActivePass(this);
  }

  _ensurePresentRenderPass(pipelineIdHint = null) {
    return this._passDispatch.ensurePresentRenderPass(this, pipelineIdHint);
  }

  _ensurePresentComputePass(pipelineIdHint = null) {
    return this._passDispatch.ensurePresentComputePass(this, pipelineIdHint);
  }

  _beginExtensionRenderPass(descriptor) {
    return this._passDispatch.beginExtensionRenderPass(this, descriptor);
  }

  _maybeSpecializeFallbackPipeline(pass, vertexCount, instanceCount) {
    return this._fallbackShaders.maybeSpecializeFallbackPipeline(
      this,
      pass,
      vertexCount,
      instanceCount
    );
  }

  _executePresentRenderDraw(drawOpName, cmd, isIndexed, indirectBuffer = null) {
    const dt = this._diagnosticsTracker;
    if (
      dt &&
      typeof dt.shouldSkipRenderDraw === 'function' &&
      dt.shouldSkipRenderDraw(this._presentState ? this._presentState.activePipelineId : null)
    ) {
      this._skippedDrawCount += 1;
      return;
    }
    const hasDrawRec = Boolean(dt && typeof dt.recordPassCmdDraw === 'function');
    const wantTime = hasDrawRec && (typeof dt.needsDrawTiming !== 'function' || dt.needsDrawTiming());
    const t0 = wantTime ? defaultNowMs() : 0;
    const pp = this._presentPolicy; // #2419 present_policy.js: note draws skipped in swapchain passes
    const skipsBefore = pp ? this._skippedDrawCount + this._pendingAsyncPipelineSkips : 0;
    const res = this._passDispatch.executePresentRenderDraw(this, drawOpName, cmd, isIndexed, indirectBuffer);
    if (pp && this._skippedDrawCount + this._pendingAsyncPipelineSkips !== skipsBefore) pp.noteSkippedDraw(this._presentState);
    if (hasDrawRec) dt.recordPassCmdDraw(wantTime ? defaultNowMs() - t0 : 0);
    return res;
  }

  _ensurePresentFrameDrawSummary() {
    return this._passDispatch.ensurePresentFrameDrawSummary(this);
  }

  _flushPresent(opts) {
    if (typeof flushPendingTextureClearsForProcessor === 'function') flushPendingTextureClearsForProcessor(this);
    this._hasPendingBatchedCopyOrClear = false;
    const dt = this._diagnosticsTracker;
    const t0 = dt && typeof dt.recordPresentFlush === 'function' ? defaultNowMs() : 0; // frame_breakdown clock: performance.now(), not the telemetry clock (#2419)
    const res = this._passDispatch.flushPresent(this, opts);
    if (dt && typeof dt.recordPresentFlush === 'function') {
      dt.recordPresentFlush(this, t0, defaultNowMs());
    }
    return res;
  }

  _dispatchSingleRingPacket(view, pktStart, opcode, payloadBytes) {
    return this._passDispatch.dispatchSingleRingPacket(this, view, pktStart, opcode, payloadBytes);
  }

  attachRing(ringOrSab, options = {}) {
    return this._passDispatch.attachRing(this, ringOrSab, options);
  }

  drainRing(options = null) {
    return this._passDispatch.drainRing(this, options);
  }

  _scanCommandViewPresents(view, startOffset, endOffset) {
    return this._passDispatch.scanCommandViewPresents(this, view, startOffset, endOffset);
  }

  _coalesceIntermediatePresent() {
    if (typeof flushPendingTextureClearsForProcessor === 'function') flushPendingTextureClearsForProcessor(this);
    this._hasPendingBatchedCopyOrClear = false;
    return this._passDispatch.coalesceIntermediatePresent(this);
  }

  _executeCommandView(
    view,
    startOffset,
    endOffset,
    coalescePresents = false,
    deferFinalPresent = false,
    preScannedPresents = null
  ) {
    return this._passDispatch.executeCommandView(
      this,
      view,
      startOffset,
      endOffset,
      coalescePresents,
      deferFinalPresent,
      preScannedPresents
    );
  }

  _resolveCommandInputSlice(input, byteLengthOpt) {
    return this._passDispatch.resolveCommandInputSlice(this, input, byteLengthOpt);
  }

  executeCommandBuffer(input, options = null) {
    const res = this._passDispatch.executeCommandBuffer(this, input, options);
    if (!this._destroyed && this._passCommands.length === 0) {
      if (this._textureClearTracker && this._textureClearTracker.pendingCount > 0 && typeof flushPendingTextureClearsForProcessor === 'function') {
        flushPendingTextureClearsForProcessor(this, undefined, undefined, true);
      } else if (this._pendingEncoder && this._hasPendingBatchedCopyOrClear) {
        this._flushPendingUploads(false);
      }
    }
    return res;
  }

  executeCommandBatches(batches, options = null) {
    return this._passDispatch.executeCommandBatches(this, batches, options);
  }

  _dispatchPacket(opcode, view, payloadOffset, payloadBytes) {
    const dt = this._diagnosticsTracker;
    if (
      dt &&
      typeof dt.beforePacket === 'function' &&
      dt.beforePacket(opcode, view, payloadOffset, payloadBytes)
    ) {
      return 0;
    }
    if (opcode === OPCODES.WRITE_TEXTURE && payloadBytes >= 48) {
      if (this._textureClearTracker && typeof noteTextureWritePacketForProcessor === 'function') noteTextureWritePacketForProcessor(this, view, payloadOffset);
      if (this._textureTwins) { if (typeof this._textureTwins.markTextureSubresourceWritten === 'function') this._textureTwins.markTextureSubresourceWritten(view.getUint32(payloadOffset, true), view.getUint32(payloadOffset + 4, true), view.getUint32(payloadOffset + 16, true), Math.max(1, view.getUint32(payloadOffset + 28, true))); else this._textureTwins.markTextureWritten(view.getUint32(payloadOffset, true)); }
    }
    const wantTime =
      dt && typeof dt.needsPacketTiming === 'function' && dt.needsPacketTiming(opcode);
    const t0 = wantTime ? defaultNowMs() : 0;
    const res = this._passDispatch.dispatchPacket(this, opcode, view, payloadOffset, payloadBytes);
    if (dt && typeof dt.afterPacket === 'function') {
      dt.afterPacket(opcode, wantTime ? defaultNowMs() - t0 : 0);
    }
    return res;
  }

  execute(input) {
    return this.executeCommandBuffer(input);
  }

  /**
   * W371 (#1077): Accurate live GPU buffer, texture, staging-pool, scratch, and
   * deferred-destroy byte accounting across the processor and wired subsystems.
   */
  getGpuMemoryStats(precomputed = null) {
    return this._resourceOps.getGpuMemoryStats(this, precomputed);
  }

  /**
   * Return aggregated processor and subsystem telemetry (packet counts, frame count,
   * staging pool, dynamic uniform ring, GPU pass timings, VRAM resource registry,
   * render-target pool hit rate, and reflection shader count).
   */
  getStats() {
    return collectProcessorStats(this);
  }

  destroy() {
    return destroyProcessorResources(this);
  }
}
if (wgpuRecoveryGenMod && typeof wgpuRecoveryGenMod.installDeviceRecoveryGenApi === 'function') wgpuRecoveryGenMod.installDeviceRecoveryGenApi(WgpuCommandProcessor.prototype);

const exportedApi = {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
  buildGpuTelemetrySnapshot,
  compactWgslForMetadata,
  DEFAULT_MAX_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_CONCURRENT_SHADER_COMPILES,
  DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS,
  DEFAULT_MAX_PENDING_RANGED_PIPELINES,
  buildMergedBinkPresenterOptions,
  configureCanvasContextWithCopySrc,
  SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS,
  SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD,
  SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS,
  SWAPCHAIN_PROBE_STRIPS,
  SWAPCHAIN_PROBE_BYTES_PER_ROW,
  SWAPCHAIN_PROBE_BUFFER_SIZE,
  selectSupportedAdapterFeatures,
  OPTIONAL_ADAPTER_FEATURES,
  SUBGROUPS_FEATURE_NAME,
  adapterSupportsSubgroups,
  extractSubgroupCapabilities,
  requestNegotiatedDevice,
  MAX_CACHED_VIEWS_PER_TEXTURE,
  MAX_CACHED_BIND_GROUPS,
  applyRtBvhPreludeIfNeeded,
  ensureRtBvhPreludeLoaded,
  INLINE_RT_BVH_PRELUDE_VERSION,
  selectSupportedAdapterLimits,
  OPTIONAL_ADAPTER_LIMIT_SPECS,
  extractSanitizedGpuAdapter,
  sanitizeGpuAdapterInfo,
  MAX_GPU_ADAPTER_FIELD_LENGTH,
  MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
  RECYCLE_CMD_BUFFER_MIN_BYTES,
  RECYCLE_CMD_BUFFER_MAX_BYTES,
  selectFallbackShaderProfile,
  sanitizeValidationErrorMessage,
  normalizeValidationErrorType,
  FALLBACK_PROFILE,
  DEFAULT_MAX_VALIDATION_ERROR_HISTORY,
  DEFAULT_MAX_VALIDATION_ERROR_POSTS,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  DEFAULT_TELEMETRY_INTERVAL_MS,
  DEFAULT_TELEMETRY_MISSING_LIMIT,
  DEFAULT_MISSING_SUMMARY_LIMIT,
  DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES,
  sanitizeMissingShaderSummary,
  DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
  DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
  REPLAY_SHADOW_BUFFER_MAX_BYTES,
  REPLAY_SHADOW_TOTAL_MAX_BYTES,
  REPLAY_LOG_MAX_ENTRIES,
  REPLAY_LOG_MAX_BYTES,
  REPLAY_LOG_MAX_BIND_GROUPS,
  LOW_RAM_REPLAY_LOG_MAX_ENTRIES,
  LOW_RAM_REPLAY_LOG_MAX_BYTES,
  LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
  resolveReplayLogLimitsForProfile,
  SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS,
  DEFAULT_GPU_STALL_WARN_MS,
  resolveShaderPackStreamThresholdBytes,
  InlineWgslPackCache,
  parseHashOnlyShaderPayload,
  resolveGpuRingBuffer,
  resolveGpuDetilerApi,
  resolveMemoryPressureApi,
  resolveReplayShadowsApi,
  resolveWgpuStagingPoolApi,
  resolveWgpuPresentSurfaceApi,
  resolveWgpuFallbackShadersApi,
  resolveWgpuDeviceRecoveryApi,
  resolveWgpuResourceOpsApi,
  resolveWgpuPassDispatchApi,
  WgpuStagingPool,
  WgpuPresentSurface,
  WgpuFallbackShaders,
  WgpuDeviceRecovery,
  WgpuResourceOps,
  WgpuPassDispatch,
  WgpuBindGroupBudget,
  TextureClearTracker,
  TextureTwinManager,
  resolveLiveBindGroupBudget,
  resolveReplayLogLimitsForProfile,
  estimateTextureBytes,
  planClearTextureCopies,
  decodeReadbackPayload,
  readbackStagingLayout,
  readbackPieces,
  deliverReadback,
  fnv1a64Hex,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  COPY_TEXTURE_PAYLOAD_BYTES,
  COPY_TEXTURE_FLAG_TRANSCODE:
    wgpuResourceOpsMod.COPY_TEXTURE_FLAG_TRANSCODE !== undefined
      ? wgpuResourceOpsMod.COPY_TEXTURE_FLAG_TRANSCODE
      : 1,
  TextureCopyTranscodeScratchPool:
    textureCopyTranscodeMod ? textureCopyTranscodeMod.TextureCopyTranscodeScratchPool : undefined,
  planTextureCopyTranscode:
    textureCopyTranscodeMod ? textureCopyTranscodeMod.planTextureCopyTranscode : undefined,
  OPCODE_CLEAR_TEXTURE,
  CLEAR_TEXTURE_PAYLOAD_BYTES,
  SHADER_STAGE,
  PRIMITIVE_TOPOLOGY,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_DIMENSION,
  ADDRESS_MODE,
  FILTER_MODE,
  BIND_RESOURCE_TYPE,
  INDEX_FORMAT,
};

if (typeof globalThis !== 'undefined') {
  globalThis.PlayGta6Wgpu = exportedApi;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = exportedApi;
}

// Auto-wire only inside a dedicated Web Worker scope (never on the main browser window,
// where `window.postMessage` exists and importing wgpu_worker.js for Smoke Demo would
// otherwise overwrite `window.onmessage` and trigger worker-only startup hooks).
if (
  typeof self !== 'undefined' &&
  typeof self.postMessage === 'function' &&
  typeof window === 'undefined'
) {
  if (typeof ensureRtBvhPreludeLoaded === 'function') {
    ensureRtBvhPreludeLoaded();
  }
  const workerHandler = createWgpuWorkerHandler({
    postMessage: (data, transfer) =>
      transfer && transfer.length > 0
        ? self.postMessage(data, transfer)
        : self.postMessage(data),
  });
  self.onmessage = (ev) => workerHandler.handleMessage(ev ? ev.data : null);
}
