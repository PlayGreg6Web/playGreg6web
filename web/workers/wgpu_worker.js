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

const wgpuStagingPoolMod =
  resolveWgpuSiblingModule('PlayGta6WgpuStagingPool', './wgpu_staging_pool.js') || {};
const wgpuPresentSurfaceMod =
  resolveWgpuSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
const wgpuFallbackShadersMod =
  resolveWgpuSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
const wgpuDeviceRecoveryMod =
  resolveWgpuSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
const wgpuResourceOpsMod =
  resolveWgpuSiblingModule('PlayGta6WgpuResourceOps', './wgpu_resource_ops.js') || {};
const textureCopyTranscodeMod =
  resolveWgpuSiblingModule('PlayGta6TextureCopyTranscode', './texture_copy_transcode.js') || null;
const wgpuTextureTwinsMod =
  resolveWgpuSiblingModule('PlayGta6WgpuTextureTwins', './wgpu_texture_twins.js') || {};
const wgpuPassAliasResolverMod = resolveWgpuSiblingModule('PlayGta6WgpuPassAliasResolver', './wgpu_pass_alias_resolver.js') || {};
const wgpuPassDispatchMod =
  resolveWgpuSiblingModule('PlayGta6WgpuPassDispatch', './wgpu_pass_dispatch.js') || {};
const pipelineWarmListMod =
  resolveWgpuSiblingModule('PlayGta6PipelineWarmList', './pipeline_warm_list.js') || null;
resolveWgpuSiblingModule('PlayGta6WgpuFrameBreakdown', './wgpu_frame_breakdown.js');
const wgpuDiagnosticsSummaryMod =
  resolveWgpuSiblingModule('PlayGta6WgpuDiagnosticsSummary', './wgpu_diagnostics_summary.js') || {};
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


function isPlainArrayBuffer(value) {
  if (!value || typeof value !== 'object') {
    return false;
  }
  if (
    typeof SharedArrayBuffer !== 'undefined' &&
    (value instanceof SharedArrayBuffer ||
      Object.prototype.toString.call(value) === '[object SharedArrayBuffer]')
  ) {
    return false;
  }
  return (
    value instanceof ArrayBuffer ||
    Object.prototype.toString.call(value) === '[object ArrayBuffer]'
  );
}

const RECYCLE_CMD_BUFFER_MIN_BYTES = 256 * 1024;
const RECYCLE_CMD_BUFFER_MAX_BYTES = 32 * 1024 * 1024;

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function resolveSubsystemCtor(injectedCtor, globalNamespace, exportName, scriptRelPath) {
  if (typeof injectedCtor === 'function') {
    return injectedCtor;
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis[globalNamespace] &&
    typeof globalThis[globalNamespace][exportName] === 'function'
  ) {
    return globalThis[globalNamespace][exportName];
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts(scriptRelPath);
      if (
        typeof globalThis !== 'undefined' &&
        globalThis[globalNamespace] &&
        typeof globalThis[globalNamespace][exportName] === 'function'
      ) {
        return globalThis[globalNamespace][exportName];
      }
    } catch (_) {
      // Optional helper script unavailable in this worker environment.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require(scriptRelPath);
      if (mod && typeof mod[exportName] === 'function') {
        return mod[exportName];
      }
    } catch (_) {
      // Optional helper module unavailable.
    }
  }
  return null;
}

function resolvePrewarmBridgeApi(injectedApi) {
  if (injectedApi && typeof injectedApi === 'object' && typeof injectedApi.attachPrewarmBridge === 'function') {
    return injectedApi;
  }
  if (typeof injectedApi === 'function') {
    return {
      attachPrewarmBridge: injectedApi,
      PREWARM_MSG_REQUEST: 'prewarm-task',
      PREWARM_MSG_RESULT: 'prewarm-task-result',
    };
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6PrewarmBridge &&
    typeof globalThis.PlayGta6PrewarmBridge.attachPrewarmBridge === 'function'
  ) {
    return globalThis.PlayGta6PrewarmBridge;
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts('./prewarm_bridge.js');
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6PrewarmBridge &&
        typeof globalThis.PlayGta6PrewarmBridge.attachPrewarmBridge === 'function'
      ) {
        return globalThis.PlayGta6PrewarmBridge;
      }
    } catch (_) {
      // Optional prewarm_bridge.js unavailable in this worker environment.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require('./prewarm_bridge.js');
      if (mod && typeof mod.attachPrewarmBridge === 'function') {
        return mod;
      }
    } catch (_) {
      // Optional prewarm_bridge.js unavailable.
    }
  }
  return null;
}

function resolvePerfProfileApi(injectedApi) {
  if (injectedApi && typeof injectedApi === 'object' && typeof injectedApi.coercePerfProfile === 'function') {
    return injectedApi;
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6PerfProfile &&
    typeof globalThis.PlayGta6PerfProfile.coercePerfProfile === 'function'
  ) {
    return globalThis.PlayGta6PerfProfile;
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts('./perf_profile.js');
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6PerfProfile &&
        typeof globalThis.PlayGta6PerfProfile.coercePerfProfile === 'function'
      ) {
        return globalThis.PlayGta6PerfProfile;
      }
    } catch (_) {
      // Optional perf_profile.js unavailable in this worker environment.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require('./perf_profile.js');
      if (mod && typeof mod.coercePerfProfile === 'function') {
        return mod;
      }
    } catch (_) {
      // Optional perf_profile.js unavailable.
    }
  }
  return null;
}

function resolveGpuDetilerApi(injectedApi) {
  if (
    injectedApi &&
    typeof injectedApi === 'object' &&
    (typeof injectedApi.GpuTextureDetiler === 'function' ||
      typeof injectedApi.detile2DReference === 'function')
  ) {
    return injectedApi;
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6GpuDetiler &&
    (typeof globalThis.PlayGta6GpuDetiler.GpuTextureDetiler === 'function' ||
      typeof globalThis.PlayGta6GpuDetiler.detile2DReference === 'function')
  ) {
    return globalThis.PlayGta6GpuDetiler;
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts('./gpu_detiler.js');
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6GpuDetiler &&
        (typeof globalThis.PlayGta6GpuDetiler.GpuTextureDetiler === 'function' ||
          typeof globalThis.PlayGta6GpuDetiler.detile2DReference === 'function')
      ) {
        return globalThis.PlayGta6GpuDetiler;
      }
    } catch (_) {
      // Optional gpu_detiler.js unavailable in this worker environment.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require('./gpu_detiler.js');
      if (
        mod &&
        typeof mod === 'object' &&
        (typeof mod.GpuTextureDetiler === 'function' ||
          typeof mod.detile2DReference === 'function')
      ) {
        return mod;
      }
    } catch (_) {
      // Optional gpu_detiler.js unavailable.
    }
  }
  return null;
}

function resolveWorkerModuleApi(injectedApi, globalNamespace, primaryExport, factoryExport, scriptRelPath) {
  if (typeof injectedApi === 'function') {
    return { [primaryExport]: injectedApi };
  }
  const hasApi = (obj) =>
    Boolean(
      obj &&
        typeof obj === 'object' &&
        (typeof obj[primaryExport] === 'function' || typeof obj[factoryExport] === 'function')
    );
  if (hasApi(injectedApi)) {
    return injectedApi;
  }
  if (typeof globalThis !== 'undefined' && hasApi(globalThis[globalNamespace])) {
    return globalThis[globalNamespace];
  }
  if (typeof importScripts === 'function') {
    try {
      importScripts(scriptRelPath);
      if (typeof globalThis !== 'undefined' && hasApi(globalThis[globalNamespace])) {
        return globalThis[globalNamespace];
      }
    } catch (_) {
      // Optional helper unavailable in this worker environment.
    }
  }
  if (typeof require === 'function') {
    try {
      const mod = require(scriptRelPath);
      if (hasApi(mod)) {
        return mod;
      }
    } catch (_) {
      // Optional helper unavailable.
    }
  }
  return null;
}

function resolveMemoryPressureApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6MemoryPressure',
    'MemoryPressureController',
    'createMemoryPressureController',
    './memory_pressure.js'
  );
}

function resolveReplayShadowsApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuReplayShadows',
    'WgpuReplayShadows',
    'createWgpuReplayShadows',
    './wgpu_replay_shadows.js'
  );
}

function resolveWgpuStagingPoolApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuStagingPool',
    'WgpuStagingPool',
    'createWgpuStagingPool',
    './wgpu_staging_pool.js'
  );
}

function resolveWgpuPresentSurfaceApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuPresentSurface',
    'WgpuPresentSurface',
    'createWgpuPresentSurface',
    './wgpu_present_surface.js'
  );
}

function resolveWgpuFallbackShadersApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuFallbackShaders',
    'WgpuFallbackShaders',
    'createWgpuFallbackShaders',
    './wgpu_fallback_shaders.js'
  );
}

function resolveWgpuDeviceRecoveryApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuDeviceRecovery',
    'WgpuDeviceRecovery',
    'createWgpuDeviceRecovery',
    './wgpu_device_recovery.js'
  );
}

function resolveWgpuResourceOpsApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuResourceOps',
    'WgpuResourceOps',
    'createWgpuResourceOps',
    './wgpu_resource_ops.js'
  );
}

function resolveWgpuPassDispatchApi(injectedApi) {
  return resolveWorkerModuleApi(
    injectedApi,
    'PlayGta6WgpuPassDispatch',
    'WgpuPassDispatch',
    'createWgpuPassDispatch',
    './wgpu_pass_dispatch.js'
  );
}

function coerceWgpuPerfProfile(profileOrName, injectedApi) {
  const api = resolvePerfProfileApi(injectedApi);
  if (api && typeof api.coercePerfProfile === 'function') {
    return api.coercePerfProfile(profileOrName);
  }
  if (profileOrName && typeof profileOrName === 'object') {
    return Object.freeze({ ...profileOrName });
  }
  throw new TypeError(
    'perfProfile must be a preset name ("low" | "balanced" | "high" | "auto") or profile object'
  );
}

function resolvePipelineCacheHelper(exportName) {
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6PipelineCache &&
    typeof globalThis.PlayGta6PipelineCache[exportName] === 'function'
  ) {
    return globalThis.PlayGta6PipelineCache[exportName];
  }
  if (typeof require === 'function') {
    try {
      const mod = require('./pipeline_cache.js');
      if (mod && typeof mod[exportName] === 'function') {
        return mod[exportName];
      }
    } catch (_) {
      // Optional pipeline_cache.js unavailable.
    }
  }
  return null;
}

const WGPK_MAGIC_BYTES = Object.freeze([0x57, 0x47, 0x50, 0x4b]);
const WGPK_VERSION = 1;
const WGPK_HEADER_BYTES = 16;
const WGPK_ENTRY_BYTES = 20;
const WGPK_STAGE_NAMES = Object.freeze({ 1: 'vertex', 2: 'fragment', 3: 'compute' });

function normalizeShaderHashBigInt(hash) {
  if (typeof hash === 'bigint') {
    return hash >= 0n && hash <= U64_MASK ? hash : null;
  }
  if (typeof hash === 'number') {
    return Number.isInteger(hash) && Number.isSafeInteger(hash) && hash >= 0 ? BigInt(hash) : null;
  }
  if (typeof hash === 'string') {
    const trimmed = hash.trim();
    const rawHex =
      trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
    if (/^[0-9a-fA-F]{1,16}$/.test(rawHex)) {
      return BigInt(`0x${rawHex}`);
    }
  }
  return null;
}

function formatShaderHashHex(hashBigInt) {
  return `0x${hashBigInt.toString(16).padStart(16, '0')}`;
}

function parseHashOnlyShaderPayload(trimmed) {
  if (typeof trimmed !== 'string' || trimmed.length === 0) {
    return null;
  }
  const prefixed = /^(?:hash|wgpk)\s*:\s*(?:0[xX])?([0-9a-fA-F]{1,16})$/i.exec(trimmed);
  if (prefixed) {
    return formatShaderHashHex(BigInt(`0x${prefixed[1]}`));
  }
  const hex0x = /^0[xX]([0-9a-fA-F]{1,16})$/.exec(trimmed);
  if (hex0x) {
    return formatShaderHashHex(BigInt(`0x${hex0x[1]}`));
  }
  const bare64 = /^([0-9a-fA-F]{16})$/.exec(trimmed);
  if (bare64) {
    return formatShaderHashHex(BigInt(`0x${bare64[1]}`));
  }
  return null;
}

function unwrapPackLookupResult(raw) {
  if (raw === undefined || raw === null) {
    return null;
  }
  if (typeof raw === 'string') {
    return { wgsl: raw, entryPoint: null };
  }
  if (typeof raw === 'object') {
    if (typeof raw.wgsl === 'string') {
      return {
        wgsl: raw.wgsl,
        entryPoint:
          typeof raw.entryPoint === 'string'
            ? raw.entryPoint
            : typeof raw.entry_point === 'string'
              ? raw.entry_point
              : null,
      };
    }
    if (typeof raw.source === 'string') {
      return { wgsl: raw.source, entryPoint: null };
    }
    if (typeof raw.code === 'string') {
      return { wgsl: raw.code, entryPoint: null };
    }
  }
  return null;
}

function lookupFromPackCache(packCache, hash) {
  if (!packCache) {
    return null;
  }
  const big = normalizeShaderHashBigInt(hash);
  if (big === null) {
    return null;
  }
  const hex = formatShaderHashHex(big);
  const keys = [big, hex];
  const tryCall = (fn, key) => {
    if (typeof fn !== 'function') {
      return null;
    }
    try {
      return unwrapPackLookupResult(fn.call(packCache, key));
    } catch (_) {
      return null;
    }
  };
  for (let i = 0; i < keys.length; i += 1) {
    const key = keys[i];
    const hit =
      tryCall(packCache.getWgsl, key) ||
      tryCall(packCache.getSource, key) ||
      tryCall(packCache.getShaderSource, key) ||
      tryCall(packCache.lookup, key) ||
      tryCall(packCache.get, key);
    if (hit) {
      return hit;
    }
  }
  return null;
}

function resolvePackCacheHasKey(packCache, hash) {
  if (!packCache || typeof packCache !== 'object') {
    return { matched: false, key: null };
  }
  const hasFn =
    typeof packCache.has === 'function'
      ? packCache.has
      : typeof packCache.hasShader === 'function'
        ? packCache.hasShader
        : null;
  if (!hasFn) {
    return { matched: false, key: null };
  }
  const big = normalizeShaderHashBigInt(hash);
  if (big === null) {
    return { matched: false, key: null };
  }
  const hex = formatShaderHashHex(big);
  try {
    if (hasFn.call(packCache, hex)) {
      return { matched: true, key: hex };
    }
  } catch (_) {
    // Fall through to BigInt lookup for caches that only accept BigInt keys.
  }
  try {
    if (hasFn.call(packCache, big)) {
      return { matched: true, key: big };
    }
  } catch (_) {
    // Ignore lookup errors on custom pack caches.
  }
  return { matched: false, key: null };
}

const DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES = 64 * 1024 * 1024;
const DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES = DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES;

function readFetchResponseHeader(response, headerName) {
  if (!response || !response.headers) {
    return null;
  }
  const headers = response.headers;
  if (typeof headers.get === 'function') {
    const val = headers.get(headerName);
    return val === undefined ? null : val;
  }
  const target = headerName.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === target) {
      return v === undefined || v === null ? null : String(v);
    }
  }
  return null;
}

function parseNonNegativeHeaderInt(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  const trimmed = String(raw).trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const val = Number(trimmed);
  return Number.isSafeInteger(val) && val >= 0 ? val : null;
}

function buildHeadFetchInit(baseInit) {
  return baseInit && typeof baseInit === 'object'
    ? { ...baseInit, method: 'HEAD' }
    : { method: 'HEAD' };
}

function resolveStreamThresholdOption(src) {
  if (!src || typeof src !== 'object') {
    return undefined;
  }
  if (
    typeof src.streamThresholdBytes === 'number' &&
    Number.isInteger(src.streamThresholdBytes) &&
    src.streamThresholdBytes >= 0
  ) {
    return src.streamThresholdBytes;
  }
  return undefined;
}

function resolveShaderPackStreamThresholdBytes(primary, fallback, tertiary) {
  const fromPrimary = resolveStreamThresholdOption(primary);
  if (fromPrimary !== undefined) {
    return fromPrimary;
  }
  const fromFallback = resolveStreamThresholdOption(fallback);
  if (fromFallback !== undefined) {
    return fromFallback;
  }
  const fromTertiary = resolveStreamThresholdOption(tertiary);
  if (fromTertiary !== undefined) {
    return fromTertiary;
  }
  return DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES;
}

function loadWgslPackIntoCache(packCache, buffer, packName) {
  if (!packCache) {
    return null;
  }
  if (typeof packCache.loadFromBuffer === 'function') {
    return packCache.loadFromBuffer(buffer, packName);
  }
  if (typeof packCache.loadPackBuffer === 'function') {
    return packCache.loadPackBuffer(buffer, packName);
  }
  if (typeof packCache.parse === 'function') {
    return packCache.parse(buffer, packName);
  }
  return null;
}

/**
 * Classic-worker-compatible WGPK v1 (.wgsl.pack) parser & in-memory cache.
 * Binary layout matches shaders/src/pack.rs and web/workers/wgsl_pack_loader.js byte-for-byte.
 */
const INLINE_WGSL_PACK_MAX_DECODED_BYTES = 16 * 1024 * 1024;

class InlineWgslPackCache {
  constructor() {
    this._packs = new Map();
    this._entries = new Map();
    this._decodedCache = new Map();
    this._decodedBytes = 0;
    this._maxDecodedBytes = INLINE_WGSL_PACK_MAX_DECODED_BYTES;
    this._nextPackId = 0;
    this._strictDecoder = new TextDecoder('utf-8', { fatal: true });
  }

  _toBytes(buffer) {
    if (buffer instanceof Uint8Array) {
      return buffer;
    }
    if (ArrayBuffer.isView(buffer)) {
      return new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    }
    if (
      buffer instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer)
    ) {
      return new Uint8Array(buffer);
    }
    throw new TypeError('WGPK buffer must be an ArrayBuffer, SharedArrayBuffer, or ArrayBufferView');
  }

  _decodeEntryWgsl(hash, packBytes, offset, length) {
    const cached = this._decodedCache.get(hash);
    if (cached !== undefined) {
      this._decodedCache.delete(hash);
      this._decodedCache.set(hash, cached);
      return cached;
    }
    const slice = packBytes.subarray(offset, offset + length);
    const isShared =
      typeof SharedArrayBuffer !== 'undefined' && packBytes.buffer instanceof SharedArrayBuffer;
    const wgsl = this._strictDecoder.decode(isShared ? slice.slice() : slice);
    const bytes = wgsl.length * 2;
    if (bytes > 0 && bytes <= this._maxDecodedBytes) {
      while (this._decodedBytes + bytes > this._maxDecodedBytes && this._decodedCache.size > 0) {
        const oldestKey = this._decodedCache.keys().next().value;
        const oldestVal = this._decodedCache.get(oldestKey);
        this._decodedCache.delete(oldestKey);
        if (typeof oldestVal === 'string') {
          this._decodedBytes = Math.max(0, this._decodedBytes - oldestVal.length * 2);
        }
      }
      this._decodedCache.set(hash, wgsl);
      this._decodedBytes += bytes;
    }
    return wgsl;
  }

  loadPackBuffer(buffer, packName) {
    const bytes = this._toBytes(buffer);
    if (bytes.byteLength < WGPK_HEADER_BYTES) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (minimum header: ${WGPK_HEADER_BYTES})`
      );
    }
    if (
      bytes[0] !== WGPK_MAGIC_BYTES[0] ||
      bytes[1] !== WGPK_MAGIC_BYTES[1] ||
      bytes[2] !== WGPK_MAGIC_BYTES[2] ||
      bytes[3] !== WGPK_MAGIC_BYTES[3]
    ) {
      throw new Error('Invalid WGPK pack magic (expected "WGPK")');
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = view.getUint32(4, true);
    if (version !== WGPK_VERSION) {
      throw new Error(`Unsupported WGPK pack version ${version} (expected ${WGPK_VERSION})`);
    }
    const entryCount = view.getUint32(8, true);
    const flags = view.getUint32(12, true);
    const dataStart = WGPK_HEADER_BYTES + entryCount * WGPK_ENTRY_BYTES;
    if (bytes.byteLength < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (entry table requires ${dataStart})`
      );
    }

    const parsedEntries = new Array(entryCount);
    const ranges = [];
    const isShared =
      typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer;
    const selfCache = this;

    for (let idx = 0; idx < entryCount; idx += 1) {
      const base = WGPK_HEADER_BYTES + idx * WGPK_ENTRY_BYTES;
      const hash = view.getBigUint64(base, true);
      const stageCode = bytes[base + 8];
      const stage = WGPK_STAGE_NAMES[stageCode];
      if (!stage) {
        throw new Error(`Invalid WGPK shader stage value ${stageCode} at entry ${idx}`);
      }
      if (bytes[base + 9] || bytes[base + 10] || bytes[base + 11]) {
        throw new Error(`Non-zero WGPK reserved bytes at entry ${idx}`);
      }
      const offset = view.getUint32(base + 12, true);
      const length = view.getUint32(base + 16, true);
      const end = offset + length;
      if (offset < dataStart || end > bytes.byteLength) {
        throw new Error(`WGPK entry ${idx} payload [${offset}..+${length}] is out of bounds`);
      }
      if (length > 0) {
        ranges.push({ start: offset, end, index: idx });
      }
      const slice = bytes.subarray(offset, end);
      // Validate strict UTF-8 eagerly without pinning decoded UTF-16 strings for every shader (#1077).
      this._strictDecoder.decode(isShared ? slice.slice() : slice);
      const entryObj = {
        hash,
        hashHex: formatShaderHashHex(hash),
        stage,
        stageCode,
        offset,
        length,
      };
      Object.defineProperty(entryObj, 'wgsl', {
        enumerable: true,
        configurable: true,
        get() {
          return selfCache._decodeEntryWgsl(hash, bytes, offset, length);
        },
      });
      parsedEntries[idx] = entryObj;
    }

    if (ranges.length > 1) {
      ranges.sort((a, b) => a.start - b.start || a.end - b.end);
      for (let i = 1; i < ranges.length; i += 1) {
        if (ranges[i].start < ranges[i - 1].end) {
          throw new Error('WGPK overlapping payload ranges detected');
        }
      }
    }

    const name =
      typeof packName === 'string' && packName.length > 0
        ? packName
        : `pack-${this._nextPackId++}`;

    if (this._packs.has(name)) {
      for (const [key, rec] of this._entries.entries()) {
        if (rec.packName === name) {
          this._entries.delete(key);
          const prevDecoded = this._decodedCache.get(key);
          if (prevDecoded !== undefined) {
            this._decodedCache.delete(key);
            this._decodedBytes = Math.max(0, this._decodedBytes - prevDecoded.length * 2);
          }
        }
      }
    }

    const packInfo = {
      name,
      version,
      flags,
      entryCount,
      byteLength: bytes.byteLength,
      entries: parsedEntries,
    };
    this._packs.set(name, packInfo);
    for (let i = 0; i < parsedEntries.length; i += 1) {
      const entry = parsedEntries[i];
      this._entries.set(entry.hash, { entry, packName: name, packBytes: bytes });
    }
    return packInfo;
  }

  loadFromBuffer(buffer, packName) {
    return this.loadPackBuffer(buffer, packName);
  }

  parse(buffer, packName) {
    return this.loadPackBuffer(buffer, packName);
  }

  hasShader(hash) {
    const key = normalizeShaderHashBigInt(hash);
    return key !== null && this._entries.has(key);
  }

  has(hash) {
    return this.hasShader(hash);
  }

  getByHash(hash) {
    const key = normalizeShaderHashBigInt(hash);
    if (key === null) return undefined;
    const rec = this._entries.get(key);
    return rec ? rec.entry : undefined;
  }

  getShaderSource(hash) {
    const key = normalizeShaderHashBigInt(hash);
    if (key === null) return undefined;
    const rec = this._entries.get(key);
    if (!rec) return undefined;
    return this._decodeEntryWgsl(rec.entry.hash, rec.packBytes, rec.entry.offset, rec.entry.length);
  }

  getSource(hash) {
    return this.getShaderSource(hash);
  }

  getWgsl(hash) {
    return this.getShaderSource(hash);
  }

  get(hash) {
    return this.getShaderSource(hash);
  }

  clear() {
    this._packs.clear();
    this._entries.clear();
    this._decodedCache.clear();
    this._decodedBytes = 0;
  }

  getStats() {
    let totalPackBytes = 0;
    for (const pack of this._packs.values()) {
      totalPackBytes += pack.byteLength;
    }
    return {
      packCount: this._packs.size,
      shaderCount: this._entries.size,
      totalPackBytes,
    };
  }
}

// W103 / Wave-5: concurrent create{Render,Compute}PipelineAsync compiles allowed in flight (async_pipeline_cache.js).
const DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES = 2;

function resolveGpuRingBuffer(injectedCtor) {
  if (typeof injectedCtor === 'function') {
    return injectedCtor;
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6GpuRing &&
    typeof globalThis.PlayGta6GpuRing.GpuRingBuffer === 'function'
  ) {
    return globalThis.PlayGta6GpuRing.GpuRingBuffer;
  }
  if (typeof importScripts === 'function') {
    importScripts('./gpu_ring.js');
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6GpuRing &&
      typeof globalThis.PlayGta6GpuRing.GpuRingBuffer === 'function'
    ) {
      return globalThis.PlayGta6GpuRing.GpuRingBuffer;
    }
  }
  if (typeof require === 'function') {
    const mod = require('./gpu_ring.js');
    if (mod && typeof mod.GpuRingBuffer === 'function') {
      return mod.GpuRingBuffer;
    }
  }
  throw new Error('GpuRingBuffer unavailable; load ./gpu_ring.js or inject GpuRingBuffer');
}

function resolveMaxConcurrentCompilesOption(options) {
  if (compileConcurrencyGateMod && typeof compileConcurrencyGateMod.resolveWorkerCompileCap === 'function') {
    return compileConcurrencyGateMod.resolveWorkerCompileCap(options, DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES);
  }
  if (options && typeof options === 'object') {
    const raw = options.maxConcurrentCompiles !== undefined ? options.maxConcurrentCompiles : options.maxConcurrentPipelineCompiles;
    if (raw === 0 || (Number.isInteger(raw) && raw >= 1)) return raw;
  }
  return DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES;
}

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
    this._zeroAllocDrainOpts = { reuseResult: true, directView: true };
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
            skipShaders: options.skipShaders,
            safeSkips: options.safeSkips === true,
            processor: this,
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
      const PassTimerCtor = resolveSubsystemCtor(
        options.GpuPassTimer,
        'PlayGta6GpuTimer',
        'GpuPassTimer',
        './gpu_timer.js'
      );
      if (PassTimerCtor) {
        this._ownedSubsystemFactories.passTimer = (dev) =>
          new PassTimerCtor({ ...(passTimerOpts || {}), device: dev });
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
    const profile = coerceWgpuPerfProfile(profileOrName, this._perfProfileApi);
    this._perfProfile = profile;
    this._perfProfileName = typeof profile.name === 'string' ? profile.name : null;

    const applied = {
      rtPool: false,
      resourceRegistry: false,
      prewarmBridge: false,
      swapchain: false,
    };

    if (
      this.rtPool &&
      !this.rtPool._destroyed &&
      typeof this.rtPool.applyPerfProfile === 'function'
    ) {
      try {
        this.rtPool.applyPerfProfile(profile);
        applied.rtPool = true;
      } catch (_) {
        // Non-fatal: isolate custom mock rtPool errors.
      }
    }

    if (
      this.resourceRegistry &&
      !this.resourceRegistry._destroyed &&
      typeof this.resourceRegistry.applyPerfProfile === 'function'
    ) {
      try {
        this.resourceRegistry.applyPerfProfile(profile);
        applied.resourceRegistry = true;
      } catch (_) {
        // Non-fatal: isolate custom mock resourceRegistry errors.
      }
    }

    if (this.prewarmBridge && typeof this.prewarmBridge === 'object') {
      try {
        if (typeof this.prewarmBridge.applyPerfProfile === 'function') {
          this.prewarmBridge.applyPerfProfile(profile);
          applied.prewarmBridge = true;
        } else if (
          typeof this.prewarmBridge.setMaxInFlight === 'function' &&
          Number.isInteger(profile.prewarmMaxInFlight) &&
          profile.prewarmMaxInFlight >= 1
        ) {
          this.prewarmBridge.setMaxInFlight(profile.prewarmMaxInFlight);
          applied.prewarmBridge = true;
        }
      } catch (_) {
        // Non-fatal: isolate custom prewarmBridge errors.
      }
    }

    if (
      !this._hasExplicitMaxConcurrentShaderCompiles &&
      Number.isInteger(profile.shaderCompileConcurrency) &&
      profile.shaderCompileConcurrency >= 1
    ) {
      this._maxConcurrentShaderCompiles = profile.shaderCompileConcurrency;
    }

    this._deviceRecovery.applyReplayLogPerfProfile(this);
    if (typeof applyPerfProfileBindGroupBudget === 'function') applyPerfProfileBindGroupBudget(this);

    if (
      this._displayBounds === null &&
      profile.displayNativeBounds &&
      typeof profile.displayNativeBounds === 'object'
    ) {
      try {
        this.setDisplayBounds(profile.displayNativeBounds);
        applied.swapchain = Boolean(this._swapchain);
      } catch (_) {
        // Ignore invalid optional displayNativeBounds on custom profile objects.
      }
    }

    return {
      profile: this._perfProfileName,
      perfProfile: this._perfProfile,
      applied,
    };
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
    if (!entry || !entry.module) {
      return;
    }
    const mod = entry.module;
    const stageName = stageCodeToName(entry.stage);
    const refl = this._resolveShaderReflection(id, entry, stageName);
    const explicitKey = this._shaderReflectionKeys.get(id);
    const hashOrId =
      (typeof explicitKey === 'string' && explicitKey.length > 0 ? explicitKey : null) ||
      (typeof explicitKey === 'bigint' ? formatShaderHashHex(explicitKey) : null) ||
      (typeof entry.resolvedHash === 'string' && entry.resolvedHash.length > 0
        ? entry.resolvedHash
        : null) ||
      (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0
        ? entry.requestedHash
        : null) ||
      (typeof entry.hashHex === 'string' && entry.hashHex.length > 0 ? entry.hashHex : null) ||
      `shader:${id}`;
    const sourceCode =
      typeof wgslCode === 'string' && wgslCode.length > 0
        ? wgslCode
        : null;

    let handledReflViaCache = false;
    if (this.pipelineCache && typeof this.pipelineCache === 'object') {
      if (typeof this.pipelineCache.registerShaderModule === 'function') {
        try {
          this.pipelineCache.registerShaderModule(
            mod,
            hashOrId,
            sourceCode || undefined,
            refl || undefined
          );
          handledReflViaCache = Boolean(refl);
        } catch (_) {
          // Non-fatal: ignore custom mock registration errors.
        }
      } else {
        if (sourceCode && typeof this.pipelineCache.registerShaderModuleSource === 'function') {
          try {
            this.pipelineCache.registerShaderModuleSource(mod, sourceCode);
          } catch (_) {
            // Non-fatal: ignore custom mock errors.
          }
        }
        if (refl && typeof this.pipelineCache.registerShaderModuleReflection === 'function') {
          try {
            this.pipelineCache.registerShaderModuleReflection(mod, refl);
            handledReflViaCache = true;
          } catch (_) {
            // Non-fatal: ignore custom mock errors.
          }
        }
      }
    }

    if (refl && !handledReflViaCache) {
      const registerReflFn = resolvePipelineCacheHelper('registerShaderModuleReflection');
      if (typeof registerReflFn === 'function') {
        try {
          registerReflFn(mod, refl);
        } catch (_) {
          // Non-fatal: ignore helper registration errors.
        }
      }
    }
  }

  /**
   * #1613 / #2054 / #2116: Return true when the processor has no live frame uploads, pass
   * commands, or active shader/pipeline compiles so background prewarm work may proceed.
   */
  isPrewarmIdle() {
    if (this._destroyed || this._deviceLost || this._deviceRecovering) {
      return false;
    }
    if (this._hasPendingUploadCommands) {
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

  _handleReadback(opcode, view, payloadOffset, payloadBytes) {
    const req = decodeReadbackPayload(opcode, view, payloadOffset, payloadBytes);
    if (!req) {
      this._recordOpValidationError(
        opcode === OPCODES.READBACK_BUFFER ? 'ReadbackBuffer' : 'ReadbackTexture',
        `truncated payload (${payloadBytes}B)`
      );
      return;
    }
    this.readbackStats.requested += 1;
    this._readbackFlushWanted = true;
    // Runs in stream order with the frame's passes: after the work recorded before it.
    this._passCommands.push({
      type: 'readback',
      run: (pc) => this._recordReadbackCopy(pc, req),
    });
  }

  /**
   * G66: the title may block on a fence guarding a read-back, and in the browser a read-back only
   * completes once its copy is submitted and mapped. Submit everything recorded up to the last
   * read-back now (no present) so the maps start without waiting for a Present packet. The
   * remaining commands stay queued for the frame.
   * @returns {boolean} True when a flush ran.
   */
  _flushReadbacksNow() {
    this._readbackFlushWanted = false;
    if (this._destroyed || !this.device || !this.ctx || this._deviceRecovering) return false;
    const cmds = this._passCommands;
    let last = -1;
    for (let i = cmds.length - 1; i >= 0; i -= 1) {
      if (cmds[i].type === 'readback') {
        last = i;
        break;
      }
    }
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
  _noteTextureWrite(textureId, mipLevel, originX, originY, originZ, width, height, depthOrArrayLayers) { if (typeof noteTextureWriteForProcessor === 'function') noteTextureWriteForProcessor(this, textureId, mipLevel, originX, originY, originZ, width, height, depthOrArrayLayers); if (this._textureTwins) this._textureTwins.markTextureWritten(textureId); }
  _flushPendingTextureClearsForIds(idA, idB = undefined, submitImmediately = false) { return typeof flushPendingTextureClearsForProcessor === 'function' ? flushPendingTextureClearsForProcessor(this, idA, idB, submitImmediately) : 0; }

  _touchReplayBindGroup(id) {
    this._ensureBindGroupLiveForBind(id);
    if (this._bindGroupBudget) this._bindGroupBudget.touch(id, this.frameCount);
    return this._deviceRecovery.touchReplayBindGroup(this, id);
  }

  _evictOldestReplayBindGroup() {
    return this._deviceRecovery.evictOldestReplayBindGroup(this);
  }

  _recordReplayPacket(opcode, view, payloadOffset, payloadBytes) {
    return this._deviceRecovery.recordReplayPacket(this, opcode, view, payloadOffset, payloadBytes);
  }

  _recordReplayPacketsFrom(view, offset, endOffset = view.byteLength) {
    return this._deviceRecovery.recordReplayPacketsFrom(this, view, offset, endOffset);
  }

  _forgetReplayResource(id) {
    return this._deviceRecovery.forgetReplayResource(this, id);
  }

  _dropShadowBuffer(id) {
    return this._deviceRecovery.dropShadowBuffer(this, id);
  }

  _recordShadowBufferWrite(view, payloadOffset, payloadBytes) {
    return this._deviceRecovery.recordShadowBufferWrite(this, view, payloadOffset, payloadBytes);
  }

  _shadowWriteLength(shadow) {
    return this._deviceRecovery.shadowWriteLength(this, shadow);
  }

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
    const mp = this.memoryPressure;
    if (!mp || typeof mp.registerPool !== 'function') {
      return;
    }
    mp.registerPool({
      name: 'replay-shadows',
      priority: 100,
      getBytes: () => this._shadowBufferBytes,
      trimToBytes: (targetBytes) => {
        if (this.replayShadows && typeof this.replayShadows.trimToBytes === 'function') {
          const res = this.replayShadows.trimToBytes(targetBytes);
          return res ? res.reclaimedBytes : 0;
        }
        return 0;
      },
    });
    if (typeof registerBindGroupMemoryPressurePools === 'function') {
      registerBindGroupMemoryPressurePools(this, mp);
    }
    if (typeof registerShaderModuleMemoryPressurePool === 'function') {
      registerShaderModuleMemoryPressurePool(this, mp);
    }
    mp.registerPool({
      name: 'staging-pool-idle',
      priority: 50,
      getBytes: () => this._getTrimmableStagingBytes(),
      trimToBytes: (targetBytes, level) => this._trimIdleStagingToBytes(targetBytes, level),
    });
  }

  /**
   * Wave-10 Track 1 (#2293, refs #1077): return sanitized lossless memory-pressure stats.
   */
  getMemoryPressureStats() {
    if (this.memoryPressure && typeof this.memoryPressure.getStats === 'function') {
      return this.memoryPressure.getStats();
    }
    const shadowBytes = this._shadowBufferBytes;
    const stagingBytes = this._getTrimmableStagingBytes();
    return {
      totalBytes: shadowBytes + stagingBytes,
      softLimitBytes: REPLAY_SHADOW_TOTAL_MAX_BYTES,
      hardLimitBytes: 96 * 1024 * 1024,
      level: 'normal',
      trimPasses: 0,
      bytesReclaimed: 0,
      pressureEvents: 0,
      hardLimitEvents: 0,
      losslessOnly: true,
      visualDowngradeAllowed: false,
      poolCount: 0,
      poolBreakdown: {},
    };
  }

  /**
   * Wave-10 Track 1 (#2293, refs #1077): apply a lossless CPU memory pressure level
   * (`'normal' | 'moderate' | 'critical'`) across registered CPU pools.
   *
   * @param {'normal' | 'moderate' | 'critical'} level
   * @param {{ targetBytes?: number }} [options]
   */
  applyMemoryPressure(level, options) {
    if (this._destroyed || !this.memoryPressure || typeof this.memoryPressure.applyPressure !== 'function') {
      return {
        trimmed: false,
        level: 'normal',
        requestedLevel: typeof level === 'string' ? level : 'normal',
        bytesBefore: 0,
        bytesAfter: 0,
        bytesReclaimed: 0,
        targetBytes: 0,
        poolsTrimmed: 0,
      };
    }
    return this.memoryPressure.applyPressure(level, options);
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
    if (!this.reflectionRegistry) {
      const ReflectionCtor = resolveSubsystemCtor(
        this._ReflectionRegistryCtor,
        'PlayGta6ReflectionLoader',
        'ReflectionRegistry',
        './reflection_loader.js'
      );
      if (!ReflectionCtor) {
        throw new Error(
          'ReflectionRegistry unavailable; load ./reflection_loader.js or inject reflectionRegistry'
        );
      }
      this.reflectionRegistry = new ReflectionCtor(this._reflectionRegistryOptions || {});
      this._ownsReflectionRegistry = true;
    }
    return this.reflectionRegistry;
  }

  /**
   * Load and index an S6 shader reflection manifest (JSON string or parsed object).
   * Lazily initializes ReflectionRegistry if one was not injected in the constructor.
   * Multiple manifests/sidecars merge cleanly into the same registry without clearing prior entries.
   *
   * @param {string | object} jsonOrObj
   * @returns {object} Parsed reflection manifest
   */
  loadReflectionManifest(jsonOrObj) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    const registry = this._ensureReflectionRegistry();
    const parsed = registry.loadManifest(jsonOrObj);
    this._syncPipelineCacheReflectionRegistry();
    for (const [shaderId, entry] of this.shaderModules.entries()) {
      if (entry && entry.module) {
        this._registerShaderModuleWithPipelineCache(shaderId, entry, null);
      }
    }
    return parsed;
  }

  /**
   * Load and merge a `playgta6-stage-reflection` v1/v2/v3 sidecar (including compact
   * `<pack>.interstage.json` FSSM `vs_outputs`/`ps_inputs` sidecars, #2085) into the
   * active ReflectionRegistry without clobbering existing manifest entries.
   *
   * @param {string | object} jsonOrObj
   * @returns {object} Parsed stage reflection sidecar
   */
  loadStageReflection(jsonOrObj) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    const registry = this._ensureReflectionRegistry();
    const parsed =
      typeof registry.loadStageReflection === 'function'
        ? registry.loadStageReflection(jsonOrObj)
        : registry.loadManifest(jsonOrObj);
    this._syncPipelineCacheReflectionRegistry();
    for (const [shaderId, entry] of this.shaderModules.entries()) {
      if (entry && entry.module) {
        this._registerShaderModuleWithPipelineCache(shaderId, entry, null);
      }
    }
    return parsed;
  }

  /**
   * Explicitly associate a command-stream shader ID with a reflection hash or name key.
   *
   * @param {number} shaderId
   * @param {bigint | string | number} hashOrName
   */
  registerShaderReflectionKey(shaderId, hashOrName) {
    this._shaderReflectionKeys.set(shaderId, hashOrName);
    const entry = this.shaderModules.get(shaderId);
    if (entry && entry.module) {
      this._registerShaderModuleWithPipelineCache(shaderId, entry, null);
    }
  }

  /**
   * Parse and load a binary WGPK (`.wgsl.pack`) buffer into `wgslPackCache`.
   *
   * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
   * @param {string} [packName]
   */
  loadWgslPack(buffer, packName) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    if (!this.wgslPackCache) {
      this.wgslPackCache = new InlineWgslPackCache();
      this._ownsWgslPackCache = true;
    }
    const result = loadWgslPackIntoCache(this.wgslPackCache, buffer, packName);
    if (
      this.shaderFallbackRouter &&
      this.shaderFallbackRouter._packLoader == null &&
      typeof this.shaderFallbackRouter.setPackLoader === 'function'
    ) {
      this.shaderFallbackRouter.setPackLoader(this.wgslPackCache);
    }
    return result;
  }

  /**
   * W109 / W121 / W159: Fetch and load a `.wgsl.pack` URL into `wgslPackCache`, automatically
   * enabling HTTP `206 Range` index streaming when pack size exceeds `streamThresholdBytes`
   * (defaults to `DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES` = 64 MiB).
   *
   * @param {string} url
   * @param {{
   *   fetch?: typeof fetch,
   *   packName?: string,
   *   streamThresholdBytes?: number,
   *   initialRangeBytes?: number,
   *   maxCachedWgslBytes?: number,
   *   fetchInit?: RequestInit,
   *   lazyDecode?: boolean,
   * }} [opts]
   */
  async loadShaderPackUrl(url, opts = {}) {
    if (this._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    if (typeof url !== 'string' || url.trim().length === 0) {
      throw new TypeError('loadShaderPackUrl requires a non-empty URL string');
    }
    const options = opts && typeof opts === 'object' ? opts : {};
    const activeFetch =
      typeof options.fetch === 'function'
        ? options.fetch
        : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
          ? globalThis.fetch
          : null;
    if (!activeFetch) {
      throw new Error('No fetch implementation available for loadShaderPackUrl');
    }
    const resolvedUrl = url.trim();
    const packName =
      typeof options.packName === 'string' && options.packName.length > 0
        ? options.packName
        : resolvedUrl;
    const streamThresholdBytes = resolveShaderPackStreamThresholdBytes(options, {
      streamThresholdBytes: this._shaderPackStreamThresholdBytes,
    });
    this._activeShaderPackStreamThresholdBytes = streamThresholdBytes;

    const buildPackLoadOpts = (includeThreshold) => {
      const loadOpts = {
        fetch: activeFetch,
        packName,
      };
      if (includeThreshold) {
        loadOpts.streamThresholdBytes = streamThresholdBytes;
      }
      if (
        Number.isInteger(options.initialRangeBytes) &&
        options.initialRangeBytes >= WGPK_HEADER_BYTES
      ) {
        loadOpts.initialRangeBytes = options.initialRangeBytes;
      }
      if (Number.isInteger(options.maxCachedWgslBytes) && options.maxCachedWgslBytes >= 0) {
        loadOpts.maxCachedWgslBytes = options.maxCachedWgslBytes;
      }
      if (options.fetchInit !== undefined) {
        loadOpts.fetchInit = options.fetchInit;
      }
      if (options.lazyDecode !== undefined) {
        loadOpts.lazyDecode = Boolean(options.lazyDecode);
      }
      return loadOpts;
    };

    const syncRouterPackLoader = (prevCache) => {
      if (
        this.shaderFallbackRouter &&
        typeof this.shaderFallbackRouter.setPackLoader === 'function' &&
        (this.shaderFallbackRouter._packLoader == null ||
          (prevCache && this.shaderFallbackRouter._packLoader === prevCache))
      ) {
        this.shaderFallbackRouter.setPackLoader(this.wgslPackCache);
      }
    };

    if (this.wgslPackCache && typeof this.wgslPackCache.loadPackUrl === 'function') {
      const result = await this.wgslPackCache.loadPackUrl(resolvedUrl, buildPackLoadOpts(true));
      syncRouterPackLoader(null);
      return result;
    }

    if (streamThresholdBytes > 0 && this._ownsWgslPackCache) {
      let confirmedOverThreshold = false;
      let confirmedContentLength = null;
      let probeNeedsRangedLoader = false;
      let preloadedBuffer = null;

      const headResp = await activeFetch(resolvedUrl, buildHeadFetchInit(options.fetchInit));
      if (!headResp) {
        throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP unknown`);
      }
      if (headResp.ok) {
        const acceptRanges = readFetchResponseHeader(headResp, 'accept-ranges');
        const contentLength = parseNonNegativeHeaderInt(
          readFetchResponseHeader(headResp, 'content-length')
        );
        confirmedContentLength = contentLength;
        const rangeDisabled = Boolean(acceptRanges && acceptRanges.trim().toLowerCase() === 'none');
        const maxFullBufferBytes =
          typeof options.maxFullFallbackBytes === 'number' &&
          Number.isInteger(options.maxFullFallbackBytes) &&
          options.maxFullFallbackBytes >= 0
            ? options.maxFullFallbackBytes
            : 256 * 1024 * 1024;
        if (contentLength !== null && contentLength > streamThresholdBytes) {
          if (rangeDisabled) {
            if (maxFullBufferBytes > 0 && contentLength > maxFullBufferBytes) {
              throw new Error(
                `WGSL pack "${resolvedUrl}" is ${contentLength} bytes (> ${maxFullBufferBytes} byte full-buffer cap) and server returned Accept-Ranges: none; refusing full-buffer download`
              );
            }
            probeNeedsRangedLoader = false;
          } else {
            confirmedOverThreshold = true;
            probeNeedsRangedLoader = true;
          }
        } else if (rangeDisabled) {
          probeNeedsRangedLoader = false;
        } else if (contentLength !== null) {
          probeNeedsRangedLoader = false;
        } else if (typeof headResp.arrayBuffer === 'function') {
          // Simple non-HEAD-aware mock or endpoint already returned the pack body directly.
          const maybeBuf = await headResp.arrayBuffer();
          if (maybeBuf && maybeBuf.byteLength > 0) {
            preloadedBuffer = maybeBuf;
          } else {
            probeNeedsRangedLoader = true;
          }
        } else {
          probeNeedsRangedLoader = true;
        }
      } else if (headResp.status === 405 || headResp.status === 501) {
        probeNeedsRangedLoader = true;
      } else {
        throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP ${headResp.status}`);
      }

      if (preloadedBuffer !== null) {
        return this.loadWgslPack(preloadedBuffer, packName);
      }

      if (probeNeedsRangedLoader) {
        let rangedImportError = null;
        let nextCache = null;
        let prevCache = null;
        try {
          const mod = await import('./wgsl_pack_loader.js');
          if (mod && typeof mod.WgslPackCache === 'function') {
            prevCache = this.wgslPackCache;
            nextCache = new mod.WgslPackCache({
              fetch: activeFetch,
              streamThresholdBytes,
            });
          }
        } catch (importErr) {
          rangedImportError = importErr;
        }
        if (nextCache) {
          this.wgslPackCache = nextCache;
          syncRouterPackLoader(prevCache);
          this._syncPipelineCacheWgslSourceProvider(true);
          if (confirmedOverThreshold && typeof nextCache.loadIndexFromUrl === 'function') {
            return await nextCache.loadIndexFromUrl(resolvedUrl, buildPackLoadOpts(false));
          }
          return await nextCache.loadPackUrl(resolvedUrl, buildPackLoadOpts(true));
        }
        if (confirmedOverThreshold) {
          throw new Error(
            `WGSL pack "${resolvedUrl}" is ${confirmedContentLength} bytes (> ${streamThresholdBytes} byte streaming threshold) and ranged wgsl_pack_loader.js is unavailable${rangedImportError ? `: ${sanitizeGpuErrorDetail(rangedImportError)}` : ''}`
          );
        }
      }
    }

    const resp = await activeFetch(resolvedUrl, options.fetchInit);
    if (!resp || !resp.ok || typeof resp.arrayBuffer !== 'function') {
      const status = resp ? resp.status : 'unknown';
      throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP ${status}`);
    }
    const buffer = await resp.arrayBuffer();
    return this.loadWgslPack(buffer, packName);
  }

  /**
   * Alias for `loadShaderPackUrl(url, opts)`.
   */
  loadShaderPack(url, opts = {}) {
    return this.loadShaderPackUrl(url, opts);
  }

  /**
   * Return top missing shaders recorded by `ShaderFallbackRouter` (sorted by hit count desc).
   *
   * @param {{ limit?: number }} [opts]
   */
  getMissingShaders(opts) {
    if (
      this.shaderFallbackRouter &&
      typeof this.shaderFallbackRouter.getMissingReport === 'function'
    ) {
      return this.shaderFallbackRouter.getMissingReport(opts);
    }
    return [];
  }

  /**
   * Return aggregate lookup / fallback telemetry from `ShaderFallbackRouter`, or null if disabled.
   */
  getShaderFallbackStats() {
    if (
      this.shaderFallbackRouter &&
      typeof this.shaderFallbackRouter.getStats === 'function'
    ) {
      return this.shaderFallbackRouter.getStats();
    }
    return null;
  }

  /**
   * W179: Return a bounded, sanitized categorized missing-shader summary from
   * `ShaderFallbackRouter.getMissingShaderSummary()`, or null when unavailable.
   *
   * @param {number | { limit?: number | null, reason?: string | null, stage?: number | string | null } | null} [opts]
   */
  getMissingShaderSummary(opts) {
    if (
      !this.shaderFallbackRouter ||
      typeof this.shaderFallbackRouter.getMissingShaderSummary !== 'function'
    ) {
      return null;
    }
    let requestedLimit = DEFAULT_MISSING_SUMMARY_LIMIT;
    if (typeof opts === 'number' && Number.isInteger(opts) && opts >= 0) {
      requestedLimit = opts;
    } else if (
      opts &&
      typeof opts === 'object' &&
      Number.isInteger(opts.limit) &&
      opts.limit >= 0
    ) {
      requestedLimit = opts.limit;
    }
    try {
      const raw =
        opts !== undefined
          ? this.shaderFallbackRouter.getMissingShaderSummary(opts)
          : this.shaderFallbackRouter.getMissingShaderSummary({ limit: requestedLimit });
      return sanitizeMissingShaderSummary(raw, requestedLimit);
    } catch (_) {
      return null;
    }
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
    const t0 = dt && typeof dt.recordPassCmdDraw === 'function' ? this._getNowMs() : 0;
    const res = this._passDispatch.executePresentRenderDraw(this, drawOpName, cmd, isIndexed, indirectBuffer);
    if (dt && typeof dt.recordPassCmdDraw === 'function') {
      dt.recordPassCmdDraw(this._getNowMs() - t0);
    }
    return res;
  }

  _ensurePresentFrameDrawSummary() {
    return this._passDispatch.ensurePresentFrameDrawSummary(this);
  }

  _flushPresent(opts) {
    if (typeof flushPendingTextureClearsForProcessor === 'function') flushPendingTextureClearsForProcessor(this);
    this._hasPendingBatchedCopyOrClear = false;
    const dt = this._diagnosticsTracker;
    const t0 = dt && typeof dt.recordPresentFlush === 'function' ? this._getNowMs() : 0;
    const res = this._passDispatch.flushPresent(this, opts);
    if (dt && typeof dt.recordPresentFlush === 'function') {
      dt.recordPresentFlush(this, t0, this._getNowMs());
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
      if (this._textureTwins) this._textureTwins.markTextureWritten(view.getUint32(payloadOffset, true));
    }
    const wantTime =
      dt && typeof dt.needsPacketTiming === 'function' && dt.needsPacketTiming(opcode);
    const t0 = wantTime ? this._getNowMs() : 0;
    const res = this._passDispatch.dispatchPacket(this, opcode, view, payloadOffset, payloadBytes);
    if (dt && typeof dt.afterPacket === 'function') {
      dt.afterPacket(opcode, wantTime ? this._getNowMs() - t0 : 0);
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
    const stagingPool =
      this.stagingPool && typeof this.stagingPool.getStats === 'function'
        ? this.stagingPool.getStats()
        : null;
    const uniformRing =
      this.uniformRing && typeof this.uniformRing.getStats === 'function'
        ? this.uniformRing.getStats()
        : null;
    const passTimerBase =
      this.passTimer && typeof this.passTimer.getStats === 'function'
        ? this.passTimer.getStats()
        : null;
    const lastPassTimings = this.getLastPassTimings();
    const passTimer = passTimerBase
      ? { ...passTimerBase, lastTimings: lastPassTimings }
      : null;
    const gpuTimer = resolveGpuTimerTelemetry(this, { passTimer });
    const gpuTime = resolveGpuTimeStats(this, null);
    const prewarmStats = resolvePrewarmStats(this, null);
    const gpuRecorder = resolveGpuRecorderTelemetry(this, null);
    const resourceRegistry =
      this.resourceRegistry && typeof this.resourceRegistry.getStats === 'function'
        ? this.resourceRegistry.getStats()
        : null;
    const rtPool =
      this.rtPool && typeof this.rtPool.getStats === 'function'
        ? this.rtPool.getStats()
        : null;
    const reflectionRegistry =
      this.reflectionRegistry && typeof this.reflectionRegistry.getStats === 'function'
        ? this.reflectionRegistry.getStats()
        : null;
    const shaderFallback = this.getShaderFallbackStats();
    const missingShaderSummary = this.getMissingShaderSummary({
      limit: DEFAULT_MISSING_SUMMARY_LIMIT,
    });
    const asyncPipelineStats = this.getAsyncPipelineStats();
    const asyncPipelineCompileStats = resolveAsyncPipelineCompileTelemetry(this);
    let pipelineCache = null;
    if (this.pipelineCache && typeof this.pipelineCache.getStats === 'function') {
      try {
        pipelineCache = this.pipelineCache.getStats();
      } catch (_) {
        pipelineCache = null;
      }
    }
    const fallbackSamplersCreated =
      toNonNegativeInt(pipelineCache && pipelineCache.fallbackSamplersCreated, 0) +
      this._fallbackSamplersCreated;
    const fallbackSamplerBindingsSynthesized =
      toNonNegativeInt(pipelineCache && pipelineCache.fallbackSamplerBindingsSynthesized, 0) +
      this._fallbackSamplerBindingsSynthesized;
    const wgslPackCache =
      this.wgslPackCache && typeof this.wgslPackCache.getStats === 'function'
        ? this.wgslPackCache.getStats()
        : null;
    const splashBridge =
      this.splashFrameBridge && typeof this.splashFrameBridge.getStats === 'function'
        ? this.splashFrameBridge.getStats()
        : null;
    const activeBinkPresenter =
      this.binkPresenter ||
      (this.splashFrameBridge && this.splashFrameBridge.presenter) ||
      null;
    const binkPresenter =
      activeBinkPresenter && typeof activeBinkPresenter.getStats === 'function'
        ? activeBinkPresenter.getStats()
        : splashBridge && splashBridge.presenterStats
          ? splashBridge.presenterStats
          : null;
    let swapchain = null;
    if (this._swapchain && typeof this._swapchain.getStats === 'function') {
      try {
        swapchain = this._swapchain.getStats();
      } catch (_) {
        swapchain = null;
      }
    }
    if (
      swapchain &&
      typeof swapchain === 'object' &&
      !this._firstVisibleFrameNotified &&
      (this._swapchainProbeSupported === true || this._requireNonBlackFrame)
    ) {
      swapchain = {
        ...swapchain,
        hasVisibleContent: false,
        firstVisiblePresentIndex: null,
        firstVisiblePresentMs: null,
        visiblePresentsTotal: 0,
      };
    }
    const texturePacketsExt = this._getTexturePacketsExtension();
    let texturePackets = null;
    if (texturePacketsExt && typeof texturePacketsExt.getStats === 'function') {
      try {
        texturePackets = texturePacketsExt.getStats();
      } catch (_) {
        texturePackets = null;
      }
    }
    const swapchainFormat = sanitizeSwapchainFormatToken(
      (this._swapchainViewFormat && this._streamSwapchainFormat) ||
        (swapchain && (swapchain.streamFormat || swapchain.format)) ||
        this._streamSwapchainFormat ||
        this.format
    );
    const usesBlitFallback = Boolean(
      (swapchain && swapchain.usesBlitFallback === true) ||
        (this._swapchain && this._swapchain.usesBlitFallback === true)
    );
    const blitCount = toNonNegativeInt(
      swapchain && swapchain.blitCount !== undefined
        ? swapchain.blitCount
        : this._swapchain && this._swapchain.blitCount,
      0
    );
    const bc3dFallbacks = toNonNegativeInt(
      texturePackets && texturePackets.bc3dFallbacks,
      0
    );
    const bc3dFallbackUploadsSkipped = toNonNegativeInt(
      texturePackets && texturePackets.bc3dFallbackUploadsSkipped,
      0
    );
    const wgslPackMode =
      wgslPackCache && typeof wgslPackCache.mode === 'string'
        ? wgslPackCache.mode.trim().toLowerCase()
        : 'buffer';
    const rangedPackActive = wgslPackMode === 'ranged' || wgslPackMode === 'mixed';
    const rangedPackThresholdBytes = toNonNegativeInt(
      this._activeShaderPackStreamThresholdBytes,
      DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
    );
    const asyncShaderPendingCount = toNonNegativeInt(this._inFlightRangedShaders.size, 0);

    let ringStats = null;
    if (this.ring && typeof this.ring.getStats === 'function') {
      try {
        ringStats = this.ring.getStats();
      } catch (_) {
        ringStats = null;
      }
    }
    let resourceTable = null;
    if (this.resourceTable && typeof this.resourceTable.getStats === 'function') {
      try {
        resourceTable = this.resourceTable.getStats();
      } catch (_) {
        resourceTable = null;
      }
    }
    let drawExecutorStats = null;
    if (this.drawExecutor && typeof this.drawExecutor.getStats === 'function') {
      try {
        drawExecutorStats = this.drawExecutor.getStats();
      } catch (_) {
        drawExecutorStats = null;
      }
    }
    const gpuMemory = this.getGpuMemoryStats({ stagingPool, resourceTable });
    const perf30Fps = resolve30FpsTelemetry(this, {
      swapchain,
      rtPool,
      resourceTable,
      drawExecutor: drawExecutorStats,
      ring: ringStats,
      pipelineCache,
      reclaimedOversizedBytes: this._reclaimedOversizedBytes,
      zeroAllocDrains: this._zeroAllocDrains,
    });

    const renderStateExt = this._getRenderStateExtension();
    const rsTel =
      renderStateExt && renderStateExt.telemetry && typeof renderStateExt.telemetry === 'object'
        ? renderStateExt.telemetry
        : null;
    const redundantStateSkippedBreakdown = {
      pipeline: this._redundantStateSkippedBreakdown.pipeline,
      bindGroup:
        this._redundantStateSkippedBreakdown.bindGroup +
        toNonNegativeInt(rsTel && rsTel.elidedBindGroupSets, 0),
      vertexBuffer: this._redundantStateSkippedBreakdown.vertexBuffer,
      indexBuffer: this._redundantStateSkippedBreakdown.indexBuffer,
      viewport:
        this._redundantStateSkippedBreakdown.viewport +
        toNonNegativeInt(rsTel && rsTel.elidedViewportSets, 0),
      scissor:
        this._redundantStateSkippedBreakdown.scissor +
        toNonNegativeInt(rsTel && rsTel.elidedScissorSets, 0),
      stencilRef:
        this._redundantStateSkippedBreakdown.stencilRef +
        toNonNegativeInt(rsTel && rsTel.elidedStencilRefSets, 0),
      blendConstant:
        this._redundantStateSkippedBreakdown.blendConstant +
        toNonNegativeInt(rsTel && rsTel.elidedBlendConstantSets, 0),
    };
    const redundantStateCallsSkipped =
      redundantStateSkippedBreakdown.pipeline +
      redundantStateSkippedBreakdown.bindGroup +
      redundantStateSkippedBreakdown.vertexBuffer +
      redundantStateSkippedBreakdown.indexBuffer +
      redundantStateSkippedBreakdown.viewport +
      redundantStateSkippedBreakdown.scissor +
      redundantStateSkippedBreakdown.stencilRef +
      redundantStateSkippedBreakdown.blendConstant;

    return {
      frameCount: this.frameCount,
      framesPresented: this.frameCount,
      presentCount: this._presentCount,
      splashFramesPresented: this._splashFramesPresented,
      firstPresent: this._firstPresentNotified || this.frameCount > 0,
      firstPresentMs: this._firstPresentMs,
      firstVisibleFrame: this._firstVisibleFrameNotified,
      firstVisibleFrameMs: this._firstVisibleFrameMs,
      blackLoadingMs: this._blackLoadingMs,
      requireNonBlackFrame: this._requireNonBlackFrame,
      suppressedBlackFrames: this._suppressedBlackFrames,
      lastSampledMaxLuma: this._lastSampledMaxLuma,
      swapchainProbeCount: this._swapchainProbeCount,
      swapchainProbeInFlight: this._swapchainProbeInFlight,
      swapchainProbeSupported: this._swapchainProbeSupported,
      swapchainProbeErrorCount: this._swapchainProbeErrorCount,
      swapchainProbeTimeoutCount: this._swapchainProbeTimeoutCount,
      gpuStallWarnCount: this._gpuStallWarnCount,
      deviceLostCount: this._deviceLostCount,
      deviceRecoveredCount: this._deviceRecoveredCount,
      gpuAdapter: this._gpuAdapter,
      hasSubgroups: this._hasSubgroups,
      subgroupMinSize: this._subgroupMinSize,
      subgroupMaxSize: this._subgroupMaxSize,
      textureViewCacheHits: this._textureViewCacheHits,
      textureViewCacheMisses: this._textureViewCacheMisses,
      bindGroupReuseHits: this._bindGroupReuseHits,
      drainIntoDrains: this._drainIntoDrains,
      chunkedWriteBufferUploads: this._chunkedWriteBufferUploads,
      packetCount: this._packetCount,
      drawCalls: this._drawCallCount,
      realPackDrawCount: this._realPackDrawCount,
      fallbackDrawCount: this._fallbackDrawCount,
      unboundBindGroupCount: this._unboundBindGroupCount,
      skippedDrawCount: this._skippedDrawCount,
      computeDispatches: this._computeDispatchCount,
      bytesProcessed: this._bytesProcessed,
      destroyed: this._destroyed,
      resources: {
        buffers: this.buffers.size,
        textures: this.textures.size,
        textureViews: this.textureViews.size,
        samplers: this.samplers.size,
        bindGroups: this.bindGroups.size,
        shaderModules: this.shaderModules.size,
        pipelines: this.pipelines.size,
        computePipelines: this.computePipelines.size,
      },
      stagingPool,
      uniformRing,
      passTimer,
      gpuTimer,
      gpuTime,
      ...(prewarmStats !== null ? { prewarmStats } : {}),
      gpuRecorder,
      lastPassTimings,
      resourceRegistry,
      vramBytes: resourceRegistry ? resourceRegistry.totalBytes : gpuMemory.totalLiveGpuBytes,
      gpuMemory,
      liveBufferBytes: gpuMemory.liveBufferBytes,
      liveTextureBytes: gpuMemory.liveTextureBytes,
      stagingPoolBytes: gpuMemory.stagingPoolBytes,
      pendingDeferredDestroys: gpuMemory.pendingDeferredDestroys,
      peakBufferBytes: gpuMemory.peakBufferBytes,
      peakTextureBytes: gpuMemory.peakTextureBytes,
      pendingDeferredDestroyBytes: gpuMemory.pendingDeferredDestroyBytes,
      deferredHighWaterFlushes: gpuMemory.deferredHighWaterFlushes,
      rtPool,
      rtPoolHitRate: rtPool ? rtPool.hitRate : 0,
      reflectionRegistry,
      reflectionShaderCount: reflectionRegistry ? reflectionRegistry.shaderCount : 0,
      shaderFallback,
      missingShaderSummary,
      asyncPipelineStats,
      asyncPipelineCompileStats,
      pipelineCache,
      pipelineCacheStats: perf30Fps.pipelineCacheStats,
      ring: ringStats,
      resourceTable,
      drawExecutor: drawExecutorStats,
      fps30ComplianceRate: perf30Fps.fps30ComplianceRate,
      frameJitterMs: perf30Fps.frameJitterMs,
      longestStallMs: perf30Fps.longestStallMs,
      vramBudgetUtilization: perf30Fps.vramBudgetUtilization,
      bindGroupHitRate: perf30Fps.bindGroupHitRate,
      zeroAllocDrains: perf30Fps.zeroAllocDrains,
      reclaimedOversizedBytes: perf30Fps.reclaimedOversizedBytes,
      fastLookupHits: perf30Fps.pipelineCacheStats.fastLookupHits,
      fastLookupMisses: perf30Fps.pipelineCacheStats.fastLookupMisses,
      fastLookupHitRate: perf30Fps.pipelineCacheStats.fastLookupHitRate,
      negativeCacheHits: perf30Fps.pipelineCacheStats.negativeCacheHits,
      negativeCacheSize: perf30Fps.pipelineCacheStats.negativeCacheSize,
      negativeCacheEvictions: perf30Fps.pipelineCacheStats.negativeCacheEvictions,
      fallbackSamplersCreated,
      fallbackSamplerBindingsSynthesized,
      fallbackProfileCounts: { ...this._fallbackProfileCounts },
      lastFallbackProfile: this._lastFallbackProfile,
      validationErrorCount: this._validationErrorCount,
      validationErrorHistorySize: this._validationErrors.length,
      validationErrorSuppressedCount: this._validationErrorSuppressedCount,
      wgslPackCache,
      rangedPackActive,
      rangedPackThresholdBytes,
      asyncShaderPendingCount,
      deferredShaderCount: this._liveDeferredRangedShaderCount,
      rangedShaderQueuedCount: this._rangedShaderCompileQueue.length,
      rangedShaderCompileTimeouts: this._rangedShaderCompileTimeouts,
      rangedShaderFetches: this._rangedShaderFetches,
      rangedShaderReady: this._rangedShaderReady,
      rangedShaderErrors: this._rangedShaderErrors,
      oversizedWgslFallbacks: this._oversizedWgslFallbacks,
      maxWgslCompileBytes: this._maxWgslCompileBytes,
      maxGraphicsWgslCompileBytes: this._maxGraphicsWgslCompileBytes,
      coalescedPresents: this._coalescedPresents,
      maxConcurrentShaderCompiles: this._maxConcurrentShaderCompiles,
      activeRangedShaderCompiles: this._activeRangedShaderCompiles,
      peakConcurrentRangedShaderCompiles: this._peakConcurrentRangedShaderCompiles,
      rangedShaderCompileYields: this._rangedShaderCompileYields,
      pendingRangedPipelinesCount: this._pendingRangedPipelines.size,
      splashBridge,
      binkPresenter,
      swapchain,
      swapchainFormat,
      swapchainViewFormat: this._swapchainViewFormat,
      toneMapMode: this._activeToneMapMode,
      applySrgbEncode: this._activeApplySrgbEncode,
      usesBlitFallback,
      blitCount,
      texturePackets,
      bc3dFallbacks,
      bc3dFallbackUploadsSkipped,
      deferredGpuDestroysPending: this._deferredGpuDestroys.length,
      deferredGpuDestroysInFlight: this._inFlightDeferredDestroys.size,
      deferredGpuDestroysCompleted: this._deferredDestroyCount,
      promoted1DTo2DCount: this._promoted1DTo2DCount,
      fallbackProfileScanCount: this._fallbackProfileScanCount,
      resourceReplayEnabled: this._resourceReplayEnabled,
      shadowBufferReplayEnabled: this._shadowBufferReplayEnabled,
      replayLogEntries: this._replayLog.size,
      replayBindGroupEvictions: this._replayBindGroupEvictions,
      replayLogOverflowCount: this._replayLogOverflowCount,
      replayShadows:
        this.replayShadows && typeof this.replayShadows.getStats === 'function'
          ? this.replayShadows.getStats()
          : null,
      memoryPressure: this.getMemoryPressureStats(),
      bindGroupBudget: this.getBindGroupBudgetStats(),
      shaderModuleLru: this.getShaderModuleLruStats(),
      textureClearTracker: this.getTextureClearStats(),
      textureTwins: this.getTextureTwinStats(),
      clearTextureStats: { ...this._clearTextureStats },
      copyTextureStats: { ...this._copyTextureStats },
      perfProfile: this._perfProfileName,
      displayBounds: this._displayBounds ? { ...this._displayBounds } : null,
      redundantStateCallsSkipped,
      redundantStateSkippedBreakdown,
      gpuDetilerAvailable: this._isGpuDetilerAvailable(),
      gpuDetileDispatches: this._gpuDetileDispatches,
      gpuDetileBytes: this._gpuDetileBytes,
      gpuDetileFallbackCount: this._gpuDetileFallbackCount,
    };
  }

  /**
   * Idempotently destroy all tracked GPU resources and wired subsystems.
   */
  destroy() {
    if (this._destroyed) {
      return;
    }
    this._destroyed = true;
    // W338: release swapchain luminance probe staging buffer cleanly on worker destroy.
    this._destroySwapchainProbeBuffer();
    // W103: settle queued/in-flight pipeline compiles so nothing writes into a torn-down processor.
    this._resetAsyncPipelineCache(null);
    // W100: intentional teardown — never treat the subsequent `device.lost` as a loss.
    this._deviceLossListener = null;
    this._deviceRecovering = false;
    this._unhookDeviceUncapturedError();
    this._unhookSwapchainValidation();
    if (
      this._swapchain &&
      this._ownsSwapchain &&
      typeof this._swapchain.destroy === 'function'
    ) {
      this._swapchain.destroy();
    }
    this._swapchain = null;
    this._ownsSwapchain = false;
    this._validationErrorCallbacks.clear();
    if (this._firstVisibleFrameListeners) {
      this._firstVisibleFrameListeners.clear();
    }
    this._pendingEncoder = null;
    this._hasPendingUploadCommands = false;
    this._hasPendingBatchedCopyOrClear = false;
    this._clearPassCommands();
    this._clearPresentPassBindings();
    this._frameBegunForIndex = -1;
    // W104: drop the replay log and shadow buffer cache.
    this._replayLog.clear();
    this._replayBindGroupKeys.clear();
    this._replayLogBytes = 0;
    this._replayAsyncActive = false;
    this._replayAsyncDeltaKeys.clear();
    this._replayAsyncDestroyedIds.clear();
    this._replayAsyncShadowIds.clear();
    this._clearShadowBuffers();
    if (typeof destroyBindGroupAndClearTrackers === 'function') destroyBindGroupAndClearTrackers(this);
    if (this.memoryPressure) {
      try {
        if (this._ownsMemoryPressure && typeof this.memoryPressure.destroy === 'function') {
          this.memoryPressure.destroy();
        } else if (typeof this.memoryPressure.unregisterPool === 'function') {
          this.memoryPressure.unregisterPool('replay-shadows');
          this.memoryPressure.unregisterPool('remapped-bind-groups');
          this.memoryPressure.unregisterPool('presentx-bind-groups');
          this.memoryPressure.unregisterPool('replay-bind-groups');
          this.memoryPressure.unregisterPool('staging-pool-idle');
        } else if (typeof this.memoryPressure.clear === 'function') {
          this.memoryPressure.clear();
        }
      } catch (_) {
        // Ignore teardown errors on custom injected memory-pressure controllers.
      }
    }

    // 1. Resource registry destroys all registered active & pending-retirement resources.
    const destroyedByRegistry = new Set();
    if (this.resourceRegistry && typeof this.resourceRegistry.destroyAll === 'function') {
      if (typeof this.resourceRegistry.list === 'function') {
        const activeEntries = this.resourceRegistry.list();
        for (let i = 0; i < activeEntries.length; i += 1) {
          destroyedByRegistry.add(activeEntries[i].resource);
        }
      }
      this.resourceRegistry.destroyAll();
    }

    // Destroy any buffers/textures not managed by resourceRegistry.
    for (const buffer of this.buffers.values()) {
      if (buffer && !destroyedByRegistry.has(buffer) && typeof buffer.destroy === 'function') {
        buffer.destroy();
      }
    }
    for (const texture of this.textures.values()) {
      if (texture && !destroyedByRegistry.has(texture) && typeof texture.destroy === 'function') {
        texture.destroy();
      }
    }
    if (this._presentSurface) {
      this._presentSurface.destroyPendingReadbacks(this);
    }
    this._flushAllDeferredGpuDestroysImmediate(destroyedByRegistry);

    if (this._stagingHelper) {
      this._stagingHelper.destroy();
    }
    if (this._transcodeScratchPool && typeof this._transcodeScratchPool.destroy === 'function') {
      try {
        this._transcodeScratchPool.destroy();
      } catch (_) {
        // Ignore teardown errors on transcode scratch pool.
      }
      this._transcodeScratchPool = null;
    }
    if (typeof destroyTextureTwinsForProcessor === 'function') destroyTextureTwinsForProcessor(this);
    if (this._passAliasResolver && typeof this._passAliasResolver.destroy === 'function') { try { this._passAliasResolver.destroy(); } catch (_) {} this._passAliasResolver = null; }
    this._hasPendingGpuDetile = false;
    if (this._gpuDetiler) {
      if (typeof this._gpuDetiler.destroy === 'function') {
        try {
          this._gpuDetiler.destroy();
        } catch (_) {
          // Ignore teardown errors on GPU detiler.
        }
      }
      this._gpuDetiler = null;
      this._ownsGpuDetiler = false;
    }

    this.buffers.clear();
    this._bufferMeta.clear();
    this.textures.clear();
    this._textureMeta.clear();
    this.textureViews.clear();
    this._textureViewCache = new WeakMap();
    this._clearBindGroupReuseCache();
    this._liveBufferBytes = 0;
    this._liveTextureBytes = 0;
    this._directWriteScratch = null;
    this.samplers.clear();
    this.bindGroups.clear();
    this._bindGroupKinds.clear();
    this._bindGroupMeta.clear();
    this._v2BindGroupLayouts.clear();
    this._v2PipelineLayouts.clear();
    this._validationErrorDedup.clear();
    this.shaderModules.clear();
    if (this._shaderModuleLru) this._shaderModuleLru.clear();
    this._liveDeferredRangedShaderCount = 0;
    this._cachedBuiltinShaderModules.clear();
    this._shaderModuleGenerations.clear();
    this._inFlightRangedShaders.clear();
    this._clearRangedShaderCompileQueue();
    this._pendingRangedPipelines.clear();
    this.pipelines.clear();
    this._pipelineMeta.clear();
    if (this._diagnosticsTracker && typeof this._diagnosticsTracker.reset === 'function') {
      this._diagnosticsTracker.reset();
    }
    this._specializedFallbackPipelines.clear();
    this._specializedFallbackBindGroups.clear();
    this._specializedFallbackShaderModules.clear();
    this._pendingCommandStreamShaderProfiles = null;
    this._pendingCommandStreamView = null;
    this._pendingCommandStreamStartOffset = 0;
    this._pendingCommandStreamEndOffset = 0;
    this._pendingCommandStreamScanned = true;
    this._explicitFallbackDrawContext = null;
    this.computePipelines.clear();
    if (this._computePipelineMeta) {
      this._computePipelineMeta.clear();
    }
    this._pipelineBindGroupLayouts.clear();
    this._computePipelineBindGroupLayouts.clear();
    this._pipelineReflectionGroups.clear();
    this._computePipelineReflectionGroups.clear();
    this._defaultFallbackSamplers.clear();
    this._shaderReflectionKeys.clear();

    // 2. Tear down auxiliary subsystems idempotently.
    if (this.stagingPool && typeof this.stagingPool.destroy === 'function') {
      this.stagingPool.destroy();
    }
    if (this.uniformRing && typeof this.uniformRing.destroy === 'function') {
      this.uniformRing.destroy();
    }
    if (this.passTimer && typeof this.passTimer.destroy === 'function') {
      this.passTimer.destroy();
    }
    if (
      this.prewarmBridge &&
      this._ownsPrewarmBridge &&
      typeof this.prewarmBridge.detach === 'function'
    ) {
      try {
        this.prewarmBridge.detach();
      } catch (_) {
        // Ignore prewarm bridge teardown errors.
      }
    }
    this.prewarmBridge = null;
    this._ownsPrewarmBridge = false;
    if (
      this.gpuRecorder &&
      this._ownsGpuRecorder &&
      typeof this.gpuRecorder.stop === 'function'
    ) {
      try {
        this.gpuRecorder.stop();
      } catch (_) {
        // Ignore recorder stop errors during teardown.
      }
    }
    this._uniformRingFrameIndex = -1;
    this._pendingFrameLuminance = null;
    this._frameStartMs = null;
    if (this.rtPool && typeof this.rtPool.destroy === 'function') {
      this.rtPool.destroy();
    }
    if (
      this.pipelineCache &&
      this._ownsPipelineCache &&
      typeof this.pipelineCache.clear === 'function'
    ) {
      this.pipelineCache.clear();
    }
    if (
      this.drawExecutor &&
      this._ownsDrawExecutor &&
      typeof this.drawExecutor.destroy === 'function'
    ) {
      try {
        this.drawExecutor.destroy();
      } catch (_) {
        // Ignore teardown errors on owned drawExecutor.
      }
    }
    if (
      this.reflectionRegistry &&
      this._ownsReflectionRegistry &&
      typeof this.reflectionRegistry.clear === 'function'
    ) {
      this.reflectionRegistry.clear();
    }
    if (
      this.wgslPackCache &&
      this._ownsWgslPackCache &&
      typeof this.wgslPackCache.clear === 'function'
    ) {
      this.wgslPackCache.clear();
    }
    if (this.splashFrameBridge && typeof this.splashFrameBridge.destroy === 'function') {
      this.splashFrameBridge.destroy();
    }
    if (this.binkPresenter && typeof this.binkPresenter.destroy === 'function') {
      this.binkPresenter.destroy();
    }

    this._lastSplashPresentMs = null;
    this._pendingTimerReadbacks.clear();
    this._lastPassTimings = null;
    this._clearPassCommands();
    this._passCommandPool.length = 0;
    this._setBindGroup2MetaPool.length = 0;
    this._clearPresentPassBindings();
    this._boundBindGroupSlots.clear();
    this._boundVertexBufferSlots.clear();
    this._cachedCmdBuffer = null;
    this._cachedCmdView = null;
    this.ring = null;
  }
}

const DEFAULT_TELEMETRY_INTERVAL_MS = 250;
const DEFAULT_TELEMETRY_MISSING_LIMIT = 64;
function toNonNegativeInt(value, fallback = 0) {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) {
    return fallback;
  }
  return Math.floor(n);
}

function toNonNegativeFinite(value) {
  if (value === undefined || value === null || value === '') {
    return null;
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) {
    return null;
  }
  return n;
}

function toClampedUnitRate(value) {
  if (value === undefined || value === null || value === '') {
    return 0;
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n <= 0) {
    return 0;
  }
  return n >= 1 ? 1 : n;
}

function readOptionalStatsObject(source) {
  if (!source || typeof source !== 'object') {
    return null;
  }
  try {
    if (typeof source.getStats === 'function') {
      const s = source.getStats();
      if (s && typeof s === 'object') {
        return s;
      }
    }
  } catch (_) {
    // Ignore throwing mock getStats() implementations.
  }
  return source;
}

/**
 * W295: Extract and sanitize 30 FPS hot-path telemetry across WgpuSwapchain (W286),
 * RenderTargetPool (W285), ResourceTable (W267), GpuRingBuffer (W284), and
 * WebGpuPipelineCache (W281/W268) with zero host paths or raw buffers.
 */
function resolve30FpsTelemetry(processor, stats) {
  const proc = processor && typeof processor === 'object' ? processor : null;
  const st = stats && typeof stats === 'object' ? stats : null;

  const swapObj =
    (proc && (proc.swapchain || proc._swapchain)) ||
    (st && (st.swapchain || st.swapchainStats)) ||
    null;
  const swapStats = readOptionalStatsObject(swapObj);

  const rtPoolObj = (proc && proc.rtPool) || (st && st.rtPool) || null;
  const rtPoolStats = readOptionalStatsObject(rtPoolObj);

  const resourceTableObj =
    (proc && (proc.resourceTable || proc._resourceTable)) ||
    (st && st.resourceTable) ||
    null;
  const resourceTableStats = readOptionalStatsObject(resourceTableObj);

  const drawExecObj = (proc && proc.drawExecutor) || (st && st.drawExecutor) || null;
  const drawExecStats = readOptionalStatsObject(drawExecObj);

  const ringObj = (proc && proc.ring) || (st && st.ring) || null;
  const ringStats = readOptionalStatsObject(ringObj);

  const pipeCacheObj = (proc && proc.pipelineCache) || (st && st.pipelineCache) || null;
  const pipeCacheStats = readOptionalStatsObject(pipeCacheObj);

  const fps30ComplianceRate = toClampedUnitRate(
    swapStats && swapStats.fps30ComplianceRate !== undefined
      ? swapStats.fps30ComplianceRate
      : swapObj && swapObj.fps30ComplianceRate !== undefined
        ? swapObj.fps30ComplianceRate
        : st && st.fps30ComplianceRate
  );
  const frameJitterRaw = toNonNegativeFinite(
    swapStats && swapStats.frameJitterMs !== undefined
      ? swapStats.frameJitterMs
      : swapObj && swapObj.frameJitterMs !== undefined
        ? swapObj.frameJitterMs
        : st && st.frameJitterMs
  );
  const frameJitterMs = frameJitterRaw !== null ? frameJitterRaw : 0;
  const longestStallRaw = toNonNegativeFinite(
    swapStats && swapStats.longestStallMs !== undefined
      ? swapStats.longestStallMs
      : swapObj && swapObj.longestStallMs !== undefined
        ? swapObj.longestStallMs
        : st && st.longestStallMs
  );
  const longestStallMs = longestStallRaw !== null ? longestStallRaw : 0;

  let rawVramUtil =
    rtPoolStats && rtPoolStats.vramBudgetUtilization !== undefined
      ? rtPoolStats.vramBudgetUtilization
      : st && st.vramBudgetUtilization;
  if (
    (rawVramUtil === undefined || rawVramUtil === null) &&
    rtPoolStats &&
    typeof rtPoolStats.totalBytes === 'number' &&
    typeof rtPoolStats.maxPoolBytes === 'number' &&
    rtPoolStats.maxPoolBytes > 0
  ) {
    rawVramUtil = rtPoolStats.totalBytes / rtPoolStats.maxPoolBytes;
  }
  const vramBudgetUtilization = toClampedUnitRate(rawVramUtil);

  const rtReclaimed = toNonNegativeInt(rtPoolStats && rtPoolStats.reclaimedOversizedBytes, 0);
  const localReclaimed = toNonNegativeInt(
    proc && proc._reclaimedOversizedBytes !== undefined
      ? proc._reclaimedOversizedBytes
      : st && st.reclaimedOversizedBytes,
    0
  );
  const reclaimedOversizedBytes = Math.max(rtReclaimed, localReclaimed);

  let rawBgHitRate =
    resourceTableStats && resourceTableStats.bindGroupHitRate !== undefined
      ? resourceTableStats.bindGroupHitRate
      : st && st.bindGroupHitRate !== undefined
        ? st.bindGroupHitRate
        : drawExecStats && drawExecStats.bindGroupHitRate;
  if (
    (rawBgHitRate === undefined || rawBgHitRate === null) &&
    resourceTableStats &&
    typeof resourceTableStats.bindGroupHits === 'number' &&
    typeof resourceTableStats.bindGroupMisses === 'number'
  ) {
    const totalBg = resourceTableStats.bindGroupHits + resourceTableStats.bindGroupMisses;
    rawBgHitRate = totalBg > 0 ? resourceTableStats.bindGroupHits / totalBg : 0;
  }
  const bindGroupHitRate = toClampedUnitRate(rawBgHitRate);

  const ringZeroAlloc = toNonNegativeInt(
    ringStats && ringStats.zeroAllocDrains !== undefined
      ? ringStats.zeroAllocDrains
      : ringObj && ringObj.zeroAllocDrains,
    0
  );
  const localZeroAlloc = toNonNegativeInt(
    proc && proc._zeroAllocDrains !== undefined
      ? proc._zeroAllocDrains
      : st && st.zeroAllocDrains,
    0
  );
  const zeroAllocDrains = Math.max(ringZeroAlloc, localZeroAlloc);

  const fastLookupHits = toNonNegativeInt(
    pipeCacheStats && pipeCacheStats.fastLookupHits !== undefined
      ? pipeCacheStats.fastLookupHits
      : st && st.fastLookupHits,
    0
  );
  const fastLookupMisses = toNonNegativeInt(
    pipeCacheStats && pipeCacheStats.fastLookupMisses !== undefined
      ? pipeCacheStats.fastLookupMisses
      : st && st.fastLookupMisses,
    0
  );
  const fastLookupHitRate = toClampedUnitRate(
    pipeCacheStats && pipeCacheStats.fastLookupHitRate !== undefined
      ? pipeCacheStats.fastLookupHitRate
      : st && st.fastLookupHitRate !== undefined
        ? st.fastLookupHitRate
        : fastLookupHits + fastLookupMisses > 0
          ? fastLookupHits / (fastLookupHits + fastLookupMisses)
          : 0
  );
  const negativeCacheHits = toNonNegativeInt(
    pipeCacheStats && pipeCacheStats.negativeCacheHits !== undefined
      ? pipeCacheStats.negativeCacheHits
      : pipeCacheStats && pipeCacheStats.quarantineHits !== undefined
        ? pipeCacheStats.quarantineHits
        : pipeCacheStats && pipeCacheStats.negativeHits !== undefined
          ? pipeCacheStats.negativeHits
          : st && st.negativeCacheHits,
    0
  );
  const negativeCacheSize = toNonNegativeInt(
    pipeCacheStats && pipeCacheStats.negativeCacheSize !== undefined
      ? pipeCacheStats.negativeCacheSize
      : pipeCacheStats && pipeCacheStats.quarantinedKeys !== undefined
        ? pipeCacheStats.quarantinedKeys
        : st && st.negativeCacheSize,
    0
  );
  const negativeCacheEvictions = toNonNegativeInt(
    pipeCacheStats && pipeCacheStats.negativeCacheEvictions !== undefined
      ? pipeCacheStats.negativeCacheEvictions
      : st && st.negativeCacheEvictions,
    0
  );

  return {
    fps30ComplianceRate,
    frameJitterMs,
    longestStallMs,
    vramBudgetUtilization,
    bindGroupHitRate,
    zeroAllocDrains,
    reclaimedOversizedBytes,
    pipelineCacheStats: {
      fastLookupHits,
      fastLookupMisses,
      fastLookupHitRate,
      negativeCacheHits,
      negativeCacheSize,
      negativeCacheEvictions,
    },
  };
}

/**
 * W332 / W324: Extract and sanitize GpuPassTimer 30 FPS per-pass histogram summary
 * (zero host paths, bounded pass labels, finite non-negative numbers).
 */
function resolveGpuTimerTelemetry(processor, stats) {
  const proc = processor && typeof processor === 'object' ? processor : null;
  const st = stats && typeof stats === 'object' ? stats : null;
  const timerObj = (proc && (proc.passTimer || proc.gpuTimer)) || null;
  const rawFromObj = timerObj ? readOptionalStatsObject(timerObj) : null;
  const rawFromStats =
    (st && st.gpuTimer && typeof st.gpuTimer === 'object' ? st.gpuTimer : null) ||
    (st && st.passTimer && typeof st.passTimer === 'object' ? st.passTimer : null);
  const raw = rawFromObj || rawFromStats;
  if (!raw || typeof raw !== 'object') {
    return null;
  }

  let rawPassStats = raw.passStats && typeof raw.passStats === 'object' ? raw.passStats : null;
  if (!rawPassStats && timerObj && typeof timerObj.getPassStats === 'function') {
    try {
      const ps = timerObj.getPassStats();
      if (ps && typeof ps === 'object') {
        rawPassStats = ps;
      }
    } catch (_) {
      rawPassStats = null;
    }
  }

  const passStats = {};
  if (rawPassStats) {
    const keys = Object.keys(rawPassStats);
    for (let i = 0; i < keys.length; i += 1) {
      const cleanLabel = sanitizeGpuAdapterField(keys[i]) || `pass_${i}`;
      const entry = rawPassStats[keys[i]];
      if (!entry || typeof entry !== 'object') {
        continue;
      }
      passStats[cleanLabel] = {
        count: toNonNegativeInt(entry.count, 0),
        lastMs: toNonNegativeFinite(entry.lastMs) ?? 0,
        avgMs: toNonNegativeFinite(entry.avgMs) ?? 0,
        p50Ms: toNonNegativeFinite(entry.p50Ms) ?? 0,
        p95Ms: toNonNegativeFinite(entry.p95Ms) ?? 0,
        maxMs: toNonNegativeFinite(entry.maxMs) ?? 0,
        passesOverBudget: toNonNegativeInt(entry.passesOverBudget, 0),
      };
    }
  }

  const passBudgetMs = toNonNegativeFinite(raw.passBudgetMs);
  return {
    supported: Boolean(raw.supported),
    resolvedFrames: toNonNegativeInt(raw.resolvedFrames, 0),
    skippedFrames: toNonNegativeInt(raw.skippedFrames, 0),
    droppedPasses: toNonNegativeInt(raw.droppedPasses, 0),
    droppedQueryFrames: toNonNegativeInt(raw.droppedQueryFrames, 0),
    lastFrameGpuMs: toNonNegativeFinite(raw.lastFrameGpuMs) ?? 0,
    p50PassMs: toNonNegativeFinite(raw.p50PassMs) ?? 0,
    p95PassMs: toNonNegativeFinite(raw.p95PassMs) ?? 0,
    maxPassMs: toNonNegativeFinite(raw.maxPassMs) ?? 0,
    passBudgetMs: passBudgetMs !== null && passBudgetMs > 0 ? passBudgetMs : 33.333,
    passesOverBudget: toNonNegativeInt(raw.passesOverBudget, 0),
    querySlotRecycles: toNonNegativeInt(raw.querySlotRecycles, 0),
    querySlotWraps: toNonNegativeInt(raw.querySlotWraps, 0),
    passStats,
  };
}

/**
 * #1608 / #2116: Extract per-pass GPU time table stats from `GpuPassTimer.getGpuTimeStats()`.
 */
function resolveGpuTimeStats(processor, stats) {
  const proc = processor && typeof processor === 'object' ? processor : null;
  const timerObj = (proc && (proc.passTimer || proc.gpuTimer)) || null;
  if (timerObj && typeof timerObj.getGpuTimeStats === 'function') {
    try {
      const snap = timerObj.getGpuTimeStats();
      if (snap && typeof snap === 'object') {
        return snap;
      }
    } catch (_) {
      // Ignore custom mock getGpuTimeStats errors.
    }
  }
  if (stats && stats.gpuTime && typeof stats.gpuTime === 'object') {
    return stats.gpuTime;
  }
  return null;
}

/**
 * #1613 / #2116: Extract worker-side prewarm bridge stats when attached.
 */
function resolvePrewarmStats(processor, stats, prewarmBridge = null) {
  const bridge =
    (prewarmBridge && typeof prewarmBridge === 'object' ? prewarmBridge : null) ||
    (processor && processor.prewarmBridge && typeof processor.prewarmBridge === 'object'
      ? processor.prewarmBridge
      : null);
  if (bridge && typeof bridge.getStats === 'function') {
    try {
      const st = bridge.getStats();
      if (st && typeof st === 'object') {
        return st;
      }
    } catch (_) {
      // Ignore custom mock prewarmBridge.getStats errors.
    }
  }
  if (stats && stats.prewarmStats && typeof stats.prewarmStats === 'object') {
    return stats.prewarmStats;
  }
  return null;
}

/**
 * W332 / W325: Extract and sanitize GpuFrameRecorder 30 FPS spike auto-capture state
 * (zero raw command buffers, zero host paths).
 */
function resolveGpuRecorderTelemetry(processor, stats) {
  const proc = processor && typeof processor === 'object' ? processor : null;
  const st = stats && typeof stats === 'object' ? stats : null;
  const recorderObj = (proc && (proc.gpuRecorder || proc.recorder)) || null;
  const rawFromObj = recorderObj ? readOptionalStatsObject(recorderObj) : null;
  const rawFromStats =
    st && st.gpuRecorder && typeof st.gpuRecorder === 'object' ? st.gpuRecorder : null;
  const raw = rawFromObj || rawFromStats;
  if (!raw || typeof raw !== 'object') {
    return null;
  }

  let spikeTriggerEnabled = Boolean(raw.spikeTriggerEnabled === true);
  if (
    raw.spikeTriggerEnabled === undefined &&
    recorderObj &&
    typeof recorderObj.isSpikeTriggerEnabled === 'function'
  ) {
    try {
      spikeTriggerEnabled = Boolean(recorderObj.isSpikeTriggerEnabled());
    } catch (_) {
      spikeTriggerEnabled = false;
    }
  }

  const spikeBudgetMs = toNonNegativeFinite(raw.spikeBudgetMs);
  return {
    recording: Boolean(raw.recording === true),
    frameCount: toNonNegativeInt(raw.frameCount, 0),
    recordedBytes: toNonNegativeInt(
      raw.recordedBytes !== undefined ? raw.recordedBytes : raw.totalBytes,
      0
    ),
    peakRecordedBytes: toNonNegativeInt(raw.peakRecordedBytes, 0),
    recordedPackets: toNonNegativeInt(
      raw.recordedPackets !== undefined ? raw.recordedPackets : raw.totalPackets,
      0
    ),
    spikeTriggerEnabled,
    spikeBudgetMs: spikeBudgetMs !== null && spikeBudgetMs > 0 ? spikeBudgetMs : 33.333,
    spikeMaxSnapshots: toNonNegativeInt(raw.spikeMaxSnapshots, 0),
    spikeSnapshotsCaptured: toNonNegativeInt(raw.spikeSnapshotsCaptured, 0),
    lastSpikeFrameMs: toNonNegativeFinite(raw.lastSpikeFrameMs) ?? 0,
    bypassedPackets: toNonNegativeInt(raw.bypassedPackets, 0),
  };
}

/**
 * Build a sanitized `{ type: 'gpu-telemetry', frameStats, fallbackStats, missingShaders, timestamp, renderStateStats? }`
 * payload matching `GpuBootPanelController.update(...)` (zero host paths, zero raw bytes).
 *
 * @param {WgpuCommandProcessor | object | null | undefined} processor
 * @param {{ limit?: number, missingShaderLimit?: number, timestamp?: number, now?: () => number }} [options]
 */
function buildGpuTelemetrySnapshot(processor, options = {}) {
  const opts = options && typeof options === 'object' ? options : {};
  const rawLimit =
    opts.limit !== undefined
      ? opts.limit
      : opts.missingShaderLimit !== undefined
        ? opts.missingShaderLimit
        : DEFAULT_TELEMETRY_MISSING_LIMIT;
  const limit =
    Number.isInteger(rawLimit) && rawLimit >= 0 ? rawLimit : DEFAULT_TELEMETRY_MISSING_LIMIT;

  let stats = null;
  if (processor && typeof processor.getStats === 'function') {
    try {
      stats = processor.getStats();
    } catch (_) {
      stats = null;
    }
  }

  let rawFallback = null;
  if (processor && typeof processor.getShaderFallbackStats === 'function') {
    try {
      rawFallback = processor.getShaderFallbackStats();
    } catch (_) {
      rawFallback = null;
    }
  } else if (stats && stats.shaderFallback && typeof stats.shaderFallback === 'object') {
    rawFallback = stats.shaderFallback;
  }

  let rawMissing = [];
  if (processor && typeof processor.getMissingShaders === 'function') {
    try {
      const list = processor.getMissingShaders({ limit });
      if (Array.isArray(list)) {
        rawMissing = list;
      }
    } catch (_) {
      rawMissing = [];
    }
  }

  const missingShaders = [];
  for (let i = 0; i < rawMissing.length && missingShaders.length < limit; i += 1) {
    const clean = sanitizeMissingShaderRecord(rawMissing[i]);
    if (clean) {
      missingShaders.push(clean);
    }
  }

  const framesPresented = toNonNegativeInt(
    stats && stats.frameCount !== undefined
      ? stats.frameCount
      : stats && stats.framesPresented !== undefined
        ? stats.framesPresented
        : processor && processor.frameCount,
    0
  );
  const droppedFrames = toNonNegativeInt(
    stats && stats.droppedFrames !== undefined
      ? stats.droppedFrames
      : stats && stats.splashBridge && stats.splashBridge.droppedFrames,
    0
  );
  const drawCalls = toNonNegativeInt(stats && stats.drawCalls, 0);
  const realPackDrawCount = toNonNegativeInt(
    stats && stats.realPackDrawCount !== undefined
      ? stats.realPackDrawCount
      : processor && processor.realPackDrawCount,
    0
  );
  const fallbackDrawCount = toNonNegativeInt(
    stats && stats.fallbackDrawCount !== undefined
      ? stats.fallbackDrawCount
      : processor && processor.fallbackDrawCount,
    0
  );
  const computeDispatches = toNonNegativeInt(stats && stats.computeDispatches, 0);
  const packetsProcessed = toNonNegativeInt(
    stats && stats.packetCount !== undefined
      ? stats.packetCount
      : stats && stats.packetsProcessed,
    0
  );
  const coalescedPresents = toNonNegativeInt(
    stats && stats.coalescedPresents !== undefined
      ? stats.coalescedPresents
      : processor && processor._coalescedPresents,
    0
  );
  const oversizedWgslFallbacks = toNonNegativeInt(
    stats && stats.oversizedWgslFallbacks !== undefined
      ? stats.oversizedWgslFallbacks
      : processor && processor._oversizedWgslFallbacks,
    0
  );

  const packHits = toNonNegativeInt(rawFallback && rawFallback.packHits, 0);
  const fallbackHits = toNonNegativeInt(rawFallback && rawFallback.fallbackHits, 0);
  const builtinHits = toNonNegativeInt(rawFallback && rawFallback.builtinHits, 0);
  const sumHits = packHits + fallbackHits + builtinHits;
  const totalLookups =
    rawFallback && rawFallback.totalLookups !== undefined && rawFallback.totalLookups !== null
      ? toNonNegativeInt(rawFallback.totalLookups, sumHits)
      : rawFallback && rawFallback.totalResolves !== undefined && rawFallback.totalResolves !== null
        ? toNonNegativeInt(rawFallback.totalResolves, sumHits)
        : sumHits;
  const uniqueMissing =
    rawFallback && rawFallback.uniqueMissing !== undefined && rawFallback.uniqueMissing !== null
      ? toNonNegativeInt(rawFallback.uniqueMissing, missingShaders.length)
      : rawFallback && rawFallback.missingCount !== undefined && rawFallback.missingCount !== null
        ? toNonNegativeInt(rawFallback.missingCount, missingShaders.length)
        : missingShaders.length;
  const overflowMissingCount = toNonNegativeInt(rawFallback && rawFallback.overflowMissingCount, 0);

  let hitRatePct;
  if (
    rawFallback &&
    rawFallback.hitRatePct !== undefined &&
    rawFallback.hitRatePct !== null &&
    Number.isFinite(Number(rawFallback.hitRatePct))
  ) {
    const clamped = Math.min(100, Math.max(0, Number(rawFallback.hitRatePct)));
    hitRatePct = Math.round(clamped * 100) / 100;
  } else {
    hitRatePct = totalLookups > 0 ? Math.round((packHits / totalLookups) * 10000) / 100 : 0;
  }

  const renderStateTelemetry = resolveRenderStateTelemetry(processor, stats);
  const renderStateStats = {
    computeDispatchCount: toNonNegativeInt(
      renderStateTelemetry && renderStateTelemetry.computeDispatchCount,
      0
    ),
    computePipelineCount: toNonNegativeInt(
      renderStateTelemetry && renderStateTelemetry.computePipelineCount,
      0
    ),
    autoLayoutFallbacks: toNonNegativeInt(
      renderStateTelemetry && renderStateTelemetry.autoLayoutFallbacks,
      0
    ),
    bindGroupKindMismatches: toNonNegativeInt(
      renderStateTelemetry && renderStateTelemetry.bindGroupKindMismatches,
      0
    ),
  };
  const renderStateDiagnostics = renderStateTelemetry && typeof extractFullRenderStateStats === 'function' ? extractFullRenderStateStats(renderStateTelemetry) : null;
  if (renderStateDiagnostics && renderStateTelemetry && typeof renderStateTelemetry.sampleTypeHintsCount === 'number') { renderStateDiagnostics.sampleTypeHintsCount = toNonNegativeInt(renderStateTelemetry.sampleTypeHintsCount, 0); if (Array.isArray(renderStateTelemetry.sampleTypeHints) && renderStateTelemetry.sampleTypeHints.length > 0) renderStateDiagnostics.sampleTypeHints = renderStateTelemetry.sampleTypeHints; }
  const pipelineDiagnostics =
    processor &&
    processor._diagnosticsTracker &&
    typeof processor._diagnosticsTracker.buildSummary === 'function'
      ? processor._diagnosticsTracker.buildSummary({ processor, renderStateTelemetry, stats })
      : null;

  let timestamp;
  if (typeof opts.timestamp === 'number' && Number.isFinite(opts.timestamp)) {
    timestamp = opts.timestamp;
  } else if (typeof opts.now === 'function') {
    const t = opts.now();
    timestamp = typeof t === 'number' && Number.isFinite(t) ? t : Date.now();
  } else {
    timestamp = Date.now();
  }

  const snapshot = {
    type: 'gpu-telemetry',
    frameStats: {
      framesPresented,
      droppedFrames,
      drawCalls,
      realPackDrawCount,
      fallbackDrawCount,
      computeDispatches,
      packetsProcessed,
    },
    fallbackStats: {
      totalLookups,
      totalResolves: totalLookups,
      packHits,
      fallbackHits,
      builtinHits,
      hitRatePct,
      uniqueMissing,
      missingCount: uniqueMissing,
      overflowMissingCount,
    },
    missingShaders,
    timestamp,
  };
  // W99: live render_state_packets.js compute/auto-layout counters (0 when not installed).
  // Omitted for a null processor so the empty snapshot shape stays unchanged.
  if (processor && typeof processor === 'object') {
    const summaryLimit =
      opts.limit !== undefined || opts.missingShaderLimit !== undefined
        ? limit
        : DEFAULT_MISSING_SUMMARY_LIMIT;
    snapshot.renderStateStats = renderStateStats;
    if (renderStateDiagnostics !== null) {
      snapshot.renderStateDiagnostics = renderStateDiagnostics;
    }
    if (pipelineDiagnostics !== null) {
      snapshot.pipelineDiagnostics = pipelineDiagnostics;
      if (pipelineDiagnostics.frame_breakdown) {
        snapshot.frame_breakdown = pipelineDiagnostics.frame_breakdown;
      }
      if (pipelineDiagnostics.pass_cmd_ms) {
        snapshot.pass_cmd_ms = pipelineDiagnostics.pass_cmd_ms;
      }
      if (pipelineDiagnostics.memory_timeline) {
        snapshot.memory_timeline = pipelineDiagnostics.memory_timeline;
      }
      if (pipelineDiagnostics.shader_quarantine) {
        snapshot.shader_quarantine = pipelineDiagnostics.shader_quarantine;
      }
      if (pipelineDiagnostics.layoutOverLimit) snapshot.layoutOverLimit = pipelineDiagnostics.layoutOverLimit;
      if (pipelineDiagnostics.shaderModuleLru) snapshot.shaderModuleLru = pipelineDiagnostics.shaderModuleLru;
    } else if (typeof buildShaderModuleLruSummary === 'function') {
      const lruSummary = buildShaderModuleLruSummary(processor);
      if (lruSummary !== null) snapshot.shaderModuleLru = lruSummary;
    }
    // W100: WebGPU device-loss / recovery counters (zeros when the processor lacks them).
    snapshot.deviceStats = resolveDeviceLossTelemetry(processor, stats);
    // W103: async pipeline compile queue counters (null when async compilation is disabled).
    snapshot.asyncPipelineStats = resolveAsyncPipelineTelemetry(processor);
    // W168: async pipeline priority & compile-latency telemetry (null when disabled).
    snapshot.asyncPipelineCompileStats = resolveAsyncPipelineCompileTelemetry(processor);
    // W179: bounded, sanitized categorized missing-shader summary (null when unavailable).
    snapshot.missingShaderSummary = resolveMissingShaderSummaryTelemetry(
      processor,
      stats,
      summaryLimit
    );
    // W167: fallback sampler synthesis telemetry counters.
    snapshot.fallbackSamplerStats = resolveFallbackSamplerTelemetry(processor, stats);
    // W121: swapchain format/blit (W112), 3D-BC texture fallback (W108), and WGSL pack mode (W109).
    snapshot.swapchainStats = resolveSwapchainTelemetry(processor, stats);
    snapshot.textureStats = resolveTextureTelemetry(processor, stats);
    snapshot.shaderPackStats = resolveShaderPackTelemetry(processor, stats);
    snapshot.oversizedWgslFallbacks = oversizedWgslFallbacks;
    snapshot.coalescedPresents = coalescedPresents;
    snapshot.redundantStateCallsSkipped = toNonNegativeInt(
      stats && stats.redundantStateCallsSkipped !== undefined
        ? stats.redundantStateCallsSkipped
        : processor && processor._redundantStateCallsSkipped,
      0
    );
    // W257: first-visible-frame readiness & sanitized GPU adapter metadata.
    snapshot.firstVisibleFrame = Boolean(stats && stats.firstVisibleFrame === true);
    snapshot.firstVisibleFrameMs =
      stats &&
      typeof stats.firstVisibleFrameMs === 'number' &&
      Number.isFinite(stats.firstVisibleFrameMs)
        ? stats.firstVisibleFrameMs
        : null;
    snapshot.blackLoadingMs =
      stats &&
      typeof stats.blackLoadingMs === 'number' &&
      Number.isFinite(stats.blackLoadingMs)
        ? stats.blackLoadingMs
        : null;
    snapshot.gpuAdapter =
      stats && stats.gpuAdapter && typeof stats.gpuAdapter === 'object'
        ? sanitizeGpuAdapterInfo(stats.gpuAdapter)
        : null;
    snapshot.hasSubgroups = Boolean(
      stats && typeof stats.hasSubgroups === 'boolean'
        ? stats.hasSubgroups
        : processor && processor._hasSubgroups === true
    );
    snapshot.subgroupMinSize = sanitizeSubgroupSize(
      stats && stats.subgroupMinSize !== undefined
        ? stats.subgroupMinSize
        : processor && processor._subgroupMinSize
    );
    snapshot.subgroupMaxSize = sanitizeSubgroupSize(
      stats && stats.subgroupMaxSize !== undefined
        ? stats.subgroupMaxSize
        : processor && processor._subgroupMaxSize
    );
    snapshot.textureViewCacheHits = toNonNegativeInt(
      stats && stats.textureViewCacheHits !== undefined
        ? stats.textureViewCacheHits
        : processor && processor._textureViewCacheHits,
      0
    );
    snapshot.textureViewCacheMisses = toNonNegativeInt(
      stats && stats.textureViewCacheMisses !== undefined
        ? stats.textureViewCacheMisses
        : processor && processor._textureViewCacheMisses,
      0
    );
    snapshot.bindGroupReuseHits = toNonNegativeInt(
      stats && stats.bindGroupReuseHits !== undefined
        ? stats.bindGroupReuseHits
        : processor && processor._bindGroupReuseHits,
      0
    );
    // #2269: Sanitized cross-GPU compute texture detiler telemetry.
    snapshot.gpuDetilerAvailable = Boolean(
      stats && typeof stats.gpuDetilerAvailable === 'boolean'
        ? stats.gpuDetilerAvailable
        : typeof processor._isGpuDetilerAvailable === 'function'
          ? processor._isGpuDetilerAvailable()
          : false
    );
    snapshot.gpuDetileDispatches = toNonNegativeInt(
      stats && stats.gpuDetileDispatches !== undefined
        ? stats.gpuDetileDispatches
        : processor && processor._gpuDetileDispatches,
      0
    );
    snapshot.gpuDetileBytes = toNonNegativeInt(
      stats && stats.gpuDetileBytes !== undefined
        ? stats.gpuDetileBytes
        : processor && processor._gpuDetileBytes,
      0
    );
    snapshot.gpuDetileFallbackCount = toNonNegativeInt(
      stats && stats.gpuDetileFallbackCount !== undefined
        ? stats.gpuDetileFallbackCount
        : processor && processor._gpuDetileFallbackCount,
      0
    );
    // W350: Surface swapchain luminance probe diagnostics directly in gpu-telemetry.
    snapshot.swapchainProbeCount = toNonNegativeInt(
      stats && stats.swapchainProbeCount !== undefined
        ? stats.swapchainProbeCount
        : processor && processor.swapchainProbeCount,
      0
    );
    snapshot.swapchainProbeInFlight = Boolean(
      stats && stats.swapchainProbeInFlight !== undefined
        ? stats.swapchainProbeInFlight
        : processor && processor.swapchainProbeInFlight
    );
    const rawProbeSupported =
      stats && stats.swapchainProbeSupported !== undefined
        ? stats.swapchainProbeSupported
        : processor && processor.swapchainProbeSupported !== undefined
          ? processor.swapchainProbeSupported
          : null;
    snapshot.swapchainProbeSupported =
      typeof rawProbeSupported === 'boolean' ? rawProbeSupported : null;
    snapshot.swapchainProbeErrorCount = toNonNegativeInt(
      stats && stats.swapchainProbeErrorCount !== undefined
        ? stats.swapchainProbeErrorCount
        : processor && processor.swapchainProbeErrorCount,
      0
    );
    snapshot.swapchainProbeTimeoutCount = toNonNegativeInt(
      stats && stats.swapchainProbeTimeoutCount !== undefined
        ? stats.swapchainProbeTimeoutCount
        : processor && processor.swapchainProbeTimeoutCount,
      0
    );
    snapshot.gpuStallWarnCount = toNonNegativeInt(
      stats && stats.gpuStallWarnCount !== undefined
        ? stats.gpuStallWarnCount
        : processor && processor.gpuStallWarnCount,
      0
    );
    const rawLastMaxLuma =
      stats && stats.lastSampledMaxLuma !== undefined
        ? stats.lastSampledMaxLuma
        : processor && processor.lastSampledMaxLuma;
    snapshot.lastSampledMaxLuma =
      typeof rawLastMaxLuma === 'number' && Number.isFinite(rawLastMaxLuma)
        ? Math.max(0, Math.min(255, Math.floor(rawLastMaxLuma)))
        : 0;
    snapshot.suppressedBlackFrames = toNonNegativeInt(
      stats && stats.suppressedBlackFrames !== undefined
        ? stats.suppressedBlackFrames
        : processor && processor.suppressedBlackFrames,
      0
    );
    // W295: Sanitized 30 FPS hot-path telemetry (W286/W285/W284/W281/W268/W267).
    const perf30Fps = resolve30FpsTelemetry(processor, stats);
    snapshot.fps30ComplianceRate = perf30Fps.fps30ComplianceRate;
    snapshot.frameJitterMs = perf30Fps.frameJitterMs;
    snapshot.longestStallMs = perf30Fps.longestStallMs;
    snapshot.vramBudgetUtilization = perf30Fps.vramBudgetUtilization;
    snapshot.bindGroupHitRate = perf30Fps.bindGroupHitRate;
    snapshot.zeroAllocDrains = perf30Fps.zeroAllocDrains;
    snapshot.reclaimedOversizedBytes = perf30Fps.reclaimedOversizedBytes;
    snapshot.pipelineCacheStats = perf30Fps.pipelineCacheStats;
    // W332: Surface W324 GpuPassTimer 30 FPS histogram & W325 GpuFrameRecorder spike state when active.
    const gpuTimer = resolveGpuTimerTelemetry(processor, stats);
    if (gpuTimer !== null) {
      snapshot.gpuTimer = gpuTimer;
    }
    const gpuTime = resolveGpuTimeStats(processor, stats);
    if (gpuTime !== null) {
      snapshot.gpuTime = gpuTime;
    }
    const prewarmStats = resolvePrewarmStats(processor, stats);
    if (prewarmStats !== null) {
      snapshot.prewarmStats = prewarmStats;
    }
    const gpuRecorder = resolveGpuRecorderTelemetry(processor, stats);
    if (gpuRecorder !== null) {
      snapshot.gpuRecorder = gpuRecorder;
    }
    if (stats && stats.gpuMemory && typeof stats.gpuMemory === 'object') {
      snapshot.gpuMemory = { ...stats.gpuMemory };
    } else if (typeof processor.getGpuMemoryStats === 'function') {
      try {
        snapshot.gpuMemory = processor.getGpuMemoryStats();
      } catch (_) {
        // Ignore memory telemetry errors.
      }
    }
    const cgStats = compileConcurrencyGateMod && typeof compileConcurrencyGateMod.extractSanitizedCompileGateStats === 'function'
      ? compileConcurrencyGateMod.extractSanitizedCompileGateStats(processor, stats)
      : null;
    if (cgStats !== null) snapshot.compileGateStats = cgStats;
  }
  return snapshot;
}

/**
 * W121: sanitized W108 3D-BC texture fallback counters from `TexturePackets.getStats()`.
 *
 * @returns {{ bc3dFallbacks: number, bc3dFallbackUploadsSkipped: number }}
 */
function resolveTextureTelemetry(processor, stats) {
  let raw = null;
  const readSource = (source) => {
    if (!source || typeof source !== 'object') {
      return null;
    }
    try {
      if (typeof source.getStats === 'function') {
        const s = source.getStats();
        if (
          s &&
          typeof s === 'object' &&
          (s.bc3dFallbacks !== undefined || s.bc3dFallbackUploadsSkipped !== undefined)
        ) {
          return s;
        }
      }
      if (
        source.stats &&
        typeof source.stats === 'object' &&
        (source.stats.bc3dFallbacks !== undefined ||
          source.stats.bc3dFallbackUploadsSkipped !== undefined)
      ) {
        return source.stats;
      }
      if (
        source.bc3dFallbacks !== undefined ||
        source.bc3dFallbackUploadsSkipped !== undefined
      ) {
        return source;
      }
    } catch (_) {
      return null;
    }
    return null;
  };

  if (stats && typeof stats === 'object') {
    raw = readSource(stats.textureStats) || readSource(stats.texturePackets);
  }
  if (!raw && processor && typeof processor === 'object') {
    const candidates = [processor.texturePackets, processor._texturePackets];
    if (typeof processor._getTexturePacketsExtension === 'function') {
      try {
        candidates.push(processor._getTexturePacketsExtension());
      } catch (_) {
        // ignore
      }
    } else if (processor.extension && typeof processor.extension === 'object') {
      let ext = processor.extension;
      while (ext) {
        candidates.push(ext);
        ext = ext.next || null;
      }
    }
    for (let i = 0; i < candidates.length; i += 1) {
      const found = readSource(candidates[i]);
      if (found) {
        raw = found;
        break;
      }
    }
  }
  if (!raw && stats && typeof stats === 'object') {
    raw = readSource(stats);
  }

  return {
    bc3dFallbacks: toNonNegativeInt(raw && raw.bc3dFallbacks, 0),
    bc3dFallbackUploadsSkipped: toNonNegativeInt(raw && raw.bc3dFallbackUploadsSkipped, 0),
  };
}

/**
 * W121 / W136 / W159: sanitized W109 WGSL pack mode, auto-threshold & ranged-fetch counters, or null when unavailable.
 *
 * @returns {{ mode: 'buffer' | 'ranged' | 'mixed', packCount: number, shaderCount: number, rangeFetches: number, cachedWgslBytes: number, rangedPackActive: boolean, rangedPackThresholdBytes: number, asyncShaderPendingCount: number, rangedShaderFetches: number, rangedShaderReady: number, rangedShaderErrors: number } | null}
 */
function resolveShaderPackTelemetry(processor, stats) {
  let raw = null;
  try {
    if (
      processor &&
      processor.wgslPackCache &&
      typeof processor.wgslPackCache.getStats === 'function'
    ) {
      raw = processor.wgslPackCache.getStats();
    } else if (stats && stats.wgslPackCache && typeof stats.wgslPackCache === 'object') {
      raw = stats.wgslPackCache;
    }
  } catch (_) {
    raw = null;
  }
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const rawMode = typeof raw.mode === 'string' ? raw.mode.trim().toLowerCase() : 'buffer';
  const mode =
    rawMode === 'ranged' || rawMode === 'mixed' || rawMode === 'buffer' ? rawMode : 'buffer';
  const rangedPackActive = mode === 'ranged' || mode === 'mixed';
  const rangedPackThresholdBytes = toNonNegativeInt(
    processor && processor._activeShaderPackStreamThresholdBytes !== undefined
      ? processor._activeShaderPackStreamThresholdBytes
      : processor && processor._shaderPackStreamThresholdBytes !== undefined
        ? processor._shaderPackStreamThresholdBytes
        : stats && stats.rangedPackThresholdBytes !== undefined
          ? stats.rangedPackThresholdBytes
          : raw.rangedPackThresholdBytes,
    DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
  );
  const asyncShaderPendingCount = toNonNegativeInt(
    processor &&
      processor._inFlightRangedShaders &&
      typeof processor._inFlightRangedShaders.size === 'number'
      ? processor._inFlightRangedShaders.size
      : stats && stats.asyncShaderPendingCount !== undefined
        ? stats.asyncShaderPendingCount
        : raw.asyncShaderPendingCount,
    0
  );
  return {
    mode,
    packCount: toNonNegativeInt(raw.packCount, 0),
    shaderCount: toNonNegativeInt(raw.shaderCount, 0),
    rangeFetches: toNonNegativeInt(raw.rangeFetches, 0),
    cachedWgslBytes: toNonNegativeInt(raw.cachedWgslBytes, 0),
    rangedPackActive,
    rangedPackThresholdBytes,
    asyncShaderPendingCount,
    deferredShaderCount: toNonNegativeInt(
      processor && processor._liveDeferredRangedShaderCount !== undefined
        ? processor._liveDeferredRangedShaderCount
        : stats && stats.deferredShaderCount !== undefined
          ? stats.deferredShaderCount
          : raw.deferredShaderCount,
      0
    ),
    rangedShaderQueuedCount: toNonNegativeInt(
      processor && Array.isArray(processor._rangedShaderCompileQueue)
        ? processor._rangedShaderCompileQueue.length
        : stats && stats.rangedShaderQueuedCount !== undefined
          ? stats.rangedShaderQueuedCount
          : raw.rangedShaderQueuedCount,
      0
    ),
    rangedShaderCompileTimeouts: toNonNegativeInt(
      processor && processor._rangedShaderCompileTimeouts !== undefined
        ? processor._rangedShaderCompileTimeouts
        : stats && stats.rangedShaderCompileTimeouts !== undefined
          ? stats.rangedShaderCompileTimeouts
          : raw.rangedShaderCompileTimeouts,
      0
    ),
    rangedShaderFetches: toNonNegativeInt(
      processor && processor._rangedShaderFetches !== undefined
        ? processor._rangedShaderFetches
        : stats && stats.rangedShaderFetches !== undefined
          ? stats.rangedShaderFetches
          : raw.rangedShaderFetches,
      0
    ),
    rangedShaderReady: toNonNegativeInt(
      processor && processor._rangedShaderReady !== undefined
        ? processor._rangedShaderReady
        : stats && stats.rangedShaderReady !== undefined
          ? stats.rangedShaderReady
          : raw.rangedShaderReady,
      0
    ),
    rangedShaderErrors: toNonNegativeInt(
      processor && processor._rangedShaderErrors !== undefined
        ? processor._rangedShaderErrors
        : stats && stats.rangedShaderErrors !== undefined
          ? stats.rangedShaderErrors
          : raw.rangedShaderErrors,
      0
    ),
    oversizedWgslFallbacks: toNonNegativeInt(
      processor && processor._oversizedWgslFallbacks !== undefined
        ? processor._oversizedWgslFallbacks
        : stats && stats.oversizedWgslFallbacks !== undefined
          ? stats.oversizedWgslFallbacks
          : raw.oversizedWgslFallbacks,
      0
    ),
  };
}

const ASYNC_PIPELINE_TELEMETRY_KEYS = Object.freeze([
  'generation',
  'maxConcurrent',
  'queued',
  'inFlight',
  'peakQueueDepth',
  'compiled',
  'failed',
  'dedupeHits',
  'syncFallbacks',
  'autoLayoutRetries',
  'discardedStale',
  'pendingAsyncPipelineSkips',
]);

/**
 * W103: sanitized AsyncPipelineCache counters, or null when the processor has no async cache.
 *
 * @returns {object | null}
 */
function resolveAsyncPipelineTelemetry(processor) {
  let raw = null;
  try {
    if (typeof processor.getAsyncPipelineStats === 'function') {
      raw = processor.getAsyncPipelineStats();
    } else if (
      processor.asyncPipelineCache &&
      typeof processor.asyncPipelineCache.getStats === 'function'
    ) {
      raw = processor.asyncPipelineCache.getStats();
    }
  } catch (_) {
    raw = null;
  }
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const out = {};
  for (let i = 0; i < ASYNC_PIPELINE_TELEMETRY_KEYS.length; i += 1) {
    const key = ASYNC_PIPELINE_TELEMETRY_KEYS[i];
    out[key] = toNonNegativeInt(raw[key], 0);
  }
  return out;
}

/**
 * W168: sanitized AsyncPipelineCache priority-queue and compile-latency telemetry,
 * or null when async pipeline compilation is disabled/unavailable.
 */
function resolveAsyncPipelineCompileTelemetry(processor) {
  if (!processor || typeof processor !== 'object') {
    return null;
  }
  let raw = null;
  const cache = processor.asyncPipelineCache || null;
  try {
    if (typeof processor.getAsyncPipelineStats === 'function') {
      raw = processor.getAsyncPipelineStats();
    } else if (cache && typeof cache.getStats === 'function') {
      raw = cache.getStats();
    }
  } catch (_) {
    raw = null;
  }
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const avgMs = toNonNegativeFinite(
    raw.avgCompileMs !== undefined ? raw.avgCompileMs : raw.avgAsyncCompileMs
  );
  const maxMs = toNonNegativeFinite(raw.maxCompileMs);
  return {
    prioritizeGraphics:
      typeof raw.prioritizeGraphics === 'boolean'
        ? raw.prioritizeGraphics
        : cache && typeof cache.prioritizeGraphics === 'boolean'
          ? cache.prioritizeGraphics
          : true,
    maxConcurrentCompiles: toNonNegativeInt(
      raw.maxConcurrentCompiles !== undefined
        ? raw.maxConcurrentCompiles
        : cache && cache.maxConcurrentCompiles !== undefined
          ? cache.maxConcurrentCompiles
          : raw.maxConcurrent,
      0
    ),
    activeCompiles: toNonNegativeInt(
      raw.activeCompiles !== undefined
        ? raw.activeCompiles
        : raw.inFlightCompiles !== undefined
          ? raw.inFlightCompiles
          : raw.inFlight,
      0
    ),
    peakConcurrentCompiles: toNonNegativeInt(
      raw.peakConcurrentCompiles !== undefined
        ? raw.peakConcurrentCompiles
        : raw.peakInFlightCompiles,
      0
    ),
    queuedCompiles: toNonNegativeInt(
      raw.queuedCompiles !== undefined ? raw.queuedCompiles : raw.queued,
      0
    ),
    failedAsyncCompiles: toNonNegativeInt(
      raw.failedAsyncCompiles !== undefined ? raw.failedAsyncCompiles : raw.failed,
      0
    ),
    avgCompileMs: avgMs !== null ? avgMs : 0,
    maxCompileMs: maxMs !== null ? maxMs : 0,
    priorityPromotions: toNonNegativeInt(raw.priorityPromotions, 0),
  };
}

/**
 * W179: sanitized, bounded categorized missing-shader summary from processor or stats.
 */
function resolveMissingShaderSummaryTelemetry(processor, stats, limit = DEFAULT_MISSING_SUMMARY_LIMIT) {
  let raw = null;
  try {
    if (processor && typeof processor.getMissingShaderSummary === 'function') {
      raw = processor.getMissingShaderSummary({ limit });
    } else if (
      processor &&
      processor.shaderFallbackRouter &&
      typeof processor.shaderFallbackRouter.getMissingShaderSummary === 'function'
    ) {
      raw = processor.shaderFallbackRouter.getMissingShaderSummary({ limit });
    } else if (stats && stats.missingShaderSummary && typeof stats.missingShaderSummary === 'object') {
      raw = stats.missingShaderSummary;
    }
  } catch (_) {
    raw = null;
  }
  return sanitizeMissingShaderSummary(raw, limit);
}

const RENDER_STATE_TELEMETRY_KEYS = Object.freeze([
  'computeDispatchCount',
  'computePipelineCount',
  'autoLayoutFallbacks',
  'bindGroupKindMismatches',
]);

function hasRenderStateTelemetryKeys(obj) {
  if (!obj || typeof obj !== 'object') {
    return false;
  }
  for (let i = 0; i < RENDER_STATE_TELEMETRY_KEYS.length; i += 1) {
    if (obj[RENDER_STATE_TELEMETRY_KEYS[i]] !== undefined) {
      return true;
    }
  }
  return false;
}

function readRenderStateTelemetry(source) {
  if (!source || typeof source !== 'object') {
    return null;
  }
  try {
    if (typeof source.getTelemetry === 'function') {
      const t = source.getTelemetry();
      if (hasRenderStateTelemetryKeys(t)) return t;
    }
    if (hasRenderStateTelemetryKeys(source.telemetry)) {
      return source.telemetry;
    }
    if (typeof source.getStats === 'function') {
      const s = source.getStats();
      if (hasRenderStateTelemetryKeys(s)) return s;
    }
  } catch (_) {
    return null;
  }
  return hasRenderStateTelemetryKeys(source) ? source : null;
}

/**
 * Locate the live render_state_packets.js telemetry (compute dispatch / compute pipeline /
 * auto-layout fallback counters) attached to a processor, or null when absent.
 *
 * @param {object | null | undefined} processor
 * @param {object | null} stats
 * @returns {object | null}
 */
function resolveRenderStateTelemetry(processor, stats) {
  if (stats && typeof stats === 'object') {
    const fromStats = readRenderStateTelemetry(stats.renderState);
    if (fromStats) return fromStats;
  }
  if (processor && typeof processor === 'object') {
    const candidates = [processor.renderStateProcessor, processor._renderStatePackets];
    if (typeof processor._getRenderStateExtension === 'function') {
      try {
        candidates.push(processor._getRenderStateExtension());
      } catch (_) {
        // ignore
      }
    }
    for (let i = 0; i < candidates.length; i += 1) {
      const t = readRenderStateTelemetry(candidates[i]);
      if (t) return t;
    }
  }
  return hasRenderStateTelemetryKeys(stats) ? stats : null;
}

function createWgpuWorkerHandler(options = {}) {
  const postMessage =
    typeof options.postMessage === 'function' ? options.postMessage : () => {};
  const injectedRingCtor =
    typeof options.GpuRingBuffer === 'function' ? options.GpuRingBuffer : null;
  const telemetryIntervalMs =
    typeof options.telemetryIntervalMs === 'number' &&
    Number.isFinite(options.telemetryIntervalMs) &&
    options.telemetryIntervalMs >= 0
      ? options.telemetryIntervalMs
      : DEFAULT_TELEMETRY_INTERVAL_MS;
  const telemetryMissingLimit =
    Number.isInteger(options.telemetryMissingLimit) && options.telemetryMissingLimit >= 0
      ? options.telemetryMissingLimit
      : DEFAULT_TELEMETRY_MISSING_LIMIT;
  const telemetryNow = typeof options.now === 'function' ? options.now : () => Date.now();
  const onFirstPresent =
    typeof options.onFirstPresent === 'function' ? options.onFirstPresent : null;
  const onFirstVisibleFrame =
    typeof options.onFirstVisibleFrame === 'function' ? options.onFirstVisibleFrame : null;
  const onValidationError =
    typeof options.onValidationError === 'function' ? options.onValidationError : null;
  let canvas = options.canvas || null;
  let processor = options.processor || null;
  let pendingGuestMemory = null;  // G66: runtime memory attached before the processor exists
  let swapchain = options.swapchain || (processor && processor.swapchain) || null;
  let attachedRing = processor && processor.ring ? processor.ring : null;
  let currentGpuAdapter =
    options.gpuAdapter && typeof options.gpuAdapter === 'object'
      ? Object.freeze(sanitizeGpuAdapterInfo(options.gpuAdapter))
      : processor && processor.gpuAdapter && typeof processor.gpuAdapter === 'object'
        ? Object.freeze(sanitizeGpuAdapterInfo(processor.gpuAdapter))
        : null;
  let preloadedInDefaultInit = false;
  let lastTelemetryEmitMs = -Infinity;
  let firstPresentNotified = false;
  let firstVisibleFrameNotified = false;
  let unbindValidationListener = null;
  let unbindFirstVisibleFrameListener = null;
  let prewarmBridge = null;
  let ownsPrewarmBridge = false;
  let boundPrewarmProcessor = null;
  let prewarmMsgRequestType = 'prewarm-task';
  const pendingPrewarmMessages = [];
  let pipelineWarm = null;

  // #2419: browser pipeline warm list (pipeline_warm_list.js). Records the pipelines this device creates
  // and prewarms the last run's list while the executor has no compiles of its own; `?pipelineWarm=0` opts out.
  function attachPipelineWarmList(device, initPayload = {}) {
    if (pipelineWarm) {
      pipelineWarm.instrumentDevice(device);
      return;
    }
    if (!pipelineWarmListMod || options.pipelineWarm === false || initPayload.pipelineWarm === false) return;
    pipelineWarm = new pipelineWarmListMod.PipelineWarmList({
      url: typeof initPayload.pipelineWarmUrl === 'string' ? initPayload.pipelineWarmUrl : null,
      exportUrl: initPayload.pipelineWarmExport === true ? '/__pg6_dump/pipeline-warm.pg6w' : null,
      isTitleBusy: () => {
        const cache = processor && processor.asyncPipelineCache;
        return Boolean(cache && ((cache._inFlight | 0) > 0 || (cache._queue && cache._queue.length > 0)));
      },
      logger: (options && options.logger) || (typeof console !== 'undefined' ? console : null),
    });
    pipelineWarm.instrumentDevice(device);
  }
  let pendingPerfProfile = options.perfProfile !== undefined ? options.perfProfile : null;
  let pendingDisplayBounds = options.displayBounds !== undefined ? options.displayBounds : null;

  function detachWorkerPrewarmBridge() {
    const prevBridge = prewarmBridge;
    const prevProc = boundPrewarmProcessor;
    prewarmBridge = null;
    boundPrewarmProcessor = null;
    if (prevProc && prevProc.prewarmBridge === prevBridge) {
      prevProc.prewarmBridge = null;
    }
    if (prevBridge && ownsPrewarmBridge && typeof prevBridge.detach === 'function') {
      try {
        prevBridge.detach();
      } catch (_) {
        // Ignore prewarm bridge detach errors.
      }
    }
    ownsPrewarmBridge = false;
  }

  function pumpWorkerPrewarmBridge() {
    if (prewarmBridge && typeof prewarmBridge.pump === 'function') {
      try {
        prewarmBridge.pump();
      } catch (_) {
        // Non-fatal: prewarm pump errors must never disrupt worker message handling.
      }
    }
  }

  function bindProcessorPrewarmBridge(targetProcessor, initPayload = null) {
    if (targetProcessor && targetProcessor === boundPrewarmProcessor && prewarmBridge) {
      return prewarmBridge;
    }
    detachWorkerPrewarmBridge();
    if (!targetProcessor || options.enablePrewarmBridge === false) {
      return null;
    }
    if (initPayload && initPayload.enablePrewarmBridge === false) {
      return null;
    }
    const injectedBridge =
      (initPayload && initPayload.prewarmBridge && typeof initPayload.prewarmBridge === 'object'
        ? initPayload.prewarmBridge
        : null) ||
      (options.prewarmBridge && typeof options.prewarmBridge === 'object'
        ? options.prewarmBridge
        : null) ||
      (targetProcessor.prewarmBridge && typeof targetProcessor.prewarmBridge === 'object'
        ? targetProcessor.prewarmBridge
        : null);
    if (injectedBridge) {
      prewarmBridge = injectedBridge;
      ownsPrewarmBridge = false;
      boundPrewarmProcessor = targetProcessor;
      targetProcessor.prewarmBridge = prewarmBridge;
    } else {
      const api = resolvePrewarmBridgeApi(
        (initPayload && (initPayload.prewarmBridgeApi || initPayload.attachPrewarmBridge)) ||
          options.prewarmBridgeApi ||
          options.attachPrewarmBridge
      );
      if (!api || typeof api.attachPrewarmBridge !== 'function') {
        return null;
      }
      if (typeof api.PREWARM_MSG_REQUEST === 'string' && api.PREWARM_MSG_REQUEST.length > 0) {
        prewarmMsgRequestType = api.PREWARM_MSG_REQUEST;
      }
      const mergedOpts = {
        ...(options.prewarmBridgeOptions && typeof options.prewarmBridgeOptions === 'object'
          ? options.prewarmBridgeOptions
          : {}),
        ...(initPayload &&
        initPayload.prewarmBridgeOptions &&
        typeof initPayload.prewarmBridgeOptions === 'object'
          ? initPayload.prewarmBridgeOptions
          : {}),
      };
      if (typeof mergedOpts.postMessage !== 'function') {
        mergedOpts.postMessage = (m) => postMessage(m);
      }
      if (
        typeof mergedOpts.isIdle !== 'function' &&
        typeof targetProcessor.isPrewarmIdle === 'function'
      ) {
        mergedOpts.isIdle = () => targetProcessor.isPrewarmIdle();
      }
      if (typeof mergedOpts.now !== 'function') {
        mergedOpts.now = telemetryNow;
      }
      if (mergedOpts.maxInFlight === undefined) {
        const activeProf =
          (initPayload && initPayload.perfProfile && typeof initPayload.perfProfile === 'object'
            ? initPayload.perfProfile
            : null) ||
          (targetProcessor && targetProcessor._perfProfile) ||
          (pendingPerfProfile && typeof pendingPerfProfile === 'object'
            ? pendingPerfProfile
            : null);
        if (
          activeProf &&
          Number.isInteger(activeProf.prewarmMaxInFlight) &&
          activeProf.prewarmMaxInFlight >= 1
        ) {
          mergedOpts.maxInFlight = activeProf.prewarmMaxInFlight;
        }
      }
      try {
        prewarmBridge = api.attachPrewarmBridge(targetProcessor, mergedOpts);
        ownsPrewarmBridge = true;
        boundPrewarmProcessor = targetProcessor;
        targetProcessor.prewarmBridge = prewarmBridge;
      } catch (_) {
        prewarmBridge = null;
        ownsPrewarmBridge = false;
        boundPrewarmProcessor = null;
        return null;
      }
    }
    if (prewarmBridge && pendingPrewarmMessages.length > 0 && typeof prewarmBridge.handleMessage === 'function') {
      const queued = pendingPrewarmMessages.splice(0, pendingPrewarmMessages.length);
      for (let i = 0; i < queued.length; i += 1) {
        prewarmBridge.handleMessage(queued[i]);
      }
    }
    return prewarmBridge;
  }

  // W100: bounded device-loss recovery state (per worker session).
  const deviceRecoveryEnabled = options.enableDeviceRecovery !== false;
  const maxDeviceRecoveries =
    Number.isInteger(options.maxDeviceRecoveries) && options.maxDeviceRecoveries >= 0
      ? options.maxDeviceRecoveries
      : MAX_DEVICE_RECOVERY_ATTEMPTS;
  const deviceRecoveryMinIntervalMs =
    typeof options.deviceRecoveryMinIntervalMs === 'number' &&
    Number.isFinite(options.deviceRecoveryMinIntervalMs) &&
    options.deviceRecoveryMinIntervalMs >= 0
      ? options.deviceRecoveryMinIntervalMs
      : DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS;
  const recoverGpuDevice =
    typeof options.recoverGpuDevice === 'function'
      ? options.recoverGpuDevice
      : (targetProcessor) => defaultRecoverGpuDevice(targetProcessor);
  let deviceRecoveryAttempts = 0;
  let deviceRecoveryInFlight = null;
  let deviceRecoveryExhaustedLogged = false;
  let lastDeviceRecoveryStartMs = -Infinity;
  let boundDeviceLossProcessor = null;

  function emitValidationError(record, totalCount) {
    const cleanRecord = {
      seq: record.seq,
      type: record.type,
      message: record.message,
      timestampMs: record.timestampMs,
    };
    const count = toNonNegativeInt(totalCount, cleanRecord.seq);
    postMessage({
      type: 'gpu-validation-error',
      error: cleanRecord,
      totalCount: count,
    });
    if (onValidationError) {
      try {
        onValidationError({ ...cleanRecord }, count);
      } catch (_) {
        // Non-fatal validation error callback failure.
      }
    }
  }

  function getActiveGpuAdapter() {
    if (processor && processor._gpuAdapter && typeof processor._gpuAdapter === 'object') {
      return processor._gpuAdapter;
    }
    if (currentGpuAdapter && typeof currentGpuAdapter === 'object') {
      return currentGpuAdapter;
    }
    return null;
  }

  function emitFirstVisibleFrame(info = {}) {
    if (firstVisibleFrameNotified) {
      return false;
    }
    firstVisibleFrameNotified = true;
    const payload = {
      type: 'first-visible-frame',
      firstVisibleFrame: true,
      firstVisibleFrameMs:
        typeof info.firstVisibleFrameMs === 'number' && Number.isFinite(info.firstVisibleFrameMs)
          ? info.firstVisibleFrameMs
          : telemetryNow(),
      firstPresentMs:
        typeof info.firstPresentMs === 'number' && Number.isFinite(info.firstPresentMs)
          ? info.firstPresentMs
          : null,
      blackLoadingMs:
        typeof info.blackLoadingMs === 'number' && Number.isFinite(info.blackLoadingMs)
          ? Math.max(0, info.blackLoadingMs)
          : 0,
      presentCount: toNonNegativeInt(info.presentCount, 0),
      realPackDrawsThisFrame: toNonNegativeInt(info.realPackDrawsThisFrame, 0),
      fallbackDrawsThisFrame: toNonNegativeInt(info.fallbackDrawsThisFrame, 0),
      drawsThisFrame: toNonNegativeInt(info.drawsThisFrame, 0),
      gpuAdapter:
        info.gpuAdapter && typeof info.gpuAdapter === 'object'
          ? sanitizeGpuAdapterInfo(info.gpuAdapter)
          : getActiveGpuAdapter(),
    };
    if (typeof info.source === 'string' && info.source.length > 0) {
      payload.source = info.source;
    }
    if (typeof info.maxLuma === 'number' && Number.isFinite(info.maxLuma)) {
      payload.maxLuma = Math.max(0, Math.min(255, Math.floor(info.maxLuma)));
    }
    if (
      typeof info.suppressedBlackFrames === 'number' &&
      Number.isFinite(info.suppressedBlackFrames)
    ) {
      payload.suppressedBlackFrames = toNonNegativeInt(info.suppressedBlackFrames, 0);
    }
    if (
      typeof info.swapchainProbeErrorCount === 'number' &&
      Number.isFinite(info.swapchainProbeErrorCount)
    ) {
      payload.swapchainProbeErrorCount = toNonNegativeInt(info.swapchainProbeErrorCount, 0);
    }
    postMessage(payload);
    if (onFirstVisibleFrame) {
      try {
        onFirstVisibleFrame(payload);
      } catch (_) {
        // Non-fatal telemetry callback error.
      }
    }
    return true;
  }

  function bindProcessorFirstVisibleFrame(targetProcessor) {
    if (unbindFirstVisibleFrameListener) {
      try {
        unbindFirstVisibleFrameListener();
      } catch (_) {
        // Ignore cleanup errors on prior processor.
      }
      unbindFirstVisibleFrameListener = null;
    }
    if (!targetProcessor) {
      return;
    }
    if (
      currentGpuAdapter &&
      !targetProcessor._gpuAdapter &&
      typeof targetProcessor.setGpuAdapter === 'function'
    ) {
      targetProcessor.setGpuAdapter(currentGpuAdapter);
    } else if (
      !currentGpuAdapter &&
      targetProcessor._gpuAdapter &&
      typeof targetProcessor._gpuAdapter === 'object'
    ) {
      currentGpuAdapter = Object.freeze(sanitizeGpuAdapterInfo(targetProcessor._gpuAdapter));
    }
    if (typeof targetProcessor.addFirstVisibleFrameListener === 'function') {
      unbindFirstVisibleFrameListener = targetProcessor.addFirstVisibleFrameListener((info) => {
        emitFirstVisibleFrame(info);
      });
    }
  }

  function bindProcessorValidationErrors(targetProcessor) {
    if (unbindValidationListener) {
      try {
        unbindValidationListener();
      } catch (_) {
        // Ignore cleanup errors on prior processor/device.
      }
      unbindValidationListener = null;
    }
    bindProcessorDeviceLoss(targetProcessor);
    bindProcessorFirstVisibleFrame(targetProcessor);
    if (!targetProcessor) {
      return;
    }
    if (
      swapchain &&
      !targetProcessor.swapchain &&
      typeof targetProcessor.attachSwapchain === 'function'
    ) {
      targetProcessor.attachSwapchain(swapchain);
    }
    if (typeof targetProcessor.addValidationErrorListener === 'function') {
      unbindValidationListener = targetProcessor.addValidationErrorListener(
        (record, totalCount) => {
          emitValidationError(record, totalCount);
        }
      );
      return;
    }
    const dev = targetProcessor.device;
    if (dev && typeof dev.addEventListener === 'function') {
      let localSeq = 0;
      const fallbackHandler = (event) => {
        const rawError =
          event && typeof event === 'object' && 'error' in event ? event.error : event;
        const type = normalizeValidationErrorType(rawError, event);
        const rawMsg =
          rawError && typeof rawError === 'object' && typeof rawError.message === 'string'
            ? rawError.message
            : event && typeof event === 'object' && typeof event.message === 'string'
              ? event.message
              : typeof rawError === 'string'
                ? rawError
                : rawError !== null && rawError !== undefined
                  ? String(rawError)
                  : '';
        const message = sanitizeValidationErrorMessage(rawMsg);
        const tsVal = telemetryNow();
        const timestampMs =
          typeof tsVal === 'number' && Number.isFinite(tsVal) ? tsVal : Date.now();
        localSeq += 1;
        emitValidationError({ seq: localSeq, type, message, timestampMs }, localSeq);
      };
      dev.addEventListener('uncapturederror', fallbackHandler);
      unbindValidationListener = () => {
        if (typeof dev.removeEventListener === 'function') {
          try {
            dev.removeEventListener('uncapturederror', fallbackHandler);
          } catch (_) {
            // Ignore removal failures.
          }
        }
      };
    }
  }

  if (processor) {
    bindProcessorValidationErrors(processor);
    bindProcessorPrewarmBridge(processor);
  }

  function notifyHandlerFirstPresent(info) {
    if (firstPresentNotified) {
      return false;
    }
    firstPresentNotified = true;
    if (onFirstPresent) {
      try {
        onFirstPresent(info);
      } catch (_) {
        // Non-fatal telemetry callback error.
      }
    }
    return true;
  }

  function emitTelemetry(overrideOptions = {}) {
    const ts = telemetryNow();
    const snap = buildGpuTelemetrySnapshot(processor, {
      limit:
        overrideOptions.limit !== undefined ? overrideOptions.limit : telemetryMissingLimit,
      timestamp: ts,
    });
    if (overrideOptions.id !== undefined) {
      snap.id = overrideOptions.id;
    }
    postMessage(snap);
    return snap;
  }

  function maybeEmitFrameTelemetry(prevFrameCount, nextFrameCount) {
    if (nextFrameCount <= prevFrameCount) {
      return false;
    }
    const nowMs = telemetryNow();
    const reachedFirstFrame = prevFrameCount === 0 && nextFrameCount >= 1;
    const isFrameOne = nextFrameCount === 1;
    const throttleElapsed =
      lastTelemetryEmitMs === -Infinity || nowMs - lastTelemetryEmitMs >= telemetryIntervalMs;

    if (reachedFirstFrame || isFrameOne || throttleElapsed) {
      lastTelemetryEmitMs = nowMs;
      emitTelemetry();
      return true;
    }
    return false;
  }

  function deriveInterstageReflectionUrl(packUrl) {
    if (typeof packUrl !== 'string') {
      return null;
    }
    const trimmed = packUrl.trim();
    if (trimmed.length === 0) {
      return null;
    }
    const hashIdx = trimmed.indexOf('#');
    const beforeHash = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
    const hashSuffix = hashIdx >= 0 ? trimmed.slice(hashIdx) : '';
    const queryIdx = beforeHash.indexOf('?');
    const basePath = queryIdx >= 0 ? beforeHash.slice(0, queryIdx) : beforeHash;
    const querySuffix = queryIdx >= 0 ? beforeHash.slice(queryIdx) : '';
    if (basePath.length === 0) {
      return null;
    }
    if (basePath.toLowerCase().endsWith('.interstage.json')) {
      return `${basePath}${querySuffix}${hashSuffix}`;
    }
    return `${basePath}.interstage.json${querySuffix}${hashSuffix}`;
  }

  async function preloadBootShaderAssets(targetProcessor, initPayload = {}) {
    const summary = {
      shaderPackLoaded: false,
      shaderPackShaders: 0,
      reflectionLoaded: false,
      reflectionShaders: 0,
      interstageReflectionLoaded: false,
      interstageReflectionStages: 0,
    };
    if (!targetProcessor || !initPayload || typeof initPayload !== 'object') {
      return summary;
    }

    const activeFetch =
      typeof initPayload.fetch === 'function'
        ? initPayload.fetch
        : typeof options.fetch === 'function'
          ? options.fetch
          : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
            ? globalThis.fetch
            : null;

    const shaderPackUrl =
      typeof initPayload.shaderPackUrl === 'string' && initPayload.shaderPackUrl.trim().length > 0
        ? initPayload.shaderPackUrl.trim()
        : null;
    const rawSubgroupsPackUrl =
      initPayload.wgslSubgroupsPackUrl ??
      initPayload.subgroupsPackUrl ??
      initPayload.subgroupsShaderPackUrl ??
      options.wgslSubgroupsPackUrl ??
      options.subgroupsPackUrl ??
      options.subgroupsShaderPackUrl ??
      null;
    const wgslSubgroupsPackUrl =
      typeof rawSubgroupsPackUrl === 'string' && rawSubgroupsPackUrl.trim().length > 0
        ? rawSubgroupsPackUrl.trim()
        : null;
    const preferSubgroups =
      initPayload.preferSubgroups !== undefined
        ? initPayload.preferSubgroups !== false
        : options.preferSubgroups !== false;
    const processorHasSubgroups = Boolean(
      targetProcessor && targetProcessor._hasSubgroups === true
    );
    const shouldTrySubgroupsPack = Boolean(
      processorHasSubgroups && preferSubgroups && wgslSubgroupsPackUrl
    );
    const effectivePackUrl = shaderPackUrl || (shouldTrySubgroupsPack ? wgslSubgroupsPackUrl : null);
    const processorThresholdFallback =
      targetProcessor &&
      typeof targetProcessor._shaderPackStreamThresholdBytes === 'number'
        ? { streamThresholdBytes: targetProcessor._shaderPackStreamThresholdBytes }
        : null;
    const streamThresholdBytes = resolveShaderPackStreamThresholdBytes(
      initPayload,
      options,
      processorThresholdFallback
    );
    const initialRangeBytes =
      initPayload.initialRangeBytes !== undefined
        ? initPayload.initialRangeBytes
        : options.initialRangeBytes;
    const maxCachedWgslBytes =
      initPayload.maxCachedWgslBytes !== undefined
        ? initPayload.maxCachedWgslBytes
        : options.maxCachedWgslBytes;
    const fetchInit =
      initPayload.fetchInit !== undefined ? initPayload.fetchInit : options.fetchInit;
    const reflectionManifestUrl =
      typeof initPayload.reflectionManifestUrl === 'string' &&
      initPayload.reflectionManifestUrl.trim().length > 0
        ? initPayload.reflectionManifestUrl.trim()
        : null;
    const explicitInterstageUrl =
      typeof initPayload.interstageReflectionUrl === 'string' &&
      initPayload.interstageReflectionUrl.trim().length > 0
        ? initPayload.interstageReflectionUrl.trim()
        : typeof options.interstageReflectionUrl === 'string' &&
            options.interstageReflectionUrl.trim().length > 0
          ? options.interstageReflectionUrl.trim()
          : null;
    const interstageReflectionUrl =
      initPayload.interstageReflectionUrl === false
        ? null
        : explicitInterstageUrl ||
          (effectivePackUrl ? deriveInterstageReflectionUrl(effectivePackUrl) : null);

    const tasks = [];

    if (effectivePackUrl && activeFetch) {
      tasks.push(
        (async () => {
          try {
            if (targetProcessor && typeof targetProcessor === 'object') {
              targetProcessor._activeShaderPackStreamThresholdBytes = streamThresholdBytes;
            }
            const hasLoadPackUrl = Boolean(
              targetProcessor.wgslPackCache &&
                typeof targetProcessor.wgslPackCache.loadPackUrl === 'function'
            );
            if (hasLoadPackUrl) {
              const loadOpts = {
                fetch: activeFetch,
                packName: effectivePackUrl,
                streamThresholdBytes,
                hasSubgroups: processorHasSubgroups,
                preferSubgroups,
              };
              if (wgslSubgroupsPackUrl) {
                loadOpts.subgroupsPackUrl = wgslSubgroupsPackUrl;
              }
              if (
                Number.isInteger(initialRangeBytes) &&
                initialRangeBytes >= WGPK_HEADER_BYTES
              ) {
                loadOpts.initialRangeBytes = initialRangeBytes;
              }
              if (Number.isInteger(maxCachedWgslBytes) && maxCachedWgslBytes >= 0) {
                loadOpts.maxCachedWgslBytes = maxCachedWgslBytes;
              }
              if (fetchInit !== undefined) {
                loadOpts.fetchInit = fetchInit;
              }
              await targetProcessor.wgslPackCache.loadPackUrl(effectivePackUrl, loadOpts);
              if (
                targetProcessor.shaderFallbackRouter &&
                targetProcessor.shaderFallbackRouter._packLoader == null &&
                typeof targetProcessor.shaderFallbackRouter.setPackLoader === 'function'
              ) {
                targetProcessor.shaderFallbackRouter.setPackLoader(targetProcessor.wgslPackCache);
              }
            } else {
              const candidateUrls =
                shouldTrySubgroupsPack &&
                shaderPackUrl &&
                wgslSubgroupsPackUrl !== shaderPackUrl
                  ? [wgslSubgroupsPackUrl, shaderPackUrl]
                  : [effectivePackUrl];
              let loaded = false;
              let lastErr = null;
              for (let c = 0; c < candidateUrls.length && !loaded; c += 1) {
                const candidateUrl = candidateUrls[c];
                try {
                  if (typeof targetProcessor.loadShaderPackUrl === 'function') {
                    await targetProcessor.loadShaderPackUrl(candidateUrl, {
                      fetch: activeFetch,
                      packName: candidateUrl,
                      streamThresholdBytes,
                      initialRangeBytes,
                      maxCachedWgslBytes,
                      fetchInit,
                    });
                    loaded = true;
                  } else {
                    const resp = await activeFetch(candidateUrl);
                    if (!resp || !resp.ok || typeof resp.arrayBuffer !== 'function') {
                      throw new Error(`HTTP ${resp ? resp.status : 'unknown'}`);
                    }
                    const buffer = await resp.arrayBuffer();
                    if (typeof targetProcessor.loadWgslPack === 'function') {
                      targetProcessor.loadWgslPack(buffer, candidateUrl);
                    } else if (targetProcessor.wgslPackCache) {
                      loadWgslPackIntoCache(targetProcessor.wgslPackCache, buffer, candidateUrl);
                    }
                    loaded = true;
                  }
                  if (loaded && targetProcessor && typeof targetProcessor === 'object') {
                    targetProcessor._activeShaderPackVariant =
                      shouldTrySubgroupsPack && candidateUrl === wgslSubgroupsPackUrl
                        ? 'subgroups'
                        : 'workgroup-lds';
                  }
                } catch (candidateErr) {
                  lastErr = candidateErr;
                }
              }
              if (!loaded && lastErr) {
                throw lastErr;
              }
            }
            summary.shaderPackLoaded = true;
            if (
              targetProcessor.wgslPackCache &&
              typeof targetProcessor.wgslPackCache.getStats === 'function'
            ) {
              const packStats = targetProcessor.wgslPackCache.getStats();
              summary.shaderPackShaders = packStats ? packStats.shaderCount || 0 : 0;
            }
          } catch (err) {
            // Non-fatal: worker init must never abort if shader pack fetch/parse fails.
            if (typeof targetProcessor._logDiagnostic === 'function') {
              targetProcessor._logDiagnostic(
                'warn',
                `[wgpu_worker] shader pack preload failed: ${sanitizeGpuErrorDetail(err)}`
              );
            }
          }
        })()
      );
    }

    if (reflectionManifestUrl && activeFetch) {
      tasks.push(
        (async () => {
          try {
            const resp = await activeFetch(reflectionManifestUrl);
            if (!resp || !resp.ok) {
              return;
            }
            const manifestData =
              typeof resp.text === 'function'
                ? await resp.text()
                : typeof resp.json === 'function'
                  ? await resp.json()
                  : null;
            if (
              manifestData !== null &&
              typeof targetProcessor.loadReflectionManifest === 'function'
            ) {
              targetProcessor.loadReflectionManifest(manifestData);
              summary.reflectionLoaded = true;
              if (typeof targetProcessor.getStats === 'function') {
                const pStats = targetProcessor.getStats();
                summary.reflectionShaders = pStats ? pStats.reflectionShaderCount || 0 : 0;
              }
            }
          } catch (_) {
            // Non-fatal: worker init must never abort if reflection manifest fetch/parse fails.
          }
        })()
      );
    }

    if (
      interstageReflectionUrl &&
      interstageReflectionUrl !== reflectionManifestUrl &&
      activeFetch
    ) {
      tasks.push(
        (async () => {
          try {
            const resp =
              fetchInit !== undefined
                ? await activeFetch(interstageReflectionUrl, fetchInit)
                : await activeFetch(interstageReflectionUrl);
            if (!resp || !resp.ok) {
              return;
            }
            const sidecarData =
              typeof resp.text === 'function'
                ? await resp.text()
                : typeof resp.json === 'function'
                  ? await resp.json()
                  : null;
            if (sidecarData === null) {
              return;
            }
            let parsedSidecar = null;
            if (typeof targetProcessor.loadStageReflection === 'function') {
              parsedSidecar = targetProcessor.loadStageReflection(sidecarData);
            } else if (typeof targetProcessor.loadReflectionManifest === 'function') {
              parsedSidecar = targetProcessor.loadReflectionManifest(sidecarData);
            } else if (
              targetProcessor.reflectionRegistry &&
              typeof targetProcessor.reflectionRegistry.loadStageReflection === 'function'
            ) {
              parsedSidecar = targetProcessor.reflectionRegistry.loadStageReflection(sidecarData);
              if (typeof targetProcessor._syncPipelineCacheReflectionRegistry === 'function') {
                targetProcessor._syncPipelineCacheReflectionRegistry();
              }
            }
            if (parsedSidecar !== null) {
              summary.interstageReflectionLoaded = true;
              summary.reflectionLoaded = true;
              summary.interstageReflectionStages =
                parsedSidecar && parsedSidecar.stages instanceof Map
                  ? parsedSidecar.stages.size
                  : 0;
              if (typeof targetProcessor.getStats === 'function') {
                const pStats = targetProcessor.getStats();
                summary.reflectionShaders = pStats ? pStats.reflectionShaderCount || 0 : 0;
              }
            }
          } catch (_) {
            // Non-fatal: interstage sidecar is best-effort (404 / network / parse errors never abort init).
          }
        })()
      );
    }

    if (tasks.length > 0) {
      await Promise.all(tasks);
    }
    if (
      summary.shaderPackShaders >= 1000 &&
      summary.interstageReflectionLoaded &&
      summary.interstageReflectionStages === 0
    ) {
      summary.shaderPackStaleWarning =
        `Loaded shader pack (${summary.shaderPackShaders} shaders) has 0 FSSM inter-stage reflection stages; ` +
        'pack/reflect.json predates #2077/#2085 (UI/calibration blits may not render). Rebuild/overlay the pack and .reflect.json.';
      if (typeof targetProcessor._logDiagnostic === 'function') {
        targetProcessor._logDiagnostic('warn', `[wgpu_worker] ${summary.shaderPackStaleWarning}`);
      }
    }
    return summary;
  }

  /**
   * Install the packet ABI v2 render-state + texture packet extensions on `targetProcessor`.
   * Also used after W100 device recovery, since extensions own device-bound objects.
   *
   * @returns {boolean} True when installation did not throw.
   */
  function installPacketExtensions(targetProcessor) {
    try {
      let renderStateApi =
        typeof globalThis !== 'undefined' && globalThis.PlayGta6RenderState
          ? globalThis.PlayGta6RenderState
          : null;
      if (!renderStateApi && typeof importScripts === 'function') {
        importScripts('./bind_group_v2_fastpath.js', './sample_type_hints.js');
        importScripts('./render_state_packets.js');
        renderStateApi =
          typeof globalThis !== 'undefined' && globalThis.PlayGta6RenderState
            ? globalThis.PlayGta6RenderState
            : null;
      } else if (!renderStateApi && typeof require === 'function') {
        renderStateApi = require('./render_state_packets.js');
      }
      if (renderStateApi && typeof renderStateApi.installRenderStatePackets === 'function') {
        renderStateApi.installRenderStatePackets(targetProcessor);
      }
      let texturePacketsApi =
        typeof globalThis !== 'undefined' && globalThis.PlayGta6TexturePackets
          ? globalThis.PlayGta6TexturePackets
          : null;
      if (!texturePacketsApi && typeof importScripts === 'function') {
        importScripts('./texture_packets.js');
        texturePacketsApi =
          typeof globalThis !== 'undefined' && globalThis.PlayGta6TexturePackets
            ? globalThis.PlayGta6TexturePackets
            : null;
      } else if (!texturePacketsApi && typeof require === 'function') {
        texturePacketsApi = require('./texture_packets.js');
      }
      if (texturePacketsApi && typeof texturePacketsApi.installTexturePackets === 'function') {
        texturePacketsApi.installTexturePackets(targetProcessor, {
          promote1DTo2D: targetProcessor._promote1DTo2D,
          maxWriteChunkBytes: targetProcessor._stagingHelper &&
            ['low', 'low-ram', '16gb'].includes(targetProcessor._stagingHelper.memoryProfile)
            ? targetProcessor._stagingHelper.maxDirectWriteTextureChunkBytes : undefined,
        });
      }
      return true;
    } catch (err) {
      postMessage({ error: `packet ABI v2 unavailable: ${String(err)}` });
      return false;
    }
  }

  /**
   * W100 default device re-acquisition: re-request adapter + device with the same feature /
   * limit negotiation as init and re-acquire the OffscreenCanvas `webgpu` context.
   *
   * @returns {Promise<{ device: GPUDevice, ctx: GPUCanvasContext | null, format: string }>}
   */
  async function defaultRecoverGpuDevice(targetProcessor) {
    return recoverGpuDeviceWithAdapter(targetProcessor, { canvas });
  }

  /**
   * W100: one async recovery attempt. Never rejects; always leaves recovery mode.
   */
  async function runDeviceRecovery(targetProcessor, attempt) {
    // Synchronous before the first await so submissions are dropped immediately.
    targetProcessor.beginDeviceRecovery();
    let ok = false;
    let acquiredDevice = null;
    try {
      const acquired = await recoverGpuDevice(targetProcessor, { canvas, attempt });
      if (!acquired || !acquired.device) {
        throw new Error('device recovery returned no device');
      }
      acquiredDevice = acquired.device;
      if (pipelineWarm) pipelineWarm.instrumentDevice(acquiredDevice);
      if (targetProcessor !== processor || targetProcessor.destroyed) {
        throw new Error('processor replaced or destroyed during recovery');
      }
      if (acquired.gpuAdapter && typeof acquired.gpuAdapter === 'object') {
        currentGpuAdapter = Object.freeze(sanitizeGpuAdapterInfo(acquired.gpuAdapter));
        if (typeof targetProcessor.setGpuAdapter === 'function') {
          targetProcessor.setGpuAdapter(currentGpuAdapter);
        }
      }
      targetProcessor.rebindDevice(acquired.device, acquired.ctx, {
        format: acquired.format,
        alphaMode: targetProcessor._alphaMode || 'opaque',
        adapter: acquired.adapter,
        enabledFeatures: acquired.enabledFeatures,
        hasSubgroups: acquired.hasSubgroups,
        subgroupMinSize: acquired.subgroupMinSize,
        subgroupMaxSize: acquired.subgroupMaxSize,
      });
      installPacketExtensions(targetProcessor);
      await ensureRtBvhPreludeLoaded();
      // W104/W105: recreate live pre-loss guest resources on the new device in async chunks so
      // Chrome's GPU IPC drains cleanly without stalling the worker.
      let replaySummary = null;
      if (typeof targetProcessor.replayRecordedResourcesAsync === 'function') {
        try {
          replaySummary = await targetProcessor.replayRecordedResourcesAsync();
        } catch (replayErr) {
          targetProcessor._logDiagnostic(
            'warn',
            `[wgpu_worker] GPU resource replay failed: ${sanitizeGpuErrorDetail(replayErr)}`
          );
        }
      } else if (typeof targetProcessor.replayRecordedResources === 'function') {
        try {
          replaySummary = targetProcessor.replayRecordedResources();
        } catch (replayErr) {
          targetProcessor._logDiagnostic(
            'warn',
            `[wgpu_worker] GPU resource replay failed: ${sanitizeGpuErrorDetail(replayErr)}`
          );
        }
      }
      bindProcessorValidationErrors(targetProcessor);
      ok = true;
      const replayedRes = replaySummary ? toNonNegativeInt(replaySummary.replayedResources, 0) : 0;
      const replayedWrites = replaySummary
        ? toNonNegativeInt(replaySummary.replayedBufferWrites, 0)
        : 0;
      const failedRes = replaySummary ? toNonNegativeInt(replaySummary.failedResources, 0) : 0;
      targetProcessor._logDiagnostic(
        'warn',
        `[wgpu_worker] WebGPU device recovered (attempt ${attempt}/${maxDeviceRecoveries}, replayed=${replayedRes}, bufferWrites=${replayedWrites}${failedRes > 0 ? `, failed=${failedRes}` : ''})`
      );
    } catch (err) {
      if (acquiredDevice && acquiredDevice !== targetProcessor.device) {
        try {
          if (typeof acquiredDevice.destroy === 'function') {
            acquiredDevice.destroy();
          }
        } catch (_) {
          // Ignore cleanup failure of an unused device.
        }
      }
      if (typeof targetProcessor._logDiagnostic === 'function') {
        targetProcessor._logDiagnostic(
          'error',
          `[wgpu_worker] WebGPU device recovery failed (attempt ${attempt}/${maxDeviceRecoveries}): ${sanitizeGpuErrorDetail(err)}`
        );
      }
    } finally {
      try {
        targetProcessor.endDeviceRecovery(ok);
      } catch (_) {
        // Never let bookkeeping escape.
      }
      try {
        if (targetProcessor === processor) {
          emitTelemetry();
        }
      } catch (_) {
        // Telemetry is best-effort.
      }
    }
    return ok;
  }

  /**
   * W100: device-loss listener. Re-entrancy guarded, rate limited (min interval between
   * attempts) and bounded (`maxDeviceRecoveries` attempts per worker session).
   */
  function handleProcessorDeviceLost(targetProcessor) {
    if (!deviceRecoveryEnabled || targetProcessor !== processor || deviceRecoveryInFlight) {
      return;
    }
    if (deviceRecoveryAttempts >= maxDeviceRecoveries) {
      if (!deviceRecoveryExhaustedLogged) {
        deviceRecoveryExhaustedLogged = true;
        targetProcessor._logDiagnostic(
          'error',
          `[wgpu_worker] WebGPU device recovery budget exhausted (${maxDeviceRecoveries} attempts); rendering stays disabled`
        );
      }
      return;
    }
    const nowVal = telemetryNow();
    const now = typeof nowVal === 'number' && Number.isFinite(nowVal) ? nowVal : Date.now();
    if (now - lastDeviceRecoveryStartMs < deviceRecoveryMinIntervalMs) {
      return;
    }
    lastDeviceRecoveryStartMs = now;
    deviceRecoveryAttempts += 1;
    const pending = runDeviceRecovery(targetProcessor, deviceRecoveryAttempts);
    deviceRecoveryInFlight = pending;
    pending.then(
      () => {
        if (deviceRecoveryInFlight === pending) {
          deviceRecoveryInFlight = null;
        }
      },
      () => {
        if (deviceRecoveryInFlight === pending) {
          deviceRecoveryInFlight = null;
        }
      }
    );
  }

  function bindProcessorDeviceLoss(targetProcessor) {
    if (boundDeviceLossProcessor && boundDeviceLossProcessor !== targetProcessor) {
      try {
        boundDeviceLossProcessor.setDeviceLossListener(null);
      } catch (_) {
        // Ignore cleanup errors on prior processor.
      }
    }
    boundDeviceLossProcessor = null;
    if (!targetProcessor || typeof targetProcessor.setDeviceLossListener !== 'function') {
      return;
    }
    targetProcessor.setDeviceLossListener(() => {
      handleProcessorDeviceLost(targetProcessor);
    });
    boundDeviceLossProcessor = targetProcessor;
  }

  async function defaultInitGpu(offscreen, width, height, initPayload = {}) {
    const rtPreludePromise = ensureRtBvhPreludeLoaded();
    canvas = offscreen;
    canvas.width = width;
    canvas.height = height;

    if (typeof navigator === 'undefined' || !navigator.gpu) {
      postMessage({ error: 'navigator.gpu unavailable in worker' });
      return null;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      postMessage({ error: 'no WebGPU adapter available' });
      return null;
    }
    const gpuAdapter = Object.freeze(await extractSanitizedGpuAdapter(adapter));
    currentGpuAdapter = gpuAdapter;
    if (adapter.info && typeof adapter.info === 'object') {
      const desc = [adapter.info.vendor, adapter.info.architecture, adapter.info.description]
        .filter((s) => typeof s === 'string' && s.length > 0)
        .join(' / ');
      const adapterLogger =
        (options && options.logger) || (typeof console !== 'undefined' ? console : null);
      if (desc && adapterLogger && typeof adapterLogger.info === 'function') {
        adapterLogger.info(`[wgpu_worker] WebGPU adapter: ${sanitizeGpuErrorDetail(desc)}`);
      }
    }

    const {
      device,
      enabledFeatures,
      hasSubgroups,
      subgroupMinSize,
      subgroupMaxSize,
    } = await requestNegotiatedDevice(adapter);
    attachPipelineWarmList(device, initPayload);
    const format = navigator.gpu.getPreferredCanvasFormat();
    const ctx = canvas.getContext('webgpu');

    const enableSwapchain =
      initPayload.enableSwapchain !== undefined
        ? initPayload.enableSwapchain !== false
        : options.enableSwapchain !== false;
    const injectedSwapchain =
      initPayload.swapchain && typeof initPayload.swapchain === 'object'
        ? initPayload.swapchain
        : options.swapchain && typeof options.swapchain === 'object'
          ? options.swapchain
          : null;

    const wantCopySrcForProbe =
      initPayload.requireNonBlackFrame !== false &&
      initPayload.requireNonBlackPixels !== false &&
      options.requireNonBlackFrame !== false &&
      options.requireNonBlackPixels !== false;

    const resolvedInitPerfProfile =
      initPayload.perfProfile !== undefined
        ? initPayload.perfProfile
        : pendingPerfProfile !== null
          ? pendingPerfProfile
          : options.perfProfile !== undefined
            ? options.perfProfile
            : null;
    const resolvedInitDisplayBounds =
      initPayload.displayBounds !== undefined
        ? initPayload.displayBounds
        : pendingDisplayBounds !== null
          ? pendingDisplayBounds
          : initPayload.swapchainOptions && initPayload.swapchainOptions.displayBounds !== undefined
            ? initPayload.swapchainOptions.displayBounds
            : resolvedInitPerfProfile &&
                typeof resolvedInitPerfProfile === 'object' &&
                resolvedInitPerfProfile.displayNativeBounds
              ? resolvedInitPerfProfile.displayNativeBounds
              : options.displayBounds !== undefined
                ? options.displayBounds
                : null;

    let activeSwapchain = null;
    let ownsSwapchain = false;
    if (injectedSwapchain) {
      activeSwapchain = injectedSwapchain;
      if (
        resolvedInitDisplayBounds !== null &&
        typeof activeSwapchain.setDisplayBounds === 'function'
      ) {
        try {
          activeSwapchain.setDisplayBounds(resolvedInitDisplayBounds);
        } catch (_) {
          // Ignore best-effort displayBounds application on injected swapchain.
        }
      }
      if (
        !activeSwapchain.isConfigured &&
        typeof activeSwapchain.configure === 'function'
      ) {
        configureSwapchainWithCopySrc(activeSwapchain, {
          width,
          height,
          devicePixelRatio: initPayload.devicePixelRatio || 1,
          format,
        });
      } else if (
        wantCopySrcForProbe &&
        activeSwapchain.hasCopySrcUsage === false &&
        typeof activeSwapchain.ensureCopySrcUsage === 'function'
      ) {
        try {
          activeSwapchain.ensureCopySrcUsage();
        } catch (_) {
          // Ignore best-effort COPY_SRC enablement on injected swapchain.
        }
      }
    } else if (enableSwapchain) {
      const injectedSwapchainCtor =
        initPayload.WgpuSwapchain !== undefined
          ? initPayload.WgpuSwapchain
          : options.WgpuSwapchain;
      const SwapchainCtor =
        injectedSwapchainCtor === null || injectedSwapchainCtor === false
          ? null
          : resolveSubsystemCtor(
              injectedSwapchainCtor,
              'PlayGta6WgpuSwapchain',
              'WgpuSwapchain',
              './wgpu_swapchain.js'
            );
      if (SwapchainCtor) {
        try {
          const swapOpts = {
            ...(options.swapchainOptions || {}),
            ...(initPayload.swapchainOptions || {}),
            ...(resolvedInitDisplayBounds !== null &&
            !(initPayload.swapchainOptions && initPayload.swapchainOptions.displayBounds !== undefined) &&
            !(options.swapchainOptions && options.swapchainOptions.displayBounds !== undefined)
              ? { displayBounds: resolvedInitDisplayBounds }
              : {}),
            canvas,
            device,
            context: ctx,
            format,
            enableDepth:
              initPayload.enableDepth !== undefined
                ? Boolean(initPayload.enableDepth)
                : options.enableDepth !== undefined
                  ? Boolean(options.enableDepth)
                  : false,
            preserveCopySrcUntilVisible: wantCopySrcForProbe,
            now: telemetryNow,
          };
          activeSwapchain = new SwapchainCtor(swapOpts);
          const swapConfigureOpts = {
            width,
            height,
            devicePixelRatio: initPayload.devicePixelRatio || 1,
          };
          if (
            swapOpts.usage !== undefined ||
            !wantCopySrcForProbe ||
            activeSwapchain._preserveCopySrcUntilVisible === true
          ) {
            activeSwapchain.configure(swapConfigureOpts);
          } else {
            configureSwapchainWithCopySrc(activeSwapchain, swapConfigureOpts);
          }
          ownsSwapchain = true;
        } catch (_) {
          if (activeSwapchain && typeof activeSwapchain.destroy === 'function') {
            try {
              activeSwapchain.destroy();
            } catch (_destroyErr) {
              // Ignore teardown error on fallback.
            }
          }
          activeSwapchain = null;
          ownsSwapchain = false;
        }
      }
    }

    const resolvedAlphaMode = normalizeSwapchainAlphaMode(
      initPayload.alphaMode ??
        options.alphaMode ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.alphaMode) ??
        (options.swapchainOptions && options.swapchainOptions.alphaMode)
    );
    if (!activeSwapchain) {
      configureCanvasContextWithCopySrc(ctx, {
        device,
        format,
        alphaMode: resolvedAlphaMode,
      });
    }
    swapchain = activeSwapchain;

    await rtPreludePromise;

    const resolvedCanvasFormat =
      activeSwapchain &&
      typeof activeSwapchain.format === 'string' &&
      activeSwapchain.format.length > 0
        ? activeSwapchain.format
        : format;

    processor = new WgpuCommandProcessor(device, ctx, {
      format: resolvedCanvasFormat,
      alphaMode: resolvedAlphaMode,
      hdrMode:
        initPayload.hdrMode ??
        initPayload.swapchainHdrMode ??
        options.hdrMode ??
        options.swapchainHdrMode ??
        'sdr-tonemap',
      directSrgbView:
        initPayload.directSrgbView ??
        options.directSrgbView ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.directSrgbView) ??
        (options.swapchainOptions && options.swapchainOptions.directSrgbView),
      toneMapMode:
        initPayload.toneMapMode ??
        options.toneMapMode ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.toneMapMode) ??
        (options.swapchainOptions && options.swapchainOptions.toneMapMode),
      exposure:
        initPayload.exposure ??
        options.exposure ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.exposure) ??
        (options.swapchainOptions && options.swapchainOptions.exposure),
      applySrgbEncode:
        initPayload.applySrgbEncode ??
        options.applySrgbEncode ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.applySrgbEncode) ??
        (options.swapchainOptions && options.swapchainOptions.applySrgbEncode),
      rgb10a2Transfer:
        initPayload.rgb10a2Transfer ??
        options.rgb10a2Transfer ??
        (initPayload.swapchainOptions && initPayload.swapchainOptions.rgb10a2Transfer) ??
        (options.swapchainOptions && options.swapchainOptions.rgb10a2Transfer),
      width,
      height,
      now: telemetryNow,
      gpuAdapter,
      adapter,
      enabledFeatures,
      hasSubgroups,
      subgroupMinSize,
      subgroupMaxSize,
      preferDrainInto:
        initPayload.preferDrainInto !== undefined
          ? initPayload.preferDrainInto
          : options.preferDrainInto,
      drawExecutor: initPayload.drawExecutor ?? options.drawExecutor,
      enableDrawExecutor: initPayload.enableDrawExecutor ?? options.enableDrawExecutor,
      DrawExecutor:
        initPayload.DrawExecutor !== undefined
          ? initPayload.DrawExecutor
          : options.DrawExecutor,
      drawExecutorOptions:
        initPayload.drawExecutorOptions ?? options.drawExecutorOptions,
      reuseDrawResult:
        initPayload.reuseDrawResult !== undefined
          ? initPayload.reuseDrawResult
          : options.reuseDrawResult,
      resourceTable: initPayload.resourceTable ?? options.resourceTable,
      memoryProfile: initPayload.memoryProfile ?? options.memoryProfile,
      oversizedRtReclaimIdleFrames:
        initPayload.oversizedRtReclaimIdleFrames ?? options.oversizedRtReclaimIdleFrames,
      oversizedRtReclaimIntervalFrames:
        initPayload.oversizedRtReclaimIntervalFrames ??
        options.oversizedRtReclaimIntervalFrames,
      swapchain: activeSwapchain,
      ownsSwapchain,
      logger: options.logger,
      captureValidationErrors: true,
      maxValidationErrorHistory:
        initPayload.maxValidationErrorHistory ?? options.maxValidationErrorHistory,
      maxValidationErrorPosts:
        initPayload.maxValidationErrorPosts ?? options.maxValidationErrorPosts,
      defaultFallbackProfile:
        initPayload.defaultFallbackProfile ?? options.defaultFallbackProfile,
      GpuRingBuffer: injectedRingCtor,
      stagingPool: options.stagingPool,
      uniformRing: options.uniformRing,
      passTimer: options.passTimer ?? options.gpuTimer,
      gpuTimer: options.gpuTimer,
      passTimerOptions: initPayload.passTimerOptions ?? options.passTimerOptions ?? initPayload.gpuTimerOptions ?? options.gpuTimerOptions,
      gpuRecorder: initPayload.gpuRecorder ?? options.gpuRecorder,
      GpuFrameRecorder:
        initPayload.GpuFrameRecorder !== undefined
          ? initPayload.GpuFrameRecorder
          : options.GpuFrameRecorder,
      gpuRecorderOptions: initPayload.gpuRecorderOptions ?? options.gpuRecorderOptions,
      enableGpuDetiler:
        initPayload.enableGpuDetiler !== undefined
          ? initPayload.enableGpuDetiler
          : options.enableGpuDetiler,
      gpuDetilerEnabled:
        initPayload.gpuDetilerEnabled !== undefined
          ? initPayload.gpuDetilerEnabled
          : options.gpuDetilerEnabled,
      gpuDetiler: initPayload.gpuDetiler ?? options.gpuDetiler,
      GpuTextureDetiler:
        initPayload.GpuTextureDetiler !== undefined
          ? initPayload.GpuTextureDetiler
          : options.GpuTextureDetiler,
      gpuDetilerApi: initPayload.gpuDetilerApi ?? options.gpuDetilerApi,
      gpuDetilerOptions: initPayload.gpuDetilerOptions ?? options.gpuDetilerOptions,
      reflectionRegistry: options.reflectionRegistry,
      resourceRegistry: options.resourceRegistry,
      rtPool: options.rtPool,
      requireNonBlackFrame:
        initPayload.requireNonBlackFrame !== undefined
          ? initPayload.requireNonBlackFrame
          : options.requireNonBlackFrame,
      swapchainProbeIntervalMs:
        initPayload.swapchainProbeIntervalMs !== undefined
          ? initPayload.swapchainProbeIntervalMs
          : options.swapchainProbeIntervalMs,
      swapchainProbeTimeoutMs:
        initPayload.swapchainProbeTimeoutMs !== undefined
          ? initPayload.swapchainProbeTimeoutMs
          : options.swapchainProbeTimeoutMs,
      gpuStallWarnMs:
        initPayload.gpuStallWarnMs !== undefined
          ? initPayload.gpuStallWarnMs
          : options.gpuStallWarnMs,
      gpuStallWarnMinIntervalMs:
        initPayload.gpuStallWarnMinIntervalMs !== undefined
          ? initPayload.gpuStallWarnMinIntervalMs
          : options.gpuStallWarnMinIntervalMs,
      minVisibleLuma: initPayload.minVisibleLuma ?? options.minVisibleLuma,
      minVisiblePixels: initPayload.minVisiblePixels ?? options.minVisiblePixels,
      nonBlackPixelProbe:
        initPayload.nonBlackPixelProbe ??
        options.nonBlackPixelProbe ??
        initPayload.pixelProbe ??
        options.pixelProbe,
      pipelineCache: initPayload.pipelineCache ?? options.pipelineCache,
      enablePipelineCache:
        initPayload.enablePipelineCache ?? options.enablePipelineCache,
      WebGpuPipelineCache:
        initPayload.WebGpuPipelineCache !== undefined
          ? initPayload.WebGpuPipelineCache
          : options.WebGpuPipelineCache,
      pipelineCacheOptions:
        initPayload.pipelineCacheOptions ?? options.pipelineCacheOptions,
      asyncPipelineCache:
        initPayload.asyncPipelineCache ?? options.asyncPipelineCache,
      AsyncPipelineCache:
        initPayload.AsyncPipelineCache !== undefined
          ? initPayload.AsyncPipelineCache
          : options.AsyncPipelineCache,
      enableAsyncPipelines:
        initPayload.enableAsyncPipelines !== undefined
          ? initPayload.enableAsyncPipelines
          : options.enableAsyncPipelines,
      maxConcurrentCompiles:
        initPayload.maxConcurrentCompiles !== undefined
          ? initPayload.maxConcurrentCompiles
          : options.maxConcurrentCompiles,
      maxConcurrentPipelineCompiles:
        initPayload.maxConcurrentPipelineCompiles !== undefined
          ? initPayload.maxConcurrentPipelineCompiles
          : options.maxConcurrentPipelineCompiles,
      deviceMemory: initPayload.deviceMemory !== undefined ? initPayload.deviceMemory : options.deviceMemory,
      stallVramPressureBytes: initPayload.stallVramPressureBytes ?? options.stallVramPressureBytes,
      stallTextureChurnInterval: initPayload.stallTextureChurnInterval ?? options.stallTextureChurnInterval,
      prioritizeGraphics:
        initPayload.prioritizeGraphics !== undefined
          ? initPayload.prioritizeGraphics
          : options.prioritizeGraphics,
      wgslPackCache: initPayload.wgslPackCache ?? options.wgslPackCache,
      wgslPackBuffer: initPayload.wgslPackBuffer ?? options.wgslPackBuffer,
      streamThresholdBytes:
        initPayload.streamThresholdBytes ?? options.streamThresholdBytes,
      skipShaders: initPayload.skipShaders ?? options.skipShaders,
      safeSkips: initPayload.safeSkips ?? options.safeSkips,
      shaderFallbackRouter: options.shaderFallbackRouter,
      ShaderFallbackRouter: options.ShaderFallbackRouter,
      shaderFallbackRouterOptions: options.shaderFallbackRouterOptions,
      binkPresenter: initPayload.binkPresenter ?? options.binkPresenter,
      splashFrameBridge: initPayload.splashFrameBridge ?? options.splashFrameBridge,
      BinkVideoPresenter:
        initPayload.BinkVideoPresenter !== undefined
          ? initPayload.BinkVideoPresenter
          : options.BinkVideoPresenter,
      SplashFrameBridge:
        initPayload.SplashFrameBridge !== undefined
          ? initPayload.SplashFrameBridge
          : options.SplashFrameBridge,
      binkPresenterOptions: buildMergedBinkPresenterOptions(
        {
          ...(options.binkPresenterOptions || {}),
          ...(options.enableTripleBuffering !== undefined &&
          (!options.binkPresenterOptions ||
            options.binkPresenterOptions.enableTripleBuffering === undefined)
            ? { enableTripleBuffering: Boolean(options.enableTripleBuffering) }
            : {}),
          ...(options.allowUnalignedDirectUpload !== undefined &&
          (!options.binkPresenterOptions ||
            options.binkPresenterOptions.allowUnalignedDirectUpload === undefined)
            ? { allowUnalignedDirectUpload: Boolean(options.allowUnalignedDirectUpload) }
            : {}),
        },
        {
          ...(initPayload.binkPresenterOptions || {}),
          ...(initPayload.enableTripleBuffering !== undefined &&
          (!initPayload.binkPresenterOptions ||
            initPayload.binkPresenterOptions.enableTripleBuffering === undefined)
            ? { enableTripleBuffering: Boolean(initPayload.enableTripleBuffering) }
            : {}),
          ...(initPayload.allowUnalignedDirectUpload !== undefined &&
          (!initPayload.binkPresenterOptions ||
            initPayload.binkPresenterOptions.allowUnalignedDirectUpload === undefined)
            ? { allowUnalignedDirectUpload: Boolean(initPayload.allowUnalignedDirectUpload) }
            : options.allowUnalignedDirectUpload === undefined &&
                (!options.binkPresenterOptions ||
                  options.binkPresenterOptions.allowUnalignedDirectUpload === undefined) &&
                (!initPayload.binkPresenterOptions ||
                  initPayload.binkPresenterOptions.allowUnalignedDirectUpload === undefined) &&
                !(initPayload.enableStagingPool ?? options.enableStagingPool)
              ? { allowUnalignedDirectUpload: true }
              : {}),
        }
      ),
      binkChromaOrder:
        initPayload.binkChromaOrder ??
        initPayload.chromaOrder ??
        options.binkChromaOrder ??
        options.chromaOrder,
      binkLoadOp:
        initPayload.binkLoadOp ??
        initPayload.loadOp ??
        options.binkLoadOp ??
        options.loadOp,
      splashFrameBridgeOptions:
        initPayload.splashFrameBridgeOptions ??
        initPayload.splashBridgeOptions ??
        options.splashFrameBridgeOptions ??
        options.splashBridgeOptions,
      enableStagingPool: initPayload.enableStagingPool ?? options.enableStagingPool,
      stagingPoolOptions: initPayload.stagingPoolOptions ?? options.stagingPoolOptions,
      enableUniformRing: initPayload.enableUniformRing ?? options.enableUniformRing,
      enablePassTimer:
        initPayload.enablePassTimer ??
        initPayload.enableGpuTimer ??
        options.enablePassTimer ??
        options.enableGpuTimer,
      enableGpuRecorder: initPayload.enableGpuRecorder ?? options.enableGpuRecorder,
      enableReflectionRegistry:
        initPayload.enableReflectionRegistry ?? options.enableReflectionRegistry,
      enableResourceRegistry:
        initPayload.enableResourceRegistry ?? options.enableResourceRegistry,
      enableRtPool: initPayload.enableRtPool ?? options.enableRtPool,
      enableShaderFallback:
        initPayload.enableShaderFallback ?? options.enableShaderFallback,
      enableResourceReplay:
        initPayload.enableResourceReplay !== undefined
          ? initPayload.enableResourceReplay
          : options.enableResourceReplay,
      enableShadowBufferReplay:
        initPayload.enableShadowBufferReplay !== undefined
          ? initPayload.enableShadowBufferReplay
          : options.enableShadowBufferReplay,
      shadowBufferMaxBytes:
        initPayload.shadowBufferMaxBytes ?? options.shadowBufferMaxBytes,
      shadowBufferTotalMaxBytes:
        initPayload.shadowBufferTotalMaxBytes ?? options.shadowBufferTotalMaxBytes,
      replayShadows: options.replayShadows,
      WgpuReplayShadows: options.WgpuReplayShadows,
      memoryPressure: options.memoryPressure ?? options.memoryPressureController,
      MemoryPressureController: options.MemoryPressureController,
      memoryPressureOptions:
        initPayload.memoryPressureOptions ?? options.memoryPressureOptions,
      memoryPressureSoftLimitBytes:
        initPayload.memoryPressureSoftLimitBytes ?? options.memoryPressureSoftLimitBytes,
      memoryPressureHardLimitBytes:
        initPayload.memoryPressureHardLimitBytes ?? options.memoryPressureHardLimitBytes,
      enableSplashBridge:
        initPayload.enableSplashBridge ?? options.enableSplashBridge,
      fallbackShaderHashes:
        initPayload.fallbackShaderHashes ?? options.fallbackShaderHashes,
      reflectionManifest: initPayload.reflectionManifest ?? options.reflectionManifest,
      lazyShaderCompile:
        initPayload.lazyShaderCompile !== undefined
          ? initPayload.lazyShaderCompile
          : options.lazyShaderCompile !== undefined
            ? options.lazyShaderCompile
            : 'pack',
      lazyRangedShaderCompile:
        initPayload.lazyRangedShaderCompile !== undefined
          ? initPayload.lazyRangedShaderCompile
          : options.lazyRangedShaderCompile !== undefined
            ? options.lazyRangedShaderCompile
            : true,
      maxWgslCompileBytes:
        initPayload.maxWgslCompileBytes !== undefined
          ? initPayload.maxWgslCompileBytes
          : options.maxWgslCompileBytes,
      maxGraphicsWgslCompileBytes:
        initPayload.maxGraphicsWgslCompileBytes !== undefined
          ? initPayload.maxGraphicsWgslCompileBytes
          : options.maxGraphicsWgslCompileBytes !== undefined
            ? options.maxGraphicsWgslCompileBytes
            : initPayload.maxWgslCompileBytes !== undefined ||
                options.maxWgslCompileBytes !== undefined
              ? undefined
              : DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
      promoteStorageBufferUniform:
        initPayload.promoteStorageBufferUniform !== undefined
          ? Boolean(initPayload.promoteStorageBufferUniform)
          : options.promoteStorageBufferUniform !== undefined
            ? Boolean(options.promoteStorageBufferUniform)
            : true,
      maxConcurrentShaderCompiles:
        initPayload.maxConcurrentShaderCompiles !== undefined
          ? initPayload.maxConcurrentShaderCompiles
          : options.maxConcurrentShaderCompiles,
      shaderCompileSliceBudgetMs:
        initPayload.shaderCompileSliceBudgetMs !== undefined
          ? initPayload.shaderCompileSliceBudgetMs
          : options.shaderCompileSliceBudgetMs,
      maxPendingRangedPipelines:
        initPayload.maxPendingRangedPipelines !== undefined
          ? initPayload.maxPendingRangedPipelines
          : options.maxPendingRangedPipelines,
      deferRangedFallbackPipelines:
        initPayload.deferRangedFallbackPipelines !== undefined
          ? initPayload.deferRangedFallbackPipelines
          : options.deferRangedFallbackPipelines,
      coalescePresents:
        initPayload.coalescePresents !== undefined
          ? initPayload.coalescePresents
          : initPayload.coalescePresent !== undefined
            ? initPayload.coalescePresent
            : options.coalescePresents,
      promote1DTo2D:
        initPayload.promote1DTo2D !== undefined
          ? initPayload.promote1DTo2D
          : options.promote1DTo2D,
      perfProfile: resolvedInitPerfProfile,
      perfProfileApi: initPayload.perfProfileApi ?? options.perfProfileApi,
      displayBounds: resolvedInitDisplayBounds,
    });
    bindProcessorValidationErrors(processor);
    bindProcessorPrewarmBridge(processor, initPayload);
    installPacketExtensions(processor);
    if (attachedRing) {
      processor.attachRing(attachedRing);
    }
    if (pendingGuestMemory && typeof processor.attachGuestMemory === 'function') {
      processor.attachGuestMemory(pendingGuestMemory);
    }

    await preloadBootShaderAssets(processor, initPayload);
    preloadedInDefaultInit = true;

    const info = adapter.info
      ? `${adapter.info.vendor || 'gpu'} ${adapter.info.architecture || ''}`.trim()
      : gpuAdapter && (gpuAdapter.vendor || gpuAdapter.architecture)
        ? `${gpuAdapter.vendor || 'gpu'} ${gpuAdapter.architecture || ''}`.trim()
        : 'WebGPU';
    postMessage({
      ready: true,
      adapter: info,
      gpuAdapter,
      features: enabledFeatures,
      hasSubgroups,
      subgroupMinSize,
      subgroupMaxSize,
    });
    return processor;
  }

  const initGpu = typeof options.initGpu === 'function' ? options.initGpu : defaultInitGpu;

  function attachRingFromMessage(msg) {
    const ringSource = msg.ring || msg.ringSab;
    if (!ringSource) {
      throw new Error('attachRing requires ringSab or ring');
    }
    const RingCtor =
      ringSource &&
      (typeof ringSource.drainInto === 'function' ||
        typeof ringSource.drainBatchZeroAlloc === 'function' ||
        typeof ringSource.drainTo === 'function')
        ? null
        : resolveGpuRingBuffer(msg.GpuRingBuffer || injectedRingCtor);
    attachedRing = RingCtor
      ? new RingCtor(ringSource, { byteOffset: msg.byteOffset || 0 })
      : ringSource;
    if (processor) {
      processor.attachRing(attachedRing);
    }
    postMessage({
      ringAttached: true,
      capacityBytes: attachedRing.capacityBytes,
    });
    return attachedRing;
  }

  // W363: Reusable options scratch + shared resolved promise for hot synchronous handleMessage paths
  // (avoids per-message Uint8Array, options, and Promise/async-frame allocations).
  const cmdBufferExecOpts = { reuseResult: true, byteLength: 0 };
  const cmdBufferExecCoalesceOpts = { reuseResult: true, byteLength: 0, coalescePresents: true };
  const splashPresentOptsScratch = {
    nowMs: undefined,
    respectPacing: undefined,
    chromaOrder: undefined,
    loadOp: undefined,
    colorRange: undefined,
    targetWidth: undefined,
    targetHeight: undefined,
  };
  const RESOLVED_VOID_PROMISE = Promise.resolve();
  // Wave-4 (#663): Worker-side pending command-batch queue for coalescing back-to-back Presents
  // arriving while async init or a shader-compile stall is active.
  let initInFlight = false;
  const pendingCommandBatches = [];

  function extractRawBatchBuffer(payload) {
    if (!payload || typeof payload !== 'object') {
      return null;
    }
    if (payload.cmdBuffer) {
      return payload.cmdBuffer;
    }
    if (payload.type === 'submit' || payload.type === 'executeBatch') {
      return payload.buffer || payload.commands || payload.data || null;
    }
    return null;
  }

  function flushPendingCommandBatches() {
    if (!processor || pendingCommandBatches.length === 0) {
      return { frameCount: processor ? toNonNegativeInt(processor.frameCount, 0) : 0, presents: 0, coalescedPresents: 0 };
    }
    const queued = pendingCommandBatches.splice(0, pendingCommandBatches.length);
    if (
      pendingGuestMemory &&
      processor._guestMemory !== pendingGuestMemory &&
      typeof processor.attachGuestMemory === 'function'
    ) {
      processor.attachGuestMemory(pendingGuestMemory);
    }
    const prevFrames = toNonNegativeInt(processor.frameCount, 0);
    const recyclable = [];
    for (let i = 0; i < queued.length; i += 1) {
      const p = queued[i];
      if (
        p &&
        (p.frameLuminance !== undefined || p.luminance !== undefined) &&
        typeof processor.setFrameLuminanceMeta === 'function'
      ) {
        processor.setFrameLuminanceMeta(
          p.frameLuminance !== undefined ? p.frameLuminance : p.luminance
        );
      }
      const rawBuf = extractRawBatchBuffer(p);
      if (
        p &&
        p.recycleBuffer === true &&
        p.cmdBuffer === rawBuf &&
        isPlainArrayBuffer(rawBuf) &&
        rawBuf.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
        rawBuf.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
      ) {
        recyclable.push(rawBuf);
      }
    }
    let result;
    try {
      if (typeof processor.executeCommandBatches === 'function') {
        result = processor.executeCommandBatches(queued);
      } else {
        let presents = 0;
        for (let i = 0; i < queued.length; i += 1) {
          const rawBuf = extractRawBatchBuffer(queued[i]);
          if (rawBuf) {
            const r = processor.executeCommandBuffer(rawBuf, DRAIN_RING_REUSE_OPTS);
            presents += r && typeof r.presents === 'number' ? r.presents : 0;
          }
        }
        result = { frameCount: toNonNegativeInt(processor.frameCount, prevFrames), presents, coalescedPresents: 0 };
      }
    } finally {
      for (let i = 0; i < recyclable.length; i += 1) {
        const rawBuf = recyclable[i];
        if (processor._cachedCmdBuffer === rawBuf) {
          processor._cachedCmdBuffer = null;
          processor._cachedCmdView = null;
        }
        try {
          postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: rawBuf }, [rawBuf]);
        } catch (_) {
          // Ignore transfer errors if the buffer was detached or the channel closed.
        }
      }
    }
    if (result && result.presents > 0) {
      if (prevFrames === 0 && result.frameCount >= 1) {
        notifyHandlerFirstPresent({
          type: 'first-present',
          firstPresent: true,
          source: 'command-buffer',
          frameIndex: 0,
          framesPresented: result.frameCount,
          timestamp: telemetryNow(),
          gpuAdapter: getActiveGpuAdapter(),
        });
      }
      postMessage({ frame: result.frameCount });
      maybeEmitFrameTelemetry(prevFrames, result.frameCount);
      pumpWorkerPrewarmBridge();
    }
    return result;
  }

  async function handleAsyncInitWithCanvas(payload) {
    initInFlight = true;
    try {
      preloadedInDefaultInit = false;
      await ensureRtBvhPreludeLoaded();
      const created = await initGpu(
        payload.canvas,
        payload.width || 1280,
        payload.height || 720,
        payload
      );
      if (created && created !== processor) {
        processor = created;
        swapchain = created.swapchain || swapchain;
        lastTelemetryEmitMs = -Infinity;
        firstPresentNotified = false;
        firstVisibleFrameNotified = false;
        bindProcessorValidationErrors(processor);
        bindProcessorPrewarmBridge(processor, payload);
      } else if (processor) {
        bindProcessorPrewarmBridge(processor, payload);
      }
      if (
        processor &&
        pendingGuestMemory &&
        processor._guestMemory !== pendingGuestMemory &&
        typeof processor.attachGuestMemory === 'function'
      ) {
        processor.attachGuestMemory(pendingGuestMemory);
      }
      if (
        processor &&
        payload.displayBounds !== undefined &&
        typeof processor.setDisplayBounds === 'function'
      ) {
        pendingDisplayBounds = payload.displayBounds;
        processor.setDisplayBounds(payload.displayBounds);
      } else if (
        processor &&
        pendingDisplayBounds !== null &&
        processor._displayBounds === null &&
        typeof processor.setDisplayBounds === 'function'
      ) {
        processor.setDisplayBounds(pendingDisplayBounds);
      }
      if (
        processor &&
        payload.perfProfile !== undefined &&
        payload.perfProfile !== null &&
        typeof processor.applyPerfProfile === 'function'
      ) {
        pendingPerfProfile = payload.perfProfile;
        processor.applyPerfProfile(payload.perfProfile);
      } else if (
        processor &&
        pendingPerfProfile !== null &&
        processor._perfProfile === null &&
        typeof processor.applyPerfProfile === 'function'
      ) {
        processor.applyPerfProfile(pendingPerfProfile);
      }
      if (
        processor &&
        payload.enableResourceReplay !== undefined &&
        typeof processor.setEnableResourceReplay === 'function'
      ) {
        processor.setEnableResourceReplay(payload.enableResourceReplay !== false);
      }
      if (
        processor &&
        payload.enableShadowBufferReplay !== undefined &&
        typeof processor.setEnableShadowBufferReplay === 'function'
      ) {
        processor.setEnableShadowBufferReplay(payload.enableShadowBufferReplay !== false);
      }
      if (payload.ringSab || payload.ring) {
        attachRingFromMessage(payload);
      } else if (attachedRing && processor) {
        processor.attachRing(attachedRing);
      }
      if (!preloadedInDefaultInit && processor) {
        await preloadBootShaderAssets(processor, payload);
      }
    } catch (err) {
      postMessage({ error: String(err) });
    } finally {
      initInFlight = false;
      if (processor && pendingCommandBatches.length > 0) {
        flushPendingCommandBatches();
      } else if (!processor && pendingCommandBatches.length > 0) {
        const abandoned = pendingCommandBatches.splice(0, pendingCommandBatches.length);
        for (let i = 0; i < abandoned.length; i += 1) {
          const p = abandoned[i];
          const rawBuf = extractRawBatchBuffer(p);
          if (
            p &&
            p.recycleBuffer === true &&
            p.cmdBuffer === rawBuf &&
            isPlainArrayBuffer(rawBuf) &&
            rawBuf.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
            rawBuf.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
          ) {
            try {
              postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: rawBuf }, [rawBuf]);
            } catch (_) {
              // Ignore transfer errors if the buffer was detached or the channel closed.
            }
          }
        }
      }
    }
  }

  async function handleAsyncInitExisting(payload) {
    try {
      await ensureRtBvhPreludeLoaded();
      if (payload.displayBounds !== undefined && typeof processor.setDisplayBounds === 'function') {
        pendingDisplayBounds = payload.displayBounds;
        processor.setDisplayBounds(payload.displayBounds);
      }
      if (
        payload.perfProfile !== undefined &&
        payload.perfProfile !== null &&
        typeof processor.applyPerfProfile === 'function'
      ) {
        pendingPerfProfile = payload.perfProfile;
        processor.applyPerfProfile(payload.perfProfile);
      }
      if (
        payload.enableResourceReplay !== undefined &&
        typeof processor.setEnableResourceReplay === 'function'
      ) {
        processor.setEnableResourceReplay(payload.enableResourceReplay !== false);
      }
      if (
        payload.enableShadowBufferReplay !== undefined &&
        typeof processor.setEnableShadowBufferReplay === 'function'
      ) {
        processor.setEnableShadowBufferReplay(payload.enableShadowBufferReplay !== false);
      }
      await preloadBootShaderAssets(processor, payload);
    } catch (err) {
      postMessage({ error: String(err) });
    }
  }

  async function handleAsyncLoadShaderPack(payload) {
    try {
      await ensureRtBvhPreludeLoaded();
      const packUrl =
        typeof payload.loadShaderPack === 'string'
          ? payload.loadShaderPack
          : typeof payload.shaderPackUrl === 'string'
            ? payload.shaderPackUrl
            : typeof payload.url === 'string'
              ? payload.url
              : null;
      const loadSummary = packUrl
        ? await preloadBootShaderAssets(processor, {
            ...payload,
            shaderPackUrl: packUrl,
          })
        : { shaderPackLoaded: false, shaderPackShaders: 0 };
      const packStats =
        processor.wgslPackCache && typeof processor.wgslPackCache.getStats === 'function'
          ? processor.wgslPackCache.getStats()
          : null;
      const packMode = packStats && typeof packStats.mode === 'string' ? packStats.mode : 'buffer';
      postMessage({
        id: payload.id,
        shaderPackLoaded: loadSummary.shaderPackLoaded,
        shaderCount: loadSummary.shaderPackShaders,
        mode: packMode,
        rangedPackActive: packMode === 'ranged' || packMode === 'mixed',
        rangedPackThresholdBytes:
          processor && processor._activeShaderPackStreamThresholdBytes !== undefined
            ? toNonNegativeInt(
                processor._activeShaderPackStreamThresholdBytes,
                DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
              )
            : DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
      });
    } catch (err) {
      postMessage({ error: String(err) });
    }
  }

  function handleMessage(msg) {
    const payload = msg || {};
    try {
      if (payload.init && payload.canvas) {
        return handleAsyncInitWithCanvas(payload);
      } else if (payload.init && processor) {
        return handleAsyncInitExisting(payload);
      } else if (payload.resize && canvas) {
        const nextW = Math.max(1, payload.width | 0);
        const nextH = Math.max(1, payload.height | 0);
        if (payload.displayBounds !== undefined) {
          pendingDisplayBounds = payload.displayBounds;
          if (processor && typeof processor.setDisplayBounds === 'function') {
            processor.setDisplayBounds(payload.displayBounds);
          } else {
            const boundSwap = (processor && processor.swapchain) || swapchain;
            if (boundSwap && !boundSwap.isDestroyed && typeof boundSwap.setDisplayBounds === 'function') {
              boundSwap.setDisplayBounds(payload.displayBounds);
            }
          }
        }
        const activeSwapchain = (processor && processor.swapchain) || swapchain;
        if (
          activeSwapchain &&
          !activeSwapchain.isDestroyed &&
          typeof activeSwapchain.resize === 'function'
        ) {
          activeSwapchain.resize(nextW, nextH, payload.devicePixelRatio || 1);
        } else {
          const dimChanged = canvas.width !== nextW || canvas.height !== nextH;
          canvas.width = nextW;
          canvas.height = nextH;
          if (
            dimChanged &&
            processor &&
            !processor.firstVisibleFrame &&
            processor._swapchainProbeSupported !== false &&
            processor.ctx &&
            processor.device
          ) {
            const resizeCfg = {
              device: processor.device,
              format: processor.format,
              alphaMode: processor._alphaMode || 'opaque',
            };
            if (processor._swapchainViewFormat) {
              resizeCfg.viewFormats = [processor._swapchainViewFormat];
            }
            try {
              configureCanvasContextWithViewFormats(processor.ctx, resizeCfg);
            } catch (_) {
              // Ignore best-effort raw canvas reconfigure errors.
            }
          }
        }
        if (processor && typeof processor.onResize === 'function') {
          processor.onResize(nextW, nextH);
        }
      } else if (payload.attachRing) {
        attachRingFromMessage(payload);
      } else if (payload.loadReflectionManifest && processor) {
        processor.loadReflectionManifest(payload.loadReflectionManifest);
        const stats = processor.getStats();
        postMessage({
          id: payload.id,
          reflectionLoaded: true,
          shaderCount: stats.reflectionShaderCount,
        });
      } else if (
        (payload.loadShaderPack ||
          payload.type === 'load-shader-pack' ||
          payload.type === 'loadShaderPack') &&
        processor
      ) {
        return handleAsyncLoadShaderPack(payload);
      } else if (payload.type === prewarmMsgRequestType || payload.type === 'prewarm-task') {
        if (initInFlight && !prewarmBridge) {
          pendingPrewarmMessages.push(payload);
        } else if (prewarmBridge && typeof prewarmBridge.handleMessage === 'function') {
          prewarmBridge.handleMessage(payload);
        } else if (payload.task && typeof payload.task === 'object') {
          postMessage({
            type: 'prewarm-task-result',
            id: Number(payload.task.id) >>> 0,
            ok: false,
            buildNs: 0,
            error: 'prewarm bridge unavailable',
          });
        }
      } else if (payload.type === 'request-gpu-telemetry') {
        emitTelemetry({
          id: payload.id,
          limit: payload.limit,
        });
      } else if (payload.missingShaders && processor) {
        const missingOpts =
          payload.limit !== undefined ? { limit: payload.limit } : undefined;
        postMessage({
          id: payload.id,
          missingShaders:
            typeof processor.getMissingShaders === 'function'
              ? processor.getMissingShaders(missingOpts)
              : [],
          shaderFallbackStats:
            typeof processor.getShaderFallbackStats === 'function'
              ? processor.getShaderFallbackStats()
              : null,
          missingShaderSummary:
            typeof processor.getMissingShaderSummary === 'function'
              ? processor.getMissingShaderSummary(missingOpts)
              : null,
        });
      } else if (
        payload.stats ||
        payload.type === 'gpu-stats' ||
        payload.type === 'request-gpu-stats'
      ) {
        const stats =
          processor && typeof processor.getStats === 'function' ? processor.getStats() : null;
        if (payload.type === 'gpu-stats' || payload.type === 'request-gpu-stats') {
          const reply = {
            type: 'gpu-stats',
            stats,
            framesPresented: stats ? toNonNegativeInt(stats.framesPresented, 0) : 0,
            presentCount: stats ? toNonNegativeInt(stats.presentCount, 0) : 0,
            drawCalls: stats ? toNonNegativeInt(stats.drawCalls, 0) : 0,
            realPackDrawCount: stats ? toNonNegativeInt(stats.realPackDrawCount, 0) : 0,
            fallbackDrawCount: stats ? toNonNegativeInt(stats.fallbackDrawCount, 0) : 0,
            validationErrorCount: stats ? toNonNegativeInt(stats.validationErrorCount, 0) : 0,
            rangedPackActive: Boolean(stats && stats.rangedPackActive === true),
            rangedPackThresholdBytes: stats
              ? toNonNegativeInt(
                  stats.rangedPackThresholdBytes,
                  DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
                )
              : DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
            asyncShaderPendingCount: stats
              ? toNonNegativeInt(stats.asyncShaderPendingCount, 0)
              : 0,
            oversizedWgslFallbacks: stats
              ? toNonNegativeInt(stats.oversizedWgslFallbacks, 0)
              : 0,
            coalescedPresents: stats ? toNonNegativeInt(stats.coalescedPresents, 0) : 0,
            deviceLostCount: stats ? toNonNegativeInt(stats.deviceLostCount, 0) : 0,
            deviceRecoveredCount: stats ? toNonNegativeInt(stats.deviceRecoveredCount, 0) : 0,
            deviceStats: processor ? resolveDeviceLossTelemetry(processor, stats) : null,
            shaderPackStats: processor ? resolveShaderPackTelemetry(processor, stats) : null,
            swapchainProbeTimeoutCount: stats
              ? toNonNegativeInt(stats.swapchainProbeTimeoutCount, 0)
              : 0,
            gpuStallWarnCount: stats ? toNonNegativeInt(stats.gpuStallWarnCount, 0) : 0,
            missingShaderSummary:
              stats && stats.missingShaderSummary ? stats.missingShaderSummary : null,
            asyncPipelineStats:
              stats && stats.asyncPipelineStats ? stats.asyncPipelineStats : null,
            asyncPipelineCompileStats:
              stats && stats.asyncPipelineCompileStats ? stats.asyncPipelineCompileStats : null,
            fallbackSamplersCreated: stats
              ? toNonNegativeInt(stats.fallbackSamplersCreated, 0)
              : 0,
            fallbackSamplerBindingsSynthesized: stats
              ? toNonNegativeInt(stats.fallbackSamplerBindingsSynthesized, 0)
              : 0,
            firstVisibleFrame: Boolean(stats && stats.firstVisibleFrame === true),
            firstVisibleFrameMs:
              stats &&
              typeof stats.firstVisibleFrameMs === 'number' &&
              Number.isFinite(stats.firstVisibleFrameMs)
                ? stats.firstVisibleFrameMs
                : null,
            blackLoadingMs:
              stats &&
              typeof stats.blackLoadingMs === 'number' &&
              Number.isFinite(stats.blackLoadingMs)
                ? stats.blackLoadingMs
                : null,
            swapchainProbeCount: stats ? toNonNegativeInt(stats.swapchainProbeCount, 0) : 0,
            swapchainProbeInFlight: Boolean(stats && stats.swapchainProbeInFlight === true),
            swapchainProbeSupported:
              stats && typeof stats.swapchainProbeSupported === 'boolean'
                ? stats.swapchainProbeSupported
                : null,
            swapchainProbeErrorCount: stats
              ? toNonNegativeInt(stats.swapchainProbeErrorCount, 0)
              : 0,
            lastSampledMaxLuma:
              stats &&
              typeof stats.lastSampledMaxLuma === 'number' &&
              Number.isFinite(stats.lastSampledMaxLuma)
                ? Math.max(0, Math.min(255, Math.floor(stats.lastSampledMaxLuma)))
                : 0,
            suppressedBlackFrames: stats ? toNonNegativeInt(stats.suppressedBlackFrames, 0) : 0,
            gpuAdapter: (stats && stats.gpuAdapter) || getActiveGpuAdapter(),
            chunkedWriteBufferUploads: stats
              ? toNonNegativeInt(stats.chunkedWriteBufferUploads, 0)
              : 0,
            gpuMemory:
              stats && stats.gpuMemory && typeof stats.gpuMemory === 'object'
                ? { ...stats.gpuMemory }
                : null,
            liveBufferBytes: stats ? toNonNegativeInt(stats.liveBufferBytes, 0) : 0,
            liveTextureBytes: stats ? toNonNegativeInt(stats.liveTextureBytes, 0) : 0,
            peakBufferBytes: stats ? toNonNegativeInt(stats.peakBufferBytes, 0) : 0,
            peakTextureBytes: stats ? toNonNegativeInt(stats.peakTextureBytes, 0) : 0,
            stagingPoolBytes: stats ? toNonNegativeInt(stats.stagingPoolBytes, 0) : 0,
            pendingDeferredDestroys: stats ? toNonNegativeInt(stats.pendingDeferredDestroys, 0) : 0,
            pendingDeferredDestroyBytes: stats
              ? toNonNegativeInt(stats.pendingDeferredDestroyBytes, 0)
              : 0,
            deferredHighWaterFlushes: stats
              ? toNonNegativeInt(stats.deferredHighWaterFlushes, 0)
              : 0,
            gpuTimer: resolveGpuTimerTelemetry(processor, stats),
            gpuTime: resolveGpuTimeStats(processor, stats),
            ...(resolvePrewarmStats(processor, stats, prewarmBridge) !== null
              ? { prewarmStats: resolvePrewarmStats(processor, stats, prewarmBridge) }
              : {}),
            gpuRecorder: resolveGpuRecorderTelemetry(processor, stats),
            gpuDetilerAvailable: Boolean(stats && stats.gpuDetilerAvailable === true),
            gpuDetileDispatches: stats ? toNonNegativeInt(stats.gpuDetileDispatches, 0) : 0,
            gpuDetileBytes: stats ? toNonNegativeInt(stats.gpuDetileBytes, 0) : 0,
            gpuDetileFallbackCount: stats
              ? toNonNegativeInt(stats.gpuDetileFallbackCount, 0)
              : 0,
            ...resolve30FpsTelemetry(processor, stats),
          };
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        } else {
          postMessage({
            id: payload.id,
            stats,
            gpuAdapter: (stats && stats.gpuAdapter) || getActiveGpuAdapter(),
          });
        }
      } else if (
        (payload.type === 'set-swapchain-tonemap' || payload.setSwapchainToneMapOptions) &&
        processor &&
        typeof processor.setSwapchainToneMapOptions === 'function'
      ) {
        const toneMapOpts =
          payload.setSwapchainToneMapOptions &&
          typeof payload.setSwapchainToneMapOptions === 'object'
            ? payload.setSwapchainToneMapOptions
            : payload;
        const result = processor.setSwapchainToneMapOptions(toneMapOpts);
        postMessage({
          id: payload.id,
          type: 'swapchain-tonemap-updated',
          ...result,
        });
      } else if ((payload.type === 'scene-transition' || payload.sceneTransition) && processor) {
        const reclaimed =
          typeof processor.notifySceneTransition === 'function'
            ? processor.notifySceneTransition(payload.maxIdleFrames)
            : typeof processor.trimTransientMemory === 'function'
              ? processor.trimTransientMemory(payload)
              : {
                  reclaimedCount: 0,
                  reclaimedBytes: 0,
                  stagingReclaimedSlabs: 0,
                  stagingReclaimedBytes: 0,
                  rtReclaimedCount: 0,
                  rtReclaimedBytes: 0,
                };
        if (payload.id !== undefined || payload.type === 'scene-transition') {
          const reply = {
            type: 'scene-transition',
            reclaimedCount: toNonNegativeInt(reclaimed && reclaimed.reclaimedCount, 0),
            reclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.reclaimedBytes, 0),
            stagingReclaimedSlabs: toNonNegativeInt(
              reclaimed && reclaimed.stagingReclaimedSlabs,
              0
            ),
            stagingReclaimedBytes: toNonNegativeInt(
              reclaimed && reclaimed.stagingReclaimedBytes,
              0
            ),
            rtReclaimedCount: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedCount, 0),
            rtReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedBytes, 0),
          };
          if (payload.id !== undefined) {
            reply.id = payload.id;
          }
          postMessage(reply);
        }
      } else if (
        (payload.type === 'trim-transient-memory' ||
          payload.type === 'memory-pressure' ||
          payload.trimTransientMemory) &&
        processor
      ) {
        const reclaimed =
          typeof processor.trimTransientMemory === 'function'
            ? processor.trimTransientMemory(payload)
            : typeof processor.notifySceneTransition === 'function'
              ? processor.notifySceneTransition(payload.maxIdleFrames)
              : {
                  reclaimedCount: 0,
                  reclaimedBytes: 0,
                  stagingReclaimedSlabs: 0,
                  stagingReclaimedBytes: 0,
                  rtReclaimedCount: 0,
                  rtReclaimedBytes: 0,
                };
        let pressureResult = null;
        if (
          typeof payload.level === 'string' &&
          typeof processor.applyMemoryPressure === 'function'
        ) {
          try {
            pressureResult = processor.applyMemoryPressure(payload.level, payload);
          } catch (_) {
            // Invalid pressure level never crashes the worker message loop.
          }
        }
        const reply = {
          type: payload.type || 'trim-transient-memory',
          reclaimedCount: toNonNegativeInt(reclaimed && reclaimed.reclaimedCount, 0),
          reclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.reclaimedBytes, 0),
          stagingReclaimedSlabs: toNonNegativeInt(reclaimed && reclaimed.stagingReclaimedSlabs, 0),
          stagingReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.stagingReclaimedBytes, 0),
          rtReclaimedCount: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedCount, 0),
          rtReclaimedBytes: toNonNegativeInt(reclaimed && reclaimed.rtReclaimedBytes, 0),
        };
        if (pressureResult !== null) {
          reply.pressureResult = pressureResult;
          reply.memoryPressure =
            typeof processor.getMemoryPressureStats === 'function'
              ? processor.getMemoryPressureStats()
              : null;
        }
        if (payload.id !== undefined) {
          reply.id = payload.id;
        }
        postMessage(reply);
      } else if (payload.type === 'present-splash-frame' || payload.type === 'bink-frame') {
        const framePayload =
          payload.frame && typeof payload.frame === 'object' ? payload.frame : payload;
        const requestedFrameIndex =
          framePayload && Number.isInteger(framePayload.frameIndex)
            ? framePayload.frameIndex
            : Number.isInteger(payload.frameIndex)
              ? payload.frameIndex
              : null;

        if (
          !processor ||
          !processor.device ||
          !processor.ctx ||
          typeof processor.presentSplashFrame !== 'function'
        ) {
          const errMsg = !processor
            ? 'WebGPU processor/device is not initialized yet'
            : !processor.device
              ? 'WebGPU device is not ready yet'
              : !processor.ctx
                ? 'WebGPU canvas context is not ready yet'
                : 'WgpuCommandProcessor does not support presentSplashFrame';
          const errorReply = {
            type: 'splash-frame-presented',
            frameIndex: requestedFrameIndex,
            framesPresented: processor ? toNonNegativeInt(processor.frameCount, 0) : 0,
            ok: false,
            error: errMsg,
          };
          if (payload.id !== undefined) {
            errorReply.id = payload.id;
          }
          postMessage(errorReply);
          return RESOLVED_VOID_PROMISE;
        }

        if (processor.isDeviceRecovering === true) {
          // W100: drop splash/Bink frames cleanly while the lost device is being re-acquired.
          const recoveringReply = {
            type: 'splash-frame-presented',
            frameIndex: requestedFrameIndex,
            framesPresented: toNonNegativeInt(processor.frameCount, 0),
            ok: false,
            reason: 'device-recovering',
            error: 'WebGPU device recovery in progress',
          };
          if (payload.id !== undefined) {
            recoveringReply.id = payload.id;
          }
          postMessage(recoveringReply);
          return RESOLVED_VOID_PROMISE;
        }

        const prevFrames = toNonNegativeInt(processor.frameCount, 0);
        splashPresentOptsScratch.nowMs = payload.nowMs;
        splashPresentOptsScratch.respectPacing = payload.respectPacing;
        splashPresentOptsScratch.chromaOrder =
          framePayload.chromaOrder !== undefined ? framePayload.chromaOrder : payload.chromaOrder;
        splashPresentOptsScratch.loadOp =
          framePayload.loadOp !== undefined ? framePayload.loadOp : payload.loadOp;
        splashPresentOptsScratch.colorRange =
          framePayload.colorRange !== undefined ? framePayload.colorRange : payload.colorRange;
        splashPresentOptsScratch.targetWidth =
          payload.targetWidth !== undefined
            ? payload.targetWidth
            : canvas && Number.isInteger(canvas.width) && canvas.width > 0
              ? canvas.width
              : undefined;
        splashPresentOptsScratch.targetHeight =
          payload.targetHeight !== undefined
            ? payload.targetHeight
            : canvas && Number.isInteger(canvas.height) && canvas.height > 0
              ? canvas.height
              : undefined;

        const result = processor.presentSplashFrame(framePayload, splashPresentOptsScratch);
        const framesPresented = toNonNegativeInt(
          result && result.framesPresented !== undefined
            ? result.framesPresented
            : processor.frameCount,
          prevFrames
        );
        const reply = {
          type: 'splash-frame-presented',
          frameIndex:
            result && result.frameIndex !== undefined ? result.frameIndex : requestedFrameIndex,
          framesPresented,
          ok: Boolean(result && result.ok),
        };
        if (payload.id !== undefined) {
          reply.id = payload.id;
        }
        if (result && result.firstPresent) {
          reply.firstPresent = true;
        }
        if (result && !result.ok) {
          if (result.error) {
            reply.error = result.error;
          }
          if (result.reason) {
            reply.reason = result.reason;
          }
        }
        postMessage(reply);

        if (result && result.ok && result.presented) {
          if (result.firstPresent || (prevFrames === 0 && framesPresented >= 1)) {
            const firstPresentInfo = {
              type: 'first-present',
              firstPresent: true,
              source: result.source || 'splash',
              frameIndex: reply.frameIndex,
              framesPresented,
              width: result.width,
              height: result.height,
              timestamp: telemetryNow(),
              gpuAdapter: getActiveGpuAdapter(),
            };
            if (notifyHandlerFirstPresent(firstPresentInfo)) {
              postMessage(firstPresentInfo);
            }
          }
          maybeEmitFrameTelemetry(prevFrames, framesPresented);
          pumpWorkerPrewarmBridge();
        }
      } else if (payload.type === 'apply-perf-profile' || payload.applyPerfProfile !== undefined) {
        const rawProfile =
          payload.applyPerfProfile !== undefined &&
          payload.applyPerfProfile !== true
            ? payload.applyPerfProfile
            : payload.perfProfile !== undefined
              ? payload.perfProfile
              : payload.profile !== undefined
                ? payload.profile
                : payload.preset !== undefined
                  ? payload.preset
                  : payload;
        const coerced = coerceWgpuPerfProfile(rawProfile, options.perfProfileApi);
        pendingPerfProfile = coerced;
        let result = null;
        if (processor && typeof processor.applyPerfProfile === 'function') {
          result = processor.applyPerfProfile(coerced);
        } else if (prewarmBridge && typeof prewarmBridge === 'object') {
          if (typeof prewarmBridge.applyPerfProfile === 'function') {
            prewarmBridge.applyPerfProfile(coerced);
          } else if (
            typeof prewarmBridge.setMaxInFlight === 'function' &&
            Number.isInteger(coerced.prewarmMaxInFlight) &&
            coerced.prewarmMaxInFlight >= 1
          ) {
            prewarmBridge.setMaxInFlight(coerced.prewarmMaxInFlight);
          }
        }
        const reply = {
          type: 'perf-profile-applied',
          ok: true,
          profile: (result && result.profile) || coerced.name || null,
          perfProfile: coerced,
        };
        if (payload.id !== undefined) {
          reply.id = payload.id;
        }
        postMessage(reply);
      } else if (payload.type === 'set-display-bounds' || payload.setDisplayBounds !== undefined) {
        let rawBounds = null;
        if (payload.displayBounds !== undefined) {
          rawBounds = payload.displayBounds;
        } else if (
          payload.setDisplayBounds !== undefined &&
          payload.setDisplayBounds !== true
        ) {
          rawBounds = payload.setDisplayBounds;
        } else if (
          payload.screenWidth !== undefined ||
          payload.screenHeight !== undefined ||
          payload.maxDisplayWidth !== undefined ||
          payload.maxDisplayHeight !== undefined
        ) {
          rawBounds = {
            screenWidth: payload.screenWidth,
            screenHeight: payload.screenHeight,
            devicePixelRatio: payload.devicePixelRatio ?? payload.dpr,
            maxDisplayWidth: payload.maxDisplayWidth,
            maxDisplayHeight: payload.maxDisplayHeight,
            maxTextureDimension2D: payload.maxTextureDimension2D,
          };
        }
        const normalizedBounds =
          rawBounds === null ? null : normalizeWgpuDisplayBounds(rawBounds);
        pendingDisplayBounds = normalizedBounds;
        let reconfigured = false;
        if (processor && typeof processor.setDisplayBounds === 'function') {
          const res = processor.setDisplayBounds(normalizedBounds);
          reconfigured = Boolean(res && res.reconfigured);
        } else {
          const activeSwapchain = (processor && processor.swapchain) || swapchain;
          if (
            activeSwapchain &&
            !activeSwapchain.isDestroyed &&
            typeof activeSwapchain.setDisplayBounds === 'function'
          ) {
            reconfigured = Boolean(activeSwapchain.setDisplayBounds(normalizedBounds));
          }
        }
        const reply = {
          type: 'display-bounds-updated',
          ok: true,
          displayBounds: normalizedBounds ? { ...normalizedBounds } : null,
          reconfigured,
        };
        if (payload.id !== undefined) {
          reply.id = payload.id;
        }
        postMessage(reply);
      } else if (payload.type === 'attach-guest-memory') {
        pendingGuestMemory = payload.buffer || null;
        if (processor && typeof processor.attachGuestMemory === 'function') {
          processor.attachGuestMemory(pendingGuestMemory);
        }
      } else if (payload.type === 'write-tiled-texture' && processor) {
        const result =
          typeof processor.detileTiledTextureUpload === 'function'
            ? processor.detileTiledTextureUpload(payload)
            : typeof processor.writeTiledTextureToGpu === 'function'
              ? processor.writeTiledTextureToGpu(
                  payload.textureId !== undefined ? payload.textureId : payload.texId,
                  payload.tiledBytes !== undefined ? payload.tiledBytes : payload.data,
                  payload.layoutDesc || payload.layout || payload,
                  payload.options || payload
                )
              : {
                  ok: false,
                  usedGpu: false,
                  fallback: false,
                  error: 'writeTiledTextureToGpu unavailable',
                };
        const reply = {
          type: 'tiled-texture-written',
          ok: Boolean(result && result.ok),
          usedGpu: Boolean(result && result.usedGpu),
          fallback: Boolean(result && result.fallback),
          bytesDetiled: toNonNegativeInt(result && result.bytesDetiled, 0),
        };
        if (result && result.reason) {
          reply.reason = String(result.reason);
        }
        if (result && result.error) {
          reply.error = String(result.error);
        }
        if (payload.id !== undefined) {
          reply.id = payload.id;
        }
        postMessage(reply);
      } else if (payload.destroy && processor) {
        if (unbindValidationListener) {
          try {
            unbindValidationListener();
          } catch (_) {
            // Ignore cleanup errors.
          }
          unbindValidationListener = null;
        }
        if (unbindFirstVisibleFrameListener) {
          try {
            unbindFirstVisibleFrameListener();
          } catch (_) {
            // Ignore cleanup errors.
          }
          unbindFirstVisibleFrameListener = null;
        }
        // W100: intentional host destroy must never trigger device-loss recovery.
        bindProcessorDeviceLoss(null);
        detachWorkerPrewarmBridge();
        pendingPrewarmMessages.length = 0;
        if (typeof processor.destroy === 'function') {
          processor.destroy();
        }
        swapchain = null;
        postMessage({ id: payload.id, destroyed: true });
      } else if ((payload.drainRing || payload.type === 'drain-ring') && processor) {
        if (
          pendingGuestMemory &&
          processor._guestMemory !== pendingGuestMemory &&
          typeof processor.attachGuestMemory === 'function'
        ) {
          processor.attachGuestMemory(pendingGuestMemory);
        }
        const prevFrames = toNonNegativeInt(processor.frameCount, 0);
        const result = processor.drainRing(DRAIN_RING_REUSE_OPTS);
        if (result.presents > 0) {
          if (prevFrames === 0 && result.frameCount >= 1) {
            notifyHandlerFirstPresent({
              type: 'first-present',
              firstPresent: true,
              source: 'command-buffer',
              frameIndex: 0,
              framesPresented: result.frameCount,
              timestamp: telemetryNow(),
              gpuAdapter: getActiveGpuAdapter(),
            });
          }
          postMessage({ frame: result.frameCount });
          maybeEmitFrameTelemetry(prevFrames, result.frameCount);
          pumpWorkerPrewarmBridge();
        }
      } else if (
        payload.type === 'execute-batch-queue' &&
        Array.isArray(payload.batches) &&
        processor
      ) {
        for (let i = 0; i < payload.batches.length; i += 1) {
          pendingCommandBatches.push(payload.batches[i]);
        }
        flushPendingCommandBatches();
      } else if (
        initInFlight &&
        !processor &&
        extractRawBatchBuffer(payload) !== null
      ) {
        pendingCommandBatches.push(payload);
      } else if (
        !processor &&
        !initInFlight &&
        payload.recycleBuffer === true &&
        isPlainArrayBuffer(payload.cmdBuffer) &&
        payload.cmdBuffer.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
        payload.cmdBuffer.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES
      ) {
        try {
          postMessage({ type: 'recycle-cmd-buffer', cmdBuffer: payload.cmdBuffer }, [
            payload.cmdBuffer,
          ]);
        } catch (_) {
          // Ignore transfer errors if the buffer was detached or the channel closed.
        }
      } else if (
        processor &&
        (payload.cmdBuffer ||
          ((payload.type === 'submit' || payload.type === 'executeBatch') &&
            (payload.buffer || payload.commands || payload.data)))
      ) {
        const rawBatchBuffer =
          payload.cmdBuffer || payload.buffer || payload.commands || payload.data;
        const isRawArrayBuffer = isPlainArrayBuffer(rawBatchBuffer);
        const isRawSharedBuffer =
          typeof SharedArrayBuffer !== 'undefined' &&
          rawBatchBuffer &&
          typeof rawBatchBuffer === 'object' &&
          (rawBatchBuffer instanceof SharedArrayBuffer ||
            Object.prototype.toString.call(rawBatchBuffer) === '[object SharedArrayBuffer]');
        const hasValidByteLength =
          typeof payload.byteLength === 'number' &&
          Number.isInteger(payload.byteLength) &&
          payload.byteLength >= 0 &&
          rawBatchBuffer &&
          typeof rawBatchBuffer.byteLength === 'number' &&
          payload.byteLength <= rawBatchBuffer.byteLength;
        const canPassDirectByteLength =
          hasValidByteLength &&
          (isRawArrayBuffer || isRawSharedBuffer) &&
          processor.executeCommandBuffer === WgpuCommandProcessor.prototype.executeCommandBuffer;
        const batchInput =
          hasValidByteLength && (isRawArrayBuffer || isRawSharedBuffer) && !canPassDirectByteLength
            ? new Uint8Array(rawBatchBuffer, 0, payload.byteLength)
            : rawBatchBuffer;
        const shouldRecycle =
          payload.recycleBuffer === true &&
          payload.cmdBuffer === rawBatchBuffer &&
          isRawArrayBuffer &&
          rawBatchBuffer.byteLength >= RECYCLE_CMD_BUFFER_MIN_BYTES &&
          rawBatchBuffer.byteLength <= RECYCLE_CMD_BUFFER_MAX_BYTES;
        if (
          (payload.frameLuminance !== undefined || payload.luminance !== undefined) &&
          typeof processor.setFrameLuminanceMeta === 'function'
        ) {
          processor.setFrameLuminanceMeta(
            payload.frameLuminance !== undefined ? payload.frameLuminance : payload.luminance
          );
        }
        if (
          pendingGuestMemory &&
          processor._guestMemory !== pendingGuestMemory &&
          typeof processor.attachGuestMemory === 'function'
        ) {
          processor.attachGuestMemory(pendingGuestMemory);
        }
        const hasExplicitCoalesce =
          typeof payload.coalescePresents === 'boolean' ||
          typeof payload.coalescePresent === 'boolean';
        const explicitCoalescePresents =
          typeof payload.coalescePresents === 'boolean'
            ? payload.coalescePresents
            : payload.coalescePresent === true;
        const prevFrames = toNonNegativeInt(processor.frameCount, 0);
        let result;
        try {
          if (canPassDirectByteLength) {
            if (hasExplicitCoalesce) {
              cmdBufferExecCoalesceOpts.byteLength = payload.byteLength;
              cmdBufferExecCoalesceOpts.coalescePresents = explicitCoalescePresents;
              result = processor.executeCommandBuffer(batchInput, cmdBufferExecCoalesceOpts);
            } else {
              cmdBufferExecOpts.byteLength = payload.byteLength;
              result = processor.executeCommandBuffer(batchInput, cmdBufferExecOpts);
            }
          } else if (hasExplicitCoalesce) {
            result = processor.executeCommandBuffer(
              batchInput,
              explicitCoalescePresents
                ? DRAIN_RING_REUSE_COALESCE_OPTS
                : DRAIN_RING_REUSE_NO_COALESCE_OPTS
            );
          } else {
            result = processor.executeCommandBuffer(batchInput, DRAIN_RING_REUSE_OPTS);
          }
        } finally {
          if (shouldRecycle) {
            if (processor._cachedCmdBuffer === rawBatchBuffer) {
              processor._cachedCmdBuffer = null;
              processor._cachedCmdView = null;
            }
            try {
              postMessage(
                { type: 'recycle-cmd-buffer', cmdBuffer: rawBatchBuffer },
                [rawBatchBuffer]
              );
            } catch (_) {
              // Ignore transfer errors if the buffer was detached or the channel closed.
            }
          } else if (
            isRawArrayBuffer &&
            rawBatchBuffer.byteLength > 4 * 1024 * 1024 &&
            processor._cachedCmdBuffer === rawBatchBuffer
          ) {
            processor._cachedCmdBuffer = null;
            processor._cachedCmdView = null;
          }
        }
        if (result.presents > 0) {
          if (prevFrames === 0 && result.frameCount >= 1) {
            notifyHandlerFirstPresent({
              type: 'first-present',
              firstPresent: true,
              source: 'command-buffer',
              frameIndex: 0,
              framesPresented: result.frameCount,
              timestamp: telemetryNow(),
              gpuAdapter: getActiveGpuAdapter(),
            });
          }
          postMessage({ frame: result.frameCount });
          maybeEmitFrameTelemetry(prevFrames, result.frameCount);
          pumpWorkerPrewarmBridge();
        }
      }
    } catch (err) {
      postMessage({ error: String(err) });
    }
    return RESOLVED_VOID_PROMISE;
  }

  return {
    handleMessage,
    enqueueCommandBatch(batchPayload) {
      if (extractRawBatchBuffer(batchPayload) !== null || batchPayload instanceof ArrayBuffer || ArrayBuffer.isView(batchPayload)) {
        pendingCommandBatches.push(batchPayload);
      }
      return pendingCommandBatches.length;
    },
    flushCommandQueue: flushPendingCommandBatches,
    get pendingCommandBatchCount() {
      return pendingCommandBatches.length;
    },
    get processor() {
      return processor;
    },
    get prewarmBridge() {
      return prewarmBridge;
    },
    get swapchain() {
      return (processor && processor.swapchain) || swapchain;
    },
    get ring() {
      return attachedRing;
    },
  };
}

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
