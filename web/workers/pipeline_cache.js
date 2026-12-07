'use strict';

// WebGPU RenderPipeline, ComputePipeline, and BindGroupLayout cache manager.
// Delegates key canonicalization / descriptor normalization to web/workers/pipeline_key_codec.js
// and WGSL/Tint validation retry, inter-stage patching, and diagnostics to web/workers/pipeline_wgsl_compat.js.
// UMD export for classic Web Workers (globalThis.PlayGta6PipelineCache) and Node.js (module.exports).
(function (root) {
  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (root && root[globalKey]) {
      return root[globalKey];
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
        if (root && root[globalKey]) {
          return root[globalKey];
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  function bindExtractedFn(mod, globalKey, fnName, standaloneFallback) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function deferredExtractedHelper() {
      const live =
        (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
        (root && root[globalKey]) ||
        null;
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(live, arguments);
      }
      if (typeof standaloneFallback === 'function') {
        return standaloneFallback.apply(null, arguments);
      }
      throw new Error(`${globalKey}.${fnName} is unavailable; load sibling worker helper scripts`);
    };
  }

  // Minimal 32-bit FNV-1a fallback used ONLY if pipeline_cache.js is loaded in a bare VM
  // sandbox without require/importScripts or preloaded PlayGta6PipelineKeyCodec.
  const STANDALONE_OPAQUE_IDS = new WeakMap();
  let standaloneNextOpaqueId = 1;
  const STANDALONE_HASH_STATE = { hi: 0xcbf29ce4, lo: 0x84222325 };

  function standaloneFnv1a64UpdateStr(state, str) {
    let hi = state.hi;
    let lo = state.lo;
    for (let i = 0; i < str.length; i += 1) {
      lo = (lo ^ (str.charCodeAt(i) & 0xff)) >>> 0;
      const t0 = (lo & 0xffff) * 0x1b3;
      const t1 = (lo >>> 16) * 0x1b3 + (t0 >>> 16);
      hi = (Math.imul(hi, 0x1b3) + ((lo << 8) >>> 0) + (t1 >>> 16)) >>> 0;
      lo = (((t1 & 0xffff) << 16) | (t0 & 0xffff)) >>> 0;
    }
    state.hi = hi;
    state.lo = lo;
  }

  function standaloneFnv1a64Hex(str) {
    const s = String(str);
    const state = STANDALONE_HASH_STATE;
    state.hi = 0xcbf29ce4;
    state.lo = 0x84222325;
    standaloneFnv1a64UpdateStr(state, s);
    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  function standaloneHashValue(state, val) {
    if (val === null) {
      standaloneFnv1a64UpdateStr(state, 'null;');
      return;
    }
    const t = typeof val;
    if (t === 'undefined') {
      standaloneFnv1a64UpdateStr(state, 'undef;');
      return;
    }
    if (t === 'boolean') {
      standaloneFnv1a64UpdateStr(state, val ? 'b:1;' : 'b:0;');
      return;
    }
    if (t === 'number') {
      const s = Object.is(val, -0) ? '0' : String(val);
      standaloneFnv1a64UpdateStr(state, 'n:');
      standaloneFnv1a64UpdateStr(state, s);
      standaloneFnv1a64UpdateStr(state, ';');
      return;
    }
    if (t === 'bigint') {
      standaloneFnv1a64UpdateStr(state, 'bi:');
      standaloneFnv1a64UpdateStr(state, val.toString(10));
      standaloneFnv1a64UpdateStr(state, ';');
      return;
    }
    if (t === 'string') {
      standaloneFnv1a64UpdateStr(state, 's:');
      standaloneFnv1a64UpdateStr(state, String(val.length));
      standaloneFnv1a64UpdateStr(state, ':');
      standaloneFnv1a64UpdateStr(state, val);
      standaloneFnv1a64UpdateStr(state, ';');
      return;
    }
    if (Array.isArray(val)) {
      standaloneFnv1a64UpdateStr(state, '[');
      for (let i = 0; i < val.length; i += 1) {
        standaloneHashValue(state, val[i]);
      }
      standaloneFnv1a64UpdateStr(state, '];');
      return;
    }
    if (t === 'object') {
      const keys = Object.keys(val);
      let dataCount = 0;
      for (let i = 0; i < keys.length; i += 1) {
        const v = val[keys[i]];
        if (v !== undefined && typeof v !== 'function') {
          keys[dataCount++] = keys[i];
        }
      }
      if (dataCount === 0) {
        let oid = STANDALONE_OPAQUE_IDS.get(val);
        if (oid === undefined) {
          oid = standaloneNextOpaqueId++;
          STANDALONE_OPAQUE_IDS.set(val, oid);
        }
        standaloneFnv1a64UpdateStr(state, 'oid:');
        standaloneFnv1a64UpdateStr(state, String(oid));
        standaloneFnv1a64UpdateStr(state, ';');
        return;
      }
      keys.length = dataCount;
      if (dataCount > 1) {
        keys.sort();
      }
      standaloneFnv1a64UpdateStr(state, '{');
      for (let i = 0; i < dataCount; i += 1) {
        const k = keys[i];
        standaloneFnv1a64UpdateStr(state, String(k.length));
        standaloneFnv1a64UpdateStr(state, ':');
        standaloneFnv1a64UpdateStr(state, k);
        standaloneFnv1a64UpdateStr(state, '=');
        standaloneHashValue(state, val[k]);
      }
      standaloneFnv1a64UpdateStr(state, '};');
      return;
    }
    standaloneFnv1a64UpdateStr(state, String(val));
  }

  function standaloneHashDescriptorKey(obj) {
    const state = STANDALONE_HASH_STATE;
    state.hi = 0xcbf29ce4;
    state.lo = 0x84222325;
    standaloneHashValue(state, obj);
    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  const keyCodec = resolveSiblingModule('PlayGta6PipelineKeyCodec', './pipeline_key_codec.js');
  const wgslCompat = resolveSiblingModule('PlayGta6PipelineWgslCompat', './pipeline_wgsl_compat.js');
  const compileGateMod = resolveSiblingModule(
    'PlayGta6CompileConcurrencyGate',
    './compile_concurrency_gate.js'
  );

  // Lazy resolver for shader_module_lru.js (avoids load-time importScripts side effects).
  let cachedShaderModuleLruMod = null;
  function resolveShaderModuleLruMod() {
    if (cachedShaderModuleLruMod !== null) {
      return cachedShaderModuleLruMod;
    }
    const mod = resolveSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js');
    if (mod) {
      cachedShaderModuleLruMod = mod;
    }
    return mod;
  }

  // Lazy resolver for bind_group_layout_guards.js (avoids load-time importScripts side effects).
  let cachedLayoutGuards = null;
  function resolveLayoutGuards() {
    if (cachedLayoutGuards !== null) {
      return cachedLayoutGuards;
    }
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (root && root.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_layout_guards.js');
        if (mod) {
          cachedLayoutGuards = mod;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./bind_group_layout_guards.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
        if (root && root.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  // Cache & orchestration defaults owned by pipeline_cache.js
  const DEFAULT_MAX_RENDER_PIPELINES = 2048;
  const DEFAULT_MAX_COMPUTE_PIPELINES = 1024;
  const DEFAULT_MAX_BIND_GROUP_LAYOUTS = 512;
  const DEFAULT_MAX_FAST_LOOKUP_ENTRIES = 2048;
  const DEFAULT_PREWARM_CONCURRENCY = 4;
  const DEFAULT_MAX_ERROR_HISTORY = 32;
  const DEFAULT_MAX_QUARANTINED_KEYS = 512;
  const DEFAULT_MAX_NEGATIVE_CACHE_ENTRIES = DEFAULT_MAX_QUARANTINED_KEYS;
  const DEFAULT_MAX_INTERSTAGE_MODULES = 512;
  const DEFAULT_MAX_INTERSTAGE_INTERFACE_CACHE = 2048;
  const DEFAULT_COMPILE_BUDGET_MS = 33.333;
  const DEFAULT_COMPILE_LATENCY_WINDOW_SIZE = 128;

  // Shared constants re-exported from pipeline_key_codec.js & pipeline_wgsl_compat.js
  const DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES =
    wgslCompat ? wgslCompat.DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES : 8 * 1024 * 1024;
  const MAX_PIPELINE_ERROR_MESSAGE_LENGTH =
    wgslCompat ? wgslCompat.MAX_PIPELINE_ERROR_MESSAGE_LENGTH : 512;
  const MAX_PIPELINE_ERROR_KEY_LENGTH =
    wgslCompat ? wgslCompat.MAX_PIPELINE_ERROR_KEY_LENGTH : 64;
  const DEFAULT_MAX_VERTEX_BUFFERS =
    keyCodec ? keyCodec.DEFAULT_MAX_VERTEX_BUFFERS : 8;
  const DEFAULT_MAX_VERTEX_ATTRIBUTES =
    keyCodec ? keyCodec.DEFAULT_MAX_VERTEX_ATTRIBUTES : 16;
  const DEFAULT_MAX_VERTEX_BUFFER_STRIDE =
    keyCodec ? keyCodec.DEFAULT_MAX_VERTEX_BUFFER_STRIDE : 2048;
  const DEFAULT_COLOR_FORMAT =
    keyCodec ? keyCodec.DEFAULT_COLOR_FORMAT : 'bgra8unorm';
  const FRAME1_VERTEX_STRIDE_24B =
    keyCodec ? keyCodec.FRAME1_VERTEX_STRIDE_24B : 24;
  const FRAME1_CBV_MIN_BINDING_SIZE =
    keyCodec ? keyCodec.FRAME1_CBV_MIN_BINDING_SIZE : 256;
  const SHADER_STAGE_BITS = keyCodec ? keyCodec.SHADER_STAGE_BITS : undefined;
  const VERTEX_FORMAT_BYTE_SIZES = keyCodec ? keyCodec.VERTEX_FORMAT_BYTE_SIZES : undefined;
  const FRAME1_VERTEX_LAYOUT_24B = keyCodec ? keyCodec.FRAME1_VERTEX_LAYOUT_24B : undefined;
  const FALLBACK_BIND_GROUP_ENTRIES = keyCodec ? keyCodec.FALLBACK_BIND_GROUP_ENTRIES : undefined;
  const DEFAULT_SAMPLER_DESCRIPTORS = keyCodec ? keyCodec.DEFAULT_SAMPLER_DESCRIPTORS : undefined;
  const WGPK_LABEL_RE =
    keyCodec && keyCodec.WGPK_LABEL_RE
      ? keyCodec.WGPK_LABEL_RE
      : /^wgpk:(?:vertex|fragment|compute):(0x[0-9a-f]{1,16})$/i;
  const U64_MASK = keyCodec && keyCodec.U64_MASK !== undefined ? keyCodec.U64_MASK : 0xffffffffffffffffn;
  const PIPELINE_FAILURE_REASON = wgslCompat ? wgslCompat.PIPELINE_FAILURE_REASON : undefined;

  // Key codec & descriptor normalization bindings (strictly identical references when loaded)
  const fnv1a64Hex = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'fnv1a64Hex', standaloneFnv1a64Hex);
  const formatHashHex64 = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'formatHashHex64');
  const normalizeShaderId = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeShaderId');
  const getRegisteredObjectId = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'getRegisteredObjectId');
  const setRegisteredObjectId = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'setRegisteredObjectId');
  const setRegisteredObjectIdDirect = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'setRegisteredObjectIdDirect');
  const getShaderModuleRegistryVersion = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'getShaderModuleRegistryVersion');
  const setFallbackPipelineLayoutProfile = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'setFallbackPipelineLayoutProfile');
  const resolveGpuHandleToken = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'resolveGpuHandleToken');
  const isFastRenderDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'isFastRenderDescriptor');
  const isFastComputeDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'isFastComputeDescriptor');
  const buildFastPipelineKey = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'buildFastPipelineKey');
  const hashDescriptorKey = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'hashDescriptorKey', standaloneHashDescriptorKey);
  const computeFastRenderIntHash = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'computeFastRenderIntHash');
  const computeFastComputeIntHash = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'computeFastComputeIntHash');
  const computeFastDescriptorHash = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'computeFastDescriptorHash');
  const captureRenderSnapshot = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'captureRenderSnapshot');
  const matchesRenderSnapshot = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'matchesRenderSnapshot');
  const captureComputeSnapshot = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'captureComputeSnapshot');
  const matchesComputeSnapshot = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'matchesComputeSnapshot');
  const normalizeVisibility = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeVisibility');
  const isRtArenaReflectionBinding = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'isRtArenaReflectionBinding');
  const normalizeReflectionBinding = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeReflectionBinding');
  const normalizeDefaultSamplerKind = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeDefaultSamplerKind');
  const buildDefaultSamplerDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'buildDefaultSamplerDescriptor');
  const isSrgbColorFormat = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'isSrgbColorFormat');
  const descriptorHasBlendState = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'descriptorHasBlendState');
  const descriptorHasSrgbTarget = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'descriptorHasSrgbTarget');
  const entryHasInlineSampler = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'entryHasInlineSampler');
  const descriptorHasInlineSampler = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'descriptorHasInlineSampler');
  const normalizeFallbackProfile = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeFallbackProfile');
  const detectModuleFallbackProfile = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'detectModuleFallbackProfile');
  const detectFallbackProfile = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'detectFallbackProfile');
  const getVertexFormatByteSize = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'getVertexFormatByteSize');
  const buildVertexBufferLayoutForStride = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'buildVertexBufferLayoutForStride');
  const normalizeVertexBufferLayouts = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeVertexBufferLayouts');
  const buildFallbackBindGroupLayoutDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'buildFallbackBindGroupLayoutDescriptor');
  const normalizeRenderPipelineDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeRenderPipelineDescriptor');
  const normalizeComputePipelineDescriptor = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'normalizeComputePipelineDescriptor');
  const hasRenderNormalizationOptions = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'hasRenderNormalizationOptions');
  const isDescriptorWrapper = bindExtractedFn(keyCodec, 'PlayGta6PipelineKeyCodec', 'isDescriptorWrapper');

  // WGSL/Tint compat, retry, inter-stage patching & diagnostics bindings
  const createEmptyQuarantineReasonCounts = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'createEmptyQuarantineReasonCounts');
  const classifyQuarantineReason = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'classifyQuarantineReason');
  const classifyPipelineErrorType = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'classifyPipelineErrorType');
  const sanitizePipelineErrorMessage = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'sanitizePipelineErrorMessage');
  const formatPipelineErrorRecord = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'formatPipelineErrorRecord');
  const canRetryRenderWithAutoLayout = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'canRetryRenderWithAutoLayout');
  const createRenderPipelineWithRetrySync = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'createRenderPipelineWithRetrySync');
  const createRenderPipelineWithRetryAsync = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'createRenderPipelineWithRetryAsync');
  const utf8ByteLength = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'utf8ByteLength');
  const detachShortString = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'detachShortString');
  const detachInterstageInterface = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'detachInterstageInterface');
  const inferShaderStageHint = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'inferShaderStageHint');
  const extractShaderInterstageSummary = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'extractShaderInterstageSummary');
  const removeGlobalShaderSource = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'removeGlobalShaderSource');
  const setGlobalShaderSourceDirect = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'setGlobalShaderSourceDirect');
  const deleteGlobalShaderSourceDirect = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'deleteGlobalShaderSourceDirect');
  const setShaderModuleSummaryDirect = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'setShaderModuleSummaryDirect');
  const getShaderModuleReflectionDirect = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getShaderModuleReflectionDirect');
  const setShaderModuleReflectionDirect = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'setShaderModuleReflectionDirect');
  const getModuleInterstageCacheEntry = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getModuleInterstageCacheEntry');
  const setModuleInterstageCacheEntry = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'setModuleInterstageCacheEntry');
  const deleteModuleInterstageCacheEntry = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'deleteModuleInterstageCacheEntry');
  const recordShaderModuleWgslMetadata = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'recordShaderModuleWgslMetadata');
  const registerShaderModuleReflection = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'registerShaderModuleReflection');
  const getRegisteredShaderModuleReflection = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getRegisteredShaderModuleReflection');
  const registerShaderModuleSource = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'registerShaderModuleSource');
  const releaseShaderModuleSource = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'releaseShaderModuleSource');
  const getRegisteredShaderModuleSummary = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getRegisteredShaderModuleSummary');
  const getRegisteredShaderModuleSource = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getRegisteredShaderModuleSource');
  const parseInterstageInterface = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'parseInterstageInterface');
  const analyzeInterstageCompatibilityFromInterfaces = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'analyzeInterstageCompatibilityFromInterfaces');
  const extractStageParamArray = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'extractStageParamArray');
  const computeInterstageLocationRemaps = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'computeInterstageLocationRemaps');
  const resolveSemanticRemapsFromOptions = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'resolveSemanticRemapsFromOptions');
  const computePsRemapPlanFromInterface = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'computePsRemapPlanFromInterface');
  const remapPsInputLocationsWgsl = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'remapPsInputLocationsWgsl');
  const buildSyntheticFullscreenVertexWgsl = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'buildSyntheticFullscreenVertexWgsl');
  const analyzeInterstageCompatibility = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'analyzeInterstageCompatibility');
  const patchInterstageWgsl = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'patchInterstageWgsl');
  const getColorTargetExpectedOutput = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'getColorTargetExpectedOutput');
  const parseFragmentOutputs = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'parseFragmentOutputs');
  const analyzeFragmentTargetCompatibility = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'analyzeFragmentTargetCompatibility');
  const patchFragmentTargetsWgsl = bindExtractedFn(wgslCompat, 'PlayGta6PipelineWgslCompat', 'patchFragmentTargetsWgsl');

  const PIPELINE_PRIORITY_TIERS = Object.freeze({
    CRITICAL: 'critical',
    HIGH: 'high',
    NORMAL: 'normal',
    LOW: 'low',
  });

  const PIPELINE_PRIORITY_RANKS = Object.freeze({
    low: 0,
    normal: 1,
    high: 2,
    critical: 3,
  });

  const PIPELINE_PRIORITY_ALIASES = Object.freeze({
    critical: 'critical',
    urgent: 'critical',
    demand: 'critical',
    drawn: 'critical',
    high: 'high',
    normal: 'normal',
    default: 'normal',
    medium: 'normal',
    low: 'low',
    background: 'low',
    prewarm: 'low',
    warmup: 'low',
    idle: 'low',
  });

  function defaultNow() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  /**
   * Associate a WebGPU object (e.g., `GPUShaderModule`, `GPUBindGroupLayout`, `GPUPipelineLayout`)
   * with a deterministic ID or WGPK 64-bit shader hash so `hashDescriptorKey` hashes it stably.
   *
   * @param {object} gpuObject
   * @param {bigint | number | string} id
   * @param {string} [wgslCode]
   * @param {object} [stageReflection]
   * @returns {string} Canonical registered ID token
   */
  function registerShaderModuleId(gpuObject, id, wgslCode, stageReflection) {
    if (!gpuObject || (typeof gpuObject !== 'object' && typeof gpuObject !== 'function')) {
      throw new TypeError('gpuObject must be an object');
    }
    const token = normalizeShaderId(id);
    setRegisteredObjectId(gpuObject, token);
    recordShaderModuleWgslMetadata(gpuObject, wgslCode, stageReflection);
    return token;
  }

  function validatePositiveInt(value, name) {
    if (!Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got: ${value}`);
    }
    return value;
  }

  function computeClampedHitRate(hits, misses) {
    const h = typeof hits === 'number' && Number.isFinite(hits) && hits > 0 ? hits : 0;
    const m = typeof misses === 'number' && Number.isFinite(misses) && misses > 0 ? misses : 0;
    const total = h + m;
    if (!(total > 0)) {
      return 0;
    }
    const rate = h / total;
    if (!Number.isFinite(rate)) {
      return 0;
    }
    return rate < 0 ? 0 : rate > 1 ? 1 : rate;
  }

  function validatePositiveNumber(value, name) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new RangeError(`${name} must be a finite positive number, got: ${value}`);
    }
    return value;
  }

  function validateNonNegativeInt(value, name) {
    if (!Number.isInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative integer, got: ${value}`);
    }
    return value;
  }

  /**
   * Normalize an optional pipeline priority hint (`'critical'`, `'high'`, `'normal'`, or `'low'`).
   * Unknown or omitted values resolve safely to `'normal'`.
   *
   * @param {string | null | undefined} priority
   * @returns {'critical' | 'high' | 'normal' | 'low'}
   */
  function normalizePipelinePriority(priority) {
    if (typeof priority !== 'string') {
      return PIPELINE_PRIORITY_TIERS.NORMAL;
    }
    const key = priority.trim().toLowerCase();
    if (key.length === 0) {
      return PIPELINE_PRIORITY_TIERS.NORMAL;
    }
    if (Object.prototype.hasOwnProperty.call(PIPELINE_PRIORITY_ALIASES, key)) {
      return PIPELINE_PRIORITY_ALIASES[key];
    }
    return PIPELINE_PRIORITY_TIERS.NORMAL;
  }

  function extractPriorityOption(options) {
    if (!options || typeof options !== 'object') {
      return null;
    }
    if (options.priority !== undefined && options.priority !== null) {
      return normalizePipelinePriority(options.priority);
    }
    if (options.priorityTier !== undefined && options.priorityTier !== null) {
      return normalizePipelinePriority(options.priorityTier);
    }
    if (options.drawn === true || options.demand === true) {
      return PIPELINE_PRIORITY_TIERS.CRITICAL;
    }
    if (options.warmup === true || options.prewarm === true) {
      return PIPELINE_PRIORITY_TIERS.LOW;
    }
    return null;
  }

  function percentileFromSorted(sorted, count, fraction) {
    if (count <= 0) {
      return 0;
    }
    const idx = Math.min(count - 1, Math.max(0, Math.ceil(fraction * count) - 1));
    return sorted[idx];
  }

  function resolvePsoPrewarmerModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6PsoPrewarmer) {
      return globalThis.PlayGta6PsoPrewarmer;
    }
    if (root && root.PlayGta6PsoPrewarmer) {
      return root.PlayGta6PsoPrewarmer;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./pso_prewarmer.js');
        if (mod && typeof mod.PsoPrewarmer === 'function') {
          return mod;
        }
      } catch (_err) {
        // Optional sibling module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./pso_prewarmer.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6PsoPrewarmer) {
          return globalThis.PlayGta6PsoPrewarmer;
        }
        if (root && root.PlayGta6PsoPrewarmer) {
          return root.PlayGta6PsoPrewarmer;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  /**
   * LRU-bounded WebGPU RenderPipeline, ComputePipeline, and BindGroupLayout cache
   * with async compilation in-flight promise deduplication, batch prewarm, fallback-safe
   * Frame-1 vertex/CBV layout normalization, structured error tracking, and telemetry.
   */
  class WebGpuPipelineCache {
    /**
     * @param {{
     *   device: GPUDevice,
     *   maxRenderPipelines?: number,
     *   maxComputePipelines?: number,
     *   maxBindGroupLayouts?: number,
     *   maxErrorHistory?: number,
     *   quarantineFailedKeys?: boolean,
     *   maxQuarantinedKeys?: number,
     *   defaultColorFormat?: string,
     *   onPipelineError?: (record: object) => void,
     *   now?: () => number,
     *   nowFn?: () => number,
     * }} options
     */
    constructor(options = {}) {
      if (!options || typeof options !== 'object') {
        throw new TypeError('WebGpuPipelineCache requires an options object with a WebGPU device');
      }
      if (!options.device || typeof options.device !== 'object') {
        throw new TypeError('WebGpuPipelineCache requires a valid GPUDevice in options.device');
      }

      this._device = options.device;
      this._maxRenderPipelines = validatePositiveInt(
        options.maxRenderPipelines !== undefined
          ? options.maxRenderPipelines
          : DEFAULT_MAX_RENDER_PIPELINES,
        'maxRenderPipelines'
      );
      this._maxComputePipelines = validatePositiveInt(
        options.maxComputePipelines !== undefined
          ? options.maxComputePipelines
          : DEFAULT_MAX_COMPUTE_PIPELINES,
        'maxComputePipelines'
      );
      this._maxBindGroupLayouts = validatePositiveInt(
        options.maxBindGroupLayouts !== undefined
          ? options.maxBindGroupLayouts
          : DEFAULT_MAX_BIND_GROUP_LAYOUTS,
        'maxBindGroupLayouts'
      );
      this._maxEntries =
        options.maxEntries !== undefined && options.maxEntries !== null
          ? validatePositiveInt(options.maxEntries, 'maxEntries')
          : null;
      this._maxFastLookupEntries = validatePositiveInt(
        options.maxFastLookupEntries !== undefined
          ? options.maxFastLookupEntries
          : DEFAULT_MAX_FAST_LOOKUP_ENTRIES,
        'maxFastLookupEntries'
      );
      this._compileBudgetMs =
        options.compileBudgetMs !== undefined
          ? validatePositiveNumber(options.compileBudgetMs, 'compileBudgetMs')
          : options.slowCompileBudgetMs !== undefined
            ? validatePositiveNumber(options.slowCompileBudgetMs, 'slowCompileBudgetMs')
            : DEFAULT_COMPILE_BUDGET_MS;
      this._compileLatencyWindowSize =
        options.compileLatencyWindowSize !== undefined
          ? validatePositiveInt(options.compileLatencyWindowSize, 'compileLatencyWindowSize')
          : options.latencyWindowSize !== undefined
            ? validatePositiveInt(options.latencyWindowSize, 'latencyWindowSize')
            : DEFAULT_COMPILE_LATENCY_WINDOW_SIZE;
      this._maxErrorHistory = validatePositiveInt(
        options.maxErrorHistory !== undefined
          ? options.maxErrorHistory
          : DEFAULT_MAX_ERROR_HISTORY,
        'maxErrorHistory'
      );

      if (
        options.quarantineFailedKeys !== undefined &&
        typeof options.quarantineFailedKeys !== 'boolean'
      ) {
        throw new TypeError('options.quarantineFailedKeys must be a boolean when provided');
      }
      if (
        options.enableNegativeCache !== undefined &&
        typeof options.enableNegativeCache !== 'boolean'
      ) {
        throw new TypeError('options.enableNegativeCache must be a boolean when provided');
      }
      this._quarantineFailedKeys =
        options.quarantineFailedKeys !== undefined
          ? options.quarantineFailedKeys
          : options.enableNegativeCache !== undefined
            ? options.enableNegativeCache
            : true;

      if (options.maxQuarantinedKeys !== undefined) {
        this._maxQuarantinedKeys = validatePositiveInt(
          options.maxQuarantinedKeys,
          'maxQuarantinedKeys'
        );
      } else if (options.maxNegativeCacheEntries !== undefined) {
        this._maxQuarantinedKeys = validatePositiveInt(
          options.maxNegativeCacheEntries,
          'maxNegativeCacheEntries'
        );
      } else {
        this._maxQuarantinedKeys = DEFAULT_MAX_QUARANTINED_KEYS;
      }

      if (options.now !== undefined && typeof options.now !== 'function') {
        throw new TypeError('options.now must be a function when provided');
      }
      if (options.nowFn !== undefined && typeof options.nowFn !== 'function') {
        throw new TypeError('options.nowFn must be a function when provided');
      }
      this._now = options.now || options.nowFn || defaultNow;

      if (
        options.onPipelineError !== undefined &&
        options.onPipelineError !== null &&
        typeof options.onPipelineError !== 'function'
      ) {
        throw new TypeError('options.onPipelineError must be a function when provided');
      }
      this._onPipelineError =
        typeof options.onPipelineError === 'function' ? options.onPipelineError : null;

      this._defaultColorFormat =
        typeof options.defaultColorFormat === 'string' && options.defaultColorFormat.length > 0
          ? options.defaultColorFormat
          : DEFAULT_COLOR_FORMAT;

      if (
        options.enableInterstagePatching !== undefined &&
        typeof options.enableInterstagePatching !== 'boolean'
      ) {
        throw new TypeError('options.enableInterstagePatching must be a boolean when provided');
      }
      this._enableInterstagePatching =
        options.enableInterstagePatching !== undefined ? options.enableInterstagePatching : true;

      if (options.maxInterstageModules !== undefined) {
        this._maxInterstageModules = validatePositiveInt(
          options.maxInterstageModules,
          'maxInterstageModules'
        );
      } else if (options.maxPatchedShaderModules !== undefined) {
        this._maxInterstageModules = validatePositiveInt(
          options.maxPatchedShaderModules,
          'maxPatchedShaderModules'
        );
      } else {
        this._maxInterstageModules = DEFAULT_MAX_INTERSTAGE_MODULES;
      }

      this._maxInterstageInterfaceCache = validatePositiveInt(
        options.maxInterstageInterfaceCache !== undefined
          ? options.maxInterstageInterfaceCache
          : DEFAULT_MAX_INTERSTAGE_INTERFACE_CACHE,
        'maxInterstageInterfaceCache'
      );

      const rawMaxWgslSourceBytes =
        options.maxRetainedWgslSourceBytes !== undefined
          ? options.maxRetainedWgslSourceBytes
          : options.maxWgslSourceBytes !== undefined
            ? options.maxWgslSourceBytes
            : DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES;
      this._maxRetainedWgslSourceBytes =
        rawMaxWgslSourceBytes === null
          ? DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES
          : validateNonNegativeInt(rawMaxWgslSourceBytes, 'maxRetainedWgslSourceBytes');

      const rawReleaseAfterLink =
        options.releaseWgslSourceAfterLink !== undefined
          ? options.releaseWgslSourceAfterLink
          : options.releaseSourceAfterLink;
      if (rawReleaseAfterLink !== undefined && typeof rawReleaseAfterLink !== 'boolean') {
        throw new TypeError('options.releaseWgslSourceAfterLink must be a boolean when provided');
      }
      this._releaseWgslSourceAfterLink = Boolean(rawReleaseAfterLink);

      const rawSourceProvider =
        options.wgslSourceProvider !== undefined
          ? options.wgslSourceProvider
          : options.resolveWgslSource !== undefined
            ? options.resolveWgslSource
            : options.getWgslSource !== undefined
              ? options.getWgslSource
              : options.wgslPackLoader !== undefined
                ? options.wgslPackLoader
                : options.shaderPack;
      if (
        rawSourceProvider !== undefined &&
        rawSourceProvider !== null &&
        typeof rawSourceProvider !== 'function' &&
        typeof rawSourceProvider !== 'object'
      ) {
        throw new TypeError(
          'options.wgslSourceProvider must be a function or pack loader object when provided'
        );
      }
      this._wgslSourceProvider =
        rawSourceProvider !== undefined && rawSourceProvider !== null ? rawSourceProvider : null;

      this._reflectionRegistry =
        options.reflectionRegistry && typeof options.reflectionRegistry === 'object'
          ? options.reflectionRegistry
          : options.reflectionSidecar && typeof options.reflectionSidecar === 'object'
            ? options.reflectionSidecar
            : options.reflection && typeof options.reflection === 'object'
              ? options.reflection
              : null;

      this._renderPipelines = new Map();
      this._computePipelines = new Map();
      this._bindGroupLayouts = new Map();
      this._lruMaps = [this._renderPipelines, this._computePipelines, this._bindGroupLayouts];
      this._interstagePatchedModules = new Map();
      const lruMod = resolveShaderModuleLruMod();
      this._shaderModuleLru =
        lruMod && typeof lruMod.ShaderModuleLru === 'function'
          ? new lruMod.ShaderModuleLru({ maxLive: this._maxInterstageModules })
          : null;
      this._overLimitBindGroupLayouts = 0;
      this._overLimitPipelineLayouts = 0;
      this._interstageInterfaceCache = new Map();
      this._wgslSourceLru = new Map();
      this._wgslSourceBytesRetained = 0;
      this._fastRenderLookup = new Map();
      this._fastComputeLookup = new Map();
      this._fastRenderIntHash = new Map();
      this._fastComputeIntHash = new Map();
      this._fastLookupMaps = [
        this._fastRenderLookup,
        this._fastComputeLookup,
        this._fastRenderIntHash,
        this._fastComputeIntHash,
      ];
      this._renderDescriptorMemo = new WeakMap();
      this._computeDescriptorMemo = new WeakMap();
      this._mruMapKeys = new WeakMap();
      this._layoutEntriesByObject = new WeakMap();
      this._stageLimitTracker = {
        totalSkips: 0,
        byCategory: {
          uniformBuffers: 0,
          storageBuffers: 0,
          sampledTextures: 0,
          samplers: 0,
          storageTextures: 0,
        },
        byStage: {
          vertex: 0,
          fragment: 0,
          compute: 0,
        },
        overflowKinds: new Map(),
        maxKinds: 64,
      };
      this._scratchStageLimitResult = {
        ok: true,
        stage: null,
        category: null,
        count: 0,
        limit: 0,
        reason: null,
      };
      this._scratchLimitGroups = [];
      this._fallbackPipelineLayouts = new Map();
      this._defaultSamplers = new Map();
      this._inFlightRender = new Map();
      this._inFlightCompute = new Map();
      this._inFlightPriorities = new Map();
      this._quarantinedKeys = new Map();
      this._quarantineHitsByReason = createEmptyQuarantineReasonCounts();
      this._quarantineFailuresByReason = createEmptyQuarantineReasonCounts();
      this._asyncPipelineCache =
        options.asyncPipelineCache && typeof options.asyncPipelineCache === 'object'
          ? options.asyncPipelineCache
          : null;
      this._activePrewarmQueues = new Set();
      this._psoPrewarmer = this._initPsoPrewarmer(options);
      this._compileGate = this._initCompileGate(options);
      this._drawnFirstPromotions = 0;
      this._generation = 0;
      this._shaderPackGeneration = 0;
      this._accessSeq = 0;
      this._hasNonDefaultPriority = false;
      this._cachedDeviceLimitsDevice = null;
      this._cachedDeviceVertexLimits = null;
      this._cachedBaseNormOpts = null;
      this._attachDeviceLostListener(this._device);

      // Pre-allocated rolling compile-latency window & reusable sort scratch buffer (zero-alloc percentiles).
      this._compileLatencyWindow = new Float64Array(this._compileLatencyWindowSize);
      this._compileLatencyScratch = new Float64Array(this._compileLatencyWindowSize);
      this._compileLatencyHead = 0;
      this._compileLatencyCount = 0;

      this._pipelineErrors = [];
      this._pipelineErrorSeq = 0;

      this._stats = {
        renderHits: 0,
        renderMisses: 0,
        computeHits: 0,
        computeMisses: 0,
        layoutHits: 0,
        layoutMisses: 0,
        inlineSamplerLayouts: 0,
        samplerHits: 0,
        samplerMisses: 0,
        fastLookupHits: 0,
        fastLookupMisses: 0,
        inFlightDedupes: 0,
        evictions: 0,
        reclaimedCount: 0,
        compileCount: 0,
        totalCompileMs: 0,
        maxCompileMs: 0,
        slowCompilesOverBudget: 0,
        quarantineHits: 0,
        negativeCacheEvictions: 0,
        fallbackNormalizedCount: 0,
        vertexLayoutNormalizedCount: 0,
        layoutNormalizedCount: 0,
        fallbackRecoveryCount: 0,
        pipelineErrorCount: 0,
        fallbackSamplersCreated: 0,
        fallbackSamplerBindingsSynthesized: 0,
        blendPipelineVariants: 0,
        srgbPipelineVariants: 0,
        interstagePatchedPipelines: 0,
        interstageFlatFixes: 0,
        interstageMissingLocationFixes: 0,
        interstageInterpolateFixes: 0,
        interstageTypeFixes: 0,
        interstageIntegerFlatFixes: 0,
        interstageLocationRemapFixes: 0,
        interstageSyntheticVsFixes: 0,
        interstageModuleCacheHits: 0,
        interstageModuleCacheMisses: 0,
        interstageModuleEvictions: 0,
        wgslSourceBytesReleased: 0,
        wgslSourceEvictions: 0,
        wgslSourceLazyFetches: 0,
      };
    }

    _storeRetainedWgslSource(shaderModule, wgslCode, stageHint = null) {
      const summary = extractShaderInterstageSummary(wgslCode, stageHint);
      if (summary) {
        setShaderModuleSummaryDirect(shaderModule, summary);
      }
      deleteModuleInterstageCacheEntry(shaderModule);

      const byteLength = summary ? summary.wgslByteLength : utf8ByteLength(wgslCode);
      const existing = this._wgslSourceLru.get(shaderModule);
      if (existing !== undefined) {
        this._wgslSourceLru.delete(shaderModule);
        this._wgslSourceBytesRetained = Math.max(0, this._wgslSourceBytesRetained - existing.byteLength);
      }
      removeGlobalShaderSource(shaderModule);

      const cap = this._maxRetainedWgslSourceBytes;
      if (cap === 0 || byteLength > cap) {
        deleteGlobalShaderSourceDirect(shaderModule);
        this._stats.wgslSourceBytesReleased += byteLength;
        this._stats.wgslSourceEvictions += 1;
        return false;
      }

      while (this._wgslSourceLru.size > 0 && this._wgslSourceBytesRetained + byteLength > cap) {
        const oldestMod = this._wgslSourceLru.keys().next().value;
        const oldest = this._wgslSourceLru.get(oldestMod);
        this._wgslSourceLru.delete(oldestMod);
        this._wgslSourceBytesRetained = Math.max(0, this._wgslSourceBytesRetained - oldest.byteLength);
        this._stats.wgslSourceBytesReleased += oldest.byteLength;
        this._stats.wgslSourceEvictions += 1;
        deleteGlobalShaderSourceDirect(oldestMod);
        removeGlobalShaderSource(oldestMod);
      }

      this._wgslSourceLru.set(shaderModule, { code: wgslCode, byteLength });
      this._wgslSourceBytesRetained += byteLength;
      setGlobalShaderSourceDirect(shaderModule, wgslCode);
      return true;
    }

    /**
     * Associate a `GPUShaderModule` with its WGPK 64-bit hash or numeric ID
     * (and optional WGSL source text) so descriptors referencing it hash deterministically
     * and participate in automatic VS<->PS inter-stage compatibility patching.
     *
     * @param {object} shaderModule
     * @param {bigint | number | string} hashOrId
     * @param {string} [wgslCode]
     * @param {object} [stageReflection]
     * @returns {string}
     */
    registerShaderModule(shaderModule, hashOrId, wgslCode, stageReflection) {
      if (!shaderModule || (typeof shaderModule !== 'object' && typeof shaderModule !== 'function')) {
        throw new TypeError('gpuObject must be an object');
      }
      const token = normalizeShaderId(hashOrId);
      setRegisteredObjectId(shaderModule, token);
      if (stageReflection && typeof stageReflection === 'object') {
        setShaderModuleReflectionDirect(shaderModule, stageReflection);
      }
      if (typeof wgslCode === 'string' && wgslCode.length > 0) {
        this._storeRetainedWgslSource(
          shaderModule,
          wgslCode,
          inferShaderStageHint(shaderModule, stageReflection)
        );
      }
      return token;
    }

    /**
     * Associate a `GPUShaderModule` with its stage reflection metadata (carrying optional FSSM
     * `vs_outputs` / `ps_inputs` semantic maps for SPI_PS_INPUT_CNTL `@location` remapping, #2085).
     *
     * @param {object} shaderModule
     * @param {object} stageReflection
     * @returns {object}
     */
    registerShaderModuleReflection(shaderModule, stageReflection) {
      return registerShaderModuleReflection(shaderModule, stageReflection);
    }

    /**
     * Attach or replace a `ReflectionRegistry` / parsed stage reflection sidecar so render
     * pipelines can automatically resolve `vs_outputs` / `ps_inputs` by WGPK shader hash (#2085).
     *
     * @param {object | null} registry
     */
    setReflectionRegistry(registry) {
      this._reflectionRegistry = registry && typeof registry === 'object' ? registry : null;
    }

    /**
     * Attach or replace a lazy WGSL source provider (callback `(shaderModule, context) => string | null`
     * or `WgslPackCache`/`WgslPack` instance with `.getWgsl(hash)`) used on demand when an evicted
     * shader actually requires inter-stage WGSL rewriting (#2162).
     *
     * @param {Function | object | null} provider
     */
    setWgslSourceProvider(provider) {
      if (
        provider !== undefined &&
        provider !== null &&
        typeof provider !== 'function' &&
        typeof provider !== 'object'
      ) {
        throw new TypeError('provider must be a function, pack loader object, or null');
      }
      this._wgslSourceProvider = provider || null;
    }

    /**
     * Associate a `GPUShaderModule` with its WGSL source text so render pipelines using it
     * can automatically detect and patch VS<->PS `@interpolate(flat)` / `@location(N)` mismatches.
     * Extracts compact inter-stage interface metadata immediately and retains raw WGSL source
     * within `maxRetainedWgslSourceBytes` (#2162).
     *
     * @param {object} shaderModule
     * @param {string} wgslCode
     * @returns {string}
     */
    registerShaderModuleSource(shaderModule, wgslCode) {
      if (
        !shaderModule ||
        (typeof shaderModule !== 'object' && typeof shaderModule !== 'function')
      ) {
        throw new TypeError('gpuShaderModule must be an object');
      }
      if (typeof wgslCode !== 'string' || wgslCode.length === 0) {
        throw new TypeError('wgslCode must be a non-empty string');
      }
      const refl = getShaderModuleReflectionDirect(shaderModule) || null;
      this._storeRetainedWgslSource(
        shaderModule,
        wgslCode,
        inferShaderStageHint(shaderModule, refl)
      );
      return wgslCode;
    }

    /**
     * Return the compact pre-extracted inter-stage interface summary for `shaderModule`, or `null`.
     *
     * @param {object} shaderModule
     * @returns {object | null}
     */
    getShaderModuleSummary(shaderModule) {
      return getRegisteredShaderModuleSummary(shaderModule);
    }

    /**
     * Release the retained raw WGSL source string for `shaderModule` while preserving its compact
     * parsed inter-stage interface summary (#2162).
     *
     * @param {object} shaderModule
     * @returns {boolean}
     */
    releaseShaderModuleSource(shaderModule) {
      if (
        !shaderModule ||
        (typeof shaderModule !== 'object' && typeof shaderModule !== 'function')
      ) {
        return false;
      }
      let released = false;
      const entry = this._wgslSourceLru.get(shaderModule);
      if (entry !== undefined) {
        this._wgslSourceLru.delete(shaderModule);
        this._wgslSourceBytesRetained = Math.max(0, this._wgslSourceBytesRetained - entry.byteLength);
        this._stats.wgslSourceBytesReleased += entry.byteLength;
        released = true;
      }
      const globalReleased = releaseShaderModuleSource(shaderModule);
      return released || globalReleased;
    }

    /**
     * Release all raw WGSL source strings currently retained by this pipeline cache while
     * preserving compact inter-stage interface summaries (#2162).
     *
     * @returns {{ releasedCount: number, bytesReleased: number }}
     */
    releaseAllShaderModuleSources() {
      let releasedCount = 0;
      let bytesReleased = 0;
      for (const [mod, entry] of this._wgslSourceLru.entries()) {
        releasedCount += 1;
        bytesReleased += entry.byteLength;
        deleteGlobalShaderSourceDirect(mod);
        removeGlobalShaderSource(mod);
      }
      this._wgslSourceLru.clear();
      this._wgslSourceBytesRetained = 0;
      if (bytesReleased > 0) {
        this._stats.wgslSourceBytesReleased += bytesReleased;
      }
      return { releasedCount, bytesReleased };
    }

    _fetchWgslFromLazyProvider(stage, moduleObj, opts) {
      const provider =
        opts && opts.wgslSourceProvider !== undefined
          ? opts.wgslSourceProvider
          : this._wgslSourceProvider;
      if (!provider || !moduleObj) {
        return null;
      }
      const hash = this._extractShaderHashForReflectionLookup(moduleObj);
      const idToken = getRegisteredObjectId(moduleObj) || null;
      let fetched = null;
      try {
        if (typeof provider === 'function') {
          fetched = provider(moduleObj, {
            stage,
            hash,
            hashHex: typeof hash === 'string' ? hash : null,
            idToken,
            module: moduleObj,
          });
        } else if (hash !== null) {
          if (typeof provider.getWgsl === 'function') {
            fetched = provider.getWgsl(hash, stage);
            if (!fetched) {
              fetched = provider.getWgsl(hash);
            }
          } else if (typeof provider.getSource === 'function') {
            fetched = provider.getSource(hash);
          } else if (typeof provider.getShaderSource === 'function') {
            fetched = provider.getShaderSource(hash, stage);
            if (!fetched) {
              fetched = provider.getShaderSource(hash);
            }
          }
        }
      } catch (_providerErr) {
        return null;
      }
      if (typeof fetched === 'string' && fetched.length > 0) {
        this._stats.wgslSourceLazyFetches += 1;
        return fetched;
      }
      return null;
    }

    _resolveInlineStageWgslSource(stage, rawDescriptor, opts) {
      if (stage === 'vertex') {
        if (opts && typeof opts.vsCode === 'string' && opts.vsCode.length > 0) return opts.vsCode;
        if (opts && typeof opts.vertexCode === 'string' && opts.vertexCode.length > 0) return opts.vertexCode;
        if (rawDescriptor) {
          if (typeof rawDescriptor.vsCode === 'string' && rawDescriptor.vsCode.length > 0) {
            return rawDescriptor.vsCode;
          }
          if (typeof rawDescriptor.vertexCode === 'string' && rawDescriptor.vertexCode.length > 0) {
            return rawDescriptor.vertexCode;
          }
          if (rawDescriptor.vertex && typeof rawDescriptor.vertex === 'object') {
            if (typeof rawDescriptor.vertex.code === 'string' && rawDescriptor.vertex.code.length > 0) {
              return rawDescriptor.vertex.code;
            }
            if (typeof rawDescriptor.vertex.wgsl === 'string' && rawDescriptor.vertex.wgsl.length > 0) {
              return rawDescriptor.vertex.wgsl;
            }
          }
        }
      } else if (stage === 'fragment') {
        if (opts && typeof opts.fsCode === 'string' && opts.fsCode.length > 0) return opts.fsCode;
        if (opts && typeof opts.psCode === 'string' && opts.psCode.length > 0) return opts.psCode;
        if (opts && typeof opts.fragmentCode === 'string' && opts.fragmentCode.length > 0) {
          return opts.fragmentCode;
        }
        if (rawDescriptor) {
          if (typeof rawDescriptor.fsCode === 'string' && rawDescriptor.fsCode.length > 0) {
            return rawDescriptor.fsCode;
          }
          if (typeof rawDescriptor.psCode === 'string' && rawDescriptor.psCode.length > 0) {
            return rawDescriptor.psCode;
          }
          if (typeof rawDescriptor.fragmentCode === 'string' && rawDescriptor.fragmentCode.length > 0) {
            return rawDescriptor.fragmentCode;
          }
          if (rawDescriptor.fragment && typeof rawDescriptor.fragment === 'object') {
            if (typeof rawDescriptor.fragment.code === 'string' && rawDescriptor.fragment.code.length > 0) {
              return rawDescriptor.fragment.code;
            }
            if (typeof rawDescriptor.fragment.wgsl === 'string' && rawDescriptor.fragment.wgsl.length > 0) {
              return rawDescriptor.fragment.wgsl;
            }
          }
        }
      }
      return null;
    }

    _resolveStageWgslSource(stage, moduleObj, rawDescriptor, opts, resolveOpts = null) {
      const inlineCode = this._resolveInlineStageWgslSource(stage, rawDescriptor, opts);
      if (inlineCode !== null) {
        return inlineCode;
      }

      if (moduleObj && (typeof moduleObj === 'object' || typeof moduleObj === 'function')) {
        const lruEntry = this._wgslSourceLru.get(moduleObj);
        if (lruEntry !== undefined) {
          if (this._wgslSourceLru.size > 1) {
            this._wgslSourceLru.delete(moduleObj);
            this._wgslSourceLru.set(moduleObj, lruEntry);
          }
          return lruEntry.code;
        }
      }

      const fromModule = getRegisteredShaderModuleSource(moduleObj);
      if (fromModule !== null) {
        return fromModule;
      }

      // If this is a known G34 built-in fallback module and ShaderFallbackRouter is loaded,
      // recover its template WGSL automatically so mixed fallback-VS + real-PS pairs still link cleanly.
      const fallbackProfile = detectModuleFallbackProfile(moduleObj);
      if (
        fallbackProfile !== null &&
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6ShaderFallbackRouter &&
        globalThis.PlayGta6ShaderFallbackRouter.BUILTIN_FALLBACK_PROFILES
      ) {
        const templates = globalThis.PlayGta6ShaderFallbackRouter.BUILTIN_FALLBACK_PROFILES[fallbackProfile];
        if (templates && typeof templates[stage] === 'string' && templates[stage].length > 0) {
          return templates[stage];
        }
      }

      if (!resolveOpts || resolveOpts.allowLazyProvider !== false) {
        const fromProvider = this._fetchWgslFromLazyProvider(stage, moduleObj, opts);
        if (fromProvider !== null) {
          return fromProvider;
        }
      }

      return null;
    }

    _resolveStageInterstageInterface(stage, moduleObj, inlineCode, entryPoint, rawDescriptor, opts) {
      const epKey = typeof entryPoint === 'string' && entryPoint.length > 0 ? entryPoint : '';
      if (inlineCode !== null) {
        return {
          iface: this._getCachedInterstageInterface(moduleObj, inlineCode, stage, epKey),
          code: inlineCode,
        };
      }

      // Prefer compact pre-extracted inter-stage summary (zero raw WGSL string required!).
      const summary = getRegisteredShaderModuleSummary(moduleObj);
      if (summary) {
        const summaryIface = stage === 'vertex' ? summary.vsInterface : summary.psInterface;
        if (
          summaryIface &&
          (epKey.length === 0 || summaryIface.entryPoint === epKey)
        ) {
          return { iface: summaryIface, code: null };
        }
      }

      const code = this._resolveStageWgslSource(stage, moduleObj, rawDescriptor, opts);
      if (!code) {
        return { iface: null, code: null };
      }
      return {
        iface: this._getCachedInterstageInterface(moduleObj, code, stage, epKey),
        code,
      };
    }

    _maybeReleaseLinkedPipelineSources(descriptor) {
      if (!this._releaseWgslSourceAfterLink || !descriptor || typeof descriptor !== 'object') {
        return;
      }
      if (descriptor.vertex && descriptor.vertex.module) {
        this.releaseShaderModuleSource(descriptor.vertex.module);
      }
      if (descriptor.fragment && descriptor.fragment.module) {
        this.releaseShaderModuleSource(descriptor.fragment.module);
      }
      if (descriptor.compute && descriptor.compute.module) {
        this.releaseShaderModuleSource(descriptor.compute.module);
      }
    }

    _getCachedInterstageInterface(moduleObj, wgslCode, stage, entryPoint) {
      const epKey = typeof entryPoint === 'string' && entryPoint.length > 0 ? entryPoint : '';
      const wgslLen = wgslCode.length;
      if (moduleObj && (typeof moduleObj === 'object' || typeof moduleObj === 'function')) {
        const modEntry = getModuleInterstageCacheEntry(moduleObj);
        if (
          modEntry !== undefined &&
          modEntry.wgslLen === wgslLen &&
          modEntry.stage === stage &&
          modEntry.epKey === epKey &&
          modEntry.wgslHead === wgslCode.slice(0, 48) &&
          modEntry.wgslTail === wgslCode.slice(-48)
        ) {
          return modEntry.parsed;
        }
      }

      // Key by stage + entryPoint + length + 64-bit FNV-1a hash without retaining the raw WGSL string (#1077).
      const wgslHash = fnv1a64Hex(wgslCode);
      const wgslHead = detachShortString(wgslCode.slice(0, 48));
      const wgslTail = detachShortString(wgslCode.slice(-48));
      const cacheKey = `${stage}:${epKey}:${wgslLen}:${wgslHash}`;
      const cached = this._interstageInterfaceCache.get(cacheKey);
      if (
        cached !== undefined &&
        cached.wgslLen === wgslLen &&
        cached.wgslHead === wgslHead &&
        cached.wgslTail === wgslTail
      ) {
        // Refresh LRU recency
        this._interstageInterfaceCache.delete(cacheKey);
        this._interstageInterfaceCache.set(cacheKey, cached);
        if (moduleObj && (typeof moduleObj === 'object' || typeof moduleObj === 'function')) {
          setModuleInterstageCacheEntry(moduleObj, {
            wgslLen,
            wgslHead,
            wgslTail,
            stage,
            epKey,
            parsed: cached.parsed,
          });
        }
        return cached.parsed;
      }

      const parsed = detachInterstageInterface(parseInterstageInterface(wgslCode, stage, epKey || null));
      this._interstageInterfaceCache.set(cacheKey, {
        wgslLen,
        wgslHead,
        wgslTail,
        parsed,
      });
      while (this._interstageInterfaceCache.size > this._maxInterstageInterfaceCache) {
        const oldestKey = this._interstageInterfaceCache.keys().next().value;
        this._interstageInterfaceCache.delete(oldestKey);
      }
      if (moduleObj && (typeof moduleObj === 'object' || typeof moduleObj === 'function')) {
        setModuleInterstageCacheEntry(moduleObj, {
          wgslLen,
          wgslHead,
          wgslTail,
          stage,
          epKey,
          parsed,
        });
      }
      return parsed;
    }

    _extractShaderHashForReflectionLookup(moduleObj) {
      if (!moduleObj || (typeof moduleObj !== 'object' && typeof moduleObj !== 'function')) {
        return null;
      }
      const direct =
        moduleObj.wgpkHash !== undefined
          ? moduleObj.wgpkHash
          : moduleObj.shaderHash !== undefined
            ? moduleObj.shaderHash
            : moduleObj.hashHex !== undefined
              ? moduleObj.hashHex
              : moduleObj.hash;
      if (typeof direct === 'bigint' || typeof direct === 'number') {
        return direct;
      }
      if (typeof direct === 'string' && direct.length > 0) {
        return direct;
      }
      const regToken = getRegisteredObjectId(moduleObj);
      if (typeof regToken === 'string') {
        const m = /^(?:str:|wgpk:|sh:|hex:|h:)?(0x[0-9a-fA-F]{1,16}|[0-9a-fA-F]{16})$/.exec(
          regToken
        );
        if (m) {
          return m[1];
        }
      }
      if (typeof moduleObj.label === 'string') {
        const m = WGPK_LABEL_RE.exec(moduleObj.label);
        if (m) {
          return m[1];
        }
      }
      return null;
    }

    _lookupReflectionStage(registry, hashKey) {
      if (!registry || typeof registry !== 'object' || hashKey === null || hashKey === undefined) {
        return null;
      }
      try {
        if (typeof registry.getStageReflection === 'function') {
          return registry.getStageReflection(hashKey) || null;
        }
        if (typeof registry.getStage === 'function') {
          return registry.getStage(hashKey) || null;
        }
        if (typeof registry.getShaderReflection === 'function') {
          return registry.getShaderReflection(hashKey) || null;
        }
        if (registry.stages instanceof Map && typeof hashKey === 'string') {
          return registry.stages.get(hashKey) || null;
        }
      } catch (_lookupErr) {
        return null;
      }
      return null;
    }

    _resolveStageParamMetadata(stage, moduleObj, rawDescriptor, opts) {
      const snakeKey = stage === 'vertex' ? 'vs_outputs' : 'ps_inputs';
      const camelKey = stage === 'vertex' ? 'vsOutputs' : 'psInputs';
      const reflKey = stage === 'vertex' ? 'vsReflection' : 'psReflection';
      const stageDescKey = stage === 'vertex' ? 'vertex' : 'fragment';

      if (opts && typeof opts === 'object') {
        const fromOpts =
          extractStageParamArray(opts[camelKey], snakeKey, camelKey) ||
          extractStageParamArray(opts[snakeKey], snakeKey, camelKey) ||
          extractStageParamArray(opts[reflKey], snakeKey, camelKey);
        if (fromOpts && fromOpts.length > 0) {
          return fromOpts;
        }
      }

      if (rawDescriptor && typeof rawDescriptor === 'object') {
        const fromDesc =
          extractStageParamArray(rawDescriptor[camelKey], snakeKey, camelKey) ||
          extractStageParamArray(rawDescriptor[snakeKey], snakeKey, camelKey) ||
          extractStageParamArray(rawDescriptor[reflKey], snakeKey, camelKey);
        if (fromDesc && fromDesc.length > 0) {
          return fromDesc;
        }
        const stageDesc = rawDescriptor[stageDescKey];
        if (stageDesc && typeof stageDesc === 'object') {
          const fromStageDesc =
            extractStageParamArray(stageDesc[camelKey], snakeKey, camelKey) ||
            extractStageParamArray(stageDesc[snakeKey], snakeKey, camelKey) ||
            extractStageParamArray(stageDesc.reflection, snakeKey, camelKey);
          if (fromStageDesc && fromStageDesc.length > 0) {
            return fromStageDesc;
          }
        }
      }

      const modRefl = getRegisteredShaderModuleReflection(moduleObj);
      const fromMod = extractStageParamArray(modRefl, snakeKey, camelKey);
      if (fromMod && fromMod.length > 0) {
        return fromMod;
      }

      const registry =
        opts && opts.reflectionRegistry && typeof opts.reflectionRegistry === 'object'
          ? opts.reflectionRegistry
          : this._reflectionRegistry;
      if (registry) {
        const hashKey = this._extractShaderHashForReflectionLookup(moduleObj);
        if (hashKey !== null) {
          const rec = this._lookupReflectionStage(registry, hashKey);
          const fromReg = extractStageParamArray(rec, snakeKey, camelKey);
          if (fromReg && fromReg.length > 0) {
            return fromReg;
          }
        }
      }

      return null;
    }

    _touchPatchedInterstageModule(patchKey, cachedMod) {
      this._interstagePatchedModules.delete(patchKey);
      this._interstagePatchedModules.set(patchKey, cachedMod);
      if (this._shaderModuleLru) {
        this._shaderModuleLru.touch(patchKey);
      }
      this._stats.interstageModuleCacheHits += 1;
    }

    _cachePatchedInterstageModule(patchKey, entry) {
      const wasEvicted = this._shaderModuleLru ? this._shaderModuleLru.wasEvicted(patchKey) : false;
      this._interstagePatchedModules.set(patchKey, entry);
      this._stats.interstageModuleCacheMisses += 1;
      if (this._shaderModuleLru) {
        if (wasEvicted) {
          this._shaderModuleLru.recordRematerialization(patchKey);
        } else {
          this._shaderModuleLru.touch(patchKey);
        }
        this._shaderModuleLru.evictIfNeeded(this._maxInterstageModules, null, (evictedKey) => {
          this._interstagePatchedModules.delete(evictedKey);
          this._stats.interstageModuleEvictions += 1;
        });
        return;
      }
      while (this._interstagePatchedModules.size > this._maxInterstageModules) {
        const oldestKey = this._interstagePatchedModules.keys().next().value;
        this._interstagePatchedModules.delete(oldestKey);
        this._stats.interstageModuleEvictions += 1;
      }
    }

    getShaderModuleLruStats() {
      return this._shaderModuleLru ? this._shaderModuleLru.getStats() : null;
    }

    _isNullOrPlaceholderVertexModule(vsModule, vsResolved) {
      if (!vsModule) return true;
      if (vsModule.isNullVertexModule === true || vsModule.isSyntheticNullVs === true) {
        return true;
      }
      if (vsResolved && (vsResolved.iface !== null || vsResolved.code !== null)) {
        return false;
      }
      const hashKey = this._extractShaderHashForReflectionLookup(vsModule);
      if (hashKey === 0 || hashKey === 0n) {
        return true;
      }
      if (typeof hashKey === 'string') {
        const cleaned = hashKey.trim().toLowerCase();
        if (cleaned === '0x0' || cleaned === '0x0000000000000000' || cleaned === '0000000000000000') {
          return true;
        }
      }
      return false;
    }

    _synthesizeNullVertexForFragment(effectiveDescriptor, rawDescriptor, opts) {
      if (!effectiveDescriptor || !effectiveDescriptor.fragment || !effectiveDescriptor.fragment.module) {
        return { descriptor: effectiveDescriptor, patched: false };
      }
      const fsModule = effectiveDescriptor.fragment.module;
      const fsEntryPoint = effectiveDescriptor.fragment.entryPoint;
      const vsEntryPoint =
        (effectiveDescriptor.vertex &&
          typeof effectiveDescriptor.vertex.entryPoint === 'string' &&
          effectiveDescriptor.vertex.entryPoint.length > 0 &&
          effectiveDescriptor.vertex.entryPoint) ||
        'vs_main';
      const inlineFsCode = this._resolveInlineStageWgslSource('fragment', rawDescriptor, opts);
      const psResolved = this._resolveStageInterstageInterface(
        'fragment',
        fsModule,
        inlineFsCode,
        fsEntryPoint,
        rawDescriptor,
        opts
      );
      if (!psResolved || !psResolved.iface) {
        return { descriptor: effectiveDescriptor, patched: false };
      }
      const psIface = psResolved.iface;
      const synth = buildSyntheticFullscreenVertexWgsl(psIface, {
        entryPoint: vsEntryPoint,
        zeroFillLocations: Boolean(opts && opts.zeroFillLocations === true),
      });
      const patchKey = `null-vs|${synth.entryPoint}|${synth.patchSignature}`;
      let cachedMod = this._interstagePatchedModules.get(patchKey);
      if (cachedMod !== undefined) {
        this._touchPatchedInterstageModule(patchKey, cachedMod);
      } else if (typeof this._device.createShaderModule === 'function') {
        let synthModule = null;
        try {
          synthModule = this._device.createShaderModule({
            label: `synthetic:null-vs:${synth.patchSignature}`,
            code: synth.wgsl,
          });
        } catch (_compileErr) {
          synthModule = null;
        }
        if (synthModule && (typeof synthModule === 'object' || typeof synthModule === 'function')) {
          setRegisteredObjectIdDirect(synthModule, `interstage:${patchKey}`);
          const synthSummary = extractShaderInterstageSummary(synth.wgsl, 'vertex');
          if (synthSummary) {
            setShaderModuleSummaryDirect(synthModule, synthSummary);
          }
          cachedMod = {
            module: synthModule,
            flatFixes: 0,
            interpolateFixes: 0,
            missingLocationFixes: synth.locationsSynthesized,
            typeFixes: 0,
            integerFlatFixes: 0,
            syntheticVs: true,
            patchSignature: synth.patchSignature,
          };
          this._cachePatchedInterstageModule(patchKey, cachedMod);
        }
      }
      if (!cachedMod) {
        return { descriptor: effectiveDescriptor, patched: false };
      }
      this._stats.interstagePatchedPipelines += 1;
      this._stats.interstageSyntheticVsFixes += 1;
      this._stats.interstageMissingLocationFixes += cachedMod.missingLocationFixes;
      const patchedDescriptor = {
        ...effectiveDescriptor,
        vertex: {
          ...(effectiveDescriptor.vertex && typeof effectiveDescriptor.vertex === 'object'
            ? effectiveDescriptor.vertex
            : {}),
          module: cachedMod.module,
          entryPoint: synth.entryPoint,
          buffers: [],
        },
      };
      return {
        descriptor: patchedDescriptor,
        patched: true,
        syntheticVs: true,
        patchSummary: cachedMod,
      };
    }

    _applyInterstageCompatibility(effectiveDescriptor, rawDescriptor, opts) {
      if (
        !this._enableInterstagePatching ||
        (opts && opts.enableInterstagePatching === false) ||
        !effectiveDescriptor ||
        !effectiveDescriptor.fragment ||
        !effectiveDescriptor.fragment.module
      ) {
        return { descriptor: effectiveDescriptor, patched: false };
      }

      // Null / missing VS module (#2405 fullscreen/UI/calibration pass compatibility):
      // synthesize a matching fullscreen-triangle VS instead of failing ValidateInterStageMatching.
      if (!effectiveDescriptor.vertex || !effectiveDescriptor.vertex.module) {
        return this._synthesizeNullVertexForFragment(effectiveDescriptor, rawDescriptor, opts);
      }

      const vsModule = effectiveDescriptor.vertex.module;
      const fsModule = effectiveDescriptor.fragment.module;
      const vsEntryPoint = effectiveDescriptor.vertex.entryPoint;
      const fsEntryPoint = effectiveDescriptor.fragment.entryPoint;

      const inlineVsCode = this._resolveInlineStageWgslSource('vertex', rawDescriptor, opts);
      const inlineFsCode = this._resolveInlineStageWgslSource('fragment', rawDescriptor, opts);

      const vsResolved = this._resolveStageInterstageInterface(
        'vertex',
        vsModule,
        inlineVsCode,
        vsEntryPoint,
        rawDescriptor,
        opts
      );
      if (!vsResolved.iface && this._isNullOrPlaceholderVertexModule(vsModule, vsResolved)) {
        return this._synthesizeNullVertexForFragment(effectiveDescriptor, rawDescriptor, opts);
      }
      const psResolved = this._resolveStageInterstageInterface(
        'fragment',
        fsModule,
        inlineFsCode,
        fsEntryPoint,
        rawDescriptor,
        opts
      );
      const vsIface = vsResolved.iface;
      const psIface = psResolved.iface;
      if (!vsIface || !psIface) {
        return { descriptor: effectiveDescriptor, patched: false };
      }

      let vsCode = vsResolved.code;
      let fsCode = psResolved.code;

      // 1. Optional FSSM OSG1 <-> ISG1 (SPI_PS_INPUT_CNTL) semantic @location remap (#2085, #2113).
      let nextFsModule = fsModule;
      let effectivePsCode = fsCode;
      let effectivePsIface = psIface;
      let psPatched = false;
      let locationRemapFixes = 0;

      const explicitRemaps =
        opts && opts.locationRemaps ? resolveSemanticRemapsFromOptions(opts) : null;
      const vsOutputsMeta =
        explicitRemaps && explicitRemaps.length > 0
          ? null
          : this._resolveStageParamMetadata('vertex', vsModule, rawDescriptor, opts);
      const psInputsMeta =
        explicitRemaps && explicitRemaps.length > 0
          ? null
          : this._resolveStageParamMetadata('fragment', fsModule, rawDescriptor, opts);
      const semanticRemaps =
        explicitRemaps && explicitRemaps.length > 0
          ? explicitRemaps
          : computeInterstageLocationRemaps(vsOutputsMeta, psInputsMeta);

      if (semanticRemaps.length > 0) {
        const remapPlan = computePsRemapPlanFromInterface(psIface, semanticRemaps, {
          vsInterface: vsIface,
          vsOutputs: vsOutputsMeta,
        });
        if (remapPlan && remapPlan.applicable && remapPlan.remapSignature) {
          const fsSummary = getRegisteredShaderModuleSummary(fsModule);
          const fsToken =
            resolveGpuHandleToken(fsModule) ||
            (fsSummary && fsSummary.wgslHash ? `wgsl:${fsSummary.wgslHash}` : null) ||
            (fsCode ? `wgsl:${fnv1a64Hex(fsCode)}` : null);
          const psPatchKey = fsToken
            ? `ps:${fsToken}|${psIface.entryPoint || 'fs_main'}|${remapPlan.remapSignature}`
            : null;
          let cachedPsMod = psPatchKey ? this._interstagePatchedModules.get(psPatchKey) : undefined;
          if (cachedPsMod !== undefined) {
            this._touchPatchedInterstageModule(psPatchKey, cachedPsMod);
            nextFsModule = cachedPsMod.module;
            if (cachedPsMod.remappedPsIface) {
              effectivePsIface = cachedPsMod.remappedPsIface;
            }
            psPatched = true;
            locationRemapFixes = cachedPsMod.locationRemapFixes;
          } else {
            if (!fsCode) {
              fsCode = this._resolveStageWgslSource('fragment', fsModule, rawDescriptor, opts, {
                allowLazyProvider: true,
              });
            }
            if (fsCode) {
              const psRemap = remapPsInputLocationsWgsl(fsCode, semanticRemaps, {
                psEntryPoint: fsEntryPoint,
                psInterface: psIface,
                vsInterface: vsIface,
                vsOutputs: vsOutputsMeta,
              });
              if (psRemap.patched) {
                const finalFsToken = fsToken || `wgsl:${fnv1a64Hex(fsCode)}`;
                const finalPsPatchKey =
                  psPatchKey ||
                  `ps:${finalFsToken}|${psIface.entryPoint || 'fs_main'}|${psRemap.remapSignature}`;
                cachedPsMod = this._interstagePatchedModules.get(finalPsPatchKey);
                if (cachedPsMod !== undefined) {
                  this._touchPatchedInterstageModule(finalPsPatchKey, cachedPsMod);
                } else if (typeof this._device.createShaderModule === 'function') {
                  const baseFsLabel =
                    typeof fsModule.label === 'string' && fsModule.label.length > 0
                      ? fsModule.label
                      : finalFsToken;
                  let patchedPsModule = null;
                  try {
                    patchedPsModule = this._device.createShaderModule({
                      label: `${baseFsLabel}:interstage-remap`,
                      code: psRemap.psCode,
                    });
                  } catch (_psCompileErr) {
                    patchedPsModule = null;
                  }
                  if (
                    patchedPsModule &&
                    (typeof patchedPsModule === 'object' || typeof patchedPsModule === 'function')
                  ) {
                    setRegisteredObjectIdDirect(patchedPsModule, `interstage:${finalPsPatchKey}`);
                    const remappedPsIface =
                      this._getCachedInterstageInterface(null, psRemap.psCode, 'fragment', fsEntryPoint) ||
                      psIface;
                    cachedPsMod = {
                      module: patchedPsModule,
                      locationRemapFixes: psRemap.locationRemapFixes,
                      patchSignature: psRemap.remapSignature,
                      remappedPsIface,
                    };
                    this._cachePatchedInterstageModule(finalPsPatchKey, cachedPsMod);
                  }
                }
                if (cachedPsMod !== undefined) {
                  nextFsModule = cachedPsMod.module;
                  effectivePsCode = psRemap.psCode;
                  effectivePsIface =
                    cachedPsMod.remappedPsIface ||
                    this._getCachedInterstageInterface(null, effectivePsCode, 'fragment', fsEntryPoint) ||
                    psIface;
                  psPatched = true;
                  locationRemapFixes = cachedPsMod.locationRemapFixes;
                }
              }
            }
          }
        }
      }

      // 2. Standard VS <-> PS @interpolate(flat) / missing-location / type compatibility patching.
      const analysis = analyzeInterstageCompatibilityFromInterfaces(vsIface, effectivePsIface);
      let nextVsModule = vsModule;
      let vsPatched = false;
      let cachedVsMod = null;
      let psIntegerFlatFixes = 0;

      const needsVsPatch = Boolean(
        analysis &&
          (analysis.needsVsPatch !== undefined
            ? analysis.needsVsPatch
            : analysis.needsPatch)
      );
      const needsPsFlatPatch = Boolean(
        analysis &&
          Array.isArray(analysis.psIntegerFlatFixes) &&
          analysis.psIntegerFlatFixes.length > 0
      );

      if (needsVsPatch) {
        const vsSummary = getRegisteredShaderModuleSummary(vsModule);
        const vsToken =
          resolveGpuHandleToken(vsModule) ||
          (vsSummary && vsSummary.wgslHash ? `wgsl:${vsSummary.wgslHash}` : null) ||
          (vsCode ? `wgsl:${fnv1a64Hex(vsCode)}` : null);
        const patchKey = vsToken
          ? `${vsToken}|${vsIface.entryPoint || 'vs_main'}|${analysis.patchSignature}`
          : null;

        let cachedMod = patchKey ? this._interstagePatchedModules.get(patchKey) : undefined;
        if (cachedMod !== undefined) {
          // Refresh LRU recency (zero raw WGSL fetch needed on patched-module cache hit!)
          this._touchPatchedInterstageModule(patchKey, cachedMod);
        } else if (typeof this._device.createShaderModule === 'function') {
          if (!vsCode) {
            vsCode = this._resolveStageWgslSource('vertex', vsModule, rawDescriptor, opts, {
              allowLazyProvider: true,
            });
          }
          if (vsCode) {
            const finalVsToken = vsToken || `wgsl:${fnv1a64Hex(vsCode)}`;
            const finalPatchKey =
              patchKey || `${finalVsToken}|${vsIface.entryPoint || 'vs_main'}|${analysis.patchSignature}`;
            const patchResult = patchInterstageWgsl(vsCode, effectivePsCode || '', {
              vsEntryPoint,
              psEntryPoint: fsEntryPoint,
              analysis,
            });
            if (patchResult.patched && patchResult.vsCode !== vsCode) {
              const baseLabel =
                typeof vsModule.label === 'string' && vsModule.label.length > 0
                  ? vsModule.label
                  : finalVsToken;
              const patchedLabel = `${baseLabel}:interstage`;

              let patchedModule = null;
              try {
                patchedModule = this._device.createShaderModule({
                  label: patchedLabel,
                  code: patchResult.vsCode,
                });
              } catch (_compileErr) {
                // Never fail pipeline creation solely due to speculative inter-stage patching.
                patchedModule = null;
              }
              if (
                patchedModule &&
                (typeof patchedModule === 'object' || typeof patchedModule === 'function')
              ) {
                // Register deterministic ID directly on the brand-new patchedModule without bumping
                // global shaderModuleRegistryVersion (avoids invalidating warm fast-lookup caches for
                // unrelated pipelines), and avoid pinning patched WGSL strings in WeakMap (#1077).
                setRegisteredObjectIdDirect(patchedModule, `interstage:${finalPatchKey}`);

                cachedMod = {
                  module: patchedModule,
                  flatFixes: patchResult.flatFixes,
                  interpolateFixes: patchResult.interpolateFixes,
                  missingLocationFixes: patchResult.missingLocationFixes,
                  typeFixes: patchResult.typeFixes,
                  integerFlatFixes: patchResult.integerFlatFixes,
                  patchSignature: patchResult.patchSignature,
                };
                this._cachePatchedInterstageModule(finalPatchKey, cachedMod);
              }
            }
          }
        }
        if (cachedMod !== undefined) {
          nextVsModule = cachedMod.module;
          vsPatched = true;
          cachedVsMod = cachedMod;
        }
      }

      if (needsPsFlatPatch && typeof this._device.createShaderModule === 'function') {
        if (!effectivePsCode) {
          effectivePsCode = this._resolveStageWgslSource('fragment', fsModule, rawDescriptor, opts, {
            allowLazyProvider: true,
          });
        }
        if (effectivePsCode) {
          const fsSummary = getRegisteredShaderModuleSummary(fsModule);
          const fsToken =
            resolveGpuHandleToken(nextFsModule) ||
            (fsSummary && fsSummary.wgslHash ? `wgsl:${fsSummary.wgslHash}` : null) ||
            `wgsl:${fnv1a64Hex(effectivePsCode)}`;
          const psFlatKey = `psflat:${fsToken}|${effectivePsIface.entryPoint || 'fs_main'}|${analysis.patchSignature}`;
          let cachedPsFlat = this._interstagePatchedModules.get(psFlatKey);
          if (cachedPsFlat !== undefined) {
            this._touchPatchedInterstageModule(psFlatKey, cachedPsFlat);
          } else {
            const psFlatResult = patchInterstageWgsl('', effectivePsCode, {
              vsEntryPoint,
              psEntryPoint: fsEntryPoint,
              analysis: { ...analysis, needsVsPatch: false },
            });
            if (psFlatResult.patched && psFlatResult.psCode !== effectivePsCode) {
              const baseFsLabel =
                typeof fsModule.label === 'string' && fsModule.label.length > 0
                  ? fsModule.label
                  : fsToken;
              let patchedPsFlatMod = null;
              try {
                patchedPsFlatMod = this._device.createShaderModule({
                  label: `${baseFsLabel}:interstage-flat`,
                  code: psFlatResult.psCode,
                });
              } catch (_psFlatErr) {
                patchedPsFlatMod = null;
              }
              if (
                patchedPsFlatMod &&
                (typeof patchedPsFlatMod === 'object' || typeof patchedPsFlatMod === 'function')
              ) {
                setRegisteredObjectIdDirect(patchedPsFlatMod, `interstage:${psFlatKey}`);
                cachedPsFlat = {
                  module: patchedPsFlatMod,
                  psIntegerFlatFixes: psFlatResult.psIntegerFlatFixes || analysis.psIntegerFlatFixes.length,
                  patchSignature: psFlatResult.patchSignature,
                };
                this._cachePatchedInterstageModule(psFlatKey, cachedPsFlat);
              }
            }
          }
          if (cachedPsFlat !== undefined) {
            nextFsModule = cachedPsFlat.module;
            psPatched = true;
            psIntegerFlatFixes = cachedPsFlat.psIntegerFlatFixes || 0;
          }
        }
      }

      if (!vsPatched && !psPatched) {
        return { descriptor: effectiveDescriptor, patched: false };
      }

      this._stats.interstagePatchedPipelines += 1;
      if (psPatched) {
        this._stats.interstageLocationRemapFixes += locationRemapFixes;
        if (psIntegerFlatFixes > 0) {
          this._stats.interstageIntegerFlatFixes += psIntegerFlatFixes;
        }
      }
      if (vsPatched && cachedVsMod) {
        this._stats.interstageFlatFixes += cachedVsMod.flatFixes;
        this._stats.interstageMissingLocationFixes += cachedVsMod.missingLocationFixes;
        this._stats.interstageInterpolateFixes += cachedVsMod.interpolateFixes;
        this._stats.interstageTypeFixes += cachedVsMod.typeFixes;
        this._stats.interstageIntegerFlatFixes += cachedVsMod.integerFlatFixes;
      }

      const patchedDescriptor = {
        ...effectiveDescriptor,
        ...(vsPatched
          ? {
              vertex: {
                ...effectiveDescriptor.vertex,
                module: nextVsModule,
              },
            }
          : {}),
        ...(psPatched
          ? {
              fragment: {
                ...effectiveDescriptor.fragment,
                module: nextFsModule,
              },
            }
          : {}),
      };

      return {
        descriptor: patchedDescriptor,
        patched: true,
        patchSummary: cachedVsMod || { locationRemapFixes },
      };
    }

    /**
     * Return a detailed snapshot of VS<->PS inter-stage compatibility patching and
     * bounded patched-module LRU cache telemetry.
     */
    getInterstageStats() {
      return {
        enabled: this._enableInterstagePatching,
        patchedPipelines: this._stats.interstagePatchedPipelines,
        flatFixes: this._stats.interstageFlatFixes,
        interpolateFixes: this._stats.interstageInterpolateFixes,
        missingLocationFixes: this._stats.interstageMissingLocationFixes,
        typeFixes: this._stats.interstageTypeFixes,
        integerFlatFixes: this._stats.interstageIntegerFlatFixes,
        locationRemapFixes: this._stats.interstageLocationRemapFixes,
        syntheticVsFixes: this._stats.interstageSyntheticVsFixes,
        patchedModuleCacheSize: this._interstagePatchedModules.size,
        maxPatchedModules: this._maxInterstageModules,
        moduleCacheHits: this._stats.interstageModuleCacheHits,
        moduleCacheMisses: this._stats.interstageModuleCacheMisses,
        moduleCacheEvictions: this._stats.interstageModuleEvictions,
        interfaceCacheSize: this._interstageInterfaceCache.size,
        maxInterfaceCache: this._maxInterstageInterfaceCache,
        wgslSourceBytesRetained: this._wgslSourceBytesRetained,
        wgslSourceBytesReleased: this._stats.wgslSourceBytesReleased,
        wgslSourceEvictions: this._stats.wgslSourceEvictions,
        wgslSourceLazyFetches: this._stats.wgslSourceLazyFetches,
        wgslSourceEntriesRetained: this._wgslSourceLru.size,
        maxRetainedWgslSourceBytes: this._maxRetainedWgslSourceBytes,
      };
    }

    _attachDeviceLostListener(device) {
      if (!device || !device.lost || typeof device.lost.then !== 'function') {
        return;
      }
      device.lost.then(
        () => {
          if (this._device === device) {
            this.onDeviceLost();
          }
        },
        () => {
          if (this._device === device) {
            this.onDeviceLost();
          }
        }
      );
    }

    _deviceVertexLimits() {
      const dev = this._device;
      const limits = dev && dev.limits;
      if (!limits || typeof limits !== 'object') {
        return {};
      }
      if (this._cachedDeviceLimitsDevice === dev && this._cachedDeviceVertexLimits !== null) {
        return this._cachedDeviceVertexLimits;
      }
      const out = {};
      if (Number.isInteger(limits.maxVertexBuffers) && limits.maxVertexBuffers > 0) {
        out.maxVertexBuffers = limits.maxVertexBuffers;
      }
      if (Number.isInteger(limits.maxVertexAttributes) && limits.maxVertexAttributes > 0) {
        out.maxVertexAttributes = limits.maxVertexAttributes;
      }
      if (
        Number.isInteger(limits.maxVertexBufferArrayStride) &&
        limits.maxVertexBufferArrayStride >= 4
      ) {
        out.maxVertexBufferArrayStride = limits.maxVertexBufferArrayStride;
      }
      this._cachedDeviceLimitsDevice = dev;
      this._cachedDeviceVertexLimits = out;
      return out;
    }

    _recordPipelineError(kind, err, details = {}) {
      this._stats.pipelineErrorCount += 1;
      this._pipelineErrorSeq += 1;

      const record = formatPipelineErrorRecord(
        this._pipelineErrorSeq,
        kind,
        err,
        details,
        this._now()
      );

      while (this._pipelineErrors.length >= this._maxErrorHistory) {
        this._pipelineErrors.shift();
      }
      this._pipelineErrors.push(record);

      if (this._onPipelineError) {
        try {
          this._onPipelineError({ ...record });
        } catch (_callbackErr) {
          // Never allow user error callback throws to disrupt pipeline cache error tracking.
        }
      }

      return record;
    }

    _recordNormalizationStats(norm) {
      if (!norm) return;
      if (norm.normalized) {
        this._stats.fallbackNormalizedCount += 1;
      }
      if (norm.vertexLayoutNormalized) {
        this._stats.vertexLayoutNormalizedCount += 1;
      }
      if (norm.layoutNormalized) {
        this._stats.layoutNormalizedCount += 1;
      }
    }

    _recordRenderVariantStats(descriptor) {
      if (descriptorHasBlendState(descriptor)) {
        this._stats.blendPipelineVariants += 1;
      }
      if (descriptorHasSrgbTarget(descriptor)) {
        this._stats.srgbPipelineVariants += 1;
      }
    }

    /**
     * Return a cached default fallback `GPUSampler` for the requested WebGPU sampler binding kind
     * (`'filtering'` linear clamp-to-edge, `'non-filtering'` nearest clamp-to-edge, or
     * `'comparison'` less-equal). Created lazily via `device.createSampler` and invalidated on
     * `clear()`, `reset()`, `onDeviceLost()`, and `setDevice()`.
     *
     * @param {'filtering' | 'non-filtering' | 'comparison' | string | null | undefined} [kind='filtering']
     * @returns {GPUSampler}
     */
    getOrCreateDefaultSampler(kind = 'filtering') {
      const canonical = normalizeDefaultSamplerKind(kind);
      const cached = this._defaultSamplers.get(canonical);
      if (cached !== undefined) {
        this._stats.samplerHits += 1;
        return cached;
      }
      if (typeof this._device.createSampler !== 'function') {
        throw new TypeError('device must provide a createSampler(descriptor) method');
      }

      this._stats.samplerMisses += 1;
      const descriptor = buildDefaultSamplerDescriptor(canonical);
      const key = `fallback-sampler:${canonical}`;
      let sampler;
      try {
        sampler = this._device.createSampler(descriptor);
      } catch (err) {
        this._recordPipelineError('sampler', err, { key });
        throw err;
      }

      if (!sampler || (typeof sampler !== 'object' && typeof sampler !== 'function')) {
        const emptyErr = new Error('createSampler returned empty sampler');
        this._recordPipelineError('sampler', emptyErr, { key });
        throw emptyErr;
      }

      setRegisteredObjectId(sampler, key);
      this._defaultSamplers.set(canonical, sampler);
      this._stats.fallbackSamplersCreated += 1;
      return sampler;
    }

    /**
     * Synthesize safe fallback `GPUSampler` bind-group entries for any sampler slot declared in
     * a bind-group layout or S6/S34 reflection group that does not already have an explicit static
     * or dynamic sampler bound in `existingEntries`. Does not mutate caller inputs.
     *
     * @param {Array<object> | { entries?: Array<object>, bindings?: Array<object> }} reflectionGroupOrEntries
     * @param {Iterable<{ binding: number, resource: unknown }>} [existingEntries=[]]
     * @returns {{
     *   entries: Array<{ binding: number, resource: unknown }>,
     *   synthesized: Array<{ binding: number, kind: 'filtering' | 'non-filtering' | 'comparison', resource: GPUSampler }>,
     *   synthesizedCount: number,
     * }}
     */
    synthesizeFallbackSamplerEntries(reflectionGroupOrEntries, existingEntries = []) {
      let layoutEntries;
      if (Array.isArray(reflectionGroupOrEntries)) {
        layoutEntries = reflectionGroupOrEntries;
      } else if (reflectionGroupOrEntries && typeof reflectionGroupOrEntries === 'object') {
        if (Array.isArray(reflectionGroupOrEntries.entries)) {
          layoutEntries = reflectionGroupOrEntries.entries;
        } else if (Array.isArray(reflectionGroupOrEntries.bindings)) {
          layoutEntries = reflectionGroupOrEntries.bindings;
        } else {
          throw new TypeError(
            'reflectionGroupOrEntries must be an array or an object with an "entries" or "bindings" array'
          );
        }
      } else {
        throw new TypeError('reflectionGroupOrEntries must be an array or object');
      }

      const byBinding = new Map();
      const boundSet = new Set();
      if (existingEntries !== null && existingEntries !== undefined) {
        for (const item of existingEntries) {
          if (!item || typeof item !== 'object') {
            continue;
          }
          if (!Number.isInteger(item.binding) || item.binding < 0) {
            continue;
          }
          if (item.resource !== undefined && item.resource !== null) {
            byBinding.set(item.binding, { ...item });
            boundSet.add(item.binding);
          }
        }
      }

      const synthesized = [];
      for (let i = 0; i < layoutEntries.length; i += 1) {
        const rawEntry = layoutEntries[i];
        if (!rawEntry || typeof rawEntry !== 'object' || isRtArenaReflectionBinding(rawEntry)) {
          continue;
        }
        const entry =
          rawEntry.layoutEntry && typeof rawEntry.layoutEntry === 'object'
            ? rawEntry.layoutEntry
            : rawEntry;
        const bindingIndex =
          Number.isInteger(entry.binding) && entry.binding >= 0 ? entry.binding : rawEntry.binding;
        if (
          !entry.sampler ||
          typeof entry.sampler !== 'object' ||
          !Number.isInteger(bindingIndex) ||
          bindingIndex < 0
        ) {
          continue;
        }
        if (boundSet.has(bindingIndex)) {
          continue;
        }
        const samplerKind = normalizeDefaultSamplerKind(entry.sampler.type);
        const sampler = this.getOrCreateDefaultSampler(samplerKind);
        byBinding.set(bindingIndex, { binding: bindingIndex, resource: sampler });
        boundSet.add(bindingIndex);
        synthesized.push({
          binding: bindingIndex,
          kind: samplerKind,
          resource: sampler,
        });
        this._stats.fallbackSamplerBindingsSynthesized += 1;
      }

      const entries = Array.from(byBinding.values()).sort((a, b) => a.binding - b.binding);
      return {
        entries,
        synthesized,
        synthesizedCount: synthesized.length,
      };
    }

    /**
     * Return shallow copies of sanitized pipeline creation errors retained in the bounded ring.
     *
     * @returns {Array<{
     *   seq: number,
     *   kind: string,
     *   errorType: string,
     *   key: string | null,
     *   fallbackProfile: string | null,
     *   recovered: boolean,
     *   message: string,
     *   timestampMs: number,
     * }>}
     */
    getPipelineErrors() {
      return this._pipelineErrors.map((entry) => ({ ...entry }));
    }

    /**
     * Clear the bounded pipeline creation error history ring while preserving cumulative error
     * counters and monotonic sequence numbers.
     */
    clearPipelineErrors() {
      this._pipelineErrors.length = 0;
    }

    /**
     * Return a cached group(0) `GPUBindGroupLayout` matching a G34 fallback profile
     * (`fullscreen_triangle_cbv`, `textured_quad_24b`, or `default`).
     *
     * @param {string | null | undefined} profile
     * @returns {GPUBindGroupLayout}
     */
    getOrCreateFallbackBindGroupLayout(profile) {
      const canonical = normalizeFallbackProfile(profile);
      const descriptor = buildFallbackBindGroupLayoutDescriptor(canonical);
      return this.getOrCreateBindGroupLayout(descriptor, `fallback-bgl:${canonical}`);
    }

    /**
     * Return a cached `GPUPipelineLayout` compatible with a G34 fallback profile, or `'auto'`
     * when `device.createPipelineLayout` is unavailable or fails validation.
     *
     * @param {string | null | undefined} profile
     * @returns {GPUPipelineLayout | 'auto'}
     */
    getOrCreateFallbackPipelineLayout(profile) {
      const canonical = normalizeFallbackProfile(profile);
      if (typeof this._device.createPipelineLayout !== 'function') {
        return 'auto';
      }

      const cached = this._fallbackPipelineLayouts.get(canonical);
      if (cached !== undefined) {
        return cached;
      }

      let bindGroupLayouts;
      if (canonical === 'default') {
        bindGroupLayouts = [];
      } else {
        const bgl = this.getOrCreateFallbackBindGroupLayout(canonical);
        if (!bgl) {
          return 'auto';
        }
        bindGroupLayouts = [bgl];
      }

      try {
        const layout = this._device.createPipelineLayout({
          label: `fallback-pl:${canonical}`,
          bindGroupLayouts,
        });
        if (layout && (typeof layout === 'object' || typeof layout === 'function')) {
          setRegisteredObjectId(layout, `fallback-pl:${canonical}`);
          setFallbackPipelineLayoutProfile(layout, canonical);
          this._fallbackPipelineLayouts.set(canonical, layout);
          return layout;
        }
        return 'auto';
      } catch (err) {
        this._recordPipelineError('pipeline-layout', err, {
          key: `fallback-pl:${canonical}`,
          fallbackProfile: canonical,
          recovered: true,
        });
        return 'auto';
      }
    }

    /**
     * Normalize a render pipeline descriptor using this cache's device vertex limits,
     * default color format, and optional explicit fallback `GPUPipelineLayout`.
     *
     * @param {GPURenderPipelineDescriptor} descriptor
     * @param {object} [options]
     */
    normalizeRenderDescriptor(descriptor, options) {
      const opts = options && typeof options === 'object' ? options : null;
      const detectedProfile = detectFallbackProfile(descriptor, opts || undefined);
      let fallbackLayout = opts ? opts.fallbackLayout : undefined;
      if (
        detectedProfile !== null &&
        opts &&
        opts.layoutMode === 'explicit' &&
        (fallbackLayout === undefined || fallbackLayout === null)
      ) {
        fallbackLayout = this.getOrCreateFallbackPipelineLayout(detectedProfile);
      }

      if (opts === null && fallbackLayout === undefined) {
        const dev = this._device;
        const devLimits = dev ? dev.limits : undefined;
        const devFeatures = dev ? dev.features : undefined;
        if (
          this._cachedBaseNormOpts === null ||
          this._cachedDeviceLimitsDevice !== dev ||
          this._cachedLimitsRef !== devLimits ||
          this._cachedFeaturesRef !== devFeatures
        ) {
          this._cachedDeviceLimitsDevice = null;
          this._cachedDeviceVertexLimits = null;
          const baseOpts = {
            ...this._deviceVertexLimits(),
            defaultColorFormat: this._defaultColorFormat,
          };
          if (devFeatures) {
            baseOpts.deviceFeatures = devFeatures;
          }
          this._cachedLimitsRef = devLimits;
          this._cachedFeaturesRef = devFeatures;
          this._cachedBaseNormOpts = baseOpts;
        }
        return normalizeRenderPipelineDescriptor(descriptor, this._cachedBaseNormOpts);
      }

      const mergedOpts = {
        ...this._deviceVertexLimits(),
        defaultColorFormat: this._defaultColorFormat,
        ...(this._device && this._device.features ? { deviceFeatures: this._device.features } : {}),
        ...(opts || {}),
      };
      if (fallbackLayout !== undefined) {
        mergedOpts.fallbackLayout = fallbackLayout;
      }
      return normalizeRenderPipelineDescriptor(descriptor, mergedOpts);
    }

    _resolveKey(descriptor, keyHint) {
      if (keyHint !== undefined && keyHint !== null) {
        if (typeof keyHint === 'string') {
          if (keyHint.length === 0) {
            throw new RangeError('keyHint string must not be empty');
          }
          return keyHint;
        }
        if (typeof keyHint === 'bigint') {
          return keyHint >= 0n && keyHint <= U64_MASK
            ? formatHashHex64(keyHint)
            : `bi:${keyHint.toString(10)}`;
        }
        if (typeof keyHint === 'number') {
          if (!Number.isFinite(keyHint)) {
            throw new RangeError(`keyHint number must be finite, got: ${keyHint}`);
          }
          return `num:${keyHint}`;
        }
        return hashDescriptorKey(keyHint);
      }
      return hashDescriptorKey(descriptor);
    }

    _promoteEntryPriority(entry, priority) {
      if (!entry || priority === null || priority === undefined) {
        return;
      }
      const rank = PIPELINE_PRIORITY_RANKS[priority];
      if (rank !== undefined && rank > entry.priorityRank) {
        entry.priority = priority;
        entry.priorityRank = rank;
        if (rank !== PIPELINE_PRIORITY_RANKS.normal) {
          this._hasNonDefaultPriority = true;
        }
      }
    }

    _recordInFlightPriority(kind, key, priority) {
      if (priority === null || priority === undefined) {
        return;
      }
      const mapKey = `${kind}:${key}`;
      const existing = this._inFlightPriorities.get(mapKey);
      if (
        existing === undefined ||
        PIPELINE_PRIORITY_RANKS[priority] > PIPELINE_PRIORITY_RANKS[existing]
      ) {
        this._inFlightPriorities.set(mapKey, priority);
      }
    }

    _consumeInFlightPriority(kind, key, basePriority) {
      if (this._inFlightPriorities.size === 0) {
        return basePriority;
      }
      const mapKey = `${kind}:${key}`;
      const promoted = this._inFlightPriorities.get(mapKey);
      if (promoted === undefined) {
        return basePriority;
      }
      this._inFlightPriorities.delete(mapKey);
      if (basePriority === null || basePriority === undefined) {
        return promoted;
      }
      return PIPELINE_PRIORITY_RANKS[promoted] > PIPELINE_PRIORITY_RANKS[basePriority]
        ? promoted
        : basePriority;
    }

    _clearInFlightPriority(kind, key) {
      if (this._inFlightPriorities.size === 0) {
        return;
      }
      this._inFlightPriorities.delete(`${kind}:${key}`);
    }

    _totalCachedEntries() {
      return this._renderPipelines.size + this._computePipelines.size + this._bindGroupLayouts.size;
    }

    _evictOneFromMap(map, excludeKey) {
      if (map.size === 0) {
        return false;
      }
      let victimKey;
      let victimEntry;

      if (!this._hasNonDefaultPriority) {
        for (const [k, entry] of map.entries()) {
          if (k === excludeKey) {
            continue;
          }
          victimKey = k;
          victimEntry = entry;
          break;
        }
      } else {
        let bestRank = Infinity;
        for (const [k, entry] of map.entries()) {
          if (k === excludeKey) {
            continue;
          }
          const rank = entry.priorityRank;
          if (rank < bestRank) {
            bestRank = rank;
            victimKey = k;
            victimEntry = entry;
            if (bestRank === PIPELINE_PRIORITY_RANKS.low) {
              break;
            }
          }
        }
      }

      if (victimKey === undefined) {
        return false;
      }
      if (victimEntry !== undefined) {
        victimEntry.alive = false;
        victimEntry.value = null;
      }
      map.delete(victimKey);
      this._stats.evictions += 1;
      this._stats.reclaimedCount += 1;
      return true;
    }

    _evictOneAcrossAllMaps(excludeMap, excludeKey, maxAllowedRank) {
      const maps = this._lruMaps;
      let bestMap = null;
      let bestKey;
      let bestEntry = null;
      let bestRank = Infinity;
      let bestSeq = Infinity;

      for (let i = 0; i < maps.length; i += 1) {
        const map = maps[i];
        if (map.size === 0) {
          continue;
        }
        if (!this._hasNonDefaultPriority) {
          if (PIPELINE_PRIORITY_RANKS.normal > maxAllowedRank) {
            continue;
          }
          for (const [k, entry] of map.entries()) {
            if (map === excludeMap && k === excludeKey) {
              continue;
            }
            if (entry.accessSeq < bestSeq) {
              bestMap = map;
              bestKey = k;
              bestEntry = entry;
              bestRank = entry.priorityRank;
              bestSeq = entry.accessSeq;
            }
            break;
          }
          continue;
        }

        let mapBestRank = maxAllowedRank + 1;
        for (const [k, entry] of map.entries()) {
          if (map === excludeMap && k === excludeKey) {
            continue;
          }
          const rank = entry.priorityRank;
          if (rank < mapBestRank) {
            mapBestRank = rank;
            if (
              rank < bestRank ||
              (rank === bestRank && entry.accessSeq < bestSeq)
            ) {
              bestMap = map;
              bestKey = k;
              bestEntry = entry;
              bestRank = rank;
              bestSeq = entry.accessSeq;
            }
            if (rank === PIPELINE_PRIORITY_RANKS.low) {
              break;
            }
          }
        }
      }

      if (bestMap === null || bestKey === undefined) {
        return false;
      }
      if (bestEntry !== null) {
        bestEntry.alive = false;
        bestEntry.value = null;
      }
      bestMap.delete(bestKey);
      this._stats.evictions += 1;
      this._stats.reclaimedCount += 1;
      return true;
    }

    _enforceMaxEntries(excludeMap, excludeKey) {
      if (this._maxEntries === null) {
        return 0;
      }
      let removed = 0;
      while (this._totalCachedEntries() > this._maxEntries) {
        if (
          !this._evictOneAcrossAllMaps(
            excludeMap,
            excludeKey,
            PIPELINE_PRIORITY_RANKS.critical
          )
        ) {
          break;
        }
        removed += 1;
      }
      return removed;
    }

    _touchMapTail(map, key, value) {
      if (map.size > 1 && this._mruMapKeys.get(map) !== key) {
        map.delete(key);
        map.set(key, value);
      }
      this._mruMapKeys.set(map, key);
    }

    _getLruEntry(map, key, priority = null) {
      const entry = map.get(key);
      if (entry === undefined) {
        return undefined;
      }
      entry.lastAccessedAt = this._now();
      entry.accessSeq = ++this._accessSeq;
      if (priority !== null && priority !== undefined) {
        this._promoteEntryPriority(entry, priority);
      }
      this._touchMapTail(map, key, entry);
      return entry;
    }

    _getLru(map, key, priority = null) {
      const entry = this._getLruEntry(map, key, priority);
      return entry !== undefined ? entry.value : undefined;
    }

    _setLru(map, key, value, compileMs, maxSize, priority = null) {
      const ts = this._now();
      const canonicalPriority =
        priority !== null && priority !== undefined
          ? normalizePipelinePriority(priority)
          : PIPELINE_PRIORITY_TIERS.NORMAL;
      const priorityRank = PIPELINE_PRIORITY_RANKS[canonicalPriority];
      if (priorityRank !== PIPELINE_PRIORITY_RANKS.normal) {
        this._hasNonDefaultPriority = true;
      }
      const prev = map.get(key);
      if (prev !== undefined) {
        prev.alive = false;
        prev.value = null;
        map.delete(key);
      }
      const entry = {
        value,
        createdAt: ts,
        lastAccessedAt: ts,
        accessSeq: ++this._accessSeq,
        compileMs,
        priority: canonicalPriority,
        priorityRank,
        alive: true,
      };
      map.set(key, entry);
      this._mruMapKeys.set(map, key);
      while (map.size > maxSize) {
        if (!this._evictOneFromMap(map, key)) {
          break;
        }
      }
      if (this._maxEntries !== null) {
        this._enforceMaxEntries(map, key);
      }
      return entry;
    }

    _invalidateFastLookups() {
      this._fastRenderLookup.clear();
      this._fastComputeLookup.clear();
      this._fastRenderIntHash.clear();
      this._fastComputeIntHash.clear();
      this._mruMapKeys.delete(this._fastRenderLookup);
      this._mruMapKeys.delete(this._fastComputeLookup);
      this._mruMapKeys.delete(this._fastRenderIntHash);
      this._mruMapKeys.delete(this._fastComputeIntHash);
      this._renderDescriptorMemo = new WeakMap();
      this._computeDescriptorMemo = new WeakMap();
    }

    _isValidFastKey(fastKey) {
      if (typeof fastKey === 'string') {
        return fastKey.length > 0;
      }
      if (typeof fastKey === 'number') {
        return Number.isFinite(fastKey);
      }
      return typeof fastKey === 'bigint';
    }

    _touchBackingLru(lruMap, canonicalKey, entry, priority = null) {
      entry.lastAccessedAt = this._now();
      entry.accessSeq = ++this._accessSeq;
      if (priority !== null && priority !== undefined) {
        this._promoteEntryPriority(entry, priority);
      }
      this._touchMapTail(lruMap, canonicalKey, entry);
    }

    _setFastLookup(map, fastKey, canonicalKey, entry) {
      if (!entry || !entry.alive || !this._isValidFastKey(fastKey)) {
        return;
      }
      const normalizedKey = typeof fastKey === 'number' && fastKey === 0 ? 0 : fastKey;
      if (map.has(normalizedKey)) {
        map.delete(normalizedKey);
      }
      map.set(normalizedKey, {
        canonicalKey,
        entry,
        generation: this._generation,
      });
      this._mruMapKeys.set(map, normalizedKey);
      while (map.size > this._maxFastLookupEntries) {
        const oldestKey = map.keys().next().value;
        map.delete(oldestKey);
      }
    }

    _getFastLookup(map, lruMap, fastKey, priority = null) {
      const normalizedKey = typeof fastKey === 'number' && fastKey === 0 ? 0 : fastKey;
      const rec = map.get(normalizedKey);
      if (rec === undefined) {
        return undefined;
      }
      if (rec.generation !== this._generation || !rec.entry.alive) {
        map.delete(normalizedKey);
        return undefined;
      }
      this._touchMapTail(map, normalizedKey, rec);
      this._touchBackingLru(lruMap, rec.canonicalKey, rec.entry, priority);
      return rec.entry.value;
    }

    _setFastIntHash(map, intHash, canonicalKey, entry, snapshot) {
      if (intHash === null || !entry || !entry.alive || !snapshot) {
        return;
      }
      if (map.has(intHash)) {
        map.delete(intHash);
      }
      map.set(intHash, {
        canonicalKey,
        entry,
        generation: this._generation,
        regVer: getShaderModuleRegistryVersion(),
        snapshot,
      });
      this._mruMapKeys.set(map, intHash);
      while (map.size > this._maxFastLookupEntries) {
        const oldestKey = map.keys().next().value;
        map.delete(oldestKey);
      }
    }

    _tryFastRenderLookupByDescriptor(descriptor, priority = null) {
      if (!descriptor || typeof descriptor !== 'object') {
        return undefined;
      }
      const memo = this._renderDescriptorMemo.get(descriptor);
      if (memo !== undefined) {
        if (
          memo.generation === this._generation &&
          memo.entry.alive &&
          memo.regVer === getShaderModuleRegistryVersion() &&
          matchesRenderSnapshot(descriptor, memo.snapshot)
        ) {
          this._touchBackingLru(this._renderPipelines, memo.canonicalKey, memo.entry, priority);
          return memo.entry.value;
        }
        this._renderDescriptorMemo.delete(descriptor);
      }

      if (this._fastRenderIntHash.size === 0) {
        return undefined;
      }
      const intHash = computeFastRenderIntHash(descriptor);
      if (intHash === null) {
        return undefined;
      }
      const rec = this._fastRenderIntHash.get(intHash);
      if (rec === undefined) {
        return undefined;
      }
      if (
        rec.generation !== this._generation ||
        !rec.entry.alive ||
        rec.regVer !== getShaderModuleRegistryVersion()
      ) {
        this._fastRenderIntHash.delete(intHash);
        return undefined;
      }
      if (!matchesRenderSnapshot(descriptor, rec.snapshot)) {
        return undefined;
      }
      this._touchMapTail(this._fastRenderIntHash, intHash, rec);
      this._touchBackingLru(this._renderPipelines, rec.canonicalKey, rec.entry, priority);
      this._renderDescriptorMemo.set(descriptor, rec);
      return rec.entry.value;
    }

    _tryFastComputeLookupByDescriptor(descriptor, priority = null) {
      if (!descriptor || typeof descriptor !== 'object') {
        return undefined;
      }
      const memo = this._computeDescriptorMemo.get(descriptor);
      if (memo !== undefined) {
        if (
          memo.generation === this._generation &&
          memo.entry.alive &&
          memo.regVer === getShaderModuleRegistryVersion() &&
          matchesComputeSnapshot(descriptor, memo.snapshot)
        ) {
          this._touchBackingLru(this._computePipelines, memo.canonicalKey, memo.entry, priority);
          return memo.entry.value;
        }
        this._computeDescriptorMemo.delete(descriptor);
      }

      if (this._fastComputeIntHash.size === 0) {
        return undefined;
      }
      const intHash = computeFastComputeIntHash(descriptor);
      if (intHash === null) {
        return undefined;
      }
      const rec = this._fastComputeIntHash.get(intHash);
      if (rec === undefined) {
        return undefined;
      }
      if (
        rec.generation !== this._generation ||
        !rec.entry.alive ||
        rec.regVer !== getShaderModuleRegistryVersion()
      ) {
        this._fastComputeIntHash.delete(intHash);
        return undefined;
      }
      if (!matchesComputeSnapshot(descriptor, rec.snapshot)) {
        return undefined;
      }
      this._touchMapTail(this._fastComputeIntHash, intHash, rec);
      this._touchBackingLru(this._computePipelines, rec.canonicalKey, rec.entry, priority);
      this._computeDescriptorMemo.set(descriptor, rec);
      return rec.entry.value;
    }

    _populateFastRenderEntry(rawDescriptor, norm, canonicalKey, keyHint, opts, entry) {
      if (!entry || !entry.alive) {
        return;
      }
      this._setFastLookup(this._fastRenderLookup, canonicalKey, canonicalKey, entry);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        this._setFastLookup(this._fastRenderLookup, keyHint, canonicalKey, entry);
      }
      const hasCustomOpts = hasRenderNormalizationOptions(opts);
      if ((keyHint === undefined || keyHint === null) && !hasCustomOpts && rawDescriptor) {
        if (isFastRenderDescriptor(rawDescriptor)) {
          const snapshot = captureRenderSnapshot(rawDescriptor);
          if (snapshot !== null) {
            const memoRec = {
              canonicalKey,
              entry,
              generation: this._generation,
              regVer: getShaderModuleRegistryVersion(),
              snapshot,
            };
            this._renderDescriptorMemo.set(rawDescriptor, memoRec);
            if (!norm.normalized && norm.fallbackProfile === null) {
              const intHash = computeFastRenderIntHash(rawDescriptor);
              if (intHash !== null) {
                this._setFastIntHash(
                  this._fastRenderIntHash,
                  intHash,
                  canonicalKey,
                  entry,
                  snapshot
                );
              }
            }
          }
        }
      }
    }

    _populateFastComputeEntry(rawDescriptor, norm, canonicalKey, keyHint, entry) {
      if (!entry || !entry.alive) {
        return;
      }
      this._setFastLookup(this._fastComputeLookup, canonicalKey, canonicalKey, entry);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        this._setFastLookup(this._fastComputeLookup, keyHint, canonicalKey, entry);
      }
      if ((keyHint === undefined || keyHint === null) && rawDescriptor) {
        if (isFastComputeDescriptor(rawDescriptor)) {
          const snapshot = captureComputeSnapshot(rawDescriptor);
          if (snapshot !== null) {
            const memoRec = {
              canonicalKey,
              entry,
              generation: this._generation,
              regVer: getShaderModuleRegistryVersion(),
              snapshot,
            };
            this._computeDescriptorMemo.set(rawDescriptor, memoRec);
            if (!norm.normalized) {
              const intHash = computeFastComputeIntHash(rawDescriptor);
              if (intHash !== null) {
                this._setFastIntHash(
                  this._fastComputeIntHash,
                  intHash,
                  canonicalKey,
                  entry,
                  snapshot
                );
              }
            }
          }
        }
      }
    }

    _recordCompileTiming(compileMs) {
      const durationMs =
        typeof compileMs === 'number' && Number.isFinite(compileMs) && compileMs > 0
          ? compileMs
          : 0;
      this._stats.compileCount += 1;
      this._stats.totalCompileMs += durationMs;
      if (durationMs > this._stats.maxCompileMs) {
        this._stats.maxCompileMs = durationMs;
      }
      this._compileLatencyWindow[this._compileLatencyHead] = durationMs;
      this._compileLatencyHead = (this._compileLatencyHead + 1) % this._compileLatencyWindowSize;
      if (this._compileLatencyCount < this._compileLatencyWindowSize) {
        this._compileLatencyCount += 1;
      }
      if (durationMs > this._compileBudgetMs) {
        this._stats.slowCompilesOverBudget += 1;
      }
    }

    _computeCompileLatencyStats() {
      const slowCompilesOverBudget =
        typeof this._stats.slowCompilesOverBudget === 'number' &&
        Number.isFinite(this._stats.slowCompilesOverBudget) &&
        this._stats.slowCompilesOverBudget > 0
          ? this._stats.slowCompilesOverBudget
          : 0;
      const count = this._compileLatencyCount;
      if (count <= 0) {
        return {
          p50Ms: 0,
          p95Ms: 0,
          maxMs: 0,
          slowCompilesOverBudget,
          budgetMs: this._compileBudgetMs,
          sampleCount: 0,
          windowSize: this._compileLatencyWindowSize,
        };
      }
      const ring = this._compileLatencyWindow;
      const scratch = this._compileLatencyScratch;
      for (let i = 0; i < count; i += 1) {
        scratch[i] = ring[i];
      }
      const view = scratch.subarray(0, count);
      view.sort();
      const rawP50 = percentileFromSorted(view, count, 0.5);
      const rawP95 = percentileFromSorted(view, count, 0.95);
      const rawMax = view[count - 1];
      return {
        p50Ms: Number.isFinite(rawP50) && rawP50 > 0 ? rawP50 : 0,
        p95Ms: Number.isFinite(rawP95) && rawP95 > 0 ? rawP95 : 0,
        maxMs: Number.isFinite(rawMax) && rawMax > 0 ? rawMax : 0,
        slowCompilesOverBudget,
        budgetMs: this._compileBudgetMs,
        sampleCount: count,
        windowSize: this._compileLatencyWindowSize,
      };
    }

    /**
     * Return rolling compile-latency percentiles (`p50Ms`, `p95Ms`, `maxMs`) and
     * over-budget compile count (`slowCompilesOverBudget`) computed via a reusable
     * pre-allocated `Float64Array` scratch buffer.
     *
     * @returns {{
     *   p50Ms: number,
     *   p95Ms: number,
     *   maxMs: number,
     *   slowCompilesOverBudget: number,
     *   budgetMs: number,
     *   sampleCount: number,
     *   windowSize: number,
     * }}
     */
    getCompileLatencyStats() {
      return this._computeCompileLatencyStats();
    }

    _quarantineKey(key, kind, err) {
      const reasonBucket = classifyQuarantineReason(err);
      this._quarantineFailuresByReason[reasonBucket] =
        (this._quarantineFailuresByReason[reasonBucket] || 0) + 1;
      if (!this._quarantineFailedKeys || reasonBucket === PIPELINE_FAILURE_REASON.DEVICE_LOST) {
        return;
      }
      const ts = this._now();
      const sanitizedReason =
        sanitizePipelineErrorMessage(err) || `${kind} pipeline creation failed`;
      const errorType = classifyPipelineErrorType(err);
      const existing = this._quarantinedKeys.get(key);
      if (existing !== undefined) {
        existing.kind = kind;
        existing.reason = sanitizedReason;
        existing.reasonBucket = reasonBucket;
        existing.errorType = errorType;
        existing.failureCount += 1;
        existing.lastFailedAt = ts;
        // Refresh recency in bounded LRU/FIFO quarantine map.
        this._quarantinedKeys.delete(key);
        this._quarantinedKeys.set(key, existing);
        return;
      }

      this._quarantinedKeys.set(key, {
        key,
        kind,
        reason: sanitizedReason,
        reasonBucket,
        errorType,
        failureCount: 1,
        hitCount: 0,
        quarantinedAt: ts,
        lastFailedAt: ts,
        lastHitAt: null,
      });

      while (this._quarantinedKeys.size > this._maxQuarantinedKeys) {
        const oldestKey = this._quarantinedKeys.keys().next().value;
        this._quarantinedKeys.delete(oldestKey);
        this._stats.negativeCacheEvictions += 1;
      }
    }

    _isQuarantinedKey(key, kind) {
      if (!this._quarantineFailedKeys || this._quarantinedKeys.size === 0) {
        return false;
      }
      const entry = this._quarantinedKeys.get(key);
      if (entry === undefined) {
        return false;
      }
      if (kind && entry.kind && entry.kind !== kind) {
        return false;
      }
      return true;
    }

    _hitQuarantine(key, kind) {
      if (!this._quarantineFailedKeys || this._quarantinedKeys.size === 0) {
        return false;
      }
      const entry = this._quarantinedKeys.get(key);
      if (entry === undefined) {
        return false;
      }
      if (kind && entry.kind && entry.kind !== kind) {
        return false;
      }
      entry.hitCount += 1;
      entry.lastHitAt = this._now();
      // Refresh recency so actively-hit quarantined keys stay protected from eviction.
      this._quarantinedKeys.delete(key);
      this._quarantinedKeys.set(key, entry);
      this._stats.quarantineHits += 1;
      const bucket = entry.reasonBucket || PIPELINE_FAILURE_REASON.OTHER;
      this._quarantineHitsByReason[bucket] = (this._quarantineHitsByReason[bucket] || 0) + 1;
      return true;
    }

    _getQuarantinedByReason() {
      const counts = createEmptyQuarantineReasonCounts();
      for (const entry of this._quarantinedKeys.values()) {
        const bucket = entry.reasonBucket || PIPELINE_FAILURE_REASON.OTHER;
        counts[bucket] = (counts[bucket] || 0) + 1;
      }
      return counts;
    }

    /**
     * W379: Attach (or detach with null) a companion `AsyncPipelineCache` so drawn-first priority
     * promotions forward cleanly from `WebGpuPipelineCache` into the async compile queue.
     *
     * @param {object | null} asyncPipelineCache
     */
    attachAsyncPipelineCache(asyncPipelineCache) {
      this._asyncPipelineCache =
        asyncPipelineCache && typeof asyncPipelineCache === 'object' ? asyncPipelineCache : null;
    }

    _resolveOptionalKey(keyOrDescriptor, keyHint) {
      if (keyHint !== undefined && keyHint !== null) {
        try {
          return this._resolveKey(keyOrDescriptor, keyHint);
        } catch (_err) {
          return null;
        }
      }
      if (typeof keyOrDescriptor === 'string') {
        return keyOrDescriptor.length > 0 ? keyOrDescriptor : null;
      }
      if (typeof keyOrDescriptor === 'bigint' || typeof keyOrDescriptor === 'number') {
        try {
          return this._resolveKey(null, keyOrDescriptor);
        } catch (_err) {
          return null;
        }
      }
      if (keyOrDescriptor && typeof keyOrDescriptor === 'object' && !Array.isArray(keyOrDescriptor)) {
        try {
          return hashDescriptorKey(keyOrDescriptor);
        } catch (_err) {
          return null;
        }
      }
      return null;
    }

    _promoteKeyOnDraw(key, kind = null, rawHint = undefined, opts = null) {
      let promoted = false;
      if (key !== null && key !== undefined) {
        if (kind === null || kind === 'render') {
          if (this._renderPipelines.has(key)) {
            this._getLru(this._renderPipelines, key, PIPELINE_PRIORITY_TIERS.CRITICAL);
          }
          if (this._inFlightRender.has(key)) {
            this._recordInFlightPriority('render', key, PIPELINE_PRIORITY_TIERS.CRITICAL);
          }
        }
        if (kind === null || kind === 'compute') {
          if (this._computePipelines.has(key)) {
            this._getLru(this._computePipelines, key, PIPELINE_PRIORITY_TIERS.CRITICAL);
          }
          if (this._inFlightCompute.has(key)) {
            this._recordInFlightPriority('compute', key, PIPELINE_PRIORITY_TIERS.CRITICAL);
          }
        }
        for (const q of this._activePrewarmQueues) {
          if (kind !== null && q.kind !== kind) continue;
          if (q.promoteKey(key)) {
            promoted = true;
          }
        }
        if (this._compileGate && typeof this._compileGate.promote === 'function') {
          if (this._compileGate.promote(key)) {
            promoted = true;
          } else if (
            rawHint !== undefined &&
            rawHint !== null &&
            rawHint !== key &&
            this._compileGate.promote(rawHint)
          ) {
            promoted = true;
          }
        }
      }

      const asyncCache = this._asyncPipelineCache;
      if (asyncCache) {
        const hasPromoteOnDraw = typeof asyncCache.promoteOnDraw === 'function';
        const hasPromote = !hasPromoteOnDraw && typeof asyncCache.promote === 'function';
        if (hasPromoteOnDraw || hasPromote) {
          if (rawHint !== undefined && rawHint !== null) {
            if (hasPromoteOnDraw ? (opts ? asyncCache.promoteOnDraw(rawHint, kind, opts) : asyncCache.promoteOnDraw(rawHint, kind)) : asyncCache.promote(rawHint, 'critical', kind)) {
              promoted = true;
            }
          }
          if (key !== null && key !== undefined && key !== rawHint) {
            if (hasPromoteOnDraw ? (opts ? asyncCache.promoteOnDraw(key, kind, opts) : asyncCache.promoteOnDraw(key, kind)) : asyncCache.promote(key, 'critical', kind)) {
              promoted = true;
            }
          }
        }
      }

      if (promoted) {
        this._drawnFirstPromotions += 1;
      }
      return promoted;
    }

    /**
     * W379: Promote a pipeline needed by an active 3D draw ahead of queued background prewarm work,
     * forwarding to any active prewarm pool and attached `AsyncPipelineCache`.
     *
     * @param {string | bigint | number | object} keyOrDescriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {'render' | 'compute' | null} [kind]
     * @returns {boolean}
     */
    promoteOnDraw(keyOrDescriptor, keyHint, kind = null, opts = null) {
      let resolvedKind = kind;
      let resolvedHint = keyHint;
      let resolvedOpts = opts;
      if (resolvedKind && typeof resolvedKind === 'object') {
        resolvedOpts = resolvedKind;
        resolvedKind = null;
      }
      if ((keyHint === 'render' || keyHint === 'compute') && resolvedKind === null) {
        resolvedKind = keyHint;
        resolvedHint = undefined;
      }
      const key = this._resolveOptionalKey(keyOrDescriptor, resolvedHint);
      let promoted = this._promoteKeyOnDraw(key, resolvedKind, resolvedHint !== undefined ? resolvedHint : keyOrDescriptor, resolvedOpts);
      if (!promoted && keyOrDescriptor && typeof keyOrDescriptor === 'object' && !Array.isArray(keyOrDescriptor)) {
        try {
          if (
            (resolvedKind === null || resolvedKind === 'render') &&
            (Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'vertex') ||
              Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'fragment'))
          ) {
            const norm = this.normalizeRenderDescriptor(keyOrDescriptor);
            const normKey = hashDescriptorKey(norm.descriptor);
            if (normKey !== key && this._promoteKeyOnDraw(normKey, 'render', undefined, resolvedOpts)) {
              promoted = true;
            }
          }
          if (
            (resolvedKind === null || resolvedKind === 'compute') &&
            Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'compute')
          ) {
            const norm = normalizeComputePipelineDescriptor(keyOrDescriptor);
            const normKey = hashDescriptorKey(norm.descriptor);
            if (normKey !== key && this._promoteKeyOnDraw(normKey, 'compute', undefined, resolvedOpts)) {
              promoted = true;
            }
          }
        } catch (_err) {
          // Ignore normalization failure during best-effort draw promotion.
        }
      }
      return promoted;
    }

    /**
     * W379: Alias for `promoteOnDraw` when notifying the cache of an actively drawn pipeline.
     */
    markDrawn(keyOrDescriptor, keyHint, kind = null, opts = null) {
      return this.promoteOnDraw(keyOrDescriptor, keyHint, kind, opts);
    }

    /**
     * Check whether a canonical pipeline key, keyHint, or pipeline descriptor is currently
     * quarantined due to a previous failed compilation.
     *
     * @param {string | bigint | number | object} keyOrDescriptor
     * @param {string | bigint | number | object} [keyHint]
     * @returns {boolean}
     */
    isQuarantined(keyOrDescriptor, keyHint) {
      if (this._quarantinedKeys.size === 0) {
        return false;
      }
      if (keyHint !== undefined && keyHint !== null) {
        try {
          return this._quarantinedKeys.has(this._resolveKey(keyOrDescriptor, keyHint));
        } catch (_err) {
          return false;
        }
      }
      if (typeof keyOrDescriptor === 'string') {
        return keyOrDescriptor.length > 0 && this._quarantinedKeys.has(keyOrDescriptor);
      }
      if (typeof keyOrDescriptor === 'bigint' || typeof keyOrDescriptor === 'number') {
        try {
          return this._quarantinedKeys.has(this._resolveKey(null, keyOrDescriptor));
        } catch (_err) {
          return false;
        }
      }
      if (keyOrDescriptor && typeof keyOrDescriptor === 'object' && !Array.isArray(keyOrDescriptor)) {
        try {
          const directKey = hashDescriptorKey(keyOrDescriptor);
          if (this._quarantinedKeys.has(directKey)) {
            return true;
          }
          if (
            Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'vertex') ||
            Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'fragment')
          ) {
            const norm = this.normalizeRenderDescriptor(keyOrDescriptor);
            if (this._quarantinedKeys.has(hashDescriptorKey(norm.descriptor))) {
              return true;
            }
          }
          if (Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'compute')) {
            const norm = normalizeComputePipelineDescriptor(keyOrDescriptor);
            if (this._quarantinedKeys.has(hashDescriptorKey(norm.descriptor))) {
              return true;
            }
          }
        } catch (_err) {
          return false;
        }
      }
      return false;
    }

    /**
     * Return shallow sanitized copies of currently quarantined pipeline key records.
     *
     * @returns {Array<{
     *   key: string,
     *   kind: string,
     *   reason: string,
     *   errorType: string,
     *   failureCount: number,
     *   hitCount: number,
     *   quarantinedAt: number,
     *   lastFailedAt: number,
     *   lastHitAt: number | null,
     * }>}
     */
    getQuarantinedKeys() {
      const out = [];
      for (const entry of this._quarantinedKeys.values()) {
        out.push({
          key: sanitizePipelineErrorMessage(entry.key, MAX_PIPELINE_ERROR_KEY_LENGTH),
          kind: entry.kind,
          reason: entry.reason,
          reasonBucket: entry.reasonBucket || PIPELINE_FAILURE_REASON.OTHER,
          errorType: entry.errorType,
          failureCount: entry.failureCount,
          hitCount: entry.hitCount,
          quarantinedAt: entry.quarantinedAt,
          lastFailedAt: entry.lastFailedAt,
          lastHitAt: entry.lastHitAt,
        });
      }
      return out;
    }

    /**
     * W379: Return a sanitized summary of failed-pipeline quarantine counts grouped by fixed
     * reason bucket (`validation`, `wgsl_compile`, `layout_mismatch`, `unsupported_feature`,
     * `device_lost`, `null_pipeline`, `other`).
     */
    getQuarantineSummary() {
      return {
        enabled: this._quarantineFailedKeys,
        maxQuarantined: this._maxQuarantinedKeys,
        totalQuarantined: this._quarantinedKeys.size,
        quarantineHits: this._stats.quarantineHits,
        evictions: this._stats.negativeCacheEvictions,
        byReason: this._getQuarantinedByReason(),
        hitsByReason: { ...this._quarantineHitsByReason },
        failuresByReason: { ...this._quarantineFailuresByReason },
      };
    }

    /**
     * Clear all quarantined failed pipeline keys (or a single specified key/descriptor)
     * so future lookups may retry compilation.
     *
     * @param {string | bigint | number | object} [keyOrDescriptor]
     * @param {string | bigint | number | object} [keyHint]
     * @returns {number} Number of quarantined entries removed
     */
    clearQuarantine(keyOrDescriptor, keyHint) {
      if (keyOrDescriptor === undefined) {
        const removed = this._quarantinedKeys.size;
        this._quarantinedKeys.clear();
        return removed;
      }
      const key = this._resolveOptionalKey(keyOrDescriptor, keyHint);
      if (key !== null && this._quarantinedKeys.delete(key)) {
        return 1;
      }
      if (keyOrDescriptor && typeof keyOrDescriptor === 'object' && !Array.isArray(keyOrDescriptor)) {
        try {
          if (
            Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'vertex') ||
            Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'fragment')
          ) {
            const norm = this.normalizeRenderDescriptor(keyOrDescriptor);
            if (this._quarantinedKeys.delete(hashDescriptorKey(norm.descriptor))) {
              return 1;
            }
          }
          if (Object.prototype.hasOwnProperty.call(keyOrDescriptor, 'compute')) {
            const norm = normalizeComputePipelineDescriptor(keyOrDescriptor);
            if (this._quarantinedKeys.delete(hashDescriptorKey(norm.descriptor))) {
              return 1;
            }
          }
        } catch (_err) {
          return 0;
        }
      }
      return 0;
    }

    /**
     * Check whether a canonical pipeline key, keyHint, or pipeline descriptor is currently
     * in the bounded negative cache due to a previous failed/invalid compilation.
     *
     * @param {string | bigint | number | object} keyOrDescriptor
     * @param {string | bigint | number | object} [keyHint]
     * @returns {boolean}
     */
    isNegativeCached(keyOrDescriptor, keyHint) {
      return this.isQuarantined(keyOrDescriptor, keyHint);
    }

    /**
     * Return shallow sanitized copies of currently negative-cached (quarantined) pipeline entries.
     *
     * @returns {Array<object>}
     */
    getNegativeCacheEntries() {
      return this.getQuarantinedKeys();
    }

    /**
     * Clear all negative-cached (quarantined) failed pipeline keys so future lookups may retry.
     *
     * @returns {number} Number of negative-cache entries removed
     */
    clearNegativeCache() {
      return this.clearQuarantine();
    }

    /**
     * Notify the cache that the active shader pack has been updated or reloaded.
     * Clears the bounded negative cache so previously uncompileable descriptors can retry
     * against the updated shaders, and bumps `shaderPackGeneration` so in-flight failures from
     * the previous shader pack cannot re-poison the negative cache. When `options.clearPipelines`
     * (or `options.invalidatePipelines`) is true, also clears cached render/compute pipelines.
     *
     * @param {{ clearPipelines?: boolean, invalidatePipelines?: boolean, resetStats?: boolean }} [options]
     * @returns {{
     *   clearedNegativeEntries: number,
     *   clearedPipelines: number,
     *   shaderPackGeneration: number,
     * }}
     */
    onShaderPackUpdated(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._shaderPackGeneration += 1;
      const clearedNegativeEntries = this._quarantinedKeys.size;
      this._quarantinedKeys.clear();

      let clearedPipelines = 0;
      if (opts.clearPipelines === true || opts.invalidatePipelines === true) {
        clearedPipelines = this._renderPipelines.size + this._computePipelines.size;
        this._generation += 1;
        for (const entry of this._renderPipelines.values()) {
          entry.alive = false;
          entry.value = null;
        }
        for (const entry of this._computePipelines.values()) {
          entry.alive = false;
          entry.value = null;
        }
        this._renderPipelines.clear();
        this._computePipelines.clear();
        this._mruMapKeys.delete(this._renderPipelines);
        this._mruMapKeys.delete(this._computePipelines);
        this._interstagePatchedModules.clear();
        if (this._shaderModuleLru) {
          this._shaderModuleLru.clear();
        }
        this._interstageInterfaceCache.clear();
        this._inFlightRender.clear();
        this._inFlightCompute.clear();
        this._inFlightPriorities.clear();
        this._invalidateFastLookups();
      }

      if (opts.resetStats === true) {
        this._resetStatsCounters();
      }

      return {
        clearedNegativeEntries,
        clearedPipelines,
        shaderPackGeneration: this._shaderPackGeneration,
      };
    }

    _recordStageLimitSkip(kind, key, limitCheck, quarantine = true) {
      const guards = resolveLayoutGuards();
      if (guards && typeof guards.recordStageLimitOverflow === 'function') {
        guards.recordStageLimitOverflow(this._stageLimitTracker, limitCheck);
      } else {
        this._stageLimitTracker.totalSkips += 1;
        if (
          limitCheck &&
          limitCheck.category &&
          Object.prototype.hasOwnProperty.call(this._stageLimitTracker.byCategory, limitCheck.category)
        ) {
          this._stageLimitTracker.byCategory[limitCheck.category] += 1;
        }
        if (
          limitCheck &&
          limitCheck.stage &&
          Object.prototype.hasOwnProperty.call(this._stageLimitTracker.byStage, limitCheck.stage)
        ) {
          this._stageLimitTracker.byStage[limitCheck.stage] += 1;
        }
      }
      const reason = (limitCheck && limitCheck.reason) || 'per-stage binding limit exceeded';
      const err = new Error(`Per-stage binding limit exceeded: ${reason}`);
      this._recordPipelineError(kind, err, { key });
      if (quarantine && key) {
        this._quarantineKey(key, kind, err);
      }
      return err;
    }

    _pushLayoutObjectEntriesForLimitCheck(obj, outGroups) {
      if (!obj || typeof obj !== 'object') return false;
      const tracked = this._layoutEntriesByObject.get(obj);
      if (tracked !== undefined) {
        outGroups.push(tracked);
        return true;
      }
      if (Array.isArray(obj.entries)) {
        outGroups.push(obj.entries);
        return true;
      }
      if (Array.isArray(obj.bindGroupLayouts)) {
        let added = false;
        for (let i = 0; i < obj.bindGroupLayouts.length; i += 1) {
          if (this._pushLayoutObjectEntriesForLimitCheck(obj.bindGroupLayouts[i], outGroups)) {
            added = true;
          }
        }
        return added;
      }
      if (obj.desc && typeof obj.desc === 'object') {
        return this._pushLayoutObjectEntriesForLimitCheck(obj.desc, outGroups);
      }
      return false;
    }

    _pushStageReflectionEntriesForLimitCheck(refl, stageVisibility, outGroups) {
      if (!refl || typeof refl !== 'object') return false;
      let added = false;
      if (Array.isArray(refl.bindGroupLayouts) && refl.bindGroupLayouts.length > 0) {
        for (let i = 0; i < refl.bindGroupLayouts.length; i += 1) {
          const bgl = refl.bindGroupLayouts[i];
          if (bgl && Array.isArray(bgl.entries) && bgl.entries.length > 0) {
            outGroups.push(bgl.entries);
            added = true;
          }
        }
      } else if (Array.isArray(refl.bindings) && refl.bindings.length > 0) {
        for (let i = 0; i < refl.bindings.length; i += 1) {
          const b = refl.bindings[i];
          if (!b || typeof b !== 'object' || b.in_layout === false || b.inLayout === false) continue;
          const entry = b.layoutEntry && typeof b.layoutEntry === 'object' ? b.layoutEntry : b;
          if (entry.visibility === undefined && stageVisibility) {
            outGroups.push({
              ...entry,
              visibility: stageVisibility,
            });
          } else {
            outGroups.push(entry);
          }
          added = true;
        }
      }
      return added;
    }

    _checkPipelineStageLimits(kind, effectiveDescriptor, rawDescriptor, opts) {
      if (opts && opts.bypassStageLimitGuard === true) {
        return null;
      }
      const guards = resolveLayoutGuards();
      if (!guards || typeof guards.checkPerStageBindingLimits !== 'function') {
        return null;
      }

      const layout = effectiveDescriptor && effectiveDescriptor.layout;
      if (layout && typeof layout === 'object' && layout.overLimits === true) {
        const res = this._scratchStageLimitResult;
        res.ok = false;
        res.stage = kind === 'compute' ? 'compute' : 'fragment';
        res.category = 'unknown';
        res.count = 0;
        res.limit = 0;
        res.reason = layout.overLimitsReason || 'pipeline layout exceeds per-stage binding limits';
        return res;
      }

      const groups = this._scratchLimitGroups;
      groups.length = 0;

      if (opts && Array.isArray(opts.bindGroupLayoutDescriptors) && opts.bindGroupLayoutDescriptors.length > 0) {
        for (let i = 0; i < opts.bindGroupLayoutDescriptors.length; i += 1) {
          const g = opts.bindGroupLayoutDescriptors[i];
          if (g) groups.push(g);
        }
      } else if (layout && typeof layout === 'object') {
        this._pushLayoutObjectEntriesForLimitCheck(layout, groups);
      }

      if (groups.length === 0) {
        if (kind === 'compute') {
          const csMod = effectiveDescriptor && effectiveDescriptor.compute && effectiveDescriptor.compute.module;
          const csRefl =
            (opts && (opts.csReflection || opts.computeReflection)) ||
            (rawDescriptor && (rawDescriptor.csReflection || rawDescriptor.computeReflection)) ||
            getRegisteredShaderModuleReflection(csMod);
          if (csRefl) {
            this._pushStageReflectionEntriesForLimitCheck(
              csRefl,
              guards.SHADER_STAGE.COMPUTE,
              groups
            );
          }
        } else {
          const vsMod = effectiveDescriptor && effectiveDescriptor.vertex && effectiveDescriptor.vertex.module;
          const fsMod = effectiveDescriptor && effectiveDescriptor.fragment && effectiveDescriptor.fragment.module;
          const vsRefl =
            (opts && opts.vsReflection) ||
            (rawDescriptor && rawDescriptor.vsReflection) ||
            getRegisteredShaderModuleReflection(vsMod);
          const fsRefl =
            (opts && (opts.psReflection || opts.fsReflection)) ||
            (rawDescriptor && (rawDescriptor.psReflection || rawDescriptor.fsReflection)) ||
            getRegisteredShaderModuleReflection(fsMod);
          if (vsRefl) {
            this._pushStageReflectionEntriesForLimitCheck(
              vsRefl,
              guards.SHADER_STAGE.VERTEX,
              groups
            );
          }
          if (fsRefl) {
            this._pushStageReflectionEntriesForLimitCheck(
              fsRefl,
              guards.SHADER_STAGE.FRAGMENT,
              groups
            );
          }
        }
      }

      if (groups.length === 0) {
        return null;
      }

      const defaultVisibility =
        kind === 'compute' ? guards.SHADER_STAGE.COMPUTE : guards.SHADER_STAGE.ALL_RENDER;
      const check = guards.checkPerStageBindingLimits(
        groups,
        this._device,
        { defaultVisibility },
        this._scratchStageLimitResult
      );
      groups.length = 0;
      return check.ok ? null : check;
    }

    getStageLimitStats() {
      const guards = resolveLayoutGuards();
      if (guards && typeof guards.snapshotStageLimitTracker === 'function') {
        return guards.snapshotStageLimitTracker(this._stageLimitTracker);
      }
      const overflowKinds = {};
      this._stageLimitTracker.overflowKinds.forEach((v, k) => {
        overflowKinds[k] = v;
      });
      return {
        totalSkips: this._stageLimitTracker.totalSkips,
        byCategory: { ...this._stageLimitTracker.byCategory },
        byStage: { ...this._stageLimitTracker.byStage },
        overflowKinds,
        maxKinds: this._stageLimitTracker.maxKinds,
      };
    }

    _getOrCreateBindGroupLayout(descriptor, keyHint, hasInlineSamplerMeta, priority = null, options = null) {
      if (!descriptor || typeof descriptor !== 'object') {
        throw new TypeError('getOrCreateBindGroupLayout requires a descriptor object');
      }
      if (typeof this._device.createBindGroupLayout !== 'function') {
        throw new TypeError('device must provide a createBindGroupLayout(descriptor) method');
      }

      const key = this._resolveKey(descriptor, keyHint);
      const cached = this._getLru(this._bindGroupLayouts, key, priority);
      if (cached !== undefined) {
        this._stats.layoutHits += 1;
        return cached;
      }

      if (!(options && options.bypassStageLimitGuard === true) && Array.isArray(descriptor.entries)) {
        const guards = resolveLayoutGuards();
        if (guards && typeof guards.checkPerStageBindingLimits === 'function') {
          const check = guards.checkPerStageBindingLimits(
            descriptor.entries,
            this._device,
            null,
            this._scratchStageLimitResult
          );
          if (!check.ok) {
            this._stats.layoutMisses += 1;
            this._overLimitBindGroupLayouts += 1;
            this._recordStageLimitSkip('bind-group-layout', key, check, false);
            return null;
          }
        }
      }

      this._stats.layoutMisses += 1;
      const t0 = this._now();
      let layout;
      try {
        layout = this._device.createBindGroupLayout(descriptor);
      } catch (err) {
        this._recordPipelineError('bind-group-layout', err, { key });
        throw err;
      }
      const compileMs = Math.max(0, this._now() - t0);
      this._recordCompileTiming(compileMs);
      if (hasInlineSamplerMeta || descriptorHasInlineSampler(descriptor)) {
        this._stats.inlineSamplerLayouts += 1;
      }

      if (layout && (typeof layout === 'object' || typeof layout === 'function')) {
        setRegisteredObjectId(layout, `bgl:${key}`);
        if (Array.isArray(descriptor.entries)) {
          this._layoutEntriesByObject.set(layout, descriptor.entries);
        }
      }
      this._setLru(
        this._bindGroupLayouts,
        key,
        layout,
        compileMs,
        this._maxBindGroupLayouts,
        priority
      );
      return layout;
    }

    /**
     * Return a cached `GPUBindGroupLayout` or create and cache it via `device.createBindGroupLayout`.
     *
     * @param {GPUBindGroupLayoutDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {{ priority?: 'critical' | 'high' | 'normal' | 'low', bypassStageLimitGuard?: boolean }} [options]
     * @returns {GPUBindGroupLayout | null}
     */
    getOrCreateBindGroupLayout(descriptor, keyHint, options) {
      return this._getOrCreateBindGroupLayout(
        descriptor,
        keyHint,
        false,
        extractPriorityOption(options),
        options
      );
    }

    /**
     * Pre-filter combined `bindGroupLayouts` against `device.limits` per-stage caps before
     * calling `device.createPipelineLayout(descriptor)` (#2419, #663).
     * Returns `null` without calling `device.createPipelineLayout` when any group is null/over-limit
     * or the combined groups exceed `device.limits`.
     *
     * @param {GPUPipelineLayoutDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {{ bypassStageLimitGuard?: boolean }} [options]
     * @returns {GPUPipelineLayout | null}
     */
    getOrCreatePipelineLayout(descriptor, keyHint, options) {
      if (!descriptor || typeof descriptor !== 'object') {
        throw new TypeError('getOrCreatePipelineLayout requires a descriptor object');
      }
      if (typeof this._device.createPipelineLayout !== 'function') {
        throw new TypeError('device must provide a createPipelineLayout(descriptor) method');
      }
      const bgls = Array.isArray(descriptor.bindGroupLayouts) ? descriptor.bindGroupLayouts : [];
      const bypass = Boolean(options && options.bypassStageLimitGuard === true);
      if (!bypass) {
        const groups = this._scratchLimitGroups;
        groups.length = 0;
        let hasNullOrOverLimitGroup = false;
        let overLimitReason = null;
        for (let i = 0; i < bgls.length; i += 1) {
          const bgl = bgls[i];
          if (!bgl || (typeof bgl === 'object' && bgl.overLimits === true)) {
            hasNullOrOverLimitGroup = true;
            overLimitReason =
              (bgl && bgl.overLimitsReason) || 'bind group layout exceeds per-stage binding limits';
            break;
          }
          this._pushLayoutObjectEntriesForLimitCheck(bgl, groups);
        }
        if (hasNullOrOverLimitGroup) {
          groups.length = 0;
          this._overLimitPipelineLayouts += 1;
          const res = this._scratchStageLimitResult;
          res.ok = false;
          res.stage = 'unknown';
          res.category = 'unknown';
          res.count = 0;
          res.limit = 0;
          res.reason = overLimitReason;
          this._recordStageLimitSkip(
            'pipeline-layout',
            keyHint !== undefined ? String(keyHint) : null,
            res,
            false
          );
          return null;
        }
        if (groups.length > 0) {
          const guards = resolveLayoutGuards();
          if (guards && typeof guards.checkPerStageBindingLimits === 'function') {
            const check = guards.checkPerStageBindingLimits(
              groups,
              this._device,
              null,
              this._scratchStageLimitResult
            );
            groups.length = 0;
            if (!check.ok) {
              this._overLimitPipelineLayouts += 1;
              this._recordStageLimitSkip(
                'pipeline-layout',
                keyHint !== undefined ? String(keyHint) : null,
                check,
                false
              );
              return null;
            }
          } else {
            groups.length = 0;
          }
        }
      }
      const layout = this._device.createPipelineLayout(descriptor);
      if (layout && (typeof layout === 'object' || typeof layout === 'function')) {
        const storedGroups = [];
        for (let i = 0; i < bgls.length; i += 1) {
          this._pushLayoutObjectEntriesForLimitCheck(bgls[i], storedGroups);
        }
        if (storedGroups.length > 0) {
          this._layoutEntriesByObject.set(layout, storedGroups);
        }
      }
      return layout;
    }

    /**
     * Build and cache a `GPUBindGroupLayout` from compact S6 shader reflection JSON.
     * Accepts either `{ entries | bindings, label?, group? }` or an array of binding objects
     * `{ binding, visibility, buffer?, sampler?, texture?, storageTexture? }`.
     *
     * @param {object | Array<object>} reflectionGroup
     * @param {string | bigint | number | object} [keyHint]
     * @param {{ priority?: 'critical' | 'high' | 'normal' | 'low' }} [options]
     * @returns {GPUBindGroupLayout}
     */
    createBindGroupLayoutFromReflection(reflectionGroup, keyHint, options) {
      let rawEntries;
      let label;
      let hasInlineSampler = false;

      if (Array.isArray(reflectionGroup)) {
        rawEntries = reflectionGroup;
      } else if (reflectionGroup && typeof reflectionGroup === 'object') {
        if (Array.isArray(reflectionGroup.entries)) {
          rawEntries = reflectionGroup.entries;
        } else if (Array.isArray(reflectionGroup.bindings)) {
          rawEntries = reflectionGroup.bindings;
        } else {
          throw new TypeError(
            'reflectionGroup must be an array or an object with an "entries" or "bindings" array'
          );
        }
        if (typeof reflectionGroup.label === 'string' && reflectionGroup.label.length > 0) {
          label = reflectionGroup.label;
        }
        if (
          reflectionGroup.inlineSampler === true ||
          reflectionGroup.inline_sampler === true ||
          reflectionGroup.hasInlineSampler === true ||
          reflectionGroup.hasInlineSamplers === true ||
          (typeof reflectionGroup.inlineSamplerBindings === 'number' &&
            Number.isFinite(reflectionGroup.inlineSamplerBindings) &&
            reflectionGroup.inlineSamplerBindings > 0)
        ) {
          hasInlineSampler = true;
        }
      } else {
        throw new TypeError('reflectionGroup must be an array or object');
      }

      const seenBindings = new Set();
      const entries = [];
      for (let i = 0; i < rawEntries.length; i += 1) {
        const rawEntry = rawEntries[i];
        if (
          rawEntry &&
          typeof rawEntry === 'object' &&
          (rawEntry.inLayout === false ||
            rawEntry.in_layout === false ||
            isRtArenaReflectionBinding(rawEntry))
        ) {
          continue;
        }
        if (!hasInlineSampler && entryHasInlineSampler(rawEntry)) {
          hasInlineSampler = true;
        }
        const normalized = normalizeReflectionBinding(rawEntry, i, options || null);
        if (seenBindings.has(normalized.binding)) {
          throw new Error(`Duplicate reflection binding index ${normalized.binding}`);
        }
        seenBindings.add(normalized.binding);
        entries.push(normalized);
      }

      // Sort by binding index so semantically identical reflection groups share one cache key.
      entries.sort((a, b) => a.binding - b.binding);

      const descriptor = label !== undefined ? { label, entries } : { entries };
      return this._getOrCreateBindGroupLayout(
        descriptor,
        keyHint,
        hasInlineSampler,
        extractPriorityOption(options),
        options
      );
    }

    /**
     * Fast-path O(1) lookup for an already-compiled `GPURenderPipeline` by numeric/bigint/string
     * `fastKey` / `psoId` or by descriptor object (via WeakMap memoization + 53-bit integer hash),
     * avoiding full descriptor normalization and canonical string/JSON serialization on the hot
     * per-frame draw loop.
     *
     * When called with `(fastKey, descriptor, options)`, a fast-path miss automatically falls back
     * to compiling/fetching via `descriptor` and binds `fastKey` for subsequent O(1) hits.
     * When called with a single argument `(fastKey)` or `(descriptor)`, a miss returns `null`
     * without triggering synchronous compilation.
     *
     * @param {number | bigint | string | GPURenderPipelineDescriptor} fastKeyOrDescriptor
     * @param {GPURenderPipelineDescriptor} [descriptor]
     * @param {object} [options]
     * @returns {GPURenderPipeline | null}
     */
    getFastRenderPipeline(fastKeyOrDescriptor, descriptor, options) {
      const priority = extractPriorityOption(options);
      if (
        typeof fastKeyOrDescriptor === 'string' ||
        typeof fastKeyOrDescriptor === 'number' ||
        typeof fastKeyOrDescriptor === 'bigint'
      ) {
        if (!this._isValidFastKey(fastKeyOrDescriptor)) {
          this._stats.fastLookupMisses += 1;
          return null;
        }
        const hit = this._getFastLookup(
          this._fastRenderLookup,
          this._renderPipelines,
          fastKeyOrDescriptor,
          priority
        );
        if (hit !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return hit;
        }
        this._stats.fastLookupMisses += 1;
        if (descriptor && typeof descriptor === 'object') {
          return this._getOrCreateRenderPipelineSlow(descriptor, fastKeyOrDescriptor, options);
        }
        return null;
      }

      if (fastKeyOrDescriptor && typeof fastKeyOrDescriptor === 'object') {
        const hit = this._tryFastRenderLookupByDescriptor(fastKeyOrDescriptor, priority);
        if (hit !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return hit;
        }
        this._stats.fastLookupMisses += 1;
        return null;
      }

      this._stats.fastLookupMisses += 1;
      return null;
    }

    /**
     * Synchronously return a cached `GPURenderPipeline` or compile via `device.createRenderPipeline`.
     * Automatically normalizes missing layouts, malformed vertex buffers, and G34 fallback profiles
     * while leaving already-valid non-fallback descriptors untouched.
     *
     * @param {GPURenderPipelineDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {object} [options]
     * @returns {GPURenderPipeline}
     */
    getOrCreateRenderPipeline(descriptor, keyHint, options) {
      if (!descriptor || typeof descriptor !== 'object') {
        throw new TypeError('getOrCreateRenderPipeline requires a descriptor object');
      }
      if (typeof this._device.createRenderPipeline !== 'function') {
        throw new TypeError('device must provide a createRenderPipeline(descriptor) method');
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        if (!this._isValidFastKey(keyHint)) {
          this._resolveKey(null, keyHint);
        }
        const fastCached = this._getFastLookup(
          this._fastRenderLookup,
          this._renderPipelines,
          keyHint,
          priority
        );
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return fastCached;
        }
        this._stats.fastLookupMisses += 1;
      } else if (
        (keyHint === undefined || keyHint === null) &&
        !hasRenderNormalizationOptions(options)
      ) {
        const fastCached = this._tryFastRenderLookupByDescriptor(descriptor, priority);
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return fastCached;
        }
        this._stats.fastLookupMisses += 1;
      } else {
        this._stats.fastLookupMisses += 1;
      }

      return this._getOrCreateRenderPipelineSlow(descriptor, keyHint, options);
    }

    _getOrCreateRenderPipelineSlow(descriptor, keyHint, options) {
      if (typeof this._device.createRenderPipeline !== 'function') {
        throw new TypeError('device must provide a createRenderPipeline(descriptor) method');
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        const hintKey = this._resolveKey(null, keyHint);
        const hintEntry = this._getLruEntry(this._renderPipelines, hintKey, priority);
        if (hintEntry !== undefined) {
          this._setFastLookup(this._fastRenderLookup, hintKey, hintKey, hintEntry);
          this._setFastLookup(this._fastRenderLookup, keyHint, hintKey, hintEntry);
          this._stats.renderHits += 1;
          return hintEntry.value;
        }
        if (this._hitQuarantine(hintKey, 'render')) {
          return null;
        }
      }

      const opts = options && typeof options === 'object' ? options : null;
      const norm = this.normalizeRenderDescriptor(descriptor, opts || undefined);
      const effectiveDescriptor = norm.descriptor;

      const key = this._resolveKey(effectiveDescriptor, keyHint);
      const cachedEntry = this._getLruEntry(this._renderPipelines, key, priority);
      if (cachedEntry !== undefined) {
        this._populateFastRenderEntry(
          descriptor,
          norm,
          key,
          keyHint,
          opts,
          cachedEntry
        );
        this._stats.renderHits += 1;
        return cachedEntry.value;
      }

      if (this._hitQuarantine(key, 'render')) {
        return null;
      }

      this._stats.renderMisses += 1;
      this._recordNormalizationStats(norm);

      const renderLimitFailure = this._checkPipelineStageLimits('render', effectiveDescriptor, descriptor, opts);
      if (renderLimitFailure !== null) {
        this._recordStageLimitSkip('render', key, renderLimitFailure, true);
        return null;
      }

      const interstage = this._applyInterstageCompatibility(effectiveDescriptor, descriptor, opts);
      const compileDescriptor = interstage.descriptor;

      const canRetryAutoLayout = canRetryRenderWithAutoLayout(compileDescriptor, norm, opts);

      const t0 = this._now();
      const attempt = createRenderPipelineWithRetrySync(this._device, compileDescriptor, {
        canRetryAutoLayout,
        retryOnEmpty: true,
        emptyMessage: 'createRenderPipeline returned empty pipeline',
      });
      for (let i = 0; i < attempt.recordedErrors.length; i += 1) {
        const rec = attempt.recordedErrors[i];
        this._recordPipelineError('render', rec.err, {
          key,
          fallbackProfile: norm.fallbackProfile,
          recovered: rec.recovered,
        });
      }
      if (attempt.recovered) {
        this._stats.fallbackRecoveryCount += 1;
        if (!norm.layoutNormalized) {
          this._stats.layoutNormalizedCount += 1;
        }
        if (!norm.normalized) {
          this._stats.fallbackNormalizedCount += 1;
        }
      }
      if (attempt.quarantineError !== null) {
        this._quarantineKey(key, 'render', attempt.quarantineError);
      }
      if (attempt.throwError !== null) {
        throw attempt.throwError;
      }
      const pipeline = attempt.pipeline;
      if (!pipeline) {
        return null;
      }

      const compileMs = Math.max(0, this._now() - t0);
      this._recordCompileTiming(compileMs);
      this._recordRenderVariantStats(effectiveDescriptor);

      const lruEntry = this._setLru(
        this._renderPipelines,
        key,
        pipeline,
        compileMs,
        this._maxRenderPipelines,
        priority
      );
      this._populateFastRenderEntry(descriptor, norm, key, keyHint, opts, lruEntry);
      this._recordCompiledPsoRecipe('render', effectiveDescriptor, key, opts);
      this._maybeReleaseLinkedPipelineSources(effectiveDescriptor);
      return pipeline;
    }

    /**
     * Asynchronously return a cached `GPURenderPipeline`, deduplicating concurrent in-flight
     * compilations for the same key. Uses `device.createRenderPipelineAsync` when available,
     * falling back to synchronous `device.createRenderPipeline`.
     *
     * @param {GPURenderPipelineDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {object} [options]
     * @returns {Promise<GPURenderPipeline | null>}
     */
    getOrCreateRenderPipelineAsync(descriptor, keyHint, options) {
      if (!descriptor || typeof descriptor !== 'object') {
        return Promise.reject(
          new TypeError('getOrCreateRenderPipelineAsync requires a descriptor object')
        );
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        if (!this._isValidFastKey(keyHint)) {
          try {
            this._resolveKey(null, keyHint);
          } catch (err) {
            return Promise.reject(err);
          }
        }
        const fastCached = this._getFastLookup(
          this._fastRenderLookup,
          this._renderPipelines,
          keyHint,
          priority
        );
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return Promise.resolve(fastCached);
        }
        this._stats.fastLookupMisses += 1;

        let hintKey;
        try {
          hintKey = this._resolveKey(null, keyHint);
        } catch (err) {
          return Promise.reject(err);
        }
        const hintEntry = this._getLruEntry(this._renderPipelines, hintKey, priority);
        if (hintEntry !== undefined) {
          this._setFastLookup(this._fastRenderLookup, hintKey, hintKey, hintEntry);
          this._setFastLookup(this._fastRenderLookup, keyHint, hintKey, hintEntry);
          this._stats.renderHits += 1;
          return Promise.resolve(hintEntry.value);
        }
        const hintInFlight = this._inFlightRender.get(hintKey);
        if (hintInFlight !== undefined) {
          if (
            priority === PIPELINE_PRIORITY_TIERS.CRITICAL ||
            Boolean(options && (options.drawn === true || options.demand === true))
          ) {
            this._promoteKeyOnDraw(hintKey, 'render', keyHint, options);
          }
          this._recordInFlightPriority('render', hintKey, priority);
          this._stats.inFlightDedupes += 1;
          return hintInFlight;
        }
        if (this._hitQuarantine(hintKey, 'render')) {
          return Promise.resolve(null);
        }
      } else if (
        (keyHint === undefined || keyHint === null) &&
        !hasRenderNormalizationOptions(options)
      ) {
        const fastCached = this._tryFastRenderLookupByDescriptor(descriptor, priority);
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.renderHits += 1;
          return Promise.resolve(fastCached);
        }
        this._stats.fastLookupMisses += 1;
      } else {
        this._stats.fastLookupMisses += 1;
      }

      const opts = options && typeof options === 'object' ? options : null;
      let norm;
      let key;
      try {
        norm = this.normalizeRenderDescriptor(descriptor, opts || undefined);
        key = this._resolveKey(norm.descriptor, keyHint);
      } catch (err) {
        return Promise.reject(err);
      }

      const effectiveDescriptor = norm.descriptor;
      const cachedEntry = this._getLruEntry(this._renderPipelines, key, priority);
      if (cachedEntry !== undefined) {
        this._populateFastRenderEntry(
          descriptor,
          norm,
          key,
          keyHint,
          opts,
          cachedEntry
        );
        this._stats.renderHits += 1;
        return Promise.resolve(cachedEntry.value);
      }

      const isDrawnPriority =
        priority === PIPELINE_PRIORITY_TIERS.CRITICAL ||
        Boolean(opts && (opts.drawn === true || opts.demand === true));
      if (isDrawnPriority) {
        this._promoteKeyOnDraw(key, 'render', keyHint, opts);
      }

      const existing = this._inFlightRender.get(key);
      if (existing !== undefined) {
        this._recordInFlightPriority('render', key, priority);
        this._stats.inFlightDedupes += 1;
        return existing;
      }

      if (this._hitQuarantine(key, 'render')) {
        return Promise.resolve(null);
      }

      const hasAsync = typeof this._device.createRenderPipelineAsync === 'function';
      const hasSync = typeof this._device.createRenderPipeline === 'function';
      if (!hasAsync && !hasSync) {
        return Promise.reject(
          new TypeError('device must provide createRenderPipelineAsync or createRenderPipeline')
        );
      }

      this._stats.renderMisses += 1;
      this._recordNormalizationStats(norm);

      const renderLimitFailure = this._checkPipelineStageLimits('render', effectiveDescriptor, descriptor, opts);
      if (renderLimitFailure !== null) {
        this._recordStageLimitSkip('render', key, renderLimitFailure, true);
        return Promise.resolve(null);
      }

      const interstage = this._applyInterstageCompatibility(effectiveDescriptor, descriptor, opts);
      const compileDescriptor = interstage.descriptor;

      const canRetryAutoLayout = canRetryRenderWithAutoLayout(compileDescriptor, norm, opts);

      const t0 = this._now();

      if (!hasAsync) {
        const attempt = createRenderPipelineWithRetrySync(this._device, compileDescriptor, {
          canRetryAutoLayout,
          retryOnEmpty: false,
          emptyMessage: 'createRenderPipeline returned empty pipeline',
        });
        for (let i = 0; i < attempt.recordedErrors.length; i += 1) {
          const rec = attempt.recordedErrors[i];
          this._recordPipelineError('render', rec.err, {
            key,
            fallbackProfile: norm.fallbackProfile,
            recovered: rec.recovered,
          });
        }
        if (attempt.recovered) {
          this._stats.fallbackRecoveryCount += 1;
          if (!norm.layoutNormalized) {
            this._stats.layoutNormalizedCount += 1;
          }
          if (!norm.normalized) {
            this._stats.fallbackNormalizedCount += 1;
          }
        }
        if (attempt.quarantineError !== null) {
          this._quarantineKey(key, 'render', attempt.quarantineError);
        }
        if (attempt.throwError !== null) {
          return Promise.reject(attempt.throwError);
        }
        const pipeline = attempt.pipeline;
        if (!pipeline) {
          return Promise.resolve(null);
        }
        const compileMs = Math.max(0, this._now() - t0);
        this._recordCompileTiming(compileMs);
        this._recordRenderVariantStats(effectiveDescriptor);
        const lruEntry = this._setLru(
          this._renderPipelines,
          key,
          pipeline,
          compileMs,
          this._maxRenderPipelines,
          priority
        );
        this._populateFastRenderEntry(descriptor, norm, key, keyHint, opts, lruEntry);
        this._recordCompiledPsoRecipe('render', effectiveDescriptor, key, opts);
        this._maybeReleaseLinkedPipelineSources(effectiveDescriptor);
        return Promise.resolve(pipeline);
      }

      const generation = this._generation;
      const shaderPackGeneration = this._shaderPackGeneration;
      let compileStart = t0;
      const runRenderCompile = () => {
        if (generation !== this._generation) {
          return Promise.resolve(null);
        }
        compileStart = this._now();
        return createRenderPipelineWithRetryAsync(this._device, compileDescriptor, {
          canRetryAutoLayout,
          emptyMessage: 'createRenderPipelineAsync returned empty pipeline',
        });
      };
      const gatePromise =
        this._compileGate && typeof this._compileGate.run === 'function'
          ? this._compileGate.run(key, runRenderCompile, {
              force: isDrawnPriority,
              priority,
            })
          : runRenderCompile();

      const trackedPromise = gatePromise.then(
        (attempt) => {
          if (this._inFlightRender.get(key) === trackedPromise) {
            this._inFlightRender.delete(key);
          }
          if (!attempt) {
            this._clearInFlightPriority('render', key);
            return null;
          }
          for (let i = 0; i < attempt.recordedErrors.length; i += 1) {
            const rec = attempt.recordedErrors[i];
            this._recordPipelineError('render', rec.err, {
              key,
              fallbackProfile: norm.fallbackProfile,
              recovered: rec.recovered,
            });
          }
          if (attempt.recovered) {
            this._stats.fallbackRecoveryCount += 1;
            if (!norm.layoutNormalized) {
              this._stats.layoutNormalizedCount += 1;
            }
            if (!norm.normalized) {
              this._stats.fallbackNormalizedCount += 1;
            }
          }
          if (attempt.quarantineError !== null) {
            this._clearInFlightPriority('render', key);
            if (generation === this._generation && shaderPackGeneration === this._shaderPackGeneration) {
              this._quarantineKey(key, 'render', attempt.quarantineError);
            }
            if (attempt.throwError !== null) {
              throw attempt.throwError;
            }
            return null;
          }
          const effectivePriority = this._consumeInFlightPriority('render', key, priority);
          const pipeline = attempt.pipeline;
          const compileMs = Math.max(0, this._now() - compileStart);
          this._recordCompileTiming(compileMs);
          if (generation === this._generation) {
            this._recordRenderVariantStats(effectiveDescriptor);
            const lruEntry = this._setLru(
              this._renderPipelines,
              key,
              pipeline,
              compileMs,
              this._maxRenderPipelines,
              effectivePriority
            );
            this._populateFastRenderEntry(descriptor, norm, key, keyHint, opts, lruEntry);
            this._recordCompiledPsoRecipe('render', effectiveDescriptor, key, opts);
            this._maybeReleaseLinkedPipelineSources(effectiveDescriptor);
          }
          return pipeline;
        },
        (err) => {
          if (this._inFlightRender.get(key) === trackedPromise) {
            this._inFlightRender.delete(key);
          }
          this._clearInFlightPriority('render', key);
          throw err;
        }
      );

      this._inFlightRender.set(key, trackedPromise);
      return trackedPromise;
    }

    /**
     * Convenience wrapper to synchronously create/fetch a fallback-safe render pipeline for a
     * G34 profile (`fullscreen_triangle_cbv`, `textured_quad_24b`, or `default`) with automatic
     * vertex/CBV layout normalization and auto-layout retry recovery.
     *
     * @param {GPURenderPipelineDescriptor} descriptor
     * @param {object} [options]
     * @returns {GPURenderPipeline}
     */
    getOrCreateFallbackRenderPipeline(descriptor, options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const detected = detectFallbackProfile(descriptor, opts);
      const fallbackOpts = {
        ...opts,
        fallbackProfile: detected || 'default',
        retryWithAutoLayout: opts.retryWithAutoLayout !== false,
      };
      return this.getOrCreateRenderPipeline(descriptor, opts.keyHint, fallbackOpts);
    }

    /**
     * Convenience wrapper to asynchronously create/fetch a fallback-safe render pipeline for a
     * G34 profile (`fullscreen_triangle_cbv`, `textured_quad_24b`, or `default`).
     *
     * @param {GPURenderPipelineDescriptor} descriptor
     * @param {object} [options]
     * @returns {Promise<GPURenderPipeline>}
     */
    getOrCreateFallbackRenderPipelineAsync(descriptor, options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const detected = detectFallbackProfile(descriptor, opts);
      const fallbackOpts = {
        ...opts,
        fallbackProfile: detected || 'default',
        retryWithAutoLayout: opts.retryWithAutoLayout !== false,
      };
      return this.getOrCreateRenderPipelineAsync(descriptor, opts.keyHint, fallbackOpts);
    }

    /**
     * Fast-path O(1) lookup for an already-compiled `GPUComputePipeline` by numeric/bigint/string
     * `fastKey` / `psoId` or by descriptor object (via WeakMap memoization + 53-bit integer hash).
     *
     * @param {number | bigint | string | GPUComputePipelineDescriptor} fastKeyOrDescriptor
     * @param {GPUComputePipelineDescriptor} [descriptor]
     * @returns {GPUComputePipeline | null}
     */
    getFastComputePipeline(fastKeyOrDescriptor, descriptor, options) {
      const priority = extractPriorityOption(options);
      if (
        typeof fastKeyOrDescriptor === 'string' ||
        typeof fastKeyOrDescriptor === 'number' ||
        typeof fastKeyOrDescriptor === 'bigint'
      ) {
        if (!this._isValidFastKey(fastKeyOrDescriptor)) {
          this._stats.fastLookupMisses += 1;
          return null;
        }
        const hit = this._getFastLookup(
          this._fastComputeLookup,
          this._computePipelines,
          fastKeyOrDescriptor,
          priority
        );
        if (hit !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return hit;
        }
        this._stats.fastLookupMisses += 1;
        if (descriptor && typeof descriptor === 'object') {
          return this._getOrCreateComputePipelineSlow(descriptor, fastKeyOrDescriptor, options);
        }
        return null;
      }

      if (fastKeyOrDescriptor && typeof fastKeyOrDescriptor === 'object') {
        const hit = this._tryFastComputeLookupByDescriptor(fastKeyOrDescriptor, priority);
        if (hit !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return hit;
        }
        this._stats.fastLookupMisses += 1;
        return null;
      }

      this._stats.fastLookupMisses += 1;
      return null;
    }

    /**
     * Synchronously return a cached `GPUComputePipeline` or compile via `device.createComputePipeline`.
     *
     * @param {GPUComputePipelineDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {{ priority?: 'critical' | 'high' | 'normal' | 'low' }} [options]
     * @returns {GPUComputePipeline}
     */
    getOrCreateComputePipeline(descriptor, keyHint, options) {
      if (!descriptor || typeof descriptor !== 'object') {
        throw new TypeError('getOrCreateComputePipeline requires a descriptor object');
      }
      if (typeof this._device.createComputePipeline !== 'function') {
        throw new TypeError('device must provide a createComputePipeline(descriptor) method');
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        if (!this._isValidFastKey(keyHint)) {
          this._resolveKey(null, keyHint);
        }
        const fastCached = this._getFastLookup(
          this._fastComputeLookup,
          this._computePipelines,
          keyHint,
          priority
        );
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return fastCached;
        }
        this._stats.fastLookupMisses += 1;
      } else if (keyHint === undefined || keyHint === null) {
        const fastCached = this._tryFastComputeLookupByDescriptor(descriptor, priority);
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return fastCached;
        }
        this._stats.fastLookupMisses += 1;
      } else {
        this._stats.fastLookupMisses += 1;
      }

      return this._getOrCreateComputePipelineSlow(descriptor, keyHint, options);
    }

    _getOrCreateComputePipelineSlow(descriptor, keyHint, options) {
      if (typeof this._device.createComputePipeline !== 'function') {
        throw new TypeError('device must provide a createComputePipeline(descriptor) method');
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        const hintKey = this._resolveKey(null, keyHint);
        const hintEntry = this._getLruEntry(this._computePipelines, hintKey, priority);
        if (hintEntry !== undefined) {
          this._setFastLookup(this._fastComputeLookup, hintKey, hintKey, hintEntry);
          this._setFastLookup(this._fastComputeLookup, keyHint, hintKey, hintEntry);
          this._stats.computeHits += 1;
          return hintEntry.value;
        }
        if (this._hitQuarantine(hintKey, 'compute')) {
          return null;
        }
      }

      const norm = normalizeComputePipelineDescriptor(descriptor);
      const effectiveDescriptor = norm.descriptor;

      const key = this._resolveKey(effectiveDescriptor, keyHint);
      const cachedEntry = this._getLruEntry(this._computePipelines, key, priority);
      if (cachedEntry !== undefined) {
        this._populateFastComputeEntry(
          descriptor,
          norm,
          key,
          keyHint,
          cachedEntry
        );
        this._stats.computeHits += 1;
        return cachedEntry.value;
      }

      if (this._hitQuarantine(key, 'compute')) {
        return null;
      }

      this._stats.computeMisses += 1;
      this._recordNormalizationStats(norm);

      const computeLimitFailure = this._checkPipelineStageLimits(
        'compute',
        effectiveDescriptor,
        descriptor,
        options && typeof options === 'object' ? options : null
      );
      if (computeLimitFailure !== null) {
        this._recordStageLimitSkip('compute', key, computeLimitFailure, true);
        return null;
      }

      const t0 = this._now();
      let pipeline;
      try {
        pipeline = this._device.createComputePipeline(effectiveDescriptor);
      } catch (err) {
        this._recordPipelineError('compute', err, { key });
        this._quarantineKey(key, 'compute', err);
        throw err;
      }
      if (!pipeline) {
        const emptyErr = new Error('createComputePipeline returned empty pipeline');
        this._recordPipelineError('compute', emptyErr, { key });
        this._quarantineKey(key, 'compute', emptyErr);
        return null;
      }
      const compileMs = Math.max(0, this._now() - t0);
      this._recordCompileTiming(compileMs);

      const lruEntry = this._setLru(
        this._computePipelines,
        key,
        pipeline,
        compileMs,
        this._maxComputePipelines,
        priority
      );
      this._populateFastComputeEntry(descriptor, norm, key, keyHint, lruEntry);
      this._recordCompiledPsoRecipe('compute', effectiveDescriptor, key, options);
      return pipeline;
    }

    /**
     * Asynchronously return a cached `GPUComputePipeline`, deduplicating concurrent in-flight
     * compilations for the same key. Uses `device.createComputePipelineAsync` when available,
     * falling back to synchronous `device.createComputePipeline`.
     *
     * @param {GPUComputePipelineDescriptor} descriptor
     * @param {string | bigint | number | object} [keyHint]
     * @param {{ priority?: 'critical' | 'high' | 'normal' | 'low' }} [options]
     * @returns {Promise<GPUComputePipeline | null>}
     */
    getOrCreateComputePipelineAsync(descriptor, keyHint, options) {
      if (!descriptor || typeof descriptor !== 'object') {
        return Promise.reject(
          new TypeError('getOrCreateComputePipelineAsync requires a descriptor object')
        );
      }

      const priority = extractPriorityOption(options);
      if (
        keyHint !== undefined &&
        keyHint !== null &&
        (typeof keyHint === 'string' || typeof keyHint === 'bigint' || typeof keyHint === 'number')
      ) {
        if (!this._isValidFastKey(keyHint)) {
          try {
            this._resolveKey(null, keyHint);
          } catch (err) {
            return Promise.reject(err);
          }
        }
        const fastCached = this._getFastLookup(
          this._fastComputeLookup,
          this._computePipelines,
          keyHint,
          priority
        );
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return Promise.resolve(fastCached);
        }
        this._stats.fastLookupMisses += 1;

        let hintKey;
        try {
          hintKey = this._resolveKey(null, keyHint);
        } catch (err) {
          return Promise.reject(err);
        }
        const hintEntry = this._getLruEntry(this._computePipelines, hintKey, priority);
        if (hintEntry !== undefined) {
          this._setFastLookup(this._fastComputeLookup, hintKey, hintKey, hintEntry);
          this._setFastLookup(this._fastComputeLookup, keyHint, hintKey, hintEntry);
          this._stats.computeHits += 1;
          return Promise.resolve(hintEntry.value);
        }
        const hintInFlight = this._inFlightCompute.get(hintKey);
        if (hintInFlight !== undefined) {
          if (
            priority === PIPELINE_PRIORITY_TIERS.CRITICAL ||
            Boolean(options && (options.drawn === true || options.demand === true))
          ) {
            this._promoteKeyOnDraw(hintKey, 'compute', keyHint, options);
          }
          this._recordInFlightPriority('compute', hintKey, priority);
          this._stats.inFlightDedupes += 1;
          return hintInFlight;
        }
        if (this._hitQuarantine(hintKey, 'compute')) {
          return Promise.resolve(null);
        }
      } else if (keyHint === undefined || keyHint === null) {
        const fastCached = this._tryFastComputeLookupByDescriptor(descriptor, priority);
        if (fastCached !== undefined) {
          this._stats.fastLookupHits += 1;
          this._stats.computeHits += 1;
          return Promise.resolve(fastCached);
        }
        this._stats.fastLookupMisses += 1;
      } else {
        this._stats.fastLookupMisses += 1;
      }

      let norm;
      let key;
      try {
        norm = normalizeComputePipelineDescriptor(descriptor);
        key = this._resolveKey(norm.descriptor, keyHint);
      } catch (err) {
        return Promise.reject(err);
      }

      const effectiveDescriptor = norm.descriptor;
      const cachedEntry = this._getLruEntry(this._computePipelines, key, priority);
      if (cachedEntry !== undefined) {
        this._populateFastComputeEntry(
          descriptor,
          norm,
          key,
          keyHint,
          cachedEntry
        );
        this._stats.computeHits += 1;
        return Promise.resolve(cachedEntry.value);
      }

      const isDrawnPriority =
        priority === PIPELINE_PRIORITY_TIERS.CRITICAL ||
        Boolean(options && (options.drawn === true || options.demand === true));
      if (isDrawnPriority) {
        this._promoteKeyOnDraw(key, 'compute', keyHint, options);
      }

      const existing = this._inFlightCompute.get(key);
      if (existing !== undefined) {
        this._recordInFlightPriority('compute', key, priority);
        this._stats.inFlightDedupes += 1;
        return existing;
      }

      if (this._hitQuarantine(key, 'compute')) {
        return Promise.resolve(null);
      }

      const hasAsync = typeof this._device.createComputePipelineAsync === 'function';
      const hasSync = typeof this._device.createComputePipeline === 'function';
      if (!hasAsync && !hasSync) {
        return Promise.reject(
          new TypeError('device must provide createComputePipelineAsync or createComputePipeline')
        );
      }

      this._stats.computeMisses += 1;
      this._recordNormalizationStats(norm);

      const computeLimitFailure = this._checkPipelineStageLimits(
        'compute',
        effectiveDescriptor,
        descriptor,
        options && typeof options === 'object' ? options : null
      );
      if (computeLimitFailure !== null) {
        this._recordStageLimitSkip('compute', key, computeLimitFailure, true);
        return Promise.resolve(null);
      }

      const t0 = this._now();

      if (!hasAsync) {
        try {
          const pipeline = this._device.createComputePipeline(effectiveDescriptor);
          if (!pipeline) {
            const emptyErr = new Error('createComputePipeline returned empty pipeline');
            this._recordPipelineError('compute', emptyErr, { key });
            this._quarantineKey(key, 'compute', emptyErr);
            return Promise.resolve(null);
          }
          const compileMs = Math.max(0, this._now() - t0);
          this._recordCompileTiming(compileMs);
          const lruEntry = this._setLru(
            this._computePipelines,
            key,
            pipeline,
            compileMs,
            this._maxComputePipelines,
            priority
          );
          this._populateFastComputeEntry(descriptor, norm, key, keyHint, lruEntry);
          this._recordCompiledPsoRecipe('compute', effectiveDescriptor, key, options);
          return Promise.resolve(pipeline);
        } catch (err) {
          this._recordPipelineError('compute', err, { key });
          this._quarantineKey(key, 'compute', err);
          return Promise.reject(err);
        }
      }

      const generation = this._generation;
      const shaderPackGeneration = this._shaderPackGeneration;
      let compileStart = t0;
      let startedComputeCompile = false;
      const runComputeCompile = () => {
        if (generation !== this._generation) {
          return Promise.resolve(null);
        }
        startedComputeCompile = true;
        compileStart = this._now();
        return this._device.createComputePipelineAsync(effectiveDescriptor);
      };
      let rawPromise;
      if (this._compileGate && typeof this._compileGate.run === 'function') {
        rawPromise = this._compileGate.run(key, runComputeCompile, {
          force: isDrawnPriority,
          priority,
        });
      } else {
        try {
          rawPromise = Promise.resolve(runComputeCompile());
        } catch (err) {
          this._recordPipelineError('compute', err, { key });
          this._quarantineKey(key, 'compute', err);
          return Promise.reject(err);
        }
      }

      const trackedPromise = rawPromise.then(
        (pipeline) => {
          if (this._inFlightCompute.get(key) === trackedPromise) {
            this._inFlightCompute.delete(key);
          }
          if (!startedComputeCompile && (pipeline === null || pipeline === undefined)) {
            this._clearInFlightPriority('compute', key);
            return null;
          }
          const effectivePriority = this._consumeInFlightPriority('compute', key, priority);
          if (!pipeline) {
            const emptyErr = new Error('createComputePipelineAsync returned empty pipeline');
            this._recordPipelineError('compute', emptyErr, { key });
            if (
              generation === this._generation &&
              shaderPackGeneration === this._shaderPackGeneration
            ) {
              this._quarantineKey(key, 'compute', emptyErr);
            }
            return null;
          }
          const compileMs = Math.max(0, this._now() - compileStart);
          this._recordCompileTiming(compileMs);
          if (generation === this._generation) {
            const lruEntry = this._setLru(
              this._computePipelines,
              key,
              pipeline,
              compileMs,
              this._maxComputePipelines,
              effectivePriority
            );
            this._populateFastComputeEntry(descriptor, norm, key, keyHint, lruEntry);
            this._recordCompiledPsoRecipe('compute', effectiveDescriptor, key, options);
          }
          return pipeline;
        },
        (err) => {
          if (this._inFlightCompute.get(key) === trackedPromise) {
            this._inFlightCompute.delete(key);
          }
          this._clearInFlightPriority('compute', key);
          if (err && err.code === 'COMPILE_GATE_QUEUE_FULL') {
            throw err;
          }
          this._recordPipelineError('compute', err, { key });
          if (
            generation === this._generation &&
            shaderPackGeneration === this._shaderPackGeneration
          ) {
            this._quarantineKey(key, 'compute', err);
          }
          throw err;
        }
      );

      this._inFlightCompute.set(key, trackedPromise);
      return trackedPromise;
    }

    async _prewarmPool(descriptors, options, cacheMap, inFlightMap, getterAsync, isRender) {
      const opts = options || {};
      const concurrency = validatePositiveInt(
        opts.concurrency !== undefined ? opts.concurrency : DEFAULT_PREWARM_CONCURRENCY,
        'concurrency'
      );
      const defaultPriority = extractPriorityOption(opts);

      const list = Array.from(descriptors || []);
      const pipelines = new Array(list.length);
      const itemPriorities = new Array(list.length);
      let hasExplicitPriority = defaultPriority !== null;

      for (let i = 0; i < list.length; i += 1) {
        const item = list[i];
        const wrapped = isDescriptorWrapper(item);
        let p = null;
        if (wrapped) {
          if (item.priority !== undefined && item.priority !== null) {
            p = normalizePipelinePriority(item.priority);
          } else if (item.priorityTier !== undefined && item.priorityTier !== null) {
            p = normalizePipelinePriority(item.priorityTier);
          } else {
            p = extractPriorityOption(item.options);
          }
        }
        if (p === null) {
          p = defaultPriority;
        }
        if (p !== null) {
          hasExplicitPriority = true;
        }
        itemPriorities[i] = p;
      }

      const workOrder = new Array(list.length);
      for (let i = 0; i < list.length; i += 1) {
        workOrder[i] = i;
      }
      if (hasExplicitPriority && list.length > 1) {
        workOrder.sort((a, b) => {
          const rankA =
            itemPriorities[a] !== null
              ? PIPELINE_PRIORITY_RANKS[itemPriorities[a]]
              : PIPELINE_PRIORITY_RANKS.normal;
          const rankB =
            itemPriorities[b] !== null
              ? PIPELINE_PRIORITY_RANKS[itemPriorities[b]]
              : PIPELINE_PRIORITY_RANKS.normal;
          return rankB - rankA || a - b;
        });
      }

      let cursor = 0;
      let compiled = 0;
      let cached = 0;
      let deduped = 0;

      const itemKeys = new Array(list.length);
      const itemNorms = new Array(list.length);
      const pendingKeySet = new Set();
      for (let i = 0; i < list.length; i += 1) {
        const item = list[i];
        const wrapped = isDescriptorWrapper(item);
        const desc = wrapped ? item.descriptor : item;
        const keyHint = wrapped ? item.keyHint : undefined;
        try {
          if (keyHint !== undefined && keyHint !== null) {
            const k = this._resolveKey(null, keyHint);
            itemKeys[i] = k;
            itemNorms[i] = null;
            pendingKeySet.add(k);
          } else {
            const rawItemOpts = wrapped ? item.options : undefined;
            const normPreview = isRender
              ? this.normalizeRenderDescriptor(desc, rawItemOpts)
              : normalizeComputePipelineDescriptor(desc);
            const k = this._resolveKey(normPreview.descriptor, undefined);
            itemKeys[i] = k;
            itemNorms[i] = normPreview;
            pendingKeySet.add(k);
          }
        } catch (_err) {
          itemKeys[i] = null;
          itemNorms[i] = null;
        }
      }

      const activeQueueHandle = {
        kind: isRender ? 'render' : 'compute',
        promoteKey(targetKey) {
          if (!pendingKeySet.has(targetKey)) {
            return false;
          }
          for (let pos = cursor; pos < workOrder.length; pos += 1) {
            const origIdx = workOrder[pos];
            if (itemKeys[origIdx] === targetKey) {
              const prev = itemPriorities[origIdx];
              const alreadyCritical = prev === PIPELINE_PRIORITY_TIERS.CRITICAL;
              itemPriorities[origIdx] = PIPELINE_PRIORITY_TIERS.CRITICAL;
              if (pos > cursor) {
                workOrder.splice(pos, 1);
                workOrder.splice(cursor, 0, origIdx);
                return true;
              }
              return !alreadyCritical;
            }
          }
          pendingKeySet.delete(targetKey);
          return false;
        },
      };
      this._activePrewarmQueues.add(activeQueueHandle);

      const worker = async () => {
        while (cursor < workOrder.length) {
          const origIdx = workOrder[cursor++];
          const item = list[origIdx];
          const wrapped = isDescriptorWrapper(item);
          const desc = wrapped ? item.descriptor : item;
          const keyHint = wrapped ? item.keyHint : undefined;
          const rawItemOpts = wrapped ? item.options : undefined;
          const effectivePriority = itemPriorities[origIdx];
          const itemOpts =
            effectivePriority !== null
              ? rawItemOpts && typeof rawItemOpts === 'object'
                ? { ...rawItemOpts, priority: effectivePriority }
                : { priority: effectivePriority }
              : rawItemOpts;
          const norm =
            itemNorms[origIdx] !== null
              ? itemNorms[origIdx]
              : isRender
                ? this.normalizeRenderDescriptor(desc, itemOpts)
                : normalizeComputePipelineDescriptor(desc);
          const effectiveDesc = norm.descriptor;
          const key =
            itemKeys[origIdx] !== null
              ? itemKeys[origIdx]
              : this._resolveKey(effectiveDesc, keyHint);
          const wasCached = cacheMap.has(key);
          const wasInFlight = !wasCached && inFlightMap.has(key);
          const wasQuarantined =
            !wasCached && !wasInFlight && this._isQuarantinedKey(key, isRender ? 'render' : 'compute');
          const pipeline = await getterAsync.call(this, desc, key, itemOpts);
          if (pipeline && keyHint === undefined) {
            const entry = cacheMap.get(key);
            if (entry !== undefined) {
              if (isRender) {
                this._populateFastRenderEntry(desc, norm, key, undefined, itemOpts || null, entry);
              } else {
                this._populateFastComputeEntry(desc, norm, key, undefined, entry);
              }
            }
          }
          pipelines[origIdx] = pipeline;
          if (wasCached) {
            cached += 1;
          } else if (wasInFlight) {
            deduped += 1;
          } else if (!wasQuarantined && pipeline !== null && pipeline !== undefined) {
            compiled += 1;
          }
        }
      };

      const workerCount = Math.min(concurrency, list.length);
      const workers = [];
      for (let i = 0; i < workerCount; i += 1) {
        workers.push(worker());
      }
      try {
        await Promise.all(workers);
      } finally {
        this._activePrewarmQueues.delete(activeQueueHandle);
      }

      return {
        total: list.length,
        compiled,
        cached,
        deduped,
        pipelines,
      };
    }

    /**
     * Batch-prewarm an iterable of render pipeline descriptors with bounded concurrency.
     *
     * @param {Iterable<GPURenderPipelineDescriptor | { descriptor: GPURenderPipelineDescriptor, keyHint?: string | bigint | number | object, options?: object }>} descriptors
     * @param {{ concurrency?: number }} [options]
     * @returns {Promise<{ total: number, compiled: number, cached: number, deduped: number, pipelines: Array<GPURenderPipeline> }>}
     */
    prewarmRenderPipelines(descriptors, options = {}) {
      return this._prewarmPool(
        descriptors,
        options,
        this._renderPipelines,
        this._inFlightRender,
        this.getOrCreateRenderPipelineAsync,
        true
      );
    }

    /**
     * Batch-prewarm an iterable of compute pipeline descriptors with bounded concurrency.
     *
     * @param {Iterable<GPUComputePipelineDescriptor | { descriptor: GPUComputePipelineDescriptor, keyHint?: string | bigint | number | object }>} descriptors
     * @param {{ concurrency?: number }} [options]
     * @returns {Promise<{ total: number, compiled: number, cached: number, deduped: number, pipelines: Array<GPUComputePipeline> }>}
     */
    prewarmComputePipelines(descriptors, options = {}) {
      return this._prewarmPool(
        descriptors,
        options,
        this._computePipelines,
        this._inFlightCompute,
        this.getOrCreateComputePipelineAsync,
        false
      );
    }

    _initCompileGate(options) {
      if (options && options.compileGate === false) {
        return null;
      }
      if (options && options.compileGate && typeof options.compileGate.run === 'function') {
        return options.compileGate;
      }
      const mod =
        compileGateMod ||
        (typeof globalThis !== 'undefined' && globalThis.PlayGta6CompileConcurrencyGate) ||
        (root && root.PlayGta6CompileConcurrencyGate) ||
        null;
      if (!mod || typeof mod.CompileConcurrencyGate !== 'function') {
        return null;
      }
      return new mod.CompileConcurrencyGate({
        maxConcurrentCompiles:
          options && options.maxConcurrentCompiles !== undefined
            ? options.maxConcurrentCompiles
            : options && options.maxConcurrentPipelineCompiles !== undefined
              ? options.maxConcurrentPipelineCompiles
              : options && options.compileCap !== undefined
                ? options.compileCap
                : undefined,
        deviceMemory: options ? options.deviceMemory : undefined,
        ramGiB: options ? options.ramGiB : undefined,
        ramMb: options ? options.ramMb : undefined,
        maxQueueSize: options ? options.maxCompileQueueSize : undefined,
      });
    }

    getCompileGateStats() {
      return this._compileGate && typeof this._compileGate.getStats === 'function'
        ? this._compileGate.getStats()
        : null;
    }

    _initPsoPrewarmer(options) {
      if (options && options.psoPrewarmer === false) {
        return null;
      }
      if (options && options.psoPrewarmer && typeof options.psoPrewarmer === 'object') {
        return options.psoPrewarmer;
      }
      const mod = resolvePsoPrewarmerModule();
      if (!mod || typeof mod.PsoPrewarmer !== 'function') {
        return null;
      }
      const prewarmerOpts =
        options && options.psoPrewarmerOptions && typeof options.psoPrewarmerOptions === 'object'
          ? options.psoPrewarmerOptions
          : {};
      return new mod.PsoPrewarmer({
        ...prewarmerOpts,
        device: this._device,
        maxEntries:
          options && options.maxManifestEntries !== undefined
            ? options.maxManifestEntries
            : prewarmerOpts.maxEntries,
        maxConcurrency:
          options && options.prewarmConcurrency !== undefined
            ? options.prewarmConcurrency
            : prewarmerOpts.maxConcurrency !== undefined
              ? prewarmerOpts.maxConcurrency
              : DEFAULT_PREWARM_CONCURRENCY,
        storageAdapter:
          options && options.storageAdapter !== undefined
            ? options.storageAdapter
            : prewarmerOpts.storageAdapter || null,
        now: this._now,
      });
    }

    _ensurePsoPrewarmer() {
      if (!this._psoPrewarmer) {
        const mod = resolvePsoPrewarmerModule();
        if (mod && typeof mod.PsoPrewarmer === 'function') {
          this._psoPrewarmer = new mod.PsoPrewarmer({
            device: this._device,
            maxConcurrency: DEFAULT_PREWARM_CONCURRENCY,
            now: this._now,
          });
        }
      }
      return this._psoPrewarmer;
    }

    _recordCompiledPsoRecipe(kind, descriptor, key, options) {
      if (options && options._skipPsoRecord === true) {
        return null;
      }
      const prewarmer = this._psoPrewarmer;
      if (!prewarmer || typeof prewarmer.recordFromDescriptor !== 'function') {
        return null;
      }
      try {
        const meta = { key };
        if (options && typeof options === 'object') {
          const rm =
            options.recipeMeta && typeof options.recipeMeta === 'object'
              ? options.recipeMeta
              : options;
          if (rm.vsHash !== undefined) meta.vsHash = rm.vsHash;
          if (rm.psHash !== undefined) meta.psHash = rm.psHash;
          if (rm.csHash !== undefined) meta.csHash = rm.csHash;
          if (rm.layoutKey !== undefined) meta.layoutKey = rm.layoutKey;
        }
        if (descriptor && typeof descriptor === 'object') {
          if (kind === 'render') {
            if (descriptor.vertex && descriptor.vertex.module && typeof descriptor.vertex.module === 'object') {
              const regVs = getRegisteredObjectId(descriptor.vertex.module);
              if (regVs !== undefined) meta.vsRegisteredId = regVs;
            }
            if (descriptor.fragment && descriptor.fragment.module && typeof descriptor.fragment.module === 'object') {
              const regPs = getRegisteredObjectId(descriptor.fragment.module);
              if (regPs !== undefined) meta.psRegisteredId = regPs;
            }
          } else if (kind === 'compute') {
            if (descriptor.compute && descriptor.compute.module && typeof descriptor.compute.module === 'object') {
              const regCs = getRegisteredObjectId(descriptor.compute.module);
              if (regCs !== undefined) meta.csRegisteredId = regCs;
            }
          }
          if (descriptor.layout && typeof descriptor.layout === 'object') {
            const regLayout = getRegisteredObjectId(descriptor.layout);
            if (regLayout !== undefined) meta.layoutId = regLayout;
          }
        }
        if (typeof prewarmer.recordFromDescriptorSilent === 'function') {
          return prewarmer.recordFromDescriptorSilent(kind, descriptor, meta);
        }
        return prewarmer.recordFromDescriptor(kind, descriptor, meta);
      } catch (_err) {
        return null;
      }
    }

    /**
     * Return the attached `PsoPrewarmer` instance (or `null` if unavailable/disabled).
     */
    getPsoPrewarmer() {
      return this._psoPrewarmer;
    }

    /**
     * Export the sanitized PSO recipe manifest recorded by this cache.
     */
    exportPsoManifest() {
      const prewarmer = this._ensurePsoPrewarmer();
      if (!prewarmer || typeof prewarmer.exportManifest !== 'function') {
        return {
          version: 1,
          format: 'playgta6-pso-manifest',
          count: 0,
          entries: [],
        };
      }
      return prewarmer.exportManifest();
    }

    /**
     * Import and validate a sanitized PSO recipe manifest (JSON string or object).
     *
     * @param {string | object} data
     * @param {{ replace?: boolean, throwOnError?: boolean }} [options]
     */
    importPsoManifest(data, options = {}) {
      const prewarmer = this._ensurePsoPrewarmer();
      if (!prewarmer || typeof prewarmer.importManifest !== 'function') {
        return {
          ok: false,
          imported: 0,
          rejected: 0,
          error: 'pso_prewarmer_unavailable',
          manifestSize: 0,
        };
      }
      return prewarmer.importManifest(data, options);
    }

    /**
     * Prewarm pipelines concurrently from a sanitized PSO manifest or recipe list using `resolver`.
     * Compiles through this cache's async pipeline paths with bounded concurrency, deduplication,
     * skip-already-cached checks, and device-lost epoch cancellation.
     *
     * @param {object | Array<object> | string | null | undefined} manifestOrRecipes
     * @param {Function | object} resolver
     * @param {object} [options]
     */
    prewarmFromManifest(manifestOrRecipes, resolver, options = {}) {
      const prewarmer = this._ensurePsoPrewarmer();
      if (!prewarmer || typeof prewarmer.prewarm !== 'function') {
        return Promise.reject(new Error('PsoPrewarmer module is unavailable'));
      }
      const opts = options && typeof options === 'object' ? options : {};
      const isCached =
        typeof opts.isCached === 'function'
          ? opts.isCached
          : (key, kind) =>
              kind === 'compute'
                ? this._computePipelines.has(key)
                : this._renderPipelines.has(key);
      const compile =
        typeof opts.compile === 'function'
          ? opts.compile
          : (kind, descriptor, recipe, ctx) => {
              const effectiveKeyHint =
                ctx && ctx.keyHint !== undefined ? ctx.keyHint : recipe.key;
              const baseOpts =
                ctx && ctx.options && typeof ctx.options === 'object' ? ctx.options : null;
              const itemOpts = baseOpts
                ? { priority: PIPELINE_PRIORITY_TIERS.LOW, ...baseOpts, _skipPsoRecord: true }
                : { priority: PIPELINE_PRIORITY_TIERS.LOW, _skipPsoRecord: true };
              if (kind === 'compute') {
                return this.getOrCreateComputePipelineAsync(descriptor, effectiveKeyHint, itemOpts);
              }
              return this.getOrCreateRenderPipelineAsync(descriptor, effectiveKeyHint, itemOpts);
            };
      return prewarmer.prewarm(manifestOrRecipes, resolver, {
        ...opts,
        device: this._device,
        isCached,
        compile,
      });
    }

    /**
     * Return sanitized PSO prewarmer telemetry (`recorded`, `manifestSize`, `prewarmAttempted`,
     * `prewarmSucceeded`, `prewarmSkippedCached`, `prewarmFailed`, `prewarmCancelled`, `inFlight`, `epoch`).
     */
    getPrewarmStats() {
      const prewarmer = this._psoPrewarmer;
      if (!prewarmer || typeof prewarmer.getStats !== 'function') {
        return {
          recorded: 0,
          manifestSize: 0,
          prewarmAttempted: 0,
          prewarmSucceeded: 0,
          prewarmSkippedCached: 0,
          prewarmFailed: 0,
          prewarmCancelled: 0,
          prewarmDeduped: 0,
          inFlight: 0,
          epoch: 0,
          evictions: 0,
        };
      }
      return prewarmer.getStats();
    }

    _sweepDeadFastLookups() {
      const fastMaps = this._fastLookupMaps;
      for (let i = 0; i < fastMaps.length; i += 1) {
        const m = fastMaps[i];
        if (!m || m.size === 0) continue;
        for (const [k, rec] of m.entries()) {
          if (!rec || !rec.entry || !rec.entry.alive || rec.generation !== this._generation) {
            m.delete(k);
          }
        }
      }
    }

    /**
     * Evict cached render pipelines, compute pipelines, and bind group layouts
     * whose last access timestamp is strictly older than `now() - ageMs`.
     *
     * @param {number} ageMs
     * @returns {number} Total number of evicted cache entries
     */
    evictOlderThan(ageMs) {
      if (typeof ageMs !== 'number' || !Number.isFinite(ageMs) || ageMs < 0) {
        throw new RangeError(`ageMs must be a finite non-negative number, got: ${ageMs}`);
      }
      const cutoff = this._now() - ageMs;
      let removed = 0;

      const prune = (map) => {
        for (const [key, entry] of map.entries()) {
          if (entry.lastAccessedAt < cutoff) {
            entry.alive = false;
            entry.value = null;
            map.delete(key);
            removed += 1;
          }
        }
      };

      prune(this._renderPipelines);
      prune(this._computePipelines);
      prune(this._bindGroupLayouts);

      if (removed > 0) {
        this._sweepDeadFastLookups();
      }
      this._stats.evictions += removed;
      this._stats.reclaimedCount += removed;
      return removed;
    }

    /**
     * Bounded LRU reclaim: trim total cached render pipelines, compute pipelines, and bind group
     * layouts down to at most `limit` entries, evicting lowest-priority (`low` -> `normal` ->
     * `high` -> `critical`) least-recently-used entries first.
     *
     * @param {number} limit
     * @returns {number} Number of entries reclaimed
     */
    trimTo(limit) {
      const target = validateNonNegativeInt(limit, 'limit');
      const total = this._totalCachedEntries();
      if (total <= target) {
        return 0;
      }
      if (target === 0) {
        const maps = this._lruMaps;
        let removed = 0;
        for (let i = 0; i < maps.length; i += 1) {
          const map = maps[i];
          for (const entry of map.values()) {
            entry.alive = false;
            entry.value = null;
            removed += 1;
          }
          map.clear();
          this._mruMapKeys.delete(map);
        }
        this._interstagePatchedModules.clear();
        if (this._shaderModuleLru) {
          this._shaderModuleLru.clear();
        }
        this._interstageInterfaceCache.clear();
        this.releaseAllShaderModuleSources();
        this._invalidateFastLookups();
        this._hasNonDefaultPriority = false;
        this._stats.evictions += removed;
        this._stats.reclaimedCount += removed;
        return removed;
      }

      let removed = 0;
      while (this._totalCachedEntries() > target) {
        if (!this._evictOneAcrossAllMaps(null, undefined, PIPELINE_PRIORITY_RANKS.critical)) {
          break;
        }
        removed += 1;
      }
      if (removed > 0) {
        this._sweepDeadFastLookups();
      }
      return removed;
    }

    /**
     * Evict up to `count` (or all when `count` is omitted) cached `'low'`-priority entries in
     * least-recently-used order across render pipelines, compute pipelines, and bind group layouts
     * without evicting `'normal'`, `'high'`, or `'critical'` entries.
     *
     * @param {number} [count]
     * @returns {number} Number of low-priority entries reclaimed
     */
    evictLowPriority(count) {
      if (count === undefined) {
        if (!this._hasNonDefaultPriority) {
          return 0;
        }
        const maps = this._lruMaps;
        let removed = 0;
        for (let i = 0; i < maps.length; i += 1) {
          const map = maps[i];
          for (const [k, entry] of map.entries()) {
            if (entry.priorityRank === PIPELINE_PRIORITY_RANKS.low) {
              entry.alive = false;
              entry.value = null;
              map.delete(k);
              removed += 1;
            }
          }
        }
        if (removed > 0) {
          this._sweepDeadFastLookups();
        }
        this._stats.evictions += removed;
        this._stats.reclaimedCount += removed;
        return removed;
      }

      const maxToEvict = validateNonNegativeInt(count, 'count');
      if (maxToEvict === 0 || !this._hasNonDefaultPriority) {
        return 0;
      }
      let removed = 0;
      while (removed < maxToEvict) {
        if (!this._evictOneAcrossAllMaps(null, undefined, PIPELINE_PRIORITY_RANKS.low)) {
          break;
        }
        removed += 1;
      }
      if (removed > 0) {
        this._sweepDeadFastLookups();
      }
      return removed;
    }

    _resetStatsCounters() {
      this._stats.renderHits = 0;
      this._stats.renderMisses = 0;
      this._stats.computeHits = 0;
      this._stats.computeMisses = 0;
      this._stats.layoutHits = 0;
      this._stats.layoutMisses = 0;
      this._stats.inlineSamplerLayouts = 0;
      this._stats.samplerHits = 0;
      this._stats.samplerMisses = 0;
      this._stats.fastLookupHits = 0;
      this._stats.fastLookupMisses = 0;
      this._stats.inFlightDedupes = 0;
      this._stats.evictions = 0;
      this._stats.reclaimedCount = 0;
      this._stats.compileCount = 0;
      this._stats.totalCompileMs = 0;
      this._stats.maxCompileMs = 0;
      this._stats.slowCompilesOverBudget = 0;
      this._stats.quarantineHits = 0;
      this._stats.negativeCacheEvictions = 0;
      this._stats.fallbackNormalizedCount = 0;
      this._stats.vertexLayoutNormalizedCount = 0;
      this._stats.layoutNormalizedCount = 0;
      this._stats.fallbackRecoveryCount = 0;
      this._stats.pipelineErrorCount = 0;
      this._stats.fallbackSamplersCreated = 0;
      this._stats.fallbackSamplerBindingsSynthesized = 0;
      this._stats.blendPipelineVariants = 0;
      this._stats.srgbPipelineVariants = 0;
      this._stats.interstagePatchedPipelines = 0;
      this._stats.interstageFlatFixes = 0;
      this._stats.interstageMissingLocationFixes = 0;
      this._stats.interstageInterpolateFixes = 0;
      this._stats.interstageTypeFixes = 0;
      this._stats.interstageIntegerFlatFixes = 0;
      this._stats.interstageLocationRemapFixes = 0;
      this._stats.interstageSyntheticVsFixes = 0;
      this._stats.interstageModuleCacheHits = 0;
      this._stats.interstageModuleCacheMisses = 0;
      this._stats.interstageModuleEvictions = 0;
      this._stats.wgslSourceBytesReleased = 0;
      this._stats.wgslSourceEvictions = 0;
      this._stats.wgslSourceLazyFetches = 0;
      this._stageLimitTracker.totalSkips = 0;
      this._stageLimitTracker.byCategory.uniformBuffers = 0;
      this._stageLimitTracker.byCategory.storageBuffers = 0;
      this._stageLimitTracker.byCategory.sampledTextures = 0;
      this._stageLimitTracker.byCategory.samplers = 0;
      this._stageLimitTracker.byCategory.storageTextures = 0;
      this._stageLimitTracker.byStage.vertex = 0;
      this._stageLimitTracker.byStage.fragment = 0;
      this._stageLimitTracker.byStage.compute = 0;
      this._stageLimitTracker.overflowKinds.clear();
      this._overLimitBindGroupLayouts = 0;
      this._overLimitPipelineLayouts = 0;
      if (this._shaderModuleLru) {
        this._shaderModuleLru.resetStats();
      }
      this._compileLatencyHead = 0;
      this._compileLatencyCount = 0;
      this._pipelineErrors.length = 0;
      this._pipelineErrorSeq = 0;
      this._quarantineHitsByReason = createEmptyQuarantineReasonCounts();
      this._quarantineFailuresByReason = createEmptyQuarantineReasonCounts();
      this._drawnFirstPromotions = 0;
      if (this._compileGate && typeof this._compileGate.resetStats === 'function') {
        this._compileGate.resetStats();
      }
    }

    /**
     * Reset all telemetry counters and error history without evicting cached pipelines,
     * bind group layouts, fallback samplers, or quarantined keys.
     */
    resetStats() {
      this._resetStatsCounters();
    }

    /**
     * Clear all cached render pipelines, compute pipelines, bind group layouts,
     * quarantined failed keys, and detach any in-flight compilations so stale results
     * cannot repopulate the cache.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    clear(options = {}) {
      this._generation += 1;
      const lruMaps = this._lruMaps;
      for (let i = 0; i < lruMaps.length; i += 1) {
        const map = lruMaps[i];
        for (const entry of map.values()) {
          entry.alive = false;
          entry.value = null;
        }
        map.clear();
        this._mruMapKeys.delete(map);
      }
      this._interstagePatchedModules.clear();
      if (this._shaderModuleLru) {
        this._shaderModuleLru.clear({ resetCounters: Boolean(options && options.resetStats) });
      }
      this._interstageInterfaceCache.clear();
      this.releaseAllShaderModuleSources();
      this._fallbackPipelineLayouts.clear();
      this._defaultSamplers.clear();
      this._inFlightRender.clear();
      this._inFlightCompute.clear();
      this._inFlightPriorities.clear();
      this._quarantinedKeys.clear();
      this._hasNonDefaultPriority = false;
      this._invalidateFastLookups();
      if (this._psoPrewarmer && typeof this._psoPrewarmer.cancelAll === 'function') {
        this._psoPrewarmer.cancelAll();
      }
      if (this._compileGate && typeof this._compileGate.reset === 'function') {
        this._compileGate.reset();
      }

      if (options && options.resetStats) {
        this._resetStatsCounters();
      }
    }

    /**
     * Reset all cached pipelines, layouts, in-flight promises, and quarantined keys.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    reset(options = {}) {
      this.clear(options);
    }

    /**
     * Destroy cache state by clearing all cached pipelines, layouts, fast-path lookup tables,
     * in-flight promises, and quarantined keys so stale resources cannot be reused.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    destroy(options = {}) {
      this.clear(options);
    }

    /**
     * Handle WebGPU device loss by clearing all device-owned caches, in-flight entries,
     * and quarantined failed keys.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    onDeviceLost(options = {}) {
      this.clear(options);
    }

    /**
     * Swap the underlying `GPUDevice` and clear all device-owned caches and quarantined keys.
     *
     * @param {GPUDevice} device
     * @param {{ resetStats?: boolean, force?: boolean }} [options]
     * @returns {boolean} True when the device was replaced or cache cleared
     */
    setDevice(device, options = {}) {
      if (!device || typeof device !== 'object') {
        throw new TypeError('setDevice requires a valid GPUDevice object');
      }
      if (device === this._device && !(options && options.force)) {
        return false;
      }
      this._device = device;
      this._cachedDeviceLimitsDevice = null;
      this._cachedDeviceVertexLimits = null;
      this._cachedBaseNormOpts = null;
      this._cachedLimitsRef = undefined;
      this._cachedFeaturesRef = undefined;
      this._attachDeviceLostListener(device);
      if (this._psoPrewarmer && typeof this._psoPrewarmer.setDevice === 'function') {
        this._psoPrewarmer.setDevice(device, { cancel: false });
      }
      this.clear(options);
      return true;
    }

    /**
     * Return a snapshot of cache hit/miss, negative-cache, deduplication, eviction, count,
     * quarantine, normalization, error tracking, and compile-time telemetry.
     */
    getStats() {
      const renderHits = this._stats.renderHits;
      const renderMisses = this._stats.renderMisses;
      const computeHits = this._stats.computeHits;
      const computeMisses = this._stats.computeMisses;
      const layoutHits = this._stats.layoutHits;
      const layoutMisses = this._stats.layoutMisses;
      const samplerHits = this._stats.samplerHits;
      const samplerMisses = this._stats.samplerMisses;
      const fastLookupHits =
        typeof this._stats.fastLookupHits === 'number' &&
        Number.isFinite(this._stats.fastLookupHits) &&
        this._stats.fastLookupHits > 0
          ? this._stats.fastLookupHits
          : 0;
      const fastLookupMisses =
        typeof this._stats.fastLookupMisses === 'number' &&
        Number.isFinite(this._stats.fastLookupMisses) &&
        this._stats.fastLookupMisses > 0
          ? this._stats.fastLookupMisses
          : 0;
      const fastLookupHitRate = computeClampedHitRate(
        this._stats.fastLookupHits,
        this._stats.fastLookupMisses
      );
      const pipelineHits = renderHits + computeHits;
      const pipelineMisses = renderMisses + computeMisses;
      const totalHits = pipelineHits + layoutHits + samplerHits;
      const totalMisses = pipelineMisses + layoutMisses + samplerMisses;
      const compileCount = this._stats.compileCount;
      const totalCompileMs =
        Number.isFinite(this._stats.totalCompileMs) && this._stats.totalCompileMs > 0
          ? this._stats.totalCompileMs
          : 0;
      const avgCompileMs =
        compileCount > 0 && Number.isFinite(totalCompileMs / compileCount)
          ? totalCompileMs / compileCount
          : 0;
      const maxCompileMs =
        Number.isFinite(this._stats.maxCompileMs) && this._stats.maxCompileMs > 0
          ? this._stats.maxCompileMs
          : 0;
      const totalHitRate = computeClampedHitRate(totalHits, totalMisses);
      const compileLatency = this._computeCompileLatencyStats();
      const reclaimedCount =
        typeof this._stats.reclaimedCount === 'number' &&
        Number.isFinite(this._stats.reclaimedCount) &&
        this._stats.reclaimedCount > 0
          ? this._stats.reclaimedCount
          : 0;

      const stats = {
        hits: totalHits,
        misses: totalMisses,
        pipelineHits,
        pipelineMisses,
        fastLookupHits,
        fastLookupMisses,
        fastLookupHitRate,
        negativeHits: this._stats.quarantineHits,
        negativeCacheHits: this._stats.quarantineHits,
        negativeCacheSize: this._quarantinedKeys.size,
        negativeCacheEvictions: this._stats.negativeCacheEvictions,
        hitRate: totalHitRate,
        layoutDedupHits: layoutHits,
        inlineSamplerLayouts: this._stats.inlineSamplerLayouts,
        avgCompileMs,
        shaderPackGeneration: this._shaderPackGeneration,
        renderHits,
        renderMisses,
        computeHits,
        computeMisses,
        layoutHits,
        layoutMisses,
        samplerHits,
        samplerMisses,
        inFlightDedupes: this._stats.inFlightDedupes,
        evictions: this._stats.evictions,
        reclaimedCount,
        renderCount: this._renderPipelines.size,
        computeCount: this._computePipelines.size,
        layoutCount: this._bindGroupLayouts.size,
        fallbackSamplerCount: this._defaultSamplers.size,
        compileCount,
        totalCompileMs,
        maxCompileMs,
        p50Ms: compileLatency.p50Ms,
        p95Ms: compileLatency.p95Ms,
        maxMs: compileLatency.maxMs,
        slowCompilesOverBudget: compileLatency.slowCompilesOverBudget,
        compileLatency,
        quarantineHits: this._stats.quarantineHits,
        quarantinedKeys: this._quarantinedKeys.size,
        fallbackNormalizedCount: this._stats.fallbackNormalizedCount,
        vertexLayoutNormalizedCount: this._stats.vertexLayoutNormalizedCount,
        layoutNormalizedCount: this._stats.layoutNormalizedCount,
        fallbackRecoveryCount: this._stats.fallbackRecoveryCount,
        pipelineErrorCount: this._stats.pipelineErrorCount,
        pipelineErrorHistorySize: this._pipelineErrors.length,
        maxErrorHistory: this._maxErrorHistory,
        fallbackSamplersCreated: this._stats.fallbackSamplersCreated,
        fallbackSamplerBindingsSynthesized: this._stats.fallbackSamplerBindingsSynthesized,
        blendPipelineVariants: this._stats.blendPipelineVariants,
        srgbPipelineVariants: this._stats.srgbPipelineVariants,
        interstagePatchedPipelines: this._stats.interstagePatchedPipelines,
        interstageFlatFixes: this._stats.interstageFlatFixes,
        interstageMissingLocationFixes: this._stats.interstageMissingLocationFixes,
        cacheBreakdown: {
          render: {
            hits: renderHits,
            misses: renderMisses,
            hitRate: computeClampedHitRate(renderHits, renderMisses),
          },
          compute: {
            hits: computeHits,
            misses: computeMisses,
            hitRate: computeClampedHitRate(computeHits, computeMisses),
          },
          layout: {
            hits: layoutHits,
            misses: layoutMisses,
            hitRate: computeClampedHitRate(layoutHits, layoutMisses),
          },
          sampler: {
            hits: samplerHits,
            misses: samplerMisses,
            hitRate: computeClampedHitRate(samplerHits, samplerMisses),
          },
          total: {
            hits: totalHits,
            misses: totalMisses,
            hitRate: totalHitRate,
          },
        },
      };
      // W379: Attach sanitized quarantine reason breakdown & draw promotion counters as
      // non-enumerable properties so legacy deepEqual snapshots keep their exact own-enumerable shape.
      Object.defineProperties(stats, {
        quarantinedByReason: {
          value: this._getQuarantinedByReason(),
          enumerable: false,
          configurable: true,
        },
        quarantineFailuresByReason: {
          value: { ...this._quarantineFailuresByReason },
          enumerable: false,
          configurable: true,
        },
        drawnFirstPromotions: {
          value: this._drawnFirstPromotions,
          enumerable: false,
          configurable: true,
        },
        interstageLocationRemapFixes: {
          value: this._stats.interstageLocationRemapFixes,
          enumerable: false,
          configurable: true,
        },
        interstageSyntheticVsFixes: {
          value: this._stats.interstageSyntheticVsFixes,
          enumerable: false,
          configurable: true,
        },
        stageLimitSkips: {
          value: this._stageLimitTracker.totalSkips,
          enumerable: false,
          configurable: true,
        },
        stageLimitByCategory: {
          value: { ...this._stageLimitTracker.byCategory },
          enumerable: false,
          configurable: true,
        },
        overLimitBindGroupLayouts: {
          value: this._overLimitBindGroupLayouts,
          enumerable: false,
          configurable: true,
        },
        overLimitPipelineLayouts: {
          value: this._overLimitPipelineLayouts,
          enumerable: false,
          configurable: true,
        },
        shaderModuleLru: {
          value: this.getShaderModuleLruStats(),
          enumerable: false,
          configurable: true,
        },
        wgslSourceBytesRetained: {
          value: this._wgslSourceBytesRetained,
          enumerable: false,
          configurable: true,
        },
        wgslSourceBytesReleased: {
          value: this._stats.wgslSourceBytesReleased,
          enumerable: false,
          configurable: true,
        },
        wgslSourceEvictions: {
          value: this._stats.wgslSourceEvictions,
          enumerable: false,
          configurable: true,
        },
        wgslSourceLazyFetches: {
          value: this._stats.wgslSourceLazyFetches,
          enumerable: false,
          configurable: true,
        },
        wgslSourceEntriesRetained: {
          value: this._wgslSourceLru.size,
          enumerable: false,
          configurable: true,
        },
        maxRetainedWgslSourceBytes: {
          value: this._maxRetainedWgslSourceBytes,
          enumerable: false,
          configurable: true,
        },
      });
      const gateStats = this.getCompileGateStats();
      Object.defineProperties(stats, {
        compileCap: {
          value: gateStats ? gateStats.compileCap : 0,
          enumerable: false,
          configurable: true,
        },
        compileCapSource: {
          value: gateStats ? gateStats.compileCapSource : 'unbounded',
          enumerable: false,
          configurable: true,
        },
        compileGated: {
          value: gateStats ? gateStats.compileGated : 0,
          enumerable: false,
          configurable: true,
        },
        compileGatedForced: {
          value: gateStats ? gateStats.compileGatedForced : 0,
          enumerable: false,
          configurable: true,
        },
        compileInflightMax: {
          value: gateStats ? gateStats.compileInflightMax : 0,
          enumerable: false,
          configurable: true,
        },
        compileInFlight: {
          value: gateStats ? gateStats.inFlight : 0,
          enumerable: false,
          configurable: true,
        },
        compileQueued: {
          value: gateStats ? gateStats.queued : 0,
          enumerable: false,
          configurable: true,
        },
      });
      return stats;
    }
  }

  const exportedApi = {
    DEFAULT_MAX_RENDER_PIPELINES,
    DEFAULT_MAX_COMPUTE_PIPELINES,
    DEFAULT_MAX_BIND_GROUP_LAYOUTS,
    DEFAULT_MAX_FAST_LOOKUP_ENTRIES,
    DEFAULT_PREWARM_CONCURRENCY,
    DEFAULT_COMPILE_BUDGET_MS,
    DEFAULT_COMPILE_LATENCY_WINDOW_SIZE,
    PIPELINE_PRIORITY_TIERS,
    PIPELINE_PRIORITY_RANKS,
    PIPELINE_FAILURE_REASON,
    DEFAULT_MAX_ERROR_HISTORY,
    DEFAULT_MAX_QUARANTINED_KEYS,
    DEFAULT_MAX_NEGATIVE_CACHE_ENTRIES,
    DEFAULT_MAX_INTERSTAGE_MODULES,
    DEFAULT_MAX_INTERSTAGE_INTERFACE_CACHE,
    DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES,
    MAX_PIPELINE_ERROR_MESSAGE_LENGTH,
    DEFAULT_MAX_VERTEX_BUFFERS,
    DEFAULT_MAX_VERTEX_ATTRIBUTES,
    DEFAULT_MAX_VERTEX_BUFFER_STRIDE,
    FRAME1_VERTEX_STRIDE_24B,
    FRAME1_CBV_MIN_BINDING_SIZE,
    SHADER_STAGE_BITS,
    VERTEX_FORMAT_BYTE_SIZES,
    FRAME1_VERTEX_LAYOUT_24B,
    FALLBACK_BIND_GROUP_ENTRIES,
    DEFAULT_SAMPLER_DESCRIPTORS,
    fnv1a64Hex,
    buildFastPipelineKey,
    computeFastDescriptorHash,
    hashDescriptorKey,
    registerShaderModuleId,
    registerShaderModuleSource,
    getRegisteredShaderModuleSource,
    releaseShaderModuleSource,
    getRegisteredShaderModuleSummary,
    registerShaderModuleReflection,
    getRegisteredShaderModuleReflection,
    parseInterstageInterface,
    computeInterstageLocationRemaps,
    computePsRemapPlanFromInterface,
    remapPsInputLocationsWgsl,
    buildSyntheticFullscreenVertexWgsl,
    analyzeInterstageCompatibility,
    patchInterstageWgsl,
    getColorTargetExpectedOutput,
    parseFragmentOutputs,
    analyzeFragmentTargetCompatibility,
    patchFragmentTargetsWgsl,
    normalizeVisibility,
    normalizeFallbackProfile,
    normalizePipelinePriority,
    normalizeDefaultSamplerKind,
    buildDefaultSamplerDescriptor,
    isSrgbColorFormat,
    getVertexFormatByteSize,
    buildVertexBufferLayoutForStride,
    normalizeVertexBufferLayouts,
    buildFallbackBindGroupLayoutDescriptor,
    normalizeRenderPipelineDescriptor,
    sanitizePipelineErrorMessage,
    classifyQuarantineReason,
    WebGpuPipelineCache,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PipelineCache = exportedApi;
  } else if (root) {
    root.PlayGta6PipelineCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
