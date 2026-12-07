'use strict';

// WebGPU draw executor with Frame-1 DrawInstanced(3, 1) / 24B-stride / CBV fallback profile
// routing (Track 3/4 task G38). Zero external dependencies; UMD export for Web Workers
// (globalThis.PlayGta6DrawExecutor) and Node.js (module.exports).
//
// Delegates per-pass WebGPU state-diff tracking, fixed-slot arrays/bitmasks, dynamic-offset
// equality, and pipeline-switch resets to web/workers/draw_pass_state.js
// (globalThis.PlayGta6DrawPassState), and mesh-shader compute-then-draw orchestration,
// GPU-clamped indirect draw/dispatch, and draw-state validation/normalization helpers to
// web/workers/draw_mesh_indirect.js (globalThis.PlayGta6DrawMeshIndirect).

(function (root) {
  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (root && root[globalKey]) {
      return root[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
      if (root && root[globalKey]) {
        return root[globalKey];
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling module unavailable in isolated environments.
      }
    }
    return null;
  }

  const passStateMod = resolveSiblingModule('PlayGta6DrawPassState', './draw_pass_state.js');
  const meshIndirectMod = resolveSiblingModule('PlayGta6DrawMeshIndirect', './draw_mesh_indirect.js');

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
        // Optional sibling module unavailable in isolated environments.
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

  const FALLBACK_2D_FLOAT_TEXTURE_ENTRY = Object.freeze({
    texture: Object.freeze({
      viewDimension: '2d',
      sampleType: 'float',
      multisampled: false,
    }),
  });

  // Minimal bare-VM fallback helpers used ONLY when draw_executor.js is evaluated in an
  // isolated vm sandbox with neither require(), importScripts() for sibling modules, nor
  // preloaded PlayGta6DrawPassState / PlayGta6DrawMeshIndirect globals.
  const FALLBACK_PROFILE = meshIndirectMod
    ? meshIndirectMod.FALLBACK_PROFILE
    : Object.freeze({
        DEFAULT: 'default',
        FULLSCREEN_TRIANGLE_CBV: 'fullscreen_triangle_cbv',
        TEXTURED_QUAD_24B: 'textured_quad_24b',
        SPLASH_RECT_24B: 'splash_rect_24b',
      });

  const TEXTURED_QUAD_VERTEX_STRIDE = meshIndirectMod
    ? meshIndirectMod.TEXTURED_QUAD_VERTEX_STRIDE
    : 24;
  const FRAME1_CBV_MIN_BYTES = meshIndirectMod ? meshIndirectMod.FRAME1_CBV_MIN_BYTES : 256;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = meshIndirectMod
    ? meshIndirectMod.DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION
    : 65535;
  const DEFAULT_COLOR_FORMAT = 'bgra8unorm';
  const DEFAULT_TOPOLOGY = 'triangle-list';
  const DEFAULT_MAX_FALLBACK_PIPELINES = 128;
  const DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES = 2048;
  const DEFAULT_MAX_WGSL_HASH_CACHE_ENTRIES = 256;
  const MAX_VIEWS_PER_TEXTURE = 64;
  const MAX_OVERFLOW_BIND_GROUP_LAYOUTS = 64;

  const ROUTER_PROFILE_OPTS = Object.freeze({
    [FALLBACK_PROFILE.DEFAULT]: Object.freeze({ profile: FALLBACK_PROFILE.DEFAULT }),
    [FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV]: Object.freeze({
      profile: FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    }),
    [FALLBACK_PROFILE.TEXTURED_QUAD_24B]: Object.freeze({
      profile: FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    }),
    [FALLBACK_PROFILE.SPLASH_RECT_24B]: Object.freeze({
      profile: FALLBACK_PROFILE.SPLASH_RECT_24B,
    }),
  });

  // BindGroupCache owner kind constants (matching web/workers/bind_group_cache.js).
  const BG_OWNER_LAYOUT = 1;
  const BG_OWNER_PIPELINE = 2;
  const BG_OWNER_FALLBACK_CBV = 3;
  const BG_OWNER_FALLBACK_TEX = 4;
  const BG_OWNER_FALLBACK_SPLASH = 5;

  // Integer status codes for zero-allocation index buffer validation & pass binding.
  const IB_STATUS_INVALID = passStateMod ? passStateMod.IB_STATUS_INVALID : 0;
  const IB_STATUS_INVALID_RANGE = passStateMod ? passStateMod.IB_STATUS_INVALID_RANGE : 1;
  const IB_STATUS_ELIDED = passStateMod ? passStateMod.IB_STATUS_ELIDED : 3;

  // Bitmask flags cached per pipeline object for zero-allocation UI/glyph/video draw accounting.
  const PIPE_FLAG_ALPHA_BLEND = 1 << 0;
  const PIPE_FLAG_UI_QUAD = 1 << 1;
  const PIPE_FLAG_FONT_GLYPH = 1 << 2;
  const PIPE_FLAG_VIDEO = 1 << 3;
  const PIPE_FLAG_RECTLIST = 1 << 4;
  const PIPE_FLAG_STRIDE_24 = 1 << 5;
  const PIPE_FLAG_CLEAR = 1 << 6;

  const FALLBACK_VERTEX_LAYOUT_24B = meshIndirectMod
    ? meshIndirectMod.FALLBACK_VERTEX_LAYOUT_24B
    : Object.freeze({
        arrayStride: TEXTURED_QUAD_VERTEX_STRIDE,
        stepMode: 'vertex',
        attributes: Object.freeze([
          Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x4' }),
          Object.freeze({ shaderLocation: 1, offset: 16, format: 'float32x2' }),
        ]),
      });

  const FRAME1_SPLASH_VERTEX_LAYOUT_24B = meshIndirectMod
    ? meshIndirectMod.FRAME1_SPLASH_VERTEX_LAYOUT_24B
    : Object.freeze({
        arrayStride: TEXTURED_QUAD_VERTEX_STRIDE,
        stepMode: 'vertex',
        attributes: Object.freeze([
          Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x3' }),
          Object.freeze({ shaderLocation: 1, offset: 12, format: 'unorm8x4' }),
          Object.freeze({ shaderLocation: 2, offset: 16, format: 'float32x2' }),
        ]),
      });

  const BUFFER_USAGE = meshIndirectMod
    ? meshIndirectMod.BUFFER_USAGE
    : Object.freeze({
        COPY_DST: 0x0008,
        INDEX: 0x0010,
        VERTEX: 0x0020,
        UNIFORM: 0x0040,
        INDIRECT: 0x0100,
      });

  const TEXTURE_USAGE = meshIndirectMod
    ? meshIndirectMod.TEXTURE_USAGE
    : Object.freeze({
        COPY_DST: 0x02,
        TEXTURE_BINDING: 0x04,
      });

  // Minimal safe built-in WGSL used only when no ShaderFallbackRouter is available at all.
  const EMERGENCY_BUILTIN_WGSL = Object.freeze({
    vertex: [
      '@vertex',
      'fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {',
      '    var positions = array<vec2<f32>, 3>(',
      '        vec2<f32>(-1.0, -1.0),',
      '        vec2<f32>(3.0, -1.0),',
      '        vec2<f32>(-1.0, 3.0),',
      '    );',
      '    let p = positions[vertex_index % 3u];',
      '    return vec4<f32>(p, 0.0, 1.0);',
      '}',
      '',
    ].join('\n'),
    fragment: [
      '@fragment',
      'fn fs_main() -> @location(0) vec4<f32> {',
      '    return vec4<f32>(0.05, 0.07, 0.11, 1.0);',
      '}',
      '',
    ].join('\n'),
  });

  const EMERGENCY_BUILTIN_RESULT_VS = Object.freeze({
    wgsl: EMERGENCY_BUILTIN_WGSL.vertex,
    source: 'builtin',
    entryPoint: 'vs_main',
    resolvedHash: null,
    profile: FALLBACK_PROFILE.DEFAULT,
  });

  const EMERGENCY_BUILTIN_RESULT_FS = Object.freeze({
    wgsl: EMERGENCY_BUILTIN_WGSL.fragment,
    source: 'builtin',
    entryPoint: 'fs_main',
    resolvedHash: null,
    profile: FALLBACK_PROFILE.DEFAULT,
  });

  function destroyResourceSafe(res) {
    if (res && typeof res.destroy === 'function') {
      try {
        res.destroy();
      } catch (_err) {
        // Ignore cleanup errors on already-lost devices.
      }
    }
  }

  // Direct monomorphic function bindings from extracted modules (with bare-VM fallbacks).
  const buildCoercedViewDescriptor = meshIndirectMod
    ? meshIndirectMod.buildCoercedViewDescriptor
    : (desc) => desc;
  const normalizeProfileName = meshIndirectMod
    ? meshIndirectMod.normalizeProfileName
    : () => FALLBACK_PROFILE.DEFAULT;
  const toNonNegativeInt = meshIndirectMod
    ? meshIndirectMod.toNonNegativeInt
    : (v, fb) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.trunc(v) : fb);
  const normalizeSignedBaseVertex = meshIndirectMod
    ? meshIndirectMod.normalizeSignedBaseVertex
    : (v) => {
        if (typeof v !== 'number' || !Number.isFinite(v)) return 0;
        const t = Math.trunc(v);
        if (t < -0x80000000) return -0x80000000;
        if (t > 0x7fffffff) return 0x7fffffff;
        return t | 0;
      };
  const U32_MAX = 0xffffffff;
  const fnv1a64Hex = meshIndirectMod ? meshIndirectMod.fnv1a64Hex : (t) => String(t || '');
  const DEFAULT_MISSING_VS_HASH = fnv1a64Hex('missing:vertex:0');
  const DEFAULT_MISSING_FS_HASH = fnv1a64Hex('missing:fragment:0');
  const isRectListTopology = meshIndirectMod
    ? meshIndirectMod.isRectListTopology
    : (t) => typeof t === 'string' && (t.trim().toLowerCase() === 'rect-list' || t.trim().toLowerCase() === 'rectlist');
  const isRectListDrawState = meshIndirectMod
    ? meshIndirectMod.isRectListDrawState
    : (s) => Boolean(s && (s.isRectList === true || isRectListTopology(s.topology)));
  const expandRectListVertices24B = meshIndirectMod
    ? meshIndirectMod.expandRectListVertices24B
    : () => new Uint8Array(0);
  const selectFallbackShaderProfile = meshIndirectMod
    ? meshIndirectMod.selectFallbackShaderProfile
    : function bareSelectFallbackShaderProfile(drawState) {
        if (!drawState || typeof drawState !== 'object') return FALLBACK_PROFILE.DEFAULT;
        const vc = toNonNegativeInt(drawState.vertexCount, 0);
        const has24 = drawState.vertexStride === TEXTURED_QUAD_VERTEX_STRIDE;
        if (isRectListDrawState(drawState) && has24) return FALLBACK_PROFILE.SPLASH_RECT_24B;
        if (vc === 3 && (drawState.hasBoundCbv === true || drawState.hasCbv === true) && !drawState.hasBoundTexture) {
          return FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV;
        }
        if (has24 && (drawState.hasBoundTexture || drawState.hasBoundSampler)) {
          return FALLBACK_PROFILE.TEXTURED_QUAD_24B;
        }
        return FALLBACK_PROFILE.DEFAULT;
      };
  const unwrapRouterResult = meshIndirectMod ? meshIndirectMod.unwrapRouterResult : () => null;
  const unwrapRouterResultInto =
    meshIndirectMod && typeof meshIndirectMod.unwrapRouterResultInto === 'function'
      ? meshIndirectMod.unwrapRouterResultInto
      : (raw, stageName) => unwrapRouterResult(raw, stageName);
  const inferEffectiveProfileFromWgsl = meshIndirectMod
    ? meshIndirectMod.inferEffectiveProfileFromWgsl
    : () => FALLBACK_PROFILE.DEFAULT;
  const isValidCbvBinding = meshIndirectMod ? meshIndirectMod.isValidCbvBinding : () => false;
  const isValidVertexBufferParts = meshIndirectMod
    ? meshIndirectMod.isValidVertexBufferParts
    : () => false;
  const isValidVertexBufferBinding = meshIndirectMod
    ? meshIndirectMod.isValidVertexBufferBinding
    : () => false;
  const isValidTextureOrView = meshIndirectMod ? meshIndirectMod.isValidTextureOrView : () => false;
  const unwrapSampler = meshIndirectMod ? meshIndirectMod.unwrapSampler : () => null;
  const hasAlphaBlendDescriptor = meshIndirectMod
    ? meshIndirectMod.hasAlphaBlendDescriptor
    : () => false;

  const initMeshIndirectScratch = meshIndirectMod
    ? meshIndirectMod.initMeshIndirectScratch
    : () => {};
  const resetMeshIndirectScratchFn = meshIndirectMod
    ? meshIndirectMod.resetMeshIndirectScratch
    : () => {};
  const supportsIndirectFirstInstanceFn = meshIndirectMod
    ? meshIndirectMod.supportsIndirectFirstInstance
    : () => false;
  const getIndirectClampExecutorFn = meshIndirectMod
    ? meshIndirectMod.getIndirectClampExecutor
    : () => null;
  const executeComputeCoreFn = meshIndirectMod ? meshIndirectMod.executeComputeCore : null;
  const executeComputeFn = meshIndirectMod ? meshIndirectMod.executeCompute : null;
  const clampIndirectArgsFn = meshIndirectMod ? meshIndirectMod.clampIndirectArgs : null;
  const executeClampedDrawIndirectFn = meshIndirectMod
    ? meshIndirectMod.executeClampedDrawIndirect
    : null;
  const executeClampedDrawIndexedIndirectFn = meshIndirectMod
    ? meshIndirectMod.executeClampedDrawIndexedIndirect
    : null;
  const executeClampedDispatchIndirectFn = meshIndirectMod
    ? meshIndirectMod.executeClampedDispatchIndirect
    : null;
  const executeMeshComputeDrawFn = meshIndirectMod
    ? meshIndirectMod.executeMeshComputeDraw
    : null;
  const executeMultiPassInstancedDrawFn = meshIndirectMod
    ? meshIndirectMod.executeMultiPassInstancedDraw
    : null;
  const executeDrawIndirectCoreFn = meshIndirectMod
    ? meshIndirectMod.executeDrawIndirectCore
    : null;

  const createDrawResultObject = passStateMod
    ? passStateMod.createDrawResultObject
    : () => ({ executed: false, skipped: true, reason: 'pass-state-unavailable' });
  const resetDrawResultInPlace = passStateMod
    ? passStateMod.resetDrawResultInPlace
    : (out) => out;
  const createZeroedStats = passStateMod
    ? passStateMod.createZeroedStats
    : () => ({
        skippedByReason: {},
        fallbackProfileCounts: {
          [FALLBACK_PROFILE.DEFAULT]: 0,
          [FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV]: 0,
          [FALLBACK_PROFILE.TEXTURED_QUAD_24B]: 0,
          [FALLBACK_PROFILE.SPLASH_RECT_24B]: 0,
        },
      });
  const computeStateElisionHitRate = passStateMod
    ? passStateMod.computeStateElisionHitRate
    : () => 0;
  const initPassStateFields = passStateMod
    ? passStateMod.initPassStateFields
    : (target) => {
        target._activePipeline = null;
        target._activeComputePipeline = null;
        target._boundPass = null;
        target._boundPipeline = null;
        target._cbvs = new Map();
        target._textures = new Map();
        target._samplers = new Map();
      };
  const clearBoundBindGroupsFn = passStateMod ? passStateMod.clearBoundBindGroups : () => {};
  const clearBoundVertexBuffersFn = passStateMod ? passStateMod.clearBoundVertexBuffers : () => {};
  const clearBoundPassStateFn = passStateMod ? passStateMod.clearBoundPassState : () => {};
  const syncPassTrackingFn = passStateMod ? passStateMod.syncPassTracking : () => {};
  const invalidateBoundBufferSlotFn = passStateMod ? passStateMod.invalidateBoundBufferSlot : () => {};
  const invalidateBoundBindGroupsByResourceFn =
    passStateMod && typeof passStateMod.invalidateBoundBindGroupsByResource === 'function'
      ? passStateMod.invalidateBoundBindGroupsByResource
      : clearBoundBindGroupsFn;
  const invalidateBoundPipelineFn = passStateMod && typeof passStateMod.invalidateBoundPipeline === 'function'
    ? passStateMod.invalidateBoundPipeline
    : () => {};
  const resetStateFn = passStateMod ? passStateMod.resetState : () => {};
  const fastDynamicOffsetsEqualFn = passStateMod ? passStateMod.fastDynamicOffsetsEqual : () => false;
  const copyFastDynamicOffsetsFn = passStateMod ? passStateMod.copyFastDynamicOffsets : () => {};
  const bindPipelineOnPassFn = passStateMod ? passStateMod.bindPipelineOnPass : () => false;
  const bindFastBindGroupOnPassSyncedFn = passStateMod
    ? passStateMod.bindFastBindGroupOnPassSynced
    : () => false;
  const bindBindGroupOnPassFn = passStateMod ? passStateMod.bindBindGroupOnPass : () => false;
  const bindFastVertexBufferOnPassSyncedFn = passStateMod
    ? passStateMod.bindFastVertexBufferOnPassSynced
    : () => false;
  const bindVertexBufferOnPassFn = passStateMod ? passStateMod.bindVertexBufferOnPass : () => false;
  const bindIndexBufferOnPassFn = passStateMod ? passStateMod.bindIndexBufferOnPass : () => false;
  const bindViewportOnPassFn = passStateMod ? passStateMod.bindViewportOnPass : () => -1;
  const bindScissorRectOnPassFn = passStateMod ? passStateMod.bindScissorRectOnPass : () => -1;
  const bindBlendConstantOnPassFn = passStateMod ? passStateMod.bindBlendConstantOnPass : () => -1;
  const bindStencilReferenceOnPassFn = passStateMod
    ? passStateMod.bindStencilReferenceOnPass
    : () => -1;
  const bindPassDynamicStateFn = passStateMod ? passStateMod.bindPassDynamicState : () => {};
  const setVertexBufferFn = passStateMod ? passStateMod.setVertexBuffer : () => false;
  const setIndexBufferFn = passStateMod ? passStateMod.setIndexBuffer : () => false;
  const setBindGroupFn = passStateMod ? passStateMod.setBindGroup : () => false;
  const setConstantBufferFn = passStateMod ? passStateMod.setConstantBuffer : () => false;
  const setTextureFn = passStateMod ? passStateMod.setTexture : () => false;
  const setSamplerFn = passStateMod ? passStateMod.setSampler : () => false;
  const setViewportFn = passStateMod ? passStateMod.setViewport : () => false;
  const setScissorRectFn = passStateMod ? passStateMod.setScissorRect : () => false;
  const setBlendConstantFn = passStateMod ? passStateMod.setBlendConstant : () => false;
  const setStencilReferenceFn = passStateMod ? passStateMod.setStencilReference : () => false;
  const materializeStagedBindGroupDescriptorFn = passStateMod
    ? passStateMod.materializeStagedBindGroupDescriptor
    : () => null;
  const getBoundPassStateFn = passStateMod ? passStateMod.getBoundPassState : () => ({});
  const getDrawStateFn = passStateMod ? passStateMod.getDrawState : () => ({});
  const populateScratchDrawStateFn = passStateMod
    ? passStateMod.populateScratchDrawState
    : () => ({});
  const bindNormalResourcesFn = passStateMod ? passStateMod.bindNormalResources : () => {};
  const validateAndBindIndexBufferFn = passStateMod
    ? passStateMod.validateAndBindIndexBuffer
    : () => IB_STATUS_INVALID;

  function resolveBindGroupCacheModule() {
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6BindGroupCache &&
      typeof globalThis.PlayGta6BindGroupCache.BindGroupCache === 'function'
    ) {
      return globalThis.PlayGta6BindGroupCache;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./bind_group_cache.js');
      } catch (_err) {
        // Optional helper unavailable in this worker context.
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6BindGroupCache &&
        typeof globalThis.PlayGta6BindGroupCache.BindGroupCache === 'function'
      ) {
        return globalThis.PlayGta6BindGroupCache;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_cache.js');
        if (mod && typeof mod.BindGroupCache === 'function') {
          return mod;
        }
      } catch (_err) {
        // Optional helper unavailable in this Node context.
      }
    }
    return null;
  }

  function resolveShaderFallbackRouterCtor() {
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6ShaderFallbackRouter &&
      typeof globalThis.PlayGta6ShaderFallbackRouter.ShaderFallbackRouter === 'function'
    ) {
      return globalThis.PlayGta6ShaderFallbackRouter.ShaderFallbackRouter;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./shader_fallback_router.js');
      } catch (_err) {
        // Optional helper unavailable in this worker context.
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6ShaderFallbackRouter &&
        typeof globalThis.PlayGta6ShaderFallbackRouter.ShaderFallbackRouter === 'function'
      ) {
        return globalThis.PlayGta6ShaderFallbackRouter.ShaderFallbackRouter;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./shader_fallback_router.js');
        if (mod && typeof mod.ShaderFallbackRouter === 'function') {
          return mod.ShaderFallbackRouter;
        }
      } catch (_err) {
        // Optional helper unavailable in this Node context.
      }
    }
    return null;
  }

  /**
   * WebGPU draw executor with G34 fallback WGSL profile routing and Frame-1
   * bind-group / vertex-buffer hardening.
   */
  class DrawExecutor {
    /**
     * @param {{
     *   device?: object | null,
     *   shaderFallbackRouter?: object | null,
     *   pipelineCache?: object | null,
     *   format?: string,
     *   depthStencilFormat?: string | null,
     *   maxFallbackPipelines?: number,
     *   maxBindGroupCacheEntries?: number,
     *   enableShaderFallback?: boolean,
     *   enableBindGroupCache?: boolean,
     *   elideRedundantState?: boolean,
     *   elideRedundantPipelines?: boolean,
     *   elideRedundantBindGroups?: boolean,
     *   elideRedundantVertexBuffers?: boolean,
     *   elideRedundantIndexBuffers?: boolean,
     *   elideRedundantViewportScissor?: boolean,
     *   elideRedundantBlendStencil?: boolean,
     *   onWarning?: (message: string, meta?: object) => void,
     * }} [options]
     */
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('DrawExecutor options must be an object');
      }
      const opts = options || {};

      this._device = opts.device !== undefined ? opts.device : null;
      this._pipelineCache = opts.pipelineCache !== undefined ? opts.pipelineCache : null;
      this._format =
        typeof opts.format === 'string' && opts.format.length > 0
          ? opts.format
          : DEFAULT_COLOR_FORMAT;
      this._depthStencilFormat =
        typeof opts.depthStencilFormat === 'string' && opts.depthStencilFormat.length > 0
          ? opts.depthStencilFormat
          : null;

      const maxPipelines =
        opts.maxFallbackPipelines !== undefined
          ? opts.maxFallbackPipelines
          : DEFAULT_MAX_FALLBACK_PIPELINES;
      if (!Number.isInteger(maxPipelines) || maxPipelines < 1) {
        throw new RangeError(
          `maxFallbackPipelines must be a positive integer, got ${maxPipelines}`
        );
      }
      this._maxFallbackPipelines = maxPipelines;

      const maxBindGroupCache =
        opts.maxBindGroupCacheEntries !== undefined
          ? opts.maxBindGroupCacheEntries
          : DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES;
      if (!Number.isInteger(maxBindGroupCache) || maxBindGroupCache < 1) {
        throw new RangeError(
          `maxBindGroupCacheEntries must be a positive integer, got ${maxBindGroupCache}`
        );
      }
      this._maxBindGroupCacheEntries = maxBindGroupCache;
      this._enableBindGroupCache = opts.enableBindGroupCache !== false;
      this._enableShaderFallback = opts.enableShaderFallback !== false;

      const defaultElide = opts.elideRedundantState !== false;
      this._elideRedundantPipelines =
        opts.elideRedundantPipelines !== undefined
          ? Boolean(opts.elideRedundantPipelines)
          : defaultElide;
      this._elideRedundantBindGroups =
        opts.elideRedundantBindGroups !== undefined
          ? Boolean(opts.elideRedundantBindGroups)
          : defaultElide;
      this._elideRedundantVertexBuffers =
        opts.elideRedundantVertexBuffers !== undefined
          ? Boolean(opts.elideRedundantVertexBuffers)
          : defaultElide;
      this._elideRedundantIndexBuffers =
        opts.elideRedundantIndexBuffers !== undefined
          ? Boolean(opts.elideRedundantIndexBuffers)
          : defaultElide;
      this._elideRedundantViewportScissor =
        opts.elideRedundantViewportScissor !== undefined
          ? Boolean(opts.elideRedundantViewportScissor)
          : defaultElide;
      this._elideRedundantBlendStencil =
        opts.elideRedundantBlendStencil !== undefined
          ? Boolean(opts.elideRedundantBlendStencil)
          : defaultElide;
      this._reuseDrawResult = opts.reuseDrawResult === true;
      this._onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
      this._indirectClampExecutor =
        opts.indirectClampExecutor !== undefined ? opts.indirectClampExecutor : null;
      this._ownsIndirectClampExecutor = false;
      this._indirectFirstInstanceOverride =
        opts.indirectFirstInstance !== undefined ? Boolean(opts.indirectFirstInstance) : null;
      this._maxComputeWorkgroupsOverride =
        typeof opts.maxComputeWorkgroupsPerDimension === 'number' &&
        Number.isInteger(opts.maxComputeWorkgroupsPerDimension) &&
        opts.maxComputeWorkgroupsPerDimension >= 1
          ? opts.maxComputeWorkgroupsPerDimension
          : null;
      this._cachedMaxComputeWorkgroups = this._computeMaxComputeWorkgroups();

      if (opts.shaderFallbackRouter !== undefined) {
        this._shaderFallbackRouter = opts.shaderFallbackRouter;
      } else if (this._enableShaderFallback) {
        const RouterCtor = resolveShaderFallbackRouterCtor();
        this._shaderFallbackRouter = RouterCtor ? new RouterCtor() : null;
      } else {
        this._shaderFallbackRouter = null;
      }

      // Initialize per-pass state-diff slot arrays/bitmasks & mesh/indirect scratch structs.
      initPassStateFields(this);
      initMeshIndirectScratch(this);

      this._tmpFallbackBgResult = {
        ok: false,
        substitutedCbv: false,
        substitutedTexture: false,
        substitutedSampler: false,
        cacheHit: false,
        bindGroupElided: false,
      };
      this._tmpFallbackVbResult = {
        ok: false,
        substitutedVertexBuffer: false,
        vertexBufferElided: false,
        effectiveVertexCount: 0,
        effectiveFirstVertex: 0,
      };
      this._reusableFrameSummary = {
        hasNonClearDraw: false,
        realPackDrawsThisFrame: 0,
        fallbackDrawsThisFrame: 0,
        drawsThisFrame: 0,
      };
      this._scratchCbvCandidate = { buffer: null, offset: 0, size: null };
      this._scratchResolvedFallback = {
        selectedProfile: null,
        effectiveProfile: null,
        vertex: null,
        fragment: null,
      };
      this._scratchRouterVs = {
        wgsl: null,
        source: null,
        entryPoint: null,
        resolvedHash: null,
        profile: null,
      };
      this._scratchRouterFs = {
        wgsl: null,
        source: null,
        entryPoint: null,
        resolvedHash: null,
        profile: null,
      };
      this._scratchComputeArgs = {
        workgroupCountX: 0,
        workgroupCountY: 1,
        workgroupCountZ: 1,
      };
      this._scratchComputeIndirectArgs = {
        indirect: true,
        indirectBuffer: null,
        indirectOffset: 0,
      };
      // 1-entry fast-hit caches for repeated draws sharing a pipeline or fallback profile.
      this._lastMetaPipe = null;
      this._lastMetaFlags = 0;
      this._lastFbPipe = null;
      this._lastFbProfile = null;
      this._lastFbVsWgsl = null;
      this._lastFbFsWgsl = null;
      this._lastFbFormat = null;
      this._lastFbTopology = null;
      this._lastFbSampleCount = 0;
      this._lastFbDepthFormat = null;

      // Device-scoped resource caches & object identity maps (WeakMap avoids retention leaks).
      this._fallbackPipelineCache = new Map();
      this._fallbackShaderModuleCache = new Map();

      // BindGroupCache module wiring (#2279): supports injected instance or auto-loaded
      // web/workers/bind_group_cache.js (globalThis.PlayGta6BindGroupCache / importScripts / require).
      if (opts.bindGroupCache !== undefined && opts.bindGroupCache !== null) {
        this._bindGroupCache = opts.bindGroupCache;
        this._ownsBindGroupCache = false;
      } else {
        const bgMod = resolveBindGroupCacheModule();
        if (bgMod && typeof bgMod.BindGroupCache === 'function') {
          this._bindGroupCache = new bgMod.BindGroupCache({
            device: this._device,
            maxEntries: this._maxBindGroupCacheEntries,
            enabled: this._enableBindGroupCache,
            resolveTextureView: (res, viewDesc) => this._resolveTextureViewCached(res, viewDesc),
            getPipelineBindGroupLayout: (pipeline, groupIndex) =>
              this._getPipelineBindGroupLayout(pipeline, groupIndex),
            onTextureDestroyed: (tex) => {
              if (this._textureViewCache.has(tex)) {
                this._textureViewCache.delete(tex);
                this._stats.textureViewCacheEvictions += 1;
              }
            },
            onWarning: (msg, meta) => this._warn(msg, meta),
          });
          this._ownsBindGroupCache = true;
        } else {
          this._bindGroupCache = null;
          this._ownsBindGroupCache = false;
        }
      }

      // Preallocated zero-allocation scratch entry lists for fallback profile bind-group lookups.
      this._scratchFallbackCbvRes = { buffer: null, offset: 0, size: FRAME1_CBV_MIN_BYTES };
      this._scratchFallbackCbvEntries = [{ binding: 0, resource: this._scratchFallbackCbvRes }];
      this._scratchFallbackTexEntries = [
        { binding: 0, resource: null },
        { binding: 1, resource: null },
      ];
      this._scratchFallbackSplashCbvRes = { buffer: null, offset: 0, size: FRAME1_CBV_MIN_BYTES };
      this._scratchFallbackSplashEntries = [
        { binding: 0, resource: this._scratchFallbackSplashCbvRes },
        { binding: 1, resource: null },
        { binding: 2, resource: null },
      ];
      this._scratchExtraTracked1 = [null];

      this._wgslHashCache = new Map();
      this._resourceIds = new WeakMap();
      this._nextResourceId = 0;
      this._textureViewCache = new WeakMap();
      this._bindGroupLayoutCache = new WeakMap();
      this._pipelineMetaCache = new WeakMap();

      this._fallbackCbvBuffer = null;
      this._fallbackTexture = null;
      this._fallbackTextureView = null;
      this._dummyViewCache = null;
      this._viewDimGuardTracker = {
        viewDimDummySubstitutions: 0,
        viewDimCoercions: 0,
        sampleTypeDummySubstitutions: 0,
        viewDimUnfixableKinds: new Map(),
        maxKinds: 64,
      };
      this._scratchTexCompat = {
        fit: 'same',
        compatible: true,
        useDummy: false,
        coercedDimension: null,
        coercedBaseArrayLayer: null,
        coercedArrayLayerCount: null,
        sourceViewDim: '2d',
        targetViewDim: '2d',
        mismatchKind: null,
        sampleTypeCompatible: true,
        actualSampleType: null,
        expectedSampleType: null,
        sampleTypeMismatchKind: null,
      };
      this._scratchCoercedViewDesc = {
        dimension: '2d',
        baseArrayLayer: 0,
        arrayLayerCount: 1,
      };
      this._scratchCoercedFullViewDesc = {
        format: undefined,
        dimension: '2d',
        aspect: undefined,
        baseMipLevel: undefined,
        mipLevelCount: undefined,
        baseArrayLayer: 0,
        arrayLayerCount: undefined,
        usage: undefined,
      };
      this._scratchViewDimCheckInput = {
        textureDimension: '2d',
        depthOrArrayLayers: 1,
        width: null,
        height: null,
        viewDimension: '2d',
        baseArrayLayer: 0,
        arrayLayerCount: 0,
        entryViewDimension: '2d',
        isStorageTexture: false,
        multisampled: false,
      };
      this._lastResolvedTextureSubstituted = false;
      this._lastResolvedTextureSource = null;
      this._fallbackSampler = null;
      this._fallbackVertexBuffer24B = null;
      this._fallbackSplashVertexBuffer24B = null;

      this._destroyed = false;
      this._frameHasNonClearDraw = false;
      this._frameRealPackDraws = 0;
      this._frameFallbackDraws = 0;
      this._frameDraws = 0;
      this._totalStateCalls = 0;
      this._stats = createZeroedStats();
    }

    _computeMaxComputeWorkgroups() {
      if (this._maxComputeWorkgroupsOverride !== null) {
        return this._maxComputeWorkgroupsOverride;
      }
      const limits = this._device && this._device.limits;
      if (limits) {
        const lim = limits.maxComputeWorkgroupsPerDimension;
        if (typeof lim === 'number' && lim >= 1) {
          return Math.floor(lim);
        }
      }
      return DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
    }

    _warn(message, meta) {
      if (this._onWarning) {
        try {
          this._onWarning(message, meta);
        } catch (_err) {
          // Never allow diagnostic callbacks to break draw execution.
        }
      }
    }

    _getResourceId(resource) {
      if (!resource || (typeof resource !== 'object' && typeof resource !== 'function')) {
        return 0;
      }
      let id = this._resourceIds.get(resource);
      if (id === undefined) {
        this._nextResourceId += 1;
        id = this._nextResourceId;
        this._resourceIds.set(resource, id);
      }
      return id;
    }

    _hashWgsl(wgsl) {
      const str = typeof wgsl === 'string' ? wgsl : String(wgsl || '');
      const cached = this._wgslHashCache.get(str);
      if (cached !== undefined) {
        return cached;
      }
      const hash = fnv1a64Hex(str);
      if (this._wgslHashCache.size >= DEFAULT_MAX_WGSL_HASH_CACHE_ENTRIES) {
        const oldestKey = this._wgslHashCache.keys().next().value;
        this._wgslHashCache.delete(oldestKey);
      }
      this._wgslHashCache.set(str, hash);
      return hash;
    }

    /**
     * Look up or create a cached `GPUTextureView` for `(texture, viewDescriptor)` backed
     * by a `WeakMap<GPUTexture, { defaultView, byKey }>` so destroyed or replaced
     * textures are GC'd automatically with zero memory leaks.
     *
     * W347/W354: Respects promoted 1D->2D LUT view coercion (`dimension: '1d'` on a `'2d'` /
     * `promoted1DTo2D` texture -> `'2d'` with single layer/mip bounds) and the reverse 1D guard,
     * with zero descriptor object allocation on cache hits.
     *
     * @param {object} texture GPUTexture (or existing GPUTextureView)
     * @param {object | null | undefined} [viewDescriptor] GPUTextureViewDescriptor
     * @returns {object | null}
     */
    getOrCreateTextureView(texture, viewDescriptor) {
      if (!texture || typeof texture !== 'object') {
        return null;
      }
      if (texture.destroyed === true) {
        if (this._textureViewCache.has(texture)) {
          this._textureViewCache.delete(texture);
          this._stats.textureViewCacheEvictions += 1;
        }
        return null;
      }
      if (typeof texture.createView !== 'function') {
        if (texture.texture && texture.texture.destroyed === true) {
          return null;
        }
        return texture;
      }

      // Fast path: omitted/null default view descriptor skips all property extraction & coercion checks.
      if (viewDescriptor === undefined || viewDescriptor === null || typeof viewDescriptor !== 'object') {
        return this._getOrCreateDefaultTextureView(texture);
      }

      const hasDesc = true;
      let effFormat =
        viewDescriptor.format !== undefined && viewDescriptor.format !== null
          ? viewDescriptor.format
          : '';
      let effDim =
        viewDescriptor.dimension !== undefined && viewDescriptor.dimension !== null
          ? viewDescriptor.dimension
          : '';
      const rawAspect =
        viewDescriptor.aspect !== undefined && viewDescriptor.aspect !== null
          ? viewDescriptor.aspect
          : '';
      let effBaseMip =
        viewDescriptor.baseMipLevel !== undefined && viewDescriptor.baseMipLevel !== null
          ? viewDescriptor.baseMipLevel
          : '';
      let effMipCount =
        viewDescriptor.mipLevelCount !== undefined &&
        viewDescriptor.mipLevelCount !== null
          ? viewDescriptor.mipLevelCount
          : '';
      let effBaseLayer =
        viewDescriptor.baseArrayLayer !== undefined &&
        viewDescriptor.baseArrayLayer !== null
          ? viewDescriptor.baseArrayLayer
          : '';
      let effLayerCount =
        viewDescriptor.arrayLayerCount !== undefined &&
        viewDescriptor.arrayLayerCount !== null
          ? viewDescriptor.arrayLayerCount
          : '';
      const rawUsage =
        viewDescriptor.usage !== undefined && viewDescriptor.usage !== null
          ? viewDescriptor.usage
          : '';

      let coerced = false;
      let formatCoerced = false;
      if (hasDesc && typeof effFormat === 'string' && effFormat.endsWith('-srgb')) {
        const texDesc = texture.desc && typeof texture.desc === 'object' ? texture.desc : null;
        const hasStorageBinding =
          (typeof texture.usage === 'number' && (texture.usage & 0x0008) !== 0) ||
          (texDesc !== null && typeof texDesc.usage === 'number' && (texDesc.usage & 0x0008) !== 0);
        let missingSrgbViewFormat = false;
        if (!hasStorageBinding) {
          const baseTexFmt =
            (typeof texture.format === 'string' && texture.format) ||
            (texDesc && typeof texDesc.format === 'string' && texDesc.format) ||
            null;
          if (baseTexFmt && !baseTexFmt.endsWith('-srgb')) {
            if (Array.isArray(texture.viewFormats)) {
              missingSrgbViewFormat = !texture.viewFormats.includes(effFormat);
            } else if (texDesc && Array.isArray(texDesc.viewFormats)) {
              missingSrgbViewFormat = !texDesc.viewFormats.includes(effFormat);
            } else if (texDesc && typeof texDesc.format === 'string' && !Array.isArray(texDesc.viewFormats)) {
              missingSrgbViewFormat = true;
            }
          }
        }
        if (hasStorageBinding || missingSrgbViewFormat) {
          effFormat = effFormat.slice(0, -5);
          formatCoerced = true;
          coerced = true;
        }
      }
      if (hasDesc && typeof effDim === 'string' && effDim.length > 0 && effDim !== 'undefined') {
        const actualTexDim =
          typeof texture.dimension === 'string'
            ? texture.dimension
            : texture.desc && typeof texture.desc.dimension === 'string'
              ? texture.desc.dimension
              : null;
        const isPromoted1DTo2D = Boolean(
          texture.promoted1DTo2D === true ||
            (texture.desc && texture.desc.promoted1DTo2D === true)
        );
        if (effDim === '1d' && (actualTexDim === '2d' || isPromoted1DTo2D)) {
          const texMipCount =
            typeof texture.mipLevelCount === 'number' && texture.mipLevelCount >= 1
              ? texture.mipLevelCount
              : texture.desc &&
                  typeof texture.desc.mipLevelCount === 'number' &&
                  texture.desc.mipLevelCount >= 1
                ? texture.desc.mipLevelCount
                : isPromoted1DTo2D
                  ? 1
                  : null;
          effDim = '2d';
          effBaseLayer = 0;
          effLayerCount = 1;
          if (isPromoted1DTo2D || texMipCount === 1) {
            effBaseMip = 0;
            effMipCount = 1;
          }
          coerced = true;
        } else if (actualTexDim === '1d' && effDim !== '1d') {
          effDim = '1d';
          if (effBaseLayer !== '' && effBaseLayer !== 0) effBaseLayer = 0;
          if (effLayerCount !== '' && effLayerCount !== 1) effLayerCount = 1;
          if (effBaseMip !== '' && effBaseMip !== 0) effBaseMip = 0;
          if (effMipCount !== '' && effMipCount !== 1) effMipCount = 1;
          coerced = true;
        } else if (actualTexDim !== null) {
          // Guard unfixable cross-dimension or invalid cube view descriptors before createView()
          // so mismatched views fall back cleanly instead of triggering WebGPU validation errors (#2401).
          const guards = resolveLayoutGuards();
          if (guards && typeof guards.evaluateViewDimensionCompatibility === 'function') {
            const texLayers =
              (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
                ? texture.depthOrArrayLayers
                : texture.desc &&
                    texture.desc.size &&
                    typeof texture.desc.size.depthOrArrayLayers === 'number'
                  ? texture.desc.size.depthOrArrayLayers
                  : 1);
            const texW =
              typeof texture.width === 'number'
                ? texture.width
                : texture.desc && texture.desc.size && typeof texture.desc.size.width === 'number'
                  ? texture.desc.size.width
                  : null;
            const texH =
              typeof texture.height === 'number'
                ? texture.height
                : texture.desc && texture.desc.size && typeof texture.desc.size.height === 'number'
                  ? texture.desc.size.height
                  : null;
            const checkInput = this._scratchViewDimCheckInput;
            checkInput.textureDimension = actualTexDim;
            checkInput.depthOrArrayLayers = texLayers;
            checkInput.width = texW;
            checkInput.height = texH;
            checkInput.viewDimension = effDim;
            checkInput.baseArrayLayer = typeof effBaseLayer === 'number' ? effBaseLayer : 0;
            checkInput.arrayLayerCount = typeof effLayerCount === 'number' ? effLayerCount : 0;
            checkInput.entryViewDimension = effDim;
            checkInput.isStorageTexture = false;
            checkInput.multisampled =
              typeof texture.sampleCount === 'number' && texture.sampleCount > 1;
            const check = guards.evaluateViewDimensionCompatibility(
              checkInput,
              this._scratchTexCompat
            );
            if (check.useDummy) {
              if (typeof guards.recordViewDimUnfixable === 'function') {
                guards.recordViewDimUnfixable(this._viewDimGuardTracker, check.mismatchKind);
              }
              return null;
            }
          }
        }
      }

      const isDefaultKey =
        effFormat === '' &&
        effDim === '' &&
        rawAspect === '' &&
        effBaseMip === '' &&
        effMipCount === '' &&
        effBaseLayer === '' &&
        effLayerCount === '' &&
        rawUsage === '';

      if (isDefaultKey) {
        return this._getOrCreateDefaultTextureView(texture);
      }

      let record = this._textureViewCache.get(texture);

      if (
        record &&
        record.lastView !== null &&
        record.lastFormat === effFormat &&
        record.lastDim === effDim &&
        record.lastAspect === rawAspect &&
        record.lastBaseMip === effBaseMip &&
        record.lastMipCount === effMipCount &&
        record.lastBaseLayer === effBaseLayer &&
        record.lastLayerCount === effLayerCount &&
        record.lastUsage === rawUsage
      ) {
        if (record.lastView.destroyed !== true) {
          this._stats.textureViewCacheHits += 1;
          return record.lastView;
        }
        record.lastView = null;
      }

      const key = `${effFormat}|${effDim}|${rawAspect}|${effBaseMip}|${effMipCount}|${effBaseLayer}|${effLayerCount}|${rawUsage}`;
      if (record && record.byKey !== null) {
        const cached = record.byKey.get(key);
        if (cached) {
          if (cached.destroyed !== true) {
            record.lastView = cached;
            record.lastFormat = effFormat;
            record.lastDim = effDim;
            record.lastAspect = rawAspect;
            record.lastBaseMip = effBaseMip;
            record.lastMipCount = effMipCount;
            record.lastBaseLayer = effBaseLayer;
            record.lastLayerCount = effLayerCount;
            record.lastUsage = rawUsage;
            this._stats.textureViewCacheHits += 1;
            return cached;
          }
          record.byKey.delete(key);
          this._stats.textureViewCacheEvictions += 1;
        }
      }

      this._stats.textureViewCacheMisses += 1;
      const isScratchDesc =
        viewDescriptor === this._scratchCoercedViewDesc ||
        viewDescriptor === this._scratchCoercedFullViewDesc;
      const createDesc =
        coerced || isScratchDesc
          ? buildCoercedViewDescriptor(
              isScratchDesc ? null : viewDescriptor,
              formatCoerced || (isScratchDesc && effFormat !== ''),
              effFormat,
              effDim,
              effBaseLayer,
              effLayerCount,
              effBaseMip,
              effMipCount
            )
          : viewDescriptor;
      if (isScratchDesc && createDesc && typeof createDesc === 'object') {
        if (rawAspect !== '') createDesc.aspect = rawAspect;
        if (rawUsage !== '') createDesc.usage = rawUsage;
      }

      try {
        const view = texture.createView(createDesc);
        if (view && typeof view === 'object') {
          if (!record) {
            const byKey = new Map();
            byKey.set(key, view);
            this._textureViewCache.set(texture, {
              defaultView: null,
              byKey,
              lastView: view,
              lastFormat: effFormat,
              lastDim: effDim,
              lastAspect: rawAspect,
              lastBaseMip: effBaseMip,
              lastMipCount: effMipCount,
              lastBaseLayer: effBaseLayer,
              lastLayerCount: effLayerCount,
              lastUsage: rawUsage,
            });
          } else {
            if (record.byKey === null) {
              record.byKey = new Map();
            } else if (record.byKey.size >= MAX_VIEWS_PER_TEXTURE) {
              const oldestKey = record.byKey.keys().next().value;
              const evictedView = record.byKey.get(oldestKey);
              record.byKey.delete(oldestKey);
              if (record.lastView === evictedView) {
                record.lastView = null;
              }
              this._stats.textureViewCacheEvictions += 1;
            }
            record.byKey.set(key, view);
            record.lastView = view;
            record.lastFormat = effFormat;
            record.lastDim = effDim;
            record.lastAspect = rawAspect;
            record.lastBaseMip = effBaseMip;
            record.lastMipCount = effMipCount;
            record.lastBaseLayer = effBaseLayer;
            record.lastLayerCount = effLayerCount;
            record.lastUsage = rawUsage;
          }
        }
        return view;
      } catch (_err) {
        return null;
      }
    }

    _getOrCreateDefaultTextureView(texture) {
      let record = this._textureViewCache.get(texture);
      if (record && record.defaultView) {
        if (record.defaultView.destroyed !== true) {
          this._stats.textureViewCacheHits += 1;
          return record.defaultView;
        }
        record.defaultView = null;
        this._stats.textureViewCacheEvictions += 1;
      }
      this._stats.textureViewCacheMisses += 1;
      try {
        const view = texture.createView();
        if (view && typeof view === 'object') {
          if (!record) {
            record = {
              defaultView: view,
              byKey: null,
              lastView: null,
              lastFormat: '',
              lastDim: '',
              lastAspect: '',
              lastBaseMip: '',
              lastMipCount: '',
              lastBaseLayer: '',
              lastLayerCount: '',
              lastUsage: '',
            };
            this._textureViewCache.set(texture, record);
          } else {
            record.defaultView = view;
          }
        }
        return view;
      } catch (_err) {
        return null;
      }
    }

    _getDummyViewCache() {
      if (this._dummyViewCache !== null) {
        return this._dummyViewCache;
      }
      const guards = resolveLayoutGuards();
      if (guards && typeof guards.createDummyTextureViewCache === 'function') {
        this._dummyViewCache = guards.createDummyTextureViewCache({
          device: this._device,
          maxEntries: 64,
        });
      }
      return this._dummyViewCache;
    }

    _ensureCompatibleDummyTextureView(layoutEntry) {
      const cache = this._getDummyViewCache();
      if (cache !== null) {
        const view = cache.getOrCreateViewForEntry(layoutEntry);
        if (view) {
          this._lastResolvedTextureSource = cache.getTextureForView(view);
          return view;
        }
      }
      const fallbackView = this._ensureFallbackTextureView();
      this._lastResolvedTextureSource = this._fallbackTexture;
      return fallbackView;
    }

    /**
     * Resolve a texture/view candidate against `layoutEntry` checking BOTH viewDimension
     * (`1d`/`2d`/`2d-array`/`3d`/`cube`/`cube-array`) and sampleType (`float`/`unfilterable-float`/
     * `uint`/`sint`/`depth`). Coerces compatible 2D-family slices when valid, or substitutes a
     * cached dimension- and sampleType-matched dummy view on unfixable mismatch (#2401 parity).
     */
    resolveCompatibleTextureView(rawTexture, layoutEntry, viewDescriptor) {
      this._lastResolvedTextureSubstituted = false;
      this._lastResolvedTextureSource = null;

      if (!rawTexture || typeof rawTexture !== 'object') {
        return null;
      }

      const guards = resolveLayoutGuards();
      if (!layoutEntry || !guards || typeof guards.evaluateTextureBindingCompatibility !== 'function') {
        const v = this._resolveTextureViewCached(rawTexture, viewDescriptor);
        this._lastResolvedTextureSource = rawTexture.texture ? rawTexture.texture : rawTexture;
        return v;
      }

      const effDesc =
        viewDescriptor !== undefined
          ? viewDescriptor
          : rawTexture.viewDescriptor !== undefined
            ? rawTexture.viewDescriptor
            : rawTexture.viewDesc;
      const texObj = rawTexture.texture ? rawTexture.texture : rawTexture;
      const compat = guards.evaluateTextureBindingCompatibility(
        texObj,
        effDesc,
        layoutEntry,
        this._device,
        this._scratchTexCompat
      );

      if (compat.useDummy) {
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(this._viewDimGuardTracker, compat.mismatchKind);
        } else {
          this._viewDimGuardTracker.viewDimDummySubstitutions += 1;
        }
        if (compat.sampleTypeCompatible === false) {
          this._viewDimGuardTracker.sampleTypeDummySubstitutions += 1;
        }
        this._lastResolvedTextureSubstituted = true;
        return this._ensureCompatibleDummyTextureView(layoutEntry);
      }

      if (compat.fit === guards.VIEW_FIT.COERCED && typeof texObj.createView === 'function') {
        let coercedDesc;
        if (
          effDesc &&
          typeof effDesc === 'object' &&
          (effDesc.format !== undefined ||
            effDesc.aspect !== undefined ||
            effDesc.baseMipLevel !== undefined ||
            effDesc.mipLevelCount !== undefined ||
            effDesc.usage !== undefined)
        ) {
          coercedDesc = this._scratchCoercedFullViewDesc;
          coercedDesc.format = effDesc.format;
          coercedDesc.dimension = compat.coercedDimension || effDesc.dimension;
          coercedDesc.aspect = effDesc.aspect;
          coercedDesc.baseMipLevel = effDesc.baseMipLevel;
          coercedDesc.mipLevelCount = effDesc.mipLevelCount;
          coercedDesc.baseArrayLayer =
            compat.coercedBaseArrayLayer !== null
              ? compat.coercedBaseArrayLayer
              : effDesc.baseArrayLayer;
          coercedDesc.arrayLayerCount =
            compat.coercedArrayLayerCount !== null
              ? compat.coercedArrayLayerCount
              : effDesc.arrayLayerCount;
          coercedDesc.usage = effDesc.usage;
        } else {
          coercedDesc = this._scratchCoercedViewDesc;
          coercedDesc.dimension = compat.coercedDimension || '2d';
          coercedDesc.baseArrayLayer =
            compat.coercedBaseArrayLayer !== null ? compat.coercedBaseArrayLayer : 0;
          coercedDesc.arrayLayerCount =
            compat.coercedArrayLayerCount !== null ? compat.coercedArrayLayerCount : undefined;
        }
        const coercedView = this.getOrCreateTextureView(texObj, coercedDesc);
        if (coercedView) {
          this._viewDimGuardTracker.viewDimCoercions += 1;
          this._lastResolvedTextureSource = texObj;
          return coercedView;
        }
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(
            this._viewDimGuardTracker,
            `${compat.sourceViewDim}->${compat.targetViewDim}`
          );
        }
        this._lastResolvedTextureSubstituted = true;
        return this._ensureCompatibleDummyTextureView(layoutEntry);
      }

      const resolved = this._resolveTextureViewCached(rawTexture, effDesc);
      if (resolved) {
        this._lastResolvedTextureSource = texObj;
        return resolved;
      }
      return null;
    }

    _resolveTextureViewCached(resource, viewDescriptor) {
      if (!isValidTextureOrView(resource)) {
        return null;
      }
      if (resource.textureView && isValidTextureOrView(resource.textureView)) {
        if (resource.texture && resource.texture.destroyed === true) {
          return null;
        }
        return resource.textureView;
      }
      if (resource.texture) {
        const tex = resource.texture;
        if (!isValidTextureOrView(tex)) {
          if (this._textureViewCache.has(tex)) {
            this._textureViewCache.delete(tex);
            this._stats.textureViewCacheEvictions += 1;
          }
          return null;
        }
        const desc =
          viewDescriptor !== undefined
            ? viewDescriptor
            : resource.viewDescriptor !== undefined
              ? resource.viewDescriptor
              : resource.viewDesc;
        return this.getOrCreateTextureView(tex, desc);
      }
      if (typeof resource.createView === 'function') {
        return this.getOrCreateTextureView(resource, viewDescriptor);
      }
      return resource;
    }

    _getPipelineBindGroupLayout(pipeline, groupIndex) {
      let slots = this._bindGroupLayoutCache.get(pipeline);
      if (slots !== undefined) {
        if (groupIndex >= 0 && groupIndex < 4) {
          const cached = slots[groupIndex];
          if (cached !== null) {
            return cached;
          }
        } else if (slots.length > 4 && slots[4] !== null && slots[4].has(groupIndex)) {
          return slots[4].get(groupIndex);
        }
      }
      const layout = pipeline.getBindGroupLayout(groupIndex);
      if (layout) {
        if (slots === undefined) {
          slots = [null, null, null, null, null];
          this._bindGroupLayoutCache.set(pipeline, slots);
        }
        if (groupIndex >= 0 && groupIndex < 4) {
          slots[groupIndex] = layout;
        } else {
          if (slots[4] === null) {
            slots[4] = new Map();
          } else if (slots[4].size >= MAX_OVERFLOW_BIND_GROUP_LAYOUTS) {
            const oldestKey = slots[4].keys().next().value;
            slots[4].delete(oldestKey);
          }
          slots[4].set(groupIndex, layout);
        }
      }
      return layout;
    }

    _getPipelineMetaFlags(pipe) {
      if (!pipe || typeof pipe !== 'object') {
        return 0;
      }
      if (pipe === this._lastMetaPipe) {
        return this._lastMetaFlags;
      }
      const cached = this._pipelineMetaCache.get(pipe);
      if (cached !== undefined) {
        this._lastMetaPipe = pipe;
        this._lastMetaFlags = cached;
        return cached;
      }
      let flags = 0;
      if (hasAlphaBlendDescriptor(pipe)) {
        flags |= PIPE_FLAG_ALPHA_BLEND;
      }
      const label =
        typeof pipe.label === 'string' && pipe.label.length > 0 ? pipe.label.toLowerCase() : '';
      const cat =
        typeof pipe.drawCategory === 'string'
          ? pipe.drawCategory
          : typeof pipe.category === 'string'
            ? pipe.category
            : '';
      if (
        pipe.isFontGlyph === true ||
        pipe.isGlyph === true ||
        cat === 'font-glyph' ||
        (label.length > 0 && (label.includes('glyph') || label.includes('font')))
      ) {
        flags |= PIPE_FLAG_FONT_GLYPH;
      }
      if (
        pipe.isVideo === true ||
        pipe.isIntroVideo === true ||
        cat === 'video' ||
        (label.length > 0 &&
          (label.includes('video') || label.includes('bink') || label.includes('nv12')))
      ) {
        flags |= PIPE_FLAG_VIDEO;
      }
      if (
        pipe.isUiQuad === true ||
        pipe.isUi === true ||
        cat === 'ui-quad' ||
        (label.length > 0 &&
          (label.includes('ui_quad') ||
            label.includes('ui-quad') ||
            label.includes('menu') ||
            label.includes('hud')))
      ) {
        flags |= PIPE_FLAG_UI_QUAD;
      }
      if (pipe.isRectList === true || isRectListTopology(pipe.topology)) {
        flags |= PIPE_FLAG_RECTLIST;
      }
      if (pipe.vertexStride === TEXTURED_QUAD_VERTEX_STRIDE) {
        flags |= PIPE_FLAG_STRIDE_24;
      }
      if (pipe.isClear === true || pipe.isClearDraw === true || cat === 'clear') {
        flags |= PIPE_FLAG_CLEAR;
      }
      this._pipelineMetaCache.set(pipe, flags);
      this._lastMetaPipe = pipe;
      this._lastMetaFlags = flags;
      return flags;
    }

    _recordExecutedDrawCategory(args, pipe, count, effectiveProfile, precomputedFlags) {
      const pipeFlags =
        precomputedFlags !== undefined
          ? precomputedFlags
          : pipe && typeof pipe === 'object'
            ? this._getPipelineMetaFlags(pipe)
            : 0;
      const cat =
        args && typeof args.drawCategory === 'string'
          ? args.drawCategory
          : args && typeof args.category === 'string'
            ? args.category
            : null;
      const isAlphaBlended =
        (args && (args.alphaBlended === true || args.blendEnabled === true)) ||
        (pipeFlags & PIPE_FLAG_ALPHA_BLEND) !== 0;
      const isFontGlyph =
        (args && (args.isFontGlyph === true || args.isGlyph === true)) ||
        cat === 'font-glyph' ||
        (pipeFlags & PIPE_FLAG_FONT_GLYPH) !== 0;
      const isVideo =
        (args && (args.isVideo === true || args.isIntroVideo === true)) ||
        cat === 'video' ||
        (pipeFlags & PIPE_FLAG_VIDEO) !== 0;
      const isQuadCount =
        count === 4 ||
        count === 6 ||
        (count === 3 &&
          ((pipeFlags & PIPE_FLAG_RECTLIST) !== 0 ||
            (args && (args.isRectList === true || isRectListTopology(args.topology)))));
      const isUiQuad =
        (args && (args.isUiQuad === true || args.isUi === true)) ||
        cat === 'ui-quad' ||
        (pipeFlags & PIPE_FLAG_UI_QUAD) !== 0 ||
        effectiveProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B ||
        effectiveProfile === FALLBACK_PROFILE.SPLASH_RECT_24B ||
        (isAlphaBlended && !isFontGlyph && !isVideo && isQuadCount);

      if (isAlphaBlended) {
        this._stats.alphaBlendedDraws += 1;
      }
      if (isFontGlyph) {
        this._stats.fontGlyphDraws += 1;
      }
      if (isUiQuad) {
        this._stats.uiQuadDraws += 1;
      }
      if (isVideo) {
        this._stats.videoDraws += 1;
      }
    }

    _recordExecutedDrawVisibility(args, pipe, isFallback, precomputedFlags) {
      this._stats.totalDrawsExecuted += 1;
      this._frameDraws += 1;
      if (isFallback) {
        this._frameFallbackDraws += 1;
      } else {
        this._frameRealPackDraws += 1;
      }
      const pipeFlags =
        precomputedFlags !== undefined
          ? precomputedFlags
          : pipe && typeof pipe === 'object'
            ? this._getPipelineMetaFlags(pipe)
            : 0;
      const isClearDraw =
        (pipeFlags & PIPE_FLAG_CLEAR) !== 0 ||
        (args !== null &&
          args !== undefined &&
          (args.isClear === true ||
            args.isClearDraw === true ||
            args.drawCategory === 'clear' ||
            args.category === 'clear'));
      if (!isClearDraw) {
        this._frameHasNonClearDraw = true;
      }
    }

    _computeStateElisionHitRate() {
      return computeStateElisionHitRate(this._stats.totalElidedStateCalls, this._totalStateCalls);
    }

    _recordSkip(reason, invalidRange) {
      this._stats.skippedDraws += 1;
      const key = typeof reason === 'string' && reason.length > 0 ? reason : 'unknown';
      this._stats.skippedByReason[key] = (this._stats.skippedByReason[key] || 0) + 1;
      const isInvalidRange =
        invalidRange === true || (invalidRange && invalidRange.invalidRange === true);

      if (key === 'executor-destroyed') {
        this._stats.skippedDestroyed += 1;
      } else if (key === 'invalid-render-pass') {
        this._stats.skippedNoPass += 1;
      } else if (key === 'zero-draw-count') {
        this._stats.zeroCountDrawsSkipped += 1;
        this._stats.skippedInvalidRange += 1;
      } else if (key === 'invalid-draw-range') {
        this._stats.skippedInvalidRange += 1;
      } else if (
        key === 'no-pipeline' ||
        key === 'shader-resolve-failed' ||
        key === 'pipeline-creation-failed'
      ) {
        this._stats.skippedNoPipeline += 1;
      } else if (key === 'invalid-index-buffer') {
        this._stats.skippedInvalidIndexBuffer += 1;
        if (isInvalidRange) {
          this._stats.skippedInvalidRange += 1;
        }
      } else if (key === 'invalid-indirect-buffer') {
        this._stats.skippedInvalidIndirectBuffer += 1;
        if (isInvalidRange) {
          this._stats.skippedInvalidRange += 1;
        }
      } else if (
        key === 'fallback-cbv-bind-failed' ||
        key === 'fallback-texture-bind-failed' ||
        key === 'fallback-splash-bind-failed' ||
        key === 'fallback-vb-bind-failed'
      ) {
        this._stats.skippedBindFailed += 1;
      } else if (key === 'pass-error') {
        this._stats.skippedPassError += 1;
      }
    }

    // Per-pass state-diff delegation (web/workers/draw_pass_state.js)
    _clearBoundBindGroups() {
      clearBoundBindGroupsFn(this);
    }

    _clearBoundVertexBuffers() {
      clearBoundVertexBuffersFn(this);
    }

    _clearBoundPassState() {
      clearBoundPassStateFn(this);
    }

    _syncPassTracking(pass) {
      syncPassTrackingFn(this, pass);
    }

    _clearBgCacheInternal() {
      if (this._bindGroupCache !== null && typeof this._bindGroupCache.clear === 'function') {
        this._bindGroupCache.clear();
      }
    }

    /**
     * Return the active `BindGroupCache` instance backing this executor (if available).
     */
    getBindGroupCache() {
      return this._bindGroupCache;
    }

    _clearFallbackPipelineFastCache() {
      this._lastFbPipe = null;
      this._lastFbProfile = null;
      this._lastFbVsWgsl = null;
      this._lastFbFsWgsl = null;
      this._lastFbFormat = null;
      this._lastFbTopology = null;
      this._lastFbSampleCount = 0;
      this._lastFbDepthFormat = null;
    }

    _clearScratchRefs() {
      this._lastMetaPipe = null;
      this._lastMetaFlags = 0;
      this._scratchCbvCandidate.buffer = null;
      this._scratchCbvCandidate.offset = 0;
      this._scratchCbvCandidate.size = null;
      this._scratchResolvedFallback.selectedProfile = null;
      this._scratchResolvedFallback.effectiveProfile = null;
      this._scratchResolvedFallback.vertex = null;
      this._scratchResolvedFallback.fragment = null;
      this._scratchRouterVs.wgsl = null;
      this._scratchRouterVs.source = null;
      this._scratchRouterVs.entryPoint = null;
      this._scratchRouterVs.resolvedHash = null;
      this._scratchRouterVs.profile = null;
      this._scratchRouterFs.wgsl = null;
      this._scratchRouterFs.source = null;
      this._scratchRouterFs.entryPoint = null;
      this._scratchRouterFs.resolvedHash = null;
      this._scratchRouterFs.profile = null;
      this._lastResolvedTextureSubstituted = false;
      this._lastResolvedTextureSource = null;
      this._scratchFallbackCbvRes.buffer = null;
      this._scratchFallbackTexEntries[0].resource = null;
      this._scratchFallbackTexEntries[1].resource = null;
      this._scratchFallbackSplashCbvRes.buffer = null;
      this._scratchFallbackSplashEntries[1].resource = null;
      this._scratchFallbackSplashEntries[2].resource = null;
      this._scratchExtraTracked1[0] = null;
      this._scratchComputeIndirectArgs.indirectBuffer = null;
      resetMeshIndirectScratchFn(this);
    }

    /**
     * Clear the device-scoped bind-group reuse cache and derived view/layout caches.
     */
    clearCache() {
      this._clearBgCacheInternal();
      this._textureViewCache = new WeakMap();
      this._bindGroupLayoutCache = new WeakMap();
      this._lastMetaPipe = null;
      this._lastMetaFlags = 0;
      clearBoundBindGroupsFn(this);
    }

    /**
     * Alias for `clearCache()` preserved for backwards compatibility.
     */
    clearBindGroupCache() {
      this.clearCache();
    }

    _isBindGroupLive(bindGroup) {
      if (!bindGroup || typeof bindGroup !== 'object' || bindGroup.destroyed === true) {
        return false;
      }
      if (
        this._bindGroupCache !== null &&
        typeof this._bindGroupCache.isBindGroupValid === 'function'
      ) {
        return this._bindGroupCache.isBindGroupValid(bindGroup);
      }
      return true;
    }

    _invalidateBoundBufferSlot(buffer) {
      invalidateBoundBufferSlotFn(this, buffer);
    }

    /**
     * Invalidate a destroyed or reallocated resource in the generation-stamped
     * `BindGroupCache` and clear tracked bound bind-group slots so stale bindings can
     * never be reused or elided.
     *
     * @param {object | null | undefined} resource
     * @param {{ eager?: boolean }} [options]
     * @returns {number} Number of evicted cache entries
     */
    invalidateBindGroupResource(resource, options) {
      if (!resource || (typeof resource !== 'object' && typeof resource !== 'function')) {
        return 0;
      }
      let evicted = 0;
      if (this._textureViewCache.has(resource)) {
        this._textureViewCache.delete(resource);
        this._stats.textureViewCacheEvictions += 1;
        evicted += 1;
      }
      if (
        this._bindGroupCache !== null &&
        typeof this._bindGroupCache.invalidateResource === 'function'
      ) {
        const cs = this._bindGroupCache._stats;
        const prevEv = cs ? cs.evictions : 0;
        const prevInv = cs ? cs.invalidations : 0;
        const bgEvicted = this._bindGroupCache.invalidateResource(resource, options);
        if (cs) {
          this._stats.bindGroupCacheEvictions += cs.evictions - prevEv;
          this._stats.bindGroupCacheInvalidations += cs.invalidations - prevInv;
        } else {
          this._stats.bindGroupCacheEvictions += bgEvicted;
          this._stats.bindGroupCacheInvalidations += 1;
        }
        evicted += bgEvicted;
      }
      if (this._bindGroupCache !== null) {
        invalidateBoundBindGroupsByResourceFn(this, resource);
      } else {
        clearBoundBindGroupsFn(this);
      }
      return evicted;
    }

    /**
     * Invalidate all cached `GPUTextureView`, `GPUBindGroup`, and bound vertex/index buffer
     * entries referencing `resource` in O(1) via generation stamp + reverse WeakMap index.
     *
     * @param {object | null | undefined} resource
     * @param {{ eager?: boolean }} [options]
     * @returns {number} Number of evicted cache entries
     */
    invalidateResource(resource, options) {
      if (!resource || typeof resource !== 'object') {
        return 0;
      }
      let evicted = this.invalidateBindGroupResource(resource, options);
      invalidateBoundBufferSlotFn(this, resource);
      invalidateBoundPipelineFn(this, resource);
      if (
        this._indirectClampExecutor &&
        this._indirectClampExecutor.destroyed !== true &&
        typeof this._indirectClampExecutor.invalidateBuffer === 'function'
      ) {
        evicted += this._indirectClampExecutor.invalidateBuffer(resource);
      }
      return evicted;
    }

    invalidateTexture(texture, options) {
      return this.invalidateResource(texture, options);
    }

    invalidateBuffer(buffer, options) {
      return this.invalidateResource(buffer, options);
    }

    _getOrCreateBindGroupViaCache(ownerKind, owner, groupIndex, entries, label, cloneEntriesOnMiss, extraTracked) {
      if (this._bindGroupCache !== null) {
        const cache = this._bindGroupCache;
        const cs = cache._stats;
        const h0 = cs ? cs.hits : 0;
        const m0 = cs ? cs.misses : 0;
        const c0 = cs ? cs.creates : 0;
        const e0 = cs ? cs.evictions : 0;
        const sr0 = cs ? cs.staleRejects : 0;
        const er0 = cs ? cs.errors : 0;
        let bg;
        if (typeof cache._getOrCreateStructuredCore === 'function') {
          bg = cache._getOrCreateStructuredCore(
            this._device,
            ownerKind,
            owner,
            groupIndex,
            entries,
            label,
            cloneEntriesOnMiss === true,
            extraTracked || null
          );
        } else if (ownerKind === BG_OWNER_LAYOUT && typeof cache.getOrCreate === 'function') {
          bg = cache.getOrCreate(this._device, owner, entries, {
            groupIndex,
            label,
            cloneEntriesOnMiss: cloneEntriesOnMiss === true,
          });
        } else if (typeof cache.getOrCreateForPipeline === 'function') {
          bg = cache.getOrCreateForPipeline(this._device, owner, groupIndex, entries, {
            label,
            cloneEntriesOnMiss: cloneEntriesOnMiss === true,
          });
        } else {
          this._stats.bindGroupErrors += 1;
          return null;
        }
        if (cs) {
          this._stats.bindGroupCacheHits += cs.hits - h0;
          this._stats.bindGroupCacheMisses += cs.misses - m0;
          this._stats.bindGroupCacheCreates += cs.creates - c0;
          this._stats.bindGroupCacheEvictions += cs.evictions - e0;
          this._stats.bindGroupCacheStaleRejects += cs.staleRejects - sr0;
          this._stats.bindGroupErrors += cs.errors - er0;
        }
        return bg;
      }

      // Bare-VM fallback when bind_group_cache.js is absent (never caches, still validates).
      if (!this._device || typeof this._device.createBindGroup !== 'function' || !owner || !Array.isArray(entries)) {
        this._stats.bindGroupErrors += 1;
        return null;
      }
      try {
        this._stats.bindGroupCacheMisses += 1;
        const layout =
          ownerKind === BG_OWNER_LAYOUT ? owner : this._getPipelineBindGroupLayout(owner, groupIndex);
        const bg = this._device.createBindGroup({
          label: typeof label === 'string' && label.length > 0 ? label : 'draw_executor:bg',
          layout,
          entries,
        });
        this._stats.bindGroupCacheCreates += 1;
        return bg;
      } catch (err) {
        this._stats.bindGroupErrors += 1;
        this._warn('getOrCreateBindGroup failed', {
          label,
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _getOrCreateBindGroupStructured(ownerKind, owner, groupIndex, entries, label) {
      return this._getOrCreateBindGroupViaCache(
        ownerKind,
        owner,
        groupIndex,
        entries,
        label,
        false,
        null
      );
    }

    /**
     * Look up or create a cached GPUBindGroup keyed by `(layout, groupIndex?, entryResources)`.
     *
     * @param {object} layout GPUBindGroupLayout
     * @param {Array<{ binding: number, resource: object }>} entries
     * @param {{ label?: string, groupIndex?: number }} [options]
     * @returns {object | null}
     */
    getOrCreateBindGroup(layout, entries, options) {
      if (
        !this._device ||
        typeof this._device.createBindGroup !== 'function' ||
        !layout ||
        !Array.isArray(entries)
      ) {
        this._stats.bindGroupErrors += 1;
        return null;
      }

      const label = options && typeof options.label === 'string' ? options.label : null;
      const groupIndex =
        options && Number.isInteger(options.groupIndex) && options.groupIndex >= 0
          ? options.groupIndex
          : -1;
      return this._getOrCreateBindGroupViaCache(
        BG_OWNER_LAYOUT,
        layout,
        groupIndex,
        entries,
        label,
        false,
        null
      );
    }

    /**
     * Look up or create a cached GPUBindGroup keyed by `(pipeline, groupIndex, entryResources)`.
     *
     * @param {object} pipeline GPURenderPipeline or GPUComputePipeline
     * @param {number} groupIndex
     * @param {Array<{ binding: number, resource: object }>} entries
     * @param {{ label?: string }} [options]
     * @returns {object | null}
     */
    getOrCreateBindGroupForPipeline(pipeline, groupIndex, entries, options) {
      if (
        !this._device ||
        typeof this._device.createBindGroup !== 'function' ||
        !pipeline ||
        typeof pipeline.getBindGroupLayout !== 'function' ||
        !Number.isInteger(groupIndex) ||
        groupIndex < 0 ||
        !Array.isArray(entries)
      ) {
        this._stats.bindGroupErrors += 1;
        return null;
      }

      const label = options && typeof options.label === 'string' ? options.label : null;
      return this._getOrCreateBindGroupViaCache(
        BG_OWNER_PIPELINE,
        pipeline,
        groupIndex,
        entries,
        label,
        false,
        null
      );
    }

    setDevice(device) {
      const next = device !== undefined ? device : null;
      if (this._device !== next) {
        this._destroySyntheticResources();
        if (this._ownsIndirectClampExecutor && this._indirectClampExecutor) {
          try {
            this._indirectClampExecutor.destroy();
          } catch (_err) {
            // Ignore cleanup errors on previous device.
          }
          this._indirectClampExecutor = null;
          this._ownsIndirectClampExecutor = false;
        }
        this._fallbackPipelineCache.clear();
        this._clearFallbackPipelineFastCache();
        this._fallbackShaderModuleCache.clear();
        if (this._bindGroupCache !== null) {
          if (this._ownsBindGroupCache && typeof this._bindGroupCache.setDevice === 'function') {
            this._bindGroupCache.setDevice(next);
          } else if (typeof this._bindGroupCache.clear === 'function') {
            this._bindGroupCache.clear();
          }
        }
        this._wgslHashCache.clear();
        this._textureViewCache = new WeakMap();
        this._bindGroupLayoutCache = new WeakMap();
        this._clearScratchRefs();
        clearBoundPassStateFn(this);
      }
      this._device = next;
      this._cachedMaxComputeWorkgroups = this._computeMaxComputeWorkgroups();
      if (this._dummyViewCache !== null) {
        this._dummyViewCache.setDevice(next);
      }
    }

    /**
     * Handle WebGPU device loss cleanly (mid-pass or between frames): releases synthetic
     * resources, clears bind-group/pipeline/view caches, and resets all tracked pass state.
     */
    onDeviceLost() {
      this._destroySyntheticResources();
      if (this._ownsIndirectClampExecutor && this._indirectClampExecutor) {
        try {
          this._indirectClampExecutor.destroy();
        } catch (_err) {
          // Ignore cleanup errors on lost device.
        }
        this._indirectClampExecutor = null;
        this._ownsIndirectClampExecutor = false;
      }
      this._fallbackPipelineCache.clear();
      this._clearFallbackPipelineFastCache();
      this._fallbackShaderModuleCache.clear();
      this._clearBgCacheInternal();
      this._wgslHashCache.clear();
      this._textureViewCache = new WeakMap();
      this._bindGroupLayoutCache = new WeakMap();
      this._clearScratchRefs();
      clearBoundPassStateFn(this);
    }

    setShaderFallbackRouter(router) {
      this._shaderFallbackRouter = router !== undefined ? router : null;
    }

    setFormat(format) {
      if (typeof format === 'string' && format.length > 0) {
        this._format = format;
      }
    }

    /**
     * Check whether the active WebGPU device supports `indirect-first-instance`.
     */
    supportsIndirectFirstInstance() {
      return supportsIndirectFirstInstanceFn(this);
    }

    /**
     * Lazily obtain (or create) the device-scoped `GpuIndirectClampPass` executor used
     * for GPU-clamped `drawIndirect`, `drawIndexedIndirect`, and `dispatchIndirect`.
     */
    getIndirectClampExecutor() {
      return getIndirectClampExecutorFn(this);
    }

    /**
     * Reset per-frame draw-visibility counters with zero heap allocations
     * (call at the start of each frame before recording render passes).
     */
    beginFrame() {
      this._frameHasNonClearDraw = false;
      this._frameRealPackDraws = 0;
      this._frameFallbackDraws = 0;
      this._frameDraws = 0;
      if (
        this._indirectClampExecutor &&
        this._indirectClampExecutor.destroyed !== true &&
        typeof this._indirectClampExecutor.resetFrame === 'function'
      ) {
        this._indirectClampExecutor.resetFrame();
      }
    }

    /**
     * Return a JSON-serializable summary of draws executed in the current frame
     * for swapchain visible-frame readiness tracking (W251 -> W231).
     */
    getFrameDrawSummary(targetOrOptions) {
      if (targetOrOptions === true) {
        const out = this._reusableFrameSummary;
        out.hasNonClearDraw = this._frameHasNonClearDraw;
        out.realPackDrawsThisFrame = this._frameRealPackDraws;
        out.fallbackDrawsThisFrame = this._frameFallbackDraws;
        out.drawsThisFrame = this._frameDraws;
        return out;
      }
      if (targetOrOptions !== null && typeof targetOrOptions === 'object') {
        const out =
          targetOrOptions.reuse === true ? this._reusableFrameSummary : targetOrOptions;
        out.hasNonClearDraw = this._frameHasNonClearDraw;
        out.realPackDrawsThisFrame = this._frameRealPackDraws;
        out.fallbackDrawsThisFrame = this._frameFallbackDraws;
        out.drawsThisFrame = this._frameDraws;
        return out;
      }
      return {
        hasNonClearDraw: this._frameHasNonClearDraw,
        realPackDrawsThisFrame: this._frameRealPackDraws,
        fallbackDrawsThisFrame: this._frameFallbackDraws,
        drawsThisFrame: this._frameDraws,
      };
    }

    /**
     * Reset per-pass bound draw state (call at the start of a render pass).
     */
    beginPass(options) {
      this.resetState();
      if (options && typeof options === 'object') {
        if (typeof options.format === 'string' && options.format.length > 0) {
          this._format = options.format;
        }
        if (options.depthStencilFormat !== undefined) {
          this._depthStencilFormat =
            typeof options.depthStencilFormat === 'string' && options.depthStencilFormat.length > 0
              ? options.depthStencilFormat
              : null;
        }
      }
    }

    /**
     * Mark the end of the active render pass so subsequent passes re-bind state cleanly.
     */
    endPass() {
      clearBoundPassStateFn(this);
    }

    /**
     * Reset all tracked per-pass GPU bindings (call on pass split or command encoder reset)
     * while preserving staged state for the next pass.
     */
    resetPassState() {
      clearBoundPassStateFn(this);
    }

    /**
     * Clear all bound pipeline, buffer, texture, sampler, and bind-group state.
     */
    resetState() {
      resetStateFn(this);
      this._clearScratchRefs();
    }

    /**
     * Reset active per-pass state (and optionally telemetry counters `{ stats: true }`
     * and/or device-scoped caches `{ caches: true }`).
     */
    reset(options) {
      this.resetState();
      if (options && typeof options === 'object') {
        if (options.stats === true) {
          this.resetStats();
        }
        if (options.caches === true) {
          this.clearBindGroupCache();
          this._fallbackPipelineCache.clear();
          this._clearFallbackPipelineFastCache();
          this._fallbackShaderModuleCache.clear();
          this._wgslHashCache.clear();
          if (this._dummyViewCache !== null && typeof this._dummyViewCache.clear === 'function') {
            this._dummyViewCache.clear();
          }
          if (this._ownsIndirectClampExecutor && this._indirectClampExecutor) {
            try {
              if (typeof this._indirectClampExecutor.reset === 'function') {
                this._indirectClampExecutor.reset();
              } else if (typeof this._indirectClampExecutor.destroy === 'function') {
                this._indirectClampExecutor.destroy();
                this._indirectClampExecutor = null;
                this._ownsIndirectClampExecutor = false;
              }
            } catch (_err) {
              // Ignore cleanup errors on already-lost devices.
            }
          }
        }
      }
    }

    _fastDynamicOffsetsEqual(slot, hasDyn, src, start, explicitLen) {
      return fastDynamicOffsetsEqualFn(this, slot, hasDyn, src, start, explicitLen);
    }

    _copyFastDynamicOffsets(slot, hasDyn, src, start, explicitLen) {
      copyFastDynamicOffsetsFn(this, slot, hasDyn, src, start, explicitLen);
    }

    _bindPipelineOnPass(pass, gpuPipeline) {
      return bindPipelineOnPassFn(this, pass, gpuPipeline);
    }

    _bindFastBindGroupOnPassSynced(
      pass,
      slot,
      bit,
      bindGroup,
      hasDyn,
      src,
      start,
      explicitLen,
      skipLiveCheck = false
    ) {
      return bindFastBindGroupOnPassSyncedFn(
        this,
        pass,
        slot,
        bit,
        bindGroup,
        hasDyn,
        src,
        start,
        explicitLen,
        skipLiveCheck
      );
    }

    _bindBindGroupOnPass(
      pass,
      groupIndex,
      bindGroup,
      dynamicOffsets,
      dynStart = 0,
      dynLen = -1,
      skipLiveCheck = false
    ) {
      return bindBindGroupOnPassFn(
        this,
        pass,
        groupIndex,
        bindGroup,
        dynamicOffsets,
        dynStart,
        dynLen,
        skipLiveCheck
      );
    }

    _bindFastVertexBufferOnPassSynced(pass, slot, bit, buffer, offset, size) {
      return bindFastVertexBufferOnPassSyncedFn(this, pass, slot, bit, buffer, offset, size);
    }

    _bindVertexBufferOnPass(pass, slot, buffer, offset, size) {
      return bindVertexBufferOnPassFn(this, pass, slot, buffer, offset, size);
    }

    _bindIndexBufferOnPass(pass, buffer, indexFormat, offset, size) {
      return bindIndexBufferOnPassFn(this, pass, buffer, indexFormat, offset, size);
    }

    _bindViewportOnPass(pass, vp) {
      return bindViewportOnPassFn(this, pass, vp);
    }

    _bindScissorRectOnPass(pass, sc) {
      return bindScissorRectOnPassFn(this, pass, sc);
    }

    _bindBlendConstantOnPass(pass, bc) {
      return bindBlendConstantOnPassFn(this, pass, bc);
    }

    _bindStencilReferenceOnPass(pass, ref) {
      return bindStencilReferenceOnPassFn(this, pass, ref);
    }

    _bindPassDynamicState(pass, args, result) {
      bindPassDynamicStateFn(this, pass, args, result);
    }

    setPipeline(pipelineOrDesc) {
      this._activePipeline = pipelineOrDesc !== undefined ? pipelineOrDesc : null;
    }

    setComputePipeline(pipelineOrDesc) {
      this._activeComputePipeline = pipelineOrDesc !== undefined ? pipelineOrDesc : null;
    }

    setVertexBuffer(slot, buffer, offsetOrOptions, size) {
      return setVertexBufferFn(this, slot, buffer, offsetOrOptions, size);
    }

    setIndexBuffer(buffer, indexFormat = 'uint16', offset = 0, size = null) {
      return setIndexBufferFn(this, buffer, indexFormat, offset, size);
    }

    setBindGroup(
      groupIndex,
      bindGroup,
      dynamicOffsetsOrMeta,
      dynamicOffsetsDataStart,
      dynamicOffsetsDataLength
    ) {
      return setBindGroupFn(
        this,
        groupIndex,
        bindGroup,
        dynamicOffsetsOrMeta,
        dynamicOffsetsDataStart,
        dynamicOffsetsDataLength
      );
    }

    setConstantBuffer(slot, buffer, options) {
      return setConstantBufferFn(this, slot, buffer, options);
    }

    setCbv(slot, buffer, options) {
      return setConstantBufferFn(this, slot, buffer, options);
    }

    setTexture(slot, textureOrView) {
      return setTextureFn(this, slot, textureOrView);
    }

    setSrv(slot, textureOrView) {
      return setTextureFn(this, slot, textureOrView);
    }

    setSampler(slot, sampler) {
      return setSamplerFn(this, slot, sampler);
    }

    setViewport(xOrPass, y, width, height, minDepth, maxDepth) {
      return setViewportFn(
        this,
        xOrPass,
        y,
        width,
        height,
        minDepth,
        maxDepth,
        arguments.length > 6 ? arguments[6] : undefined
      );
    }

    setScissorRect(xOrPass, y, width, height) {
      return setScissorRectFn(
        this,
        xOrPass,
        y,
        width,
        height,
        arguments.length > 4 ? arguments[4] : undefined
      );
    }

    setBlendConstant(colorOrPass, g, b, a) {
      return setBlendConstantFn(
        this,
        colorOrPass,
        g,
        b,
        a,
        arguments.length > 4 ? arguments[4] : undefined
      );
    }

    setStencilReference(refOrPass, reference) {
      return setStencilReferenceFn(this, refOrPass, reference);
    }

    _materializeStagedBindGroupDescriptor(slot) {
      return materializeStagedBindGroupDescriptorFn(this, slot);
    }

    /**
     * Return a shallow snapshot of the state currently tracked as bound on the active render pass.
     */
    getBoundPassState() {
      return getBoundPassStateFn(this);
    }

    /**
     * Snapshot active draw state merged with optional per-draw overrides.
     */
    getDrawState(overrides) {
      return getDrawStateFn(this, overrides);
    }

    _populateScratchDrawState(
      ov,
      indexed,
      indirect,
      vertexCount,
      indexCount,
      instanceCount,
      firstVertex,
      firstIndex,
      baseVertex,
      firstInstance
    ) {
      return populateScratchDrawStateFn(
        this,
        ov,
        indexed,
        indirect,
        vertexCount,
        indexCount,
        instanceCount,
        firstVertex,
        firstIndex,
        baseVertex,
        firstInstance
      );
    }

    _needsFallbackRouting(drawState) {
      if (drawState.isFallback === true || drawState.usesFallbackShaders === true) {
        return true;
      }
      const pipe = drawState.pipeline;
      if (!pipe) {
        return true;
      }
      if (typeof pipe === 'object') {
        if (pipe.isFallback === true || pipe.usesFallbackShaders === true || pipe.missingShaders === true) {
          return true;
        }
        const vs = drawState.vertexShader || pipe.vertexShader;
        const fs = drawState.fragmentShader || pipe.fragmentShader;
        if (
          (vs && (vs.missing === true || vs.isFallback === true || vs.source === 'builtin' || vs.source === 'fallback')) ||
          (fs && (fs.missing === true || fs.isFallback === true || fs.source === 'builtin' || fs.source === 'fallback'))
        ) {
          return true;
        }
        if (!pipe.pipeline && typeof pipe.getBindGroupLayout !== 'function') {
          return true;
        }
      }
      return false;
    }

    _needsFallbackRoutingFast(args, pipe) {
      if (args !== null && (args.isFallback === true || args.usesFallbackShaders === true)) {
        return true;
      }
      if (!pipe) {
        return true;
      }
      if (typeof pipe === 'object') {
        if (pipe.isFallback === true || pipe.usesFallbackShaders === true || pipe.missingShaders === true) {
          return true;
        }
        const vs = (args !== null && args.vertexShader) || pipe.vertexShader;
        const fs = (args !== null && args.fragmentShader) || pipe.fragmentShader;
        if (
          (vs && (vs.missing === true || vs.isFallback === true || vs.source === 'builtin' || vs.source === 'fallback')) ||
          (fs && (fs.missing === true || fs.isFallback === true || fs.source === 'builtin' || fs.source === 'fallback'))
        ) {
          return true;
        }
        if (!pipe.pipeline && typeof pipe.getBindGroupLayout !== 'function') {
          return true;
        }
      }
      return false;
    }

    _extractShaderHash(drawState, stageName) {
      const pipe = drawState.pipeline && typeof drawState.pipeline === 'object' ? drawState.pipeline : null;
      const stageObj =
        stageName === 'vertex'
          ? drawState.vertexShader || (pipe && pipe.vertexShader)
          : drawState.fragmentShader || (pipe && pipe.fragmentShader);
      const explicitHash =
        stageName === 'vertex'
          ? drawState.vertexShaderHash || (pipe && pipe.vertexShaderHash)
          : drawState.fragmentShaderHash || (pipe && pipe.fragmentShaderHash);

      if (explicitHash !== undefined && explicitHash !== null && explicitHash !== '') {
        return explicitHash;
      }
      if (stageObj && typeof stageObj === 'object') {
        if (stageObj.requestedHash !== undefined && stageObj.requestedHash !== null) {
          return stageObj.requestedHash;
        }
        if (stageObj.hash !== undefined && stageObj.hash !== null) {
          return stageObj.hash;
        }
        if (stageObj.hashHex !== undefined && stageObj.hashHex !== null) {
          return stageObj.hashHex;
        }
      }
      const pipeId = pipe && pipe.id !== undefined ? pipe.id : 0;
      if (pipeId === 0) {
        return stageName === 'fragment' ? DEFAULT_MISSING_FS_HASH : DEFAULT_MISSING_VS_HASH;
      }
      return fnv1a64Hex(`missing:${stageName}:${pipeId}`);
    }

    _invokeRouterResolve(hash, stageName, profile, scratchOut) {
      const router = this._shaderFallbackRouter;
      if (!router || typeof router.resolve !== 'function') {
        return stageName === 'fragment'
          ? EMERGENCY_BUILTIN_RESULT_FS
          : EMERGENCY_BUILTIN_RESULT_VS;
      }

      let raw = null;
      const profileOpts = ROUTER_PROFILE_OPTS[profile] || { profile };
      try {
        raw = router.resolve(hash, stageName, profileOpts);
      } catch (_err3) {
        this._stats.legacyRouterFallbacks += 1;
        try {
          raw = router.resolve(hash, stageName);
        } catch (err2) {
          this._warn('ShaderFallbackRouter.resolve failed', {
            stage: stageName,
            profile,
            error: String(err2 && err2.message ? err2.message : err2),
          });
          return null;
        }
      }

      return scratchOut
        ? unwrapRouterResultInto(raw, stageName, scratchOut)
        : unwrapRouterResult(raw, stageName);
    }

    _resolveFallbackShadersInto(out, state, overrideProfile) {
      const selectedProfile =
        overrideProfile !== undefined && overrideProfile !== null
          ? normalizeProfileName(overrideProfile)
          : selectFallbackShaderProfile(state);

      const vsHash = this._extractShaderHash(state, 'vertex');
      const fsHash = this._extractShaderHash(state, 'fragment');

      const useScratch = out === this._scratchResolvedFallback;
      const vertex = this._invokeRouterResolve(
        vsHash,
        'vertex',
        selectedProfile,
        useScratch ? this._scratchRouterVs : null
      );
      const fragment = this._invokeRouterResolve(
        fsHash,
        'fragment',
        selectedProfile,
        useScratch ? this._scratchRouterFs : null
      );

      if (!vertex || !fragment) {
        return null;
      }

      out.selectedProfile = selectedProfile;
      out.effectiveProfile = inferEffectiveProfileFromWgsl(vertex, fragment);
      out.vertex = vertex;
      out.fragment = fragment;
      return out;
    }

    /**
     * Select and resolve fallback vertex + fragment WGSL for a draw state.
     *
     * @param {object} drawState
     * @param {string} [overrideProfile]
     */
    resolveFallbackShaders(drawState, overrideProfile) {
      const state = drawState && typeof drawState === 'object' ? drawState : this.getDrawState();
      const out = {
        selectedProfile: null,
        effectiveProfile: null,
        vertex: null,
        fragment: null,
      };
      return this._resolveFallbackShadersInto(out, state, overrideProfile);
    }

    _getOrCreateShaderModule(wgsl, label) {
      if (!this._device || typeof this._device.createShaderModule !== 'function') {
        return null;
      }
      const key = this._hashWgsl(wgsl);
      const cached = this._fallbackShaderModuleCache.get(key);
      if (cached) {
        return cached;
      }
      const module = this._device.createShaderModule({ code: wgsl, label });
      if (this._fallbackShaderModuleCache.size >= this._maxFallbackPipelines * 2) {
        const oldestKey = this._fallbackShaderModuleCache.keys().next().value;
        this._fallbackShaderModuleCache.delete(oldestKey);
      }
      this._fallbackShaderModuleCache.set(key, module);
      return module;
    }

    _getOrCreateFallbackPipeline(resolved, drawState) {
      if (!this._device || typeof this._device.createRenderPipeline !== 'function') {
        return null;
      }

      const pipe = drawState.pipeline && typeof drawState.pipeline === 'object' ? drawState.pipeline : null;
      const format = drawState.format || (pipe && pipe.format) || this._format || DEFAULT_COLOR_FORMAT;
      const rawTopology = drawState.topology || (pipe && pipe.topology) || DEFAULT_TOPOLOGY;
      const topology = isRectListTopology(rawTopology) ? DEFAULT_TOPOLOGY : rawTopology;
      const sampleCount = toNonNegativeInt(
        drawState.sampleCount !== undefined
          ? drawState.sampleCount
          : pipe && pipe.sampleCount !== undefined
            ? pipe.sampleCount
            : 1,
        1
      ) || 1;
      const depthStencilFormat =
        drawState.depthStencilFormat !== undefined
          ? drawState.depthStencilFormat
          : pipe && pipe.depthStencilFormat !== undefined
            ? pipe.depthStencilFormat
            : this._depthStencilFormat;

      const vsWgsl = resolved.vertex.wgsl;
      const fsWgsl = resolved.fragment.wgsl;
      const effProfile = resolved.effectiveProfile;
      const normDepthFmt = depthStencilFormat || null;

      if (
        this._lastFbPipe !== null &&
        this._lastFbProfile === effProfile &&
        this._lastFbVsWgsl === vsWgsl &&
        this._lastFbFsWgsl === fsWgsl &&
        this._lastFbFormat === format &&
        this._lastFbTopology === topology &&
        this._lastFbSampleCount === sampleCount &&
        this._lastFbDepthFormat === normDepthFmt
      ) {
        this._stats.fallbackPipelineCacheHits += 1;
        return this._lastFbPipe;
      }

      const vsKey = this._hashWgsl(vsWgsl);
      const fsKey = this._hashWgsl(fsWgsl);
      const cacheKey = `${effProfile}|${vsKey}|${fsKey}|${format}|${topology}|${sampleCount}|${normDepthFmt || 'none'}`;

      const cached = this._fallbackPipelineCache.get(cacheKey);
      if (cached) {
        this._lastFbPipe = cached;
        this._lastFbProfile = effProfile;
        this._lastFbVsWgsl = vsWgsl;
        this._lastFbFsWgsl = fsWgsl;
        this._lastFbFormat = format;
        this._lastFbTopology = topology;
        this._lastFbSampleCount = sampleCount;
        this._lastFbDepthFormat = normDepthFmt;
        this._stats.fallbackPipelineCacheHits += 1;
        return cached;
      }

      this._stats.fallbackPipelineCacheMisses += 1;
      try {
        const vsModule = this._getOrCreateShaderModule(
          resolved.vertex.wgsl,
          `fallback:${resolved.effectiveProfile}:vs`
        );
        const fsModule = this._getOrCreateShaderModule(
          resolved.fragment.wgsl,
          `fallback:${resolved.effectiveProfile}:fs`
        );
        if (!vsModule || !fsModule) {
          this._stats.pipelineErrors += 1;
          return null;
        }

        const vertexBuffers =
          resolved.effectiveProfile === FALLBACK_PROFILE.SPLASH_RECT_24B
            ? [
                {
                  arrayStride: FRAME1_SPLASH_VERTEX_LAYOUT_24B.arrayStride,
                  stepMode: FRAME1_SPLASH_VERTEX_LAYOUT_24B.stepMode,
                  attributes: [
                    { shaderLocation: 0, offset: 0, format: 'float32x3' },
                    { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
                    { shaderLocation: 2, offset: 16, format: 'float32x2' },
                  ],
                },
              ]
            : resolved.effectiveProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B
              ? [
                  {
                    arrayStride: FALLBACK_VERTEX_LAYOUT_24B.arrayStride,
                    stepMode: FALLBACK_VERTEX_LAYOUT_24B.stepMode,
                    attributes: [
                      { shaderLocation: 0, offset: 0, format: 'float32x4' },
                      { shaderLocation: 1, offset: 16, format: 'float32x2' },
                    ],
                  },
                ]
              : [];

        const descriptor = {
          label: `draw_executor:fallback:${resolved.effectiveProfile}`,
          layout: 'auto',
          vertex: {
            module: vsModule,
            entryPoint: resolved.vertex.entryPoint || 'vs_main',
            buffers: vertexBuffers,
          },
          fragment: {
            module: fsModule,
            entryPoint: resolved.fragment.entryPoint || 'fs_main',
            targets: [{ format }],
          },
          primitive: {
            topology,
          },
        };

        if (sampleCount > 1) {
          descriptor.multisample = { count: sampleCount };
        }
        if (depthStencilFormat) {
          descriptor.depthStencil = {
            format: depthStencilFormat,
            depthWriteEnabled: false,
            depthCompare: 'always',
          };
        }

        const pipeline =
          this._pipelineCache && typeof this._pipelineCache.getOrCreateRenderPipeline === 'function'
            ? this._pipelineCache.getOrCreateRenderPipeline(descriptor)
            : this._device.createRenderPipeline(descriptor);

        if (!pipeline) {
          this._stats.pipelineErrors += 1;
          return null;
        }

        if (this._fallbackPipelineCache.size >= this._maxFallbackPipelines) {
          const oldestKey = this._fallbackPipelineCache.keys().next().value;
          const evicted = this._fallbackPipelineCache.get(oldestKey);
          this._fallbackPipelineCache.delete(oldestKey);
          if (evicted === this._lastFbPipe) {
            this._clearFallbackPipelineFastCache();
          }
        }
        this._fallbackPipelineCache.set(cacheKey, pipeline);
        this._lastFbPipe = pipeline;
        this._lastFbProfile = effProfile;
        this._lastFbVsWgsl = vsWgsl;
        this._lastFbFsWgsl = fsWgsl;
        this._lastFbFormat = format;
        this._lastFbTopology = topology;
        this._lastFbSampleCount = sampleCount;
        this._lastFbDepthFormat = normDepthFmt;
        return pipeline;
      } catch (err) {
        this._stats.pipelineErrors += 1;
        this._warn('Failed to create fallback render pipeline', {
          profile: resolved.effectiveProfile,
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _ensureFallbackCbvBuffer() {
      if (this._fallbackCbvBuffer && this._fallbackCbvBuffer.destroyed !== true) {
        return this._fallbackCbvBuffer;
      }
      if (!this._device || typeof this._device.createBuffer !== 'function') {
        return null;
      }
      try {
        const buf = this._device.createBuffer({
          label: 'draw_executor:fallback_cbv_256b',
          size: FRAME1_CBV_MIN_BYTES,
          usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
        });
        if (buf && this._device.queue && typeof this._device.queue.writeBuffer === 'function') {
          const seed = new Uint32Array(FRAME1_CBV_MIN_BYTES / 4);
          seed[0] = 0x3f204080;
          seed[1] = 0x3f4080c0;
          seed[2] = 0x3f60a0e0;
          seed[3] = 0x3f800000;
          this._device.queue.writeBuffer(buf, 0, seed);
        }
        this._fallbackCbvBuffer = buf;
        return buf;
      } catch (err) {
        this._warn('Failed to create synthetic fallback CBV buffer', {
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _ensureFallbackTextureView() {
      if (
        this._fallbackTexture &&
        this._fallbackTexture.destroyed !== true &&
        this._fallbackTextureView
      ) {
        return this._fallbackTextureView;
      }
      if (!this._device || typeof this._device.createTexture !== 'function') {
        return null;
      }
      try {
        const tex = this._device.createTexture({
          label: 'draw_executor:fallback_tex_1x1',
          size: { width: 1, height: 1, depthOrArrayLayers: 1 },
          mipLevelCount: 1,
          format: 'rgba8unorm',
          usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
          dimension: '2d',
        });
        if (!tex) {
          return null;
        }
        if (this._device.queue && typeof this._device.queue.writeTexture === 'function') {
          const pixel = new Uint8Array([0x28, 0x38, 0x50, 0xff]);
          this._device.queue.writeTexture(
            { texture: tex },
            pixel,
            { bytesPerRow: 4, rowsPerImage: 1 },
            { width: 1, height: 1, depthOrArrayLayers: 1 }
          );
        }
        const view = typeof tex.createView === 'function' ? tex.createView() : tex;
        this._fallbackTexture = tex;
        this._fallbackTextureView = view;
        return view;
      } catch (err) {
        this._warn('Failed to create synthetic fallback texture', {
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _ensureFallbackSampler() {
      if (this._fallbackSampler && this._fallbackSampler.destroyed !== true) {
        return this._fallbackSampler;
      }
      if (!this._device || typeof this._device.createSampler !== 'function') {
        return null;
      }
      try {
        this._fallbackSampler = this._device.createSampler({
          label: 'draw_executor:fallback_sampler',
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
        });
        return this._fallbackSampler;
      } catch (err) {
        this._warn('Failed to create synthetic fallback sampler', {
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _ensureFallbackVertexBuffer24B() {
      if (this._fallbackVertexBuffer24B && this._fallbackVertexBuffer24B.destroyed !== true) {
        return this._fallbackVertexBuffer24B;
      }
      if (!this._device || typeof this._device.createBuffer !== 'function') {
        return null;
      }
      try {
        const quad = new Float32Array([
          -1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
           1.0, -1.0, 0.0, 1.0, 1.0, 1.0,
          -1.0,  1.0, 0.0, 1.0, 0.0, 0.0,
          -1.0,  1.0, 0.0, 1.0, 0.0, 0.0,
           1.0, -1.0, 0.0, 1.0, 1.0, 1.0,
           1.0,  1.0, 0.0, 1.0, 1.0, 0.0,
        ]);
        const buf = this._device.createBuffer({
          label: 'draw_executor:fallback_vb_24b_quad',
          size: quad.byteLength,
          usage: BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST,
        });
        if (buf && this._device.queue && typeof this._device.queue.writeBuffer === 'function') {
          this._device.queue.writeBuffer(buf, 0, quad);
        }
        this._fallbackVertexBuffer24B = buf;
        return buf;
      } catch (err) {
        this._warn('Failed to create synthetic 24B fallback vertex buffer', {
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _ensureFallbackSplashVertexBuffer24B() {
      if (
        this._fallbackSplashVertexBuffer24B &&
        this._fallbackSplashVertexBuffer24B.destroyed !== true
      ) {
        return this._fallbackSplashVertexBuffer24B;
      }
      if (!this._device || typeof this._device.createBuffer !== 'function') {
        return null;
      }
      try {
        const rect3 = new Uint8Array(3 * TEXTURED_QUAD_VERTEX_STRIDE);
        const view = new DataView(rect3.buffer);
        const corners = [
          { x: -1.0, y: 1.0, z: 0.0, u: 0.0, v: 0.0 },
          { x: 1.0, y: 1.0, z: 0.0, u: 1.0, v: 0.0 },
          { x: -1.0, y: -1.0, z: 0.0, u: 0.0, v: 1.0 },
        ];
        for (let i = 0; i < 3; i += 1) {
          const base = i * TEXTURED_QUAD_VERTEX_STRIDE;
          view.setFloat32(base + 0, corners[i].x, true);
          view.setFloat32(base + 4, corners[i].y, true);
          view.setFloat32(base + 8, corners[i].z, true);
          rect3[base + 12] = 0xff;
          rect3[base + 13] = 0xff;
          rect3[base + 14] = 0xff;
          rect3[base + 15] = 0xff;
          view.setFloat32(base + 16, corners[i].u, true);
          view.setFloat32(base + 20, corners[i].v, true);
        }
        const expanded = expandRectListVertices24B(rect3, 3);
        const buf = this._device.createBuffer({
          label: 'draw_executor:fallback_vb_24b_splash_rect',
          size: expanded.byteLength,
          usage: BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST,
        });
        if (buf && this._device.queue && typeof this._device.queue.writeBuffer === 'function') {
          this._device.queue.writeBuffer(buf, 0, expanded);
        }
        this._fallbackSplashVertexBuffer24B = buf;
        return buf;
      } catch (err) {
        this._warn('Failed to create synthetic 24B splash rect fallback vertex buffer', {
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    _getStagedBg0Entries() {
      if ((this._stagedBgMask & 1) === 0) {
        return null;
      }
      const meta = this._stagedBgMeta[0];
      if (meta && Array.isArray(meta.entries)) {
        return meta.entries;
      }
      const raw = this._stagedBgRaw[0];
      if (raw) {
        if (Array.isArray(raw.entries)) {
          return raw.entries;
        }
        if (raw.desc && Array.isArray(raw.desc.entries)) {
          return raw.desc.entries;
        }
      }
      return null;
    }

    _findBoundCbvCandidate(drawState) {
      const out = this._scratchCbvCandidate;
      if (drawState.cbvBuffer) {
        out.buffer = drawState.cbvBuffer;
        out.offset = 0;
        out.size = null;
        return out;
      }
      if (drawState.uniformBuffer) {
        out.buffer = drawState.uniformBuffer;
        out.offset = 0;
        out.size = null;
        return out;
      }
      if (drawState.cbv && typeof drawState.cbv === 'object') {
        if (drawState.cbv.buffer !== undefined) {
          return drawState.cbv;
        }
        out.buffer = drawState.cbv;
        out.offset = 0;
        out.size = null;
        return out;
      }
      if (this._cbvs.size > 0) {
        const slot0 = this._cbvs.get(0);
        if (slot0 !== undefined) {
          return slot0;
        }
        for (const entry of this._cbvs.values()) {
          return entry;
        }
      }
      if ((this._stagedBgMask & 1) !== 0) {
        const meta = this._stagedBgMeta[0];
        const raw = this._stagedBgRaw[0];
        const cbvBuffer = (meta && meta.cbvBuffer) || (raw && raw.cbvBuffer) || null;
        if (cbvBuffer) {
          out.buffer = cbvBuffer;
          out.offset = 0;
          out.size = null;
          return out;
        }
        const entries = this._getStagedBg0Entries();
        if (entries) {
          for (let i = 0; i < entries.length; i += 1) {
            const e = entries[i];
            if (e && e.resource && typeof e.resource === 'object' && e.resource.buffer) {
              out.buffer = e.resource.buffer;
              out.offset = e.resource.offset || 0;
              out.size = e.resource.size !== undefined ? e.resource.size : null;
              return out;
            }
          }
        }
      }
      return null;
    }

    _findBoundTextureCandidate(drawState) {
      if (drawState.textureView) return drawState.textureView;
      if (drawState.texture) return drawState.texture;
      if (drawState.srv) return drawState.srv;
      if (this._textures.size > 0) {
        const slot0 = this._textures.get(0);
        if (slot0 !== undefined) {
          return slot0;
        }
        for (const tex of this._textures.values()) {
          return tex;
        }
      }
      if ((this._stagedBgMask & 1) !== 0) {
        const meta = this._stagedBgMeta[0];
        const raw = this._stagedBgRaw[0];
        const textureView = (meta && meta.textureView) || (raw && raw.textureView) || null;
        if (textureView) return textureView;
        const entries = this._getStagedBg0Entries();
        if (entries) {
          for (let i = 0; i < entries.length; i += 1) {
            const e = entries[i];
            if (!e) continue;
            if (e.textureView) return e.textureView;
            if (e.texture) return e.texture;
            if (
              e.resource &&
              typeof e.resource === 'object' &&
              (e.type === 'texture' ||
                e.resourceType === 1 ||
                e.resourceType === 'textureView' ||
                e.resource.kind === 'GPUTextureView' ||
                e.resource.kind === 'GPUTexture')
            ) {
              return e.resource;
            }
          }
        }
      }
      return null;
    }

    _findBoundSamplerCandidate(drawState) {
      if (drawState.sampler) return drawState.sampler;
      if (this._samplers.size > 0) {
        const slot0 = this._samplers.get(0);
        if (slot0 !== undefined) {
          return slot0;
        }
        for (const s of this._samplers.values()) {
          return s;
        }
      }
      if ((this._stagedBgMask & 1) !== 0) {
        const meta = this._stagedBgMeta[0];
        const raw = this._stagedBgRaw[0];
        const sampler = (meta && meta.sampler) || (raw && raw.sampler) || null;
        if (sampler) return sampler;
        const entries = this._getStagedBg0Entries();
        if (entries) {
          for (let i = 0; i < entries.length; i += 1) {
            const e = entries[i];
            if (!e) continue;
            if (e.sampler) return e.sampler;
            if (
              e.resource &&
              typeof e.resource === 'object' &&
              (e.type === 'sampler' ||
                e.resourceType === 2 ||
                e.resourceType === 'sampler' ||
                e.resource.kind === 'GPUSampler')
            ) {
              return e.resource;
            }
          }
        }
      }
      return null;
    }

    _bindFallbackGroupForCbv(pass, pipeline, drawState) {
      const out = this._tmpFallbackBgResult;
      out.ok = false;
      out.substitutedCbv = false;
      out.substitutedTexture = false;
      out.substitutedSampler = false;
      out.cacheHit = false;
      out.bindGroupElided = false;

      if (
        !this._device ||
        typeof this._device.createBindGroup !== 'function' ||
        typeof pipeline.getBindGroupLayout !== 'function'
      ) {
        this._stats.bindGroupErrors += 1;
        return out;
      }

      const candidate = this._findBoundCbvCandidate(drawState);
      let buffer;
      let offset = 0;
      let size = FRAME1_CBV_MIN_BYTES;
      let substitutedCbv = false;

      if (candidate && isValidCbvBinding(candidate)) {
        buffer = candidate.buffer !== undefined ? candidate.buffer : candidate;
        offset = candidate.offset || 0;
        if (candidate.size !== undefined && candidate.size !== null) {
          size = candidate.size;
        } else if (typeof buffer.size === 'number' && Number.isFinite(buffer.size)) {
          size = Math.max(FRAME1_CBV_MIN_BYTES, buffer.size - offset);
        }
        this._scratchCbvCandidate.buffer = null;
      } else {
        this._scratchCbvCandidate.buffer = null;
        this._stats.bindGroupGuards += 1;
        this._stats.invalidCbvSubstitutions += 1;
        substitutedCbv = true;
        buffer = this._ensureFallbackCbvBuffer();
        if (!buffer) {
          this._stats.bindGroupErrors += 1;
          out.substitutedCbv = true;
          return out;
        }
      }

      try {
        const cbvRes = this._scratchFallbackCbvRes;
        cbvRes.buffer = buffer;
        cbvRes.offset = offset;
        cbvRes.size = size;
        const bindGroup = this._getOrCreateBindGroupViaCache(
          BG_OWNER_FALLBACK_CBV,
          pipeline,
          0,
          this._scratchFallbackCbvEntries,
          'draw_executor:fallback_cbv_bg',
          true,
          null
        );
        cbvRes.buffer = null;
        if (!bindGroup) {
          out.substitutedCbv = substitutedCbv;
          return out;
        }
        const cacheHit = this._bindGroupCache !== null && this._bindGroupCache.lastLookupHit === true;
        const bound = bindBindGroupOnPassFn(this, pass, 0, bindGroup, null, 0, -1, true);
        out.ok = true;
        out.substitutedCbv = substitutedCbv;
        out.cacheHit = cacheHit;
        out.bindGroupElided = !bound;
        return out;
      } catch (err) {
        this._scratchFallbackCbvRes.buffer = null;
        this._stats.bindGroupErrors += 1;
        this._warn('Failed to bind fallback CBV bind group', {
          error: String(err && err.message ? err.message : err),
        });
        out.substitutedCbv = substitutedCbv;
        return out;
      }
    }

    _bindFallbackGroupForTexturedQuad(pass, pipeline, drawState) {
      const out = this._tmpFallbackBgResult;
      out.ok = false;
      out.substitutedCbv = false;
      out.substitutedTexture = false;
      out.substitutedSampler = false;
      out.cacheHit = false;
      out.bindGroupElided = false;

      if (
        !this._device ||
        typeof this._device.createBindGroup !== 'function' ||
        typeof pipeline.getBindGroupLayout !== 'function'
      ) {
        this._stats.bindGroupErrors += 1;
        return out;
      }

      let substitutedTexture = false;
      let substitutedSampler = false;

      const rawTexture = this._findBoundTextureCandidate(drawState);
      let textureView = rawTexture
        ? this.resolveCompatibleTextureView(rawTexture, FALLBACK_2D_FLOAT_TEXTURE_ENTRY)
        : null;
      let sourceTexture = this._lastResolvedTextureSource || (rawTexture && rawTexture.texture ? rawTexture.texture : rawTexture);
      this._lastResolvedTextureSource = null;
      if (this._lastResolvedTextureSubstituted) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidTextureSubstitutions += 1;
        substitutedTexture = true;
      }
      if (!textureView) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidTextureSubstitutions += 1;
        substitutedTexture = true;
        textureView = this._ensureFallbackTextureView();
        sourceTexture = this._fallbackTexture;
        if (!textureView) {
          this._stats.bindGroupErrors += 1;
          out.substitutedTexture = true;
          return out;
        }
      }

      let sampler = unwrapSampler(this._findBoundSamplerCandidate(drawState));
      if (!sampler) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidSamplerSubstitutions += 1;
        substitutedSampler = true;
        sampler = this._ensureFallbackSampler();
        if (!sampler) {
          this._stats.bindGroupErrors += 1;
          out.substitutedTexture = substitutedTexture;
          out.substitutedSampler = true;
          return out;
        }
      }

      try {
        const texSrc = sourceTexture && sourceTexture !== textureView ? sourceTexture : null;
        const texEntries = this._scratchFallbackTexEntries;
        texEntries[0].resource = textureView;
        texEntries[1].resource = sampler;
        let extraTracked = null;
        if (texSrc !== null) {
          this._scratchExtraTracked1[0] = texSrc;
          extraTracked = this._scratchExtraTracked1;
        }
        const bindGroup = this._getOrCreateBindGroupViaCache(
          BG_OWNER_FALLBACK_TEX,
          pipeline,
          0,
          texEntries,
          'draw_executor:fallback_textured_quad_bg',
          true,
          extraTracked
        );
        texEntries[0].resource = null;
        texEntries[1].resource = null;
        this._scratchExtraTracked1[0] = null;
        if (!bindGroup) {
          out.substitutedTexture = substitutedTexture;
          out.substitutedSampler = substitutedSampler;
          return out;
        }
        const cacheHit = this._bindGroupCache !== null && this._bindGroupCache.lastLookupHit === true;
        const bound = bindBindGroupOnPassFn(this, pass, 0, bindGroup, null, 0, -1, true);
        out.ok = true;
        out.substitutedTexture = substitutedTexture;
        out.substitutedSampler = substitutedSampler;
        out.cacheHit = cacheHit;
        out.bindGroupElided = !bound;
        return out;
      } catch (err) {
        this._scratchFallbackTexEntries[0].resource = null;
        this._scratchFallbackTexEntries[1].resource = null;
        this._scratchExtraTracked1[0] = null;
        this._stats.bindGroupErrors += 1;
        this._warn('Failed to bind fallback textured quad bind group', {
          error: String(err && err.message ? err.message : err),
        });
        out.substitutedTexture = substitutedTexture;
        out.substitutedSampler = substitutedSampler;
        return out;
      }
    }

    _bindFallbackVertexBuffer24B(pass, drawState, vertexCount, firstVertex) {
      const out = this._tmpFallbackVbResult;
      out.ok = false;
      out.substitutedVertexBuffer = false;
      out.vertexBufferElided = false;
      out.effectiveVertexCount = 0;
      out.effectiveFirstVertex = 0;

      const hasSlot0 = (this._stagedVbMask & 1) !== 0;
      const fallbackSlot0 = !hasSlot0 && Array.isArray(drawState.vertexBuffers)
        ? drawState.vertexBuffers[0]
        : null;
      const requiredBytes = drawState.indexed
        ? TEXTURED_QUAD_VERTEX_STRIDE
        : (firstVertex + vertexCount) * TEXTURED_QUAD_VERTEX_STRIDE;

      const slot0Valid = hasSlot0
        ? isValidVertexBufferParts(
            this._stagedVbBuffers[0],
            this._stagedVbOffsets[0],
            this._stagedVbSizes[0],
            this._stagedVbStrides[0],
            requiredBytes,
            TEXTURED_QUAD_VERTEX_STRIDE
          )
        : fallbackSlot0
          ? isValidVertexBufferBinding(fallbackSlot0, requiredBytes, TEXTURED_QUAD_VERTEX_STRIDE)
          : false;

      if (slot0Valid) {
        const buffer = hasSlot0
          ? this._stagedVbBuffers[0]
          : fallbackSlot0.buffer !== undefined
            ? fallbackSlot0.buffer
            : fallbackSlot0;
        const offset = hasSlot0 ? this._stagedVbOffsets[0] || 0 : fallbackSlot0.offset || 0;
        const size = hasSlot0 ? this._stagedVbSizes[0] : fallbackSlot0.size;
        try {
          const bound = bindVertexBufferOnPassFn(this, pass, 0, buffer, offset, size);
          out.ok = true;
          out.vertexBufferElided = !bound;
          out.effectiveVertexCount = vertexCount;
          out.effectiveFirstVertex = firstVertex;
          return out;
        } catch (err) {
          this._warn('setVertexBuffer threw on bound 24B vertex buffer; substituting synthetic quad', {
            error: String(err && err.message ? err.message : err),
          });
        }
      }

      this._stats.invalidVertexBufferGuards += 1;
      this._stats.vertexBufferSubstitutions += 1;
      out.substitutedVertexBuffer = true;
      const fallbackVb = this._ensureFallbackVertexBuffer24B();
      if (!fallbackVb) {
        return out;
      }

      try {
        const bound = bindVertexBufferOnPassFn(this, pass, 0, fallbackVb, 0, null);
        const clampedCount = drawState.indexed ? vertexCount : Math.min(Math.max(vertexCount, 3), 6);
        out.ok = true;
        out.vertexBufferElided = !bound;
        out.effectiveVertexCount = clampedCount;
        out.effectiveFirstVertex = 0;
        return out;
      } catch (err) {
        this._stats.passErrors += 1;
        this._warn('Failed to bind synthetic 24B fallback vertex buffer', {
          error: String(err && err.message ? err.message : err),
        });
        return out;
      }
    }

    _bindFallbackGroupForSplashRect(pass, pipeline, drawState) {
      const out = this._tmpFallbackBgResult;
      out.ok = false;
      out.substitutedCbv = false;
      out.substitutedTexture = false;
      out.substitutedSampler = false;
      out.cacheHit = false;
      out.bindGroupElided = false;

      if (
        !this._device ||
        typeof this._device.createBindGroup !== 'function' ||
        typeof pipeline.getBindGroupLayout !== 'function'
      ) {
        this._stats.bindGroupErrors += 1;
        return out;
      }

      const cbvCandidate = this._findBoundCbvCandidate(drawState);
      let cbvBuffer;
      let cbvOffset = 0;
      let cbvSize = FRAME1_CBV_MIN_BYTES;
      let substitutedCbv = false;
      let substitutedTexture = false;
      let substitutedSampler = false;

      if (cbvCandidate && isValidCbvBinding(cbvCandidate)) {
        cbvBuffer = cbvCandidate.buffer !== undefined ? cbvCandidate.buffer : cbvCandidate;
        cbvOffset = cbvCandidate.offset || 0;
        if (cbvCandidate.size !== undefined && cbvCandidate.size !== null) {
          cbvSize = cbvCandidate.size;
        } else if (typeof cbvBuffer.size === 'number' && Number.isFinite(cbvBuffer.size)) {
          cbvSize = Math.max(FRAME1_CBV_MIN_BYTES, cbvBuffer.size - cbvOffset);
        }
        this._scratchCbvCandidate.buffer = null;
      } else {
        this._scratchCbvCandidate.buffer = null;
        this._stats.bindGroupGuards += 1;
        this._stats.invalidCbvSubstitutions += 1;
        substitutedCbv = true;
        cbvBuffer = this._ensureFallbackCbvBuffer();
        if (!cbvBuffer) {
          this._stats.bindGroupErrors += 1;
          out.substitutedCbv = true;
          return out;
        }
      }

      const rawTexture = this._findBoundTextureCandidate(drawState);
      let textureView = rawTexture
        ? this.resolveCompatibleTextureView(rawTexture, FALLBACK_2D_FLOAT_TEXTURE_ENTRY)
        : null;
      let sourceTexture = this._lastResolvedTextureSource || (rawTexture && rawTexture.texture ? rawTexture.texture : rawTexture);
      this._lastResolvedTextureSource = null;
      if (this._lastResolvedTextureSubstituted) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidTextureSubstitutions += 1;
        substitutedTexture = true;
      }
      if (!textureView) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidTextureSubstitutions += 1;
        substitutedTexture = true;
        textureView = this._ensureFallbackTextureView();
        sourceTexture = this._fallbackTexture;
        if (!textureView) {
          this._stats.bindGroupErrors += 1;
          out.substitutedCbv = substitutedCbv;
          out.substitutedTexture = true;
          return out;
        }
      }

      let sampler = unwrapSampler(this._findBoundSamplerCandidate(drawState));
      if (!sampler) {
        this._stats.bindGroupGuards += 1;
        this._stats.invalidSamplerSubstitutions += 1;
        substitutedSampler = true;
        sampler = this._ensureFallbackSampler();
        if (!sampler) {
          this._stats.bindGroupErrors += 1;
          out.substitutedCbv = substitutedCbv;
          out.substitutedTexture = substitutedTexture;
          out.substitutedSampler = true;
          return out;
        }
      }

      try {
        const texSrc = sourceTexture && sourceTexture !== textureView ? sourceTexture : null;
        const splashCbv = this._scratchFallbackSplashCbvRes;
        splashCbv.buffer = cbvBuffer;
        splashCbv.offset = cbvOffset;
        splashCbv.size = cbvSize;
        const splashEntries = this._scratchFallbackSplashEntries;
        splashEntries[1].resource = textureView;
        splashEntries[2].resource = sampler;
        let extraTracked = null;
        if (texSrc !== null) {
          this._scratchExtraTracked1[0] = texSrc;
          extraTracked = this._scratchExtraTracked1;
        }
        const bindGroup = this._getOrCreateBindGroupViaCache(
          BG_OWNER_FALLBACK_SPLASH,
          pipeline,
          0,
          splashEntries,
          'draw_executor:fallback_splash_rect_bg',
          true,
          extraTracked
        );
        splashCbv.buffer = null;
        splashEntries[1].resource = null;
        splashEntries[2].resource = null;
        this._scratchExtraTracked1[0] = null;
        if (!bindGroup) {
          out.substitutedCbv = substitutedCbv;
          out.substitutedTexture = substitutedTexture;
          out.substitutedSampler = substitutedSampler;
          return out;
        }
        const cacheHit = this._bindGroupCache !== null && this._bindGroupCache.lastLookupHit === true;
        const bound = bindBindGroupOnPassFn(this, pass, 0, bindGroup, null, 0, -1, true);
        out.ok = true;
        out.substitutedCbv = substitutedCbv;
        out.substitutedTexture = substitutedTexture;
        out.substitutedSampler = substitutedSampler;
        out.cacheHit = cacheHit;
        out.bindGroupElided = !bound;
        return out;
      } catch (err) {
        this._scratchFallbackSplashCbvRes.buffer = null;
        this._scratchFallbackSplashEntries[1].resource = null;
        this._scratchFallbackSplashEntries[2].resource = null;
        this._scratchExtraTracked1[0] = null;
        this._stats.bindGroupErrors += 1;
        this._warn('Failed to bind fallback splash rect bind group', {
          error: String(err && err.message ? err.message : err),
        });
        out.substitutedCbv = substitutedCbv;
        out.substitutedTexture = substitutedTexture;
        out.substitutedSampler = substitutedSampler;
        return out;
      }
    }

    _bindFallbackVertexBufferSplashRect24B(pass, drawState, vertexCount, firstVertex) {
      const out = this._tmpFallbackVbResult;
      out.ok = false;
      out.substitutedVertexBuffer = false;
      out.vertexBufferElided = false;
      out.effectiveVertexCount = 0;
      out.effectiveFirstVertex = 0;

      const hasSlot0 = (this._stagedVbMask & 1) !== 0;
      const fallbackSlot0 = !hasSlot0 && Array.isArray(drawState.vertexBuffers)
        ? drawState.vertexBuffers[0]
        : null;
      const requiredBytes = drawState.indexed
        ? TEXTURED_QUAD_VERTEX_STRIDE
        : (firstVertex + vertexCount) * TEXTURED_QUAD_VERTEX_STRIDE;

      const slot0Valid = hasSlot0
        ? isValidVertexBufferParts(
            this._stagedVbBuffers[0],
            this._stagedVbOffsets[0],
            this._stagedVbSizes[0],
            this._stagedVbStrides[0],
            requiredBytes,
            TEXTURED_QUAD_VERTEX_STRIDE
          )
        : fallbackSlot0
          ? isValidVertexBufferBinding(fallbackSlot0, requiredBytes, TEXTURED_QUAD_VERTEX_STRIDE)
          : false;

      if (slot0Valid) {
        const buffer = hasSlot0
          ? this._stagedVbBuffers[0]
          : fallbackSlot0.buffer !== undefined
            ? fallbackSlot0.buffer
            : fallbackSlot0;
        const offset = hasSlot0 ? this._stagedVbOffsets[0] || 0 : fallbackSlot0.offset || 0;
        const size = hasSlot0 ? this._stagedVbSizes[0] : fallbackSlot0.size;
        try {
          const bound = bindVertexBufferOnPassFn(this, pass, 0, buffer, offset, size);
          out.ok = true;
          out.vertexBufferElided = !bound;
          out.effectiveVertexCount = vertexCount;
          out.effectiveFirstVertex = firstVertex;
          return out;
        } catch (err) {
          this._warn(
            'setVertexBuffer threw on bound 24B splash vertex buffer; substituting synthetic splash quad',
            {
              error: String(err && err.message ? err.message : err),
            }
          );
        }
      }

      this._stats.invalidVertexBufferGuards += 1;
      this._stats.vertexBufferSubstitutions += 1;
      out.substitutedVertexBuffer = true;
      const fallbackVb = this._ensureFallbackSplashVertexBuffer24B();
      if (!fallbackVb) {
        return out;
      }

      try {
        const bound = bindVertexBufferOnPassFn(this, pass, 0, fallbackVb, 0, null);
        const expandedCount =
          isRectListDrawState(drawState) && vertexCount >= 3
            ? Math.floor(vertexCount / 3) * 6
            : vertexCount;
        const clampedCount = drawState.indexed ? vertexCount : Math.min(Math.max(expandedCount, 3), 6);
        out.ok = true;
        out.vertexBufferElided = !bound;
        out.effectiveVertexCount = clampedCount;
        out.effectiveFirstVertex = 0;
        return out;
      } catch (err) {
        this._stats.passErrors += 1;
        this._warn('Failed to bind synthetic 24B splash fallback vertex buffer', {
          error: String(err && err.message ? err.message : err),
        });
        return out;
      }
    }

    _bindNormalResources(pass, result) {
      bindNormalResourcesFn(this, pass, result);
    }

    _validateAndBindIndexBuffer(pass, indexCount, firstIndex) {
      return validateAndBindIndexBufferFn(this, pass, indexCount, firstIndex);
    }

    _acquireDrawResult(indexed, indirect, count, instanceCount, indirectOffset, reuseOverride) {
      if (this._reuseDrawResult || reuseOverride === true) {
        return resetDrawResultInPlace(
          indirect ? this._reusableIndirectResult : this._reusableDrawResult,
          indexed,
          indirect,
          count,
          instanceCount,
          indirectOffset
        );
      }
      return createDrawResultObject(indexed, indirect, count, instanceCount, indirectOffset);
    }

    // Compute, GPU-clamped indirect, mesh compute-then-draw, and multi-pass instanced delegation
    // (web/workers/draw_mesh_indirect.js)
    executeCompute(pass, computeArgs = {}) {
      if (!executeComputeFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeCompute is unavailable');
      }
      return executeComputeFn(this, pass, computeArgs);
    }

    dispatchWorkgroups(pass, workgroupCountX, workgroupCountY = 1, workgroupCountZ = 1) {
      if (executeComputeCoreFn) {
        return executeComputeCoreFn(this, pass, null, false, workgroupCountX, workgroupCountY, workgroupCountZ, null, 0);
      }
      const args = this._scratchComputeArgs;
      args.workgroupCountX = workgroupCountX;
      args.workgroupCountY = workgroupCountY;
      args.workgroupCountZ = workgroupCountZ;
      return this.executeCompute(pass, args);
    }

    dispatchWorkgroupsIndirect(pass, indirectBuffer, indirectOffset = 0) {
      if (executeComputeCoreFn) {
        return executeComputeCoreFn(this, pass, null, true, 0, 0, 0, indirectBuffer, indirectOffset);
      }
      const args = this._scratchComputeIndirectArgs;
      args.indirectBuffer = indirectBuffer;
      args.indirectOffset = indirectOffset;
      try {
        return this.executeCompute(pass, args);
      } finally {
        args.indirectBuffer = null;
      }
    }

    clampIndirectArgs(passOrEncoder, kind, indirectBuffer, indirectOffset = 0, options, out) {
      if (!clampIndirectArgsFn) {
        throw new Error('PlayGta6DrawMeshIndirect.clampIndirectArgs is unavailable');
      }
      return clampIndirectArgsFn(this, passOrEncoder, kind, indirectBuffer, indirectOffset, options, out);
    }

    executeClampedDrawIndirect(encoder, renderPass, drawArgs = {}) {
      if (!executeClampedDrawIndirectFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeClampedDrawIndirect is unavailable');
      }
      return executeClampedDrawIndirectFn(this, encoder, renderPass, drawArgs);
    }

    executeClampedDrawIndexedIndirect(encoder, renderPass, drawArgs = {}) {
      if (!executeClampedDrawIndexedIndirectFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeClampedDrawIndexedIndirect is unavailable');
      }
      return executeClampedDrawIndexedIndirectFn(this, encoder, renderPass, drawArgs);
    }

    executeClampedDispatchIndirect(encoder, computePass, computeArgs = {}) {
      if (!executeClampedDispatchIndirectFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeClampedDispatchIndirect is unavailable');
      }
      return executeClampedDispatchIndirectFn(this, encoder, computePass, computeArgs);
    }

    executeMeshComputeDraw(commandEncoder, meshSpec, out) {
      if (!executeMeshComputeDrawFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeMeshComputeDraw is unavailable');
      }
      return executeMeshComputeDrawFn(this, commandEncoder, meshSpec, out);
    }

    dispatchMeshComputeDraw(commandEncoder, meshSpec, out) {
      return this.executeMeshComputeDraw(commandEncoder, meshSpec, out);
    }

    executeMultiPassInstancedDraw(pass, spec, out) {
      if (!executeMultiPassInstancedDrawFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeMultiPassInstancedDraw is unavailable');
      }
      return executeMultiPassInstancedDrawFn(this, pass, spec, out);
    }

    /**
     * Execute a non-indexed draw (`DrawInstanced`) with automatic fallback profile routing
     * and hardened bind-group / vertex-buffer guards.
     */
    executeDraw(pass, drawArgs = {}) {
      return this._executeDrawInternal(pass, drawArgs, false);
    }

    /**
     * Execute an indexed draw (`DrawIndexedInstanced`) with automatic fallback profile routing
     * and hardened index / bind-group / vertex-buffer guards.
     */
    executeDrawIndexed(pass, drawArgs = {}) {
      return this._executeDrawInternal(pass, drawArgs, true);
    }

    /**
     * Execute an indirect non-indexed draw (`drawIndirect`) with redundant-pipeline elision
     * and indirect buffer validation.
     */
    executeDrawIndirect(pass, drawArgs = {}) {
      if (
        drawArgs &&
        drawArgs.clamp === true &&
        (drawArgs.commandEncoder || drawArgs.clampComputePass)
      ) {
        return this.executeClampedDrawIndirect(drawArgs.commandEncoder || null, pass, drawArgs);
      }
      return this._executeDrawIndirectInternal(pass, drawArgs, false);
    }

    /**
     * Execute an indirect indexed draw (`drawIndexedIndirect`) with redundant-pipeline elision
     * and index / indirect buffer validation.
     */
    executeDrawIndexedIndirect(pass, drawArgs = {}) {
      if (
        drawArgs &&
        drawArgs.clamp === true &&
        (drawArgs.commandEncoder || drawArgs.clampComputePass)
      ) {
        return this.executeClampedDrawIndexedIndirect(
          drawArgs.commandEncoder || null,
          pass,
          drawArgs
        );
      }
      return this._executeDrawIndirectInternal(pass, drawArgs, true);
    }

    /**
     * Positional convenience wrapper for `executeDraw` (zero-alloc argument path).
     */
    draw(pass, vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
      return this._executeDrawCore(
        pass,
        null,
        false,
        toNonNegativeInt(vertexCount, 0),
        toNonNegativeInt(instanceCount, 0),
        toNonNegativeInt(firstVertex, 0),
        0,
        0,
        toNonNegativeInt(firstInstance, 0)
      );
    }

    /**
     * Positional convenience wrapper for `executeDrawIndexed` (zero-alloc argument path).
     */
    drawIndexed(pass, indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
      return this._executeDrawCore(
        pass,
        null,
        true,
        toNonNegativeInt(indexCount, 0),
        toNonNegativeInt(instanceCount, 0),
        0,
        toNonNegativeInt(firstIndex, 0),
        normalizeSignedBaseVertex(baseVertex),
        toNonNegativeInt(firstInstance, 0)
      );
    }

    /**
     * Positional convenience wrapper for `executeDrawIndirect` (zero-alloc argument path).
     */
    drawIndirect(pass, indirectBuffer, indirectOffset = 0) {
      return this._executeDrawIndirectCore(
        pass,
        null,
        false,
        indirectBuffer !== undefined ? indirectBuffer : null,
        indirectOffset !== undefined ? indirectOffset : 0
      );
    }

    /**
     * Positional convenience wrapper for `executeDrawIndexedIndirect` (zero-alloc argument path).
     */
    drawIndexedIndirect(pass, indirectBuffer, indirectOffset = 0) {
      return this._executeDrawIndirectCore(
        pass,
        null,
        true,
        indirectBuffer !== undefined ? indirectBuffer : null,
        indirectOffset !== undefined ? indirectOffset : 0
      );
    }

    _executeDrawIndirectInternal(pass, drawArgs, indexed) {
      const args = drawArgs && typeof drawArgs === 'object' ? drawArgs : null;
      const indirectBuffer =
        args !== null && args.indirectBuffer !== undefined ? args.indirectBuffer : null;
      const indirectOffset =
        args !== null && args.indirectOffset !== undefined ? args.indirectOffset : 0;
      return this._executeDrawIndirectCore(pass, args, indexed, indirectBuffer, indirectOffset);
    }

    _executeDrawIndirectCore(pass, args, indexed, indirectBuffer, indirectOffset) {
      if (!executeDrawIndirectCoreFn) {
        throw new Error('PlayGta6DrawMeshIndirect.executeDrawIndirectCore is unavailable');
      }
      return executeDrawIndirectCoreFn(this, pass, args, indexed, indirectBuffer, indirectOffset);
    }

    _executeDrawInternal(pass, drawArgs, indexed) {
      const args = drawArgs && typeof drawArgs === 'object' ? drawArgs : null;
      if (args !== null && args.indirect === true) {
        return this._executeDrawIndirectInternal(pass, args, indexed);
      }
      const count =
        args === null
          ? 0
          : indexed
            ? toNonNegativeInt(args.indexCount, 0)
            : toNonNegativeInt(args.vertexCount, 0);
      const instanceCount =
        args === null
          ? 1
          : toNonNegativeInt(args.instanceCount !== undefined ? args.instanceCount : 1, 0);
      const firstVertex = args === null ? 0 : toNonNegativeInt(args.firstVertex, 0);
      const firstIndex = args === null ? 0 : toNonNegativeInt(args.firstIndex, 0);
      const baseVertex = args !== null ? normalizeSignedBaseVertex(args.baseVertex) : 0;
      const firstInstance = args === null ? 0 : toNonNegativeInt(args.firstInstance, 0);

      return this._executeDrawCore(
        pass,
        args,
        indexed,
        count,
        instanceCount,
        firstVertex,
        firstIndex,
        baseVertex,
        firstInstance
      );
    }

    _executeDrawCore(
      pass,
      args,
      indexed,
      count,
      instanceCount,
      firstVertex,
      firstIndex,
      baseVertex,
      firstInstance
    ) {
      const result = this._acquireDrawResult(
        indexed,
        false,
        count,
        instanceCount,
        0,
        args !== null ? args.reuseResult : false
      );

      if (this._destroyed) {
        this._recordSkip('executor-destroyed', false);
        result.skipped = true;
        result.reason = 'executor-destroyed';
        return result;
      }

      if (
        !pass ||
        typeof pass !== 'object' ||
        typeof pass.setPipeline !== 'function' ||
        typeof (indexed ? pass.drawIndexed : pass.draw) !== 'function'
      ) {
        this._recordSkip('invalid-render-pass', false);
        result.skipped = true;
        result.reason = 'invalid-render-pass';
        return result;
      }

      if (count <= 0 || instanceCount <= 0) {
        this._recordSkip('zero-draw-count', false);
        result.skipped = true;
        result.reason = 'zero-draw-count';
        return result;
      }

      if (
        count > U32_MAX ||
        instanceCount > U32_MAX ||
        firstVertex > U32_MAX ||
        firstIndex > U32_MAX ||
        firstInstance > U32_MAX
      ) {
        this._recordSkip('invalid-draw-range', true);
        result.skipped = true;
        result.reason = 'invalid-draw-range';
        return result;
      }

      const activePipe =
        args !== null && args.pipeline !== undefined ? args.pipeline : this._activePipeline;
      const isFallback = this._needsFallbackRoutingFast(args, activePipe);
      result.isFallback = isFallback;

      if (!isFallback) {
        const realPipeline =
          activePipe && activePipe.pipeline ? activePipe.pipeline : activePipe;

        try {
          const bound = bindPipelineOnPassFn(this, pass, realPipeline);
          result.pipelineElided = !bound;
          bindPassDynamicStateFn(this, pass, args, result);
          bindNormalResourcesFn(this, pass, result);
          if (indexed) {
            const ibStatus = validateAndBindIndexBufferFn(this, pass, count, firstIndex);
            if (ibStatus === IB_STATUS_INVALID || ibStatus === IB_STATUS_INVALID_RANGE) {
              this._recordSkip('invalid-index-buffer', ibStatus === IB_STATUS_INVALID_RANGE);
              result.skipped = true;
              result.reason = 'invalid-index-buffer';
              return result;
            }
            result.indexBufferElided = ibStatus === IB_STATUS_ELIDED;
            pass.drawIndexed(count, instanceCount, firstIndex, baseVertex, firstInstance);
            this._stats.indexedDraws += 1;
          } else {
            pass.draw(count, instanceCount, firstVertex, firstInstance);
            this._stats.nonIndexedDraws += 1;
          }
          this._stats.totalDraws += 1;
          this._stats.normalDraws += 1;
          const pipeFlags =
            activePipe && typeof activePipe === 'object' ? this._getPipelineMetaFlags(activePipe) : 0;
          this._recordExecutedDrawVisibility(args, activePipe, false, pipeFlags);
          this._recordExecutedDrawCategory(args, activePipe, count, null, pipeFlags);
          result.executed = true;
          return result;
        } catch (err) {
          clearBoundPassStateFn(this);
          this._stats.passErrors += 1;
          this._recordSkip('pass-error', false);
          this._warn('Normal draw execution failed', {
            error: String(err && err.message ? err.message : err),
          });
          result.skipped = true;
          result.reason = 'pass-error';
          return result;
        }
      }

      if (!this._enableShaderFallback && !this._shaderFallbackRouter) {
        this._recordSkip('no-pipeline', false);
        result.skipped = true;
        result.reason = 'no-pipeline';
        return result;
      }

      const drawState = populateScratchDrawStateFn(
        this,
        args,
        indexed,
        false,
        indexed ? (args !== null && args.vertexCount ? args.vertexCount : 0) : count,
        indexed ? count : 0,
        instanceCount,
        firstVertex,
        firstIndex,
        baseVertex,
        firstInstance
      );

      const resolved = this._resolveFallbackShadersInto(this._scratchResolvedFallback, drawState);
      if (!resolved) {
        this._recordSkip('shader-resolve-failed', false);
        result.skipped = true;
        result.reason = 'shader-resolve-failed';
        return result;
      }

      result.profile = resolved.selectedProfile;
      result.effectiveProfile = resolved.effectiveProfile;

      const fallbackPipeline = this._getOrCreateFallbackPipeline(resolved, drawState);
      if (!fallbackPipeline) {
        this._recordSkip('pipeline-creation-failed', false);
        result.skipped = true;
        result.reason = 'pipeline-creation-failed';
        return result;
      }

      try {
        const bound = bindPipelineOnPassFn(this, pass, fallbackPipeline);
        result.pipelineElided = !bound;
      } catch (err) {
        clearBoundPassStateFn(this);
        this._stats.passErrors += 1;
        this._recordSkip('pass-error', false);
        this._warn('pass.setPipeline failed on fallback draw', {
          profile: resolved.effectiveProfile,
          error: String(err && err.message ? err.message : err),
        });
        result.skipped = true;
        result.reason = 'pass-error';
        return result;
      }

      let effectiveCount = count;
      let effectiveFirstVertex = firstVertex;

      if (resolved.effectiveProfile === FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV) {
        const bgRes = this._bindFallbackGroupForCbv(pass, fallbackPipeline, drawState);
        result.substitutedCbv = bgRes.substitutedCbv;
        result.bindGroupCacheHit = bgRes.cacheHit;
        if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
        if (!bgRes.ok) {
          this._recordSkip('fallback-cbv-bind-failed', false);
          result.skipped = true;
          result.reason = 'fallback-cbv-bind-failed';
          return result;
        }
      } else if (resolved.effectiveProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B) {
        const bgRes = this._bindFallbackGroupForTexturedQuad(pass, fallbackPipeline, drawState);
        result.substitutedTexture = bgRes.substitutedTexture;
        result.substitutedSampler = bgRes.substitutedSampler;
        result.bindGroupCacheHit = bgRes.cacheHit;
        if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
        if (!bgRes.ok) {
          this._recordSkip('fallback-texture-bind-failed', false);
          result.skipped = true;
          result.reason = 'fallback-texture-bind-failed';
          return result;
        }

        const vbRes = this._bindFallbackVertexBuffer24B(pass, drawState, count, firstVertex);
        result.substitutedVertexBuffer = vbRes.substitutedVertexBuffer;
        if (vbRes.vertexBufferElided) result.vertexBuffersElided += 1;
        if (!vbRes.ok) {
          this._recordSkip('fallback-vb-bind-failed', false);
          result.skipped = true;
          result.reason = 'fallback-vb-bind-failed';
          return result;
        }
        effectiveCount = vbRes.effectiveVertexCount;
        effectiveFirstVertex = vbRes.effectiveFirstVertex;
      } else if (resolved.effectiveProfile === FALLBACK_PROFILE.SPLASH_RECT_24B) {
        const bgRes = this._bindFallbackGroupForSplashRect(pass, fallbackPipeline, drawState);
        result.substitutedCbv = bgRes.substitutedCbv;
        result.substitutedTexture = bgRes.substitutedTexture;
        result.substitutedSampler = bgRes.substitutedSampler;
        result.bindGroupCacheHit = bgRes.cacheHit;
        if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
        if (!bgRes.ok) {
          this._recordSkip('fallback-splash-bind-failed', false);
          result.skipped = true;
          result.reason = 'fallback-splash-bind-failed';
          return result;
        }

        const vbRes = this._bindFallbackVertexBufferSplashRect24B(
          pass,
          drawState,
          count,
          firstVertex
        );
        result.substitutedVertexBuffer = vbRes.substitutedVertexBuffer;
        if (vbRes.vertexBufferElided) result.vertexBuffersElided += 1;
        if (!vbRes.ok) {
          this._recordSkip('fallback-vb-bind-failed', false);
          result.skipped = true;
          result.reason = 'fallback-vb-bind-failed';
          return result;
        }
        effectiveCount = vbRes.effectiveVertexCount;
        effectiveFirstVertex = vbRes.effectiveFirstVertex;
      }

      try {
        bindPassDynamicStateFn(this, pass, args, result);
        if (indexed) {
          const ibStatus = validateAndBindIndexBufferFn(this, pass, effectiveCount, firstIndex);
          if (ibStatus === IB_STATUS_INVALID || ibStatus === IB_STATUS_INVALID_RANGE) {
            this._recordSkip('invalid-index-buffer', ibStatus === IB_STATUS_INVALID_RANGE);
            result.skipped = true;
            result.reason = 'invalid-index-buffer';
            return result;
          }
          result.indexBufferElided = ibStatus === IB_STATUS_ELIDED;
          pass.drawIndexed(effectiveCount, instanceCount, firstIndex, baseVertex, firstInstance);
          this._stats.indexedDraws += 1;
        } else {
          pass.draw(effectiveCount, instanceCount, effectiveFirstVertex, firstInstance);
          this._stats.nonIndexedDraws += 1;
        }
      } catch (err) {
        clearBoundPassStateFn(this);
        this._stats.passErrors += 1;
        this._recordSkip('pass-error', false);
        this._warn('Fallback draw submission failed', {
          profile: resolved.effectiveProfile,
          error: String(err && err.message ? err.message : err),
        });
        result.skipped = true;
        result.reason = 'pass-error';
        return result;
      }

      this._stats.totalDraws += 1;
      this._stats.fallbackDraws += 1;
      const countedProfile = Object.prototype.hasOwnProperty.call(
        this._stats.fallbackProfileCounts,
        resolved.selectedProfile
      )
        ? resolved.selectedProfile
        : FALLBACK_PROFILE.DEFAULT;
      this._stats.fallbackProfileCounts[countedProfile] += 1;
      const pipeFlags =
        activePipe && typeof activePipe === 'object' ? this._getPipelineMetaFlags(activePipe) : 0;
      this._recordExecutedDrawVisibility(args, activePipe, true, pipeFlags);
      this._recordExecutedDrawCategory(args, activePipe, effectiveCount, resolved.effectiveProfile, pipeFlags);

      result.executed = true;
      result.vertexCount = indexed ? 0 : effectiveCount;
      result.indexCount = indexed ? effectiveCount : 0;
      return result;
    }

    /**
     * Return a fresh JSON-serializable snapshot of draw executor telemetry,
     * including `fallbackProfileCounts`, per-kind draw counters, redundant-state elision,
     * bind-group cache metrics, UI/glyph/video draw accounting, and per-reason skip counts.
     */
    getStats() {
      const skippedByReason = {};
      const srcReasons = this._stats.skippedByReason;
      for (const k in srcReasons) {
        if (Object.prototype.hasOwnProperty.call(srcReasons, k)) {
          skippedByReason[k] = srcReasons[k];
        }
      }
      return {
        totalDraws: this._stats.totalDraws,
        totalDrawsExecuted: this._stats.totalDrawsExecuted,
        normalDraws: this._stats.normalDraws,
        fallbackDraws: this._stats.fallbackDraws,
        hasNonClearDraw: this._frameHasNonClearDraw,
        realPackDrawsThisFrame: this._frameRealPackDraws,
        fallbackDrawsThisFrame: this._frameFallbackDraws,
        drawsThisFrame: this._frameDraws,
        indexedDraws: this._stats.indexedDraws,
        nonIndexedDraws: this._stats.nonIndexedDraws,
        indirectDraws: this._stats.indirectDraws,
        skippedDraws: this._stats.skippedDraws,
        zeroCountDrawsSkipped: this._stats.zeroCountDrawsSkipped,
        skippedNoPipeline: this._stats.skippedNoPipeline,
        skippedNoPass: this._stats.skippedNoPass,
        skippedInvalidRange: this._stats.skippedInvalidRange,
        skippedInvalidIndexBuffer: this._stats.skippedInvalidIndexBuffer,
        skippedInvalidIndirectBuffer: this._stats.skippedInvalidIndirectBuffer,
        skippedBindFailed: this._stats.skippedBindFailed,
        skippedPassError: this._stats.skippedPassError,
        skippedDestroyed: this._stats.skippedDestroyed,
        skippedByReason,
        redundantPipelineSkips: this._stats.redundantPipelineSkips,
        redundantBindGroupSkips: this._stats.redundantBindGroupSkips,
        redundantVertexBufferSkips: this._stats.redundantVertexBufferSkips,
        redundantIndexBufferSkips: this._stats.redundantIndexBufferSkips,
        elidedPipelineSets: this._stats.elidedPipelineSets,
        elidedBindGroupSets: this._stats.elidedBindGroupSets,
        elidedVertexBufferSets: this._stats.elidedVertexBufferSets,
        elidedIndexBufferSets: this._stats.elidedIndexBufferSets,
        elidedViewportSets: this._stats.elidedViewportSets,
        elidedScissorSets: this._stats.elidedScissorSets,
        elidedViewportScissorSets: this._stats.elidedViewportScissorSets,
        elidedBlendConstantSets: this._stats.elidedBlendConstantSets,
        elidedStencilReferenceSets: this._stats.elidedStencilReferenceSets,
        totalElidedStateCalls: this._stats.totalElidedStateCalls,
        redundantStateCallsSkipped: this._stats.totalElidedStateCalls,
        stateElisionHitRate: this._computeStateElisionHitRate(),
        bindGroupCacheHits: this._stats.bindGroupCacheHits,
        bindGroupCacheMisses: this._stats.bindGroupCacheMisses,
        bindGroupCacheCreates: this._stats.bindGroupCacheCreates,
        bindGroupCacheEvictions: this._stats.bindGroupCacheEvictions,
        bindGroupCacheInvalidations: this._stats.bindGroupCacheInvalidations,
        bindGroupCacheStaleRejects: this._stats.bindGroupCacheStaleRejects,
        bindGroupCacheSize: this._bindGroupCache !== null ? this._bindGroupCache.size : 0,
        textureViewCacheHits: this._stats.textureViewCacheHits,
        textureViewCacheMisses: this._stats.textureViewCacheMisses,
        textureViewCacheEvictions: this._stats.textureViewCacheEvictions,
        computeDispatches: this._stats.computeDispatches,
        skippedComputeDispatches: this._stats.skippedComputeDispatches,
        alphaBlendedDraws: this._stats.alphaBlendedDraws,
        uiQuadDraws: this._stats.uiQuadDraws,
        fontGlyphDraws: this._stats.fontGlyphDraws,
        videoDraws: this._stats.videoDraws,
        fallbackProfileCounts: {
          [FALLBACK_PROFILE.DEFAULT]: this._stats.fallbackProfileCounts[FALLBACK_PROFILE.DEFAULT],
          [FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV]:
            this._stats.fallbackProfileCounts[FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV],
          [FALLBACK_PROFILE.TEXTURED_QUAD_24B]:
            this._stats.fallbackProfileCounts[FALLBACK_PROFILE.TEXTURED_QUAD_24B],
          [FALLBACK_PROFILE.SPLASH_RECT_24B]:
            this._stats.fallbackProfileCounts[FALLBACK_PROFILE.SPLASH_RECT_24B],
        },
        fallbackPipelineCacheHits: this._stats.fallbackPipelineCacheHits,
        fallbackPipelineCacheMisses: this._stats.fallbackPipelineCacheMisses,
        bindGroupGuards: this._stats.bindGroupGuards,
        invalidCbvSubstitutions: this._stats.invalidCbvSubstitutions,
        invalidTextureSubstitutions: this._stats.invalidTextureSubstitutions,
        invalidSamplerSubstitutions: this._stats.invalidSamplerSubstitutions,
        skippedBindGroupBindings: this._stats.skippedBindGroupBindings,
        invalidVertexBufferGuards: this._stats.invalidVertexBufferGuards,
        vertexBufferSubstitutions: this._stats.vertexBufferSubstitutions,
        skippedVertexBufferBindings: this._stats.skippedVertexBufferBindings,
        pipelineErrors: this._stats.pipelineErrors,
        bindGroupErrors: this._stats.bindGroupErrors,
        passErrors: this._stats.passErrors,
        legacyRouterFallbacks: this._stats.legacyRouterFallbacks,
        clampedIndirectDraws: this._stats.clampedIndirectDraws,
        clampedIndirectDispatches: this._stats.clampedIndirectDispatches,
        indirectClampPasses: this._stats.indirectClampPasses,
        indirectFirstInstanceClamped: this._stats.indirectFirstInstanceClamped,
        meshComputeDraws: this._stats.meshComputeDraws,
        meshIndirectComputeDraws: this._stats.meshIndirectComputeDraws,
        meshZeroCountElided: this._stats.meshZeroCountElided,
        multiPassInstancedDraws: this._stats.multiPassInstancedDraws,
        multiPassInstancedSubDraws: this._stats.multiPassInstancedSubDraws,
        viewDimDummySubstitutions: this._viewDimGuardTracker.viewDimDummySubstitutions,
        viewDimCoercions: this._viewDimGuardTracker.viewDimCoercions,
        sampleTypeDummySubstitutions: this._viewDimGuardTracker.sampleTypeDummySubstitutions,
        viewDimUnfixableKinds: (() => {
          const out = {};
          this._viewDimGuardTracker.viewDimUnfixableKinds.forEach((v, k) => {
            out[k] = v;
          });
          return out;
        })(),
      };
    }

    /**
     * Reset all draw and fallback telemetry counters.
     */
    resetStats() {
      this._stats = createZeroedStats();
      this._totalStateCalls = 0;
      this._viewDimGuardTracker.viewDimDummySubstitutions = 0;
      this._viewDimGuardTracker.viewDimCoercions = 0;
      this._viewDimGuardTracker.sampleTypeDummySubstitutions = 0;
      this._viewDimGuardTracker.viewDimUnfixableKinds.clear();
      if (this._dummyViewCache !== null && typeof this._dummyViewCache.resetStats === 'function') {
        this._dummyViewCache.resetStats();
      }
      if (
        this._ownsBindGroupCache &&
        this._bindGroupCache !== null &&
        typeof this._bindGroupCache.resetStats === 'function'
      ) {
        this._bindGroupCache.resetStats();
      }
      this.beginFrame();
    }

    _destroySyntheticResources() {
      destroyResourceSafe(this._fallbackCbvBuffer);
      destroyResourceSafe(this._fallbackTexture);
      destroyResourceSafe(this._fallbackVertexBuffer24B);
      destroyResourceSafe(this._fallbackSplashVertexBuffer24B);
      if (this._dummyViewCache !== null) {
        this._dummyViewCache.clear();
      }
      this._fallbackCbvBuffer = null;
      this._fallbackTexture = null;
      this._fallbackTextureView = null;
      this._lastResolvedTextureSubstituted = false;
      this._lastResolvedTextureSource = null;
      this._fallbackSampler = null;
      this._fallbackVertexBuffer24B = null;
      this._fallbackSplashVertexBuffer24B = null;
    }

    /**
     * Release synthetic GPU resources and clear caches.
     */
    destroy() {
      this._destroyed = true;
      this._destroySyntheticResources();
      if (this._dummyViewCache !== null) {
        this._dummyViewCache.destroy();
        this._dummyViewCache = null;
      }
      if (this._ownsIndirectClampExecutor && this._indirectClampExecutor) {
        try {
          this._indirectClampExecutor.destroy();
        } catch (_err) {
          // Ignore cleanup errors on already-lost devices.
        }
        this._indirectClampExecutor = null;
        this._ownsIndirectClampExecutor = false;
      }
      this._fallbackPipelineCache.clear();
      this._clearFallbackPipelineFastCache();
      this._fallbackShaderModuleCache.clear();
      if (this._bindGroupCache !== null) {
        if (this._ownsBindGroupCache && typeof this._bindGroupCache.destroy === 'function') {
          this._bindGroupCache.destroy();
        } else if (typeof this._bindGroupCache.clear === 'function') {
          this._bindGroupCache.clear();
        }
      }
      this._wgslHashCache.clear();
      this._textureViewCache = new WeakMap();
      this._bindGroupLayoutCache = new WeakMap();
      this.resetState();
    }
  }

  DrawExecutor.selectFallbackShaderProfile = selectFallbackShaderProfile;
  DrawExecutor.expandRectListVertices24B = expandRectListVertices24B;

  const exportedApi = Object.freeze({
    FALLBACK_PROFILE,
    TEXTURED_QUAD_VERTEX_STRIDE,
    FRAME1_CBV_MIN_BYTES,
    FALLBACK_VERTEX_LAYOUT_24B,
    FRAME1_SPLASH_VERTEX_LAYOUT_24B,
    expandRectListVertices24B,
    selectFallbackShaderProfile,
    DrawExecutor,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6DrawExecutor = exportedApi;
  } else if (root) {
    root.PlayGta6DrawExecutor = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
