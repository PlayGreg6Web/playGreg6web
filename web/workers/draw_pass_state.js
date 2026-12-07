'use strict';

// Per-pass WebGPU state-diff tracker, fixed-slot parallel arrays & bitmasks,
// dynamic-offset range equality/copy helpers, pipeline-switch conservative resets,
// dynamic state (viewport/scissor/blend/stencil) normalization & elision, normal
// resource binding, and staged/bound pass state snapshots extracted from
// web/workers/draw_executor.js (Wave-14 Track 2 / Issue #2353).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6DrawPassState) and Node.js CommonJS (module.exports).

(function (root) {
  const FALLBACK_PROFILE_DEFAULT = 'default';
  const FALLBACK_PROFILE_FULLSCREEN_TRIANGLE_CBV = 'fullscreen_triangle_cbv';
  const FALLBACK_PROFILE_TEXTURED_QUAD_24B = 'textured_quad_24b';
  const FALLBACK_PROFILE_SPLASH_RECT_24B = 'splash_rect_24b';

  const VERTEX_OFFSET_ALIGNMENT = 4;

  // Fixed-slot fast paths covering full per-pass WebGPU slot ranges (0..15 VBs, 0..7 BGs)
  // enabling O(1) bitmask dirty tracking and zero-allocation hot draw execution (W282 / #2279).
  const MAX_FAST_VB_SLOTS = 16;
  const MAX_FAST_BG_SLOTS = 8;
  const MAX_FAST_DYN_OFFSETS = 8;
  const EMPTY_UINT32_ARRAY = new Uint32Array(0);

  // Integer status codes for zero-allocation index buffer validation & pass binding.
  const IB_STATUS_INVALID = 0;
  const IB_STATUS_INVALID_RANGE = 1;
  const IB_STATUS_EMITTED = 2;
  const IB_STATUS_ELIDED = 3;

  // Status codes for zero-allocation pass state binding helpers.
  const BIND_STATUS_UNSUPPORTED = -1;
  const BIND_STATUS_ELIDED = 0;
  const BIND_STATUS_EMITTED = 1;

  const PASSTHROUGH_DRAW_STATE_KEYS = Object.freeze([
    'hasBoundCbv',
    'hasCbv',
    'cbvCount',
    'cbv',
    'cbvBuffer',
    'uniformBuffer',
    'hasBoundTexture',
    'hasTexture',
    'hasSampledTexture',
    'hasBoundSampledTexture',
    'hasBoundSrv',
    'textureCount',
    'srvCount',
    'texture',
    'textureView',
    'srv',
    'hasBoundSampler',
    'hasSampler',
    'samplerCount',
    'sampler',
    'vertexShaderHash',
    'fragmentShaderHash',
    'vertexShader',
    'fragmentShader',
    'topology',
    'isRectList',
    'format',
    'sampleCount',
    'depthStencilFormat',
    'isFallback',
    'usesFallbackShaders',
  ]);

  // WebGPU GPUBufferUsage bitmasks with headless/Node fallbacks.
  const BUFFER_USAGE = Object.freeze({
    COPY_DST:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
        ? GPUBufferUsage.COPY_DST
        : 0x0008,
    INDEX:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.INDEX === 'number'
        ? GPUBufferUsage.INDEX
        : 0x0010,
    VERTEX:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.VERTEX === 'number'
        ? GPUBufferUsage.VERTEX
        : 0x0020,
    UNIFORM:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.UNIFORM === 'number'
        ? GPUBufferUsage.UNIFORM
        : 0x0040,
    INDIRECT:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.INDIRECT === 'number'
        ? GPUBufferUsage.INDIRECT
        : 0x0100,
  });

  function isNativeWebGpuPass(pass) {
    return (
      (typeof GPURenderPassEncoder !== 'undefined' && pass instanceof GPURenderPassEncoder) ||
      (typeof GPUComputePassEncoder !== 'undefined' && pass instanceof GPUComputePassEncoder)
    );
  }

  function isRenderPassObject(value, methodName) {
    return (
      value !== null &&
      typeof value === 'object' &&
      typeof value[methodName] === 'function'
    );
  }

  function isValidGpuBuffer(buffer, requiredUsage) {
    if (!buffer || typeof buffer !== 'object') {
      return false;
    }
    if (buffer.destroyed === true) {
      return false;
    }
    if (
      typeof requiredUsage === 'number' &&
      requiredUsage !== 0 &&
      typeof buffer.usage === 'number' &&
      (buffer.usage & requiredUsage) === 0
    ) {
      return false;
    }
    return true;
  }

  function isValidVertexBufferParts(buffer, offset, size, stride, requiredBytes, expectedStride) {
    if (!isValidGpuBuffer(buffer, BUFFER_USAGE.VERTEX)) {
      return false;
    }
    const normOffset = offset !== undefined && offset !== null ? offset : 0;
    if (
      !Number.isSafeInteger(normOffset) ||
      normOffset < 0 ||
      normOffset % VERTEX_OFFSET_ALIGNMENT !== 0
    ) {
      return false;
    }
    if (
      expectedStride !== undefined &&
      expectedStride !== null &&
      stride !== undefined &&
      stride !== null
    ) {
      if (!Number.isFinite(stride) || stride <= 0 || stride !== expectedStride) {
        return false;
      }
    }
    const hasExplicitSize = size !== undefined && size !== null;
    if (hasExplicitSize) {
      if (!Number.isSafeInteger(size) || size <= 0) {
        return false;
      }
      if (!Number.isSafeInteger(normOffset + size)) {
        return false;
      }
      if (requiredBytes > 0 && size < requiredBytes) {
        return false;
      }
    }
    const hasRawBufSize = buffer.size !== undefined && buffer.size !== null;
    if (hasRawBufSize) {
      if (
        typeof buffer.size !== 'number' ||
        !Number.isSafeInteger(buffer.size) ||
        buffer.size <= 0
      ) {
        return false;
      }
      const bufSize = buffer.size;
      if (normOffset >= bufSize) {
        return false;
      }
      const explicitSize = hasExplicitSize ? size : bufSize - normOffset;
      if (explicitSize <= 0 || normOffset + explicitSize > bufSize) {
        return false;
      }
      if (requiredBytes > 0 && explicitSize < requiredBytes) {
        return false;
      }
    }
    return true;
  }

  function isValidVertexBufferBinding(entry, requiredBytes, expectedStride) {
    if (!entry) {
      return false;
    }
    const buffer = entry.buffer !== undefined ? entry.buffer : entry;
    return isValidVertexBufferParts(
      buffer,
      entry.offset,
      entry.size,
      entry.stride,
      requiredBytes,
      expectedStride
    );
  }

  function dynamicOffsetsRangeEqual(boundRecord, nextOffsets, start, explicitLen) {
    const nextHas = nextOffsets !== null && nextOffsets !== undefined;
    if (boundRecord.hasDynamicOffsets !== nextHas) {
      return false;
    }
    if (!nextHas) {
      return true;
    }
    const nextLen = explicitLen >= 0 ? explicitLen : nextOffsets.length;
    if (boundRecord.dynamicOffsetsLength !== nextLen) {
      return false;
    }
    const prev = boundRecord.dynamicOffsetsSnapshot;
    for (let i = 0; i < nextLen; i += 1) {
      if (prev[i] !== nextOffsets[start + i]) {
        return false;
      }
    }
    return true;
  }

  function copyDynamicOffsetsRangeInto(boundRecord, nextOffsets, start, explicitLen) {
    const nextHas = nextOffsets !== null && nextOffsets !== undefined;
    boundRecord.hasDynamicOffsets = nextHas;
    if (!nextHas) {
      boundRecord.dynamicOffsetsLength = 0;
      return;
    }
    const len = explicitLen >= 0 ? explicitLen : nextOffsets.length;
    boundRecord.dynamicOffsetsLength = len;
    if (len === 0) {
      return;
    }
    let snap = boundRecord.dynamicOffsetsSnapshot;
    if (!snap || snap.length < len) {
      snap = new Float64Array(len);
      boundRecord.dynamicOffsetsSnapshot = snap;
    }
    for (let i = 0; i < len; i += 1) {
      snap[i] = nextOffsets[start + i];
    }
  }

  function normalizeViewportArgsInto(out, xOrDesc, y, width, height, minDepth, maxDepth) {
    let vx;
    let vy;
    let vw;
    let vh;
    let vMin;
    let vMax;
    if (xOrDesc && typeof xOrDesc === 'object') {
      vx = xOrDesc.x;
      vy = xOrDesc.y;
      vw = xOrDesc.width;
      vh = xOrDesc.height;
      vMin = xOrDesc.minDepth !== undefined ? xOrDesc.minDepth : 0;
      vMax = xOrDesc.maxDepth !== undefined ? xOrDesc.maxDepth : 1;
    } else {
      vx = xOrDesc;
      vy = y;
      vw = width;
      vh = height;
      vMin = minDepth !== undefined ? minDepth : 0;
      vMax = maxDepth !== undefined ? maxDepth : 1;
    }
    if (
      typeof vx !== 'number' ||
      !Number.isFinite(vx) ||
      typeof vy !== 'number' ||
      !Number.isFinite(vy) ||
      typeof vw !== 'number' ||
      !Number.isFinite(vw) ||
      vw < 0 ||
      typeof vh !== 'number' ||
      !Number.isFinite(vh) ||
      vh < 0 ||
      typeof vMin !== 'number' ||
      !Number.isFinite(vMin) ||
      vMin < 0 ||
      vMin > 1 ||
      typeof vMax !== 'number' ||
      !Number.isFinite(vMax) ||
      vMax < 0 ||
      vMax > 1 ||
      vMin > vMax
    ) {
      return false;
    }
    out.x = vx;
    out.y = vy;
    out.width = vw;
    out.height = vh;
    out.minDepth = vMin;
    out.maxDepth = vMax;
    return true;
  }

  function normalizeScissorRectArgsInto(out, xOrDesc, y, width, height) {
    let sx;
    let sy;
    let sw;
    let sh;
    if (xOrDesc && typeof xOrDesc === 'object') {
      sx = xOrDesc.x;
      sy = xOrDesc.y;
      sw = xOrDesc.width;
      sh = xOrDesc.height;
    } else {
      sx = xOrDesc;
      sy = y;
      sw = width;
      sh = height;
    }
    if (
      !Number.isInteger(sx) ||
      sx < 0 ||
      !Number.isInteger(sy) ||
      sy < 0 ||
      !Number.isInteger(sw) ||
      sw < 0 ||
      !Number.isInteger(sh) ||
      sh < 0
    ) {
      return false;
    }
    out.x = sx;
    out.y = sy;
    out.width = sw;
    out.height = sh;
    return true;
  }

  function normalizeBlendConstantArgsInto(out, colorOrR, g, b, a) {
    let cr;
    let cg;
    let cb;
    let ca;
    if (Array.isArray(colorOrR) || ArrayBuffer.isView(colorOrR)) {
      if (colorOrR.length < 4) {
        return false;
      }
      cr = colorOrR[0];
      cg = colorOrR[1];
      cb = colorOrR[2];
      ca = colorOrR[3];
    } else if (colorOrR && typeof colorOrR === 'object') {
      cr = colorOrR.r;
      cg = colorOrR.g;
      cb = colorOrR.b;
      ca = colorOrR.a;
    } else {
      cr = colorOrR;
      cg = g;
      cb = b;
      ca = a;
    }
    if (
      typeof cr !== 'number' ||
      !Number.isFinite(cr) ||
      typeof cg !== 'number' ||
      !Number.isFinite(cg) ||
      typeof cb !== 'number' ||
      !Number.isFinite(cb) ||
      typeof ca !== 'number' ||
      !Number.isFinite(ca)
    ) {
      return false;
    }
    out.r = cr;
    out.g = cg;
    out.b = cb;
    out.a = ca;
    return true;
  }

  function normalizeStencilReference(reference) {
    if (!Number.isInteger(reference) || reference < 0 || reference > 0xffffffff) {
      return null;
    }
    return reference;
  }

  function createDrawResultObject(indexed, indirect, count, instanceCount, indirectOffset) {
    if (indirect) {
      return {
        executed: false,
        skipped: false,
        reason: null,
        isFallback: false,
        profile: null,
        effectiveProfile: null,
        indexed,
        indirect: true,
        indirectOffset,
        pipelineElided: false,
        bindGroupsElided: 0,
        vertexBuffersElided: 0,
        indexBufferElided: false,
        viewportElided: false,
        scissorElided: false,
        blendConstantElided: false,
        stencilReferenceElided: false,
        bindGroupCacheHit: false,
        vertexCount: 0,
        indexCount: 0,
        instanceCount: 0,
        substitutedCbv: false,
        substitutedTexture: false,
        substitutedSampler: false,
        substitutedVertexBuffer: false,
      };
    }
    return {
      executed: false,
      skipped: false,
      reason: null,
      isFallback: false,
      profile: null,
      effectiveProfile: null,
      indexed,
      indirect: false,
      pipelineElided: false,
      bindGroupsElided: 0,
      vertexBuffersElided: 0,
      indexBufferElided: false,
      viewportElided: false,
      scissorElided: false,
      blendConstantElided: false,
      stencilReferenceElided: false,
      bindGroupCacheHit: false,
      vertexCount: indexed ? 0 : count,
      indexCount: indexed ? count : 0,
      instanceCount,
      substitutedCbv: false,
      substitutedTexture: false,
      substitutedSampler: false,
      substitutedVertexBuffer: false,
    };
  }

  function resetDrawResultInPlace(out, indexed, indirect, count, instanceCount, indirectOffset) {
    out.executed = false;
    out.skipped = false;
    out.reason = null;
    out.isFallback = false;
    out.profile = null;
    out.effectiveProfile = null;
    out.indexed = indexed;
    out.indirect = indirect;
    if (indirect) {
      out.indirectOffset = indirectOffset;
    }
    out.pipelineElided = false;
    out.bindGroupsElided = 0;
    out.vertexBuffersElided = 0;
    out.indexBufferElided = false;
    out.viewportElided = false;
    out.scissorElided = false;
    out.blendConstantElided = false;
    out.stencilReferenceElided = false;
    out.bindGroupCacheHit = false;
    out.vertexCount = indirect || indexed ? 0 : count;
    out.indexCount = indirect || !indexed ? 0 : count;
    out.instanceCount = indirect ? 0 : instanceCount;
    out.substitutedCbv = false;
    out.substitutedTexture = false;
    out.substitutedSampler = false;
    out.substitutedVertexBuffer = false;
    return out;
  }

  function createZeroedStats() {
    return {
      totalDraws: 0,
      totalDrawsExecuted: 0,
      normalDraws: 0,
      fallbackDraws: 0,
      indexedDraws: 0,
      nonIndexedDraws: 0,
      indirectDraws: 0,
      skippedDraws: 0,
      zeroCountDrawsSkipped: 0,
      skippedNoPipeline: 0,
      skippedNoPass: 0,
      skippedInvalidRange: 0,
      skippedInvalidIndexBuffer: 0,
      skippedInvalidIndirectBuffer: 0,
      skippedBindFailed: 0,
      skippedPassError: 0,
      skippedDestroyed: 0,
      skippedByReason: {},
      redundantPipelineSkips: 0,
      redundantBindGroupSkips: 0,
      redundantVertexBufferSkips: 0,
      redundantIndexBufferSkips: 0,
      elidedPipelineSets: 0,
      elidedBindGroupSets: 0,
      elidedVertexBufferSets: 0,
      elidedIndexBufferSets: 0,
      elidedViewportSets: 0,
      elidedScissorSets: 0,
      elidedViewportScissorSets: 0,
      elidedBlendConstantSets: 0,
      elidedStencilReferenceSets: 0,
      totalElidedStateCalls: 0,
      redundantStateCallsSkipped: 0,
      bindGroupCacheHits: 0,
      bindGroupCacheMisses: 0,
      bindGroupCacheCreates: 0,
      bindGroupCacheEvictions: 0,
      bindGroupCacheInvalidations: 0,
      bindGroupCacheStaleRejects: 0,
      textureViewCacheHits: 0,
      textureViewCacheMisses: 0,
      textureViewCacheEvictions: 0,
      computeDispatches: 0,
      skippedComputeDispatches: 0,
      alphaBlendedDraws: 0,
      uiQuadDraws: 0,
      fontGlyphDraws: 0,
      videoDraws: 0,
      fallbackProfileCounts: {
        [FALLBACK_PROFILE_DEFAULT]: 0,
        [FALLBACK_PROFILE_FULLSCREEN_TRIANGLE_CBV]: 0,
        [FALLBACK_PROFILE_TEXTURED_QUAD_24B]: 0,
        [FALLBACK_PROFILE_SPLASH_RECT_24B]: 0,
      },
      fallbackPipelineCacheHits: 0,
      fallbackPipelineCacheMisses: 0,
      bindGroupGuards: 0,
      invalidCbvSubstitutions: 0,
      invalidTextureSubstitutions: 0,
      invalidSamplerSubstitutions: 0,
      skippedBindGroupBindings: 0,
      invalidVertexBufferGuards: 0,
      vertexBufferSubstitutions: 0,
      skippedVertexBufferBindings: 0,
      pipelineErrors: 0,
      bindGroupErrors: 0,
      passErrors: 0,
      legacyRouterFallbacks: 0,
      clampedIndirectDraws: 0,
      clampedIndirectDispatches: 0,
      indirectClampPasses: 0,
      indirectFirstInstanceClamped: 0,
      meshComputeDraws: 0,
      meshIndirectComputeDraws: 0,
      meshZeroCountElided: 0,
      multiPassInstancedDraws: 0,
      multiPassInstancedSubDraws: 0,
    };
  }

  function computeStateElisionHitRate(totalElidedStateCalls, totalStateCalls) {
    if (!(totalStateCalls > 0)) {
      return 0;
    }
    const raw = totalElidedStateCalls / totalStateCalls;
    if (!Number.isFinite(raw) || raw <= 0) {
      return 0;
    }
    return raw >= 1 ? 1 : raw;
  }

  /**
   * Initialize all fixed-slot parallel arrays, dirty/bound bitmasks, staged & bound
   * pass state slots, auxiliary resource maps, and reusable draw-state scratch structs
   * directly on `target` (e.g. a `DrawExecutor` or `DrawPassState` instance) for O(1)
   * zero-allocation hot draw execution.
   */
  function initPassStateFields(target) {
    target._activePipeline = null;
    target._activeComputePipeline = null;
    target._boundPass = null;
    target._boundPassIsNative = false;
    target._boundPassHas5ArgSetBg = false;
    target._boundPipeline = null;

    // Fast bind-group slots 0..7 + lazy overflow Map for slots >= 8.
    target._stagedBgMask = 0;
    target._stagedBgRaw = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._stagedBgGroups = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._stagedBgMeta = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._stagedBgHasDyn = new Uint8Array(MAX_FAST_BG_SLOTS);
    target._stagedBgDynSource = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._stagedBgDynStart = new Int32Array(MAX_FAST_BG_SLOTS);
    target._stagedBgDynLength = new Int32Array(MAX_FAST_BG_SLOTS);
    target._stagedBgOverflow = null;

    target._boundBgMask = 0;
    target._dirtyBgMask = 0;
    target._boundBgGroups = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._boundBgHasDyn = new Uint8Array(MAX_FAST_BG_SLOTS);
    target._boundBgDynLen = new Int32Array(MAX_FAST_BG_SLOTS);
    target._boundBgDynOffsets = new Float64Array(MAX_FAST_BG_SLOTS * MAX_FAST_DYN_OFFSETS);
    target._boundBgDynOverflow = new Array(MAX_FAST_BG_SLOTS).fill(null);
    target._boundBgOverflow = null;

    // Fast vertex-buffer slots 0..15 + lazy overflow Map for slots >= 16.
    target._stagedVbMask = 0;
    target._stagedVbBuffers = new Array(MAX_FAST_VB_SLOTS).fill(null);
    target._stagedVbOffsets = new Float64Array(MAX_FAST_VB_SLOTS);
    target._stagedVbSizes = new Array(MAX_FAST_VB_SLOTS).fill(null);
    target._stagedVbStrides = new Array(MAX_FAST_VB_SLOTS).fill(null);
    target._stagedVbOverflow = null;

    target._boundVbMask = 0;
    target._dirtyVbMask = 0;
    target._boundVbBuffers = new Array(MAX_FAST_VB_SLOTS).fill(null);
    target._boundVbOffsets = new Float64Array(MAX_FAST_VB_SLOTS);
    target._boundVbSizes = new Array(MAX_FAST_VB_SLOTS).fill(null);
    target._boundVbOverflow = null;

    // Preallocated staged & bound index-buffer / dynamic-state slots (zero per-call allocation).
    target._hasStagedIb = false;
    target._stagedIbBuffer = null;
    target._stagedIbFormat = 'uint16';
    target._stagedIbOffset = 0;
    target._stagedIbSize = null;
    target._hasBoundIb = false;
    target._dirtyIb = false;
    target._boundIbBuffer = null;
    target._boundIbFormat = null;
    target._boundIbOffset = 0;
    target._boundIbSize = null;

    target._hasStagedViewport = false;
    target._stagedViewport = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
    target._hasBoundViewport = false;
    target._boundViewportData = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
    target._tmpViewport = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };

    target._hasStagedScissor = false;
    target._stagedScissor = { x: 0, y: 0, width: 0, height: 0 };
    target._hasBoundScissor = false;
    target._boundScissorData = { x: 0, y: 0, width: 0, height: 0 };
    target._tmpScissor = { x: 0, y: 0, width: 0, height: 0 };

    target._hasStagedBlendConstant = false;
    target._stagedBlendConstant = { r: 0, g: 0, b: 0, a: 1 };
    target._hasBoundBlendConstant = false;
    target._boundBlendConstantData = { r: 0, g: 0, b: 0, a: 1 };
    target._tmpBlendConstant = { r: 0, g: 0, b: 0, a: 1 };
    target._emitBlendConstant = { r: 0, g: 0, b: 0, a: 1 };

    target._stencilReference = null;
    target._boundStencilReference = null;

    // Fallback auxiliary resource maps.
    target._cbvs = new Map();
    target._textures = new Map();
    target._samplers = new Map();

    // Reusable draw result & internal hot-path scratch structs.
    target._reusableDrawResult = createDrawResultObject(false, false, 0, 1, 0);
    target._reusableIndirectResult = createDrawResultObject(false, true, 0, 0, 0);

    target._scratchDrawVbs = [];
    target._scratchDrawVbPool = [];
    target._scratchDrawBgs = [];
    target._scratchDrawBgPool = [];
    target._scratchDrawCbvs = [];
    target._scratchDrawTextures = [];
    target._scratchDrawSamplers = [];
    target._scratchDrawHasPassthrough = false;
    const scratchState = {
      vertexCount: 0,
      indexCount: 0,
      instanceCount: 1,
      firstVertex: 0,
      firstIndex: 0,
      baseVertex: 0,
      firstInstance: 0,
      indexed: false,
      indirect: false,
      pipeline: null,
      vertexStride: null,
      vertexBuffers: target._scratchDrawVbs,
      vertexBufferLayouts: null,
      bindGroups: target._scratchDrawBgs,
      cbvs: target._scratchDrawCbvs,
      textures: target._scratchDrawTextures,
      samplers: target._scratchDrawSamplers,
      viewport: null,
      scissorRect: null,
      blendConstant: null,
      stencilReference: null,
    };
    for (let i = 0; i < PASSTHROUGH_DRAW_STATE_KEYS.length; i += 1) {
      scratchState[PASSTHROUGH_DRAW_STATE_KEYS[i]] = undefined;
    }
    target._scratchDrawState = scratchState;
  }

  function clearBoundBindGroups(exec) {
    let bgMask = exec._boundBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      exec._boundBgGroups[slot] = null;
      exec._boundBgHasDyn[slot] = 0;
      exec._boundBgDynLen[slot] = 0;
    }
    exec._boundBgMask = 0;
    exec._dirtyBgMask = exec._stagedBgMask;
    if (exec._boundBgOverflow !== null && exec._boundBgOverflow.size > 0) {
      exec._boundBgOverflow.clear();
    }
  }

  function clearBoundVertexBuffers(exec) {
    let vbMask = exec._boundVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      exec._boundVbBuffers[slot] = null;
      exec._boundVbOffsets[slot] = 0;
      exec._boundVbSizes[slot] = null;
    }
    exec._boundVbMask = 0;
    exec._dirtyVbMask = exec._stagedVbMask;
    if (exec._boundVbOverflow !== null && exec._boundVbOverflow.size > 0) {
      exec._boundVbOverflow.clear();
    }
  }

  function clearBoundPassState(exec) {
    exec._boundPass = null;
    exec._boundPassIsNative = false;
    exec._boundPassHas5ArgSetBg = false;
    exec._boundPipeline = null;
    clearBoundBindGroups(exec);
    clearBoundVertexBuffers(exec);
    exec._hasBoundIb = false;
    exec._boundIbBuffer = null;
    exec._boundIbFormat = null;
    exec._boundIbOffset = 0;
    exec._boundIbSize = null;
    exec._dirtyIb = exec._hasStagedIb;
    exec._hasBoundViewport = false;
    exec._hasBoundScissor = false;
    exec._hasBoundBlendConstant = false;
    exec._boundStencilReference = null;
  }

  function syncPassTracking(exec, pass) {
    if (exec._boundPass !== pass) {
      clearBoundPassState(exec);
      exec._boundPass = pass;
      const isNative = isNativeWebGpuPass(pass);
      exec._boundPassIsNative = isNative;
      exec._boundPassHas5ArgSetBg =
        isNative ||
        Boolean(pass && typeof pass.setBindGroup === 'function' && pass.setBindGroup.length >= 5);
    }
  }

  function invalidateBoundBufferSlot(exec, buffer) {
    let vbMask = exec._boundVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      if (exec._boundVbBuffers[slot] === buffer) {
        exec._boundVbMask &= ~bit;
        exec._boundVbBuffers[slot] = null;
        exec._boundVbOffsets[slot] = 0;
        exec._boundVbSizes[slot] = null;
        if ((exec._stagedVbMask & bit) !== 0) {
          exec._dirtyVbMask |= bit;
        }
      }
    }
    if (exec._boundVbOverflow !== null && exec._boundVbOverflow.size > 0) {
      for (const [slot, rec] of exec._boundVbOverflow.entries()) {
        if (rec && rec.buffer === buffer) {
          exec._boundVbOverflow.delete(slot);
        }
      }
    }
    if (exec._hasBoundIb && exec._boundIbBuffer === buffer) {
      exec._hasBoundIb = false;
      exec._boundIbBuffer = null;
      exec._boundIbFormat = null;
      exec._boundIbOffset = 0;
      exec._boundIbSize = null;
      exec._dirtyIb = exec._hasStagedIb;
    }
  }

  function invalidateBoundBindGroup(exec, bindGroup) {
    if (!bindGroup) {
      return;
    }
    let bgMask = exec._boundBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      if (exec._boundBgGroups[slot] === bindGroup) {
        exec._boundBgMask &= ~bit;
        exec._boundBgGroups[slot] = null;
        exec._boundBgHasDyn[slot] = 0;
        exec._boundBgDynLen[slot] = 0;
        if ((exec._stagedBgMask & bit) !== 0) {
          exec._dirtyBgMask |= bit;
        }
      }
    }
    if (exec._boundBgOverflow !== null && exec._boundBgOverflow.size > 0) {
      for (const [groupIndex, rec] of exec._boundBgOverflow.entries()) {
        if (rec && rec.bindGroup === bindGroup) {
          exec._boundBgOverflow.delete(groupIndex);
        }
      }
    }
  }

  function bindGroupRefsResource(bg, resource) {
    if (bg === resource) {
      return true;
    }
    if (!bg || typeof bg !== 'object') {
      return false;
    }
    if (bg.cbvBuffer === resource || bg.textureView === resource || bg.sampler === resource) {
      return true;
    }
    const entries = Array.isArray(bg.entries)
      ? bg.entries
      : bg.desc && Array.isArray(bg.desc.entries)
        ? bg.desc.entries
        : null;
    if (entries !== null) {
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || typeof e !== 'object') continue;
        const r = e.resource;
        if (r === resource) return true;
        if (
          r &&
          typeof r === 'object' &&
          (r.buffer === resource ||
            r.texture === resource ||
            r.textureView === resource ||
            r.sampler === resource)
        ) {
          return true;
        }
      }
    }
    return false;
  }

  function invalidateBoundBindGroupsByResource(exec, resource) {
    if (!resource) {
      return;
    }
    let bgMask = exec._boundBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      const bg = exec._boundBgGroups[slot];
      if (!exec._isBindGroupLive(bg) || bindGroupRefsResource(bg, resource)) {
        exec._boundBgMask &= ~bit;
        exec._boundBgGroups[slot] = null;
        exec._boundBgHasDyn[slot] = 0;
        exec._boundBgDynLen[slot] = 0;
        if ((exec._stagedBgMask & bit) !== 0) {
          exec._dirtyBgMask |= bit;
        }
      }
    }
    if (exec._boundBgOverflow !== null && exec._boundBgOverflow.size > 0) {
      for (const [groupIndex, rec] of exec._boundBgOverflow.entries()) {
        const bg = rec ? rec.bindGroup : null;
        if (!exec._isBindGroupLive(bg) || bindGroupRefsResource(bg, resource)) {
          exec._boundBgOverflow.delete(groupIndex);
        }
      }
    }
  }

  function invalidateBoundPipeline(exec, pipeline) {
    if (!pipeline || exec._boundPipeline === null) {
      return;
    }
    if (
      exec._boundPipeline === pipeline ||
      (typeof pipeline === 'object' && pipeline.pipeline && exec._boundPipeline === pipeline.pipeline)
    ) {
      exec._boundPipeline = null;
      clearBoundBindGroups(exec);
    }
  }

  function clearScratchDrawRefs(exec) {
    if (exec._scratchDrawVbs) exec._scratchDrawVbs.length = 0;
    const vbPool = exec._scratchDrawVbPool;
    if (vbPool) {
      for (let i = 0; i < vbPool.length; i += 1) {
        const rec = vbPool[i];
        if (rec) rec.buffer = null;
      }
    }
    if (exec._scratchDrawBgs) exec._scratchDrawBgs.length = 0;
    const bgPool = exec._scratchDrawBgPool;
    if (bgPool) {
      for (let i = 0; i < bgPool.length; i += 1) {
        const rec = bgPool[i];
        if (rec) {
          rec.bindGroup = null;
          rec.dynamicOffsets = null;
          rec.entries = null;
          rec.cbvBuffer = null;
          rec.textureView = null;
          rec.sampler = null;
        }
      }
    }
    if (exec._scratchDrawCbvs) exec._scratchDrawCbvs.length = 0;
    if (exec._scratchDrawTextures) exec._scratchDrawTextures.length = 0;
    if (exec._scratchDrawSamplers) exec._scratchDrawSamplers.length = 0;
    const st = exec._scratchDrawState;
    if (st) {
      st.pipeline = null;
      st.vertexBufferLayouts = null;
      st.viewport = null;
      st.scissorRect = null;
      st.blendConstant = null;
      st.stencilReference = null;
      if (exec._scratchDrawHasPassthrough) {
        for (let i = 0; i < PASSTHROUGH_DRAW_STATE_KEYS.length; i += 1) {
          st[PASSTHROUGH_DRAW_STATE_KEYS[i]] = undefined;
        }
        exec._scratchDrawHasPassthrough = false;
      }
    }
  }

  function resetState(exec) {
    exec._activePipeline = null;
    exec._activeComputePipeline = null;

    let vbMask = exec._stagedVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      exec._stagedVbBuffers[slot] = null;
      exec._stagedVbOffsets[slot] = 0;
      exec._stagedVbSizes[slot] = null;
      exec._stagedVbStrides[slot] = null;
    }
    exec._stagedVbMask = 0;
    if (exec._stagedVbOverflow !== null && exec._stagedVbOverflow.size > 0) {
      exec._stagedVbOverflow.clear();
    }

    let bgMask = exec._stagedBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      exec._stagedBgRaw[slot] = null;
      exec._stagedBgGroups[slot] = null;
      exec._stagedBgMeta[slot] = null;
      exec._stagedBgHasDyn[slot] = 0;
      exec._stagedBgDynSource[slot] = null;
      exec._stagedBgDynStart[slot] = 0;
      exec._stagedBgDynLength[slot] = -1;
    }
    exec._stagedBgMask = 0;
    if (exec._stagedBgOverflow !== null && exec._stagedBgOverflow.size > 0) {
      exec._stagedBgOverflow.clear();
    }

    exec._hasStagedIb = false;
    exec._stagedIbBuffer = null;
    exec._stagedIbFormat = 'uint16';
    exec._stagedIbOffset = 0;
    exec._stagedIbSize = null;
    exec._dirtyIb = false;

    clearBoundPassState(exec);
    for (let i = 0; i < MAX_FAST_BG_SLOTS; i += 1) {
      exec._boundBgDynOverflow[i] = null;
    }
    clearScratchDrawRefs(exec);
    exec._cbvs.clear();
    exec._textures.clear();
    exec._samplers.clear();
    exec._hasStagedViewport = false;
    exec._hasStagedScissor = false;
    exec._hasStagedBlendConstant = false;
    exec._stencilReference = null;
  }

  function fastDynamicOffsetsEqual(exec, slot, hasDyn, src, start, explicitLen) {
    if (exec._boundBgHasDyn[slot] !== hasDyn) {
      return false;
    }
    if (hasDyn === 0) {
      return true;
    }
    const len = explicitLen >= 0 ? explicitLen : src.length;
    if (exec._boundBgDynLen[slot] !== len) {
      return false;
    }
    if (len === 0) {
      return true;
    }
    if (len <= MAX_FAST_DYN_OFFSETS) {
      const snap = exec._boundBgDynOffsets;
      const base = slot * MAX_FAST_DYN_OFFSETS;
      for (let i = 0; i < len; i += 1) {
        if (snap[base + i] !== src[start + i]) {
          return false;
        }
      }
      return true;
    }
    const overflow = exec._boundBgDynOverflow[slot];
    if (!overflow || overflow.length < len) {
      return false;
    }
    for (let i = 0; i < len; i += 1) {
      if (overflow[i] !== src[start + i]) {
        return false;
      }
    }
    return true;
  }

  function copyFastDynamicOffsets(exec, slot, hasDyn, src, start, explicitLen) {
    exec._boundBgHasDyn[slot] = hasDyn;
    if (hasDyn === 0) {
      exec._boundBgDynLen[slot] = 0;
      return;
    }
    const len = explicitLen >= 0 ? explicitLen : src.length;
    exec._boundBgDynLen[slot] = len;
    if (len === 0) {
      return;
    }
    if (len <= MAX_FAST_DYN_OFFSETS) {
      const snap = exec._boundBgDynOffsets;
      const base = slot * MAX_FAST_DYN_OFFSETS;
      for (let i = 0; i < len; i += 1) {
        snap[base + i] = src[start + i];
      }
      return;
    }
    let overflow = exec._boundBgDynOverflow[slot];
    if (!overflow || overflow.length < len) {
      overflow = new Float64Array(len);
      exec._boundBgDynOverflow[slot] = overflow;
    }
    for (let i = 0; i < len; i += 1) {
      overflow[i] = src[start + i];
    }
  }

  function bindPipelineOnPass(exec, pass, gpuPipeline) {
    syncPassTracking(exec, pass);
    if (
      exec._elideRedundantPipelines &&
      exec._boundPipeline === gpuPipeline &&
      gpuPipeline !== null &&
      gpuPipeline !== undefined &&
      gpuPipeline.destroyed !== true
    ) {
      exec._stats.redundantPipelineSkips += 1;
      exec._stats.elidedPipelineSets += 1;
      exec._stats.totalElidedStateCalls += 1;
      exec._totalStateCalls += 1;
      return false;
    }
    const prevPipeline = exec._boundPipeline;
    pass.setPipeline(gpuPipeline);
    exec._boundPipeline = gpuPipeline;
    if (prevPipeline !== null && prevPipeline !== gpuPipeline) {
      // Switching pipelines can invalidate bound bind-group slots when pipeline layouts
      // are incompatible. Conservatively reset tracked bind groups so a required
      // pass.setBindGroup() is never omitted.
      clearBoundBindGroups(exec);
    }
    exec._totalStateCalls += 1;
    return true;
  }

  function syncFastBgDirtyBit(exec, slot, bit, bindGroup, hasDyn, src, start, explicitLen) {
    if ((exec._stagedBgMask & bit) === 0) {
      return;
    }
    if (
      exec._stagedBgGroups[slot] === bindGroup &&
      exec._stagedBgHasDyn[slot] === hasDyn &&
      (hasDyn === 0 ||
        (src === exec._stagedBgDynSource[slot] &&
          start === exec._stagedBgDynStart[slot] &&
          explicitLen === exec._stagedBgDynLength[slot]) ||
        fastDynamicOffsetsEqual(
          exec,
          slot,
          1,
          exec._stagedBgDynSource[slot],
          exec._stagedBgDynStart[slot],
          exec._stagedBgDynLength[slot]
        ))
    ) {
      exec._dirtyBgMask &= ~bit;
    } else {
      exec._dirtyBgMask |= bit;
    }
  }

  function bindFastBindGroupOnPassSynced(
    exec,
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
    if (
      exec._elideRedundantBindGroups &&
      (exec._boundBgMask & bit) !== 0 &&
      exec._boundBgGroups[slot] === bindGroup &&
      (skipLiveCheck === true || exec._isBindGroupLive(bindGroup)) &&
      fastDynamicOffsetsEqual(exec, slot, hasDyn, src, start, explicitLen)
    ) {
      syncFastBgDirtyBit(exec, slot, bit, bindGroup, hasDyn, src, start, explicitLen);
      return false;
    }
    if (hasDyn === 1) {
      const len = explicitLen >= 0 ? explicitLen : src.length;
      if (len === 0) {
        pass.setBindGroup(slot, bindGroup, EMPTY_UINT32_ARRAY);
      } else if (start === 0 && len === src.length) {
        pass.setBindGroup(slot, bindGroup, src);
      } else if (src instanceof Uint32Array && exec._boundPassHas5ArgSetBg) {
        pass.setBindGroup(slot, bindGroup, src, start, len);
      } else {
        const slice =
          typeof src.subarray === 'function'
            ? src.subarray(start, start + len)
            : Array.prototype.slice.call(src, start, start + len);
        pass.setBindGroup(slot, bindGroup, slice);
      }
    } else {
      pass.setBindGroup(slot, bindGroup);
    }
    exec._totalStateCalls += 1;
    exec._boundBgMask |= bit;
    exec._boundBgGroups[slot] = bindGroup;
    copyFastDynamicOffsets(exec, slot, hasDyn, src, start, explicitLen);
    syncFastBgDirtyBit(exec, slot, bit, bindGroup, hasDyn, src, start, explicitLen);
    return true;
  }

  function bindBindGroupOnPass(
    exec,
    pass,
    groupIndex,
    bindGroup,
    dynamicOffsets,
    dynStart = 0,
    dynLen = -1,
    skipLiveCheck = false
  ) {
    syncPassTracking(exec, pass);
    const hasDyn = dynamicOffsets !== null && dynamicOffsets !== undefined ? 1 : 0;
    if (groupIndex >= 0 && groupIndex < MAX_FAST_BG_SLOTS) {
      const bit = 1 << groupIndex;
      const bound = bindFastBindGroupOnPassSynced(
        exec,
        pass,
        groupIndex,
        bit,
        bindGroup,
        hasDyn,
        hasDyn === 1 ? dynamicOffsets : null,
        dynStart,
        dynLen,
        skipLiveCheck
      );
      if (!bound) {
        exec._stats.redundantBindGroupSkips += 1;
        exec._stats.elidedBindGroupSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
      }
      return bound;
    }

    const offsets = hasDyn === 1 ? dynamicOffsets : null;
    if (exec._elideRedundantBindGroups && exec._boundBgOverflow !== null) {
      const bound = exec._boundBgOverflow.get(groupIndex);
      if (
        bound &&
        bound.bindGroup === bindGroup &&
        (skipLiveCheck === true || exec._isBindGroupLive(bindGroup)) &&
        dynamicOffsetsRangeEqual(bound, offsets, dynStart, dynLen)
      ) {
        exec._stats.redundantBindGroupSkips += 1;
        exec._stats.elidedBindGroupSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
        return false;
      }
    }
    if (offsets !== null) {
      const len = dynLen >= 0 ? dynLen : offsets.length;
      if (len === 0) {
        pass.setBindGroup(groupIndex, bindGroup, EMPTY_UINT32_ARRAY);
      } else if (dynStart === 0 && len === offsets.length) {
        pass.setBindGroup(groupIndex, bindGroup, offsets);
      } else if (offsets instanceof Uint32Array && exec._boundPassHas5ArgSetBg) {
        pass.setBindGroup(groupIndex, bindGroup, offsets, dynStart, len);
      } else {
        const slice =
          typeof offsets.subarray === 'function'
            ? offsets.subarray(dynStart, dynStart + len)
            : Array.prototype.slice.call(offsets, dynStart, dynStart + len);
        pass.setBindGroup(groupIndex, bindGroup, slice);
      }
    } else {
      pass.setBindGroup(groupIndex, bindGroup);
    }
    exec._totalStateCalls += 1;
    if (exec._boundBgOverflow === null) {
      exec._boundBgOverflow = new Map();
    }
    let record = exec._boundBgOverflow.get(groupIndex);
    if (!record) {
      record = {
        bindGroup,
        hasDynamicOffsets: false,
        dynamicOffsetsLength: 0,
        dynamicOffsetsSnapshot: null,
      };
      exec._boundBgOverflow.set(groupIndex, record);
    } else {
      record.bindGroup = bindGroup;
    }
    copyDynamicOffsetsRangeInto(record, offsets, dynStart, dynLen);
    return true;
  }

  function syncFastVbDirtyBit(exec, slot, bit, buffer, normOffset, normSize) {
    if ((exec._stagedVbMask & bit) === 0) {
      return;
    }
    if (
      exec._stagedVbBuffers[slot] === buffer &&
      exec._stagedVbOffsets[slot] === normOffset &&
      exec._stagedVbSizes[slot] === normSize
    ) {
      exec._dirtyVbMask &= ~bit;
    } else {
      exec._dirtyVbMask |= bit;
    }
  }

  function bindFastVertexBufferOnPassSynced(exec, pass, slot, bit, buffer, offset, size) {
    const normOffset = offset || 0;
    const hasSize = size !== undefined && size !== null;
    const normSize = hasSize ? size : null;
    if (
      exec._elideRedundantVertexBuffers &&
      (exec._boundVbMask & bit) !== 0 &&
      buffer !== null &&
      buffer !== undefined &&
      buffer.destroyed !== true &&
      exec._boundVbBuffers[slot] === buffer &&
      exec._boundVbOffsets[slot] === normOffset &&
      exec._boundVbSizes[slot] === normSize
    ) {
      syncFastVbDirtyBit(exec, slot, bit, buffer, normOffset, normSize);
      return false;
    }
    if (hasSize) {
      pass.setVertexBuffer(slot, buffer, normOffset, size);
    } else {
      pass.setVertexBuffer(slot, buffer, normOffset);
    }
    exec._totalStateCalls += 1;
    exec._boundVbMask |= bit;
    exec._boundVbBuffers[slot] = buffer;
    exec._boundVbOffsets[slot] = normOffset;
    exec._boundVbSizes[slot] = normSize;
    syncFastVbDirtyBit(exec, slot, bit, buffer, normOffset, normSize);
    return true;
  }

  function bindVertexBufferOnPass(exec, pass, slot, buffer, offset, size) {
    syncPassTracking(exec, pass);
    if (slot >= 0 && slot < MAX_FAST_VB_SLOTS) {
      const bit = 1 << slot;
      const bound = bindFastVertexBufferOnPassSynced(exec, pass, slot, bit, buffer, offset, size);
      if (!bound) {
        exec._stats.redundantVertexBufferSkips += 1;
        exec._stats.elidedVertexBufferSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
      }
      return bound;
    }

    const normOffset = offset || 0;
    const hasSize = size !== undefined && size !== null;
    const normSize = hasSize ? size : null;
    if (
      exec._elideRedundantVertexBuffers &&
      exec._boundVbOverflow !== null &&
      buffer !== null &&
      buffer !== undefined &&
      buffer.destroyed !== true
    ) {
      const bound = exec._boundVbOverflow.get(slot);
      if (
        bound &&
        bound.buffer === buffer &&
        bound.offset === normOffset &&
        bound.size === normSize
      ) {
        exec._stats.redundantVertexBufferSkips += 1;
        exec._stats.elidedVertexBufferSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
        return false;
      }
    }
    if (hasSize) {
      pass.setVertexBuffer(slot, buffer, normOffset, size);
    } else {
      pass.setVertexBuffer(slot, buffer, normOffset);
    }
    exec._totalStateCalls += 1;
    if (exec._boundVbOverflow === null) {
      exec._boundVbOverflow = new Map();
    }
    let record = exec._boundVbOverflow.get(slot);
    if (!record) {
      record = { buffer, offset: normOffset, size: normSize };
      exec._boundVbOverflow.set(slot, record);
    } else {
      record.buffer = buffer;
      record.offset = normOffset;
      record.size = normSize;
    }
    return true;
  }

  function syncIbDirtyFlag(exec, buffer, indexFormat, normOffset, normSize) {
    if (!exec._hasStagedIb) {
      exec._dirtyIb = false;
      return;
    }
    const stagedOffset =
      exec._stagedIbOffset === undefined || exec._stagedIbOffset === null
        ? 0
        : exec._stagedIbOffset;
    const stagedSize =
      exec._stagedIbSize !== undefined && exec._stagedIbSize !== null
        ? exec._stagedIbSize
        : null;
    exec._dirtyIb = !(
      exec._stagedIbBuffer === buffer &&
      exec._stagedIbFormat === indexFormat &&
      stagedOffset === normOffset &&
      stagedSize === normSize
    );
  }

  function bindIndexBufferOnPass(exec, pass, buffer, indexFormat, offset, size) {
    syncPassTracking(exec, pass);
    const normOffset = offset || 0;
    const hasSize = size !== undefined && size !== null;
    const normSize = hasSize ? size : null;
    if (
      exec._elideRedundantIndexBuffers &&
      exec._hasBoundIb &&
      exec._boundIbBuffer === buffer &&
      exec._boundIbFormat === indexFormat &&
      exec._boundIbOffset === normOffset &&
      exec._boundIbSize === normSize &&
      buffer !== null &&
      buffer !== undefined &&
      buffer.destroyed !== true
    ) {
      syncIbDirtyFlag(exec, buffer, indexFormat, normOffset, normSize);
      exec._stats.redundantIndexBufferSkips += 1;
      exec._stats.elidedIndexBufferSets += 1;
      exec._stats.totalElidedStateCalls += 1;
      exec._totalStateCalls += 1;
      return false;
    }
    if (hasSize) {
      pass.setIndexBuffer(buffer, indexFormat, normOffset, size);
    } else {
      pass.setIndexBuffer(buffer, indexFormat, normOffset);
    }
    exec._totalStateCalls += 1;
    exec._hasBoundIb = true;
    exec._boundIbBuffer = buffer;
    exec._boundIbFormat = indexFormat;
    exec._boundIbOffset = normOffset;
    exec._boundIbSize = normSize;
    syncIbDirtyFlag(exec, buffer, indexFormat, normOffset, normSize);
    return true;
  }

  function bindViewportOnPass(exec, pass, vp) {
    syncPassTracking(exec, pass);
    if (typeof pass.setViewport !== 'function') {
      return BIND_STATUS_UNSUPPORTED;
    }
    if (exec._elideRedundantViewportScissor && exec._hasBoundViewport) {
      const bound = exec._boundViewportData;
      if (
        Object.is(bound.x, vp.x) &&
        Object.is(bound.y, vp.y) &&
        Object.is(bound.width, vp.width) &&
        Object.is(bound.height, vp.height) &&
        Object.is(bound.minDepth, vp.minDepth) &&
        Object.is(bound.maxDepth, vp.maxDepth)
      ) {
        exec._stats.elidedViewportSets += 1;
        exec._stats.elidedViewportScissorSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
        return BIND_STATUS_ELIDED;
      }
    }
    pass.setViewport(vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth);
    exec._totalStateCalls += 1;
    const bound = exec._boundViewportData;
    bound.x = vp.x;
    bound.y = vp.y;
    bound.width = vp.width;
    bound.height = vp.height;
    bound.minDepth = vp.minDepth;
    bound.maxDepth = vp.maxDepth;
    exec._hasBoundViewport = true;
    return BIND_STATUS_EMITTED;
  }

  function bindScissorRectOnPass(exec, pass, sc) {
    syncPassTracking(exec, pass);
    if (typeof pass.setScissorRect !== 'function') {
      return BIND_STATUS_UNSUPPORTED;
    }
    if (exec._elideRedundantViewportScissor && exec._hasBoundScissor) {
      const bound = exec._boundScissorData;
      if (
        Object.is(bound.x, sc.x) &&
        Object.is(bound.y, sc.y) &&
        Object.is(bound.width, sc.width) &&
        Object.is(bound.height, sc.height)
      ) {
        exec._stats.elidedScissorSets += 1;
        exec._stats.elidedViewportScissorSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
        return BIND_STATUS_ELIDED;
      }
    }
    pass.setScissorRect(sc.x, sc.y, sc.width, sc.height);
    exec._totalStateCalls += 1;
    const bound = exec._boundScissorData;
    bound.x = sc.x;
    bound.y = sc.y;
    bound.width = sc.width;
    bound.height = sc.height;
    exec._hasBoundScissor = true;
    return BIND_STATUS_EMITTED;
  }

  function bindBlendConstantOnPass(exec, pass, bc) {
    syncPassTracking(exec, pass);
    if (typeof pass.setBlendConstant !== 'function') {
      return BIND_STATUS_UNSUPPORTED;
    }
    if (exec._elideRedundantBlendStencil && exec._hasBoundBlendConstant) {
      const bound = exec._boundBlendConstantData;
      if (
        Object.is(bound.r, bc.r) &&
        Object.is(bound.g, bc.g) &&
        Object.is(bound.b, bc.b) &&
        Object.is(bound.a, bc.a)
      ) {
        exec._stats.elidedBlendConstantSets += 1;
        exec._stats.totalElidedStateCalls += 1;
        exec._totalStateCalls += 1;
        return BIND_STATUS_ELIDED;
      }
    }
    if (exec._boundPassIsNative) {
      const emit = exec._emitBlendConstant;
      emit.r = bc.r;
      emit.g = bc.g;
      emit.b = bc.b;
      emit.a = bc.a;
      pass.setBlendConstant(emit);
    } else {
      pass.setBlendConstant({ r: bc.r, g: bc.g, b: bc.b, a: bc.a });
    }
    exec._totalStateCalls += 1;
    const bound = exec._boundBlendConstantData;
    bound.r = bc.r;
    bound.g = bc.g;
    bound.b = bc.b;
    bound.a = bc.a;
    exec._hasBoundBlendConstant = true;
    return BIND_STATUS_EMITTED;
  }

  function bindStencilReferenceOnPass(exec, pass, ref) {
    syncPassTracking(exec, pass);
    if (typeof pass.setStencilReference !== 'function') {
      return BIND_STATUS_UNSUPPORTED;
    }
    if (exec._elideRedundantBlendStencil && Object.is(exec._boundStencilReference, ref)) {
      exec._stats.elidedStencilReferenceSets += 1;
      exec._stats.totalElidedStateCalls += 1;
      exec._totalStateCalls += 1;
      return BIND_STATUS_ELIDED;
    }
    pass.setStencilReference(ref);
    exec._boundStencilReference = ref;
    exec._totalStateCalls += 1;
    return BIND_STATUS_EMITTED;
  }

  function bindPassDynamicState(exec, pass, args, result) {
    if (args === null) {
      if (exec._hasStagedViewport) {
        if (bindViewportOnPass(exec, pass, exec._stagedViewport) === BIND_STATUS_ELIDED) {
          result.viewportElided = true;
        }
      }
      if (exec._hasStagedScissor) {
        if (bindScissorRectOnPass(exec, pass, exec._stagedScissor) === BIND_STATUS_ELIDED) {
          result.scissorElided = true;
        }
      }
      if (exec._hasStagedBlendConstant) {
        if (bindBlendConstantOnPass(exec, pass, exec._stagedBlendConstant) === BIND_STATUS_ELIDED) {
          result.blendConstantElided = true;
        }
      }
      if (exec._stencilReference !== null) {
        if (bindStencilReferenceOnPass(exec, pass, exec._stencilReference) === BIND_STATUS_ELIDED) {
          result.stencilReferenceElided = true;
        }
      }
      return;
    }

    if (args.viewport !== undefined) {
      if (
        args.viewport !== null &&
        normalizeViewportArgsInto(exec._tmpViewport, args.viewport)
      ) {
        if (bindViewportOnPass(exec, pass, exec._tmpViewport) === BIND_STATUS_ELIDED) {
          result.viewportElided = true;
        }
      }
    } else if (exec._hasStagedViewport) {
      if (bindViewportOnPass(exec, pass, exec._stagedViewport) === BIND_STATUS_ELIDED) {
        result.viewportElided = true;
      }
    }

    const rawScissor =
      args.scissorRect !== undefined
        ? args.scissorRect
        : args.scissor !== undefined
          ? args.scissor
          : undefined;
    if (rawScissor !== undefined) {
      if (rawScissor !== null && normalizeScissorRectArgsInto(exec._tmpScissor, rawScissor)) {
        if (bindScissorRectOnPass(exec, pass, exec._tmpScissor) === BIND_STATUS_ELIDED) {
          result.scissorElided = true;
        }
      }
    } else if (exec._hasStagedScissor) {
      if (bindScissorRectOnPass(exec, pass, exec._stagedScissor) === BIND_STATUS_ELIDED) {
        result.scissorElided = true;
      }
    }

    if (args.blendConstant !== undefined) {
      if (
        args.blendConstant !== null &&
        normalizeBlendConstantArgsInto(exec._tmpBlendConstant, args.blendConstant)
      ) {
        if (bindBlendConstantOnPass(exec, pass, exec._tmpBlendConstant) === BIND_STATUS_ELIDED) {
          result.blendConstantElided = true;
        }
      }
    } else if (exec._hasStagedBlendConstant) {
      if (bindBlendConstantOnPass(exec, pass, exec._stagedBlendConstant) === BIND_STATUS_ELIDED) {
        result.blendConstantElided = true;
      }
    }

    const sr =
      args.stencilReference !== undefined
        ? args.stencilReference === null
          ? null
          : normalizeStencilReference(args.stencilReference)
        : exec._stencilReference;
    if (sr !== null) {
      if (bindStencilReferenceOnPass(exec, pass, sr) === BIND_STATUS_ELIDED) {
        result.stencilReferenceElided = true;
      }
    }
  }

  function setVertexBuffer(exec, slot, buffer, offsetOrOptions, size) {
    if (!Number.isInteger(slot) || slot < 0) {
      exec._stats.invalidVertexBufferGuards += 1;
      exec._stats.skippedVertexBufferBindings += 1;
      return false;
    }
    if (slot < MAX_FAST_VB_SLOTS) {
      const bit = 1 << slot;
      if (buffer === null || buffer === undefined) {
        exec._stagedVbMask &= ~bit;
        exec._dirtyVbMask &= ~bit;
        exec._boundVbMask &= ~bit;
        exec._stagedVbBuffers[slot] = null;
        exec._stagedVbOffsets[slot] = 0;
        exec._stagedVbSizes[slot] = null;
        exec._stagedVbStrides[slot] = null;
        exec._boundVbBuffers[slot] = null;
        exec._boundVbOffsets[slot] = 0;
        exec._boundVbSizes[slot] = null;
        return true;
      }
      let offset = 0;
      let explicitSize = size !== undefined ? size : null;
      let stride = null;

      if (typeof offsetOrOptions === 'number') {
        offset = offsetOrOptions;
      } else if (typeof offsetOrOptions === 'object' && offsetOrOptions !== null) {
        offset = offsetOrOptions.offset !== undefined ? offsetOrOptions.offset : 0;
        if (offsetOrOptions.size !== undefined) {
          explicitSize = offsetOrOptions.size;
        }
        if (offsetOrOptions.stride !== undefined) {
          stride = offsetOrOptions.stride;
        } else if (offsetOrOptions.arrayStride !== undefined) {
          stride = offsetOrOptions.arrayStride;
        }
      }

      if (stride === null && typeof buffer === 'object') {
        if (typeof buffer.stride === 'number') {
          stride = buffer.stride;
        } else if (typeof buffer.arrayStride === 'number') {
          stride = buffer.arrayStride;
        }
      }

      const storedOffset = typeof offset === 'number' ? offset : NaN;
      const normOffset = storedOffset || 0;
      const normSize = explicitSize !== undefined && explicitSize !== null ? explicitSize : null;
      exec._stagedVbBuffers[slot] = buffer;
      exec._stagedVbOffsets[slot] = storedOffset;
      exec._stagedVbSizes[slot] = explicitSize;
      exec._stagedVbStrides[slot] = stride;
      exec._stagedVbMask |= bit;

      if (
        (exec._boundVbMask & bit) !== 0 &&
        exec._boundVbBuffers[slot] === buffer &&
        exec._boundVbOffsets[slot] === normOffset &&
        exec._boundVbSizes[slot] === normSize &&
        Number.isInteger(storedOffset) &&
        storedOffset >= 0 &&
        (storedOffset <= 0x7fffffff
          ? (storedOffset & 3) === 0
          : storedOffset % VERTEX_OFFSET_ALIGNMENT === 0)
      ) {
        exec._dirtyVbMask &= ~bit;
      } else {
        exec._dirtyVbMask |= bit;
      }
      return true;
    }

    if (buffer === null || buffer === undefined) {
      if (exec._stagedVbOverflow !== null) {
        exec._stagedVbOverflow.delete(slot);
      }
      if (exec._boundVbOverflow !== null) {
        exec._boundVbOverflow.delete(slot);
      }
      return true;
    }
    let offset = 0;
    let explicitSize = size !== undefined ? size : null;
    let stride = null;

    if (typeof offsetOrOptions === 'object' && offsetOrOptions !== null) {
      offset = offsetOrOptions.offset !== undefined ? offsetOrOptions.offset : 0;
      if (offsetOrOptions.size !== undefined) {
        explicitSize = offsetOrOptions.size;
      }
      if (offsetOrOptions.stride !== undefined) {
        stride = offsetOrOptions.stride;
      } else if (offsetOrOptions.arrayStride !== undefined) {
        stride = offsetOrOptions.arrayStride;
      }
    } else if (typeof offsetOrOptions === 'number') {
      offset = offsetOrOptions;
    }

    if (stride === null && typeof buffer === 'object') {
      if (typeof buffer.stride === 'number') {
        stride = buffer.stride;
      } else if (typeof buffer.arrayStride === 'number') {
        stride = buffer.arrayStride;
      }
    }

    if (exec._stagedVbOverflow === null) {
      exec._stagedVbOverflow = new Map();
    }
    let vbRec = exec._stagedVbOverflow.get(slot);
    if (!vbRec) {
      vbRec = {
        slot,
        buffer,
        offset,
        size: explicitSize,
        stride,
      };
      exec._stagedVbOverflow.set(slot, vbRec);
    } else {
      vbRec.slot = slot;
      vbRec.buffer = buffer;
      vbRec.offset = offset;
      vbRec.size = explicitSize;
      vbRec.stride = stride;
    }
    return true;
  }

  function setIndexBuffer(exec, buffer, indexFormat = 'uint16', offset = 0, size = null) {
    if (buffer === null || buffer === undefined) {
      exec._hasStagedIb = false;
      exec._stagedIbBuffer = null;
      exec._stagedIbFormat = 'uint16';
      exec._stagedIbOffset = 0;
      exec._stagedIbSize = null;
      exec._hasBoundIb = false;
      exec._boundIbBuffer = null;
      exec._boundIbFormat = null;
      exec._boundIbOffset = 0;
      exec._boundIbSize = null;
      exec._dirtyIb = false;
      return true;
    }
    exec._hasStagedIb = true;
    exec._stagedIbBuffer = buffer;
    exec._stagedIbFormat = indexFormat;
    exec._stagedIbOffset = offset;
    exec._stagedIbSize = size;
    const rawOffset = offset === undefined || offset === null ? 0 : offset;
    const normSize = size !== undefined && size !== null ? size : null;
    exec._dirtyIb = !(
      exec._hasBoundIb &&
      exec._boundIbBuffer === buffer &&
      exec._boundIbFormat === indexFormat &&
      Number.isSafeInteger(rawOffset) &&
      rawOffset >= 0 &&
      exec._boundIbOffset === rawOffset &&
      (normSize === null || (Number.isSafeInteger(normSize) && normSize >= 0)) &&
      exec._boundIbSize === normSize
    );
    return true;
  }

  function setBindGroup(
    exec,
    groupIndex,
    bindGroup,
    dynamicOffsetsOrMeta,
    dynamicOffsetsDataStart,
    dynamicOffsetsDataLength
  ) {
    if (!Number.isInteger(groupIndex) || groupIndex < 0) {
      exec._stats.bindGroupGuards += 1;
      exec._stats.skippedBindGroupBindings += 1;
      return false;
    }
    if (groupIndex < MAX_FAST_BG_SLOTS) {
      const bit = 1 << groupIndex;
      if (bindGroup === null || bindGroup === undefined) {
        exec._stagedBgMask &= ~bit;
        exec._dirtyBgMask &= ~bit;
        exec._boundBgMask &= ~bit;
        exec._stagedBgRaw[groupIndex] = null;
        exec._stagedBgGroups[groupIndex] = null;
        exec._stagedBgMeta[groupIndex] = null;
        exec._stagedBgHasDyn[groupIndex] = 0;
        exec._stagedBgDynSource[groupIndex] = null;
        exec._stagedBgDynStart[groupIndex] = 0;
        exec._stagedBgDynLength[groupIndex] = -1;
        exec._boundBgGroups[groupIndex] = null;
        exec._boundBgHasDyn[groupIndex] = 0;
        exec._boundBgDynLen[groupIndex] = 0;
        return true;
      }

      let hasDyn = 0;
      let dynSrc = null;
      let dynStart = 0;
      let dynLen = -1;
      let meta = null;

      if (dynamicOffsetsOrMeta !== undefined && dynamicOffsetsOrMeta !== null) {
        if (Array.isArray(dynamicOffsetsOrMeta) || ArrayBuffer.isView(dynamicOffsetsOrMeta)) {
          hasDyn = 1;
          dynSrc = dynamicOffsetsOrMeta;
          if (
            ArrayBuffer.isView(dynamicOffsetsOrMeta) &&
            typeof dynamicOffsetsDataStart === 'number' &&
            Number.isInteger(dynamicOffsetsDataStart) &&
            dynamicOffsetsDataStart >= 0
          ) {
            const srcLen = dynamicOffsetsOrMeta.length;
            const clampedStart =
              dynamicOffsetsDataStart > srcLen ? srcLen : dynamicOffsetsDataStart;
            const rawEnd =
              typeof dynamicOffsetsDataLength === 'number' &&
              Number.isInteger(dynamicOffsetsDataLength) &&
              dynamicOffsetsDataLength >= 0
                ? clampedStart + dynamicOffsetsDataLength
                : srcLen;
            const clampedEnd = rawEnd > srcLen ? srcLen : rawEnd;
            dynStart = clampedStart;
            dynLen = clampedEnd - clampedStart;
          }
        } else if (typeof dynamicOffsetsOrMeta === 'object') {
          meta = dynamicOffsetsOrMeta;
          if (
            Array.isArray(dynamicOffsetsOrMeta.dynamicOffsets) ||
            ArrayBuffer.isView(dynamicOffsetsOrMeta.dynamicOffsets)
          ) {
            hasDyn = 1;
            dynSrc = dynamicOffsetsOrMeta.dynamicOffsets;
          }
        }
      }

      const actualBg = bindGroup.bindGroup !== undefined ? bindGroup.bindGroup : bindGroup;
      exec._stagedBgRaw[groupIndex] = bindGroup;
      exec._stagedBgGroups[groupIndex] = actualBg;
      exec._stagedBgMeta[groupIndex] = meta;
      exec._stagedBgHasDyn[groupIndex] = hasDyn;
      exec._stagedBgDynSource[groupIndex] = dynSrc;
      exec._stagedBgDynStart[groupIndex] = dynStart;
      exec._stagedBgDynLength[groupIndex] = dynLen;
      exec._stagedBgMask |= bit;

      if (
        (exec._boundBgMask & bit) !== 0 &&
        exec._boundBgGroups[groupIndex] === actualBg &&
        fastDynamicOffsetsEqual(exec, groupIndex, hasDyn, dynSrc, dynStart, dynLen)
      ) {
        exec._dirtyBgMask &= ~bit;
      } else {
        exec._dirtyBgMask |= bit;
      }
      return true;
    }

    if (bindGroup === null || bindGroup === undefined) {
      if (exec._stagedBgOverflow !== null) {
        exec._stagedBgOverflow.delete(groupIndex);
      }
      if (exec._boundBgOverflow !== null) {
        exec._boundBgOverflow.delete(groupIndex);
      }
      return true;
    }
    let dynamicOffsets = null;
    let dynStart = 0;
    let dynLen = -1;
    let meta = null;
    if (Array.isArray(dynamicOffsetsOrMeta) || ArrayBuffer.isView(dynamicOffsetsOrMeta)) {
      dynamicOffsets = dynamicOffsetsOrMeta;
      if (
        ArrayBuffer.isView(dynamicOffsetsOrMeta) &&
        typeof dynamicOffsetsDataStart === 'number' &&
        Number.isInteger(dynamicOffsetsDataStart) &&
        dynamicOffsetsDataStart >= 0
      ) {
        const srcLen = dynamicOffsetsOrMeta.length;
        const clampedStart =
          dynamicOffsetsDataStart > srcLen ? srcLen : dynamicOffsetsDataStart;
        const rawEnd =
          typeof dynamicOffsetsDataLength === 'number' &&
          Number.isInteger(dynamicOffsetsDataLength) &&
          dynamicOffsetsDataLength >= 0
            ? clampedStart + dynamicOffsetsDataLength
            : srcLen;
        const clampedEnd = rawEnd > srcLen ? srcLen : rawEnd;
        dynStart = clampedStart;
        dynLen = clampedEnd - clampedStart;
      }
    } else if (dynamicOffsetsOrMeta && typeof dynamicOffsetsOrMeta === 'object') {
      meta = dynamicOffsetsOrMeta;
      if (
        Array.isArray(dynamicOffsetsOrMeta.dynamicOffsets) ||
        ArrayBuffer.isView(dynamicOffsetsOrMeta.dynamicOffsets)
      ) {
        dynamicOffsets = dynamicOffsetsOrMeta.dynamicOffsets;
      }
    }

    if (exec._stagedBgOverflow === null) {
      exec._stagedBgOverflow = new Map();
    }
    const actualBg = bindGroup.bindGroup !== undefined ? bindGroup.bindGroup : bindGroup;
    const bgEntries =
      (meta && meta.entries) ||
      (bindGroup && bindGroup.entries) ||
      (bindGroup && bindGroup.desc && bindGroup.desc.entries) ||
      null;
    const bgHasCbv = Boolean((meta && meta.hasCbv) || (bindGroup && bindGroup.hasCbv));
    const bgHasTexture = Boolean((meta && meta.hasTexture) || (bindGroup && bindGroup.hasTexture));
    const bgHasSampler = Boolean((meta && meta.hasSampler) || (bindGroup && bindGroup.hasSampler));
    const bgCbvBuffer = (meta && meta.cbvBuffer) || (bindGroup && bindGroup.cbvBuffer) || null;
    const bgTextureView = (meta && meta.textureView) || (bindGroup && bindGroup.textureView) || null;
    const bgSampler = (meta && meta.sampler) || (bindGroup && bindGroup.sampler) || null;
    let bgRec = exec._stagedBgOverflow.get(groupIndex);
    if (!bgRec) {
      bgRec = {
        groupIndex,
        bindGroup: actualBg,
        dynamicOffsets,
        dynStart,
        dynLen,
        entries: bgEntries,
        hasCbv: bgHasCbv,
        hasTexture: bgHasTexture,
        hasSampler: bgHasSampler,
        cbvBuffer: bgCbvBuffer,
        textureView: bgTextureView,
        sampler: bgSampler,
      };
      exec._stagedBgOverflow.set(groupIndex, bgRec);
    } else {
      bgRec.groupIndex = groupIndex;
      bgRec.bindGroup = actualBg;
      bgRec.dynamicOffsets = dynamicOffsets;
      bgRec.dynStart = dynStart;
      bgRec.dynLen = dynLen;
      bgRec.entries = bgEntries;
      bgRec.hasCbv = bgHasCbv;
      bgRec.hasTexture = bgHasTexture;
      bgRec.hasSampler = bgHasSampler;
      bgRec.cbvBuffer = bgCbvBuffer;
      bgRec.textureView = bgTextureView;
      bgRec.sampler = bgSampler;
    }
    return true;
  }

  function setConstantBuffer(exec, slot, buffer, options) {
    if (!Number.isInteger(slot) || slot < 0) {
      exec._stats.bindGroupGuards += 1;
      return false;
    }
    if (buffer === null || buffer === undefined) {
      exec._cbvs.delete(slot);
      return true;
    }
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const offset = hasOpts && options.offset !== undefined ? options.offset : 0;
    const size = hasOpts && options.size !== undefined ? options.size : null;
    let rec = exec._cbvs.get(slot);
    if (!rec) {
      rec = { slot, buffer, offset, size };
      exec._cbvs.set(slot, rec);
    } else {
      rec.slot = slot;
      rec.buffer = buffer;
      rec.offset = offset;
      rec.size = size;
    }
    return true;
  }

  function setTexture(exec, slot, textureOrView) {
    if (!Number.isInteger(slot) || slot < 0) {
      exec._stats.bindGroupGuards += 1;
      return false;
    }
    if (textureOrView === null || textureOrView === undefined) {
      exec._textures.delete(slot);
      return true;
    }
    exec._textures.set(slot, textureOrView);
    return true;
  }

  function setSampler(exec, slot, sampler) {
    if (!Number.isInteger(slot) || slot < 0) {
      exec._stats.bindGroupGuards += 1;
      return false;
    }
    if (sampler === null || sampler === undefined) {
      exec._samplers.delete(slot);
      return true;
    }
    exec._samplers.set(slot, sampler);
    return true;
  }

  function setViewport(exec, xOrPass, y, width, height, minDepth, maxDepth, arg6) {
    if (xOrPass === null || xOrPass === undefined) {
      exec._hasStagedViewport = false;
      exec._hasBoundViewport = false;
      return true;
    }
    if (isRenderPassObject(xOrPass, 'setViewport')) {
      if (exec._destroyed) {
        return false;
      }
      if (
        !normalizeViewportArgsInto(
          exec._tmpViewport,
          y,
          width,
          height,
          minDepth,
          maxDepth,
          arg6
        )
      ) {
        return false;
      }
      exec._hasStagedViewport = false;
      try {
        return bindViewportOnPass(exec, xOrPass, exec._tmpViewport) !== BIND_STATUS_UNSUPPORTED;
      } catch (err) {
        clearBoundPassState(exec);
        exec._stats.passErrors += 1;
        exec._warn('setViewport failed on pass', {
          error: String(err && err.message ? err.message : err),
        });
        return false;
      }
    }
    if (
      !normalizeViewportArgsInto(exec._tmpViewport, xOrPass, y, width, height, minDepth, maxDepth)
    ) {
      return false;
    }
    const dst = exec._stagedViewport;
    const src = exec._tmpViewport;
    dst.x = src.x;
    dst.y = src.y;
    dst.width = src.width;
    dst.height = src.height;
    dst.minDepth = src.minDepth;
    dst.maxDepth = src.maxDepth;
    exec._hasStagedViewport = true;
    return true;
  }

  function setScissorRect(exec, xOrPass, y, width, height, arg4) {
    if (xOrPass === null || xOrPass === undefined) {
      exec._hasStagedScissor = false;
      exec._hasBoundScissor = false;
      return true;
    }
    if (isRenderPassObject(xOrPass, 'setScissorRect')) {
      if (exec._destroyed) {
        return false;
      }
      if (!normalizeScissorRectArgsInto(exec._tmpScissor, y, width, height, arg4)) {
        return false;
      }
      exec._hasStagedScissor = false;
      try {
        return bindScissorRectOnPass(exec, xOrPass, exec._tmpScissor) !== BIND_STATUS_UNSUPPORTED;
      } catch (err) {
        clearBoundPassState(exec);
        exec._stats.passErrors += 1;
        exec._warn('setScissorRect failed on pass', {
          error: String(err && err.message ? err.message : err),
        });
        return false;
      }
    }
    if (!normalizeScissorRectArgsInto(exec._tmpScissor, xOrPass, y, width, height)) {
      return false;
    }
    const dst = exec._stagedScissor;
    const src = exec._tmpScissor;
    dst.x = src.x;
    dst.y = src.y;
    dst.width = src.width;
    dst.height = src.height;
    exec._hasStagedScissor = true;
    return true;
  }

  function setBlendConstant(exec, colorOrPass, g, b, a, arg4) {
    if (colorOrPass === null || colorOrPass === undefined) {
      exec._hasStagedBlendConstant = false;
      exec._hasBoundBlendConstant = false;
      return true;
    }
    if (isRenderPassObject(colorOrPass, 'setBlendConstant')) {
      if (exec._destroyed) {
        return false;
      }
      if (!normalizeBlendConstantArgsInto(exec._tmpBlendConstant, g, b, a, arg4)) {
        return false;
      }
      exec._hasStagedBlendConstant = false;
      try {
        return (
          bindBlendConstantOnPass(exec, colorOrPass, exec._tmpBlendConstant) !==
          BIND_STATUS_UNSUPPORTED
        );
      } catch (err) {
        clearBoundPassState(exec);
        exec._stats.passErrors += 1;
        exec._warn('setBlendConstant failed on pass', {
          error: String(err && err.message ? err.message : err),
        });
        return false;
      }
    }
    if (!normalizeBlendConstantArgsInto(exec._tmpBlendConstant, colorOrPass, g, b, a)) {
      return false;
    }
    const dst = exec._stagedBlendConstant;
    const src = exec._tmpBlendConstant;
    dst.r = src.r;
    dst.g = src.g;
    dst.b = src.b;
    dst.a = src.a;
    exec._hasStagedBlendConstant = true;
    return true;
  }

  function setStencilReference(exec, refOrPass, reference) {
    if (refOrPass === null || refOrPass === undefined) {
      exec._stencilReference = null;
      exec._boundStencilReference = null;
      return true;
    }
    if (isRenderPassObject(refOrPass, 'setStencilReference')) {
      if (exec._destroyed) {
        return false;
      }
      const sr = normalizeStencilReference(reference);
      if (sr === null) {
        return false;
      }
      exec._stencilReference = null;
      try {
        return bindStencilReferenceOnPass(exec, refOrPass, sr) !== BIND_STATUS_UNSUPPORTED;
      } catch (err) {
        clearBoundPassState(exec);
        exec._stats.passErrors += 1;
        exec._warn('setStencilReference failed on pass', {
          error: String(err && err.message ? err.message : err),
        });
        return false;
      }
    }
    const sr = normalizeStencilReference(refOrPass);
    if (sr === null) {
      return false;
    }
    exec._stencilReference = sr;
    return true;
  }

  function materializeStagedBindGroupDescriptor(exec, slot) {
    const bit = 1 << slot;
    if ((exec._stagedBgMask & bit) === 0) {
      return null;
    }
    const raw = exec._stagedBgRaw[slot];
    const meta = exec._stagedBgMeta[slot];
    let dynamicOffsets = null;
    if (exec._stagedBgHasDyn[slot] === 1) {
      const src = exec._stagedBgDynSource[slot];
      const start = exec._stagedBgDynStart[slot];
      const explicitLen = exec._stagedBgDynLength[slot];
      const len = explicitLen >= 0 ? explicitLen : src.length;
      if (start === 0 && len === src.length) {
        dynamicOffsets = src;
      } else {
        dynamicOffsets =
          typeof src.subarray === 'function'
            ? src.subarray(start, start + len)
            : Array.prototype.slice.call(src, start, start + len);
      }
    }
    return {
      groupIndex: slot,
      bindGroup: exec._stagedBgGroups[slot],
      dynamicOffsets,
      entries:
        (meta && meta.entries) ||
        (raw && raw.entries) ||
        (raw && raw.desc && raw.desc.entries) ||
        null,
      hasCbv: Boolean((meta && meta.hasCbv) || (raw && raw.hasCbv)),
      hasTexture: Boolean((meta && meta.hasTexture) || (raw && raw.hasTexture)),
      hasSampler: Boolean((meta && meta.hasSampler) || (raw && raw.hasSampler)),
      cbvBuffer: (meta && meta.cbvBuffer) || (raw && raw.cbvBuffer) || null,
      textureView: (meta && meta.textureView) || (raw && raw.textureView) || null,
      sampler: (meta && meta.sampler) || (raw && raw.sampler) || null,
    };
  }

  function getBoundPassState(exec) {
    const bindGroups = {};
    let bgMask = exec._boundBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      let dynCopy = null;
      if (exec._boundBgHasDyn[slot] === 1) {
        const len = exec._boundBgDynLen[slot];
        dynCopy = new Array(len);
        if (len <= MAX_FAST_DYN_OFFSETS) {
          const base = slot * MAX_FAST_DYN_OFFSETS;
          for (let i = 0; i < len; i += 1) {
            dynCopy[i] = exec._boundBgDynOffsets[base + i];
          }
        } else {
          const overflow = exec._boundBgDynOverflow[slot];
          for (let i = 0; i < len; i += 1) {
            dynCopy[i] = overflow[i];
          }
        }
      }
      bindGroups[slot] = {
        bindGroup: exec._boundBgGroups[slot],
        dynamicOffsets: dynCopy,
      };
    }
    if (exec._boundBgOverflow !== null && exec._boundBgOverflow.size > 0) {
      for (const [groupIndex, rec] of exec._boundBgOverflow.entries()) {
        let dynCopy = null;
        if (rec.hasDynamicOffsets) {
          const len = rec.dynamicOffsetsLength;
          dynCopy = new Array(len);
          const snap = rec.dynamicOffsetsSnapshot;
          if (snap) {
            for (let i = 0; i < len; i += 1) {
              dynCopy[i] = snap[i];
            }
          }
        }
        bindGroups[groupIndex] = {
          bindGroup: rec.bindGroup,
          dynamicOffsets: dynCopy,
        };
      }
    }

    const vertexBuffers = {};
    let vbMask = exec._boundVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      vertexBuffers[slot] = {
        buffer: exec._boundVbBuffers[slot],
        offset: exec._boundVbOffsets[slot],
        size: exec._boundVbSizes[slot],
      };
    }
    if (exec._boundVbOverflow !== null && exec._boundVbOverflow.size > 0) {
      for (const [slot, rec] of exec._boundVbOverflow.entries()) {
        vertexBuffers[slot] = {
          buffer: rec.buffer,
          offset: rec.offset,
          size: rec.size,
        };
      }
    }

    const bvp = exec._boundViewportData;
    const bsc = exec._boundScissorData;
    const bbc = exec._boundBlendConstantData;
    return {
      hasActivePass: exec._boundPass !== null,
      pipeline: exec._boundPipeline,
      bindGroups,
      vertexBuffers,
      indexBuffer: exec._hasBoundIb
        ? {
            buffer: exec._boundIbBuffer,
            indexFormat: exec._boundIbFormat,
            offset: exec._boundIbOffset,
            size: exec._boundIbSize,
          }
        : null,
      viewport: exec._hasBoundViewport
        ? {
            x: bvp.x,
            y: bvp.y,
            width: bvp.width,
            height: bvp.height,
            minDepth: bvp.minDepth,
            maxDepth: bvp.maxDepth,
          }
        : null,
      scissorRect: exec._hasBoundScissor
        ? { x: bsc.x, y: bsc.y, width: bsc.width, height: bsc.height }
        : null,
      blendConstant: exec._hasBoundBlendConstant
        ? { r: bbc.r, g: bbc.g, b: bbc.b, a: bbc.a }
        : null,
      stencilReference: exec._boundStencilReference,
    };
  }

  function getDrawState(exec, overrides) {
    const ov = overrides && typeof overrides === 'object' ? overrides : null;
    const pipe = ov !== null && ov.pipeline !== undefined ? ov.pipeline : exec._activePipeline;

    const vertexBuffers = [];
    let vbMask = exec._stagedVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      vertexBuffers.push({
        slot,
        buffer: exec._stagedVbBuffers[slot],
        offset: exec._stagedVbOffsets[slot],
        size: exec._stagedVbSizes[slot],
        stride: exec._stagedVbStrides[slot],
      });
    }
    if (exec._stagedVbOverflow !== null && exec._stagedVbOverflow.size > 0) {
      for (const vb of exec._stagedVbOverflow.values()) {
        vertexBuffers.push({
          slot: vb.slot,
          buffer: vb.buffer,
          offset: vb.offset,
          size: vb.size,
          stride: vb.stride,
        });
      }
    }
    if (ov !== null && Array.isArray(ov.vertexBuffers)) {
      for (let i = 0; i < ov.vertexBuffers.length; i += 1) {
        if (ov.vertexBuffers[i]) {
          vertexBuffers.push(ov.vertexBuffers[i]);
        }
      }
    }

    const bindGroups = [];
    let bgMask = exec._stagedBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      bindGroups.push(materializeStagedBindGroupDescriptor(exec, slot));
    }
    if (exec._stagedBgOverflow !== null && exec._stagedBgOverflow.size > 0) {
      for (const bg of exec._stagedBgOverflow.values()) {
        bindGroups.push(bg);
      }
    }
    if (ov !== null && Array.isArray(ov.bindGroups)) {
      for (let i = 0; i < ov.bindGroups.length; i += 1) {
        if (ov.bindGroups[i]) {
          bindGroups.push(ov.bindGroups[i]);
        }
      }
    }

    const cbvs = [];
    for (const c of exec._cbvs.values()) cbvs.push(c);
    const textures = [];
    for (const t of exec._textures.values()) textures.push(t);
    const samplers = [];
    for (const s of exec._samplers.values()) samplers.push(s);

    let vertexStride =
      ov !== null && ov.vertexStride !== undefined
        ? ov.vertexStride
        : pipe && typeof pipe === 'object' && typeof pipe.vertexStride === 'number'
          ? pipe.vertexStride
          : null;
    if (vertexStride === null && (exec._stagedVbMask & 1) !== 0) {
      if (typeof exec._stagedVbStrides[0] === 'number') {
        vertexStride = exec._stagedVbStrides[0];
      }
    }

    const svp = exec._stagedViewport;
    const ssc = exec._stagedScissor;
    const sbc = exec._stagedBlendConstant;
    const state = {
      vertexCount: ov !== null && ov.vertexCount !== undefined ? ov.vertexCount : 0,
      indexCount: ov !== null && ov.indexCount !== undefined ? ov.indexCount : 0,
      instanceCount: ov !== null && ov.instanceCount !== undefined ? ov.instanceCount : 1,
      firstVertex: ov !== null && ov.firstVertex !== undefined ? ov.firstVertex : 0,
      firstIndex: ov !== null && ov.firstIndex !== undefined ? ov.firstIndex : 0,
      baseVertex: ov !== null && ov.baseVertex !== undefined ? ov.baseVertex : 0,
      firstInstance: ov !== null && ov.firstInstance !== undefined ? ov.firstInstance : 0,
      indexed: Boolean(ov !== null && ov.indexed),
      pipeline: pipe,
      vertexStride,
      vertexBuffers,
      vertexBufferLayouts:
        (ov !== null && ov.vertexBufferLayouts) ||
        (pipe && typeof pipe === 'object' ? pipe.vertexBufferLayouts || pipe.vertexBuffers : null) ||
        null,
      bindGroups,
      cbvs,
      textures,
      samplers,
      viewport:
        ov !== null && ov.viewport !== undefined
          ? ov.viewport
          : exec._hasStagedViewport
            ? {
                x: svp.x,
                y: svp.y,
                width: svp.width,
                height: svp.height,
                minDepth: svp.minDepth,
                maxDepth: svp.maxDepth,
              }
            : null,
      scissorRect:
        ov !== null && ov.scissorRect !== undefined
          ? ov.scissorRect
          : ov !== null && ov.scissor !== undefined
            ? ov.scissor
            : exec._hasStagedScissor
              ? { x: ssc.x, y: ssc.y, width: ssc.width, height: ssc.height }
              : null,
      blendConstant:
        ov !== null && ov.blendConstant !== undefined
          ? ov.blendConstant
          : exec._hasStagedBlendConstant
            ? { r: sbc.r, g: sbc.g, b: sbc.b, a: sbc.a }
            : null,
      stencilReference:
        ov !== null && ov.stencilReference !== undefined ? ov.stencilReference : exec._stencilReference,
    };

    if (ov !== null) {
      for (let i = 0; i < PASSTHROUGH_DRAW_STATE_KEYS.length; i += 1) {
        const key = PASSTHROUGH_DRAW_STATE_KEYS[i];
        if (ov[key] !== undefined) {
          state[key] = ov[key];
        }
      }
    }

    return state;
  }

  function populateScratchDrawState(
    exec,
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
    const pipe = ov !== null && ov.pipeline !== undefined ? ov.pipeline : exec._activePipeline;

    const vertexBuffers = exec._scratchDrawVbs;
    vertexBuffers.length = 0;
    const vbPool = exec._scratchDrawVbPool;
    let vbPoolIdx = 0;
    let vbMask = exec._stagedVbMask;
    while (vbMask !== 0) {
      const bit = vbMask & -vbMask;
      const slot = 31 - Math.clz32(bit);
      vbMask ^= bit;
      let rec = vbPool[vbPoolIdx];
      if (!rec) {
        rec = { slot: 0, buffer: null, offset: 0, size: null, stride: null };
        vbPool[vbPoolIdx] = rec;
      }
      vbPoolIdx += 1;
      rec.slot = slot;
      rec.buffer = exec._stagedVbBuffers[slot];
      rec.offset = exec._stagedVbOffsets[slot];
      rec.size = exec._stagedVbSizes[slot];
      rec.stride = exec._stagedVbStrides[slot];
      vertexBuffers.push(rec);
    }
    if (exec._stagedVbOverflow !== null && exec._stagedVbOverflow.size > 0) {
      for (const vb of exec._stagedVbOverflow.values()) {
        vertexBuffers.push(vb);
      }
    }
    if (ov !== null && Array.isArray(ov.vertexBuffers)) {
      for (let i = 0; i < ov.vertexBuffers.length; i += 1) {
        if (ov.vertexBuffers[i]) {
          vertexBuffers.push(ov.vertexBuffers[i]);
        }
      }
    }

    const bindGroups = exec._scratchDrawBgs;
    bindGroups.length = 0;
    const bgPool = exec._scratchDrawBgPool;
    let bgPoolIdx = 0;
    let bgMask = exec._stagedBgMask;
    while (bgMask !== 0) {
      const bit = bgMask & -bgMask;
      const slot = 31 - Math.clz32(bit);
      bgMask ^= bit;
      let rec = bgPool[bgPoolIdx];
      if (!rec) {
        rec = {
          groupIndex: 0,
          bindGroup: null,
          dynamicOffsets: null,
          entries: null,
          hasCbv: false,
          hasTexture: false,
          hasSampler: false,
          cbvBuffer: null,
          textureView: null,
          sampler: null,
        };
        bgPool[bgPoolIdx] = rec;
      }
      bgPoolIdx += 1;
      const raw = exec._stagedBgRaw[slot];
      const meta = exec._stagedBgMeta[slot];
      rec.groupIndex = slot;
      rec.bindGroup = exec._stagedBgGroups[slot];
      rec.dynamicOffsets = exec._stagedBgHasDyn[slot] === 1 ? exec._stagedBgDynSource[slot] : null;
      rec.entries =
        (meta && meta.entries) ||
        (raw && raw.entries) ||
        (raw && raw.desc && raw.desc.entries) ||
        null;
      rec.hasCbv = Boolean((meta && meta.hasCbv) || (raw && raw.hasCbv));
      rec.hasTexture = Boolean((meta && meta.hasTexture) || (raw && raw.hasTexture));
      rec.hasSampler = Boolean((meta && meta.hasSampler) || (raw && raw.hasSampler));
      rec.cbvBuffer = (meta && meta.cbvBuffer) || (raw && raw.cbvBuffer) || null;
      rec.textureView = (meta && meta.textureView) || (raw && raw.textureView) || null;
      rec.sampler = (meta && meta.sampler) || (raw && raw.sampler) || null;
      bindGroups.push(rec);
    }
    if (exec._stagedBgOverflow !== null && exec._stagedBgOverflow.size > 0) {
      for (const bg of exec._stagedBgOverflow.values()) {
        bindGroups.push(bg);
      }
    }
    if (ov !== null && Array.isArray(ov.bindGroups)) {
      for (let i = 0; i < ov.bindGroups.length; i += 1) {
        if (ov.bindGroups[i]) {
          bindGroups.push(ov.bindGroups[i]);
        }
      }
    }

    const cbvs = exec._scratchDrawCbvs;
    cbvs.length = 0;
    if (exec._cbvs.size > 0) {
      for (const c of exec._cbvs.values()) cbvs.push(c);
    }
    const textures = exec._scratchDrawTextures;
    textures.length = 0;
    if (exec._textures.size > 0) {
      for (const t of exec._textures.values()) textures.push(t);
    }
    const samplers = exec._scratchDrawSamplers;
    samplers.length = 0;
    if (exec._samplers.size > 0) {
      for (const s of exec._samplers.values()) samplers.push(s);
    }

    let vertexStride =
      ov !== null && ov.vertexStride !== undefined
        ? ov.vertexStride
        : pipe && typeof pipe === 'object' && typeof pipe.vertexStride === 'number'
          ? pipe.vertexStride
          : null;
    if (vertexStride === null && (exec._stagedVbMask & 1) !== 0) {
      if (typeof exec._stagedVbStrides[0] === 'number') {
        vertexStride = exec._stagedVbStrides[0];
      }
    }

    const state = exec._scratchDrawState;
    state.vertexCount = vertexCount;
    state.indexCount = indexCount;
    state.instanceCount = instanceCount;
    state.firstVertex = firstVertex;
    state.firstIndex = firstIndex;
    state.baseVertex = baseVertex;
    state.firstInstance = firstInstance;
    state.indexed = indexed;
    state.indirect = indirect;
    state.pipeline = pipe;
    state.vertexStride = vertexStride;
    state.vertexBufferLayouts =
      (ov !== null && ov.vertexBufferLayouts) ||
      (pipe && typeof pipe === 'object' ? pipe.vertexBufferLayouts || pipe.vertexBuffers : null) ||
      null;
    state.viewport =
      ov !== null && ov.viewport !== undefined
        ? ov.viewport
        : exec._hasStagedViewport
          ? exec._stagedViewport
          : null;
    state.scissorRect =
      ov !== null && ov.scissorRect !== undefined
        ? ov.scissorRect
        : ov !== null && ov.scissor !== undefined
          ? ov.scissor
          : exec._hasStagedScissor
            ? exec._stagedScissor
            : null;
    state.blendConstant =
      ov !== null && ov.blendConstant !== undefined
        ? ov.blendConstant
        : exec._hasStagedBlendConstant
          ? exec._stagedBlendConstant
          : null;
    state.stencilReference =
      ov !== null && ov.stencilReference !== undefined ? ov.stencilReference : exec._stencilReference;

    if (ov !== null) {
      let anySet = false;
      for (let i = 0; i < PASSTHROUGH_DRAW_STATE_KEYS.length; i += 1) {
        const key = PASSTHROUGH_DRAW_STATE_KEYS[i];
        const v = ov[key];
        if (v !== undefined) {
          state[key] = v;
          anySet = true;
        } else if (exec._scratchDrawHasPassthrough) {
          state[key] = undefined;
        }
      }
      exec._scratchDrawHasPassthrough = anySet;
    } else if (exec._scratchDrawHasPassthrough) {
      for (let i = 0; i < PASSTHROUGH_DRAW_STATE_KEYS.length; i += 1) {
        state[PASSTHROUGH_DRAW_STATE_KEYS[i]] = undefined;
      }
      exec._scratchDrawHasPassthrough = false;
    }
    return state;
  }

  function bindNormalResources(exec, pass, result) {
    syncPassTracking(exec, pass);
    let vertexBuffersElided = 0;
    let bindGroupsElided = 0;

    // 1. Fast O(1) bitmask vertex-buffer binding for slots 0..15 (zero Map/object churn).
    let vbMask = exec._stagedVbMask;
    if (vbMask !== 0) {
      const elideVb = exec._elideRedundantVertexBuffers;
      const dirtyVb = exec._dirtyVbMask;
      const boundVb = exec._boundVbMask;
      const vbBufs = exec._stagedVbBuffers;
      const vbOffs = exec._stagedVbOffsets;
      const vbSizes = exec._stagedVbSizes;
      const vbStrides = exec._stagedVbStrides;

      while (vbMask !== 0) {
        const bit = vbMask & -vbMask;
        const slot = 31 - Math.clz32(bit);
        vbMask ^= bit;
        const buf = vbBufs[slot];

        if (
          elideVb &&
          (dirtyVb & bit) === 0 &&
          (boundVb & bit) !== 0 &&
          buf !== null &&
          buf.destroyed !== true &&
          exec._boundVbBuffers[slot] === buf &&
          exec._boundVbOffsets[slot] === vbOffs[slot] &&
          exec._boundVbSizes[slot] === vbSizes[slot]
        ) {
          vertexBuffersElided += 1;
          continue;
        }

        const off = vbOffs[slot];
        const sz = vbSizes[slot];
        if (!isValidVertexBufferParts(buf, off, sz, vbStrides[slot], 0, null)) {
          exec._boundVbMask &= ~bit;
          exec._boundVbBuffers[slot] = null;
          exec._boundVbOffsets[slot] = 0;
          exec._boundVbSizes[slot] = null;
          exec._dirtyVbMask |= bit;
          exec._stats.invalidVertexBufferGuards += 1;
          exec._stats.skippedVertexBufferBindings += 1;
          continue;
        }
        try {
          const bound = bindFastVertexBufferOnPassSynced(
            exec,
            pass,
            slot,
            bit,
            buf,
            off || 0,
            sz
          );
          if (!bound) {
            vertexBuffersElided += 1;
          }
        } catch (err) {
          exec._boundVbMask &= ~bit;
          exec._boundVbBuffers[slot] = null;
          exec._boundVbOffsets[slot] = 0;
          exec._boundVbSizes[slot] = null;
          exec._dirtyVbMask |= bit;
          exec._stats.passErrors += 1;
          exec._stats.invalidVertexBufferGuards += 1;
          exec._stats.skippedVertexBufferBindings += 1;
          exec._warn('setVertexBuffer failed on normal draw', {
            slot,
            error: String(err && err.message ? err.message : err),
          });
        }
      }
    }

    if (vertexBuffersElided > 0) {
      exec._stats.redundantVertexBufferSkips += vertexBuffersElided;
      exec._stats.elidedVertexBufferSets += vertexBuffersElided;
      exec._stats.totalElidedStateCalls += vertexBuffersElided;
      exec._totalStateCalls += vertexBuffersElided;
    }

    if (exec._stagedVbOverflow !== null && exec._stagedVbOverflow.size > 0) {
      for (const [slot, entry] of exec._stagedVbOverflow.entries()) {
        if (!isValidVertexBufferBinding(entry, 0, null)) {
          if (exec._boundVbOverflow !== null) {
            exec._boundVbOverflow.delete(slot);
          }
          exec._stats.invalidVertexBufferGuards += 1;
          exec._stats.skippedVertexBufferBindings += 1;
          continue;
        }
        try {
          const bound = bindVertexBufferOnPass(
            exec,
            pass,
            slot,
            entry.buffer,
            entry.offset || 0,
            entry.size
          );
          if (!bound) {
            vertexBuffersElided += 1;
          }
        } catch (err) {
          if (exec._boundVbOverflow !== null) {
            exec._boundVbOverflow.delete(slot);
          }
          exec._stats.passErrors += 1;
          exec._stats.invalidVertexBufferGuards += 1;
          exec._stats.skippedVertexBufferBindings += 1;
          exec._warn('setVertexBuffer failed on normal draw', {
            slot,
            error: String(err && err.message ? err.message : err),
          });
        }
      }
    }

    // 2. Fast O(1) bitmask bind-group binding for slots 0..7 (zero Map/object/string/array churn).
    let bgMask = exec._stagedBgMask;
    if (bgMask !== 0) {
      const elideBg = exec._elideRedundantBindGroups;
      const dirtyBg = exec._dirtyBgMask;
      const boundBg = exec._boundBgMask;
      const bgGroups = exec._stagedBgGroups;
      const bgHasDyn = exec._stagedBgHasDyn;
      const bgDynSrc = exec._stagedBgDynSource;
      const bgDynStart = exec._stagedBgDynStart;
      const bgDynLen = exec._stagedBgDynLength;

      while (bgMask !== 0) {
        const bit = bgMask & -bgMask;
        const slot = 31 - Math.clz32(bit);
        bgMask ^= bit;
        const bg = bgGroups[slot];
        if (!exec._isBindGroupLive(bg)) {
          exec._boundBgMask &= ~bit;
          exec._boundBgGroups[slot] = null;
          exec._boundBgHasDyn[slot] = 0;
          exec._boundBgDynLen[slot] = 0;
          exec._dirtyBgMask |= bit;
          exec._stats.bindGroupGuards += 1;
          exec._stats.skippedBindGroupBindings += 1;
          continue;
        }

        const hasDyn = bgHasDyn[slot];
        if (
          elideBg &&
          (dirtyBg & bit) === 0 &&
          (boundBg & bit) !== 0 &&
          exec._boundBgGroups[slot] === bg &&
          (hasDyn === 0 ||
            fastDynamicOffsetsEqual(
              exec,
              slot,
              1,
              bgDynSrc[slot],
              bgDynStart[slot],
              bgDynLen[slot]
            ))
        ) {
          bindGroupsElided += 1;
          continue;
        }

        try {
          const bound = bindFastBindGroupOnPassSynced(
            exec,
            pass,
            slot,
            bit,
            bg,
            hasDyn,
            bgDynSrc[slot],
            bgDynStart[slot],
            bgDynLen[slot],
            true
          );
          if (!bound) {
            bindGroupsElided += 1;
          }
        } catch (err) {
          exec._boundBgMask &= ~bit;
          exec._boundBgGroups[slot] = null;
          exec._boundBgHasDyn[slot] = 0;
          exec._boundBgDynLen[slot] = 0;
          exec._dirtyBgMask |= bit;
          exec._stats.passErrors += 1;
          exec._stats.bindGroupGuards += 1;
          exec._stats.skippedBindGroupBindings += 1;
          exec._warn('setBindGroup failed on normal draw', {
            groupIndex: slot,
            error: String(err && err.message ? err.message : err),
          });
        }
      }
    }

    if (bindGroupsElided > 0) {
      exec._stats.redundantBindGroupSkips += bindGroupsElided;
      exec._stats.elidedBindGroupSets += bindGroupsElided;
      exec._stats.totalElidedStateCalls += bindGroupsElided;
      exec._totalStateCalls += bindGroupsElided;
    }

    if (exec._stagedBgOverflow !== null && exec._stagedBgOverflow.size > 0) {
      for (const [groupIndex, entry] of exec._stagedBgOverflow.entries()) {
        if (!entry || !exec._isBindGroupLive(entry.bindGroup)) {
          if (exec._boundBgOverflow !== null) {
            exec._boundBgOverflow.delete(groupIndex);
          }
          exec._stats.bindGroupGuards += 1;
          exec._stats.skippedBindGroupBindings += 1;
          continue;
        }
        try {
          const bound = bindBindGroupOnPass(
            exec,
            pass,
            groupIndex,
            entry.bindGroup,
            entry.dynamicOffsets || null,
            entry.dynStart || 0,
            entry.dynLen !== undefined ? entry.dynLen : -1,
            true
          );
          if (!bound) {
            bindGroupsElided += 1;
          }
        } catch (err) {
          if (exec._boundBgOverflow !== null) {
            exec._boundBgOverflow.delete(groupIndex);
          }
          exec._stats.passErrors += 1;
          exec._stats.bindGroupGuards += 1;
          exec._stats.skippedBindGroupBindings += 1;
          exec._warn('setBindGroup failed on normal draw', {
            groupIndex,
            error: String(err && err.message ? err.message : err),
          });
        }
      }
    }

    result.vertexBuffersElided = vertexBuffersElided;
    result.bindGroupsElided = bindGroupsElided;
  }

  function validateAndBindIndexBuffer(exec, pass, indexCount, firstIndex) {
    syncPassTracking(exec, pass);
    if (!exec._hasStagedIb) {
      exec._hasBoundIb = false;
      exec._boundIbBuffer = null;
      return IB_STATUS_INVALID;
    }
    const buf = exec._stagedIbBuffer;
    const format =
      exec._stagedIbFormat === 'uint32'
        ? 'uint32'
        : exec._stagedIbFormat === 'uint16'
          ? 'uint16'
          : null;
    if (!format || !isValidGpuBuffer(buf, BUFFER_USAGE.INDEX)) {
      exec._hasBoundIb = false;
      exec._boundIbBuffer = null;
      return IB_STATUS_INVALID;
    }
    const elemBytes = format === 'uint32' ? 4 : 2;
    const rawOffset = exec._stagedIbOffset;
    const offset = rawOffset === undefined || rawOffset === null ? 0 : rawOffset;
    if (!Number.isSafeInteger(offset) || offset < 0 || offset % elemBytes !== 0) {
      return IB_STATUS_INVALID_RANGE;
    }
    const sz = exec._stagedIbSize;
    const hasExplicitSize = sz !== undefined && sz !== null;
    if (hasExplicitSize && (!Number.isSafeInteger(sz) || sz < 0)) {
      return IB_STATUS_INVALID_RANGE;
    }
    if (
      !Number.isSafeInteger(firstIndex) ||
      firstIndex < 0 ||
      !Number.isSafeInteger(indexCount) ||
      indexCount < 0
    ) {
      return IB_STATUS_INVALID_RANGE;
    }
    const neededBytes = (firstIndex + indexCount) * elemBytes;
    if (!Number.isSafeInteger(neededBytes)) {
      return IB_STATUS_INVALID_RANGE;
    }
    if (hasExplicitSize) {
      if (!Number.isSafeInteger(offset + sz) || sz < neededBytes) {
        return IB_STATUS_INVALID_RANGE;
      }
    }
    const hasRawBufSize = buf.size !== undefined && buf.size !== null;
    if (hasRawBufSize) {
      if (typeof buf.size !== 'number' || !Number.isSafeInteger(buf.size) || buf.size < 0) {
        return IB_STATUS_INVALID_RANGE;
      }
      const bufSize = buf.size;
      const effectiveSize = hasExplicitSize ? sz : bufSize - offset;
      if (offset >= bufSize || offset + effectiveSize > bufSize) {
        return IB_STATUS_INVALID_RANGE;
      }
      if (effectiveSize < neededBytes) {
        return IB_STATUS_INVALID_RANGE;
      }
    }
    const normSize = hasExplicitSize ? sz : null;
    if (
      exec._elideRedundantIndexBuffers &&
      !exec._dirtyIb &&
      exec._hasBoundIb &&
      exec._boundIbBuffer === buf &&
      exec._boundIbFormat === format &&
      exec._boundIbOffset === offset &&
      exec._boundIbSize === normSize &&
      exec._boundIbBuffer.destroyed !== true
    ) {
      exec._stats.redundantIndexBufferSkips += 1;
      exec._stats.elidedIndexBufferSets += 1;
      exec._stats.totalElidedStateCalls += 1;
      exec._totalStateCalls += 1;
      return IB_STATUS_ELIDED;
    }
    try {
      const bound = bindIndexBufferOnPass(exec, pass, buf, format, offset, exec._stagedIbSize);
      return bound ? IB_STATUS_EMITTED : IB_STATUS_ELIDED;
    } catch (err) {
      clearBoundPassState(exec);
      exec._stats.passErrors += 1;
      exec._warn('setIndexBuffer failed', {
        error: String(err && err.message ? err.message : err),
      });
      return IB_STATUS_INVALID;
    }
  }

  /**
   * Standalone per-pass WebGPU state-diff tracker wrapping the exact same zero-allocation
   * slot arrays, bitmasks, dynamic-offset equality checks, and pipeline-switch resets
   * used by `DrawExecutor`.
   */
  class DrawPassState {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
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
      this._isBindGroupValidCb =
        typeof opts.isBindGroupValid === 'function' ? opts.isBindGroupValid : null;
      this._onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
      this._destroyed = false;
      this._totalStateCalls = 0;
      this._stats = createZeroedStats();
      initPassStateFields(this);
    }

    _warn(message, meta) {
      if (this._onWarning) {
        try {
          this._onWarning(message, meta);
        } catch (_err) {
          // Ignore callback errors.
        }
      }
    }

    _isBindGroupLive(bindGroup) {
      if (!bindGroup || typeof bindGroup !== 'object' || bindGroup.destroyed === true) {
        return false;
      }
      if (this._isBindGroupValidCb !== null) {
        return Boolean(this._isBindGroupValidCb(bindGroup));
      }
      return true;
    }

    clearBoundBindGroups() {
      clearBoundBindGroups(this);
    }

    clearBoundVertexBuffers() {
      clearBoundVertexBuffers(this);
    }

    clearBoundPassState() {
      clearBoundPassState(this);
    }

    syncPassTracking(pass) {
      syncPassTracking(this, pass);
    }

    invalidateBoundBufferSlot(buffer) {
      invalidateBoundBufferSlot(this, buffer);
    }

    invalidateBoundBindGroup(bindGroup) {
      invalidateBoundBindGroup(this, bindGroup);
    }

    invalidateBoundBindGroupsByResource(resource) {
      invalidateBoundBindGroupsByResource(this, resource);
    }

    invalidateBoundPipeline(pipeline) {
      invalidateBoundPipeline(this, pipeline);
    }

    resetPassState() {
      clearBoundPassState(this);
    }

    resetState() {
      resetState(this);
    }

    resetStats() {
      this._totalStateCalls = 0;
      const s = this._stats;
      for (const k in s) {
        if (!Object.prototype.hasOwnProperty.call(s, k)) continue;
        const v = s[k];
        if (typeof v === 'number') {
          s[k] = 0;
        } else if (k === 'skippedByReason') {
          s.skippedByReason = {};
        } else if (k === 'fallbackProfileCounts' && v && typeof v === 'object') {
          v[FALLBACK_PROFILE_DEFAULT] = 0;
          v[FALLBACK_PROFILE_FULLSCREEN_TRIANGLE_CBV] = 0;
          v[FALLBACK_PROFILE_TEXTURED_QUAD_24B] = 0;
          v[FALLBACK_PROFILE_SPLASH_RECT_24B] = 0;
        }
      }
    }

    reset() {
      resetState(this);
      this.resetStats();
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      resetState(this);
      this._isBindGroupValidCb = null;
      this._onWarning = null;
    }

    setPipeline(pipelineOrDesc) {
      this._activePipeline = pipelineOrDesc !== undefined ? pipelineOrDesc : null;
    }

    setComputePipeline(pipelineOrDesc) {
      this._activeComputePipeline = pipelineOrDesc !== undefined ? pipelineOrDesc : null;
    }

    setVertexBuffer(slot, buffer, offsetOrOptions, size) {
      return setVertexBuffer(this, slot, buffer, offsetOrOptions, size);
    }

    setIndexBuffer(buffer, indexFormat = 'uint16', offset = 0, size = null) {
      return setIndexBuffer(this, buffer, indexFormat, offset, size);
    }

    setBindGroup(
      groupIndex,
      bindGroup,
      dynamicOffsetsOrMeta,
      dynamicOffsetsDataStart,
      dynamicOffsetsDataLength
    ) {
      return setBindGroup(
        this,
        groupIndex,
        bindGroup,
        dynamicOffsetsOrMeta,
        dynamicOffsetsDataStart,
        dynamicOffsetsDataLength
      );
    }

    setConstantBuffer(slot, buffer, options) {
      return setConstantBuffer(this, slot, buffer, options);
    }

    setTexture(slot, textureOrView) {
      return setTexture(this, slot, textureOrView);
    }

    setSampler(slot, sampler) {
      return setSampler(this, slot, sampler);
    }

    setViewport(xOrPass, y, width, height, minDepth, maxDepth) {
      return setViewport(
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
      return setScissorRect(
        this,
        xOrPass,
        y,
        width,
        height,
        arguments.length > 4 ? arguments[4] : undefined
      );
    }

    setBlendConstant(colorOrPass, g, b, a) {
      return setBlendConstant(
        this,
        colorOrPass,
        g,
        b,
        a,
        arguments.length > 4 ? arguments[4] : undefined
      );
    }

    setStencilReference(refOrPass, reference) {
      return setStencilReference(this, refOrPass, reference);
    }

    bindPipelineOnPass(pass, gpuPipeline) {
      return bindPipelineOnPass(this, pass, gpuPipeline);
    }

    bindBindGroupOnPass(pass, groupIndex, bindGroup, dynamicOffsets, dynStart = 0, dynLen = -1, skipLiveCheck = false) {
      return bindBindGroupOnPass(this, pass, groupIndex, bindGroup, dynamicOffsets, dynStart, dynLen, skipLiveCheck);
    }

    bindVertexBufferOnPass(pass, slot, buffer, offset, size) {
      return bindVertexBufferOnPass(this, pass, slot, buffer, offset, size);
    }

    bindIndexBufferOnPass(pass, buffer, indexFormat, offset, size) {
      return bindIndexBufferOnPass(this, pass, buffer, indexFormat, offset, size);
    }

    bindViewportOnPass(pass, vp) {
      return bindViewportOnPass(this, pass, vp);
    }

    bindScissorRectOnPass(pass, sc) {
      return bindScissorRectOnPass(this, pass, sc);
    }

    bindBlendConstantOnPass(pass, bc) {
      return bindBlendConstantOnPass(this, pass, bc);
    }

    bindStencilReferenceOnPass(pass, ref) {
      return bindStencilReferenceOnPass(this, pass, ref);
    }

    bindPassDynamicState(pass, args, result) {
      bindPassDynamicState(this, pass, args, result);
    }

    bindNormalResources(pass, result) {
      bindNormalResources(this, pass, result);
    }

    validateAndBindIndexBuffer(pass, indexCount, firstIndex) {
      return validateAndBindIndexBuffer(this, pass, indexCount, firstIndex);
    }

    getBoundPassState() {
      return getBoundPassState(this);
    }

    getDrawState(overrides) {
      return getDrawState(this, overrides);
    }

    getElisionStats() {
      return {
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
        totalStateCalls: this._totalStateCalls,
        stateElisionHitRate: computeStateElisionHitRate(
          this._stats.totalElidedStateCalls,
          this._totalStateCalls
        ),
      };
    }
  }

  function createDrawPassState(options) {
    return new DrawPassState(options);
  }

  const exportedApi = Object.freeze({
    MAX_FAST_VB_SLOTS,
    MAX_FAST_BG_SLOTS,
    MAX_FAST_DYN_OFFSETS,
    EMPTY_UINT32_ARRAY,
    VERTEX_OFFSET_ALIGNMENT,
    IB_STATUS_INVALID,
    IB_STATUS_INVALID_RANGE,
    IB_STATUS_EMITTED,
    IB_STATUS_ELIDED,
    BIND_STATUS_UNSUPPORTED,
    BIND_STATUS_ELIDED,
    BIND_STATUS_EMITTED,
    PASSTHROUGH_DRAW_STATE_KEYS,
    BUFFER_USAGE,
    isNativeWebGpuPass,
    isRenderPassObject,
    isValidGpuBuffer,
    isValidVertexBufferParts,
    isValidVertexBufferBinding,
    dynamicOffsetsRangeEqual,
    copyDynamicOffsetsRangeInto,
    normalizeViewportArgsInto,
    normalizeScissorRectArgsInto,
    normalizeBlendConstantArgsInto,
    normalizeStencilReference,
    createDrawResultObject,
    resetDrawResultInPlace,
    createZeroedStats,
    computeStateElisionHitRate,
    initPassStateFields,
    clearBoundBindGroups,
    clearBoundVertexBuffers,
    clearBoundPassState,
    syncPassTracking,
    invalidateBoundBufferSlot,
    invalidateBoundBindGroup,
    invalidateBoundBindGroupsByResource,
    invalidateBoundPipeline,
    resetState,
    fastDynamicOffsetsEqual,
    copyFastDynamicOffsets,
    bindPipelineOnPass,
    bindFastBindGroupOnPassSynced,
    bindBindGroupOnPass,
    bindFastVertexBufferOnPassSynced,
    bindVertexBufferOnPass,
    bindIndexBufferOnPass,
    bindViewportOnPass,
    bindScissorRectOnPass,
    bindBlendConstantOnPass,
    bindStencilReferenceOnPass,
    bindPassDynamicState,
    setVertexBuffer,
    setIndexBuffer,
    setBindGroup,
    setConstantBuffer,
    setTexture,
    setSampler,
    setViewport,
    setScissorRect,
    setBlendConstant,
    setStencilReference,
    materializeStagedBindGroupDescriptor,
    getBoundPassState,
    getDrawState,
    populateScratchDrawState,
    bindNormalResources,
    validateAndBindIndexBuffer,
    DrawPassState,
    createDrawPassState,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6DrawPassState = exportedApi;
  } else if (root) {
    root.PlayGta6DrawPassState = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
