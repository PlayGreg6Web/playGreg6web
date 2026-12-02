'use strict';

// Fast zero-JSON.stringify WebGPU pipeline key canonicalization, 64-bit FNV-1a hashing,
// W281 53-bit fast-path integer hashing & structural descriptor snapshots, and
// render/compute/bind-group-layout descriptor normalization extracted from pipeline_cache.js.
// Zero external dependencies; UMD export for classic Web Workers
// (globalThis.PlayGta6PipelineKeyCodec) and Node.js CommonJS (module.exports).
(function (root) {
  const DEFAULT_MAX_VERTEX_BUFFERS = 8;
  const DEFAULT_MAX_VERTEX_ATTRIBUTES = 16;
  const DEFAULT_MAX_VERTEX_BUFFER_STRIDE = 2048;
  const DEFAULT_COLOR_FORMAT = 'bgra8unorm';
  const FRAME1_VERTEX_STRIDE_24B = 24;
  const FRAME1_CBV_MIN_BINDING_SIZE = 256;

  // WebGPU GPUShaderStage bitmask values with headless/Node fallbacks.
  const SHADER_STAGE_BITS = Object.freeze({
    VERTEX:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.VERTEX === 'number'
        ? GPUShaderStage.VERTEX
        : 0x1,
    FRAGMENT:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.FRAGMENT === 'number'
        ? GPUShaderStage.FRAGMENT
        : 0x2,
    COMPUTE:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number'
        ? GPUShaderStage.COMPUTE
        : 0x4,
  });

  const STAGE_NAME_TO_BIT = Object.freeze({
    vertex: SHADER_STAGE_BITS.VERTEX,
    vs: SHADER_STAGE_BITS.VERTEX,
    fragment: SHADER_STAGE_BITS.FRAGMENT,
    fs: SHADER_STAGE_BITS.FRAGMENT,
    pixel: SHADER_STAGE_BITS.FRAGMENT,
    ps: SHADER_STAGE_BITS.FRAGMENT,
    compute: SHADER_STAGE_BITS.COMPUTE,
    cs: SHADER_STAGE_BITS.COMPUTE,
    all: SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT | SHADER_STAGE_BITS.COMPUTE,
  });

  // WebGPU GPUVertexFormat byte widths (WebGPU specification table).
  const VERTEX_FORMAT_BYTE_SIZES = Object.freeze({
    uint8: 1,
    sint8: 1,
    unorm8: 1,
    snorm8: 1,
    uint8x2: 2,
    sint8x2: 2,
    unorm8x2: 2,
    snorm8x2: 2,
    uint16: 2,
    sint16: 2,
    unorm16: 2,
    snorm16: 2,
    float16: 2,
    uint8x4: 4,
    sint8x4: 4,
    unorm8x4: 4,
    snorm8x4: 4,
    uint16x2: 4,
    sint16x2: 4,
    unorm16x2: 4,
    snorm16x2: 4,
    float16x2: 4,
    float32: 4,
    uint32: 4,
    sint32: 4,
    'unorm10-10-10-2': 4,
    'unorm8x4-bgra': 4,
    uint16x4: 8,
    sint16x4: 8,
    unorm16x4: 8,
    snorm16x4: 8,
    float16x4: 8,
    float32x2: 8,
    uint32x2: 8,
    sint32x2: 8,
    float32x3: 12,
    uint32x3: 12,
    sint32x3: 12,
    float32x4: 16,
    uint32x4: 16,
    sint32x4: 16,
  });

  const VALID_PRIMITIVE_TOPOLOGIES = new Set([
    'point-list',
    'line-list',
    'line-strip',
    'triangle-list',
    'triangle-strip',
  ]);

  const VALID_BLEND_OPERATIONS = new Set([
    'add',
    'subtract',
    'reverse-subtract',
    'min',
    'max',
  ]);

  const VALID_BLEND_FACTORS = new Set([
    'zero',
    'one',
    'src',
    'one-minus-src',
    'src-alpha',
    'one-minus-src-alpha',
    'dst',
    'one-minus-dst',
    'dst-alpha',
    'one-minus-dst-alpha',
    'src-alpha-saturated',
    'constant',
    'one-minus-constant',
    'src1',
    'one-minus-src1',
    'src1-alpha',
    'one-minus-src1-alpha',
  ]);

  const DUAL_SOURCE_BLEND_FALLBACKS = Object.freeze({
    src1: 'src',
    'one-minus-src1': 'one-minus-src',
    'src1-alpha': 'src-alpha',
    'one-minus-src1-alpha': 'one-minus-src-alpha',
  });

  const VALID_COMPARE_FUNCTIONS = new Set([
    'never',
    'less',
    'equal',
    'less-equal',
    'greater',
    'not-equal',
    'greater-equal',
    'always',
  ]);

  const VALID_STENCIL_OPS = new Set([
    'keep',
    'zero',
    'replace',
    'invert',
    'increment-clamp',
    'decrement-clamp',
    'increment-wrap',
    'decrement-wrap',
  ]);

  const VALID_CULL_MODES = new Set(['none', 'front', 'back']);
  const VALID_FRONT_FACES = new Set(['ccw', 'cw']);
  const VALID_STRIP_INDEX_FORMATS = new Set(['uint16', 'uint32']);

  const DEPTH_ASPECT_FORMATS = new Set([
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);

  // Core WebGPU blendable color target formats (WebGPU "Texture Format Capabilities").
  const BLENDABLE_CORE_FORMATS = new Set([
    'r8unorm',
    'rg8unorm',
    'rgba8unorm',
    'rgba8unorm-srgb',
    'bgra8unorm',
    'bgra8unorm-srgb',
    'rgb10a2unorm',
    'r16float',
    'rg16float',
    'rgba16float',
  ]);

  const FLOAT32_COLOR_FORMATS = new Set(['r32float', 'rg32float', 'rgba32float']);

  const TIER1_BLENDABLE_FORMATS = new Set([
    'r8snorm',
    'rg8snorm',
    'rgba8snorm',
    'r16unorm',
    'rg16unorm',
    'rgba16unorm',
    'r16snorm',
    'rg16snorm',
    'rgba16snorm',
  ]);

  const NON_BLENDABLE_INTEGER_FORMATS = new Set([
    'r8uint',
    'r8sint',
    'rg8uint',
    'rg8sint',
    'rgba8uint',
    'rgba8sint',
    'r16uint',
    'r16sint',
    'rg16uint',
    'rg16sint',
    'rgba16uint',
    'rgba16sint',
    'r32uint',
    'r32sint',
    'rg32uint',
    'rg32sint',
    'rgba32uint',
    'rgba32sint',
    'rgb10a2uint',
  ]);

  const CANONICAL_SRGB_FORMATS = new Set([
    'rgba8unorm-srgb',
    'bgra8unorm-srgb',
    'bc1-rgba-unorm-srgb',
    'bc2-rgba-unorm-srgb',
    'bc3-rgba-unorm-srgb',
    'bc7-rgba-unorm-srgb',
  ]);

  const CANONICAL_NON_SRGB_FORMATS = new Set([
    'r8unorm',
    'r8snorm',
    'r8uint',
    'r8sint',
    'r16unorm',
    'r16snorm',
    'r16uint',
    'r16sint',
    'r16float',
    'rg8unorm',
    'rg8snorm',
    'rg8uint',
    'rg8sint',
    'r32uint',
    'r32sint',
    'r32float',
    'rg16unorm',
    'rg16snorm',
    'rg16uint',
    'rg16sint',
    'rg16float',
    'rgba8unorm',
    'rgba8snorm',
    'rgba8uint',
    'rgba8sint',
    'bgra8unorm',
    'rgb9e5ufloat',
    'rgb10a2uint',
    'rgb10a2unorm',
    'rg11b10ufloat',
    'rg32uint',
    'rg32sint',
    'rg32float',
    'rgba16unorm',
    'rgba16snorm',
    'rgba16uint',
    'rgba16sint',
    'rgba16float',
    'rgba32uint',
    'rgba32sint',
    'rgba32float',
    'stencil8',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
    'bc1-rgba-unorm',
    'bc2-rgba-unorm',
    'bc3-rgba-unorm',
    'bc4-r-unorm',
    'bc4-r-snorm',
    'bc5-rg-unorm',
    'bc5-rg-snorm',
    'bc6h-rgb-ufloat',
    'bc6h-rgb-float',
    'bc7-rgba-unorm',
  ]);

  const CANONICAL_LOWERCASE_FORMATS = new Set([
    ...CANONICAL_SRGB_FORMATS,
    ...CANONICAL_NON_SRGB_FORMATS,
  ]);

  const STAGE_NAME_TO_BIT_MAP = new Map(Object.entries(STAGE_NAME_TO_BIT));
  const VERTEX_FORMAT_BYTE_SIZES_MAP = new Map(Object.entries(VERTEX_FORMAT_BYTE_SIZES));
  const DUAL_SOURCE_BLEND_FALLBACK_MAP = new Map(Object.entries(DUAL_SOURCE_BLEND_FALLBACKS));

  // Canonical W167 fallback sampler descriptors for stages declaring sampler bindings
  // without an explicit static sampler in the root signature.
  const DEFAULT_SAMPLER_DESCRIPTORS = Object.freeze({
    filtering: Object.freeze({
      label: 'fallback-sampler:filtering',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
    }),
    'non-filtering': Object.freeze({
      label: 'fallback-sampler:non-filtering',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
      magFilter: 'nearest',
      minFilter: 'nearest',
      mipmapFilter: 'nearest',
    }),
    comparison: Object.freeze({
      label: 'fallback-sampler:comparison',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      compare: 'less-equal',
    }),
  });

  const DEFAULT_SAMPLER_KIND_ALIASES = Object.freeze({
    filtering: 'filtering',
    linear: 'filtering',
    'linear-clamp': 'filtering',
    linear_clamp: 'filtering',
    bilinear: 'filtering',
    trilinear: 'filtering',
    default: 'filtering',
    'non-filtering': 'non-filtering',
    non_filtering: 'non-filtering',
    nonfiltering: 'non-filtering',
    point: 'non-filtering',
    nearest: 'non-filtering',
    'nearest-clamp': 'non-filtering',
    nearest_clamp: 'non-filtering',
    'point-clamp': 'non-filtering',
    point_clamp: 'non-filtering',
    comparison: 'comparison',
    compare: 'comparison',
    shadow: 'comparison',
    'less-equal': 'comparison',
    less_equal: 'comparison',
    pcf: 'comparison',
  });

  // Canonical G34 fallback profile aliases matching web/workers/shader_fallback_router.js.
  const FALLBACK_PROFILE_ALIASES = Object.freeze({
    default: 'default',
    minimal: 'default',
    fullscreen_triangle_cbv: 'fullscreen_triangle_cbv',
    fullscreen_cbv: 'fullscreen_triangle_cbv',
    'fullscreen-triangle-cbv': 'fullscreen_triangle_cbv',
    'fullscreen-cbv': 'fullscreen_triangle_cbv',
    textured_quad_24b: 'textured_quad_24b',
    textured_24b: 'textured_quad_24b',
    'textured-quad-24b': 'textured_quad_24b',
    'textured-24b': 'textured_quad_24b',
    splash_rect_24b: 'splash_rect_24b',
    'splash-rect-24b': 'splash_rect_24b',
    rectlist_24b: 'splash_rect_24b',
    'rectlist-24b': 'splash_rect_24b',
    frame1_splash_24b: 'splash_rect_24b',
    'frame1-splash-24b': 'splash_rect_24b',
  });

  const FALLBACK_LABEL_RE =
    /^fallback:(default|minimal|fullscreen[_-]triangle[_-]cbv|fullscreen[_-]cbv|textured[_-]quad[_-]24b|textured[_-]24b|splash[_-]rect[_-]24b|rectlist[_-]24b|frame1[_-]splash[_-]24b)(?:[:\s]|$)/i;

  const DEFAULT_SAMPLER_KIND_MAP = new Map(Object.entries(DEFAULT_SAMPLER_KIND_ALIASES));
  const FALLBACK_PROFILE_MAP = new Map(Object.entries(FALLBACK_PROFILE_ALIASES));

  // Preallocated non-reentrant scratch structs for zero-alloc hot hashing & normalization.
  const _fnvScratchState = { hi: 0, lo: 0 };
  const _hashDescriptorState = { hi: 0, lo: 0 };
  const _hashDescriptorSink = { state: _hashDescriptorState, buf: '' };
  let _hashDescriptorBusy = false;
  const _fastKeySink = { state: null, buf: '' };
  let _fastKeyBusy = false;
  const _fastIntHashState = { h1: 0, h2: 0 };
  const _fastHandleHashState = { h1: 0, h2: 0 };
  const _constKeysScratch = [];
  const _canonicalKeysPool = [];
  const MAX_CANONICAL_KEYS_POOL_DEPTH = 16;
  const _canonicalAncestors = new Set();
  let _canonicalAncestorsBusy = false;
  const _blendColorScratch = { component: null, changed: false };
  const _blendAlphaScratch = { component: null, changed: false };
  const _stencilFrontScratch = { face: null, changed: false };
  const _stencilBackScratch = { face: null, changed: false };
  const _dsNormScratch = { depthStencil: null, changed: false };
  const _colorTargetsScratch = { targets: null, changed: false };
  const _vblNormScratch = { buffers: null, changed: false };
  const _vblOptsScratch = {
    fallbackProfile: null,
    vertexStride: undefined,
    maxVertexBuffers: undefined,
    maxVertexAttributes: undefined,
    maxVertexBufferArrayStride: undefined,
  };

  function pushUniqueReason(reasons, reason) {
    if (reasons !== null && !reasons.includes(reason)) {
      reasons.push(reason);
    }
  }

  function hasFallbackLabelPrefix(label) {
    const len = label.length;
    if (len < 9) return false;
    const c0 = label.charCodeAt(0);
    // 'f' (102), 'F' (70), or leading whitespace (<= 32)
    return c0 === 102 || c0 === 70 || c0 <= 32;
  }

  // Canonical Frame-1 24-byte-stride vertex layout (DrawInstanced(3, 1) / textured_quad_24b):
  // @location(0) float32x4 @ offset 0 (16 B) + @location(1) float32x2 @ offset 16 (8 B).
  const FRAME1_VERTEX_LAYOUT_24B = Object.freeze({
    arrayStride: FRAME1_VERTEX_STRIDE_24B,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x4' }),
      Object.freeze({ shaderLocation: 1, offset: 16, format: 'float32x2' }),
    ]),
  });

  // Canonical Frame-1 24-byte-stride splash/UI rectlist vertex layout (splash_rect_24b):
  // @location(0) float32x3 @ offset 0 + @location(1) unorm8x4 @ offset 12 + @location(2) float32x2 @ offset 16.
  const FRAME1_SPLASH_RECT_LAYOUT_24B = Object.freeze({
    arrayStride: FRAME1_VERTEX_STRIDE_24B,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x3' }),
      Object.freeze({ shaderLocation: 1, offset: 12, format: 'unorm8x4' }),
      Object.freeze({ shaderLocation: 2, offset: 16, format: 'float32x2' }),
    ]),
  });

  // Canonical group(0) bind-group layout entries matching G34 fallback WGSL profiles.
  const FALLBACK_BIND_GROUP_ENTRIES = Object.freeze({
    default: Object.freeze([]),
    fullscreen_triangle_cbv: Object.freeze([
      Object.freeze({
        binding: 0,
        visibility: SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT,
        buffer: Object.freeze({
          type: 'uniform',
          hasDynamicOffset: false,
          minBindingSize: FRAME1_CBV_MIN_BINDING_SIZE,
        }),
      }),
    ]),
    textured_quad_24b: Object.freeze([
      Object.freeze({
        binding: 0,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        texture: Object.freeze({
          sampleType: 'float',
          viewDimension: '2d',
          multisampled: false,
        }),
      }),
      Object.freeze({
        binding: 1,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        sampler: Object.freeze({
          type: 'filtering',
        }),
      }),
    ]),
    splash_rect_24b: Object.freeze([
      Object.freeze({
        binding: 0,
        visibility: SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT,
        buffer: Object.freeze({
          type: 'uniform',
          hasDynamicOffset: false,
          minBindingSize: FRAME1_CBV_MIN_BINDING_SIZE,
        }),
      }),
      Object.freeze({
        binding: 1,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        texture: Object.freeze({
          sampleType: 'float',
          viewDimension: '2d',
          multisampled: false,
        }),
      }),
      Object.freeze({
        binding: 2,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        sampler: Object.freeze({
          type: 'filtering',
        }),
      }),
    ]),
  });

  // 64-bit FNV-1a constants matching shaders/src/convert.rs & web/workers/wgsl_pack_loader.js.
  // Computed in pure 32-bit limbs (hi/lo) on the hot path so lookup keys avoid BigInt & TextEncoder allocations.
  const FNV1A_64_INIT_HI = 0xcbf29ce4;
  const FNV1A_64_INIT_LO = 0x84222325;
  const U64_MASK = 0xffffffffffffffffn;
  const WGPK_LABEL_RE = /^wgpk:(?:vertex|fragment|compute):(0x[0-9a-f]{1,16})$/i;

  // Precomputed decimal strings for common small non-negative integers (bindings, locations, strides, masks).
  const SMALL_INT_STRINGS = new Array(257);
  for (let i = 0; i <= 256; i += 1) {
    SMALL_INT_STRINGS[i] = String(i);
  }

  // Precomputed 2-char lowercase hex strings for zero-alloc binary/TypedArray canonicalization.
  const HEX_BYTE_STRINGS = new Array(256);
  for (let i = 0; i < 256; i += 1) {
    HEX_BYTE_STRINGS[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
  }

  function acquireCanonicalKeysArray() {
    return _canonicalKeysPool.length > 0 ? _canonicalKeysPool.pop() : [];
  }

  function releaseCanonicalKeysArray(arr) {
    arr.length = 0;
    if (_canonicalKeysPool.length < MAX_CANONICAL_KEYS_POOL_DEPTH) {
      _canonicalKeysPool.push(arr);
    }
  }

  // WeakMaps for stable identity of opaque WebGPU objects (GPUShaderModule, GPUBindGroupLayout, etc.)
  // and user-registered WGPK/numeric shader module IDs without leaking GC references.
  const registeredObjectIds = new WeakMap();
  const opaqueObjectIds = new WeakMap();
  const fallbackPipelineLayoutProfiles = new WeakMap();
  const gpuHandleFastCache = new WeakMap();
  let nextOpaqueObjectId = 1;
  let shaderModuleRegistryVersion = 0;

  function getRegisteredObjectId(gpuObject) {
    if (!gpuObject || (typeof gpuObject !== 'object' && typeof gpuObject !== 'function')) {
      return undefined;
    }
    return registeredObjectIds.get(gpuObject);
  }

  function setRegisteredObjectId(gpuObject, token) {
    registeredObjectIds.set(gpuObject, token);
    gpuHandleFastCache.delete(gpuObject);
    shaderModuleRegistryVersion += 1;
  }

  function setRegisteredObjectIdDirect(gpuObject, token) {
    registeredObjectIds.set(gpuObject, token);
    gpuHandleFastCache.delete(gpuObject);
  }

  function getShaderModuleRegistryVersion() {
    return shaderModuleRegistryVersion;
  }

  function setFallbackPipelineLayoutProfile(layout, profile) {
    fallbackPipelineLayoutProfiles.set(layout, profile);
  }

  function getFallbackPipelineLayoutProfile(layout) {
    return fallbackPipelineLayoutProfiles.get(layout);
  }

  // Reusable 8-byte scratch view for zero-allocation float64 -> 2x uint32 hashing.
  const FAST_HASH_F64 = new Float64Array(1);
  const FAST_HASH_U32 = new Uint32Array(FAST_HASH_F64.buffer);

  function formatHashHex64(value) {
    return `0x${(value & U64_MASK).toString(16).padStart(16, '0')}`;
  }

  function fnv1a64UpdateByte(state, b) {
    const lo = (state.lo ^ b) >>> 0;
    const hi = state.hi;
    const t0 = (lo & 0xffff) * 0x1b3;
    const t1 = (lo >>> 16) * 0x1b3 + (t0 >>> 16);
    state.lo = (((t1 & 0xffff) << 16) | (t0 & 0xffff)) >>> 0;
    state.hi = (Math.imul(hi, 0x1b3) + ((lo << 8) >>> 0) + (t1 >>> 16)) >>> 0;
  }

  function fnv1a64UpdateString(state, str) {
    let lo = state.lo;
    let hi = state.hi;
    const len = str.length;
    for (let i = 0; i < len; i += 1) {
      let c = str.charCodeAt(i);
      if (c < 0x80) {
        lo = (lo ^ c) >>> 0;
        const t0 = (lo & 0xffff) * 0x1b3;
        const t1 = (lo >>> 16) * 0x1b3 + (t0 >>> 16);
        hi = (Math.imul(hi, 0x1b3) + ((lo << 8) >>> 0) + (t1 >>> 16)) >>> 0;
        lo = (((t1 & 0xffff) << 16) | (t0 & 0xffff)) >>> 0;
      } else {
        // UTF-8 encode code points >= 0x80 (including surrogate pairs) identically to TextEncoder.
        if (c >= 0xd800 && c <= 0xdbff && i + 1 < len) {
          const next = str.charCodeAt(i + 1);
          if (next >= 0xdc00 && next <= 0xdfff) {
            c = 0x10000 + (((c - 0xd800) << 10) | (next - 0xdc00));
            i += 1;
          } else {
            c = 0xfffd;
          }
        } else if (c >= 0xd800 && c <= 0xdfff) {
          c = 0xfffd;
        }
        state.hi = hi;
        state.lo = lo;
        if (c < 0x800) {
          fnv1a64UpdateByte(state, 0xc0 | (c >> 6));
          fnv1a64UpdateByte(state, 0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
          fnv1a64UpdateByte(state, 0xe0 | (c >> 12));
          fnv1a64UpdateByte(state, 0x80 | ((c >> 6) & 0x3f));
          fnv1a64UpdateByte(state, 0x80 | (c & 0x3f));
        } else {
          fnv1a64UpdateByte(state, 0xf0 | (c >> 18));
          fnv1a64UpdateByte(state, 0x80 | ((c >> 12) & 0x3f));
          fnv1a64UpdateByte(state, 0x80 | ((c >> 6) & 0x3f));
          fnv1a64UpdateByte(state, 0x80 | (c & 0x3f));
        }
        hi = state.hi;
        lo = state.lo;
      }
    }
    state.hi = hi;
    state.lo = lo;
  }

  function fnv1a64FinalizeHex(state) {
    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  /**
   * Compute a 64-bit FNV-1a hex digest (`0x` + 16 hex digits) over a UTF-8 string
   * using pure 32-bit arithmetic (zero BigInt or TextEncoder allocations).
   *
   * @param {string} str
   * @returns {string}
   */
  function fnv1a64Hex(str) {
    _fnvScratchState.hi = FNV1A_64_INIT_HI;
    _fnvScratchState.lo = FNV1A_64_INIT_LO;
    fnv1a64UpdateString(_fnvScratchState, typeof str === 'string' ? str : String(str));
    return fnv1a64FinalizeHex(_fnvScratchState);
  }

  function formatCanonicalNumber(n) {
    if (n >= 0 && n <= 256 && (n | 0) === n) {
      return SMALL_INT_STRINGS[n];
    }
    if (Number.isNaN(n)) return 'NaN';
    if (n === Infinity) return 'Inf';
    if (n === -Infinity) return '-Inf';
    return Object.is(n, -0) ? '0' : String(n);
  }

  function emitToken(sink, str) {
    if (sink.state !== null) {
      fnv1a64UpdateString(sink.state, str);
    } else {
      sink.buf += str;
    }
  }

  function emitLenStr(sink, str) {
    emitToken(sink, formatCanonicalNumber(str.length));
    emitToken(sink, ':');
    emitToken(sink, str);
  }

  function normalizeShaderId(id) {
    if (typeof id === 'bigint') {
      return id >= 0n && id <= U64_MASK ? formatHashHex64(id) : `bi:${id.toString(10)}`;
    }
    if (typeof id === 'number') {
      if (!Number.isFinite(id)) {
        throw new RangeError(`Shader module ID must be a finite number, got: ${id}`);
      }
      return `num:${id}`;
    }
    if (typeof id === 'string' && id.length > 0) {
      return `str:${id}`;
    }
    throw new TypeError('Shader module ID must be a BigInt, finite number, or non-empty string');
  }

  function getOpaqueObjectId(obj) {
    let id = opaqueObjectIds.get(obj);
    if (id === undefined) {
      id = nextOpaqueObjectId++;
      opaqueObjectIds.set(obj, id);
    }
    return id;
  }

  function isNativeWebGpuObject(val) {
    if (typeof GPUShaderModule !== 'undefined' && val instanceof GPUShaderModule) return true;
    if (typeof GPUBindGroupLayout !== 'undefined' && val instanceof GPUBindGroupLayout) return true;
    if (typeof GPUPipelineLayout !== 'undefined' && val instanceof GPUPipelineLayout) return true;
    if (typeof GPUSampler !== 'undefined' && val instanceof GPUSampler) return true;
    const tag = Object.prototype.toString.call(val);
    return tag.startsWith('[object GPU');
  }

  function isDuckTypedShaderModule(val) {
    return typeof val.getCompilationInfo === 'function';
  }

  function extractExplicitShaderId(val) {
    if (typeof val.wgpkHash === 'bigint' || typeof val.wgpkHash === 'string' || typeof val.wgpkHash === 'number') {
      return `wgpk:${normalizeShaderId(val.wgpkHash)}`;
    }
    if (typeof val.shaderHash === 'bigint' || typeof val.shaderHash === 'string' || typeof val.shaderHash === 'number') {
      return `sh:${normalizeShaderId(val.shaderHash)}`;
    }
    if (typeof val.hashHex === 'string' && val.hashHex.length > 0) {
      return `hex:${val.hashHex.toLowerCase()}`;
    }
    if (typeof val.hash === 'bigint' || typeof val.hash === 'string' || typeof val.hash === 'number') {
      return `h:${normalizeShaderId(val.hash)}`;
    }
    if (typeof val.shaderId === 'bigint' || typeof val.shaderId === 'string' || typeof val.shaderId === 'number') {
      return `sid:${normalizeShaderId(val.shaderId)}`;
    }
    if (typeof val.moduleId === 'bigint' || typeof val.moduleId === 'string' || typeof val.moduleId === 'number') {
      return `mid:${normalizeShaderId(val.moduleId)}`;
    }
    if (typeof val.label === 'string') {
      const m = WGPK_LABEL_RE.exec(val.label);
      if (m) {
        return `wgpk:0x${m[1].slice(2).toLowerCase().padStart(16, '0')}`;
      }
    }
    return null;
  }

  function hasEnumerableDataKeys(val) {
    for (const k in val) {
      if (!Object.prototype.hasOwnProperty.call(val, k)) continue;
      const v = val[k];
      if (v !== undefined && typeof v !== 'function') {
        return true;
      }
    }
    return false;
  }

  function isPlainRecordObject(val) {
    if (!val || typeof val !== 'object' || Array.isArray(val)) return false;
    if (
      val instanceof Map ||
      val instanceof Set ||
      ArrayBuffer.isView(val) ||
      val instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && val instanceof SharedArrayBuffer)
    ) {
      return false;
    }
    if (registeredObjectIds.has(val) || isDuckTypedShaderModule(val) || isNativeWebGpuObject(val)) {
      return false;
    }
    return true;
  }

  function computeGpuHandleTokenForObject(val) {
    const registered = registeredObjectIds.get(val);
    if (registered !== undefined) {
      return `reg:${registered}`;
    }
    const explicitId = extractExplicitShaderId(val);
    if (explicitId !== null) {
      return `gpu:${explicitId}`;
    }
    if (isDuckTypedShaderModule(val) || isNativeWebGpuObject(val)) {
      return `gpu-oid:${getOpaqueObjectId(val)}`;
    }
    return null;
  }

  function getOrComputeGpuHandleEntry(val) {
    const cached = gpuHandleFastCache.get(val);
    if (
      cached !== undefined &&
      cached.regVer === shaderModuleRegistryVersion &&
      cached.label === val.label &&
      cached.wgpkHash === val.wgpkHash &&
      cached.shaderHash === val.shaderHash &&
      cached.hashHex === val.hashHex &&
      cached.hash === val.hash &&
      cached.shaderId === val.shaderId &&
      cached.moduleId === val.moduleId
    ) {
      return cached;
    }
    const token = computeGpuHandleTokenForObject(val);
    if (token === null) {
      return null;
    }
    _fastHandleHashState.h1 = 0x9e3779b9;
    _fastHandleHashState.h2 = 0x85ebca6b;
    mixFastString(_fastHandleHashState, token);
    const entry = {
      token,
      h1: _fastHandleHashState.h1,
      h2: _fastHandleHashState.h2,
      regVer: shaderModuleRegistryVersion,
      label: val.label,
      wgpkHash: val.wgpkHash,
      shaderHash: val.shaderHash,
      hashHex: val.hashHex,
      hash: val.hash,
      shaderId: val.shaderId,
      moduleId: val.moduleId,
    };
    gpuHandleFastCache.set(val, entry);
    return entry;
  }

  // Resolve a `module` or `layout` slot to a canonical token without allocating key arrays.
  // Reuses `gpuHandleFastCache` on repeated object handles for zero-alloc hot lookups.
  // Returns null if `val` is a structured non-GPU object that needs generic recursive traversal.
  function resolveGpuHandleToken(val) {
    if (val === null) return 'null';
    const t = typeof val;
    if (t === 'string') {
      return val === 'auto' ? 'auto' : `s:${val.length}:${val}`;
    }
    if (t === 'bigint') {
      return `bi:${val.toString(10)}`;
    }
    if (t === 'number') {
      return `n:${formatCanonicalNumber(val)}`;
    }
    if (t !== 'object') {
      return null;
    }
    const entry = getOrComputeGpuHandleEntry(val);
    if (entry !== null) {
      return entry.token;
    }
    if (!hasEnumerableDataKeys(val)) {
      return `gpu-oid:${getOpaqueObjectId(val)}`;
    }
    return null;
  }

  function isFastConstantsObject(obj) {
    if (!isPlainRecordObject(obj)) return false;
    for (const k in obj) {
      if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
      const v = obj[k];
      if (v === undefined || typeof v === 'function') continue;
      if (typeof v !== 'number' && typeof v !== 'boolean') {
        return false;
      }
    }
    return true;
  }

  function emitFastConstants(obj, sink) {
    const keys = _constKeysScratch;
    keys.length = 0;
    try {
      for (const k in obj) {
        if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
        const v = obj[k];
        if (v === undefined || typeof v === 'function') continue;
        keys.push(k);
      }
      if (keys.length > 1) {
        keys.sort();
      }
      emitToken(sink, '|c:');
      emitToken(sink, formatCanonicalNumber(keys.length));
      emitToken(sink, ':[');
      for (let i = 0; i < keys.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        const k = keys[i];
        const v = obj[k];
        emitLenStr(sink, k);
        if (typeof v === 'boolean') {
          emitToken(sink, v ? '=b:1' : '=b:0');
        } else {
          emitToken(sink, '=n:');
          emitToken(sink, formatCanonicalNumber(v));
        }
      }
      emitToken(sink, ']');
    } finally {
      keys.length = 0;
    }
  }

  function isFastVertexAttribute(attr) {
    if (!isPlainRecordObject(attr)) return false;
    for (const k in attr) {
      if (!Object.prototype.hasOwnProperty.call(attr, k)) continue;
      const v = attr[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'format') {
        if (typeof v !== 'string') return false;
      } else if (k === 'offset' || k === 'shaderLocation') {
        if (typeof v !== 'number') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastVertexBuffer(buf) {
    if (buf === null || buf === undefined) return true;
    if (!isPlainRecordObject(buf)) return false;
    for (const k in buf) {
      if (!Object.prototype.hasOwnProperty.call(buf, k)) continue;
      const v = buf[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'arrayStride') {
        if (typeof v !== 'number') return false;
      } else if (k === 'stepMode') {
        if (typeof v !== 'string') return false;
      } else if (k === 'attributes') {
        if (!Array.isArray(v)) return false;
        for (let i = 0; i < v.length; i += 1) {
          if (!isFastVertexAttribute(v[i])) return false;
        }
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastVertexState(vertex) {
    if (!isPlainRecordObject(vertex)) return false;
    for (const k in vertex) {
      if (!Object.prototype.hasOwnProperty.call(vertex, k)) continue;
      const v = vertex[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'module') {
        if (resolveGpuHandleToken(v) === null) return false;
      } else if (k === 'entryPoint') {
        if (typeof v !== 'string') return false;
      } else if (k === 'buffers') {
        if (!Array.isArray(v)) return false;
        for (let i = 0; i < v.length; i += 1) {
          if (!isFastVertexBuffer(v[i])) return false;
        }
      } else if (k === 'constants') {
        if (!isFastConstantsObject(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastBlendComponent(comp) {
    if (!isPlainRecordObject(comp)) return false;
    for (const k in comp) {
      if (!Object.prototype.hasOwnProperty.call(comp, k)) continue;
      const v = comp[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'operation' || k === 'srcFactor' || k === 'dstFactor') {
        if (typeof v !== 'string') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastBlendState(blend) {
    if (blend === null) return true;
    if (!isPlainRecordObject(blend)) return false;
    for (const k in blend) {
      if (!Object.prototype.hasOwnProperty.call(blend, k)) continue;
      const v = blend[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'color' || k === 'alpha') {
        if (!isFastBlendComponent(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastColorTarget(target) {
    if (target === null || target === undefined) return true;
    if (!isPlainRecordObject(target)) return false;
    for (const k in target) {
      if (!Object.prototype.hasOwnProperty.call(target, k)) continue;
      const v = target[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'format') {
        if (typeof v !== 'string') return false;
      } else if (k === 'writeMask') {
        if (typeof v !== 'number') return false;
      } else if (k === 'blend') {
        if (!isFastBlendState(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastFragmentState(fragment) {
    if (!isPlainRecordObject(fragment)) return false;
    for (const k in fragment) {
      if (!Object.prototype.hasOwnProperty.call(fragment, k)) continue;
      const v = fragment[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'module') {
        if (resolveGpuHandleToken(v) === null) return false;
      } else if (k === 'entryPoint') {
        if (typeof v !== 'string') return false;
      } else if (k === 'targets') {
        if (!Array.isArray(v)) return false;
        for (let i = 0; i < v.length; i += 1) {
          if (!isFastColorTarget(v[i])) return false;
        }
      } else if (k === 'constants') {
        if (!isFastConstantsObject(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastPrimitiveState(prim) {
    if (!isPlainRecordObject(prim)) return false;
    for (const k in prim) {
      if (!Object.prototype.hasOwnProperty.call(prim, k)) continue;
      const v = prim[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'topology' || k === 'stripIndexFormat' || k === 'frontFace' || k === 'cullMode') {
        if (typeof v !== 'string') return false;
      } else if (k === 'unclippedDepth') {
        if (typeof v !== 'boolean') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastStencilFace(face) {
    if (!isPlainRecordObject(face)) return false;
    for (const k in face) {
      if (!Object.prototype.hasOwnProperty.call(face, k)) continue;
      const v = face[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'compare' || k === 'failOp' || k === 'depthFailOp' || k === 'passOp') {
        if (typeof v !== 'string') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastDepthStencilState(ds) {
    if (ds === null) return true;
    if (!isPlainRecordObject(ds)) return false;
    for (const k in ds) {
      if (!Object.prototype.hasOwnProperty.call(ds, k)) continue;
      const v = ds[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'format' || k === 'depthCompare') {
        if (typeof v !== 'string') return false;
      } else if (k === 'depthWriteEnabled') {
        if (typeof v !== 'boolean') return false;
      } else if (k === 'stencilFront' || k === 'stencilBack') {
        if (!isFastStencilFace(v)) return false;
      } else if (
        k === 'stencilReadMask' ||
        k === 'stencilWriteMask' ||
        k === 'depthBias' ||
        k === 'depthBiasSlopeScale' ||
        k === 'depthBiasClamp'
      ) {
        if (typeof v !== 'number') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastMultisampleState(ms) {
    if (!isPlainRecordObject(ms)) return false;
    for (const k in ms) {
      if (!Object.prototype.hasOwnProperty.call(ms, k)) continue;
      const v = ms[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'count' || k === 'mask') {
        if (typeof v !== 'number') return false;
      } else if (k === 'alphaToCoverageEnabled') {
        if (typeof v !== 'boolean') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastRenderDescriptor(desc) {
    if (!isPlainRecordObject(desc)) return false;
    if (desc.vertex === undefined || !isFastVertexState(desc.vertex)) {
      return false;
    }
    for (const k in desc) {
      if (!Object.prototype.hasOwnProperty.call(desc, k)) continue;
      const v = desc[k];
      if (v === undefined || typeof v === 'function') continue;
      switch (k) {
        case 'vertex':
          break;
        case 'layout':
          if (resolveGpuHandleToken(v) === null) return false;
          break;
        case 'label':
          if (typeof v !== 'string') return false;
          break;
        case 'fragment':
          if (!isFastFragmentState(v)) return false;
          break;
        case 'primitive':
          if (!isFastPrimitiveState(v)) return false;
          break;
        case 'depthStencil':
          if (!isFastDepthStencilState(v)) return false;
          break;
        case 'multisample':
          if (!isFastMultisampleState(v)) return false;
          break;
        default:
          return false;
      }
    }
    return true;
  }

  function isFastComputeState(compute) {
    if (!isPlainRecordObject(compute)) return false;
    for (const k in compute) {
      if (!Object.prototype.hasOwnProperty.call(compute, k)) continue;
      const v = compute[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'module') {
        if (resolveGpuHandleToken(v) === null) return false;
      } else if (k === 'entryPoint') {
        if (typeof v !== 'string') return false;
      } else if (k === 'constants') {
        if (!isFastConstantsObject(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastComputeDescriptor(desc) {
    if (!isPlainRecordObject(desc)) return false;
    if (desc.compute === undefined || !isFastComputeState(desc.compute)) {
      return false;
    }
    for (const k in desc) {
      if (!Object.prototype.hasOwnProperty.call(desc, k)) continue;
      const v = desc[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'compute') {
        continue;
      } else if (k === 'layout') {
        if (resolveGpuHandleToken(v) === null) return false;
      } else if (k === 'label') {
        if (typeof v !== 'string') return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastBindGroupLayoutEntry(entry) {
    if (!isPlainRecordObject(entry)) return false;
    for (const k in entry) {
      if (!Object.prototype.hasOwnProperty.call(entry, k)) continue;
      const v = entry[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'binding' || k === 'visibility') {
        if (typeof v !== 'number') return false;
      } else if (k === 'buffer') {
        if (!isPlainRecordObject(v)) return false;
        for (const bk in v) {
          if (!Object.prototype.hasOwnProperty.call(v, bk)) continue;
          const bv = v[bk];
          if (bv === undefined || typeof bv === 'function') continue;
          if (bk === 'type') {
            if (typeof bv !== 'string') return false;
          } else if (bk === 'hasDynamicOffset') {
            if (typeof bv !== 'boolean') return false;
          } else if (bk === 'minBindingSize') {
            if (typeof bv !== 'number') return false;
          } else {
            return false;
          }
        }
      } else if (k === 'sampler') {
        if (!isPlainRecordObject(v)) return false;
        for (const sk in v) {
          if (!Object.prototype.hasOwnProperty.call(v, sk)) continue;
          const sv = v[sk];
          if (sv === undefined || typeof sv === 'function') continue;
          if (sk === 'type') {
            if (typeof sv !== 'string') return false;
          } else {
            return false;
          }
        }
      } else if (k === 'texture') {
        if (!isPlainRecordObject(v)) return false;
        for (const tk in v) {
          if (!Object.prototype.hasOwnProperty.call(v, tk)) continue;
          const tv = v[tk];
          if (tv === undefined || typeof tv === 'function') continue;
          if (tk === 'sampleType' || tk === 'viewDimension') {
            if (typeof tv !== 'string') return false;
          } else if (tk === 'multisampled') {
            if (typeof tv !== 'boolean') return false;
          } else {
            return false;
          }
        }
      } else if (k === 'storageTexture') {
        if (!isPlainRecordObject(v)) return false;
        for (const stk in v) {
          if (!Object.prototype.hasOwnProperty.call(v, stk)) continue;
          const stv = v[stk];
          if (stv === undefined || typeof stv === 'function') continue;
          if (stk === 'access' || stk === 'format' || stk === 'viewDimension') {
            if (typeof stv !== 'string') return false;
          } else {
            return false;
          }
        }
      } else if (k === 'externalTexture') {
        if (!isPlainRecordObject(v) || hasEnumerableDataKeys(v)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  function isFastBindGroupLayoutDescriptor(desc) {
    if (!isPlainRecordObject(desc)) return false;
    if (!Array.isArray(desc.entries)) return false;
    for (const k in desc) {
      if (!Object.prototype.hasOwnProperty.call(desc, k)) continue;
      const v = desc[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k === 'entries') {
        continue;
      } else if (k === 'label') {
        if (typeof v !== 'string') return false;
      } else {
        return false;
      }
    }
    for (let i = 0; i < desc.entries.length; i += 1) {
      if (!isFastBindGroupLayoutEntry(desc.entries[i])) return false;
    }
    return true;
  }

  function emitFastBlendComponent(comp, tag, sink) {
    emitToken(sink, tag);
    if (comp.operation !== undefined) {
      emitToken(sink, 'o:');
      emitLenStr(sink, comp.operation);
    }
    if (comp.srcFactor !== undefined) {
      emitToken(sink, ';s:');
      emitLenStr(sink, comp.srcFactor);
    }
    if (comp.dstFactor !== undefined) {
      emitToken(sink, ';d:');
      emitLenStr(sink, comp.dstFactor);
    }
    emitToken(sink, '}');
  }

  function emitFastStencilFace(face, tag, sink) {
    emitToken(sink, tag);
    if (face.compare !== undefined) {
      emitToken(sink, 'c:');
      emitLenStr(sink, face.compare);
    }
    if (face.failOp !== undefined) {
      emitToken(sink, ';f:');
      emitLenStr(sink, face.failOp);
    }
    if (face.depthFailOp !== undefined) {
      emitToken(sink, ';d:');
      emitLenStr(sink, face.depthFailOp);
    }
    if (face.passOp !== undefined) {
      emitToken(sink, ';p:');
      emitLenStr(sink, face.passOp);
    }
    emitToken(sink, '}');
  }

  function emitFastRenderDescriptor(desc, sink) {
    emitToken(sink, 'r');
    if (desc.layout !== undefined) {
      emitToken(sink, '|l:');
      emitLenStr(sink, resolveGpuHandleToken(desc.layout));
    }
    if (desc.label !== undefined) {
      emitToken(sink, '|lbl:');
      emitLenStr(sink, desc.label);
    }

    // Vertex state
    const v = desc.vertex;
    emitToken(sink, '|v:{');
    if (v.module !== undefined) {
      emitToken(sink, 'm:');
      emitLenStr(sink, resolveGpuHandleToken(v.module));
    }
    if (v.entryPoint !== undefined) {
      emitToken(sink, '|ep:');
      emitLenStr(sink, v.entryPoint);
    }
    if (v.buffers !== undefined) {
      const bufs = v.buffers;
      emitToken(sink, '|vb:');
      emitToken(sink, formatCanonicalNumber(bufs.length));
      emitToken(sink, ':[');
      for (let i = 0; i < bufs.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        const b = bufs[i];
        if (b === null) {
          emitToken(sink, 'N');
        } else if (b === undefined) {
          emitToken(sink, 'U');
        } else {
          emitToken(sink, 'B{');
          if (b.arrayStride !== undefined) {
            emitToken(sink, 'as:');
            emitToken(sink, formatCanonicalNumber(b.arrayStride));
          }
          if (b.stepMode !== undefined) {
            emitToken(sink, '|sm:');
            emitLenStr(sink, b.stepMode);
          }
          if (b.attributes !== undefined) {
            const attrs = b.attributes;
            emitToken(sink, '|a:');
            emitToken(sink, formatCanonicalNumber(attrs.length));
            emitToken(sink, ':[');
            for (let j = 0; j < attrs.length; j += 1) {
              if (j > 0) emitToken(sink, ',');
              const a = attrs[j];
              emitToken(sink, '{');
              if (a.shaderLocation !== undefined) {
                emitToken(sink, 'l:');
                emitToken(sink, formatCanonicalNumber(a.shaderLocation));
              }
              if (a.offset !== undefined) {
                emitToken(sink, ';o:');
                emitToken(sink, formatCanonicalNumber(a.offset));
              }
              if (a.format !== undefined) {
                emitToken(sink, ';f:');
                emitLenStr(sink, a.format);
              }
              emitToken(sink, '}');
            }
            emitToken(sink, ']');
          }
          emitToken(sink, '}');
        }
      }
      emitToken(sink, ']');
    }
    if (v.constants !== undefined) {
      emitFastConstants(v.constants, sink);
    }
    emitToken(sink, '}');

    // Fragment state
    if (desc.fragment !== undefined) {
      const f = desc.fragment;
      emitToken(sink, '|f:{');
      if (f.module !== undefined) {
        emitToken(sink, 'm:');
        emitLenStr(sink, resolveGpuHandleToken(f.module));
      }
      if (f.entryPoint !== undefined) {
        emitToken(sink, '|ep:');
        emitLenStr(sink, f.entryPoint);
      }
      if (f.targets !== undefined) {
        const targets = f.targets;
        emitToken(sink, '|t:');
        emitToken(sink, formatCanonicalNumber(targets.length));
        emitToken(sink, ':[');
        for (let i = 0; i < targets.length; i += 1) {
          if (i > 0) emitToken(sink, ',');
          const t = targets[i];
          if (t === null) {
            emitToken(sink, 'N');
          } else if (t === undefined) {
            emitToken(sink, 'U');
          } else {
            emitToken(sink, 'T{');
            if (t.format !== undefined) {
              emitToken(sink, 'f:');
              emitLenStr(sink, t.format);
            }
            if (t.writeMask !== undefined) {
              emitToken(sink, '|wm:');
              emitToken(sink, formatCanonicalNumber(t.writeMask));
            }
            if (t.blend !== undefined) {
              if (t.blend === null) {
                emitToken(sink, '|bl:N');
              } else {
                emitToken(sink, '|bl:{');
                if (t.blend.color !== undefined) {
                  emitFastBlendComponent(t.blend.color, 'c:{', sink);
                }
                if (t.blend.alpha !== undefined) {
                  emitFastBlendComponent(t.blend.alpha, '|a:{', sink);
                }
                emitToken(sink, '}');
              }
            }
            emitToken(sink, '}');
          }
        }
        emitToken(sink, ']');
      }
      if (f.constants !== undefined) {
        emitFastConstants(f.constants, sink);
      }
      emitToken(sink, '}');
    }

    // Primitive state
    if (desc.primitive !== undefined) {
      const p = desc.primitive;
      emitToken(sink, '|p:{');
      if (p.topology !== undefined) {
        emitToken(sink, 'top:');
        emitLenStr(sink, p.topology);
      }
      if (p.stripIndexFormat !== undefined) {
        emitToken(sink, '|sif:');
        emitLenStr(sink, p.stripIndexFormat);
      }
      if (p.frontFace !== undefined) {
        emitToken(sink, '|ff:');
        emitLenStr(sink, p.frontFace);
      }
      if (p.cullMode !== undefined) {
        emitToken(sink, '|cm:');
        emitLenStr(sink, p.cullMode);
      }
      if (p.unclippedDepth !== undefined) {
        emitToken(sink, p.unclippedDepth ? '|ud:1' : '|ud:0');
      }
      emitToken(sink, '}');
    }

    // Depth-stencil state
    if (desc.depthStencil !== undefined) {
      const ds = desc.depthStencil;
      if (ds === null) {
        emitToken(sink, '|ds:N');
      } else {
        emitToken(sink, '|ds:{');
        if (ds.format !== undefined) {
          emitToken(sink, 'f:');
          emitLenStr(sink, ds.format);
        }
        if (ds.depthWriteEnabled !== undefined) {
          emitToken(sink, ds.depthWriteEnabled ? '|dw:1' : '|dw:0');
        }
        if (ds.depthCompare !== undefined) {
          emitToken(sink, '|dc:');
          emitLenStr(sink, ds.depthCompare);
        }
        if (ds.stencilFront !== undefined) {
          emitFastStencilFace(ds.stencilFront, '|sf:{', sink);
        }
        if (ds.stencilBack !== undefined) {
          emitFastStencilFace(ds.stencilBack, '|sb:{', sink);
        }
        if (ds.stencilReadMask !== undefined) {
          emitToken(sink, '|srm:');
          emitToken(sink, formatCanonicalNumber(ds.stencilReadMask));
        }
        if (ds.stencilWriteMask !== undefined) {
          emitToken(sink, '|swm:');
          emitToken(sink, formatCanonicalNumber(ds.stencilWriteMask));
        }
        if (ds.depthBias !== undefined) {
          emitToken(sink, '|db:');
          emitToken(sink, formatCanonicalNumber(ds.depthBias));
        }
        if (ds.depthBiasSlopeScale !== undefined) {
          emitToken(sink, '|dbs:');
          emitToken(sink, formatCanonicalNumber(ds.depthBiasSlopeScale));
        }
        if (ds.depthBiasClamp !== undefined) {
          emitToken(sink, '|dbc:');
          emitToken(sink, formatCanonicalNumber(ds.depthBiasClamp));
        }
        emitToken(sink, '}');
      }
    }

    // Multisample state
    if (desc.multisample !== undefined) {
      const ms = desc.multisample;
      emitToken(sink, '|ms:{');
      if (ms.count !== undefined) {
        emitToken(sink, 'cnt:');
        emitToken(sink, formatCanonicalNumber(ms.count));
      }
      if (ms.mask !== undefined) {
        emitToken(sink, '|msk:');
        emitToken(sink, formatCanonicalNumber(ms.mask));
      }
      if (ms.alphaToCoverageEnabled !== undefined) {
        emitToken(sink, ms.alphaToCoverageEnabled ? '|atc:1' : '|atc:0');
      }
      emitToken(sink, '}');
    }
  }

  function emitFastComputeDescriptor(desc, sink) {
    emitToken(sink, 'c');
    if (desc.layout !== undefined) {
      emitToken(sink, '|l:');
      emitLenStr(sink, resolveGpuHandleToken(desc.layout));
    }
    if (desc.label !== undefined) {
      emitToken(sink, '|lbl:');
      emitLenStr(sink, desc.label);
    }
    const cs = desc.compute;
    emitToken(sink, '|cs:{');
    if (cs.module !== undefined) {
      emitToken(sink, 'm:');
      emitLenStr(sink, resolveGpuHandleToken(cs.module));
    }
    if (cs.entryPoint !== undefined) {
      emitToken(sink, '|ep:');
      emitLenStr(sink, cs.entryPoint);
    }
    if (cs.constants !== undefined) {
      emitFastConstants(cs.constants, sink);
    }
    emitToken(sink, '}');
  }

  function emitFastBindGroupLayoutDescriptor(desc, sink) {
    emitToken(sink, 'bgl');
    if (desc.label !== undefined) {
      emitToken(sink, '|lbl:');
      emitLenStr(sink, desc.label);
    }
    const entries = desc.entries;
    emitToken(sink, '|e:');
    emitToken(sink, formatCanonicalNumber(entries.length));
    emitToken(sink, ':[');
    for (let i = 0; i < entries.length; i += 1) {
      if (i > 0) emitToken(sink, ',');
      const e = entries[i];
      emitToken(sink, '{');
      if (e.binding !== undefined) {
        emitToken(sink, 'b:');
        emitToken(sink, formatCanonicalNumber(e.binding));
      }
      if (e.visibility !== undefined) {
        emitToken(sink, '|v:');
        emitToken(sink, formatCanonicalNumber(e.visibility));
      }
      if (e.buffer !== undefined) {
        const b = e.buffer;
        emitToken(sink, '|buf:{');
        if (b.type !== undefined) {
          emitToken(sink, 't:');
          emitLenStr(sink, b.type);
        }
        if (b.hasDynamicOffset !== undefined) {
          emitToken(sink, b.hasDynamicOffset ? '|do:1' : '|do:0');
        }
        if (b.minBindingSize !== undefined) {
          emitToken(sink, '|mbs:');
          emitToken(sink, formatCanonicalNumber(b.minBindingSize));
        }
        emitToken(sink, '}');
      }
      if (e.sampler !== undefined) {
        emitToken(sink, '|smp:{');
        if (e.sampler.type !== undefined) {
          emitToken(sink, 't:');
          emitLenStr(sink, e.sampler.type);
        }
        emitToken(sink, '}');
      }
      if (e.texture !== undefined) {
        const tx = e.texture;
        emitToken(sink, '|tex:{');
        if (tx.sampleType !== undefined) {
          emitToken(sink, 'st:');
          emitLenStr(sink, tx.sampleType);
        }
        if (tx.viewDimension !== undefined) {
          emitToken(sink, '|vd:');
          emitLenStr(sink, tx.viewDimension);
        }
        if (tx.multisampled !== undefined) {
          emitToken(sink, tx.multisampled ? '|ms:1' : '|ms:0');
        }
        emitToken(sink, '}');
      }
      if (e.storageTexture !== undefined) {
        const st = e.storageTexture;
        emitToken(sink, '|stx:{');
        if (st.access !== undefined) {
          emitToken(sink, 'a:');
          emitLenStr(sink, st.access);
        }
        if (st.format !== undefined) {
          emitToken(sink, '|f:');
          emitLenStr(sink, st.format);
        }
        if (st.viewDimension !== undefined) {
          emitToken(sink, '|vd:');
          emitLenStr(sink, st.viewDimension);
        }
        emitToken(sink, '}');
      }
      if (e.externalTexture !== undefined) {
        emitToken(sink, '|ext:{}');
      }
      emitToken(sink, '}');
    }
    emitToken(sink, ']');
  }

  function canonicalizeToSink(val, keyName, ancestors, sink) {
    if (val === null) {
      emitToken(sink, 'null');
      return;
    }
    const t = typeof val;
    if (t === 'undefined') {
      emitToken(sink, 'undef');
      return;
    }
    if (t === 'boolean') {
      emitToken(sink, val ? 'b:1' : 'b:0');
      return;
    }
    if (t === 'number') {
      emitToken(sink, 'n:');
      emitToken(sink, formatCanonicalNumber(val));
      return;
    }
    if (t === 'bigint') {
      emitToken(sink, 'bi:');
      emitToken(sink, val.toString(10));
      return;
    }
    if (t === 'string') {
      emitToken(sink, 's:');
      emitLenStr(sink, val);
      return;
    }
    if (t === 'symbol') {
      emitToken(sink, 'sym:');
      emitToken(sink, String(val.description || ''));
      return;
    }
    if (t === 'function') {
      emitToken(sink, 'fn');
      return;
    }

    // Check registered GPU resource / shader module IDs first.
    const registered = registeredObjectIds.get(val);
    if (registered !== undefined) {
      emitToken(sink, 'reg:');
      emitToken(sink, registered);
      return;
    }

    // Handle native/opaque WebGPU objects and shader modules before walking keys.
    const isShaderOrLayoutSlot = keyName === 'module' || keyName === 'layout';
    const isGpuHandle = isDuckTypedShaderModule(val) || isNativeWebGpuObject(val);
    if (isGpuHandle || isShaderOrLayoutSlot) {
      const explicitId = extractExplicitShaderId(val);
      if (explicitId !== null) {
        emitToken(sink, 'gpu:');
        emitToken(sink, explicitId);
        return;
      }
      if (isGpuHandle || !hasEnumerableDataKeys(val)) {
        emitToken(sink, 'gpu-oid:');
        emitToken(sink, formatCanonicalNumber(getOpaqueObjectId(val)));
        return;
      }
    }

    if (ancestors.has(val)) {
      throw new TypeError('Circular reference detected in WebGPU descriptor');
    }

    if (Array.isArray(val)) {
      ancestors.add(val);
      emitToken(sink, 'a:');
      emitToken(sink, formatCanonicalNumber(val.length));
      emitToken(sink, ':[');
      for (let i = 0; i < val.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        canonicalizeToSink(val[i], null, ancestors, sink);
      }
      emitToken(sink, ']');
      ancestors.delete(val);
      return;
    }

    if (ArrayBuffer.isView(val)) {
      const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
      const ctorName = val.constructor ? val.constructor.name : 'View';
      emitToken(sink, 'bin:');
      emitToken(sink, ctorName);
      emitToken(sink, ':');
      emitToken(sink, formatCanonicalNumber(bytes.byteLength));
      emitToken(sink, ':');
      for (let i = 0; i < bytes.length; i += 1) {
        emitToken(sink, HEX_BYTE_STRINGS[bytes[i]]);
      }
      return;
    }

    if (
      val instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && val instanceof SharedArrayBuffer)
    ) {
      const bytes = new Uint8Array(val);
      emitToken(sink, 'ab:');
      emitToken(sink, formatCanonicalNumber(bytes.byteLength));
      emitToken(sink, ':');
      for (let i = 0; i < bytes.length; i += 1) {
        emitToken(sink, HEX_BYTE_STRINGS[bytes[i]]);
      }
      return;
    }

    if (val instanceof Set) {
      ancestors.add(val);
      const items = [];
      for (const item of val) {
        const subSink = { state: null, buf: '' };
        canonicalizeToSink(item, null, ancestors, subSink);
        items.push(subSink.buf);
      }
      ancestors.delete(val);
      items.sort();
      emitToken(sink, 'set:');
      emitToken(sink, formatCanonicalNumber(items.length));
      emitToken(sink, ':[');
      for (let i = 0; i < items.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        emitToken(sink, items[i]);
      }
      emitToken(sink, ']');
      return;
    }

    if (val instanceof Map) {
      ancestors.add(val);
      const pairs = [];
      for (const [k, v] of val.entries()) {
        const kSink = { state: null, buf: '' };
        const vSink = { state: null, buf: '' };
        canonicalizeToSink(k, null, ancestors, kSink);
        canonicalizeToSink(v, null, ancestors, vSink);
        pairs.push(`${kSink.buf}=>${vSink.buf}`);
      }
      ancestors.delete(val);
      pairs.sort();
      emitToken(sink, 'map:');
      emitToken(sink, formatCanonicalNumber(pairs.length));
      emitToken(sink, ':{');
      for (let i = 0; i < pairs.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        emitToken(sink, pairs[i]);
      }
      emitToken(sink, '}');
      return;
    }

    // Plain/structured object: sort own defined keys lexicographically via pooled scratch array
    // (zero Object.keys allocation) for insertion-order invariance.
    ancestors.add(val);
    const keys = acquireCanonicalKeysArray();
    try {
      for (const k in val) {
        if (!Object.prototype.hasOwnProperty.call(val, k)) continue;
        const v = val[k];
        if (v !== undefined && typeof v !== 'function') {
          keys.push(k);
        }
      }
      if (keys.length > 1) {
        keys.sort();
      }
      emitToken(sink, 'o:');
      emitToken(sink, formatCanonicalNumber(keys.length));
      emitToken(sink, ':{');
      for (let i = 0; i < keys.length; i += 1) {
        if (i > 0) emitToken(sink, ',');
        const k = keys[i];
        emitLenStr(sink, k);
        emitToken(sink, '=');
        canonicalizeToSink(val[k], k, ancestors, sink);
      }
      emitToken(sink, '}');
    } finally {
      releaseCanonicalKeysArray(keys);
      ancestors.delete(val);
    }
  }

  function emitDescriptorToSink(obj, sink) {
    if (isFastRenderDescriptor(obj)) {
      emitFastRenderDescriptor(obj, sink);
      return;
    }
    if (isFastComputeDescriptor(obj)) {
      emitFastComputeDescriptor(obj, sink);
      return;
    }
    if (isFastBindGroupLayoutDescriptor(obj)) {
      emitFastBindGroupLayoutDescriptor(obj, sink);
      return;
    }
    if (_canonicalAncestorsBusy) {
      canonicalizeToSink(obj, null, new Set(), sink);
      return;
    }
    _canonicalAncestorsBusy = true;
    _canonicalAncestors.clear();
    try {
      canonicalizeToSink(obj, null, _canonicalAncestors, sink);
    } finally {
      _canonicalAncestors.clear();
      _canonicalAncestorsBusy = false;
    }
  }

  /**
   * Build a compact, deterministic, 100% injective string key directly from WebGPU pipeline or
   * bind-group-layout descriptor fields without `JSON.stringify` or `Object.keys().sort()` on the
   * hot path. Covers color targets, blend state, depth/stencil, primitive topology, vertex layout,
   * multisample state, pipeline layout, and shader hashes/IDs; falls back cleanly for arbitrary JS
   * descriptors. Satisfies `fnv1a64Hex(buildFastPipelineKey(desc)) === hashDescriptorKey(desc)`.
   *
   * @param {unknown} descriptor
   * @returns {string}
   */
  function buildFastPipelineKey(descriptor) {
    if (_fastKeyBusy) {
      const sink = { state: null, buf: '' };
      emitDescriptorToSink(descriptor, sink);
      return sink.buf;
    }
    _fastKeyBusy = true;
    _fastKeySink.buf = '';
    try {
      emitDescriptorToSink(descriptor, _fastKeySink);
      return _fastKeySink.buf;
    } finally {
      _fastKeySink.buf = '';
      _fastKeyBusy = false;
    }
  }

  /**
   * Compute a deterministic canonical FNV-1a 64-bit hex hash (`0x` + 16 hex digits)
   * for any WebGPU descriptor or nested JS value, independent of object key insertion order.
   * Uses a zero-`JSON.stringify`, zero-`Object.keys().sort()`, zero-`BigInt`, zero-`TextEncoder`
   * direct field streamer for standard render/compute/bind-group-layout descriptors, and supports
   * `BigInt`, nested arrays/objects, TypedArrays, `Map`/`Set`, opaque `GPUShaderModule`s,
   * and WGPK shader hashes.
   *
   * @param {unknown} obj
   * @returns {string}
   */
  function hashDescriptorKey(obj) {
    if (_hashDescriptorBusy) {
      const state = { hi: FNV1A_64_INIT_HI, lo: FNV1A_64_INIT_LO };
      emitDescriptorToSink(obj, { state, buf: '' });
      return fnv1a64FinalizeHex(state);
    }
    _hashDescriptorBusy = true;
    _hashDescriptorState.hi = FNV1A_64_INIT_HI;
    _hashDescriptorState.lo = FNV1A_64_INIT_LO;
    _hashDescriptorSink.state = _hashDescriptorState;
    try {
      emitDescriptorToSink(obj, _hashDescriptorSink);
      return fnv1a64FinalizeHex(_hashDescriptorState);
    } finally {
      _hashDescriptorBusy = false;
    }
  }

  // --- W281: Fast-Path Integer Hash & Structural Descriptor Snapshot Helpers ---

  const FAST_HASH_AUTO_HANDLE = Object.freeze({
    token: 'auto',
    h1: 0x6175746f,
    h2: 0x2f6a1b93,
  });

  function mixFastInt(state, x) {
    const v = x | 0;
    state.h1 = Math.imul(state.h1 ^ v, 0x85ebca6b) >>> 0;
    state.h2 = Math.imul(state.h2 ^ ((v >>> 16) | (v << 16)), 0xc2b2ae35) >>> 0;
  }

  function mixFastNumber(state, n) {
    const normalized = n === 0 ? 0 : n;
    if ((normalized | 0) === normalized) {
      mixFastInt(state, normalized);
      return;
    }
    FAST_HASH_F64[0] = normalized;
    mixFastInt(state, FAST_HASH_U32[0]);
    mixFastInt(state, FAST_HASH_U32[1]);
  }

  function mixFastString(state, str) {
    const len = str.length;
    let h1 = Math.imul(state.h1 ^ len, 0x85ebca6b) >>> 0;
    let h2 = Math.imul(state.h2 ^ len, 0xc2b2ae35) >>> 0;
    for (let i = 0; i < len; i += 1) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ ((c + i) | 0), 0x27d4eb2d) >>> 0;
    }
    state.h1 = h1;
    state.h2 = h2;
  }

  function finalizeFastHash53(state) {
    const hi21 = (state.h1 ^ (state.h1 >>> 16)) & 0x1fffff;
    const lo32 = (state.h2 ^ (state.h2 >>> 15)) >>> 0;
    return hi21 * 0x100000000 + lo32;
  }

  function resolveGpuHandleFast(val) {
    if (val === 'auto') {
      return FAST_HASH_AUTO_HANDLE;
    }
    if (val === null || val === undefined) {
      return null;
    }
    const t = typeof val;
    if (t === 'object' || t === 'function') {
      const entry = getOrComputeGpuHandleEntry(val);
      if (entry !== null) {
        return entry;
      }
      if (t === 'object' && !hasEnumerableDataKeys(val)) {
        const token = `gpu-oid:${getOpaqueObjectId(val)}`;
        _fastHandleHashState.h1 = 0x9e3779b9;
        _fastHandleHashState.h2 = 0x85ebca6b;
        mixFastString(_fastHandleHashState, token);
        return { token, h1: _fastHandleHashState.h1, h2: _fastHandleHashState.h2 };
      }
      return null;
    }
    const token = resolveGpuHandleToken(val);
    if (token === null) {
      return null;
    }
    _fastHandleHashState.h1 = 0x9e3779b9;
    _fastHandleHashState.h2 = 0x85ebca6b;
    mixFastString(_fastHandleHashState, token);
    return { token, h1: _fastHandleHashState.h1, h2: _fastHandleHashState.h2 };
  }

  function mixFastGpuHandle(state, handleFast) {
    mixFastInt(state, handleFast.h1);
    mixFastInt(state, handleFast.h2);
  }

  function isLikelyFallbackModule(mod) {
    if (!mod || typeof mod !== 'object') {
      return false;
    }
    if (
      mod.isFallback === true ||
      mod.source === 'builtin' ||
      (typeof mod.fallbackProfile === 'string' && mod.fallbackProfile.length > 0) ||
      (typeof mod.profile === 'string' && mod.profile.length > 0)
    ) {
      return true;
    }
    if (
      typeof mod.label === 'string' &&
      hasFallbackLabelPrefix(mod.label) &&
      FALLBACK_LABEL_RE.test(mod.label.trim())
    ) {
      return true;
    }
    return false;
  }

  function gpuHandlesMatch(actual, expectedRef, expectedToken) {
    if (actual === expectedRef) {
      return true;
    }
    const fast = resolveGpuHandleFast(actual);
    return fast !== null && fast.token === expectedToken;
  }

  function hashAndValidateBlendComponent(comp, tag, state) {
    if (!isPlainRecordObject(comp)) return false;
    for (const k in comp) {
      if (!Object.prototype.hasOwnProperty.call(comp, k)) continue;
      const v = comp[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k !== 'operation' && k !== 'srcFactor' && k !== 'dstFactor') return false;
      if (typeof v !== 'string') return false;
    }
    mixFastInt(state, tag);
    if (comp.operation !== undefined) {
      mixFastInt(state, 0x31);
      mixFastString(state, comp.operation);
    }
    if (comp.srcFactor !== undefined) {
      mixFastInt(state, 0x32);
      mixFastString(state, comp.srcFactor);
    }
    if (comp.dstFactor !== undefined) {
      mixFastInt(state, 0x33);
      mixFastString(state, comp.dstFactor);
    }
    return true;
  }

  function hashAndValidateStencilFace(face, tag, state) {
    if (!isPlainRecordObject(face)) return false;
    for (const k in face) {
      if (!Object.prototype.hasOwnProperty.call(face, k)) continue;
      const v = face[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k !== 'compare' && k !== 'failOp' && k !== 'depthFailOp' && k !== 'passOp') return false;
      if (typeof v !== 'string') return false;
    }
    mixFastInt(state, tag);
    if (face.compare !== undefined) {
      mixFastInt(state, 0x41);
      mixFastString(state, face.compare);
    }
    if (face.failOp !== undefined) {
      mixFastInt(state, 0x42);
      mixFastString(state, face.failOp);
    }
    if (face.depthFailOp !== undefined) {
      mixFastInt(state, 0x43);
      mixFastString(state, face.depthFailOp);
    }
    if (face.passOp !== undefined) {
      mixFastInt(state, 0x44);
      mixFastString(state, face.passOp);
    }
    return true;
  }

  function hashAndValidateConstants(obj, tag, state) {
    if (!isPlainRecordObject(obj)) return false;
    const keys = _constKeysScratch;
    keys.length = 0;
    try {
      for (const k in obj) {
        if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
        const v = obj[k];
        if (v === undefined || typeof v === 'function') continue;
        if (typeof v === 'number') {
          if (!Number.isFinite(v)) return false;
        } else if (typeof v !== 'boolean') {
          return false;
        }
        keys.push(k);
      }
      if (keys.length > 1) {
        keys.sort();
      }
      mixFastInt(state, tag);
      mixFastInt(state, keys.length);
      for (let i = 0; i < keys.length; i += 1) {
        const k = keys[i];
        const v = obj[k];
        mixFastString(state, k);
        if (typeof v === 'boolean') {
          mixFastInt(state, v ? 0x51 : 0x50);
        } else {
          mixFastInt(state, 0x52);
          mixFastNumber(state, v);
        }
      }
      return true;
    } finally {
      keys.length = 0;
    }
  }

  /**
   * Single-pass, zero-allocation, key-order-invariant 53-bit integer hash for standard
   * `GPURenderPipelineDescriptor` objects. Returns `null` for non-standard, fallback, or
   * unnormalized descriptors so callers fall back safely to canonical normalization/hashing.
   *
   * @param {unknown} desc
   * @returns {number | null}
   */
  function computeFastRenderIntHash(desc) {
    if (!isPlainRecordObject(desc)) return null;
    if (desc.layout === undefined || desc.layout === null) return null;
    if (desc.depthStencil === null) return null;
    if (desc.vertex === undefined || !isPlainRecordObject(desc.vertex)) return null;

    // Validate top-level keys (strict WebGPU GPURenderPipelineDescriptor subset).
    for (const k in desc) {
      if (!Object.prototype.hasOwnProperty.call(desc, k)) continue;
      const v = desc[k];
      if (v === undefined || typeof v === 'function') continue;
      if (
        k !== 'layout' &&
        k !== 'label' &&
        k !== 'vertex' &&
        k !== 'fragment' &&
        k !== 'primitive' &&
        k !== 'depthStencil' &&
        k !== 'multisample'
      ) {
        return null;
      }
    }

    const layoutFast = resolveGpuHandleFast(desc.layout);
    if (layoutFast === null) return null;

    const state = _fastIntHashState;
    state.h1 = 0x52454e44;
    state.h2 = 0x13579bdf;
    mixFastInt(state, 0x101);
    mixFastGpuHandle(state, layoutFast);

    if (desc.label !== undefined) {
      if (typeof desc.label !== 'string') return null;
      mixFastInt(state, 0x102);
      mixFastString(state, desc.label);
    }

    // Vertex state
    const v = desc.vertex;
    for (const vk in v) {
      if (!Object.prototype.hasOwnProperty.call(v, vk)) continue;
      const vv = v[vk];
      if (vv === undefined || typeof vv === 'function') continue;
      if (vk === 'module' || vk === 'entryPoint' || vk === 'buffers' || vk === 'constants') {
        continue;
      }
      return null;
    }
    mixFastInt(state, 0x200);
    if (v.module !== undefined) {
      if (isLikelyFallbackModule(v.module)) return null;
      const vsFast = resolveGpuHandleFast(v.module);
      if (vsFast === null) return null;
      mixFastInt(state, 0x201);
      mixFastGpuHandle(state, vsFast);
    }
    if (v.entryPoint !== undefined) {
      if (typeof v.entryPoint !== 'string') return null;
      mixFastInt(state, 0x202);
      mixFastString(state, v.entryPoint);
    }
    if (v.buffers !== undefined) {
      if (!Array.isArray(v.buffers)) return null;
      const bufs = v.buffers;
      mixFastInt(state, 0x203);
      mixFastInt(state, bufs.length);
      for (let i = 0; i < bufs.length; i += 1) {
        const b = bufs[i];
        if (b === null) {
          mixFastInt(state, 0x210);
          continue;
        }
        if (b === undefined) {
          mixFastInt(state, 0x211);
          continue;
        }
        if (!isPlainRecordObject(b)) return null;
        for (const bk in b) {
          if (!Object.prototype.hasOwnProperty.call(b, bk)) continue;
          const bv = b[bk];
          if (bv === undefined || typeof bv === 'function') continue;
          if (bk !== 'arrayStride' && bk !== 'stepMode' && bk !== 'attributes') return null;
        }
        mixFastInt(state, 0x212);
        if (b.arrayStride !== undefined) {
          if (typeof b.arrayStride !== 'number' || !Number.isFinite(b.arrayStride)) return null;
          mixFastInt(state, 0x213);
          mixFastNumber(state, b.arrayStride);
        }
        if (b.stepMode !== undefined) {
          if (typeof b.stepMode !== 'string') return null;
          mixFastInt(state, 0x214);
          mixFastString(state, b.stepMode);
        }
        if (b.attributes !== undefined) {
          if (!Array.isArray(b.attributes)) return null;
          const attrs = b.attributes;
          mixFastInt(state, 0x215);
          mixFastInt(state, attrs.length);
          for (let j = 0; j < attrs.length; j += 1) {
            const a = attrs[j];
            if (!isPlainRecordObject(a)) return null;
            for (const ak in a) {
              if (!Object.prototype.hasOwnProperty.call(a, ak)) continue;
              const av = a[ak];
              if (av === undefined || typeof av === 'function') continue;
              if (ak !== 'shaderLocation' && ak !== 'offset' && ak !== 'format') return null;
            }
            mixFastInt(state, 0x220);
            if (a.shaderLocation !== undefined) {
              if (typeof a.shaderLocation !== 'number' || !Number.isFinite(a.shaderLocation)) {
                return null;
              }
              mixFastInt(state, 0x221);
              mixFastNumber(state, a.shaderLocation);
            }
            if (a.offset !== undefined) {
              if (typeof a.offset !== 'number' || !Number.isFinite(a.offset)) return null;
              mixFastInt(state, 0x222);
              mixFastNumber(state, a.offset);
            }
            if (a.format !== undefined) {
              if (typeof a.format !== 'string') return null;
              mixFastInt(state, 0x223);
              mixFastString(state, a.format);
            }
          }
        }
      }
    }
    if (v.constants !== undefined) {
      if (!hashAndValidateConstants(v.constants, 0x204, state)) return null;
    }

    // Fragment state
    if (desc.fragment !== undefined) {
      const f = desc.fragment;
      if (!isPlainRecordObject(f)) return null;
      if (!Array.isArray(f.targets) || f.targets.length === 0) return null;
      for (const fk in f) {
        if (!Object.prototype.hasOwnProperty.call(f, fk)) continue;
        const fv = f[fk];
        if (fv === undefined || typeof fv === 'function') continue;
        if (fk === 'module' || fk === 'entryPoint' || fk === 'targets' || fk === 'constants') {
          continue;
        }
        return null;
      }
      mixFastInt(state, 0x300);
      if (f.module !== undefined) {
        if (isLikelyFallbackModule(f.module)) return null;
        const fsFast = resolveGpuHandleFast(f.module);
        if (fsFast === null) return null;
        mixFastInt(state, 0x301);
        mixFastGpuHandle(state, fsFast);
      }
      if (f.entryPoint !== undefined) {
        if (typeof f.entryPoint !== 'string') return null;
        mixFastInt(state, 0x302);
        mixFastString(state, f.entryPoint);
      }
      const targets = f.targets;
      mixFastInt(state, 0x303);
      mixFastInt(state, targets.length);
      for (let i = 0; i < targets.length; i += 1) {
        const t = targets[i];
        if (t === null) {
          mixFastInt(state, 0x310);
          continue;
        }
        if (t === undefined || !isPlainRecordObject(t)) return null;
        if (t.blend === null) return null;
        for (const tk in t) {
          if (!Object.prototype.hasOwnProperty.call(t, tk)) continue;
          const tv = t[tk];
          if (tv === undefined || typeof tv === 'function') continue;
          if (tk !== 'format' && tk !== 'writeMask' && tk !== 'blend') return null;
        }
        mixFastInt(state, 0x312);
        if (t.format !== undefined) {
          if (typeof t.format !== 'string') return null;
          mixFastInt(state, 0x313);
          mixFastString(state, t.format);
        }
        if (t.writeMask !== undefined) {
          if (typeof t.writeMask !== 'number' || !Number.isFinite(t.writeMask)) return null;
          mixFastInt(state, 0x314);
          mixFastNumber(state, t.writeMask);
        }
        if (t.blend !== undefined) {
          if (!isPlainRecordObject(t.blend)) return null;
          for (const blk in t.blend) {
            if (!Object.prototype.hasOwnProperty.call(t.blend, blk)) continue;
            const blv = t.blend[blk];
            if (blv === undefined || typeof blv === 'function') continue;
            if (blk !== 'color' && blk !== 'alpha') return null;
          }
          mixFastInt(state, 0x315);
          if (t.blend.color !== undefined) {
            if (!hashAndValidateBlendComponent(t.blend.color, 0x316, state)) return null;
          }
          if (t.blend.alpha !== undefined) {
            if (!hashAndValidateBlendComponent(t.blend.alpha, 0x317, state)) return null;
          }
        }
      }
      if (f.constants !== undefined) {
        if (!hashAndValidateConstants(f.constants, 0x304, state)) return null;
      }
    }

    // Primitive state
    if (desc.primitive !== undefined) {
      const p = desc.primitive;
      if (!isPlainRecordObject(p)) return null;
      for (const pk in p) {
        if (!Object.prototype.hasOwnProperty.call(p, pk)) continue;
        const pv = p[pk];
        if (pv === undefined || typeof pv === 'function') continue;
        if (
          pk !== 'topology' &&
          pk !== 'stripIndexFormat' &&
          pk !== 'frontFace' &&
          pk !== 'cullMode' &&
          pk !== 'unclippedDepth'
        ) {
          return null;
        }
      }
      mixFastInt(state, 0x400);
      if (p.topology !== undefined) {
        if (typeof p.topology !== 'string') return null;
        mixFastInt(state, 0x401);
        mixFastString(state, p.topology);
      }
      if (p.stripIndexFormat !== undefined) {
        if (typeof p.stripIndexFormat !== 'string') return null;
        mixFastInt(state, 0x402);
        mixFastString(state, p.stripIndexFormat);
      }
      if (p.frontFace !== undefined) {
        if (typeof p.frontFace !== 'string') return null;
        mixFastInt(state, 0x403);
        mixFastString(state, p.frontFace);
      }
      if (p.cullMode !== undefined) {
        if (typeof p.cullMode !== 'string') return null;
        mixFastInt(state, 0x404);
        mixFastString(state, p.cullMode);
      }
      if (p.unclippedDepth !== undefined) {
        if (typeof p.unclippedDepth !== 'boolean') return null;
        mixFastInt(state, p.unclippedDepth ? 0x405 : 0x406);
      }
    }

    // Depth-stencil state
    if (desc.depthStencil !== undefined) {
      const ds = desc.depthStencil;
      if (!isPlainRecordObject(ds)) return null;
      for (const dk in ds) {
        if (!Object.prototype.hasOwnProperty.call(ds, dk)) continue;
        const dv = ds[dk];
        if (dv === undefined || typeof dv === 'function') continue;
        if (
          dk !== 'format' &&
          dk !== 'depthWriteEnabled' &&
          dk !== 'depthCompare' &&
          dk !== 'stencilFront' &&
          dk !== 'stencilBack' &&
          dk !== 'stencilReadMask' &&
          dk !== 'stencilWriteMask' &&
          dk !== 'depthBias' &&
          dk !== 'depthBiasSlopeScale' &&
          dk !== 'depthBiasClamp'
        ) {
          return null;
        }
      }
      mixFastInt(state, 0x500);
      if (ds.format !== undefined) {
        if (typeof ds.format !== 'string') return null;
        mixFastInt(state, 0x501);
        mixFastString(state, ds.format);
      }
      if (ds.depthWriteEnabled !== undefined) {
        if (typeof ds.depthWriteEnabled !== 'boolean') return null;
        mixFastInt(state, ds.depthWriteEnabled ? 0x502 : 0x503);
      }
      if (ds.depthCompare !== undefined) {
        if (typeof ds.depthCompare !== 'string') return null;
        mixFastInt(state, 0x504);
        mixFastString(state, ds.depthCompare);
      }
      if (ds.stencilFront !== undefined) {
        if (!hashAndValidateStencilFace(ds.stencilFront, 0x505, state)) return null;
      }
      if (ds.stencilBack !== undefined) {
        if (!hashAndValidateStencilFace(ds.stencilBack, 0x506, state)) return null;
      }
      if (ds.stencilReadMask !== undefined) {
        if (typeof ds.stencilReadMask !== 'number' || !Number.isFinite(ds.stencilReadMask)) {
          return null;
        }
        mixFastInt(state, 0x507);
        mixFastNumber(state, ds.stencilReadMask);
      }
      if (ds.stencilWriteMask !== undefined) {
        if (typeof ds.stencilWriteMask !== 'number' || !Number.isFinite(ds.stencilWriteMask)) {
          return null;
        }
        mixFastInt(state, 0x508);
        mixFastNumber(state, ds.stencilWriteMask);
      }
      if (ds.depthBias !== undefined) {
        if (typeof ds.depthBias !== 'number' || !Number.isFinite(ds.depthBias)) return null;
        mixFastInt(state, 0x509);
        mixFastNumber(state, ds.depthBias);
      }
      if (ds.depthBiasSlopeScale !== undefined) {
        if (
          typeof ds.depthBiasSlopeScale !== 'number' ||
          !Number.isFinite(ds.depthBiasSlopeScale)
        ) {
          return null;
        }
        mixFastInt(state, 0x50a);
        mixFastNumber(state, ds.depthBiasSlopeScale);
      }
      if (ds.depthBiasClamp !== undefined) {
        if (typeof ds.depthBiasClamp !== 'number' || !Number.isFinite(ds.depthBiasClamp)) {
          return null;
        }
        mixFastInt(state, 0x50b);
        mixFastNumber(state, ds.depthBiasClamp);
      }
    }

    // Multisample state
    if (desc.multisample !== undefined) {
      const ms = desc.multisample;
      if (!isPlainRecordObject(ms)) return null;
      for (const mk in ms) {
        if (!Object.prototype.hasOwnProperty.call(ms, mk)) continue;
        const mv = ms[mk];
        if (mv === undefined || typeof mv === 'function') continue;
        if (mk !== 'count' && mk !== 'mask' && mk !== 'alphaToCoverageEnabled') return null;
      }
      mixFastInt(state, 0x600);
      if (ms.count !== undefined) {
        if (typeof ms.count !== 'number' || !Number.isFinite(ms.count)) return null;
        mixFastInt(state, 0x601);
        mixFastNumber(state, ms.count);
      }
      if (ms.mask !== undefined) {
        if (typeof ms.mask !== 'number' || !Number.isFinite(ms.mask)) return null;
        mixFastInt(state, 0x602);
        mixFastNumber(state, ms.mask);
      }
      if (ms.alphaToCoverageEnabled !== undefined) {
        if (typeof ms.alphaToCoverageEnabled !== 'boolean') return null;
        mixFastInt(state, ms.alphaToCoverageEnabled ? 0x603 : 0x604);
      }
    }

    return finalizeFastHash53(state);
  }

  /**
   * Single-pass, zero-allocation, key-order-invariant 53-bit integer hash for standard
   * `GPUComputePipelineDescriptor` objects.
   *
   * @param {unknown} desc
   * @returns {number | null}
   */
  function computeFastComputeIntHash(desc) {
    if (!isPlainRecordObject(desc)) return null;
    if (desc.layout === undefined || desc.layout === null) return null;
    if (desc.compute === undefined || !isPlainRecordObject(desc.compute)) return null;

    for (const k in desc) {
      if (!Object.prototype.hasOwnProperty.call(desc, k)) continue;
      const v = desc[k];
      if (v === undefined || typeof v === 'function') continue;
      if (k !== 'layout' && k !== 'label' && k !== 'compute') return null;
    }

    const layoutFast = resolveGpuHandleFast(desc.layout);
    if (layoutFast === null) return null;

    const cs = desc.compute;
    for (const ck in cs) {
      if (!Object.prototype.hasOwnProperty.call(cs, ck)) continue;
      const cv = cs[ck];
      if (cv === undefined || typeof cv === 'function') continue;
      if (ck !== 'module' && ck !== 'entryPoint' && ck !== 'constants') return null;
    }

    const state = _fastIntHashState;
    state.h1 = 0x434f4d50;
    state.h2 = 0x2468ace0;
    mixFastInt(state, 0x701);
    mixFastGpuHandle(state, layoutFast);

    if (desc.label !== undefined) {
      if (typeof desc.label !== 'string') return null;
      mixFastInt(state, 0x702);
      mixFastString(state, desc.label);
    }
    if (cs.module !== undefined) {
      const csFast = resolveGpuHandleFast(cs.module);
      if (csFast === null) return null;
      mixFastInt(state, 0x703);
      mixFastGpuHandle(state, csFast);
    }
    if (cs.entryPoint !== undefined) {
      if (typeof cs.entryPoint !== 'string') return null;
      mixFastInt(state, 0x704);
      mixFastString(state, cs.entryPoint);
    }
    if (cs.constants !== undefined) {
      if (!hashAndValidateConstants(cs.constants, 0x705, state)) return null;
    }

    return finalizeFastHash53(state);
  }

  /**
   * Compute a fast 53-bit integer hash for a standard WebGPU render or compute pipeline
   * descriptor without string serialization, or return `null` when the descriptor requires
   * canonical hashing.
   *
   * @param {unknown} descriptor
   * @returns {number | null}
   */
  function computeFastDescriptorHash(descriptor) {
    if (!descriptor || typeof descriptor !== 'object') {
      return null;
    }
    if (descriptor.vertex !== undefined) {
      return computeFastRenderIntHash(descriptor);
    }
    if (descriptor.compute !== undefined) {
      return computeFastComputeIntHash(descriptor);
    }
    return null;
  }

  function captureBlendComponentSnapshot(comp) {
    if (comp === undefined) return undefined;
    return {
      operation: comp.operation,
      srcFactor: comp.srcFactor,
      dstFactor: comp.dstFactor,
    };
  }

  function matchesBlendComponentSnapshot(comp, snap) {
    if (snap === undefined) return comp === undefined;
    if (!comp || typeof comp !== 'object') return false;
    return (
      comp.operation === snap.operation &&
      comp.srcFactor === snap.srcFactor &&
      comp.dstFactor === snap.dstFactor
    );
  }

  function captureStencilFaceSnapshot(face) {
    if (face === undefined) return undefined;
    return {
      compare: face.compare,
      failOp: face.failOp,
      depthFailOp: face.depthFailOp,
      passOp: face.passOp,
    };
  }

  function matchesStencilFaceSnapshot(face, snap) {
    if (snap === undefined) return face === undefined;
    if (!face || typeof face !== 'object') return false;
    return (
      face.compare === snap.compare &&
      face.failOp === snap.failOp &&
      face.depthFailOp === snap.depthFailOp &&
      face.passOp === snap.passOp
    );
  }

  function captureConstantsSnapshot(obj) {
    if (obj === undefined) return undefined;
    if (!isPlainRecordObject(obj)) return null;
    const keys = [];
    for (const k in obj) {
      if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
      const v = obj[k];
      if (v === undefined || typeof v === 'function') continue;
      if (typeof v === 'number') {
        if (!Number.isFinite(v)) return null;
      } else if (typeof v !== 'boolean') {
        return null;
      }
      keys.push(k);
    }
    if (keys.length > 1) {
      keys.sort();
    }
    const values = new Array(keys.length);
    for (let i = 0; i < keys.length; i += 1) {
      const v = obj[keys[i]];
      values[i] = v === 0 ? 0 : v;
    }
    return { keys, values };
  }

  function matchesConstantsSnapshot(obj, snap) {
    if (snap === undefined) return obj === undefined;
    if (!obj || typeof obj !== 'object') return false;
    const skeys = snap.keys;
    const svals = snap.values;
    let count = 0;
    for (const k in obj) {
      if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
      const v = obj[k];
      if (v === undefined || typeof v === 'function') continue;
      count += 1;
    }
    if (count !== skeys.length) return false;
    for (let i = 0; i < skeys.length; i += 1) {
      const k = skeys[i];
      if (!Object.prototype.hasOwnProperty.call(obj, k)) return false;
      const actual = obj[k];
      const normalized = actual === 0 ? 0 : actual;
      if (normalized !== svals[i]) return false;
    }
    return true;
  }

  function captureRenderSnapshot(desc) {
    if (!isPlainRecordObject(desc) || !isPlainRecordObject(desc.vertex)) {
      return null;
    }
    const layoutFast =
      desc.layout !== undefined && desc.layout !== null ? resolveGpuHandleFast(desc.layout) : null;
    if (desc.layout !== undefined && desc.layout !== null && layoutFast === null) {
      return null;
    }
    const v = desc.vertex;
    const vConstantsSnap = captureConstantsSnapshot(v.constants);
    if (vConstantsSnap === null) return null;
    const vsFast =
      v.module !== undefined && v.module !== null ? resolveGpuHandleFast(v.module) : null;
    if (v.module !== undefined && v.module !== null && vsFast === null) {
      return null;
    }

    let vBuffers = undefined;
    if (v.buffers !== undefined) {
      if (!Array.isArray(v.buffers)) return null;
      vBuffers = new Array(v.buffers.length);
      for (let i = 0; i < v.buffers.length; i += 1) {
        const b = v.buffers[i];
        if (b === null || b === undefined) {
          vBuffers[i] = b;
        } else {
          if (!isPlainRecordObject(b)) return null;
          let attrs = undefined;
          if (b.attributes !== undefined) {
            if (!Array.isArray(b.attributes)) return null;
            attrs = new Array(b.attributes.length);
            for (let j = 0; j < b.attributes.length; j += 1) {
              const a = b.attributes[j];
              if (!isPlainRecordObject(a)) return null;
              attrs[j] = {
                shaderLocation: a.shaderLocation,
                offset: a.offset,
                format: a.format,
              };
            }
          }
          vBuffers[i] = {
            arrayStride: b.arrayStride,
            stepMode: b.stepMode,
            attributes: attrs,
          };
        }
      }
    }

    let fragmentSnap = undefined;
    if (desc.fragment !== undefined) {
      const f = desc.fragment;
      if (!isPlainRecordObject(f)) return null;
      const fConstantsSnap = captureConstantsSnapshot(f.constants);
      if (fConstantsSnap === null) return null;
      const fsFast =
        f.module !== undefined && f.module !== null ? resolveGpuHandleFast(f.module) : null;
      if (f.module !== undefined && f.module !== null && fsFast === null) {
        return null;
      }
      let targetsSnap = undefined;
      if (f.targets !== undefined) {
        if (!Array.isArray(f.targets)) return null;
        targetsSnap = new Array(f.targets.length);
        for (let i = 0; i < f.targets.length; i += 1) {
          const t = f.targets[i];
          if (t === null || t === undefined) {
            targetsSnap[i] = t;
          } else {
            if (!isPlainRecordObject(t)) return null;
            let blendSnap = undefined;
            if (t.blend === null) {
              blendSnap = null;
            } else if (t.blend !== undefined) {
              if (!isPlainRecordObject(t.blend)) return null;
              blendSnap = {
                color: captureBlendComponentSnapshot(t.blend.color),
                alpha: captureBlendComponentSnapshot(t.blend.alpha),
              };
            }
            targetsSnap[i] = {
              format: t.format,
              writeMask: t.writeMask,
              blend: blendSnap,
            };
          }
        }
      }
      fragmentSnap = {
        moduleRef: f.module,
        moduleToken: fsFast ? fsFast.token : null,
        entryPoint: f.entryPoint,
        targets: targetsSnap,
        constants: fConstantsSnap,
      };
    }

    let primitiveSnap = undefined;
    if (desc.primitive !== undefined) {
      const p = desc.primitive;
      if (!isPlainRecordObject(p)) return null;
      primitiveSnap = {
        topology: p.topology,
        stripIndexFormat: p.stripIndexFormat,
        frontFace: p.frontFace,
        cullMode: p.cullMode,
        unclippedDepth: p.unclippedDepth,
      };
    }

    let dsSnap = undefined;
    if (desc.depthStencil === null) {
      dsSnap = null;
    } else if (desc.depthStencil !== undefined) {
      const ds = desc.depthStencil;
      if (!isPlainRecordObject(ds)) return null;
      dsSnap = {
        format: ds.format,
        depthWriteEnabled: ds.depthWriteEnabled,
        depthCompare: ds.depthCompare,
        stencilFront: captureStencilFaceSnapshot(ds.stencilFront),
        stencilBack: captureStencilFaceSnapshot(ds.stencilBack),
        stencilReadMask: ds.stencilReadMask,
        stencilWriteMask: ds.stencilWriteMask,
        depthBias: ds.depthBias,
        depthBiasSlopeScale: ds.depthBiasSlopeScale,
        depthBiasClamp: ds.depthBiasClamp,
      };
    }

    let msSnap = undefined;
    if (desc.multisample !== undefined) {
      const ms = desc.multisample;
      if (!isPlainRecordObject(ms)) return null;
      msSnap = {
        count: ms.count,
        mask: ms.mask,
        alphaToCoverageEnabled: ms.alphaToCoverageEnabled,
      };
    }

    return {
      layoutRef: desc.layout,
      layoutToken: layoutFast ? layoutFast.token : null,
      label: desc.label,
      fallbackProfile: desc.fallbackProfile,
      vertexStride: desc.vertexStride,
      vertex: {
        moduleRef: v.module,
        moduleToken: vsFast ? vsFast.token : null,
        entryPoint: v.entryPoint,
        buffers: vBuffers,
        constants: vConstantsSnap,
      },
      fragment: fragmentSnap,
      primitive: primitiveSnap,
      depthStencil: dsSnap,
      multisample: msSnap,
    };
  }

  function matchesRenderSnapshot(desc, snap) {
    if (!desc || typeof desc !== 'object') return false;
    if (
      desc.label !== snap.label ||
      desc.fallbackProfile !== snap.fallbackProfile ||
      desc.vertexStride !== snap.vertexStride
    ) {
      return false;
    }
    if (snap.layoutToken === null) {
      if (desc.layout !== snap.layoutRef) return false;
    } else if (!gpuHandlesMatch(desc.layout, snap.layoutRef, snap.layoutToken)) {
      return false;
    }

    // Vertex
    const v = desc.vertex;
    if (!v || typeof v !== 'object') return false;
    const sv = snap.vertex;
    if (!matchesConstantsSnapshot(v.constants, sv.constants)) return false;
    if (v.entryPoint !== sv.entryPoint) return false;
    if (sv.moduleToken === null) {
      if (v.module !== sv.moduleRef) return false;
    } else if (!gpuHandlesMatch(v.module, sv.moduleRef, sv.moduleToken)) {
      return false;
    }
    if (sv.buffers === undefined) {
      if (v.buffers !== undefined) return false;
    } else {
      const bufs = v.buffers;
      const sbufs = sv.buffers;
      if (!Array.isArray(bufs) || bufs.length !== sbufs.length) return false;
      for (let i = 0; i < sbufs.length; i += 1) {
        const b = bufs[i];
        const sb = sbufs[i];
        if (sb === null || sb === undefined) {
          if (b !== sb) return false;
          continue;
        }
        if (!b || typeof b !== 'object') return false;
        if (b.arrayStride !== sb.arrayStride || b.stepMode !== sb.stepMode) return false;
        if (sb.attributes === undefined) {
          if (b.attributes !== undefined) return false;
        } else {
          const attrs = b.attributes;
          const sattrs = sb.attributes;
          if (!Array.isArray(attrs) || attrs.length !== sattrs.length) return false;
          for (let j = 0; j < sattrs.length; j += 1) {
            const a = attrs[j];
            const sa = sattrs[j];
            if (
              !a ||
              typeof a !== 'object' ||
              a.shaderLocation !== sa.shaderLocation ||
              a.offset !== sa.offset ||
              a.format !== sa.format
            ) {
              return false;
            }
          }
        }
      }
    }

    // Fragment
    const sf = snap.fragment;
    if (sf === undefined) {
      if (desc.fragment !== undefined) return false;
    } else {
      const f = desc.fragment;
      if (!f || typeof f !== 'object') return false;
      if (!matchesConstantsSnapshot(f.constants, sf.constants)) return false;
      if (f.entryPoint !== sf.entryPoint) return false;
      if (sf.moduleToken === null) {
        if (f.module !== sf.moduleRef) return false;
      } else if (!gpuHandlesMatch(f.module, sf.moduleRef, sf.moduleToken)) {
        return false;
      }
      if (sf.targets === undefined) {
        if (f.targets !== undefined) return false;
      } else {
        const targets = f.targets;
        const stargets = sf.targets;
        if (!Array.isArray(targets) || targets.length !== stargets.length) return false;
        for (let i = 0; i < stargets.length; i += 1) {
          const t = targets[i];
          const st = stargets[i];
          if (st === null || st === undefined) {
            if (t !== st) return false;
            continue;
          }
          if (!t || typeof t !== 'object') return false;
          if (t.format !== st.format || t.writeMask !== st.writeMask) return false;
          if (st.blend === undefined || st.blend === null) {
            if (t.blend !== st.blend) return false;
          } else {
            if (!t.blend || typeof t.blend !== 'object') return false;
            if (
              !matchesBlendComponentSnapshot(t.blend.color, st.blend.color) ||
              !matchesBlendComponentSnapshot(t.blend.alpha, st.blend.alpha)
            ) {
              return false;
            }
          }
        }
      }
    }

    // Primitive
    const sp = snap.primitive;
    if (sp === undefined) {
      if (desc.primitive !== undefined) return false;
    } else {
      const p = desc.primitive;
      if (
        !p ||
        typeof p !== 'object' ||
        p.topology !== sp.topology ||
        p.stripIndexFormat !== sp.stripIndexFormat ||
        p.frontFace !== sp.frontFace ||
        p.cullMode !== sp.cullMode ||
        p.unclippedDepth !== sp.unclippedDepth
      ) {
        return false;
      }
    }

    // Depth-stencil
    const sds = snap.depthStencil;
    if (sds === undefined || sds === null) {
      if (desc.depthStencil !== sds) return false;
    } else {
      const ds = desc.depthStencil;
      if (
        !ds ||
        typeof ds !== 'object' ||
        ds.format !== sds.format ||
        ds.depthWriteEnabled !== sds.depthWriteEnabled ||
        ds.depthCompare !== sds.depthCompare ||
        ds.stencilReadMask !== sds.stencilReadMask ||
        ds.stencilWriteMask !== sds.stencilWriteMask ||
        ds.depthBias !== sds.depthBias ||
        ds.depthBiasSlopeScale !== sds.depthBiasSlopeScale ||
        ds.depthBiasClamp !== sds.depthBiasClamp ||
        !matchesStencilFaceSnapshot(ds.stencilFront, sds.stencilFront) ||
        !matchesStencilFaceSnapshot(ds.stencilBack, sds.stencilBack)
      ) {
        return false;
      }
    }

    // Multisample
    const sms = snap.multisample;
    if (sms === undefined) {
      if (desc.multisample !== undefined) return false;
    } else {
      const ms = desc.multisample;
      if (
        !ms ||
        typeof ms !== 'object' ||
        ms.count !== sms.count ||
        ms.mask !== sms.mask ||
        ms.alphaToCoverageEnabled !== sms.alphaToCoverageEnabled
      ) {
        return false;
      }
    }

    return true;
  }

  function captureComputeSnapshot(desc) {
    if (!isPlainRecordObject(desc) || !isPlainRecordObject(desc.compute)) {
      return null;
    }
    const layoutFast =
      desc.layout !== undefined && desc.layout !== null ? resolveGpuHandleFast(desc.layout) : null;
    if (desc.layout !== undefined && desc.layout !== null && layoutFast === null) {
      return null;
    }
    const cs = desc.compute;
    const constantsSnap = captureConstantsSnapshot(cs.constants);
    if (constantsSnap === null) return null;
    const csFast =
      cs.module !== undefined && cs.module !== null ? resolveGpuHandleFast(cs.module) : null;
    if (cs.module !== undefined && cs.module !== null && csFast === null) {
      return null;
    }
    return {
      layoutRef: desc.layout,
      layoutToken: layoutFast ? layoutFast.token : null,
      label: desc.label,
      moduleRef: cs.module,
      moduleToken: csFast ? csFast.token : null,
      entryPoint: cs.entryPoint,
      constants: constantsSnap,
    };
  }

  function matchesComputeSnapshot(desc, snap) {
    if (!desc || typeof desc !== 'object') return false;
    if (desc.label !== snap.label) return false;
    if (snap.layoutToken === null) {
      if (desc.layout !== snap.layoutRef) return false;
    } else if (!gpuHandlesMatch(desc.layout, snap.layoutRef, snap.layoutToken)) {
      return false;
    }
    const cs = desc.compute;
    if (!cs || typeof cs !== 'object') return false;
    if (!matchesConstantsSnapshot(cs.constants, snap.constants)) return false;
    if (cs.entryPoint !== snap.entryPoint) return false;
    if (snap.moduleToken === null) {
      if (cs.module !== snap.moduleRef) return false;
    } else if (!gpuHandlesMatch(cs.module, snap.moduleRef, snap.moduleToken)) {
      return false;
    }
    return true;
  }

  function normalizeVisibility(visibility) {
    if (typeof visibility === 'number') {
      if (!Number.isInteger(visibility) || visibility < 0) {
        throw new RangeError(`Invalid shader stage visibility bitmask: ${visibility}`);
      }
      return visibility;
    }

    if (typeof visibility === 'string') {
      const directBit = STAGE_NAME_TO_BIT_MAP.get(visibility);
      if (directBit !== undefined) {
        return directBit;
      }
      const tokens = visibility
        .split(/[\s|,+/]+/)
        .map((s) => s.trim().toLowerCase())
        .filter((s) => s.length > 0);
      if (tokens.length === 0) {
        throw new RangeError('Shader stage visibility string must not be empty');
      }
      let mask = 0;
      for (let i = 0; i < tokens.length; i += 1) {
        const bit = STAGE_NAME_TO_BIT_MAP.get(tokens[i]);
        if (bit === undefined) {
          throw new RangeError(`Unknown shader stage visibility token: "${tokens[i]}"`);
        }
        mask |= bit;
      }
      return mask;
    }

    if (Array.isArray(visibility)) {
      if (visibility.length === 0) {
        throw new RangeError('Shader stage visibility array must not be empty');
      }
      let mask = 0;
      for (let i = 0; i < visibility.length; i += 1) {
        mask |= normalizeVisibility(visibility[i]);
      }
      return mask;
    }

    throw new TypeError('Binding visibility must be a GPUShaderStage bitmask, stage string, or stage array');
  }

  function isRtArenaReflectionBinding(raw) {
    if (!raw || typeof raw !== 'object') return false;
    const src = raw.source;
    return Boolean(src && typeof src === 'object' && (src.rt_arena === true || src.kind === 'rt_arena'));
  }

  function isRoPackReflectionBinding(raw) {
    if (!raw || typeof raw !== 'object') return false;
    const src = raw.source;
    return Boolean(src && typeof src === 'object' && (src.ro_pack === true || src.kind === 'ro_pack'));
  }

  function isStSpillReflectionBinding(raw) {
    if (!raw || typeof raw !== 'object') return false;
    const src = raw.source;
    return Boolean(src && typeof src === 'object' && (src.st_spill === true || src.kind === 'st_spill'));
  }

  function isRuntimeGroup3ReflectionBinding(raw) {
    return (
      isRtArenaReflectionBinding(raw) ||
      isRoPackReflectionBinding(raw) ||
      isStSpillReflectionBinding(raw)
    );
  }

  function normalizeReflectionBinding(raw, idx, options = null) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new TypeError(`Reflection binding at index ${idx} must be an object`);
    }
    const sourceEntry =
      raw.layoutEntry && typeof raw.layoutEntry === 'object' && !Array.isArray(raw.layoutEntry)
        ? raw.layoutEntry
        : raw;

    const bindingIndex =
      Number.isInteger(sourceEntry.binding) && sourceEntry.binding >= 0
        ? sourceEntry.binding
        : raw.binding;
    if (!Number.isInteger(bindingIndex) || bindingIndex < 0) {
      throw new RangeError(`Reflection binding at index ${idx} must have a non-negative integer "binding"`);
    }

    const rawVisibility =
      sourceEntry.visibility !== undefined ? sourceEntry.visibility : raw.visibility;
    const entry = {
      binding: bindingIndex,
      visibility: normalizeVisibility(rawVisibility),
    };

    if (sourceEntry.buffer && typeof sourceEntry.buffer === 'object') {
      const b = {};
      if (sourceEntry.buffer.type !== undefined) b.type = sourceEntry.buffer.type;
      const hasDynamicOffset =
        sourceEntry.buffer.hasDynamicOffset !== undefined
          ? sourceEntry.buffer.hasDynamicOffset
          : sourceEntry.buffer.has_dynamic_offset;
      if (hasDynamicOffset !== undefined) b.hasDynamicOffset = Boolean(hasDynamicOffset);
      const minBindingSize =
        sourceEntry.buffer.minBindingSize !== undefined
          ? sourceEntry.buffer.minBindingSize
          : sourceEntry.buffer.min_binding_size;
      if (minBindingSize !== undefined) b.minBindingSize = Number(minBindingSize);
      entry.buffer = b;
    }

    if (sourceEntry.sampler && typeof sourceEntry.sampler === 'object') {
      const s = {};
      if (sourceEntry.sampler.type !== undefined) {
        s.type = normalizeDefaultSamplerKind(sourceEntry.sampler.type);
      }
      entry.sampler = s;
    }

    if (sourceEntry.texture && typeof sourceEntry.texture === 'object') {
      const tx = {};
      const sampleType =
        sourceEntry.texture.sampleType !== undefined
          ? sourceEntry.texture.sampleType
          : sourceEntry.texture.sample_type;
      if (sampleType !== undefined) tx.sampleType = sampleType;
      const viewDimension =
        sourceEntry.texture.viewDimension !== undefined
          ? sourceEntry.texture.viewDimension
          : sourceEntry.texture.view_dimension;
      if (viewDimension !== undefined) tx.viewDimension = viewDimension;
      if (sourceEntry.texture.multisampled !== undefined) {
        tx.multisampled = Boolean(sourceEntry.texture.multisampled);
      }
      entry.texture = tx;
    }

    const rawStorageTex =
      sourceEntry.storageTexture !== undefined
        ? sourceEntry.storageTexture
        : sourceEntry.storage_texture;
    if (rawStorageTex && typeof rawStorageTex === 'object') {
      const st = {};
      if (rawStorageTex.access !== undefined) st.access = rawStorageTex.access;
      if (rawStorageTex.format !== undefined) st.format = rawStorageTex.format;
      const viewDimension =
        rawStorageTex.viewDimension !== undefined
          ? rawStorageTex.viewDimension
          : rawStorageTex.view_dimension;
      if (viewDimension !== undefined) st.viewDimension = viewDimension;
      entry.storageTexture = st;
    }

    const rawExternalTex =
      sourceEntry.externalTexture !== undefined
        ? sourceEntry.externalTexture
        : sourceEntry.external_texture;
    if (rawExternalTex && typeof rawExternalTex === 'object') {
      entry.externalTexture = {};
    }

    // Raw sidecar ro_pack (@group(3) @binding(5) read-only-storage) and
    // st_spill (@group(3) @binding(6) storage) bindings carry `source` + `kind` without `buffer`.
    if (
      entry.buffer === undefined &&
      entry.sampler === undefined &&
      entry.texture === undefined &&
      entry.storageTexture === undefined &&
      entry.externalTexture === undefined
    ) {
      const isRoPack = isRoPackReflectionBinding(raw);
      const isStSpill = !isRoPack && isStSpillReflectionBinding(raw);
      if (isRoPack || isStSpill) {
        const minSize =
          raw.min_binding_size_bytes !== undefined && raw.min_binding_size_bytes !== null
            ? Number(raw.min_binding_size_bytes)
            : raw.minBindingSizeBytes !== undefined && raw.minBindingSizeBytes !== null
              ? Number(raw.minBindingSizeBytes)
              : 0;
        entry.buffer = {
          type: isRoPack ? 'read-only-storage' : 'storage',
          hasDynamicOffset: false,
          minBindingSize: Number.isFinite(minSize) && minSize >= 0 ? minSize : 0,
        };
      }
    }

    // W379: Support v3 lane-indexed heap binding arrays when explicitly opted in.
    if (options && options.bindingArrays === true) {
      const explicitArraySize =
        sourceEntry.bindingArraySize !== undefined
          ? sourceEntry.bindingArraySize
          : sourceEntry.binding_array_size !== undefined
            ? sourceEntry.binding_array_size
            : raw.source &&
                typeof raw.source === 'object' &&
                (raw.source.kind === 'lane_indexed_resource_heap' ||
                  raw.source.kind === 'lane_indexed_sampler_heap') &&
                Number.isInteger(raw.source.maxCount)
              ? raw.source.maxCount
              : undefined;
      if (Number.isInteger(explicitArraySize) && explicitArraySize >= 1 && explicitArraySize <= 256) {
        entry.bindingArraySize = explicitArraySize;
      }
    }

    return entry;
  }

  function alignUp4(value) {
    return Math.ceil(value / 4) * 4;
  }

  function alignDown(value, align) {
    if (align <= 1) return value;
    return value - (value % align);
  }

  /**
   * Normalize a fallback sampler kind or alias to a canonical WebGPU `GPUSamplerBindingType`
   * (`'filtering'`, `'non-filtering'`, or `'comparison'`). Unknown or omitted values safely
   * resolve to `'filtering'` (linear clamp-to-edge).
   *
   * @param {string | null | undefined} kind
   * @returns {'filtering' | 'non-filtering' | 'comparison'}
   */
  function normalizeDefaultSamplerKind(kind) {
    if (typeof kind !== 'string' || kind.length === 0) {
      return 'filtering';
    }
    const direct = DEFAULT_SAMPLER_KIND_MAP.get(kind);
    if (direct !== undefined) {
      return direct;
    }
    const key = kind.trim().toLowerCase();
    if (key.length === 0) {
      return 'filtering';
    }
    const mapped = DEFAULT_SAMPLER_KIND_MAP.get(key);
    return mapped !== undefined ? mapped : 'filtering';
  }

  /**
   * Build a fresh mutable `GPUSamplerDescriptor` for a canonical default fallback sampler kind:
   * - `'filtering'`: linear min/mag/mipmap, clamp-to-edge
   * - `'non-filtering'`: nearest min/mag/mipmap, clamp-to-edge
   * - `'comparison'`: linear min/mag, nearest mipmap, clamp-to-edge, compare `'less-equal'`
   *
   * @param {string | null | undefined} kind
   * @returns {GPUSamplerDescriptor}
   */
  function buildDefaultSamplerDescriptor(kind) {
    const canonical = normalizeDefaultSamplerKind(kind);
    return { ...DEFAULT_SAMPLER_DESCRIPTORS[canonical] };
  }

  /**
   * Return true when a WebGPU color texture format uses sRGB transfer encoding
   * (e.g., `'rgba8unorm-srgb'`, `'bgra8unorm-srgb'`).
   *
   * @param {unknown} format
   * @returns {boolean}
   */
  function isSrgbColorFormat(format) {
    if (typeof format !== 'string' || format.length < 5) {
      return false;
    }
    if (CANONICAL_SRGB_FORMATS.has(format)) {
      return true;
    }
    if (CANONICAL_NON_SRGB_FORMATS.has(format)) {
      return false;
    }
    return format.trim().toLowerCase().endsWith('-srgb');
  }

  function descriptorHasBlendState(descriptor) {
    if (!descriptor || typeof descriptor !== 'object') {
      return false;
    }
    const targets = descriptor.fragment && descriptor.fragment.targets;
    if (!Array.isArray(targets)) {
      return false;
    }
    for (let i = 0; i < targets.length; i += 1) {
      const target = targets[i];
      if (target && typeof target === 'object' && target.blend && typeof target.blend === 'object') {
        return true;
      }
    }
    return false;
  }

  function descriptorHasSrgbTarget(descriptor) {
    if (!descriptor || typeof descriptor !== 'object') {
      return false;
    }
    const targets = descriptor.fragment && descriptor.fragment.targets;
    if (!Array.isArray(targets)) {
      return false;
    }
    for (let i = 0; i < targets.length; i += 1) {
      const target = targets[i];
      if (target && typeof target === 'object' && isSrgbColorFormat(target.format)) {
        return true;
      }
    }
    return false;
  }

  function entryHasInlineSampler(entry) {
    if (!entry || typeof entry !== 'object') {
      return false;
    }
    if (entry.sampler && typeof entry.sampler === 'object') {
      return true;
    }
    if (
      entry.inlineSampler === true ||
      (entry.inlineSampler && typeof entry.inlineSampler === 'object') ||
      entry.inline_sampler === true ||
      (entry.inline_sampler && typeof entry.inline_sampler === 'object') ||
      (Array.isArray(entry.inlineSamplerSdwords) && entry.inlineSamplerSdwords.length > 0)
    ) {
      return true;
    }
    if (entry.source && typeof entry.source === 'object') {
      if (
        entry.source.kind === 'inline_sampler' ||
        (entry.source.inline_sampler && typeof entry.source.inline_sampler === 'object') ||
        (entry.source.inlineSampler && typeof entry.source.inlineSampler === 'object')
      ) {
        return true;
      }
    }
    return false;
  }

  function descriptorHasInlineSampler(descriptor) {
    if (!descriptor || typeof descriptor !== 'object') {
      return false;
    }
    if (
      descriptor.inlineSampler === true ||
      descriptor.inline_sampler === true ||
      descriptor.hasInlineSampler === true ||
      descriptor.hasInlineSamplers === true ||
      (typeof descriptor.inlineSamplerBindings === 'number' &&
        Number.isFinite(descriptor.inlineSamplerBindings) &&
        descriptor.inlineSamplerBindings > 0)
    ) {
      return true;
    }
    const entries = Array.isArray(descriptor)
      ? descriptor
      : Array.isArray(descriptor.entries)
        ? descriptor.entries
        : Array.isArray(descriptor.bindings)
          ? descriptor.bindings
          : null;
    if (!entries) {
      return false;
    }
    for (let i = 0; i < entries.length; i += 1) {
      if (entryHasInlineSampler(entries[i])) {
        return true;
      }
    }
    return false;
  }

  function deviceFeaturesHas(deviceFeatures, featureName) {
    if (!deviceFeatures || typeof deviceFeatures.has !== 'function') {
      return false;
    }
    try {
      return Boolean(deviceFeatures.has(featureName));
    } catch (_) {
      return false;
    }
  }

  /**
   * Return false when a WebGPU color target format is known to be non-blendable
   * on the target device (integer formats `*uint`/`*sint`, `r32float`/`rg32float`/`rgba32float`
   * without `'float32-blendable'`, `rg11b10ufloat` without `'rg11b10ufloat-renderable'`,
   * tier-1 snorm/unorm16 without `'texture-formats-tier1'`, depth/stencil, compressed, or `rgb9e5ufloat`).
   */
  function isBlendableColorFormat(format, deviceFeatures) {
    if (typeof format !== 'string' || format.length === 0) {
      return true;
    }
    // Fast-path canonical lowercase WebGPU format strings without `.trim().toLowerCase()`.
    if (BLENDABLE_CORE_FORMATS.has(format)) {
      return true;
    }
    if (NON_BLENDABLE_INTEGER_FORMATS.has(format)) {
      return false;
    }
    if (FLOAT32_COLOR_FORMATS.has(format)) {
      return deviceFeaturesHas(deviceFeatures, 'float32-blendable');
    }
    if (format === 'rg11b10ufloat') {
      return deviceFeaturesHas(deviceFeatures, 'rg11b10ufloat-renderable');
    }
    if (TIER1_BLENDABLE_FORMATS.has(format)) {
      return deviceFeaturesHas(deviceFeatures, 'texture-formats-tier1');
    }
    const normalized = CANONICAL_LOWERCASE_FORMATS.has(format)
      ? format
      : format.trim().toLowerCase();
    if (normalized !== format) {
      if (BLENDABLE_CORE_FORMATS.has(normalized)) {
        return true;
      }
      if (NON_BLENDABLE_INTEGER_FORMATS.has(normalized)) {
        return false;
      }
      if (FLOAT32_COLOR_FORMATS.has(normalized)) {
        return deviceFeaturesHas(deviceFeatures, 'float32-blendable');
      }
      if (normalized === 'rg11b10ufloat') {
        return deviceFeaturesHas(deviceFeatures, 'rg11b10ufloat-renderable');
      }
      if (TIER1_BLENDABLE_FORMATS.has(normalized)) {
        return deviceFeaturesHas(deviceFeatures, 'texture-formats-tier1');
      }
    }
    if (
      normalized === 'rgb9e5ufloat' ||
      normalized === 'stencil8' ||
      normalized.startsWith('depth') ||
      normalized.startsWith('bc') ||
      normalized.startsWith('etc2') ||
      normalized.startsWith('eac') ||
      normalized.startsWith('astc') ||
      normalized.endsWith('uint') ||
      normalized.endsWith('sint')
    ) {
      return false;
    }
    return true;
  }

  function normalizeBlendComponentInternal(rawComp, reasons, allowDualSource, out) {
    if (!rawComp || typeof rawComp !== 'object' || Array.isArray(rawComp)) {
      pushUniqueReason(reasons, 'normalized-blend-component');
      out.component = { operation: 'add', srcFactor: 'one', dstFactor: 'zero' };
      out.changed = true;
      return out;
    }

    let changed = false;
    let operation = rawComp.operation;
    if (typeof operation !== 'string' || !VALID_BLEND_OPERATIONS.has(operation)) {
      operation = 'add';
      changed = true;
      pushUniqueReason(reasons, 'normalized-blend-component');
    }

    let srcFactor = rawComp.srcFactor;
    if (typeof srcFactor !== 'string' || !VALID_BLEND_FACTORS.has(srcFactor)) {
      srcFactor = 'one';
      changed = true;
      pushUniqueReason(reasons, 'normalized-blend-component');
    }

    let dstFactor = rawComp.dstFactor;
    if (typeof dstFactor !== 'string' || !VALID_BLEND_FACTORS.has(dstFactor)) {
      dstFactor = operation === 'min' || operation === 'max' ? 'one' : 'zero';
      changed = true;
      pushUniqueReason(reasons, 'normalized-blend-component');
    }

    // WebGPU spec §10.2.4: 'min' and 'max' blend operations REQUIRE srcFactor === 'one' and dstFactor === 'one'.
    if (operation === 'min' || operation === 'max') {
      if (srcFactor !== 'one' || dstFactor !== 'one') {
        srcFactor = 'one';
        dstFactor = 'one';
        changed = true;
        pushUniqueReason(reasons, 'normalized-blend-component');
      }
    }

    // WebGPU spec: dual-source blend factors require 'dual-source-blending' feature and targets.length === 1.
    if (!allowDualSource) {
      const srcFallback = DUAL_SOURCE_BLEND_FALLBACK_MAP.get(srcFactor);
      if (srcFallback !== undefined) {
        srcFactor = srcFallback;
        changed = true;
        pushUniqueReason(reasons, 'normalized-dual-source-blend');
      }
      const dstFallback = DUAL_SOURCE_BLEND_FALLBACK_MAP.get(dstFactor);
      if (dstFallback !== undefined) {
        dstFactor = dstFallback;
        changed = true;
        pushUniqueReason(reasons, 'normalized-dual-source-blend');
      }
    }

    if (!changed) {
      out.component = rawComp;
      out.changed = false;
      return out;
    }

    out.component = { operation, srcFactor, dstFactor };
    out.changed = true;
    return out;
  }

  function normalizeColorTargetsInternal(targets, defaultColorFormat, deviceFeatures, reasons) {
    if (!Array.isArray(targets) || targets.length === 0) {
      pushUniqueReason(reasons, 'default-color-target');
      _colorTargetsScratch.targets = [{ format: defaultColorFormat }];
      _colorTargetsScratch.changed = true;
      return _colorTargetsScratch;
    }

    const allowDualSource =
      targets.length === 1 && deviceFeaturesHas(deviceFeatures, 'dual-source-blending');
    let changed = false;
    let normalizedTargets = null;

    for (let i = 0; i < targets.length; i += 1) {
      const rawTarget = targets[i];
      if (rawTarget === null) {
        if (normalizedTargets !== null) {
          normalizedTargets[i] = null;
        }
        continue;
      }
      if (rawTarget === undefined) {
        if (normalizedTargets === null) {
          normalizedTargets = targets.slice();
        }
        normalizedTargets[i] = null;
        changed = true;
        pushUniqueReason(reasons, 'normalized-color-target');
        continue;
      }
      if (typeof rawTarget !== 'object' || Array.isArray(rawTarget)) {
        if (normalizedTargets === null) {
          normalizedTargets = targets.slice();
        }
        normalizedTargets[i] = { format: defaultColorFormat };
        changed = true;
        pushUniqueReason(reasons, 'normalized-color-target');
        continue;
      }

      let targetChanged = false;
      let nextFormat = rawTarget.format;
      if (typeof nextFormat !== 'string') {
        nextFormat = defaultColorFormat;
        targetChanged = true;
        pushUniqueReason(reasons, 'default-color-target-format');
      } else if (!CANONICAL_LOWERCASE_FORMATS.has(nextFormat)) {
        const trimmed = nextFormat.trim();
        if (trimmed.length === 0) {
          nextFormat = defaultColorFormat;
          targetChanged = true;
          pushUniqueReason(reasons, 'default-color-target-format');
        } else {
          const lowerFmt = trimmed.toLowerCase();
          if (lowerFmt !== nextFormat) {
            nextFormat = lowerFmt;
            targetChanged = true;
            pushUniqueReason(reasons, 'normalized-color-target-format');
          }
        }
      }

      let nextBlend = rawTarget.blend;
      let stripBlend = false;
      if (rawTarget.blend === null) {
        stripBlend = true;
        targetChanged = true;
        pushUniqueReason(reasons, 'null-blend-cleared');
      } else if (rawTarget.blend !== undefined) {
        if (typeof rawTarget.blend !== 'object' || Array.isArray(rawTarget.blend)) {
          stripBlend = true;
          targetChanged = true;
          pushUniqueReason(reasons, 'invalid-blend-cleared');
        } else if (!isBlendableColorFormat(nextFormat, deviceFeatures)) {
          // WebGPU forbids blending on integer (*uint/*sint) and non-blendable float32 formats.
          stripBlend = true;
          targetChanged = true;
          pushUniqueReason(reasons, 'stripped-non-blendable-blend');
        } else {
          const colorRes = normalizeBlendComponentInternal(
            rawTarget.blend.color,
            reasons,
            allowDualSource,
            _blendColorScratch
          );
          const alphaRes = normalizeBlendComponentInternal(
            rawTarget.blend.alpha,
            reasons,
            allowDualSource,
            _blendAlphaScratch
          );
          if (colorRes.changed || alphaRes.changed) {
            nextBlend = {
              color: colorRes.component,
              alpha: alphaRes.component,
            };
            targetChanged = true;
          }
          _blendColorScratch.component = null;
          _blendAlphaScratch.component = null;
        }
      }

      let nextWriteMask = rawTarget.writeMask;
      if (rawTarget.writeMask !== undefined) {
        if (
          typeof rawTarget.writeMask !== 'number' ||
          !Number.isInteger(rawTarget.writeMask) ||
          rawTarget.writeMask < 0 ||
          rawTarget.writeMask > 0xf
        ) {
          nextWriteMask =
            typeof rawTarget.writeMask === 'number' && Number.isFinite(rawTarget.writeMask)
              ? Math.trunc(rawTarget.writeMask) & 0xf
              : 0xf;
          targetChanged = true;
          pushUniqueReason(reasons, 'clamped-write-mask');
        }
      }

      if (!targetChanged) {
        if (normalizedTargets !== null) {
          normalizedTargets[i] = rawTarget;
        }
      } else {
        if (normalizedTargets === null) {
          normalizedTargets = targets.slice();
        }
        changed = true;
        const copy = { ...rawTarget, format: nextFormat };
        if (stripBlend) {
          delete copy.blend;
        } else if (nextBlend !== undefined) {
          copy.blend = nextBlend;
        }
        if (nextWriteMask !== undefined) {
          copy.writeMask = nextWriteMask;
        }
        normalizedTargets[i] = copy;
      }
    }

    _colorTargetsScratch.targets = changed ? normalizedTargets : targets;
    _colorTargetsScratch.changed = changed;
    return _colorTargetsScratch;
  }

  function normalizeStencilFaceInternal(face, reasons, out) {
    if (!face || typeof face !== 'object' || Array.isArray(face)) {
      out.face = face;
      out.changed = false;
      return out;
    }
    let changed = false;
    let compare = face.compare;
    if (compare !== undefined && (typeof compare !== 'string' || !VALID_COMPARE_FUNCTIONS.has(compare))) {
      compare = 'always';
      changed = true;
    }
    let failOp = face.failOp;
    if (failOp !== undefined && (typeof failOp !== 'string' || !VALID_STENCIL_OPS.has(failOp))) {
      failOp = 'keep';
      changed = true;
    }
    let depthFailOp = face.depthFailOp;
    if (
      depthFailOp !== undefined &&
      (typeof depthFailOp !== 'string' || !VALID_STENCIL_OPS.has(depthFailOp))
    ) {
      depthFailOp = 'keep';
      changed = true;
    }
    let passOp = face.passOp;
    if (passOp !== undefined && (typeof passOp !== 'string' || !VALID_STENCIL_OPS.has(passOp))) {
      passOp = 'keep';
      changed = true;
    }
    if (!changed) {
      out.face = face;
      out.changed = false;
      return out;
    }
    pushUniqueReason(reasons, 'normalized-depth-stencil');
    const copy = { ...face };
    if (compare !== undefined) copy.compare = compare;
    if (failOp !== undefined) copy.failOp = failOp;
    if (depthFailOp !== undefined) copy.depthFailOp = depthFailOp;
    if (passOp !== undefined) copy.passOp = passOp;
    out.face = copy;
    out.changed = true;
    return out;
  }

  function normalizeDepthStencilInternal(ds, effectiveTopology, reasons) {
    if (!ds || typeof ds !== 'object' || Array.isArray(ds)) {
      _dsNormScratch.depthStencil = ds;
      _dsNormScratch.changed = false;
      return _dsNormScratch;
    }
    const rawFmt = ds.format;
    const format =
      typeof rawFmt === 'string'
        ? DEPTH_ASPECT_FORMATS.has(rawFmt) || rawFmt === 'stencil8'
          ? rawFmt
          : rawFmt.trim().toLowerCase()
        : rawFmt;
    const isStencilOnly = format === 'stencil8';
    const hasDepthAspect = typeof format === 'string' && DEPTH_ASPECT_FORMATS.has(format);
    const isTriangleTopology =
      effectiveTopology === 'triangle-list' || effectiveTopology === 'triangle-strip';

    let copy = null;

    if (typeof rawFmt === 'string' && format !== rawFmt) {
      if (copy === null) copy = { ...ds };
      copy.format = format;
      pushUniqueReason(reasons, 'normalized-depth-stencil');
    }

    if (isStencilOnly) {
      if (ds.depthWriteEnabled === true) {
        if (copy === null) copy = { ...ds };
        copy.depthWriteEnabled = false;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
      if (ds.depthCompare !== undefined && ds.depthCompare !== 'always') {
        if (copy === null) copy = { ...ds };
        delete copy.depthCompare;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
    } else if (hasDepthAspect) {
      const effectiveDepthWrite =
        ds.depthWriteEnabled !== undefined ? Boolean(ds.depthWriteEnabled) : undefined;
      if (ds.depthWriteEnabled !== undefined && typeof ds.depthWriteEnabled !== 'boolean') {
        if (copy === null) copy = { ...ds };
        copy.depthWriteEnabled = effectiveDepthWrite;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
      if (ds.depthCompare !== undefined) {
        if (typeof ds.depthCompare !== 'string' || !VALID_COMPARE_FUNCTIONS.has(ds.depthCompare)) {
          if (copy === null) copy = { ...ds };
          copy.depthCompare = 'always';
          pushUniqueReason(reasons, 'normalized-depth-stencil');
        }
        if (ds.depthWriteEnabled === undefined) {
          if (copy === null) copy = { ...ds };
          copy.depthWriteEnabled = false;
          pushUniqueReason(reasons, 'normalized-depth-stencil');
        }
      } else if (effectiveDepthWrite === true) {
        // WebGPU requires depthCompare when depthWriteEnabled is true on a depth-aspect format.
        if (copy === null) copy = { ...ds };
        copy.depthCompare = 'always';
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
    }

    if (!isTriangleTopology) {
      // WebGPU forbids non-zero depthBias / depthBiasSlopeScale / depthBiasClamp on non-triangle topologies.
      if (ds.depthBias !== undefined && ds.depthBias !== 0) {
        if (copy === null) copy = { ...ds };
        copy.depthBias = 0;
        pushUniqueReason(reasons, 'cleared-non-triangle-depth-bias');
      }
      if (ds.depthBiasSlopeScale !== undefined && ds.depthBiasSlopeScale !== 0) {
        if (copy === null) copy = { ...ds };
        copy.depthBiasSlopeScale = 0;
        pushUniqueReason(reasons, 'cleared-non-triangle-depth-bias');
      }
      if (ds.depthBiasClamp !== undefined && ds.depthBiasClamp !== 0) {
        if (copy === null) copy = { ...ds };
        copy.depthBiasClamp = 0;
        pushUniqueReason(reasons, 'cleared-non-triangle-depth-bias');
      }
    } else {
      if (ds.depthBias !== undefined && (!Number.isFinite(ds.depthBias) || !Number.isInteger(ds.depthBias))) {
        if (copy === null) copy = { ...ds };
        copy.depthBias = Number.isFinite(ds.depthBias) ? Math.trunc(ds.depthBias) : 0;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
      if (ds.depthBiasSlopeScale !== undefined && !Number.isFinite(ds.depthBiasSlopeScale)) {
        if (copy === null) copy = { ...ds };
        copy.depthBiasSlopeScale = 0;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
      if (ds.depthBiasClamp !== undefined && !Number.isFinite(ds.depthBiasClamp)) {
        if (copy === null) copy = { ...ds };
        copy.depthBiasClamp = 0;
        pushUniqueReason(reasons, 'normalized-depth-stencil');
      }
    }

    if (ds.stencilFront !== undefined) {
      const frontRes = normalizeStencilFaceInternal(ds.stencilFront, reasons, _stencilFrontScratch);
      if (frontRes.changed) {
        if (copy === null) copy = { ...ds };
        copy.stencilFront = frontRes.face;
      }
      _stencilFrontScratch.face = null;
    }
    if (ds.stencilBack !== undefined) {
      const backRes = normalizeStencilFaceInternal(ds.stencilBack, reasons, _stencilBackScratch);
      if (backRes.changed) {
        if (copy === null) copy = { ...ds };
        copy.stencilBack = backRes.face;
      }
      _stencilBackScratch.face = null;
    }

    _dsNormScratch.depthStencil = copy !== null ? copy : ds;
    _dsNormScratch.changed = copy !== null;
    return _dsNormScratch;
  }

  /**
   * Normalize a built-in fallback profile name or alias to a canonical G34 profile key.
   * Unknown or omitted values safely resolve to `'default'`.
   *
   * @param {string | null | undefined} profile
   * @returns {'default' | 'fullscreen_triangle_cbv' | 'textured_quad_24b'}
   */
  function normalizeFallbackProfile(profile) {
    if (typeof profile !== 'string' || profile.length === 0) {
      return 'default';
    }
    const direct = FALLBACK_PROFILE_MAP.get(profile);
    if (direct !== undefined) {
      return direct;
    }
    const key = profile.trim().toLowerCase();
    if (key.length === 0) {
      return 'default';
    }
    const mapped = FALLBACK_PROFILE_MAP.get(key);
    return mapped !== undefined ? mapped : 'default';
  }

  function detectModuleFallbackProfile(mod) {
    if (!mod || typeof mod !== 'object') {
      return null;
    }
    if (typeof mod.fallbackProfile === 'string' && mod.fallbackProfile.length > 0) {
      const direct = FALLBACK_PROFILE_MAP.get(mod.fallbackProfile);
      if (direct !== undefined) return direct;
      if (mod.fallbackProfile.trim().length > 0) {
        return normalizeFallbackProfile(mod.fallbackProfile);
      }
    }
    if (typeof mod.profile === 'string' && mod.profile.length > 0) {
      const direct = FALLBACK_PROFILE_MAP.get(mod.profile);
      if (direct !== undefined) return direct;
      if (mod.profile.trim().length > 0) {
        return normalizeFallbackProfile(mod.profile);
      }
    }
    if (typeof mod.label === 'string' && hasFallbackLabelPrefix(mod.label)) {
      const m = FALLBACK_LABEL_RE.exec(mod.label.trim());
      if (m) {
        return normalizeFallbackProfile(m[1]);
      }
    }
    if (mod.isFallback === true || mod.source === 'builtin') {
      return 'default';
    }
    return null;
  }

  function detectFallbackProfile(descriptor, options) {
    const opts = options && typeof options === 'object' ? options : null;
    if (opts) {
      if (typeof opts.fallbackProfile === 'string' && opts.fallbackProfile.trim().length > 0) {
        return normalizeFallbackProfile(opts.fallbackProfile);
      }
      if (typeof opts.profile === 'string' && opts.profile.trim().length > 0) {
        return normalizeFallbackProfile(opts.profile);
      }
    }
    if (descriptor && typeof descriptor === 'object') {
      if (
        typeof descriptor.fallbackProfile === 'string' &&
        descriptor.fallbackProfile.trim().length > 0
      ) {
        return normalizeFallbackProfile(descriptor.fallbackProfile);
      }
      const vsProfile =
        descriptor.vertex && typeof descriptor.vertex === 'object'
          ? detectModuleFallbackProfile(descriptor.vertex.module)
          : null;
      const fsProfile =
        descriptor.fragment && typeof descriptor.fragment === 'object'
          ? detectModuleFallbackProfile(descriptor.fragment.module)
          : null;
      if (vsProfile && vsProfile !== 'default') {
        return vsProfile;
      }
      if (fsProfile && fsProfile !== 'default') {
        return fsProfile;
      }
      if (vsProfile || fsProfile) {
        return vsProfile || fsProfile;
      }
    }
    if (opts && opts.isFallback === true) {
      return 'default';
    }
    return null;
  }

  /**
   * Return the byte size of a valid WebGPU `GPUVertexFormat`, or `0` if unrecognized.
   *
   * @param {string} format
   * @returns {number}
   */
  function getVertexFormatByteSize(format) {
    if (typeof format !== 'string') {
      return 0;
    }
    const size = VERTEX_FORMAT_BYTE_SIZES_MAP.get(format);
    return size !== undefined ? size : 0;
  }

  function cloneFrame1VertexLayout24B(stepMode) {
    return {
      arrayStride: FRAME1_VERTEX_STRIDE_24B,
      stepMode: stepMode === 'instance' ? 'instance' : 'vertex',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x2' },
      ],
    };
  }

  function cloneFrame1SplashRect24B(stepMode) {
    return {
      arrayStride: FRAME1_VERTEX_STRIDE_24B,
      stepMode: stepMode === 'instance' ? 'instance' : 'vertex',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'unorm8x4' },
        { shaderLocation: 2, offset: 16, format: 'float32x2' },
      ],
    };
  }

  function isCanonical24BLayoutList(buffers) {
    if (!Array.isArray(buffers) || buffers.length !== 1) {
      return false;
    }
    const buf = buffers[0];
    if (!buf || typeof buf !== 'object') {
      return false;
    }
    if (buf.arrayStride !== FRAME1_VERTEX_STRIDE_24B) {
      return false;
    }
    if (buf.stepMode !== undefined && buf.stepMode !== 'vertex') {
      return false;
    }
    if (!Array.isArray(buf.attributes) || buf.attributes.length !== 2) {
      return false;
    }
    const a0 = buf.attributes[0];
    const a1 = buf.attributes[1];
    return (
      Boolean(a0) &&
      Boolean(a1) &&
      a0.shaderLocation === 0 &&
      a0.offset === 0 &&
      a0.format === 'float32x4' &&
      a1.shaderLocation === 1 &&
      a1.offset === 16 &&
      a1.format === 'float32x2'
    );
  }

  function isCanonicalSplashRect24BLayoutList(buffers) {
    if (!Array.isArray(buffers) || buffers.length !== 1) {
      return false;
    }
    const buf = buffers[0];
    if (!buf || typeof buf !== 'object') {
      return false;
    }
    if (buf.arrayStride !== FRAME1_VERTEX_STRIDE_24B) {
      return false;
    }
    if (buf.stepMode !== undefined && buf.stepMode !== 'vertex') {
      return false;
    }
    if (!Array.isArray(buf.attributes) || buf.attributes.length !== 3) {
      return false;
    }
    const a0 = buf.attributes[0];
    const a1 = buf.attributes[1];
    const a2 = buf.attributes[2];
    return (
      Boolean(a0) &&
      Boolean(a1) &&
      Boolean(a2) &&
      a0.shaderLocation === 0 &&
      a0.offset === 0 &&
      a0.format === 'float32x3' &&
      a1.shaderLocation === 1 &&
      a1.offset === 12 &&
      a1.format === 'unorm8x4' &&
      a2.shaderLocation === 2 &&
      a2.offset === 16 &&
      a2.format === 'float32x2'
    );
  }

  function resolveVertexLimits(options) {
    const opts = options && typeof options === 'object' ? options : {};
    const maxVertexBuffers =
      Number.isInteger(opts.maxVertexBuffers) && opts.maxVertexBuffers > 0
        ? opts.maxVertexBuffers
        : DEFAULT_MAX_VERTEX_BUFFERS;
    const maxVertexAttributes =
      Number.isInteger(opts.maxVertexAttributes) && opts.maxVertexAttributes > 0
        ? opts.maxVertexAttributes
        : DEFAULT_MAX_VERTEX_ATTRIBUTES;
    const rawMaxStride =
      Number.isInteger(opts.maxVertexBufferArrayStride) && opts.maxVertexBufferArrayStride >= 4
        ? opts.maxVertexBufferArrayStride
        : DEFAULT_MAX_VERTEX_BUFFER_STRIDE;
    const maxVertexBufferArrayStride = Math.max(4, alignDown(rawMaxStride, 4));
    return { maxVertexBuffers, maxVertexAttributes, maxVertexBufferArrayStride };
  }

  function nextFreeVertexLocationMask(usedLocMask, maxVertexAttributes) {
    for (let loc = 0; loc < maxVertexAttributes; loc += 1) {
      if ((usedLocMask & (1 << loc)) === 0) {
        return loc;
      }
    }
    return -1;
  }

  function nextFreeVertexLocation(usedLocations, maxVertexAttributes) {
    for (let loc = 0; loc < maxVertexAttributes; loc += 1) {
      if (!usedLocations.has(loc)) {
        return loc;
      }
    }
    return -1;
  }

  function isVertexBufferLayoutsAlreadyCanonical(
    buffers,
    maxVertexBuffers,
    maxVertexAttributes,
    maxVertexBufferArrayStride
  ) {
    if (
      !Array.isArray(buffers) ||
      buffers.length === 0 ||
      buffers.length > maxVertexBuffers ||
      maxVertexAttributes > 31
    ) {
      return false;
    }
    let usedLocMask = 0;
    for (let i = 0; i < buffers.length; i += 1) {
      const buf = buffers[i];
      if (buf === null) continue;
      if (!buf || typeof buf !== 'object' || Array.isArray(buf)) return false;
      if (buf.stepMode !== undefined && buf.stepMode !== 'vertex' && buf.stepMode !== 'instance') {
        return false;
      }
      const rawStride = buf.arrayStride;
      const isExplicitZero = rawStride === 0;
      const isValidPositiveStride =
        typeof rawStride === 'number' &&
        Number.isFinite(rawStride) &&
        rawStride > 0 &&
        rawStride <= maxVertexBufferArrayStride &&
        rawStride % 4 === 0;
      if (!isExplicitZero && !isValidPositiveStride) return false;

      const rawAttrs = buf.attributes;
      if (!Array.isArray(rawAttrs)) return false;
      if (rawAttrs.length === 0) {
        if (!isExplicitZero) return false;
        continue;
      }
      for (let j = 0; j < rawAttrs.length; j += 1) {
        const attr = rawAttrs[j];
        if (!attr || typeof attr !== 'object' || Array.isArray(attr)) return false;
        const fmtSize = getVertexFormatByteSize(attr.format);
        if (fmtSize === 0) return false;
        const align = fmtSize < 4 ? fmtSize : 4;
        const off = attr.offset;
        if (
          typeof off !== 'number' ||
          !Number.isFinite(off) ||
          off < 0 ||
          Math.floor(off) !== off ||
          off % align !== 0
        ) {
          return false;
        }
        if (isValidPositiveStride) {
          if (rawStride < fmtSize || off + fmtSize > rawStride) return false;
        } else if (off + fmtSize > maxVertexBufferArrayStride) {
          return false;
        }
        const loc = attr.shaderLocation;
        if (!Number.isInteger(loc) || loc < 0 || loc >= maxVertexAttributes) return false;
        const bit = 1 << loc;
        if ((usedLocMask & bit) !== 0) return false;
        usedLocMask |= bit;
      }
    }
    return true;
  }

  /**
   * Build a WebGPU-valid `GPUVertexBufferLayout[]` array for a given byte stride and/or
   * G34 fallback profile.
   *
   * - `fullscreen_triangle_cbv` / `default` -> `[]` (`@builtin(vertex_index)` shaders)
   * - `textured_quad_24b` or stride 24 -> 24B layout (`float32x4` @ 0 loc 0 + `float32x2` @ 16 loc 1)
   * - Other positive strides -> 4-byte aligned, clamped to `maxVertexBufferArrayStride`.
   *
   * @param {number} vertexStride
   * @param {{
   *   fallbackProfile?: string | null,
   *   profile?: string | null,
   *   stepMode?: 'vertex' | 'instance',
   *   maxVertexBufferArrayStride?: number,
   * }} [options]
   * @returns {Array<GPUVertexBufferLayout>}
   */
  function buildVertexBufferLayoutForStride(vertexStride, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const stepMode = opts.stepMode === 'instance' ? 'instance' : 'vertex';
    const rawProfile =
      typeof opts.fallbackProfile === 'string' && opts.fallbackProfile.trim().length > 0
        ? opts.fallbackProfile
        : typeof opts.profile === 'string' && opts.profile.trim().length > 0
          ? opts.profile
          : null;

    if (rawProfile !== null) {
      const profile = normalizeFallbackProfile(rawProfile);
      if (profile === 'fullscreen_triangle_cbv' || profile === 'default') {
        return [];
      }
      if (profile === 'textured_quad_24b') {
        return [cloneFrame1VertexLayout24B(stepMode)];
      }
      if (profile === 'splash_rect_24b') {
        return [cloneFrame1SplashRect24B(stepMode)];
      }
    }

    if (typeof vertexStride !== 'number' || !Number.isFinite(vertexStride) || vertexStride <= 0) {
      return [];
    }

    const { maxVertexBufferArrayStride } = resolveVertexLimits(opts);
    const alignedStride = Math.min(maxVertexBufferArrayStride, alignUp4(Math.max(4, vertexStride)));

    if (alignedStride >= FRAME1_VERTEX_STRIDE_24B) {
      return [
        {
          arrayStride: alignedStride,
          stepMode,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
          ],
        },
      ];
    }

    const format =
      alignedStride >= 16
        ? 'float32x4'
        : alignedStride >= 12
          ? 'float32x3'
          : alignedStride >= 8
            ? 'float32x2'
            : 'float32';

    return [
      {
        arrayStride: alignedStride,
        stepMode,
        attributes: [{ shaderLocation: 0, offset: 0, format }],
      },
    ];
  }

  function normalizeVertexBufferLayoutsInternal(
    buffers,
    options = null,
    reasons = null,
    noCloneIfUnchanged = false
  ) {
    const opts = options && typeof options === 'object' ? options : null;
    const maxVertexBuffers =
      opts !== null && Number.isInteger(opts.maxVertexBuffers) && opts.maxVertexBuffers > 0
        ? opts.maxVertexBuffers
        : DEFAULT_MAX_VERTEX_BUFFERS;
    const maxVertexAttributes =
      opts !== null && Number.isInteger(opts.maxVertexAttributes) && opts.maxVertexAttributes > 0
        ? opts.maxVertexAttributes
        : DEFAULT_MAX_VERTEX_ATTRIBUTES;
    const rawMaxStride =
      opts !== null &&
      Number.isInteger(opts.maxVertexBufferArrayStride) &&
      opts.maxVertexBufferArrayStride >= 4
        ? opts.maxVertexBufferArrayStride
        : DEFAULT_MAX_VERTEX_BUFFER_STRIDE;
    const maxVertexBufferArrayStride = Math.max(4, alignDown(rawMaxStride, 4));

    const rawProfile =
      opts !== null && typeof opts.fallbackProfile === 'string' && opts.fallbackProfile.length > 0
        ? FALLBACK_PROFILE_MAP.has(opts.fallbackProfile) || opts.fallbackProfile.trim().length > 0
          ? opts.fallbackProfile
          : null
        : opts !== null && typeof opts.profile === 'string' && opts.profile.length > 0
          ? FALLBACK_PROFILE_MAP.has(opts.profile) || opts.profile.trim().length > 0
            ? opts.profile
            : null
          : null;

    if (rawProfile !== null) {
      const profile = normalizeFallbackProfile(rawProfile);
      if (profile === 'fullscreen_triangle_cbv' || profile === 'default') {
        const alreadyEmpty = Array.isArray(buffers) && buffers.length === 0;
        if (!alreadyEmpty) {
          pushUniqueReason(reasons, 'fallback-empty-vertex-buffers');
        }
        _vblNormScratch.buffers = alreadyEmpty && noCloneIfUnchanged ? buffers : [];
        _vblNormScratch.changed = !alreadyEmpty;
        return _vblNormScratch;
      }
      if (profile === 'textured_quad_24b') {
        const alreadyCanonical = isCanonical24BLayoutList(buffers);
        if (!alreadyCanonical) {
          pushUniqueReason(reasons, 'fallback-24b-vertex-layout');
        }
        _vblNormScratch.buffers =
          alreadyCanonical && noCloneIfUnchanged ? buffers : [cloneFrame1VertexLayout24B('vertex')];
        _vblNormScratch.changed = !alreadyCanonical;
        return _vblNormScratch;
      }
      if (profile === 'splash_rect_24b') {
        const alreadyCanonical = isCanonicalSplashRect24BLayoutList(buffers);
        if (!alreadyCanonical) {
          pushUniqueReason(reasons, 'fallback-splash-rect-24b-vertex-layout');
        }
        _vblNormScratch.buffers =
          alreadyCanonical && noCloneIfUnchanged ? buffers : [cloneFrame1SplashRect24B('vertex')];
        _vblNormScratch.changed = !alreadyCanonical;
        return _vblNormScratch;
      }
    }

    if (
      noCloneIfUnchanged &&
      isVertexBufferLayoutsAlreadyCanonical(
        buffers,
        maxVertexBuffers,
        maxVertexAttributes,
        maxVertexBufferArrayStride
      )
    ) {
      _vblNormScratch.buffers = buffers;
      _vblNormScratch.changed = false;
      return _vblNormScratch;
    }

    if (typeof buffers === 'number') {
      const built = buildVertexBufferLayoutForStride(buffers, opts || undefined);
      pushUniqueReason(reasons, 'stride-to-vertex-layout');
      _vblNormScratch.buffers = built;
      _vblNormScratch.changed = true;
      return _vblNormScratch;
    }

    if (buffers === undefined || buffers === null) {
      if (
        opts !== null &&
        typeof opts.vertexStride === 'number' &&
        Number.isFinite(opts.vertexStride) &&
        opts.vertexStride > 0
      ) {
        const built = buildVertexBufferLayoutForStride(opts.vertexStride, opts);
        pushUniqueReason(reasons, 'vertex-stride-layout-synthesized');
        _vblNormScratch.buffers = built;
        _vblNormScratch.changed = true;
        return _vblNormScratch;
      }
      const changed = buffers === null;
      if (changed) {
        pushUniqueReason(reasons, 'null-vertex-buffers-cleared');
      }
      _vblNormScratch.buffers = [];
      _vblNormScratch.changed = changed;
      return _vblNormScratch;
    }

    if (!Array.isArray(buffers)) {
      pushUniqueReason(reasons, 'invalid-vertex-buffers-cleared');
      _vblNormScratch.buffers = [];
      _vblNormScratch.changed = true;
      return _vblNormScratch;
    }

    if (buffers.length === 0) {
      if (
        opts !== null &&
        typeof opts.vertexStride === 'number' &&
        Number.isFinite(opts.vertexStride) &&
        opts.vertexStride > 0
      ) {
        const built = buildVertexBufferLayoutForStride(opts.vertexStride, opts);
        pushUniqueReason(reasons, 'vertex-stride-layout-synthesized');
        _vblNormScratch.buffers = built;
        _vblNormScratch.changed = true;
        return _vblNormScratch;
      }
      _vblNormScratch.buffers = noCloneIfUnchanged ? buffers : [];
      _vblNormScratch.changed = false;
      return _vblNormScratch;
    }

    let changed = false;
    if (buffers.length > maxVertexBuffers) {
      changed = true;
      pushUniqueReason(reasons, 'clamped-vertex-buffer-count');
    }

    const useBitmask = maxVertexAttributes <= 31;
    let usedLocMask = 0;
    const usedLocations = useBitmask ? null : new Set();
    const normalizedBuffers = [];
    const slotCount = Math.min(buffers.length, maxVertexBuffers);

    for (let i = 0; i < slotCount; i += 1) {
      const buf = buffers[i];
      if (buf === null) {
        // WebGPU allows sparse `null` vertex buffer slots to preserve subsequent slot indices.
        normalizedBuffers.push(null);
        continue;
      }
      if (!buf || typeof buf !== 'object' || Array.isArray(buf)) {
        changed = true;
        pushUniqueReason(reasons, 'dropped-invalid-vertex-buffer');
        continue;
      }

      let stepMode = 'vertex';
      if (buf.stepMode === 'instance') {
        stepMode = 'instance';
      } else if (buf.stepMode !== undefined && buf.stepMode !== 'vertex') {
        changed = true;
        pushUniqueReason(reasons, 'normalized-step-mode');
      }

      const rawStride = buf.arrayStride;
      const isExplicitZero = rawStride === 0;
      const isValidPositiveStride =
        typeof rawStride === 'number' && Number.isFinite(rawStride) && rawStride > 0;

      let stride = 0;
      if (isValidPositiveStride) {
        const aligned = Math.min(maxVertexBufferArrayStride, alignUp4(rawStride));
        if (aligned !== rawStride) {
          changed = true;
          pushUniqueReason(reasons, 'clamped-vertex-stride');
        }
        stride = aligned;
      } else if (isExplicitZero) {
        stride = 0;
      } else {
        changed = true;
        pushUniqueReason(reasons, 'invalid-vertex-stride');
      }

      const rawAttrs = buf.attributes;
      const normalizedAttrs = [];

      if (Array.isArray(rawAttrs) && rawAttrs.length > 0) {
        for (let j = 0; j < rawAttrs.length; j += 1) {
          const attr = rawAttrs[j];
          if (!attr || typeof attr !== 'object' || Array.isArray(attr)) {
            changed = true;
            pushUniqueReason(reasons, 'dropped-invalid-vertex-attribute');
            continue;
          }

          let format = attr.format;
          let fmtSize = getVertexFormatByteSize(format);
          if (fmtSize === 0) {
            format =
              stride >= 16 || stride === 0
                ? 'float32x4'
                : stride >= 12
                  ? 'float32x3'
                  : stride >= 8
                    ? 'float32x2'
                    : 'float32';
            fmtSize = getVertexFormatByteSize(format);
            changed = true;
            pushUniqueReason(reasons, 'fallback-vertex-format');
          }

          const align = Math.min(4, fmtSize);
          let offset;
          if (typeof attr.offset !== 'number' || !Number.isFinite(attr.offset) || attr.offset < 0) {
            offset = 0;
            changed = true;
            pushUniqueReason(reasons, 'clamped-vertex-offset');
          } else {
            const floored = Math.floor(attr.offset);
            offset = alignDown(floored, align);
            if (offset !== attr.offset) {
              changed = true;
              pushUniqueReason(reasons, 'aligned-vertex-offset');
            }
          }

          if (isValidPositiveStride) {
            if (stride < fmtSize) {
              stride = Math.min(maxVertexBufferArrayStride, alignUp4(fmtSize));
              offset = 0;
              changed = true;
              pushUniqueReason(reasons, 'expanded-vertex-stride');
            } else if (offset + fmtSize > stride) {
              offset = alignDown(stride - fmtSize, align);
              changed = true;
              pushUniqueReason(reasons, 'clamped-vertex-offset');
            }
          } else if (isExplicitZero) {
            if (offset + fmtSize > maxVertexBufferArrayStride) {
              offset = alignDown(maxVertexBufferArrayStride - fmtSize, align);
              changed = true;
              pushUniqueReason(reasons, 'clamped-vertex-offset');
            }
          } else {
            if (offset + fmtSize > maxVertexBufferArrayStride) {
              offset = alignDown(maxVertexBufferArrayStride - fmtSize, align);
              changed = true;
              pushUniqueReason(reasons, 'clamped-vertex-offset');
            }
            const required = Math.min(maxVertexBufferArrayStride, alignUp4(offset + fmtSize));
            if (required > stride) {
              stride = required;
            }
          }

          let loc = attr.shaderLocation;
          const locInvalidOrUsed =
            !Number.isInteger(loc) ||
            loc < 0 ||
            loc >= maxVertexAttributes ||
            (useBitmask ? (usedLocMask & (1 << loc)) !== 0 : usedLocations.has(loc));
          if (locInvalidOrUsed) {
            const nextLoc = useBitmask
              ? nextFreeVertexLocationMask(usedLocMask, maxVertexAttributes)
              : nextFreeVertexLocation(usedLocations, maxVertexAttributes);
            if (nextLoc < 0) {
              changed = true;
              pushUniqueReason(reasons, 'clamped-vertex-attribute-count');
              continue;
            }
            loc = nextLoc;
            changed = true;
            pushUniqueReason(reasons, 'reassigned-vertex-location');
          }

          if (useBitmask) {
            usedLocMask |= 1 << loc;
          } else {
            usedLocations.add(loc);
          }
          normalizedAttrs.push({
            shaderLocation: loc,
            offset,
            format,
          });
        }
      } else {
        if (!Array.isArray(rawAttrs)) {
          changed = true;
        }
        if (stride > 0) {
          const synthesized = buildVertexBufferLayoutForStride(stride, {
            stepMode,
            maxVertexBufferArrayStride,
          });
          const templateAttrs = synthesized.length > 0 ? synthesized[0].attributes : [];
          for (let k = 0; k < templateAttrs.length; k += 1) {
            const tpl = templateAttrs[k];
            const tplUsed = useBitmask
              ? (usedLocMask & (1 << tpl.shaderLocation)) !== 0
              : usedLocations.has(tpl.shaderLocation);
            const loc = tplUsed
              ? useBitmask
                ? nextFreeVertexLocationMask(usedLocMask, maxVertexAttributes)
                : nextFreeVertexLocation(usedLocations, maxVertexAttributes)
              : tpl.shaderLocation;
            if (loc < 0) {
              break;
            }
            if (useBitmask) {
              usedLocMask |= 1 << loc;
            } else {
              usedLocations.add(loc);
            }
            normalizedAttrs.push({
              shaderLocation: loc,
              offset: tpl.offset,
              format: tpl.format,
            });
          }
          changed = true;
          pushUniqueReason(
            reasons,
            stride === FRAME1_VERTEX_STRIDE_24B
              ? 'synthesized-24b-attributes'
              : 'synthesized-vertex-attributes'
          );
        } else if (!isExplicitZero) {
          changed = true;
          pushUniqueReason(reasons, 'dropped-empty-invalid-vertex-buffer');
          continue;
        }
      }

      normalizedBuffers.push({
        arrayStride: stride,
        stepMode,
        attributes: normalizedAttrs,
      });
    }

    _vblNormScratch.buffers = normalizedBuffers;
    _vblNormScratch.changed = changed;
    return _vblNormScratch;
  }

  /**
   * Normalize WebGPU vertex buffer layouts for real Frame-1 Xbox draws (including 24-byte-stride
   * `DrawInstanced(3, 1)` buffers) and G34 fallback shader profiles (`fullscreen_triangle_cbv`,
   * `textured_quad_24b`, `default`). Clamps invalid strides/offsets and deduplicates locations.
   *
   * @param {Array<GPUVertexBufferLayout> | number | null | undefined} buffers
   * @param {{
   *   fallbackProfile?: string | null,
   *   profile?: string | null,
   *   vertexStride?: number,
   *   maxVertexBuffers?: number,
   *   maxVertexAttributes?: number,
   *   maxVertexBufferArrayStride?: number,
   * }} [options]
   * @returns {Array<GPUVertexBufferLayout>}
   */
  function normalizeVertexBufferLayouts(buffers, options = null) {
    const res = normalizeVertexBufferLayoutsInternal(buffers, options, null, false);
    const out = res.buffers;
    res.buffers = null;
    return out;
  }

  /**
   * Build a fresh `GPUBindGroupLayoutDescriptor` for group(0) matching a G34 fallback profile:
   * - `fullscreen_triangle_cbv`: `binding(0)` uniform CBV (vertex | fragment, minBindingSize 256)
   * - `textured_quad_24b`: `binding(0)` 2D float texture + `binding(1)` filtering sampler (fragment)
   * - `default`: empty `entries: []`
   *
   * @param {string | null | undefined} profile
   * @returns {GPUBindGroupLayoutDescriptor}
   */
  function buildFallbackBindGroupLayoutDescriptor(profile) {
    const canonical = normalizeFallbackProfile(profile);
    const template = FALLBACK_BIND_GROUP_ENTRIES[canonical] || FALLBACK_BIND_GROUP_ENTRIES.default;
    const entries = template.map((entry) => {
      const copy = {
        binding: entry.binding,
        visibility: entry.visibility,
      };
      if (entry.buffer) copy.buffer = { ...entry.buffer };
      if (entry.texture) copy.texture = { ...entry.texture };
      if (entry.sampler) copy.sampler = { ...entry.sampler };
      return copy;
    });
    return {
      label: `fallback-bgl:${canonical}:group0`,
      entries,
    };
  }

  /**
   * Normalize a `GPURenderPipelineDescriptor` for safe WebGPU validation without mutating the
   * caller's original descriptor. Already-valid non-fallback descriptors pass through untouched.
   *
   * @param {GPURenderPipelineDescriptor} descriptor
   * @param {{
   *   fallbackProfile?: string | null,
   *   profile?: string | null,
   *   isFallback?: boolean,
   *   vertexStride?: number,
   *   fallbackLayout?: 'auto' | GPUPipelineLayout,
   *   defaultColorFormat?: string,
   *   forceFallbackEntryPoints?: boolean,
   *   maxVertexBuffers?: number,
   *   maxVertexAttributes?: number,
   *   maxVertexBufferArrayStride?: number,
   * }} [options]
   * @returns {{
   *   descriptor: GPURenderPipelineDescriptor,
   *   normalized: boolean,
   *   vertexLayoutNormalized: boolean,
   *   layoutNormalized: boolean,
   *   fallbackProfile: 'default' | 'fullscreen_triangle_cbv' | 'textured_quad_24b' | null,
   *   reasons: Array<string>,
   * }}
   */
  function normalizeRenderPipelineDescriptor(descriptor, options = null, out = null) {
    if (!descriptor || typeof descriptor !== 'object' || Array.isArray(descriptor)) {
      throw new TypeError('normalizeRenderPipelineDescriptor requires a descriptor object');
    }

    const opts = options && typeof options === 'object' ? options : null;
    const fallbackProfile = detectFallbackProfile(descriptor, opts);
    const defaultColorFormat =
      opts !== null && typeof opts.defaultColorFormat === 'string' && opts.defaultColorFormat.length > 0
        ? opts.defaultColorFormat
        : DEFAULT_COLOR_FORMAT;

    let reasons;
    if (out !== null && Array.isArray(out.reasons)) {
      reasons = out.reasons;
      reasons.length = 0;
    } else {
      reasons = [];
    }

    let layoutNormalized = false;
    let vertexLayoutNormalized = false;
    let otherNormalized = false;

    const hasHelperMeta =
      Object.prototype.hasOwnProperty.call(descriptor, 'fallbackProfile') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vertexStride') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vsCode') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'fsCode') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'psCode') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vertexCode') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'fragmentCode') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vsReflection') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'psReflection') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vsOutputs') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'vs_outputs') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'psInputs') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'ps_inputs') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'rectListExpanded') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'rect_list_expanded') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'roPack') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'ro_pack') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'stSpill') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'st_spill');

    // 1. Pipeline layout normalization
    const rawLayout = descriptor.layout;
    const hasValidRawLayout =
      rawLayout === 'auto' || (rawLayout !== null && typeof rawLayout === 'object');
    let nextLayout = rawLayout;

    if (fallbackProfile !== null) {
      if (opts !== null && opts.fallbackLayout !== undefined && opts.fallbackLayout !== null) {
        if (rawLayout !== opts.fallbackLayout) {
          nextLayout = opts.fallbackLayout;
          layoutNormalized = true;
          pushUniqueReason(reasons, 'fallback-layout-supplied');
        }
      } else if (!hasValidRawLayout) {
        nextLayout = 'auto';
        layoutNormalized = true;
        pushUniqueReason(reasons, 'missing-layout');
      } else if (
        rawLayout !== 'auto' &&
        fallbackPipelineLayoutProfiles.get(rawLayout) !== fallbackProfile
      ) {
        nextLayout = 'auto';
        layoutNormalized = true;
        pushUniqueReason(reasons, 'fallback-layout-auto');
      }
    } else if (!hasValidRawLayout) {
      nextLayout = 'auto';
      layoutNormalized = true;
      pushUniqueReason(reasons, 'missing-layout');
    }

    // 2. Vertex stage & vertex-buffer layout normalization
    let nextVertex = descriptor.vertex;
    if (descriptor.vertex && typeof descriptor.vertex === 'object') {
      const effectiveStride =
        opts !== null && typeof opts.vertexStride === 'number'
          ? opts.vertexStride
          : typeof descriptor.vertexStride === 'number'
            ? descriptor.vertexStride
            : undefined;

      const shouldInspectBuffers =
        fallbackProfile !== null ||
        descriptor.vertex.buffers !== undefined ||
        (typeof effectiveStride === 'number' &&
          Number.isFinite(effectiveStride) &&
          effectiveStride > 0);

      let nextBuffers = descriptor.vertex.buffers;
      if (shouldInspectBuffers) {
        _vblOptsScratch.fallbackProfile = fallbackProfile;
        _vblOptsScratch.vertexStride = effectiveStride;
        _vblOptsScratch.maxVertexBuffers = opts !== null ? opts.maxVertexBuffers : undefined;
        _vblOptsScratch.maxVertexAttributes = opts !== null ? opts.maxVertexAttributes : undefined;
        _vblOptsScratch.maxVertexBufferArrayStride =
          opts !== null ? opts.maxVertexBufferArrayStride : undefined;
        const vblResult = normalizeVertexBufferLayoutsInternal(
          descriptor.vertex.buffers,
          _vblOptsScratch,
          reasons,
          true
        );
        if (vblResult.changed) {
          nextBuffers = vblResult.buffers;
          vertexLayoutNormalized = true;
        }
        vblResult.buffers = null;
      }

      let nextVsEntryPoint = descriptor.vertex.entryPoint;
      if (
        fallbackProfile !== null &&
        (typeof nextVsEntryPoint !== 'string' ||
          nextVsEntryPoint.length === 0 ||
          (opts !== null && opts.forceFallbackEntryPoints === true)) &&
        nextVsEntryPoint !== 'vs_main'
      ) {
        nextVsEntryPoint = 'vs_main';
        otherNormalized = true;
        pushUniqueReason(reasons, 'fallback-vertex-entrypoint');
      }

      const hasVertexCodeMeta =
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'code') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'wgsl') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'reflection') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'vsOutputs') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'vs_outputs') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'rectListExpanded') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'rect_list_expanded') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'roPack') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'ro_pack') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'stSpill') ||
        Object.prototype.hasOwnProperty.call(descriptor.vertex, 'st_spill');

      if (vertexLayoutNormalized || nextVsEntryPoint !== descriptor.vertex.entryPoint || hasVertexCodeMeta) {
        nextVertex = {
          ...descriptor.vertex,
          entryPoint: nextVsEntryPoint,
        };
        if (hasVertexCodeMeta) {
          delete nextVertex.code;
          delete nextVertex.wgsl;
          delete nextVertex.reflection;
          delete nextVertex.vsOutputs;
          delete nextVertex.vs_outputs;
          delete nextVertex.rectListExpanded;
          delete nextVertex.rect_list_expanded;
          delete nextVertex.roPack;
          delete nextVertex.ro_pack;
          delete nextVertex.stSpill;
          delete nextVertex.st_spill;
        }
        if (shouldInspectBuffers && vertexLayoutNormalized) {
          nextVertex.buffers = nextBuffers;
        }
      }
    }

    // 3. Fragment stage normalization
    let nextFragment = descriptor.fragment;
    if (descriptor.fragment && typeof descriptor.fragment === 'object') {
      let fragChanged = false;
      const hasFragmentCodeMeta =
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'code') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'wgsl') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'reflection') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'psInputs') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'ps_inputs') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'roPack') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'ro_pack') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'stSpill') ||
        Object.prototype.hasOwnProperty.call(descriptor.fragment, 'st_spill');
      let nextFsEntryPoint = descriptor.fragment.entryPoint;
      if (
        fallbackProfile !== null &&
        (typeof nextFsEntryPoint !== 'string' ||
          nextFsEntryPoint.length === 0 ||
          (opts !== null && opts.forceFallbackEntryPoints === true)) &&
        nextFsEntryPoint !== 'fs_main'
      ) {
        nextFsEntryPoint = 'fs_main';
        fragChanged = true;
        otherNormalized = true;
        pushUniqueReason(reasons, 'fallback-fragment-entrypoint');
      }

      let nextTargets = descriptor.fragment.targets;
      const targetsResult = normalizeColorTargetsInternal(
        nextTargets,
        defaultColorFormat,
        opts !== null ? opts.deviceFeatures || null : null,
        reasons
      );
      if (targetsResult.changed) {
        nextTargets = targetsResult.targets;
        fragChanged = true;
        otherNormalized = true;
      }
      targetsResult.targets = null;

      if (fragChanged || hasFragmentCodeMeta) {
        nextFragment = {
          ...descriptor.fragment,
          entryPoint: nextFsEntryPoint,
          targets: nextTargets,
        };
        if (hasFragmentCodeMeta) {
          delete nextFragment.code;
          delete nextFragment.wgsl;
          delete nextFragment.reflection;
          delete nextFragment.psInputs;
          delete nextFragment.ps_inputs;
          delete nextFragment.roPack;
          delete nextFragment.ro_pack;
          delete nextFragment.stSpill;
          delete nextFragment.st_spill;
        }
      }
    }

    // 4. Primitive state & depthStencil normalization (WebGPU validation hardening)
    let nextPrimitive = descriptor.primitive;
    let effectiveTopology = 'triangle-list';
    if (descriptor.primitive && typeof descriptor.primitive === 'object') {
      const rawPrim = descriptor.primitive;
      let primCopy = null;

      if (rawPrim.topology !== undefined) {
        if (!VALID_PRIMITIVE_TOPOLOGIES.has(rawPrim.topology)) {
          if (primCopy === null) primCopy = { ...rawPrim };
          otherNormalized = true;
          primCopy.topology = 'triangle-list';
          pushUniqueReason(reasons, 'clamped-primitive-topology');
          effectiveTopology = 'triangle-list';
        } else {
          effectiveTopology = rawPrim.topology;
        }
      }

      const isStripTopology =
        effectiveTopology === 'line-strip' || effectiveTopology === 'triangle-strip';
      if (rawPrim.stripIndexFormat !== undefined) {
        if (!isStripTopology) {
          // WebGPU forbids stripIndexFormat when topology is not line-strip or triangle-strip.
          if (primCopy === null) primCopy = { ...rawPrim };
          otherNormalized = true;
          delete primCopy.stripIndexFormat;
          pushUniqueReason(reasons, 'stripped-strip-index-format');
        } else if (!VALID_STRIP_INDEX_FORMATS.has(rawPrim.stripIndexFormat)) {
          if (primCopy === null) primCopy = { ...rawPrim };
          otherNormalized = true;
          delete primCopy.stripIndexFormat;
          pushUniqueReason(reasons, 'invalid-strip-index-format');
        }
      }

      if (
        rawPrim.unclippedDepth === true &&
        opts !== null &&
        opts.deviceFeatures &&
        typeof opts.deviceFeatures.has === 'function' &&
        !deviceFeaturesHas(opts.deviceFeatures, 'depth-clip-control')
      ) {
        if (primCopy === null) primCopy = { ...rawPrim };
        otherNormalized = true;
        delete primCopy.unclippedDepth;
        pushUniqueReason(reasons, 'stripped-unclipped-depth');
      }

      if (rawPrim.cullMode !== undefined && !VALID_CULL_MODES.has(rawPrim.cullMode)) {
        if (primCopy === null) primCopy = { ...rawPrim };
        otherNormalized = true;
        primCopy.cullMode = 'none';
        pushUniqueReason(reasons, 'normalized-primitive-state');
      }
      if (rawPrim.frontFace !== undefined && !VALID_FRONT_FACES.has(rawPrim.frontFace)) {
        if (primCopy === null) primCopy = { ...rawPrim };
        otherNormalized = true;
        primCopy.frontFace = 'ccw';
        pushUniqueReason(reasons, 'normalized-primitive-state');
      }

      if (primCopy !== null) {
        nextPrimitive = primCopy;
      }
    }

    let stripDepthStencil = false;
    let nextDepthStencil = descriptor.depthStencil;
    if (descriptor.depthStencil === null) {
      stripDepthStencil = true;
      otherNormalized = true;
      pushUniqueReason(reasons, 'null-depth-stencil-cleared');
    } else if (descriptor.depthStencil && typeof descriptor.depthStencil === 'object') {
      const dsRes = normalizeDepthStencilInternal(
        descriptor.depthStencil,
        effectiveTopology,
        reasons
      );
      if (dsRes.changed) {
        nextDepthStencil = dsRes.depthStencil;
        otherNormalized = true;
      }
      dsRes.depthStencil = null;
    }

    const normalized = layoutNormalized || vertexLayoutNormalized || otherNormalized;
    const hasStageCodeMeta =
      nextVertex !== descriptor.vertex || nextFragment !== descriptor.fragment;
    if (!normalized && !hasHelperMeta && !hasStageCodeMeta) {
      if (out !== null) {
        out.descriptor = descriptor;
        out.normalized = false;
        out.vertexLayoutNormalized = false;
        out.layoutNormalized = false;
        out.fallbackProfile = fallbackProfile;
        out.reasons = reasons;
        return out;
      }
      return {
        descriptor,
        normalized: false,
        vertexLayoutNormalized: false,
        layoutNormalized: false,
        fallbackProfile,
        reasons,
      };
    }

    const nextDescriptor = { ...descriptor };
    if (hasHelperMeta) {
      delete nextDescriptor.fallbackProfile;
      delete nextDescriptor.vertexStride;
      delete nextDescriptor.vsCode;
      delete nextDescriptor.fsCode;
      delete nextDescriptor.psCode;
      delete nextDescriptor.vertexCode;
      delete nextDescriptor.fragmentCode;
      delete nextDescriptor.vsReflection;
      delete nextDescriptor.psReflection;
      delete nextDescriptor.vsOutputs;
      delete nextDescriptor.vs_outputs;
      delete nextDescriptor.psInputs;
      delete nextDescriptor.ps_inputs;
      delete nextDescriptor.rectListExpanded;
      delete nextDescriptor.rect_list_expanded;
      delete nextDescriptor.roPack;
      delete nextDescriptor.ro_pack;
      delete nextDescriptor.stSpill;
      delete nextDescriptor.st_spill;
    }
    if (stripDepthStencil) {
      delete nextDescriptor.depthStencil;
    } else if (nextDepthStencil !== undefined) {
      nextDescriptor.depthStencil = nextDepthStencil;
    }
    nextDescriptor.layout = nextLayout;
    if (nextVertex !== undefined) {
      nextDescriptor.vertex = nextVertex;
    }
    if (nextFragment !== undefined) {
      nextDescriptor.fragment = nextFragment;
    }
    if (nextPrimitive !== undefined) {
      nextDescriptor.primitive = nextPrimitive;
    }

    if (out !== null) {
      out.descriptor = nextDescriptor;
      out.normalized = normalized;
      out.vertexLayoutNormalized = vertexLayoutNormalized;
      out.layoutNormalized = layoutNormalized;
      out.fallbackProfile = fallbackProfile;
      out.reasons = reasons;
      return out;
    }
    return {
      descriptor: nextDescriptor,
      normalized,
      vertexLayoutNormalized,
      layoutNormalized,
      fallbackProfile,
      reasons,
    };
  }

  function normalizeComputePipelineDescriptor(descriptor, out = null) {
    if (!descriptor || typeof descriptor !== 'object' || Array.isArray(descriptor)) {
      throw new TypeError('normalizeComputePipelineDescriptor requires a descriptor object');
    }
    const rawLayout = descriptor.layout;
    const hasValidRawLayout =
      rawLayout === 'auto' || (rawLayout !== null && typeof rawLayout === 'object');
    const hasTopMeta =
      Object.prototype.hasOwnProperty.call(descriptor, 'roPack') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'ro_pack') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'stSpill') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'st_spill') ||
      Object.prototype.hasOwnProperty.call(descriptor, 'csReflection');
    const hasComputeMeta =
      Boolean(descriptor.compute && typeof descriptor.compute === 'object') &&
      (Object.prototype.hasOwnProperty.call(descriptor.compute, 'reflection') ||
        Object.prototype.hasOwnProperty.call(descriptor.compute, 'roPack') ||
        Object.prototype.hasOwnProperty.call(descriptor.compute, 'ro_pack') ||
        Object.prototype.hasOwnProperty.call(descriptor.compute, 'stSpill') ||
        Object.prototype.hasOwnProperty.call(descriptor.compute, 'st_spill'));
    if (hasValidRawLayout && !hasTopMeta && !hasComputeMeta) {
      if (out !== null) {
        out.descriptor = descriptor;
        out.normalized = false;
        out.layoutNormalized = false;
        return out;
      }
      return {
        descriptor,
        normalized: false,
        layoutNormalized: false,
      };
    }
    const nextDesc = { ...descriptor };
    if (!hasValidRawLayout) {
      nextDesc.layout = 'auto';
    }
    if (hasTopMeta) {
      delete nextDesc.roPack;
      delete nextDesc.ro_pack;
      delete nextDesc.stSpill;
      delete nextDesc.st_spill;
      delete nextDesc.csReflection;
    }
    if (hasComputeMeta) {
      const nextCompute = { ...descriptor.compute };
      delete nextCompute.reflection;
      delete nextCompute.roPack;
      delete nextCompute.ro_pack;
      delete nextCompute.stSpill;
      delete nextCompute.st_spill;
      nextDesc.compute = nextCompute;
    }
    const layoutNormalized = !hasValidRawLayout;
    const normalized = layoutNormalized;
    if (out !== null) {
      out.descriptor = nextDesc;
      out.normalized = normalized;
      out.layoutNormalized = layoutNormalized;
      return out;
    }
    return {
      descriptor: nextDesc,
      normalized,
      layoutNormalized,
    };
  }

  function hasRenderNormalizationOptions(options) {
    if (!options || typeof options !== 'object') {
      return false;
    }
    for (const k in options) {
      if (!Object.prototype.hasOwnProperty.call(options, k)) continue;
      if (
        k === 'priority' ||
        k === 'priorityTier' ||
        k === 'drawn' ||
        k === 'demand' ||
        k === 'warmup' ||
        k === 'prewarm' ||
        k === '_skipPsoRecord'
      ) {
        continue;
      }
      const v = options[k];
      if (v !== undefined && typeof v !== 'function') {
        return true;
      }
    }
    return false;
  }

  function isDescriptorWrapper(item) {
    return (
      Boolean(item) &&
      typeof item === 'object' &&
      !Array.isArray(item) &&
      Object.prototype.hasOwnProperty.call(item, 'descriptor') &&
      !Object.prototype.hasOwnProperty.call(item, 'vertex') &&
      !Object.prototype.hasOwnProperty.call(item, 'compute')
    );
  }

  const exportedApi = {
    DEFAULT_MAX_VERTEX_BUFFERS,
    DEFAULT_MAX_VERTEX_ATTRIBUTES,
    DEFAULT_MAX_VERTEX_BUFFER_STRIDE,
    DEFAULT_COLOR_FORMAT,
    FRAME1_VERTEX_STRIDE_24B,
    FRAME1_CBV_MIN_BINDING_SIZE,
    SHADER_STAGE_BITS,
    VERTEX_FORMAT_BYTE_SIZES,
    FRAME1_VERTEX_LAYOUT_24B,
    FRAME1_SPLASH_RECT_LAYOUT_24B,
    FALLBACK_BIND_GROUP_ENTRIES,
    DEFAULT_SAMPLER_DESCRIPTORS,
    WGPK_LABEL_RE,
    U64_MASK,
    fnv1a64Hex,
    formatHashHex64,
    normalizeShaderId,
    getRegisteredObjectId,
    setRegisteredObjectId,
    setRegisteredObjectIdDirect,
    getShaderModuleRegistryVersion,
    setFallbackPipelineLayoutProfile,
    getFallbackPipelineLayoutProfile,
    getOpaqueObjectId,
    resolveGpuHandleToken,
    resolveGpuHandleFast,
    isLikelyFallbackModule,
    isFastRenderDescriptor,
    isFastComputeDescriptor,
    buildFastPipelineKey,
    hashDescriptorKey,
    computeFastRenderIntHash,
    computeFastComputeIntHash,
    computeFastDescriptorHash,
    captureRenderSnapshot,
    matchesRenderSnapshot,
    captureComputeSnapshot,
    matchesComputeSnapshot,
    normalizeVisibility,
    isRtArenaReflectionBinding,
    isRoPackReflectionBinding,
    isStSpillReflectionBinding,
    isRuntimeGroup3ReflectionBinding,
    normalizeReflectionBinding,
    normalizeDefaultSamplerKind,
    buildDefaultSamplerDescriptor,
    isSrgbColorFormat,
    descriptorHasBlendState,
    descriptorHasSrgbTarget,
    entryHasInlineSampler,
    descriptorHasInlineSampler,
    normalizeFallbackProfile,
    detectModuleFallbackProfile,
    detectFallbackProfile,
    getVertexFormatByteSize,
    buildVertexBufferLayoutForStride,
    normalizeVertexBufferLayouts,
    buildFallbackBindGroupLayoutDescriptor,
    normalizeRenderPipelineDescriptor,
    normalizeComputePipelineDescriptor,
    hasRenderNormalizationOptions,
    isDescriptorWrapper,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PipelineKeyCodec = exportedApi;
  } else if (root) {
    root.PlayGta6PipelineKeyCodec = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
