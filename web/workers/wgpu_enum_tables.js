// Frozen WebGPU ABI enum lookup tables, opcode/payload constants, and pure enum/format
// capability validators extracted from render_state_packets.js (Issue #2295).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6WgpuEnumTables) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

(function (globalScope) {
  'use strict';

  // "WebGPU enum codes" (docs/gpu_commands.md): numbering of the pso::Wgpu* enums and the *_name()
  // tables in runtime/gpu/pso_cache.{h,cpp}. tests/test_render_state_packets.mjs cross-checks them.
  const TEXTURE_FORMAT_NAMES = Object.freeze([
    'undefined', 'r8unorm', 'r8snorm', 'r8uint', 'r8sint', 'r16unorm', 'r16snorm', 'r16uint',
    'r16sint', 'r16float', 'rg8unorm', 'rg8snorm', 'rg8uint', 'rg8sint', 'r32uint', 'r32sint',
    'r32float', 'rg16unorm', 'rg16snorm', 'rg16uint', 'rg16sint', 'rg16float', 'rgba8unorm',
    'rgba8unorm-srgb', 'rgba8snorm', 'rgba8uint', 'rgba8sint', 'bgra8unorm', 'bgra8unorm-srgb',
    'rgb9e5ufloat', 'rgb10a2uint', 'rgb10a2unorm', 'rg11b10ufloat', 'rg32uint', 'rg32sint',
    'rg32float', 'rgba16unorm', 'rgba16snorm', 'rgba16uint', 'rgba16sint', 'rgba16float',
    'rgba32uint', 'rgba32sint', 'rgba32float', 'stencil8', 'depth16unorm', 'depth24plus',
    'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8', 'bc1-rgba-unorm',
    'bc1-rgba-unorm-srgb', 'bc2-rgba-unorm', 'bc2-rgba-unorm-srgb', 'bc3-rgba-unorm',
    'bc3-rgba-unorm-srgb', 'bc4-r-unorm', 'bc4-r-snorm', 'bc5-rg-unorm', 'bc5-rg-snorm',
    'bc6h-rgb-ufloat', 'bc6h-rgb-float', 'bc7-rgba-unorm', 'bc7-rgba-unorm-srgb',
  ]);
  const VERTEX_FORMAT_NAMES = Object.freeze([
    'undefined', 'uint8', 'uint8x2', 'uint8x4', 'sint8', 'sint8x2', 'sint8x4', 'unorm8', 'unorm8x2',
    'unorm8x4', 'snorm8', 'snorm8x2', 'snorm8x4', 'uint16', 'uint16x2', 'uint16x4', 'sint16',
    'sint16x2', 'sint16x4', 'unorm16', 'unorm16x2', 'unorm16x4', 'snorm16', 'snorm16x2', 'snorm16x4',
    'float16', 'float16x2', 'float16x4', 'float32', 'float32x2', 'float32x3', 'float32x4', 'uint32',
    'uint32x2', 'uint32x3', 'uint32x4', 'sint32', 'sint32x2', 'sint32x3', 'sint32x4',
    'unorm10-10-10-2', 'unorm8x4-bgra',
  ]);
  const BLEND_FACTOR_NAMES = Object.freeze([
    'zero', 'one', 'src', 'one-minus-src', 'src-alpha', 'one-minus-src-alpha', 'dst', 'one-minus-dst',
    'dst-alpha', 'one-minus-dst-alpha', 'src-alpha-saturated', 'constant', 'one-minus-constant',
    'src1', 'one-minus-src1', 'src1-alpha', 'one-minus-src1-alpha',
  ]);
  const BLEND_OPERATION_NAMES = Object.freeze(['add', 'subtract', 'reverse-subtract', 'min', 'max']);
  const COMPARE_FUNCTION_NAMES = Object.freeze([
    'undefined', 'never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always',
  ]);
  const STENCIL_OPERATION_NAMES = Object.freeze([
    'keep', 'zero', 'replace', 'invert', 'increment-clamp', 'decrement-clamp', 'increment-wrap',
    'decrement-wrap',
  ]);
  const CULL_MODE_NAMES = Object.freeze(['none', 'front', 'back']);
  const FRONT_FACE_NAMES = Object.freeze(['ccw', 'cw']);
  const PRIMITIVE_TOPOLOGY_NAMES = Object.freeze([
    'triangle-list', 'triangle-strip', 'line-list', 'line-strip', 'point-list',
  ]);
  const INDEX_FORMAT_NAMES = Object.freeze(['undefined', 'uint16', 'uint32']);
  const VERTEX_STEP_MODE_NAMES = Object.freeze(['unused', 'vertex', 'instance']);
  const LOAD_OP_NAMES = Object.freeze(['undefined', 'load', 'clear']);
  const STORE_OP_NAMES = Object.freeze(['undefined', 'store', 'discard']);
  const TEXTURE_ASPECT_NAMES = Object.freeze(['all', 'depth-only', 'stencil-only']);

  // Packet-level enums defined in runtime/abi/playgta6_abi.h.
  const VIEW_DIMENSION_NAMES = Object.freeze([
    'undefined', '1d', '2d', '2d-array', 'cube', 'cube-array', '3d',
  ]);
  const BINDING_LAYOUT_TYPE = Object.freeze({ BUFFER: 0, SAMPLER: 1, TEXTURE: 2, STORAGE_TEXTURE: 3 });
  const BUFFER_BINDING_TYPE_NAMES = Object.freeze(['uniform', 'storage', 'read-only-storage']);
  const SAMPLER_BINDING_TYPE_NAMES = Object.freeze(['filtering', 'non-filtering', 'comparison']);
  const TEXTURE_SAMPLE_TYPE_NAMES = Object.freeze(['float', 'unfilterable-float', 'depth', 'sint', 'uint']);
  const STORAGE_TEXTURE_ACCESS_NAMES = Object.freeze(['write-only', 'read-only', 'read-write']);
  const ADDRESS_MODE_NAMES = Object.freeze(['clamp-to-edge', 'repeat', 'mirror-repeat']);
  const FILTER_MODE_NAMES = Object.freeze(['nearest', 'linear']);
  const BIND_RESOURCE_TYPE = Object.freeze({ BUFFER: 0, TEXTURE_VIEW: 1, SAMPLER: 2 });

  const V2_OPCODES = Object.freeze({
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
  });

  // Native-executor extension opcodes outside GpuOpcode (runtime/abi/playgta6_abi.h
  // kGpuOpcodeCopyTexture = 62, kGpuOpcodeClearTexture = 63).
  // Kept separate from V2_OPCODES so enum parity tests against GpuOpcode stay exact.
  const OPCODE_COPY_TEXTURE = 62;
  const COPY_TEXTURE_PAYLOAD_BYTES = 56;
  const OPCODE_CLEAR_TEXTURE = 63;
  const CLEAR_TEXTURE_PAYLOAD_BYTES = 8;

  const TEXTURE_DIMENSION_NAMES = Object.freeze(['1d', '2d', '3d']);

  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const MANIFEST_REFERENCE_FLAG = 0x1;
  const BINDING_ARRAYS_LAYOUT_FLAG = 0x2;
  const BINDING_ARRAYS_BG_FLAG = 0x1;
  const RT_ARENA_GROUP_INDEX = 3;
  const RT_ARENA_BINDING_MIN = 16;
  const RT_ARENA_BINDING_MAX = 21;
  const KEY_OFFSET = 16; // CreateRenderPipeline2: header, then the 376-byte key
  const KEY_SIZE = 376;
  const CREATE_TEXTURE2_BYTES = 40;
  const MAX_TEXTURE_VIEW_FORMATS = 8;

  // Fixed-size binary packet byte lengths for ABI v2 codecs.
  const VIEWPORT_PACKET_BYTES = 24;
  const SCISSOR_PACKET_BYTES = 16;
  const BLEND_CONSTANTS_PACKET_BYTES = 16;
  const STENCIL_REF_PACKET_BYTES = 4;
  const PRIMITIVE_TOPOLOGY_PACKET_BYTES = 5;
  const SAMPLER2_PACKET_BYTES = 24;
  const TEXTURE_VIEW_DESC_BYTES = 16;
  const BIND_GROUP_LAYOUT_ENTRY_BYTES = 24;
  const BEGIN_RENDER_PASS_BYTES = 368;

  const GPU_BUFFER_USAGE_INDEX = 0x0010;
  const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
  const GPU_BUFFER_USAGE_STORAGE = 0x0080;
  const GPU_BUFFER_USAGE_INDIRECT = 0x0100;
  const GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST = GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_STORAGE | 0x0008;
  const INDIRECT_DRAW_BYTES = 16;
  const INDIRECT_DRAW_INDEXED_BYTES = 20;
  const INDIRECT_DISPATCH_BYTES = 12;
  const DEFAULT_MAX_VERTEX_BUFFER_ARRAY_STRIDE = 2048;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;
  const DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT = 256;
  const DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT = 256;
  const DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE = 65536;
  const DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE = 134217728;
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x0001;
  const GPU_TEXTURE_USAGE_COPY_DST = 0x0002;
  const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x0004;
  const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x0008;
  const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x0010;
  const GPU_SHADER_STAGE_VERTEX = 0x1;
  const GPU_SHADER_STAGE_ALL_MASK = 0x7;

  const EMPTY_DYNAMIC_OFFSETS = Object.freeze([]);
  const EMPTY_WARNINGS = Object.freeze([]);
  const EMPTY_TEXTURE_VIEW_DESC = Object.freeze({});

  const SRGB_SIBLING_FORMATS = Object.freeze({
    rgba8unorm: 'rgba8unorm-srgb',
    'rgba8unorm-srgb': 'rgba8unorm',
    bgra8unorm: 'bgra8unorm-srgb',
    'bgra8unorm-srgb': 'bgra8unorm',
    'bc1-rgba-unorm': 'bc1-rgba-unorm-srgb',
    'bc1-rgba-unorm-srgb': 'bc1-rgba-unorm',
    'bc2-rgba-unorm': 'bc2-rgba-unorm-srgb',
    'bc2-rgba-unorm-srgb': 'bc2-rgba-unorm',
    'bc3-rgba-unorm': 'bc3-rgba-unorm-srgb',
    'bc3-rgba-unorm-srgb': 'bc3-rgba-unorm',
    'bc7-rgba-unorm': 'bc7-rgba-unorm-srgb',
    'bc7-rgba-unorm-srgb': 'bc7-rgba-unorm',
  });
  // #1937/#1944 compute float-texture readback formats that may be read back via ReadbackTexture.
  const FLOAT_READBACK_STORAGE_FORMATS = Object.freeze(
    new Set(['r16float', 'rg16float', 'rgba16float', 'r32float', 'rg32float', 'rgba32float'])
  );
  const NORM16_TO_FLOAT16_FALLBACK = Object.freeze({
    r16unorm: 'r16float',
    r16snorm: 'r16float',
    rg16unorm: 'rg16float',
    rg16snorm: 'rg16float',
    rgba16unorm: 'rgba16float',
    rgba16snorm: 'rgba16float',
  });
  const DUAL_SOURCE_BLEND_FACTORS = Object.freeze(
    new Set(['src1', 'one-minus-src1', 'src1-alpha', 'one-minus-src1-alpha'])
  );
  const ALPHA_LESS_COLOR_FORMATS = Object.freeze(
    new Set([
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
      'rg16unorm',
      'rg16snorm',
      'rg16uint',
      'rg16sint',
      'rg16float',
      'r32uint',
      'r32sint',
      'r32float',
      'rg32uint',
      'rg32sint',
      'rg32float',
      'rg11b10ufloat',
      'rgb9e5ufloat',
    ])
  );

  const CORE_READ_WRITE_STORAGE_FORMATS = Object.freeze(new Set(['r32uint', 'r32sint', 'r32float']));
  const TIER2_READ_WRITE_STORAGE_FORMATS = Object.freeze(
    new Set([
      'r8unorm',
      'r8uint',
      'r8sint',
      'rgba8unorm',
      'rgba8uint',
      'rgba8sint',
      'r16uint',
      'r16sint',
      'r16float',
      'rgba16uint',
      'rgba16sint',
      'rgba16float',
      'rgba32uint',
      'rgba32sint',
      'rgba32float',
    ])
  );

  const DEFAULT_ENTRY_POINTS = Object.freeze({
    vertex: 'vs_main',
    fragment: 'fs_main',
    compute: 'cs_main',
  });

  const DEPTH_TEXTURE_FORMATS = Object.freeze(
    new Set([
      'depth16unorm',
      'depth24plus',
      'depth24plus-stencil8',
      'depth32float',
      'depth32float-stencil8',
    ])
  );

  const FLOAT32_TEXTURE_FORMATS = Object.freeze(
    new Set(['r32float', 'rg32float', 'rgba32float'])
  );

  // 16-bit normalized formats are always 'unfilterable-float' in WebGPU (even with texture-formats-tier1).
  const NORM16_TEXTURE_FORMATS = Object.freeze(
    new Set(['r16unorm', 'rg16unorm', 'rgba16unorm', 'r16snorm', 'rg16snorm', 'rgba16snorm'])
  );

  // Core WebGPU storage-compatible texture formats ("Texture Format Capabilities").
  const CORE_STORAGE_TEXTURE_FORMATS = Object.freeze(
    new Set([
      'rgba8unorm',
      'rgba8snorm',
      'rgba8uint',
      'rgba8sint',
      'rgba16uint',
      'rgba16sint',
      'rgba16float',
      'r32uint',
      'r32sint',
      'r32float',
      'rg32uint',
      'rg32sint',
      'rg32float',
      'rgba32uint',
      'rgba32sint',
      'rgba32float',
    ])
  );

  const TIER1_STORAGE_TEXTURE_FORMATS = Object.freeze(
    new Set([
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
      'rg16unorm',
      'rg16snorm',
      'rg16uint',
      'rg16sint',
      'rg16float',
      'rgb10a2uint',
      'rgb10a2unorm',
      'rg11b10ufloat',
      'rgba16unorm',
      'rgba16snorm',
    ])
  );

  const NON_RENDERABLE_CORE_FORMATS = Object.freeze(
    new Set(['rgb9e5ufloat', 'r8snorm', 'rg8snorm', 'rgba8snorm'])
  );

  const TIER1_SNORM8_FORMATS = Object.freeze(new Set(['r8snorm', 'rg8snorm', 'rgba8snorm']));

  const TIER1_RENDERABLE_FORMATS = Object.freeze(
    new Set(['r16unorm', 'r16snorm', 'rg16unorm', 'rg16snorm', 'rgba16unorm', 'rgba16snorm'])
  );

  // Core WebGPU blendable color target formats ("Texture Format Capabilities").
  const BLENDABLE_CORE_FORMATS = Object.freeze(
    new Set([
      'r8unorm',
      'r16float',
      'rg8unorm',
      'rg16float',
      'rgba8unorm',
      'rgba8unorm-srgb',
      'bgra8unorm',
      'bgra8unorm-srgb',
      'rgb10a2unorm',
      'rgba16float',
    ])
  );

  const NON_MULTISAMPLEABLE_CORE_FORMATS = Object.freeze(
    new Set([
      'r32uint',
      'r32sint',
      'r32float',
      'rg32uint',
      'rg32sint',
      'rg32float',
      'rgba32uint',
      'rgba32sint',
      'rgba32float',
    ])
  );

  const VERTEX_FORMAT_BYTE_SIZES = Object.freeze({
    uint8: 1,
    uint8x2: 2,
    uint8x4: 4,
    sint8: 1,
    sint8x2: 2,
    sint8x4: 4,
    unorm8: 1,
    unorm8x2: 2,
    unorm8x4: 4,
    snorm8: 1,
    snorm8x2: 2,
    snorm8x4: 4,
    uint16: 2,
    uint16x2: 4,
    uint16x4: 8,
    sint16: 2,
    sint16x2: 4,
    sint16x4: 8,
    unorm16: 2,
    unorm16x2: 4,
    unorm16x4: 8,
    snorm16: 2,
    snorm16x2: 4,
    snorm16x4: 8,
    float16: 2,
    float16x2: 4,
    float16x4: 8,
    float32: 4,
    float32x2: 8,
    float32x3: 12,
    float32x4: 16,
    uint32: 4,
    uint32x2: 8,
    uint32x3: 12,
    uint32x4: 16,
    sint32: 4,
    sint32x2: 8,
    sint32x3: 12,
    sint32x4: 16,
    'unorm10-10-10-2': 4,
    'unorm8x4-bgra': 4,
  });

  // ---- Pre-built constant fast-path lookup tables (built once at load time) ----

  const CANONICAL_TEXTURE_FORMATS = new Set();
  const INTEGER_TEXTURE_FORMATS = new Set();
  const BC_COMPRESSED_FORMATS = new Set();
  const SRGB_TEXTURE_FORMATS = new Set();
  const DEPTH_OR_STENCIL_FORMATS = new Set(DEPTH_TEXTURE_FORMATS);
  DEPTH_OR_STENCIL_FORMATS.add('stencil8');
  const STATIC_TEXTURE_SAMPLE_TYPES = new Map();
  const ALWAYS_RENDERABLE_CORE_FORMATS = new Set();
  const ALWAYS_MULTISAMPLEABLE_CORE_FORMATS = new Set();

  for (let i = 1; i < TEXTURE_FORMAT_NAMES.length; i += 1) {
    const fmt = TEXTURE_FORMAT_NAMES[i];
    CANONICAL_TEXTURE_FORMATS.add(fmt);
    const isInt = fmt.endsWith('uint') || fmt.endsWith('sint');
    const isBc = fmt.startsWith('bc');
    const isSrgb = fmt.endsWith('-srgb');
    if (isInt) INTEGER_TEXTURE_FORMATS.add(fmt);
    if (isBc) BC_COMPRESSED_FORMATS.add(fmt);
    if (isSrgb) SRGB_TEXTURE_FORMATS.add(fmt);

    if (DEPTH_TEXTURE_FORMATS.has(fmt)) {
      STATIC_TEXTURE_SAMPLE_TYPES.set(fmt, 'depth');
    } else if (fmt === 'stencil8' || fmt.endsWith('uint')) {
      STATIC_TEXTURE_SAMPLE_TYPES.set(fmt, 'uint');
    } else if (fmt.endsWith('sint')) {
      STATIC_TEXTURE_SAMPLE_TYPES.set(fmt, 'sint');
    } else if (NORM16_TEXTURE_FORMATS.has(fmt)) {
      STATIC_TEXTURE_SAMPLE_TYPES.set(fmt, 'unfilterable-float');
    } else if (!FLOAT32_TEXTURE_FORMATS.has(fmt)) {
      STATIC_TEXTURE_SAMPLE_TYPES.set(fmt, 'float');
    }

    if (
      !isBc &&
      !NON_RENDERABLE_CORE_FORMATS.has(fmt) &&
      fmt !== 'rg11b10ufloat' &&
      fmt !== 'depth32float-stencil8' &&
      !TIER1_RENDERABLE_FORMATS.has(fmt)
    ) {
      ALWAYS_RENDERABLE_CORE_FORMATS.add(fmt);
      if (!NON_MULTISAMPLEABLE_CORE_FORMATS.has(fmt)) {
        ALWAYS_MULTISAMPLEABLE_CORE_FORMATS.add(fmt);
      }
    }
  }

  const SRGB_SIBLING_MAP = new Map(Object.entries(SRGB_SIBLING_FORMATS));
  const NORM16_TO_FLOAT16_MAP = new Map(Object.entries(NORM16_TO_FLOAT16_FALLBACK));

  const EMPTY_VIEW_FORMATS = Object.freeze([]);
  const EMPTY_VIEW_FORMATS_RESULT = Object.freeze({
    viewFormats: EMPTY_VIEW_FORMATS,
    dropped: EMPTY_VIEW_FORMATS,
  });
  const SIBLING_ONLY_VIEW_FORMATS_RESULTS = new Map();
  for (const sibling of SRGB_SIBLING_MAP.values()) {
    if (!SIBLING_ONLY_VIEW_FORMATS_RESULTS.has(sibling)) {
      SIBLING_ONLY_VIEW_FORMATS_RESULTS.set(
        sibling,
        Object.freeze({
          viewFormats: Object.freeze([sibling]),
          dropped: EMPTY_VIEW_FORMATS,
        })
      );
    }
  }

  const STORAGE_RESULT_INVALID = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'invalid-format',
  });
  const STORAGE_RESULT_DEPTH_STENCIL = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'depth-stencil-not-storage-compatible',
  });
  const STORAGE_RESULT_COMPRESSED = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'compressed-not-storage-compatible',
  });
  const STORAGE_RESULT_MISSING_BGRA = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'missing-bgra8unorm-storage',
  });
  const STORAGE_RESULT_MISSING_TIER1 = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'missing-texture-formats-tier1',
  });
  const STORAGE_RESULT_RGBA8_SRGB = Object.freeze({
    storageFormat: 'rgba8unorm',
    supportsStorageBinding: true,
    needsLinearSiblingView: true,
    reason: 'srgb-requires-linear-view',
  });
  const STORAGE_RESULT_BGRA8_SRGB = Object.freeze({
    storageFormat: 'bgra8unorm',
    supportsStorageBinding: true,
    needsLinearSiblingView: true,
    reason: 'srgb-requires-linear-view',
  });
  const STORAGE_RESULT_UNSUPPORTED = Object.freeze({
    storageFormat: null,
    supportsStorageBinding: false,
    needsLinearSiblingView: false,
    reason: 'unsupported-storage-format',
  });
  const STORAGE_OK_RESULTS = new Map();
  for (const fmt of CORE_STORAGE_TEXTURE_FORMATS) {
    STORAGE_OK_RESULTS.set(
      fmt,
      Object.freeze({
        storageFormat: fmt,
        supportsStorageBinding: true,
        needsLinearSiblingView: false,
        reason: null,
      })
    );
  }
  for (const fmt of TIER1_STORAGE_TEXTURE_FORMATS) {
    STORAGE_OK_RESULTS.set(
      fmt,
      Object.freeze({
        storageFormat: fmt,
        supportsStorageBinding: true,
        needsLinearSiblingView: false,
        reason: null,
      })
    );
  }
  STORAGE_OK_RESULTS.set(
    'bgra8unorm',
    Object.freeze({
      storageFormat: 'bgra8unorm',
      supportsStorageBinding: true,
      needsLinearSiblingView: false,
      reason: null,
    })
  );

  const _storageHelperOptsScratch = { deviceFeatures: null };

  function normalizeFormatFast(format) {
    if (CANONICAL_TEXTURE_FORMATS.has(format)) {
      return format;
    }
    return format.trim().toLowerCase();
  }

  // ---- Pure enum-decoding validators ----

  function nameOf(table, code) {
    return Array.isArray(table) &&
      typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < table.length
      ? table[code]
      : undefined;
  }

  function decodeEnumName(table, code, options = null) {
    const val = nameOf(table, code);
    if (val === undefined) return undefined;
    if (val === 'undefined' && !(options && options.allowUndefinedZero)) {
      return undefined;
    }
    return val;
  }

  const TEXTURE_FORMAT_COUNT = TEXTURE_FORMAT_NAMES.length;
  const VERTEX_FORMAT_COUNT = VERTEX_FORMAT_NAMES.length;
  const BLEND_FACTOR_COUNT = BLEND_FACTOR_NAMES.length;
  const BLEND_OPERATION_COUNT = BLEND_OPERATION_NAMES.length;
  const COMPARE_FUNCTION_COUNT = COMPARE_FUNCTION_NAMES.length;
  const STENCIL_OPERATION_COUNT = STENCIL_OPERATION_NAMES.length;
  const CULL_MODE_COUNT = CULL_MODE_NAMES.length;
  const FRONT_FACE_COUNT = FRONT_FACE_NAMES.length;
  const PRIMITIVE_TOPOLOGY_COUNT = PRIMITIVE_TOPOLOGY_NAMES.length;
  const INDEX_FORMAT_COUNT = INDEX_FORMAT_NAMES.length;
  const VERTEX_STEP_MODE_COUNT = VERTEX_STEP_MODE_NAMES.length;
  const LOAD_OP_COUNT = LOAD_OP_NAMES.length;
  const STORE_OP_COUNT = STORE_OP_NAMES.length;
  const TEXTURE_ASPECT_COUNT = TEXTURE_ASPECT_NAMES.length;
  const VIEW_DIMENSION_COUNT = VIEW_DIMENSION_NAMES.length;
  const TEXTURE_DIMENSION_COUNT = TEXTURE_DIMENSION_NAMES.length;
  const ADDRESS_MODE_COUNT = ADDRESS_MODE_NAMES.length;
  const FILTER_MODE_COUNT = FILTER_MODE_NAMES.length;
  const BUFFER_BINDING_TYPE_COUNT = BUFFER_BINDING_TYPE_NAMES.length;
  const SAMPLER_BINDING_TYPE_COUNT = SAMPLER_BINDING_TYPE_NAMES.length;
  const TEXTURE_SAMPLE_TYPE_COUNT = TEXTURE_SAMPLE_TYPE_NAMES.length;
  const STORAGE_TEXTURE_ACCESS_COUNT = STORAGE_TEXTURE_ACCESS_NAMES.length;

  function decodeTextureFormat(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < TEXTURE_FORMAT_COUNT
      ? TEXTURE_FORMAT_NAMES[code]
      : undefined;
  }

  function decodeVertexFormat(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < VERTEX_FORMAT_COUNT
      ? VERTEX_FORMAT_NAMES[code]
      : undefined;
  }

  function decodeBlendFactor(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < BLEND_FACTOR_COUNT
      ? BLEND_FACTOR_NAMES[code]
      : undefined;
  }

  function decodeBlendOperation(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < BLEND_OPERATION_COUNT
      ? BLEND_OPERATION_NAMES[code]
      : undefined;
  }

  function decodeCompareFunction(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < COMPARE_FUNCTION_COUNT
      ? COMPARE_FUNCTION_NAMES[code]
      : undefined;
  }

  function decodeStencilOperation(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < STENCIL_OPERATION_COUNT
      ? STENCIL_OPERATION_NAMES[code]
      : undefined;
  }

  function decodeCullMode(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < CULL_MODE_COUNT
      ? CULL_MODE_NAMES[code]
      : undefined;
  }

  function decodeFrontFace(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < FRONT_FACE_COUNT
      ? FRONT_FACE_NAMES[code]
      : undefined;
  }

  function decodePrimitiveTopology(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < PRIMITIVE_TOPOLOGY_COUNT
      ? PRIMITIVE_TOPOLOGY_NAMES[code]
      : undefined;
  }

  function decodeIndexFormat(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < INDEX_FORMAT_COUNT
      ? INDEX_FORMAT_NAMES[code]
      : undefined;
  }

  function decodeVertexStepMode(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < VERTEX_STEP_MODE_COUNT
      ? VERTEX_STEP_MODE_NAMES[code]
      : undefined;
  }

  function decodeLoadOp(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < LOAD_OP_COUNT
      ? LOAD_OP_NAMES[code]
      : undefined;
  }

  function decodeStoreOp(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < STORE_OP_COUNT
      ? STORE_OP_NAMES[code]
      : undefined;
  }

  function decodeTextureAspect(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < TEXTURE_ASPECT_COUNT
      ? TEXTURE_ASPECT_NAMES[code]
      : undefined;
  }

  function decodeViewDimension(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 1 && code < VIEW_DIMENSION_COUNT
      ? VIEW_DIMENSION_NAMES[code]
      : undefined;
  }

  function decodeTextureDimension(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < TEXTURE_DIMENSION_COUNT
      ? TEXTURE_DIMENSION_NAMES[code]
      : undefined;
  }

  function decodeAddressMode(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < ADDRESS_MODE_COUNT
      ? ADDRESS_MODE_NAMES[code]
      : undefined;
  }

  function decodeFilterMode(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < FILTER_MODE_COUNT
      ? FILTER_MODE_NAMES[code]
      : undefined;
  }

  function decodeBufferBindingType(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < BUFFER_BINDING_TYPE_COUNT
      ? BUFFER_BINDING_TYPE_NAMES[code]
      : undefined;
  }

  function decodeSamplerBindingType(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < SAMPLER_BINDING_TYPE_COUNT
      ? SAMPLER_BINDING_TYPE_NAMES[code]
      : undefined;
  }

  function decodeTextureSampleType(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < TEXTURE_SAMPLE_TYPE_COUNT
      ? TEXTURE_SAMPLE_TYPE_NAMES[code]
      : undefined;
  }

  function decodeStorageTextureAccess(code) {
    return typeof code === 'number' && (code | 0) === code && code >= 0 && code < STORAGE_TEXTURE_ACCESS_COUNT
      ? STORAGE_TEXTURE_ACCESS_NAMES[code]
      : undefined;
  }

  // ---- D3D12 / DXGI -> WebGPU enum lookup tables (parity with runtime/gpu/pso_cache.{h,cpp}) ----

  // Indexed by D3D12_BLEND (1..11, 14..21).
  const D3D12_BLEND_TO_WGPU = Object.freeze([
    undefined,
    'zero',                  // 1: D3D12_BLEND_ZERO
    'one',                   // 2: D3D12_BLEND_ONE
    'src',                   // 3: D3D12_BLEND_SRC_COLOR
    'one-minus-src',         // 4: D3D12_BLEND_INV_SRC_COLOR
    'src-alpha',             // 5: D3D12_BLEND_SRC_ALPHA
    'one-minus-src-alpha',   // 6: D3D12_BLEND_INV_SRC_ALPHA
    'dst-alpha',             // 7: D3D12_BLEND_DEST_ALPHA
    'one-minus-dst-alpha',   // 8: D3D12_BLEND_INV_DEST_ALPHA
    'dst',                   // 9: D3D12_BLEND_DEST_COLOR
    'one-minus-dst',         // 10: D3D12_BLEND_INV_DEST_COLOR
    'src-alpha-saturated',   // 11: D3D12_BLEND_SRC_ALPHA_SAT
    undefined,               // 12 (unused)
    undefined,               // 13 (unused)
    'constant',              // 14: D3D12_BLEND_BLEND_FACTOR
    'one-minus-constant',    // 15: D3D12_BLEND_INV_BLEND_FACTOR
    'src1',                  // 16: D3D12_BLEND_SRC1_COLOR
    'one-minus-src1',        // 17: D3D12_BLEND_INV_SRC1_COLOR
    'src1-alpha',            // 18: D3D12_BLEND_SRC1_ALPHA
    'one-minus-src1-alpha',  // 19: D3D12_BLEND_INV_SRC1_ALPHA
    'constant',              // 20: D3D12_BLEND_ALPHA_FACTOR
    'one-minus-constant',    // 21: D3D12_BLEND_INV_ALPHA_FACTOR
  ]);

  // Indexed by D3D12_BLEND_OP (1..5).
  const D3D12_BLEND_OP_TO_WGPU = Object.freeze([
    undefined,
    'add',              // 1: D3D12_BLEND_OP_ADD
    'subtract',         // 2: D3D12_BLEND_OP_SUBTRACT
    'reverse-subtract', // 3: D3D12_BLEND_OP_REV_SUBTRACT
    'min',              // 4: D3D12_BLEND_OP_MIN
    'max',              // 5: D3D12_BLEND_OP_MAX
  ]);

  // Indexed by D3D12_COMPARISON_FUNC (1..8).
  const D3D12_COMPARISON_FUNC_TO_WGPU = Object.freeze([
    undefined,
    'never',          // 1: D3D12_COMPARISON_FUNC_NEVER
    'less',           // 2: D3D12_COMPARISON_FUNC_LESS
    'equal',          // 3: D3D12_COMPARISON_FUNC_EQUAL
    'less-equal',     // 4: D3D12_COMPARISON_FUNC_LESS_EQUAL
    'greater',        // 5: D3D12_COMPARISON_FUNC_GREATER
    'not-equal',      // 6: D3D12_COMPARISON_FUNC_NOT_EQUAL
    'greater-equal',  // 7: D3D12_COMPARISON_FUNC_GREATER_EQUAL
    'always',         // 8: D3D12_COMPARISON_FUNC_ALWAYS
  ]);

  // Indexed by D3D12_CULL_MODE (1..3).
  const D3D12_CULL_MODE_TO_WGPU = Object.freeze([
    undefined,
    'none',   // 1: D3D12_CULL_MODE_NONE
    'front',  // 2: D3D12_CULL_MODE_FRONT
    'back',   // 3: D3D12_CULL_MODE_BACK
  ]);

  // Indexed by D3D12_STENCIL_OP (1..8).
  const D3D12_STENCIL_OP_TO_WGPU = Object.freeze([
    undefined,
    'keep',             // 1: D3D12_STENCIL_OP_KEEP
    'zero',             // 2: D3D12_STENCIL_OP_ZERO
    'replace',          // 3: D3D12_STENCIL_OP_REPLACE
    'increment-clamp',  // 4: D3D12_STENCIL_OP_INCR_SAT
    'decrement-clamp',  // 5: D3D12_STENCIL_OP_DECR_SAT
    'invert',           // 6: D3D12_STENCIL_OP_INVERT
    'increment-wrap',   // 7: D3D12_STENCIL_OP_INCR
    'decrement-wrap',   // 8: D3D12_STENCIL_OP_DECR
  ]);

  // Indexed by D3D12_TEXTURE_ADDRESS_MODE (1..5).
  const D3D12_ADDRESS_MODE_TO_WGPU = Object.freeze([
    undefined,
    'repeat',         // 1: D3D12_TEXTURE_ADDRESS_MODE_WRAP
    'mirror-repeat',  // 2: D3D12_TEXTURE_ADDRESS_MODE_MIRROR
    'clamp-to-edge',  // 3: D3D12_TEXTURE_ADDRESS_MODE_CLAMP
    'clamp-to-edge',  // 4: D3D12_TEXTURE_ADDRESS_MODE_BORDER (WebGPU fallback)
    'mirror-repeat',  // 5: D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE (WebGPU fallback)
  ]);

  // Pre-frozen filter decode descriptors indexed by (comparison << 4) | (anisotropic << 3) | (min << 2) | (mag << 1) | mip.
  const D3D12_FILTER_RESULT_CACHE = (() => {
    const arr = new Array(32);
    for (let idx = 0; idx < 32; idx += 1) {
      const comparison = (idx & 16) !== 0;
      const anisotropic = (idx & 8) !== 0;
      const minFilter = anisotropic || (idx & 4) !== 0 ? 'linear' : 'nearest';
      const magFilter = anisotropic || (idx & 2) !== 0 ? 'linear' : 'nearest';
      const mipmapFilter = anisotropic || (idx & 1) !== 0 ? 'linear' : 'nearest';
      arr[idx] = Object.freeze({
        minFilter,
        magFilter,
        mipmapFilter,
        comparison,
        anisotropic,
      });
    }
    return Object.freeze(arr);
  })();

  // Valid D3D12_FILTER base patterns (low 7 bits: mip bit 0, mag bit 2, min bit 4, aniso bit 6;
  // reduction bits 7..8: 0=standard, 1=comparison, 2=minimum, 3=maximum).
  const VALID_D3D12_FILTER_BASE_BITS = new Set([0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x55]);

  // Dense DXGI_FORMAT (0..120) -> canonical WebGPU GPUTextureFormat table matching pso_cache.cpp::describe_dxgi.
  const DXGI_FORMAT_TO_WGPU = Object.freeze([
    undefined,               // 0: UNKNOWN
    'rgba32float',           // 1: R32G32B32A32_TYPELESS
    'rgba32float',           // 2: R32G32B32A32_FLOAT
    'rgba32uint',            // 3: R32G32B32A32_UINT
    'rgba32sint',            // 4: R32G32B32A32_SINT
    undefined,               // 5: R32G32B32_TYPELESS (no 3-ch 32-bit texture format)
    undefined,               // 6: R32G32B32_FLOAT
    undefined,               // 7: R32G32B32_UINT
    undefined,               // 8: R32G32B32_SINT
    'rgba16float',           // 9: R16G16B16A16_TYPELESS
    'rgba16float',           // 10: R16G16B16A16_FLOAT
    'rgba16unorm',           // 11: R16G16B16A16_UNORM
    'rgba16uint',            // 12: R16G16B16A16_UINT
    'rgba16snorm',           // 13: R16G16B16A16_SNORM
    'rgba16sint',            // 14: R16G16B16A16_SINT
    'rg32float',             // 15: R32G32_TYPELESS
    'rg32float',             // 16: R32G32_FLOAT
    'rg32uint',              // 17: R32G32_UINT
    'rg32sint',              // 18: R32G32_SINT
    'depth32float-stencil8', // 19: R32G8X24_TYPELESS
    'depth32float-stencil8', // 20: D32_FLOAT_S8X24_UINT
    'depth32float-stencil8', // 21: R32_FLOAT_X8X24_TYPELESS
    'depth32float-stencil8', // 22: X32_TYPELESS_G8X24_UINT
    'rgb10a2unorm',          // 23: R10G10B10A2_TYPELESS
    'rgb10a2unorm',          // 24: R10G10B10A2_UNORM
    'rgb10a2uint',           // 25: R10G10B10A2_UINT
    'rg11b10ufloat',         // 26: R11G11B10_FLOAT
    'rgba8unorm',            // 27: R8G8B8A8_TYPELESS
    'rgba8unorm',            // 28: R8G8B8A8_UNORM
    'rgba8unorm-srgb',       // 29: R8G8B8A8_UNORM_SRGB
    'rgba8uint',             // 30: R8G8B8A8_UINT
    'rgba8snorm',            // 31: R8G8B8A8_SNORM
    'rgba8sint',             // 32: R8G8B8A8_SINT
    'rg16float',             // 33: R16G16_TYPELESS
    'rg16float',             // 34: R16G16_FLOAT
    'rg16unorm',             // 35: R16G16_UNORM
    'rg16uint',              // 36: R16G16_UINT
    'rg16snorm',             // 37: R16G16_SNORM
    'rg16sint',              // 38: R16G16_SINT
    'r32float',              // 39: R32_TYPELESS (depth usage -> depth32float)
    'depth32float',          // 40: D32_FLOAT
    'r32float',              // 41: R32_FLOAT
    'r32uint',               // 42: R32_UINT
    'r32sint',               // 43: R32_SINT
    'depth24plus-stencil8',  // 44: R24G8_TYPELESS
    'depth24plus-stencil8',  // 45: D24_UNORM_S8_UINT
    'depth24plus-stencil8',  // 46: R24_UNORM_X8_TYPELESS
    'depth24plus-stencil8',  // 47: X24_TYPELESS_G8_UINT
    'rg8unorm',              // 48: R8G8_TYPELESS
    'rg8unorm',              // 49: R8G8_UNORM
    'rg8uint',               // 50: R8G8_UINT
    'rg8snorm',              // 51: R8G8_SNORM
    'rg8sint',               // 52: R8G8_SINT
    'r16float',              // 53: R16_TYPELESS (depth usage -> depth16unorm)
    'r16float',              // 54: R16_FLOAT
    'depth16unorm',          // 55: D16_UNORM
    'r16unorm',              // 56: R16_UNORM
    'r16uint',               // 57: R16_UINT
    'r16snorm',              // 58: R16_SNORM
    'r16sint',               // 59: R16_SINT
    'r8unorm',               // 60: R8_TYPELESS
    'r8unorm',               // 61: R8_UNORM
    'r8uint',                // 62: R8_UINT
    'r8snorm',               // 63: R8_SNORM
    'r8sint',                // 64: R8_SINT
    'rgba8unorm',            // 65: A8_UNORM (widened to rgba8unorm alpha channel)
    undefined,               // 66: R1_UNORM
    'rgb9e5ufloat',          // 67: R9G9B9E5_SHAREDEXP
    undefined,               // 68: R8G8_B8G8_UNORM
    undefined,               // 69: G8R8_G8B8_UNORM
    'bc1-rgba-unorm',        // 70: BC1_TYPELESS
    'bc1-rgba-unorm',        // 71: BC1_UNORM
    'bc1-rgba-unorm-srgb',   // 72: BC1_UNORM_SRGB
    'bc2-rgba-unorm',        // 73: BC2_TYPELESS
    'bc2-rgba-unorm',        // 74: BC2_UNORM
    'bc2-rgba-unorm-srgb',   // 75: BC2_UNORM_SRGB
    'bc3-rgba-unorm',        // 76: BC3_TYPELESS
    'bc3-rgba-unorm',        // 77: BC3_UNORM
    'bc3-rgba-unorm-srgb',   // 78: BC3_UNORM_SRGB
    'bc4-r-unorm',           // 79: BC4_TYPELESS
    'bc4-r-unorm',           // 80: BC4_UNORM
    'bc4-r-snorm',           // 81: BC4_SNORM
    'bc5-rg-unorm',          // 82: BC5_TYPELESS
    'bc5-rg-unorm',          // 83: BC5_UNORM
    'bc5-rg-snorm',          // 84: BC5_SNORM
    undefined,               // 85: B5G6R5_UNORM
    'rgba8unorm',            // 86: B5G5R5A1_UNORM (promoted to rgba8unorm)
    'bgra8unorm',            // 87: B8G8R8A8_UNORM
    'bgra8unorm',            // 88: B8G8R8X8_UNORM
    undefined,               // 89: R10G10B10_XR_BIAS_A2_UNORM
    'bgra8unorm',            // 90: B8G8R8A8_TYPELESS
    'bgra8unorm-srgb',       // 91: B8G8R8A8_UNORM_SRGB
    'bgra8unorm',            // 92: B8G8R8X8_TYPELESS
    'bgra8unorm-srgb',       // 93: B8G8R8X8_UNORM_SRGB
    'bc6h-rgb-ufloat',       // 94: BC6H_TYPELESS
    'bc6h-rgb-ufloat',       // 95: BC6H_UF16
    'bc6h-rgb-float',        // 96: BC6H_SF16
    'bc7-rgba-unorm',        // 97: BC7_TYPELESS
    'bc7-rgba-unorm',        // 98: BC7_UNORM
    'bc7-rgba-unorm-srgb',   // 99: BC7_UNORM_SRGB
    undefined, undefined, undefined, undefined, undefined, // 100..104
    undefined, undefined, undefined, undefined, undefined, // 105..109
    undefined, undefined, undefined, undefined, undefined, // 110..114
    'rgba8unorm',            // 115: B4G4R4A4_UNORM (promoted to rgba8unorm)
    'rgba16float',           // 116: R10G10B10_7E3_A2_FLOAT (Xbox HDR promoted to rgba16float)
    'rgba16float',           // 117: R10G10B10_6E4_A2_FLOAT (Xbox HDR promoted to rgba16float)
    'depth24plus-stencil8',  // 118: D16_UNORM_S8_UINT (Xbox promoted to depth24plus-stencil8)
    'depth24plus-stencil8',  // 119: R16_UNORM_X8_TYPELESS
    'depth24plus-stencil8',  // 120: X16_TYPELESS_G8_UINT
  ]);

  function decodeD3D12BlendFactor(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_BLEND_TO_WGPU.length
      ? D3D12_BLEND_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12BlendOp(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_BLEND_OP_TO_WGPU.length
      ? D3D12_BLEND_OP_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12CompareFunction(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_COMPARISON_FUNC_TO_WGPU.length
      ? D3D12_COMPARISON_FUNC_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12CullMode(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_CULL_MODE_TO_WGPU.length
      ? D3D12_CULL_MODE_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12StencilOp(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_STENCIL_OP_TO_WGPU.length
      ? D3D12_STENCIL_OP_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12AddressMode(code) {
    return typeof code === 'number' &&
      (code | 0) === code &&
      code >= 0 &&
      code < D3D12_ADDRESS_MODE_TO_WGPU.length
      ? D3D12_ADDRESS_MODE_TO_WGPU[code]
      : undefined;
  }

  function decodeD3D12Filter(code) {
    if (typeof code !== 'number' || (code | 0) !== code || code < 0 || code > 0x1ff) {
      return undefined;
    }
    const baseBits = code & 0x7f;
    if (!VALID_D3D12_FILTER_BASE_BITS.has(baseBits)) {
      return undefined;
    }
    const reduction = (code >> 7) & 0x3;
    const comparison = reduction === 1 ? 1 : 0;
    const anisotropic = (baseBits & 0x40) !== 0 ? 1 : 0;
    const minLinear = (baseBits & 0x10) !== 0 ? 1 : 0;
    const magLinear = (baseBits & 0x04) !== 0 ? 1 : 0;
    const mipLinear = (baseBits & 0x01) !== 0 ? 1 : 0;
    const idx = (comparison << 4) | (anisotropic << 3) | (minLinear << 2) | (magLinear << 1) | mipLinear;
    return D3D12_FILTER_RESULT_CACHE[idx];
  }

  function decodeDxgiFormat(code, options = null) {
    if (
      typeof code !== 'number' ||
      (code | 0) !== code ||
      code < 0 ||
      code >= DXGI_FORMAT_TO_WGPU.length
    ) {
      return undefined;
    }
    if (options && (options.depth === true || options.usage === 'depth')) {
      if (code === 39) return 'depth32float'; // R32_TYPELESS as depth
      if (code === 53) return 'depth16unorm'; // R16_TYPELESS as depth
    }
    return DXGI_FORMAT_TO_WGPU[code];
  }

  // ---- Pure scalar / target dimension helpers ----

  function finiteOr(value, fallback) {
    return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  }

  function isValidTargetDims(width, height) {
    return (
      typeof width === 'number' &&
      typeof height === 'number' &&
      Number.isFinite(width) &&
      Number.isFinite(height) &&
      width > 0 &&
      height > 0
    );
  }

  function validTargetSize(width, height, out = null) {
    if (isValidTargetDims(width, height)) {
      if (out) {
        out.width = width;
        out.height = height;
        return out;
      }
      return { width, height };
    }
    return null;
  }

  // ---- Pure format & device capability queries ----

  let _cachedTextureFormatsModule = null;

  function getResolveStorageCompatibleFormatFn(options) {
    if (options && typeof options.resolveStorageCompatibleFormat === 'function') {
      return options.resolveStorageCompatibleFormat;
    }
    if (
      options &&
      options.textureFormats &&
      typeof options.textureFormats.resolveStorageCompatibleFormat === 'function'
    ) {
      return options.textureFormats.resolveStorageCompatibleFormat;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6TextureFormats &&
      typeof globalThis.PlayGta6TextureFormats.resolveStorageCompatibleFormat === 'function'
    ) {
      return globalThis.PlayGta6TextureFormats.resolveStorageCompatibleFormat;
    }
    if (
      globalScope &&
      globalScope.PlayGta6TextureFormats &&
      typeof globalScope.PlayGta6TextureFormats.resolveStorageCompatibleFormat === 'function'
    ) {
      return globalScope.PlayGta6TextureFormats.resolveStorageCompatibleFormat;
    }
    if (_cachedTextureFormatsModule === null && typeof require === 'function') {
      try {
        _cachedTextureFormatsModule = require('./texture_formats.js') || false;
      } catch (_) {
        _cachedTextureFormatsModule = false;
      }
    }
    if (
      _cachedTextureFormatsModule &&
      typeof _cachedTextureFormatsModule.resolveStorageCompatibleFormat === 'function'
    ) {
      return _cachedTextureFormatsModule.resolveStorageCompatibleFormat;
    }
    return null;
  }

  function deviceHasFeature(device, featureName) {
    const features = device && device.features;
    if (!features || !featureName) return false;
    if (typeof features.has === 'function') return Boolean(features.has(featureName));
    if (Array.isArray(features)) return features.includes(featureName);
    if (typeof features[Symbol.iterator] === 'function') {
      for (const item of features) {
        if (item === featureName) return true;
      }
      return false;
    }
    if (typeof features === 'object') return Boolean(features[featureName]);
    return false;
  }

  function getDeviceLimit(device, limitName, fallback) {
    const limits = device && typeof device === 'object' ? device.limits : null;
    const raw = limits && typeof limits === 'object' ? limits[limitName] : undefined;
    if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
      return Math.floor(raw);
    }
    return fallback;
  }

  function getMaxComputeWorkgroupsPerDimension(deviceOrLimits) {
    const limits =
      deviceOrLimits && typeof deviceOrLimits === 'object'
        ? deviceOrLimits.limits && typeof deviceOrLimits.limits === 'object'
          ? deviceOrLimits.limits
          : deviceOrLimits
        : null;
    const raw = limits ? limits.maxComputeWorkgroupsPerDimension : undefined;
    if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 1) {
      return Math.floor(raw);
    }
    return DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
  }

  function isDepthTextureFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (DEPTH_TEXTURE_FORMATS.has(format)) return true;
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return false;
    return DEPTH_TEXTURE_FORMATS.has(normalizeFormatFast(format));
  }

  function isCombinedDepthStencilFormat(format) {
    if (format === 'depth24plus-stencil8' || format === 'depth32float-stencil8') return true;
    if (typeof format !== 'string' || format.length === 0 || CANONICAL_TEXTURE_FORMATS.has(format)) {
      return false;
    }
    const normalized = normalizeFormatFast(format);
    return normalized === 'depth24plus-stencil8' || normalized === 'depth32float-stencil8';
  }

  function isDepthOrStencilTextureFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (DEPTH_OR_STENCIL_FORMATS.has(format)) return true;
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return false;
    return DEPTH_OR_STENCIL_FORMATS.has(normalizeFormatFast(format));
  }

  function hasDepthAspect(format) {
    return isDepthTextureFormat(format);
  }

  function hasStencilAspect(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (format === 'stencil8' || format === 'depth24plus-stencil8' || format === 'depth32float-stencil8') {
      return true;
    }
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return false;
    const normalized = normalizeFormatFast(format);
    return (
      normalized === 'stencil8' ||
      normalized === 'depth24plus-stencil8' ||
      normalized === 'depth32float-stencil8'
    );
  }

  function isBcCompressedFormat(format) {
    return (
      typeof format === 'string' &&
      (BC_COMPRESSED_FORMATS.has(format) ||
        (format.length >= 2 && format.charCodeAt(0) === 98 && format.charCodeAt(1) === 99))
    );
  }

  function isSrgbTextureFormat(format) {
    if (typeof format !== 'string') return false;
    if (SRGB_TEXTURE_FORMATS.has(format)) return true;
    if (CANONICAL_TEXTURE_FORMATS.has(format)) return false;
    return format.endsWith('-srgb');
  }

  function getSrgbSiblingFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return null;
    const direct = SRGB_SIBLING_MAP.get(format);
    if (direct !== undefined) return direct;
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return null;
    const normalized = format.trim().toLowerCase();
    const mapped = SRGB_SIBLING_MAP.get(normalized);
    return mapped !== undefined ? mapped : null;
  }

  function isViewFormatCompatible(textureFormat, viewFormat) {
    if (typeof textureFormat !== 'string' || typeof viewFormat !== 'string') return true;
    if (textureFormat === viewFormat) return true;
    const base = normalizeFormatFast(textureFormat);
    const target = normalizeFormatFast(viewFormat);
    if (!base || !target || base === 'undefined' || target === 'undefined') return true;
    if (base === target) return true;
    const sibling = SRGB_SIBLING_MAP.get(base);
    return sibling !== undefined && target === sibling;
  }

  // Resolves Dawn-valid `viewFormats` for `effectiveFormat`, mapping any fallback formats, stripping
  // incompatible formats that Dawn would reject (including `-srgb` entries on STORAGE_BINDING
  // textures), and ensuring linear/sRGB siblings (#1896/#1904) are registered at texture creation time
  // when compatible with the texture's usage.
  function resolveCompatibleViewFormats(effectiveFormat, rawViewFormats, options = null) {
    const hasStorageBinding = Boolean(
      options &&
        (options.hasStorageBinding === true ||
          (typeof options.usage === 'number' &&
            (options.usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0))
    );
    const sibling = getSrgbSiblingFormat(effectiveFormat);
    const hasRaw = Array.isArray(rawViewFormats) && rawViewFormats.length > 0;
    if (!hasRaw) {
      if (sibling === null || (hasStorageBinding && isSrgbTextureFormat(sibling))) {
        return EMPTY_VIEW_FORMATS_RESULT;
      }
      const cachedSiblingResult = SIBLING_ONLY_VIEW_FORMATS_RESULTS.get(sibling);
      return cachedSiblingResult !== undefined
        ? cachedSiblingResult
        : { viewFormats: [sibling], dropped: EMPTY_VIEW_FORMATS };
    }

    const bcFallback = Boolean(options && options.bcFallback);
    const depthFallback = Boolean(options && options.depthFallback);
    const norm16Fallback = Boolean(options && options.norm16Fallback);
    const clean = [];
    let dropped = null;
    for (let i = 0; i < rawViewFormats.length; i += 1) {
      let vf = rawViewFormats[i];
      if (typeof vf !== 'string' || vf.length === 0 || vf === 'undefined') continue;
      if (bcFallback && isBcCompressedFormat(vf)) {
        vf = isSrgbTextureFormat(vf) ? 'rgba8unorm-srgb' : 'rgba8unorm';
      } else if (depthFallback && vf === 'depth32float-stencil8' && effectiveFormat === 'depth24plus-stencil8') {
        vf = 'depth24plus-stencil8';
      } else if (norm16Fallback) {
        const mapped = NORM16_TO_FLOAT16_MAP.get(vf);
        if (mapped !== undefined) {
          vf = mapped;
        }
      }
      if (
        !isViewFormatCompatible(effectiveFormat, vf) ||
        (hasStorageBinding && isSrgbTextureFormat(vf))
      ) {
        if (dropped === null) dropped = [];
        dropped.push(vf);
        continue;
      }
      if (!clean.includes(vf)) {
        clean.push(vf);
      }
    }
    if (
      sibling !== null &&
      !(hasStorageBinding && isSrgbTextureFormat(sibling)) &&
      !clean.includes(sibling)
    ) {
      clean.push(sibling);
    }
    return {
      viewFormats: clean.length > 0 ? clean : EMPTY_VIEW_FORMATS,
      dropped: dropped !== null ? dropped : EMPTY_VIEW_FORMATS,
    };
  }

  function isFloat32TextureFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (FLOAT32_TEXTURE_FORMATS.has(format)) return true;
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return false;
    return FLOAT32_TEXTURE_FORMATS.has(normalizeFormatFast(format));
  }

  function isIntegerTextureFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (INTEGER_TEXTURE_FORMATS.has(format)) return true;
    if (CANONICAL_TEXTURE_FORMATS.has(format) || format === 'undefined') return false;
    const normalized = format.trim().toLowerCase();
    return normalized.endsWith('uint') || normalized.endsWith('sint');
  }

  // W266: WebGPU forbids blending on integer (*uint/*sint), depth/stencil, compressed, and
  // non-blendable float32 formats (r32float/rg32float/rgba32float without 'float32-blendable').
  function isBlendableTextureFormat(format, device) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') return false;
    if (BLENDABLE_CORE_FORMATS.has(format)) return true;
    const normalized = normalizeFormatFast(format);
    if (BLENDABLE_CORE_FORMATS.has(normalized)) return true;
    if (FLOAT32_TEXTURE_FORMATS.has(normalized)) {
      return deviceHasFeature(device, 'float32-blendable');
    }
    if (normalized === 'rg11b10ufloat') {
      return deviceHasFeature(device, 'rg11b10ufloat-renderable');
    }
    if (TIER1_RENDERABLE_FORMATS.has(normalized) || TIER1_SNORM8_FORMATS.has(normalized)) {
      return deviceHasFeature(device, 'texture-formats-tier1');
    }
    return false;
  }

  function blendComponentUsesDualSource(comp) {
    return Boolean(
      comp &&
        (DUAL_SOURCE_BLEND_FACTORS.has(comp.srcFactor) || DUAL_SOURCE_BLEND_FACTORS.has(comp.dstFactor))
    );
  }

  // W163/W186: resolves storage-texture compatibility using texture_formats.js's
  // resolveStorageCompatibleFormat when loaded, falling back to built-in tables in isolated VMs.
  function resolveStorageTextureFormat(format, device, options) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') {
      return STORAGE_RESULT_INVALID;
    }
    const helper = getResolveStorageCompatibleFormatFn(options);
    if (helper) {
      try {
        _storageHelperOptsScratch.deviceFeatures = device && device.features;
        const resolved = helper(format, _storageHelperOptsScratch);
        _storageHelperOptsScratch.deviceFeatures = null;
        if (resolved && typeof resolved === 'object') {
          const storageFormat = typeof resolved.storageFormat === 'string' ? resolved.storageFormat : null;
          const supportsStorageBinding = Boolean(resolved.supportsStorageBinding);
          const needsLinearSiblingView = Boolean(resolved.needsLinearSiblingView);
          const reason = typeof resolved.reason === 'string' ? resolved.reason : null;
          if (supportsStorageBinding && !needsLinearSiblingView && reason === null && storageFormat !== null) {
            const cachedOk = STORAGE_OK_RESULTS.get(storageFormat);
            if (cachedOk !== undefined) return cachedOk;
          }
          if (!supportsStorageBinding && !needsLinearSiblingView && storageFormat === null) {
            if (reason === 'invalid-format') return STORAGE_RESULT_INVALID;
            if (reason === 'depth-stencil-not-storage-compatible') return STORAGE_RESULT_DEPTH_STENCIL;
            if (reason === 'compressed-not-storage-compatible') return STORAGE_RESULT_COMPRESSED;
            if (reason === 'missing-bgra8unorm-storage') return STORAGE_RESULT_MISSING_BGRA;
            if (reason === 'missing-texture-formats-tier1') return STORAGE_RESULT_MISSING_TIER1;
            if (reason === 'unsupported-storage-format') return STORAGE_RESULT_UNSUPPORTED;
          }
          if (supportsStorageBinding && needsLinearSiblingView && reason === 'srgb-requires-linear-view') {
            if (storageFormat === 'rgba8unorm') return STORAGE_RESULT_RGBA8_SRGB;
            if (storageFormat === 'bgra8unorm') return STORAGE_RESULT_BGRA8_SRGB;
          }
          return {
            storageFormat,
            supportsStorageBinding,
            needsLinearSiblingView,
            reason,
          };
        }
      } catch (_) {
        _storageHelperOptsScratch.deviceFeatures = null;
        // Fall through to built-in format tables if an injected helper throws.
      }
    }
    const normalized = normalizeFormatFast(format);
    if (CORE_STORAGE_TEXTURE_FORMATS.has(normalized)) {
      return STORAGE_OK_RESULTS.get(normalized);
    }
    if (DEPTH_OR_STENCIL_FORMATS.has(normalized)) {
      return STORAGE_RESULT_DEPTH_STENCIL;
    }
    if (isBcCompressedFormat(normalized)) {
      return STORAGE_RESULT_COMPRESSED;
    }
    if (normalized === 'bgra8unorm') {
      return deviceHasFeature(device, 'bgra8unorm-storage')
        ? STORAGE_OK_RESULTS.get('bgra8unorm')
        : STORAGE_RESULT_MISSING_BGRA;
    }
    if (TIER1_STORAGE_TEXTURE_FORMATS.has(normalized)) {
      return deviceHasFeature(device, 'texture-formats-tier1')
        ? STORAGE_OK_RESULTS.get(normalized)
        : STORAGE_RESULT_MISSING_TIER1;
    }
    if (normalized === 'rgba8unorm-srgb') {
      return STORAGE_RESULT_RGBA8_SRGB;
    }
    if (normalized === 'bgra8unorm-srgb') {
      return deviceHasFeature(device, 'bgra8unorm-storage')
        ? STORAGE_RESULT_BGRA8_SRGB
        : STORAGE_RESULT_MISSING_BGRA;
    }
    return STORAGE_RESULT_UNSUPPORTED;
  }

  function isStorageBindingSupported(format, device, options) {
    const resolved = resolveStorageTextureFormat(format, device, options);
    return Boolean(resolved.supportsStorageBinding && !resolved.needsLinearSiblingView);
  }

  function isRenderAttachmentSupported(format, device) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') return false;
    if (ALWAYS_RENDERABLE_CORE_FORMATS.has(format)) return true;
    const normalized = normalizeFormatFast(format);
    if (ALWAYS_RENDERABLE_CORE_FORMATS.has(normalized)) return true;
    if (normalized === 'rg11b10ufloat') {
      return deviceHasFeature(device, 'rg11b10ufloat-renderable');
    }
    if (normalized === 'depth32float-stencil8') {
      return deviceHasFeature(device, 'depth32float-stencil8');
    }
    if (TIER1_RENDERABLE_FORMATS.has(normalized) || TIER1_SNORM8_FORMATS.has(normalized)) {
      return deviceHasFeature(device, 'texture-formats-tier1');
    }
    if (isBcCompressedFormat(normalized) || NON_RENDERABLE_CORE_FORMATS.has(normalized)) {
      return false;
    }
    return CANONICAL_TEXTURE_FORMATS.has(normalized);
  }

  function isMultisampleSupported(format, device) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') return false;
    if (ALWAYS_MULTISAMPLEABLE_CORE_FORMATS.has(format)) return true;
    const normalized = normalizeFormatFast(format);
    if (ALWAYS_MULTISAMPLEABLE_CORE_FORMATS.has(normalized)) return true;
    if (!isRenderAttachmentSupported(normalized, device)) return false;
    if (NON_MULTISAMPLEABLE_CORE_FORMATS.has(normalized)) return false;
    return true;
  }

  // Resolves the WebGPU GPUTextureSampleType compatible with `format` on `device`.
  // Notably maps rgba32float / rg32float / r32float to 'unfilterable-float' when 'float32-filterable' is absent.
  function resolveTextureSampleType(format, device) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') return 'float';
    const staticType = STATIC_TEXTURE_SAMPLE_TYPES.get(format);
    if (staticType !== undefined) return staticType;
    const normalized = normalizeFormatFast(format);
    const normStatic = STATIC_TEXTURE_SAMPLE_TYPES.get(normalized);
    if (normStatic !== undefined) return normStatic;
    if (FLOAT32_TEXTURE_FORMATS.has(normalized)) {
      return deviceHasFeature(device, 'float32-filterable') ? 'float' : 'unfilterable-float';
    }
    if (normalized.endsWith('uint')) return 'uint';
    if (normalized.endsWith('sint')) return 'sint';
    return 'float';
  }

  function resolveEffectiveViewFormat(format, aspect) {
    if (typeof format !== 'string' || format.length === 0) return format;
    const normalized = CANONICAL_TEXTURE_FORMATS.has(format) ? format : normalizeFormatFast(format);
    if (aspect === 'depth-only') {
      if (normalized === 'depth32float-stencil8') return 'depth32float';
      if (normalized === 'depth24plus-stencil8') return 'depth24plus';
    } else if (aspect === 'stencil-only') {
      if (normalized === 'depth32float-stencil8' || normalized === 'depth24plus-stencil8') return 'stencil8';
    }
    return format;
  }

  function isTextureSampleTypeCompatible(format, expectedSampleType, device) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') return true;
    const expected = expectedSampleType || 'float';
    const actual = resolveTextureSampleType(format, device);
    if (expected === 'unfilterable-float') {
      return actual === 'float' || actual === 'unfilterable-float' || actual === 'depth';
    }
    return actual === expected;
  }

  function isStorageAccessCompatible(format, access, device) {
    if (access !== 'read-write') return true;
    if (typeof format !== 'string' || format.length === 0) return false;
    const normalized = normalizeFormatFast(format);
    if (CORE_READ_WRITE_STORAGE_FORMATS.has(normalized)) return true;
    if (
      deviceHasFeature(device, 'texture-formats-tier2') ||
      deviceHasFeature(device, 'chromium-experimental-read-write-storage-texture')
    ) {
      return TIER2_READ_WRITE_STORAGE_FORMATS.has(normalized);
    }
    return false;
  }

  function isSamplerFilteringDesc(desc) {
    if (!desc || typeof desc !== 'object') return false;
    return (
      desc.magFilter === 'linear' ||
      desc.minFilter === 'linear' ||
      desc.mipmapFilter === 'linear' ||
      (typeof desc.maxAnisotropy === 'number' && desc.maxAnisotropy > 1)
    );
  }

  function computeMaxMipLevels(width, height, depthOrArrayLayers = 1, dimension = '2d') {
    if (dimension === '1d') return 1;
    const w = Math.max(1, Math.floor(Number(width) || 1));
    const h = Math.max(1, Math.floor(Number(height) || 1));
    const d = Math.max(1, Math.floor(Number(depthOrArrayLayers) || 1));
    const maxDim = dimension === '3d' ? Math.max(w, h, d) : Math.max(w, h);
    return Math.floor(Math.log2(maxDim)) + 1;
  }

  const exportedApi = Object.freeze({
    // Frozen enum name tables
    TEXTURE_FORMAT_NAMES,
    TEXTURE_DIMENSION_NAMES,
    VERTEX_FORMAT_NAMES,
    BLEND_FACTOR_NAMES,
    BLEND_OPERATION_NAMES,
    COMPARE_FUNCTION_NAMES,
    STENCIL_OPERATION_NAMES,
    CULL_MODE_NAMES,
    FRONT_FACE_NAMES,
    PRIMITIVE_TOPOLOGY_NAMES,
    INDEX_FORMAT_NAMES,
    VERTEX_STEP_MODE_NAMES,
    LOAD_OP_NAMES,
    STORE_OP_NAMES,
    TEXTURE_ASPECT_NAMES,
    VIEW_DIMENSION_NAMES,
    BINDING_LAYOUT_TYPE,
    BUFFER_BINDING_TYPE_NAMES,
    SAMPLER_BINDING_TYPE_NAMES,
    TEXTURE_SAMPLE_TYPE_NAMES,
    STORAGE_TEXTURE_ACCESS_NAMES,
    ADDRESS_MODE_NAMES,
    FILTER_MODE_NAMES,
    BIND_RESOURCE_TYPE,
    // Opcodes, flags, payload sizes & ABI constants
    V2_OPCODES,
    OPCODE_COPY_TEXTURE,
    COPY_TEXTURE_PAYLOAD_BYTES,
    OPCODE_CLEAR_TEXTURE,
    CLEAR_TEXTURE_PAYLOAD_BYTES,
    SWAPCHAIN_TEXTURE_ID,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    KEY_OFFSET,
    KEY_SIZE,
    CREATE_TEXTURE2_BYTES,
    MAX_TEXTURE_VIEW_FORMATS,
    VIEWPORT_PACKET_BYTES,
    SCISSOR_PACKET_BYTES,
    BLEND_CONSTANTS_PACKET_BYTES,
    STENCIL_REF_PACKET_BYTES,
    PRIMITIVE_TOPOLOGY_PACKET_BYTES,
    SAMPLER2_PACKET_BYTES,
    TEXTURE_VIEW_DESC_BYTES,
    BIND_GROUP_LAYOUT_ENTRY_BYTES,
    BEGIN_RENDER_PASS_BYTES,
    // WebGPU usage flags & default limits
    GPU_BUFFER_USAGE_INDEX,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_BUFFER_USAGE_INDIRECT,
    GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
    INDIRECT_DRAW_BYTES,
    INDIRECT_DRAW_INDEXED_BYTES,
    INDIRECT_DISPATCH_BYTES,
    DEFAULT_MAX_VERTEX_BUFFER_ARRAY_STRIDE,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE,
    DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE,
    GPU_TEXTURE_USAGE_COPY_SRC,
    GPU_TEXTURE_USAGE_COPY_DST,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
    GPU_SHADER_STAGE_VERTEX,
    GPU_SHADER_STAGE_ALL_MASK,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_WARNINGS,
    EMPTY_TEXTURE_VIEW_DESC,
    // Format capability tables & maps
    DEFAULT_ENTRY_POINTS,
    SRGB_SIBLING_FORMATS,
    FLOAT_READBACK_STORAGE_FORMATS,
    NORM16_TO_FLOAT16_FALLBACK,
    DUAL_SOURCE_BLEND_FACTORS,
    ALPHA_LESS_COLOR_FORMATS,
    CORE_READ_WRITE_STORAGE_FORMATS,
    TIER2_READ_WRITE_STORAGE_FORMATS,
    DEPTH_TEXTURE_FORMATS,
    FLOAT32_TEXTURE_FORMATS,
    NORM16_TEXTURE_FORMATS,
    CORE_STORAGE_TEXTURE_FORMATS,
    TIER1_STORAGE_TEXTURE_FORMATS,
    NON_RENDERABLE_CORE_FORMATS,
    TIER1_SNORM8_FORMATS,
    TIER1_RENDERABLE_FORMATS,
    BLENDABLE_CORE_FORMATS,
    NON_MULTISAMPLEABLE_CORE_FORMATS,
    VERTEX_FORMAT_BYTE_SIZES,
    // D3D12 / DXGI -> WebGPU frozen lookup tables & decoders
    D3D12_BLEND_TO_WGPU,
    D3D12_BLEND_OP_TO_WGPU,
    D3D12_COMPARISON_FUNC_TO_WGPU,
    D3D12_CULL_MODE_TO_WGPU,
    D3D12_STENCIL_OP_TO_WGPU,
    D3D12_ADDRESS_MODE_TO_WGPU,
    DXGI_FORMAT_TO_WGPU,
    decodeD3D12BlendFactor,
    decodeD3D12BlendOp,
    decodeD3D12CompareFunction,
    decodeD3D12CullMode,
    decodeD3D12StencilOp,
    decodeD3D12AddressMode,
    decodeD3D12Filter,
    decodeDxgiFormat,
    // Pure enum-decoding validators
    nameOf,
    decodeEnumName,
    decodeTextureFormat,
    decodeVertexFormat,
    decodeBlendFactor,
    decodeBlendOperation,
    decodeCompareFunction,
    decodeStencilOperation,
    decodeCullMode,
    decodeFrontFace,
    decodePrimitiveTopology,
    decodeIndexFormat,
    decodeVertexStepMode,
    decodeLoadOp,
    decodeStoreOp,
    decodeTextureAspect,
    decodeViewDimension,
    decodeTextureDimension,
    decodeAddressMode,
    decodeFilterMode,
    decodeBufferBindingType,
    decodeSamplerBindingType,
    decodeTextureSampleType,
    decodeStorageTextureAccess,
    // Pure scalar / format / device capability helpers
    finiteOr,
    isValidTargetDims,
    validTargetSize,
    getResolveStorageCompatibleFormatFn,
    deviceHasFeature,
    getDeviceLimit,
    getMaxComputeWorkgroupsPerDimension,
    isDepthTextureFormat,
    isCombinedDepthStencilFormat,
    isDepthOrStencilTextureFormat,
    hasDepthAspect,
    hasStencilAspect,
    isBcCompressedFormat,
    isSrgbTextureFormat,
    getSrgbSiblingFormat,
    isViewFormatCompatible,
    resolveCompatibleViewFormats,
    isFloat32TextureFormat,
    isIntegerTextureFormat,
    isBlendableTextureFormat,
    blendComponentUsesDualSource,
    resolveStorageTextureFormat,
    isStorageBindingSupported,
    isRenderAttachmentSupported,
    isMultisampleSupported,
    resolveTextureSampleType,
    resolveEffectiveViewFormat,
    isTextureSampleTypeCompatible,
    isStorageAccessCompatible,
    isSamplerFilteringDesc,
    computeMaxMipLevels,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuEnumTables = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6WgpuEnumTables = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
