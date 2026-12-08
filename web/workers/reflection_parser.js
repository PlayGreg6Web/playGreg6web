'use strict';

// S6 shader reflection manifest & stage-reflection sidecar parser, dual-u32 FNV-1a64,
// char-code hex key fast paths, FSSM .interstage.json overlay parsers, and lazy error
// path resolvers extracted from web/workers/reflection_loader.js.
// Zero external dependencies; UMD export for classic Web Workers
// (globalThis.PlayGta6ReflectionParser) and Node.js CommonJS (module.exports).
(function (root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6ReflectionParser &&
    typeof root.PlayGta6ReflectionParser.parseStageReflectionSidecar === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6ReflectionParser;
    }
    return;
  }

  /** Supported S6 layout-manifest.json schema_version (shaders/src/reflect.rs). */
  const LAYOUT_MANIFEST_SCHEMA_VERSION = 1;

  /** Supported stage-reflection sidecar (`*.reflect.json`) schema & versions (runtime/gpu/stage_reflection.h). */
  const STAGE_REFLECTION_SCHEMA = 'playgta6-stage-reflection';
  const STAGE_REFLECTION_VERSION = 1;
  const STAGE_REFLECTION_MIN_VERSION = 1;
  const STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET = 2;
  const STAGE_REFLECTION_VERSION_UNRESOLVED = 3;
  const STAGE_REFLECTION_MAX_VERSION = 3;

  /** WebGPU baseline maxBindGroups (groups 0..3). */
  const MAX_WEBGPU_BIND_GROUPS = 4;

  /** Reflection sanity ceiling matching MAX_REFLECTED_GROUPS in shaders/src/reflect.rs. */
  const MAX_REFLECTED_GROUPS = 64;

  /** Maximum valid bit-shift for S34 dynamic descriptor-heap index calculations (0..31). */
  const MAX_HEAP_INDEX_SHIFT = 31;

  /** Largest lane-indexed heap window a sidecar may request (runtime/gpu/stage_reflection.h). */
  const MAX_LANE_INDEXED_WINDOW = 256;

  /** Mesh output layout bounds matching runtime/gpu/state_bridge.h (G66). */
  const MAX_MESH_VERTICES = 256;
  const MAX_MESH_PRIMITIVES = 256;
  const MAX_MESH_ATTRIBUTES = 15;

  /** Runtime-owned RT arena bind group & binding slots (group 3, bindings 16..21 -> mask 0x3f). */
  const RT_ARENA_BIND_GROUP = 3;
  const RT_ARENA_FIRST_BINDING = 16;
  const RT_ARENA_LAST_BINDING = 21;
  const RT_ARENA_FULL_MASK = 0x3f;

  /** Runtime-owned read-only buffer compaction arena (@group(3) @binding(5), #2419 / #663). */
  const RO_PACK_BIND_GROUP = 3;
  const RO_PACK_BINDING = 5;
  const RO_PACK_MAX_ENTRIES = 256;
  const RO_PACK_DIRECT_BINDING_BASE = 40;
  const RO_PACK_MAX_DIRECT = 15;

  /** Runtime-owned over-limit storage-texture spill arena (@group(3) @binding(6), #2419 / #663). */
  const ST_SPILL_BIND_GROUP = 3;
  const ST_SPILL_BINDING = 6;
  const ST_SPILL_MAX_ENTRIES = 256;

  /** Exact GFX10 S# dword count for #950 / S43 inline sampler sources. */
  const INLINE_SAMPLER_SDWORD_COUNT = 4;

  /** Console ABI user-data SGPR bases & descriptor-table slot size (runtime/gpu/stage_reflection.h). */
  const GRAPHICS_USER_DATA_BASE = 8;
  const COMPUTE_USER_DATA_BASE = 4;
  const MESH_USER_DATA_BASE = 16;
  const TABLE_SLOT_BYTES = 32;
  const UNBOUNDED_DESCRIPTOR_COUNT = 0xffffffff;
  const DESCRIPTOR_RANGE_OFFSET_APPEND = 0xffffffff;

  /** WebGPU / WGSL buffer min_binding_size_bytes alignments (bytes). */
  const UNIFORM_MIN_BINDING_SIZE_ALIGNMENT = 16;
  const STORAGE_MIN_BINDING_SIZE_ALIGNMENT = 4;

  /** Structured mismatch diagnostic codes emitted by diagnoseStageBindings(). */
  const DIAGNOSTIC_CODES = Object.freeze({
    MISSING_SOURCE: 'MISSING_SOURCE',
    INVALID_SOURCE: 'INVALID_SOURCE',
    UNKNOWN_BINDING_KIND: 'UNKNOWN_BINDING_KIND',
    ROOT_PARAMETER_NOT_FOUND: 'ROOT_PARAMETER_NOT_FOUND',
    ROOT_PARAMETER_TYPE_MISMATCH: 'ROOT_PARAMETER_TYPE_MISMATCH',
    TABLE_OFFSET_UNALIGNED: 'TABLE_OFFSET_UNALIGNED',
    TABLE_DESCRIPTOR_MISSING: 'TABLE_DESCRIPTOR_MISSING',
    DESCRIPTOR_TYPE_MISMATCH: 'DESCRIPTOR_TYPE_MISMATCH',
    STATIC_SAMPLER_MISSING: 'STATIC_SAMPLER_MISSING',
    HEAP_INDEX_NOT_ROOT_CONSTANT: 'HEAP_INDEX_NOT_ROOT_CONSTANT',
    HEAP_KIND_MISMATCH: 'HEAP_KIND_MISMATCH',
    MISSING_STORAGE_FORMAT: 'MISSING_STORAGE_FORMAT',
    MIN_BINDING_SIZE_MISALIGNED: 'MIN_BINDING_SIZE_MISALIGNED',
    MIN_BINDING_SIZE_UNEXPECTED: 'MIN_BINDING_SIZE_UNEXPECTED',
    UNRESOLVED_WRITABLE_BINDING: 'UNRESOLVED_WRITABLE_BINDING',
    BINDING_ARRAYS_UNSUPPORTED: 'BINDING_ARRAYS_UNSUPPORTED',
    RT_ARENA_GROUP_CONFLICT: 'RT_ARENA_GROUP_CONFLICT',
    RO_PACK_GROUP_CONFLICT: 'RO_PACK_GROUP_CONFLICT',
    ST_SPILL_GROUP_CONFLICT: 'ST_SPILL_GROUP_CONFLICT',
  });

  /** WebGPU GPUShaderStage bitmask constants with headless/Node fallbacks. */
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

  const VALID_VISIBILITY_MASK =
    SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT | SHADER_STAGE_BITS.COMPUTE;

  const STAGE_TO_VISIBILITY = Object.freeze({
    vertex: SHADER_STAGE_BITS.VERTEX,
    fragment: SHADER_STAGE_BITS.FRAGMENT,
    compute: SHADER_STAGE_BITS.COMPUTE,
  });

  const STAGE_ORDER = Object.freeze({
    vertex: 0,
    fragment: 1,
    compute: 2,
  });

  const VALID_BUFFER_TYPES = new Set(['uniform', 'storage', 'read-only-storage']);
  const VALID_SAMPLER_TYPES = new Set(['filtering', 'non-filtering', 'comparison']);
  const VALID_TEXTURE_SAMPLE_TYPES = new Set([
    'float',
    'unfilterable-float',
    'depth',
    'sint',
    'uint',
  ]);
  const VALID_TEXTURE_VIEW_DIMENSIONS = new Set([
    '1d',
    '2d',
    '2d-array',
    'cube',
    'cube-array',
    '3d',
  ]);
  const VALID_STORAGE_TEXTURE_ACCESS = new Set(['write-only', 'read-only', 'read-write']);
  const VALID_STORAGE_TEXTURE_VIEW_DIMENSIONS = new Set(['1d', '2d', '2d-array', '3d']);
  const VALID_RESOURCE_KINDS = new Set([
    'buffer',
    'sampler',
    'texture',
    'storageTexture',
    'externalTexture',
    'accelerationStructure',
  ]);
  const VALID_REGISTER_CLASSES = new Set(['b', 't', 'u', 's']);
  const VALID_STEP_MODES = new Set(['vertex', 'instance']);

  /** Shared frozen empty array reused across compacted stage records to avoid per-stage allocations. */
  const EMPTY_ARRAY = Object.freeze([]);

  /** Canonical interned string tables for repeated reflection vocabulary tokens. */
  const CANONICAL_STAGE_TOKENS = Object.freeze({
    vertex: 'vertex',
    fragment: 'fragment',
    pixel: 'fragment',
    compute: 'compute',
  });
  const CANONICAL_VIEW_DIMENSIONS = Object.freeze({
    '1d': '1d',
    '2d': '2d',
    '2d-array': '2d-array',
    cube: 'cube',
    'cube-array': 'cube-array',
    '3d': '3d',
  });
  const CANONICAL_SAMPLE_TYPES = Object.freeze({
    float: 'float',
    'unfilterable-float': 'unfilterable-float',
    depth: 'depth',
    sint: 'sint',
    uint: 'uint',
  });
  const CANONICAL_RESOURCE_KINDS = Object.freeze({
    buffer: 'buffer',
    sampler: 'sampler',
    texture: 'texture',
    storageTexture: 'storageTexture',
    externalTexture: 'externalTexture',
    accelerationStructure: 'accelerationStructure',
  });
  const CANONICAL_VERTEX_INPUT_MODES = Object.freeze({
    vertex_index: 'vertex_index',
    attributes: 'attributes',
  });
  const CANONICAL_ENTRY_POINTS = Object.freeze({
    vs_main: 'vs_main',
    fs_main: 'fs_main',
    cs_main: 'cs_main',
  });

  const COMPACT_STRING_POOL_LIMIT = 4096;

  /** Default bounded negative-miss cache size for unknown shader/stage hashes (W318). */
  const DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE = 2048;


  /** Maximum length of unknown string queries cached in the bounded negative-miss cache. */
  const MAX_NEGATIVE_STRING_KEY_LENGTH = 128;

  /** Precomputed register shift class keys (avoid per-manifest literal array allocation). */
  const REGISTER_SHIFT_KEYS = Object.freeze(['b', 't', 'u', 's']);

  /** Frozen pre-validated sidecar GPUBindGroupLayoutEntry instances safe to skip re-normalization. */
  const TRUSTED_LAYOUT_ENTRIES = new WeakSet();

  /** Complete WebGPU GPUVertexFormat byte sizes (covers all S6 io_type outputs + packed formats). */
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

  // 64-bit FNV-1a constants matching shaders/src/convert.rs & shaders/src/reflect.rs.
  // Offset basis 0xcbf29ce484222325 and prime 0x00000100000001b3 split into exact u32 words.
  const FNV1A_64_INIT_HI = 0xcbf29ce4;
  const FNV1A_64_INIT_LO = 0x84222325;
  const FNV1A_64_PRIME_LO = 0x000001b3;
  const TWO_POW_32 = 4294967296;
  const U64_MAX = 0xffffffffffffffffn;
  const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
  const U32_MAX = 0xffffffff;

  const textEncoder = new TextEncoder();
  const textDecoderFatal =
    typeof TextDecoder === 'function' ? new TextDecoder('utf-8', { fatal: true }) : null;
  const MAX_PARSE_POOL_SIZE = 65536;
  const _fnvScratch = { hi: 0, lo: 0 };

  // Precomputed 128-entry ASCII hex lookup table (-1 for non-hex) for branchless hex parsing.
  const HEX_CHAR_VALUES = new Int32Array(128);
  HEX_CHAR_VALUES.fill(-1);
  for (let i = 0; i < 10; i += 1) {
    HEX_CHAR_VALUES[48 + i] = i;
  }
  for (let i = 0; i < 6; i += 1) {
    HEX_CHAR_VALUES[97 + i] = 10 + i;
    HEX_CHAR_VALUES[65 + i] = 10 + i;
  }

  // Precomputed 256-entry lowercase hex byte table ('00'..'ff') for fast u64 hash formatting.
  const HEX_BYTES = new Array(256);
  for (let i = 0; i < 256; i += 1) {
    HEX_BYTES[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
  }
  Object.freeze(HEX_BYTES);

  // Reusable module-level scratch buffer for zero-Array-alloc string detachment.
  const DETACH_CHUNK_SIZE = 4096;
  const DETACH_CHUNK_CODES = new Int32Array(DETACH_CHUNK_SIZE);

  // Combined null-prototype interning table for O(1) canonical reflection vocabulary lookup.
  const CANONICAL_INTERN_TABLE = Object.create(null);
  (function populateCanonicalInternTable() {
    const groups = [
      CANONICAL_ENTRY_POINTS,
      CANONICAL_STAGE_TOKENS,
      CANONICAL_VIEW_DIMENSIONS,
      CANONICAL_SAMPLE_TYPES,
      CANONICAL_RESOURCE_KINDS,
      CANONICAL_VERTEX_INPUT_MODES,
    ];
    for (let g = 0; g < groups.length; g += 1) {
      const tbl = groups[g];
      for (const k in tbl) {
        if (Object.prototype.hasOwnProperty.call(tbl, k)) {
          CANONICAL_INTERN_TABLE[k] = tbl[k];
        }
      }
    }
    for (const fmt in VERTEX_FORMAT_BYTE_SIZES) {
      if (Object.prototype.hasOwnProperty.call(VERTEX_FORMAT_BYTE_SIZES, fmt)) {
        CANONICAL_INTERN_TABLE[fmt] = fmt;
      }
    }
    const extraTokens = [
      'unknown',
      'f32', 'u32', 'i32', 'f16',
      'vec2<f32>', 'vec3<f32>', 'vec4<f32>',
      'vec2<u32>', 'vec3<u32>', 'vec4<u32>',
      'vec2<i32>', 'vec3<i32>', 'vec4<i32>',
      'rgba8unorm', 'rgba8unorm-srgb', 'rgba8snorm', 'rgba8uint', 'rgba8sint',
      'bgra8unorm', 'bgra8unorm-srgb',
      'rgba16uint', 'rgba16sint', 'rgba16float',
      'rgba32uint', 'rgba32sint', 'rgba32float',
      'r32uint', 'r32sint', 'r32float',
      'rg32uint', 'rg32sint', 'rg32float', 'rg16float',
    ];
    for (let i = 0; i < extraTokens.length; i += 1) {
      CANONICAL_INTERN_TABLE[extraTokens[i]] = extraTokens[i];
    }
  })();

  const SAMPLE_TYPE_TO_CODE = Object.assign(Object.create(null), {
    float: 0,
    'unfilterable-float': 1,
    depth: 2,
    sint: 3,
    uint: 4,
  });

  const VIEW_DIM_TO_CODE = Object.assign(Object.create(null), {
    '1d': 0,
    '2d': 1,
    '2d-array': 2,
    cube: 3,
    'cube-array': 4,
    '3d': 5,
  });

  // Bounded cache for deduplicated frozen StageParamInfo entries (vs_outputs / ps_inputs).
  const STAGE_PARAM_INFO_CACHE_LIMIT = 4096;
  const STAGE_PARAM_INFO_CACHE = new Map();

  // Binding source key bitmask flags for single-pass source parsing.
  const BIT_SAMPLER_HEAP = 1 << 0;
  const BIT_RESOURCE_HEAP = 1 << 1;
  const BIT_CBV_SAMPLER_HEAP = 1 << 2;
  const BIT_CBV_RESOURCE_HEAP = 1 << 3;
  const BIT_LANE_SAMPLER_HEAP = 1 << 4;
  const BIT_LANE_RESOURCE_HEAP = 1 << 5;
  const BIT_INLINE_SAMPLER = 1 << 6;
  const BIT_UNRESOLVED = 1 << 7;
  const BIT_RT_ARENA = 1 << 8;
  const BIT_STATIC_SAMPLER = 1 << 9;
  const BIT_USER_SGPR = 1 << 10;
  const BIT_TABLE_BYTE_OFFSET = 1 << 11;
  const BIT_ROOT_CONSTANTS = 1 << 12;
  const BIT_ROOT_DESCRIPTOR = 1 << 13;
  const BIT_RO_PACK = 1 << 14;
  const BIT_ST_SPILL = 1 << 15;

  const SOURCE_KEY_BITS = Object.assign(Object.create(null), {
    sampler_heap: BIT_SAMPLER_HEAP,
    resource_heap: BIT_RESOURCE_HEAP,
    cbv_indexed_sampler_heap: BIT_CBV_SAMPLER_HEAP,
    cbv_indexed_resource_heap: BIT_CBV_RESOURCE_HEAP,
    lane_indexed_sampler_heap: BIT_LANE_SAMPLER_HEAP,
    lane_indexed_resource_heap: BIT_LANE_RESOURCE_HEAP,
    inline_sampler: BIT_INLINE_SAMPLER,
    unresolved: BIT_UNRESOLVED,
    rt_arena: BIT_RT_ARENA,
    ro_pack: BIT_RO_PACK,
    st_spill: BIT_ST_SPILL,
    static_sampler: BIT_STATIC_SAMPLER,
    user_sgpr: BIT_USER_SGPR,
    table_byte_offset: BIT_TABLE_BYTE_OFFSET,
    root_constants: BIT_ROOT_CONSTANTS,
    root_descriptor: BIT_ROOT_DESCRIPTOR,
  });

  const FROZEN_RT_ARENA_SOURCE = Object.freeze({ kind: 'rt_arena', rtArena: true });
  const FROZEN_RO_PACK_SOURCE = Object.freeze({ kind: 'ro_pack', roPack: true });
  const FROZEN_ST_SPILL_SOURCE = Object.freeze({ kind: 'st_spill', stSpill: true });
  const FROZEN_RESOURCE_HEAP_BARE_SOURCE = Object.freeze({ kind: 'resource_heap', resourceHeap: true });

  const DISALLOWED_PACK_ENTRY_SOURCE_KINDS = Object.assign(Object.create(null), {
    ro_pack: true,
    st_spill: true,
    rt_arena: true,
    static_sampler: true,
    inline_sampler: true,
    sampler_heap: true,
    cbv_indexed_sampler_heap: true,
    lane_indexed_sampler_heap: true,
  });

  function passthroughOrNull(value) {
    return value === undefined || value === null ? null : value;
  }

  // ---------------------------------------------------------------------------
  // Typed Errors
  // ---------------------------------------------------------------------------

  class ReflectionError extends Error {
    constructor(message, code = 'REFLECTION_ERROR', details = undefined) {
      super(message);
      this.name = 'ReflectionError';
      this.code = code;
      if (details !== undefined) {
        this.details = details;
      }
    }
  }

  class ManifestValidationError extends ReflectionError {
    constructor(message, path = undefined) {
      super(path ? `${path}: ${message}` : message, 'MANIFEST_VALIDATION_ERROR', path ? { path } : undefined);
      this.name = 'ManifestValidationError';
      this.path = path || null;
    }
  }

  class BindingConflictError extends ReflectionError {
    constructor(group, binding, first, second, reason) {
      const firstLabel = describeBindingSide(first);
      const secondLabel = describeBindingSide(second);
      const detail = reason ? ` (${reason})` : '';
      super(
        `@group(${group}) @binding(${binding}) has incompatible layouts${detail}: ${firstLabel} vs ${secondLabel}`,
        'BINDING_CONFLICT',
        { group, binding, first, second, reason: reason || null }
      );
      this.name = 'BindingConflictError';
      this.group = group;
      this.binding = binding;
      this.first = first;
      this.second = second;
      this.reason = reason || null;
    }
  }

  class ShaderNotFoundError extends ReflectionError {
    constructor(query) {
      const display = typeof query === 'bigint' ? formatShaderHash(query) : String(query);
      super(`Shader reflection not found: ${display}`, 'SHADER_NOT_FOUND', { query });
      this.name = 'ShaderNotFoundError';
      this.query = query;
    }
  }

  class VertexLayoutError extends ReflectionError {
    constructor(message, details = undefined) {
      super(message, 'VERTEX_LAYOUT_ERROR', details);
      this.name = 'VertexLayoutError';
    }
  }

  function describeBindingSide(side) {
    if (!side) return '<unknown>';
    const stage = side.stage || 'unknown';
    const ep = side.entryPoint || '<unnamed>';
    const name = side.name || '<unnamed>';
    const layout = side.layoutJson || '<unknown>';
    return `${stage} '${ep}' (${name}) {${layout}}`;
  }

  // ---------------------------------------------------------------------------
  // Hash & Canonical Serialization Helpers (matching shaders/src/reflect.rs)
  // ---------------------------------------------------------------------------

  function isPlainObject(val) {
    if (!val || typeof val !== 'object' || Array.isArray(val) || ArrayBuffer.isView(val)) {
      return false;
    }
    const proto = Object.getPrototypeOf(val);
    if (proto === null || proto === Object.prototype) {
      return true;
    }
    return Object.getPrototypeOf(proto) === null && Object.prototype.toString.call(val) === '[object Object]';
  }

  function isBinaryPayloadInput(val) {
    if (!val || typeof val !== 'object') {
      return false;
    }
    if (ArrayBuffer.isView(val) || val instanceof ArrayBuffer) {
      return true;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && val instanceof SharedArrayBuffer) {
      return true;
    }
    const tag = Object.prototype.toString.call(val);
    return tag === '[object ArrayBuffer]' || tag === '[object SharedArrayBuffer]';
  }

  /**
   * Decode a reflection JSON string or UTF-8 binary payload (`Uint8Array` / `ArrayBuffer` /
   * `ArrayBufferView`) cleanly, rejecting empty, truncated, or corrupt UTF-8/binary buffers
   * with `ManifestValidationError` before schema parsing begins.
   *
   * @param {unknown} input
   * @returns {unknown}
   */
  function decodeJsonPayloadInput(input) {
    let jsonText = null;
    if (typeof input === 'string') {
      jsonText = input;
    } else if (isBinaryPayloadInput(input)) {
      let bytes;
      if (ArrayBuffer.isView(input)) {
        if (input.byteLength === 0) {
          throw new ManifestValidationError('truncated or empty binary payload');
        }
        const backing = input.buffer;
        const isShared =
          (typeof SharedArrayBuffer !== 'undefined' && backing instanceof SharedArrayBuffer) ||
          Object.prototype.toString.call(backing) === '[object SharedArrayBuffer]';
        if (isShared) {
          bytes = new Uint8Array(input.byteLength);
          bytes.set(new Uint8Array(backing, input.byteOffset, input.byteLength));
        } else if (input instanceof Uint8Array) {
          bytes = input;
        } else {
          bytes = new Uint8Array(backing, input.byteOffset, input.byteLength);
        }
      } else {
        if (input.byteLength === 0) {
          throw new ManifestValidationError('truncated or empty binary payload');
        }
        const isShared =
          (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer) ||
          Object.prototype.toString.call(input) === '[object SharedArrayBuffer]';
        if (isShared) {
          bytes = new Uint8Array(input.byteLength);
          bytes.set(new Uint8Array(input));
        } else {
          bytes = new Uint8Array(input);
        }
      }
      if (textDecoderFatal) {
        try {
          jsonText = textDecoderFatal.decode(bytes);
        } catch (err) {
          throw new ManifestValidationError(
            `truncated or invalid binary/UTF-8 payload: ${err instanceof Error ? err.message : String(err)}`
          );
        }
      } else {
        // Fallback ASCII/UTF-8 check for bare VMs without TextDecoder
        let ascii = '';
        for (let i = 0; i < bytes.length; i += 1) {
          const b = bytes[i];
          if (b >= 0x80 || b === 0x00) {
            throw new ManifestValidationError('truncated or invalid binary/UTF-8 payload');
          }
          ascii += String.fromCharCode(b);
        }
        jsonText = ascii;
      }
    } else {
      return input;
    }

    if (jsonText.length > 0 && jsonText.charCodeAt(0) === 0xfeff) {
      jsonText = jsonText.slice(1);
    }
    if (jsonText.length === 0 || jsonText.trim().length === 0) {
      throw new ManifestValidationError('malformed JSON: truncated or empty payload');
    }
    try {
      return JSON.parse(jsonText);
    } catch (err) {
      throw new ManifestValidationError(
        `malformed JSON: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  function isNonNegativeInt(val) {
    return typeof val === 'number' && Number.isSafeInteger(val) && val >= 0 && val <= U32_MAX;
  }

  /**
   * Whether an `index_offset.stride` value is valid under the shared sidecar/runtime ABI:
   * `1` (dword-masked byte offset: `(root_const & ~3) + byte_offset`) or a positive
   * multiple of 4 (`stride > 0 && stride % 4 === 0`).
   *
   * @param {unknown} val
   * @returns {boolean}
   */
  function isValidCbvIndexStride(val) {
    return isNonNegativeInt(val) && (val === 1 || (val > 0 && val % 4 === 0));
  }

  function hasOwn(obj, key) {
    return Object.prototype.hasOwnProperty.call(obj, key);
  }

  /**
   * Detach a string from any large parent string slice (such as a 16.3 MB JSON text buffer)
   * so V8 can garbage-collect the raw sidecar payload immediately after indexing.
   *
   * @param {string} str
   * @returns {string}
   */
  function detachString(str) {
    if (typeof str !== 'string' || str.length < 13) {
      return str;
    }
    const len = str.length;
    if (len <= DETACH_CHUNK_SIZE) {
      for (let i = 0; i < len; i += 1) {
        DETACH_CHUNK_CODES[i] = str.charCodeAt(i);
      }
      return String.fromCharCode.apply(null, DETACH_CHUNK_CODES.subarray(0, len));
    }
    let out = '';
    for (let i = 0; i < len; i += DETACH_CHUNK_SIZE) {
      const chunkLen = i + DETACH_CHUNK_SIZE < len ? DETACH_CHUNK_SIZE : len - i;
      for (let j = 0; j < chunkLen; j += 1) {
        DETACH_CHUNK_CODES[j] = str.charCodeAt(i + j);
      }
      out += String.fromCharCode.apply(null, DETACH_CHUNK_CODES.subarray(0, chunkLen));
    }
    return out;
  }

  /**
   * Create a parse-local string interner that maps repeated tokens (storage formats, entry points,
   * vertex formats, binding names, etc.) to a single detached flat string instance and is discarded
   * once sidecar/manifest indexing completes.
   *
   * @param {number} [limit]
   * @returns {(str: string | null | undefined) => string | null}
   */
  function createCompactStringInterner(limit = COMPACT_STRING_POOL_LIMIT) {
    const pool = new Map();
    return function internString(value) {
      if (value === undefined || value === null) {
        return null;
      }
      const canonical = CANONICAL_INTERN_TABLE[value];
      if (canonical !== undefined) {
        return canonical;
      }

      const existing = pool.get(value);
      if (existing !== undefined) {
        return existing;
      }
      const detached = detachString(value);
      if (pool.size < limit) {
        pool.set(detached, detached);
      }
      return detached;
    };
  }

  /**
   * Sanitize a telemetry counter into a finite non-negative integer.
   *
   * @param {unknown} value
   * @returns {number}
   */
  function sanitizeNonNegativeInt(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return Math.floor(value);
  }

  /**
   * Insert a key into a bounded LRU negative-miss Set, evicting the oldest entry at capacity.
   *
   * @param {Set<any>} cache
   * @param {any} key
   * @param {number} maxSize
   */
  function rememberBoundedNegativeKey(cache, key, maxSize) {
    if (!Number.isFinite(maxSize) || maxSize <= 0) {
      return;
    }
    if (cache.size >= maxSize) {
      const oldest = cache.values().next().value;
      cache.delete(oldest);
    }
    cache.add(key);
  }

  /**
   * Zero-allocation stage filter check for `getStageByHashFast(hashBigIntOrNum, stage)`.
   * Accepts `undefined`/`null` (match any stage), canonical stage strings (`'vertex'`,
   * `'fragment'`, `'pixel'`, `'compute'`), non-canonical stage strings, or `SHADER_STAGE_BITS`.
   *
   * @param {object} record
   * @param {string | number | null | undefined} stage
   * @returns {boolean}
   */
  function matchesStageFilter(record, stage) {
    if (stage === undefined || stage === null) {
      return true;
    }
    if (typeof stage === 'string') {
      if (stage === record.stage) {
        return true;
      }
      if (stage === 'pixel') {
        return record.stage === 'fragment';
      }
      if (stage === 'vertex' || stage === 'fragment' || stage === 'compute') {
        return false;
      }
      const normalized = normalizeDiagnosticStage(stage);
      return normalized !== null && record.stage === normalized;
    }
    if (typeof stage === 'number') {
      return (
        Number.isInteger(stage) &&
        stage > 0 &&
        (stage & ~VALID_VISIBILITY_MASK) === 0 &&
        (record.visibility & stage) !== 0
      );
    }
    return false;
  }

  /**
   * Zero-allocation O(1) `BigInt` / safe-integer shader-hash lookup fast path with optional
   * stage filtering and bounded LRU negative-miss caching for unknown hashes (W318).
   *
   * @param {bigint | number} hashBigIntOrNum
   * @param {string | number | null | undefined} stage
   * @param {Map<bigint, any>} byHashBigInt
   * @param {Map<number, any>} byHashSafeInt
   * @param {Set<bigint | number>} negativeHashCache
   * @param {number} maxNegativeCacheSize
   * @param {{ fastHashLookups: number, fastHashHits: number, negativeLookupHits: number, lookupHits: number, lookupMisses: number }} stats
   * @returns {any}
   */
  function lookupFastHash(
    hashBigIntOrNum,
    stage,
    byHashBigInt,
    byHashSafeInt,
    negativeHashCache,
    maxNegativeCacheSize,
    stats
  ) {
    stats.fastHashLookups += 1;

    let found;
    let negativeKey;
    let cacheable = false;

    if (typeof hashBigIntOrNum === 'bigint') {
      if (hashBigIntOrNum < 0n || hashBigIntOrNum > U64_MAX) {
        stats.lookupMisses += 1;
        return undefined;
      }
      found = byHashBigInt.get(hashBigIntOrNum);
      if (found === undefined) {
        negativeKey =
          hashBigIntOrNum <= MAX_SAFE_INTEGER_BIGINT ? Number(hashBigIntOrNum) : hashBigIntOrNum;
        cacheable = true;
      }
    } else if (typeof hashBigIntOrNum === 'number') {
      if (!Number.isSafeInteger(hashBigIntOrNum) || hashBigIntOrNum < 0) {
        stats.lookupMisses += 1;
        return undefined;
      }
      found = byHashSafeInt.get(hashBigIntOrNum);
      if (found === undefined) {
        negativeKey = hashBigIntOrNum;
        cacheable = true;
      }
    } else {
      stats.lookupMisses += 1;
      return undefined;
    }

    if (found !== undefined) {
      if (matchesStageFilter(found, stage)) {
        stats.fastHashHits += 1;
        stats.lookupHits += 1;
        return found;
      }
      stats.lookupMisses += 1;
      return undefined;
    }

    if (cacheable && maxNegativeCacheSize > 0) {
      if (negativeHashCache.has(negativeKey)) {
        negativeHashCache.delete(negativeKey);
        negativeHashCache.add(negativeKey);
        stats.negativeLookupHits += 1;
      } else {
        rememberBoundedNegativeKey(negativeHashCache, negativeKey, maxNegativeCacheSize);
      }
    }

    stats.lookupMisses += 1;
    return undefined;
  }

  /**
   * Compute lookup hit rate strictly clamped to `[0, 1]` (returns `0` when total lookups is 0).
   *
   * @param {number} hits
   * @param {number} misses
   * @returns {number}
   */
  function computeLookupHitRate(hits, misses) {
    const safeHits = Number.isFinite(hits) && hits > 0 ? hits : 0;
    const safeMisses = Number.isFinite(misses) && misses > 0 ? misses : 0;
    const total = safeHits + safeMisses;
    if (total <= 0) {
      return 0;
    }
    const rate = safeHits / total;
    if (rate <= 0) return 0;
    if (rate >= 1) return 1;
    return rate;
  }

  function buildCbvIndexOffsetInternKey(cio) {
    if (!cio) return '';
    const oCbv = cio.cbv;
    const oTOff = oCbv.kind === 'table' ? oCbv.tableByteOffset : '';
    const oIdx = cio.indexOffset;
    const oIdxKey = oIdx ? `:${oIdx.userSgpr}:${oIdx.stride}` : '';
    return `|cio:${oCbv.kind}:${oCbv.userSgpr}:${oTOff}:${cio.byteOffset}:${cio.bitOffset}:${cio.mask}:${cio.stride}${oIdxKey}`;
  }

  function freezeCbvIndexOffset(cio) {
    if (cio.cbv) {
      Object.freeze(cio.cbv);
    }
    if (cio.indexOffset) {
      Object.freeze(cio.indexOffset);
    }
    Object.freeze(cio);
  }

  /**
   * Deduplicate and freeze a normalized binding source object across stages in a parse-local pool,
   * eliminating thousands of identical `{ kind, ... }` wrapper objects on 9.5K-stage sidecars.
   *
   * @param {object} source
   * @param {Map<string, object>} pool
   * @returns {object}
   */
  function internNormalizedBindingSource(source, pool) {
    let key;
    switch (source.kind) {
      case 'table':
        key = `t:${source.userSgpr}:${source.tableByteOffset}`;
        break;
      case 'root_constants':
        key = `rc:${source.userSgpr}`;
        break;
      case 'root_descriptor':
        key =
          source.rootTableOffsetGiven === true
            ? `rd:${source.userSgpr}:t:${source.tableByteOffset}`
            : `rd:${source.userSgpr}`;
        break;
      case 'static_sampler':
        key = `ss:${source.index}`;
        break;
      case 'inline_sampler':
        key = `is:${source.sdwords[0]}:${source.sdwords[1]}:${source.sdwords[2]}:${source.sdwords[3]}`;
        break;
      case 'sampler_heap':
        key = `sh:${source.baseUserSgpr}:${source.stride}:${source.indexUserSgpr}:${source.indexShift}`;
        break;
      case 'resource_heap':
        key =
          source.resourceHeap === true
            ? `rhb:${source.userSgpr === undefined ? '' : source.userSgpr}`
            : `rh:${source.baseUserSgpr}:${source.stride}:${source.indexUserSgpr}:${source.indexShift}`;
        break;
      case 'cbv_indexed_sampler_heap':
      case 'cbv_indexed_resource_heap': {
        const tag = source.kind === 'cbv_indexed_sampler_heap' ? 'csh' : 'crh';
        const cbv = source.cbv;
        const tOff = cbv.kind === 'table' ? cbv.tableByteOffset : '';
        const idxOff = source.indexOffset;
        const idxKey = idxOff ? `:${idxOff.userSgpr}:${idxOff.stride}` : '';
        const cioKey = buildCbvIndexOffsetInternKey(source.cbvIndexOffset);
        key = `${tag}:${cbv.kind}:${cbv.userSgpr}:${tOff}:${source.byteOffset}:${source.bitOffset}:${source.mask}:${source.shift}:${source.stride}${idxKey}${cioKey}`;
        break;
      }
      case 'lane_indexed_sampler_heap':
      case 'lane_indexed_resource_heap': {
        const tag = source.kind === 'lane_indexed_sampler_heap' ? 'lsh' : 'lrh';
        let wbKey = '0';
        if (source.hasWindowBase && source.windowBase) {
          const wb = source.windowBase;
          const cbv = wb.cbv;
          const tOff = cbv.kind === 'table' ? cbv.tableByteOffset : '';
          const idxOff = wb.indexOffset;
          const idxKey = idxOff ? `:${idxOff.userSgpr}:${idxOff.stride}` : '';
          const cioKey = buildCbvIndexOffsetInternKey(wb.cbvIndexOffset);
          wbKey = `1:${cbv.kind}:${cbv.userSgpr}:${tOff}:${wb.byteOffset}:${wb.bitOffset}:${wb.mask}${idxKey}${cioKey}`;
        }
        key = `${tag}:${source.maxCount}:${source.shift}:${source.stride}:${wbKey}`;
        break;
      }
      case 'unresolved':
        key = `u:${source.reason === null || source.reason === undefined ? '' : source.reason}`;
        break;
      case 'rt_arena':
        key = 'rt:1';
        break;
      case 'ro_pack':
        key = 'rp:1';
        break;
      case 'st_spill':
        key = 'sp:1';
        break;
      default:
        return source;
    }

    const existing = pool.get(key);
    if (existing !== undefined) {
      return existing;
    }
    if (source.kind === 'inline_sampler' && Array.isArray(source.sdwords)) {
      Object.freeze(source.sdwords);
    } else if (
      source.kind === 'cbv_indexed_sampler_heap' ||
      source.kind === 'cbv_indexed_resource_heap'
    ) {
      if (source.cbv) {
        Object.freeze(source.cbv);
      }
      if (source.indexOffset) {
        Object.freeze(source.indexOffset);
      }
      if (source.cbvIndexOffset) {
        freezeCbvIndexOffset(source.cbvIndexOffset);
      }
    } else if (
      (source.kind === 'lane_indexed_sampler_heap' || source.kind === 'lane_indexed_resource_heap') &&
      source.windowBase
    ) {
      if (source.windowBase.cbv) {
        Object.freeze(source.windowBase.cbv);
      }
      if (source.windowBase.indexOffset) {
        Object.freeze(source.windowBase.indexOffset);
      }
      if (source.windowBase.cbvIndexOffset) {
        freezeCbvIndexOffset(source.windowBase.cbvIndexOffset);
      }
      Object.freeze(source.windowBase);
    }
    Object.freeze(source);
    if (pool.size < MAX_PARSE_POOL_SIZE) {
      pool.set(key, source);
    }
    return source;
  }

  /**
   * Exact 64-bit FNV-1a over a byte view using dual-u32 arithmetic (zero BigInt loop allocs).
   * Exact because max(lo * 0x1b3) < 2^41 and max(hi * 0x1b3 + lo * 0x100 + carry) < 2^42 < 2^53.
   */
  function fnv1a64UpdateBytes(bytes, hi, lo) {
    for (let i = 0; i < bytes.length; i += 1) {
      lo = (lo ^ bytes[i]) >>> 0;
      const pLo = lo * FNV1A_64_PRIME_LO;
      const carry = Math.floor(pLo / TWO_POW_32);
      hi = (hi * FNV1A_64_PRIME_LO + lo * 0x100 + carry) >>> 0;
      lo = pLo >>> 0;
    }
    _fnvScratch.hi = hi;
    _fnvScratch.lo = lo;
    return _fnvScratch;
  }

  /**
   * Exact 64-bit FNV-1a over a JS string: hashes ASCII bytes directly without TextEncoder
   * allocation, falling back to UTF-8 encoding only from the first non-ASCII code unit.
   */
  function fnv1a64StringParts(str) {
    let hi = FNV1A_64_INIT_HI;
    let lo = FNV1A_64_INIT_LO;
    const len = str.length;
    for (let i = 0; i < len; i += 1) {
      const code = str.charCodeAt(i);
      if (code >= 0x80) {
        return fnv1a64UpdateBytes(textEncoder.encode(str.slice(i)), hi, lo);
      }
      lo = (lo ^ code) >>> 0;
      const pLo = lo * FNV1A_64_PRIME_LO;
      const carry = Math.floor(pLo / TWO_POW_32);
      hi = (hi * FNV1A_64_PRIME_LO + lo * 0x100 + carry) >>> 0;
      lo = pLo >>> 0;
    }
    _fnvScratch.hi = hi;
    _fnvScratch.lo = lo;
    return _fnvScratch;
  }

  function formatHashPartsHex(hi, lo) {
    return (
      '0x' +
      HEX_BYTES[(hi >>> 24) & 0xff] +
      HEX_BYTES[(hi >>> 16) & 0xff] +
      HEX_BYTES[(hi >>> 8) & 0xff] +
      HEX_BYTES[hi & 0xff] +
      HEX_BYTES[(lo >>> 24) & 0xff] +
      HEX_BYTES[(lo >>> 16) & 0xff] +
      HEX_BYTES[(lo >>> 8) & 0xff] +
      HEX_BYTES[lo & 0xff]
    );
  }

  function fnv1a64StringToHex(str) {
    const parts = fnv1a64StringParts(str);
    return formatHashPartsHex(parts.hi, parts.lo);
  }

  function fnv1a64StringToBigIntAndHex(str) {
    const parts = fnv1a64StringParts(str);
    const hash = parts.hi === 0 ? BigInt(parts.lo) : (BigInt(parts.hi) << 32n) | BigInt(parts.lo);
    return { hash, hashHex: formatHashPartsHex(parts.hi, parts.lo) };
  }

  const EMPTY_BGL_HASH_INFO = fnv1a64StringToBigIntAndHex('bgl:[]');
  const EMPTY_BGL_HASH_BIGINT = EMPTY_BGL_HASH_INFO.hash;
  const EMPTY_BGL_HASH_HEX = EMPTY_BGL_HASH_INFO.hashHex;
  const EMPTY_PL_HASH_HEX = fnv1a64StringToHex('pl:[]');

  /**
   * Compute 64-bit FNV-1a hash matching `fnv1a_64` in `shaders/src/convert.rs`.
   *
   * @param {string | Uint8Array | ArrayBuffer | ArrayBufferView} input
   * @returns {bigint}
   */
  function fnv1a64(input) {
    let parts;
    if (typeof input === 'string') {
      parts = fnv1a64StringParts(input);
    } else if (input instanceof Uint8Array) {
      parts = fnv1a64UpdateBytes(input, FNV1A_64_INIT_HI, FNV1A_64_INIT_LO);
    } else if (ArrayBuffer.isView(input)) {
      parts = fnv1a64UpdateBytes(
        new Uint8Array(input.buffer, input.byteOffset, input.byteLength),
        FNV1A_64_INIT_HI,
        FNV1A_64_INIT_LO
      );
    } else if (input instanceof ArrayBuffer) {
      parts = fnv1a64UpdateBytes(new Uint8Array(input), FNV1A_64_INIT_HI, FNV1A_64_INIT_LO);
    } else {
      throw new TypeError('fnv1a64 input must be a string, Uint8Array, ArrayBuffer, or ArrayBufferView');
    }
    return parts.hi === 0 ? BigInt(parts.lo) : (BigInt(parts.hi) << 32n) | BigInt(parts.lo);
  }

  function hexCharValue(code) {
    return code < 128 ? HEX_CHAR_VALUES[code] : -1;
  }

  function isCanonicalLowerHex18(str) {
    if (typeof str !== 'string' || str.length !== 18) return false;
    if (str.charCodeAt(0) !== 48 || str.charCodeAt(1) !== 120) return false;
    for (let i = 2; i < 18; i += 1) {
      const c = str.charCodeAt(i);
      if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
    }
    return true;
  }

  function hasAsciiUpper(str, start, end) {
    for (let i = start; i < end; i += 1) {
      const c = str.charCodeAt(i);
      if (c >= 65 && c <= 90) return true;
    }
    return false;
  }

  function parseHexSliceToBigInt(str, start, end) {
    const len = end - start;
    if (len < 1 || len > 16) return null;
    let hi = 0;
    let lo = 0;
    if (len <= 8) {
      for (let i = start; i < end; i += 1) {
        const c = str.charCodeAt(i);
        const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
        if (d < 0) return null;
        lo = (lo << 4) | d;
      }
      return BigInt(lo >>> 0);
    }
    const split = end - 8;
    for (let i = start; i < split; i += 1) {
      const c = str.charCodeAt(i);
      const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
      if (d < 0) return null;
      hi = (hi << 4) | d;
    }
    for (let i = split; i < end; i += 1) {
      const c = str.charCodeAt(i);
      const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
      if (d < 0) return null;
      lo = (lo << 4) | d;
    }
    hi = hi >>> 0;
    lo = lo >>> 0;
    return hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
  }

  /**
   * Zero-wrapper-alloc variant of `parseHashKeyFast` writing `{ hash, hashHex, bareHashHex }`
   * into caller-owned `out` scratch object. Returns `true` on success, `false` on invalid input.
   */
  function parseHashKeyInto(rawKey, out) {
    if (typeof rawKey === 'string') {
      const len = rawKey.length;
      if (len === 18 && rawKey.charCodeAt(0) === 48) {
        const c1 = rawKey.charCodeAt(1);
        if (c1 === 120 || c1 === 88) {
          let hi = 0;
          let lo = 0;
          let hasUpper = c1 === 88;
          for (let i = 2; i < 10; i += 1) {
            const c = rawKey.charCodeAt(i);
            const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
            if (d < 0) return false;
            if (c >= 65 && c <= 70) hasUpper = true;
            hi = (hi << 4) | d;
          }
          for (let i = 10; i < 18; i += 1) {
            const c = rawKey.charCodeAt(i);
            const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
            if (d < 0) return false;
            if (c >= 65 && c <= 70) hasUpper = true;
            lo = (lo << 4) | d;
          }
          hi = hi >>> 0;
          lo = lo >>> 0;
          const hashHex = hasUpper ? rawKey.toLowerCase() : rawKey;
          out.hash = hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
          out.hashHex = hashHex;
          out.bareHashHex = hashHex.slice(2);
          return true;
        }
      }
      if (len === 16) {
        let hi = 0;
        let lo = 0;
        let hasUpper = false;
        let ok = true;
        for (let i = 0; i < 8; i += 1) {
          const c = rawKey.charCodeAt(i);
          const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
          if (d < 0) {
            ok = false;
            break;
          }
          if (c >= 65 && c <= 70) hasUpper = true;
          hi = (hi << 4) | d;
        }
        if (ok) {
          for (let i = 8; i < 16; i += 1) {
            const c = rawKey.charCodeAt(i);
            const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
            if (d < 0) {
              ok = false;
              break;
            }
            if (c >= 65 && c <= 70) hasUpper = true;
            lo = (lo << 4) | d;
          }
          if (ok) {
            hi = hi >>> 0;
            lo = lo >>> 0;
            const bareHashHex = hasUpper ? rawKey.toLowerCase() : rawKey;
            out.hash = hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
            out.hashHex = `0x${bareHashHex}`;
            out.bareHashHex = bareHashHex;
            return true;
          }
        }
      }
      const trimmed = rawKey.trim();
      const tLen = trimmed.length;
      if (tLen === 0) return false;
      const start =
        tLen >= 2 &&
        trimmed.charCodeAt(0) === 48 &&
        (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)
          ? 2
          : 0;
      const parsed = parseHexSliceToBigInt(trimmed, start, tLen);
      if (parsed === null) return false;
      const hashHex = `0x${parsed.toString(16).padStart(16, '0')}`;
      out.hash = parsed;
      out.hashHex = hashHex;
      out.bareHashHex = hashHex.slice(2);
      return true;
    }
    if (typeof rawKey === 'bigint') {
      if (rawKey < 0n || rawKey > U64_MAX) return false;
      const hashHex = `0x${rawKey.toString(16).padStart(16, '0')}`;
      out.hash = rawKey;
      out.hashHex = hashHex;
      out.bareHashHex = hashHex.slice(2);
      return true;
    }
    if (typeof rawKey === 'number') {
      if (!Number.isSafeInteger(rawKey) || rawKey < 0) return false;
      const hash = BigInt(rawKey);
      const hashHex = `0x${hash.toString(16).padStart(16, '0')}`;
      out.hash = hash;
      out.hashHex = hashHex;
      out.bareHashHex = hashHex.slice(2);
      return true;
    }
    return false;
  }

  /**
   * Fast-path parser for 64-bit hex hash keys (`0x...`, bare 16-hex, short/uppercase hex,
   * BigInt, or non-negative safe integer) avoiding regexes, trim, and BigInt-to-hex formatting
   * on already-canonical 16-hex / 0x+16-hex strings. Returns `null` on invalid inputs.
   */
  function parseHashKeyFast(rawKey) {
    const out = { hash: 0n, hashHex: '', bareHashHex: '' };
    return parseHashKeyInto(rawKey, out) ? out : null;
  }

  /**
   * Normalize a 64-bit shader/layout hash (`BigInt`, `0x...` hex string, bare hex string,
   * or non-negative safe integer) into an unsigned 64-bit `BigInt`.
   *
   * @param {bigint | string | number} hash
   * @returns {bigint}
   */
  function normalizeShaderHash(hash) {
    if (typeof hash === 'bigint') {
      if (hash < 0n || hash > U64_MAX) {
        throw new RangeError(`Shader hash out of u64 range: ${hash.toString()}`);
      }
      return hash;
    }

    if (typeof hash === 'number') {
      if (!Number.isInteger(hash) || !Number.isSafeInteger(hash) || hash < 0) {
        throw new RangeError(`Numeric shader hash must be a non-negative safe integer, got: ${hash}`);
      }
      return BigInt(hash);
    }

    if (typeof hash === 'string') {
      const len = hash.length;
      // Fast path for already-trimmed 0x+16 or bare 16 hex strings
      if (len === 18 && hash.charCodeAt(0) === 48 && (hash.charCodeAt(1) === 120 || hash.charCodeAt(1) === 88)) {
        const parsed = parseHexSliceToBigInt(hash, 2, 18);
        if (parsed !== null) return parsed;
      }
      const trimmed = hash.trim();
      const tLen = trimmed.length;
      const start =
        tLen >= 2 &&
        trimmed.charCodeAt(0) === 48 &&
        (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)
          ? 2
          : 0;
      const parsed = parseHexSliceToBigInt(trimmed, start, tLen);
      if (parsed === null) {
        throw new RangeError(`Invalid hex shader hash: ${JSON.stringify(hash)}`);
      }
      return parsed;
    }

    throw new TypeError('Shader hash must be a BigInt, hex string, or non-negative safe integer');
  }

  /**
   * Format a 64-bit hash as canonical `"0x"` + 16 lowercase hex digits,
   * matching `format_shader_hash` in `shaders/src/convert.rs`.
   *
   * @param {bigint | string | number} hash
   * @returns {string}
   */
  function formatShaderHash(hash) {
    if (isCanonicalLowerHex18(hash)) {
      return hash;
    }
    const value = normalizeShaderHash(hash);
    return `0x${value.toString(16).padStart(16, '0')}`;
  }

  function isHexString(str) {
    for (let i = 0; i < str.length; i += 1) {
      const code = str.charCodeAt(i);
      const isDigit = code >= 48 && code <= 57;
      const isLowerHex = code >= 97 && code <= 102;
      const isUpperHex = code >= 65 && code <= 70;
      if (!isDigit && !isLowerHex && !isUpperHex) {
        return false;
      }
    }
    return str.length > 0;
  }

  /**
   * Fast O(1) lookup by normalized 64-bit hash across `'0x...'` hex strings, bare 16-hex-char
   * keys, short/uppercase hex strings, `BigInt`, safe integers, and optional shader names.
   * Avoids regexes, `BigInt` allocations, and redundant `.toLowerCase()` calls on canonical keys.
   *
   * @param {unknown} query
   * @param {Map<string, any>} byHex
   * @param {Map<string, any>} byBareHex
   * @param {Map<bigint, any>} byHash
   * @param {Map<string, any> | null} [byName]
   * @returns {any}
   */
  function lookupByNormalizedHash(
    query,
    byHex,
    byBareHex,
    byHash,
    byName = null,
    bySafeInt = null
  ) {
    if (typeof query === 'string') {
      // Zero-allocation O(1) fast paths for already-canonical 0x+16 or bare 16-char lowercase keys.
      if (query.length === 18 && query.charCodeAt(0) === 48) {
        const c1 = query.charCodeAt(1);
        if (c1 === 120) {
          const direct = byHex.get(query);
          if (direct !== undefined) return direct;
          if (!hasAsciiUpper(query, 2, 18)) return undefined;
          return byHex.get(query.toLowerCase());
        }
        if (c1 === 88) {
          return byHex.get(query.toLowerCase());
        }
      }
      if (query.length === 16) {
        if (byName) {
          const named = byName.get(query);
          if (named !== undefined) return named;
        }
        const bareDirect = byBareHex.get(query);
        if (bareDirect !== undefined) return bareDirect;
        if (!hasAsciiUpper(query, 0, 16)) return undefined;
        return byBareHex.get(query.toLowerCase());
      }

      const trimmed = query.trim();
      const len = trimmed.length;
      if (len === 0) {
        return undefined;
      }

      if (len >= 2 && trimmed.charCodeAt(0) === 48 && (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)) {
        const bodyLen = len - 2;
        if (bodyLen === 16) {
          const body = trimmed.slice(2);
          return byBareHex.get(hasAsciiUpper(body, 0, 16) ? body.toLowerCase() : body);
        }
        if (bodyLen >= 1 && bodyLen < 16) {
          const body = trimmed.slice(2);
          if (isHexString(body)) {
            const lower = hasAsciiUpper(body, 0, bodyLen) ? body.toLowerCase() : body;
            return byBareHex.get(lower.padStart(16, '0'));
          }
        }
        return undefined;
      }

      // Check name/entry_point first so names like "fade" are not mistaken for bare hex.
      if (byName) {
        const named = byName.get(trimmed);
        if (named !== undefined) return named;
      }

      if (len === 16) {
        return byBareHex.get(hasAsciiUpper(trimmed, 0, 16) ? trimmed.toLowerCase() : trimmed);
      }
      if (len < 16 && isHexString(trimmed)) {
        const lower = hasAsciiUpper(trimmed, 0, len) ? trimmed.toLowerCase() : trimmed;
        return byBareHex.get(lower.padStart(16, '0'));
      }
      return undefined;
    }

    if (typeof query === 'bigint') {
      if (query >= 0n && query <= U64_MAX) {
        return byHash.get(query);
      }
      return undefined;
    }

    if (typeof query === 'number') {
      if (Number.isSafeInteger(query) && query >= 0) {
        if (bySafeInt !== null) {
          return bySafeInt.get(query);
        }
        return byHash.get(BigInt(query));
      }
      return undefined;
    }

    return undefined;
  }

  /**
   * Resolve a lazy error path (string or reusable parse scratch context) only when throwing.
   */
  function resolveErrPath(path, suffix) {
    let base;
    if (typeof path === 'string') {
      base = path;
    } else if (path && typeof path === 'object') {
      base = `${path.section}[${JSON.stringify(path.key)}]`;
      if (path.field !== null && path.field !== undefined) {
        base += `.${path.field}`;
        if (path.index >= 0) {
          base += `[${path.index}]`;
        }
      }
      if (path.sub !== null && path.sub !== undefined) {
        base += `.${path.sub}`;
      }
    } else {
      base = '';
    }
    return suffix ? (base ? `${base}${suffix}` : suffix) : base;
  }

  /**
   * Fast JSON string quoting avoiding `JSON.stringify` on standard ASCII reflection tokens
   * (enums, formats, identifiers) while remaining 100% RFC-8259 identical for all strings.
   */
  function quoteJsonString(val) {
    if (typeof val !== 'string') {
      return String(val);
    }
    const len = val.length;
    for (let i = 0; i < len; i += 1) {
      const code = val.charCodeAt(i);
      if (code < 0x20 || code === 0x22 || code === 0x5c || (code >= 0xd800 && code <= 0xdfff)) {
        return JSON.stringify(val);
      }
    }
    return `"${val}"`;
  }

  function getLayoutMemberKindTag(entry) {
    if (entry.buffer !== undefined) return 'buffer';
    if (entry.sampler !== undefined) return 'sampler';
    if (entry.texture !== undefined) return 'texture';
    if (entry.storageTexture !== undefined) return 'storageTexture';
    if (entry.externalTexture !== undefined) return 'externalTexture';
    return null;
  }

  function serializeLayoutMemberJson(entry) {
    if (entry.buffer) {
      const b = entry.buffer;
      return `"buffer":{"type":${quoteJsonString(b.type)},"hasDynamicOffset":${Boolean(
        b.hasDynamicOffset
      )},"minBindingSize":${b.minBindingSize || 0}}`;
    }
    if (entry.sampler) {
      return `"sampler":{"type":${quoteJsonString(entry.sampler.type)}}`;
    }
    if (entry.texture) {
      const t = entry.texture;
      return `"texture":{"sampleType":${quoteJsonString(t.sampleType)},"viewDimension":${quoteJsonString(
        t.viewDimension
      )},"multisampled":${Boolean(t.multisampled)}}`;
    }
    if (entry.storageTexture) {
      const st = entry.storageTexture;
      return `"storageTexture":{"access":${quoteJsonString(st.access)},"format":${quoteJsonString(
        st.format
      )},"viewDimension":${quoteJsonString(st.viewDimension)}}`;
    }
    if (entry.externalTexture) {
      return '"externalTexture":{}';
    }
    return '"unknown":{}';
  }

  function serializeLayoutEntryJson(entry) {
    return `{"binding":${entry.binding},"visibility":${entry.visibility},${serializeLayoutMemberJson(entry)}}`;
  }

  /**
   * Compute canonical S6 FNV-1a 64-bit content hash for a `GPUBindGroupLayoutDescriptor`,
   * matching `BindGroupLayoutDesc::content_hash()` in `shaders/src/reflect.rs`.
   *
   * @param {{ entries: Array<object> }} descriptor
   * @returns {string} Canonical `0x...` hash hex
   */
  function computeBindGroupLayoutHash(descriptor) {
    if (!descriptor || !Array.isArray(descriptor.entries)) {
      throw new TypeError('computeBindGroupLayoutHash requires a descriptor with an entries array');
    }
    const rawEntries = descriptor.entries;
    const n = rawEntries.length;
    if (n === 0) {
      return EMPTY_BGL_HASH_HEX;
    }
    if (n === 1) {
      return fnv1a64StringToHex(`bgl:[${serializeLayoutEntryJson(rawEntries[0])}]`);
    }
    let entries = rawEntries;
    for (let i = 1; i < n; i += 1) {
      if (rawEntries[i].binding < rawEntries[i - 1].binding) {
        entries = rawEntries.slice().sort((a, b) => a.binding - b.binding);
        break;
      }
    }
    let canonical = `bgl:[${serializeLayoutEntryJson(entries[0])}`;
    for (let i = 1; i < n; i += 1) {
      canonical += `,${serializeLayoutEntryJson(entries[i])}`;
    }
    canonical += ']';
    return fnv1a64StringToHex(canonical);
  }

  /**
   * Compute canonical S6 FNV-1a 64-bit content hash for a pipeline layout's ordered BGL IDs,
   * matching `PipelineLayoutDesc::content_hash()` in `shaders/src/reflect.rs`.
   *
   * @param {Array<bigint | string | number>} bglIds
   * @returns {string} Canonical `0x...` hash hex
   */
  function computePipelineLayoutHash(bglIds) {
    if (!Array.isArray(bglIds)) {
      throw new TypeError('computePipelineLayoutHash requires an array of bind group layout IDs');
    }
    const n = bglIds.length;
    if (n === 0) {
      return EMPTY_PL_HASH_HEX;
    }
    let payload = `pl:[${formatShaderHash(bglIds[0])}`;
    for (let i = 1; i < n; i += 1) {
      payload += `,${formatShaderHash(bglIds[i])}`;
    }
    payload += ']';
    return fnv1a64StringToHex(payload);
  }


  const STAGE_REFLECTION_KIND_MAP = Object.freeze({
    uniform: 'uniform',
    storage: 'storage',
    read_only_storage: 'read_only_storage',
    'read-only-storage': 'read_only_storage',
    texture: 'texture',
    texture_2d: 'texture',
    storage_texture: 'storage_texture',
    'storage-texture': 'storage_texture',
    storagetexture: 'storage_texture',
    sampler: 'sampler',
    comparison_sampler: 'comparison_sampler',
    'comparison-sampler': 'comparison_sampler',
    sampler_comparison: 'comparison_sampler',
  });

  // Null-prototype internal lookup table avoiding hasOwnProperty calls on every sidecar binding.
  const KIND_LOOKUP = Object.assign(Object.create(null), STAGE_REFLECTION_KIND_MAP);

  function normalizeDiagnosticStage(rawStage) {
    if (rawStage === 'vertex' || rawStage === 'fragment' || rawStage === 'compute') {
      return rawStage;
    }
    if (rawStage === 'pixel') {
      return 'fragment';
    }
    if (typeof rawStage !== 'string') {
      return null;
    }
    const lower = rawStage.trim().toLowerCase();
    if (lower === 'pixel') return 'fragment';
    if (lower === 'vertex' || lower === 'fragment' || lower === 'compute') return lower;
    return null;
  }

  function cloneLayoutEntry(entry) {
    const out = {
      binding: entry.binding,
      visibility: entry.visibility,
    };
    if (entry.buffer) {
      out.buffer = {
        type: entry.buffer.type,
        hasDynamicOffset: Boolean(entry.buffer.hasDynamicOffset),
        minBindingSize: entry.buffer.minBindingSize,
      };
    } else if (entry.sampler) {
      out.sampler = { type: entry.sampler.type };
    } else if (entry.texture) {
      out.texture = {
        sampleType: entry.texture.sampleType,
        viewDimension: entry.texture.viewDimension,
        multisampled: Boolean(entry.texture.multisampled),
      };
    } else if (entry.storageTexture) {
      out.storageTexture = {
        access: entry.storageTexture.access,
        format: entry.storageTexture.format,
        viewDimension: entry.storageTexture.viewDimension,
      };
    } else if (entry.externalTexture) {
      out.externalTexture = {};
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // S6 Reflection Manifest Parsing & Validation
  // ---------------------------------------------------------------------------

  function validateHashKeyInto(rawKey, path, out) {
    if (parseHashKeyInto(rawKey, out)) {
      return out;
    }
    try {
      const hash = normalizeShaderHash(rawKey);
      const hashHex = formatShaderHash(hash);
      out.hash = hash;
      out.hashHex = hashHex;
      out.bareHashHex = hashHex.slice(2);
      return out;
    } catch (err) {
      throw new ManifestValidationError(
        `invalid 64-bit hex hash ${JSON.stringify(rawKey)}: ${err.message}`,
        resolveErrPath(path)
      );
    }
  }

  function validateHashKey(rawKey, path) {
    const out = { hash: 0n, hashHex: '', bareHashHex: '' };
    return validateHashKeyInto(rawKey, path, out);
  }

  function validateStageName(rawStage, path) {
    if (rawStage === 'vertex' || rawStage === 'fragment' || rawStage === 'compute') {
      return rawStage;
    }
    if (typeof rawStage !== 'string') {
      throw new ManifestValidationError(
        'stage must be a string ("vertex", "fragment", or "compute")',
        resolveErrPath(path)
      );
    }
    const lower = rawStage.trim().toLowerCase();
    if (!hasOwn(STAGE_TO_VISIBILITY, lower)) {
      throw new ManifestValidationError(
        `unsupported shader stage ${JSON.stringify(rawStage)} (expected "vertex", "fragment", or "compute")`,
        resolveErrPath(path)
      );
    }
    return lower;
  }

  function normalizeLayoutEntry(raw, path, fallbackVisibility) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('layout entry must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(raw.binding)) {
      throw new ManifestValidationError(
        `invalid binding index ${JSON.stringify(raw.binding)}`,
        resolveErrPath(path, '.binding')
      );
    }

    let visibility = raw.visibility;
    if (visibility === undefined && fallbackVisibility !== undefined) {
      visibility = fallbackVisibility;
    }
    if (
      typeof visibility !== 'number' ||
      !Number.isInteger(visibility) ||
      visibility < 1 ||
      (visibility & ~VALID_VISIBILITY_MASK) !== 0
    ) {
      throw new ManifestValidationError(
        `invalid visibility bitmask ${JSON.stringify(raw.visibility)} (expected integer bitmask in 1..${VALID_VISIBILITY_MASK})`,
        resolveErrPath(path, '.visibility')
      );
    }

    // Accept camelCase (exact S6 JSON) and snake_case aliases if passed from manual objects.
    const rawBuffer = raw.buffer;
    const rawSampler = raw.sampler;
    const rawTexture = raw.texture;
    const rawStorageTexture = raw.storageTexture !== undefined ? raw.storageTexture : raw.storage_texture;
    const rawExternalTexture = raw.externalTexture !== undefined ? raw.externalTexture : raw.external_texture;

    let member = null;
    let memberCount = 0;
    if (rawBuffer !== undefined) {
      member = 'buffer';
      memberCount += 1;
    }
    if (rawSampler !== undefined) {
      member = 'sampler';
      memberCount += 1;
    }
    if (rawTexture !== undefined) {
      member = 'texture';
      memberCount += 1;
    }
    if (rawStorageTexture !== undefined) {
      member = 'storageTexture';
      memberCount += 1;
    }
    if (rawExternalTexture !== undefined) {
      member = 'externalTexture';
      memberCount += 1;
    }

    if (memberCount !== 1) {
      const presentMembers = [];
      if (rawBuffer !== undefined) presentMembers.push('buffer');
      if (rawSampler !== undefined) presentMembers.push('sampler');
      if (rawTexture !== undefined) presentMembers.push('texture');
      if (rawStorageTexture !== undefined) presentMembers.push('storageTexture');
      if (rawExternalTexture !== undefined) presentMembers.push('externalTexture');
      throw new ManifestValidationError(
        `layout entry must define exactly one resource member (buffer, sampler, texture, storageTexture, or externalTexture), found [${presentMembers.join(', ')}]`,
        resolveErrPath(path)
      );
    }

    const entry = {
      binding: raw.binding,
      visibility,
    };

    if (member === 'buffer') {
      if (!isPlainObject(rawBuffer)) {
        throw new ManifestValidationError('buffer layout must be an object', resolveErrPath(path, '.buffer'));
      }
      const type = rawBuffer.type !== undefined ? rawBuffer.type : 'uniform';
      if (typeof type !== 'string' || !VALID_BUFFER_TYPES.has(type)) {
        throw new ManifestValidationError(
          `invalid buffer type ${JSON.stringify(rawBuffer.type)}`,
          resolveErrPath(path, '.buffer.type')
        );
      }
      const rawDyn =
        rawBuffer.hasDynamicOffset !== undefined
          ? rawBuffer.hasDynamicOffset
          : rawBuffer.has_dynamic_offset;
      if (rawDyn !== undefined && typeof rawDyn !== 'boolean') {
        throw new ManifestValidationError(
          'hasDynamicOffset must be a boolean',
          resolveErrPath(path, '.buffer.hasDynamicOffset')
        );
      }
      const rawMinSize =
        rawBuffer.minBindingSize !== undefined
          ? rawBuffer.minBindingSize
          : rawBuffer.min_binding_size;
      let minBindingSize = 0;
      if (rawMinSize !== undefined) {
        if (typeof rawMinSize !== 'number' || !Number.isSafeInteger(rawMinSize) || rawMinSize < 0) {
          throw new ManifestValidationError(
            `minBindingSize must be a non-negative integer, got ${JSON.stringify(rawMinSize)}`,
            resolveErrPath(path, '.buffer.minBindingSize')
          );
        }
        minBindingSize = rawMinSize;
      }
      entry.buffer = {
        type,
        hasDynamicOffset: Boolean(rawDyn),
        minBindingSize,
      };
    } else if (member === 'sampler') {
      if (!isPlainObject(rawSampler)) {
        throw new ManifestValidationError('sampler layout must be an object', resolveErrPath(path, '.sampler'));
      }
      const type = rawSampler.type !== undefined ? rawSampler.type : 'filtering';
      if (typeof type !== 'string' || !VALID_SAMPLER_TYPES.has(type)) {
        throw new ManifestValidationError(
          `invalid sampler type ${JSON.stringify(rawSampler.type)}`,
          resolveErrPath(path, '.sampler.type')
        );
      }
      entry.sampler = { type };
    } else if (member === 'texture') {
      if (!isPlainObject(rawTexture)) {
        throw new ManifestValidationError('texture layout must be an object', resolveErrPath(path, '.texture'));
      }
      const sampleType =
        rawTexture.sampleType !== undefined
          ? rawTexture.sampleType
          : rawTexture.sample_type !== undefined
            ? rawTexture.sample_type
            : 'float';
      if (typeof sampleType !== 'string' || !VALID_TEXTURE_SAMPLE_TYPES.has(sampleType)) {
        throw new ManifestValidationError(
          `invalid texture sampleType ${JSON.stringify(sampleType)}`,
          resolveErrPath(path, '.texture.sampleType')
        );
      }
      const viewDimension =
        rawTexture.viewDimension !== undefined
          ? rawTexture.viewDimension
          : rawTexture.view_dimension !== undefined
            ? rawTexture.view_dimension
            : '2d';
      if (typeof viewDimension !== 'string' || !VALID_TEXTURE_VIEW_DIMENSIONS.has(viewDimension)) {
        throw new ManifestValidationError(
          `invalid texture viewDimension ${JSON.stringify(viewDimension)}`,
          resolveErrPath(path, '.texture.viewDimension')
        );
      }
      if (rawTexture.multisampled !== undefined && typeof rawTexture.multisampled !== 'boolean') {
        throw new ManifestValidationError(
          'multisampled must be a boolean',
          resolveErrPath(path, '.texture.multisampled')
        );
      }
      const multisampled = Boolean(rawTexture.multisampled);
      if (multisampled && viewDimension !== '2d') {
        throw new ManifestValidationError(
          `multisampled texture must have viewDimension "2d", got ${JSON.stringify(viewDimension)}`,
          resolveErrPath(path, '.texture')
        );
      }
      entry.texture = { sampleType, viewDimension, multisampled };
    } else if (member === 'storageTexture') {
      if (!isPlainObject(rawStorageTexture)) {
        throw new ManifestValidationError(
          'storageTexture layout must be an object',
          resolveErrPath(path, '.storageTexture')
        );
      }
      const access = rawStorageTexture.access !== undefined ? rawStorageTexture.access : 'write-only';
      if (typeof access !== 'string' || !VALID_STORAGE_TEXTURE_ACCESS.has(access)) {
        throw new ManifestValidationError(
          `invalid storageTexture access ${JSON.stringify(access)}`,
          resolveErrPath(path, '.storageTexture.access')
        );
      }
      const format = rawStorageTexture.format;
      if (typeof format !== 'string' || format.length === 0) {
        throw new ManifestValidationError(
          'storageTexture format must be a non-empty string',
          resolveErrPath(path, '.storageTexture.format')
        );
      }
      const viewDimension =
        rawStorageTexture.viewDimension !== undefined
          ? rawStorageTexture.viewDimension
          : rawStorageTexture.view_dimension !== undefined
            ? rawStorageTexture.view_dimension
            : '2d';
      if (
        typeof viewDimension !== 'string' ||
        !VALID_STORAGE_TEXTURE_VIEW_DIMENSIONS.has(viewDimension)
      ) {
        throw new ManifestValidationError(
          `invalid storageTexture viewDimension ${JSON.stringify(viewDimension)}`,
          resolveErrPath(path, '.storageTexture.viewDimension')
        );
      }
      entry.storageTexture = { access, format, viewDimension };
    } else if (member === 'externalTexture') {
      if (!isPlainObject(rawExternalTexture)) {
        throw new ManifestValidationError(
          'externalTexture layout must be an object',
          resolveErrPath(path, '.externalTexture')
        );
      }
      entry.externalTexture = {};
    }

    return entry;
  }

  function parseRegisterConvention(raw) {
    if (raw === undefined || raw === null) {
      return { source: 'dxc-spirv', shifts: { b: 0, t: 0, u: 0, s: 0 } };
    }
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('register_convention must be an object', 'register_convention');
    }
    const source = raw.source !== undefined ? raw.source : 'dxc-spirv';
    if (typeof source !== 'string' || source.length === 0) {
      throw new ManifestValidationError('source must be a non-empty string', 'register_convention.source');
    }
    const shiftsRaw = raw.shifts !== undefined ? raw.shifts : {};
    if (!isPlainObject(shiftsRaw)) {
      throw new ManifestValidationError('shifts must be an object', 'register_convention.shifts');
    }
    const shifts = { b: 0, t: 0, u: 0, s: 0 };
    for (let i = 0; i < REGISTER_SHIFT_KEYS.length; i += 1) {
      const key = REGISTER_SHIFT_KEYS[i];
      if (shiftsRaw[key] !== undefined) {
        if (!isNonNegativeInt(shiftsRaw[key])) {
          throw new ManifestValidationError(
            `shift must be a non-negative uint32 integer, got ${JSON.stringify(shiftsRaw[key])}`,
            `register_convention.shifts.${key}`
          );
        }
        shifts[key] = shiftsRaw[key];
      }
    }
    return { source, shifts };
  }

  function parseHeapBindingSource(kind, rawHeap, path, subPrefix) {
    if (!isPlainObject(rawHeap)) {
      throw new ManifestValidationError(
        kind === 'resource_heap' ? `${kind} must be an object or true` : `${kind} must be an object`,
        resolveErrPath(path, subPrefix)
      );
    }
    if (!isNonNegativeInt(rawHeap.base_user_sgpr)) {
      throw new ManifestValidationError(
        `${kind}.base_user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawHeap.base_user_sgpr)}`,
        resolveErrPath(path, `${subPrefix}.base_user_sgpr`)
      );
    }
    if (!isNonNegativeInt(rawHeap.stride) || rawHeap.stride <= 0) {
      throw new ManifestValidationError(
        `${kind}.stride must be a positive uint32 safe integer (> 0), got ${JSON.stringify(rawHeap.stride)}`,
        resolveErrPath(path, `${subPrefix}.stride`)
      );
    }
    if (!isPlainObject(rawHeap.index)) {
      throw new ManifestValidationError(
        `${kind}.index must be an object with user_sgpr and shift`,
        resolveErrPath(path, `${subPrefix}.index`)
      );
    }
    if (!isNonNegativeInt(rawHeap.index.user_sgpr)) {
      throw new ManifestValidationError(
        `${kind}.index.user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawHeap.index.user_sgpr)}`,
        resolveErrPath(path, `${subPrefix}.index.user_sgpr`)
      );
    }
    if (!isNonNegativeInt(rawHeap.index.shift) || rawHeap.index.shift > MAX_HEAP_INDEX_SHIFT) {
      throw new ManifestValidationError(
        `${kind}.index.shift must be an integer in 0..${MAX_HEAP_INDEX_SHIFT}, got ${JSON.stringify(rawHeap.index.shift)}`,
        resolveErrPath(path, `${subPrefix}.index.shift`)
      );
    }
    return {
      kind,
      baseUserSgpr: rawHeap.base_user_sgpr,
      stride: rawHeap.stride,
      indexUserSgpr: rawHeap.index.user_sgpr,
      indexShift: rawHeap.index.shift,
    };
  }

  function parseInlineSamplerBindingSource(rawInlineSampler, path, subPrefix) {
    if (!isPlainObject(rawInlineSampler)) {
      throw new ManifestValidationError(
        'inline_sampler must be an object',
        resolveErrPath(path, subPrefix)
      );
    }
    const rawWords = rawInlineSampler.sdwords;
    if (!Array.isArray(rawWords) || rawWords.length !== INLINE_SAMPLER_SDWORD_COUNT) {
      throw new ManifestValidationError(
        `inline_sampler.sdwords must be an array of ${INLINE_SAMPLER_SDWORD_COUNT} unsigned 32-bit integers`,
        resolveErrPath(path, `${subPrefix}.sdwords`)
      );
    }
    const sdwords = new Array(INLINE_SAMPLER_SDWORD_COUNT);
    for (let i = 0; i < INLINE_SAMPLER_SDWORD_COUNT; i += 1) {
      const w = rawWords[i];
      if (!isNonNegativeInt(w)) {
        throw new ManifestValidationError(
          `inline_sampler.sdwords[${i}] must be an unsigned 32-bit integer (0..0xFFFFFFFF), got ${JSON.stringify(w)}`,
          resolveErrPath(path, `${subPrefix}.sdwords[${i}]`)
        );
      }
      sdwords[i] = w;
    }
    return {
      kind: 'inline_sampler',
      sdwords,
    };
  }

  function parseCbvDwordSpec(rawBody, path, subPrefix, allowCbvIndexOffset = true) {
    if (!isPlainObject(rawBody)) {
      throw new ManifestValidationError(
        'CBV dword descriptor must be an object',
        resolveErrPath(path, subPrefix)
      );
    }
    const rawCbv = rawBody.cbv;
    if (!isPlainObject(rawCbv)) {
      throw new ManifestValidationError(
        'cbv must be an object',
        resolveErrPath(path, `${subPrefix}.cbv`)
      );
    }
    if (!isNonNegativeInt(rawCbv.user_sgpr)) {
      throw new ManifestValidationError(
        `cbv.user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawCbv.user_sgpr)}`,
        resolveErrPath(path, `${subPrefix}.cbv.user_sgpr`)
      );
    }
    if (hasOwn(rawCbv, 'root_descriptor') && typeof rawCbv.root_descriptor !== 'boolean') {
      throw new ManifestValidationError(
        'cbv.root_descriptor must be a boolean',
        resolveErrPath(path, `${subPrefix}.cbv.root_descriptor`)
      );
    }
    if (hasOwn(rawCbv, 'root_constants') && typeof rawCbv.root_constants !== 'boolean') {
      throw new ManifestValidationError(
        'cbv.root_constants must be a boolean',
        resolveErrPath(path, `${subPrefix}.cbv.root_constants`)
      );
    }
    const isRootDesc = rawCbv.root_descriptor === true;
    const isRootConsts = rawCbv.root_constants === true;
    const hasTableOff = hasOwn(rawCbv, 'table_byte_offset') && rawCbv.table_byte_offset !== undefined;
    const modeCount = (isRootDesc ? 1 : 0) + (isRootConsts ? 1 : 0) + (hasTableOff ? 1 : 0);
    if (modeCount !== 1) {
      throw new ManifestValidationError(
        'cbv must specify exactly one of root_descriptor: true, root_constants: true, or table_byte_offset',
        resolveErrPath(path, `${subPrefix}.cbv`)
      );
    }
    let cbv;
    if (isRootDesc) {
      cbv = { kind: 'root_descriptor', userSgpr: rawCbv.user_sgpr };
    } else if (isRootConsts) {
      cbv = { kind: 'root_constants', userSgpr: rawCbv.user_sgpr };
    } else {
      if (!isNonNegativeInt(rawCbv.table_byte_offset)) {
        throw new ManifestValidationError(
          `cbv.table_byte_offset must be a non-negative uint32 safe integer, got ${JSON.stringify(rawCbv.table_byte_offset)}`,
          resolveErrPath(path, `${subPrefix}.cbv.table_byte_offset`)
        );
      }
      cbv = {
        kind: 'table',
        userSgpr: rawCbv.user_sgpr,
        tableByteOffset: rawCbv.table_byte_offset,
      };
    }

    if (!isNonNegativeInt(rawBody.byte_offset) || rawBody.byte_offset % 4 !== 0) {
      throw new ManifestValidationError(
        `byte_offset must be a dword-aligned non-negative uint32 integer, got ${JSON.stringify(rawBody.byte_offset)}`,
        resolveErrPath(path, `${subPrefix}.byte_offset`)
      );
    }
    let bitOffset = 0;
    if (rawBody.bit_offset !== undefined && rawBody.bit_offset !== null) {
      if (!isNonNegativeInt(rawBody.bit_offset) || rawBody.bit_offset > MAX_HEAP_INDEX_SHIFT) {
        throw new ManifestValidationError(
          `bit_offset must be an integer in 0..${MAX_HEAP_INDEX_SHIFT}, got ${JSON.stringify(rawBody.bit_offset)}`,
          resolveErrPath(path, `${subPrefix}.bit_offset`)
        );
      }
      bitOffset = rawBody.bit_offset;
    }
    let mask = U32_MAX;
    if (rawBody.mask !== undefined && rawBody.mask !== null) {
      if (!isNonNegativeInt(rawBody.mask) || rawBody.mask === 0) {
        throw new ManifestValidationError(
          `mask must be a non-zero uint32 integer, got ${JSON.stringify(rawBody.mask)}`,
          resolveErrPath(path, `${subPrefix}.mask`)
        );
      }
      mask = rawBody.mask;
    }
    const rawIndexOffset =
      rawBody.index_offset !== undefined ? rawBody.index_offset : rawBody.indexOffset;
    const rawCbvIndexOffset =
      rawBody.cbv_index_offset !== undefined ? rawBody.cbv_index_offset : rawBody.cbvIndexOffset;
    const hasIndexOffset = rawIndexOffset !== undefined;
    const hasCbvIndexOffset = rawCbvIndexOffset !== undefined;

    if (hasCbvIndexOffset && !allowCbvIndexOffset) {
      throw new ManifestValidationError(
        'cbv_index_offset cannot be nested (max depth 1)',
        resolveErrPath(path, `${subPrefix}.cbv_index_offset`)
      );
    }
    if (hasIndexOffset && hasCbvIndexOffset) {
      throw new ManifestValidationError(
        'index_offset and cbv_index_offset are mutually exclusive',
        resolveErrPath(path, subPrefix)
      );
    }

    let indexOffset = null;
    if (hasIndexOffset) {
      if (!isPlainObject(rawIndexOffset)) {
        throw new ManifestValidationError(
          'index_offset must be an object with user_sgpr and stride',
          resolveErrPath(path, `${subPrefix}.index_offset`)
        );
      }
      const rawIdxSgpr =
        rawIndexOffset.user_sgpr !== undefined
          ? rawIndexOffset.user_sgpr
          : rawIndexOffset.userSgpr;
      if (!isNonNegativeInt(rawIdxSgpr)) {
        throw new ManifestValidationError(
          `index_offset.user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawIdxSgpr)}`,
          resolveErrPath(path, `${subPrefix}.index_offset.user_sgpr`)
        );
      }
      const rawIdxStride = rawIndexOffset.stride;
      if (!isValidCbvIndexStride(rawIdxStride)) {
        throw new ManifestValidationError(
          `index_offset.stride must be 1 or a positive dword-aligned (multiple of 4) uint32 safe integer, got ${JSON.stringify(rawIdxStride)}`,
          resolveErrPath(path, `${subPrefix}.index_offset.stride`)
        );
      }
      indexOffset = {
        userSgpr: rawIdxSgpr,
        user_sgpr: rawIdxSgpr,
        stride: rawIdxStride,
      };
    }

    let cbvIndexOffset = null;
    if (hasCbvIndexOffset) {
      if (!isPlainObject(rawCbvIndexOffset)) {
        throw new ManifestValidationError(
          'cbv_index_offset must be an object with cbv, byte_offset, and stride',
          resolveErrPath(path, `${subPrefix}.cbv_index_offset`)
        );
      }
      const outerSpec = parseCbvDwordSpec(
        rawCbvIndexOffset,
        path,
        `${subPrefix}.cbv_index_offset`,
        false
      );
      const rawOuterStride = rawCbvIndexOffset.stride;
      if (!isValidCbvIndexStride(rawOuterStride)) {
        throw new ManifestValidationError(
          `cbv_index_offset.stride must be 1 or a positive dword-aligned (multiple of 4) uint32 safe integer, got ${JSON.stringify(rawOuterStride)}`,
          resolveErrPath(path, `${subPrefix}.cbv_index_offset.stride`)
        );
      }
      cbvIndexOffset = {
        cbv: outerSpec.cbv,
        byteOffset: outerSpec.byteOffset,
        bitOffset: outerSpec.bitOffset,
        mask: outerSpec.mask,
        stride: rawOuterStride,
      };
      if (outerSpec.indexOffset !== undefined) {
        cbvIndexOffset.indexOffset = outerSpec.indexOffset;
        cbvIndexOffset.index_offset = outerSpec.indexOffset;
      }
    }

    const spec = {
      cbv,
      byteOffset: rawBody.byte_offset,
      bitOffset,
      mask,
    };
    if (indexOffset !== null) {
      spec.indexOffset = indexOffset;
      spec.index_offset = indexOffset;
    }
    if (cbvIndexOffset !== null) {
      spec.cbvIndexOffset = cbvIndexOffset;
      spec.cbv_index_offset = cbvIndexOffset;
    }
    return spec;
  }

  function parseCbvIndexedHeapBindingSource(kind, rawBody, path, subPrefix) {
    if (!isPlainObject(rawBody)) {
      throw new ManifestValidationError(`${kind} must be an object`, resolveErrPath(path, subPrefix));
    }
    const spec = parseCbvDwordSpec(rawBody, path, subPrefix);
    if (!isNonNegativeInt(rawBody.shift) || rawBody.shift > MAX_HEAP_INDEX_SHIFT) {
      throw new ManifestValidationError(
        `${kind}.shift must be an integer in 0..${MAX_HEAP_INDEX_SHIFT}, got ${JSON.stringify(rawBody.shift)}`,
        resolveErrPath(path, `${subPrefix}.shift`)
      );
    }
    let stride = 0;
    if (rawBody.stride !== undefined && rawBody.stride !== null) {
      if (!isNonNegativeInt(rawBody.stride)) {
        throw new ManifestValidationError(
          `${kind}.stride must be a non-negative uint32 integer, got ${JSON.stringify(rawBody.stride)}`,
          resolveErrPath(path, `${subPrefix}.stride`)
        );
      }
      stride = rawBody.stride;
    }
    const out = {
      kind,
      cbv: spec.cbv,
      userSgpr: spec.cbv.userSgpr,
      byteOffset: spec.byteOffset,
      bitOffset: spec.bitOffset,
      mask: spec.mask,
      shift: rawBody.shift,
      stride,
    };
    if (spec.cbv.kind === 'table') {
      out.tableByteOffset = spec.cbv.tableByteOffset;
    }
    if (spec.indexOffset !== undefined) {
      out.indexOffset = spec.indexOffset;
      out.index_offset = spec.indexOffset;
    }
    if (spec.cbvIndexOffset !== undefined) {
      out.cbvIndexOffset = spec.cbvIndexOffset;
      out.cbv_index_offset = spec.cbvIndexOffset;
    }
    return out;
  }

  function parseLaneIndexedHeapBindingSource(kind, rawBody, path, subPrefix) {
    if (!isPlainObject(rawBody)) {
      throw new ManifestValidationError(`${kind} must be an object`, resolveErrPath(path, subPrefix));
    }
    if (
      !isNonNegativeInt(rawBody.max_count) ||
      rawBody.max_count < 1 ||
      rawBody.max_count > MAX_LANE_INDEXED_WINDOW
    ) {
      throw new ManifestValidationError(
        `${kind}.max_count must be an integer in 1..${MAX_LANE_INDEXED_WINDOW}, got ${JSON.stringify(rawBody.max_count)}`,
        resolveErrPath(path, `${subPrefix}.max_count`)
      );
    }
    if (!isNonNegativeInt(rawBody.shift) || rawBody.shift > MAX_HEAP_INDEX_SHIFT) {
      throw new ManifestValidationError(
        `${kind}.shift must be an integer in 0..${MAX_HEAP_INDEX_SHIFT}, got ${JSON.stringify(rawBody.shift)}`,
        resolveErrPath(path, `${subPrefix}.shift`)
      );
    }
    let stride = 0;
    if (rawBody.stride !== undefined && rawBody.stride !== null) {
      if (!isNonNegativeInt(rawBody.stride)) {
        throw new ManifestValidationError(
          `${kind}.stride must be a non-negative uint32 integer, got ${JSON.stringify(rawBody.stride)}`,
          resolveErrPath(path, `${subPrefix}.stride`)
        );
      }
      stride = rawBody.stride;
    }
    let windowBase = null;
    if (rawBody.window_base !== undefined && rawBody.window_base !== null) {
      windowBase = parseCbvDwordSpec(rawBody.window_base, path, `${subPrefix}.window_base`);
    }
    return {
      kind,
      maxCount: rawBody.max_count,
      shift: rawBody.shift,
      stride,
      hasWindowBase: windowBase !== null,
      windowBase,
    };
  }

  function parseMeshOutputLayout(rawMesh, path) {
    if (!isPlainObject(rawMesh)) {
      throw new ManifestValidationError('mesh_output must be an object', resolveErrPath(path));
    }
    const maxVertices =
      rawMesh.max_vertices !== undefined ? rawMesh.max_vertices : rawMesh.maxVertices;
    const maxPrimitives =
      rawMesh.max_primitives !== undefined ? rawMesh.max_primitives : rawMesh.maxPrimitives;
    const vertexWords =
      rawMesh.vertex_words !== undefined ? rawMesh.vertex_words : rawMesh.vertexWords;
    const maxVertexWords = 4 + 4 * MAX_MESH_ATTRIBUTES;

    if (!isNonNegativeInt(maxVertices) || maxVertices < 1 || maxVertices > MAX_MESH_VERTICES) {
      throw new ManifestValidationError(
        `mesh_output.max_vertices must be an integer in 1..${MAX_MESH_VERTICES}, got ${JSON.stringify(maxVertices)}`,
        resolveErrPath(path, '.max_vertices')
      );
    }
    if (!isNonNegativeInt(maxPrimitives) || maxPrimitives < 1 || maxPrimitives > MAX_MESH_PRIMITIVES) {
      throw new ManifestValidationError(
        `mesh_output.max_primitives must be an integer in 1..${MAX_MESH_PRIMITIVES}, got ${JSON.stringify(maxPrimitives)}`,
        resolveErrPath(path, '.max_primitives')
      );
    }
    if (
      !isNonNegativeInt(vertexWords) ||
      vertexWords < 4 ||
      vertexWords % 4 !== 0 ||
      vertexWords > maxVertexWords
    ) {
      throw new ManifestValidationError(
        `mesh_output.vertex_words must be 4 + 4 * n (4..${maxVertexWords}), got ${JSON.stringify(vertexWords)}`,
        resolveErrPath(path, '.vertex_words')
      );
    }
    return Object.freeze({
      maxVertices,
      maxPrimitives,
      vertexWords,
      max_vertices: maxVertices,
      max_primitives: maxPrimitives,
      vertex_words: vertexWords,
    });
  }

  /**
   * Parse and normalize a binding `source` entry matching `WgslBindingSource` in
   * `shaders/src/rdna2_to_wgsl.rs`, `runtime/gpu/stage_reflection.cpp` (v1/v2/v3), and
   * `tools/stage_reflection_sidecar.py`:
   * - `{"sampler_heap": {"base_user_sgpr", "stride", "index": {"user_sgpr", "shift"}}}`
   * - `{"resource_heap": {"base_user_sgpr", "stride", "index": {"user_sgpr", "shift"}}}`
   * - `{"resource_heap": true}` (or `{"user_sgpr", "resource_heap": true}`)
   * - `{"cbv_indexed_resource_heap" | "cbv_indexed_sampler_heap": {"cbv", "byte_offset", "shift", "bit_offset"?, "mask"?, "stride"?, "index_offset"?: {"user_sgpr", "stride"} | "cbv_index_offset"?: {"cbv", "byte_offset", "bit_offset"?, "mask"?, "stride", "index_offset"?}}}`
   * - `{"lane_indexed_resource_heap" | "lane_indexed_sampler_heap": {"max_count", "shift", "stride"?, "window_base"?: {"cbv", "byte_offset", "bit_offset"?, "mask"?, "index_offset"? | "cbv_index_offset"?}}}`
   * - `{"inline_sampler": {"sdwords": [d0, d1, d2, d3]}}`
   * - `{"unresolved": true | "<reason>"}` (version >= 3; rejected for writable `storage` / `storage_texture`)
   * - `{"rt_arena": true}` (group 3, bindings 16..21)
   * - `{"user_sgpr", "table_byte_offset"}`
   * - `{"user_sgpr", "root_constants": true}`
   * - `{"user_sgpr", "root_descriptor": true, "table_byte_offset"? (v2+)}`
   * - `{"static_sampler": <u32>}`
   *
   * Returns `null` when `rawSource` is `undefined` or `null`.
   *
   * @param {unknown} rawSource
   * @param {string | object} [path]
   * @param {{ version?: number, bindingKind?: string | null }} [options]
   * @returns {object | null}
   */
  function parseBindingSourceInternal(rawSource, path, options, intSourcePool, sourcePool) {
    if (rawSource === undefined || rawSource === null) {
      return null;
    }
    if (!isPlainObject(rawSource)) {
      throw new ManifestValidationError('binding source must be an object or null', resolveErrPath(path));
    }

    const version =
      options && typeof options.version === 'number'
        ? options.version
        : STAGE_REFLECTION_MAX_VERSION;
    const bindingKind =
      options && typeof options.bindingKind === 'string' ? options.bindingKind : null;

    // Single-pass bitmask scan over present keys instead of 14 unconditional hasOwnProperty calls.
    let mask = 0;
    for (const k in rawSource) {
      if (!hasOwn(rawSource, k)) continue;
      const bit = SOURCE_KEY_BITS[k];
      if (bit !== undefined) {
        mask |= bit;
      }
    }

    // Ultra-fast paths for the 4 most common binding sources (95%+ of 80 MB sidecar bindings).
    // When intSourcePool is supplied, look up / intern BEFORE allocating a temporary wrapper object.
    if (mask === (BIT_USER_SGPR | BIT_TABLE_BYTE_OFFSET)) {
      const sgpr = rawSource.user_sgpr;
      const off = rawSource.table_byte_offset;
      if (isNonNegativeInt(sgpr) && isNonNegativeInt(off)) {
        if (intSourcePool !== null && sgpr < 256 && off < 65536) {
          const intKey = (1 << 24) | (sgpr << 16) | off;
          let existing = intSourcePool.get(intKey);
          if (existing === undefined) {
            existing = Object.freeze({ kind: 'table', userSgpr: sgpr, tableByteOffset: off });
            intSourcePool.set(intKey, existing);
          }
          return existing;
        }
        const created = { kind: 'table', userSgpr: sgpr, tableByteOffset: off };
        return sourcePool !== null ? internNormalizedBindingSource(created, sourcePool) : created;
      }
    } else if (mask === BIT_STATIC_SAMPLER) {
      const idx = rawSource.static_sampler;
      if (isNonNegativeInt(idx)) {
        if (intSourcePool !== null && idx < 65536) {
          const intKey = (4 << 24) | idx;
          let existing = intSourcePool.get(intKey);
          if (existing === undefined) {
            existing = Object.freeze({ kind: 'static_sampler', index: idx });
            intSourcePool.set(intKey, existing);
          }
          return existing;
        }
        const created = { kind: 'static_sampler', index: idx };
        return sourcePool !== null ? internNormalizedBindingSource(created, sourcePool) : created;
      }
    } else if (mask === (BIT_USER_SGPR | BIT_ROOT_CONSTANTS)) {
      const sgpr = rawSource.user_sgpr;
      if (isNonNegativeInt(sgpr) && rawSource.root_constants === true) {
        if (intSourcePool !== null && sgpr < 65536) {
          const intKey = (2 << 24) | sgpr;
          let existing = intSourcePool.get(intKey);
          if (existing === undefined) {
            existing = Object.freeze({ kind: 'root_constants', userSgpr: sgpr });
            intSourcePool.set(intKey, existing);
          }
          return existing;
        }
        const created = { kind: 'root_constants', userSgpr: sgpr };
        return sourcePool !== null ? internNormalizedBindingSource(created, sourcePool) : created;
      }
    } else if (mask === (BIT_USER_SGPR | BIT_ROOT_DESCRIPTOR)) {
      const sgpr = rawSource.user_sgpr;
      if (isNonNegativeInt(sgpr) && rawSource.root_descriptor === true) {
        if (intSourcePool !== null && sgpr < 65536) {
          const intKey = (3 << 24) | sgpr;
          let existing = intSourcePool.get(intKey);
          if (existing === undefined) {
            existing = Object.freeze({ kind: 'root_descriptor', userSgpr: sgpr });
            intSourcePool.set(intKey, existing);
          }
          return existing;
        }
        const created = { kind: 'root_descriptor', userSgpr: sgpr };
        return sourcePool !== null ? internNormalizedBindingSource(created, sourcePool) : created;
      }
    } else if (mask === BIT_RESOURCE_HEAP && rawSource.resource_heap === true) {
      if (intSourcePool !== null) {
        return FROZEN_RESOURCE_HEAP_BARE_SOURCE;
      }
      return { kind: 'resource_heap', resourceHeap: true };
    } else if (mask === BIT_RT_ARENA && rawSource.rt_arena === true) {
      if (intSourcePool !== null) {
        return FROZEN_RT_ARENA_SOURCE;
      }
      return { kind: 'rt_arena', rtArena: true };
    } else if (mask === BIT_RO_PACK && rawSource.ro_pack === true) {
      if (intSourcePool !== null) {
        return FROZEN_RO_PACK_SOURCE;
      }
      return { kind: 'ro_pack', roPack: true };
    } else if (mask === BIT_ST_SPILL && rawSource.st_spill === true) {
      if (intSourcePool !== null) {
        return FROZEN_ST_SPILL_SOURCE;
      }
      return { kind: 'st_spill', stSpill: true };
    }

    const hasSamplerHeap = (mask & BIT_SAMPLER_HEAP) !== 0;
    const hasResourceHeap = (mask & BIT_RESOURCE_HEAP) !== 0;
    const hasCbvSamplerHeap = (mask & BIT_CBV_SAMPLER_HEAP) !== 0;
    const hasCbvResourceHeap = (mask & BIT_CBV_RESOURCE_HEAP) !== 0;
    const hasLaneSamplerHeap = (mask & BIT_LANE_SAMPLER_HEAP) !== 0;
    const hasLaneResourceHeap = (mask & BIT_LANE_RESOURCE_HEAP) !== 0;
    const hasInlineSampler = (mask & BIT_INLINE_SAMPLER) !== 0;
    const hasUnresolved = (mask & BIT_UNRESOLVED) !== 0;
    const hasRtArena = (mask & BIT_RT_ARENA) !== 0;
    const hasRoPack = (mask & BIT_RO_PACK) !== 0;
    const hasStSpill = (mask & BIT_ST_SPILL) !== 0;
    const hasStaticSampler = (mask & BIT_STATIC_SAMPLER) !== 0;
    const hasUserSgpr = (mask & BIT_USER_SGPR) !== 0;
    const hasTableByteOffset = (mask & BIT_TABLE_BYTE_OFFSET) !== 0;
    const hasRootConstants = (mask & BIT_ROOT_CONSTANTS) !== 0;
    const hasRootDescriptor = (mask & BIT_ROOT_DESCRIPTOR) !== 0;

    if (hasSamplerHeap && hasResourceHeap) {
      throw new ManifestValidationError(
        'binding source cannot define both sampler_heap and resource_heap',
        resolveErrPath(path)
      );
    }

    const hasV2V3Special =
      hasCbvSamplerHeap ||
      hasCbvResourceHeap ||
      hasLaneSamplerHeap ||
      hasLaneResourceHeap ||
      hasUnresolved ||
      hasRtArena ||
      hasRoPack ||
      hasStSpill;

    let parsed;
    if (hasResourceHeap && rawSource.resource_heap === true) {
      if (
        hasV2V3Special ||
        hasInlineSampler ||
        hasStaticSampler ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'resource_heap source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      if (hasUserSgpr) {
        if (!isNonNegativeInt(rawSource.user_sgpr)) {
          throw new ManifestValidationError(
            `user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawSource.user_sgpr)}`,
            resolveErrPath(path, '.user_sgpr')
          );
        }
        parsed = {
          kind: 'resource_heap',
          resourceHeap: true,
          userSgpr: rawSource.user_sgpr,
        };
      } else {
        parsed = {
          kind: 'resource_heap',
          resourceHeap: true,
        };
      }
    } else if (hasSamplerHeap || hasResourceHeap) {
      const heapKey = hasSamplerHeap ? 'sampler_heap' : 'resource_heap';
      if (
        hasV2V3Special ||
        hasInlineSampler ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          `${heapKey} source cannot be combined with other binding source fields`,
          resolveErrPath(path)
        );
      }
      parsed = parseHeapBindingSource(
        heapKey,
        rawSource[heapKey],
        path,
        hasSamplerHeap ? '.sampler_heap' : '.resource_heap'
      );
    } else if (hasCbvSamplerHeap || hasCbvResourceHeap) {
      if (hasCbvSamplerHeap && hasCbvResourceHeap) {
        throw new ManifestValidationError(
          'binding source cannot define both cbv_indexed_sampler_heap and cbv_indexed_resource_heap',
          resolveErrPath(path)
        );
      }
      const key = hasCbvSamplerHeap ? 'cbv_indexed_sampler_heap' : 'cbv_indexed_resource_heap';
      if (
        hasLaneSamplerHeap ||
        hasLaneResourceHeap ||
        hasInlineSampler ||
        hasUnresolved ||
        hasRtArena ||
        hasRoPack ||
        hasStSpill ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          `${key} source cannot be combined with other binding source fields`,
          resolveErrPath(path)
        );
      }
      parsed = parseCbvIndexedHeapBindingSource(
        key,
        rawSource[key],
        path,
        hasCbvSamplerHeap ? '.cbv_indexed_sampler_heap' : '.cbv_indexed_resource_heap'
      );
    } else if (hasLaneSamplerHeap || hasLaneResourceHeap) {
      if (hasLaneSamplerHeap && hasLaneResourceHeap) {
        throw new ManifestValidationError(
          'binding source cannot define both lane_indexed_sampler_heap and lane_indexed_resource_heap',
          resolveErrPath(path)
        );
      }
      const key = hasLaneSamplerHeap ? 'lane_indexed_sampler_heap' : 'lane_indexed_resource_heap';
      if (
        hasInlineSampler ||
        hasUnresolved ||
        hasRtArena ||
        hasRoPack ||
        hasStSpill ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          `${key} source cannot be combined with other binding source fields`,
          resolveErrPath(path)
        );
      }
      parsed = parseLaneIndexedHeapBindingSource(
        key,
        rawSource[key],
        path,
        hasLaneSamplerHeap ? '.lane_indexed_sampler_heap' : '.lane_indexed_resource_heap'
      );
    } else if (hasInlineSampler) {
      if (
        hasUnresolved ||
        hasRtArena ||
        hasRoPack ||
        hasStSpill ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'inline_sampler source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      parsed = parseInlineSamplerBindingSource(rawSource.inline_sampler, path, '.inline_sampler');
    } else if (hasRtArena) {
      if (
        hasRoPack ||
        hasStSpill ||
        hasUnresolved ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'rt_arena source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      if (rawSource.rt_arena !== true) {
        throw new ManifestValidationError('rt_arena source must be true', resolveErrPath(path, '.rt_arena'));
      }
      parsed = {
        kind: 'rt_arena',
        rtArena: true,
      };
    } else if (hasRoPack) {
      if (
        hasStSpill ||
        hasUnresolved ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'ro_pack source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      if (rawSource.ro_pack !== true) {
        throw new ManifestValidationError('ro_pack source must be true', resolveErrPath(path, '.ro_pack'));
      }
      parsed = {
        kind: 'ro_pack',
        roPack: true,
      };
    } else if (hasStSpill) {
      if (
        hasUnresolved ||
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'st_spill source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      if (rawSource.st_spill !== true) {
        throw new ManifestValidationError('st_spill source must be true', resolveErrPath(path, '.st_spill'));
      }
      parsed = {
        kind: 'st_spill',
        stSpill: true,
      };
    } else if (hasUnresolved) {
      if (
        hasStaticSampler ||
        hasUserSgpr ||
        hasTableByteOffset ||
        hasRootConstants ||
        hasRootDescriptor
      ) {
        throw new ManifestValidationError(
          'unresolved source cannot be combined with other binding source fields',
          resolveErrPath(path)
        );
      }
      const rawUnresolved = rawSource.unresolved;
      const marked =
        rawUnresolved === true || (typeof rawUnresolved === 'string' && rawUnresolved.length > 0);
      if (version < STAGE_REFLECTION_VERSION_UNRESOLVED || !marked) {
        throw new ManifestValidationError(
          'unresolved source needs "unresolved": true or a non-empty reason string, and version >= 3',
          resolveErrPath(path, '.unresolved')
        );
      }
      if (bindingKind === 'storage' || bindingKind === 'storage_texture') {
        throw new ManifestValidationError(
          `a ${bindingKind} binding cannot have an unresolved source`,
          resolveErrPath(path, '.unresolved')
        );
      }
      parsed = {
        kind: 'unresolved',
        unresolved: true,
        reason: typeof rawUnresolved === 'string' ? detachString(rawUnresolved) : null,
      };
    } else if (hasStaticSampler) {
      if (hasUserSgpr || hasTableByteOffset || hasRootConstants || hasRootDescriptor) {
        throw new ManifestValidationError(
          'static_sampler source cannot be combined with user_sgpr source fields',
          resolveErrPath(path)
        );
      }
      if (!isNonNegativeInt(rawSource.static_sampler)) {
        throw new ManifestValidationError(
          `static_sampler must be a non-negative uint32 safe integer, got ${JSON.stringify(rawSource.static_sampler)}`,
          resolveErrPath(path, '.static_sampler')
        );
      }
      parsed = {
        kind: 'static_sampler',
        index: rawSource.static_sampler,
      };
    } else if (hasUserSgpr) {
      if (!isNonNegativeInt(rawSource.user_sgpr)) {
        throw new ManifestValidationError(
          `user_sgpr must be a non-negative uint32 safe integer, got ${JSON.stringify(rawSource.user_sgpr)}`,
          resolveErrPath(path, '.user_sgpr')
        );
      }
      if (hasRootConstants && typeof rawSource.root_constants !== 'boolean') {
        throw new ManifestValidationError(
          'root_constants must be a boolean',
          resolveErrPath(path, '.root_constants')
        );
      }
      if (hasRootDescriptor && typeof rawSource.root_descriptor !== 'boolean') {
        throw new ManifestValidationError(
          'root_descriptor must be a boolean',
          resolveErrPath(path, '.root_descriptor')
        );
      }

      const isRootConstants = rawSource.root_constants === true;
      const isRootDescriptor = rawSource.root_descriptor === true;
      const isTable = hasTableByteOffset && rawSource.table_byte_offset !== undefined;

      if (isRootConstants) {
        if (isRootDescriptor || isTable) {
          throw new ManifestValidationError(
            'user_sgpr source must specify exactly one of table_byte_offset, root_constants: true, or root_descriptor: true',
            resolveErrPath(path)
          );
        }
        parsed = {
          kind: 'root_constants',
          userSgpr: rawSource.user_sgpr,
        };
      } else if (isRootDescriptor) {
        if (isTable && version >= STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET) {
          if (!isNonNegativeInt(rawSource.table_byte_offset)) {
            throw new ManifestValidationError(
              `bad root_descriptor table_byte_offset ${JSON.stringify(rawSource.table_byte_offset)}`,
              resolveErrPath(path, '.table_byte_offset')
            );
          }
          parsed = {
            kind: 'root_descriptor',
            userSgpr: rawSource.user_sgpr,
            tableByteOffset: rawSource.table_byte_offset,
            rootTableOffsetGiven: true,
          };
        } else {
          parsed = {
            kind: 'root_descriptor',
            userSgpr: rawSource.user_sgpr,
          };
        }
      } else {
        if (!isTable) {
          throw new ManifestValidationError(
            'user_sgpr source must specify exactly one of table_byte_offset, root_constants: true, or root_descriptor: true',
            resolveErrPath(path)
          );
        }
        if (!isNonNegativeInt(rawSource.table_byte_offset)) {
          throw new ManifestValidationError(
            `table_byte_offset must be a non-negative uint32 safe integer, got ${JSON.stringify(rawSource.table_byte_offset)}`,
            resolveErrPath(path, '.table_byte_offset')
          );
        }
        parsed = {
          kind: 'table',
          userSgpr: rawSource.user_sgpr,
          tableByteOffset: rawSource.table_byte_offset,
        };
      }
    } else if (hasTableByteOffset || hasRootConstants || hasRootDescriptor) {
      throw new ManifestValidationError(
        'binding source requires user_sgpr alongside table_byte_offset, root_constants, or root_descriptor',
        resolveErrPath(path)
      );
    } else {
      throw new ManifestValidationError(
        'unrecognized binding source (expected sampler_heap, resource_heap, cbv_indexed_*_heap, lane_indexed_*_heap, inline_sampler, unresolved, rt_arena, ro_pack, st_spill, static_sampler, or user_sgpr)',
        resolveErrPath(path)
      );
    }

    return sourcePool !== null ? internNormalizedBindingSource(parsed, sourcePool) : parsed;
  }

  function parseBindingSource(rawSource, path = 'source', options = null) {
    return parseBindingSourceInternal(rawSource, path, options, null, null);
  }

  /**
   * Parse and validate a stage-level `"ro_pack"` compaction descriptor
   * (`{ group: 3, binding: 5, entries: [{ slot, kind ('uniform'|'read_only_storage'), min_binding_size_bytes?, source }] }`)
   * matching `shaders/src/reflect/sidecar.rs` and `runtime/gpu/stage_reflection.cpp`.
   *
   * @param {unknown} rawRoPack
   * @param {string | object} [path]
   * @param {{ version?: number }} [options]
   * @param {Map<number, object> | null} [intSourcePool]
   * @param {Map<string, object> | null} [sourcePool]
   * @returns {object}
   */
  function parseRoPackLayoutInternal(rawRoPack, path, options, intSourcePool, sourcePool) {
    if (!isPlainObject(rawRoPack)) {
      throw new ManifestValidationError('ro_pack must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(rawRoPack.group) || rawRoPack.group !== RO_PACK_BIND_GROUP) {
      throw new ManifestValidationError(
        `ro_pack.group must be ${RO_PACK_BIND_GROUP}, got ${JSON.stringify(rawRoPack.group)}`,
        resolveErrPath(path, '.group')
      );
    }
    if (!isNonNegativeInt(rawRoPack.binding) || rawRoPack.binding !== RO_PACK_BINDING) {
      throw new ManifestValidationError(
        `ro_pack.binding must be ${RO_PACK_BINDING}, got ${JSON.stringify(rawRoPack.binding)}`,
        resolveErrPath(path, '.binding')
      );
    }
    const rawEntries = rawRoPack.entries;
    if (!Array.isArray(rawEntries) || rawEntries.length === 0 || rawEntries.length > RO_PACK_MAX_ENTRIES) {
      throw new ManifestValidationError(
        `ro_pack.entries must be a non-empty array with at most ${RO_PACK_MAX_ENTRIES} entries`,
        resolveErrPath(path, '.entries')
      );
    }
    const version =
      options && typeof options.version === 'number'
        ? options.version
        : STAGE_REFLECTION_MAX_VERSION;
    const entrySourceOpts = { version, bindingKind: null };
    const len = rawEntries.length;
    const entries = new Array(len);
    for (let idx = 0; idx < len; idx += 1) {
      const item = rawEntries[idx];
      if (!isPlainObject(item)) {
        throw new ManifestValidationError(
          'ro_pack entry must be an object',
          resolveErrPath(path, `.entries[${idx}]`)
        );
      }
      if (!isNonNegativeInt(item.slot) || item.slot !== idx || item.slot >= RO_PACK_MAX_ENTRIES) {
        throw new ManifestValidationError(
          `ro_pack entry slot must be contiguous ${idx} (0..${RO_PACK_MAX_ENTRIES - 1}), got ${JSON.stringify(item.slot)}`,
          resolveErrPath(path, `.entries[${idx}].slot`)
        );
      }
      if (typeof item.kind !== 'string') {
        throw new ManifestValidationError(
          `ro_pack entry kind must be "uniform" or "read_only_storage", got ${JSON.stringify(item.kind)}`,
          resolveErrPath(path, `.entries[${idx}].kind`)
        );
      }
      let kind = KIND_LOOKUP[item.kind];
      if (kind === undefined) {
        kind = KIND_LOOKUP[item.kind.trim().toLowerCase()];
      }
      if (kind !== 'uniform' && kind !== 'read_only_storage') {
        throw new ManifestValidationError(
          `ro_pack entry kind must be "uniform" or "read_only_storage", got ${JSON.stringify(item.kind)}`,
          resolveErrPath(path, `.entries[${idx}].kind`)
        );
      }
      const rawMinSize =
        item.min_binding_size_bytes !== undefined
          ? item.min_binding_size_bytes
          : item.minBindingSizeBytes;
      let minBindingSizeBytes = 0;
      if (rawMinSize !== undefined) {
        if (!isNonNegativeInt(rawMinSize)) {
          throw new ManifestValidationError(
            `ro_pack entry min_binding_size_bytes must be a non-negative uint32 integer, got ${JSON.stringify(rawMinSize)}`,
            resolveErrPath(path, `.entries[${idx}].min_binding_size_bytes`)
          );
        }
        minBindingSizeBytes = rawMinSize;
      }
      if (!isPlainObject(item.source)) {
        throw new ManifestValidationError(
          'ro_pack entry source must be an object',
          resolveErrPath(path, `.entries[${idx}].source`)
        );
      }
      entrySourceOpts.bindingKind = kind;
      let sourcePath;
      if (path && typeof path === 'object') {
        const prevField = path.field;
        const prevIndex = path.index;
        const prevSub = path.sub;
        path.field = 'ro_pack.entries';
        path.index = idx;
        path.sub = 'source';
        let source;
        try {
          source = parseBindingSourceInternal(
            item.source,
            path,
            entrySourceOpts,
            intSourcePool,
            sourcePool
          );
        } finally {
          path.field = prevField;
          path.index = prevIndex;
          path.sub = prevSub;
        }
        if (DISALLOWED_PACK_ENTRY_SOURCE_KINDS[source.kind]) {
          throw new ManifestValidationError(
            `ro_pack entry source kind "${source.kind}" is not allowed inside ro_pack`,
            resolveErrPath(path, `.entries[${idx}].source`)
          );
        }
        entries[idx] = Object.freeze({
          slot: idx,
          kind,
          minBindingSizeBytes,
          min_binding_size_bytes: minBindingSizeBytes,
          source,
        });
        continue;
      }
      sourcePath = typeof path === 'string' ? `${path}.entries[${idx}].source` : `ro_pack.entries[${idx}].source`;
      const source = parseBindingSourceInternal(
        item.source,
        sourcePath,
        entrySourceOpts,
        intSourcePool,
        sourcePool
      );
      if (DISALLOWED_PACK_ENTRY_SOURCE_KINDS[source.kind]) {
        throw new ManifestValidationError(
          `ro_pack entry source kind "${source.kind}" is not allowed inside ro_pack`,
          resolveErrPath(path, `.entries[${idx}].source`)
        );
      }
      entries[idx] = Object.freeze({
        slot: idx,
        kind,
        minBindingSizeBytes,
        min_binding_size_bytes: minBindingSizeBytes,
        source,
      });
    }
    // #3378: Preserve optional contiguous direct-alternate bindings (`40..`, <= 15, <= entries.length)
    // matching `shaders/src/reflect/sidecar.rs` (`RO_PACK_DIRECT_BINDING_BASE` / `RO_PACK_MAX_DIRECT`).
    let direct = EMPTY_ARRAY;
    if (rawRoPack.direct !== undefined) {
      if (!Array.isArray(rawRoPack.direct)) {
        throw new ManifestValidationError(
          'ro_pack.direct must be an array of uint32 binding numbers',
          resolveErrPath(path, '.direct')
        );
      }
      const dLen = rawRoPack.direct.length;
      if (dLen > RO_PACK_MAX_DIRECT || dLen > len) {
        throw new ManifestValidationError(
          `ro_pack.direct length ${dLen} exceeds max ${Math.min(RO_PACK_MAX_DIRECT, len)}`,
          resolveErrPath(path, '.direct')
        );
      }
      if (dLen > 0) {
        const parsedDirect = new Array(dLen);
        for (let j = 0; j < dLen; j += 1) {
          const b = rawRoPack.direct[j];
          const expected = RO_PACK_DIRECT_BINDING_BASE + j;
          if (!isNonNegativeInt(b) || b !== expected) {
            throw new ManifestValidationError(
              `ro_pack.direct[${j}] must be contiguous ${expected}, got ${JSON.stringify(b)}`,
              resolveErrPath(path, `.direct[${j}]`)
            );
          }
          parsedDirect[j] = b;
        }
        direct = Object.freeze(parsedDirect);
      }
    }
    return Object.freeze({
      group: RO_PACK_BIND_GROUP,
      binding: RO_PACK_BINDING,
      entries: Object.freeze(entries),
      direct,
    });
  }

  function parseRoPackLayout(rawRoPack, path = 'ro_pack', options = null) {
    return parseRoPackLayoutInternal(rawRoPack, path, options, null, null);
  }

  /**
   * Parse and validate a stage-level `"st_spill"` storage-texture spillover descriptor
   * (`{ group: 3, binding: 6, entries: [{ slot, view_dimension ('2d'|'3d'), storage_format (0..255), source }] }`)
   * matching `shaders/src/reflect/sidecar.rs` and `runtime/gpu/stage_reflection.cpp`.
   *
   * @param {unknown} rawStSpill
   * @param {string | object} [path]
   * @param {{ version?: number }} [options]
   * @param {Map<number, object> | null} [intSourcePool]
   * @param {Map<string, object> | null} [sourcePool]
   * @returns {object}
   */
  function parseStSpillLayoutInternal(rawStSpill, path, options, intSourcePool, sourcePool) {
    if (!isPlainObject(rawStSpill)) {
      throw new ManifestValidationError('st_spill must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(rawStSpill.group) || rawStSpill.group !== ST_SPILL_BIND_GROUP) {
      throw new ManifestValidationError(
        `st_spill.group must be ${ST_SPILL_BIND_GROUP}, got ${JSON.stringify(rawStSpill.group)}`,
        resolveErrPath(path, '.group')
      );
    }
    if (!isNonNegativeInt(rawStSpill.binding) || rawStSpill.binding !== ST_SPILL_BINDING) {
      throw new ManifestValidationError(
        `st_spill.binding must be ${ST_SPILL_BINDING}, got ${JSON.stringify(rawStSpill.binding)}`,
        resolveErrPath(path, '.binding')
      );
    }
    const rawEntries = rawStSpill.entries;
    if (!Array.isArray(rawEntries) || rawEntries.length === 0 || rawEntries.length > ST_SPILL_MAX_ENTRIES) {
      throw new ManifestValidationError(
        `st_spill.entries must be a non-empty array with at most ${ST_SPILL_MAX_ENTRIES} entries`,
        resolveErrPath(path, '.entries')
      );
    }
    const version =
      options && typeof options.version === 'number'
        ? options.version
        : STAGE_REFLECTION_MAX_VERSION;
    const entrySourceOpts = { version, bindingKind: 'storage_texture' };
    const len = rawEntries.length;
    const entries = new Array(len);
    for (let idx = 0; idx < len; idx += 1) {
      const item = rawEntries[idx];
      if (!isPlainObject(item)) {
        throw new ManifestValidationError(
          'st_spill entry must be an object',
          resolveErrPath(path, `.entries[${idx}]`)
        );
      }
      if (!isNonNegativeInt(item.slot) || item.slot !== idx || item.slot >= ST_SPILL_MAX_ENTRIES) {
        throw new ManifestValidationError(
          `st_spill entry slot must be contiguous ${idx} (0..${ST_SPILL_MAX_ENTRIES - 1}), got ${JSON.stringify(item.slot)}`,
          resolveErrPath(path, `.entries[${idx}].slot`)
        );
      }
      const rawViewDim =
        item.view_dimension !== undefined ? item.view_dimension : item.viewDimension;
      if (rawViewDim !== '2d' && rawViewDim !== '3d') {
        throw new ManifestValidationError(
          `st_spill entry view_dimension must be "2d" or "3d", got ${JSON.stringify(rawViewDim)}`,
          resolveErrPath(path, `.entries[${idx}].view_dimension`)
        );
      }
      const rawStorageFormat =
        item.storage_format !== undefined ? item.storage_format : item.storageFormat;
      if (!isNonNegativeInt(rawStorageFormat) || rawStorageFormat > 0xff) {
        throw new ManifestValidationError(
          `st_spill entry storage_format must be an integer in 0..255, got ${JSON.stringify(rawStorageFormat)}`,
          resolveErrPath(path, `.entries[${idx}].storage_format`)
        );
      }
      if (!isPlainObject(item.source)) {
        throw new ManifestValidationError(
          'st_spill entry source must be a resolved source object (cannot be null or missing)',
          resolveErrPath(path, `.entries[${idx}].source`)
        );
      }
      if (path && typeof path === 'object') {
        const prevField = path.field;
        const prevIndex = path.index;
        const prevSub = path.sub;
        path.field = 'st_spill.entries';
        path.index = idx;
        path.sub = 'source';
        let source;
        try {
          source = parseBindingSourceInternal(
            item.source,
            path,
            entrySourceOpts,
            intSourcePool,
            sourcePool
          );
        } finally {
          path.field = prevField;
          path.index = prevIndex;
          path.sub = prevSub;
        }
        if (source.kind === 'unresolved' || DISALLOWED_PACK_ENTRY_SOURCE_KINDS[source.kind]) {
          throw new ManifestValidationError(
            `st_spill entry source kind "${source.kind}" is not allowed inside st_spill`,
            resolveErrPath(path, `.entries[${idx}].source`)
          );
        }
        entries[idx] = Object.freeze({
          slot: idx,
          viewDimension: rawViewDim,
          view_dimension: rawViewDim,
          storageFormat: rawStorageFormat,
          storage_format: rawStorageFormat,
          source,
        });
        continue;
      }
      const sourcePath =
        typeof path === 'string' ? `${path}.entries[${idx}].source` : `st_spill.entries[${idx}].source`;
      const source = parseBindingSourceInternal(
        item.source,
        sourcePath,
        entrySourceOpts,
        intSourcePool,
        sourcePool
      );
      if (source.kind === 'unresolved' || DISALLOWED_PACK_ENTRY_SOURCE_KINDS[source.kind]) {
        throw new ManifestValidationError(
          `st_spill entry source kind "${source.kind}" is not allowed inside st_spill`,
          resolveErrPath(path, `.entries[${idx}].source`)
        );
      }
      entries[idx] = Object.freeze({
        slot: idx,
        viewDimension: rawViewDim,
        view_dimension: rawViewDim,
        storageFormat: rawStorageFormat,
        storage_format: rawStorageFormat,
        source,
      });
    }
    return Object.freeze({
      group: ST_SPILL_BIND_GROUP,
      binding: ST_SPILL_BINDING,
      entries: Object.freeze(entries),
    });
  }

  function parseStSpillLayout(rawStSpill, path = 'st_spill', options = null) {
    return parseStSpillLayoutInternal(rawStSpill, path, options, null, null);
  }

  function parseBindingRecord(raw, path) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('binding record must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(raw.group)) {
      throw new ManifestValidationError(
        `invalid group ${JSON.stringify(raw.group)}`,
        resolveErrPath(path, '.group')
      );
    }
    if (!isNonNegativeInt(raw.binding)) {
      throw new ManifestValidationError(
        `invalid binding ${JSON.stringify(raw.binding)}`,
        resolveErrPath(path, '.binding')
      );
    }
    if (raw.name !== undefined && raw.name !== null && typeof raw.name !== 'string') {
      throw new ManifestValidationError('name must be a string or null', resolveErrPath(path, '.name'));
    }
    const resource = raw.resource;
    if (typeof resource !== 'string' || !VALID_RESOURCE_KINDS.has(resource)) {
      throw new ManifestValidationError(
        `invalid resource kind ${JSON.stringify(resource)}`,
        resolveErrPath(path, '.resource')
      );
    }
    const inLayout = raw.in_layout !== undefined ? raw.in_layout : true;
    if (typeof inLayout !== 'boolean') {
      throw new ManifestValidationError('in_layout must be a boolean', resolveErrPath(path, '.in_layout'));
    }

    let register = null;
    if (raw.register !== undefined && raw.register !== null) {
      if (!isPlainObject(raw.register)) {
        throw new ManifestValidationError('register must be an object or null', resolveErrPath(path, '.register'));
      }
      if (typeof raw.register.class !== 'string' || !VALID_REGISTER_CLASSES.has(raw.register.class)) {
        throw new ManifestValidationError(
          `invalid register class ${JSON.stringify(raw.register.class)}`,
          resolveErrPath(path, '.register.class')
        );
      }
      if (!isNonNegativeInt(raw.register.index) || !isNonNegativeInt(raw.register.space)) {
        throw new ManifestValidationError(
          'register index and space must be non-negative integers',
          resolveErrPath(path, '.register')
        );
      }
      register = {
        class: raw.register.class,
        index: raw.register.index,
        space: raw.register.space,
      };
    }

    let spirv = null;
    if (raw.spirv !== undefined && raw.spirv !== null) {
      if (!isPlainObject(raw.spirv)) {
        throw new ManifestValidationError('spirv must be an object or null', resolveErrPath(path, '.spirv'));
      }
      if (!isNonNegativeInt(raw.spirv.set) || !isNonNegativeInt(raw.spirv.binding)) {
        throw new ManifestValidationError(
          'spirv set and binding must be non-negative integers',
          resolveErrPath(path, '.spirv')
        );
      }
      spirv = { set: raw.spirv.set, binding: raw.spirv.binding };
    }

    const rootConstants = raw.root_constants !== undefined ? raw.root_constants : false;
    if (typeof rootConstants !== 'boolean') {
      throw new ManifestValidationError('root_constants must be a boolean', resolveErrPath(path, '.root_constants'));
    }

    let bindingArray = null;
    if (raw.binding_array !== undefined && raw.binding_array !== null) {
      if (!isPlainObject(raw.binding_array)) {
        throw new ManifestValidationError(
          'binding_array must be an object or null',
          resolveErrPath(path, '.binding_array')
        );
      }
      const count = raw.binding_array.count;
      if (count !== null && !isNonNegativeInt(count)) {
        throw new ManifestValidationError(
          'binding_array.count must be a non-negative integer or null',
          resolveErrPath(path, '.binding_array.count')
        );
      }
      bindingArray = { count };
    }

    let source = null;
    if (raw.source !== undefined && raw.source !== null) {
      if (path && typeof path === 'object') {
        path.sub = 'source';
        source = parseBindingSource(raw.source, path);
        path.sub = null;
      } else {
        source = parseBindingSource(raw.source, `${path}.source`);
      }
    }

    let minBindingSizeBytes = null;
    const rawMinBindingSizeBytes =
      raw.min_binding_size_bytes !== undefined
        ? raw.min_binding_size_bytes
        : raw.minBindingSizeBytes;
    if (rawMinBindingSizeBytes !== undefined && rawMinBindingSizeBytes !== null) {
      if (!isNonNegativeInt(rawMinBindingSizeBytes)) {
        throw new ManifestValidationError(
          `min_binding_size_bytes must be a non-negative uint32 safe integer, got ${JSON.stringify(rawMinBindingSizeBytes)}`,
          resolveErrPath(path, '.min_binding_size_bytes')
        );
      }
      minBindingSizeBytes = rawMinBindingSizeBytes;
    }

    let storageFormat = null;
    const rawStorageFormat =
      raw.storage_format !== undefined ? raw.storage_format : raw.storageFormat;
    if (rawStorageFormat !== undefined && rawStorageFormat !== null) {
      if (
        (typeof rawStorageFormat !== 'string' || rawStorageFormat.length === 0) &&
        !isNonNegativeInt(rawStorageFormat)
      ) {
        throw new ManifestValidationError(
          `storage_format must be a non-empty string or non-negative integer, got ${JSON.stringify(rawStorageFormat)}`,
          resolveErrPath(path, '.storage_format')
        );
      }
      storageFormat = rawStorageFormat;
    }

    return {
      group: raw.group,
      binding: raw.binding,
      name: raw.name !== undefined ? raw.name : null,
      resource,
      in_layout: inLayout,
      inLayout,
      register,
      spirv,
      root_constants: rootConstants,
      rootConstants,
      binding_array: bindingArray,
      bindingArray,
      source,
      min_binding_size_bytes: minBindingSizeBytes,
      minBindingSizeBytes,
      storage_format: storageFormat,
      storageFormat,
      layoutEntry: null,
    };
  }

  function parseVertexInput(raw, path) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('vertex_input must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(raw.location)) {
      throw new ManifestValidationError(
        `invalid location ${JSON.stringify(raw.location)}`,
        resolveErrPath(path, '.location')
      );
    }
    if (raw.type !== undefined && typeof raw.type !== 'string') {
      throw new ManifestValidationError('type must be a string', resolveErrPath(path, '.type'));
    }
    if (raw.format !== undefined && raw.format !== null && typeof raw.format !== 'string') {
      throw new ManifestValidationError('format must be a string or null', resolveErrPath(path, '.format'));
    }
    return {
      location: raw.location,
      type: raw.type !== undefined ? raw.type : 'unknown',
      format: raw.format !== undefined ? raw.format : null,
    };
  }

  function parseFragmentOutput(raw, path) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('fragment_output must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(raw.location)) {
      throw new ManifestValidationError(
        `invalid location ${JSON.stringify(raw.location)}`,
        resolveErrPath(path, '.location')
      );
    }
    if (typeof raw.type !== 'string' || raw.type.length === 0) {
      throw new ManifestValidationError('type must be a non-empty string', resolveErrPath(path, '.type'));
    }
    return {
      location: raw.location,
      type: raw.type,
    };
  }

  function parseLoweringNeed(raw, path) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('requires_lowering item must be an object', resolveErrPath(path));
    }
    if (typeof raw.kind !== 'string' || raw.kind.length === 0) {
      throw new ManifestValidationError('kind must be a non-empty string', resolveErrPath(path, '.kind'));
    }
    if (raw.group !== undefined && raw.group !== null && !isNonNegativeInt(raw.group)) {
      throw new ManifestValidationError('group must be a non-negative integer or null', resolveErrPath(path, '.group'));
    }
    if (raw.binding !== undefined && raw.binding !== null && !isNonNegativeInt(raw.binding)) {
      throw new ManifestValidationError('binding must be a non-negative integer or null', resolveErrPath(path, '.binding'));
    }
    if (typeof raw.detail !== 'string') {
      throw new ManifestValidationError('detail must be a string', resolveErrPath(path, '.detail'));
    }
    return {
      kind: raw.kind,
      group: raw.group !== undefined ? raw.group : null,
      binding: raw.binding !== undefined ? raw.binding : null,
      detail: raw.detail,
    };
  }

  function parseLimitViolation(raw, path) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('limit_violation item must be an object', resolveErrPath(path));
    }
    if (typeof raw.limit !== 'string' || raw.limit.length === 0) {
      throw new ManifestValidationError('limit must be a non-empty string', resolveErrPath(path, '.limit'));
    }
    let stage = null;
    if (raw.stage !== undefined && raw.stage !== null) {
      if (path && typeof path === 'object') {
        path.sub = 'stage';
        stage = validateStageName(raw.stage, path);
        path.sub = null;
      } else {
        stage = validateStageName(raw.stage, `${path}.stage`);
      }
    }
    if (typeof raw.count !== 'number' || !Number.isSafeInteger(raw.count) || raw.count < 0) {
      throw new ManifestValidationError('count must be a non-negative integer', resolveErrPath(path, '.count'));
    }
    if (typeof raw.max !== 'number' || !Number.isSafeInteger(raw.max) || raw.max < 0) {
      throw new ManifestValidationError('max must be a non-negative integer', resolveErrPath(path, '.max'));
    }
    return {
      limit: raw.limit,
      stage,
      count: raw.count,
      max: raw.max,
    };
  }

  function resolveVertexInputMode(rawStage, stage, vertexInputs, path) {
    let rawMode;
    if (rawStage.vertex_input_mode !== undefined) {
      rawMode = rawStage.vertex_input_mode;
    } else if (rawStage.vertexInputMode !== undefined) {
      rawMode = rawStage.vertexInputMode;
    } else if (
      isPlainObject(rawStage.binding_summary) &&
      rawStage.binding_summary.vertex_input_mode !== undefined
    ) {
      rawMode = rawStage.binding_summary.vertex_input_mode;
    } else if (
      isPlainObject(rawStage.bindingSummary) &&
      rawStage.bindingSummary.vertexInputMode !== undefined
    ) {
      rawMode = rawStage.bindingSummary.vertexInputMode;
    }

    if (rawMode !== undefined && rawMode !== null) {
      if (rawMode === 'vertex_index' || rawMode === 'attributes') {
        return rawMode;
      }
      if (typeof rawMode !== 'string' || rawMode.trim().length === 0) {
        throw new ManifestValidationError(
          `vertex_input_mode must be a non-empty string, got ${JSON.stringify(rawMode)}`,
          resolveErrPath(path, '.vertex_input_mode')
        );
      }
      return rawMode.trim().toLowerCase();
    }

    if (stage === 'vertex') {
      return vertexInputs.length === 0 ? 'vertex_index' : 'attributes';
    }
    return null;
  }

  function addShaderToNameIndex(shadersByName, key, shaderRecord) {
    let list = shadersByName.get(key);
    if (!list) {
      list = [shaderRecord];
      shadersByName.set(key, list);
    } else {
      list.push(shaderRecord);
    }
  }

  /**
   * Parse and validate an S6 reflection manifest (`layout-manifest.json` emitted by
   * `shaders/src/reflect.rs`). Normalizes all 64-bit hashes (`0x...` hex and `BigInt`)
   * and resolves per-shader bind group layouts and pipeline references.
   *
   * @param {string | object} jsonOrObject
   * @returns {object} Normalized, indexed manifest object
   */
  function parseReflectionManifest(jsonOrObject) {
    const raw = decodeJsonPayloadInput(jsonOrObject);

    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('manifest root must be a JSON object');
    }

    if (raw.schema_version !== LAYOUT_MANIFEST_SCHEMA_VERSION) {
      throw new ManifestValidationError(
        `unsupported schema_version ${JSON.stringify(raw.schema_version)} (expected ${LAYOUT_MANIFEST_SCHEMA_VERSION})`,
        'schema_version'
      );
    }

    const registerConvention = parseRegisterConvention(raw.register_convention);
    const pathCtx = { section: '', key: '', field: null, index: -1, sub: null };
    const hashScratch = { hash: 0n, hashHex: '', bareHashHex: '' };

    // 1. Parse bind_group_layouts table
    const bindGroupLayouts = new Map();
    const bindGroupLayoutsByBigInt = new Map();
    if (raw.bind_group_layouts !== undefined) {
      if (!isPlainObject(raw.bind_group_layouts)) {
        throw new ManifestValidationError('bind_group_layouts must be an object', 'bind_group_layouts');
      }
      const rawBglMap = raw.bind_group_layouts;
      pathCtx.section = 'bind_group_layouts';
      const seenBindings = new Set();
      for (const rawId in rawBglMap) {
        if (!hasOwn(rawBglMap, rawId)) continue;
        const rawBgl = rawBglMap[rawId];
        pathCtx.key = rawId;
        pathCtx.field = null;
        pathCtx.index = -1;
        pathCtx.sub = null;
        validateHashKeyInto(rawId, pathCtx, hashScratch);
        const id = hashScratch.hash;
        const idHex = hashScratch.hashHex;
        if (bindGroupLayoutsByBigInt.has(id)) {
          throw new ManifestValidationError(`duplicate bind group layout id ${idHex}`, resolveErrPath(pathCtx));
        }
        if (!isPlainObject(rawBgl) || !Array.isArray(rawBgl.entries)) {
          throw new ManifestValidationError(
            'bind group layout must be an object with an "entries" array',
            resolveErrPath(pathCtx)
          );
        }

        seenBindings.clear();
        const rawEntries = rawBgl.entries;
        const entriesLen = rawEntries.length;
        const entries = entriesLen > 0 ? new Array(entriesLen) : EMPTY_ARRAY;
        let isSorted = true;
        pathCtx.field = 'entries';
        for (let i = 0; i < entriesLen; i += 1) {
          pathCtx.index = i;
          const entry = normalizeLayoutEntry(rawEntries[i], pathCtx);
          if (seenBindings.has(entry.binding)) {
            throw new ManifestValidationError(
              `duplicate binding index ${entry.binding}`,
              resolveErrPath(pathCtx)
            );
          }
          seenBindings.add(entry.binding);
          if (i > 0 && entry.binding < entries[i - 1].binding) {
            isSorted = false;
          }
          entries[i] = entry;
        }
        if (entriesLen > 1 && !isSorted) {
          entries.sort((a, b) => a.binding - b.binding);
        }

        const normalizedBgl = { id, idHex, entries };
        bindGroupLayouts.set(idHex, normalizedBgl);
        bindGroupLayoutsByBigInt.set(id, normalizedBgl);
      }
    }

    // 2. Parse pipeline_layouts table
    const pipelineLayouts = new Map();
    const pipelineLayoutsByBigInt = new Map();
    if (raw.pipeline_layouts !== undefined) {
      if (!isPlainObject(raw.pipeline_layouts)) {
        throw new ManifestValidationError('pipeline_layouts must be an object', 'pipeline_layouts');
      }
      const rawPlMap = raw.pipeline_layouts;
      pathCtx.section = 'pipeline_layouts';
      for (const rawId in rawPlMap) {
        if (!hasOwn(rawPlMap, rawId)) continue;
        const rawPl = rawPlMap[rawId];
        pathCtx.key = rawId;
        pathCtx.field = null;
        pathCtx.index = -1;
        pathCtx.sub = null;
        validateHashKeyInto(rawId, pathCtx, hashScratch);
        const id = hashScratch.hash;
        const idHex = hashScratch.hashHex;
        if (pipelineLayoutsByBigInt.has(id)) {
          throw new ManifestValidationError(`duplicate pipeline layout id ${idHex}`, resolveErrPath(pathCtx));
        }
        if (!isPlainObject(rawPl) || !Array.isArray(rawPl.bindGroupLayouts)) {
          throw new ManifestValidationError(
            'pipeline layout must be an object with a "bindGroupLayouts" array',
            resolveErrPath(pathCtx)
          );
        }
        const rawPlBgls = rawPl.bindGroupLayouts;
        const bglIdHexes = new Array(rawPlBgls.length);
        pathCtx.field = 'bindGroupLayouts';
        for (let g = 0; g < rawPlBgls.length; g += 1) {
          pathCtx.index = g;
          validateHashKeyInto(rawPlBgls[g], pathCtx, hashScratch);
          const bglHex = hashScratch.hashHex;
          if (!bindGroupLayouts.has(bglHex)) {
            throw new ManifestValidationError(
              `references unknown bind_group_layout ${bglHex}`,
              resolveErrPath(pathCtx)
            );
          }
          bglIdHexes[g] = bglHex;
        }
        const normalizedPl = { id, idHex, bindGroupLayouts: bglIdHexes };
        pipelineLayouts.set(idHex, normalizedPl);
        pipelineLayoutsByBigInt.set(id, normalizedPl);
      }
    }

    // 3. Parse shaders table (required)
    if (!isPlainObject(raw.shaders)) {
      throw new ManifestValidationError('shaders must be an object', 'shaders');
    }

    const shaders = new Map();
    const shadersByHash = new Map();
    const shadersByBareHex = new Map();
    const shadersByName = new Map();
    let totalSamplerHeapBindings = 0;
    let totalResourceHeapStages = 0;
    let totalResourceHeapBindings = 0;
    let totalInlineSamplerStages = 0;
    let totalInlineSamplerBindings = 0;
    let totalVertexIndexStages = 0;

    const rawShadersMap = raw.shaders;
    const shaderSlotBitmasks = new Int32Array(4);
    const shaderSeenSlots = new Set();
    let usedShaderSeenSlots = false;
    pathCtx.section = 'shaders';
    for (const rawHash in rawShadersMap) {
      if (!hasOwn(rawShadersMap, rawHash)) continue;
      const rawShader = rawShadersMap[rawHash];
      pathCtx.key = rawHash;
      pathCtx.field = null;
      pathCtx.index = -1;
      pathCtx.sub = null;
      validateHashKeyInto(rawHash, pathCtx, hashScratch);
      const hash = hashScratch.hash;
      const hashHex = hashScratch.hashHex;
      const bareHashHex = hashScratch.bareHashHex;
      if (shadersByHash.has(hash)) {
        throw new ManifestValidationError(`duplicate shader hash ${hashHex}`, resolveErrPath(pathCtx));
      }
      if (!isPlainObject(rawShader)) {
        throw new ManifestValidationError('shader record must be an object', resolveErrPath(pathCtx));
      }

      pathCtx.field = 'stage';
      const stage = validateStageName(rawShader.stage, pathCtx);
      const visibility = STAGE_TO_VISIBILITY[stage];

      const rawEntryPoint =
        rawShader.entry_point !== undefined ? rawShader.entry_point : rawShader.entryPoint;
      if (typeof rawEntryPoint !== 'string' || rawEntryPoint.length === 0) {
        pathCtx.field = 'entry_point';
        throw new ManifestValidationError('entry_point must be a non-empty string', resolveErrPath(pathCtx));
      }

      if (rawShader.name !== undefined && rawShader.name !== null && typeof rawShader.name !== 'string') {
        pathCtx.field = 'name';
        throw new ManifestValidationError('name must be a string', resolveErrPath(pathCtx));
      }
      const shaderName = typeof rawShader.name === 'string' && rawShader.name.length > 0 ? rawShader.name : null;

      // Validate pipeline_layout reference
      let pipelineLayoutIdHex = null;
      if (rawShader.pipeline_layout !== undefined && rawShader.pipeline_layout !== null) {
        pathCtx.field = 'pipeline_layout';
        const { hashHex: plHex } = validateHashKey(rawShader.pipeline_layout, pathCtx);
        if (raw.pipeline_layouts !== undefined && !pipelineLayouts.has(plHex)) {
          throw new ManifestValidationError(
            `references unknown pipeline_layout ${plHex}`,
            resolveErrPath(pathCtx)
          );
        }
        pipelineLayoutIdHex = plHex;
      }

      // Resolve bind_group_layouts references
      const rawBglIds = rawShader.bind_group_layouts;
      let bindGroupLayoutIds = [];
      let resolvedGroupLayouts = [];

      if (rawBglIds !== undefined) {
        pathCtx.field = 'bind_group_layouts';
        if (!Array.isArray(rawBglIds)) {
          throw new ManifestValidationError(
            'bind_group_layouts must be an array of layout ids',
            resolveErrPath(pathCtx)
          );
        }
        const bglCount = rawBglIds.length;
        if (bglCount > MAX_REFLECTED_GROUPS) {
          throw new ManifestValidationError(
            `bind_group_layouts length ${bglCount} exceeds reflection limit ${MAX_REFLECTED_GROUPS}`,
            resolveErrPath(pathCtx)
          );
        }
        if (bglCount > 0) {
          bindGroupLayoutIds = new Array(bglCount);
          resolvedGroupLayouts = new Array(bglCount);
          for (let g = 0; g < bglCount; g += 1) {
            pathCtx.index = g;
            const { hashHex: bglHex } = validateHashKey(rawBglIds[g], pathCtx);
            const bgl = bindGroupLayouts.get(bglHex);
            if (!bgl) {
              throw new ManifestValidationError(
                `references unknown bind_group_layout ${bglHex}`,
                resolveErrPath(pathCtx)
              );
            }
            bindGroupLayoutIds[g] = bglHex;
            const srcEntries = bgl.entries;
            const clonedEntries = new Array(srcEntries.length);
            for (let ei = 0; ei < srcEntries.length; ei += 1) {
              clonedEntries[ei] = cloneLayoutEntry(srcEntries[ei]);
            }
            resolvedGroupLayouts[g] = {
              group: g,
              id: bgl.id,
              idHex: bgl.idHex,
              entries: clonedEntries,
            };
          }
          pathCtx.index = -1;
        }
      }

      // Parse layout_complete
      let layoutComplete = true;
      if (rawShader.layout_complete !== undefined) {
        if (typeof rawShader.layout_complete !== 'boolean') {
          pathCtx.field = 'layout_complete';
          throw new ManifestValidationError('layout_complete must be a boolean', resolveErrPath(pathCtx));
        }
        layoutComplete = rawShader.layout_complete;
      }

      // Parse workgroup_size
      let workgroupSize = null;
      if (rawShader.workgroup_size !== undefined && rawShader.workgroup_size !== null) {
        const wg = rawShader.workgroup_size;
        if (
          !Array.isArray(wg) ||
          wg.length !== 3 ||
          !isNonNegativeInt(wg[0]) ||
          wg[0] < 1 ||
          !isNonNegativeInt(wg[1]) ||
          wg[1] < 1 ||
          !isNonNegativeInt(wg[2]) ||
          wg[2] < 1
        ) {
          pathCtx.field = 'workgroup_size';
          throw new ManifestValidationError(
            'workgroup_size must be null or a 3-element array of positive integers',
            resolveErrPath(pathCtx)
          );
        }
        workgroupSize = [wg[0], wg[1], wg[2]];
      }

      // Parse bindings metadata and cross-link with resolved bind_group_layouts entries
      let bindings = [];
      let shaderSamplerHeapBindings = 0;
      let shaderResourceHeapBindings = 0;
      let shaderInlineSamplerBindings = 0;
      if (rawShader.bindings !== undefined) {
        pathCtx.field = 'bindings';
        if (!Array.isArray(rawShader.bindings)) {
          throw new ManifestValidationError('bindings must be an array', resolveErrPath(pathCtx));
        }
        const rawBindingsLen = rawShader.bindings.length;
        if (rawBindingsLen > 0) {
          shaderSlotBitmasks[0] = 0;
          shaderSlotBitmasks[1] = 0;
          shaderSlotBitmasks[2] = 0;
          shaderSlotBitmasks[3] = 0;
          if (usedShaderSeenSlots) {
            shaderSeenSlots.clear();
            usedShaderSeenSlots = false;
          }
          bindings = new Array(rawBindingsLen);
          for (let i = 0; i < rawBindingsLen; i += 1) {
            pathCtx.index = i;
            pathCtx.sub = null;
            const rec = parseBindingRecord(rawShader.bindings[i], pathCtx);
            if (rec.inLayout) {
              if (rec.group >= MAX_REFLECTED_GROUPS) {
                throw new ManifestValidationError(
                  `bind group index ${rec.group} exceeds reflection limit ${MAX_REFLECTED_GROUPS}`,
                  resolveErrPath(pathCtx, '.group')
                );
              }
              if (rec.group < 4 && rec.binding < 32) {
                const bit = 1 << rec.binding;
                if ((shaderSlotBitmasks[rec.group] & bit) !== 0) {
                  throw new ManifestValidationError(
                    `duplicate binding at @group(${rec.group}) @binding(${rec.binding})`,
                    resolveErrPath(pathCtx)
                  );
                }
                shaderSlotBitmasks[rec.group] |= bit;
              } else {
                const slotKey =
                  rec.group < 65536 && rec.binding < 65536
                    ? rec.group * 65536 + rec.binding
                    : `${rec.group}:${rec.binding}`;
                if (shaderSeenSlots.has(slotKey)) {
                  throw new ManifestValidationError(
                    `duplicate binding at @group(${rec.group}) @binding(${rec.binding})`,
                    resolveErrPath(pathCtx)
                  );
                }
                shaderSeenSlots.add(slotKey);
                usedShaderSeenSlots = true;
              }
            }
            const groupLayout = resolvedGroupLayouts[rec.group];
            if (groupLayout && rec.inLayout) {
              const gEntries = groupLayout.entries;
              for (let ei = 0; ei < gEntries.length; ei += 1) {
                if (gEntries[ei].binding === rec.binding) {
                  rec.layoutEntry = cloneLayoutEntry(gEntries[ei]);
                  break;
                }
              }
            }
            if (rec.source) {
              if (rec.source.kind === 'sampler_heap') {
                shaderSamplerHeapBindings += 1;
              } else if (rec.source.kind === 'resource_heap') {
                shaderResourceHeapBindings += 1;
              } else if (rec.source.kind === 'inline_sampler') {
                shaderInlineSamplerBindings += 1;
              }
            }
            bindings[i] = rec;
          }
          pathCtx.index = -1;
          pathCtx.sub = null;
        }
      }
      totalSamplerHeapBindings += shaderSamplerHeapBindings;
      totalResourceHeapBindings += shaderResourceHeapBindings;
      totalInlineSamplerBindings += shaderInlineSamplerBindings;
      const hasInlineSampler = shaderInlineSamplerBindings > 0;
      const hasResourceHeap = shaderResourceHeapBindings > 0;
      if (hasInlineSampler) {
        totalInlineSamplerStages += 1;
      }
      if (hasResourceHeap) {
        totalResourceHeapStages += 1;
      }

      // Parse vertex_inputs
      let vertexInputs = [];
      const rawVertexInputs =
        rawShader.vertex_inputs !== undefined ? rawShader.vertex_inputs : rawShader.vertexInputs;
      if (rawVertexInputs !== undefined) {
        pathCtx.field = 'vertex_inputs';
        if (!Array.isArray(rawVertexInputs)) {
          throw new ManifestValidationError('vertex_inputs must be an array', resolveErrPath(pathCtx));
        }
        const viLen = rawVertexInputs.length;
        if (viLen > 0) {
          vertexInputs = new Array(viLen);
          let viSorted = true;
          for (let i = 0; i < viLen; i += 1) {
            pathCtx.index = i;
            const vi = parseVertexInput(rawVertexInputs[i], pathCtx);
            if (i > 0 && vi.location < vertexInputs[i - 1].location) {
              viSorted = false;
            }
            vertexInputs[i] = vi;
          }
          pathCtx.index = -1;
          if (viLen > 1 && !viSorted) {
            vertexInputs.sort((a, b) => a.location - b.location);
          }
        }
      }

      // Parse fragment_outputs
      let fragmentOutputs = [];
      const rawFragmentOutputs =
        rawShader.fragment_outputs !== undefined
          ? rawShader.fragment_outputs
          : rawShader.fragmentOutputs;
      if (rawFragmentOutputs !== undefined) {
        pathCtx.field = 'fragment_outputs';
        if (!Array.isArray(rawFragmentOutputs)) {
          throw new ManifestValidationError('fragment_outputs must be an array', resolveErrPath(pathCtx));
        }
        const foLen = rawFragmentOutputs.length;
        if (foLen > 0) {
          fragmentOutputs = new Array(foLen);
          let foSorted = true;
          for (let i = 0; i < foLen; i += 1) {
            pathCtx.index = i;
            const fo = parseFragmentOutput(rawFragmentOutputs[i], pathCtx);
            if (i > 0 && fo.location < fragmentOutputs[i - 1].location) {
              foSorted = false;
            }
            fragmentOutputs[i] = fo;
          }
          pathCtx.index = -1;
          if (foLen > 1 && !foSorted) {
            fragmentOutputs.sort((a, b) => a.location - b.location);
          }
        }
      }

      // Parse optional FSSM vs_outputs / ps_inputs semantic maps (#2085)
      pathCtx.field = 'vs_outputs';
      pathCtx.index = -1;
      const vsOutputs = parseStageParamList(
        rawShader.vs_outputs !== undefined ? rawShader.vs_outputs : rawShader.vsOutputs,
        'vs_outputs',
        stage,
        'vertex',
        pathCtx
      );
      pathCtx.field = 'ps_inputs';
      pathCtx.index = -1;
      const psInputs = parseStageParamList(
        rawShader.ps_inputs !== undefined ? rawShader.ps_inputs : rawShader.psInputs,
        'ps_inputs',
        stage,
        'fragment',
        pathCtx
      );

      // Parse optional rect_list_expanded (vertex-only), ro_pack, and st_spill (#2419, #663)
      let rectListExpanded = false;
      const rawRectListExpanded =
        rawShader.rect_list_expanded !== undefined
          ? rawShader.rect_list_expanded
          : rawShader.rectListExpanded;
      if (rawRectListExpanded !== undefined) {
        if (typeof rawRectListExpanded !== 'boolean') {
          pathCtx.field = 'rect_list_expanded';
          pathCtx.index = -1;
          throw new ManifestValidationError(
            'rect_list_expanded must be a boolean',
            resolveErrPath(pathCtx)
          );
        }
        if (rawRectListExpanded === true && stage !== 'vertex') {
          pathCtx.field = 'rect_list_expanded';
          pathCtx.index = -1;
          throw new ManifestValidationError(
            'rect_list_expanded is only valid on vertex stages',
            resolveErrPath(pathCtx)
          );
        }
        rectListExpanded = rawRectListExpanded;
      }

      let roPack = null;
      const rawRoPack =
        rawShader.ro_pack !== undefined ? rawShader.ro_pack : rawShader.roPack;
      if (rawRoPack !== undefined && rawRoPack !== null) {
        pathCtx.field = 'ro_pack';
        pathCtx.index = -1;
        roPack = parseRoPackLayoutInternal(rawRoPack, pathCtx, null, null, null);
      }

      let stSpill = null;
      const rawStSpill =
        rawShader.st_spill !== undefined ? rawShader.st_spill : rawShader.stSpill;
      if (rawStSpill !== undefined && rawStSpill !== null) {
        pathCtx.field = 'st_spill';
        pathCtx.index = -1;
        stSpill = parseStSpillLayoutInternal(rawStSpill, pathCtx, null, null, null);
      }

      // Parse requires_lowering
      let requiresLowering = [];
      if (rawShader.requires_lowering !== undefined) {
        pathCtx.field = 'requires_lowering';
        if (!Array.isArray(rawShader.requires_lowering)) {
          throw new ManifestValidationError('requires_lowering must be an array', resolveErrPath(pathCtx));
        }
        const rlLen = rawShader.requires_lowering.length;
        if (rlLen > 0) {
          requiresLowering = new Array(rlLen);
          for (let i = 0; i < rlLen; i += 1) {
            pathCtx.index = i;
            requiresLowering[i] = parseLoweringNeed(rawShader.requires_lowering[i], pathCtx);
          }
          pathCtx.index = -1;
        }
      }

      // Parse limit_violations
      let limitViolations = [];
      if (rawShader.limit_violations !== undefined) {
        pathCtx.field = 'limit_violations';
        if (!Array.isArray(rawShader.limit_violations)) {
          throw new ManifestValidationError('limit_violations must be an array', resolveErrPath(pathCtx));
        }
        const lvLen = rawShader.limit_violations.length;
        if (lvLen > 0) {
          limitViolations = new Array(lvLen);
          for (let i = 0; i < lvLen; i += 1) {
            pathCtx.index = i;
            limitViolations[i] = parseLimitViolation(rawShader.limit_violations[i], pathCtx);
          }
          pathCtx.index = -1;
        }
      }

      pathCtx.field = null;
      pathCtx.index = -1;
      pathCtx.sub = null;
      const vertexInputMode = resolveVertexInputMode(rawShader, stage, vertexInputs, pathCtx);
      const isVertexIndexStage = stage === 'vertex' && vertexInputMode === 'vertex_index';
      if (isVertexIndexStage) {
        totalVertexIndexStages += 1;
      }

      const shaderRecord = {
        hash,
        hashHex,
        bareHashHex,
        stage,
        visibility,
        entryPoint: rawEntryPoint,
        entry_point: rawEntryPoint,
        name: shaderName,
        pipelineLayoutId: pipelineLayoutIdHex,
        pipeline_layout: pipelineLayoutIdHex,
        bindGroupLayoutIds,
        bind_group_layouts: bindGroupLayoutIds.length > 0 ? bindGroupLayoutIds.slice() : [],
        bindGroupLayouts: resolvedGroupLayouts,
        layoutComplete,
        layout_complete: layoutComplete,
        workgroupSize,
        workgroup_size: workgroupSize ? [workgroupSize[0], workgroupSize[1], workgroupSize[2]] : null,
        bindings,
        vertexInputs,
        vertex_inputs: vertexInputs,
        vertexInputMode,
        vertex_input_mode: vertexInputMode,
        isVertexIndexStage,
        fragmentOutputs,
        fragment_outputs: fragmentOutputs,
        vsOutputs,
        vs_outputs: vsOutputs,
        psInputs,
        ps_inputs: psInputs,
        requiresLowering,
        requires_lowering: requiresLowering,
        limitViolations,
        limit_violations: limitViolations,
        samplerHeapBindings: shaderSamplerHeapBindings,
        resourceHeapBindings: shaderResourceHeapBindings,
        inlineSamplerBindings: shaderInlineSamplerBindings,
        hasInlineSampler,
        hasResourceHeap,
        hasRoPack: roPack !== null,
        roPack,
        ro_pack: roPack,
        hasStSpill: stSpill !== null,
        stSpill,
        st_spill: stSpill,
        rectListExpanded,
        rect_list_expanded: rectListExpanded,
      };

      shaders.set(hashHex, shaderRecord);
      shadersByHash.set(hash, shaderRecord);
      shadersByBareHex.set(bareHashHex, shaderRecord);

      addShaderToNameIndex(shadersByName, rawEntryPoint, shaderRecord);
      addShaderToNameIndex(shadersByName, `${stage}:${rawEntryPoint}`, shaderRecord);
      if (shaderName && shaderName !== rawEntryPoint) {
        addShaderToNameIndex(shadersByName, shaderName, shaderRecord);
      }
    }

    // 4. Parse pre-merged pipelines table (optional)
    const pipelines = new Map();
    if (raw.pipelines !== undefined) {
      if (!isPlainObject(raw.pipelines)) {
        throw new ManifestValidationError('pipelines must be an object', 'pipelines');
      }
      const rawPipelinesMap = raw.pipelines;
      pathCtx.section = 'pipelines';
      for (const rawKey in rawPipelinesMap) {
        if (!hasOwn(rawPipelinesMap, rawKey)) continue;
        const rawPipeline = rawPipelinesMap[rawKey];
        pathCtx.key = rawKey;
        pathCtx.field = null;
        pathCtx.index = -1;
        pathCtx.sub = null;
        if (!isPlainObject(rawPipeline)) {
          throw new ManifestValidationError('pipeline record must be an object', resolveErrPath(pathCtx));
        }
        if (!isPlainObject(rawPipeline.stages)) {
          pathCtx.field = 'stages';
          throw new ManifestValidationError('stages must be an object', resolveErrPath(pathCtx));
        }

        const stages = {};
        const stageList = [];
        const rawPipeStages = rawPipeline.stages;
        pathCtx.field = 'stages';
        for (const rawStage in rawPipeStages) {
          if (!hasOwn(rawPipeStages, rawStage)) continue;
          const rawShaderHash = rawPipeStages[rawStage];
          pathCtx.sub = rawStage;
          const stage = validateStageName(rawStage, pathCtx);
          const { hash: shHash, hashHex: shHex } = validateHashKey(rawShaderHash, pathCtx);
          if (!shadersByHash.has(shHash)) {
            throw new ManifestValidationError(
              `references unknown shader ${shHex}`,
              resolveErrPath(pathCtx)
            );
          }
          stages[stage] = shHex;
          stageList.push({ stage, hash: shHash, hashHex: shHex });
        }
        pathCtx.sub = null;
        if (stageList.length > 1) {
          stageList.sort(
            (a, b) =>
              STAGE_ORDER[a.stage] - STAGE_ORDER[b.stage] ||
              (a.hash < b.hash ? -1 : a.hash > b.hash ? 1 : 0)
          );
        }
        let canonicalKey = '';
        if (stageList.length === 1) {
          canonicalKey = stageList[0].hashHex;
        } else if (stageList.length === 2) {
          canonicalKey = `${stageList[0].hashHex}+${stageList[1].hashHex}`;
        } else if (stageList.length > 2) {
          canonicalKey = stageList[0].hashHex;
          for (let i = 1; i < stageList.length; i += 1) {
            canonicalKey += `+${stageList[i].hashHex}`;
          }
        }

        let pipelineLayoutIdHex = null;
        if (rawPipeline.pipeline_layout !== undefined && rawPipeline.pipeline_layout !== null) {
          pathCtx.field = 'pipeline_layout';
          const { hashHex: plHex } = validateHashKey(rawPipeline.pipeline_layout, pathCtx);
          if (raw.pipeline_layouts !== undefined && !pipelineLayouts.has(plHex)) {
            throw new ManifestValidationError(
              `references unknown pipeline_layout ${plHex}`,
              resolveErrPath(pathCtx)
            );
          }
          pipelineLayoutIdHex = plHex;
        }

        let bindGroupLayoutIds = [];
        let resolvedGroupLayouts = [];
        if (rawPipeline.bind_group_layouts !== undefined) {
          pathCtx.field = 'bind_group_layouts';
          if (!Array.isArray(rawPipeline.bind_group_layouts)) {
            throw new ManifestValidationError('bind_group_layouts must be an array', resolveErrPath(pathCtx));
          }
          const pbLen = rawPipeline.bind_group_layouts.length;
          if (pbLen > 0) {
            bindGroupLayoutIds = new Array(pbLen);
            resolvedGroupLayouts = new Array(pbLen);
            for (let g = 0; g < pbLen; g += 1) {
              pathCtx.index = g;
              const { hashHex: bglHex } = validateHashKey(rawPipeline.bind_group_layouts[g], pathCtx);
              const bgl = bindGroupLayouts.get(bglHex);
              if (!bgl) {
                throw new ManifestValidationError(
                  `references unknown bind_group_layout ${bglHex}`,
                  resolveErrPath(pathCtx)
                );
              }
              bindGroupLayoutIds[g] = bglHex;
              const srcEntries = bgl.entries;
              const clonedEntries = new Array(srcEntries.length);
              for (let ei = 0; ei < srcEntries.length; ei += 1) {
                clonedEntries[ei] = cloneLayoutEntry(srcEntries[ei]);
              }
              resolvedGroupLayouts[g] = {
                group: g,
                id: bgl.id,
                idHex: bgl.idHex,
                entries: clonedEntries,
              };
            }
            pathCtx.index = -1;
          }
        }

        const layoutComplete =
          rawPipeline.layout_complete !== undefined ? rawPipeline.layout_complete : true;
        if (typeof layoutComplete !== 'boolean') {
          pathCtx.field = 'layout_complete';
          throw new ManifestValidationError('layout_complete must be a boolean', resolveErrPath(pathCtx));
        }

        let limitViolations = [];
        if (rawPipeline.limit_violations !== undefined) {
          pathCtx.field = 'limit_violations';
          if (!Array.isArray(rawPipeline.limit_violations)) {
            throw new ManifestValidationError('limit_violations must be an array', resolveErrPath(pathCtx));
          }
          const lvLen = rawPipeline.limit_violations.length;
          if (lvLen > 0) {
            limitViolations = new Array(lvLen);
            for (let i = 0; i < lvLen; i += 1) {
              pathCtx.index = i;
              limitViolations[i] = parseLimitViolation(rawPipeline.limit_violations[i], pathCtx);
            }
            pathCtx.index = -1;
          }
        }

        pipelines.set(canonicalKey, {
          key: canonicalKey,
          rawKey,
          stages,
          stageList,
          pipelineLayoutId: pipelineLayoutIdHex,
          pipeline_layout: pipelineLayoutIdHex,
          bindGroupLayoutIds,
          bind_group_layouts: bindGroupLayoutIds.length > 0 ? bindGroupLayoutIds.slice() : [],
          bindGroupLayouts: resolvedGroupLayouts,
          layoutComplete,
          layout_complete: layoutComplete,
          limitViolations,
          limit_violations: limitViolations,
        });
      }
    }

    const summary = {
      shaderCount: shaders.size,
      stageCount: shaders.size,
      stagesIndexed: shaders.size,
      bindGroupLayoutCount: bindGroupLayouts.size,
      pipelineLayoutCount: pipelineLayouts.size,
      pipelineCount: pipelines.size,
      samplerHeapBindings: totalSamplerHeapBindings,
      resourceHeapStages: totalResourceHeapStages,
      resourceHeapBindings: totalResourceHeapBindings,
      inlineSamplerStages: totalInlineSamplerStages,
      inlineSamplerBindings: totalInlineSamplerBindings,
      vertexIndexStages: totalVertexIndexStages,
    };

    return {
      schemaVersion: LAYOUT_MANIFEST_SCHEMA_VERSION,
      schema_version: LAYOUT_MANIFEST_SCHEMA_VERSION,
      registerConvention,
      register_convention: registerConvention,
      bindGroupLayouts,
      bindGroupLayoutsByBigInt,
      pipelineLayouts,
      pipelineLayoutsByBigInt,
      shaders,
      shadersByHash,
      shadersByBareHex,
      shadersByName,
      pipelines,
      stageCount: shaders.size,
      stagesIndexed: shaders.size,
      samplerHeapBindings: totalSamplerHeapBindings,
      resourceHeapStages: totalResourceHeapStages,
      resourceHeapBindings: totalResourceHeapBindings,
      inlineSamplerStages: totalInlineSamplerStages,
      inlineSamplerBindings: totalInlineSamplerBindings,
      vertexIndexStages: totalVertexIndexStages,
      summary,
    };
  }

  function normalizeSidecarViewDimension(rawDim, isStorage, path) {
    if (rawDim === undefined || rawDim === null) {
      return CANONICAL_VIEW_DIMENSIONS['2d'];
    }
    if (typeof rawDim !== 'string') {
      throw new ManifestValidationError(
        `view_dimension must be a string, got ${JSON.stringify(rawDim)}`,
        resolveErrPath(path)
      );
    }
    const validSet = isStorage ? VALID_STORAGE_TEXTURE_VIEW_DIMENSIONS : VALID_TEXTURE_VIEW_DIMENSIONS;
    if (validSet.has(rawDim)) {
      return CANONICAL_VIEW_DIMENSIONS[rawDim] || rawDim;
    }
    const normalized = rawDim.trim().toLowerCase().replace(/_/g, '-');
    if (!validSet.has(normalized)) {
      throw new ManifestValidationError(
        `invalid view_dimension ${JSON.stringify(rawDim)}`,
        resolveErrPath(path)
      );
    }
    return CANONICAL_VIEW_DIMENSIONS[normalized] || normalized;
  }

  function normalizeSidecarSampleType(rawSampleType, path) {
    if (rawSampleType === undefined || rawSampleType === null) {
      return CANONICAL_SAMPLE_TYPES.float;
    }
    if (typeof rawSampleType !== 'string') {
      throw new ManifestValidationError(
        `sample_type must be a string, got ${JSON.stringify(rawSampleType)}`,
        resolveErrPath(path)
      );
    }
    if (VALID_TEXTURE_SAMPLE_TYPES.has(rawSampleType)) {
      return CANONICAL_SAMPLE_TYPES[rawSampleType] || rawSampleType;
    }
    const normalized = rawSampleType.trim().toLowerCase().replace(/_/g, '-');
    if (!VALID_TEXTURE_SAMPLE_TYPES.has(normalized)) {
      throw new ManifestValidationError(
        `invalid sample_type ${JSON.stringify(rawSampleType)}`,
        resolveErrPath(path)
      );
    }
    return CANONICAL_SAMPLE_TYPES[normalized] || normalized;
  }

  function parseSidecarVertexInput(raw, path, internStr = null) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('vertex_input must be an object', resolveErrPath(path));
    }
    if (!isNonNegativeInt(raw.location)) {
      throw new ManifestValidationError(
        `invalid location ${JSON.stringify(raw.location)}`,
        resolveErrPath(path, '.location')
      );
    }
    const rawVbSlot = raw.vb_slot !== undefined ? raw.vb_slot : raw.vbSlot;
    if (rawVbSlot !== undefined && !isNonNegativeInt(rawVbSlot)) {
      throw new ManifestValidationError(
        `vb_slot must be a non-negative uint32 integer, got ${JSON.stringify(rawVbSlot)}`,
        resolveErrPath(path, '.vb_slot')
      );
    }
    const rawByteOffset = raw.byte_offset !== undefined ? raw.byte_offset : raw.byteOffset;
    if (rawByteOffset !== undefined && !isNonNegativeInt(rawByteOffset)) {
      throw new ManifestValidationError(
        `byte_offset must be a non-negative uint32 integer, got ${JSON.stringify(rawByteOffset)}`,
        resolveErrPath(path, '.byte_offset')
      );
    }
    let components = null;
    if (raw.components !== undefined && raw.components !== null) {
      if (!isNonNegativeInt(raw.components)) {
        throw new ManifestValidationError(
          `components must be a non-negative uint32 integer, got ${JSON.stringify(raw.components)}`,
          resolveErrPath(path, '.components')
        );
      }
      components = raw.components;
    }
    const rawComponentType =
      raw.component_type !== undefined ? raw.component_type : raw.componentType;
    if (rawComponentType !== undefined && rawComponentType !== null && typeof rawComponentType !== 'string') {
      throw new ManifestValidationError(
        'component_type must be a string or null',
        resolveErrPath(path, '.component_type')
      );
    }
    const rawFetchFormat = raw.fetch_format !== undefined ? raw.fetch_format : raw.fetchFormat;
    if (rawFetchFormat !== undefined && rawFetchFormat !== null && typeof rawFetchFormat !== 'string') {
      throw new ManifestValidationError(
        'fetch_format must be a string or null',
        resolveErrPath(path, '.fetch_format')
      );
    }
    if (raw.format !== undefined && raw.format !== null && typeof raw.format !== 'string') {
      throw new ManifestValidationError('format must be a string or null', resolveErrPath(path, '.format'));
    }
    const intern = internStr || passthroughOrNull;
    const fetchFormat = rawFetchFormat !== undefined && rawFetchFormat !== null ? intern(rawFetchFormat) : null;
    const format =
      raw.format !== undefined && raw.format !== null ? intern(raw.format) : fetchFormat;
    const componentType =
      rawComponentType !== undefined && rawComponentType !== null ? intern(rawComponentType) : null;
    const typeStr =
      typeof raw.type === 'string' ? intern(raw.type) : componentType || 'unknown';
    return {
      location: raw.location,
      vb_slot: rawVbSlot !== undefined ? rawVbSlot : null,
      vbSlot: rawVbSlot !== undefined ? rawVbSlot : null,
      byte_offset: rawByteOffset !== undefined ? rawByteOffset : null,
      byteOffset: rawByteOffset !== undefined ? rawByteOffset : null,
      components,
      component_type: componentType,
      componentType,
      fetch_format: fetchFormat,
      fetchFormat,
      type: typeStr,
      format,
    };
  }

  function parseStageParamInfo(raw, path, idx) {
    if (!isPlainObject(raw)) {
      throw new ManifestValidationError(
        'stage param entry must be an object',
        resolveErrPath(path, idx >= 0 ? `[${idx}]` : '')
      );
    }
    const rawSemanticReg =
      raw.semantic_reg !== undefined ? raw.semantic_reg : raw.semanticReg;
    if (!isNonNegativeInt(rawSemanticReg) || rawSemanticReg > 0xff) {
      throw new ManifestValidationError(
        `semantic_reg must be an integer in 0..255, got ${JSON.stringify(rawSemanticReg)}`,
        resolveErrPath(path, idx >= 0 ? `[${idx}].semantic_reg` : '.semantic_reg')
      );
    }
    const location = raw.location;
    if (!isNonNegativeInt(location)) {
      throw new ManifestValidationError(
        `location must be a non-negative uint32 integer, got ${JSON.stringify(location)}`,
        resolveErrPath(path, idx >= 0 ? `[${idx}].location` : '.location')
      );
    }
    let mask = null;
    if (raw.mask !== undefined && raw.mask !== null) {
      if (!isNonNegativeInt(raw.mask) || raw.mask > 0x0f) {
        throw new ManifestValidationError(
          `mask must be an integer in 0..15, got ${JSON.stringify(raw.mask)}`,
          resolveErrPath(path, idx >= 0 ? `[${idx}].mask` : '.mask')
        );
      }
      mask = raw.mask;
    }
    if (location < 2048) {
      const cacheKey = (rawSemanticReg << 16) | (location << 5) | (mask === null ? 16 : mask);
      const cached = STAGE_PARAM_INFO_CACHE.get(cacheKey);
      if (cached !== undefined) {
        if (STAGE_PARAM_INFO_CACHE.size > 1) {
          STAGE_PARAM_INFO_CACHE.delete(cacheKey);
          STAGE_PARAM_INFO_CACHE.set(cacheKey, cached);
        }
        return cached;
      }
      const entry =
        mask !== null
          ? Object.freeze({
              semantic_reg: rawSemanticReg,
              semanticReg: rawSemanticReg,
              location,
              mask,
            })
          : Object.freeze({
              semantic_reg: rawSemanticReg,
              semanticReg: rawSemanticReg,
              location,
            });
      if (STAGE_PARAM_INFO_CACHE.size >= STAGE_PARAM_INFO_CACHE_LIMIT) {
        const oldestKey = STAGE_PARAM_INFO_CACHE.keys().next().value;
        STAGE_PARAM_INFO_CACHE.delete(oldestKey);
      }
      STAGE_PARAM_INFO_CACHE.set(cacheKey, entry);
      return entry;
    }
    const entry = {
      semantic_reg: rawSemanticReg,
      semanticReg: rawSemanticReg,
      location,
    };
    if (mask !== null) {
      entry.mask = mask;
    }
    return Object.freeze(entry);
  }

  function parseStageParamList(rawList, fieldName, stage, expectedStage, path) {
    if (rawList === undefined || rawList === null) {
      return EMPTY_ARRAY;
    }
    if (!Array.isArray(rawList)) {
      throw new ManifestValidationError(`${fieldName} must be an array`, resolveErrPath(path));
    }
    const len = rawList.length;
    if (len === 0) {
      return EMPTY_ARRAY;
    }
    if (stage !== expectedStage) {
      throw new ManifestValidationError(
        `${fieldName} is only valid on ${expectedStage} stages`,
        resolveErrPath(path)
      );
    }
    const out = new Array(len);
    for (let i = 0; i < len; i += 1) {
      out[i] = parseStageParamInfo(rawList[i], path, i);
    }
    return Object.freeze(out);
  }

  function buildSidecarLayoutEntry(rec, visibility) {
    if (rec.kind === 'uniform') {
      return {
        binding: rec.binding,
        visibility,
        buffer: {
          type: 'uniform',
          hasDynamicOffset: false,
          minBindingSize: rec.minBindingSizeBytes || 0,
        },
      };
    }
    if (rec.kind === 'storage') {
      return {
        binding: rec.binding,
        visibility,
        buffer: {
          type: 'storage',
          hasDynamicOffset: false,
          minBindingSize: rec.minBindingSizeBytes || 0,
        },
      };
    }
    if (rec.kind === 'read_only_storage') {
      return {
        binding: rec.binding,
        visibility,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
          minBindingSize: rec.minBindingSizeBytes || 0,
        },
      };
    }
    if (rec.kind === 'texture') {
      return {
        binding: rec.binding,
        visibility,
        texture: {
          sampleType: rec.sampleType || 'float',
          viewDimension: rec.viewDimension || '2d',
          multisampled: Boolean(rec.multisampled),
        },
      };
    }
    if (rec.kind === 'storage_texture') {
      if (typeof rec.storageFormat === 'string' && rec.storageFormat.length > 0) {
        return {
          binding: rec.binding,
          visibility,
          storageTexture: {
            access: 'write-only',
            format: rec.storageFormat,
            viewDimension: rec.viewDimension || '2d',
          },
        };
      }
      return null;
    }
    if (rec.kind === 'sampler') {
      return {
        binding: rec.binding,
        visibility,
        sampler: { type: 'filtering' },
      };
    }
    if (rec.kind === 'comparison_sampler') {
      return {
        binding: rec.binding,
        visibility,
        sampler: { type: 'comparison' },
      };
    }
    return null;
  }

  function getOrCreateCompactSidecarLayoutEntry(
    rec,
    visibility,
    layoutEntryIntPool,
    layoutEntryPool,
    layoutEntryJsonMap,
    layoutEntryIdMap,
    entryIdCounter
  ) {
    const kind = rec.kind;
    const binding = rec.binding;
    let intKey = -1;
    let strKey = null;

    if (kind === 'uniform' || kind === 'storage' || kind === 'read_only_storage') {
      const minSize = rec.minBindingSizeBytes || 0;
      if (binding < 1024 && minSize < 16384) {
        const tag = kind === 'uniform' ? 1 : kind === 'storage' ? 2 : 3;
        intKey = (tag << 27) | (visibility << 24) | (binding << 14) | minSize;
      } else {
        strKey = `b:${visibility}:${binding}:${kind}:${minSize}`;
      }
    } else if (kind === 'texture') {
      const sampleType = rec.sampleType || 'float';
      const viewDim = rec.viewDimension || '2d';
      const sampleCode = SAMPLE_TYPE_TO_CODE[sampleType];
      const dimCode = VIEW_DIM_TO_CODE[viewDim];
      if (binding < 1024 && sampleCode !== undefined && dimCode !== undefined) {
        intKey =
          (4 << 27) |
          (visibility << 24) |
          (binding << 14) |
          (sampleCode << 4) |
          (dimCode << 1) |
          (rec.multisampled ? 1 : 0);
      } else {
        strKey = `t:${visibility}:${binding}:${sampleType}:${viewDim}:${rec.multisampled ? 1 : 0}`;
      }
    } else if (kind === 'sampler' || kind === 'comparison_sampler') {
      if (binding < 1024) {
        intKey =
          (5 << 27) |
          (visibility << 24) |
          (binding << 14) |
          (kind === 'comparison_sampler' ? 1 : 0);
      } else {
        strKey = `s:${visibility}:${binding}:${kind}`;
      }
    } else if (kind === 'storage_texture') {
      if (typeof rec.storageFormat !== 'string' || rec.storageFormat.length === 0) {
        return null;
      }
      strKey = `st:${visibility}:${binding}:${rec.storageFormat}:${rec.viewDimension || '2d'}`;
    } else {
      return null;
    }

    const existing = intKey >= 0 ? layoutEntryIntPool.get(intKey) : layoutEntryPool.get(strKey);
    if (existing !== undefined) {
      return existing;
    }

    const created = buildSidecarLayoutEntry(rec, visibility);
    if (!created) {
      return null;
    }
    if (created.buffer) Object.freeze(created.buffer);
    else if (created.texture) Object.freeze(created.texture);
    else if (created.storageTexture) Object.freeze(created.storageTexture);
    else if (created.sampler) Object.freeze(created.sampler);
    Object.freeze(created);
    TRUSTED_LAYOUT_ENTRIES.add(created);
    if (intKey >= 0) {
      if (layoutEntryIntPool.size < MAX_PARSE_POOL_SIZE) {
        layoutEntryIntPool.set(intKey, created);
      }
    } else if (layoutEntryPool.size < MAX_PARSE_POOL_SIZE) {
      layoutEntryPool.set(strKey, created);
    }
    if (layoutEntryIdMap !== null) {
      const nextId = entryIdCounter.next;
      entryIdCounter.next = nextId + 1;
      layoutEntryIdMap.set(created, nextId);
    }
    if (layoutEntryJsonMap !== null) {
      layoutEntryJsonMap.set(created, serializeLayoutEntryJson(created));
    }
    return created;
  }

  function sidecarKindToResource(kind) {
    if (kind === 'uniform' || kind === 'storage' || kind === 'read_only_storage') {
      return CANONICAL_RESOURCE_KINDS.buffer;
    }
    if (kind === 'texture') return CANONICAL_RESOURCE_KINDS.texture;
    if (kind === 'storage_texture') return CANONICAL_RESOURCE_KINDS.storageTexture;
    if (kind === 'sampler' || kind === 'comparison_sampler') {
      return CANONICAL_RESOURCE_KINDS.sampler;
    }
    return CANONICAL_RESOURCE_KINDS.buffer;
  }

  /**
   * Construct the public sidecar index API object in an isolated scope so its closures
   * (`getStage`, `getStageByHashFast`, `hasStage`, `getStats`, `resetStats`) cannot retain any
   * raw JSON payload or parse-time interning tables after `parseStageReflectionSidecar` returns.
   */
  function createParsedStageSidecar(
    version,
    stages,
    stagesByHash,
    stagesByBareHex,
    stagesBySafeInt,
    totals,
    maxNegativeCacheSize
  ) {
    const stageCount = stages.size;
    const inlineSamplerStages = totals.inlineSamplerStages;
    const inlineSamplerBindings = totals.inlineSamplerBindings;
    const resourceHeapStages = totals.resourceHeapStages;
    const resourceHeapBindings = totals.resourceHeapBindings;
    const samplerHeapBindings = totals.samplerHeapBindings;
    const vertexIndexStages = totals.vertexIndexStages;
    const unresolvedBindings = totals.unresolvedBindings || 0;
    const cbvIndexedHeapBindings = totals.cbvIndexedHeapBindings || 0;
    const laneIndexedHeapBindings = totals.laneIndexedHeapBindings || 0;
    const meshOutputStages = totals.meshOutputStages || 0;
    const rtArenaStages = totals.rtArenaStages || 0;
    const roPackStages = totals.roPackStages || 0;
    const stSpillStages = totals.stSpillStages || 0;
    const rectListExpandedStages = totals.rectListExpandedStages || 0;

    const negativeHashCache = new Set();
    const negativeQueryCache = new Set();

    const lookupStats = {
      lookupHits: 0,
      lookupMisses: 0,
      fastHashLookups: 0,
      fastHashHits: 0,
      negativeLookupHits: 0,
    };

    const summary = {
      stageCount,
      stagesIndexed: stageCount,
      inlineSamplerStages,
      inlineSamplerBindings,
      resourceHeapStages,
      resourceHeapBindings,
      samplerHeapBindings,
      vertexIndexStages,
    };
    Object.defineProperties(summary, {
      unresolvedBindings: { value: unresolvedBindings, enumerable: false, configurable: true },
      cbvIndexedHeapBindings: { value: cbvIndexedHeapBindings, enumerable: false, configurable: true },
      laneIndexedHeapBindings: { value: laneIndexedHeapBindings, enumerable: false, configurable: true },
      meshOutputStages: { value: meshOutputStages, enumerable: false, configurable: true },
      rtArenaStages: { value: rtArenaStages, enumerable: false, configurable: true },
      roPackStages: { value: roPackStages, enumerable: false, configurable: true },
      stSpillStages: { value: stSpillStages, enumerable: false, configurable: true },
      rectListExpandedStages: { value: rectListExpandedStages, enumerable: false, configurable: true },
    });

    return {
      schema: STAGE_REFLECTION_SCHEMA,
      version,
      stages,
      stagesByHash,
      _byHashBigInt: stagesByHash,
      stagesByHex: stages,
      stagesByBareHex,
      stageCount,
      stagesIndexed: stageCount,
      inlineSamplerStages,
      inlineSamplerBindings,
      resourceHeapStages,
      resourceHeapBindings,
      samplerHeapBindings,
      vertexIndexStages,
      unresolvedBindings,
      cbvIndexedHeapBindings,
      laneIndexedHeapBindings,
      meshOutputStages,
      rtArenaStages,
      roPackStages,
      stSpillStages,
      rectListExpandedStages,
      summary,
      getStageByHashFast(hashBigIntOrNum, stage) {
        return lookupFastHash(
          hashBigIntOrNum,
          stage,
          stagesByHash,
          stagesBySafeInt,
          negativeHashCache,
          maxNegativeCacheSize,
          lookupStats
        );
      },
      getStage(hashKey) {
        if (typeof hashKey === 'bigint' || typeof hashKey === 'number') {
          return lookupFastHash(
            hashKey,
            undefined,
            stagesByHash,
            stagesBySafeInt,
            negativeHashCache,
            maxNegativeCacheSize,
            lookupStats
          );
        }

        if (
          typeof hashKey === 'string' &&
          maxNegativeCacheSize > 0 &&
          hashKey.length > 0 &&
          hashKey.length <= MAX_NEGATIVE_STRING_KEY_LENGTH &&
          negativeQueryCache.has(hashKey)
        ) {
          negativeQueryCache.delete(hashKey);
          negativeQueryCache.add(hashKey);
          lookupStats.negativeLookupHits += 1;
          lookupStats.lookupMisses += 1;
          return undefined;
        }

        const found = lookupByNormalizedHash(
          hashKey,
          stages,
          stagesByBareHex,
          stagesByHash,
          null,
          stagesBySafeInt
        );
        if (found !== undefined) {
          lookupStats.lookupHits += 1;
        } else {
          if (
            typeof hashKey === 'string' &&
            maxNegativeCacheSize > 0 &&
            hashKey.length > 0 &&
            hashKey.length <= MAX_NEGATIVE_STRING_KEY_LENGTH
          ) {
            rememberBoundedNegativeKey(negativeQueryCache, hashKey, maxNegativeCacheSize);
          }
          lookupStats.lookupMisses += 1;
        }
        return found;
      },
      hasStage(hashKey) {
        return (
          lookupByNormalizedHash(
            hashKey,
            stages,
            stagesByBareHex,
            stagesByHash,
            null,
            stagesBySafeInt
          ) !== undefined
        );
      },
      resetStats() {
        lookupStats.lookupHits = 0;
        lookupStats.lookupMisses = 0;
        lookupStats.fastHashLookups = 0;
        lookupStats.fastHashHits = 0;
        lookupStats.negativeLookupHits = 0;
      },
      clear(options = {}) {
        stages.clear();
        stagesByHash.clear();
        stagesByBareHex.clear();
        stagesBySafeInt.clear();
        negativeHashCache.clear();
        negativeQueryCache.clear();
        if (options && options.resetStats) {
          lookupStats.lookupHits = 0;
          lookupStats.lookupMisses = 0;
          lookupStats.fastHashLookups = 0;
          lookupStats.fastHashHits = 0;
          lookupStats.negativeLookupHits = 0;
        }
      },
      destroy() {
        this.clear({ resetStats: true });
      },
      getStats() {
        const lookupHits = sanitizeNonNegativeInt(lookupStats.lookupHits);
        const lookupMisses = sanitizeNonNegativeInt(lookupStats.lookupMisses);
        const fastHashLookups = sanitizeNonNegativeInt(lookupStats.fastHashLookups);
        const fastHashHits = Math.min(
          sanitizeNonNegativeInt(lookupStats.fastHashHits),
          fastHashLookups
        );
        const negativeLookupHits = Math.min(
          sanitizeNonNegativeInt(lookupStats.negativeLookupHits),
          lookupMisses
        );
        const stats = {
          stageCount,
          stagesIndexed: stageCount,
          inlineSamplerStages,
          inlineSamplerBindings,
          resourceHeapStages,
          resourceHeapBindings,
          samplerHeapBindings,
          vertexIndexStages,
          lookupHits,
          lookupMisses,
          lookupHitRate: computeLookupHitRate(lookupHits, lookupMisses),
          fastHashLookups,
          fastHashHits,
          negativeLookupHits,
        };
        Object.defineProperties(stats, {
          unresolvedBindings: { value: unresolvedBindings, enumerable: false, configurable: true },
          cbvIndexedHeapBindings: { value: cbvIndexedHeapBindings, enumerable: false, configurable: true },
          laneIndexedHeapBindings: { value: laneIndexedHeapBindings, enumerable: false, configurable: true },
          meshOutputStages: { value: meshOutputStages, enumerable: false, configurable: true },
          rtArenaStages: { value: rtArenaStages, enumerable: false, configurable: true },
          roPackStages: { value: roPackStages, enumerable: false, configurable: true },
          stSpillStages: { value: stSpillStages, enumerable: false, configurable: true },
          rectListExpandedStages: { value: rectListExpandedStages, enumerable: false, configurable: true },
        });
        return stats;
      },
    };
  }

  /**
   * Parse and validate a `playgta6-stage-reflection` v1/v2/v3 sidecar JSON document
   * (e.g., `splash.wgsl.pack.reflect.json` emitted by `tools/stage_reflection_sidecar.py`
   * and consumed by `runtime/gpu/stage_reflection.cpp`).
   *
   * Validates all v1/v2/v3 binding sources (`table`, `root_constants`, `root_descriptor` with
   * optional v2+ `table_byte_offset`, `static_sampler`, `inline_sampler`, `sampler_heap`,
   * `resource_heap`, `cbv_indexed_*_heap`, `lane_indexed_*_heap`, v3 `unresolved` for read-only
   * kinds, and `rt_arena`), stage-level `mesh_output` and `rt_arena`, compacts parsed stage entries
   * with parse-local string/source/layout interning while discarding raw JSON wrappers after
   * indexing, and builds O(1) normalized-hash & zero-alloc `BigInt`/safe-int lookup indexes.
   *
   * @param {string | object} jsonOrObject
   * @param {{ maxNegativeLookupCacheSize?: number }} [options]
   * @returns {object}
   */
  function parseStageReflectionSidecar(jsonOrObject, options = {}) {
    if (options !== undefined && !isPlainObject(options)) {
      throw new TypeError('parseStageReflectionSidecar options must be an object');
    }
    const maxNegativeCacheSize =
      options && options.maxNegativeLookupCacheSize !== undefined
        ? options.maxNegativeLookupCacheSize
        : DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE;
    if (!Number.isInteger(maxNegativeCacheSize) || maxNegativeCacheSize < 0) {
      throw new RangeError(
        `maxNegativeLookupCacheSize must be a non-negative integer, got ${maxNegativeCacheSize}`
      );
    }
    let raw = decodeJsonPayloadInput(jsonOrObject);

    if (!isPlainObject(raw)) {
      throw new ManifestValidationError('stage reflection sidecar root must be a JSON object');
    }
    if (raw.schema !== STAGE_REFLECTION_SCHEMA) {
      throw new ManifestValidationError(
        `unsupported stage reflection schema ${JSON.stringify(raw.schema)} (expected ${JSON.stringify(STAGE_REFLECTION_SCHEMA)})`,
        'schema'
      );
    }
    if (
      !Number.isInteger(raw.version) ||
      raw.version < STAGE_REFLECTION_MIN_VERSION ||
      raw.version > STAGE_REFLECTION_MAX_VERSION
    ) {
      throw new ManifestValidationError(
        `unsupported stage reflection version ${JSON.stringify(raw.version)} (expected ${STAGE_REFLECTION_MIN_VERSION}..${STAGE_REFLECTION_MAX_VERSION})`,
        'version'
      );
    }
    const sidecarVersion = raw.version;
    if (!isPlainObject(raw.stages)) {
      throw new ManifestValidationError('stages must be an object', 'stages');
    }

    const stages = new Map();
    const stagesByHash = new Map();
    const stagesByBareHex = new Map();
    const stagesBySafeInt = new Map();

    // Parse-local interning pools: deduplicate repeated strings, sources, layout entries,
    // and bind group layouts across 15,000+ stages, then become immediately GC-eligible.
    const internStr = createCompactStringInterner();
    const intSourcePool = new Map();
    const sourcePool = new Map();
    const layoutEntryIntPool = new Map();
    const layoutEntryPool = new Map();
    const layoutEntryJsonMap = new Map();
    const layoutEntryIdMap = new Map();
    const entryIdCounter = { next: 1 };
    const bindingArrayPool = new Map();
    const bglSinglePools = [];
    const bglPairPools = [];
    const bglPools = [];
    const emptyBglByGroup = [];
    const bglIdsPool = new Map();

    let totalSamplerHeapBindings = 0;
    let totalResourceHeapStages = 0;
    let totalResourceHeapBindings = 0;
    let totalInlineSamplerStages = 0;
    let totalInlineSamplerBindings = 0;
    let totalVertexIndexStages = 0;
    let totalUnresolvedBindings = 0;
    let totalCbvIndexedHeapBindings = 0;
    let totalLaneIndexedHeapBindings = 0;
    let totalMeshOutputStages = 0;
    let totalRtArenaStages = 0;
    let totalRoPackStages = 0;
    let totalStSpillStages = 0;
    let totalRectListExpandedStages = 0;

    let rawStages = raw.stages;
    const slotBitmasks = new Int32Array(4);
    const seenSlots = new Set();
    let usedSeenSlots = false;
    const groupBuckets = [[], [], [], []];
    const extraGroupBuckets = new Map();
    let usedExtraGroups = false;
    const pathCtx = { section: 'stages', key: '', field: null, index: -1, sub: null };
    const sourceOpts = { version: sidecarVersion, bindingKind: null };
    const hashScratch = { hash: 0n, hashHex: '', bareHashHex: '' };
    const packLayoutRecScratch = { kind: 'read_only_storage', binding: RO_PACK_BINDING, minBindingSizeBytes: 0 };

    try {
      for (const rawHash in rawStages) {
        if (!hasOwn(rawStages, rawHash)) continue;
        const rawStage = rawStages[rawHash];
      pathCtx.key = rawHash;
      pathCtx.field = null;
      pathCtx.index = -1;
      pathCtx.sub = null;
      validateHashKeyInto(rawHash, pathCtx, hashScratch);
      const hash = hashScratch.hash;
      const hashHex = hashScratch.hashHex;
      const bareHashHex = hashScratch.bareHashHex;
      if (stagesByHash.has(hash)) {
        throw new ManifestValidationError(`duplicate stage hash ${hashHex}`, resolveErrPath(pathCtx));
      }
      if (!isPlainObject(rawStage)) {
        throw new ManifestValidationError('stage record must be an object', resolveErrPath(pathCtx));
      }

      const stage = normalizeDiagnosticStage(rawStage.stage);
      if (!stage) {
        pathCtx.field = 'stage';
        throw new ManifestValidationError(
          `unsupported shader stage ${JSON.stringify(rawStage.stage)} (expected "vertex", "fragment", "pixel", or "compute")`,
          resolveErrPath(pathCtx)
        );
      }
      const visibility = STAGE_TO_VISIBILITY[stage];

      const rawMeshOutput =
        rawStage.mesh_output !== undefined ? rawStage.mesh_output : rawStage.meshOutput;
      let meshOutput = null;
      if (rawMeshOutput !== undefined && rawMeshOutput !== null) {
        pathCtx.field = 'mesh_output';
        meshOutput = parseMeshOutputLayout(rawMeshOutput, pathCtx);
      }

      let rtArenaMask = 0;
      if (rawStage.rt_arena !== undefined) {
        if (typeof rawStage.rt_arena !== 'boolean') {
          pathCtx.field = 'rt_arena';
          throw new ManifestValidationError('rt_arena must be a boolean', resolveErrPath(pathCtx));
        }
        if (rawStage.rt_arena === true) {
          rtArenaMask = RT_ARENA_FULL_MASK;
        }
      }

      let rectListExpanded = false;
      const rawRectListExpanded =
        rawStage.rect_list_expanded !== undefined
          ? rawStage.rect_list_expanded
          : rawStage.rectListExpanded;
      if (rawRectListExpanded !== undefined) {
        if (typeof rawRectListExpanded !== 'boolean') {
          pathCtx.field = 'rect_list_expanded';
          throw new ManifestValidationError(
            'rect_list_expanded must be a boolean',
            resolveErrPath(pathCtx)
          );
        }
        if (rawRectListExpanded === true && stage !== 'vertex') {
          pathCtx.field = 'rect_list_expanded';
          throw new ManifestValidationError(
            'rect_list_expanded is only valid on vertex stages',
            resolveErrPath(pathCtx)
          );
        }
        rectListExpanded = rawRectListExpanded;
      }

      let roPack = null;
      const rawRoPack =
        rawStage.ro_pack !== undefined ? rawStage.ro_pack : rawStage.roPack;
      if (rawRoPack !== undefined && rawRoPack !== null) {
        pathCtx.field = 'ro_pack';
        pathCtx.index = -1;
        pathCtx.sub = null;
        roPack = parseRoPackLayoutInternal(rawRoPack, pathCtx, sourceOpts, intSourcePool, sourcePool);
      }

      let stSpill = null;
      const rawStSpill =
        rawStage.st_spill !== undefined ? rawStage.st_spill : rawStage.stSpill;
      if (rawStSpill !== undefined && rawStSpill !== null) {
        pathCtx.field = 'st_spill';
        pathCtx.index = -1;
        pathCtx.sub = null;
        stSpill = parseStSpillLayoutInternal(rawStSpill, pathCtx, sourceOpts, intSourcePool, sourcePool);
      }

      if (!Array.isArray(rawStage.bindings)) {
        pathCtx.field = 'bindings';
        throw new ManifestValidationError('bindings must be an array', resolveErrPath(pathCtx));
      }

      slotBitmasks[0] = 0;
      slotBitmasks[1] = 0;
      slotBitmasks[2] = 0;
      slotBitmasks[3] = 0;
      if (usedSeenSlots) {
        seenSlots.clear();
        usedSeenSlots = false;
      }
      groupBuckets[0].length = 0;
      groupBuckets[1].length = 0;
      groupBuckets[2].length = 0;
      groupBuckets[3].length = 0;
      if (usedExtraGroups) {
        extraGroupBuckets.clear();
        usedExtraGroups = false;
      }

      const rawBindings = rawStage.bindings;
      const rawBindingsLen = rawBindings.length;
      const bindings = rawBindingsLen > 0 ? new Array(rawBindingsLen) : EMPTY_ARRAY;
      let bindingsWriteIdx = 0;
      let maxGroupSeen = -1;
      let stageSamplerHeapBindings = 0;
      let stageResourceHeapBindings = 0;
      let stageInlineSamplerBindings = 0;
      let stageUnresolvedBindings = 0;
      let stageCbvIndexedHeapBindings = 0;
      let stageLaneIndexedHeapBindings = 0;
      let hasRoPackBinding = false;
      let hasStSpillBinding = false;
      let layoutComplete = true;

      pathCtx.field = 'bindings';
      for (let i = 0; i < rawBindingsLen; i += 1) {
        const b = rawBindings[i];
        pathCtx.index = i;
        pathCtx.sub = null;
        if (!isPlainObject(b)) {
          throw new ManifestValidationError('binding record must be an object', resolveErrPath(pathCtx));
        }
        const bGroup = b.group;
        if (!isNonNegativeInt(bGroup)) {
          throw new ManifestValidationError(
            `invalid group ${JSON.stringify(bGroup)}`,
            resolveErrPath(pathCtx, '.group')
          );
        }
        const bBinding = b.binding;
        if (!isNonNegativeInt(bBinding)) {
          throw new ManifestValidationError(
            `invalid binding ${JSON.stringify(bBinding)}`,
            resolveErrPath(pathCtx, '.binding')
          );
        }

        // Runtime-owned RT arena bindings (group 3, bindings 16..21): fold into rtArenaMask, not joined.
        if (isPlainObject(b.source) && b.source.rt_arena === true) {
          pathCtx.sub = 'source';
          sourceOpts.bindingKind = null;
          parseBindingSourceInternal(b.source, pathCtx, sourceOpts, intSourcePool, sourcePool);
          pathCtx.sub = null;
          if (
            bGroup !== RT_ARENA_BIND_GROUP ||
            bBinding < RT_ARENA_FIRST_BINDING ||
            bBinding > RT_ARENA_LAST_BINDING
          ) {
            throw new ManifestValidationError(
              `an rt_arena binding must be group ${RT_ARENA_BIND_GROUP}, binding ${RT_ARENA_FIRST_BINDING}..${RT_ARENA_LAST_BINDING}`,
              resolveErrPath(pathCtx)
            );
          }
          const rtBit = 1 << bBinding;
          if ((slotBitmasks[bGroup] & rtBit) !== 0) {
            throw new ManifestValidationError(
              `duplicate binding at @group(${bGroup}) @binding(${bBinding})`,
              resolveErrPath(pathCtx)
            );
          }
          slotBitmasks[bGroup] |= rtBit;
          rtArenaMask |= 1 << (bBinding - RT_ARENA_FIRST_BINDING);
          continue;
        }

        if (bGroup < 4 && bBinding < 32) {
          const bit = 1 << bBinding;
          if ((slotBitmasks[bGroup] & bit) !== 0) {
            throw new ManifestValidationError(
              `duplicate binding at @group(${bGroup}) @binding(${bBinding})`,
              resolveErrPath(pathCtx)
            );
          }
          slotBitmasks[bGroup] |= bit;
        } else {
          const slotKey =
            bGroup < 65536 && bBinding < 65536
              ? bGroup * 65536 + bBinding
              : `${bGroup}:${bBinding}`;
          if (seenSlots.has(slotKey)) {
            throw new ManifestValidationError(
              `duplicate binding at @group(${bGroup}) @binding(${bBinding})`,
              resolveErrPath(pathCtx)
            );
          }
          seenSlots.add(slotKey);
          usedSeenSlots = true;
        }

        if (b.name !== undefined && b.name !== null && typeof b.name !== 'string') {
          throw new ManifestValidationError('name must be a string or null', resolveErrPath(pathCtx, '.name'));
        }
        if (typeof b.kind !== 'string') {
          throw new ManifestValidationError(
            `kind must be a string, got ${JSON.stringify(b.kind)}`,
            resolveErrPath(pathCtx, '.kind')
          );
        }
        let kind = KIND_LOOKUP[b.kind];
        if (kind === undefined) {
          kind = KIND_LOOKUP[b.kind.trim().toLowerCase()];
        }
        if (!kind) {
          throw new ManifestValidationError(
            `unknown binding kind ${JSON.stringify(b.kind)}`,
            resolveErrPath(pathCtx, '.kind')
          );
        }
        if (b.source === undefined || b.source === null) {
          throw new ManifestValidationError(
            'binding source is required in stage reflection sidecar',
            resolveErrPath(pathCtx, '.source')
          );
        }
        pathCtx.sub = 'source';
        sourceOpts.bindingKind = kind;
        const source = parseBindingSourceInternal(
          b.source,
          pathCtx,
          sourceOpts,
          intSourcePool,
          sourcePool
        );
        pathCtx.sub = null;

        let minBindingSizeBytes = null;
        const rawMinSize =
          b.min_binding_size_bytes !== undefined
            ? b.min_binding_size_bytes
            : b.minBindingSizeBytes;
        if (rawMinSize !== undefined && rawMinSize !== null) {
          if (!isNonNegativeInt(rawMinSize)) {
            throw new ManifestValidationError(
              `min_binding_size_bytes must be a non-negative uint32 safe integer, got ${JSON.stringify(rawMinSize)}`,
              resolveErrPath(pathCtx, '.min_binding_size_bytes')
            );
          }
          minBindingSizeBytes = rawMinSize;
        }

        // Runtime-owned group 3 ro_pack (@group(3) @binding(5)) & st_spill (@group(3) @binding(6)):
        // validated strictly, included in group 3 BGL, and excluded from user-joined bindings.
        if (source.kind === 'ro_pack') {
          if (bGroup !== RO_PACK_BIND_GROUP || bBinding !== RO_PACK_BINDING) {
            throw new ManifestValidationError(
              `an ro_pack binding must be group ${RO_PACK_BIND_GROUP}, binding ${RO_PACK_BINDING}`,
              resolveErrPath(pathCtx)
            );
          }
          if (kind !== 'read_only_storage') {
            throw new ManifestValidationError(
              `an ro_pack binding must have kind "read_only_storage", got ${JSON.stringify(b.kind)}`,
              resolveErrPath(pathCtx, '.kind')
            );
          }
          hasRoPackBinding = true;
          packLayoutRecScratch.kind = 'read_only_storage';
          packLayoutRecScratch.binding = RO_PACK_BINDING;
          packLayoutRecScratch.minBindingSizeBytes = minBindingSizeBytes || 0;
          const packLayoutEntry = getOrCreateCompactSidecarLayoutEntry(
            packLayoutRecScratch,
            visibility,
            layoutEntryIntPool,
            layoutEntryPool,
            layoutEntryJsonMap,
            layoutEntryIdMap,
            entryIdCounter
          );
          if (packLayoutEntry) {
            if (RO_PACK_BIND_GROUP > maxGroupSeen) {
              maxGroupSeen = RO_PACK_BIND_GROUP;
            }
            groupBuckets[RO_PACK_BIND_GROUP].push(packLayoutEntry);
          }
          continue;
        }
        if (source.kind === 'st_spill') {
          if (bGroup !== ST_SPILL_BIND_GROUP || bBinding !== ST_SPILL_BINDING) {
            throw new ManifestValidationError(
              `an st_spill binding must be group ${ST_SPILL_BIND_GROUP}, binding ${ST_SPILL_BINDING}`,
              resolveErrPath(pathCtx)
            );
          }
          if (kind !== 'storage') {
            throw new ManifestValidationError(
              `an st_spill binding must have kind "storage", got ${JSON.stringify(b.kind)}`,
              resolveErrPath(pathCtx, '.kind')
            );
          }
          hasStSpillBinding = true;
          packLayoutRecScratch.kind = 'storage';
          packLayoutRecScratch.binding = ST_SPILL_BINDING;
          packLayoutRecScratch.minBindingSizeBytes = minBindingSizeBytes || 0;
          const spillLayoutEntry = getOrCreateCompactSidecarLayoutEntry(
            packLayoutRecScratch,
            visibility,
            layoutEntryIntPool,
            layoutEntryPool,
            layoutEntryJsonMap,
            layoutEntryIdMap,
            entryIdCounter
          );
          if (spillLayoutEntry) {
            if (ST_SPILL_BIND_GROUP > maxGroupSeen) {
              maxGroupSeen = ST_SPILL_BIND_GROUP;
            }
            groupBuckets[ST_SPILL_BIND_GROUP].push(spillLayoutEntry);
          }
          continue;
        }

        let storageFormat = null;
        const rawStorageFormat =
          b.storage_format !== undefined ? b.storage_format : b.storageFormat;
        if (rawStorageFormat !== undefined && rawStorageFormat !== null) {
          if (
            (typeof rawStorageFormat !== 'string' || rawStorageFormat.length === 0) &&
            !isNonNegativeInt(rawStorageFormat)
          ) {
            throw new ManifestValidationError(
              `storage_format must be a non-empty string or non-negative integer, got ${JSON.stringify(rawStorageFormat)}`,
              resolveErrPath(pathCtx, '.storage_format')
            );
          }
          storageFormat = typeof rawStorageFormat === 'string' ? internStr(rawStorageFormat) : rawStorageFormat;
        }

        const rawViewDim = b.view_dimension !== undefined ? b.view_dimension : b.viewDimension;
        let viewDimension = null;
        if (kind === 'texture' || kind === 'storage_texture') {
          pathCtx.sub = 'view_dimension';
          viewDimension = normalizeSidecarViewDimension(rawViewDim, kind === 'storage_texture', pathCtx);
          pathCtx.sub = null;
        }
        const rawSampleType = b.sample_type !== undefined ? b.sample_type : b.sampleType;
        let sampleType = null;
        if (kind === 'texture') {
          pathCtx.sub = 'sample_type';
          sampleType = normalizeSidecarSampleType(rawSampleType, pathCtx);
          pathCtx.sub = null;
        }
        if (b.multisampled !== undefined && typeof b.multisampled !== 'boolean') {
          throw new ManifestValidationError(
            'multisampled must be a boolean',
            resolveErrPath(pathCtx, '.multisampled')
          );
        }
        const multisampled = Boolean(b.multisampled);
        if (kind === 'texture' && multisampled && viewDimension !== '2d') {
          throw new ManifestValidationError(
            `multisampled texture must have view_dimension "2d", got ${JSON.stringify(viewDimension)}`,
            resolveErrPath(pathCtx, '.view_dimension')
          );
        }

        let bindingArray = null;
        const sourceKind = source.kind;
        if (sourceKind === 'sampler_heap') {
          stageSamplerHeapBindings += 1;
        } else if (sourceKind === 'resource_heap') {
          stageResourceHeapBindings += 1;
        } else if (sourceKind === 'inline_sampler') {
          stageInlineSamplerBindings += 1;
        } else if (sourceKind === 'unresolved') {
          stageUnresolvedBindings += 1;
        } else if (
          sourceKind === 'cbv_indexed_resource_heap' ||
          sourceKind === 'cbv_indexed_sampler_heap'
        ) {
          stageCbvIndexedHeapBindings += 1;
        } else if (
          sourceKind === 'lane_indexed_resource_heap' ||
          sourceKind === 'lane_indexed_sampler_heap'
        ) {
          stageLaneIndexedHeapBindings += 1;
          bindingArray = bindingArrayPool.get(source.maxCount);
          if (bindingArray === undefined) {
            bindingArray = Object.freeze({ count: source.maxCount });
            bindingArrayPool.set(source.maxCount, bindingArray);
          }
        }

        const isRootConsts = sourceKind === 'root_constants';
        const rec = {
          group: bGroup,
          binding: bBinding,
          name: b.name !== undefined && b.name !== null ? internStr(b.name) : null,
          kind,
          resource: sidecarKindToResource(kind),
          in_layout: true,
          inLayout: true,
          register: null,
          spirv: null,
          root_constants: isRootConsts,
          rootConstants: isRootConsts,
          binding_array: bindingArray,
          bindingArray,
          source,
          view_dimension: viewDimension,
          viewDimension,
          sample_type: sampleType,
          sampleType,
          multisampled,
          min_binding_size_bytes: minBindingSizeBytes,
          minBindingSizeBytes,
          storage_format: storageFormat,
          storageFormat,
          layoutEntry: null,
        };

        const layoutEntry = getOrCreateCompactSidecarLayoutEntry(
          rec,
          visibility,
          layoutEntryIntPool,
          layoutEntryPool,
          layoutEntryJsonMap,
          layoutEntryIdMap,
          entryIdCounter
        );
        rec.layoutEntry = layoutEntry;
        if (layoutEntry) {
          if (bGroup > maxGroupSeen) {
            maxGroupSeen = bGroup;
          }
          if (bGroup < 4) {
            groupBuckets[bGroup].push(layoutEntry);
          } else {
            let gEntries = extraGroupBuckets.get(bGroup);
            if (!gEntries) {
              gEntries = [layoutEntry];
              extraGroupBuckets.set(bGroup, gEntries);
              usedExtraGroups = true;
            } else {
              gEntries.push(layoutEntry);
            }
          }
        } else {
          layoutComplete = false;
        }

        bindings[bindingsWriteIdx] = rec;
        bindingsWriteIdx += 1;
      }

      if (bindings !== EMPTY_ARRAY && bindingsWriteIdx !== bindings.length) {
        bindings.length = bindingsWriteIdx;
      }
      const finalBindings = bindingsWriteIdx > 0 ? bindings : EMPTY_ARRAY;

      // Bidirectional consistency for ro_pack and st_spill (#2419, #663)
      if (hasRoPackBinding && roPack === null) {
        pathCtx.field = 'ro_pack';
        pathCtx.index = -1;
        pathCtx.sub = null;
        throw new ManifestValidationError(
          `ro_pack binding at @group(${RO_PACK_BIND_GROUP}) @binding(${RO_PACK_BINDING}) requires a non-empty stage-level ro_pack table`,
          resolveErrPath(pathCtx)
        );
      }
      if (roPack !== null && !hasRoPackBinding) {
        pathCtx.field = 'ro_pack';
        pathCtx.index = -1;
        pathCtx.sub = null;
        throw new ManifestValidationError(
          `stage-level ro_pack table requires an ro_pack binding at @group(${RO_PACK_BIND_GROUP}) @binding(${RO_PACK_BINDING})`,
          resolveErrPath(pathCtx)
        );
      }
      if (hasStSpillBinding && stSpill === null) {
        pathCtx.field = 'st_spill';
        pathCtx.index = -1;
        pathCtx.sub = null;
        throw new ManifestValidationError(
          `st_spill binding at @group(${ST_SPILL_BIND_GROUP}) @binding(${ST_SPILL_BINDING}) requires a non-empty stage-level st_spill table`,
          resolveErrPath(pathCtx)
        );
      }
      if (stSpill !== null && !hasStSpillBinding) {
        pathCtx.field = 'st_spill';
        pathCtx.index = -1;
        pathCtx.sub = null;
        throw new ManifestValidationError(
          `stage-level st_spill table requires an st_spill binding at @group(${ST_SPILL_BIND_GROUP}) @binding(${ST_SPILL_BINDING})`,
          resolveErrPath(pathCtx)
        );
      }
      if (roPack !== null) {
        const rpEntries = roPack.entries;
        for (let ri = 0; ri < rpEntries.length; ri += 1) {
          const rk = rpEntries[ri].source.kind;
          if (rk === 'unresolved') {
            stageUnresolvedBindings += 1;
          } else if (rk === 'resource_heap') {
            stageResourceHeapBindings += 1;
          } else if (rk === 'cbv_indexed_resource_heap') {
            stageCbvIndexedHeapBindings += 1;
          } else if (rk === 'lane_indexed_resource_heap') {
            stageLaneIndexedHeapBindings += 1;
          }
        }
      }
      if (stSpill !== null) {
        const spEntries = stSpill.entries;
        for (let si = 0; si < spEntries.length; si += 1) {
          const sk = spEntries[si].source.kind;
          if (sk === 'resource_heap') {
            stageResourceHeapBindings += 1;
          } else if (sk === 'cbv_indexed_resource_heap') {
            stageCbvIndexedHeapBindings += 1;
          } else if (sk === 'lane_indexed_resource_heap') {
            stageLaneIndexedHeapBindings += 1;
          }
        }
      }

      let resolvedGroupLayouts = EMPTY_ARRAY;
      let bindGroupLayoutIds = EMPTY_ARRAY;
      let pipelineLayoutId = null;

      if (maxGroupSeen >= 0) {
        if (maxGroupSeen >= MAX_REFLECTED_GROUPS) {
          pathCtx.field = 'bindings';
          pathCtx.index = -1;
          pathCtx.sub = null;
          throw new ManifestValidationError(
            `bind group index ${maxGroupSeen} exceeds reflection limit ${MAX_REFLECTED_GROUPS}`,
            resolveErrPath(pathCtx)
          );
        }
        const groupCount = maxGroupSeen + 1;
        resolvedGroupLayouts = new Array(groupCount);
        const rawIds = new Array(groupCount);
        for (let g = 0; g < groupCount; g += 1) {
          const gEntries = g < 4 ? groupBuckets[g] : extraGroupBuckets.get(g);
          const gLen = gEntries ? gEntries.length : 0;
          let cachedBgl;

          if (gLen === 0) {
            cachedBgl = emptyBglByGroup[g];
            if (cachedBgl === undefined) {
              cachedBgl = Object.freeze({
                group: g,
                id: EMPTY_BGL_HASH_BIGINT,
                idHex: EMPTY_BGL_HASH_HEX,
                entries: EMPTY_ARRAY,
              });
              emptyBglByGroup[g] = cachedBgl;
            }
          } else if (gLen === 1) {
            const e0 = gEntries[0];
            const id0 = layoutEntryIdMap.get(e0);
            let singlePool = bglSinglePools[g];
            if (singlePool === undefined) {
              singlePool = new Map();
              bglSinglePools[g] = singlePool;
            }
            cachedBgl = singlePool.get(id0);
            if (cachedBgl === undefined) {
              const { hash: id, hashHex: idHex } = fnv1a64StringToBigIntAndHex(
                `bgl:[${layoutEntryJsonMap.get(e0)}]`
              );
              const frozenEntries = Object.freeze([e0]);
              cachedBgl = Object.freeze({ group: g, id, idHex, entries: frozenEntries });
              if (singlePool.size < MAX_PARSE_POOL_SIZE) {
                singlePool.set(id0, cachedBgl);
              }
            }
          } else {
            let gSorted = true;
            for (let k = 1; k < gLen; k += 1) {
              if (gEntries[k].binding < gEntries[k - 1].binding) {
                gSorted = false;
                break;
              }
            }
            if (!gSorted) {
              gEntries.sort((a, b) => a.binding - b.binding);
            }

            if (gLen === 2) {
              const e0 = gEntries[0];
              const e1 = gEntries[1];
              const id0 = layoutEntryIdMap.get(e0);
              const id1 = layoutEntryIdMap.get(e1);
              if (id0 < 65536 && id1 < 65536) {
                const pairKey = id0 * 65536 + id1;
                let pairPool = bglPairPools[g];
                if (pairPool === undefined) {
                  pairPool = new Map();
                  bglPairPools[g] = pairPool;
                }
                cachedBgl = pairPool.get(pairKey);
                if (cachedBgl === undefined) {
                  const { hash: id, hashHex: idHex } = fnv1a64StringToBigIntAndHex(
                    `bgl:[${layoutEntryJsonMap.get(e0)},${layoutEntryJsonMap.get(e1)}]`
                  );
                  const frozenEntries = Object.freeze([e0, e1]);
                  cachedBgl = Object.freeze({ group: g, id, idHex, entries: frozenEntries });
                  if (pairPool.size < MAX_PARSE_POOL_SIZE) {
                    pairPool.set(pairKey, cachedBgl);
                  }
                }
              }
            }

            if (cachedBgl === undefined) {
              let compactKey = String(layoutEntryIdMap.get(gEntries[0]));
              for (let k = 1; k < gLen; k += 1) {
                compactKey += `,${layoutEntryIdMap.get(gEntries[k])}`;
              }
              let groupPool = bglPools[g];
              if (groupPool === undefined) {
                groupPool = new Map();
                bglPools[g] = groupPool;
              }
              cachedBgl = groupPool.get(compactKey);
              if (cachedBgl === undefined) {
                let jsonStr = `bgl:[${layoutEntryJsonMap.get(gEntries[0])}`;
                for (let k = 1; k < gLen; k += 1) {
                  jsonStr += `,${layoutEntryJsonMap.get(gEntries[k])}`;
                }
                jsonStr += ']';
                const { hash: id, hashHex: idHex } = fnv1a64StringToBigIntAndHex(jsonStr);
                const frozenEntries = Object.freeze(gEntries.slice());
                cachedBgl = Object.freeze({ group: g, id, idHex, entries: frozenEntries });
                if (groupPool.size < MAX_PARSE_POOL_SIZE) {
                  groupPool.set(compactKey, cachedBgl);
                }
              }
            }
          }

          rawIds[g] = cachedBgl.idHex;
          resolvedGroupLayouts[g] = cachedBgl;
        }

        let idsKey;
        if (groupCount === 1) {
          idsKey = rawIds[0];
        } else if (groupCount === 2) {
          idsKey = `${rawIds[0]},${rawIds[1]}`;
        } else {
          idsKey = rawIds.join(',');
        }
        let cachedPl = bglIdsPool.get(idsKey);
        if (cachedPl === undefined) {
          Object.freeze(rawIds);
          const plId = fnv1a64StringToHex(`pl:[${idsKey}]`);
          cachedPl = { ids: rawIds, pipelineLayoutId: plId };
          if (bglIdsPool.size < MAX_PARSE_POOL_SIZE) {
            bglIdsPool.set(idsKey, cachedPl);
          }
        }
        bindGroupLayoutIds = cachedPl.ids;
        pipelineLayoutId = cachedPl.pipelineLayoutId;
      }

      const rawVertexInputs =
        rawStage.vertex_inputs !== undefined ? rawStage.vertex_inputs : rawStage.vertexInputs;
      let vertexInputs = EMPTY_ARRAY;
      if (rawVertexInputs !== undefined && rawVertexInputs !== null) {
        pathCtx.field = 'vertex_inputs';
        pathCtx.index = -1;
        pathCtx.sub = null;
        if (!Array.isArray(rawVertexInputs)) {
          throw new ManifestValidationError('vertex_inputs must be an array', resolveErrPath(pathCtx));
        }
        const viLen = rawVertexInputs.length;
        if (viLen > 0) {
          vertexInputs = new Array(viLen);
          let viSorted = true;
          for (let i = 0; i < viLen; i += 1) {
            pathCtx.index = i;
            const vi = parseSidecarVertexInput(rawVertexInputs[i], pathCtx, internStr);
            if (i > 0 && vi.location < vertexInputs[i - 1].location) {
              viSorted = false;
            }
            vertexInputs[i] = vi;
          }
          if (viLen > 1 && !viSorted) {
            vertexInputs.sort((a, b) => a.location - b.location);
          }
        }
      }

      pathCtx.field = 'vs_outputs';
      pathCtx.index = -1;
      pathCtx.sub = null;
      const vsOutputs = parseStageParamList(
        rawStage.vs_outputs !== undefined ? rawStage.vs_outputs : rawStage.vsOutputs,
        'vs_outputs',
        stage,
        'vertex',
        pathCtx
      );
      pathCtx.field = 'ps_inputs';
      pathCtx.index = -1;
      pathCtx.sub = null;
      const psInputs = parseStageParamList(
        rawStage.ps_inputs !== undefined ? rawStage.ps_inputs : rawStage.psInputs,
        'ps_inputs',
        stage,
        'fragment',
        pathCtx
      );

      pathCtx.field = null;
      pathCtx.index = -1;
      pathCtx.sub = null;
      const resolvedVim = resolveVertexInputMode(rawStage, stage, vertexInputs, pathCtx);
      const vertexInputMode = resolvedVim !== null ? internStr(resolvedVim) : null;
      const isVertexIndexStage = stage === 'vertex' && vertexInputMode === 'vertex_index';
      const hasInlineSampler = stageInlineSamplerBindings > 0;
      const hasResourceHeap = stageResourceHeapBindings > 0;
      const hasMeshOutput = meshOutput !== null;
      const hasRtArena = rtArenaMask !== 0;
      const hasRoPack = roPack !== null;
      const hasStSpill = stSpill !== null;

      totalSamplerHeapBindings += stageSamplerHeapBindings;
      totalResourceHeapBindings += stageResourceHeapBindings;
      totalInlineSamplerBindings += stageInlineSamplerBindings;
      totalUnresolvedBindings += stageUnresolvedBindings;
      totalCbvIndexedHeapBindings += stageCbvIndexedHeapBindings;
      totalLaneIndexedHeapBindings += stageLaneIndexedHeapBindings;
      if (hasInlineSampler) {
        totalInlineSamplerStages += 1;
      }
      if (hasResourceHeap) {
        totalResourceHeapStages += 1;
      }
      if (isVertexIndexStage) {
        totalVertexIndexStages += 1;
      }
      if (hasMeshOutput) {
        totalMeshOutputStages += 1;
      }
      if (hasRtArena) {
        totalRtArenaStages += 1;
      }
      if (hasRoPack) {
        totalRoPackStages += 1;
      }
      if (hasStSpill) {
        totalStSpillStages += 1;
      }
      if (rectListExpanded) {
        totalRectListExpandedStages += 1;
      }

      const entryPoint =
        typeof rawStage.entry_point === 'string' && rawStage.entry_point.length > 0
          ? internStr(rawStage.entry_point)
          : typeof rawStage.entryPoint === 'string' && rawStage.entryPoint.length > 0
            ? internStr(rawStage.entryPoint)
            : stage === 'vertex'
              ? CANONICAL_ENTRY_POINTS.vs_main
              : stage === 'fragment'
                ? CANONICAL_ENTRY_POINTS.fs_main
                : CANONICAL_ENTRY_POINTS.cs_main;

      const stageName =
        typeof rawStage.name === 'string' && rawStage.name.length > 0
          ? internStr(rawStage.name)
          : null;

      const stageRecord = {
        hash,
        hashHex,
        bareHashHex,
        stage,
        visibility,
        entryPoint,
        entry_point: entryPoint,
        name: stageName,
        pipelineLayoutId,
        pipeline_layout: pipelineLayoutId,
        bindGroupLayoutIds,
        bind_group_layouts: bindGroupLayoutIds,
        bindGroupLayouts: resolvedGroupLayouts,
        layoutComplete,
        layout_complete: layoutComplete,
        workgroupSize: null,
        workgroup_size: null,
        bindings: finalBindings,
        vertexInputs,
        vertex_inputs: vertexInputs,
        vertexInputMode,
        vertex_input_mode: vertexInputMode,
        isVertexIndexStage,
        fragmentOutputs: EMPTY_ARRAY,
        fragment_outputs: EMPTY_ARRAY,
        vsOutputs,
        vs_outputs: vsOutputs,
        psInputs,
        ps_inputs: psInputs,
        requiresLowering: EMPTY_ARRAY,
        requires_lowering: EMPTY_ARRAY,
        limitViolations: EMPTY_ARRAY,
        limit_violations: EMPTY_ARRAY,
        samplerHeapBindings: stageSamplerHeapBindings,
        resourceHeapBindings: stageResourceHeapBindings,
        inlineSamplerBindings: stageInlineSamplerBindings,
        unresolvedBindings: stageUnresolvedBindings,
        cbvIndexedHeapBindings: stageCbvIndexedHeapBindings,
        laneIndexedHeapBindings: stageLaneIndexedHeapBindings,
        hasInlineSampler,
        hasResourceHeap,
        hasMeshOutput,
        meshOutput,
        mesh_output: meshOutput,
        hasRtArena,
        rtArenaMask,
        rt_arena_mask: rtArenaMask,
        hasRoPack,
        roPack,
        ro_pack: roPack,
        hasStSpill,
        stSpill,
        st_spill: stSpill,
        rectListExpanded,
        rect_list_expanded: rectListExpanded,
      };

      stages.set(hashHex, stageRecord);
      stagesByHash.set(hash, stageRecord);
      stagesByBareHex.set(bareHashHex, stageRecord);
      if (hash <= MAX_SAFE_INTEGER_BIGINT) {
        stagesBySafeInt.set(Number(hash), stageRecord);
      }
      }
    } finally {
      // Always drop raw payload references and parse-local scratch collections, even on error.
      raw = null;
      rawStages = null;
      seenSlots.clear();
      groupBuckets[0].length = 0;
      groupBuckets[1].length = 0;
      groupBuckets[2].length = 0;
      groupBuckets[3].length = 0;
      extraGroupBuckets.clear();
      intSourcePool.clear();
      sourcePool.clear();
      layoutEntryIntPool.clear();
      layoutEntryPool.clear();
      layoutEntryJsonMap.clear();
      layoutEntryIdMap.clear();
      bindingArrayPool.clear();
      bglSinglePools.length = 0;
      bglPairPools.length = 0;
      bglPools.length = 0;
      emptyBglByGroup.length = 0;
      bglIdsPool.clear();
    }

    return createParsedStageSidecar(
      sidecarVersion,
      stages,
      stagesByHash,
      stagesByBareHex,
      stagesBySafeInt,
      {
        inlineSamplerStages: totalInlineSamplerStages,
        inlineSamplerBindings: totalInlineSamplerBindings,
        resourceHeapStages: totalResourceHeapStages,
        resourceHeapBindings: totalResourceHeapBindings,
        samplerHeapBindings: totalSamplerHeapBindings,
        vertexIndexStages: totalVertexIndexStages,
        unresolvedBindings: totalUnresolvedBindings,
        cbvIndexedHeapBindings: totalCbvIndexedHeapBindings,
        laneIndexedHeapBindings: totalLaneIndexedHeapBindings,
        meshOutputStages: totalMeshOutputStages,
        rtArenaStages: totalRtArenaStages,
        roPackStages: totalRoPackStages,
        stSpillStages: totalStSpillStages,
        rectListExpandedStages: totalRectListExpandedStages,
      },
      maxNegativeCacheSize
    );
  }

  /**
   * Clear module-level bounded parser caches (e.g. `STAGE_PARAM_INFO_CACHE`) on explicit teardown.
   */
  function clearParserCaches() {
    STAGE_PARAM_INFO_CACHE.clear();
  }

  const exportedApi = {
    // Public schema, limit & ABI constants
    LAYOUT_MANIFEST_SCHEMA_VERSION,
    STAGE_REFLECTION_SCHEMA,
    STAGE_REFLECTION_VERSION,
    STAGE_REFLECTION_MIN_VERSION,
    STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET,
    STAGE_REFLECTION_VERSION_UNRESOLVED,
    STAGE_REFLECTION_MAX_VERSION,
    MAX_WEBGPU_BIND_GROUPS,
    MAX_REFLECTED_GROUPS,
    MAX_HEAP_INDEX_SHIFT,
    MAX_LANE_INDEXED_WINDOW,
    MAX_MESH_VERTICES,
    MAX_MESH_PRIMITIVES,
    MAX_MESH_ATTRIBUTES,
    RT_ARENA_BIND_GROUP,
    RT_ARENA_FIRST_BINDING,
    RT_ARENA_LAST_BINDING,
    RT_ARENA_FULL_MASK,
    RO_PACK_BIND_GROUP,
    RO_PACK_BINDING,
    RO_PACK_MAX_ENTRIES,
    ST_SPILL_BIND_GROUP,
    ST_SPILL_BINDING,
    ST_SPILL_MAX_ENTRIES,
    INLINE_SAMPLER_SDWORD_COUNT,
    GRAPHICS_USER_DATA_BASE,
    COMPUTE_USER_DATA_BASE,
    MESH_USER_DATA_BASE,
    TABLE_SLOT_BYTES,
    UNBOUNDED_DESCRIPTOR_COUNT,
    DESCRIPTOR_RANGE_OFFSET_APPEND,
    UNIFORM_MIN_BINDING_SIZE_ALIGNMENT,
    STORAGE_MIN_BINDING_SIZE_ALIGNMENT,
    DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE,
    MAX_NEGATIVE_STRING_KEY_LENGTH,
    DIAGNOSTIC_CODES,
    SHADER_STAGE_BITS,
    VALID_VISIBILITY_MASK,
    STAGE_TO_VISIBILITY,
    STAGE_ORDER,
    STAGE_REFLECTION_KIND_MAP,
    VALID_STEP_MODES,
    EMPTY_ARRAY,
    TRUSTED_LAYOUT_ENTRIES,
    VERTEX_FORMAT_BYTE_SIZES,
    MAX_SAFE_INTEGER_BIGINT,
    U64_MAX,
    U32_MAX,
    // Typed errors
    ReflectionError,
    ManifestValidationError,
    BindingConflictError,
    ShaderNotFoundError,
    VertexLayoutError,
    describeBindingSide,
    // Hashing, normalization, lookup & interning helpers
    isPlainObject,
    isNonNegativeInt,
    isValidCbvIndexStride,
    hasOwn,
    decodeJsonPayloadInput,
    clearParserCaches,
    detachString,
    createCompactStringInterner,
    sanitizeNonNegativeInt,
    rememberBoundedNegativeKey,
    normalizeDiagnosticStage,
    matchesStageFilter,
    lookupFastHash,
    computeLookupHitRate,
    internNormalizedBindingSource,
    fnv1a64,
    parseHashKeyFast,
    normalizeShaderHash,
    formatShaderHash,
    isHexString,
    lookupByNormalizedHash,
    resolveErrPath,
    quoteJsonString,
    getLayoutMemberKindTag,
    serializeLayoutMemberJson,
    serializeLayoutEntryJson,
    computeBindGroupLayoutHash,
    computePipelineLayoutHash,
    cloneLayoutEntry,
    validateHashKey,
    validateStageName,
    normalizeLayoutEntry,
    // Manifest & sidecar parsers
    parseBindingSource,
    parseMeshOutputLayout,
    parseRoPackLayout,
    parseStSpillLayout,
    parseReflectionManifest,
    parseStageReflectionSidecar,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ReflectionParser = exportedApi;
  } else if (root) {
    root.PlayGta6ReflectionParser = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
