'use strict';

// Sanitized PSO recipe manifest & bounded-concurrency async pipeline prewarmer (Issue #2280).
// Records only hashed shader IDs and structural WebGPU pipeline descriptors (ZERO WGSL source,
// game bytes, or arbitrary strings), supports canonical manifest serialization with strict schema
// validation and pluggable OPFS/storage persistence, and precompiles pipelines concurrently via
// createRenderPipelineAsync / createComputePipelineAsync with deduplication and epoch cancellation.
//
// Zero external dependencies; UMD export for classic Web Workers (globalThis.PlayGta6PsoPrewarmer /
// importScripts) and Node.js CommonJS (module.exports / require).
(function (root) {
  const PSO_MANIFEST_VERSION = 1;
  const PSO_MANIFEST_FORMAT = 'playgta6-pso-manifest';
  const DEFAULT_MAX_MANIFEST_ENTRIES = 4096;
  const DEFAULT_MAX_CONCURRENCY = 4;
  const MAX_CONCURRENCY_LIMIT = 32;
  const MAX_TARGET_FORMATS = 8;
  const MAX_VERTEX_BUFFERS = 16;
  const MAX_VERTEX_ATTRIBUTES = 32;
  const MAX_ARRAY_STRIDE = 65536;
  const MAX_ERROR_LENGTH = 256;

  const RECIPE_FIELD_ALLOWLIST = Object.freeze([
    'kind',
    'key',
    'vsHash',
    'psHash',
    'csHash',
    'vertexEntry',
    'fragmentEntry',
    'computeEntry',
    'targetFormats',
    'blendStates',
    'depthStencil',
    'primitive',
    'multisample',
    'vertexBuffers',
    'layoutKey',
  ]);

  const VALID_COLOR_TARGET_FORMATS = new Set([
    'r8unorm',
    'r8snorm',
    'r8uint',
    'r8sint',
    'r16uint',
    'r16sint',
    'r16unorm',
    'r16snorm',
    'r16float',
    'rg8unorm',
    'rg8snorm',
    'rg8uint',
    'rg8sint',
    'r32uint',
    'r32sint',
    'r32float',
    'rg16uint',
    'rg16sint',
    'rg16unorm',
    'rg16snorm',
    'rg16float',
    'rgba8unorm',
    'rgba8unorm-srgb',
    'rgba8snorm',
    'rgba8uint',
    'rgba8sint',
    'bgra8unorm',
    'bgra8unorm-srgb',
    'rgb9e5ufloat',
    'rgb10a2uint',
    'rgb10a2unorm',
    'rg11b10ufloat',
    'rg32uint',
    'rg32sint',
    'rg32float',
    'rgba16uint',
    'rgba16sint',
    'rgba16unorm',
    'rgba16snorm',
    'rgba16float',
    'rgba32uint',
    'rgba32sint',
    'rgba32float',
  ]);

  const VALID_DEPTH_STENCIL_FORMATS = new Set([
    'stencil8',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);

  const VALID_VERTEX_FORMATS = new Set([
    'uint8',
    'sint8',
    'unorm8',
    'snorm8',
    'uint8x2',
    'sint8x2',
    'unorm8x2',
    'snorm8x2',
    'uint8x4',
    'sint8x4',
    'unorm8x4',
    'snorm8x4',
    'uint16',
    'sint16',
    'unorm16',
    'snorm16',
    'float16',
    'uint16x2',
    'sint16x2',
    'unorm16x2',
    'snorm16x2',
    'float16x2',
    'uint16x4',
    'sint16x4',
    'unorm16x4',
    'snorm16x4',
    'float16x4',
    'float32',
    'float32x2',
    'float32x3',
    'float32x4',
    'uint32',
    'uint32x2',
    'uint32x3',
    'uint32x4',
    'sint32',
    'sint32x2',
    'sint32x3',
    'sint32x4',
    'unorm10-10-10-2',
    'unorm8x4-bgra',
  ]);

  const VALID_PRIMITIVE_TOPOLOGIES = new Set([
    'point-list',
    'line-list',
    'line-strip',
    'triangle-list',
    'triangle-strip',
  ]);

  const VALID_STRIP_INDEX_FORMATS = new Set(['uint16', 'uint32']);
  const VALID_FRONT_FACES = new Set(['ccw', 'cw']);
  const VALID_CULL_MODES = new Set(['none', 'front', 'back']);
  const VALID_STEP_MODES = new Set(['vertex', 'instance']);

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

  const FNV1A_64_INIT_HI = 0xcbf29ce4;
  const FNV1A_64_INIT_LO = 0x84222325;
  const U64_MASK = 0xffffffffffffffffn;

  const HEX_ONLY_RE = /^(?:0x)?([0-9a-f]{1,64})$/i;
  const PREFIXED_HASH_RE =
    /^(?:(?:reg|gpu):)?(?:wgpk|sh|hex|h|sid|mid|fnv1a|sha256|pl|bgl):(?:(?:vertex|fragment|compute|vs|ps|fs|cs):)?(?:0x)?([0-9a-f]{1,64})$/i;
  const NUM_TOKEN_RE = /^(?:(?:reg|gpu):)?(?:(?:wgpk|sh|h|sid|mid):)?num:([0-9]{1,20})$/i;
  const BI_TOKEN_RE = /^(?:(?:reg|gpu):)?(?:(?:wgpk|sh|h|sid|mid):)?bi:([0-9]{1,20})$/i;
  const WGPK_LABEL_RE = /^wgpk:(?:vertex|fragment|compute):(0x[0-9a-f]{1,16})$/i;
  const ENTRY_POINT_RE = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/;
  const SAFE_KEY_RE = /^(?:[a-z0-9_-]{1,24}:)?(?:0x)?[0-9a-f]{1,64}$/i;
  const SAFE_LAYOUT_KEY_RE = /^(?:auto|(?:[a-z0-9_-]{1,24}:)?(?:0x)?[0-9a-f]{1,64})$/i;
  const UNSAFE_CODE_RE = /[\s{}();<>`'"\\/]|@(?:vertex|fragment|compute|group|binding|location|builtin)\b/i;

  function defaultNow() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function hasProtoPollutionKeys(obj) {
    if (!obj || typeof obj !== 'object') return false;
    return (
      Object.prototype.hasOwnProperty.call(obj, '__proto__') ||
      Object.prototype.hasOwnProperty.call(obj, 'constructor') ||
      Object.prototype.hasOwnProperty.call(obj, 'prototype')
    );
  }

  function isPlainObject(val) {
    if (!val || typeof val !== 'object' || Array.isArray(val)) return false;
    const proto = Object.getPrototypeOf(val);
    return proto === Object.prototype || proto === null;
  }

  function validatePositiveInt(value, name, max) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got: ${value}`);
    }
    if (max !== undefined && value > max) {
      return max;
    }
    return value;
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

  const RECIPE_KEY_HASH_STATE = { hi: FNV1A_64_INIT_HI, lo: FNV1A_64_INIT_LO };

  function fnv1a64Hex(str) {
    const state = RECIPE_KEY_HASH_STATE;
    state.hi = FNV1A_64_INIT_HI;
    state.lo = FNV1A_64_INIT_LO;
    fnv1a64UpdateString(state, String(str));
    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  function isCanonicalLowerHex64(str) {
    if (str.length !== 18 || str.charCodeAt(0) !== 48 || str.charCodeAt(1) !== 120) {
      return false;
    }
    for (let i = 2; i < 18; i += 1) {
      const c = str.charCodeAt(i);
      if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) {
        return false;
      }
    }
    return true;
  }

  function formatHexDigits(hex) {
    const lower = hex.toLowerCase();
    return lower.length <= 16 ? `0x${lower.padStart(16, '0')}` : `0x${lower}`;
  }

  /**
   * Normalize a shader hash identifier into a canonical lowercase hex hash string (`0x...`).
   * Strictly rejects WGSL source code, whitespace, paths, or arbitrary strings.
   *
   * @param {unknown} val
   * @returns {string | null}
   */
  function normalizeShaderHash(val) {
    if (val === undefined || val === null) {
      return null;
    }
    if (typeof val === 'string') {
      if (isCanonicalLowerHex64(val)) {
        return val;
      }
      if (val.length === 0 || val.length > 96) {
        return null;
      }
      if (UNSAFE_CODE_RE.test(val)) {
        return null;
      }

      let m = HEX_ONLY_RE.exec(val);
      if (m) {
        return formatHexDigits(m[1]);
      }
      m = PREFIXED_HASH_RE.exec(val);
      if (m) {
        return formatHexDigits(m[1]);
      }
      m = NUM_TOKEN_RE.exec(val);
      if (m) {
        const n = Number(m[1]);
        if (Number.isSafeInteger(n) && n >= 0) {
          return `0x${n.toString(16).padStart(16, '0')}`;
        }
        return null;
      }
      m = BI_TOKEN_RE.exec(val);
      if (m) {
        try {
          const bi = BigInt(m[1]);
          if (bi >= 0n && bi <= U64_MASK) {
            return `0x${bi.toString(16).padStart(16, '0')}`;
          }
        } catch (_err) {
          return null;
        }
        return null;
      }
      return null;
    }
    if (typeof val === 'bigint') {
      if (val < 0n || val > U64_MASK) {
        return null;
      }
      return `0x${val.toString(16).padStart(16, '0')}`;
    }
    if (typeof val === 'number') {
      if (!Number.isSafeInteger(val) || val < 0) {
        return null;
      }
      return `0x${val.toString(16).padStart(16, '0')}`;
    }
    return null;
  }

  /**
   * Extract a sanitized shader hash from a WebGPU shader module object or registered ID token.
   * Never reads or copies WGSL source code (`.code` / `.wgsl` / `.wgslSource`).
   *
   * @param {unknown} mod
   * @param {unknown} [registeredId]
   * @returns {string | null}
   */
  function extractShaderHashFromModule(mod, registeredId) {
    const fromReg = normalizeShaderHash(registeredId);
    if (fromReg !== null) {
      return fromReg;
    }
    if (!mod || (typeof mod !== 'object' && typeof mod !== 'function')) {
      return null;
    }
    let normalized = normalizeShaderHash(mod.wgpkHash);
    if (normalized !== null) return normalized;
    normalized = normalizeShaderHash(mod.shaderHash);
    if (normalized !== null) return normalized;
    normalized = normalizeShaderHash(mod.hashHex);
    if (normalized !== null) return normalized;
    normalized = normalizeShaderHash(mod.hash);
    if (normalized !== null) return normalized;
    normalized = normalizeShaderHash(mod.shaderId);
    if (normalized !== null) return normalized;
    normalized = normalizeShaderHash(mod.moduleId);
    if (normalized !== null) return normalized;
    if (typeof mod.label === 'string') {
      const m = WGPK_LABEL_RE.exec(mod.label);
      if (m) {
        return formatHexDigits(m[1].slice(2));
      }
    }
    return null;
  }

  function sanitizeEntryPoint(val) {
    if (val === undefined || val === null || val === '') {
      return { ok: true, value: null };
    }
    if (typeof val !== 'string' || !ENTRY_POINT_RE.test(val)) {
      return { ok: false, value: null };
    }
    return { ok: true, value: val };
  }

  function sanitizeBlendComponent(comp) {
    if (comp === undefined || comp === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(comp) || hasProtoPollutionKeys(comp)) {
      return { ok: false, value: null };
    }
    const out = {};
    if (comp.operation !== undefined) {
      if (typeof comp.operation !== 'string' || !VALID_BLEND_OPERATIONS.has(comp.operation)) {
        return { ok: false, value: null };
      }
      out.operation = comp.operation;
    }
    if (comp.srcFactor !== undefined) {
      if (typeof comp.srcFactor !== 'string' || !VALID_BLEND_FACTORS.has(comp.srcFactor)) {
        return { ok: false, value: null };
      }
      out.srcFactor = comp.srcFactor;
    }
    if (comp.dstFactor !== undefined) {
      if (typeof comp.dstFactor !== 'string' || !VALID_BLEND_FACTORS.has(comp.dstFactor)) {
        return { ok: false, value: null };
      }
      out.dstFactor = comp.dstFactor;
    }
    return { ok: true, value: out };
  }

  function sanitizeBlendState(item) {
    if (item === undefined || item === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(item) || hasProtoPollutionKeys(item)) {
      return { ok: false, value: null };
    }
    const out = {};
    let hasAny = false;
    if (item.color !== undefined && item.color !== null) {
      const c = sanitizeBlendComponent(item.color);
      if (!c.ok) return { ok: false, value: null };
      out.color = c.value;
      hasAny = true;
    }
    if (item.alpha !== undefined && item.alpha !== null) {
      const a = sanitizeBlendComponent(item.alpha);
      if (!a.ok) return { ok: false, value: null };
      out.alpha = a.value;
      hasAny = true;
    }
    if (item.writeMask !== undefined && item.writeMask !== null) {
      if (
        typeof item.writeMask !== 'number' ||
        !Number.isInteger(item.writeMask) ||
        item.writeMask < 0 ||
        item.writeMask > 0xf
      ) {
        return { ok: false, value: null };
      }
      out.writeMask = item.writeMask;
      hasAny = true;
    }
    return { ok: true, value: hasAny ? out : null };
  }

  function sanitizeTargetFormats(arr) {
    if (arr === undefined || arr === null) {
      return { ok: true, value: [] };
    }
    if (!Array.isArray(arr) || arr.length > MAX_TARGET_FORMATS) {
      return { ok: false, value: [] };
    }
    const out = new Array(arr.length);
    for (let i = 0; i < arr.length; i += 1) {
      const fmt = arr[i];
      if (fmt === null) {
        out[i] = null;
        continue;
      }
      if (typeof fmt !== 'string' || !VALID_COLOR_TARGET_FORMATS.has(fmt)) {
        return { ok: false, value: [] };
      }
      out[i] = fmt;
    }
    return { ok: true, value: out };
  }

  function sanitizeBlendStates(arr) {
    if (arr === undefined || arr === null) {
      return { ok: true, value: [] };
    }
    if (!Array.isArray(arr) || arr.length > MAX_TARGET_FORMATS) {
      return { ok: false, value: [] };
    }
    const out = new Array(arr.length);
    for (let i = 0; i < arr.length; i += 1) {
      const res = sanitizeBlendState(arr[i]);
      if (!res.ok) return { ok: false, value: [] };
      out[i] = res.value;
    }
    return { ok: true, value: out };
  }

  function sanitizeStencilFace(face) {
    if (face === undefined || face === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(face) || hasProtoPollutionKeys(face)) {
      return { ok: false, value: null };
    }
    const out = {};
    if (face.compare !== undefined) {
      if (typeof face.compare !== 'string' || !VALID_COMPARE_FUNCTIONS.has(face.compare)) {
        return { ok: false, value: null };
      }
      out.compare = face.compare;
    }
    if (face.failOp !== undefined) {
      if (typeof face.failOp !== 'string' || !VALID_STENCIL_OPS.has(face.failOp)) {
        return { ok: false, value: null };
      }
      out.failOp = face.failOp;
    }
    if (face.depthFailOp !== undefined) {
      if (typeof face.depthFailOp !== 'string' || !VALID_STENCIL_OPS.has(face.depthFailOp)) {
        return { ok: false, value: null };
      }
      out.depthFailOp = face.depthFailOp;
    }
    if (face.passOp !== undefined) {
      if (typeof face.passOp !== 'string' || !VALID_STENCIL_OPS.has(face.passOp)) {
        return { ok: false, value: null };
      }
      out.passOp = face.passOp;
    }
    return { ok: true, value: out };
  }

  function sanitizeDepthStencil(ds) {
    if (ds === undefined || ds === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(ds) || hasProtoPollutionKeys(ds)) {
      return { ok: false, value: null };
    }
    if (typeof ds.format !== 'string' || !VALID_DEPTH_STENCIL_FORMATS.has(ds.format)) {
      return { ok: false, value: null };
    }
    const out = { format: ds.format };
    if (ds.depthWriteEnabled !== undefined) {
      if (typeof ds.depthWriteEnabled !== 'boolean') {
        return { ok: false, value: null };
      }
      out.depthWriteEnabled = ds.depthWriteEnabled;
    }
    if (ds.depthCompare !== undefined) {
      if (typeof ds.depthCompare !== 'string' || !VALID_COMPARE_FUNCTIONS.has(ds.depthCompare)) {
        return { ok: false, value: null };
      }
      out.depthCompare = ds.depthCompare;
    }
    if (ds.depthBias !== undefined) {
      if (typeof ds.depthBias !== 'number' || !Number.isInteger(ds.depthBias)) {
        return { ok: false, value: null };
      }
      out.depthBias = ds.depthBias;
    }
    if (ds.depthBiasSlopeScale !== undefined) {
      if (typeof ds.depthBiasSlopeScale !== 'number' || !Number.isFinite(ds.depthBiasSlopeScale)) {
        return { ok: false, value: null };
      }
      out.depthBiasSlopeScale = Object.is(ds.depthBiasSlopeScale, -0) ? 0 : ds.depthBiasSlopeScale;
    }
    if (ds.depthBiasClamp !== undefined) {
      if (typeof ds.depthBiasClamp !== 'number' || !Number.isFinite(ds.depthBiasClamp)) {
        return { ok: false, value: null };
      }
      out.depthBiasClamp = Object.is(ds.depthBiasClamp, -0) ? 0 : ds.depthBiasClamp;
    }
    if (ds.stencilReadMask !== undefined) {
      if (
        typeof ds.stencilReadMask !== 'number' ||
        !Number.isInteger(ds.stencilReadMask) ||
        ds.stencilReadMask < 0 ||
        ds.stencilReadMask > 0xffffffff
      ) {
        return { ok: false, value: null };
      }
      out.stencilReadMask = ds.stencilReadMask >>> 0;
    }
    if (ds.stencilWriteMask !== undefined) {
      if (
        typeof ds.stencilWriteMask !== 'number' ||
        !Number.isInteger(ds.stencilWriteMask) ||
        ds.stencilWriteMask < 0 ||
        ds.stencilWriteMask > 0xffffffff
      ) {
        return { ok: false, value: null };
      }
      out.stencilWriteMask = ds.stencilWriteMask >>> 0;
    }
    if (ds.stencilFront !== undefined && ds.stencilFront !== null) {
      const f = sanitizeStencilFace(ds.stencilFront);
      if (!f.ok) return { ok: false, value: null };
      out.stencilFront = f.value;
    }
    if (ds.stencilBack !== undefined && ds.stencilBack !== null) {
      const b = sanitizeStencilFace(ds.stencilBack);
      if (!b.ok) return { ok: false, value: null };
      out.stencilBack = b.value;
    }
    return { ok: true, value: out };
  }

  function sanitizePrimitive(prim) {
    if (prim === undefined || prim === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(prim) || hasProtoPollutionKeys(prim)) {
      return { ok: false, value: null };
    }
    const out = {};
    let hasAny = false;
    if (prim.topology !== undefined) {
      if (typeof prim.topology !== 'string' || !VALID_PRIMITIVE_TOPOLOGIES.has(prim.topology)) {
        return { ok: false, value: null };
      }
      out.topology = prim.topology;
      hasAny = true;
    }
    if (prim.stripIndexFormat !== undefined && prim.stripIndexFormat !== null) {
      if (
        typeof prim.stripIndexFormat !== 'string' ||
        !VALID_STRIP_INDEX_FORMATS.has(prim.stripIndexFormat)
      ) {
        return { ok: false, value: null };
      }
      out.stripIndexFormat = prim.stripIndexFormat;
      hasAny = true;
    }
    if (prim.frontFace !== undefined) {
      if (typeof prim.frontFace !== 'string' || !VALID_FRONT_FACES.has(prim.frontFace)) {
        return { ok: false, value: null };
      }
      out.frontFace = prim.frontFace;
      hasAny = true;
    }
    if (prim.cullMode !== undefined) {
      if (typeof prim.cullMode !== 'string' || !VALID_CULL_MODES.has(prim.cullMode)) {
        return { ok: false, value: null };
      }
      out.cullMode = prim.cullMode;
      hasAny = true;
    }
    if (prim.unclippedDepth !== undefined) {
      if (typeof prim.unclippedDepth !== 'boolean') {
        return { ok: false, value: null };
      }
      out.unclippedDepth = prim.unclippedDepth;
      hasAny = true;
    }
    return { ok: true, value: hasAny ? out : null };
  }

  function sanitizeMultisample(ms) {
    if (ms === undefined || ms === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(ms) || hasProtoPollutionKeys(ms)) {
      return { ok: false, value: null };
    }
    const out = {};
    let hasAny = false;
    if (ms.count !== undefined) {
      if (
        typeof ms.count !== 'number' ||
        !Number.isInteger(ms.count) ||
        ms.count < 1 ||
        ms.count > 16
      ) {
        return { ok: false, value: null };
      }
      out.count = ms.count;
      hasAny = true;
    }
    if (ms.mask !== undefined) {
      if (
        typeof ms.mask !== 'number' ||
        !Number.isInteger(ms.mask) ||
        ms.mask < 0 ||
        ms.mask > 0xffffffff
      ) {
        return { ok: false, value: null };
      }
      out.mask = ms.mask >>> 0;
      hasAny = true;
    }
    if (ms.alphaToCoverageEnabled !== undefined) {
      if (typeof ms.alphaToCoverageEnabled !== 'boolean') {
        return { ok: false, value: null };
      }
      out.alphaToCoverageEnabled = ms.alphaToCoverageEnabled;
      hasAny = true;
    }
    return { ok: true, value: hasAny ? out : null };
  }

  function sanitizeVertexBuffers(bufs) {
    if (bufs === undefined || bufs === null) {
      return { ok: true, value: [] };
    }
    if (!Array.isArray(bufs) || bufs.length > MAX_VERTEX_BUFFERS) {
      return { ok: false, value: [] };
    }
    const out = new Array(bufs.length);
    for (let i = 0; i < bufs.length; i += 1) {
      const slot = bufs[i];
      if (slot === null || slot === undefined) {
        out[i] = null;
        continue;
      }
      if (!isPlainObject(slot) || hasProtoPollutionKeys(slot)) {
        return { ok: false, value: [] };
      }
      if (
        typeof slot.arrayStride !== 'number' ||
        !Number.isInteger(slot.arrayStride) ||
        slot.arrayStride < 0 ||
        slot.arrayStride > MAX_ARRAY_STRIDE
      ) {
        return { ok: false, value: [] };
      }
      const stepMode = slot.stepMode !== undefined ? slot.stepMode : 'vertex';
      if (typeof stepMode !== 'string' || !VALID_STEP_MODES.has(stepMode)) {
        return { ok: false, value: [] };
      }
      const rawAttrs = slot.attributes;
      if (!Array.isArray(rawAttrs) || rawAttrs.length > MAX_VERTEX_ATTRIBUTES) {
        return { ok: false, value: [] };
      }
      const attrs = new Array(rawAttrs.length);
      for (let j = 0; j < rawAttrs.length; j += 1) {
        const a = rawAttrs[j];
        if (!isPlainObject(a) || hasProtoPollutionKeys(a)) {
          return { ok: false, value: [] };
        }
        if (
          typeof a.shaderLocation !== 'number' ||
          !Number.isInteger(a.shaderLocation) ||
          a.shaderLocation < 0 ||
          a.shaderLocation >= MAX_VERTEX_ATTRIBUTES
        ) {
          return { ok: false, value: [] };
        }
        if (
          typeof a.offset !== 'number' ||
          !Number.isInteger(a.offset) ||
          a.offset < 0 ||
          a.offset > MAX_ARRAY_STRIDE
        ) {
          return { ok: false, value: [] };
        }
        if (typeof a.format !== 'string' || !VALID_VERTEX_FORMATS.has(a.format)) {
          return { ok: false, value: [] };
        }
        attrs[j] = {
          shaderLocation: a.shaderLocation,
          offset: a.offset,
          format: a.format,
        };
      }
      out[i] = {
        arrayStride: slot.arrayStride,
        stepMode,
        attributes: attrs,
      };
    }
    return { ok: true, value: out };
  }

  function sanitizeLayoutKey(val) {
    if (val === undefined || val === null || val === '') {
      return { ok: true, value: null };
    }
    if (typeof val === 'string') {
      if (val === 'auto') {
        return { ok: true, value: 'auto' };
      }
      if (isCanonicalLowerHex64(val)) {
        return { ok: true, value: val };
      }
      if (val.length > 96 || UNSAFE_CODE_RE.test(val) || !SAFE_LAYOUT_KEY_RE.test(val)) {
        return { ok: false, value: null };
      }
      return { ok: true, value: val.toLowerCase() };
    }
    if (typeof val === 'bigint') {
      const h = normalizeShaderHash(val);
      return h ? { ok: true, value: h } : { ok: false, value: null };
    }
    return { ok: false, value: null };
  }

  function sanitizeRecipeKey(val) {
    if (val === undefined || val === null) {
      return { ok: true, value: null };
    }
    if (typeof val === 'string') {
      if (isCanonicalLowerHex64(val)) {
        return { ok: true, value: val };
      }
      if (
        val.length === 0 ||
        val.length > 96 ||
        UNSAFE_CODE_RE.test(val) ||
        !SAFE_KEY_RE.test(val)
      ) {
        return { ok: false, value: null };
      }
      return { ok: true, value: val.toLowerCase() };
    }
    if (typeof val === 'bigint') {
      const h = normalizeShaderHash(val);
      return h ? { ok: true, value: h } : { ok: false, value: null };
    }
    if (typeof val === 'number') {
      if (!Number.isSafeInteger(val) || val < 0) {
        return { ok: false, value: null };
      }
      return { ok: true, value: `0x${val.toString(16).padStart(16, '0')}` };
    }
    return { ok: false, value: null };
  }

  // Precomputed decimal strings for small non-negative integers (writeMask, locations, counts, offsets).
  const SMALL_INT_STRINGS = new Array(257);
  for (let i = 0; i <= 256; i += 1) {
    SMALL_INT_STRINGS[i] = String(i);
  }

  function fnv1a64UpdateNumber(state, n) {
    if (n >= 0 && n <= 256 && (n | 0) === n) {
      fnv1a64UpdateString(state, SMALL_INT_STRINGS[n]);
      return;
    }
    if (typeof n !== 'number' || !Number.isFinite(n)) {
      fnv1a64UpdateString(state, 'null');
      return;
    }
    fnv1a64UpdateString(state, Object.is(n, -0) ? '0' : String(n));
  }

  function fnv1a64UpdateJsonString(state, str) {
    fnv1a64UpdateByte(state, 0x22); // '"'
    const len = str.length;
    let needsEscape = false;
    for (let i = 0; i < len; i += 1) {
      const c = str.charCodeAt(i);
      if (c < 0x20 || c === 0x22 || c === 0x5c) {
        needsEscape = true;
        break;
      }
    }
    if (!needsEscape) {
      fnv1a64UpdateString(state, str);
    } else {
      for (let i = 0; i < len; i += 1) {
        const c = str.charCodeAt(i);
        if (c === 0x22) {
          fnv1a64UpdateString(state, '\\"');
        } else if (c === 0x5c) {
          fnv1a64UpdateString(state, '\\\\');
        } else if (c === 0x08) {
          fnv1a64UpdateString(state, '\\b');
        } else if (c === 0x0c) {
          fnv1a64UpdateString(state, '\\f');
        } else if (c === 0x0a) {
          fnv1a64UpdateString(state, '\\n');
        } else if (c === 0x0d) {
          fnv1a64UpdateString(state, '\\r');
        } else if (c === 0x09) {
          fnv1a64UpdateString(state, '\\t');
        } else if (c < 0x20) {
          fnv1a64UpdateString(state, '\\u00' + c.toString(16).padStart(2, '0'));
        } else {
          fnv1a64UpdateString(state, str.charAt(i));
        }
      }
    }
    fnv1a64UpdateByte(state, 0x22); // '"'
  }

  function fnv1a64UpdateNullableJsonString(state, val) {
    if (val === null || val === undefined) {
      fnv1a64UpdateString(state, 'null');
    } else {
      fnv1a64UpdateJsonString(state, String(val));
    }
  }

  function fnv1a64UpdateBlendComponent(state, comp) {
    if (!comp) {
      fnv1a64UpdateString(state, 'null');
      return;
    }
    fnv1a64UpdateByte(state, 0x7b); // '{'
    let first = true;
    if (comp.operation !== undefined) {
      fnv1a64UpdateString(state, '"operation":');
      fnv1a64UpdateJsonString(state, comp.operation);
      first = false;
    }
    if (comp.srcFactor !== undefined) {
      if (!first) fnv1a64UpdateByte(state, 0x2c);
      fnv1a64UpdateString(state, '"srcFactor":');
      fnv1a64UpdateJsonString(state, comp.srcFactor);
      first = false;
    }
    if (comp.dstFactor !== undefined) {
      if (!first) fnv1a64UpdateByte(state, 0x2c);
      fnv1a64UpdateString(state, '"dstFactor":');
      fnv1a64UpdateJsonString(state, comp.dstFactor);
    }
    fnv1a64UpdateByte(state, 0x7d); // '}'
  }

  function fnv1a64UpdateStencilFace(state, face) {
    if (!face) {
      fnv1a64UpdateString(state, 'null');
      return;
    }
    fnv1a64UpdateByte(state, 0x7b); // '{'
    let first = true;
    if (face.compare !== undefined) {
      fnv1a64UpdateString(state, '"compare":');
      fnv1a64UpdateJsonString(state, face.compare);
      first = false;
    }
    if (face.failOp !== undefined) {
      if (!first) fnv1a64UpdateByte(state, 0x2c);
      fnv1a64UpdateString(state, '"failOp":');
      fnv1a64UpdateJsonString(state, face.failOp);
      first = false;
    }
    if (face.depthFailOp !== undefined) {
      if (!first) fnv1a64UpdateByte(state, 0x2c);
      fnv1a64UpdateString(state, '"depthFailOp":');
      fnv1a64UpdateJsonString(state, face.depthFailOp);
      first = false;
    }
    if (face.passOp !== undefined) {
      if (!first) fnv1a64UpdateByte(state, 0x2c);
      fnv1a64UpdateString(state, '"passOp":');
      fnv1a64UpdateJsonString(state, face.passOp);
    }
    fnv1a64UpdateByte(state, 0x7d); // '}'
  }

  /**
   * Compute a deterministic 64-bit FNV-1a hex key from the canonical sanitized recipe body
   * by streaming canonical JSON bytes directly into 32-bit-limb FNV-1a (zero JSON.stringify
   * and zero temporary body/string allocations; bit-exact with legacy JSON.stringify digest).
   *
   * @param {object} recipe
   * @returns {string}
   */
  function computeRecipeKey(recipe) {
    const state = RECIPE_KEY_HASH_STATE;
    state.hi = FNV1A_64_INIT_HI;
    state.lo = FNV1A_64_INIT_LO;

    fnv1a64UpdateString(state, '{"kind":');
    fnv1a64UpdateNullableJsonString(state, recipe.kind);
    fnv1a64UpdateString(state, ',"vsHash":');
    fnv1a64UpdateNullableJsonString(state, recipe.vsHash);
    fnv1a64UpdateString(state, ',"psHash":');
    fnv1a64UpdateNullableJsonString(state, recipe.psHash);
    fnv1a64UpdateString(state, ',"csHash":');
    fnv1a64UpdateNullableJsonString(state, recipe.csHash);
    fnv1a64UpdateString(state, ',"vertexEntry":');
    fnv1a64UpdateNullableJsonString(state, recipe.vertexEntry);
    fnv1a64UpdateString(state, ',"fragmentEntry":');
    fnv1a64UpdateNullableJsonString(state, recipe.fragmentEntry);
    fnv1a64UpdateString(state, ',"computeEntry":');
    fnv1a64UpdateNullableJsonString(state, recipe.computeEntry);

    fnv1a64UpdateString(state, ',"targetFormats":');
    const targetFormats = recipe.targetFormats;
    if (Array.isArray(targetFormats)) {
      fnv1a64UpdateByte(state, 0x5b); // '['
      for (let i = 0; i < targetFormats.length; i += 1) {
        if (i > 0) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateNullableJsonString(state, targetFormats[i]);
      }
      fnv1a64UpdateByte(state, 0x5d); // ']'
    } else {
      fnv1a64UpdateString(state, 'null');
    }

    fnv1a64UpdateString(state, ',"blendStates":');
    const blendStates = recipe.blendStates;
    if (Array.isArray(blendStates)) {
      fnv1a64UpdateByte(state, 0x5b); // '['
      for (let i = 0; i < blendStates.length; i += 1) {
        if (i > 0) fnv1a64UpdateByte(state, 0x2c);
        const bs = blendStates[i];
        if (!bs) {
          fnv1a64UpdateString(state, 'null');
        } else {
          fnv1a64UpdateByte(state, 0x7b); // '{'
          let first = true;
          if (bs.color !== undefined) {
            fnv1a64UpdateString(state, '"color":');
            fnv1a64UpdateBlendComponent(state, bs.color);
            first = false;
          }
          if (bs.alpha !== undefined) {
            if (!first) fnv1a64UpdateByte(state, 0x2c);
            fnv1a64UpdateString(state, '"alpha":');
            fnv1a64UpdateBlendComponent(state, bs.alpha);
            first = false;
          }
          if (bs.writeMask !== undefined) {
            if (!first) fnv1a64UpdateByte(state, 0x2c);
            fnv1a64UpdateString(state, '"writeMask":');
            fnv1a64UpdateNumber(state, bs.writeMask);
          }
          fnv1a64UpdateByte(state, 0x7d); // '}'
        }
      }
      fnv1a64UpdateByte(state, 0x5d); // ']'
    } else {
      fnv1a64UpdateString(state, 'null');
    }

    fnv1a64UpdateString(state, ',"depthStencil":');
    const ds = recipe.depthStencil;
    if (!ds) {
      fnv1a64UpdateString(state, 'null');
    } else {
      fnv1a64UpdateString(state, '{"format":');
      fnv1a64UpdateNullableJsonString(state, ds.format);
      if (ds.depthWriteEnabled !== undefined) {
        fnv1a64UpdateString(state, ds.depthWriteEnabled ? ',"depthWriteEnabled":true' : ',"depthWriteEnabled":false');
      }
      if (ds.depthCompare !== undefined) {
        fnv1a64UpdateString(state, ',"depthCompare":');
        fnv1a64UpdateJsonString(state, ds.depthCompare);
      }
      if (ds.depthBias !== undefined) {
        fnv1a64UpdateString(state, ',"depthBias":');
        fnv1a64UpdateNumber(state, ds.depthBias);
      }
      if (ds.depthBiasSlopeScale !== undefined) {
        fnv1a64UpdateString(state, ',"depthBiasSlopeScale":');
        fnv1a64UpdateNumber(state, ds.depthBiasSlopeScale);
      }
      if (ds.depthBiasClamp !== undefined) {
        fnv1a64UpdateString(state, ',"depthBiasClamp":');
        fnv1a64UpdateNumber(state, ds.depthBiasClamp);
      }
      if (ds.stencilReadMask !== undefined) {
        fnv1a64UpdateString(state, ',"stencilReadMask":');
        fnv1a64UpdateNumber(state, ds.stencilReadMask);
      }
      if (ds.stencilWriteMask !== undefined) {
        fnv1a64UpdateString(state, ',"stencilWriteMask":');
        fnv1a64UpdateNumber(state, ds.stencilWriteMask);
      }
      if (ds.stencilFront !== undefined) {
        fnv1a64UpdateString(state, ',"stencilFront":');
        fnv1a64UpdateStencilFace(state, ds.stencilFront);
      }
      if (ds.stencilBack !== undefined) {
        fnv1a64UpdateString(state, ',"stencilBack":');
        fnv1a64UpdateStencilFace(state, ds.stencilBack);
      }
      fnv1a64UpdateByte(state, 0x7d); // '}'
    }

    fnv1a64UpdateString(state, ',"primitive":');
    const prim = recipe.primitive;
    if (!prim) {
      fnv1a64UpdateString(state, 'null');
    } else {
      fnv1a64UpdateByte(state, 0x7b); // '{'
      let first = true;
      if (prim.topology !== undefined) {
        fnv1a64UpdateString(state, '"topology":');
        fnv1a64UpdateJsonString(state, prim.topology);
        first = false;
      }
      if (prim.stripIndexFormat !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(state, '"stripIndexFormat":');
        fnv1a64UpdateJsonString(state, prim.stripIndexFormat);
        first = false;
      }
      if (prim.frontFace !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(state, '"frontFace":');
        fnv1a64UpdateJsonString(state, prim.frontFace);
        first = false;
      }
      if (prim.cullMode !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(state, '"cullMode":');
        fnv1a64UpdateJsonString(state, prim.cullMode);
        first = false;
      }
      if (prim.unclippedDepth !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(state, prim.unclippedDepth ? '"unclippedDepth":true' : '"unclippedDepth":false');
      }
      fnv1a64UpdateByte(state, 0x7d); // '}'
    }

    fnv1a64UpdateString(state, ',"multisample":');
    const ms = recipe.multisample;
    if (!ms) {
      fnv1a64UpdateString(state, 'null');
    } else {
      fnv1a64UpdateByte(state, 0x7b); // '{'
      let first = true;
      if (ms.count !== undefined) {
        fnv1a64UpdateString(state, '"count":');
        fnv1a64UpdateNumber(state, ms.count);
        first = false;
      }
      if (ms.mask !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(state, '"mask":');
        fnv1a64UpdateNumber(state, ms.mask);
        first = false;
      }
      if (ms.alphaToCoverageEnabled !== undefined) {
        if (!first) fnv1a64UpdateByte(state, 0x2c);
        fnv1a64UpdateString(
          state,
          ms.alphaToCoverageEnabled ? '"alphaToCoverageEnabled":true' : '"alphaToCoverageEnabled":false'
        );
      }
      fnv1a64UpdateByte(state, 0x7d); // '}'
    }

    fnv1a64UpdateString(state, ',"vertexBuffers":');
    const vbs = recipe.vertexBuffers;
    if (Array.isArray(vbs)) {
      fnv1a64UpdateByte(state, 0x5b); // '['
      for (let i = 0; i < vbs.length; i += 1) {
        if (i > 0) fnv1a64UpdateByte(state, 0x2c);
        const vb = vbs[i];
        if (!vb) {
          fnv1a64UpdateString(state, 'null');
        } else {
          fnv1a64UpdateString(state, '{"arrayStride":');
          fnv1a64UpdateNumber(state, vb.arrayStride);
          fnv1a64UpdateString(state, ',"stepMode":');
          fnv1a64UpdateJsonString(state, vb.stepMode);
          fnv1a64UpdateString(state, ',"attributes":[');
          const attrs = vb.attributes;
          if (Array.isArray(attrs)) {
            for (let j = 0; j < attrs.length; j += 1) {
              if (j > 0) fnv1a64UpdateByte(state, 0x2c);
              const a = attrs[j];
              fnv1a64UpdateString(state, '{"shaderLocation":');
              fnv1a64UpdateNumber(state, a.shaderLocation);
              fnv1a64UpdateString(state, ',"offset":');
              fnv1a64UpdateNumber(state, a.offset);
              fnv1a64UpdateString(state, ',"format":');
              fnv1a64UpdateJsonString(state, a.format);
              fnv1a64UpdateByte(state, 0x7d); // '}'
            }
          }
          fnv1a64UpdateString(state, ']}');
        }
      }
      fnv1a64UpdateByte(state, 0x5d); // ']'
    } else {
      fnv1a64UpdateString(state, 'null');
    }

    fnv1a64UpdateString(state, ',"layoutKey":');
    fnv1a64UpdateNullableJsonString(state, recipe.layoutKey);
    fnv1a64UpdateByte(state, 0x7d); // '}'

    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  function cloneSanitizedRecipe(recipe) {
    return {
      kind: recipe.kind,
      key: recipe.key,
      vsHash: recipe.vsHash,
      psHash: recipe.psHash,
      csHash: recipe.csHash,
      vertexEntry: recipe.vertexEntry,
      fragmentEntry: recipe.fragmentEntry,
      computeEntry: recipe.computeEntry,
      targetFormats: recipe.targetFormats.slice(),
      blendStates: recipe.blendStates.map((b) =>
        b
          ? {
              ...(b.color ? { color: { ...b.color } } : {}),
              ...(b.alpha ? { alpha: { ...b.alpha } } : {}),
              ...(b.writeMask !== undefined ? { writeMask: b.writeMask } : {}),
            }
          : null
      ),
      depthStencil: recipe.depthStencil
        ? {
            ...recipe.depthStencil,
            ...(recipe.depthStencil.stencilFront
              ? { stencilFront: { ...recipe.depthStencil.stencilFront } }
              : {}),
            ...(recipe.depthStencil.stencilBack
              ? { stencilBack: { ...recipe.depthStencil.stencilBack } }
              : {}),
          }
        : null,
      primitive: recipe.primitive ? { ...recipe.primitive } : null,
      multisample: recipe.multisample ? { ...recipe.multisample } : null,
      vertexBuffers: recipe.vertexBuffers.map((vb) =>
        vb
          ? {
              arrayStride: vb.arrayStride,
              stepMode: vb.stepMode,
              attributes: vb.attributes.map((a) => ({ ...a })),
            }
          : null
      ),
      layoutKey: recipe.layoutKey,
    };
  }

  /**
   * Validate and strip an arbitrary recipe candidate down to ONLY the sanitized PSO recipe fields.
   * Returns `null` if required fields are missing or any structural field is invalid/unsafe.
   *
   * @param {unknown} input
   * @returns {object | null}
   */
  function sanitizePsoRecipe(input) {
    if (!isPlainObject(input) || hasProtoPollutionKeys(input)) {
      return null;
    }
    const kind = input.kind;
    if (kind !== 'render' && kind !== 'compute') {
      return null;
    }

    const keyRes = sanitizeRecipeKey(input.key);
    if (!keyRes.ok) {
      return null;
    }
    const layoutRes = sanitizeLayoutKey(input.layoutKey);
    if (!layoutRes.ok) {
      return null;
    }

    if (kind === 'compute') {
      const csHash = normalizeShaderHash(input.csHash);
      if (csHash === null) {
        return null;
      }
      const computeEntryRes = sanitizeEntryPoint(input.computeEntry);
      if (!computeEntryRes.ok) {
        return null;
      }
      const recipe = {
        kind: 'compute',
        key: '',
        vsHash: null,
        psHash: null,
        csHash,
        vertexEntry: null,
        fragmentEntry: null,
        computeEntry: computeEntryRes.value,
        targetFormats: [],
        blendStates: [],
        depthStencil: null,
        primitive: null,
        multisample: null,
        vertexBuffers: [],
        layoutKey: layoutRes.value,
      };
      recipe.key = keyRes.value !== null ? keyRes.value : computeRecipeKey(recipe);
      return recipe;
    }

    // kind === 'render'
    const vsHash = normalizeShaderHash(input.vsHash);
    if (vsHash === null) {
      return null;
    }
    let psHash = null;
    if (input.psHash !== undefined && input.psHash !== null) {
      psHash = normalizeShaderHash(input.psHash);
      if (psHash === null) {
        return null;
      }
    }
    const vertexEntryRes = sanitizeEntryPoint(input.vertexEntry);
    if (!vertexEntryRes.ok) return null;
    const fragmentEntryRes = sanitizeEntryPoint(input.fragmentEntry);
    if (!fragmentEntryRes.ok) return null;

    const targetFormatsRes = sanitizeTargetFormats(input.targetFormats);
    if (!targetFormatsRes.ok) return null;
    const blendStatesRes = sanitizeBlendStates(input.blendStates);
    if (!blendStatesRes.ok) return null;
    const depthStencilRes = sanitizeDepthStencil(input.depthStencil);
    if (!depthStencilRes.ok) return null;
    const primitiveRes = sanitizePrimitive(input.primitive);
    if (!primitiveRes.ok) return null;
    const multisampleRes = sanitizeMultisample(input.multisample);
    if (!multisampleRes.ok) return null;
    const vertexBuffersRes = sanitizeVertexBuffers(input.vertexBuffers);
    if (!vertexBuffersRes.ok) return null;

    const recipe = {
      kind: 'render',
      key: '',
      vsHash,
      psHash,
      csHash: null,
      vertexEntry: vertexEntryRes.value,
      fragmentEntry: fragmentEntryRes.value,
      computeEntry: null,
      targetFormats: targetFormatsRes.value,
      blendStates: blendStatesRes.value,
      depthStencil: depthStencilRes.value,
      primitive: primitiveRes.value,
      multisample: multisampleRes.value,
      vertexBuffers: vertexBuffersRes.value,
      layoutKey: layoutRes.value,
    };
    recipe.key = keyRes.value !== null ? keyRes.value : computeRecipeKey(recipe);
    return recipe;
  }

  /**
   * Build a sanitized PSO recipe directly from a WebGPU render or compute pipeline descriptor
   * plus optional hash metadata. Never reads WGSL code strings or records opaque-only sessions.
   *
   * @param {'render' | 'compute'} kind
   * @param {object} descriptor
   * @param {object} [meta]
   * @returns {object | null}
   */
  function buildSanitizedRecipeFromDescriptor(kind, descriptor, meta) {
    if (!descriptor || typeof descriptor !== 'object') {
      return null;
    }
    const m = meta && typeof meta === 'object' ? meta : {};
    let layoutKey = m.layoutKey !== undefined ? m.layoutKey : null;
    if (layoutKey === null) {
      if (descriptor.layout === 'auto') {
        layoutKey = 'auto';
      } else if (descriptor.layout && typeof descriptor.layout === 'object') {
        layoutKey = extractShaderHashFromModule(descriptor.layout, m.layoutId);
      }
    }

    if (kind === 'compute') {
      const comp = descriptor.compute && typeof descriptor.compute === 'object' ? descriptor.compute : null;
      if (!comp) return null;
      const csHash =
        normalizeShaderHash(m.csHash) || extractShaderHashFromModule(comp.module, m.csRegisteredId);
      if (csHash === null) {
        return null;
      }
      return sanitizePsoRecipe({
        kind: 'compute',
        key: m.key,
        csHash,
        computeEntry: comp.entryPoint !== undefined ? comp.entryPoint : null,
        layoutKey,
      });
    }

    if (kind === 'render') {
      const vert = descriptor.vertex && typeof descriptor.vertex === 'object' ? descriptor.vertex : null;
      if (!vert) return null;
      const vsHash =
        normalizeShaderHash(m.vsHash) || extractShaderHashFromModule(vert.module, m.vsRegisteredId);
      if (vsHash === null) {
        return null;
      }
      const frag =
        descriptor.fragment && typeof descriptor.fragment === 'object' ? descriptor.fragment : null;
      let psHash = null;
      if (frag) {
        psHash =
          normalizeShaderHash(m.psHash) ||
          extractShaderHashFromModule(frag.module, m.psRegisteredId);
        // If a fragment stage is present without a stable shader hash, skip recording a partial/broken recipe.
        if (frag.module && psHash === null) {
          return null;
        }
      }

      const targetFormats = [];
      const blendStates = [];
      if (frag && Array.isArray(frag.targets)) {
        for (let i = 0; i < frag.targets.length && i < MAX_TARGET_FORMATS; i += 1) {
          const t = frag.targets[i];
          if (!t || typeof t !== 'object') {
            targetFormats.push(null);
            blendStates.push(null);
            continue;
          }
          targetFormats.push(t.format !== undefined ? t.format : null);
          const hasColor = t.blend && typeof t.blend === 'object' && t.blend.color !== undefined && t.blend.color !== null;
          const hasAlpha = t.blend && typeof t.blend === 'object' && t.blend.alpha !== undefined && t.blend.alpha !== null;
          const hasMask = t.writeMask !== undefined && t.writeMask !== null;
          if (hasColor || hasAlpha || hasMask) {
            const bs = {};
            if (hasColor) bs.color = t.blend.color;
            if (hasAlpha) bs.alpha = t.blend.alpha;
            if (hasMask) bs.writeMask = t.writeMask;
            blendStates.push(bs);
          } else {
            blendStates.push(null);
          }
        }
      }

      let rawBuffers = null;
      if (Array.isArray(vert.buffers)) {
        const bufLimit = vert.buffers.length < MAX_VERTEX_BUFFERS ? vert.buffers.length : MAX_VERTEX_BUFFERS;
        let needsCopy = vert.buffers.length > MAX_VERTEX_BUFFERS;
        if (!needsCopy) {
          for (let i = 0; i < bufLimit; i += 1) {
            const b = vert.buffers[i];
            if (b !== null && b !== undefined && (!isPlainObject(b) || !Array.isArray(b.attributes))) {
              needsCopy = true;
              break;
            }
          }
        }
        if (!needsCopy) {
          rawBuffers = vert.buffers;
        } else {
          rawBuffers = new Array(bufLimit);
          for (let i = 0; i < bufLimit; i += 1) {
            const b = vert.buffers[i];
            if (!b || typeof b !== 'object') {
              rawBuffers[i] = null;
            } else {
              rawBuffers[i] = {
                arrayStride: b.arrayStride,
                stepMode: b.stepMode !== undefined ? b.stepMode : 'vertex',
                attributes: Array.isArray(b.attributes) ? b.attributes : [],
              };
            }
          }
        }
      }

      const rawDepthStencil =
        descriptor.depthStencil && typeof descriptor.depthStencil === 'object'
          ? isPlainObject(descriptor.depthStencil)
            ? descriptor.depthStencil
            : { ...descriptor.depthStencil }
          : null;
      const rawPrimitive =
        descriptor.primitive && typeof descriptor.primitive === 'object'
          ? isPlainObject(descriptor.primitive)
            ? descriptor.primitive
            : { ...descriptor.primitive }
          : null;
      const rawMultisample =
        descriptor.multisample && typeof descriptor.multisample === 'object'
          ? isPlainObject(descriptor.multisample)
            ? descriptor.multisample
            : { ...descriptor.multisample }
          : null;

      return sanitizePsoRecipe({
        kind: 'render',
        key: m.key,
        vsHash,
        psHash,
        vertexEntry: vert.entryPoint !== undefined ? vert.entryPoint : null,
        fragmentEntry: frag && frag.entryPoint !== undefined ? frag.entryPoint : null,
        targetFormats,
        blendStates,
        depthStencil: rawDepthStencil,
        primitive: rawPrimitive,
        multisample: rawMultisample,
        vertexBuffers: rawBuffers,
        layoutKey,
      });
    }

    return null;
  }

  function sanitizeErrorText(err) {
    const raw =
      typeof err === 'string'
        ? err
        : err && typeof err.message === 'string'
          ? err.message
          : 'prewarm_error';
    const compact = raw.replace(/[\r\n\t]+/g, ' ').trim();
    if (compact.length <= MAX_ERROR_LENGTH) {
      return compact || 'prewarm_error';
    }
    return compact.slice(0, MAX_ERROR_LENGTH);
  }

  function validateManifestEnvelope(raw) {
    if (!isPlainObject(raw) || hasProtoPollutionKeys(raw)) {
      return { ok: false, error: 'manifest_must_be_plain_object' };
    }
    if (raw.version !== PSO_MANIFEST_VERSION) {
      return { ok: false, error: 'unsupported_manifest_version' };
    }
    if (raw.format !== undefined && raw.format !== PSO_MANIFEST_FORMAT) {
      return { ok: false, error: 'unsupported_manifest_format' };
    }
    if (!Array.isArray(raw.entries)) {
      return { ok: false, error: 'manifest_entries_must_be_array' };
    }
    return { ok: true, error: null };
  }

  function resolveDescriptorFromResolver(resolver, recipe, context) {
    if (typeof resolver === 'function') {
      return resolver(recipe, context);
    }
    if (resolver && typeof resolver === 'object') {
      if (recipe.kind === 'render' && typeof resolver.resolveRender === 'function') {
        return resolver.resolveRender(recipe, context);
      }
      if (recipe.kind === 'compute' && typeof resolver.resolveCompute === 'function') {
        return resolver.resolveCompute(recipe, context);
      }
      if (typeof resolver.resolve === 'function') {
        return resolver.resolve(recipe, context);
      }
      if (typeof resolver.resolveDescriptor === 'function') {
        return resolver.resolveDescriptor(recipe, context);
      }
    }
    throw new TypeError(
      'PsoPrewarmer.prewarm requires a resolver function or { resolve / resolveRender / resolveCompute } object'
    );
  }

  function unwrapResolvedDescriptor(resolved) {
    if (!resolved || typeof resolved !== 'object') {
      return null;
    }
    if (resolved.descriptor && typeof resolved.descriptor === 'object') {
      return {
        descriptor: resolved.descriptor,
        keyHint: resolved.keyHint,
        options: resolved.options,
      };
    }
    return {
      descriptor: resolved,
      keyHint: undefined,
      options: undefined,
    };
  }

  /**
   * Standalone sanitized PSO recipe manifest manager and bounded-concurrency async prewarmer.
   */
  class PsoPrewarmer {
    /**
     * @param {{
     *   device?: GPUDevice | null,
     *   maxEntries?: number,
     *   maxManifestEntries?: number,
     *   maxConcurrency?: number,
     *   concurrency?: number,
     *   storageAdapter?: { load?: () => Promise<any>, save?: (manifest: object) => Promise<void> } | null,
     *   isCached?: (key: string, kind: 'render' | 'compute', recipe: object) => boolean,
     *   onCompiled?: (recipe: object, pipeline: any, info: object) => void,
     *   compile?: (kind: 'render' | 'compute', descriptor: object, recipe: object, info: object) => Promise<any>,
     *   now?: () => number,
     * }} [options]
     */
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._device = opts.device && typeof opts.device === 'object' ? opts.device : null;

      const rawMaxEntries =
        opts.maxEntries !== undefined
          ? opts.maxEntries
          : opts.maxManifestEntries !== undefined
            ? opts.maxManifestEntries
            : DEFAULT_MAX_MANIFEST_ENTRIES;
      this._maxEntries = validatePositiveInt(rawMaxEntries, 'maxEntries');

      const rawMaxConcurrency =
        opts.maxConcurrency !== undefined
          ? opts.maxConcurrency
          : opts.concurrency !== undefined
            ? opts.concurrency
            : DEFAULT_MAX_CONCURRENCY;
      this._maxConcurrency = validatePositiveInt(
        rawMaxConcurrency,
        'maxConcurrency',
        MAX_CONCURRENCY_LIMIT
      );

      if (
        opts.storageAdapter !== undefined &&
        opts.storageAdapter !== null &&
        typeof opts.storageAdapter !== 'object'
      ) {
        throw new TypeError('storageAdapter must be an object when provided');
      }
      this._storageAdapter = opts.storageAdapter || null;

      this._isCached = typeof opts.isCached === 'function' ? opts.isCached : null;
      this._onCompiled = typeof opts.onCompiled === 'function' ? opts.onCompiled : null;
      this._compile = typeof opts.compile === 'function' ? opts.compile : null;
      this._isIdle = typeof opts.isIdle === 'function' ? opts.isIdle : null;
      this._yieldRetryMs =
        typeof opts.yieldRetryMs === 'number' &&
        Number.isFinite(opts.yieldRetryMs) &&
        opts.yieldRetryMs >= 1
          ? Math.floor(opts.yieldRetryMs)
          : 16;
      this._setTimeout =
        typeof opts.setTimeout === 'function'
          ? opts.setTimeout
          : typeof setTimeout === 'function'
            ? setTimeout
            : null;
      this._clearTimeout =
        typeof opts.clearTimeout === 'function'
          ? opts.clearTimeout
          : typeof clearTimeout === 'function'
            ? clearTimeout
            : null;
      this._now = typeof opts.now === 'function' ? opts.now : defaultNow;

      const rawMaxQueue =
        opts.maxQueueSize !== undefined
          ? opts.maxQueueSize
          : opts.maxQueuedCompiles !== undefined
            ? opts.maxQueuedCompiles
            : Math.max(DEFAULT_MAX_MANIFEST_ENTRIES, this._maxEntries);
      this._maxQueueSize = validatePositiveInt(rawMaxQueue, 'maxQueueSize');
      this._hasExplicitMaxQueueSize =
        opts.maxQueueSize !== undefined || opts.maxQueuedCompiles !== undefined;
      this._rejectOnQueueFull =
        typeof opts.rejectOnQueueFull === 'boolean'
          ? opts.rejectOnQueueFull
          : this._hasExplicitMaxQueueSize;

      // key -> { recipe, useCount, lastSeq }
      this._manifest = new Map();
      this._manifestMruKey = undefined;
      this._seq = 0;

      // Standalone compiled cache (bounded LRU) used when caller does not supply an external `isCached` hook.
      const rawMaxCompiled =
        opts.maxCompiledEntries !== undefined ? opts.maxCompiledEntries : this._maxEntries;
      this._maxCompiledEntries = validatePositiveInt(rawMaxCompiled, 'maxCompiledEntries');
      this._compiledCache = new Map();
      this._compiledCacheMruKey = undefined;

      // Bounded-concurrency & epoch cancellation state.
      this._epoch = 0;
      this._destroyed = false;
      this._cancelListeners = new Set();
      this._activeCompiles = 0;
      this._peakActiveCompiles = 0;
      this._slotWaiters = [];
      this._slotWaiterHead = 0;
      this._queuedWaitersCount = 0;
      this._yieldTimers = new Set();
      this._inFlight = new Map();
      this._pendingByKey = new Map();

      this._stats = {
        recorded: 0,
        prewarmAttempted: 0,
        prewarmSucceeded: 0,
        prewarmSkippedCached: 0,
        prewarmFailed: 0,
        prewarmCancelled: 0,
        prewarmDeduped: 0,
        evictions: 0,
      };
      this._lostDeviceHandled = null;
      this._attachDeviceLost(this._device);
    }

    _attachDeviceLost(device) {
      if (!device || !device.lost || typeof device.lost.then !== 'function') {
        return;
      }
      const onLost = () => {
        const epochWhenLost = this._epoch;
        // Defer by one microtask so an owning WebGpuPipelineCache's own device.lost
        // handler (which calls prewarmer.cancelAll()) runs first without double-bumping
        // the epoch, while standalone PsoPrewarmer instances still auto-cancel cleanly.
        Promise.resolve().then(() => {
          if (
            !this._destroyed &&
            this._device === device &&
            this._lostDeviceHandled !== device &&
            this._epoch === epochWhenLost
          ) {
            this._lostDeviceHandled = device;
            this.cancelAll();
          }
        });
      };
      device.lost.then(onLost, onLost);
    }

    _recordSanitized(sanitized, returnClone) {
      this._seq += 1;
      const existing = this._manifest.get(sanitized.key);
      if (existing !== undefined) {
        existing.recipe = sanitized;
        existing.useCount += 1;
        existing.lastSeq = this._seq;
        if (this._manifestMruKey !== sanitized.key) {
          this._manifest.delete(sanitized.key);
          this._manifest.set(sanitized.key, existing);
          this._manifestMruKey = sanitized.key;
        }
        this._stats.recorded += 1;
        return returnClone ? cloneSanitizedRecipe(sanitized) : sanitized;
      }

      if (this._manifest.size >= this._maxEntries) {
        this._evictOneManifestEntry();
      }

      this._manifest.set(sanitized.key, {
        recipe: sanitized,
        useCount: 1,
        lastSeq: this._seq,
      });
      this._manifestMruKey = sanitized.key;
      this._stats.recorded += 1;
      return returnClone ? cloneSanitizedRecipe(sanitized) : sanitized;
    }

    /**
     * Record a sanitized PSO recipe into the bounded manifest (LRU/frequency prioritized).
     * Returns the cloned sanitized recipe, or `null` if the input failed strict sanitization.
     *
     * @param {object} recipeInput
     * @returns {object | null}
     */
    record(recipeInput) {
      const sanitized = sanitizePsoRecipe(recipeInput);
      if (!sanitized) {
        return null;
      }
      return this._recordSanitized(sanitized, true);
    }

    /**
     * Extract and record a sanitized PSO recipe from a WebGPU render or compute descriptor.
     * Returns `null` when required shader hashes are absent (e.g. opaque-only session modules).
     *
     * @param {'render' | 'compute'} kind
     * @param {object} descriptor
     * @param {object} [meta]
     * @returns {object | null}
     */
    recordFromDescriptor(kind, descriptor, meta) {
      const sanitized = buildSanitizedRecipeFromDescriptor(kind, descriptor, meta);
      if (!sanitized) {
        return null;
      }
      return this._recordSanitized(sanitized, true);
    }

    /**
     * Extract and record a sanitized PSO recipe without allocating a return clone (used by
     * pipeline_cache.js on compile-miss paths that discard the return value).
     *
     * @param {'render' | 'compute'} kind
     * @param {object} descriptor
     * @param {object} [meta]
     * @returns {boolean}
     */
    recordFromDescriptorSilent(kind, descriptor, meta) {
      const sanitized = buildSanitizedRecipeFromDescriptor(kind, descriptor, meta);
      if (!sanitized) {
        return false;
      }
      this._recordSanitized(sanitized, false);
      return true;
    }

    _evictOneManifestEntry() {
      let victimKey = null;
      let victimUseCount = Infinity;
      let victimSeq = Infinity;
      for (const [k, rec] of this._manifest.entries()) {
        if (
          rec.useCount < victimUseCount ||
          (rec.useCount === victimUseCount && rec.lastSeq < victimSeq)
        ) {
          victimKey = k;
          victimUseCount = rec.useCount;
          victimSeq = rec.lastSeq;
          if (victimUseCount === 1) {
            // Map iteration is LRU-ordered; first entry with useCount === 1 is oldest lowest-frequency.
            break;
          }
        }
      }
      if (victimKey !== null) {
        this._manifest.delete(victimKey);
        if (this._manifestMruKey === victimKey) {
          this._manifestMruKey = undefined;
        }
        this._stats.evictions += 1;
      }
    }

    hasRecipe(key) {
      return typeof key === 'string' && this._manifest.has(key);
    }

    getRecipe(key) {
      const rec = typeof key === 'string' ? this._manifest.get(key) : undefined;
      return rec ? cloneSanitizedRecipe(rec.recipe) : null;
    }

    deleteRecipe(key) {
      if (typeof key !== 'string') return false;
      const deleted = this._manifest.delete(key);
      if (deleted && this._manifestMruKey === key) {
        this._manifestMruKey = undefined;
      }
      return deleted;
    }

    clearManifest() {
      this._manifest.clear();
      this._manifestMruKey = undefined;
    }

    getManifestSize() {
      return this._manifest.size;
    }

    hasCompiled(key) {
      return typeof key === 'string' && this._compiledCache.has(key);
    }

    getCompiledPipeline(key) {
      if (typeof key !== 'string') {
        return null;
      }
      const pipeline = this._compiledCache.get(key);
      if (pipeline === undefined) {
        return null;
      }
      if (this._compiledCache.size > 1 && this._compiledCacheMruKey !== key) {
        this._compiledCache.delete(key);
        this._compiledCache.set(key, pipeline);
        this._compiledCacheMruKey = key;
      }
      return pipeline;
    }

    _setCompiledPipeline(key, pipeline) {
      if (this._compiledCache.has(key)) {
        this._compiledCache.delete(key);
      }
      this._compiledCache.set(key, pipeline);
      this._compiledCacheMruKey = key;
      while (this._compiledCache.size > this._maxCompiledEntries) {
        const oldestKey = this._compiledCache.keys().next().value;
        this._compiledCache.delete(oldestKey);
        if (this._compiledCacheMruKey === oldestKey) {
          this._compiledCacheMruKey = undefined;
        }
      }
    }

    /**
     * Export the sanitized PSO recipe manifest in deterministic canonical order (sorted by `key`).
     * Guaranteed free of WGSL source text, game bytes, or non-JSON values.
     */
    exportManifest() {
      const keys = Array.from(this._manifest.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      const entries = new Array(keys.length);
      for (let i = 0; i < keys.length; i += 1) {
        entries[i] = cloneSanitizedRecipe(this._manifest.get(keys[i]).recipe);
      }
      return {
        version: PSO_MANIFEST_VERSION,
        format: PSO_MANIFEST_FORMAT,
        count: entries.length,
        entries,
      };
    }

    /**
     * Import and strictly validate a serialized PSO manifest (JSON string or object).
     * Corrupt or malformed envelopes are rejected cleanly without corrupting existing state.
     *
     * @param {string | object} jsonOrObj
     * @param {{ replace?: boolean, throwOnError?: boolean }} [options]
     */
    importManifest(jsonOrObj, options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      let parsed = jsonOrObj;
      if (typeof jsonOrObj === 'string') {
        try {
          parsed = JSON.parse(jsonOrObj);
        } catch (_err) {
          const failure = {
            ok: false,
            imported: 0,
            rejected: 0,
            error: 'invalid_manifest_json',
            manifestSize: this._manifest.size,
          };
          if (opts.throwOnError) {
            throw new SyntaxError('Invalid PSO manifest JSON');
          }
          return failure;
        }
      }

      const envCheck = validateManifestEnvelope(parsed);
      if (!envCheck.ok) {
        const failure = {
          ok: false,
          imported: 0,
          rejected: 0,
          error: envCheck.error,
          manifestSize: this._manifest.size,
        };
        if (opts.throwOnError) {
          throw new TypeError(`Invalid PSO manifest: ${envCheck.error}`);
        }
        return failure;
      }

      const validRecipes = [];
      let rejected = 0;
      for (let i = 0; i < parsed.entries.length; i += 1) {
        const sanitized = sanitizePsoRecipe(parsed.entries[i]);
        if (sanitized) {
          validRecipes.push(sanitized);
        } else {
          rejected += 1;
        }
      }

      if (opts.replace === true) {
        this._manifest.clear();
        this._manifestMruKey = undefined;
      }

      let imported = 0;
      for (let i = 0; i < validRecipes.length; i += 1) {
        if (this._recordSanitized(validRecipes[i], false) !== null) {
          imported += 1;
        }
      }

      return {
        ok: true,
        imported,
        rejected,
        error: null,
        manifestSize: this._manifest.size,
      };
    }

    setStorageAdapter(adapter) {
      if (adapter !== null && adapter !== undefined && typeof adapter !== 'object') {
        throw new TypeError('storageAdapter must be an object or null');
      }
      this._storageAdapter = adapter || null;
    }

    async loadFromStorage(options = {}) {
      const adapter = this._storageAdapter;
      if (!adapter || typeof adapter.load !== 'function') {
        return {
          ok: false,
          loaded: false,
          imported: 0,
          rejected: 0,
          error: 'no_storage_adapter',
          manifestSize: this._manifest.size,
        };
      }
      let raw;
      try {
        raw = await adapter.load();
      } catch (err) {
        return {
          ok: false,
          loaded: false,
          imported: 0,
          rejected: 0,
          error: sanitizeErrorText(err),
          manifestSize: this._manifest.size,
        };
      }
      if (this._destroyed || raw === null || raw === undefined || raw === '') {
        return {
          ok: !this._destroyed,
          loaded: false,
          imported: 0,
          rejected: 0,
          error: this._destroyed ? 'prewarmer_destroyed' : null,
          manifestSize: this._manifest.size,
        };
      }
      const res = this.importManifest(raw, options);
      return {
        ...res,
        loaded: res.ok,
      };
    }

    async saveToStorage() {
      const adapter = this._storageAdapter;
      if (!adapter || typeof adapter.save !== 'function') {
        return {
          ok: false,
          saved: false,
          count: 0,
          error: 'no_storage_adapter',
        };
      }
      const manifest = this.exportManifest();
      try {
        await adapter.save(manifest);
        return {
          ok: true,
          saved: true,
          count: manifest.count,
          error: null,
        };
      } catch (err) {
        return {
          ok: false,
          saved: false,
          count: 0,
          error: sanitizeErrorText(err),
        };
      }
    }

    _raceWithCancel(promise, runEpoch) {
      if (this._destroyed || this._epoch !== runEpoch) {
        Promise.resolve(promise).then(
          () => {},
          () => {}
        );
        return Promise.resolve({ __cancelled: true });
      }
      return new Promise((resolve, reject) => {
        let settled = false;
        const onCancel = () => {
          if (settled) return;
          settled = true;
          this._cancelListeners.delete(onCancel);
          resolve({ __cancelled: true });
        };
        this._cancelListeners.add(onCancel);
        Promise.resolve(promise).then(
          (val) => {
            if (settled) return;
            settled = true;
            this._cancelListeners.delete(onCancel);
            resolve(val);
          },
          (err) => {
            if (settled) return;
            settled = true;
            this._cancelListeners.delete(onCancel);
            reject(err);
          }
        );
      });
    }

    /**
     * Bump the cancellation epoch, clear in-flight tracking and standalone compiled cache,
     * and wake any queued concurrency waiters so stale work from old devices is discarded
     * and can never poison the new epoch's cache.
     *
     * @returns {number} New epoch counter
     */
    cancelAll() {
      this._epoch += 1;
      this._activeCompiles = 0;
      this._inFlight.clear();
      this._pendingByKey.clear();
      this._compiledCache.clear();
      this._compiledCacheMruKey = undefined;

      if (this._cancelListeners.size > 0) {
        const listeners = Array.from(this._cancelListeners);
        this._cancelListeners.clear();
        for (let i = 0; i < listeners.length; i += 1) {
          try {
            listeners[i]();
          } catch (_err) {
            // Isolate cancel listener errors.
          }
        }
      }
      if (this._yieldTimers.size > 0) {
        const pendingYields = Array.from(this._yieldTimers);
        this._yieldTimers.clear();
        for (let i = 0; i < pendingYields.length; i += 1) {
          const entry = pendingYields[i];
          if (entry.timer !== null && this._clearTimeout) {
            try {
              this._clearTimeout(entry.timer);
            } catch (_err) {
              // Ignore clearTimeout errors on teardown.
            }
            entry.timer = null;
          }
          if (typeof entry.resolve === 'function') {
            entry.resolve(false);
          }
        }
      }
      const len = this._slotWaiters.length;
      this._queuedWaitersCount = 0;
      if (this._slotWaiterHead < len) {
        const start = this._slotWaiterHead;
        const waiters = this._slotWaiters.slice(start);
        this._slotWaiters.length = 0;
        this._slotWaiterHead = 0;
        for (let i = 0; i < waiters.length; i += 1) {
          if (waiters[i]) {
            waiters[i].resolve('cancelled');
          }
        }
      } else if (len > 0) {
        this._slotWaiters.length = 0;
        this._slotWaiterHead = 0;
      }
      return this._epoch;
    }

    onDeviceLost() {
      if (
        this._device &&
        this._lostDeviceHandled === this._device &&
        this._inFlight.size === 0 &&
        this._pendingByKey.size === 0 &&
        this._yieldTimers.size === 0 &&
        this._compiledCache.size === 0
      ) {
        return this._epoch;
      }
      if (this._device) {
        this._lostDeviceHandled = this._device;
      }
      return this.cancelAll();
    }

    /**
     * Cancel in-flight compilations, clear the compiled pipeline cache, and optionally clear
     * the recorded manifest and telemetry counters.
     *
     * @param {{ clearManifest?: boolean, resetStats?: boolean }} [options]
     * @returns {number} New epoch counter
     */
    reset(options = {}) {
      const epoch = this.cancelAll();
      if (options && options.clearManifest === true) {
        this._manifest.clear();
        this._manifestMruKey = undefined;
      }
      if (options && options.resetStats === true) {
        this.resetStats();
      }
      return epoch;
    }

    /**
     * Tear down all prewarmer state: cancel in-flight compiles, clear compiled & manifest caches,
     * and release device/storage references. Safe to call multiple times.
     *
     * @param {{ resetStats?: boolean }} [options]
     * @returns {number} New epoch counter
     */
    destroy(options = {}) {
      this._destroyed = true;
      const epoch = this.cancelAll();
      this._manifest.clear();
      this._manifestMruKey = undefined;
      this._device = null;
      this._lostDeviceHandled = null;
      this._storageAdapter = null;
      this._isCached = null;
      this._onCompiled = null;
      this._compile = null;
      this._isIdle = null;
      if (options && options.resetStats === true) {
        this.resetStats();
      }
      return epoch;
    }

    setDevice(device, options = {}) {
      if (device !== null && device !== undefined && typeof device !== 'object') {
        throw new TypeError('setDevice requires a valid GPUDevice object or null');
      }
      const nextDevice = device || null;
      if (this._device !== nextDevice) {
        this._lostDeviceHandled = null;
      }
      this._device = nextDevice;
      if (!options || options.cancel !== false) {
        this.cancelAll();
      }
      this._attachDeviceLost(this._device);
      return this._epoch;
    }

    _waitForIdle(runEpoch, isIdleFn, yieldRetryMs) {
      if (typeof isIdleFn !== 'function') {
        return Promise.resolve(true);
      }
      const checkIdle = () => {
        try {
          return Boolean(isIdleFn());
        } catch (_err) {
          return false;
        }
      };
      if (this._destroyed || this._epoch !== runEpoch) {
        return Promise.resolve(false);
      }
      if (checkIdle()) {
        return Promise.resolve(true);
      }
      if (!this._setTimeout) {
        return Promise.resolve(false);
      }
      return new Promise((resolve) => {
        const entry = { timer: null, resolve };
        const schedule = () => {
          if (this._destroyed || this._epoch !== runEpoch) {
            this._yieldTimers.delete(entry);
            resolve(false);
            return;
          }
          if (checkIdle()) {
            this._yieldTimers.delete(entry);
            resolve(true);
            return;
          }
          // Do NOT call .unref() on yield timers: they directly back awaited prewarm() promises
          // and are deterministically cleared on cancelAll()/onDeviceLost()/destroy().
          entry.timer = this._setTimeout(() => {
            entry.timer = null;
            schedule();
          }, yieldRetryMs);
        };
        this._yieldTimers.add(entry);
        schedule();
      });
    }

    _acquireSlot(runEpoch, maxConcurrency, maxQueueSize = this._maxQueueSize) {
      if (this._destroyed || this._epoch !== runEpoch) {
        return Promise.resolve('cancelled');
      }
      if (this._activeCompiles < maxConcurrency) {
        this._activeCompiles += 1;
        if (this._activeCompiles > this._peakActiveCompiles) {
          this._peakActiveCompiles = this._activeCompiles;
        }
        return Promise.resolve('acquired');
      }
      if (this._queuedWaitersCount >= maxQueueSize) {
        return Promise.resolve('queue_full');
      }
      this._queuedWaitersCount += 1;
      return new Promise((resolve) => {
        this._slotWaiters.push({ runEpoch, maxConcurrency, resolve });
      });
    }

    _releaseSlot(runEpoch) {
      if (runEpoch !== this._epoch) {
        return;
      }
      if (this._activeCompiles > 0) {
        this._activeCompiles -= 1;
      }
      const waiters = this._slotWaiters;
      let len = waiters.length;
      let i = this._slotWaiterHead;
      while (i < len) {
        const next = waiters[i];
        if (!next) {
          if (i === this._slotWaiterHead) {
            this._slotWaiterHead += 1;
          }
          i += 1;
          continue;
        }
        if (next.runEpoch !== this._epoch) {
          waiters[i] = undefined;
          if (this._queuedWaitersCount > 0) this._queuedWaitersCount -= 1;
          if (i === this._slotWaiterHead) {
            this._slotWaiterHead += 1;
          }
          next.resolve('cancelled');
          i += 1;
          continue;
        }
        if (this._activeCompiles < next.maxConcurrency) {
          waiters[i] = undefined;
          if (this._queuedWaitersCount > 0) this._queuedWaitersCount -= 1;
          if (i === this._slotWaiterHead) {
            this._slotWaiterHead += 1;
          }
          this._activeCompiles += 1;
          if (this._activeCompiles > this._peakActiveCompiles) {
            this._peakActiveCompiles = this._activeCompiles;
          }
          next.resolve('acquired');
          i += 1;
          continue;
        }
        // Only break early if the waiter's cap is at the global maximum (no later waiter can fit).
        if (this._activeCompiles >= MAX_CONCURRENCY_LIMIT) {
          break;
        }
        i += 1;
      }
      while (this._slotWaiterHead < waiters.length && !waiters[this._slotWaiterHead]) {
        this._slotWaiterHead += 1;
      }
      if (this._slotWaiterHead >= waiters.length) {
        waiters.length = 0;
        this._slotWaiterHead = 0;
      } else if (this._slotWaiterHead >= 64 && this._slotWaiterHead * 2 >= waiters.length) {
        const compacted = [];
        for (let j = this._slotWaiterHead; j < waiters.length; j += 1) {
          if (waiters[j]) {
            compacted.push(waiters[j]);
          }
        }
        this._slotWaiters = compacted;
        this._slotWaiterHead = 0;
      }
    }

    _getPrioritizedManifestRecipes() {
      const records = Array.from(this._manifest.values());
      records.sort((a, b) => {
        if (b.useCount !== a.useCount) return b.useCount - a.useCount;
        if (b.lastSeq !== a.lastSeq) return b.lastSeq - a.lastSeq;
        return a.recipe.key < b.recipe.key ? -1 : a.recipe.key > b.recipe.key ? 1 : 0;
      });
      const out = new Array(records.length);
      for (let i = 0; i < records.length; i += 1) {
        out[i] = records[i].recipe;
      }
      return out;
    }

    _normalizePrewarmInput(recipesOrManifest) {
      if (recipesOrManifest === undefined || recipesOrManifest === null) {
        return { ok: true, items: this._getPrioritizedManifestRecipes(), preSanitized: true, error: null };
      }
      let input = recipesOrManifest;
      if (typeof input === 'string') {
        try {
          input = JSON.parse(input);
        } catch (_err) {
          return { ok: false, items: [], preSanitized: false, error: 'invalid_manifest_json' };
        }
      }
      if (Array.isArray(input)) {
        return { ok: true, items: input, preSanitized: false, error: null };
      }
      if (isPlainObject(input) && Object.prototype.hasOwnProperty.call(input, 'entries')) {
        const envCheck = validateManifestEnvelope(input);
        if (!envCheck.ok) {
          return { ok: false, items: [], preSanitized: false, error: envCheck.error };
        }
        return { ok: true, items: input.entries, preSanitized: false, error: null };
      }
      if (input && typeof input[Symbol.iterator] === 'function') {
        return { ok: true, items: Array.from(input), preSanitized: false, error: null };
      }
      return { ok: false, items: [], preSanitized: false, error: 'invalid_prewarm_input' };
    }

    /**
     * Concurrently precompile sanitized PSO recipes up to `maxConcurrency`, deduplicating
     * in-flight keys, skipping already-cached pipelines, isolating per-recipe errors, and
     * cleanly discarding results from stale epochs on device-lost/rebind.
     *
     * @param {object | Array<object> | string | null | undefined} recipesOrManifest
     * @param {Function | object} resolver
     * @param {{
     *   maxConcurrency?: number,
     *   concurrency?: number,
     *   device?: GPUDevice,
     *   isCached?: (key: string, kind: 'render' | 'compute', recipe: object) => boolean,
     *   onCompiled?: (recipe: object, pipeline: any, info: object) => void,
     *   compile?: (kind: 'render' | 'compute', descriptor: object, recipe: object, info: object) => Promise<any>,
     * }} [options]
     */
    async prewarm(recipesOrManifest, resolver, options = {}) {
      if (
        typeof resolver !== 'function' &&
        (!resolver ||
          typeof resolver !== 'object' ||
          (typeof resolver.resolve !== 'function' &&
            typeof resolver.resolveRender !== 'function' &&
            typeof resolver.resolveCompute !== 'function' &&
            typeof resolver.resolveDescriptor !== 'function'))
      ) {
        throw new TypeError(
          'PsoPrewarmer.prewarm requires a resolver function or resolver object'
        );
      }

      const opts = options && typeof options === 'object' ? options : {};
      const maxConcurrency = validatePositiveInt(
        opts.maxConcurrency !== undefined
          ? opts.maxConcurrency
          : opts.concurrency !== undefined
            ? opts.concurrency
            : this._maxConcurrency,
        'maxConcurrency',
        MAX_CONCURRENCY_LIMIT
      );
      const device = opts.device && typeof opts.device === 'object' ? opts.device : this._device;
      const customIsCached = typeof opts.isCached === 'function' ? opts.isCached : this._isCached;
      const customOnCompiled =
        typeof opts.onCompiled === 'function' ? opts.onCompiled : this._onCompiled;
      const customCompile = typeof opts.compile === 'function' ? opts.compile : this._compile;
      const isIdleFn = typeof opts.isIdle === 'function' ? opts.isIdle : this._isIdle;
      const yieldRetryMs =
        typeof opts.yieldRetryMs === 'number' &&
        Number.isFinite(opts.yieldRetryMs) &&
        opts.yieldRetryMs >= 1
          ? Math.floor(opts.yieldRetryMs)
          : this._yieldRetryMs;
      const maxQueueSize =
        opts.maxQueueSize !== undefined
          ? validatePositiveInt(opts.maxQueueSize, 'maxQueueSize')
          : opts.maxQueuedCompiles !== undefined
            ? validatePositiveInt(opts.maxQueuedCompiles, 'maxQueuedCompiles')
            : this._maxQueueSize;
      const callExplicitQueue =
        opts.maxQueueSize !== undefined || opts.maxQueuedCompiles !== undefined;
      const rejectOnQueueFull =
        typeof opts.rejectOnQueueFull === 'boolean'
          ? opts.rejectOnQueueFull
          : callExplicitQueue || this._rejectOnQueueFull;

      const runEpoch = this._epoch;
      if (this._destroyed) {
        return {
          ok: false,
          error: 'prewarmer_destroyed',
          epoch: runEpoch,
          cancelled: true,
          total: 0,
          attempted: 0,
          succeeded: 0,
          skippedCached: 0,
          deduped: 0,
          failed: 0,
          cancelledCount: 0,
          results: [],
        };
      }

      const isCachedFn = (key, kind, recipe) => {
        if (customIsCached) {
          try {
            return Boolean(customIsCached(key, kind, recipe));
          } catch (_err) {
            return false;
          }
        }
        return this._compiledCache.has(key);
      };

      const parsed = this._normalizePrewarmInput(recipesOrManifest);

      if (!parsed.ok) {
        return {
          ok: false,
          error: parsed.error,
          epoch: runEpoch,
          cancelled: false,
          total: 0,
          attempted: 0,
          succeeded: 0,
          skippedCached: 0,
          deduped: 0,
          failed: 0,
          cancelledCount: 0,
          results: [],
        };
      }

      const rawItems = parsed.items;
      const results = new Array(rawItems.length);
      let attempted = 0;
      let succeeded = 0;
      let skippedCached = 0;
      let deduped = 0;
      let failed = 0;
      let cancelledCount = 0;

      const runSingleRecipe = async (recipe, inflightKey, pendingEntry) => {
        if (this._destroyed || this._epoch !== runEpoch) {
          if (this._pendingByKey.get(inflightKey) === pendingEntry) {
            this._pendingByKey.delete(inflightKey);
          }
          this._stats.prewarmCancelled += 1;
          return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
        }

        while (true) {
          if (isIdleFn) {
            const idleOk = await this._waitForIdle(runEpoch, isIdleFn, yieldRetryMs);
            if (!idleOk || this._destroyed || this._epoch !== runEpoch) {
              if (this._pendingByKey.get(inflightKey) === pendingEntry) {
                this._pendingByKey.delete(inflightKey);
              }
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
          }

          const slotStatus = await this._acquireSlot(runEpoch, maxConcurrency, maxQueueSize);
          if (slotStatus === 'queue_full') {
            if (this._pendingByKey.get(inflightKey) === pendingEntry) {
              this._pendingByKey.delete(inflightKey);
            }
            this._stats.prewarmFailed += 1;
            return { key: recipe.key, kind: recipe.kind, status: 'failed', error: 'prewarm_queue_full' };
          }
          if (slotStatus !== 'acquired' || this._destroyed || this._epoch !== runEpoch) {
            if (this._pendingByKey.get(inflightKey) === pendingEntry) {
              this._pendingByKey.delete(inflightKey);
            }
            this._stats.prewarmCancelled += 1;
            return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
          }

          // Re-check isIdle() once after acquiring the slot; if preempted by an urgent draw,
          // release the slot and wait for idle again so prewarm never holds slots while busy.
          if (isIdleFn) {
            let idleAfterAcquire = true;
            try {
              idleAfterAcquire = Boolean(isIdleFn());
            } catch (_err) {
              idleAfterAcquire = false;
            }
            if (!idleAfterAcquire) {
              this._releaseSlot(runEpoch);
              continue;
            }
          }
          break;
        }

        const inFlightEntry = { epoch: runEpoch, key: recipe.key, kind: recipe.kind };
        this._inFlight.set(inflightKey, inFlightEntry);

        try {
          if (isCachedFn(recipe.key, recipe.kind, recipe)) {
            this._stats.prewarmSkippedCached += 1;
            return { key: recipe.key, kind: recipe.kind, status: 'cached' };
          }

          let rawResolved;
          try {
            const resolvePromise = Promise.resolve().then(() =>
              resolveDescriptorFromResolver(resolver, cloneSanitizedRecipe(recipe), {
                epoch: runEpoch,
                key: recipe.key,
                kind: recipe.kind,
              })
            );
            const racedResolve = await this._raceWithCancel(resolvePromise, runEpoch);
            if (
              (racedResolve && racedResolve.__cancelled === true) ||
              this._epoch !== runEpoch
            ) {
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
            rawResolved = racedResolve;
          } catch (err) {
            if (this._epoch !== runEpoch) {
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
            this._stats.prewarmFailed += 1;
            return {
              key: recipe.key,
              kind: recipe.kind,
              status: 'failed',
              error: sanitizeErrorText(err),
            };
          }

          const unwrapped = unwrapResolvedDescriptor(rawResolved);
          if (!unwrapped) {
            this._stats.prewarmFailed += 1;
            return {
              key: recipe.key,
              kind: recipe.kind,
              status: 'failed',
              error: 'resolver_returned_empty_descriptor',
            };
          }

          // Re-check active-draw idle gating right before GPU pipeline compilation so
          // an async resolver fetch cannot launch a prewarm compile mid-frame.
          if (isIdleFn) {
            let idleBeforeCompile = true;
            try {
              idleBeforeCompile = Boolean(isIdleFn());
            } catch (_err) {
              idleBeforeCompile = false;
            }
            if (!idleBeforeCompile) {
              const idleOk = await this._waitForIdle(runEpoch, isIdleFn, yieldRetryMs);
              if (!idleOk || this._destroyed || this._epoch !== runEpoch) {
                this._stats.prewarmCancelled += 1;
                return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
              }
              if (isCachedFn(recipe.key, recipe.kind, recipe)) {
                this._stats.prewarmSkippedCached += 1;
                return { key: recipe.key, kind: recipe.kind, status: 'cached' };
              }
            }
          }

          const t0 = this._now();
          let compilePromise;
          try {
            if (customCompile) {
              compilePromise = Promise.resolve(
                customCompile(recipe.kind, unwrapped.descriptor, cloneSanitizedRecipe(recipe), {
                  epoch: runEpoch,
                  keyHint: unwrapped.keyHint,
                  options: unwrapped.options,
                })
              );
            } else {
              if (!device || typeof device !== 'object') {
                throw new TypeError('No GPUDevice available for PsoPrewarmer compilation');
              }
              if (recipe.kind === 'render') {
                if (typeof device.createRenderPipelineAsync === 'function') {
                  compilePromise = Promise.resolve(
                    device.createRenderPipelineAsync(unwrapped.descriptor)
                  );
                } else if (typeof device.createRenderPipeline === 'function') {
                  compilePromise = Promise.resolve(
                    device.createRenderPipeline(unwrapped.descriptor)
                  );
                } else {
                  throw new TypeError(
                    'device must provide createRenderPipelineAsync or createRenderPipeline'
                  );
                }
              } else {
                if (typeof device.createComputePipelineAsync === 'function') {
                  compilePromise = Promise.resolve(
                    device.createComputePipelineAsync(unwrapped.descriptor)
                  );
                } else if (typeof device.createComputePipeline === 'function') {
                  compilePromise = Promise.resolve(
                    device.createComputePipeline(unwrapped.descriptor)
                  );
                } else {
                  throw new TypeError(
                    'device must provide createComputePipelineAsync or createComputePipeline'
                  );
                }
              }
            }
          } catch (syncErr) {
            if (this._epoch !== runEpoch) {
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
            this._stats.prewarmFailed += 1;
            return {
              key: recipe.key,
              kind: recipe.kind,
              status: 'failed',
              error: sanitizeErrorText(syncErr),
            };
          }

          let pipeline;
          try {
            const raced = await this._raceWithCancel(compilePromise, runEpoch);
            if ((raced && raced.__cancelled === true) || this._epoch !== runEpoch) {
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
            pipeline = raced;
          } catch (err) {
            if (this._epoch !== runEpoch) {
              this._stats.prewarmCancelled += 1;
              return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
            }
            this._stats.prewarmFailed += 1;
            return {
              key: recipe.key,
              kind: recipe.kind,
              status: 'failed',
              error: sanitizeErrorText(err),
            };
          }

          // Final epoch guard before mutating any cache state!
          if (this._epoch !== runEpoch) {
            this._stats.prewarmCancelled += 1;
            return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
          }

          if (!pipeline) {
            this._stats.prewarmFailed += 1;
            return {
              key: recipe.key,
              kind: recipe.kind,
              status: 'failed',
              error: 'empty_pipeline_result',
            };
          }

          const compileMs = Math.max(0, this._now() - t0);
          if (!customIsCached) {
            this._setCompiledPipeline(recipe.key, pipeline);
          }
          if (customOnCompiled) {
            try {
              customOnCompiled(cloneSanitizedRecipe(recipe), pipeline, {
                key: recipe.key,
                kind: recipe.kind,
                epoch: runEpoch,
                compileMs,
              });
            } catch (_cbErr) {
              // Isolate telemetry/callback errors so batch completion is unaffected.
            }
          }

          this._stats.prewarmSucceeded += 1;
          return {
            key: recipe.key,
            kind: recipe.kind,
            status: 'compiled',
            pipeline,
            compileMs,
          };
        } finally {
          if (this._inFlight.get(inflightKey) === inFlightEntry) {
            this._inFlight.delete(inflightKey);
          }
          if (this._pendingByKey.get(inflightKey) === pendingEntry) {
            this._pendingByKey.delete(inflightKey);
          }
          this._releaseSlot(runEpoch);
        }
      };

      const tasks = [];
      const preSanitized = parsed.preSanitized === true;

      const recordOutcome = (idx, outcome) => {
        results[idx] = outcome;
        if (outcome.status === 'compiled') succeeded += 1;
        else if (outcome.status === 'cached') skippedCached += 1;
        else if (outcome.status === 'cancelled') cancelledCount += 1;
        else if (outcome.status === 'failed') failed += 1;
      };

      const coalescePending = (idx, sanitized, existingPending) => {
        deduped += 1;
        this._stats.prewarmDeduped += 1;
        tasks.push(
          existingPending.promise.then((outcome) => {
            if (this._epoch !== runEpoch || outcome.status === 'cancelled') {
              cancelledCount += 1;
              results[idx] = { key: sanitized.key, kind: sanitized.kind, status: 'cancelled' };
            } else if (outcome.status === 'failed') {
              failed += 1;
              results[idx] = { key: sanitized.key, kind: sanitized.kind, status: 'failed', error: outcome.error };
            } else {
              results[idx] = {
                key: sanitized.key,
                kind: sanitized.kind,
                status: 'deduped',
                ...(outcome.pipeline !== undefined ? { pipeline: outcome.pipeline } : {}),
              };
            }
          })
        );
      };

      const prepareItem = (idx) => {
        const sanitized = preSanitized ? rawItems[idx] : sanitizePsoRecipe(rawItems[idx]);
        if (!sanitized) {
          failed += 1;
          this._stats.prewarmFailed += 1;
          results[idx] = { key: null, kind: null, status: 'failed', error: 'invalid_recipe' };
          return null;
        }
        if (this._epoch !== runEpoch) {
          cancelledCount += 1;
          this._stats.prewarmCancelled += 1;
          results[idx] = { key: sanitized.key, kind: sanitized.kind, status: 'cancelled' };
          return null;
        }
        attempted += 1;
        this._stats.prewarmAttempted += 1;
        if (isCachedFn(sanitized.key, sanitized.kind, sanitized)) {
          skippedCached += 1;
          this._stats.prewarmSkippedCached += 1;
          results[idx] = { key: sanitized.key, kind: sanitized.kind, status: 'cached' };
          return null;
        }
        const inflightKey = sanitized.kind === 'compute' ? `c:${sanitized.key}` : `r:${sanitized.key}`;
        const existingPending = this._pendingByKey.get(inflightKey);
        if (existingPending && existingPending.epoch === runEpoch) {
          coalescePending(idx, sanitized, existingPending);
          return null;
        }
        return { sanitized, inflightKey };
      };

      const launchItem = (sanitized, inflightKey) => {
        const pendingEntry = { epoch: runEpoch, promise: null };
        const workPromise = runSingleRecipe(sanitized, inflightKey, pendingEntry).finally(() => {
          if (this._pendingByKey.get(inflightKey) === pendingEntry) {
            this._pendingByKey.delete(inflightKey);
          }
        });
        pendingEntry.promise = workPromise;
        this._pendingByKey.set(inflightKey, pendingEntry);
        return workPromise;
      };

      if (rejectOnQueueFull) {
        for (let i = 0; i < rawItems.length; i += 1) {
          const prepared = prepareItem(i);
          if (!prepared) continue;
          if (this._activeCompiles >= maxConcurrency && this._queuedWaitersCount >= maxQueueSize) {
            failed += 1;
            this._stats.prewarmFailed += 1;
            results[i] = {
              key: prepared.sanitized.key,
              kind: prepared.sanitized.kind,
              status: 'failed',
              error: 'prewarm_queue_full',
            };
            continue;
          }
          const idx = i;
          tasks.push(launchItem(prepared.sanitized, prepared.inflightKey).then((outcome) => recordOutcome(idx, outcome)));
        }
      } else {
        // Bounded worker-pool cursor: spawn at most maxConcurrency workers pulling rawItems[nextIndex++]
        // lazily so bursts > maxQueueSize never create a Promise storm or drop with 'prewarm_queue_full'.
        let nextIndex = 0;
        const workerCount = Math.min(maxConcurrency, rawItems.length);
        const workers = new Array(workerCount);
        for (let w = 0; w < workerCount; w += 1) {
          workers[w] = (async () => {
            while (nextIndex < rawItems.length) {
              const idx = nextIndex;
              nextIndex += 1;
              const prepared = prepareItem(idx);
              if (!prepared) continue;
              const outcome = await launchItem(prepared.sanitized, prepared.inflightKey);
              recordOutcome(idx, outcome);
            }
          })();
        }
        if (workers.length > 0) {
          await Promise.all(workers);
        }
      }

      if (tasks.length > 0) {
        await Promise.all(tasks);
      }

      return {
        ok: true,
        error: null,
        epoch: runEpoch,
        cancelled: this._epoch !== runEpoch,
        total: rawItems.length,
        attempted,
        succeeded,
        skippedCached,
        deduped,
        failed,
        cancelledCount,
        results,
      };
    }

    /**
     * Return sanitized telemetry counters.
     */
    getStats() {
      return {
        recorded: this._stats.recorded,
        manifestSize: this._manifest.size,
        compiledCacheSize: this._compiledCache.size,
        prewarmAttempted: this._stats.prewarmAttempted,
        prewarmSucceeded: this._stats.prewarmSucceeded,
        prewarmSkippedCached: this._stats.prewarmSkippedCached,
        prewarmFailed: this._stats.prewarmFailed,
        prewarmCancelled: this._stats.prewarmCancelled,
        prewarmDeduped: this._stats.prewarmDeduped,
        inFlight: this._inFlight.size,
        queued: this._queuedWaitersCount,
        peakActiveCompiles: this._peakActiveCompiles,
        epoch: this._epoch,
        evictions: this._stats.evictions,
      };
    }

    resetStats() {
      this._stats.recorded = 0;
      this._stats.prewarmAttempted = 0;
      this._stats.prewarmSucceeded = 0;
      this._stats.prewarmSkippedCached = 0;
      this._stats.prewarmFailed = 0;
      this._stats.prewarmCancelled = 0;
      this._stats.prewarmDeduped = 0;
      this._stats.evictions = 0;
      this._peakActiveCompiles = this._activeCompiles;
    }
  }

  const exportedApi = {
    PSO_MANIFEST_VERSION,
    PSO_MANIFEST_FORMAT,
    DEFAULT_MAX_MANIFEST_ENTRIES,
    DEFAULT_MAX_CONCURRENCY,
    MAX_CONCURRENCY_LIMIT,
    RECIPE_FIELD_ALLOWLIST,
    fnv1a64Hex,
    normalizeShaderHash,
    extractShaderHashFromModule,
    computeRecipeKey,
    sanitizePsoRecipe,
    buildSanitizedRecipeFromDescriptor,
    PsoPrewarmer,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PsoPrewarmer = exportedApi;
  } else if (root) {
    root.PlayGta6PsoPrewarmer = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
