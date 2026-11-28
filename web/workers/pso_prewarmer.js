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

  function fnv1a64Hex(str) {
    const state = { hi: FNV1A_64_INIT_HI, lo: FNV1A_64_INIT_LO };
    fnv1a64UpdateString(state, String(str));
    return (
      '0x' +
      (state.hi >>> 0).toString(16).padStart(8, '0') +
      (state.lo >>> 0).toString(16).padStart(8, '0')
    );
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
    if (typeof val !== 'string' || val.length === 0 || val.length > 96) {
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
    const candidates = [
      mod.wgpkHash,
      mod.shaderHash,
      mod.hashHex,
      mod.hash,
      mod.shaderId,
      mod.moduleId,
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      const normalized = normalizeShaderHash(candidates[i]);
      if (normalized !== null) {
        return normalized;
      }
    }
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
    if (prim.topology !== undefined) {
      if (typeof prim.topology !== 'string' || !VALID_PRIMITIVE_TOPOLOGIES.has(prim.topology)) {
        return { ok: false, value: null };
      }
      out.topology = prim.topology;
    }
    if (prim.stripIndexFormat !== undefined && prim.stripIndexFormat !== null) {
      if (
        typeof prim.stripIndexFormat !== 'string' ||
        !VALID_STRIP_INDEX_FORMATS.has(prim.stripIndexFormat)
      ) {
        return { ok: false, value: null };
      }
      out.stripIndexFormat = prim.stripIndexFormat;
    }
    if (prim.frontFace !== undefined) {
      if (typeof prim.frontFace !== 'string' || !VALID_FRONT_FACES.has(prim.frontFace)) {
        return { ok: false, value: null };
      }
      out.frontFace = prim.frontFace;
    }
    if (prim.cullMode !== undefined) {
      if (typeof prim.cullMode !== 'string' || !VALID_CULL_MODES.has(prim.cullMode)) {
        return { ok: false, value: null };
      }
      out.cullMode = prim.cullMode;
    }
    if (prim.unclippedDepth !== undefined) {
      if (typeof prim.unclippedDepth !== 'boolean') {
        return { ok: false, value: null };
      }
      out.unclippedDepth = prim.unclippedDepth;
    }
    return { ok: true, value: Object.keys(out).length > 0 ? out : null };
  }

  function sanitizeMultisample(ms) {
    if (ms === undefined || ms === null) {
      return { ok: true, value: null };
    }
    if (!isPlainObject(ms) || hasProtoPollutionKeys(ms)) {
      return { ok: false, value: null };
    }
    const out = {};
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
    }
    if (ms.alphaToCoverageEnabled !== undefined) {
      if (typeof ms.alphaToCoverageEnabled !== 'boolean') {
        return { ok: false, value: null };
      }
      out.alphaToCoverageEnabled = ms.alphaToCoverageEnabled;
    }
    return { ok: true, value: Object.keys(out).length > 0 ? out : null };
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
    if (typeof val === 'bigint') {
      const h = normalizeShaderHash(val);
      return h ? { ok: true, value: h } : { ok: false, value: null };
    }
    if (typeof val !== 'string' || val.length > 96 || UNSAFE_CODE_RE.test(val)) {
      return { ok: false, value: null };
    }
    if (val === 'auto') {
      return { ok: true, value: 'auto' };
    }
    if (!SAFE_LAYOUT_KEY_RE.test(val)) {
      return { ok: false, value: null };
    }
    return { ok: true, value: val.toLowerCase() };
  }

  function sanitizeRecipeKey(val) {
    if (val === undefined || val === null) {
      return { ok: true, value: null };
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
    if (
      typeof val !== 'string' ||
      val.length === 0 ||
      val.length > 96 ||
      UNSAFE_CODE_RE.test(val) ||
      !SAFE_KEY_RE.test(val)
    ) {
      return { ok: false, value: null };
    }
    return { ok: true, value: val.toLowerCase() };
  }

  /**
   * Compute a deterministic 64-bit FNV-1a hex key from the canonical sanitized recipe body.
   *
   * @param {object} recipe
   * @returns {string}
   */
  function computeRecipeKey(recipe) {
    const body = {
      kind: recipe.kind,
      vsHash: recipe.vsHash,
      psHash: recipe.psHash,
      csHash: recipe.csHash,
      vertexEntry: recipe.vertexEntry,
      fragmentEntry: recipe.fragmentEntry,
      computeEntry: recipe.computeEntry,
      targetFormats: recipe.targetFormats,
      blendStates: recipe.blendStates,
      depthStencil: recipe.depthStencil,
      primitive: recipe.primitive,
      multisample: recipe.multisample,
      vertexBuffers: recipe.vertexBuffers,
      layoutKey: recipe.layoutKey,
    };
    return fnv1a64Hex(JSON.stringify(body));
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
          const bs = {};
          let hasBs = false;
          if (t.blend && typeof t.blend === 'object') {
            if (t.blend.color) {
              bs.color = { ...t.blend.color };
              hasBs = true;
            }
            if (t.blend.alpha) {
              bs.alpha = { ...t.blend.alpha };
              hasBs = true;
            }
          }
          if (t.writeMask !== undefined) {
            bs.writeMask = t.writeMask;
            hasBs = true;
          }
          blendStates.push(hasBs ? bs : null);
        }
      }

      const vertexBuffers = [];
      if (Array.isArray(vert.buffers)) {
        for (let i = 0; i < vert.buffers.length && i < MAX_VERTEX_BUFFERS; i += 1) {
          const b = vert.buffers[i];
          if (!b || typeof b !== 'object') {
            vertexBuffers.push(null);
            continue;
          }
          vertexBuffers.push({
            arrayStride: b.arrayStride,
            stepMode: b.stepMode !== undefined ? b.stepMode : 'vertex',
            attributes: Array.isArray(b.attributes)
              ? b.attributes.map((a) =>
                  a && typeof a === 'object'
                    ? {
                        shaderLocation: a.shaderLocation,
                        offset: a.offset,
                        format: a.format,
                      }
                    : a
                )
              : [],
          });
        }
      }

      return sanitizePsoRecipe({
        kind: 'render',
        key: m.key,
        vsHash,
        psHash,
        vertexEntry: vert.entryPoint !== undefined ? vert.entryPoint : null,
        fragmentEntry: frag && frag.entryPoint !== undefined ? frag.entryPoint : null,
        targetFormats,
        blendStates,
        depthStencil:
          descriptor.depthStencil && typeof descriptor.depthStencil === 'object'
            ? { ...descriptor.depthStencil }
            : null,
        primitive:
          descriptor.primitive && typeof descriptor.primitive === 'object'
            ? { ...descriptor.primitive }
            : null,
        multisample:
          descriptor.multisample && typeof descriptor.multisample === 'object'
            ? { ...descriptor.multisample }
            : null,
        vertexBuffers,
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

  function createCancelSignal() {
    let trigger = null;
    const promise = new Promise((resolve) => {
      trigger = () => resolve({ __cancelled: true });
    });
    return { promise, trigger };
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
      this._now = typeof opts.now === 'function' ? opts.now : defaultNow;

      // key -> { recipe, useCount, lastSeq }
      this._manifest = new Map();
      this._seq = 0;

      // Standalone compiled cache used when caller does not supply an external `isCached` hook.
      this._compiledCache = new Map();

      // Bounded-concurrency & epoch cancellation state.
      this._epoch = 0;
      this._cancelSignal = createCancelSignal();
      this._activeCompiles = 0;
      this._slotWaiters = [];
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
      this._seq += 1;
      const existing = this._manifest.get(sanitized.key);
      if (existing !== undefined) {
        this._manifest.delete(sanitized.key);
        existing.recipe = sanitized;
        existing.useCount += 1;
        existing.lastSeq = this._seq;
        this._manifest.set(sanitized.key, existing);
        this._stats.recorded += 1;
        return cloneSanitizedRecipe(sanitized);
      }

      if (this._manifest.size >= this._maxEntries) {
        this._evictOneManifestEntry();
      }

      this._manifest.set(sanitized.key, {
        recipe: sanitized,
        useCount: 1,
        lastSeq: this._seq,
      });
      this._stats.recorded += 1;
      return cloneSanitizedRecipe(sanitized);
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
      return this.record(sanitized);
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
      return typeof key === 'string' ? this._manifest.delete(key) : false;
    }

    clearManifest() {
      this._manifest.clear();
    }

    getManifestSize() {
      return this._manifest.size;
    }

    hasCompiled(key) {
      return typeof key === 'string' && this._compiledCache.has(key);
    }

    getCompiledPipeline(key) {
      return typeof key === 'string' ? this._compiledCache.get(key) || null : null;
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
      }

      let imported = 0;
      for (let i = 0; i < validRecipes.length; i += 1) {
        if (this.record(validRecipes[i]) !== null) {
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
      if (raw === null || raw === undefined || raw === '') {
        return {
          ok: true,
          loaded: false,
          imported: 0,
          rejected: 0,
          error: null,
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

    /**
     * Bump the cancellation epoch, clear in-flight tracking and standalone compiled cache,
     * and wake any queued concurrency waiters so stale work from old devices is discarded
     * and can never poison the new epoch's cache.
     *
     * @returns {number} New epoch counter
     */
    cancelAll() {
      this._epoch += 1;
      const prevSignal = this._cancelSignal;
      this._cancelSignal = createCancelSignal();
      this._activeCompiles = 0;
      this._inFlight.clear();
      this._pendingByKey.clear();
      this._compiledCache.clear();

      if (prevSignal && typeof prevSignal.trigger === 'function') {
        prevSignal.trigger();
      }
      if (this._slotWaiters.length > 0) {
        const waiters = this._slotWaiters.splice(0, this._slotWaiters.length);
        for (let i = 0; i < waiters.length; i += 1) {
          waiters[i].resolve(false);
        }
      }
      return this._epoch;
    }

    onDeviceLost() {
      return this.cancelAll();
    }

    setDevice(device, options = {}) {
      if (device !== null && device !== undefined && typeof device !== 'object') {
        throw new TypeError('setDevice requires a valid GPUDevice object or null');
      }
      this._device = device || null;
      if (!options || options.cancel !== false) {
        this.cancelAll();
      }
      return this._epoch;
    }

    _acquireSlot(runEpoch, maxConcurrency) {
      if (this._epoch !== runEpoch) {
        return Promise.resolve(false);
      }
      if (this._activeCompiles < maxConcurrency) {
        this._activeCompiles += 1;
        return Promise.resolve(true);
      }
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
      while (this._slotWaiters.length > 0) {
        const next = this._slotWaiters[0];
        if (next.runEpoch !== this._epoch) {
          this._slotWaiters.shift();
          next.resolve(false);
          continue;
        }
        if (this._activeCompiles < next.maxConcurrency) {
          this._slotWaiters.shift();
          this._activeCompiles += 1;
          next.resolve(true);
          continue;
        }
        break;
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
        out[i] = cloneSanitizedRecipe(records[i].recipe);
      }
      return out;
    }

    _normalizePrewarmInput(recipesOrManifest) {
      if (recipesOrManifest === undefined || recipesOrManifest === null) {
        return { ok: true, items: this._getPrioritizedManifestRecipes(), error: null };
      }
      let input = recipesOrManifest;
      if (typeof input === 'string') {
        try {
          input = JSON.parse(input);
        } catch (_err) {
          return { ok: false, items: [], error: 'invalid_manifest_json' };
        }
      }
      if (Array.isArray(input)) {
        return { ok: true, items: input, error: null };
      }
      if (isPlainObject(input) && Object.prototype.hasOwnProperty.call(input, 'entries')) {
        const envCheck = validateManifestEnvelope(input);
        if (!envCheck.ok) {
          return { ok: false, items: [], error: envCheck.error };
        }
        return { ok: true, items: input.entries, error: null };
      }
      if (input && typeof input[Symbol.iterator] === 'function') {
        return { ok: true, items: Array.from(input), error: null };
      }
      return { ok: false, items: [], error: 'invalid_prewarm_input' };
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

      const isCachedFn = (key, kind, recipe) => {
        if (customIsCached) {
          return Boolean(customIsCached(key, kind, recipe));
        }
        return this._compiledCache.has(key);
      };

      const parsed = this._normalizePrewarmInput(recipesOrManifest);
      const runEpoch = this._epoch;
      const cancelPromise = this._cancelSignal.promise;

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

      const runSingleRecipe = async (recipe) => {
        if (this._epoch !== runEpoch) {
          this._stats.prewarmCancelled += 1;
          return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
        }

        const acquired = await this._acquireSlot(runEpoch, maxConcurrency);
        if (!acquired || this._epoch !== runEpoch) {
          this._stats.prewarmCancelled += 1;
          return { key: recipe.key, kind: recipe.kind, status: 'cancelled' };
        }

        const inFlightEntry = { epoch: runEpoch, key: recipe.key, kind: recipe.kind };
        this._inFlight.set(recipe.key, inFlightEntry);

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
            // Ensure late rejections after epoch cancel never become unhandled rejections.
            resolvePromise.then(
              () => {},
              () => {}
            );
            const racedResolve = await Promise.race([resolvePromise, cancelPromise]);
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

          // Suppress late unhandled rejections if this compile is orphaned by cancelAll/onDeviceLost.
          compilePromise.then(
            () => {},
            () => {}
          );

          let pipeline;
          try {
            const raced = await Promise.race([compilePromise, cancelPromise]);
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
            this._compiledCache.set(recipe.key, pipeline);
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
          if (this._inFlight.get(recipe.key) === inFlightEntry) {
            this._inFlight.delete(recipe.key);
          }
          this._releaseSlot(runEpoch);
        }
      };

      const tasks = [];
      for (let i = 0; i < rawItems.length; i += 1) {
        const sanitized = sanitizePsoRecipe(rawItems[i]);
        if (!sanitized) {
          failed += 1;
          this._stats.prewarmFailed += 1;
          results[i] = {
            key: null,
            kind: null,
            status: 'failed',
            error: 'invalid_recipe',
          };
          continue;
        }

        if (this._epoch !== runEpoch) {
          cancelledCount += 1;
          this._stats.prewarmCancelled += 1;
          results[i] = { key: sanitized.key, kind: sanitized.kind, status: 'cancelled' };
          continue;
        }

        attempted += 1;
        this._stats.prewarmAttempted += 1;

        if (isCachedFn(sanitized.key, sanitized.kind, sanitized)) {
          skippedCached += 1;
          this._stats.prewarmSkippedCached += 1;
          results[i] = { key: sanitized.key, kind: sanitized.kind, status: 'cached' };
          continue;
        }

        const existingPending = this._pendingByKey.get(sanitized.key);
        if (existingPending && existingPending.epoch === runEpoch) {
          deduped += 1;
          this._stats.prewarmDeduped += 1;
          const idx = i;
          tasks.push(
            existingPending.promise.then((outcome) => {
              if (this._epoch !== runEpoch || outcome.status === 'cancelled') {
                cancelledCount += 1;
                results[idx] = {
                  key: sanitized.key,
                  kind: sanitized.kind,
                  status: 'cancelled',
                };
              } else if (outcome.status === 'failed') {
                failed += 1;
                results[idx] = {
                  key: sanitized.key,
                  kind: sanitized.kind,
                  status: 'failed',
                  error: outcome.error,
                };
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
          continue;
        }

        const idx = i;
        const pendingEntry = { epoch: runEpoch, promise: null };
        const workPromise = runSingleRecipe(sanitized).finally(() => {
          if (this._pendingByKey.get(sanitized.key) === pendingEntry) {
            this._pendingByKey.delete(sanitized.key);
          }
        });
        pendingEntry.promise = workPromise;
        this._pendingByKey.set(sanitized.key, pendingEntry);

        tasks.push(
          workPromise.then((outcome) => {
            results[idx] = outcome;
            if (outcome.status === 'compiled') {
              succeeded += 1;
            } else if (outcome.status === 'cached') {
              skippedCached += 1;
            } else if (outcome.status === 'cancelled') {
              cancelledCount += 1;
            } else if (outcome.status === 'failed') {
              failed += 1;
            }
          })
        );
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
        prewarmAttempted: this._stats.prewarmAttempted,
        prewarmSucceeded: this._stats.prewarmSucceeded,
        prewarmSkippedCached: this._stats.prewarmSkippedCached,
        prewarmFailed: this._stats.prewarmFailed,
        prewarmCancelled: this._stats.prewarmCancelled,
        prewarmDeduped: this._stats.prewarmDeduped,
        inFlight: this._inFlight.size,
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
