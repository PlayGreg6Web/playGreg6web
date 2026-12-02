'use strict';

// WebGPU/Dawn/Tint pipeline validation-error retry, VS<->PS WGSL/layout compatibility
// analysis & patching (P1 #9, #2085 SPI_PS_INPUT_CNTL location remap), bounded WGSL
// source/summary/reflection registries (#2162), and sanitized diagnostic formatting
// extracted from web/workers/pipeline_cache.js.
// Zero hard external dependencies; UMD export for classic Web Workers
// (globalThis.PlayGta6PipelineWgslCompat) and Node.js CommonJS (module.exports).
(function (root) {
  const DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES = 8 * 1024 * 1024;
  const DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES = 1024;
  const MAX_PARSE_CACHE_ENTRIES = 64;
  const MAX_PARSE_CACHE_BYTES = 512 * 1024;
  const MAX_PARSE_CACHE_ITEM_CHARS = 16384;
  const MAX_PARSE_CACHE_PER_SHADER_RESULTS = 16;
  const MAX_PIPELINE_ERROR_MESSAGE_LENGTH = 512;
  const MAX_PIPELINE_ERROR_KEY_LENGTH = 64;
  const FNV1A_64_INIT_HI = 0xcbf29ce4;
  const FNV1A_64_INIT_LO = 0x84222325;

  // Hoisted static regexes (avoid repeated regex literal/object construction on hot paths).
  const RE_QUARANTINE_DEVICE_LOST =
    /\b(?:gpu\s*)?device\s+(was\s+)?(lost|destroyed|unavailable)\b|\bgpu\s*device\s*lost\b|\bno\s+gpu\s+device\b/i;
  const RE_QUARANTINE_NULL_PIPELINE =
    /\b(?:returned|resolved)\s+(?:no|null|empty|undefined)\s+pipeline\b|\b(?:null|empty)\s+pipeline\b/i;
  const RE_QUARANTINE_LAYOUT_MISMATCH =
    /\blayout\b|\bbind\s*group\b|\bbinding\s+mismatch\b|\bpipeline\s*layout\b|\b@group\s*\(/i;
  const RE_QUARANTINE_UNSUPPORTED =
    /\bunsupported\b|\bnot\s+supported\b|\bfeature\b|\blimit\b|\bexceeds\s+max\b|\bextension\b|\bstorage\s+texture\s+format\b/i;
  const RE_QUARANTINE_WGSL_COMPILE =
    /\bwgsl\b|\btint\b|\bshader\b|\bentry\s*point\b|\bsyntax\b|\bparse\b|\bspir-?v\b|\bnaga\b/i;
  const RE_QUARANTINE_VALIDATION =
    /\bvalidation\b|\binvalid\b|\bformat\s+mismatch\b|\btype\s+mismatch\b/i;

  const RE_SANITIZE_WS_CTRL1 = /[\r\n\t]+/g;
  const RE_SANITIZE_CTRL2 = /[\x00-\x1F\x7F]+/g;
  const RE_SANITIZE_FILE_URL = /\bfile:\/\/[^\s"'`<>)\]]+/gi;
  const RE_SANITIZE_UNC = /\\\\[^\s\\"'`<>)\]]+\\[^\s"'`<>)\]]+/g;
  const RE_SANITIZE_WIN_QUOTED = /(["'`])[A-Za-z]:[\\\/][^"'`\r\n]+\1/g;
  const RE_SANITIZE_WIN_PATH = /\b[A-Za-z]:[\\\/][^\s"'`<>)\],;]+/g;
  const RE_SANITIZE_UNIX_QUOTED =
    /(["'`])\/(?:Users|home|var|tmp|private|etc|opt|usr|Volumes|mnt|root|Library|Applications|System)\/[^"'`\r\n]+\1/gi;
  const RE_SANITIZE_UNIX_PATH =
    /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._~+-]+/g;
  const RE_SANITIZE_DATA_URI = /\bdata:[^\s;,'"`<>]+;base64,[A-Za-z0-9+/=]{16,}/gi;
  const RE_SANITIZE_BYTE_ARRAY =
    /(?:\b(?:0x)?[0-9a-fA-F]{1,4}\s*,\s*){16,}(?:0x)?[0-9a-fA-F]{1,4}\b/g;
  const RE_SANITIZE_HEX_SPACED = /(?:\b[0-9a-fA-F]{2}\s+){16,}[0-9a-fA-F]{2}\b/g;
  const RE_SANITIZE_HEX_LONG = /\b(?:0x)?[0-9a-fA-F]{48,}\b/g;
  const RE_SANITIZE_BASE64 =
    /(^|[\s"'`(\[=,:])[A-Za-z0-9+/]{64,}={0,2}(?=$|[\s"'`)\]=,.;:])/g;
  const RE_SANITIZE_MULTI_SPACE = /\s{2,}/g;

  const RE_TRIM_TYPE_END = /[;,]+$/;
  const RE_VEC_IO_TYPE = /^vec([234])\s*<\s*(f32|f16|i32|u32)\s*>$/;
  const RE_WGSL_ATTR = /@([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|)/g;
  const RE_LOC_INDEX = /^(?:0[xX]([0-9a-fA-F]+)|(\d+))[ui]?$/;
  const RE_TRAILING_COMMA = /,\s*$/;
  const RE_WGSL_IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
  const RE_STAGE_VERTEX = /@vertex\b/g;
  const RE_STAGE_FRAGMENT = /@fragment\b/g;
  const RE_FN_AFTER_STAGE_STICKY =
    /((?:\s*(?:@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?))*\s*)(fn)(\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\(/y;
  const RE_ENABLE_F16 = /\benable\s+[^;]*\bf16\b/;
  const RE_EARLY_DEPTH_TEST = /@early_depth_test\s*\([^)]*\)/;
  const RE_EARLY_DEPTH_TEST_TRAILING = /@early_depth_test\s*\([^)]*\)\s*$/;

  const EMPTY_ATTRS = Object.freeze([]);

  function isWsCharCode(c) {
    return (
      c === 32 ||
      c === 9 ||
      c === 10 ||
      c === 13 ||
      c === 12 ||
      c === 11 ||
      c === 0xa0 ||
      c === 0xfeff
    );
  }

  function isIdentCharCode(c) {
    return (
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      (c >= 48 && c <= 57) ||
      c === 95
    );
  }

  function hasWgslWord(source, word) {
    const wLen = word.length;
    const sLen = source.length;
    let pos = 0;
    while (pos <= sLen - wLen) {
      const idx = source.indexOf(word, pos);
      if (idx === -1) return false;
      const beforeOk = idx === 0 || !isIdentCharCode(source.charCodeAt(idx - 1));
      const afterIdx = idx + wLen;
      const afterOk = afterIdx >= sLen || !isIdentCharCode(source.charCodeAt(afterIdx));
      if (beforeOk && afterOk) return true;
      pos = idx + 1;
    }
    return false;
  }

  function hasStructPositionalCtor(stripped, structName) {
    const nLen = structName.length;
    const sLen = stripped.length;
    let pos = 0;
    while (pos <= sLen - nLen) {
      const idx = stripped.indexOf(structName, pos);
      if (idx === -1) return false;
      const beforeOk = idx === 0 || !isIdentCharCode(stripped.charCodeAt(idx - 1));
      if (beforeOk) {
        let j = idx + nLen;
        while (j < sLen && isWsCharCode(stripped.charCodeAt(j))) j += 1;
        if (j < sLen && stripped.charCodeAt(j) === 40 /* '(' */) {
          j += 1;
          while (j < sLen && isWsCharCode(stripped.charCodeAt(j))) j += 1;
          if (j < sLen && stripped.charCodeAt(j) !== 41 /* ')' */) {
            return true;
          }
        }
      }
      pos = idx + 1;
    }
    return false;
  }

  const PIPELINE_FAILURE_REASON = Object.freeze({
    VALIDATION: 'validation',
    WGSL_COMPILE: 'wgsl_compile',
    LAYOUT_MISMATCH: 'layout_mismatch',
    UNSUPPORTED_FEATURE: 'unsupported_feature',
    DEVICE_LOST: 'device_lost',
    NULL_PIPELINE: 'null_pipeline',
    OTHER: 'other',
  });

  function createEmptyQuarantineReasonCounts() {
    return {
      validation: 0,
      wgsl_compile: 0,
      layout_mismatch: 0,
      unsupported_feature: 0,
      device_lost: 0,
      null_pipeline: 0,
      other: 0,
    };
  }

  function classifyQuarantineReason(err) {
    if (err && typeof err === 'object') {
      if (err.reason === 'destroyed' || err.reason === 'unknown' || err.name === 'GPUDeviceLostError') {
        return PIPELINE_FAILURE_REASON.DEVICE_LOST;
      }
      if (err.cause && err.cause !== err && classifyQuarantineReason(err.cause) === PIPELINE_FAILURE_REASON.DEVICE_LOST) {
        return PIPELINE_FAILURE_REASON.DEVICE_LOST;
      }
    }
    const msg = typeof err === 'string'
      ? err
      : (err && typeof err.message === 'string' ? err.message : '');
    const name = err && typeof err === 'object' && typeof err.name === 'string' ? err.name : '';

    if (RE_QUARANTINE_DEVICE_LOST.test(msg)) {
      return PIPELINE_FAILURE_REASON.DEVICE_LOST;
    }
    if (RE_QUARANTINE_NULL_PIPELINE.test(msg)) {
      return PIPELINE_FAILURE_REASON.NULL_PIPELINE;
    }
    if (RE_QUARANTINE_LAYOUT_MISMATCH.test(msg)) {
      return PIPELINE_FAILURE_REASON.LAYOUT_MISMATCH;
    }
    if (RE_QUARANTINE_UNSUPPORTED.test(msg)) {
      return PIPELINE_FAILURE_REASON.UNSUPPORTED_FEATURE;
    }
    if (RE_QUARANTINE_WGSL_COMPILE.test(msg)) {
      return PIPELINE_FAILURE_REASON.WGSL_COMPILE;
    }
    if (
      name === 'GPUValidationError' ||
      (typeof GPUValidationError === 'function' && err instanceof GPUValidationError) ||
      RE_QUARANTINE_VALIDATION.test(msg)
    ) {
      return PIPELINE_FAILURE_REASON.VALIDATION;
    }
    return PIPELINE_FAILURE_REASON.OTHER;
  }

  // Pure 32-bit-limb FNV-1a 64-bit digest (delegates to PlayGta6PipelineKeyCodec when loaded,
  // with identical local implementation so pipeline_wgsl_compat.js also works 100% standalone).
  function fnv1a64UpdateByteLocal(state, b) {
    const lo = (state.lo ^ b) >>> 0;
    const hi = state.hi;
    const t0 = (lo & 0xffff) * 0x1b3;
    const t1 = (lo >>> 16) * 0x1b3 + (t0 >>> 16);
    state.lo = (((t1 & 0xffff) << 16) | (t0 & 0xffff)) >>> 0;
    state.hi = (Math.imul(hi, 0x1b3) + ((lo << 8) >>> 0) + (t1 >>> 16)) >>> 0;
  }

  function fnv1a64Hex(str) {
    const codec =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelineKeyCodec) ||
      (root && root.PlayGta6PipelineKeyCodec) ||
      null;
    if (codec && typeof codec.fnv1a64Hex === 'function') {
      return codec.fnv1a64Hex(str);
    }
    const s = String(str);
    const state = { hi: FNV1A_64_INIT_HI, lo: FNV1A_64_INIT_LO };
    let lo = state.lo;
    let hi = state.hi;
    const len = s.length;
    for (let i = 0; i < len; i += 1) {
      let c = s.charCodeAt(i);
      if (c < 0x80) {
        lo = (lo ^ c) >>> 0;
        const t0 = (lo & 0xffff) * 0x1b3;
        const t1 = (lo >>> 16) * 0x1b3 + (t0 >>> 16);
        hi = (Math.imul(hi, 0x1b3) + ((lo << 8) >>> 0) + (t1 >>> 16)) >>> 0;
        lo = (((t1 & 0xffff) << 16) | (t0 & 0xffff)) >>> 0;
      } else {
        if (c >= 0xd800 && c <= 0xdbff && i + 1 < len) {
          const next = s.charCodeAt(i + 1);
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
          fnv1a64UpdateByteLocal(state, 0xc0 | (c >> 6));
          fnv1a64UpdateByteLocal(state, 0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
          fnv1a64UpdateByteLocal(state, 0xe0 | (c >> 12));
          fnv1a64UpdateByteLocal(state, 0x80 | ((c >> 6) & 0x3f));
          fnv1a64UpdateByteLocal(state, 0x80 | (c & 0x3f));
        } else {
          fnv1a64UpdateByteLocal(state, 0xf0 | (c >> 18));
          fnv1a64UpdateByteLocal(state, 0x80 | ((c >> 12) & 0x3f));
          fnv1a64UpdateByteLocal(state, 0x80 | ((c >> 6) & 0x3f));
          fnv1a64UpdateByteLocal(state, 0x80 | (c & 0x3f));
        }
        hi = state.hi;
        lo = state.lo;
      }
    }
    return (
      '0x' +
      (hi >>> 0).toString(16).padStart(8, '0') +
      (lo >>> 0).toString(16).padStart(8, '0')
    );
  }

  // GC-safe WeakMaps and bounded global LRU for WGSL sources, compact inter-stage summaries,
  // stage reflection metadata, and per-module parsed inter-stage interface cache (#2162, #1077).
  const registeredShaderModuleSources = new WeakMap();
  const registeredShaderModuleSummaries = new WeakMap();
  const registeredShaderModuleReflections = new WeakMap();
  const moduleInterstageInterfaceCache = new WeakMap();
  const globalShaderSourceLru = new Map();
  let globalShaderSourceBytes = 0;

  // Bounded LRU cache for small/medium WGSL interstage parses (<= MAX_PARSE_CACHE_ITEM_CHARS)
  // so repeated pipeline permutations skip comment stripping & struct scanning without pinning
  // 100 KB+ game shaders (#2162).
  const smallInterstageParseLru = new Map();
  let smallInterstageParseBytes = 0;

  function getCachedSmallInterstageParse(wgslCode, stageName, entryPointKey) {
    if (wgslCode.length > MAX_PARSE_CACHE_ITEM_CHARS || smallInterstageParseLru.size === 0) {
      return undefined;
    }
    const bucket = smallInterstageParseLru.get(wgslCode);
    if (bucket === undefined) {
      return undefined;
    }
    // Refresh LRU order.
    smallInterstageParseLru.delete(wgslCode);
    smallInterstageParseLru.set(wgslCode, bucket);
    const subKey = stageName + '\0' + entryPointKey;
    return bucket.results.has(subKey) ? bucket.results.get(subKey) : undefined;
  }

  function setCachedSmallInterstageParse(wgslCode, stageName, entryPointKey, parsed) {
    const charLen = wgslCode.length;
    if (charLen === 0 || charLen > MAX_PARSE_CACHE_ITEM_CHARS) {
      return;
    }
    const byteCost = charLen * 2;
    let bucket = smallInterstageParseLru.get(wgslCode);
    if (bucket !== undefined) {
      smallInterstageParseLru.delete(wgslCode);
      smallInterstageParseLru.set(wgslCode, bucket);
      const subKey = stageName + '\0' + entryPointKey;
      if (bucket.results.has(subKey)) {
        bucket.results.delete(subKey);
      } else if (bucket.results.size >= MAX_PARSE_CACHE_PER_SHADER_RESULTS) {
        const oldestSub = bucket.results.keys().next().value;
        if (oldestSub !== undefined) {
          bucket.results.delete(oldestSub);
        }
      }
      bucket.results.set(subKey, parsed);
      return;
    }
    while (
      smallInterstageParseLru.size > 0 &&
      (smallInterstageParseLru.size >= MAX_PARSE_CACHE_ENTRIES ||
        smallInterstageParseBytes + byteCost > MAX_PARSE_CACHE_BYTES)
    ) {
      const oldestKey = smallInterstageParseLru.keys().next().value;
      const oldest = smallInterstageParseLru.get(oldestKey);
      smallInterstageParseLru.delete(oldestKey);
      smallInterstageParseBytes = Math.max(0, smallInterstageParseBytes - oldest.byteCost);
    }
    const results = new Map();
    results.set(stageName + '\0' + entryPointKey, parsed);
    smallInterstageParseLru.set(wgslCode, { byteCost, results });
    smallInterstageParseBytes += byteCost;
  }

  function evictSmallInterstageParse(wgslCode) {
    if (typeof wgslCode !== 'string' || smallInterstageParseLru.size === 0) {
      return;
    }
    const existing = smallInterstageParseLru.get(wgslCode);
    if (existing !== undefined) {
      smallInterstageParseLru.delete(wgslCode);
      smallInterstageParseBytes = Math.max(0, smallInterstageParseBytes - existing.byteCost);
    }
  }

  function resetCompatCaches() {
    for (const mod of globalShaderSourceLru.keys()) {
      registeredShaderModuleSources.delete(mod);
    }
    globalShaderSourceLru.clear();
    globalShaderSourceBytes = 0;
    smallInterstageParseLru.clear();
    smallInterstageParseBytes = 0;
  }

  function setGlobalShaderSourceDirect(gpuShaderModule, wgslCode) {
    registeredShaderModuleSources.set(gpuShaderModule, wgslCode);
  }

  function deleteGlobalShaderSourceDirect(gpuShaderModule) {
    return registeredShaderModuleSources.delete(gpuShaderModule);
  }

  function setShaderModuleSummaryDirect(gpuShaderModule, summary) {
    registeredShaderModuleSummaries.set(gpuShaderModule, summary);
  }

  function getShaderModuleReflectionDirect(gpuShaderModule) {
    return registeredShaderModuleReflections.get(gpuShaderModule);
  }

  function setShaderModuleReflectionDirect(gpuShaderModule, stageReflection) {
    registeredShaderModuleReflections.set(gpuShaderModule, stageReflection);
  }

  function getModuleInterstageCacheEntry(gpuShaderModule) {
    return moduleInterstageInterfaceCache.get(gpuShaderModule);
  }

  function setModuleInterstageCacheEntry(gpuShaderModule, entry) {
    moduleInterstageInterfaceCache.set(gpuShaderModule, entry);
  }

  function deleteModuleInterstageCacheEntry(gpuShaderModule) {
    return moduleInterstageInterfaceCache.delete(gpuShaderModule);
  }

  function utf8ByteLength(str) {
    if (typeof str !== 'string' || str.length === 0) return 0;
    let bytes = 0;
    const len = str.length;
    for (let i = 0; i < len; i += 1) {
      const c = str.charCodeAt(i);
      if (c < 0x80) {
        bytes += 1;
      } else if (c < 0x800) {
        bytes += 2;
      } else if (c >= 0xd800 && c <= 0xdbff && i + 1 < len) {
        const next = str.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          bytes += 4;
          i += 1;
        } else {
          bytes += 3;
        }
      } else {
        bytes += 3;
      }
    }
    return bytes;
  }

  // Detach short substrings (>= 13 chars) from huge parent WGSL strings so V8 SlicedStrings
  // cannot keep released 100 KB+ shader sources pinned in memory (#2162).
  function detachShortString(str) {
    if (typeof str !== 'string' || str.length < 13) return str;
    const len = str.length;
    const CHUNK = 1024;
    if (len <= CHUNK) {
      const codes = new Array(len);
      for (let i = 0; i < len; i += 1) {
        codes[i] = str.charCodeAt(i);
      }
      return String.fromCharCode.apply(null, codes);
    }
    const parts = [];
    for (let off = 0; off < len; off += CHUNK) {
      const end = off + CHUNK < len ? off + CHUNK : len;
      const codes = new Array(end - off);
      for (let i = off; i < end; i += 1) {
        codes[i - off] = str.charCodeAt(i);
      }
      parts.push(String.fromCharCode.apply(null, codes));
    }
    return parts.join('');
  }

  function detachAttrsList(attrs) {
    if (!Array.isArray(attrs) || attrs.length === 0) return [];
    const out = new Array(attrs.length);
    for (let i = 0; i < attrs.length; i += 1) {
      const a = attrs[i];
      if (!a || typeof a !== 'object') {
        out[i] = a;
        continue;
      }
      out[i] = {
        ...a,
        name: detachShortString(a.name),
        args: detachShortString(a.args),
        raw: detachShortString(a.raw),
      };
    }
    return out;
  }

  function detachIoEntry(entry) {
    if (!entry || typeof entry !== 'object') return entry;
    return {
      ...entry,
      name: detachShortString(entry.name),
      rawType: detachShortString(entry.rawType),
      builtin: detachShortString(entry.builtin),
      structName: detachShortString(entry.structName),
      typeInfo: entry.typeInfo
        ? {
            ...entry.typeInfo,
            scalar: detachShortString(entry.typeInfo.scalar),
            canonical: detachShortString(entry.typeInfo.canonical),
          }
        : null,
      interpolate: entry.interpolate
        ? {
            ...entry.interpolate,
            type: detachShortString(entry.interpolate.type),
            sampling: detachShortString(entry.interpolate.sampling),
            canonical: detachShortString(entry.interpolate.canonical),
            wgslAttr: detachShortString(entry.interpolate.wgslAttr),
          }
        : null,
      attrs: detachAttrsList(entry.attrs),
    };
  }

  function detachStructInfo(sInfo) {
    if (!sInfo || typeof sInfo !== 'object') return null;
    const locations = new Map();
    const members = new Array(sInfo.members.length);
    const builtins = [];
    for (let i = 0; i < sInfo.members.length; i += 1) {
      const m = detachIoEntry(sInfo.members[i]);
      members[i] = m;
      if (m.location !== null) {
        locations.set(m.location, m);
      }
      if (m.builtin !== null) {
        builtins.push(m);
      }
    }
    return {
      ...sInfo,
      name: detachShortString(sInfo.name),
      members,
      locations,
      builtins,
    };
  }

  function detachInterstageInterface(iface) {
    if (!iface || typeof iface !== 'object') return null;
    const ep = iface.ep
      ? {
          ...iface.ep,
          entryPoint: detachShortString(iface.ep.entryPoint),
          returnTypeText: detachShortString(iface.ep.returnTypeText),
        }
      : null;
    const params = Array.isArray(iface.params) ? iface.params.map(detachIoEntry) : [];
    const locations = new Map();
    if (iface.locations instanceof Map) {
      for (const [loc, item] of iface.locations.entries()) {
        locations.set(loc, detachIoEntry(item));
      }
    }
    const builtins = Array.isArray(iface.builtins) ? iface.builtins.map(detachIoEntry) : [];
    if (iface.stage === 'vertex') {
      return {
        ...iface,
        entryPoint: detachShortString(iface.entryPoint),
        ep,
        params,
        structName: detachShortString(iface.structName),
        structInfo: detachStructInfo(iface.structInfo),
        directReturn: detachIoEntry(iface.directReturn),
        locations,
        builtins,
      };
    }
    return {
      ...iface,
      entryPoint: detachShortString(iface.entryPoint),
      ep,
      params,
      inputStructs: Array.isArray(iface.inputStructs) ? iface.inputStructs.map(detachStructInfo) : [],
      locations,
      builtins,
    };
  }

  function inferShaderStageHint(gpuShaderModule, stageReflection) {
    if (stageReflection && typeof stageReflection === 'object' && typeof stageReflection.stage === 'string') {
      const lower = stageReflection.stage.trim().toLowerCase();
      if (lower === 'vertex' || lower === 'vs') return 'vertex';
      if (lower === 'fragment' || lower === 'fs' || lower === 'ps' || lower === 'pixel') return 'fragment';
      if (lower === 'compute' || lower === 'cs') return 'compute';
    }
    if (gpuShaderModule && typeof gpuShaderModule === 'object' && typeof gpuShaderModule.label === 'string') {
      const lower = gpuShaderModule.label.toLowerCase();
      if (lower.includes(':vertex:') || lower.endsWith(':vs')) return 'vertex';
      if (lower.includes(':fragment:') || lower.endsWith(':fs') || lower.endsWith(':ps')) return 'fragment';
      if (lower.includes(':compute:') || lower.endsWith(':cs')) return 'compute';
    }
    return null;
  }

  function extractShaderInterstageSummary(wgslCode, stageHint = null) {
    if (typeof wgslCode !== 'string' || wgslCode.length === 0) {
      return null;
    }
    const wgslHash = fnv1a64Hex(wgslCode);
    const wgslByteLength = utf8ByteLength(wgslCode);
    const shouldParseVs =
      stageHint === 'vertex' ||
      (stageHint !== 'fragment' && stageHint !== 'compute' && wgslCode.indexOf('@vertex') !== -1);
    const shouldParsePs =
      stageHint === 'fragment' ||
      (stageHint !== 'vertex' && stageHint !== 'compute' && wgslCode.indexOf('@fragment') !== -1);

    const vsInterface = shouldParseVs
      ? detachInterstageInterface(parseInterstageInterface(wgslCode, 'vertex', null))
      : null;
    const psInterface = shouldParsePs
      ? detachInterstageInterface(parseInterstageInterface(wgslCode, 'fragment', null))
      : null;

    const vsOutputLocations =
      vsInterface && vsInterface.locations instanceof Map
        ? Array.from(vsInterface.locations.keys()).sort((a, b) => a - b)
        : [];
    const psInputLocations =
      psInterface && psInterface.locations instanceof Map
        ? Array.from(psInterface.locations.keys()).sort((a, b) => a - b)
        : [];
    const psLocationTypes = Object.create(null);
    let hasFlatNeeded = false;

    if (psInterface && psInterface.locations instanceof Map) {
      for (let i = 0; i < psInputLocations.length; i += 1) {
        const loc = psInputLocations[i];
        const entry = psInterface.locations.get(loc);
        if (!entry) continue;
        psLocationTypes[loc] = entry.typeInfo ? entry.typeInfo.canonical : entry.rawType;
        if (
          (entry.interpolate && entry.interpolate.type === 'flat') ||
          (entry.typeInfo && entry.typeInfo.isInteger)
        ) {
          hasFlatNeeded = true;
        }
      }
    }
    if (!hasFlatNeeded && vsInterface && vsInterface.locations instanceof Map) {
      for (let i = 0; i < vsOutputLocations.length; i += 1) {
        const entry = vsInterface.locations.get(vsOutputLocations[i]);
        if (entry && entry.typeInfo && entry.typeInfo.isInteger) {
          hasFlatNeeded = true;
          break;
        }
      }
    }

    return {
      wgslHash,
      wgslByteLength,
      vsOutputLocations,
      psInputLocations,
      psLocationTypes,
      hasFlatNeeded,
      vsInterface,
      psInterface,
    };
  }

  function removeGlobalShaderSource(gpuShaderModule) {
    const existing = globalShaderSourceLru.get(gpuShaderModule);
    if (existing !== undefined) {
      globalShaderSourceLru.delete(gpuShaderModule);
      globalShaderSourceBytes = Math.max(0, globalShaderSourceBytes - existing.byteLength);
      return existing.byteLength;
    }
    return -1;
  }

  function storeGlobalShaderSourceBounded(gpuShaderModule, wgslCode, byteLength) {
    removeGlobalShaderSource(gpuShaderModule);
    if (byteLength > DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES) {
      registeredShaderModuleSources.delete(gpuShaderModule);
      return false;
    }
    while (
      globalShaderSourceLru.size > 0 &&
      (globalShaderSourceLru.size >= DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES ||
        globalShaderSourceBytes + byteLength > DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES)
    ) {
      const oldestMod = globalShaderSourceLru.keys().next().value;
      const oldest = globalShaderSourceLru.get(oldestMod);
      globalShaderSourceLru.delete(oldestMod);
      globalShaderSourceBytes = Math.max(0, globalShaderSourceBytes - oldest.byteLength);
      registeredShaderModuleSources.delete(oldestMod);
    }
    globalShaderSourceLru.set(gpuShaderModule, { byteLength });
    globalShaderSourceBytes += byteLength;
    registeredShaderModuleSources.set(gpuShaderModule, wgslCode);
    return true;
  }

  /**
   * Associate a `GPUShaderModule` with its stage reflection metadata (carrying optional FSSM
   * `vs_outputs` / `ps_inputs` semantic maps for SPI_PS_INPUT_CNTL `@location` remapping, #2085).
   *
   * @param {object} gpuShaderModule
   * @param {object} stageReflection
   * @returns {object}
   */
  function registerShaderModuleReflection(gpuShaderModule, stageReflection) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      throw new TypeError('gpuShaderModule must be an object');
    }
    if (!stageReflection || typeof stageReflection !== 'object') {
      throw new TypeError('stageReflection must be a non-null object');
    }
    registeredShaderModuleReflections.set(gpuShaderModule, stageReflection);
    return stageReflection;
  }

  /**
   * Retrieve stage reflection metadata registered for `gpuShaderModule` (or attached directly via
   * `.reflection` / `.vs_outputs` / `.vsOutputs` / `.ps_inputs` / `.psInputs`), or `null`.
   *
   * @param {object | null | undefined} gpuShaderModule
   * @returns {object | null}
   */
  function getRegisteredShaderModuleReflection(gpuShaderModule) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      return null;
    }
    const registered = registeredShaderModuleReflections.get(gpuShaderModule);
    if (registered && typeof registered === 'object') {
      return registered;
    }
    if (gpuShaderModule.reflection && typeof gpuShaderModule.reflection === 'object') {
      return gpuShaderModule.reflection;
    }
    if (
      Array.isArray(gpuShaderModule.vs_outputs) ||
      Array.isArray(gpuShaderModule.vsOutputs) ||
      Array.isArray(gpuShaderModule.ps_inputs) ||
      Array.isArray(gpuShaderModule.psInputs)
    ) {
      return gpuShaderModule;
    }
    return null;
  }

  /**
   * Associate a `GPUShaderModule` with its WGSL source text in a GC-safe WeakMap so
   * `WebGpuPipelineCache` can automatically inspect and patch VS<->PS inter-stage
   * `@interpolate(flat)` / `@location(N)` mismatches without leaking module references.
   *
   * @param {object} gpuShaderModule
   * @param {string} wgslCode
   * @returns {string}
   */
  function registerShaderModuleSource(gpuShaderModule, wgslCode) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      throw new TypeError('gpuShaderModule must be an object');
    }
    if (typeof wgslCode !== 'string' || wgslCode.length === 0) {
      throw new TypeError('wgslCode must be a non-empty string');
    }
    const refl = registeredShaderModuleReflections.get(gpuShaderModule) || null;
    const summary = extractShaderInterstageSummary(
      wgslCode,
      inferShaderStageHint(gpuShaderModule, refl)
    );
    if (summary) {
      registeredShaderModuleSummaries.set(gpuShaderModule, summary);
    }
    storeGlobalShaderSourceBounded(
      gpuShaderModule,
      wgslCode,
      summary ? summary.wgslByteLength : utf8ByteLength(wgslCode)
    );
    moduleInterstageInterfaceCache.delete(gpuShaderModule);
    return wgslCode;
  }

  /**
   * Release any retained raw WGSL source string for `gpuShaderModule` from the global registry
   * while keeping its compact parsed inter-stage interface summary intact (#2162).
   *
   * @param {object | null | undefined} gpuShaderModule
   * @returns {boolean} True if a retained raw WGSL source string was released
   */
  function releaseShaderModuleSource(gpuShaderModule) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      return false;
    }
    const prevSource = registeredShaderModuleSources.get(gpuShaderModule);
    if (typeof prevSource === 'string') {
      evictSmallInterstageParse(prevSource);
    }
    const hadWeak = registeredShaderModuleSources.delete(gpuShaderModule);
    const hadGlobal = removeGlobalShaderSource(gpuShaderModule) >= 0;
    return hadWeak || hadGlobal;
  }

  /**
   * Return the compact pre-extracted inter-stage interface summary for `gpuShaderModule`
   * (`vsOutputLocations`, `psInputLocations`, `psLocationTypes`, `hasFlatNeeded`), or `null`.
   *
   * @param {object | null | undefined} gpuShaderModule
   * @returns {object | null}
   */
  function getRegisteredShaderModuleSummary(gpuShaderModule) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      return null;
    }
    return registeredShaderModuleSummaries.get(gpuShaderModule) || null;
  }

  /**
   * Retrieve WGSL source previously registered for `gpuShaderModule` (or attached directly
   * via `.code` / `.wgsl` / `.__wgsl` / `.wgslSource`), or `null` when unavailable.
   *
   * @param {object | null | undefined} gpuShaderModule
   * @returns {string | null}
   */
  function getRegisteredShaderModuleSource(gpuShaderModule) {
    if (
      !gpuShaderModule ||
      (typeof gpuShaderModule !== 'object' && typeof gpuShaderModule !== 'function')
    ) {
      return null;
    }
    const registered = registeredShaderModuleSources.get(gpuShaderModule);
    if (typeof registered === 'string' && registered.length > 0) {
      return registered;
    }
    if (typeof gpuShaderModule.code === 'string' && gpuShaderModule.code.length > 0) {
      return gpuShaderModule.code;
    }
    if (typeof gpuShaderModule.wgsl === 'string' && gpuShaderModule.wgsl.length > 0) {
      return gpuShaderModule.wgsl;
    }
    if (typeof gpuShaderModule.__wgsl === 'string' && gpuShaderModule.__wgsl.length > 0) {
      return gpuShaderModule.__wgsl;
    }
    if (typeof gpuShaderModule.wgslSource === 'string' && gpuShaderModule.wgslSource.length > 0) {
      return gpuShaderModule.wgslSource;
    }
    return null;
  }

  function recordShaderModuleWgslMetadata(gpuObject, wgslCode, stageReflection) {
    if (stageReflection && typeof stageReflection === 'object') {
      registeredShaderModuleReflections.set(gpuObject, stageReflection);
    }
    if (typeof wgslCode === 'string' && wgslCode.length > 0) {
      const summary = extractShaderInterstageSummary(
        wgslCode,
        inferShaderStageHint(gpuObject, stageReflection)
      );
      if (summary) {
        registeredShaderModuleSummaries.set(gpuObject, summary);
      }
      storeGlobalShaderSourceBounded(
        gpuObject,
        wgslCode,
        summary ? summary.wgslByteLength : utf8ByteLength(wgslCode)
      );
      moduleInterstageInterfaceCache.delete(gpuObject);
    }
  }

  function classifyPipelineErrorType(err) {
    if (err && typeof err === 'object') {
      if (typeof GPUOutOfMemoryError === 'function' && err instanceof GPUOutOfMemoryError) {
        return 'out-of-memory';
      }
      if (typeof GPUValidationError === 'function' && err instanceof GPUValidationError) {
        return 'validation';
      }
      if (typeof GPUInternalError === 'function' && err instanceof GPUInternalError) {
        return 'internal';
      }
      if (err instanceof TypeError) {
        return 'type';
      }
      if (err instanceof RangeError) {
        return 'range';
      }
      for (let i = 0; i < 3; i += 1) {
        const raw =
          i === 0 ? err.type : i === 1 ? err.name : err.constructor && err.constructor.name;
        if (typeof raw !== 'string') continue;
        const lower = raw.trim().toLowerCase();
        if (!lower) continue;
        if (
          lower.includes('outofmemory') ||
          lower.includes('out-of-memory') ||
          lower.includes('out_of_memory') ||
          lower === 'oom'
        ) {
          return 'out-of-memory';
        }
        if (lower.includes('validation')) {
          return 'validation';
        }
        if (lower.includes('internal')) {
          return 'internal';
        }
        if (lower === 'typeerror') {
          return 'type';
        }
        if (lower === 'rangeerror') {
          return 'range';
        }
      }
    }
    return 'unknown';
  }

  /**
   * Sanitize a pipeline creation error message so telemetry never leaks host filesystem paths,
   * embedded binary/hex/base64 dumps, control characters, or unbounded strings.
   *
   * @param {unknown} rawMessage
   * @param {number} [maxLength]
   * @returns {string}
   */
  function sanitizePipelineErrorMessage(rawMessage, maxLength = MAX_PIPELINE_ERROR_MESSAGE_LENGTH) {
    let msg;
    if (typeof rawMessage === 'string') {
      msg = rawMessage;
    } else if (rawMessage === null || rawMessage === undefined) {
      return '';
    } else if (
      typeof rawMessage === 'object' &&
      typeof rawMessage.message === 'string'
    ) {
      msg = rawMessage.message;
    } else {
      msg = String(rawMessage);
    }

    // Normalize line breaks/tabs to spaces and strip control characters.
    msg = msg.replace(RE_SANITIZE_WS_CTRL1, ' ').replace(RE_SANITIZE_CTRL2, '');

    // Strip file:// URLs and host filesystem paths (Windows drive, UNC, and Unix paths).
    msg = msg.replace(RE_SANITIZE_FILE_URL, '<path>');
    msg = msg.replace(RE_SANITIZE_UNC, '<path>');
    msg = msg.replace(RE_SANITIZE_WIN_QUOTED, '$1<path>$1');
    msg = msg.replace(RE_SANITIZE_WIN_PATH, '<path>');
    msg = msg.replace(RE_SANITIZE_UNIX_QUOTED, '$1<path>$1');
    msg = msg.replace(RE_SANITIZE_UNIX_PATH, '$1<path>');

    // Strip long embedded buffers (data URIs, byte arrays, hex dumps, base64 blobs).
    msg = msg.replace(RE_SANITIZE_DATA_URI, '<buffer>');
    msg = msg.replace(RE_SANITIZE_BYTE_ARRAY, '<buffer>');
    msg = msg.replace(RE_SANITIZE_HEX_SPACED, '<buffer>');
    msg = msg.replace(RE_SANITIZE_HEX_LONG, '<buffer>');
    msg = msg.replace(RE_SANITIZE_BASE64, '$1<buffer>');

    msg = msg.replace(RE_SANITIZE_MULTI_SPACE, ' ').trim();

    const limit =
      Number.isInteger(maxLength) && maxLength >= 4
        ? maxLength
        : MAX_PIPELINE_ERROR_MESSAGE_LENGTH;
    if (msg.length > limit) {
      msg = `${msg.slice(0, limit - 3)}...`;
    }
    return msg;
  }

  /**
   * Format a sanitized, bounded pipeline creation diagnostic record suitable for
   * ring-buffer error history and telemetry callbacks.
   *
   * @param {number} seq
   * @param {string} kind
   * @param {unknown} err
   * @param {{ key?: unknown, fallbackProfile?: string | null, recovered?: boolean }} [details]
   * @param {number} [timestampMs]
   * @returns {object}
   */
  function formatPipelineErrorRecord(seq, kind, err, details = {}, timestampMs = 0) {
    const rawKey = details && details.key;
    const sanitizedKey =
      rawKey !== undefined && rawKey !== null
        ? sanitizePipelineErrorMessage(String(rawKey), MAX_PIPELINE_ERROR_KEY_LENGTH)
        : null;

    return {
      seq,
      kind,
      errorType: classifyPipelineErrorType(err),
      key: sanitizedKey,
      fallbackProfile: (details && details.fallbackProfile) || null,
      recovered: Boolean(details && details.recovered),
      message: sanitizePipelineErrorMessage(err),
      timestampMs,
    };
  }

  // --- WebGPU / Dawn / Tint Validation-Error Auto-Layout Retry Helpers ---

  function canRetryRenderWithAutoLayout(compileDescriptor, norm, opts) {
    return (
      Boolean(compileDescriptor && compileDescriptor.layout !== 'auto') &&
      Boolean((opts && opts.retryWithAutoLayout === true) || (norm && norm.fallbackProfile !== null))
    );
  }

  function buildAutoLayoutRetryDescriptor(compileDescriptor) {
    return {
      ...compileDescriptor,
      layout: 'auto',
    };
  }

  /**
   * Synchronously execute `device.createRenderPipeline(compileDescriptor)` with optional
   * WebGPU/Dawn/Tint `layout: "auto"` retry recovery on validation/layout error or empty return.
   *
   * @param {GPUDevice} device
   * @param {GPURenderPipelineDescriptor} compileDescriptor
   * @param {{ canRetryAutoLayout?: boolean, retryOnEmpty?: boolean, emptyMessage?: string }} [options]
   * @returns {{
   *   pipeline: GPURenderPipeline | null,
   *   recovered: boolean,
   *   recordedErrors: Array<{ err: unknown, recovered: boolean }>,
   *   quarantineError: unknown | null,
   *   throwError: unknown | null,
   * }}
   */
  function createRenderPipelineWithRetrySync(device, compileDescriptor, options = {}) {
    const canRetryAutoLayout = Boolean(options && options.canRetryAutoLayout);
    const retryOnEmpty =
      options && options.retryOnEmpty !== undefined ? Boolean(options.retryOnEmpty) : true;
    const emptyMessage =
      options && typeof options.emptyMessage === 'string' && options.emptyMessage.length > 0
        ? options.emptyMessage
        : 'createRenderPipeline returned empty pipeline';
    const recordedErrors = [];
    let pipeline = null;

    try {
      pipeline = device.createRenderPipeline(compileDescriptor);
    } catch (err) {
      if (!canRetryAutoLayout) {
        recordedErrors.push({ err, recovered: false });
        return {
          pipeline: null,
          recovered: false,
          recordedErrors,
          quarantineError: err,
          throwError: err,
        };
      }
      const retryDescriptor = buildAutoLayoutRetryDescriptor(compileDescriptor);
      try {
        pipeline = device.createRenderPipeline(retryDescriptor);
      } catch (retryErr) {
        recordedErrors.push({ err, recovered: false });
        recordedErrors.push({ err: retryErr, recovered: false });
        return {
          pipeline: null,
          recovered: false,
          recordedErrors,
          quarantineError: retryErr,
          throwError: retryErr,
        };
      }
      if (!pipeline) {
        const emptyErr = new Error(emptyMessage);
        recordedErrors.push({ err, recovered: false });
        recordedErrors.push({ err: emptyErr, recovered: false });
        return {
          pipeline: null,
          recovered: false,
          recordedErrors,
          quarantineError: emptyErr,
          throwError: null,
        };
      }
      recordedErrors.push({ err, recovered: true });
      return {
        pipeline,
        recovered: true,
        recordedErrors,
        quarantineError: null,
        throwError: null,
      };
    }

    if (!pipeline) {
      const emptyErr = new Error(emptyMessage);
      if (canRetryAutoLayout && retryOnEmpty) {
        const retryDescriptor = buildAutoLayoutRetryDescriptor(compileDescriptor);
        try {
          pipeline = device.createRenderPipeline(retryDescriptor);
        } catch (retryErr) {
          recordedErrors.push({ err: emptyErr, recovered: false });
          recordedErrors.push({ err: retryErr, recovered: false });
          return {
            pipeline: null,
            recovered: false,
            recordedErrors,
            quarantineError: retryErr,
            throwError: retryErr,
          };
        }
        if (pipeline) {
          recordedErrors.push({ err: emptyErr, recovered: true });
          return {
            pipeline,
            recovered: true,
            recordedErrors,
            quarantineError: null,
            throwError: null,
          };
        }
      }
      recordedErrors.push({ err: emptyErr, recovered: false });
      return {
        pipeline: null,
        recovered: false,
        recordedErrors,
        quarantineError: emptyErr,
        throwError: null,
      };
    }

    return {
      pipeline,
      recovered: false,
      recordedErrors,
      quarantineError: null,
      throwError: null,
    };
  }

  /**
   * Asynchronously execute `device.createRenderPipelineAsync(compileDescriptor)` with optional
   * WebGPU/Dawn/Tint `layout: "auto"` retry recovery on rejection.
   *
   * @param {GPUDevice} device
   * @param {GPURenderPipelineDescriptor} compileDescriptor
   * @param {{ canRetryAutoLayout?: boolean, emptyMessage?: string }} [options]
   * @returns {Promise<{
   *   pipeline: GPURenderPipeline | null,
   *   recovered: boolean,
   *   recordedErrors: Array<{ err: unknown, recovered: boolean }>,
   *   quarantineError: unknown | null,
   *   throwError: unknown | null,
   * }>} 
   */
  function createRenderPipelineWithRetryAsync(device, compileDescriptor, options = {}) {
    const canRetryAutoLayout = Boolean(options && options.canRetryAutoLayout);
    const emptyMessage =
      options && typeof options.emptyMessage === 'string' && options.emptyMessage.length > 0
        ? options.emptyMessage
        : 'createRenderPipelineAsync returned empty pipeline';

    const invokeCreateAsync = (desc) => {
      try {
        return Promise.resolve(device.createRenderPipelineAsync(desc));
      } catch (syncErr) {
        return Promise.reject(syncErr);
      }
    };

    return invokeCreateAsync(compileDescriptor).then(
      (pipeline) => {
        if (!pipeline) {
          const emptyErr = new Error(emptyMessage);
          return {
            pipeline: null,
            recovered: false,
            recordedErrors: [{ err: emptyErr, recovered: false }],
            quarantineError: emptyErr,
            throwError: null,
          };
        }
        return {
          pipeline,
          recovered: false,
          recordedErrors: [],
          quarantineError: null,
          throwError: null,
        };
      },
      (err) => {
        if (!canRetryAutoLayout) {
          return {
            pipeline: null,
            recovered: false,
            recordedErrors: [{ err, recovered: false }],
            quarantineError: err,
            throwError: err,
          };
        }
        const retryDescriptor = buildAutoLayoutRetryDescriptor(compileDescriptor);
        return invokeCreateAsync(retryDescriptor).then(
          (recoveredPipeline) => {
            if (!recoveredPipeline) {
              const emptyErr = new Error(emptyMessage);
              return {
                pipeline: null,
                recovered: false,
                recordedErrors: [
                  { err, recovered: false },
                  { err: emptyErr, recovered: false },
                ],
                quarantineError: emptyErr,
                throwError: null,
              };
            }
            return {
              pipeline: recoveredPipeline,
              recovered: true,
              recordedErrors: [{ err, recovered: true }],
              quarantineError: null,
              throwError: null,
            };
          },
          (retryErr) => ({
            pipeline: null,
            recovered: false,
            recordedErrors: [
              { err, recovered: false },
              { err: retryErr, recovered: false },
            ],
            quarantineError: retryErr,
            throwError: retryErr,
          })
        );
      }
    );
  }

  // --- VS<->PS Inter-Stage Compatibility Analyzer & Patcher (P1 #9) ---
  // Resolves WebGPU (Dawn/Tint) createRenderPipeline validation failures caused by:
  //   1. @interpolate(flat) / @interpolate(linear|perspective, ...) mismatches between VS & PS
  //   2. Missing VS @location(N) outputs read by PS
  //   3. Integer VS @location(N) outputs missing required @interpolate(flat)
  //   4. Inter-stage vector component / scalar type mismatches (e.g. vec2<f32> vs vec4<f32>, u32 vs f32)

  const WGSL_SHORTHAND_TYPES = Object.freeze({
    vec2f: { canonical: 'vec2<f32>', scalar: 'f32', components: 2, isInteger: false },
    vec3f: { canonical: 'vec3<f32>', scalar: 'f32', components: 3, isInteger: false },
    vec4f: { canonical: 'vec4<f32>', scalar: 'f32', components: 4, isInteger: false },
    vec2h: { canonical: 'vec2<f16>', scalar: 'f16', components: 2, isInteger: false },
    vec3h: { canonical: 'vec3<f16>', scalar: 'f16', components: 3, isInteger: false },
    vec4h: { canonical: 'vec4<f16>', scalar: 'f16', components: 4, isInteger: false },
    vec2i: { canonical: 'vec2<i32>', scalar: 'i32', components: 2, isInteger: true },
    vec3i: { canonical: 'vec3<i32>', scalar: 'i32', components: 3, isInteger: true },
    vec4i: { canonical: 'vec4<i32>', scalar: 'i32', components: 4, isInteger: true },
    vec2u: { canonical: 'vec2<u32>', scalar: 'u32', components: 2, isInteger: true },
    vec3u: { canonical: 'vec3<u32>', scalar: 'u32', components: 3, isInteger: true },
    vec4u: { canonical: 'vec4<u32>', scalar: 'u32', components: 4, isInteger: true },
  });

  const WGSL_SCALAR_TYPES = Object.freeze({
    f32: { canonical: 'f32', scalar: 'f32', components: 1, isInteger: false },
    f16: { canonical: 'f16', scalar: 'f16', components: 1, isInteger: false },
    i32: { canonical: 'i32', scalar: 'i32', components: 1, isInteger: true },
    u32: { canonical: 'u32', scalar: 'u32', components: 1, isInteger: true },
  });

  const WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE = Object.freeze({
    type: 'perspective',
    sampling: 'center',
    effectiveSampling: 'center',
    explicit: false,
    canonical: 'perspective,center',
    wgslAttr: null,
  });

  const WGSL_DEFAULT_INTERPOLATE_FLAT = Object.freeze({
    type: 'flat',
    sampling: null,
    effectiveSampling: 'first',
    explicit: true,
    canonical: 'flat,first',
    wgslAttr: '@interpolate(flat)',
  });

  // Pre-built constant maps for zero-alloc IO type and @interpolate(...) lookups.
  const WGSL_IO_TYPE_MAP = new Map();
  for (const [k, v] of Object.entries(WGSL_SCALAR_TYPES)) {
    const frozen = Object.freeze(v);
    WGSL_IO_TYPE_MAP.set(k, frozen);
  }
  for (const [k, v] of Object.entries(WGSL_SHORTHAND_TYPES)) {
    const frozen = Object.freeze(v);
    WGSL_IO_TYPE_MAP.set(k, frozen);
    WGSL_IO_TYPE_MAP.set(frozen.canonical, frozen);
  }

  const WGSL_INTERPOLATE_FLAT_FIRST = Object.freeze({
    type: 'flat',
    sampling: 'first',
    effectiveSampling: 'first',
    explicit: true,
    canonical: 'flat,first',
    wgslAttr: '@interpolate(flat, first)',
  });
  const WGSL_INTERPOLATE_FLAT_EITHER = Object.freeze({
    type: 'flat',
    sampling: 'either',
    effectiveSampling: 'either',
    explicit: true,
    canonical: 'flat,either',
    wgslAttr: '@interpolate(flat, either)',
  });
  const WGSL_INTERPOLATE_LINEAR_CENTER = Object.freeze({
    type: 'linear',
    sampling: 'center',
    effectiveSampling: 'center',
    explicit: true,
    canonical: 'linear,center',
    wgslAttr: '@interpolate(linear)',
  });
  const WGSL_INTERPOLATE_LINEAR_CENTROID = Object.freeze({
    type: 'linear',
    sampling: 'centroid',
    effectiveSampling: 'centroid',
    explicit: true,
    canonical: 'linear,centroid',
    wgslAttr: '@interpolate(linear, centroid)',
  });
  const WGSL_INTERPOLATE_LINEAR_SAMPLE = Object.freeze({
    type: 'linear',
    sampling: 'sample',
    effectiveSampling: 'sample',
    explicit: true,
    canonical: 'linear,sample',
    wgslAttr: '@interpolate(linear, sample)',
  });
  const WGSL_INTERPOLATE_PERSPECTIVE_CENTER = Object.freeze({
    type: 'perspective',
    sampling: 'center',
    effectiveSampling: 'center',
    explicit: true,
    canonical: 'perspective,center',
    wgslAttr: null,
  });
  const WGSL_INTERPOLATE_PERSPECTIVE_CENTROID = Object.freeze({
    type: 'perspective',
    sampling: 'centroid',
    effectiveSampling: 'centroid',
    explicit: true,
    canonical: 'perspective,centroid',
    wgslAttr: '@interpolate(perspective, centroid)',
  });
  const WGSL_INTERPOLATE_PERSPECTIVE_SAMPLE = Object.freeze({
    type: 'perspective',
    sampling: 'sample',
    effectiveSampling: 'sample',
    explicit: true,
    canonical: 'perspective,sample',
    wgslAttr: '@interpolate(perspective, sample)',
  });
  const WGSL_INTERPOLATE_PRESETS = new Map([
    ['flat', WGSL_DEFAULT_INTERPOLATE_FLAT],
    ['flat, first', WGSL_INTERPOLATE_FLAT_FIRST],
    ['flat,first', WGSL_INTERPOLATE_FLAT_FIRST],
    ['flat, either', WGSL_INTERPOLATE_FLAT_EITHER],
    ['flat,either', WGSL_INTERPOLATE_FLAT_EITHER],
    ['linear', WGSL_INTERPOLATE_LINEAR_CENTER],
    ['linear, center', WGSL_INTERPOLATE_LINEAR_CENTER],
    ['linear,center', WGSL_INTERPOLATE_LINEAR_CENTER],
    ['linear, centroid', WGSL_INTERPOLATE_LINEAR_CENTROID],
    ['linear,centroid', WGSL_INTERPOLATE_LINEAR_CENTROID],
    ['linear, sample', WGSL_INTERPOLATE_LINEAR_SAMPLE],
    ['linear,sample', WGSL_INTERPOLATE_LINEAR_SAMPLE],
    ['perspective', WGSL_INTERPOLATE_PERSPECTIVE_CENTER],
    ['perspective, center', WGSL_INTERPOLATE_PERSPECTIVE_CENTER],
    ['perspective,center', WGSL_INTERPOLATE_PERSPECTIVE_CENTER],
    ['perspective, centroid', WGSL_INTERPOLATE_PERSPECTIVE_CENTROID],
    ['perspective,centroid', WGSL_INTERPOLATE_PERSPECTIVE_CENTROID],
    ['perspective, sample', WGSL_INTERPOLATE_PERSPECTIVE_SAMPLE],
    ['perspective,sample', WGSL_INTERPOLATE_PERSPECTIVE_SAMPLE],
  ]);

  function stripWgslCommentsPreservingLength(src) {
    if (typeof src !== 'string' || src.length === 0) {
      return '';
    }
    const firstLine = src.indexOf('//');
    const firstBlock = src.indexOf('/*');
    if (firstLine === -1 && firstBlock === -1) {
      return src;
    }
    const len = src.length;
    const chunks = [];
    let chunkStart = 0;
    let i =
      firstLine === -1
        ? firstBlock
        : firstBlock === -1
          ? firstLine
          : firstLine < firstBlock
            ? firstLine
            : firstBlock;
    while (i < len) {
      const ch = src.charCodeAt(i);
      const next = i + 1 < len ? src.charCodeAt(i + 1) : 0;
      // Line comment: // ... \n
      if (ch === 47 && next === 47) {
        if (i > chunkStart) {
          chunks.push(src.slice(chunkStart, i));
        }
        const commentStart = i;
        i += 2;
        while (i < len && src.charCodeAt(i) !== 10 && src.charCodeAt(i) !== 13) {
          i += 1;
        }
        chunks.push(' '.repeat(i - commentStart));
        chunkStart = i;
        continue;
      }
      // Nested block comment: /* ... */
      if (ch === 47 && next === 42) {
        if (i > chunkStart) {
          chunks.push(src.slice(chunkStart, i));
        }
        let depth = 1;
        let runStart = i;
        i += 2;
        while (i < len && depth > 0) {
          const c = src.charCodeAt(i);
          const n = i + 1 < len ? src.charCodeAt(i + 1) : 0;
          if (c === 47 && n === 42) {
            depth += 1;
            i += 2;
          } else if (c === 42 && n === 47) {
            depth -= 1;
            i += 2;
          } else if (c === 10 || c === 13) {
            if (i > runStart) {
              chunks.push(' '.repeat(i - runStart));
            }
            chunks.push(src[i]);
            i += 1;
            runStart = i;
          } else {
            i += 1;
          }
        }
        if (i > runStart) {
          chunks.push(' '.repeat(i - runStart));
        }
        chunkStart = i;
        continue;
      }
      const nextSlash = src.indexOf('/', i + 1);
      if (nextSlash === -1) {
        break;
      }
      i = nextSlash;
    }
    if (chunkStart < len) {
      chunks.push(src.slice(chunkStart));
    }
    return chunks.join('');
  }

  function findMatchingDelimiter(str, openIdx, openCode, closeCode) {
    const len = str.length;
    if (openIdx < 0 || openIdx >= len || str.charCodeAt(openIdx) !== openCode) {
      return -1;
    }
    const openCh = String.fromCharCode(openCode);
    const closeCh = String.fromCharCode(closeCode);
    let depth = 1;
    let pos = openIdx + 1;
    let nextOpen = str.indexOf(openCh, pos);
    let nextClose = str.indexOf(closeCh, pos);
    while (nextClose !== -1) {
      if (nextOpen !== -1 && nextOpen < nextClose) {
        depth += 1;
        nextOpen = str.indexOf(openCh, nextOpen + 1);
      } else {
        depth -= 1;
        if (depth === 0) {
          return nextClose;
        }
        nextClose = str.indexOf(closeCh, nextClose + 1);
      }
    }
    return -1;
  }

  function splitTopLevelCommas(str, baseOffset) {
    const items = [];
    const len = str.length;
    let paren = 0;
    let angle = 0;
    let brace = 0;
    let bracket = 0;
    let segStart = 0;

    const pushSeg = (rawStart, rawEnd) => {
      let s = rawStart;
      let e = rawEnd;
      while (s < e && isWsCharCode(str.charCodeAt(s))) s += 1;
      while (e > s && isWsCharCode(str.charCodeAt(e - 1))) e -= 1;
      if (e > s) {
        items.push({
          text: str.slice(s, e),
          start: baseOffset + s,
          end: baseOffset + e,
        });
      }
    };

    for (let i = 0; i < len; i += 1) {
      const ch = str.charCodeAt(i);
      if (ch === 40 /* '(' */) paren += 1;
      else if (ch === 41 /* ')' */ && paren > 0) paren -= 1;
      else if (ch === 60 /* '<' */) angle += 1;
      else if (ch === 62 /* '>' */ && angle > 0) angle -= 1;
      else if (ch === 123 /* '{' */) brace += 1;
      else if (ch === 125 /* '}' */ && brace > 0) brace -= 1;
      else if (ch === 91 /* '[' */) bracket += 1;
      else if (ch === 93 /* ']' */ && bracket > 0) bracket -= 1;
      else if (ch === 44 /* ',' */ && paren === 0 && angle === 0 && brace === 0 && bracket === 0) {
        pushSeg(segStart, i);
        segStart = i + 1;
      }
    }
    pushSeg(segStart, len);
    return items;
  }

  function parseWgslIoType(rawType) {
    if (typeof rawType !== 'string' || rawType.length === 0) {
      return null;
    }
    const direct = WGSL_IO_TYPE_MAP.get(rawType);
    if (direct !== undefined) {
      return direct;
    }
    const cleaned = rawType.trim().replace(RE_TRIM_TYPE_END, '').trim();
    if (cleaned.length === 0) {
      return null;
    }
    const mapped = WGSL_IO_TYPE_MAP.get(cleaned);
    if (mapped !== undefined) {
      return mapped;
    }
    const vecMatch = RE_VEC_IO_TYPE.exec(cleaned);
    if (vecMatch) {
      const canonical = `vec${vecMatch[1]}<${vecMatch[2]}>`;
      const known = WGSL_IO_TYPE_MAP.get(canonical);
      if (known !== undefined) {
        return known;
      }
      const components = Number(vecMatch[1]);
      const scalar = vecMatch[2];
      return {
        canonical,
        scalar,
        components,
        isInteger: scalar === 'i32' || scalar === 'u32',
      };
    }
    return null;
  }

  function wgslScalarZero(scalar) {
    if (scalar === 'u32') return '0u';
    if (scalar === 'i32') return '0i';
    if (scalar === 'f16') return '0.0h';
    return '0.0';
  }

  function wgslZeroLiteral(typeInfo) {
    if (!typeInfo) {
      return 'vec4<f32>(0.0)';
    }
    const z = wgslScalarZero(typeInfo.scalar);
    if (typeInfo.components === 1) {
      return z;
    }
    return `${typeInfo.canonical}(${z})`;
  }

  function parseWgslInterpolate(rawArgs) {
    if (typeof rawArgs !== 'string' || rawArgs.length === 0) {
      return WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
    }
    const preset = WGSL_INTERPOLATE_PRESETS.get(rawArgs);
    if (preset !== undefined) {
      return preset;
    }
    const trimmed = rawArgs.trim();
    if (trimmed.length === 0) {
      return WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
    }
    const trimmedPreset = WGSL_INTERPOLATE_PRESETS.get(trimmed);
    if (trimmedPreset !== undefined) {
      return trimmedPreset;
    }
    const parts = trimmed
      .split(',')
      .map((p) => p.trim().toLowerCase())
      .filter((p) => p.length > 0);
    if (parts.length === 0) {
      return WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
    }
    const type = parts[0];
    const sampling = parts.length > 1 ? parts[1] : null;
    if (type === 'flat') {
      if (sampling === null) return WGSL_DEFAULT_INTERPOLATE_FLAT;
      if (sampling === 'first') return WGSL_INTERPOLATE_FLAT_FIRST;
      if (sampling === 'either') return WGSL_INTERPOLATE_FLAT_EITHER;
      return {
        type: 'flat',
        sampling,
        effectiveSampling: sampling,
        explicit: true,
        canonical: `flat,${sampling}`,
        wgslAttr: `@interpolate(flat, ${sampling})`,
      };
    }
    if (type === 'linear') {
      const effectiveSampling = sampling || 'center';
      if (effectiveSampling === 'center') return WGSL_INTERPOLATE_LINEAR_CENTER;
      if (effectiveSampling === 'centroid') return WGSL_INTERPOLATE_LINEAR_CENTROID;
      if (effectiveSampling === 'sample') return WGSL_INTERPOLATE_LINEAR_SAMPLE;
      return {
        type: 'linear',
        sampling: effectiveSampling,
        effectiveSampling,
        explicit: true,
        canonical: `linear,${effectiveSampling}`,
        wgslAttr: `@interpolate(linear, ${effectiveSampling})`,
      };
    }
    if (type === 'perspective') {
      const effectiveSampling = sampling || 'center';
      if (effectiveSampling === 'center') return WGSL_INTERPOLATE_PERSPECTIVE_CENTER;
      if (effectiveSampling === 'centroid') return WGSL_INTERPOLATE_PERSPECTIVE_CENTROID;
      if (effectiveSampling === 'sample') return WGSL_INTERPOLATE_PERSPECTIVE_SAMPLE;
      return {
        type: 'perspective',
        sampling: effectiveSampling,
        effectiveSampling,
        explicit: true,
        canonical: `perspective,${effectiveSampling}`,
        wgslAttr: `@interpolate(perspective, ${effectiveSampling})`,
      };
    }
    return {
      type,
      sampling,
      effectiveSampling: sampling || 'center',
      explicit: true,
      canonical: sampling ? `${type},${sampling}` : type,
      wgslAttr: sampling ? `@interpolate(${type}, ${sampling})` : `@interpolate(${type})`,
    };
  }

  function parseIoAttributes(strippedText, baseOffset) {
    if (strippedText.indexOf('@') === -1) {
      return {
        attrs: EMPTY_ATTRS,
        location: null,
        locationAttrSpan: null,
        interpolate: WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE,
        interpolateAttrSpan: null,
        builtin: null,
        builtinAttrSpan: null,
        remainder: strippedText.trim(),
      };
    }
    const attrs = [];
    let location = null;
    let locationAttrSpan = null;
    let interpolate = WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
    let interpolateAttrSpan = null;
    let builtin = null;
    let builtinAttrSpan = null;

    let idx = 0;
    const len = strippedText.length;
    while (idx < len) {
      RE_WGSL_ATTR.lastIndex = idx;
      const m = RE_WGSL_ATTR.exec(strippedText);
      if (!m) break;
      const start = m.index;
      const name = m[1];
      let end = start + m[0].length;
      let args = null;
      if (strippedText.charCodeAt(end - 1) === 40 /* '(' */) {
        const closeParen = findMatchingDelimiter(strippedText, end - 1, 40, 41);
        if (closeParen === -1) {
          idx = end;
          continue;
        }
        args = strippedText.slice(end, closeParen).trim();
        end = closeParen + 1;
      }
      attrs.push({ name, args, start: baseOffset + start, end: baseOffset + end, relStart: start, relEnd: end });
      if (name === 'location' && args !== null) {
        const cleanedArgs = args.indexOf(',') !== -1 ? args.replace(RE_TRAILING_COMMA, '').trim() : args;
        const locMatch = RE_LOC_INDEX.exec(cleanedArgs);
        if (locMatch) {
          const parsedLoc =
            locMatch[1] !== undefined ? parseInt(locMatch[1], 16) : parseInt(locMatch[2], 10);
          if (Number.isInteger(parsedLoc) && parsedLoc >= 0 && parsedLoc <= 0xffffffff) {
            location = parsedLoc;
            locationAttrSpan = { start: baseOffset + start, end: baseOffset + end };
          }
        }
      } else if (name === 'interpolate' && args !== null) {
        interpolate = parseWgslInterpolate(args);
        interpolateAttrSpan = { start: baseOffset + start, end: baseOffset + end };
      } else if (name === 'builtin' && args !== null) {
        builtin = args.indexOf(',') !== -1 ? args.replace(RE_TRAILING_COMMA, '').trim() : args;
        builtinAttrSpan = { start: baseOffset + start, end: baseOffset + end };
      }
      idx = end;
    }

    // Build text with all attributes removed to cleanly parse `name: Type` or direct return `Type`.
    let remainder = strippedText;
    if (attrs.length > 0) {
      let buf = '';
      let cursor = 0;
      for (let i = 0; i < attrs.length; i += 1) {
        buf += strippedText.slice(cursor, attrs[i].relStart);
        cursor = attrs[i].relEnd;
      }
      buf += strippedText.slice(cursor);
      remainder = buf.trim();
    } else {
      remainder = strippedText.trim();
    }

    return {
      attrs,
      location,
      locationAttrSpan,
      interpolate,
      interpolateAttrSpan,
      builtin,
      builtinAttrSpan,
      remainder,
    };
  }

  function findWgslStruct(stripped, structName) {
    if (!structName || !RE_WGSL_IDENT.test(structName)) {
      return null;
    }
    const sLen = stripped.length;
    const nLen = structName.length;
    let structStart = -1;
    let openBrace = -1;
    let searchPos = 0;
    while (searchPos < sLen) {
      const idx = stripped.indexOf('struct', searchPos);
      if (idx === -1) {
        return null;
      }
      searchPos = idx + 6;
      if (idx > 0 && isIdentCharCode(stripped.charCodeAt(idx - 1))) {
        continue;
      }
      let j = idx + 6;
      if (j >= sLen || !isWsCharCode(stripped.charCodeAt(j))) {
        continue;
      }
      while (j < sLen && isWsCharCode(stripped.charCodeAt(j))) j += 1;
      if (
        j + nLen > sLen ||
        !stripped.startsWith(structName, j) ||
        (j + nLen < sLen && isIdentCharCode(stripped.charCodeAt(j + nLen)))
      ) {
        continue;
      }
      let k = j + nLen;
      while (k < sLen && isWsCharCode(stripped.charCodeAt(k))) k += 1;
      if (k < sLen && stripped.charCodeAt(k) === 123 /* '{' */) {
        structStart = idx;
        openBrace = k;
        break;
      }
    }
    if (openBrace === -1) {
      return null;
    }
    const closeBrace = findMatchingDelimiter(stripped, openBrace, 123, 125);
    if (closeBrace === -1) {
      return null;
    }
    const bodyText = stripped.slice(openBrace + 1, closeBrace);
    const rawMembers = splitTopLevelCommas(bodyText, openBrace + 1);
    const members = [];
    const locations = new Map();
    const builtins = [];

    for (let i = 0; i < rawMembers.length; i += 1) {
      const seg = rawMembers[i];
      const parsedAttrs = parseIoAttributes(seg.text, seg.start);
      const colonIdx = parsedAttrs.remainder.indexOf(':');
      if (colonIdx === -1) {
        continue;
      }
      const fieldName = parsedAttrs.remainder.slice(0, colonIdx).trim();
      const rawType = parsedAttrs.remainder.slice(colonIdx + 1).trim();
      if (!fieldName || !rawType) {
        continue;
      }
      const typeInfo = parseWgslIoType(rawType);
      const member = {
        name: fieldName,
        rawType,
        typeInfo,
        location: parsedAttrs.location,
        locationAttrSpan: parsedAttrs.locationAttrSpan,
        interpolate: parsedAttrs.interpolate,
        interpolateAttrSpan: parsedAttrs.interpolateAttrSpan,
        builtin: parsedAttrs.builtin,
        builtinAttrSpan: parsedAttrs.builtinAttrSpan,
        attrs: parsedAttrs.attrs,
        spanStart: seg.start,
        spanEnd: seg.end,
      };
      members.push(member);
      if (member.location !== null) {
        locations.set(member.location, member);
      }
      if (member.builtin !== null) {
        builtins.push(member);
      }
    }

    let lastMemberEnd = openBrace + 1;
    let hasTrailingComma = true;
    if (members.length > 0) {
      lastMemberEnd = members[members.length - 1].spanEnd;
      const commaIdx = stripped.indexOf(',', lastMemberEnd);
      hasTrailingComma = commaIdx !== -1 && commaIdx < closeBrace;
    }

    return {
      name: structName,
      structStart,
      openBrace,
      closeBrace,
      members,
      locations,
      builtins,
      lastMemberEnd,
      hasTrailingComma,
    };
  }

  function normalizeInterstageStageName(stage) {
    if (typeof stage !== 'string') return null;
    if (stage === 'vertex' || stage === 'vs') return 'vertex';
    if (stage === 'fragment' || stage === 'fs' || stage === 'ps' || stage === 'pixel') {
      return 'fragment';
    }
    const lower = stage.trim().toLowerCase();
    if (lower === 'vertex' || lower === 'vs') return 'vertex';
    if (lower === 'fragment' || lower === 'fs' || lower === 'ps' || lower === 'pixel') {
      return 'fragment';
    }
    return null;
  }

  function findStageEntryPoint(stripped, stageName, requestedEntryPoint) {
    const stageRe = stageName === 'vertex' ? RE_STAGE_VERTEX : RE_STAGE_FRAGMENT;
    stageRe.lastIndex = 0;
    let firstCandidate = null;
    let m;
    while ((m = stageRe.exec(stripped)) !== null) {
      const attrStart = m.index;
      const attrEnd = attrStart + m[0].length;
      // Advance past any sibling attributes (e.g. @early_depth_test(...)) to `fn <name>(`
      // using a sticky regex directly on `stripped` (zero full-shader string slices).
      RE_FN_AFTER_STAGE_STICKY.lastIndex = attrEnd;
      const fnMatch = RE_FN_AFTER_STAGE_STICKY.exec(stripped);
      if (!fnMatch) {
        continue;
      }
      const fnName = fnMatch[4];
      const fnStart = attrEnd + fnMatch[1].length;
      const fnNameStart = fnStart + fnMatch[2].length + fnMatch[3].length;
      const fnNameEnd = fnNameStart + fnName.length;
      const openParen = attrEnd + fnMatch[0].length - 1;
      const closeParen = findMatchingDelimiter(stripped, openParen, 40, 41);
      if (closeParen === -1) {
        continue;
      }
      // Find opening `{` of function body after `)` without slicing the rest of the shader.
      const bodyOpen = stripped.indexOf('{', closeParen + 1);
      if (bodyOpen === -1) {
        continue;
      }
      const bodyClose = findMatchingDelimiter(stripped, bodyOpen, 123, 125);
      if (bodyClose === -1) {
        continue;
      }
      const arrowIdx = stripped.indexOf('->', closeParen + 1);
      let returnTypeStart = -1;
      let returnTypeEnd = -1;
      let returnTypeText = '';
      if (arrowIdx !== -1 && arrowIdx < bodyOpen) {
        let rs = arrowIdx + 2;
        let re = bodyOpen;
        while (rs < re && isWsCharCode(stripped.charCodeAt(rs))) rs += 1;
        while (re > rs && isWsCharCode(stripped.charCodeAt(re - 1))) re -= 1;
        returnTypeStart = rs;
        returnTypeEnd = re;
        returnTypeText = stripped.slice(rs, re);
      }

      const candidate = {
        entryPoint: fnName,
        stageAttrStart: attrStart,
        stageAttrEnd: attrEnd,
        fnStart,
        fnNameStart,
        fnNameEnd,
        openParen,
        closeParen,
        returnTypeStart,
        returnTypeEnd,
        returnTypeText,
        bodyOpen,
        bodyClose,
      };
      if (requestedEntryPoint && fnName === requestedEntryPoint) {
        return candidate;
      }
      if (firstCandidate === null) {
        firstCandidate = candidate;
        if (!requestedEntryPoint) {
          return firstCandidate;
        }
      }
    }
    return firstCandidate;
  }

  /**
   * Parse the VS output or PS input inter-stage `@location(N)` / `@interpolate(...)` interface
   * from a WGSL shader string.
   *
   * @param {string} wgslCode
   * @param {'vertex' | 'vs' | 'fragment' | 'fs' | 'ps'} stage
   * @param {string | null | undefined} [entryPoint]
   * @returns {object | null}
   */
  function parseInterstageInterface(wgslCode, stage, entryPoint) {
    const stageName = normalizeInterstageStageName(stage);
    if (typeof wgslCode !== 'string' || wgslCode.length === 0 || stageName === null) {
      return null;
    }
    const stageNeedle = stageName === 'vertex' ? '@vertex' : '@fragment';
    if (wgslCode.indexOf(stageNeedle) === -1) {
      return null;
    }
    const requestedEp =
      typeof entryPoint === 'string' && entryPoint.length > 0 ? entryPoint : null;
    const epCacheKey = requestedEp || '';
    const cached = getCachedSmallInterstageParse(wgslCode, stageName, epCacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const stripped = stripWgslCommentsPreservingLength(wgslCode);
    const ep = findStageEntryPoint(stripped, stageName, requestedEp);
    if (!ep) {
      setCachedSmallInterstageParse(wgslCode, stageName, epCacheKey, null);
      return null;
    }

    const paramsText = stripped.slice(ep.openParen + 1, ep.closeParen);
    const rawParams = splitTopLevelCommas(paramsText, ep.openParen + 1);
    const params = [];
    for (let i = 0; i < rawParams.length; i += 1) {
      const seg = rawParams[i];
      const parsedAttrs = parseIoAttributes(seg.text, seg.start);
      const colonIdx = parsedAttrs.remainder.indexOf(':');
      if (colonIdx === -1) {
        continue;
      }
      const paramName = parsedAttrs.remainder.slice(0, colonIdx).trim();
      const rawType = parsedAttrs.remainder.slice(colonIdx + 1).trim();
      params.push({
        name: paramName,
        rawType,
        typeInfo: parseWgslIoType(rawType),
        location: parsedAttrs.location,
        locationAttrSpan: parsedAttrs.locationAttrSpan,
        interpolate: parsedAttrs.interpolate,
        interpolateAttrSpan: parsedAttrs.interpolateAttrSpan,
        builtin: parsedAttrs.builtin,
        builtinAttrSpan: parsedAttrs.builtinAttrSpan,
        attrs: parsedAttrs.attrs,
        spanStart: seg.start,
        spanEnd: seg.end,
      });
    }

    const locations = new Map();
    const builtins = [];
    let result;

    if (stageName === 'vertex') {
      if (!ep.returnTypeText) {
        result = {
          stage: 'vertex',
          entryPoint: ep.entryPoint,
          ep,
          params,
          returnKind: 'void',
          structName: null,
          structInfo: null,
          hasPositionalConstructor: false,
          directReturn: null,
          locations,
          builtins,
        };
        setCachedSmallInterstageParse(wgslCode, stageName, epCacheKey, result);
        return result;
      }
      const retAttrs = parseIoAttributes(ep.returnTypeText, ep.returnTypeStart);
      if (retAttrs.builtin !== null || retAttrs.location !== null) {
        const directTypeInfo = parseWgslIoType(retAttrs.remainder);
        const directEntry = {
          name: retAttrs.builtin === 'position' ? 'position' : '_pg6_ret',
          rawType: retAttrs.remainder,
          typeInfo: directTypeInfo,
          location: retAttrs.location,
          locationAttrSpan: retAttrs.locationAttrSpan,
          interpolate: retAttrs.interpolate,
          interpolateAttrSpan: retAttrs.interpolateAttrSpan,
          builtin: retAttrs.builtin,
          builtinAttrSpan: retAttrs.builtinAttrSpan,
          attrs: retAttrs.attrs,
          spanStart: ep.returnTypeStart,
          spanEnd: ep.returnTypeEnd,
        };
        if (directEntry.location !== null) {
          locations.set(directEntry.location, directEntry);
        }
        if (directEntry.builtin !== null) {
          builtins.push(directEntry);
        }
        result = {
          stage: 'vertex',
          entryPoint: ep.entryPoint,
          ep,
          params,
          returnKind: 'direct',
          structName: null,
          structInfo: null,
          hasPositionalConstructor: false,
          directReturn: directEntry,
          locations,
          builtins,
        };
        setCachedSmallInterstageParse(wgslCode, stageName, epCacheKey, result);
        return result;
      }

      const structName = retAttrs.remainder;
      const structInfo = findWgslStruct(stripped, structName);
      let hasPositionalConstructor = false;
      if (structInfo) {
        for (const [loc, member] of structInfo.locations.entries()) {
          locations.set(loc, member);
        }
        for (let i = 0; i < structInfo.builtins.length; i += 1) {
          builtins.push(structInfo.builtins[i]);
        }
        hasPositionalConstructor = hasStructPositionalCtor(stripped, structName);
      }

      result = {
        stage: 'vertex',
        entryPoint: ep.entryPoint,
        ep,
        params,
        returnKind: structInfo ? 'struct' : 'unknown',
        structName: structInfo ? structName : null,
        structInfo,
        hasPositionalConstructor,
        directReturn: null,
        locations,
        builtins,
      };
      setCachedSmallInterstageParse(wgslCode, stageName, epCacheKey, result);
      return result;
    }

    // Fragment stage: gather inputs from direct @location(N) params and input struct params.
    const inputStructs = [];
    for (let i = 0; i < params.length; i += 1) {
      const p = params[i];
      if (p.location !== null) {
        locations.set(p.location, {
          ...p,
          source: 'param',
          structName: null,
        });
      } else if (p.builtin !== null) {
        builtins.push(p);
      } else if (p.typeInfo === null && RE_WGSL_IDENT.test(p.rawType)) {
        const sInfo = findWgslStruct(stripped, p.rawType);
        if (sInfo) {
          inputStructs.push(sInfo);
          for (const [loc, member] of sInfo.locations.entries()) {
            locations.set(loc, {
              ...member,
              source: 'struct',
              structName: sInfo.name,
            });
          }
          for (let j = 0; j < sInfo.builtins.length; j += 1) {
            builtins.push(sInfo.builtins[j]);
          }
        }
      }
    }

    result = {
      stage: 'fragment',
      entryPoint: ep.entryPoint,
      ep,
      params,
      inputStructs,
      locations,
      builtins,
    };
    setCachedSmallInterstageParse(wgslCode, stageName, epCacheKey, result);
    return result;
  }

  function resolveEffectiveTargetInterpolate(psLoc) {
    if (psLoc.typeInfo && psLoc.typeInfo.isInteger) {
      return psLoc.interpolate && psLoc.interpolate.type === 'flat'
        ? psLoc.interpolate
        : WGSL_DEFAULT_INTERPOLATE_FLAT;
    }
    return psLoc.interpolate || WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
  }

  function analyzeInterstageCompatibilityFromInterfaces(vsInterface, psInterface) {
    const flatMismatches = [];
    const interpolateMismatches = [];
    const missingLocations = [];
    const typeMismatches = [];
    const integerFlatFixes = [];
    const psIntegerFlatFixes = [];

    if (!vsInterface || !psInterface) {
      return {
        compatible: true,
        needsPatch: false,
        patchSignature: null,
        flatMismatches,
        interpolateMismatches,
        missingLocations,
        typeMismatches,
        integerFlatFixes,
        psIntegerFlatFixes,
        vsInterface,
        psInterface,
      };
    }

    const handledIntegerLocs = new Set();
    const psLocKeys = Array.from(psInterface.locations.keys()).sort((a, b) => a - b);

    for (let i = 0; i < psLocKeys.length; i += 1) {
      const loc = psLocKeys[i];
      const psLoc = psInterface.locations.get(loc);
      const targetInterp = resolveEffectiveTargetInterpolate(psLoc);
      const psTypeCanonical = psLoc.typeInfo ? psLoc.typeInfo.canonical : psLoc.rawType;
      const psTypeInfo = psLoc.typeInfo;

      // Per WGSL spec §12.3.1, integer user-defined fragment inputs MUST specify @interpolate(flat).
      if (psTypeInfo && psTypeInfo.isInteger && (!psLoc.interpolate || psLoc.interpolate.type !== 'flat')) {
        psIntegerFlatFixes.push({
          location: loc,
          psType: psTypeCanonical,
          psInterpolate: psLoc.interpolate || WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE,
        });
      }

      const vsLoc = vsInterface.locations.get(loc);

      if (!vsLoc) {
        missingLocations.push({
          location: loc,
          psType: psTypeCanonical,
          psTypeInfo: psLoc.typeInfo,
          psInterpolate: targetInterp,
        });
        continue;
      }

      const vsTypeInfo = vsLoc.typeInfo;
      const vsTypeCanonical = vsTypeInfo ? vsTypeInfo.canonical : vsLoc.rawType;
      if (
        vsTypeInfo &&
        psTypeInfo &&
        (vsTypeInfo.scalar !== psTypeInfo.scalar || vsTypeInfo.components !== psTypeInfo.components)
      ) {
        typeMismatches.push({
          location: loc,
          vsType: vsTypeCanonical,
          psType: psTypeCanonical,
          vsTypeInfo,
          psTypeInfo,
          vsComponents: vsTypeInfo.components,
          psComponents: psTypeInfo.components,
          vsScalar: vsTypeInfo.scalar,
          psScalar: psTypeInfo.scalar,
          targetInterpolate: targetInterp,
        });
      }

      const vsInterp = vsLoc.interpolate || WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE;
      // Note: an integer VS output with omitted @interpolate(...) is invalid WGSL even if PS has @interpolate(flat).
      const vsNeedsExplicitIntegerFlat =
        Boolean(vsTypeInfo && vsTypeInfo.isInteger && vsInterp.type !== 'flat');
      const interpDiffers =
        vsInterp.canonical !== targetInterp.canonical || vsNeedsExplicitIntegerFlat;

      if (interpDiffers) {
        const isFlatRelated =
          vsInterp.type === 'flat' ||
          targetInterp.type === 'flat' ||
          vsNeedsExplicitIntegerFlat;
        const entry = {
          location: loc,
          vsInterpolate: vsInterp,
          psInterpolate: targetInterp,
          isFlatRelated,
        };
        interpolateMismatches.push(entry);
        if (isFlatRelated) {
          flatMismatches.push(entry);
        }
        if (vsNeedsExplicitIntegerFlat) {
          integerFlatFixes.push({
            location: loc,
            vsType: vsTypeCanonical,
          });
          handledIntegerLocs.add(loc);
        }
      }
    }

    // Also validate any VS integer @location(N) outputs not read by PS (WGSL requires @interpolate(flat)).
    const vsLocKeys = Array.from(vsInterface.locations.keys()).sort((a, b) => a - b);
    for (let i = 0; i < vsLocKeys.length; i += 1) {
      const loc = vsLocKeys[i];
      if (handledIntegerLocs.has(loc)) {
        continue;
      }
      const vsLoc = vsInterface.locations.get(loc);
      if (
        vsLoc.typeInfo &&
        vsLoc.typeInfo.isInteger &&
        (!vsLoc.interpolate || vsLoc.interpolate.type !== 'flat')
      ) {
        integerFlatFixes.push({
          location: loc,
          vsType: vsLoc.typeInfo.canonical,
        });
        const entry = {
          location: loc,
          vsInterpolate: vsLoc.interpolate || WGSL_DEFAULT_INTERPOLATE_PERSPECTIVE,
          psInterpolate: WGSL_DEFAULT_INTERPOLATE_FLAT,
          isFlatRelated: true,
        };
        interpolateMismatches.push(entry);
        flatMismatches.push(entry);
      }
    }

    const needsVsPatch =
      interpolateMismatches.length > 0 ||
      missingLocations.length > 0 ||
      typeMismatches.length > 0 ||
      integerFlatFixes.length > 0;
    const needsPatch = needsVsPatch || psIntegerFlatFixes.length > 0;

    let patchSignature = null;
    if (needsPatch) {
      const sigParts = [];
      for (let i = 0; i < interpolateMismatches.length; i += 1) {
        const m = interpolateMismatches[i];
        sigParts.push(`i:${m.location}=${m.psInterpolate.wgslAttr || 'default'}`);
      }
      for (let i = 0; i < missingLocations.length; i += 1) {
        const m = missingLocations[i];
        sigParts.push(`m:${m.location}=${m.psType}:${m.psInterpolate.wgslAttr || 'default'}`);
      }
      for (let i = 0; i < typeMismatches.length; i += 1) {
        const m = typeMismatches[i];
        sigParts.push(`t:${m.location}=${m.psType}:${m.targetInterpolate.wgslAttr || 'default'}`);
      }
      for (let i = 0; i < psIntegerFlatFixes.length; i += 1) {
        const m = psIntegerFlatFixes[i];
        sigParts.push(`pf:${m.location}=@interpolate(flat)`);
      }
      sigParts.sort();
      patchSignature = sigParts.join(';');
    }

    return {
      compatible: !needsPatch,
      needsPatch,
      needsVsPatch,
      patchSignature,
      flatMismatches,
      interpolateMismatches,
      missingLocations,
      typeMismatches,
      integerFlatFixes,
      psIntegerFlatFixes,
      vsInterface,
      psInterface,
    };
  }

  function extractStageParamArray(source, snakeKey, camelKey) {
    if (Array.isArray(source)) {
      return source;
    }
    if (source && typeof source === 'object') {
      if (Array.isArray(source[snakeKey])) return source[snakeKey];
      if (Array.isArray(source[camelKey])) return source[camelKey];
    }
    return null;
  }

  /**
   * Compute non-identity SPI_PS_INPUT_CNTL inter-stage `@location` remaps by matching
   * `ps_inputs[i].semantic_reg` against `vs_outputs[j].semantic_reg` (#2085).
   *
   * Skips unused PS inputs (`mask === 0`) and identity mappings (`psLocation === vsLocation`).
   * Accepts either raw param arrays or stage reflection records containing `vs_outputs`/`ps_inputs`.
   *
   * @param {Array<object> | object | null | undefined} vsOutputsOrReflection
   * @param {Array<object> | object | null | undefined} psInputsOrReflection
   * @returns {Array<{
   *   semanticReg: number,
   *   semantic_reg: number,
   *   psLocation: number,
   *   ps_location: number,
   *   vsLocation: number,
   *   vs_location: number,
   * }>}
   */
  function computeInterstageLocationRemaps(vsOutputsOrReflection, psInputsOrReflection) {
    const vsOutputs = extractStageParamArray(vsOutputsOrReflection, 'vs_outputs', 'vsOutputs');
    const psInputs = extractStageParamArray(psInputsOrReflection, 'ps_inputs', 'psInputs');
    if (!vsOutputs || vsOutputs.length === 0 || !psInputs || psInputs.length === 0) {
      return [];
    }

    const vsLocBySemantic = new Map();
    for (let i = 0; i < vsOutputs.length; i += 1) {
      const o = vsOutputs[i];
      if (!o || typeof o !== 'object') continue;
      const sem = o.semantic_reg !== undefined ? o.semantic_reg : o.semanticReg;
      const loc = o.location;
      if (
        !Number.isInteger(sem) ||
        sem < 0 ||
        sem > 0xff ||
        !Number.isInteger(loc) ||
        loc < 0 ||
        loc > 0xffffffff
      ) {
        continue;
      }
      if (!vsLocBySemantic.has(sem)) {
        vsLocBySemantic.set(sem, loc);
      }
    }
    if (vsLocBySemantic.size === 0) {
      return [];
    }

    const remaps = [];
    const seenPsLoc = new Set();
    for (let i = 0; i < psInputs.length; i += 1) {
      const inp = psInputs[i];
      if (!inp || typeof inp !== 'object') continue;
      if (inp.mask !== undefined && inp.mask !== null && inp.mask === 0) {
        continue;
      }
      const sem = inp.semantic_reg !== undefined ? inp.semantic_reg : inp.semanticReg;
      const psLoc = inp.location;
      if (
        !Number.isInteger(sem) ||
        sem < 0 ||
        sem > 0xff ||
        !Number.isInteger(psLoc) ||
        psLoc < 0 ||
        psLoc > 0xffffffff
      ) {
        continue;
      }
      if (seenPsLoc.has(psLoc)) {
        continue;
      }
      seenPsLoc.add(psLoc);
      const vsLoc = vsLocBySemantic.get(sem);
      if (vsLoc !== undefined && vsLoc !== psLoc) {
        remaps.push({
          semanticReg: sem,
          semantic_reg: sem,
          psLocation: psLoc,
          ps_location: psLoc,
          vsLocation: vsLoc,
          vs_location: vsLoc,
        });
      }
    }

    remaps.sort((a, b) => a.psLocation - b.psLocation);
    return remaps;
  }

  function resolveSemanticRemapsFromOptions(opts) {
    if (!opts || typeof opts !== 'object') {
      return [];
    }
    if (opts.locationRemaps instanceof Map) {
      const list = [];
      for (const [psLoc, vsLoc] of opts.locationRemaps.entries()) {
        if (
          Number.isInteger(psLoc) &&
          psLoc >= 0 &&
          psLoc <= 0xffffffff &&
          Number.isInteger(vsLoc) &&
          vsLoc >= 0 &&
          vsLoc <= 0xffffffff &&
          psLoc !== vsLoc
        ) {
          list.push({
            semanticReg: null,
            semantic_reg: null,
            psLocation: psLoc,
            ps_location: psLoc,
            vsLocation: vsLoc,
            vs_location: vsLoc,
          });
        }
      }
      list.sort((a, b) => a.psLocation - b.psLocation);
      return list;
    }
    if (Array.isArray(opts.locationRemaps)) {
      const list = [];
      const seen = new Set();
      for (let i = 0; i < opts.locationRemaps.length; i += 1) {
        const r = opts.locationRemaps[i];
        if (!r || typeof r !== 'object') continue;
        const psLoc = r.psLocation !== undefined ? r.psLocation : r.ps_location;
        const vsLoc = r.vsLocation !== undefined ? r.vsLocation : r.vs_location;
        const sem = r.semanticReg !== undefined ? r.semanticReg : r.semantic_reg;
        if (
          Number.isInteger(psLoc) &&
          psLoc >= 0 &&
          psLoc <= 0xffffffff &&
          Number.isInteger(vsLoc) &&
          vsLoc >= 0 &&
          vsLoc <= 0xffffffff &&
          psLoc !== vsLoc &&
          !seen.has(psLoc)
        ) {
          seen.add(psLoc);
          list.push({
            semanticReg: Number.isInteger(sem) ? sem : null,
            semantic_reg: Number.isInteger(sem) ? sem : null,
            psLocation: psLoc,
            ps_location: psLoc,
            vsLocation: vsLoc,
            vs_location: vsLoc,
          });
        }
      }
      list.sort((a, b) => a.psLocation - b.psLocation);
      return list;
    }
    const vsSrc =
      opts.vsOutputs !== undefined
        ? opts.vsOutputs
        : opts.vs_outputs !== undefined
          ? opts.vs_outputs
          : opts.vsReflection;
    const psSrc =
      opts.psInputs !== undefined
        ? opts.psInputs
        : opts.ps_inputs !== undefined
          ? opts.ps_inputs
          : opts.psReflection;
    return computeInterstageLocationRemaps(vsSrc, psSrc);
  }

  /**
   * Compute a deterministic FSSM `@location` remap plan purely from a parsed `psInterface`
   * without touching or retaining raw WGSL source text (enabling zero-WGSL-fetch cache hits).
   *
   * @param {object | null | undefined} psInterface
   * @param {Array<object> | Map<number, number>} remaps
   * @param {{ vsInterface?: object, vsOutputs?: Array<object> }} [options]
   * @returns {{
   *   applicable: boolean,
   *   psLocKeys: Array<number>,
   *   assignedTargets: Map<number, { targetLoc: number, semanticReg: number | null }> | null,
   *   remapsApplied: Array<{ semanticReg: number | null, psLocation: number, vsLocation: number }>,
   *   remapSignature: string | null,
   * }}
   */
  function computePsRemapPlanFromInterface(psInterface, remaps, options = {}) {
    const empty = {
      applicable: false,
      psLocKeys: [],
      assignedTargets: null,
      remapsApplied: [],
      remapSignature: null,
    };
    if (!psInterface || !(psInterface.locations instanceof Map) || psInterface.locations.size === 0 || !remaps) {
      return empty;
    }
    const opts = options && typeof options === 'object' ? options : {};
    const remapList = resolveSemanticRemapsFromOptions({ locationRemaps: remaps });
    if (remapList.length === 0) {
      return empty;
    }

    const rawRemapByPsLoc = new Map();
    for (let i = 0; i < remapList.length; i += 1) {
      const r = remapList[i];
      if (psInterface.locations.has(r.psLocation) && r.psLocation !== r.vsLocation) {
        rawRemapByPsLoc.set(r.psLocation, r);
      }
    }
    if (rawRemapByPsLoc.size === 0) {
      return empty;
    }

    const psLocKeys = Array.from(psInterface.locations.keys()).sort((a, b) => a - b);
    const assignedTargets = new Map();
    const usedTargets = new Set();
    const displacedLocs = [];

    // 1. Assign non-identity semantic remaps first (ascending psLocation, guarding duplicate targets).
    for (let i = 0; i < psLocKeys.length; i += 1) {
      const psLoc = psLocKeys[i];
      const r = rawRemapByPsLoc.get(psLoc);
      if (!r) continue;
      if (!usedTargets.has(r.vsLocation)) {
        assignedTargets.set(psLoc, { targetLoc: r.vsLocation, semanticReg: r.semanticReg });
        usedTargets.add(r.vsLocation);
      } else {
        displacedLocs.push(psLoc);
      }
    }

    // 2. Keep unmapped PS inputs at their original location unless another remapped input took it.
    for (let i = 0; i < psLocKeys.length; i += 1) {
      const psLoc = psLocKeys[i];
      if (assignedTargets.has(psLoc) || rawRemapByPsLoc.has(psLoc)) continue;
      if (!usedTargets.has(psLoc)) {
        assignedTargets.set(psLoc, { targetLoc: psLoc, semanticReg: null });
        usedTargets.add(psLoc);
      } else {
        displacedLocs.push(psLoc);
      }
    }

    // 3. Relocate any displaced PS input to the lowest free location unused by VS or PS targets.
    if (displacedLocs.length > 0) {
      const reservedLocs = new Set(usedTargets);
      if (opts.vsInterface && opts.vsInterface.locations instanceof Map) {
        for (const loc of opts.vsInterface.locations.keys()) {
          reservedLocs.add(loc);
        }
      }
      const vsOutputs = extractStageParamArray(opts.vsOutputs, 'vs_outputs', 'vsOutputs');
      if (vsOutputs) {
        for (let i = 0; i < vsOutputs.length; i += 1) {
          const o = vsOutputs[i];
          if (o && Number.isInteger(o.location) && o.location >= 0) {
            reservedLocs.add(o.location);
          }
        }
      }
      let nextFree = 0;
      for (let i = 0; i < displacedLocs.length; i += 1) {
        while (reservedLocs.has(nextFree)) {
          nextFree += 1;
        }
        assignedTargets.set(displacedLocs[i], { targetLoc: nextFree, semanticReg: null });
        usedTargets.add(nextFree);
        reservedLocs.add(nextFree);
        nextFree += 1;
      }
    }

    const remapsApplied = [];
    for (let i = 0; i < psLocKeys.length; i += 1) {
      const psLoc = psLocKeys[i];
      const assignment = assignedTargets.get(psLoc);
      if (!assignment || assignment.targetLoc === psLoc) {
        continue;
      }
      const entry = psInterface.locations.get(psLoc);
      if (!entry || !entry.locationAttrSpan) {
        continue;
      }
      remapsApplied.push({
        semanticReg: assignment.semanticReg,
        psLocation: psLoc,
        vsLocation: assignment.targetLoc,
      });
    }

    if (remapsApplied.length === 0) {
      return empty;
    }
    const remapSignature = `r:${remapsApplied.map((r) => `${r.psLocation}->${r.vsLocation}`).join(';')}`;
    return {
      applicable: true,
      psLocKeys,
      assignedTargets,
      remapsApplied,
      remapSignature,
    };
  }

  /**
   * Rewrite fragment shader input `@location(psLoc)` attributes to `@location(vsLoc)` according
   * to a semantic remap table (`SPI_PS_INPUT_CNTL`, #2085).
   *
   * Applies all edits in a single descending-offset pass so swaps/cycles (`0->1, 1->0`) never
   * clobber each other, never touches fragment outputs (`PsOut`) or comments, and leaves identity
   * mappings untouched. If a remapped input would collide with an unmapped PS input, the unmapped
   * input is relocated to the lowest unused location so the resulting WGSL stays valid.
   *
   * @param {string} psWgsl
   * @param {Array<object> | Map<number, number>} remaps
   * @param {{ psEntryPoint?: string, psInterface?: object, vsInterface?: object, vsOutputs?: Array<object> }} [options]
   * @returns {{
   *   patched: boolean,
   *   psCode: string,
   *   locationRemapFixes: number,
   *   remapsApplied: Array<{ semanticReg: number | null, psLocation: number, vsLocation: number }>,
   *   remapSignature: string | null,
   * }}
   */
  function remapPsInputLocationsWgsl(psWgsl, remaps, options = {}) {
    const noop = {
      patched: false,
      psCode: psWgsl,
      locationRemapFixes: 0,
      remapsApplied: [],
      remapSignature: null,
    };
    if (typeof psWgsl !== 'string' || psWgsl.length === 0 || !remaps) {
      return noop;
    }
    const opts = options && typeof options === 'object' ? options : {};
    const hasPreparsedPsInterface =
      opts.psInterface && opts.psInterface.locations instanceof Map;
    if (!hasPreparsedPsInterface && psWgsl.indexOf('@location') === -1) {
      return noop;
    }

    const psInterface = hasPreparsedPsInterface
      ? opts.psInterface
      : parseInterstageInterface(psWgsl, 'fragment', opts.psEntryPoint);
    if (!psInterface || psInterface.locations.size === 0) {
      return noop;
    }

    const plan = computePsRemapPlanFromInterface(psInterface, remaps, opts);
    if (!plan.applicable || plan.remapsApplied.length === 0) {
      return noop;
    }

    const edits = [];
    for (let i = 0; i < plan.remapsApplied.length; i += 1) {
      const r = plan.remapsApplied[i];
      const entry = psInterface.locations.get(r.psLocation);
      if (!entry || !entry.locationAttrSpan) {
        continue;
      }
      edits.push({
        start: entry.locationAttrSpan.start,
        end: entry.locationAttrSpan.end,
        text: `@location(${r.vsLocation})`,
      });
    }

    if (edits.length === 0) {
      return noop;
    }

    const patchedPsCode = applyTextEditsDescending(psWgsl, edits);
    if (patchedPsCode === psWgsl) {
      return noop;
    }

    return {
      patched: true,
      psCode: patchedPsCode,
      locationRemapFixes: plan.remapsApplied.length,
      remapsApplied: plan.remapsApplied,
      remapSignature: plan.remapSignature,
    };
  }

  /**
   * Build a valid fullscreen-triangle synthetic `@vertex` WGSL shader whose `@location(N)` outputs,
   * WGSL types, and `@interpolate(...)` qualifiers exactly match a paired fragment shader's inputs
   * (`#2405` null-VS fullscreen/UI/calibration pass compatibility).
   *
   * Never replaces real valid vertex shaders — intended strictly for pipelines where the VS is
   * null/missing (`vs: 0x0000000000000000`) or explicitly synthesized.
   *
   * @param {object | string | null | undefined} psInterfaceOrWgsl
   * @param {{ entryPoint?: string, psEntryPoint?: string, zeroFillLocations?: boolean }} [options]
   * @returns {{
   *   wgsl: string,
   *   entryPoint: string,
   *   locationsSynthesized: number,
   *   patchSignature: string,
   *   hasF16: boolean,
   * }}
   */
  function buildSyntheticFullscreenVertexWgsl(psInterfaceOrWgsl, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const entryPoint =
      typeof opts.entryPoint === 'string' && RE_WGSL_IDENT.test(opts.entryPoint)
        ? opts.entryPoint
        : 'vs_main';
    const zeroFillLocations = opts.zeroFillLocations === true;

    let psInterface = null;
    if (psInterfaceOrWgsl && typeof psInterfaceOrWgsl === 'object' && psInterfaceOrWgsl.locations instanceof Map) {
      psInterface = psInterfaceOrWgsl;
    } else if (typeof psInterfaceOrWgsl === 'string' && psInterfaceOrWgsl.length > 0) {
      psInterface = parseInterstageInterface(psInterfaceOrWgsl, 'fragment', opts.psEntryPoint);
    }

    const psLocKeys =
      psInterface && psInterface.locations instanceof Map
        ? Array.from(psInterface.locations.keys()).sort((a, b) => a - b)
        : [];

    const structLines = ['    @builtin(position) position: vec4<f32>,'];
    const assignLines = ['    out.position = vec4<f32>(pos, 0.0, 1.0);'];
    const sigParts = [];
    let hasF16 = false;
    let usesUv = false;

    for (let i = 0; i < psLocKeys.length; i += 1) {
      const loc = psLocKeys[i];
      if (!Number.isInteger(loc) || loc < 0) continue;
      const psLoc = psInterface.locations.get(loc);
      if (!psLoc) continue;
      const typeInfo = psLoc.typeInfo || parseWgslIoType(psLoc.rawType);
      const typeStr = typeInfo ? typeInfo.canonical : psLoc.rawType || 'vec4<f32>';
      if (typeInfo && typeInfo.scalar === 'f16') {
        hasF16 = true;
      }
      const targetInterp = resolveEffectiveTargetInterpolate(psLoc);
      const interpAttr = targetInterp && targetInterp.wgslAttr ? targetInterp.wgslAttr : null;
      const attrPart = interpAttr ? `@location(${loc}) ${interpAttr}` : `@location(${loc})`;
      const fieldName = `_pg6_synth_loc_${loc}`;
      structLines.push(`    ${attrPart} ${fieldName}: ${typeStr},`);

      let expr;
      if (!zeroFillLocations && typeInfo && typeInfo.scalar === 'f32' && typeInfo.components >= 2) {
        usesUv = true;
        if (typeInfo.components === 2) {
          expr = 'uv';
        } else if (typeInfo.components === 3) {
          expr = 'vec3<f32>(uv, 0.0)';
        } else {
          expr = 'vec4<f32>(uv.x, uv.y, 0.0, 1.0)';
        }
      } else {
        expr = wgslZeroLiteral(typeInfo);
      }
      assignLines.push(`    out.${fieldName} = ${expr};`);
      sigParts.push(`${loc}=${typeStr}:${interpAttr || 'default'}`);
    }

    const lines = [];
    if (hasF16) {
      lines.push('enable f16;');
    }
    lines.push('struct _Pg6SynthVsOut {');
    for (let i = 0; i < structLines.length; i += 1) {
      lines.push(structLines[i]);
    }
    lines.push('}');
    lines.push('');
    lines.push('@vertex');
    lines.push(`fn ${entryPoint}(@builtin(vertex_index) vid: u32) -> _Pg6SynthVsOut {`);
    lines.push('    var positions = array<vec2<f32>, 3>(');
    lines.push('        vec2<f32>(-1.0, -1.0),');
    lines.push('        vec2<f32>(3.0, -1.0),');
    lines.push('        vec2<f32>(-1.0, 3.0),');
    lines.push('    );');
    lines.push('    let pos = positions[vid % 3u];');
    if (usesUv) {
      lines.push('    let uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);');
    }
    lines.push('    var out: _Pg6SynthVsOut;');
    for (let i = 0; i < assignLines.length; i += 1) {
      lines.push(assignLines[i]);
    }
    lines.push('    return out;');
    lines.push('}');
    lines.push('');

    const patchSignature = `synth:${zeroFillLocations ? 'z:' : ''}${sigParts.join(';') || 'pos_only'}`;
    return {
      wgsl: lines.join('\n'),
      entryPoint,
      locationsSynthesized: sigParts.length,
      patchSignature,
      hasF16,
    };
  }

  /**
   * Analyze inter-stage `@location(N)`, `@interpolate(...)`, and type compatibility between
   * vertex and fragment WGSL sources, optionally checking FSSM `vs_outputs` <-> `ps_inputs`
   * semantic location remaps (`SPI_PS_INPUT_CNTL`, #2085).
   *
   * @param {string} vsWgsl
   * @param {string} psWgsl
   * @param {{
   *   vsEntryPoint?: string,
   *   psEntryPoint?: string,
   *   vsOutputs?: Array<object>,
   *   psInputs?: Array<object>,
   *   vsReflection?: object,
   *   psReflection?: object,
   *   locationRemaps?: Array<object> | Map<number, number>,
   * }} [options]
   * @returns {object}
   */
  function analyzeInterstageCompatibility(vsWgsl, psWgsl, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const vsInterface = parseInterstageInterface(vsWgsl, 'vertex', opts.vsEntryPoint);
    const psInterface = parseInterstageInterface(psWgsl, 'fragment', opts.psEntryPoint);
    const semanticRemaps = resolveSemanticRemapsFromOptions(opts);
    const psRemap =
      semanticRemaps.length > 0 && psInterface
        ? remapPsInputLocationsWgsl(psWgsl, semanticRemaps, {
            psEntryPoint: opts.psEntryPoint,
            psInterface,
            vsInterface,
            vsOutputs: opts.vsOutputs || opts.vs_outputs || opts.vsReflection,
          })
        : null;

    if (psRemap && psRemap.patched) {
      const remappedPsInterface = parseInterstageInterface(
        psRemap.psCode,
        'fragment',
        opts.psEntryPoint
      );
      const base = analyzeInterstageCompatibilityFromInterfaces(vsInterface, remappedPsInterface);
      const combinedSig = base.patchSignature
        ? `${psRemap.remapSignature}|${base.patchSignature}`
        : psRemap.remapSignature;
      return {
        ...base,
        compatible: false,
        needsPatch: true,
        patchSignature: combinedSig,
        locationRemaps: psRemap.remapsApplied,
        remapSignature: psRemap.remapSignature,
      };
    }

    return analyzeInterstageCompatibilityFromInterfaces(vsInterface, psInterface);
  }

  function emitWgslTypeAdapter(expr, fromTypeInfo, toTypeInfo) {
    if (!fromTypeInfo || !toTypeInfo) {
      return expr;
    }
    if (
      fromTypeInfo.scalar === toTypeInfo.scalar &&
      fromTypeInfo.components === toTypeInfo.components
    ) {
      return expr;
    }

    let currentExpr = expr;
    let curComponents = fromTypeInfo.components;
    const curScalar = fromTypeInfo.scalar;
    const targetComponents = toTypeInfo.components;
    const targetScalar = toTypeInfo.scalar;

    // Step 1: Adjust component count while staying in curScalar.
    if (curComponents > targetComponents) {
      const swizzle = targetComponents === 1 ? 'x' : targetComponents === 2 ? 'xy' : 'xyz';
      currentExpr = `(${currentExpr}).${swizzle}`;
      curComponents = targetComponents;
    } else if (curComponents < targetComponents) {
      const padCount = targetComponents - curComponents;
      const z = wgslScalarZero(curScalar);
      const pads = new Array(padCount).fill(z).join(', ');
      currentExpr = `vec${targetComponents}<${curScalar}>(${currentExpr}, ${pads})`;
      curComponents = targetComponents;
    }

    // Step 2: Convert scalar type when needed.
    if (curScalar !== targetScalar) {
      const both32Bit =
        (curScalar === 'f32' || curScalar === 'u32' || curScalar === 'i32') &&
        (targetScalar === 'f32' || targetScalar === 'u32' || targetScalar === 'i32');
      if (both32Bit) {
        currentExpr = `bitcast<${toTypeInfo.canonical}>(${currentExpr})`;
      } else {
        currentExpr = `${toTypeInfo.canonical}(${currentExpr})`;
      }
    }

    return currentExpr;
  }

  function pickUniqueWgslIdent(source, baseName) {
    if (!hasWgslWord(source, baseName)) {
      return baseName;
    }
    let idx = 1;
    while (hasWgslWord(source, `${baseName}_${idx}`)) {
      idx += 1;
    }
    return `${baseName}_${idx}`;
  }

  function applyTextEditsDescending(source, edits) {
    if (!edits || edits.length === 0) {
      return source;
    }
    const len = source.length;
    edits.sort((a, b) => b.start - a.start || b.end - a.end);
    let out = source;
    let lastStart = len;
    for (let i = 0; i < edits.length; i += 1) {
      const e = edits[i];
      if (!e || e.start < 0 || e.end < e.start || e.end > len || e.end > lastStart) {
        continue;
      }
      out = out.slice(0, e.start) + e.text + out.slice(e.end);
      lastStart = e.start;
    }
    return out;
  }

  function patchVsStructInPlace(vsWgsl, vsInterface, analysis) {
    const structInfo = vsInterface.structInfo;
    const edits = [];

    // 1. Update @interpolate(...) on existing struct members.
    for (let i = 0; i < analysis.interpolateMismatches.length; i += 1) {
      const mismatch = analysis.interpolateMismatches[i];
      const member = structInfo.locations.get(mismatch.location);
      if (!member) continue;
      const targetAttr = mismatch.psInterpolate ? mismatch.psInterpolate.wgslAttr : null;

      if (member.interpolateAttrSpan) {
        let start = member.interpolateAttrSpan.start;
        let end = member.interpolateAttrSpan.end;
        if (targetAttr === null) {
          // Remove @interpolate(...) and avoid leaving double spaces.
          if (end < vsWgsl.length && vsWgsl[end] === ' ') {
            end += 1;
          } else if (start > 0 && vsWgsl[start - 1] === ' ') {
            start -= 1;
          }
          edits.push({ start, end, text: '' });
        } else {
          edits.push({ start, end, text: targetAttr });
        }
      } else if (targetAttr !== null && member.locationAttrSpan) {
        edits.push({
          start: member.locationAttrSpan.end,
          end: member.locationAttrSpan.end,
          text: ` ${targetAttr}`,
        });
      }
    }

    // 2. Append missing @location(N) fields to struct VsOut (zero-initialized by WGSL `var out: VsOut` / `VsOut()`).
    if (analysis.missingLocations.length > 0) {
      const existingNames = new Set(structInfo.members.map((m) => m.name));
      const newLines = [];
      for (let i = 0; i < analysis.missingLocations.length; i += 1) {
        const miss = analysis.missingLocations[i];
        let fieldName = `_pg6_link_loc_${miss.location}`;
        let suffix = 1;
        while (existingNames.has(fieldName)) {
          fieldName = `_pg6_link_loc_${miss.location}_${suffix}`;
          suffix += 1;
        }
        existingNames.add(fieldName);
        const attrPart =
          miss.psInterpolate && miss.psInterpolate.wgslAttr
            ? `@location(${miss.location}) ${miss.psInterpolate.wgslAttr}`
            : `@location(${miss.location})`;
        newLines.push(`    ${attrPart} ${fieldName}: ${miss.psType},`);
      }

      if (structInfo.members.length > 0 && !structInfo.hasTrailingComma) {
        edits.push({
          start: structInfo.lastMemberEnd,
          end: structInfo.lastMemberEnd,
          text: ',',
        });
      }

      const beforeClose = vsWgsl.slice(Math.max(structInfo.openBrace + 1, structInfo.closeBrace - 1), structInfo.closeBrace);
      const leadingNewline = beforeClose.endsWith('\n') ? '' : '\n';
      edits.push({
        start: structInfo.closeBrace,
        end: structInfo.closeBrace,
        text: `${leadingNewline}${newLines.join('\n')}\n`,
      });
    }

    return applyTextEditsDescending(vsWgsl, edits);
  }

  function patchVsWithWrapperEntryPoint(vsWgsl, vsInterface, analysis) {
    const ep = vsInterface.ep;
    const origHelperName = pickUniqueWgslIdent(vsWgsl, `_pg6_orig_${ep.entryPoint}`);
    const wrapperStructName = pickUniqueWgslIdent(vsWgsl, '_Pg6LinkVsOut');
    const rawVarName = pickUniqueWgslIdent(vsWgsl, '_pg6_raw');
    const outVarName = pickUniqueWgslIdent(vsWgsl, '_pg6_out');

    const edits = [];

    // 1. Remove `@vertex` from original entry point so it becomes an internal helper function.
    let attrStart = ep.stageAttrStart;
    let attrEnd = ep.stageAttrEnd;
    while (attrEnd < ep.fnStart && (vsWgsl[attrEnd] === ' ' || vsWgsl[attrEnd] === '\t')) {
      attrEnd += 1;
    }
    edits.push({ start: attrStart, end: attrEnd, text: '' });

    // 2. Rename original entry point function.
    edits.push({ start: ep.fnNameStart, end: ep.fnNameEnd, text: origHelperName });

    // 3. Strip IO attributes from direct parameters of the helper function (WGSL forbids @location/@builtin on non-entry-point params).
    for (let i = 0; i < vsInterface.params.length; i += 1) {
      const p = vsInterface.params[i];
      for (let j = 0; j < p.attrs.length; j += 1) {
        const a = p.attrs[j];
        if (a.name === 'location' || a.name === 'builtin' || a.name === 'interpolate') {
          let s = a.start;
          let e = a.end;
          if (e < p.spanEnd && vsWgsl[e] === ' ') e += 1;
          edits.push({ start: s, end: e, text: '' });
        }
      }
    }

    // 4. Strip IO attributes from direct return type OR from original output struct members.
    if (vsInterface.returnKind === 'direct' && vsInterface.directReturn) {
      const dr = vsInterface.directReturn;
      for (let j = 0; j < dr.attrs.length; j += 1) {
        const a = dr.attrs[j];
        if (
          a.name === 'location' ||
          a.name === 'builtin' ||
          a.name === 'interpolate' ||
          a.name === 'invariant'
        ) {
          let s = a.start;
          let e = a.end;
          if (e < dr.spanEnd && vsWgsl[e] === ' ') e += 1;
          edits.push({ start: s, end: e, text: '' });
        }
      }
    } else if (vsInterface.returnKind === 'struct' && vsInterface.structInfo) {
      const members = vsInterface.structInfo.members;
      for (let i = 0; i < members.length; i += 1) {
        const m = members[i];
        for (let j = 0; j < m.attrs.length; j += 1) {
          const a = m.attrs[j];
          if (
            a.name === 'location' ||
            a.name === 'builtin' ||
            a.name === 'interpolate' ||
            a.name === 'invariant'
          ) {
            let s = a.start;
            let e = a.end;
            if (e < m.spanEnd && vsWgsl[e] === ' ') e += 1;
            edits.push({ start: s, end: e, text: '' });
          }
        }
      }
    }

    const transformedBase = applyTextEditsDescending(vsWgsl, edits);

    // 5. Build wrapper output struct and `@vertex` entry point forwarding all original params.
    const originalParamsVerbatim = vsWgsl.slice(ep.openParen + 1, ep.closeParen);
    const callArgs = vsInterface.params.map((p) => p.name).join(', ');
    const structLines = [];
    const assignLines = [];
    const usedFieldNames = new Set();

    const reserveName = (preferred) => {
      let name = preferred;
      let idx = 1;
      while (usedFieldNames.has(name)) {
        name = `${preferred}_${idx}`;
        idx += 1;
      }
      usedFieldNames.add(name);
      return name;
    };

    const psInterface = analysis.psInterface;
    const hasInvariantAttr = (attrs) =>
      Array.isArray(attrs) && attrs.some((a) => a.name === 'invariant');

    if (vsInterface.returnKind === 'direct' && vsInterface.directReturn) {
      const dr = vsInterface.directReturn;
      if (dr.builtin !== null) {
        const bName = reserveName(dr.builtin === 'position' ? 'position' : `_pg6_builtin_${dr.builtin}`);
        const bType = dr.typeInfo ? dr.typeInfo.canonical : dr.rawType;
        const invPrefix = hasInvariantAttr(dr.attrs) ? '@invariant ' : '';
        structLines.push(`    ${invPrefix}@builtin(${dr.builtin}) ${bName}: ${bType},`);
        assignLines.push(`    ${outVarName}.${bName} = ${rawVarName};`);
      } else if (dr.location !== null) {
        const psLoc = psInterface ? psInterface.locations.get(dr.location) : null;
        const targetTypeInfo = psLoc && psLoc.typeInfo ? psLoc.typeInfo : dr.typeInfo;
        const targetType = targetTypeInfo ? targetTypeInfo.canonical : dr.rawType;
        const targetInterp = psLoc
          ? resolveEffectiveTargetInterpolate(psLoc)
          : targetTypeInfo && targetTypeInfo.isInteger
            ? WGSL_DEFAULT_INTERPOLATE_FLAT
            : dr.interpolate;
        const attrPart =
          targetInterp && targetInterp.wgslAttr
            ? `@location(${dr.location}) ${targetInterp.wgslAttr}`
            : `@location(${dr.location})`;
        const fName = reserveName(`_pg6_loc_${dr.location}`);
        structLines.push(`    ${attrPart} ${fName}: ${targetType},`);
        assignLines.push(
          `    ${outVarName}.${fName} = ${emitWgslTypeAdapter(rawVarName, dr.typeInfo, targetTypeInfo)};`
        );
      }
    } else if (vsInterface.returnKind === 'struct' && vsInterface.structInfo) {
      const members = vsInterface.structInfo.members;
      for (let i = 0; i < members.length; i += 1) {
        const m = members[i];
        if (m.builtin !== null) {
          const bName = reserveName(m.name);
          const bType = m.typeInfo ? m.typeInfo.canonical : m.rawType;
          const invPrefix = hasInvariantAttr(m.attrs) ? '@invariant ' : '';
          structLines.push(`    ${invPrefix}@builtin(${m.builtin}) ${bName}: ${bType},`);
          assignLines.push(`    ${outVarName}.${bName} = ${rawVarName}.${m.name};`);
        } else if (m.location !== null) {
          const psLoc = psInterface ? psInterface.locations.get(m.location) : null;
          const targetTypeInfo = psLoc && psLoc.typeInfo ? psLoc.typeInfo : m.typeInfo;
          const targetType = targetTypeInfo ? targetTypeInfo.canonical : m.rawType;
          const targetInterp = psLoc
            ? resolveEffectiveTargetInterpolate(psLoc)
            : targetTypeInfo && targetTypeInfo.isInteger
              ? WGSL_DEFAULT_INTERPOLATE_FLAT
              : m.interpolate;
          const attrPart =
            targetInterp && targetInterp.wgslAttr
              ? `@location(${m.location}) ${targetInterp.wgslAttr}`
              : `@location(${m.location})`;
          const fName = reserveName(m.name);
          structLines.push(`    ${attrPart} ${fName}: ${targetType},`);
          assignLines.push(
            `    ${outVarName}.${fName} = ${emitWgslTypeAdapter(`${rawVarName}.${m.name}`, m.typeInfo, targetTypeInfo)};`
          );
        }
      }
    }

    for (let i = 0; i < analysis.missingLocations.length; i += 1) {
      const miss = analysis.missingLocations[i];
      const fName = reserveName(`_pg6_link_loc_${miss.location}`);
      const attrPart =
        miss.psInterpolate && miss.psInterpolate.wgslAttr
          ? `@location(${miss.location}) ${miss.psInterpolate.wgslAttr}`
          : `@location(${miss.location})`;
      structLines.push(`    ${attrPart} ${fName}: ${miss.psType},`);
      assignLines.push(`    ${outVarName}.${fName} = ${wgslZeroLiteral(miss.psTypeInfo)};`);
    }

    const wrapperBlock = [
      '',
      `struct ${wrapperStructName} {`,
      ...structLines,
      '}',
      '',
      '@vertex',
      `fn ${ep.entryPoint}(${originalParamsVerbatim}) -> ${wrapperStructName} {`,
      `    let ${rawVarName} = ${origHelperName}(${callArgs});`,
      `    var ${outVarName}: ${wrapperStructName};`,
      ...assignLines,
      `    return ${outVarName};`,
      '}',
      '',
    ].join('\n');

    return `${transformedBase.trimEnd()}\n${wrapperBlock}`;
  }

  /**
   * Patch a vertex shader WGSL string so its inter-stage `@location(N)` outputs,
   * `@interpolate(...)` qualifiers, and types match the paired fragment shader's inputs.
   * Returns a zero-overhead passthrough (`patched: false`) when already compatible.
   *
   * @param {string} vsWgsl
   * @param {string} psWgsl
   * @param {{ vsEntryPoint?: string, psEntryPoint?: string, analysis?: object }} [options]
   * @returns {{
   *   patched: boolean,
   *   vsCode: string,
   *   psCode: string,
   *   patchedStage: 'vertex' | null,
   *   flatFixes: number,
   *   interpolateFixes: number,
   *   missingLocationFixes: number,
   *   typeFixes: number,
   *   integerFlatFixes: number,
   *   patchSignature: string | null,
   *   analysis: object,
   * }}
   */
  function patchInterstageWgsl(vsWgsl, psWgsl, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const semanticRemaps = resolveSemanticRemapsFromOptions(opts);

    // Null / missing VS fullscreen synthesis path (#2405) when explicitly requested.
    if (
      opts.allowSyntheticNullVs === true &&
      (typeof vsWgsl !== 'string' || vsWgsl.length === 0) &&
      typeof psWgsl === 'string' &&
      psWgsl.length > 0
    ) {
      const parsedPs = opts.psInterface || parseInterstageInterface(psWgsl, 'fragment', opts.psEntryPoint);
      if (parsedPs) {
        const psRemap =
          semanticRemaps.length > 0
            ? remapPsInputLocationsWgsl(psWgsl, semanticRemaps, {
                psEntryPoint: opts.psEntryPoint,
                psInterface: parsedPs,
                vsOutputs: opts.vsOutputs || opts.vs_outputs || opts.vsReflection,
              })
            : {
                patched: false,
                psCode: psWgsl,
                locationRemapFixes: 0,
                remapsApplied: [],
                remapSignature: null,
              };
        const effectivePsCode = psRemap.patched ? psRemap.psCode : psWgsl;
        const effectivePsInterface = psRemap.patched
          ? parseInterstageInterface(effectivePsCode, 'fragment', opts.psEntryPoint) || parsedPs
          : parsedPs;
        const synth = buildSyntheticFullscreenVertexWgsl(effectivePsInterface, {
          entryPoint: opts.vsEntryPoint || 'vs_main',
          zeroFillLocations: opts.zeroFillLocations === true,
        });
        const synthVsIface = parseInterstageInterface(synth.wgsl, 'vertex', synth.entryPoint);
        const analysis = analyzeInterstageCompatibilityFromInterfaces(synthVsIface, effectivePsInterface);
        const combinedSignature = psRemap.patched
          ? `${psRemap.remapSignature}|${synth.patchSignature}`
          : synth.patchSignature;
        return {
          patched: true,
          syntheticVs: true,
          vsCode: synth.wgsl,
          psCode: effectivePsCode,
          patchedStage: psRemap.patched ? 'both' : 'vertex',
          flatFixes: 0,
          interpolateFixes: 0,
          missingLocationFixes: synth.locationsSynthesized,
          typeFixes: 0,
          integerFlatFixes: 0,
          locationRemapFixes: psRemap.locationRemapFixes,
          locationRemaps: psRemap.remapsApplied,
          patchSignature: combinedSignature,
          analysis,
        };
      }
    }

    // Fast-path: if neither VS nor PS contains `@location` and no precomputed analysis is passed,
    // no interstage location/interpolate/type patch or remap is possible.
    if (
      semanticRemaps.length === 0 &&
      !(opts.analysis && typeof opts.analysis === 'object') &&
      typeof vsWgsl === 'string' &&
      typeof psWgsl === 'string' &&
      vsWgsl.indexOf('@location') === -1 &&
      psWgsl.indexOf('@location') === -1
    ) {
      return {
        patched: false,
        vsCode: vsWgsl,
        psCode: psWgsl,
        patchedStage: null,
        flatFixes: 0,
        interpolateFixes: 0,
        missingLocationFixes: 0,
        typeFixes: 0,
        integerFlatFixes: 0,
        locationRemapFixes: 0,
        locationRemaps: [],
        patchSignature: null,
        analysis: {
          compatible: true,
          needsPatch: false,
          patchSignature: null,
          flatMismatches: [],
          interpolateMismatches: [],
          missingLocations: [],
          typeMismatches: [],
          integerFlatFixes: [],
          vsInterface: null,
          psInterface: null,
        },
      };
    }

    const parsedVsInterfaceForRemap =
      semanticRemaps.length > 0
        ? opts.vsInterface || parseInterstageInterface(vsWgsl, 'vertex', opts.vsEntryPoint)
        : null;
    const parsedPsInterfaceForRemap =
      semanticRemaps.length > 0
        ? opts.psInterface || parseInterstageInterface(psWgsl, 'fragment', opts.psEntryPoint)
        : null;
    const psRemap =
      semanticRemaps.length > 0
        ? remapPsInputLocationsWgsl(psWgsl, semanticRemaps, {
            psEntryPoint: opts.psEntryPoint,
            psInterface: parsedPsInterfaceForRemap,
            vsInterface: parsedVsInterfaceForRemap,
            vsOutputs: opts.vsOutputs || opts.vs_outputs || opts.vsReflection,
          })
        : {
            patched: false,
            psCode: psWgsl,
            locationRemapFixes: 0,
            remapsApplied: [],
            remapSignature: null,
          };

    const effectivePsCode = psRemap.patched ? psRemap.psCode : psWgsl;
    let analysis;
    if (!psRemap.patched && opts.analysis && typeof opts.analysis === 'object') {
      analysis = opts.analysis;
    } else if (parsedVsInterfaceForRemap !== null) {
      const effectivePsInterface = psRemap.patched
        ? parseInterstageInterface(effectivePsCode, 'fragment', opts.psEntryPoint)
        : parsedPsInterfaceForRemap;
      analysis = analyzeInterstageCompatibilityFromInterfaces(
        parsedVsInterfaceForRemap,
        effectivePsInterface
      );
    } else {
      analysis = analyzeInterstageCompatibility(vsWgsl, effectivePsCode, {
        vsEntryPoint: opts.vsEntryPoint,
        psEntryPoint: opts.psEntryPoint,
      });
    }

    let vsPatched = false;
    let patchedVsCode = vsWgsl;
    let flatFixes = 0;
    let interpolateFixes = 0;
    let missingLocationFixes = 0;
    let typeFixes = 0;
    let integerFlatFixes = 0;
    let psIntegerFlatFixesCount = 0;
    let vsPatchSignature = null;

    const needsVsPatch = Boolean(
      analysis &&
        (analysis.needsVsPatch !== undefined
          ? analysis.needsVsPatch
          : analysis.interpolateMismatches.length > 0 ||
            analysis.missingLocations.length > 0 ||
            analysis.typeMismatches.length > 0 ||
            analysis.integerFlatFixes.length > 0)
    );

    if (
      needsVsPatch &&
      analysis.vsInterface &&
      analysis.vsInterface.returnKind !== 'void' &&
      analysis.vsInterface.returnKind !== 'unknown'
    ) {
      const vsInterface = analysis.vsInterface;
      const canEditStructInPlace =
        vsInterface.returnKind === 'struct' &&
        vsInterface.structInfo !== null &&
        analysis.typeMismatches.length === 0 &&
        !(analysis.missingLocations.length > 0 && vsInterface.hasPositionalConstructor);

      let candidateVsCode = canEditStructInPlace
        ? patchVsStructInPlace(vsWgsl, vsInterface, analysis)
        : patchVsWithWrapperEntryPoint(vsWgsl, vsInterface, analysis);

      if (candidateVsCode !== vsWgsl) {
        // If patching introduced f16 inter-stage types into a VS without `enable f16;`, prepend it.
        const introducesF16 =
          analysis.missingLocations.some((m) => m.psTypeInfo && m.psTypeInfo.scalar === 'f16') ||
          analysis.typeMismatches.some((t) => t.psTypeInfo && t.psTypeInfo.scalar === 'f16');
        if (introducesF16) {
          const strippedPatched = stripWgslCommentsPreservingLength(candidateVsCode);
          if (!RE_ENABLE_F16.test(strippedPatched)) {
            candidateVsCode =
              candidateVsCode.charCodeAt(0) === 0xfeff
                ? `\uFEFFenable f16;\n${candidateVsCode.slice(1)}`
                : `enable f16;\n${candidateVsCode}`;
          }
        }
        vsPatched = true;
        patchedVsCode = candidateVsCode;
        flatFixes = analysis.flatMismatches.length;
        interpolateFixes = analysis.interpolateMismatches.length;
        missingLocationFixes = analysis.missingLocations.length;
        typeFixes = analysis.typeMismatches.length;
        integerFlatFixes = analysis.integerFlatFixes.length;
        vsPatchSignature = analysis.patchSignature;
      }
    }

    let finalPsCode = effectivePsCode;
    let psFlatPatched = false;
    if (
      analysis &&
      Array.isArray(analysis.psIntegerFlatFixes) &&
      analysis.psIntegerFlatFixes.length > 0 &&
      analysis.psInterface &&
      typeof effectivePsCode === 'string' &&
      effectivePsCode.length > 0
    ) {
      const candidatePsCode = patchPsIntegerFlatInPlace(
        effectivePsCode,
        analysis.psInterface,
        analysis
      );
      if (candidatePsCode !== effectivePsCode) {
        finalPsCode = candidatePsCode;
        psFlatPatched = true;
        psIntegerFlatFixesCount = analysis.psIntegerFlatFixes.length;
        integerFlatFixes += psIntegerFlatFixesCount;
      }
    }

    const psPatched = psRemap.patched || psFlatPatched;
    const patched = vsPatched || psPatched;
    if (!patched) {
      return {
        patched: false,
        vsCode: vsWgsl,
        psCode: psWgsl,
        patchedStage: null,
        flatFixes: 0,
        interpolateFixes: 0,
        missingLocationFixes: 0,
        typeFixes: 0,
        integerFlatFixes: 0,
        psIntegerFlatFixes: 0,
        locationRemapFixes: 0,
        locationRemaps: [],
        patchSignature: null,
        analysis,
      };
    }

    const analysisSig = vsPatchSignature || (psFlatPatched ? analysis.patchSignature : null);
    const combinedSignature =
      psRemap.patched && analysisSig
        ? `${psRemap.remapSignature}|${analysisSig}`
        : psRemap.patched
          ? psRemap.remapSignature
          : analysisSig;

    return {
      patched: true,
      vsCode: patchedVsCode,
      psCode: finalPsCode,
      patchedStage: vsPatched && psPatched ? 'both' : vsPatched ? 'vertex' : 'fragment',
      flatFixes,
      interpolateFixes,
      missingLocationFixes,
      typeFixes,
      integerFlatFixes,
      psIntegerFlatFixes: psIntegerFlatFixesCount,
      locationRemapFixes: psRemap.locationRemapFixes,
      locationRemaps: psRemap.remapsApplied,
      patchSignature: combinedSignature,
      analysis,
    };
  }

  function patchPsIntegerFlatInPlace(psWgsl, psInterface, analysis) {
    if (
      typeof psWgsl !== 'string' ||
      psWgsl.length === 0 ||
      !psInterface ||
      !(psInterface.locations instanceof Map) ||
      !analysis ||
      !Array.isArray(analysis.psIntegerFlatFixes) ||
      analysis.psIntegerFlatFixes.length === 0
    ) {
      return psWgsl;
    }
    const edits = [];
    for (let i = 0; i < analysis.psIntegerFlatFixes.length; i += 1) {
      const fix = analysis.psIntegerFlatFixes[i];
      const entry = psInterface.locations.get(fix.location);
      if (!entry) continue;
      if (entry.interpolateAttrSpan) {
        edits.push({
          start: entry.interpolateAttrSpan.start,
          end: entry.interpolateAttrSpan.end,
          text: '@interpolate(flat)',
        });
      } else if (entry.locationAttrSpan) {
        edits.push({
          start: entry.locationAttrSpan.end,
          end: entry.locationAttrSpan.end,
          text: ' @interpolate(flat)',
        });
      }
    }
    return applyTextEditsDescending(psWgsl, edits);
  }

  // --- Fragment MRT Output <-> Color Target Compatibility Analyzer & Patcher (#2419, #663) ---
  // Validates WebGPU fragment output types (`vec4<f32>`/`vec4<u32>`/`vec4<i32>` & component
  // counts) against render pipeline color target formats (including `rgba*uint`, `rgba*sint`,
  // `r32uint`, `rg16sint`, `rgb10a2uint`, and sparse MRT target arrays with `null` holes), and
  // losslessly adapts mismatched MRT outputs via 32-bit `bitcast<>` / component widening.

  const MRT_SPEC_F32_1 = Object.freeze({ scalar: 'f32', minComponents: 1 });
  const MRT_SPEC_F32_2 = Object.freeze({ scalar: 'f32', minComponents: 2 });
  const MRT_SPEC_F32_3 = Object.freeze({ scalar: 'f32', minComponents: 3 });
  const MRT_SPEC_F32_4 = Object.freeze({ scalar: 'f32', minComponents: 4 });
  const MRT_SPEC_U32_1 = Object.freeze({ scalar: 'u32', minComponents: 1 });
  const MRT_SPEC_U32_2 = Object.freeze({ scalar: 'u32', minComponents: 2 });
  const MRT_SPEC_U32_4 = Object.freeze({ scalar: 'u32', minComponents: 4 });
  const MRT_SPEC_I32_1 = Object.freeze({ scalar: 'i32', minComponents: 1 });
  const MRT_SPEC_I32_2 = Object.freeze({ scalar: 'i32', minComponents: 2 });
  const MRT_SPEC_I32_4 = Object.freeze({ scalar: 'i32', minComponents: 4 });

  const COLOR_TARGET_OUTPUT_SPECS = Object.freeze({
    r8unorm: MRT_SPEC_F32_1,
    r8snorm: MRT_SPEC_F32_1,
    r16unorm: MRT_SPEC_F32_1,
    r16snorm: MRT_SPEC_F32_1,
    r16float: MRT_SPEC_F32_1,
    r32float: MRT_SPEC_F32_1,
    rg8unorm: MRT_SPEC_F32_2,
    rg8snorm: MRT_SPEC_F32_2,
    rg16unorm: MRT_SPEC_F32_2,
    rg16snorm: MRT_SPEC_F32_2,
    rg16float: MRT_SPEC_F32_2,
    rg32float: MRT_SPEC_F32_2,
    rg11b10ufloat: MRT_SPEC_F32_3,
    rgba8unorm: MRT_SPEC_F32_4,
    'rgba8unorm-srgb': MRT_SPEC_F32_4,
    rgba8snorm: MRT_SPEC_F32_4,
    bgra8unorm: MRT_SPEC_F32_4,
    'bgra8unorm-srgb': MRT_SPEC_F32_4,
    rgb10a2unorm: MRT_SPEC_F32_4,
    rgba16unorm: MRT_SPEC_F32_4,
    rgba16snorm: MRT_SPEC_F32_4,
    rgba16float: MRT_SPEC_F32_4,
    rgba32float: MRT_SPEC_F32_4,
    r8uint: MRT_SPEC_U32_1,
    r16uint: MRT_SPEC_U32_1,
    r32uint: MRT_SPEC_U32_1,
    rg8uint: MRT_SPEC_U32_2,
    rg16uint: MRT_SPEC_U32_2,
    rg32uint: MRT_SPEC_U32_2,
    rgba8uint: MRT_SPEC_U32_4,
    rgba16uint: MRT_SPEC_U32_4,
    rgba32uint: MRT_SPEC_U32_4,
    rgb10a2uint: MRT_SPEC_U32_4,
    r8sint: MRT_SPEC_I32_1,
    r16sint: MRT_SPEC_I32_1,
    r32sint: MRT_SPEC_I32_1,
    rg8sint: MRT_SPEC_I32_2,
    rg16sint: MRT_SPEC_I32_2,
    rg32sint: MRT_SPEC_I32_2,
    rgba8sint: MRT_SPEC_I32_4,
    rgba16sint: MRT_SPEC_I32_4,
    rgba32sint: MRT_SPEC_I32_4,
  });

  function getColorTargetExpectedOutput(format) {
    if (typeof format !== 'string' || format.length === 0) return null;
    if (Object.prototype.hasOwnProperty.call(COLOR_TARGET_OUTPUT_SPECS, format)) {
      return COLOR_TARGET_OUTPUT_SPECS[format];
    }
    const lower = format.trim().toLowerCase();
    return Object.prototype.hasOwnProperty.call(COLOR_TARGET_OUTPUT_SPECS, lower)
      ? COLOR_TARGET_OUTPUT_SPECS[lower]
      : null;
  }

  /**
   * Parse the `@location(N)` and `@builtin(...)` outputs returned by a `@fragment` entry point.
   *
   * @param {string} wgslCode
   * @param {string | null | undefined} [entryPoint]
   * @returns {object | null}
   */
  function parseFragmentOutputs(wgslCode, entryPoint) {
    if (typeof wgslCode !== 'string' || wgslCode.length === 0) {
      return null;
    }
    if (wgslCode.indexOf('@fragment') === -1) {
      return null;
    }
    const requestedEp =
      typeof entryPoint === 'string' && entryPoint.length > 0 ? entryPoint : null;
    const epCacheKey = requestedEp || '';
    const cached = getCachedSmallInterstageParse(wgslCode, 'fragment-out', epCacheKey);
    if (cached !== undefined) {
      return cached;
    }
    const stripped = stripWgslCommentsPreservingLength(wgslCode);
    const ep = findStageEntryPoint(stripped, 'fragment', requestedEp);
    if (!ep) {
      setCachedSmallInterstageParse(wgslCode, 'fragment-out', epCacheKey, null);
      return null;
    }

    const paramsText = stripped.slice(ep.openParen + 1, ep.closeParen);
    const rawParams = splitTopLevelCommas(paramsText, ep.openParen + 1);
    const params = [];
    for (let i = 0; i < rawParams.length; i += 1) {
      const seg = rawParams[i];
      const parsedAttrs = parseIoAttributes(seg.text, seg.start);
      const colonIdx = parsedAttrs.remainder.indexOf(':');
      if (colonIdx === -1) continue;
      const paramName = parsedAttrs.remainder.slice(0, colonIdx).trim();
      const rawType = parsedAttrs.remainder.slice(colonIdx + 1).trim();
      params.push({
        name: paramName,
        rawType,
        typeInfo: parseWgslIoType(rawType),
        location: parsedAttrs.location,
        locationAttrSpan: parsedAttrs.locationAttrSpan,
        interpolate: parsedAttrs.interpolate,
        interpolateAttrSpan: parsedAttrs.interpolateAttrSpan,
        builtin: parsedAttrs.builtin,
        builtinAttrSpan: parsedAttrs.builtinAttrSpan,
        attrs: parsedAttrs.attrs,
        spanStart: seg.start,
        spanEnd: seg.end,
      });
    }

    const locations = new Map();
    const builtins = [];

    if (!ep.returnTypeText) {
      const voidRes = {
        stage: 'fragment',
        entryPoint: ep.entryPoint,
        ep,
        params,
        returnKind: 'void',
        structName: null,
        structInfo: null,
        directReturn: null,
        locations,
        builtins,
      };
      setCachedSmallInterstageParse(wgslCode, 'fragment-out', epCacheKey, voidRes);
      return voidRes;
    }

    const retAttrs = parseIoAttributes(ep.returnTypeText, ep.returnTypeStart);
    if (retAttrs.builtin !== null || retAttrs.location !== null) {
      const directTypeInfo = parseWgslIoType(retAttrs.remainder);
      const directEntry = {
        name: retAttrs.builtin || '_pg6_mrt_ret',
        rawType: retAttrs.remainder,
        typeInfo: directTypeInfo,
        location: retAttrs.location,
        locationAttrSpan: retAttrs.locationAttrSpan,
        interpolate: retAttrs.interpolate,
        interpolateAttrSpan: retAttrs.interpolateAttrSpan,
        builtin: retAttrs.builtin,
        builtinAttrSpan: retAttrs.builtinAttrSpan,
        attrs: retAttrs.attrs,
        spanStart: ep.returnTypeStart,
        spanEnd: ep.returnTypeEnd,
      };
      if (directEntry.location !== null) {
        locations.set(directEntry.location, directEntry);
      }
      if (directEntry.builtin !== null) {
        builtins.push(directEntry);
      }
      const directRes = {
        stage: 'fragment',
        entryPoint: ep.entryPoint,
        ep,
        params,
        returnKind: 'direct',
        structName: null,
        structInfo: null,
        directReturn: directEntry,
        locations,
        builtins,
      };
      setCachedSmallInterstageParse(wgslCode, 'fragment-out', epCacheKey, directRes);
      return directRes;
    }

    const structName = retAttrs.remainder;
    const structInfo = findWgslStruct(stripped, structName);
    if (structInfo) {
      for (const [loc, member] of structInfo.locations.entries()) {
        locations.set(loc, member);
      }
      for (let i = 0; i < structInfo.builtins.length; i += 1) {
        builtins.push(structInfo.builtins[i]);
      }
    }

    const structRes = {
      stage: 'fragment',
      entryPoint: ep.entryPoint,
      ep,
      params,
      returnKind: structInfo ? 'struct' : 'unknown',
      structName: structInfo ? structName : null,
      structInfo,
      directReturn: null,
      locations,
      builtins,
    };
    setCachedSmallInterstageParse(wgslCode, 'fragment-out', epCacheKey, structRes);
    return structRes;
  }

  /**
   * Analyze compatibility between a fragment shader's `@location(N)` outputs and a render
   * pipeline's `targets` array (supporting `rgba*uint`/`rgba*sint` targets and sparse `null` holes).
   *
   * @param {string | object | null | undefined} fsWgslOrOutputs
   * @param {Array<object | null | undefined> | null | undefined} targets
   * @param {{ psEntryPoint?: string }} [options]
   * @returns {object}
   */
  function analyzeFragmentTargetCompatibility(fsWgslOrOutputs, targets, options = {}) {
    const unwrittenTargets = [];
    const typeMismatches = [];

    if (!Array.isArray(targets) || targets.length === 0) {
      return {
        compatible: true,
        needsPatch: false,
        patchSignature: null,
        unwrittenTargets,
        typeMismatches,
        fsOutputs: null,
      };
    }

    let fsOutputs = null;
    if (
      fsWgslOrOutputs &&
      typeof fsWgslOrOutputs === 'object' &&
      fsWgslOrOutputs.locations instanceof Map
    ) {
      fsOutputs = fsWgslOrOutputs;
    } else if (typeof fsWgslOrOutputs === 'string' && fsWgslOrOutputs.length > 0) {
      const opts = options && typeof options === 'object' ? options : {};
      fsOutputs = parseFragmentOutputs(fsWgslOrOutputs, opts.psEntryPoint);
    }

    if (!fsOutputs || fsOutputs.returnKind === 'unknown') {
      return {
        compatible: true,
        needsPatch: false,
        patchSignature: null,
        unwrittenTargets,
        typeMismatches,
        fsOutputs,
      };
    }

    for (let i = 0; i < targets.length; i += 1) {
      const t = targets[i];
      if (!t || typeof t !== 'object') {
        // Sparse MRT hole (`null` / `undefined`) is valid regardless of shader output.
        continue;
      }
      const fsOut = fsOutputs.locations.get(i);
      const writeMask = t.writeMask !== undefined ? t.writeMask : 0xf;
      if (!fsOut) {
        if (writeMask !== 0) {
          unwrittenTargets.push({
            location: i,
            format: t.format || null,
            reason: 'unwritten',
          });
        }
        continue;
      }

      const expected = getColorTargetExpectedOutput(t.format);
      if (!expected || !fsOut.typeInfo) {
        continue;
      }

      const outType = fsOut.typeInfo;
      const scalarOk =
        expected.scalar === 'f32'
          ? outType.scalar === 'f32' || outType.scalar === 'f16'
          : outType.scalar === expected.scalar;
      const componentsOk = outType.components >= expected.minComponents;
      if (!scalarOk || !componentsOk) {
        const targetComponents = Math.max(outType.components, expected.minComponents);
        const targetScalar = scalarOk ? outType.scalar : expected.scalar;
        const targetCanonical =
          targetComponents === 1 ? targetScalar : `vec${targetComponents}<${targetScalar}>`;
        const targetTypeInfo = parseWgslIoType(targetCanonical);
        typeMismatches.push({
          location: i,
          format: t.format,
          fsType: outType.canonical,
          fsTypeInfo: outType,
          targetType: targetTypeInfo ? targetTypeInfo.canonical : targetCanonical,
          targetTypeInfo,
          expectedScalar: expected.scalar,
          minComponents: expected.minComponents,
        });
      }
    }

    const needsPatch = typeMismatches.length > 0;
    const compatible = typeMismatches.length === 0 && unwrittenTargets.length === 0;
    let patchSignature = null;
    if (needsPatch) {
      const sigParts = [];
      for (let i = 0; i < typeMismatches.length; i += 1) {
        const m = typeMismatches[i];
        sigParts.push(`mrt:${m.location}=${m.targetType}`);
      }
      patchSignature = sigParts.join(';');
    }

    return {
      compatible,
      needsPatch,
      patchSignature,
      unwrittenTargets,
      typeMismatches,
      fsOutputs,
    };
  }

  function extractEarlyDepthTestAttr(fsWgsl, ep) {
    // Strip comments preserving length so commented-out `@early_depth_test(...)` is never injected.
    const stripped = stripWgslCommentsPreservingLength(fsWgsl);
    // Check both immediately after `@fragment` (before `fn`) and immediately before `@fragment`.
    const between = stripped.slice(ep.stageAttrEnd, ep.fnStart);
    const afterMatch = RE_EARLY_DEPTH_TEST.exec(between);
    if (afterMatch) {
      return {
        raw: afterMatch[0],
        start: ep.stageAttrEnd + afterMatch.index,
        end: ep.stageAttrEnd + afterMatch.index + afterMatch[0].length,
      };
    }
    const lookbackStart = Math.max(0, ep.stageAttrStart - 96);
    const before = stripped.slice(lookbackStart, ep.stageAttrStart);
    const beforeMatch = RE_EARLY_DEPTH_TEST_TRAILING.exec(before);
    if (beforeMatch) {
      const attrText = RE_EARLY_DEPTH_TEST.exec(beforeMatch[0])[0];
      return {
        raw: attrText,
        start: lookbackStart + beforeMatch.index,
        end: lookbackStart + beforeMatch.index + attrText.length,
      };
    }
    return null;
  }

  function patchFsTargetsWithWrapperEntryPoint(fsWgsl, fsOutputs, analysis) {
    const ep = fsOutputs.ep;
    const mismatchByLoc = new Map();
    for (let i = 0; i < analysis.typeMismatches.length; i += 1) {
      const m = analysis.typeMismatches[i];
      mismatchByLoc.set(m.location, m);
    }

    const origHelperName = pickUniqueWgslIdent(fsWgsl, `_pg6_orig_${ep.entryPoint}`);
    const wrapperStructName = pickUniqueWgslIdent(fsWgsl, '_Pg6MrtPsOut');
    const rawVarName = pickUniqueWgslIdent(fsWgsl, '_pg6_raw');
    const outVarName = pickUniqueWgslIdent(fsWgsl, '_pg6_out');

    const edits = [];
    const earlyDepth = extractEarlyDepthTestAttr(fsWgsl, ep);

    // 1. Remove `@fragment` (and any `@early_depth_test(...)`) from original entry point.
    let attrStart = ep.stageAttrStart;
    let attrEnd = ep.stageAttrEnd;
    while (attrEnd < ep.fnStart && (fsWgsl[attrEnd] === ' ' || fsWgsl[attrEnd] === '\t')) {
      attrEnd += 1;
    }
    edits.push({ start: attrStart, end: attrEnd, text: '' });
    if (earlyDepth) {
      let edEnd = earlyDepth.end;
      while (edEnd < fsWgsl.length && (fsWgsl[edEnd] === ' ' || fsWgsl[edEnd] === '\t')) {
        edEnd += 1;
      }
      edits.push({ start: earlyDepth.start, end: edEnd, text: '' });
    }

    // 2. Rename original entry point function.
    edits.push({ start: ep.fnNameStart, end: ep.fnNameEnd, text: origHelperName });

    // 3. Strip IO attributes from direct parameters of the helper function.
    for (let i = 0; i < fsOutputs.params.length; i += 1) {
      const p = fsOutputs.params[i];
      for (let j = 0; j < p.attrs.length; j += 1) {
        const a = p.attrs[j];
        if (
          a.name === 'location' ||
          a.name === 'builtin' ||
          a.name === 'interpolate' ||
          a.name === 'invariant'
        ) {
          let s = a.start;
          let e = a.end;
          if (e < p.spanEnd && fsWgsl[e] === ' ') e += 1;
          edits.push({ start: s, end: e, text: '' });
        }
      }
    }

    // 4. Strip IO attributes from direct return type OR from original output struct members.
    if (fsOutputs.returnKind === 'direct' && fsOutputs.directReturn) {
      const dr = fsOutputs.directReturn;
      for (let j = 0; j < dr.attrs.length; j += 1) {
        const a = dr.attrs[j];
        if (
          a.name === 'location' ||
          a.name === 'builtin' ||
          a.name === 'interpolate' ||
          a.name === 'invariant' ||
          a.name === 'blend_src'
        ) {
          let s = a.start;
          let e = a.end;
          if (e < dr.spanEnd && fsWgsl[e] === ' ') e += 1;
          edits.push({ start: s, end: e, text: '' });
        }
      }
    } else if (fsOutputs.returnKind === 'struct' && fsOutputs.structInfo) {
      const members = fsOutputs.structInfo.members;
      for (let i = 0; i < members.length; i += 1) {
        const m = members[i];
        for (let j = 0; j < m.attrs.length; j += 1) {
          const a = m.attrs[j];
          if (
            a.name === 'location' ||
            a.name === 'builtin' ||
            a.name === 'interpolate' ||
            a.name === 'invariant' ||
            a.name === 'blend_src'
          ) {
            let s = a.start;
            let e = a.end;
            if (e < m.spanEnd && fsWgsl[e] === ' ') e += 1;
            edits.push({ start: s, end: e, text: '' });
          }
        }
      }
    }

    const transformedBase = applyTextEditsDescending(fsWgsl, edits);
    const originalParamsVerbatim = fsWgsl.slice(ep.openParen + 1, ep.closeParen);
    const callArgs = fsOutputs.params.map((p) => p.name).join(', ');
    const stageHeader = earlyDepth ? `@fragment\n${earlyDepth.raw}` : '@fragment';

    const formatBlendSrcAttr = (attrs) => {
      if (!Array.isArray(attrs)) return '';
      for (let i = 0; i < attrs.length; i += 1) {
        if (attrs[i].name === 'blend_src' && attrs[i].args !== null) {
          return ` @blend_src(${attrs[i].args})`;
        }
      }
      return '';
    };

    if (fsOutputs.returnKind === 'direct' && fsOutputs.directReturn) {
      const dr = fsOutputs.directReturn;
      const mm = dr.location !== null ? mismatchByLoc.get(dr.location) : null;
      const targetTypeInfo = mm && mm.targetTypeInfo ? mm.targetTypeInfo : dr.typeInfo;
      const targetType = targetTypeInfo ? targetTypeInfo.canonical : dr.rawType;
      const blendAttr = formatBlendSrcAttr(dr.attrs);
      const adapted = emitWgslTypeAdapter(rawVarName, dr.typeInfo, targetTypeInfo);
      const wrapperBlock = [
        '',
        stageHeader,
        `fn ${ep.entryPoint}(${originalParamsVerbatim}) -> @location(${dr.location})${blendAttr} ${targetType} {`,
        `    let ${rawVarName} = ${origHelperName}(${callArgs});`,
        `    return ${adapted};`,
        '}',
        '',
      ].join('\n');
      return `${transformedBase.trimEnd()}\n${wrapperBlock}`;
    }

    const structLines = [];
    const assignLines = [];
    const usedFieldNames = new Set();
    const reserveName = (preferred) => {
      let name = preferred;
      let idx = 1;
      while (usedFieldNames.has(name)) {
        name = `${preferred}_${idx}`;
        idx += 1;
      }
      usedFieldNames.add(name);
      return name;
    };

    const members = fsOutputs.structInfo ? fsOutputs.structInfo.members : [];
    for (let i = 0; i < members.length; i += 1) {
      const m = members[i];
      if (m.builtin !== null) {
        const bName = reserveName(m.name);
        const bType = m.typeInfo ? m.typeInfo.canonical : m.rawType;
        structLines.push(`    @builtin(${m.builtin}) ${bName}: ${bType},`);
        assignLines.push(`    ${outVarName}.${bName} = ${rawVarName}.${m.name};`);
      } else if (m.location !== null) {
        const mm = mismatchByLoc.get(m.location);
        const targetTypeInfo = mm && mm.targetTypeInfo ? mm.targetTypeInfo : m.typeInfo;
        const targetType = targetTypeInfo ? targetTypeInfo.canonical : m.rawType;
        const blendAttr = formatBlendSrcAttr(m.attrs);
        const fName = reserveName(m.name);
        structLines.push(`    @location(${m.location})${blendAttr} ${fName}: ${targetType},`);
        assignLines.push(
          `    ${outVarName}.${fName} = ${emitWgslTypeAdapter(`${rawVarName}.${m.name}`, m.typeInfo, targetTypeInfo)};`
        );
      }
    }

    const wrapperBlock = [
      '',
      `struct ${wrapperStructName} {`,
      ...structLines,
      '}',
      '',
      stageHeader,
      `fn ${ep.entryPoint}(${originalParamsVerbatim}) -> ${wrapperStructName} {`,
      `    let ${rawVarName} = ${origHelperName}(${callArgs});`,
      `    var ${outVarName}: ${wrapperStructName};`,
      ...assignLines,
      `    return ${outVarName};`,
      '}',
      '',
    ].join('\n');

    return `${transformedBase.trimEnd()}\n${wrapperBlock}`;
  }

  /**
   * Patch a fragment shader's `@location(N)` MRT output types so they match the pipeline's
   * color target formats (`rgba*uint`, `rgba*sint`, `rgba*float`/`unorm`, sparse MRT arrays)
   * using lossless 32-bit `bitcast<>` / component widening. Zero-overhead passthrough when valid.
   *
   * @param {string} fsWgsl
   * @param {Array<object | null | undefined>} targets
   * @param {{ psEntryPoint?: string, analysis?: object }} [options]
   * @returns {{
   *   patched: boolean,
   *   psCode: string,
   *   targetTypeFixes: number,
   *   patchSignature: string | null,
   *   analysis: object,
   * }}
   */
  function patchFragmentTargetsWgsl(fsWgsl, targets, options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    if (typeof fsWgsl !== 'string' || fsWgsl.length === 0 || !Array.isArray(targets) || targets.length === 0) {
      return {
        patched: false,
        psCode: fsWgsl,
        targetTypeFixes: 0,
        patchSignature: null,
        analysis: {
          compatible: true,
          needsPatch: false,
          patchSignature: null,
          unwrittenTargets: [],
          typeMismatches: [],
          fsOutputs: null,
        },
      };
    }

    const analysis =
      opts.analysis && typeof opts.analysis === 'object'
        ? opts.analysis
        : analyzeFragmentTargetCompatibility(fsWgsl, targets, { psEntryPoint: opts.psEntryPoint });

    if (
      !analysis ||
      !analysis.needsPatch ||
      !analysis.fsOutputs ||
      (analysis.fsOutputs.returnKind !== 'direct' && analysis.fsOutputs.returnKind !== 'struct')
    ) {
      return {
        patched: false,
        psCode: fsWgsl,
        targetTypeFixes: 0,
        patchSignature: null,
        analysis,
      };
    }

    const patchedPsCode = patchFsTargetsWithWrapperEntryPoint(fsWgsl, analysis.fsOutputs, analysis);
    if (patchedPsCode === fsWgsl) {
      return {
        patched: false,
        psCode: fsWgsl,
        targetTypeFixes: 0,
        patchSignature: null,
        analysis,
      };
    }

    return {
      patched: true,
      psCode: patchedPsCode,
      targetTypeFixes: analysis.typeMismatches.length,
      patchSignature: analysis.patchSignature,
      analysis,
    };
  }

  const exportedApi = {
    PIPELINE_FAILURE_REASON,
    DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES,
    DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES,
    MAX_PIPELINE_ERROR_MESSAGE_LENGTH,
    MAX_PIPELINE_ERROR_KEY_LENGTH,
    createEmptyQuarantineReasonCounts,
    classifyQuarantineReason,
    classifyPipelineErrorType,
    sanitizePipelineErrorMessage,
    formatPipelineErrorRecord,
    canRetryRenderWithAutoLayout,
    buildAutoLayoutRetryDescriptor,
    createRenderPipelineWithRetrySync,
    createRenderPipelineWithRetryAsync,
    utf8ByteLength,
    detachShortString,
    detachInterstageInterface,
    inferShaderStageHint,
    extractShaderInterstageSummary,
    removeGlobalShaderSource,
    storeGlobalShaderSourceBounded,
    setGlobalShaderSourceDirect,
    deleteGlobalShaderSourceDirect,
    setShaderModuleSummaryDirect,
    getShaderModuleReflectionDirect,
    setShaderModuleReflectionDirect,
    getModuleInterstageCacheEntry,
    setModuleInterstageCacheEntry,
    deleteModuleInterstageCacheEntry,
    recordShaderModuleWgslMetadata,
    registerShaderModuleReflection,
    getRegisteredShaderModuleReflection,
    registerShaderModuleSource,
    releaseShaderModuleSource,
    getRegisteredShaderModuleSummary,
    getRegisteredShaderModuleSource,
    parseInterstageInterface,
    analyzeInterstageCompatibilityFromInterfaces,
    extractStageParamArray,
    computeInterstageLocationRemaps,
    resolveSemanticRemapsFromOptions,
    computePsRemapPlanFromInterface,
    remapPsInputLocationsWgsl,
    buildSyntheticFullscreenVertexWgsl,
    analyzeInterstageCompatibility,
    patchInterstageWgsl,
    getColorTargetExpectedOutput,
    parseFragmentOutputs,
    analyzeFragmentTargetCompatibility,
    patchFragmentTargetsWgsl,
    resetCompatCaches,
    reset: resetCompatCaches,
    destroy: resetCompatCaches,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PipelineWgslCompat = exportedApi;
  } else if (root) {
    root.PlayGta6PipelineWgslCompat = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
