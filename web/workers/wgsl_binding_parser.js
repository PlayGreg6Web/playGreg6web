// Pure WGSL comment/string stripping, struct/array/vector type layout sizing,
// entry-point static binding reachability analysis, and group buffer minBindingSize
// extraction split out of web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6WgslBindingParser)
// and Node CommonJS (module.exports) compatible, with zero top-level lexical leaks.

(function (globalScope) {
  'use strict';

  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (globalScope && globalScope[globalKey]) {
      return globalScope[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
      } catch (_) {
        // Optional sibling unavailable in mocked worker context.
      }
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
      if (globalScope && globalScope[globalKey]) {
        return globalScope[globalKey];
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_) {
        // Optional sibling unavailable in Node context.
      }
    }
    return null;
  }

  const enums = resolveSiblingModule('PlayGta6WgpuEnumTables', './wgpu_enum_tables.js');
  const EMPTY_DYNAMIC_OFFSETS =
    enums && enums.EMPTY_DYNAMIC_OFFSETS ? enums.EMPTY_DYNAMIC_OFFSETS : Object.freeze([]);

  let pipelineCodecRef = null;
  function getPipelineCodec() {
    if (pipelineCodecRef) return pipelineCodecRef;
    pipelineCodecRef = resolveSiblingModule(
      'PlayGta6PipelinePacketCodec',
      './pipeline_packet_codec.js'
    );
    return pipelineCodecRef;
  }

  function extractBindingMinSize(entry) {
    if (!entry || typeof entry !== 'object') return 0;
    let best = 0;
    const e0 = entry.minBindingSize;
    const e1 = entry.minBindingSizeBytes;
    const e2 = entry.min_binding_size_bytes;
    const e3 = entry.min_binding_size;
    if (typeof e0 === 'number' && Number.isFinite(e0) && e0 > best) best = Math.floor(e0);
    if (typeof e1 === 'number' && Number.isFinite(e1) && e1 > best) best = Math.floor(e1);
    if (typeof e2 === 'number' && Number.isFinite(e2) && e2 > best) best = Math.floor(e2);
    if (typeof e3 === 'number' && Number.isFinite(e3) && e3 > best) best = Math.floor(e3);
    const buf = entry.buffer;
    if (buf && typeof buf === 'object') {
      const b0 = buf.minBindingSize;
      const b1 = buf.minBindingSizeBytes;
      const b2 = buf.min_binding_size_bytes;
      const b3 = buf.min_binding_size;
      if (typeof b0 === 'number' && Number.isFinite(b0) && b0 > best) best = Math.floor(b0);
      if (typeof b1 === 'number' && Number.isFinite(b1) && b1 > best) best = Math.floor(b1);
      if (typeof b2 === 'number' && Number.isFinite(b2) && b2 > best) best = Math.floor(b2);
      if (typeof b3 === 'number' && Number.isFinite(b3) && b3 > best) best = Math.floor(b3);
    }
    return best;
  }

  function synthLayoutEntryForWgslBinding(b) {
    if (!b) return null;
    const parsedMin = extractBindingMinSize(b);
    const align = b.kind === 'uniform' ? 16 : 4;
    const minBuf =
      parsedMin > 4096
        ? Math.ceil(parsedMin / align) * align
        : 4096;
    if (b.kind === 'uniform') {
      return {
        binding: b.binding,
        buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'read-only-storage') {
      return {
        binding: b.binding,
        buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'storage') {
      return {
        binding: b.binding,
        buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'sampler') {
      return {
        binding: b.binding,
        sampler: { type: b.comparison ? 'comparison' : 'filtering' },
      };
    }
    if (b.kind === 'storage-texture') {
      return {
        binding: b.binding,
        storageTexture: {
          access: b.storageAccess || b.access || 'write-only',
          format: b.storageFormat || 'rgba8unorm',
          viewDimension: b.viewDimension || '2d',
        },
      };
    }
    return {
      binding: b.binding,
      texture: {
        sampleType: b.sampleType || 'float',
        viewDimension: b.viewDimension || '2d',
        multisampled: Boolean(b.multisampled),
      },
    };
  }

  function extractReflectionGroupMinSizes(stageRefl, targetGroup, outMap) {
    if (!stageRefl || typeof stageRefl !== 'object') return;
    const groupLists =
      (Array.isArray(stageRefl.bindGroupLayouts) && stageRefl.bindGroupLayouts) ||
      (Array.isArray(stageRefl.groupLayouts) && stageRefl.groupLayouts) ||
      (Array.isArray(stageRefl.group_layouts) && stageRefl.group_layouts) ||
      null;
    if (groupLists && groupLists.length > 0) {
      let entries = null;
      for (let i = 0; i < groupLists.length; i += 1) {
        const item = groupLists[i];
        if (Array.isArray(item) && i === targetGroup) {
          entries = item;
          break;
        }
        if (
          item &&
          typeof item === 'object' &&
          Array.isArray(item.entries) &&
          (item.group === targetGroup || (item.group === undefined && i === targetGroup))
        ) {
          entries = item.entries;
          break;
        }
      }
      if (entries) {
        for (let i = 0; i < entries.length; i += 1) {
          const le = entries[i];
          if (!le || !Number.isInteger(le.binding)) continue;
          const buf = le.buffer;
          if (!buf || typeof buf !== 'object') continue;
          const minBytes = extractBindingMinSize(le);
          if (minBytes > 0) {
            const prev = outMap.get(le.binding) || 0;
            if (minBytes > prev) outMap.set(le.binding, minBytes);
          }
        }
      }
    }
    if (Array.isArray(stageRefl.bindings)) {
      for (let i = 0; i < stageRefl.bindings.length; i += 1) {
        const b = stageRefl.bindings[i];
        if (!b || !Number.isInteger(b.binding)) continue;
        const g = b.group !== undefined ? b.group : 0;
        if (g !== targetGroup) continue;
        const minBytes = extractBindingMinSize(b);
        if (minBytes > 0) {
          const prev = outMap.get(b.binding) || 0;
          if (minBytes > prev) outMap.set(b.binding, minBytes);
        }
      }
    }
  }

  // ---- WGSL comment/string stripping, type layout sizing, & entry-point static reachability ----

  const MAX_WGSL_ANALYSIS_CACHE_ENTRIES = 256;
  const MAX_WGSL_ANALYSIS_CACHE_CHARS = 262144;
  const _wgslModuleInfoCache = new Map();
  const _wgslReachableCache = new Map();
  const _wgslMinSizesByGroupCache = new Map();

  function _getBoundedWgslCache(cache, key) {
    if (!cache.has(key)) return undefined;
    const val = cache.get(key);
    if (cache.size > 1) {
      cache.delete(key);
      cache.set(key, val);
    }
    return val;
  }

  function _setBoundedWgslCache(cache, key, val) {
    if (cache.has(key)) cache.delete(key);
    cache.set(key, val);
    while (cache.size > MAX_WGSL_ANALYSIS_CACHE_ENTRIES) {
      const oldest = cache.keys().next().value;
      if (oldest === undefined) break;
      cache.delete(oldest);
    }
  }

  function isWgslWsCode(c) {
    return c === 32 || c === 9 || c === 10 || c === 13 || c === 12;
  }

  function isWgslDigitCode(c) {
    return c >= 48 && c <= 57;
  }

  function isWgslIdentStartCode(c) {
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
  }

  function isWgslIdentCharCode(c) {
    return (
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      (c >= 48 && c <= 57) ||
      c === 95
    );
  }

  function skipWgslWs(src, pos, len) {
    let i = pos;
    while (i < len && isWgslWsCode(src.charCodeAt(i))) i += 1;
    return i;
  }

  function skipWgslBalanced(src, openIdx, openCode, closeCode) {
    const len = src.length;
    if (openIdx < 0 || openIdx >= len || src.charCodeAt(openIdx) !== openCode) return -1;
    let depth = 1;
    let i = openIdx + 1;
    while (i < len && depth > 0) {
      const c = src.charCodeAt(i);
      if (c === openCode) depth += 1;
      else if (c === closeCode) {
        depth -= 1;
        if (depth === 0) return i;
      }
      i += 1;
    }
    return -1;
  }

  // Strips // line comments, nested /* ... */ block comments, and "..." / '...' string literals
  // in a single linear O(N) pass so comments/strings never create false binding or call references.
  function stripWgslCommentsAndStrings(src) {
    if (typeof src !== 'string' || src.length === 0) return '';
    if (src.indexOf('/') === -1 && src.indexOf('"') === -1 && src.indexOf("'") === -1) {
      return src;
    }
    const len = src.length;
    let out = '';
    let chunkStart = 0;
    let i = 0;
    while (i < len) {
      const c = src.charCodeAt(i);
      if (c === 47 /* '/' */ && i + 1 < len) {
        const next = src.charCodeAt(i + 1);
        if (next === 47 /* '//' */) {
          if (i > chunkStart) out += src.slice(chunkStart, i);
          i += 2;
          while (i < len && src.charCodeAt(i) !== 10 /* '\n' */) i += 1;
          out += ' ';
          chunkStart = i;
          continue;
        }
        if (next === 42 /* '/*' */) {
          if (i > chunkStart) out += src.slice(chunkStart, i);
          let depth = 1;
          i += 2;
          while (i < len && depth > 0) {
            const a = src.charCodeAt(i);
            if (a === 47 && i + 1 < len && src.charCodeAt(i + 1) === 42) {
              depth += 1;
              i += 2;
              continue;
            }
            if (a === 42 && i + 1 < len && src.charCodeAt(i + 1) === 47) {
              depth -= 1;
              i += 2;
              continue;
            }
            i += 1;
          }
          out += ' ';
          chunkStart = i;
          continue;
        }
      } else if (c === 34 /* '"' */ || c === 39 /* "'" */) {
        const quote = c;
        if (i > chunkStart) out += src.slice(chunkStart, i);
        i += 1;
        while (i < len) {
          const ch = src.charCodeAt(i);
          if (ch === 92 /* '\\' */ && i + 1 < len) {
            i += 2;
            continue;
          }
          if (ch === quote) {
            i += 1;
            break;
          }
          if (ch === 10 /* '\n' */) break;
          i += 1;
        }
        out += ' ';
        chunkStart = i;
        continue;
      }
      i += 1;
    }
    if (chunkStart === 0) return src;
    if (chunkStart < len) out += src.slice(chunkStart);
    return out;
  }

  function roundUpWgslAlign(val, align) {
    if (align <= 1) return val;
    const rem = val % align;
    return rem === 0 ? val : val + (align - rem);
  }

  function splitWgslTopLevelCommas(text) {
    const parts = [];
    let angle = 0;
    let paren = 0;
    let bracket = 0;
    let brace = 0;
    let start = 0;
    for (let i = 0; i < text.length; i += 1) {
      const c = text.charCodeAt(i);
      if (c === 60) angle += 1;
      else if (c === 62) { if (angle > 0) angle -= 1; }
      else if (c === 40) paren += 1;
      else if (c === 41) { if (paren > 0) paren -= 1; }
      else if (c === 91) bracket += 1;
      else if (c === 93) { if (bracket > 0) bracket -= 1; }
      else if (c === 123) brace += 1;
      else if (c === 125) { if (brace > 0) brace -= 1; }
      else if (c === 44 && angle === 0 && paren === 0 && bracket === 0 && brace === 0) {
        parts.push(text.slice(start, i).trim());
        start = i + 1;
      }
    }
    const tail = text.slice(start).trim();
    if (tail.length > 0) parts.push(tail);
    return parts;
  }

  function parseWgslIntExpr(expr, constMap, depth) {
    if (depth > 8 || typeof expr !== 'string') return null;
    let s = expr.trim();
    if (!s) return null;
    while (s.startsWith('(') && s.endsWith(')') && skipWgslBalanced(s, 0, 40, 41) === s.length - 1) {
      s = s.slice(1, -1).trim();
    }
    if (!s) return null;
    const litMatch = /^(?:0[xX]([0-9a-fA-F]+)|(\d+))[ui]?$/.exec(s);
    if (litMatch) {
      const val =
        litMatch[1] !== undefined ? parseInt(litMatch[1], 16) : parseInt(litMatch[2], 10);
      return Number.isSafeInteger(val) ? val : null;
    }
    if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(s)) {
      if (constMap && constMap.has(s)) {
        return parseWgslIntExpr(constMap.get(s), constMap, depth + 1);
      }
      return null;
    }
    // Simple top-level binary integer expressions: + / - then * / / then << / >>.
    let paren = 0;
    let addIdx = -1;
    let addOp = '';
    let mulIdx = -1;
    let mulOp = '';
    let shiftIdx = -1;
    let shiftOp = '';
    for (let i = 0; i < s.length; i += 1) {
      const ch = s.charCodeAt(i);
      if (ch === 40) paren += 1;
      else if (ch === 41) { if (paren > 0) paren -= 1; }
      else if (paren === 0 && i > 0) {
        if (ch === 43 || ch === 45) {
          addIdx = i;
          addOp = s[i];
        } else if (ch === 42 || ch === 47) {
          mulIdx = i;
          mulOp = s[i];
        } else if ((ch === 60 || ch === 62) && i + 1 < s.length && s.charCodeAt(i + 1) === ch) {
          shiftIdx = i;
          shiftOp = s.slice(i, i + 2);
          i += 1;
        }
      }
    }
    if (addIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, addIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(addIdx + 1), constMap, depth + 1);
      if (l === null || r === null) return null;
      return addOp === '+' ? l + r : l - r;
    }
    if (shiftIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, shiftIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(shiftIdx + 2), constMap, depth + 1);
      if (l === null || r === null || r < 0 || r > 30) return null;
      return shiftOp === '<<' ? l * Math.pow(2, r) : Math.floor(l / Math.pow(2, r));
    }
    if (mulIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, mulIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(mulIdx + 1), constMap, depth + 1);
      if (l === null || r === null) return null;
      if (mulOp === '*') return l * r;
      return r !== 0 ? Math.trunc(l / r) : null;
    }
    return null;
  }

  // Accurate WGSL type { size, align } resolver supporting scalars, vectors (including vec3
  // align=16 and shorthand vec4f/u/i/h), matrices, nested structs with @align/@size,
  // fixed/runtime arrays with balanced comma splitting, alias chains, and const lengths.
  function resolveWgslTypeLayout(typeRaw, structMap, aliasMap, constMap, depth, inUniformSpace) {
    if (depth > 16 || typeof typeRaw !== 'string') return null;
    const t = typeRaw.trim();
    if (!t) return null;
    if (
      t === 'f32' ||
      t === 'i32' ||
      t === 'u32' ||
      t === 'bool' ||
      t === 'atomic<u32>' ||
      t === 'atomic<i32>'
    ) {
      return { size: 4, align: 4 };
    }
    if (t === 'f16') return { size: 2, align: 2 };
    const vecMatch = /^vec([234])(?:<\s*(f32|i32|u32|f16)\s*>|([fiu]|h))?$/.exec(t);
    if (vecMatch) {
      const lanes = parseInt(vecMatch[1], 10);
      const scalar = vecMatch[2] || vecMatch[3] || 'f32';
      const elem = scalar === 'f16' || scalar === 'h' ? 2 : 4;
      const align = lanes === 2 ? elem * 2 : elem * 4;
      return { size: lanes * elem, align };
    }
    const matMatch = /^mat([234])x([234])(?:<\s*(f32|f16)\s*>|([fh]))?$/.exec(t);
    if (matMatch) {
      const cols = parseInt(matMatch[1], 10);
      const rows = parseInt(matMatch[2], 10);
      const scalar = matMatch[3] || matMatch[4] || 'f32';
      const elem = scalar === 'f16' || scalar === 'h' ? 2 : 4;
      const colAlign = rows === 2 ? elem * 2 : elem * 4;
      return { size: cols * colAlign, align: colAlign };
    }
    if (t.startsWith('array<') && t.endsWith('>')) {
      const inner = t.slice(6, -1).trim();
      const args = splitWgslTopLevelCommas(inner);
      if (args.length === 0) return null;
      const elemLayout = resolveWgslTypeLayout(
        args[0],
        structMap,
        aliasMap,
        constMap,
        depth + 1,
        inUniformSpace
      );
      if (!elemLayout || elemLayout.size <= 0) return null;
      const rawStride = roundUpWgslAlign(elemLayout.size, elemLayout.align);
      const stride = inUniformSpace ? roundUpWgslAlign(rawStride, 16) : rawStride;
      const arrAlign = inUniformSpace ? roundUpWgslAlign(elemLayout.align, 16) : elemLayout.align;
      if (args.length >= 2) {
        const count = parseWgslIntExpr(args[1], constMap, 0);
        if (count === null || !Number.isSafeInteger(count) || count <= 0) return null;
        const totalSize = stride * count;
        if (!Number.isSafeInteger(totalSize) || totalSize <= 0) return null;
        return { size: totalSize, align: arrAlign };
      }
      return { size: Math.max(4, stride), align: arrAlign };
    }
    if (aliasMap && aliasMap.has(t)) {
      return resolveWgslTypeLayout(
        aliasMap.get(t),
        structMap,
        aliasMap,
        constMap,
        depth + 1,
        inUniformSpace
      );
    }
    if (structMap && structMap.has(t)) {
      const body = structMap.get(t);
      const fields = splitWgslTopLevelCommas(body);
      let offset = 0;
      let maxAlign = 1;
      for (let i = 0; i < fields.length; i += 1) {
        const f = fields[i];
        if (!f) continue;
        const colon = f.indexOf(':');
        if (colon < 0) continue;
        const prefix = f.slice(0, colon);
        const fType = f.slice(colon + 1).trim();
        const layout = resolveWgslTypeLayout(
          fType,
          structMap,
          aliasMap,
          constMap,
          depth + 1,
          inUniformSpace
        );
        if (!layout) return null;
        let fieldAlign = layout.align;
        let fieldSize = layout.size;
        const isNestedStruct = Boolean(
          (structMap && structMap.has(fType)) ||
            (aliasMap && aliasMap.has(fType) && structMap && structMap.has(aliasMap.get(fType).trim()))
        );
        if (inUniformSpace && isNestedStruct) {
          fieldAlign = roundUpWgslAlign(fieldAlign, 16);
          fieldSize = roundUpWgslAlign(fieldSize, 16);
        }
        const alignMatch = /@align\s*\(\s*([^)]+)\)/.exec(prefix);
        if (alignMatch) {
          const explicitAlign = parseWgslIntExpr(alignMatch[1], constMap, 0);
          if (explicitAlign && explicitAlign > fieldAlign) fieldAlign = explicitAlign;
        }
        const sizeMatch = /@size\s*\(\s*([^)]+)\)/.exec(prefix);
        if (sizeMatch) {
          const explicitSz = parseWgslIntExpr(sizeMatch[1], constMap, 0);
          if (explicitSz && explicitSz > fieldSize) fieldSize = explicitSz;
        }
        if (fieldAlign > maxAlign) maxAlign = fieldAlign;
        offset = roundUpWgslAlign(offset, fieldAlign) + fieldSize;
      }
      if (offset <= 0) return null;
      return { size: roundUpWgslAlign(offset, maxAlign), align: maxAlign };
    }
    return null;
  }

  function parseWgslAttrUintArg(src, pos, len) {
    let i = skipWgslWs(src, pos, len);
    if (i >= len || src.charCodeAt(i) !== 40 /* '(' */) return null;
    i = skipWgslWs(src, i + 1, len);
    let val = 0;
    if (
      i + 2 <= len &&
      src.charCodeAt(i) === 48 &&
      (src.charCodeAt(i + 1) === 120 || src.charCodeAt(i + 1) === 88)
    ) {
      i += 2;
      const h0 = i;
      while (i < len) {
        const c = src.charCodeAt(i);
        let d = -1;
        if (c >= 48 && c <= 57) d = c - 48;
        else if (c >= 97 && c <= 102) d = c - 87;
        else if (c >= 65 && c <= 70) d = c - 55;
        else break;
        val = val * 16 + d;
        if (val > 0xffffffff) return null;
        i += 1;
      }
      if (i === h0) return null;
    } else {
      const d0 = i;
      while (i < len && isWgslDigitCode(src.charCodeAt(i))) {
        val = val * 10 + (src.charCodeAt(i) - 48);
        if (val > 0xffffffff) return null;
        i += 1;
      }
      if (i === d0) return null;
    }
    if (i < len) {
      const suf = src.charCodeAt(i);
      if (suf === 117 || suf === 105) i += 1;
    }
    i = skipWgslWs(src, i, len);
    if (i < len && src.charCodeAt(i) === 44 /* ',' */) {
      i = skipWgslWs(src, i + 1, len);
    }
    if (i >= len || src.charCodeAt(i) !== 41 /* ')' */) return null;
    return { value: val, end: i + 1 };
  }

  function matchWgslGroupBindingVarDecl(src, atIdx, len) {
    let p = atIdx;
    let group = -1;
    let binding = -1;
    while (p < len && src.charCodeAt(p) === 64 /* '@' */) {
      const nameStart = p + 1;
      let q = nameStart;
      while (q < len && isWgslIdentCharCode(src.charCodeAt(q))) q += 1;
      const attrName = src.slice(nameStart, q);
      if (attrName === 'group') {
        const res = parseWgslAttrUintArg(src, q, len);
        if (!res) return null;
        group = res.value;
        p = skipWgslWs(src, res.end, len);
      } else if (attrName === 'binding') {
        const res = parseWgslAttrUintArg(src, q, len);
        if (!res) return null;
        binding = res.value;
        p = skipWgslWs(src, res.end, len);
      } else {
        const ws = skipWgslWs(src, q, len);
        if (ws < len && src.charCodeAt(ws) === 40 /* '(' */) {
          const closeP = skipWgslBalanced(src, ws, 40, 41);
          if (closeP === -1) return null;
          p = skipWgslWs(src, closeP + 1, len);
        } else {
          p = ws;
        }
      }
    }
    if (group < 0 || binding < 0) return null;
    if (
      !src.startsWith('var', p) ||
      (p + 3 < len && isWgslIdentCharCode(src.charCodeAt(p + 3)))
    ) {
      return null;
    }
    p += 3;
    let addrRaw = '';
    let hasAddr = false;
    const afterVarWs = skipWgslWs(src, p, len);
    if (afterVarWs < len && src.charCodeAt(afterVarWs) === 60 /* '<' */) {
      const closeAngle = src.indexOf('>', afterVarWs + 1);
      if (closeAngle === -1) return null;
      addrRaw = src.slice(afterVarWs + 1, closeAngle).trim();
      if (addrRaw.length === 0) return null;
      hasAddr = true;
      p = closeAngle + 1;
    }
    const wsStart = p;
    p = skipWgslWs(src, p, len);
    if (!hasAddr && p === wsStart) return null;
    if (p >= len || !isWgslIdentStartCode(src.charCodeAt(p))) return null;
    const varNameStart = p;
    p += 1;
    while (p < len && isWgslIdentCharCode(src.charCodeAt(p))) p += 1;
    const varName = src.slice(varNameStart, p);
    p = skipWgslWs(src, p, len);
    if (p >= len || src.charCodeAt(p) !== 58 /* ':' */) return null;
    p = skipWgslWs(src, p + 1, len);
    const semiIdx = src.indexOf(';', p);
    if (semiIdx === -1 || semiIdx === p) return null;
    const typeRaw = src.slice(p, semiIdx).trim();
    if (typeRaw.length === 0) return null;
    return {
      group,
      binding,
      addrRaw,
      varName,
      typeRaw,
      end: semiIdx + 1,
    };
  }

  function parseWgslParamNames(paramText) {
    if (!paramText || paramText.trim().length === 0) return null;
    const parts = splitWgslTopLevelCommas(paramText);
    let names = null;
    for (let i = 0; i < parts.length; i += 1) {
      const part = parts[i];
      if (!part) continue;
      const colonIdx = part.indexOf(':');
      if (colonIdx <= 0) continue;
      const head = part.slice(0, colonIdx).trim();
      let end = head.length;
      while (end > 0 && isWgslIdentCharCode(head.charCodeAt(end - 1))) end -= 1;
      const name = head.slice(end);
      if (name.length > 0 && isWgslIdentStartCode(name.charCodeAt(0))) {
        if (!names) names = new Set();
        names.add(name);
      }
    }
    return names;
  }

  function classifyWgslTextureDimLocal(prefix) {
    if (prefix.endsWith('_cube_array')) return 'cube-array';
    if (prefix.endsWith('_cube')) return 'cube';
    if (prefix.endsWith('_2d_array')) return '2d-array';
    if (prefix.endsWith('_3d')) return '3d';
    if (prefix.endsWith('_1d')) return '1d';
    return '2d';
  }

  function classifyWgslVarDeclLocal(m) {
    if (m.addrRaw.length > 0) {
      const commaIdx = m.addrRaw.indexOf(',');
      const space = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
        .trim()
        .toLowerCase();
      if (space === 'uniform') {
        return { binding: m.binding, kind: 'uniform' };
      }
      if (space === 'storage') {
        let access = '';
        if (commaIdx !== -1) {
          const nextComma = m.addrRaw.indexOf(',', commaIdx + 1);
          access = (
            nextComma === -1
              ? m.addrRaw.slice(commaIdx + 1)
              : m.addrRaw.slice(commaIdx + 1, nextComma)
          )
            .trim()
            .toLowerCase();
        }
        return {
          binding: m.binding,
          kind: access === 'read_write' || access === 'write' ? 'storage' : 'read-only-storage',
        };
      }
      return null;
    }
    if (
      m.typeRaw.startsWith('sampler_comparison') &&
      (m.typeRaw.length === 18 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(18)))
    ) {
      return { binding: m.binding, kind: 'sampler', comparison: true };
    }
    if (
      m.typeRaw.startsWith('sampler') &&
      (m.typeRaw.length === 7 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(7)))
    ) {
      return { binding: m.binding, kind: 'sampler' };
    }
    if (m.typeRaw.startsWith('texture_storage_')) {
      let pEnd = 16;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      const entry = {
        binding: m.binding,
        kind: 'storage-texture',
        viewDimension: classifyWgslTextureDimLocal(prefix),
      };
      const ltIdx = m.typeRaw.indexOf('<', pEnd);
      const gtIdx = ltIdx !== -1 ? m.typeRaw.indexOf('>', ltIdx + 1) : -1;
      if (ltIdx !== -1 && gtIdx > ltIdx + 1) {
        const inner = m.typeRaw.slice(ltIdx + 1, gtIdx);
        const commaIdx = inner.indexOf(',');
        const fmt = (commaIdx === -1 ? inner : inner.slice(0, commaIdx)).trim();
        if (fmt.length > 0) entry.storageFormat = fmt;
        if (commaIdx !== -1) {
          const nextComma = inner.indexOf(',', commaIdx + 1);
          const rawAccess = (
            nextComma === -1 ? inner.slice(commaIdx + 1) : inner.slice(commaIdx + 1, nextComma)
          )
            .trim()
            .toLowerCase();
          if (rawAccess === 'read_write') entry.storageAccess = 'read-write';
          else if (rawAccess === 'read') entry.storageAccess = 'read-only';
        }
      }
      return entry;
    }
    if (m.typeRaw.startsWith('texture_')) {
      let pEnd = 8;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      const entry = {
        binding: m.binding,
        kind: 'texture',
        viewDimension: classifyWgslTextureDimLocal(prefix),
      };
      if (prefix.includes('_multisampled_')) entry.multisampled = true;
      if (prefix.startsWith('texture_depth_')) {
        entry.sampleType = 'depth';
      } else {
        const ltIdx = m.typeRaw.indexOf('<', pEnd);
        const gtIdx = ltIdx !== -1 ? m.typeRaw.indexOf('>', ltIdx + 1) : -1;
        if (ltIdx !== -1 && gtIdx > ltIdx + 1) {
          let genericRaw = m.typeRaw.slice(ltIdx + 1, gtIdx).trim();
          const commaIdx = genericRaw.indexOf(',');
          if (commaIdx !== -1) genericRaw = genericRaw.slice(0, commaIdx).trim();
          if (genericRaw === 'u32') entry.sampleType = 'uint';
          else if (genericRaw === 'i32') entry.sampleType = 'sint';
        }
      }
      return entry;
    }
    return null;
  }

  function scanWgslModuleInfo(wgslSource) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    if (cacheable) {
      const cached = _getBoundedWgslCache(_wgslModuleInfoCache, wgslSource);
      if (cached !== undefined) return cached;
    }
    const cleaned = stripWgslCommentsAndStrings(wgslSource);
    const len = cleaned.length;
    const varDecls = [];
    const fnMap = new Map();
    const fnList = [];
    let structMap = null;
    let aliasMap = null;
    let constMap = null;
    let pendingStage = null;
    let i = 0;
    while (i < len) {
      const c = cleaned.charCodeAt(i);
      if (isWgslWsCode(c)) {
        i += 1;
        continue;
      }
      if (c === 64 /* '@' */) {
        const m = matchWgslGroupBindingVarDecl(cleaned, i, len);
        if (m) {
          varDecls.push(m);
          pendingStage = null;
          i = m.end;
          continue;
        }
        let q = i + 1;
        while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
        const attrName = cleaned.slice(i + 1, q);
        if (attrName === 'compute' || attrName === 'vertex' || attrName === 'fragment') {
          pendingStage = attrName;
        }
        const ws = skipWgslWs(cleaned, q, len);
        if (ws < len && cleaned.charCodeAt(ws) === 40 /* '(' */) {
          const closeP = skipWgslBalanced(cleaned, ws, 40, 41);
          i = closeP !== -1 ? closeP + 1 : ws + 1;
        } else {
          i = q > i + 1 ? q : i + 1;
        }
        continue;
      }
      if (
        c === 102 /* 'f' */ &&
        i + 2 < len &&
        cleaned.charCodeAt(i + 1) === 110 /* 'n' */ &&
        isWgslWsCode(cleaned.charCodeAt(i + 2)) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1)))
      ) {
        let q = skipWgslWs(cleaned, i + 2, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const fnName = cleaned.slice(nameStart, q);
          q = skipWgslWs(cleaned, q, len);
          if (q < len && cleaned.charCodeAt(q) === 40 /* '(' */) {
            const closeParen = skipWgslBalanced(cleaned, q, 40, 41);
            if (closeParen !== -1) {
              let braceIdx = closeParen + 1;
              while (braceIdx < len) {
                const bc = cleaned.charCodeAt(braceIdx);
                if (bc === 123 /* '{' */ || bc === 59 /* ';' */) break;
                braceIdx += 1;
              }
              if (braceIdx < len && cleaned.charCodeAt(braceIdx) === 123 /* '{' */) {
                const closeBrace = skipWgslBalanced(cleaned, braceIdx, 123, 125);
                if (closeBrace !== -1) {
                  const fnRec = {
                    name: fnName,
                    stage: pendingStage,
                    bodyStart: braceIdx + 1,
                    bodyEnd: closeBrace,
                    paramNames: parseWgslParamNames(cleaned.slice(q + 1, closeParen)),
                  };
                  fnMap.set(fnName, fnRec);
                  fnList.push(fnRec);
                  pendingStage = null;
                  i = closeBrace + 1;
                  continue;
                }
              }
            }
          }
        }
        pendingStage = null;
        i += 2;
        continue;
      }
      if (
        c === 115 /* 's' */ &&
        cleaned.startsWith('struct', i) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1))) &&
        i + 6 < len &&
        isWgslWsCode(cleaned.charCodeAt(i + 6))
      ) {
        pendingStage = null;
        let q = skipWgslWs(cleaned, i + 6, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const sName = cleaned.slice(nameStart, q);
          const openBrace = skipWgslWs(cleaned, q, len);
          if (openBrace < len && cleaned.charCodeAt(openBrace) === 123 /* '{' */) {
            const closeBrace = skipWgslBalanced(cleaned, openBrace, 123, 125);
            if (closeBrace !== -1) {
              if (!structMap) structMap = new Map();
              structMap.set(sName, cleaned.slice(openBrace + 1, closeBrace));
              i = closeBrace + 1;
              continue;
            }
          }
        }
        i += 6;
        continue;
      }
      if (
        c === 97 /* 'a' */ &&
        cleaned.startsWith('alias', i) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1))) &&
        i + 5 < len &&
        isWgslWsCode(cleaned.charCodeAt(i + 5))
      ) {
        pendingStage = null;
        let q = skipWgslWs(cleaned, i + 5, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const aName = cleaned.slice(nameStart, q);
          q = skipWgslWs(cleaned, q, len);
          if (q < len && cleaned.charCodeAt(q) === 61 /* '=' */) {
            const semiIdx = cleaned.indexOf(';', q + 1);
            if (semiIdx !== -1) {
              const target = cleaned.slice(q + 1, semiIdx).trim();
              if (target.length > 0) {
                if (!aliasMap) aliasMap = new Map();
                aliasMap.set(aName, target);
              }
              i = semiIdx + 1;
              continue;
            }
          }
        }
        i += 5;
        continue;
      }
      if (
        ((c === 99 /* 'c' */ && cleaned.startsWith('const', i) && i + 5 < len && isWgslWsCode(cleaned.charCodeAt(i + 5))) ||
          (c === 111 /* 'o' */ &&
            cleaned.startsWith('override', i) &&
            i + 8 < len &&
            isWgslWsCode(cleaned.charCodeAt(i + 8)))) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1)))
      ) {
        pendingStage = null;
        const kwLen = c === 99 ? 5 : 8;
        let q = skipWgslWs(cleaned, i + kwLen, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const cName = cleaned.slice(nameStart, q);
          const semiIdx = cleaned.indexOf(';', q);
          if (semiIdx !== -1) {
            const eqIdx = cleaned.indexOf('=', q);
            if (eqIdx !== -1 && eqIdx < semiIdx) {
              const expr = cleaned.slice(eqIdx + 1, semiIdx).trim();
              if (expr.length > 0) {
                if (!constMap) constMap = new Map();
                constMap.set(cName, expr);
              }
            }
            i = semiIdx + 1;
            continue;
          }
        }
        i += kwLen;
        continue;
      }
      if (c === 123 /* '{' */) {
        pendingStage = null;
        const closeBrace = skipWgslBalanced(cleaned, i, 123, 125);
        i = closeBrace === -1 ? len : closeBrace + 1;
        continue;
      }
      if (c === 59 /* ';' */) {
        pendingStage = null;
      }
      i += 1;
    }
    const info = { cleaned, varDecls, fnMap, fnList, structMap, aliasMap, constMap };
    if (cacheable) _setBoundedWgslCache(_wgslModuleInfoCache, wgslSource, info);
    return info;
  }

  const WGSL_NON_REF_KEYWORDS = new Set([
    'if',
    'else',
    'for',
    'while',
    'loop',
    'switch',
    'case',
    'default',
    'break',
    'continue',
    'continuing',
    'return',
    'discard',
    'true',
    'false',
    'struct',
    'alias',
    'fn',
    'enable',
    'requires',
    'diagnostic',
  ]);

  function isIdentShadowedInScopes(scopes, ident) {
    for (let s = scopes.length - 1; s >= 0; s -= 1) {
      const set = scopes[s];
      if (set && set.has(ident)) return true;
    }
    return false;
  }

  // Traces the static call graph starting from `roots` (entry point + transitively called helper
  // functions) and returns which of `names` (the module's @group/@binding var names and function
  // names) are referenced, unshadowed and not as a field, inside reachable bodies.
  // #2419: tokens are matched by a running hash + in-place compare instead of a substring per token
  // (that slice + Set traffic was most of the worker's parse time on multi-MB modules). Shadowing
  // only matters for tracked names, so only those are recorded as locals.
  function collectReachableWgslNames(cleaned, fnMap, roots, names) {
    const buckets = new Map();
    for (const name of names) {
      if (typeof name !== 'string' || name.length === 0 || WGSL_NON_REF_KEYWORDS.has(name)) continue;
      let h = 0;
      for (let i = 0; i < name.length; i += 1) h = (Math.imul(h, 31) + name.charCodeAt(i)) | 0;
      const bucket = buckets.get(h);
      if (bucket === undefined) buckets.set(h, [name]);
      else if (bucket.indexOf(name) === -1) bucket.push(name);
    }
    const lookup = (h, tokStart, tokLen) => {
      const bucket = buckets.get(h);
      if (bucket === undefined) return null;
      for (let b = 0; b < bucket.length; b += 1) {
        const name = bucket[b];
        if (name.length === tokLen && cleaned.startsWith(name, tokStart)) return name;
      }
      return null;
    };
    const reachable = new Set();
    const visitedFns = new Set();
    const queue = [];
    for (let r = 0; r < roots.length; r += 1) {
      const fn = roots[r];
      if (fn && !visitedFns.has(fn.name)) {
        visitedFns.add(fn.name);
        queue.push(fn);
      }
    }
    for (let qi = 0; qi < queue.length; qi += 1) {
      const fn = queue[qi];
      const start = fn.bodyStart;
      const end = fn.bodyEnd;
      const scopes = [fn.paramNames || null, null];
      let pendingLocalName = null;
      let i = start;
      while (i < end) {
        const c = cleaned.charCodeAt(i);
        if (c === 123 /* '{' */) {
          scopes.push(null);
          i += 1;
          continue;
        }
        if (c === 125 /* '}' */) {
          if (scopes.length > 1) scopes.pop();
          pendingLocalName = null;
          i += 1;
          continue;
        }
        if (c === 59 /* ';' */) {
          if (pendingLocalName !== null) {
            const topIdx = scopes.length - 1;
            let topSet = scopes[topIdx];
            if (!topSet) {
              topSet = new Set();
              scopes[topIdx] = topSet;
            }
            topSet.add(pendingLocalName);
            pendingLocalName = null;
          }
          i += 1;
          continue;
        }
        if (isWgslIdentStartCode(c)) {
          const prevChar = i > start ? cleaned.charCodeAt(i - 1) : 0;
          const tokStart = i;
          let h = c;
          i += 1;
          while (i < end) {
            const cc = cleaned.charCodeAt(i);
            if (!isWgslIdentCharCode(cc)) break;
            h = (Math.imul(h, 31) + cc) | 0;
            i += 1;
          }
          if (prevChar === 46 /* '.' */) continue;
          const tokLen = i - tokStart;
          const isDeclKw =
            (tokLen === 3 &&
              ((c === 108 /* l */ && cleaned.charCodeAt(tokStart + 1) === 101 && cleaned.charCodeAt(tokStart + 2) === 116) ||
                (c === 118 /* v */ && cleaned.charCodeAt(tokStart + 1) === 97 && cleaned.charCodeAt(tokStart + 2) === 114))) ||
            (tokLen === 5 && c === 99 /* c */ && cleaned.startsWith('const', tokStart));
          if (isDeclKw) {
            let q = skipWgslWs(cleaned, i, end);
            if (c === 118 /* var */ && q < end && cleaned.charCodeAt(q) === 60 /* '<' */) {
              const closeA = cleaned.indexOf('>', q + 1);
              if (closeA !== -1 && closeA < end) {
                q = skipWgslWs(cleaned, closeA + 1, end);
              }
            }
            if (q < end && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
              const localStart = q;
              let lh = cleaned.charCodeAt(q);
              q += 1;
              while (q < end) {
                const cc = cleaned.charCodeAt(q);
                if (!isWgslIdentCharCode(cc)) break;
                lh = (Math.imul(lh, 31) + cc) | 0;
                q += 1;
              }
              pendingLocalName = lookup(lh, localStart, q - localStart);
              i = q;
            }
            continue;
          }
          const name = lookup(h, tokStart, tokLen);
          if (name === null) continue;
          if (isIdentShadowedInScopes(scopes, name)) continue;
          reachable.add(name);
          const targetFn = fnMap.get(name);
          if (targetFn && !visitedFns.has(name)) {
            const afterWs = skipWgslWs(cleaned, i, end);
            if (afterWs < end && cleaned.charCodeAt(afterWs) === 40 /* '(' */) {
              visitedFns.add(name);
              queue.push(targetFn);
            }
          }
          continue;
        }
        i += 1;
      }
    }
    return reachable;
  }

  // Parses statically reachable `@group(G) @binding(B)` declarations from the active entry point
  // (`stage` / `entryPoint`) + transitively called helpers, computing accurate `minBindingSize`
  // for every uniform/storage buffer binding.
  function parseWgslStaticReachableBindings(wgslSource, stage = null, entryPoint = null) {
    const emptyRes = {
      byGroup: new Map(),
      maxReachableGroup: -1,
      hadDeadDeclsByGroup: new Set(),
      hasFunctions: false,
    };
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return emptyRes;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) {
      return emptyRes;
    }
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    const epKey = `${stage || ''}|${entryPoint || ''}`;
    if (cacheable) {
      const perSrc = _getBoundedWgslCache(_wgslReachableCache, wgslSource);
      if (perSrc && perSrc.has(epKey)) return perSrc.get(epKey);
    }
    const info = scanWgslModuleInfo(wgslSource);
    if (!info || info.varDecls.length === 0) {
      if (cacheable) {
        let perSrc = _wgslReachableCache.get(wgslSource);
        if (!perSrc) {
          perSrc = new Map();
          _setBoundedWgslCache(_wgslReachableCache, wgslSource, perSrc);
        }
        perSrc.set(epKey, emptyRes);
      }
      return emptyRes;
    }

    const hasFunctions = info.fnList.length > 0;
    let reachableIdents = null;
    if (hasFunctions) {
      const roots = [];
      if (typeof entryPoint === 'string' && entryPoint.length > 0 && info.fnMap.has(entryPoint)) {
        roots.push(info.fnMap.get(entryPoint));
      } else if (stage === 'compute' || stage === 'vertex' || stage === 'fragment') {
        for (let i = 0; i < info.fnList.length; i += 1) {
          if (info.fnList[i].stage === stage) roots.push(info.fnList[i]);
        }
        if (roots.length === 0) {
          const defName =
            stage === 'compute' ? 'cs_main' : stage === 'fragment' ? 'fs_main' : 'vs_main';
          if (info.fnMap.has(defName)) roots.push(info.fnMap.get(defName));
        }
      } else {
        for (let i = 0; i < info.fnList.length; i += 1) {
          if (info.fnList[i].stage !== null) roots.push(info.fnList[i]);
        }
        if (roots.length === 0) {
          for (let i = 0; i < info.fnList.length; i += 1) roots.push(info.fnList[i]);
        }
      }
      const trackedNames = new Set(info.fnMap.keys());
      for (let i = 0; i < info.varDecls.length; i += 1) trackedNames.add(info.varDecls[i].varName);
      reachableIdents = collectReachableWgslNames(info.cleaned, info.fnMap, roots, trackedNames);
    }

    const byGroupMap = new Map();
    const hadDeadDeclsByGroup = new Set();
    let maxReachableGroup = -1;
    for (let i = 0; i < info.varDecls.length; i += 1) {
      const m = info.varDecls[i];
      if (hasFunctions && !reachableIdents.has(m.varName)) {
        hadDeadDeclsByGroup.add(m.group);
        continue;
      }
      const entry = classifyWgslVarDeclLocal(m);
      if (!entry) continue;
      if (
        entry.kind === 'uniform' ||
        entry.kind === 'storage' ||
        entry.kind === 'read-only-storage'
      ) {
        const isUniform = entry.kind === 'uniform';
        const layout = resolveWgslTypeLayout(
          m.typeRaw,
          info.structMap,
          info.aliasMap,
          info.constMap,
          0,
          isUniform
        );
        if (layout && layout.size > 0) {
          entry.minBindingSize = isUniform
            ? layout.size
            : roundUpWgslAlign(layout.size, 4);
        }
      }
      let gMap = byGroupMap.get(m.group);
      if (!gMap) {
        gMap = new Map();
        byGroupMap.set(m.group, gMap);
      }
      if (!gMap.has(m.binding)) {
        gMap.set(m.binding, entry);
        if (m.group > maxReachableGroup) maxReachableGroup = m.group;
      }
    }

    const byGroup = new Map();
    for (const [gIdx, bindingMap] of byGroupMap.entries()) {
      byGroup.set(
        gIdx,
        Array.from(bindingMap.values()).sort((a, b) => a.binding - b.binding)
      );
    }
    const result = { byGroup, maxReachableGroup, hadDeadDeclsByGroup, hasFunctions };
    if (cacheable) {
      let perSrc = _wgslReachableCache.get(wgslSource);
      if (!perSrc) {
        perSrc = new Map();
        _setBoundedWgslCache(_wgslReachableCache, wgslSource, perSrc);
      }
      perSrc.set(epKey, result);
    }
    return result;
  }

  function attachBindingVisibility(entry, vis) {
    const v = typeof vis === 'number' && vis > 0 ? vis >>> 0 : 0;
    if (entry && v > 0) {
      Object.defineProperty(entry, 'visibility', {
        value: v,
        enumerable: false,
        configurable: true,
        writable: true,
      });
    }
    return entry;
  }

  function cloneBindingWithVisibility(entry, minBindingSize, extraVis = 0) {
    const next = minBindingSize > 0 ? { ...entry, minBindingSize } : { ...entry };
    const vis = (((entry && entry.visibility) || 0) | (extraVis || 0)) >>> 0;
    return attachBindingVisibility(next, vis);
  }

  function withStageVisibility(list, stageVis) {
    if (!Array.isArray(list) || list.length === 0 || !(stageVis > 0)) return list;
    const bit = stageVis >>> 0;
    let needsClone = false;
    for (let i = 0; i < list.length; i += 1) {
      const b = list[i];
      if (b && (((b.visibility || 0) | bit) >>> 0) !== (b.visibility || 0)) {
        needsClone = true;
        break;
      }
    }
    if (!needsClone) return list;
    const out = new Array(list.length);
    for (let i = 0; i < list.length; i += 1) {
      const b = list[i];
      if (!b) {
        out[i] = b;
        continue;
      }
      const nextVis = (((b.visibility || 0) | bit) >>> 0);
      out[i] = nextVis === (b.visibility || 0) ? b : cloneBindingWithVisibility(b, 0, nextVis);
    }
    return out;
  }

  function mergeReachableBindingLists(listA, listB) {
    if (!Array.isArray(listA) || listA.length === 0) return Array.isArray(listB) ? listB : EMPTY_DYNAMIC_OFFSETS;
    if (!Array.isArray(listB) || listB.length === 0) return listA;
    const byBinding = new Map();
    for (let i = 0; i < listA.length; i += 1) {
      byBinding.set(listA[i].binding, listA[i]);
    }
    for (let i = 0; i < listB.length; i += 1) {
      const fb = listB[i];
      const existing = byBinding.get(fb.binding);
      if (!existing) {
        byBinding.set(fb.binding, fb);
      } else {
        const minA = extractBindingMinSize(existing);
        const minB = extractBindingMinSize(fb);
        const maxMin = minB > minA ? minB : minA;
        const mergedVis = (((existing.visibility || 0) | (fb.visibility || 0)) >>> 0);
        const base = existing.kind === 'read-only-storage' && fb.kind === 'storage' ? fb : existing;
        const baseMin = base === fb ? minB : minA;
        const needsMin = maxMin > baseMin;
        const needsVis = mergedVis !== 0 && (base.visibility || 0) !== mergedVis;
        if (needsMin || needsVis) {
          byBinding.set(fb.binding, cloneBindingWithVisibility(base, needsMin ? maxMin : 0, mergedVis));
        } else if (base !== existing) {
          byBinding.set(fb.binding, base);
        }
      }
    }
    return Array.from(byBinding.values()).sort((a, b) => a.binding - b.binding);
  }

  function parseWgslGroupBufferMinBindingSizes(wgslSource, targetGroup) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) return null;
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    if (cacheable) {
      const perSrc = _getBoundedWgslCache(_wgslMinSizesByGroupCache, wgslSource);
      if (perSrc && perSrc.has(targetGroup)) return perSrc.get(targetGroup);
    }
    let out = null;
    const info = scanWgslModuleInfo(wgslSource);
    if (info && info.varDecls.length > 0) {
      for (let i = 0; i < info.varDecls.length; i += 1) {
        const m = info.varDecls[i];
        if (m.group !== targetGroup || m.addrRaw.length === 0) continue;
        const commaIdx = m.addrRaw.indexOf(',');
        const addrKind = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
          .trim()
          .toLowerCase();
        if (addrKind !== 'uniform' && addrKind !== 'storage') continue;
        const isUniform = addrKind === 'uniform';
        const layout = resolveWgslTypeLayout(
          m.typeRaw,
          info.structMap,
          info.aliasMap,
          info.constMap,
          0,
          isUniform
        );
        if (!layout || layout.size <= 0) continue;
        const minBytes = isUniform ? layout.size : roundUpWgslAlign(layout.size, 4);
        if (!out) out = new Map();
        const prev = out.get(m.binding) || 0;
        if (minBytes > prev) out.set(m.binding, minBytes);
      }
    }
    if (targetGroup === 0) {
      const pc = getPipelineCodec();
      if (pc && typeof pc.parseWgslBufferMinBindingSizes === 'function') {
        const pcMap = pc.parseWgslBufferMinBindingSizes(wgslSource);
        if (pcMap && pcMap.size > 0) {
          if (!out) out = new Map();
          for (const [binding, minBytes] of pcMap.entries()) {
            const prev = out.get(binding) || 0;
            if (minBytes > prev) out.set(binding, minBytes);
          }
        }
      }
    }
    if (cacheable) {
      let perSrc = _wgslMinSizesByGroupCache.get(wgslSource);
      if (!perSrc) {
        perSrc = new Map();
        _setBoundedWgslCache(_wgslMinSizesByGroupCache, wgslSource, perSrc);
      }
      perSrc.set(targetGroup, out);
    }
    return out;
  }

  function fillGroupRemapMinBindingSizes(bindings, targetGroup, stageReflections, wgslSources) {
    if (!Array.isArray(bindings) || bindings.length === 0) return bindings;
    let hasBuffer = false;
    for (let i = 0; i < bindings.length; i += 1) {
      const k = bindings[i] && bindings[i].kind;
      if (k === 'uniform' || k === 'read-only-storage' || k === 'storage') {
        hasBuffer = true;
        break;
      }
    }
    if (!hasBuffer) return bindings;
    const minByBinding = new Map();
    if (Array.isArray(stageReflections)) {
      for (let i = 0; i < stageReflections.length; i += 1) {
        if (stageReflections[i]) {
          extractReflectionGroupMinSizes(stageReflections[i], targetGroup, minByBinding);
        }
      }
    }
    if (Array.isArray(wgslSources)) {
      for (let i = 0; i < wgslSources.length; i += 1) {
        const parsed = parseWgslGroupBufferMinBindingSizes(wgslSources[i], targetGroup);
        if (!parsed) continue;
        for (const [binding, minBytes] of parsed.entries()) {
          const prev = minByBinding.get(binding) || 0;
          if (minBytes > prev) minByBinding.set(binding, minBytes);
        }
      }
    }
    let mutated = false;
    const out = new Array(bindings.length);
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (b && (b.kind === 'uniform' || b.kind === 'read-only-storage' || b.kind === 'storage')) {
        const hinted = minByBinding.get(b.binding) || 0;
        const existing = extractBindingMinSize(b);
        const eff = hinted > existing ? hinted : existing;
        const curProp =
          typeof b.minBindingSize === 'number' && Number.isFinite(b.minBindingSize)
            ? b.minBindingSize
            : 0;
        if (eff > 0 && eff !== curProp) {
          out[i] = cloneBindingWithVisibility(b, eff, 0);
          mutated = true;
          continue;
        }
      }
      out[i] = b;
    }
    return mutated ? out : bindings;
  }

  const exportedApi = Object.freeze({
    attachBindingVisibility,
    cloneBindingWithVisibility,
    withStageVisibility,
    extractBindingMinSize,
    synthLayoutEntryForWgslBinding,
    extractReflectionGroupMinSizes,
    stripWgslCommentsAndStrings,
    resolveWgslTypeLayout,
    parseWgslStaticReachableBindings,
    mergeReachableBindingLists,
    parseWgslGroupBufferMinBindingSizes,
    fillGroupRemapMinBindingSizes,
    _internals: Object.freeze({ scanWgslModuleInfo, collectReachableWgslNames }), // test-only
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgslBindingParser = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6WgslBindingParser = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
