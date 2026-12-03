// Cohesive binary packet decoders, WGSL shader inspection/entry-point/binding analyzers,
// and descriptor normalizers for CreateRenderPipeline2, CreateComputePipeline2, and v1/v2
// async pipeline compilation extracted from web/workers/render_state_packets.js (Issue #2370).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6PipelinePacketCodec) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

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
  if (!enums) {
    throw new Error(
      'pipeline_packet_codec.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'pipeline_packet_codec.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  const {
    KEY_OFFSET,
    KEY_SIZE,
    DEFAULT_ENTRY_POINTS,
    ALPHA_LESS_COLOR_FORMATS,
    VERTEX_FORMAT_BYTE_SIZES,
    deviceHasFeature,
    isDepthTextureFormat,
    isDepthOrStencilTextureFormat,
    hasStencilAspect,
    isMultisampleSupported,
  } = enums;

  const {
    decodeRenderPipelineKey,
    sanitizeColorTargetBlendState,
    validateVertexBufferLayouts,
  } = passCodec;

  const wgslCompat = resolveSiblingModule(
    'PlayGta6PipelineWgslCompat',
    './pipeline_wgsl_compat.js'
  );

  const MAX_INTERSTAGE_FS_MODULES = 256;
  const MAX_INTERSTAGE_COMPAT_MODULES = 256;
  const MAX_INTERSTAGE_COMPAT_CODE_BYTES = 4 * 1024 * 1024;
  const MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS = 256;
  const CREATE_RENDER_PIPELINE2_MIN_BYTES = KEY_OFFSET + KEY_SIZE;
  const CREATE_COMPUTE_PIPELINE2_MIN_BYTES = 12;
  const EMPTY_FRAGMENT_WGSL = '@fragment fn fs_main() {}\n';
  const EMPTY_ENTRY_POINTS = Object.freeze([]);
  const EMPTY_COLOR_FORMATS = Object.freeze([]);
  const EMPTY_VERTEX_SLOT_META = Object.freeze([]);
  const VALID_WGSL_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
  const WGSL_GROUP0_RE = /@group\s*\(\s*(?:0|0[xX]0+)[ui]?\s*,?\s*\)/;
  const RE_STAGE_ENTRY_VERTEX =
    /@vertex\b(?:\s*@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)*\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)/g;
  const RE_STAGE_ENTRY_FRAGMENT =
    /@fragment\b(?:\s*@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)*\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)/g;
  const RE_STAGE_ENTRY_COMPUTE =
    /@compute\b(?:\s*@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)*\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)/g;
  const RE_FRAG_FN_START =
    /@fragment\b(?:\s*@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)*\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  const RE_DIRECT_LOC = /@location\s*\(\s*(?:0[xX]([0-9a-fA-F]+)|(\d+))[ui]?\s*,?\s*\)/g;
  const RE_STRIP_WGSL_ATTRS = /@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?/g;
  const RE_BUILTIN_ATTR = /@builtin\s*\(/;
  const RE_STRUCT_DECL = /\bstruct\s+[A-Za-z_][A-Za-z0-9_]*\s*\{/;
  const RE_FRAG_DEPTH_BUILTIN = /@builtin\s*\(\s*frag_depth\s*\)/;
  const RE_NONZERO_RETURN_LOC = /->[^{]*@location\s*\(\s*(?:0[xX]0*[1-7]|[1-7])[ui]?\s*,?\s*\)/;

  const MAX_PARSED_WGSL_CACHE_ENTRIES = 512;
  // Cap raw-string cache keys to 32 KiB so un-collapsed 1-2 MiB 3D compute shaders never pin
  // hundreds of MiB of WGSL source strings in module-level Maps (#2419, #663).
  const MAX_PARSED_WGSL_CACHE_ITEM_CHARS = 32768;
  const _parsedWgslGroup0Cache = new Map();
  const _parsedWgslAllGroupsCache = new Map();
  const _parsedWgslStageEntriesCache = new Map();
  const _parsedWgslMinSizesCache = new Map();
  const _parsedWgslFragOutLocsCache = new Map();
  // Auto-GC'd per-GPURenderPipeline attachment/template sidecar so sync CreateRenderPipeline2
  // calls survive downstream _pipelineMeta overwrites in wgpu_pass_dispatch.js (#2419, #663).
  const _renderPipelineTemplateByObj = new WeakMap();
  // Auto-GC'd lightweight install metadata sidecars so coalesced deferred waiters can install
  // every guest pipelineId without re-materializing shaders or retaining pack GPUShaderModules.
  const _renderPipelineInstallMetaByObj = new WeakMap();
  const _computePipelineInstallMetaByObj = new WeakMap();
  // Auto-GC'd opaque object identity table for zero-alloc structural pipeline dedupe keys.
  const _dedupeWeakIds = new WeakMap();
  let _nextDedupeWeakId = 1;

  // Reusable scratch structs for zero-alloc hot-path binary packet header decoding.
  const _scratchRenderHeader = { id: 0, vsId: 0, fsId: 0, layoutId: 0, keyOffset: 0 };
  const _scratchComputeHeader = { id: 0, csId: 0, layoutId: 0 };

  function _getBoundedCache(map, key) {
    if (!map.has(key)) return undefined;
    const value = map.get(key);
    if (map.size > 1) {
      map.delete(key);
      map.set(key, value);
    }
    return value;
  }

  function _setBoundedCache(map, key, value) {
    if (map.has(key)) {
      map.delete(key);
    } else if (map.size >= MAX_PARSED_WGSL_CACHE_ENTRIES) {
      const oldest = map.keys().next().value;
      if (oldest !== undefined) {
        map.delete(oldest);
      }
    }
    map.set(key, value);
  }

  function resetParsedWgslCaches() {
    _parsedWgslGroup0Cache.clear();
    _parsedWgslAllGroupsCache.clear();
    _parsedWgslStageEntriesCache.clear();
    _parsedWgslMinSizesCache.clear();
    _parsedWgslFragOutLocsCache.clear();
  }

  function isValidDataViewRange(view, offset, minBytes) {
    if (!view || typeof view.getUint32 !== 'function') {
      return false;
    }
    if (view.buffer && view.buffer.detached === true) {
      return false;
    }
    let byteLength;
    try {
      byteLength = view.byteLength;
    } catch (_) {
      return false;
    }
    if (
      typeof byteLength !== 'number' ||
      !Number.isSafeInteger(byteLength) ||
      byteLength < minBytes ||
      !Number.isSafeInteger(offset) ||
      offset < 0 ||
      offset > byteLength - minBytes
    ) {
      return false;
    }
    return true;
  }

  function isWgslWsCharCode(c) {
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

  function isWgslDigitCode(c) {
    return c >= 48 && c <= 57;
  }

  function skipWgslWs(src, pos, end) {
    let i = pos;
    while (i < end && isWgslWsCharCode(src.charCodeAt(i))) i += 1;
    return i;
  }

  function skipBalancedDelimitersFast(src, openIdx, openCh, closeCh) {
    const len = src.length;
    if (openIdx < 0 || openIdx >= len || src.charCodeAt(openIdx) !== openCh.charCodeAt(0)) {
      return -1;
    }
    let depth = 1;
    let pos = openIdx + 1;
    let nextOpen = src.indexOf(openCh, pos);
    let nextClose = src.indexOf(closeCh, pos);
    while (nextClose !== -1) {
      if (nextOpen !== -1 && nextOpen < nextClose) {
        depth += 1;
        nextOpen = src.indexOf(openCh, nextOpen + 1);
      } else {
        depth -= 1;
        if (depth === 0) return nextClose;
        nextClose = src.indexOf(closeCh, nextClose + 1);
      }
    }
    return -1;
  }

  // ---- Pure binary packet header decoders ----

  function decodeCreateRenderPipeline2Header(view, offset = 0, out = null) {
    if (!isValidDataViewRange(view, offset, CREATE_RENDER_PIPELINE2_MIN_BYTES)) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const vsId = view.getUint32(offset + 4, true);
    const fsId = view.getUint32(offset + 8, true);
    const layoutId = view.getUint32(offset + 12, true);
    const keyOffset = offset + KEY_OFFSET;
    if (out) {
      out.id = id;
      out.vsId = vsId;
      out.fsId = fsId;
      out.layoutId = layoutId;
      out.keyOffset = keyOffset;
      return out;
    }
    return { id, vsId, fsId, layoutId, keyOffset };
  }

  function decodeCreateComputePipeline2Header(view, offset = 0, out = null) {
    if (!isValidDataViewRange(view, offset, CREATE_COMPUTE_PIPELINE2_MIN_BYTES)) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const csId = view.getUint32(offset + 4, true);
    const layoutId = view.getUint32(offset + 8, true);
    if (out) {
      out.id = id;
      out.csId = csId;
      out.layoutId = layoutId;
      return out;
    }
    return { id, csId, layoutId };
  }

  // ---- WGSL shader inspection & entry-point / @group(0) binding analyzers ----

  // Strips WGSL line (//) and nestable block (/* ... */) comments so commented-out entry points are ignored.
  // Jumps directly between `/` characters via native indexOf for linear-time performance on 1-2 MiB shaders.
  function stripWgslComments(code) {
    if (typeof code !== 'string' || code.length === 0) return '';
    const firstLine = code.indexOf('//');
    const firstBlock = code.indexOf('/*');
    if (firstLine === -1 && firstBlock === -1) return code;
    const chunks = [];
    let chunkStart = 0;
    const len = code.length;
    let i =
      firstLine === -1
        ? firstBlock
        : firstBlock === -1
          ? firstLine
          : firstLine < firstBlock
            ? firstLine
            : firstBlock;
    while (i < len) {
      const ch = code.charCodeAt(i);
      const next = i + 1 < len ? code.charCodeAt(i + 1) : 0;
      if (ch === 47 /* '/' */ && next === 47 /* '/' */) {
        if (i > chunkStart) {
          chunks.push(code.slice(chunkStart, i));
        }
        const nl = code.indexOf('\n', i + 2);
        if (nl === -1) {
          chunkStart = len;
          break;
        }
        chunks.push('\n');
        chunkStart = nl + 1;
        i = code.indexOf('/', chunkStart);
        if (i === -1) break;
        continue;
      }
      if (ch === 47 /* '/' */ && next === 42 /* '*' */) {
        if (i > chunkStart) {
          chunks.push(code.slice(chunkStart, i));
        }
        let blockDepth = 1;
        i += 2;
        while (i < len && blockDepth > 0) {
          const c = code.charCodeAt(i);
          if (c === 47 /* '/' */ && i + 1 < len && code.charCodeAt(i + 1) === 42 /* '*' */) {
            blockDepth += 1;
            i += 2;
          } else if (c === 42 /* '*' */ && i + 1 < len && code.charCodeAt(i + 1) === 47 /* '/' */) {
            blockDepth -= 1;
            i += 2;
            chunks.push(' ');
          } else if (c === 10 /* '\n' */) {
            chunks.push('\n');
            i += 1;
          } else {
            i += 1;
          }
        }
        if (blockDepth > 0) {
          chunkStart = len;
          break;
        }
        chunkStart = i;
        i = code.indexOf('/', chunkStart);
        if (i === -1) break;
        continue;
      }
      i = code.indexOf('/', i + 1);
      if (i === -1) break;
    }
    if (chunkStart < len) {
      chunks.push(code.slice(chunkStart));
    }
    return chunks.join('');
  }

  function findWgslStageEntryPoints(code, stage) {
    if (typeof code !== 'string' || code.length === 0) return EMPTY_ENTRY_POINTS;
    const stageAttr =
      stage === 'vertex' || stage === 'fragment' || stage === 'compute' ? stage : null;
    if (!stageAttr) return EMPTY_ENTRY_POINTS;
    if (code.indexOf(`@${stageAttr}`) === -1) return EMPTY_ENTRY_POINTS;
    const cacheable = code.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS;
    const cacheKey = cacheable ? `${stageAttr}\0${code}` : null;
    if (cacheKey !== null) {
      const cached = _getBoundedCache(_parsedWgslStageEntriesCache, cacheKey);
      if (cached !== undefined) return cached;
    }
    const cleaned = stripWgslComments(code);
    const re =
      stageAttr === 'vertex'
        ? RE_STAGE_ENTRY_VERTEX
        : stageAttr === 'fragment'
          ? RE_STAGE_ENTRY_FRAGMENT
          : RE_STAGE_ENTRY_COMPUTE;
    re.lastIndex = 0;
    const found = [];
    let match;
    while ((match = re.exec(cleaned)) !== null) {
      if (!found.includes(match[1])) {
        found.push(match[1]);
      }
    }
    const frozen = found.length === 0 ? EMPTY_ENTRY_POINTS : Object.freeze(found);
    if (cacheKey !== null) {
      _setBoundedCache(_parsedWgslStageEntriesCache, cacheKey, frozen);
    }
    return frozen;
  }

  function findWgslStructBodyRange(cleaned, structName) {
    const sLen = cleaned.length;
    const nLen = structName.length;
    let searchPos = 0;
    while (searchPos < sLen) {
      const idx = cleaned.indexOf('struct', searchPos);
      if (idx === -1) return null;
      searchPos = idx + 6;
      if (idx > 0 && isWgslIdentCharCode(cleaned.charCodeAt(idx - 1))) continue;
      let j = idx + 6;
      if (j >= sLen || !isWgslWsCharCode(cleaned.charCodeAt(j))) continue;
      j = skipWgslWs(cleaned, j, sLen);
      if (
        j + nLen > sLen ||
        !cleaned.startsWith(structName, j) ||
        (j + nLen < sLen && isWgslIdentCharCode(cleaned.charCodeAt(j + nLen)))
      ) {
        continue;
      }
      const openBrace = skipWgslWs(cleaned, j + nLen, sLen);
      if (openBrace < sLen && cleaned.charCodeAt(openBrace) === 123 /* '{' */) {
        const closeBrace = skipBalancedDelimitersFast(cleaned, openBrace, '{', '}');
        if (closeBrace !== -1) {
          return { start: openBrace + 1, end: closeBrace };
        }
      }
    }
    return null;
  }

  // #1953 parity: extracts the set of `@location(N)` color output indices written by a WGSL
  // `@fragment` entry point. Returns a Set<number> when the fragment return signature is complete
  // and parseable, or `null` when unavailable/compacted/unparseable (fail-open to avoid false zeroes).
  function parseWgslFragmentOutputLocations(wgslSource, entryPointName = null) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    if (wgslSource.indexOf('@fragment') === -1) return null;
    const epKey = typeof entryPointName === 'string' && entryPointName.length > 0 ? entryPointName : '';
    const cacheable = wgslSource.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS;
    const cacheKey = cacheable ? `${epKey}\0${wgslSource}` : null;
    if (cacheKey !== null) {
      const cached = _getBoundedCache(_parsedWgslFragOutLocsCache, cacheKey);
      if (cached !== undefined) {
        return cached === null ? null : new Set(cached);
      }
    }
    const cleaned = stripWgslComments(wgslSource);
    if (cleaned.length === 0) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    RE_FRAG_FN_START.lastIndex = 0;
    let chosenMatch = null;
    let match;
    while ((match = RE_FRAG_FN_START.exec(cleaned)) !== null) {
      if (!entryPointName || match[1] === entryPointName) {
        chosenMatch = match;
        break;
      }
      if (!chosenMatch) chosenMatch = match;
    }
    if (!chosenMatch) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    const openParen = chosenMatch.index + chosenMatch[0].length - 1;
    const closeParen = skipBalancedDelimitersFast(cleaned, openParen, '(', ')');
    if (closeParen < 0) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    const braceIdx = cleaned.indexOf('{', closeParen + 1);
    if (braceIdx < 0) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    const sigTail = cleaned.slice(closeParen + 1, braceIdx).trim();
    if (!sigTail.startsWith('->')) {
      // Void fragment shader writes zero color locations (e.g. depth-only or empty fs_main).
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, EMPTY_ENTRY_POINTS);
      return new Set();
    }
    const retClause = sigTail.slice(2).trim();
    const locations = new Set();
    RE_DIRECT_LOC.lastIndex = 0;
    let lm;
    while ((lm = RE_DIRECT_LOC.exec(retClause)) !== null) {
      const idx = lm[1] !== undefined ? parseInt(lm[1], 16) : parseInt(lm[2], 10);
      if (Number.isInteger(idx) && idx >= 0 && idx < 8) locations.add(idx);
    }
    if (locations.size > 0) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, Array.from(locations));
      return locations;
    }
    if (RE_BUILTIN_ATTR.test(retClause)) {
      // e.g. `-> @builtin(frag_depth) f32` writes no color targets.
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, EMPTY_ENTRY_POINTS);
      return new Set();
    }
    // Check for a named return struct `-> FsOut`.
    const strippedAttrs = retClause.replace(RE_STRIP_WGSL_ATTRS, '').trim();
    if (!VALID_WGSL_IDENT_RE.test(strippedAttrs)) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    const bodyRange = findWgslStructBodyRange(cleaned, strippedAttrs);
    if (!bodyRange) {
      if (cacheKey !== null) _setBoundedCache(_parsedWgslFragOutLocsCache, cacheKey, null);
      return null;
    }
    const bodyText = cleaned.slice(bodyRange.start, bodyRange.end);
    RE_DIRECT_LOC.lastIndex = 0;
    while ((lm = RE_DIRECT_LOC.exec(bodyText)) !== null) {
      const idx = lm[1] !== undefined ? parseInt(lm[1], 16) : parseInt(lm[2], 10);
      if (Number.isInteger(idx) && idx >= 0 && idx < 8) locations.add(idx);
    }
    if (cacheKey !== null) {
      _setBoundedCache(
        _parsedWgslFragOutLocsCache,
        cacheKey,
        locations.size === 0 ? EMPTY_ENTRY_POINTS : Array.from(locations)
      );
    }
    return locations;
  }

  function normalizeEntryPointName(raw) {
    if (typeof raw !== 'string') return null;
    const trimmed = raw.trim();
    if (!trimmed || !VALID_WGSL_IDENT_RE.test(trimmed)) return null;
    return trimmed;
  }

  function getShaderSourceText(shaderEntry) {
    if (!shaderEntry || typeof shaderEntry !== 'object') return null;
    if (typeof shaderEntry.code === 'string' && shaderEntry.code.length > 0) return shaderEntry.code;
    if (typeof shaderEntry.wgsl === 'string' && shaderEntry.wgsl.length > 0) return shaderEntry.wgsl;
    if (
      shaderEntry.module &&
      typeof shaderEntry.module.code === 'string' &&
      shaderEntry.module.code.length > 0
    ) {
      return shaderEntry.module.code;
    }
    return null;
  }

  // Matches the runtime-synthesized mesh-emulation vertex shader emitted by
  // `bridge::mesh_draw_vertex_wgsl` (`runtime/gpu/state_bridge.cpp`), which reads
  // meshlet vertex/index records from `@group(3) @binding(0) var<storage, read> ms_out: array<u32>`.
  const MESH_DRAW_VS_MS_OUT_RE =
    /@group\s*\(\s*\d+\s*\)\s*@binding\s*\(\s*0\s*\)\s*var\s*<\s*storage\s*,\s*read\s*>\s*ms_out\s*:\s*array\s*<\s*u32\s*>/;

  function isSynthesizedMeshDrawVertexShader(vs, vsCode) {
    if (!vs || typeof vs !== 'object' || vs.source !== 'inline') {
      return false;
    }
    if (vs.isMeshDraw === true || vs.isMeshDrawVertex === true) {
      return true;
    }
    const primary = typeof vsCode === 'string' && vsCode.length > 0 ? vsCode : getShaderSourceText(vs);
    if (primary && primary.indexOf('ms_out') !== -1 && MESH_DRAW_VS_MS_OUT_RE.test(primary)) {
      return true;
    }
    const interstage = typeof vs._interstageCode === 'string' ? vs._interstageCode : null;
    if (interstage && interstage.indexOf('ms_out') !== -1 && MESH_DRAW_VS_MS_OUT_RE.test(interstage)) {
      return true;
    }
    return false;
  }

  function wgslDeclaresGroup0(code) {
    if (typeof code !== 'string' || code.length === 0 || code.indexOf('@group') === -1) {
      return false;
    }
    const cleaned =
      code.indexOf('//') !== -1 || code.indexOf('/*') !== -1 ? stripWgslComments(code) : code;
    return WGSL_GROUP0_RE.test(cleaned);
  }

  function classifyWgslTextureDim(typePrefix) {
    if (typePrefix.endsWith('_2d_array')) return '2d-array';
    if (typePrefix.endsWith('_cube_array')) return 'cube-array';
    if (typePrefix.endsWith('_cube')) return 'cube';
    if (typePrefix.endsWith('_3d')) return '3d';
    if (typePrefix.endsWith('_1d')) return '1d';
    if (typePrefix.endsWith('_2d') || typePrefix === 'texture_external') return '2d';
    return '2d';
  }

  function extractWgslFunctionBodies(cleaned) {
    if (typeof cleaned !== 'string' || cleaned.length === 0) {
      return { hasFunction: false, bodies: '' };
    }
    const len = cleaned.length;
    const chunks = [];
    let foundFn = false;
    let pos = 0;
    while (pos < len) {
      const f = cleaned.indexOf('fn', pos);
      if (f === -1) break;
      const beforeOk = f === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(f - 1));
      let q = f + 2;
      if (!beforeOk || q >= len || !isWgslWsCharCode(cleaned.charCodeAt(q))) {
        pos = f + 2;
        continue;
      }
      q = skipWgslWs(cleaned, q, len);
      if (q >= len || !isWgslIdentStartCode(cleaned.charCodeAt(q))) {
        pos = f + 2;
        continue;
      }
      while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
      q = skipWgslWs(cleaned, q, len);
      if (q >= len || cleaned.charCodeAt(q) !== 40 /* '(' */) {
        pos = q;
        continue;
      }
      const closeParen = skipBalancedDelimitersFast(cleaned, q, '(', ')');
      if (closeParen === -1) {
        pos = q + 1;
        continue;
      }
      let braceIdx = closeParen + 1;
      while (braceIdx < len) {
        const cc = cleaned.charCodeAt(braceIdx);
        if (cc === 123 /* '{' */ || cc === 59 /* ';' */) break;
        braceIdx += 1;
      }
      if (braceIdx >= len || cleaned.charCodeAt(braceIdx) !== 123 /* '{' */) {
        pos = braceIdx + 1;
        continue;
      }
      const closeBrace = skipBalancedDelimitersFast(cleaned, braceIdx, '{', '}');
      if (closeBrace === -1) {
        pos = braceIdx + 1;
        continue;
      }
      foundFn = true;
      chunks.push(cleaned.slice(braceIdx + 1, closeBrace));
      pos = closeBrace + 1;
    }
    return { hasFunction: foundFn, bodies: chunks.length > 0 ? chunks.join('\n') + '\n' : '' };
  }

  // Deterministic, zero-backtracking parser for `( <uint|0xhex>[ui]? [,] )` after `@group` / `@binding`.
  function parseWgslAttrUintArg(src, pos, len) {
    let i = skipWgslWs(src, pos, len);
    if (i >= len || src.charCodeAt(i) !== 40 /* '(' */) return null;
    i = skipWgslWs(src, i + 1, len);
    let val = 0;
    if (
      i + 2 <= len &&
      src.charCodeAt(i) === 48 /* '0' */ &&
      (src.charCodeAt(i + 1) === 120 /* 'x' */ || src.charCodeAt(i + 1) === 88 /* 'X' */)
    ) {
      i += 2;
      const h0 = i;
      while (i < len) {
        const c = src.charCodeAt(i);
        let digit = -1;
        if (c >= 48 && c <= 57) digit = c - 48;
        else if (c >= 97 && c <= 102) digit = c - 87;
        else if (c >= 65 && c <= 70) digit = c - 55;
        else break;
        val = val * 16 + digit;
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
      if (suf === 117 /* 'u' */ || suf === 105 /* 'i' */) i += 1;
    }
    i = skipWgslWs(src, i, len);
    if (i < len && src.charCodeAt(i) === 44 /* ',' */) {
      i = skipWgslWs(src, i + 1, len);
    }
    if (i >= len || src.charCodeAt(i) !== 41 /* ')' */) return null;
    return { value: val, end: i + 1 };
  }

  // Deterministic, zero-backtracking module-scope `@group(G) @binding(B) var(<addr>)? name : type;` matcher.
  function matchWgslGroupBindingVar(src, atIdx, len) {
    let p = atIdx;
    let group = -1;
    let binding = -1;

    if (src.startsWith('@group', p)) {
      const gRes = parseWgslAttrUintArg(src, p + 6, len);
      if (!gRes) return null;
      group = gRes.value;
      p = skipWgslWs(src, gRes.end, len);
      if (!src.startsWith('@binding', p)) return null;
      const bRes = parseWgslAttrUintArg(src, p + 8, len);
      if (!bRes) return null;
      binding = bRes.value;
      p = bRes.end;
    } else if (src.startsWith('@binding', p)) {
      const bRes = parseWgslAttrUintArg(src, p + 8, len);
      if (!bRes) return null;
      binding = bRes.value;
      p = skipWgslWs(src, bRes.end, len);
      if (!src.startsWith('@group', p)) return null;
      const gRes = parseWgslAttrUintArg(src, p + 6, len);
      if (!gRes) return null;
      group = gRes.value;
      p = gRes.end;
    } else {
      return null;
    }

    p = skipWgslWs(src, p, len);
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
    const nameStart = p;
    p += 1;
    while (p < len && isWgslIdentCharCode(src.charCodeAt(p))) p += 1;
    const varName = src.slice(nameStart, p);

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

  // Single-pass linear O(N) module-scope scanner: extracts all module-scope `@group(G) @binding(B) var`
  // declarations and function body `[start, end]` ranges while jumping over `{ ... }` bodies in O(#braces).
  function scanWgslModuleBindingsAndFnRanges(cleaned) {
    const len = cleaned.length;
    const matches = [];
    const fnBodyRanges = [];
    let i = 0;

    while (i < len) {
      const c = cleaned.charCodeAt(i);
      if (c === 64 /* '@' */) {
        const m = matchWgslGroupBindingVar(cleaned, i, len);
        if (m) {
          matches.push(m);
          i = m.end;
          continue;
        }
        i += 1;
        continue;
      }
      if (c === 123 /* '{' */) {
        const closeBrace = skipBalancedDelimitersFast(cleaned, i, '{', '}');
        i = closeBrace === -1 ? len : closeBrace + 1;
        continue;
      }
      if (
        c === 102 /* 'f' */ &&
        i + 2 < len &&
        cleaned.charCodeAt(i + 1) === 110 /* 'n' */ &&
        isWgslWsCharCode(cleaned.charCodeAt(i + 2)) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1)))
      ) {
        let q = skipWgslWs(cleaned, i + 2, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          q = skipWgslWs(cleaned, q, len);
          if (q < len && cleaned.charCodeAt(q) === 40 /* '(' */) {
            const closeParen = skipBalancedDelimitersFast(cleaned, q, '(', ')');
            if (closeParen !== -1) {
              let braceIdx = closeParen + 1;
              while (braceIdx < len) {
                const bc = cleaned.charCodeAt(braceIdx);
                if (bc === 123 /* '{' */ || bc === 59 /* ';' */) break;
                braceIdx += 1;
              }
              if (braceIdx < len && cleaned.charCodeAt(braceIdx) === 123 /* '{' */) {
                const closeBrace = skipBalancedDelimitersFast(cleaned, braceIdx, '{', '}');
                if (closeBrace !== -1) {
                  fnBodyRanges.push(braceIdx + 1, closeBrace);
                  i = closeBrace + 1;
                  continue;
                }
              }
            }
          }
        }
      }
      i += 1;
    }

    return { matches, fnBodyRanges };
  }

  // SIMD-accelerated identifier reference check across function body ranges (excludes `.ident` field access).
  function referencesWgslIdentInRanges(cleaned, ranges, ident) {
    const identLen = ident.length;
    for (let r = 0; r < ranges.length; r += 2) {
      const start = ranges[r];
      const end = ranges[r + 1];
      let pos = start;
      while (pos + identLen <= end) {
        const idx = cleaned.indexOf(ident, pos);
        if (idx === -1 || idx + identLen > end) break;
        const beforeOk =
          idx === start ||
          (!isWgslIdentCharCode(cleaned.charCodeAt(idx - 1)) &&
            cleaned.charCodeAt(idx - 1) !== 46 /* '.' */);
        const afterIdx = idx + identLen;
        const afterOk = afterIdx >= end || !isWgslIdentCharCode(cleaned.charCodeAt(afterIdx));
        if (beforeOk && afterOk) return true;
        pos = idx + 1;
      }
    }
    return false;
  }

  function classifyWgslBindingDecl(m) {
    let entry = null;
    if (m.addrRaw.length > 0) {
      const commaIdx = m.addrRaw.indexOf(',');
      const space = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
        .trim()
        .toLowerCase();
      if (space === 'uniform') {
        entry = { binding: m.binding, kind: 'uniform' };
      } else if (space === 'storage') {
        // Per WGSL spec, `var<storage>` with omitted access mode defaults to `read`
        // (read-only storage). Match Native Dawn layout_model.h: only explicit
        // `read_write` / `write` access modes classify as writable `storage`.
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
        entry = {
          binding: m.binding,
          kind: access === 'read_write' || access === 'write' ? 'storage' : 'read-only-storage',
        };
      }
    } else if (
      m.typeRaw.startsWith('sampler_comparison') &&
      (m.typeRaw.length === 18 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(18)))
    ) {
      entry = { binding: m.binding, kind: 'sampler', comparison: true };
    } else if (
      m.typeRaw.startsWith('sampler') &&
      (m.typeRaw.length === 7 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(7)))
    ) {
      entry = { binding: m.binding, kind: 'sampler' };
    } else if (m.typeRaw.startsWith('texture_storage_')) {
      let pEnd = 16;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      entry = {
        binding: m.binding,
        kind: 'storage-texture',
        viewDimension: classifyWgslTextureDim(prefix),
      };
      const ltIdx = m.typeRaw.indexOf('<', pEnd);
      const gtIdx = ltIdx !== -1 ? m.typeRaw.indexOf('>', ltIdx + 1) : -1;
      if (ltIdx !== -1 && gtIdx > ltIdx + 1) {
        const inner = m.typeRaw.slice(ltIdx + 1, gtIdx);
        const commaIdx = inner.indexOf(',');
        const fmt = (commaIdx === -1 ? inner : inner.slice(0, commaIdx)).trim();
        if (fmt.length > 0) {
          entry.storageFormat = fmt;
        }
        if (commaIdx !== -1) {
          const nextComma = inner.indexOf(',', commaIdx + 1);
          const rawAccess = (
            nextComma === -1 ? inner.slice(commaIdx + 1) : inner.slice(commaIdx + 1, nextComma)
          )
            .trim()
            .toLowerCase();
          if (rawAccess === 'read_write') {
            entry.storageAccess = 'read-write';
          } else if (rawAccess === 'read') {
            entry.storageAccess = 'read-only';
          }
          // Default `write` omits `storageAccess` (interpreted as 'write-only') to preserve
          // exact shape parity with existing tests and Native Dawn layout_model.h.
        }
      }
    } else if (m.typeRaw.startsWith('texture_')) {
      let pEnd = 8;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      entry = {
        binding: m.binding,
        kind: 'texture',
        viewDimension: classifyWgslTextureDim(prefix),
      };
      if (prefix.includes('_multisampled_')) {
        entry.multisampled = true;
      }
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
    }
    return entry;
  }

  // Parses statically referenced `@group(G) @binding(N)` declarations across ALL groups in a single
  // linear-time module-scope pass, returning a `Map<groupIndex, Array<WgslBinding>>`.
  function parseWgslBindingsByGroup(wgslSource) {
    const emptyMap = new Map();
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return emptyMap;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) {
      return emptyMap;
    }
    const cacheable = wgslSource.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS;
    if (cacheable) {
      const cached = _getBoundedCache(_parsedWgslAllGroupsCache, wgslSource);
      if (cached !== undefined) return cached;
    }
    const cleaned = stripWgslComments(wgslSource);
    if (cleaned.length === 0) return emptyMap;

    const { matches, fnBodyRanges } = scanWgslModuleBindingsAndFnRanges(cleaned);
    if (matches.length === 0) {
      if (cacheable) _setBoundedCache(_parsedWgslAllGroupsCache, wgslSource, emptyMap);
      return emptyMap;
    }

    const hasFunction = fnBodyRanges.length > 0;
    const byGroup = new Map();
    for (let i = 0; i < matches.length; i += 1) {
      const m = matches[i];
      let groupMap = byGroup.get(m.group);
      if (groupMap && groupMap.has(m.binding)) continue;
      if (hasFunction && !referencesWgslIdentInRanges(cleaned, fnBodyRanges, m.varName)) {
        continue;
      }
      const entry = classifyWgslBindingDecl(m);
      if (!entry) continue;
      if (!groupMap) {
        groupMap = new Map();
        byGroup.set(m.group, groupMap);
      }
      groupMap.set(m.binding, entry);
    }

    const result = new Map();
    for (const [groupIdx, bindingMap] of byGroup.entries()) {
      result.set(
        groupIdx,
        Array.from(bindingMap.values()).sort((a, b) => a.binding - b.binding)
      );
    }
    if (cacheable) {
      _setBoundedCache(_parsedWgslAllGroupsCache, wgslSource, result);
      const g0 = result.get(0) || [];
      _setBoundedCache(_parsedWgslGroup0Cache, wgslSource, g0);
    }
    return result;
  }

  // Parses statically referenced `@group(groupIndex) @binding(N)` var declarations in WGSL source.
  function parseWgslGroupBindings(wgslSource, groupIndex = 0) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return [];
    const targetGroup = Number.isInteger(groupIndex) && groupIndex >= 0 ? groupIndex : 0;
    if (targetGroup === 0 && wgslSource.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS) {
      const cached = _getBoundedCache(_parsedWgslGroup0Cache, wgslSource);
      if (cached !== undefined) return cached;
    }
    const byGroup = parseWgslBindingsByGroup(wgslSource);
    const list = byGroup.get(targetGroup);
    return list ? list : [];
  }

  // Parses statically referenced @group(0) @binding(N) (or @binding(N) @group(0)) var declarations
  // in WGSL source, returning entries sorted and deduplicated by binding index.
  function parseWgslGroup0Bindings(wgslSource) {
    return parseWgslGroupBindings(wgslSource, 0);
  }

  function mergeWgslGroup0Bindings(vsBindings, fsBindings) {
    const byBinding = new Map();
    if (Array.isArray(vsBindings)) {
      for (let i = 0; i < vsBindings.length; i += 1) {
        byBinding.set(vsBindings[i].binding, vsBindings[i]);
      }
    }
    if (Array.isArray(fsBindings)) {
      for (let i = 0; i < fsBindings.length; i += 1) {
        const fb = fsBindings[i];
        const existing = byBinding.get(fb.binding);
        if (!existing) {
          byBinding.set(fb.binding, fb);
        } else if (existing.kind === 'read-only-storage' && fb.kind === 'storage') {
          byBinding.set(fb.binding, fb);
        }
      }
    }
    return Array.from(byBinding.values()).sort((a, b) => a.binding - b.binding);
  }

  function mergeWgslBindingsByGroup(vsByGroup, fsByGroup) {
    const merged = new Map();
    if (vsByGroup instanceof Map) {
      for (const [g, list] of vsByGroup.entries()) {
        if (Array.isArray(list) && list.length > 0) {
          merged.set(g, list);
        }
      }
    }
    if (fsByGroup instanceof Map) {
      for (const [g, list] of fsByGroup.entries()) {
        if (!Array.isArray(list) || list.length === 0) continue;
        const existing = merged.get(g);
        merged.set(g, existing ? mergeWgslGroup0Bindings(existing, list) : list);
      }
    }
    return merged;
  }

  // Checks whether an explicit BindGroupLayout's entries satisfy every binding declared
  // and statically referenced by a WGSL shader (or VS+FS pair) for that bind group.
  function isExplicitLayoutCompatibleWithWgsl(groupEntries, wgslBindings) {
    if (!Array.isArray(wgslBindings) || wgslBindings.length === 0) return true;
    if (!Array.isArray(groupEntries)) return true;

    for (let i = 0; i < wgslBindings.length; i += 1) {
      const b = wgslBindings[i];
      let e = null;
      for (let j = 0; j < groupEntries.length; j += 1) {
        const cand = groupEntries[j];
        if (cand && cand.binding === b.binding) {
          e = cand;
          break;
        }
      }
      if (!e) return false;
      switch (b.kind) {
        case 'uniform':
          if (!(e.buffer && (!e.buffer.type || e.buffer.type === 'uniform'))) return false;
          break;
        case 'read-only-storage':
          if (!(e.buffer && (e.buffer.type === 'read-only-storage' || e.buffer.type === 'storage'))) {
            return false;
          }
          break;
        case 'storage':
          if (!(e.buffer && e.buffer.type === 'storage')) return false;
          break;
        case 'texture': {
          if (!e.texture) return false;
          // Mirror Native Dawn #2311: reject explicit layouts whose texture sampleType
          // disagrees with the WGSL declaration (depth / uint / sint vs float).
          const layoutSampleType = e.texture.sampleType || 'float';
          if (b.sampleType === 'depth') {
            if (layoutSampleType !== 'depth') return false;
          } else if (b.sampleType === 'uint') {
            if (layoutSampleType !== 'uint') return false;
          } else if (b.sampleType === 'sint') {
            if (layoutSampleType !== 'sint') return false;
          } else if (
            layoutSampleType === 'depth' ||
            layoutSampleType === 'uint' ||
            layoutSampleType === 'sint'
          ) {
            return false;
          }
          // Enforce viewDimension parity (cube / cube-array / 3d / 2d-array / 1d / 2d).
          if (b.viewDimension && (e.texture.viewDimension || '2d') !== b.viewDimension) {
            return false;
          }
          // Enforce multisampled parity (texture_multisampled_2d / texture_depth_multisampled_2d).
          if (Boolean(e.texture.multisampled) !== Boolean(b.multisampled)) {
            return false;
          }
          break;
        }
        case 'storage-texture': {
          if (!e.storageTexture) return false;
          if (b.viewDimension && (e.storageTexture.viewDimension || '2d') !== b.viewDimension) {
            return false;
          }
          if (
            b.storageFormat &&
            e.storageTexture.format &&
            e.storageTexture.format.toLowerCase() !== b.storageFormat.toLowerCase()
          ) {
            return false;
          }
          const expectedAccess = b.storageAccess || 'write-only';
          const layoutAccess = e.storageTexture.access || 'write-only';
          if (layoutAccess !== expectedAccess) {
            return false;
          }
          break;
        }
        case 'sampler': {
          if (!e.sampler) return false;
          const layoutSamplerType = e.sampler.type || 'filtering';
          if (b.comparison) {
            if (layoutSamplerType !== 'comparison') return false;
          } else if (layoutSamplerType === 'comparison') {
            return false;
          }
          break;
        }
        default:
          return false;
      }
    }
    return true;
  }

  // Validates an explicit PipelineLayout across `@group(0)` AND any statically referenced
  // higher groups (`@group(1..3)`, including `ro_pack` @group(3) @binding(5), `st_spill`
  // @group(3) @binding(6), and `rt_arena` @group(3) @binding(16..21)).
  function isExplicitPipelineLayoutCompatibleWithWgsl(handler, layoutMeta, bindingsByGroup) {
    if (!layoutMeta || !(bindingsByGroup instanceof Map) || bindingsByGroup.size === 0) {
      return true;
    }
    const g0 = bindingsByGroup.get(0);
    if (g0 && g0.length > 0 && !isExplicitLayoutCompatibleWithWgsl(layoutMeta.group0Entries, g0)) {
      return false;
    }
    if (!Array.isArray(layoutMeta.groupBglIds)) {
      // Manifest or partial layout metadata: fail-open on higher groups just like group0Entries===null.
      return true;
    }
    const bglMap = handler && handler.bindGroupLayouts;
    for (const [groupIdx, groupBindings] of bindingsByGroup.entries()) {
      if (groupIdx === 0 || !Array.isArray(groupBindings) || groupBindings.length === 0) {
        continue;
      }
      if (groupIdx >= layoutMeta.groupBglIds.length) {
        return false;
      }
      const bglId = layoutMeta.groupBglIds[groupIdx];
      if (!bglId) {
        return false;
      }
      const bglRecord = bglMap && typeof bglMap.get === 'function' ? bglMap.get(bglId) : null;
      if (!bglRecord) {
        return false;
      }
      if (
        Array.isArray(bglRecord.entries) &&
        !isExplicitLayoutCompatibleWithWgsl(bglRecord.entries, groupBindings)
      ) {
        return false;
      }
    }
    return true;
  }

  // Resolves the WebGPU shader stage entry point: defaults to vs_main/fs_main/cs_main per
  // docs/gpu_commands.md, while honoring explicit entryPoint metadata and WGSL source declarations
  // (such as legacy `@fragment fn ps_main` from older packs).
  function resolveShaderEntryPoint(shaderEntry, stage) {
    const defaultEntryPoint = DEFAULT_ENTRY_POINTS[stage] || 'vs_main';
    const explicit =
      normalizeEntryPointName(shaderEntry && shaderEntry.entryPoint) ||
      normalizeEntryPointName(shaderEntry && shaderEntry.entry_point);
    const sourceText = getShaderSourceText(shaderEntry);
    const declared = sourceText ? findWgslStageEntryPoints(sourceText, stage) : [];

    let entryPoint = defaultEntryPoint;
    let reason = 'default';

    if (declared.length > 0) {
      if (explicit && declared.includes(explicit)) {
        entryPoint = explicit;
        reason = explicit === defaultEntryPoint ? 'default' : 'metadata+source';
      } else if (declared.includes(defaultEntryPoint)) {
        entryPoint = defaultEntryPoint;
        reason = 'default';
      } else {
        entryPoint = declared[0];
        reason = explicit ? 'source-override' : 'source-inspect';
      }
    } else if (explicit) {
      entryPoint = explicit;
      reason = explicit === defaultEntryPoint ? 'default' : 'metadata';
    }

    return {
      entryPoint,
      defaultEntryPoint,
      remapped: entryPoint !== defaultEntryPoint,
      reason,
    };
  }

  // ---- FSSM SPI_PS_INPUT_CNTL inter-stage @location remap for CreateRenderPipeline2 (#2085) ----

  function resolveStageReflectionEntry(processor, shaderId, entry, stageName) {
    if (!processor || !entry) return null;
    if (typeof processor._resolveShaderReflection === 'function') {
      try {
        const direct = processor._resolveShaderReflection(shaderId, entry, stageName);
        if (direct) return direct;
      } catch (_) {
        // Ignore custom mock errors.
      }
    }
    const reg = processor.reflectionRegistry;
    if (!reg || typeof reg !== 'object') return null;
    const hashKey =
      (typeof entry.resolvedHash === 'string' && entry.resolvedHash.length > 0 && entry.resolvedHash) ||
      (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0 && entry.requestedHash) ||
      (typeof entry.hashHex === 'string' && entry.hashHex.length > 0 && entry.hashHex) ||
      null;
    if (!hashKey) return null;
    try {
      if (typeof reg.getStageReflection === 'function') return reg.getStageReflection(hashKey) || null;
      if (typeof reg.getStage === 'function') return reg.getStage(hashKey) || null;
      if (typeof reg.getShaderReflection === 'function') return reg.getShaderReflection(hashKey) || null;
    } catch (_) {
      return null;
    }
    return null;
  }

  function resolveFullWgslForInterstageRemap(processor, fsEntry) {
    if (!fsEntry) return null;
    if (typeof fsEntry._interstageCode === 'string' && fsEntry._interstageCode.length > 0) {
      return fsEntry._interstageCode;
    }
    if (
      wgslCompat &&
      typeof wgslCompat.getRegisteredShaderModuleSource === 'function' &&
      fsEntry.module
    ) {
      const regSrc = wgslCompat.getRegisteredShaderModuleSource(fsEntry.module);
      if (typeof regSrc === 'string' && regSrc.length > 0) return regSrc;
    }
    const hashKey =
      (typeof fsEntry.resolvedHash === 'string' && fsEntry.resolvedHash.length > 0 && fsEntry.resolvedHash) ||
      (typeof fsEntry.requestedHash === 'string' && fsEntry.requestedHash.length > 0 && fsEntry.requestedHash) ||
      (typeof fsEntry.hashHex === 'string' && fsEntry.hashHex.length > 0 && fsEntry.hashHex) ||
      null;
    if (hashKey && processor && processor.wgslPackCache && typeof processor.wgslPackCache.getWgsl === 'function') {
      try {
        const packSrc = processor.wgslPackCache.getWgsl(hashKey, 'fragment') || processor.wgslPackCache.getWgsl(hashKey);
        if (typeof packSrc === 'string' && packSrc.length > 0) return packSrc;
      } catch (_) {
        // Non-fatal: fall back to entry.code.
      }
    }
    if (typeof fsEntry.code === 'string' && fsEntry.code.length > 0) {
      return fsEntry.code;
    }
    return null;
  }

  function resolveInterstageRemappedFragmentModule(handler, vsId, vs, fsId, fs, fsEntryPoint) {
    if (!fs || !fs.module || !vs || !handler || !handler.device) {
      return fs ? fs.module : null;
    }
    if (
      !wgslCompat ||
      typeof wgslCompat.computeInterstageLocationRemaps !== 'function' ||
      typeof wgslCompat.remapPsInputLocationsWgsl !== 'function' ||
      typeof wgslCompat.extractStageParamArray !== 'function'
    ) {
      return fs.module;
    }
    const processor = handler.processor;
    if (!processor || !processor.reflectionRegistry) {
      return fs.module;
    }
    const vsRefl = resolveStageReflectionEntry(processor, vsId, vs, 'vertex');
    const fsRefl = resolveStageReflectionEntry(processor, fsId, fs, 'fragment');
    if (!vsRefl || !fsRefl) {
      return fs.module;
    }
    const vsOutputs = wgslCompat.extractStageParamArray(vsRefl, 'vs_outputs', 'vsOutputs');
    const psInputs = wgslCompat.extractStageParamArray(fsRefl, 'ps_inputs', 'psInputs');
    if (!vsOutputs || vsOutputs.length === 0 || !psInputs || psInputs.length === 0) {
      return fs.module;
    }
    const remaps = wgslCompat.computeInterstageLocationRemaps(vsOutputs, psInputs);
    if (!Array.isArray(remaps) || remaps.length === 0) {
      return fs.module;
    }

    const fsHash =
      (typeof fs.resolvedHash === 'string' && fs.resolvedHash) ||
      (typeof fs.requestedHash === 'string' && fs.requestedHash) ||
      (typeof fs.hashHex === 'string' && fs.hashHex) ||
      `fs:${fsId}`;
    const ep = fsEntryPoint || DEFAULT_ENTRY_POINTS.fragment;
    let sig = '';
    for (let i = 0; i < remaps.length; i += 1) {
      if (i > 0) sig += ',';
      sig += `${remaps[i].psLocation}->${remaps[i].vsLocation}`;
    }
    const cacheKey = `${fsHash}|${ep}|${sig}`;

    const cache = handler._interstageFsModules;
    if (cache) {
      if (cache._device && cache._device !== handler.device) {
        cache.clear();
      }
      cache._device = handler.device;
      if (cache.has(cacheKey)) {
        const hit = cache.get(cacheKey);
        cache.delete(cacheKey);
        cache.set(cacheKey, hit);
        if (handler.telemetry) {
          handler.telemetry.interstageRemapCacheHits =
            (handler.telemetry.interstageRemapCacheHits || 0) + 1;
        }
        return hit;
      }
    }

    const fsCode = resolveFullWgslForInterstageRemap(processor, fs);
    if (!fsCode) {
      return fs.module;
    }
    const patched = wgslCompat.remapPsInputLocationsWgsl(fsCode, remaps, {
      psEntryPoint: ep,
      vsOutputs,
    });
    if (!patched || !patched.patched || typeof patched.psCode !== 'string') {
      return fs.module;
    }
    if (typeof handler.device.createShaderModule !== 'function') {
      return fs.module;
    }
    let remappedModule = null;
    try {
      remappedModule = handler.device.createShaderModule({
        label: `${fsHash}:interstage-remap`,
        code: patched.psCode,
      });
    } catch (_) {
      return fs.module;
    }
    if (!remappedModule) {
      return fs.module;
    }
    if (cache) {
      cache.set(cacheKey, remappedModule);
      while (cache.size > MAX_INTERSTAGE_FS_MODULES) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey === undefined) break;
        cache.delete(oldestKey);
      }
    }
    if (handler.telemetry) {
      handler.telemetry.interstagePatchedPipelines =
        (handler.telemetry.interstagePatchedPipelines || 0) + 1;
      handler.telemetry.interstageLocationRemapFixes =
        (handler.telemetry.interstageLocationRemapFixes || 0) +
        (patched.locationRemapFixes || remaps.length);
    }
    return remappedModule;
  }

  // ---- Stage reflection, WGSL buffer minBindingSize hints, & VS->PS inter-stage compat ----

  function resolveFullWgslForInterstage(processor, entry, stageName) {
    if (!entry) return null;
    if (typeof entry._interstageCode === 'string' && entry._interstageCode.length > 0) {
      return entry._interstageCode;
    }
    if (
      wgslCompat &&
      typeof wgslCompat.getRegisteredShaderModuleSource === 'function' &&
      entry.module
    ) {
      const regSrc = wgslCompat.getRegisteredShaderModuleSource(entry.module);
      if (typeof regSrc === 'string' && regSrc.length > 0) return regSrc;
    }
    const hashKey =
      (typeof entry.resolvedHash === 'string' && entry.resolvedHash.length > 0 && entry.resolvedHash) ||
      (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0 && entry.requestedHash) ||
      (typeof entry.hashHex === 'string' && entry.hashHex.length > 0 && entry.hashHex) ||
      null;
    if (
      hashKey &&
      processor &&
      processor.wgslPackCache &&
      typeof processor.wgslPackCache.getWgsl === 'function'
    ) {
      try {
        const packSrc =
          (stageName && processor.wgslPackCache.getWgsl(hashKey, stageName)) ||
          processor.wgslPackCache.getWgsl(hashKey);
        if (typeof packSrc === 'string' && packSrc.length > 0) return packSrc;
      } catch (_) {
        // Non-fatal: fall through to entry.code.
      }
    }
    return getShaderSourceText(entry);
  }

  function roundUpAlign(val, align) {
    if (align <= 1) return val;
    const rem = val % align;
    return rem === 0 ? val : val + (align - rem);
  }

  function splitTopLevelCommas(text) {
    const parts = [];
    let depth = 0;
    let start = 0;
    for (let i = 0; i < text.length; i += 1) {
      const ch = text[i];
      if (ch === '<' || ch === '(' || ch === '[') depth += 1;
      else if (ch === '>' || ch === ')' || ch === ']') depth = Math.max(0, depth - 1);
      else if (ch === ',' && depth === 0) {
        parts.push(text.slice(start, i).trim());
        start = i + 1;
      }
    }
    const tail = text.slice(start).trim();
    if (tail.length > 0) parts.push(tail);
    return parts;
  }

  function resolveWgslTypeLayout(typeText, structBodies, depth) {
    if (depth > 4 || typeof typeText !== 'string') return null;
    const t = typeText.trim();
    if (!t) return null;
    if (t === 'f32' || t === 'i32' || t === 'u32' || t === 'atomic<u32>' || t === 'atomic<i32>') {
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
      const args = splitTopLevelCommas(inner);
      if (args.length === 0) return null;
      const elemLayout = resolveWgslTypeLayout(args[0], structBodies, depth + 1);
      if (!elemLayout || elemLayout.size <= 0) return null;
      const stride = roundUpAlign(elemLayout.size, elemLayout.align);
      if (args.length >= 2) {
        const countMatch = /^(?:0[xX]([0-9a-fA-F]+)|(\d+))[ui]?$/.exec(args[1]);
        if (!countMatch) return null;
        const count =
          countMatch[1] !== undefined ? parseInt(countMatch[1], 16) : parseInt(countMatch[2], 10);
        if (!Number.isSafeInteger(count) || count <= 0) return null;
        const totalSize = stride * count;
        if (!Number.isSafeInteger(totalSize) || totalSize <= 0) return null;
        return { size: totalSize, align: elemLayout.align };
      }
      // Runtime-sized array<T>: WGSL requires at least 1 element stride in storage bindings.
      return { size: stride, align: elemLayout.align };
    }
    if (structBodies && structBodies.has(t)) {
      const body = structBodies.get(t);
      const fields = splitTopLevelCommas(body);
      let offset = 0;
      let maxAlign = 1;
      for (let i = 0; i < fields.length; i += 1) {
        const f = fields[i];
        if (!f) continue;
        const colonIdx = f.indexOf(':');
        if (colonIdx < 0) continue;
        const head = f.slice(0, colonIdx);
        const fType = f.slice(colonIdx + 1).trim();
        const layout = resolveWgslTypeLayout(fType, structBodies, depth + 1);
        if (!layout) return null;
        const alignMatch = /@align\s*\(\s*(\d+)[ui]?\s*\)/.exec(head);
        const sizeMatch = /@size\s*\(\s*(\d+)[ui]?\s*\)/.exec(head);
        const fieldAlign = alignMatch
          ? Math.max(layout.align, parseInt(alignMatch[1], 10) || layout.align)
          : layout.align;
        const fieldSize = sizeMatch
          ? Math.max(layout.size, parseInt(sizeMatch[1], 10) || layout.size)
          : layout.size;
        offset = roundUpAlign(offset, fieldAlign) + fieldSize;
        if (fieldAlign > maxAlign) maxAlign = fieldAlign;
      }
      if (offset <= 0) return null;
      return { size: roundUpAlign(offset, maxAlign), align: maxAlign };
    }
    return null;
  }

  // Parses static byte-size hints for @group(0) uniform/storage buffer variables in WGSL source.
  // Scans ONLY module-scope struct & @group(0) var declarations (skipping function bodies in O(#braces)).
  function parseWgslBufferMinBindingSizes(wgslSource) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) {
      return null;
    }
    const cacheable = wgslSource.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS;
    if (cacheable) {
      const cached = _getBoundedCache(_parsedWgslMinSizesCache, wgslSource);
      if (cached !== undefined) return cached;
    }
    const cleaned = stripWgslComments(wgslSource);
    if (!cleaned || (cleaned.indexOf('@group') === -1 && cleaned.indexOf('@binding') === -1)) {
      if (cacheable) _setBoundedCache(_parsedWgslMinSizesCache, wgslSource, null);
      return null;
    }

    const len = cleaned.length;
    let structBodies = null;
    const varMatches = [];
    let i = 0;
    while (i < len) {
      const c = cleaned.charCodeAt(i);
      if (c === 64 /* '@' */) {
        const m = matchWgslGroupBindingVar(cleaned, i, len);
        if (m) {
          if (m.group === 0 && m.addrRaw.length > 0) {
            varMatches.push(m);
          }
          i = m.end;
          continue;
        }
        i += 1;
        continue;
      }
      if (
        c === 115 /* 's' */ &&
        cleaned.startsWith('struct', i) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1))) &&
        i + 6 < len &&
        isWgslWsCharCode(cleaned.charCodeAt(i + 6))
      ) {
        let q = skipWgslWs(cleaned, i + 6, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const sName = cleaned.slice(nameStart, q);
          const openBrace = skipWgslWs(cleaned, q, len);
          if (openBrace < len && cleaned.charCodeAt(openBrace) === 123 /* '{' */) {
            const closeBrace = skipBalancedDelimitersFast(cleaned, openBrace, '{', '}');
            if (closeBrace !== -1) {
              if (!structBodies) structBodies = new Map();
              structBodies.set(sName, cleaned.slice(openBrace + 1, closeBrace));
              i = closeBrace + 1;
              continue;
            }
          }
        }
      }
      if (c === 123 /* '{' */) {
        const closeBrace = skipBalancedDelimitersFast(cleaned, i, '{', '}');
        i = closeBrace === -1 ? len : closeBrace + 1;
        continue;
      }
      i += 1;
    }

    let out = null;
    for (let k = 0; k < varMatches.length; k += 1) {
      const m = varMatches[k];
      const commaIdx = m.addrRaw.indexOf(',');
      const addrKind = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
        .trim()
        .toLowerCase();
      if (addrKind !== 'uniform' && addrKind !== 'storage') continue;
      if (!Number.isInteger(m.binding) || m.binding < 0) continue;
      const layout = resolveWgslTypeLayout(m.typeRaw, structBodies, 0);
      if (!layout || layout.size <= 0) continue;
      const minBytes = addrKind === 'storage' ? roundUpAlign(layout.size, 4) : layout.size;
      if (!out) out = new Map();
      const prev = out.get(m.binding) || 0;
      if (minBytes > prev) out.set(m.binding, minBytes);
    }
    if (cacheable) {
      _setBoundedCache(_parsedWgslMinSizesCache, wgslSource, out);
    }
    return out;
  }

  function extractReflectionGroup0MinSizes(stageRefl, outMap) {
    if (!stageRefl || typeof stageRefl !== 'object') return;
    const groupLists =
      (Array.isArray(stageRefl.bindGroupLayouts) && stageRefl.bindGroupLayouts) ||
      (Array.isArray(stageRefl.groupLayouts) && stageRefl.groupLayouts) ||
      (Array.isArray(stageRefl.group_layouts) && stageRefl.group_layouts) ||
      null;
    if (groupLists && groupLists.length > 0) {
      let entries = null;
      const g0 = groupLists[0];
      if (Array.isArray(g0)) {
        entries = g0;
      } else if (g0 && typeof g0 === 'object' && Array.isArray(g0.entries) && (g0.group === undefined || g0.group === 0)) {
        entries = g0.entries;
      } else {
        for (let i = 0; i < groupLists.length; i += 1) {
          const item = groupLists[i];
          if (item && typeof item === 'object' && item.group === 0 && Array.isArray(item.entries)) {
            entries = item.entries;
            break;
          }
        }
      }
      if (entries) {
        for (let i = 0; i < entries.length; i += 1) {
          const le = entries[i];
          if (!le || !Number.isInteger(le.binding)) continue;
          const buf = le.buffer;
          if (!buf || typeof buf !== 'object') continue;
          const rawMin =
            buf.minBindingSize !== undefined ? buf.minBindingSize : buf.min_binding_size;
          if (typeof rawMin === 'number' && Number.isFinite(rawMin) && rawMin > 0) {
            const minBytes = Math.floor(rawMin);
            const prev = outMap.get(le.binding) || 0;
            if (minBytes > prev) outMap.set(le.binding, minBytes);
          }
        }
      }
    }
    if (Array.isArray(stageRefl.bindings)) {
      for (let i = 0; i < stageRefl.bindings.length; i += 1) {
        const b = stageRefl.bindings[i];
        if (!b || (b.group !== undefined && b.group !== 0) || !Number.isInteger(b.binding)) continue;
        const rawMin =
          b.minBindingSizeBytes !== undefined
            ? b.minBindingSizeBytes
            : b.min_binding_size_bytes !== undefined
              ? b.min_binding_size_bytes
              : b.minBindingSize !== undefined
                ? b.minBindingSize
                : b.min_binding_size;
        if (typeof rawMin === 'number' && Number.isFinite(rawMin) && rawMin > 0) {
          const minBytes = Math.floor(rawMin);
          const prev = outMap.get(b.binding) || 0;
          if (minBytes > prev) outMap.set(b.binding, minBytes);
        }
      }
    }
  }

  // Mirrors Native Dawn's `fill_remap_min_sizes` (native_executor.cpp:4792): populates
  // `minBindingSize` on buffer entries in `wgslBindings` from stage reflection and WGSL
  // struct/array size hints without mutating cached `parseWgslGroup0Bindings` arrays.
  function fillRemapMinBindingSizes(wgslBindings, stageReflections, wgslSources) {
    if (!Array.isArray(wgslBindings) || wgslBindings.length === 0) return wgslBindings;
    let hasBuffer = false;
    for (let i = 0; i < wgslBindings.length; i += 1) {
      const k = wgslBindings[i] && wgslBindings[i].kind;
      if (k === 'uniform' || k === 'read-only-storage' || k === 'storage') {
        hasBuffer = true;
        break;
      }
    }
    if (!hasBuffer) return wgslBindings;

    const minByBinding = new Map();
    if (Array.isArray(stageReflections)) {
      for (let i = 0; i < stageReflections.length; i += 1) {
        if (stageReflections[i]) {
          extractReflectionGroup0MinSizes(stageReflections[i], minByBinding);
        }
      }
    }
    if (Array.isArray(wgslSources)) {
      for (let i = 0; i < wgslSources.length; i += 1) {
        const src = wgslSources[i];
        if (typeof src !== 'string' || src.length === 0) continue;
        const parsed = parseWgslBufferMinBindingSizes(src);
        if (!parsed) continue;
        for (const [binding, minBytes] of parsed.entries()) {
          const prev = minByBinding.get(binding) || 0;
          if (minBytes > prev) minByBinding.set(binding, minBytes);
        }
      }
    }
    if (minByBinding.size === 0) return wgslBindings;

    let mutated = false;
    const out = new Array(wgslBindings.length);
    for (let i = 0; i < wgslBindings.length; i += 1) {
      const b = wgslBindings[i];
      if (
        b &&
        (b.kind === 'uniform' || b.kind === 'read-only-storage' || b.kind === 'storage')
      ) {
        const hinted = minByBinding.get(b.binding) || 0;
        const existing =
          typeof b.minBindingSize === 'number' && Number.isFinite(b.minBindingSize)
            ? b.minBindingSize
            : 0;
        const eff = hinted > existing ? hinted : existing;
        if (eff > 0 && eff !== existing) {
          out[i] = { ...b, minBindingSize: eff };
          mutated = true;
          continue;
        }
      }
      out[i] = b;
    }
    return mutated ? out : wgslBindings;
  }

  // Runs `patchInterstageWgsl` (FSSM semantic @location remap + VS->PS missing @location /
  // @interpolate / type compatibility patching) on (VS, FS) with a bounded LRU cache.
  function resolveInterstageCompatModules(
    handler,
    vsId,
    vs,
    vsEntryPoint,
    fsId,
    fs,
    fsEntryPoint,
    vsRefl,
    fsRefl,
    vsFullCode,
    fsFullCode
  ) {
    const baseResult = {
      vertexModule: vs ? vs.module : null,
      fragmentModule: fs ? fs.module : null,
      effectiveFsCode: fsFullCode || null,
      patched: false,
    };
    if (!vs || !vs.module || !fs || !fs.module || !handler || !handler.device) {
      return baseResult;
    }
    if (!wgslCompat || typeof wgslCompat.patchInterstageWgsl !== 'function') {
      return baseResult;
    }
    if (typeof vsFullCode !== 'string' || vsFullCode.length === 0) {
      return baseResult;
    }
    if (typeof fsFullCode !== 'string' || fsFullCode.length === 0) {
      return baseResult;
    }

    const extractParams =
      typeof wgslCompat.extractStageParamArray === 'function'
        ? wgslCompat.extractStageParamArray
        : null;
    const vsOutputs = extractParams && vsRefl ? extractParams(vsRefl, 'vs_outputs', 'vsOutputs') : null;
    const psInputs = extractParams && fsRefl ? extractParams(fsRefl, 'ps_inputs', 'psInputs') : null;

    const hashCode =
      typeof wgslCompat.fnv1a64Hex === 'function'
        ? wgslCompat.fnv1a64Hex
        : (s) => `${s.length}`;
    const vsKey =
      (typeof vs.resolvedHash === 'string' && vs.resolvedHash) ||
      (typeof vs.requestedHash === 'string' && vs.requestedHash) ||
      (typeof vs.hashHex === 'string' && vs.hashHex) ||
      hashCode(vsFullCode);
    const fsKey =
      (typeof fs.resolvedHash === 'string' && fs.resolvedHash) ||
      (typeof fs.requestedHash === 'string' && fs.requestedHash) ||
      (typeof fs.hashHex === 'string' && fs.hashHex) ||
      hashCode(fsFullCode);

    let remapTag = '';
    if (
      vsOutputs &&
      vsOutputs.length > 0 &&
      psInputs &&
      psInputs.length > 0 &&
      typeof wgslCompat.computeInterstageLocationRemaps === 'function'
    ) {
      const remaps = wgslCompat.computeInterstageLocationRemaps(vsOutputs, psInputs);
      if (Array.isArray(remaps) && remaps.length > 0) {
        for (let i = 0; i < remaps.length; i += 1) {
          if (i > 0) remapTag += ',';
          remapTag += `${remaps[i].psLocation}->${remaps[i].vsLocation}`;
        }
      }
    }

    const vsEp = vsEntryPoint || DEFAULT_ENTRY_POINTS.vertex;
    const fsEp = fsEntryPoint || DEFAULT_ENTRY_POINTS.fragment;
    const cacheKey = `${vsKey}|${vsEp}|${fsKey}|${fsEp}|${remapTag}`;
    if (!handler._interstageCompatCache) {
      handler._interstageCompatCache = new Map();
    }
    const cache = handler._interstageCompatCache;
    if (cache._device && cache._device !== handler.device) {
      cache.clear();
      cache._codeBytes = 0;
    }
    cache._device = handler.device;
    if (typeof cache._codeBytes !== 'number') {
      cache._codeBytes = 0;
    }
    if (cache.has(cacheKey)) {
      const hit = cache.get(cacheKey);
      if (cache.size > 1) {
        cache.delete(cacheKey);
        cache.set(cacheKey, hit);
      }
      if (!hit.patched) {
        return baseResult;
      }
      if (handler.telemetry) {
        handler.telemetry.interstageRemapCacheHits =
          (handler.telemetry.interstageRemapCacheHits || 0) + 1;
        handler.telemetry.interstagePatchedPipelines =
          (handler.telemetry.interstagePatchedPipelines || 0) + 1;
      }
      return {
        vertexModule: hit.vertexModule || vs.module,
        fragmentModule: hit.fragmentModule || fs.module,
        effectiveFsCode: hit.effectiveFsCode || fsFullCode,
        patched: true,
      };
    }

    let patchResult = null;
    try {
      patchResult = wgslCompat.patchInterstageWgsl(vsFullCode, fsFullCode, {
        vsEntryPoint: vsEp,
        psEntryPoint: fsEp,
        vsOutputs,
        psInputs,
      });
    } catch (_) {
      return baseResult;
    }

    const setCompatCacheEntry = (entry) => {
      const prev = cache.get(cacheKey);
      if (prev) {
        cache._codeBytes = Math.max(0, cache._codeBytes - (prev.codeBytes || 0));
        cache.delete(cacheKey);
      }
      const nextBytes = entry.codeBytes || 0;
      cache.set(cacheKey, entry);
      cache._codeBytes += nextBytes;
      while (
        cache.size > MAX_INTERSTAGE_COMPAT_MODULES ||
        (cache.size > 1 && cache._codeBytes > MAX_INTERSTAGE_COMPAT_CODE_BYTES)
      ) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey === undefined) break;
        const oldest = cache.get(oldestKey);
        cache.delete(oldestKey);
        if (oldest) {
          cache._codeBytes = Math.max(0, cache._codeBytes - (oldest.codeBytes || 0));
        }
      }
    };

    if (!patchResult || !patchResult.patched) {
      setCompatCacheEntry({
        patched: false,
        vertexModule: null,
        fragmentModule: null,
        effectiveFsCode: null,
        codeBytes: 0,
      });
      return baseResult;
    }

    if (typeof handler.device.createShaderModule !== 'function') {
      return baseResult;
    }

    let patchedVsModule = null;
    let patchedFsModule = null;
    if (
      (patchResult.patchedStage === 'vertex' || patchResult.patchedStage === 'both') &&
      typeof patchResult.vsCode === 'string' &&
      patchResult.vsCode !== vsFullCode
    ) {
      try {
        patchedVsModule = handler.device.createShaderModule({
          label: `${vsKey}:interstage-compat`,
          code: patchResult.vsCode,
        });
      } catch (_) {
        patchedVsModule = null;
      }
    }
    if (
      (patchResult.patchedStage === 'fragment' || patchResult.patchedStage === 'both') &&
      typeof patchResult.psCode === 'string' &&
      patchResult.psCode !== fsFullCode
    ) {
      try {
        patchedFsModule = handler.device.createShaderModule({
          label: `${fsKey}:interstage-remap`,
          code: patchResult.psCode,
        });
      } catch (_) {
        patchedFsModule = null;
      }
    }

    const anyCompiled = Boolean(patchedVsModule || patchedFsModule);
    if (!anyCompiled) {
      return baseResult;
    }

    const effectiveFsCode =
      patchedFsModule && typeof patchResult.psCode === 'string' ? patchResult.psCode : fsFullCode;
    const retainedFsCode =
      patchedFsModule &&
      typeof patchResult.psCode === 'string' &&
      patchResult.psCode.length * 2 <= MAX_INTERSTAGE_COMPAT_CODE_BYTES
        ? patchResult.psCode
        : null;
    setCompatCacheEntry({
      patched: true,
      vertexModule: patchedVsModule,
      fragmentModule: patchedFsModule,
      effectiveFsCode: retainedFsCode,
      codeBytes: retainedFsCode ? retainedFsCode.length * 2 : 0,
    });

    if (handler.telemetry) {
      handler.telemetry.interstagePatchedPipelines =
        (handler.telemetry.interstagePatchedPipelines || 0) + 1;
      if (patchResult.locationRemapFixes > 0) {
        handler.telemetry.interstageLocationRemapFixes =
          (handler.telemetry.interstageLocationRemapFixes || 0) + patchResult.locationRemapFixes;
      }
    }

    return {
      vertexModule: patchedVsModule || vs.module,
      fragmentModule: patchedFsModule || fs.module,
      effectiveFsCode,
      patched: true,
    };
  }

  function shouldClearUnwrittenWriteMasks(fs, fsRefl, effectiveFsCode) {
    if (!fs) return false;
    if (fs.source === 'pack' || fs._wasCompacted === true || fsRefl !== null) {
      return true;
    }
    if (typeof effectiveFsCode !== 'string' || effectiveFsCode.length === 0) {
      return false;
    }
    if (RE_STRUCT_DECL.test(effectiveFsCode)) return true;
    if (RE_FRAG_DEPTH_BUILTIN.test(effectiveFsCode)) return true;
    if (RE_NONZERO_RETURN_LOC.test(effectiveFsCode)) return true;
    if (effectiveFsCode.indexOf('->') === -1) {
      const braceIdx = effectiveFsCode.indexOf('{');
      const endIdx = effectiveFsCode.lastIndexOf('}');
      if (
        braceIdx >= 0 &&
        endIdx > braceIdx &&
        effectiveFsCode.slice(braceIdx + 1, endIdx).trim().length > 0
      ) {
        return true;
      }
    }
    return false;
  }

  // Adapts fragment shader MRT output types (`vec4<f32>` vs `rgba*uint`/`rgba*sint`, etc.)
  // using a bounded LRU cache so Chrome/Dawn render pipeline validation passes cleanly (#2419, #663).
  function resolveFragmentTargetCompatModule(
    handler,
    fsId,
    fs,
    currentFragmentModule,
    effectiveFsCode,
    fsEntryPoint,
    targets
  ) {
    if (
      !fs ||
      !currentFragmentModule ||
      !handler ||
      !handler.device ||
      typeof effectiveFsCode !== 'string' ||
      effectiveFsCode.length === 0 ||
      !Array.isArray(targets) ||
      targets.length === 0 ||
      !wgslCompat ||
      typeof wgslCompat.patchFragmentTargetsWgsl !== 'function'
    ) {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    let targetSig = '';
    let hasActiveTarget = false;
    for (let i = 0; i < targets.length; i += 1) {
      if (i > 0) targetSig += ',';
      const t = targets[i];
      if (t && typeof t === 'object' && typeof t.format === 'string') {
        targetSig += `${t.format}:${t.writeMask !== undefined ? t.writeMask : 15}`;
        hasActiveTarget = true;
      } else {
        targetSig += '_';
      }
    }
    if (!hasActiveTarget) {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    const hashCode =
      typeof wgslCompat.fnv1a64Hex === 'function'
        ? wgslCompat.fnv1a64Hex
        : (s) => `${s.length}`;
    const fsKey =
      (typeof fs.resolvedHash === 'string' && fs.resolvedHash) ||
      (typeof fs.requestedHash === 'string' && fs.requestedHash) ||
      (typeof fs.hashHex === 'string' && fs.hashHex) ||
      `fs:${fsId}:${hashCode(effectiveFsCode)}`;
    const ep = fsEntryPoint || DEFAULT_ENTRY_POINTS.fragment;
    const cacheKey = `${fsKey}|${ep}|${targetSig}`;
    if (!handler._fragmentTargetCompatCache) {
      handler._fragmentTargetCompatCache = new Map();
    }
    const cache = handler._fragmentTargetCompatCache;
    if (cache._device && cache._device !== handler.device) {
      cache.clear();
      cache._codeBytes = 0;
    }
    cache._device = handler.device;
    if (typeof cache._codeBytes !== 'number') {
      cache._codeBytes = 0;
    }
    if (cache.has(cacheKey)) {
      const hit = cache.get(cacheKey);
      if (cache.size > 1) {
        cache.delete(cacheKey);
        cache.set(cacheKey, hit);
      }
      if (!hit.patched) {
        return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
      }
      return {
        fragmentModule: hit.fragmentModule || currentFragmentModule,
        effectiveFsCode: hit.effectiveFsCode || effectiveFsCode,
        patched: true,
      };
    }

    const setMrtCacheEntry = (entry) => {
      const prev = cache.get(cacheKey);
      if (prev) {
        cache._codeBytes = Math.max(0, cache._codeBytes - (prev.codeBytes || 0));
        cache.delete(cacheKey);
      }
      const nextBytes = entry.codeBytes || 0;
      cache.set(cacheKey, entry);
      cache._codeBytes += nextBytes;
      while (
        cache.size > MAX_INTERSTAGE_COMPAT_MODULES ||
        (cache.size > 1 && cache._codeBytes > MAX_INTERSTAGE_COMPAT_CODE_BYTES)
      ) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey === undefined) break;
        const oldest = cache.get(oldestKey);
        cache.delete(oldestKey);
        if (oldest) {
          cache._codeBytes = Math.max(0, cache._codeBytes - (oldest.codeBytes || 0));
        }
      }
    };

    let patchResult = null;
    try {
      patchResult = wgslCompat.patchFragmentTargetsWgsl(effectiveFsCode, targets, {
        psEntryPoint: ep,
      });
    } catch (_) {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    if (!patchResult || !patchResult.patched || typeof patchResult.psCode !== 'string') {
      setMrtCacheEntry({ patched: false, fragmentModule: null, effectiveFsCode: null, codeBytes: 0 });
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    if (typeof handler.device.createShaderModule !== 'function') {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    let patchedModule = null;
    try {
      patchedModule = handler.device.createShaderModule({
        label: `${fsKey}:mrt-target-compat`,
        code: patchResult.psCode,
      });
    } catch (_) {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }
    if (!patchedModule) {
      return { fragmentModule: currentFragmentModule, effectiveFsCode, patched: false };
    }

    const retainedPsCode =
      patchResult.psCode.length <= MAX_PARSED_WGSL_CACHE_ITEM_CHARS ? patchResult.psCode : null;
    setMrtCacheEntry({
      patched: true,
      fragmentModule: patchedModule,
      effectiveFsCode: retainedPsCode,
      codeBytes: retainedPsCode ? retainedPsCode.length * 2 : 0,
    });

    return {
      fragmentModule: patchedModule,
      effectiveFsCode: patchResult.psCode,
      patched: true,
    };
  }

  // ---- Pure render pipeline state normalizers ----

  function sanitizeRenderPipelinePrimitive(primitive, device, pipeId, onWarning) {
    if (primitive && primitive.unclippedDepth && !deviceHasFeature(device, 'depth-clip-control')) {
      delete primitive.unclippedDepth;
      if (typeof onWarning === 'function') {
        onWarning(
          'rp-unclipped-depth-unsupported',
          `render pipeline ${pipeId}: stripped unclippedDepth without depth-clip-control feature`
        );
      }
    }
    return primitive;
  }

  function sanitizeRenderPipelineDepthStencil(depthStencil, topology, device, pipeId, onWarning) {
    if (!depthStencil) return undefined;
    if (!isDepthOrStencilTextureFormat(depthStencil.format)) {
      if (typeof onWarning === 'function') {
        onWarning(
          `rp-invalid-ds-format:${depthStencil.format}`,
          `render pipeline ${pipeId}: dropped non-depth-stencil format ${depthStencil.format}`
        );
      }
      return undefined;
    }
    let out = depthStencil;
    if (
      out.format === 'depth32float-stencil8' &&
      !deviceHasFeature(device, 'depth32float-stencil8')
    ) {
      out = { ...out, format: 'depth24plus-stencil8' };
      if (typeof onWarning === 'function') {
        onWarning(
          'rp-depth32float-stencil8-fallback',
          `render pipeline ${pipeId}: downgraded depth32float-stencil8 to depth24plus-stencil8`
        );
      }
    }
    const topo = topology || 'triangle-list';
    if (
      (topo === 'point-list' || topo === 'line-list' || topo === 'line-strip') &&
      (out.depthBias !== 0 || out.depthBiasSlopeScale !== 0 || out.depthBiasClamp !== 0)
    ) {
      out = {
        ...out,
        depthBias: 0,
        depthBiasSlopeScale: 0,
        depthBiasClamp: 0,
      };
      if (typeof onWarning === 'function') {
        onWarning(
          `rp-depth-bias-nontriangle:${topo}`,
          `render pipeline ${pipeId}: zeroed depthBias on non-triangle topology ${topo}`
        );
      }
    }
    if (!hasStencilAspect(out.format)) {
      const sf = out.stencilFront;
      const sb = out.stencilBack;
      const nonDefaultStencil =
        (sf &&
          (sf.compare !== 'always' ||
            sf.failOp !== 'keep' ||
            sf.depthFailOp !== 'keep' ||
            sf.passOp !== 'keep')) ||
        (sb &&
          (sb.compare !== 'always' ||
            sb.failOp !== 'keep' ||
            sb.depthFailOp !== 'keep' ||
            sb.passOp !== 'keep'));
      if (nonDefaultStencil) {
        out = {
          ...out,
          stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
          stencilBack: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
        };
      }
    }
    return out;
  }

  function sanitizeRenderPipelineMultisample(multisample, targets, depthStencil, device) {
    const out = multisample
      ? { ...multisample }
      : { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false };
    if (out.count > 1) {
      let msaaOk = out.count >= 4;
      if (msaaOk && Array.isArray(targets)) {
        for (let i = 0; i < targets.length; i += 1) {
          if (targets[i] && !isMultisampleSupported(targets[i].format, device)) {
            msaaOk = false;
            break;
          }
        }
      }
      if (msaaOk && depthStencil && !isMultisampleSupported(depthStencil.format, device)) {
        msaaOk = false;
      }
      out.count = msaaOk ? 4 : 1;
    } else {
      out.count = 1;
    }
    if (out.alphaToCoverageEnabled) {
      const target0 = Array.isArray(targets) && targets.length > 0 ? targets[0] : null;
      if (out.count <= 1 || !target0 || ALPHA_LESS_COLOR_FORMATS.has(target0.format)) {
        out.alphaToCoverageEnabled = false;
      }
    }
    return out;
  }

  // ---- Pipeline descriptor building, compilation, and installation ----

  // W106: materialize lazy GPUShaderModule on first pipeline reference.
  function ensureShaderModule(handler, id) {
    if (handler.processor && typeof handler.processor.ensureShaderModule === 'function') {
      return handler.processor.ensureShaderModule(id);
    }
    return handler.processor && handler.processor.shaderModules
      ? handler.processor.shaderModules.get(id) || null
      : null;
  }

  // The exact GPURenderPipelineDescriptor for a CreateRenderPipeline2 payload at `offset`.
  function buildRenderPipelineDescriptor(handler, view, offset) {
    handler._lastBuiltRenderPipelineAutoLayout = null;
    const hdr = decodeCreateRenderPipeline2Header(view, offset, _scratchRenderHeader);
    if (!hdr) {
      handler._packetError = 'truncated or invalid CreateRenderPipeline2 packet';
      return null;
    }
    const pipeId = hdr.id;
    const vsId = hdr.vsId;
    const fsId = hdr.fsId;
    const layoutId = hdr.layoutId;
    const keyBase = hdr.keyOffset;
    let layout = handler._layoutFor(layoutId);
    const vs = handler._ensureShaderModule(vsId);
    if (!vs || !layout) {
      if (!vs) handler._packetError = `unknown vertex shader module ${vsId}`;
      return null;
    }
    const key = decodeRenderPipelineKey(view, keyBase);
    const vertexCheck = validateVertexBufferLayouts(key.buffers, handler.device);
    if (!vertexCheck.valid) {
      handler._packetError = `render pipeline vertex layout invalid: ${vertexCheck.error}`;
      return null;
    }
    const expectedAttrs = Math.min(view.getUint32(keyBase + 176, true), 16);
    let attachedAttrs = 0;
    for (let i = 0; i < key.buffers.length; i += 1) {
      const b = key.buffers[i];
      if (b) attachedAttrs += b.attributes.length;
    }
    if (attachedAttrs !== expectedAttrs) {
      handler._packetError = `render pipeline vertex layout dropped attributes (${attachedAttrs}/${expectedAttrs})`;
      return null;
    }
    for (let i = 0; i < key.targets.length; i += 1) {
      const target = key.targets[i];
      if (target && (!target.format || target.format === 'undefined')) {
        handler._packetError = `render pipeline target ${i}: invalid texture format`;
        return null;
      }
    }
    const vsEntryPoint = handler._resolveEntryPoint(vs, 'vertex');
    let vertexModule = vs.module;
    let fs = null;
    let fragmentModule = null;
    let targets = key.targets;
    const fsEntryPoint = fsId !== 0 ? null : DEFAULT_ENTRY_POINTS.fragment;
    let resolvedFsEntryPoint = fsEntryPoint;
    const vsRefl = resolveStageReflectionEntry(handler.processor, vsId, vs, 'vertex');
    let fsRefl = null;
    const vsFullCode = resolveFullWgslForInterstage(handler.processor, vs, 'vertex');
    let fsFullCode = null;
    let interstagePatched = false;
    if (fsId !== 0) {
      fs = handler._ensureShaderModule(fsId);
      if (!fs) {
        handler._packetError = `unknown fragment shader module ${fsId}`;
        return null;
      }
      fragmentModule = fs.module;
      resolvedFsEntryPoint = handler._resolveEntryPoint(fs, 'fragment');
      fsRefl = resolveStageReflectionEntry(handler.processor, fsId, fs, 'fragment');
      fsFullCode = resolveFullWgslForInterstage(handler.processor, fs, 'fragment');

      const compat = resolveInterstageCompatModules(
        handler,
        vsId,
        vs,
        vsEntryPoint,
        fsId,
        fs,
        resolvedFsEntryPoint,
        vsRefl,
        fsRefl,
        vsFullCode,
        fsFullCode
      );
      vertexModule = compat.vertexModule || vs.module;
      fragmentModule = compat.fragmentModule || fs.module;
      interstagePatched = Boolean(compat.patched);
      if (!interstagePatched) {
        // FS-only FSSM SPI_PS_INPUT_CNTL @location remap (#2085) when the combined VS+FS compat
        // patcher could not run (e.g. VS WGSL source unavailable) or found nothing to patch.
        const remappedFs = resolveInterstageRemappedFragmentModule(
          handler,
          vsId,
          vs,
          fsId,
          fs,
          resolvedFsEntryPoint
        );
        if (remappedFs && remappedFs !== fs.module) {
          fragmentModule = remappedFs;
          interstagePatched = true;
        }
      }
      const effectiveFsCode = compat.effectiveFsCode || fsFullCode;
      if (Array.isArray(targets) && targets.length > 0) {
        const targetCount = targets.length;
        const sanitizedTargets = new Array(targetCount);
        const fsWrittenLocations = shouldClearUnwrittenWriteMasks(fs, fsRefl, effectiveFsCode)
          ? (effectiveFsCode
              ? parseWgslFragmentOutputLocations(effectiveFsCode, resolvedFsEntryPoint)
              : null) ||
            (fs._fragmentOutputLocations instanceof Set ? fs._fragmentOutputLocations : null)
          : null;
        for (let idx = 0; idx < targetCount; idx += 1) {
          const t = targets[idx];
          if (!t) {
            sanitizedTargets[idx] = null;
            continue;
          }
          const checked = sanitizeColorTargetBlendState(t, handler.device, targetCount);
          if (checked.stripped) {
            handler.telemetry.strippedNonBlendableBlends += 1;
            handler._recordTelemetryWarningOnce(
              `strip-blend:${t.format}:${idx}`,
              `render pipeline ${pipeId} target ${idx}: stripped blend state on ${t.format} (${checked.reason})`
            );
          }
          let finalTarget = checked.target;
          // Mirror Native Dawn (native_executor.cpp:6375-6382): color targets the fragment shader
          // never writes must have writeMask = 0 so Dawn validation passes on MRT passes.
          if (
            fsWrittenLocations instanceof Set &&
            !fsWrittenLocations.has(idx) &&
            finalTarget.writeMask !== 0
          ) {
            finalTarget = { ...finalTarget, writeMask: 0 };
            if (handler.telemetry) {
              handler.telemetry.writeMasksCleared =
                (handler.telemetry.writeMasksCleared || 0) + 1;
            }
          }
          sanitizedTargets[idx] = finalTarget;
        }
        targets = sanitizedTargets;
        const mrtCompat = resolveFragmentTargetCompatModule(
          handler,
          fsId,
          fs,
          fragmentModule,
          effectiveFsCode,
          resolvedFsEntryPoint,
          targets
        );
        if (mrtCompat.patched && mrtCompat.fragmentModule) {
          fragmentModule = mrtCompat.fragmentModule;
          interstagePatched = true;
        }
      }
    } else if (key.colorTargetCount > 0) {
      // No pixel shader but color targets: an empty fragment stage that writes nothing.
      if (!handler.emptyFragment) {
        handler.emptyFragment = handler.device.createShaderModule({ code: EMPTY_FRAGMENT_WGSL });
      }
      fragmentModule = handler.emptyFragment;
      const noWriteTargets = new Array(targets.length);
      for (let i = 0; i < targets.length; i += 1) {
        const t = targets[i];
        noWriteTargets[i] = t ? { format: t.format, writeMask: 0 } : null;
      }
      targets = noWriteTargets;
    }

    const warnOnce = (warnKey, msg) => handler._recordTelemetryWarningOnce(warnKey, msg);

    // Dawn-strict primitive sanitization: gate unclippedDepth on depth-clip-control.
    sanitizeRenderPipelinePrimitive(key.primitive, handler.device, pipeId, warnOnce);

    // Dawn-strict depthStencil sanitization (#1904/#1940 parity).
    const depthStencil = sanitizeRenderPipelineDepthStencil(
      key.depthStencil,
      key.primitive ? key.primitive.topology : 'triangle-list',
      handler.device,
      pipeId,
      warnOnce
    );

    // Dawn-strict multisample sanitization: count must be 1 or 4 (and all targets must support MSAA),
    // and alphaToCoverageEnabled requires count > 1 plus an alpha-capable target 0.
    const multisample = sanitizeRenderPipelineMultisample(
      key.multisample,
      targets,
      depthStencil,
      handler.device
    );

    const vsSource = vsFullCode || getShaderSourceText(vs) || null;
    const fsSource = fs ? fsFullCode || getShaderSourceText(fs) || null : null;
    const vsPreByGroup =
      vs && !vsFullCode && vs._parsedWgslBindings && vs._parsedWgslBindings.byGroup instanceof Map
        ? vs._parsedWgslBindings.byGroup
        : null;
    const fsPreByGroup =
      fs && !fsFullCode && fs._parsedWgslBindings && fs._parsedWgslBindings.byGroup instanceof Map
        ? fs._parsedWgslBindings.byGroup
        : null;
    const mergedByGroup = mergeWgslBindingsByGroup(
      vsPreByGroup || (vsSource ? parseWgslBindingsByGroup(vsSource) : null),
      fsPreByGroup || (fsSource ? parseWgslBindingsByGroup(fsSource) : null)
    );
    const rawWgslBindings = mergedByGroup.get(0) || [];
    const wgslBindings = fillRemapMinBindingSizes(
      rawWgslBindings,
      [vsRefl, fsRefl],
      [vsFullCode || vsSource, fsFullCode || fsSource]
    );
    let autoLayoutRemap = false;
    const layoutMeta = layoutId !== 0 ? handler.pipelineLayoutMeta.get(layoutId) : null;
    if (
      layoutId !== 0 &&
      layoutMeta &&
      !isExplicitPipelineLayoutCompatibleWithWgsl(handler, layoutMeta, mergedByGroup)
    ) {
      layout = 'auto';
      autoLayoutRemap = true;
      handler._lastBuiltRenderPipelineAutoLayout = {
        autoLayoutRemap: true,
        wgslBindings,
        interstagePatched,
      };
      handler._recordTelemetryWarningOnce(
        `auto-layout-remap:render:${pipeId}:${layoutId}`,
        `render pipeline ${pipeId}: explicit layout ${layoutId} incompatible with WGSL @group(0) bindings; falling back to layout:'auto'`
      );
    } else {
      handler._lastBuiltRenderPipelineAutoLayout = {
        autoLayoutRemap: false,
        wgslBindings,
        interstagePatched,
      };
    }

    if (layoutId === 0 || autoLayoutRemap) {
      handler.telemetry.autoLayoutFallbacks += 1;
    } else if (layoutMeta && layoutMeta.isSingleGroup0) {
      handler.telemetry.rootSigGroup0Layouts += 1;
    }
    if (depthStencil && isDepthTextureFormat(depthStencil.format) && view.getUint8(keyBase + 122) === 0) {
      handler.telemetry.depthCompareDefaults += 1;
    }

    const descriptor = {
      layout,
      vertex: { module: vertexModule, entryPoint: vsEntryPoint, buffers: key.buffers },
      primitive: key.primitive,
      multisample,
    };
    if (depthStencil) descriptor.depthStencil = depthStencil;
    if (fragmentModule) {
      descriptor.fragment = {
        module: fragmentModule,
        entryPoint: resolvedFsEntryPoint || DEFAULT_ENTRY_POINTS.fragment,
        targets,
      };
    }
    return descriptor;
  }

  // ---- Pass-compatible render pipeline descriptor templates & bounded 256-entry LRU (#2419, #663) ----

  function cloneBlendComponent(comp) {
    if (!comp || typeof comp !== 'object') return undefined;
    return {
      operation: comp.operation,
      srcFactor: comp.srcFactor,
      dstFactor: comp.dstFactor,
    };
  }

  function cloneColorTargetDescriptor(target, overrideFormat) {
    if (!target || typeof target !== 'object') return null;
    const out = {
      format: overrideFormat !== undefined ? overrideFormat : target.format,
    };
    if (target.writeMask !== undefined) {
      out.writeMask = target.writeMask;
    }
    if (target.blend && typeof target.blend === 'object') {
      const blend = {};
      if (target.blend.color) blend.color = cloneBlendComponent(target.blend.color);
      if (target.blend.alpha) blend.alpha = cloneBlendComponent(target.blend.alpha);
      out.blend = blend;
    }
    return out;
  }

  function cloneStencilFace(face) {
    if (!face || typeof face !== 'object') return undefined;
    return {
      compare: face.compare,
      failOp: face.failOp,
      depthFailOp: face.depthFailOp,
      passOp: face.passOp,
    };
  }

  function cloneDepthStencilDescriptor(ds, overrideFormat) {
    if (!ds || typeof ds !== 'object') return null;
    const out = {
      format: overrideFormat !== undefined ? overrideFormat : ds.format,
    };
    if (ds.depthWriteEnabled !== undefined) out.depthWriteEnabled = ds.depthWriteEnabled;
    if (ds.depthCompare !== undefined) out.depthCompare = ds.depthCompare;
    if (ds.stencilFront) out.stencilFront = cloneStencilFace(ds.stencilFront);
    if (ds.stencilBack) out.stencilBack = cloneStencilFace(ds.stencilBack);
    if (ds.stencilReadMask !== undefined) out.stencilReadMask = ds.stencilReadMask;
    if (ds.stencilWriteMask !== undefined) out.stencilWriteMask = ds.stencilWriteMask;
    if (ds.depthBias !== undefined) out.depthBias = ds.depthBias;
    if (ds.depthBiasSlopeScale !== undefined) out.depthBiasSlopeScale = ds.depthBiasSlopeScale;
    if (ds.depthBiasClamp !== undefined) out.depthBiasClamp = ds.depthBiasClamp;
    return out;
  }

  function isLruManagedPackShaderModule(proc, shaderId, shaderEntry, stageModule) {
    return Boolean(
      shaderId !== 0 &&
        shaderEntry &&
        shaderEntry.source === 'pack' &&
        stageModule &&
        shaderEntry.module === stageModule &&
        proc &&
        proc._shaderModuleLru &&
        typeof proc._shaderModuleLru.has === 'function' &&
        proc._shaderModuleLru.has(shaderId)
    );
  }

  function buildRenderPipelineDescriptorTemplate(proc, descriptor, vsId, fsId, vs, fs) {
    if (!descriptor || typeof descriptor !== 'object' || !descriptor.vertex) return null;
    const vsModule = descriptor.vertex.module || null;
    const retainVsModule = !isLruManagedPackShaderModule(proc, vsId, vs, vsModule);
    const tpl = {
      layout: descriptor.layout,
      vertex: {
        module: retainVsModule ? vsModule : null,
        entryPoint: descriptor.vertex.entryPoint,
        buffers: descriptor.vertex.buffers,
      },
      primitive: descriptor.primitive ? { ...descriptor.primitive } : { topology: 'triangle-list' },
      multisample: descriptor.multisample
        ? { ...descriptor.multisample }
        : { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
      depthStencil: descriptor.depthStencil
        ? cloneDepthStencilDescriptor(descriptor.depthStencil)
        : null,
      fragment: null,
    };
    if (descriptor.fragment && typeof descriptor.fragment === 'object') {
      const fsModule = descriptor.fragment.module || null;
      const retainFsModule = !isLruManagedPackShaderModule(proc, fsId, fs, fsModule);
      const srcTargets = Array.isArray(descriptor.fragment.targets) ? descriptor.fragment.targets : [];
      const clonedTargets = new Array(srcTargets.length);
      for (let i = 0; i < srcTargets.length; i += 1) {
        clonedTargets[i] = srcTargets[i] ? cloneColorTargetDescriptor(srcTargets[i]) : null;
      }
      tpl.fragment = {
        module: retainFsModule ? fsModule : null,
        entryPoint: descriptor.fragment.entryPoint || DEFAULT_ENTRY_POINTS.fragment,
        targets: clonedTargets,
      };
    }
    return tpl;
  }

  function getPassCompatibleVariantCache(handlerOrProc, device, createIfMissing) {
    const owner = (handlerOrProc && handlerOrProc.processor) || handlerOrProc;
    if (!owner || typeof owner !== 'object') return null;
    let cache = owner._passCompatibleRenderPipelines;
    if (!cache) {
      if (!createIfMissing) return null;
      cache = {
        device: device || null,
        entries: new Map(),
        byPipelineId: new Map(),
      };
      owner._passCompatibleRenderPipelines = cache;
      return cache;
    }
    if (device && cache.device !== device) {
      cache.entries.clear();
      cache.byPipelineId.clear();
      cache.device = device;
    }
    return cache;
  }

  function invalidatePassCompatibleRenderPipelines(handlerOrProc, pipelineId) {
    const cache = getPassCompatibleVariantCache(handlerOrProc, null, false);
    if (!cache || cache.entries.size === 0) return 0;
    const keys = cache.byPipelineId.get(pipelineId);
    if (!keys || keys.size === 0) return 0;
    let removed = 0;
    for (const k of keys) {
      if (cache.entries.delete(k)) removed += 1;
    }
    cache.byPipelineId.delete(pipelineId);
    return removed;
  }

  function clearPassCompatibleRenderPipelines(handlerOrProc) {
    const cache = getPassCompatibleVariantCache(handlerOrProc, null, false);
    if (!cache) return;
    cache.entries.clear();
    cache.byPipelineId.clear();
    cache.device = null;
  }

  function setPassCompatibleVariantEntry(cache, pipelineId, variantKey, record) {
    if (cache.entries.has(variantKey)) {
      cache.entries.delete(variantKey);
    } else {
      while (cache.entries.size >= MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS) {
        const oldestKey = cache.entries.keys().next().value;
        if (oldestKey === undefined) break;
        const oldestRec = cache.entries.get(oldestKey);
        cache.entries.delete(oldestKey);
        if (oldestRec) {
          const oldSet = cache.byPipelineId.get(oldestRec.pipelineId);
          if (oldSet) {
            oldSet.delete(oldestKey);
            if (oldSet.size === 0) cache.byPipelineId.delete(oldestRec.pipelineId);
          }
        }
      }
    }
    cache.entries.set(variantKey, record);
    let keySet = cache.byPipelineId.get(pipelineId);
    if (!keySet) {
      keySet = new Set();
      cache.byPipelineId.set(pipelineId, keySet);
    }
    keySet.add(variantKey);
  }

  function resolveStageModuleForVariant(handler, proc, cachedModule, shaderId, touchedPackState) {
    if (cachedModule) return cachedModule;
    if (!shaderId) return null;
    const entry = ensureShaderModule(handler && handler.processor ? handler : { processor: proc }, shaderId);
    if (!entry || !entry.module) return null;
    if (entry.source === 'pack') {
      touchedPackState.touched = true;
    }
    return entry.module;
  }

  function faceHasNonKeepStencilOp(face) {
    if (!face || typeof face !== 'object') return false;
    if (face.failOp !== undefined && face.failOp !== 'keep') return true;
    if (face.depthFailOp !== undefined && face.depthFailOp !== 'keep') return true;
    if (face.passOp !== undefined && face.passOp !== 'keep') return true;
    return false;
  }

  function hasNonKeepStencilOps(ds) {
    if (!ds || typeof ds !== 'object') return false;
    return faceHasNonKeepStencilOp(ds.stencilFront) || faceHasNonKeepStencilOp(ds.stencilBack);
  }

  function doesDepthStencilWriteStencil(ds) {
    if (!ds || typeof ds !== 'object') return false;
    if (!ds.format || !hasStencilAspect(ds.format)) return false;
    if (ds.stencilWriteMask !== undefined && ds.stencilWriteMask === 0) return false;
    return hasNonKeepStencilOps(ds);
  }

  function buildVertexSlotMeta(vertexBuffers) {
    if (!Array.isArray(vertexBuffers) || vertexBuffers.length === 0) {
      return EMPTY_VERTEX_SLOT_META;
    }
    let out = null;
    for (let slot = 0; slot < vertexBuffers.length; slot += 1) {
      const vb = vertexBuffers[slot];
      if (!vb || typeof vb !== 'object') continue;
      const arrayStride =
        typeof vb.arrayStride === 'number' && Number.isFinite(vb.arrayStride) && vb.arrayStride >= 0
          ? Math.floor(vb.arrayStride)
          : 0;
      const stepMode = vb.stepMode === 'instance' ? 'instance' : 'vertex';
      let minVertexBytes = 0;
      const attrs = Array.isArray(vb.attributes) ? vb.attributes : null;
      if (attrs) {
        for (let j = 0; j < attrs.length; j += 1) {
          const attr = attrs[j];
          if (!attr || typeof attr !== 'object') continue;
          const off =
            typeof attr.offset === 'number' && Number.isFinite(attr.offset) && attr.offset >= 0
              ? Math.floor(attr.offset)
              : 0;
          const fmtBytes =
            typeof attr.format === 'string' && VERTEX_FORMAT_BYTE_SIZES
              ? VERTEX_FORMAT_BYTE_SIZES[attr.format] || 0
              : 0;
          const end = off + fmtBytes;
          if (end > minVertexBytes) minVertexBytes = end;
        }
      }
      if (!out) out = [];
      out.push({ slot, arrayStride, stepMode, minVertexBytes });
    }
    return out || EMPTY_VERTEX_SLOT_META;
  }

  // Which attachment properties make a pass-compatible variant necessary (pipeline census, #2419).
  // A color mismatch that only differs by an `-srgb` suffix is reported as `srgb`.
  function passVariantReasons(metaColors, passColors, metaDepth, passDepth, metaSamples, passSamples) {
    const reasons = [];
    const mc = Array.isArray(metaColors) ? metaColors : [];
    const pc = Array.isArray(passColors) ? passColors : [];
    if (mc.length !== pc.length) {
      reasons.push('colorCount');
    } else {
      let srgbOnly = true;
      let differs = false;
      for (let i = 0; i < pc.length; i += 1) {
        const a = mc[i] || null;
        const b = pc[i] || null;
        if (a === b) continue;
        differs = true;
        if (!a || !b || a.replace(/-srgb$/, '') !== b.replace(/-srgb$/, '')) srgbOnly = false;
      }
      if (differs) reasons.push(srgbOnly ? 'srgb' : 'colorFormat');
    }
    if ((metaDepth || null) !== (passDepth || null)) reasons.push('depthFormat');
    if ((metaSamples || 1) !== (passSamples || 1)) reasons.push('sampleCount');
    return reasons;
  }

  function getOrCreatePassCompatibleRenderPipeline(
    handler,
    pipelineId,
    passColorFormats,
    passDepthFormat = null,
    passSampleCount = 1,
    passDepthReadOnly = false,
    passStencilReadOnly = false
  ) {
    if (!handler) return null;
    const proc = handler.processor || handler;
    const pipelines = proc && proc.pipelines;
    const basePipeline = pipelines && typeof pipelines.get === 'function' ? pipelines.get(pipelineId) : null;
    if (!basePipeline) return null;

    const metaMap = proc && proc._pipelineMeta;
    const meta = metaMap && typeof metaMap.get === 'function' ? metaMap.get(pipelineId) : null;
    const sidecar =
      typeof basePipeline === 'object' ? _renderPipelineTemplateByObj.get(basePipeline) || null : null;
    if (!meta && !sidecar) return basePipeline;

    const passColorCount = Array.isArray(passColorFormats) ? passColorFormats.length : 0;
    const normDepth =
      typeof passDepthFormat === 'string' && passDepthFormat.length > 0 ? passDepthFormat : null;
    const normSamples =
      typeof passSampleCount === 'number' && Number.isFinite(passSampleCount) && passSampleCount >= 1
        ? Math.floor(passSampleCount)
        : 1;
    const needDepthReadOnly = Boolean(passDepthReadOnly);
    const needStencilReadOnly = Boolean(passStencilReadOnly);

    const tpl =
      meta && 'descriptorTemplate' in meta
        ? meta.descriptorTemplate
        : sidecar
          ? sidecar.descriptorTemplate
          : null;
    const metaDepthWriteEnabled =
      meta && typeof meta.depthWriteEnabled === 'boolean'
        ? meta.depthWriteEnabled
        : sidecar && typeof sidecar.depthWriteEnabled === 'boolean'
          ? sidecar.depthWriteEnabled
          : Boolean(tpl && tpl.depthStencil && tpl.depthStencil.depthWriteEnabled === true);
    const metaWritesStencil =
      meta && typeof meta.writesStencil === 'boolean'
        ? meta.writesStencil
        : sidecar && typeof sidecar.writesStencil === 'boolean'
          ? sidecar.writesStencil
          : doesDepthStencilWriteStencil(tpl && tpl.depthStencil);
    const needsDepthReadOnlyPatch = Boolean(normDepth && needDepthReadOnly && metaDepthWriteEnabled);
    const needsStencilReadOnlyPatch = Boolean(
      normDepth && needStencilReadOnly && metaWritesStencil && hasStencilAspect(normDepth)
    );

    // Zero-alloc O(1) fast path when attachment formats, depth format, sampleCount, and
    // depth/stencil read-only requirements already match.
    const metaColors =
      meta && Array.isArray(meta.colorFormats)
        ? meta.colorFormats
        : sidecar && Array.isArray(sidecar.colorFormats)
          ? sidecar.colorFormats
          : null;
    const metaDepth =
      meta && 'depthFormat' in meta
        ? meta.depthFormat || null
        : sidecar
          ? sidecar.depthFormat || null
          : null;
    const metaSamples =
      meta && typeof meta.sampleCount === 'number' && meta.sampleCount >= 1
        ? meta.sampleCount
        : sidecar && typeof sidecar.sampleCount === 'number' && sidecar.sampleCount >= 1
          ? sidecar.sampleCount
          : 1;
    if (
      !needsDepthReadOnlyPatch &&
      !needsStencilReadOnlyPatch &&
      metaDepth === normDepth &&
      metaSamples === normSamples &&
      Array.isArray(metaColors) &&
      metaColors.length === passColorCount
    ) {
      let allMatch = true;
      for (let i = 0; i < passColorCount; i += 1) {
        const pf = passColorFormats[i] || null;
        const mf = metaColors[i] || null;
        if (pf !== mf) {
          allMatch = false;
          break;
        }
      }
      if (allMatch) return basePipeline;
    }

    // Mismatch: NEVER return the incompatible basePipeline.
    const device = handler.device || (proc && proc.device) || null;
    if (!tpl || !device) return null;

    let colorSig = '';
    for (let i = 0; i < passColorCount; i += 1) {
      if (i > 0) colorSig += ',';
      colorSig += passColorFormats[i] || '_';
    }
    const variantKey =
      needsDepthReadOnlyPatch || needsStencilReadOnlyPatch
        ? `${pipelineId}|${colorSig}|d:${normDepth || ''}|s:${normSamples}|dro:${needDepthReadOnly ? 1 : 0}|sro:${needStencilReadOnly ? 1 : 0}`
        : `${pipelineId}|${colorSig}|d:${normDepth || ''}|s:${normSamples}`;
    const cache = getPassCompatibleVariantCache(handler, device, true);
    if (!cache) return null;

    const existing = cache.entries.get(variantKey);
    if (existing) {
      if (existing.basePipeline !== basePipeline) {
        invalidatePassCompatibleRenderPipelines(handler, pipelineId);
      } else {
        if (cache.entries.size > 1) {
          cache.entries.delete(variantKey);
          cache.entries.set(variantKey, existing);
        }
        if (existing.failed || existing.pending) return null;
        return existing.pipeline || null;
      }
    }

    if (handler._pipelineCensus) {
      handler._pipelineCensus.recordPassVariant(
        passVariantReasons(metaColors, passColorFormats, metaDepth, normDepth, metaSamples, normSamples)
          .concat(needsDepthReadOnlyPatch ? ['depthReadOnly'] : [])
          .concat(needsStencilReadOnlyPatch ? ['stencilReadOnly'] : [])
      );
    }

    const vsShaderId = (meta && meta.vsShaderId) || (sidecar && sidecar.vsShaderId) || 0;
    const fsShaderId = (meta && meta.fsShaderId) || (sidecar && sidecar.fsShaderId) || 0;
    const touchedPackState = { touched: false };
    const vsModule = resolveStageModuleForVariant(
      handler,
      proc,
      tpl.vertex ? tpl.vertex.module : null,
      vsShaderId,
      touchedPackState
    );
    if (!vsModule) return null;

    let fsModule = null;
    let fsEntryPoint = DEFAULT_ENTRY_POINTS.fragment;
    if (tpl.fragment) {
      fsModule = resolveStageModuleForVariant(
        handler,
        proc,
        tpl.fragment.module,
        fsShaderId,
        touchedPackState
      );
      if (!fsModule) return null;
      fsEntryPoint = tpl.fragment.entryPoint || DEFAULT_ENTRY_POINTS.fragment;
    } else if (passColorCount > 0) {
      if (!handler.emptyFragment && typeof device.createShaderModule === 'function') {
        handler.emptyFragment = device.createShaderModule({ code: EMPTY_FRAGMENT_WGSL });
      }
      fsModule = handler.emptyFragment || null;
      if (!fsModule) return null;
    }

    let patchedTargets = null;
    if (passColorCount > 0) {
      const tplTargets =
        tpl.fragment && Array.isArray(tpl.fragment.targets) ? tpl.fragment.targets : null;
      patchedTargets = new Array(passColorCount);
      for (let i = 0; i < passColorCount; i += 1) {
        const pf = passColorFormats[i] || null;
        if (!pf) {
          patchedTargets[i] = null;
          continue;
        }
        const orig = tplTargets && i < tplTargets.length ? tplTargets[i] : null;
        if (orig) {
          const cloned = cloneColorTargetDescriptor(orig, pf);
          const checked = sanitizeColorTargetBlendState(cloned, device, passColorCount);
          patchedTargets[i] = checked ? checked.target : cloned;
        } else {
          patchedTargets[i] = { format: pf, writeMask: 0 };
        }
      }
    } else if (fsModule) {
      patchedTargets = [];
    }

    const topology = (tpl.primitive && tpl.primitive.topology) || 'triangle-list';
    let patchedDepthStencil = undefined;
    if (normDepth) {
      const rawDs = tpl.depthStencil
        ? cloneDepthStencilDescriptor(tpl.depthStencil, normDepth)
        : { format: normDepth, depthWriteEnabled: false, depthCompare: 'always' };
      patchedDepthStencil = sanitizeRenderPipelineDepthStencil(
        rawDs,
        topology,
        device,
        pipelineId,
        null
      );
      if (!patchedDepthStencil) return null;
      if (needsDepthReadOnlyPatch || needsStencilReadOnlyPatch) {
        patchedDepthStencil = cloneDepthStencilDescriptor(patchedDepthStencil);
        if (needsDepthReadOnlyPatch) {
          patchedDepthStencil.depthWriteEnabled = false;
        }
        if (needsStencilReadOnlyPatch) {
          patchedDepthStencil.stencilWriteMask = 0;
          const sf = patchedDepthStencil.stencilFront;
          const sb = patchedDepthStencil.stencilBack;
          patchedDepthStencil.stencilFront = {
            compare: (sf && sf.compare) || 'always',
            failOp: 'keep',
            depthFailOp: 'keep',
            passOp: 'keep',
          };
          patchedDepthStencil.stencilBack = {
            compare: (sb && sb.compare) || 'always',
            failOp: 'keep',
            depthFailOp: 'keep',
            passOp: 'keep',
          };
        }
      }
    }

    const patchedMultisample = tpl.multisample
      ? { ...tpl.multisample, count: normSamples }
      : { count: normSamples, mask: 0xffffffff, alphaToCoverageEnabled: false };
    if (patchedMultisample.alphaToCoverageEnabled) {
      const target0 =
        Array.isArray(patchedTargets) && patchedTargets.length > 0 ? patchedTargets[0] : null;
      if (patchedMultisample.count <= 1 || !target0 || ALPHA_LESS_COLOR_FORMATS.has(target0.format)) {
        patchedMultisample.alphaToCoverageEnabled = false;
      }
    }

    const patchedDesc = {
      layout: tpl.layout,
      vertex: {
        module: vsModule,
        entryPoint: tpl.vertex.entryPoint,
        buffers: tpl.vertex.buffers,
      },
      primitive: tpl.primitive ? { ...tpl.primitive } : { topology: 'triangle-list' },
      multisample: patchedMultisample,
    };
    if (patchedDepthStencil) {
      patchedDesc.depthStencil = patchedDepthStencil;
    }
    if (fsModule && patchedTargets !== null) {
      patchedDesc.fragment = {
        module: fsModule,
        entryPoint: fsEntryPoint,
        targets: patchedTargets,
      };
    }

    try {
      if (typeof device.createRenderPipeline === 'function') {
        let variant = null;
        try {
          variant = device.createRenderPipeline(patchedDesc);
        } catch (err) {
          if (passColorCount === 0 && normDepth && patchedDesc.fragment) {
            const depthOnlyDesc = { ...patchedDesc };
            delete depthOnlyDesc.fragment;
            try {
              variant = device.createRenderPipeline(depthOnlyDesc);
            } catch (_) {
              variant = null;
            }
          } else {
            variant = null;
          }
        }
        if (!variant) {
          setPassCompatibleVariantEntry(cache, pipelineId, variantKey, {
            pipelineId,
            basePipeline,
            pipeline: null,
            failed: true,
            pending: false,
          });
          return null;
        }
        setPassCompatibleVariantEntry(cache, pipelineId, variantKey, {
          pipelineId,
          basePipeline,
          pipeline: variant,
          failed: false,
          pending: false,
        });
        return variant;
      }

      if (typeof device.createRenderPipelineAsync === 'function') {
        const pendingRec = {
          pipelineId,
          basePipeline,
          pipeline: null,
          failed: false,
          pending: true,
        };
        setPassCompatibleVariantEntry(cache, pipelineId, variantKey, pendingRec);
        Promise.resolve(device.createRenderPipelineAsync(patchedDesc)).then(
          (variant) => {
            if (cache.device !== device || cache.entries.get(variantKey) !== pendingRec) return;
            if (variant) {
              pendingRec.pipeline = variant;
              pendingRec.pending = false;
            } else {
              pendingRec.failed = true;
              pendingRec.pending = false;
            }
          },
          () => {
            if (cache.device !== device || cache.entries.get(variantKey) !== pendingRec) return;
            pendingRec.failed = true;
            pendingRec.pending = false;
          }
        );
        return null;
      }

      return null;
    } finally {
      if (touchedPackState.touched && proc && typeof proc._evictColdShaderModules === 'function') {
        proc._evictColdShaderModules();
      }
    }
  }

  function getDedupeWeakId(obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = _dedupeWeakIds.get(obj);
    if (id === undefined) {
      id = _nextDedupeWeakId;
      _nextDedupeWeakId += 1;
      _dedupeWeakIds.set(obj, id);
    }
    return id;
  }

  function encodeLayoutDedupeKey(layout) {
    if (!layout || layout === 'auto') return 'auto';
    if (typeof layout === 'object') return `L${getDedupeWeakId(layout)}`;
    return String(layout);
  }

  function isAutoDedupeShaderEntry(entry) {
    if (!entry || typeof entry !== 'object') return false;
    if (entry.source === 'pack' || entry.source === 'builtin' || entry.source === 'fallback') {
      return true;
    }
    return isSynthesizedMeshDrawVertexShader(entry, null);
  }

  function shouldAutoDedupePipeline(handler, asyncCache, kind, shaderIdA, shaderIdB) {
    if (asyncCache && asyncCache.coalesceByDescriptor === true) return true;
    const proc = handler && handler.processor;
    const shaderMap = proc && proc.shaderModules;
    if (!shaderMap || typeof shaderMap.get !== 'function') return false;
    const entryA = shaderIdA ? shaderMap.get(shaderIdA) || null : null;
    if (isAutoDedupeShaderEntry(entryA)) return true;
    if (kind !== 'compute' && shaderIdB) {
      const entryB = shaderMap.get(shaderIdB) || null;
      if (isAutoDedupeShaderEntry(entryB)) return true;
    }
    return false;
  }

  function encodeStageShaderDedupeKey(handler, proc, shaderId, stageModule, entryPoint, stageName) {
    const defaultEp = DEFAULT_ENTRY_POINTS[stageName] || 'vs_main';
    if (!shaderId) {
      if (!stageModule) return '0';
      if (handler && stageModule === handler.emptyFragment) {
        return `empty:${entryPoint || DEFAULT_ENTRY_POINTS.fragment}`;
      }
      return `M${getDedupeWeakId(stageModule)}:${entryPoint || defaultEp}`;
    }
    const entry = proc && proc.shaderModules ? proc.shaderModules.get(shaderId) || null : null;
    const ep =
      (typeof entryPoint === 'string' && entryPoint.length > 0 ? entryPoint : null) ||
      normalizeEntryPointName(entry && entry.entryPoint) ||
      normalizeEntryPointName(entry && entry.entry_point) ||
      defaultEp;
    if (stageModule && (!entry || (entry.module && stageModule !== entry.module))) {
      return `M${getDedupeWeakId(stageModule)}:${ep}`;
    }
    if (entry) {
      if (
        entry.source === 'pack' &&
        !entry.pendingRanged &&
        !entry.lazyRanged &&
        !entry.oversizedRejected &&
        !entry.rangedFailed
      ) {
        const packHash =
          (typeof entry.resolvedHash === 'string' && entry.resolvedHash) ||
          (typeof entry.hashHex === 'string' && entry.hashHex) ||
          (typeof entry.requestedHash === 'string' && entry.requestedHash) ||
          '';
        if (packHash.length > 0) {
          return `P:${packHash}:${ep}`;
        }
      }
      if (entry.module) {
        return `M${getDedupeWeakId(entry.module)}:${ep}`;
      }
      return `E${getDedupeWeakId(entry)}:${ep}`;
    }
    return `ID${shaderId}:${ep}`;
  }

  function encodeFloatDedupeVal(v) {
    if (typeof v !== 'number' || !Number.isFinite(v) || v === 0) return '0';
    return String(v);
  }

  function encodeStencilFaceDedupe(face) {
    if (!face || typeof face !== 'object') return 'always/keep/keep/keep';
    return (
      `${face.compare || 'always'}/` +
      `${face.failOp || 'keep'}/` +
      `${face.depthFailOp || 'keep'}/` +
      `${face.passOp || 'keep'}`
    );
  }

  function encodeRenderPipelineStateDedupeKey(primitive, depthStencil, multisample, targets, buffers) {
    let key =
      `|p:${(primitive && primitive.topology) || 'triangle-list'},` +
      `${(primitive && primitive.stripIndexFormat) || ''},` +
      `${(primitive && primitive.frontFace) || 'ccw'},` +
      `${(primitive && primitive.cullMode) || 'none'},` +
      `${primitive && primitive.unclippedDepth ? '1' : '0'}`;

    if (!depthStencil) {
      key += '|ds:0';
    } else {
      const readMask =
        depthStencil.stencilReadMask !== undefined ? depthStencil.stencilReadMask >>> 0 : 0xffffffff;
      const writeMask =
        depthStencil.stencilWriteMask !== undefined ? depthStencil.stencilWriteMask >>> 0 : 0xffffffff;
      key +=
        `|ds:${depthStencil.format || ''},` +
        `${depthStencil.depthWriteEnabled ? '1' : '0'},` +
        `${depthStencil.depthCompare || ''},` +
        `${depthStencil.depthBias || 0},` +
        `${encodeFloatDedupeVal(depthStencil.depthBiasSlopeScale)},` +
        `${encodeFloatDedupeVal(depthStencil.depthBiasClamp)},` +
        `${readMask},${writeMask},` +
        `${encodeStencilFaceDedupe(depthStencil.stencilFront)},` +
        `${encodeStencilFaceDedupe(depthStencil.stencilBack)}`;
    }

    const msCount = (multisample && multisample.count) || 1;
    const msMask =
      multisample && multisample.mask !== undefined ? multisample.mask >>> 0 : 0xffffffff;
    const msA2c = multisample && multisample.alphaToCoverageEnabled ? '1' : '0';
    key += `|ms:${msCount},${msMask},${msA2c}`;

    const targetCount = Array.isArray(targets) ? targets.length : 0;
    key += `|t:${targetCount}`;
    for (let i = 0; i < targetCount; i += 1) {
      const t = targets[i];
      if (!t) {
        key += ';null';
        continue;
      }
      const wm = t.writeMask !== undefined ? t.writeMask & 0xf : 0xf;
      key += `;${t.format || ''},${wm},`;
      const b = t.blend;
      if (!b || typeof b !== 'object') {
        key += '0';
      } else {
        const c = b.color;
        const a = b.alpha;
        key +=
          `${(c && c.operation) || 'add'}/${(c && c.srcFactor) || 'one'}/${(c && c.dstFactor) || 'zero'}+` +
          `${(a && a.operation) || 'add'}/${(a && a.srcFactor) || 'one'}/${(a && a.dstFactor) || 'zero'}`;
      }
    }

    const bufCount = Array.isArray(buffers) ? buffers.length : 0;
    key += `|vb:${bufCount}`;
    for (let i = 0; i < bufCount; i += 1) {
      const vb = buffers[i];
      if (!vb) {
        key += ';null';
        continue;
      }
      const attrs = Array.isArray(vb.attributes) ? vb.attributes : null;
      const attrCount = attrs ? attrs.length : 0;
      key += `;${vb.arrayStride || 0},${vb.stepMode || 'vertex'},${attrCount}`;
      for (let j = 0; j < attrCount; j += 1) {
        const a = attrs[j];
        if (!a) {
          key += ',null';
          continue;
        }
        key += `,${a.shaderLocation}@${a.offset}:${a.format}`;
      }
    }

    return key;
  }

  function buildRenderPipelineDedupeKey(handler, descriptor, vsId = 0, fsId = 0) {
    if (!descriptor || typeof descriptor !== 'object') return null;
    const proc = handler && handler.processor;
    const layoutKey = encodeLayoutDedupeKey(descriptor.layout);
    const vsMod = descriptor.vertex ? descriptor.vertex.module || null : null;
    const vsEp = descriptor.vertex ? descriptor.vertex.entryPoint || null : null;
    const vsKey = encodeStageShaderDedupeKey(handler, proc, vsId, vsMod, vsEp, 'vertex');
    let fsKey = '0';
    let targets = null;
    if (descriptor.fragment && typeof descriptor.fragment === 'object') {
      fsKey = encodeStageShaderDedupeKey(
        handler,
        proc,
        fsId,
        descriptor.fragment.module || null,
        descriptor.fragment.entryPoint || null,
        'fragment'
      );
      targets = descriptor.fragment.targets || null;
    }
    const buffers = descriptor.vertex ? descriptor.vertex.buffers || null : null;
    return (
      `r|${layoutKey}|vs:${vsKey}|fs:${fsKey}` +
      encodeRenderPipelineStateDedupeKey(
        descriptor.primitive,
        descriptor.depthStencil,
        descriptor.multisample,
        targets,
        buffers
      )
    );
  }

  function buildDeferredRenderPipelineDedupeKey(handler, layout, vsId, fsId, key) {
    if (!key || typeof key !== 'object') return null;
    const proc = handler && handler.processor;
    const device = handler && handler.device;
    const layoutKey = encodeLayoutDedupeKey(layout);
    const vsKey = encodeStageShaderDedupeKey(handler, proc, vsId, null, null, 'vertex');
    let fsKey = '0';
    let targets = null;
    if (fsId !== 0) {
      fsKey = encodeStageShaderDedupeKey(handler, proc, fsId, null, null, 'fragment');
      if (Array.isArray(key.targets) && key.targets.length > 0) {
        const targetCount = key.targets.length;
        targets = new Array(targetCount);
        for (let i = 0; i < targetCount; i += 1) {
          const t = key.targets[i];
          if (!t) {
            targets[i] = null;
          } else {
            const checked = sanitizeColorTargetBlendState(t, device, targetCount);
            targets[i] = checked ? checked.target : t;
          }
        }
      } else {
        targets = key.targets || null;
      }
    } else if (key.colorTargetCount > 0 && Array.isArray(key.targets)) {
      fsKey = `empty:${DEFAULT_ENTRY_POINTS.fragment}`;
      targets = new Array(key.targets.length);
      for (let i = 0; i < key.targets.length; i += 1) {
        const t = key.targets[i];
        targets[i] = t ? { format: t.format, writeMask: 0 } : null;
      }
    }
    const primitive = key.primitive
      ? sanitizeRenderPipelinePrimitive({ ...key.primitive }, device, 0, null)
      : { topology: 'triangle-list' };
    const depthStencil = sanitizeRenderPipelineDepthStencil(
      key.depthStencil,
      primitive.topology || 'triangle-list',
      device,
      0,
      null
    );
    const multisample = sanitizeRenderPipelineMultisample(
      key.multisample,
      targets,
      depthStencil,
      device
    );
    return (
      `r|${layoutKey}|vs:${vsKey}|fs:${fsKey}` +
      encodeRenderPipelineStateDedupeKey(primitive, depthStencil, multisample, targets, key.buffers)
    );
  }

  function buildComputePipelineDedupeKey(handler, layout, csId = 0, stageModule = null, entryPoint = null) {
    const proc = handler && handler.processor;
    const layoutKey = encodeLayoutDedupeKey(layout);
    const csKey = encodeStageShaderDedupeKey(handler, proc, csId, stageModule, entryPoint, 'compute');
    return `c|${layoutKey}|cs:${csKey}`;
  }

  function isDeferredLazyPackShaderEntry(entry) {
    return Boolean(
      entry &&
        !entry.module &&
        entry.source === 'pack' &&
        !entry.pendingRanged &&
        !entry.lazyRanged &&
        !entry.oversizedRejected &&
        !entry.rangedFailed
    );
  }

  function canDeferQueuedShaderMaterialization(asyncCache) {
    return Boolean(
      asyncCache &&
        asyncCache._supportsCompileLifecycleHooks === true &&
        asyncCache.coalesceByDescriptor !== true &&
        typeof asyncCache.isAtCapacity === 'function' &&
        asyncCache.isAtCapacity()
    );
  }

  function createRenderPipeline(handler, view, offset) {
    const hdr = decodeCreateRenderPipeline2Header(view, offset, _scratchRenderHeader);
    if (!hdr) {
      handler._packetError = 'truncated or invalid CreateRenderPipeline2 packet';
      return false;
    }
    const id = hdr.id;
    const vsId = hdr.vsId;
    const fsId = hdr.fsId;
    const layoutId = hdr.layoutId;
    const asyncCache = handler._asyncPipelineCacheFor('render');

    // When AsyncPipelineCache is already at concurrency capacity and at least one shader is still
    // a lazy uncompiled pack shader, validate packet structure synchronously and defer
    // GPUShaderModule compilation until AsyncPipelineCache._pump() starts this job so queued
    // pipelines never materialize or pin hundreds of cold Tint ASTs up front (#2419, #663).
    if (canDeferQueuedShaderMaterialization(asyncCache)) {
      const proc = handler.processor;
      const shaderMap = proc && proc.shaderModules;
      const vsEntry = shaderMap ? shaderMap.get(vsId) || null : null;
      const fsEntry = fsId !== 0 && shaderMap ? shaderMap.get(fsId) || null : null;
      if (
        vsEntry &&
        (fsId === 0 || fsEntry) &&
        (isDeferredLazyPackShaderEntry(vsEntry) || isDeferredLazyPackShaderEntry(fsEntry))
      ) {
        const layout = handler._layoutFor(layoutId);
        if (!layout) return false;
        const keyBase = hdr.keyOffset;
        const key = decodeRenderPipelineKey(view, keyBase);
        const vertexCheck = validateVertexBufferLayouts(key.buffers, handler.device);
        if (!vertexCheck.valid) {
          handler._packetError = `render pipeline vertex layout invalid: ${vertexCheck.error}`;
          return false;
        }
        const expectedAttrs = Math.min(view.getUint32(keyBase + 176, true), 16);
        let attachedAttrs = 0;
        for (let i = 0; i < key.buffers.length; i += 1) {
          const b = key.buffers[i];
          if (b) attachedAttrs += b.attributes.length;
        }
        if (attachedAttrs !== expectedAttrs) {
          handler._packetError = `render pipeline vertex layout dropped attributes (${attachedAttrs}/${expectedAttrs})`;
          return false;
        }
        for (let i = 0; i < key.targets.length; i += 1) {
          const target = key.targets[i];
          if (target && (!target.format || target.format === 'undefined')) {
            handler._packetError = `render pipeline target ${i}: invalid texture format`;
            return false;
          }
        }
        const payloadCopy = new Uint8Array(
          view.buffer,
          view.byteOffset + offset,
          CREATE_RENDER_PIPELINE2_MIN_BYTES
        ).slice();
        const deferredDedupeKey = shouldAutoDedupePipeline(handler, asyncCache, 'render', vsId, fsId)
          ? buildDeferredRenderPipelineDedupeKey(handler, layout, vsId, fsId, key)
          : null;
        const deferredState = { descriptor: null, fallbackDescriptor: null, info: null };
        const deferredDescriptor = {
          _dedupeKey: deferredDedupeKey,
          _deferredBuild: () => {
            const copyView = new DataView(payloadCopy.buffer, payloadCopy.byteOffset, payloadCopy.byteLength);
            const builtDesc = handler.buildRenderPipelineDescriptor(copyView, 0);
            if (!builtDesc) return { cancel: true };
            const autoInfo = handler._lastBuiltRenderPipelineAutoLayout;
            handler._lastBuiltRenderPipelineAutoLayout = null;
            const builtInfo = {
              vsId,
              fsId,
              layoutId,
              autoLayoutRemap: Boolean(autoInfo && autoInfo.autoLayoutRemap),
              interstagePatched: Boolean(autoInfo && autoInfo.interstagePatched),
              wgslBindings:
                autoInfo && Array.isArray(autoInfo.wgslBindings) ? autoInfo.wgslBindings : [],
            };
            const builtFallback =
              !builtInfo.autoLayoutRemap && builtDesc.layout !== 'auto'
                ? { ...builtDesc, layout: 'auto' }
                : null;
            deferredState.descriptor = builtDesc;
            deferredState.fallbackDescriptor = builtFallback;
            deferredState.info = builtInfo;
            return { descriptor: builtDesc, fallbackDescriptor: builtFallback };
          },
          _clearDeferredState: () => {
            deferredState.descriptor = null;
            deferredState.fallbackDescriptor = null;
            deferredState.info = null;
          },
        };
        return handler._compilePipelineAsync(
          asyncCache,
          'render',
          id,
          deferredDescriptor,
          null,
          (pipeline, retried) => {
            let d = deferredState.descriptor;
            let fb = deferredState.fallbackDescriptor;
            let inf = deferredState.info;
            if (!d || !inf) {
              const sharedMeta =
                pipeline && typeof pipeline === 'object'
                  ? _renderPipelineInstallMetaByObj.get(pipeline) || null
                  : null;
              if (sharedMeta && sharedMeta.descriptorTemplate) {
                const usedFallback = Boolean(retried && layoutId !== 0);
                if (usedFallback) {
                  handler.telemetry.autoLayoutFallbacks += 1;
                  handler._recordTelemetryWarningOnce(
                    `async-auto-layout:render:${id}:${layoutId}`,
                    `render pipeline ${id}: explicit layout ${layoutId} rejected by async compile; using layout:'auto'`
                  );
                }
                handler._installRenderPipeline(id, pipeline, sharedMeta.descriptorTemplate, {
                  vsId,
                  fsId,
                  layoutId,
                  autoLayoutRemap: Boolean(sharedMeta.autoLayoutRemap || usedFallback),
                  interstagePatched: Boolean(sharedMeta.interstagePatched),
                  wgslBindings: Array.isArray(sharedMeta.wgslBindings)
                    ? sharedMeta.wgslBindings
                    : [],
                });
                return;
              }
              const builtNow = deferredDescriptor._deferredBuild();
              if (!builtNow || builtNow.cancel === true) return;
              d = deferredState.descriptor;
              fb = deferredState.fallbackDescriptor;
              inf = deferredState.info;
              if (!d || !inf) return;
            }
            const usedFallback = retried && fb !== null;
            if (usedFallback) {
              handler.telemetry.autoLayoutFallbacks += 1;
              handler._recordTelemetryWarningOnce(
                `async-auto-layout:render:${id}:${inf.layoutId}`,
                `render pipeline ${id}: explicit layout ${inf.layoutId} rejected by async compile; using layout:'auto'`
              );
            }
            handler._installRenderPipeline(id, pipeline, usedFallback ? fb : d, {
              ...inf,
              autoLayoutRemap: inf.autoLayoutRemap || usedFallback,
            });
          },
          vsId,
          fsId
        );
      }
    }

    const descriptor = handler.buildRenderPipelineDescriptor(view, offset);
    if (!descriptor) return false;
    const autoLayoutInfo = handler._lastBuiltRenderPipelineAutoLayout;
    handler._lastBuiltRenderPipelineAutoLayout = null;
    const info = {
      vsId,
      fsId,
      layoutId,
      autoLayoutRemap: Boolean(autoLayoutInfo && autoLayoutInfo.autoLayoutRemap),
      interstagePatched: Boolean(autoLayoutInfo && autoLayoutInfo.interstagePatched),
      wgslBindings:
        autoLayoutInfo && Array.isArray(autoLayoutInfo.wgslBindings) ? autoLayoutInfo.wgslBindings : [],
    };
    if (asyncCache) {
      return handler._compileRenderPipelineAsync(asyncCache, id, descriptor, info);
    }
    let pipeline;
    try {
      pipeline = handler.device.createRenderPipeline(descriptor);
    } catch (err) {
      handler._packetError = `render pipeline ${id}: ${String(
        err && err.message ? err.message : err
      )}`;
      if (handler.processor && typeof handler.processor._evictColdShaderModules === 'function') {
        handler.processor._evictColdShaderModules();
      }
      return false;
    }
    handler._installRenderPipeline(id, pipeline, descriptor, info);
    return true;
  }

  // ---- W103: async pipeline compilation (processor.asyncPipelineCache) ----

  function asyncPipelineCacheFor(handler, kind) {
    const cache = handler.processor && handler.processor.asyncPipelineCache;
    if (
      !cache ||
      typeof cache.compileRenderPipeline !== 'function' ||
      typeof cache.compileComputePipeline !== 'function'
    ) {
      return null;
    }
    const method = kind === 'compute' ? 'createComputePipelineAsync' : 'createRenderPipelineAsync';
    return handler.device && typeof handler.device[method] === 'function' ? cache : null;
  }

  function isAsyncPipelinePending(handler, id, isCompute) {
    if (
      (isCompute ? handler.pendingAsyncComputePipelines : handler.pendingAsyncRenderPipelines).has(id)
    ) {
      return true;
    }
    const proc = handler.processor;
    if (proc && proc._pendingRangedPipelines && proc._pendingRangedPipelines.has(id)) {
      const live = isCompute ? proc.computePipelines : proc.pipelines;
      if (!live || !live.has(id)) {
        const rec = proc._pendingRangedPipelines.get(id);
        const recIsCompute = Boolean(rec && (rec.kind === 'compute' || rec.kind === 'compute2'));
        if (!rec || recIsCompute === Boolean(isCompute)) {
          return true;
        }
      }
    }
    return false;
  }

  function pinTokenForActiveCompile(handler, token) {
    if (!token || token._pinned) return;
    const proc = handler && handler.processor;
    if (!proc || typeof proc._pinShaderModuleIds !== 'function') return;
    const rawA = token._rawShaderIdA || 0;
    const rawB = token._rawShaderIdB && token._rawShaderIdB !== rawA ? token._rawShaderIdB : 0;
    const lru = proc._shaderModuleLru;
    let pinA = rawA;
    let pinB = rawB;
    if (lru && typeof lru.has === 'function') {
      pinA = rawA && lru.has(rawA) ? rawA : 0;
      pinB = rawB && lru.has(rawB) ? rawB : 0;
    }
    if (pinA || pinB) {
      proc._pinShaderModuleIds(pinA, pinB);
      token.shaderIdA = pinA;
      token.shaderIdB = pinB;
      token._pinned = true;
    }
  }

  function unpinTokenIfOwned(handler, pending, id, token) {
    if (!token) return;
    const isCurrentOwner = pending && pending.get(id) === token;
    const hadPin = Boolean(token._pinned || token.shaderIdA || token.shaderIdB);
    const idA = token.shaderIdA;
    const idB = token.shaderIdB;
    token.shaderIdA = 0;
    token.shaderIdB = 0;
    token._pinned = false;
    if (
      isCurrentOwner &&
      hadPin &&
      handler &&
      handler.processor &&
      typeof handler.processor._unpinShaderModuleIds === 'function'
    ) {
      handler.processor._unpinShaderModuleIds(idA, idB);
    }
  }

  function reattachDetachedStageModule(handler, proc, shaderId, assignFn) {
    const entry = ensureShaderModule(handler, shaderId);
    if (entry && entry.module) {
      assignFn(entry.module);
      return null;
    }
    const inFlight =
      proc && proc._inFlightRangedShaders && typeof proc._inFlightRangedShaders.get === 'function'
        ? proc._inFlightRangedShaders.get(shaderId)
        : null;
    if (inFlight && inFlight.promise && typeof inFlight.promise.then === 'function') {
      // This compile already holds its AsyncPipelineCache slot: let the shader jump the ranged queue.
      const ops = proc._resourceOps;
      if (ops && typeof ops.markRangedShaderAwaitedBySlot === 'function') {
        ops.markRangedShaderAwaitedBySlot(proc, shaderId);
      }
      return Promise.resolve(inFlight.promise).then(() => {
        const refreshed = proc && proc.shaderModules ? proc.shaderModules.get(shaderId) : null;
        if (refreshed && refreshed.module) {
          assignFn(refreshed.module);
          return true;
        }
        return false;
      });
    }
    return false;
  }

  function estimateShaderEntryWgslBytes(proc, shaderId) {
    if (!shaderId || !proc || !proc.shaderModules) return 0;
    const entry = proc.shaderModules.get(shaderId);
    if (!entry || typeof entry !== 'object') return 0;
    if (
      entry.module &&
      entry.module.__pg6Shader &&
      typeof entry.module.__pg6Shader.bytes === 'number' &&
      Number.isFinite(entry.module.__pg6Shader.bytes) &&
      entry.module.__pg6Shader.bytes > 0
    ) {
      return Math.floor(entry.module.__pg6Shader.bytes);
    }
    if (typeof entry.wgslBytes === 'number' && Number.isFinite(entry.wgslBytes) && entry.wgslBytes > 0) {
      return Math.floor(entry.wgslBytes);
    }
    if (
      typeof entry._compiledWgslBytes === 'number' &&
      Number.isFinite(entry._compiledWgslBytes) &&
      entry._compiledWgslBytes > 0
    ) {
      return Math.floor(entry._compiledWgslBytes);
    }
    if (typeof entry.code === 'string' && entry.code.length > 0 && entry._wasCompacted !== true) {
      return entry.code.length;
    }
    const lazyRanged = entry.lazyRanged;
    if (
      lazyRanged &&
      lazyRanged.packCache &&
      typeof lazyRanged.packCache.getShaderMetadata === 'function'
    ) {
      try {
        const meta = lazyRanged.packCache.getShaderMetadata(lazyRanged.lookupKey);
        if (meta && typeof meta.length === 'number' && Number.isFinite(meta.length) && meta.length > 0) {
          return Math.floor(meta.length);
        }
      } catch (_) {
        // Optional metadata lookup failure is non-fatal.
      }
    }
    if (typeof entry.codeLen === 'number' && Number.isFinite(entry.codeLen) && entry.codeLen > 0) {
      return Math.floor(entry.codeLen);
    }
    return 0;
  }

  function compilePipelineAsync(
    handler,
    asyncCache,
    kind,
    id,
    descriptor,
    fallbackDescriptor,
    install,
    shaderIdA = 0,
    shaderIdB = 0
  ) {
    const isCompute = kind === 'compute';
    const pending = isCompute ? handler.pendingAsyncComputePipelines : handler.pendingAsyncRenderPipelines;
    const live = isCompute ? handler.processor.computePipelines : handler.processor.pipelines;
    // A re-created id must never draw with its previous pipeline or receive an older compile.
    const prevToken = pending.get(id);
    if (prevToken) {
      unpinTokenIfOwned(handler, pending, id, prevToken);
    }
    if (!isCompute) {
      invalidatePassCompatibleRenderPipelines(handler, id);
    }
    if (typeof asyncCache.delete === 'function') asyncCache.delete(id);
    if (live && typeof live.delete === 'function') live.delete(id);

    const token = {
      shaderIdA: 0,
      shaderIdB: 0,
      _rawShaderIdA: shaderIdA || 0,
      _rawShaderIdB: shaderIdB || 0,
      _pinned: false,
      _onFinallyCleanup: null,
      install,
    };
    pending.set(id, token);
    handler.telemetry.asyncPipelineCompiles += 1;

    const proc = handler.processor;
    const supportsLifecycle = Boolean(asyncCache && asyncCache._supportsCompileLifecycleHooks === true);
    const compile = isCompute ? asyncCache.compileComputePipeline : asyncCache.compileRenderPipeline;
    const hasDeferredBuild = Boolean(
      descriptor && typeof descriptor === 'object' && typeof descriptor._deferredBuild === 'function'
    );
    let dedupeKey = null;
    if (hasDeferredBuild) {
      if (typeof descriptor._dedupeKey === 'string' && descriptor._dedupeKey.length > 0) {
        dedupeKey = descriptor._dedupeKey;
      }
    } else if (shouldAutoDedupePipeline(handler, asyncCache, kind, shaderIdA, shaderIdB)) {
      if (isCompute) {
        dedupeKey = buildComputePipelineDedupeKey(
          handler,
          descriptor && descriptor.layout,
          shaderIdA,
          descriptor && descriptor.compute ? descriptor.compute.module || null : null,
          descriptor && descriptor.compute ? descriptor.compute.entryPoint || null : null
        );
      } else {
        dedupeKey = buildRenderPipelineDedupeKey(handler, descriptor, shaderIdA, shaderIdB);
      }
    }
    let compileOpts = dedupeKey !== null ? { fallbackDescriptor, dedupeKey } : { fallbackDescriptor };
    const estimatedWgslBytes =
      estimateShaderEntryWgslBytes(proc, shaderIdA) + estimateShaderEntryWgslBytes(proc, shaderIdB);
    let detachedAny = false;

    if (supportsLifecycle) {
      if (hasDeferredBuild) {
        const buildFn = descriptor._deferredBuild;
        if (typeof descriptor._clearDeferredState === 'function') {
          token._onFinallyCleanup = descriptor._clearDeferredState;
        }
        compileOpts = {
          fallbackDescriptor: null,
          onStart: (_ownerId, waiterCount) => {
            const isOwnerAlive = pending.get(id) === token;
            if (!isOwnerAlive && !(waiterCount > 1)) return { cancel: true };
            const built = buildFn();
            if (!built || built.cancel === true || !built.descriptor) {
              return { cancel: true };
            }
            if (isOwnerAlive) {
              pinTokenForActiveCompile(handler, token);
            }
            return built;
          },
          onSettle: () => {
            unpinTokenIfOwned(handler, pending, id, token);
            if (proc && typeof proc._evictColdShaderModules === 'function') {
              proc._evictColdShaderModules();
            }
          },
        };
        if (dedupeKey !== null) {
          compileOpts.dedupeKey = dedupeKey;
        }
      } else {
        // When queued behind active compiles, detach evictable pack GPUShaderModule handles from
        // the queued descriptor so ShaderModuleLru can evict cold modules down to <= 32 / <= 8 MB
        // without V8 retaining hundreds of Tint ASTs in AsyncPipelineCache._queue (#2419, #663).
        let detachA = false;
        let detachB = false;
        if (
          asyncCache.coalesceByDescriptor !== true &&
          typeof asyncCache.isAtCapacity === 'function' &&
          asyncCache.isAtCapacity() &&
          descriptor &&
          typeof descriptor === 'object' &&
          proc &&
          proc.shaderModules
        ) {
          if (isCompute) {
            const csEntry = shaderIdA ? proc.shaderModules.get(shaderIdA) : null;
            if (
              descriptor.compute &&
              isLruManagedPackShaderModule(proc, shaderIdA, csEntry, descriptor.compute.module)
            ) {
              detachA = true;
              descriptor.compute.module = null;
              if (fallbackDescriptor && fallbackDescriptor.compute) {
                fallbackDescriptor.compute.module = null;
              }
            }
          } else {
            const vsEntry = shaderIdA ? proc.shaderModules.get(shaderIdA) : null;
            if (
              descriptor.vertex &&
              isLruManagedPackShaderModule(proc, shaderIdA, vsEntry, descriptor.vertex.module)
            ) {
              detachA = true;
              descriptor.vertex.module = null;
              if (fallbackDescriptor && fallbackDescriptor.vertex) {
                fallbackDescriptor.vertex.module = null;
              }
            }
            const fsEntry = shaderIdB ? proc.shaderModules.get(shaderIdB) : null;
            if (
              descriptor.fragment &&
              isLruManagedPackShaderModule(proc, shaderIdB, fsEntry, descriptor.fragment.module)
            ) {
              detachB = true;
              descriptor.fragment.module = null;
              if (fallbackDescriptor && fallbackDescriptor.fragment) {
                fallbackDescriptor.fragment.module = null;
              }
            }
          }
          detachedAny = detachA || detachB;
        }

        compileOpts = {
          fallbackDescriptor,
          onStart: (_ownerId, waiterCount) => {
            const isOwnerAlive = pending.get(id) === token;
            if (!isOwnerAlive && !(waiterCount > 1)) return { cancel: true };
            if (detachedAny) {
              let waitA = null;
              let waitB = null;
              if (detachA) {
                const resA = reattachDetachedStageModule(handler, proc, shaderIdA, (mod) => {
                  if (isCompute) {
                    if (descriptor.compute) descriptor.compute.module = mod;
                    if (fallbackDescriptor && fallbackDescriptor.compute) {
                      fallbackDescriptor.compute.module = mod;
                    }
                  } else {
                    if (descriptor.vertex) descriptor.vertex.module = mod;
                    if (fallbackDescriptor && fallbackDescriptor.vertex) {
                      fallbackDescriptor.vertex.module = mod;
                    }
                  }
                });
                if (resA === false) return { cancel: true };
                if (resA) waitA = resA;
              }
              if (detachB) {
                const resB = reattachDetachedStageModule(handler, proc, shaderIdB, (mod) => {
                  if (descriptor.fragment) descriptor.fragment.module = mod;
                  if (fallbackDescriptor && fallbackDescriptor.fragment) {
                    fallbackDescriptor.fragment.module = mod;
                  }
                });
                if (resB === false) return { cancel: true };
                if (resB) waitB = resB;
              }
              if (waitA || waitB) {
                return Promise.all([waitA || true, waitB || true]).then(([okA, okB]) => {
                  const stillOwner = pending.get(id) === token;
                  if (!okA || !okB || (!stillOwner && !(waiterCount > 1))) {
                    return { cancel: true };
                  }
                  if (stillOwner) {
                    pinTokenForActiveCompile(handler, token);
                  }
                  return { descriptor, fallbackDescriptor };
                });
              }
            }
            if (isOwnerAlive) {
              pinTokenForActiveCompile(handler, token);
            }
            return undefined;
          },
          onSettle: () => {
            unpinTokenIfOwned(handler, pending, id, token);
            if (proc && typeof proc._evictColdShaderModules === 'function') {
              proc._evictColdShaderModules();
            }
          },
        };
        if (dedupeKey !== null) {
          compileOpts.dedupeKey = dedupeKey;
        }
      }
    } else {
      // Legacy / custom mock asyncPipelineCache without lifecycle hooks: pin up front and unpin in
      // onAsyncPipelineSettled's finally block.
      pinTokenForActiveCompile(handler, token);
    }
    if (estimatedWgslBytes > 0) {
      compileOpts.wgslBytes = estimatedWgslBytes;
    }

    let promise;
    try {
      promise = Promise.resolve(
        compile.call(
          asyncCache,
          id,
          supportsLifecycle && descriptor && typeof descriptor._deferredBuild === 'function'
            ? null
            : descriptor,
          compileOpts
        )
      );
    } catch (err) {
      unpinTokenIfOwned(handler, pending, id, token);
      promise = Promise.resolve({ id, status: 'failed', error: err });
    }
    if (detachedAny && !token._pinned && proc && typeof proc._evictColdShaderModules === 'function') {
      proc._evictColdShaderModules();
    }
    promise.then(
      (result) => handler._onAsyncPipelineSettled(kind, id, token, result, install),
      (err) => handler._onAsyncPipelineSettled(kind, id, token, { id, status: 'failed', error: err }, install)
    );
    return true;
  }

  function onAsyncPipelineSettled(handler, kind, id, token, result, install) {
    const pending =
      kind === 'compute' ? handler.pendingAsyncComputePipelines : handler.pendingAsyncRenderPipelines;
    const isOwner = pending.get(id) === token;
    try {
      if (!isOwner) {
        if (token) {
          token.shaderIdA = 0;
          token.shaderIdB = 0;
          token._pinned = false;
        }
        return; // destroyed or re-created meanwhile (already unpinned)
      }
      unpinTokenIfOwned(handler, pending, id, token);
      pending.delete(id);
      const status = result && result.status;
      if (status === 'stale' || status === 'deleted') {
        return; // device reset / resource destroyed
      }
      if (status === 'ready' && result.pipeline) {
        try {
          install(result.pipeline, Boolean(result.retried));
        } catch (err) {
          handler._recordAsyncPipelineFailure(kind, id, err);
        }
        return;
      }
      if (
        handler.processor &&
        handler.processor._pendingRangedPipelines &&
        handler.processor._pendingRangedPipelines.has(id)
      ) {
        // Temporary fallback compile failed while real ranged shaders are still streaming in;
        // wait cleanly for the ranged shader settlement to materialize the real pipeline.
        return;
      }
      handler._recordAsyncPipelineFailure(kind, id, result && result.error);
    } finally {
      if (token && typeof token._onFinallyCleanup === 'function') {
        const cleanup = token._onFinallyCleanup;
        token._onFinallyCleanup = null;
        try {
          cleanup();
        } catch (_) {
          // Cleanup must never throw.
        }
      }
      if (handler.processor && typeof handler.processor._evictColdShaderModules === 'function') {
        handler.processor._evictColdShaderModules();
      }
    }
  }

  // #2419 computeNoSkip: settle pending async pipeline `id` synchronously so the dispatch that needs
  // it runs this frame. Skipping a GPU-driven writer dispatch leaves its indirect args at 0, which
  // zeroes every later ExecuteIndirect that consumes them. Returns AsyncPipelineCache.compileNowSync's
  // status ('ready' | 'started' | 'unavailable').
  function resolveAsyncPipelineNow(handler, kind, id) {
    const isCompute = kind === 'compute';
    const pending = isCompute ? handler.pendingAsyncComputePipelines : handler.pendingAsyncRenderPipelines;
    const token = pending.get(id);
    const asyncCache = handler.processor && handler.processor.asyncPipelineCache;
    if (!token || typeof token.install !== 'function' || !asyncCache || typeof asyncCache.compileNowSync !== 'function') {
      return 'unavailable';
    }
    const res = asyncCache.compileNowSync(id, kind);
    if (!res || res.status !== 'ready') return res ? res.status : 'unavailable';
    if (pending.get(id) !== token) return 'ready';
    const install = token.install;
    onAsyncPipelineSettled(handler, kind, id, token, { id, status: 'ready', pipeline: res.pipeline, retried: res.retried }, install);
    if (res.validation && typeof res.validation.then === 'function') {
      const live = isCompute ? handler.processor.computePipelines : handler.processor.pipelines;
      const fallback = res.fallbackDescriptor;
      res.validation.then(
        (err) => {
          if (!err || !live || live.get(id) !== res.pipeline) return;
          handler._recordTelemetryWarningOnce(
            `now-compile-invalid:${kind}:${id}`,
            `${kind} pipeline ${id}: synchronous compile failed validation${fallback ? "; retrying with layout:'auto'" : ''}`
          );
          if (!fallback) return;
          try {
            install(handler.device[isCompute ? 'createComputePipeline' : 'createRenderPipeline'](fallback), true);
          } catch (fallbackErr) {
            recordAsyncPipelineFailure(handler, kind, id, fallbackErr);
          }
        },
        () => {}
      );
    }
    return 'ready';
  }

  function recordAsyncPipelineFailure(handler, kind, id, err) {
    const message = `${kind} pipeline ${id}: ${String(
      err && err.message ? err.message : err || 'async compile failed'
    )}`;
    handler.telemetry.asyncPipelineFailures += 1;
    handler.stats.errors += 1;
    handler.lastError = message;
    handler._recordTelemetryWarningOnce(`async-pipeline-failed:${kind}:${id}`, message);
  }

  function compileRenderPipelineAsync(handler, asyncCache, id, descriptor, info) {
    // Explicit root-signature layout first; if Dawn rejects it asynchronously, retry with
    // layout:'auto' and remap group 0 at flush time like the synchronous mismatch path does.
    const fallbackDescriptor =
      !info.autoLayoutRemap && descriptor.layout !== 'auto'
        ? { ...descriptor, layout: 'auto' }
        : null;
    return handler._compilePipelineAsync(
      asyncCache,
      'render',
      id,
      descriptor,
      fallbackDescriptor,
      (pipeline, retried) => {
        const usedFallback = retried && fallbackDescriptor !== null;
        if (usedFallback) {
          handler.telemetry.autoLayoutFallbacks += 1;
          handler._recordTelemetryWarningOnce(
            `async-auto-layout:render:${id}:${info.layoutId}`,
            `render pipeline ${id}: explicit layout ${info.layoutId} rejected by async compile; using layout:'auto'`
          );
        }
        handler._installRenderPipeline(id, pipeline, usedFallback ? fallbackDescriptor : descriptor, {
          ...info,
          autoLayoutRemap: info.autoLayoutRemap || usedFallback,
        });
      },
      info.vsId,
      info.fsId
    );
  }

  function installRenderPipeline(handler, id, pipeline, descriptor, info) {
    const { vsId, fsId, layoutId } = info;
    handler.processor.pipelines.set(id, pipeline);
    invalidatePassCompatibleRenderPipelines(handler, id);
    handler._invalidateRemappedBindGroupsForPipeline(id, false);
    handler._invalidatePresentXCacheForResource(id);
    if (info.autoLayoutRemap) {
      handler.renderPipelineAutoLayoutMeta.set(id, {
        id,
        vsId,
        fsId,
        layoutId,
        autoLayoutRemap: true,
        wgslBindings: info.wgslBindings,
      });
    } else {
      handler.renderPipelineAutoLayoutMeta.delete(id);
    }
    if (handler.processor._pipelineMeta && typeof handler.processor._pipelineMeta.set === 'function') {
      const vs = handler.processor.shaderModules.get(vsId) || null;
      const fs = fsId !== 0 ? handler.processor.shaderModules.get(fsId) || null : null;
      const vsCode = getShaderSourceText(vs);
      const fsCode = getShaderSourceText(fs);
      const isFallback = Boolean(
        (vs && vs.source === 'builtin') || (fs && fs.source === 'builtin')
      );
      const usesFallbackShader = Boolean(
        (vs && (vs.source === 'builtin' || vs.source === 'fallback')) ||
          (fs && (fs.source === 'builtin' || fs.source === 'fallback'))
      );
      const isMeshDraw = isSynthesizedMeshDrawVertexShader(vs, vsCode);
      const isRealPack = Boolean(
        vs &&
          (vs.source === 'pack' || isMeshDraw) &&
          (fsId === 0 || (fs && fs.source === 'pack'))
      );
      let expectsGroup0 = Boolean(
        wgslDeclaresGroup0(vsCode) || wgslDeclaresGroup0(fsCode)
      );
      if (!expectsGroup0 && layoutId !== 0) {
        const layoutMeta = handler.pipelineLayoutMeta.get(layoutId);
        if (layoutMeta && layoutMeta.group0HasEntries) {
          expectsGroup0 = true;
        }
      }
      const effectiveFallbackProfile =
        vs && vs.fallbackProfile && vs.fallbackProfile !== 'default'
          ? vs.fallbackProfile
          : fs && fs.fallbackProfile && fs.fallbackProfile !== 'default'
            ? fs.fallbackProfile
            : isFallback
              ? 'default'
              : null;
      const firstBuffer =
        descriptor.vertex &&
        Array.isArray(descriptor.vertex.buffers) &&
        descriptor.vertex.buffers.length > 0
          ? descriptor.vertex.buffers[0]
          : null;
      const vertexStride =
        firstBuffer && typeof firstBuffer.arrayStride === 'number' ? firstBuffer.arrayStride : 0;
      const topology =
        (descriptor.primitive && descriptor.primitive.topology) || 'triangle-list';
      const fragTargets =
        descriptor.fragment && Array.isArray(descriptor.fragment.targets)
          ? descriptor.fragment.targets
          : null;
      let colorFormats = EMPTY_COLOR_FORMATS;
      if (fragTargets && fragTargets.length > 0) {
        colorFormats = new Array(fragTargets.length);
        for (let i = 0; i < fragTargets.length; i += 1) {
          colorFormats[i] = fragTargets[i] && fragTargets[i].format ? fragTargets[i].format : null;
        }
      }
      const ds = descriptor.depthStencil || null;
      const depthFormat = ds && ds.format ? ds.format : null;
      const depthWriteEnabled = Boolean(ds && ds.depthWriteEnabled === true);
      const writesStencil = doesDepthStencilWriteStencil(ds);
      const vertexSlotMeta = buildVertexSlotMeta(
        descriptor.vertex && Array.isArray(descriptor.vertex.buffers)
          ? descriptor.vertex.buffers
          : null
      );
      const stripIndexFormat =
        descriptor.primitive && descriptor.primitive.stripIndexFormat
          ? descriptor.primitive.stripIndexFormat
          : null;
      const sampleCount =
        descriptor.multisample &&
        typeof descriptor.multisample.count === 'number' &&
        descriptor.multisample.count >= 1
          ? descriptor.multisample.count
          : 1;
      const descriptorTemplate = buildRenderPipelineDescriptorTemplate(
        handler.processor,
        descriptor,
        vsId,
        fsId,
        vs,
        fs
      );
      if (pipeline && typeof pipeline === 'object') {
        _renderPipelineTemplateByObj.set(pipeline, {
          vsShaderId: vsId,
          fsShaderId: fsId,
          colorFormats,
          depthFormat,
          sampleCount,
          depthWriteEnabled,
          writesStencil,
          vertexSlotMeta,
          stripIndexFormat,
          descriptorTemplate,
        });
        _renderPipelineInstallMetaByObj.set(pipeline, {
          descriptorTemplate,
          autoLayoutRemap: Boolean(info.autoLayoutRemap),
          interstagePatched: Boolean(info.interstagePatched),
          wgslBindings: Array.isArray(info.wgslBindings) ? info.wgslBindings : [],
        });
      }
      const pipeMetaEntry = {
        id,
        vsShaderId: vsId,
        fsShaderId: fsId,
        layoutId,
        vertexStride,
        topology,
        isV2: true,
        hasReflectedLayout: layoutId !== 0,
        isRealPack,
        isFallback,
        usesFallbackShader,
        expectsGroup0,
        fallbackProfile: effectiveFallbackProfile,
      };
      // Additive attachment/template metadata attached as non-enumerable properties so legacy
      // deepEqual _pipelineMeta snapshots keep their exact own-enumerable shape while callers
      // reading meta.colorFormats / meta.depthFormat / meta.sampleCount / meta.depthWriteEnabled /
      // meta.writesStencil / meta.vertexSlotMeta / meta.stripIndexFormat / meta.descriptorTemplate
      // work seamlessly (#2419, #663).
      Object.defineProperties(pipeMetaEntry, {
        colorFormats: { value: colorFormats, enumerable: false, configurable: true, writable: true },
        depthFormat: { value: depthFormat, enumerable: false, configurable: true, writable: true },
        sampleCount: { value: sampleCount, enumerable: false, configurable: true, writable: true },
        depthWriteEnabled: {
          value: depthWriteEnabled,
          enumerable: false,
          configurable: true,
          writable: true,
        },
        writesStencil: {
          value: writesStencil,
          enumerable: false,
          configurable: true,
          writable: true,
        },
        vertexSlotMeta: {
          value: vertexSlotMeta,
          enumerable: false,
          configurable: true,
          writable: true,
        },
        stripIndexFormat: {
          value: stripIndexFormat,
          enumerable: false,
          configurable: true,
          writable: true,
        },
        descriptorTemplate: {
          value: descriptorTemplate,
          enumerable: false,
          configurable: true,
          writable: true,
        },
      });
      if (isMeshDraw) {
        pipeMetaEntry.isMeshDraw = true;
      }
      if (info.interstagePatched) {
        pipeMetaEntry.interstagePatched = true;
      }
      handler.processor._pipelineMeta.set(id, pipeMetaEntry);
      if (
        handler.processor._diagnosticsTracker &&
        typeof handler.processor._diagnosticsTracker.recordRenderPipeline === 'function'
      ) {
        const format0 =
          fragTargets && fragTargets[0] && fragTargets[0].format ? fragTargets[0].format : null;
        handler.processor._diagnosticsTracker.recordRenderPipeline(id, {
          vsHash: (vs && (vs.requestedHash || vs.hashHex)) || null,
          fsHash: (fs && (fs.requestedHash || fs.hashHex)) || null,
          isRealPack,
          isMeshDraw,
          isFallback,
          fallbackProfile: effectiveFallbackProfile,
          autoLayoutRemap: Boolean(info.autoLayoutRemap),
          interstagePatched: Boolean(info.interstagePatched),
          colorTargetCount: fragTargets ? fragTargets.length : 0,
          format: format0,
          hasDepth: Boolean(descriptor.depthStencil),
          topology,
        });
      }
    }
    if (typeof handler.processor._invalidateSpecializedPipelinesFor === 'function') {
      handler.processor._invalidateSpecializedPipelinesFor(id);
    }
    if (typeof handler.processor._evictColdShaderModules === 'function') {
      handler.processor._evictColdShaderModules();
    }
  }

  function inspectComputeShaderEntryPoint(handler, cs, csId) {
    const sourceText = getShaderSourceText(cs);
    const declared = sourceText ? findWgslStageEntryPoints(sourceText, 'compute') : [];
    const hasComputeAttr = declared.length > 0;
    if (sourceText && !hasComputeAttr) {
      handler._recordTelemetryWarningOnce(
        `missing-compute-entry:${csId}`,
        `compute shader module ${csId} lacks @compute / cs_main declaration; defaulting to ${DEFAULT_ENTRY_POINTS.compute}`
      );
      return { entryPoint: DEFAULT_ENTRY_POINTS.compute, hasComputeAttr: false };
    }
    const csEntryPoint = handler._resolveEntryPoint(cs, 'compute');
    return { entryPoint: csEntryPoint, hasComputeAttr };
  }

  function buildComputePipelineState(handler, id, csId, layoutId) {
    let layout = handler._layoutFor(layoutId);
    const cs = handler._ensureShaderModule(csId);
    if (!cs || !layout) {
      if (!cs) handler._packetError = `unknown compute shader module ${csId}`;
      return null;
    }
    const { entryPoint: csEntryPoint, hasComputeAttr } = handler._inspectComputeShaderEntryPoint(cs, csId);
    const csSource = getShaderSourceText(cs);
    const csRefl = resolveStageReflectionEntry(handler.processor, csId, cs, 'compute');
    const csPreParsed =
      cs && cs._parsedWgslBindings && cs._parsedWgslBindings.byGroup instanceof Map
        ? cs._parsedWgslBindings
        : null;
    const csByGroup = csPreParsed
      ? csPreParsed.byGroup
      : csSource
        ? parseWgslBindingsByGroup(csSource)
        : new Map();
    const wgslBindings = fillRemapMinBindingSizes(
      csByGroup.get(0) || [],
      [csRefl],
      [csSource]
    );
    let autoLayoutRemap = false;
    const layoutMeta = layoutId !== 0 ? handler.pipelineLayoutMeta.get(layoutId) : null;
    if (
      layoutId !== 0 &&
      layoutMeta &&
      !isExplicitPipelineLayoutCompatibleWithWgsl(handler, layoutMeta, csByGroup)
    ) {
      layout = 'auto';
      autoLayoutRemap = true;
      handler._recordTelemetryWarningOnce(
        `auto-layout-remap:compute:${id}:${layoutId}`,
        `compute pipeline ${id}: explicit layout ${layoutId} incompatible with WGSL @group(0) bindings; falling back to layout:'auto'`
      );
    }
    const descriptor = { layout, compute: { module: cs.module, entryPoint: csEntryPoint } };
    const info = {
      csId,
      layoutId,
      entryPoint: csEntryPoint,
      hasComputeAttr,
      autoLayoutRemap,
      wgslBindings,
      wgslBindingsByGroup: csPreParsed ? csPreParsed.byGroup : csByGroup,
      wgslMaxReachableGroup: csPreParsed ? csPreParsed.maxReachableGroup : undefined,
      wgslHadDeadDeclsByGroup: csPreParsed ? csPreParsed.hadDeadDeclsByGroup : undefined,
      isSingleGroup0Layout: Boolean(layoutMeta && layoutMeta.isSingleGroup0),
    };
    return { descriptor, info };
  }

  function createComputePipeline(handler, view, offset) {
    const hdr = decodeCreateComputePipeline2Header(view, offset, _scratchComputeHeader);
    if (!hdr) {
      handler._packetError = 'truncated or invalid CreateComputePipeline2 packet';
      return false;
    }
    const id = hdr.id;
    const csId = hdr.csId;
    const layoutId = hdr.layoutId;
    const asyncCache = handler._asyncPipelineCacheFor('compute');

    // Defer lazy pack compute shader compilation when AsyncPipelineCache is already at capacity
    // so queued compute pipelines never compile or pin hundreds of Tint ASTs up front (#2419, #663).
    if (canDeferQueuedShaderMaterialization(asyncCache)) {
      const proc = handler.processor;
      const csEntry = proc && proc.shaderModules ? proc.shaderModules.get(csId) || null : null;
      if (isDeferredLazyPackShaderEntry(csEntry)) {
        const layout = handler._layoutFor(layoutId);
        if (!layout) return false;
        const deferredDedupeKey = shouldAutoDedupePipeline(handler, asyncCache, 'compute', csId, 0)
          ? buildComputePipelineDedupeKey(handler, layout, csId, null, null)
          : null;
        const deferredState = { fallbackDescriptor: null, info: null };
        const deferredDescriptor = {
          _dedupeKey: deferredDedupeKey,
          _deferredBuild: () => {
            const built = buildComputePipelineState(handler, id, csId, layoutId);
            if (!built) return { cancel: true };
            const builtFallback =
              !built.info.autoLayoutRemap && built.descriptor.layout !== 'auto'
                ? { ...built.descriptor, layout: 'auto' }
                : null;
            deferredState.fallbackDescriptor = builtFallback;
            deferredState.info = built.info;
            return { descriptor: built.descriptor, fallbackDescriptor: builtFallback };
          },
          _clearDeferredState: () => {
            deferredState.fallbackDescriptor = null;
            deferredState.info = null;
          },
        };
        return handler._compilePipelineAsync(
          asyncCache,
          'compute',
          id,
          deferredDescriptor,
          null,
          (pipeline, retried) => {
            let inf = deferredState.info;
            if (!inf) {
              const sharedMeta =
                pipeline && typeof pipeline === 'object'
                  ? _computePipelineInstallMetaByObj.get(pipeline) || null
                  : null;
              if (sharedMeta) {
                const usedFallback = Boolean(retried && layoutId !== 0);
                if (usedFallback) {
                  handler._recordTelemetryWarningOnce(
                    `async-auto-layout:compute:${id}:${layoutId}`,
                    `compute pipeline ${id}: explicit layout ${layoutId} rejected by async compile; using layout:'auto'`
                  );
                }
                handler._installComputePipeline(id, pipeline, {
                  csId,
                  layoutId,
                  entryPoint: sharedMeta.entryPoint || DEFAULT_ENTRY_POINTS.compute,
                  hasComputeAttr: Boolean(sharedMeta.hasComputeAttr),
                  autoLayoutRemap: Boolean(sharedMeta.autoLayoutRemap || usedFallback),
                  wgslBindings: Array.isArray(sharedMeta.wgslBindings)
                    ? sharedMeta.wgslBindings
                    : [],
                  wgslBindingsByGroup: sharedMeta.wgslBindingsByGroup || undefined,
                  wgslMaxReachableGroup: sharedMeta.wgslMaxReachableGroup,
                  wgslHadDeadDeclsByGroup: sharedMeta.wgslHadDeadDeclsByGroup,
                  isSingleGroup0Layout: Boolean(sharedMeta.isSingleGroup0Layout),
                });
                return;
              }
              const builtNow = deferredDescriptor._deferredBuild();
              if (!builtNow || builtNow.cancel === true) return;
              inf = deferredState.info;
              if (!inf) return;
            }
            const usedFallback = retried && deferredState.fallbackDescriptor !== null;
            if (usedFallback) {
              handler._recordTelemetryWarningOnce(
                `async-auto-layout:compute:${id}:${layoutId}`,
                `compute pipeline ${id}: explicit layout ${layoutId} rejected by async compile; using layout:'auto'`
              );
            }
            handler._installComputePipeline(id, pipeline, {
              ...inf,
              autoLayoutRemap: inf.autoLayoutRemap || usedFallback,
            });
          },
          csId,
          0
        );
      }
    }

    const built = buildComputePipelineState(handler, id, csId, layoutId);
    if (!built) return false;
    const { descriptor, info } = built;
    if (asyncCache) {
      const fallbackDescriptor =
        !info.autoLayoutRemap && descriptor.layout !== 'auto'
          ? { ...descriptor, layout: 'auto' }
          : null;
      return handler._compilePipelineAsync(
        asyncCache,
        'compute',
        id,
        descriptor,
        fallbackDescriptor,
        (pipeline, retried) => {
          const usedFallback = retried && fallbackDescriptor !== null;
          if (usedFallback) {
            handler._recordTelemetryWarningOnce(
              `async-auto-layout:compute:${id}:${layoutId}`,
              `compute pipeline ${id}: explicit layout ${layoutId} rejected by async compile; using layout:'auto'`
            );
          }
          handler._installComputePipeline(id, pipeline, {
            ...info,
            autoLayoutRemap: info.autoLayoutRemap || usedFallback,
          });
        },
        csId,
        0
      );
    }
    let pipeline;
    try {
      pipeline = handler.device.createComputePipeline(descriptor);
    } catch (err) {
      handler._packetError = `compute pipeline ${id}: ${String(
        err && err.message ? err.message : err
      )}`;
      if (handler.processor && typeof handler.processor._evictColdShaderModules === 'function') {
        handler.processor._evictColdShaderModules();
      }
      return false;
    }
    handler._installComputePipeline(id, pipeline, info);
    return true;
  }

  function installComputePipeline(handler, id, pipeline, info) {
    if (info.layoutId === 0 || info.autoLayoutRemap) {
      handler.telemetry.autoLayoutFallbacks += 1;
    } else if (info.isSingleGroup0Layout) {
      handler.telemetry.rootSigGroup0Layouts += 1;
    }
    handler.processor.computePipelines.set(id, pipeline);
    if (pipeline && typeof pipeline === 'object') {
      _computePipelineInstallMetaByObj.set(pipeline, {
        entryPoint: info.entryPoint,
        hasComputeAttr: Boolean(info.hasComputeAttr),
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
        wgslBindings: Array.isArray(info.wgslBindings) ? info.wgslBindings : [],
        wgslBindingsByGroup: info.wgslBindingsByGroup instanceof Map ? info.wgslBindingsByGroup : undefined,
        wgslMaxReachableGroup: info.wgslMaxReachableGroup,
        wgslHadDeadDeclsByGroup: info.wgslHadDeadDeclsByGroup,
        isSingleGroup0Layout: Boolean(info.isSingleGroup0Layout),
      });
    }
    handler._invalidateRemappedBindGroupsForPipeline(id, true);
    handler.computePipelineMeta.set(id, {
      id,
      csId: info.csId,
      layoutId: info.layoutId,
      entryPoint: info.entryPoint,
      hasComputeAttr: info.hasComputeAttr,
      autoLayoutRemap: info.autoLayoutRemap,
      wgslBindings: info.wgslBindings,
      wgslBindingsByGroup: info.wgslBindingsByGroup instanceof Map ? info.wgslBindingsByGroup : undefined,
      wgslMaxReachableGroup: info.wgslMaxReachableGroup,
      wgslHadDeadDeclsByGroup: info.wgslHadDeadDeclsByGroup,
    });
    handler.telemetry.computePipelineCount += 1;
    if (
      handler.processor._diagnosticsTracker &&
      typeof handler.processor._diagnosticsTracker.recordComputePipeline === 'function'
    ) {
      const cs = handler.processor.shaderModules.get(info.csId) || null;
      handler.processor._diagnosticsTracker.recordComputePipeline(id, {
        csHash: (cs && (cs.requestedHash || cs.hashHex)) || null,
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
      });
    }
    if (typeof handler.processor._evictColdShaderModules === 'function') {
      handler.processor._evictColdShaderModules();
    }
  }

  function handleV1CreateComputePipeline(handler, origHandler, view, payloadOffset) {
    if (!isValidDataViewRange(view, payloadOffset, 8)) {
      handler._packetError = 'truncated or invalid v1 CreateComputePipeline packet';
      return;
    }
    const id = view.getUint32(payloadOffset, true);
    const csId = view.getUint32(payloadOffset + 4, true);
    const cs = handler._ensureShaderModule(csId);
    let inspected = null;
    if (cs) {
      inspected = handler._inspectComputeShaderEntryPoint(cs, csId);
    }
    if (
      cs &&
      handler._handleV1CreateComputePipelineAsync(id, csId, cs, inspected, view, payloadOffset)
    ) {
      return;
    }
    const prevPipeline =
      handler.processor && handler.processor.computePipelines
        ? handler.processor.computePipelines.get(id)
        : undefined;
    try {
      origHandler.call(handler.processor, view, payloadOffset);
    } catch (err) {
      handler._packetError = `compute pipeline ${id}: ${String(
        err && err.message ? err.message : err
      )}`;
      handler._recordTelemetryWarningOnce(
        `v1-compute-create-fail:${id}`,
        `compute pipeline ${id} creation failed`
      );
      return;
    }
    const nextPipeline =
      handler.processor && handler.processor.computePipelines
        ? handler.processor.computePipelines.get(id)
        : undefined;
    if (nextPipeline && nextPipeline !== prevPipeline) {
      handler._invalidateRemappedBindGroupsForPipeline(id, true);
      handler.computePipelineMeta.set(id, {
        id,
        csId,
        layoutId: 0,
        entryPoint: inspected ? inspected.entryPoint : DEFAULT_ENTRY_POINTS.compute,
        hasComputeAttr: Boolean(inspected && inspected.hasComputeAttr),
        autoLayoutRemap: false,
        wgslBindings: [],
      });
      handler.telemetry.computePipelineCount += 1;
    }
  }

  /**
   * W103: compile a v1 CreateComputePipeline through the async cache. Only pipelines with a
   * reflected explicit layout go async (v1 CreateBindGroup resolves their layouts while pending);
   * 'auto'-layout ones stay synchronous. Returns true when the packet was handled here.
   */
  function handleV1CreateComputePipelineAsync(handler, id, csId, cs, inspected, view, payloadOffset) {
    const proc = handler.processor;
    const asyncCache = handler._asyncPipelineCacheFor('compute');
    if (
      !asyncCache ||
      typeof proc._buildComputePipelineDescriptorV1 !== 'function' ||
      typeof proc._registerComputePipelineV1 !== 'function'
    ) {
      return false;
    }
    let built;
    try {
      built = proc._buildComputePipelineDescriptorV1(view, payloadOffset);
    } catch (err) {
      handler._packetError = `compute pipeline ${id}: ${String(
        err && err.message ? err.message : err
      )}`;
      handler._recordTelemetryWarningOnce(
        `v1-compute-create-fail:${id}`,
        `compute pipeline ${id} creation failed`
      );
      return true;
    }
    if (!built || !built.reflected) return false;
    const csSource = getShaderSourceText(cs);
    const csRefl = resolveStageReflectionEntry(handler.processor, csId, cs, 'compute');
    const csPreParsed =
      cs && cs._parsedWgslBindings && cs._parsedWgslBindings.byGroup instanceof Map
        ? cs._parsedWgslBindings
        : null;
    const wgslBindings = fillRemapMinBindingSizes(
      csPreParsed
        ? csPreParsed.byGroup.get(0) || []
        : csSource
          ? parseWgslGroup0Bindings(csSource)
          : [],
      [csRefl],
      [csSource]
    );
    const descriptor = built.descriptor;
    const fallbackDescriptor = wgslBindings.length > 0 ? { ...descriptor, layout: 'auto' } : null;
    handler._compilePipelineAsync(
      asyncCache,
      'compute',
      id,
      descriptor,
      fallbackDescriptor,
      (pipeline, retried) => {
        const usedFallback = retried && fallbackDescriptor !== null;
        if (usedFallback) {
          // The reflected layouts no longer describe this pipeline; use its 'auto' layouts.
          if (proc._computePipelineBindGroupLayouts) proc._computePipelineBindGroupLayouts.delete(id);
          handler.telemetry.autoLayoutFallbacks += 1;
          handler._recordTelemetryWarningOnce(
            `async-auto-layout:compute:${id}:v1`,
            `compute pipeline ${id}: reflected layout rejected by async compile; using layout:'auto'`
          );
        }
        proc._registerComputePipelineV1(id, pipeline);
        handler._invalidateRemappedBindGroupsForPipeline(id, true);
        handler.computePipelineMeta.set(id, {
          id,
          csId,
          layoutId: 0,
          entryPoint: inspected ? inspected.entryPoint : DEFAULT_ENTRY_POINTS.compute,
          hasComputeAttr: Boolean(inspected && inspected.hasComputeAttr),
          autoLayoutRemap: usedFallback,
          wgslBindings: usedFallback ? wgslBindings : [],
          wgslBindingsByGroup: usedFallback && csPreParsed ? csPreParsed.byGroup : undefined,
          wgslMaxReachableGroup: usedFallback && csPreParsed ? csPreParsed.maxReachableGroup : undefined,
          wgslHadDeadDeclsByGroup: usedFallback && csPreParsed ? csPreParsed.hadDeadDeclsByGroup : undefined,
        });
        handler.telemetry.computePipelineCount += 1;
      },
      csId,
      0
    );
    return true;
  }

  const exportedApi = Object.freeze({
    KEY_OFFSET,
    KEY_SIZE,
    MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS,
    CREATE_RENDER_PIPELINE2_MIN_BYTES,
    CREATE_COMPUTE_PIPELINE2_MIN_BYTES,
    EMPTY_FRAGMENT_WGSL,
    DEFAULT_ENTRY_POINTS,
    decodeCreateRenderPipeline2Header,
    decodeCreateComputePipeline2Header,
    decodeRenderPipelineKey,
    validateVertexBufferLayouts,
    sanitizeColorTargetBlendState,
    sanitizeRenderPipelinePrimitive,
    sanitizeRenderPipelineDepthStencil,
    sanitizeRenderPipelineMultisample,
    stripWgslComments,
    findWgslStageEntryPoints,
    parseWgslFragmentOutputLocations,
    normalizeEntryPointName,
    getShaderSourceText,
    isSynthesizedMeshDrawVertexShader,
    wgslDeclaresGroup0,
    classifyWgslTextureDim,
    extractWgslFunctionBodies,
    parseWgslBindingsByGroup,
    parseWgslGroupBindings,
    parseWgslGroup0Bindings,
    parseWgslBufferMinBindingSizes,
    fillRemapMinBindingSizes,
    resolveInterstageCompatModules,
    mergeWgslGroup0Bindings,
    mergeWgslBindingsByGroup,
    isExplicitLayoutCompatibleWithWgsl,
    isExplicitPipelineLayoutCompatibleWithWgsl,
    resolveShaderEntryPoint,
    ensureShaderModule,
    reattachDetachedStageModule,
    buildRenderPipelineDescriptor,
    buildRenderPipelineDedupeKey,
    buildDeferredRenderPipelineDedupeKey,
    buildComputePipelineDedupeKey,
    hasNonKeepStencilOps,
    doesDepthStencilWriteStencil,
    buildVertexSlotMeta,
    getOrCreatePassCompatibleRenderPipeline,
    invalidatePassCompatibleRenderPipelines,
    clearPassCompatibleRenderPipelines,
    createRenderPipeline,
    asyncPipelineCacheFor,
    isAsyncPipelinePending,
    compilePipelineAsync,
    onAsyncPipelineSettled,
    resolveAsyncPipelineNow,
    recordAsyncPipelineFailure,
    compileRenderPipelineAsync,
    installRenderPipeline,
    inspectComputeShaderEntryPoint,
    createComputePipeline,
    installComputePipeline,
    handleV1CreateComputePipeline,
    handleV1CreateComputePipelineAsync,
    resetParsedWgslCaches,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PipelinePacketCodec = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6PipelinePacketCodec = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
