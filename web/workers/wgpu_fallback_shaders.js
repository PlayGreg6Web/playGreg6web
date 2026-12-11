'use strict';

// WGSL comment/metadata/entry-point/RT-WGSL inspection & compacting helpers, RT BVH prelude
// fallback/injector, fallback shader profile selection & routing, specialized fallback pipeline /
// bind-group caching, default fallback sampler synthesis, and missing-shader summary sanitization
// extracted from web/workers/wgpu_worker.js (Wave-12 Track 5 / Issue #2322).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuFallbackShaders) and Node.js CommonJS (module.exports).

(function (root) {
  const SHADER_STAGE_LOCAL = Object.freeze({
    VERTEX: 0,
    FRAGMENT: 1,
    COMPUTE: 2,
  });

  const BIND_RESOURCE_TYPE_LOCAL = Object.freeze({
    BUFFER: 0,
    TEXTURE_VIEW: 1,
    SAMPLER: 2,
  });

  const OPCODES_LOCAL = Object.freeze({
    BEGIN_FRAME: 1,
    DRAW: 6,
    PRESENT: 7,
    CREATE_RENDER_PIPELINE: 8,
    SET_PIPELINE: 9,
    SET_VERTEX_BUFFER: 10,
    CREATE_BIND_GROUP: 15,
    SET_BIND_GROUP: 16,
    DRAW_INDEXED: 18,
  });

  const WGPK_STAGE_NAMES_LOCAL = Object.freeze({ 1: 'vertex', 2: 'fragment', 3: 'compute' });

  const WGSL_GROUP0_RE = /@group\(\s*0\s*\)/;

  const MAX_SPECIALIZED_FALLBACK_PIPELINES = 512;
  const MAX_SPECIALIZED_FALLBACK_BIND_GROUPS = 2048;
  const MAX_SPECIALIZED_FALLBACK_SHADER_MODULES = 128;
  const MAX_VAR_REF_RE_CACHE = 256;
  const MAX_INLINE_RT_PRELUDE_CACHE_ENTRIES = 128;
  const MAX_INLINE_RT_PRELUDE_CACHE_CHARS = 4 * 1024 * 1024;
  const EMPTY_OBJ = Object.freeze({});
  const HASH_HEX_RE = /^[0-9a-fA-F]{1,16}$/;
  const IDENT_CHAR_RE = /[A-Za-z0-9_]/;
  const REASON_SEP_RE = /[\s-]+/g;
  const COMPACT_WGSL_FN_RE = /\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(/g;
  const WGSL_ENTRY_VERTEX_RE = /@vertex\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const WGSL_ENTRY_FRAGMENT_RE = /@fragment\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const WGSL_ENTRY_COMPUTE_RE = /@compute\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const WGSL_ENTRY_FALLBACK_RE = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const FALLBACK_UTF8_ENCODER = typeof TextEncoder === 'function' ? new TextEncoder() : null;
  const _varRefReCache = new Map();
  const _bgInspectScratch = { hasCbv: false, hasTexture: false, hasSampler: false };
  const _passTargetSpecScratch = {
    colorFormats: null,
    depthFormat: null,
    sampleCount: 1,
    passSig: '',
    hasIntegerSlot0: false,
    hasActiveColor: false,
    isDepthOnly: false,
  };
  const _singleColorFormatScratch = [''];

  function isIntegerColorFormatLocal(fmt) {
    if (typeof fmt !== 'string' || fmt.length < 5) {
      return false;
    }
    return fmt.endsWith('uint') || fmt.endsWith('sint');
  }

  function buildTargetCompatibleFallbackFsWgsl(colorFormats) {
    const routerApi =
      typeof globalThis !== 'undefined' && globalThis.PlayGta6ShaderFallbackRouter
        ? globalThis.PlayGta6ShaderFallbackRouter
        : null;
    if (routerApi && typeof routerApi.buildFallbackFragmentWgslForTargets === 'function') {
      return routerApi.buildFallbackFragmentWgslForTargets(colorFormats);
    }
    if (!Array.isArray(colorFormats) || colorFormats.length === 0) {
      return null;
    }
    const maxTargets = Math.min(colorFormats.length, 8);
    const fields = [];
    const assigns = [];
    let firstLoc = -1;
    let firstKind = null;
    for (let i = 0; i < maxTargets; i += 1) {
      const fmt = colorFormats[i];
      if (typeof fmt !== 'string' || fmt.length === 0 || fmt === 'undefined') continue;
      const kind = fmt.endsWith('uint') ? 'u32' : fmt.endsWith('sint') ? 'i32' : 'f32';
      if (firstLoc === -1) {
        firstLoc = i;
        firstKind = kind;
      }
      fields.push(`    @location(${i}) target_${i}: vec4<${kind}>,`);
      assigns.push(
        kind === 'u32'
          ? `    out.target_${i} = vec4<u32>(0u, 0u, 0u, 1u);`
          : kind === 'i32'
            ? `    out.target_${i} = vec4<i32>(0i, 0i, 0i, 1i);`
            : `    out.target_${i} = vec4<f32>(0.05, 0.07, 0.11, 1.0);`
      );
    }
    if (fields.length === 0) {
      return null;
    }
    if (fields.length === 1) {
      const expr =
        firstKind === 'u32'
          ? 'vec4<u32>(0u, 0u, 0u, 1u)'
          : firstKind === 'i32'
            ? 'vec4<i32>(0i, 0i, 0i, 1i)'
            : 'vec4<f32>(0.05, 0.07, 0.11, 1.0)';
      return `@fragment\nfn fs_main() -> @location(${firstLoc}) vec4<${firstKind}> {\n    return ${expr};\n}\n`;
    }
    return `struct FsOut {\n${fields.join('\n')}\n};\n\n@fragment\nfn fs_main() -> FsOut {\n    var out: FsOut;\n${assigns.join('\n')}\n    return out;\n}\n`;
  }

  function resolveActivePassTargetSpecInto(processor, pipeMeta, out) {
    let rawColorFormats = null;
    let depthFormat = null;
    let sampleCount = 1;

    const passInfo =
      processor && processor._activeRenderPassInfo && typeof processor._activeRenderPassInfo === 'object'
        ? processor._activeRenderPassInfo
        : null;
    const rsAttach =
      processor &&
      processor._renderStateExt &&
      processor._renderStateExt._scratchAttachmentSizes &&
      typeof processor._renderStateExt._scratchAttachmentSizes === 'object'
        ? processor._renderStateExt._scratchAttachmentSizes
        : null;

    if (passInfo && Array.isArray(passInfo.colorFormats)) {
      rawColorFormats = passInfo.colorFormats;
    } else if (
      rsAttach &&
      Array.isArray(rsAttach.colorFormats) &&
      (rsAttach.colorFormats.length > 0 || typeof rsAttach.depthFormat === 'string')
    ) {
      rawColorFormats = rsAttach.colorFormats;
    } else if (pipeMeta && Array.isArray(pipeMeta.colorFormats)) {
      rawColorFormats = pipeMeta.colorFormats;
    }

    if (passInfo && typeof passInfo.depthFormat === 'string' && passInfo.depthFormat.length > 0) {
      depthFormat = passInfo.depthFormat;
    } else if (rsAttach && typeof rsAttach.depthFormat === 'string' && rsAttach.depthFormat.length > 0) {
      depthFormat = rsAttach.depthFormat;
    } else if (
      pipeMeta &&
      typeof pipeMeta.depthStencilFormat === 'string' &&
      pipeMeta.depthStencilFormat.length > 0
    ) {
      depthFormat = pipeMeta.depthStencilFormat;
    }

    const rawSample =
      passInfo && typeof passInfo.sampleCount === 'number'
        ? passInfo.sampleCount
        : rsAttach && typeof rsAttach.sampleCount === 'number'
          ? rsAttach.sampleCount
          : pipeMeta && typeof pipeMeta.sampleCount === 'number'
            ? pipeMeta.sampleCount
            : 1;
    if (Number.isInteger(rawSample) && rawSample >= 4) {
      sampleCount = 4;
    }

    if (rawColorFormats === null) {
      const fallbackFmt =
        typeof processor._getRenderTargetFormat === 'function'
          ? processor._getRenderTargetFormat()
          : 'bgra8unorm';
      _singleColorFormatScratch[0] = fallbackFmt;
      rawColorFormats = _singleColorFormatScratch;
    }

    let hasActiveColor = false;
    let sigColors = '';
    for (let i = 0; i < rawColorFormats.length; i += 1) {
      const fmt = rawColorFormats[i];
      if (i > 0) sigColors += ',';
      if (typeof fmt === 'string' && fmt.length > 0 && fmt !== 'undefined') {
        sigColors += fmt;
        hasActiveColor = true;
      } else {
        sigColors += '_';
      }
    }

    out.colorFormats = rawColorFormats;
    out.depthFormat = depthFormat;
    out.sampleCount = sampleCount;
    out.hasActiveColor = hasActiveColor;
    out.isDepthOnly = !hasActiveColor && depthFormat !== null;
    out.hasIntegerSlot0 =
      rawColorFormats.length > 0 && isIntegerColorFormatLocal(rawColorFormats[0]);
    out.passSig = `${sigColors}|d:${depthFormat || ''}|s:${sampleCount}`;
    return out;
  }

  function getCachedVarRefRe(varName) {
    let re = _varRefReCache.get(varName);
    if (re !== undefined) {
      if (_varRefReCache.size >= MAX_VAR_REF_RE_CACHE) {
        _varRefReCache.delete(varName);
        _varRefReCache.set(varName, re);
      }
      return re;
    }
    re = new RegExp(`(?:^|[^A-Za-z0-9_.])${varName}(?![A-Za-z0-9_])`);
    if (_varRefReCache.size >= MAX_VAR_REF_RE_CACHE) {
      const oldestKey = _varRefReCache.keys().next().value;
      _varRefReCache.delete(oldestKey);
    }
    _varRefReCache.set(varName, re);
    return re;
  }

  const FALLBACK_PROFILE = Object.freeze({
    DEFAULT: 'default',
    FULLSCREEN_TRIANGLE_CBV: 'fullscreen_triangle_cbv',
    TEXTURED_QUAD_24B: 'textured_quad_24b',
    SPLASH_RECT_24B: 'splash_rect_24b',
  });

  const FALLBACK_PROFILE_ALIASES = Object.freeze({
    default: FALLBACK_PROFILE.DEFAULT,
    minimal: FALLBACK_PROFILE.DEFAULT,
    fullscreen_triangle_cbv: FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    fullscreen_cbv: FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    'fullscreen-triangle-cbv': FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    'fullscreen-cbv': FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    textured_quad_24b: FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    textured_24b: FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    'textured-quad-24b': FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    'textured-24b': FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    splash_rect_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'splash-rect-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
    rectlist_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'rectlist-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
    frame1_splash_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'frame1-splash-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
  });

  const TEXTURED_QUAD_24B_STRIDE = 24;

  const FALLBACK_VERTEX_LAYOUT_24B = Object.freeze({
    arrayStride: TEXTURED_QUAD_24B_STRIDE,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x4' }),
      Object.freeze({ shaderLocation: 1, offset: 16, format: 'float32x2' }),
    ]),
  });

  const FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B = Object.freeze({
    arrayStride: TEXTURED_QUAD_24B_STRIDE,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x3' }),
      Object.freeze({ shaderLocation: 1, offset: 12, format: 'unorm8x4' }),
      Object.freeze({ shaderLocation: 2, offset: 16, format: 'float32x2' }),
    ]),
  });

  const FALLBACK_VERTEX_BUFFERS_EMPTY = Object.freeze([]);
  const FALLBACK_VERTEX_BUFFERS_24B = Object.freeze([FALLBACK_VERTEX_LAYOUT_24B]);
  const FALLBACK_VERTEX_BUFFERS_SPLASH_RECT_24B = Object.freeze([
    FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B,
  ]);
  const FALLBACK_SYNTH_SAMPLER_BINDING_1 = Object.freeze([
    Object.freeze({ binding: 1, sampler: Object.freeze({ type: 'filtering' }) }),
  ]);
  const FALLBACK_SYNTH_SAMPLER_BINDING_2 = Object.freeze([
    Object.freeze({ binding: 2, sampler: Object.freeze({ type: 'filtering' }) }),
  ]);

  const COMPACT_WGSL_THRESHOLD_CHARS = 2048;
  const COMPACT_WGSL_GROUP0_VAR_RE =
    /(?:@group\s*\(\s*\d+[ui]?\s*\)\s*@binding\s*\(\s*\d+[ui]?\s*\)|@binding\s*\(\s*\d+[ui]?\s*\)\s*@group\s*\(\s*\d+[ui]?\s*\))\s*var(?:\s*<\s*[^>]+\s*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[^;]+;/g;
  const COMPACT_WGSL_STAGE_ENTRY_RE =
    /@(vertex|fragment|compute)\b(?:\s*@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)*\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)/g;

  const FNV1A_64_OFFSET_BASIS = 0xcbf29ce484222325n;
  const FNV1A_64_PRIME = 0x00000100000001b3n;
  const U64_MASK = 0xffffffffffffffffn;

  function toNonNegativeInt(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function toNonNegativeFinite(value) {
    if (value === undefined || value === null || value === '') {
      return null;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return null;
    }
    return n;
  }

  function normalizeShaderHashBigIntLocal(hash) {
    if (typeof hash === 'bigint') {
      return hash >= 0n && hash <= U64_MASK ? hash : null;
    }
    if (typeof hash === 'number') {
      return Number.isInteger(hash) && Number.isSafeInteger(hash) && hash >= 0 ? BigInt(hash) : null;
    }
    if (typeof hash === 'string') {
      const trimmed = hash.trim();
      const rawHex =
        trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
      if (HASH_HEX_RE.test(rawHex)) {
        return BigInt(`0x${rawHex}`);
      }
    }
    return null;
  }

  function formatShaderHashHexLocal(hashBigInt) {
    return `0x${hashBigInt.toString(16).padStart(16, '0')}`;
  }

  function wgslDeclaresGroup0(code) {
    return typeof code === 'string' && code.length > 0 && WGSL_GROUP0_RE.test(code);
  }

  function stripWgslCommentsCompact(code) {
    if (code.indexOf('//') === -1 && code.indexOf('/*') === -1) {
      return code;
    }
    const chunks = [];
    let chunkStart = 0;
    let blockDepth = 0;
    const len = code.length;
    for (let i = 0; i < len; i += 1) {
      const ch = code.charCodeAt(i);
      if (blockDepth > 0) {
        if (ch === 47 /* '/' */ && i + 1 < len && code.charCodeAt(i + 1) === 42 /* '*' */) {
          blockDepth += 1;
          i += 1;
        } else if (ch === 42 /* '*' */ && i + 1 < len && code.charCodeAt(i + 1) === 47 /* '/' */) {
          blockDepth -= 1;
          i += 1;
          chunks.push(' ');
          if (blockDepth === 0) {
            chunkStart = i + 1;
          }
        } else if (ch === 10 /* '\n' */) {
          chunks.push('\n');
        }
        continue;
      }
      if (ch === 47 /* '/' */ && i + 1 < len) {
        const next = code.charCodeAt(i + 1);
        if (next === 47 /* '/' */) {
          if (i > chunkStart) {
            chunks.push(code.slice(chunkStart, i));
          }
          i += 2;
          while (i < len && code.charCodeAt(i) !== 10 /* '\n' */) i += 1;
          if (i < len && code.charCodeAt(i) === 10 /* '\n' */) {
            chunks.push('\n');
          }
          chunkStart = i + 1;
          continue;
        }
        if (next === 42 /* '*' */) {
          if (i > chunkStart) {
            chunks.push(code.slice(chunkStart, i));
          }
          blockDepth = 1;
          i += 1;
          chunkStart = len;
          continue;
        }
      }
    }
    if (blockDepth === 0 && chunkStart < len) {
      chunks.push(code.slice(chunkStart));
    }
    return chunks.join('');
  }

  /**
   * #1077: Compact a compiled WGSL source string down to a minimal stub that preserves exact
   * `@group(0) @binding(N)` statically-referenced declarations and stage entry-point names so
   * `render_state_packets.js` (`parseWgslGroup0Bindings`, `findWgslStageEntryPoints`,
   * `wgslDeclaresGroup0`) yields identical metadata while freeing 95-99% of worker JS heap.
   */
  function compactWgslForMetadata(wgslSource) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) {
      return wgslSource;
    }
    const cleaned = stripWgslCommentsCompact(wgslSource);
    const cleanedLen = cleaned.length;
    COMPACT_WGSL_FN_RE.lastIndex = 0;
    const bodyChunks = [];
    let hasFunction = false;
    let match;
    while ((match = COMPACT_WGSL_FN_RE.exec(cleaned)) !== null) {
      let i = match.index + match[0].length;
      let parenDepth = 1;
      while (i < cleanedLen && parenDepth > 0) {
        const cc = cleaned.charCodeAt(i);
        if (cc === 40 /* '(' */) parenDepth += 1;
        else if (cc === 41 /* ')' */) parenDepth -= 1;
        i += 1;
      }
      while (i < cleanedLen && cleaned.charCodeAt(i) !== 123 /* '{' */) {
        if (cleaned.charCodeAt(i) === 59 /* ';' */) break;
        i += 1;
      }
      if (i >= cleanedLen || cleaned.charCodeAt(i) !== 123 /* '{' */) continue;
      hasFunction = true;
      const bodyStart = i + 1;
      let braceDepth = 1;
      i += 1;
      while (i < cleanedLen && braceDepth > 0) {
        const cc = cleaned.charCodeAt(i);
        if (cc === 123 /* '{' */) braceDepth += 1;
        else if (cc === 125 /* '}' */) braceDepth -= 1;
        i += 1;
      }
      bodyChunks.push(cleaned.slice(bodyStart, Math.max(bodyStart, i - 1)));
      COMPACT_WGSL_FN_RE.lastIndex = i;
    }
    const bodies = bodyChunks.length > 0 ? bodyChunks.join('\n') : '';

    const declLines = [];
    const usedVarNames = [];
    COMPACT_WGSL_GROUP0_VAR_RE.lastIndex = 0;
    // Batch the body scan only when enough declarations can amortize it. Bound
    // the alternation and fall back to the original scan for unusual inputs.
    let declarations = null;
    if (hasFunction && bodies.length > 16384) {
      declarations = [];
      while ((match = COMPACT_WGSL_GROUP0_VAR_RE.exec(cleaned)) !== null) {
        declarations.push([match[0], match[1]]);
        if (declarations.length > 64) {
          declarations = null;
          break;
        }
      }
    }
    if (declarations === null) {
      COMPACT_WGSL_GROUP0_VAR_RE.lastIndex = 0;
      while ((match = COMPACT_WGSL_GROUP0_VAR_RE.exec(cleaned)) !== null) {
        const varName = match[1];
        if (hasFunction) {
          if (!getCachedVarRefRe(varName).test(bodies)) {
            continue;
          }
        }
        declLines.push(match[0]);
        usedVarNames.push(varName);
      }
    } else {
      const names = [...new Set(declarations.map((entry) => entry[1]))];
      const useBatch =
        declarations.length > 3 && names.reduce((sum, name) => sum + name.length, 0) <= 4096;
      const foundNames = new Set();
      if (useBatch) {
        // Preserve the original fast path when bindings occur near the start.
        const prefix = bodies.slice(0, 4096);
        for (const name of names) {
          const ref = getCachedVarRefRe(name).exec(prefix);
          if (
            ref &&
            (ref.index + ref[0].length < prefix.length ||
              prefix.length === bodies.length ||
              !IDENT_CHAR_RE.test(bodies[prefix.length]))
          ) {
            foundNames.add(name);
          }
        }
        const missing = names.filter((name) => !foundNames.has(name));
        if (missing.length) {
          // Names are identifiers captured by COMPACT_WGSL_GROUP0_VAR_RE, so no
          // regex metacharacters can be introduced into this bounded pattern.
          const refs = new RegExp(`(?:^|[^A-Za-z0-9_.])(${missing.join('|')})(?![A-Za-z0-9_])`, 'g');
          let ref;
          while ((ref = refs.exec(bodies)) !== null) {
            foundNames.add(ref[1]);
            if (foundNames.size === names.length) break;
          }
        }
      }
      for (const [declaration, varName] of declarations) {
        if (
          useBatch
            ? !foundNames.has(varName)
            : !getCachedVarRefRe(varName).test(bodies)
        ) {
          continue;
        }
        declLines.push(declaration);
        usedVarNames.push(varName);
      }
    }

    const entryLines = [];
    const seenEntries = new Set();
    COMPACT_WGSL_STAGE_ENTRY_RE.lastIndex = 0;
    const bodyRefLine = usedVarNames.length > 0 ? ` _ = ${usedVarNames.join('; _ = ')}; ` : '';
    while ((match = COMPACT_WGSL_STAGE_ENTRY_RE.exec(cleaned)) !== null) {
      const stageAttr = match[1];
      const fnName = match[2];
      const key = `${stageAttr}:${fnName}`;
      if (seenEntries.has(key)) continue;
      seenEntries.add(key);
      const body = entryLines.length === 0 ? bodyRefLine : '';
      entryLines.push(`@${stageAttr} fn ${fnName}() {${body}}`);
    }

    if (entryLines.length === 0 && usedVarNames.length > 0) {
      entryLines.push(`fn _meta_ref() {${bodyRefLine}}`);
    }

    const parts = declLines.concat(entryLines);
    if (parts.length === 0) {
      // Preserve @group(0) signal if present in unusual syntax so wgslDeclaresGroup0 stays accurate.
      return WGSL_GROUP0_RE.test(cleaned) ? '@group(0) // compacted' : '';
    }
    const stub = parts.join('\n');
    return stub.length < wgslSource.length ? stub : wgslSource;
  }

  function normalizeFallbackProfileName(profile) {
    if (typeof profile !== 'string') {
      return FALLBACK_PROFILE.DEFAULT;
    }
    const key = profile.trim().toLowerCase();
    if (key.length === 0) {
      return FALLBACK_PROFILE.DEFAULT;
    }
    if (Object.prototype.hasOwnProperty.call(FALLBACK_PROFILE_ALIASES, key)) {
      return FALLBACK_PROFILE_ALIASES[key];
    }
    return FALLBACK_PROFILE.DEFAULT;
  }

  function iterateDrawCollectionValues(collection) {
    if (!collection) {
      return [];
    }
    if (collection instanceof Map) {
      return Array.from(collection.values());
    }
    if (Array.isArray(collection)) {
      return collection;
    }
    if (typeof collection === 'object') {
      return Object.values(collection);
    }
    return [];
  }

  function isTruthyResourceItem(item) {
    if (item === null || item === undefined || item === false) {
      return false;
    }
    if (typeof item === 'object') {
      if (item.destroyed === true) return false;
      if ('buffer' in item && item.buffer === null && item.present !== true) return false;
      if ('texture' in item && item.texture === null && !item.textureView && item.present !== true) {
        return false;
      }
      if ('sampler' in item && item.sampler === null && item.present !== true) return false;
    }
    return true;
  }

  function hasAnyTruthyResource(collection) {
    if (!collection) {
      return false;
    }
    if (Array.isArray(collection)) {
      for (let i = 0; i < collection.length; i += 1) {
        if (isTruthyResourceItem(collection[i])) return true;
      }
      return false;
    }
    if (collection instanceof Map) {
      for (const item of collection.values()) {
        if (isTruthyResourceItem(item)) return true;
      }
      return false;
    }
    if (typeof collection === 'object') {
      for (const k in collection) {
        if (Object.prototype.hasOwnProperty.call(collection, k)) {
          if (isTruthyResourceItem(collection[k])) return true;
        }
      }
    }
    return false;
  }

  function inspectBindGroupItem(group, out) {
    if (!group || typeof group !== 'object') {
      return;
    }
    if (
      group.hasCbv === true ||
      group.hasBoundCbv === true ||
      group.cbv ||
      group.cbvBuffer ||
      group.uniformBuffer
    ) {
      out.hasCbv = true;
    }
    if (
      group.hasTexture === true ||
      group.hasBoundTexture === true ||
      group.hasSampledTexture === true ||
      group.hasSrv === true ||
      group.texture ||
      group.textureView ||
      group.srv
    ) {
      out.hasTexture = true;
    }
    if (group.hasSampler === true || group.hasBoundSampler === true || group.sampler) {
      out.hasSampler = true;
    }
    if (group.meta && typeof group.meta === 'object') {
      if (group.meta.hasCbv === true) out.hasCbv = true;
      if (group.meta.hasTexture === true) out.hasTexture = true;
      if (group.meta.hasSampler === true) out.hasSampler = true;
    }

    const entries = Array.isArray(group.entries)
      ? group.entries
      : group.meta && Array.isArray(group.meta.entries)
        ? group.meta.entries
        : group.desc && Array.isArray(group.desc.entries)
          ? group.desc.entries
          : null;
    if (!entries) {
      return;
    }
    for (let j = 0; j < entries.length; j += 1) {
      if (out.hasCbv && out.hasTexture && out.hasSampler) {
        return;
      }
      const entry = entries[j];
      if (!entry || typeof entry !== 'object') {
        continue;
      }
      const type = typeof entry.type === 'string' ? entry.type.toLowerCase() : '';
      const kind = typeof entry.kind === 'string' ? entry.kind.toLowerCase() : '';
      const resourceType = entry.resourceType;
      const resource = entry.resource;
      const resKind =
        resource && typeof resource === 'object' && typeof resource.kind === 'string'
          ? resource.kind.toLowerCase()
          : '';

      if (
        !out.hasCbv &&
        (type === 'uniform' ||
          type === 'cbv' ||
          kind === 'cbv' ||
          kind === 'uniform' ||
          entry.isCbv === true ||
          resourceType === BIND_RESOURCE_TYPE_LOCAL.BUFFER ||
          resourceType === 'buffer' ||
          (resource && typeof resource === 'object' && resource.buffer))
      ) {
        out.hasCbv = true;
      }
      if (
        !out.hasTexture &&
        (type === 'texture' ||
          type === 'srv' ||
          type === 'sampled-texture' ||
          kind === 'srv' ||
          kind === 'texture' ||
          kind === 'gputextureview' ||
          resKind === 'gputextureview' ||
          resKind === 'gputexture' ||
          entry.isTexture === true ||
          resourceType === BIND_RESOURCE_TYPE_LOCAL.TEXTURE_VIEW ||
          resourceType === 'textureView' ||
          resourceType === 'texture' ||
          entry.textureView ||
          entry.texture)
      ) {
        out.hasTexture = true;
      }
      if (
        !out.hasSampler &&
        (type === 'sampler' ||
          kind === 'sampler' ||
          kind === 'gpusampler' ||
          resKind === 'gpusampler' ||
          entry.isSampler === true ||
          resourceType === BIND_RESOURCE_TYPE_LOCAL.SAMPLER ||
          resourceType === 'sampler' ||
          entry.sampler)
      ) {
        out.hasSampler = true;
      }
    }
  }

  function inspectBindGroupCollectionInto(bindGroups, out) {
    out.hasCbv = false;
    out.hasTexture = false;
    out.hasSampler = false;
    if (!bindGroups) {
      return out;
    }
    if (Array.isArray(bindGroups)) {
      for (let i = 0; i < bindGroups.length; i += 1) {
        inspectBindGroupItem(bindGroups[i], out);
        if (out.hasCbv && out.hasTexture && out.hasSampler) break;
      }
      return out;
    }
    if (bindGroups instanceof Map) {
      for (const group of bindGroups.values()) {
        inspectBindGroupItem(group, out);
        if (out.hasCbv && out.hasTexture && out.hasSampler) break;
      }
      return out;
    }
    if (typeof bindGroups === 'object') {
      for (const k in bindGroups) {
        if (Object.prototype.hasOwnProperty.call(bindGroups, k)) {
          inspectBindGroupItem(bindGroups[k], out);
          if (out.hasCbv && out.hasTexture && out.hasSampler) break;
        }
      }
    }
    return out;
  }

  function inspectBindGroupCollection(bindGroups) {
    return inspectBindGroupCollectionInto(bindGroups, {
      hasCbv: false,
      hasTexture: false,
      hasSampler: false,
    });
  }

  function matchVertexBufferStride(vb, targetStride) {
    if (!vb || typeof vb !== 'object') {
      return false;
    }
    if (vb.stride === targetStride || vb.arrayStride === targetStride) {
      return true;
    }
    if (
      vb.buffer &&
      typeof vb.buffer === 'object' &&
      (vb.buffer.stride === targetStride || vb.buffer.arrayStride === targetStride)
    ) {
      return true;
    }
    return false;
  }

  function matchLayoutStride(layout, targetStride) {
    return Boolean(
      layout &&
        typeof layout === 'object' &&
        (layout.arrayStride === targetStride || layout.stride === targetStride)
    );
  }

  function hasVertexStrideInState(drawState, targetStride) {
    if (
      drawState.vertexStride === targetStride ||
      drawState.arrayStride === targetStride ||
      drawState.vertexBufferStride === targetStride
    ) {
      return true;
    }

    const vbs = drawState.vertexBuffers;
    if (vbs) {
      if (Array.isArray(vbs)) {
        for (let i = 0; i < vbs.length; i += 1) {
          if (matchVertexBufferStride(vbs[i], targetStride)) return true;
        }
      } else if (vbs instanceof Map) {
        for (const vb of vbs.values()) {
          if (matchVertexBufferStride(vb, targetStride)) return true;
        }
      } else if (typeof vbs === 'object') {
        for (const k in vbs) {
          if (Object.prototype.hasOwnProperty.call(vbs, k)) {
            if (matchVertexBufferStride(vbs[k], targetStride)) return true;
          }
        }
      }
    }

    const layouts = drawState.vertexBufferLayouts || drawState.vertexLayouts;
    if (layouts) {
      if (Array.isArray(layouts)) {
        for (let i = 0; i < layouts.length; i += 1) {
          if (matchLayoutStride(layouts[i], targetStride)) return true;
        }
      } else if (layouts instanceof Map) {
        for (const layout of layouts.values()) {
          if (matchLayoutStride(layout, targetStride)) return true;
        }
      } else if (typeof layouts === 'object') {
        for (const k in layouts) {
          if (Object.prototype.hasOwnProperty.call(layouts, k)) {
            if (matchLayoutStride(layouts[k], targetStride)) return true;
          }
        }
      }
    }

    return false;
  }

  /**
   * Detect the real Frame-1 draw pattern and select the matching G34 fallback WGSL profile:
   * - `vertexCount === 3` + bound CBV and no bound texture -> `'fullscreen_triangle_cbv'`
   * - 24-byte-stride VB + bound texture -> `'textured_quad_24b'`
   * - Otherwise -> `'default'`
   *
   * @param {object | null | undefined} drawState
   * @returns {'default' | 'fullscreen_triangle_cbv' | 'textured_quad_24b'}
   */
  function selectFallbackShaderProfile(drawState) {
    if (!drawState || typeof drawState !== 'object') {
      return FALLBACK_PROFILE.DEFAULT;
    }

    const rawVertexCount = drawState.vertexCount;
    const vertexCount =
      typeof rawVertexCount === 'number' && Number.isFinite(rawVertexCount) && rawVertexCount >= 0
        ? Math.trunc(rawVertexCount)
        : 0;
    const bgInfo = inspectBindGroupCollectionInto(drawState.bindGroups, _bgInspectScratch);

    const hasBoundCbv =
      drawState.hasBoundCbv === true ||
      drawState.hasCbv === true ||
      (typeof drawState.cbvCount === 'number' && drawState.cbvCount > 0) ||
      Boolean(drawState.cbv || drawState.cbvBuffer || drawState.uniformBuffer) ||
      (drawState.cbvs ? hasAnyTruthyResource(drawState.cbvs) : false) ||
      (drawState.uniformBuffers ? hasAnyTruthyResource(drawState.uniformBuffers) : false) ||
      bgInfo.hasCbv;

    const hasBoundTexture =
      drawState.hasBoundTexture === true ||
      drawState.hasTexture === true ||
      drawState.hasSampledTexture === true ||
      drawState.hasBoundSampledTexture === true ||
      drawState.hasBoundSrv === true ||
      (typeof drawState.textureCount === 'number' && drawState.textureCount > 0) ||
      (typeof drawState.srvCount === 'number' && drawState.srvCount > 0) ||
      Boolean(drawState.texture || drawState.textureView || drawState.srv) ||
      (drawState.textures ? hasAnyTruthyResource(drawState.textures) : false) ||
      (drawState.textureViews ? hasAnyTruthyResource(drawState.textureViews) : false) ||
      (drawState.srvs ? hasAnyTruthyResource(drawState.srvs) : false) ||
      bgInfo.hasTexture;

    if (vertexCount === 3 && hasBoundCbv && !hasBoundTexture) {
      return FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV;
    }

    if (hasBoundTexture && hasVertexStrideInState(drawState, TEXTURED_QUAD_24B_STRIDE)) {
      return FALLBACK_PROFILE.TEXTURED_QUAD_24B;
    }

    return FALLBACK_PROFILE.DEFAULT;
  }

  function normalizeFallbackRouterResult(raw, lookupHashHex, stageName) {
    if (raw === null || raw === undefined) {
      return null;
    }
    if (typeof raw === 'string' && raw.length > 0) {
      return {
        wgsl: raw,
        source: 'builtin',
        requestedHash: lookupHashHex,
        resolvedHash: null,
        stage: stageName,
        entryPoint: null,
        profile: null,
      };
    }
    if (typeof raw === 'object') {
      const wgsl =
        typeof raw.wgsl === 'string'
          ? raw.wgsl
          : typeof raw.code === 'string'
            ? raw.code
            : typeof raw.source === 'string' && raw.source.includes('fn ')
              ? raw.source
              : null;
      if (!wgsl || wgsl.length === 0) {
        return null;
      }
      const source =
        typeof raw.source === 'string' && !raw.source.includes('fn ') ? raw.source : 'fallback';
      return {
        wgsl,
        source,
        requestedHash: raw.requestedHash || lookupHashHex,
        resolvedHash: raw.resolvedHash !== undefined ? raw.resolvedHash : null,
        stage: raw.stage || stageName,
        entryPoint: typeof raw.entryPoint === 'string' ? raw.entryPoint : null,
        profile:
          typeof raw.profile === 'string' && raw.profile.length > 0
            ? normalizeFallbackProfileName(raw.profile)
            : null,
      };
    }
    return null;
  }

  /**
   * Call `shaderFallbackRouter.resolve(hash, stage, { profile })` while staying 100%
   * backwards-compatible with legacy 2-arg routers (including strict mocks that reject a 3rd arg).
   */
  function callFallbackRouterResolve(router, lookupHashHex, stageName, profile, extraOpts = null) {
    if (!router || typeof router.resolve !== 'function') {
      return null;
    }
    const canonicalProfile = normalizeFallbackProfileName(profile);
    const hasRangedPending = Boolean(extraOpts && extraOpts.rangedPending === true);
    if (canonicalProfile !== FALLBACK_PROFILE.DEFAULT || hasRangedPending) {
      const resolveOpts = {};
      if (canonicalProfile !== FALLBACK_PROFILE.DEFAULT) {
        resolveOpts.profile = canonicalProfile;
      }
      if (hasRangedPending) {
        resolveOpts.rangedPending = true;
      }
      try {
        const withOpts = router.resolve(lookupHashHex, stageName, resolveOpts);
        const normalized = normalizeFallbackRouterResult(withOpts, lookupHashHex, stageName);
        if (normalized) {
          return normalized;
        }
      } catch (_) {
        // Legacy 2-arg router threw on the 3rd options argument — retry with 2 args.
      }
    }
    const legacy = router.resolve(lookupHashHex, stageName);
    return normalizeFallbackRouterResult(legacy, lookupHashHex, stageName);
  }

  function fnv1a64Hex(text) {
    const str = String(text);
    const len = str.length;
    let hash = FNV1A_64_OFFSET_BASIS;
    let nonAsciiIdx = -1;
    for (let i = 0; i < len; i += 1) {
      const code = str.charCodeAt(i);
      if (code >= 0x80) {
        nonAsciiIdx = i;
        break;
      }
      hash ^= BigInt(code);
      hash = (hash * FNV1A_64_PRIME) & U64_MASK;
    }
    if (nonAsciiIdx !== -1) {
      const bytes = FALLBACK_UTF8_ENCODER
        ? FALLBACK_UTF8_ENCODER.encode(str.slice(nonAsciiIdx))
        : new TextEncoder().encode(str.slice(nonAsciiIdx));
      for (let i = 0; i < bytes.length; i += 1) {
        hash ^= BigInt(bytes[i]);
        hash = (hash * FNV1A_64_PRIME) & U64_MASK;
      }
    }
    return `0x${hash.toString(16).padStart(16, '0')}`;
  }

  function extractWgslEntryPoint(code, stage) {
    if (typeof code !== 'string' || code.length === 0) {
      return null;
    }
    const stageRe =
      stage === SHADER_STAGE_LOCAL.VERTEX
        ? WGSL_ENTRY_VERTEX_RE
        : stage === SHADER_STAGE_LOCAL.FRAGMENT
          ? WGSL_ENTRY_FRAGMENT_RE
          : stage === SHADER_STAGE_LOCAL.COMPUTE
            ? WGSL_ENTRY_COMPUTE_RE
            : null;
    if (stageRe) {
      const m = stageRe.exec(code);
      if (m) return m[1];
    }
    const fallback = WGSL_ENTRY_FALLBACK_RE.exec(code);
    return fallback ? fallback[1] : null;
  }

  function stageCodeToName(stage) {
    if (stage === SHADER_STAGE_LOCAL.VERTEX) return 'vertex';
    if (stage === SHADER_STAGE_LOCAL.FRAGMENT) return 'fragment';
    if (stage === SHADER_STAGE_LOCAL.COMPUTE) return 'compute';
    return null;
  }

  // Synchronous inline fallback for RT BVH prelude injection. Mirrors web/workers/rt_bvh_prelude.js
  // (and runtime/gpu/rt_bvh.cpp::prelude_wgsl()) byte-for-byte so RT shaders calling
  // pg6_bvh_intersect() / pg6_load32() can NEVER compile un-prefixed if dynamic
  // import('./rt_bvh_prelude.js') is still pending or unavailable.
  const INLINE_RT_BVH_PRELUDE_VERSION = 1;

  const INLINE_RT_BVH_PRELUDE_WGSL = `// pg6 runtime prelude, version 1 (rt_bvh.h kPreludeVersion). Group 3, bindings 16-21: contract C3.
@group(3) @binding(16) var<storage, read_write> pg6_arena0: array<u32>;
@group(3) @binding(17) var<storage, read_write> pg6_arena1: array<u32>;
@group(3) @binding(18) var<storage, read_write> pg6_arena2: array<u32>;
@group(3) @binding(19) var<storage, read_write> pg6_arena3: array<u32>;
@group(3) @binding(20) var<storage, read> pg6_arena_dir: array<u32>;
@group(3) @binding(21) var<storage, read_write> pg6_rt_stats: array<atomic<u32>>;

// A non-resident access: bumps rt_fault (word 0) and records unique faulting pages into words
// 2..31 via lock-free open addressing so waves faulting on the same page do not drown out other
// missing pages (word 1 = unique/overflow attempts). rt_residency.h FaultTracker.
fn pg6_fault(page: u32) {
    atomicAdd(&pg6_rt_stats[0], 1u);
    let tag = page + 1u;
    let h = (page * 2654435761u) % 30u;
    for (var probe = 0u; probe < 8u; probe = probe + 1u) {
        let slot = 2u + ((h + probe) % 30u);
        let cur = atomicLoad(&pg6_rt_stats[slot]);
        if (cur == tag) {
            return;
        }
        if (cur == 0u) {
            let res = atomicCompareExchangeWeak(&pg6_rt_stats[slot], 0u, tag);
            if (res.exchanged) {
                atomicAdd(&pg6_rt_stats[1], 1u);
                return;
            }
            if (res.old_value == tag) {
                return;
            }
        }
    }
    atomicAdd(&pg6_rt_stats[1], 1u);
}

// Resolves a 40-bit address through the two-level page directory once. Returns 0u on fault.
fn pg6_resolve(addr: vec2<u32>) -> u32 {
    let page = (addr.x >> 16u) | ((addr.y & 0xffu) << 16u);
    if (page == 0u) {
        return 0u;
    }
    let t = pg6_arena_dir[page >> 12u];
    if (t == 0u) {
        pg6_fault(page);
        return 0u;
    }
    let e = pg6_arena_dir[4096u + (t - 1u) * 4096u + (page & 0xfffu)];
    if ((e & 0x80000000u) == 0u) {
        pg6_fault(page);
        return 0u;
    }
    return e;
}

fn pg6_read_resolved(e: u32, page_byte_off: u32) -> u32 {
    let w = (e & 0x1fffffffu) * 16384u + ((page_byte_off & 0xffffu) >> 2u);
    switch ((e >> 29u) & 3u) {
        case 0u: { return pg6_arena0[w]; }
        case 1u: { return pg6_arena1[w]; }
        case 2u: { return pg6_arena2[w]; }
        default: { return pg6_arena3[w]; }
    }
}

// Dword at a 40-bit address (x = low 32 bits, y = bits 39:32). Unmapped: counts a fault, reads 0.
fn pg6_load32(addr: vec2<u32>) -> u32 {
    let e = pg6_resolve(addr);
    if (e == 0u) {
        return 0u;
    }
    return pg6_read_resolved(e, addr.x);
}

fn pg6_add40(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    var carry = 0u;
    if (lo < a.x) { carry = 1u; }
    return vec2<u32>(lo, (a.y + b.y + carry) & 0xffu);
}

fn pg6_addr_off(a: vec2<u32>, off: u32) -> vec2<u32> {
    return pg6_add40(a, vec2<u32>(off, 0u));
}

fn pg6_f(a: vec2<u32>, off: u32) -> f32 {
    return bitcast<f32>(pg6_load32(pg6_addr_off(a, off)));
}

fn pg6_f_resolved(e: u32, page_off: u32, off: u32) -> f32 {
    return bitcast<f32>(pg6_read_resolved(e, page_off + off));
}

// Bit-exact IEEE-754 NaN test (immune to fast-math folding \`x != x\` to false on Metal/HLSL).
fn pg6_isnan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

// Slab test of one box: .x = 1.0 when entered, .y = the entry distance.
fn pg6_slab(mn: vec3<f32>, mx: vec3<f32>, o: vec3<f32>, inv: vec3<f32>, extent: f32) -> vec2<f32> {
    var lo = 0.0;
    var hi = extent;
    for (var a = 0u; a < 3u; a = a + 1u) {
        if (pg6_isnan(mn[a]) || pg6_isnan(mx[a]) || mn[a] > mx[a]) {
            return vec2<f32>(0.0, 0.0);
        }
        let t0 = (mn[a] - o[a]) * inv[a];
        let t1 = (mx[a] - o[a]) * inv[a];
        if (pg6_isnan(t0) || pg6_isnan(t1)) {
            continue;
        }
        var a0 = t1;
        var a1 = t0;
        if (t0 < t1) {
            a0 = t0;
            a1 = t1;
        }
        if (a0 > lo) { lo = a0; }
        if (a1 < hi) { hi = a1; }
    }
    if (lo <= hi) {
        return vec2<f32>(1.0, lo);
    }
    return vec2<f32>(0.0, 0.0);
}

fn pg6_tri_miss() -> vec4<u32> {
    return vec4<u32>(0x7f800000u, 0x3f800000u, 0u, 0u);
}

fn pg6_vec_nan(v: vec3<f32>) -> bool {
    return pg6_isnan(v.x) || pg6_isnan(v.y) || pg6_isnan(v.z);
}

fn pg6_triangle(e: u32, page_off: u32, kind: u32, o: vec3<f32>, d: vec3<f32>) -> vec4<u32> {
    var vi = vec3<u32>(0u, 1u, 2u);
    if (kind == 1u) { vi = vec3<u32>(1u, 3u, 2u); }
    if (kind == 2u) { vi = vec3<u32>(2u, 3u, 4u); }
    if (kind == 3u) { vi = vec3<u32>(2u, 4u, 0u); }
    var v: array<vec3<f32>, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let b = vi[i] * 12u;
        v[i] = vec3<f32>(pg6_f_resolved(e, page_off, b), pg6_f_resolved(e, page_off, b + 4u),
                         pg6_f_resolved(e, page_off, b + 8u)) - o;
    }
    var kz = 0u;
    var az = abs(d.x);
    if (abs(d.y) > az) { kz = 1u; az = abs(d.y); }
    if (abs(d.z) > az) { kz = 2u; }
    let dz = d[kz];
    if (dz == 0.0) {
        return pg6_tri_miss();
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kx + 1u) % 3u;
    if (dz < 0.0) {
        let t = kx;
        kx = ky;
        ky = t;
    }
    let sx = d[kx] / dz;
    let sy = d[ky] / dz;
    let sz = 1.0 / dz;
    var px: array<f32, 3>;
    var py: array<f32, 3>;
    var pz: array<f32, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        px[i] = v[i][kx] - sx * v[i][kz];
        py[i] = v[i][ky] - sy * v[i][kz];
        pz[i] = sz * v[i][kz];
    }
    let u = px[2] * py[1] - py[2] * px[1];
    let vv = px[0] * py[2] - py[0] * px[2];
    let w = px[1] * py[0] - py[1] * px[0];
    if ((u < 0.0 || vv < 0.0 || w < 0.0) && (u > 0.0 || vv > 0.0 || w > 0.0)) {
        return pg6_tri_miss();
    }
    let det = u + vv + w;
    let t_num = u * pz[0] + vv * pz[1] + w * pz[2];
    if (det == 0.0 || pg6_isnan(det) || pg6_isnan(t_num) || pg6_isnan(u) || pg6_isnan(vv) || pg6_isnan(w)) {
        return pg6_tri_miss();
    }
    let sel = (pg6_read_resolved(e, page_off + 60u) >> (8u * kind)) & 0xffu;
    var wt = array<f32, 4>(u, vv, w, 0.0);
    return vec4<u32>(bitcast<u32>(t_num), bitcast<u32>(det), bitcast<u32>(wt[sel & 3u]),
                     bitcast<u32>(wt[(sel >> 2u) & 3u]));
}

// C4: the console's image_bvh(64)_intersect_ray node test. desc = the 128-bit BVH descriptor,
// node = the node pointer (x low, y high; high 0 for the 32-bit form).
fn pg6_bvh_intersect(desc: vec4<u32>, node: vec2<u32>, extent: f32, origin: vec3<f32>, dir: vec3<f32>,
                     inv_dir: vec3<f32>) -> vec4<u32> {
    let kind = node.x & 7u;
    if (kind >= 6u) {
        return pg6_tri_miss();
    }
    if ((desc.x | (desc.y & 0xffu)) == 0u && ((desc.w >> 28u) != 8u || node.y == 0u)) {
        if (kind < 4u) {
            return pg6_tri_miss();
        }
        return vec4<u32>(0xffffffffu);
    }
    let nan_ray = pg6_isnan(extent) || pg6_vec_nan(origin) || pg6_vec_nan(dir) || pg6_vec_nan(inv_dir);
    // address = (base256 << 8) + ((ptr >> 3) << 6), 40 bits (guaranteed 64-byte aligned)
    let base = vec2<u32>(desc.x << 8u, ((desc.y & 0xffu) << 8u) | (desc.x >> 24u));
    let idx = vec2<u32>((node.x >> 3u) | (node.y << 29u), node.y >> 3u);
    let off = vec2<u32>(idx.x << 6u, (idx.y << 6u) | (idx.x >> 26u));
    let addr = pg6_add40(base, off);
    let page_off = addr.x & 0xffffu;
    if (kind < 4u) {
        if (nan_ray) {
            return pg6_tri_miss();
        }
        let e0 = pg6_resolve(addr);
        if (e0 == 0u) {
            return pg6_tri_miss();
        }
        return pg6_triangle(e0, page_off, kind, origin, dir);
    }
    if (nan_ray) {
        return vec4<u32>(0xffffffffu);
    }
    let e0 = pg6_resolve(addr);
    if (e0 == 0u) {
        return vec4<u32>(0xffffffffu);
    }
    let single_page = kind == 4u || page_off <= 0xff80u;
    var ptr: array<u32, 4>;
    var key: array<f32, 4>;
    var hit: array<bool, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        ptr[i] = pg6_read_resolved(e0, page_off + 4u * i);
        key[i] = 0.0;
        hit[i] = false;
        if (ptr[i] == 0xffffffffu) {
            continue;
        }
        var mn: vec3<f32>;
        var mx: vec3<f32>;
        if (kind == 5u) {
            let b = 16u + 24u * i;
            if (single_page) {
                mn = vec3<f32>(pg6_f_resolved(e0, page_off, b), pg6_f_resolved(e0, page_off, b + 4u),
                               pg6_f_resolved(e0, page_off, b + 8u));
                mx = vec3<f32>(pg6_f_resolved(e0, page_off, b + 12u), pg6_f_resolved(e0, page_off, b + 16u),
                               pg6_f_resolved(e0, page_off, b + 20u));
            } else {
                mn = vec3<f32>(pg6_f(addr, b), pg6_f(addr, b + 4u), pg6_f(addr, b + 8u));
                mx = vec3<f32>(pg6_f(addr, b + 12u), pg6_f(addr, b + 16u), pg6_f(addr, b + 20u));
            }
        } else {
            let b = 16u + 12u * i;
            let a = unpack2x16float(pg6_read_resolved(e0, page_off + b));
            let bb = unpack2x16float(pg6_read_resolved(e0, page_off + b + 4u));
            let c = unpack2x16float(pg6_read_resolved(e0, page_off + b + 8u));
            mn = vec3<f32>(a.x, a.y, bb.x);
            mx = vec3<f32>(bb.y, c.x, c.y);
        }
        let s = pg6_slab(mn, mx, origin, inv_dir, extent);
        hit[i] = s.x > 0.5;
        key[i] = s.y;
    }
    var out = vec4<u32>(0xffffffffu);
    let sort = (desc.y >> 31u) != 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (!hit[i]) {
            continue;
        }
        var rank = i;
        if (sort) {
            rank = 0u;
            for (var j = 0u; j < 4u; j = j + 1u) {
                if (hit[j] && (key[j] < key[i] || (key[j] == key[i] && j < i))) {
                    rank = rank + 1u;
                }
            }
        }
        out[rank] = ptr[i];
    }
    return out;
}
`;

  const RT_BVH_HELPER_CALL_RE = /\b(?:pg6_bvh_intersect|pg6_load32)\s*\(/;
  const RT_BVH_HELPER_DEF_RE = /\bfn\s+(?:pg6_load32|pg6_bvh_intersect)\s*\(/;

  function isRtWgslWhitespaceCode(ch) {
    return (
      ch === 0x20 ||
      ch === 0x09 ||
      ch === 0x0a ||
      ch === 0x0d ||
      ch === 0x0b ||
      ch === 0x0c ||
      ch === 0xfeff
    );
  }

  function skipRtWgslCommentAt(wgsl, pos) {
    const len = wgsl.length;
    if (pos + 1 >= len || wgsl.charCodeAt(pos) !== 0x2f) {
      return pos;
    }
    const next = wgsl.charCodeAt(pos + 1);
    if (next === 0x2f) {
      let i = pos + 2;
      while (i < len && wgsl.charCodeAt(i) !== 0x0a) {
        i += 1;
      }
      return i;
    }
    if (next === 0x2a) {
      let i = pos + 2;
      let depth = 1;
      while (i < len && depth > 0) {
        const c = wgsl.charCodeAt(i);
        if (c === 0x2f && i + 1 < len && wgsl.charCodeAt(i + 1) === 0x2a) {
          depth += 1;
          i += 2;
        } else if (c === 0x2a && i + 1 < len && wgsl.charCodeAt(i + 1) === 0x2f) {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      return i;
    }
    return pos;
  }

  function skipRtWgslLeadingTrivia(wgsl, start) {
    const len = wgsl.length;
    let i = start;
    while (i < len) {
      const ch = wgsl.charCodeAt(i);
      if (isRtWgslWhitespaceCode(ch)) {
        i += 1;
        continue;
      }
      const afterComment = skipRtWgslCommentAt(wgsl, i);
      if (afterComment !== i) {
        i = afterComment;
        continue;
      }
      break;
    }
    return i;
  }

  function matchRtWgslDirectiveKeyword(wgsl, pos) {
    const len = wgsl.length;
    if (wgsl.startsWith('enable', pos)) {
      const after = pos + 6;
      if (after < len) {
        const ch = wgsl.charCodeAt(after);
        if (isRtWgslWhitespaceCode(ch) || ch === 0x2f) {
          return after;
        }
      }
    } else if (wgsl.startsWith('requires', pos)) {
      const after = pos + 8;
      if (after < len) {
        const ch = wgsl.charCodeAt(after);
        if (isRtWgslWhitespaceCode(ch) || ch === 0x2f) {
          return after;
        }
      }
    } else if (wgsl.startsWith('diagnostic', pos)) {
      const after = pos + 10;
      if (after < len) {
        const ch = wgsl.charCodeAt(after);
        if (isRtWgslWhitespaceCode(ch) || ch === 0x2f || ch === 0x28) {
          return after;
        }
      }
    }
    return -1;
  }

  function findRtWgslGlobalDirectivesEnd(wgsl) {
    const len = wgsl.length;
    let pos = 0;
    let lastDirectiveEnd = 0;

    while (pos < len) {
      const kwStart = skipRtWgslLeadingTrivia(wgsl, pos);
      if (kwStart >= len) {
        break;
      }
      const afterKw = matchRtWgslDirectiveKeyword(wgsl, kwStart);
      if (afterKw < 0) {
        break;
      }

      let i = afterKw;
      let parenDepth = 0;
      let foundSemi = false;
      while (i < len) {
        const afterComment = skipRtWgslCommentAt(wgsl, i);
        if (afterComment !== i) {
          i = afterComment;
          continue;
        }
        const ch = wgsl.charCodeAt(i);
        if (ch === 0x28) {
          parenDepth += 1;
          i += 1;
        } else if (ch === 0x29) {
          if (parenDepth > 0) {
            parenDepth -= 1;
          }
          i += 1;
        } else if (ch === 0x3b && parenDepth === 0) {
          i += 1;
          foundSemi = true;
          break;
        } else {
          i += 1;
        }
      }

      if (!foundSemi) {
        break;
      }

      let tail = i;
      let consumedComment = false;
      while (tail < len) {
        let ws = tail;
        while (ws < len && (wgsl.charCodeAt(ws) === 0x20 || wgsl.charCodeAt(ws) === 0x09)) {
          ws += 1;
        }
        if (ws + 1 < len && wgsl.charCodeAt(ws) === 0x2f) {
          const c1 = wgsl.charCodeAt(ws + 1);
          if (c1 === 0x2f) {
            tail = skipRtWgslCommentAt(wgsl, ws);
            consumedComment = true;
            break;
          }
          if (c1 === 0x2a) {
            const afterBlock = skipRtWgslCommentAt(wgsl, ws);
            const nlIdx = wgsl.indexOf('\n', ws);
            if (nlIdx === -1 || nlIdx >= afterBlock) {
              tail = afterBlock;
              consumedComment = true;
              continue;
            }
          }
        }
        if (ws < len && (wgsl.charCodeAt(ws) === 0x0d || wgsl.charCodeAt(ws) === 0x0a)) {
          tail = ws;
        }
        break;
      }
      if (tail < len && wgsl.charCodeAt(tail) === 0x0d) {
        tail += 1;
        if (tail < len && wgsl.charCodeAt(tail) === 0x0a) {
          tail += 1;
        }
        i = tail;
      } else if (tail < len && wgsl.charCodeAt(tail) === 0x0a) {
        i = tail + 1;
      } else if (consumedComment) {
        i = tail;
      }

      lastDirectiveEnd = i;
      pos = i;
    }

    return lastDirectiveEnd;
  }

  const RT_BVH_INTERSECT_TOKEN = 'pg6_bvh_intersect';
  const RT_BVH_LOAD32_TOKEN = 'pg6_load32';
  const _inlineRtPreludeCache = new Map();
  let _inlineRtPreludeCacheChars = 0;
  let _inlineRtPreludeCacheHits = 0;
  let _inlineRtPreludeCacheMisses = 0;

  function hasInlineRtHelperToken(wgsl) {
    return (
      wgsl.indexOf(RT_BVH_INTERSECT_TOKEN) !== -1 ||
      wgsl.indexOf(RT_BVH_LOAD32_TOKEN) !== -1
    );
  }

  function stripRtWgslComments(wgsl) {
    if (wgsl.indexOf('//') === -1 && wgsl.indexOf('/*') === -1) {
      return wgsl;
    }
    const len = wgsl.length;
    let chunks = null;
    let chunkStart = 0;
    let i = 0;
    while (i < len) {
      const slash = wgsl.indexOf('/', i);
      if (slash === -1 || slash + 1 >= len) {
        break;
      }
      const next = wgsl.charCodeAt(slash + 1);
      if (next === 0x2f || next === 0x2a) {
        if (chunks === null) {
          chunks = [];
        }
        if (slash > chunkStart) {
          chunks.push(wgsl.slice(chunkStart, slash));
        }
        chunks.push(' ');
        i = skipRtWgslCommentAt(wgsl, slash);
        chunkStart = i;
        continue;
      }
      i = slash + 1;
    }
    if (chunks === null) {
      return wgsl;
    }
    if (chunkStart < len) {
      chunks.push(wgsl.slice(chunkStart));
    }
    return chunks.join('');
  }

  function needsRtBvhPreludeInline(wgsl) {
    if (typeof wgsl !== 'string' || wgsl.length === 0) {
      return false;
    }
    if (!hasInlineRtHelperToken(wgsl)) {
      return false;
    }
    if (!RT_BVH_HELPER_CALL_RE.test(wgsl)) {
      return false;
    }
    const code = stripRtWgslComments(wgsl);
    return RT_BVH_HELPER_CALL_RE.test(code) && !RT_BVH_HELPER_DEF_RE.test(code);
  }

  function applyRtBvhPreludeInline(wgsl) {
    if (typeof wgsl !== 'string' || wgsl.length === 0) {
      return wgsl;
    }
    if (!hasInlineRtHelperToken(wgsl)) {
      return wgsl;
    }
    if (_inlineRtPreludeCache.has(wgsl)) {
      const cached = _inlineRtPreludeCache.get(wgsl);
      _inlineRtPreludeCache.delete(wgsl);
      _inlineRtPreludeCache.set(wgsl, cached);
      _inlineRtPreludeCacheHits += 1;
      return cached.value;
    }
    _inlineRtPreludeCacheMisses += 1;
    let result = wgsl;
    if (RT_BVH_HELPER_CALL_RE.test(wgsl)) {
      const code = stripRtWgslComments(wgsl);
      if (RT_BVH_HELPER_CALL_RE.test(code) && !RT_BVH_HELPER_DEF_RE.test(code)) {
        const source = wgsl.charCodeAt(0) === 0xfeff ? wgsl.slice(1) : wgsl;
        const insertAt = findRtWgslGlobalDirectivesEnd(source);
        if (insertAt === 0) {
          result = `${INLINE_RT_BVH_PRELUDE_WGSL}\n${source}`;
        } else {
          const prefix = source.slice(0, insertAt);
          const rest = source.slice(insertAt);
          const sepBefore = prefix.endsWith('\n') ? '' : '\n';
          const sepAfter = rest.startsWith('\n') || rest.startsWith('\r\n') ? '' : '\n';
          result = `${prefix}${sepBefore}${INLINE_RT_BVH_PRELUDE_WGSL}${sepAfter}${rest}`;
        }
      }
    }
    const weight = result === wgsl ? wgsl.length : wgsl.length + result.length;
    if (weight <= MAX_INLINE_RT_PRELUDE_CACHE_CHARS) {
      while (
        _inlineRtPreludeCache.size > 0 &&
        (_inlineRtPreludeCache.size >= MAX_INLINE_RT_PRELUDE_CACHE_ENTRIES ||
          _inlineRtPreludeCacheChars + weight > MAX_INLINE_RT_PRELUDE_CACHE_CHARS)
      ) {
        const oldestKey = _inlineRtPreludeCache.keys().next().value;
        const oldest = _inlineRtPreludeCache.get(oldestKey);
        _inlineRtPreludeCache.delete(oldestKey);
        if (oldest) {
          _inlineRtPreludeCacheChars -= oldest.weight;
        }
      }
      _inlineRtPreludeCache.set(wgsl, { value: result, weight });
      _inlineRtPreludeCacheChars += weight;
    }
    return result;
  }

  function clearInlineRtPreludeCache() {
    _inlineRtPreludeCache.clear();
    _inlineRtPreludeCacheChars = 0;
    _inlineRtPreludeCacheHits = 0;
    _inlineRtPreludeCacheMisses = 0;
  }

  function getInlineRtPreludeCacheStats() {
    return {
      entries: _inlineRtPreludeCache.size,
      maxEntries: MAX_INLINE_RT_PRELUDE_CACHE_ENTRIES,
      cachedChars: _inlineRtPreludeCacheChars,
      maxChars: MAX_INLINE_RT_PRELUDE_CACHE_CHARS,
      hits: _inlineRtPreludeCacheHits,
      misses: _inlineRtPreludeCacheMisses,
    };
  }

  const INLINE_RT_ARENA_GROUP_INDEX = 3;
  const INLINE_RT_ARENA_BINDINGS = Object.freeze([
    Object.freeze({ group: 3, binding: 16, name: 'pg6_arena0', bufferType: 'storage' }),
    Object.freeze({ group: 3, binding: 17, name: 'pg6_arena1', bufferType: 'storage' }),
    Object.freeze({ group: 3, binding: 18, name: 'pg6_arena2', bufferType: 'storage' }),
    Object.freeze({ group: 3, binding: 19, name: 'pg6_arena3', bufferType: 'storage' }),
    Object.freeze({ group: 3, binding: 20, name: 'pg6_arena_dir', bufferType: 'read-only-storage' }),
    Object.freeze({ group: 3, binding: 21, name: 'pg6_rt_stats', bufferType: 'storage' }),
  ]);

  function clearCaches() {
    _varRefReCache.clear();
    clearInlineRtPreludeCache();
    if (cachedRtBvhPreludeApi && typeof cachedRtBvhPreludeApi.clearRtBvhPreludeCache === 'function') {
      cachedRtBvhPreludeApi.clearRtBvhPreludeCache();
    }
  }

  function getCacheStats() {
    return {
      varRefReCacheSize: _varRefReCache.size,
      maxVarRefReCacheSize: MAX_VAR_REF_RE_CACHE,
      inlineRtPreludeCacheEntries: _inlineRtPreludeCache.size,
      maxInlineRtPreludeCacheEntries: MAX_INLINE_RT_PRELUDE_CACHE_ENTRIES,
      inlineRtPreludeCacheChars: _inlineRtPreludeCacheChars,
      inlineRtPreludeCacheHits: _inlineRtPreludeCacheHits,
      inlineRtPreludeCacheMisses: _inlineRtPreludeCacheMisses,
    };
  }

  const INLINE_RT_BVH_PRELUDE_API = Object.freeze({
    RT_BVH_PRELUDE_VERSION: INLINE_RT_BVH_PRELUDE_VERSION,
    RT_BVH_PRELUDE_WGSL: INLINE_RT_BVH_PRELUDE_WGSL,
    RT_ARENA_GROUP_INDEX: INLINE_RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDINGS: INLINE_RT_ARENA_BINDINGS,
    needsRtBvhPrelude: needsRtBvhPreludeInline,
    applyRtBvhPrelude: applyRtBvhPreludeInline,
    clearRtBvhPreludeCache: clearInlineRtPreludeCache,
    getRtBvhPreludeCacheStats: getInlineRtPreludeCacheStats,
  });

  const MAX_RT_BVH_PRELUDE_IMPORT_ATTEMPTS = 3;
  let cachedRtBvhPreludeApi = null;
  let pendingRtBvhPreludePromise = null;
  let rtBvhPreludeImportAttempts = 0;

  function resolveRtBvhPreludeApiSync() {
    if (cachedRtBvhPreludeApi) {
      return cachedRtBvhPreludeApi;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6RtBvhPrelude &&
      typeof globalThis.PlayGta6RtBvhPrelude.applyRtBvhPrelude === 'function'
    ) {
      cachedRtBvhPreludeApi = globalThis.PlayGta6RtBvhPrelude;
      return cachedRtBvhPreludeApi;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./rt_bvh_prelude.js');
        if (mod && typeof mod.applyRtBvhPrelude === 'function') {
          cachedRtBvhPreludeApi = mod;
          return cachedRtBvhPreludeApi;
        }
      } catch (_) {
        // Optional ESM helper unavailable synchronously in this environment.
      }
    }
    return null;
  }

  function ensureRtBvhPreludeLoaded() {
    const syncApi = resolveRtBvhPreludeApiSync();
    if (syncApi) {
      return Promise.resolve(syncApi);
    }
    if (!pendingRtBvhPreludePromise) {
      if (rtBvhPreludeImportAttempts >= MAX_RT_BVH_PRELUDE_IMPORT_ATTEMPTS) {
        return Promise.resolve(INLINE_RT_BVH_PRELUDE_API);
      }
      rtBvhPreludeImportAttempts += 1;
      pendingRtBvhPreludePromise = Promise.resolve()
        .then(() => import('./rt_bvh_prelude.js'))
        .then((mod) => {
          if (mod && typeof mod.applyRtBvhPrelude === 'function') {
            cachedRtBvhPreludeApi = mod;
            return mod;
          }
          pendingRtBvhPreludePromise = null;
          return INLINE_RT_BVH_PRELUDE_API;
        })
        .catch(() => {
          pendingRtBvhPreludePromise = null;
          return INLINE_RT_BVH_PRELUDE_API;
        });
    }
    return pendingRtBvhPreludePromise;
  }

  function applyRtBvhPreludeIfNeeded(code) {
    if (typeof code !== 'string' || code.length === 0) {
      return code;
    }
    const api = resolveRtBvhPreludeApiSync();
    if (api && typeof api.applyRtBvhPrelude === 'function') {
      return api.applyRtBvhPrelude(code);
    }
    // Best-effort ESM preload while applying the byte-identical synchronous inline fallback
    // immediately so no shader calling pg6_bvh_intersect/pg6_load32 ever compiles un-prefixed.
    if (!pendingRtBvhPreludePromise && rtBvhPreludeImportAttempts === 0) {
      ensureRtBvhPreludeLoaded();
    }
    return applyRtBvhPreludeInline(code);
  }

  const DEFAULT_FALLBACK_SAMPLER_DESCRIPTORS = Object.freeze({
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

  function normalizeFallbackSamplerKind(kind) {
    if (typeof kind !== 'string') {
      return 'filtering';
    }
    const key = kind.trim().toLowerCase();
    if (
      key === 'non-filtering' ||
      key === 'non_filtering' ||
      key === 'nonfiltering' ||
      key === 'point' ||
      key === 'nearest' ||
      key === 'nearest-clamp' ||
      key === 'point-clamp'
    ) {
      return 'non-filtering';
    }
    if (
      key === 'comparison' ||
      key === 'compare' ||
      key === 'shadow' ||
      key === 'less-equal' ||
      key === 'less_equal' ||
      key === 'pcf'
    ) {
      return 'comparison';
    }
    return 'filtering';
  }

  const DEFAULT_MISSING_SUMMARY_LIMIT = 32;
  const VALID_MISSING_SHADER_REASONS = Object.freeze(
    new Set(['not_in_pack', 'reflection_failed', 'compile_failed', 'other'])
  );

  function sanitizeMissingShaderReason(raw) {
    if (typeof raw !== 'string') {
      return 'other';
    }
    if (VALID_MISSING_SHADER_REASONS.has(raw)) {
      return raw;
    }
    const key = raw
      .trim()
      .toLowerCase()
      .replace(REASON_SEP_RE, '_');
    return VALID_MISSING_SHADER_REASONS.has(key) ? key : 'other';
  }

  function sanitizeTelemetryStage(stage) {
    if (typeof stage === 'number') {
      return WGPK_STAGE_NAMES_LOCAL[stage] || 'unknown';
    }
    if (typeof stage === 'string') {
      const key = stage.trim().toLowerCase();
      if (key === 'vertex' || key === 'vs' || key === 'vert' || key === '1') {
        return 'vertex';
      }
      if (
        key === 'fragment' ||
        key === 'fs' ||
        key === 'frag' ||
        key === 'pixel' ||
        key === 'ps' ||
        key === '2'
      ) {
        return 'fragment';
      }
      if (key === 'compute' || key === 'cs' || key === 'comp' || key === '3') {
        return 'compute';
      }
    }
    return 'unknown';
  }

  function sanitizeMissingShaderRecord(entry) {
    if (!entry || typeof entry !== 'object') {
      return null;
    }
    const rawHash =
      entry.hash !== undefined
        ? entry.hash
        : entry.shaderHash !== undefined
          ? entry.shaderHash
          : entry.hashHex;
    const hashBigInt = normalizeShaderHashBigIntLocal(rawHash);
    if (hashBigInt === null) {
      return null;
    }
    const hash = formatShaderHashHexLocal(hashBigInt);
    const stage = sanitizeTelemetryStage(entry.stage);
    const rawHits =
      entry.hitCount !== undefined
        ? entry.hitCount
        : entry.hits !== undefined
          ? entry.hits
          : entry.drawCount !== undefined
            ? entry.drawCount
            : entry.count;
    const hitCount = rawHits === undefined || rawHits === null ? 1 : toNonNegativeInt(rawHits, 0);
    const firstSeenMs = toNonNegativeFinite(entry.firstSeenMs);
    const lastSeenMs = toNonNegativeFinite(entry.lastSeenMs);

    const sanitized = {
      hash,
      stage,
      hits: hitCount,
      hitCount,
    };
    if (firstSeenMs !== null) {
      sanitized.firstSeenMs = firstSeenMs;
    }
    if (lastSeenMs !== null) {
      sanitized.lastSeenMs = lastSeenMs;
    }
    return sanitized;
  }

  /**
   * W179: Sanitize and bound a categorized missing-shader summary so telemetry snapshots and
   * `getStats` responses never expose host paths, raw WGSL, raw buffers, or unbounded lists.
   *
   * @param {object | null | undefined} raw
   * @param {number} [limit=DEFAULT_MISSING_SUMMARY_LIMIT]
   */
  function sanitizeMissingShaderSummary(raw, limit = DEFAULT_MISSING_SUMMARY_LIMIT) {
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const maxTop =
      Number.isInteger(limit) && limit >= 0 ? limit : DEFAULT_MISSING_SUMMARY_LIMIT;
    const countsByReasonSrc =
      raw.countsByReason && typeof raw.countsByReason === 'object' ? raw.countsByReason : EMPTY_OBJ;
    const countsByStageSrc =
      raw.countsByStage && typeof raw.countsByStage === 'object' ? raw.countsByStage : EMPTY_OBJ;
    const uniqueByReasonSrc =
      raw.uniqueCountsByReason && typeof raw.uniqueCountsByReason === 'object'
        ? raw.uniqueCountsByReason
        : EMPTY_OBJ;
    const uniqueByStageSrc =
      raw.uniqueCountsByStage && typeof raw.uniqueCountsByStage === 'object'
        ? raw.uniqueCountsByStage
        : EMPTY_OBJ;
    const guardSrc =
      raw.realShaderGuard && typeof raw.realShaderGuard === 'object' ? raw.realShaderGuard : EMPTY_OBJ;
    const rawTop = Array.isArray(raw.topMissing) ? raw.topMissing : null;
    const topMissing = [];
    if (rawTop !== null) {
      for (let i = 0; i < rawTop.length && topMissing.length < maxTop; i += 1) {
        const row = rawTop[i];
        if (!row || typeof row !== 'object') {
          continue;
        }
        const rawHash =
          row.hashHex !== undefined
            ? row.hashHex
            : row.hash !== undefined
              ? row.hash
              : row.shaderHash;
        const hashBigInt = normalizeShaderHashBigIntLocal(rawHash);
        if (hashBigInt === null) {
          continue;
        }
        const rowReasons = row.reasons && typeof row.reasons === 'object' ? row.reasons : EMPTY_OBJ;
        const reason = sanitizeMissingShaderReason(row.reason);
        const lastReason = sanitizeMissingShaderReason(
          row.lastReason !== undefined ? row.lastReason : reason
        );
        const cleanRow = {
          hashHex: formatShaderHashHexLocal(hashBigInt),
          stage: sanitizeTelemetryStage(row.stage),
          reason,
          lastReason,
          hitCount: toNonNegativeInt(
            row.hitCount !== undefined ? row.hitCount : row.hits !== undefined ? row.hits : row.count,
            0
          ),
          reasons: {
            not_in_pack: toNonNegativeInt(rowReasons.not_in_pack, 0),
            reflection_failed: toNonNegativeInt(rowReasons.reflection_failed, 0),
            compile_failed: toNonNegativeInt(rowReasons.compile_failed, 0),
            other: toNonNegativeInt(rowReasons.other, 0),
          },
        };
        const firstSeenMs = toNonNegativeFinite(row.firstSeenMs);
        const lastSeenMs = toNonNegativeFinite(row.lastSeenMs);
        if (firstSeenMs !== null) {
          cleanRow.firstSeenMs = firstSeenMs;
        }
        if (lastSeenMs !== null) {
          cleanRow.lastSeenMs = lastSeenMs;
        }
        topMissing.push(cleanRow);
      }
    }
    return {
      totalMissingEvents: toNonNegativeInt(raw.totalMissingEvents, 0),
      uniqueMissingHashes: toNonNegativeInt(raw.uniqueMissingHashes, topMissing.length),
      maxTrackedHashes: toNonNegativeInt(raw.maxTrackedHashes, 0),
      overflowCount: toNonNegativeInt(raw.overflowCount, 0),
      countsByReason: {
        not_in_pack: toNonNegativeInt(countsByReasonSrc.not_in_pack, 0),
        reflection_failed: toNonNegativeInt(countsByReasonSrc.reflection_failed, 0),
        compile_failed: toNonNegativeInt(countsByReasonSrc.compile_failed, 0),
        other: toNonNegativeInt(countsByReasonSrc.other, 0),
      },
      countsByStage: {
        vertex: toNonNegativeInt(countsByStageSrc.vertex, 0),
        fragment: toNonNegativeInt(countsByStageSrc.fragment, 0),
        compute: toNonNegativeInt(countsByStageSrc.compute, 0),
      },
      uniqueCountsByReason: {
        not_in_pack: toNonNegativeInt(uniqueByReasonSrc.not_in_pack, 0),
        reflection_failed: toNonNegativeInt(uniqueByReasonSrc.reflection_failed, 0),
        compile_failed: toNonNegativeInt(uniqueByReasonSrc.compile_failed, 0),
        other: toNonNegativeInt(uniqueByReasonSrc.other, 0),
      },
      uniqueCountsByStage: {
        vertex: toNonNegativeInt(uniqueByStageSrc.vertex, 0),
        fragment: toNonNegativeInt(uniqueByStageSrc.fragment, 0),
        compute: toNonNegativeInt(uniqueByStageSrc.compute, 0),
      },
      realShaderGuard: {
        registeredRealShaders: toNonNegativeInt(guardSrc.registeredRealShaders, 0),
        blockedOverrideCount: toNonNegativeInt(guardSrc.blockedOverrideCount, 0),
        overflowBlockedCount: toNonNegativeInt(guardSrc.overflowBlockedCount, 0),
      },
      topMissing,
    };
  }

  /**
   * W167: sanitized default fallback sampler synthesis counters.
   */
  function resolveFallbackSamplerTelemetry(processor, stats) {
    let cacheStats = null;
    try {
      if (
        processor &&
        processor.pipelineCache &&
        typeof processor.pipelineCache.getStats === 'function'
      ) {
        cacheStats = processor.pipelineCache.getStats();
      } else if (stats && stats.pipelineCache && typeof stats.pipelineCache === 'object') {
        cacheStats = stats.pipelineCache;
      }
    } catch (_) {
      cacheStats = null;
    }
    const localCreated =
      processor && typeof processor._fallbackSamplersCreated === 'number'
        ? toNonNegativeInt(processor._fallbackSamplersCreated, 0)
        : 0;
    const localSynthesized =
      processor && typeof processor._fallbackSamplerBindingsSynthesized === 'number'
        ? toNonNegativeInt(processor._fallbackSamplerBindingsSynthesized, 0)
        : 0;
    const localCount =
      processor &&
      processor._defaultFallbackSamplers &&
      typeof processor._defaultFallbackSamplers.size === 'number'
        ? toNonNegativeInt(processor._defaultFallbackSamplers.size, 0)
        : 0;
    const cacheCreated = toNonNegativeInt(cacheStats && cacheStats.fallbackSamplersCreated, 0);
    const cacheSynthesized = toNonNegativeInt(
      cacheStats && cacheStats.fallbackSamplerBindingsSynthesized,
      0
    );
    const cacheCount = toNonNegativeInt(cacheStats && cacheStats.fallbackSamplerCount, 0);
    return {
      fallbackSamplersCreated:
        stats && stats.fallbackSamplersCreated !== undefined && cacheCreated + localCreated === 0
          ? toNonNegativeInt(stats.fallbackSamplersCreated, 0)
          : cacheCreated + localCreated,
      fallbackSamplerBindingsSynthesized:
        stats &&
        stats.fallbackSamplerBindingsSynthesized !== undefined &&
        cacheSynthesized + localSynthesized === 0
          ? toNonNegativeInt(stats.fallbackSamplerBindingsSynthesized, 0)
          : cacheSynthesized + localSynthesized,
      fallbackSamplerCount: cacheCount + localCount,
    };
  }

  /**
   * Stateful coordinator for fallback shader profile scanning, specialized fallback pipeline and
   * bind-group caching, and default fallback sampler synthesis. Delegates cleanly from
   * `WgpuCommandProcessor` while keeping processor state fields intact for backward compatibility.
   */
  class WgpuFallbackShaders {
    constructor(options = {}) {
      this._options = options && typeof options === 'object' ? options : {};
    }

    setFallbackDrawContext(processor, drawState) {
      processor._explicitFallbackDrawContext =
        drawState && typeof drawState === 'object' ? { ...drawState } : null;
    }

    resolveFallbackShader(processor, hash, stage, drawStateOrOptions) {
      if (
        !processor.shaderFallbackRouter ||
        typeof processor.shaderFallbackRouter.resolve !== 'function'
      ) {
        return null;
      }
      const stageName =
        typeof stage === 'number' ? stageCodeToName(stage) || 'vertex' : String(stage || 'vertex');
      let profile = processor._defaultFallbackProfile;
      if (typeof drawStateOrOptions === 'string') {
        profile = normalizeFallbackProfileName(drawStateOrOptions);
      } else if (drawStateOrOptions && typeof drawStateOrOptions === 'object') {
        if (typeof drawStateOrOptions.profile === 'string') {
          profile = normalizeFallbackProfileName(drawStateOrOptions.profile);
        } else {
          profile = selectFallbackShaderProfile(drawStateOrOptions);
        }
      } else if (processor._explicitFallbackDrawContext) {
        profile = selectFallbackShaderProfile(processor._explicitFallbackDrawContext);
      }

      const big = normalizeShaderHashBigIntLocal(hash);
      const lookupHashHex = big !== null ? formatShaderHashHexLocal(big) : String(hash);
      const resolved = callFallbackRouterResolve(
        processor.shaderFallbackRouter,
        lookupHashHex,
        stageName,
        profile
      );
      if (resolved && resolved.source === 'builtin') {
        const effectiveProfile = normalizeFallbackProfileName(resolved.profile || profile);
        processor._recordFallbackProfileUsage(effectiveProfile);
        resolved.profile = effectiveProfile;
      }
      return resolved;
    }

    recordFallbackProfileUsage(processor, profile) {
      const canonical = normalizeFallbackProfileName(profile);
      processor._fallbackProfileCounts[canonical] =
        (processor._fallbackProfileCounts[canonical] || 0) + 1;
      processor._lastFallbackProfile = canonical;
    }

    invalidateSpecializedPipelinesFor(processor, pipelineId) {
      if (
        processor._specializedFallbackPipelines.size === 0 &&
        processor._specializedFallbackBindGroups.size === 0
      ) {
        return;
      }
      const prefix = `${pipelineId}|`;
      if (processor._specializedFallbackPipelines.size > 0) {
        for (const key of processor._specializedFallbackPipelines.keys()) {
          if (key.startsWith(prefix)) {
            processor._specializedFallbackPipelines.delete(key);
          }
        }
      }
      if (processor._specializedFallbackBindGroups.size > 0) {
        for (const key of processor._specializedFallbackBindGroups.keys()) {
          if (key.startsWith(prefix)) {
            processor._specializedFallbackBindGroups.delete(key);
          }
        }
      }
    }

    invalidateSpecializedBindGroupsFor(processor, bindGroupId) {
      if (processor._specializedFallbackBindGroups.size === 0) {
        return;
      }
      const suffix = `|${bindGroupId}`;
      for (const key of processor._specializedFallbackBindGroups.keys()) {
        if (key.endsWith(suffix)) {
          processor._specializedFallbackBindGroups.delete(key);
        }
      }
    }

    ensureCommandStreamFallbackProfiles(processor) {
      if (!processor._pendingCommandStreamScanned) {
        processor._pendingCommandStreamScanned = true;
        const view = processor._pendingCommandStreamView;
        if (view) {
          processor._pendingCommandStreamShaderProfiles =
            processor._scanCommandBufferFallbackProfiles(
              view,
              processor._pendingCommandStreamStartOffset,
              processor._pendingCommandStreamEndOffset
            );
        }
      }
      return processor._pendingCommandStreamShaderProfiles;
    }

    scanCommandBufferFallbackProfiles(processor, view, startOffset = 0, endOffset = view.byteLength) {
      if (
        !processor.shaderFallbackRouter ||
        typeof processor.shaderFallbackRouter.resolve !== 'function'
      ) {
        return null;
      }
      processor._fallbackProfileScanCount += 1;

      const localPipelines = new Map();
      const localBindGroups = new Map();
      const shaderProfileHints = new Map();

      let activePipelineId = null;
      const boundBindGroups = new Map();
      const boundVertexBuffers = new Map();
      const scanDrawState = {
        vertexCount: 0,
        instanceCount: 0,
        vertexStride: 0,
        bindGroups: boundBindGroups,
        vertexBuffers: boundVertexBuffers,
      };

      const recordHint = (shaderId, profile) => {
        if (!shaderId || profile === FALLBACK_PROFILE.DEFAULT) {
          return;
        }
        const existing = shaderProfileHints.get(shaderId);
        if (!existing || existing === FALLBACK_PROFILE.DEFAULT) {
          shaderProfileHints.set(shaderId, profile);
        }
      };

      const limit = Math.min(view.byteLength, endOffset);
      let offset = startOffset;
      while (offset + 8 <= limit) {
        const opcode = view.getUint16(offset, true);
        const payloadBytes = view.getUint32(offset + 4, true);
        const payloadOffset = offset + 8;
        if (payloadOffset + payloadBytes > limit) break;

        switch (opcode) {
          case OPCODES_LOCAL.BEGIN_FRAME:
          case OPCODES_LOCAL.PRESENT:
            activePipelineId = null;
            boundBindGroups.clear();
            boundVertexBuffers.clear();
            break;
          case OPCODES_LOCAL.CREATE_RENDER_PIPELINE:
            if (payloadBytes >= 24) {
              const pipeId = view.getUint32(payloadOffset, true);
              const vsShaderId = view.getUint32(payloadOffset + 4, true);
              const fsShaderId = view.getUint32(payloadOffset + 8, true);
              const vertexStride = view.getUint32(payloadOffset + 12, true);
              localPipelines.set(pipeId, { vsShaderId, fsShaderId, vertexStride });
            }
            break;
          case OPCODES_LOCAL.CREATE_BIND_GROUP:
            if (payloadBytes >= 16) {
              const bgId = view.getUint32(payloadOffset, true);
              const entryCount = view.getUint32(payloadOffset + 12, true);
              if (16 + entryCount * 32 <= payloadBytes) {
                let hasCbv = false;
                let hasTexture = false;
                let hasSampler = false;
                for (let i = 0; i < entryCount; i += 1) {
                  const entryOffset = payloadOffset + 16 + i * 32;
                  const resourceType = view.getUint32(entryOffset + 4, true);
                  if (resourceType === BIND_RESOURCE_TYPE_LOCAL.BUFFER) {
                    hasCbv = true;
                  } else if (resourceType === BIND_RESOURCE_TYPE_LOCAL.TEXTURE_VIEW) {
                    hasTexture = true;
                  } else if (resourceType === BIND_RESOURCE_TYPE_LOCAL.SAMPLER) {
                    hasSampler = true;
                  }
                }
                localBindGroups.set(bgId, { hasCbv, hasTexture, hasSampler });
              }
            }
            break;
          case OPCODES_LOCAL.SET_PIPELINE:
            if (payloadBytes >= 4) {
              activePipelineId = view.getUint32(payloadOffset, true);
            }
            break;
          case OPCODES_LOCAL.SET_BIND_GROUP:
            if (payloadBytes >= 8) {
              const groupIndex = view.getUint32(payloadOffset, true);
              const bgId = view.getUint32(payloadOffset + 4, true);
              const bgMeta =
                localBindGroups.get(bgId) ||
                processor._bindGroupMeta.get(bgId) ||
                processor.bindGroups.get(bgId) ||
                null;
              if (bgMeta) {
                boundBindGroups.set(groupIndex, bgMeta);
              }
            }
            break;
          case OPCODES_LOCAL.SET_VERTEX_BUFFER:
            if (payloadBytes >= 16) {
              const slot = view.getUint32(payloadOffset, true);
              const bufferId = view.getUint32(payloadOffset + 4, true);
              const existingBuf = processor.buffers.get(bufferId);
              const strideVal =
                existingBuf && typeof existingBuf.stride === 'number'
                  ? existingBuf.stride
                  : existingBuf && typeof existingBuf.arrayStride === 'number'
                    ? existingBuf.arrayStride
                    : undefined;
              const prevSlot = boundVertexBuffers.get(slot);
              if (prevSlot) {
                prevSlot.bufferId = bufferId;
                prevSlot.stride = strideVal;
              } else {
                boundVertexBuffers.set(slot, { bufferId, stride: strideVal });
              }
            }
            break;
          case OPCODES_LOCAL.DRAW:
          case OPCODES_LOCAL.DRAW_INDEXED: {
            const minBytes = opcode === OPCODES_LOCAL.DRAW ? 16 : 20;
            if (payloadBytes >= minBytes && activePipelineId !== null) {
              const vertexCount = view.getUint32(payloadOffset, true);
              const instanceCount = view.getUint32(payloadOffset + 4, true);
              const pipeMeta =
                localPipelines.get(activePipelineId) ||
                processor._pipelineMeta.get(activePipelineId);
              if (pipeMeta) {
                scanDrawState.vertexCount = vertexCount;
                scanDrawState.instanceCount = instanceCount;
                scanDrawState.vertexStride = pipeMeta.vertexStride || 0;
                const profile = selectFallbackShaderProfile(scanDrawState);
                if (profile !== FALLBACK_PROFILE.DEFAULT) {
                  recordHint(pipeMeta.vsShaderId, profile);
                  if (pipeMeta.fsShaderId) {
                    recordHint(pipeMeta.fsShaderId, profile);
                  }
                }
              }
            }
            break;
          }
          default:
            break;
        }

        offset = payloadOffset + payloadBytes;
      }

      return shaderProfileHints.size > 0 ? shaderProfileHints : null;
    }

    getOrCreateSpecializedFallbackPipeline(processor, pipeMeta, profile) {
      if (
        !pipeMeta ||
        !processor.device ||
        !processor.shaderFallbackRouter ||
        typeof processor.shaderFallbackRouter.resolve !== 'function'
      ) {
        return null;
      }
      const canonicalProfile = normalizeFallbackProfileName(profile);
      if (
        canonicalProfile === FALLBACK_PROFILE.DEFAULT ||
        canonicalProfile === pipeMeta.fallbackProfile
      ) {
        return null;
      }

      const passSpec = resolveActivePassTargetSpecInto(processor, pipeMeta, _passTargetSpecScratch);
      const vsOrig = processor.ensureShaderModule(pipeMeta.vsShaderId);
      const fsOrig = pipeMeta.fsShaderId ? processor.ensureShaderModule(pipeMeta.fsShaderId) : null;
      if (!vsOrig) {
        return null;
      }

      const topology = pipeMeta.topology || 'triangle-list';
      const allBuiltinStages =
        vsOrig.source === 'builtin' && (!fsOrig || fsOrig.source === 'builtin');
      const specFastKey = allBuiltinStages
        ? `spec:${canonicalProfile}:${topology}:${fsOrig && !passSpec.isDepthOnly ? passSpec.passSig : `none|d:${passSpec.depthFormat || ''}|s:${passSpec.sampleCount}`}`
        : `spec:${pipeMeta.id}:${canonicalProfile}:${topology}:${fsOrig && !passSpec.isDepthOnly ? passSpec.passSig : `none|d:${passSpec.depthFormat || ''}|s:${passSpec.sampleCount}`}`;
      const cacheKey = specFastKey;
      if (processor._specializedFallbackPipelines.has(cacheKey)) {
        const hit = processor._specializedFallbackPipelines.get(cacheKey);
        processor._specializedFallbackPipelines.delete(cacheKey);
        processor._specializedFallbackPipelines.set(cacheKey, hit);
        return hit;
      }

      const getOrCreateFallbackStageModule = (stageKey, code, extraKey = '') => {
        const modKey = extraKey ? `${stageKey}:${canonicalProfile}:${extraKey}` : `${stageKey}:${canonicalProfile}`;
        const cachedMod = processor._specializedFallbackShaderModules.get(modKey);
        if (cachedMod && cachedMod.code === code) {
          return cachedMod.module;
        }
        const stallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
        const mod = processor.device.createShaderModule({ code });
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall('createShaderModule', stallStartMs, modKey);
        }
        if (processor._specializedFallbackShaderModules.size >= MAX_SPECIALIZED_FALLBACK_SHADER_MODULES) {
          const oldestModKey = processor._specializedFallbackShaderModules.keys().next().value;
          if (oldestModKey !== undefined) {
            processor._specializedFallbackShaderModules.delete(oldestModKey);
          }
        }
        processor._specializedFallbackShaderModules.set(modKey, { code, module: mod });
        return mod;
      };

      let vsModule = vsOrig.module;
      let vsEntryPoint = vsOrig.entryPoint || 'vs_main';
      let changed = false;

      if (vsOrig.source === 'builtin') {
        const vsHash =
          vsOrig.requestedHash || vsOrig.hashHex || fnv1a64Hex(`empty:vertex:${pipeMeta.vsShaderId}`);
        const resolvedVs = callFallbackRouterResolve(
          processor.shaderFallbackRouter,
          vsHash,
          'vertex',
          canonicalProfile
        );
        if (resolvedVs && typeof resolvedVs.wgsl === 'string' && resolvedVs.wgsl.length > 0) {
          if (resolvedVs.wgsl !== vsOrig.code) {
            const vsCode = applyRtBvhPreludeIfNeeded(resolvedVs.wgsl);
            vsModule = getOrCreateFallbackStageModule('vertex', vsCode);
            vsEntryPoint =
              resolvedVs.entryPoint ||
              extractWgslEntryPoint(vsCode, SHADER_STAGE_LOCAL.VERTEX) ||
              'vs_main';
            changed = true;
          }
          processor._recordFallbackProfileUsage(resolvedVs.profile || canonicalProfile);
        }
      }

      let fsModule = fsOrig ? fsOrig.module : null;
      let fsEntryPoint = fsOrig ? fsOrig.entryPoint || 'fs_main' : 'fs_main';
      let fsTargetSynthesized = false;

      if (!passSpec.isDepthOnly && fsOrig && fsOrig.source === 'builtin') {
        const needsTargetMatchingFs =
          passSpec.hasIntegerSlot0 ||
          (passSpec.colorFormats.length > 0 &&
            (typeof passSpec.colorFormats[0] !== 'string' ||
              passSpec.colorFormats[0].length === 0 ||
              passSpec.colorFormats[0] === 'undefined'));
        if (needsTargetMatchingFs) {
          const targetFsCode = buildTargetCompatibleFallbackFsWgsl(passSpec.colorFormats);
          if (typeof targetFsCode === 'string' && targetFsCode.length > 0) {
            fsModule = getOrCreateFallbackStageModule('fragment', targetFsCode, passSpec.passSig);
            fsEntryPoint = 'fs_main';
            fsTargetSynthesized = true;
            changed = true;
          }
        } else {
          const fsHash =
            fsOrig.requestedHash || fsOrig.hashHex || fnv1a64Hex(`empty:fragment:${pipeMeta.fsShaderId}`);
          const resolvedFs = callFallbackRouterResolve(
            processor.shaderFallbackRouter,
            fsHash,
            'fragment',
            canonicalProfile
          );
          if (resolvedFs && typeof resolvedFs.wgsl === 'string' && resolvedFs.wgsl.length > 0) {
            if (resolvedFs.wgsl !== fsOrig.code) {
              const fsCode = applyRtBvhPreludeIfNeeded(resolvedFs.wgsl);
              fsModule = getOrCreateFallbackStageModule('fragment', fsCode);
              fsEntryPoint =
                resolvedFs.entryPoint ||
                extractWgslEntryPoint(fsCode, SHADER_STAGE_LOCAL.FRAGMENT) ||
                'fs_main';
              changed = true;
            }
            processor._recordFallbackProfileUsage(resolvedFs.profile || canonicalProfile);
          }
        }
      }

      if (!changed) {
        const existing = processor.pipelines.get(pipeMeta.id) || null;
        const entry = { pipeline: existing, profile: canonicalProfile, changed: false, cacheKey };
        if (processor._specializedFallbackPipelines.size >= MAX_SPECIALIZED_FALLBACK_PIPELINES) {
          const oldestKey = processor._specializedFallbackPipelines.keys().next().value;
          if (oldestKey !== undefined) {
            processor._specializedFallbackPipelines.delete(oldestKey);
          }
        }
        processor._specializedFallbackPipelines.set(cacheKey, entry);
        return entry;
      }

      let vertexBuffers = FALLBACK_VERTEX_BUFFERS_EMPTY;
      if (canonicalProfile === FALLBACK_PROFILE.SPLASH_RECT_24B) {
        vertexBuffers = FALLBACK_VERTEX_BUFFERS_SPLASH_RECT_24B;
      } else if (canonicalProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B) {
        vertexBuffers = FALLBACK_VERTEX_BUFFERS_24B;
      } else if (canonicalProfile === FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV) {
        vertexBuffers = FALLBACK_VERTEX_BUFFERS_EMPTY;
      }

      const descriptor = {
        layout: 'auto',
        vertex: {
          module: vsModule,
          entryPoint: vsEntryPoint,
          buffers: vertexBuffers,
        },
        primitive: {
          topology,
        },
      };
      if (!passSpec.isDepthOnly && fsOrig && fsModule) {
        const targets = [];
        for (let i = 0; i < passSpec.colorFormats.length; i += 1) {
          const fmt = passSpec.colorFormats[i];
          if (typeof fmt === 'string' && fmt.length > 0 && fmt !== 'undefined') {
            if (!fsTargetSynthesized && i > 0) {
              targets.push({ format: fmt, writeMask: 0 });
            } else {
              targets.push({ format: fmt });
            }
          } else {
            targets.push(null);
          }
        }
        descriptor.fragment = {
          module: fsModule,
          entryPoint: fsEntryPoint,
          targets,
        };
      }
      if (passSpec.depthFormat !== null) {
        descriptor.depthStencil =
          passSpec.depthFormat === 'stencil8'
            ? { format: passSpec.depthFormat, depthWriteEnabled: false }
            : { format: passSpec.depthFormat, depthWriteEnabled: false, depthCompare: 'always' };
      }
      if (passSpec.sampleCount > 1) {
        descriptor.multisample = { count: passSpec.sampleCount };
      }

      let pipeline;
      const pipeStallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
      if (
        processor.pipelineCache &&
        typeof processor.pipelineCache.getFastRenderPipeline === 'function'
      ) {
        pipeline = processor.pipelineCache.getFastRenderPipeline(specFastKey, descriptor);
      } else if (
        processor.pipelineCache &&
        typeof processor.pipelineCache.getOrCreateRenderPipeline === 'function'
      ) {
        pipeline = processor.pipelineCache.getOrCreateRenderPipeline(descriptor, specFastKey);
      } else {
        pipeline = processor.device.createRenderPipeline(descriptor);
      }
      if (processor._gpuStallWarnMs > 0) {
        const shaderTag = vsOrig.requestedHash || vsOrig.hashHex || specFastKey;
        processor._maybeWarnGpuStall('createRenderPipeline', pipeStallStartMs, shaderTag);
      }
      if (!pipeline) {
        return null;
      }
      const entry = { pipeline, profile: canonicalProfile, changed: true, cacheKey };
      if (processor._specializedFallbackPipelines.size >= MAX_SPECIALIZED_FALLBACK_PIPELINES) {
        const oldestKey = processor._specializedFallbackPipelines.keys().next().value;
        if (oldestKey !== undefined) {
          processor._specializedFallbackPipelines.delete(oldestKey);
        }
      }
      processor._specializedFallbackPipelines.set(cacheKey, entry);
      return entry;
    }

    getOrCreateSpecializedBindGroup(processor, pipeId, profile, specPipeline, groupIndex, bgMeta) {
      if (
        !specPipeline ||
        !bgMeta ||
        !Array.isArray(bgMeta.entries) ||
        typeof specPipeline.getBindGroupLayout !== 'function' ||
        !processor.device ||
        typeof processor.device.createBindGroup !== 'function'
      ) {
        return null;
      }
      const key = `${pipeId}|${profile}|${groupIndex}|${bgMeta.id}`;
      if (processor._specializedFallbackBindGroups.has(key)) {
        const hit = processor._specializedFallbackBindGroups.get(key);
        processor._specializedFallbackBindGroups.delete(key);
        processor._specializedFallbackBindGroups.set(key, hit);
        return hit;
      }
      try {
        const layout = specPipeline.getBindGroupLayout(groupIndex);
        if (!layout) {
          return null;
        }
        let entries = bgMeta.entries;
        if (
          (profile === FALLBACK_PROFILE.TEXTURED_QUAD_24B ||
            profile === FALLBACK_PROFILE.SPLASH_RECT_24B) &&
          groupIndex === 0 &&
          !bgMeta.hasSampler &&
          typeof processor.device.createSampler === 'function'
        ) {
          const synthLayoutEntries =
            profile === FALLBACK_PROFILE.SPLASH_RECT_24B
              ? FALLBACK_SYNTH_SAMPLER_BINDING_2
              : FALLBACK_SYNTH_SAMPLER_BINDING_1;
          const synth = processor.synthesizeFallbackSamplerEntries(synthLayoutEntries, entries);
          if (synth && Array.isArray(synth.entries)) {
            entries = synth.entries;
          }
        }
        const bg = processor.device.createBindGroup({
          layout,
          entries,
        });
        if (processor._specializedFallbackBindGroups.size >= MAX_SPECIALIZED_FALLBACK_BIND_GROUPS) {
          const oldestKey = processor._specializedFallbackBindGroups.keys().next().value;
          if (oldestKey !== undefined) {
            processor._specializedFallbackBindGroups.delete(oldestKey);
          }
        }
        processor._specializedFallbackBindGroups.set(key, bg);
        return bg;
      } catch (_) {
        return null;
      }
    }

    maybeSpecializeFallbackPipeline(processor, pass, vertexCount, instanceCount) {
      const ps = processor._presentState;
      if (ps.activePipelineId === null || !processor.shaderFallbackRouter) {
        return;
      }
      const pipeMeta = processor._pipelineMeta.get(ps.activePipelineId);
      if (!pipeMeta || !pipeMeta.isFallback) {
        return;
      }
      const scratch = processor._fallbackProfileStateScratch;
      scratch.vertexCount = vertexCount;
      scratch.instanceCount = instanceCount;
      scratch.vertexStride = pipeMeta.vertexStride || 0;
      const desiredProfile = selectFallbackShaderProfile(scratch);
      if (
        desiredProfile === FALLBACK_PROFILE.DEFAULT ||
        desiredProfile === pipeMeta.fallbackProfile
      ) {
        return;
      }
      const spec = processor._getOrCreateSpecializedFallbackPipeline(pipeMeta, desiredProfile);
      if (!spec || !spec.changed || !spec.pipeline) {
        return;
      }
      const key = spec.cacheKey || `${pipeMeta.id}|${desiredProfile}`;
      if (ps.specializedActiveKey !== key) {
        processor._passSetPipeline(pass, spec.pipeline);
        for (const [groupIndex, boundBg] of processor._boundBindGroups.entries()) {
          if (boundBg && boundBg.meta) {
            const specBg = processor._getOrCreateSpecializedBindGroup(
              pipeMeta.id,
              desiredProfile,
              spec.pipeline,
              groupIndex,
              boundBg.meta
            );
            if (specBg) {
              processor._passSetBindGroup(pass, groupIndex, specBg);
              boundBg.bindGroup = specBg;
            }
          }
        }
        ps.specializedActiveKey = key;
      }
    }

    getOrCreateDefaultSampler(processor, kind = 'filtering') {
      if (processor._destroyed || !processor.device) {
        return null;
      }
      if (
        processor.pipelineCache &&
        typeof processor.pipelineCache.getOrCreateDefaultSampler === 'function'
      ) {
        try {
          return processor.pipelineCache.getOrCreateDefaultSampler(kind);
        } catch (_) {
          return null;
        }
      }
      if (typeof processor.device.createSampler !== 'function') {
        return null;
      }
      const canonical = normalizeFallbackSamplerKind(kind);
      const cached = processor._defaultFallbackSamplers.get(canonical);
      if (cached !== undefined) {
        return cached;
      }
      try {
        const sampler = processor.device.createSampler(DEFAULT_FALLBACK_SAMPLER_DESCRIPTORS[canonical]);
        if (!sampler || (typeof sampler !== 'object' && typeof sampler !== 'function')) {
          return null;
        }
        processor._defaultFallbackSamplers.set(canonical, sampler);
        processor._fallbackSamplersCreated += 1;
        return sampler;
      } catch (_) {
        return null;
      }
    }

    synthesizeFallbackSamplerEntries(processor, reflectionGroupOrEntries, existingEntries = []) {
      if (
        processor.pipelineCache &&
        typeof processor.pipelineCache.synthesizeFallbackSamplerEntries === 'function'
      ) {
        try {
          return processor.pipelineCache.synthesizeFallbackSamplerEntries(
            reflectionGroupOrEntries,
            existingEntries
          );
        } catch (_) {
          // Fall through to local safe fallback synthesis.
        }
      }

      let layoutEntries = null;
      if (Array.isArray(reflectionGroupOrEntries)) {
        layoutEntries = reflectionGroupOrEntries;
      } else if (reflectionGroupOrEntries && typeof reflectionGroupOrEntries === 'object') {
        if (Array.isArray(reflectionGroupOrEntries.entries)) {
          layoutEntries = reflectionGroupOrEntries.entries;
        } else if (Array.isArray(reflectionGroupOrEntries.bindings)) {
          layoutEntries = reflectionGroupOrEntries.bindings;
        }
      }
      const byBinding = new Map();
      const boundSet = new Set();
      if (existingEntries !== null && existingEntries !== undefined) {
        for (const item of existingEntries) {
          if (!item || typeof item !== 'object') continue;
          if (!Number.isInteger(item.binding) || item.binding < 0) continue;
          if (item.resource !== undefined && item.resource !== null) {
            byBinding.set(item.binding, { ...item });
            boundSet.add(item.binding);
          }
        }
      }
      const synthesized = [];
      if (layoutEntries) {
        for (let i = 0; i < layoutEntries.length; i += 1) {
          const entry = layoutEntries[i];
          if (
            !entry ||
            typeof entry !== 'object' ||
            !entry.sampler ||
            typeof entry.sampler !== 'object' ||
            !Number.isInteger(entry.binding) ||
            entry.binding < 0 ||
            boundSet.has(entry.binding)
          ) {
            continue;
          }
          const samplerKind = normalizeFallbackSamplerKind(entry.sampler.type);
          const sampler = processor.getOrCreateDefaultSampler(samplerKind);
          if (!sampler) {
            continue;
          }
          byBinding.set(entry.binding, { binding: entry.binding, resource: sampler });
          boundSet.add(entry.binding);
          synthesized.push({
            binding: entry.binding,
            kind: samplerKind,
            resource: sampler,
          });
          processor._fallbackSamplerBindingsSynthesized += 1;
        }
      }
      const entries = Array.from(byBinding.values()).sort((a, b) => a.binding - b.binding);
      return {
        entries,
        synthesized,
        synthesizedCount: synthesized.length,
      };
    }

    getBindGroupLayoutEntriesForSynthesis(
      processor,
      pipelineId,
      groupIndex,
      pipeMeta,
      renderStateExt
    ) {
      const reflectedRender = processor._pipelineReflectionGroups.get(pipelineId);
      if (reflectedRender && reflectedRender[groupIndex]) {
        return reflectedRender[groupIndex];
      }
      const reflectedCompute = processor._computePipelineReflectionGroups.get(pipelineId);
      if (reflectedCompute && reflectedCompute[groupIndex]) {
        return reflectedCompute[groupIndex];
      }
      if (renderStateExt && renderStateExt.bindGroupLayouts) {
        const bglRec = renderStateExt.bindGroupLayouts.get(pipelineId);
        if (bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length > 0) {
          return bglRec.entries;
        }
      }
      if (
        pipeMeta &&
        pipeMeta.fallbackProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B &&
        groupIndex === 0
      ) {
        return FALLBACK_SYNTH_SAMPLER_BINDING_1;
      }
      if (
        pipeMeta &&
        pipeMeta.fallbackProfile === FALLBACK_PROFILE.SPLASH_RECT_24B &&
        groupIndex === 0
      ) {
        return FALLBACK_SYNTH_SAMPLER_BINDING_2;
      }
      return null;
    }

    /**
     * Release all GPU-bound fallback pipelines, shader modules, bind groups, and samplers on
     * device loss or processor reset.
     */
    reset(processor) {
      if (processor && typeof processor === 'object') {
        if (processor._specializedFallbackPipelines instanceof Map) {
          processor._specializedFallbackPipelines.clear();
        }
        if (processor._specializedFallbackBindGroups instanceof Map) {
          processor._specializedFallbackBindGroups.clear();
        }
        if (processor._specializedFallbackShaderModules instanceof Map) {
          processor._specializedFallbackShaderModules.clear();
        }
        if (processor._defaultFallbackSamplers instanceof Map) {
          processor._defaultFallbackSamplers.clear();
        }
        processor._explicitFallbackDrawContext = null;
        processor._pendingCommandStreamShaderProfiles = null;
        processor._pendingCommandStreamScanned = false;
        if (processor._presentState && typeof processor._presentState === 'object') {
          processor._presentState.specializedActiveKey = null;
        }
      }
    }

    onDeviceLost(processor) {
      this.reset(processor);
      clearCaches();
      if (
        processor &&
        processor.shaderFallbackRouter &&
        typeof processor.shaderFallbackRouter.onDeviceLost === 'function'
      ) {
        processor.shaderFallbackRouter.onDeviceLost();
      }
    }

    destroy(processor) {
      this.reset(processor);
      clearCaches();
    }
  }

  function createWgpuFallbackShaders(options) {
    return new WgpuFallbackShaders(options);
  }

  const api = {
    WgpuFallbackShaders,
    createWgpuFallbackShaders,
    WGSL_GROUP0_RE,
    FALLBACK_PROFILE,
    FALLBACK_PROFILE_ALIASES,
    TEXTURED_QUAD_24B_STRIDE,
    FALLBACK_VERTEX_LAYOUT_24B,
    FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B,
    FALLBACK_VERTEX_BUFFERS_24B,
    FALLBACK_VERTEX_BUFFERS_SPLASH_RECT_24B,
    FALLBACK_SYNTH_SAMPLER_BINDING_1,
    FALLBACK_SYNTH_SAMPLER_BINDING_2,
    COMPACT_WGSL_THRESHOLD_CHARS,
    COMPACT_WGSL_GROUP0_VAR_RE,
    COMPACT_WGSL_STAGE_ENTRY_RE,
    FNV1A_64_OFFSET_BASIS,
    FNV1A_64_PRIME,
    U64_MASK,
    MAX_SPECIALIZED_FALLBACK_PIPELINES,
    MAX_SPECIALIZED_FALLBACK_BIND_GROUPS,
    MAX_SPECIALIZED_FALLBACK_SHADER_MODULES,
    INLINE_RT_BVH_PRELUDE_VERSION,
    INLINE_RT_BVH_PRELUDE_WGSL,
    RT_BVH_HELPER_CALL_RE,
    RT_BVH_HELPER_DEF_RE,
    INLINE_RT_BVH_PRELUDE_API,
    MAX_RT_BVH_PRELUDE_IMPORT_ATTEMPTS,
    DEFAULT_FALLBACK_SAMPLER_DESCRIPTORS,
    VALID_MISSING_SHADER_REASONS,
    DEFAULT_MISSING_SUMMARY_LIMIT,
    wgslDeclaresGroup0,
    stripWgslCommentsCompact,
    compactWgslForMetadata,
    fnv1a64Hex,
    extractWgslEntryPoint,
    stageCodeToName,
    normalizeFallbackProfileName,
    iterateDrawCollectionValues,
    hasAnyTruthyResource,
    inspectBindGroupCollection,
    hasVertexStrideInState,
    selectFallbackShaderProfile,
    normalizeFallbackRouterResult,
    callFallbackRouterResolve,
    isRtWgslWhitespaceCode,
    skipRtWgslCommentAt,
    skipRtWgslLeadingTrivia,
    matchRtWgslDirectiveKeyword,
    findRtWgslGlobalDirectivesEnd,
    stripRtWgslComments,
    needsRtBvhPreludeInline,
    applyRtBvhPreludeInline,
    resolveRtBvhPreludeApiSync,
    ensureRtBvhPreludeLoaded,
    applyRtBvhPreludeIfNeeded,
    normalizeFallbackSamplerKind,
    sanitizeMissingShaderReason,
    sanitizeTelemetryStage,
    sanitizeMissingShaderRecord,
    sanitizeMissingShaderSummary,
    resolveFallbackSamplerTelemetry,
    clearCaches,
    reset: clearCaches,
    getCacheStats,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuFallbackShaders = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
