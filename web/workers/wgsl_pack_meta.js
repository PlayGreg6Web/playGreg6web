'use strict';

// Precomputed WGSL static metadata for pack shaders (#2419). The worker parses every pack shader's
// WGSL in JS before compiling it (`parseWgslStaticReachableBindings` + `compactWgslForMetadata`),
// which was most of its in-game time. `tools/wgsl_pack_meta.cjs write` runs that same JS offline over
// a whole pack and writes `<pack>.wgslmeta.json`; the worker loads it next to the pack and uses a
// record instead of parsing when hash, stage, entry point, length and a sampled content fingerprint
// all match. A missing sidecar, other version or any mismatch falls back to the JS parse.
//
// Worker option `wgslPackMeta` (`?wgslPackMeta=0|1|verify`): on by default; `0` ignores the sidecar;
// `verify` still parses every shader, compares it with the record, and counts mismatches.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6WgslPackMeta) and Node CommonJS.
(function initPlayGta6WgslPackMeta(root) {
  const SCHEMA = 'playgta6-wgsl-static-meta';
  const VERSION = 1;
  // Bump when parseWgslStaticReachableBindings or compactWgslForMetadata output changes, so older
  // sidecars are ignored instead of feeding stale metadata (verify mode reports such drift too).
  const PARSER_VERSION = 1;
  const SIDECAR_SUFFIX = '.wgslmeta.json';
  const STAGE_CODES = Object.freeze({ vertex: 0, fragment: 1, compute: 2 });
  const FP_SAMPLES = 4096;
  const VERIFY_LOG_EVERY = 500;

  /** Length-independent FNV-1a over at most FP_SAMPLES evenly spaced chars (cheap stale-pack check). */
  function contentFingerprint(code) {
    const len = code.length;
    const step = len > FP_SAMPLES ? Math.floor(len / FP_SAMPLES) : 1;
    let h = 0x811c9dc5;
    for (let i = 0; i < len; i += step) {
      h ^= code.charCodeAt(i);
      h = Math.imul(h, 0x01000193);
    }
    return h >>> 0;
  }

  /** Lowercase 16-digit hex without `0x`, or null. Zero-alloc fast path for canonical 16-char hex. */
  function isLowerHexRange(s, start, end) {
    for (let i = start; i < end; i += 1) {
      const c = s.charCodeAt(i);
      if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
    }
    return true;
  }

  function normalizeHashHex(hashHex) {
    if (typeof hashHex !== 'string') return null;
    const len = hashHex.length;
    if (len === 16 && isLowerHexRange(hashHex, 0, 16)) return hashHex;
    if (len === 18 && hashHex.charCodeAt(0) === 48 && hashHex.charCodeAt(1) === 120 && isLowerHexRange(hashHex, 2, 18)) {
      return hashHex.slice(2);
    }
    let s = hashHex.trim().toLowerCase();
    if (s.startsWith('0x')) s = s.slice(2);
    if (s.length === 0 || s.length > 16 || !/^[0-9a-f]+$/.test(s)) return null;
    return s.padStart(16, '0');
  }

  /** Order-preserving plain-JSON form of a parseWgslStaticReachableBindings result. */
  function encodeParsed(parsed) {
    const groups = [];
    for (const [g, list] of parsed.byGroup.entries()) groups.push([g, list]);
    return [groups, parsed.maxReachableGroup, Array.from(parsed.hadDeadDeclsByGroup), parsed.hasFunctions === true];
  }

  /** Inverse of encodeParsed; with a sidecar `bindings` table the lists hold indexes into it. */
  function decodeParsed(enc, bindings = null) {
    const byGroup = new Map();
    for (let i = 0; i < enc[0].length; i += 1) {
      const pair = enc[0][i];
      byGroup.set(pair[0], pair[1].map((b) => ({ ...(bindings === null ? b : bindings[b]) })));
    }
    return {
      byGroup,
      maxReachableGroup: enc[1],
      hadDeadDeclsByGroup: new Set(enc[2]),
      hasFunctions: enc[3] === true,
    };
  }

  /** Canonical string of a parse result (Map/Set order and binding key order included). */
  function serializeParsed(parsed) {
    return JSON.stringify(encodeParsed(parsed));
  }

  class WgslPackMetaIndex {
    constructor(doc) {
      this.bindings = doc.bindings;
      this.parsedTable = doc.parsed;
      this.lines = doc.lines;
      this.stubTable = doc.stubs;
      this.byStage = [new Map(), new Map(), new Map()];
      this.decoded = new Map();
      this.decodedStubs = new Map();
      this._hitScratch = { parsed: null, stub: null };
      for (let i = 0; i < doc.entries.length; i += 1) {
        const rec = doc.entries[i];
        const stageMap = this.byStage[rec[1]];
        if (stageMap !== undefined) stageMap.set(rec[0], rec);
      }
    }

    get size() {
      return this.byStage[0].size + this.byStage[1].size + this.byStage[2].size;
    }

    clear() {
      this.byStage[0].clear();
      this.byStage[1].clear();
      this.byStage[2].clear();
      this.decoded.clear();
      this.decodedStubs.clear();
      this._hitScratch.parsed = null;
      this._hitScratch.stub = null;
    }

    /**
     * Record for a pack shader, or null. `code` is the pack WGSL (entry.code before compaction).
     * Returns a reused scratch object `{ parsed, stub }` (consume synchronously before next lookup)
     * where stub is null for shaders at or under the compaction threshold.
     * Sidecar tables: `bindings` (distinct binding objects), `parsed` (encodeParsed with binding
     * indexes), `lines` (distinct stub lines), `stubs` (line indexes, joined with '\n').
     */
    lookup(hashHex, stageName, entryPoint, code) {
      const hex = normalizeHashHex(hashHex);
      const stageCode = STAGE_CODES[stageName];
      if (hex === null || stageCode === undefined || typeof code !== 'string') return null;
      const rec = this.byStage[stageCode].get(hex);
      if (
        rec === undefined ||
        rec[2] !== (entryPoint || '') ||
        rec[3] !== code.length ||
        rec[4] !== contentFingerprint(code)
      ) {
        return null;
      }
      let parsed = this.decoded.get(rec[5]);
      if (parsed === undefined) {
        parsed = decodeParsed(this.parsedTable[rec[5]], this.bindings);
        this.decoded.set(rec[5], parsed);
      }
      let stub = null;
      const stubIdx = rec[6];
      if (stubIdx >= 0) {
        stub = this.decodedStubs.get(stubIdx);
        if (stub === undefined) {
          const lineIndices = this.stubTable[stubIdx];
          const parts = new Array(lineIndices.length);
          for (let i = 0; i < lineIndices.length; i += 1) parts[i] = this.lines[lineIndices[i]];
          stub = parts.join('\n');
          this.decodedStubs.set(stubIdx, stub);
        }
      }
      const hit = this._hitScratch;
      hit.parsed = parsed;
      hit.stub = stub;
      return hit;
    }
  }

  /** Validates a parsed sidecar document; returns a WgslPackMetaIndex or null. */
  function loadIndex(doc) {
    if (
      !doc ||
      typeof doc !== 'object' ||
      doc.schema !== SCHEMA ||
      doc.version !== VERSION ||
      doc.parserVersion !== PARSER_VERSION ||
      !Array.isArray(doc.entries) ||
      !Array.isArray(doc.bindings) ||
      !Array.isArray(doc.parsed) ||
      !Array.isArray(doc.lines) ||
      !Array.isArray(doc.stubs)
    ) {
      return null;
    }
    return new WgslPackMetaIndex(doc);
  }

  function deriveSidecarUrl(packUrl) {
    if (typeof packUrl !== 'string' || packUrl.trim().length === 0) return null;
    const trimmed = packUrl.trim();
    const cut = trimmed.search(/[?#]/);
    const base = cut >= 0 ? trimmed.slice(0, cut) : trimmed;
    return base.length > 0 ? `${base}${SIDECAR_SUFFIX}${cut >= 0 ? trimmed.slice(cut) : ''}` : null;
  }

  function parseMode(raw) {
    if (raw === false || raw === 0 || raw === '0' || raw === 'off') return 'off';
    if (raw === 'verify' || raw === 2 || raw === '2') return 'verify';
    return 'on';
  }

  function clearForProcessor(processor) {
    if (!processor || typeof processor !== 'object') return;
    processor._wgslPackMetaGen = (processor._wgslPackMetaGen || 0) + 1;
    if (processor._wgslPackMeta && typeof processor._wgslPackMeta.clear === 'function') {
      processor._wgslPackMeta.clear();
    }
    processor._wgslPackMeta = null;
    processor._wgslPackMetaApi = null;
  }

  function installIfEnabled(processor, raw) {
    if (!processor || typeof processor !== 'object') return;
    clearForProcessor(processor);
    processor._wgslPackMetaMode = parseMode(raw);
    processor._wgslPackMetaStats = {
      sidecarRecords: 0,
      hits: 0,
      misses: 0,
      stubHits: 0,
      verifyParsedMismatches: 0,
      verifyStubMismatches: 0,
    };
  }

  /** Best-effort: fetch `<pack>.wgslmeta.json` next to the pack. Never throws. */
  async function loadForPack(processor, packUrl, fetchFn, fetchInit) {
    // Only live workers that ran installIfEnabled (worker init) fetch the sidecar.
    if (
      !processor ||
      processor._destroyed ||
      !processor._wgslPackMetaMode ||
      processor._wgslPackMetaMode === 'off' ||
      typeof fetchFn !== 'function'
    ) {
      return false;
    }
    const url = deriveSidecarUrl(packUrl);
    if (url === null) return false;
    const gen = (processor._wgslPackMetaGen = (processor._wgslPackMetaGen || 0) + 1);
    try {
      const resp = fetchInit !== undefined ? await fetchFn(url, fetchInit) : await fetchFn(url);
      if (processor._destroyed || processor._wgslPackMetaGen !== gen || processor._wgslPackMetaMode === 'off') {
        return false;
      }
      if (!resp || !resp.ok || typeof resp.json !== 'function') return false;
      const doc = await resp.json();
      if (processor._destroyed || processor._wgslPackMetaGen !== gen || processor._wgslPackMetaMode === 'off') {
        return false;
      }
      const index = loadIndex(doc);
      if (index === null) return false;
      processor._wgslPackMeta = index;
      processor._wgslPackMetaApi = api;
      if (processor._wgslPackMetaStats) processor._wgslPackMetaStats.sidecarRecords = index.size;
      return true;
    } catch (_) {
      return false;
    }
  }

  function logVerify(processor, stats) {
    const checked = stats.hits + stats.misses;
    if (checked % VERIFY_LOG_EVERY !== 0) return;
    const line =
      `[wgsl-pack-meta] verify: ${checked} pack shaders, ${stats.hits} with a record, ` +
      `${stats.verifyParsedMismatches} binding mismatches, ${stats.verifyStubMismatches} stub mismatches`;
    if (typeof processor._logDiagnostic === 'function') processor._logDiagnostic('info', line);
    else if (typeof console !== 'undefined') console.log(line);
  }

  /**
   * Worker hook for one pack shader: returns reused `{ parsed, stub }` to use instead of the JS
   * parse, or null (no sidecar, mode off/verify, or no matching record). In verify mode, pass
   * `parseNow` and `compactNow` callbacks; both run and mismatches are counted, and null is returned.
   */
  function resolveForEntry(processor, entry, stageName, parseNow, compactNow) {
    if (!processor || processor._destroyed) return null;
    const index = processor._wgslPackMeta;
    if (!index || entry.source !== 'pack') return null;
    const mode = processor._wgslPackMetaMode;
    if (mode === 'off') return null;
    const stats = processor._wgslPackMetaStats;
    const rec = index.lookup(entry.hashHex, stageName, entry.entryPoint, entry.code);
    if (stats) {
      if (rec) stats.hits += 1;
      else stats.misses += 1;
    }
    if (mode !== 'verify') return rec;
    if (rec && stats) {
      try {
        if (serializeParsed(parseNow()) !== serializeParsed(rec.parsed)) stats.verifyParsedMismatches += 1;
      } catch (_) {
        stats.verifyParsedMismatches += 1;
      }
      if (rec.stub !== null && compactNow() !== rec.stub) stats.verifyStubMismatches += 1;
    }
    if (stats) logVerify(processor, stats);
    return null;
  }

  const api = Object.freeze({
    SCHEMA,
    VERSION,
    PARSER_VERSION,
    SIDECAR_SUFFIX,
    STAGE_CODES,
    contentFingerprint,
    normalizeHashHex,
    encodeParsed,
    decodeParsed,
    serializeParsed,
    loadIndex,
    deriveSidecarUrl,
    parseMode,
    clearForProcessor,
    installIfEnabled,
    loadForPack,
    resolveForEntry,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgslPackMeta = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
