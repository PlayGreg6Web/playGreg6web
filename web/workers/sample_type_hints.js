'use strict';

// Browser-native SampleTypeHints recorder (port of Native #2886 / #2889; Refs #663, #2419).
//
// When a pack shader declares a non-depth texture slot as `texture_*<f32>` and the game binds an
// integer texture view (e.g. `rg32uint`, `r32uint`, `rgba8sint`), WebGPU rejects the sample type
// mismatch and the browser runtime substitutes a zero dummy. Recording each `(hash, stage, group,
// binding)` slot once lets `pack-rdna2 --sample-type-hints` re-emit those slots as
// `texture_*<u32|i32>` on the next repack.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6SampleTypeHints) and Node.js CommonJS (module.exports).

(function (globalScope) {
  const SAMPLE_TYPE_HINTS_VERSION = 1;
  const MAX_SAMPLE_TYPE_HINTS = 4096;
  const ZERO_HASH_HEX = '0x0000000000000000';
  const STAGE_NAMES = Object.freeze(['vertex', 'fragment', 'compute']);
  const HEX_1_TO_16_RE = /^(?:wgpk:(?:(?:vertex|fragment|compute):)?)?(?:0[xX])?([0-9a-fA-F]{1,16})$/;

  // Integer sample type of a WebGPU texture format name ('uint' | 'sint'), or null for float,
  // depth, compressed, or invalid formats. Matches Native `integer_sample_type_of`.
  function integerSampleTypeOf(format) {
    if (typeof format !== 'string' || format.length === 0) return null;
    const fmt = format.trim().toLowerCase();
    if (fmt.length === 0 || fmt === 'undefined' || fmt.startsWith('depth')) return null;
    if (fmt === 'stencil8' || fmt.endsWith('uint')) return 'uint';
    if (fmt.endsWith('sint')) return 'sint';
    return null;
  }

  function normalizeFormatName(format) {
    if (typeof format !== 'string' || format.length === 0) return '';
    const fmt = format.trim().toLowerCase();
    return fmt === 'undefined' ? '' : fmt;
  }

  // Normalize stage hash to exact `"0x" + 16 lowercase hex digits` expected by
  // `pack-rdna2 --sample-type-hints` and `tools/merge_sample_type_hints.py`, or null if zero/invalid.
  function normalizeStageHash(raw) {
    if (raw === null || raw === undefined) return null;
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      if (trimmed.length === 0) return null;
      const m = HEX_1_TO_16_RE.exec(trimmed);
      if (!m) return null;
      const hex = m[1].toLowerCase().padStart(16, '0');
      const full = `0x${hex}`;
      return full === ZERO_HASH_HEX ? null : full;
    }
    if (typeof raw === 'bigint') {
      if (raw <= 0n || raw > 0xffffffffffffffffn) return null;
      return `0x${raw.toString(16).padStart(16, '0')}`;
    }
    if (typeof raw === 'number') {
      if (!Number.isSafeInteger(raw) || raw <= 0) return null;
      return `0x${raw.toString(16).padStart(16, '0')}`;
    }
    return null;
  }

  function normalizeStageName(stage) {
    if (stage === 0 || stage === 'vertex' || stage === 'vs') return 'vertex';
    if (stage === 1 || stage === 'fragment' || stage === 'fs' || stage === 'ps') return 'fragment';
    if (stage === 2 || stage === 'compute' || stage === 'cs') return 'compute';
    if (typeof stage === 'string') {
      const lower = stage.trim().toLowerCase();
      if (lower === 'vertex' || lower === 'vs') return 'vertex';
      if (lower === 'fragment' || lower === 'fs' || lower === 'ps') return 'fragment';
      if (lower === 'compute' || lower === 'cs') return 'compute';
    }
    return null;
  }

  function isValidUint32(value) {
    return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 0xffffffff;
  }

  function normalizeShift(value) {
    return isValidUint32(value) ? value : 0;
  }

  class SampleTypeHintsRecorder {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      const rawMax =
        opts && typeof opts.maxHints === 'number' && Number.isFinite(opts.maxHints)
          ? Math.floor(opts.maxHints)
          : MAX_SAMPLE_TYPE_HINTS;
      this.maxHints = rawMax >= 0 ? rawMax : MAX_SAMPLE_TYPE_HINTS;
      this._seen = new Set();
      this._list = [];
    }

    get size() {
      return this._list.length;
    }

    count() {
      return this._list.length;
    }

    // Record a single `(hash, stage, group, binding)` hint. Returns true iff a new hint was added.
    // Deduplicates by `(hash, stage, group, binding)` (first view wins) and bounds at `maxHints`.
    note(hash, stage, group, binding, format, sampleTypeFallback = null) {
      if (this._list.length >= this.maxHints) return false;
      const normHash = normalizeStageHash(hash);
      if (!normHash) return false;
      const normStage = normalizeStageName(stage);
      if (!normStage) return false;
      if (!isValidUint32(group) || !isValidUint32(binding)) return false;

      const normFormat = normalizeFormatName(format);
      let sampleType = normFormat.length > 0 ? integerSampleTypeOf(normFormat) : null;
      if (!sampleType && normFormat.length === 0) {
        if (sampleTypeFallback === 'uint' || sampleTypeFallback === 'sint') {
          sampleType = sampleTypeFallback;
        }
      }
      if (!sampleType) return false;

      const key = `${normHash}|${normStage}|${group}|${binding}`;
      if (this._seen.has(key)) return false;
      this._seen.add(key);
      this._list.push({
        hash: normHash,
        stage: normStage,
        group,
        binding,
        sample_type: sampleType,
        format: normFormat,
      });
      return true;
    }

    // Zero-alloc fast path when `dummies` is null/empty or the recorder is already at `maxHints`.
    // `stageInfo`:
    //   - Compute: `{ isCompute: true, csHash, csGroup0Shift? }` (or `{ stage: 'compute', hash, group0Shift? }`)
    //   - Render:  `{ isCompute: false, vsHash?, fsHash?, vsGroup0Shift?, fsGroup0Shift? }`
    noteFromBindGroup(dummies, groupIndex, stageInfo) {
      if (
        !dummies ||
        dummies.length === 0 ||
        this._list.length >= this.maxHints ||
        !stageInfo ||
        !isValidUint32(groupIndex)
      ) {
        return 0;
      }

      let added = 0;
      const isGroup0 = groupIndex === 0;
      const isCompute = Boolean(
        stageInfo.isCompute || stageInfo.stage === 'compute' || stageInfo.stage === 2
      );

      if (isCompute) {
        const csHash = stageInfo.csHash !== undefined ? stageInfo.csHash : stageInfo.hash;
        if (!csHash) return 0;
        const shift = normalizeShift(
          stageInfo.csGroup0Shift !== undefined ? stageInfo.csGroup0Shift : stageInfo.group0Shift
        );
        for (let i = 0; i < dummies.length; i += 1) {
          const d = dummies[i];
          if (!d || !isValidUint32(d.binding)) continue;
          if (isGroup0 && shift > 0 && d.binding < shift) continue;
          const effBinding = isGroup0 && shift > 0 ? d.binding - shift : d.binding;
          if (this.note(csHash, 'compute', groupIndex, effBinding, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
        return added;
      }

      const vsHash = stageInfo.vsHash || null;
      const fsHash = stageInfo.fsHash || null;
      if (!vsHash && !fsHash) return 0;
      const vsShift = normalizeShift(
        stageInfo.vsGroup0Shift !== undefined ? stageInfo.vsGroup0Shift : stageInfo.group0Shift
      );
      const fsShift = normalizeShift(
        stageInfo.fsGroup0Shift !== undefined ? stageInfo.fsGroup0Shift : stageInfo.group0Shift
      );

      for (let i = 0; i < dummies.length; i += 1) {
        const d = dummies[i];
        if (!d || !isValidUint32(d.binding)) continue;
        if (vsHash && (!isGroup0 || vsShift === 0 || d.binding >= vsShift)) {
          const effVs = isGroup0 && vsShift > 0 ? d.binding - vsShift : d.binding;
          if (this.note(vsHash, 'vertex', groupIndex, effVs, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
        if (fsHash && (!isGroup0 || fsShift === 0 || d.binding >= fsShift)) {
          const effFs = isGroup0 && fsShift > 0 ? d.binding - fsShift : d.binding;
          if (this.note(fsHash, 'fragment', groupIndex, effFs, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
      }
      return added;
    }

    list() {
      return this._list;
    }

    toArray() {
      const len = this._list.length;
      if (len === 0) return [];
      const out = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const h = this._list[i];
        out[i] = {
          hash: h.hash,
          stage: h.stage,
          group: h.group,
          binding: h.binding,
          sample_type: h.sample_type,
          format: h.format,
        };
      }
      return out;
    }

    toDocument() {
      return {
        version: SAMPLE_TYPE_HINTS_VERSION,
        hints: this.toArray(),
      };
    }

    // Matches Native `SampleTypeHints::json()` / `tools/merge_sample_type_hints.py::dumps()`.
    toJson() {
      const len = this._list.length;
      if (len === 0) {
        return '{"version": 1, "hints": []}\n';
      }
      let out = '{"version": 1, "hints": [\n';
      for (let i = 0; i < len; i += 1) {
        const h = this._list[i];
        if (i > 0) out += ',\n';
        out += `  ${JSON.stringify(h)}`;
      }
      out += '\n]}\n';
      return out;
    }

    clear() {
      this._seen.clear();
      this._list.length = 0;
    }
  }

  function createSampleTypeHints(options = null) {
    return new SampleTypeHintsRecorder(options);
  }

  const api = {
    SAMPLE_TYPE_HINTS_VERSION,
    MAX_SAMPLE_TYPE_HINTS,
    STAGE_NAMES,
    integerSampleTypeOf,
    normalizeStageHash,
    normalizeStageName,
    SampleTypeHintsRecorder,
    SampleTypeHints: SampleTypeHintsRecorder,
    createSampleTypeHints,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6SampleTypeHints = api;
  }
  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6SampleTypeHints = api;
  }
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
