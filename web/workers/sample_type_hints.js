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
  // First group-0 binding of a fragment stage in the pack (vertex and compute stages start at 0).
  const FRAGMENT_GROUP0_BASE = 128;
  const MAX_LAYOUT_GROUPS = 4;
  const MAX_HINT_LAYOUTS = 8192;
  const MAX_PIPELINES_PER_LAYOUT = 64;
  const MAX_DUMMIES_PER_LAYOUT = 64;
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
      // bind group layout id -> pipelines using it ({ key, isCompute, csHash, vsHash, fsHash, group })
      // and -> the distinct dummies its bind groups met
      this._layoutUsers = new Map();
      this._layoutDummies = new Map();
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
    // Slots are keyed in pack numbering (#2419): the bind group's binding is the pack's binding, and in
    // a render pipeline's group 0 the fragment stage owns bindings from `fsGroup0Shift` (128 when unset)
    // up, the vertex stage the ones below. Group > 0 holds no pack textures; such a dummy is noted under
    // both render stages (`merge_sample_type_hints.py --reflect` drops the wrong one).
    // `stageInfo`:
    //   - Compute: `{ isCompute: true, csHash }` (or `{ stage: 'compute', hash }`)
    //   - Render:  `{ isCompute: false, vsHash?, fsHash?, fsGroup0Shift? }`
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
      const isCompute = Boolean(
        stageInfo.isCompute || stageInfo.stage === 'compute' || stageInfo.stage === 2
      );

      if (isCompute) {
        const csHash = stageInfo.csHash !== undefined ? stageInfo.csHash : stageInfo.hash;
        if (!csHash) return 0;
        for (let i = 0; i < dummies.length; i += 1) {
          const d = dummies[i];
          if (!d || !isValidUint32(d.binding)) continue;
          if (this.note(csHash, 'compute', groupIndex, d.binding, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
        return added;
      }

      const vsHash = stageInfo.vsHash || null;
      const fsHash = stageInfo.fsHash || null;
      if (!vsHash && !fsHash) return 0;
      const fsBase =
        isValidUint32(stageInfo.fsGroup0Shift) && stageInfo.fsGroup0Shift > 0
          ? stageInfo.fsGroup0Shift
          : FRAGMENT_GROUP0_BASE;

      for (let i = 0; i < dummies.length; i += 1) {
        const d = dummies[i];
        if (!d || !isValidUint32(d.binding)) continue;
        const isFragmentSlot = groupIndex === 0 && d.binding >= fsBase;
        const isVertexSlot = groupIndex === 0 && d.binding < fsBase;
        if (vsHash && !isFragmentSlot) {
          if (this.note(vsHash, 'vertex', groupIndex, d.binding, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
        if (fsHash && !isVertexSlot) {
          if (this.note(fsHash, 'fragment', groupIndex, d.binding, d.format, d.sampleType)) {
            added += 1;
            if (this._list.length >= this.maxHints) break;
          }
        }
      }
      return added;
    }

    // Bind-group-creation path (#2419). A draw whose pipeline is still compiling records nothing in
    // `noteFromBindGroup`, so the dummies are also noted when the bind group is created, under every
    // pipeline whose layout uses that bind group layout. Pipelines register at their create packet;
    // a layout's dummies seen before a pipeline registers are applied when it does.
    notePipelineLayout(groupBglIds, stageInfo) {
      if (!groupBglIds || !stageInfo || this._list.length >= this.maxHints) return 0;
      const isCompute = Boolean(stageInfo.isCompute);
      const csHash = isCompute ? normalizeStageHash(stageInfo.csHash) : null;
      const vsHash = isCompute ? null : normalizeStageHash(stageInfo.vsHash);
      const fsHash = isCompute ? null : normalizeStageHash(stageInfo.fsHash);
      if (!csHash && !vsHash && !fsHash) return 0;
      let added = 0;
      const groups = Math.min(groupBglIds.length, MAX_LAYOUT_GROUPS);
      for (let g = 0; g < groups; g += 1) {
        const bglId = groupBglIds[g];
        if (!isValidUint32(bglId) || bglId === 0) continue;
        let users = this._layoutUsers.get(bglId);
        if (!users) {
          if (this._layoutUsers.size >= MAX_HINT_LAYOUTS) continue;
          users = [];
          this._layoutUsers.set(bglId, users);
        }
        if (users.length >= MAX_PIPELINES_PER_LAYOUT) continue;
        const key = `${g}|${csHash}|${vsHash}|${fsHash}`;
        let known = false;
        for (let i = 0; i < users.length; i += 1) {
          if (users[i].key === key) {
            known = true;
            break;
          }
        }
        if (known) continue;
        const user = { key, isCompute, csHash, vsHash, fsHash, group: g };
        users.push(user);
        const pending = this._layoutDummies.get(bglId);
        if (pending) added += this.noteFromBindGroup(pending, g, user);
      }
      return added;
    }

    noteBindGroupLayout(bglId, dummies) {
      if (!dummies || dummies.length === 0 || !isValidUint32(bglId) || bglId === 0) return 0;
      if (this._list.length >= this.maxHints) return 0;
      let seen = this._layoutDummies.get(bglId) || null;
      let fresh = null;
      for (let i = 0; i < dummies.length; i += 1) {
        const d = dummies[i];
        if (!d || !isValidUint32(d.binding)) continue;
        let dup = false;
        if (seen) {
          for (let j = 0; j < seen.length; j += 1) {
            if (seen[j].binding === d.binding && seen[j].format === d.format) {
              dup = true;
              break;
            }
          }
        }
        if (dup) continue;
        if (!seen) {
          if (this._layoutDummies.size >= MAX_HINT_LAYOUTS) return 0;
          seen = [];
          this._layoutDummies.set(bglId, seen);
        }
        if (seen.length >= MAX_DUMMIES_PER_LAYOUT) break;
        const copy = { binding: d.binding, format: d.format, sampleType: d.sampleType };
        seen.push(copy);
        if (fresh === null) fresh = [];
        fresh.push(copy);
      }
      if (fresh === null) return 0;
      const users = this._layoutUsers.get(bglId);
      if (!users) return 0;
      let added = 0;
      for (let i = 0; i < users.length; i += 1) {
        added += this.noteFromBindGroup(fresh, users[i].group, users[i]);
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
      this._layoutUsers.clear();
      this._layoutDummies.clear();
    }
  }

  function createSampleTypeHints(options = null) {
    return new SampleTypeHintsRecorder(options);
  }

  const api = {
    SAMPLE_TYPE_HINTS_VERSION,
    MAX_SAMPLE_TYPE_HINTS,
    STAGE_NAMES,
    FRAGMENT_GROUP0_BASE,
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
