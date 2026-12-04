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
  const MAX_NON_INTEGER_SLOTS = 16384;
  const ZERO_HASH_HEX = '0x0000000000000000';
  const STAGE_NAMES = Object.freeze(['vertex', 'fragment', 'compute']);
  // First group-0 binding of a fragment stage in the pack (vertex and compute stages start at 0).
  const FRAGMENT_GROUP0_BASE = 128;
  const MAX_LAYOUT_GROUPS = 4;
  const MAX_HINT_LAYOUTS = 8192;
  const MAX_PIPELINES_PER_LAYOUT = 512;
  const MAX_DUMMIES_PER_LAYOUT = 64;
  const MAX_NON_INTEGER_PER_LAYOUT = 256;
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
      const rawMaxNonInt =
        opts &&
        typeof opts.maxNonIntegerSlots === 'number' &&
        Number.isFinite(opts.maxNonIntegerSlots)
          ? Math.floor(opts.maxNonIntegerSlots)
          : MAX_NON_INTEGER_SLOTS;
      this.maxNonIntegerSlots = rawMaxNonInt >= 0 ? rawMaxNonInt : MAX_NON_INTEGER_SLOTS;
      this._seen = new Set();
      this._directHintSeen = new Set();
      this._list = [];
      // Slots observed receiving float/unorm/depth/compressed views: demote any recorded uint/sint
      // hint for the same `(hash, stage, group, binding)` and block future re-recording so
      // first-observation-wins cannot poison shared HDR/G-buffer slots.
      // `_directNonIntegerSeen` tracks observations attributed to an exact shader (direct `noteNonInteger`
      // or draw-time `noteNonIntegerFromBindGroup`), whereas `_nonIntegerSeen` also includes speculative
      // shared-BGL observations that block speculative fan-out without poisoning a confirmed integer draw.
      this._nonIntegerSeen = new Set();
      this._directNonIntegerSeen = new Set();
      this._nonIntegerList = [];
      this._demotedCount = 0;
      this._blockedCount = 0;
      this._nonIntegerTruncated = false;
      // bind group layout id -> pipelines using it ({ key, isCompute, csHash, vsHash, fsHash, group, fsGroup0Shift })
      // and -> the distinct dummies / non-integer bindings its bind groups met.
      this._layoutUsers = new Map();
      this._layoutUserKeys = new Map();
      this._layoutDummies = new Map();
      this._layoutNonInteger = new Map();
    }

    get size() {
      return this._list.length;
    }

    count() {
      return this._list.length;
    }

    get nonIntegerCount() {
      return this._nonIntegerList.length;
    }

    _demoteHintKey(key, normHash, normStage, group, binding) {
      this._seen.delete(key);
      this._directHintSeen.delete(key);
      for (let i = 0; i < this._list.length; i += 1) {
        const h = this._list[i];
        if (
          h.hash === normHash &&
          h.stage === normStage &&
          h.group === group &&
          h.binding === binding
        ) {
          this._list.splice(i, 1);
          break;
        }
      }
      this._demotedCount += 1;
    }

    _removeSpeculativeNonIntegerKey(key, normHash, normStage, group, binding) {
      if (!this._nonIntegerSeen.has(key) || this._directNonIntegerSeen.has(key)) return;
      this._nonIntegerSeen.delete(key);
      for (let i = 0; i < this._nonIntegerList.length; i += 1) {
        const s = this._nonIntegerList[i];
        if (
          s.hash === normHash &&
          s.stage === normStage &&
          s.group === group &&
          s.binding === binding
        ) {
          this._nonIntegerList.splice(i, 1);
          break;
        }
      }
    }

    _hasMultipleDistinctShadersOnBgl(bglId, normStage, group, normHash) {
      if (!bglId) return false;
      const users = this._layoutUsers.get(bglId);
      if (!users || users.length <= 1) return false;
      for (let i = 0; i < users.length; i += 1) {
        const u = users[i];
        if (!u || u.group !== group) continue;
        if (normStage === 'compute') {
          if (u.isCompute) {
            if (u.csHash && u.csHash !== normHash) return true;
          } else if (u.vsHash || u.fsHash) {
            return true;
          }
        } else if (normStage === 'vertex') {
          if (!u.isCompute) {
            if (u.vsHash && u.vsHash !== normHash) return true;
          } else if (u.csHash) {
            return true;
          }
        } else if (normStage === 'fragment') {
          if (!u.isCompute) {
            if (u.fsHash && u.fsHash !== normHash) return true;
          } else if (u.csHash) {
            return true;
          }
        }
      }
      return false;
    }

    _noteNonIntegerNormalized(
      normHash,
      normStage,
      group,
      binding,
      format,
      isDirect = true,
      bglId = 0,
      fromPipelineLayout = false
    ) {
      const key = `${normHash}|${normStage}|${group}|${binding}`;
      if (this._directNonIntegerSeen.has(key)) return false;

      const normFormat = normalizeFormatName(format);
      if (normFormat.length > 0 && integerSampleTypeOf(normFormat) !== null) {
        return false;
      }

      if (!isDirect) {
        // Speculative BGL-level non-integer observation must never demote or poison a confirmed
        // direct (draw-time) integer hint when the BGL is shared across multiple pipelines/shaders
        // (or during late pipeline registration).
        if (
          this._directHintSeen.has(key) &&
          (fromPipelineLayout ||
            !bglId ||
            this._hasMultipleDistinctShadersOnBgl(bglId, normStage, group, normHash))
        ) {
          return false;
        }
        if (this._nonIntegerSeen.has(key)) return false;
      }

      let changed = false;
      if (this._seen.has(key)) {
        this._demoteHintKey(key, normHash, normStage, group, binding);
        changed = true;
      }
      if (isDirect && this._directNonIntegerSeen.size < this.maxNonIntegerSlots) {
        this._directNonIntegerSeen.add(key);
      }
      if (!this._nonIntegerSeen.has(key)) {
        if (this._nonIntegerSeen.size < this.maxNonIntegerSlots) {
          this._nonIntegerSeen.add(key);
          this._nonIntegerList.push({
            hash: normHash,
            stage: normStage,
            group,
            binding,
            format: normFormat,
          });
          changed = true;
        } else {
          this._nonIntegerTruncated = true;
        }
      }
      return changed;
    }

    _noteInternal(hash, stage, group, binding, format, sampleTypeFallback, isDirect) {
      if (!isDirect && this._list.length >= this.maxHints) return false;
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
      if (this._directNonIntegerSeen.has(key)) {
        this._blockedCount += 1;
        return false;
      }
      if (!isDirect && this._nonIntegerSeen.has(key)) {
        this._blockedCount += 1;
        return false;
      }
      if (this._seen.has(key)) {
        if (isDirect) {
          this._directHintSeen.add(key);
        }
        return false;
      }
      if (this._list.length >= this.maxHints) return false;
      if (isDirect && this._nonIntegerSeen.has(key)) {
        // Direct draw-time integer observation overrides a speculative shared-BGL non-integer mark.
        this._removeSpeculativeNonIntegerKey(key, normHash, normStage, group, binding);
      }
      this._seen.add(key);
      if (isDirect) {
        this._directHintSeen.add(key);
      }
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

    // Record a single `(hash, stage, group, binding)` hint. Returns true iff a new hint was added.
    // Deduplicates by `(hash, stage, group, binding)` (first integer view wins unless the slot has
    // been directly observed with a non-integer view) and bounds at `maxHints`.
    note(hash, stage, group, binding, format, sampleTypeFallback = null) {
      return this._noteInternal(hash, stage, group, binding, format, sampleTypeFallback, true);
    }

    // Mark `(hash, stage, group, binding)` as having received a non-integer (float/unorm/depth/BC)
    // texture view. Immediately demotes any previously recorded uint/sint hint for that slot and
    // prevents future re-recording. Zero-alloc on steady state once the slot is known.
    noteNonInteger(hash, stage, group, binding, format = '') {
      const normHash = normalizeStageHash(hash);
      if (!normHash) return false;
      const normStage = normalizeStageName(stage);
      if (!normStage) return false;
      if (!isValidUint32(group) || !isValidUint32(binding)) return false;
      return this._noteNonIntegerNormalized(normHash, normStage, group, binding, format, true, 0, false);
    }

    _noteFromBindGroupInternal(dummies, groupIndex, stageInfo, isDirect) {
      if (
        !dummies ||
        dummies.length === 0 ||
        (!isDirect && this._list.length >= this.maxHints) ||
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
          const ok = isDirect
            ? this.note(csHash, 'compute', groupIndex, d.binding, d.format, d.sampleType)
            : this._noteInternal(csHash, 'compute', groupIndex, d.binding, d.format, d.sampleType, false);
          if (ok) {
            added += 1;
            if (!isDirect && this._list.length >= this.maxHints) break;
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
          const ok = isDirect
            ? this.note(vsHash, 'vertex', groupIndex, d.binding, d.format, d.sampleType)
            : this._noteInternal(vsHash, 'vertex', groupIndex, d.binding, d.format, d.sampleType, false);
          if (ok) {
            added += 1;
            if (!isDirect && this._list.length >= this.maxHints) break;
          }
        }
        if (fsHash && !isVertexSlot) {
          const ok = isDirect
            ? this.note(fsHash, 'fragment', groupIndex, d.binding, d.format, d.sampleType)
            : this._noteInternal(fsHash, 'fragment', groupIndex, d.binding, d.format, d.sampleType, false);
          if (ok) {
            added += 1;
            if (!isDirect && this._list.length >= this.maxHints) break;
          }
        }
      }
      return added;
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
      return this._noteFromBindGroupInternal(dummies, groupIndex, stageInfo, true);
    }

    _noteNonIntegerFromBindGroupInternal(
      bindings,
      groupIndex,
      stageInfo,
      isDirect,
      bglId = 0,
      fromPipelineLayout = false
    ) {
      if (!bindings || bindings.length === 0 || !stageInfo || !isValidUint32(groupIndex)) {
        return 0;
      }
      if (this._nonIntegerSeen.size >= this.maxNonIntegerSlots && this._list.length === 0) {
        return 0;
      }

      let noted = 0;
      const isCompute = Boolean(
        stageInfo.isCompute || stageInfo.stage === 'compute' || stageInfo.stage === 2
      );

      if (isCompute) {
        const rawCsHash = stageInfo.csHash !== undefined ? stageInfo.csHash : stageInfo.hash;
        const csHash = normalizeStageHash(rawCsHash);
        if (!csHash) return 0;
        for (let i = 0; i < bindings.length; i += 1) {
          const d = bindings[i];
          if (!d || !isValidUint32(d.binding)) continue;
          if (d.sampleType === 'uint' || d.sampleType === 'sint') continue;
          if (
            this._noteNonIntegerNormalized(
              csHash,
              'compute',
              groupIndex,
              d.binding,
              d.format,
              isDirect,
              bglId,
              fromPipelineLayout
            )
          ) {
            noted += 1;
          }
        }
        return noted;
      }

      const vsHash = stageInfo.vsHash ? normalizeStageHash(stageInfo.vsHash) : null;
      const fsHash = stageInfo.fsHash ? normalizeStageHash(stageInfo.fsHash) : null;
      if (!vsHash && !fsHash) return 0;
      const fsBase =
        isValidUint32(stageInfo.fsGroup0Shift) && stageInfo.fsGroup0Shift > 0
          ? stageInfo.fsGroup0Shift
          : FRAGMENT_GROUP0_BASE;

      for (let i = 0; i < bindings.length; i += 1) {
        const d = bindings[i];
        if (!d || !isValidUint32(d.binding)) continue;
        if (d.sampleType === 'uint' || d.sampleType === 'sint') continue;
        const isFragmentSlot = groupIndex === 0 && d.binding >= fsBase;
        const isVertexSlot = groupIndex === 0 && d.binding < fsBase;
        if (vsHash && !isFragmentSlot) {
          if (
            this._noteNonIntegerNormalized(
              vsHash,
              'vertex',
              groupIndex,
              d.binding,
              d.format,
              isDirect,
              bglId,
              fromPipelineLayout
            )
          ) {
            noted += 1;
          }
        }
        if (fsHash && !isVertexSlot) {
          if (
            this._noteNonIntegerNormalized(
              fsHash,
              'fragment',
              groupIndex,
              d.binding,
              d.format,
              isDirect,
              bglId,
              fromPipelineLayout
            )
          ) {
            noted += 1;
          }
        }
      }
      return noted;
    }

    // Mirror of `noteFromBindGroup` for non-integer texture bindings. Zero-alloc on steady state
    // (already-known keys are skipped without allocating entry objects). Does not bail out when
    // `_list.length >= maxHints` so poisoned hints can still be demoted.
    noteNonIntegerFromBindGroup(bindings, groupIndex, stageInfo) {
      return this._noteNonIntegerFromBindGroupInternal(bindings, groupIndex, stageInfo, true, 0, false);
    }

    // Bind-group-creation path (#2419). A draw whose pipeline is still compiling records nothing in
    // `noteFromBindGroup`, so the dummies are also noted when the bind group is created, under every
    // pipeline whose layout uses that bind group layout. Pipelines register at their create packet;
    // a layout's dummies and non-integer bindings seen before a pipeline registers are applied
    // speculatively when it does (without blocking future direct draw-time integer observations).
    notePipelineLayout(groupBglIds, stageInfo) {
      if (!groupBglIds || !stageInfo) return 0;
      const isCompute = Boolean(stageInfo.isCompute);
      const csHash = isCompute ? normalizeStageHash(stageInfo.csHash) : null;
      const vsHash = isCompute ? null : normalizeStageHash(stageInfo.vsHash);
      const fsHash = isCompute ? null : normalizeStageHash(stageInfo.fsHash);
      if (!csHash && !vsHash && !fsHash) return 0;
      const fsGroup0Shift =
        isValidUint32(stageInfo.fsGroup0Shift) && stageInfo.fsGroup0Shift > 0
          ? stageInfo.fsGroup0Shift
          : 0;
      let added = 0;
      const groups = Math.min(groupBglIds.length, MAX_LAYOUT_GROUPS);
      for (let g = 0; g < groups; g += 1) {
        const bglId = groupBglIds[g];
        if (!isValidUint32(bglId) || bglId === 0) continue;
        let users = this._layoutUsers.get(bglId);
        let userKeys = this._layoutUserKeys.get(bglId);
        if (!users) {
          if (this._layoutUsers.size >= MAX_HINT_LAYOUTS) continue;
          users = [];
          userKeys = new Set();
          this._layoutUsers.set(bglId, users);
          this._layoutUserKeys.set(bglId, userKeys);
        }
        if (users.length >= MAX_PIPELINES_PER_LAYOUT) continue;
        const key = `${g}|${csHash}|${vsHash}|${fsHash}|${fsGroup0Shift}`;
        if (userKeys.has(key)) continue;
        userKeys.add(key);
        const user = { key, isCompute, csHash, vsHash, fsHash, group: g, fsGroup0Shift };
        users.push(user);
        // Apply pending non-integer observations speculatively first so conflicting BGL-level
        // integer dummies are blocked from poisoning unrelated pipelines on the shared BGL,
        // while keeping direct draw-time observations unblocked.
        const pendingNonInt = this._layoutNonInteger.get(bglId);
        if (pendingNonInt) {
          this._noteNonIntegerFromBindGroupInternal(pendingNonInt.list, g, user, false, bglId, true);
        }
        const pending = this._layoutDummies.get(bglId);
        if (pending && this._list.length < this.maxHints) {
          added += this._noteFromBindGroupInternal(pending, g, user, false);
        }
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
        added += this._noteFromBindGroupInternal(fresh, users[i].group, users[i], false);
      }
      return added;
    }

    // Mirror of `noteBindGroupLayout` for non-integer texture bindings on a BGL.
    // Steady-state zero-alloc: bindings already recorded on `bglId` are skipped via O(1) Set check.
    noteBindGroupLayoutNonInteger(bglId, bindings) {
      if (!bindings || bindings.length === 0 || !isValidUint32(bglId) || bglId === 0) return 0;
      let entry = this._layoutNonInteger.get(bglId) || null;
      let fresh = null;
      for (let i = 0; i < bindings.length; i += 1) {
        const d = bindings[i];
        if (!d || !isValidUint32(d.binding)) continue;
        if (entry && entry.bindings.has(d.binding)) continue;
        if (d.sampleType === 'uint' || d.sampleType === 'sint') continue;
        const normFormat = normalizeFormatName(d.format);
        if (normFormat.length > 0 && integerSampleTypeOf(normFormat) !== null) continue;
        if (!entry) {
          if (this._layoutNonInteger.size >= MAX_HINT_LAYOUTS) return 0;
          entry = { bindings: new Set(), list: [] };
          this._layoutNonInteger.set(bglId, entry);
        }
        if (entry.list.length >= MAX_NON_INTEGER_PER_LAYOUT) break;
        entry.bindings.add(d.binding);
        const copy = { binding: d.binding, format: normFormat };
        entry.list.push(copy);
        if (fresh === null) fresh = [];
        fresh.push(copy);
      }
      if (fresh === null) return 0;
      const users = this._layoutUsers.get(bglId);
      if (!users) return 0;
      let noted = 0;
      for (let i = 0; i < users.length; i += 1) {
        noted += this._noteNonIntegerFromBindGroupInternal(
          fresh,
          users[i].group,
          users[i],
          false,
          bglId,
          false
        );
      }
      return noted;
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

    getNonIntegerSlots() {
      const len = this._nonIntegerList.length;
      if (len === 0) return [];
      const out = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const s = this._nonIntegerList[i];
        out[i] = {
          hash: s.hash,
          stage: s.stage,
          group: s.group,
          binding: s.binding,
          format: s.format,
        };
      }
      return out;
    }

    getConflictSummary() {
      return {
        nonIntegerCount: this._nonIntegerList.length,
        demotedCount: this._demotedCount,
        blockedCount: this._blockedCount,
        maxNonIntegerSlots: this.maxNonIntegerSlots,
        truncated: this._nonIntegerTruncated,
      };
    }

    toDocument() {
      const doc = {
        version: SAMPLE_TYPE_HINTS_VERSION,
        hints: this.toArray(),
      };
      if (this._nonIntegerList.length > 0) {
        doc.nonIntegerSlots = this.getNonIntegerSlots();
      }
      return doc;
    }

    toJSON() {
      return {
        version: SAMPLE_TYPE_HINTS_VERSION,
        hints: this.toArray(),
        nonIntegerSlots: this.getNonIntegerSlots(),
      };
    }

    // Matches Native `SampleTypeHints::json()` / `tools/merge_sample_type_hints.py::dumps()`.
    // Includes `"nonIntegerSlots"` when non-integer observations exist so `merge_sample_type_hints.py`
    // can demote stale hints across runs; `pack-rdna2` ignores unknown top-level fields.
    toJson() {
      const len = this._list.length;
      const nonIntLen = this._nonIntegerList.length;
      if (len === 0 && nonIntLen === 0) {
        return '{"version": 1, "hints": []}\n';
      }
      let out = '{"version": 1, "hints": ';
      if (len === 0) {
        out += '[]';
      } else {
        out += '[\n';
        for (let i = 0; i < len; i += 1) {
          const h = this._list[i];
          if (i > 0) out += ',\n';
          out += `  ${JSON.stringify(h)}`;
        }
        out += '\n]';
      }
      if (nonIntLen > 0) {
        out += ', "nonIntegerSlots": [\n';
        for (let i = 0; i < nonIntLen; i += 1) {
          const s = this._nonIntegerList[i];
          if (i > 0) out += ',\n';
          out += `  ${JSON.stringify(s)}`;
        }
        out += '\n]';
      }
      out += '}\n';
      return out;
    }

    clear() {
      this._seen.clear();
      this._directHintSeen.clear();
      this._list.length = 0;
      this._nonIntegerSeen.clear();
      this._directNonIntegerSeen.clear();
      this._nonIntegerList.length = 0;
      this._demotedCount = 0;
      this._blockedCount = 0;
      this._nonIntegerTruncated = false;
      this._layoutUsers.clear();
      this._layoutUserKeys.clear();
      this._layoutDummies.clear();
      this._layoutNonInteger.clear();
    }

    reset() {
      this.clear();
    }
  }

  function resolveFsGroup0Shift(layoutMeta, pMeta, fsMod) {
    if (layoutMeta && typeof layoutMeta.fsGroup0Shift === 'number' && layoutMeta.fsGroup0Shift > 0) {
      return layoutMeta.fsGroup0Shift;
    }
    if (pMeta && typeof pMeta.fsGroup0Shift === 'number' && pMeta.fsGroup0Shift > 0) {
      return pMeta.fsGroup0Shift;
    }
    const s = fsMod ? fsMod.fsGroup0Shift || fsMod.group0Shift || fsMod.group0_binding_shift || 0 : 0;
    return typeof s === 'number' && s > 0 ? s : 0;
  }

  function noteActivePipelineNonInteger(handler, isCompute, pipelineId, groupIndex, nonIntBindings) {
    if (!handler || !nonIntBindings || nonIntBindings.length === 0) return 0;
    const proc = handler.processor || null;
    const hints =
      handler.sampleTypeHints !== undefined
        ? handler.sampleTypeHints
        : proc && proc.sampleTypeHints;
    if (!hints || typeof hints.noteNonIntegerFromBindGroup !== 'function') return 0;
    const shaders = (proc && proc.shaderModules) || null;
    const diagTracker = (proc && proc._diagnosticsTracker) || null;
    const info =
      handler._scratchNonIntStageInfo ||
      (handler._scratchNonIntStageInfo = {
        isCompute: false,
        csHash: null,
        vsHash: null,
        fsHash: null,
        fsGroup0Shift: 0,
      });
    if (isCompute) {
      const cMeta =
        (handler.computePipelineMeta ? handler.computePipelineMeta.get(pipelineId) || null : null) ||
        (proc && proc._computePipelineMeta ? proc._computePipelineMeta.get(pipelineId) || null : null);
      const csShaderId = cMeta ? cMeta.csId || cMeta.csShaderId || 0 : 0;
      const csMod = shaders && csShaderId ? shaders.get(csShaderId) || null : null;
      let csHash =
        (cMeta && cMeta.csHash) ||
        (csMod && (csMod.resolvedHash || csMod.requestedHash || csMod.hashHex)) ||
        null;
      if (!csHash && diagTracker && diagTracker._computePipelines) {
        const diagRec = diagTracker._computePipelines.get(pipelineId) || null;
        if (diagRec && diagRec.csHash) csHash = diagRec.csHash;
      }
      if (!csHash) return 0;
      info.isCompute = true;
      info.csHash = csHash;
      info.vsHash = null;
      info.fsHash = null;
      info.fsGroup0Shift = 0;
    } else {
      const pMeta = proc && proc._pipelineMeta ? proc._pipelineMeta.get(pipelineId) || null : null;
      const vsShaderId = pMeta ? pMeta.vsShaderId || pMeta.vsId || 0 : 0;
      const fsShaderId = pMeta ? pMeta.fsShaderId || pMeta.fsId || 0 : 0;
      const vsMod = shaders && vsShaderId ? shaders.get(vsShaderId) || null : null;
      const fsMod = shaders && fsShaderId ? shaders.get(fsShaderId) || null : null;
      let vsHash =
        (pMeta && pMeta.vsHash) ||
        (vsMod && (vsMod.resolvedHash || vsMod.requestedHash || vsMod.hashHex)) ||
        null;
      let fsHash =
        (pMeta && pMeta.fsHash) ||
        (fsMod && (fsMod.resolvedHash || fsMod.requestedHash || fsMod.hashHex)) ||
        null;
      if (!vsHash && !fsHash && diagTracker && diagTracker._renderPipelines) {
        const diagRec = diagTracker._renderPipelines.get(pipelineId) || null;
        if (diagRec) {
          if (diagRec.vsHash) vsHash = diagRec.vsHash;
          if (diagRec.fsHash) fsHash = diagRec.fsHash;
        }
      }
      if (!vsHash && !fsHash) return 0;
      const layoutMeta =
        pMeta && pMeta.layoutId && handler.pipelineLayoutMeta
          ? handler.pipelineLayoutMeta.get(pMeta.layoutId) || null
          : null;
      info.isCompute = false;
      info.csHash = null;
      info.vsHash = vsHash;
      info.fsHash = fsHash;
      info.fsGroup0Shift = resolveFsGroup0Shift(layoutMeta, pMeta, fsMod);
    }
    return hints.noteNonIntegerFromBindGroup(nonIntBindings, groupIndex, info);
  }

  function createSampleTypeHints(options = null) {
    return new SampleTypeHintsRecorder(options);
  }

  const api = {
    SAMPLE_TYPE_HINTS_VERSION,
    MAX_SAMPLE_TYPE_HINTS,
    MAX_NON_INTEGER_SLOTS,
    MAX_PIPELINES_PER_LAYOUT,
    STAGE_NAMES,
    FRAGMENT_GROUP0_BASE,
    integerSampleTypeOf,
    normalizeStageHash,
    normalizeStageName,
    resolveFsGroup0Shift,
    noteActivePipelineNonInteger,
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
