// Cohesive zero-alloc RemapFastIndex (groups 0-3 + dynamic offsets), O(1) resource mutation
// epoch helpers, second-chance clock LRU helpers for remappedBindGroups, and packed-key
// PresentX fast lookup (#2419).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupRemapFastIndex) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

(function (globalScope) {
  'use strict';

  const MAX_FAST_GROUPS = 4;
  const MAX_FAST_DYN_SLOTS = 12;
  const MAX_DYN_ENTRIES_PER_BUCKET = 32;
  const MAX_PRESENTX_ENTRIES_PER_PLANE = 16;

  // Reusable scratch typed arrays for zero-alloc dynamic-offset key extraction on cache hits
  // and miss-time cache-key parsing. Safe because JS worker execution is single-threaded and
  // scratch contents are consumed synchronously before any re-entrant call.
  const _scratchDynBindings = new Int32Array(MAX_FAST_DYN_SLOTS);
  const _scratchDynOffsets = new Uint32Array(MAX_FAST_DYN_SLOTS);
  const _parseDynBindings = new Int32Array(MAX_FAST_DYN_SLOTS);
  const _parseDynOffsets = new Uint32Array(MAX_FAST_DYN_SLOTS);

  // ---- 1. O(1) Resource Mutation Epoch helpers ----

  function bumpResourceMutationEpoch(processor) {
    if (!processor || typeof processor !== 'object') return 0;
    const next = ((processor._resourceMutationEpoch | 0) + 1) >>> 0;
    processor._resourceMutationEpoch = next;
    return next;
  }

  function bumpResourceMutationEpochIfPresent(processor) {
    if (
      !processor ||
      typeof processor !== 'object' ||
      (typeof processor._resourceMutationEpoch !== 'number' &&
        processor._resourceMutationEpochTracked !== true)
    ) {
      return 0;
    }
    const next = ((processor._resourceMutationEpoch | 0) + 1) >>> 0;
    processor._resourceMutationEpoch = next;
    return next;
  }

  function getResourceMutationEpoch(processor) {
    return processor && typeof processor._resourceMutationEpoch === 'number'
      ? processor._resourceMutationEpoch
      : 0;
  }

  function isResourceMutationEpochTracked(processor) {
    return Boolean(
      processor &&
        processor._resourceMutationEpochTracked === true &&
        typeof processor._resourceMutationEpoch === 'number'
    );
  }

  function isVerifiedAtCurrentEpoch(target, handler, liveGen) {
    if (!target || !handler) return false;
    const proc = handler.processor;
    if (
      !proc ||
      proc._resourceMutationEpochTracked !== true ||
      typeof proc._resourceMutationEpoch !== 'number'
    ) {
      return false;
    }
    const dummyEpoch = handler._dummyMutationEpoch | 0;
    return (
      target._verifiedEpoch === proc._resourceMutationEpoch &&
      target._verifiedDevice === (handler.device || null) &&
      target._verifiedDeviceGen === liveGen &&
      target._verifiedDummyEpoch === dummyEpoch
    );
  }

  function stampVerifiedEpoch(target, handler, liveGen) {
    if (!target || !handler) return;
    const proc = handler.processor;
    if (
      !proc ||
      proc._resourceMutationEpochTracked !== true ||
      typeof proc._resourceMutationEpoch !== 'number'
    ) {
      return;
    }
    target._verifiedEpoch = proc._resourceMutationEpoch;
    target._verifiedDevice = handler.device || null;
    target._verifiedDeviceGen = liveGen;
    target._verifiedDummyEpoch = handler._dummyMutationEpoch | 0;
  }

  function clearVerifiedEpoch(target) {
    if (!target || typeof target !== 'object') return;
    target._verifiedEpoch = -1;
  }

  // ---- 2. Zero-alloc dynamic-offset extraction & hashing ----

  function hashDynPairs(bindings, offsets, count) {
    let h = -2128831035 | 0;
    h = Math.imul((h ^ count) | 0, 0x01000193) | 0;
    for (let i = 0; i < count; i += 1) {
      h = Math.imul((h ^ (bindings[i] | 0)) | 0, 0x01000193) | 0;
      h = Math.imul((h ^ (offsets[i] | 0)) | 0, 0x01000193) | 0;
    }
    return h;
  }

  // Extracts matched (binding, normalizedOffset) pairs into caller-provided typed arrays with
  // zero allocations.
  // Returns:
  //   0               -> all matched offsets are 0 (shares plain zero-dyn-offset slot)
  //   1..outBindings.length -> count of matched dynamic-offset entries (at least one > 0)
  //  -1               -> more than outBindings.length dynamic slots (fall back to string dynKey)
  function extractMatchedDynamicOffsets(available, dynamicOffsets, outBindings, outOffsets) {
    if (
      !available ||
      available.length === 0 ||
      dynamicOffsets === null ||
      dynamicOffsets === undefined ||
      !(Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets)) ||
      dynamicOffsets.length === 0
    ) {
      return 0;
    }
    const dynLen = dynamicOffsets.length;
    let hasAnyNonZeroDyn = false;
    for (let i = 0; i < dynLen; i += 1) {
      const v = Number(dynamicOffsets[i]);
      if (Number.isFinite(v) && v > 0) {
        hasAnyNonZeroDyn = true;
        break;
      }
    }
    if (!hasAnyNonZeroDyn) return 0;

    const cap = outBindings.length;
    let count = 0;
    let anyMatchedNonZero = false;
    for (let i = 0; i < available.length; i += 1) {
      const r = available[i];
      if (!r || !r.hasDynamicOffset || r.isDummy) continue;
      let v = 0;
      const dIdx = r.dynamicOffsetIndex;
      if (Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynLen) {
        const rawV = Number(dynamicOffsets[dIdx]);
        v = Number.isFinite(rawV) && rawV > 0 ? Math.floor(rawV) >>> 0 : 0;
      }
      if (v > 0) anyMatchedNonZero = true;
      if (count >= cap) {
        if (anyMatchedNonZero) return -1;
        // Keep scanning to see if any later binding is non-zero.
        count += 1;
        continue;
      }
      outBindings[count] = r.binding | 0;
      outOffsets[count] = v >>> 0;
      count += 1;
    }
    if (!anyMatchedNonZero) return 0;
    return count <= cap ? count : -1;
  }

  function buildDynKeyFromBuffers(bindings, offsets, count) {
    if (count <= 0) return '';
    let keyStr = `${bindings[0]}=${offsets[0]}`;
    for (let i = 1; i < count; i += 1) {
      keyStr = `${keyStr},${bindings[i]}=${offsets[i]}`;
    }
    return keyStr;
  }

  function buildDynKeyFallback(available, dynamicOffsets) {
    if (!available || !dynamicOffsets || dynamicOffsets.length === 0) return '';
    const dynLen = dynamicOffsets.length;
    let anyMatchedNonZero = false;
    let keyStr = '';
    for (let i = 0; i < available.length; i += 1) {
      const r = available[i];
      if (!r || !r.hasDynamicOffset || r.isDummy) continue;
      let v = 0;
      const dIdx = r.dynamicOffsetIndex;
      if (Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynLen) {
        const rawV = Number(dynamicOffsets[dIdx]);
        v = Number.isFinite(rawV) && rawV > 0 ? Math.floor(rawV) >>> 0 : 0;
      }
      if (v > 0) anyMatchedNonZero = true;
      keyStr = keyStr.length > 0 ? `${keyStr},${r.binding}=${v}` : `${r.binding}=${v}`;
    }
    return anyMatchedNonZero ? keyStr : '';
  }

  function dynEntryMatches(entry, hash, bindings, offsets, count) {
    if (entry.dynHash !== hash || entry.dynCount !== count) return false;
    const eb = entry.dynBindings;
    const eo = entry.dynOffsets;
    for (let i = 0; i < count; i += 1) {
      if (eb[i] !== (bindings[i] | 0) || eo[i] !== (offsets[i] >>> 0)) {
        return false;
      }
    }
    return true;
  }

  // ---- 3. RemapFastIndex for groups 0-3 + dynamic offsets ----

  class RemapFastIndex {
    constructor() {
      // Preserve public `.render` and `.compute` Maps (group 0, 0 dyn offsets) for existing
      // callers and tests that inspect `fastIdx.compute.size` / `fastIdx.render.size`.
      this.render = new Map();
      this.compute = new Map();
      this.renderGroups = [this.render, new Map(), new Map(), new Map()];
      this.computeGroups = [this.compute, new Map(), new Map(), new Map()];
      this.renderDynGroups = [new Map(), new Map(), new Map(), new Map()];
      this.computeDynGroups = [new Map(), new Map(), new Map(), new Map()];
      this._byCacheKey = new Map();
    }

    get(isCompute, pipelineId, bindGroupId) {
      const outer = isCompute ? this.compute : this.render;
      const inner = outer.get(pipelineId);
      return inner !== undefined ? inner.get(bindGroupId) : undefined;
    }

    getGroup(isCompute, groupIndex, pipelineId, bindGroupId) {
      if (groupIndex < 0 || groupIndex >= MAX_FAST_GROUPS) return undefined;
      const outer = (isCompute ? this.computeGroups : this.renderGroups)[groupIndex];
      const inner = outer.get(pipelineId);
      return inner !== undefined ? inner.get(bindGroupId) : undefined;
    }

    getDyn(isCompute, groupIndex, pipelineId, bindGroupId, dynBindings, dynOffsets, dynCount) {
      if (
        groupIndex < 0 ||
        groupIndex >= MAX_FAST_GROUPS ||
        dynCount <= 0 ||
        dynCount > MAX_FAST_DYN_SLOTS
      ) {
        return undefined;
      }
      const outer = (isCompute ? this.computeDynGroups : this.renderDynGroups)[groupIndex];
      const inner = outer.get(pipelineId);
      if (inner === undefined) return undefined;
      const bucket = inner.get(bindGroupId);
      if (bucket === undefined) return undefined;
      const hash = hashDynPairs(dynBindings, dynOffsets, dynCount);
      const entries = bucket.entries;
      const hashes = bucket.hashes;
      for (let i = 0; i < entries.length; i += 1) {
        if (hashes[i] !== hash) continue;
        const entry = entries[i];
        if (dynEntryMatches(entry, hash, dynBindings, dynOffsets, dynCount)) {
          return entry;
        }
      }
      return undefined;
    }

    set(isCompute, pipelineId, bindGroupId, value, cacheKey) {
      return this.setGroup(isCompute, 0, pipelineId, bindGroupId, value, cacheKey);
    }

    setGroup(isCompute, groupIndex, pipelineId, bindGroupId, value, cacheKey) {
      if (groupIndex < 0 || groupIndex >= MAX_FAST_GROUPS) return null;
      const outer = (isCompute ? this.computeGroups : this.renderGroups)[groupIndex];
      let inner = outer.get(pipelineId);
      if (inner === undefined) {
        inner = new Map();
        outer.set(pipelineId, inner);
      }
      const existing = inner.get(bindGroupId);
      if (existing !== undefined) {
        if (existing.cacheKey && existing.cacheKey !== cacheKey) {
          this._byCacheKey.delete(existing.cacheKey);
        }
        existing.value = value;
        existing.cacheKey = cacheKey;
        existing.ref = false;
        if (typeof cacheKey === 'string' && cacheKey.length > 0) {
          const prevOwner = this._byCacheKey.get(cacheKey);
          if (prevOwner !== undefined && prevOwner !== existing) {
            this.deleteByCacheKey(cacheKey);
          }
          this._byCacheKey.set(cacheKey, existing);
        }
        return existing;
      }
      if (typeof cacheKey === 'string' && cacheKey.length > 0 && this._byCacheKey.has(cacheKey)) {
        this.deleteByCacheKey(cacheKey);
      }
      const entry = {
        value,
        cacheKey,
        ref: false,
        isCompute: Boolean(isCompute),
        groupIndex,
        pipelineId,
        bindGroupId,
        isDyn: false,
        dynHash: 0,
        dynCount: 0,
        dynBindings: null,
        dynOffsets: null,
      };
      inner.set(bindGroupId, entry);
      if (typeof cacheKey === 'string' && cacheKey.length > 0) {
        this._byCacheKey.set(cacheKey, entry);
      }
      return entry;
    }

    setDyn(
      isCompute,
      groupIndex,
      pipelineId,
      bindGroupId,
      dynBindings,
      dynOffsets,
      dynCount,
      value,
      cacheKey
    ) {
      if (
        groupIndex < 0 ||
        groupIndex >= MAX_FAST_GROUPS ||
        dynCount <= 0 ||
        dynCount > MAX_FAST_DYN_SLOTS
      ) {
        return null;
      }
      const hash = hashDynPairs(dynBindings, dynOffsets, dynCount);
      const outer = (isCompute ? this.computeDynGroups : this.renderDynGroups)[groupIndex];
      let inner = outer.get(pipelineId);
      if (inner === undefined) {
        inner = new Map();
        outer.set(pipelineId, inner);
      }
      let bucket = inner.get(bindGroupId);
      if (bucket === undefined) {
        // hashes[i] mirrors entries[i].dynHash so getDyn compares packed ints, not entry objects.
        bucket = { entries: [], hashes: new Int32Array(MAX_DYN_ENTRIES_PER_BUCKET), evictCursor: 0 };
        inner.set(bindGroupId, bucket);
      }
      const entries = bucket.entries;
      for (let i = 0; i < entries.length; i += 1) {
        if (bucket.hashes[i] !== hash) continue;
        const existing = entries[i];
        if (dynEntryMatches(existing, hash, dynBindings, dynOffsets, dynCount)) {
          if (existing.cacheKey && existing.cacheKey !== cacheKey) {
            this._byCacheKey.delete(existing.cacheKey);
          }
          existing.value = value;
          existing.cacheKey = cacheKey;
          existing.ref = false;
          if (typeof cacheKey === 'string' && cacheKey.length > 0) {
            const prevOwner = this._byCacheKey.get(cacheKey);
            if (prevOwner !== undefined && prevOwner !== existing) {
              this.deleteByCacheKey(cacheKey);
            }
            this._byCacheKey.set(cacheKey, existing);
          }
          return existing;
        }
      }
      if (typeof cacheKey === 'string' && cacheKey.length > 0 && this._byCacheKey.has(cacheKey)) {
        this.deleteByCacheKey(cacheKey);
      }
      const bCopy = new Int32Array(dynCount);
      const oCopy = new Uint32Array(dynCount);
      for (let i = 0; i < dynCount; i += 1) {
        bCopy[i] = dynBindings[i] | 0;
        oCopy[i] = dynOffsets[i] >>> 0;
      }
      const entry = {
        value,
        cacheKey,
        ref: false,
        isCompute: Boolean(isCompute),
        groupIndex,
        pipelineId,
        bindGroupId,
        isDyn: true,
        dynHash: hash,
        dynCount,
        dynBindings: bCopy,
        dynOffsets: oCopy,
      };
      if (entries.length >= MAX_DYN_ENTRIES_PER_BUCKET) {
        const idx = bucket.evictCursor % entries.length;
        bucket.evictCursor = (idx + 1) % entries.length;
        const victim = entries[idx];
        if (victim && victim.cacheKey) {
          this._byCacheKey.delete(victim.cacheKey);
        }
        entries[idx] = entry;
        bucket.hashes[idx] = hash;
      } else {
        bucket.hashes[entries.length] = hash;
        entries.push(entry);
      }
      if (typeof cacheKey === 'string' && cacheKey.length > 0) {
        this._byCacheKey.set(cacheKey, entry);
      }
      return entry;
    }

    delete(isCompute, pipelineId, bindGroupId) {
      return this.deleteGroup(isCompute, 0, pipelineId, bindGroupId);
    }

    deleteGroup(isCompute, groupIndex, pipelineId, bindGroupId) {
      if (groupIndex < 0 || groupIndex >= MAX_FAST_GROUPS) return false;
      const outer = (isCompute ? this.computeGroups : this.renderGroups)[groupIndex];
      const inner = outer.get(pipelineId);
      if (inner === undefined) return false;
      const existing = inner.get(bindGroupId);
      if (existing === undefined) return false;
      if (existing.cacheKey) {
        this._byCacheKey.delete(existing.cacheKey);
      }
      inner.delete(bindGroupId);
      if (inner.size === 0) {
        outer.delete(pipelineId);
      }
      return true;
    }

    deletePipeline(isCompute, pipelineId) {
      const groups = isCompute ? this.computeGroups : this.renderGroups;
      const dynGroups = isCompute ? this.computeDynGroups : this.renderDynGroups;
      let removedAny = false;
      for (let g = 0; g < MAX_FAST_GROUPS; g += 1) {
        const outer = groups[g];
        const inner = outer.get(pipelineId);
        if (inner !== undefined) {
          for (const entry of inner.values()) {
            if (entry && entry.cacheKey) {
              this._byCacheKey.delete(entry.cacheKey);
            }
          }
          outer.delete(pipelineId);
          removedAny = true;
        }
        const dynOuter = dynGroups[g];
        const dynInner = dynOuter.get(pipelineId);
        if (dynInner !== undefined) {
          for (const bucket of dynInner.values()) {
            const entries = bucket.entries;
            for (let i = 0; i < entries.length; i += 1) {
              if (entries[i] && entries[i].cacheKey) {
                this._byCacheKey.delete(entries[i].cacheKey);
              }
            }
          }
          dynOuter.delete(pipelineId);
          removedAny = true;
        }
      }
      return removedAny;
    }

    deleteByCacheKey(cacheKey) {
      if (typeof cacheKey !== 'string' || cacheKey.length < 5) return false;
      const entry = this._byCacheKey.get(cacheKey);
      if (entry === undefined) return false;
      this._byCacheKey.delete(cacheKey);
      if (!entry.isDyn) {
        const outer = (entry.isCompute ? this.computeGroups : this.renderGroups)[entry.groupIndex];
        const inner = outer.get(entry.pipelineId);
        if (inner !== undefined && inner.get(entry.bindGroupId) === entry) {
          inner.delete(entry.bindGroupId);
          if (inner.size === 0) {
            outer.delete(entry.pipelineId);
          }
        }
        return true;
      }
      const dynOuter = (entry.isCompute ? this.computeDynGroups : this.renderDynGroups)[
        entry.groupIndex
      ];
      const dynInner = dynOuter.get(entry.pipelineId);
      if (dynInner !== undefined) {
        const bucket = dynInner.get(entry.bindGroupId);
        if (bucket !== undefined) {
          const entries = bucket.entries;
          for (let i = 0; i < entries.length; i += 1) {
            if (entries[i] === entry) {
              const last = entries.length - 1;
              if (i !== last) {
                entries[i] = entries[last];
                bucket.hashes[i] = bucket.hashes[last];
              }
              entries.length = last;
              break;
            }
          }
          if (entries.length === 0) {
            dynInner.delete(entry.bindGroupId);
            if (dynInner.size === 0) {
              dynOuter.delete(entry.pipelineId);
            }
          }
        }
      }
      return true;
    }

    clearRefByCacheKey(cacheKey) {
      const entry = this._byCacheKey.get(cacheKey);
      if (entry !== undefined) {
        entry.ref = false;
      }
    }

    setRefByCacheKey(cacheKey) {
      const entry = this._byCacheKey.get(cacheKey);
      if (entry !== undefined) {
        entry.ref = true;
      }
    }

    get totalSize() {
      return this._byCacheKey.size;
    }

    clear() {
      for (let g = 0; g < MAX_FAST_GROUPS; g += 1) {
        this.renderGroups[g].clear();
        this.computeGroups[g].clear();
        this.renderDynGroups[g].clear();
        this.computeDynGroups[g].clear();
      }
      this._byCacheKey.clear();
    }

    onDeviceLost() {
      this.clear();
    }

    destroy() {
      this.clear();
    }
  }

  // Parses non-negative integer digits from str[start..end) without allocating substrings.
  // Returns -1 if empty or contains any non-ASCII-digit character.
  function parseUintSlice(str, start, end) {
    if (start >= end) return -1;
    let val = 0;
    for (let i = start; i < end; i += 1) {
      const c = str.charCodeAt(i) - 48;
      if (c < 0 || c > 9) return -1;
      val = val * 10 + c;
      if (val > 0x1fffffffffffff) return -1;
    }
    return val;
  }

  // Miss-path helper: indexes a cacheKey into RemapFastIndex for groups 0-3 and dynamic offsets
  // (skipping variant ':pv' keys, groups >= 4, and >12 dynamic offset bindings).
  function indexRemappedCacheKey(fastIdx, cacheKey, bindGroup, bindGroupId) {
    if (!fastIdx || typeof cacheKey !== 'string' || cacheKey.length < 5) return false;
    const c0 = cacheKey.charCodeAt(0);
    if ((c0 !== 114 && c0 !== 99) || cacheKey.charCodeAt(1) !== 58) return false; // 'r:' or 'c:'
    const isCompute = c0 === 99;
    const secondColon = cacheKey.indexOf(':', 2);
    if (secondColon <= 2 || secondColon + 1 >= cacheKey.length) return false;
    const pipelineId = parseUintSlice(cacheKey, 2, secondColon);
    if (pipelineId < 0) return false;

    const atPos = cacheKey.indexOf('@', secondColon + 1);
    const baseEnd = atPos >= 0 ? atPos : cacheKey.length;
    let pos = secondColon + 1;
    let groupIndex = 0;

    // Skip variant pipeline keys (`:pv<id>:`).
    if (pos + 2 < baseEnd && cacheKey.charCodeAt(pos) === 112 && cacheKey.charCodeAt(pos + 1) === 118) {
      return false;
    }

    // Optional `:g<0..3>:` group segment.
    if (pos < baseEnd && cacheKey.charCodeAt(pos) === 103) {
      const groupColon = cacheKey.indexOf(':', pos + 1);
      if (groupColon <= pos + 1 || groupColon >= baseEnd) return false;
      groupIndex = parseUintSlice(cacheKey, pos + 1, groupColon);
      if (groupIndex < 0 || groupIndex >= MAX_FAST_GROUPS) return false;
      pos = groupColon + 1;
    }

    const parsedBgId = parseUintSlice(cacheKey, pos, baseEnd);
    if (parsedBgId < 0) return false;
    const effectiveBgId =
      typeof bindGroupId === 'number' && Number.isFinite(bindGroupId) ? bindGroupId : parsedBgId;

    if (atPos < 0) {
      if (groupIndex === 0) {
        fastIdx.set(isCompute, pipelineId, effectiveBgId, bindGroup, cacheKey);
        return true;
      }
      if (typeof fastIdx.setGroup === 'function') {
        fastIdx.setGroup(isCompute, groupIndex, pipelineId, effectiveBgId, bindGroup, cacheKey);
        return true;
      }
      return false;
    }

    if (typeof fastIdx.setDyn !== 'function') return false;
    let dynPos = atPos + 1;
    if (dynPos >= cacheKey.length) return false;
    let dynCount = 0;
    while (dynPos < cacheKey.length) {
      if (dynCount >= MAX_FAST_DYN_SLOTS) return false;
      const eqPos = cacheKey.indexOf('=', dynPos);
      if (eqPos <= dynPos) return false;
      const commaPos = cacheKey.indexOf(',', eqPos + 1);
      const valEnd = commaPos >= 0 ? commaPos : cacheKey.length;
      const bNum = parseUintSlice(cacheKey, dynPos, eqPos);
      const oNum = parseUintSlice(cacheKey, eqPos + 1, valEnd);
      if (bNum < 0 || oNum < 0 || oNum > 0xffffffff) return false;
      _parseDynBindings[dynCount] = bNum | 0;
      _parseDynOffsets[dynCount] = oNum >>> 0;
      dynCount += 1;
      if (commaPos < 0) break;
      dynPos = commaPos + 1;
      if (dynPos >= cacheKey.length) return false;
    }
    if (dynCount === 0) return false;
    fastIdx.setDyn(
      isCompute,
      groupIndex,
      pipelineId,
      effectiveBgId,
      _parseDynBindings,
      _parseDynOffsets,
      dynCount,
      bindGroup,
      cacheKey
    );
    return true;
  }

  // ---- 4. Second-chance clock LRU helpers for handler.remappedBindGroups ----

  function touchRemappedBgClockRef(handler, cacheKey, fastEntry = null) {
    if (!handler || !cacheKey) return;
    if (fastEntry !== null && fastEntry !== undefined) {
      if (fastEntry.ref === true) return;
      fastEntry.ref = true;
    } else if (
      handler._remapFastIndex &&
      typeof handler._remapFastIndex.setRefByCacheKey === 'function'
    ) {
      handler._remapFastIndex.setRefByCacheKey(cacheKey);
    }
    let refSet = handler._remappedBgClockRef;
    if (!refSet) {
      refSet = new Set();
      handler._remappedBgClockRef = refSet;
    }
    refSet.add(cacheKey);
    handler._lastRemappedBgKey = cacheKey;
  }

  function deleteRemappedBgClockRef(handler, cacheKey) {
    if (!handler || !handler._remappedBgClockRef) return;
    handler._remappedBgClockRef.delete(cacheKey);
  }

  function clearRemappedBgClockRef(handler) {
    if (!handler || !handler._remappedBgClockRef) return;
    handler._remappedBgClockRef.clear();
  }

  // ---- 5. Packed numeric view key & zero-string PresentX fast lookup ----

  // Uses numeric packTextureViewKey from bind_group_v2_fastpath.js when all view fields fit in
  // the 51-bit packed integer range; falls back to exact string buildTextureViewKey otherwise.
  function packPresentXViewDescKey(desc, packTextureViewKeyFn, buildTextureViewKeyFn) {
    if (!desc || typeof desc !== 'object') return 0;
    const fmt = desc.format || '';
    const dim = desc.dimension || '';
    const aspect = desc.aspect || '';
    const baseMip = desc.baseMipLevel || 0;
    const mipCount = desc.mipLevelCount || 0;
    const baseLayer = desc.baseArrayLayer || 0;
    const layerCount = desc.arrayLayerCount || 0;
    const swizzled = Boolean(desc.swizzle && desc.swizzle !== 'rgba');
    if (!fmt && !dim && !aspect && !baseMip && !mipCount && !baseLayer && !layerCount && !swizzled) {
      return 0;
    }
    if (typeof packTextureViewKeyFn === 'function' && !swizzled) {
      const packed = packTextureViewKeyFn(
        fmt,
        dim,
        aspect,
        baseMip,
        mipCount,
        baseLayer,
        layerCount
      );
      if (packed >= 0) return packed;
    }
    return typeof buildTextureViewKeyFn === 'function' ? buildTextureViewKeyFn(desc) : '';
  }

  function lookupPresentXFast(
    handler,
    planeTextureId,
    texGen,
    viewFormat,
    viewDescKey,
    samplerObj,
    pipelineObj,
    layoutObj,
    textureBinding,
    samplerBinding
  ) {
    if (!handler || !handler.presentxBindGroupCache || handler.presentxBindGroupCache.size === 0) {
      if (handler && handler._presentxFastByPlane && handler._presentxFastByPlane.size > 0) {
        handler._presentxFastByPlane.clear();
      }
      return null;
    }
    const byPlane = handler._presentxFastByPlane;
    if (!byPlane || byPlane.size === 0) return null;
    const list = byPlane.get(planeTextureId);
    if (!list || list.length === 0) return null;
    const cache = handler.presentxBindGroupCache;
    let i = 0;
    while (i < list.length) {
      const e = list[i];
      if (!e || !e.cacheKey || cache.get(e.cacheKey) !== e) {
        const last = list.length - 1;
        if (i !== last) list[i] = list[last];
        list.length = last;
        continue;
      }
      if (
        e.textureGen === texGen &&
        e.viewFormat === viewFormat &&
        e.viewDescKey === viewDescKey &&
        e.sampler === samplerObj &&
        e.pipeline === pipelineObj &&
        e.layout === layoutObj &&
        e.textureBinding === textureBinding &&
        e.samplerBinding === samplerBinding
      ) {
        return e;
      }
      i += 1;
    }
    if (list.length === 0) {
      byPlane.delete(planeTextureId);
    }
    return null;
  }

  function indexPresentXFastEntry(handler, cacheKey, entry) {
    if (!handler || !entry || typeof entry.planeTextureId !== 'number') return;
    entry.cacheKey = cacheKey;
    let byPlane = handler._presentxFastByPlane;
    if (!byPlane) {
      byPlane = new Map();
      handler._presentxFastByPlane = byPlane;
    }
    let list = byPlane.get(entry.planeTextureId);
    if (!list) {
      list = [entry];
      byPlane.set(entry.planeTextureId, list);
      return;
    }
    for (let i = 0; i < list.length; i += 1) {
      if (list[i] === entry || list[i].cacheKey === cacheKey) {
        list[i] = entry;
        return;
      }
    }
    if (list.length >= MAX_PRESENTX_ENTRIES_PER_PLANE) {
      list.shift();
    }
    list.push(entry);
  }

  function removePresentXFastEntry(handler, cacheKey, entry) {
    const byPlane = handler && handler._presentxFastByPlane;
    if (!byPlane || byPlane.size === 0) return;
    if (entry && typeof entry.planeTextureId === 'number') {
      const list = byPlane.get(entry.planeTextureId);
      if (!list) return;
      for (let i = 0; i < list.length; i += 1) {
        if (list[i] === entry || list[i].cacheKey === cacheKey) {
          const last = list.length - 1;
          if (i !== last) list[i] = list[last];
          list.length = last;
          break;
        }
      }
      if (list.length === 0) {
        byPlane.delete(entry.planeTextureId);
      }
    }
  }

  function clearPresentXFastIndex(handler) {
    if (handler && handler._presentxFastByPlane) {
      handler._presentxFastByPlane.clear();
    }
  }

  const exportedApi = Object.freeze({
    MAX_FAST_GROUPS,
    MAX_FAST_DYN_SLOTS,
    MAX_DYN_ENTRIES_PER_BUCKET,
    _scratchDynBindings,
    _scratchDynOffsets,
    bumpResourceMutationEpoch,
    bumpResourceMutationEpochIfPresent,
    getResourceMutationEpoch,
    isResourceMutationEpochTracked,
    isVerifiedAtCurrentEpoch,
    stampVerifiedEpoch,
    clearVerifiedEpoch,
    hashDynPairs,
    extractMatchedDynamicOffsets,
    buildDynKeyFromBuffers,
    buildDynKeyFallback,
    RemapFastIndex,
    indexRemappedCacheKey,
    touchRemappedBgClockRef,
    deleteRemappedBgClockRef,
    clearRemappedBgClockRef,
    packPresentXViewDescKey,
    lookupPresentXFast,
    indexPresentXFastEntry,
    removePresentXFastEntry,
    clearPresentXFastIndex,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupRemapFastIndex = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupRemapFastIndex = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
