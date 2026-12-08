'use strict';

// Bounded 2-hit ghost filter & pre-alloc CreateBindGroup2 raw-packet dedup cache (#2419).
// 1. TwoHitGhostFilter: 2-way set-associative zero-alloc Uint32Array tag filter so any
//    repeating bind group is admitted immediately on its 2nd occurrence while one-shot
//    unique bind groups never pollute the BindGroupV2DedupCache LRU.
// 2. BindGroupV2RawDedupCache: fast-hashes (layoutId, count, flags, raw entry words)
//    BEFORE allocating per-entry descriptorResources objects, verifying live resource
//    object identity and syncing with BindGroupV2DedupCache in O(1).
//
// UMD: classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupV2RawDedup) & Node CJS.

(function (globalScope) {
  const DEFAULT_GHOST_SETS = 4096; // 4096 sets x 2 ways = 8192 u32 tags (32 KiB)
  const DEFAULT_RAW_DEDUP_LIMIT = 2048;
  const CREATE_BG2_WORDS_HEADER = 3; // layoutId, count, flags (excludes id at offset 0)
  const CREATE_BG2_WORDS_PER_ENTRY = 12; // 48 bytes / 4
  const LIVENESS_KIND_TEX = 1;
  const LIVENESS_KIND_BUF = 2;
  const LIVENESS_KIND_SMP = 3;

  function mixTag32(h) {
    let x = h | 0;
    x ^= x >>> 16;
    x = Math.imul(x, 0x7feb352d) | 0;
    x ^= x >>> 15;
    x = Math.imul(x, 0x846ca68b) | 0;
    x ^= x >>> 16;
    const u = x >>> 0;
    return u === 0 ? 1 : u;
  }

  function nextPow2(n, fallback) {
    if (!Number.isInteger(n) || n < 2) return fallback;
    let p = 1;
    while (p < n && p < 65536) p <<= 1;
    return p;
  }

  // Zero-alloc 2-way set-associative 2-hit ghost filter backed by a single Uint32Array.
  class TwoHitGhostFilter {
    constructor(numSets = DEFAULT_GHOST_SETS) {
      this._numSets = nextPow2(numSets, DEFAULT_GHOST_SETS);
      this._mask = this._numSets - 1;
      this._slots = new Uint32Array(this._numSets * 2);
      this._toggle = new Uint8Array(this._numSets);
    }

    get capacity() { return this._slots.length; }

    check(hash) {
      const tag = mixTag32(hash);
      const base = (((hash ^ (hash >>> 12)) & this._mask) >>> 0) << 1;
      return this._slots[base] === tag || this._slots[base + 1] === tag;
    }

    record(hash) {
      const tag = mixTag32(hash);
      const set = ((hash ^ (hash >>> 12)) & this._mask) >>> 0;
      const base = set << 1;
      const slots = this._slots;
      if (slots[base] === tag || slots[base + 1] === tag) return;
      if (slots[base] === 0) { slots[base] = tag; return; }
      if (slots[base + 1] === 0) { slots[base + 1] = tag; return; }
      const way = this._toggle[set];
      this._toggle[set] = way ^ 1;
      slots[base + way] = tag;
    }

    clear() {
      this._slots.fill(0);
      this._toggle.fill(0);
    }
  }

  // Zero-alloc FNV-1a hash of CreateBindGroup2 payload excluding id (bytes 4 .. 16 + count*48).
  function hashCreateBindGroup2Raw(view, offset, count) {
    const wordCount = CREATE_BG2_WORDS_HEADER + count * CREATE_BG2_WORDS_PER_ENTRY;
    let h = -2128831035 | 0;
    for (let i = 0, p = offset + 4; i < wordCount; i += 1, p += 4) {
      h = Math.imul((h ^ (view.getUint32(p, true) | 0)) | 0, 0x01000193) | 0;
    }
    return h;
  }

  function matchesRawWords(words, view, offset, wordCount) {
    for (let i = 0, p = offset + 4; i < wordCount; i += 1, p += 4) {
      if (words[i] !== view.getUint32(p, true)) return false;
    }
    return true;
  }

  // Matches bind_group_packet_codec.js::buildBindGroupLivenessPlan for non-dummy entries.
  function buildImmutableLivenessPlan(resources) {
    const checkObjs = [];
    const mapKinds = [];
    const mapIds = [];
    const mapObjs = [];
    for (let i = 0, len = resources.length; i < len; i += 1) {
      const r = resources[i];
      if (!r) continue;
      const br = r.boundResource !== undefined ? r.boundResource : r.resource;
      if (br && typeof br === 'object') {
        checkObjs.push(br);
        if (br.buffer) checkObjs.push(br.buffer);
        if (br.texture) checkObjs.push(br.texture);
      }
      if (typeof r.planeTextureId === 'number' && r.planeTextureId > 0 && Number.isInteger(r.planeTextureId) && r.textureObj) {
        mapKinds.push(LIVENESS_KIND_TEX); mapIds.push(r.planeTextureId); mapObjs.push(r.textureObj);
      } else if (typeof r.bufferId === 'number' && r.bufferId > 0 && Number.isInteger(r.bufferId) && r.bufferObj) {
        mapKinds.push(LIVENESS_KIND_BUF); mapIds.push(r.bufferId); mapObjs.push(r.bufferObj);
      } else if (typeof r.samplerId === 'number' && r.samplerId > 0 && Number.isInteger(r.samplerId) && r.resource) {
        mapKinds.push(LIVENESS_KIND_SMP); mapIds.push(r.samplerId); mapObjs.push(r.resource);
      }
    }
    return {
      resources,
      len: resources.length,
      checkObjs,
      mapKinds: mapKinds.length > 0 ? new Uint8Array(mapKinds) : null,
      mapIds: mapIds.length > 0 ? mapIds : null,
      mapObjs: mapObjs.length > 0 ? mapObjs : null,
    };
  }

  class BindGroupV2RawDedupCache {
    constructor(maxEntries = DEFAULT_RAW_DEDUP_LIMIT) {
      this.maxEntries = Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : DEFAULT_RAW_DEDUP_LIMIT;
      this._entries = new Map();
      this._hashBuckets = new Map();
      this._nextKey = 1;
      this._destroyed = false;
      this.hits = 0;
      this.misses = 0;
      this.evictions = 0;
    }

    get size() { return this._entries.size; }

    getStats() {
      return { size: this._entries.size, maxEntries: this.maxEntries, hits: this.hits, misses: this.misses, evictions: this.evictions };
    }

    _areResourcesLive(handler, rec) {
      const proc = handler && handler.processor;
      if (!proc || !rec.bindGroup || rec.bindGroup.destroyed === true) return false;
      const kinds = rec.resKinds, ids = rec.resIds, objs = rec.resObjs;
      const buffers = proc.buffers, textures = proc.textures, samplers = proc.samplers;
      for (let i = 0, len = kinds.length; i < len; i += 1) {
        const k = kinds[i], rid = ids[i], obj = objs[i];
        if (!obj || obj.destroyed === true) return false;
        if (k === LIVENESS_KIND_BUF) { if (!buffers || buffers.get(rid) !== obj) return false; }
        else if (k === LIVENESS_KIND_TEX) { if (!textures || textures.get(rid) !== obj) return false; }
        else if (k === LIVENESS_KIND_SMP) { if (!samplers || samplers.get(rid) !== obj) return false; }
        else return false;
      }
      const views = rec.viewObjs;
      if (views !== null) {
        for (let i = 0, len = views.length; i < len; i += 1) {
          const v = views[i];
          if (!v || v.destroyed === true || (v.texture && v.texture.destroyed === true)) return false;
        }
      }
      return true;
    }

    lookup(handler, record, view, offset, count, liveDeviceGen, dedupCache) {
      if (this._destroyed || this._entries.size === 0 || count <= 0 || !dedupCache || typeof dedupCache.touchRawHit !== 'function') return null;
      const wordCount = CREATE_BG2_WORDS_HEADER + count * CREATE_BG2_WORDS_PER_ENTRY;
      const bucket = this._hashBuckets.get(hashCreateBindGroup2Raw(view, offset, count));
      if (!bucket) return null;
      const device = handler.device || null, layout = record.layout;
      for (let i = 0; i < bucket.length; i += 1) {
        const rec = bucket[i];
        if (rec.device === device && rec.deviceGen === liveDeviceGen && rec.layoutRecord === record && rec.layout === layout && rec.wordCount === wordCount && matchesRawWords(rec.words, view, offset, wordCount)) {
          if (!this._areResourcesLive(handler, rec) || !dedupCache.touchRawHit(rec.bindGroup, device, liveDeviceGen, layout)) {
            this._deleteEntry(rec.key, rec);
            return null;
          }
          rec.ref = true;
          this.hits += 1;
          return rec;
        }
      }
      return null;
    }

    store(handler, record, view, offset, count, liveDeviceGen, payload) {
      if (this._destroyed || count <= 0 || !payload || !payload.bindGroup || !record || !record.layout) return false;
      const resources = payload.descriptorResources;
      if (!Array.isArray(resources) || resources.length !== count) return false;

      const resKinds = new Uint8Array(count);
      const resIds = new Uint32Array(count);
      const resObjs = new Array(count);
      let viewObjs = null;
      for (let i = 0; i < count; i += 1) {
        const r = resources[i];
        if (!r || r.isDummy === true || r.entryUsedDummy === true || r.isTwinView === true) return false;
        if (typeof r.bufferId === 'number' && r.bufferId > 0 && r.bufferObj) {
          resKinds[i] = LIVENESS_KIND_BUF; resIds[i] = r.bufferId >>> 0; resObjs[i] = r.bufferObj;
        } else if (typeof r.planeTextureId === 'number' && r.planeTextureId > 0 && r.textureObj) {
          resKinds[i] = LIVENESS_KIND_TEX; resIds[i] = r.planeTextureId >>> 0; resObjs[i] = r.textureObj;
          const v = r.boundResource !== undefined ? r.boundResource : r.resource;
          if (v && typeof v === 'object') { if (viewObjs === null) viewObjs = [v]; else viewObjs.push(v); }
        } else if (typeof r.samplerId === 'number' && r.samplerId > 0 && r.resource) {
          resKinds[i] = LIVENESS_KIND_SMP; resIds[i] = r.samplerId >>> 0; resObjs[i] = r.resource;
        } else {
          return false;
        }
      }

      const wordCount = CREATE_BG2_WORDS_HEADER + count * CREATE_BG2_WORDS_PER_ENTRY;
      const hash = hashCreateBindGroup2Raw(view, offset, count);
      const device = handler.device || null;
      const layout = record.layout;
      const existing = this._hashBuckets.get(hash);
      if (existing) {
        for (let i = 0; i < existing.length; i += 1) {
          const prev = existing[i];
          if (prev.device === device && prev.deviceGen === liveDeviceGen && prev.layoutRecord === record && prev.layout === layout && prev.wordCount === wordCount && matchesRawWords(prev.words, view, offset, wordCount)) {
            this._deleteEntry(prev.key, prev);
            break;
          }
        }
      }

      const words = new Uint32Array(wordCount);
      for (let i = 0, p = offset + 4; i < wordCount; i += 1, p += 4) words[i] = view.getUint32(p, true);

      const key = this._nextKey++;
      const rec = {
        key, hash, wordCount, words, device, deviceGen: liveDeviceGen, layoutRecord: record, layout,
        bindGroup: payload.bindGroup, resKinds, resIds, resObjs, viewObjs,
        descriptorResources: resources,
        dynamicSlotMeta: payload.dynamicSlotMeta || null,
        writableStorageTexIds: payload.writableStorageTexIds || null,
        sampleTypeNonIntegers: payload.sampleTypeNonIntegers || null,
        livenessPlan: buildImmutableLivenessPlan(resources),
        hasCbv: Boolean(payload.hasCbv), hasTexture: Boolean(payload.hasTexture), hasSampler: Boolean(payload.hasSampler),
        hasRtArenaBindings: Boolean(payload.hasRtArenaBindings),
        hasWritableBuffer: Boolean(payload.hasWritableBuffer), hasWritableTexture: Boolean(payload.hasWritableTexture),
        hasReadOnlyBuffer: Boolean(payload.hasReadOnlyBuffer), hasSampledTexture: Boolean(payload.hasSampledTexture),
        ref: false,
      };
      this._entries.set(key, rec);
      let bucket = this._hashBuckets.get(hash);
      if (!bucket) this._hashBuckets.set(hash, [rec]);
      else bucket.push(rec);
      this.misses += 1;

      let requeues = 0;
      while (this._entries.size > this.maxEntries) {
        const oldestKey = this._entries.keys().next().value;
        if (oldestKey === undefined) break;
        const oldestRec = this._entries.get(oldestKey);
        if (oldestRec.ref === true && requeues < this._entries.size) {
          oldestRec.ref = false;
          this._entries.delete(oldestKey);
          this._entries.set(oldestKey, oldestRec);
          requeues += 1;
          continue;
        }
        this._deleteEntry(oldestKey, oldestRec);
        this.evictions += 1;
      }
      return true;
    }

    _deleteEntry(key, rec) {
      this._entries.delete(key);
      if (!rec) return;
      const bucket = this._hashBuckets.get(rec.hash);
      if (!bucket) return;
      const idx = bucket.indexOf(rec);
      if (idx >= 0) {
        const last = bucket.length - 1;
        if (idx !== last) bucket[idx] = bucket[last];
        bucket.length = last;
        if (last === 0) this._hashBuckets.delete(rec.hash);
      }
    }

    clear() { this._entries.clear(); this._hashBuckets.clear(); }
    onDeviceLost() { this.clear(); }
    destroy() { this._destroyed = true; this.clear(); }
  }

  const api = Object.freeze({ DEFAULT_GHOST_SETS, DEFAULT_RAW_DEDUP_LIMIT, TwoHitGhostFilter, BindGroupV2RawDedupCache, hashCreateBindGroup2Raw, buildImmutableLivenessPlan });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6BindGroupV2RawDedup = api;
  else if (globalScope) globalScope.PlayGta6BindGroupV2RawDedup = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
