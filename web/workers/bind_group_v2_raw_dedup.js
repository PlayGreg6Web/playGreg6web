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
  const WORD_POOL_MAX = 64;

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

  // Insertion-order queue for second-chance eviction. Replaces `map.keys().next()` / `for..of map`
  // scans: V8 leaves deleted Map slots as holes that every scan from the front walks again until
  // the table rehashes, so evicting the oldest entry cost O(deleted) per create. A slot is live
  // while `rec.fifoSeq` still matches it and `entries.get(rec.key) === rec`.
  class InsertionOrderQueue {
    constructor() {
      this._recs = [];
      this._seqs = [];
      this._head = 0;
      this._seq = 0;
    }

    push(rec, entries) {
      const seq = ++this._seq;
      rec.fifoSeq = seq;
      this._recs.push(rec);
      this._seqs.push(seq);
      if (this._recs.length - this._head > 2 * entries.size + 64) this._compact(entries);
    }

    // Removes and returns the oldest live rec (null when none).
    takeOldest(entries) {
      const recs = this._recs, seqs = this._seqs;
      while (this._head < recs.length) {
        const i = this._head++;
        const rec = recs[i];
        const live = rec.fifoSeq === seqs[i] && entries.get(rec.key) === rec;
        recs[i] = null;
        if (this._head > 1024 && this._head * 2 > recs.length) this._compact(entries);
        if (live) return rec;
      }
      return null;
    }

    _compact(entries) {
      const recs = this._recs, seqs = this._seqs;
      let n = 0;
      for (let i = this._head; i < recs.length; i += 1) {
        const rec = recs[i];
        if (rec !== null && rec.fifoSeq === seqs[i] && entries.get(rec.key) === rec) {
          recs[n] = rec;
          seqs[n] = seqs[i];
          n += 1;
        }
      }
      recs.length = n;
      seqs.length = n;
      this._head = 0;
    }

    clear() {
      this._recs.length = 0;
      this._seqs.length = 0;
      this._head = 0;
    }
  }

  // Object -> key without WeakMap.set's ephemeron-table cost on every create: a per-instance symbol
  // expando on extensible objects (GPUBindGroups already carry expandos; an inherited one is
  // ignored), a WeakMap for the rest.
  const hasOwn = Object.prototype.hasOwnProperty;

  class ObjectKeyIndex {
    constructor() {
      this._sym = Symbol('objKey');
      this._weak = null;
    }

    get(obj) {
      const v = obj[this._sym];
      if (v !== undefined && hasOwn.call(obj, this._sym)) return v;
      return this._weak !== null ? this._weak.get(obj) : undefined;
    }

    has(obj) { return this.get(obj) !== undefined; }

    set(obj, value) {
      if (Object.isExtensible(obj) || hasOwn.call(obj, this._sym)) obj[this._sym] = value;
      else (this._weak || (this._weak = new WeakMap())).set(obj, value);
      return this;
    }

    delete(obj) {
      if (hasOwn.call(obj, this._sym)) {
        if (obj[this._sym] === undefined) return false;
        obj[this._sym] = undefined;
        return true;
      }
      return this._weak !== null && this._weak.delete(obj);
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
      this._order = new InsertionOrderQueue();
      this._hashBuckets = new Map();
      // lookup() -> store() of the same packet reuse the raw hash.
      this._lastHashView = null;
      this._lastHashOffset = -1;
      this._lastHashCount = -1;
      this._lastHash = 0;
      // Recycled `words` arrays by word count: a fresh Uint32Array(3 + 12n) is an off-heap
      // allocation per stored create.
      this._wordPools = new Map();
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
      this._lastHashView = null;
      if (this._destroyed || this._entries.size === 0 || count <= 0 || !dedupCache || typeof dedupCache.touchRawHit !== 'function') return null;
      const wordCount = CREATE_BG2_WORDS_HEADER + count * CREATE_BG2_WORDS_PER_ENTRY;
      const hash = hashCreateBindGroup2Raw(view, offset, count);
      this._lastHashView = view;
      this._lastHashOffset = offset;
      this._lastHashCount = count;
      this._lastHash = hash;
      const bucket = this._hashBuckets.get(hash);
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
      const cachedHash = this._lastHashView === view && this._lastHashOffset === offset && this._lastHashCount === count;
      this._lastHashView = null;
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
      const hash = cachedHash ? this._lastHash : hashCreateBindGroup2Raw(view, offset, count);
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

      const wordPool = this._wordPools.get(wordCount);
      const words = wordPool !== undefined && wordPool.length > 0 ? wordPool.pop() : new Uint32Array(wordCount);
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
        ref: false, fifoSeq: 0,
      };
      this._entries.set(key, rec);
      this._order.push(rec, this._entries);
      let bucket = this._hashBuckets.get(hash);
      if (!bucket) this._hashBuckets.set(hash, [rec]);
      else bucket.push(rec);
      this.misses += 1;

      let requeues = 0;
      while (this._entries.size > this.maxEntries) {
        const oldestRec = this._order.takeOldest(this._entries);
        if (oldestRec === null) break;
        if (oldestRec.ref === true && requeues < this._entries.size) {
          oldestRec.ref = false;
          this._order.push(oldestRec, this._entries);
          requeues += 1;
          continue;
        }
        this._deleteEntry(oldestRec.key, oldestRec);
        this.evictions += 1;
      }
      return true;
    }

    _deleteEntry(key, rec) {
      const wasLive = rec !== undefined && rec !== null && this._entries.get(key) === rec;
      this._entries.delete(key);
      if (!rec) return;
      if (wasLive) {
        let pool = this._wordPools.get(rec.wordCount);
        if (pool === undefined) this._wordPools.set(rec.wordCount, (pool = []));
        if (pool.length < WORD_POOL_MAX) pool.push(rec.words);
        rec.words = null;
      }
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

    clear() { this._entries.clear(); this._order.clear(); this._hashBuckets.clear(); this._lastHashView = null; }
    onDeviceLost() { this.clear(); }
    destroy() { this._destroyed = true; this.clear(); }
  }

  const api = Object.freeze({ DEFAULT_GHOST_SETS, DEFAULT_RAW_DEDUP_LIMIT, TwoHitGhostFilter, BindGroupV2RawDedupCache, InsertionOrderQueue, ObjectKeyIndex, hashCreateBindGroup2Raw, buildImmutableLivenessPlan });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6BindGroupV2RawDedup = api;
  else if (globalScope) globalScope.PlayGta6BindGroupV2RawDedup = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
