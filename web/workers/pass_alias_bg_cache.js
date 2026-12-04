'use strict';

// Bounded O(1) content-addressed GPUBindGroup LRU cache for PassAliasResolver (#2419 / #3091).
// Eliminates per-draw/dispatch uncached device.createBindGroup() churn on aliased passes where
// AliasBufferScratchPool and AliasTextureScratchPool hand back identical pooled scratch objects.
//
// Zero-alloc lookup hot path: FNV-1a hash over integer object IDs + exact reference & (offset, size)
// comparison; reverse WeakMap invalidation on resource destruction / scratch eviction / device lost.
//
// UMD dual-compatible: classic Web Workers (importScripts -> globalThis.PlayGta6PassAliasBgCache)
// and Node CommonJS (module.exports).
(function initPlayGta6PassAliasBgCache(root) {
  if (root && typeof root === 'object' && root.PlayGta6PassAliasBgCache) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6PassAliasBgCache;
    }
    return;
  }

  const DEFAULT_MAX_ENTRIES = 2048;
  const FNV_OFFSET_BASIS = 0x811c9dc5;
  const FNV_PRIME = 0x01000193;

  function fnvMix(hash, val) {
    hash ^= val | 0;
    return Math.imul(hash, FNV_PRIME) >>> 0;
  }

  function extractEntryParts(entry) {
    const res = entry && entry.resource;
    if (res && typeof res === 'object' && res.buffer !== undefined) {
      return {
        binding: entry.binding | 0,
        obj: res.buffer,
        isBuffer: true,
        offset: res.offset !== undefined ? res.offset : -1,
        size: res.size !== undefined ? res.size : -1,
      };
    }
    return {
      binding: entry ? entry.binding | 0 : 0,
      obj: res || null,
      isBuffer: false,
      offset: -1,
      size: -1,
    };
  }

  class PassAliasBindGroupCache {
    constructor(maxEntries = DEFAULT_MAX_ENTRIES) {
      this._maxEntries =
        Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : DEFAULT_MAX_ENTRIES;
      // Map<hash, node | node[]> for O(1) lookup without string key allocation.
      this._buckets = new Map();
      // Insertion-ordered Set<node> for O(1) LRU tracking (oldest first, MRU last).
      this._lru = new Set();
      // Reverse index from any GPU resource / layout object to Set<node> for O(k) invalidation.
      this._rev = new WeakMap();
      // Monotonic integer IDs for WeakMap hashing.
      this._objIds = new WeakMap();
      this._nextObjId = 1;
      this._stats = {
        hits: 0,
        misses: 0,
        evictions: 0,
        invalidations: 0,
      };
    }

    get size() {
      return this._lru.size;
    }

    get maxEntries() {
      return this._maxEntries;
    }

    _idOf(obj) {
      if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
      let id = this._objIds.get(obj);
      if (id === undefined) {
        id = this._nextObjId;
        this._nextObjId += 1;
        this._objIds.set(obj, id);
      }
      return id;
    }

    _hashDescriptor(layout, entries) {
      let h = FNV_OFFSET_BASIS;
      h = fnvMix(h, this._idOf(layout));
      const len = entries.length;
      h = fnvMix(h, len);
      for (let i = 0; i < len; i += 1) {
        const e = entries[i];
        const res = e && e.resource;
        h = fnvMix(h, e ? e.binding | 0 : 0);
        if (res && typeof res === 'object' && res.buffer !== undefined) {
          h = fnvMix(h, this._idOf(res.buffer));
          h = fnvMix(h, res.offset !== undefined ? (res.offset | 0) : -1);
          h = fnvMix(h, res.size !== undefined ? (res.size | 0) : -1);
        } else {
          h = fnvMix(h, this._idOf(res));
        }
      }
      return h >>> 0;
    }

    _matchesNode(node, layout, entries) {
      if (node.layout !== layout) return false;
      const len = entries.length;
      if (node.count !== len) return false;
      const bindings = node.bindings;
      const objs = node.objs;
      const isBufs = node.isBufs;
      const offsets = node.offsets;
      const sizes = node.sizes;
      for (let i = 0; i < len; i += 1) {
        const e = entries[i];
        if (!e || (e.binding | 0) !== bindings[i]) return false;
        const res = e.resource;
        if (isBufs[i]) {
          if (!res || typeof res !== 'object' || res.buffer !== objs[i]) return false;
          const off = res.offset !== undefined ? res.offset : -1;
          const sz = res.size !== undefined ? res.size : -1;
          if (off !== offsets[i] || sz !== sizes[i]) return false;
        } else {
          if (res !== objs[i]) return false;
        }
      }
      return true;
    }

    _hasDestroyedRef(node) {
      if (node.bindGroup && node.bindGroup.destroyed === true) return true;
      const objs = node.objs;
      for (let i = 0; i < node.count; i += 1) {
        const o = objs[i];
        if (o && typeof o === 'object' && o.destroyed === true) return true;
      }
      return false;
    }

    _linkRev(obj, node) {
      if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return;
      let set = this._rev.get(obj);
      if (!set) {
        set = new Set();
        this._rev.set(obj, set);
      }
      set.add(node);
    }

    _unlinkRev(obj, node) {
      if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return;
      const set = this._rev.get(obj);
      if (!set) return;
      set.delete(node);
      if (set.size === 0) this._rev.delete(obj);
    }

    _removeNode(node) {
      if (!this._lru.delete(node)) return false;
      const bucket = this._buckets.get(node.hash);
      if (bucket === node) {
        this._buckets.delete(node.hash);
      } else if (Array.isArray(bucket)) {
        const idx = bucket.indexOf(node);
        if (idx >= 0) {
          if (bucket.length === 1) {
            this._buckets.delete(node.hash);
          } else {
            bucket[idx] = bucket[bucket.length - 1];
            bucket.pop();
            if (bucket.length === 1) {
              this._buckets.set(node.hash, bucket[0]);
            }
          }
        }
      }
      this._unlinkRev(node.layout, node);
      for (let i = 0; i < node.count; i += 1) {
        this._unlinkRev(node.objs[i], node);
      }
      return true;
    }

    get(layout, entries) {
      if (!layout || !Array.isArray(entries)) {
        this._stats.misses += 1;
        return null;
      }
      const hash = this._hashDescriptor(layout, entries);
      const bucket = this._buckets.get(hash);
      if (!bucket) {
        this._stats.misses += 1;
        return null;
      }
      let hit = null;
      if (!Array.isArray(bucket)) {
        if (this._matchesNode(bucket, layout, entries)) hit = bucket;
      } else {
        for (let i = 0; i < bucket.length; i += 1) {
          if (this._matchesNode(bucket[i], layout, entries)) {
            hit = bucket[i];
            break;
          }
        }
      }
      if (!hit) {
        this._stats.misses += 1;
        return null;
      }
      if (this._hasDestroyedRef(hit)) {
        this._removeNode(hit);
        this._stats.invalidations += 1;
        this._stats.misses += 1;
        return null;
      }
      // Refresh LRU position (O(1) delete + add on Set).
      this._lru.delete(hit);
      this._lru.add(hit);
      this._stats.hits += 1;
      return hit.bindGroup;
    }

    set(layout, entries, bindGroup) {
      if (!layout || !Array.isArray(entries) || !bindGroup) return false;
      const hash = this._hashDescriptor(layout, entries);
      const existing = this._buckets.get(hash);
      if (existing) {
        if (!Array.isArray(existing)) {
          if (this._matchesNode(existing, layout, entries)) {
            existing.bindGroup = bindGroup;
            this._lru.delete(existing);
            this._lru.add(existing);
            return true;
          }
        } else {
          for (let i = 0; i < existing.length; i += 1) {
            if (this._matchesNode(existing[i], layout, entries)) {
              existing[i].bindGroup = bindGroup;
              this._lru.delete(existing[i]);
              this._lru.add(existing[i]);
              return true;
            }
          }
        }
      }

      while (this._lru.size >= this._maxEntries) {
        const oldest = this._lru.values().next().value;
        if (!oldest) break;
        this._removeNode(oldest);
        this._stats.evictions += 1;
      }

      const len = entries.length;
      const bindings = new Int32Array(len);
      const objs = new Array(len);
      const isBufs = new Uint8Array(len);
      const offsets = new Float64Array(len);
      const sizes = new Float64Array(len);
      for (let i = 0; i < len; i += 1) {
        const parts = extractEntryParts(entries[i]);
        bindings[i] = parts.binding;
        objs[i] = parts.obj;
        isBufs[i] = parts.isBuffer ? 1 : 0;
        offsets[i] = parts.offset;
        sizes[i] = parts.size;
      }
      const node = { hash, layout, count: len, bindings, objs, isBufs, offsets, sizes, bindGroup };

      if (!existing) {
        this._buckets.set(hash, node);
      } else if (!Array.isArray(existing)) {
        this._buckets.set(hash, [existing, node]);
      } else {
        existing.push(node);
      }
      this._lru.add(node);
      this._linkRev(layout, node);
      for (let i = 0; i < len; i += 1) {
        this._linkRev(objs[i], node);
      }
      return true;
    }

    invalidateResource(resource) {
      if (!resource || (typeof resource !== 'object' && typeof resource !== 'function')) return 0;
      const set = this._rev.get(resource);
      if (!set || set.size === 0) return 0;
      const nodes = Array.from(set);
      let count = 0;
      for (let i = 0; i < nodes.length; i += 1) {
        if (this._removeNode(nodes[i])) {
          count += 1;
          this._stats.invalidations += 1;
        }
      }
      return count;
    }

    clear() {
      this._buckets.clear();
      this._lru.clear();
      this._rev = new WeakMap();
      this._objIds = new WeakMap();
      this._nextObjId = 1;
    }

    getStats() {
      return {
        size: this._lru.size,
        maxEntries: this._maxEntries,
        hits: this._stats.hits,
        misses: this._stats.misses,
        evictions: this._stats.evictions,
        invalidations: this._stats.invalidations,
      };
    }
  }

  const api = Object.freeze({
    DEFAULT_MAX_ENTRIES,
    PassAliasBindGroupCache,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6PassAliasBgCache = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
