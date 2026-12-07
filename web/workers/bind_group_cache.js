'use strict';

// Generation-stamped, bounded LRU GPUBindGroup cache (Wave-9 Track 3 / Issue #2279).
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6BindGroupCache) and Node.js CommonJS (module.exports).
//
// Steady-state lookups perform zero JSON.stringify, zero Object.keys().sort(), and zero
// string/array/object allocations for bind groups with 1..8 entries by assigning monotonic
// integer IDs and per-resource generation stamps via WeakMap.

(function (root) {
  const DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES = 2048;
  const MAX_FAST_BIND_GROUP_ENTRIES = 8;
  const MAX_SCRATCH_BIND_GROUP_ENTRIES = 64;
  const MAX_FAST_PIPELINE_GROUPS = 8;

  const BG_OWNER_LAYOUT = 1;
  const BG_OWNER_PIPELINE = 2;
  const BG_OWNER_FALLBACK_CBV = 3;
  const BG_OWNER_FALLBACK_TEX = 4;
  const BG_OWNER_FALLBACK_SPLASH = 5;

  const BG_ENTRY_KIND_BUFFER = 0;
  const BG_ENTRY_KIND_TEXTURE = 1;
  const BG_ENTRY_KIND_RAW = 2;

  const DEFAULT_PIPE_BG_LABELS = Object.freeze([
    'bind_group_cache:pipe_bg_0',
    'bind_group_cache:pipe_bg_1',
    'bind_group_cache:pipe_bg_2',
    'bind_group_cache:pipe_bg_3',
    'bind_group_cache:pipe_bg_4',
    'bind_group_cache:pipe_bg_5',
    'bind_group_cache:pipe_bg_6',
    'bind_group_cache:pipe_bg_7',
  ]);

  function hashMixInt32(h, v) {
    let x = (h ^ (v | 0)) | 0;
    x = Math.imul(x, 0x01000193);
    return x | 0;
  }

  function hashMixNum(h, n) {
    if (n === 0) {
      return hashMixInt32(h, 0);
    }
    const lo = n | 0;
    if (lo === n) {
      return hashMixInt32(h, lo);
    }
    const hi = Math.floor(n / 4294967296) | 0;
    return hashMixInt32(hashMixInt32(h, lo), hi);
  }

  function isTrackableObject(value) {
    return value !== null && value !== undefined && (typeof value === 'object' || typeof value === 'function');
  }

  function getExternalGeneration(resource) {
    if (
      resource !== null &&
      resource !== undefined &&
      typeof resource.generation === 'number' &&
      Number.isFinite(resource.generation)
    ) {
      return resource.generation | 0;
    }
    return 0;
  }

  function isDeviceObject(value) {
    return (
      value !== null &&
      value !== undefined &&
      typeof value === 'object' &&
      typeof value.createBindGroup === 'function'
    );
  }

  function createZeroedStats() {
    return {
      hits: 0,
      misses: 0,
      creates: 0,
      evictions: 0,
      invalidations: 0,
      staleRejects: 0,
      errors: 0,
    };
  }

  /**
   * Bounded LRU `GPUBindGroup` cache with monotonic WeakMap resource IDs and
   * generation-stamped O(1) invalidation.
   */
  class BindGroupCache {
    /**
     * @param {{
     *   device?: object | null,
     *   maxEntries?: number,
     *   enabled?: boolean,
     *   resolveTextureView?: (resource: object, viewDescriptor?: object) => object | null,
     *   getPipelineBindGroupLayout?: (pipeline: object, groupIndex: number) => object | null,
     *   onTextureDestroyed?: (texture: object) => void,
     *   onWarning?: (message: string, meta?: object) => void,
     * }} [options]
     */
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('BindGroupCache options must be an object');
      }
      const opts = options || {};

      const maxEntries =
        opts.maxEntries !== undefined ? opts.maxEntries : DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES;
      if (!Number.isInteger(maxEntries) || maxEntries < 1) {
        throw new RangeError(`maxEntries must be a positive integer, got ${maxEntries}`);
      }

      this._device = opts.device !== undefined ? opts.device : null;
      this._maxEntries = maxEntries;
      this._enabled = opts.enabled !== false;
      this._resolveTextureView =
        typeof opts.resolveTextureView === 'function' ? opts.resolveTextureView : null;
      this._getPipelineBindGroupLayout =
        typeof opts.getPipelineBindGroupLayout === 'function'
          ? opts.getPipelineBindGroupLayout
          : null;
      this._onTextureDestroyed =
        typeof opts.onTextureDestroyed === 'function' ? opts.onTextureDestroyed : null;
      this._onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;

      // Unified per-resource metadata (id, generation stamp, inline singleNode / lazy Set reverse index).
      this._resourceMeta = new WeakMap();
      this._nextResourceId = 0;
      this._pipelineLayoutCache = new WeakMap();

      // Hash-bucketed O(1) doubly-linked LRU + bindGroup validity metadata.
      this._buckets = new Map();
      this._head = null;
      this._tail = null;
      this._size = 0;
      this._bindGroupMeta = new WeakMap();
      this._deviceEpoch = 1;

      // Preallocated flat typed scratch slots for 1..64 entry zero-allocation steady-state lookups
      // (starts at 8, grows lazily on demand up to MAX_SCRATCH_BIND_GROUP_ENTRIES).
      this._scratchCap = MAX_FAST_BIND_GROUP_ENTRIES;
      this._allocScratch(this._scratchCap);
      this._scratchCreateDesc = { label: '', layout: null, entries: null };

      this.lastLookupHit = false;
      this._destroyed = false;
      this._stats = createZeroedStats();
      this._attachDeviceLost(this._device);
    }

    _allocScratch(cap) {
      this._scratchCap = cap;
      this._scratchBindings = new Int32Array(cap);
      this._scratchKinds = new Uint8Array(cap);
      this._scratchResA = new Array(cap).fill(null);
      this._scratchResB = new Array(cap).fill(null);
      this._scratchIdA = new Int32Array(cap);
      this._scratchIdB = new Int32Array(cap);
      this._scratchIntGenA = new Int32Array(cap);
      this._scratchIntGenB = new Int32Array(cap);
      this._scratchExtGenA = new Int32Array(cap);
      this._scratchExtGenB = new Int32Array(cap);
      this._scratchOff = new Float64Array(cap);
      this._scratchSize = new Float64Array(cap);
    }

    _ensureScratchCapacity(count) {
      if (count <= this._scratchCap) {
        return true;
      }
      if (count > MAX_SCRATCH_BIND_GROUP_ENTRIES) {
        return false;
      }
      let nextCap = this._scratchCap;
      while (nextCap < count) {
        nextCap <<= 1;
      }
      if (nextCap > MAX_SCRATCH_BIND_GROUP_ENTRIES) {
        nextCap = MAX_SCRATCH_BIND_GROUP_ENTRIES;
      }
      this._allocScratch(nextCap);
      return true;
    }

    _attachDeviceLost(device) {
      if (!device || !device.lost || typeof device.lost.then !== 'function') {
        return;
      }
      const onLost = () => {
        if (!this._destroyed && this._device === device) {
          this.onDeviceLost();
        }
      };
      device.lost.then(onLost, onLost);
    }

    get size() {
      return this._size;
    }

    get maxEntries() {
      return this._maxEntries;
    }

    get enabled() {
      return this._enabled;
    }

    set enabled(value) {
      this._enabled = Boolean(value);
    }

    getDevice() {
      return this._device;
    }

    /**
     * Rebind cache to a new GPUDevice, clearing all cached device-scoped bind groups.
     *
     * @param {object | null} device
     */
    setDevice(device) {
      const next = device !== undefined ? device : null;
      if (this._device !== next) {
        this.clear();
        this._pipelineLayoutCache = new WeakMap();
        this._device = next;
        this._attachDeviceLost(next);
      } else {
        this._device = next;
      }
    }

    _getOrCreateResourceMeta(resource) {
      let meta = this._resourceMeta.get(resource);
      if (meta === undefined) {
        this._nextResourceId += 1;
        meta = {
          id: this._nextResourceId,
          gen: 0,
          singleNode: null,
          nodes: null,
        };
        this._resourceMeta.set(resource, meta);
      }
      return meta;
    }

    _hasIndexedResource(resource) {
      const meta = this._resourceMeta.get(resource);
      return meta !== undefined && (meta.singleNode !== null || (meta.nodes !== null && meta.nodes.size > 0));
    }

    _indexAddMeta(meta, node) {
      if (meta.nodes !== null) {
        meta.nodes.add(node);
      } else if (meta.singleNode === null || meta.singleNode === node) {
        meta.singleNode = node;
      } else {
        const set = new Set();
        set.add(meta.singleNode);
        set.add(node);
        meta.singleNode = null;
        meta.nodes = set;
      }
    }

    _indexRemoveMeta(meta, node) {
      if (meta.singleNode === node) {
        meta.singleNode = null;
      } else if (meta.nodes !== null) {
        meta.nodes.delete(node);
        if (meta.nodes.size === 0) {
          meta.nodes = null;
        }
      }
    }

    /**
     * Assign or return the monotonic integer ID for any object/function resource.
     *
     * @param {object | null | undefined} resource
     * @returns {number}
     */
    getResourceId(resource) {
      if (!isTrackableObject(resource)) {
        return 0;
      }
      return this._getOrCreateResourceMeta(resource).id;
    }

    /**
     * Return the current cache-internal generation stamp for a resource.
     *
     * @param {object | null | undefined} resource
     * @returns {number}
     */
    getResourceGeneration(resource) {
      if (!isTrackableObject(resource)) {
        return 0;
      }
      const meta = this._resourceMeta.get(resource);
      return meta !== undefined ? meta.gen : 0;
    }

    _warn(message, meta) {
      if (this._onWarning !== null) {
        try {
          this._onWarning(message, meta);
        } catch (_err) {
          // Never let diagnostic hooks break bind-group creation.
        }
      }
    }

    _resolvePipelineLayout(pipeline, groupIndex) {
      if (this._getPipelineBindGroupLayout !== null) {
        return this._getPipelineBindGroupLayout(pipeline, groupIndex);
      }
      let slotCache = this._pipelineLayoutCache.get(pipeline);
      if (groupIndex >= 0 && groupIndex < MAX_FAST_PIPELINE_GROUPS) {
        if (slotCache !== undefined && slotCache.fast[groupIndex] !== undefined) {
          const cached = slotCache.fast[groupIndex];
          if (
            cached &&
            cached.destroyed !== true &&
            this.getResourceGeneration(cached) === slotCache.fastIntGen[groupIndex] &&
            getExternalGeneration(cached) === slotCache.fastExtGen[groupIndex]
          ) {
            return cached;
          }
          slotCache.fast[groupIndex] = undefined;
        }
        const layout = pipeline.getBindGroupLayout(groupIndex);
        if (layout && layout.destroyed !== true) {
          if (slotCache === undefined) {
            slotCache = {
              fast: new Array(MAX_FAST_PIPELINE_GROUPS),
              fastIntGen: new Int32Array(MAX_FAST_PIPELINE_GROUPS),
              fastExtGen: new Int32Array(MAX_FAST_PIPELINE_GROUPS),
              overflow: null,
            };
            this._pipelineLayoutCache.set(pipeline, slotCache);
          }
          slotCache.fast[groupIndex] = layout;
          slotCache.fastIntGen[groupIndex] = this.getResourceGeneration(layout);
          slotCache.fastExtGen[groupIndex] = getExternalGeneration(layout);
        }
        return layout;
      }
      if (slotCache !== undefined && slotCache.overflow !== null && slotCache.overflow.has(groupIndex)) {
        const rec = slotCache.overflow.get(groupIndex);
        if (
          rec &&
          rec.layout &&
          rec.layout.destroyed !== true &&
          this.getResourceGeneration(rec.layout) === rec.intGen &&
          getExternalGeneration(rec.layout) === rec.extGen
        ) {
          return rec.layout;
        }
        slotCache.overflow.delete(groupIndex);
      }
      const layout = pipeline.getBindGroupLayout(groupIndex);
      if (layout && layout.destroyed !== true) {
        if (slotCache === undefined) {
          slotCache = {
            fast: new Array(MAX_FAST_PIPELINE_GROUPS),
            fastIntGen: new Int32Array(MAX_FAST_PIPELINE_GROUPS),
            fastExtGen: new Int32Array(MAX_FAST_PIPELINE_GROUPS),
            overflow: new Map(),
          };
          this._pipelineLayoutCache.set(pipeline, slotCache);
        } else if (slotCache.overflow === null) {
          slotCache.overflow = new Map();
        }
        slotCache.overflow.set(groupIndex, {
          layout,
          intGen: this.getResourceGeneration(layout),
          extGen: getExternalGeneration(layout),
        });
      }
      return layout;
    }

    _linkToHead(node) {
      node.lruPrev = null;
      node.lruNext = this._head;
      if (this._head !== null) {
        this._head.lruPrev = node;
      } else {
        this._tail = node;
      }
      this._head = node;
    }

    _promoteToHead(node) {
      if (this._head === node) {
        return;
      }
      const prev = node.lruPrev;
      const next = node.lruNext;
      if (prev !== null) prev.lruNext = next;
      if (next !== null) next.lruPrev = prev;
      if (this._tail === node) this._tail = prev;
      node.lruPrev = null;
      node.lruNext = this._head;
      if (this._head !== null) {
        this._head.lruPrev = node;
      } else {
        this._tail = node;
      }
      this._head = node;
    }

    _unlinkNode(node) {
      if (!node || !node.inCache) {
        return;
      }
      node.inCache = false;

      // 1. Unlink from hash bucket chain.
      const h = node.hash;
      const bPrev = node.bucketPrev;
      const bNext = node.bucketNext;
      if (bPrev !== null) {
        bPrev.bucketNext = bNext;
      } else if (bNext !== null) {
        this._buckets.set(h, bNext);
      } else {
        this._buckets.delete(h);
      }
      if (bNext !== null) {
        bNext.bucketPrev = bPrev;
      }
      node.bucketPrev = null;
      node.bucketNext = null;

      // 2. Unlink from doubly-linked LRU list.
      const lPrev = node.lruPrev;
      const lNext = node.lruNext;
      if (lPrev !== null) lPrev.lruNext = lNext;
      else if (this._head === node) this._head = lNext;
      if (lNext !== null) lNext.lruPrev = lPrev;
      else if (this._tail === node) this._tail = lPrev;
      node.lruPrev = null;
      node.lruNext = null;

      // 3. Remove from reverse resource index (including owner layout/pipeline) with zero WeakMap lookups.
      if (node.ownerMeta !== null) {
        this._indexRemoveMeta(node.ownerMeta, node);
      }
      const trackedMetas = node.trackedMetas;
      if (trackedMetas !== null) {
        for (let i = 0; i < trackedMetas.length; i += 1) {
          const m = trackedMetas[i];
          if (m !== null) {
            this._indexRemoveMeta(m, node);
          }
        }
      }
      this._size -= 1;
    }

    _registerResourceIndex(node) {
      if (node.ownerMeta !== null) {
        this._indexAddMeta(node.ownerMeta, node);
      }
      const trackedMetas = node.trackedMetas;
      if (trackedMetas === null) {
        return;
      }
      for (let i = 0; i < trackedMetas.length; i += 1) {
        const m = trackedMetas[i];
        if (m !== null) {
          this._indexAddMeta(m, node);
        }
      }
    }

    _releaseInvalidatedNode(node) {
      if (!node) {
        return;
      }
      node.invalidated = true;
      node.device = null;
      node.owner = null;
      node.ownerMeta = null;
      node.bindGroup = null;
      node.resA = null;
      node.resB = null;
      node.resources = null;
      node.trackedMetas = null;
    }

    _evictNodesForMeta(meta) {
      if (meta === undefined || meta === null) {
        return 0;
      }
      const single = meta.singleNode;
      if (single !== null) {
        if (single.inCache) {
          this._unlinkNode(single);
          this._releaseInvalidatedNode(single);
          this._stats.evictions += 1;
          return 1;
        }
        meta.singleNode = null;
        return 0;
      }
      const nodes = meta.nodes;
      if (nodes === null || nodes.size === 0) {
        return 0;
      }
      let evicted = 0;
      for (const node of nodes) {
        if (node.inCache) {
          this._unlinkNode(node);
          this._releaseInvalidatedNode(node);
          this._stats.evictions += 1;
          evicted += 1;
        }
      }
      return evicted;
    }

    _evictNodesForResource(resource) {
      if (!isTrackableObject(resource)) {
        return 0;
      }
      return this._evictNodesForMeta(this._resourceMeta.get(resource));
    }

    _isNodeFresh(node) {
      if (
        !node ||
        node.invalidated === true ||
        !node.bindGroup ||
        node.bindGroup.destroyed === true ||
        node.deviceEpoch !== this._deviceEpoch
      ) {
        return false;
      }
      const owner = node.owner;
      if (owner) {
        if (owner.destroyed === true) {
          return false;
        }
        if ((node.ownerMeta !== null ? node.ownerMeta.gen : 0) !== node.ownerIntGen) {
          return false;
        }
        if (getExternalGeneration(owner) !== node.ownerExtGen) {
          return false;
        }
      }
      const resources = node.resources;
      if (resources === null) {
        return true;
      }
      const trackedGens = node.trackedGens;
      const trackedMetas = node.trackedMetas;
      for (let i = 0; i < resources.length; i += 1) {
        const res = resources[i];
        if (!res) {
          continue;
        }
        if (res.destroyed === true) {
          return false;
        }
        if (res.texture && res.texture.destroyed === true) {
          return false;
        }
        const gIdx = i << 1;
        const m = trackedMetas[i];
        if ((m !== null ? m.gen : 0) !== trackedGens[gIdx]) {
          return false;
        }
        if (getExternalGeneration(res) !== trackedGens[gIdx + 1]) {
          return false;
        }
      }
      return true;
    }

    _areExtraTrackedFresh(node) {
      const resources = node.resources;
      if (resources === null) {
        return true;
      }
      const start = node.extraTrackedStart;
      if (start >= resources.length) {
        return true;
      }
      const trackedGens = node.trackedGens;
      const trackedMetas = node.trackedMetas;
      for (let i = start; i < resources.length; i += 1) {
        const res = resources[i];
        if (!res) {
          continue;
        }
        if (res.destroyed === true) {
          return false;
        }
        if (res.texture && res.texture.destroyed === true) {
          return false;
        }
        const gIdx = i << 1;
        const m = trackedMetas[i];
        if ((m !== null ? m.gen : 0) !== trackedGens[gIdx]) {
          return false;
        }
        if (getExternalGeneration(res) !== trackedGens[gIdx + 1]) {
          return false;
        }
      }
      return true;
    }

    /**
     * O(k) check whether a `GPUBindGroup` previously created by this cache still has
     * live, un-invalidated backing resources. Returns `true` for unmanaged bind groups
     * unless `bindGroup.destroyed === true`.
     *
     * @param {object | null | undefined} bindGroup
     * @returns {boolean}
     */
    isBindGroupValid(bindGroup) {
      if (!bindGroup || typeof bindGroup !== 'object' || bindGroup.destroyed === true) {
        return false;
      }
      const node = this._bindGroupMeta.get(bindGroup);
      if (node === undefined) {
        return true;
      }
      return this._isNodeFresh(node);
    }

    _nodeKeyMatches(
      node,
      ownerKind,
      owner,
      groupIndex,
      count,
      bindings,
      kinds,
      resA,
      resB,
      offs,
      sizes
    ) {
      if (
        node.ownerKind !== ownerKind ||
        node.owner !== owner ||
        node.groupIndex !== groupIndex ||
        node.entryCount !== count
      ) {
        return false;
      }
      const intMeta = node.intMeta;
      const nk = node.kinds;
      const na = node.resA;
      const nbRes = node.resB;
      const ranges = node.bufRanges;
      for (let i = 0, m = 0; i < count; i += 1, m += 5) {
        const k = nk[i];
        if (intMeta[m] !== bindings[i] || k !== kinds[i] || na[i] !== resA[i]) {
          return false;
        }
        const nodeRb = nbRes !== null ? nbRes[i] : null;
        if (nodeRb !== resB[i]) {
          return false;
        }
        if (k === BG_ENTRY_KIND_BUFFER) {
          const rIdx = i << 1;
          if (ranges === null || ranges[rIdx] !== offs[i] || ranges[rIdx + 1] !== sizes[i]) {
            return false;
          }
        }
      }
      return true;
    }

    _lookupNode(
      device,
      hash,
      ownerKind,
      owner,
      ownerIntGen,
      ownerExtGen,
      groupIndex,
      count,
      bindings,
      kinds,
      resA,
      resB,
      intGenA,
      intGenB,
      extGenA,
      extGenB,
      offs,
      sizes
    ) {
      if (!this._enabled || this._size === 0) {
        return null;
      }
      let node = this._buckets.get(hash);
      while (node !== undefined && node !== null) {
        const next = node.bucketNext;
        if (
          node.device === device &&
          this._nodeKeyMatches(
            node,
            ownerKind,
            owner,
            groupIndex,
            count,
            bindings,
            kinds,
            resA,
            resB,
            offs,
            sizes
          )
        ) {
          // O(1) per-entry + owner generation & liveness verification (Pass 1 already
          // verified liveness and read live generations for every entry resource, so
          // zero redundant WeakMap lookups are performed on cache hit).
          let genMatch =
            node.deviceEpoch === this._deviceEpoch &&
            node.ownerIntGen === ownerIntGen &&
            node.ownerExtGen === ownerExtGen &&
            node.bindGroup !== null &&
            node.bindGroup.destroyed !== true;
          if (genMatch) {
            const intMeta = node.intMeta;
            for (let i = 0, m = 0; i < count; i += 1, m += 5) {
              if (
                intMeta[m + 1] !== intGenA[i] ||
                intMeta[m + 2] !== intGenB[i] ||
                intMeta[m + 3] !== extGenA[i] ||
                intMeta[m + 4] !== extGenB[i]
              ) {
                genMatch = false;
                break;
              }
            }
          }
          if (genMatch && this._areExtraTrackedFresh(node)) {
            this._promoteToHead(node);
            this._stats.hits += 1;
            return node.bindGroup;
          }
          // Stale entry (generation bumped, bindGroup destroyed, or backing resource destroyed).
          this._unlinkNode(node);
          this._releaseInvalidatedNode(node);
          this._stats.staleRejects += 1;
          this._stats.evictions += 1;
          return null;
        }
        node = next;
      }
      return null;
    }

    _storeNode(
      device,
      hash,
      ownerKind,
      owner,
      ownerMeta,
      ownerIntGen,
      ownerExtGen,
      groupIndex,
      count,
      bindings,
      kinds,
      resA,
      resB,
      intGenA,
      intGenB,
      extGenA,
      extGenB,
      offs,
      sizes,
      bindGroup,
      trackedResources,
      extraTrackedStart
    ) {
      if (!bindGroup) {
        return;
      }

      const trackedCount = trackedResources ? trackedResources.length : 0;
      const trackedGens = trackedCount > 0 ? new Int32Array(trackedCount * 2) : null;
      const trackedMetas = trackedCount > 0 ? new Array(trackedCount) : null;
      for (let i = 0; i < trackedCount; i += 1) {
        const r = trackedResources[i];
        const gIdx = i << 1;
        const rMeta = isTrackableObject(r) ? this._getOrCreateResourceMeta(r) : null;
        trackedMetas[i] = rMeta;
        trackedGens[gIdx] = rMeta !== null ? rMeta.gen : 0;
        trackedGens[gIdx + 1] = getExternalGeneration(r);
      }

      // Compact packed typed arrays: 1 Int32Array for bindings + 4 gen stamps,
      // lazy Float64Array only when buffer entries exist, lazy resB only when needed.
      const intMeta = new Int32Array(count * 5);
      const cKinds = new Uint8Array(count);
      const cResA = new Array(count);
      let hasResB = false;
      let hasBuffer = false;
      for (let i = 0, m = 0; i < count; i += 1, m += 5) {
        intMeta[m] = bindings[i];
        intMeta[m + 1] = intGenA[i];
        intMeta[m + 2] = intGenB[i];
        intMeta[m + 3] = extGenA[i];
        intMeta[m + 4] = extGenB[i];
        const k = kinds[i];
        cKinds[i] = k;
        cResA[i] = resA[i];
        if (resB[i] !== null) hasResB = true;
        if (k === BG_ENTRY_KIND_BUFFER) hasBuffer = true;
      }

      let cResB = null;
      if (hasResB) {
        cResB = new Array(count);
        for (let i = 0; i < count; i += 1) {
          cResB[i] = resB[i];
        }
      }

      let bufRanges = null;
      if (hasBuffer) {
        bufRanges = new Float64Array(count * 2);
        for (let i = 0; i < count; i += 1) {
          const rIdx = i << 1;
          bufRanges[rIdx] = offs[i];
          bufRanges[rIdx + 1] = sizes[i];
        }
      }

      const node = {
        device,
        deviceEpoch: this._deviceEpoch,
        hash,
        ownerKind,
        owner,
        ownerMeta: ownerMeta || (isTrackableObject(owner) ? this._getOrCreateResourceMeta(owner) : null),
        ownerIntGen,
        ownerExtGen,
        groupIndex,
        entryCount: count,
        intMeta,
        kinds: cKinds,
        resA: cResA,
        resB: cResB,
        bufRanges,
        bindGroup,
        resources: trackedResources || null,
        trackedMetas,
        trackedGens,
        extraTrackedStart: extraTrackedStart !== undefined ? extraTrackedStart : trackedCount,
        invalidated: false,
        inCache: false,
        bucketPrev: null,
        bucketNext: null,
        lruPrev: null,
        lruNext: null,
      };

      // Always record bind-group validity metadata (WeakMap -> zero retention leaks).
      if (isTrackableObject(bindGroup)) {
        this._bindGroupMeta.set(bindGroup, node);
      }

      if (!this._enabled) {
        return;
      }

      while (this._size >= this._maxEntries && this._tail !== null) {
        this._unlinkNode(this._tail);
        this._stats.evictions += 1;
      }

      const existingHead = this._buckets.get(hash) || null;
      node.bucketNext = existingHead;
      if (existingHead !== null) {
        existingHead.bucketPrev = node;
      }
      this._buckets.set(hash, node);
      node.inCache = true;
      this._linkToHead(node);
      this._registerResourceIndex(node);
      this._size += 1;
    }

    /**
     * Clear scratch object references so no GPU resource is retained past a lookup.
     */
    _clearScratchRefs(count) {
      const resA = this._scratchResA;
      const resB = this._scratchResB;
      for (let k = 0; k < count; k += 1) {
        resA[k] = null;
        resB[k] = null;
      }
    }

    /**
     * Core structured lookup/create supporting layout owners, pipeline owners, and
     * specialized fallback profile owners with zero steady-state allocations for 1..8 entries.
     *
     * @param {number} ownerKind
     * @param {object} owner GPUBindGroupLayout or GPURenderPipeline / GPUComputePipeline
     * @param {number} groupIndex
     * @param {Array<{ binding: number, resource: object }>} entries
     * @param {{
     *   device?: object | null,
     *   label?: string | null,
     *   cloneEntriesOnMiss?: boolean,
     *   extraTrackedResources?: Array<object> | null,
     * }} [options]
     * @returns {object | null}
     */
    getOrCreateStructured(ownerKind, owner, groupIndex, entries, options) {
      const opts = options && typeof options === 'object' ? options : null;
      const device = opts !== null && opts.device !== undefined ? opts.device : this._device;
      const label = opts !== null && typeof opts.label === 'string' ? opts.label : null;
      const cloneEntries = opts !== null && opts.cloneEntriesOnMiss === true;
      const extraTracked =
        opts !== null && Array.isArray(opts.extraTrackedResources)
          ? opts.extraTrackedResources
          : null;
      return this._getOrCreateStructuredCore(
        device,
        ownerKind,
        owner,
        groupIndex,
        entries,
        label,
        cloneEntries,
        extraTracked
      );
    }

    _getOrCreateStructuredCore(
      device,
      ownerKind,
      owner,
      groupIndex,
      entries,
      label,
      cloneEntries,
      extraTracked
    ) {
      this.lastLookupHit = false;
      if (
        this._destroyed ||
        !isDeviceObject(device) ||
        !isTrackableObject(owner) ||
        !Array.isArray(entries)
      ) {
        this._stats.errors += 1;
        return null;
      }
      if (ownerKind !== BG_OWNER_LAYOUT && typeof owner.getBindGroupLayout !== 'function') {
        this._stats.errors += 1;
        return null;
      }
      if (owner.destroyed === true) {
        if (this._hasIndexedResource(owner)) {
          this._stats.staleRejects += 1;
        }
        this._stats.errors += 1;
        return null;
      }
      const ownerMeta = this._getOrCreateResourceMeta(owner);
      const ownerId = ownerMeta.id;
      const ownerIntGen = ownerMeta.gen;
      const ownerExtGen = getExternalGeneration(owner);

      const count = entries.length;
      const useScratch = this._ensureScratchCapacity(count);
      const bindings = useScratch ? this._scratchBindings : new Int32Array(count);
      const kinds = useScratch ? this._scratchKinds : new Uint8Array(count);
      const resA = useScratch ? this._scratchResA : new Array(count);
      const resB = useScratch ? this._scratchResB : new Array(count);
      const idA = useScratch ? this._scratchIdA : new Int32Array(count);
      const idB = useScratch ? this._scratchIdB : new Int32Array(count);
      const intGenA = useScratch ? this._scratchIntGenA : new Int32Array(count);
      const intGenB = useScratch ? this._scratchIntGenB : new Int32Array(count);
      const extGenA = useScratch ? this._scratchExtGenA : new Int32Array(count);
      const extGenB = useScratch ? this._scratchExtGenB : new Int32Array(count);
      const offs = useScratch ? this._scratchOff : new Float64Array(count);
      const sizes = useScratch ? this._scratchSize : new Float64Array(count);

      let needsSort = false;
      let anyTextureResolved = false;

      // Pass 1: validate entries, optionally resolve GPUTexture -> GPUTextureView, and
      // populate flat typed slots with zero string/array/object allocations up to 64 entries.
      for (let i = 0; i < count; i += 1) {
        const entry = entries[i];
        if (!entry || typeof entry !== 'object') {
          if (useScratch) this._clearScratchRefs(i);
          this._stats.errors += 1;
          return null;
        }
        const bNum = entry.binding | 0;
        if (i > 0 && bNum < bindings[i - 1]) {
          needsSort = true;
        }
        bindings[i] = bNum;
        const res = entry.resource;
        if (res && typeof res === 'object' && res.buffer !== undefined) {
          const buf = res.buffer;
          if (!buf || buf.destroyed === true) {
            if (buf && buf.destroyed === true && this._hasIndexedResource(buf)) {
              this._stats.staleRejects += 1;
            }
            if (useScratch) this._clearScratchRefs(i);
            this._stats.errors += 1;
            return null;
          }
          const rawOff = res.offset !== undefined && res.offset !== null ? res.offset : 0;
          const rawSz = res.size !== undefined && res.size !== null ? res.size : -1;
          if (
            typeof rawOff !== 'number' ||
            !Number.isFinite(rawOff) ||
            rawOff < 0 ||
            (rawSz !== -1 && (typeof rawSz !== 'number' || !Number.isFinite(rawSz) || rawSz < 0))
          ) {
            if (useScratch) this._clearScratchRefs(i);
            this._stats.errors += 1;
            return null;
          }
          const bufMeta = this._getOrCreateResourceMeta(buf);
          kinds[i] = BG_ENTRY_KIND_BUFFER;
          resA[i] = buf;
          resB[i] = null;
          idA[i] = bufMeta.id;
          idB[i] = 0;
          intGenA[i] = bufMeta.gen;
          intGenB[i] = 0;
          extGenA[i] = getExternalGeneration(buf);
          extGenB[i] = 0;
          offs[i] = rawOff === 0 ? 0 : rawOff;
          sizes[i] = rawSz === 0 ? 0 : rawSz;
        } else if (
          this._resolveTextureView !== null &&
          res &&
          typeof res === 'object' &&
          (typeof res.createView === 'function' || res.texture !== undefined)
        ) {
          const srcTex = res.texture !== undefined ? res.texture : res;
          if (!srcTex || srcTex.destroyed === true || res.destroyed === true) {
            if (srcTex && srcTex.destroyed === true) {
              if (this._onTextureDestroyed !== null) {
                this._onTextureDestroyed(srcTex);
              }
              if (this._hasIndexedResource(srcTex)) {
                this._stats.staleRejects += 1;
              }
            } else if (res.destroyed === true && this._hasIndexedResource(res)) {
              this._stats.staleRejects += 1;
            }
            if (useScratch) this._clearScratchRefs(i);
            this._stats.errors += 1;
            return null;
          }
          const viewDesc =
            res.viewDescriptor !== undefined
              ? res.viewDescriptor
              : res.viewDesc !== undefined
                ? res.viewDesc
                : undefined;
          const view = this._resolveTextureView(res, viewDesc);
          if (!view || view.destroyed === true || (view.texture && view.texture.destroyed === true)) {
            if (view && view.destroyed === true && this._hasIndexedResource(view)) {
              this._stats.staleRejects += 1;
            }
            if (view && view.texture && view.texture.destroyed === true) {
              if (this._onTextureDestroyed !== null) {
                this._onTextureDestroyed(view.texture);
              }
              if (this._hasIndexedResource(view.texture)) {
                this._stats.staleRejects += 1;
              }
            }
            if (useScratch) this._clearScratchRefs(i);
            this._stats.errors += 1;
            return null;
          }
          const texMeta = this._getOrCreateResourceMeta(srcTex);
          const viewMeta = view === srcTex ? texMeta : this._getOrCreateResourceMeta(view);
          kinds[i] = BG_ENTRY_KIND_TEXTURE;
          resA[i] = srcTex;
          resB[i] = view;
          idA[i] = texMeta.id;
          idB[i] = viewMeta.id;
          intGenA[i] = texMeta.gen;
          intGenB[i] = viewMeta.gen;
          extGenA[i] = getExternalGeneration(srcTex);
          extGenB[i] = getExternalGeneration(view);
          offs[i] = 0;
          sizes[i] = -1;
          anyTextureResolved = true;
        } else {
          if (
            !res ||
            typeof res !== 'object' ||
            res.destroyed === true ||
            (res.texture && res.texture.destroyed === true)
          ) {
            if (res && typeof res === 'object') {
              if (res.destroyed === true && this._hasIndexedResource(res)) {
                this._stats.staleRejects += 1;
              }
              if (res.texture && res.texture.destroyed === true) {
                if (this._onTextureDestroyed !== null) {
                  this._onTextureDestroyed(res.texture);
                }
                if (this._hasIndexedResource(res.texture)) {
                  this._stats.staleRejects += 1;
                }
              }
            }
            if (useScratch) this._clearScratchRefs(i);
            this._stats.errors += 1;
            return null;
          }
          const parentTex = res.texture && res.texture !== res ? res.texture : null;
          const resMeta = this._getOrCreateResourceMeta(res);
          const parentMeta = parentTex !== null ? this._getOrCreateResourceMeta(parentTex) : null;
          kinds[i] = BG_ENTRY_KIND_RAW;
          resA[i] = res;
          resB[i] = parentTex;
          idA[i] = resMeta.id;
          idB[i] = parentMeta !== null ? parentMeta.id : 0;
          intGenA[i] = resMeta.gen;
          intGenB[i] = parentMeta !== null ? parentMeta.gen : 0;
          extGenA[i] = getExternalGeneration(res);
          extGenB[i] = parentTex !== null ? getExternalGeneration(parentTex) : 0;
          offs[i] = 0;
          sizes[i] = -1;
        }
      }

      // In-place insertion sort by binding number ONLY when out-of-order (zero allocations).
      if (needsSort) {
        for (let i = 1; i < count; i += 1) {
          const kb = bindings[i];
          const kk = kinds[i];
          const kra = resA[i];
          const krb = resB[i];
          const kia = idA[i];
          const kib = idB[i];
          const kiga = intGenA[i];
          const kigb = intGenB[i];
          const kega = extGenA[i];
          const kegb = extGenB[i];
          const ko = offs[i];
          const ks = sizes[i];
          let j = i - 1;
          while (j >= 0 && bindings[j] > kb) {
            bindings[j + 1] = bindings[j];
            kinds[j + 1] = kinds[j];
            resA[j + 1] = resA[j];
            resB[j + 1] = resB[j];
            idA[j + 1] = idA[j];
            idB[j + 1] = idB[j];
            intGenA[j + 1] = intGenA[j];
            intGenB[j + 1] = intGenB[j];
            extGenA[j + 1] = extGenA[j];
            extGenB[j + 1] = extGenB[j];
            offs[j + 1] = offs[j];
            sizes[j + 1] = sizes[j];
            j -= 1;
          }
          bindings[j + 1] = kb;
          kinds[j + 1] = kk;
          resA[j + 1] = kra;
          resB[j + 1] = krb;
          idA[j + 1] = kia;
          idB[j + 1] = kib;
          intGenA[j + 1] = kiga;
          intGenB[j + 1] = kigb;
          extGenA[j + 1] = kega;
          extGenB[j + 1] = kegb;
          offs[j + 1] = ko;
          sizes[j + 1] = ks;
        }
      }

      // Deterministic 32-bit FNV-1a structural hash (omits generation so stale entries
      // collide directly with the new lookup and are evicted immediately on hit check).
      let h = -2128831035 | 0;
      h = hashMixInt32(h, ownerKind);
      h = hashMixInt32(h, ownerId);
      h = hashMixInt32(h, groupIndex);
      h = hashMixInt32(h, count);
      for (let i = 0; i < count; i += 1) {
        h = hashMixInt32(h, bindings[i]);
        h = hashMixInt32(h, kinds[i]);
        h = hashMixInt32(h, idA[i]);
        if (kinds[i] === BG_ENTRY_KIND_BUFFER) {
          h = hashMixNum(h, offs[i]);
          h = hashMixNum(h, sizes[i]);
        } else if (idB[i] !== 0) {
          h = hashMixInt32(h, idB[i]);
        }
      }

      const cachedBg = this._lookupNode(
        device,
        h,
        ownerKind,
        owner,
        ownerIntGen,
        ownerExtGen,
        groupIndex,
        count,
        bindings,
        kinds,
        resA,
        resB,
        intGenA,
        intGenB,
        extGenA,
        extGenB,
        offs,
        sizes
      );
      if (cachedBg !== null) {
        if (useScratch) this._clearScratchRefs(count);
        this.lastLookupHit = true;
        return cachedBg;
      }

      // Cache miss: build concrete createEntries array for device.createBindGroup.
      let createEntries = entries;
      if (anyTextureResolved || cloneEntries) {
        createEntries = new Array(count);
        for (let i = 0; i < count; i += 1) {
          const entry = entries[i];
          const res = entry.resource;
          if (
            anyTextureResolved &&
            res &&
            typeof res === 'object' &&
            (typeof res.createView === 'function' || res.texture !== undefined)
          ) {
            let view = null;
            if (!needsSort) {
              view = resB[i];
            } else {
              const targetBinding = entry.binding | 0;
              for (let j = 0; j < count; j += 1) {
                if (bindings[j] === targetBinding && kinds[j] === BG_ENTRY_KIND_TEXTURE) {
                  view = resB[j];
                  break;
                }
              }
            }
            createEntries[i] = { binding: entry.binding, resource: view };
          } else if (cloneEntries && res && typeof res === 'object' && res.buffer !== undefined) {
            const bufDesc = { buffer: res.buffer };
            if (res.offset !== undefined) bufDesc.offset = res.offset;
            if (res.size !== undefined) bufDesc.size = res.size;
            createEntries[i] = { binding: entry.binding, resource: bufDesc };
          } else if (cloneEntries) {
            createEntries[i] = { binding: entry.binding, resource: res };
          } else {
            createEntries[i] = entry;
          }
        }
      }

      const trackedResources = [];
      for (let i = 0; i < count; i += 1) {
        const k = kinds[i];
        const ra = resA[i];
        if (k === BG_ENTRY_KIND_BUFFER) {
          if (trackedResources.indexOf(ra) === -1) trackedResources.push(ra);
        } else if (k === BG_ENTRY_KIND_TEXTURE) {
          if (trackedResources.indexOf(ra) === -1) trackedResources.push(ra);
          const rb = resB[i];
          if (rb && rb !== ra && trackedResources.indexOf(rb) === -1) {
            trackedResources.push(rb);
          }
        } else if (ra) {
          if (trackedResources.indexOf(ra) === -1) trackedResources.push(ra);
          const rb = resB[i];
          if (rb && rb !== ra && trackedResources.indexOf(rb) === -1) {
            trackedResources.push(rb);
          }
        }
      }
      const extraTrackedStart = trackedResources.length;
      if (extraTracked !== null) {
        for (let i = 0; i < extraTracked.length; i += 1) {
          const extra = extraTracked[i];
          if (isTrackableObject(extra) && trackedResources.indexOf(extra) === -1) {
            trackedResources.push(extra);
          }
        }
      }

      const effectiveLabel =
        typeof label === 'string' && label.length > 0
          ? label
          : ownerKind === BG_OWNER_LAYOUT
            ? 'bind_group_cache:bg'
            : groupIndex >= 0 && groupIndex < MAX_FAST_PIPELINE_GROUPS
              ? DEFAULT_PIPE_BG_LABELS[groupIndex]
              : `bind_group_cache:pipe_bg_${groupIndex}`;

      try {
        this._stats.misses += 1;
        const layout =
          ownerKind === BG_OWNER_LAYOUT
            ? owner
            : this._resolvePipelineLayout(owner, groupIndex);
        if (!layout || layout.destroyed === true) {
          if (layout && layout.destroyed === true && this._hasIndexedResource(layout)) {
            this._stats.staleRejects += 1;
          }
          if (useScratch) this._clearScratchRefs(count);
          this._stats.errors += 1;
          return null;
        }
        // Track resolved pipeline bind-group layout in reverse index & generation table
        // so invalidateResource(layout) or layout.destroyed immediately evicts pipeline-owned entries.
        if (
          ownerKind !== BG_OWNER_LAYOUT &&
          layout !== owner &&
          isTrackableObject(layout) &&
          trackedResources.indexOf(layout) === -1
        ) {
          trackedResources.push(layout);
        }
        const desc = this._scratchCreateDesc;
        desc.label = effectiveLabel;
        desc.layout = layout;
        desc.entries = createEntries;
        const bindGroup = device.createBindGroup(desc);
        if (bindGroup && typeof bindGroup === 'object' && bindGroup.desc === desc) {
          // Mock WebGPU retained descriptor by reference; allocate a fresh scratch object.
          this._scratchCreateDesc = { label: '', layout: null, entries: null };
        } else {
          desc.label = '';
          desc.layout = null;
          desc.entries = null;
        }
        this._stats.creates += 1;
        this._storeNode(
          device,
          h,
          ownerKind,
          owner,
          ownerMeta,
          ownerIntGen,
          ownerExtGen,
          groupIndex,
          count,
          bindings,
          kinds,
          resA,
          resB,
          intGenA,
          intGenB,
          extGenA,
          extGenB,
          offs,
          sizes,
          bindGroup,
          trackedResources,
          extraTrackedStart
        );
        if (useScratch) this._clearScratchRefs(count);
        this.lastLookupHit = false;
        return bindGroup;
      } catch (err) {
        const desc = this._scratchCreateDesc;
        desc.label = '';
        desc.layout = null;
        desc.entries = null;
        if (useScratch) this._clearScratchRefs(count);
        this._stats.errors += 1;
        this._warn('BindGroupCache.createBindGroup failed', {
          label: effectiveLabel,
          error: String(err && err.message ? err.message : err),
        });
        return null;
      }
    }

    /**
     * Look up or create a cached `GPUBindGroup` for `(layout, entries)`.
     *
     * Overloads:
     * - `getOrCreate(layout, entries, options?)` (uses bound `device`)
     * - `getOrCreate(device, layout, entries, options?)` (explicit `device`)
     *
     * @returns {object | null}
     */
    getOrCreate(deviceOrLayout, layoutOrEntries, entriesOrOptions, maybeOptions) {
      let device = this._device;
      let layout;
      let entries;
      let options;

      if (isDeviceObject(deviceOrLayout) && Array.isArray(entriesOrOptions)) {
        device = deviceOrLayout;
        layout = layoutOrEntries;
        entries = entriesOrOptions;
        options = maybeOptions;
      } else {
        layout = deviceOrLayout;
        entries = layoutOrEntries;
        options = entriesOrOptions;
      }

      const opts = options && typeof options === 'object' ? options : null;
      const groupIndex =
        opts !== null && Number.isInteger(opts.groupIndex) && opts.groupIndex >= 0
          ? opts.groupIndex
          : -1;
      const label = opts !== null && typeof opts.label === 'string' ? opts.label : null;
      const effectiveDevice = opts !== null && opts.device !== undefined ? opts.device : device;
      const cloneEntries = opts !== null && opts.cloneEntriesOnMiss === true;
      const extraTracked =
        opts !== null && Array.isArray(opts.extraTrackedResources)
          ? opts.extraTrackedResources
          : null;

      return this._getOrCreateStructuredCore(
        effectiveDevice,
        BG_OWNER_LAYOUT,
        layout,
        groupIndex,
        entries,
        label,
        cloneEntries,
        extraTracked
      );
    }

    /**
     * Alias for `getOrCreate(layout, entries, options)` matching `DrawExecutor` naming.
     */
    getOrCreateBindGroup(layout, entries, options) {
      return this.getOrCreate(layout, entries, options);
    }

    /**
     * Look up or create a cached `GPUBindGroup` keyed by `(pipeline, groupIndex, entries)`.
     *
     * Overloads:
     * - `getOrCreateForPipeline(pipeline, groupIndex, entries, options?)`
     * - `getOrCreateForPipeline(device, pipeline, groupIndex, entries, options?)`
     *
     * @returns {object | null}
     */
    getOrCreateForPipeline(deviceOrPipeline, pipelineOrGroupIndex, groupIndexOrEntries, entriesOrOptions, maybeOptions) {
      let device = this._device;
      let pipeline;
      let groupIndex;
      let entries;
      let options;

      if (isDeviceObject(deviceOrPipeline) && typeof pipelineOrGroupIndex === 'object' && pipelineOrGroupIndex !== null) {
        device = deviceOrPipeline;
        pipeline = pipelineOrGroupIndex;
        groupIndex = groupIndexOrEntries;
        entries = entriesOrOptions;
        options = maybeOptions;
      } else {
        pipeline = deviceOrPipeline;
        groupIndex = pipelineOrGroupIndex;
        entries = groupIndexOrEntries;
        options = entriesOrOptions;
      }

      if (!Number.isInteger(groupIndex) || groupIndex < 0) {
        this._stats.errors += 1;
        this.lastLookupHit = false;
        return null;
      }

      const opts = options && typeof options === 'object' ? options : null;
      const label = opts !== null && typeof opts.label === 'string' ? opts.label : null;
      const effectiveDevice = opts !== null && opts.device !== undefined ? opts.device : device;
      const cloneEntries = opts !== null && opts.cloneEntriesOnMiss === true;
      const extraTracked =
        opts !== null && Array.isArray(opts.extraTrackedResources)
          ? opts.extraTrackedResources
          : null;

      return this._getOrCreateStructuredCore(
        effectiveDevice,
        BG_OWNER_PIPELINE,
        pipeline,
        groupIndex,
        entries,
        label,
        cloneEntries,
        extraTracked
      );
    }

    /**
     * Bump `resource`'s generation stamp so destroyed or reallocated buffers, texture views,
     * textures, or samplers can never hit a stale `GPUBindGroup`.
     *
     * By default (`eager: true`) also eagerly unlinks all cached entries referencing
     * `resource` in O(k) via the WeakMap reverse index; pass `{ eager: false }` to defer
     * eviction to the O(1) generation check on the next lookup (incrementing `staleRejects`).
     *
     * @param {object | null | undefined} resource
     * @param {{ eager?: boolean }} [options]
     * @returns {number} Number of eagerly evicted cache entries
     */
    invalidateResource(resource, options) {
      if (!isTrackableObject(resource)) {
        return 0;
      }
      const meta = this._getOrCreateResourceMeta(resource);
      let nextGen = (meta.gen + 1) | 0;
      if (nextGen === 0) {
        nextGen = 1;
      }
      meta.gen = nextGen;
      this._pipelineLayoutCache.delete(resource);
      this._stats.invalidations += 1;

      const eager = !(options && typeof options === 'object' && options.eager === false);
      if (!eager) {
        return 0;
      }

      let evicted = this._evictNodesForMeta(meta);
      const bgNode = this._bindGroupMeta.get(resource);
      if (bgNode !== undefined) {
        if (bgNode.inCache) {
          this._unlinkNode(bgNode);
          this._stats.evictions += 1;
          evicted += 1;
        }
        this._releaseInvalidatedNode(bgNode);
      }
      return evicted;
    }

    /**
     * Dynamically tighten or raise the bounded LRU capacity, immediately evicting oldest
     * entries if the current cache size exceeds `maxEntries`.
     *
     * @param {number} maxEntries
     * @returns {number} Number of entries evicted
     */
    setMaxEntries(maxEntries) {
      if (!Number.isInteger(maxEntries) || maxEntries < 1) {
        throw new RangeError(`maxEntries must be a positive integer, got ${maxEntries}`);
      }
      this._maxEntries = maxEntries;
      let evicted = 0;
      while (this._size > this._maxEntries && this._tail !== null) {
        this._unlinkNode(this._tail);
        this._stats.evictions += 1;
        evicted += 1;
      }
      return evicted;
    }

    /**
     * Remove a specific cached `GPUBindGroup` in O(1) via its WeakMap node metadata.
     *
     * @param {object | null | undefined} bindGroup
     * @returns {boolean}
     */
    deleteByBindGroup(bindGroup) {
      if (!isTrackableObject(bindGroup)) {
        return false;
      }
      const node = this._bindGroupMeta.get(bindGroup);
      if (!node || !node.inCache) {
        return false;
      }
      this._unlinkNode(node);
      this._stats.evictions += 1;
      return true;
    }

    /**
     * Zero-allocation sweep of the LRU list that eagerly unlinks and releases any cached
     * `GPUBindGroup` whose owner or referenced resources have been destroyed or bumped.
     *
     * @returns {number} Number of pruned entries
     */
    pruneDestroyed() {
      if (this._size === 0) {
        return 0;
      }
      let pruned = 0;
      let cur = this._head;
      while (cur !== null) {
        const next = cur.lruNext;
        if (!this._isNodeFresh(cur)) {
          this._unlinkNode(cur);
          this._releaseInvalidatedNode(cur);
          this._stats.evictions += 1;
          pruned += 1;
        }
        cur = next;
      }
      return pruned;
    }

    /**
     * Clear all cached `GPUBindGroup` entries (call on device-lost or device rebind).
     */
    clear() {
      let cur = this._head;
      while (cur !== null) {
        const next = cur.lruNext;
        cur.inCache = false;
        cur.bucketPrev = null;
        cur.bucketNext = null;
        cur.lruPrev = null;
        cur.lruNext = null;
        if (cur.ownerMeta !== null) {
          this._indexRemoveMeta(cur.ownerMeta, cur);
        }
        const tMetas = cur.trackedMetas;
        if (tMetas !== null) {
          for (let i = 0; i < tMetas.length; i += 1) {
            const m = tMetas[i];
            if (m !== null) {
              this._indexRemoveMeta(m, cur);
            }
          }
        }
        this._releaseInvalidatedNode(cur);
        cur = next;
      }
      this._buckets.clear();
      this._head = null;
      this._tail = null;
      this._size = 0;
      this._pipelineLayoutCache = new WeakMap();
      this._clearScratchRefs(this._scratchCap);
      if (this._scratchCreateDesc) {
        this._scratchCreateDesc.label = '';
        this._scratchCreateDesc.layout = null;
        this._scratchCreateDesc.entries = null;
      }
      let nextEpoch = (this._deviceEpoch + 1) | 0;
      if (nextEpoch === 0) nextEpoch = 1;
      this._deviceEpoch = nextEpoch;
      this.lastLookupHit = false;
    }

    /**
     * Return a fresh sanitized telemetry snapshot.
     */
    getStats() {
      return {
        hits: this._stats.hits,
        misses: this._stats.misses,
        creates: this._stats.creates,
        evictions: this._stats.evictions,
        invalidations: this._stats.invalidations,
        staleRejects: this._stats.staleRejects,
        size: this._size,
        maxEntries: this._maxEntries,
      };
    }

    /**
     * Reset telemetry counters without clearing cached bind groups.
     */
    resetStats() {
      const s = this._stats;
      s.hits = 0;
      s.misses = 0;
      s.creates = 0;
      s.evictions = 0;
      s.invalidations = 0;
      s.staleRejects = 0;
      s.errors = 0;
    }

    onDeviceLost() {
      this.clear();
    }

    /**
     * Clear cached entries, pipeline layout cache, and telemetry; optionally rebind to a
     * new `GPUDevice` (e.g. after device-lost recovery).
     *
     * @param {object | null} [newDevice]
     */
    reset(newDevice) {
      this.clear();
      this._pipelineLayoutCache = new WeakMap();
      this.resetStats();
      if (arguments.length > 0) {
        this._device = newDevice !== undefined ? newDevice : null;
        this._destroyed = false;
        this._attachDeviceLost(this._device);
      }
    }

    /**
     * Release all cached references and detach the GPUDevice.
     */
    destroy() {
      this._destroyed = true;
      this.clear();
      this._pipelineLayoutCache = new WeakMap();
      this._device = null;
    }
  }

  function createBindGroupCache(options) {
    return new BindGroupCache(options);
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES,
    MAX_FAST_BIND_GROUP_ENTRIES,
    BG_OWNER_LAYOUT,
    BG_OWNER_PIPELINE,
    BG_OWNER_FALLBACK_CBV,
    BG_OWNER_FALLBACK_TEX,
    BG_OWNER_FALLBACK_SPLASH,
    BG_ENTRY_KIND_BUFFER,
    BG_ENTRY_KIND_TEXTURE,
    BG_ENTRY_KIND_RAW,
    BindGroupCache,
    createBindGroupCache,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupCache = exportedApi;
  } else if (root) {
    root.PlayGta6BindGroupCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
