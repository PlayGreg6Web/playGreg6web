'use strict';

// Bounded live GPUBindGroup LRU budget manager with per-layout census (#2203 / #1077 parity).
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuBindGroupBudget) and Node.js CommonJS (module.exports).
//
// Tracks live bind-group handles in O(1) LRU order (with tail-check fast path so repeated binds of
// the tail handle do zero Map mutations). At end-of-frame, when live count exceeds the configured
// budget, evicts GPUBindGroup + bindGroupDescriptors entries untouched for > minIdleFrames (default
// 2 frames) ONLY when the caller confirms a retained replay payload exists so a later SetBindGroup
// / SetBindGroup2 can transparently recreate the GPUBindGroup with zero visual glitches or
// validation errors.

(function (root) {
  const DEFAULT_LIVE_BIND_GROUP_BUDGET = 4096;
  const BALANCED_LIVE_BIND_GROUP_BUDGET = 3072;
  const LOW_RAM_LIVE_BIND_GROUP_BUDGET = 2048;
  const DEFAULT_MIN_IDLE_FRAMES = 2;
  const DEFAULT_TOP_LAYOUTS_LIMIT = 8;
  const MAX_TRACKED_LAYOUT_STATS = 4096;
  const DEFAULT_MAX_EVICTED_IDS = 65536;
  const DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS = 65536;

  // Compact numeric dependency-key encoding (`depKind * 2^32 + resourceId`) for zero-alloc
  // O(1 + k) immediate bind-group pruning when buffers, textures, views, samplers, layouts,
  // or pipelines are destroyed or recreated (#2419 / #663).
  const BG_DEP_KEY_STRIDE = 0x100000000;
  const BG_DEP_KIND_ALL = 0;
  const BG_DEP_KIND_BUFFER = 1;
  const BG_DEP_KIND_TEXTURE = 2;
  const BG_DEP_KIND_SAMPLER = 3;
  const BG_DEP_KIND_LAYOUT = 4;
  const BG_DEP_KIND_PIPELINE = 5;
  const BG_DEP_KIND_TEXTURE_VIEW = 6;

  const BIND_RESOURCE_TYPE_BUFFER = 0;
  const BIND_RESOURCE_TYPE_TEXTURE_VIEW = 1;
  const BIND_RESOURCE_TYPE_SAMPLER = 2;
  const MAX_CREATE_BIND_GROUP2_ENTRIES = 4096;

  const REGISTRY_KIND_TO_DEP_KIND = Object.freeze({
    buffer: BG_DEP_KIND_BUFFER,
    texture: BG_DEP_KIND_TEXTURE,
    textureView: BG_DEP_KIND_TEXTURE_VIEW,
    sampler: BG_DEP_KIND_SAMPLER,
    bindGroupLayout: BG_DEP_KIND_LAYOUT,
    renderPipeline: BG_DEP_KIND_PIPELINE,
    computePipeline: BG_DEP_KIND_PIPELINE,
  });

  function makeBgDepKey(depKind, resourceId) {
    return depKind * BG_DEP_KEY_STRIDE + (resourceId >>> 0);
  }

  function isLowRamProfileName(name) {
    if (typeof name !== 'string' || name.length === 0) {
      return false;
    }
    const lower = name.trim().toLowerCase();
    return lower === 'low' || lower === 'low-ram' || lower === 'lowram' || lower === '16gb';
  }

  function resolveLiveBindGroupBudget(options = null) {
    if (options && typeof options === 'object') {
      const explicit =
        options.maxLiveBindGroups !== undefined
          ? options.maxLiveBindGroups
          : options.budget !== undefined
            ? options.budget
            : undefined;
      if (typeof explicit === 'number' && Number.isFinite(explicit) && explicit >= 1) {
        return Math.floor(explicit);
      }
      if (options.lowRam === true || isLowRamProfileName(options.memoryProfile)) {
        return LOW_RAM_LIVE_BIND_GROUP_BUDGET;
      }
      if (typeof options.perfProfileName === 'string') {
        const p = options.perfProfileName.trim().toLowerCase();
        if (p === 'low') {
          return LOW_RAM_LIVE_BIND_GROUP_BUDGET;
        }
        if (p === 'balanced') {
          return BALANCED_LIVE_BIND_GROUP_BUDGET;
        }
      }
    }
    return DEFAULT_LIVE_BIND_GROUP_BUDGET;
  }

  function sanitizeNonNegativeInt(value, fallback) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return fallback;
  }

  function sanitizeLayoutId(layoutId) {
    if (typeof layoutId === 'number' && Number.isFinite(layoutId) && layoutId >= 0) {
      return Math.floor(layoutId);
    }
    return 0;
  }

  /**
   * Bounded live GPUBindGroup LRU budget & per-layout top-leaker census tracker.
   */
  // Reused per call (single-threaded worker): pure Smi scratch arrays, zero HeapNumber boxing.
  const BG_DEP_SMI_ID_MAX = 0x07ffffff;
  const BG_DEP_POOL_MAX_SETS = 256;
  const BG_DEP_POOL_MAX_LISTS = 512;
  const bgDepKindScratch = [];
  const bgDepIdScratch = [];

  function pushBgDepPair(n, depKind, resKey) {
    for (let k = 0; k < n; k += 1) {
      if (bgDepIdScratch[k] === resKey && bgDepKindScratch[k] === depKind) return n;
    }
    bgDepKindScratch[n] = depKind;
    bgDepIdScratch[n] = resKey;
    return n + 1;
  }

  class WgpuBindGroupBudget {
    /**
     * @param {{
     *   maxLiveBindGroups?: number,
     *   budget?: number,
     *   minIdleFrames?: number,
     *   topLayoutsLimit?: number,
     *   lowRam?: boolean,
     *   memoryProfile?: string,
     *   perfProfileName?: string,
     * }} [options]
     */
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : {};
      this._budget = resolveLiveBindGroupBudget(opts);
      this._minIdleFrames = sanitizeNonNegativeInt(opts.minIdleFrames, DEFAULT_MIN_IDLE_FRAMES);
      this._topLayoutsLimit = Math.max(
        1,
        sanitizeNonNegativeInt(opts.topLayoutsLimit, DEFAULT_TOP_LAYOUTS_LIMIT)
      );

      // id -> { id, layoutId, lastUseFrame } in ascending LRU order (oldest first).
      this._entries = new Map();
      this._tailId = undefined;
      this._maxSeenFrame = -Infinity;
      this._framesMonotonic = true;

      // Evicted bind-group IDs that can still be transparently recreated from _replayLog:
      // id -> layoutId (strictly bounded to prevent unbounded growth under churn).
      const explicitMaxEvicted =
        typeof opts.maxEvictedIds === 'number' &&
        Number.isFinite(opts.maxEvictedIds) &&
        opts.maxEvictedIds >= 1
          ? Math.floor(opts.maxEvictedIds)
          : 0;
      this._hasExplicitMaxEvictedIds = explicitMaxEvicted > 0;
      this._maxEvictedIds =
        explicitMaxEvicted > 0
          ? explicitMaxEvicted
          : Math.max(DEFAULT_MAX_EVICTED_IDS, this._budget * 4);
      this._evictedIds = new Map();

      // Per-layout census: layoutId -> { layoutId, live, peakLive, evicted, recreated }.
      this._layoutStats = new Map();

      // Zero-alloc Smi reverse dependency index for immediate dead bind-group pruning (#2419):
      // _bgToDeps: bgId -> packed Smi `(kind << 27) | id` | pooled flat [k0, id0, k1, id1, ...]
      // _depToBgsByKind[1..6]: Smi resKey -> bgId | Set<bgId> (avoids HeapNumber depKey boxing)
      this._bgToDeps = new Map();
      this._depToBgsByKind = [null, new Map(), new Map(), new Map(), new Map(), new Map(), new Map()];
      this._depCount = 0;
      this._depSetPool = [];
      this._depListPool = [];

      // Bounded LRU of GPU-object-free rebuild templates for resource-pruned or replay-less
      // evicted bind groups so placed-texture re-materialization transparently rebuilds without
      // pinning destroyed GPUBindGroup/GPUTexture/GPUBuffer objects.
      const explicitMaxRebuild =
        typeof opts.maxPrunedRebuildDescriptors === 'number' &&
        Number.isFinite(opts.maxPrunedRebuildDescriptors) &&
        opts.maxPrunedRebuildDescriptors >= 0
          ? Math.floor(opts.maxPrunedRebuildDescriptors)
          : DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS;
      this._maxPrunedRebuildDescriptors = explicitMaxRebuild;
      this._prunedRebuildDescriptors = new Map();
      this._onPrune = typeof opts.onPrune === 'function' ? opts.onPrune : null;

      // Cumulative counters.
      this._peakLive = 0;
      this._evicted = 0;
      this._pruned = 0;
      this._recreated = 0;
      this._evictionPasses = 0;
      this._skippedNoReplay = 0;
      this._destroyed = false;

      // Scratch result object to avoid per-frame allocations when callers opt into reuse.
      this._evictResultScratch = {
        evictedCount: 0,
        remainingLive: 0,
        skippedNoReplay: 0,
      };
    }

    get budget() {
      return this._budget;
    }

    get maxLiveBindGroups() {
      return this._budget;
    }

    get minIdleFrames() {
      return this._minIdleFrames;
    }

    get live() {
      return this._entries.size;
    }

    get peakLive() {
      return this._peakLive;
    }

    get evicted() {
      return this._evicted;
    }

    get pruned() {
      return this._pruned;
    }

    get trackedDependencyCount() {
      return this._depCount;
    }

    get prunedRebuildDescriptorCount() {
      return this._prunedRebuildDescriptors.size;
    }

    get recreated() {
      return this._recreated;
    }

    setPruneHandler(fn) {
      this._onPrune = typeof fn === 'function' ? fn : null;
    }

    get evictedPendingCount() {
      return this._evictedIds.size;
    }

    get destroyed() {
      return this._destroyed;
    }

    setBudget(maxLiveBindGroups) {
      if (
        typeof maxLiveBindGroups !== 'number' ||
        !Number.isFinite(maxLiveBindGroups) ||
        maxLiveBindGroups < 1
      ) {
        return this._budget;
      }
      this._budget = Math.floor(maxLiveBindGroups);
      if (!this._hasExplicitMaxEvictedIds) {
        this._maxEvictedIds = Math.max(DEFAULT_MAX_EVICTED_IDS, this._budget * 4);
      }
      return this._budget;
    }

    setMinIdleFrames(minIdleFrames) {
      this._minIdleFrames = sanitizeNonNegativeInt(minIdleFrames, DEFAULT_MIN_IDLE_FRAMES);
      return this._minIdleFrames;
    }

    _getOrCreateLayoutStat(layoutId) {
      let stat = this._layoutStats.get(layoutId);
      if (stat !== undefined) {
        return stat;
      }
      if (this._layoutStats.size >= MAX_TRACKED_LAYOUT_STATS) {
        // Reclaim one dead layout stat (live === 0) before capping growth.
        for (const [k, v] of this._layoutStats.entries()) {
          if (v.live === 0) {
            this._layoutStats.delete(k);
            break;
          }
        }
        if (this._layoutStats.size >= MAX_TRACKED_LAYOUT_STATS) {
          return null;
        }
      }
      stat = {
        layoutId,
        live: 0,
        peakLive: 0,
        evicted: 0,
        recreated: 0,
      };
      this._layoutStats.set(layoutId, stat);
      return stat;
    }

    _noteFrame(frame) {
      const f = sanitizeNonNegativeInt(frame, 0);
      if (f < this._maxSeenFrame) {
        this._framesMonotonic = false;
      } else if (f > this._maxSeenFrame) {
        this._maxSeenFrame = f;
      }
      return f;
    }

    /**
     * Record creation (or recreation) of a live bind group.
     *
     * @param {number} id
     * @param {number} [layoutId=0]
     * @param {number} [frame=0]
     */
    recordCreate(id, layoutId = 0, frame = 0) {
      if (this._destroyed) {
        return;
      }
      const lid = sanitizeLayoutId(layoutId);
      const f = this._noteFrame(frame);
      this._evictedIds.delete(id);
      this._prunedRebuildDescriptors.delete(id);

      const existing = this._entries.get(id);
      if (existing !== undefined) {
        const prevLid = existing.layoutId;
        if (prevLid !== lid) {
          const prevStat = this._layoutStats.get(prevLid);
          if (prevStat && prevStat.live > 0) {
            prevStat.live -= 1;
          }
          const nextStat = this._getOrCreateLayoutStat(lid);
          if (nextStat) {
            nextStat.live += 1;
            if (nextStat.live > nextStat.peakLive) {
              nextStat.peakLive = nextStat.live;
            }
          }
          existing.layoutId = lid;
        }
        existing.lastUseFrame = f;
        if (this._tailId !== id) {
          this._entries.delete(id);
          this._entries.set(id, existing);
          this._tailId = id;
        }
        return;
      }

      const entry = { id, layoutId: lid, lastUseFrame: f, requeuePass: 0 };
      this._entries.set(id, entry);
      this._tailId = id;

      const stat = this._getOrCreateLayoutStat(lid);
      if (stat) {
        stat.live += 1;
        if (stat.live > stat.peakLive) {
          stat.peakLive = stat.live;
        }
      }

      const liveNow = this._entries.size;
      if (liveNow > this._peakLive) {
        this._peakLive = liveNow;
      }
    }

    /**
     * Mark a live bind group as used on `frame` in O(1) time (zero allocs, no reorder).
     *
     * @param {number} id
     * @param {number} [frame=0]
     * @returns {boolean}
     */
    touch(id, frame = 0) {
      if (this._destroyed || this._entries.size === 0) {
        return false;
      }
      const entry = this._entries.get(id);
      if (entry === undefined) {
        return false;
      }
      // No Map reorder per bind (#2419): evictOverBudget requeues recently used entries lazily.
      entry.lastUseFrame = this._noteFrame(frame);
      this._tailId = id;
      return true;
    }

    /**
     * Check whether `id` was evicted by this budget manager and may be transparently recreated.
     *
     * @param {number} id
     * @returns {boolean}
     */
    wasEvicted(id) {
      return this._evictedIds.size > 0 && this._evictedIds.has(id);
    }

    isEvicted(id) {
      return this._evictedIds.size > 0 && this._evictedIds.has(id);
    }

    getLastUseFrame(id) {
      const entry = this._entries.get(id);
      return entry !== undefined ? entry.lastUseFrame : -1;
    }

    /**
     * Return the layoutId stored when `id` was evicted, or 0 if unknown.
     *
     * @param {number} id
     * @returns {number}
     */
    getEvictedLayoutId(id) {
      const lid = this._evictedIds.get(id);
      return lid !== undefined ? lid : 0;
    }

    /**
     * Forget an evicted ID (e.g. when its replay payload was also dropped from `_replayLog`).
     *
     * @param {number} id
     * @returns {boolean}
     */
    forgetEvicted(id) {
      return this._evictedIds.delete(id);
    }

    /**
     * Record that an evicted bind group was transparently recreated from its replay payload.
     *
     * @param {number} id
     * @param {number} [layoutId]
     * @param {number} [frame=0]
     */
    recordRecreated(id, layoutId, frame = 0) {
      if (this._destroyed) {
        return;
      }
      const prevLid = this._evictedIds.get(id);
      const effectiveLid =
        layoutId !== undefined && layoutId !== null
          ? sanitizeLayoutId(layoutId)
          : prevLid !== undefined
            ? prevLid
            : 0;
      this._evictedIds.delete(id);
      this._recreated += 1;
      const stat = this._getOrCreateLayoutStat(effectiveLid);
      if (stat) {
        stat.recreated += 1;
      }
      this.recordCreate(id, effectiveLid, frame);
    }

    /**
     * Record that a pruned/evicted bind group may be transparently rebuilt on demand.
     *
     * @param {number} id
     * @param {number} [layoutId=0]
     */
    markPrunedEvicted(id, layoutId = 0) {
      if (this._destroyed) {
        return;
      }
      const lid = sanitizeLayoutId(layoutId);
      this._evictedIds.delete(id);
      this._evictedIds.set(id, lid);
      while (this._evictedIds.size > this._maxEvictedIds) {
        const oldestEvicted = this._evictedIds.keys().next().value;
        if (oldestEvicted === undefined) break;
        this._evictedIds.delete(oldestEvicted);
      }
    }

    /**
     * Store a bounded GPU-object-free rebuild template for a pruned or replay-less evicted bind group.
     *
     * @param {number} id
     * @param {object} template
     */
    setPrunedRebuildDescriptor(id, template) {
      if (this._destroyed || this._maxPrunedRebuildDescriptors === 0 || !template) {
        return;
      }
      this._prunedRebuildDescriptors.delete(id);
      this._prunedRebuildDescriptors.set(id, template);
      while (this._prunedRebuildDescriptors.size > this._maxPrunedRebuildDescriptors) {
        const oldest = this._prunedRebuildDescriptors.keys().next().value;
        if (oldest === undefined) break;
        this._prunedRebuildDescriptors.delete(oldest);
      }
    }

    hasPrunedRebuildDescriptor(id) {
      return this._prunedRebuildDescriptors.size > 0 && this._prunedRebuildDescriptors.has(id);
    }

    getPrunedRebuildDescriptor(id) {
      if (this._prunedRebuildDescriptors.size === 0) {
        return null;
      }
      return this._prunedRebuildDescriptors.get(id) || null;
    }

    deletePrunedRebuildDescriptor(id) {
      return this._prunedRebuildDescriptors.delete(id);
    }

    /**
     * Stash a GPU-object-free rebuild descriptor (stripped template or replay-log packet entry)
     * before `_replayLog` evicts a budget-evicted bind group so SetBindGroup/SetBindGroup2 can
     * still transparently rebuild it. Returns true if a rebuild descriptor is retained for `id`.
     */
    stashPrunedRebuildDescriptor(id, templateOrReplayEntry, layoutId = 0) {
      if (this._destroyed || this._maxPrunedRebuildDescriptors === 0 || !templateOrReplayEntry) {
        return false;
      }
      if (this._prunedRebuildDescriptors.has(id)) {
        return true;
      }
      let template = templateOrReplayEntry;
      if (
        !Array.isArray(template.resources) &&
        template.payload instanceof Uint8Array &&
        typeof template.opcode === 'number'
      ) {
        let lid = sanitizeLayoutId(layoutId);
        if (lid === 0) {
          lid = this.getEvictedLayoutId(id);
        }
        if (lid === 0 && template.payload.byteLength >= 8) {
          const pView = new DataView(
            template.payload.buffer,
            template.payload.byteOffset,
            template.payload.byteLength
          );
          lid = pView.getUint32(4, true);
        }
        template = {
          id,
          layoutId: lid,
          _replayEntry: template,
          _fromResourcePrune: false,
        };
      } else if (!Array.isArray(template.resources) && !template._replayEntry) {
        return false;
      }
      this.setPrunedRebuildDescriptor(id, template);
      return this._prunedRebuildDescriptors.has(id);
    }

    _addDepEdge(depKind, resKey, bgId) {
      const map = this._depToBgsByKind[depKind];
      if (!map) return;
      const existing = map.get(resKey);
      if (existing === undefined) {
        map.set(resKey, bgId);
        this._depCount += 1;
        return;
      }
      if (typeof existing === 'number') {
        if (existing === bgId) return;
        const set = this._depSetPool.length > 0 ? this._depSetPool.pop() : new Set();
        set.add(existing);
        set.add(bgId);
        map.set(resKey, set);
        return;
      }
      existing.add(bgId);
    }

    _removeDepEdge(depKind, resKey, bgId) {
      if (this._depCount === 0) return;
      const map = this._depToBgsByKind[depKind];
      if (!map || map.size === 0) return;
      const existing = map.get(resKey);
      if (existing === undefined) return;
      if (typeof existing === 'number') {
        if (existing === bgId) {
          map.delete(resKey);
          this._depCount -= 1;
        }
        return;
      }
      existing.delete(bgId);
      if (existing.size === 0) {
        map.delete(resKey);
        this._depCount -= 1;
        if (this._depSetPool.length < BG_DEP_POOL_MAX_SETS) {
          this._depSetPool.push(existing);
        }
      }
    }

    _commitScratchDeps(bgId, n) {
      if (n === 0) return 0;
      if (n === 1) {
        const k = bgDepKindScratch[0];
        const id = bgDepIdScratch[0];
        if (id >= 0 && id <= BG_DEP_SMI_ID_MAX) {
          this._bgToDeps.set(bgId, (k << 27) | id);
          this._addDepEdge(k, id, bgId);
          return 1;
        }
      }
      const list = this._depListPool.length > 0 ? this._depListPool.pop() : [];
      list.length = n * 2;
      for (let i = 0; i < n; i += 1) {
        const k = bgDepKindScratch[i];
        const id = bgDepIdScratch[i];
        list[i * 2] = k;
        list[i * 2 + 1] = id;
        this._addDepEdge(k, id, bgId);
      }
      this._bgToDeps.set(bgId, list);
      return n;
    }

    /**
     * Remove all reverse-dependency edges owned by `bgId`.
     *
     * @param {number} bgId
     */
    unlinkDependencies(bgId) {
      if (this._bgToDeps.size === 0) return;
      const deps = this._bgToDeps.get(bgId);
      if (deps === undefined) return;
      this._bgToDeps.delete(bgId);
      if (typeof deps === 'number') {
        this._removeDepEdge(deps >>> 27, deps & BG_DEP_SMI_ID_MAX, bgId);
        return;
      }
      for (let i = 0; i < deps.length; i += 2) {
        this._removeDepEdge(deps[i], deps[i + 1], bgId);
      }
      deps.length = 0;
      if (this._depListPool.length < BG_DEP_POOL_MAX_LISTS) {
        this._depListPool.push(deps);
      }
    }

    /**
     * Record numeric resource dependencies for `bgId` (zero string allocations).
     *
     * @param {number} bgId
     * @param {number | Array<number | { depKind?: number, kind?: string, id?: number, resourceId?: number }>} depKeys
     * @returns {number}
     */
    recordDependencies(bgId, depKeys) {
      if (this._destroyed) return 0;
      this.unlinkDependencies(bgId);
      if (typeof depKeys === 'number') {
        if (Number.isFinite(depKeys) && depKeys >= BG_DEP_KEY_STRIDE) {
          const k = Math.floor(depKeys / BG_DEP_KEY_STRIDE);
          if (k >= 1 && k <= 6) {
            const rid = (depKeys - k * BG_DEP_KEY_STRIDE) >>> 0;
            return this._commitScratchDeps(bgId, pushBgDepPair(0, k, rid | 0));
          }
        }
        return 0;
      }
      if (!Array.isArray(depKeys) || depKeys.length === 0) return 0;
      let n = 0;
      for (let i = 0; i < depKeys.length; i += 1) {
        const raw = depKeys[i];
        if (typeof raw === 'number' && Number.isFinite(raw) && raw >= BG_DEP_KEY_STRIDE) {
          const k = Math.floor(raw / BG_DEP_KEY_STRIDE);
          if (k >= 1 && k <= 6) {
            const rid = (raw - k * BG_DEP_KEY_STRIDE) >>> 0;
            n = pushBgDepPair(n, k, rid | 0);
          }
        } else if (raw && typeof raw === 'object') {
          const rid =
            raw.resourceId !== undefined
              ? raw.resourceId >>> 0
              : raw.id !== undefined
                ? raw.id >>> 0
                : 0;
          if (rid > 0) {
            const k =
              typeof raw.depKind === 'number'
                ? raw.depKind
                : typeof raw.kind === 'string' && REGISTRY_KIND_TO_DEP_KIND[raw.kind] !== undefined
                  ? REGISTRY_KIND_TO_DEP_KIND[raw.kind]
                  : 0;
            if (k >= 1 && k <= 6) {
              n = pushBgDepPair(n, k, rid | 0);
            }
          }
        }
      }
      return this._commitScratchDeps(bgId, n);
    }

    /**
     * Zero-alloc dependency indexing directly from a binary `CREATE_BIND_GROUP2` packet payload.
     */
    recordDependenciesFromCreateBindGroup2(bgId, layoutId, view, payloadOffset, payloadBytes) {
      if (this._destroyed) return 0;
      this.unlinkDependencies(bgId);
      if (!view || payloadBytes < 16) return 0;
      const lid = (layoutId !== undefined ? layoutId : view.getUint32(payloadOffset + 4, true)) >>> 0;
      let n = lid > 0 ? pushBgDepPair(0, BG_DEP_KIND_LAYOUT, lid | 0) : 0;
      const count = view.getUint32(payloadOffset + 8, true);
      if (count <= MAX_CREATE_BIND_GROUP2_ENTRIES && 16 + count * 48 <= payloadBytes) {
        for (let i = 0; i < count; i += 1) {
          const eo = payloadOffset + 16 + i * 48;
          const entryType = view.getUint32(eo + 4, true);
          const resId = view.getUint32(eo + 8, true) >>> 0;
          if (resId === 0) continue;
          if (entryType === BIND_RESOURCE_TYPE_BUFFER) {
            n = pushBgDepPair(n, BG_DEP_KIND_BUFFER, resId | 0);
          } else if (entryType === BIND_RESOURCE_TYPE_TEXTURE_VIEW) {
            n = pushBgDepPair(n, BG_DEP_KIND_TEXTURE, resId | 0);
          } else if (entryType === BIND_RESOURCE_TYPE_SAMPLER) {
            n = pushBgDepPair(n, BG_DEP_KIND_SAMPLER, resId | 0);
          }
        }
      }
      return this._commitScratchDeps(bgId, n);
    }

    /**
     * Index numeric dependencies from a bind-group descriptor or stripped rebuild template.
     */
    recordDependenciesFromDescriptor(bgId, layoutId, resources) {
      if (this._destroyed) return 0;
      this.unlinkDependencies(bgId);
      let n = 0;
      if (layoutId > 0) {
        const lid = layoutId >>> 0;
        if (lid !== 0) n = pushBgDepPair(n, BG_DEP_KIND_LAYOUT, lid | 0);
      }
      if (Array.isArray(resources)) {
        for (let i = 0; i < resources.length; i += 1) {
          const r = resources[i];
          if (!r) continue;
          if (r.planeTextureId > 0) {
            const id = r.planeTextureId >>> 0;
            if (id !== 0) n = pushBgDepPair(n, BG_DEP_KIND_TEXTURE, id | 0);
          }
          if (r.bufferId > 0) {
            const id = r.bufferId >>> 0;
            if (id !== 0) n = pushBgDepPair(n, BG_DEP_KIND_BUFFER, id | 0);
          }
          if (r.samplerId > 0) {
            const id = r.samplerId >>> 0;
            if (id !== 0) n = pushBgDepPair(n, BG_DEP_KIND_SAMPLER, id | 0);
          }
        }
      }
      return this._commitScratchDeps(bgId, n);
    }

    _pruneLiveBindGroupById(bgId, resId, depKind, callback) {
      this.unlinkDependencies(bgId);
      const entry = this._entries.get(bgId);
      if (entry === undefined) {
        return 0;
      }
      this._entries.delete(bgId);
      if (this._tailId === bgId) {
        this._tailId = undefined;
      }
      const stat = this._layoutStats.get(entry.layoutId);
      if (stat) {
        if (stat.live > 0) {
          stat.live -= 1;
        }
        stat.evicted += 1;
      }
      this._pruned += 1;
      if (callback !== null) {
        callback(bgId, entry.layoutId, resId, depKind);
      }
      return 1;
    }

    _pruneByKindAndId(depKind, resId, callback) {
      const map = this._depToBgsByKind[depKind];
      if (!map || map.size === 0) return 0;
      const resKey = resId | 0;
      const stored = map.get(resKey);
      if (stored === undefined) return 0;
      map.delete(resKey);
      this._depCount -= 1;
      if (typeof stored === 'number') {
        return this._pruneLiveBindGroupById(stored, resId, depKind, callback);
      }
      let pruned = 0;
      for (const bgId of stored) {
        pruned += this._pruneLiveBindGroupById(bgId, resId, depKind, callback);
      }
      stored.clear();
      if (this._depSetPool.length < BG_DEP_POOL_MAX_SETS) {
        this._depSetPool.push(stored);
      }
      return pruned;
    }

    /**
     * Immediately prune all live bind groups referencing `resourceId` (for a specific
     * `BG_DEP_KIND_*`, or across all kinds when `depKind === BG_DEP_KIND_ALL`).
     *
     * @param {number} resourceId
     * @param {number} [depKind=0]
     * @param {((bgId: number, layoutId: number, resId: number, depKind: number) => void) | null} [onPruneOverride]
     * @returns {number} Number of live bind groups pruned
     */
    pruneByResource(resourceId, depKind = BG_DEP_KIND_ALL, onPruneOverride = null) {
      if (this._destroyed || this._depCount === 0) return 0;
      const id = resourceId >>> 0;
      if (id === 0) return 0;
      const cb = typeof onPruneOverride === 'function' ? onPruneOverride : this._onPrune;
      if (depKind !== BG_DEP_KIND_ALL) {
        let total = this._pruneByKindAndId(depKind, id, cb);
        if (depKind === BG_DEP_KIND_TEXTURE_VIEW) {
          total += this._pruneByKindAndId(BG_DEP_KIND_TEXTURE, id, cb);
        } else if (depKind === BG_DEP_KIND_TEXTURE) {
          total += this._pruneByKindAndId(BG_DEP_KIND_TEXTURE_VIEW, id, cb);
        }
        return total;
      }
      return (
        this._pruneByKindAndId(BG_DEP_KIND_BUFFER, id, cb) +
        this._pruneByKindAndId(BG_DEP_KIND_TEXTURE, id, cb) +
        this._pruneByKindAndId(BG_DEP_KIND_SAMPLER, id, cb) +
        this._pruneByKindAndId(BG_DEP_KIND_LAYOUT, id, cb) +
        this._pruneByKindAndId(BG_DEP_KIND_PIPELINE, id, cb) +
        this._pruneByKindAndId(BG_DEP_KIND_TEXTURE_VIEW, id, cb)
      );
    }

    /**
     * Record explicit guest DestroyResource for `id`.
     * Also immediately prunes any other live bind groups referencing resource `id`.
     *
     * @param {number} id
     * @returns {boolean}
     */
    recordDestroy(id) {
      const hadEvicted = this._evictedIds.delete(id);
      this._prunedRebuildDescriptors.delete(id);
      this.unlinkDependencies(id);
      const entry = this._entries.get(id);
      let hadEntry = false;
      if (entry !== undefined) {
        hadEntry = true;
        this._entries.delete(id);
        if (this._tailId === id) {
          this._tailId = undefined;
        }
        const stat = this._layoutStats.get(entry.layoutId);
        if (stat && stat.live > 0) {
          stat.live -= 1;
        }
      }
      if (this._depCount > 0) {
        this.pruneByResource(id, BG_DEP_KIND_ALL);
      }
      return hadEntry || hadEvicted;
    }

    /**
     * End-of-frame budget enforcement.
     * Evicts oldest bind groups untouched for `> minIdleFrames` when live count exceeds `maxLive`,
     * ONLY if `canEvict(id)` returns true (confirming a retained replay payload exists).
     *
     * @param {number} currentFrame
     * @param {{
     *   maxLive?: number,
     *   minIdleFrames?: number,
     *   canEvict?: (id: number, layoutId: number) => boolean,
     *   onEvict?: (id: number, layoutId: number) => void,
     *   reuseResult?: boolean,
     * }} [opts]
     * @returns {{ evictedCount: number, remainingLive: number, skippedNoReplay: number }}
     */
    evictOverBudget(currentFrame, opts = null) {
      const reuse = Boolean(opts && opts.reuseResult === true);
      const out = reuse
        ? this._evictResultScratch
        : { evictedCount: 0, remainingLive: 0, skippedNoReplay: 0 };
      out.evictedCount = 0;
      out.skippedNoReplay = 0;

      if (this._destroyed) {
        out.remainingLive = 0;
        return out;
      }

      const targetMax =
        opts && typeof opts.maxLive === 'number' && Number.isFinite(opts.maxLive) && opts.maxLive >= 0
          ? Math.floor(opts.maxLive)
          : this._budget;

      const currentLive = this._entries.size;
      if (currentLive <= targetMax) {
        out.remainingLive = currentLive;
        return out;
      }

      const frameNow = this._noteFrame(currentFrame);
      const idleThreshold =
        opts &&
        typeof opts.minIdleFrames === 'number' &&
        Number.isFinite(opts.minIdleFrames) &&
        opts.minIdleFrames >= 0
          ? Math.floor(opts.minIdleFrames)
          : this._minIdleFrames;
      const canEvict = opts && typeof opts.canEvict === 'function' ? opts.canEvict : null;
      const onEvict = opts && typeof opts.onEvict === 'function' ? opts.onEvict : null;

      this._evictionPasses += 1;
      const pass = this._evictionPasses;
      let evictedCount = 0;
      let skippedNoReplay = 0;

      // Map order is creation / requeue order, not last use (touch does not reorder). A recently
      // used entry is moved to the tail once per pass; reaching one already moved means every
      // remaining entry was requeued this pass.
      for (const [id, entry] of this._entries) {
        if (this._entries.size <= targetMax) {
          break;
        }
        const idleFrames = frameNow - entry.lastUseFrame;
        if (idleFrames <= idleThreshold) {
          if (!this._framesMonotonic) {
            continue;
          }
          if (entry.requeuePass === pass) {
            break;
          }
          entry.requeuePass = pass;
          this._entries.delete(id);
          this._entries.set(id, entry);
          continue;
        }
        if (canEvict !== null && !canEvict(id, entry.layoutId)) {
          skippedNoReplay += 1;
          continue;
        }

        this._entries.delete(id);
        this.unlinkDependencies(id);
        if (this._tailId === id) {
          this._tailId = undefined;
        }
        this._evictedIds.delete(id);
        this._evictedIds.set(id, entry.layoutId);
        while (this._evictedIds.size > this._maxEvictedIds) {
          const oldestEvicted = this._evictedIds.keys().next().value;
          if (oldestEvicted === undefined) break;
          this._evictedIds.delete(oldestEvicted);
        }

        const stat = this._layoutStats.get(entry.layoutId);
        if (stat) {
          if (stat.live > 0) {
            stat.live -= 1;
          }
          stat.evicted += 1;
        }
        this._evicted += 1;
        evictedCount += 1;

        if (onEvict !== null) {
          onEvict(id, entry.layoutId);
        }
      }

      this._skippedNoReplay += skippedNoReplay;
      out.evictedCount = evictedCount;
      out.remainingLive = this._entries.size;
      out.skippedNoReplay = skippedNoReplay;
      return out;
    }

    /**
     * Return top layouts ordered by live bind-group count descending, then peakLive, then layoutId.
     *
     * @param {number} [limit]
     * @returns {Array<{ layoutId: number, live: number, peakLive: number, evicted: number, recreated: number }>}
     */
    getTopLayouts(limit = this._topLayoutsLimit) {
      const cap = Math.max(1, sanitizeNonNegativeInt(limit, this._topLayoutsLimit));
      if (this._layoutStats.size === 0) {
        return [];
      }
      const list = [];
      for (const stat of this._layoutStats.values()) {
        if (stat.live > 0 || stat.evicted > 0 || stat.recreated > 0) {
          list.push({
            layoutId: stat.layoutId,
            live: stat.live,
            peakLive: stat.peakLive,
            evicted: stat.evicted,
            recreated: stat.recreated,
          });
        }
      }
      list.sort((a, b) => {
        if (b.live !== a.live) return b.live - a.live;
        if (b.peakLive !== a.peakLive) return b.peakLive - a.peakLive;
        if (b.evicted !== a.evicted) return b.evicted - a.evicted;
        return a.layoutId - b.layoutId;
      });
      if (list.length > cap) {
        list.length = cap;
      }
      return list;
    }

    /**
     * Return a sanitized diagnostic snapshot.
     *
     * @param {number} [topLimit]
     */
    getStats(topLimit = this._topLayoutsLimit) {
      return {
        budget: this._budget,
        minIdleFrames: this._minIdleFrames,
        live: this._entries.size,
        peakLive: this._peakLive,
        evicted: this._evicted,
        pruned: this._pruned,
        recreated: this._recreated,
        evictedPendingCount: this._evictedIds.size,
        trackedDependencies: this._depCount,
        prunedRebuildDescriptors: this._prunedRebuildDescriptors.size,
        evictionPasses: this._evictionPasses,
        skippedNoReplay: this._skippedNoReplay,
        topLayouts: this.getTopLayouts(topLimit),
      };
    }

    /**
     * Clear live tracking state (e.g. on device loss/rebind). Pass `{ resetCounters: true }` to
     * also zero cumulative telemetry counters.
     *
     * @param {{ resetCounters?: boolean }} [options]
     */
    reset(options = null) {
      this._entries.clear();
      this._evictedIds.clear();
      this._bgToDeps.clear();
      for (let k = 1; k <= 6; k += 1) this._depToBgsByKind[k].clear();
      this._depCount = 0;
      this._depSetPool.length = 0;
      this._depListPool.length = 0;
      this._prunedRebuildDescriptors.clear();
      this._tailId = undefined;
      this._maxSeenFrame = -Infinity;
      this._framesMonotonic = true;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._layoutStats.clear();
        this._peakLive = 0;
        this._evicted = 0;
        this._pruned = 0;
        this._recreated = 0;
        this._evictionPasses = 0;
        this._skippedNoReplay = 0;
      } else {
        for (const stat of this._layoutStats.values()) {
          stat.live = 0;
        }
      }
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this._entries.clear();
      this._evictedIds.clear();
      this._bgToDeps.clear();
      for (let k = 1; k <= 6; k += 1) this._depToBgsByKind[k].clear();
      this._depCount = 0;
      this._depSetPool.length = 0;
      this._depListPool.length = 0;
      this._prunedRebuildDescriptors.clear();
      this._layoutStats.clear();
      this._onPrune = null;
      this._tailId = undefined;
    }
  }

  const REMAPPED_BIND_GROUP_ESTIMATED_BYTES = 512;
  const PRESENTX_BIND_GROUP_ESTIMATED_BYTES = 512;

  function createWgpuBindGroupBudget(options) {
    return new WgpuBindGroupBudget(options);
  }

  function stripDescriptorForPrunedRebuild(desc, fromResourcePrune) {
    if (!desc || typeof desc !== 'object' || !Array.isArray(desc.resources)) {
      return null;
    }
    const srcRes = desc.resources;
    const resources = new Array(srcRes.length);
    for (let i = 0; i < srcRes.length; i += 1) {
      const r = srcRes[i];
      if (!r) {
        resources[i] = null;
        continue;
      }
      const br = r.boundResource;
      const isBufBound = !r.entryUsedDummy && br && typeof br === 'object' && br.buffer !== undefined;
      resources[i] = {
        binding: r.binding,
        kind: r.kind,
        planeTextureId:
          Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 ? r.planeTextureId : 0,
        viewDesc: r.viewDesc || null,
        bufferId: Number.isInteger(r.bufferId) && r.bufferId > 0 ? r.bufferId : 0,
        bufferOffset: isBufBound && typeof br.offset === 'number' ? br.offset : 0,
        bufferSize: isBufBound && typeof br.size === 'number' ? br.size : null,
        samplerId: Number.isInteger(r.samplerId) && r.samplerId > 0 ? r.samplerId : 0,
        hasDynamicOffset: Boolean(r.hasDynamicOffset),
        dynamicOffsetIndex: Number.isInteger(r.dynamicOffsetIndex) ? r.dynamicOffsetIndex : -1,
        comparison: r.comparison,
        bufferUsage: r.bufferUsage,
        textureUsage: r.textureUsage,
        textureFormat: r.textureFormat,
        viewDimension: r.viewDimension,
        textureDimension: r.textureDimension,
        depthOrArrayLayers: r.depthOrArrayLayers,
        multisampled: r.multisampled,
      };
    }
    let dynamicSlotMeta = null;
    if (Array.isArray(desc.dynamicSlotMeta)) {
      dynamicSlotMeta = new Array(desc.dynamicSlotMeta.length);
      for (let i = 0; i < desc.dynamicSlotMeta.length; i += 1) {
        const s = desc.dynamicSlotMeta[i];
        dynamicSlotMeta[i] = s ? { ...s } : null;
      }
    }
    return {
      id: desc.id,
      layoutId: desc.layoutId || 0,
      hasRtArenaBindings: Boolean(desc.hasRtArenaBindings),
      overLimits: Boolean(desc.overLimits),
      dynamicSlotMeta,
      resources,
      _fromResourcePrune: Boolean(fromResourcePrune),
    };
  }

  function findLayoutEntryForBindingInRecord(layoutRec, binding) {
    if (!layoutRec) return null;
    if (layoutRec.entryByBinding && typeof layoutRec.entryByBinding.get === 'function') {
      const direct = layoutRec.entryByBinding.get(binding);
      if (direct) return direct;
    }
    if (Array.isArray(layoutRec.entries)) {
      for (let i = 0; i < layoutRec.entries.length; i += 1) {
        const le = layoutRec.entries[i];
        if (!le) continue;
        if (le.binding === binding) return le;
        if (
          le.bindingArraySize >= 1 &&
          binding >= le.binding &&
          binding < le.binding + le.bindingArraySize
        ) {
          return le;
        }
      }
    }
    return null;
  }

  function rebuildBindGroupFromPrunedDescriptor(processor, rs, bindGroupId, template) {
    if (!processor || !rs || !template || !Array.isArray(template.resources)) {
      return false;
    }
    const layoutId = template.layoutId || 0;
    const layoutRec =
      layoutId > 0 && rs.bindGroupLayouts ? rs.bindGroupLayouts.get(layoutId) || null : null;
    if (!layoutRec) {
      return false;
    }
    const srcRes = template.resources;
    const dynamicSlotMeta = Array.isArray(template.dynamicSlotMeta)
      ? template.dynamicSlotMeta.map((s) => (s ? { ...s } : null))
      : null;

    if (template.overLimits || !layoutRec.layout) {
      const restoredResources = [];
      for (let i = 0; i < srcRes.length; i += 1) {
        const r = srcRes[i];
        if (!r) continue;
        const le = findLayoutEntryForBindingInRecord(layoutRec, r.binding);
        let resObj = null;
        let isDummy = true;
        let texObj = null;
        let bufObj = null;
        if (r.planeTextureId > 0) {
          const liveTex = processor.textures ? processor.textures.get(r.planeTextureId) : null;
          if (liveTex && liveTex.destroyed !== true && typeof rs._textureView === 'function') {
            const view = rs._textureView(r.planeTextureId, r.viewDesc || undefined);
            if (view && view.destroyed !== true) {
              resObj = view;
              texObj = liveTex;
              isDummy = false;
            }
          }
        } else if (r.bufferId > 0) {
          const liveBuf = processor.buffers ? processor.buffers.get(r.bufferId) : null;
          if (liveBuf && liveBuf.destroyed !== true) {
            const bindingObj = { buffer: liveBuf, offset: r.bufferOffset || 0 };
            if (typeof r.bufferSize === 'number') bindingObj.size = r.bufferSize;
            resObj = bindingObj;
            bufObj = liveBuf;
            isDummy = false;
          }
        } else if (r.samplerId > 0) {
          const liveSmp = processor.samplers ? processor.samplers.get(r.samplerId) : null;
          if (liveSmp && liveSmp.destroyed !== true) {
            resObj = liveSmp;
            isDummy = false;
          }
        }
        if (!resObj && le && typeof rs._fallbackResourceForLayoutEntry === 'function') {
          resObj = rs._fallbackResourceForLayoutEntry(le, true, r.binding);
        }
        if (!resObj) continue;
        const entry = {
          binding: r.binding,
          kind: r.kind,
          resource: resObj,
          boundResource: resObj,
          isDummy,
          entryUsedDummy: isDummy,
        };
        if (r.planeTextureId > 0) {
          entry.planeTextureId = r.planeTextureId;
          entry.textureObj = texObj;
          if (r.viewDesc) entry.viewDesc = r.viewDesc;
        }
        if (r.bufferId > 0) {
          entry.bufferId = r.bufferId;
          entry.bufferObj = bufObj;
          if (r.hasDynamicOffset) {
            entry.hasDynamicOffset = true;
            entry.dynamicOffsetIndex = r.dynamicOffsetIndex;
          }
        }
        if (r.samplerId > 0) entry.samplerId = r.samplerId;
        if (r.comparison !== undefined) entry.comparison = r.comparison;
        if (r.bufferUsage !== undefined) entry.bufferUsage = r.bufferUsage;
        if (r.textureUsage !== undefined) entry.textureUsage = r.textureUsage;
        if (r.textureFormat !== undefined) entry.textureFormat = r.textureFormat;
        if (r.viewDimension !== undefined) entry.viewDimension = r.viewDimension;
        if (r.textureDimension !== undefined) entry.textureDimension = r.textureDimension;
        if (r.depthOrArrayLayers !== undefined) entry.depthOrArrayLayers = r.depthOrArrayLayers;
        if (r.multisampled !== undefined) entry.multisampled = r.multisampled;
        restoredResources.push(entry);
      }
      if (rs.bindGroupDescriptors) {
        rs.bindGroupDescriptors.set(bindGroupId, {
          id: bindGroupId,
          layoutId,
          resources: restoredResources,
          hasRtArenaBindings: template.hasRtArenaBindings,
          dynamicSlotMeta,
          overLimits: true,
        });
      }
      if (typeof rs._invalidateRemappedBindGroupsForBindGroup === 'function') {
        rs._invalidateRemappedBindGroupsForBindGroup(bindGroupId);
      }
      return true;
    }

    const device = rs.device || processor.device;
    if (!device || typeof device.createBindGroup !== 'function') {
      return false;
    }
    const entries = new Array(srcRes.length);
    const rebuiltResources = new Array(srcRes.length);
    for (let i = 0; i < srcRes.length; i += 1) {
      const r = srcRes[i];
      if (!r) return false;
      const le = findLayoutEntryForBindingInRecord(layoutRec, r.binding);
      let nextRes = null;
      let isDummy = false;
      let isTwinView = false;
      let texObj = undefined;
      let bufObj = undefined;
      let liveBufSize = null;

      if (r.planeTextureId > 0) {
        const liveTex = processor.textures ? processor.textures.get(r.planeTextureId) : null;
        if (liveTex && liveTex.destroyed !== true && typeof rs._textureView === 'function') {
          const twins =
            (rs && rs._textureTwins) ||
            (processor && processor._textureTwins) ||
            null;
          const leTex = le && le.texture ? le.texture : null;
          const expectedSampleType = (leTex && leTex.sampleType) || 'float';
          const liveMeta =
            (rs && rs.textureMeta && rs.textureMeta.get(r.planeTextureId)) ||
            (processor._textureMeta && processor._textureMeta.get(r.planeTextureId)) ||
            null;
          const liveFmt =
            (liveMeta && liveMeta.format) ||
            (liveTex && liveTex.format) ||
            r.textureFormat ||
            null;
          const rebuildNeedsTwin = Boolean(
            twins &&
              typeof twins.getOrCreateTwinView === 'function' &&
              leTex &&
              !leTex.multisampled &&
              (expectedSampleType === 'float' || expectedSampleType === 'depth') &&
              liveFmt &&
              twins.canCreateTwinForFormat(liveFmt, liveFmt, expectedSampleType)
          );
          const view = rebuildNeedsTwin
            ? twins.getOrCreateTwinView(
                r.planeTextureId,
                liveTex,
                liveMeta,
                r.viewDesc || undefined,
                expectedSampleType
              )
            : rs._textureView(r.planeTextureId, r.viewDesc || undefined);
          if (view && view.destroyed !== true) {
            nextRes = view;
            texObj = liveTex;
            isDummy = false;
            isTwinView = rebuildNeedsTwin;
          } else {
            rs._packetError = null;
          }
        }
        if (!nextRes && le && typeof rs._fallbackResourceForLayoutEntry === 'function') {
          nextRes = rs._fallbackResourceForLayoutEntry(le, true, r.binding);
          texObj = liveTex && liveTex.destroyed !== true ? undefined : null;
          isDummy = true;
        }
      } else if (r.bufferId > 0) {
        const liveBuf = processor.buffers ? processor.buffers.get(r.bufferId) : null;
        if (liveBuf && liveBuf.destroyed !== true) {
          const prevOff = r.bufferOffset || 0;
          liveBufSize = typeof liveBuf.size === 'number' ? liveBuf.size : null;
          if (liveBufSize === null || prevOff < liveBufSize) {
            const bindingObj = { buffer: liveBuf, offset: prevOff };
            if (typeof r.bufferSize === 'number') {
              bindingObj.size =
                liveBufSize !== null
                  ? Math.min(r.bufferSize, liveBufSize - prevOff)
                  : r.bufferSize;
            }
            nextRes = bindingObj;
            bufObj = liveBuf;
            isDummy = false;
            if (dynamicSlotMeta && r.dynamicOffsetIndex >= 0 && dynamicSlotMeta[r.dynamicOffsetIndex]) {
              const slot = dynamicSlotMeta[r.dynamicOffsetIndex];
              slot.baseOffset = prevOff;
              slot.bindingSize =
                typeof bindingObj.size === 'number'
                  ? bindingObj.size
                  : liveBufSize !== null
                    ? liveBufSize - prevOff
                    : slot.bindingSize;
              slot.bufferSize = liveBufSize;
              slot.isDummy = false;
            }
          }
        }
        if (!nextRes && le && typeof rs._fallbackResourceForLayoutEntry === 'function') {
          nextRes = rs._fallbackResourceForLayoutEntry(le, true, r.binding);
          bufObj = liveBuf && liveBuf.destroyed !== true ? undefined : null;
          isDummy = true;
          if (dynamicSlotMeta && r.dynamicOffsetIndex >= 0 && dynamicSlotMeta[r.dynamicOffsetIndex]) {
            dynamicSlotMeta[r.dynamicOffsetIndex].isDummy = true;
          }
        }
      } else if (r.samplerId > 0) {
        const liveSmp = processor.samplers ? processor.samplers.get(r.samplerId) : null;
        if (liveSmp && liveSmp.destroyed !== true) {
          nextRes = liveSmp;
          isDummy = false;
        } else if (le && typeof rs._fallbackResourceForLayoutEntry === 'function') {
          nextRes = rs._fallbackResourceForLayoutEntry(le, true, r.binding);
          isDummy = true;
        }
      } else if (le && typeof rs._fallbackResourceForLayoutEntry === 'function') {
        nextRes = rs._fallbackResourceForLayoutEntry(le, true, r.binding);
        isDummy = true;
      }

      if (!nextRes) {
        return false;
      }
      entries[i] = { binding: r.binding, resource: nextRes };
      const descEntry = {
        binding: r.binding,
        kind: r.kind,
        resource: nextRes,
        boundResource: nextRes,
        isDummy,
        entryUsedDummy: isDummy,
      };
      if (r.planeTextureId > 0) {
        descEntry.planeTextureId = r.planeTextureId;
        descEntry.textureObj = texObj;
        if (r.viewDesc) descEntry.viewDesc = r.viewDesc;
        if (isTwinView) descEntry.isTwinView = true;
      }
      if (r.bufferId > 0) {
        descEntry.bufferId = r.bufferId;
        descEntry.bufferObj = bufObj;
        if (liveBufSize !== null) descEntry.bufferSize = liveBufSize;
        if (r.hasDynamicOffset) {
          descEntry.hasDynamicOffset = true;
          descEntry.dynamicOffsetIndex = r.dynamicOffsetIndex;
        }
      }
      if (r.samplerId > 0) descEntry.samplerId = r.samplerId;
      if (r.comparison !== undefined) descEntry.comparison = r.comparison;
      if (r.bufferUsage !== undefined) descEntry.bufferUsage = r.bufferUsage;
      if (r.textureUsage !== undefined) descEntry.textureUsage = r.textureUsage;
      if (r.textureFormat !== undefined) descEntry.textureFormat = r.textureFormat;
      if (r.viewDimension !== undefined) descEntry.viewDimension = r.viewDimension;
      if (r.textureDimension !== undefined) descEntry.textureDimension = r.textureDimension;
      if (r.depthOrArrayLayers !== undefined) descEntry.depthOrArrayLayers = r.depthOrArrayLayers;
      if (r.multisampled !== undefined) descEntry.multisampled = r.multisampled;
      rebuiltResources[i] = descEntry;
    }

    let rebuilt = null;
    const bgc = typeof globalThis !== 'undefined' ? globalThis.PlayGta6BindGroupCreateCounters : null;
    try {
      rebuilt = device.createBindGroup({ layout: layoutRec.layout, entries });
      if (bgc) bgc.bump(device, bgc.SITE.BUDGET_REBUILD);
    } catch (_err) {
      if (Array.isArray(layoutRec.entries) && typeof rs._buildAllDummyEntriesForLayout === 'function') {
        try {
          const fallbackEntries = rs._buildAllDummyEntriesForLayout(layoutRec.entries, layoutId);
          rebuilt = device.createBindGroup({ layout: layoutRec.layout, entries: fallbackEntries });
          if (bgc) bgc.bump(device, bgc.SITE.BUDGET_REBUILD);
          if (dynamicSlotMeta) {
            for (let di = 0; di < dynamicSlotMeta.length; di += 1) {
              if (dynamicSlotMeta[di]) dynamicSlotMeta[di].isDummy = true;
            }
          }
        } catch (_err2) {
          return false;
        }
      } else {
        return false;
      }
    }
    if (!rebuilt) {
      return false;
    }
    processor.bindGroups.set(bindGroupId, rebuilt);
    if (rs.bindGroupDescriptors) {
      rs.bindGroupDescriptors.set(bindGroupId, {
        id: bindGroupId,
        layoutId,
        layout: layoutRec.layout,
        device,
        deviceGen:
          typeof rs._cachedDeviceGeneration === 'number' ? rs._cachedDeviceGeneration : 0,
        resources: rebuiltResources,
        hasRtArenaBindings: template.hasRtArenaBindings,
        dynamicSlotMeta,
      });
    }
    if (typeof rs._invalidateRemappedBindGroupsForBindGroup === 'function') {
      rs._invalidateRemappedBindGroupsForBindGroup(bindGroupId);
    }
    if (template._fromResourcePrune && rs.telemetry) {
      rs.telemetry.staleBindGroupRebuilds = (rs.telemetry.staleBindGroupRebuilds || 0) + 1;
    }
    return true;
  }

  function ensureRegistryInvalidationWired(processor) {
    if (!processor) return;
    const reg = processor.resourceRegistry || null;
    if (processor._bgBudgetRegistryWired === reg) {
      return;
    }
    if (
      processor._bgBudgetRegistryWired &&
      processor._bgBudgetRegistryListener &&
      typeof processor._bgBudgetRegistryWired.removeResourceInvalidationListener === 'function'
    ) {
      processor._bgBudgetRegistryWired.removeResourceInvalidationListener(
        processor._bgBudgetRegistryListener
      );
    }
    processor._bgBudgetRegistryWired = reg;
    if (reg && typeof reg.addResourceInvalidationListener === 'function') {
      if (!processor._bgBudgetRegistryListener) {
        processor._bgBudgetRegistryListener = (kind, handle, _resource, reason) => {
          const budget = processor._bindGroupBudget;
          if (!budget || budget.destroyed || budget.trackedDependencyCount === 0) {
            return;
          }
          const depKind = REGISTRY_KIND_TO_DEP_KIND[kind];
          if (depKind === undefined) {
            return;
          }
          if (
            reason === 'retire' ||
            reason === 'destroy' ||
            reason === 'evict' ||
            reason === 'recreate' ||
            reason === 'register'
          ) {
            budget.pruneByResource(handle, depKind);
          }
        };
      }
      reg.addResourceInvalidationListener(processor._bgBudgetRegistryListener);
    }
  }

  /**
   * Processor-level wiring helper: initialize `WgpuBindGroupBudget` and zero-alloc end-of-frame
   * eviction options on a `WgpuCommandProcessor` instance.
   */
  function attachBindGroupBudgetToProcessor(processor, options, memoryProfile) {
    const opts = options && typeof options === 'object' ? options : {};
    processor._hasExplicitLiveBindGroupBudget =
      opts.maxLiveBindGroups !== undefined || opts.liveBindGroupBudget !== undefined;
    processor._recreatingEvictedBindGroupId = -1;
    processor._bgBudgetRegistryWired = null;
    processor._bgBudgetRegistryListener = null;
    if (processor._bgBudgetDestroyHooksWrapped) {
      if (typeof processor._bgBudgetOrigDestroyBufferIfPresent === 'function') {
        processor._destroyBufferIfPresent = processor._bgBudgetOrigDestroyBufferIfPresent;
      }
      if (typeof processor._bgBudgetOrigDestroyTextureIfPresent === 'function') {
        processor._destroyTextureIfPresent = processor._bgBudgetOrigDestroyTextureIfPresent;
      }
      processor._bgBudgetOrigDestroyBufferIfPresent = null;
      processor._bgBudgetOrigDestroyTextureIfPresent = null;
      processor._bgBudgetDestroyHooksWrapped = false;
    }
    if (opts.bindGroupBudget && typeof opts.bindGroupBudget === 'object') {
      processor._bindGroupBudget = opts.bindGroupBudget;
    } else {
      const bgOpts =
        opts.bindGroupBudgetOptions && typeof opts.bindGroupBudgetOptions === 'object'
          ? { ...opts.bindGroupBudgetOptions }
          : {};
      if (bgOpts.memoryProfile === undefined) bgOpts.memoryProfile = memoryProfile;
      if (opts.maxLiveBindGroups !== undefined) bgOpts.maxLiveBindGroups = opts.maxLiveBindGroups;
      else if (opts.liveBindGroupBudget !== undefined) bgOpts.maxLiveBindGroups = opts.liveBindGroupBudget;
      if (opts.bindGroupMinIdleFrames !== undefined) bgOpts.minIdleFrames = opts.bindGroupMinIdleFrames;
      processor._bindGroupBudget = new WgpuBindGroupBudget(bgOpts);
    }
    processor.bindGroupBudget = processor._bindGroupBudget;

    const releaseLiveBindGroup = (id, stashTemplateIfNeeded, fromResourcePrune, prunedResId, prunedDepKind) => {
      const evictedBg = processor.bindGroups.get(id);
      if (processor._bgTrace && evictedBg) processor._bgTrace.noteWorkerEvict(id, fromResourcePrune, processor);
      processor.bindGroups.delete(id);
      const rs = processor._getRenderStateExtension();
      if (rs) {
        if (rs.bindGroupDescriptors) {
          if (stashTemplateIfNeeded) {
            const desc = rs.bindGroupDescriptors.get(id);
            const layoutDestroyed =
              fromResourcePrune &&
              prunedDepKind === BG_DEP_KIND_LAYOUT &&
              desc &&
              desc.layoutId === prunedResId;
            if (
              desc &&
              !layoutDestroyed &&
              desc.layoutId > 0 &&
              rs.bindGroupLayouts &&
              rs.bindGroupLayouts.has(desc.layoutId)
            ) {
              const template = stripDescriptorForPrunedRebuild(desc, fromResourcePrune);
              if (template) {
                processor._bindGroupBudget.setPrunedRebuildDescriptor(id, template);
                if (fromResourcePrune) {
                  processor._bindGroupBudget.markPrunedEvicted(id, desc.layoutId);
                }
              }
            }
          }
          if (typeof rs.bindGroupDescriptors.delete === 'function') {
            rs.bindGroupDescriptors.delete(id);
          }
        }
        if (
          evictedBg &&
          rs._v2BindGroupDedupCache &&
          typeof rs._v2BindGroupDedupCache.deleteByBindGroup === 'function'
        ) {
          rs._v2BindGroupDedupCache.deleteByBindGroup(evictedBg);
        }
        if (typeof rs._invalidateRemappedBindGroupsForBindGroup === 'function') {
          rs._invalidateRemappedBindGroupsForBindGroup(id);
        }
      }
    };

    if (typeof processor._bindGroupBudget.setPruneHandler === 'function') {
      processor._bindGroupBudget.setPruneHandler((bgId, _layoutId, resId, depKind) => {
        releaseLiveBindGroup(bgId, true, true, resId, depKind);
      });
    }

    processor._bindGroupBudgetEvictOpts = {
      reuseResult: true,
      canEvict: (id) => {
        if (
          processor._resourceReplayEnabled &&
          processor._deviceRecovery &&
          processor._deviceRecovery.hasReplayBindGroup(processor, id)
        ) {
          return true;
        }
        const rs = processor._getRenderStateExtension();
        if (
          processor._bindGroupBudget._maxPrunedRebuildDescriptors > 0 &&
          rs &&
          rs.bindGroupDescriptors &&
          rs.bindGroupDescriptors.has(id)
        ) {
          return true;
        }
        const liveBg = processor.bindGroups.get(id);
        if (!liveBg || liveBg.destroyed === true) {
          return true;
        }
        const meta = processor._bindGroupMeta && processor._bindGroupMeta.get(id);
        if (meta && !meta.isV2 && Array.isArray(meta.entries) && meta.entries.length === 0) {
          return true;
        }
        return false;
      },
      onEvict: (id) => {
        // Always stash a GPU-object-free rebuild template when the descriptor exists so later
        // _replayLog trims or oldest-entry evictions never orphan an already-evicted bind group.
        releaseLiveBindGroup(id, true, false, 0, BG_DEP_KIND_ALL);
      },
    };
    if (
      !processor._bgBudgetDestroyHooksWrapped &&
      typeof processor._destroyBufferIfPresent === 'function'
    ) {
      const origDestroyBufferIfPresent = processor._destroyBufferIfPresent;
      processor._bgBudgetOrigDestroyBufferIfPresent = origDestroyBufferIfPresent;
      processor._destroyBufferIfPresent = function bgBudgetDestroyBufferIfPresent(id) {
        const res = origDestroyBufferIfPresent.apply(this, arguments);
        const budget = this._bindGroupBudget;
        if (budget && !budget.destroyed && budget.trackedDependencyCount > 0) {
          budget.pruneByResource(id, BG_DEP_KIND_BUFFER);
        }
        return res;
      };
    }
    if (
      !processor._bgBudgetDestroyHooksWrapped &&
      typeof processor._destroyTextureIfPresent === 'function'
    ) {
      const origDestroyTextureIfPresent = processor._destroyTextureIfPresent;
      processor._bgBudgetOrigDestroyTextureIfPresent = origDestroyTextureIfPresent;
      processor._destroyTextureIfPresent = function bgBudgetDestroyTextureIfPresent(id) {
        const res = origDestroyTextureIfPresent.apply(this, arguments);
        const budget = this._bindGroupBudget;
        if (budget && !budget.destroyed && budget.trackedDependencyCount > 0) {
          budget.pruneByResource(id, BG_DEP_KIND_TEXTURE);
        }
        return res;
      };
    }
    processor._bgBudgetDestroyHooksWrapped = true;
    ensureRegistryInvalidationWired(processor);
    return processor._bindGroupBudget;
  }

  function replayBindGroupEntryForBind(processor, budget, bindGroupId, entry) {
    if (!entry || !processor._deviceRecovery) {
      return false;
    }
    const prevRecreating = processor._recreatingEvictedBindGroupId;
    processor._recreatingEvictedBindGroupId = bindGroupId;
    const bgc = typeof globalThis !== 'undefined' ? globalThis.PlayGta6BindGroupCreateCounters : null;
    const prevReplayCtx = bgc ? bgc.setReplayContext(processor.device, bgc.REPLAY_CTX_BUDGET) : 0;
    let ok = false;
    try {
      processor._deviceRecovery.runSyncReplayChunk(processor, () => {
        ok = processor._deviceRecovery.replayOneEntry(processor, entry);
      });
    } finally {
      if (bgc) bgc.setReplayContext(processor.device, prevReplayCtx);
      processor._recreatingEvictedBindGroupId = prevRecreating;
    }
    const rs = processor._getRenderStateExtension();
    const isNowPresent =
      processor.bindGroups.has(bindGroupId) ||
      Boolean(rs && rs.bindGroupDescriptors && rs.bindGroupDescriptors.has(bindGroupId));
    if (!ok && !isNowPresent) {
      return false;
    }
    const meta = processor._bindGroupMeta && processor._bindGroupMeta.get(bindGroupId);
    const layoutId =
      meta && typeof meta.layoutId === 'number'
        ? meta.layoutId
        : budget.getEvictedLayoutId(bindGroupId);
    budget.recordRecreated(bindGroupId, layoutId, processor.frameCount);
    if (processor._bgTrace) processor._bgTrace.noteRebuild(bindGroupId, true, processor);
    if (
      entry.opcode === 32 &&
      entry.payload &&
      entry.payload.byteLength >= 16 &&
      typeof budget.recordDependenciesFromCreateBindGroup2 === 'function'
    ) {
      const pView = new DataView(
        entry.payload.buffer,
        entry.payload.byteOffset,
        entry.payload.byteLength
      );
      budget.recordDependenciesFromCreateBindGroup2(
        bindGroupId,
        layoutId,
        pView,
        0,
        entry.payload.byteLength
      );
    }
    return true;
  }

  /**
   * Transparently recreate an evicted or resource-pruned GPUBindGroup from its retained
   * `_replayLog` payload or GPU-object-free rebuild template right before
   * `SetBindGroup` / `SetBindGroup2` resolves `processor.bindGroups.get(id)`.
   */
  function ensureBindGroupLiveForBind(processor, bindGroupId) {
    const budget = processor._bindGroupBudget;
    if (!budget) {
      return false;
    }
    const isEvicted = budget.evictedPendingCount > 0 && budget.wasEvicted(bindGroupId);
    const hasTemplate =
      typeof budget.hasPrunedRebuildDescriptor === 'function' &&
      budget.hasPrunedRebuildDescriptor(bindGroupId);
    if (!isEvicted && !hasTemplate) {
      return false;
    }
    const existingBg = processor.bindGroups.get(bindGroupId);
    if (existingBg && existingBg.destroyed !== true) {
      budget.recordRecreated(bindGroupId, budget.getEvictedLayoutId(bindGroupId), processor.frameCount);
      return true;
    }
    const entry =
      processor._resourceReplayEnabled && processor._deviceRecovery
        ? processor._deviceRecovery.getReplayBindGroupEntry(processor, bindGroupId)
        : null;
    if (entry && replayBindGroupEntryForBind(processor, budget, bindGroupId, entry)) {
      return true;
    }

    const template =
      typeof budget.getPrunedRebuildDescriptor === 'function'
        ? budget.getPrunedRebuildDescriptor(bindGroupId)
        : null;
    if (template) {
      if (
        template._replayEntry &&
        replayBindGroupEntryForBind(processor, budget, bindGroupId, template._replayEntry)
      ) {
        return true;
      }
      const rs = processor._getRenderStateExtension();
      const rebuilt = rebuildBindGroupFromPrunedDescriptor(processor, rs, bindGroupId, template);
      if (rebuilt) {
        budget.recordRecreated(bindGroupId, template.layoutId, processor.frameCount);
        if (processor._bgTrace) processor._bgTrace.noteRebuild(bindGroupId, true, processor);
        if (typeof budget.recordDependenciesFromDescriptor === 'function') {
          budget.recordDependenciesFromDescriptor(
            bindGroupId,
            template.layoutId,
            template.resources
          );
        }
        return true;
      }
      budget.deletePrunedRebuildDescriptor(bindGroupId);
    }

    budget.forgetEvicted(bindGroupId);
    if (processor._bgTrace) processor._bgTrace.noteRebuild(bindGroupId, false, processor);
    return false;
  }

  /**
   * Register derived/replay bind-group pools (`remapped-bind-groups`, `presentx-bind-groups`,
   * `replay-bind-groups`) with `MemoryPressureController` in deterministic priority order.
   */
  function registerBindGroupMemoryPressurePools(processor, mp) {
    if (!mp || typeof mp.registerPool !== 'function') {
      return;
    }
    mp.registerPool({
      name: 'remapped-bind-groups',
      priority: 85,
      getBytes: () => {
        const rs = processor._getRenderStateExtension();
        return rs && rs.remappedBindGroups
          ? rs.remappedBindGroups.size * REMAPPED_BIND_GROUP_ESTIMATED_BYTES
          : 0;
      },
      trimToBytes: (targetBytes) => {
        const rs = processor._getRenderStateExtension();
        if (!rs || !rs.remappedBindGroups || rs.remappedBindGroups.size === 0) return 0;
        const beforeCount = rs.remappedBindGroups.size;
        const maxEntries = Math.max(
          0,
          Math.floor((Number(targetBytes) || 0) / REMAPPED_BIND_GROUP_ESTIMATED_BYTES)
        );
        if (maxEntries >= beforeCount) return 0;
        if (maxEntries === 0) {
          rs.remappedBindGroups.clear();
          rs._lastRemappedBgKey = null;
          if (rs._remappedBgByBindGroupId) rs._remappedBgByBindGroupId.clear();
          if (rs._remappedBgByPipelineKey) rs._remappedBgByPipelineKey.clear();
          if (rs._remappedBgByResourceId) rs._remappedBgByResourceId.clear();
          if (rs._remappedBgDepsByKey) rs._remappedBgDepsByKey.clear();
          if (rs._remapFastIndex && typeof rs._remapFastIndex.clear === 'function') {
            rs._remapFastIndex.clear();
          }
          return beforeCount * REMAPPED_BIND_GROUP_ESTIMATED_BYTES;
        }
        let evicted = 0;
        const fastIdx = rs._remapFastIndex || null;
        const depsByKey = rs._remappedBgDepsByKey || null;
        const byResId = rs._remappedBgByResourceId || null;
        while (rs.remappedBindGroups.size > maxEntries) {
          const oldest = rs.remappedBindGroups.keys().next().value;
          if (oldest === undefined) break;
          if (rs._lastRemappedBgKey === oldest) rs._lastRemappedBgKey = null;
          rs.remappedBindGroups.delete(oldest);
          if (typeof rs._removeRemappedBgFromBindGroupIndex === 'function') {
            rs._removeRemappedBgFromBindGroupIndex(oldest);
          }
          if (typeof rs._removeRemappedBgFromPipelineIndex === 'function') {
            rs._removeRemappedBgFromPipelineIndex(oldest);
          }
          if (depsByKey) {
            const deps = depsByKey.get(oldest);
            depsByKey.delete(oldest);
            if (byResId && deps && Array.isArray(deps.resourceIds)) {
              const rids = deps.resourceIds;
              for (let ri = 0; ri < rids.length; ri += 1) {
                const rSet = byResId.get(rids[ri]);
                if (rSet) {
                  rSet.delete(oldest);
                  if (rSet.size === 0) byResId.delete(rids[ri]);
                }
              }
            }
          }
          if (fastIdx && typeof fastIdx.deleteByCacheKey === 'function') {
            fastIdx.deleteByCacheKey(oldest);
          }
          evicted += 1;
        }
        return evicted * REMAPPED_BIND_GROUP_ESTIMATED_BYTES;
      },
    });
    mp.registerPool({
      name: 'presentx-bind-groups',
      priority: 80,
      getBytes: () => {
        const rs = processor._getRenderStateExtension();
        return rs && rs.presentxBindGroupCache
          ? rs.presentxBindGroupCache.size * PRESENTX_BIND_GROUP_ESTIMATED_BYTES
          : 0;
      },
      trimToBytes: (targetBytes) => {
        const rs = processor._getRenderStateExtension();
        if (!rs || !rs.presentxBindGroupCache || rs.presentxBindGroupCache.size === 0) return 0;
        const beforeCount = rs.presentxBindGroupCache.size;
        const maxEntries = Math.max(
          0,
          Math.floor((Number(targetBytes) || 0) / PRESENTX_BIND_GROUP_ESTIMATED_BYTES)
        );
        if (maxEntries >= beforeCount) return 0;
        if (maxEntries === 0) {
          if (typeof rs.invalidatePresentXCache === 'function') {
            rs.invalidatePresentXCache();
          } else {
            rs.presentxBindGroupCache.clear();
            rs._lastPresentXCacheKey = null;
          }
          return beforeCount * PRESENTX_BIND_GROUP_ESTIMATED_BYTES;
        }
        let evicted = 0;
        while (rs.presentxBindGroupCache.size > maxEntries) {
          const oldest = rs.presentxBindGroupCache.keys().next().value;
          if (oldest === undefined) break;
          if (rs._lastPresentXCacheKey === oldest) rs._lastPresentXCacheKey = null;
          rs.presentxBindGroupCache.delete(oldest);
          evicted += 1;
        }
        return evicted * PRESENTX_BIND_GROUP_ESTIMATED_BYTES;
      },
    });
    mp.registerPool({
      name: 'replay-bind-groups',
      priority: 75,
      getBytes: () => (processor._replayBindGroupBytes || 0) + (processor._replayBgPendingBytes || 0),
      trimToBytes: (targetBytes) => {
        const res = processor.trimReplayBindGroupsToBytes(targetBytes);
        const budget = processor._bindGroupBudget;
        if (budget && !budget.destroyed && budget.live > 0 && processor._bindGroupBudgetEvictOpts) {
          const targetLive =
            targetBytes <= 0
              ? Math.min(budget.budget, 512)
              : Math.min(budget.budget, Math.max(512, Math.floor(budget.budget / 2)));
          if (budget.live > targetLive) {
            budget.evictOverBudget(processor.frameCount || 0, {
              maxLive: targetLive,
              canEvict: processor._bindGroupBudgetEvictOpts.canEvict,
              onEvict: processor._bindGroupBudgetEvictOpts.onEvict,
              reuseResult: true,
            });
          }
        }
        return res ? res.reclaimedBytes : 0;
      },
    });
  }

  function applyPerfProfileBindGroupBudget(processor) {
    if (!processor._hasExplicitLiveBindGroupBudget && processor._bindGroupBudget) {
      processor._bindGroupBudget.setBudget(
        resolveLiveBindGroupBudget({
          memoryProfile: processor._memoryProfile,
          perfProfileName: processor._perfProfileName,
        })
      );
    }
  }

  function dispatchBindGroupExtensionPacket(processor, opcode, view, payloadOffset, payloadBytes, opcodes) {
    if (processor._bgBudgetRegistryWired !== (processor.resourceRegistry || null)) {
      ensureRegistryInvalidationWired(processor);
    }
    if (opcode === opcodes.SET_BIND_GROUP2 && payloadBytes >= 8) {
      ensureBindGroupLiveForBind(processor, view.getUint32(payloadOffset + 4, true));
    }
    const handled = processor._passDispatch.dispatchExtensionPacket(
      processor,
      opcode,
      view,
      payloadOffset,
      payloadBytes
    );
    if (handled) {
      const budget = processor._bindGroupBudget;
      if (opcode === opcodes.CREATE_BIND_GROUP2 && payloadBytes >= 12) {
        const bgId = view.getUint32(payloadOffset, true);
        const layoutId = view.getUint32(payloadOffset + 4, true);
        const rs = processor._getRenderStateExtension();
        if (
          processor.bindGroups.has(bgId) ||
          (rs && rs.bindGroupDescriptors && rs.bindGroupDescriptors.has(bgId))
        ) {
          processor._onBindGroupCreated(bgId, layoutId);
          if (
            budget &&
            !budget.destroyed &&
            typeof budget.recordDependenciesFromCreateBindGroup2 === 'function'
          ) {
            budget.recordDependenciesFromCreateBindGroup2(
              bgId,
              layoutId,
              view,
              payloadOffset,
              payloadBytes
            );
          }
        }
      } else if (budget && !budget.destroyed && budget.trackedDependencyCount > 0 && payloadBytes >= 4) {
        if (opcode === opcodes.CREATE_TEXTURE2) {
          budget.pruneByResource(view.getUint32(payloadOffset, true), BG_DEP_KIND_TEXTURE);
        } else if (opcode === opcodes.CREATE_SAMPLER2) {
          budget.pruneByResource(view.getUint32(payloadOffset, true), BG_DEP_KIND_SAMPLER);
        } else if (opcode === opcodes.CREATE_BIND_GROUP_LAYOUT) {
          budget.pruneByResource(view.getUint32(payloadOffset, true), BG_DEP_KIND_LAYOUT);
        } else if (
          opcode === opcodes.CREATE_RENDER_PIPELINE2 ||
          opcode === opcodes.CREATE_COMPUTE_PIPELINE2
        ) {
          budget.pruneByResource(view.getUint32(payloadOffset, true), BG_DEP_KIND_PIPELINE);
        }
      }
    }
    return handled;
  }

  function destroyBindGroupAndClearTrackers(processor) {
    if (
      processor._bgBudgetRegistryWired &&
      processor._bgBudgetRegistryListener &&
      typeof processor._bgBudgetRegistryWired.removeResourceInvalidationListener === 'function'
    ) {
      processor._bgBudgetRegistryWired.removeResourceInvalidationListener(
        processor._bgBudgetRegistryListener
      );
    }
    processor._bgBudgetRegistryWired = null;
    processor._bgBudgetRegistryListener = null;
    if (processor._bgBudgetDestroyHooksWrapped) {
      if (typeof processor._bgBudgetOrigDestroyBufferIfPresent === 'function') {
        processor._destroyBufferIfPresent = processor._bgBudgetOrigDestroyBufferIfPresent;
      }
      if (typeof processor._bgBudgetOrigDestroyTextureIfPresent === 'function') {
        processor._destroyTextureIfPresent = processor._bgBudgetOrigDestroyTextureIfPresent;
      }
      processor._bgBudgetOrigDestroyBufferIfPresent = null;
      processor._bgBudgetOrigDestroyTextureIfPresent = null;
      processor._bgBudgetDestroyHooksWrapped = false;
    }
    if (processor._replayKeysById) processor._replayKeysById.clear();
    processor._replayBindGroupTailId = undefined;
    processor._replayBindGroupBytes = 0;
    if (processor._bindGroupBudget && typeof processor._bindGroupBudget.destroy === 'function') {
      processor._bindGroupBudget.destroy();
    }
    if (processor._textureClearTracker && typeof processor._textureClearTracker.destroy === 'function') {
      processor._textureClearTracker.destroy();
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_LIVE_BIND_GROUP_BUDGET,
    BALANCED_LIVE_BIND_GROUP_BUDGET,
    LOW_RAM_LIVE_BIND_GROUP_BUDGET,
    DEFAULT_MIN_IDLE_FRAMES,
    DEFAULT_TOP_LAYOUTS_LIMIT,
    DEFAULT_MAX_EVICTED_IDS,
    DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS,
    BG_DEP_KIND_ALL,
    BG_DEP_KIND_BUFFER,
    BG_DEP_KIND_TEXTURE,
    BG_DEP_KIND_SAMPLER,
    BG_DEP_KIND_LAYOUT,
    BG_DEP_KIND_PIPELINE,
    BG_DEP_KIND_TEXTURE_VIEW,
    makeBgDepKey,
    REMAPPED_BIND_GROUP_ESTIMATED_BYTES,
    PRESENTX_BIND_GROUP_ESTIMATED_BYTES,
    resolveLiveBindGroupBudget,
    WgpuBindGroupBudget,
    createWgpuBindGroupBudget,
    attachBindGroupBudgetToProcessor,
    ensureBindGroupLiveForBind,
    registerBindGroupMemoryPressurePools,
    applyPerfProfileBindGroupBudget,
    dispatchBindGroupExtensionPacket,
    destroyBindGroupAndClearTrackers,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuBindGroupBudget = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6WgpuBindGroupBudget = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
