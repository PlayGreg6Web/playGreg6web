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
  const DEFAULT_LIVE_BIND_GROUP_BUDGET = 32768;
  const BALANCED_LIVE_BIND_GROUP_BUDGET = 24576;
  const LOW_RAM_LIVE_BIND_GROUP_BUDGET = 16384;
  const DEFAULT_MIN_IDLE_FRAMES = 2;
  const DEFAULT_TOP_LAYOUTS_LIMIT = 8;
  const MAX_TRACKED_LAYOUT_STATS = 4096;
  const DEFAULT_MAX_EVICTED_IDS = 65536;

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

      // Cumulative counters.
      this._peakLive = 0;
      this._evicted = 0;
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

    get recreated() {
      return this._recreated;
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

      const entry = { id, layoutId: lid, lastUseFrame: f };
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
     * Mark a live bind group as used on `frame` in O(1) time (zero allocs; tail-check fast path).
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
      const f = this._noteFrame(frame);
      entry.lastUseFrame = f;
      if (this._tailId !== id) {
        this._entries.delete(id);
        this._entries.set(id, entry);
        this._tailId = id;
      }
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
     * Record explicit guest DestroyResource for `id`.
     *
     * @param {number} id
     * @returns {boolean}
     */
    recordDestroy(id) {
      const hadEvicted = this._evictedIds.delete(id);
      const entry = this._entries.get(id);
      if (entry === undefined) {
        return hadEvicted;
      }
      this._entries.delete(id);
      if (this._tailId === id) {
        this._tailId = undefined;
      }
      const stat = this._layoutStats.get(entry.layoutId);
      if (stat && stat.live > 0) {
        stat.live -= 1;
      }
      return true;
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
      let evictedCount = 0;
      let skippedNoReplay = 0;

      for (const [id, entry] of this._entries) {
        if (this._entries.size <= targetMax) {
          break;
        }
        const idleFrames = frameNow - entry.lastUseFrame;
        if (idleFrames <= idleThreshold) {
          if (this._framesMonotonic) {
            break;
          }
          continue;
        }
        if (canEvict !== null && !canEvict(id, entry.layoutId)) {
          skippedNoReplay += 1;
          continue;
        }

        this._entries.delete(id);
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
        recreated: this._recreated,
        evictedPendingCount: this._evictedIds.size,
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
      this._tailId = undefined;
      this._maxSeenFrame = -Infinity;
      this._framesMonotonic = true;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._layoutStats.clear();
        this._peakLive = 0;
        this._evicted = 0;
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
      this._layoutStats.clear();
      this._tailId = undefined;
    }
  }

  const REMAPPED_BIND_GROUP_ESTIMATED_BYTES = 512;
  const PRESENTX_BIND_GROUP_ESTIMATED_BYTES = 512;

  function createWgpuBindGroupBudget(options) {
    return new WgpuBindGroupBudget(options);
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
    processor._bindGroupBudgetEvictOpts = {
      reuseResult: true,
      canEvict: (id) =>
        Boolean(
          processor._resourceReplayEnabled &&
            processor._deviceRecovery &&
            processor._deviceRecovery.hasReplayBindGroup(processor, id)
        ),
      onEvict: (id) => {
        const evictedBg = processor.bindGroups.get(id);
        processor.bindGroups.delete(id);
        const rs = processor._getRenderStateExtension();
        if (rs) {
          if (rs.bindGroupDescriptors && typeof rs.bindGroupDescriptors.delete === 'function') {
            rs.bindGroupDescriptors.delete(id);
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
      },
    };
    return processor._bindGroupBudget;
  }

  /**
   * Transparently recreate an evicted GPUBindGroup from its retained `_replayLog` payload
   * right before `SetBindGroup` / `SetBindGroup2` resolves `processor.bindGroups.get(id)`.
   */
  function ensureBindGroupLiveForBind(processor, bindGroupId) {
    const budget = processor._bindGroupBudget;
    if (!budget || budget.evictedPendingCount === 0 || !budget.wasEvicted(bindGroupId)) {
      return false;
    }
    const existingBg = processor.bindGroups.get(bindGroupId);
    if (existingBg && existingBg.destroyed !== true) {
      budget.recordRecreated(bindGroupId, budget.getEvictedLayoutId(bindGroupId), processor.frameCount);
      return true;
    }
    const entry = processor._deviceRecovery.getReplayBindGroupEntry(processor, bindGroupId);
    if (!entry) {
      budget.forgetEvicted(bindGroupId);
      return false;
    }
    const prevRecreating = processor._recreatingEvictedBindGroupId;
    processor._recreatingEvictedBindGroupId = bindGroupId;
    let ok = false;
    try {
      processor._deviceRecovery.runSyncReplayChunk(processor, () => {
        ok = processor._deviceRecovery.replayOneEntry(processor, entry);
      });
    } finally {
      processor._recreatingEvictedBindGroupId = prevRecreating;
    }
    const rs = processor._getRenderStateExtension();
    const isNowPresent =
      processor.bindGroups.has(bindGroupId) ||
      Boolean(rs && rs.bindGroupDescriptors && rs.bindGroupDescriptors.has(bindGroupId));
    if (ok || isNowPresent) {
      const meta = processor._bindGroupMeta && processor._bindGroupMeta.get(bindGroupId);
      const layoutId =
        meta && typeof meta.layoutId === 'number'
          ? meta.layoutId
          : budget.getEvictedLayoutId(bindGroupId);
      budget.recordRecreated(bindGroupId, layoutId, processor.frameCount);
      return true;
    }
    budget.forgetEvicted(bindGroupId);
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
      getBytes: () => processor._replayBindGroupBytes || 0,
      trimToBytes: (targetBytes) => {
        const res = processor.trimReplayBindGroupsToBytes(targetBytes);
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
    if (handled && opcode === opcodes.CREATE_BIND_GROUP2 && payloadBytes >= 12) {
      const bgId = view.getUint32(payloadOffset, true);
      const layoutId = view.getUint32(payloadOffset + 4, true);
      const rs = processor._getRenderStateExtension();
      if (
        processor.bindGroups.has(bgId) ||
        (rs && rs.bindGroupDescriptors && rs.bindGroupDescriptors.has(bgId))
      ) {
        processor._onBindGroupCreated(bgId, layoutId);
      }
    }
    return handled;
  }

  function destroyBindGroupAndClearTrackers(processor) {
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
