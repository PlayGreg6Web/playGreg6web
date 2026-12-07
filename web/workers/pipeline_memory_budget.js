'use strict';

// Memory budget for compiled guest pipelines (#2419). Opt-in: `?pipelineBudget=N` (16..100000) or
// `?pipelineBudget=1` (300); off by default. An A/B boot showed ~93% of the pipelines compiled at world entry
// are bound by setPipeline, so releasing never-drawn ones does not stop the GPU-process growth; the
// `[pipe_budget]` line (used recently / idle / never drawn) is the main use for now.
//
// The GPU process keeps ~9 MB per compiled pipeline (D3D12 PSO + DXIL + Tint/Dawn state) and WebGPU has no
// GPURenderPipeline.destroy(): it is freed only when the worker drops every JS reference and GC runs. At world
// entry the title creates ~1,460 PSOs and draws ~170 of them, so compiling everything that was ever asked for
// grew the GPU process to ~25 GB and lost the device. With the budget on:
//  - every compiled guest pipeline is tracked; `setPipeline` stamps the frame it was last used, so the
//    `[pipe_budget]` line counts pipelines used in the last `recentFrames` frames separately from idle ones;
//  - a compile is "fresh demand" only when a draw asked for it in the last `freshFrames` frames (the title
//    re-requests a pending pipeline on every draw that needs it). Everything else is speculative: never-drawn
//    lazy PSOs, demand that went stale, prewarm. While compiled-but-never-drawn pipelines plus compiles in
//    flight reach `budget`, or more than `deepQueue` demand jobs are queued, AsyncPipelineCache only starts
//    fresh demand compiles. Fresh demand is never held;
//  - never-drawn pipelines over the budget are released oldest first (after `graceFrames` frames ready):
//    the worker drops every JS reference (guest-id table, async cache entry + dedupe record, pass-compat
//    variants, remapped bind groups) and keeps only the create packet from the device-loss replay log
//    (packet bytes, no GPU object). The id then reads as pending; the next setPipeline that needs it
//    re-dispatches the packet as a DEMAND compile.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineMemoryBudget) and Node CommonJS.
(function initPlayGta6PipelineMemoryBudget(root) {
  const DEFAULT_BUDGET = 300; // ~2.7 GB of GPU-process memory at ~9 MB per pipeline
  const MIN_BUDGET = 16;
  const MAX_BUDGET = 100000;
  const DEFAULT_DEEP_QUEUE = 100;
  const DEFAULT_FRESH_FRAMES = 2;
  const DEFAULT_GRACE_FRAMES = 120;
  const DEFAULT_RECENT_FRAMES = 600;
  const DEFAULT_LOG_INTERVAL_MS = 15000;
  const PRIORITY_HIGH = 20; // async_pipeline_cache PIPELINE_PRIORITY_LANE.HIGH
  // wgpu_device_recovery.js replay-log keys: kind * 2^32 + id (REPLAY_KIND_RENDER/COMPUTE_PIPELINE).
  const REPLAY_KEY_STRIDE = 0x100000000;
  const REPLAY_KIND_RENDER_PIPELINE = 7;
  const REPLAY_KIND_COMPUTE_PIPELINE = 8;

  function defaultNow() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  /**
   * `pipelineBudget` option / query value -> budget, or 0 when off.
   * undefined / null / true / 'on' / 1 -> DEFAULT_BUDGET; false / 0 / 'off' / invalid -> 0; N -> clamp(N, 16, 100000).
   */
  function resolveBudget(value) {
    if (value === undefined || value === null || value === true) return DEFAULT_BUDGET;
    if (value === false) return 0;
    if (typeof value === 'string') {
      const s = value.trim().toLowerCase();
      if (s === 'true' || s === 'on' || s === 'yes') return DEFAULT_BUDGET;
      value = Number(s);
    }
    const n = Number(value);
    if (!Number.isInteger(n) || n <= 0) return 0;
    if (n === 1) return DEFAULT_BUDGET;
    return Math.min(MAX_BUDGET, Math.max(MIN_BUDGET, n));
  }

  function intOpt(v, fallback) {
    return Number.isInteger(v) && v >= 0 ? v : fallback;
  }

  class PipelineMemoryBudget {
    /**
     * @param {{budget?: number, deepQueue?: number, freshFrames?: number, graceFrames?: number,
     *   recentFrames?: number, frameFn?: () => number, release?: (kind: string, id: number) => boolean,
     *   now?: () => number, logIntervalMs?: number, logger?: {log?: Function} | null}} [opts]
     */
    constructor(opts = {}) {
      const o = opts && typeof opts === 'object' ? opts : {};
      this.budget = o.budget === undefined ? DEFAULT_BUDGET : resolveBudget(o.budget);
      this.deepQueue = intOpt(o.deepQueue, DEFAULT_DEEP_QUEUE);
      this.freshFrames = intOpt(o.freshFrames, DEFAULT_FRESH_FRAMES);
      this.graceFrames = intOpt(o.graceFrames, DEFAULT_GRACE_FRAMES);
      this.recentFrames = intOpt(o.recentFrames, DEFAULT_RECENT_FRAMES);
      this.logIntervalMs = intOpt(o.logIntervalMs, DEFAULT_LOG_INTERVAL_MS);
      this._frameFn = typeof o.frameFn === 'function' ? o.frameFn : null;
      this._extraFn = typeof o.extraFn === 'function' ? o.extraFn : null;
      this._release = typeof o.release === 'function' ? o.release : null;
      this._now = typeof o.now === 'function' ? o.now : defaultNow;
      this._logger = o.logger === undefined ? (typeof console !== 'undefined' ? console : null) : o.logger;
      this._lastLogMs = 0;
      this._render = new Map(); // guest id -> record
      this._compute = new Map();
      this._byObject = new WeakMap(); // pipeline object -> record (catch-all for setPipeline paths without an id)
      // Ready and never drawn, oldest first (Set keeps insertion order). Records pinned after a failed
      // release are dropped from it and counted in `pinned`.
      this._unused = new Set();
      this._lastEnforceFrame = -1;
      this.stats = {
        ready: 0,
        firstUse: 0,
        released: 0,
        rebuilt: 0,
        unreleasable: 0,
        holdsBudget: 0,
        holdsDeep: 0,
        peakUnused: 0,
      };
    }

    get enabled() {
      return this.budget > 0;
    }

    currentFrame() {
      if (!this._frameFn) return 0;
      const f = this._frameFn();
      return Number.isFinite(f) ? f : 0;
    }

    // ---- compile side (AsyncPipelineCache) ----

    /** A draw asked for `job` now. */
    stampDemand(job) {
      job.demandFrame = this.currentFrame();
    }

    /** Fresh demand: drawn in the last `freshFrames` frames, or an explicit HIGH+ priority job. */
    isFreshDemand(job) {
      if (job.drawn === true) {
        const f = job.demandFrame;
        return typeof f === 'number' && f >= 0 && this.currentFrame() - f <= this.freshFrames;
      }
      return job.priority >= PRIORITY_HIGH;
    }

    /** True while AsyncPipelineCache may only start fresh demand compiles. */
    shouldHold(cache) {
      if (!this.enabled) return false;
      this._maybeEnforce();
      if ((cache._queuedDemandCount | 0) > this.deepQueue) {
        this.stats.holdsDeep += 1;
        return true;
      }
      if (this._unused.size + (cache._inFlight | 0) >= this.budget) {
        this.stats.holdsBudget += 1;
        return true;
      }
      return false;
    }

    // ---- executor side ----

    _map(kind) {
      return kind === 'compute' ? this._compute : this._render;
    }

    /** A guest pipeline was installed (first compile, recompile or rebuild after release). */
    noteReady(kind, id, pipeline = null) {
      const map = this._map(kind);
      let rec = map.get(id);
      if (rec === undefined) {
        rec = { kind: kind === 'compute' ? 'compute' : 'render', id, readyFrame: 0, lastUsedFrame: -1, unused: false };
        map.set(id, rec);
      }
      rec.readyFrame = this.currentFrame();
      if (pipeline && typeof pipeline === 'object') this._byObject.set(pipeline, rec);
      this.stats.ready += 1;
      if (rec.lastUsedFrame < 0) {
        this._unused.delete(rec);
        this._unused.add(rec);
        rec.unused = true;
        if (this._unused.size > this.stats.peakUnused) this.stats.peakUnused = this._unused.size;
        if (this.enabled && this._unused.size > this.budget) this.enforce();
      }
    }

    _touch(rec) {
      if (rec.lastUsedFrame === -1) this.stats.firstUse += 1;
      rec.lastUsedFrame = this.currentFrame();
      if (rec.unused) {
        rec.unused = false;
        this._unused.delete(rec);
      }
    }

    /** setPipeline / setComputePipeline bound guest pipeline `id`. Hot path: one Map lookup. */
    noteUsed(kind, id) {
      const rec = (kind === 'compute' ? this._compute : this._render).get(id);
      if (rec !== undefined) this._touch(rec);
    }

    /** Catch-all for setPipeline paths that only have the pipeline object. */
    noteUsedObject(pipeline) {
      if (!pipeline || typeof pipeline !== 'object') return;
      const rec = this._byObject.get(pipeline);
      if (rec !== undefined) this._touch(rec);
    }

    /** The guest destroyed the id (DestroyResource): forget it. */
    noteRemoved(id) {
      for (const map of [this._render, this._compute]) {
        const rec = map.get(id);
        if (rec !== undefined) {
          map.delete(id);
          if (rec.unused) this._unused.delete(rec);
        }
      }
    }

    noteRebuilt() {
      this.stats.rebuilt += 1;
    }

    /** Present: enforce the budget once per frame and write the throttled `[pipe_budget]` line. */
    onFrame() {
      if (!this.enabled) return;
      this._maybeEnforce();
      this.maybeLog();
    }

    _maybeEnforce() {
      const f = this.currentFrame();
      if (f === this._lastEnforceFrame) return;
      this._lastEnforceFrame = f;
      if (this._unused.size > this.budget) this.enforce();
    }

    /** Release never-drawn pipelines over the budget, oldest first. Returns how many were released. */
    enforce() {
      if (!this.enabled || this._unused.size <= this.budget) return 0;
      const frame = this.currentFrame();
      let released = 0;
      for (const rec of this._unused) {
        if (this._unused.size <= this.budget) break;
        // Insertion order is ready order: once one is inside the grace window, all later ones are too.
        if (frame - rec.readyFrame < this.graceFrames) break;
        this._unused.delete(rec);
        rec.unused = false;
        let ok = false;
        try {
          ok = this._release !== null && this._release(rec.kind, rec.id) === true;
        } catch (_) {
          ok = false;
        }
        if (ok) {
          this._map(rec.kind).delete(rec.id);
          this.stats.released += 1;
          released += 1;
        } else {
          rec.lastUsedFrame = -2; // pinned: no replay packet to rebuild from
          this.stats.unreleasable += 1;
        }
      }
      return released;
    }

    /** Device lost: every pipeline is gone; the replay recreates what it still has. */
    reset() {
      this._render.clear();
      this._compute.clear();
      this._unused.clear();
      this._byObject = new WeakMap();
      this._lastEnforceFrame = -1;
    }

    snapshot() {
      const frame = this.currentFrame();
      let recent = 0;
      let idle = 0;
      let pinned = 0;
      for (const map of [this._render, this._compute]) {
        for (const rec of map.values()) {
          if (rec.lastUsedFrame >= 0 && frame - rec.lastUsedFrame <= this.recentFrames) recent += 1;
          else idle += 1;
          if (rec.lastUsedFrame === -2) pinned += 1;
        }
      }
      return {
        budget: this.budget,
        frame,
        live: this._render.size + this._compute.size,
        recent,
        idle,
        neverDrawn: this._unused.size,
        pinned,
        ...this.stats,
      };
    }

    /** Throttled `[pipe_budget]` line (counts only). */
    maybeLog(extra = null) {
      const logger = this._logger;
      if (!logger || typeof logger.log !== 'function' || this.logIntervalMs <= 0) return false;
      const now = this._now();
      if (now - this._lastLogMs < this.logIntervalMs) return false;
      this._lastLogMs = now;
      if (extra === null && this._extraFn !== null) {
        try {
          extra = this._extraFn();
        } catch (_) {
          extra = null;
        }
      }
      const snap = this.snapshot();
      logger.log(`[pipe_budget] ${JSON.stringify(extra ? { ...snap, ...extra } : snap)}`);
      return true;
    }
  }

  // ---- worker glue ----

  function replayKey(kind, id) {
    return (kind === 'compute' ? REPLAY_KIND_COMPUTE_PIPELINE : REPLAY_KIND_RENDER_PIPELINE) * REPLAY_KEY_STRIDE + (id >>> 0);
  }

  /**
   * Drop every JS reference the executor holds to guest pipeline `id` and remember its create packet so the
   * next draw can rebuild it. Returns false (nothing changed) when there is no replay packet to rebuild from.
   */
  function releaseGuestPipeline(proc, kind, id) {
    if (!proc) return false;
    const isCompute = kind === 'compute';
    const live = isCompute ? proc.computePipelines : proc.pipelines;
    const pipe = live ? live.get(id) : undefined;
    if (!pipe) return false;
    const entry = proc._replayLog ? proc._replayLog.get(replayKey(kind, id)) : undefined;
    if (!entry || !entry.payload || typeof entry.opcode !== 'number') return false;
    if (!proc._releasedPipelines) proc._releasedPipelines = new Map();
    proc._releasedPipelines.set(id, { kind: isCompute ? 'compute' : 'render', opcode: entry.opcode, payload: entry.payload, queued: false });
    if (proc._bindGroupDeps && proc._bindGroupDeps.size > 0 && typeof proc._invalidateBindGroupReuseFor === 'function') {
      proc._invalidateBindGroupReuseFor(`pipe:${id}`, pipe);
    }
    live.delete(id);
    const rsExt = typeof proc._getRenderStateExtension === 'function' ? proc._getRenderStateExtension() : null;
    if (isCompute) {
      if (proc._computePipelineBindGroupLayouts) proc._computePipelineBindGroupLayouts.delete(id);
    } else {
      if (typeof proc._invalidateSpecializedPipelinesFor === 'function') proc._invalidateSpecializedPipelinesFor(id);
      if (proc._pipelineBindGroupLayouts) proc._pipelineBindGroupLayouts.delete(id);
      const passCompat = root && root.PlayGta6PipelinePassCompatAsync;
      if (passCompat && typeof passCompat.invalidatePassCompatibleRenderPipelines === 'function') {
        passCompat.invalidatePassCompatibleRenderPipelines(proc, id);
      }
    }
    if (rsExt && typeof rsExt._invalidateRemappedBindGroupsForPipeline === 'function') {
      rsExt._invalidateRemappedBindGroupsForPipeline(id, isCompute);
    }
    releaseCacheEntry(proc.asyncPipelineCache, id);
    return true;
  }

  /**
   * AsyncPipelineCache: drop the entry and, when no other id shares it, its completed dedupe record, which
   * would otherwise keep the GPU object alive (`delete()` only lowers the record's refCount).
   */
  function releaseCacheEntry(cache, id) {
    if (!cache || typeof cache.delete !== 'function') return false;
    const entry = cache._entries ? cache._entries.get(id) : undefined;
    const dedupeMapKey = entry && entry.state === 'ready' ? entry.dedupeMapKey : null;
    const deleted = cache.delete(id);
    const rec = dedupeMapKey !== null && dedupeMapKey !== undefined && cache._dedupe ? cache._dedupe.get(dedupeMapKey) : undefined;
    if (rec && rec.done === true && !(rec.refCount > 0)) {
      cache._dedupe.delete(dedupeMapKey);
      if (cache._completedDedupeKeys && cache._completedDedupeKeys.delete(dedupeMapKey) && cache._completedDedupeMruKey === dedupeMapKey) {
        cache._completedDedupeMruKey = undefined;
      }
    }
    return deleted;
  }

  /** True when `id` was released and reads as pending until it is rebuilt. */
  function isReleased(proc, id) {
    return Boolean(proc && proc._releasedPipelines && proc._releasedPipelines.size > 0 && proc._releasedPipelines.has(id));
  }

  /**
   * A draw needs released pipeline `id`: re-dispatch its create packet after the current packet loop (a
   * microtask) and promote the new compile to DEMAND. The id stays pending until then.
   */
  function requestRebuild(proc, id) {
    const rec = proc && proc._releasedPipelines ? proc._releasedPipelines.get(id) : undefined;
    if (!rec || rec.queued) return false;
    rec.queued = true;
    const run = () => {
      if (!proc._releasedPipelines || proc._releasedPipelines.get(id) !== rec) return;
      proc._releasedPipelines.delete(id);
      const view = new DataView(rec.payload.buffer, rec.payload.byteOffset, rec.payload.byteLength);
      // The replay log already holds this packet: do not record it again (that would prune its bind groups).
      const wasReplaying = proc._replayingResources;
      proc._replayingResources = true;
      try {
        proc._dispatchPacket(rec.opcode, view, 0, rec.payload.byteLength);
      } catch (_) {
        // A failed rebuild leaves the id missing, exactly like a failed first compile.
      } finally {
        proc._replayingResources = wasReplaying;
      }
      if (proc._pipelineBudget) proc._pipelineBudget.noteRebuilt();
      const cache = proc.asyncPipelineCache;
      if (cache && typeof cache.promoteOnDraw === 'function') cache.promoteOnDraw(id, rec.kind);
    };
    if (typeof queueMicrotask === 'function') queueMicrotask(run);
    else Promise.resolve().then(run);
    return true;
  }

  /**
   * Worker glue: builds the budget for `proc` (or null when off) and wires the frame source and release.
   * In Node an unset option leaves it off so unit tests keep their exact compile streams.
   */
  function createForProcessor(proc, options, ctx = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const c = ctx && typeof ctx === 'object' ? ctx : {};
    if (opts.pipelineBudget === undefined || opts.pipelineBudget === null) return null; // opt-in
    const budget = resolveBudget(opts.pipelineBudget);
    if (budget <= 0) return null;
    return new PipelineMemoryBudget({
      budget,
      frameFn: () => (proc && Number.isFinite(proc.frameCount) ? proc.frameCount : 0),
      extraFn: () => {
        const cache = proc && proc.asyncPipelineCache;
        return {
          releasedPending: proc && proc._releasedPipelines ? proc._releasedPipelines.size : 0,
          queued: cache && cache._queue ? cache._queue.length : 0,
          demandQueued: cache ? cache._queuedDemandCount | 0 : 0,
          inFlight: cache ? cache._inFlight | 0 : 0,
          compiled: cache && cache._stats ? cache._stats.compiled | 0 : 0,
        };
      },
      release: (kind, id) => releaseGuestPipeline(proc, kind, id),
      logger: c.isBrowser === true ? undefined : null,
    });
  }

  const api = {
    DEFAULT_BUDGET,
    DEFAULT_DEEP_QUEUE,
    DEFAULT_FRESH_FRAMES,
    DEFAULT_GRACE_FRAMES,
    DEFAULT_RECENT_FRAMES,
    resolveBudget,
    replayKey,
    PipelineMemoryBudget,
    releaseGuestPipeline,
    releaseCacheEntry,
    isReleased,
    requestRebuild,
    createForProcessor,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineMemoryBudget = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
