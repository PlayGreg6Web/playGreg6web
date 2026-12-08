'use strict';

// Demand-scored order for queued AsyncPipelineCache compiles (#2419). Opt-in: `?compilePriority=demand`
// (default off: DEMAND jobs keep the swapchain / small-shader tiers and FIFO by first request).
//
// In the world 500-1,400 pipelines sit in the compile queue while Chrome compiles ~4.6/s, so the order matters
// more than the slot count. With the policy on, every queued DEMAND job gets a `demandRank`, recomputed once per
// presented frame (onFrame):
//   rank = priority
//        + draws/dispatches per frame that wanted it (decayed: half-life DEMAND_HALF_LIFE_FRAMES)
//        + FINAL_PASS_BONUS while it is wanted by a swapchain/final-composite pass
//        + FEEDS_RENDER_BONUS while it is a compute dispatch recorded ahead of a render pass in that frame
//        + AGING_PER_FRAME * frames since it was first wanted (so rarely drawn pipelines never starve).
// The cache's heap comparator orders by `demandRank` when both jobs carry one; speculative jobs carry none and
// keep the existing order. Ranks change once per frame, so the heap is rebuilt then (O(queued)).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6CompileDemandPriority) and Node CommonJS.
(function initPlayGta6CompileDemandPriority(root) {
  const DEMAND_PRIORITY = 100;
  const DEMAND_HALF_LIFE_FRAMES = 8;
  const DEMAND_DECAY = Math.pow(0.5, 1 / DEMAND_HALF_LIFE_FRAMES);
  const BONUS_WINDOW_FRAMES = 16;
  const DRAW_WEIGHT = 1;
  const FINAL_PASS_BONUS = 50;
  const FEEDS_RENDER_BONUS = 20;
  const AGING_PER_FRAME = 0.1;

  /** `compilePriority` option / query value -> true when demand scoring is requested. */
  function isDemandMode(value) {
    return typeof value === 'string' && value.trim().toLowerCase() === 'demand';
  }

  /** Rank of a queued job at `frame` (higher compiles first). */
  function scoreJob(job, frame) {
    let rank = job.priority + job._dpEma * (1 - DEMAND_DECAY) * DRAW_WEIGHT;
    if (frame - job._dpFinal <= BONUS_WINDOW_FRAMES) rank += FINAL_PASS_BONUS;
    if (frame - job._dpFeeds <= BONUS_WINDOW_FRAMES) rank += FEEDS_RENDER_BONUS;
    return rank + Math.max(0, frame - job._dpFirst) * AGING_PER_FRAME;
  }

  function initJob(job, frame) {
    if (job._dpFirst !== undefined) return;
    job._dpFirst = frame;
    job._dpHits = 0;
    job._dpEma = 0;
    job._dpFinal = -Infinity;
    job._dpFeeds = -Infinity;
    job._dpComputeFrame = -1;
  }

  class CompileDemandPriority {
    constructor() {
      this.frame = 0;
      this._computeThisFrame = [];
      this._notes = 0;
      this._finalNotes = 0;
      this._feedsMarks = 0;
      this._rankedLastFrame = 0;
    }

    /**
     * A draw/dispatch wanted `job` while it is not compiled yet. `opts.swapchainTarget` / `isSwapchainPass`
     * (or `job.isSwapchainTarget`) mark it as feeding the final image.
     */
    noteDemand(job, opts) {
      if (!job || job.started) return;
      initJob(job, this.frame);
      job._dpHits += 1;
      this._notes += 1;
      if (job.isSwapchainTarget === true || (opts && (opts.swapchainTarget || opts.isSwapchainPass))) {
        job._dpFinal = this.frame;
        this._finalNotes += 1;
      }
      if (job.kind === 'compute' && job._dpComputeFrame !== this.frame) {
        job._dpComputeFrame = this.frame;
        this._computeThisFrame.push(job);
      }
    }

    /** A render pass opened: compute jobs wanted earlier this frame feed it. */
    noteRenderPass() {
      const list = this._computeThisFrame;
      if (list.length === 0) return;
      for (let i = 0; i < list.length; i += 1) list[i]._dpFeeds = this.frame;
      this._feedsMarks += list.length;
      list.length = 0;
    }

    /** End of a presented frame: fold this frame's hits into the decayed rate, rerank, rebuild the heap. */
    onFrame(cache) {
      this.frame += 1;
      this._computeThisFrame.length = 0;
      const heap = cache && Array.isArray(cache._queue) ? cache._queue : null;
      if (heap === null) return;
      let ranked = 0;
      for (let i = 0; i < heap.length; i += 1) {
        const job = heap[i];
        if (job._dpFirst !== undefined) {
          job._dpEma = job._dpEma * DEMAND_DECAY + job._dpHits;
          job._dpHits = 0;
        }
        if (job.priority >= DEMAND_PRIORITY || job._dpFirst !== undefined) {
          initJob(job, this.frame);
          job.demandRank = scoreJob(job, this.frame);
          ranked += 1;
        } else {
          job.demandRank = undefined;
        }
      }
      this._rankedLastFrame = ranked;
      if (ranked > 0 && typeof cache._heapSiftDown === 'function') {
        for (let i = (heap.length >>> 1) - 1; i >= 0; i -= 1) cache._heapSiftDown(i);
      }
    }

    getStats() {
      return {
        mode: 'demand',
        frame: this.frame,
        demandNotes: this._notes,
        finalPassNotes: this._finalNotes,
        feedsRenderMarks: this._feedsMarks,
        rankedLastFrame: this._rankedLastFrame,
      };
    }
  }

  /** Policy for `opts.compilePriority`, or null when off (the default). */
  function create(opts) {
    return opts && isDemandMode(opts.compilePriority) ? new CompileDemandPriority() : null;
  }

  const api = {
    CompileDemandPriority,
    create,
    isDemandMode,
    scoreJob,
    DEMAND_HALF_LIFE_FRAMES,
    BONUS_WINDOW_FRAMES,
    FINAL_PASS_BONUS,
    FEEDS_RENDER_BONUS,
    AGING_PER_FRAME,
  };
  if (root) root.PlayGta6CompileDemandPriority = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
