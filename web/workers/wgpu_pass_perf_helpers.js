'use strict';

// Performance helpers for web/workers/wgpu_pass_dispatch.js (#2419):
// - Adaptive warm-frame vs cold-compile queue.submit() chunk thresholds + TDR encode-time bound
// - Zero-alloc 1-element scratch submit list helper
// - Bounded (actualBglId, expectedBglId) -> bool BGL compatibility memo with clean invalidation
// - Per-draw / per-dispatch (pipelineId, bindGroupStateGen, passId) watermark helpers
// - Per-device maxVertexBuffers cache and active render-pass target-size caching
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassPerfHelpers) and Node.js CommonJS (module.exports).

(function (root) {
  // Cold / TDR-conservative submit chunk limits (during shader/pipeline compilation or breadcrumbs).
  const COLD_SUBMIT_CHUNK_MAX_PASSES = 32;
  const COLD_SUBMIT_CHUNK_MAX_DISPATCHES = 64;
  const COLD_SUBMIT_CHUNK_MAX_DRAWS = 128;
  const COLD_MAX_DISPATCHES_PER_COMPUTE_PASS = 64;

  // Steady-state warm-frame submit chunk limits (reduces ~145 Mojo IPC round-trips/frame to ~10-18).
  const WARM_SUBMIT_CHUNK_MAX_PASSES = 256;
  const WARM_SUBMIT_CHUNK_MAX_DISPATCHES = 512;
  const WARM_SUBMIT_CHUNK_MAX_DRAWS = 1024;
  const WARM_MAX_DISPATCHES_PER_COMPUTE_PASS = 512;

  // TDR safety elapsed encode-time cap per submit chunk (well below Windows 2000 ms WDDM TDR).
  const DEFAULT_SUBMIT_CHUNK_MAX_ENCODE_MS = 250;

  // Power-of-two pass-count stride for wall-clock (performance.now()) checks at pass boundaries
  // (#2419, Track A3): cuts 2.5k-8k+ performance.now() calls/present by 8x while preserving
  // TDR protection (immediately checked when maxEncodeMs <= 4 or GPU breadcrumbs are active).
  const DEFAULT_SUBMIT_CHUNK_CLOCK_STRIDE = 8;

  // BGL compatibility memo bounds & safe-integer packing threshold (2^26 * 2^26 = 2^52 < MAX_SAFE_INTEGER).
  const DEFAULT_BGL_COMPAT_MEMO_MAX_ENTRIES = 2048;
  const BGL_KEY_STRIDE = 0x4000000; // 67,108,864

  function getNowMs(processor) {
    if (processor && typeof processor._getNowMs === 'function') {
      return processor._getNowMs();
    }
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  /**
   * True while the processor has active cold shader/pipeline compiles in flight or queued, is
   * recovering from device loss, or has GPU submit breadcrumbs attached. Zero heap allocations.
   * Deliberately ignores parked entries in `_pendingRangedPipelines` so unused/parked pipelines
   * never pin steady-state frames to COLD submit chunking.
   */
  function isProcessorColdCompileActive(processor) {
    if (!processor || typeof processor !== 'object') return true;
    if (processor._forceColdSubmitChunks === true) return true;
    if (processor._deviceRecovering === true) return true;
    if (processor._gpuBreadcrumbs) return true;
    if ((processor._activeRangedShaderCompiles | 0) > 0) return true;
    if ((processor._rangedShaderCompilesInFlight | 0) > 0) return true;
    if (Array.isArray(processor._rangedShaderCompileQueue) && processor._rangedShaderCompileQueue.length > 0) {
      return true;
    }
    const aPipe = processor.asyncPipelineCache;
    if (aPipe) {
      if ((aPipe._inFlight | 0) > 0) return true;
      if (Array.isArray(aPipe._queue) && aPipe._queue.length > 0) return true;
      if (typeof aPipe.getPendingCount === 'function' && (aPipe.getPendingCount() | 0) > 0) {
        return true;
      }
    }
    return false;
  }

  /**
   * Zero-alloc resolution of effective submit-chunk thresholds for `processor`.
   * Explicit numeric overrides (`_submitChunkMax*`, `_maxDispatchesPerComputePass`,
   * `_submitChunkMaxEncodeMs`) always win over adaptive warm/cold defaults.
   */
  function resolveAdaptiveSubmitChunkLimits(processor, out) {
    const target = out || {
      maxPasses: COLD_SUBMIT_CHUNK_MAX_PASSES,
      maxDispatches: COLD_SUBMIT_CHUNK_MAX_DISPATCHES,
      maxDraws: COLD_SUBMIT_CHUNK_MAX_DRAWS,
      maxDispatchesPerComputePass: COLD_MAX_DISPATCHES_PER_COMPUTE_PASS,
      maxEncodeMs: DEFAULT_SUBMIT_CHUNK_MAX_ENCODE_MS,
      isCold: true,
    };
    const isCold = isProcessorColdCompileActive(processor);
    target.isCold = isCold;
    target.maxPasses =
      processor && typeof processor._submitChunkMaxPasses === 'number'
        ? processor._submitChunkMaxPasses
        : isCold
          ? COLD_SUBMIT_CHUNK_MAX_PASSES
          : WARM_SUBMIT_CHUNK_MAX_PASSES;
    target.maxDispatches =
      processor && typeof processor._submitChunkMaxDispatches === 'number'
        ? processor._submitChunkMaxDispatches
        : isCold
          ? COLD_SUBMIT_CHUNK_MAX_DISPATCHES
          : WARM_SUBMIT_CHUNK_MAX_DISPATCHES;
    target.maxDraws =
      processor && typeof processor._submitChunkMaxDraws === 'number'
        ? processor._submitChunkMaxDraws
        : isCold
          ? COLD_SUBMIT_CHUNK_MAX_DRAWS
          : WARM_SUBMIT_CHUNK_MAX_DRAWS;
    target.maxDispatchesPerComputePass =
      processor && typeof processor._maxDispatchesPerComputePass === 'number'
        ? processor._maxDispatchesPerComputePass
        : isCold
          ? COLD_MAX_DISPATCHES_PER_COMPUTE_PASS
          : WARM_MAX_DISPATCHES_PER_COMPUTE_PASS;
    target.maxEncodeMs =
      processor && typeof processor._submitChunkMaxEncodeMs === 'number'
        ? processor._submitChunkMaxEncodeMs
        : DEFAULT_SUBMIT_CHUNK_MAX_ENCODE_MS;
    return target;
  }

  function resolveAdaptiveMaxDispatchesPerComputePass(processor) {
    if (processor && typeof processor._maxDispatchesPerComputePass === 'number') {
      return processor._maxDispatchesPerComputePass;
    }
    return isProcessorColdCompileActive(processor)
      ? COLD_MAX_DISPATCHES_PER_COMPUTE_PASS
      : WARM_MAX_DISPATCHES_PER_COMPUTE_PASS;
  }

  /**
   * Decides whether the open command encoder should flush a mid-frame submit chunk at a clean
   * pass boundary. Honors explicit overrides, adaptive warm/cold count caps, and a TDR-safe
   * elapsed encode-time cap (optionally strided by `clockStride` passes to avoid calling
   * `performance.now()` on every pass boundary when count thresholds are not hit).
   */
  function shouldFlushSubmitChunkAtPassBoundary(processor, ps, limitsScratch, force, clockStride) {
    if (force === true) return true;
    if (!ps) return false;
    const limits = resolveAdaptiveSubmitChunkLimits(processor, limitsScratch);
    const passes = ps.chunkPassCount || 0;
    const dispatches = ps.chunkDispatchCount || 0;
    const draws = ps.chunkDrawCount || 0;
    if (limits.maxPasses > 0 && passes >= limits.maxPasses) return true;
    if (limits.maxDispatches > 0 && dispatches >= limits.maxDispatches) return true;
    if (limits.maxDraws > 0 && draws >= limits.maxDraws) return true;
    if (
      limits.maxEncodeMs > 0 &&
      typeof ps.chunkStartMs === 'number' &&
      ps.chunkStartMs > 0 &&
      (passes > 0 || dispatches > 0 || draws > 0)
    ) {
      const effectiveStride =
        typeof clockStride === 'number' && clockStride >= 1
          ? clockStride | 0
          : processor &&
              typeof processor._submitChunkClockCheckStride === 'number' &&
              processor._submitChunkClockCheckStride >= 1
            ? processor._submitChunkClockCheckStride | 0
            : 1;
      const mustCheckClock =
        effectiveStride <= 1 ||
        limits.maxEncodeMs <= 4 ||
        Boolean(processor && processor._gpuBreadcrumbs) ||
        passes === 0 ||
        ((effectiveStride & (effectiveStride - 1)) === 0
          ? (passes & (effectiveStride - 1)) === 0
          : passes % effectiveStride === 0);
      if (mustCheckClock) {
        const elapsedMs = getNowMs(processor) - ps.chunkStartMs;
        if (elapsedMs >= limits.maxEncodeMs) return true;
      }
    }
    return false;
  }

  /**
   * Submits a single GPUCommandBuffer using a reusable 1-element scratch array to avoid
   * per-submit `[cb]` array allocations, clearing slot 0 in `finally` to avoid retaining `cb`.
   * When `allowScratch` is omitted/false, only reuses the scratch array for real browser
   * `GPUQueue` instances or queues opting in via `_noRetainSubmitList = true` so unit-test
   * mock queues that retain `cbs` without slicing never observe a cleared `[null]` slot.
   */
  function submitSingleCommandBuffer(queue, cb, scratchList, allowScratch = false) {
    const canReuse =
      Array.isArray(scratchList) &&
      scratchList.length === 1 &&
      (allowScratch === true ||
        (queue && queue._noRetainSubmitList === true) ||
        (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue));
    if (canReuse) {
      scratchList[0] = cb;
      try {
        queue.submit(scratchList);
      } finally {
        scratchList[0] = null;
      }
      return;
    }
    queue.submit([cb]);
  }

  // ---------------------------------------------------------------------------
  // Bounded BGL compatibility memo table
  // ---------------------------------------------------------------------------

  function packBglPairKey(actualBglId, expectedBglId) {
    if (
      Number.isInteger(actualBglId) &&
      Number.isInteger(expectedBglId) &&
      actualBglId >= 0 &&
      expectedBglId >= 0 &&
      actualBglId < BGL_KEY_STRIDE &&
      expectedBglId < BGL_KEY_STRIDE
    ) {
      return actualBglId * BGL_KEY_STRIDE + expectedBglId;
    }
    return `${actualBglId}:${expectedBglId}`;
  }

  class BglCompatMemo {
    constructor(maxEntries = DEFAULT_BGL_COMPAT_MEMO_MAX_ENTRIES) {
      this.maxEntries = Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : DEFAULT_BGL_COMPAT_MEMO_MAX_ENTRIES;
      this._entries = new Map();
      this._keysByBgl = new Map();
      this.hits = 0;
      this.misses = 0;
      this.invalidations = 0;
      this.evictions = 0;
      this.clears = 0;
    }

    get size() {
      return this._entries.size;
    }

    _linkKey(bglId, key) {
      let set = this._keysByBgl.get(bglId);
      if (!set) {
        set = new Set();
        this._keysByBgl.set(bglId, set);
      }
      set.add(key);
    }

    _unlinkKey(bglId, key) {
      const set = this._keysByBgl.get(bglId);
      if (!set) return;
      set.delete(key);
      if (set.size === 0) {
        this._keysByBgl.delete(bglId);
      }
    }

    get(actualBglId, expectedBglId, recA, recB) {
      const key = packBglPairKey(actualBglId, expectedBglId);
      const entry = this._entries.get(key);
      if (!entry) {
        this.misses += 1;
        return undefined;
      }
      const entriesA = recA ? recA.entries : null;
      const entriesB = recB ? recB.entries : null;
      const lenA = Array.isArray(entriesA) ? entriesA.length : -1;
      const lenB = Array.isArray(entriesB) ? entriesB.length : -1;
      if (
        entry.recA === recA &&
        entry.recB === recB &&
        entry.entriesA === entriesA &&
        entry.entriesB === entriesB &&
        entry.lenA === lenA &&
        entry.lenB === lenB
      ) {
        this.hits += 1;
        return entry.compatible;
      }
      this.misses += 1;
      return undefined;
    }

    set(actualBglId, expectedBglId, recA, recB, compatible) {
      const key = packBglPairKey(actualBglId, expectedBglId);
      const entriesA = recA ? recA.entries : null;
      const entriesB = recB ? recB.entries : null;
      const lenA = Array.isArray(entriesA) ? entriesA.length : -1;
      const lenB = Array.isArray(entriesB) ? entriesB.length : -1;
      const existing = this._entries.get(key);
      if (existing) {
        existing.recA = recA;
        existing.recB = recB;
        existing.entriesA = entriesA;
        existing.entriesB = entriesB;
        existing.lenA = lenA;
        existing.lenB = lenB;
        existing.compatible = Boolean(compatible);
        return;
      }
      if (this._entries.size >= this.maxEntries) {
        const oldestKey = this._entries.keys().next().value;
        if (oldestKey !== undefined) {
          const oldEntry = this._entries.get(oldestKey);
          this._entries.delete(oldestKey);
          if (oldEntry) {
            this._unlinkKey(oldEntry.a, oldestKey);
            if (oldEntry.b !== oldEntry.a) {
              this._unlinkKey(oldEntry.b, oldestKey);
            }
          }
          this.evictions += 1;
        }
      }
      this._entries.set(key, {
        a: actualBglId,
        b: expectedBglId,
        recA,
        recB,
        entriesA,
        entriesB,
        lenA,
        lenB,
        compatible: Boolean(compatible),
      });
      this._linkKey(actualBglId, key);
      if (expectedBglId !== actualBglId) {
        this._linkKey(expectedBglId, key);
      }
    }

    invalidateBgl(bglId) {
      const keySet = this._keysByBgl.get(bglId);
      if (!keySet || keySet.size === 0) return false;
      this._keysByBgl.delete(bglId);
      for (const key of keySet) {
        const entry = this._entries.get(key);
        this._entries.delete(key);
        if (entry) {
          if (entry.a !== bglId) this._unlinkKey(entry.a, key);
          if (entry.b !== bglId) this._unlinkKey(entry.b, key);
        }
      }
      this.invalidations += 1;
      return true;
    }

    clear() {
      if (this._entries.size === 0 && this._keysByBgl.size === 0) return;
      this._entries.clear();
      this._keysByBgl.clear();
      this.clears += 1;
    }
  }

  const bglCompatMemosByRsExt = new WeakMap();

  function getBglCompatMemo(rsExt) {
    if (!rsExt || typeof rsExt !== 'object') return null;
    return bglCompatMemosByRsExt.get(rsExt) || null;
  }

  function getOrCreateBglCompatMemo(rsExt) {
    if (!rsExt || typeof rsExt !== 'object') return null;
    let memo = bglCompatMemosByRsExt.get(rsExt);
    if (!memo) {
      memo = new BglCompatMemo(DEFAULT_BGL_COMPAT_MEMO_MAX_ENTRIES);
      bglCompatMemosByRsExt.set(rsExt, memo);
    }
    return memo;
  }

  function invalidateBglCompatMemoForId(rsExt, bglId) {
    if (!rsExt || typeof rsExt !== 'object') return false;
    const memo = bglCompatMemosByRsExt.get(rsExt);
    if (!memo) return false;
    return memo.invalidateBgl(bglId);
  }

  function clearBglCompatMemo(rsExt) {
    if (!rsExt || typeof rsExt !== 'object') return;
    const memo = bglCompatMemosByRsExt.get(rsExt);
    if (memo) memo.clear();
  }

  // ---------------------------------------------------------------------------
  // Per-draw / per-dispatch watermark helpers
  // ---------------------------------------------------------------------------

  function invalidateDrawWatermarks(ps) {
    if (!ps) return;
    ps.verifiedRenderPass = null;
    ps.verifiedRenderPassId = -1;
    ps.verifiedRenderPipeId = null;
    ps.verifiedRenderPipe = null;
    ps.verifiedRenderBgGen = -1;
    ps.verifiedRenderVbGen = -1;
    ps.verifiedComputePass = null;
    ps.verifiedComputePassId = -1;
    ps.verifiedComputePipe = null;
    ps.verifiedComputeBgGen = -1;
  }

  function notePassOpened(ps) {
    if (!ps) return 0;
    const nextId = ((ps.activePassId | 0) + 1) | 0;
    ps.activePassId = nextId;
    invalidateDrawWatermarks(ps);
    if (ps.compileDemand) ps.compileDemand.noteRenderPass(); // compile_demand_priority.js: earlier compute feeds this pass
    return nextId;
  }

  /**
   * True when the active render pass + pipeline + bind groups + vertex buffers match the
   * previously validated & executed draw, and no storage-texture write hazard requires a
   * cross-draw pass split.
   */
  function isRenderDrawWatermarkValid(processor, ps, pass, activePipelineId, activePipeline) {
    if (!ps || !pass || activePipelineId === null || !activePipeline || activePipeline.destroyed === true) {
      return false;
    }
    if (
      ps.specializedActiveKey !== null ||
      ps.deferredRenderBindGroupsMask !== 0 ||
      (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0)
    ) {
      return false;
    }
    if (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) {
      return false;
    }
    const aps = processor && processor._activePassState;
    if (!aps || aps.pipeline !== activePipeline) {
      return false;
    }
    return (
      ps.verifiedRenderPass === pass &&
      ps.verifiedRenderPassId === (ps.activePassId | 0) &&
      ps.verifiedRenderPipeId === activePipelineId &&
      ps.verifiedRenderPipe === activePipeline &&
      ps.verifiedRenderBgGen === (ps.bindGroupStateGen || 0) &&
      ps.verifiedRenderVbGen === (ps.vbStateGen || 0)
    );
  }

  function stampRenderDrawWatermark(processor, ps, pass, activePipelineId, activePipeline) {
    if (!ps || !pass || activePipelineId === null || !activePipeline || activePipeline.destroyed === true) {
      return;
    }
    if (ps.specializedActiveKey !== null || (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0)) {
      return;
    }
    ps.verifiedRenderPass = pass;
    ps.verifiedRenderPassId = ps.activePassId | 0;
    ps.verifiedRenderPipeId = activePipelineId;
    ps.verifiedRenderPipe = activePipeline;
    ps.verifiedRenderBgGen = ps.bindGroupStateGen || 0;
    ps.verifiedRenderVbGen = ps.vbStateGen || 0;
  }

  function isComputeDispatchWatermarkValid(ps, pass, activePipe) {
    if (!ps || !pass || !activePipe || activePipe.destroyed === true) {
      return false;
    }
    return (
      ps.verifiedComputePass === pass &&
      ps.verifiedComputePassId === (ps.activePassId | 0) &&
      ps.verifiedComputePipe === activePipe &&
      ps.verifiedComputeBgGen === (ps.bindGroupStateGen || 0)
    );
  }

  function stampComputeDispatchWatermark(ps, pass, activePipe) {
    if (!ps || !pass || !activePipe || activePipe.destroyed === true) {
      return;
    }
    ps.verifiedComputePass = pass;
    ps.verifiedComputePassId = ps.activePassId | 0;
    ps.verifiedComputePipe = activePipe;
    ps.verifiedComputeBgGen = ps.bindGroupStateGen || 0;
  }

  // ---------------------------------------------------------------------------
  // Per-device maxVertexBuffers cache & active pass target-size cache
  // ---------------------------------------------------------------------------

  const maxVertexBuffersCacheByDevice = new WeakMap();

  function resolveCachedMaxVertexBuffers(deviceOrLimits, defaultMax = 8) {
    if (!deviceOrLimits || typeof deviceOrLimits !== 'object') {
      return null;
    }
    const cached = maxVertexBuffersCacheByDevice.get(deviceOrLimits);
    if (cached !== undefined) {
      return cached;
    }
    const rawLimits = deviceOrLimits.limits;
    const limits = rawLimits && typeof rawLimits === 'object' ? rawLimits : null;
    let resolved = null;
    if (
      limits &&
      typeof limits.maxVertexBuffers === 'number' &&
      Number.isFinite(limits.maxVertexBuffers) &&
      limits.maxVertexBuffers > 0
    ) {
      resolved = Math.floor(limits.maxVertexBuffers);
    } else if (limits || (typeof GPUDevice !== 'undefined' && deviceOrLimits instanceof GPUDevice)) {
      resolved = defaultMax;
    }
    maxVertexBuffersCacheByDevice.set(deviceOrLimits, resolved);
    return resolved;
  }

  function invalidateCachedMaxVertexBuffers(deviceOrLimits) {
    if (deviceOrLimits && typeof deviceOrLimits === 'object') {
      maxVertexBuffersCacheByDevice.delete(deviceOrLimits);
    }
  }

  function clearCachedPassTargetSize(ps) {
    if (!ps) return;
    ps.cachedPassTargetPass = null;
    ps.cachedPassTargetW = 0;
    ps.cachedPassTargetH = 0;
  }

  function resolvePassTargetSizeFromSources(processor, ps, pass, rsExt, out) {
    if (!processor) return null;
    if (rsExt && rsExt._activePass !== null && rsExt._activePass === pass) {
      const ts = rsExt._activePassTargetSize;
      if (
        ts &&
        typeof ts.width === 'number' &&
        typeof ts.height === 'number' &&
        Number.isFinite(ts.width) &&
        Number.isFinite(ts.height) &&
        ts.width >= 1 &&
        ts.height >= 1
      ) {
        out.width = Math.floor(ts.width);
        out.height = Math.floor(ts.height);
        return out;
      }
    }
    if (ps) {
      const tex = ps.swapchainTexture;
      if (
        tex &&
        typeof tex.width === 'number' &&
        typeof tex.height === 'number' &&
        Number.isFinite(tex.width) &&
        Number.isFinite(tex.height) &&
        tex.width >= 1 &&
        tex.height >= 1
      ) {
        out.width = Math.floor(tex.width);
        out.height = Math.floor(tex.height);
        return out;
      }
      const sw = ps.activeSwapchain;
      if (
        sw &&
        typeof sw.width === 'number' &&
        typeof sw.height === 'number' &&
        Number.isFinite(sw.width) &&
        Number.isFinite(sw.height) &&
        sw.width >= 1 &&
        sw.height >= 1
      ) {
        out.width = Math.floor(sw.width);
        out.height = Math.floor(sw.height);
        return out;
      }
    }
    if (
      typeof processor._viewportWidth === 'number' &&
      typeof processor._viewportHeight === 'number' &&
      Number.isFinite(processor._viewportWidth) &&
      Number.isFinite(processor._viewportHeight) &&
      processor._viewportWidth >= 1 &&
      processor._viewportHeight >= 1
    ) {
      out.width = Math.floor(processor._viewportWidth);
      out.height = Math.floor(processor._viewportHeight);
      return out;
    }
    const canvas = processor.ctx && processor.ctx.canvas ? processor.ctx.canvas : processor.canvas;
    if (
      canvas &&
      typeof canvas.width === 'number' &&
      typeof canvas.height === 'number' &&
      Number.isFinite(canvas.width) &&
      Number.isFinite(canvas.height) &&
      canvas.width >= 1 &&
      canvas.height >= 1
    ) {
      out.width = Math.floor(canvas.width);
      out.height = Math.floor(canvas.height);
      return out;
    }
    return null;
  }

  const _scratchCacheSize = { width: 0, height: 0 };

  function cacheActivePassTargetSize(processor, ps, pass, rsExt) {
    if (!ps || !pass) {
      clearCachedPassTargetSize(ps);
      return false;
    }
    const resolved = resolvePassTargetSizeFromSources(processor, ps, pass, rsExt, _scratchCacheSize);
    if (resolved && resolved.width >= 1 && resolved.height >= 1) {
      ps.cachedPassTargetPass = pass;
      ps.cachedPassTargetW = resolved.width;
      ps.cachedPassTargetH = resolved.height;
      return true;
    }
    clearCachedPassTargetSize(ps);
    return false;
  }

  const api = {
    COLD_SUBMIT_CHUNK_MAX_PASSES,
    COLD_SUBMIT_CHUNK_MAX_DISPATCHES,
    COLD_SUBMIT_CHUNK_MAX_DRAWS,
    COLD_MAX_DISPATCHES_PER_COMPUTE_PASS,
    WARM_SUBMIT_CHUNK_MAX_PASSES,
    WARM_SUBMIT_CHUNK_MAX_DISPATCHES,
    WARM_SUBMIT_CHUNK_MAX_DRAWS,
    WARM_MAX_DISPATCHES_PER_COMPUTE_PASS,
    DEFAULT_SUBMIT_CHUNK_MAX_ENCODE_MS,
    DEFAULT_SUBMIT_CHUNK_CLOCK_STRIDE,
    DEFAULT_BGL_COMPAT_MEMO_MAX_ENTRIES,
    isProcessorColdCompileActive,
    resolveAdaptiveSubmitChunkLimits,
    resolveAdaptiveMaxDispatchesPerComputePass,
    shouldFlushSubmitChunkAtPassBoundary,
    submitSingleCommandBuffer,
    BglCompatMemo,
    getBglCompatMemo,
    getOrCreateBglCompatMemo,
    invalidateBglCompatMemoForId,
    clearBglCompatMemo,
    invalidateDrawWatermarks,
    notePassOpened,
    isRenderDrawWatermarkValid,
    stampRenderDrawWatermark,
    isComputeDispatchWatermarkValid,
    stampComputeDispatchWatermark,
    resolveCachedMaxVertexBuffers,
    invalidateCachedMaxVertexBuffers,
    clearCachedPassTargetSize,
    resolvePassTargetSizeFromSources,
    cacheActivePassTargetSize,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassPerfHelpers = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
