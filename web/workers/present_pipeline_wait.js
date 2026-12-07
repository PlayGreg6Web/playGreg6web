'use strict';

// #2419 opt-in short stall for swapchain pipelines (`?pipelineWaitMs=X`, default 0 = off).
//
// A draw in a render pass that writes the swapchain (the composite / UI pass) whose render pipeline
// is still compiling is normally skipped, so the presented frame misses that pass. With a budget X
// the pipeline is compiled synchronously right there (AsyncPipelineCache.compileNowSync through
// render_state_packets.resolveAsyncPipelineNow, the same path ?computeNoSkip uses) and the draw
// runs this frame. "Expected soon" = its WGSL is already fetched and at most `maxWgslBytes`
// (default 64 KiB); larger ones and pipelines still waiting for their ranged WGSL keep the skip.
// The frame stops waiting once X ms of synchronous compiles were spent in it; one compile may run
// past X (a compile cannot be cut short). Draws in other passes are never waited for, unless
// `?pipelineWaitAll=1`: then a still-compiling pipeline is built in every render pass and the WGSL
// size limit is lifted (the per-frame budget still bounds the stall). At world entry most scene
// pipelines are still compiling; without it their draws are dropped and the scene targets stay
// black, so whole frames present black (#2419).
//
// UMD: classic Web Workers (importScripts -> globalThis.PlayGta6PresentPipelineWait) and Node CommonJS.
(function initPlayGta6PresentPipelineWait(root) {
  if (root && typeof root === 'object' && root.PlayGta6PresentPipelineWait) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6PresentPipelineWait;
    return;
  }

  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const MAX_WAIT_MS = 1000;
  const DEFAULT_MAX_WGSL_BYTES = 65536;

  function defaultNowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
  }

  /** `?pipelineWaitMs=` -> 0..1000 ms (0 = off). */
  function normalizeWaitMs(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return Math.min(MAX_WAIT_MS, n);
  }

  /** True when the open render pass of present state `ps` writes the swapchain (canvas) texture. */
  function activePassWritesSwapchain(ps) {
    if (!ps || ps.activePassKind !== 'render') return false;
    if (ps.activeRenderPassIsSwapchain === true) return true;
    const desc = ps.activeRenderPassDesc;
    const colors = desc && desc.colorAttachments;
    if (!colors) return false;
    const swapView = ps.swapchainView || null;
    for (let i = 0; i < colors.length; i += 1) {
      const att = colors[i];
      if (!att) continue;
      if (att.textureId === SWAPCHAIN_TEXTURE_ID) return true;
      if (swapView !== null && att.view === swapView) return true;
    }
    return false;
  }

  class PresentPipelineWait {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this.budgetMs = normalizeWaitMs(opts.waitMs);
      const maxBytes = Number(opts.maxWgslBytes);
      this.allPasses = opts.allPasses === true;
      this.maxWgslBytes = Number.isInteger(maxBytes) && maxBytes > 0 ? maxBytes : this.allPasses ? Infinity : DEFAULT_MAX_WGSL_BYTES;
      this._now = typeof opts.now === 'function' ? opts.now : defaultNowMs;
      this._log = typeof opts.log === 'function' ? opts.log : null;
      this._frame = -1;
      this._spentMs = 0;
      this.stats = { ready: 0, notReady: 0, budgetSkips: 0, tooLarge: 0, ranged: 0, waitedMs: 0, maxWaitMs: 0 };
    }

    /**
     * Called for a draw whose render pipeline `pipelineId` is still compiling. Returns true when the
     * pipeline was built now and is in `processor.pipelines` (the caller re-runs the draw).
     */
    tryResolve(processor, ps, pipelineId) {
      if (this.budgetMs <= 0 || !processor || (!this.allPasses && !activePassWritesSwapchain(ps))) return false;
      const frame = processor.frameCount;
      if (frame !== this._frame) {
        this._frame = frame;
        this._spentMs = 0;
      }
      if (this._spentMs >= this.budgetMs) {
        this.stats.budgetSkips += 1;
        return false;
      }
      if (processor._pendingRangedPipelines && processor._pendingRangedPipelines.has(pipelineId)) {
        this.stats.ranged += 1;
        return false;
      }
      const asyncCache = processor.asyncPipelineCache;
      const entry = asyncCache && asyncCache._entries ? asyncCache._entries.get(pipelineId) : null;
      const wgslBytes = entry && entry.job && typeof entry.job.wgslBytes === 'number' ? entry.job.wgslBytes : 0;
      if (wgslBytes > this.maxWgslBytes) {
        this.stats.tooLarge += 1;
        return false;
      }
      const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
      if (!rsExt || typeof rsExt.resolveAsyncPipelineNow !== 'function') return false;
      const t0 = this._now();
      const status = rsExt.resolveAsyncPipelineNow('render', pipelineId);
      const ms = Math.max(0, this._now() - t0);
      this._spentMs += ms;
      this.stats.waitedMs += ms;
      if (ms > this.stats.maxWaitMs) this.stats.maxWaitMs = ms;
      const ok = status === 'ready' && Boolean(processor.pipelines && processor.pipelines.get(pipelineId));
      if (ok) this.stats.ready += 1;
      else this.stats.notReady += 1;
      const total = this.stats.ready + this.stats.notReady;
      if (this._log && (total & (total - 1)) === 0) {
        const s = this.stats;
        this._log('info', `[pipeline_wait] budgetMs=${this.budgetMs} scope=${this.allPasses ? 'all' : 'swapchain'} ready=${s.ready} notReady=${s.notReady} budgetSkips=${s.budgetSkips} tooLarge=${s.tooLarge} ranged=${s.ranged} waitedMs=${Math.round(s.waitedMs)} maxWaitMs=${Math.round(s.maxWaitMs)} frame=${frame}`);
      }
      return ok;
    }
  }

  /** Installs `processor._presentPipelineWait` when `waitMs` > 0; `allPasses` (`?pipelineWaitAll=1`) waits in every render pass. */
  function installIfEnabled(processor, waitMs, allPasses) {
    if (!processor || normalizeWaitMs(waitMs) <= 0) return null;
    const log = typeof processor._logDiagnostic === 'function' ? (level, line) => processor._logDiagnostic(level, line) : null;
    const wait = new PresentPipelineWait({ waitMs, log, allPasses: allPasses === true || allPasses === 1 || allPasses === '1' });
    processor._presentPipelineWait = wait;
    return wait;
  }

  const api = Object.freeze({
    DEFAULT_MAX_WGSL_BYTES,
    normalizeWaitMs,
    activePassWritesSwapchain,
    PresentPipelineWait,
    installIfEnabled,
  });

  if (root && typeof root === 'object') root.PlayGta6PresentPipelineWait = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
