'use strict';

// #2419 sync-resolve for cold small pipelines (`?pipelineWaitMs=X`, `?pipelineWaitAll=1`, `?pipelineWaitMs=0` opt-out).
//
// In default worker mode, a triple-bounded TDR-safe sync-resolve is active so cold small shaders
// compile synchronously in flush preflight (before wgpu_pass_flush_preflight drops pending draws or
// dispatches) without risking a Chrome GPU-process TDR (`DXGI_ERROR_DEVICE_HUNG`):
//   - per-pipeline WGSL <= 48 KiB (and never mega shaders or still-fetching ranged shaders),
//   - <= 4 sync compiles per frame (<= 2 while blocking readbacks are in flight, 0 after recovery),
//   - <= 128 KiB total sync-compiled WGSL per frame,
//   - <= 12 ms worker wall-clock budget per frame.
// Explicit `?pipelineWaitMs=0` disables it completely; explicit `?pipelineWaitMs=X` overrides the
// budget (swapchain render passes with 64 KiB cap unless `?pipelineWaitAll=1` lifts pass/size caps)
// without count/byte caps so explicit benchmarks keep exact behavior.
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
  const DEFAULT_SAFE_WAIT_MS = 12;
  const DEFAULT_SAFE_MAX_WGSL_BYTES = 49152;
  const DEFAULT_MAX_SYNC_COMPILES_PER_FRAME = 4;
  const DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES = 2;
  const DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME = 131072;

  function defaultNowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
  }

  /** `?pipelineWaitMs=` -> 0..1000 ms (0 = off). */
  function normalizeWaitMs(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return Math.min(MAX_WAIT_MS, n);
  }

  function normalizeNonNegCap(value, fallback) {
    if (value === Infinity) return Infinity;
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) return Math.floor(value);
    return fallback;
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
      this.allPasses = opts.allPasses === true;
      this.defaultMode = opts.defaultMode === true;
      this.allowCompute = opts.allowCompute !== undefined ? opts.allowCompute === true : this.allPasses;
      this.skipMega = opts.skipMega !== undefined ? opts.skipMega === true : this.defaultMode;
      this.disableAfterDeviceRecovery = opts.disableAfterDeviceRecovery === true;
      const maxBytes = Number(opts.maxWgslBytes);
      if (opts.maxWgslBytes === Infinity) {
        this.maxWgslBytes = Infinity;
      } else if (Number.isInteger(maxBytes) && maxBytes > 0) {
        this.maxWgslBytes = maxBytes;
      } else if (this.defaultMode) {
        this.maxWgslBytes = DEFAULT_SAFE_MAX_WGSL_BYTES;
      } else {
        this.maxWgslBytes = this.allPasses ? Infinity : DEFAULT_MAX_WGSL_BYTES;
      }
      this.maxSyncCompilesPerFrame = normalizeNonNegCap(
        opts.maxSyncCompilesPerFrame,
        this.defaultMode ? DEFAULT_MAX_SYNC_COMPILES_PER_FRAME : Infinity
      );
      const defaultBlockingCap = this.defaultMode
        ? Math.min(this.maxSyncCompilesPerFrame, DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES)
        : Number.isFinite(this.maxSyncCompilesPerFrame)
          ? this.maxSyncCompilesPerFrame === 0 ? 0 : Math.max(1, Math.floor(this.maxSyncCompilesPerFrame / 2))
          : Infinity;
      this.blockingReadbackMaxSyncCompiles = normalizeNonNegCap(
        opts.blockingReadbackMaxSyncCompiles,
        defaultBlockingCap
      );
      this.maxSyncWgslBytesPerFrame = normalizeNonNegCap(
        opts.maxSyncWgslBytesPerFrame,
        this.defaultMode ? DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME : Infinity
      );
      this._processor = opts.processor || null;
      this._now = typeof opts.now === 'function' ? opts.now : defaultNowMs;
      this._log = typeof opts.log === 'function' ? opts.log : null;
      this._frame = -1;
      this._spentMs = 0;
      this._syncCompilesThisFrame = 0;
      this._syncWgslBytesThisFrame = 0;
      this.stats = {
        ready: 0,
        notReady: 0,
        budgetSkips: 0,
        tooLarge: 0,
        ranged: 0,
        waitedMs: 0,
        maxWaitMs: 0,
        compileCapSkips: 0,
        wgslBudgetSkips: 0,
        recoverySkips: 0,
        megaSkips: 0,
        preflightReady: 0,
        computeReady: 0,
      };
    }

    _resolveCore(processor, kind, pipelineId, rsExtOverride, fromPreflight) {
      const frame = processor.frameCount;
      if (frame !== this._frame) {
        this._frame = frame;
        this._spentMs = 0;
        this._syncCompilesThisFrame = 0;
        this._syncWgslBytesThisFrame = 0;
      }
      if (this.disableAfterDeviceRecovery && ((processor._deviceGeneration | 0) > 0)) {
        this.stats.recoverySkips += 1;
        return false;
      }
      const blockingRb =
        typeof processor._inFlightBlockingReadbackMaps === 'number' &&
        processor._inFlightBlockingReadbackMaps > 0;
      const compileCap = blockingRb ? this.blockingReadbackMaxSyncCompiles : this.maxSyncCompilesPerFrame;
      if (this._syncCompilesThisFrame >= compileCap) {
        this.stats.compileCapSkips += 1;
        return false;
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
      const job = entry && entry.job ? entry.job : null;
      if (this.skipMega && job && job.isMegaShader === true) {
        this.stats.megaSkips += 1;
        return false;
      }
      const wgslBytes = job && typeof job.wgslBytes === 'number' && job.wgslBytes > 0 ? job.wgslBytes : 0;
      if (wgslBytes > this.maxWgslBytes) {
        this.stats.tooLarge += 1;
        return false;
      }
      if (
        Number.isFinite(this.maxSyncWgslBytesPerFrame) &&
        this._syncWgslBytesThisFrame + wgslBytes > this.maxSyncWgslBytesPerFrame
      ) {
        this.stats.wgslBudgetSkips += 1;
        return false;
      }
      const rsExt =
        (rsExtOverride && typeof rsExtOverride.resolveAsyncPipelineNow === 'function' ? rsExtOverride : null) ||
        (typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null) ||
        (processor._renderStatePackets && typeof processor._renderStatePackets.resolveAsyncPipelineNow === 'function'
          ? processor._renderStatePackets
          : null);
      if (!rsExt || typeof rsExt.resolveAsyncPipelineNow !== 'function') return false;
      const targetKind = kind === 'compute' ? 'compute' : 'render';
      const t0 = this._now();
      const status = rsExt.resolveAsyncPipelineNow(targetKind, pipelineId);
      const ms = Math.max(0, this._now() - t0);
      this._spentMs += ms;
      this.stats.waitedMs += ms;
      if (ms > this.stats.maxWaitMs) this.stats.maxWaitMs = ms;
      const liveMap = targetKind === 'compute' ? processor.computePipelines : processor.pipelines;
      const ok = status === 'ready' && Boolean(liveMap && liveMap.get(pipelineId));
      if (ok) {
        this._syncCompilesThisFrame += 1;
        this._syncWgslBytesThisFrame += wgslBytes;
        this.stats.ready += 1;
        if (fromPreflight) this.stats.preflightReady += 1;
        if (targetKind === 'compute') this.stats.computeReady += 1;
      } else {
        this.stats.notReady += 1;
      }
      const total = this.stats.ready + this.stats.notReady;
      if (this._log && (total & (total - 1)) === 0) {
        const s = this.stats;
        this._log(
          'info',
          `[pipeline_wait] mode=${this.defaultMode ? 'safe-default' : 'explicit'} budgetMs=${this.budgetMs} scope=${this.allPasses ? 'all' : 'swapchain'} ready=${s.ready} preflight=${s.preflightReady} compute=${s.computeReady} notReady=${s.notReady} budgetSkips=${s.budgetSkips} capSkips=${s.compileCapSkips} wgslCapSkips=${s.wgslBudgetSkips} tooLarge=${s.tooLarge} megaSkips=${s.megaSkips} ranged=${s.ranged} recoverySkips=${s.recoverySkips} waitedMs=${Math.round(s.waitedMs)} maxWaitMs=${Math.round(s.maxWaitMs)} frame=${frame}`
        );
      }
      return ok;
    }

    /**
     * Called for a draw whose render pipeline `pipelineId` is still compiling. Returns true when the
     * pipeline was built now and is in `processor.pipelines` (the caller re-runs the draw).
     */
    tryResolve(processor, ps, pipelineId) {
      if (this.budgetMs <= 0 || !processor || (!this.allPasses && !activePassWritesSwapchain(ps))) return false;
      return this._resolveCore(processor, 'render', pipelineId, null, false);
    }

    /**
     * Called from wgpu_pass_flush_preflight before stripping setPipeline/setComputePipeline and its
     * draws/dispatches. Accepts `(kind, pipelineId, opts)` or `(processor, kind, pipelineId, opts)`.
     */
    tryResolveInPreflight(kindOrProcessor, idOrKind, optsOrId, maybeOpts) {
      let processor;
      let kind;
      let pipelineId;
      let opts;
      if (typeof kindOrProcessor === 'string') {
        kind = kindOrProcessor;
        pipelineId = idOrKind;
        opts = optsOrId && typeof optsOrId === 'object' ? optsOrId : null;
        processor = (opts && opts.processor) || this._processor || null;
      } else {
        processor = kindOrProcessor || this._processor || null;
        kind = idOrKind;
        pipelineId = optsOrId;
        opts = maybeOpts && typeof maybeOpts === 'object' ? maybeOpts : null;
      }
      if (this.budgetMs <= 0 || !processor) return false;
      const isCompute = kind === 'compute';
      if (isCompute) {
        if (!this.allowCompute) return false;
      } else {
        const isSwapchain = Boolean(opts && opts.isSwapchain === true);
        if (!this.allPasses && !isSwapchain) return false;
      }
      return this._resolveCore(processor, isCompute ? 'compute' : 'render', pipelineId, opts ? opts.rsExt : null, true);
    }
  }

  /** Installs `processor._presentPipelineWait` when `waitMs` > 0; `allPasses` (`?pipelineWaitAll=1`) waits in every render pass. */
  function installIfEnabled(processor, waitMs, allPasses) {
    if (!processor || normalizeWaitMs(waitMs) <= 0) return null;
    const log = typeof processor._logDiagnostic === 'function' ? (level, line) => processor._logDiagnostic(level, line) : null;
    const wait = new PresentPipelineWait({
      processor,
      waitMs,
      log,
      allPasses: allPasses === true || allPasses === 1 || allPasses === '1',
    });
    processor._presentPipelineWait = wait;
    return wait;
  }

  /**
   * Worker init entrypoint: installs the triple-bounded TDR-safe default when `waitMs` is omitted,
   * honors explicit `?pipelineWaitMs=0` / `false` opt-out, and preserves explicit `?pipelineWaitMs=X` overrides.
   */
  function installForWorker(processor, waitMs, allPasses) {
    if (!processor) return null;
    if (waitMs === 0 || waitMs === '0' || waitMs === false) return null;
    if (waitMs !== undefined && waitMs !== null && waitMs !== '') {
      return installIfEnabled(processor, waitMs, allPasses);
    }
    const log = typeof processor._logDiagnostic === 'function' ? (level, line) => processor._logDiagnostic(level, line) : null;
    const wait = new PresentPipelineWait({
      processor,
      waitMs: DEFAULT_SAFE_WAIT_MS,
      log,
      allPasses: true,
      allowCompute: true,
      maxWgslBytes: DEFAULT_SAFE_MAX_WGSL_BYTES,
      maxSyncCompilesPerFrame: DEFAULT_MAX_SYNC_COMPILES_PER_FRAME,
      blockingReadbackMaxSyncCompiles: DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES,
      maxSyncWgslBytesPerFrame: DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME,
      disableAfterDeviceRecovery: true,
      skipMega: true,
      defaultMode: true,
    });
    processor._presentPipelineWait = wait;
    return wait;
  }

  const api = Object.freeze({
    DEFAULT_MAX_WGSL_BYTES,
    DEFAULT_SAFE_WAIT_MS,
    DEFAULT_SAFE_MAX_WGSL_BYTES,
    DEFAULT_MAX_SYNC_COMPILES_PER_FRAME,
    DEFAULT_BLOCKING_RB_MAX_SYNC_COMPILES,
    DEFAULT_MAX_SYNC_WGSL_BYTES_PER_FRAME,
    normalizeWaitMs,
    activePassWritesSwapchain,
    PresentPipelineWait,
    installIfEnabled,
    installForWorker,
  });

  if (root && typeof root === 'object') root.PlayGta6PresentPipelineWait = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
