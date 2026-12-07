'use strict';

// Lazy PSO compile policy for the browser AsyncPipelineCache (#2419). Default ON in browsers with 3 DEMAND
// slots; configure with `?lazyPso=2..4` or opt out with `?lazyPso=0` / `?lazyPso=false` / `lazyPso: false`.
//
// Census (#2419): at world load the title creates ~1,160 PSOs in ~30 s, but only ~115 of them are drawn or
// dispatched in the first 400 s. Eagerly every PSO is compiled when it is created, one at a time (#2958), so
// draws that need a pipeline wait behind compiles nobody uses yet. With the policy on:
//  - a created PSO is only recorded: its job is queued with a deferred descriptor (the cache reports
//    `isAtCapacity()`, so pipeline_packet_codec defers shader materialization to the compile start);
//  - a draw / dispatch that needs it promotes it to DEMAND (promoteOnDraw) and it compiles right away, with
//    up to `demandSlots` DEMAND compiles in flight;
//  - the other recorded PSOs are compiled speculatively, one at a time, only while no DEMAND compile is
//    queued or in flight and none was seen for `idleMs`.
// The browser pipeline warm list (pipeline_warm_list.js) still prewarms known-used pipelines: with the policy
// on, held speculative jobs do not count as title compile work (`isDemandBusy`).
//
// Opt-ins (#2419 compile backlog): `?compileSlots=1..8` sets the total async compile slots (today: 3); the
// extra slots go to DEMAND compiles, speculative ones stay at 1. `?coldExit=demand` makes submit chunking
// (wgpu_pass_perf_helpers.js) leave "cold" once no DEMAND compile is queued or in flight, instead of waiting
// for the whole queue, held speculative jobs included, to drain.
//
// The same object also logs a throttled `[pso_compile]` line in the browser (policy on or off), so a run log
// shows the compile queue over time for A/B runs.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6LazyPsoCompile) and Node CommonJS.
(function initPlayGta6LazyPsoCompile(root) {
  const DEFAULT_DEMAND_SLOTS = 3;
  const MIN_DEMAND_SLOTS = 2;
  const MAX_DEMAND_SLOTS = 4;
  const DEFAULT_IDLE_MS = 1000;
  const DEFAULT_LOG_INTERVAL_MS = 15000;
  const MAX_COMPILE_SLOTS = 8;

  function defaultNow() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function defaultSetTimeout(fn, ms) {
    const t = setTimeout(fn, ms);
    if (t && typeof t.unref === 'function') t.unref();
    return t;
  }

  /**
   * `lazyPso` option / query value -> DEMAND slot count, or 0 when off.
   * undefined / null / true / 1 / 'on' -> default slots (3); 2..4 -> that many;
   * false / 0 / '0' / 'false' / 'off' / 'no' / invalid -> off (0).
   */
  function resolveDemandSlots(value) {
    if (value === undefined || value === null || value === true) return DEFAULT_DEMAND_SLOTS;
    if (value === false) return 0;
    if (typeof value === 'string') {
      const s = value.trim().toLowerCase();
      if (s === 'true' || s === 'on' || s === 'yes') return DEFAULT_DEMAND_SLOTS;
      if (s === '' || s === 'false' || s === 'off' || s === 'no') return 0;
      value = Number(s);
    }
    const n = Number(value);
    if (!Number.isInteger(n) || n <= 0) return 0;
    if (n === 1) return DEFAULT_DEMAND_SLOTS;
    return Math.min(MAX_DEMAND_SLOTS, Math.max(MIN_DEMAND_SLOTS, n));
  }

  /** `compileSlots` option / query value -> total async compile slots 1..8, or 0 (keep today's cap). */
  function resolveCompileSlots(value) {
    const n = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
    return Number.isInteger(n) && n >= 1 ? Math.min(MAX_COMPILE_SLOTS, n) : 0;
  }

  class LazyPsoPolicy {
    /**
     * @param {{enabled?: boolean, idleMs?: number, logIntervalMs?: number, now?: () => number,
     *   setTimeoutFn?: Function, logger?: {log?: Function} | null}} [opts]
     */
    constructor(opts = {}) {
      const o = opts && typeof opts === 'object' ? opts : {};
      this.enabled = o.enabled === undefined ? true : Boolean(o.enabled);
      this.demandColdExit = o.demandColdExit === true;
      this.idleMs = Number.isFinite(o.idleMs) && o.idleMs >= 0 ? Math.floor(o.idleMs) : DEFAULT_IDLE_MS;
      this.logIntervalMs =
        Number.isFinite(o.logIntervalMs) && o.logIntervalMs >= 0 ? Math.floor(o.logIntervalMs) : DEFAULT_LOG_INTERVAL_MS;
      this._now = typeof o.now === 'function' ? o.now : defaultNow;
      this._setTimeoutFn =
        typeof o.setTimeoutFn === 'function'
          ? o.setTimeoutFn
          : typeof setTimeout === 'function'
            ? defaultSetTimeout
            : null;
      this._logger = o.logger === undefined ? (typeof console !== 'undefined' ? console : null) : o.logger;
      this._lastDemandMs = -Infinity;
      this._wasDemandActive = false;
      this._wakeTimer = null;
      this._lastLogMs = 0;
      this._lastLoggedCompiled = -1;
      this._lastLoggedQueued = -1;
      this.stats = {
        holds: 0,
        wakes: 0,
        peakQueued: 0,
        peakDemandQueued: 0,
        peakDemandInFlight: 0,
      };
    }

    /** Whether a DEMAND compile is queued or in flight on `cache`. */
    _isDemandActive(cache) {
      return (cache._queuedDemandCount | 0) > 0 || (cache._inFlight | 0) - (cache._speculativeInFlight | 0) > 0;
    }

    /** Whether a pipeline a draw / dispatch needs is still compiling (the `?coldExit=demand` criterion). */
    isDemandPending(cache) {
      return Boolean(cache) && this._isDemandActive(cache);
    }

    /**
     * Title compile work for the warm list's "is the title busy" check: with the policy on, held
     * speculative jobs do not count.
     */
    isDemandBusy(cache) {
      if (!cache) return false;
      if (!this.enabled) return (cache._inFlight | 0) > 0 || (cache._queue && cache._queue.length > 0);
      return this._isDemandActive(cache) || (cache._speculativeInFlight | 0) > 0;
    }

    /**
     * Called by AsyncPipelineCache._pickNextJob: true while speculative (non-DEMAND) jobs must wait.
     * Schedules one wake-up for the end of the idle window so held jobs start without another event.
     */
    holdSpeculative(cache) {
      if (!this.enabled) return false;
      const now = this._now();
      const active = this._isDemandActive(cache);
      if (active || this._wasDemandActive) this._lastDemandMs = now;
      this._wasDemandActive = active;
      if (active) {
        this.stats.holds += 1;
        return true;
      }
      const remaining = this._lastDemandMs + this.idleMs - now;
      if (remaining <= 0) return false;
      this.stats.holds += 1;
      this._scheduleWake(cache, remaining);
      return true;
    }

    _scheduleWake(cache, delayMs) {
      if (this._wakeTimer !== null || typeof this._setTimeoutFn !== 'function') return;
      const gen = cache.generation;
      const fn = this._setTimeoutFn;
      this._wakeTimer = fn(() => {
        this._wakeTimer = null;
        this.stats.wakes += 1;
        if (typeof cache.pumpLazy === 'function') cache.pumpLazy(gen);
      }, Math.max(1, Math.ceil(delayMs)));
    }

    /** Called from AsyncPipelineCache._pump: peak tracking and the throttled `[pso_compile]` line. */
    observe(cache) {
      const queued = cache._queue ? cache._queue.length : 0;
      const demandQueued = cache._queuedDemandCount | 0;
      const demandInFlight = Math.max(0, (cache._inFlight | 0) - (cache._speculativeInFlight | 0));
      const s = this.stats;
      if (queued > s.peakQueued) s.peakQueued = queued;
      if (demandQueued > s.peakDemandQueued) s.peakDemandQueued = demandQueued;
      if (demandInFlight > s.peakDemandInFlight) s.peakDemandInFlight = demandInFlight;
      const logger = this._logger;
      if (!logger || typeof logger.log !== 'function' || this.logIntervalMs <= 0) return;
      const now = this._now();
      if (now - this._lastLogMs < this.logIntervalMs) return;
      const compiled = cache._stats ? cache._stats.compiled | 0 : 0;
      if (compiled === this._lastLoggedCompiled && queued === this._lastLoggedQueued) return;
      this._lastLogMs = now;
      this._lastLoggedCompiled = compiled;
      this._lastLoggedQueued = queued;
      const activeSummary =
        cache._watchdog && typeof cache._watchdog.formatActiveSummary === 'function'
          ? cache._watchdog.formatActiveSummary(now)
          : '';
      logger.log(
        `[pso_compile] mode=${this.enabled ? 'lazy' : 'eager'} slots=${cache._concurrencyLimit}` +
          ` queued=${queued} demandQueued=${demandQueued} inFlight=${cache._inFlight | 0}` +
          ` demandInFlight=${demandInFlight} compiled=${compiled} peakQueued=${s.peakQueued}` +
          ` peakDemandQueued=${s.peakDemandQueued} peakDemandInFlight=${s.peakDemandInFlight}` +
          ` holds=${s.holds} wakes=${s.wakes}` +
          (activeSummary ? ` active=[${activeSummary}]` : '')
      );
    }

    getStats() {
      return { enabled: this.enabled, idleMs: this.idleMs, ...this.stats };
    }
  }

  /**
   * Worker glue (compile_concurrency_gate.applyWorkerAsyncCachePacing): attaches a policy to
   * `asyncCacheOpts.lazyPsoPolicy`. In browsers, `options.lazyPso` defaults ON (DEFAULT_DEMAND_SLOTS = 3)
   * unless explicitly opted out (`false` / `0` / `'off'`), giving DEMAND compiles their slots
   * (unless the caller set an explicit concurrency) while keeping speculative compiles at 1.
   * When explicitly disabled in browsers, the policy stays attached in logging-only mode.
   * In non-browser (Node) runtimes, unset `lazyPso` leaves unit tests eager/synchronous unless explicitly passed.
   */
  function applyLazyPsoCompile(asyncCacheOpts, options, ctx = {}) {
    if (!asyncCacheOpts || typeof asyncCacheOpts !== 'object') return asyncCacheOpts;
    const opts = options && typeof options === 'object' ? options : {};
    const c = ctx && typeof ctx === 'object' ? ctx : {};
    const hasExplicitLazyPso = opts.lazyPso !== undefined && opts.lazyPso !== null;
    if (c.isBrowser !== true && !hasExplicitLazyPso) return asyncCacheOpts;
    const slots = resolveDemandSlots(opts.lazyPso);
    if (slots <= 0 && c.isBrowser !== true) return asyncCacheOpts;
    const policyOpts = { enabled: slots > 0, demandColdExit: opts.coldExit === 'demand' };
    if (opts.lazyPsoIdleMs !== undefined) policyOpts.idleMs = Number(opts.lazyPsoIdleMs);
    if (typeof opts.now === 'function') policyOpts.now = opts.now;
    if (c.isBrowser !== true) policyOpts.logger = null;
    asyncCacheOpts.lazyPsoPolicy = new LazyPsoPolicy(policyOpts);
    if (slots > 0) {
      if (c.hasExplicitConcurrency !== true) {
        asyncCacheOpts.maxConcurrentCompiles = slots;
        asyncCacheOpts.maxConcurrent = slots;
      }
      if (opts.maxSpeculativeConcurrent === undefined) asyncCacheOpts.maxSpeculativeConcurrent = 1;
    }
    const compileSlots = resolveCompileSlots(opts.compileSlots);
    if (compileSlots > 0 && c.hasExplicitConcurrency !== true) {
      asyncCacheOpts.maxConcurrentCompiles = compileSlots;
      asyncCacheOpts.maxConcurrent = compileSlots;
    }
    return asyncCacheOpts;
  }

  const api = {
    DEFAULT_DEMAND_SLOTS,
    MAX_DEMAND_SLOTS,
    DEFAULT_IDLE_MS,
    MAX_COMPILE_SLOTS,
    resolveDemandSlots,
    resolveCompileSlots,
    LazyPsoPolicy,
    applyLazyPsoCompile,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6LazyPsoCompile = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
