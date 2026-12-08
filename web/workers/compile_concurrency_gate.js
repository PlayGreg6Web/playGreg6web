'use strict';

// RAM-aware concurrent async WebGPU pipeline compile gate (mirroring native #2629).
// Caps speculative/prewarm create{Render,Compute}PipelineAsync calls to prevent multi-GiB
// transient DXC/Tint/driver memory spikes during cold/world load, while allowing immediate
// priority/forced bypass when an active draw or compute dispatch needs a pipeline.
//
// Zero external dependencies; UMD dual-compatible for classic Web Workers
// (importScripts + globalThis.PlayGta6CompileConcurrencyGate) and Node CommonJS (module.exports).
(function (root) {
  const RAM_LOW_GIB_THRESHOLD = 4;
  const CHROMIUM_DEVICE_MEMORY_PRIVACY_CAP_GIB = 8;
  const LOW_HARDWARE_CONCURRENCY_THRESHOLD = 4;
  const HIGH_HARDWARE_CONCURRENCY_THRESHOLD = 12;
  const RAM_LOW_CAP = 2;
  const RAM_16GIB_CAP = 2;
  const RAM_32GIB_CAP = 3;
  const RAM_HIGH_CAP = 3;
  const DEFAULT_UNKNOWN_RAM_COMPILE_CAP = 2;
  const DEFAULT_MAX_QUEUE_SIZE = 2048;
  const MAX_HARD_CONCURRENT = 16;
  const DEFAULT_MAX_FORCED_HEADROOM = 1;
  const DEFAULT_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE = 4;
  const DEFAULT_COMPUTE_STARVATION_MS = 500;
  // #2419: 3 slots match Chrome's 3 Dawn compile workers. The 1-slot cap (#2958) predates the
  // DEVICE_HUNG fixes (#2995/#2997/#2998/#3026); with them, 3 slots compile ~2-3x faster without a hang.
  const DEFAULT_BROWSER_MAX_CONCURRENT_ASYNC_PIPELINES = 3;
  const DEFAULT_BROWSER_MAX_SPECULATIVE_CONCURRENT = 2;
  const DEFAULT_BROWSER_INTER_COMPILE_YIELD_MS = 4;
  const DEFAULT_BROWSER_SLOW_COMPILE_YIELD_MS = 96;
  const DEFAULT_BROWSER_SLOW_COMPILE_THRESHOLD_MS = 100;
  const DEFAULT_BROWSER_MEGA_SHADER_WGSL_BYTES = 256 * 1024;
  const DEFAULT_BROWSER_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE = 2;

  // Browser compile-slot policy and occupancy (#2419, async_pipeline_slot_policy.js); null when unavailable.
  function resolveSlotPolicyModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6AsyncPipelineSlotPolicy) return globalThis.PlayGta6AsyncPipelineSlotPolicy;
    try {
      if (typeof importScripts === 'function') {
        importScripts('./async_pipeline_slot_policy.js');
        return (typeof globalThis !== 'undefined' && globalThis.PlayGta6AsyncPipelineSlotPolicy) || null;
      }
      if (typeof require === 'function') return require('./async_pipeline_slot_policy.js');
    } catch (_) {
      // Optional sibling module.
    }
    return null;
  }

  // Opt-in lazy PSO compile policy (#2419, lazy_pso_compile.js); null when the sibling is unavailable.
  function resolveLazyPsoModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6LazyPsoCompile) return globalThis.PlayGta6LazyPsoCompile;
    try {
      if (typeof importScripts === 'function') {
        importScripts('./lazy_pso_compile.js');
        return (typeof globalThis !== 'undefined' && globalThis.PlayGta6LazyPsoCompile) || null;
      }
      if (typeof require === 'function') return require('./lazy_pso_compile.js');
    } catch (_) {
      // Optional sibling module.
    }
    return null;
  }

  // Compiled-pipeline memory budget (#2419, pipeline_memory_budget.js); null when unavailable.
  function resolvePipelineBudgetModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelineMemoryBudget) return globalThis.PlayGta6PipelineMemoryBudget;
    try {
      if (typeof importScripts === 'function') {
        importScripts('./pipeline_memory_budget.js');
        return (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelineMemoryBudget) || null;
      }
      if (typeof require === 'function') return require('./pipeline_memory_budget.js');
    } catch (_) {
      // Optional sibling module.
    }
    return null;
  }

  // Demand-scored compile order (#2419, compile_demand_priority.js, ?compilePriority=demand); null when unavailable.
  function resolveDemandPriorityModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6CompileDemandPriority) return globalThis.PlayGta6CompileDemandPriority;
    try {
      if (typeof importScripts === 'function') {
        importScripts('./compile_demand_priority.js');
        return (typeof globalThis !== 'undefined' && globalThis.PlayGta6CompileDemandPriority) || null;
      }
      if (typeof require === 'function') return require('./compile_demand_priority.js');
    } catch (_) {
      // Optional sibling module.
    }
    return null;
  }

  const GATE_PRIORITY = Object.freeze({
    BACKGROUND: -10,
    PREWARM: -10,
    WARMUP: -10,
    SPECULATIVE: -10,
    LOW: 0,
    COMPUTE: 10,
    NORMAL: 10,
    RENDER: 10,
    HIGH: 20,
    DEMAND: 100,
    URGENT: 100,
    CRITICAL: 100,
    DRAWN: 100,
  });

  const TIER_TO_GATE_PRIORITY = Object.freeze({
    0: GATE_PRIORITY.CRITICAL,
    1: GATE_PRIORITY.HIGH,
    2: GATE_PRIORITY.NORMAL,
    3: GATE_PRIORITY.BACKGROUND,
  });

  function resolveHardCap(cap, opts) {
    if (cap === 0) {
      return 0;
    }
    if (opts && opts.strictCap === true) {
      return cap;
    }
    if (opts && opts.maxForcedConcurrent !== undefined) {
      const explicitHard = toNonNegativeIntOrNull(opts.maxForcedConcurrent);
      if (explicitHard !== null) {
        return explicitHard === 0 ? cap : Math.min(MAX_HARD_CONCURRENT, Math.max(cap, explicitHard));
      }
    }
    if (opts && opts.maxForcedHeadroom !== undefined) {
      const explicitHeadroom = toNonNegativeIntOrNull(opts.maxForcedHeadroom);
      if (explicitHeadroom !== null) {
        return Math.min(MAX_HARD_CONCURRENT, cap + explicitHeadroom);
      }
    }
    return Math.min(MAX_HARD_CONCURRENT, cap + DEFAULT_MAX_FORCED_HEADROOM);
  }

  function resolveGatePriority(options) {
    if (!options || typeof options !== 'object') {
      return GATE_PRIORITY.NORMAL;
    }
    if (options.force === true || options.drawn === true || options.demand === true) {
      if (typeof options.priority === 'number' && Number.isFinite(options.priority) && options.priority > GATE_PRIORITY.CRITICAL) {
        return options.priority;
      }
      return GATE_PRIORITY.CRITICAL;
    }
    const rawTier = options.priorityTier !== undefined ? options.priorityTier : options.tier;
    if (typeof rawTier === 'number' && Number.isInteger(rawTier)) {
      if (Object.prototype.hasOwnProperty.call(TIER_TO_GATE_PRIORITY, rawTier)) {
        return TIER_TO_GATE_PRIORITY[rawTier];
      }
    } else if (typeof rawTier === 'string') {
      const key = rawTier.trim().toUpperCase();
      if (key && Object.prototype.hasOwnProperty.call(GATE_PRIORITY, key)) {
        return GATE_PRIORITY[key];
      }
    }
    if (typeof options.priority === 'number' && Number.isFinite(options.priority)) {
      return options.priority;
    }
    if (typeof options.priority === 'string') {
      const key = options.priority.trim().toUpperCase();
      if (key && Object.prototype.hasOwnProperty.call(GATE_PRIORITY, key)) {
        return GATE_PRIORITY[key];
      }
    }
    if (options.prewarm === true || options.warmup === true || options.background === true) {
      return GATE_PRIORITY.PREWARM;
    }
    return GATE_PRIORITY.NORMAL;
  }

  function entryHasHigherPriority(a, b) {
    if (a.priority !== b.priority) {
      return a.priority > b.priority;
    }
    return a.seq < b.seq;
  }

  function isFairComputeEntry(entry) {
    return (
      entry.kind === 'compute' &&
      entry.priority >= GATE_PRIORITY.LOW &&
      entry.priority < GATE_PRIORITY.NORMAL
    );
  }

  function defaultGateNow() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function toFinitePositiveNumber(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return null;
    }
    return value;
  }

  function toNonNegativeIntOrNull(value) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      return null;
    }
    return value;
  }

  function isNodeNonBrowserRuntime() {
    return (
      typeof process !== 'undefined' &&
      Boolean(process.versions && process.versions.node) &&
      typeof window === 'undefined'
    );
  }

  function readRuntimeDeviceMemoryGiB(options) {
    if (options && typeof options === 'object') {
      const explicitGiB = toFinitePositiveNumber(
        options.deviceMemory !== undefined ? options.deviceMemory : options.ramGiB
      );
      if (explicitGiB !== null) {
        return explicitGiB;
      }
      const explicitMb = toFinitePositiveNumber(options.ramMb);
      if (explicitMb !== null) {
        return explicitMb / 1024;
      }
      if (
        options.deviceMemory === null ||
        options.ramGiB === null ||
        options.ramMb === null
      ) {
        return null;
      }
      if (options.navigator !== undefined) {
        if (options.navigator && typeof options.navigator.deviceMemory === 'number') {
          return toFinitePositiveNumber(options.navigator.deviceMemory);
        }
        return null;
      }
    }
    if (
      typeof navigator !== 'undefined' &&
      navigator &&
      typeof navigator.deviceMemory === 'number'
    ) {
      return toFinitePositiveNumber(navigator.deviceMemory);
    }
    return null;
  }

  function readRuntimeHardwareConcurrency(options) {
    if (options && typeof options === 'object') {
      if (options.hardwareConcurrency !== undefined) {
        return toFinitePositiveNumber(options.hardwareConcurrency);
      }
      if (options.navigator !== undefined) {
        if (options.navigator && typeof options.navigator.hardwareConcurrency === 'number') {
          return toFinitePositiveNumber(options.navigator.hardwareConcurrency);
        }
        return null;
      }
    }
    if (
      !isNodeNonBrowserRuntime() &&
      typeof navigator !== 'undefined' &&
      navigator &&
      typeof navigator.hardwareConcurrency === 'number'
    ) {
      return toFinitePositiveNumber(navigator.hardwareConcurrency);
    }
    return null;
  }

  /**
   * Resolve the default browser async pipeline compile cap from available RAM (GiB)
   * and optional CPU logical core count (`hardwareConcurrency`):
   *   <= 4 GiB  -> 2 (low-RAM)
   *   == 8 GiB  -> Chromium privacy ceiling (all 8/16/32/64/128 GB desktops):
   *                > 12 cores -> 3 (high-spec desktop sweet spot for Dawn GPU process)
   *                otherwise  -> 2 (balanced / low-core safe default)
   *   <= 16 GiB -> 2 (explicit non-capped 16 GiB host, matching #2629)
   *   <= 32 GiB -> 3 (keeps Dawn's single GPU process responsive for Present/fences)
   *   >  32 GiB -> 3 (bounded in browser to avoid 9+ GiB Dawn/DXC spikes and 28s stalls)
   *   unknown   -> 2
   *
   * Explicit user overrides (`maxConcurrentCompiles`) always take precedence.
   *
   * @param {number | null | undefined} deviceMemoryGiB
   * @param {number | null | undefined} [hardwareConcurrency]
   * @returns {number}
   */
  function resolveDefaultCompileCap(deviceMemoryGiB, hardwareConcurrency) {
    const mem = toFinitePositiveNumber(deviceMemoryGiB);
    const cores = toFinitePositiveNumber(hardwareConcurrency);
    if (mem === null) {
      if (cores !== null && cores <= LOW_HARDWARE_CONCURRENCY_THRESHOLD) {
        return RAM_LOW_CAP;
      }
      return DEFAULT_UNKNOWN_RAM_COMPILE_CAP;
    }
    if (mem <= RAM_LOW_GIB_THRESHOLD) {
      return RAM_LOW_CAP;
    }
    if (mem === CHROMIUM_DEVICE_MEMORY_PRIVACY_CAP_GIB) {
      if (cores !== null && cores <= LOW_HARDWARE_CONCURRENCY_THRESHOLD) {
        return RAM_LOW_CAP;
      }
      if (cores !== null && cores > HIGH_HARDWARE_CONCURRENCY_THRESHOLD) {
        return RAM_HIGH_CAP;
      }
      return RAM_16GIB_CAP;
    }
    if (mem <= 16) {
      return RAM_16GIB_CAP;
    }
    if (mem <= 32) {
      return RAM_32GIB_CAP;
    }
    return RAM_HIGH_CAP;
  }

  /**
   * Resolve the effective compile cap and its provenance (`'explicit' | 'ram' | 'unknown_ram'`).
   *
   * @param {object} [options]
   * @returns {{ cap: number, source: 'explicit' | 'ram' | 'unknown_ram', deviceMemoryGiB: number | null }}
   */
  function resolveCompileCapPolicy(options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    const deviceMemoryGiB = readRuntimeDeviceMemoryGiB(opts);
    const hardwareConcurrency = readRuntimeHardwareConcurrency(opts);

    const explicitRaw =
      opts.maxConcurrentCompiles !== undefined
        ? opts.maxConcurrentCompiles
        : opts.maxConcurrentPipelineCompiles !== undefined
          ? opts.maxConcurrentPipelineCompiles
          : opts.maxConcurrent !== undefined
            ? opts.maxConcurrent
            : opts.compileCap;
    const explicitCap = toNonNegativeIntOrNull(explicitRaw);
    if (explicitCap !== null) {
      return {
        cap: explicitCap,
        source: 'explicit',
        deviceMemoryGiB,
      };
    }

    if (deviceMemoryGiB !== null) {
      return {
        cap: resolveDefaultCompileCap(deviceMemoryGiB, hardwareConcurrency),
        source: 'ram',
        deviceMemoryGiB,
      };
    }

    return {
      cap: resolveDefaultCompileCap(null, hardwareConcurrency),
      source: 'unknown_ram',
      deviceMemoryGiB: null,
    };
  }

  function isForcedOptions(options) {
    if (!options || typeof options !== 'object') {
      return false;
    }
    if (options.force === true || options.drawn === true || options.demand === true) {
      return true;
    }
    if (options.priorityTier === 0 || options.tier === 0) {
      return true;
    }
    if (typeof options.priority === 'number' && Number.isFinite(options.priority) && options.priority >= 100) {
      return true;
    }
    if (typeof options.priority === 'string') {
      const p = options.priority.trim().toLowerCase();
      return p === 'critical' || p === 'urgent' || p === 'demand' || p === 'drawn';
    }
    return false;
  }

  function resolveGateLookupKey(key, options) {
    if (key === undefined || key === null) {
      return null;
    }
    if (options && typeof options === 'object' && typeof options.kind === 'string' && options.kind.length > 0) {
      return `${options.kind}\0${key}`;
    }
    return key;
  }

  class CompileConcurrencyGate {
    /**
     * @param {{
     *   maxConcurrentCompiles?: number,
     *   maxConcurrentPipelineCompiles?: number,
     *   maxConcurrent?: number,
     *   compileCap?: number,
     *   deviceMemory?: number | null,
     *   ramGiB?: number | null,
     *   ramMb?: number | null,
     *   maxQueueSize?: number,
     * }} [options]
     */
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const policy = resolveCompileCapPolicy(opts);
      this._cap = policy.cap;
      this._capSource = policy.source;
      this._deviceMemoryGiB = policy.deviceMemoryGiB;
      this._strictCap = opts.strictCap === true;
      this._explicitMaxForcedConcurrent = opts.maxForcedConcurrent;
      this._explicitMaxForcedHeadroom = opts.maxForcedHeadroom;
      this._hardCap = resolveHardCap(this._cap, opts);

      const rawQueueMax = opts.maxQueueSize;
      this._maxQueueSize =
        typeof rawQueueMax === 'number' && Number.isInteger(rawQueueMax) && rawQueueMax >= 1
          ? rawQueueMax
          : DEFAULT_MAX_QUEUE_SIZE;

      this._inFlight = 0;
      this._inFlightMax = 0;
      this._compileGated = 0;
      this._compileGatedForced = 0;
      this._compileCoalesced = 0;
      this._priorityPromotions = 0;
      this._prewarmDropped = 0;
      this._computeStarvationBoosts = 0;
      const rawRenderQuota = opts.maxConsecutiveRendersBeforeCompute;
      this._maxConsecutiveRendersBeforeCompute =
        rawRenderQuota === 0
          ? 0
          : typeof rawRenderQuota === 'number' && Number.isInteger(rawRenderQuota) && rawRenderQuota >= 1
            ? rawRenderQuota
            : DEFAULT_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE;
      const rawStarvationMs = opts.computeStarvationMs;
      this._computeStarvationMs =
        rawStarvationMs === 0
          ? 0
          : typeof rawStarvationMs === 'number' && Number.isFinite(rawStarvationMs) && rawStarvationMs > 0
            ? rawStarvationMs
            : DEFAULT_COMPUTE_STARVATION_MS;
      this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : defaultGateNow;
      /** Indexed binary max-heap ordered by (priority DESC, seq ASC) with O(log N) ops */
      this._queue = [];
      this._queuedCount = 0;
      this._queuedFairComputeCount = 0;
      this._consecutiveNonComputeDispatches = 0;
      this._nextSeq = 0;
      this._queuedByKey = new Map();
      this._inFlightByKey = new Map();
      this._generation = 0;
      this._pumping = false;
      this._destroyed = false;
      this._device = opts.device && typeof opts.device === 'object' ? opts.device : null;
      this._attachDeviceLost(this._device);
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

    setDevice(device) {
      const next = device && typeof device === 'object' ? device : null;
      if (this._device !== next) {
        this.reset();
        this._device = next;
        this._attachDeviceLost(next);
      }
    }

    get cap() {
      return this._cap;
    }

    get hardCap() {
      return this._hardCap;
    }

    get strictCap() {
      return this._strictCap;
    }

    get generation() {
      return this._generation;
    }

    get capSource() {
      return this._capSource;
    }

    get deviceMemoryGiB() {
      return this._deviceMemoryGiB;
    }

    get inFlight() {
      return this._inFlight;
    }

    get queuedCount() {
      return this._queuedCount;
    }

    get maxQueueSize() {
      return this._maxQueueSize;
    }

    setCap(newCap, source = 'explicit') {
      const parsed = toNonNegativeIntOrNull(newCap);
      if (parsed === null) {
        throw new RangeError(`CompileConcurrencyGate cap must be a non-negative integer, got: ${newCap}`);
      }
      this._cap = parsed;
      this._capSource = typeof source === 'string' && source.length > 0 ? source : 'explicit';
      this._hardCap = resolveHardCap(this._cap, {
        strictCap: this._strictCap,
        maxForcedConcurrent: this._explicitMaxForcedConcurrent,
        maxForcedHeadroom: this._explicitMaxForcedHeadroom,
      });
      this._pump();
      return this._cap;
    }

    isQueued(key, kind = null) {
      if (key === undefined || key === null) return false;
      if (typeof kind === 'string' && kind.length > 0) {
        return this._queuedByKey.has(`${kind}\0${key}`);
      }
      return this._queuedByKey.has(key);
    }

    isInFlight(key, kind = null) {
      if (key === undefined || key === null) return false;
      const lookupKey = typeof kind === 'string' && kind.length > 0 ? `${kind}\0${key}` : key;
      const rec = this._inFlightByKey.get(lookupKey);
      return rec !== undefined && rec.generation === this._generation;
    }

    hasPending(key, kind = null) {
      return this.isInFlight(key, kind) || this.isQueued(key, kind);
    }

    /**
     * Run an async pipeline compilation function subject to the concurrency cap.
     * Duplicate concurrent requests sharing the same non-null `key` are coalesced onto the
     * in-flight or queued compilation unless `options.coalesce === false`.
     * Forced/draw-needed calls bypass the cap immediately (or promote a queued entry for `key`)
     * and increment `compileGatedForced`.
     *
     * @template T
     * @param {string | number | bigint | null | undefined} key
     * @param {() => Promise<T> | T} taskFn
     * @param {{ force?: boolean, priority?: string | number, priorityTier?: number, tier?: number, drawn?: boolean, demand?: boolean, coalesce?: boolean, kind?: string } | null} [options]
     * @returns {Promise<T | null>}
     */
    run(key, taskFn, options = null) {
      if (typeof taskFn !== 'function') {
        return Promise.reject(new TypeError('CompileConcurrencyGate.run requires a task function'));
      }
      if (this._destroyed) {
        return Promise.resolve(null);
      }

      const lookupKey = resolveGateLookupKey(key, options);
      const allowCoalesce = lookupKey !== null && (!options || options.coalesce !== false);
      const force = isForcedOptions(options);
      const priority = resolveGatePriority(options);
      const underCap = this._cap === 0 || this._inFlight < this._cap;
      const underHardCap = this._hardCap === 0 || this._inFlight < this._hardCap;

      if (allowCoalesce) {
        const active = this._inFlightByKey.get(lookupKey);
        if (active !== undefined && active.generation === this._generation) {
          this._compileCoalesced += 1;
          return active.promise;
        }
        const queued = this._queuedByKey.get(lookupKey);
        if (queued !== undefined) {
          const targetEntry = Array.isArray(queued) ? queued[0] : queued;
          if (targetEntry && targetEntry.state === 'queued' && targetEntry.generation === this._generation) {
            const queuedPromise = targetEntry.promise;
            this._compileCoalesced += 1;
            if (force && underHardCap) {
              this._removeIndexedEntry(lookupKey, targetEntry);
              this._heapRemove(targetEntry);
              this._startQueuedEntry(targetEntry, !underCap);
            } else {
              if (force) {
                targetEntry.forced = true;
              }
              if (priority > targetEntry.priority) {
                this._promoteQueuedEntryPriority(targetEntry, priority);
              }
            }
            return queuedPromise;
          }
        }
      }

      if (underCap || (force && underHardCap)) {
        if (!underCap && force) {
          this._compileGatedForced += 1;
        }
        return this._launchImmediate(taskFn, allowCoalesce ? lookupKey : null);
      }

      if (this._queuedCount >= this._maxQueueSize) {
        // Never reject an active draw / higher-priority compile when background prewarm work
        // can be shed cleanly without unhandled rejections.
        if (!this._evictLowestBackgroundEntry(priority)) {
          const err = new RangeError(
            `CompileConcurrencyGate queue capacity exceeded (maxQueueSize=${this._maxQueueSize})`
          );
          err.code = 'COMPILE_GATE_QUEUE_FULL';
          return Promise.reject(err);
        }
      }

      this._compileGated += 1;
      const generation = this._generation;

      let resolveFn;
      let rejectFn;
      const promise = new Promise((resolve, reject) => {
        resolveFn = resolve;
        rejectFn = reject;
      });
      const entryKind =
        options && typeof options === 'object' && typeof options.kind === 'string' && options.kind.length > 0
          ? options.kind
          : null;
      const entry = {
        key: lookupKey,
        coalesceKey: allowCoalesce ? lookupKey : null,
        kind: entryKind,
        taskFn,
        resolve: resolveFn,
        reject: rejectFn,
        promise,
        generation,
        priority,
        forced: force,
        enqueuedAtMs: this._now(),
        seq: (this._nextSeq += 1),
        state: 'queued',
        heapIndex: -1,
      };
      this._heapPush(entry);
      if (entry.key !== null) {
        this._indexQueuedEntry(entry.key, entry);
      }
      return promise;
    }

    /**
     * Promote a queued speculative compile to start immediately (up to `hardCap`, or to the
     * front of the priority heap at CRITICAL priority when `strictCap` / `hardCap` is saturated)
     * when an active draw or compute dispatch needs it.
     *
     * @param {string | number | bigint} key
     * @param {string | null} [kind]
     * @returns {boolean} True if at least one queued entry for `key` was promoted or started.
     */
    promote(key, kind = null) {
      if (key === undefined || key === null) {
        return false;
      }
      const lookupKey = typeof kind === 'string' && kind.length > 0 ? `${kind}\0${key}` : key;
      const existing = this._queuedByKey.get(lookupKey);
      if (existing === undefined) {
        return false;
      }

      const candidates = Array.isArray(existing) ? existing.slice() : [existing];
      let promotedAny = false;
      for (let i = 0; i < candidates.length; i += 1) {
        const entry = candidates[i];
        if (!entry || entry.state !== 'queued' || entry.generation !== this._generation) {
          continue;
        }
        const underCap = this._cap === 0 || this._inFlight < this._cap;
        const underHardCap = this._hardCap === 0 || this._inFlight < this._hardCap;
        if (underCap || underHardCap) {
          this._removeIndexedEntry(lookupKey, entry);
          this._heapRemove(entry);
          if (this._startQueuedEntry(entry, !underCap)) {
            promotedAny = true;
          }
        } else {
          const wasForced = entry.forced;
          entry.forced = true;
          const lifted = this._promoteQueuedEntryPriority(entry, GATE_PRIORITY.CRITICAL);
          if (lifted || !wasForced) {
            promotedAny = true;
          }
        }
      }
      return promotedAny;
    }

    /**
     * Drain all waiting queued entries without invoking them (resolving to `null` so callers
     * see zero unhandled rejections) and reset active slot count for the next device/generation.
     */
    reset() {
      this._generation += 1;
      this._inFlight = 0;
      const q = this._queue;
      this._queue = [];
      this._queuedCount = 0;
      this._queuedFairComputeCount = 0;
      this._consecutiveNonComputeDispatches = 0;
      this._queuedByKey.clear();
      this._inFlightByKey.clear();

      for (let i = 0; i < q.length; i += 1) {
        const entry = q[i];
        if (!entry || entry.state !== 'queued') {
          continue;
        }
        entry.heapIndex = -1;
        entry.state = 'cancelled';
        const resolve = entry.resolve;
        entry.taskFn = null;
        entry.resolve = null;
        entry.reject = null;
        entry.promise = null;
        if (resolve) {
          resolve(null);
        }
      }
    }

    destroy() {
      this._destroyed = true;
      this._device = null;
      this.reset();
    }

    onDeviceLost() {
      this.reset();
    }

    resetStats() {
      this._compileGated = 0;
      this._compileGatedForced = 0;
      this._compileCoalesced = 0;
      this._priorityPromotions = 0;
      this._prewarmDropped = 0;
      this._computeStarvationBoosts = 0;
      this._inFlightMax = this._inFlight;
    }

    getStats() {
      return {
        compileCap: this._cap,
        hardCap: this._hardCap,
        strictCap: this._strictCap,
        compileCapSource: this._capSource,
        deviceMemoryGiB: this._deviceMemoryGiB,
        generation: this._generation,
        inFlight: this._inFlight,
        queued: this._queuedCount,
        compileGated: this._compileGated,
        compileGatedForced: this._compileGatedForced,
        compileCoalesced: this._compileCoalesced,
        priorityPromotions: this._priorityPromotions,
        prewarmDropped: this._prewarmDropped,
        computeStarvationBoosts: this._computeStarvationBoosts,
        compileInflightMax: this._inFlightMax,
        maxQueueSize: this._maxQueueSize,
      };
    }

    _now() {
      try {
        const value = Number(this._nowFn());
        return Number.isFinite(value) ? value : 0;
      } catch (_) {
        return 0;
      }
    }

    _heapSiftUp(idx) {
      const heap = this._queue;
      const entry = heap[idx];
      while (idx > 0) {
        const parentIdx = (idx - 1) >>> 1;
        const parent = heap[parentIdx];
        if (!entryHasHigherPriority(entry, parent)) break;
        heap[idx] = parent;
        parent.heapIndex = idx;
        idx = parentIdx;
      }
      heap[idx] = entry;
      entry.heapIndex = idx;
    }

    _heapSiftDown(idx) {
      const heap = this._queue;
      const len = heap.length;
      const entry = heap[idx];
      while (true) {
        const left = (idx << 1) + 1;
        if (left >= len) break;
        const right = left + 1;
        let best = left;
        if (right < len && entryHasHigherPriority(heap[right], heap[left])) {
          best = right;
        }
        const bestEntry = heap[best];
        if (!entryHasHigherPriority(bestEntry, entry)) break;
        heap[idx] = bestEntry;
        bestEntry.heapIndex = idx;
        idx = best;
      }
      heap[idx] = entry;
      entry.heapIndex = idx;
    }

    _heapPush(entry) {
      const idx = this._queue.length;
      this._queue.push(entry);
      entry.heapIndex = idx;
      this._queuedCount = this._queue.length;
      if (isFairComputeEntry(entry)) {
        this._queuedFairComputeCount += 1;
      }
      this._heapSiftUp(idx);
    }

    _heapPop() {
      const heap = this._queue;
      const len = heap.length;
      if (len === 0) {
        this._queuedCount = 0;
        return null;
      }
      const top = heap[0];
      top.heapIndex = -1;
      const last = heap.pop();
      if (len > 1) {
        heap[0] = last;
        last.heapIndex = 0;
        this._heapSiftDown(0);
      }
      this._queuedCount = heap.length;
      if (isFairComputeEntry(top) && this._queuedFairComputeCount > 0) {
        this._queuedFairComputeCount -= 1;
      }
      return top;
    }

    _heapRemove(entry) {
      const heap = this._queue;
      const idx = entry.heapIndex;
      if (idx < 0 || idx >= heap.length || heap[idx] !== entry) {
        return false;
      }
      entry.heapIndex = -1;
      const last = heap.pop();
      if (idx < heap.length) {
        heap[idx] = last;
        last.heapIndex = idx;
        const parentIdx = (idx - 1) >>> 1;
        if (idx > 0 && entryHasHigherPriority(last, heap[parentIdx])) {
          this._heapSiftUp(idx);
        } else {
          this._heapSiftDown(idx);
        }
      }
      this._queuedCount = heap.length;
      if (isFairComputeEntry(entry) && this._queuedFairComputeCount > 0) {
        this._queuedFairComputeCount -= 1;
      }
      return true;
    }

    _promoteQueuedEntryPriority(entry, newPriority) {
      if (!entry || entry.state !== 'queued' || newPriority <= entry.priority) {
        return false;
      }
      const idx = entry.heapIndex;
      if (idx < 0 || idx >= this._queue.length || this._queue[idx] !== entry) {
        return false;
      }
      const wasFairCompute = isFairComputeEntry(entry);
      entry.priority = newPriority;
      const isNowFairCompute = isFairComputeEntry(entry);
      if (wasFairCompute !== isNowFairCompute) {
        this._queuedFairComputeCount += isNowFairCompute ? 1 : -1;
        if (this._queuedFairComputeCount < 0) this._queuedFairComputeCount = 0;
      }
      this._heapSiftUp(idx);
      this._priorityPromotions += 1;
      return true;
    }

    _evictLowestBackgroundEntry(incomingPriority) {
      if (incomingPriority <= GATE_PRIORITY.BACKGROUND) {
        return false;
      }
      const heap = this._queue;
      let victim = null;
      for (let i = 0; i < heap.length; i += 1) {
        const cand = heap[i];
        if (!cand || cand.state !== 'queued' || cand.forced || cand.priority >= 0) {
          continue;
        }
        if (cand.priority >= incomingPriority) {
          continue;
        }
        if (
          victim === null ||
          cand.priority < victim.priority ||
          (cand.priority === victim.priority && cand.seq > victim.seq)
        ) {
          victim = cand;
        }
      }
      if (victim === null) {
        return false;
      }
      this._removeIndexedEntry(victim.key, victim);
      this._heapRemove(victim);
      victim.state = 'cancelled';
      const resolve = victim.resolve;
      victim.taskFn = null;
      victim.resolve = null;
      victim.reject = null;
      victim.promise = null;
      this._prewarmDropped += 1;
      if (resolve) {
        resolve(null);
      }
      return true;
    }

    _indexQueuedEntry(key, entry) {
      const existing = this._queuedByKey.get(key);
      if (existing === undefined) {
        this._queuedByKey.set(key, entry);
      } else if (Array.isArray(existing)) {
        existing.push(entry);
      } else {
        this._queuedByKey.set(key, [existing, entry]);
      }
    }

    _removeIndexedEntry(key, entry) {
      if (key === null) {
        return;
      }
      const existing = this._queuedByKey.get(key);
      if (existing === undefined) {
        return;
      }
      if (existing === entry) {
        this._queuedByKey.delete(key);
        return;
      }
      if (Array.isArray(existing)) {
        const idx = existing.indexOf(entry);
        if (idx !== -1) {
          existing.splice(idx, 1);
        }
        if (existing.length === 0) {
          this._queuedByKey.delete(key);
        } else if (existing.length === 1) {
          this._queuedByKey.set(key, existing[0]);
        }
      }
    }

    _acquireSlot() {
      this._inFlight += 1;
      if (this._inFlight > this._inFlightMax) {
        this._inFlightMax = this._inFlight;
      }
      return this._generation;
    }

    _releaseSlot(slotGeneration) {
      if (slotGeneration !== this._generation) {
        return;
      }
      if (this._inFlight > 0) {
        this._inFlight -= 1;
      }
      this._pump();
    }

    _launchImmediate(taskFn, coalesceKey = null) {
      const slotGen = this._acquireSlot();
      let released = false;
      let inflightRecord = null;
      const release = () => {
        if (released) {
          return;
        }
        released = true;
        if (
          coalesceKey !== null &&
          inflightRecord !== null &&
          this._inFlightByKey.get(coalesceKey) === inflightRecord
        ) {
          this._inFlightByKey.delete(coalesceKey);
        }
        this._releaseSlot(slotGen);
      };

      let result;
      try {
        result = taskFn();
      } catch (err) {
        release();
        return Promise.reject(err);
      }

      const trackedPromise = Promise.resolve(result).then(
        (value) => {
          release();
          return value;
        },
        (err) => {
          release();
          throw err;
        }
      );

      if (coalesceKey !== null && !released && slotGen === this._generation) {
        inflightRecord = { promise: trackedPromise, generation: slotGen };
        this._inFlightByKey.set(coalesceKey, inflightRecord);
      }

      return trackedPromise;
    }

    _startQueuedEntry(entry, isForced) {
      if (!entry || entry.state !== 'queued') {
        return false;
      }
      entry.state = 'running';
      entry.heapIndex = -1;
      if (isForced) {
        this._compileGatedForced += 1;
      }
      const fn = entry.taskFn;
      const resolve = entry.resolve;
      const reject = entry.reject;
      const coalesceKey = entry.coalesceKey !== undefined ? entry.coalesceKey : null;
      entry.taskFn = null;
      entry.resolve = null;
      entry.reject = null;
      entry.promise = null;
      this._launchImmediate(fn, coalesceKey).then(resolve, reject);
      return true;
    }

    _pickStarvedComputeEntry() {
      const heap = this._queue;
      const quotaReached =
        this._maxConsecutiveRendersBeforeCompute > 0 &&
        this._consecutiveNonComputeDispatches >= this._maxConsecutiveRendersBeforeCompute;
      const canAgeBoost = !quotaReached && this._computeStarvationMs > 0;
      if (!quotaReached && !canAgeBoost) {
        return null;
      }
      const now = canAgeBoost ? this._now() : 0;
      let best = null;
      for (let i = 0; i < heap.length; i += 1) {
        const cand = heap[i];
        if (!cand || cand.state !== 'queued' || !isFairComputeEntry(cand)) {
          continue;
        }
        if (!quotaReached && (now - cand.enqueuedAtMs) < this._computeStarvationMs) {
          continue;
        }
        if (best === null || entryHasHigherPriority(cand, best)) {
          best = cand;
        }
      }
      if (best !== null) {
        this._heapRemove(best);
        this._consecutiveNonComputeDispatches = 0;
        this._computeStarvationBoosts += 1;
      }
      return best;
    }

    _pump() {
      if (this._pumping || this._destroyed || this._queuedCount === 0) {
        return;
      }
      this._pumping = true;
      const pumpGen = this._generation;
      try {
        while (this._queuedCount > 0 && !this._destroyed && this._generation === pumpGen) {
          const top = this._queue[0];
          if (!top) {
            this._queue.length = 0;
            this._queuedCount = 0;
            this._queuedFairComputeCount = 0;
            break;
          }
          const underCap = this._cap === 0 || this._inFlight < this._cap;
          const canForceStart =
            !underCap && top.forced && (this._hardCap === 0 || this._inFlight < this._hardCap);
          if (!underCap && !canForceStart) {
            break;
          }
          let entry = null;
          if (
            underCap &&
            this._queuedFairComputeCount > 0 &&
            !top.forced &&
            top.kind !== 'compute' &&
            top.priority <= GATE_PRIORITY.NORMAL
          ) {
            entry = this._pickStarvedComputeEntry();
          }
          if (entry === null) {
            entry = this._heapPop();
            if (entry) {
              if (entry.kind === 'compute') {
                this._consecutiveNonComputeDispatches = 0;
              } else if (
                this._queuedFairComputeCount > 0 &&
                !entry.forced &&
                entry.priority <= GATE_PRIORITY.NORMAL
              ) {
                this._consecutiveNonComputeDispatches += 1;
              }
            }
          }
          if (!entry || entry.state !== 'queued') {
            continue;
          }
          this._removeIndexedEntry(entry.key, entry);
          this._startQueuedEntry(entry, canForceStart);
        }
      } finally {
        this._pumping = false;
      }
    }
  }

  function createCompileConcurrencyGate(options) {
    return new CompileConcurrencyGate(options);
  }

  /**
   * Resolve maxConcurrentCompiles for WgpuCommandProcessor (preserving `fallbackCap` when
   * neither explicit options nor RAM/deviceMemory hints are present).
   */
  function resolveWorkerCompileCap(options, fallbackCap = DEFAULT_UNKNOWN_RAM_COMPILE_CAP) {
    const opts = options && typeof options === 'object' ? options : null;
    if (opts) {
      const explicitRaw =
        opts.maxConcurrentCompiles !== undefined
          ? opts.maxConcurrentCompiles
          : opts.maxConcurrentPipelineCompiles;
      const explicitCap = toNonNegativeIntOrNull(explicitRaw);
      if (explicitCap !== null) {
        return explicitCap;
      }
    }
    const mem = readRuntimeDeviceMemoryGiB(opts);
    const cores = readRuntimeHardwareConcurrency(opts);
    if (mem !== null) {
      return resolveDefaultCompileCap(mem, cores);
    }
    if (cores !== null && cores <= LOW_HARDWARE_CONCURRENCY_THRESHOLD) {
      return RAM_LOW_CAP;
    }
    return fallbackCap;
  }

  /**
   * Merge `deviceMemory`, `hardwareConcurrency`, and explicit `maxConcurrentCompiles`
   * from processor options into `WebGpuPipelineCache` constructor options without
   * mutating the caller object.
   */
  function buildPipelineCacheInitOptions(options, device) {
    const opts = options && typeof options === 'object' ? options : {};
    const out = { ...(opts.pipelineCacheOptions || {}), device };
    if (out.deviceMemory === undefined && opts.deviceMemory !== undefined) {
      out.deviceMemory = opts.deviceMemory;
    }
    if (out.hardwareConcurrency === undefined && opts.hardwareConcurrency !== undefined) {
      out.hardwareConcurrency = opts.hardwareConcurrency;
    }
    if (
      out.maxConcurrentCompiles === undefined &&
      out.maxConcurrentPipelineCompiles === undefined &&
      out.compileCap === undefined
    ) {
      const explicitRaw =
        opts.maxConcurrentCompiles !== undefined
          ? opts.maxConcurrentCompiles
          : opts.maxConcurrentPipelineCompiles;
      const explicitCap = toNonNegativeIntOrNull(explicitRaw);
      if (explicitCap !== null) {
        out.maxConcurrentCompiles = explicitCap;
      }
    }
    return out;
  }

  /**
   * Apply browser-worker inter-compile macrotask pacing and speculative concurrency defaults
   * onto `asyncCacheOpts` so 3D shader bursts leave Chrome's GPU process clean breathing windows
   * to drain Present and mapAsync readbacks (preventing title watchdog 0x142215c40 traps) while
   * keeping Node unit tests fast and synchronous unless explicitly overridden.
   */
  function applyWorkerAsyncCachePacing(asyncCacheOpts, options, host = null) {
    if (!asyncCacheOpts || typeof asyncCacheOpts !== 'object') {
      return asyncCacheOpts;
    }
    const opts = options && typeof options === 'object' ? options : null;
    const isBrowser = !isNodeNonBrowserRuntime();
    const hasExplicitConcurrency = Boolean(
      opts &&
        (opts.maxConcurrentCompiles !== undefined ||
          opts.maxConcurrentPipelineCompiles !== undefined ||
          opts.maxConcurrent !== undefined)
    );
    if (isBrowser && !hasExplicitConcurrency) {
      asyncCacheOpts.maxConcurrentCompiles = DEFAULT_BROWSER_MAX_CONCURRENT_ASYNC_PIPELINES;
      asyncCacheOpts.maxConcurrent = DEFAULT_BROWSER_MAX_CONCURRENT_ASYNC_PIPELINES;
    }
    if (opts && opts.maxSpeculativeConcurrent !== undefined) {
      asyncCacheOpts.maxSpeculativeConcurrent = opts.maxSpeculativeConcurrent;
    } else if (isBrowser) {
      asyncCacheOpts.maxSpeculativeConcurrent = DEFAULT_BROWSER_MAX_SPECULATIVE_CONCURRENT;
    }
    if (opts && opts.interCompileYieldMs !== undefined) {
      asyncCacheOpts.interCompileYieldMs = opts.interCompileYieldMs;
    } else if (isBrowser) {
      asyncCacheOpts.interCompileYieldMs = DEFAULT_BROWSER_INTER_COMPILE_YIELD_MS;
    }
    if (opts && opts.slowCompileYieldMs !== undefined) {
      asyncCacheOpts.slowCompileYieldMs = opts.slowCompileYieldMs;
    } else if (isBrowser) {
      asyncCacheOpts.slowCompileYieldMs = DEFAULT_BROWSER_SLOW_COMPILE_YIELD_MS;
    }
    if (opts && opts.slowCompileThresholdMs !== undefined) {
      asyncCacheOpts.slowCompileThresholdMs = opts.slowCompileThresholdMs;
    } else if (isBrowser) {
      asyncCacheOpts.slowCompileThresholdMs = DEFAULT_BROWSER_SLOW_COMPILE_THRESHOLD_MS;
    }
    if (opts && opts.megaShaderWgslBytes !== undefined) {
      asyncCacheOpts.megaShaderWgslBytes = opts.megaShaderWgslBytes;
    } else if (isBrowser) {
      asyncCacheOpts.megaShaderWgslBytes = DEFAULT_BROWSER_MEGA_SHADER_WGSL_BYTES;
    }
    if (opts && opts.megaHoldTimeoutMs !== undefined) {
      asyncCacheOpts.megaHoldTimeoutMs = opts.megaHoldTimeoutMs;
    } else if (isBrowser) {
      asyncCacheOpts.megaHoldTimeoutMs = 30000;
    }
    if (opts && opts.maxConsecutiveRendersBeforeCompute !== undefined) {
      asyncCacheOpts.maxConsecutiveRendersBeforeCompute = opts.maxConsecutiveRendersBeforeCompute;
    } else if (isBrowser) {
      asyncCacheOpts.maxConsecutiveRendersBeforeCompute =
        DEFAULT_BROWSER_MAX_CONSECUTIVE_RENDERS_BEFORE_COMPUTE;
    }
    if (opts && typeof opts.shouldDeferStart === 'function') {
      asyncCacheOpts.shouldDeferStart = opts.shouldDeferStart;
    } else if (isBrowser && host && typeof host === 'object') {
      asyncCacheOpts.shouldDeferStart = createReadbackDeferPredicate(host);
    }
    const slotPolicyMod = opts && opts.slotPolicy === false ? null : resolveSlotPolicyModule();
    if (slotPolicyMod && (isBrowser || (opts && opts.slotPolicy))) {
      const slotOpts = opts && opts.slotPolicy && typeof opts.slotPolicy === 'object' ? opts.slotPolicy : {};
      asyncCacheOpts.slotPolicy = { attach: slotPolicyMod.attach, options: slotOpts };
    }
    const lazyPsoMod = resolveLazyPsoModule();
    if (lazyPsoMod) lazyPsoMod.applyLazyPsoCompile(asyncCacheOpts, opts, { isBrowser, hasExplicitConcurrency });
    const budgetMod = host && typeof host === 'object' ? resolvePipelineBudgetModule() : null;
    const budget = budgetMod ? budgetMod.createForProcessor(host, opts, { isBrowser }) : null;
    if (budget) {
      asyncCacheOpts.pipelineBudget = budget;
      host._pipelineBudget = budget;
    }
    const demandMod = opts && opts.compilePriority ? resolveDemandPriorityModule() : null;
    const demandPriority = demandMod ? demandMod.create(opts) : null;
    if (demandPriority) asyncCacheOpts.demandPriority = demandPriority;
    return asyncCacheOpts;
  }

  function hasInFlightBlockingReadbackMaps(host) {
    const blocking = host._inFlightBlockingReadbackMaps;
    if (typeof blocking === 'number') {
      if (blocking > 0) return true;
      if (typeof host._inFlightNonBlockingReadbackMaps === 'number') {
        return (host._inFlightReadbackMaps || 0) > host._inFlightNonBlockingReadbackMaps;
      }
      return false;
    }
    return (host._inFlightReadbackMaps || 0) > 0;
  }

  function hasPendingBlockingRecordedReadbacks(host) {
    const list = host._recordedReadbacks;
    if (!Array.isArray(list) || list.length === 0) return false;
    for (let i = 0, len = list.length; i < len; i += 1) {
      const entry = list[i];
      if (entry && !(entry.req && entry.req.nonBlocking === true)) return true;
    }
    return false;
  }

  /**
   * Build the default browser `shouldDeferStart` predicate for `AsyncPipelineCache` (#2419).
   * Speculative/background compiles defer while blocking GPU readbacks are in flight so Chrome's
   * GPU process can drain `mapAsync` promptly, while non-blocking speculative readbacks never
   * throttle compilation and demand-priority jobs retain up to 2 compile slots by default.
   */
  function createReadbackDeferPredicate(host, maxDemandInFlight = 2) {
    const demandCap =
      typeof maxDemandInFlight === 'number' && Number.isFinite(maxDemandInFlight) && maxDemandInFlight >= 0
        ? Math.floor(maxDemandInFlight)
        : 2;
    return () => {
      if (!host || typeof host !== 'object') {
        return false;
      }
      const hasReadbacks = Boolean(
        hasInFlightBlockingReadbackMaps(host) ||
          host._readbackFlushWanted === true ||
          hasPendingBlockingRecordedReadbacks(host)
      );
      if (!hasReadbacks) {
        return false;
      }
      if (demandCap > 0) {
        const cache = host.asyncPipelineCache;
        if (cache && typeof cache === 'object') {
          const queuedDemand = typeof cache._queuedDemandCount === 'number' ? cache._queuedDemandCount : 0;
          if (queuedDemand > 0) {
            const inFlight = typeof cache._inFlight === 'number' && cache._inFlight > 0 ? cache._inFlight : 0;
            const specInFlight =
              typeof cache._speculativeInFlight === 'number' && cache._speculativeInFlight > 0
                ? cache._speculativeInFlight
                : 0;
            const demandInFlight = Math.max(0, inFlight - specInFlight);
            const hasRunnableDemand =
              typeof cache._queuedDemandNonMegaCount === 'number'
                ? cache._queuedDemandNonMegaCount > 0 || inFlight === 0
                : true;
            if (hasRunnableDemand && demandInFlight < demandCap) {
              return false;
            }
          }
        }
      }
      return true;
    };
  }

  /**
   * Extract sanitized compile-gate telemetry from a processor or stats snapshot, or null.
   */
  function extractSanitizedCompileGateStats(processor, stats) {
    let raw =
      stats && stats.compileGateStats && typeof stats.compileGateStats === 'object'
        ? stats.compileGateStats
        : null;
    if (!raw && processor && typeof processor.getCompileGateStats === 'function') {
      try {
        raw = processor.getCompileGateStats();
      } catch (_) {
        raw = null;
      }
    }
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const nonNeg = (v) =>
      typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0;
    return {
      compileCap: nonNeg(raw.compileCap),
      compileCapSource:
        typeof raw.compileCapSource === 'string' && raw.compileCapSource.length > 0
          ? raw.compileCapSource
          : 'unknown_ram',
      compileGated: nonNeg(raw.compileGated),
      compileGatedForced: nonNeg(raw.compileGatedForced),
      compileCoalesced: nonNeg(raw.compileCoalesced),
      compileInflightMax: nonNeg(raw.compileInflightMax),
      inFlight: nonNeg(raw.inFlight),
      queued: nonNeg(raw.queued),
    };
  }

  const exportedApi = {
    RAM_16GIB_CAP,
    RAM_32GIB_CAP,
    RAM_HIGH_CAP,
    DEFAULT_UNKNOWN_RAM_COMPILE_CAP,
    DEFAULT_MAX_QUEUE_SIZE,
    MAX_HARD_CONCURRENT,
    DEFAULT_MAX_FORCED_HEADROOM,
    GATE_PRIORITY,
    resolveDefaultCompileCap,
    resolveCompileCapPolicy,
    resolveWorkerCompileCap,
    buildPipelineCacheInitOptions,
    applyWorkerAsyncCachePacing,
    createReadbackDeferPredicate,
    extractSanitizedCompileGateStats,
    CompileConcurrencyGate,
    createCompileConcurrencyGate,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6CompileConcurrencyGate = exportedApi;
  } else if (root) {
    root.PlayGta6CompileConcurrencyGate = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
