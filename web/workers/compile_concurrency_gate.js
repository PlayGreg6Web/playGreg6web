'use strict';

// RAM-aware concurrent async WebGPU pipeline compile gate (mirroring native #2629).
// Caps speculative/prewarm create{Render,Compute}PipelineAsync calls to prevent multi-GiB
// transient DXC/Tint/driver memory spikes during cold/world load, while allowing immediate
// priority/forced bypass when an active draw or compute dispatch needs a pipeline.
//
// Zero external dependencies; UMD dual-compatible for classic Web Workers
// (importScripts + globalThis.PlayGta6CompileConcurrencyGate) and Node CommonJS (module.exports).
(function (root) {
  const RAM_16GIB_CAP = 2;
  const RAM_32GIB_CAP = 4;
  const RAM_HIGH_CAP = 6;
  const DEFAULT_UNKNOWN_RAM_COMPILE_CAP = 4;
  const DEFAULT_MAX_QUEUE_SIZE = 2048;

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

  /**
   * Resolve the default browser async pipeline compile cap from available RAM (GiB):
   *   <= 16 GiB -> 2
   *   <= 32 GiB -> 4
   *   >  32 GiB -> 6 (still bounded in browser to protect Chrome GPU process)
   *   unknown   -> 4
   *
   * @param {number | null | undefined} deviceMemoryGiB
   * @returns {number}
   */
  function resolveDefaultCompileCap(deviceMemoryGiB) {
    const mem = toFinitePositiveNumber(deviceMemoryGiB);
    if (mem === null) {
      return DEFAULT_UNKNOWN_RAM_COMPILE_CAP;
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
        cap: resolveDefaultCompileCap(deviceMemoryGiB),
        source: 'ram',
        deviceMemoryGiB,
      };
    }

    return {
      cap: DEFAULT_UNKNOWN_RAM_COMPILE_CAP,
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
      this._queue = [];
      this._queueHead = 0;
      this._queuedCount = 0;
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
            if (force) {
              this._removeIndexedEntry(lookupKey, targetEntry);
              this._startQueuedEntry(targetEntry, true);
              this._compactQueueIfNeeded();
            }
            return queuedPromise;
          }
        }
      }

      const underCap = this._cap === 0 || this._inFlight < this._cap;
      if (underCap || force) {
        if (!underCap && force) {
          this._compileGatedForced += 1;
        }
        return this._launchImmediate(taskFn, allowCoalesce ? lookupKey : null);
      }

      if (this._queuedCount >= this._maxQueueSize) {
        const err = new RangeError(
          `CompileConcurrencyGate queue capacity exceeded (maxQueueSize=${this._maxQueueSize})`
        );
        err.code = 'COMPILE_GATE_QUEUE_FULL';
        return Promise.reject(err);
      }

      this._compileGated += 1;
      const generation = this._generation;

      let resolveFn;
      let rejectFn;
      const promise = new Promise((resolve, reject) => {
        resolveFn = resolve;
        rejectFn = reject;
      });
      const entry = {
        key: lookupKey,
        coalesceKey: allowCoalesce ? lookupKey : null,
        taskFn,
        resolve: resolveFn,
        reject: rejectFn,
        promise,
        generation,
        state: 'queued',
        slotIndex: this._queue.length,
      };
      this._queue.push(entry);
      this._queuedCount += 1;
      if (entry.key !== null) {
        this._indexQueuedEntry(entry.key, entry);
      }
      return promise;
    }

    /**
     * Promote a queued speculative compile to start immediately (bypassing the cap) when an
     * active draw or compute dispatch needs it.
     *
     * @param {string | number | bigint} key
     * @param {string | null} [kind]
     * @returns {boolean} True if at least one queued entry for `key` was promoted immediately.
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
      this._queuedByKey.delete(lookupKey);

      let promotedAny = false;
      if (Array.isArray(existing)) {
        for (let i = 0; i < existing.length; i += 1) {
          if (this._startQueuedEntry(existing[i], true)) {
            promotedAny = true;
          }
        }
      } else {
        promotedAny = this._startQueuedEntry(existing, true);
      }
      this._compactQueueIfNeeded();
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
      const head = this._queueHead;
      this._queue = [];
      this._queueHead = 0;
      this._queuedCount = 0;
      this._queuedByKey.clear();
      this._inFlightByKey.clear();

      for (let i = head; i < q.length; i += 1) {
        const entry = q[i];
        if (!entry || entry.state !== 'queued') {
          continue;
        }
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
      this._inFlightMax = this._inFlight;
    }

    getStats() {
      return {
        compileCap: this._cap,
        compileCapSource: this._capSource,
        deviceMemoryGiB: this._deviceMemoryGiB,
        inFlight: this._inFlight,
        queued: this._queuedCount,
        compileGated: this._compileGated,
        compileGatedForced: this._compileGatedForced,
        compileCoalesced: this._compileCoalesced,
        compileInflightMax: this._inFlightMax,
        maxQueueSize: this._maxQueueSize,
      };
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
      if (entry.slotIndex >= this._queueHead && entry.slotIndex < this._queue.length) {
        if (this._queue[entry.slotIndex] === entry) {
          this._queue[entry.slotIndex] = null;
        }
      }
      if (this._queuedCount > 0) {
        this._queuedCount -= 1;
      }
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

    _compactQueueIfNeeded() {
      const q = this._queue;
      while (this._queueHead < q.length && q[this._queueHead] === null) {
        this._queueHead += 1;
      }
      if (this._queueHead === q.length) {
        q.length = 0;
        this._queueHead = 0;
        return;
      }
      if (this._queueHead >= 64 && this._queueHead * 2 >= q.length) {
        let writeIdx = 0;
        for (let i = this._queueHead; i < q.length; i += 1) {
          const entry = q[i];
          if (entry !== null && entry.state === 'queued') {
            entry.slotIndex = writeIdx;
            q[writeIdx] = entry;
            writeIdx += 1;
          }
        }
        q.length = writeIdx;
        this._queueHead = 0;
      }
    }

    _pump() {
      if (this._pumping || this._queuedCount === 0) {
        return;
      }
      this._pumping = true;
      try {
        while (this._queuedCount > 0 && (this._cap === 0 || this._inFlight < this._cap)) {
          const q = this._queue;
          while (this._queueHead < q.length && q[this._queueHead] === null) {
            this._queueHead += 1;
          }
          if (this._queueHead >= q.length) {
            q.length = 0;
            this._queueHead = 0;
            this._queuedCount = 0;
            break;
          }
          const entry = q[this._queueHead];
          q[this._queueHead] = null;
          this._queueHead += 1;
          if (!entry || entry.state !== 'queued') {
            continue;
          }
          this._removeIndexedEntry(entry.key, entry);
          this._startQueuedEntry(entry, false);
        }
        this._compactQueueIfNeeded();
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
    if (mem !== null) {
      return resolveDefaultCompileCap(mem);
    }
    return fallbackCap;
  }

  /**
   * Merge `deviceMemory` and explicit `maxConcurrentCompiles` from processor options into
   * `WebGpuPipelineCache` constructor options without mutating the caller object.
   */
  function buildPipelineCacheInitOptions(options, device) {
    const opts = options && typeof options === 'object' ? options : {};
    const out = { ...(opts.pipelineCacheOptions || {}), device };
    if (out.deviceMemory === undefined && opts.deviceMemory !== undefined) {
      out.deviceMemory = opts.deviceMemory;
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
    resolveDefaultCompileCap,
    resolveCompileCapPolicy,
    resolveWorkerCompileCap,
    buildPipelineCacheInitOptions,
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
