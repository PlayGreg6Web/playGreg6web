'use strict';

// Bounded O(1) GPUShaderModule LRU tracker + processor wiring helpers (#2419, #663).
// Ports Native Dawn PR #2709 (runtime/gpu/native_exec/shader_module_lru.h) to Chrome Wasm64.
//
// In Chrome/Dawn, every live GPUShaderModule retains its full parsed Tint AST (~2-15 MiB each).
// Bounding live pack-backed GPUShaderModule handles (default 32, 12 MiB WGSL) and releasing cold
// handles after pipelines have been built keeps worker/GPU-process RAM bounded without thrashing
// 3D-frame shaders, while preserving all lightweight WGSL scan/reflection metadata on shader
// entries for transparent on-demand re-materialization.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6ShaderModuleLru) and Node.js CommonJS (module.exports),
// with zero leaked top-level lexical bindings and zero-alloc hot paths.

(function (root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6ShaderModuleLru &&
    typeof root.PlayGta6ShaderModuleLru.ShaderModuleLru === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6ShaderModuleLru;
    }
    return;
  }

  const DEFAULT_MAX_LIVE_SHADER_MODULES = 32;
  const DEFAULT_MAX_WGSL_BYTES = 12 * 1024 * 1024;
  const ESTIMATED_SHADER_MODULE_AST_BYTES = 4 * 1024 * 1024;
  const MAX_TRACKED_EVICTED_IDS = 16384;

  function normalizeMaxLive(value, fallback) {
    if (value === Infinity) {
      return Infinity;
    }
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return fallback;
  }

  function normalizeByteSize(value) {
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return Math.floor(value);
    }
    return 0;
  }

  function resolveMaxWgslBytes(options) {
    if (options && typeof options === 'object') {
      if (options.disableShaderModuleLru === true) {
        return Infinity;
      }
      if (options.maxResidentWgslBytes !== undefined) {
        if (options.maxResidentWgslBytes === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxResidentWgslBytes, DEFAULT_MAX_WGSL_BYTES);
      }
      if (options.maxWgslBytes !== undefined) {
        if (options.maxWgslBytes === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxWgslBytes, DEFAULT_MAX_WGSL_BYTES);
      }
      if (options.maxBytes !== undefined) {
        if (options.maxBytes === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxBytes, DEFAULT_MAX_WGSL_BYTES);
      }
    }
    return DEFAULT_MAX_WGSL_BYTES;
  }

  // Worker pack-module budget (#2419). After world load a Chrome run touches ~1.3k distinct pack
  // modules (~70 KiB WGSL each on average). At 256 modules / 48 MiB the module count bound first
  // (24 MiB resident) and ~360 evicted modules per run were re-created, each a synchronous WGSL parse
  // on Chrome's GPU main thread; #3099 raised the count to 1024 so the byte budget binds. The byte
  // budget sets both bounds here, by navigator.deviceMemory (each live module keeps its parsed AST in the
  // GPU process: one run at ~770 live modules used ~3.4 GB more GPU-process memory than at 256):
  // >= 8 GiB (or unknown) 256 MiB / 4096 modules, 4..8 GiB 96 MiB / 1536, < 4 GiB 48 MiB / 1024.
  // `?shaderModuleMb=N` (8..1024) overrides; the module bound is then MODULES_PER_MIB per MiB, at least 1024.
  // In game the budget still bound: Chrome's GPU main thread spent ~2/3 of its time re-creating evicted
  // modules. Pack metadata averages ~66 KiB WGSL per module (median ~53 KiB, p99 ~245 KiB), so the
  // ~1.3k-module in-game working set needs ~86 MiB. A later in-game run held ~144 MiB of modules in
  // use, so 96 MiB / 1536 kept evicting and recreating (~51% of GPU-process main-thread time in
  // createShaderModule, ~51% of worker time in V8 GC); at 512 MiB there were 0 recreates and GC was ~3%.
  // Hence 256 MiB / 4096 on >= 8 GiB devices. WORKER_LRU_POLICY also keeps modules a pipeline create used in the last PROTECT_FRAMES
  // presents, up to HARD_CEILING_FACTOR x the budget, so a burst of new pipelines doesn't evict
  // modules that are still being referenced.
  const MIB = 1024 * 1024;
  const WORKER_WGSL_BUDGET_MIB = 256;
  const WORKER_WGSL_BUDGET_MIB_MID_MEMORY = 96;
  const WORKER_WGSL_BUDGET_MIB_LOW_MEMORY = 48;
  const MODULES_PER_MIB = 16;
  const DEFAULT_WORKER_MAX_LIVE = 1024;
  const WORKER_LRU_POLICY = Object.freeze({ protectFrames: 300, hardCeilingFactor: 1.5, windowMs: 10000 });

  function resolveWorkerWgslBudgetMib(shaderModuleMb, deviceMemoryGb) {
    const mb = typeof shaderModuleMb === 'string' ? Number(shaderModuleMb) : shaderModuleMb;
    if (typeof mb === 'number' && Number.isFinite(mb) && mb > 0) {
      return Math.min(1024, Math.max(8, Math.floor(mb)));
    }
    const mem =
      deviceMemoryGb !== undefined
        ? deviceMemoryGb
        : typeof navigator !== 'undefined' && navigator
          ? navigator.deviceMemory
          : undefined;
    if (typeof mem === 'number' && mem > 0) {
      if (mem < 4) return WORKER_WGSL_BUDGET_MIB_LOW_MEMORY;
      if (mem < 8) return WORKER_WGSL_BUDGET_MIB_MID_MEMORY;
    }
    return WORKER_WGSL_BUDGET_MIB;
  }

  /**
   * Byte budget for the worker's pack-module LRU.
   *
   * @param {number | string | null | undefined} shaderModuleMb explicit MiB (`?shaderModuleMb=N`)
   * @param {number} [deviceMemoryGb] defaults to navigator.deviceMemory (unknown counts as >= 8)
   * @returns {number}
   */
  function resolveWorkerWgslBudgetBytes(shaderModuleMb, deviceMemoryGb) {
    return resolveWorkerWgslBudgetMib(shaderModuleMb, deviceMemoryGb) * MIB;
  }

  /** Live-module bound that goes with the byte budget: MODULES_PER_MIB per MiB, at least 1024. */
  function resolveWorkerMaxLiveModules(shaderModuleMb, deviceMemoryGb) {
    return Math.max(
      DEFAULT_WORKER_MAX_LIVE,
      resolveWorkerWgslBudgetMib(shaderModuleMb, deviceMemoryGb) * MODULES_PER_MIB
    );
  }

  function resolveMaxLiveShaderModules(options) {
    if (options && typeof options === 'object') {
      if (options.disableShaderModuleLru === true) {
        return Infinity;
      }
      if (options.maxLivePackShaderModules !== undefined) {
        if (options.maxLivePackShaderModules === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxLivePackShaderModules, DEFAULT_MAX_LIVE_SHADER_MODULES);
      }
      if (options.maxLiveShaderModules !== undefined) {
        if (options.maxLiveShaderModules === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxLiveShaderModules, DEFAULT_MAX_LIVE_SHADER_MODULES);
      }
      if (options.maxLive !== undefined) {
        if (options.maxLive === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxLive, DEFAULT_MAX_LIVE_SHADER_MODULES);
      }
      if (options.maxEntries !== undefined) {
        if (options.maxEntries === null) {
          return Infinity;
        }
        return normalizeMaxLive(options.maxEntries, DEFAULT_MAX_LIVE_SHADER_MODULES);
      }
    }
    return DEFAULT_MAX_LIVE_SHADER_MODULES;
  }

  /**
   * O(1) bounded LRU tracker for live re-materializable GPUShaderModule handles.
   * Supports ref-counted pinning for in-flight async pipelines and oldest-first eviction
   * that skips pinned / non-evictable entries without stopping reclamation.
   */
  class ShaderModuleLru {
    /**
     * @param {{ maxLive?: number | null, maxEntries?: number | null, maxWgslBytes?: number | null, maxBytes?: number | null } | number} [options]
     */
    constructor(options = null) {
      if (typeof options === 'number') {
        this._maxLive = normalizeMaxLive(options, DEFAULT_MAX_LIVE_SHADER_MODULES);
        this._maxBytes = DEFAULT_MAX_WGSL_BYTES;
      } else {
        this._maxLive = resolveMaxLiveShaderModules(options);
        this._maxBytes = resolveMaxWgslBytes(options);
      }
      // Insertion-ordered Map: oldest first, most-recently-used last.
      // Value is the tracked WGSL byte size (non-negative integer) for zero-alloc byte budgeting.
      this._entries = new Map();
      this._tailId = undefined;
      // Ref-counted pin map: id -> positive integer pin count.
      this._pins = new Map();
      // Bounded set of IDs evicted by this LRU and not yet re-materialized or deleted.
      this._evictedIds = new Set();
      // Resident & cumulative telemetry counters.
      this._residentBytes = 0;
      this._peakBytes = 0;
      this._peakLiveCount = 0;
      this._hits = 0;
      this._misses = 0;
      this._evictions = 0;
      this._byteEvictions = 0;
      this._rematerializations = 0;
      // Recency guard (off unless `protectFrames` > 0): an entry touched within the last
      // `protectFrames` frames is only evicted above `hardCeilingFactor` x the caps.
      const policy = options && typeof options === 'object' ? options : null;
      this._protectFrames = normalizeMaxLive(policy && policy.protectFrames, 0);
      const factor = policy && policy.hardCeilingFactor;
      this._hardCeilingFactor = typeof factor === 'number' && factor >= 1 ? factor : 1;
      this._frame = 0;
      this._lastUseFrame = new Map();
      this._protectedSkips = 0;
      // Windowed counter line (off unless `windowMs` > 0 and `log` is a function).
      this._windowMs = normalizeMaxLive(policy && policy.windowMs, 0);
      this._windowLog = policy && typeof policy.log === 'function' ? policy.log : null;
      this._windowStart = -1;
      this._winCreates = 0;
      this._winHits = 0;
      this._winEvictions = 0;
      this._winRecreates = 0;
      this._winProtectedSkips = 0;
    }

    get protectFrames() {
      return this._protectFrames;
    }

    get protectedSkips() {
      return this._protectedSkips;
    }

    /** Current frame (present count) used by the recency guard. */
    setFrame(frame) {
      if (typeof frame === 'number' && frame > this._frame) {
        this._frame = frame;
      }
    }

    /**
     * Close the counter window once `windowMs` has elapsed and log one line when it saw any
     * create, eviction or recreate: `[shader-module-lru] t=a-bs creates= hits= evictions= recreates= ...`.
     * A recreate is a create of an id this LRU evicted before.
     *
     * @param {number} nowMs
     * @returns {boolean} True if a window was closed
     */
    tickWindow(nowMs) {
      if (this._windowMs <= 0 || typeof nowMs !== 'number') {
        return false;
      }
      if (this._windowStart < 0) {
        this._windowStart = nowMs;
        return false;
      }
      if (nowMs - this._windowStart < this._windowMs) {
        return false;
      }
      if (
        this._windowLog !== null &&
        (this._winCreates > 0 || this._winEvictions > 0 || this._winRecreates > 0)
      ) {
        const t0 = Math.round(this._windowStart / 1000);
        this._windowLog(
          `[shader-module-lru] t=${t0}-${Math.round(nowMs / 1000)}s creates=${this._winCreates} ` +
            `hits=${this._winHits} evictions=${this._winEvictions} recreates=${this._winRecreates} ` +
            `protectedSkips=${this._winProtectedSkips} live=${this._entries.size} ` +
            `wgslMiB=${(this._residentBytes / MIB).toFixed(1)} capMiB=${Math.round(this._maxBytes / MIB)}`
        );
      }
      this._windowStart = nowMs;
      this._winCreates = 0;
      this._winHits = 0;
      this._winEvictions = 0;
      this._winRecreates = 0;
      this._winProtectedSkips = 0;
      return true;
    }

    get maxLive() {
      return this._maxLive;
    }

    get maxBytes() {
      return this._maxBytes;
    }

    get maxWgslBytes() {
      return this._maxBytes;
    }

    get size() {
      return this._entries.size;
    }

    get liveCount() {
      return this._entries.size;
    }

    get residentCount() {
      return this._entries.size;
    }

    get residentBytes() {
      return this._residentBytes;
    }

    get residentWgslBytes() {
      return this._residentBytes;
    }

    get peakBytes() {
      return this._peakBytes;
    }

    get peakWgslBytes() {
      return this._peakBytes;
    }

    get hits() {
      return this._hits;
    }

    get misses() {
      return this._misses;
    }

    get empty() {
      return this._entries.size === 0;
    }

    get peakLiveCount() {
      return this._peakLiveCount;
    }

    get pinnedCount() {
      return this._pins.size;
    }

    get evictions() {
      return this._evictions;
    }

    get byteEvictions() {
      return this._byteEvictions;
    }

    get rematerializations() {
      return this._rematerializations;
    }

    get evictedPendingCount() {
      return this._evictedIds.size;
    }

    setMaxLive(maxLive) {
      if (maxLive === null || maxLive === Infinity) {
        this._maxLive = Infinity;
        return this._maxLive;
      }
      this._maxLive = normalizeMaxLive(maxLive, this._maxLive);
      return this._maxLive;
    }

    setMaxBytes(maxBytes) {
      if (maxBytes === null || maxBytes === Infinity) {
        this._maxBytes = Infinity;
        return this._maxBytes;
      }
      this._maxBytes = normalizeMaxLive(maxBytes, this._maxBytes);
      return this._maxBytes;
    }

    setMaxWgslBytes(maxWgslBytes) {
      return this.setMaxBytes(maxWgslBytes);
    }

    getEntryBytes(id) {
      const val = this._entries.get(id);
      return val !== undefined ? val : 0;
    }

    /**
     * Mark `id` as most-recently-used. O(1); zero Map mutations & zero allocations when already tail
     * and byte size is unchanged.
     *
     * @param {number | string} id
     * @param {number} [byteSize]
     */
    touch(id, byteSize) {
      if (this._evictedIds.size > 0) {
        this._evictedIds.delete(id);
      }
      if (this._protectFrames > 0) {
        this._lastUseFrame.set(id, this._frame);
      }
      const prevBytes = this._entries.get(id);
      if (prevBytes !== undefined) {
        this._hits += 1;
        this._winHits += 1;
        const nextBytes = byteSize !== undefined ? normalizeByteSize(byteSize) : prevBytes;
        if (nextBytes !== prevBytes) {
          this._residentBytes += nextBytes - prevBytes;
          if (this._residentBytes < 0) {
            this._residentBytes = 0;
          }
          if (this._residentBytes > this._peakBytes) {
            this._peakBytes = this._residentBytes;
          }
          if (this._tailId === id || this._entries.size === 1) {
            this._entries.set(id, nextBytes);
            this._tailId = id;
            return;
          }
        } else if (this._tailId === id || this._entries.size === 1) {
          this._tailId = id;
          return;
        }
        this._entries.delete(id);
        this._entries.set(id, nextBytes);
        this._tailId = id;
        return;
      }
      this._misses += 1;
      this._winCreates += 1;
      const bytes = byteSize !== undefined ? normalizeByteSize(byteSize) : 0;
      this._entries.set(id, bytes);
      this._tailId = id;
      const liveNow = this._entries.size;
      if (liveNow > this._peakLiveCount) {
        this._peakLiveCount = liveNow;
      }
      if (bytes > 0) {
        this._residentBytes += bytes;
        if (this._residentBytes > this._peakBytes) {
          this._peakBytes = this._residentBytes;
        }
      }
    }

    has(id) {
      return this._entries.has(id);
    }

    contains(id) {
      return this._entries.has(id);
    }

    wasEvicted(id) {
      return this._evictedIds.size > 0 && this._evictedIds.has(id);
    }

    /**
     * Record that a previously evicted module `id` was re-materialized and is live again.
     *
     * @param {number | string} id
     * @param {number} [byteSize]
     */
    recordRematerialization(id, byteSize) {
      if (this._evictedIds.size > 0) {
        this._evictedIds.delete(id);
      }
      this._rematerializations += 1;
      this._winRecreates += 1;
      this.touch(id, byteSize);
    }

    /**
     * Increment reference-counted pin for `id` (e.g. while referenced by an in-flight async pipeline).
     *
     * @param {number | string} id
     * @returns {number} New pin refcount
     */
    pin(id) {
      const next = (this._pins.get(id) || 0) + 1;
      this._pins.set(id, next);
      return next;
    }

    /**
     * Decrement reference-counted pin for `id`.
     *
     * @param {number | string} id
     * @returns {number} Remaining pin refcount
     */
    unpin(id) {
      const cur = this._pins.get(id);
      if (cur === undefined) {
        return 0;
      }
      if (cur <= 1) {
        this._pins.delete(id);
        return 0;
      }
      const next = cur - 1;
      this._pins.set(id, next);
      return next;
    }

    isPinned(id) {
      return this._pins.size > 0 && this._pins.has(id);
    }

    /**
     * Remove `id` from LRU, pin, and evicted tracking. O(1).
     *
     * @param {number | string} id
     * @returns {boolean} True if `id` was tracked as live in the LRU
     */
    delete(id) {
      if (this._pins.size > 0) {
        this._pins.delete(id);
      }
      if (this._evictedIds.size > 0) {
        this._evictedIds.delete(id);
      }
      if (this._lastUseFrame.size > 0) {
        this._lastUseFrame.delete(id);
      }
      const bytes = this._entries.get(id);
      if (bytes === undefined) {
        return false;
      }
      this._entries.delete(id);
      if (bytes > 0) {
        this._residentBytes -= bytes;
        if (this._residentBytes < 0 || this._entries.size === 0) {
          this._residentBytes = 0;
        }
      } else if (this._entries.size === 0) {
        this._residentBytes = 0;
      }
      if (this._tailId === id) {
        this._tailId = undefined;
      }
      return true;
    }

    erase(id) {
      return this.delete(id);
    }

    /**
     * Evict oldest unpinned entries until both `liveCount <= targetMaxLive` AND
     * `residentBytes <= targetMaxBytes` (or no evictable entries remain).
     * Pinned entries (and entries for which `canEvict(id)` returns false) are skipped without stopping
     * the scan so older/next evictable entries are still reclaimed.
     * Removes each evicted `id` from the LRU BEFORE invoking `onEvict(id)`.
     *
     * Accepted call forms (zero-alloc when reusing an options object):
     *   evictIfNeeded({ maxLive?, maxBytes?, maxWgslBytes?, canEvict?, onEvict? })
     *   evictIfNeeded(maxLive, canEvict, onEvict)
     *   evictIfNeeded(canEvict, onEvict)
     *
     * @returns {number} Number of entries evicted
     */
    evictIfNeeded(maxLiveOrOpts, canEvictArg, onEvictArg) {
      let targetMax = this._maxLive;
      let targetMaxBytes = this._maxBytes;
      let canEvict = null;
      let onEvict = null;
      let ignoreRecency = false;

      if (typeof maxLiveOrOpts === 'number') {
        targetMax = normalizeMaxLive(maxLiveOrOpts, this._maxLive);
        canEvict = typeof canEvictArg === 'function' ? canEvictArg : null;
        onEvict = typeof onEvictArg === 'function' ? onEvictArg : null;
      } else if (typeof maxLiveOrOpts === 'function') {
        canEvict = maxLiveOrOpts;
        onEvict = typeof canEvictArg === 'function' ? canEvictArg : null;
      } else if (maxLiveOrOpts && typeof maxLiveOrOpts === 'object') {
        if (maxLiveOrOpts.maxLive !== undefined) {
          targetMax =
            maxLiveOrOpts.maxLive === null
              ? Infinity
              : normalizeMaxLive(maxLiveOrOpts.maxLive, this._maxLive);
        }
        if (maxLiveOrOpts.maxWgslBytes !== undefined) {
          targetMaxBytes =
            maxLiveOrOpts.maxWgslBytes === null
              ? Infinity
              : normalizeMaxLive(maxLiveOrOpts.maxWgslBytes, this._maxBytes);
        } else if (maxLiveOrOpts.maxBytes !== undefined) {
          targetMaxBytes =
            maxLiveOrOpts.maxBytes === null
              ? Infinity
              : normalizeMaxLive(maxLiveOrOpts.maxBytes, this._maxBytes);
        }
        canEvict = typeof maxLiveOrOpts.canEvict === 'function' ? maxLiveOrOpts.canEvict : null;
        onEvict = typeof maxLiveOrOpts.onEvict === 'function' ? maxLiveOrOpts.onEvict : null;
        ignoreRecency = maxLiveOrOpts.ignoreRecency === true;
      }

      if (this._entries.size <= targetMax && this._residentBytes <= targetMaxBytes) {
        return 0;
      }
      if (this._protectFrames === 0 || ignoreRecency) {
        return this._evictPass(targetMax, targetMaxBytes, canEvict, onEvict, false);
      }
      // Unreferenced LRU entries first; recently used ones only down to the hard ceiling.
      let evicted = this._evictPass(targetMax, targetMaxBytes, canEvict, onEvict, true);
      const f = this._hardCeilingFactor;
      const ceilMax = targetMax === Infinity ? Infinity : Math.floor(targetMax * f);
      const ceilBytes = targetMaxBytes === Infinity ? Infinity : Math.floor(targetMaxBytes * f);
      if (this._entries.size > ceilMax || this._residentBytes > ceilBytes) {
        evicted += this._evictPass(ceilMax, ceilBytes, canEvict, onEvict, false);
      }
      return evicted;
    }

    _evictPass(targetMax, targetMaxBytes, canEvict, onEvict, honorRecency) {
      let evicted = 0;
      for (const id of this._entries.keys()) {
        if (this._entries.size <= targetMax && this._residentBytes <= targetMaxBytes) {
          break;
        }
        if (this._pins.size > 0 && this._pins.has(id)) {
          continue;
        }
        if (honorRecency) {
          const last = this._lastUseFrame.get(id);
          if (last !== undefined && this._frame - last < this._protectFrames) {
            this._protectedSkips += 1;
            this._winProtectedSkips += 1;
            // _entries insertion order is monotonic in _lastUseFrame (touch moves to tail and
            // setFrame is non-decreasing), so every remaining entry is also within protectFrames.
            break;
          }
        }
        const byteOnly = this._entries.size <= targetMax && this._residentBytes > targetMaxBytes;
        const entryBytes = this._entries.get(id) || 0;
        if (byteOnly && entryBytes === 0) {
          continue;
        }
        if (canEvict !== null && !canEvict(id)) {
          continue;
        }
        this._entries.delete(id);
        if (entryBytes > 0) {
          this._residentBytes -= entryBytes;
          if (this._residentBytes < 0 || this._entries.size === 0) {
            this._residentBytes = 0;
          }
        } else if (this._entries.size === 0) {
          this._residentBytes = 0;
        }
        if (this._tailId === id) {
          this._tailId = undefined;
        }
        if (this._lastUseFrame.size > 0) {
          this._lastUseFrame.delete(id);
        }
        if (this._evictedIds.size >= MAX_TRACKED_EVICTED_IDS && !this._evictedIds.has(id)) {
          const oldestEvicted = this._evictedIds.keys().next().value;
          if (oldestEvicted !== undefined) {
            this._evictedIds.delete(oldestEvicted);
          }
        }
        this._evictedIds.add(id);
        this._evictions += 1;
        this._winEvictions += 1;
        if (byteOnly) {
          this._byteEvictions += 1;
        }
        evicted += 1;
        if (onEvict !== null) {
          onEvict(id);
        }
      }
      return evicted;
    }

    /**
     * Clear live & pin state (e.g. device loss or destroy). Pass `{ resetCounters: true }` to zero
     * cumulative telemetry counters as well.
     *
     * @param {{ resetCounters?: boolean } | null} [options]
     */
    clear(options = null) {
      this._entries.clear();
      this._pins.clear();
      this._evictedIds.clear();
      this._lastUseFrame.clear();
      this._tailId = undefined;
      this._residentBytes = 0;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this.resetStats();
      }
    }

    onDeviceLost(options = null) {
      this.clear(options);
    }

    reset(options = null) {
      this.clear(options);
    }

    destroy(options = null) {
      this.clear(options);
    }

    resetStats() {
      this._peakLiveCount = this._entries.size;
      this._peakBytes = this._residentBytes;
      this._hits = 0;
      this._misses = 0;
      this._evictions = 0;
      this._byteEvictions = 0;
      this._rematerializations = 0;
    }

    getStats() {
      const stats = {
        maxLive: this._maxLive,
        liveCount: this._entries.size,
        peakLiveCount: this._peakLiveCount,
        pinnedCount: this._pins.size,
        evictions: this._evictions,
        rematerializations: this._rematerializations,
        evictedPendingCount: this._evictedIds.size,
      };
      // Additive hit/miss & WGSL byte-budget telemetry exposed as non-enumerable properties so
      // legacy deepEqual snapshots keep their exact own-enumerable shape while callers reading
      // stats.hits / misses / residentCount / residentWgslBytes / peakBytes work seamlessly.
      Object.defineProperties(stats, {
        live: { value: this._entries.size, enumerable: false, configurable: true },
        capacity: { value: this._maxLive, enumerable: false, configurable: true },
        peak: { value: this._peakLiveCount, enumerable: false, configurable: true },
        pinned: { value: this._pins.size, enumerable: false, configurable: true },
        wgslBytes: { value: this._residentBytes, enumerable: false, configurable: true },
        hits: { value: this._hits, enumerable: false, configurable: true },
        misses: { value: this._misses, enumerable: false, configurable: true },
        residentCount: { value: this._entries.size, enumerable: false, configurable: true },
        residentBytes: { value: this._residentBytes, enumerable: false, configurable: true },
        residentWgslBytes: { value: this._residentBytes, enumerable: false, configurable: true },
        peakBytes: { value: this._peakBytes, enumerable: false, configurable: true },
        peakWgslBytes: { value: this._peakBytes, enumerable: false, configurable: true },
        maxBytes: { value: this._maxBytes, enumerable: false, configurable: true },
        maxWgslBytes: { value: this._maxBytes, enumerable: false, configurable: true },
        byteEvictions: { value: this._byteEvictions, enumerable: false, configurable: true },
        protectedSkips: { value: this._protectedSkips, enumerable: false, configurable: true },
      });
      if (this._churn) {
        stats.churn = this._churn.getStats(); // opt-in ?shaderChurn=1 (shader_module_churn.js)
      }
      return stats;
    }

    /**
     * Return an all-enumerable telemetry snapshot including count, byte budget, hits, misses,
     * pins, evictions, and rematerializations.
     */
    getTelemetry() {
      return {
        live: this._entries.size,
        capacity: this._maxLive,
        peak: this._peakLiveCount,
        pinned: this._pins.size,
        maxLive: this._maxLive,
        maxBytes: this._maxBytes,
        maxWgslBytes: this._maxBytes,
        liveCount: this._entries.size,
        residentCount: this._entries.size,
        peakLiveCount: this._peakLiveCount,
        wgslBytes: this._residentBytes,
        residentBytes: this._residentBytes,
        residentWgslBytes: this._residentBytes,
        peakBytes: this._peakBytes,
        peakWgslBytes: this._peakBytes,
        pinnedCount: this._pins.size,
        hits: this._hits,
        misses: this._misses,
        evictions: this._evictions,
        byteEvictions: this._byteEvictions,
        rematerializations: this._rematerializations,
        evictedPendingCount: this._evictedIds.size,
        protectFrames: this._protectFrames,
        protectedSkips: this._protectedSkips,
      };
    }
  }

  function createShaderModuleLru(options) {
    return new ShaderModuleLru(options);
  }

  // ---- Processor-level wiring helpers for WgpuCommandProcessor ----

  function getEntryLookupHash(entry) {
    if (!entry || typeof entry !== 'object') {
      return null;
    }
    if (typeof entry.resolvedHash === 'string' && entry.resolvedHash.length > 0) {
      return entry.resolvedHash;
    }
    if (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0) {
      return entry.requestedHash;
    }
    if (typeof entry.hashHex === 'string' && entry.hashHex.length > 0) {
      return entry.hashHex;
    }
    return null;
  }

  function normalizePackHashKey(packCache, hashHex) {
    if (!packCache || typeof hashHex !== 'string' || hashHex.length === 0) {
      return null;
    }
    if (packCache._shaderEntriesByHex instanceof Map) {
      const fastKey = packCache._shaderEntriesByHex.get(hashHex);
      if (fastKey !== undefined) {
        return fastKey;
      }
    }
    if (packCache._byHex instanceof Map) {
      const fastEntry = packCache._byHex.get(hashHex);
      if (fastEntry !== undefined && fastEntry.hash !== undefined) {
        return fastEntry.hash;
      }
    }
    if (typeof packCache.has === 'function') {
      try {
        if (packCache.has(hashHex)) {
          return hashHex;
        }
      } catch (_) {
        // Try BigInt key below if packCache expects BigInt.
      }
      try {
        const bi = BigInt(hashHex);
        if (packCache.has(bi)) {
          return bi;
        }
      } catch (_) {
        // Not a valid numeric/hex BigInt string.
      }
    }
    return null;
  }

  function resolvePackCacheForEntry(processor, entry) {
    if (entry && entry._rangedPackRef && entry._rangedPackRef.packCache) {
      return entry._rangedPackRef.packCache;
    }
    if (processor && processor.wgslPackCache) {
      return processor.wgslPackCache;
    }
    if (processor && processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) {
      return processor.shaderFallbackRouter._packLoader;
    }
    return null;
  }

  function isPackRanged(pack) {
    return Boolean(pack && (pack.mode === 'ranged' || pack.isRanged === true));
  }

  function lookupPackRecord(packCache, key) {
    if (!packCache) return null;
    const map =
      packCache._shaderEntries instanceof Map
        ? packCache._shaderEntries
        : packCache._entriesByHash instanceof Map
          ? packCache._entriesByHash
          : null;
    if (!map) return null;
    if (typeof key === 'bigint') {
      return map.get(key) || null;
    }
    if (typeof key === 'string' && packCache._shaderEntriesByHex instanceof Map) {
      const fastKey = packCache._shaderEntriesByHex.get(key);
      if (fastKey !== undefined) {
        return map.get(fastKey) || null;
      }
    }
    const bi = safeToBigInt(key);
    return bi !== null ? map.get(bi) || null : map.get(key) || null;
  }

  function packCacheCanReadSync(packCache, key) {
    if (!packCache || key === null || key === undefined) {
      return false;
    }
    const rec = lookupPackRecord(packCache, key);
    if (rec) {
      if (isPackRanged(rec.pack)) {
        return (
          typeof packCache.hasCachedWgslText === 'function' && packCache.hasCachedWgslText(key)
        );
      }
      return true;
    }
    if (isPackRanged(packCache)) {
      return (
        typeof packCache.hasCachedWgslText === 'function' && packCache.hasCachedWgslText(key)
      );
    }
    return typeof packCache.getWgsl === 'function' || typeof packCache.getEntry === 'function';
  }

  function safeToBigInt(value) {
    if (typeof value === 'bigint') return value;
    if (typeof value === 'string') {
      try {
        return BigInt(value);
      } catch (_) {
        return null;
      }
    }
    return null;
  }

  function resolveEntryWgslBytes(entry) {
    if (!entry || typeof entry !== 'object') {
      return 0;
    }
    if (typeof entry.wgslBytes === 'number' && Number.isFinite(entry.wgslBytes) && entry.wgslBytes > 0) {
      return Math.floor(entry.wgslBytes);
    }
    if (
      typeof entry._compiledWgslBytes === 'number' &&
      Number.isFinite(entry._compiledWgslBytes) &&
      entry._compiledWgslBytes > 0
    ) {
      return Math.floor(entry._compiledWgslBytes);
    }
    if (typeof entry.codeLen === 'number' && Number.isFinite(entry.codeLen) && entry.codeLen > 0) {
      return Math.floor(entry.codeLen);
    }
    if (typeof entry.code === 'string' && entry.code.length > 0) {
      return entry.code.length;
    }
    return 0;
  }

  function packCacheCanRematerializeHash(pc, lookupHash) {
    if (!pc) return false;
    const key = normalizePackHashKey(pc, lookupHash);
    if (key !== null) {
      return packCacheCanReadSync(pc, key) || typeof pc.getWgslAsync === 'function';
    }
    if (typeof pc.getWgsl === 'function' || typeof pc.getEntry === 'function') {
      // Custom mock pack caches without `.has()` are still re-materializable if they expose
      // synchronous `getWgsl`/`getEntry` and aren't ranged.
      return pc.isRanged !== true && typeof pc.has !== 'function';
    }
    return false;
  }

  function canRematerializePackShaderEntry(processor, entry) {
    if (!processor || !entry || entry.source !== 'pack') {
      return false;
    }
    if (entry.oversizedRejected === true || entry.oversizedFallback === true) {
      return false;
    }
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) {
      return false;
    }
    const rangedRef = entry._rangedPackRef;
    if (rangedRef && rangedRef.packCache && typeof rangedRef.packCache.getWgslAsync === 'function') {
      return true;
    }
    const primaryPack = processor.wgslPackCache || null;
    if (primaryPack && packCacheCanRematerializeHash(primaryPack, lookupHash)) {
      return true;
    }
    const routerPack =
      (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) || null;
    if (routerPack && routerPack !== primaryPack && packCacheCanRematerializeHash(routerPack, lookupHash)) {
      return true;
    }
    return false;
  }

  function isEvictablePackShaderEntry(processor, entry) {
    return Boolean(
      entry &&
        entry.module &&
        entry.source === 'pack' &&
        !entry.pendingRanged &&
        !entry.lazyRanged &&
        !entry.oversizedRejected &&
        !entry.oversizedFallback &&
        canRematerializePackShaderEntry(processor, entry)
    );
  }

  function tryLookupPackWgslSync(pc, lookupHash) {
    if (!pc) return null;
    const key = normalizePackHashKey(pc, lookupHash);
    const effectiveKey = key !== null ? key : lookupHash;
    if (key !== null && !packCacheCanReadSync(pc, key)) {
      return null;
    }
    const hadCachedText =
      typeof pc.hasCachedWgslText === 'function' ? Boolean(pc.hasCachedWgslText(effectiveKey)) : true;
    let wgsl = null;
    if (typeof pc.getWgsl === 'function') {
      try {
        const hit = pc.getWgsl(effectiveKey);
        if (typeof hit === 'string' && hit.length > 0) {
          wgsl = hit;
        } else if (hit && typeof hit.wgsl === 'string' && hit.wgsl.length > 0) {
          wgsl = hit.wgsl;
        }
      } catch (_) {
        wgsl = null;
      }
    }
    if (!wgsl && typeof pc.getEntry === 'function') {
      try {
        const rec = pc.getEntry(effectiveKey);
        if (rec && typeof rec.wgsl === 'string' && rec.wgsl.length > 0) {
          wgsl = rec.wgsl;
        }
      } catch (_) {
        wgsl = null;
      }
    }
    if (!wgsl) return null;
    return {
      wgsl,
      packCache: pc,
      key: effectiveKey,
      releaseAfterCompile: !hadCachedText && typeof pc.releaseWgslText === 'function',
    };
  }

  function lookupPackWgslSyncForRematerialize(processor, entry) {
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) {
      return null;
    }
    const rangedPack = entry._rangedPackRef && entry._rangedPackRef.packCache ? entry._rangedPackRef.packCache : null;
    if (rangedPack) {
      const hit = tryLookupPackWgslSync(rangedPack, lookupHash);
      if (hit) return hit;
    }
    const primaryPack = processor.wgslPackCache || null;
    if (primaryPack && primaryPack !== rangedPack) {
      const hit = tryLookupPackWgslSync(primaryPack, lookupHash);
      if (hit) return hit;
    }
    const routerPack =
      (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) || null;
    if (routerPack && routerPack !== rangedPack && routerPack !== primaryPack) {
      const hit = tryLookupPackWgslSync(routerPack, lookupHash);
      if (hit) return hit;
    }
    return null;
  }

  function resolveRangedBackingForEviction(processor, entry) {
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) {
      return null;
    }
    if (
      entry._rangedPackRef &&
      entry._rangedPackRef.packCache &&
      typeof entry._rangedPackRef.packCache.getWgslAsync === 'function'
    ) {
      return entry._rangedPackRef;
    }
    const pc = resolvePackCacheForEntry(processor, entry);
    if (pc && typeof pc.getWgslAsync === 'function') {
      const key = normalizePackHashKey(pc, lookupHash);
      if (key !== null) {
        return { packCache: pc, lookupKey: key, lookupHashHex: lookupHash };
      }
    }
    return null;
  }

  function packCacheHasNonRangedSyncBacking(pc, lookupHash) {
    if (!pc) return false;
    if (pc._shaderEntries instanceof Map || pc._entriesByHash instanceof Map) {
      const key = normalizePackHashKey(pc, lookupHash);
      if (key !== null) {
        const rec = lookupPackRecord(pc, key);
        if (rec && !isPackRanged(rec.pack)) {
          return true;
        }
      }
      return false;
    }
    if (isPackRanged(pc)) {
      return false;
    }
    const key = normalizePackHashKey(pc, lookupHash);
    return (
      (key !== null || typeof pc.has !== 'function') &&
      (typeof pc.getWgsl === 'function' || typeof pc.getEntry === 'function')
    );
  }

  function hasNonRangedSyncPackBacking(processor, entry) {
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) return false;
    const primaryPack = processor.wgslPackCache || null;
    if (primaryPack && packCacheHasNonRangedSyncBacking(primaryPack, lookupHash)) {
      return true;
    }
    const routerPack =
      (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) || null;
    if (routerPack && routerPack !== primaryPack && packCacheHasNonRangedSyncBacking(routerPack, lookupHash)) {
      return true;
    }
    return false;
  }

  function isReferencedByPendingRangedPipeline(processor, id) {
    const pending = processor._pendingRangedPipelines;
    if (!pending || pending.size === 0) {
      return false;
    }
    for (const rec of pending.values()) {
      if (rec && Array.isArray(rec.shaderIds) && rec.shaderIds.indexOf(id) !== -1) {
        return true;
      }
    }
    return false;
  }

  /**
   * Attach a `ShaderModuleLru` and reusable zero-alloc eviction options to `processor`.
   */
  function attachShaderModuleLruToProcessor(processor, options) {
    const opts = options && typeof options === 'object' ? options : {};
    if (opts.shaderModuleLru && typeof opts.shaderModuleLru === 'object') {
      processor._shaderModuleLru = opts.shaderModuleLru;
    } else {
      const policy = opts.shaderModuleLruPolicy;
      processor._shaderModuleLru = new ShaderModuleLru(
        policy && typeof policy === 'object'
          ? {
              ...opts,
              protectFrames: policy.protectFrames,
              hardCeilingFactor: policy.hardCeilingFactor,
              windowMs: policy.windowMs,
              log:
                typeof policy.log === 'function'
                  ? policy.log
                  : typeof console !== 'undefined'
                    ? (line) => console.info(line)
                    : null,
            }
          : opts
      );
    }
    processor.shaderModuleLru = processor._shaderModuleLru;
    processor._shaderModuleLruEvictOpts = {
      maxLive: processor._shaderModuleLru.maxLive,
      maxBytes: processor._shaderModuleLru.maxBytes,
      ignoreRecency: false,
      canEvict: (id) => {
        if (
          processor._slotAwaitedRangedShaders &&
          processor._slotAwaitedRangedShaders.size > 0 &&
          processor._slotAwaitedRangedShaders.has(id)
        ) {
          return false;
        }
        if (isReferencedByPendingRangedPipeline(processor, id)) {
          return false;
        }
        const entry = processor.shaderModules.get(id);
        if (!entry || !entry.module) {
          return true;
        }
        return isEvictablePackShaderEntry(processor, entry);
      },
      onEvict: (id) => {
        const entry = processor.shaderModules.get(id);
        if (!entry || !entry.module) {
          return;
        }
        const oldMod = entry.module;
        if (typeof entry.code === 'string' && entry.code.length > 0 && !(entry.codeLen > 0)) {
          entry.codeLen = entry.code.length;
        }
        entry.code = null;
        entry.module = null;
        entry._compilationInfoPromise = null;
        entry._evictedByLru = true;
        if (
          processor.pipelineCache &&
          typeof processor.pipelineCache.releaseShaderModuleSource === 'function'
        ) {
          try {
            processor.pipelineCache.releaseShaderModuleSource(oldMod);
          } catch (_) {
            // Non-fatal cleanup error on custom mock caches.
          }
        }
        if (
          processor.resourceRegistry &&
          typeof processor.resourceRegistry.retire === 'function'
        ) {
          try {
            processor.resourceRegistry.retire('shaderModule', id);
          } catch (_) {
            // Non-fatal cleanup error on custom mock registries.
          }
        }
        // If the shader is backed only by a ranged pack (whose decoded text can be dropped at
        // any time), arm lazyRanged so the next pipeline referencing `id` transparently resolves
        // via getWgslAsync (instant cache hit or HTTP 206 Range fetch) before building.
        if (!hasNonRangedSyncPackBacking(processor, entry)) {
          const rangedRef = resolveRangedBackingForEviction(processor, entry);
          if (rangedRef && !entry.lazyRanged) {
            entry.pendingRanged = true;
            entry.lazyRanged = {
              stage: entry.stage,
              lookupHashHex: rangedRef.lookupHashHex,
              shaderGen: processor._shaderModuleGenerations.get(id) || 0,
              packCache: rangedRef.packCache,
              lookupKey: rangedRef.lookupKey,
            };
            processor._liveDeferredRangedShaderCount += 1;
          }
        }
      },
    };
    return processor._shaderModuleLru;
  }

  function noteShaderModuleLiveForProcessor(processor, id, entry) {
    const lru = processor && processor._shaderModuleLru;
    if (!lru || !isEvictablePackShaderEntry(processor, entry)) {
      return false;
    }
    if (lru._protectFrames > 0 && typeof processor.frameCount === 'number') {
      lru.setFrame(processor.frameCount);
    }
    const wgslBytes = resolveEntryWgslBytes(entry);
    if (entry._evictedByLru === true || lru.wasEvicted(id)) {
      entry._evictedByLru = false;
      lru.recordRematerialization(id, wgslBytes);
    } else {
      lru.touch(id, wgslBytes);
    }
    return true;
  }

  function nowMs() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  /**
   * Evict cold modules down to the caps. Also advances the LRU's recency frame from
   * `processor.frameCount` (presents) and closes its counter window. `ignoreRecency` (memory
   * pressure) evicts recently used modules too; pins and `canEvict` always hold.
   */
  function evictColdShaderModulesForProcessor(processor, maxLive, maxBytes, ignoreRecency) {
    const lru = processor && processor._shaderModuleLru;
    if (!lru) {
      return 0;
    }
    if (lru._protectFrames > 0 && typeof processor.frameCount === 'number') {
      lru.setFrame(processor.frameCount);
    }
    if (lru._windowMs > 0) {
      lru.tickWindow(nowMs());
    }
    if (lru.liveCount === 0) {
      return 0;
    }
    const targetMax =
      maxLive !== undefined
        ? maxLive === null
          ? Infinity
          : normalizeMaxLive(maxLive, lru.maxLive)
        : lru.maxLive;
    const targetMaxBytes =
      maxBytes !== undefined
        ? maxBytes === null
          ? Infinity
          : normalizeMaxLive(maxBytes, lru.maxBytes)
        : lru.maxBytes;
    if (lru.liveCount <= targetMax && lru.residentBytes <= targetMaxBytes) {
      return 0;
    }
    const opts = processor._shaderModuleLruEvictOpts;
    opts.maxLive = targetMax;
    opts.maxBytes = targetMaxBytes;
    opts.ignoreRecency = ignoreRecency === true;
    return lru.evictIfNeeded(opts);
  }

  /**
   * Transparently re-materialize a pack-backed shader module whose GPUShaderModule handle was
   * evicted by `ShaderModuleLru`, preserving cached metadata and keeping pack text retention at 0.
   */
  function rematerializeEvictedShaderEntry(processor, _resourceOps, id, entry) {
    if (!processor || !entry || entry.module) {
      return entry || null;
    }
    const syncHit = lookupPackWgslSyncForRematerialize(processor, entry);
    if (syncHit && syncHit.wgsl) {
      const prevCode = entry.code;
      const prevCodeLen = entry.codeLen;
      const prevLazyRanged = entry.lazyRanged || null;
      const prevPendingRanged = Boolean(entry.pendingRanged);
      entry.code = syncHit.wgsl;
      entry.codeLen = syncHit.wgsl.length;
      if (prevLazyRanged) {
        entry.lazyRanged = null;
        if (typeof processor._liveDeferredRangedShaderCount === 'number' && processor._liveDeferredRangedShaderCount > 0) {
          processor._liveDeferredRangedShaderCount -= 1;
        }
      }
      if (prevPendingRanged) {
        entry.pendingRanged = false;
      }
      let compiled = null;
      try {
        compiled = processor._compileShaderModuleEntry(id, entry, false);
      } finally {
        if (!compiled) {
          entry.code = prevCode;
          entry.codeLen = prevCodeLen;
          if (prevLazyRanged) {
            entry.lazyRanged = prevLazyRanged;
            if (typeof processor._liveDeferredRangedShaderCount === 'number') {
              processor._liveDeferredRangedShaderCount += 1;
            }
          }
          if (prevPendingRanged) {
            entry.pendingRanged = true;
          }
        } else if (prevCode === null && entry.code === syncHit.wgsl) {
          entry.code = null;
        }
        if (syncHit.releaseAfterCompile) {
          try {
            syncHit.packCache.releaseWgslText(syncHit.key);
          } catch (_) {
            // Non-fatal text cleanup.
          }
        }
      }
      if (!compiled) {
        return null;
      }
      return compiled;
    }

    // Fallback to ranged async re-fetch if available.
    const rangedRef = resolveRangedBackingForEviction(processor, entry);
    if (rangedRef && typeof processor._triggerLazyRangedShaderResolve === 'function') {
      if (!entry.lazyRanged) {
        entry.pendingRanged = true;
        entry.lazyRanged = {
          stage: entry.stage,
          lookupHashHex: rangedRef.lookupHashHex,
          shaderGen: processor._shaderModuleGenerations.get(id) || 0,
          packCache: rangedRef.packCache,
          lookupKey: rangedRef.lookupKey,
        };
        processor._liveDeferredRangedShaderCount += 1;
      }
      processor._triggerLazyRangedShaderResolve(id, entry);
      return null;
    }

    entry._evictedByLru = false;
    return null;
  }

  function pinProcessorShaderIds(processor, idA, idB) {
    const lru = processor && processor._shaderModuleLru;
    if (!lru) return 0;
    let mask = 0;
    if (typeof idA === 'number' && idA !== 0 && lru.has(idA)) {
      lru.pin(idA);
      mask |= 1;
    }
    if (typeof idB === 'number' && idB !== 0 && idB !== idA && lru.has(idB)) {
      lru.pin(idB);
      mask |= 2;
    }
    return mask;
  }

  function unpinProcessorShaderIds(processor, idA, idB) {
    const lru = processor && processor._shaderModuleLru;
    if (!lru) return;
    if (typeof idA === 'number' && idA !== 0) {
      lru.unpin(idA);
    }
    if (typeof idB === 'number' && idB !== 0 && idB !== idA) {
      lru.unpin(idB);
    }
  }

  /**
   * Register the `live-shader-modules` pool with `MemoryPressureController` so memory pressure
   * trims cold unpinned pack-backed GPUShaderModules promptly.
   */
  function registerShaderModuleMemoryPressurePool(processor, mp) {
    if (!mp || typeof mp.registerPool !== 'function') {
      return;
    }
    mp.registerPool({
      name: 'live-shader-modules',
      priority: 70,
      getBytes: () => {
        const lru = processor && processor._shaderModuleLru;
        return lru ? lru.liveCount * ESTIMATED_SHADER_MODULE_AST_BYTES : 0;
      },
      trimToBytes: (targetBytes) => {
        const lru = processor && processor._shaderModuleLru;
        if (!lru || lru.liveCount === 0) {
          return 0;
        }
        const targetCount = Math.max(
          0,
          Math.floor((Number(targetBytes) || 0) / ESTIMATED_SHADER_MODULE_AST_BYTES)
        );
        const evicted = evictColdShaderModulesForProcessor(processor, targetCount, undefined, true);
        return evicted * ESTIMATED_SHADER_MODULE_AST_BYTES;
      },
    });
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_LIVE_SHADER_MODULES,
    DEFAULT_MAX_WGSL_BYTES,
    ESTIMATED_SHADER_MODULE_AST_BYTES,
    resolveMaxLiveShaderModules,
    resolveMaxWgslBytes,
    resolveWorkerWgslBudgetBytes,
    resolveWorkerMaxLiveModules,
    WORKER_LRU_POLICY,
    ShaderModuleLru,
    createShaderModuleLru,
    isEvictablePackShaderEntry,
    canRematerializePackShaderEntry,
    attachShaderModuleLruToProcessor,
    noteShaderModuleLiveForProcessor,
    evictColdShaderModulesForProcessor,
    rematerializeEvictedShaderEntry,
    pinProcessorShaderIds,
    unpinProcessorShaderIds,
    registerShaderModuleMemoryPressurePool,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ShaderModuleLru = exportedApi;
  }
  if (root && typeof root === 'object' && root !== globalThis) {
    root.PlayGta6ShaderModuleLru = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
