'use strict';

// Bounded O(1) GPUShaderModule LRU tracker + processor wiring helpers (#2419, #663).
// Ports Native Dawn PR #2709 (runtime/gpu/native_exec/shader_module_lru.h) to Chrome Wasm64.
//
// In Chrome/Dawn, every live GPUShaderModule retains its full parsed Tint AST (~2-15 MiB each).
// Bounding live pack-backed GPUShaderModule handles (default 32) and releasing cold handles after
// pipelines have been built keeps worker/GPU-process RAM bounded while preserving all lightweight
// WGSL scan/reflection metadata on shader entries for transparent on-demand re-materialization.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6ShaderModuleLru) and Node.js CommonJS (module.exports),
// with zero leaked top-level lexical bindings and zero-alloc hot paths.

(function (root) {
  const DEFAULT_MAX_LIVE_SHADER_MODULES = 32;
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
     * @param {{ maxLive?: number | null, maxEntries?: number | null } | number} [options]
     */
    constructor(options = null) {
      if (typeof options === 'number') {
        this._maxLive = normalizeMaxLive(options, DEFAULT_MAX_LIVE_SHADER_MODULES);
      } else {
        this._maxLive = resolveMaxLiveShaderModules(options);
      }
      // Insertion-ordered Map: oldest first, most-recently-used last. Value is always 1.
      this._entries = new Map();
      this._tailId = undefined;
      // Ref-counted pin map: id -> positive integer pin count.
      this._pins = new Map();
      // Bounded set of IDs evicted by this LRU and not yet re-materialized or deleted.
      this._evictedIds = new Set();
      // Cumulative telemetry counters.
      this._peakLiveCount = 0;
      this._evictions = 0;
      this._rematerializations = 0;
    }

    get maxLive() {
      return this._maxLive;
    }

    get size() {
      return this._entries.size;
    }

    get liveCount() {
      return this._entries.size;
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

    /**
     * Mark `id` as most-recently-used. O(1); zero Map mutations & zero allocations when already tail.
     *
     * @param {number | string} id
     */
    touch(id) {
      if (this._evictedIds.size > 0) {
        this._evictedIds.delete(id);
      }
      if (this._entries.has(id)) {
        if (this._tailId !== id) {
          this._entries.delete(id);
          this._entries.set(id, 1);
          this._tailId = id;
        }
        return;
      }
      this._entries.set(id, 1);
      this._tailId = id;
      const liveNow = this._entries.size;
      if (liveNow > this._peakLiveCount) {
        this._peakLiveCount = liveNow;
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
     */
    recordRematerialization(id) {
      if (this._evictedIds.size > 0) {
        this._evictedIds.delete(id);
      }
      this._rematerializations += 1;
      this.touch(id);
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
      const had = this._entries.delete(id);
      if (had && this._tailId === id) {
        this._tailId = undefined;
      }
      return had;
    }

    erase(id) {
      return this.delete(id);
    }

    /**
     * Evict oldest unpinned entries until `liveCount <= targetMaxLive` or no evictable entries remain.
     * Pinned entries (and entries for which `canEvict(id)` returns false) are skipped without stopping
     * the scan so older/next evictable entries are still reclaimed.
     * Removes each evicted `id` from the LRU BEFORE invoking `onEvict(id)`.
     *
     * Accepted call forms (zero-alloc when reusing an options object):
     *   evictIfNeeded({ maxLive?, canEvict?, onEvict? })
     *   evictIfNeeded(maxLive, canEvict, onEvict)
     *   evictIfNeeded(canEvict, onEvict)
     *
     * @returns {number} Number of entries evicted
     */
    evictIfNeeded(maxLiveOrOpts, canEvictArg, onEvictArg) {
      let targetMax = this._maxLive;
      let canEvict = null;
      let onEvict = null;

      if (typeof maxLiveOrOpts === 'number') {
        targetMax = normalizeMaxLive(maxLiveOrOpts, this._maxLive);
        canEvict = typeof canEvictArg === 'function' ? canEvictArg : null;
        onEvict = typeof onEvictArg === 'function' ? onEvictArg : null;
      } else if (typeof maxLiveOrOpts === 'function') {
        canEvict = maxLiveOrOpts;
        onEvict = typeof canEvictArg === 'function' ? canEvictArg : null;
      } else if (maxLiveOrOpts && typeof maxLiveOrOpts === 'object') {
        if (maxLiveOrOpts.maxLive !== undefined) {
          targetMax = normalizeMaxLive(maxLiveOrOpts.maxLive, this._maxLive);
        }
        canEvict = typeof maxLiveOrOpts.canEvict === 'function' ? maxLiveOrOpts.canEvict : null;
        onEvict = typeof maxLiveOrOpts.onEvict === 'function' ? maxLiveOrOpts.onEvict : null;
      }

      if (this._entries.size <= targetMax) {
        return 0;
      }

      let evicted = 0;
      const hasPins = this._pins.size > 0;
      for (const id of this._entries.keys()) {
        if (this._entries.size <= targetMax) {
          break;
        }
        if (hasPins && this._pins.has(id)) {
          continue;
        }
        if (canEvict !== null && !canEvict(id)) {
          continue;
        }
        this._entries.delete(id);
        if (this._tailId === id) {
          this._tailId = undefined;
        }
        if (this._evictedIds.size >= MAX_TRACKED_EVICTED_IDS && !this._evictedIds.has(id)) {
          const oldestEvicted = this._evictedIds.keys().next().value;
          if (oldestEvicted !== undefined) {
            this._evictedIds.delete(oldestEvicted);
          }
        }
        this._evictedIds.add(id);
        this._evictions += 1;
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
      this._tailId = undefined;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this.resetStats();
      }
    }

    resetStats() {
      this._peakLiveCount = this._entries.size;
      this._evictions = 0;
      this._rematerializations = 0;
    }

    getStats() {
      return {
        maxLive: this._maxLive,
        liveCount: this._entries.size,
        peakLiveCount: this._peakLiveCount,
        pinnedCount: this._pins.size,
        evictions: this._evictions,
        rematerializations: this._rematerializations,
        evictedPendingCount: this._evictedIds.size,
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
    const bi = typeof key === 'bigint' ? key : safeToBigInt(key);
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
    const candidates = [
      processor.wgslPackCache || null,
      (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) || null,
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      const pc = candidates[i];
      if (!pc) continue;
      const key = normalizePackHashKey(pc, lookupHash);
      if (key !== null) {
        if (
          packCacheCanReadSync(pc, key) ||
          typeof pc.getWgslAsync === 'function'
        ) {
          return true;
        }
      } else if (typeof pc.getWgsl === 'function' || typeof pc.getEntry === 'function') {
        // Custom mock pack caches without `.has()` are still re-materializable if they expose
        // synchronous `getWgsl`/`getEntry` and aren't ranged.
        if (pc.isRanged !== true && typeof pc.has !== 'function') {
          return true;
        }
      }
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

  function lookupPackWgslSyncForRematerialize(processor, entry) {
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) {
      return null;
    }
    const candidates = [];
    if (entry._rangedPackRef && entry._rangedPackRef.packCache) {
      candidates.push(entry._rangedPackRef.packCache);
    }
    if (processor.wgslPackCache && candidates.indexOf(processor.wgslPackCache) === -1) {
      candidates.push(processor.wgslPackCache);
    }
    const routerPack =
      processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader;
    if (routerPack && candidates.indexOf(routerPack) === -1) {
      candidates.push(routerPack);
    }

    for (let i = 0; i < candidates.length; i += 1) {
      const pc = candidates[i];
      if (!pc) continue;
      const key = normalizePackHashKey(pc, lookupHash);
      const effectiveKey = key !== null ? key : lookupHash;
      if (key !== null && !packCacheCanReadSync(pc, key)) {
        continue;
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
      if (wgsl) {
        return {
          wgsl,
          packCache: pc,
          key: effectiveKey,
          releaseAfterCompile: !hadCachedText && typeof pc.releaseWgslText === 'function',
        };
      }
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

  function hasNonRangedSyncPackBacking(processor, entry) {
    const lookupHash = getEntryLookupHash(entry);
    if (!lookupHash) return false;
    const candidates = [
      processor.wgslPackCache || null,
      (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) || null,
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      const pc = candidates[i];
      if (!pc) continue;
      if (pc._shaderEntries instanceof Map || pc._entriesByHash instanceof Map) {
        const key = normalizePackHashKey(pc, lookupHash);
        if (key !== null) {
          const rec = lookupPackRecord(pc, key);
          if (rec && !isPackRanged(rec.pack)) {
            return true;
          }
        }
        continue;
      }
      if (isPackRanged(pc)) {
        continue;
      }
      const key = normalizePackHashKey(pc, lookupHash);
      if (
        (key !== null || typeof pc.has !== 'function') &&
        (typeof pc.getWgsl === 'function' || typeof pc.getEntry === 'function')
      ) {
        return true;
      }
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
      processor._shaderModuleLru = new ShaderModuleLru(opts);
    }
    processor.shaderModuleLru = processor._shaderModuleLru;
    processor._shaderModuleLruEvictOpts = {
      maxLive: processor._shaderModuleLru.maxLive,
      canEvict: (id) => {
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
    if (entry._evictedByLru === true || lru.wasEvicted(id)) {
      entry._evictedByLru = false;
      lru.recordRematerialization(id);
    } else {
      lru.touch(id);
    }
    return true;
  }

  function evictColdShaderModulesForProcessor(processor, maxLive) {
    const lru = processor && processor._shaderModuleLru;
    if (!lru || lru.liveCount === 0) {
      return 0;
    }
    const targetMax = maxLive !== undefined ? normalizeMaxLive(maxLive, lru.maxLive) : lru.maxLive;
    if (lru.liveCount <= targetMax) {
      return 0;
    }
    const opts = processor._shaderModuleLruEvictOpts;
    opts.maxLive = targetMax;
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
      entry.code = syncHit.wgsl;
      entry.codeLen = syncHit.wgsl.length;
      let compiled = null;
      try {
        compiled = processor._compileShaderModuleEntry(id, entry, false);
      } finally {
        if (syncHit.releaseAfterCompile) {
          try {
            syncHit.packCache.releaseWgslText(syncHit.key);
          } catch (_) {
            // Non-fatal text cleanup.
          }
        }
      }
      if (!compiled) {
        entry.code = prevCode;
        entry.codeLen = prevCodeLen;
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
    if (!lru) return;
    if (typeof idA === 'number' && idA !== 0) {
      lru.pin(idA);
    }
    if (typeof idB === 'number' && idB !== 0 && idB !== idA) {
      lru.pin(idB);
    }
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
        const evicted = evictColdShaderModulesForProcessor(processor, targetCount);
        return evicted * ESTIMATED_SHADER_MODULE_AST_BYTES;
      },
    });
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_LIVE_SHADER_MODULES,
    ESTIMATED_SHADER_MODULE_AST_BYTES,
    resolveMaxLiveShaderModules,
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
