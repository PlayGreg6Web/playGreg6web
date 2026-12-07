'use strict';

// Bounded per-GPUDevice WeakMap/LRU caches for reflected WebGPU BindGroupLayouts,
// PipelineLayouts, and immutable descriptor-array limit checks.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts -> globalThis.PlayGta6ReflectedLayoutCache) and Node.js CommonJS (module.exports).
(function (root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6ReflectedLayoutCache &&
    typeof root.PlayGta6ReflectedLayoutCache.getOrCreateCachedPipelineLayout === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6ReflectedLayoutCache;
    }
    return;
  }

  /** Default bounded LRU capacity for cached GPUPipelineLayouts per GPUDevice. */
  const DEFAULT_MAX_PIPELINE_LAYOUTS = 2048;

  /** Shared frozen OK limit-check result (zero allocations on valid layouts). */
  const FROZEN_OK_LIMIT_RESULT = Object.freeze({
    ok: true,
    stage: null,
    category: null,
    count: 0,
    limit: 0,
    reason: null,
  });

  function sanitizeMaxEntries(value, fallback) {
    if (value === undefined) return fallback;
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return Math.floor(value);
  }

  function createDeviceCacheState() {
    return {
      bglByDesc: new WeakMap(),
      limitCheckByDescs: new WeakMap(),
      bglIds: new WeakMap(),
      nextBglId: 1,
      pipelineLayouts: new Map(),
    };
  }

  function getBglIdToken(state, bgl) {
    if (bgl === null) return 'n';
    if (bgl === undefined) return 'u';
    const t = typeof bgl;
    if (t !== 'object' && t !== 'function') {
      return `p:${String(bgl)}`;
    }
    let id = state.bglIds.get(bgl);
    if (id === undefined) {
      id = state.nextBglId;
      state.nextBglId = id + 1;
      state.bglIds.set(bgl, id);
    }
    return id;
  }

  function buildBglTupleKey(state, bindGroupLayouts) {
    const len = bindGroupLayouts.length;
    if (len === 0) return '';
    if (len === 1) return `${getBglIdToken(state, bindGroupLayouts[0])}`;
    if (len === 2) {
      return `${getBglIdToken(state, bindGroupLayouts[0])}|${getBglIdToken(state, bindGroupLayouts[1])}`;
    }
    if (len === 3) {
      return `${getBglIdToken(state, bindGroupLayouts[0])}|${getBglIdToken(state, bindGroupLayouts[1])}|${getBglIdToken(state, bindGroupLayouts[2])}`;
    }
    if (len === 4) {
      return `${getBglIdToken(state, bindGroupLayouts[0])}|${getBglIdToken(state, bindGroupLayouts[1])}|${getBglIdToken(state, bindGroupLayouts[2])}|${getBglIdToken(state, bindGroupLayouts[3])}`;
    }
    let key = `${getBglIdToken(state, bindGroupLayouts[0])}`;
    for (let i = 1; i < len; i += 1) {
      key += `|${getBglIdToken(state, bindGroupLayouts[i])}`;
    }
    return key;
  }

  function snapshotLimitCheckResult(raw) {
    if (!raw || typeof raw !== 'object') {
      return raw;
    }
    if (raw.ok === true) {
      return FROZEN_OK_LIMIT_RESULT;
    }
    return Object.freeze({
      ok: false,
      stage: raw.stage !== undefined ? raw.stage : null,
      category: raw.category !== undefined ? raw.category : null,
      count: typeof raw.count === 'number' && Number.isFinite(raw.count) ? raw.count : 0,
      limit: typeof raw.limit === 'number' && Number.isFinite(raw.limit) ? raw.limit : 0,
      reason: raw.reason !== undefined ? raw.reason : null,
    });
  }

  class ReflectedLayoutCache {
    /**
     * @param {{ maxPipelineLayouts?: number }} [options]
     */
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxPipelineLayouts = sanitizeMaxEntries(
        opts.maxPipelineLayouts,
        DEFAULT_MAX_PIPELINE_LAYOUTS
      );
      this._deviceCaches = new WeakMap();
      this._stats = {
        pipelineLayoutHits: 0,
        pipelineLayoutMisses: 0,
        pipelineLayoutEvictions: 0,
        bglHits: 0,
        bglMisses: 0,
        limitCheckHits: 0,
        limitCheckMisses: 0,
      };
    }

    _getOrCreateDeviceState(device) {
      let state = this._deviceCaches.get(device);
      if (state === undefined) {
        state = createDeviceCacheState();
        this._deviceCaches.set(device, state);
      }
      return state;
    }

    /**
     * Return a cached `GPUPipelineLayout` for `(device, bindGroupLayouts)` or create and cache one
     * in a bounded per-device LRU keyed by monotonic WeakMap BGL IDs (`bglId0|bglId1|...`).
     *
     * Always returns the exact same `GPUPipelineLayout` reference for identical BGL tuples so
     * downstream `L<weakId>` pipeline deduplication stays 100% effective.
     *
     * @param {GPUDevice} device
     * @param {Array<GPUBindGroupLayout>} bindGroupLayouts
     * @param {string} [fallbackLabel]
     * @returns {GPUPipelineLayout | null}
     */
    getOrCreateCachedPipelineLayout(device, bindGroupLayouts, fallbackLabel) {
      if (!device || typeof device.createPipelineLayout !== 'function') {
        throw new TypeError('device must provide a createPipelineLayout(descriptor) method');
      }
      if (!Array.isArray(bindGroupLayouts)) {
        throw new TypeError('bindGroupLayouts must be an Array');
      }

      const state = this._getOrCreateDeviceState(device);
      const tupleKey = buildBglTupleKey(state, bindGroupLayouts);
      const maxEntries = this._maxPipelineLayouts;

      if (maxEntries > 0) {
        const map = state.pipelineLayouts;
        const cached = map.get(tupleKey);
        if (cached !== undefined) {
          if (map.size > 1) {
            map.delete(tupleKey);
            map.set(tupleKey, cached);
          }
          this._stats.pipelineLayoutHits += 1;
          return cached;
        }
      }

      this._stats.pipelineLayoutMisses += 1;
      const structuralLabel =
        typeof fallbackLabel === 'string' && fallbackLabel.length > 0
          ? fallbackLabel
          : tupleKey.length > 0
            ? `reflected-pl:${tupleKey}`
            : 'reflected-pl:empty';

      const layout = device.createPipelineLayout({
        label: structuralLabel,
        bindGroupLayouts,
      });
      if (!layout) {
        return null;
      }

      if (maxEntries > 0) {
        const map = state.pipelineLayouts;
        while (map.size >= maxEntries) {
          const oldestKey = map.keys().next().value;
          map.delete(oldestKey);
          this._stats.pipelineLayoutEvictions += 1;
        }
        map.set(tupleKey, layout);
      }

      return layout;
    }

    /**
     * O(1) zero-alloc per-device WeakMap lookup for frozen reflection `GPUBindGroupLayoutDescriptor`s.
     * Mutable (unfrozen) descriptors bypass the WeakMap safely so in-place caller edits never return
     * stale GPU layouts.
     *
     * @param {GPUDevice} device
     * @param {object} frozenGroupDesc
     * @param {Function} createFn
     * @returns {GPUBindGroupLayout | null}
     */
    getOrCreateCachedBindGroupLayout(device, frozenGroupDesc, createFn, arg0, arg1, arg2) {
      if (typeof createFn !== 'function') {
        throw new TypeError('createFn must be a function');
      }
      if (
        !device ||
        typeof device !== 'object' ||
        !frozenGroupDesc ||
        typeof frozenGroupDesc !== 'object' ||
        !Object.isFrozen(frozenGroupDesc)
      ) {
        return createFn(frozenGroupDesc, arg0, arg1, arg2);
      }

      const state = this._getOrCreateDeviceState(device);
      const cached = state.bglByDesc.get(frozenGroupDesc);
      if (cached !== undefined) {
        this._stats.bglHits += 1;
        return cached;
      }

      this._stats.bglMisses += 1;
      const created = createFn(frozenGroupDesc, arg0, arg1, arg2);
      if (created) {
        state.bglByDesc.set(frozenGroupDesc, created);
      }
      return created;
    }

    /**
     * O(1) zero-alloc per-device WeakMap memoization for limit checks on immutable frozen
     * descriptor arrays. Snapshots results immutably so shared caller scratch objects never
     * corrupt cached outcomes.
     *
     * @param {GPUDevice} device
     * @param {Array<object>} frozenDescriptors
     * @param {Function} checkFn
     * @returns {object}
     */
    getCachedLimitCheck(device, frozenDescriptors, checkFn, arg0, arg1, arg2) {
      if (typeof checkFn !== 'function') {
        throw new TypeError('checkFn must be a function');
      }
      if (
        !device ||
        typeof device !== 'object' ||
        !frozenDescriptors ||
        typeof frozenDescriptors !== 'object' ||
        !Object.isFrozen(frozenDescriptors)
      ) {
        return checkFn(frozenDescriptors, arg0, arg1, arg2);
      }

      const state = this._getOrCreateDeviceState(device);
      const cached = state.limitCheckByDescs.get(frozenDescriptors);
      if (cached !== undefined) {
        this._stats.limitCheckHits += 1;
        return cached;
      }

      this._stats.limitCheckMisses += 1;
      const raw = checkFn(frozenDescriptors, arg0, arg1, arg2);
      if (!raw || typeof raw !== 'object') {
        return raw;
      }
      const frozen = snapshotLimitCheckResult(raw);
      state.limitCheckByDescs.set(frozenDescriptors, frozen);
      return frozen;
    }

    /**
     * Evict all cached entries associated with a specific `GPUDevice` instance.
     *
     * @param {GPUDevice} device
     */
    clearDevice(device) {
      if (device && typeof device === 'object') {
        this._deviceCaches.delete(device);
      }
    }

    /**
     * Clear all per-device WeakMaps and LRU maps cleanly (e.g. on `device.lost` or registry reset).
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    clear(options = {}) {
      this._deviceCaches = new WeakMap();
      if (options && options.resetStats) {
        this.resetStats();
      }
    }

    /**
     * Reset cumulative telemetry counters without clearing cached layouts.
     */
    resetStats() {
      this._stats.pipelineLayoutHits = 0;
      this._stats.pipelineLayoutMisses = 0;
      this._stats.pipelineLayoutEvictions = 0;
      this._stats.bglHits = 0;
      this._stats.bglMisses = 0;
      this._stats.limitCheckHits = 0;
      this._stats.limitCheckMisses = 0;
    }

    /**
     * Return a telemetry snapshot (including live `pipelineLayoutCount` when `device` is supplied).
     *
     * @param {GPUDevice} [device]
     */
    getStats(device) {
      const state =
        device && typeof device === 'object' ? this._deviceCaches.get(device) : undefined;
      return {
        maxPipelineLayouts: this._maxPipelineLayouts,
        pipelineLayoutCount: state ? state.pipelineLayouts.size : 0,
        pipelineLayoutHits: this._stats.pipelineLayoutHits,
        pipelineLayoutMisses: this._stats.pipelineLayoutMisses,
        pipelineLayoutEvictions: this._stats.pipelineLayoutEvictions,
        bglHits: this._stats.bglHits,
        bglMisses: this._stats.bglMisses,
        limitCheckHits: this._stats.limitCheckHits,
        limitCheckMisses: this._stats.limitCheckMisses,
      };
    }
  }

  function createReflectedLayoutCache(options) {
    return new ReflectedLayoutCache(options);
  }

  const defaultCache = new ReflectedLayoutCache();

  function getOrCreateCachedPipelineLayout(device, bindGroupLayouts, fallbackLabel) {
    return defaultCache.getOrCreateCachedPipelineLayout(device, bindGroupLayouts, fallbackLabel);
  }

  function getOrCreateCachedBindGroupLayout(device, frozenGroupDesc, createFn, arg0, arg1, arg2) {
    return defaultCache.getOrCreateCachedBindGroupLayout(
      device,
      frozenGroupDesc,
      createFn,
      arg0,
      arg1,
      arg2
    );
  }

  function getCachedLimitCheck(device, frozenDescriptors, checkFn, arg0, arg1, arg2) {
    return defaultCache.getCachedLimitCheck(device, frozenDescriptors, checkFn, arg0, arg1, arg2);
  }

  function clearDevice(device) {
    defaultCache.clearDevice(device);
  }

  function clear(options) {
    defaultCache.clear(options);
  }

  function resetStats() {
    defaultCache.resetStats();
  }

  function getStats(device) {
    return defaultCache.getStats(device);
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_PIPELINE_LAYOUTS,
    FROZEN_OK_LIMIT_RESULT,
    ReflectedLayoutCache,
    createReflectedLayoutCache,
    getOrCreateCachedPipelineLayout,
    getOrCreateCachedBindGroupLayout,
    getCachedLimitCheck,
    clearDevice,
    clear,
    resetStats,
    getStats,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ReflectedLayoutCache = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6ReflectedLayoutCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
