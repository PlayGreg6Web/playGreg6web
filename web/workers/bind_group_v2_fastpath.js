// Cohesive zero-alloc hot-path helpers for Packet ABI v2 bind groups, texture views,
// auto-layout remapping, device limit caching, and dummy resource lifecycle (#2419 / #2380).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupV2Fastpath) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

(function (globalScope) {
  'use strict';

  const U32_SHIFT = 4294967296; // 2^32
  const MAX_SAFE_U64_HI = 0x1fffff; // Math.floor(Number.MAX_SAFE_INTEGER / 2^32)
  const PACKED_VIEW_LO_SHIFT = 8388608; // 2^23
  const FLAT_VIEW_LIST_LIMIT = 8;
  const MAX_VIEWS_PER_TEXTURE_DEFAULT = 64;
  const MAX_FORMAT_IDS = 255;
  const MAX_INTERNED_VIEW_DESCS = 256;
  const DEFAULT_V2_BG_DEDUP_LIMIT = 4096;
  // Adaptive 2-hit ghost admission (#2419): when reuse dips, a 2-way ghost filter admits any
  // bind group immediately on its 2nd occurrence while one-shots never pollute the LRU.
  const DEDUP_WINDOW_STORES = 2048;
  const DEDUP_LOW_REUSE_DIVISOR = 32;
  const DEDUP_GHOST_BITS = 13;
  const DEDUP_MAX_GROWTH = 2;
  const MAX_ENTRY_POOL_PER_LEN = 4;
  const MAX_ENTRY_POOL_LENGTH = 64;

  const VIEW_DIM_CODES = Object.freeze({
    '': 0,
    '1d': 1,
    '2d': 2,
    '2d-array': 3,
    cube: 4,
    'cube-array': 5,
    '3d': 6,
  });

  const VIEW_ASPECT_CODES = Object.freeze({
    '': 0,
    all: 1,
    'stencil-only': 2,
    'depth-only': 3,
  });

  const EMPTY_FROZEN_VIEW_DESC = Object.freeze({});

  // Bounded string -> small integer ID table for WebGPU texture format names (1..255).
  const _formatIdTable = new Map();
  let _nextFormatId = 1;

  function getTextureFormatCode(format) {
    if (!format) return 0;
    const existing = _formatIdTable.get(format);
    if (existing !== undefined) return existing;
    if (_nextFormatId > MAX_FORMAT_IDS) return -1;
    const id = _nextFormatId;
    _nextFormatId += 1;
    _formatIdTable.set(format, id);
    return id;
  }

  // ---- 1. Zero-BigInt u64 offset & size readers ----

  function readU64Offset(view, offset) {
    if (
      !view ||
      typeof view.getUint32 !== 'function' ||
      offset < 0 ||
      offset + 8 > view.byteLength
    ) {
      return 0;
    }
    const lo = view.getUint32(offset, true);
    const hi = view.getUint32(offset + 4, true);
    return hi === 0 ? lo : lo + hi * U32_SHIFT;
  }

  // Matches:
  //   requestedSizeBig === 0xffffffffffffffffn || requestedSizeBig >= BigInt(Number.MAX_SAFE_INTEGER)
  //     ? 0 : Number(requestedSizeBig)
  // without allocating any BigInt objects.
  function readU64SizeClamped(view, offset) {
    if (
      !view ||
      typeof view.getUint32 !== 'function' ||
      offset < 0 ||
      offset + 8 > view.byteLength
    ) {
      return 0;
    }
    const lo = view.getUint32(offset, true);
    const hi = view.getUint32(offset + 4, true);
    if (hi === 0) return lo;
    if (hi > MAX_SAFE_U64_HI || (hi === MAX_SAFE_U64_HI && lo === 0xffffffff)) {
      return 0;
    }
    return lo + hi * U32_SHIFT;
  }

  // ---- 2. Packed integer texture-view cache key & flat per-texture view list ----

  // Packs (format, dim, aspect, baseMip, mipCount, baseLayer, layerCount) into an exact
  // non-negative IEEE-754 integer (<= 51 bits) with zero string allocation.
  // Returns -1 when any field falls outside the fast bit-field ranges so callers can fall back.
  function packTextureViewKey(format, dim, aspect, baseMip, mipCount, baseLayer, layerCount) {
    const fmtId = format ? getTextureFormatCode(format) : 0;
    if (fmtId < 0) return -1;
    const dimCode = dim ? VIEW_DIM_CODES[dim] : 0;
    if (dimCode === undefined) return -1;
    const aspectCode = aspect ? VIEW_ASPECT_CODES[aspect] : 0;
    if (aspectCode === undefined) return -1;
    const bMip = baseMip === undefined || baseMip === null ? 0 : baseMip;
    const mCnt = mipCount === undefined || mipCount === null ? 0 : mipCount;
    const bLay = baseLayer === undefined || baseLayer === null ? 0 : baseLayer;
    const lCnt = layerCount === undefined || layerCount === null ? 0 : layerCount;
    if (
      typeof bMip !== 'number' ||
      typeof mCnt !== 'number' ||
      typeof bLay !== 'number' ||
      typeof lCnt !== 'number' ||
      bMip !== (bMip | 0) ||
      mCnt !== (mCnt | 0) ||
      bLay !== (bLay | 0) ||
      lCnt !== (lCnt | 0) ||
      bMip < 0 ||
      bMip >= 32 ||
      mCnt < 0 ||
      mCnt >= 32 ||
      bLay < 0 ||
      bLay >= 16384 ||
      lCnt < 0 ||
      lCnt >= 16384
    ) {
      return -1;
    }
    const lo = fmtId | (dimCode << 8) | (aspectCode << 11) | (bMip << 13) | (mCnt << 18);
    const hi = bLay | (lCnt << 14);
    return hi * PACKED_VIEW_LO_SHIFT + lo;
  }

  function createTextureViewCacheRecord(defaultView = null) {
    return {
      defaultView,
      flatKeys: null,
      flatViews: null,
      flatLen: 0,
      overflow: null,
    };
  }

  function isTextureViewLive(view) {
    return Boolean(
      view &&
        typeof view === 'object' &&
        view.destroyed !== true &&
        !(view.texture && view.texture.destroyed === true)
    );
  }

  function lookupTextureViewRecord(record, packedKey, fallbackKey) {
    if (!record) return null;
    if (record.overflow != null) {
      const lookupKey = packedKey >= 0 ? packedKey : fallbackKey;
      const cached = record.overflow.get(lookupKey);
      if (!cached) return null;
      if (isTextureViewLive(cached)) {
        if (record.overflow.size > 1) {
          record.overflow.delete(lookupKey);
          record.overflow.set(lookupKey, cached);
        }
        return cached;
      }
      record.overflow.delete(lookupKey);
      return null;
    }
    if (packedKey < 0 || !record.flatLen) return null;
    const keys = record.flatKeys;
    const views = record.flatViews;
    const len = record.flatLen;
    for (let i = 0; i < len; i += 1) {
      if (keys[i] === packedKey) {
        const view = views[i];
        if (isTextureViewLive(view)) {
          return view;
        }
        // Swap-remove destroyed view cleanly in O(1).
        const last = len - 1;
        if (i !== last) {
          keys[i] = keys[last];
          views[i] = views[last];
        }
        keys[last] = -1;
        views[last] = null;
        record.flatLen = last;
        return null;
      }
    }
    return null;
  }

  function storeTextureViewRecord(
    record,
    packedKey,
    fallbackKey,
    view,
    maxViewsPerTexture = MAX_VIEWS_PER_TEXTURE_DEFAULT
  ) {
    if (!record || !isTextureViewLive(view)) return;
    const maxCap =
      typeof maxViewsPerTexture === 'number' &&
      Number.isInteger(maxViewsPerTexture) &&
      maxViewsPerTexture >= 1
        ? maxViewsPerTexture
        : MAX_VIEWS_PER_TEXTURE_DEFAULT;
    if (packedKey >= 0 && record.overflow == null) {
      let keys = record.flatKeys || null;
      let views = record.flatViews || null;
      const len = record.flatLen || 0;
      if (keys === null) {
        keys = new Array(FLAT_VIEW_LIST_LIMIT);
        views = new Array(FLAT_VIEW_LIST_LIMIT);
        record.flatKeys = keys;
        record.flatViews = views;
        record.flatLen = 0;
        record.overflow = null;
      } else {
        for (let i = 0; i < len; i += 1) {
          if (keys[i] === packedKey) {
            views[i] = view;
            return;
          }
        }
      }
      if (len < FLAT_VIEW_LIST_LIMIT) {
        keys[len] = packedKey;
        views[len] = view;
        record.flatLen = len + 1;
        return;
      }
      // Promote flat list to overflow Map once a texture needs > 8 distinct views.
      const overflow = new Map();
      for (let i = 0; i < len; i += 1) {
        const v = views[i];
        if (isTextureViewLive(v)) {
          overflow.set(keys[i], v);
        }
        views[i] = null;
      }
      record.flatKeys = null;
      record.flatViews = null;
      record.flatLen = 0;
      record.overflow = overflow;
    }
    let overflow = record.overflow;
    if (overflow === null) {
      overflow = new Map();
      // Preserve any existing flat entries when forced into overflow by a string fallback key.
      if (record.flatLen > 0 && record.flatKeys && record.flatViews) {
        for (let i = 0; i < record.flatLen; i += 1) {
          const v = record.flatViews[i];
          if (isTextureViewLive(v)) {
            overflow.set(record.flatKeys[i], v);
          }
          record.flatViews[i] = null;
        }
        record.flatKeys = null;
        record.flatViews = null;
        record.flatLen = 0;
      }
      record.overflow = overflow;
    }
    const storeKey = packedKey >= 0 ? packedKey : fallbackKey;
    if (overflow.has(storeKey)) {
      overflow.delete(storeKey);
    } else {
      while (overflow.size >= maxCap) {
        const oldestKey = overflow.keys().next().value;
        if (oldestKey === undefined) break;
        overflow.delete(oldestKey);
      }
    }
    overflow.set(storeKey, view);
  }

  // Bounded intern table so reusable monomorphic scratch view descriptors never alias when
  // retained on bindGroupDescriptors[id].resources[i].viewDesc.
  const _internedViewDescs = new Map();
  const _internedSwizzledDescs = new Map();

  function cloneCleanViewDesc(viewDesc) {
    if (!viewDesc || typeof viewDesc !== 'object') return EMPTY_FROZEN_VIEW_DESC;
    const out = {};
    let hasAny = false;
    if (typeof viewDesc.format === 'string' && viewDesc.format !== 'undefined') {
      out.format = viewDesc.format;
      hasAny = true;
    }
    if (typeof viewDesc.dimension === 'string' && viewDesc.dimension !== 'undefined') {
      out.dimension = viewDesc.dimension;
      hasAny = true;
    }
    if (typeof viewDesc.aspect === 'string' && viewDesc.aspect !== 'undefined') {
      out.aspect = viewDesc.aspect;
      hasAny = true;
    }
    if (typeof viewDesc.baseMipLevel === 'number' && Number.isFinite(viewDesc.baseMipLevel)) {
      out.baseMipLevel = viewDesc.baseMipLevel;
      hasAny = true;
    }
    if (typeof viewDesc.mipLevelCount === 'number' && Number.isFinite(viewDesc.mipLevelCount)) {
      out.mipLevelCount = viewDesc.mipLevelCount;
      hasAny = true;
    }
    if (typeof viewDesc.baseArrayLayer === 'number' && Number.isFinite(viewDesc.baseArrayLayer)) {
      out.baseArrayLayer = viewDesc.baseArrayLayer;
      hasAny = true;
    }
    if (typeof viewDesc.arrayLayerCount === 'number' && Number.isFinite(viewDesc.arrayLayerCount)) {
      out.arrayLayerCount = viewDesc.arrayLayerCount;
      hasAny = true;
    }
    if (typeof viewDesc.swizzle === 'string' && viewDesc.swizzle !== '' && viewDesc.swizzle !== 'rgba') {
      out.swizzle = viewDesc.swizzle;
      hasAny = true;
    }
    return hasAny ? Object.freeze(out) : EMPTY_FROZEN_VIEW_DESC;
  }

  function internTextureViewDesc(viewDesc) {
    if (!viewDesc || typeof viewDesc !== 'object') return EMPTY_FROZEN_VIEW_DESC;
    const swz = typeof viewDesc.swizzle === 'string' && viewDesc.swizzle !== '' && viewDesc.swizzle !== 'rgba' ? viewDesc.swizzle : '';
    const fmt = typeof viewDesc.format === 'string' && viewDesc.format !== 'undefined' ? viewDesc.format : '';
    const dim = typeof viewDesc.dimension === 'string' && viewDesc.dimension !== 'undefined' ? viewDesc.dimension : '';
    const asp = typeof viewDesc.aspect === 'string' && viewDesc.aspect !== 'undefined' ? viewDesc.aspect : '';
    const hasBMip = typeof viewDesc.baseMipLevel === 'number' && Number.isFinite(viewDesc.baseMipLevel);
    const hasMCnt = typeof viewDesc.mipLevelCount === 'number' && Number.isFinite(viewDesc.mipLevelCount);
    const hasBLay = typeof viewDesc.baseArrayLayer === 'number' && Number.isFinite(viewDesc.baseArrayLayer);
    const hasLCnt = typeof viewDesc.arrayLayerCount === 'number' && Number.isFinite(viewDesc.arrayLayerCount);
    if (!fmt && !dim && !asp && !hasBMip && !hasMCnt && !hasBLay && !hasLCnt && !swz) {
      return EMPTY_FROZEN_VIEW_DESC;
    }
    const packed = packTextureViewKey(
      fmt, dim, asp,
      hasBMip ? viewDesc.baseMipLevel : 0, hasMCnt ? viewDesc.mipLevelCount : 0,
      hasBLay ? viewDesc.baseArrayLayer : 0, hasLCnt ? viewDesc.arrayLayerCount : 0
    );
    // Distinguish explicit 0 vs omitted numeric fields via a 4-bit presence mask so interned
    // descriptors stay 100% lossless and bijective (never colliding between presenceMask=0 and !=0).
    const presenceMask =
      (hasBMip ? 1 : 0) | (hasMCnt ? 2 : 0) | (hasBLay ? 4 : 0) | (hasLCnt ? 8 : 0);
    if (packed >= 0 && packed < 562949953421312) {
      const key = packed * 16 + presenceMask;
      let cache = swz ? _internedSwizzledDescs.get(swz) : _internedViewDescs;
      const hit = cache ? cache.get(key) : undefined;
      if (hit !== undefined) return hit;
      const frozen = cloneCleanViewDesc(viewDesc);
      if (!cache) {
        if (_internedSwizzledDescs.size >= 64) _internedSwizzledDescs.delete(_internedSwizzledDescs.keys().next().value);
        cache = new Map();
        _internedSwizzledDescs.set(swz, cache);
      } else if (cache.size >= MAX_INTERNED_VIEW_DESCS) {
        cache.delete(cache.keys().next().value);
      }
      cache.set(key, frozen);
      return frozen;
    }
    return cloneCleanViewDesc(viewDesc);
  }

  // ---- 3. Monomorphic descEntry factory, scratch entries pool & 2-level integer remap cache ----

  // Single monomorphic V8 hidden class for every descriptorResources entry stored in
  // handler.bindGroupDescriptors. All optional properties initialize to `undefined` in a fixed
  // order to avoid megamorphic property accesses across remapPickResourceForBinding and PresentX.
  function createBindGroupDescEntry(binding, kind, resource, isDummy) {
    return {
      binding,
      kind,
      resource,
      isDummy,
      bufferUsage: undefined,
      textureUsage: undefined,
      textureFormat: undefined,
      viewDimension: undefined,
      textureDimension: undefined,
      depthOrArrayLayers: undefined,
      multisampled: undefined,
      planeTextureId: undefined,
      viewDesc: undefined,
      samplerId: undefined,
      comparison: undefined,
      bufferId: undefined,
      bufferSize: undefined,
      hasDynamicOffset: undefined,
      dynamicOffsetIndex: undefined,
      textureObj: undefined,
      bufferObj: undefined,
      boundResource: undefined,
      entryUsedDummy: undefined,
      isTwinView: undefined,
      twinSampleType: undefined,
      twinFormat: undefined,
    };
  }

  class BindGroupEntryPool {
    constructor(maxPerLength = MAX_ENTRY_POOL_PER_LEN) {
      this._maxPerLength =
        Number.isInteger(maxPerLength) && maxPerLength > 0 ? maxPerLength : MAX_ENTRY_POOL_PER_LEN;
      this._byLength = new Map();
    }

    acquire(length) {
      const len = length > 0 ? length : 0;
      if (len <= MAX_ENTRY_POOL_LENGTH) {
        const bucket = this._byLength.get(len);
        if (bucket && bucket.length > 0) {
          return bucket.pop();
        }
      }
      const entries = new Array(len);
      for (let i = 0; i < len; i += 1) {
        entries[i] = { binding: 0, resource: null };
      }
      return {
        entries,
        desc: { layout: null, entries },
      };
    }

    // Recycles the pooled batch back unless a mock WebGPU implementation retained `desc` or
    // `desc.entries` by reference on the returned object (real WebIDL GPUBindGroup never exposes `.desc`).
    release(batch, createdBindGroup) {
      if (!batch || !batch.entries) return false;
      const entries = batch.entries;
      const len = entries.length;
      if (len > MAX_ENTRY_POOL_LENGTH) return false;
      if (
        createdBindGroup &&
        typeof createdBindGroup === 'object' &&
        createdBindGroup.desc &&
        (createdBindGroup.desc === batch.desc || createdBindGroup.desc.entries === entries)
      ) {
        return false;
      }
      batch.desc.layout = null;
      if (batch.desc.label !== undefined) {
        batch.desc.label = undefined;
      }
      for (let i = 0; i < len; i += 1) {
        entries[i].binding = 0;
        entries[i].resource = null;
      }
      let bucket = this._byLength.get(len);
      if (!bucket) {
        bucket = [];
        this._byLength.set(len, bucket);
      }
      if (bucket.length >= this._maxPerLength) {
        return false;
      }
      bucket.push(batch);
      return true;
    }

    clear() {
      this._byLength.clear();
    }

    onDeviceLost() {
      this.clear();
    }

    destroy() {
      this.clear();
    }
  }

  function resolveSiblingMod(key, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[key]) return globalThis[key];
    if (globalScope && globalScope[key]) return globalScope[key];
    if (typeof importScripts === 'function') {
      try { importScripts(relPath); } catch (_) {}
      if (typeof globalThis !== 'undefined' && globalThis[key]) return globalThis[key];
      if (globalScope && globalScope[key]) return globalScope[key];
    }
    if (typeof require === 'function') {
      try { return require(relPath); } catch (_) {}
    }
    return null;
  }

  const _remapFastIndexMod = resolveSiblingMod('PlayGta6BindGroupRemapFastIndex', './bind_group_remap_fast_index.js');
  const _rawDedupMod = resolveSiblingMod('PlayGta6BindGroupV2RawDedup', './bind_group_v2_raw_dedup.js');

  // Delegated to bind_group_remap_fast_index.js (groups 0-3 + dynamic offsets);
  // minimal fallback preserved only for bare VM sandboxes without importScripts/require.
  const RemapFastIndex =
    _remapFastIndexMod && typeof _remapFastIndexMod.RemapFastIndex === 'function'
      ? _remapFastIndexMod.RemapFastIndex
      : class FallbackRemapFastIndex {
          constructor() { this.render = new Map(); this.compute = new Map(); }
          get(isCompute, pipelineId, bindGroupId) {
            const inner = (isCompute ? this.compute : this.render).get(pipelineId);
            return inner !== undefined ? inner.get(bindGroupId) : undefined;
          }
          set(isCompute, pipelineId, bindGroupId, value, cacheKey) {
            const outer = isCompute ? this.compute : this.render;
            let inner = outer.get(pipelineId);
            if (inner === undefined) outer.set(pipelineId, (inner = new Map()));
            inner.set(bindGroupId, { value, cacheKey, ref: false });
          }
          delete(isCompute, pipelineId, bindGroupId) {
            const outer = isCompute ? this.compute : this.render;
            const inner = outer.get(pipelineId);
            if (inner === undefined) return false;
            const removed = inner.delete(bindGroupId);
            if (inner.size === 0) outer.delete(pipelineId);
            return removed;
          }
          deletePipeline(isCompute, pipelineId) { return (isCompute ? this.compute : this.render).delete(pipelineId); }
          deleteByCacheKey() { return false; }
          clear() { this.render.clear(); this.compute.clear(); }
          onDeviceLost() { this.clear(); }
          destroy() { this.clear(); }
        };

  // ---- 4. Cached device alignment & binding-size limits per device generation ----

  function createDeviceBufferLimitsCache() {
    return {
      device: null,
      deviceGeneration: -1,
      limitsRef: null,
      minUniformAlign: 256,
      minStorageAlign: 256,
      explicitUniformAlign: 0,
      explicitStorageAlign: 0,
      maxUniformBindingSize: 65536,
      maxStorageBindingSize: 134217728,
    };
  }

  function readPositiveLimit(limits, key, fallback) {
    const val = limits && limits[key];
    return typeof val === 'number' && Number.isFinite(val) && val > 0 ? Math.floor(val) : fallback;
  }

  function getCachedDeviceBufferLimits(
    handler,
    defaultMinUniform = 256,
    defaultMinStorage = 256,
    defaultMaxUniform = 65536,
    defaultMaxStorage = 134217728
  ) {
    let cache = handler._deviceBufferLimitsCache;
    if (!cache) {
      cache = createDeviceBufferLimitsCache();
      handler._deviceBufferLimitsCache = cache;
    }
    const device = handler.device || null;
    const gen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    const limits = device && device.limits ? device.limits : null;
    if (cache.device === device && cache.deviceGeneration === gen && cache.limitsRef === limits) {
      return cache;
    }
    cache.device = device;
    cache.deviceGeneration = gen;
    cache.limitsRef = limits;
    cache.minUniformAlign = readPositiveLimit(limits, 'minUniformBufferOffsetAlignment', defaultMinUniform);
    cache.minStorageAlign = readPositiveLimit(limits, 'minStorageBufferOffsetAlignment', defaultMinStorage);
    const rawExpUni = limits && limits.minUniformBufferOffsetAlignment;
    cache.explicitUniformAlign =
      typeof rawExpUni === 'number' && Number.isFinite(rawExpUni) && rawExpUni > 1
        ? Math.floor(rawExpUni)
        : 0;
    const rawExpSto = limits && limits.minStorageBufferOffsetAlignment;
    cache.explicitStorageAlign =
      typeof rawExpSto === 'number' && Number.isFinite(rawExpSto) && rawExpSto > 1
        ? Math.floor(rawExpSto)
        : 0;
    cache.maxUniformBindingSize = readPositiveLimit(
      limits,
      'maxUniformBufferBindingSize',
      defaultMaxUniform
    );
    cache.maxStorageBindingSize = readPositiveLimit(
      limits,
      'maxStorageBufferBindingSize',
      defaultMaxStorage
    );
    return cache;
  }

  // ---- 5. Bounded LRU v2 bind-group dedup cache ----

  function dedupHashMixInt32(h, v) {
    return Math.imul((h ^ (v | 0)) | 0, 0x01000193) | 0;
  }

  function dedupHashMixNum(h, n) {
    if (n === 0) return dedupHashMixInt32(h, 0);
    const lo = n | 0;
    if (lo === n) return dedupHashMixInt32(h, lo);
    const hi = Math.floor(n / U32_SHIFT) | 0;
    return dedupHashMixInt32(dedupHashMixInt32(h, lo), hi);
  }

  const DEDUP_POOL_MAX_COUNT = 32;
  const DEDUP_POOL_MAX_PER_BUCKET = 64;
  const DEDUP_REC_POOL_MAX = 128;

  const newKeyIndex = () => (_rawDedupMod && _rawDedupMod.ObjectKeyIndex ? new _rawDedupMod.ObjectKeyIndex() : new WeakMap());

  class BindGroupV2DedupCache {
    constructor(maxEntries = DEFAULT_V2_BG_DEDUP_LIMIT) {
      this.maxEntries = Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : DEFAULT_V2_BG_DEDUP_LIMIT;
      this._entries = new Map(); // key -> rec
      this._order = _rawDedupMod && _rawDedupMod.InsertionOrderQueue ? new _rawDedupMod.InsertionOrderQueue() : null;
      this._hashBuckets = new Map(); // int32 hash -> Array<rec> (O(1) zero-alloc lookup)
      this._byResourceId = new Map(); // resourceId -> key | Set<key>
      this._keyByBindGroup = newKeyIndex(); // GPUBindGroup -> key (O(1) budget eviction)
      this._localObjIds = new WeakMap();
      this._nextLocalObjId = 1;
      this._nextAutoKey = 1;
      this._destroyed = false;
      this.hits = 0; this.misses = 0; this.evictions = 0;
      this.lookups = 0; this.admitSkips = 0; this.ghostHits = 0;
      this._baseMaxEntries = this.maxEntries;
      this._admitShift = 0;
      this._ghostFilter = _rawDedupMod && typeof _rawDedupMod.TwoHitGhostFilter === 'function'
        ? new _rawDedupMod.TwoHitGhostFilter(1 << (DEDUP_GHOST_BITS - 1)) : null;
      this._ghost = this._ghostFilter ? null : new Int32Array(1 << DEDUP_GHOST_BITS);
      this._rawIndex = null;
      this._wLookups = 0; this._wHits = 0; this._wStores = 0; this._wGhost = 0;
      // Reusable single-use miss-hash cache for lookupParallel -> storeParallel (#2419).
      this._lm = { hash: null, layout: null, b: null, r: null, n: 0, dev: null, gen: -1, fn: null, b0: 0, r0: null, rL: null };
      // Bounded object/array recycle pools for steady-state zero-alloc storeParallel (#2419).
      this._recPool = [];
      this._bArrPools = new Array(DEDUP_POOL_MAX_COUNT + 1);
      this._resArrPools = new Array(DEDUP_POOL_MAX_COUNT + 1);
      this._f64Pools = new Array(DEDUP_POOL_MAX_COUNT + 1);
      this._idArrPool = [];
      this._resIdSetPool = [];
    }

    getStats() {
      return {
        size: this._entries.size, maxEntries: this.maxEntries, lookups: this.lookups,
        hits: this.hits, misses: this.misses, evictions: this.evictions,
        admitSkips: this.admitSkips, ghostHits: this.ghostHits, sampledAdmission: this._admitShift > 0,
      };
    }

    _recordGhost(hash) {
      if (this._ghostFilter) this._ghostFilter.record(hash);
      else if (this._ghost) this._ghost[hash & ((1 << DEDUP_GHOST_BITS) - 1)] = hash || 1;
    }

    // 2-hit ghost admission: under low reuse, 1st miss records in ghost filter (skipping LRU
    // insertion), and 2nd occurrence admits immediately without random 1-in-8 delay.
    _admit(hash) {
      const ghost = this._ghostFilter
        ? this._ghostFilter.check(hash)
        : Boolean(this._ghost && this._ghost[hash & ((1 << DEDUP_GHOST_BITS) - 1)] === (hash || 1));
      if (ghost) { this.ghostHits += 1; this._wGhost += 1; }
      this._wStores += 1;
      if (this._wStores >= DEDUP_WINDOW_STORES) this._adaptAdmission();
      if (this._admitShift === 0 || ghost) return true;
      this._recordGhost(hash);
      this.admitSkips += 1;
      return false;
    }

    _adaptAdmission() {
      const reused = this._wHits + this._wGhost;
      const grow = this._wGhost * 4 > this._wStores && this._wStores * 8 >= DEDUP_WINDOW_STORES;
      if (grow && this.maxEntries < this._baseMaxEntries * DEDUP_MAX_GROWTH) this.maxEntries *= 2;
      this._admitShift = reused * DEDUP_LOW_REUSE_DIVISOR < this._wLookups + this._wStores ? 1 : 0;
      this._wLookups = 0; this._wHits = 0; this._wStores = 0; this._wGhost = 0;
    }

    hasBindGroup(bg) {
      if (!bg || typeof bg !== 'object') return false;
      const key = this._keyByBindGroup.get(bg);
      return key !== undefined && this._entries.has(key);
    }

    touchRawHit(bg, device, deviceGen, layout) {
      if (this._destroyed || !bg || typeof bg !== 'object') return false;
      const key = this._keyByBindGroup.get(bg);
      if (key === undefined) return false;
      const rec = this._entries.get(key);
      if (!rec || rec.bindGroup !== bg || rec.device !== device || rec.deviceGen !== deviceGen || rec.layout !== layout || !this._isRecResourcesLive(rec)) {
        if (rec) this._deleteEntry(key, rec, -1);
        return false;
      }
      this.lookups += 1;
      if (++this._wLookups >= DEDUP_WINDOW_STORES) this._adaptAdmission();
      rec.ref = true;
      this.hits += 1;
      this._wHits += 1;
      return true;
    }

    get size() {
      return this._entries.size;
    }

    _objId(obj, gpuObjectIdFn) {
      if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
      if (typeof gpuObjectIdFn === 'function') {
        return gpuObjectIdFn(obj) | 0;
      }
      let id = this._localObjIds.get(obj);
      if (id === undefined) {
        id = this._nextLocalObjId;
        this._nextLocalObjId += 1;
        this._localObjIds.set(obj, id);
      }
      return id;
    }

    _computeHashParallel(layout, bindings, entryResources, count, gpuObjectIdFn) {
      if (!layout || typeof layout !== 'object' || layout.destroyed === true || count <= 0) {
        return null;
      }
      const layoutId = this._objId(layout, gpuObjectIdFn);
      if (!layoutId) return null;
      let h = -2128831035 | 0;
      h = dedupHashMixInt32(h, layoutId);
      h = dedupHashMixInt32(h, count);
      for (let i = 0; i < count; i += 1) {
        const r = entryResources[i];
        if (!r || typeof r !== 'object') return null;
        h = dedupHashMixInt32(h, bindings[i] | 0);
        if (r.buffer) {
          if (r.buffer.destroyed === true) return null;
          const bId = this._objId(r.buffer, gpuObjectIdFn);
          if (!bId) return null;
          const off = r.offset === undefined ? 0 : r.offset;
          const sz = r.size === undefined ? -1 : r.size;
          if (
            typeof off !== 'number' ||
            !Number.isFinite(off) ||
            off < 0 ||
            (sz !== -1 && (typeof sz !== 'number' || !Number.isFinite(sz) || sz < 0))
          ) {
            return null;
          }
          h = dedupHashMixInt32(h, 1);
          h = dedupHashMixInt32(h, bId);
          h = dedupHashMixNum(h, off);
          h = dedupHashMixNum(h, sz);
        } else {
          if (r.destroyed === true || (r.texture && r.texture.destroyed === true)) return null;
          const oId = this._objId(r, gpuObjectIdFn);
          if (!oId) return null;
          h = dedupHashMixInt32(h, 2);
          h = dedupHashMixInt32(h, oId);
        }
      }
      return h;
    }

    _computeHashEntries(layout, entries, gpuObjectIdFn) {
      if (
        !layout ||
        typeof layout !== 'object' ||
        layout.destroyed === true ||
        !Array.isArray(entries) ||
        entries.length === 0
      ) {
        return null;
      }
      const layoutId = this._objId(layout, gpuObjectIdFn);
      if (!layoutId) return null;
      const count = entries.length;
      let h = -2128831035 | 0;
      h = dedupHashMixInt32(h, layoutId);
      h = dedupHashMixInt32(h, count);
      for (let i = 0; i < count; i += 1) {
        const e = entries[i];
        if (!e || !e.resource || typeof e.resource !== 'object') return null;
        const r = e.resource;
        h = dedupHashMixInt32(h, e.binding | 0);
        if (r.buffer) {
          if (r.buffer.destroyed === true) return null;
          const bId = this._objId(r.buffer, gpuObjectIdFn);
          if (!bId) return null;
          const off = r.offset === undefined ? 0 : r.offset;
          const sz = r.size === undefined ? -1 : r.size;
          if (
            typeof off !== 'number' ||
            !Number.isFinite(off) ||
            off < 0 ||
            (sz !== -1 && (typeof sz !== 'number' || !Number.isFinite(sz) || sz < 0))
          ) {
            return null;
          }
          h = dedupHashMixInt32(h, 1);
          h = dedupHashMixInt32(h, bId);
          h = dedupHashMixNum(h, off);
          h = dedupHashMixNum(h, sz);
        } else {
          if (r.destroyed === true || (r.texture && r.texture.destroyed === true)) return null;
          const oId = this._objId(r, gpuObjectIdFn);
          if (!oId) return null;
          h = dedupHashMixInt32(h, 2);
          h = dedupHashMixInt32(h, oId);
        }
      }
      return h;
    }

    _isRecResourcesLive(rec) {
      if (
        !rec ||
        !rec.bindGroup ||
        rec.bindGroup.destroyed === true ||
        !rec.layout ||
        rec.layout.destroyed === true
      ) {
        return false;
      }
      const resList = rec.resources;
      const cnt = rec.entryCount;
      for (let i = 0; i < cnt; i += 1) {
        const obj = resList[i];
        if (!obj || obj.destroyed === true || (obj.texture && obj.texture.destroyed === true)) {
          return false;
        }
      }
      const extraList = rec.extraResources;
      if (extraList !== null) {
        for (let i = 0; i < extraList.length; i += 1) {
          const obj = extraList[i];
          if (!obj || obj.destroyed === true || (obj.texture && obj.texture.destroyed === true)) {
            return false;
          }
        }
      }
      return true;
    }

    _matchesParallel(rec, layout, bindings, entryResources, count) {
      if (rec.layout !== layout || rec.entryCount !== count || !rec.bindings) return false;
      const rb = rec.bindings;
      const rr = rec.resources;
      const ro = rec.bufOffs;
      const rs = rec.bufSizes;
      for (let i = 0; i < count; i += 1) {
        if (rb[i] !== (bindings[i] | 0)) return false;
        const r = entryResources[i];
        if (r.buffer) {
          if (rr[i] !== r.buffer || ro === null) return false;
          const off = r.offset === undefined ? 0 : r.offset;
          const sz = r.size === undefined ? -1 : r.size;
          if (ro[i] !== off || rs[i] !== sz) return false;
        } else {
          if (rr[i] !== r) return false;
          if (ro !== null && ro[i] !== -1) return false;
        }
      }
      return true;
    }

    _matchesEntries(rec, layout, entries) {
      const count = entries.length;
      if (rec.layout !== layout || rec.entryCount !== count || !rec.bindings) return false;
      const rb = rec.bindings;
      const rr = rec.resources;
      const ro = rec.bufOffs;
      const rs = rec.bufSizes;
      for (let i = 0; i < count; i += 1) {
        const e = entries[i];
        if (rb[i] !== (e.binding | 0)) return false;
        const r = e.resource;
        if (r.buffer) {
          if (rr[i] !== r.buffer || ro === null) return false;
          const off = r.offset === undefined ? 0 : r.offset;
          const sz = r.size === undefined ? -1 : r.size;
          if (ro[i] !== off || rs[i] !== sz) return false;
        } else {
          if (rr[i] !== r) return false;
          if (ro !== null && ro[i] !== -1) return false;
        }
      }
      return true;
    }

    _clearLastMiss() {
      const m = this._lm;
      m.hash = null; m.layout = null; m.b = null; m.r = null;
      m.n = 0; m.dev = null; m.gen = -1; m.fn = null; m.r0 = null; m.rL = null;
    }

    _popPool(pools, count) {
      if (count <= DEDUP_POOL_MAX_COUNT) {
        const pool = pools[count];
        if (pool && pool.length > 0) return pool.pop();
      }
      return null;
    }

    _pushPool(pools, count, arr, cap) {
      let p = pools[count];
      if (!p) pools[count] = p = [];
      if (p.length < cap) p.push(arr);
    }

    // Zero-alloc O(1) lookup from parallel (bindings, entryResources, count) arrays.
    lookupParallel(layout, bindings, entryResources, count, device, deviceGen, gpuObjectIdFn) {
      const lm = this._lm;
      lm.layout = null;
      if (this._destroyed || this._entries.size === 0 || count <= 0) return null;
      const hash = this._computeHashParallel(layout, bindings, entryResources, count, gpuObjectIdFn);
      if (hash === null) return null;
      this.lookups += 1;
      if (++this._wLookups >= DEDUP_WINDOW_STORES) this._adaptAdmission();
      const bucket = this._hashBuckets.get(hash);
      if (bucket) {
        for (let i = 0; i < bucket.length; i += 1) {
          const rec = bucket[i];
          if (
            rec.device === device &&
            rec.deviceGen === deviceGen &&
            this._matchesParallel(rec, layout, bindings, entryResources, count)
          ) {
            if (!this._isRecResourcesLive(rec)) {
              this._deleteEntry(rec.key, rec, -1);
              return null;
            }
            rec.ref = true;
            this.hits += 1;
            this._wHits += 1;
            return rec.bindGroup;
          }
        }
      }
      lm.hash = hash; lm.layout = layout; lm.b = bindings; lm.r = entryResources;
      lm.n = count; lm.dev = device; lm.gen = deviceGen; lm.fn = gpuObjectIdFn || null;
      lm.b0 = bindings[0] | 0; lm.r0 = entryResources[0]; lm.rL = entryResources[count - 1];
      return null;
    }

    // Zero-alloc O(1) lookup from an entries array `[{ binding, resource }, ...]`.
    lookup(layout, entries, device, deviceGen, gpuObjectIdFn) {
      this._lm.layout = null;
      if (this._destroyed || this._entries.size === 0 || !Array.isArray(entries) || entries.length === 0) return null;
      const hash = this._computeHashEntries(layout, entries, gpuObjectIdFn);
      if (hash === null) return null;
      this.lookups += 1;
      if (++this._wLookups >= DEDUP_WINDOW_STORES) this._adaptAdmission();
      const bucket = this._hashBuckets.get(hash);
      if (!bucket) return null;
      for (let i = 0; i < bucket.length; i += 1) {
        const rec = bucket[i];
        if (rec.device === device && rec.deviceGen === deviceGen && this._matchesEntries(rec, layout, entries)) {
          if (!this._isRecResourcesLive(rec)) {
            this._deleteEntry(rec.key, rec, -1);
            return null;
          }
          rec.ref = true;
          this.hits += 1;
          this._wHits += 1;
          return rec.bindGroup;
        }
      }
      return null;
    }

    // Store bindGroup using parallel (bindings, entryResources, count) with zero string key allocation.
    storeParallel(
      layout, bindings, entryResources, count, bindGroup, device, deviceGen,
      resourceIds, extraResources = null, gpuObjectIdFn = null, precomputedHash = null
    ) {
      const lm = this._lm;
      const savedMissHash =
        precomputedHash === null &&
        lm.layout === layout && lm.b === bindings && lm.r === entryResources &&
        lm.n === count && lm.dev === device && lm.gen === deviceGen &&
        lm.fn === (gpuObjectIdFn || null) && count > 0 &&
        (bindings[0] | 0) === lm.b0 && entryResources[0] === lm.r0 &&
        entryResources[count - 1] === lm.rL
          ? lm.hash
          : null;
      this._clearLastMiss();
      if (
        this._destroyed || !bindGroup || typeof bindGroup !== 'object' ||
        !layout || typeof layout !== 'object' || layout.destroyed === true || count <= 0
      ) {
        return;
      }
      const hash = precomputedHash !== null
        ? precomputedHash
        : savedMissHash !== null
          ? savedMissHash
          : this._computeHashParallel(layout, bindings, entryResources, count, gpuObjectIdFn);
      if (hash === null || !this._admit(hash)) return;
      const existingBucket = this._hashBuckets.get(hash);
      if (existingBucket) {
        for (let i = 0; i < existingBucket.length; i += 1) {
          const prev = existingBucket[i];
          if (
            prev.device === device && prev.deviceGen === deviceGen &&
            this._matchesParallel(prev, layout, bindings, entryResources, count)
          ) {
            this._deleteEntry(prev.key, prev, -1);
            break;
          }
        }
      }
      const key = this._nextAutoKey;
      this._nextAutoKey += 1;
      const bArr = this._popPool(this._bArrPools, count) || new Int32Array(count);
      const resources = this._popPool(this._resArrPools, count) || new Array(count);
      let bufOffs = null;
      let bufSizes = null;
      for (let i = 0; i < count; i += 1) {
        bArr[i] = bindings[i] | 0;
        const r = entryResources[i];
        if (r && r.buffer) {
          if (bufOffs === null) {
            bufOffs = this._popPool(this._f64Pools, count) || new Float64Array(count);
            bufSizes = this._popPool(this._f64Pools, count) || new Float64Array(count);
            for (let j = 0; j < i; j += 1) { bufOffs[j] = -1; bufSizes[j] = -1; }
          }
          resources[i] = r.buffer;
          bufOffs[i] = r.offset === undefined ? 0 : r.offset;
          bufSizes[i] = r.size === undefined ? -1 : r.size;
        } else {
          resources[i] = r;
          if (bufOffs !== null) { bufOffs[i] = -1; bufSizes[i] = -1; }
        }
      }
      this._insertRecord(
        key, hash, bindGroup, device, deviceGen, layout, count,
        bArr, resources, bufOffs, bufSizes, resourceIds, extraResources
      );
    }

    buildKey(layoutObjId, entries, gpuObjectIdFn) {
      if (!layoutObjId || !Array.isArray(entries) || entries.length === 0) return null;
      let key = `l${layoutObjId}`;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || !e.resource || typeof e.resource !== 'object') return null;
        const r = e.resource;
        if (r.buffer) {
          if (r.buffer.destroyed === true) return null;
          const bId = gpuObjectIdFn(r.buffer);
          if (!bId) return null;
          const off = r.offset === undefined ? 0 : r.offset;
          const sz = r.size === undefined ? -1 : r.size;
          if (
            typeof off !== 'number' ||
            !Number.isFinite(off) ||
            off < 0 ||
            (sz !== -1 && (typeof sz !== 'number' || !Number.isFinite(sz) || sz < 0))
          ) {
            return null;
          }
          key += `|${e.binding}:b${bId}:${off}:${sz}`;
        } else {
          if (r.destroyed === true || (r.texture && r.texture.destroyed === true)) return null;
          const oId = gpuObjectIdFn(r);
          if (!oId) return null;
          key += `|${e.binding}:o${oId}`;
        }
      }
      return key;
    }

    get(key, device, deviceGen, layout) {
      if (this._destroyed || !key) return null;
      const rec = this._entries.get(key);
      if (!rec) return null;
      if (
        rec.device !== device ||
        rec.deviceGen !== deviceGen ||
        rec.layout !== layout ||
        !this._isRecResourcesLive(rec)
      ) {
        this._deleteEntry(key, rec, -1);
        return null;
      }
      rec.ref = true;
      this.hits += 1;
      this._wHits += 1;
      return rec.bindGroup;
    }

    set(key, bindGroup, device, deviceGen, layout, entries, resourceIds, extraResources = null) {
      this._lm.layout = null;
      if (this._destroyed || !key || !bindGroup || typeof bindGroup !== 'object') return;
      const prev = this._entries.get(key);
      if (prev) this._deleteEntry(key, prev, -1);
      const count = Array.isArray(entries) ? entries.length : 0;
      const bArr = this._popPool(this._bArrPools, count) || new Int32Array(count);
      const resources = this._popPool(this._resArrPools, count) || new Array(count);
      let bufOffs = null;
      let bufSizes = null;
      for (let i = 0; i < count; i += 1) {
        bArr[i] = entries[i].binding | 0;
        const r = entries[i].resource;
        if (r && r.buffer) {
          if (bufOffs === null) {
            bufOffs = this._popPool(this._f64Pools, count) || new Float64Array(count);
            bufSizes = this._popPool(this._f64Pools, count) || new Float64Array(count);
            for (let j = 0; j < i; j += 1) { bufOffs[j] = -1; bufSizes[j] = -1; }
          }
          resources[i] = r.buffer;
          bufOffs[i] = r.offset === undefined ? 0 : r.offset;
          bufSizes[i] = r.size === undefined ? -1 : r.size;
        } else {
          resources[i] = r;
          if (bufOffs !== null) { bufOffs[i] = -1; bufSizes[i] = -1; }
        }
      }
      const hash = this._computeHashEntries(layout, entries, null);
      this._insertRecord(
        key, hash, bindGroup, device, deviceGen, layout, count,
        bArr, resources, bufOffs, bufSizes, resourceIds, extraResources
      );
    }

    _insertRecord(
      key, hash, bindGroup, device, deviceGen, layout, entryCount,
      bindings, resources, bufOffs, bufSizes, resourceIds, extraResources
    ) {
      if (this._entries.size >= this.maxEntries) {
        // Insertion-order queue, not a Map front scan (deleted Map slots make that O(deleted)).
        const order = this._order;
        let requeues = 0;
        const maxRequeues = this._entries.size;
        while (this._entries.size >= this.maxEntries) {
          const oldestRec = order ? order.takeOldest(this._entries) : this._entries.values().next().value || null;
          if (oldestRec === null) break;
          if (oldestRec.ref === true && requeues < maxRequeues) {
            oldestRec.ref = false;
            if (order) order.push(oldestRec, this._entries);
            else { this._entries.delete(oldestRec.key); this._entries.set(oldestRec.key, oldestRec); }
            requeues += 1;
            continue;
          }
          if (oldestRec.hash !== null) this._recordGhost(oldestRec.hash);
          this._deleteEntry(oldestRec.key, oldestRec, -1);
          this.evictions += 1;
        }
      }
      let trackedIds = null;
      if (Array.isArray(resourceIds) && resourceIds.length > 0) {
        trackedIds = this._idArrPool.length > 0 ? this._idArrPool.pop() : [];
        for (let i = 0; i < resourceIds.length; i += 1) {
          const rid = resourceIds[i];
          if (trackedIds.indexOf(rid) === -1) trackedIds.push(rid);
        }
      }
      let trackedExtras = null;
      if (Array.isArray(extraResources) && extraResources.length > 0) {
        trackedExtras = this._idArrPool.length > 0 ? this._idArrPool.pop() : [];
        for (let i = 0; i < extraResources.length; i += 1) {
          const obj = extraResources[i];
          if (obj && typeof obj === 'object' && trackedExtras.indexOf(obj) === -1) {
            trackedExtras.push(obj);
          }
        }
        if (trackedExtras.length === 0) {
          if (this._idArrPool.length < DEDUP_REC_POOL_MAX) this._idArrPool.push(trackedExtras);
          trackedExtras = null;
        }
      }
      let rec;
      if (this._recPool.length > 0) {
        rec = this._recPool.pop();
        rec.key = key; rec.hash = hash; rec.bindGroup = bindGroup;
        rec.device = device; rec.deviceGen = deviceGen; rec.layout = layout;
        rec.entryCount = entryCount; rec.bindings = bindings; rec.resources = resources;
        rec.bufOffs = bufOffs; rec.bufSizes = bufSizes;
        rec.extraResources = trackedExtras; rec.resourceIds = trackedIds; rec.ref = false;
      } else {
        rec = {
          key, hash, bindGroup, device, deviceGen, layout, entryCount,
          bindings, resources, bufOffs, bufSizes,
          extraResources: trackedExtras, resourceIds: trackedIds, ref: false, fifoSeq: 0,
        };
      }
      this._entries.set(key, rec);
      if (this._order) this._order.push(rec, this._entries);
      if (hash !== null) {
        let bucket = this._hashBuckets.get(hash);
        if (!bucket) {
          this._hashBuckets.set(hash, [rec]);
        } else {
          bucket.push(rec);
        }
      }
      this._keyByBindGroup.set(bindGroup, key);
      if (trackedIds) {
        for (let i = 0; i < trackedIds.length; i += 1) {
          const rid = trackedIds[i];
          const existing = this._byResourceId.get(rid);
          if (existing === undefined) {
            this._byResourceId.set(rid, key);
          } else if (typeof existing !== 'object') {
            if (existing !== key) {
              const set = this._resIdSetPool.length > 0 ? this._resIdSetPool.pop() : new Set();
              set.add(existing);
              set.add(key);
              this._byResourceId.set(rid, set);
            }
          } else {
            existing.add(key);
          }
        }
      }
      this.misses += 1;
    }

    invalidateResource(resourceId) {
      this._lm.layout = null;
      if (this._byResourceId.size === 0) return 0;
      const entry = this._byResourceId.get(resourceId);
      if (entry === undefined) return 0;
      this._byResourceId.delete(resourceId);
      if (typeof entry !== 'object') {
        const rec = this._entries.get(entry);
        if (rec) {
          this._deleteEntry(entry, rec, resourceId);
          return 1;
        }
        return 0;
      }
      let removed = 0;
      for (const key of entry) {
        const rec = this._entries.get(key);
        if (rec) {
          this._deleteEntry(key, rec, resourceId);
          removed += 1;
        }
      }
      entry.clear();
      if (this._resIdSetPool.length < DEDUP_REC_POOL_MAX) this._resIdSetPool.push(entry);
      return removed;
    }

    invalidateObject(gpuObj) {
      this._lm.layout = null;
      if (!gpuObj || (typeof gpuObj !== 'object' && typeof gpuObj !== 'function')) return 0;
      if (this._entries.size === 0) return 0;
      let removed = 0;
      for (const [key, rec] of this._entries) {
        let match = rec.layout === gpuObj;
        if (!match) {
          const resList = rec.resources;
          const cnt = rec.entryCount;
          for (let i = 0; i < cnt; i += 1) {
            const obj = resList[i];
            if (obj === gpuObj || (obj && obj.texture === gpuObj)) { match = true; break; }
          }
        }
        if (!match && rec.extraResources !== null) {
          const extraList = rec.extraResources;
          for (let i = 0; i < extraList.length; i += 1) {
            const obj = extraList[i];
            if (obj === gpuObj || (obj && obj.texture === gpuObj)) { match = true; break; }
          }
        }
        if (match) {
          this._deleteEntry(key, rec, -1);
          removed += 1;
        }
      }
      return removed;
    }

    deleteByBindGroup(bindGroup) {
      this._lm.layout = null;
      if (!bindGroup || typeof bindGroup !== 'object') return false;
      const key = this._keyByBindGroup.get(bindGroup);
      if (key === undefined) return false;
      this._keyByBindGroup.delete(bindGroup);
      const rec = this._entries.get(key);
      if (!rec || rec.bindGroup !== bindGroup) return false;
      this._deleteEntry(key, rec, -1);
      return true;
    }

    pruneDestroyed() {
      this._lm.layout = null;
      if (this._entries.size === 0) return 0;
      let removed = 0;
      for (const [key, rec] of this._entries) {
        if (!this._isRecResourcesLive(rec)) {
          this._deleteEntry(key, rec, -1);
          this.evictions += 1;
          removed += 1;
        }
      }
      return removed;
    }

    clear() {
      this._clearLastMiss();
      this._entries.clear();
      this._hashBuckets.clear();
      this._byResourceId.clear();
      this._keyByBindGroup = newKeyIndex();
      if (this._order) this._order.clear();
      this._recPool.length = 0;
      this._idArrPool.length = 0;
      this._resIdSetPool.length = 0;
      for (let i = 0; i <= DEDUP_POOL_MAX_COUNT; i += 1) {
        if (this._bArrPools[i]) this._bArrPools[i].length = 0;
        if (this._resArrPools[i]) this._resArrPools[i].length = 0;
        if (this._f64Pools[i]) this._f64Pools[i].length = 0;
      }
      if (this._ghostFilter) this._ghostFilter.clear();
      else if (this._ghost) this._ghost.fill(0);
      if (this._rawIndex) this._rawIndex.clear();
    }

    onDeviceLost() {
      this.clear();
    }

    destroy() {
      this._destroyed = true;
      this.clear();
    }

    _unlinkFromHashBucket(rec) {
      if (!rec || rec.hash === null || rec.hash === undefined) return;
      const bucket = this._hashBuckets.get(rec.hash);
      if (!bucket) return;
      const idx = bucket.indexOf(rec);
      if (idx >= 0) {
        const last = bucket.length - 1;
        if (idx !== last) {
          bucket[idx] = bucket[last];
        }
        bucket.length = last;
        if (last === 0) {
          this._hashBuckets.delete(rec.hash);
        }
      }
    }

    _deleteEntry(key, rec, skipResourceId = -1) {
      this._entries.delete(key);
      if (!rec) return;
      this._unlinkFromHashBucket(rec);
      if (rec.bindGroup && typeof rec.bindGroup === 'object') {
        this._keyByBindGroup.delete(rec.bindGroup);
      }
      this._unlinkResourceIds(key, rec, skipResourceId);
      const cnt = rec.entryCount;
      if (cnt > 0 && cnt <= DEDUP_POOL_MAX_COUNT) {
        if (rec.bindings && rec.bindings.length === cnt) {
          this._pushPool(this._bArrPools, cnt, rec.bindings, DEDUP_POOL_MAX_PER_BUCKET);
        }
        if (rec.resources && rec.resources.length === cnt) {
          for (let i = 0; i < cnt; i += 1) rec.resources[i] = null;
          this._pushPool(this._resArrPools, cnt, rec.resources, DEDUP_POOL_MAX_PER_BUCKET);
        }
        if (rec.bufOffs && rec.bufOffs.length === cnt) {
          this._pushPool(this._f64Pools, cnt, rec.bufOffs, DEDUP_POOL_MAX_PER_BUCKET * 2);
          if (rec.bufSizes && rec.bufSizes.length === cnt) {
            this._pushPool(this._f64Pools, cnt, rec.bufSizes, DEDUP_POOL_MAX_PER_BUCKET * 2);
          }
        }
      }
      if (rec.resourceIds) {
        rec.resourceIds.length = 0;
        if (this._idArrPool.length < DEDUP_REC_POOL_MAX) this._idArrPool.push(rec.resourceIds);
      }
      if (rec.extraResources) {
        for (let i = 0; i < rec.extraResources.length; i += 1) rec.extraResources[i] = null;
        rec.extraResources.length = 0;
        if (this._idArrPool.length < DEDUP_REC_POOL_MAX) this._idArrPool.push(rec.extraResources);
      }
      rec.bindGroup = null; rec.device = null; rec.layout = null;
      rec.bindings = null; rec.resources = null; rec.bufOffs = null; rec.bufSizes = null;
      rec.extraResources = null; rec.resourceIds = null;
      if (this._recPool.length < DEDUP_REC_POOL_MAX) this._recPool.push(rec);
    }

    _unlinkResourceIds(key, rec, skipId) {
      const ids = rec.resourceIds;
      if (!ids) return;
      for (let i = 0; i < ids.length; i += 1) {
        const rid = ids[i];
        if (rid === skipId) continue;
        const existing = this._byResourceId.get(rid);
        if (existing !== undefined) {
          if (typeof existing !== 'object') {
            if (existing === key) this._byResourceId.delete(rid);
          } else {
            existing.delete(key);
            if (existing.size === 0) {
              this._byResourceId.delete(rid);
              if (this._resIdSetPool.length < DEDUP_REC_POOL_MAX) this._resIdSetPool.push(existing);
            }
          }
        }
      }
    }
  }

  // ---- 6. Dummy resource slot-ordinal & VRAM destruction helpers ----

  function extractStorageDummySlotOrdinal(ownerKey) {
    if (typeof ownerKey === 'number' && Number.isFinite(ownerKey)) {
      return ownerKey >= 0 ? Math.floor(ownerKey) : 0;
    }
    if (typeof ownerKey === 'string' && ownerKey.length > 0) {
      const lastColon = ownerKey.lastIndexOf(':');
      return lastColon >= 0 ? ownerKey.slice(lastColon + 1) : ownerKey;
    }
    return 0;
  }

  function destroyDummyEntry(entry) {
    if (!entry || typeof entry !== 'object') return false;
    entry._destroyed = true;
    let destroyed = false;
    if (entry.texture && typeof entry.texture.destroy === 'function') {
      try {
        entry.texture.destroy();
        destroyed = true;
      } catch (_) {
        // Ignore teardown errors on already-lost/mock devices.
      }
    }
    if (entry.buffer && typeof entry.buffer.destroy === 'function') {
      try {
        entry.buffer.destroy();
        destroyed = true;
      } catch (_) {
        // Ignore teardown errors on already-lost/mock devices.
      }
    }
    return destroyed;
  }

  function clearDummyResources(dummiesMap) {
    if (!dummiesMap || dummiesMap.size === 0) return 0;
    let count = 0;
    for (const entry of dummiesMap.values()) {
      if (destroyDummyEntry(entry)) count += 1;
    }
    dummiesMap.clear();
    return count;
  }

  const exportedApi = Object.freeze({
    U32_SHIFT,
    MAX_SAFE_U64_HI,
    FLAT_VIEW_LIST_LIMIT,
    DEFAULT_V2_BG_DEDUP_LIMIT,
    readU64Offset,
    readU64SizeClamped,
    getTextureFormatCode,
    packTextureViewKey,
    createTextureViewCacheRecord,
    lookupTextureViewRecord,
    storeTextureViewRecord,
    cloneCleanViewDesc,
    internTextureViewDesc,
    createBindGroupDescEntry,
    BindGroupEntryPool,
    RemapFastIndex,
    createDeviceBufferLimitsCache,
    getCachedDeviceBufferLimits,
    BindGroupV2DedupCache,
    extractStorageDummySlotOrdinal,
    destroyDummyEntry,
    clearDummyResources,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupV2Fastpath = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupV2Fastpath = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
