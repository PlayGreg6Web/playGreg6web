'use strict';

// Bounded LRU GPUBindGroup cache, 64-bit zero-alloc fast-probe table, monotonic
// per-resource generation & version tracking, texture-view parent lineage, and
// mid-frame deferred GPU resource destruction helpers extracted from
// web/workers/resource_table.js (Wave-15 Track 4 / Issue #2369).
//
// Zero external dependencies; UMD/CommonJS compatible for classic Web Workers
// (importScripts -> globalThis.PlayGta6ResourceTableLru) and Node.js.

(function (globalScope) {
  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (globalScope && globalScope[globalKey]) {
      return globalScope[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
        if (globalScope && globalScope[globalKey]) {
          return globalScope[globalKey];
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    return null;
  }

  const codecMod = resolveSiblingModule('PlayGta6ResourceTableCodec', './resource_table_codec.js');

  const BUFFER_ALIGNMENT_BYTES = codecMod ? codecMod.BUFFER_ALIGNMENT_BYTES : 4;
  const DEFAULT_MAX_WRITE_CHUNK_BYTES = codecMod
    ? codecMod.DEFAULT_MAX_WRITE_CHUNK_BYTES
    : 4 * 1024 * 1024;
  const DEFAULT_FAST_SLOT_CAPACITY = codecMod ? codecMod.DEFAULT_FAST_SLOT_CAPACITY : 1024;
  const MAX_SLOT_INDEX = codecMod ? codecMod.MAX_SLOT_INDEX : 0xffffffff;
  const DEFAULT_MAX_SLOTS = codecMod ? codecMod.DEFAULT_MAX_SLOTS : 0x100000000;
  const DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES = codecMod
    ? codecMod.DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES
    : 4096;
  const MAX_PRIMITIVE_LAYOUT_IDS = codecMod ? codecMod.MAX_PRIMITIVE_LAYOUT_IDS : 16384;
  const DEFAULT_MAX_BIND_GROUPS = codecMod ? codecMod.DEFAULT_MAX_BIND_GROUPS : 4096;
  const DEFAULT_FAST_BIND_GROUP_BUCKETS = codecMod ? codecMod.DEFAULT_FAST_BIND_GROUP_BUCKETS : 512;
  const FAST_BIND_GROUP_PROBE_WINDOW = codecMod ? codecMod.FAST_BIND_GROUP_PROBE_WINDOW : 8;
  const MAX_FAST_BIND_GROUP_ENTRIES = codecMod ? codecMod.MAX_FAST_BIND_GROUP_ENTRIES : 64;
  const MAX_GENERATION_TOMBSTONES = codecMod ? codecMod.MAX_GENERATION_TOMBSTONES : 65536;
  const TWO_POW_32 = codecMod ? codecMod.TWO_POW_32 : 4294967296;

  const BG_KIND_BUFFER = codecMod ? codecMod.BG_KIND_BUFFER : 1;
  const BG_KIND_TEXTURE = codecMod ? codecMod.BG_KIND_TEXTURE : 2;
  const BG_KIND_TEXTURE_VIEW = codecMod ? codecMod.BG_KIND_TEXTURE_VIEW : 3;
  const BG_KIND_SAMPLER = codecMod ? codecMod.BG_KIND_SAMPLER : 4;
  const BG_KIND_SLOT = codecMod ? codecMod.BG_KIND_SLOT : 5;
  const BG_KIND_EXT_BUFFER = codecMod ? codecMod.BG_KIND_EXT_BUFFER : 6;
  const BG_KIND_EXT_OBJECT = codecMod ? codecMod.BG_KIND_EXT_OBJECT : 7;

  const EMPTY_VIEW_FORMATS = codecMod ? codecMod.EMPTY_VIEW_FORMATS : Object.freeze([]);

  function getCodec() {
    if (codecMod) {
      return codecMod;
    }
    const live =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceTableCodec) ||
      (globalScope && globalScope.PlayGta6ResourceTableCodec) ||
      null;
    if (live) {
      return live;
    }
    throw new Error(
      'PlayGta6ResourceTableCodec is unavailable; load ./resource_table_codec.js before ./resource_table_lru.js'
    );
  }

  function nextPowerOfTwo(n) {
    if (codecMod) return codecMod.nextPowerOfTwo(n);
    let p = 1;
    while (p < n && p < 0x40000000) {
      p <<= 1;
    }
    return p;
  }

  function isValidSlotIndex(slotIndex, maxSlots) {
    if (codecMod) return codecMod.isValidSlotIndex(slotIndex, maxSlots);
    if (
      typeof slotIndex !== 'number' ||
      !Number.isInteger(slotIndex) ||
      slotIndex < 0 ||
      slotIndex > MAX_SLOT_INDEX
    ) {
      return false;
    }
    if (maxSlots !== undefined && slotIndex >= maxSlots) {
      return false;
    }
    return true;
  }

  function normalizeGenerationBucket(kind) {
    if (codecMod) return codecMod.normalizeGenerationBucket(kind);
    return getCodec().normalizeGenerationBucket(kind);
  }

  function normalizeGenerationBucketFast(kind) {
    if (
      kind === 'buffer' ||
      kind === 'texture' ||
      kind === 'textureView' ||
      kind === 'sampler' ||
      kind === 'shaderModule'
    ) {
      return kind;
    }
    return normalizeGenerationBucket(kind);
  }

  function createSlotDescriptorScratch() {
    if (codecMod && typeof codecMod.createSlotDescriptorScratch === 'function') {
      return codecMod.createSlotDescriptorScratch();
    }
    return {
      kind: 'generic',
      handle: null,
      directResource: null,
      offset: 0,
      size: undefined,
      format: undefined,
      dimension: undefined,
      aspect: undefined,
      baseMipLevel: 0,
      mipLevelCount: undefined,
      baseArrayLayer: 0,
      arrayLayerCount: undefined,
      usage: undefined,
      extraViewParams: null,
      extraViewKey: '',
    };
  }

  function createBindGroupArgsScratch() {
    if (codecMod && typeof codecMod.createBindGroupArgsScratch === 'function') {
      return codecMod.createBindGroupArgsScratch();
    }
    return {
      explicitKey: null,
      layout: null,
      entries: null,
      slots: null,
      label: undefined,
      factory: null,
      explicitResourceRefs: null,
    };
  }

  // ---------------------------------------------------------------------------
  // State initialization for ResourceTable & standalone LRU/lifecycle callers
  // ---------------------------------------------------------------------------

  /**
   * Initialize deferred-destruction queues, live/peak memory accounting, fast
   * slot caches, monotonic generation tracking, bounded LRU bind-group cache,
   * and zero-alloc 64-bit fast-probe typed arrays on `table`.
   *
   * @param {object} table
   * @param {object} [options]
   * @returns {object}
   */
  function initLruAndLifecycleState(table, options = {}) {
    // Mid-frame deferred destruction state (W340 / #1459) & W352 destroy/chunk telemetry.
    // Defaults to false so synchronous destroys outside a frame stay 100% backwards compatible.
    table._deferDestroys = Boolean(options.deferDestroys);
    table._inFrame = false;
    table._suppressDeferDestroys = false;
    /** @type {Array<object>} */
    table._deferredDestroys = [];
    /** @type {Array<string>} */
    table._deferredDestroyKinds = [];
    /** @type {Set<object>} */
    table._deferredDestroySet = new Set();
    /** @type {WeakMap<object, number> | null} */
    table._deferredResourceBytes = typeof WeakMap === 'function' ? new WeakMap() : null;
    /** @type {Set<{ items: Array<object>, kinds: Array<string> }>} */
    table._inFlightDeferredBatches = new Set();
    table._deferredDestroyCount = 0;
    table._pendingDeferredDestroyBytes = 0;
    table._destroyedObjects = typeof WeakSet === 'function' ? new WeakSet() : null;
    table._destroyedBuffers = 0;
    table._destroyedTextures = 0;
    table._workDoneFenceIssuedCount = 0;
    table._workDoneFenceReusedCount = 0;
    table._workDoneFenceSkippedCount = 0;

    // W371 (#1077): Live & peak GPU buffer/texture byte accounting.
    table._liveBufferBytes = 0;
    table._peakBufferBytes = 0;
    table._liveTextureBytes = 0;
    table._peakTextureBytes = 0;

    // W352: Bounded chunk size for queue.writeBuffer to prevent Dawn upload ring spikes.
    const rawMaxWriteChunk =
      options.maxWriteChunkBytes !== undefined
        ? options.maxWriteChunkBytes
        : DEFAULT_MAX_WRITE_CHUNK_BYTES;
    if (!Number.isInteger(rawMaxWriteChunk) || rawMaxWriteChunk < BUFFER_ALIGNMENT_BYTES) {
      throw new RangeError(
        `ResourceTable maxWriteChunkBytes must be an integer >= ${BUFFER_ALIGNMENT_BYTES}, got ${rawMaxWriteChunk}`
      );
    }
    table._maxWriteChunkBytes =
      Math.ceil(rawMaxWriteChunk / BUFFER_ALIGNMENT_BYTES) * BUFFER_ALIGNMENT_BYTES;
    table._writeScratch = null;
    table._chunkedWrites = 0;

    // Optional 1D -> 2D (width x 1) promotion and view dimension guard telemetry (W340 / #1459).
    table._promote1DTo2D = Boolean(options.promote1DTo2D);
    table._promoted1DTo2DCount = 0;
    table._viewDimensionGuardCount = 0;
    table._scratchSanitizedViewResult = {
      viewDesc: undefined,
      adjusted: false,
      textureDimension: '2d',
      requestedDim: undefined,
    };
    table._scratchSlotDesc = createSlotDescriptorScratch();
    table._scratchBgArgs = createBindGroupArgsScratch();

    // Fast descriptor slot cache & monotonic versioned bind-group invalidation (W207).
    const fastSlotCapacity =
      options.fastSlotCapacity !== undefined
        ? options.fastSlotCapacity
        : DEFAULT_FAST_SLOT_CAPACITY;
    if (!Number.isInteger(fastSlotCapacity) || fastSlotCapacity < 0) {
      throw new RangeError(
        `ResourceTable fastSlotCapacity must be a non-negative integer, got ${fastSlotCapacity}`
      );
    }
    const maxSlots = options.maxSlots !== undefined ? options.maxSlots : DEFAULT_MAX_SLOTS;
    if (!Number.isInteger(maxSlots) || maxSlots < 0 || maxSlots > DEFAULT_MAX_SLOTS) {
      throw new RangeError(
        `ResourceTable maxSlots must be an integer in [0, ${DEFAULT_MAX_SLOTS}], got ${maxSlots}`
      );
    }
    const maxOverflowSlotTombstones =
      options.maxOverflowSlotTombstones !== undefined
        ? options.maxOverflowSlotTombstones
        : DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES;
    if (!Number.isInteger(maxOverflowSlotTombstones) || maxOverflowSlotTombstones < 0) {
      throw new RangeError(
        `ResourceTable maxOverflowSlotTombstones must be a non-negative integer, got ${maxOverflowSlotTombstones}`
      );
    }
    table._fastSlotCapacity = fastSlotCapacity;
    table._maxSlots = maxSlots;
    table._maxOverflowSlotTombstones = maxOverflowSlotTombstones;
    /** @type {Array<object | undefined>} */
    table._fastSlots = [];
    /** @type {Map<number, object>} */
    table._overflowSlots = new Map();
    /** @type {Set<number>} */
    table._overflowSlotTombstones = new Set();
    table._slotVersionFloor = 0;
    table._maxSlotVersionSeen = 0;
    table._activeSlots = 0;
    table._tableVersion = 0;
    table._slotWrites = 0;
    table._elidedNoOpWrites = 0;
    table._slotLookups = 0;
    table._deviceLost = false;
    table._destroyed = false;
    table._deviceLostCount = 0;
    table._lastDeviceLostReason = null;
    table._deferredBatchPool = [];
    table._syncDestroyBatch = { items: null, kinds: null, _cursor: 0 };

    // Per-resource monotonic version tracking & reverse slot index for O(1) invalidation.
    table._nextResourceVersion = 1;
    table._resourceVersions = {
      buffer: new Map(),
      texture: new Map(),
      sampler: new Map(),
      shaderModule: new Map(),
    };
    table._resourceSlotRefs = {
      buffer: new Map(),
      texture: new Map(),
      sampler: new Map(),
      shaderModule: new Map(),
      generic: new Map(),
    };

    // Bounded LRU GPUBindGroup cache with generation-stamped stale eviction (W267).
    const maxBindGroups =
      options.maxBindGroups !== undefined
        ? options.maxBindGroups
        : DEFAULT_MAX_BIND_GROUPS;
    if (!Number.isInteger(maxBindGroups) || maxBindGroups < 0) {
      throw new RangeError(
        `ResourceTable maxBindGroups must be a non-negative integer, got ${maxBindGroups}`
      );
    }
    table._maxBindGroups = maxBindGroups;
    /** @type {Map<string, object>} */
    table._bindGroupCache = new Map();
    table._lruHead = null;
    table._lruTail = null;
    table._bindGroupMruKey = null;
    /** @type {Map<string, Set<string>>} */
    table._bindGroupResourceRefs = new Map();
    /** @type {Record<string, Map<number, Set<string>>>} */
    table._bindGroupRefsByBucket = {
      buffer: new Map(),
      texture: new Map(),
      textureView: new Map(),
      sampler: new Map(),
      shaderModule: new Map(),
    };
    /** @type {Map<number, Set<string>>} */
    table._bindGroupRefsBySlot = new Map();
    table._bindGroupHits = 0;
    table._bindGroupMisses = 0;
    table._staleBindGroupEvictions = 0;
    table._lruBindGroupEvictions = 0;

    // Zero-alloc numeric 64-bit fast-cache & scratch probe arrays for GPUBindGroup lookups (W320).
    const requestedFastBgBuckets =
      options.fastBindGroupBuckets !== undefined
        ? options.fastBindGroupBuckets
        : DEFAULT_FAST_BIND_GROUP_BUCKETS;
    if (!Number.isInteger(requestedFastBgBuckets) || requestedFastBgBuckets < 0) {
      throw new RangeError(
        `ResourceTable fastBindGroupBuckets must be a non-negative integer, got ${requestedFastBgBuckets}`
      );
    }
    table._fastBgBucketCount =
      requestedFastBgBuckets > 0 && maxBindGroups > 0
        ? nextPowerOfTwo(requestedFastBgBuckets)
        : 0;
    table._fastBgMask = table._fastBgBucketCount > 0 ? table._fastBgBucketCount - 1 : 0;
    /** @type {Array<object | null> | null} */
    table._fastBgSlots =
      table._fastBgBucketCount > 0 ? new Array(table._fastBgBucketCount).fill(null) : null;
    table._fastBgReplaceCursor = 0;
    table._bindGroupHashFn =
      typeof options.bindGroupHashFn === 'function' ? options.bindGroupHashFn : null;
    table._probeMaxEntries = MAX_FAST_BIND_GROUP_ENTRIES;
    table._probeBindings = new Uint32Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeKinds = new Uint8Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeHandles = new Uint32Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeGenerations = new Uint32Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeOffsets = new Float64Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeSizes = new Float64Array(MAX_FAST_BIND_GROUP_ENTRIES);
    table._probeHashPair = new Uint32Array(2);
    table._probeEpoch = 0;
    table._zeroAllocKeyProbes = 0;
    table._zeroAllocKeyHits = 0;
    table._hashCollisions = 0;

    // Monotonic per-resource generation stamps across create/overwrite/destroy (W267).
    table._nextResourceGeneration = 1;
    table._resourceGenerations = {
      buffer: new Map(),
      texture: new Map(),
      textureView: new Map(),
      sampler: new Map(),
      shaderModule: new Map(),
    };
    table._liveResourceGenerations = {
      buffer: new Map(),
      texture: new Map(),
      textureView: new Map(),
      sampler: new Map(),
      shaderModule: new Map(),
    };
    table._generationTombstones = {
      buffer: new Set(),
      texture: new Set(),
      textureView: new Set(),
      sampler: new Set(),
      shaderModule: new Set(),
    };
    /** @type {Map<number, number>} */
    table._textureViewParents = new Map();
    /** @type {Map<number, Set<number>>} */
    table._textureChildViews = new Map();
    table._objectOrigin = typeof WeakMap === 'function' ? new WeakMap() : null;
    table._layoutIds = typeof WeakMap === 'function' ? new WeakMap() : null;
    table._primitiveLayoutIds = new Map();
    table._externalObjectIds = typeof WeakMap === 'function' ? new WeakMap() : null;
    table._nextLayoutId = 1;
    table._nextExternalObjectId = 1;

    return table;
  }

  /**
   * Create a minimal standalone LRU + generation + deferred-destroy state object
   * usable directly with the helpers in this module without instantiating a full
   * `ResourceTable`.
   *
   * @param {object} [options]
   * @returns {object}
   */
  function createStandaloneLruState(options = {}) {
    const state = {
      device: options.device || null,
      buffers: new Map(),
      textures: new Map(),
      textureViews: new Map(),
      samplers: new Map(),
      shaderModules: new Map(),
      _missingLookups: 0,
      _onWarning: typeof options.onWarning === 'function' ? options.onWarning : null,
      _warn(kind, id, detail) {
        if (this._onWarning) {
          this._onWarning({ kind, id, detail });
        }
      },
      _getSlotEntry(slotIndex) {
        if (!isValidSlotIndex(slotIndex, this._maxSlots)) return undefined;
        return slotIndex < this._fastSlotCapacity
          ? this._fastSlots[slotIndex]
          : this._overflowSlots.get(slotIndex);
      },
      getSlotVersion(slotIndex) {
        if (!isValidSlotIndex(slotIndex, this._maxSlots)) return 0;
        const entry =
          slotIndex < this._fastSlotCapacity
            ? this._fastSlots[slotIndex]
            : this._overflowSlots.get(slotIndex);
        return entry !== undefined ? entry.version : this._slotVersionFloor;
      },
      captureSlotVersions(slotIndices) {
        const len = slotIndices ? slotIndices.length : 0;
        const slots = new Array(len);
        const versions = new Array(len);
        for (let i = 0; i < len; i += 1) {
          slots[i] = slotIndices[i];
          versions[i] = this.getSlotVersion(slotIndices[i]);
        }
        return { tableVersion: this._tableVersion, slots, versions };
      },
      isSlotSnapshotValid(snapshot) {
        if (!snapshot || typeof snapshot !== 'object') return false;
        if (snapshot.tableVersion === this._tableVersion) return true;
        const slots = snapshot.slots;
        const versions = snapshot.versions;
        if (!Array.isArray(slots) || !Array.isArray(versions) || slots.length !== versions.length) {
          return false;
        }
        for (let i = 0; i < slots.length; i += 1) {
          if (this.getSlotVersion(slots[i]) !== versions[i]) return false;
        }
        snapshot.tableVersion = this._tableVersion;
        return true;
      },
      getBindGroupEntry() {
        return null;
      },
      isResourceGenerationCurrent(kind, handle, generation) {
        return isResourceGenerationCurrentOnTable(this, kind, handle, generation);
      },
      invalidateBindGroupsForResource(kind, handle) {
        return invalidateBindGroupsForResourceOnTable(this, kind, handle);
      },
      evictStaleBindGroups() {
        return evictStaleBindGroupsOnTable(this);
      },
      reset() {
        return resetLruAndLifecycleStateOnTable(this);
      },
      onDeviceLost(info) {
        return onDeviceLostOnTable(this, info);
      },
      destroy() {
        return destroyLruAndLifecycleStateOnTable(this);
      },
    };
    return initLruAndLifecycleState(state, options);
  }

  // ---------------------------------------------------------------------------
  // Monotonic resource version & generation tracking + texture-view lineage
  // ---------------------------------------------------------------------------

  function getResourceVersionBucket(kind) {
    if (kind === 'buffer') return 'buffer';
    if (kind === 'texture' || kind === 'textureView') return 'texture';
    if (kind === 'sampler') return 'sampler';
    if (kind === 'shaderModule') return 'shaderModule';
    return null;
  }

  function getResourceVersionOnTable(table, kind, handle) {
    if (handle === null || handle === undefined) {
      return 0;
    }
    const bucket = getResourceVersionBucket(kind);
    if (bucket !== null) {
      return table._resourceVersions[bucket].get(handle) || 0;
    }
    return (
      table._resourceVersions.buffer.get(handle) ||
      table._resourceVersions.texture.get(handle) ||
      table._resourceVersions.sampler.get(handle) ||
      table._resourceVersions.shaderModule.get(handle) ||
      0
    );
  }

  function bumpResourceVersionOnTable(table, bucket, id) {
    const ver = table._nextResourceVersion;
    table._nextResourceVersion += 1;
    table._resourceVersions[bucket].set(id, ver);
    return ver;
  }

  function addSlotResourceRefOnTable(table, kind, handle, slotIndex) {
    if (handle === null || handle === undefined) {
      return;
    }
    const bucket = getResourceVersionBucket(kind) || 'generic';
    const refMap = table._resourceSlotRefs[bucket];
    let slotSet = refMap.get(handle);
    if (slotSet === undefined) {
      slotSet = new Set();
      refMap.set(handle, slotSet);
    }
    slotSet.add(slotIndex);
  }

  function removeSlotResourceRefOnTable(table, kind, handle, slotIndex) {
    if (handle === null || handle === undefined) {
      return;
    }
    const bucket = getResourceVersionBucket(kind) || 'generic';
    const refMap = table._resourceSlotRefs[bucket];
    const slotSet = refMap.get(handle);
    if (slotSet !== undefined) {
      slotSet.delete(slotIndex);
      if (slotSet.size === 0) {
        refMap.delete(handle);
      }
    }
  }

  function invalidateSlotsForResourceOnTable(table, bucket, id, newResourceVersion) {
    const typedSet = table._resourceSlotRefs[bucket].get(id);
    const genericSet = table._resourceSlotRefs.generic.get(id);
    if (typedSet === undefined && genericSet === undefined) {
      return 0;
    }
    let invalidated = 0;
    if (typedSet !== undefined) {
      for (const slotIndex of typedSet) {
        const entry = table._getSlotEntry(slotIndex);
        if (entry && entry.bound) {
          entry.resourceVersion = newResourceVersion;
          entry.cachedView = null;
          entry.snapshot = null;
          entry.version += 1;
          if (entry.version > table._maxSlotVersionSeen) {
            table._maxSlotVersionSeen = entry.version;
          }
          invalidateBindGroupsForSlotOnTable(table, slotIndex);
          invalidated += 1;
        }
      }
    }
    if (genericSet !== undefined) {
      for (const slotIndex of genericSet) {
        const entry = table._getSlotEntry(slotIndex);
        if (entry && entry.bound) {
          entry.resourceVersion = getResourceVersionOnTable(table, 'generic', id);
          entry.cachedView = null;
          entry.snapshot = null;
          entry.version += 1;
          if (entry.version > table._maxSlotVersionSeen) {
            table._maxSlotVersionSeen = entry.version;
          }
          invalidateBindGroupsForSlotOnTable(table, slotIndex);
          invalidated += 1;
        }
      }
    }
    if (invalidated > 0) {
      table._tableVersion += 1;
    }
    return invalidated;
  }

  function resourceRefKey(bucket, handle) {
    return `${bucket}:${handle}`;
  }

  function advanceResourceGenerationOnTable(table, bucket, id, isLive) {
    const gen = table._nextResourceGeneration;
    table._nextResourceGeneration += 1;
    const genMap = table._resourceGenerations[bucket];
    genMap.set(id, gen);
    const liveMap = table._liveResourceGenerations[bucket];
    const tombstones = table._generationTombstones ? table._generationTombstones[bucket] : null;
    if (isLive) {
      liveMap.set(id, gen);
      if (tombstones !== null) {
        tombstones.delete(id);
      }
    } else {
      liveMap.delete(id);
      if (tombstones !== null) {
        if (tombstones.has(id)) {
          tombstones.delete(id);
        }
        tombstones.add(id);
        while (tombstones.size > MAX_GENERATION_TOMBSTONES) {
          const oldestDead = tombstones.values().next().value;
          tombstones.delete(oldestDead);
          if (!liveMap.has(oldestDead)) {
            genMap.delete(oldestDead);
          }
        }
      } else if (genMap.size > liveMap.size + MAX_GENERATION_TOMBSTONES) {
        for (const candidateId of genMap.keys()) {
          if (!liveMap.has(candidateId)) {
            genMap.delete(candidateId);
            break;
          }
        }
      }
    }
    return gen;
  }

  function trackObjectOriginOnTable(
    table,
    obj,
    kind,
    handle,
    generation,
    parentTextureHandle,
    parentTextureGeneration
  ) {
    if (!obj || typeof obj !== 'object' || table._objectOrigin === null) {
      return;
    }
    const meta = { kind, handle, generation };
    if (parentTextureHandle !== undefined) {
      meta.parentTextureHandle = parentTextureHandle;
      meta.parentTextureGeneration = parentTextureGeneration;
    }
    table._objectOrigin.set(obj, meta);
  }

  function linkTextureViewParentOnTable(table, viewId, textureId) {
    const prevParent = table._textureViewParents.get(viewId);
    if (prevParent !== undefined && prevParent !== textureId) {
      const prevSet = table._textureChildViews.get(prevParent);
      if (prevSet !== undefined) {
        prevSet.delete(viewId);
        if (prevSet.size === 0) {
          table._textureChildViews.delete(prevParent);
        }
      }
    }
    table._textureViewParents.set(viewId, textureId);
    let childSet = table._textureChildViews.get(textureId);
    if (childSet === undefined) {
      childSet = new Set();
      table._textureChildViews.set(textureId, childSet);
    }
    childSet.add(viewId);
  }

  function unlinkTextureViewParentOnTable(table, viewId) {
    const parentId = table._textureViewParents.get(viewId);
    if (parentId !== undefined) {
      table._textureViewParents.delete(viewId);
      const childSet = table._textureChildViews.get(parentId);
      if (childSet !== undefined) {
        childSet.delete(viewId);
        if (childSet.size === 0) {
          table._textureChildViews.delete(parentId);
        }
      }
    }
    return parentId;
  }

  function getResourceGenerationOnTable(table, kind, handle) {
    if (handle === null || handle === undefined) {
      return 0;
    }
    const bucket = normalizeGenerationBucketFast(kind);
    if (bucket === null) {
      return 0;
    }
    return table._resourceGenerations[bucket].get(handle) || 0;
  }

  function isResourceGenerationCurrentOnTable(table, kind, handle, generation) {
    if (
      handle === null ||
      handle === undefined ||
      typeof generation !== 'number' ||
      !Number.isSafeInteger(generation) ||
      generation < 1
    ) {
      return false;
    }
    const bucket = normalizeGenerationBucketFast(kind);
    if (bucket === null) {
      return false;
    }
    return table._liveResourceGenerations[bucket].get(handle) === generation;
  }

  // ---------------------------------------------------------------------------
  // Mid-frame deferred GPU destruction & live/peak byte accounting
  // ---------------------------------------------------------------------------

  function beginFrameOnTable(table) {
    table._inFrame = true;
    return true;
  }

  function destroySingleResourceNowOnTable(table, resource, kind) {
    if (!resource || typeof resource.destroy !== 'function') {
      return false;
    }
    if (table._deferredDestroySet.delete(resource)) {
      const queuedBytes =
        table._deferredResourceBytes !== null ? table._deferredResourceBytes.get(resource) || 0 : 0;
      if (queuedBytes > 0) {
        table._pendingDeferredDestroyBytes = Math.max(
          0,
          table._pendingDeferredDestroyBytes - queuedBytes
        );
      }
    }
    if (table._destroyedObjects !== null && table._destroyedObjects.has(resource)) {
      return false;
    }
    if (table._destroyedObjects !== null) {
      table._destroyedObjects.add(resource);
    }
    try {
      resource.destroy();
    } catch (_err) {
      // Ignore errors from already-destroyed or lost WebGPU resources.
    }
    if (kind === 'buffer') {
      table._destroyedBuffers += 1;
    } else if (kind === 'texture') {
      table._destroyedTextures += 1;
    }
    return true;
  }

  function destroyBatchNowOnTable(table, batch) {
    if (!batch || !batch.items) {
      return 0;
    }
    const items = batch.items;
    const kinds = batch.kinds || null;
    let idx = batch._cursor || 0;
    if (idx >= items.length) {
      items.length = 0;
      if (kinds) kinds.length = 0;
      batch._cursor = 0;
      return 0;
    }
    let destroyed = 0;
    while (idx < items.length) {
      const cur = idx;
      idx += 1;
      batch._cursor = idx;
      const res = items[cur];
      const kind = kinds ? kinds[cur] : '';
      items[cur] = null;
      if (kinds) kinds[cur] = '';
      if (res && destroySingleResourceNowOnTable(table, res, kind)) {
        destroyed += 1;
      }
    }
    items.length = 0;
    if (kinds) kinds.length = 0;
    batch._cursor = 0;
    return destroyed;
  }

  function destroyOrDeferOnTable(table, resource, kind = '') {
    if (!resource || typeof resource.destroy !== 'function') {
      return false;
    }
    if (table._destroyedObjects !== null && table._destroyedObjects.has(resource)) {
      return false;
    }
    if (!table._suppressDeferDestroys && (table._inFrame || table._deferDestroys)) {
      if (table._deferredDestroySet.has(resource)) {
        return false;
      }
      table._deferredDestroySet.add(resource);
      table._deferredDestroys.push(resource);
      table._deferredDestroyKinds.push(kind);
      table._deferredDestroyCount += 1;
      const queuedBytes =
        table._deferredResourceBytes !== null ? table._deferredResourceBytes.get(resource) || 0 : 0;
      if (queuedBytes > 0) {
        table._pendingDeferredDestroyBytes += queuedBytes;
      }
      return false;
    }
    return destroySingleResourceNowOnTable(table, resource, kind);
  }

  function getPendingDeferredDestroyCountOnTable(table) {
    let pending = table._deferredDestroys.length;
    if (table._inFlightDeferredBatches.size > 0) {
      for (const batch of table._inFlightDeferredBatches) {
        pending += batch.items.length - (batch._cursor || 0);
      }
    }
    return pending;
  }

  function recordOverflowSlotTombstoneOnTable(table, slotIndex) {
    if (slotIndex < table._fastSlotCapacity) {
      return;
    }
    const tombstones = table._overflowSlotTombstones;
    if (tombstones.has(slotIndex)) {
      tombstones.delete(slotIndex);
    }
    tombstones.add(slotIndex);
    while (tombstones.size > table._maxOverflowSlotTombstones) {
      const oldestSlot = tombstones.values().next().value;
      tombstones.delete(oldestSlot);
      const evictedEntry = table._overflowSlots.get(oldestSlot);
      if (evictedEntry && !evictedEntry.bound) {
        if (evictedEntry.version >= table._slotVersionFloor) {
          table._slotVersionFloor = evictedEntry.version + 1;
          if (table._slotVersionFloor > table._maxSlotVersionSeen) {
            table._maxSlotVersionSeen = table._slotVersionFloor;
          }
        }
        table._overflowSlots.delete(oldestSlot);
      }
    }
  }

  function releaseDeferredBatchOnTable(table, batch) {
    if (!batch || batch === table._syncDestroyBatch) {
      return;
    }
    if (batch.items) batch.items.length = 0;
    if (batch.kinds) batch.kinds.length = 0;
    batch._cursor = 0;
    if (Array.isArray(table._deferredBatchPool) && table._deferredBatchPool.length < 8) {
      table._deferredBatchPool.push(batch);
    }
  }

  function endFrameOnTable(table, queueOrFence, sharedFence) {
    table._inFrame = false;
    const deferredItems = table._deferredDestroys;
    if (deferredItems.length === 0) {
      table._workDoneFenceSkippedCount = (table._workDoneFenceSkippedCount || 0) + 1;
      return 0;
    }
    // Wave 7H (#2419): Skip scheduling queue.onSubmittedWorkDone() when no live destroyable
    // resource remains in the deferred queue (e.g. already destroyed synchronously).
    const destroyedSet = table._destroyedObjects;
    let hasLiveDeferred = false;
    for (let i = 0; i < deferredItems.length; i += 1) {
      const res = deferredItems[i];
      if (
        res &&
        typeof res.destroy === 'function' &&
        (destroyedSet === null || !destroyedSet.has(res))
      ) {
        hasLiveDeferred = true;
        break;
      }
    }
    if (!hasLiveDeferred) {
      for (let i = 0; i < deferredItems.length; i += 1) {
        const res = deferredItems[i];
        if (res && table._deferredDestroySet.delete(res) && table._deferredResourceBytes !== null) {
          const queuedBytes = table._deferredResourceBytes.get(res) || 0;
          if (queuedBytes > 0) {
            table._pendingDeferredDestroyBytes = Math.max(
              0,
              table._pendingDeferredDestroyBytes - queuedBytes
            );
          }
        }
      }
      deferredItems.length = 0;
      table._deferredDestroyKinds.length = 0;
      table._workDoneFenceSkippedCount = (table._workDoneFenceSkippedCount || 0) + 1;
      return 0;
    }

    // Wave 7H (#2419): Consolidate duplicate queue.onSubmittedWorkDone() IPC round-trips by
    // accepting an already-issued frame workDoneFence thenable (directly, via 3rd arg, or via
    // { workDoneFence | fence, queue }) and only invoking queue.onSubmittedWorkDone() when no
    // shared fence was supplied.
    let workPromise = null;
    let reusedFence = false;
    if (sharedFence && typeof sharedFence.then === 'function') {
      workPromise = sharedFence;
      reusedFence = true;
    } else if (queueOrFence && typeof queueOrFence.then === 'function') {
      workPromise = queueOrFence;
      reusedFence = true;
    } else if (queueOrFence && typeof queueOrFence === 'object') {
      if (queueOrFence.workDoneFence && typeof queueOrFence.workDoneFence.then === 'function') {
        workPromise = queueOrFence.workDoneFence;
        reusedFence = true;
      } else if (queueOrFence.fence && typeof queueOrFence.fence.then === 'function') {
        workPromise = queueOrFence.fence;
        reusedFence = true;
      }
    }
    if (workPromise === null) {
      const queue =
        queueOrFence && typeof queueOrFence.onSubmittedWorkDone === 'function'
          ? queueOrFence
          : queueOrFence &&
              queueOrFence.queue &&
              typeof queueOrFence.queue.onSubmittedWorkDone === 'function'
            ? queueOrFence.queue
            : null;
      if (queue !== null) {
        try {
          workPromise = queue.onSubmittedWorkDone();
        } catch (_err) {
          workPromise = null;
        }
        if (workPromise && typeof workPromise.then === 'function') {
          table._workDoneFenceIssuedCount = (table._workDoneFenceIssuedCount || 0) + 1;
        }
      }
    } else if (reusedFence) {
      table._workDoneFenceReusedCount = (table._workDoneFenceReusedCount || 0) + 1;
    }

    if (workPromise && typeof workPromise.then === 'function') {
      const batch =
        Array.isArray(table._deferredBatchPool) && table._deferredBatchPool.length > 0
          ? table._deferredBatchPool.pop()
          : { items: [], kinds: [], _cursor: 0 };
      const nextItems = batch.items;
      const nextKinds = batch.kinds;
      batch.items = table._deferredDestroys;
      batch.kinds = table._deferredDestroyKinds;
      batch._cursor = 0;
      table._deferredDestroys = nextItems;
      table._deferredDestroyKinds = nextKinds;
      table._inFlightDeferredBatches.add(batch);
      const finalize = () => {
        if (!table._inFlightDeferredBatches.delete(batch)) {
          return 0;
        }
        const count = destroyBatchNowOnTable(table, batch);
        releaseDeferredBatchOnTable(table, batch);
        return count;
      };
      return workPromise.then(finalize, finalize).catch(() => 0);
    }
    const syncBatch = table._syncDestroyBatch || { items: null, kinds: null, _cursor: 0 };
    syncBatch.items = table._deferredDestroys;
    syncBatch.kinds = table._deferredDestroyKinds;
    syncBatch._cursor = 0;
    const destroyed = destroyBatchNowOnTable(table, syncBatch);
    syncBatch.items = null;
    syncBatch.kinds = null;
    return destroyed;
  }

  function flushDeferredDestroysOnTable(table) {
    let destroyed = 0;
    if (table._deferredDestroys.length > 0) {
      const syncBatch = table._syncDestroyBatch || { items: null, kinds: null, _cursor: 0 };
      syncBatch.items = table._deferredDestroys;
      syncBatch.kinds = table._deferredDestroyKinds;
      syncBatch._cursor = 0;
      destroyed += destroyBatchNowOnTable(table, syncBatch);
      syncBatch.items = null;
      syncBatch.kinds = null;
    }
    if (table._inFlightDeferredBatches.size > 0) {
      for (const batch of table._inFlightDeferredBatches) {
        table._inFlightDeferredBatches.delete(batch);
        destroyed += destroyBatchNowOnTable(table, batch);
        releaseDeferredBatchOnTable(table, batch);
      }
    }
    table._deferredDestroySet.clear();
    table._pendingDeferredDestroyBytes = 0;
    return destroyed;
  }

  function trimWriteScratchOnTable(table) {
    const released =
      table._writeScratch && typeof table._writeScratch.byteLength === 'number'
        ? table._writeScratch.byteLength
        : 0;
    table._writeScratch = null;
    return released;
  }

  function getMemoryStatsOnTable(table) {
    const writeScratchBytes =
      table._writeScratch && typeof table._writeScratch.byteLength === 'number'
        ? table._writeScratch.byteLength
        : 0;
    const pendingDeferredDestroys = getPendingDeferredDestroyCountOnTable(table);
    return {
      liveBufferBytes: table._liveBufferBytes,
      peakBufferBytes: table._peakBufferBytes,
      liveTextureBytes: table._liveTextureBytes,
      peakTextureBytes: table._peakTextureBytes,
      pendingDeferredDestroys,
      pendingDeferredDestroyBytes: table._pendingDeferredDestroyBytes,
      writeScratchBytes,
      totalLiveBytes: table._liveBufferBytes + table._liveTextureBytes,
    };
  }

  // ---------------------------------------------------------------------------
  // Bounded LRU GPUBindGroup cache, stale eviction, and 64-bit fast-probe table
  // ---------------------------------------------------------------------------

  function getNumericLayoutIdOnTable(table, layout) {
    if (layout && typeof layout === 'object' && table._layoutIds !== null) {
      let id = table._layoutIds.get(layout);
      if (id === undefined) {
        id = table._nextLayoutId;
        table._nextLayoutId += 1;
        table._layoutIds.set(layout, id);
      }
      return id;
    }
    if (typeof layout === 'string' || typeof layout === 'number') {
      let id = table._primitiveLayoutIds.get(layout);
      if (id === undefined) {
        if (table._primitiveLayoutIds.size >= MAX_PRIMITIVE_LAYOUT_IDS) {
          const oldestLayout = table._primitiveLayoutIds.keys().next().value;
          table._primitiveLayoutIds.delete(oldestLayout);
        }
        id = table._nextLayoutId;
        table._nextLayoutId += 1;
        table._primitiveLayoutIds.set(layout, id);
      }
      return id;
    }
    return 0;
  }

  function getLayoutIdOnTable(table, layout) {
    if (typeof layout === 'string' || typeof layout === 'number') {
      return `p:${layout}`;
    }
    if (layout && typeof layout === 'object' && table._layoutIds !== null) {
      let id = table._layoutIds.get(layout);
      if (id === undefined) {
        id = table._nextLayoutId;
        table._nextLayoutId += 1;
        table._layoutIds.set(layout, id);
      }
      return `o:${id}`;
    }
    return 'null';
  }

  function detachFastBgSlotOnTable(table, entry) {
    if (!entry) {
      return;
    }
    entry.evicted = true;
    const idx = entry.fastSlotIndex;
    if (idx >= 0 && table._fastBgSlots !== null) {
      const slot = table._fastBgSlots[idx];
      if (slot !== null && slot.cacheEntry === entry) {
        slot.occupied = false;
        slot.cacheEntry = null;
        slot.cacheKey = null;
      }
      entry.fastSlotIndex = -1;
    }
  }

  function getExternalObjectIdOnTable(table, obj) {
    if (obj && typeof obj === 'object' && table._externalObjectIds !== null) {
      let id = table._externalObjectIds.get(obj);
      if (id === undefined) {
        id = table._nextExternalObjectId;
        table._nextExternalObjectId += 1;
        table._externalObjectIds.set(obj, id);
      }
      return id;
    }
    return 0;
  }

  function unlinkBindGroupLruOnTable(table, entry) {
    if (!entry) return;
    const prev = entry._prev, next = entry._next;
    if (prev !== null) prev._next = next; else if (table._lruHead === entry) table._lruHead = next;
    if (next !== null) next._prev = prev; else if (table._lruTail === entry) table._lruTail = prev;
    entry._prev = null; entry._next = null;
  }
  function pushHeadBindGroupLruOnTable(table, entry) {
    const oldHead = table._lruHead;
    entry._prev = null; entry._next = oldHead;
    if (oldHead !== null) oldHead._prev = entry; else table._lruTail = entry;
    table._lruHead = entry; table._bindGroupMruKey = entry.key;
  }
  function touchBindGroupLruOnTable(table, cacheKey, entry) {
    if (!entry || table._lruHead === entry) return;
    unlinkBindGroupLruOnTable(table, entry); pushHeadBindGroupLruOnTable(table, entry);
  }

  function addBindGroupResourceRefsOnTable(table, cacheKey, stamps) {
    const byBucket = table._bindGroupRefsByBucket;
    if (byBucket) {
      for (let i = 0; i < stamps.length; i += 1) {
        const stamp = stamps[i];
        const refMap = byBucket[stamp.kind];
        if (refMap === undefined) continue;
        let keySet = refMap.get(stamp.handle);
        if (keySet === undefined) {
          keySet = new Set();
          refMap.set(stamp.handle, keySet);
        }
        keySet.add(cacheKey);
      }
      return;
    }
    for (let i = 0; i < stamps.length; i += 1) {
      const refKey = resourceRefKey(stamps[i].kind, stamps[i].handle);
      let keySet = table._bindGroupResourceRefs.get(refKey);
      if (keySet === undefined) {
        keySet = new Set();
        table._bindGroupResourceRefs.set(refKey, keySet);
      }
      keySet.add(cacheKey);
    }
  }

  function removeBindGroupResourceRefsOnTable(table, cacheKey, stamps) {
    const byBucket = table._bindGroupRefsByBucket;
    if (byBucket) {
      for (let i = 0; i < stamps.length; i += 1) {
        const stamp = stamps[i];
        const refMap = byBucket[stamp.kind];
        if (refMap === undefined) continue;
        const keySet = refMap.get(stamp.handle);
        if (keySet !== undefined) {
          keySet.delete(cacheKey);
          if (keySet.size === 0) {
            refMap.delete(stamp.handle);
          }
        }
      }
      return;
    }
    for (let i = 0; i < stamps.length; i += 1) {
      const refKey = resourceRefKey(stamps[i].kind, stamps[i].handle);
      const keySet = table._bindGroupResourceRefs.get(refKey);
      if (keySet !== undefined) {
        keySet.delete(cacheKey);
        if (keySet.size === 0) {
          table._bindGroupResourceRefs.delete(refKey);
        }
      }
    }
  }

  function addBindGroupSlotRefsOnTable(table, cacheKey, slotSnapshot) {
    const bySlot = table._bindGroupRefsBySlot;
    if (!bySlot || !slotSnapshot || !Array.isArray(slotSnapshot.slots)) {
      return;
    }
    const slots = slotSnapshot.slots;
    for (let i = 0; i < slots.length; i += 1) {
      const slotIdx = slots[i];
      let keySet = bySlot.get(slotIdx);
      if (keySet === undefined) {
        keySet = new Set();
        bySlot.set(slotIdx, keySet);
      }
      keySet.add(cacheKey);
    }
  }

  function removeBindGroupSlotRefsOnTable(table, cacheKey, slotSnapshot) {
    const bySlot = table._bindGroupRefsBySlot;
    if (!bySlot || !slotSnapshot || !Array.isArray(slotSnapshot.slots)) {
      return;
    }
    const slots = slotSnapshot.slots;
    for (let i = 0; i < slots.length; i += 1) {
      const slotIdx = slots[i];
      const keySet = bySlot.get(slotIdx);
      if (keySet !== undefined) {
        keySet.delete(cacheKey);
        if (keySet.size === 0) {
          bySlot.delete(slotIdx);
        }
      }
    }
  }

  function invalidateBindGroupsForSlotOnTable(table, slotIndex) {
    const bySlot = table._bindGroupRefsBySlot;
    if (!bySlot || bySlot.size === 0) {
      return 0;
    }
    const keySet = bySlot.get(slotIndex);
    if (keySet === undefined || keySet.size === 0) {
      return 0;
    }
    bySlot.delete(slotIndex);
    let evicted = 0;
    for (const cacheKey of keySet) {
      const entry = table._bindGroupCache.get(cacheKey);
      if (entry !== undefined && evictBindGroupEntryOnTable(table, cacheKey, entry, 'stale')) {
        evicted += 1;
      }
    }
    return evicted;
  }

  function invalidateBindGroupsForAllSlotsOnTable(table) {
    const bySlot = table._bindGroupRefsBySlot;
    if (!bySlot || bySlot.size === 0) {
      return 0;
    }
    let evicted = 0;
    for (const keySet of bySlot.values()) {
      for (const cacheKey of keySet) {
        const entry = table._bindGroupCache.get(cacheKey);
        if (entry !== undefined && evictBindGroupEntryOnTable(table, cacheKey, entry, 'stale')) {
          evicted += 1;
        }
      }
    }
    bySlot.clear();
    return evicted;
  }

  function clearBindGroupEntryRefs(entry) {
    if (!entry) {
      return;
    }
    entry.bindGroup = null;
    entry.directResources = null;
    entry.slotSnapshot = null;
    entry.stamps = null;
  }

  function evictBindGroupEntryOnTable(table, cacheKey, entry, reason) {
    if (!table._bindGroupCache.delete(cacheKey)) {
      return false;
    }
    unlinkBindGroupLruOnTable(table, entry);
    if (table._bindGroupMruKey === cacheKey) {
      table._bindGroupMruKey = table._lruHead !== null ? table._lruHead.key : null;
    }
    detachFastBgSlotOnTable(table, entry);
    if (entry) {
      if (Array.isArray(entry.stamps)) {
        removeBindGroupResourceRefsOnTable(table, cacheKey, entry.stamps);
      }
      if (entry.slotSnapshot) {
        removeBindGroupSlotRefsOnTable(table, cacheKey, entry.slotSnapshot);
      }
      clearBindGroupEntryRefs(entry);
    }
    if (reason === 'stale') {
      table._staleBindGroupEvictions += 1;
    } else if (reason === 'lru') {
      table._lruBindGroupEvictions += 1;
    }
    return true;
  }

  function invalidateBindGroupsForBucketHandleOnTable(table, bucket, handle) {
    const byBucket = table._bindGroupRefsByBucket;
    if (byBucket) {
      const refMap = byBucket[bucket];
      if (refMap === undefined) {
        return 0;
      }
      const keySet = refMap.get(handle);
      if (keySet === undefined || keySet.size === 0) {
        return 0;
      }
      refMap.delete(handle);
      let evicted = 0;
      for (const cacheKey of keySet) {
        const entry = table._bindGroupCache.get(cacheKey);
        if (entry !== undefined && evictBindGroupEntryOnTable(table, cacheKey, entry, 'stale')) {
          evicted += 1;
        }
      }
      return evicted;
    }
    const refKey = resourceRefKey(bucket, handle);
    const keySet = table._bindGroupResourceRefs.get(refKey);
    if (keySet === undefined || keySet.size === 0) {
      return 0;
    }
    table._bindGroupResourceRefs.delete(refKey);
    let evicted = 0;
    for (const cacheKey of keySet) {
      const entry = table._bindGroupCache.get(cacheKey);
      if (entry !== undefined && evictBindGroupEntryOnTable(table, cacheKey, entry, 'stale')) {
        evicted += 1;
      }
    }
    return evicted;
  }

  function invalidateBindGroupsForResourceOnTable(table, kind, handle) {
    if (handle === null || handle === undefined) {
      return 0;
    }
    const bucket = normalizeGenerationBucketFast(kind);
    if (bucket === null) {
      return 0;
    }
    let evicted = invalidateBindGroupsForBucketHandleOnTable(table, bucket, handle);
    if (bucket === 'texture') {
      evicted += invalidateBindGroupsForBucketHandleOnTable(table, 'textureView', handle);
      const childViews = table._textureChildViews.get(handle);
      if (childViews !== undefined) {
        for (const childViewId of childViews) {
          if (childViewId !== handle) {
            evicted += invalidateBindGroupsForBucketHandleOnTable(table, 'textureView', childViewId);
          }
        }
      }
    }
    return evicted;
  }

  function isBindGroupEntryValidOnTable(table, entry) {
    if (!entry || !entry.bindGroup || entry.bindGroup.destroyed === true) {
      return false;
    }
    const stamps = entry.stamps;
    for (let i = 0; i < stamps.length; i += 1) {
      const stamp = stamps[i];
      const liveMap = table._liveResourceGenerations[stamp.kind];
      if (!liveMap || liveMap.get(stamp.handle) !== stamp.generation) {
        return false;
      }
    }
    if (entry.directResources && entry.directResources.length > 0) {
      for (let i = 0; i < entry.directResources.length; i += 1) {
        const res = entry.directResources[i];
        if (!res || res.destroyed === true) {
          return false;
        }
        if (res.buffer && res.buffer.destroyed === true) {
          return false;
        }
        if (res.texture && res.texture.destroyed === true) {
          return false;
        }
        if (table._objectOrigin !== null) {
          const origin = table._objectOrigin.get(res);
          if (origin !== undefined) {
            const liveMap = table._liveResourceGenerations[origin.kind];
            if (!liveMap || liveMap.get(origin.handle) !== origin.generation) {
              return false;
            }
            if (origin.parentTextureHandle !== undefined) {
              if (
                table._liveResourceGenerations.texture.get(origin.parentTextureHandle) !==
                origin.parentTextureGeneration
              ) {
                return false;
              }
            }
          }
        }
      }
    }
    if (entry.slotSnapshot && !table.isSlotSnapshotValid(entry.slotSnapshot)) {
      return false;
    }
    return true;
  }

  function hasStampLinear(stamps, bucket, handle) {
    for (let i = 0; i < stamps.length; i += 1) {
      const s = stamps[i];
      if (s.kind === bucket && s.handle === handle) {
        return true;
      }
    }
    return false;
  }

  function appendStampOnTable(table, stamps, seenKeys, kind, handle, generation, directResources) {
    const bucket = normalizeGenerationBucketFast(kind);
    if (bucket === null || handle === null || handle === undefined) {
      return;
    }
    if (seenKeys !== null && seenKeys !== undefined) {
      const refKey = resourceRefKey(bucket, handle);
      if (!seenKeys.has(refKey)) {
        seenKeys.add(refKey);
        stamps.push({ kind: bucket, handle, generation });
      }
    } else if (!hasStampLinear(stamps, bucket, handle)) {
      stamps.push({ kind: bucket, handle, generation });
    }
    if (directResources) {
      const liveGen = table._liveResourceGenerations[bucket].get(handle);
      if (liveGen !== undefined && liveGen === generation) {
        if (bucket === 'buffer') {
          const b = table.buffers.get(handle);
          if (b) directResources.push(b);
        } else if (bucket === 'texture') {
          const t = table.textures.get(handle);
          if (t) directResources.push(t);
        } else if (bucket === 'textureView') {
          const v = table.textureViews.get(handle);
          if (v) directResources.push(v);
        } else if (bucket === 'sampler') {
          const s = table.samplers.get(handle);
          if (s) directResources.push(s);
        }
      }
    }
    if (bucket === 'textureView') {
      const parentTexId = table._textureViewParents.get(handle);
      if (parentTexId !== undefined) {
        if (seenKeys !== null && seenKeys !== undefined) {
          const parentKey = resourceRefKey('texture', parentTexId);
          if (!seenKeys.has(parentKey)) {
            const parentGen = table._liveResourceGenerations.texture.get(parentTexId) || 0;
            seenKeys.add(parentKey);
            stamps.push({ kind: 'texture', handle: parentTexId, generation: parentGen });
            if (directResources) {
              const parentTex = table.textures.get(parentTexId);
              if (parentTex) directResources.push(parentTex);
            }
          }
        } else if (!hasStampLinear(stamps, 'texture', parentTexId)) {
          const parentGen = table._liveResourceGenerations.texture.get(parentTexId) || 0;
          stamps.push({ kind: 'texture', handle: parentTexId, generation: parentGen });
          if (directResources) {
            const parentTex = table.textures.get(parentTexId);
            if (parentTex) directResources.push(parentTex);
          }
        }
      }
    }
  }

  function normalizeBindGroupStampsOnTable(table, resourceRefs, requireLive) {
    const stamps = [];
    const directResources = [];
    if (!Array.isArray(resourceRefs) || resourceRefs.length === 0) {
      return { ok: true, stamps, directResources, slotSnapshot: null };
    }
    const seenKeys = resourceRefs.length > 16 ? new Set() : null;
    let slotIndices = null;

    for (let i = 0; i < resourceRefs.length; i += 1) {
      const ref = resourceRefs[i];
      if (ref === null || ref === undefined) {
        continue;
      }
      if (Array.isArray(ref)) {
        const bucket = normalizeGenerationBucketFast(ref[0]);
        const handle = ref[1];
        if (bucket === null || typeof handle !== 'number') {
          continue;
        }
        const explicitGen = ref.length >= 3 && typeof ref[2] === 'number' ? ref[2] : undefined;
        const liveGen = table._liveResourceGenerations[bucket].get(handle);
        if (requireLive && (liveGen === undefined || (explicitGen !== undefined && explicitGen !== liveGen))) {
          table._missingLookups += 1;
          return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
        }
        const gen = explicitGen !== undefined ? explicitGen : liveGen !== undefined ? liveGen : 0;
        appendStampOnTable(table, stamps, seenKeys, bucket, handle, gen, directResources);
        continue;
      }
      if (typeof ref === 'object') {
        if (ref.slot !== undefined && isValidSlotIndex(ref.slot, table._maxSlots)) {
          const slotEntry = table._getSlotEntry(ref.slot);
          if (!slotEntry || !slotEntry.bound) {
            if (requireLive) {
              table._missingLookups += 1;
              return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
            }
            continue;
          }
          if (slotIndices === null) {
            slotIndices = [];
          }
          slotIndices.push(ref.slot);
          if (slotEntry.resource !== null) {
            if (requireLive && slotEntry.resource.destroyed === true) {
              return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
            }
            directResources.push(slotEntry.resource);
            if (table._objectOrigin !== null) {
              const origin = table._objectOrigin.get(slotEntry.resource);
              if (origin !== undefined) {
                if (
                  requireLive &&
                  !isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)
                ) {
                  return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
                }
                appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
              }
            }
          } else if (slotEntry.handle !== null) {
            const bucket = normalizeGenerationBucketFast(slotEntry.kind);
            if (bucket !== null) {
              const liveGen = table._liveResourceGenerations[bucket].get(slotEntry.handle);
              if (requireLive && liveGen === undefined) {
                table._missingLookups += 1;
                return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
              }
              appendStampOnTable(
                table,
                stamps,
                seenKeys,
                bucket,
                slotEntry.handle,
                liveGen !== undefined ? liveGen : 0,
                directResources
              );
              if (bucket === 'texture') {
                const viewGen = table._liveResourceGenerations.textureView.get(slotEntry.handle);
                if (viewGen !== undefined) {
                  appendStampOnTable(
                    table,
                    stamps,
                    seenKeys,
                    'textureView',
                    slotEntry.handle,
                    viewGen,
                    directResources
                  );
                }
              }
            } else {
              // Generic slot kind: resolve underlying resource to stamp its actual generation.
              const resolvedObj =
                typeof table._resolveSlotEntry === 'function'
                  ? table._resolveSlotEntry(slotEntry)
                  : undefined;
              if (resolvedObj && typeof resolvedObj === 'object') {
                if (requireLive && resolvedObj.destroyed === true) {
                  return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
                }
                directResources.push(resolvedObj);
                if (table._objectOrigin !== null) {
                  const origin = table._objectOrigin.get(resolvedObj);
                  if (origin !== undefined) {
                    if (
                      requireLive &&
                      !isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)
                    ) {
                      return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
                    }
                    appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
                    if (origin.parentTextureHandle !== undefined) {
                      appendStampOnTable(
                        table,
                        stamps,
                        seenKeys,
                        'texture',
                        origin.parentTextureHandle,
                        origin.parentTextureGeneration,
                        null
                      );
                    }
                  }
                }
              } else if (requireLive) {
                table._missingLookups += 1;
                return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
              }
            }
          }
          continue;
        }

        if (ref.handle !== undefined || ref.id !== undefined || ref.resourceId !== undefined) {
          const handle =
            ref.handle !== undefined
              ? ref.handle
              : ref.id !== undefined
                ? ref.id
                : ref.resourceId;
          const bucket = normalizeGenerationBucketFast(ref.kind);
          if (bucket !== null && typeof handle === 'number') {
            const explicitGen = typeof ref.generation === 'number' ? ref.generation : undefined;
            const liveGen = table._liveResourceGenerations[bucket].get(handle);
            if (requireLive && (liveGen === undefined || (explicitGen !== undefined && explicitGen !== liveGen))) {
              table._missingLookups += 1;
              return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
            }
            const gen = explicitGen !== undefined ? explicitGen : liveGen !== undefined ? liveGen : 0;
            appendStampOnTable(table, stamps, seenKeys, bucket, handle, gen, directResources);
            if (bucket === 'texture') {
              const viewGen = table._liveResourceGenerations.textureView.get(handle);
              if (viewGen !== undefined) {
                appendStampOnTable(table, stamps, seenKeys, 'textureView', handle, viewGen, directResources);
              }
            }
            continue;
          }
        }

        // Direct GPU resource object (or { buffer } binding wrapper).
        const targetObj = ref.buffer && typeof ref.buffer === 'object' ? ref.buffer : ref;
        if (requireLive && targetObj.destroyed === true) {
          return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
        }
        directResources.push(targetObj);
        if (table._objectOrigin !== null) {
          const origin = table._objectOrigin.get(targetObj);
          if (origin !== undefined) {
            if (
              requireLive &&
              !isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)
            ) {
              return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
            }
            if (
              requireLive &&
              origin.parentTextureHandle !== undefined &&
              !isResourceGenerationCurrentOnTable(
                table,
                'texture',
                origin.parentTextureHandle,
                origin.parentTextureGeneration
              )
            ) {
              return { ok: false, stamps: EMPTY_VIEW_FORMATS, directResources: EMPTY_VIEW_FORMATS, slotSnapshot: null };
            }
            appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
            if (origin.parentTextureHandle !== undefined) {
              appendStampOnTable(
                table,
                stamps,
                seenKeys,
                'texture',
                origin.parentTextureHandle,
                origin.parentTextureGeneration,
                null
              );
            }
          }
        }
      }
    }

    const slotSnapshot =
      slotIndices !== null && slotIndices.length > 0 ? table.captureSlotVersions(slotIndices) : null;
    return { ok: true, stamps, directResources, slotSnapshot };
  }

  function storeBindGroupEntryRecordOnTable(
    table,
    cacheKey,
    bindGroup,
    stamps,
    directResources,
    slotSnapshot
  ) {
    if (table._maxBindGroups === 0) {
      return null;
    }

    const existing = table._bindGroupCache.get(cacheKey);
    if (existing !== undefined) {
      unlinkBindGroupLruOnTable(table, existing);
      detachFastBgSlotOnTable(table, existing);
      if (Array.isArray(existing.stamps)) {
        removeBindGroupResourceRefsOnTable(table, cacheKey, existing.stamps);
      }
      if (existing.slotSnapshot) {
        removeBindGroupSlotRefsOnTable(table, cacheKey, existing.slotSnapshot);
      }
      clearBindGroupEntryRefs(existing);
      table._bindGroupCache.delete(cacheKey);
    } else {
      while (table._bindGroupCache.size >= table._maxBindGroups) {
        const oldestEntry = table._lruTail;
        if (oldestEntry === null) break;
        evictBindGroupEntryOnTable(table, oldestEntry.key, oldestEntry, 'lru');
      }
    }

    const entry = {
      key: cacheKey,
      bindGroup,
      stamps,
      directResources,
      slotSnapshot,
      fastSlotIndex: -1,
      evicted: false,
      _prev: null,
      _next: null,
    };
    table._bindGroupCache.set(cacheKey, entry);
    pushHeadBindGroupLruOnTable(table, entry);
    addBindGroupResourceRefsOnTable(table, cacheKey, stamps);
    if (slotSnapshot) {
      addBindGroupSlotRefsOnTable(table, cacheKey, slotSnapshot);
    }
    return entry;
  }

  function setBindGroupOnTable(table, key, bindGroup, resourceRefs = []) {
    if (key === null || key === undefined) {
      throw new TypeError('ResourceTable setBindGroup requires a non-null cache key');
    }
    if (!bindGroup || typeof bindGroup !== 'object') {
      throw new TypeError('ResourceTable setBindGroup requires a bindGroup object');
    }
    const cacheKey = typeof key === 'string' ? key : String(key);
    const normalized = normalizeBindGroupStampsOnTable(table, resourceRefs, false);
    return (
      storeBindGroupEntryRecordOnTable(
        table,
        cacheKey,
        bindGroup,
        normalized.stamps,
        normalized.directResources,
        normalized.slotSnapshot
      ) !== null
    );
  }

  function getBindGroupOnTable(table, key) {
    if (key === null || key === undefined) {
      table._bindGroupMisses += 1;
      return undefined;
    }
    const cacheKey = typeof key === 'string' ? key : String(key);
    const entry = table._bindGroupCache.get(cacheKey);
    if (entry === undefined) {
      table._bindGroupMisses += 1;
      return undefined;
    }
    if (!isBindGroupEntryValidOnTable(table, entry)) {
      evictBindGroupEntryOnTable(table, cacheKey, entry, 'stale');
      table._bindGroupMisses += 1;
      return undefined;
    }
    touchBindGroupLruOnTable(table, cacheKey, entry);
    table._bindGroupHits += 1;
    return entry.bindGroup;
  }

  function hasBindGroupOnTable(table, key) {
    if (key === null || key === undefined) {
      return false;
    }
    const cacheKey = typeof key === 'string' ? key : String(key);
    const entry = table._bindGroupCache.get(cacheKey);
    return entry !== undefined && isBindGroupEntryValidOnTable(table, entry);
  }

  function getBindGroupMetaOnTable(table, key) {
    if (key === null || key === undefined) {
      return undefined;
    }
    const cacheKey = typeof key === 'string' ? key : String(key);
    const entry = table._bindGroupCache.get(cacheKey);
    if (entry === undefined) {
      return undefined;
    }
    return {
      key: cacheKey,
      stamps: entry.stamps.map((s) => ({
        kind: s.kind,
        handle: s.handle,
        generation: s.generation,
      })),
      valid: isBindGroupEntryValidOnTable(table, entry),
    };
  }

  function deleteBindGroupOnTable(table, key) {
    if (key === null || key === undefined) {
      return false;
    }
    const cacheKey = typeof key === 'string' ? key : String(key);
    const entry = table._bindGroupCache.get(cacheKey);
    if (entry === undefined) {
      return false;
    }
    return evictBindGroupEntryOnTable(table, cacheKey, entry, 'explicit');
  }

  function clearBindGroupsOnTable(table) {
    const count = table._bindGroupCache.size;
    if (table._fastBgSlots !== null) {
      for (let i = 0; i < table._fastBgSlots.length; i += 1) {
        const slot = table._fastBgSlots[i];
        if (slot !== null && slot.occupied) {
          if (slot.cacheEntry !== null) {
            slot.cacheEntry.evicted = true;
            slot.cacheEntry.fastSlotIndex = -1;
          }
          slot.occupied = false;
          slot.cacheEntry = null;
          slot.cacheKey = null;
        }
      }
    }
    if (count > 0) {
      for (let cur = table._lruHead; cur !== null; ) {
        const next = cur._next;
        cur.evicted = true;
        cur.fastSlotIndex = -1;
        cur._prev = null;
        cur._next = null;
        clearBindGroupEntryRefs(cur);
        cur = next;
      }
      table._bindGroupCache.clear();
    }
    table._lruHead = null;
    table._lruTail = null;
    table._bindGroupMruKey = null;
    table._bindGroupResourceRefs.clear();
    if (table._bindGroupRefsByBucket) {
      table._bindGroupRefsByBucket.buffer.clear();
      table._bindGroupRefsByBucket.texture.clear();
      table._bindGroupRefsByBucket.textureView.clear();
      table._bindGroupRefsByBucket.sampler.clear();
      table._bindGroupRefsByBucket.shaderModule.clear();
    }
    if (table._bindGroupRefsBySlot) {
      table._bindGroupRefsBySlot.clear();
    }
    return count;
  }

  function evictStaleBindGroupsOnTable(table) {
    if (table._bindGroupCache.size === 0) {
      return 0;
    }
    let evicted = 0;
    for (let cur = table._lruHead; cur !== null; ) {
      const next = cur._next;
      if (!isBindGroupEntryValidOnTable(table, cur)) {
        if (evictBindGroupEntryOnTable(table, cur.key, cur, 'stale')) {
          evicted += 1;
        }
      }
      cur = next;
    }
    return evicted;
  }

  function resolveBindGroupEntriesOnTable(table, rawEntries, rawSlots, needEntriesKey = true) {
    const isSlotsOnly = !Array.isArray(rawEntries) && Array.isArray(rawSlots);
    let sorted;
    if (Array.isArray(rawEntries)) {
      let needsSort = false;
      let prevBinding = -Infinity;
      for (let i = 0; i < rawEntries.length; i += 1) {
        const item = rawEntries[i];
        const b =
          item && typeof item === 'object' && item.binding !== undefined
            ? Number(item.binding)
            : 0;
        if (b < prevBinding) {
          needsSort = true;
          break;
        }
        prevBinding = b;
      }
      if (needsSort) {
        sorted = rawEntries
          .slice()
          .sort(
            (a, b) =>
              (a && a.binding !== undefined ? Number(a.binding) : 0) -
              (b && b.binding !== undefined ? Number(b.binding) : 0)
          );
      } else {
        sorted = rawEntries;
      }
    } else if (isSlotsOnly) {
      sorted = rawSlots;
    } else {
      sorted = EMPTY_VIEW_FORMATS;
    }
    const len = sorted.length;
    const gpuEntries = new Array(len);
    const stamps = [];
    const seenKeys = len > 16 ? new Set() : null;
    const directResources = [];
    let slotIndices = null;
    const buildKey = needEntriesKey !== false;
    let entriesKey = '';

    for (let i = 0; i < len; i += 1) {
      let item = null;
      let binding;
      let slotIdx;

      if (isSlotsOnly) {
        binding = i;
        slotIdx = sorted[i];
      } else {
        item = sorted[i];
        if (!item || typeof item !== 'object') {
          return { ok: false, reason: 'invalid_entry' };
        }
        if (item.binding === undefined) {
          binding = 0;
        } else {
          binding = Number(item.binding);
          if (!Number.isInteger(binding) || binding < 0 || binding > 0xffffffff) {
            return { ok: false, reason: 'invalid_binding' };
          }
        }
        slotIdx = item.slot;
      }

      // Mode 1: ResourceTable slot index.
      if (slotIdx !== undefined) {
        if (!isValidSlotIndex(slotIdx, table._maxSlots)) {
          table._missingLookups += 1;
          return { ok: false, reason: 'missing_slot', id: typeof slotIdx === 'number' ? slotIdx : -1 };
        }
        const slotEntry = table._getSlotEntry(slotIdx);
        if (!slotEntry || !slotEntry.bound) {
          table._missingLookups += 1;
          return { ok: false, reason: 'missing_slot', id: slotIdx };
        }
        const bgEntry = table.getBindGroupEntry(binding, slotIdx);
        if (!bgEntry) {
          return { ok: false, reason: 'missing_slot_resource', id: slotIdx };
        }
        const resolvedObj =
          bgEntry.resource && bgEntry.resource.buffer ? bgEntry.resource.buffer : bgEntry.resource;
        if (
          !resolvedObj ||
          resolvedObj.destroyed === true ||
          (resolvedObj.texture && resolvedObj.texture.destroyed === true)
        ) {
          return { ok: false, reason: 'destroyed_resource', id: slotIdx };
        }
        if (slotIndices === null) {
          slotIndices = [];
        }
        slotIndices.push(slotIdx);
        directResources.push(resolvedObj);
        if (slotEntry.handle !== null) {
          const bucket = normalizeGenerationBucketFast(slotEntry.kind);
          if (bucket !== null) {
            const liveGen = table._liveResourceGenerations[bucket].get(slotEntry.handle);
            if (liveGen === undefined) {
              return { ok: false, reason: 'destroyed_resource', id: slotEntry.handle };
            }
            appendStampOnTable(table, stamps, seenKeys, bucket, slotEntry.handle, liveGen, directResources);
            if (bucket === 'texture') {
              const viewGen = table._liveResourceGenerations.textureView.get(slotEntry.handle);
              if (viewGen !== undefined) {
                appendStampOnTable(
                  table,
                  stamps,
                  seenKeys,
                  'textureView',
                  slotEntry.handle,
                  viewGen,
                  directResources
                );
              }
            }
          } else if (table._objectOrigin !== null) {
            const origin = table._objectOrigin.get(resolvedObj);
            if (origin !== undefined) {
              if (!isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)) {
                return { ok: false, reason: 'stale_resource', id: origin.handle };
              }
              appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
              if (origin.parentTextureHandle !== undefined) {
                appendStampOnTable(
                  table,
                  stamps,
                  seenKeys,
                  'texture',
                  origin.parentTextureHandle,
                  origin.parentTextureGeneration,
                  null
                );
              }
            }
          }
        } else if (table._objectOrigin !== null) {
          const origin = table._objectOrigin.get(resolvedObj);
          if (origin !== undefined) {
            if (!isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)) {
              return { ok: false, reason: 'stale_resource', id: origin.handle };
            }
            appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
          }
        }
        gpuEntries[i] = bgEntry;
        if (buildKey) {
          if (i > 0) entriesKey += '|';
          entriesKey += `${binding}:slot:${slotIdx}:${slotEntry.kind}:${slotEntry.handle !== null ? slotEntry.handle : getExternalObjectIdOnTable(table, resolvedObj)}:${slotEntry.offset}:${slotEntry.size !== undefined ? slotEntry.size : -1}`;
        }
        continue;
      }

      // Mode 2: ResourceTable handle descriptor ({ binding, kind, handle, offset?, size? }).
      if (item.handle !== undefined || item.id !== undefined || item.resourceId !== undefined) {
        const handle =
          item.handle !== undefined
            ? item.handle
            : item.id !== undefined
              ? item.id
              : item.resourceId;
        const bucket = normalizeGenerationBucketFast(item.kind);
        if (bucket === null || typeof handle !== 'number') {
          return { ok: false, reason: 'invalid_handle_entry', id: handle };
        }
        const liveGen = table._liveResourceGenerations[bucket].get(handle);
        if (liveGen === undefined) {
          table._missingLookups += 1;
          return { ok: false, reason: 'missing_resource', id: handle };
        }

        if (bucket === 'buffer') {
          let buf = table.buffers.get(handle);
          if (
            buf === undefined &&
            table._deferredBuffers &&
            table._deferredBuffers.size > 0 &&
            typeof table.materializeBuffer === 'function'
          ) {
            buf = table.materializeBuffer(handle);
          }
          if (!buf || buf.destroyed === true) {
            invalidateBindGroupsForResourceOnTable(table, 'buffer', handle);
            table._missingLookups += 1;
            return { ok: false, reason: 'destroyed_buffer', id: handle };
          }
          const numOff = item.offset !== undefined ? Number(item.offset) : NaN;
          const offset = Number.isFinite(numOff) ? Math.max(0, Math.floor(numOff)) : 0;
          const numSz = item.size !== undefined ? Number(item.size) : NaN;
          const size = Number.isFinite(numSz) ? Math.max(0, Math.floor(numSz)) : undefined;
          const bufBinding = { buffer: buf, offset };
          if (size !== undefined) {
            bufBinding.size = size;
          }
          gpuEntries[i] = { binding, resource: bufBinding };
          appendStampOnTable(table, stamps, seenKeys, 'buffer', handle, liveGen, directResources);
          if (buildKey) {
            if (i > 0) entriesKey += '|';
            entriesKey += `${binding}:buffer:${handle}:${offset}:${size !== undefined ? size : -1}`;
          }
          continue;
        }

        if (bucket === 'texture' || bucket === 'textureView') {
          const view = table.textureViews.get(handle);
          const parentTexId =
            bucket === 'texture' ? handle : table._textureViewParents.get(handle);
          const parentTex = parentTexId !== undefined ? table.textures.get(parentTexId) : undefined;
          if (
            !view ||
            view.destroyed === true ||
            (view.texture && view.texture.destroyed === true) ||
            (parentTexId !== undefined && (!parentTex || parentTex.destroyed === true))
          ) {
            if (parentTexId !== undefined) {
              invalidateBindGroupsForResourceOnTable(table, 'texture', parentTexId);
            } else {
              invalidateBindGroupsForResourceOnTable(table, bucket, handle);
            }
            table._missingLookups += 1;
            return { ok: false, reason: 'destroyed_texture', id: handle };
          }
          if (parentTexId !== undefined && !table._liveResourceGenerations.texture.has(parentTexId)) {
            invalidateBindGroupsForResourceOnTable(table, 'texture', parentTexId);
            table._missingLookups += 1;
            return { ok: false, reason: 'destroyed_texture', id: parentTexId };
          }
          gpuEntries[i] = { binding, resource: view };
          appendStampOnTable(table, stamps, seenKeys, bucket, handle, liveGen, directResources);
          if (bucket === 'texture') {
            const viewGen = table._liveResourceGenerations.textureView.get(handle);
            if (viewGen !== undefined) {
              appendStampOnTable(table, stamps, seenKeys, 'textureView', handle, viewGen, directResources);
            }
          }
          if (buildKey) {
            if (i > 0) entriesKey += '|';
            entriesKey += `${binding}:${bucket}:${handle}`;
          }
          continue;
        }

        if (bucket === 'sampler') {
          const sampler = table.samplers.get(handle);
          if (!sampler || sampler.destroyed === true) {
            invalidateBindGroupsForResourceOnTable(table, 'sampler', handle);
            table._missingLookups += 1;
            return { ok: false, reason: 'destroyed_sampler', id: handle };
          }
          gpuEntries[i] = { binding, resource: sampler };
          appendStampOnTable(table, stamps, seenKeys, 'sampler', handle, liveGen, directResources);
          if (buildKey) {
            if (i > 0) entriesKey += '|';
            entriesKey += `${binding}:sampler:${handle}`;
          }
          continue;
        }
      }

      // Mode 3: Direct WebGPU GPUBindGroupEntry ({ binding, resource }).
      const resource = item.resource;
      if (!resource || typeof resource !== 'object') {
        return { ok: false, reason: 'missing_direct_resource' };
      }
      const isBufferBinding = Boolean(resource.buffer && typeof resource.buffer === 'object');
      const targetObj = isBufferBinding ? resource.buffer : resource;
      const origin = table._objectOrigin !== null ? table._objectOrigin.get(targetObj) : undefined;
      if (
        targetObj.destroyed === true ||
        resource.destroyed === true ||
        (targetObj.texture && targetObj.texture.destroyed === true) ||
        (resource.texture && resource.texture.destroyed === true)
      ) {
        if (origin !== undefined) {
          invalidateBindGroupsForResourceOnTable(table, origin.kind, origin.handle);
        } else {
          evictStaleBindGroupsOnTable(table);
        }
        return { ok: false, reason: 'destroyed_direct_resource' };
      }

      if (origin !== undefined) {
        if (!isResourceGenerationCurrentOnTable(table, origin.kind, origin.handle, origin.generation)) {
          invalidateBindGroupsForResourceOnTable(table, origin.kind, origin.handle);
          return { ok: false, reason: 'stale_direct_resource', id: origin.handle };
        }
        if (origin.parentTextureHandle !== undefined) {
          if (
            !isResourceGenerationCurrentOnTable(
              table,
              'texture',
              origin.parentTextureHandle,
              origin.parentTextureGeneration
            )
          ) {
            invalidateBindGroupsForResourceOnTable(table, 'texture', origin.parentTextureHandle);
            return { ok: false, reason: 'stale_direct_texture', id: origin.parentTextureHandle };
          }
          const parentTex = table.textures.get(origin.parentTextureHandle);
          if (parentTex && parentTex.destroyed === true) {
            invalidateBindGroupsForResourceOnTable(table, 'texture', origin.parentTextureHandle);
            return { ok: false, reason: 'destroyed_direct_texture', id: origin.parentTextureHandle };
          }
          if (parentTex) {
            directResources.push(parentTex);
          }
        }
        appendStampOnTable(table, stamps, seenKeys, origin.kind, origin.handle, origin.generation, null);
        if (origin.parentTextureHandle !== undefined) {
          appendStampOnTable(
            table,
            stamps,
            seenKeys,
            'texture',
            origin.parentTextureHandle,
            origin.parentTextureGeneration,
            null
          );
        }
        directResources.push(targetObj);
        if (buildKey) {
          if (i > 0) entriesKey += '|';
          if (isBufferBinding) {
            const offset = resource.offset !== undefined ? Math.max(0, Math.floor(Number(resource.offset))) : 0;
            const size = resource.size !== undefined ? Math.max(0, Math.floor(Number(resource.size))) : -1;
            entriesKey += `${binding}:${origin.kind}:${origin.handle}:${offset}:${size}`;
          } else {
            entriesKey += `${binding}:${origin.kind}:${origin.handle}`;
          }
        }
      } else {
        directResources.push(targetObj);
        if (buildKey) {
          const extId = getExternalObjectIdOnTable(table, targetObj);
          if (i > 0) entriesKey += '|';
          if (isBufferBinding) {
            const offset = resource.offset !== undefined ? Math.max(0, Math.floor(Number(resource.offset))) : 0;
            const size = resource.size !== undefined ? Math.max(0, Math.floor(Number(resource.size))) : -1;
            entriesKey += `${binding}:ext:${extId}:${offset}:${size}`;
          } else {
            entriesKey += `${binding}:ext:${extId}`;
          }
        }
      }
      gpuEntries[i] = { binding, resource };
    }

    const slotSnapshot =
      slotIndices !== null && slotIndices.length > 0 ? table.captureSlotVersions(slotIndices) : null;
    return {
      ok: true,
      gpuEntries,
      stamps,
      directResources,
      slotSnapshot,
      entriesKey,
    };
  }

  function isSlotEntryLiveForFastProbeOnTable(table, slotEntry) {
    if (slotEntry.resource !== null) {
      if (
        slotEntry.resource.destroyed === true ||
        (slotEntry.resource.texture && slotEntry.resource.texture.destroyed === true)
      ) {
        return false;
      }
      if (table._objectOrigin !== null) {
        const origin = table._objectOrigin.get(slotEntry.resource);
        if (origin !== undefined) {
          const liveMap = table._liveResourceGenerations[origin.kind];
          if (!liveMap || liveMap.get(origin.handle) !== origin.generation) {
            return false;
          }
          if (origin.parentTextureHandle !== undefined) {
            if (
              table._liveResourceGenerations.texture.get(origin.parentTextureHandle) !==
              origin.parentTextureGeneration
            ) {
              return false;
            }
            const parentTex = table.textures.get(origin.parentTextureHandle);
            if (parentTex && parentTex.destroyed === true) {
              return false;
            }
          }
        }
      }
      return true;
    }
    if (slotEntry.handle === null) {
      return false;
    }
    const bucket = normalizeGenerationBucketFast(slotEntry.kind);
    if (bucket === null) {
      return false;
    }
    if (!table._liveResourceGenerations[bucket].has(slotEntry.handle)) {
      return false;
    }
    if (bucket === 'buffer') {
      const buf = table.buffers.get(slotEntry.handle);
      return Boolean(buf && buf.destroyed !== true);
    }
    if (bucket === 'texture') {
      const tex = table.textures.get(slotEntry.handle);
      const view = table.textureViews.get(slotEntry.handle);
      if (
        !tex ||
        tex.destroyed === true ||
        (view && (view.destroyed === true || (view.texture && view.texture.destroyed === true)))
      ) {
        return false;
      }
      if (slotEntry.cachedView && slotEntry.cachedView.destroyed === true) {
        return false;
      }
      const hasCustomView =
        slotEntry.format !== undefined ||
        slotEntry.dimension !== undefined ||
        slotEntry.aspect !== undefined ||
        slotEntry.baseMipLevel !== 0 ||
        slotEntry.mipLevelCount !== undefined ||
        slotEntry.baseArrayLayer !== 0 ||
        slotEntry.arrayLayerCount !== undefined ||
        slotEntry.usage !== undefined;
      return Boolean(view || hasCustomView);
    }
    if (bucket === 'textureView') {
      const view = table.textureViews.get(slotEntry.handle);
      if (!view || view.destroyed === true || (view.texture && view.texture.destroyed === true)) {
        return false;
      }
      const parentTexId = table._textureViewParents.get(slotEntry.handle);
      if (parentTexId !== undefined) {
        if (!table._liveResourceGenerations.texture.has(parentTexId)) {
          return false;
        }
        const parentTex = table.textures.get(parentTexId);
        if (!parentTex || parentTex.destroyed === true) {
          return false;
        }
      }
      if (slotEntry.cachedView && slotEntry.cachedView.destroyed === true) {
        return false;
      }
      return true;
    }
    if (bucket === 'sampler') {
      const sampler = table.samplers.get(slotEntry.handle);
      return Boolean(sampler && sampler.destroyed !== true);
    }
    return false;
  }

  function extractFastBindGroupProbeOnTable(table, entries, slots) {
    const isSlotsOnly = entries === null && Array.isArray(slots);
    const list = isSlotsOnly ? slots : Array.isArray(entries) ? entries : null;
    if (list === null) {
      return -1;
    }
    const count = list.length;
    if (count > table._probeMaxEntries) {
      return -1;
    }

    const bindings = table._probeBindings;
    const kinds = table._probeKinds;
    const handles = table._probeHandles;
    const generations = table._probeGenerations;
    const offsets = table._probeOffsets;
    const sizes = table._probeSizes;

    let needsSort = false;
    let prevBinding = -1;

    for (let i = 0; i < count; i += 1) {
      let binding;
      if (isSlotsOnly) {
        binding = i;
        const slotIdx = list[i];
        if (!isValidSlotIndex(slotIdx, table._maxSlots)) {
          return -1;
        }
        const slotEntry = table._getSlotEntry(slotIdx);
        if (!slotEntry || !slotEntry.bound || slotEntry.version > 0xffffffff) {
          return -1;
        }
        if (!isSlotEntryLiveForFastProbeOnTable(table, slotEntry)) {
          return -1;
        }
        bindings[i] = binding;
        kinds[i] = BG_KIND_SLOT;
        handles[i] = slotIdx;
        generations[i] = slotEntry.version;
        offsets[i] = slotEntry.offset;
        sizes[i] = slotEntry.size !== undefined ? slotEntry.size : -1;
      } else {
        const item = list[i];
        if (!item || typeof item !== 'object') {
          return -1;
        }
        const rawBinding = item.binding;
        if (rawBinding === undefined) {
          binding = 0;
        } else {
          binding = Number(rawBinding);
          if (!Number.isInteger(binding) || binding < 0 || binding > 0xffffffff) {
            return -1;
          }
        }

        if (item.slot !== undefined) {
          const slotIdx = item.slot;
          if (!isValidSlotIndex(slotIdx, table._maxSlots)) {
            return -1;
          }
          const slotEntry = table._getSlotEntry(slotIdx);
          if (!slotEntry || !slotEntry.bound || slotEntry.version > 0xffffffff) {
            return -1;
          }
          if (!isSlotEntryLiveForFastProbeOnTable(table, slotEntry)) {
            return -1;
          }
          bindings[i] = binding;
          kinds[i] = BG_KIND_SLOT;
          handles[i] = slotIdx;
          generations[i] = slotEntry.version;
          offsets[i] = slotEntry.offset;
          sizes[i] = slotEntry.size !== undefined ? slotEntry.size : -1;
        } else if (
          item.handle !== undefined ||
          item.id !== undefined ||
          item.resourceId !== undefined
        ) {
          const handle =
            item.handle !== undefined
              ? item.handle
              : item.id !== undefined
                ? item.id
                : item.resourceId;
          const bucket = normalizeGenerationBucketFast(item.kind);
          if (
            bucket === null ||
            typeof handle !== 'number' ||
            !Number.isInteger(handle) ||
            handle < 0 ||
            handle > 0xffffffff
          ) {
            return -1;
          }
          const liveGen = table._liveResourceGenerations[bucket].get(handle);
          if (liveGen === undefined || liveGen > 0xffffffff) {
            return -1;
          }

          if (bucket === 'buffer') {
            const buf = table.buffers.get(handle);
            if (!buf || buf.destroyed === true) {
              return -1;
            }
            const rawOff = item.offset;
            const offset =
              rawOff !== undefined && Number.isFinite(Number(rawOff))
                ? Math.max(0, Math.floor(Number(rawOff)))
                : 0;
            const rawSz = item.size;
            const size =
              rawSz !== undefined && Number.isFinite(Number(rawSz))
                ? Math.max(0, Math.floor(Number(rawSz)))
                : -1;
            bindings[i] = binding;
            kinds[i] = BG_KIND_BUFFER;
            handles[i] = handle;
            generations[i] = liveGen;
            offsets[i] = offset;
            sizes[i] = size;
          } else if (bucket === 'texture') {
            const view = table.textureViews.get(handle);
            const tex = table.textures.get(handle);
            if (
              !tex ||
              tex.destroyed === true ||
              !view ||
              view.destroyed === true ||
              (view.texture && view.texture.destroyed === true)
            ) {
              return -1;
            }
            const viewGen = table._liveResourceGenerations.textureView.get(handle);
            const effGen = viewGen !== undefined ? viewGen : liveGen;
            if (effGen > 0xffffffff) {
              return -1;
            }
            bindings[i] = binding;
            kinds[i] = BG_KIND_TEXTURE;
            handles[i] = handle;
            generations[i] = effGen;
            offsets[i] = 0;
            sizes[i] = -1;
          } else if (bucket === 'textureView') {
            const view = table.textureViews.get(handle);
            const parentTexId = table._textureViewParents.get(handle);
            const parentTex =
              parentTexId !== undefined ? table.textures.get(parentTexId) : undefined;
            if (
              !view ||
              view.destroyed === true ||
              (view.texture && view.texture.destroyed === true) ||
              (parentTexId !== undefined && (!parentTex || parentTex.destroyed === true))
            ) {
              return -1;
            }
            if (parentTexId !== undefined && !table._liveResourceGenerations.texture.has(parentTexId)) {
              return -1;
            }
            bindings[i] = binding;
            kinds[i] = BG_KIND_TEXTURE_VIEW;
            handles[i] = handle;
            generations[i] = liveGen;
            offsets[i] = 0;
            sizes[i] = -1;
          } else if (bucket === 'sampler') {
            const sampler = table.samplers.get(handle);
            if (!sampler || sampler.destroyed === true) {
              return -1;
            }
            bindings[i] = binding;
            kinds[i] = BG_KIND_SAMPLER;
            handles[i] = handle;
            generations[i] = liveGen;
            offsets[i] = 0;
            sizes[i] = -1;
          } else {
            return -1;
          }
        } else {
          const resource = item.resource;
          if (!resource || typeof resource !== 'object') {
            return -1;
          }
          const isBufferBinding = Boolean(resource.buffer && typeof resource.buffer === 'object');
          const targetObj = isBufferBinding ? resource.buffer : resource;
          if (
            targetObj.destroyed === true ||
            resource.destroyed === true ||
            (targetObj.texture && targetObj.texture.destroyed === true) ||
            (resource.texture && resource.texture.destroyed === true)
          ) {
            return -1;
          }
          const origin = table._objectOrigin !== null ? table._objectOrigin.get(targetObj) : undefined;
          if (origin !== undefined) {
            const liveMap = table._liveResourceGenerations[origin.kind];
            if (!liveMap || liveMap.get(origin.handle) !== origin.generation) {
              return -1;
            }
            if (
              origin.handle < 0 ||
              origin.handle > 0xffffffff ||
              origin.generation > 0xffffffff
            ) {
              return -1;
            }
            if (origin.parentTextureHandle !== undefined) {
              if (
                table._liveResourceGenerations.texture.get(origin.parentTextureHandle) !==
                origin.parentTextureGeneration
              ) {
                return -1;
              }
              const parentTex = table.textures.get(origin.parentTextureHandle);
              if (parentTex && parentTex.destroyed === true) {
                return -1;
              }
            }
            let kindCode = 0;
            if (origin.kind === 'buffer') kindCode = BG_KIND_BUFFER;
            else if (origin.kind === 'texture') kindCode = BG_KIND_TEXTURE;
            else if (origin.kind === 'textureView') kindCode = BG_KIND_TEXTURE_VIEW;
            else if (origin.kind === 'sampler') kindCode = BG_KIND_SAMPLER;
            else return -1;

            bindings[i] = binding;
            kinds[i] = kindCode;
            handles[i] = origin.handle;
            generations[i] = origin.generation;
            if (isBufferBinding) {
              const rawOff = resource.offset;
              offsets[i] =
                rawOff !== undefined && Number.isFinite(Number(rawOff))
                  ? Math.max(0, Math.floor(Number(rawOff)))
                  : 0;
              const rawSz = resource.size;
              sizes[i] =
                rawSz !== undefined && Number.isFinite(Number(rawSz))
                  ? Math.max(0, Math.floor(Number(rawSz)))
                  : -1;
            } else {
              offsets[i] = 0;
              sizes[i] = -1;
            }
          } else {
            const extId = getExternalObjectIdOnTable(table, targetObj);
            if (extId <= 0 || extId > 0xffffffff) {
              return -1;
            }
            bindings[i] = binding;
            kinds[i] = isBufferBinding ? BG_KIND_EXT_BUFFER : BG_KIND_EXT_OBJECT;
            handles[i] = extId;
            generations[i] = 0;
            if (isBufferBinding) {
              const rawOff = resource.offset;
              offsets[i] =
                rawOff !== undefined && Number.isFinite(Number(rawOff))
                  ? Math.max(0, Math.floor(Number(rawOff)))
                  : 0;
              const rawSz = resource.size;
              sizes[i] =
                rawSz !== undefined && Number.isFinite(Number(rawSz))
                  ? Math.max(0, Math.floor(Number(rawSz)))
                  : -1;
            } else {
              offsets[i] = 0;
              sizes[i] = -1;
            }
          }
        }
      }

      if (binding < prevBinding) {
        needsSort = true;
      }
      prevBinding = binding;
    }

    if (needsSort) {
      for (let i = 1; i < count; i += 1) {
        const b = bindings[i];
        const k = kinds[i];
        const h = handles[i];
        const g = generations[i];
        const off = offsets[i];
        const sz = sizes[i];
        let j = i - 1;
        while (j >= 0 && bindings[j] > b) {
          bindings[j + 1] = bindings[j];
          kinds[j + 1] = kinds[j];
          handles[j + 1] = handles[j];
          generations[j + 1] = generations[j];
          offsets[j + 1] = offsets[j];
          sizes[j + 1] = sizes[j];
          j -= 1;
        }
        bindings[j + 1] = b;
        kinds[j + 1] = k;
        handles[j + 1] = h;
        generations[j + 1] = g;
        offsets[j + 1] = off;
        sizes[j + 1] = sz;
      }
    }

    return count;
  }

  function hashFastProbeOnTable(table, layoutId, entryCount) {
    const pair = table._probeHashPair;
    if (table._bindGroupHashFn !== null) {
      pair[0] = 0;
      pair[1] = 0;
      const customHash = table._bindGroupHashFn(
        layoutId,
        entryCount,
        table._probeBindings,
        table._probeHandles,
        table._probeGenerations,
        pair,
        table._probeKinds,
        table._probeOffsets,
        table._probeSizes
      );
      if (
        pair[0] === 0 &&
        pair[1] === 0 &&
        typeof customHash === 'number' &&
        Number.isFinite(customHash)
      ) {
        pair[0] = customHash >>> 0;
        pair[1] = customHash > 0xffffffff ? Math.floor(customHash / TWO_POW_32) >>> 0 : 0;
      }
      return;
    }
    const hashFn = codecMod
      ? codecMod.computeBindGroupHashFast
      : getCodec().computeBindGroupHashFast;
    hashFn(
      layoutId,
      entryCount,
      table._probeBindings,
      table._probeHandles,
      table._probeGenerations,
      pair,
      table._probeKinds,
      table._probeOffsets,
      table._probeSizes
    );
  }

  function fastSlotMatchesProbeOnTable(table, slot, layoutId, entryCount) {
    if (slot.layoutId !== layoutId || slot.entryCount !== entryCount) {
      return false;
    }
    const bA = slot.bindings;
    const kA = slot.kinds;
    const hA = slot.handles;
    const gA = slot.generations;
    const oA = slot.offsets;
    const sA = slot.sizes;
    const bB = table._probeBindings;
    const kB = table._probeKinds;
    const hB = table._probeHandles;
    const gB = table._probeGenerations;
    const oB = table._probeOffsets;
    const sB = table._probeSizes;
    for (let i = 0; i < entryCount; i += 1) {
      if (
        bA[i] !== bB[i] ||
        hA[i] !== hB[i] ||
        gA[i] !== gB[i] ||
        kA[i] !== kB[i] ||
        oA[i] !== oB[i] ||
        sA[i] !== sB[i]
      ) {
        return false;
      }
    }
    return true;
  }

  function probeFastBindGroupCacheOnTable(table, layoutId, entryCount) {
    if (table._fastBgSlots === null) {
      return null;
    }
    table._probeEpoch = (table._probeEpoch + 1) >>> 0;
    hashFastProbeOnTable(table, layoutId, entryCount);
    table._zeroAllocKeyProbes += 1;

    const hashLo = table._probeHashPair[0];
    const hashHi = table._probeHashPair[1];
    const mask = table._fastBgMask;
    const start = hashLo & mask;
    const slots = table._fastBgSlots;
    const probeLimit = Math.min(FAST_BIND_GROUP_PROBE_WINDOW, table._fastBgBucketCount);

    for (let p = 0; p < probeLimit; p += 1) {
      const idx = (start + p) & mask;
      const slot = slots[idx];
      if (slot === null || !slot.occupied) {
        continue;
      }
      if (slot.hashLo !== hashLo || slot.hashHi !== hashHi) {
        continue;
      }
      if (!fastSlotMatchesProbeOnTable(table, slot, layoutId, entryCount)) {
        table._hashCollisions += 1;
        continue;
      }
      const entry = slot.cacheEntry;
      if (entry === null || entry.evicted) {
        slot.occupied = false;
        slot.cacheEntry = null;
        slot.cacheKey = null;
        continue;
      }
      if (!isBindGroupEntryValidOnTable(table, entry)) {
        evictBindGroupEntryOnTable(table, slot.cacheKey, entry, 'stale');
        return null;
      }
      touchBindGroupLruOnTable(table, entry.key, entry);
      table._zeroAllocKeyHits += 1;
      table._bindGroupHits += 1;
      return entry.bindGroup;
    }
    return null;
  }

  function insertFastBindGroupEntryOnTable(table, entry, layoutId, entryCount) {
    if (table._fastBgSlots === null || !entry || entry.evicted || entry.fastSlotIndex >= 0) {
      return;
    }
    const hashLo = table._probeHashPair[0];
    const hashHi = table._probeHashPair[1];
    const mask = table._fastBgMask;
    const start = hashLo & mask;
    const slots = table._fastBgSlots;
    const probeLimit = Math.min(FAST_BIND_GROUP_PROBE_WINDOW, table._fastBgBucketCount);

    let targetIdx = -1;
    for (let p = 0; p < probeLimit; p += 1) {
      const idx = (start + p) & mask;
      const slot = slots[idx];
      if (
        slot === null ||
        !slot.occupied ||
        slot.cacheEntry === null ||
        slot.cacheEntry.evicted
      ) {
        targetIdx = idx;
        break;
      }
    }

    if (targetIdx === -1) {
      const victimOffset = table._fastBgReplaceCursor % probeLimit;
      table._fastBgReplaceCursor = (table._fastBgReplaceCursor + 1) >>> 0;
      targetIdx = (start + victimOffset) & mask;
      const victimSlot = slots[targetIdx];
      if (victimSlot !== null && victimSlot.cacheEntry !== null) {
        victimSlot.cacheEntry.fastSlotIndex = -1;
      }
    }

    let slot = slots[targetIdx];
    const minCap = entryCount > 8 ? entryCount : 8;
    if (slot === null) {
      slot = {
        occupied: true,
        hashLo,
        hashHi,
        layoutId,
        entryCount,
        capacity: minCap,
        bindings: new Uint32Array(minCap),
        kinds: new Uint8Array(minCap),
        handles: new Uint32Array(minCap),
        generations: new Uint32Array(minCap),
        offsets: new Float64Array(minCap),
        sizes: new Float64Array(minCap),
        cacheKey: entry.key,
        cacheEntry: entry,
      };
      slots[targetIdx] = slot;
    } else {
      if (slot.capacity < entryCount) {
        slot.capacity = entryCount;
        slot.bindings = new Uint32Array(entryCount);
        slot.kinds = new Uint8Array(entryCount);
        slot.handles = new Uint32Array(entryCount);
        slot.generations = new Uint32Array(entryCount);
        slot.offsets = new Float64Array(entryCount);
        slot.sizes = new Float64Array(entryCount);
      }
      slot.occupied = true;
      slot.hashLo = hashLo;
      slot.hashHi = hashHi;
      slot.layoutId = layoutId;
      slot.entryCount = entryCount;
      slot.cacheKey = entry.key;
      slot.cacheEntry = entry;
    }

    const bSrc = table._probeBindings;
    const kSrc = table._probeKinds;
    const hSrc = table._probeHandles;
    const gSrc = table._probeGenerations;
    const oSrc = table._probeOffsets;
    const sSrc = table._probeSizes;
    for (let i = 0; i < entryCount; i += 1) {
      slot.bindings[i] = bSrc[i];
      slot.kinds[i] = kSrc[i];
      slot.handles[i] = hSrc[i];
      slot.generations[i] = gSrc[i];
      slot.offsets[i] = oSrc[i];
      slot.sizes[i] = sSrc[i];
    }
    entry.fastSlotIndex = targetIdx;
  }

  function getOrCreateBindGroupOnTable(table, arg0, arg1, arg2, arg3) {
    const parseFn = codecMod
      ? codecMod.parseGetOrCreateBindGroupArgsInto
      : getCodec().parseGetOrCreateBindGroupArgsInto;
    const args = parseFn(table._scratchBgArgs, arg0, arg1, arg2, arg3);

    // Copy parsed fields into locals so re-entrant factory() calls are safe.
    const explicitKey = args.explicitKey;
    const layout = args.layout;
    const entries = args.entries;
    const slots = args.slots;
    const label = args.label;
    const factory = args.factory;
    const explicitResourceRefs = args.explicitResourceRefs;

    // Fast-path lookup when an explicit cache key was provided.
    if (explicitKey !== null) {
      const existing = table._bindGroupCache.get(explicitKey);
      if (existing !== undefined) {
        if (isBindGroupEntryValidOnTable(table, existing)) {
          touchBindGroupLruOnTable(table, explicitKey, existing);
          table._bindGroupHits += 1;
          return existing.bindGroup;
        }
        evictBindGroupEntryOnTable(table, explicitKey, existing, 'stale');
      }
    }

    // Zero-alloc numeric 64-bit fast-path probe when auto-keying entries/slots (W320).
    let fastProbeCount = -1;
    let fastProbeLayoutId = 0;
    let fastProbeEpoch = 0;
    if (
      explicitKey === null &&
      table._fastBgSlots !== null &&
      (entries !== null || slots !== null) &&
      (!Array.isArray(explicitResourceRefs) || explicitResourceRefs.length === 0)
    ) {
      fastProbeCount = extractFastBindGroupProbeOnTable(table, entries, slots);
      if (fastProbeCount >= 0) {
        fastProbeLayoutId = getNumericLayoutIdOnTable(table, layout);
        const fastHit = probeFastBindGroupCacheOnTable(table, fastProbeLayoutId, fastProbeCount);
        if (fastHit !== null) {
          return fastHit;
        }
        fastProbeEpoch = table._probeEpoch;
      }
    }

    let resolved = null;
    let cacheKey = explicitKey;

    if (entries !== null || slots !== null) {
      const needEntriesKey = cacheKey === null;
      resolved =
        typeof table._resolveBindGroupEntries === 'function'
          ? table._resolveBindGroupEntries(entries, slots, needEntriesKey)
          : resolveBindGroupEntriesOnTable(table, entries, slots, needEntriesKey);
      if (!resolved.ok) {
        table._bindGroupMisses += 1;
        table._warn(
          'bind_group_invalid_resource',
          typeof resolved.id === 'number' ? resolved.id : -1,
          `skipped bind group creation: ${resolved.reason}`
        );
        return null;
      }
      if (cacheKey === null) {
        const layoutIdStr =
          typeof table._getLayoutId === 'function'
            ? table._getLayoutId(layout)
            : getLayoutIdOnTable(table, layout);
        cacheKey = `L:${layoutIdStr}|${resolved.entriesKey}`;
        const existing = table._bindGroupCache.get(cacheKey);
        if (existing !== undefined) {
          if (isBindGroupEntryValidOnTable(table, existing)) {
            touchBindGroupLruOnTable(table, cacheKey, existing);
            if (fastProbeCount >= 0 && table._probeEpoch === fastProbeEpoch) {
              insertFastBindGroupEntryOnTable(table, existing, fastProbeLayoutId, fastProbeCount);
            }
            table._bindGroupHits += 1;
            return existing.bindGroup;
          }
          evictBindGroupEntryOnTable(table, cacheKey, existing, 'stale');
        }
      }
    }

    if (cacheKey === null) {
      throw new TypeError(
        'ResourceTable getOrCreateBindGroup requires an explicit key or layout + entries/slots'
      );
    }

    table._bindGroupMisses += 1;

    const stamps = resolved ? resolved.stamps : [];
    const directResources = resolved ? resolved.directResources : [];
    let slotSnapshot = resolved ? resolved.slotSnapshot : null;

    if (Array.isArray(explicitResourceRefs) && explicitResourceRefs.length > 0) {
      const extra = normalizeBindGroupStampsOnTable(table, explicitResourceRefs, true);
      if (!extra.ok) {
        table._warn(
          'bind_group_invalid_resource',
          -1,
          'skipped bind group creation: referenced resource handle is missing or stale'
        );
        return null;
      }
      const useSeenSet = stamps.length + extra.stamps.length > 16;
      let seenKeys = null;
      if (useSeenSet) {
        seenKeys = new Set();
        for (let i = 0; i < stamps.length; i += 1) {
          seenKeys.add(resourceRefKey(stamps[i].kind, stamps[i].handle));
        }
      }
      for (let i = 0; i < extra.stamps.length; i += 1) {
        const s = extra.stamps[i];
        if (seenKeys !== null) {
          const rk = resourceRefKey(s.kind, s.handle);
          if (!seenKeys.has(rk)) {
            seenKeys.add(rk);
            stamps.push(s);
          }
        } else if (!hasStampLinear(stamps, s.kind, s.handle)) {
          stamps.push(s);
        }
      }
      for (let i = 0; i < extra.directResources.length; i += 1) {
        directResources.push(extra.directResources[i]);
      }
      if (slotSnapshot === null && extra.slotSnapshot !== null) {
        slotSnapshot = extra.slotSnapshot;
      }
    }

    let bindGroup;
    if (factory !== null) {
      bindGroup = factory(resolved ? resolved.gpuEntries : undefined);
    } else {
      if (!layout) {
        throw new TypeError(
          'ResourceTable getOrCreateBindGroup requires a layout or factory function'
        );
      }
      if (!table.device || typeof table.device.createBindGroup !== 'function') {
        throw new TypeError(
          'ResourceTable device does not implement createBindGroup()'
        );
      }
      const bgDesc = {
        layout,
        entries: resolved ? resolved.gpuEntries : [],
      };
      if (typeof label === 'string' && label.length > 0) {
        bgDesc.label = label;
      }
      bindGroup = table.device.createBindGroup(bgDesc);
    }

    if (!bindGroup || typeof bindGroup !== 'object') {
      return null;
    }

    const storedEntry = storeBindGroupEntryRecordOnTable(
      table,
      cacheKey,
      bindGroup,
      stamps,
      directResources,
      slotSnapshot
    );
    if (storedEntry !== null && fastProbeCount >= 0 && table._probeEpoch === fastProbeEpoch) {
      insertFastBindGroupEntryOnTable(table, storedEntry, fastProbeLayoutId, fastProbeCount);
    }
    return bindGroup;
  }

  function advanceSlotVersionFloorOnTable(table) {
    const nextFloor = Math.max(
      (table._slotVersionFloor || 0) + 1,
      (table._maxSlotVersionSeen || 0) + 1
    );
    table._slotVersionFloor = nextFloor;
    table._maxSlotVersionSeen = nextFloor;
    return nextFloor;
  }

  /**
   * Cleanly flush deferred destroys, clear cached bind groups and fast-probe slots,
   * clear active slots and live generation/lineage maps, and release write scratch
   * while preserving monotonic generation counters so stale handles never alias.
   *
   * @param {object} table
   * @returns {{ destroyedDeferred: number, clearedBindGroups: number, releasedScratchBytes: number, clearedSlots: number }}
   */
  function resetLruAndLifecycleStateOnTable(table) {
    table._inFrame = false;
    const destroyedDeferred = flushDeferredDestroysOnTable(table);
    const clearedBindGroups = clearBindGroupsOnTable(table);
    const releasedScratchBytes = trimWriteScratchOnTable(table);
    if (table._writeScratchSubLen !== undefined) {
      table._writeScratchSubLen = -1;
      table._writeScratchSubView = null;
    }
    if (Array.isArray(table._deferredBatchPool)) {
      table._deferredBatchPool.length = 0;
    }

    const clearedSlots = table._activeSlots || 0;
    if (Array.isArray(table._fastSlots)) {
      for (let i = 0; i < table._fastSlots.length; i += 1) {
        const entry = table._fastSlots[i];
        if (entry) {
          if (entry.version > (table._maxSlotVersionSeen || 0)) {
            table._maxSlotVersionSeen = entry.version;
          }
          entry.bound = false;
          entry.resource = null;
          entry.cachedView = null;
          entry.snapshot = null;
          entry.extraViewParams = null;
        }
      }
      table._fastSlots.length = 0;
    }
    if (Array.isArray(table._boundFastSlotIndices)) {
      table._boundFastSlotIndices.length = 0;
    }
    if (table._overflowSlots) {
      for (const entry of table._overflowSlots.values()) {
        if (entry) {
          if (entry.version > (table._maxSlotVersionSeen || 0)) {
            table._maxSlotVersionSeen = entry.version;
          }
          entry.bound = false;
          entry.resource = null;
          entry.cachedView = null;
          entry.snapshot = null;
          entry.extraViewParams = null;
        }
      }
      table._overflowSlots.clear();
    }
    if (table._overflowSlotTombstones) {
      table._overflowSlotTombstones.clear();
    }
    if (table._deferredBuffers && typeof table._deferredBuffers.clear === 'function') {
      table._deferredBuffers.clear();
      table._deferredBufferBytes = 0;
    }
    table._activeSlots = 0;
    advanceSlotVersionFloorOnTable(table);
    table._tableVersion += 1;

    if (table._resourceSlotRefs) {
      table._resourceSlotRefs.buffer.clear();
      table._resourceSlotRefs.texture.clear();
      table._resourceSlotRefs.sampler.clear();
      table._resourceSlotRefs.shaderModule.clear();
      table._resourceSlotRefs.generic.clear();
    }
    if (table._liveResourceGenerations) {
      table._liveResourceGenerations.buffer.clear();
      table._liveResourceGenerations.texture.clear();
      table._liveResourceGenerations.textureView.clear();
      table._liveResourceGenerations.sampler.clear();
      table._liveResourceGenerations.shaderModule.clear();
    }
    if (table._textureViewParents) {
      table._textureViewParents.clear();
    }
    if (table._textureChildViews) {
      table._textureChildViews.clear();
    }
    if (table._primitiveLayoutIds) {
      table._primitiveLayoutIds.clear();
    }
    table._liveBufferBytes = 0;
    table._liveTextureBytes = 0;
    table._probeEpoch = (table._probeEpoch + 1) >>> 0;

    return { destroyedDeferred, clearedBindGroups, releasedScratchBytes, clearedSlots };
  }

  /**
   * Handle WebGPU device-lost teardown: immediately release every cached bind group,
   * fast-probe slot, descriptor slot, deferred-destroy queue, and live resource map
   * reference so no dead GPU objects are retained or ever reused, while keeping
   * monotonic generation & slot-version floors strictly advancing.
   *
   * @param {object} table
   * @param {string | { reason?: string, message?: string } | null} [info]
   * @returns {{ destroyedDeferred: number, clearedBindGroups: number, releasedScratchBytes: number, clearedSlots: number }}
   */
  function onDeviceLostOnTable(table, info) {
    table._deviceLost = true;
    table._deviceLostCount = (table._deviceLostCount || 0) + 1;
    if (typeof info === 'string' && info.length > 0) {
      table._lastDeviceLostReason = info;
    } else if (info && typeof info === 'object') {
      const reason =
        typeof info.reason === 'string' && info.reason.length > 0
          ? info.reason
          : typeof info.message === 'string' && info.message.length > 0
            ? info.message
            : null;
      if (reason !== null) {
        table._lastDeviceLostReason = reason;
      }
    }
    const res = resetLruAndLifecycleStateOnTable(table);
    if (table._fastBgSlots !== null) {
      table._fastBgSlots.fill(null);
    }
    if (table.buffers) table.buffers.clear();
    if (table._bufferMeta) table._bufferMeta.clear();
    if (table.textures) table.textures.clear();
    if (table.textureViews) table.textureViews.clear();
    if (table._textureMeta) table._textureMeta.clear();
    if (table.samplers) table.samplers.clear();
    if (table.shaderModules) table.shaderModules.clear();
    return res;
  }

  /**
   * Full teardown helper for standalone LRU/lifecycle state objects: flushes all
   * deferred destroys, resets caches/maps, and releases device/warning references.
   *
   * @param {object} table
   * @returns {{ destroyedDeferred: number, clearedBindGroups: number, releasedScratchBytes: number, clearedSlots: number }}
   */
  function destroyLruAndLifecycleStateOnTable(table) {
    const res = resetLruAndLifecycleStateOnTable(table);
    if (table._generationTombstones) {
      table._generationTombstones.buffer.clear();
      table._generationTombstones.texture.clear();
      table._generationTombstones.textureView.clear();
      table._generationTombstones.sampler.clear();
      table._generationTombstones.shaderModule.clear();
    }
    if (table._resourceVersions) {
      table._resourceVersions.buffer.clear();
      table._resourceVersions.texture.clear();
      table._resourceVersions.sampler.clear();
      table._resourceVersions.shaderModule.clear();
    }
    if (table._fastBgSlots !== null) {
      table._fastBgSlots.fill(null);
    }
    if (table.buffers) table.buffers.clear();
    if (table._bufferMeta) table._bufferMeta.clear();
    if (table.textures) table.textures.clear();
    if (table.textureViews) table.textureViews.clear();
    if (table._textureMeta) table._textureMeta.clear();
    if (table.samplers) table.samplers.clear();
    if (table.shaderModules) table.shaderModules.clear();
    table._destroyed = true;
    table.device = null;
    table._onWarning = null;
    if ('resourceRegistry' in table) {
      table.resourceRegistry = null;
    }
    return res;
  }

  let exportsObj;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS,
      FAST_BIND_GROUP_PROBE_WINDOW,
      MAX_FAST_BIND_GROUP_ENTRIES,
      MAX_GENERATION_TOMBSTONES,
      MAX_SLOT_INDEX,
      DEFAULT_MAX_SLOTS,
      DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES,
      MAX_PRIMITIVE_LAYOUT_IDS,
      initLruAndLifecycleState,
      createStandaloneLruState,
      resetLruAndLifecycleStateOnTable,
      onDeviceLostOnTable,
      destroyLruAndLifecycleStateOnTable,
      getResourceVersionBucket,
      getResourceVersionOnTable,
      bumpResourceVersionOnTable,
      addSlotResourceRefOnTable,
      removeSlotResourceRefOnTable,
      invalidateSlotsForResourceOnTable,
      resourceRefKey,
      advanceResourceGenerationOnTable,
      trackObjectOriginOnTable,
      linkTextureViewParentOnTable,
      unlinkTextureViewParentOnTable,
      getResourceGenerationOnTable,
      isResourceGenerationCurrentOnTable,
      beginFrameOnTable,
      destroySingleResourceNowOnTable,
      destroyBatchNowOnTable,
      releaseDeferredBatchOnTable,
      destroyOrDeferOnTable,
      getPendingDeferredDestroyCountOnTable,
      recordOverflowSlotTombstoneOnTable,
      endFrameOnTable,
      flushDeferredDestroysOnTable,
      trimWriteScratchOnTable,
      getMemoryStatsOnTable,
      getNumericLayoutIdOnTable,
      getLayoutIdOnTable,
      detachFastBgSlotOnTable,
      getExternalObjectIdOnTable,
      addBindGroupResourceRefsOnTable,
      removeBindGroupResourceRefsOnTable,
      addBindGroupSlotRefsOnTable,
      removeBindGroupSlotRefsOnTable,
      invalidateBindGroupsForSlotOnTable,
      invalidateBindGroupsForAllSlotsOnTable,
      evictBindGroupEntryOnTable,
      invalidateBindGroupsForBucketHandleOnTable,
      invalidateBindGroupsForResourceOnTable,
      isBindGroupEntryValidOnTable,
      appendStampOnTable,
      normalizeBindGroupStampsOnTable,
      storeBindGroupEntryRecordOnTable,
      setBindGroupOnTable,
      getBindGroupOnTable,
      hasBindGroupOnTable,
      getBindGroupMetaOnTable,
      deleteBindGroupOnTable,
      clearBindGroupsOnTable,
      evictStaleBindGroupsOnTable,
      resolveBindGroupEntriesOnTable,
      isSlotEntryLiveForFastProbeOnTable,
      extractFastBindGroupProbeOnTable,
      hashFastProbeOnTable,
      fastSlotMatchesProbeOnTable,
      probeFastBindGroupCacheOnTable,
      insertFastBindGroupEntryOnTable,
      getOrCreateBindGroupOnTable,
    };
    exportsObj = Object.freeze(module.exports);
  } else {
    exportsObj = Object.freeze({
      DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS,
      FAST_BIND_GROUP_PROBE_WINDOW,
      MAX_FAST_BIND_GROUP_ENTRIES,
      MAX_GENERATION_TOMBSTONES,
      MAX_SLOT_INDEX,
      DEFAULT_MAX_SLOTS,
      DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES,
      MAX_PRIMITIVE_LAYOUT_IDS,
      initLruAndLifecycleState,
      createStandaloneLruState,
      resetLruAndLifecycleStateOnTable,
      onDeviceLostOnTable,
      destroyLruAndLifecycleStateOnTable,
      getResourceVersionBucket,
      getResourceVersionOnTable,
      bumpResourceVersionOnTable,
      addSlotResourceRefOnTable,
      removeSlotResourceRefOnTable,
      invalidateSlotsForResourceOnTable,
      resourceRefKey,
      advanceResourceGenerationOnTable,
      trackObjectOriginOnTable,
      linkTextureViewParentOnTable,
      unlinkTextureViewParentOnTable,
      getResourceGenerationOnTable,
      isResourceGenerationCurrentOnTable,
      beginFrameOnTable,
      destroySingleResourceNowOnTable,
      destroyBatchNowOnTable,
      releaseDeferredBatchOnTable,
      destroyOrDeferOnTable,
      getPendingDeferredDestroyCountOnTable,
      recordOverflowSlotTombstoneOnTable,
      endFrameOnTable,
      flushDeferredDestroysOnTable,
      trimWriteScratchOnTable,
      getMemoryStatsOnTable,
      getNumericLayoutIdOnTable,
      getLayoutIdOnTable,
      detachFastBgSlotOnTable,
      getExternalObjectIdOnTable,
      addBindGroupResourceRefsOnTable,
      removeBindGroupResourceRefsOnTable,
      addBindGroupSlotRefsOnTable,
      removeBindGroupSlotRefsOnTable,
      invalidateBindGroupsForSlotOnTable,
      invalidateBindGroupsForAllSlotsOnTable,
      evictBindGroupEntryOnTable,
      invalidateBindGroupsForBucketHandleOnTable,
      invalidateBindGroupsForResourceOnTable,
      isBindGroupEntryValidOnTable,
      appendStampOnTable,
      normalizeBindGroupStampsOnTable,
      storeBindGroupEntryRecordOnTable,
      setBindGroupOnTable,
      getBindGroupOnTable,
      hasBindGroupOnTable,
      getBindGroupMetaOnTable,
      deleteBindGroupOnTable,
      clearBindGroupsOnTable,
      evictStaleBindGroupsOnTable,
      resolveBindGroupEntriesOnTable,
      isSlotEntryLiveForFastProbeOnTable,
      extractFastBindGroupProbeOnTable,
      hashFastProbeOnTable,
      fastSlotMatchesProbeOnTable,
      probeFastBindGroupCacheOnTable,
      insertFastBindGroupEntryOnTable,
      getOrCreateBindGroupOnTable,
    });
  }

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ResourceTableLru = exportsObj;
  } else if (globalScope) {
    globalScope.PlayGta6ResourceTableLru = exportsObj;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
