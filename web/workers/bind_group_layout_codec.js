// Binary packet header decoders, remapped bind-group LRU cache & secondary indexes,
// PresentX multi-plane bind-group cache, and CreateBindGroupLayout / CreatePipelineLayout /
// CreateSampler2 handlers split out of web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupLayoutCodec)
// and Node CommonJS (module.exports) compatible, with zero top-level lexical leaks.

(function (globalScope) {
  'use strict';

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
      } catch (_) {
        // Optional sibling unavailable in mocked worker context.
      }
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
      if (globalScope && globalScope[globalKey]) {
        return globalScope[globalKey];
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_) {
        // Optional sibling unavailable in Node context.
      }
    }
    return null;
  }

  const enums = resolveSiblingModule('PlayGta6WgpuEnumTables', './wgpu_enum_tables.js');
  const bgCounters = resolveSiblingModule('PlayGta6BindGroupCreateCounters', './bind_group_create_counters.js');
  if (!enums) {
    throw new Error(
      'bind_group_layout_codec.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'bind_group_layout_codec.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  if (!fallbackRes) {
    throw new Error(
      'bind_group_layout_codec.js requires bind_group_fallback_resources.js (globalThis.PlayGta6BindGroupFallbackResources)'
    );
  }

  const remapFastIdxMod = resolveSiblingModule(
    'PlayGta6BindGroupRemapFastIndex',
    './bind_group_remap_fast_index.js'
  );
  const v2FastpathMod = resolveSiblingModule(
    'PlayGta6BindGroupV2Fastpath',
    './bind_group_v2_fastpath.js'
  );
  const packTextureViewKey = (v2FastpathMod && v2FastpathMod.packTextureViewKey) || null;
  const {
    bumpResourceMutationEpoch,
    bumpResourceMutationEpochIfPresent,
    isVerifiedAtCurrentEpoch,
    stampVerifiedEpoch,
    clearVerifiedEpoch,
    indexRemappedCacheKey,
    touchRemappedBgClockRef,
    deleteRemappedBgClockRef,
    clearRemappedBgClockRef,
    packPresentXViewDescKey,
    lookupPresentXFast,
    indexPresentXFastEntry,
    removePresentXFastEntry,
    clearPresentXFastIndex,
  } = remapFastIdxMod || {
    bumpResourceMutationEpoch: (p) => {
      if (!p || typeof p !== 'object') return 0;
      const n = ((p._resourceMutationEpoch | 0) + 1) >>> 0;
      p._resourceMutationEpoch = n;
      return n;
    },
    bumpResourceMutationEpochIfPresent: () => 0,
    isVerifiedAtCurrentEpoch: () => false,
    stampVerifiedEpoch: () => {},
    clearVerifiedEpoch: () => {},
    indexRemappedCacheKey: null,
    touchRemappedBgClockRef: () => {},
    deleteRemappedBgClockRef: () => {},
    clearRemappedBgClockRef: () => {},
    packPresentXViewDescKey: (desc, _p, buildFn) => buildFn(desc),
    lookupPresentXFast: () => null,
    indexPresentXFastEntry: () => {},
    removePresentXFastEntry: () => {},
    clearPresentXFastIndex: () => {},
  };

  const {
    SWAPCHAIN_TEXTURE_ID,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    EMPTY_TEXTURE_VIEW_DESC,
    isStorageAccessCompatible,
    isSamplerFilteringDesc,
  } = enums;

  const {
    decodeSampler2Packet,
    decodeBindGroupLayoutEntry,
    sanitizeSamplerDescriptor,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
  } = passCodec;

  const {
    OVER_LIMIT_REMAP_SENTINEL,
    getLayoutGuards,
    BindGroupEntryPoolCtor,
    gpuObjectId,
    isRtArenaBinding,
    isMarkedDestroyedObject,
  } = fallbackRes;

  const CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES = 24;
  const CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES = 24;
  const CREATE_PIPELINE_LAYOUT_HEADER_BYTES = 24;
  const CREATE_BIND_GROUP2_HEADER_BYTES = 16;
  const CREATE_BIND_GROUP2_ENTRY_BYTES = 48;
  const SET_BIND_GROUP2_HEADER_BYTES = 16;
  const CREATE_SAMPLER2_PACKET_BYTES = 24;
  const MAX_BIND_GROUP_LAYOUT_ENTRIES = 4096;
  const MAX_PIPELINE_LAYOUT_GROUPS = 64;
  const MAX_BIND_GROUP_ENTRIES = 4096;
  const MAX_DYNAMIC_OFFSETS = 64;
  const MAX_BIND_GROUP_INDEX = 31;
  const MAX_LAYOUTS_BY_CONTENT = 4096;

  function hasPacketBytes(view, offset, payloadBytes, minBytes) {
    return (
      Boolean(view) &&
      typeof view.getUint32 === 'function' &&
      Number.isInteger(offset) &&
      offset >= 0 &&
      Number.isInteger(payloadBytes) &&
      payloadBytes >= minBytes &&
      offset + payloadBytes <= view.byteLength
    );
  }

  const _scratchLimitCheck = {
    ok: true,
    stage: null,
    category: null,
    count: 0,
    limit: 0,
    reason: null,
  };
  const _scratchPipelineGroupEntries = [];

  // ---- Pure binary packet header decoders ----

  function decodeCreateBindGroupLayoutHeader(view, offset = 0, payloadBytes = null, out = null) {
    if (
      !view ||
      typeof view.getUint32 !== 'function' ||
      typeof view.getBigUint64 !== 'function' ||
      !Number.isInteger(offset) ||
      offset < 0
    ) {
      return null;
    }
    const avail = payloadBytes === null ? view.byteLength - offset : payloadBytes;
    if (
      !Number.isInteger(avail) ||
      avail < CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES ||
      offset + avail > view.byteLength
    ) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const count = view.getUint32(offset + 4, true);
    const flags = view.getUint32(offset + 8, true);
    const contentId = view.getBigUint64(offset + 16, true);
    const isManifestRef = (flags & MANIFEST_REFERENCE_FLAG) !== 0;
    const hasBindingArrays = (flags & BINDING_ARRAYS_LAYOUT_FLAG) !== 0;
    if (
      !isManifestRef &&
      (count > MAX_BIND_GROUP_LAYOUT_ENTRIES ||
        CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES + count * CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES > avail)
    ) {
      return null;
    }
    if (out) {
      out.id = id;
      out.count = count;
      out.flags = flags;
      out.contentId = contentId;
      out.isManifestRef = isManifestRef;
      out.hasBindingArrays = hasBindingArrays;
      return out;
    }
    return { id, count, flags, contentId, isManifestRef, hasBindingArrays };
  }

  function decodeCreatePipelineLayoutHeader(view, offset = 0, payloadBytes = null, out = null) {
    if (
      !view ||
      typeof view.getUint32 !== 'function' ||
      typeof view.getBigUint64 !== 'function' ||
      !Number.isInteger(offset) ||
      offset < 0
    ) {
      return null;
    }
    const avail = payloadBytes === null ? view.byteLength - offset : payloadBytes;
    if (
      !Number.isInteger(avail) ||
      avail < CREATE_PIPELINE_LAYOUT_HEADER_BYTES ||
      offset + avail > view.byteLength
    ) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const count = view.getUint32(offset + 4, true);
    const flags = view.getUint32(offset + 8, true);
    const contentId = view.getBigUint64(offset + 16, true);
    const isManifestRef = (flags & MANIFEST_REFERENCE_FLAG) !== 0;
    if (
      !isManifestRef &&
      (count > MAX_PIPELINE_LAYOUT_GROUPS ||
        CREATE_PIPELINE_LAYOUT_HEADER_BYTES + count * 4 > avail)
    ) {
      return null;
    }
    if (out) {
      out.id = id;
      out.count = count;
      out.flags = flags;
      out.contentId = contentId;
      out.isManifestRef = isManifestRef;
      return out;
    }
    return { id, count, flags, contentId, isManifestRef };
  }

  function decodeCreateBindGroup2Header(view, offset = 0, payloadBytes = null, out = null) {
    if (
      !view ||
      typeof view.getUint32 !== 'function' ||
      !Number.isInteger(offset) ||
      offset < 0
    ) {
      return null;
    }
    const avail = payloadBytes === null ? view.byteLength - offset : payloadBytes;
    if (
      !Number.isInteger(avail) ||
      avail < CREATE_BIND_GROUP2_HEADER_BYTES ||
      offset + avail > view.byteLength
    ) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const layoutId = view.getUint32(offset + 4, true);
    const count = view.getUint32(offset + 8, true);
    const flags = view.getUint32(offset + 12, true);
    if (
      count > MAX_BIND_GROUP_ENTRIES ||
      CREATE_BIND_GROUP2_HEADER_BYTES + count * CREATE_BIND_GROUP2_ENTRY_BYTES > avail
    ) {
      return null;
    }
    const isBindingArrayBg = (flags & BINDING_ARRAYS_BG_FLAG) !== 0;
    if (out) {
      out.id = id;
      out.layoutId = layoutId;
      out.count = count;
      out.flags = flags;
      out.isBindingArrayBg = isBindingArrayBg;
      return out;
    }
    return { id, layoutId, count, flags, isBindingArrayBg };
  }

  function syncRemappedBgResourceIndexes(handler) {
    if (!handler) return;
    const liveDev = handler.device || null;
    const liveGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    const isEmpty = !handler.remappedBindGroups || handler.remappedBindGroups.size === 0;
    if (
      isEmpty ||
      handler._remappedBgResIdxDevice !== liveDev ||
      handler._remappedBgResIdxDeviceGen !== liveGen
    ) {
      if (handler._remappedBgByResourceId) handler._remappedBgByResourceId.clear();
      if (handler._remappedBgDepsByKey) handler._remappedBgDepsByKey.clear();
      clearRemappedBgClockRef(handler);
      handler._remappedBgResIdxDevice = liveDev;
      handler._remappedBgResIdxDeviceGen = liveGen;
    }
  }

  function linkRemappedBgResourceDeps(handler, cacheKey, deps) {
    if (!handler || !cacheKey || !deps) return;
    if (!handler._remappedBgDepsByKey) handler._remappedBgDepsByKey = new Map();
    if (!handler._remappedBgByResourceId) handler._remappedBgByResourceId = new Map();
    handler._remappedBgResIdxDevice = handler.device || null;
    handler._remappedBgResIdxDeviceGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    const prev = handler._remappedBgDepsByKey.get(cacheKey);
    if (prev && prev !== deps) {
      unlinkRemappedBgResourceDeps(handler, cacheKey, -1);
    }
    handler._remappedBgDepsByKey.set(cacheKey, deps);
    const rids = deps.resourceIds;
    if (rids && rids.length > 0) {
      const byRes = handler._remappedBgByResourceId;
      for (let i = 0; i < rids.length; i += 1) {
        const rid = rids[i];
        let set = byRes.get(rid);
        if (!set) {
          set = new Set();
          byRes.set(rid, set);
        }
        set.add(cacheKey);
      }
    }
  }

  function unlinkRemappedBgResourceDeps(handler, cacheKey, skipResourceId = -1) {
    if (!handler || !handler._remappedBgDepsByKey) return;
    const deps = handler._remappedBgDepsByKey.get(cacheKey);
    if (!deps) return;
    handler._remappedBgDepsByKey.delete(cacheKey);
    const byRes = handler._remappedBgByResourceId;
    const rids = deps.resourceIds;
    if (!byRes || !rids) return;
    for (let i = 0; i < rids.length; i += 1) {
      const rid = rids[i];
      if (rid === skipResourceId) continue;
      const set = byRes.get(rid);
      if (set) {
        set.delete(cacheKey);
        if (set.size === 0) {
          byRes.delete(rid);
        }
      }
    }
  }

  function isRemappedBgLive(handler, cached, deps) {
    if (cached === OVER_LIMIT_REMAP_SENTINEL || cached === null) return true;
    if (!cached || typeof cached !== 'object' || cached.destroyed === true) return false;
    if (!deps) return true;
    const liveGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    if (deps.device !== handler.device || deps.deviceGen !== liveGen) {
      clearVerifiedEpoch(deps);
      return false;
    }
    if (deps.layout && (deps.layout.destroyed === true || isMarkedDestroyedObject(handler, deps.layout))) {
      clearVerifiedEpoch(deps);
      return false;
    }
    if (isVerifiedAtCurrentEpoch(deps, handler, liveGen)) {
      return true;
    }
    const proc = handler.processor;
    const texIds = deps.texIds;
    if (texIds !== null) {
      const texObjs = deps.texObjs;
      const textures = proc && proc.textures;
      for (let i = 0; i < texIds.length; i += 1) {
        const obj = texObjs[i];
        if (!obj || obj.destroyed === true || (textures && textures.get(texIds[i]) !== obj)) {
          clearVerifiedEpoch(deps);
          return false;
        }
      }
    }
    const bufIds = deps.bufIds;
    if (bufIds !== null) {
      const bufObjs = deps.bufObjs;
      const buffers = proc && proc.buffers;
      for (let i = 0; i < bufIds.length; i += 1) {
        const obj = bufObjs[i];
        if (!obj || obj.destroyed === true || (buffers && buffers.get(bufIds[i]) !== obj)) {
          clearVerifiedEpoch(deps);
          return false;
        }
      }
    }
    const smpIds = deps.smpIds;
    if (smpIds !== null) {
      const smpObjs = deps.smpObjs;
      const samplers = proc && proc.samplers;
      for (let i = 0; i < smpIds.length; i += 1) {
        const obj = smpObjs[i];
        if (!obj || obj.destroyed === true || (samplers && samplers.get(smpIds[i]) !== obj)) {
          clearVerifiedEpoch(deps);
          return false;
        }
      }
    }
    const extraObjs = deps.extraObjs;
    if (extraObjs !== null) {
      const destroyedSet = handler._destroyedDummyObjects || null;
      for (let i = 0; i < extraObjs.length; i += 1) {
        const obj = extraObjs[i];
        if (
          !obj ||
          obj.destroyed === true ||
          (obj.buffer && obj.buffer.destroyed === true) ||
          (obj.texture && obj.texture.destroyed === true) ||
          (destroyedSet !== null &&
            (destroyedSet.has(obj) ||
              (obj.buffer && destroyedSet.has(obj.buffer)) ||
              (obj.texture && destroyedSet.has(obj.texture))))
        ) {
          clearVerifiedEpoch(deps);
          return false;
        }
      }
    }
    stampVerifiedEpoch(deps, handler, liveGen);
    return true;
  }

  function evictStaleRemappedBgKey(handler, cacheKey) {
    if (handler._lastRemappedBgKey === cacheKey) handler._lastRemappedBgKey = null;
    deleteRemappedBgClockRef(handler, cacheKey);
    handler.remappedBindGroups.delete(cacheKey);
    handler._removeRemappedBgFromBindGroupIndex(cacheKey);
    handler._removeRemappedBgFromPipelineIndex(cacheKey);
    unlinkRemappedBgResourceDeps(handler, cacheKey, -1);
    if (handler._remapFastIndex) {
      handler._remapFastIndex.deleteByCacheKey(cacheKey);
    }
  }

  function invalidateRemappedBindGroupsForResourceOnly(handler, resourceId) {
    bumpResourceMutationEpochIfPresent(handler && handler.processor);
    syncRemappedBgResourceIndexes(handler);
    const byRes = handler._remappedBgByResourceId;
    if (!byRes || byRes.size === 0) return 0;
    const resKeys = byRes.get(resourceId);
    if (!resKeys || resKeys.size === 0) return 0;
    byRes.delete(resourceId);
    const fastIdx = handler._remapFastIndex || null;
    let removed = 0;
    for (const key of resKeys) {
      if (handler._lastRemappedBgKey === key) handler._lastRemappedBgKey = null;
      deleteRemappedBgClockRef(handler, key);
      if (handler.remappedBindGroups.delete(key)) {
        removed += 1;
      }
      handler._removeRemappedBgFromBindGroupIndex(key);
      handler._removeRemappedBgFromPipelineIndex(key);
      unlinkRemappedBgResourceDeps(handler, key, resourceId);
      if (fastIdx) fastIdx.deleteByCacheKey(key);
    }
    return removed;
  }

  function parseRemappedBgKeyPipeline(key) {
    const firstColon = key.indexOf(':');
    if (firstColon < 0) return '';
    const secondColon = key.indexOf(':', firstColon + 1);
    return secondColon > firstColon ? key.slice(0, secondColon) : '';
  }

  function parseRemappedBgKeyBindGroupId(key) {
    const at = key.indexOf('@');
    const baseEnd = at >= 0 ? at : key.length;
    const lastColon = key.lastIndexOf(':', baseEnd - 1);
    if (lastColon < 0) return 0;
    const raw = key.slice(lastColon + 1, baseEnd);
    const num = Number(raw);
    return Number.isNaN(num) ? raw : num;
  }

  function addRemappedBgIndexes(handler, cacheKey, pipelineKey, bindGroupId) {
    const bgKey =
      bindGroupId !== undefined ? bindGroupId : handler._parseRemappedBgKeyBindGroupId(cacheKey);
    const pKey =
      pipelineKey !== undefined ? pipelineKey : handler._parseRemappedBgKeyPipeline(cacheKey);
    let bgSet = handler._remappedBgByBindGroupId.get(bgKey);
    if (!bgSet) {
      bgSet = new Set();
      handler._remappedBgByBindGroupId.set(bgKey, bgSet);
    }
    bgSet.add(cacheKey);
    if (pKey) {
      let pipeSet = handler._remappedBgByPipelineKey.get(pKey);
      if (!pipeSet) {
        pipeSet = new Set();
        handler._remappedBgByPipelineKey.set(pKey, pipeSet);
      }
      pipeSet.add(cacheKey);
    }
  }

  function removeRemappedBgFromPipelineIndex(handler, cacheKey) {
    const pKey = handler._parseRemappedBgKeyPipeline(cacheKey);
    if (!pKey) return;
    const pipeSet = handler._remappedBgByPipelineKey.get(pKey);
    if (pipeSet) {
      pipeSet.delete(cacheKey);
      if (pipeSet.size === 0) {
        handler._remappedBgByPipelineKey.delete(pKey);
      }
    }
  }

  function removeRemappedBgFromBindGroupIndex(handler, cacheKey) {
    deleteRemappedBgClockRef(handler, cacheKey);
    const bgKey = handler._parseRemappedBgKeyBindGroupId(cacheKey);
    const bgSet = handler._remappedBgByBindGroupId.get(bgKey);
    if (bgSet) {
      bgSet.delete(cacheKey);
      if (bgSet.size === 0) {
        handler._remappedBgByBindGroupId.delete(bgKey);
      }
    }
  }

  function invalidateRemappedBindGroupsForPipeline(handler, pipelineId, isCompute) {
    if (handler._remapFastIndex) {
      handler._remapFastIndex.deletePipeline(Boolean(isCompute), pipelineId);
    }
    if (handler.remappedBindGroups.size === 0) {
      syncRemappedBgResourceIndexes(handler);
      return;
    }
    const pipelineKey = `${isCompute ? 'c' : 'r'}:${pipelineId}`;
    const keys = handler._remappedBgByPipelineKey.get(pipelineKey);
    if (!keys) return;
    handler._remappedBgByPipelineKey.delete(pipelineKey);
    for (const key of keys) {
      if (handler._lastRemappedBgKey === key) handler._lastRemappedBgKey = null;
      deleteRemappedBgClockRef(handler, key);
      handler.remappedBindGroups.delete(key);
      handler._removeRemappedBgFromBindGroupIndex(key);
      unlinkRemappedBgResourceDeps(handler, key, -1);
    }
  }

  function invalidateRemappedBindGroupsForBindGroupOnly(handler, bindGroupId) {
    syncRemappedBgResourceIndexes(handler);
    if (handler.remappedBindGroups.size === 0) return;
    const fastIdx = handler._remapFastIndex || null;
    const keys = handler._remappedBgByBindGroupId.get(bindGroupId);
    if (!keys) return;
    handler._remappedBgByBindGroupId.delete(bindGroupId);
    for (const key of keys) {
      if (handler._lastRemappedBgKey === key) handler._lastRemappedBgKey = null;
      deleteRemappedBgClockRef(handler, key);
      handler.remappedBindGroups.delete(key);
      handler._removeRemappedBgFromPipelineIndex(key);
      unlinkRemappedBgResourceDeps(handler, key, -1);
      if (fastIdx) fastIdx.deleteByCacheKey(key);
    }
  }

  function invalidateRemappedBindGroupsForBindGroup(handler, bindGroupId) {
    invalidateRemappedBindGroupsForBindGroupOnly(handler, bindGroupId);
    // Also evict any remapped bind groups referencing `bindGroupId` as a backing texture,
    // buffer, sampler, or layout (called by RenderStatePackets.destroyResource for all IDs)
    // and bump the resource mutation epoch.
    invalidateRemappedBindGroupsForResourceOnly(handler, bindGroupId);
  }

  // Oldest live key of remappedBindGroups. A fresh keys() iterator walks every deleted slot the
  // clock churn left at the front of the Map's table, once per eviction; the eviction loop deletes
  // (or moves to the tail) every key this returns, so one iterator kept across calls stays at the
  // front of the live entries and only ever walks a hole once.
  function oldestRemappedBgKey(handler) {
    const map = handler.remappedBindGroups;
    let it = handler._remappedBgEvictIterMap === map ? handler._remappedBgEvictIter : null;
    let res = it !== null ? it.next() : null;
    if (res === null || res.done) {
      it = map.keys();
      handler._remappedBgEvictIter = it;
      handler._remappedBgEvictIterMap = map;
      res = it.next();
    }
    return res.value;
  }

  function evictRemappedBgClockToLimit(handler, fastIdx, maxAllowed) {
    const refSet = handler._remappedBgClockRef || null;
    let requeues = 0;
    while (handler.remappedBindGroups.size > maxAllowed) {
      const oldest = oldestRemappedBgKey(handler);
      if (oldest === undefined) break;
      if (refSet !== null && refSet.has(oldest) && requeues < handler.remappedBindGroups.size) {
        refSet.delete(oldest);
        if (fastIdx && typeof fastIdx.clearRefByCacheKey === 'function') {
          fastIdx.clearRefByCacheKey(oldest);
        }
        const oldestVal = handler.remappedBindGroups.get(oldest);
        handler.remappedBindGroups.delete(oldest);
        handler.remappedBindGroups.set(oldest, oldestVal);
        requeues += 1;
        continue;
      }
      if (refSet !== null) refSet.delete(oldest);
      if (handler._lastRemappedBgKey === oldest) handler._lastRemappedBgKey = null;
      handler.remappedBindGroups.delete(oldest);
      handler._removeRemappedBgFromBindGroupIndex(oldest);
      handler._removeRemappedBgFromPipelineIndex(oldest);
      unlinkRemappedBgResourceDeps(handler, oldest, -1);
      if (fastIdx) fastIdx.deleteByCacheKey(oldest);
      handler.telemetry.remappedBindGroupEvictions += 1;
    }
  }

  // Second-chance clock LRU insert: cache hits only set a ref bit (no Map delete+set churn);
  // eviction sweeps entries with ref=true once to the tail before evicting oldest unreferenced.
  function cacheRemappedBindGroup(handler, cacheKey, bindGroup, pipelineKey, bindGroupId) {
    syncRemappedBgResourceIndexes(handler);
    const fastIdx = handler._remapFastIndex || null;
    const existed = handler.remappedBindGroups.has(cacheKey);
    if (existed) {
      if (handler.remappedBindGroups.get(cacheKey) === bindGroup) {
        touchRemappedBgClockRef(handler, cacheKey);
        return;
      }
      handler.remappedBindGroups.set(cacheKey, bindGroup);
      if (bindGroup && typeof bindGroup === 'object' && Object.isExtensible(bindGroup)) bindGroup._remapCacheKey = cacheKey;
      touchRemappedBgClockRef(handler, cacheKey);
    } else {
      const limit = handler.remappedBindGroupCacheLimit;
      if (limit > 0 && handler.remappedBindGroups.size >= limit) {
        evictRemappedBgClockToLimit(handler, fastIdx, limit - 1);
      }
      handler.remappedBindGroups.set(cacheKey, bindGroup);
      handler._lastRemappedBgKey = cacheKey;
      // Read by _isBindGroupRemappedForActivePipeline instead of scanning the pipeline's keys.
      if (bindGroup && typeof bindGroup === 'object' && Object.isExtensible(bindGroup)) bindGroup._remapCacheKey = cacheKey;
      handler._addRemappedBgIndexes(cacheKey, pipelineKey, bindGroupId);
    }
    if (fastIdx) {
      if (indexRemappedCacheKey) {
        indexRemappedCacheKey(fastIdx, cacheKey, bindGroup, bindGroupId);
      } else if (
        typeof cacheKey === 'string' &&
        cacheKey.indexOf('@') < 0 &&
        cacheKey.indexOf(':g') < 0 &&
        cacheKey.indexOf(':pv') < 0
      ) {
        const c0 = cacheKey.charCodeAt(0);
        if ((c0 === 114 || c0 === 99) && cacheKey.charCodeAt(1) === 58) {
          const secondColon = cacheKey.indexOf(':', 2);
          if (secondColon > 2) {
            const pId = Number(cacheKey.slice(2, secondColon));
            const bId =
              typeof bindGroupId === 'number'
                ? bindGroupId
                : Number(cacheKey.slice(secondColon + 1));
            if (Number.isFinite(pId) && Number.isFinite(bId)) {
              fastIdx.set(c0 === 99, pId, bId, bindGroup, cacheKey);
            }
          }
        }
      }
    }
    if (handler.remappedBindGroups.size > handler.remappedBindGroupCacheLimit) {
      evictRemappedBgClockToLimit(handler, fastIdx, Math.max(0, handler.remappedBindGroupCacheLimit));
    }
  }

  // ---- PresentX multi-plane bind-group cache ----

  function cachePresentXBindGroup(handler, cacheKey, entry) {
    if (handler.presentxBindGroupCache.has(cacheKey)) {
      if (
        handler._lastPresentXCacheKey === cacheKey &&
        handler.presentxBindGroupCache.get(cacheKey) === entry
      ) {
        return;
      }
      handler.presentxBindGroupCache.delete(cacheKey);
    }
    handler.presentxBindGroupCache.set(cacheKey, entry);
    handler._lastPresentXCacheKey = cacheKey;
    indexPresentXFastEntry(handler, cacheKey, entry);
    while (handler.presentxBindGroupCache.size > handler.presentxBindGroupCacheLimit) {
      const oldest = handler.presentxBindGroupCache.keys().next().value;
      const oldestEntry = handler.presentxBindGroupCache.get(oldest);
      if (handler._lastPresentXCacheKey === oldest) handler._lastPresentXCacheKey = null;
      handler.presentxBindGroupCache.delete(oldest);
      removePresentXFastEntry(handler, oldest, oldestEntry);
    }
  }

  function invalidatePresentXCacheForResource(handler, resourceId) {
    if (handler.presentxBindGroupCache.size === 0) {
      clearPresentXFastIndex(handler);
      return 0;
    }
    let removed = 0;
    for (const [key, entry] of handler.presentxBindGroupCache.entries()) {
      if (
        entry.planeTextureId === resourceId ||
        entry.samplerId === resourceId ||
        entry.layoutId === resourceId ||
        entry.pipelineId === resourceId
      ) {
        if (handler._lastPresentXCacheKey === key) handler._lastPresentXCacheKey = null;
        handler.presentxBindGroupCache.delete(key);
        removePresentXFastEntry(handler, key, entry);
        removed += 1;
      }
    }
    return removed;
  }

  function invalidatePresentXCache(handler, filter = null) {
    if (!filter || typeof filter !== 'object') {
      const count = handler.presentxBindGroupCache.size;
      handler.presentxBindGroupCache.clear();
      handler._lastPresentXCacheKey = null;
      clearPresentXFastIndex(handler);
      return count;
    }
    let removed = 0;
    for (const [key, entry] of handler.presentxBindGroupCache.entries()) {
      if (
        (filter.planeTextureId !== undefined && entry.planeTextureId === filter.planeTextureId) ||
        (filter.samplerId !== undefined && entry.samplerId === filter.samplerId) ||
        (filter.sampler !== undefined && entry.sampler === filter.sampler) ||
        (filter.layoutId !== undefined && entry.layoutId === filter.layoutId) ||
        (filter.layout !== undefined && entry.layout === filter.layout) ||
        (filter.pipelineId !== undefined && entry.pipelineId === filter.pipelineId) ||
        (filter.pipeline !== undefined && entry.pipeline === filter.pipeline)
      ) {
        if (handler._lastPresentXCacheKey === key) handler._lastPresentXCacheKey = null;
        handler.presentxBindGroupCache.delete(key);
        removePresentXFastEntry(handler, key, entry);
        removed += 1;
      }
    }
    return removed;
  }

  // W186/W354: hot-path PresentX multi-plane bind-group + texture-view cache.
  // Caches per-(planeTextureId, viewFormat, sampler, pipeline/layout) across frames and invalidates
  // automatically on texture handle/generation/destroyed change, device change, reset, or destroy.
  function getOrCreatePresentXPlaneBindGroup(handler, params, out = null) {
    if (handler._destroyed || !params || typeof params !== 'object') return null;
    handler._syncDeviceGeneration();
    if (!handler.device || typeof handler.device.createBindGroup !== 'function') return null;

    const planeTextureId = params.planeTextureId;
    if (
      !Number.isInteger(planeTextureId) ||
      planeTextureId <= 0 ||
      planeTextureId === SWAPCHAIN_TEXTURE_ID
    ) {
      return null;
    }
    const texture =
      handler.processor && handler.processor.textures
        ? handler.processor.textures.get(planeTextureId)
        : null;
    if (!texture || texture.destroyed === true || typeof texture.createView !== 'function') return null;

    const texGen = handler._getTextureGeneration(planeTextureId, texture);
    const hasParamViewDesc = Boolean(params.viewDesc && typeof params.viewDesc === 'object');
    const hasParamViewFormat =
      typeof params.viewFormat === 'string' &&
      params.viewFormat.length > 0 &&
      params.viewFormat !== 'undefined';
    let baseViewDesc;
    if (hasParamViewDesc) {
      if (hasParamViewFormat && !params.viewDesc.format) {
        const vd = params.viewDesc;
        const scratchPxVd =
          handler._scratchPresentXViewDesc ||
          (handler._scratchPresentXViewDesc = {
            format: undefined,
            dimension: undefined,
            aspect: undefined,
            baseMipLevel: undefined,
            mipLevelCount: undefined,
            baseArrayLayer: undefined,
            arrayLayerCount: undefined,
          });
        scratchPxVd.format = params.viewFormat;
        scratchPxVd.dimension = vd.dimension;
        scratchPxVd.aspect = vd.aspect;
        scratchPxVd.baseMipLevel = vd.baseMipLevel;
        scratchPxVd.mipLevelCount = vd.mipLevelCount;
        scratchPxVd.baseArrayLayer = vd.baseArrayLayer;
        scratchPxVd.arrayLayerCount = vd.arrayLayerCount;
        baseViewDesc = scratchPxVd;
      } else {
        baseViewDesc = params.viewDesc;
      }
    } else if (hasParamViewFormat) {
      const scratchDesc = handler._scratchSwapchainFormatDesc;
      scratchDesc.format = params.viewFormat;
      baseViewDesc = scratchDesc;
    } else {
      baseViewDesc = null;
    }
    const resolvedViewFormat =
      handler._resolveTextureFormat(planeTextureId, baseViewDesc) ||
      (hasParamViewFormat ? params.viewFormat : 'default');
    const viewDescKey = packPresentXViewDescKey(
      baseViewDesc,
      packTextureViewKey,
      buildTextureViewKey
    );

    const samplerId = Number.isInteger(params.samplerId) && params.samplerId > 0 ? params.samplerId : 0;
    let samplerObj = params.sampler || null;
    let usedFallbackSampler = false;
    if (!samplerObj && samplerId > 0 && handler.processor && handler.processor.samplers) {
      samplerObj = handler.processor.samplers.get(samplerId) || null;
    }
    if (!samplerObj || samplerObj.destroyed === true) {
      const samplerKind =
        params.samplerKind === 'comparison' || params.samplerKind === 'non-filtering'
          ? params.samplerKind
          : 'filtering';
      samplerObj = handler._resolveDefaultSamplerFromCache(samplerKind);
      if (samplerObj) {
        usedFallbackSampler = true;
      } else {
        samplerObj = handler._dummyResource({ sampler: { type: samplerKind } });
      }
    }
    if (!samplerObj) return null;

    const pipelineId =
      Number.isInteger(params.pipelineId) && params.pipelineId > 0 ? params.pipelineId : 0;
    let pipelineObj = params.pipeline || null;
    if (!pipelineObj && pipelineId > 0 && handler.processor && handler.processor.pipelines) {
      pipelineObj = handler.processor.pipelines.get(pipelineId) || null;
    }

    const layoutId = Number.isInteger(params.layoutId) && params.layoutId > 0 ? params.layoutId : 0;
    let bindGroupLayout = params.layout || null;
    if (!bindGroupLayout && layoutId > 0) {
      const bglRec = handler.bindGroupLayouts.get(layoutId);
      bindGroupLayout = bglRec ? bglRec.layout : null;
    }
    if (!bindGroupLayout && pipelineObj) {
      bindGroupLayout = handler._getPipelineGroup0Layout(pipelineObj);
    }
    if (!bindGroupLayout) return null;

    const textureBinding = Number.isInteger(params.textureBinding) ? params.textureBinding : 0;
    const samplerBinding = Number.isInteger(params.samplerBinding) ? params.samplerBinding : 1;
    const normPipelineObj = pipelineObj || null;

    let cacheKey = null;
    let cached = lookupPresentXFast(
      handler,
      planeTextureId,
      texGen,
      resolvedViewFormat,
      viewDescKey,
      samplerObj,
      normPipelineObj,
      bindGroupLayout,
      textureBinding,
      samplerBinding
    );
    if (cached) {
      cacheKey = cached.cacheKey;
    } else {
      cacheKey = `px:${planeTextureId}:${texGen}:${resolvedViewFormat}:${viewDescKey}:s=${gpuObjectId(
        samplerObj
      )}:p=${gpuObjectId(pipelineObj)}:l=${gpuObjectId(bindGroupLayout)}:b=${textureBinding},${samplerBinding}`;
      cached = handler.presentxBindGroupCache.get(cacheKey);
    }
    if (
      cached &&
      cached.device === handler.device &&
      cached.deviceGeneration === handler._cachedDeviceGeneration &&
      cached.texture === texture &&
      cached.texture.destroyed !== true &&
      cached.view &&
      cached.view.destroyed !== true &&
      cached.bindGroup &&
      cached.bindGroup.destroyed !== true &&
      cached.textureGen === texGen &&
      cached.sampler === samplerObj &&
      cached.sampler.destroyed !== true &&
      !isMarkedDestroyedObject(handler, cached.sampler) &&
      cached.layout === bindGroupLayout &&
      cached.pipeline === normPipelineObj
    ) {
      handler._cachePresentXBindGroup(cacheKey, cached);
      handler.telemetry.presentxBindGroupCacheHits += 1;
      if (usedFallbackSampler) {
        handler.telemetry.fallbackSamplersBound += 1;
      }
      if (out) {
        out.view = cached.view;
        out.bindGroup = cached.bindGroup;
        out.hit = true;
        out.cacheKey = cacheKey;
        return out;
      }
      return { view: cached.view, bindGroup: cached.bindGroup, hit: true, cacheKey };
    }
    if (cacheKey === null) {
      cacheKey = `px:${planeTextureId}:${texGen}:${resolvedViewFormat}:${viewDescKey}:s=${gpuObjectId(
        samplerObj
      )}:p=${gpuObjectId(pipelineObj)}:l=${gpuObjectId(bindGroupLayout)}:b=${textureBinding},${samplerBinding}`;
    }

    const view = handler._textureView(planeTextureId, baseViewDesc || EMPTY_TEXTURE_VIEW_DESC);
    if (!view) return null;

    let bindGroup = null;
    const entryPool =
      handler._remapEntryPool ||
      (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
    let pooledBatch = null;
    try {
      if (entryPool) {
        pooledBatch = entryPool.acquire(2);
        pooledBatch.desc.layout = bindGroupLayout;
        pooledBatch.entries[0].binding = textureBinding;
        pooledBatch.entries[0].resource = view;
        pooledBatch.entries[1].binding = samplerBinding;
        pooledBatch.entries[1].resource = samplerObj;
        bindGroup = handler.device.createBindGroup(pooledBatch.desc);
      } else {
        bindGroup = handler.device.createBindGroup({
          layout: bindGroupLayout,
          entries: [
            { binding: textureBinding, resource: view },
            { binding: samplerBinding, resource: samplerObj },
          ],
        });
      }
      if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.PRESENTX_PLANE);
    } catch (err) {
      handler._packetError = `PresentX bind group (texture ${planeTextureId}): ${String(
        err && err.message ? err.message : err
      )}`;
      return null;
    } finally {
      if (pooledBatch && entryPool) {
        entryPool.release(pooledBatch, bindGroup);
      }
    }

    if (usedFallbackSampler) {
      handler.telemetry.fallbackSamplersBound += 1;
    }
    handler.telemetry.presentxBindGroupCacheMisses += 1;
    const entry = {
      view,
      bindGroup,
      planeTextureId,
      texture,
      textureGen: texGen,
      viewFormat: resolvedViewFormat,
      viewDescKey,
      samplerId,
      sampler: samplerObj,
      layoutId,
      layout: bindGroupLayout,
      pipelineId,
      pipeline: normPipelineObj,
      textureBinding,
      samplerBinding,
      cacheKey,
      device: handler.device,
      deviceGeneration: handler._cachedDeviceGeneration,
    };
    handler._cachePresentXBindGroup(cacheKey, entry);
    if (out) {
      out.view = view;
      out.bindGroup = bindGroup;
      out.hit = false;
      out.cacheKey = cacheKey;
      return out;
    }
    return { view, bindGroup, hit: false, cacheKey };
  }

  // ---- CreateBindGroupLayout & CreatePipelineLayout ----

  function createBindGroupLayout(handler, view, offset, payloadBytes) {
    if (
      !hasPacketBytes(view, offset, payloadBytes, CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES) ||
      typeof view.getBigUint64 !== 'function'
    ) {
      return false;
    }
    const id = view.getUint32(offset, true);
    const count = view.getUint32(offset + 4, true);
    const flags = view.getUint32(offset + 8, true);
    const contentId = view.getBigUint64(offset + 16, true);
    const hasBindingArrays = (flags & BINDING_ARRAYS_LAYOUT_FLAG) !== 0;
    if ((flags & MANIFEST_REFERENCE_FLAG) !== 0) {
      const layout =
        handler.resolveManifestLayout && handler.resolveManifestLayout('bindGroupLayout', contentId);
      if (!layout) {
        handler._packetError = `manifest bind group layout 0x${contentId.toString(16)} unavailable`;
        return false;
      }
      handler.bindGroupLayouts.set(id, {
        layout,
        entries: null,
        entryByBinding: null,
        hasBindingArrays,
        hasRtArenaBindings: false,
      });
      if (hasBindingArrays) handler.telemetry.bindingArrayLayouts += 1;
      return true;
    }
    if (
      count > MAX_BIND_GROUP_LAYOUT_ENTRIES ||
      CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES + count * CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES >
        payloadBytes
    ) {
      return false;
    }
    const entries = [];
    const entryByBinding = new Map();
    let sequentialBindings = true;
    let hasRtArenaBindings = false;
    for (let i = 0; i < count; i++) {
      const entry = decodeBindGroupLayoutEntry(
        view,
        offset + CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES + i * CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES
      );
      if (!entry) return false;
      if (entryByBinding.has(entry.binding)) {
        handler._packetError = `bind group layout ${id}: duplicate binding ${entry.binding}`;
        return false;
      }
      if (entry.texture && entry.texture.multisampled) {
        // WebGPU requires multisampled texture bindings to use viewDimension '2d' and non-filtering sampleType.
        if (entry.texture.viewDimension !== '2d') {
          const origDim = entry.texture.viewDimension;
          entry.texture.viewDimension = '2d';
          handler._recordTelemetryWarningOnce(
            `bgl-msaa-dim:${origDim}`,
            `bind group layout multisampled texture viewDimension ${origDim} invalid; coercing to 2d`
          );
        }
        if (entry.texture.sampleType === 'float') {
          entry.texture.sampleType = 'unfilterable-float';
          handler._recordTelemetryWarningOnce(
            'bgl-msaa-sample-type',
            'bind group layout multisampled texture sampleType float invalid; coercing to unfilterable-float'
          );
        }
      }
      if (entry.storageTexture) {
        const origFmt = entry.storageTexture.format;
        const resolvedStorage = handler._resolveStorageFormat(origFmt);
        if (resolvedStorage.supportsStorageBinding && resolvedStorage.storageFormat) {
          if (resolvedStorage.storageFormat !== origFmt) {
            entry.storageTexture.format = resolvedStorage.storageFormat;
            handler._recordTelemetryWarningOnce(
              `bgl-storage-format:${origFmt}`,
              `bind group layout storageTexture format ${origFmt} remapped to linear sibling ${resolvedStorage.storageFormat}`
            );
          }
        } else {
          entry.storageTexture.format = 'rgba8unorm';
          handler._recordTelemetryWarningOnce(
            `bgl-storage-format:${origFmt}`,
            `bind group layout storageTexture format ${origFmt} unsupported${
              resolvedStorage.reason ? ` (${resolvedStorage.reason})` : ''
            }; falling back to rgba8unorm`
          );
        }
        if (
          entry.storageTexture.access === 'read-write' &&
          !isStorageAccessCompatible(entry.storageTexture.format, 'read-write', handler.device)
        ) {
          const fmt = entry.storageTexture.format;
          entry.storageTexture.access = 'write-only';
          handler._recordTelemetryWarningOnce(
            `bgl-storage-rw:${fmt}`,
            `bind group layout storageTexture format ${fmt} does not support read-write access; downgrading to write-only`
          );
        }
        if (
          entry.storageTexture.viewDimension === 'cube' ||
          entry.storageTexture.viewDimension === 'cube-array'
        ) {
          const origDim = entry.storageTexture.viewDimension;
          entry.storageTexture.viewDimension = '2d-array';
          handler._recordTelemetryWarningOnce(
            `bgl-storage-dim:${origDim}`,
            `bind group layout storageTexture dimension ${origDim} unsupported; remapping to 2d-array`
          );
        }
      }
      entryByBinding.set(entry.binding, entry);
      if (entry.binding !== i) sequentialBindings = false;
      if (isRtArenaBinding(entry.binding)) hasRtArenaBindings = true;
      entries.push(entry);
    }
    const guards = getLayoutGuards();
    if (guards) {
      const limitCheck = guards.checkPerStageBindingLimits(
        entries,
        handler.device,
        null,
        _scratchLimitCheck
      );
      if (!limitCheck.ok) {
        if (handler.telemetry) {
          handler.telemetry.stageLimitLayoutSkips =
            (handler.telemetry.stageLimitLayoutSkips || 0) + 1;
          handler.telemetry.overLimitBindGroupLayouts =
            (handler.telemetry.overLimitBindGroupLayouts || 0) + 1;
        }
        handler._recordTelemetryWarningOnce(
          `bgl-over-limit:${id}:${limitCheck.stage}:${limitCheck.category}`,
          `bind group layout ${id}: exceeds device per-stage limit (${limitCheck.reason}); skipping createBindGroupLayout`
        );
        handler.bindGroupLayouts.set(id, {
          layout: null,
          overLimits: true,
          overLimitsReason: limitCheck.reason,
          entries,
          entryByBinding,
          hasBindingArrays,
          hasRtArenaBindings,
          sequentialBindings,
          dynamicOffsetIndices: dynamicOffsetIndicesForLayoutEntries(entries),
        });
        if (hasBindingArrays && handler.telemetry) handler.telemetry.bindingArrayLayouts += 1;
        return true;
      }
    }
    const contentKey = contentId !== 0n ? `bgl:${contentId.toString(16)}` : null;
    let layout = contentKey ? handler.layoutsByContent.get(contentKey) : undefined;
    if (layout && layout.destroyed === true) {
      handler.layoutsByContent.delete(contentKey);
      layout = undefined;
    }
    if (!layout) {
      try {
        layout = handler.device.createBindGroupLayout({ entries });
      } catch (err) {
        handler._packetError = `bind group layout ${id}: ${String(
          err && err.message ? err.message : err
        )}`;
        return false;
      }
      if (contentKey) {
        if (handler.layoutsByContent.has(contentKey)) {
          handler.layoutsByContent.delete(contentKey);
        } else if (handler.layoutsByContent.size >= MAX_LAYOUTS_BY_CONTENT) {
          const oldestContentKey = handler.layoutsByContent.keys().next().value;
          if (oldestContentKey !== undefined) {
            handler.layoutsByContent.delete(oldestContentKey);
          }
        }
        handler.layoutsByContent.set(contentKey, layout);
      }
    }
    handler.bindGroupLayouts.set(id, {
      layout,
      entries,
      entryByBinding,
      hasBindingArrays,
      hasRtArenaBindings,
      sequentialBindings,
      dynamicOffsetIndices: dynamicOffsetIndicesForLayoutEntries(entries),
    });
    handler._invalidatePresentXCacheForResource(id);
    invalidateRemappedBindGroupsForResourceOnly(handler, id);
    if (handler._v2BindGroupDedupCache) {
      handler._v2BindGroupDedupCache.invalidateResource(id);
    }
    if (hasBindingArrays) handler.telemetry.bindingArrayLayouts += 1;
    return true;
  }

  function emptyBindGroupLayout(handler) {
    if (!handler.emptyLayout || handler.emptyLayout.destroyed === true) {
      handler.emptyLayout = handler.device.createBindGroupLayout({ entries: [] });
    }
    return handler.emptyLayout;
  }

  function createPipelineLayout(handler, view, offset, payloadBytes) {
    if (
      !hasPacketBytes(view, offset, payloadBytes, CREATE_PIPELINE_LAYOUT_HEADER_BYTES) ||
      typeof view.getBigUint64 !== 'function'
    ) {
      return false;
    }
    const id = view.getUint32(offset, true);
    const count = view.getUint32(offset + 4, true);
    const flags = view.getUint32(offset + 8, true);
    const contentId = view.getBigUint64(offset + 16, true);
    let layout;
    let meta = {
      groupCount: count,
      isSingleGroup0: false,
      sequentialGroup0: false,
      group0HasEntries: false,
      group0Entries: null,
      group3HasEntries: false,
      hasRtArenaGroup3: false,
      requiredGroupsMask: 0,
      groupBglIds: null,
    };
    if ((flags & MANIFEST_REFERENCE_FLAG) !== 0) {
      layout =
        handler.resolveManifestLayout && handler.resolveManifestLayout('pipelineLayout', contentId);
      if (!layout) {
        handler._packetError = `manifest pipeline layout 0x${contentId.toString(16)} unavailable`;
        return false;
      }
    } else {
      if (
        count > MAX_PIPELINE_LAYOUT_GROUPS ||
        CREATE_PIPELINE_LAYOUT_HEADER_BYTES + count * 4 > payloadBytes
      ) {
        return false;
      }
      const explicitMaxGroups =
        handler.device &&
        handler.device.limits &&
        typeof handler.device.limits.maxBindGroups === 'number' &&
        handler.device.limits.maxBindGroups >= 1
          ? Math.floor(handler.device.limits.maxBindGroups)
          : null;
      const effectiveGroupCount =
        explicitMaxGroups !== null && count > explicitMaxGroups ? explicitMaxGroups : count;
      if (effectiveGroupCount < count) {
        handler._recordTelemetryWarningOnce(
          `pl-max-bind-groups:${count}:${explicitMaxGroups}`,
          `pipeline layout ${id}: clamped group count ${count} to device limit maxBindGroups=${explicitMaxGroups}`
        );
      }
      const bindGroupLayouts = [];
      const groupBglIds = new Array(effectiveGroupCount);
      let requiredGroupsMask = 0;
      let group0Record = null;
      let group3Record = null;
      let anyGroupOverLimits = false;
      let overLimitsReason = null;
      _scratchPipelineGroupEntries.length = 0;
      for (let g = 0; g < effectiveGroupCount; g++) {
        const bglId = view.getUint32(offset + CREATE_PIPELINE_LAYOUT_HEADER_BYTES + g * 4, true);
        const record = bglId !== 0 ? handler.bindGroupLayouts.get(bglId) : null;
        if (bglId !== 0 && !record) {
          _scratchPipelineGroupEntries.length = 0;
          handler._packetError = `pipeline layout ${id}: unknown bind group layout ${bglId}`;
          const trace = handler.processor && handler.processor._bgTrace;
          if (trace) trace.noteUnknownObject('bgl', bglId, 'pipeline_layout', id, handler.processor);
          return false;
        }
        if (record && record.layout && record.layout.destroyed === true) {
          _scratchPipelineGroupEntries.length = 0;
          handler._packetError = `pipeline layout ${id}: bind group layout ${bglId} is destroyed`;
          return false;
        }
        groupBglIds[g] = bglId;
        if (
          g < 31 &&
          record &&
          (record.entries === null || (Array.isArray(record.entries) && record.entries.length > 0))
        ) {
          requiredGroupsMask |= 1 << g;
        }
        if (g === 0) group0Record = record;
        else if (g === RT_ARENA_GROUP_INDEX) group3Record = record;
        if (record && (record.overLimits || !record.layout)) {
          anyGroupOverLimits = true;
          if (!overLimitsReason) {
            overLimitsReason = record.overLimitsReason || 'per-stage binding limit exceeded';
          }
        } else if (record && Array.isArray(record.entries) && record.entries.length > 0) {
          _scratchPipelineGroupEntries.push(record.entries);
        }
        if (!anyGroupOverLimits) {
          bindGroupLayouts.push(record ? record.layout : handler._emptyBindGroupLayout());
        }
      }
      const guards = getLayoutGuards();
      if (!anyGroupOverLimits && guards && _scratchPipelineGroupEntries.length > 0) {
        const limitCheck = guards.checkPerStageBindingLimits(
          _scratchPipelineGroupEntries,
          handler.device,
          null,
          _scratchLimitCheck
        );
        if (!limitCheck.ok) {
          anyGroupOverLimits = true;
          overLimitsReason = limitCheck.reason;
          if (handler.telemetry) {
            handler.telemetry.stageLimitLayoutSkips =
              (handler.telemetry.stageLimitLayoutSkips || 0) + 1;
          }
          handler._recordTelemetryWarningOnce(
            `pl-over-limit:${id}:${limitCheck.stage}:${limitCheck.category}`,
            `pipeline layout ${id}: combined groups exceed device per-stage limit (${limitCheck.reason}); falling back to auto layout`
          );
        }
      }
      _scratchPipelineGroupEntries.length = 0;
      if (anyGroupOverLimits) {
        if (handler.telemetry) {
          handler.telemetry.overLimitPipelineLayouts =
            (handler.telemetry.overLimitPipelineLayouts || 0) + 1;
        }
        layout = 'auto';
        meta = {
          groupCount: effectiveGroupCount,
          isSingleGroup0: false,
          sequentialGroup0: false,
          group0HasEntries: Boolean(
            group0Record &&
              (group0Record.entries === null ||
                (Array.isArray(group0Record.entries) && group0Record.entries.length > 0))
          ),
          group0Entries: [],
          group3HasEntries: Boolean(
            group3Record &&
              (group3Record.entries === null ||
                (Array.isArray(group3Record.entries) && group3Record.entries.length > 0))
          ),
          hasRtArenaGroup3: Boolean(group3Record && group3Record.hasRtArenaBindings),
          requiredGroupsMask,
          groupBglIds,
          overLimits: true,
          overLimitsReason,
        };
        handler.pipelineLayouts.set(id, layout);
        handler.pipelineLayoutMeta.set(id, meta);
        return true;
      }
      try {
        layout = handler.device.createPipelineLayout({ bindGroupLayouts });
      } catch (err) {
        handler._packetError = `pipeline layout ${id}: ${String(
          err && err.message ? err.message : err
        )}`;
        return false;
      }
      meta = {
        groupCount: effectiveGroupCount,
        isSingleGroup0: effectiveGroupCount === 1 && group0Record !== null,
        sequentialGroup0: Boolean(
          effectiveGroupCount === 1 && group0Record && group0Record.sequentialBindings
        ),
        group0HasEntries: Boolean(
          group0Record &&
            (group0Record.entries === null ||
              (Array.isArray(group0Record.entries) && group0Record.entries.length > 0))
        ),
        group0Entries: group0Record ? group0Record.entries : null,
        group3HasEntries: Boolean(
          group3Record &&
            (group3Record.entries === null ||
              (Array.isArray(group3Record.entries) && group3Record.entries.length > 0))
        ),
        hasRtArenaGroup3: Boolean(group3Record && group3Record.hasRtArenaBindings),
        requiredGroupsMask,
        groupBglIds,
      };
    }
    handler.pipelineLayouts.set(id, layout);
    handler.pipelineLayoutMeta.set(id, meta);
    return true;
  }

  function layoutFor(handler, layoutId) {
    if (layoutId === 0) return 'auto';
    const layout = handler.pipelineLayouts.get(layoutId);
    if (!layout) {
      handler._packetError = `unknown pipeline layout ${layoutId}`;
      const trace = handler.processor && handler.processor._bgTrace;
      if (trace) trace.noteUnknownObject('pl', layoutId, 'pipeline', 0, handler.processor);
    }
    return layout || null;
  }

  function createSampler(handler, view, offset, payloadBytes = null) {
    const avail =
      payloadBytes !== null && payloadBytes !== undefined
        ? payloadBytes
        : view && Number.isInteger(offset) && offset >= 0
          ? view.byteLength - offset
          : -1;
    if (!hasPacketBytes(view, offset, avail, CREATE_SAMPLER2_PACKET_BYTES)) return false;
    const decoded = decodeSampler2Packet(view, offset);
    if (!decoded) return false;
    const id = decoded.id;
    const desc = sanitizeSamplerDescriptor(decoded.descriptor);
    let sampler;
    try {
      sampler = handler.device.createSampler(desc);
    } catch (err) {
      handler._packetError = `sampler ${id}: ${String(err && err.message ? err.message : err)}`;
      return false;
    }
    handler.processor.samplers.set(id, sampler);
    handler.samplerMeta.set(id, {
      comparison: desc.compare !== undefined,
      filtering: isSamplerFilteringDesc(desc),
    });
    handler._invalidatePresentXCacheForResource(id);
    invalidateRemappedBindGroupsForResourceOnly(handler, id);
    if (handler._v2BindGroupDedupCache) {
      handler._v2BindGroupDedupCache.invalidateResource(id);
    }
    return true;
  }

  const exportedApi = Object.freeze({
    CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES,
    CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES,
    CREATE_PIPELINE_LAYOUT_HEADER_BYTES,
    CREATE_BIND_GROUP2_HEADER_BYTES,
    CREATE_BIND_GROUP2_ENTRY_BYTES,
    SET_BIND_GROUP2_HEADER_BYTES,
    CREATE_SAMPLER2_PACKET_BYTES,
    MAX_BIND_GROUP_LAYOUT_ENTRIES,
    MAX_PIPELINE_LAYOUT_GROUPS,
    MAX_BIND_GROUP_ENTRIES,
    MAX_DYNAMIC_OFFSETS,
    MAX_BIND_GROUP_INDEX,
    MAX_LAYOUTS_BY_CONTENT,
    hasPacketBytes,
    decodeCreateBindGroupLayoutHeader,
    decodeCreatePipelineLayoutHeader,
    decodeCreateBindGroup2Header,
    syncRemappedBgResourceIndexes,
    linkRemappedBgResourceDeps,
    unlinkRemappedBgResourceDeps,
    isRemappedBgLive,
    evictStaleRemappedBgKey,
    invalidateRemappedBindGroupsForResourceOnly,
    parseRemappedBgKeyPipeline,
    parseRemappedBgKeyBindGroupId,
    addRemappedBgIndexes,
    removeRemappedBgFromPipelineIndex,
    removeRemappedBgFromBindGroupIndex,
    invalidateRemappedBindGroupsForPipeline,
    invalidateRemappedBindGroupsForBindGroup,
    invalidateRemappedBindGroupsForBindGroupOnly,
    bumpResourceMutationEpoch,
    touchRemappedBgClockRef,
    cacheRemappedBindGroup,
    cachePresentXBindGroup,
    invalidatePresentXCacheForResource,
    invalidatePresentXCache,
    getOrCreatePresentXPlaneBindGroup,
    createBindGroupLayout,
    emptyBindGroupLayout,
    createPipelineLayout,
    layoutFor,
    createSampler,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupLayoutCodec = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupLayoutCodec = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
