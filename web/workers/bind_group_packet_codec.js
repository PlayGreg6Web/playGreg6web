// Cohesive binary packet decoders, descriptor normalizers, auto-layout remapping,
// PresentX bind-group caching, and fallback resource synthesis for CreateBindGroupLayout,
// CreatePipelineLayout, CreateBindGroup2, SetBindGroup2, and CreateSampler2 packets
// extracted from web/workers/render_state_packets.js (Issue #2370).
//
// Orchestrates cohesive <= 1,500-line sibling modules (wgsl_binding_parser.js,
// bind_group_fallback_resources.js, bind_group_layout_codec.js, bind_group_remap_picker.js,
// bind_group_auto_remap.js, bind_group_v2_entry_resolver.js, bind_group_v2_builder.js)
// while hosting SetBindGroup2 & stale bind-group rebuilding and preserving 100% export parity.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupPacketCodec) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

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
      'bind_group_packet_codec.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'bind_group_packet_codec.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  // Self-contained sibling loading in topological dependency order.
  // In Node CJS (require) and classic Web Worker (importScripts) all 7 siblings resolve
  // synchronously here. In bare VM sandboxes without importScripts, bindSiblingFn keeps
  // every exported entry a callable function that resolves lazily once sibling globals appear.
  const wgslParser = resolveSiblingModule(
    'PlayGta6WgslBindingParser',
    './wgsl_binding_parser.js'
  );
  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  const layoutCodec = resolveSiblingModule(
    'PlayGta6BindGroupLayoutCodec',
    './bind_group_layout_codec.js'
  );
  const remapPicker = resolveSiblingModule(
    'PlayGta6BindGroupRemapPicker',
    './bind_group_remap_picker.js'
  );
  const autoRemap = resolveSiblingModule(
    'PlayGta6BindGroupAutoRemap',
    './bind_group_auto_remap.js'
  );
  const v2EntryResolver = resolveSiblingModule(
    'PlayGta6BindGroupV2EntryResolver',
    './bind_group_v2_entry_resolver.js'
  );
  const v2Builder = resolveSiblingModule(
    'PlayGta6BindGroupV2Builder',
    './bind_group_v2_builder.js'
  );
  const remapFastIdxMod = resolveSiblingModule('PlayGta6BindGroupRemapFastIndex', './bind_group_remap_fast_index.js');
  const aliasSummaryMod = resolveSiblingModule('PlayGta6WgpuBindGroupAliasSummary', './wgpu_bindgroup_alias_summary.js');
  const isVerifiedAtCurrentEpoch =
    remapFastIdxMod && typeof remapFastIdxMod.isVerifiedAtCurrentEpoch === 'function'
      ? remapFastIdxMod.isVerifiedAtCurrentEpoch
      : () => false;
  const stampVerifiedEpoch =
    remapFastIdxMod && typeof remapFastIdxMod.stampVerifiedEpoch === 'function'
      ? remapFastIdxMod.stampVerifiedEpoch
      : () => {};
  const clearVerifiedEpoch =
    remapFastIdxMod && typeof remapFastIdxMod.clearVerifiedEpoch === 'function'
      ? remapFastIdxMod.clearVerifiedEpoch
      : () => {};
  const invalidateRemappedBindGroupsForBindGroupOnly =
    layoutCodec && typeof layoutCodec.invalidateRemappedBindGroupsForBindGroupOnly === 'function'
      ? layoutCodec.invalidateRemappedBindGroupsForBindGroupOnly
      : (handler, bgId) => handler._invalidateRemappedBindGroupsForBindGroup(bgId);

  function bindSiblingFn(mod, globalKey, fnName) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function lazyBindGroupCodecDispatch() {
      const live =
        (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
        (globalScope && globalScope[globalKey]);
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(this, arguments);
      }
      throw new Error(
        `bind_group_packet_codec.js: ${globalKey}.${fnName} is unavailable (load sibling module first)`
      );
    };
  }

  const {
    BIND_RESOURCE_TYPE,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_TEXTURE_VIEW_DESC,
    isCombinedDepthStencilFormat,
    resolveEffectiveViewFormat,
    isTextureSampleTypeCompatible,
  } = enums;

  const {
    decodeSetBindGroup2Packet,
    decodeSampler2Packet,
    decodeTextureViewDesc,
    decodeBindGroupLayoutEntry,
    sanitizeSamplerDescriptor,
    normalizeDynamicOffsets,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
  } = passCodec;

  const CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES =
    (layoutCodec && layoutCodec.CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES) || 24;
  const CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES =
    (layoutCodec && layoutCodec.CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES) || 24;
  const CREATE_PIPELINE_LAYOUT_HEADER_BYTES =
    (layoutCodec && layoutCodec.CREATE_PIPELINE_LAYOUT_HEADER_BYTES) || 24;
  const CREATE_BIND_GROUP2_HEADER_BYTES =
    (layoutCodec && layoutCodec.CREATE_BIND_GROUP2_HEADER_BYTES) || 16;
  const CREATE_BIND_GROUP2_ENTRY_BYTES =
    (layoutCodec && layoutCodec.CREATE_BIND_GROUP2_ENTRY_BYTES) || 48;
  const SET_BIND_GROUP2_HEADER_BYTES =
    (layoutCodec && layoutCodec.SET_BIND_GROUP2_HEADER_BYTES) || 16;
  const MAX_DYNAMIC_OFFSETS = (layoutCodec && layoutCodec.MAX_DYNAMIC_OFFSETS) || 64;
  const MAX_BIND_GROUP_INDEX = (layoutCodec && layoutCodec.MAX_BIND_GROUP_INDEX) || 31;
  const MAX_LAYOUTS_BY_CONTENT = (layoutCodec && layoutCodec.MAX_LAYOUTS_BY_CONTENT) || 4096;

  const extractBindingMinSize = bindSiblingFn(
    wgslParser,
    'PlayGta6WgslBindingParser',
    'extractBindingMinSize'
  );
  const classifyIntegerTextureSampleType = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'classifyIntegerTextureSampleType'
  );
  const getCachedDeviceBufferLimits = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'getCachedDeviceBufferLimits'
  );
  const copyViewDescWithOverrides = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'copyViewDescWithOverrides'
  );
  const isMarkedDestroyedObject = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'isMarkedDestroyedObject'
  );
  const resolveTextureTwins = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'resolveTextureTwins'
  );
  const unwrapTwinView = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'unwrapTwinView'
  );
  const resolveTwinFormat = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'resolveTwinFormat'
  );
  const resolveTwinSampleType = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'resolveTwinSampleType'
  );
  const isTwinCompatibleWithExpectedSampleType = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'isTwinCompatibleWithExpectedSampleType'
  );
  const acquireZeroPaddedBufferCopy = bindSiblingFn(
    fallbackRes,
    'PlayGta6BindGroupFallbackResources',
    'acquireZeroPaddedBufferCopy'
  );
  const resolveSampleTypeHints = bindSiblingFn(
    v2EntryResolver,
    'PlayGta6BindGroupV2EntryResolver',
    'resolveSampleTypeHints'
  );
  const isKnownNonIntegerTextureFormat = bindSiblingFn(
    v2EntryResolver,
    'PlayGta6BindGroupV2EntryResolver',
    'isKnownNonIntegerTextureFormat'
  );
  const recordScratchNonIntegerBinding = bindSiblingFn(
    v2EntryResolver,
    'PlayGta6BindGroupV2EntryResolver',
    'recordScratchNonIntegerBinding'
  );
  const flushSampleTypeHintsForLayout = bindSiblingFn(
    v2EntryResolver,
    'PlayGta6BindGroupV2EntryResolver',
    'flushSampleTypeHintsForLayout'
  );
  const BindGroupEntryPoolCtor =
    (fallbackRes && fallbackRes.BindGroupEntryPoolCtor) || null;

  // ---- SetBindGroup2, explicit dynamic offset sanitization, & stale bind-group rebuilding ----

  const SANITIZE_DYN_RING_SIZE = 16;
  const LIVENESS_KIND_TEX = 1;
  const LIVENESS_KIND_BUF = 2;
  const LIVENESS_KIND_SMP = 3;
  const LIVENESS_KIND_DUMMY_TEX = 4;
  const LIVENESS_KIND_DUMMY_BUF = 5;

  function invalidateLiveness(desc) {
    desc._livenessPlan = null;
    clearVerifiedEpoch(desc);
    return false;
  }

  function packRebuildResult(handler, bindGroup, bindGroupDesc) {
    let scratch = handler._rebuildResultScratch;
    if (!scratch) {
      scratch = { bindGroup: null, bindGroupDesc: null };
      handler._rebuildResultScratch = scratch;
    }
    scratch.bindGroup = bindGroup;
    scratch.bindGroupDesc = bindGroupDesc;
    return scratch;
  }

  function acquireSanitizedOffsetsArray(handler, rawOffsets, len) {
    let out;
    if (handler && typeof handler._acquireDynamicOffsetsArray === 'function') {
      out = handler._acquireDynamicOffsetsArray(len);
    } else {
      const ring =
        (handler && handler._sanitizeDynRing) ||
        (handler ? (handler._sanitizeDynRing = new Array(SANITIZE_DYN_RING_SIZE)) : new Array(SANITIZE_DYN_RING_SIZE));
      let cursor = handler ? (handler._sanitizeDynRingCursor | 0) : 0;
      let slotIdx = cursor & (SANITIZE_DYN_RING_SIZE - 1);
      if (ring[slotIdx] === rawOffsets) {
        cursor = (cursor + 1) & (SANITIZE_DYN_RING_SIZE - 1);
        slotIdx = cursor;
      }
      if (handler) handler._sanitizeDynRingCursor = (cursor + 1) & (SANITIZE_DYN_RING_SIZE - 1);
      out = ring[slotIdx];
      if (!out) out = ring[slotIdx] = new Array(len);
      else out.length = len;
    }
    for (let k = 0; k < len; k += 1) out[k] = rawOffsets[k];
    return out;
  }

  function sanitizeExplicitDynamicOffsets(handler, bindGroupId, bindGroupDesc, rawOffsets) {
    const slotMetaList =
      bindGroupDesc && bindGroupDesc.dynamicSlotMeta ? bindGroupDesc.dynamicSlotMeta : null;
    if (!slotMetaList || !rawOffsets || rawOffsets.length === 0) return rawOffsets;
    const len = rawOffsets.length;
    const cachedLimits = getCachedDeviceBufferLimits(handler);
    const uniformAlign = cachedLimits.minUniformAlign;
    const storageAlign = cachedLimits.minStorageAlign;
    const uniformIsPow2 = uniformAlign > 1 && (uniformAlign & (uniformAlign - 1)) === 0;
    const storageIsPow2 = storageAlign > 1 && (storageAlign & (storageAlign - 1)) === 0;
    let out = null;
    for (let i = 0; i < len; i += 1) {
      const slot = i < slotMetaList.length ? slotMetaList[i] : null;
      if (!slot) continue;
      const rawOff = rawOffsets[i];
      if (slot.isDummy) {
        if (rawOff !== 0) {
          if (!out) out = acquireSanitizedOffsetsArray(handler, rawOffsets, len);
          out[i] = 0;
          handler.telemetry.dynamicOffsetClamps += 1;
          handler._recordTelemetryWarningOnce(
            `sbg-dynoffset-dummy:${bindGroupDesc.layoutId}:${i}`,
            `SetBindGroup2: zeroed dynamicOffset[${i}]=${rawOff} for dummy fallback buffer in bind group ${bindGroupId}`
          );
        }
        continue;
      }
      const isUniformSlot = slot.type === 'uniform';
      const align = isUniformSlot ? uniformAlign : storageAlign;
      const isPow2 = isUniformSlot ? uniformIsPow2 : storageIsPow2;
      let effOff = rawOff;
      let adjusted = false;
      if ((effOff >>> 0) === effOff) {
        if (isPow2) {
          const mask = align - 1;
          if ((effOff & mask) !== 0) { effOff = (effOff & ~mask) >>> 0; adjusted = true; }
        } else if (align > 1 && effOff % align !== 0) {
          effOff = Math.floor(effOff / align) * align;
          adjusted = true;
        }
      } else if (typeof effOff !== 'number' || !Number.isFinite(effOff) || effOff < 0) {
        effOff = 0;
        adjusted = true;
      } else if (align > 1 && effOff % align !== 0) {
        effOff = Math.floor(effOff / align) * align;
        adjusted = true;
      }
      if (
        slot.bufferSize !== null &&
        slot.baseOffset + effOff + slot.bindingSize > slot.bufferSize
      ) {
        const maxAllowed = slot.bufferSize - slot.baseOffset - slot.bindingSize;
        effOff =
          maxAllowed > 0 && align > 0
            ? isPow2 && (maxAllowed >>> 0) === maxAllowed
              ? (maxAllowed & ~(align - 1)) >>> 0
              : Math.floor(maxAllowed / align) * align
            : 0;
        adjusted = true;
      }
      if (adjusted) {
        if (!out) out = acquireSanitizedOffsetsArray(handler, rawOffsets, len);
        out[i] = effOff;
        handler.telemetry.dynamicOffsetClamps += 1;
        handler._recordTelemetryWarningOnce(
          `sbg-dynoffset-clamp:${bindGroupDesc.layoutId}:${i}:${align}`,
          `SetBindGroup2: clamped/aligned dynamicOffset[${i}] from ${rawOff} to ${effOff} (align=${align})`
        );
      }
    }
    return out || rawOffsets;
  }

  function buildBindGroupLivenessPlan(resources) {
    const checkObjs = [];
    const mapKinds = [];
    const mapIds = [];
    const mapObjs = [];
    for (let i = 0, len = resources.length; i < len; i += 1) {
      const r = resources[i];
      if (!r) continue;
      const br = r.boundResource !== undefined ? r.boundResource : r.resource;
      if (br && typeof br === 'object') {
        checkObjs.push(br);
        if (br.buffer) checkObjs.push(br.buffer);
        if (br.texture) checkObjs.push(br.texture);
      }
      const texId = r.planeTextureId;
      const bufId = r.bufferId;
      if (r.entryUsedDummy !== true) {
        if (typeof texId === 'number' && texId > 0 && Number.isInteger(texId) && r.textureObj) {
          mapKinds.push(LIVENESS_KIND_TEX); mapIds.push(texId); mapObjs.push(r.textureObj);
        } else if (typeof bufId === 'number' && bufId > 0 && Number.isInteger(bufId) && r.bufferObj) {
          mapKinds.push(LIVENESS_KIND_BUF); mapIds.push(bufId); mapObjs.push(r.bufferObj);
        } else {
          const smpId = r.samplerId;
          if (typeof smpId === 'number' && smpId > 0 && Number.isInteger(smpId) && r.resource) {
            mapKinds.push(LIVENESS_KIND_SMP); mapIds.push(smpId); mapObjs.push(r.resource);
          }
        }
      } else if (typeof texId === 'number' && texId > 0 && Number.isInteger(texId) && r.textureObj === null) {
        mapKinds.push(LIVENESS_KIND_DUMMY_TEX); mapIds.push(texId); mapObjs.push(null);
      } else if (typeof bufId === 'number' && bufId > 0 && Number.isInteger(bufId) && r.bufferObj === null) {
        mapKinds.push(LIVENESS_KIND_DUMMY_BUF); mapIds.push(bufId); mapObjs.push(null);
      }
    }
    return {
      resources,
      len: resources.length,
      checkObjs,
      mapKinds: mapKinds.length > 0 ? new Uint8Array(mapKinds) : null,
      mapIds: mapIds.length > 0 ? mapIds : null,
      mapObjs: mapObjs.length > 0 ? mapObjs : null,
    };
  }

  function isBindGroupDescriptorLive(handler, bindGroup, bindGroupDesc, resolvedLayoutRec) {
    if (!bindGroup || typeof bindGroup !== 'object' || bindGroup.destroyed === true) return false;
    if (!bindGroupDesc || typeof bindGroupDesc !== 'object') return true;
    if (bindGroupDesc.device !== undefined && bindGroupDesc.device !== handler.device) {
      return invalidateLiveness(bindGroupDesc);
    }
    const liveGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    if (bindGroupDesc.deviceGen !== undefined && bindGroupDesc.deviceGen !== liveGen) {
      return invalidateLiveness(bindGroupDesc);
    }
    const destroyedSet = handler._destroyedDummyObjects || null;
    if (
      typeof bindGroupDesc.layoutId === 'number' &&
      bindGroupDesc.layoutId > 0 &&
      bindGroupDesc.layout !== undefined
    ) {
      const descLayout = bindGroupDesc.layout;
      if (
        descLayout &&
        (descLayout.destroyed === true || (destroyedSet !== null && destroyedSet.has(descLayout)))
      ) {
        return invalidateLiveness(bindGroupDesc);
      }
      const layoutRec =
        resolvedLayoutRec !== undefined
          ? resolvedLayoutRec
          : handler.bindGroupLayouts.get(bindGroupDesc.layoutId);
      if (!layoutRec || layoutRec.layout !== descLayout) return invalidateLiveness(bindGroupDesc);
    }
    const resources = bindGroupDesc.resources;
    if (!Array.isArray(resources) || resources.length === 0) return true;
    if (isVerifiedAtCurrentEpoch(bindGroupDesc, handler, liveGen)) return true;
    let plan = bindGroupDesc._livenessPlan;
    if (!plan || plan.resources !== resources || plan.len !== resources.length) {
      plan = buildBindGroupLivenessPlan(resources);
      bindGroupDesc._livenessPlan = plan;
    }
    const checkObjs = plan.checkObjs;
    for (let i = 0, n = checkObjs.length; i < n; i += 1) {
      const obj = checkObjs[i];
      if (obj.destroyed === true || (destroyedSet !== null && destroyedSet.has(obj))) {
        return invalidateLiveness(bindGroupDesc);
      }
    }
    const mapKinds = plan.mapKinds;
    if (mapKinds !== null) {
      const proc = handler.processor || null;
      const textures = proc && proc.textures;
      const buffers = proc && proc.buffers;
      const samplers = proc && proc.samplers;
      const mapIds = plan.mapIds;
      const mapObjs = plan.mapObjs;
      for (let i = 0, n = mapKinds.length; i < n; i += 1) {
        const k = mapKinds[i];
        const id = mapIds[i];
        if (k === LIVENESS_KIND_TEX) {
          const obj = mapObjs[i];
          if (obj.destroyed === true || (textures && textures.get(id) !== obj)) return invalidateLiveness(bindGroupDesc);
        } else if (k === LIVENESS_KIND_BUF) {
          const obj = mapObjs[i];
          if (obj.destroyed === true || (buffers && buffers.get(id) !== obj)) return invalidateLiveness(bindGroupDesc);
        } else if (k === LIVENESS_KIND_SMP) {
          const obj = mapObjs[i];
          if (obj.destroyed === true || (samplers && samplers.get(id) !== obj)) return invalidateLiveness(bindGroupDesc);
        } else if (k === LIVENESS_KIND_DUMMY_TEX) {
          const remat = textures ? textures.get(id) : null;
          if (remat && remat.destroyed !== true) return invalidateLiveness(bindGroupDesc);
        } else if (k === LIVENESS_KIND_DUMMY_BUF) {
          const remat = buffers ? buffers.get(id) : null;
          if (remat && remat.destroyed !== true) return invalidateLiveness(bindGroupDesc);
        }
      }
    }
    stampVerifiedEpoch(bindGroupDesc, handler, liveGen);
    return true;
  }

  function findLayoutEntryForBinding(layoutRec, binding) {
    if (!layoutRec) return null;
    if (layoutRec.entryByBinding) {
      const direct = layoutRec.entryByBinding.get(binding);
      if (direct) return direct;
    }
    if (Array.isArray(layoutRec.entries)) {
      for (let i = 0; i < layoutRec.entries.length; i += 1) {
        const le = layoutRec.entries[i];
        if (!le) continue;
        if (le.binding === binding) return le;
        if (
          le.bindingArraySize >= 1 &&
          binding >= le.binding &&
          binding < le.binding + le.bindingArraySize
        ) {
          return le;
        }
      }
    }
    return null;
  }

  function rebuildStaleBindGroupForSetBindGroup(handler, bindGroupId, bindGroupDesc) {
    const proc = handler.processor || null;
    if (!proc || !handler.device || typeof handler.device.createBindGroup !== 'function') {
      return null;
    }
    // 1. Prefer replaying the retained CreateBindGroup2 packet when available so re-materialized
    //    same-ID textures/buffers/samplers bind with full validation and zero-pad fidelity.
    if (
      !handler._rebuildingStaleBindGroup &&
      proc._recreatingEvictedBindGroupId !== bindGroupId &&
      proc._deviceRecovery &&
      typeof proc._deviceRecovery.getReplayBindGroupEntry === 'function' &&
      typeof proc._deviceRecovery.replayOneEntry === 'function'
    ) {
      const replayEntry = proc._deviceRecovery.getReplayBindGroupEntry(proc, bindGroupId);
      if (replayEntry) {
        handler._rebuildingStaleBindGroup = true;
        try {
          if (typeof proc._deviceRecovery.runSyncReplayChunk === 'function') {
            proc._deviceRecovery.runSyncReplayChunk(proc, () => {
              proc._deviceRecovery.replayOneEntry(proc, replayEntry);
            });
          } else {
            proc._deviceRecovery.replayOneEntry(proc, replayEntry);
          }
        } finally {
          handler._rebuildingStaleBindGroup = false;
        }
        const replayedBg = proc.bindGroups.get(bindGroupId) || null;
        const replayedDesc = handler.bindGroupDescriptors.get(bindGroupId) || null;
        if (replayedBg && isBindGroupDescriptorLive(handler, replayedBg, replayedDesc)) {
          if (handler.telemetry) {
            handler.telemetry.staleBindGroupRebuilds =
              (handler.telemetry.staleBindGroupRebuilds || 0) + 1;
          }
          return packRebuildResult(handler, replayedBg, replayedDesc);
        }
      }
    }

    // 2. Direct descriptor-backed rebuild (works even without replay log enabled).
    if (!bindGroupDesc || !Array.isArray(bindGroupDesc.resources)) {
      return null;
    }
    const layoutId = bindGroupDesc.layoutId || 0;
    const layoutRec = layoutId > 0 ? handler.bindGroupLayouts.get(layoutId) || null : null;
    if (!layoutRec || !layoutRec.layout || layoutRec.layout.destroyed === true || layoutRec.overLimits) {
      return null;
    }
    const resources = bindGroupDesc.resources;
    bindGroupDesc._livenessPlan = null;
    const entryPool =
      handler._remapEntryPool ||
      (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
    let pooledBatch = entryPool ? entryPool.acquire(resources.length) : null;
    const entries = pooledBatch ? pooledBatch.entries : new Array(resources.length);
    const dynamicSlotMeta = bindGroupDesc.dynamicSlotMeta || null;
    let rebuiltSampleTypeDummies = null;
    const sampleTypeHints = resolveSampleTypeHints(handler);
    const canNoteNonInteger = Boolean(
      layoutId > 0 &&
        sampleTypeHints &&
        typeof sampleTypeHints.noteBindGroupLayoutNonInteger === 'function'
    );
    const rebuiltNonIntBindings = canNoteNonInteger
      ? handler._scratchRebuildNonIntBindings || (handler._scratchRebuildNonIntBindings = [])
      : null;
    const rebuiltNonIntPool = canNoteNonInteger
      ? handler._scratchRebuildNonIntPool || (handler._scratchRebuildNonIntPool = [])
      : null;
    if (rebuiltNonIntBindings !== null) rebuiltNonIntBindings.length = 0;
    let builtEntriesOk = false;
    try {
    for (let i = 0; i < resources.length; i += 1) {
      const r = resources[i];
      const le = findLayoutEntryForBinding(layoutRec, r.binding);
      let nextRes = null;
      if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0) {
        const liveTex = proc.textures ? proc.textures.get(r.planeTextureId) : null;
        let sampleTypeFallbackFmt = null;
        if (liveTex && liveTex.destroyed !== true) {
          if (
            liveTex === r.textureObj &&
            r.boundResource &&
            r.boundResource.destroyed !== true &&
            !isMarkedDestroyedObject(handler, r.boundResource)
          ) {
            nextRes = r.boundResource;
            if (le && le.texture && r.textureFormat) {
              if (
                rebuiltNonIntBindings !== null &&
                isKnownNonIntegerTextureFormat(r.textureFormat)
              ) {
                recordScratchNonIntegerBinding(
                  rebuiltNonIntBindings,
                  rebuiltNonIntPool,
                  r.binding,
                  r.textureFormat
                );
              }
              if (r.entryUsedDummy) {
                const expSt = le.texture.sampleType || 'float';
                if (!isTextureSampleTypeCompatible(r.textureFormat, expSt, handler.device)) {
                  const intSt = classifyIntegerTextureSampleType(r.textureFormat);
                  if (intSt) {
                    if (rebuiltSampleTypeDummies === null) rebuiltSampleTypeDummies = [];
                    rebuiltSampleTypeDummies.push({
                      binding: r.binding,
                      format: r.textureFormat,
                      sampleType: intSt,
                    });
                  }
                }
              }
            }
          } else {
            const twins = resolveTextureTwins(handler);
            const leTex = le && le.texture ? le.texture : null;
            const expectedSampleType = (leTex && leTex.sampleType) || 'float';
            const liveMeta =
              (handler.textureMeta && handler.textureMeta.get(r.planeTextureId)) ||
              (proc._textureMeta && proc._textureMeta.get(r.planeTextureId)) ||
              null;
            const liveFmt =
              (liveMeta && liveMeta.format) ||
              (liveTex && liveTex.format) ||
              r.textureFormat ||
              null;
            let effViewDesc = r.viewDesc || EMPTY_TEXTURE_VIEW_DESC;
            let effAspect = (effViewDesc && effViewDesc.aspect) || 'all';
            if (leTex && liveFmt && isCombinedDepthStencilFormat(liveFmt) && effAspect === 'all') {
              effAspect = expectedSampleType === 'uint' ? 'stencil-only' : 'depth-only';
              effViewDesc = copyViewDescWithOverrides(effViewDesc, { aspect: effAspect });
            } else if (le && le.storageTexture && effViewDesc.mipLevelCount !== 1) {
              effViewDesc = copyViewDescWithOverrides(effViewDesc, { mipLevelCount: 1 });
            }
            const effectiveLiveFmt = resolveEffectiveViewFormat(liveFmt, effAspect);
            if (
              leTex &&
              rebuiltNonIntBindings !== null &&
              isKnownNonIntegerTextureFormat(effectiveLiveFmt)
            ) {
              recordScratchNonIntegerBinding(
                rebuiltNonIntBindings,
                rebuiltNonIntPool,
                r.binding,
                effectiveLiveFmt
              );
            }
            const sampleTypeIncompatible = Boolean(
              leTex &&
                effectiveLiveFmt &&
                !isTextureSampleTypeCompatible(effectiveLiveFmt, expectedSampleType, handler.device)
            );
            const rebuildNeedsTwin = Boolean(
              sampleTypeIncompatible &&
                twins &&
                leTex &&
                !leTex.multisampled &&
                (expectedSampleType === 'float' || expectedSampleType === 'depth') &&
                liveFmt &&
                twins.canCreateTwinForFormat(liveFmt, effectiveLiveFmt, expectedSampleType)
            );
            let rawTwin = null;
            let view = null;
            if (rebuildNeedsTwin) {
              rawTwin = twins.getOrCreateTwinView(
                r.planeTextureId,
                liveTex,
                liveMeta,
                effViewDesc,
                expectedSampleType
              );
              const unwrapped = unwrapTwinView(rawTwin);
              if (
                unwrapped &&
                unwrapped.destroyed !== true &&
                isTwinCompatibleWithExpectedSampleType(
                  rawTwin,
                  expectedSampleType,
                  handler.device,
                  expectedSampleType,
                  null
                )
              ) {
                view = unwrapped;
              }
            } else if (!sampleTypeIncompatible) {
              view = handler._textureView(r.planeTextureId, effViewDesc);
            }
            if (view && view.destroyed !== true) {
              nextRes = view;
              r.textureObj = liveTex;
              if (rebuildNeedsTwin) {
                r.texture = null;
                r.textureId = 0;
                r.textureMeta = null;
              } else {
                r.texture = liveTex;
                r.textureId = r.planeTextureId;
                r.textureMeta = liveMeta;
              }
              r.resource = view;
              r.boundResource = view;
              r.layout = layoutRec.layout;
              r.isDummy = false;
              r.entryUsedDummy = false;
              r.isTwinView = rebuildNeedsTwin ? true : undefined;
              r.twinSampleType = rebuildNeedsTwin
                ? resolveTwinSampleType(rawTwin, handler.device, expectedSampleType, null)
                : undefined;
              r.twinFormat = rebuildNeedsTwin ? resolveTwinFormat(rawTwin, null) : undefined;
              r.isWritableTexture = Boolean(
                !rebuildNeedsTwin && le && le.storageTexture && le.storageTexture.access !== 'read-only'
              );
              r.isSampledTexture = Boolean(
                !rebuildNeedsTwin &&
                  !r.isWritableTexture &&
                  (le ? Boolean(le.texture || le.storageTexture) : r.kind === 'texture')
              );
            } else {
              handler._packetError = null;
              if (sampleTypeIncompatible && effectiveLiveFmt) {
                sampleTypeFallbackFmt = effectiveLiveFmt;
              }
            }
          }
        }
        if (!nextRes && le) {
          if (sampleTypeFallbackFmt) {
            const intSt = classifyIntegerTextureSampleType(sampleTypeFallbackFmt);
            if (intSt) {
              if (rebuiltSampleTypeDummies === null) rebuiltSampleTypeDummies = [];
              rebuiltSampleTypeDummies.push({
                binding: r.binding,
                format: sampleTypeFallbackFmt,
                sampleType: intSt,
              });
            }
          }
          nextRes = handler._fallbackResourceForLayoutEntry(le, true, r.binding);
          // Keep textureObj === null only when the texture is currently evicted so re-materialization
          // can automatically rebind it; if a live texture failed createView, set undefined to avoid churn.
          r.textureObj = liveTex && liveTex.destroyed !== true ? undefined : null;
          r.texture = null;
          r.textureId = 0;
          r.textureMeta = null;
          r.resource = nextRes;
          r.boundResource = nextRes;
          r.layout = layoutRec.layout;
          r.isDummy = true;
          r.entryUsedDummy = true;
          r.isTwinView = undefined;
          r.twinSampleType = undefined;
          r.twinFormat = undefined;
          r.isWritableTexture = false;
          r.isSampledTexture = false;
        }
      } else if (Number.isInteger(r.bufferId) && r.bufferId > 0) {
        const liveBuf = proc.buffers ? proc.buffers.get(r.bufferId) : null;
        if (liveBuf && liveBuf.destroyed !== true) {
          const leBuf = le && le.buffer ? le.buffer : null;
          const bufLayoutType = leBuf ? leBuf.type || 'uniform' : r.kind || 'uniform';
          const isStorageBufLayout =
            bufLayoutType === 'storage' || bufLayoutType === 'read-only-storage';
          const leMin = extractBindingMinSize(le);
          const rMin = extractBindingMinSize(r);
          const rawMinBinding = leMin > rMin ? leMin : rMin;
          const neededMin =
            rawMinBinding > 0
              ? isStorageBufLayout
                ? Math.ceil(rawMinBinding / 4) * 4
                : rawMinBinding
              : 0;
          const cachedLimits = getCachedDeviceBufferLimits(handler);
          const maxBindingSize = isStorageBufLayout
            ? cachedLimits.maxStorageBindingSize
            : cachedLimits.maxUniformBindingSize;
          const existingBound =
            liveBuf === r.bufferObj &&
            r.boundResource &&
            r.boundResource.buffer &&
            r.boundResource.buffer.destroyed !== true &&
            !isMarkedDestroyedObject(handler, r.boundResource.buffer)
              ? r.boundResource
              : null;
          const existingBoundSize = existingBound
            ? typeof existingBound.size === 'number' && existingBound.size > 0
              ? existingBound.size
              : typeof existingBound.buffer.size === 'number'
                ? existingBound.buffer.size - (existingBound.offset || 0)
                : null
            : null;
          if (
            existingBound &&
            !(neededMin > 0 && existingBoundSize !== null && existingBoundSize < neededMin)
          ) {
            nextRes = existingBound;
          } else {
            const bufMeta =
              proc._bufferMeta && typeof proc._bufferMeta.get === 'function'
                ? proc._bufferMeta.get(r.bufferId)
                : null;
            const liveUsage =
              typeof liveBuf.usage === 'number'
                ? liveBuf.usage
                : bufMeta && typeof bufMeta.usage === 'number'
                  ? bufMeta.usage
                  : liveBuf.desc && typeof liveBuf.desc.usage === 'number'
                    ? liveBuf.desc.usage
                    : r.bufferUsage;
            const liveSize =
              typeof liveBuf.size === 'number' && Number.isFinite(liveBuf.size) && liveBuf.size >= 0
                ? liveBuf.size
                : bufMeta && typeof bufMeta.byteSize === 'number' && bufMeta.byteSize >= 0
                  ? bufMeta.byteSize
                  : liveBuf.desc && typeof liveBuf.desc.size === 'number' && liveBuf.desc.size >= 0
                    ? liveBuf.desc.size
                    : null;
            const prevOff =
              !r.entryUsedDummy && r.boundResource && typeof r.boundResource.offset === 'number'
                ? r.boundResource.offset
                : 0;
            const requiredBufUsage = isStorageBufLayout
              ? GPU_BUFFER_USAGE_STORAGE
              : GPU_BUFFER_USAGE_UNIFORM;
            const liveUsageOk =
              typeof liveUsage !== 'number' || (liveUsage & requiredBufUsage) !== 0;
            if (liveUsageOk && (liveSize === null || prevOff < liveSize)) {
              const remaining = liveSize !== null ? liveSize - prevOff : null;
              let effSize =
                !r.entryUsedDummy && r.boundResource && typeof r.boundResource.size === 'number'
                  ? liveSize !== null
                    ? Math.min(r.boundResource.size, remaining)
                    : r.boundResource.size
                  : null;
              const rawBound = effSize !== null ? effSize : remaining;
              if (rawBound !== null && rawBound > maxBindingSize) {
                effSize = isStorageBufLayout
                  ? Math.floor(maxBindingSize / 4) * 4
                  : maxBindingSize;
              }
              if (isStorageBufLayout) {
                const curSt = effSize !== null ? effSize : remaining;
                if (curSt !== null && curSt >= 4 && curSt % 4 !== 0) {
                  effSize = Math.floor(curSt / 4) * 4;
                }
              }
              let zeroPaddedBuf = null;
              let undersizedFail = false;
              if (neededMin > 0) {
                const boundSize = effSize !== null ? effSize : remaining;
                if (boundSize !== null && boundSize < neededMin) {
                  if (remaining !== null && remaining >= neededMin && neededMin <= maxBindingSize) {
                    effSize = neededMin;
                  } else if (neededMin <= maxBindingSize) {
                    const copyable = remaining !== null ? Math.min(boundSize, remaining) : boundSize;
                    zeroPaddedBuf = acquireZeroPaddedBufferCopy(
                      handler,
                      r.bufferId,
                      liveBuf,
                      liveUsage,
                      prevOff,
                      copyable,
                      neededMin
                    );
                    if (zeroPaddedBuf) {
                      effSize = neededMin;
                      handler.telemetry.undersizedBufferZeroPads =
                        (handler.telemetry.undersizedBufferZeroPads || 0) + 1;
                    } else {
                      undersizedFail = true;
                    }
                  } else {
                    undersizedFail = true;
                  }
                }
              } else if (isStorageBufLayout) {
                const curSt = effSize !== null ? effSize : remaining;
                if (curSt !== null && curSt < 4) undersizedFail = true;
              }
              if (!undersizedFail) {
                const bindingObj = zeroPaddedBuf
                  ? { buffer: zeroPaddedBuf, offset: 0, size: effSize }
                  : { buffer: liveBuf, offset: prevOff };
                if (!zeroPaddedBuf && effSize !== null && effSize > 0) {
                  bindingObj.size = effSize;
                }
                nextRes = bindingObj;
                r.bufferObj = liveBuf;
                r.buffer = bindingObj.buffer;
                r.offset = bindingObj.offset;
                r.size =
                  typeof bindingObj.size === 'number'
                    ? bindingObj.size
                    : liveSize !== null
                      ? Math.max(0, liveSize - prevOff)
                      : undefined;
                r.bufferSize = zeroPaddedBuf
                  ? (typeof zeroPaddedBuf.size === 'number' && zeroPaddedBuf.size > 0
                      ? zeroPaddedBuf.size
                      : effSize)
                  : liveSize;
                r.resource = bindingObj;
                r.boundResource = bindingObj;
                r.layout = layoutRec.layout;
                r.isDummy = false;
                r.entryUsedDummy = false;
                r.isWritableBuffer = bufLayoutType === 'storage';
                r.isReadOnlyBuffer = !r.isWritableBuffer;
                if (typeof liveUsage === 'number') {
                  r.bufferUsage = liveUsage;
                }
                if (dynamicSlotMeta && Number.isInteger(r.dynamicOffsetIndex)) {
                  const resolvedBufSize =
                    typeof r.bufferSize === 'number' && Number.isFinite(r.bufferSize)
                      ? r.bufferSize
                      : null;
                  const resolvedBindingSize =
                    typeof bindingObj.size === 'number'
                      ? bindingObj.size
                      : resolvedBufSize !== null
                        ? Math.max(0, resolvedBufSize - bindingObj.offset)
                        : rawMinBinding;
                  const slot = dynamicSlotMeta[r.dynamicOffsetIndex];
                  if (slot) {
                    slot.type = bufLayoutType;
                    slot.baseOffset = bindingObj.offset;
                    slot.bindingSize = resolvedBindingSize;
                    slot.bufferSize = resolvedBufSize;
                    slot.isDummy = false;
                  } else if (r.dynamicOffsetIndex >= 0) {
                    dynamicSlotMeta[r.dynamicOffsetIndex] = {
                      type: bufLayoutType,
                      baseOffset: bindingObj.offset,
                      bindingSize: resolvedBindingSize,
                      bufferSize: resolvedBufSize,
                      isDummy: false,
                    };
                  }
                }
              }
            }
          }
        }
        if (!nextRes && le) {
          nextRes = handler._fallbackResourceForLayoutEntry(le, true, r.binding);
          r.bufferObj = liveBuf && liveBuf.destroyed !== true ? undefined : null;
          r.buffer = null;
          r.offset = 0;
          r.size = nextRes && nextRes.buffer && typeof nextRes.buffer.size === 'number' ? nextRes.buffer.size : undefined;
          r.resource = nextRes;
          r.boundResource = nextRes;
          r.layout = layoutRec.layout;
          r.isDummy = true;
          r.entryUsedDummy = true;
          r.isWritableBuffer = false;
          r.isReadOnlyBuffer = false;
          if (dynamicSlotMeta && Number.isInteger(r.dynamicOffsetIndex)) {
            const slot = dynamicSlotMeta[r.dynamicOffsetIndex];
            if (slot) slot.isDummy = true;
          }
        }
      } else if (Number.isInteger(r.samplerId) && r.samplerId > 0) {
        const liveSmp = proc.samplers ? proc.samplers.get(r.samplerId) : null;
        if (liveSmp && liveSmp.destroyed !== true) {
          nextRes = liveSmp;
          r.resource = liveSmp;
          r.boundResource = liveSmp;
          r.isDummy = false;
          r.entryUsedDummy = false;
        } else if (le) {
          nextRes = handler._fallbackResourceForLayoutEntry(le, true, r.binding);
          r.resource = nextRes;
          r.boundResource = nextRes;
          r.isDummy = true;
          r.entryUsedDummy = true;
        }
      } else {
        const cur = r.boundResource !== undefined ? r.boundResource : r.resource;
        const curDead =
          !cur ||
          cur.destroyed === true ||
          (cur.buffer && (cur.buffer.destroyed === true || isMarkedDestroyedObject(handler, cur.buffer))) ||
          (cur.texture && (cur.texture.destroyed === true || isMarkedDestroyedObject(handler, cur.texture))) ||
          isMarkedDestroyedObject(handler, cur);
        if (!curDead) {
          nextRes = cur;
        } else if (le) {
          nextRes = handler._fallbackResourceForLayoutEntry(le, false, r.binding);
          r.resource = nextRes;
          r.boundResource = nextRes;
          r.isDummy = true;
          r.entryUsedDummy = true;
        }
      }
      if (!nextRes) {
        return null;
      }
      if (pooledBatch) {
        entries[i].binding = r.binding;
        entries[i].resource = nextRes;
      } else {
        entries[i] = { binding: r.binding, resource: nextRes };
      }
    }
    builtEntriesOk = true;

    let rebuilt = null;
    let fellBackToAllDummies = false;
    try {
      if (pooledBatch) {
        pooledBatch.desc.layout = layoutRec.layout;
        rebuilt = handler.device.createBindGroup(pooledBatch.desc);
      } else {
        rebuilt = handler.device.createBindGroup({ layout: layoutRec.layout, entries });
      }
      if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.STALE_REBUILD);
    } catch (_err) {
      if (Array.isArray(layoutRec.entries)) {
        fellBackToAllDummies = true;
        try {
          const fallbackEntries = handler._buildAllDummyEntriesForLayout(layoutRec.entries, layoutId);
          rebuilt = handler.device.createBindGroup({
            layout: layoutRec.layout,
            entries: fallbackEntries,
          });
          if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.STALE_REBUILD);
          if (dynamicSlotMeta) {
            for (let di = 0; di < dynamicSlotMeta.length; di += 1) {
              if (dynamicSlotMeta[di]) dynamicSlotMeta[di].isDummy = true;
            }
          }
        } catch (_err2) {
          return null;
        }
      } else {
        return null;
      }
    } finally {
      if (pooledBatch && entryPool) {
        entryPool.release(pooledBatch, fellBackToAllDummies ? null : rebuilt);
        pooledBatch = null;
      }
    }
    if (!rebuilt) return null;
    proc.bindGroups.set(bindGroupId, rebuilt);
    bindGroupDesc.layout = layoutRec.layout;
    bindGroupDesc.device = handler.device || null;
    bindGroupDesc.deviceGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    bindGroupDesc.sampleTypeDummies = rebuiltSampleTypeDummies;
    if (aliasSummaryMod && typeof aliasSummaryMod.attachBindGroupAliasSummary === 'function') aliasSummaryMod.attachBindGroupAliasSummary(bindGroupDesc);
    if (!fellBackToAllDummies) {
      stampVerifiedEpoch(bindGroupDesc, handler, bindGroupDesc.deviceGen);
    } else {
      clearVerifiedEpoch(bindGroupDesc);
    }
    flushSampleTypeHintsForLayout(
      sampleTypeHints,
      layoutId,
      rebuiltNonIntBindings,
      rebuiltSampleTypeDummies
    );
    invalidateRemappedBindGroupsForBindGroupOnly(handler, bindGroupId);
    if (handler.telemetry) {
      handler.telemetry.staleBindGroupRebuilds =
        (handler.telemetry.staleBindGroupRebuilds || 0) + 1;
    }
    return packRebuildResult(handler, rebuilt, bindGroupDesc);
    } finally {
      if (rebuiltNonIntBindings !== null) {
        for (let ni = 0; ni < rebuiltNonIntBindings.length; ni += 1) {
          rebuiltNonIntBindings[ni].format = '';
        }
        rebuiltNonIntBindings.length = 0;
      }
      if (!builtEntriesOk && pooledBatch && entryPool) {
        entryPool.release(pooledBatch, null);
      }
    }
  }

  function setBindGroup(handler, view, offset, payloadBytes) {
    if (
      !view ||
      (offset >>> 0) !== offset ||
      (payloadBytes >>> 0) !== payloadBytes ||
      payloadBytes < SET_BIND_GROUP2_HEADER_BYTES ||
      !(offset + payloadBytes <= view.byteLength) ||
      typeof view.getUint32 !== 'function'
    ) {
      return false;
    }
    const index = view.getUint32(offset, true);
    const bindGroupId = view.getUint32(offset + 4, true);
    const count = view.getUint32(offset + 8, true);
    if (
      index > MAX_BIND_GROUP_INDEX ||
      count > MAX_DYNAMIC_OFFSETS ||
      SET_BIND_GROUP2_HEADER_BYTES + count * 4 > payloadBytes
    ) {
      return false;
    }
    // Resolved now: a later DestroyResource (bind group retired by the runtime) must not affect it.
    let bindGroup = handler.processor.bindGroups.get(bindGroupId) || null;
    let bindGroupDesc = handler.bindGroupDescriptors.get(bindGroupId) || null;
    let isOverLimitBg = Boolean(!bindGroup && bindGroupDesc && bindGroupDesc.overLimits === true);
    if (
      !bindGroup &&
      !isOverLimitBg &&
      handler.processor &&
      typeof handler.processor._ensureBindGroupLiveForBind === 'function' &&
      handler.processor._ensureBindGroupLiveForBind(bindGroupId)
    ) {
      bindGroup = handler.processor.bindGroups.get(bindGroupId) || null;
      bindGroupDesc = handler.bindGroupDescriptors.get(bindGroupId) || null;
      isOverLimitBg = Boolean(!bindGroup && bindGroupDesc && bindGroupDesc.overLimits === true);
    }
    let layoutRec =
      bindGroupDesc && bindGroupDesc.layoutId > 0
        ? handler.bindGroupLayouts.get(bindGroupDesc.layoutId) || null
        : null;
    if (
      bindGroup &&
      !isOverLimitBg &&
      !isBindGroupDescriptorLive(handler, bindGroup, bindGroupDesc, layoutRec)
    ) {
      const rebuilt = rebuildStaleBindGroupForSetBindGroup(handler, bindGroupId, bindGroupDesc);
      if (rebuilt && rebuilt.bindGroup) {
        bindGroup = rebuilt.bindGroup;
        bindGroupDesc = rebuilt.bindGroupDesc || bindGroupDesc;
        rebuilt.bindGroup = null;
        rebuilt.bindGroupDesc = null;
        layoutRec =
          bindGroupDesc && bindGroupDesc.layoutId > 0
            ? handler.bindGroupLayouts.get(bindGroupDesc.layoutId) || null
            : null;
      } else {
        // Never submit a GPUBindGroup referencing a destroyed texture/buffer/sampler!
        if (bindGroupDesc) bindGroupDesc._livenessPlan = null;
        handler.processor.bindGroups.delete(bindGroupId);
        handler._invalidateRemappedBindGroupsForBindGroup(bindGroupId);
        bindGroup = null;
      }
    }
    if (!bindGroup && !isOverLimitBg) {
      // Mark this group slot invalid in the pass command stream so _preparePassCommandsForFlush
      // clears any stale prior binding and skips subsequent draws/dispatches on an unbound group.
      handler.processor._passCommands.push({
        type: 'renderState',
        _rsInvalidBindGroup: { groupIndex: index, bindGroupId },
        run() {},
      });
      handler.telemetry.unknownBindGroupErrors += 1;
      if (handler.processor._bgTrace) handler.processor._bgTrace.noteUnknown(bindGroupId, handler.processor);
      const replayEvictions =
        handler.processor && typeof handler.processor._replayBindGroupEvictions === 'number'
          ? handler.processor._replayBindGroupEvictions
          : 0;
      const replayOverflows =
        handler.processor && typeof handler.processor._replayLogOverflowCount === 'number'
          ? handler.processor._replayLogOverflowCount
          : 0;
      if (replayEvictions > 0 || replayOverflows > 0) {
        handler._recordTelemetryWarningOnce(
          `sbg-unknown-after-replay-pressure:${handler._cachedDeviceGeneration}`,
          `SetBindGroup2: unknown bind group ${bindGroupId} observed with replay pressure (bindGroupEvictions=${replayEvictions}, logOverflows=${replayOverflows})`
        );
      }
      handler._packetError = `unknown bind group ${bindGroupId}`;
      return false;
    }
    if (handler.processor && typeof handler.processor._touchReplayBindGroup === 'function') {
      handler.processor._touchReplayBindGroup(bindGroupId);
    }
    const expectedDynCount =
      layoutRec && layoutRec.dynamicOffsetIndices ? layoutRec.dynamicOffsetIndices.size : null;
    const effectiveCount = expectedDynCount !== null ? expectedDynCount : count;
    if (expectedDynCount !== null && count !== expectedDynCount) {
      handler._recordTelemetryWarningOnce(
        `sbg-dynoffset-count:${bindGroupDesc.layoutId}:${count}:${expectedDynCount}`,
        `SetBindGroup2: bind group ${bindGroupId} dynamicOffset count ${count} normalized to layout expected ${expectedDynCount}`
      );
    }
    let offsets;
    if (effectiveCount === 0) {
      offsets = EMPTY_DYNAMIC_OFFSETS;
    } else {
      offsets = handler._acquireDynamicOffsetsArray(effectiveCount);
      const copyLen = Math.min(count, effectiveCount);
      for (let i = 0; i < copyLen; i += 1) {
        offsets[i] = view.getUint32(offset + SET_BIND_GROUP2_HEADER_BYTES + i * 4, true);
      }
      for (let i = copyLen; i < effectiveCount; i += 1) {
        offsets[i] = 0;
      }
    }
    if (index === RT_ARENA_GROUP_INDEX && bindGroupDesc && bindGroupDesc.hasRtArenaBindings) {
      handler.telemetry.rtArenaGroup3Binds += 1;
    }
    handler.processor._passCommands.push(
      handler._acquireSetBindGroup2Command(index, bindGroupId, bindGroup, bindGroupDesc, offsets)
    );
    return true;
  }

  const exportedApi = Object.freeze({
    CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES,
    CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES,
    CREATE_PIPELINE_LAYOUT_HEADER_BYTES,
    CREATE_BIND_GROUP2_HEADER_BYTES,
    CREATE_BIND_GROUP2_ENTRY_BYTES,
    SET_BIND_GROUP2_HEADER_BYTES,
    MAX_LAYOUTS_BY_CONTENT,
    BIND_RESOURCE_TYPE,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    gpuObjectId: bindSiblingFn(fallbackRes, 'PlayGta6BindGroupFallbackResources', 'gpuObjectId'),
    decodeCreateBindGroupLayoutHeader: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'decodeCreateBindGroupLayoutHeader'
    ),
    decodeCreatePipelineLayoutHeader: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'decodeCreatePipelineLayoutHeader'
    ),
    decodeCreateBindGroup2Header: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'decodeCreateBindGroup2Header'
    ),
    decodeBindGroupLayoutEntry,
    decodeSetBindGroup2Packet,
    decodeSampler2Packet,
    decodeTextureViewDesc,
    sanitizeSamplerDescriptor,
    normalizeDynamicOffsets,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
    isBufferBindingResource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'isBufferBindingResource'
    ),
    isNonBufferBindingResource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'isNonBufferBindingResource'
    ),
    isSamplerResource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'isSamplerResource'
    ),
    isTextureViewResource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'isTextureViewResource'
    ),
    isRtArenaBinding: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'isRtArenaBinding'
    ),
    synthLayoutEntryForWgslBinding: bindSiblingFn(
      wgslParser,
      'PlayGta6WgslBindingParser',
      'synthLayoutEntryForWgslBinding'
    ),
    parseRemappedBgKeyPipeline: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'parseRemappedBgKeyPipeline'
    ),
    parseRemappedBgKeyBindGroupId: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'parseRemappedBgKeyBindGroupId'
    ),
    addRemappedBgIndexes: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'addRemappedBgIndexes'
    ),
    removeRemappedBgFromPipelineIndex: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'removeRemappedBgFromPipelineIndex'
    ),
    removeRemappedBgFromBindGroupIndex: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'removeRemappedBgFromBindGroupIndex'
    ),
    invalidateRemappedBindGroupsForPipeline: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'invalidateRemappedBindGroupsForPipeline'
    ),
    invalidateRemappedBindGroupsForBindGroup: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'invalidateRemappedBindGroupsForBindGroup'
    ),
    cacheRemappedBindGroup: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'cacheRemappedBindGroup'
    ),
    cachePresentXBindGroup: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'cachePresentXBindGroup'
    ),
    invalidatePresentXCacheForResource: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'invalidatePresentXCacheForResource'
    ),
    invalidatePresentXCache: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'invalidatePresentXCache'
    ),
    getOrCreatePresentXPlaneBindGroup: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'getOrCreatePresentXPlaneBindGroup'
    ),
    createBindGroupLayout: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'createBindGroupLayout'
    ),
    emptyBindGroupLayout: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'emptyBindGroupLayout'
    ),
    createPipelineLayout: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'createPipelineLayout'
    ),
    layoutFor: bindSiblingFn(layoutCodec, 'PlayGta6BindGroupLayoutCodec', 'layoutFor'),
    resolveBindGroupDescriptor: bindSiblingFn(
      autoRemap,
      'PlayGta6BindGroupAutoRemap',
      'resolveBindGroupDescriptor'
    ),
    getOrCreateRemappedBindGroup: bindSiblingFn(
      autoRemap,
      'PlayGta6BindGroupAutoRemap',
      'getOrCreateRemappedBindGroup'
    ),
    isPipelineAutoLayout: bindSiblingFn(
      autoRemap,
      'PlayGta6BindGroupAutoRemap',
      'isPipelineAutoLayout'
    ),
    extractBindingMinSize,
    stripWgslCommentsAndStrings: bindSiblingFn(
      wgslParser,
      'PlayGta6WgslBindingParser',
      'stripWgslCommentsAndStrings'
    ),
    resolveWgslTypeLayout: bindSiblingFn(
      wgslParser,
      'PlayGta6WgslBindingParser',
      'resolveWgslTypeLayout'
    ),
    parseWgslStaticReachableBindings: bindSiblingFn(
      wgslParser,
      'PlayGta6WgslBindingParser',
      'parseWgslStaticReachableBindings'
    ),
    parseWgslGroupBufferMinBindingSizes: bindSiblingFn(
      wgslParser,
      'PlayGta6WgslBindingParser',
      'parseWgslGroupBufferMinBindingSizes'
    ),
    resolvePipelineWgslBindingsForGroup: bindSiblingFn(
      remapPicker,
      'PlayGta6BindGroupRemapPicker',
      'resolvePipelineWgslBindingsForGroup'
    ),
    synthesizeWgslBindingsFromAutoBgl: bindSiblingFn(
      remapPicker,
      'PlayGta6BindGroupRemapPicker',
      'synthesizeWgslBindingsFromAutoBgl'
    ),
    refineBindingsAgainstAutoBgl: bindSiblingFn(
      remapPicker,
      'PlayGta6BindGroupRemapPicker',
      'refineBindingsAgainstAutoBgl'
    ),
    remapBindGroupForAutoLayout: bindSiblingFn(
      autoRemap,
      'PlayGta6BindGroupAutoRemap',
      'remapBindGroupForAutoLayout'
    ),
    remapComputeBindGroupForAutoLayout: bindSiblingFn(
      autoRemap,
      'PlayGta6BindGroupAutoRemap',
      'remapComputeBindGroupForAutoLayout'
    ),
    remapBufferResourceWithDynamicOffset: bindSiblingFn(
      remapPicker,
      'PlayGta6BindGroupRemapPicker',
      'remapBufferResourceWithDynamicOffset'
    ),
    remapPickResourceForBinding: bindSiblingFn(
      remapPicker,
      'PlayGta6BindGroupRemapPicker',
      'remapPickResourceForBinding'
    ),
    dummyResource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'dummyResource'
    ),
    fallbackResourceForLayoutEntry: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'fallbackResourceForLayoutEntry'
    ),
    buildAllDummyEntriesForLayout: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'buildAllDummyEntriesForLayout'
    ),
    acquireZeroPaddedBufferCopy,
    createBindGroup: bindSiblingFn(v2Builder, 'PlayGta6BindGroupV2Builder', 'createBindGroup'),
    evictPaddedBuffersForSource: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'evictPaddedBuffersForSource'
    ),
    syncPaddedBuffersForWrite: bindSiblingFn(
      fallbackRes,
      'PlayGta6BindGroupFallbackResources',
      'syncPaddedBuffersForWrite'
    ),
    sanitizeExplicitDynamicOffsets,
    rebuildStaleBindGroupForSetBindGroup,
    setBindGroup,
    createSampler: bindSiblingFn(
      layoutCodec,
      'PlayGta6BindGroupLayoutCodec',
      'createSampler'
    ),
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupPacketCodec = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupPacketCodec = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
