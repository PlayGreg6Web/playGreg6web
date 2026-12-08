// CreateBindGroup2 packet builder: entry assembly, missing-binding fallback
// synthesis, PresentX plane-blit caching, V2 bind-group dedup, and descriptor
// recording split out of web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupV2Builder)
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
      'bind_group_v2_builder.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'bind_group_v2_builder.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  if (!fallbackRes) {
    throw new Error(
      'bind_group_v2_builder.js requires bind_group_fallback_resources.js (globalThis.PlayGta6BindGroupFallbackResources)'
    );
  }

  const layoutCodec = resolveSiblingModule(
    'PlayGta6BindGroupLayoutCodec',
    './bind_group_layout_codec.js'
  );
  if (!layoutCodec) {
    throw new Error(
      'bind_group_v2_builder.js requires bind_group_layout_codec.js (globalThis.PlayGta6BindGroupLayoutCodec)'
    );
  }

  const entryResolver = resolveSiblingModule(
    'PlayGta6BindGroupV2EntryResolver',
    './bind_group_v2_entry_resolver.js'
  );
  if (!entryResolver) {
    throw new Error(
      'bind_group_v2_builder.js requires bind_group_v2_entry_resolver.js (globalThis.PlayGta6BindGroupV2EntryResolver)'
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
  const rawDedupMod = resolveSiblingModule(
    'PlayGta6BindGroupV2RawDedup',
    './bind_group_v2_raw_dedup.js'
  );
  const packTextureViewKey = (v2FastpathMod && v2FastpathMod.packTextureViewKey) || null;
  const packPresentXViewDescKey =
    remapFastIdxMod && typeof remapFastIdxMod.packPresentXViewDescKey === 'function'
      ? remapFastIdxMod.packPresentXViewDescKey
      : (desc, _p, buildFn) => buildFn(desc);
  const lookupPresentXFast =
    remapFastIdxMod && typeof remapFastIdxMod.lookupPresentXFast === 'function'
      ? remapFastIdxMod.lookupPresentXFast
      : () => null;
  const stampVerifiedEpoch =
    remapFastIdxMod && typeof remapFastIdxMod.stampVerifiedEpoch === 'function'
      ? remapFastIdxMod.stampVerifiedEpoch
      : () => {};
  const invalidateRemappedBindGroupsForBindGroupOnly =
    typeof layoutCodec.invalidateRemappedBindGroupsForBindGroupOnly === 'function'
      ? layoutCodec.invalidateRemappedBindGroupsForBindGroupOnly
      : (handler, bgId) => handler._invalidateRemappedBindGroupsForBindGroup(bgId);

  const {
    BIND_RESOURCE_TYPE,
    BINDING_ARRAYS_BG_FLAG,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    EMPTY_TEXTURE_VIEW_DESC,
  } = enums;

  const { createMonomorphicTextureViewDesc, buildTextureViewKey } = passCodec;

  const {
    internTextureViewDesc,
    createBindGroupDescEntry,
    BindGroupEntryPoolCtor,
    gpuObjectId,
    isMarkedDestroyedObject,
    resolveTextureTwins,
    countBindGroupFallback,
  } = fallbackRes;

  const {
    CREATE_BIND_GROUP2_HEADER_BYTES,
    CREATE_BIND_GROUP2_ENTRY_BYTES,
    MAX_BIND_GROUP_ENTRIES,
    hasPacketBytes,
  } = layoutCodec;

  const {
    resolveSampleTypeHints,
    flushSampleTypeHintsForLayout,
    createBindGroupEntryCtxScratch,
    createBindGroupEntryOutScratch,
    clearBindGroupEntryScratch,
    resolveCreateBindGroupEntry,
  } = entryResolver;

  function createBindGroup(handler, view, offset, payloadBytes) {
    if (!hasPacketBytes(view, offset, payloadBytes, CREATE_BIND_GROUP2_HEADER_BYTES)) return false;
    const id = view.getUint32(offset, true);
    const layoutId = view.getUint32(offset + 4, true);
    const count = view.getUint32(offset + 8, true);
    const flags = view.getUint32(offset + 12, true);
    const isBindingArrayBg = (flags & BINDING_ARRAYS_BG_FLAG) !== 0;
    if (
      count > MAX_BIND_GROUP_ENTRIES ||
      CREATE_BIND_GROUP2_HEADER_BYTES + count * CREATE_BIND_GROUP2_ENTRY_BYTES > payloadBytes
    ) {
      return false;
    }
    const record = handler.bindGroupLayouts.get(layoutId);
    if (!record) {
      handler._packetError = `bind group ${id}: unknown bind group layout ${layoutId}`;
      const trace = handler.processor && handler.processor._bgTrace;
      if (trace) trace.noteUnknownObject('bgl', layoutId, 'bind_group', id, handler.processor);
      return false;
    }
    if (record.layout && record.layout.destroyed === true) {
      handler._packetError = `bind group ${id}: bind group layout ${layoutId} is destroyed`;
      return false;
    }
    const liveDeviceGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    let rawDedupCache = null;
    if (
      rawDedupMod &&
      typeof rawDedupMod.BindGroupV2RawDedupCache === 'function' &&
      !isBindingArrayBg &&
      !record.hasBindingArrays &&
      !record.overLimits &&
      record.layout &&
      count > 0 &&
      handler._v2BindGroupDedupCache &&
      typeof handler._v2BindGroupDedupCache.touchRawHit === 'function'
    ) {
      rawDedupCache = handler._v2BindGroupDedupCache._rawIndex;
      if (!rawDedupCache) {
        rawDedupCache = new rawDedupMod.BindGroupV2RawDedupCache();
        handler._v2BindGroupDedupCache._rawIndex = rawDedupCache;
      }
      const rawHit = rawDedupCache.lookup(
        handler,
        record,
        view,
        offset,
        count,
        liveDeviceGen,
        handler._v2BindGroupDedupCache
      );
      if (rawHit !== null) {
        const lastBgMeta =
          handler._lastCreateBindGroup2Meta ||
          (handler._lastCreateBindGroup2Meta = {
            id: 0,
            layoutId: 0,
            hasCbv: false,
            hasTexture: false,
            hasSampler: false,
          });
        lastBgMeta.id = id;
        lastBgMeta.layoutId = layoutId;
        lastBgMeta.hasCbv = rawHit.hasCbv;
        lastBgMeta.hasTexture = rawHit.hasTexture;
        lastBgMeta.hasSampler = rawHit.hasSampler;
        handler.processor.bindGroups.set(id, rawHit.bindGroup);
        const bgDesc = {
          id,
          layoutId,
          layout: record.layout,
          device: handler.device || null,
          deviceGen: liveDeviceGen,
          resources: rawHit.descriptorResources,
          entries: rawHit.descriptorResources,
          hasRtArenaBindings: rawHit.hasRtArenaBindings,
          dynamicSlotMeta: rawHit.dynamicSlotMeta,
          writableStorageTexIds: rawHit.writableStorageTexIds,
          hasWritableBuffer: rawHit.hasWritableBuffer,
          hasWritableTexture: rawHit.hasWritableTexture,
          hasReadOnlyBuffer: rawHit.hasReadOnlyBuffer,
          hasSampledTexture: rawHit.hasSampledTexture,
          sampleTypeDummies: null,
          sampleTypeReverseMismatches: null,
          sampleTypeNonIntegers: rawHit.sampleTypeNonIntegers,
          dummyCount: 0,
          nullBindingCount: 0,
          fallbackDummyCount: 0,
          _livenessPlan: rawHit.livenessPlan,
        };
        stampVerifiedEpoch(bgDesc, handler, liveDeviceGen);
        handler.bindGroupDescriptors.set(id, bgDesc);
        if (rawHit.sampleTypeNonIntegers !== null) {
          const hints = resolveSampleTypeHints(handler);
          if (hints && layoutId > 0 && typeof hints.noteBindGroupLayoutNonInteger === 'function') {
            hints.noteBindGroupLayoutNonInteger(layoutId, rawHit.sampleTypeNonIntegers);
          }
        }
        if (
          handler.processor._diagnosticsTracker &&
          typeof handler.processor._diagnosticsTracker.recordBindGroupFlags === 'function'
        ) {
          handler.processor._diagnosticsTracker.recordBindGroupFlags(id, 0, 0);
        }
        invalidateRemappedBindGroupsForBindGroupOnly(handler, id);
        return true;
      }
    }
    const bgBindings =
      handler._scratchCreateBgBindings || (handler._scratchCreateBgBindings = []);
    const bgResources =
      handler._scratchCreateBgResources || (handler._scratchCreateBgResources = []);
    let bgEntryCount = 0;
    const descriptorResources = [];
    const dynamicSlotMeta =
      record.dynamicOffsetIndices && record.dynamicOffsetIndices.size > 0
        ? new Array(record.dynamicOffsetIndices.size).fill(null)
        : null;
    const seenBindings = handler._scratchSeenBindings;
    seenBindings.clear();
    const scratchViewDesc =
      handler._scratchBindGroupViewDesc ||
      (handler._scratchBindGroupViewDesc =
        typeof createMonomorphicTextureViewDesc === 'function'
          ? createMonomorphicTextureViewDesc()
          : {
              format: undefined,
              dimension: undefined,
              aspect: undefined,
              baseMipLevel: undefined,
              mipLevelCount: undefined,
              baseArrayLayer: undefined,
              arrayLayerCount: undefined,
            });
    const dedupResIds = handler._scratchDedupResIds || (handler._scratchDedupResIds = []);
    dedupResIds.length = 0;
    const dedupExtraObjs = handler._scratchDedupExtraObjs || (handler._scratchDedupExtraObjs = []);
    dedupExtraObjs.length = 0;
    if (layoutId > 0) dedupResIds.push(layoutId);
    let cachedLimits = null;
    let hasCbv = false;
    let hasTexture = false;
    let hasSampler = false;
    let hasWritableBuffer = false;
    let hasWritableTexture = false;
    let hasReadOnlyBuffer = false;
    let hasSampledTexture = false;
    let dummyCount = 0;
    let nullBindingCount = 0;
    let fallbackDummyCount = 0;
    let hasTwinOrProxy = false;
    let writableStorageTexIds = null;
    let sampleTypeDummies = null;
    let sampleTypeReverseMismatches = null;
    const sampleTypeHints = resolveSampleTypeHints(handler);
    const canNoteNonInteger = Boolean(
      layoutId > 0 &&
        sampleTypeHints &&
        typeof sampleTypeHints.noteBindGroupLayoutNonInteger === 'function'
    );
    const nonIntBindings = canNoteNonInteger
      ? handler._scratchBgNonIntBindings || (handler._scratchBgNonIntBindings = [])
      : null;
    const nonIntPool = canNoteNonInteger
      ? handler._scratchBgNonIntPool || (handler._scratchBgNonIntPool = [])
      : null;
    if (nonIntBindings !== null) nonIntBindings.length = 0;
    const textureTwins = resolveTextureTwins(handler);
    const entryByBinding = record.entryByBinding || null;
    const entryCtx =
      handler._scratchBgEntryCtx ||
      (handler._scratchBgEntryCtx = createBindGroupEntryCtxScratch());
    const entryOut =
      handler._scratchBgEntryOut ||
      (handler._scratchBgEntryOut = createBindGroupEntryOutScratch());
    entryCtx.handler = handler;
    entryCtx.view = view;
    entryCtx.id = id;
    entryCtx.layoutId = layoutId;
    entryCtx.scratchViewDesc = scratchViewDesc;
    entryCtx.textureTwins = textureTwins;
    entryCtx.cachedLimits = cachedLimits;
    entryCtx.writableStorageTexIds = writableStorageTexIds;
    entryCtx.sampleTypeDummies = sampleTypeDummies;
    entryCtx.sampleTypeReverseMismatches = sampleTypeReverseMismatches;
    entryCtx.sampleTypeNonIntegers = nonIntBindings;
    entryCtx.sampleTypeNonIntPool = nonIntPool;
    try {
    for (let i = 0; i < count; i++) {
      const o = offset + CREATE_BIND_GROUP2_HEADER_BYTES + i * CREATE_BIND_GROUP2_ENTRY_BYTES;
      const binding = view.getUint32(o, true);
      const arrayIndex = isBindingArrayBg ? view.getUint16(o + 12, true) : 0;
      const effectiveBinding = isBindingArrayBg ? binding + arrayIndex : binding;
      const type = view.getUint32(o + 4, true);
      if (type === BIND_RESOURCE_TYPE.BUFFER) hasCbv = true;
      else if (type === BIND_RESOURCE_TYPE.TEXTURE_VIEW) hasTexture = true;
      else if (type === BIND_RESOURCE_TYPE.SAMPLER) hasSampler = true;
      else {
        handler._packetError = `bind group ${id}: invalid resource type ${type} at binding ${effectiveBinding}`;
        return false;
      }
      const resourceId = view.getUint32(o + 8, true);
      if (resourceId > 0) dedupResIds.push(resourceId);
      let layoutEntry = null;
      if (entryByBinding) {
        layoutEntry = entryByBinding.get(binding) || null;
      } else if (record.entries) {
        for (let leIdx = 0; leIdx < record.entries.length; leIdx += 1) {
          if (record.entries[leIdx].binding === binding) {
            layoutEntry = record.entries[leIdx];
            break;
          }
        }
      }
      if (!layoutEntry && Array.isArray(record.entries)) {
        countBindGroupFallback(handler, 'extra_binding');
        handler._recordTelemetryWarningOnce(
          `bg-extra-binding:${layoutId}:${effectiveBinding}`,
          `bind group ${id}: skipping binding ${effectiveBinding} not declared in layout ${layoutId}`
        );
        continue;
      }
      if (isBindingArrayBg && layoutEntry) {
        const maxArraySize = layoutEntry.bindingArraySize >= 1 ? layoutEntry.bindingArraySize : 1;
        if (arrayIndex >= maxArraySize) {
          countBindGroupFallback(handler, 'array_oob');
          handler._recordTelemetryWarningOnce(
            `bg-array-oob:${layoutId}:${binding}:${arrayIndex}`,
            `bind group ${id}: skipping binding ${binding} arrayIndex ${arrayIndex} >= bindingArraySize ${maxArraySize}`
          );
          continue;
        }
      }
      if (seenBindings.has(effectiveBinding)) {
        handler._packetError = `bind group ${id}: duplicate binding ${effectiveBinding}`;
        return false;
      }
      seenBindings.add(effectiveBinding);
      const layoutExpectsBuffer = Boolean(layoutEntry && layoutEntry.buffer);
      const layoutExpectsTexture = Boolean(
        layoutEntry && (layoutEntry.texture || layoutEntry.storageTexture)
      );
      const layoutExpectsSampler = Boolean(layoutEntry && layoutEntry.sampler);
      const kindMismatch =
        resourceId !== 0 &&
        Boolean(layoutEntry) &&
        ((layoutExpectsBuffer && type !== BIND_RESOURCE_TYPE.BUFFER) ||
          (layoutExpectsTexture && type !== BIND_RESOURCE_TYPE.TEXTURE_VIEW) ||
          (layoutExpectsSampler && type !== BIND_RESOURCE_TYPE.SAMPLER));


      entryCtx.o = o;
      entryCtx.binding = binding;
      entryCtx.effectiveBinding = effectiveBinding;
      entryCtx.type = type;
      entryCtx.resourceId = resourceId;
      entryCtx.layoutEntry = layoutEntry;
      entryCtx.layoutExpectsBuffer = layoutExpectsBuffer;
      entryCtx.layoutExpectsSampler = layoutExpectsSampler;
      entryCtx.kindMismatch = kindMismatch;
      resolveCreateBindGroupEntry(entryCtx, entryOut);
      cachedLimits = entryCtx.cachedLimits;
      writableStorageTexIds = entryCtx.writableStorageTexIds;
      sampleTypeDummies = entryCtx.sampleTypeDummies;
      sampleTypeReverseMismatches = entryCtx.sampleTypeReverseMismatches;
      const realResource = entryOut.realResource;
      let entryResource = entryOut.entryResource;
      let entryUsedDummy = entryOut.entryUsedDummy;
      const entryUsedTwin = entryOut.entryUsedTwin;
      const resolvedBufferObj = entryOut.resolvedBufferObj;
      const resolvedTextureObj = entryOut.resolvedTextureObj;
      let bufferUsage = entryOut.bufferUsage;
      const bufferRequestedUsage = entryOut.bufferRequestedUsage;
      const bufferSizeKnown = entryOut.bufferSizeKnown;
      let textureUsage = entryOut.textureUsage;
      const textureFormat = entryOut.textureFormat;
      const textureViewDimension = entryOut.textureViewDimension;
      const textureDimensionKnown = entryOut.textureDimensionKnown;
      const textureLayersKnown = entryOut.textureLayersKnown;
      const textureMultisampled = entryOut.textureMultisampled;
      const textureViewDescUsed = entryOut.textureViewDescUsed;
      let samplerComparison = entryOut.samplerComparison;
      const sampleTypeMismatchFormat = entryOut.sampleTypeMismatchFormat;
      const sampleTypeMismatchType = entryOut.sampleTypeMismatchType;
      if (!entryResource && layoutEntry) {
        handler.telemetry.missingResourceFallbacks += 1;
        handler._recordTelemetryWarningOnce(
          `bg-missing-resource:${layoutId}:${effectiveBinding}:${resourceId}`,
          `bind group ${id}: binding ${effectiveBinding} resource ${resourceId} unavailable; substituting dummy resource`
        );
        entryResource = handler._fallbackResourceForLayoutEntry(
          layoutEntry,
          true,
          effectiveBinding
        );
        entryUsedDummy = true;
      }
      if (!entryResource) {
        handler._packetError = `bind group ${id}: binding ${effectiveBinding} resource ${resourceId} unavailable`;
        return false;
      }
      bgBindings[bgEntryCount] = effectiveBinding;
      bgResources[bgEntryCount] = entryResource;
      bgEntryCount += 1;

      // #1941 parity: track dynamic-offset buffer metadata per dynamicOffsetIndex so SetBindGroup2
      // can validate alignment/bounds and zero offsets on dummy fallback buffers before Dawn sees them.
      if (dynamicSlotMeta && layoutExpectsBuffer && record.dynamicOffsetIndices) {
        const dynIdx = record.dynamicOffsetIndices.get(binding);
        if (dynIdx !== undefined) {
          const boundBaseOffset =
            !entryUsedDummy && entryResource && typeof entryResource.offset === 'number'
              ? entryResource.offset
              : 0;
          const boundSize =
            !entryUsedDummy && entryResource && typeof entryResource.size === 'number'
              ? entryResource.size
              : !entryUsedDummy && bufferSizeKnown !== null
                ? Math.max(0, bufferSizeKnown - boundBaseOffset)
                : layoutEntry.buffer.minBindingSize || 0;
          dynamicSlotMeta[dynIdx] = {
            type: layoutEntry.buffer.type || 'uniform',
            baseOffset: boundBaseOffset,
            bindingSize: boundSize,
            bufferSize: entryUsedDummy ? null : bufferSizeKnown,
            isDummy: entryUsedDummy,
          };
        }
      }

      const isNullBinding = resourceId === 0;
      const descResource = realResource || entryResource;
      const descIsDummy = !realResource;
      let resourceKind = null;
      if (descIsDummy) {
        if (layoutEntry) {
          if (layoutEntry.buffer) {
            resourceKind = layoutEntry.buffer.type || 'uniform';
            bufferUsage = GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST;
          } else if (layoutEntry.storageTexture) {
            resourceKind = 'storage-texture';
            textureUsage = GPU_TEXTURE_USAGE_STORAGE_BINDING;
          } else if (layoutEntry.texture) {
            resourceKind = 'texture';
            textureUsage = GPU_TEXTURE_USAGE_TEXTURE_BINDING;
          } else if (layoutEntry.sampler) {
            resourceKind = 'sampler';
            if (samplerComparison === null) {
              samplerComparison = layoutEntry.sampler.type === 'comparison';
            }
          }
        } else if (type === BIND_RESOURCE_TYPE.SAMPLER) {
          resourceKind = 'sampler';
          if (samplerComparison === null) {
            samplerComparison = false;
          }
        }
      } else if (type === BIND_RESOURCE_TYPE.BUFFER) {
        if (!kindMismatch && !entryUsedDummy && layoutEntry && layoutEntry.buffer) {
          resourceKind = layoutEntry.buffer.type || 'uniform';
        } else {
          // Prefer the guest's requested usage for auto-layout pass-0 kind classification so
          // STORAGE buffers promoted with UNIFORM for D3D12 root-CBV parity still prefer
          // var<storage> slots before falling back to var<uniform> in pass 1.
          const classifyUsage =
            bufferRequestedUsage !== null ? bufferRequestedUsage : bufferUsage;
          resourceKind =
            classifyUsage !== null &&
            (classifyUsage & GPU_BUFFER_USAGE_STORAGE) !== 0 &&
            (classifyUsage & GPU_BUFFER_USAGE_UNIFORM) === 0
              ? 'storage'
              : 'uniform';
        }
      } else if (type === BIND_RESOURCE_TYPE.TEXTURE_VIEW) {
        if (!kindMismatch && !entryUsedDummy && layoutEntry && layoutEntry.storageTexture) {
          resourceKind = 'storage-texture';
        } else if (!kindMismatch && !entryUsedDummy && layoutEntry && layoutEntry.texture) {
          resourceKind = 'texture';
        } else {
          resourceKind =
            textureUsage !== null &&
            (textureUsage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0 &&
            (textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
              ? 'storage-texture'
              : 'texture';
        }
      } else if (type === BIND_RESOURCE_TYPE.SAMPLER) {
        resourceKind = 'sampler';
        if (!kindMismatch && layoutEntry && layoutEntry.sampler && samplerComparison === null) {
          samplerComparison = layoutEntry.sampler.type === 'comparison';
        }
      }

      if (resourceKind) {
        const descEntry = createBindGroupDescEntry(
          effectiveBinding,
          resourceKind,
          descResource,
          descIsDummy
        );
        if (bufferUsage !== null) descEntry.bufferUsage = bufferUsage;
        if (textureUsage !== null) descEntry.textureUsage = textureUsage;
        const preserveLiveTextureMeta = Boolean(
          type === BIND_RESOURCE_TYPE.TEXTURE_VIEW &&
            resourceId !== 0 &&
            (resolvedTextureObj || sampleTypeMismatchType) &&
            !kindMismatch
        );
        if (textureFormat !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.textureFormat = textureFormat;
        }
        if (sampleTypeMismatchType) {
          descEntry.sampleTypeMismatch = true;
          descEntry.sampleTypeMismatchFormat = sampleTypeMismatchFormat;
          descEntry.sampleTypeMismatchType = sampleTypeMismatchType;
          if (!descEntry.textureFormat && sampleTypeMismatchFormat) {
            descEntry.textureFormat = sampleTypeMismatchFormat;
          }
        }
        if (textureViewDimension !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.viewDimension = textureViewDimension;
        }
        if (textureDimensionKnown !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.textureDimension = textureDimensionKnown;
        }
        if (textureLayersKnown !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.depthOrArrayLayers = textureLayersKnown;
        }
        if (textureMultisampled !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.multisampled = textureMultisampled;
        }
        if (type === BIND_RESOURCE_TYPE.TEXTURE_VIEW && resourceId !== 0) {
          if (!descIsDummy) {
            descEntry.planeTextureId = resourceId;
            if (resolvedTextureObj) {
              descEntry.textureObj = resolvedTextureObj;
              if (!entryUsedDummy) dedupExtraObjs.push(resolvedTextureObj);
            }
            if (textureViewDescUsed) {
              descEntry.viewDesc =
                textureViewDescUsed === scratchViewDesc
                  ? internTextureViewDesc(textureViewDescUsed)
                  : textureViewDescUsed;
            }
          } else if (!kindMismatch) {
            // Preserve guest texture identity & metadata both when evicted/missing (textureObj=null
            // for rematerialization) and when an explicit-BGL fallback could not resolve a view yet
            // so layout:'auto' remapping and dependency pruning never lose the real texture.
            descEntry.planeTextureId = resourceId;
            descEntry.textureObj = resolvedTextureObj || null;
            if (textureViewDescUsed && textureViewDescUsed !== EMPTY_TEXTURE_VIEW_DESC) {
              descEntry.viewDesc =
                textureViewDescUsed === scratchViewDesc
                  ? internTextureViewDesc(textureViewDescUsed)
                  : textureViewDescUsed;
            }
          }
        }
        if (type === BIND_RESOURCE_TYPE.SAMPLER && !descIsDummy && resourceId !== 0) {
          descEntry.samplerId = resourceId;
        }
        if (samplerComparison !== null) descEntry.comparison = samplerComparison;
        if (type === BIND_RESOURCE_TYPE.BUFFER) {
          if (!descIsDummy) {
            if (resourceId !== 0) descEntry.bufferId = resourceId;
            if (resolvedBufferObj) {
              descEntry.bufferObj = resolvedBufferObj;
              if (!entryUsedDummy && entryResource && entryResource.buffer !== resolvedBufferObj) {
                dedupExtraObjs.push(resolvedBufferObj);
                hasTwinOrProxy = true;
              }
            }
            if (bufferSizeKnown !== null) descEntry.bufferSize = bufferSizeKnown;
            // W101: remember which setBindGroup dynamicOffsets slot (root-constant ring offset)
            // applies to this buffer so layout:'auto' remapping can fold it into the static offset.
            const dynIndex =
              record.dynamicOffsetIndices && layoutExpectsBuffer
                ? record.dynamicOffsetIndices.get(binding)
                : undefined;
            if (dynIndex !== undefined) {
              descEntry.hasDynamicOffset = true;
              descEntry.dynamicOffsetIndex = dynIndex;
            }
          } else if (resourceId !== 0 && !resolvedBufferObj && !kindMismatch) {
            descEntry.bufferId = resourceId;
            descEntry.bufferObj = null;
            const dynIndex =
              record.dynamicOffsetIndices && layoutExpectsBuffer
                ? record.dynamicOffsetIndices.get(binding)
                : undefined;
            if (dynIndex !== undefined) {
              descEntry.hasDynamicOffset = true;
              descEntry.dynamicOffsetIndex = dynIndex;
            }
          }
        }
        descEntry.boundResource = entryResource;
        descEntry.entryUsedDummy = entryUsedDummy;
        descEntry.isNullBinding = isNullBinding;
        if (descIsDummy) dummyCount += 1;
        if (isNullBinding) nullBindingCount += 1;
        if (entryUsedDummy && !isNullBinding) fallbackDummyCount += 1;
        if (entryUsedTwin) {
          hasTwinOrProxy = true;
          descEntry.isTwinView = true;
          if (entryOut.twinSampleType) descEntry.twinSampleType = entryOut.twinSampleType;
          if (entryOut.twinFormat) descEntry.twinFormat = entryOut.twinFormat;
        }
        descEntry.layout = record.layout || null;
        if (resourceKind === 'uniform' || resourceKind === 'storage' || resourceKind === 'read-only-storage') {
          const boundBufObj =
            (entryResource && entryResource.buffer) ||
            (realResource && realResource.buffer) ||
            resolvedBufferObj ||
            null;
          const boundOff =
            entryResource && typeof entryResource.offset === 'number' ? entryResource.offset : 0;
          const boundSz =
            entryResource && typeof entryResource.size === 'number'
              ? entryResource.size
              : bufferSizeKnown !== null
                ? Math.max(0, bufferSizeKnown - boundOff)
                : undefined;
          const isWritableBuf = Boolean(!entryUsedDummy && resourceKind === 'storage');
          const isReadOnlyBuf = Boolean(
            !entryUsedDummy &&
              (resourceKind === 'uniform' || resourceKind === 'read-only-storage')
          );
          descEntry.buffer = entryUsedDummy ? null : boundBufObj;
          descEntry.offset = boundOff;
          descEntry.size = boundSz;
          descEntry.isWritableBuffer = isWritableBuf;
          descEntry.isReadOnlyBuffer = isReadOnlyBuf;
          descEntry.isUniformBuffer = resourceKind === 'uniform';
          descEntry.isWritableTexture = false;
          descEntry.isSampledTexture = false;
          if (isWritableBuf) hasWritableBuffer = true;
          if (isReadOnlyBuf) hasReadOnlyBuffer = true;
          if (layoutExpectsBuffer && typeof layoutEntry.buffer.minBindingSize === 'number' && layoutEntry.buffer.minBindingSize > 0) {
            descEntry.minBindingSize = layoutEntry.buffer.minBindingSize;
          }
        } else if (resourceKind === 'texture' || resourceKind === 'storage-texture') {
          const texIdNorm = type === BIND_RESOURCE_TYPE.TEXTURE_VIEW && resourceId !== 0 ? resourceId : 0;
          const texMetaNorm =
            texIdNorm > 0
              ? (handler.textureMeta && handler.textureMeta.get(texIdNorm)) ||
                (handler.processor &&
                  handler.processor._textureMeta &&
                  handler.processor._textureMeta.get(texIdNorm)) ||
                null
              : null;
          // Dummy fallback views and depth/norm16 twin views live on separate internal GPUTextures
          // that cannot alias the guest's source texture; keep `planeTextureId` & `textureObj`
          // intact for auto-layout remapping / liveness checks while detaching alias-tracking fields.
          const aliasDetached = Boolean(entryUsedDummy || entryUsedTwin);
          const isWritableTex = Boolean(
            !aliasDetached &&
              resourceKind === 'storage-texture' &&
              (!layoutEntry ||
                !layoutEntry.storageTexture ||
                layoutEntry.storageTexture.access !== 'read-only')
          );
          const isSampledTex = Boolean(
            !aliasDetached &&
              (resourceKind === 'texture' ||
                (resourceKind === 'storage-texture' &&
                  layoutEntry &&
                  layoutEntry.storageTexture &&
                  layoutEntry.storageTexture.access === 'read-only'))
          );
          if (aliasDetached) {
            descEntry.texture = null;
            descEntry.textureId = 0;
            descEntry.textureMeta = null;
          } else {
            descEntry.texture = resolvedTextureObj || null;
            descEntry.textureId = texIdNorm;
            descEntry.textureMeta = texMetaNorm;
          }
          if (!descEntry.viewDesc) descEntry.viewDesc = EMPTY_TEXTURE_VIEW_DESC;
          descEntry.isWritableTexture = isWritableTex;
          descEntry.isSampledTexture = isSampledTex;
          descEntry.isWritableBuffer = false;
          descEntry.isReadOnlyBuffer = false;
          if (isWritableTex) hasWritableTexture = true;
          if (isSampledTex) hasSampledTexture = true;
        } else {
          descEntry.isWritableBuffer = false;
          descEntry.isReadOnlyBuffer = false;
          descEntry.isWritableTexture = false;
          descEntry.isSampledTexture = false;
        }
        descriptorResources.push(descEntry);
      }
    }

    // W167/W186 + Orch-02: synthesize safe fallback entries for any layout bindings omitted from
    // CreateBindGroup2 (samplers, buffers, textures, storageTextures, and binding-array slots)
    // so device.createBindGroup never fails with entry count mismatches.
    if (Array.isArray(record.entries)) {
      for (let i = 0; i < record.entries.length; i += 1) {
        const le = record.entries[i];
        if (!le) continue;
        if (le.bindingArraySize >= 1) {
          for (let ai = 0; ai < le.bindingArraySize; ai += 1) {
            const slot = le.binding + ai;
            if (seenBindings.has(slot)) continue;
            seenBindings.add(slot);
            const fallbackRes = handler._fallbackResourceForLayoutEntry(le, true, slot);
            bgBindings[bgEntryCount] = slot;
            bgResources[bgEntryCount] = fallbackRes;
            bgEntryCount += 1;
            const kind = le.buffer
              ? le.buffer.type || 'uniform'
              : le.storageTexture
                ? 'storage-texture'
                : le.texture
                  ? 'texture'
                  : 'sampler';
            const descObj = createBindGroupDescEntry(slot, kind, fallbackRes, true);
            descObj.boundResource = fallbackRes;
            descObj.entryUsedDummy = true;
            descObj.isNullBinding = false;
            dummyCount += 1;
            fallbackDummyCount += 1;
            descObj.buffer = null;
            descObj.texture = null;
            descObj.textureId = 0;
            descObj.isWritableBuffer = false;
            descObj.isReadOnlyBuffer = false;
            descObj.isWritableTexture = false;
            descObj.isSampledTexture = false;
            if (le.sampler) descObj.comparison = le.sampler.type === 'comparison';
            descriptorResources.push(descObj);
            countBindGroupFallback(handler, 'omitted_array_slot');
            handler._recordTelemetryWarningOnce(
              `bg-omitted-array-slot:${layoutId}:${slot}`,
              `bind group ${id}: omitted binding-array slot ${slot}; synthesized dummy resource`
            );
          }
          continue;
        }
        if (seenBindings.has(le.binding)) continue;
        seenBindings.add(le.binding);
        if (le.sampler) {
          const samplerKind = le.sampler.type || 'filtering';
          const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
          const samplerRes = fallbackSampler || handler._dummyResource(le, le.binding);
          bgBindings[bgEntryCount] = le.binding;
          bgResources[bgEntryCount] = samplerRes;
          bgEntryCount += 1;
          const descObj = createBindGroupDescEntry(le.binding, 'sampler', samplerRes, true);
          descObj.boundResource = samplerRes;
          descObj.entryUsedDummy = true;
          descObj.isNullBinding = false;
          dummyCount += 1;
          fallbackDummyCount += 1;
          descObj.buffer = null;
          descObj.texture = null;
          descObj.textureId = 0;
          descObj.isWritableBuffer = false;
          descObj.isReadOnlyBuffer = false;
          descObj.isWritableTexture = false;
          descObj.isSampledTexture = false;
          descObj.comparison = samplerKind === 'comparison';
          descriptorResources.push(descObj);
          if (fallbackSampler) {
            handler.telemetry.fallbackSamplersBound += 1;
          } else {
            countBindGroupFallback(handler, 'omitted_sampler');
          }
          handler._recordTelemetryWarningOnce(
            `bg-omitted-sampler:${layoutId}:${le.binding}`,
            `bind group ${id}: omitted sampler binding ${le.binding}; bound default ${samplerKind} sampler`
          );
        } else {
          const fallbackRes = handler._dummyResource(le, le.binding);
          bgBindings[bgEntryCount] = le.binding;
          bgResources[bgEntryCount] = fallbackRes;
          bgEntryCount += 1;
          if (dynamicSlotMeta && le.buffer && record.dynamicOffsetIndices) {
            const dynIdx = record.dynamicOffsetIndices.get(le.binding);
            if (dynIdx !== undefined) {
              dynamicSlotMeta[dynIdx] = {
                type: le.buffer.type || 'uniform',
                baseOffset: 0,
                bindingSize: 0,
                bufferSize: null,
                isDummy: true,
              };
            }
          }
          const kind = le.buffer
            ? le.buffer.type || 'uniform'
            : le.storageTexture
              ? 'storage-texture'
              : 'texture';
          const descObj = createBindGroupDescEntry(le.binding, kind, fallbackRes, true);
          descObj.boundResource = fallbackRes;
          descObj.entryUsedDummy = true;
          descObj.isNullBinding = false;
          dummyCount += 1;
          fallbackDummyCount += 1;
          descObj.buffer = null;
          descObj.texture = null;
          descObj.textureId = 0;
          descObj.isWritableBuffer = false;
          descObj.isReadOnlyBuffer = false;
          descObj.isWritableTexture = false;
          descObj.isSampledTexture = false;
          descriptorResources.push(descObj);
          countBindGroupFallback(handler, 'omitted_binding');
          handler._recordTelemetryWarningOnce(
            `bg-omitted-binding:${layoutId}:${le.binding}`,
            `bind group ${id}: omitted ${kind} binding ${le.binding}; synthesized dummy resource`
          );
        }
      }
    }

    const lastBgMeta =
      handler._lastCreateBindGroup2Meta ||
      (handler._lastCreateBindGroup2Meta = {
        id: 0,
        layoutId: 0,
        hasCbv: false,
        hasTexture: false,
        hasSampler: false,
      });
    lastBgMeta.id = id;
    lastBgMeta.layoutId = layoutId;
    lastBgMeta.hasCbv = hasCbv;
    lastBgMeta.hasTexture = hasTexture;
    lastBgMeta.hasSampler = hasSampler;

    let sampleTypeNonIntegers = null;
    if (nonIntBindings && nonIntBindings.length > 0) {
      sampleTypeNonIntegers = new Array(nonIntBindings.length);
      for (let ni = 0; ni < nonIntBindings.length; ni += 1) {
        const s = nonIntBindings[ni];
        sampleTypeNonIntegers[ni] = { binding: s.binding, format: s.format };
      }
    }

    // #2331 parity: when the bind group layout exceeded device per-stage limits, never call
    // device.createBindGroup against a null/invalid layout; keep bindGroupDescriptors intact
    // so layout:'auto' remap pipelines with fewer bindings can still bind the real resources.
    if (record.overLimits || !record.layout) {
      if (handler.processor && handler.processor.bindGroups) {
        handler.processor.bindGroups.delete(id);
      }
      handler.bindGroupDescriptors.set(id, {
        id,
        layoutId,
        layout: null,
        resources: descriptorResources,
        entries: descriptorResources,
        hasRtArenaBindings: Boolean(record.hasRtArenaBindings),
        dynamicSlotMeta,
        hasWritableBuffer,
        hasWritableTexture,
        hasReadOnlyBuffer,
        hasSampledTexture,
        sampleTypeDummies,
        sampleTypeReverseMismatches,
        sampleTypeNonIntegers,
        dummyCount,
        nullBindingCount,
        fallbackDummyCount,
        overLimits: true,
      });
      flushSampleTypeHintsForLayout(
        sampleTypeHints,
        layoutId,
        nonIntBindings && nonIntBindings.length > 0 ? nonIntBindings : sampleTypeReverseMismatches,
        sampleTypeDummies
      );
      if (isBindingArrayBg && handler.telemetry) handler.telemetry.bindingArrayBindGroups += 1;
      invalidateRemappedBindGroupsForBindGroupOnly(handler, id);
      dedupResIds.length = 0;
      dedupExtraObjs.length = 0;
      return true;
    }

    // W186: hot-path PresentX multi-plane bind-group cache for 2-entry (2D float texture + sampler)
    // plane-blit bind groups, keyed by (planeTextureId, viewFormat, sampler, layout) and invalidated
    // on texture/sampler/layout/device changes.
    let bindGroup = null;
    let fellBackToAllDummies = false;
    let presentxCacheKey = null;
    let presentxTexDesc = null;
    let presentxLiveTexture = null;
    let presentxTexGen = 0;
    let presentxViewFormat = null;
    let presentxViewDescKey = null;
    let presentxSmpDesc = null;
    if (
      !isBindingArrayBg &&
      !record.hasBindingArrays &&
      bgEntryCount === 2 &&
      Array.isArray(record.entries) &&
      record.entries.length === 2 &&
      descriptorResources.length === 2
    ) {
      let texLayout = null;
      let smpLayout = null;
      for (let i = 0; i < 2; i += 1) {
        const le = record.entries[i];
        if (!le) continue;
        if (
          !texLayout &&
          le.texture &&
          !le.texture.multisampled &&
          le.texture.viewDimension === '2d' &&
          le.texture.sampleType === 'float'
        ) {
          texLayout = le;
        } else if (!smpLayout && le.sampler) {
          smpLayout = le;
        }
      }
      if (texLayout && smpLayout) {
        let texDesc = null;
        let smpDesc = null;
        for (let i = 0; i < 2; i += 1) {
          const r = descriptorResources[i];
          if (!r) continue;
          if (
            !texDesc &&
            r.binding === texLayout.binding &&
            r.kind === 'texture' &&
            !r.isDummy &&
            !r.entryUsedDummy &&
            Number.isInteger(r.planeTextureId) &&
            r.planeTextureId > 0
          ) {
            texDesc = r;
          } else if (
            !smpDesc &&
            r.binding === smpLayout.binding &&
            r.kind === 'sampler' &&
            r.resource
          ) {
            smpDesc = r;
          }
        }
        if (texDesc && smpDesc) {
          const liveTexture = handler.processor.textures.get(texDesc.planeTextureId) || null;
          if (liveTexture && liveTexture.destroyed !== true) {
            presentxTexGen = handler._getTextureGeneration(texDesc.planeTextureId, liveTexture);
            presentxViewFormat = texDesc.textureFormat || 'default';
            presentxViewDescKey = packPresentXViewDescKey(
              texDesc.viewDesc,
              packTextureViewKey,
              buildTextureViewKey
            );
            presentxTexDesc = texDesc;
            presentxLiveTexture = liveTexture;
            presentxSmpDesc = smpDesc;
            let cached = lookupPresentXFast(
              handler,
              texDesc.planeTextureId,
              presentxTexGen,
              presentxViewFormat,
              presentxViewDescKey,
              smpDesc.resource,
              null,
              record.layout,
              texDesc.binding,
              smpDesc.binding
            );
            if (cached) {
              presentxCacheKey = cached.cacheKey;
            } else {
              presentxCacheKey = `px:${texDesc.planeTextureId}:${presentxTexGen}:${presentxViewFormat}:${presentxViewDescKey}:s=${gpuObjectId(
                smpDesc.resource
              )}:p=0:l=${gpuObjectId(record.layout)}:b=${texDesc.binding},${smpDesc.binding}`;
              cached = handler.presentxBindGroupCache.get(presentxCacheKey);
            }
            if (
              cached &&
              cached.device === handler.device &&
              cached.deviceGeneration === handler._cachedDeviceGeneration &&
              cached.texture === liveTexture &&
              cached.texture.destroyed !== true &&
              cached.view &&
              cached.view.destroyed !== true &&
              cached.bindGroup &&
              cached.bindGroup.destroyed !== true &&
              cached.textureGen === presentxTexGen &&
              cached.sampler === smpDesc.resource &&
              cached.sampler.destroyed !== true &&
              !isMarkedDestroyedObject(handler, cached.sampler) &&
              cached.layout === record.layout
            ) {
              handler._cachePresentXBindGroup(presentxCacheKey, cached);
              handler.telemetry.presentxBindGroupCacheHits += 1;
              bindGroup = cached.bindGroup;
            }
          }
        }
      }
    }

    const dedupCache = !presentxCacheKey && !isBindingArrayBg ? handler._v2BindGroupDedupCache : null;
    const useParallelDedup = Boolean(
      dedupCache &&
        typeof dedupCache.lookupParallel === 'function' &&
        typeof dedupCache.storeParallel === 'function'
    );
    let dedupKey = null;
    if (!bindGroup && dedupCache && bgEntryCount > 0) {
      if (useParallelDedup) {
        bindGroup = dedupCache.lookupParallel(
          record.layout,
          bgBindings,
          bgResources,
          bgEntryCount,
          handler.device,
          handler._cachedDeviceGeneration,
          gpuObjectId
        );
      } else {
        const legacyEntries = new Array(bgEntryCount);
        for (let ei = 0; ei < bgEntryCount; ei += 1) {
          legacyEntries[ei] = { binding: bgBindings[ei], resource: bgResources[ei] };
        }
        dedupKey = dedupCache.buildKey(gpuObjectId(record.layout), legacyEntries, gpuObjectId);
        if (dedupKey) {
          bindGroup = dedupCache.get(
            dedupKey,
            handler.device,
            handler._cachedDeviceGeneration,
            record.layout
          );
        }
      }
    }

    if (!bindGroup) {
      const entryPool =
        handler._remapEntryPool ||
        (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
      let pooledBatch = null;
      let createDesc;
      let createEntries = null;
      if (entryPool) {
        pooledBatch = entryPool.acquire(bgEntryCount);
        createEntries = pooledBatch.entries;
        createDesc = pooledBatch.desc;
        createDesc.layout = record.layout;
        for (let ei = 0; ei < bgEntryCount; ei += 1) {
          const slot = createEntries[ei];
          slot.binding = bgBindings[ei];
          slot.resource = bgResources[ei];
        }
      } else {
        createEntries = new Array(bgEntryCount);
        for (let ei = 0; ei < bgEntryCount; ei += 1) {
          createEntries[ei] = { binding: bgBindings[ei], resource: bgResources[ei] };
        }
        createDesc = { layout: record.layout, entries: createEntries };
      }
      try {
        bindGroup = handler.device.createBindGroup(createDesc);
        if (bgCounters) bgCounters.bumpV2Create(handler.device);
      } catch (err) {
        if (Array.isArray(record.entries)) {
          presentxCacheKey = null;
          dedupKey = null;
          fellBackToAllDummies = true;
          try {
            const fallbackEntries = handler._buildAllDummyEntriesForLayout(
              record.entries,
              layoutId
            );
            bindGroup = handler.device.createBindGroup({
              layout: record.layout,
              entries: fallbackEntries,
            });
            if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.V2_DUMMY_FALLBACK);
            if (dynamicSlotMeta) {
              for (let di = 0; di < dynamicSlotMeta.length; di += 1) {
                if (dynamicSlotMeta[di]) dynamicSlotMeta[di].isDummy = true;
              }
            }
            countBindGroupFallback(handler, 'create_retry_dummy');
            handler._recordTelemetryWarningOnce(
              `bg-create-retry-dummy:${layoutId}`,
              `bind group ${id}: createBindGroup threw (${String(
                err && err.message ? err.message : err
              )}); retried with all-dummy entries`
            );
          } catch (err2) {
            if (
              handler.processor &&
              typeof handler.processor._maybeSignalDeviceLostFromError === 'function'
            ) {
              handler.processor._maybeSignalDeviceLostFromError(err2, 'createBindGroup');
            }
            handler._packetError = `bind group ${id}: ${String(
              err2 && err2.message ? err2.message : err2
            )}`;
            return false;
          }
        } else {
          if (
            handler.processor &&
            typeof handler.processor._maybeSignalDeviceLostFromError === 'function'
          ) {
            handler.processor._maybeSignalDeviceLostFromError(err, 'createBindGroup');
          }
          handler._packetError = `bind group ${id}: ${String(
            err && err.message ? err.message : err
          )}`;
          return false;
        }
      } finally {
        if (pooledBatch && entryPool) {
          entryPool.release(pooledBatch, fellBackToAllDummies ? null : bindGroup);
        }
      }
      if (presentxCacheKey && presentxTexDesc && presentxLiveTexture && presentxSmpDesc) {
        handler.telemetry.presentxBindGroupCacheMisses += 1;
        handler._cachePresentXBindGroup(presentxCacheKey, {
          view: presentxTexDesc.resource,
          planeTextureId: presentxTexDesc.planeTextureId,
          texture: presentxLiveTexture,
          textureGen: presentxTexGen,
          viewFormat: presentxViewFormat,
          viewDescKey: presentxViewDescKey,
          samplerId: Number.isInteger(presentxSmpDesc.samplerId) ? presentxSmpDesc.samplerId : 0,
          sampler: presentxSmpDesc.resource,
          layoutId,
          layout: record.layout,
          pipelineId: 0,
          pipeline: null,
          textureBinding: presentxTexDesc.binding,
          samplerBinding: presentxSmpDesc.binding,
          cacheKey: presentxCacheKey,
          device: handler.device,
          deviceGeneration: handler._cachedDeviceGeneration,
          bindGroup,
        });
      } else if (dedupCache && !fellBackToAllDummies && bgEntryCount > 0) {
        if (useParallelDedup) {
          dedupCache.storeParallel(
            record.layout,
            bgBindings,
            bgResources,
            bgEntryCount,
            bindGroup,
            handler.device,
            handler._cachedDeviceGeneration,
            dedupResIds,
            dedupExtraObjs.length > 0 ? dedupExtraObjs : null,
            gpuObjectId
          );
        } else if (dedupKey) {
          const legacyEntries = new Array(bgEntryCount);
          for (let ei = 0; ei < bgEntryCount; ei += 1) {
            legacyEntries[ei] = { binding: bgBindings[ei], resource: bgResources[ei] };
          }
          dedupCache.set(
            dedupKey,
            bindGroup,
            handler.device,
            handler._cachedDeviceGeneration,
            record.layout,
            legacyEntries,
            dedupResIds,
            dedupExtraObjs.length > 0 ? dedupExtraObjs : null
          );
        }
      }
    }
    if (fellBackToAllDummies) {
      fallbackDummyCount = Math.max(
        fallbackDummyCount,
        bgEntryCount || (Array.isArray(record.entries) ? record.entries.length : 0) || 1
      );
    }
    handler.processor.bindGroups.set(id, bindGroup);
    const bgDesc = {
      id,
      layoutId,
      layout: record.layout,
      device: handler.device || null,
      deviceGen: liveDeviceGen,
      resources: descriptorResources,
      entries: descriptorResources,
      hasRtArenaBindings: Boolean(record.hasRtArenaBindings),
      dynamicSlotMeta,
      writableStorageTexIds,
      hasWritableBuffer,
      hasWritableTexture,
      hasReadOnlyBuffer,
      hasSampledTexture,
      sampleTypeDummies,
      sampleTypeReverseMismatches,
      sampleTypeNonIntegers,
      dummyCount,
      nullBindingCount,
      fallbackDummyCount,
    };
    if (!fellBackToAllDummies && bindGroup && bindGroup.destroyed !== true) {
      stampVerifiedEpoch(bgDesc, handler, liveDeviceGen);
    }
    handler.bindGroupDescriptors.set(id, bgDesc);
    if (
      rawDedupCache &&
      !presentxCacheKey &&
      !fellBackToAllDummies &&
      !hasTwinOrProxy &&
      bgEntryCount === count &&
      descriptorResources.length === count &&
      dummyCount === 0 &&
      fallbackDummyCount === 0 &&
      nullBindingCount === 0 &&
      !sampleTypeDummies &&
      !sampleTypeReverseMismatches &&
      dedupCache &&
      typeof dedupCache.hasBindGroup === 'function' &&
      dedupCache.hasBindGroup(bindGroup)
    ) {
      rawDedupCache.store(handler, record, view, offset, count, liveDeviceGen, {
        bindGroup,
        descriptorResources,
        dynamicSlotMeta,
        writableStorageTexIds,
        sampleTypeNonIntegers,
        hasCbv,
        hasTexture,
        hasSampler,
        hasRtArenaBindings: Boolean(record.hasRtArenaBindings),
        hasWritableBuffer,
        hasWritableTexture,
        hasReadOnlyBuffer,
        hasSampledTexture,
      });
    }
    flushSampleTypeHintsForLayout(
      sampleTypeHints,
      layoutId,
      nonIntBindings && nonIntBindings.length > 0 ? nonIntBindings : sampleTypeReverseMismatches,
      sampleTypeDummies
    );
    if (
      handler.processor._diagnosticsTracker &&
      typeof handler.processor._diagnosticsTracker.recordBindGroupFlags === 'function'
    ) {
      handler.processor._diagnosticsTracker.recordBindGroupFlags(id, fallbackDummyCount, 0);
    }
    if (isBindingArrayBg) handler.telemetry.bindingArrayBindGroups += 1;
    invalidateRemappedBindGroupsForBindGroupOnly(handler, id);
    return true;
    } finally {
      clearBindGroupEntryScratch(entryCtx, entryOut);
      if (nonIntBindings !== null) {
        for (let ni = 0; ni < nonIntBindings.length; ni += 1) {
          nonIntBindings[ni].format = '';
        }
        nonIntBindings.length = 0;
      }
      dedupResIds.length = 0;
      dedupExtraObjs.length = 0;
      seenBindings.clear();
      for (let ci = 0; ci < bgEntryCount; ci += 1) {
        bgResources[ci] = null;
      }
    }
  }

  const exportedApi = Object.freeze({
    createBindGroup,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupV2Builder = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupV2Builder = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
