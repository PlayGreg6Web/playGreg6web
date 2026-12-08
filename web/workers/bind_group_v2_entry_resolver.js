// Per-entry Buffer, TextureView, Sampler, and null-binding resolution and validation
// helpers for CreateBindGroup2, split out of web/workers/bind_group_packet_codec.js.
// Uses reusable zero-alloc scratch contexts so steady-state bind-group creation incurs
// zero per-entry heap allocations.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupV2EntryResolver)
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
  if (!enums) {
    throw new Error(
      'bind_group_v2_entry_resolver.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'bind_group_v2_entry_resolver.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  const wgslParser = resolveSiblingModule(
    'PlayGta6WgslBindingParser',
    './wgsl_binding_parser.js'
  );
  if (!wgslParser) {
    throw new Error(
      'bind_group_v2_entry_resolver.js requires wgsl_binding_parser.js (globalThis.PlayGta6WgslBindingParser)'
    );
  }

  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  if (!fallbackRes) {
    throw new Error(
      'bind_group_v2_entry_resolver.js requires bind_group_fallback_resources.js (globalThis.PlayGta6BindGroupFallbackResources)'
    );
  }

  const viewSwizzle = resolveSiblingModule(
    'PlayGta6TextureViewSwizzle',
    './texture_view_swizzle.js'
  );

  const {
    BIND_RESOURCE_TYPE,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    EMPTY_TEXTURE_VIEW_DESC,
    deviceHasFeature,
    isBcCompressedFormat,
    isCombinedDepthStencilFormat,
    isDepthOrStencilTextureFormat,
    isFloat32TextureFormat,
    resolveEffectiveViewFormat,
    isTextureSampleTypeCompatible,
    isStorageAccessCompatible,
    isSamplerFilteringDesc,
  } = enums;

  const { decodeTextureViewDesc } = passCodec;

  const { extractBindingMinSize } = wgslParser;

  const {
    classifyIntegerTextureSampleType,
    getLayoutGuards,
    readU64Offset,
    readU64SizeClamped,
    getCachedDeviceBufferLimits,
    copyViewDescWithOverrides,
    isMarkedDestroyedObject,
    unwrapTwinView,
    resolveTwinFormat,
    resolveTwinSampleType,
    isTwinCompatibleWithExpectedSampleType,
    countBindGroupFallback,
    acquireZeroPaddedBufferCopy,
  } = fallbackRes;

  const _scratchViewDimParams = {
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    width: null,
    height: null,
    viewDimension: null,
    baseArrayLayer: 0,
    arrayLayerCount: 0,
    entryViewDimension: '2d',
    isStorageTexture: false,
    multisampled: false,
  };
  const _scratchViewDimResult = {
    fit: 'same',
    compatible: true,
    useDummy: false,
    coercedDimension: null,
    coercedBaseArrayLayer: null,
    coercedArrayLayerCount: null,
    sourceViewDim: '2d',
    targetViewDim: '2d',
    mismatchKind: null,
  };

  function shouldWarnOnce(handler, key) {
    const seen = handler._seenWarningKeys;
    return !seen || !seen.has(key);
  }

  function resolveTextureFormatInline(texMeta, texObj, viewDesc) {
    if (viewDesc && viewDesc !== EMPTY_TEXTURE_VIEW_DESC) {
      const vf = viewDesc.format;
      if (typeof vf === 'string' && vf !== 'undefined') {
        if (texMeta && texMeta.bcFallback && isBcCompressedFormat(vf)) return texMeta.format;
        if (
          texMeta &&
          texMeta.formatFallback &&
          vf === 'depth32float-stencil8' &&
          texMeta.format === 'depth24plus-stencil8'
        ) {
          return texMeta.format;
        }
        return vf;
      }
    }
    if (texMeta && texMeta.format) return texMeta.format;
    if (!texObj) return null;
    const tf = texObj.format;
    if (typeof tf === 'string') return tf;
    const td = texObj.desc;
    return td && typeof td.format === 'string' ? td.format : null;
  }

  function resolveTexExtent(texMeta, texObj, isHeight) {
    const mVal = texMeta ? (isHeight ? texMeta.height : texMeta.width) : null;
    if (typeof mVal === 'number' && mVal) return mVal;
    if (!texObj) return null;
    const tVal = isHeight ? texObj.height : texObj.width;
    if (typeof tVal === 'number' && tVal) return tVal;
    const size = texObj.desc && texObj.desc.size;
    const sVal = size ? (isHeight ? size.height : size.width) : null;
    return typeof sVal === 'number' && sVal ? sVal : null;
  }

  function resolveSampleTypeHints(handler) {
    if (!handler) return null;
    if (handler.sampleTypeHints !== undefined) {
      return handler.sampleTypeHints || null;
    }
    if (handler.processor && handler.processor.sampleTypeHints) {
      return handler.processor.sampleTypeHints;
    }
    return null;
  }

  function isKnownNonIntegerTextureFormat(format) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') {
      return false;
    }
    const first = format.charCodeAt(0);
    if (first <= 32 || format.charCodeAt(format.length - 1) <= 32) {
      const trimmed = format.trim().toLowerCase();
      if (trimmed.length === 0 || trimmed === 'undefined') return false;
      return classifyIntegerTextureSampleType(trimmed) === null;
    }
    if (format.length === 9 && (first === 85 || first === 117) && format.toLowerCase() === 'undefined') {
      return false;
    }
    return classifyIntegerTextureSampleType(format) === null;
  }

  function recordScratchNonIntegerBinding(list, pool, binding, format) {
    if (!list) return;
    const idx = list.length;
    let slot = pool ? pool[idx] : null;
    if (!slot) {
      slot = { binding: 0, format: '' };
      if (pool) pool[idx] = slot;
    }
    slot.binding = binding;
    slot.format = format;
    list.push(slot);
  }

  function flushSampleTypeHintsForLayout(
    sampleTypeHints,
    layoutId,
    nonIntBindings,
    sampleTypeDummies
  ) {
    if (!sampleTypeHints || layoutId <= 0) return;
    if (
      nonIntBindings &&
      nonIntBindings.length > 0 &&
      typeof sampleTypeHints.noteBindGroupLayoutNonInteger === 'function'
    ) {
      sampleTypeHints.noteBindGroupLayoutNonInteger(layoutId, nonIntBindings);
    }
    if (
      sampleTypeDummies &&
      sampleTypeDummies.length > 0 &&
      typeof sampleTypeHints.noteBindGroupLayout === 'function'
    ) {
      sampleTypeHints.noteBindGroupLayout(layoutId, sampleTypeDummies);
    }
  }

  function countSampleTypeMismatchFallback(handler, expectedSampleType, actualSampleType) {
    countBindGroupFallback(handler, 'sample_type_mismatch');
    const reasons =
      handler && handler.telemetry && handler.telemetry.bindGroupValidationFallbackReasons;
    if (!reasons) return;
    if (
      actualSampleType &&
      (expectedSampleType === 'float' || expectedSampleType === 'unfilterable-float')
    ) {
      reasons.sample_type_mismatch_forward = (reasons.sample_type_mismatch_forward || 0) + 1;
    } else if (!actualSampleType && (expectedSampleType === 'uint' || expectedSampleType === 'sint')) {
      reasons.sample_type_mismatch_reverse = (reasons.sample_type_mismatch_reverse || 0) + 1;
    }
  }

  function createBindGroupEntryCtxScratch() {
    return {
      handler: null,
      view: null,
      id: 0,
      layoutId: 0,
      scratchViewDesc: null,
      textureTwins: null,
      o: 0,
      binding: 0,
      effectiveBinding: 0,
      type: 0,
      resourceId: 0,
      layoutEntry: null,
      layoutExpectsBuffer: false,
      layoutExpectsSampler: false,
      kindMismatch: false,
      cachedLimits: null,
      writableStorageTexIds: null,
      sampleTypeDummies: null,
      sampleTypeReverseMismatches: null,
      sampleTypeNonIntegers: null,
      sampleTypeNonIntPool: null,
    };
  }

  function createBindGroupEntryOutScratch() {
    return {
      realResource: null,
      entryResource: null,
      entryUsedDummy: false,
      entryUsedTwin: false,
      twinSampleType: null,
      twinFormat: null,
      resolvedBufferObj: null,
      resolvedTextureObj: null,
      bufferUsage: null,
      bufferRequestedUsage: null,
      bufferSizeKnown: null,
      textureUsage: null,
      textureFormat: null,
      textureViewDimension: null,
      textureDimensionKnown: null,
      textureLayersKnown: null,
      textureMultisampled: null,
      textureViewDescUsed: null,
      samplerComparison: null,
      sampleTypeMismatchFormat: null,
      sampleTypeMismatchType: null,
    };
  }

  function resetBindGroupEntryOut(out) {
    out.realResource = null;
    out.entryResource = null;
    out.entryUsedDummy = false;
    out.entryUsedTwin = false;
    out.twinSampleType = null;
    out.twinFormat = null;
    out.resolvedBufferObj = null;
    out.resolvedTextureObj = null;
    out.bufferUsage = null;
    out.bufferRequestedUsage = null;
    out.bufferSizeKnown = null;
    out.textureUsage = null;
    out.textureFormat = null;
    out.textureViewDimension = null;
    out.textureDimensionKnown = null;
    out.textureLayersKnown = null;
    out.textureMultisampled = null;
    out.textureViewDescUsed = null;
    out.samplerComparison = null;
    out.sampleTypeMismatchFormat = null;
    out.sampleTypeMismatchType = null;
  }

  function clearBindGroupEntryScratch(ctx, out) {
    if (ctx) {
      ctx.handler = null;
      ctx.view = null;
      ctx.scratchViewDesc = null;
      ctx.textureTwins = null;
      ctx.layoutEntry = null;
      ctx.cachedLimits = null;
      ctx.writableStorageTexIds = null;
      ctx.sampleTypeDummies = null;
      ctx.sampleTypeReverseMismatches = null;
      ctx.sampleTypeNonIntegers = null;
      ctx.sampleTypeNonIntPool = null;
    }
    if (out) {
      resetBindGroupEntryOut(out);
    }
  }

  function resolveNullBindGroupEntry(ctx, out) {
    const handler = ctx.handler;
    const effectiveBinding = ctx.effectiveBinding;
    const type = ctx.type;
    const layoutEntry = ctx.layoutEntry;
    const layoutExpectsSampler = ctx.layoutExpectsSampler;
    let entryResource = null;
    let entryUsedDummy = false;
    let samplerComparison = null;
    if (layoutExpectsSampler || type === BIND_RESOURCE_TYPE.SAMPLER) {
      const samplerKind =
        (layoutEntry && layoutEntry.sampler && layoutEntry.sampler.type) || 'filtering';
      const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
      if (fallbackSampler) {
        entryResource = fallbackSampler;
        entryUsedDummy = true;
        samplerComparison = samplerKind === 'comparison';
        handler.telemetry.fallbackSamplersBound += 1;
      } else if (layoutEntry) {
        entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
        if (entryResource) entryUsedDummy = true;
      }
    } else {
      entryResource = layoutEntry
        ? handler._dummyResource(layoutEntry, effectiveBinding)
        : null;
      if (entryResource) entryUsedDummy = true;
    }
    out.entryResource = entryResource;
    out.entryUsedDummy = entryUsedDummy;
    out.samplerComparison = samplerComparison;
  }

  function resolveBufferBindGroupEntry(ctx, out) {
    const handler = ctx.handler;
    const view = ctx.view;
    const o = ctx.o;
    const id = ctx.id;
    const layoutId = ctx.layoutId;
    const binding = ctx.binding;
    const effectiveBinding = ctx.effectiveBinding;
    const resourceId = ctx.resourceId;
    const layoutEntry = ctx.layoutEntry;
    const layoutExpectsBuffer = ctx.layoutExpectsBuffer;
    const kindMismatch = ctx.kindMismatch;
    let cachedLimits = ctx.cachedLimits;
    let realResource = null;
    let entryResource = null;
    let entryUsedDummy = false;
    let resolvedBufferObj = null;
    let bufferUsage = null;
    let bufferRequestedUsage = null;
    let bufferSizeKnown = null;
    const buffer = handler.processor.buffers.get(resourceId);
    const bufferLive = Boolean(buffer && buffer.destroyed !== true);
    if (bufferLive) {
      resolvedBufferObj = buffer;
      const bufMeta =
        handler.processor &&
        handler.processor._bufferMeta &&
        typeof handler.processor._bufferMeta.get === 'function'
          ? handler.processor._bufferMeta.get(resourceId)
          : null;
      if (typeof buffer.usage === 'number') {
        bufferUsage = buffer.usage;
      } else if (bufMeta && typeof bufMeta.usage === 'number') {
        bufferUsage = bufMeta.usage;
      } else if (buffer.desc && typeof buffer.desc.usage === 'number') {
        bufferUsage = buffer.desc.usage;
      }
      if (bufMeta && typeof bufMeta.requestedUsage === 'number') {
        bufferRequestedUsage = bufMeta.requestedUsage;
      }
      const bufOffset = readU64Offset(view, o + 16);
      const requestedSize = readU64SizeClamped(view, o + 24);
      const bufferSize =
        typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0
          ? buffer.size
          : bufMeta &&
              typeof bufMeta.byteSize === 'number' &&
              Number.isFinite(bufMeta.byteSize) &&
              bufMeta.byteSize >= 0
            ? bufMeta.byteSize
            : buffer.desc &&
                typeof buffer.desc.size === 'number' &&
                Number.isFinite(buffer.desc.size) &&
                buffer.desc.size >= 0
              ? buffer.desc.size
              : null;
      bufferSizeKnown = bufferSize;
      const bufLayoutType = layoutExpectsBuffer ? layoutEntry.buffer.type || 'uniform' : null;
      const isStorageBufLayout =
        bufLayoutType === 'storage' || bufLayoutType === 'read-only-storage';
      const requiredBufferUsage =
        bufLayoutType === 'uniform'
          ? GPU_BUFFER_USAGE_UNIFORM
          : bufLayoutType
            ? GPU_BUFFER_USAGE_STORAGE
            : 0;
      const bufferUsageMismatch =
        layoutExpectsBuffer &&
        bufferUsage !== null &&
        requiredBufferUsage !== 0 &&
        (bufferUsage & requiredBufferUsage) === 0;
      const minBindingSize =
        layoutExpectsBuffer && !bufferUsageMismatch ? extractBindingMinSize(layoutEntry) : 0;
      if (cachedLimits === null && (bufLayoutType === 'uniform' || isStorageBufLayout)) {
        cachedLimits = getCachedDeviceBufferLimits(handler);
      }
      const offsetAlignment =
        bufLayoutType === 'uniform'
          ? cachedLimits.minUniformAlign
          : isStorageBufLayout
            ? cachedLimits.minStorageAlign
            : 1;
      const maxBindingSize =
        bufLayoutType === 'uniform'
          ? cachedLimits.maxUniformBindingSize
          : isStorageBufLayout
            ? cachedLimits.maxStorageBindingSize
            : Infinity;

      if (
        !kindMismatch &&
        !bufferUsageMismatch &&
        layoutExpectsBuffer &&
        bufOffset > 0 &&
        offsetAlignment > 1 &&
        bufOffset % offsetAlignment !== 0
      ) {
        countBindGroupFallback(handler, 'buffer_unaligned_offset');
        const wk = `bg-buffer-unaligned-offset:${layoutId}:${effectiveBinding}:${offsetAlignment}`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} offset ${bufOffset} not aligned to ${offsetAlignment}B; using dummy buffer`);
        entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
        entryUsedDummy = true;
      } else if (bufferSize !== null && bufOffset >= bufferSize) {
        if (layoutEntry) {
          countBindGroupFallback(handler, 'buffer_oob');
          const wk = `bg-buffer-oob:${layoutId}:${binding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} offset ${bufOffset} exceeds buffer size ${bufferSize}; using dummy buffer`);
          entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
          entryUsedDummy = true;
        }
      } else {
        let effectiveSize = requestedSize;
        if (bufferSize !== null && effectiveSize > 0 && bufOffset + effectiveSize > bufferSize) {
          effectiveSize = bufferSize - bufOffset;
        }
        const remaining = bufferSize !== null ? bufferSize - bufOffset : null;
        let undersizedForLayout = false;
        if (!kindMismatch && !bufferUsageMismatch && layoutExpectsBuffer) {
          const rawBoundSize = effectiveSize > 0 ? effectiveSize : remaining;
          if (rawBoundSize !== null && rawBoundSize > maxBindingSize) {
            effectiveSize = isStorageBufLayout
              ? Math.floor(maxBindingSize / 4) * 4
              : maxBindingSize;
            const wk = `bg-buffer-max-size:${layoutId}:${effectiveBinding}:${maxBindingSize}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} size ${rawBoundSize} clamped to maxBindingSize ${effectiveSize}`);
          }
          if (isStorageBufLayout) {
            const curStorageSize = effectiveSize > 0 ? effectiveSize : remaining;
            if (curStorageSize !== null && curStorageSize < 4 && minBindingSize <= 0) {
              undersizedForLayout = true;
              const wk = `bg-storage-size-too-small:${layoutId}:${effectiveBinding}`;
              if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} storage buffer size ${curStorageSize} < 4B; using dummy buffer`);
            } else if (effectiveSize > 0 && effectiveSize % 4 !== 0) {
              const alignedUp = Math.ceil(effectiveSize / 4) * 4;
              if (
                (remaining === null || alignedUp <= remaining) &&
                alignedUp <= maxBindingSize
              ) {
                effectiveSize = alignedUp;
              } else {
                effectiveSize = Math.floor(effectiveSize / 4) * 4;
              }
            } else if (effectiveSize === 0 && remaining !== null && remaining % 4 !== 0) {
              effectiveSize = Math.floor(remaining / 4) * 4;
            }
          }
        }
        let zeroPaddedBuffer = null;
        if (!undersizedForLayout && minBindingSize > 0) {
          const neededMin = isStorageBufLayout
            ? Math.ceil(minBindingSize / 4) * 4
            : minBindingSize;
          const boundSize = effectiveSize > 0 ? effectiveSize : remaining;
          if (boundSize !== null && boundSize < neededMin) {
            if (
              remaining !== null &&
              remaining >= neededMin &&
              neededMin <= maxBindingSize
            ) {
              effectiveSize = neededMin;
              const wk = `bg-buffer-widen:${layoutId}:${binding}:${neededMin}`;
              if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} size widened to layout minBindingSize ${neededMin}`);
            } else if (layoutEntry) {
              // Mirror Native Dawn #2221/#2226: preserve real guest CBV/storage bytes in a
              // zero-padded GPU buffer instead of discarding them for an all-zero dummy buffer.
              const copyable = remaining !== null ? Math.min(boundSize, remaining) : boundSize;
              if (!kindMismatch && !bufferUsageMismatch && neededMin <= maxBindingSize) {
                zeroPaddedBuffer = acquireZeroPaddedBufferCopy(
                  handler,
                  resourceId,
                  buffer,
                  bufferUsage,
                  bufOffset,
                  copyable,
                  neededMin
                );
              }
              if (zeroPaddedBuffer) {
                effectiveSize = neededMin;
                handler.telemetry.undersizedBufferZeroPads =
                  (handler.telemetry.undersizedBufferZeroPads || 0) + 1;
                const wk = `bg-buffer-zeropad:${layoutId}:${binding}:${neededMin}`;
                if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} copied ${copyable}B into zero-padded ${neededMin}B buffer`);
              } else {
                const wk = `bg-buffer-undersized:${layoutId}:${binding}:${neededMin}`;
                if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} buffer smaller than minBindingSize ${neededMin}; using dummy buffer`);
                undersizedForLayout = true;
              }
            }
          }
        }
        if (undersizedForLayout) {
          countBindGroupFallback(handler, 'buffer_undersized');
          entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
          entryUsedDummy = true;
        } else if (zeroPaddedBuffer) {
          realResource = { buffer: zeroPaddedBuffer, offset: 0, size: effectiveSize };
          entryResource = realResource;
          bufferSizeKnown =
            typeof zeroPaddedBuffer.size === 'number' && zeroPaddedBuffer.size > 0
              ? zeroPaddedBuffer.size
              : effectiveSize;
        } else {
          realResource = { buffer, offset: bufOffset };
          if (effectiveSize > 0) realResource.size = effectiveSize;
          if (kindMismatch) {
            handler.telemetry.bindGroupKindMismatches += 1;
            const wk = `bg-kind-mismatch:${layoutId}:${binding}:buffer`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} buffer resource mismatches layout entry; substituting dummy resource`);
            entryResource = handler._fallbackResourceForLayoutEntry(layoutEntry, false, effectiveBinding);
            entryUsedDummy = true;
          } else if (bufferUsageMismatch) {
            countBindGroupFallback(handler, 'buffer_usage_mismatch');
            const wk = `bg-buffer-usage-mismatch:${layoutId}:${binding}:${bufLayoutType}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} buffer usage 0x${bufferUsage.toString(16)} lacks required ${bufLayoutType} usage; using dummy buffer`);
            entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
            entryUsedDummy = true;
          } else {
            entryResource = realResource;
          }
        }
      }
    } else if (layoutEntry) {
      handler.telemetry.missingResourceFallbacks += 1;
      const wk = `bg-missing-buffer:${layoutId}:${effectiveBinding}:${resourceId}`;
      if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} buffer ${resourceId} unavailable; substituting dummy resource`);
      entryResource = handler._fallbackResourceForLayoutEntry(
        layoutEntry,
        true,
        effectiveBinding
      );
      entryUsedDummy = true;
    }
    ctx.cachedLimits = cachedLimits;
    out.realResource = realResource;
    out.entryResource = entryResource;
    out.entryUsedDummy = entryUsedDummy;
    out.resolvedBufferObj = resolvedBufferObj;
    out.bufferUsage = bufferUsage;
    out.bufferRequestedUsage = bufferRequestedUsage;
    out.bufferSizeKnown = bufferSizeKnown;
  }

  function resolveTextureViewBindGroupEntry(ctx, out) {
    const handler = ctx.handler;
    const view = ctx.view;
    const o = ctx.o;
    const id = ctx.id;
    const layoutId = ctx.layoutId;
    const binding = ctx.binding;
    const effectiveBinding = ctx.effectiveBinding;
    const resourceId = ctx.resourceId;
    const layoutEntry = ctx.layoutEntry;
    const kindMismatch = ctx.kindMismatch;
    const scratchViewDesc = ctx.scratchViewDesc;
    const textureTwins = ctx.textureTwins;
    let writableStorageTexIds = ctx.writableStorageTexIds;
    let sampleTypeDummies = ctx.sampleTypeDummies;
    let sampleTypeReverseMismatches = ctx.sampleTypeReverseMismatches;
    let realResource = null;
    let entryResource = null;
    let entryUsedDummy = false;
    let entryUsedTwin = false;
    let twinSampleType = null;
    let twinFormat = null;
    let resolvedTextureObj = null;
    let textureUsage = null;
    let textureFormat = null;
    let textureViewDimension = null;
    let textureDimensionKnown = null;
    let textureLayersKnown = null;
    let textureMultisampled = null;
    let textureViewDescUsed = null;
    let sampleTypeMismatchFormat = null;
    let sampleTypeMismatchType = null;
    const viewDesc =
      (view.getUint32(o + 32, true) |
        view.getUint32(o + 36, true) |
        view.getUint32(o + 40, true) |
        view.getUint32(o + 44, true)) === 0
        ? EMPTY_TEXTURE_VIEW_DESC
        : decodeTextureViewDesc(view, o + 32, scratchViewDesc);
    const texMeta = handler.textureMeta.get(resourceId) || null;
    const texObj = handler.processor.textures.get(resourceId) || null;
    const texFormat = resolveTextureFormatInline(texMeta, texObj, viewDesc);
    const texLive = Boolean(
      texObj && texObj.destroyed !== true && typeof texObj.createView === 'function'
    );
    if (!texLive) {
      if (viewDesc && viewDesc !== EMPTY_TEXTURE_VIEW_DESC) {
        textureViewDescUsed = viewDesc;
      }
      if (layoutEntry) {
        handler.telemetry.missingResourceFallbacks += 1;
        const wk = `bg-missing-texture:${layoutId}:${effectiveBinding}:${resourceId}`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture ${resourceId} unavailable; substituting dummy resource`);
        entryResource = handler._fallbackResourceForLayoutEntry(
          layoutEntry,
          true,
          effectiveBinding
        );
        entryUsedDummy = true;
      }
    } else {
      resolvedTextureObj = texObj;
      if (texMeta && typeof texMeta.usage === 'number') {
        textureUsage = texMeta.usage;
      } else if (texObj) {
        const tu = texObj.usage;
        if (typeof tu === 'number') textureUsage = tu;
        else if (texObj.desc && typeof texObj.desc.usage === 'number') textureUsage = texObj.desc.usage;
      }
      textureFormat = texFormat || null;
      const actualTexDim = handler._resolveActualTextureDimension(texObj, texMeta);
      const isPromoted1DTo2D = Boolean(texMeta && texMeta.promoted1DTo2D === true);
      const baseLayers =
        (texMeta && typeof texMeta.depthOrArrayLayers === 'number'
          ? texMeta.depthOrArrayLayers
          : null) ||
        (texObj && typeof texObj.depthOrArrayLayers === 'number'
          ? texObj.depthOrArrayLayers
          : null) ||
        (texObj &&
        texObj.desc &&
        texObj.desc.size &&
        typeof texObj.desc.size.depthOrArrayLayers === 'number'
          ? texObj.desc.size.depthOrArrayLayers
          : 1);
      textureDimensionKnown = actualTexDim || '2d';
      textureLayersKnown = baseLayers;
      if (viewDesc && typeof viewDesc.dimension === 'string' && viewDesc.dimension !== 'undefined') {
        if (viewDesc.dimension === '1d' && (actualTexDim === '2d' || isPromoted1DTo2D)) {
          textureViewDimension = '2d';
        } else if (actualTexDim === '1d' && viewDesc.dimension !== '1d') {
          textureViewDimension = '1d';
        } else {
          textureViewDimension = viewDesc.dimension;
        }
      } else {
        const baseDim = actualTexDim || '2d';
        textureViewDimension = baseDim === '2d' && baseLayers > 1 ? '2d-array' : baseDim;
      }
      const sampleCount =
        (texMeta && typeof texMeta.sampleCount === 'number' ? texMeta.sampleCount : null) ||
        (texObj && typeof texObj.sampleCount === 'number' ? texObj.sampleCount : null) ||
        (texObj && texObj.desc && typeof texObj.desc.sampleCount === 'number'
          ? texObj.desc.sampleCount
          : null);
      if (sampleCount !== null) {
        textureMultisampled = sampleCount > 1;
      }
      textureViewDescUsed = viewDesc;
      if (kindMismatch) {
        const resolvedView = handler._textureView(resourceId, viewDesc);
        if (resolvedView) {
          realResource = resolvedView;
        } else {
          handler._packetError = null;
        }
        handler.telemetry.bindGroupKindMismatches += 1;
        const wk = `bg-kind-mismatch:${layoutId}:${binding}:texture`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} texture resource mismatches layout entry; substituting dummy resource`);
        entryResource = handler._fallbackResourceForLayoutEntry(layoutEntry, false);
        entryUsedDummy = true;
      } else if (layoutEntry && layoutEntry.storageTexture) {
        const expectedStorageFormat = layoutEntry.storageTexture.format || null;
        const expectedStorageDim = layoutEntry.storageTexture.viewDimension || '2d';
        const expectedStorageAccess = layoutEntry.storageTexture.access || 'write-only';
        const resolvedStorage = texFormat ? handler._resolveStorageFormat(texFormat) : null;
        if (
          resolvedStorage &&
          (!resolvedStorage.supportsStorageBinding || !resolvedStorage.storageFormat)
        ) {
          countBindGroupFallback(handler, 'storage_format_unsupported');
          const wk = `bg-storage-format-unsupported:${texFormat}:${binding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} storageTexture format ${texFormat} unsupported${resolvedStorage.reason ? ` (${resolvedStorage.reason})` : ''}; substituting dummy storage texture`);
          entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
          entryUsedDummy = true;
        } else if (textureMultisampled === true) {
          countBindGroupFallback(handler, 'storage_multisampled');
          const wk = `bg-storage-multisampled:${layoutId}:${effectiveBinding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} multisampled texture cannot bind as storageTexture; substituting dummy storage texture`);
          entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
          entryUsedDummy = true;
        } else if (
          textureUsage !== null &&
          (textureUsage & GPU_TEXTURE_USAGE_STORAGE_BINDING) === 0
        ) {
          countBindGroupFallback(handler, 'storage_usage_mismatch');
          const wk = `bg-storage-usage-mismatch:${layoutId}:${effectiveBinding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture usage 0x${textureUsage.toString(16)} lacks STORAGE_BINDING; substituting dummy storage texture`);
          entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
          entryUsedDummy = true;
        } else {
          const effectiveStorageFormat = resolvedStorage
            ? resolvedStorage.storageFormat
            : texFormat;
          if (
            expectedStorageFormat &&
            effectiveStorageFormat &&
            effectiveStorageFormat !== expectedStorageFormat
          ) {
            countBindGroupFallback(handler, 'storage_format_mismatch');
            const wk = `bg-storage-format-mismatch:${layoutId}:${effectiveBinding}:${effectiveStorageFormat}:${expectedStorageFormat}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} storageTexture format ${effectiveStorageFormat} mismatches layout ${expectedStorageFormat}; substituting dummy storage texture`);
            entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
            entryUsedDummy = true;
          } else if (
            effectiveStorageFormat &&
            !isStorageAccessCompatible(effectiveStorageFormat, expectedStorageAccess, handler.device)
          ) {
            countBindGroupFallback(handler, 'storage_access_unsupported');
            const wk = `bg-storage-access-unsupported:${layoutId}:${effectiveBinding}:${effectiveStorageFormat}:${expectedStorageAccess}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} storageTexture format ${effectiveStorageFormat} unsupported for ${expectedStorageAccess}; substituting dummy storage texture`);
            entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
            entryUsedDummy = true;
          } else {
            let storageViewDesc =
              resolvedStorage && resolvedStorage.needsLinearSiblingView
                ? copyViewDescWithOverrides(viewDesc, {
                    format: resolvedStorage.storageFormat,
                    mipLevelCount: 1,
                  })
                : viewDesc && viewDesc.mipLevelCount === 1
                  ? viewDesc
                  : copyViewDescWithOverrides(viewDesc, { mipLevelCount: 1 });
            const texDimForCheck = actualTexDim || '2d';
            const guards = getLayoutGuards();
            let dimCompatible = true;
            let storageMismatchKind = null;
            if (guards) {
              const p = _scratchViewDimParams;
              p.textureDimension = texDimForCheck;
              p.depthOrArrayLayers = baseLayers;
              p.width = null;
              p.height = null;
              p.viewDimension =
                storageViewDesc && storageViewDesc.dimension !== undefined
                  ? storageViewDesc.dimension
                  : null;
              p.baseArrayLayer =
                storageViewDesc && typeof storageViewDesc.baseArrayLayer === 'number'
                  ? storageViewDesc.baseArrayLayer
                  : 0;
              p.arrayLayerCount =
                storageViewDesc && typeof storageViewDesc.arrayLayerCount === 'number'
                  ? storageViewDesc.arrayLayerCount
                  : 0;
              p.entryViewDimension = expectedStorageDim;
              p.isStorageTexture = true;
              p.multisampled = false;
              const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
              if (vd.useDummy) {
                dimCompatible = false;
                storageMismatchKind = vd.mismatchKind;
                textureViewDimension = vd.sourceViewDim;
              } else if (vd.fit === guards.VIEW_FIT.COERCED && vd.coercedDimension) {
                storageViewDesc = copyViewDescWithOverrides(storageViewDesc, {
                  dimension: vd.coercedDimension,
                  baseArrayLayer:
                    vd.coercedBaseArrayLayer !== null ? vd.coercedBaseArrayLayer : undefined,
                  arrayLayerCount:
                    vd.coercedArrayLayerCount !== null ? vd.coercedArrayLayerCount : undefined,
                });
                textureViewDimension = vd.targetViewDim;
                if (handler.telemetry) {
                  handler.telemetry.viewDimCoercions =
                    (handler.telemetry.viewDimCoercions || 0) + 1;
                }
              } else {
                textureViewDimension = vd.targetViewDim;
              }
            } else {
              dimCompatible =
                texDimForCheck === '1d'
                  ? expectedStorageDim === '1d'
                  : texDimForCheck === '3d'
                    ? expectedStorageDim === '3d'
                    : expectedStorageDim === '2d' || expectedStorageDim === '2d-array';
              if (
                dimCompatible &&
                textureViewDimension &&
                textureViewDimension !== expectedStorageDim
              ) {
                if (texDimForCheck === '2d' && expectedStorageDim === '2d') {
                  storageViewDesc = copyViewDescWithOverrides(storageViewDesc, {
                    dimension: '2d',
                    arrayLayerCount: 1,
                  });
                  textureViewDimension = '2d';
                } else if (texDimForCheck === '2d' && expectedStorageDim === '2d-array') {
                  storageViewDesc = copyViewDescWithOverrides(storageViewDesc, {
                    dimension: '2d-array',
                  });
                  textureViewDimension = '2d-array';
                } else {
                  dimCompatible = false;
                }
              }
            }
            if (!dimCompatible) {
              if (guards && handler.telemetry) {
                guards.recordViewDimUnfixable(
                  handler.telemetry,
                  storageMismatchKind || `${textureViewDimension || texDimForCheck}->${expectedStorageDim}`
                );
              }
              countBindGroupFallback(handler, 'storage_dim_mismatch');
              const wk = `bg-storage-dim-mismatch:${layoutId}:${effectiveBinding}:${textureViewDimension}:${expectedStorageDim}`;
              if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} storageTexture dimension ${textureViewDimension} mismatches layout ${expectedStorageDim}; substituting dummy storage texture`);
              entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
              entryUsedDummy = true;
            } else {
              const resolvedView = handler._textureView(resourceId, storageViewDesc);
              if (resolvedView) {
                realResource = resolvedView;
                entryResource = resolvedView;
                if (resolvedStorage && resolvedStorage.needsLinearSiblingView) {
                  textureFormat = resolvedStorage.storageFormat;
                }
                textureViewDescUsed = storageViewDesc;
                if (expectedStorageAccess !== 'read-only' && resourceId !== 0) {
                  if (writableStorageTexIds === null) {
                    writableStorageTexIds = [resourceId];
                  } else if (!writableStorageTexIds.includes(resourceId)) {
                    writableStorageTexIds.push(resourceId);
                  }
                  if (textureTwins && typeof textureTwins.markTextureWritten === 'function') {
                    textureTwins.markTextureWritten(resourceId);
                  }
                }
              } else {
                handler._packetError = null;
                countBindGroupFallback(handler, 'storage_view_fallback');
                const isLinSib = Boolean(resolvedStorage && resolvedStorage.needsLinearSiblingView);
                const wk = isLinSib
                  ? `bg-storage-linear-view-fallback:${texFormat}:${binding}`
                  : `bg-storage-view-fallback:${layoutId}:${effectiveBinding}:${resourceId}`;
                if (shouldWarnOnce(handler, wk)) {
                  handler._recordTelemetryWarningOnce(
                    wk,
                    isLinSib
                      ? `bind group ${id}: binding ${binding} linear sibling view ${resolvedStorage.storageFormat} unavailable for ${texFormat}; substituting dummy storage texture`
                      : `bind group ${id}: binding ${effectiveBinding} storageTexture view unavailable for texture ${resourceId}; substituting dummy storage texture`
                  );
                }
                entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
                entryUsedDummy = true;
              }
            }
          }
        }
      } else if (layoutEntry && layoutEntry.texture) {
        const expectedSampleType = layoutEntry.texture.sampleType || 'float';
        const expectedDim = layoutEntry.texture.viewDimension || '2d';
        const expectedMultisampled = Boolean(layoutEntry.texture.multisampled);
        // GpuBindGroupEntry2 offset 14: the SRV's channel order (0 = identity).
        const swizzleCode = view.getUint16(o + 14, true);
        if (
          viewDesc === EMPTY_TEXTURE_VIEW_DESC &&
          swizzleCode === 0 &&
          texMeta !== null &&
          texFormat &&
          !isDepthOrStencilTextureFormat(texFormat) &&
          actualTexDim === '2d' &&
          expectedDim === '2d' &&
          baseLayers === 1 &&
          !expectedMultisampled &&
          (sampleCount === null || sampleCount <= 1) &&
          textureUsage !== null &&
          (textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) !== 0 &&
          isTextureSampleTypeCompatible(texFormat, expectedSampleType, handler.device)
        ) {
          if (ctx.sampleTypeNonIntegers !== null && isKnownNonIntegerTextureFormat(texFormat)) {
            recordScratchNonIntegerBinding(
              ctx.sampleTypeNonIntegers,
              ctx.sampleTypeNonIntPool,
              effectiveBinding,
              texFormat
            );
          }
          const resolvedView = handler._textureView(resourceId, EMPTY_TEXTURE_VIEW_DESC);
          if (resolvedView) {
            realResource = resolvedView;
            entryResource = resolvedView;
          } else {
            handler._packetError = null;
            countBindGroupFallback(handler, 'texture_view_fallback');
            const wk = `bg-texture-view-fallback:${layoutId}:${effectiveBinding}:${resourceId}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture ${resourceId} createView failed; substituting dummy texture`);
            entryResource = handler._dummyResource(layoutEntry);
            entryUsedDummy = true;
          }
        } else {
        let sampledViewDesc = viewDesc;
        let effectiveAspect = (viewDesc && viewDesc.aspect) || 'all';
        if (texFormat && isCombinedDepthStencilFormat(texFormat) && effectiveAspect === 'all') {
          effectiveAspect = expectedSampleType === 'uint' ? 'stencil-only' : 'depth-only';
          sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, { aspect: effectiveAspect });
        }
        const effectiveTexFormat = resolveEffectiveViewFormat(texFormat, effectiveAspect);
        if (effectiveTexFormat) textureFormat = effectiveTexFormat;
        if (swizzleCode !== 0 && viewSwizzle && expectedSampleType !== 'depth') {
          sampledViewDesc = viewSwizzle.applySampledViewSwizzle(
            handler, swizzleCode, sampledViewDesc, effectiveTexFormat, texObj, texMeta,
            copyViewDescWithOverrides
          );
        }
        if (
          ctx.sampleTypeNonIntegers !== null &&
          isKnownNonIntegerTextureFormat(effectiveTexFormat)
        ) {
          recordScratchNonIntegerBinding(
            ctx.sampleTypeNonIntegers,
            ctx.sampleTypeNonIntPool,
            effectiveBinding,
            effectiveTexFormat
          );
        }

        const sampleTypeIncompatible = Boolean(
          effectiveTexFormat &&
            !isTextureSampleTypeCompatible(effectiveTexFormat, expectedSampleType, handler.device)
        );
        const needsTwin = Boolean(
          sampleTypeIncompatible &&
            textureTwins &&
            (expectedSampleType === 'float' ||
              expectedSampleType === 'unfilterable-float' ||
              expectedSampleType === 'depth') &&
            !expectedMultisampled &&
            textureTwins.canCreateTwinForFormat(texFormat, effectiveTexFormat, expectedSampleType)
        );

        if (
          textureUsage !== null &&
          (textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
        ) {
          countBindGroupFallback(handler, 'texture_usage_mismatch');
          const wk = `bg-texture-usage-mismatch:${layoutId}:${effectiveBinding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture usage 0x${textureUsage.toString(16)} lacks TEXTURE_BINDING; substituting dummy texture`);
          entryResource = handler._dummyResource(layoutEntry);
          entryUsedDummy = true;
        } else if (
          textureMultisampled !== null &&
          textureMultisampled !== expectedMultisampled
        ) {
          const resolvedView = handler._textureView(resourceId, sampledViewDesc);
          if (resolvedView) {
            realResource = resolvedView;
            textureViewDescUsed = sampledViewDesc;
          } else {
            handler._packetError = null;
          }
          countBindGroupFallback(handler, 'texture_multisample_mismatch');
          const wk = `bg-texture-multisample-mismatch:${layoutId}:${effectiveBinding}:${textureMultisampled}:${expectedMultisampled}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture multisampled=${textureMultisampled} mismatches layout multisampled=${expectedMultisampled}; substituting dummy texture`);
          entryResource = handler._dummyResource(layoutEntry);
          entryUsedDummy = true;
        } else if (
          expectedSampleType === 'float' &&
          effectiveTexFormat &&
          isFloat32TextureFormat(effectiveTexFormat) &&
          !deviceHasFeature(handler.device, 'float32-filterable')
        ) {
          const resolvedView = handler._textureView(resourceId, sampledViewDesc);
          if (resolvedView) {
            realResource = resolvedView;
            textureViewDescUsed = sampledViewDesc;
          } else {
            handler._packetError = null;
          }
          handler.telemetry.unfilterableFloatFallbacks += 1;
          const wk = `bg-unfilterable-float:${effectiveTexFormat}:${binding}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} format ${effectiveTexFormat} requires unfilterable-float without float32-filterable; substituting filterable fallback`);
          entryResource = handler._dummyResource(layoutEntry);
          entryUsedDummy = true;
        } else if (sampleTypeIncompatible && !needsTwin) {
          const resolvedView = handler._textureView(resourceId, sampledViewDesc);
          if (resolvedView) {
            realResource = resolvedView;
            textureViewDescUsed = sampledViewDesc;
          } else {
            handler._packetError = null;
          }
          const actualSampleType = classifyIntegerTextureSampleType(effectiveTexFormat);
          countSampleTypeMismatchFallback(handler, expectedSampleType, actualSampleType);
          if (actualSampleType) {
            sampleTypeMismatchFormat = effectiveTexFormat;
            sampleTypeMismatchType = actualSampleType;
            if (sampleTypeDummies === null) sampleTypeDummies = [];
            sampleTypeDummies.push({
              binding: effectiveBinding,
              format: effectiveTexFormat,
              sampleType: actualSampleType,
            });
          } else if (expectedSampleType === 'uint' || expectedSampleType === 'sint') {
            if (sampleTypeReverseMismatches === null) sampleTypeReverseMismatches = [];
            sampleTypeReverseMismatches.push({
              binding: effectiveBinding,
              format: effectiveTexFormat,
              expectedSampleType,
            });
          }
          const wk = `bg-sample-type-mismatch:${layoutId}:${effectiveBinding}:${effectiveTexFormat}:${expectedSampleType}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} format ${effectiveTexFormat} incompatible with layout sampleType ${expectedSampleType}; substituting dummy texture`);
          entryResource = handler._dummyResource(layoutEntry);
          entryUsedDummy = true;
        } else {
          const texDimForCheck = actualTexDim || '2d';
          const guards = getLayoutGuards();
          let dimCompatible = true;
          let sampledMismatchKind = null;
          if (guards) {
            const isCube = expectedDim === 'cube' || expectedDim === 'cube-array';
            const p = _scratchViewDimParams;
            p.textureDimension = texDimForCheck;
            p.depthOrArrayLayers = baseLayers;
            p.width = isCube ? resolveTexExtent(texMeta, texObj, false) : null;
            p.height = isCube ? resolveTexExtent(texMeta, texObj, true) : null;
            p.viewDimension =
              sampledViewDesc && sampledViewDesc.dimension !== undefined
                ? sampledViewDesc.dimension
                : null;
            p.baseArrayLayer =
              sampledViewDesc && typeof sampledViewDesc.baseArrayLayer === 'number'
                ? sampledViewDesc.baseArrayLayer
                : 0;
            p.arrayLayerCount =
              sampledViewDesc && typeof sampledViewDesc.arrayLayerCount === 'number'
                ? sampledViewDesc.arrayLayerCount
                : 0;
            p.entryViewDimension = expectedDim;
            p.isStorageTexture = false;
            p.multisampled = expectedMultisampled;
            const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
            if (vd.useDummy) {
              dimCompatible = false;
              sampledMismatchKind = vd.mismatchKind;
              textureViewDimension = vd.sourceViewDim;
            } else if (vd.fit === guards.VIEW_FIT.COERCED && vd.coercedDimension) {
              sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, {
                dimension: vd.coercedDimension,
                baseArrayLayer:
                  vd.coercedBaseArrayLayer !== null ? vd.coercedBaseArrayLayer : undefined,
                arrayLayerCount:
                  vd.coercedArrayLayerCount !== null ? vd.coercedArrayLayerCount : undefined,
              });
              textureViewDimension = vd.targetViewDim;
              if (handler.telemetry) {
                handler.telemetry.viewDimCoercions =
                  (handler.telemetry.viewDimCoercions || 0) + 1;
              }
            } else {
              textureViewDimension = vd.targetViewDim;
            }
          } else {
            dimCompatible =
              texDimForCheck === '1d'
                ? expectedDim === '1d'
                : texDimForCheck === '3d'
                  ? expectedDim === '3d'
                  : expectedDim === '2d' ||
                    expectedDim === '2d-array' ||
                    expectedDim === 'cube' ||
                    expectedDim === 'cube-array';
            if (dimCompatible && textureViewDimension && textureViewDimension !== expectedDim) {
              if (texDimForCheck === '2d' && !expectedMultisampled) {
                if (expectedDim === '2d' && textureViewDimension === '2d-array') {
                  sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, {
                    dimension: '2d',
                    arrayLayerCount: 1,
                  });
                  textureViewDimension = '2d';
                } else if (expectedDim === '2d-array' && textureViewDimension === '2d') {
                  sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, {
                    dimension: '2d-array',
                  });
                  textureViewDimension = '2d-array';
                } else if (expectedDim === 'cube' && baseLayers >= 6) {
                  sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, {
                    dimension: 'cube',
                    baseArrayLayer: 0,
                    arrayLayerCount: 6,
                  });
                  textureViewDimension = 'cube';
                } else if (expectedDim === 'cube-array' && baseLayers >= 6) {
                  const cubeLayers = Math.floor(baseLayers / 6) * 6;
                  sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, {
                    dimension: 'cube-array',
                    baseArrayLayer: 0,
                    arrayLayerCount: cubeLayers,
                  });
                  textureViewDimension = 'cube-array';
                } else {
                  dimCompatible = false;
                }
              } else {
                dimCompatible = false;
              }
            }
            if (dimCompatible && (expectedDim === 'cube' || expectedDim === 'cube-array')) {
              const texWidth = resolveTexExtent(texMeta, texObj, false);
              const texHeight = resolveTexExtent(texMeta, texObj, true);
              const viewBaseLayer =
                sampledViewDesc && typeof sampledViewDesc.baseArrayLayer === 'number'
                  ? sampledViewDesc.baseArrayLayer
                  : 0;
              const availLayers = Math.max(0, baseLayers - viewBaseLayer);
              const viewLayerCount =
                sampledViewDesc &&
                typeof sampledViewDesc.arrayLayerCount === 'number' &&
                sampledViewDesc.arrayLayerCount > 0
                  ? sampledViewDesc.arrayLayerCount
                  : availLayers;
              if (
                baseLayers < 6 ||
                (texWidth !== null && texHeight !== null && texWidth !== texHeight) ||
                (expectedDim === 'cube' && viewLayerCount !== 6) ||
                (expectedDim === 'cube-array' && (viewLayerCount < 6 || viewLayerCount % 6 !== 0))
              ) {
                dimCompatible = false;
              }
            }
          }
          if (!dimCompatible) {
            if (guards && handler.telemetry) {
              guards.recordViewDimUnfixable(
                handler.telemetry,
                sampledMismatchKind || `${textureViewDimension || texDimForCheck}->${expectedDim}`
              );
            }
            countBindGroupFallback(handler, 'texture_dim_mismatch');
            const wk = `bg-texture-dim-mismatch:${layoutId}:${effectiveBinding}:${textureViewDimension}:${expectedDim}`;
            if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture viewDimension ${textureViewDimension} (layers=${baseLayers}) incompatible with layout ${expectedDim}; substituting dummy texture`);
            entryResource = handler._dummyResource(layoutEntry);
            entryUsedDummy = true;
          } else if (needsTwin) {
            const rawTwin = textureTwins.getOrCreateTwinView(
              resourceId,
              texObj,
              texMeta,
              sampledViewDesc,
              expectedSampleType
            );
            const unwrappedTwin = unwrapTwinView(rawTwin);
            const twinView =
              unwrappedTwin &&
              unwrappedTwin.destroyed !== true &&
              isTwinCompatibleWithExpectedSampleType(
                rawTwin,
                expectedSampleType,
                handler.device,
                expectedSampleType,
                null
              )
                ? unwrappedTwin
                : null;
            if (twinView) {
              realResource = twinView;
              entryResource = twinView;
              textureViewDescUsed = sampledViewDesc;
              entryUsedTwin = true;
              twinSampleType = resolveTwinSampleType(
                rawTwin,
                handler.device,
                expectedSampleType,
                null
              );
              twinFormat = resolveTwinFormat(rawTwin, null);
              const actualSampleType = classifyIntegerTextureSampleType(effectiveTexFormat);
              if (actualSampleType) {
                if (sampleTypeDummies === null) sampleTypeDummies = [];
                sampleTypeDummies.push({
                  binding: effectiveBinding,
                  format: effectiveTexFormat,
                  sampleType: actualSampleType,
                });
              }
            } else {
              const resolvedView = handler._textureView(resourceId, sampledViewDesc);
              if (resolvedView) {
                realResource = resolvedView;
                textureViewDescUsed = sampledViewDesc;
              } else {
                handler._packetError = null;
              }
              const actualSampleType = classifyIntegerTextureSampleType(effectiveTexFormat);
              countSampleTypeMismatchFallback(handler, expectedSampleType, actualSampleType);
              if (actualSampleType) {
                sampleTypeMismatchFormat = effectiveTexFormat;
                sampleTypeMismatchType = actualSampleType;
                if (sampleTypeDummies === null) sampleTypeDummies = [];
                sampleTypeDummies.push({
                  binding: effectiveBinding,
                  format: effectiveTexFormat,
                  sampleType: actualSampleType,
                });
              }
              const wk = `bg-sample-type-mismatch:${layoutId}:${effectiveBinding}:${effectiveTexFormat}:${expectedSampleType}`;
              if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} format ${effectiveTexFormat} incompatible with layout sampleType ${expectedSampleType}; substituting dummy texture`);
              entryResource = handler._dummyResource(layoutEntry);
              entryUsedDummy = true;
            }
          } else {
            const resolvedView = handler._textureView(resourceId, sampledViewDesc);
            if (resolvedView) {
              realResource = resolvedView;
              entryResource = resolvedView;
              textureViewDescUsed = sampledViewDesc;
            } else {
              handler._packetError = null;
              countBindGroupFallback(handler, 'texture_view_fallback');
              const wk = `bg-texture-view-fallback:${layoutId}:${effectiveBinding}:${resourceId}`;
              if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} texture ${resourceId} createView failed; substituting dummy texture`);
              entryResource = handler._dummyResource(layoutEntry);
              entryUsedDummy = true;
            }
          }
        }
        }
      } else {
        const resolvedView = handler._textureView(resourceId, viewDesc);
        if (resolvedView) {
          realResource = resolvedView;
          entryResource = resolvedView;
        }
      }
    }
    ctx.writableStorageTexIds = writableStorageTexIds;
    ctx.sampleTypeDummies = sampleTypeDummies;
    ctx.sampleTypeReverseMismatches = sampleTypeReverseMismatches;
    out.realResource = realResource;
    out.entryResource = entryResource;
    out.entryUsedDummy = entryUsedDummy;
    out.entryUsedTwin = entryUsedTwin;
    out.twinSampleType = twinSampleType;
    out.twinFormat = twinFormat;
    out.resolvedTextureObj = resolvedTextureObj;
    out.textureUsage = textureUsage;
    out.textureFormat = textureFormat;
    out.textureViewDimension = textureViewDimension;
    out.textureDimensionKnown = textureDimensionKnown;
    out.textureLayersKnown = textureLayersKnown;
    out.textureMultisampled = textureMultisampled;
    out.textureViewDescUsed = textureViewDescUsed;
    out.sampleTypeMismatchFormat = sampleTypeMismatchFormat;
    out.sampleTypeMismatchType = sampleTypeMismatchType;
  }

  function resolveSamplerBindGroupEntry(ctx, out) {
    const handler = ctx.handler;
    const id = ctx.id;
    const layoutId = ctx.layoutId;
    const binding = ctx.binding;
    const effectiveBinding = ctx.effectiveBinding;
    const resourceId = ctx.resourceId;
    const layoutEntry = ctx.layoutEntry;
    const layoutExpectsSampler = ctx.layoutExpectsSampler;
    const kindMismatch = ctx.kindMismatch;
    let realResource = null;
    let entryResource = null;
    let entryUsedDummy = false;
    let samplerComparison = null;
    const sampler = handler.processor.samplers.get(resourceId) || null;
    const samplerLive = Boolean(sampler && sampler.destroyed !== true);
    if (samplerLive) {
      realResource = sampler;
      const sMeta = handler.samplerMeta.get(resourceId) || null;
      let samplerFiltering = null;
      if (sMeta) {
        samplerComparison = sMeta.comparison;
        samplerFiltering = sMeta.filtering;
      } else if (sampler.desc) {
        samplerComparison = sampler.desc.compare !== undefined;
        samplerFiltering = isSamplerFilteringDesc(sampler.desc);
      }
      if (kindMismatch) {
        handler.telemetry.bindGroupKindMismatches += 1;
        const wk = `bg-kind-mismatch:${layoutId}:${binding}:sampler`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${binding} sampler resource mismatches layout entry; substituting dummy resource`);
        entryResource = handler._fallbackResourceForLayoutEntry(layoutEntry, false);
        entryUsedDummy = true;
      } else if (layoutExpectsSampler) {
        const expectedSamplerType = layoutEntry.sampler.type || 'filtering';
        const comparisonMismatch =
          (expectedSamplerType === 'comparison' && samplerComparison === false) ||
          (expectedSamplerType !== 'comparison' && samplerComparison === true);
        const filteringMismatch =
          expectedSamplerType === 'non-filtering' && samplerFiltering === true;
        if (comparisonMismatch || filteringMismatch) {
          countBindGroupFallback(handler, 'sampler_type_mismatch');
          const wk = `bg-sampler-type-mismatch:${layoutId}:${effectiveBinding}:${expectedSamplerType}`;
          if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} incompatible with layout type ${expectedSamplerType}; substituting default sampler`);
          entryResource = handler._fallbackResourceForLayoutEntry(layoutEntry);
          entryUsedDummy = true;
        } else {
          entryResource = sampler;
        }
      } else {
        entryResource = sampler;
      }
    } else if (layoutEntry) {
      handler.telemetry.missingResourceFallbacks += 1;
      if (!kindMismatch) {
        const samplerKind =
          (layoutEntry.sampler && layoutEntry.sampler.type) || 'filtering';
        const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
        if (fallbackSampler) {
          entryResource = fallbackSampler;
          samplerComparison = samplerKind === 'comparison';
          handler.telemetry.fallbackSamplersBound += 1;
        } else {
          entryResource = handler._dummyResource(layoutEntry);
          samplerComparison = samplerKind === 'comparison';
        }
        const wk = `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; bound default ${samplerKind} sampler`);
      } else {
        entryResource = handler._dummyResource(layoutEntry);
        const wk = `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; substituting dummy resource`);
      }
      entryUsedDummy = true;
    } else if (!kindMismatch) {
      const fallbackSampler = handler._resolveDefaultSamplerFromCache('filtering');
      if (fallbackSampler) {
        entryResource = fallbackSampler;
        entryUsedDummy = true;
        samplerComparison = false;
        handler.telemetry.fallbackSamplersBound += 1;
        handler.telemetry.missingResourceFallbacks += 1;
        const wk = `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`;
        if (shouldWarnOnce(handler, wk)) handler._recordTelemetryWarningOnce(wk, `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; bound default filtering sampler`);
      }
    }
    out.realResource = realResource;
    out.entryResource = entryResource;
    out.entryUsedDummy = entryUsedDummy;
    out.samplerComparison = samplerComparison;
  }

  function resolveCreateBindGroupEntry(ctx, out) {
    resetBindGroupEntryOut(out);
    if (ctx.resourceId === 0) {
      resolveNullBindGroupEntry(ctx, out);
    } else if (ctx.type === BIND_RESOURCE_TYPE.BUFFER) {
      resolveBufferBindGroupEntry(ctx, out);
    } else if (ctx.type === BIND_RESOURCE_TYPE.TEXTURE_VIEW) {
      resolveTextureViewBindGroupEntry(ctx, out);
    } else if (ctx.type === BIND_RESOURCE_TYPE.SAMPLER) {
      resolveSamplerBindGroupEntry(ctx, out);
    }
    return out;
  }

  const exportedApi = Object.freeze({
    resolveSampleTypeHints,
    isKnownNonIntegerTextureFormat,
    recordScratchNonIntegerBinding,
    flushSampleTypeHintsForLayout,
    countSampleTypeMismatchFallback,
    createBindGroupEntryCtxScratch,
    createBindGroupEntryOutScratch,
    resetBindGroupEntryOut,
    clearBindGroupEntryScratch,
    resolveNullBindGroupEntry,
    resolveBufferBindGroupEntry,
    resolveTextureViewBindGroupEntry,
    resolveSamplerBindGroupEntry,
    resolveCreateBindGroupEntry,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupV2EntryResolver = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupV2EntryResolver = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
