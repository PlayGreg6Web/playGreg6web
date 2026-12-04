// Auto-layout graphics & compute bind-group remapping, descriptor resolution,
// and alias descriptor construction split out of web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupAutoRemap)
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
      'bind_group_auto_remap.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const passCodec = resolveSiblingModule(
    'PlayGta6RenderPassPacketCodec',
    './render_pass_packet_codec.js'
  );
  if (!passCodec) {
    throw new Error(
      'bind_group_auto_remap.js requires render_pass_packet_codec.js (globalThis.PlayGta6RenderPassPacketCodec)'
    );
  }

  const wgslParser = resolveSiblingModule(
    'PlayGta6WgslBindingParser',
    './wgsl_binding_parser.js'
  );
  if (!wgslParser) {
    throw new Error(
      'bind_group_auto_remap.js requires wgsl_binding_parser.js (globalThis.PlayGta6WgslBindingParser)'
    );
  }

  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  if (!fallbackRes) {
    throw new Error(
      'bind_group_auto_remap.js requires bind_group_fallback_resources.js (globalThis.PlayGta6BindGroupFallbackResources)'
    );
  }

  const layoutCodec = resolveSiblingModule(
    'PlayGta6BindGroupLayoutCodec',
    './bind_group_layout_codec.js'
  );
  if (!layoutCodec) {
    throw new Error(
      'bind_group_auto_remap.js requires bind_group_layout_codec.js (globalThis.PlayGta6BindGroupLayoutCodec)'
    );
  }

  const remapPicker = resolveSiblingModule(
    'PlayGta6BindGroupRemapPicker',
    './bind_group_remap_picker.js'
  );
  if (!remapPicker) {
    throw new Error(
      'bind_group_auto_remap.js requires bind_group_remap_picker.js (globalThis.PlayGta6BindGroupRemapPicker)'
    );
  }

  const {
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_TEXTURE_VIEW_DESC,
    isTextureSampleTypeCompatible,
  } = enums;

  const { normalizeDynamicOffsets } = passCodec;

  const { synthLayoutEntryForWgslBinding } = wgslParser;

  const {
    OVER_LIMIT_REMAP_SENTINEL,
    getLayoutGuards,
    BindGroupEntryPoolCtor,
    gpuObjectId,
    isTwinCompatibleWithExpectedSampleType,
    countBindGroupFallback,
  } = fallbackRes;

  const {
    linkRemappedBgResourceDeps,
    isRemappedBgLive,
    evictStaleRemappedBgKey,
    getOrCreatePresentXPlaneBindGroup,
  } = layoutCodec;

  const {
    resolvePipelineMetaRecord,
    mergeMetaMinSizesIntoBindings,
    resolvePipelineWgslBindingsForGroup,
    synthesizeWgslBindingsFromAutoBgl,
    refineBindingsAgainstAutoBgl,
    recordRemapDepResourceId,
    recordRemapBoundExtraObject,
    remapPickResourceForBinding,
    collectRemapSampleTypeDummies,
  } = remapPicker;

  const _COMPUTE_STAGE_LIMIT_OPTS = Object.freeze({ defaultVisibility: 0x4 });
  const _RENDER_STAGE_LIMIT_OPTS = Object.freeze({ defaultVisibility: 0x3 });
  const _scratchLimitCheck = {
    ok: true,
    stage: null,
    category: null,
    count: 0,
    limit: 0,
    reason: null,
  };

  // ---- Auto-layout bind group remapping ----

  function resolveBindGroupDescriptor(handler, bindGroupId) {
    if (!bindGroupId) return null;
    const desc = handler.bindGroupDescriptors.get(bindGroupId);
    if (desc) return desc;
    const v1Meta =
      handler.processor &&
      handler.processor._bindGroupMeta &&
      typeof handler.processor._bindGroupMeta.get === 'function'
        ? handler.processor._bindGroupMeta.get(bindGroupId)
        : null;
    if (!v1Meta || !Array.isArray(v1Meta.entries)) return null;
    const resources = [];
    let hasWritableBuffer = false;
    let hasWritableTexture = false;
    let hasReadOnlyBuffer = false;
    let hasSampledTexture = false;
    for (let i = 0; i < v1Meta.entries.length; i += 1) {
      const e = v1Meta.entries[i];
      if (!e || !e.resource) continue;
      if (e.resource.buffer) {
        const buf = e.resource.buffer;
        let bufferUsage = null;
        if (typeof buf.usage === 'number') {
          bufferUsage = buf.usage;
        } else if (buf.desc && typeof buf.desc.usage === 'number') {
          bufferUsage = buf.desc.usage;
        }
        let bufferSize = null;
        if (typeof buf.size === 'number' && Number.isFinite(buf.size) && buf.size >= 0) {
          bufferSize = buf.size;
        } else if (buf.desc && typeof buf.desc.size === 'number' && Number.isFinite(buf.desc.size) && buf.desc.size >= 0) {
          bufferSize = buf.desc.size;
        }
        const kind =
          bufferUsage !== null &&
          (bufferUsage & GPU_BUFFER_USAGE_STORAGE) !== 0 &&
          (bufferUsage & GPU_BUFFER_USAGE_UNIFORM) === 0
            ? 'storage'
            : 'uniform';
        const isWritableBuffer = kind === 'storage';
        const isReadOnlyBuffer = !isWritableBuffer;
        if (isWritableBuffer) hasWritableBuffer = true;
        if (isReadOnlyBuffer) hasReadOnlyBuffer = true;
        const off = typeof e.resource.offset === 'number' ? e.resource.offset : 0;
        const sz =
          typeof e.resource.size === 'number'
            ? e.resource.size
            : bufferSize !== null
              ? Math.max(0, bufferSize - off)
              : undefined;
        resources.push({
          binding: e.binding,
          kind,
          resource: e.resource,
          boundResource: e.resource,
          buffer: buf,
          bufferObj: buf,
          offset: off,
          size: sz,
          bufferUsage,
          bufferSize,
          isWritableBuffer,
          isReadOnlyBuffer,
          isWritableTexture: false,
          isSampledTexture: false,
          layout: v1Meta.layout || null,
          isDummy: false,
        });
      } else if (
        e.resource.kind === 'GPUSampler' ||
        (e.resource.desc && ('magFilter' in e.resource.desc || 'compare' in e.resource.desc))
      ) {
        resources.push({
          binding: e.binding,
          kind: 'sampler',
          resource: e.resource,
          boundResource: e.resource,
          comparison: Boolean(e.resource.desc && e.resource.desc.compare),
          isWritableBuffer: false,
          isReadOnlyBuffer: false,
          isWritableTexture: false,
          isSampledTexture: false,
          layout: v1Meta.layout || null,
          isDummy: false,
        });
      } else {
        const texObj = e.resource.texture || null;
        hasSampledTexture = true;
        resources.push({
          binding: e.binding,
          kind: 'texture',
          resource: e.resource,
          boundResource: e.resource,
          texture: texObj,
          textureObj: texObj,
          textureId: 0,
          viewDesc: e.resource.viewDesc || EMPTY_TEXTURE_VIEW_DESC,
          textureMeta: null,
          isWritableBuffer: false,
          isReadOnlyBuffer: false,
          isWritableTexture: false,
          isSampledTexture: true,
          layout: v1Meta.layout || null,
          isDummy: false,
        });
      }
    }
    return {
      id: bindGroupId,
      layoutId: v1Meta.layoutId || 0,
      layout: v1Meta.layout || null,
      resources,
      entries: resources,
      hasWritableBuffer,
      hasWritableTexture,
      hasReadOnlyBuffer,
      hasSampledTexture,
    };
  }

  // `dynamicOffsets` are the setBindGroup(0, ..., dynamicOffsets) values (root-constant ring
  // offsets). layout:'auto' bind group layouts never have hasDynamicOffset, so each offset is folded
  // into the static offset of the buffer entry whose dynamicOffsetIndex it belongs to.
  function getOrCreateRemappedBindGroup(
    handler,
    isCompute,
    pipelineId,
    pipeline,
    wgslBindings,
    bindGroupId,
    bindGroupDesc,
    dynamicOffsets,
    out = null
  ) {
    if (!pipeline || typeof pipeline.getBindGroupLayout !== 'function') {
      if (out) {
        out.status = 'unsupported';
        out.bindGroup = null;
        return out;
      }
      return { status: 'unsupported', bindGroup: null };
    }
    const passedWgslBindings = Array.isArray(wgslBindings) ? wgslBindings : null;
    let filteredToEmpty = false;
    let pipelineMeta = null;
    if (pipelineId > 0) {
      pipelineMeta = resolvePipelineMetaRecord(handler, isCompute, pipelineId);
      if (pipelineMeta) {
        const refinedGroup0 = resolvePipelineWgslBindingsForGroup(handler, isCompute, pipelineId, 0);
        if (pipelineMeta._wgslBindingsFromSource === true && Array.isArray(refinedGroup0)) {
          wgslBindings =
            passedWgslBindings && passedWgslBindings.length > 0 && refinedGroup0.length > 0
              ? mergeMetaMinSizesIntoBindings(refinedGroup0, passedWgslBindings)
              : refinedGroup0;
          if (
            wgslBindings.length === 0 &&
            ((passedWgslBindings && passedWgslBindings.length > 0) ||
              (pipelineMeta._wgslHadDeadDeclsByGroup &&
                pipelineMeta._wgslHadDeadDeclsByGroup.has(0)))
          ) {
            filteredToEmpty = true;
          }
        }
      }
    }
    const effectiveBgId = bindGroupId || 0;
    if (!Array.isArray(wgslBindings) || wgslBindings.length === 0) {
      const hasHigherGroups = Boolean(
        pipelineMeta &&
          typeof pipelineMeta._wgslMaxReachableGroup === 'number' &&
          pipelineMeta._wgslMaxReachableGroup > 0
      );
      const shouldTryEmptyBg =
        filteredToEmpty || effectiveBgId > 0 || Boolean(bindGroupDesc) || hasHigherGroups;
      if (!shouldTryEmptyBg) {
        if (out) {
          out.status = 'empty';
          out.bindGroup = null;
          return out;
        }
        return { status: 'empty', bindGroup: null };
      }
      wgslBindings = EMPTY_DYNAMIC_OFFSETS;
    }

    const available =
      bindGroupDesc && Array.isArray(bindGroupDesc.resources)
        ? bindGroupDesc.resources
        : EMPTY_DYNAMIC_OFFSETS;

    // W186/W373: fast path for 2-binding PresentX plane blits (texture_2d<f32> + sampler) on
    // layout:'auto' render pipelines without allocating .find() closures.
    if (!isCompute && wgslBindings.length === 2) {
      let texBinding = null;
      let smpBinding = null;
      for (let i = 0; i < 2; i += 1) {
        const b = wgslBindings[i];
        if (!b) continue;
        if (
          !texBinding &&
          b.kind === 'texture' &&
          !b.multisampled &&
          (b.viewDimension || '2d') === '2d' &&
          (!b.sampleType || b.sampleType === 'float')
        ) {
          texBinding = b;
        } else if (!smpBinding && b.kind === 'sampler') {
          smpBinding = b;
        }
      }
      if (texBinding && smpBinding) {
        let texRes = null;
        let smpRes = null;
        for (let i = 0; i < available.length; i += 1) {
          const r = available[i];
          if (!r || r.isDummy) continue;
          if (
            !texRes &&
            r.kind === 'texture' &&
            Number.isInteger(r.planeTextureId) &&
            r.planeTextureId > 0 &&
            !r.multisampled &&
            (!r.viewDimension || r.viewDimension === '2d') &&
            (!r.textureFormat ||
              isTextureSampleTypeCompatible(r.textureFormat, 'float', handler.device)) &&
            (!r.isTwinView ||
              r.textureFormat ||
              isTwinCompatibleWithExpectedSampleType(
                r.resource,
                'float',
                handler.device,
                r.twinSampleType || null,
                r.twinFormat || null
              ))
          ) {
            texRes = r;
          } else if (!smpRes && r.kind === 'sampler' && r.resource) {
            smpRes = r;
          }
        }
        if (texRes) {
          const pxParams = handler._scratchPresentXParams;
          pxParams.planeTextureId = texRes.planeTextureId;
          pxParams.viewDesc = texRes.viewDesc || null;
          pxParams.viewFormat = texRes.textureFormat || null;
          pxParams.sampler = smpRes ? smpRes.resource : null;
          pxParams.samplerId = smpRes && Number.isInteger(smpRes.samplerId) ? smpRes.samplerId : 0;
          pxParams.samplerKind = smpBinding.comparison ? 'comparison' : 'filtering';
          pxParams.pipeline = pipeline;
          pxParams.pipelineId = pipelineId;
          pxParams.textureBinding = texBinding.binding;
          pxParams.samplerBinding = smpBinding.binding;
          const cachedPx = handler.getOrCreatePresentXPlaneBindGroup(
            pxParams,
            handler._scratchPresentXResult
          );
          pxParams.viewDesc = null;
          pxParams.sampler = null;
          pxParams.pipeline = null;
          if (cachedPx && cachedPx.bindGroup) {
            const pxBg = cachedPx.bindGroup;
            cachedPx.view = null;
            cachedPx.bindGroup = null;
            if (out) {
              out.status = 'ok';
              out.bindGroup = pxBg;
              return out;
            }
            return { status: 'ok', bindGroup: pxBg };
          }
        }
      }
    }

    // W373: Zero-alloc cache-hit fast path: compute dynKey without normalizing into a fresh array,
    // without allocating `parts`, and without defining per-call closures before checking the cache.
    const hasRawOffsets =
      dynamicOffsets !== null &&
      dynamicOffsets !== undefined &&
      (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets)) &&
      dynamicOffsets.length > 0;
    let dynKey = '';
    let hasAnyNonZeroDyn = false;
    if (hasRawOffsets) {
      const dynLen = dynamicOffsets.length;
      for (let i = 0; i < dynLen; i += 1) {
        const v = Number(dynamicOffsets[i]);
        if (Number.isFinite(v) && v > 0) {
          hasAnyNonZeroDyn = true;
          break;
        }
      }
      if (hasAnyNonZeroDyn) {
        // Only offsets that land on a real dynamic-offset buffer entry split the cache; all-zero
        // offsets share the plain '<c|r>:<pipeId>:<bgId>' key.
        let anyMatchedNonZero = false;
        let keyStr = '';
        for (let i = 0; i < available.length; i += 1) {
          const r = available[i];
          if (!r || !r.hasDynamicOffset || r.isDummy) continue;
          let v = 0;
          const dIdx = r.dynamicOffsetIndex;
          if (Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynLen) {
            const rawV = Number(dynamicOffsets[dIdx]);
            v = Number.isFinite(rawV) && rawV > 0 ? Math.floor(rawV) >>> 0 : 0;
          }
          if (v > 0) anyMatchedNonZero = true;
          keyStr = keyStr.length > 0 ? `${keyStr},${r.binding}=${v}` : `${r.binding}=${v}`;
        }
        if (anyMatchedNonZero) dynKey = keyStr;
      }
    }

    const isLiveDesc =
      effectiveBgId === 0 ||
      (bindGroupDesc && handler.bindGroupDescriptors.get(effectiveBgId) === bindGroupDesc);
    const basePipelineObj =
      !isCompute && handler.processor && handler.processor.pipelines
        ? handler.processor.pipelines.get(pipelineId) || null
        : null;
    const isVariantPipeline = Boolean(
      !isCompute && basePipelineObj && pipeline && pipeline !== basePipelineObj
    );

    // #2419: Zero-string-alloc 2-level integer Map<pipelineId, Map<bindGroupId, entry>> hit path
    // for zero-dynamic-offset auto-layout bind groups (base pipeline only).
    if (isLiveDesc && !isVariantPipeline && dynKey.length === 0 && handler._remapFastIndex) {
      const fastHit = handler._remapFastIndex.get(Boolean(isCompute), pipelineId, effectiveBgId);
      if (fastHit !== undefined) {
        const cached = fastHit.value;
        const storedKey = fastHit.cacheKey;
        const deps = handler._remappedBgDepsByKey
          ? handler._remappedBgDepsByKey.get(storedKey) || null
          : null;
        if (handler.remappedBindGroups.has(storedKey) && isRemappedBgLive(handler, cached, deps)) {
          if (handler._lastRemappedBgKey !== storedKey) {
            handler.remappedBindGroups.delete(storedKey);
            handler.remappedBindGroups.set(storedKey, cached);
            handler._lastRemappedBgKey = storedKey;
          }
          if (cached === OVER_LIMIT_REMAP_SENTINEL) {
            if (handler.telemetry) {
              handler.telemetry.remapOverLimitSkips =
                (handler.telemetry.remapOverLimitSkips || 0) + 1;
            }
            if (out) {
              out.status = 'over_limit';
              out.bindGroup = null;
              return out;
            }
            return { status: 'over_limit', bindGroup: null };
          }
          if (out) {
            out.status = cached ? 'ok' : 'empty';
            out.bindGroup = cached || null;
            return out;
          }
          return cached ? { status: 'ok', bindGroup: cached } : { status: 'empty', bindGroup: null };
        }
        // Stale or evicted fast-index entry (backing resource destroyed/recreated or cache trimmed).
        evictStaleRemappedBgKey(handler, storedKey);
      }
    }

    const pipelineKey = `${isCompute ? 'c' : 'r'}:${pipelineId}`;
    const variantSuffix = isVariantPipeline ? `:pv${gpuObjectId(pipeline)}` : '';
    const cacheKey =
      dynKey.length > 0
        ? `${pipelineKey}${variantSuffix}:${effectiveBgId}@${dynKey}`
        : `${pipelineKey}${variantSuffix}:${effectiveBgId}`;
    if (isLiveDesc && handler.remappedBindGroups.has(cacheKey)) {
      const cached = handler.remappedBindGroups.get(cacheKey);
      const deps = handler._remappedBgDepsByKey
        ? handler._remappedBgDepsByKey.get(cacheKey) || null
        : null;
      if (isRemappedBgLive(handler, cached, deps)) {
        handler._cacheRemappedBindGroup(cacheKey, cached, pipelineKey, effectiveBgId);
        if (cached === OVER_LIMIT_REMAP_SENTINEL) {
          if (handler.telemetry) {
            handler.telemetry.remapOverLimitSkips =
              (handler.telemetry.remapOverLimitSkips || 0) + 1;
          }
          if (out) {
            out.status = 'over_limit';
            out.bindGroup = null;
            return out;
          }
          return { status: 'over_limit', bindGroup: null };
        }
        if (out) {
          out.status = cached ? 'ok' : 'empty';
          out.bindGroup = cached || null;
          return out;
        }
        return cached ? { status: 'ok', bindGroup: cached } : { status: 'empty', bindGroup: null };
      }
      evictStaleRemappedBgKey(handler, cacheKey);
    }

    // #2331 parity: check reflected/WGSL group 0 bindings against device per-stage limits
    // before touching pipeline.getBindGroupLayout(0) or device.createBindGroup(...).
    const guards = getLayoutGuards();
    if (guards) {
      const limitCheck = guards.checkPerStageBindingLimits(
        wgslBindings,
        handler.device,
        isCompute ? _COMPUTE_STAGE_LIMIT_OPTS : _RENDER_STAGE_LIMIT_OPTS,
        _scratchLimitCheck
      );
      if (!limitCheck.ok) {
        const warnKey = `remap-over-limit:${pipelineKey}:${limitCheck.stage}:${limitCheck.category}`;
        const isFirstForPipeline =
          !handler._seenWarningKeys || !handler._seenWarningKeys.has(warnKey);
        if (handler.telemetry) {
          handler.telemetry.remapOverLimitSkips =
            (handler.telemetry.remapOverLimitSkips || 0) + 1;
          if (isFirstForPipeline) {
            handler.telemetry.remapLayoutsOverLimits =
              (handler.telemetry.remapLayoutsOverLimits || 0) + 1;
          }
        }
        handler._recordTelemetryWarningOnce(
          warnKey,
          `auto-layout remap (${pipelineKey}): reflected group 0 exceeds device per-stage limit (${limitCheck.reason}); skipping bind group creation`
        );
        if (isLiveDesc) {
          handler._cacheRemappedBindGroup(
            cacheKey,
            OVER_LIMIT_REMAP_SENTINEL,
            pipelineKey,
            effectiveBgId
          );
        }
        if (out) {
          out.status = 'over_limit';
          out.bindGroup = null;
          return out;
        }
        return { status: 'over_limit', bindGroup: null };
      }
    }

    let autoBgl;
    try {
      autoBgl = pipeline.getBindGroupLayout(0);
    } catch (_) {
      if (isLiveDesc) handler._cacheRemappedBindGroup(cacheKey, null, pipelineKey, effectiveBgId);
      if (out) {
        out.status = 'empty';
        out.bindGroup = null;
        return out;
      }
      return { status: 'empty', bindGroup: null };
    }
    if (!autoBgl) {
      if (isLiveDesc) handler._cacheRemappedBindGroup(cacheKey, null, pipelineKey, effectiveBgId);
      if (out) {
        out.status = 'empty';
        out.bindGroup = null;
        return out;
      }
      return { status: 'empty', bindGroup: null };
    }

    wgslBindings = refineBindingsAgainstAutoBgl(wgslBindings, autoBgl);
    if (!Array.isArray(wgslBindings) || wgslBindings.length === 0) {
      const emptyRemapped = createEmptyAutoBindGroup(handler, autoBgl, effectiveBgId);
      if (isLiveDesc) {
        handler._cacheRemappedBindGroup(cacheKey, emptyRemapped, pipelineKey, effectiveBgId);
      }
      if (out) {
        out.status = emptyRemapped ? 'ok' : 'empty';
        out.bindGroup = emptyRemapped || null;
        return out;
      }
      return emptyRemapped
        ? { status: 'ok', bindGroup: emptyRemapped }
        : { status: 'empty', bindGroup: null };
    }

    const dynOffsets = hasAnyNonZeroDyn
      ? normalizeDynamicOffsets(dynamicOffsets)
      : EMPTY_DYNAMIC_OFFSETS;
    const usedIndices = handler._scratchRemapUsedIndices;
    usedIndices.clear();

    handler._remapLastUsedDummy = false;
    handler._remapLastUsedZeroPad = false;
    handler._remapDummyFloatTexBindings = null;
    const remapDeps = {
      device: handler.device || null,
      deviceGen:
        typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0,
      layout: autoBgl,
      resourceIds: null,
      texIds: null,
      texObjs: null,
      bufIds: null,
      bufObjs: null,
      smpIds: null,
      smpObjs: null,
      extraObjs: null,
    };
    const prevActiveRemapDeps = handler._activeRemapDeps;
    handler._activeRemapDeps = remapDeps;
    const entryPool =
      handler._remapEntryPool ||
      (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
    let pooledBatch = null;
    let entries;
    let createDesc;
    let pickedOk = false;
    let remapSampleTypeDummies = null;
    try {
      if (entryPool) {
        pooledBatch = entryPool.acquire(wgslBindings.length);
        entries = pooledBatch.entries;
        createDesc = pooledBatch.desc;
        createDesc.layout = autoBgl;
        for (let i = 0; i < wgslBindings.length; i += 1) {
          const b = wgslBindings[i];
          const slot = entries[i];
          slot.binding = b.binding;
          slot.resource = handler._remapPickResourceForBinding(
            b,
            available,
            usedIndices,
            dynOffsets,
            effectiveBgId
          );
          recordRemapBoundExtraObject(remapDeps, slot.resource);
        }
      } else {
        entries = new Array(wgslBindings.length);
        for (let i = 0; i < wgslBindings.length; i += 1) {
          const b = wgslBindings[i];
          const picked = handler._remapPickResourceForBinding(
            b,
            available,
            usedIndices,
            dynOffsets,
            effectiveBgId
          );
          recordRemapBoundExtraObject(remapDeps, picked);
          entries[i] = {
            binding: b.binding,
            resource: picked,
          };
        }
        createDesc = { layout: autoBgl, entries };
      }
      if (handler._remapDummyFloatTexBindings !== null) {
        remapSampleTypeDummies = collectRemapSampleTypeDummies(
          handler,
          handler._remapDummyFloatTexBindings,
          available,
          usedIndices,
          false
        );
      }
      pickedOk = true;
    } finally {
      handler._activeRemapDeps = prevActiveRemapDeps;
      handler._remapDummyFloatTexBindings = null;
      usedIndices.clear();
      if (!pickedOk && pooledBatch && entryPool) {
        entryPool.release(pooledBatch, null);
        pooledBatch = null;
      }
    }
    let usedDummy = Boolean(handler._remapLastUsedDummy);
    let usedZeroPad = Boolean(handler._remapLastUsedZeroPad);
    let usedAllDummyFallback = false;

    let remapped = null;
    let remappedAliasDesc = null;
    try {
      remapped = handler.device.createBindGroup(createDesc);
      if (bgCounters) bgCounters.bump(handler.device, !isLiveDesc ? bgCounters.SITE.AUTO_REMAP_G0_NONLIVE : dynKey ? bgCounters.SITE.AUTO_REMAP_G0_DYN : bgCounters.SITE.AUTO_REMAP_G0);
      if (remapped && typeof remapped === 'object') {
        remappedAliasDesc = buildRemappedAliasDesc(effectiveBgId, autoBgl, wgslBindings, entries, false);
      }
    } catch (err) {
      countBindGroupFallback(handler, 'remap_create_failed');
      usedDummy = true;
      usedAllDummyFallback = true;
      const errDetail =
        err && typeof err.message === 'string' && err.message.length > 0
          ? err.message
          : String(err || 'createBindGroup failed');
      handler._recordTelemetryWarningOnce(
        `remap-bg-fallback:${pipelineKey}:${effectiveBgId}`,
        `auto-layout remap: pipeline ${pipelineKey} bind group ${effectiveBgId} createBindGroup failed (${errDetail}); fell back to dummy bindings`
      );
      try {
        remapDeps.resourceIds = null;
        remapDeps.texIds = null;
        remapDeps.texObjs = null;
        remapDeps.bufIds = null;
        remapDeps.bufObjs = null;
        remapDeps.smpIds = null;
        remapDeps.smpObjs = null;
        remapDeps.extraObjs = null;
        const fallbackEntries = new Array(wgslBindings.length);
        for (let i = 0; i < wgslBindings.length; i += 1) {
          const b = wgslBindings[i];
          if (b.kind === 'sampler') {
            const samplerKind = b.comparison ? 'comparison' : 'filtering';
            const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
            if (fallbackSampler) {
              handler.telemetry.fallbackSamplersBound += 1;
              fallbackEntries[i] = { binding: b.binding, resource: fallbackSampler };
              recordRemapBoundExtraObject(remapDeps, fallbackSampler);
              continue;
            }
          }
          const dummyRes = handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
          fallbackEntries[i] = {
            binding: b.binding,
            resource: dummyRes,
          };
          recordRemapBoundExtraObject(remapDeps, dummyRes);
        }
        remapped = handler.device.createBindGroup({ layout: autoBgl, entries: fallbackEntries });
        if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.AUTO_REMAP_FALLBACK);
      } catch (err2) {
        const err2Detail =
          err2 && typeof err2.message === 'string' && err2.message.length > 0
            ? err2.message
            : String(err2 || 'fallback createBindGroup failed');
        handler._recordTelemetryWarningOnce(
          `remap-bg-fallback-failed:${pipelineKey}:${effectiveBgId}`,
          `auto-layout remap: pipeline ${pipelineKey} bind group ${effectiveBgId} dummy fallback failed (${err2Detail})`
        );
        remapped = null;
      }
    } finally {
      if (pooledBatch && entryPool) {
        entryPool.release(pooledBatch, remapped);
      }
    }

    if (remapped && typeof remapped === 'object') {
      if (usedDummy) remapped._hasDummyBindings = true;
      if (usedZeroPad) remapped._hasZeroPadCbv = true;
      if (remapSampleTypeDummies) remapped._sampleTypeDummies = remapSampleTypeDummies;
      const srcRev = bindGroupDesc && bindGroupDesc.sampleTypeReverseMismatches && bindGroupDesc.sampleTypeReverseMismatches.length > 0 ? bindGroupDesc.sampleTypeReverseMismatches : null;
      if (srcRev) remapped._sampleTypeReverseMismatches = srcRev;
      remapped._aliasDesc =
        remappedAliasDesc ||
        buildRemappedAliasDesc(effectiveBgId, autoBgl, wgslBindings, null, true);
      if (remapped._aliasDesc) {
        if (remapSampleTypeDummies) remapped._aliasDesc.sampleTypeDummies = remapSampleTypeDummies;
        if (srcRev) remapped._aliasDesc.sampleTypeReverseMismatches = srcRev;
      }
    }
    const diagTracker = handler.processor && handler.processor._diagnosticsTracker;
    if (
      diagTracker &&
      typeof diagTracker.recordBindGroupFlags === 'function' &&
      effectiveBgId > 0 &&
      (usedDummy || usedZeroPad)
    ) {
      const prevFlags =
        typeof diagTracker.getBindGroupFlags === 'function'
          ? diagTracker.getBindGroupFlags(effectiveBgId) || 0
          : 0;
      diagTracker.recordBindGroupFlags(
        effectiveBgId,
        (prevFlags & 1) || usedDummy ? 1 : 0,
        (prevFlags & 2) || usedZeroPad ? 1 : 0
      );
    }

    if (isLiveDesc) {
      handler._cacheRemappedBindGroup(cacheKey, remapped, pipelineKey, effectiveBgId);
      if (remapped && !usedAllDummyFallback) {
        if (bindGroupDesc && typeof bindGroupDesc.layoutId === 'number' && bindGroupDesc.layoutId > 0) {
          recordRemapDepResourceId(remapDeps, bindGroupDesc.layoutId);
        }
        linkRemappedBgResourceDeps(handler, cacheKey, remapDeps);
      } else if (remapped && remapDeps.extraObjs !== null) {
        linkRemappedBgResourceDeps(handler, cacheKey, remapDeps);
      }
    }
    if (out) {
      out.status = remapped ? 'ok' : 'empty';
      out.bindGroup = remapped || null;
      return out;
    }
    return remapped ? { status: 'ok', bindGroup: remapped } : { status: 'empty', bindGroup: null };
  }

  function isPipelineAutoLayout(handler, isCompute, pipelineId, pipeline) {
    if (pipeline && (pipeline.layout === 'auto' || pipeline._isAutoLayout === true)) return true;
    if (!handler || !pipelineId) return false;
    if (isCompute) {
      const cMeta = handler.computePipelineMeta && handler.computePipelineMeta.get(pipelineId);
      if (cMeta && (cMeta.autoLayoutRemap === true || cMeta.layoutId === 0)) return true;
      return false;
    }
    const rAuto =
      handler.renderPipelineAutoLayoutMeta && handler.renderPipelineAutoLayoutMeta.get(pipelineId);
    if (rAuto && rAuto.autoLayoutRemap === true) return true;
    const pMeta =
      handler.processor &&
      handler.processor._pipelineMeta &&
      handler.processor._pipelineMeta.get(pipelineId);
    if (pMeta && (pMeta.autoLayoutRemap === true || (pMeta.isV2 === true && pMeta.layoutId === 0))) {
      return true;
    }
    return false;
  }

  // Creates an empty GPUBindGroup (`entries: []`) against an already-obtained empty `autoBgl`
  // cleanly without passing any dead/unreferenced bindings.
  function createEmptyAutoBindGroup(handler, autoBgl, effectiveBgId) {
    if (!handler || !handler.device || typeof handler.device.createBindGroup !== 'function' || !autoBgl) {
      return null;
    }
    try {
      const remapped = handler.device.createBindGroup({
        layout: autoBgl,
        entries: EMPTY_DYNAMIC_OFFSETS,
      });
      if (remapped && typeof remapped === 'object') {
        remapped._aliasDesc = buildRemappedAliasDesc(
          effectiveBgId,
          autoBgl,
          EMPTY_DYNAMIC_OFFSETS,
          EMPTY_DYNAMIC_OFFSETS,
          false
        );
      }
      return remapped || null;
    } catch (_) {
      return null;
    }
  }

  // Builds a normalized PassAliasResolver descriptor for an auto-layout remapped GPUBindGroup
  // using its auto BGL and exact bound entries (cached once on remap creation, zero per-draw alloc).
  function buildRemappedAliasDesc(effectiveBgId, autoBgl, bindings, entries, isDummyFallback) {
    if (isDummyFallback || !Array.isArray(bindings) || !Array.isArray(entries)) {
      return {
        id: effectiveBgId,
        layout: autoBgl || null,
        resources: [],
        entries: [],
        hasWritableBuffer: false,
        hasReadOnlyBuffer: false,
        hasWritableTexture: false,
        hasSampledTexture: false,
      };
    }
    const len = bindings.length;
    const aliasEntries = new Array(len);
    let hasWritableBuffer = false;
    let hasReadOnlyBuffer = false;
    let hasWritableTexture = false;
    let hasSampledTexture = false;
    for (let i = 0; i < len; i += 1) {
      const b = bindings[i];
      const resObj = entries[i] ? entries[i].resource : null;
      const kind = b.kind;
      const isWBuf = kind === 'storage';
      const isRBuf = kind === 'uniform' || kind === 'read-only-storage';
      const isWTex = kind === 'storage-texture' && b.access !== 'read-only';
      const isSTex = kind === 'texture' || (kind === 'storage-texture' && b.access === 'read-only');
      if (isWBuf) hasWritableBuffer = true;
      if (isRBuf) hasReadOnlyBuffer = true;
      if (isWTex) hasWritableTexture = true;
      if (isSTex) hasSampledTexture = true;
      const ae = {
        binding: b.binding,
        kind,
        resource: resObj,
        boundResource: resObj,
        isWritableBuffer: isWBuf,
        isReadOnlyBuffer: isRBuf,
        isUniformBuffer: kind === 'uniform',
        isWritableTexture: isWTex,
        isSampledTexture: isSTex,
      };
      if ((isWBuf || isRBuf) && resObj && resObj.buffer) {
        ae.buffer = resObj.buffer;
        ae.offset = typeof resObj.offset === 'number' ? resObj.offset : 0;
        if (typeof resObj.size === 'number') ae.size = resObj.size;
      } else if ((isWTex || isSTex) && resObj && resObj.texture) {
        ae.texture = resObj.texture;
        if (resObj.viewDesc) ae.viewDesc = resObj.viewDesc;
      }
      aliasEntries[i] = ae;
    }
    return {
      id: effectiveBgId,
      layout: autoBgl || null,
      resources: aliasEntries,
      entries: aliasEntries,
      hasWritableBuffer,
      hasReadOnlyBuffer,
      hasWritableTexture,
      hasSampledTexture,
    };
  }

  // Generalized auto-layout remapper supporting ALL bind group indices (0, 1, 2, 3 —
  // including group 3 st_spill / ro_pack / rt_arena) for both render and compute pipelines.
  function remapBindGroupForAutoLayout(
    handler,
    isCompute,
    pipelineId,
    pipeline,
    groupIndex,
    wgslBindings,
    bindGroupId,
    bindGroupDesc,
    dynamicOffsets,
    out = null
  ) {
    const gIdx = Number.isInteger(groupIndex) && groupIndex >= 0 ? groupIndex : 0;
    if (gIdx === 0) {
      let effBindings = wgslBindings;
      if (effBindings === null || effBindings === undefined) {
        effBindings = resolvePipelineWgslBindingsForGroup(handler, isCompute, pipelineId, 0);
      }
      if (effBindings === null) {
        let probeBgl = null;
        try {
          probeBgl =
            pipeline && typeof pipeline.getBindGroupLayout === 'function'
              ? pipeline.getBindGroupLayout(0)
              : null;
        } catch (_) {
          probeBgl = null;
        }
        if (!probeBgl) {
          if (out) {
            out.status = 'empty';
            out.bindGroup = null;
            return out;
          }
          return { status: 'empty', bindGroup: null };
        }
        const avail0 =
          bindGroupDesc && Array.isArray(bindGroupDesc.resources)
            ? bindGroupDesc.resources
            : EMPTY_DYNAMIC_OFFSETS;
        effBindings = synthesizeWgslBindingsFromAutoBgl(probeBgl, avail0) || EMPTY_DYNAMIC_OFFSETS;
      }
      return getOrCreateRemappedBindGroup(
        handler,
        isCompute,
        pipelineId,
        pipeline,
        effBindings,
        bindGroupId,
        bindGroupDesc,
        dynamicOffsets,
        out
      );
    }

    if (!pipeline || typeof pipeline.getBindGroupLayout !== 'function') {
      if (out) {
        out.status = 'unsupported';
        out.bindGroup = null;
        return out;
      }
      return { status: 'unsupported', bindGroup: null };
    }

    const effectiveBgId = bindGroupId || 0;
    const passedGroupBindings = Array.isArray(wgslBindings) ? wgslBindings : null;
    let resolvedBindings = wgslBindings;
    let filteredToEmpty = false;
    let pipelineMeta = null;
    if (pipelineId > 0) {
      pipelineMeta = resolvePipelineMetaRecord(handler, isCompute, pipelineId);
      if (resolvedBindings === undefined || pipelineMeta) {
        const refinedGroup = resolvePipelineWgslBindingsForGroup(handler, isCompute, pipelineId, gIdx);
        if (resolvedBindings === undefined) {
          resolvedBindings = refinedGroup;
        } else if (pipelineMeta && pipelineMeta._wgslBindingsFromSource === true && Array.isArray(refinedGroup)) {
          resolvedBindings =
            passedGroupBindings && passedGroupBindings.length > 0 && refinedGroup.length > 0
              ? mergeMetaMinSizesIntoBindings(refinedGroup, passedGroupBindings)
              : refinedGroup;
        }
        if (
          Array.isArray(resolvedBindings) &&
          resolvedBindings.length === 0 &&
          ((passedGroupBindings && passedGroupBindings.length > 0) ||
            (pipelineMeta &&
              pipelineMeta._wgslHadDeadDeclsByGroup &&
              pipelineMeta._wgslHadDeadDeclsByGroup.has(gIdx)))
        ) {
          filteredToEmpty = true;
        }
      }
    }
    if (Array.isArray(resolvedBindings) && resolvedBindings.length === 0) {
      const hasHigherGroups = Boolean(
        pipelineMeta &&
          typeof pipelineMeta._wgslMaxReachableGroup === 'number' &&
          pipelineMeta._wgslMaxReachableGroup > gIdx
      );
      const shouldTryEmptyBg =
        filteredToEmpty || effectiveBgId > 0 || Boolean(bindGroupDesc) || hasHigherGroups;
      if (!shouldTryEmptyBg) {
        if (out) {
          out.status = 'empty';
          out.bindGroup = null;
          return out;
        }
        return { status: 'empty', bindGroup: null };
      }
    }

    const available =
      bindGroupDesc && Array.isArray(bindGroupDesc.resources)
        ? bindGroupDesc.resources
        : EMPTY_DYNAMIC_OFFSETS;

    const hasRawOffsets =
      dynamicOffsets !== null &&
      dynamicOffsets !== undefined &&
      (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets)) &&
      dynamicOffsets.length > 0;
    let dynKey = '';
    let hasAnyNonZeroDyn = false;
    if (hasRawOffsets) {
      const dynLen = dynamicOffsets.length;
      for (let i = 0; i < dynLen; i += 1) {
        const v = Number(dynamicOffsets[i]);
        if (Number.isFinite(v) && v > 0) {
          hasAnyNonZeroDyn = true;
          break;
        }
      }
      if (hasAnyNonZeroDyn) {
        let anyMatchedNonZero = false;
        let keyStr = '';
        for (let i = 0; i < available.length; i += 1) {
          const r = available[i];
          if (!r || !r.hasDynamicOffset || r.isDummy) continue;
          let v = 0;
          const dIdx = r.dynamicOffsetIndex;
          if (Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynLen) {
            const rawV = Number(dynamicOffsets[dIdx]);
            v = Number.isFinite(rawV) && rawV > 0 ? Math.floor(rawV) >>> 0 : 0;
          }
          if (v > 0) anyMatchedNonZero = true;
          keyStr = keyStr.length > 0 ? `${keyStr},${r.binding}=${v}` : `${r.binding}=${v}`;
        }
        if (anyMatchedNonZero) dynKey = keyStr;
      }
    }

    const isLiveDesc =
      effectiveBgId === 0 ||
      (bindGroupDesc && handler.bindGroupDescriptors.get(effectiveBgId) === bindGroupDesc);
    const basePipelineObj =
      !isCompute && handler.processor && handler.processor.pipelines
        ? handler.processor.pipelines.get(pipelineId) || null
        : null;
    const isVariantPipeline = Boolean(
      !isCompute && basePipelineObj && pipeline && pipeline !== basePipelineObj
    );
    const pipelineKey = `${isCompute ? 'c' : 'r'}:${pipelineId}`;
    const variantSuffix = isVariantPipeline ? `:pv${gpuObjectId(pipeline)}` : '';
    const cacheKey =
      dynKey.length > 0
        ? `${pipelineKey}${variantSuffix}:g${gIdx}:${effectiveBgId}@${dynKey}`
        : `${pipelineKey}${variantSuffix}:g${gIdx}:${effectiveBgId}`;

    if (isLiveDesc && handler.remappedBindGroups.has(cacheKey)) {
      const cached = handler.remappedBindGroups.get(cacheKey);
      const deps = handler._remappedBgDepsByKey
        ? handler._remappedBgDepsByKey.get(cacheKey) || null
        : null;
      if (isRemappedBgLive(handler, cached, deps)) {
        handler._cacheRemappedBindGroup(cacheKey, cached, pipelineKey, effectiveBgId);
        if (cached === OVER_LIMIT_REMAP_SENTINEL) {
          if (handler.telemetry) {
            handler.telemetry.remapOverLimitSkips =
              (handler.telemetry.remapOverLimitSkips || 0) + 1;
          }
          if (out) {
            out.status = 'over_limit';
            out.bindGroup = null;
            return out;
          }
          return { status: 'over_limit', bindGroup: null };
        }
        if (out) {
          out.status = cached ? 'ok' : 'empty';
          out.bindGroup = cached || null;
          return out;
        }
        return cached ? { status: 'ok', bindGroup: cached } : { status: 'empty', bindGroup: null };
      }
      evictStaleRemappedBgKey(handler, cacheKey);
    }

    let autoBgl = null;
    try {
      autoBgl = pipeline.getBindGroupLayout(gIdx);
    } catch (_) {
      autoBgl = null;
    }
    if (!autoBgl) {
      if (isLiveDesc) handler._cacheRemappedBindGroup(cacheKey, null, pipelineKey, effectiveBgId);
      if (out) {
        out.status = 'empty';
        out.bindGroup = null;
        return out;
      }
      return { status: 'empty', bindGroup: null };
    }

    if (!Array.isArray(resolvedBindings)) {
      resolvedBindings =
        synthesizeWgslBindingsFromAutoBgl(autoBgl, available, false) || EMPTY_DYNAMIC_OFFSETS;
    }
    resolvedBindings = refineBindingsAgainstAutoBgl(resolvedBindings, autoBgl);
    if (!Array.isArray(resolvedBindings) || resolvedBindings.length === 0) {
      const emptyRemapped = createEmptyAutoBindGroup(handler, autoBgl, effectiveBgId);
      if (isLiveDesc) {
        handler._cacheRemappedBindGroup(cacheKey, emptyRemapped, pipelineKey, effectiveBgId);
      }
      if (out) {
        out.status = emptyRemapped ? 'ok' : 'empty';
        out.bindGroup = emptyRemapped || null;
        return out;
      }
      return emptyRemapped
        ? { status: 'ok', bindGroup: emptyRemapped }
        : { status: 'empty', bindGroup: null };
    }

    const guards = getLayoutGuards();
    if (guards) {
      const limitCheck = guards.checkPerStageBindingLimits(
        resolvedBindings,
        handler.device,
        isCompute ? _COMPUTE_STAGE_LIMIT_OPTS : _RENDER_STAGE_LIMIT_OPTS,
        _scratchLimitCheck
      );
      if (!limitCheck.ok) {
        const warnKey = `remap-over-limit:${pipelineKey}:g${gIdx}:${limitCheck.stage}:${limitCheck.category}`;
        const isFirstForPipeline =
          !handler._seenWarningKeys || !handler._seenWarningKeys.has(warnKey);
        if (handler.telemetry) {
          handler.telemetry.remapOverLimitSkips =
            (handler.telemetry.remapOverLimitSkips || 0) + 1;
          if (isFirstForPipeline) {
            handler.telemetry.remapLayoutsOverLimits =
              (handler.telemetry.remapLayoutsOverLimits || 0) + 1;
          }
        }
        handler._recordTelemetryWarningOnce(
          warnKey,
          `auto-layout remap (${pipelineKey} group ${gIdx}): reflected bindings exceed device per-stage limit (${limitCheck.reason}); skipping bind group creation`
        );
        if (isLiveDesc) {
          handler._cacheRemappedBindGroup(
            cacheKey,
            OVER_LIMIT_REMAP_SENTINEL,
            pipelineKey,
            effectiveBgId
          );
        }
        if (out) {
          out.status = 'over_limit';
          out.bindGroup = null;
          return out;
        }
        return { status: 'over_limit', bindGroup: null };
      }
    }

    const dynOffsets = hasAnyNonZeroDyn
      ? normalizeDynamicOffsets(dynamicOffsets)
      : EMPTY_DYNAMIC_OFFSETS;
    const usedIndices = handler._scratchRemapUsedIndices;
    usedIndices.clear();
    handler._remapLastUsedDummy = false;
    handler._remapLastUsedZeroPad = false;
    handler._remapDummyFloatTexBindings = null;
    const remapDeps = {
      device: handler.device || null,
      deviceGen:
        typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0,
      layout: autoBgl,
      resourceIds: null,
      texIds: null,
      texObjs: null,
      bufIds: null,
      bufObjs: null,
      smpIds: null,
      smpObjs: null,
      extraObjs: null,
    };
    const prevActiveRemapDeps = handler._activeRemapDeps;
    handler._activeRemapDeps = remapDeps;
    const entryPool =
      handler._remapEntryPool ||
      (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
    let pooledBatch = null;
    let entries;
    let createDesc;
    let pickedOk = false;
    let remapSampleTypeDummies = null;
    try {
      if (entryPool) {
        pooledBatch = entryPool.acquire(resolvedBindings.length);
        entries = pooledBatch.entries;
        createDesc = pooledBatch.desc;
        createDesc.layout = autoBgl;
        for (let i = 0; i < resolvedBindings.length; i += 1) {
          const b = resolvedBindings[i];
          const slot = entries[i];
          slot.binding = b.binding;
          slot.resource = remapPickResourceForBinding(
            handler,
            b,
            available,
            usedIndices,
            dynOffsets,
            effectiveBgId,
            true
          );
          recordRemapBoundExtraObject(remapDeps, slot.resource);
        }
      } else {
        entries = new Array(resolvedBindings.length);
        for (let i = 0; i < resolvedBindings.length; i += 1) {
          const b = resolvedBindings[i];
          const picked = remapPickResourceForBinding(
            handler,
            b,
            available,
            usedIndices,
            dynOffsets,
            effectiveBgId,
            true
          );
          recordRemapBoundExtraObject(remapDeps, picked);
          entries[i] = { binding: b.binding, resource: picked };
        }
        createDesc = { layout: autoBgl, entries };
      }
      if (handler._remapDummyFloatTexBindings !== null) {
        remapSampleTypeDummies = collectRemapSampleTypeDummies(
          handler,
          handler._remapDummyFloatTexBindings,
          available,
          usedIndices,
          true
        );
      }
      pickedOk = true;
    } finally {
      handler._activeRemapDeps = prevActiveRemapDeps;
      handler._remapDummyFloatTexBindings = null;
      usedIndices.clear();
      if (!pickedOk && pooledBatch && entryPool) {
        entryPool.release(pooledBatch, null);
        pooledBatch = null;
      }
    }
    let usedDummy = Boolean(handler._remapLastUsedDummy);
    let usedZeroPad = Boolean(handler._remapLastUsedZeroPad);
    let usedAllDummyFallback = false;

    let remapped = null;
    let remappedAliasDesc = null;
    try {
      remapped = handler.device.createBindGroup(createDesc);
      if (bgCounters) bgCounters.bump(handler.device, dynKey ? bgCounters.SITE.AUTO_REMAP_G13_DYN : bgCounters.SITE.AUTO_REMAP_G13);
      if (remapped && typeof remapped === 'object') {
        remappedAliasDesc = buildRemappedAliasDesc(effectiveBgId, autoBgl, resolvedBindings, entries, false);
      }
    } catch (err) {
      countBindGroupFallback(handler, 'remap_create_failed');
      usedDummy = true;
      usedAllDummyFallback = true;
      const errDetail =
        err && typeof err.message === 'string' && err.message.length > 0
          ? err.message
          : String(err || 'createBindGroup failed');
      handler._recordTelemetryWarningOnce(
        `remap-bg-fallback:${pipelineKey}:g${gIdx}:${effectiveBgId}`,
        `auto-layout remap: pipeline ${pipelineKey} group ${gIdx} bind group ${effectiveBgId} createBindGroup failed (${errDetail}); fell back to dummy bindings`
      );
      try {
        remapDeps.resourceIds = null;
        remapDeps.texIds = null;
        remapDeps.texObjs = null;
        remapDeps.bufIds = null;
        remapDeps.bufObjs = null;
        remapDeps.smpIds = null;
        remapDeps.smpObjs = null;
        remapDeps.extraObjs = null;
        const fallbackEntries = new Array(resolvedBindings.length);
        for (let i = 0; i < resolvedBindings.length; i += 1) {
          const b = resolvedBindings[i];
          if (b.kind === 'sampler') {
            const samplerKind = b.comparison ? 'comparison' : 'filtering';
            const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
            if (fallbackSampler) {
              handler.telemetry.fallbackSamplersBound += 1;
              fallbackEntries[i] = { binding: b.binding, resource: fallbackSampler };
              recordRemapBoundExtraObject(remapDeps, fallbackSampler);
              continue;
            }
          }
          const dummyRes = handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
          fallbackEntries[i] = { binding: b.binding, resource: dummyRes };
          recordRemapBoundExtraObject(remapDeps, dummyRes);
        }
        remapped = handler.device.createBindGroup({ layout: autoBgl, entries: fallbackEntries });
        if (bgCounters) bgCounters.bump(handler.device, bgCounters.SITE.AUTO_REMAP_FALLBACK);
      } catch (err2) {
        const err2Detail =
          err2 && typeof err2.message === 'string' && err2.message.length > 0
            ? err2.message
            : String(err2 || 'fallback createBindGroup failed');
        handler._recordTelemetryWarningOnce(
          `remap-bg-fallback-failed:${pipelineKey}:g${gIdx}:${effectiveBgId}`,
          `auto-layout remap: pipeline ${pipelineKey} group ${gIdx} bind group ${effectiveBgId} dummy fallback failed (${err2Detail})`
        );
        remapped = null;
      }
    } finally {
      if (pooledBatch && entryPool) {
        entryPool.release(pooledBatch, remapped);
      }
    }

    if (remapped && typeof remapped === 'object') {
      if (usedDummy) remapped._hasDummyBindings = true;
      if (usedZeroPad) remapped._hasZeroPadCbv = true;
      if (remapSampleTypeDummies) remapped._sampleTypeDummies = remapSampleTypeDummies;
      const srcRev = bindGroupDesc && bindGroupDesc.sampleTypeReverseMismatches && bindGroupDesc.sampleTypeReverseMismatches.length > 0 ? bindGroupDesc.sampleTypeReverseMismatches : null;
      if (srcRev) remapped._sampleTypeReverseMismatches = srcRev;
      remapped._aliasDesc =
        remappedAliasDesc ||
        buildRemappedAliasDesc(effectiveBgId, autoBgl, resolvedBindings, null, true);
      if (remapped._aliasDesc) {
        if (remapSampleTypeDummies) remapped._aliasDesc.sampleTypeDummies = remapSampleTypeDummies;
        if (srcRev) remapped._aliasDesc.sampleTypeReverseMismatches = srcRev;
      }
    }

    if (isLiveDesc) {
      handler._cacheRemappedBindGroup(cacheKey, remapped, pipelineKey, effectiveBgId);
      if (remapped && !usedAllDummyFallback) {
        if (bindGroupDesc && typeof bindGroupDesc.layoutId === 'number' && bindGroupDesc.layoutId > 0) {
          recordRemapDepResourceId(remapDeps, bindGroupDesc.layoutId);
        }
        linkRemappedBgResourceDeps(handler, cacheKey, remapDeps);
      } else if (remapped && remapDeps.extraObjs !== null) {
        linkRemappedBgResourceDeps(handler, cacheKey, remapDeps);
      }
    }
    if (out) {
      out.status = remapped ? 'ok' : 'empty';
      out.bindGroup = remapped || null;
      return out;
    }
    return remapped ? { status: 'ok', bindGroup: remapped } : { status: 'empty', bindGroup: null };
  }

  function remapComputeBindGroupForAutoLayout(
    handler,
    pipelineId,
    pipeline,
    groupIndex,
    wgslBindings,
    bindGroupId,
    bindGroupDesc,
    dynamicOffsets,
    out = null
  ) {
    return remapBindGroupForAutoLayout(
      handler,
      true,
      pipelineId,
      pipeline,
      groupIndex,
      wgslBindings,
      bindGroupId,
      bindGroupDesc,
      dynamicOffsets,
      out
    );
  }

  const exportedApi = Object.freeze({
    resolveBindGroupDescriptor,
    getOrCreateRemappedBindGroup,
    isPipelineAutoLayout,
    createEmptyAutoBindGroup,
    buildRemappedAliasDesc,
    remapBindGroupForAutoLayout,
    remapComputeBindGroupForAutoLayout,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupAutoRemap = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupAutoRemap = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
