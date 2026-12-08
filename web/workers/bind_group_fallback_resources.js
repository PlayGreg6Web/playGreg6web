// Shared bind-group resource shape helpers, destroyed-object tracking, dummy/fallback
// resource synthesis, and bounded zero-padded CBV/storage buffer copy helpers split
// out of web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupFallbackResources)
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
      'bind_group_fallback_resources.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const wgslParser = resolveSiblingModule(
    'PlayGta6WgslBindingParser',
    './wgsl_binding_parser.js'
  );
  if (!wgslParser) {
    throw new Error(
      'bind_group_fallback_resources.js requires wgsl_binding_parser.js (globalThis.PlayGta6WgslBindingParser)'
    );
  }

  const { extractBindingMinSize } = wgslParser;

  let layoutGuards = resolveSiblingModule(
    'PlayGta6BindGroupLayoutGuards',
    './bind_group_layout_guards.js'
  );

  const fastpath = resolveSiblingModule(
    'PlayGta6BindGroupV2Fastpath',
    './bind_group_v2_fastpath.js'
  );

  let sampleTypeHintsMod = resolveSiblingModule(
    'PlayGta6SampleTypeHints',
    './sample_type_hints.js'
  );

  function classifyIntegerTextureSampleType(format) {
    if (!sampleTypeHintsMod) {
      if (typeof globalThis !== 'undefined' && globalThis.PlayGta6SampleTypeHints) {
        sampleTypeHintsMod = globalThis.PlayGta6SampleTypeHints;
      } else if (globalScope && globalScope.PlayGta6SampleTypeHints) {
        sampleTypeHintsMod = globalScope.PlayGta6SampleTypeHints;
      }
    }
    if (sampleTypeHintsMod && typeof sampleTypeHintsMod.integerSampleTypeOf === 'function') {
      return sampleTypeHintsMod.integerSampleTypeOf(format);
    }
    if (typeof format !== 'string' || format.length === 0) return null;
    const fmt = format.trim().toLowerCase();
    if (fmt.length === 0 || fmt === 'undefined' || fmt.startsWith('depth')) return null;
    if (fmt === 'stencil8' || fmt.endsWith('uint')) return 'uint';
    if (fmt.endsWith('sint')) return 'sint';
    return null;
  }

  function getLayoutGuards() {
    if (layoutGuards) return layoutGuards;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
      layoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
      return layoutGuards;
    }
    if (globalScope && globalScope.PlayGta6BindGroupLayoutGuards) {
      layoutGuards = globalScope.PlayGta6BindGroupLayoutGuards;
      return layoutGuards;
    }
    return null;
  }

  const {
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
    DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE,
    DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
    EMPTY_TEXTURE_VIEW_DESC,
    getDeviceLimit,
    isCombinedDepthStencilFormat,
    isMultisampleSupported,
    resolveEffectiveViewFormat,
    resolveTextureSampleType,
    isTextureSampleTypeCompatible,
  } = enums;

  const readU64Offset =
    fastpath && typeof fastpath.readU64Offset === 'function'
      ? fastpath.readU64Offset
      : (view, offset) => {
          const lo = view.getUint32(offset, true);
          const hi = view.getUint32(offset + 4, true);
          return hi === 0 ? lo : lo + hi * 4294967296;
        };

  const readU64SizeClamped =
    fastpath && typeof fastpath.readU64SizeClamped === 'function'
      ? fastpath.readU64SizeClamped
      : (view, offset) => {
          const lo = view.getUint32(offset, true);
          const hi = view.getUint32(offset + 4, true);
          if (hi === 0) return lo;
          if (hi > 0x1fffff || (hi === 0x1fffff && lo === 0xffffffff)) return 0;
          return lo + hi * 4294967296;
        };

  const internTextureViewDesc =
    fastpath && typeof fastpath.internTextureViewDesc === 'function'
      ? fastpath.internTextureViewDesc
      : (vd) => (vd ? { ...vd } : EMPTY_TEXTURE_VIEW_DESC);

  const cloneCleanViewDesc =
    fastpath && typeof fastpath.cloneCleanViewDesc === 'function'
      ? fastpath.cloneCleanViewDesc
      : (vd) => (vd ? { ...vd } : {});

  const createBindGroupDescEntry =
    fastpath && typeof fastpath.createBindGroupDescEntry === 'function'
      ? fastpath.createBindGroupDescEntry
      : (binding, kind, resource, isDummy) => ({ binding, kind, resource, isDummy });

  const BindGroupEntryPoolCtor =
    fastpath && typeof fastpath.BindGroupEntryPool === 'function'
      ? fastpath.BindGroupEntryPool
      : null;

  const getCachedDeviceBufferLimits =
    fastpath && typeof fastpath.getCachedDeviceBufferLimits === 'function'
      ? (handler) =>
          fastpath.getCachedDeviceBufferLimits(
            handler,
            DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
            DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
            DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE,
            DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
          )
      : (handler) => ({
          minUniformAlign: getDeviceLimit(
            handler.device,
            'minUniformBufferOffsetAlignment',
            DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT
          ),
          minStorageAlign: getDeviceLimit(
            handler.device,
            'minStorageBufferOffsetAlignment',
            DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT
          ),
          explicitUniformAlign:
            handler.device &&
            handler.device.limits &&
            typeof handler.device.limits.minUniformBufferOffsetAlignment === 'number' &&
            handler.device.limits.minUniformBufferOffsetAlignment > 1
              ? Math.floor(handler.device.limits.minUniformBufferOffsetAlignment)
              : 0,
          explicitStorageAlign:
            handler.device &&
            handler.device.limits &&
            typeof handler.device.limits.minStorageBufferOffsetAlignment === 'number' &&
            handler.device.limits.minStorageBufferOffsetAlignment > 1
              ? Math.floor(handler.device.limits.minStorageBufferOffsetAlignment)
              : 0,
          maxUniformBindingSize: getDeviceLimit(
            handler.device,
            'maxUniformBufferBindingSize',
            DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE
          ),
          maxStorageBindingSize: getDeviceLimit(
            handler.device,
            'maxStorageBufferBindingSize',
            DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
          ),
        });

  const extractStorageDummySlotOrdinal =
    fastpath && typeof fastpath.extractStorageDummySlotOrdinal === 'function'
      ? fastpath.extractStorageDummySlotOrdinal
      : (ownerKey) => {
          if (typeof ownerKey === 'number') return ownerKey >= 0 ? Math.floor(ownerKey) : 0;
          if (typeof ownerKey === 'string' && ownerKey.length > 0) {
            const idx = ownerKey.lastIndexOf(':');
            return idx >= 0 ? ownerKey.slice(idx + 1) : ownerKey;
          }
          return 0;
        };

  const destroyDummyEntry =
    fastpath && typeof fastpath.destroyDummyEntry === 'function'
      ? fastpath.destroyDummyEntry
      : (entry) => {
          if (!entry || typeof entry !== 'object') return false;
          if (entry.texture && typeof entry.texture.destroy === 'function') {
            try {
              entry.texture.destroy();
            } catch (_) {}
          }
          if (entry.buffer && typeof entry.buffer.destroy === 'function') {
            try {
              entry.buffer.destroy();
            } catch (_) {}
          }
          return true;
        };

  function copyViewDescWithOverrides(base, overrides) {
    const out = {};
    if (base && typeof base === 'object') {
      if (typeof base.format === 'string' && base.format !== 'undefined') out.format = base.format;
      if (typeof base.dimension === 'string' && base.dimension !== 'undefined') {
        out.dimension = base.dimension;
      }
      if (typeof base.aspect === 'string' && base.aspect !== 'undefined') out.aspect = base.aspect;
      if (typeof base.baseMipLevel === 'number') out.baseMipLevel = base.baseMipLevel;
      if (typeof base.mipLevelCount === 'number') out.mipLevelCount = base.mipLevelCount;
      if (typeof base.baseArrayLayer === 'number') out.baseArrayLayer = base.baseArrayLayer;
      if (typeof base.arrayLayerCount === 'number') out.arrayLayerCount = base.arrayLayerCount;
      if (typeof base.swizzle === 'string' && base.swizzle !== '' && base.swizzle !== 'rgba') {
        out.swizzle = base.swizzle;
      }
    }
    if (overrides) {
      if (overrides.format !== undefined) out.format = overrides.format;
      if (overrides.dimension !== undefined) out.dimension = overrides.dimension;
      if (overrides.aspect !== undefined) out.aspect = overrides.aspect;
      if (overrides.baseMipLevel !== undefined) out.baseMipLevel = overrides.baseMipLevel;
      if (overrides.mipLevelCount !== undefined) out.mipLevelCount = overrides.mipLevelCount;
      if (overrides.baseArrayLayer !== undefined) out.baseArrayLayer = overrides.baseArrayLayer;
      if (overrides.arrayLayerCount !== undefined) out.arrayLayerCount = overrides.arrayLayerCount;
      if (overrides.swizzle !== undefined) {
        if (typeof overrides.swizzle === 'string' && overrides.swizzle !== '' && overrides.swizzle !== 'rgba') {
          out.swizzle = overrides.swizzle;
        } else if ('swizzle' in out) {
          delete out.swizzle;
        }
      }
    }
    return out;
  }

  const OVER_LIMIT_REMAP_SENTINEL = Object.freeze({ overLimit: true });
  const DUMMY_SAMPLE_TYPE_FORMAT = Object.freeze({
    float: 'rgba8unorm',
    'unfilterable-float': 'r32float',
    depth: 'depth32float',
    sint: 'rgba8sint',
    uint: 'rgba8uint',
  });

  // Ids live on an own non-enumerable symbol (spreads do not copy it): a property load per dedup
  // hash instead of a WeakMap probe. Non-extensible objects fall back to the WeakMap.
  const _gpuObjectIds = new WeakMap();
  const _gpuObjectIdSym = Symbol('gpuObjectId');
  const _hasOwn = Object.prototype.hasOwnProperty;
  let _nextGpuObjectId = 1;

  function gpuObjectId(obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = obj[_gpuObjectIdSym];
    if (id !== undefined && _hasOwn.call(obj, _gpuObjectIdSym)) return id;
    id = _gpuObjectIds.get(obj);
    if (id === undefined) {
      id = _nextGpuObjectId;
      _nextGpuObjectId += 1;
      if (Object.isExtensible(obj)) Object.defineProperty(obj, _gpuObjectIdSym, { value: id });
      else _gpuObjectIds.set(obj, id);
    }
    return id;
  }

  // ---- Resource shape & RT-arena helpers ----

  function isBufferBindingResource(res) {
    return Boolean(res && typeof res === 'object' && 'buffer' in res && res.buffer);
  }

  function isNonBufferBindingResource(res) {
    return Boolean(res && !(typeof res === 'object' && 'buffer' in res));
  }

  function isSamplerResource(res) {
    return Boolean(
      res &&
        ((typeof GPUSampler === 'function' && res instanceof GPUSampler) ||
          (typeof res === 'object' && res.kind === 'GPUSampler'))
    );
  }

  function isTextureViewResource(res) {
    return Boolean(
      res &&
        ((typeof GPUTextureView === 'function' && res instanceof GPUTextureView) ||
          (typeof res === 'object' && res.kind === 'GPUTextureView'))
    );
  }

  function isRtArenaBinding(binding) {
    return binding >= RT_ARENA_BINDING_MIN && binding <= RT_ARENA_BINDING_MAX;
  }

  // ---- Destroyed-object tracking & remapped bind-group LRU cache + secondary indexes ----

  function markDestroyedDummyObject(handler, obj) {
    if (!handler || !obj || (typeof obj !== 'object' && typeof obj !== 'function')) return;
    if (!handler._destroyedDummyObjects) {
      handler._destroyedDummyObjects = new WeakSet();
    }
    handler._destroyedDummyObjects.add(obj);
    handler._dummyMutationEpoch = ((handler._dummyMutationEpoch | 0) + 1) >>> 0;
    const proc = handler.processor;
    if (
      proc &&
      typeof proc === 'object' &&
      (typeof proc._resourceMutationEpoch === 'number' ||
        proc._resourceMutationEpochTracked === true)
    ) {
      proc._resourceMutationEpoch = ((proc._resourceMutationEpoch | 0) + 1) >>> 0;
    }
    if (
      handler._v2BindGroupDedupCache &&
      typeof handler._v2BindGroupDedupCache.invalidateObject === 'function'
    ) {
      handler._v2BindGroupDedupCache.invalidateObject(obj);
    }
  }

  function isMarkedDestroyedObject(handler, obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return false;
    return Boolean(handler && handler._destroyedDummyObjects && handler._destroyedDummyObjects.has(obj));
  }

  function resolveTextureTwins(handler) {
    if (!handler) return null;
    if (handler._textureTwins && typeof handler._textureTwins.getOrCreateTwinView === 'function') {
      return handler._textureTwins;
    }
    const proc = handler.processor;
    if (proc && proc._textureTwins && typeof proc._textureTwins.getOrCreateTwinView === 'function') {
      return proc._textureTwins;
    }
    return null;
  }

  function unwrapTwinView(twinOrView) {
    if (!twinOrView || typeof twinOrView !== 'object') return null;
    if (twinOrView.view && typeof twinOrView.view === 'object') {
      return twinOrView.view;
    }
    return twinOrView;
  }

  function extractFormatFromViewOrRecord(obj) {
    if (!obj || typeof obj !== 'object') return null;
    if (typeof obj.twinFormat === 'string' && obj.twinFormat.length > 0) return obj.twinFormat;
    if (typeof obj.format === 'string' && obj.format.length > 0) return obj.format;
    if (obj.viewDesc && typeof obj.viewDesc.format === 'string' && obj.viewDesc.format.length > 0) {
      return obj.viewDesc.format;
    }
    if (obj.texture && typeof obj.texture === 'object') {
      if (typeof obj.texture.format === 'string' && obj.texture.format.length > 0) {
        return obj.texture.format;
      }
      if (
        obj.texture.desc &&
        typeof obj.texture.desc.format === 'string' &&
        obj.texture.desc.format.length > 0
      ) {
        return obj.texture.desc.format;
      }
    }
    return null;
  }

  function resolveTwinFormat(twinObj, fallbackFormat = null) {
    const direct = extractFormatFromViewOrRecord(twinObj);
    if (direct) return direct;
    if (twinObj && typeof twinObj === 'object' && twinObj.view && typeof twinObj.view === 'object') {
      const inner = extractFormatFromViewOrRecord(twinObj.view);
      if (inner) return inner;
    }
    return typeof fallbackFormat === 'string' && fallbackFormat.length > 0 ? fallbackFormat : null;
  }

  function extractExplicitSampleType(obj) {
    if (!obj || typeof obj !== 'object') return null;
    if (typeof obj.twinSampleType === 'string' && obj.twinSampleType.length > 0) {
      return obj.twinSampleType;
    }
    if (typeof obj.sampleType === 'string' && obj.sampleType.length > 0) {
      return obj.sampleType;
    }
    if (obj.view && typeof obj.view === 'object') {
      if (typeof obj.view.twinSampleType === 'string' && obj.view.twinSampleType.length > 0) {
        return obj.view.twinSampleType;
      }
      if (typeof obj.view.sampleType === 'string' && obj.view.sampleType.length > 0) {
        return obj.view.sampleType;
      }
    }
    return null;
  }

  function resolveTwinSampleType(twinObj, device, fallbackSampleType = null, fallbackFormat = null) {
    const explicit = extractExplicitSampleType(twinObj);
    if (explicit) return explicit;
    const fmt = resolveTwinFormat(twinObj, fallbackFormat);
    if (fmt) return resolveTextureSampleType(fmt, device);
    return typeof fallbackSampleType === 'string' && fallbackSampleType.length > 0
      ? fallbackSampleType
      : null;
  }

  function isSampleTypeCompatibleExact(actualSampleType, expectedSampleType) {
    const expected = expectedSampleType || 'float';
    if (!actualSampleType) return false;
    if (expected === 'unfilterable-float') {
      return (
        actualSampleType === 'float' ||
        actualSampleType === 'unfilterable-float' ||
        actualSampleType === 'depth'
      );
    }
    return actualSampleType === expected;
  }

  function isTwinCompatibleWithExpectedSampleType(
    twinObj,
    expectedSampleType,
    device,
    fallbackSampleType = null,
    fallbackFormat = null
  ) {
    const expected = expectedSampleType || 'float';
    const twinFmt = resolveTwinFormat(twinObj, fallbackFormat);
    if (twinFmt && !isTextureSampleTypeCompatible(twinFmt, expected, device)) {
      return false;
    }
    const explicitSt = extractExplicitSampleType(twinObj);
    if (explicitSt) {
      return isSampleTypeCompatibleExact(explicitSt, expected);
    }
    if (twinFmt) {
      return true;
    }
    if (typeof fallbackSampleType === 'string' && fallbackSampleType.length > 0) {
      return isSampleTypeCompatibleExact(fallbackSampleType, expected);
    }
    return false;
  }

  function maybeRecordRejectedInt(out, expectedSampleType, fmt) {
    if (
      expectedSampleType !== 'uint' &&
      expectedSampleType !== 'sint' &&
      expectedSampleType !== 'depth'
    ) {
      const intSt = classifyIntegerTextureSampleType(fmt);
      if (intSt) {
        out.rejectedIntFormat = fmt;
        out.rejectedIntSampleType = intSt;
      }
    }
  }

  /**
   * Zero-alloc texture-view / twin resolver for auto-layout remapping.
   * Enforces strict `expectedSampleType` compatibility for both raw views and texture twins:
   * - rejects r32float twins for 'depth' slots (and depth32float twins for 'float'/'uint'/'sint' slots)
   * - resolves raw source views when source format is natively compatible and `r.isTwinView` is set
   * - falls back to `out.ok = false` (recording optional integer sample-type hint) on mismatch.
   */
  function resolveRemapTextureViewForSampleType(
    handler,
    proc,
    r,
    b,
    chosenView,
    liveTexForDep,
    out
  ) {
    out.ok = true;
    out.view = chosenView;
    out.rejectedIntFormat = null;
    out.rejectedIntSampleType = null;
    const expectedSampleType = (b && b.sampleType) || 'float';
    if (r.textureFormat) {
      const candAspect = (r.viewDesc && r.viewDesc.aspect) || 'all';
      const effectiveCandFormat = resolveEffectiveViewFormat(r.textureFormat, candAspect);
      const twins = resolveTextureTwins(handler);
      if (!isTextureSampleTypeCompatible(effectiveCandFormat, expectedSampleType, handler.device)) {
        if (
          twins &&
          (expectedSampleType === 'float' || expectedSampleType === 'depth') &&
          !b.multisampled &&
          Number.isInteger(r.planeTextureId) &&
          r.planeTextureId > 0 &&
          liveTexForDep &&
          twins.canCreateTwinForFormat(r.textureFormat, effectiveCandFormat, expectedSampleType)
        ) {
          if (
            r.isTwinView &&
            r.textureObj === liveTexForDep &&
            chosenView &&
            chosenView.destroyed !== true &&
            isTwinCompatibleWithExpectedSampleType(
              chosenView,
              expectedSampleType,
              handler.device,
              r.twinSampleType || null,
              r.twinFormat || null
            )
          ) {
            return out;
          }
          const texMeta =
            (handler.textureMeta && handler.textureMeta.get(r.planeTextureId)) ||
            (proc && proc._textureMeta && proc._textureMeta.get(r.planeTextureId)) ||
            null;
          const rawTwin = twins.getOrCreateTwinView(
            r.planeTextureId,
            liveTexForDep,
            texMeta,
            r.viewDesc || EMPTY_TEXTURE_VIEW_DESC,
            expectedSampleType
          );
          const twinView = unwrapTwinView(rawTwin);
          if (
            twinView &&
            twinView.destroyed !== true &&
            isTwinCompatibleWithExpectedSampleType(
              rawTwin,
              expectedSampleType,
              handler.device,
              expectedSampleType,
              null
            )
          ) {
            out.view = twinView;
            return out;
          }
          maybeRecordRejectedInt(out, expectedSampleType, effectiveCandFormat);
          out.ok = false;
          out.view = null;
          return out;
        }
        maybeRecordRejectedInt(out, expectedSampleType, effectiveCandFormat);
        out.ok = false;
        out.view = null;
        return out;
      }
      if (
        r.isTwinView ||
        (expectedSampleType === 'depth' &&
          isCombinedDepthStencilFormat(r.textureFormat) &&
          candAspect === 'all')
      ) {
        let rawView = null;
        if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0) {
          let rawViewDesc = r.viewDesc || EMPTY_TEXTURE_VIEW_DESC;
          if (
            expectedSampleType === 'depth' &&
            isCombinedDepthStencilFormat(r.textureFormat) &&
            (!rawViewDesc.aspect || rawViewDesc.aspect === 'all')
          ) {
            rawViewDesc = copyViewDescWithOverrides(rawViewDesc, { aspect: 'depth-only' });
          }
          rawView = handler._textureView(r.planeTextureId, rawViewDesc);
          if (!rawView || rawView.destroyed === true) {
            handler._packetError = null;
            rawView = null;
          }
        }
        if (rawView) {
          out.view = rawView;
          return out;
        }
        if (
          !r.isTwinView ||
          !isTwinCompatibleWithExpectedSampleType(
            chosenView,
            expectedSampleType,
            handler.device,
            r.twinSampleType || null,
            r.twinFormat || null
          )
        ) {
          out.ok = false;
          out.view = null;
        }
      }
      return out;
    }
    if (
      r.isTwinView ||
      r.twinSampleType ||
      r.twinFormat ||
      resolveTwinFormat(chosenView, null) ||
      (chosenView && (chosenView.twinSampleType || chosenView.sampleType))
    ) {
      if (
        !isTwinCompatibleWithExpectedSampleType(
          chosenView,
          expectedSampleType,
          handler.device,
          r.twinSampleType || null,
          r.twinFormat || null
        )
      ) {
        out.ok = false;
        out.view = null;
      }
    }
    return out;
  }


  // ---- Dummy / fallback resource synthesis ----

  const DEFAULT_MAX_DUMMIES = 2048;

  function evictOldestDummyIfFull(handler) {
    const maxDummies =
      Number.isInteger(handler._maxDummies) && handler._maxDummies > 0
        ? handler._maxDummies
        : DEFAULT_MAX_DUMMIES;
    while (handler.dummies.size >= maxDummies) {
      const oldestKey = handler.dummies.keys().next().value;
      if (oldestKey === undefined) break;
      const oldestEntry = handler.dummies.get(oldestKey);
      handler.dummies.delete(oldestKey);
      if (oldestEntry && typeof oldestEntry === 'object') {
        oldestEntry._destroyed = true;
        if (oldestEntry.texture) markDestroyedDummyObject(handler, oldestEntry.texture);
        if (oldestEntry.view) markDestroyedDummyObject(handler, oldestEntry.view);
        if (oldestEntry.buffer) markDestroyedDummyObject(handler, oldestEntry.buffer);
        if (oldestEntry.sampler) markDestroyedDummyObject(handler, oldestEntry.sampler);
      }
      destroyDummyEntry(oldestEntry);
    }
  }

  function cacheLayoutDummy(handler, layoutEntry, dummies, entry, res, kind) {
    let cache = handler._layoutDummyCache;
    if (!cache) {
      cache = new WeakMap();
      handler._layoutDummyCache = cache;
    }
    const epoch = handler._dummyMutationEpoch | 0;
    const prev = cache.get(layoutEntry);
    if (prev !== undefined) {
      prev.device = handler.device;
      prev.dummies = dummies;
      prev.epoch = epoch;
      prev.entry = entry;
      prev.res = res;
      prev.kind = kind;
    } else {
      cache.set(layoutEntry, {
        device: handler.device,
        dummies,
        epoch,
        entry,
        res,
        kind,
      });
    }
  }

  // bindGroupValidationFallbacks with a per-cause breakdown (#2419: which substitutions dominate a run).
  function countBindGroupFallback(handler, reason) {
    const t = handler.telemetry;
    t.bindGroupValidationFallbacks += 1;
    if (!t.bindGroupValidationFallbackReasons) t.bindGroupValidationFallbackReasons = Object.create(null);
    t.bindGroupValidationFallbackReasons[reason] = (t.bindGroupValidationFallbackReasons[reason] || 0) + 1;
  }

  function dummyResource(handler, layoutEntry, ownerKey = '') {
    const maxDummies =
      Number.isInteger(handler._maxDummies) && handler._maxDummies > 0
        ? handler._maxDummies
        : DEFAULT_MAX_DUMMIES;
    const isWritableStorageBuf = Boolean(layoutEntry.buffer && layoutEntry.buffer.type === 'storage');
    const isStorageTex = Boolean(layoutEntry.storageTexture);
    const canUseLayoutCache =
      !(
        isWritableStorageBuf &&
        ownerKey !== '' &&
        ownerKey !== undefined &&
        ownerKey !== null &&
        ownerKey !== layoutEntry.binding
      ) && !(isStorageTex && ownerKey !== layoutEntry.binding);
    const dummies = handler.dummies;
    const layoutCache = canUseLayoutCache ? handler._layoutDummyCache : null;
    if (layoutCache && dummies.size > 0 && dummies.size < maxDummies) {
      const cached = layoutCache.get(layoutEntry);
      if (
        cached !== undefined &&
        cached.device === handler.device &&
        cached.dummies === dummies &&
        cached.epoch === (handler._dummyMutationEpoch | 0)
      ) {
        const e = cached.entry;
        if (
          e._destroyed !== true &&
          (cached.kind === 0
            ? e.buffer && e.buffer.destroyed !== true
            : cached.kind === 1
              ? e.sampler && e.sampler.destroyed !== true
              : e.view && e.view.destroyed !== true && (!e.texture || e.texture.destroyed !== true))
        ) {
          return cached.res;
        }
      }
    }
    if (layoutEntry.buffer) {
      const rawMin = extractBindingMinSize(layoutEntry);
      const bufType = layoutEntry.buffer.type || 'uniform';
      const isUniform = bufType === 'uniform';
      const isWritableStorage = bufType === 'storage';
      const cachedLimits = getCachedDeviceBufferLimits(handler);
      const maxBindingSize = isUniform
        ? cachedLimits.maxUniformBindingSize
        : cachedLimits.maxStorageBindingSize;
      const align = isUniform ? 16 : 4;
      const cappedMax = Math.max(align, Math.floor(maxBindingSize / align) * align);
      const alignedMin = rawMin > 0 ? Math.ceil(rawMin / align) * align : 0;
      const size = Math.min(cappedMax, Math.max(256, alignedMin));
      // #1977/#1892 parity: split writable 'storage' dummy buffers from read-only/uniform dummy
      // buffers so null RT arena slots (17..19) or SM 6.6 UAVs never alias read-only/uniform
      // bindings in the same pass (which Dawn rejects as a buffer usage-scope conflict).
      // Writable dummies are also keyed by binding: two null UAVs of one group sharing a buffer are
      // writable storage aliasing (Dawn rejects the dispatch and the whole submit).
      const rwSlot =
        ownerKey !== '' && ownerKey !== undefined && ownerKey !== null
          ? ownerKey
          : layoutEntry.binding;
      const accessTag = isWritableStorage ? `rw:${rwSlot}` : 'ro';
      const key = `buffer:${accessTag}:${size}`;
      let entry = dummies.get(key);
      if (
        entry &&
        (!entry.buffer ||
          entry.buffer.destroyed === true ||
          (typeof entry.buffer.size === 'number' && entry.buffer.size < size))
      ) {
        dummies.delete(key);
        entry = undefined;
      }
      if (!entry) {
        evictOldestDummyIfFull(handler);
        const buffer = handler.device.createBuffer({
          size,
          usage: GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
        });
        entry = { buffer, binding: { buffer } };
        dummies.set(key, entry);
      } else if (dummies.size >= maxDummies && dummies.size > 1) {
        dummies.delete(key);
        dummies.set(key, entry);
      }
      const res = entry.binding || (entry.binding = { buffer: entry.buffer });
      if (canUseLayoutCache) cacheLayoutDummy(handler, layoutEntry, dummies, entry, res, 0);
      return res;
    }
    if (layoutEntry.sampler) {
      const samplerType = layoutEntry.sampler.type || 'filtering';
      const key = `sampler:${samplerType}`;
      let entry = dummies.get(key);
      if (entry && (!entry.sampler || entry.sampler.destroyed === true)) {
        dummies.delete(key);
        entry = undefined;
      }
      if (!entry) {
        evictOldestDummyIfFull(handler);
        const desc = samplerType === 'comparison' ? { compare: 'always' } : {};
        entry = { sampler: handler.device.createSampler(desc) };
        dummies.set(key, entry);
      }
      if (canUseLayoutCache) cacheLayoutDummy(handler, layoutEntry, dummies, entry, entry.sampler, 1);
      return entry.sampler;
    }
    const tex = layoutEntry.texture || layoutEntry.storageTexture;
    let viewDimension = (tex && tex.viewDimension) || '2d';
    let format = tex && tex.format;
    if (!format) {
      format = DUMMY_SAMPLE_TYPE_FORMAT[tex && tex.sampleType] || 'rgba8unorm';
    }
    if (layoutEntry.storageTexture) {
      const resolvedStorage = handler._resolveStorageFormat(format);
      format =
        resolvedStorage.supportsStorageBinding && resolvedStorage.storageFormat
          ? resolvedStorage.storageFormat
          : 'rgba8unorm';
      if (viewDimension === 'cube' || viewDimension === 'cube-array') {
        viewDimension = '2d-array';
      }
    }
    const multisampled = Boolean(layoutEntry.texture && layoutEntry.texture.multisampled);
    if (multisampled) {
      viewDimension = '2d';
      if (!isMultisampleSupported(format, handler.device)) {
        format = 'rgba8unorm';
      }
    }
    // #1953/#1977/#1892/#2419: key storageTexture dummies by (format, viewDimension, slotOrdinal)
    // instead of `${layoutId}:${effectiveBinding}` so distinct layouts share bounded dummy UAV
    // textures without unbounded VRAM growth, while distinct slots in a pass never alias.
    const isStorage = Boolean(layoutEntry.storageTexture);
    const key = isStorage
      ? `texture:${format}:${viewDimension}:${multisampled}:true:${extractStorageDummySlotOrdinal(ownerKey)}`
      : `texture:${format}:${viewDimension}:${multisampled}:false`;
    let entry = dummies.get(key);
    if (
      entry &&
      (!entry.view ||
        entry.view.destroyed === true ||
        (entry.texture && entry.texture.destroyed === true))
    ) {
      dummies.delete(key);
      entry = undefined;
    }
    if (!entry) {
      evictOldestDummyIfFull(handler);
      const layers = viewDimension === 'cube' || viewDimension === 'cube-array' ? 6 : 1;
      const requestedDim = viewDimension === '1d' ? '1d' : viewDimension === '3d' ? '3d' : '2d';
      const effectiveSampleCount = multisampled && requestedDim === '2d' && layers === 1 ? 4 : 1;
      // WebGPU requires RENDER_ATTACHMENT usage on all multisampled textures.
      const dummyUsage = isStorage
        ? GPU_TEXTURE_USAGE_STORAGE_BINDING
        : effectiveSampleCount > 1
          ? GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_RENDER_ATTACHMENT
          : GPU_TEXTURE_USAGE_TEXTURE_BINDING;
      const texture = handler.device.createTexture({
        size: { width: 1, height: 1, depthOrArrayLayers: layers },
        format,
        usage: dummyUsage,
        dimension: requestedDim,
        sampleCount: effectiveSampleCount,
      });
      const actualDummyDim = typeof texture.dimension === 'string' ? texture.dimension : requestedDim;
      const effectiveViewDim =
        viewDimension === '1d' && actualDummyDim === '2d'
          ? '2d'
          : actualDummyDim === '1d' && viewDimension !== '1d'
            ? '1d'
            : viewDimension;
      const view = texture.createView({ dimension: effectiveViewDim });
      entry = { view, texture };
      dummies.set(key, entry);
    }
    if (canUseLayoutCache) cacheLayoutDummy(handler, layoutEntry, dummies, entry, entry.view, 2);
    return entry.view;
  }

  function fallbackResourceForLayoutEntry(
    handler,
    layoutEntry,
    countSamplerFallback = true,
    ownerKey = ''
  ) {
    if (!layoutEntry) return null;
    if (layoutEntry.sampler) {
      const samplerKind = layoutEntry.sampler.type || 'filtering';
      const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
      if (fallbackSampler) {
        if (countSamplerFallback) handler.telemetry.fallbackSamplersBound += 1;
        return fallbackSampler;
      }
    }
    return handler._dummyResource(layoutEntry, ownerKey);
  }

  function buildAllDummyEntriesForLayout(handler, layoutEntries, layoutId = 0) {
    const fallbackEntries = [];
    for (let i = 0; i < layoutEntries.length; i += 1) {
      const le = layoutEntries[i];
      if (!le) continue;
      if (le.bindingArraySize >= 1) {
        for (let ai = 0; ai < le.bindingArraySize; ai += 1) {
          const slot = le.binding + ai;
          fallbackEntries.push({
            binding: slot,
            resource: handler._fallbackResourceForLayoutEntry(le, false, slot),
          });
        }
      } else {
        fallbackEntries.push({
          binding: le.binding,
          resource: handler._fallbackResourceForLayoutEntry(le, false, le.binding),
        });
      }
    }
    return fallbackEntries;
  }

  // ---- Bounded cached zero-padded CBV/storage buffer copies (#2221/#2226 parity) ----

  const MAX_PADDED_BUFFER_CACHE_ENTRIES = 256;
  const MAX_PADDED_BUFFER_BYTES = 1024 * 1024;
  const DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES = 32 * 1024 * 1024;
  const LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES = 16 * 1024 * 1024;
  const DEFAULT_PADDED_BUFFER_IDLE_FRAMES = 30;
  const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;

  function getHandlerCurrentFrame(handler) {
    const proc = handler && handler.processor;
    if (proc && typeof proc.frameCount === 'number' && Number.isFinite(proc.frameCount) && proc.frameCount >= 0) {
      return Math.floor(proc.frameCount);
    }
    if (handler && typeof handler._currentFrame === 'number' && Number.isFinite(handler._currentFrame) && handler._currentFrame >= 0) {
      return Math.floor(handler._currentFrame);
    }
    return 0;
  }

  function resolvePaddedBufferSoftBudgetBytes(handler) {
    if (
      handler &&
      typeof handler._paddedBufferSoftBudgetBytes === 'number' &&
      Number.isFinite(handler._paddedBufferSoftBudgetBytes) &&
      handler._paddedBufferSoftBudgetBytes >= 0
    ) {
      return Math.floor(handler._paddedBufferSoftBudgetBytes);
    }
    const proc = handler && handler.processor;
    const profile =
      (handler && typeof handler._memoryProfile === 'string' && handler._memoryProfile) ||
      (proc && typeof proc._memoryProfile === 'string' && proc._memoryProfile) ||
      (proc && typeof proc._perfProfileName === 'string' && proc._perfProfileName) ||
      '';
    if (profile) {
      const lower = profile.trim().toLowerCase();
      if (lower === 'low' || lower === 'low-ram' || lower === 'lowram' || lower === '16gb') {
        return LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES;
      }
    }
    return DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES;
  }

  function getRecordBytes(rec) {
    if (!rec) return 0;
    if (typeof rec.bytes === 'number' && rec.bytes > 0) return rec.bytes;
    if (typeof rec.paddedSize === 'number' && rec.paddedSize > 0) return rec.paddedSize;
    if (rec.buffer && typeof rec.buffer.size === 'number' && rec.buffer.size > 0) return rec.buffer.size;
    return 0;
  }

  function getPaddedBufferCacheBytes(handler) {
    if (!handler || typeof handler !== 'object') return 0;
    if (typeof handler._totalPaddedBytes === 'number' && Number.isFinite(handler._totalPaddedBytes)) {
      return Math.max(0, Math.floor(handler._totalPaddedBytes));
    }
    const cache = handler._paddedBufferCache;
    if (!(cache instanceof Map) || cache.size === 0) return 0;
    let total = 0;
    for (const rec of cache.values()) {
      total += getRecordBytes(rec);
    }
    handler._totalPaddedBytes = total;
    return total;
  }

  function adjustTotalPaddedBytes(handler, delta) {
    if (!handler || typeof handler !== 'object') return;
    const prev =
      typeof handler._totalPaddedBytes === 'number' && Number.isFinite(handler._totalPaddedBytes)
        ? handler._totalPaddedBytes
        : 0;
    const next = prev + delta;
    handler._totalPaddedBytes = next > 0 ? next : 0;
  }

  function retireOrDestroyPaddedBuffer(handler, paddedBuf, paddedSize) {
    if (!paddedBuf) return;
    markDestroyedDummyObject(handler, paddedBuf);
    if (paddedBuf.destroyed === true) return;
    const processor = handler && handler.processor;
    if (processor && typeof processor._retireOrDestroyGpuResource === 'function') {
      try {
        processor._retireOrDestroyGpuResource(paddedBuf, paddedSize || paddedBuf.size || 0);
        return;
      } catch (_) {
        // Fall back to direct destroy on mock processors.
      }
    }
    if (typeof paddedBuf.destroy === 'function') {
      try {
        paddedBuf.destroy();
      } catch (_) {
        // Ignore teardown errors on evicted/destroyed padded buffers.
      }
    }
  }

  function removePaddedBufferFromSourceIndex(handler, record) {
    const bySource = handler && handler._paddedBuffersBySourceId;
    if (!bySource || !record) return;
    const set = bySource.get(record.resourceId);
    if (!set) return;
    set.delete(record);
    if (set.size === 0) {
      bySource.delete(record.resourceId);
    }
  }

  function evictPaddedBuffersForSource(handler, resourceId) {
    const bySource = handler && handler._paddedBuffersBySourceId;
    if (!bySource || bySource.size === 0) return 0;
    const set = bySource.get(resourceId);
    if (!set || set.size === 0) return 0;
    bySource.delete(resourceId);
    const cache = handler._paddedBufferCache;
    let evicted = 0;
    for (const rec of set) {
      const recBytes = getRecordBytes(rec);
      const removedFromCache = Boolean(cache && rec.cacheKey !== undefined && cache.delete(rec.cacheKey));
      if (removedFromCache && recBytes > 0) {
        adjustTotalPaddedBytes(handler, -recBytes);
      }
      retireOrDestroyPaddedBuffer(handler, rec.buffer, recBytes);
      evicted += 1;
    }
    if (cache && cache.size === 0) {
      handler._totalPaddedBytes = 0;
    }
    return evicted;
  }

  /**
   * Losslessly evict idle cached zero-padded buffers not used in `currentFrame`.
   * Entries used in `currentFrame` (`rec.lastUsedFrame >= currentFrame`) are NEVER evicted.
   * Evicted buffers go through `retireOrDestroyPaddedBuffer` so in-flight GPU passes are safe.
   */
  function trimIdlePaddedBuffers(
    handler,
    currentFrame,
    maxIdleFrames = DEFAULT_PADDED_BUFFER_IDLE_FRAMES,
    targetBytes = 0
  ) {
    const cache = handler && handler._paddedBufferCache;
    if (!(cache instanceof Map) || cache.size === 0) {
      if (handler && typeof handler === 'object') handler._totalPaddedBytes = 0;
      return { reclaimedCount: 0, reclaimedBytes: 0, remainingBytes: 0 };
    }
    const frame =
      typeof currentFrame === 'number' && Number.isFinite(currentFrame)
        ? Math.floor(currentFrame)
        : getHandlerCurrentFrame(handler);
    const idleThreshold =
      typeof maxIdleFrames === 'number' && Number.isFinite(maxIdleFrames) && maxIdleFrames >= 0
        ? Math.floor(maxIdleFrames)
        : DEFAULT_PADDED_BUFFER_IDLE_FRAMES;
    const target =
      typeof targetBytes === 'number' && Number.isFinite(targetBytes) && targetBytes >= 0
        ? Math.floor(targetBytes)
        : 0;
    let totalBytes = getPaddedBufferCacheBytes(handler);
    let reclaimedCount = 0;
    let reclaimedBytes = 0;

    for (const [key, rec] of cache) {
      const recBytes = getRecordBytes(rec);
      const buf = rec && rec.buffer ? rec.buffer : rec;
      if (!buf || buf.destroyed === true) {
        cache.delete(key);
        if (rec && rec.resourceId !== undefined) removePaddedBufferFromSourceIndex(handler, rec);
        totalBytes = Math.max(0, totalBytes - recBytes);
        handler._totalPaddedBytes = totalBytes;
        continue;
      }
      if (totalBytes <= target) break;
      const lastUsed = rec && typeof rec.lastUsedFrame === 'number' ? rec.lastUsedFrame : 0;
      const age = frame - lastUsed;
      if (age <= 0 || age < idleThreshold) continue;
      cache.delete(key);
      if (rec && rec.resourceId !== undefined) removePaddedBufferFromSourceIndex(handler, rec);
      totalBytes = Math.max(0, totalBytes - recBytes);
      handler._totalPaddedBytes = totalBytes;
      retireOrDestroyPaddedBuffer(handler, buf, recBytes);
      reclaimedCount += 1;
      reclaimedBytes += recBytes;
    }
    if (cache.size === 0) {
      handler._totalPaddedBytes = 0;
      totalBytes = 0;
    }
    return { reclaimedCount, reclaimedBytes, remainingBytes: totalBytes };
  }

  function syncPaddedBuffersForWrite(handler, processor, resourceId, dstOffset, data) {
    const bySource = handler && handler._paddedBuffersBySourceId;
    if (!bySource || bySource.size === 0) return 0;
    const set = bySource.get(resourceId);
    if (!set || set.size === 0) return 0;
    const dataLen = data && typeof data.byteLength === 'number' ? data.byteLength : 0;
    if (dataLen <= 0) return 0;
    const writeEnd = dstOffset + dataLen;
    let synced = 0;
    for (const rec of set) {
      const twin = rec.buffer;
      if (!twin || twin.destroyed === true) continue;
      const twinStart = rec.srcOffset;
      const twinEnd = twinStart + rec.paddedSize;
      const ovStart = dstOffset > twinStart ? dstOffset : twinStart;
      const ovEnd = writeEnd < twinEnd ? writeEnd : twinEnd;
      if (ovEnd <= ovStart) continue;
      const twinDstOffset = ovStart - twinStart;
      if (twinDstOffset % 4 !== 0) continue;
      const slice =
        ovStart === dstOffset && ovEnd === writeEnd
          ? data
          : data.subarray(ovStart - dstOffset, ovEnd - dstOffset);
      if (processor._stagingHelper && typeof processor._stagingHelper.writeBuffer === 'function') {
        processor._stagingHelper.writeBuffer(processor, twin, twinDstOffset, slice);
      } else if (
        processor._resourceOps &&
        typeof processor._resourceOps._writeBufferChunkedDirect === 'function'
      ) {
        processor._resourceOps._writeBufferChunkedDirect(processor, twin, twinDstOffset, slice);
      } else if (
        processor.device &&
        processor.device.queue &&
        typeof processor.device.queue.writeBuffer === 'function'
      ) {
        processor.device.queue.writeBuffer(twin, twinDstOffset, slice);
      } else {
        continue;
      }
      synced += 1;
    }
    if (synced > 0 && handler.telemetry) {
      handler.telemetry.paddedBufferWriteSyncs =
        (handler.telemetry.paddedBufferWriteSyncs || 0) + synced;
    }
    return synced;
  }

  function acquireZeroPaddedBufferCopy(handler, resourceId, srcBuffer, srcUsage, bufOffset, copyBytes, neededMin) {
    if (!handler || !handler.device || typeof handler.device.createBuffer !== 'function') {
      return null;
    }
    if (neededMin <= 0 || neededMin > MAX_PADDED_BUFFER_BYTES) {
      return null;
    }
    const processor = handler.processor;
    const canCopyFromSrc = Boolean(
      srcBuffer &&
        srcBuffer.destroyed !== true &&
        (typeof srcUsage !== 'number' || (srcUsage & GPU_BUFFER_USAGE_COPY_SRC) !== 0)
    );
    const alignedCopy = Math.floor(Math.max(0, copyBytes) / 4) * 4;
    const canOffsetCopy = alignedCopy > 0 && bufOffset % 4 === 0;
    const psEncoder =
      processor &&
      processor._presentState &&
      processor._presentState.encoder &&
      !processor._presentState.activePass &&
      typeof processor._presentState.encoder.copyBufferToBuffer === 'function'
        ? processor._presentState.encoder
        : null;
    const encoder =
      canCopyFromSrc && canOffsetCopy
        ? psEncoder ||
          (processor && typeof processor._ensurePendingEncoder === 'function'
            ? processor._ensurePendingEncoder()
            : null)
        : null;
    const paddedSize = Math.max(16, Math.ceil(neededMin / 16) * 16);
    const cache = handler._paddedBufferCache;
    const bySource = handler._paddedBuffersBySourceId;
    // Anonymous (resourceId <= 0) sources get a size-scoped key and are never indexed by source id,
    // so they cannot collide with (or be evicted/synced as) a real guest resource.
    const keyResourceId =
      resourceId > 0 ? resourceId : `anon:${(srcBuffer && srcBuffer.size) || 0}`;
    const cacheKey = `${keyResourceId}:${bufOffset}:${paddedSize}`;
    const currentFrame = getHandlerCurrentFrame(handler);
    let existing = cache ? cache.get(cacheKey) : undefined;
    let paddedBuf = existing && existing.buffer ? existing.buffer : existing;
    if (paddedBuf && paddedBuf.destroyed !== true) {
      if (existing && typeof existing === 'object') {
        existing.lastUsedFrame = currentFrame;
      }
      if (cache && cache.size > 1) {
        cache.delete(cacheKey);
        cache.set(cacheKey, existing);
      }
    } else {
      if (existing && cache) {
        cache.delete(cacheKey);
        adjustTotalPaddedBytes(handler, -getRecordBytes(existing));
        if (existing.resourceId !== undefined) {
          removePaddedBufferFromSourceIndex(handler, existing);
        }
      }
      try {
        paddedBuf = handler.device.createBuffer({
          size: paddedSize,
          usage: GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
        });
      } catch (_) {
        return null;
      }
      if (!paddedBuf) return null;
      const record = {
        buffer: paddedBuf,
        resourceId,
        srcOffset: bufOffset,
        paddedSize,
        bytes: paddedSize,
        cacheKey,
        lastUsedFrame: currentFrame,
      };
      if (cache) {
        cache.set(cacheKey, record);
        adjustTotalPaddedBytes(handler, paddedSize);
        if (bySource && resourceId > 0) {
          let srcSet = bySource.get(resourceId);
          if (!srcSet) {
            srcSet = new Set();
            bySource.set(resourceId, srcSet);
          }
          srcSet.add(record);
        }
        while (cache.size > MAX_PADDED_BUFFER_CACHE_ENTRIES) {
          const oldestKey = cache.keys().next().value;
          if (oldestKey === undefined) break;
          const oldestRec = cache.get(oldestKey);
          cache.delete(oldestKey);
          const oldestBytes = getRecordBytes(oldestRec);
          if (oldestBytes > 0) adjustTotalPaddedBytes(handler, -oldestBytes);
          if (oldestRec && oldestRec.resourceId !== undefined) {
            removePaddedBufferFromSourceIndex(handler, oldestRec);
          }
          const oldestBuf = oldestRec && oldestRec.buffer ? oldestRec.buffer : oldestRec;
          retireOrDestroyPaddedBuffer(handler, oldestBuf, oldestBytes);
        }
        const softBudget = resolvePaddedBufferSoftBudgetBytes(handler);
        if (getPaddedBufferCacheBytes(handler) > softBudget) {
          for (const [k, rec] of cache) {
            if (getPaddedBufferCacheBytes(handler) <= softBudget) break;
            if (rec === record) continue;
            const recFrame = rec && typeof rec.lastUsedFrame === 'number' ? rec.lastUsedFrame : -1;
            if (recFrame >= currentFrame) continue;
            cache.delete(k);
            const recBytes = getRecordBytes(rec);
            if (recBytes > 0) adjustTotalPaddedBytes(handler, -recBytes);
            if (rec && rec.resourceId !== undefined) {
              removePaddedBufferFromSourceIndex(handler, rec);
            }
            const recBuf = rec && rec.buffer ? rec.buffer : rec;
            retireOrDestroyPaddedBuffer(handler, recBuf, recBytes);
          }
        }
      }
    }
    if (canCopyFromSrc && canOffsetCopy && encoder && typeof encoder.copyBufferToBuffer === 'function') {
      try {
        encoder.copyBufferToBuffer(srcBuffer, bufOffset, paddedBuf, 0, alignedCopy);
        if (processor && encoder === processor._pendingEncoder) {
          processor._hasPendingUploadCommands = true;
        }
      } catch (_) {
        return null;
      }
    } else if (
      resourceId > 0 &&
      canOffsetCopy &&
      processor &&
      processor.replayShadows &&
      typeof processor.replayShadows.get === 'function'
    ) {
      // Source buffer lacks COPY_SRC (e.g. uniform-only buffer): seed the zero-padded buffer
      // from CPU replay shadow bytes when available; subsequent WriteBuffer calls mirror live.
      try {
        const shadow = processor.replayShadows.get(resourceId);
        const shadowBytes = shadow instanceof Uint8Array ? shadow : shadow && shadow.data;
        if (shadowBytes && shadowBytes.byteLength > bufOffset) {
          const avail = Math.min(alignedCopy, shadowBytes.byteLength - bufOffset);
          const alignedAvail = Math.floor(avail / 4) * 4;
          if (alignedAvail > 0) {
            const slice = shadowBytes.subarray(bufOffset, bufOffset + alignedAvail);
            if (processor._stagingHelper && typeof processor._stagingHelper.writeBuffer === 'function') {
              processor._stagingHelper.writeBuffer(processor, paddedBuf, 0, slice);
            } else if (
              processor._resourceOps &&
              typeof processor._resourceOps._writeBufferChunkedDirect === 'function'
            ) {
              processor._resourceOps._writeBufferChunkedDirect(processor, paddedBuf, 0, slice);
            } else if (
              processor.device &&
              processor.device.queue &&
              typeof processor.device.queue.writeBuffer === 'function'
            ) {
              processor.device.queue.writeBuffer(paddedBuf, 0, slice);
            }
          }
        }
      } catch (_) {
        // Non-fatal: zero-initialized padded buffer remains valid and receives future writes.
      }
    }
    return paddedBuf;
  }

  const exportedApi = Object.freeze({
    OVER_LIMIT_REMAP_SENTINEL,
    DUMMY_SAMPLE_TYPE_FORMAT,
    DEFAULT_MAX_DUMMIES,
    MAX_PADDED_BUFFER_CACHE_ENTRIES,
    MAX_PADDED_BUFFER_BYTES,
    DEFAULT_PADDED_BUFFER_SOFT_BUDGET_BYTES,
    LOW_RAM_PADDED_BUFFER_SOFT_BUDGET_BYTES,
    DEFAULT_PADDED_BUFFER_IDLE_FRAMES,
    GPU_BUFFER_USAGE_COPY_SRC,
    resolvePaddedBufferSoftBudgetBytes,
    getPaddedBufferCacheBytes,
    classifyIntegerTextureSampleType,
    getLayoutGuards,
    readU64Offset,
    readU64SizeClamped,
    internTextureViewDesc,
    cloneCleanViewDesc,
    createBindGroupDescEntry,
    BindGroupEntryPoolCtor,
    getCachedDeviceBufferLimits,
    extractStorageDummySlotOrdinal,
    destroyDummyEntry,
    copyViewDescWithOverrides,
    gpuObjectId,
    isBufferBindingResource,
    isNonBufferBindingResource,
    isSamplerResource,
    isTextureViewResource,
    isRtArenaBinding,
    markDestroyedDummyObject,
    isMarkedDestroyedObject,
    resolveTextureTwins,
    unwrapTwinView,
    resolveTwinFormat,
    resolveTwinSampleType,
    isTwinCompatibleWithExpectedSampleType,
    resolveRemapTextureViewForSampleType,
    evictOldestDummyIfFull,
    countBindGroupFallback,
    dummyResource,
    fallbackResourceForLayoutEntry,
    buildAllDummyEntriesForLayout,
    retireOrDestroyPaddedBuffer,
    removePaddedBufferFromSourceIndex,
    evictPaddedBuffersForSource,
    trimIdlePaddedBuffers,
    syncPaddedBuffersForWrite,
    acquireZeroPaddedBufferCopy,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupFallbackResources = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupFallbackResources = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
