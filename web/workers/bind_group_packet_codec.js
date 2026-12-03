// Cohesive binary packet decoders, descriptor normalizers, auto-layout remapping,
// PresentX bind-group caching, and fallback resource synthesis for CreateBindGroupLayout,
// CreatePipelineLayout, CreateBindGroup2, SetBindGroup2, and CreateSampler2 packets
// extracted from web/workers/render_state_packets.js (Issue #2370).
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

  let pipelineCodecRef = null;
  function getPipelineCodec() {
    if (pipelineCodecRef) return pipelineCodecRef;
    pipelineCodecRef = resolveSiblingModule(
      'PlayGta6PipelinePacketCodec',
      './pipeline_packet_codec.js'
    );
    return pipelineCodecRef;
  }

  let wgslCompatRef = null;
  function getWgslCompat() {
    if (wgslCompatRef) return wgslCompatRef;
    wgslCompatRef = resolveSiblingModule('PlayGta6WgslCompat', './wgsl_compat.js');
    return wgslCompatRef;
  }

  const {
    BIND_RESOURCE_TYPE,
    SWAPCHAIN_TEXTURE_ID,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
    DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE,
    DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_TEXTURE_VIEW_DESC,
    deviceHasFeature,
    getDeviceLimit,
    isCombinedDepthStencilFormat,
    isFloat32TextureFormat,
    isMultisampleSupported,
    resolveEffectiveViewFormat,
    isTextureSampleTypeCompatible,
    isStorageAccessCompatible,
    isSamplerFilteringDesc,
  } = enums;

  const {
    createMonomorphicTextureViewDesc,
    decodeSetBindGroup2Packet,
    decodeSampler2Packet,
    decodeTextureViewDesc,
    decodeBindGroupLayoutEntry,
    sanitizeSamplerDescriptor,
    normalizeDynamicOffsets,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
  } = passCodec;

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
    }
    if (overrides) {
      if (overrides.format !== undefined) out.format = overrides.format;
      if (overrides.dimension !== undefined) out.dimension = overrides.dimension;
      if (overrides.aspect !== undefined) out.aspect = overrides.aspect;
      if (overrides.baseMipLevel !== undefined) out.baseMipLevel = overrides.baseMipLevel;
      if (overrides.mipLevelCount !== undefined) out.mipLevelCount = overrides.mipLevelCount;
      if (overrides.baseArrayLayer !== undefined) out.baseArrayLayer = overrides.baseArrayLayer;
      if (overrides.arrayLayerCount !== undefined) out.arrayLayerCount = overrides.arrayLayerCount;
    }
    return out;
  }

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
  const OVER_LIMIT_REMAP_SENTINEL = Object.freeze({ overLimit: true });
  const DUMMY_SAMPLE_TYPE_FORMAT = Object.freeze({
    float: 'rgba8unorm',
    'unfilterable-float': 'r32float',
    depth: 'depth32float',
    sint: 'rgba8sint',
    uint: 'rgba8uint',
  });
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
  const _scratchPipelineGroupEntries = [];

  const _gpuObjectIds = new WeakMap();
  let _nextGpuObjectId = 1;

  function gpuObjectId(obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = _gpuObjectIds.get(obj);
    if (id === undefined) {
      id = _nextGpuObjectId;
      _nextGpuObjectId += 1;
      _gpuObjectIds.set(obj, id);
    }
    return id;
  }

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

  function extractBindingMinSize(entry) {
    if (!entry || typeof entry !== 'object') return 0;
    let best = 0;
    const e0 = entry.minBindingSize;
    const e1 = entry.minBindingSizeBytes;
    const e2 = entry.min_binding_size_bytes;
    const e3 = entry.min_binding_size;
    if (typeof e0 === 'number' && Number.isFinite(e0) && e0 > best) best = Math.floor(e0);
    if (typeof e1 === 'number' && Number.isFinite(e1) && e1 > best) best = Math.floor(e1);
    if (typeof e2 === 'number' && Number.isFinite(e2) && e2 > best) best = Math.floor(e2);
    if (typeof e3 === 'number' && Number.isFinite(e3) && e3 > best) best = Math.floor(e3);
    const buf = entry.buffer;
    if (buf && typeof buf === 'object') {
      const b0 = buf.minBindingSize;
      const b1 = buf.minBindingSizeBytes;
      const b2 = buf.min_binding_size_bytes;
      const b3 = buf.min_binding_size;
      if (typeof b0 === 'number' && Number.isFinite(b0) && b0 > best) best = Math.floor(b0);
      if (typeof b1 === 'number' && Number.isFinite(b1) && b1 > best) best = Math.floor(b1);
      if (typeof b2 === 'number' && Number.isFinite(b2) && b2 > best) best = Math.floor(b2);
      if (typeof b3 === 'number' && Number.isFinite(b3) && b3 > best) best = Math.floor(b3);
    }
    return best;
  }

  function synthLayoutEntryForWgslBinding(b) {
    if (!b) return null;
    const parsedMin = extractBindingMinSize(b);
    const align = b.kind === 'uniform' ? 16 : 4;
    const minBuf =
      parsedMin > 4096
        ? Math.ceil(parsedMin / align) * align
        : 4096;
    if (b.kind === 'uniform') {
      return {
        binding: b.binding,
        buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'read-only-storage') {
      return {
        binding: b.binding,
        buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'storage') {
      return {
        binding: b.binding,
        buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: minBuf },
      };
    }
    if (b.kind === 'sampler') {
      return {
        binding: b.binding,
        sampler: { type: b.comparison ? 'comparison' : 'filtering' },
      };
    }
    if (b.kind === 'storage-texture') {
      return {
        binding: b.binding,
        storageTexture: {
          access: b.storageAccess || b.access || 'write-only',
          format: b.storageFormat || 'rgba8unorm',
          viewDimension: b.viewDimension || '2d',
        },
      };
    }
    return {
      binding: b.binding,
      texture: {
        sampleType: b.sampleType || 'float',
        viewDimension: b.viewDimension || '2d',
        multisampled: Boolean(b.multisampled),
      },
    };
  }

  // ---- Destroyed-object tracking & remapped bind-group LRU cache + secondary indexes ----

  function markDestroyedDummyObject(handler, obj) {
    if (!handler || !obj || (typeof obj !== 'object' && typeof obj !== 'function')) return;
    if (!handler._destroyedDummyObjects) {
      handler._destroyedDummyObjects = new WeakSet();
    }
    handler._destroyedDummyObjects.add(obj);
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
      return false;
    }
    if (deps.layout && (deps.layout.destroyed === true || isMarkedDestroyedObject(handler, deps.layout))) {
      return false;
    }
    const proc = handler.processor;
    const texIds = deps.texIds;
    if (texIds !== null) {
      const texObjs = deps.texObjs;
      const textures = proc && proc.textures;
      for (let i = 0; i < texIds.length; i += 1) {
        const obj = texObjs[i];
        if (!obj || obj.destroyed === true) return false;
        if (textures && textures.get(texIds[i]) !== obj) return false;
      }
    }
    const bufIds = deps.bufIds;
    if (bufIds !== null) {
      const bufObjs = deps.bufObjs;
      const buffers = proc && proc.buffers;
      for (let i = 0; i < bufIds.length; i += 1) {
        const obj = bufObjs[i];
        if (!obj || obj.destroyed === true) return false;
        if (buffers && buffers.get(bufIds[i]) !== obj) return false;
      }
    }
    const smpIds = deps.smpIds;
    if (smpIds !== null) {
      const smpObjs = deps.smpObjs;
      const samplers = proc && proc.samplers;
      for (let i = 0; i < smpIds.length; i += 1) {
        const obj = smpObjs[i];
        if (!obj || obj.destroyed === true) return false;
        if (samplers && samplers.get(smpIds[i]) !== obj) return false;
      }
    }
    const extraObjs = deps.extraObjs;
    if (extraObjs !== null) {
      const destroyedSet = handler._destroyedDummyObjects || null;
      for (let i = 0; i < extraObjs.length; i += 1) {
        const obj = extraObjs[i];
        if (!obj || obj.destroyed === true) return false;
        if (obj.buffer && obj.buffer.destroyed === true) return false;
        if (obj.texture && obj.texture.destroyed === true) return false;
        if (destroyedSet !== null) {
          if (destroyedSet.has(obj)) return false;
          if (obj.buffer && destroyedSet.has(obj.buffer)) return false;
          if (obj.texture && destroyedSet.has(obj.texture)) return false;
        }
      }
    }
    return true;
  }

  function evictStaleRemappedBgKey(handler, cacheKey) {
    if (handler._lastRemappedBgKey === cacheKey) handler._lastRemappedBgKey = null;
    handler.remappedBindGroups.delete(cacheKey);
    handler._removeRemappedBgFromBindGroupIndex(cacheKey);
    handler._removeRemappedBgFromPipelineIndex(cacheKey);
    unlinkRemappedBgResourceDeps(handler, cacheKey, -1);
    if (handler._remapFastIndex) {
      handler._remapFastIndex.deleteByCacheKey(cacheKey);
    }
  }

  function invalidateRemappedBindGroupsForResourceOnly(handler, resourceId) {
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
      handler.remappedBindGroups.delete(key);
      handler._removeRemappedBgFromBindGroupIndex(key);
      unlinkRemappedBgResourceDeps(handler, key, -1);
    }
  }

  function invalidateRemappedBindGroupsForBindGroup(handler, bindGroupId) {
    syncRemappedBgResourceIndexes(handler);
    if (handler.remappedBindGroups.size === 0) return;
    const fastIdx = handler._remapFastIndex || null;
    const keys = handler._remappedBgByBindGroupId.get(bindGroupId);
    if (keys) {
      handler._remappedBgByBindGroupId.delete(bindGroupId);
      for (const key of keys) {
        if (handler._lastRemappedBgKey === key) handler._lastRemappedBgKey = null;
        handler.remappedBindGroups.delete(key);
        handler._removeRemappedBgFromPipelineIndex(key);
        unlinkRemappedBgResourceDeps(handler, key, -1);
        if (fastIdx) fastIdx.deleteByCacheKey(key);
      }
    }
    // Also evict any remapped bind groups referencing `bindGroupId` as a backing texture,
    // buffer, sampler, or layout (called by RenderStatePackets.destroyResource for all IDs).
    invalidateRemappedBindGroupsForResourceOnly(handler, bindGroupId);
  }

  // LRU insert: re-inserting moves the key to the most-recently-used end; the oldest entries are
  // evicted once the cache exceeds remappedBindGroupCacheLimit.
  function cacheRemappedBindGroup(handler, cacheKey, bindGroup, pipelineKey, bindGroupId) {
    syncRemappedBgResourceIndexes(handler);
    const existed = handler.remappedBindGroups.has(cacheKey);
    if (existed) {
      if (
        handler._lastRemappedBgKey === cacheKey &&
        handler.remappedBindGroups.get(cacheKey) === bindGroup
      ) {
        return;
      }
      handler.remappedBindGroups.delete(cacheKey);
    }
    handler.remappedBindGroups.set(cacheKey, bindGroup);
    handler._lastRemappedBgKey = cacheKey;
    if (!existed) {
      handler._addRemappedBgIndexes(cacheKey, pipelineKey, bindGroupId);
    }
    const fastIdx = handler._remapFastIndex || null;
    if (
      fastIdx &&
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
    while (handler.remappedBindGroups.size > handler.remappedBindGroupCacheLimit) {
      const oldest = handler.remappedBindGroups.keys().next().value;
      if (handler._lastRemappedBgKey === oldest) handler._lastRemappedBgKey = null;
      handler.remappedBindGroups.delete(oldest);
      handler._removeRemappedBgFromBindGroupIndex(oldest);
      handler._removeRemappedBgFromPipelineIndex(oldest);
      unlinkRemappedBgResourceDeps(handler, oldest, -1);
      if (fastIdx) fastIdx.deleteByCacheKey(oldest);
      handler.telemetry.remappedBindGroupEvictions += 1;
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
    while (handler.presentxBindGroupCache.size > handler.presentxBindGroupCacheLimit) {
      const oldest = handler.presentxBindGroupCache.keys().next().value;
      if (handler._lastPresentXCacheKey === oldest) handler._lastPresentXCacheKey = null;
      handler.presentxBindGroupCache.delete(oldest);
    }
  }

  function invalidatePresentXCacheForResource(handler, resourceId) {
    if (handler.presentxBindGroupCache.size === 0) return 0;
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
    const viewDescKey = buildTextureViewKey(baseViewDesc);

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
    const cacheKey = `px:${planeTextureId}:${texGen}:${resolvedViewFormat}:${viewDescKey}:s=${gpuObjectId(
      samplerObj
    )}:p=${gpuObjectId(pipelineObj)}:l=${gpuObjectId(bindGroupLayout)}:b=${textureBinding},${samplerBinding}`;

    const cached = handler.presentxBindGroupCache.get(cacheKey);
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
      cached.pipeline === (pipelineObj || null)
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
      pipeline: pipelineObj || null,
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
    if (!layout) handler._packetError = `unknown pipeline layout ${layoutId}`;
    return layout || null;
  }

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
              isTextureSampleTypeCompatible(r.textureFormat, 'float', handler.device))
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
      remapped._aliasDesc =
        remappedAliasDesc ||
        buildRemappedAliasDesc(effectiveBgId, autoBgl, wgslBindings, null, true);
      if (remapSampleTypeDummies && remapped._aliasDesc) {
        remapped._aliasDesc.sampleTypeDummies = remapSampleTypeDummies;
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

  function extractReflectionGroupMinSizes(stageRefl, targetGroup, outMap) {
    if (!stageRefl || typeof stageRefl !== 'object') return;
    const groupLists =
      (Array.isArray(stageRefl.bindGroupLayouts) && stageRefl.bindGroupLayouts) ||
      (Array.isArray(stageRefl.groupLayouts) && stageRefl.groupLayouts) ||
      (Array.isArray(stageRefl.group_layouts) && stageRefl.group_layouts) ||
      null;
    if (groupLists && groupLists.length > 0) {
      let entries = null;
      for (let i = 0; i < groupLists.length; i += 1) {
        const item = groupLists[i];
        if (Array.isArray(item) && i === targetGroup) {
          entries = item;
          break;
        }
        if (
          item &&
          typeof item === 'object' &&
          Array.isArray(item.entries) &&
          (item.group === targetGroup || (item.group === undefined && i === targetGroup))
        ) {
          entries = item.entries;
          break;
        }
      }
      if (entries) {
        for (let i = 0; i < entries.length; i += 1) {
          const le = entries[i];
          if (!le || !Number.isInteger(le.binding)) continue;
          const buf = le.buffer;
          if (!buf || typeof buf !== 'object') continue;
          const minBytes = extractBindingMinSize(le);
          if (minBytes > 0) {
            const prev = outMap.get(le.binding) || 0;
            if (minBytes > prev) outMap.set(le.binding, minBytes);
          }
        }
      }
    }
    if (Array.isArray(stageRefl.bindings)) {
      for (let i = 0; i < stageRefl.bindings.length; i += 1) {
        const b = stageRefl.bindings[i];
        if (!b || !Number.isInteger(b.binding)) continue;
        const g = b.group !== undefined ? b.group : 0;
        if (g !== targetGroup) continue;
        const minBytes = extractBindingMinSize(b);
        if (minBytes > 0) {
          const prev = outMap.get(b.binding) || 0;
          if (minBytes > prev) outMap.set(b.binding, minBytes);
        }
      }
    }
  }

  // ---- WGSL comment/string stripping, type layout sizing, & entry-point static reachability ----

  const MAX_WGSL_ANALYSIS_CACHE_ENTRIES = 256;
  const MAX_WGSL_ANALYSIS_CACHE_CHARS = 262144;
  const _wgslModuleInfoCache = new Map();
  const _wgslReachableCache = new Map();
  const _wgslMinSizesByGroupCache = new Map();

  function _getBoundedWgslCache(cache, key) {
    if (!cache.has(key)) return undefined;
    const val = cache.get(key);
    if (cache.size > 1) {
      cache.delete(key);
      cache.set(key, val);
    }
    return val;
  }

  function _setBoundedWgslCache(cache, key, val) {
    if (cache.has(key)) cache.delete(key);
    cache.set(key, val);
    while (cache.size > MAX_WGSL_ANALYSIS_CACHE_ENTRIES) {
      const oldest = cache.keys().next().value;
      if (oldest === undefined) break;
      cache.delete(oldest);
    }
  }

  function isWgslWsCode(c) {
    return c === 32 || c === 9 || c === 10 || c === 13 || c === 12;
  }

  function isWgslDigitCode(c) {
    return c >= 48 && c <= 57;
  }

  function isWgslIdentStartCode(c) {
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
  }

  function isWgslIdentCharCode(c) {
    return (
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      (c >= 48 && c <= 57) ||
      c === 95
    );
  }

  function skipWgslWs(src, pos, len) {
    let i = pos;
    while (i < len && isWgslWsCode(src.charCodeAt(i))) i += 1;
    return i;
  }

  function skipWgslBalanced(src, openIdx, openCode, closeCode) {
    const len = src.length;
    if (openIdx < 0 || openIdx >= len || src.charCodeAt(openIdx) !== openCode) return -1;
    let depth = 1;
    let i = openIdx + 1;
    while (i < len && depth > 0) {
      const c = src.charCodeAt(i);
      if (c === openCode) depth += 1;
      else if (c === closeCode) {
        depth -= 1;
        if (depth === 0) return i;
      }
      i += 1;
    }
    return -1;
  }

  // Strips // line comments, nested /* ... */ block comments, and "..." / '...' string literals
  // in a single linear O(N) pass so comments/strings never create false binding or call references.
  function stripWgslCommentsAndStrings(src) {
    if (typeof src !== 'string' || src.length === 0) return '';
    if (src.indexOf('/') === -1 && src.indexOf('"') === -1 && src.indexOf("'") === -1) {
      return src;
    }
    const len = src.length;
    let out = '';
    let chunkStart = 0;
    let i = 0;
    while (i < len) {
      const c = src.charCodeAt(i);
      if (c === 47 /* '/' */ && i + 1 < len) {
        const next = src.charCodeAt(i + 1);
        if (next === 47 /* '//' */) {
          if (i > chunkStart) out += src.slice(chunkStart, i);
          i += 2;
          while (i < len && src.charCodeAt(i) !== 10 /* '\n' */) i += 1;
          out += ' ';
          chunkStart = i;
          continue;
        }
        if (next === 42 /* '/*' */) {
          if (i > chunkStart) out += src.slice(chunkStart, i);
          let depth = 1;
          i += 2;
          while (i < len && depth > 0) {
            const a = src.charCodeAt(i);
            if (a === 47 && i + 1 < len && src.charCodeAt(i + 1) === 42) {
              depth += 1;
              i += 2;
              continue;
            }
            if (a === 42 && i + 1 < len && src.charCodeAt(i + 1) === 47) {
              depth -= 1;
              i += 2;
              continue;
            }
            i += 1;
          }
          out += ' ';
          chunkStart = i;
          continue;
        }
      } else if (c === 34 /* '"' */ || c === 39 /* "'" */) {
        const quote = c;
        if (i > chunkStart) out += src.slice(chunkStart, i);
        i += 1;
        while (i < len) {
          const ch = src.charCodeAt(i);
          if (ch === 92 /* '\\' */ && i + 1 < len) {
            i += 2;
            continue;
          }
          if (ch === quote) {
            i += 1;
            break;
          }
          if (ch === 10 /* '\n' */) break;
          i += 1;
        }
        out += ' ';
        chunkStart = i;
        continue;
      }
      i += 1;
    }
    if (chunkStart === 0) return src;
    if (chunkStart < len) out += src.slice(chunkStart);
    return out;
  }

  function roundUpWgslAlign(val, align) {
    if (align <= 1) return val;
    const rem = val % align;
    return rem === 0 ? val : val + (align - rem);
  }

  function splitWgslTopLevelCommas(text) {
    const parts = [];
    let angle = 0;
    let paren = 0;
    let bracket = 0;
    let brace = 0;
    let start = 0;
    for (let i = 0; i < text.length; i += 1) {
      const c = text.charCodeAt(i);
      if (c === 60) angle += 1;
      else if (c === 62) { if (angle > 0) angle -= 1; }
      else if (c === 40) paren += 1;
      else if (c === 41) { if (paren > 0) paren -= 1; }
      else if (c === 91) bracket += 1;
      else if (c === 93) { if (bracket > 0) bracket -= 1; }
      else if (c === 123) brace += 1;
      else if (c === 125) { if (brace > 0) brace -= 1; }
      else if (c === 44 && angle === 0 && paren === 0 && bracket === 0 && brace === 0) {
        parts.push(text.slice(start, i).trim());
        start = i + 1;
      }
    }
    const tail = text.slice(start).trim();
    if (tail.length > 0) parts.push(tail);
    return parts;
  }

  function parseWgslIntExpr(expr, constMap, depth) {
    if (depth > 8 || typeof expr !== 'string') return null;
    let s = expr.trim();
    if (!s) return null;
    while (s.startsWith('(') && s.endsWith(')') && skipWgslBalanced(s, 0, 40, 41) === s.length - 1) {
      s = s.slice(1, -1).trim();
    }
    if (!s) return null;
    const litMatch = /^(?:0[xX]([0-9a-fA-F]+)|(\d+))[ui]?$/.exec(s);
    if (litMatch) {
      const val =
        litMatch[1] !== undefined ? parseInt(litMatch[1], 16) : parseInt(litMatch[2], 10);
      return Number.isSafeInteger(val) ? val : null;
    }
    if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(s)) {
      if (constMap && constMap.has(s)) {
        return parseWgslIntExpr(constMap.get(s), constMap, depth + 1);
      }
      return null;
    }
    // Simple top-level binary integer expressions: + / - then * / / then << / >>.
    let paren = 0;
    let addIdx = -1;
    let addOp = '';
    let mulIdx = -1;
    let mulOp = '';
    let shiftIdx = -1;
    let shiftOp = '';
    for (let i = 0; i < s.length; i += 1) {
      const ch = s.charCodeAt(i);
      if (ch === 40) paren += 1;
      else if (ch === 41) { if (paren > 0) paren -= 1; }
      else if (paren === 0 && i > 0) {
        if (ch === 43 || ch === 45) {
          addIdx = i;
          addOp = s[i];
        } else if (ch === 42 || ch === 47) {
          mulIdx = i;
          mulOp = s[i];
        } else if ((ch === 60 || ch === 62) && i + 1 < s.length && s.charCodeAt(i + 1) === ch) {
          shiftIdx = i;
          shiftOp = s.slice(i, i + 2);
          i += 1;
        }
      }
    }
    if (addIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, addIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(addIdx + 1), constMap, depth + 1);
      if (l === null || r === null) return null;
      return addOp === '+' ? l + r : l - r;
    }
    if (shiftIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, shiftIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(shiftIdx + 2), constMap, depth + 1);
      if (l === null || r === null || r < 0 || r > 30) return null;
      return shiftOp === '<<' ? l * Math.pow(2, r) : Math.floor(l / Math.pow(2, r));
    }
    if (mulIdx > 0) {
      const l = parseWgslIntExpr(s.slice(0, mulIdx), constMap, depth + 1);
      const r = parseWgslIntExpr(s.slice(mulIdx + 1), constMap, depth + 1);
      if (l === null || r === null) return null;
      if (mulOp === '*') return l * r;
      return r !== 0 ? Math.trunc(l / r) : null;
    }
    return null;
  }

  // Accurate WGSL type { size, align } resolver supporting scalars, vectors (including vec3
  // align=16 and shorthand vec4f/u/i/h), matrices, nested structs with @align/@size,
  // fixed/runtime arrays with balanced comma splitting, alias chains, and const lengths.
  function resolveWgslTypeLayout(typeRaw, structMap, aliasMap, constMap, depth, inUniformSpace) {
    if (depth > 16 || typeof typeRaw !== 'string') return null;
    const t = typeRaw.trim();
    if (!t) return null;
    if (
      t === 'f32' ||
      t === 'i32' ||
      t === 'u32' ||
      t === 'bool' ||
      t === 'atomic<u32>' ||
      t === 'atomic<i32>'
    ) {
      return { size: 4, align: 4 };
    }
    if (t === 'f16') return { size: 2, align: 2 };
    const vecMatch = /^vec([234])(?:<\s*(f32|i32|u32|f16)\s*>|([fiu]|h))?$/.exec(t);
    if (vecMatch) {
      const lanes = parseInt(vecMatch[1], 10);
      const scalar = vecMatch[2] || vecMatch[3] || 'f32';
      const elem = scalar === 'f16' || scalar === 'h' ? 2 : 4;
      const align = lanes === 2 ? elem * 2 : elem * 4;
      return { size: lanes * elem, align };
    }
    const matMatch = /^mat([234])x([234])(?:<\s*(f32|f16)\s*>|([fh]))?$/.exec(t);
    if (matMatch) {
      const cols = parseInt(matMatch[1], 10);
      const rows = parseInt(matMatch[2], 10);
      const scalar = matMatch[3] || matMatch[4] || 'f32';
      const elem = scalar === 'f16' || scalar === 'h' ? 2 : 4;
      const colAlign = rows === 2 ? elem * 2 : elem * 4;
      return { size: cols * colAlign, align: colAlign };
    }
    if (t.startsWith('array<') && t.endsWith('>')) {
      const inner = t.slice(6, -1).trim();
      const args = splitWgslTopLevelCommas(inner);
      if (args.length === 0) return null;
      const elemLayout = resolveWgslTypeLayout(
        args[0],
        structMap,
        aliasMap,
        constMap,
        depth + 1,
        inUniformSpace
      );
      if (!elemLayout || elemLayout.size <= 0) return null;
      const rawStride = roundUpWgslAlign(elemLayout.size, elemLayout.align);
      const stride = inUniformSpace ? roundUpWgslAlign(rawStride, 16) : rawStride;
      const arrAlign = inUniformSpace ? roundUpWgslAlign(elemLayout.align, 16) : elemLayout.align;
      if (args.length >= 2) {
        const count = parseWgslIntExpr(args[1], constMap, 0);
        if (count === null || !Number.isSafeInteger(count) || count <= 0) return null;
        const totalSize = stride * count;
        if (!Number.isSafeInteger(totalSize) || totalSize <= 0) return null;
        return { size: totalSize, align: arrAlign };
      }
      return { size: Math.max(4, stride), align: arrAlign };
    }
    if (aliasMap && aliasMap.has(t)) {
      return resolveWgslTypeLayout(
        aliasMap.get(t),
        structMap,
        aliasMap,
        constMap,
        depth + 1,
        inUniformSpace
      );
    }
    if (structMap && structMap.has(t)) {
      const body = structMap.get(t);
      const fields = splitWgslTopLevelCommas(body);
      let offset = 0;
      let maxAlign = 1;
      for (let i = 0; i < fields.length; i += 1) {
        const f = fields[i];
        if (!f) continue;
        const colon = f.indexOf(':');
        if (colon < 0) continue;
        const prefix = f.slice(0, colon);
        const fType = f.slice(colon + 1).trim();
        const layout = resolveWgslTypeLayout(
          fType,
          structMap,
          aliasMap,
          constMap,
          depth + 1,
          inUniformSpace
        );
        if (!layout) return null;
        let fieldAlign = layout.align;
        let fieldSize = layout.size;
        const isNestedStruct = Boolean(
          (structMap && structMap.has(fType)) ||
            (aliasMap && aliasMap.has(fType) && structMap && structMap.has(aliasMap.get(fType).trim()))
        );
        if (inUniformSpace && isNestedStruct) {
          fieldAlign = roundUpWgslAlign(fieldAlign, 16);
          fieldSize = roundUpWgslAlign(fieldSize, 16);
        }
        const alignMatch = /@align\s*\(\s*([^)]+)\)/.exec(prefix);
        if (alignMatch) {
          const explicitAlign = parseWgslIntExpr(alignMatch[1], constMap, 0);
          if (explicitAlign && explicitAlign > fieldAlign) fieldAlign = explicitAlign;
        }
        const sizeMatch = /@size\s*\(\s*([^)]+)\)/.exec(prefix);
        if (sizeMatch) {
          const explicitSz = parseWgslIntExpr(sizeMatch[1], constMap, 0);
          if (explicitSz && explicitSz > fieldSize) fieldSize = explicitSz;
        }
        if (fieldAlign > maxAlign) maxAlign = fieldAlign;
        offset = roundUpWgslAlign(offset, fieldAlign) + fieldSize;
      }
      if (offset <= 0) return null;
      return { size: roundUpWgslAlign(offset, maxAlign), align: maxAlign };
    }
    return null;
  }

  function parseWgslAttrUintArg(src, pos, len) {
    let i = skipWgslWs(src, pos, len);
    if (i >= len || src.charCodeAt(i) !== 40 /* '(' */) return null;
    i = skipWgslWs(src, i + 1, len);
    let val = 0;
    if (
      i + 2 <= len &&
      src.charCodeAt(i) === 48 &&
      (src.charCodeAt(i + 1) === 120 || src.charCodeAt(i + 1) === 88)
    ) {
      i += 2;
      const h0 = i;
      while (i < len) {
        const c = src.charCodeAt(i);
        let d = -1;
        if (c >= 48 && c <= 57) d = c - 48;
        else if (c >= 97 && c <= 102) d = c - 87;
        else if (c >= 65 && c <= 70) d = c - 55;
        else break;
        val = val * 16 + d;
        if (val > 0xffffffff) return null;
        i += 1;
      }
      if (i === h0) return null;
    } else {
      const d0 = i;
      while (i < len && isWgslDigitCode(src.charCodeAt(i))) {
        val = val * 10 + (src.charCodeAt(i) - 48);
        if (val > 0xffffffff) return null;
        i += 1;
      }
      if (i === d0) return null;
    }
    if (i < len) {
      const suf = src.charCodeAt(i);
      if (suf === 117 || suf === 105) i += 1;
    }
    i = skipWgslWs(src, i, len);
    if (i < len && src.charCodeAt(i) === 44 /* ',' */) {
      i = skipWgslWs(src, i + 1, len);
    }
    if (i >= len || src.charCodeAt(i) !== 41 /* ')' */) return null;
    return { value: val, end: i + 1 };
  }

  function matchWgslGroupBindingVarDecl(src, atIdx, len) {
    let p = atIdx;
    let group = -1;
    let binding = -1;
    while (p < len && src.charCodeAt(p) === 64 /* '@' */) {
      const nameStart = p + 1;
      let q = nameStart;
      while (q < len && isWgslIdentCharCode(src.charCodeAt(q))) q += 1;
      const attrName = src.slice(nameStart, q);
      if (attrName === 'group') {
        const res = parseWgslAttrUintArg(src, q, len);
        if (!res) return null;
        group = res.value;
        p = skipWgslWs(src, res.end, len);
      } else if (attrName === 'binding') {
        const res = parseWgslAttrUintArg(src, q, len);
        if (!res) return null;
        binding = res.value;
        p = skipWgslWs(src, res.end, len);
      } else {
        const ws = skipWgslWs(src, q, len);
        if (ws < len && src.charCodeAt(ws) === 40 /* '(' */) {
          const closeP = skipWgslBalanced(src, ws, 40, 41);
          if (closeP === -1) return null;
          p = skipWgslWs(src, closeP + 1, len);
        } else {
          p = ws;
        }
      }
    }
    if (group < 0 || binding < 0) return null;
    if (
      !src.startsWith('var', p) ||
      (p + 3 < len && isWgslIdentCharCode(src.charCodeAt(p + 3)))
    ) {
      return null;
    }
    p += 3;
    let addrRaw = '';
    let hasAddr = false;
    const afterVarWs = skipWgslWs(src, p, len);
    if (afterVarWs < len && src.charCodeAt(afterVarWs) === 60 /* '<' */) {
      const closeAngle = src.indexOf('>', afterVarWs + 1);
      if (closeAngle === -1) return null;
      addrRaw = src.slice(afterVarWs + 1, closeAngle).trim();
      if (addrRaw.length === 0) return null;
      hasAddr = true;
      p = closeAngle + 1;
    }
    const wsStart = p;
    p = skipWgslWs(src, p, len);
    if (!hasAddr && p === wsStart) return null;
    if (p >= len || !isWgslIdentStartCode(src.charCodeAt(p))) return null;
    const varNameStart = p;
    p += 1;
    while (p < len && isWgslIdentCharCode(src.charCodeAt(p))) p += 1;
    const varName = src.slice(varNameStart, p);
    p = skipWgslWs(src, p, len);
    if (p >= len || src.charCodeAt(p) !== 58 /* ':' */) return null;
    p = skipWgslWs(src, p + 1, len);
    const semiIdx = src.indexOf(';', p);
    if (semiIdx === -1 || semiIdx === p) return null;
    const typeRaw = src.slice(p, semiIdx).trim();
    if (typeRaw.length === 0) return null;
    return {
      group,
      binding,
      addrRaw,
      varName,
      typeRaw,
      end: semiIdx + 1,
    };
  }

  function parseWgslParamNames(paramText) {
    if (!paramText || paramText.trim().length === 0) return null;
    const parts = splitWgslTopLevelCommas(paramText);
    let names = null;
    for (let i = 0; i < parts.length; i += 1) {
      const part = parts[i];
      if (!part) continue;
      const colonIdx = part.indexOf(':');
      if (colonIdx <= 0) continue;
      const head = part.slice(0, colonIdx).trim();
      let end = head.length;
      while (end > 0 && isWgslIdentCharCode(head.charCodeAt(end - 1))) end -= 1;
      const name = head.slice(end);
      if (name.length > 0 && isWgslIdentStartCode(name.charCodeAt(0))) {
        if (!names) names = new Set();
        names.add(name);
      }
    }
    return names;
  }

  function classifyWgslTextureDimLocal(prefix) {
    if (prefix.endsWith('_cube_array')) return 'cube-array';
    if (prefix.endsWith('_cube')) return 'cube';
    if (prefix.endsWith('_2d_array')) return '2d-array';
    if (prefix.endsWith('_3d')) return '3d';
    if (prefix.endsWith('_1d')) return '1d';
    return '2d';
  }

  function classifyWgslVarDeclLocal(m) {
    if (m.addrRaw.length > 0) {
      const commaIdx = m.addrRaw.indexOf(',');
      const space = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
        .trim()
        .toLowerCase();
      if (space === 'uniform') {
        return { binding: m.binding, kind: 'uniform' };
      }
      if (space === 'storage') {
        let access = '';
        if (commaIdx !== -1) {
          const nextComma = m.addrRaw.indexOf(',', commaIdx + 1);
          access = (
            nextComma === -1
              ? m.addrRaw.slice(commaIdx + 1)
              : m.addrRaw.slice(commaIdx + 1, nextComma)
          )
            .trim()
            .toLowerCase();
        }
        return {
          binding: m.binding,
          kind: access === 'read_write' || access === 'write' ? 'storage' : 'read-only-storage',
        };
      }
      return null;
    }
    if (
      m.typeRaw.startsWith('sampler_comparison') &&
      (m.typeRaw.length === 18 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(18)))
    ) {
      return { binding: m.binding, kind: 'sampler', comparison: true };
    }
    if (
      m.typeRaw.startsWith('sampler') &&
      (m.typeRaw.length === 7 || !isWgslIdentCharCode(m.typeRaw.charCodeAt(7)))
    ) {
      return { binding: m.binding, kind: 'sampler' };
    }
    if (m.typeRaw.startsWith('texture_storage_')) {
      let pEnd = 16;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      const entry = {
        binding: m.binding,
        kind: 'storage-texture',
        viewDimension: classifyWgslTextureDimLocal(prefix),
      };
      const ltIdx = m.typeRaw.indexOf('<', pEnd);
      const gtIdx = ltIdx !== -1 ? m.typeRaw.indexOf('>', ltIdx + 1) : -1;
      if (ltIdx !== -1 && gtIdx > ltIdx + 1) {
        const inner = m.typeRaw.slice(ltIdx + 1, gtIdx);
        const commaIdx = inner.indexOf(',');
        const fmt = (commaIdx === -1 ? inner : inner.slice(0, commaIdx)).trim();
        if (fmt.length > 0) entry.storageFormat = fmt;
        if (commaIdx !== -1) {
          const nextComma = inner.indexOf(',', commaIdx + 1);
          const rawAccess = (
            nextComma === -1 ? inner.slice(commaIdx + 1) : inner.slice(commaIdx + 1, nextComma)
          )
            .trim()
            .toLowerCase();
          if (rawAccess === 'read_write') entry.storageAccess = 'read-write';
          else if (rawAccess === 'read') entry.storageAccess = 'read-only';
        }
      }
      return entry;
    }
    if (m.typeRaw.startsWith('texture_')) {
      let pEnd = 8;
      while (pEnd < m.typeRaw.length && isWgslIdentCharCode(m.typeRaw.charCodeAt(pEnd))) pEnd += 1;
      const prefix = m.typeRaw.slice(0, pEnd);
      const entry = {
        binding: m.binding,
        kind: 'texture',
        viewDimension: classifyWgslTextureDimLocal(prefix),
      };
      if (prefix.includes('_multisampled_')) entry.multisampled = true;
      if (prefix.startsWith('texture_depth_')) {
        entry.sampleType = 'depth';
      } else {
        const ltIdx = m.typeRaw.indexOf('<', pEnd);
        const gtIdx = ltIdx !== -1 ? m.typeRaw.indexOf('>', ltIdx + 1) : -1;
        if (ltIdx !== -1 && gtIdx > ltIdx + 1) {
          let genericRaw = m.typeRaw.slice(ltIdx + 1, gtIdx).trim();
          const commaIdx = genericRaw.indexOf(',');
          if (commaIdx !== -1) genericRaw = genericRaw.slice(0, commaIdx).trim();
          if (genericRaw === 'u32') entry.sampleType = 'uint';
          else if (genericRaw === 'i32') entry.sampleType = 'sint';
        }
      }
      return entry;
    }
    return null;
  }

  function scanWgslModuleInfo(wgslSource) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    if (cacheable) {
      const cached = _getBoundedWgslCache(_wgslModuleInfoCache, wgslSource);
      if (cached !== undefined) return cached;
    }
    const cleaned = stripWgslCommentsAndStrings(wgslSource);
    const len = cleaned.length;
    const varDecls = [];
    const fnMap = new Map();
    const fnList = [];
    let structMap = null;
    let aliasMap = null;
    let constMap = null;
    let pendingStage = null;
    let i = 0;
    while (i < len) {
      const c = cleaned.charCodeAt(i);
      if (isWgslWsCode(c)) {
        i += 1;
        continue;
      }
      if (c === 64 /* '@' */) {
        const m = matchWgslGroupBindingVarDecl(cleaned, i, len);
        if (m) {
          varDecls.push(m);
          pendingStage = null;
          i = m.end;
          continue;
        }
        let q = i + 1;
        while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
        const attrName = cleaned.slice(i + 1, q);
        if (attrName === 'compute' || attrName === 'vertex' || attrName === 'fragment') {
          pendingStage = attrName;
        }
        const ws = skipWgslWs(cleaned, q, len);
        if (ws < len && cleaned.charCodeAt(ws) === 40 /* '(' */) {
          const closeP = skipWgslBalanced(cleaned, ws, 40, 41);
          i = closeP !== -1 ? closeP + 1 : ws + 1;
        } else {
          i = q > i + 1 ? q : i + 1;
        }
        continue;
      }
      if (
        c === 102 /* 'f' */ &&
        i + 2 < len &&
        cleaned.charCodeAt(i + 1) === 110 /* 'n' */ &&
        isWgslWsCode(cleaned.charCodeAt(i + 2)) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1)))
      ) {
        let q = skipWgslWs(cleaned, i + 2, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const fnName = cleaned.slice(nameStart, q);
          q = skipWgslWs(cleaned, q, len);
          if (q < len && cleaned.charCodeAt(q) === 40 /* '(' */) {
            const closeParen = skipWgslBalanced(cleaned, q, 40, 41);
            if (closeParen !== -1) {
              let braceIdx = closeParen + 1;
              while (braceIdx < len) {
                const bc = cleaned.charCodeAt(braceIdx);
                if (bc === 123 /* '{' */ || bc === 59 /* ';' */) break;
                braceIdx += 1;
              }
              if (braceIdx < len && cleaned.charCodeAt(braceIdx) === 123 /* '{' */) {
                const closeBrace = skipWgslBalanced(cleaned, braceIdx, 123, 125);
                if (closeBrace !== -1) {
                  const fnRec = {
                    name: fnName,
                    stage: pendingStage,
                    bodyStart: braceIdx + 1,
                    bodyEnd: closeBrace,
                    paramNames: parseWgslParamNames(cleaned.slice(q + 1, closeParen)),
                  };
                  fnMap.set(fnName, fnRec);
                  fnList.push(fnRec);
                  pendingStage = null;
                  i = closeBrace + 1;
                  continue;
                }
              }
            }
          }
        }
        pendingStage = null;
        i += 2;
        continue;
      }
      if (
        c === 115 /* 's' */ &&
        cleaned.startsWith('struct', i) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1))) &&
        i + 6 < len &&
        isWgslWsCode(cleaned.charCodeAt(i + 6))
      ) {
        pendingStage = null;
        let q = skipWgslWs(cleaned, i + 6, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const sName = cleaned.slice(nameStart, q);
          const openBrace = skipWgslWs(cleaned, q, len);
          if (openBrace < len && cleaned.charCodeAt(openBrace) === 123 /* '{' */) {
            const closeBrace = skipWgslBalanced(cleaned, openBrace, 123, 125);
            if (closeBrace !== -1) {
              if (!structMap) structMap = new Map();
              structMap.set(sName, cleaned.slice(openBrace + 1, closeBrace));
              i = closeBrace + 1;
              continue;
            }
          }
        }
        i += 6;
        continue;
      }
      if (
        c === 97 /* 'a' */ &&
        cleaned.startsWith('alias', i) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1))) &&
        i + 5 < len &&
        isWgslWsCode(cleaned.charCodeAt(i + 5))
      ) {
        pendingStage = null;
        let q = skipWgslWs(cleaned, i + 5, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const aName = cleaned.slice(nameStart, q);
          q = skipWgslWs(cleaned, q, len);
          if (q < len && cleaned.charCodeAt(q) === 61 /* '=' */) {
            const semiIdx = cleaned.indexOf(';', q + 1);
            if (semiIdx !== -1) {
              const target = cleaned.slice(q + 1, semiIdx).trim();
              if (target.length > 0) {
                if (!aliasMap) aliasMap = new Map();
                aliasMap.set(aName, target);
              }
              i = semiIdx + 1;
              continue;
            }
          }
        }
        i += 5;
        continue;
      }
      if (
        ((c === 99 /* 'c' */ && cleaned.startsWith('const', i) && i + 5 < len && isWgslWsCode(cleaned.charCodeAt(i + 5))) ||
          (c === 111 /* 'o' */ &&
            cleaned.startsWith('override', i) &&
            i + 8 < len &&
            isWgslWsCode(cleaned.charCodeAt(i + 8)))) &&
        (i === 0 || !isWgslIdentCharCode(cleaned.charCodeAt(i - 1)))
      ) {
        pendingStage = null;
        const kwLen = c === 99 ? 5 : 8;
        let q = skipWgslWs(cleaned, i + kwLen, len);
        if (q < len && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
          const nameStart = q;
          q += 1;
          while (q < len && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
          const cName = cleaned.slice(nameStart, q);
          const semiIdx = cleaned.indexOf(';', q);
          if (semiIdx !== -1) {
            const eqIdx = cleaned.indexOf('=', q);
            if (eqIdx !== -1 && eqIdx < semiIdx) {
              const expr = cleaned.slice(eqIdx + 1, semiIdx).trim();
              if (expr.length > 0) {
                if (!constMap) constMap = new Map();
                constMap.set(cName, expr);
              }
            }
            i = semiIdx + 1;
            continue;
          }
        }
        i += kwLen;
        continue;
      }
      if (c === 123 /* '{' */) {
        pendingStage = null;
        const closeBrace = skipWgslBalanced(cleaned, i, 123, 125);
        i = closeBrace === -1 ? len : closeBrace + 1;
        continue;
      }
      if (c === 59 /* ';' */) {
        pendingStage = null;
      }
      i += 1;
    }
    const info = { cleaned, varDecls, fnMap, fnList, structMap, aliasMap, constMap };
    if (cacheable) _setBoundedWgslCache(_wgslModuleInfoCache, wgslSource, info);
    return info;
  }

  const WGSL_NON_REF_KEYWORDS = new Set([
    'if',
    'else',
    'for',
    'while',
    'loop',
    'switch',
    'case',
    'default',
    'break',
    'continue',
    'continuing',
    'return',
    'discard',
    'true',
    'false',
    'struct',
    'alias',
    'fn',
    'enable',
    'requires',
    'diagnostic',
  ]);

  function isIdentShadowedInScopes(scopes, ident) {
    for (let s = scopes.length - 1; s >= 0; s -= 1) {
      const set = scopes[s];
      if (set && set.has(ident)) return true;
    }
    return false;
  }

  // Traces the static call graph starting from `roots` (entry point + transitively called helper
  // functions), collecting every unshadowed, non-field identifier referenced inside reachable bodies.
  function collectReachableWgslIdents(cleaned, fnMap, roots) {
    const reachableIdents = new Set();
    const visitedFns = new Set();
    const queue = [];
    for (let r = 0; r < roots.length; r += 1) {
      const fn = roots[r];
      if (fn && !visitedFns.has(fn.name)) {
        visitedFns.add(fn.name);
        queue.push(fn);
      }
    }
    while (queue.length > 0) {
      const fn = queue.shift();
      const start = fn.bodyStart;
      const end = fn.bodyEnd;
      const scopes = [fn.paramNames || null, null];
      let pendingLocalName = null;
      let i = start;
      while (i < end) {
        const c = cleaned.charCodeAt(i);
        if (c === 123 /* '{' */) {
          scopes.push(null);
          i += 1;
          continue;
        }
        if (c === 125 /* '}' */) {
          if (scopes.length > 1) scopes.pop();
          pendingLocalName = null;
          i += 1;
          continue;
        }
        if (c === 59 /* ';' */) {
          if (pendingLocalName !== null) {
            const topIdx = scopes.length - 1;
            let topSet = scopes[topIdx];
            if (!topSet) {
              topSet = new Set();
              scopes[topIdx] = topSet;
            }
            topSet.add(pendingLocalName);
            pendingLocalName = null;
          }
          i += 1;
          continue;
        }
        if (isWgslIdentStartCode(c)) {
          const prevChar = i > start ? cleaned.charCodeAt(i - 1) : 0;
          const tokStart = i;
          i += 1;
          while (i < end && isWgslIdentCharCode(cleaned.charCodeAt(i))) i += 1;
          if (prevChar === 46 /* '.' */) continue;
          const tok = cleaned.slice(tokStart, i);
          if (tok === 'let' || tok === 'const' || tok === 'var') {
            let q = skipWgslWs(cleaned, i, end);
            if (tok === 'var' && q < end && cleaned.charCodeAt(q) === 60 /* '<' */) {
              const closeA = cleaned.indexOf('>', q + 1);
              if (closeA !== -1 && closeA < end) {
                q = skipWgslWs(cleaned, closeA + 1, end);
              }
            }
            if (q < end && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
              const localStart = q;
              q += 1;
              while (q < end && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
              pendingLocalName = cleaned.slice(localStart, q);
              i = q;
            }
            continue;
          }
          if (WGSL_NON_REF_KEYWORDS.has(tok)) continue;
          if (isIdentShadowedInScopes(scopes, tok)) continue;
          reachableIdents.add(tok);
          const targetFn = fnMap.get(tok);
          if (targetFn && !visitedFns.has(tok)) {
            const afterWs = skipWgslWs(cleaned, i, end);
            if (afterWs < end && cleaned.charCodeAt(afterWs) === 40 /* '(' */) {
              visitedFns.add(tok);
              queue.push(targetFn);
            }
          }
          continue;
        }
        i += 1;
      }
    }
    return reachableIdents;
  }

  // Parses statically reachable `@group(G) @binding(B)` declarations from the active entry point
  // (`stage` / `entryPoint`) + transitively called helpers, computing accurate `minBindingSize`
  // for every uniform/storage buffer binding.
  function parseWgslStaticReachableBindings(wgslSource, stage = null, entryPoint = null) {
    const emptyRes = {
      byGroup: new Map(),
      maxReachableGroup: -1,
      hadDeadDeclsByGroup: new Set(),
      hasFunctions: false,
    };
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return emptyRes;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) {
      return emptyRes;
    }
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    const epKey = `${stage || ''}|${entryPoint || ''}`;
    if (cacheable) {
      const perSrc = _getBoundedWgslCache(_wgslReachableCache, wgslSource);
      if (perSrc && perSrc.has(epKey)) return perSrc.get(epKey);
    }
    const info = scanWgslModuleInfo(wgslSource);
    if (!info || info.varDecls.length === 0) {
      if (cacheable) {
        let perSrc = _wgslReachableCache.get(wgslSource);
        if (!perSrc) {
          perSrc = new Map();
          _setBoundedWgslCache(_wgslReachableCache, wgslSource, perSrc);
        }
        perSrc.set(epKey, emptyRes);
      }
      return emptyRes;
    }

    const hasFunctions = info.fnList.length > 0;
    let reachableIdents = null;
    if (hasFunctions) {
      const roots = [];
      if (typeof entryPoint === 'string' && entryPoint.length > 0 && info.fnMap.has(entryPoint)) {
        roots.push(info.fnMap.get(entryPoint));
      } else if (stage === 'compute' || stage === 'vertex' || stage === 'fragment') {
        for (let i = 0; i < info.fnList.length; i += 1) {
          if (info.fnList[i].stage === stage) roots.push(info.fnList[i]);
        }
        if (roots.length === 0) {
          const defName =
            stage === 'compute' ? 'cs_main' : stage === 'fragment' ? 'fs_main' : 'vs_main';
          if (info.fnMap.has(defName)) roots.push(info.fnMap.get(defName));
        }
      } else {
        for (let i = 0; i < info.fnList.length; i += 1) {
          if (info.fnList[i].stage !== null) roots.push(info.fnList[i]);
        }
        if (roots.length === 0) {
          for (let i = 0; i < info.fnList.length; i += 1) roots.push(info.fnList[i]);
        }
      }
      reachableIdents = collectReachableWgslIdents(info.cleaned, info.fnMap, roots);
    }

    const byGroupMap = new Map();
    const hadDeadDeclsByGroup = new Set();
    let maxReachableGroup = -1;
    for (let i = 0; i < info.varDecls.length; i += 1) {
      const m = info.varDecls[i];
      if (hasFunctions && !reachableIdents.has(m.varName)) {
        hadDeadDeclsByGroup.add(m.group);
        continue;
      }
      const entry = classifyWgslVarDeclLocal(m);
      if (!entry) continue;
      if (
        entry.kind === 'uniform' ||
        entry.kind === 'storage' ||
        entry.kind === 'read-only-storage'
      ) {
        const isUniform = entry.kind === 'uniform';
        const layout = resolveWgslTypeLayout(
          m.typeRaw,
          info.structMap,
          info.aliasMap,
          info.constMap,
          0,
          isUniform
        );
        if (layout && layout.size > 0) {
          entry.minBindingSize = isUniform
            ? layout.size
            : roundUpWgslAlign(layout.size, 4);
        }
      }
      let gMap = byGroupMap.get(m.group);
      if (!gMap) {
        gMap = new Map();
        byGroupMap.set(m.group, gMap);
      }
      if (!gMap.has(m.binding)) {
        gMap.set(m.binding, entry);
        if (m.group > maxReachableGroup) maxReachableGroup = m.group;
      }
    }

    const byGroup = new Map();
    for (const [gIdx, bindingMap] of byGroupMap.entries()) {
      byGroup.set(
        gIdx,
        Array.from(bindingMap.values()).sort((a, b) => a.binding - b.binding)
      );
    }
    const result = { byGroup, maxReachableGroup, hadDeadDeclsByGroup, hasFunctions };
    if (cacheable) {
      let perSrc = _wgslReachableCache.get(wgslSource);
      if (!perSrc) {
        perSrc = new Map();
        _setBoundedWgslCache(_wgslReachableCache, wgslSource, perSrc);
      }
      perSrc.set(epKey, result);
    }
    return result;
  }

  function mergeReachableBindingLists(listA, listB) {
    if (!Array.isArray(listA) || listA.length === 0) return Array.isArray(listB) ? listB : EMPTY_DYNAMIC_OFFSETS;
    if (!Array.isArray(listB) || listB.length === 0) return listA;
    const byBinding = new Map();
    for (let i = 0; i < listA.length; i += 1) {
      byBinding.set(listA[i].binding, listA[i]);
    }
    for (let i = 0; i < listB.length; i += 1) {
      const fb = listB[i];
      const existing = byBinding.get(fb.binding);
      if (!existing) {
        byBinding.set(fb.binding, fb);
      } else {
        const minA = extractBindingMinSize(existing);
        const minB = extractBindingMinSize(fb);
        const maxMin = minB > minA ? minB : minA;
        if (existing.kind === 'read-only-storage' && fb.kind === 'storage') {
          byBinding.set(fb.binding, maxMin > minB ? { ...fb, minBindingSize: maxMin } : fb);
        } else if (maxMin > minA) {
          byBinding.set(fb.binding, { ...existing, minBindingSize: maxMin });
        }
      }
    }
    return Array.from(byBinding.values()).sort((a, b) => a.binding - b.binding);
  }

  function parseWgslGroupBufferMinBindingSizes(wgslSource, targetGroup) {
    if (typeof wgslSource !== 'string' || wgslSource.length === 0) return null;
    if (wgslSource.indexOf('@group') === -1 && wgslSource.indexOf('@binding') === -1) return null;
    const cacheable = wgslSource.length <= MAX_WGSL_ANALYSIS_CACHE_CHARS;
    if (cacheable) {
      const perSrc = _getBoundedWgslCache(_wgslMinSizesByGroupCache, wgslSource);
      if (perSrc && perSrc.has(targetGroup)) return perSrc.get(targetGroup);
    }
    let out = null;
    const info = scanWgslModuleInfo(wgslSource);
    if (info && info.varDecls.length > 0) {
      for (let i = 0; i < info.varDecls.length; i += 1) {
        const m = info.varDecls[i];
        if (m.group !== targetGroup || m.addrRaw.length === 0) continue;
        const commaIdx = m.addrRaw.indexOf(',');
        const addrKind = (commaIdx === -1 ? m.addrRaw : m.addrRaw.slice(0, commaIdx))
          .trim()
          .toLowerCase();
        if (addrKind !== 'uniform' && addrKind !== 'storage') continue;
        const isUniform = addrKind === 'uniform';
        const layout = resolveWgslTypeLayout(
          m.typeRaw,
          info.structMap,
          info.aliasMap,
          info.constMap,
          0,
          isUniform
        );
        if (!layout || layout.size <= 0) continue;
        const minBytes = isUniform ? layout.size : roundUpWgslAlign(layout.size, 4);
        if (!out) out = new Map();
        const prev = out.get(m.binding) || 0;
        if (minBytes > prev) out.set(m.binding, minBytes);
      }
    }
    if (targetGroup === 0) {
      const pc = getPipelineCodec();
      if (pc && typeof pc.parseWgslBufferMinBindingSizes === 'function') {
        const pcMap = pc.parseWgslBufferMinBindingSizes(wgslSource);
        if (pcMap && pcMap.size > 0) {
          if (!out) out = new Map();
          for (const [binding, minBytes] of pcMap.entries()) {
            const prev = out.get(binding) || 0;
            if (minBytes > prev) out.set(binding, minBytes);
          }
        }
      }
    }
    if (cacheable) {
      let perSrc = _wgslMinSizesByGroupCache.get(wgslSource);
      if (!perSrc) {
        perSrc = new Map();
        _setBoundedWgslCache(_wgslMinSizesByGroupCache, wgslSource, perSrc);
      }
      perSrc.set(targetGroup, out);
    }
    return out;
  }

  function fillGroupRemapMinBindingSizes(bindings, targetGroup, stageReflections, wgslSources) {
    if (!Array.isArray(bindings) || bindings.length === 0) return bindings;
    let hasBuffer = false;
    for (let i = 0; i < bindings.length; i += 1) {
      const k = bindings[i] && bindings[i].kind;
      if (k === 'uniform' || k === 'read-only-storage' || k === 'storage') {
        hasBuffer = true;
        break;
      }
    }
    if (!hasBuffer) return bindings;
    const minByBinding = new Map();
    if (Array.isArray(stageReflections)) {
      for (let i = 0; i < stageReflections.length; i += 1) {
        if (stageReflections[i]) {
          extractReflectionGroupMinSizes(stageReflections[i], targetGroup, minByBinding);
        }
      }
    }
    if (Array.isArray(wgslSources)) {
      for (let i = 0; i < wgslSources.length; i += 1) {
        const parsed = parseWgslGroupBufferMinBindingSizes(wgslSources[i], targetGroup);
        if (!parsed) continue;
        for (const [binding, minBytes] of parsed.entries()) {
          const prev = minByBinding.get(binding) || 0;
          if (minBytes > prev) minByBinding.set(binding, minBytes);
        }
      }
    }
    let mutated = false;
    const out = new Array(bindings.length);
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (b && (b.kind === 'uniform' || b.kind === 'read-only-storage' || b.kind === 'storage')) {
        const hinted = minByBinding.get(b.binding) || 0;
        const existing = extractBindingMinSize(b);
        const eff = hinted > existing ? hinted : existing;
        const curProp =
          typeof b.minBindingSize === 'number' && Number.isFinite(b.minBindingSize)
            ? b.minBindingSize
            : 0;
        if (eff > 0 && eff !== curProp) {
          out[i] = { ...b, minBindingSize: eff };
          mutated = true;
          continue;
        }
      }
      out[i] = b;
    }
    return mutated ? out : bindings;
  }

  function resolveShaderHashKey(mod) {
    if (!mod || typeof mod !== 'object') return null;
    if (typeof mod.resolvedHash === 'string' && mod.resolvedHash.length > 0) return mod.resolvedHash;
    if (typeof mod.requestedHash === 'string' && mod.requestedHash.length > 0) return mod.requestedHash;
    if (typeof mod.hashHex === 'string' && mod.hashHex.length > 0) return mod.hashHex;
    return null;
  }

  function resolveShaderSourceForModule(pc, mod, proc = null, stageName = null) {
    if (!mod) return '';
    if (pc && typeof pc.getShaderSourceText === 'function') {
      const src = pc.getShaderSourceText(mod);
      if (typeof src === 'string' && src.length > 0) return src;
    }
    if (typeof mod._interstageCode === 'string' && mod._interstageCode.length > 0) {
      return mod._interstageCode;
    }
    if (typeof mod.code === 'string' && mod.code.length > 0) return mod.code;
    if (typeof mod.wgsl === 'string' && mod.wgsl.length > 0) return mod.wgsl;
    const compat = getWgslCompat();
    if (compat && typeof compat.getRegisteredShaderModuleSource === 'function' && mod.module) {
      const regSrc = compat.getRegisteredShaderModuleSource(mod.module);
      if (typeof regSrc === 'string' && regSrc.length > 0) return regSrc;
    }
    const hashKey = resolveShaderHashKey(mod);
    if (hashKey && proc && proc.wgslPackCache && typeof proc.wgslPackCache.getWgsl === 'function') {
      try {
        const packSrc =
          (stageName && proc.wgslPackCache.getWgsl(hashKey, stageName)) ||
          proc.wgslPackCache.getWgsl(hashKey);
        if (typeof packSrc === 'string' && packSrc.length > 0) return packSrc;
      } catch (_) {
        // Non-fatal: fall through to reflection or empty source.
      }
    }
    return '';
  }

  function resolveStageReflectionForModule(proc, mod, stageName = null, shaderId = 0) {
    if (!mod) return null;
    if (mod.reflection && typeof mod.reflection === 'object') return mod.reflection;
    if (!proc) return null;
    if (typeof proc._resolveShaderReflection === 'function') {
      try {
        const direct = proc._resolveShaderReflection(shaderId || 0, mod, stageName);
        if (direct && typeof direct === 'object') return direct;
      } catch (_) {
        // Non-fatal.
      }
    }
    const reg = proc.reflectionRegistry;
    if (!reg || typeof reg !== 'object') return null;
    const hashKey = resolveShaderHashKey(mod);
    if (!hashKey) return null;
    try {
      if (typeof reg.getStageReflection === 'function') return reg.getStageReflection(hashKey) || null;
      if (typeof reg.getStage === 'function') return reg.getStage(hashKey) || null;
      if (typeof reg.getShaderReflection === 'function') return reg.getShaderReflection(hashKey) || null;
    } catch (_) {
      return null;
    }
    return null;
  }

  function extractReflectionBindingsByGroup(stageReflections) {
    if (!Array.isArray(stageReflections) || stageReflections.length === 0) return null;
    let sawSchema = false;
    const byGroupMap = new Map();
    const addEntry = (gIdx, entry) => {
      if (!entry || !Number.isInteger(entry.binding)) return;
      let gMap = byGroupMap.get(gIdx);
      if (!gMap) {
        gMap = new Map();
        byGroupMap.set(gIdx, gMap);
      }
      const existing = gMap.get(entry.binding);
      if (!existing) {
        gMap.set(entry.binding, entry);
      } else {
        const minA = extractBindingMinSize(existing);
        const minB = extractBindingMinSize(entry);
        const maxMin = minB > minA ? minB : minA;
        if (existing.kind === 'read-only-storage' && entry.kind === 'storage') {
          gMap.set(entry.binding, maxMin > minB ? { ...entry, minBindingSize: maxMin } : entry);
        } else if (maxMin > minA) {
          gMap.set(entry.binding, { ...existing, minBindingSize: maxMin });
        }
      }
    };
    for (let si = 0; si < stageReflections.length; si += 1) {
      const stageRefl = stageReflections[si];
      if (!stageRefl || typeof stageRefl !== 'object') continue;
      const groupLists =
        (Array.isArray(stageRefl.bindGroupLayouts) && stageRefl.bindGroupLayouts) ||
        (Array.isArray(stageRefl.groupLayouts) && stageRefl.groupLayouts) ||
        (Array.isArray(stageRefl.group_layouts) && stageRefl.group_layouts) ||
        null;
      if (groupLists) {
        sawSchema = true;
        for (let i = 0; i < groupLists.length; i += 1) {
          const item = groupLists[i];
          const gIdx = item && typeof item === 'object' && Number.isInteger(item.group) ? item.group : i;
          const entries = Array.isArray(item) ? item : item && Array.isArray(item.entries) ? item.entries : null;
          if (!entries) continue;
          for (let j = 0; j < entries.length; j += 1) {
            const le = entries[j];
            if (!le || !Number.isInteger(le.binding)) continue;
            if (le.buffer) {
              const bType = le.buffer.type || 'uniform';
              const e = {
                binding: le.binding,
                kind: bType === 'storage' || bType === 'read-only-storage' ? bType : 'uniform',
              };
              const minSz = extractBindingMinSize(le);
              if (minSz > 0) e.minBindingSize = minSz;
              addEntry(gIdx, e);
            } else if (le.storageTexture) {
              addEntry(gIdx, {
                binding: le.binding,
                kind: 'storage-texture',
                storageFormat: le.storageTexture.format || 'rgba8unorm',
                viewDimension: le.storageTexture.viewDimension || '2d',
                storageAccess: le.storageTexture.access || 'write-only',
              });
            } else if (le.texture) {
              addEntry(gIdx, {
                binding: le.binding,
                kind: 'texture',
                sampleType: le.texture.sampleType || 'float',
                viewDimension: le.texture.viewDimension || '2d',
                multisampled: Boolean(le.texture.multisampled),
              });
            } else if (le.sampler) {
              addEntry(gIdx, {
                binding: le.binding,
                kind: 'sampler',
                comparison: le.sampler.type === 'comparison',
              });
            }
          }
        }
      }
      if (Array.isArray(stageRefl.bindings)) {
        sawSchema = true;
        for (let i = 0; i < stageRefl.bindings.length; i += 1) {
          const b = stageRefl.bindings[i];
          if (!b || !Number.isInteger(b.binding)) continue;
          const gIdx = Number.isInteger(b.group) ? b.group : 0;
          const rawKind = typeof b.kind === 'string' ? b.kind.toLowerCase() : '';
          let kind = null;
          if (rawKind === 'uniform' || rawKind === 'uniform_buffer') kind = 'uniform';
          else if (rawKind === 'storage' || rawKind === 'storage_buffer') kind = 'storage';
          else if (rawKind === 'read-only-storage' || rawKind === 'read_only_storage') kind = 'read-only-storage';
          else if (rawKind === 'sampler' || rawKind === 'comparison_sampler') kind = 'sampler';
          else if (rawKind === 'storage-texture' || rawKind === 'storage_texture') kind = 'storage-texture';
          else if (rawKind === 'texture' || rawKind === 'sampled_texture' || rawKind === 'depth_texture') kind = 'texture';
          if (!kind) continue;
          const e = { binding: b.binding, kind };
          const minSz = extractBindingMinSize(b);
          if (minSz > 0) e.minBindingSize = minSz;
          if (kind === 'sampler') e.comparison = Boolean(b.comparison || rawKind === 'comparison_sampler');
          if (kind === 'texture') {
            if (b.sampleType || b.sample_type) e.sampleType = b.sampleType || b.sample_type;
            if (b.viewDimension || b.view_dimension) e.viewDimension = b.viewDimension || b.view_dimension;
            if (b.multisampled) e.multisampled = true;
          }
          if (kind === 'storage-texture') {
            if (b.storageFormat || b.storage_format || b.format) {
              e.storageFormat = b.storageFormat || b.storage_format || b.format;
            }
            if (b.viewDimension || b.view_dimension) e.viewDimension = b.viewDimension || b.view_dimension;
            if (b.storageAccess || b.access) e.storageAccess = b.storageAccess || b.access;
          }
          addEntry(gIdx, e);
        }
      }
    }
    if (!sawSchema) return null;
    const out = new Map();
    for (const [gIdx, gMap] of byGroupMap.entries()) {
      out.set(gIdx, Array.from(gMap.values()).sort((a, b) => a.binding - b.binding));
    }
    return out;
  }

  function resolvePipelineMetaRecord(handler, isCompute, pipelineId) {
    if (!handler || !pipelineId) return null;
    if (isCompute) {
      return (handler.computePipelineMeta && handler.computePipelineMeta.get(pipelineId)) || null;
    }
    const proc = handler.processor || null;
    return (
      (handler.renderPipelineAutoLayoutMeta && handler.renderPipelineAutoLayoutMeta.get(pipelineId)) ||
      (proc && proc._pipelineMeta && proc._pipelineMeta.get(pipelineId)) ||
      null
    );
  }

  function mergeMetaMinSizesIntoBindings(bindings, metaBindings) {
    if (!Array.isArray(bindings) || bindings.length === 0) return bindings;
    if (!Array.isArray(metaBindings) || metaBindings.length === 0) return bindings;
    let mutated = false;
    let out = null;
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (!b || (b.kind !== 'uniform' && b.kind !== 'storage' && b.kind !== 'read-only-storage')) {
        continue;
      }
      let metaMin = 0;
      for (let j = 0; j < metaBindings.length; j += 1) {
        const mb = metaBindings[j];
        if (mb && mb.binding === b.binding) {
          const m = extractBindingMinSize(mb);
          if (m > metaMin) metaMin = m;
        }
      }
      const curMin = extractBindingMinSize(b);
      if (metaMin > curMin) {
        if (!out) out = bindings.slice();
        out[i] = { ...b, minBindingSize: metaMin };
        mutated = true;
      }
    }
    return mutated ? out : bindings;
  }

  function resolvePipelineWgslBindingsForGroup(handler, isCompute, pipelineId, groupIndex) {
    if (!handler || !pipelineId || !Number.isInteger(groupIndex) || groupIndex < 0) return null;
    const proc = handler.processor || null;
    const meta = resolvePipelineMetaRecord(handler, isCompute, pipelineId);
    if (meta && meta._wgslBindingsByGroup instanceof Map) {
      return meta._wgslBindingsByGroup.get(groupIndex) || EMPTY_DYNAMIC_OFFSETS;
    }
    const pc = getPipelineCodec();
    const shaderModules = proc && proc.shaderModules;
    if (!shaderModules) {
      return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
        ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, null, null)
        : null;
    }
    const wgslSources = [];
    const stageReflections = [];
    let mergedByGroup = null;
    let maxReachableGroup = -1;
    let hadDeadDeclsByGroup = null;
    let resolvedFromSource = false;

    const isUsableWgslSource = (src) =>
      typeof src === 'string' && src.length > 0 && src.trim() !== '@group(0) // compacted';
    const mergeGroupMapInto = (targetMap, srcMap) => {
      if (!srcMap) return;
      for (const [gIdx, list] of srcMap.entries()) {
        if (!Array.isArray(list) || list.length === 0) continue;
        if (gIdx > maxReachableGroup) maxReachableGroup = gIdx;
        const prev = targetMap.get(gIdx);
        targetMap.set(gIdx, prev ? mergeReachableBindingLists(prev, list) : list);
      }
    };

    if (isCompute) {
      const csId = meta && meta.csId ? meta.csId : 0;
      const csMod = csId ? shaderModules.get(csId) : null;
      const csRefl = resolveStageReflectionForModule(proc, csMod, 'compute', csId);
      if (csRefl) stageReflections.push(csRefl);
      const csPreParsed =
        csMod &&
        !csMod._interstageCode &&
        csMod._parsedWgslBindings &&
        csMod._parsedWgslBindings.byGroup instanceof Map
          ? csMod._parsedWgslBindings
          : null;
      if (csPreParsed) {
        mergedByGroup = new Map();
        mergeGroupMapInto(mergedByGroup, csPreParsed.byGroup);
        if (typeof csPreParsed.maxReachableGroup === 'number' && csPreParsed.maxReachableGroup > maxReachableGroup) {
          maxReachableGroup = csPreParsed.maxReachableGroup;
        }
        hadDeadDeclsByGroup = csPreParsed.hadDeadDeclsByGroup || null;
        resolvedFromSource = true;
      } else {
        const rawCsSrc = resolveShaderSourceForModule(pc, csMod, proc, 'compute');
        const csSrc = isUsableWgslSource(rawCsSrc) ? rawCsSrc : '';
        if (csSrc && !(csMod && csMod._wasCompacted && meta && meta.wgslBindingsByGroup instanceof Map)) {
          wgslSources.push(csSrc);
          const csEntryPoint = (meta && meta.entryPoint) || null;
          const parsed = parseWgslStaticReachableBindings(csSrc, 'compute', csEntryPoint);
          mergedByGroup = parsed.byGroup;
          maxReachableGroup = parsed.maxReachableGroup;
          hadDeadDeclsByGroup = parsed.hadDeadDeclsByGroup;
          resolvedFromSource = true;
        } else if (meta && meta.wgslBindingsByGroup instanceof Map) {
          mergedByGroup = new Map();
          mergeGroupMapInto(mergedByGroup, meta.wgslBindingsByGroup);
          if (typeof meta.wgslMaxReachableGroup === 'number' && meta.wgslMaxReachableGroup > maxReachableGroup) {
            maxReachableGroup = meta.wgslMaxReachableGroup;
          }
          hadDeadDeclsByGroup = meta.wgslHadDeadDeclsByGroup || null;
          resolvedFromSource = true;
        } else {
          const reflMap = stageReflections.length > 0 ? extractReflectionBindingsByGroup(stageReflections) : null;
          if (reflMap) {
            mergedByGroup = new Map();
            mergeGroupMapInto(mergedByGroup, reflMap);
          }
          if (meta && Array.isArray(meta.wgslBindings) && meta.wgslBindings.length > 0) {
            if (!mergedByGroup) mergedByGroup = new Map();
            const prev0 = mergedByGroup.get(0);
            mergedByGroup.set(0, prev0 ? mergeReachableBindingLists(prev0, meta.wgslBindings) : meta.wgslBindings);
            if (maxReachableGroup < 0) maxReachableGroup = 0;
          }
          if (mergedByGroup) {
            resolvedFromSource = true;
          }
        }
      }
      if (!mergedByGroup) {
        return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
          ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, stageReflections, null)
          : null;
      }
    } else {
      const pMeta = proc && proc._pipelineMeta ? proc._pipelineMeta.get(pipelineId) || null : null;
      const vsId = (pMeta && pMeta.vsShaderId) || (meta && meta.vsId) || 0;
      const fsId = (pMeta && pMeta.fsShaderId) || (meta && meta.fsId) || 0;
      const vsMod = vsId ? shaderModules.get(vsId) : null;
      const fsMod = fsId ? shaderModules.get(fsId) : null;
      const vsPreParsed =
        vsMod &&
        !vsMod._interstageCode &&
        vsMod._parsedWgslBindings &&
        vsMod._parsedWgslBindings.byGroup instanceof Map
          ? vsMod._parsedWgslBindings
          : null;
      const fsPreParsed =
        fsMod &&
        !fsMod._interstageCode &&
        fsMod._parsedWgslBindings &&
        fsMod._parsedWgslBindings.byGroup instanceof Map
          ? fsMod._parsedWgslBindings
          : null;
      const rawVsSrc = vsPreParsed ? '' : resolveShaderSourceForModule(pc, vsMod, proc, 'vertex');
      const rawFsSrc = fsPreParsed ? '' : resolveShaderSourceForModule(pc, fsMod, proc, 'fragment');
      const vsSrc = isUsableWgslSource(rawVsSrc) ? rawVsSrc : '';
      const fsSrc = isUsableWgslSource(rawFsSrc) ? rawFsSrc : '';
      const vsRefl = resolveStageReflectionForModule(proc, vsMod, 'vertex', vsId);
      const fsRefl = resolveStageReflectionForModule(proc, fsMod, 'fragment', fsId);
      if (vsRefl) stageReflections.push(vsRefl);
      if (fsRefl) stageReflections.push(fsRefl);

      const hasVs = vsId !== 0;
      const hasFs = fsId !== 0;
      const missingActiveStageSrc = (hasVs && !vsSrc && !vsPreParsed) || (hasFs && !fsSrc && !fsPreParsed);

      if (vsPreParsed || fsPreParsed || vsSrc || fsSrc || stageReflections.length > 0) {
        if (vsSrc) wgslSources.push(vsSrc);
        if (fsSrc) wgslSources.push(fsSrc);
        const vsEp = (pMeta && pMeta.vsEntryPoint) || (meta && meta.vsEntryPoint) || null;
        const fsEp = (pMeta && pMeta.fsEntryPoint) || (meta && meta.fsEntryPoint) || null;
        mergedByGroup = new Map();
        hadDeadDeclsByGroup = new Set();

        if (vsPreParsed) {
          if (typeof vsPreParsed.maxReachableGroup === 'number' && vsPreParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = vsPreParsed.maxReachableGroup;
          }
          if (vsPreParsed.hadDeadDeclsByGroup) {
            for (const dg of vsPreParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          }
          mergeGroupMapInto(mergedByGroup, vsPreParsed.byGroup);
        } else if (vsSrc) {
          const vsParsed = parseWgslStaticReachableBindings(vsSrc, 'vertex', vsEp);
          if (vsParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = vsParsed.maxReachableGroup;
          }
          for (const dg of vsParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          mergeGroupMapInto(mergedByGroup, vsParsed.byGroup);
        } else if (hasVs && vsRefl) {
          mergeGroupMapInto(mergedByGroup, extractReflectionBindingsByGroup([vsRefl]));
        }

        if (fsPreParsed) {
          if (typeof fsPreParsed.maxReachableGroup === 'number' && fsPreParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = fsPreParsed.maxReachableGroup;
          }
          if (fsPreParsed.hadDeadDeclsByGroup) {
            for (const dg of fsPreParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          }
          mergeGroupMapInto(mergedByGroup, fsPreParsed.byGroup);
        } else if (fsSrc) {
          const fsParsed = parseWgslStaticReachableBindings(fsSrc, 'fragment', fsEp);
          if (fsParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = fsParsed.maxReachableGroup;
          }
          for (const dg of fsParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          mergeGroupMapInto(mergedByGroup, fsParsed.byGroup);
        } else if (hasFs && fsRefl) {
          mergeGroupMapInto(mergedByGroup, extractReflectionBindingsByGroup([fsRefl]));
        }

        // If any active stage's WGSL source was evicted from ShaderModuleLru or destroyed after
        // pipeline creation, preserve the group-0 bindings captured at CreateRenderPipeline2 time
        // so we never create an empty entries:[] bind group against a non-empty auto BGL (#2419).
        if (
          missingActiveStageSrc &&
          meta &&
          Array.isArray(meta.wgslBindings) &&
          meta.wgslBindings.length > 0
        ) {
          const prev0 = mergedByGroup.get(0);
          mergedByGroup.set(
            0,
            prev0 ? mergeReachableBindingLists(prev0, meta.wgslBindings) : meta.wgslBindings
          );
          if (maxReachableGroup < 0) maxReachableGroup = 0;
        }
        resolvedFromSource = !missingActiveStageSrc || stageReflections.length > 0;
      }
      if (!mergedByGroup) {
        return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
          ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, stageReflections, null)
          : null;
      }
    }

    const filledByGroup = new Map();
    if (mergedByGroup) {
      for (const [gIdx, list] of mergedByGroup.entries()) {
        let filled = fillGroupRemapMinBindingSizes(list, gIdx, stageReflections, wgslSources);
        if (gIdx === 0 && meta && Array.isArray(meta.wgslBindings) && meta.wgslBindings.length > 0) {
          filled = mergeMetaMinSizesIntoBindings(filled, meta.wgslBindings);
        }
        filledByGroup.set(gIdx, filled);
      }
    }
    if (meta && typeof meta === 'object') {
      meta._wgslBindingsByGroup = filledByGroup;
      meta._wgslBindingsFromSource = resolvedFromSource;
      meta._wgslMaxReachableGroup = maxReachableGroup;
      meta._wgslHadDeadDeclsByGroup = hadDeadDeclsByGroup;
    }
    return filledByGroup.get(groupIndex) || EMPTY_DYNAMIC_OFFSETS;
  }

  function synthesizeWgslBindingsFromAutoBgl(autoBgl, available, allowAvailableFallback = true) {
    if (autoBgl && Array.isArray(autoBgl.entries)) {
      // Explicit autoBgl.entries is authoritative (including an empty [] layout — never fall
      // through to `available` and inject dead bindings that aren't in the BGL!).
      if (autoBgl.entries.length === 0) return EMPTY_DYNAMIC_OFFSETS;
      const out = [];
      for (let i = 0; i < autoBgl.entries.length; i += 1) {
        const le = autoBgl.entries[i];
        if (!le || !Number.isInteger(le.binding)) continue;
        if (le.buffer) {
          const bType = le.buffer.type || 'uniform';
          const entry = {
            binding: le.binding,
            kind:
              bType === 'storage' || bType === 'read-only-storage' ? bType : 'uniform',
          };
          const minSz = extractBindingMinSize(le);
          if (minSz > 0) entry.minBindingSize = minSz;
          out.push(entry);
        } else if (le.storageTexture) {
          out.push({
            binding: le.binding,
            kind: 'storage-texture',
            storageFormat: le.storageTexture.format || 'rgba8unorm',
            viewDimension: le.storageTexture.viewDimension || '2d',
            access: le.storageTexture.access || 'write-only',
          });
        } else if (le.texture) {
          out.push({
            binding: le.binding,
            kind: 'texture',
            sampleType: le.texture.sampleType || 'float',
            viewDimension: le.texture.viewDimension || '2d',
            multisampled: Boolean(le.texture.multisampled),
          });
        } else if (le.sampler) {
          out.push({
            binding: le.binding,
            kind: 'sampler',
            comparison: le.sampler.type === 'comparison',
          });
        }
      }
      return out;
    }
    if (allowAvailableFallback && Array.isArray(available) && available.length > 0) {
      const out = [];
      for (let i = 0; i < available.length; i += 1) {
        const r = available[i];
        if (!r || !Number.isInteger(r.binding) || !r.kind) continue;
        const entry = { binding: r.binding, kind: r.kind };
        const minSz = extractBindingMinSize(r);
        if (minSz > 0) entry.minBindingSize = minSz;
        if (r.kind === 'sampler') entry.comparison = Boolean(r.comparison);
        if (r.kind === 'texture') {
          entry.viewDimension = r.viewDimension || '2d';
          entry.multisampled = Boolean(r.multisampled);
        }
        if (r.kind === 'storage-texture') {
          entry.viewDimension = r.viewDimension || '2d';
          if (r.textureFormat) entry.storageFormat = r.textureFormat;
        }
        out.push(entry);
      }
      if (out.length > 0) return out;
    }
    return null;
  }

  // Filters `bindings` against an auto-layout BGL when `autoBgl.entries` is introspectable,
  // dropping any binding not present in the BGL and raising `minBindingSize` to match the BGL.
  function refineBindingsAgainstAutoBgl(bindings, autoBgl) {
    if (!Array.isArray(bindings) || !autoBgl || !Array.isArray(autoBgl.entries)) {
      return bindings;
    }
    if (autoBgl.entries.length === 0) return EMPTY_DYNAMIC_OFFSETS;
    let out = null;
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (!b || !Number.isInteger(b.binding)) {
        if (!out) out = bindings.slice(0, i);
        continue;
      }
      let matchLe = null;
      for (let j = 0; j < autoBgl.entries.length; j += 1) {
        const le = autoBgl.entries[j];
        if (le && le.binding === b.binding) {
          matchLe = le;
          break;
        }
      }
      if (!matchLe) {
        if (!out) out = bindings.slice(0, i);
        continue;
      }
      let eff = b;
      if (b.kind === 'uniform' || b.kind === 'storage' || b.kind === 'read-only-storage') {
        const bglMin = extractBindingMinSize(matchLe);
        const curMin = extractBindingMinSize(b);
        if (bglMin > curMin) {
          eff = { ...b, minBindingSize: bglMin };
          if (!out) out = bindings.slice(0, i);
        }
      }
      if (out) out.push(eff);
    }
    return out || bindings;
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
      remapped._aliasDesc =
        remappedAliasDesc ||
        buildRemappedAliasDesc(effectiveBgId, autoBgl, resolvedBindings, null, true);
      if (remapSampleTypeDummies && remapped._aliasDesc) {
        remapped._aliasDesc.sampleTypeDummies = remapSampleTypeDummies;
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

  // Folds r's dynamic offset into a static { buffer, offset, size } binding, clamped so that
  // offset + size never exceeds the GPUBuffer size, and widens or zero-pads undersized CBVs/storage
  // buffers to satisfy the WGSL binding's `minBindingSize`; an unrecoverable OOB offset binds a dummy.
  function remapBufferResourceWithDynamicOffset(handler, r, b, dynOffsets, effectiveBgId) {
    const base = r.resource;
    if (!base || !base.buffer || base.buffer.destroyed === true) {
      handler._remapLastUsedDummy = true;
      return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
    }
    const dIdx = r && r.hasDynamicOffset ? r.dynamicOffsetIndex : -1;
    const dyn =
      Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynOffsets.length ? dynOffsets[dIdx] : 0;
    const isUniform = b.kind === 'uniform';
    const rawMinBinding = extractBindingMinSize(b);
    const neededMin =
      rawMinBinding > 0
        ? isUniform
          ? rawMinBinding
          : Math.ceil(rawMinBinding / 4) * 4
        : 0;
    const cachedLimits = getCachedDeviceBufferLimits(handler);
    const maxBindingSize = isUniform
      ? cachedLimits.maxUniformBindingSize
      : cachedLimits.maxStorageBindingSize;
    const effectiveOffset = (Number(base.offset) || 0) + (dyn > 0 ? dyn : 0);
    const explicitAlign = isUniform
      ? cachedLimits.explicitUniformAlign
      : cachedLimits.explicitStorageAlign;
    if (effectiveOffset > 0 && explicitAlign > 1 && effectiveOffset % explicitAlign !== 0) {
      handler.telemetry.dynamicOffsetClamps += 1;
      handler._recordTelemetryWarningOnce(
        `remap-dyn-offset-unaligned:${effectiveBgId}:${r.binding}:${explicitAlign}`,
        `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} offset ${effectiveOffset} not aligned to ${explicitAlign}B; using dummy buffer`
      );
      handler._remapLastUsedDummy = true;
      return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
    }
    const procBufMeta =
      Number.isInteger(r.bufferId) &&
      r.bufferId > 0 &&
      handler.processor &&
      handler.processor._bufferMeta &&
      typeof handler.processor._bufferMeta.get === 'function'
        ? handler.processor._bufferMeta.get(r.bufferId)
        : null;
    const bufferSize =
      base.buffer && typeof base.buffer.size === 'number' && Number.isFinite(base.buffer.size) && base.buffer.size > 0
        ? base.buffer.size
        : typeof r.bufferSize === 'number' && Number.isFinite(r.bufferSize) && r.bufferSize > 0
          ? r.bufferSize
          : procBufMeta && typeof procBufMeta.byteSize === 'number' && procBufMeta.byteSize > 0
            ? procBufMeta.byteSize
            : base.buffer &&
                base.buffer.desc &&
                typeof base.buffer.desc.size === 'number' &&
                base.buffer.desc.size > 0
              ? base.buffer.desc.size
              : null;
    let size = typeof base.size === 'number' && base.size > 0 ? base.size : null;
    if (dyn <= 0) {
      const boundSize =
        size !== null ? size : bufferSize !== null ? bufferSize - effectiveOffset : null;
      const needsClamp = boundSize !== null && boundSize > maxBindingSize;
      const needsStorageAlign =
        !isUniform && boundSize !== null && (boundSize < 4 || boundSize % 4 !== 0);
      const needsMinSizeFix = neededMin > 0 && boundSize !== null && boundSize < neededMin;
      if (!needsClamp && !needsStorageAlign && !needsMinSizeFix) return base;
    }
    let remaining = null;
    if (bufferSize !== null) {
      if (effectiveOffset >= bufferSize) {
        handler.telemetry.dynamicOffsetClamps += 1;
        handler._recordTelemetryWarningOnce(
          `remap-dyn-offset-oob:${effectiveBgId}:${r.binding}`,
          `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} dynamic offset ${dyn} exceeds buffer size ${bufferSize}; using dummy buffer`
        );
        handler._remapLastUsedDummy = true;
        return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
      }
      remaining = bufferSize - effectiveOffset;
      if (size !== null && size > remaining) {
        size = remaining;
        handler.telemetry.dynamicOffsetClamps += 1;
        handler._recordTelemetryWarningOnce(
          `remap-dyn-offset-clamp:${effectiveBgId}:${r.binding}`,
          `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} size clamped to ${remaining} at dynamic offset ${dyn}`
        );
      }
      const effBound = size !== null ? size : remaining;
      if (effBound > maxBindingSize) {
        size = isUniform ? maxBindingSize : Math.floor(maxBindingSize / 4) * 4;
      }
      if (!isUniform) {
        const storageBound = size !== null ? size : remaining;
        if (storageBound < 4 && neededMin <= 0) {
          handler._remapLastUsedDummy = true;
          return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
        }
        if (storageBound >= 4 && storageBound % 4 !== 0) {
          size = Math.floor(storageBound / 4) * 4;
        }
      }
    } else if (size !== null && size > maxBindingSize) {
      size = isUniform ? maxBindingSize : Math.floor(maxBindingSize / 4) * 4;
    }

    if (neededMin > 0) {
      const currentBound = size !== null ? size : remaining;
      if (currentBound !== null && currentBound < neededMin) {
        if (remaining !== null && remaining >= neededMin && neededMin <= maxBindingSize) {
          size = neededMin;
          handler._recordTelemetryWarningOnce(
            `remap-buffer-widen:${effectiveBgId}:${r.binding}:${neededMin}`,
            `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} size widened from ${currentBound}B to minBindingSize ${neededMin}B`
          );
        } else {
          const copyable = remaining !== null ? Math.min(currentBound, remaining) : currentBound;
          const srcBufId =
            typeof r.bufferId === 'number' && r.bufferId > 0
              ? r.bufferId
              : typeof r.resourceId === 'number' && r.resourceId > 0
                ? r.resourceId
                : 0;
          const paddedBuf =
            neededMin <= maxBindingSize
              ? acquireZeroPaddedBufferCopy(
                  handler,
                  srcBufId,
                  base.buffer,
                  r.bufferUsage,
                  effectiveOffset,
                  copyable,
                  neededMin
                )
              : null;
          if (paddedBuf) {
            if (dyn > 0) handler.telemetry.dynamicOffsetRemaps += 1;
            handler.telemetry.undersizedBufferZeroPads =
              (handler.telemetry.undersizedBufferZeroPads || 0) + 1;
            handler._remapLastUsedZeroPad = true;
            handler._recordTelemetryWarningOnce(
              `remap-buffer-zeropad:${effectiveBgId}:${r.binding}:${neededMin}`,
              `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} copied ${copyable}B into zero-padded ${neededMin}B buffer`
            );
            return { buffer: paddedBuf, offset: 0, size: neededMin };
          }
          countBindGroupFallback(handler, 'remap_buffer_undersized');
          handler._remapLastUsedDummy = true;
          handler._recordTelemetryWarningOnce(
            `remap-buffer-undersized:${effectiveBgId}:${r.binding}:${neededMin}`,
            `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} buffer (${currentBound}B) smaller than minBindingSize ${neededMin}B; using dummy buffer`
          );
          return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
        }
      }
    }

    if (!isUniform) {
      const finalStorageBound = size !== null ? size : remaining;
      if (finalStorageBound !== null && finalStorageBound < 4) {
        handler._remapLastUsedDummy = true;
        return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
      }
    }

    if (dyn > 0) handler.telemetry.dynamicOffsetRemaps += 1;
    const folded = { buffer: base.buffer, offset: effectiveOffset };
    if (size !== null) folded.size = size;
    return folded;
  }

  function recordRemapDepResourceId(deps, rid) {
    if (!deps || !Number.isInteger(rid) || rid <= 0) return;
    if (deps.resourceIds === null) {
      deps.resourceIds = [rid];
    } else if (deps.resourceIds.indexOf(rid) === -1) {
      deps.resourceIds.push(rid);
    }
  }

  function recordRemapBoundExtraObject(deps, boundRes) {
    if (!deps || !boundRes || typeof boundRes !== 'object') return;
    const obj = boundRes.buffer ? boundRes.buffer : boundRes;
    if (!obj || typeof obj !== 'object') return;
    if (deps.extraObjs === null) {
      deps.extraObjs = [obj];
    } else if (deps.extraObjs.indexOf(obj) === -1) {
      deps.extraObjs.push(obj);
    }
  }

  function recordRemapTextureDep(deps, texId, texObj) {
    if (!deps || !Number.isInteger(texId) || texId <= 0 || !texObj) return;
    recordRemapDepResourceId(deps, texId);
    if (deps.texIds === null) {
      deps.texIds = [texId];
      deps.texObjs = [texObj];
    } else if (deps.texIds.indexOf(texId) === -1) {
      deps.texIds.push(texId);
      deps.texObjs.push(texObj);
    }
  }

  function recordRemapBufferDep(deps, bufId, bufObj) {
    if (!deps || !Number.isInteger(bufId) || bufId <= 0 || !bufObj) return;
    recordRemapDepResourceId(deps, bufId);
    if (deps.bufIds === null) {
      deps.bufIds = [bufId];
      deps.bufObjs = [bufObj];
    } else if (deps.bufIds.indexOf(bufId) === -1) {
      deps.bufIds.push(bufId);
      deps.bufObjs.push(bufObj);
    }
  }

  function recordRemapSamplerDep(deps, smpId, smpObj) {
    if (!deps || !Number.isInteger(smpId) || smpId <= 0 || !smpObj) return;
    recordRemapDepResourceId(deps, smpId);
    if (deps.smpIds === null) {
      deps.smpIds = [smpId];
      deps.smpObjs = [smpObj];
    } else if (deps.smpIds.indexOf(smpId) === -1) {
      deps.smpIds.push(smpId);
      deps.smpObjs.push(smpObj);
    }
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

  function remapPickResourceForBinding(
    handler,
    b,
    available,
    usedIndices,
    dynOffsets,
    effectiveBgId,
    preferExactBinding = false
  ) {
    const guards = getLayoutGuards();
    const proc = handler.processor || null;
    const activeDeps = handler._activeRemapDeps || null;
    let rejectedUnfixableViewDimKind = null;
    let rejectedIntCandIdx = -1;
    let rejectedIntCandFormat = null;
    let rejectedIntCandSampleType = null;
    let exactIdx = -1;
    if (preferExactBinding && Number.isInteger(b.binding)) {
      for (let k = 0; k < available.length; k += 1) {
        if (!usedIndices.has(k) && available[k] && available[k].binding === b.binding) {
          exactIdx = k;
          break;
        }
      }
    }
    const scanLen = available.length;
    for (let pass = 0; pass < 2; pass += 1) {
      for (let step = 0; step < scanLen; step += 1) {
        let i;
        if (exactIdx >= 0) {
          if (step === 0) i = exactIdx;
          else i = step <= exactIdx ? step - 1 : step;
        } else {
          i = step;
        }
        if (usedIndices.has(i)) continue;
        const r = available[i];
        if (!r || !r.resource || r.isDummy || r.resource.destroyed === true) continue;
        if (isMarkedDestroyedObject(handler, r.resource)) continue;
        if (b.kind === 'uniform') {
          if (
            !isBufferBindingResource(r.resource) ||
            r.resource.buffer.destroyed === true ||
            isMarkedDestroyedObject(handler, r.resource.buffer)
          ) {
            continue;
          }
          const isBuf =
            r.kind === 'uniform' || r.kind === 'storage' || r.kind === 'read-only-storage';
          if (!isBuf) continue;
          if (pass === 0 && r.kind !== 'uniform') continue;
          if (r.bufferUsage !== null && r.bufferUsage !== undefined) {
            if ((r.bufferUsage & GPU_BUFFER_USAGE_UNIFORM) === 0) continue;
          } else if (r.kind !== 'uniform') {
            continue;
          }
          let bufCand = r;
          let liveBufForDep = r.bufferObj || r.resource.buffer;
          if (Number.isInteger(r.bufferId) && r.bufferId > 0 && proc && proc.buffers) {
            const liveBuf = proc.buffers.get(r.bufferId);
            if (!liveBuf || liveBuf.destroyed === true) continue;
            if (r.bufferObj && liveBuf !== r.bufferObj) {
              // Buffer ID was recreated with a new GPUBuffer; bind the new live buffer.
              const newRes = { buffer: liveBuf, offset: r.resource.offset || 0 };
              if (typeof r.resource.size === 'number') newRes.size = r.resource.size;
              bufCand = {
                binding: r.binding,
                kind: r.kind,
                resource: newRes,
                bufferId: r.bufferId,
                bufferUsage: typeof liveBuf.usage === 'number' ? liveBuf.usage : r.bufferUsage,
                bufferSize: typeof liveBuf.size === 'number' ? liveBuf.size : undefined,
                hasDynamicOffset: r.hasDynamicOffset,
                dynamicOffsetIndex: r.dynamicOffsetIndex,
              };
            }
            liveBufForDep = liveBuf;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.bufferId) && r.bufferId > 0) {
            recordRemapBufferDep(activeDeps, r.bufferId, liveBufForDep);
          }
          return handler._remapBufferResourceWithDynamicOffset(bufCand, b, dynOffsets, effectiveBgId);
        }
        if (b.kind === 'read-only-storage' || b.kind === 'storage') {
          if (
            !isBufferBindingResource(r.resource) ||
            r.resource.buffer.destroyed === true ||
            isMarkedDestroyedObject(handler, r.resource.buffer)
          ) {
            continue;
          }
          const isBuf =
            r.kind === 'uniform' || r.kind === 'storage' || r.kind === 'read-only-storage';
          if (!isBuf) continue;
          if (
            pass === 0 &&
            !(r.kind === b.kind || (b.kind === 'read-only-storage' && r.kind === 'storage'))
          ) {
            continue;
          }
          if (r.bufferUsage !== null && r.bufferUsage !== undefined) {
            if ((r.bufferUsage & GPU_BUFFER_USAGE_STORAGE) === 0) continue;
          } else if (
            !(
              r.kind === 'storage' ||
              (b.kind === 'read-only-storage' && r.kind === 'read-only-storage')
            )
          ) {
            continue;
          }
          let bufCand = r;
          let liveBufForDep = r.bufferObj || r.resource.buffer;
          if (Number.isInteger(r.bufferId) && r.bufferId > 0 && proc && proc.buffers) {
            const liveBuf = proc.buffers.get(r.bufferId);
            if (!liveBuf || liveBuf.destroyed === true) continue;
            if (r.bufferObj && liveBuf !== r.bufferObj) {
              const newRes = { buffer: liveBuf, offset: r.resource.offset || 0 };
              if (typeof r.resource.size === 'number') newRes.size = r.resource.size;
              bufCand = {
                binding: r.binding,
                kind: r.kind,
                resource: newRes,
                bufferId: r.bufferId,
                bufferUsage: typeof liveBuf.usage === 'number' ? liveBuf.usage : r.bufferUsage,
                bufferSize: typeof liveBuf.size === 'number' ? liveBuf.size : undefined,
                hasDynamicOffset: r.hasDynamicOffset,
                dynamicOffsetIndex: r.dynamicOffsetIndex,
              };
            }
            liveBufForDep = liveBuf;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.bufferId) && r.bufferId > 0) {
            recordRemapBufferDep(activeDeps, r.bufferId, liveBufForDep);
          }
          return handler._remapBufferResourceWithDynamicOffset(bufCand, b, dynOffsets, effectiveBgId);
        }
        if (pass > 0) continue;
        if (b.kind === 'texture') {
          if (r.kind !== 'texture') continue;
          if (!isNonBufferBindingResource(r.resource) || isSamplerResource(r.resource)) continue;
          if (r.resource.texture && r.resource.texture.destroyed === true) continue;
          let chosenView = r.resource;
          let liveTexForDep = r.textureObj || null;
          if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && proc && proc.textures) {
            const liveTex = proc.textures.get(r.planeTextureId);
            if (!liveTex || liveTex.destroyed === true) continue;
            liveTexForDep = liveTex;
            if (r.textureObj && liveTex !== r.textureObj) {
              const refreshedView = handler._textureView(
                r.planeTextureId,
                r.viewDesc || EMPTY_TEXTURE_VIEW_DESC
              );
              if (!refreshedView || refreshedView.destroyed === true) {
                handler._packetError = null;
                continue;
              }
              chosenView = refreshedView;
            }
          }
          if (
            r.textureUsage !== null &&
            r.textureUsage !== undefined &&
            (r.textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
          ) {
            continue;
          }
          const expectedDim = b.viewDimension || '2d';
          const candViewDim =
            r.viewDimension ||
            (chosenView && chosenView.viewDesc && chosenView.viewDesc.dimension) ||
            null;
          if (guards && (r.textureDimension || candViewDim)) {
            const p = _scratchViewDimParams;
            p.textureDimension = r.textureDimension || (candViewDim === '3d' ? '3d' : candViewDim === '1d' ? '1d' : '2d');
            p.depthOrArrayLayers =
              typeof r.depthOrArrayLayers === 'number' && r.depthOrArrayLayers > 0
                ? r.depthOrArrayLayers
                : 1;
            p.width = null;
            p.height = null;
            p.viewDimension = candViewDim;
            p.baseArrayLayer =
              r.viewDesc && typeof r.viewDesc.baseArrayLayer === 'number'
                ? r.viewDesc.baseArrayLayer
                : 0;
            p.arrayLayerCount =
              r.viewDesc && typeof r.viewDesc.arrayLayerCount === 'number'
                ? r.viewDesc.arrayLayerCount
                : 0;
            p.entryViewDimension = expectedDim;
            p.isStorageTexture = false;
            p.multisampled = Boolean(b.multisampled);
            const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
            if (vd.useDummy) {
              if (!rejectedUnfixableViewDimKind && r.binding === b.binding) {
                rejectedUnfixableViewDimKind = vd.mismatchKind;
              }
              continue;
            }
          }
          if (candViewDim && candViewDim !== expectedDim) continue;
          if (
            r.multisampled !== undefined &&
            r.multisampled !== null &&
            Boolean(r.multisampled) !== Boolean(b.multisampled)
          ) {
            continue;
          }
          if (r.textureFormat) {
            const expectedSampleType = b.sampleType || 'float';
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
                  chosenView.destroyed !== true
                ) {
                  // Reuse the already-created live twin view directly.
                } else {
                  const texMeta =
                    (handler.textureMeta && handler.textureMeta.get(r.planeTextureId)) ||
                    (proc && proc._textureMeta && proc._textureMeta.get(r.planeTextureId)) ||
                    null;
                  const twinView = twins.getOrCreateTwinView(
                    r.planeTextureId,
                    liveTexForDep,
                    texMeta,
                    r.viewDesc || EMPTY_TEXTURE_VIEW_DESC,
                    expectedSampleType
                  );
                  if (twinView && twinView.destroyed !== true) {
                    chosenView = twinView;
                  } else {
                    if (
                      rejectedIntCandIdx < 0 &&
                      expectedSampleType !== 'uint' &&
                      expectedSampleType !== 'sint' &&
                      expectedSampleType !== 'depth'
                    ) {
                      const intSampleType = classifyIntegerTextureSampleType(effectiveCandFormat);
                      if (intSampleType) {
                        rejectedIntCandIdx = i;
                        rejectedIntCandFormat = effectiveCandFormat;
                        rejectedIntCandSampleType = intSampleType;
                      }
                    }
                    continue;
                  }
                }
              } else {
                if (
                  rejectedIntCandIdx < 0 &&
                  expectedSampleType !== 'uint' &&
                  expectedSampleType !== 'sint' &&
                  expectedSampleType !== 'depth'
                ) {
                  const intSampleType = classifyIntegerTextureSampleType(effectiveCandFormat);
                  if (intSampleType) {
                    rejectedIntCandIdx = i;
                    rejectedIntCandFormat = effectiveCandFormat;
                    rejectedIntCandSampleType = intSampleType;
                  }
                }
                continue;
              }
            } else if (
              expectedSampleType === 'depth' &&
              Number.isInteger(r.planeTextureId) &&
              r.planeTextureId > 0 &&
              (r.isTwinView ||
                (isCombinedDepthStencilFormat(r.textureFormat) && candAspect === 'all'))
            ) {
              // Source was originally bound as a float twin or combined depth-stencil 'all' view;
              // bind a clean depth-only view for the depth slot.
              let depthViewDesc = r.viewDesc || EMPTY_TEXTURE_VIEW_DESC;
              if (isCombinedDepthStencilFormat(r.textureFormat) && (!depthViewDesc.aspect || depthViewDesc.aspect === 'all')) {
                depthViewDesc = copyViewDescWithOverrides(depthViewDesc, { aspect: 'depth-only' });
              }
              const rawDepthView = handler._textureView(r.planeTextureId, depthViewDesc);
              if (!rawDepthView || rawDepthView.destroyed === true) {
                handler._packetError = null;
                continue;
              }
              chosenView = rawDepthView;
            }
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && liveTexForDep) {
            recordRemapTextureDep(activeDeps, r.planeTextureId, liveTexForDep);
          }
          return chosenView;
        }
        if (b.kind === 'storage-texture') {
          if (r.kind !== 'storage-texture') continue;
          if (!isNonBufferBindingResource(r.resource) || isSamplerResource(r.resource)) continue;
          if (r.resource.texture && r.resource.texture.destroyed === true) continue;
          if (r.multisampled === true) continue;
          let chosenView = r.resource;
          let liveTexForDep = r.textureObj || null;
          if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && proc && proc.textures) {
            const liveTex = proc.textures.get(r.planeTextureId);
            if (!liveTex || liveTex.destroyed === true) continue;
            liveTexForDep = liveTex;
            if (r.textureObj && liveTex !== r.textureObj) {
              const refreshViewDesc =
                r.viewDesc && r.viewDesc.mipLevelCount === 1
                  ? r.viewDesc
                  : copyViewDescWithOverrides(r.viewDesc || EMPTY_TEXTURE_VIEW_DESC, {
                      mipLevelCount: 1,
                    });
              const refreshedView = handler._textureView(
                r.planeTextureId,
                refreshViewDesc
              );
              if (!refreshedView || refreshedView.destroyed === true) {
                handler._packetError = null;
                continue;
              }
              chosenView = refreshedView;
            }
          }
          if (
            r.textureUsage !== null &&
            r.textureUsage !== undefined &&
            (r.textureUsage & GPU_TEXTURE_USAGE_STORAGE_BINDING) === 0
          ) {
            continue;
          }
          const expectedDim = b.viewDimension || '2d';
          const candViewDim =
            r.viewDimension ||
            (chosenView && chosenView.viewDesc && chosenView.viewDesc.dimension) ||
            null;
          if (guards && (r.textureDimension || candViewDim)) {
            const p = _scratchViewDimParams;
            p.textureDimension = r.textureDimension || (candViewDim === '3d' ? '3d' : candViewDim === '1d' ? '1d' : '2d');
            p.depthOrArrayLayers =
              typeof r.depthOrArrayLayers === 'number' && r.depthOrArrayLayers > 0
                ? r.depthOrArrayLayers
                : 1;
            p.width = null;
            p.height = null;
            p.viewDimension = candViewDim;
            p.baseArrayLayer =
              r.viewDesc && typeof r.viewDesc.baseArrayLayer === 'number'
                ? r.viewDesc.baseArrayLayer
                : 0;
            p.arrayLayerCount =
              r.viewDesc && typeof r.viewDesc.arrayLayerCount === 'number'
                ? r.viewDesc.arrayLayerCount
                : 0;
            p.entryViewDimension = expectedDim;
            p.isStorageTexture = true;
            p.multisampled = false;
            const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
            if (vd.useDummy) {
              if (!rejectedUnfixableViewDimKind && r.binding === b.binding) {
                rejectedUnfixableViewDimKind = vd.mismatchKind;
              }
              continue;
            }
          }
          if (candViewDim && candViewDim !== expectedDim) continue;
          if (r.textureFormat && b.storageFormat && r.textureFormat !== b.storageFormat) {
            continue;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && liveTexForDep) {
            recordRemapTextureDep(activeDeps, r.planeTextureId, liveTexForDep);
          }
          if (
            b.access !== 'read-only' &&
            Number.isInteger(r.planeTextureId) &&
            r.planeTextureId > 0
          ) {
            const twins = resolveTextureTwins(handler);
            if (twins && typeof twins.markTextureWritten === 'function') {
              twins.markTextureWritten(r.planeTextureId);
            }
          }
          return chosenView;
        }
        if (b.kind === 'sampler') {
          if (r.kind !== 'sampler') continue;
          if (!isNonBufferBindingResource(r.resource) || isTextureViewResource(r.resource)) {
            continue;
          }
          let chosenSmp = r.resource;
          if (Number.isInteger(r.samplerId) && r.samplerId > 0 && proc && proc.samplers) {
            const liveSmp = proc.samplers.get(r.samplerId);
            if (!liveSmp || liveSmp.destroyed === true) continue;
            chosenSmp = liveSmp;
          }
          if (
            r.comparison !== undefined &&
            r.comparison !== null &&
            Boolean(r.comparison) !== Boolean(b.comparison)
          ) {
            continue;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.samplerId) && r.samplerId > 0) {
            recordRemapSamplerDep(activeDeps, r.samplerId, chosenSmp);
          }
          return chosenSmp;
        }
      }
    }
    if (b.kind === 'sampler') {
      const samplerKind = b.comparison ? 'comparison' : 'filtering';
      const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
      if (fallbackSampler) {
        handler.telemetry.fallbackSamplersBound += 1;
        return fallbackSampler;
      }
    }
    if (rejectedUnfixableViewDimKind && guards && handler.telemetry) {
      guards.recordViewDimUnfixable(handler.telemetry, rejectedUnfixableViewDimKind);
    }
    if (rejectedIntCandIdx >= 0 && rejectedIntCandSampleType) {
      if (!handler._remapDummyFloatTexBindings) {
        handler._remapDummyFloatTexBindings = [];
      }
      handler._remapDummyFloatTexBindings.push(b);
    }
    handler._remapLastUsedDummy = true;
    return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
  }

  // Post-pick pass (after all explicit uint/sint bindings have claimed their real integer views):
  // pair any remaining dummy float texture slots with still-unused integer textures in `available`
  // so auto-layout remaps record sample-type hints without stealing integer views from uint/sint slots.
  function collectRemapSampleTypeDummies(
    handler,
    dummyFloatBindings,
    available,
    usedIndices,
    preferExactBinding
  ) {
    if (!dummyFloatBindings || dummyFloatBindings.length === 0 || !available || available.length === 0) {
      return null;
    }
    let out = null;
    const scanLen = available.length;
    for (let bi = 0; bi < dummyFloatBindings.length; bi += 1) {
      const b = dummyFloatBindings[bi];
      if (!b || b.kind !== 'texture') continue;
      const expectedDim = b.viewDimension || '2d';
      let exactIdx = -1;
      if (preferExactBinding && Number.isInteger(b.binding)) {
        for (let k = 0; k < scanLen; k += 1) {
          if (!usedIndices.has(k) && available[k] && available[k].binding === b.binding) {
            exactIdx = k;
            break;
          }
        }
      }
      for (let step = 0; step < scanLen; step += 1) {
        const i = exactIdx >= 0 ? (step === 0 ? exactIdx : step <= exactIdx ? step - 1 : step) : step;
        if (usedIndices.has(i)) continue;
        const r = available[i];
        if (!r || !r.resource || r.isDummy || r.resource.destroyed === true) continue;
        if (r.kind !== 'texture' || !r.textureFormat) continue;
        if (
          r.textureUsage !== null &&
          r.textureUsage !== undefined &&
          (r.textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
        ) {
          continue;
        }
        const candViewDim =
          r.viewDimension || (r.resource.viewDesc && r.resource.viewDesc.dimension) || null;
        if (candViewDim && candViewDim !== expectedDim) continue;
        if (
          r.multisampled !== undefined &&
          r.multisampled !== null &&
          Boolean(r.multisampled) !== Boolean(b.multisampled)
        ) {
          continue;
        }
        const candAspect = (r.viewDesc && r.viewDesc.aspect) || 'all';
        const effectiveCandFormat = resolveEffectiveViewFormat(r.textureFormat, candAspect);
        const intSampleType = classifyIntegerTextureSampleType(effectiveCandFormat);
        if (!intSampleType) continue;
        usedIndices.add(i);
        if (out === null) out = [];
        out.push({
          binding: b.binding,
          format: effectiveCandFormat,
          sampleType: intSampleType,
        });
        break;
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
        if (oldestEntry.texture) markDestroyedDummyObject(handler, oldestEntry.texture);
        if (oldestEntry.view) markDestroyedDummyObject(handler, oldestEntry.view);
        if (oldestEntry.buffer) markDestroyedDummyObject(handler, oldestEntry.buffer);
        if (oldestEntry.sampler) markDestroyedDummyObject(handler, oldestEntry.sampler);
      }
      destroyDummyEntry(oldestEntry);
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
      let entry = handler.dummies.get(key);
      if (
        entry &&
        (!entry.buffer ||
          entry.buffer.destroyed === true ||
          (typeof entry.buffer.size === 'number' && entry.buffer.size < size))
      ) {
        handler.dummies.delete(key);
        entry = undefined;
      }
      if (!entry) {
        evictOldestDummyIfFull(handler);
        const buffer = handler.device.createBuffer({
          size,
          usage: GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
        });
        entry = { buffer };
        handler.dummies.set(key, entry);
      } else if (handler.dummies.size > 1) {
        handler.dummies.delete(key);
        handler.dummies.set(key, entry);
      }
      return { buffer: entry.buffer };
    }
    if (layoutEntry.sampler) {
      const samplerType = layoutEntry.sampler.type || 'filtering';
      const key = `sampler:${samplerType}`;
      let entry = handler.dummies.get(key);
      if (entry && (!entry.sampler || entry.sampler.destroyed === true)) {
        handler.dummies.delete(key);
        entry = undefined;
      }
      if (!entry) {
        evictOldestDummyIfFull(handler);
        const desc = samplerType === 'comparison' ? { compare: 'always' } : {};
        entry = { sampler: handler.device.createSampler(desc) };
        handler.dummies.set(key, entry);
      }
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
    let entry = handler.dummies.get(key);
    if (
      entry &&
      (!entry.view ||
        entry.view.destroyed === true ||
        (entry.texture && entry.texture.destroyed === true))
    ) {
      handler.dummies.delete(key);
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
      handler.dummies.set(key, entry);
    }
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
  const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;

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
      if (cache && rec.cacheKey !== undefined) {
        cache.delete(rec.cacheKey);
      }
      retireOrDestroyPaddedBuffer(handler, rec.buffer, rec.paddedSize);
      evicted += 1;
    }
    return evicted;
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
    let existing = cache ? cache.get(cacheKey) : undefined;
    let paddedBuf = existing && existing.buffer ? existing.buffer : existing;
    if (paddedBuf && paddedBuf.destroyed !== true) {
      if (cache && cache.size > 1) {
        cache.delete(cacheKey);
        cache.set(cacheKey, existing);
      }
    } else {
      if (existing && cache) {
        cache.delete(cacheKey);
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
        cacheKey,
      };
      if (cache) {
        cache.set(cacheKey, record);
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
          if (oldestRec && oldestRec.resourceId !== undefined) {
            removePaddedBufferFromSourceIndex(handler, oldestRec);
          }
          const oldestBuf = oldestRec && oldestRec.buffer ? oldestRec.buffer : oldestRec;
          retireOrDestroyPaddedBuffer(
            handler,
            oldestBuf,
            oldestRec && oldestRec.paddedSize ? oldestRec.paddedSize : 0
          );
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

  // ---- CreateBindGroup2, SetBindGroup2, CreateSampler2 ----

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
      return false;
    }
    if (record.layout && record.layout.destroyed === true) {
      handler._packetError = `bind group ${id}: bind group layout ${layoutId} is destroyed`;
      return false;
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
    let writableStorageTexIds = null;
    let sampleTypeDummies = null;
    const textureTwins = resolveTextureTwins(handler);
    const entryByBinding = record.entryByBinding || null;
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

      let realResource = null;
      let entryResource = null;
      let entryUsedDummy = false;
      let entryUsedTwin = false;
      let resolvedBufferObj = null;
      let resolvedTextureObj = null;
      let bufferUsage = null;
      let bufferRequestedUsage = null;
      let bufferSizeKnown = null;
      let textureUsage = null;
      let textureFormat = null;
      let textureViewDimension = null;
      let textureDimensionKnown = null;
      let textureLayersKnown = null;
      let textureMultisampled = null;
      let textureViewDescUsed = null;
      let samplerComparison = null;
      if (resourceId === 0) {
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
      } else if (type === BIND_RESOURCE_TYPE.BUFFER) {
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
            handler._recordTelemetryWarningOnce(
              `bg-buffer-unaligned-offset:${layoutId}:${effectiveBinding}:${offsetAlignment}`,
              `bind group ${id}: binding ${effectiveBinding} offset ${bufOffset} not aligned to ${offsetAlignment}B; using dummy buffer`
            );
            entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
            entryUsedDummy = true;
          } else if (bufferSize !== null && bufOffset >= bufferSize) {
            if (layoutEntry) {
              countBindGroupFallback(handler, 'buffer_oob');
              handler._recordTelemetryWarningOnce(
                `bg-buffer-oob:${layoutId}:${binding}`,
                `bind group ${id}: binding ${binding} offset ${bufOffset} exceeds buffer size ${bufferSize}; using dummy buffer`
              );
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
                handler._recordTelemetryWarningOnce(
                  `bg-buffer-max-size:${layoutId}:${effectiveBinding}:${maxBindingSize}`,
                  `bind group ${id}: binding ${effectiveBinding} size ${rawBoundSize} clamped to maxBindingSize ${effectiveSize}`
                );
              }
              if (isStorageBufLayout) {
                const curStorageSize = effectiveSize > 0 ? effectiveSize : remaining;
                if (curStorageSize !== null && curStorageSize < 4 && minBindingSize <= 0) {
                  undersizedForLayout = true;
                  handler._recordTelemetryWarningOnce(
                    `bg-storage-size-too-small:${layoutId}:${effectiveBinding}`,
                    `bind group ${id}: binding ${effectiveBinding} storage buffer size ${curStorageSize} < 4B; using dummy buffer`
                  );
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
                  handler._recordTelemetryWarningOnce(
                    `bg-buffer-widen:${layoutId}:${binding}:${neededMin}`,
                    `bind group ${id}: binding ${binding} size widened to layout minBindingSize ${neededMin}`
                  );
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
                    handler._recordTelemetryWarningOnce(
                      `bg-buffer-zeropad:${layoutId}:${binding}:${neededMin}`,
                      `bind group ${id}: binding ${binding} copied ${copyable}B into zero-padded ${neededMin}B buffer`
                    );
                  } else {
                    handler._recordTelemetryWarningOnce(
                      `bg-buffer-undersized:${layoutId}:${binding}:${neededMin}`,
                      `bind group ${id}: binding ${binding} buffer smaller than minBindingSize ${neededMin}; using dummy buffer`
                    );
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
                handler._recordTelemetryWarningOnce(
                  `bg-kind-mismatch:${layoutId}:${binding}:buffer`,
                  `bind group ${id}: binding ${binding} buffer resource mismatches layout entry; substituting dummy resource`
                );
                entryResource = handler._fallbackResourceForLayoutEntry(layoutEntry, false, effectiveBinding);
                entryUsedDummy = true;
              } else if (bufferUsageMismatch) {
                countBindGroupFallback(handler, 'buffer_usage_mismatch');
                handler._recordTelemetryWarningOnce(
                  `bg-buffer-usage-mismatch:${layoutId}:${binding}:${bufLayoutType}`,
                  `bind group ${id}: binding ${binding} buffer usage 0x${bufferUsage.toString(16)} lacks required ${bufLayoutType} usage; using dummy buffer`
                );
                entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
                entryUsedDummy = true;
              } else {
                entryResource = realResource;
              }
            }
          }
        } else if (layoutEntry) {
          handler.telemetry.missingResourceFallbacks += 1;
          handler._recordTelemetryWarningOnce(
            `bg-missing-buffer:${layoutId}:${effectiveBinding}:${resourceId}`,
            `bind group ${id}: binding ${effectiveBinding} buffer ${resourceId} unavailable; substituting dummy resource`
          );
          entryResource = handler._fallbackResourceForLayoutEntry(
            layoutEntry,
            true,
            effectiveBinding
          );
          entryUsedDummy = true;
        }
      } else if (type === BIND_RESOURCE_TYPE.TEXTURE_VIEW) {
        const viewDesc =
          (view.getUint32(o + 32, true) |
            view.getUint32(o + 36, true) |
            view.getUint32(o + 40, true) |
            view.getUint32(o + 44, true)) === 0
            ? EMPTY_TEXTURE_VIEW_DESC
            : decodeTextureViewDesc(view, o + 32, scratchViewDesc);
        const texFormat = handler._resolveTextureFormat(resourceId, viewDesc);
        const texMeta = handler.textureMeta.get(resourceId) || null;
        const texObj = handler.processor.textures.get(resourceId) || null;
        const texLive = Boolean(
          texObj && texObj.destroyed !== true && typeof texObj.createView === 'function'
        );
        if (!texLive) {
          if (viewDesc && viewDesc !== EMPTY_TEXTURE_VIEW_DESC) {
            textureViewDescUsed = viewDesc;
          }
          if (layoutEntry) {
            handler.telemetry.missingResourceFallbacks += 1;
            handler._recordTelemetryWarningOnce(
              `bg-missing-texture:${layoutId}:${effectiveBinding}:${resourceId}`,
              `bind group ${id}: binding ${effectiveBinding} texture ${resourceId} unavailable; substituting dummy resource`
            );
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
          } else if (texObj && typeof texObj.usage === 'number') {
            textureUsage = texObj.usage;
          } else if (texObj && texObj.desc && typeof texObj.desc.usage === 'number') {
            textureUsage = texObj.desc.usage;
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
            handler._recordTelemetryWarningOnce(
              `bg-kind-mismatch:${layoutId}:${binding}:texture`,
              `bind group ${id}: binding ${binding} texture resource mismatches layout entry; substituting dummy resource`
            );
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
              handler._recordTelemetryWarningOnce(
                `bg-storage-format-unsupported:${texFormat}:${binding}`,
                `bind group ${id}: binding ${binding} storageTexture format ${texFormat} unsupported${
                  resolvedStorage.reason ? ` (${resolvedStorage.reason})` : ''
                }; substituting dummy storage texture`
              );
              entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
              entryUsedDummy = true;
            } else if (textureMultisampled === true) {
              countBindGroupFallback(handler, 'storage_multisampled');
              handler._recordTelemetryWarningOnce(
                `bg-storage-multisampled:${layoutId}:${effectiveBinding}`,
                `bind group ${id}: binding ${effectiveBinding} multisampled texture cannot bind as storageTexture; substituting dummy storage texture`
              );
              entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
              entryUsedDummy = true;
            } else if (
              textureUsage !== null &&
              (textureUsage & GPU_TEXTURE_USAGE_STORAGE_BINDING) === 0
            ) {
              countBindGroupFallback(handler, 'storage_usage_mismatch');
              handler._recordTelemetryWarningOnce(
                `bg-storage-usage-mismatch:${layoutId}:${effectiveBinding}`,
                `bind group ${id}: binding ${effectiveBinding} texture usage 0x${textureUsage.toString(16)} lacks STORAGE_BINDING; substituting dummy storage texture`
              );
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
                handler._recordTelemetryWarningOnce(
                  `bg-storage-format-mismatch:${layoutId}:${effectiveBinding}:${effectiveStorageFormat}:${expectedStorageFormat}`,
                  `bind group ${id}: binding ${effectiveBinding} storageTexture format ${effectiveStorageFormat} mismatches layout ${expectedStorageFormat}; substituting dummy storage texture`
                );
                entryResource = handler._dummyResource(layoutEntry, effectiveBinding);
                entryUsedDummy = true;
              } else if (
                effectiveStorageFormat &&
                !isStorageAccessCompatible(effectiveStorageFormat, expectedStorageAccess, handler.device)
              ) {
                countBindGroupFallback(handler, 'storage_access_unsupported');
                handler._recordTelemetryWarningOnce(
                  `bg-storage-access-unsupported:${layoutId}:${effectiveBinding}:${effectiveStorageFormat}:${expectedStorageAccess}`,
                  `bind group ${id}: binding ${effectiveBinding} storageTexture format ${effectiveStorageFormat} unsupported for ${expectedStorageAccess}; substituting dummy storage texture`
                );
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
                  handler._recordTelemetryWarningOnce(
                    `bg-storage-dim-mismatch:${layoutId}:${effectiveBinding}:${textureViewDimension}:${expectedStorageDim}`,
                    `bind group ${id}: binding ${effectiveBinding} storageTexture dimension ${textureViewDimension} mismatches layout ${expectedStorageDim}; substituting dummy storage texture`
                  );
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
                    handler._recordTelemetryWarningOnce(
                      resolvedStorage && resolvedStorage.needsLinearSiblingView
                        ? `bg-storage-linear-view-fallback:${texFormat}:${binding}`
                        : `bg-storage-view-fallback:${layoutId}:${effectiveBinding}:${resourceId}`,
                      resolvedStorage && resolvedStorage.needsLinearSiblingView
                        ? `bind group ${id}: binding ${binding} linear sibling view ${resolvedStorage.storageFormat} unavailable for ${texFormat}; substituting dummy storage texture`
                        : `bind group ${id}: binding ${effectiveBinding} storageTexture view unavailable for texture ${resourceId}; substituting dummy storage texture`
                    );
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
            let sampledViewDesc = viewDesc;
            let effectiveAspect = (viewDesc && viewDesc.aspect) || 'all';
            if (texFormat && isCombinedDepthStencilFormat(texFormat) && effectiveAspect === 'all') {
              effectiveAspect = expectedSampleType === 'uint' ? 'stencil-only' : 'depth-only';
              sampledViewDesc = copyViewDescWithOverrides(sampledViewDesc, { aspect: effectiveAspect });
            }
            const effectiveTexFormat = resolveEffectiveViewFormat(texFormat, effectiveAspect);
            if (effectiveTexFormat) textureFormat = effectiveTexFormat;

            const sampleTypeIncompatible = Boolean(
              effectiveTexFormat &&
                !isTextureSampleTypeCompatible(effectiveTexFormat, expectedSampleType, handler.device)
            );
            const needsTwin = Boolean(
              sampleTypeIncompatible &&
                textureTwins &&
                (expectedSampleType === 'float' || expectedSampleType === 'depth') &&
                !expectedMultisampled &&
                textureTwins.canCreateTwinForFormat(texFormat, effectiveTexFormat, expectedSampleType)
            );

            if (
              textureUsage !== null &&
              (textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
            ) {
              countBindGroupFallback(handler, 'texture_usage_mismatch');
              handler._recordTelemetryWarningOnce(
                `bg-texture-usage-mismatch:${layoutId}:${effectiveBinding}`,
                `bind group ${id}: binding ${effectiveBinding} texture usage 0x${textureUsage.toString(16)} lacks TEXTURE_BINDING; substituting dummy texture`
              );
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
              handler._recordTelemetryWarningOnce(
                `bg-texture-multisample-mismatch:${layoutId}:${effectiveBinding}:${textureMultisampled}:${expectedMultisampled}`,
                `bind group ${id}: binding ${effectiveBinding} texture multisampled=${textureMultisampled} mismatches layout multisampled=${expectedMultisampled}; substituting dummy texture`
              );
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
              handler._recordTelemetryWarningOnce(
                `bg-unfilterable-float:${effectiveTexFormat}:${binding}`,
                `bind group ${id}: binding ${binding} format ${effectiveTexFormat} requires unfilterable-float without float32-filterable; substituting filterable fallback`
              );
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
              countBindGroupFallback(handler, 'sample_type_mismatch');
              const actualSampleType = classifyIntegerTextureSampleType(effectiveTexFormat);
              if (actualSampleType) {
                if (sampleTypeDummies === null) sampleTypeDummies = [];
                sampleTypeDummies.push({
                  binding: effectiveBinding,
                  format: effectiveTexFormat,
                  sampleType: actualSampleType,
                });
              }
              handler._recordTelemetryWarningOnce(
                `bg-sample-type-mismatch:${layoutId}:${effectiveBinding}:${effectiveTexFormat}:${expectedSampleType}`,
                `bind group ${id}: binding ${effectiveBinding} format ${effectiveTexFormat} incompatible with layout sampleType ${expectedSampleType}; substituting dummy texture`
              );
              entryResource = handler._dummyResource(layoutEntry);
              entryUsedDummy = true;
            } else {
              const texDimForCheck = actualTexDim || '2d';
              const guards = getLayoutGuards();
              let dimCompatible = true;
              let sampledMismatchKind = null;
              if (guards) {
                let texWidth = null;
                let texHeight = null;
                if (expectedDim === 'cube' || expectedDim === 'cube-array') {
                  texWidth =
                    (texMeta && typeof texMeta.width === 'number' ? texMeta.width : null) ||
                    (texObj && typeof texObj.width === 'number' ? texObj.width : null) ||
                    (texObj &&
                    texObj.desc &&
                    texObj.desc.size &&
                    typeof texObj.desc.size.width === 'number'
                      ? texObj.desc.size.width
                      : null);
                  texHeight =
                    (texMeta && typeof texMeta.height === 'number' ? texMeta.height : null) ||
                    (texObj && typeof texObj.height === 'number' ? texObj.height : null) ||
                    (texObj &&
                    texObj.desc &&
                    texObj.desc.size &&
                    typeof texObj.desc.size.height === 'number'
                      ? texObj.desc.size.height
                      : null);
                }
                const p = _scratchViewDimParams;
                p.textureDimension = texDimForCheck;
                p.depthOrArrayLayers = baseLayers;
                p.width = texWidth;
                p.height = texHeight;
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
                  const texWidth =
                    (texMeta && typeof texMeta.width === 'number' ? texMeta.width : null) ||
                    (texObj && typeof texObj.width === 'number' ? texObj.width : null) ||
                    (texObj &&
                    texObj.desc &&
                    texObj.desc.size &&
                    typeof texObj.desc.size.width === 'number'
                      ? texObj.desc.size.width
                      : null);
                  const texHeight =
                    (texMeta && typeof texMeta.height === 'number' ? texMeta.height : null) ||
                    (texObj && typeof texObj.height === 'number' ? texObj.height : null) ||
                    (texObj &&
                    texObj.desc &&
                    texObj.desc.size &&
                    typeof texObj.desc.size.height === 'number'
                      ? texObj.desc.size.height
                      : null);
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
                handler._recordTelemetryWarningOnce(
                  `bg-texture-dim-mismatch:${layoutId}:${effectiveBinding}:${textureViewDimension}:${expectedDim}`,
                  `bind group ${id}: binding ${effectiveBinding} texture viewDimension ${textureViewDimension} (layers=${baseLayers}) incompatible with layout ${expectedDim}; substituting dummy texture`
                );
                entryResource = handler._dummyResource(layoutEntry);
                entryUsedDummy = true;
              } else if (needsTwin) {
                const twinView = textureTwins.getOrCreateTwinView(
                  resourceId,
                  texObj,
                  texMeta,
                  sampledViewDesc,
                  expectedSampleType
                );
                if (twinView) {
                  realResource = twinView;
                  entryResource = twinView;
                  textureViewDescUsed = sampledViewDesc;
                  entryUsedTwin = true;
                } else {
                  const resolvedView = handler._textureView(resourceId, sampledViewDesc);
                  if (resolvedView) {
                    realResource = resolvedView;
                    textureViewDescUsed = sampledViewDesc;
                  } else {
                    handler._packetError = null;
                  }
                  countBindGroupFallback(handler, 'sample_type_mismatch');
                  const actualSampleType = classifyIntegerTextureSampleType(effectiveTexFormat);
                  if (actualSampleType) {
                    if (sampleTypeDummies === null) sampleTypeDummies = [];
                    sampleTypeDummies.push({
                      binding: effectiveBinding,
                      format: effectiveTexFormat,
                      sampleType: actualSampleType,
                    });
                  }
                  handler._recordTelemetryWarningOnce(
                    `bg-sample-type-mismatch:${layoutId}:${effectiveBinding}:${effectiveTexFormat}:${expectedSampleType}`,
                    `bind group ${id}: binding ${effectiveBinding} format ${effectiveTexFormat} incompatible with layout sampleType ${expectedSampleType}; substituting dummy texture`
                  );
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
                  handler._recordTelemetryWarningOnce(
                    `bg-texture-view-fallback:${layoutId}:${effectiveBinding}:${resourceId}`,
                    `bind group ${id}: binding ${effectiveBinding} texture ${resourceId} createView failed; substituting dummy texture`
                  );
                  entryResource = handler._dummyResource(layoutEntry);
                  entryUsedDummy = true;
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
      } else if (type === BIND_RESOURCE_TYPE.SAMPLER) {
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
            handler._recordTelemetryWarningOnce(
              `bg-kind-mismatch:${layoutId}:${binding}:sampler`,
              `bind group ${id}: binding ${binding} sampler resource mismatches layout entry; substituting dummy resource`
            );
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
              handler._recordTelemetryWarningOnce(
                `bg-sampler-type-mismatch:${layoutId}:${effectiveBinding}:${expectedSamplerType}`,
                `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} incompatible with layout type ${expectedSamplerType}; substituting default sampler`
              );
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
            handler._recordTelemetryWarningOnce(
              `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`,
              `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; bound default ${samplerKind} sampler`
            );
          } else {
            entryResource = handler._dummyResource(layoutEntry);
            handler._recordTelemetryWarningOnce(
              `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`,
              `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; substituting dummy resource`
            );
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
            handler._recordTelemetryWarningOnce(
              `bg-missing-sampler:${layoutId}:${effectiveBinding}:${resourceId}`,
              `bind group ${id}: binding ${effectiveBinding} sampler ${resourceId} unavailable; bound default filtering sampler`
            );
          }
        }
      }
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
            resolvedTextureObj &&
            !kindMismatch
        );
        if (textureFormat !== null && (!descIsDummy || preserveLiveTextureMeta)) {
          descEntry.textureFormat = textureFormat;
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
        if (entryUsedTwin) descEntry.isTwinView = true;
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
        overLimits: true,
      });
      if (isBindingArrayBg && handler.telemetry) handler.telemetry.bindingArrayBindGroups += 1;
      handler._invalidateRemappedBindGroupsForBindGroup(id);
      dedupResIds.length = 0;
      dedupExtraObjs.length = 0;
      return true;
    }

    // W186: hot-path PresentX multi-plane bind-group cache for 2-entry (2D float texture + sampler)
    // plane-blit bind groups, keyed by (planeTextureId, viewFormat, sampler, layout) and invalidated
    // on texture/sampler/layout/device changes.
    let bindGroup = null;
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
            presentxViewDescKey = buildTextureViewKey(texDesc.viewDesc);
            presentxCacheKey = `px:${texDesc.planeTextureId}:${presentxTexGen}:${presentxViewFormat}:${presentxViewDescKey}:s=${gpuObjectId(
              smpDesc.resource
            )}:p=0:l=${gpuObjectId(record.layout)}:b=${texDesc.binding},${smpDesc.binding}`;
            presentxTexDesc = texDesc;
            presentxLiveTexture = liveTexture;
            presentxSmpDesc = smpDesc;
            const cached = handler.presentxBindGroupCache.get(presentxCacheKey);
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
      let fellBackToAllDummies = false;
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
    handler.processor.bindGroups.set(id, bindGroup);
    handler.bindGroupDescriptors.set(id, {
      id,
      layoutId,
      layout: record.layout,
      device: handler.device || null,
      deviceGen:
        typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0,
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
    });
    if (
      handler.processor._diagnosticsTracker &&
      typeof handler.processor._diagnosticsTracker.recordBindGroupFlags === 'function'
    ) {
      let dummyCount = 0;
      for (let dIdx = 0; dIdx < descriptorResources.length; dIdx += 1) {
        if (descriptorResources[dIdx] && descriptorResources[dIdx].isDummy) {
          dummyCount += 1;
        }
      }
      handler.processor._diagnosticsTracker.recordBindGroupFlags(id, dummyCount, 0);
    }
    if (isBindingArrayBg) handler.telemetry.bindingArrayBindGroups += 1;
    handler._invalidateRemappedBindGroupsForBindGroup(id);
    return true;
    } finally {
      dedupResIds.length = 0;
      dedupExtraObjs.length = 0;
      seenBindings.clear();
      for (let ci = 0; ci < bgEntryCount; ci += 1) {
        bgResources[ci] = null;
      }
    }
  }

  function sanitizeExplicitDynamicOffsets(handler, bindGroupId, bindGroupDesc, rawOffsets) {
    const slotMetaList =
      bindGroupDesc && bindGroupDesc.dynamicSlotMeta ? bindGroupDesc.dynamicSlotMeta : null;
    if (!slotMetaList || !rawOffsets || rawOffsets.length === 0) return rawOffsets;
    const len = rawOffsets.length;
    const cachedLimits = getCachedDeviceBufferLimits(handler);
    const uniformAlign = cachedLimits.minUniformAlign;
    const storageAlign = cachedLimits.minStorageAlign;
    let out = null;
    for (let i = 0; i < len; i += 1) {
      const slot = i < slotMetaList.length ? slotMetaList[i] : null;
      if (!slot) continue;
      const rawOff = rawOffsets[i];
      if (slot.isDummy) {
        if (rawOff !== 0) {
          if (!out) out = rawOffsets.slice();
          out[i] = 0;
          handler.telemetry.dynamicOffsetClamps += 1;
          handler._recordTelemetryWarningOnce(
            `sbg-dynoffset-dummy:${bindGroupDesc.layoutId}:${i}`,
            `SetBindGroup2: zeroed dynamicOffset[${i}]=${rawOff} for dummy fallback buffer in bind group ${bindGroupId}`
          );
        }
        continue;
      }
      const align = slot.type === 'uniform' ? uniformAlign : storageAlign;
      let effOff = rawOff;
      let adjusted = false;
      if (typeof effOff !== 'number' || !Number.isFinite(effOff) || effOff < 0) {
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
        effOff = maxAllowed > 0 && align > 0 ? Math.floor(maxAllowed / align) * align : 0;
        adjusted = true;
      }
      if (adjusted) {
        if (!out) out = rawOffsets.slice();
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

  function isBindGroupDescriptorLive(handler, bindGroup, bindGroupDesc) {
    if (!bindGroup || typeof bindGroup !== 'object' || bindGroup.destroyed === true) {
      return false;
    }
    if (!bindGroupDesc || typeof bindGroupDesc !== 'object') {
      return true;
    }
    if (bindGroupDesc.device !== undefined && bindGroupDesc.device !== handler.device) {
      return false;
    }
    const liveGen =
      typeof handler._cachedDeviceGeneration === 'number' ? handler._cachedDeviceGeneration : 0;
    if (bindGroupDesc.deviceGen !== undefined && bindGroupDesc.deviceGen !== liveGen) {
      return false;
    }
    if (
      typeof bindGroupDesc.layoutId === 'number' &&
      bindGroupDesc.layoutId > 0 &&
      bindGroupDesc.layout !== undefined
    ) {
      if (
        bindGroupDesc.layout &&
        (bindGroupDesc.layout.destroyed === true ||
          isMarkedDestroyedObject(handler, bindGroupDesc.layout))
      ) {
        return false;
      }
      const layoutRec = handler.bindGroupLayouts.get(bindGroupDesc.layoutId);
      if (!layoutRec || layoutRec.layout !== bindGroupDesc.layout) {
        return false;
      }
    }
    const resources = bindGroupDesc.resources;
    if (!Array.isArray(resources) || resources.length === 0) {
      return true;
    }
    const proc = handler.processor || null;
    const textures = proc && proc.textures;
    const buffers = proc && proc.buffers;
    const samplers = proc && proc.samplers;
    const destroyedSet = handler._destroyedDummyObjects || null;
    for (let i = 0; i < resources.length; i += 1) {
      const r = resources[i];
      if (!r) continue;
      const br = r.boundResource !== undefined ? r.boundResource : r.resource;
      if (br && typeof br === 'object') {
        if (br.destroyed === true) return false;
        if (br.buffer) {
          if (br.buffer.destroyed === true) return false;
          if (destroyedSet !== null && destroyedSet.has(br.buffer)) return false;
        }
        if (br.texture) {
          if (br.texture.destroyed === true) return false;
          if (destroyedSet !== null && destroyedSet.has(br.texture)) return false;
        }
        if (destroyedSet !== null && destroyedSet.has(br)) return false;
      }
      if (r.entryUsedDummy !== true) {
        if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && r.textureObj) {
          if (r.textureObj.destroyed === true) return false;
          if (textures && textures.get(r.planeTextureId) !== r.textureObj) return false;
        }
        if (Number.isInteger(r.bufferId) && r.bufferId > 0 && r.bufferObj) {
          if (r.bufferObj.destroyed === true) return false;
          if (buffers && buffers.get(r.bufferId) !== r.bufferObj) return false;
        }
        if (Number.isInteger(r.samplerId) && r.samplerId > 0 && r.resource) {
          if (r.resource.destroyed === true) return false;
          if (samplers && samplers.get(r.samplerId) !== r.resource) return false;
        }
      } else {
        if (
          Number.isInteger(r.planeTextureId) &&
          r.planeTextureId > 0 &&
          r.textureObj === null &&
          textures
        ) {
          const rematTex = textures.get(r.planeTextureId);
          if (rematTex && rematTex.destroyed !== true) return false;
        }
        if (Number.isInteger(r.bufferId) && r.bufferId > 0 && r.bufferObj === null && buffers) {
          const rematBuf = buffers.get(r.bufferId);
          if (rematBuf && rematBuf.destroyed !== true) return false;
        }
      }
    }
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
          return { bindGroup: replayedBg, bindGroupDesc: replayedDesc };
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
    const entryPool =
      handler._remapEntryPool ||
      (BindGroupEntryPoolCtor ? (handler._remapEntryPool = new BindGroupEntryPoolCtor()) : null);
    let pooledBatch = entryPool ? entryPool.acquire(resources.length) : null;
    const entries = pooledBatch ? pooledBatch.entries : new Array(resources.length);
    const dynamicSlotMeta = bindGroupDesc.dynamicSlotMeta || null;
    let rebuiltSampleTypeDummies = null;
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
            if (r.entryUsedDummy && le && le.texture && r.textureFormat) {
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
            const view = rebuildNeedsTwin
              ? twins.getOrCreateTwinView(
                  r.planeTextureId,
                  liveTex,
                  liveMeta,
                  effViewDesc,
                  expectedSampleType
                )
              : sampleTypeIncompatible
                ? null
                : handler._textureView(r.planeTextureId, effViewDesc);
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
    } catch (_err) {
      if (Array.isArray(layoutRec.entries)) {
        fellBackToAllDummies = true;
        try {
          const fallbackEntries = handler._buildAllDummyEntriesForLayout(layoutRec.entries, layoutId);
          rebuilt = handler.device.createBindGroup({
            layout: layoutRec.layout,
            entries: fallbackEntries,
          });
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
    handler._invalidateRemappedBindGroupsForBindGroup(bindGroupId);
    if (handler.telemetry) {
      handler.telemetry.staleBindGroupRebuilds =
        (handler.telemetry.staleBindGroupRebuilds || 0) + 1;
    }
    return { bindGroup: rebuilt, bindGroupDesc };
    } finally {
      if (!builtEntriesOk && pooledBatch && entryPool) {
        entryPool.release(pooledBatch, null);
      }
    }
  }

  function setBindGroup(handler, view, offset, payloadBytes) {
    if (!hasPacketBytes(view, offset, payloadBytes, SET_BIND_GROUP2_HEADER_BYTES)) return false;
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
    if (bindGroup && !isOverLimitBg && !isBindGroupDescriptorLive(handler, bindGroup, bindGroupDesc)) {
      const rebuilt = rebuildStaleBindGroupForSetBindGroup(handler, bindGroupId, bindGroupDesc);
      if (rebuilt && rebuilt.bindGroup) {
        bindGroup = rebuilt.bindGroup;
        bindGroupDesc = rebuilt.bindGroupDesc || bindGroupDesc;
      } else {
        // Never submit a GPUBindGroup referencing a destroyed texture/buffer/sampler!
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
    const layoutRec =
      bindGroupDesc && bindGroupDesc.layoutId
        ? handler.bindGroupLayouts.get(bindGroupDesc.layoutId) || null
        : null;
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
    MAX_LAYOUTS_BY_CONTENT,
    BIND_RESOURCE_TYPE,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    gpuObjectId,
    decodeCreateBindGroupLayoutHeader,
    decodeCreatePipelineLayoutHeader,
    decodeCreateBindGroup2Header,
    decodeBindGroupLayoutEntry,
    decodeSetBindGroup2Packet,
    decodeSampler2Packet,
    decodeTextureViewDesc,
    sanitizeSamplerDescriptor,
    normalizeDynamicOffsets,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
    isBufferBindingResource,
    isNonBufferBindingResource,
    isSamplerResource,
    isTextureViewResource,
    isRtArenaBinding,
    synthLayoutEntryForWgslBinding,
    parseRemappedBgKeyPipeline,
    parseRemappedBgKeyBindGroupId,
    addRemappedBgIndexes,
    removeRemappedBgFromPipelineIndex,
    removeRemappedBgFromBindGroupIndex,
    invalidateRemappedBindGroupsForPipeline,
    invalidateRemappedBindGroupsForBindGroup,
    cacheRemappedBindGroup,
    cachePresentXBindGroup,
    invalidatePresentXCacheForResource,
    invalidatePresentXCache,
    getOrCreatePresentXPlaneBindGroup,
    createBindGroupLayout,
    emptyBindGroupLayout,
    createPipelineLayout,
    layoutFor,
    resolveBindGroupDescriptor,
    getOrCreateRemappedBindGroup,
    isPipelineAutoLayout,
    extractBindingMinSize,
    stripWgslCommentsAndStrings,
    resolveWgslTypeLayout,
    parseWgslStaticReachableBindings,
    parseWgslGroupBufferMinBindingSizes,
    resolvePipelineWgslBindingsForGroup,
    synthesizeWgslBindingsFromAutoBgl,
    refineBindingsAgainstAutoBgl,
    remapBindGroupForAutoLayout,
    remapComputeBindGroupForAutoLayout,
    remapBufferResourceWithDynamicOffset,
    remapPickResourceForBinding,
    dummyResource,
    fallbackResourceForLayoutEntry,
    buildAllDummyEntriesForLayout,
    acquireZeroPaddedBufferCopy,
    createBindGroup,
    evictPaddedBuffersForSource,
    syncPaddedBuffersForWrite,
    sanitizeExplicitDynamicOffsets,
    rebuildStaleBindGroupForSetBindGroup,
    setBindGroup,
    createSampler,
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
