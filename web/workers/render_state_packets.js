// GPU packet ABI v2 (opcodes 22..35, docs/gpu_commands.md "Opcodes (v2)") for WgpuCommandProcessor:
// explicit bind group / pipeline layouts, pipelines built from the 376-byte render pipeline key,
// explicit render passes, dynamic render state, bind groups with texture view descriptors and
// dynamic offsets, comparison samplers, v2 textures (CreateTexture2), and hardened compute dispatches.
//
// Install with installRenderStatePackets(processor). Objects land in the processor's own tables
// (pipelines, computePipelines, samplers, bindGroups) so v1 SetPipeline / SetComputePipeline /
// SetBindGroup / DestroyResource keep working on them. Pass-level packets are queued in the
// processor's per-frame command list and replayed at Present through the `run(passControl)` hook.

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
        // Optional sibling unavailable in isolated worker mock.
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

  function formatCensusCounts(counts) {
    let out = '';
    for (const k of Object.keys(counts)) out += `${out ? ',' : ''}${k}:${counts[k]}`;
    return out;
  }

  function formatCensusKind(name, k) {
    return (
      `${name}=req:${k.requests},ids:${k.distinctIds},desc:${k.distinctDescriptors},pso:${k.psoIdentities},` +
      `new:${k.newPso},variant:${k.variant},dup:${k.duplicate},recreate:${k.recreate},` +
      `reasons{${formatCensusCounts(k.variantReasons)}},top[${k.requestsPerPsoTop.join(',')}]`
    );
  }

  function bindExtractedFn(mod, globalKey, fnName) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function deferredExtractedHelper() {
      const live =
        (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
        (globalScope && globalScope[globalKey]) ||
        null;
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(live, arguments);
      }
      throw new Error(`${globalKey}.${fnName} is unavailable; load sibling worker helper scripts`);
    };
  }

  const wgpuEnumTables = resolveSiblingModule('PlayGta6WgpuEnumTables', './wgpu_enum_tables.js') || {};
  const packetCodec = resolveSiblingModule('PlayGta6RenderPassPacketCodec', './render_pass_packet_codec.js') || {};
  const pipelineCodec = resolveSiblingModule('PlayGta6PipelinePacketCodec', './pipeline_packet_codec.js') || {};
  const bindGroupCodec = resolveSiblingModule('PlayGta6BindGroupPacketCodec', './bind_group_packet_codec.js') || {};
  const bindGroupFastpath = resolveSiblingModule('PlayGta6BindGroupV2Fastpath', './bind_group_v2_fastpath.js') || null;
  const attachmentProxyMod = resolveSiblingModule('PlayGta6AttachmentProxyPlanner', './attachment_proxy_planner.js') || null;
  let sampleTypeHintsMod = resolveSiblingModule('PlayGta6SampleTypeHints', './sample_type_hints.js') || null;
  const pipelineCensusMod = resolveSiblingModule('PlayGta6PipelineCensus', './pipeline_census.js') || null;

  // Authoritative post-rewrite GPUTextureView format (e.g. -srgb views rewritten to linear
  // sibling on STORAGE_BINDING textures, BC/depth/norm16 fallbacks, or attachment proxies).
  const _effectiveViewFormatByView = new WeakMap();

  function getEffectiveViewFormat(view) {
    if (!view || typeof view !== 'object') return null;
    return _effectiveViewFormatByView.get(view) || null;
  }

  const {
    TEXTURE_FORMAT_NAMES,
    TEXTURE_DIMENSION_NAMES,
    VERTEX_FORMAT_NAMES,
    BLEND_FACTOR_NAMES,
    BLEND_OPERATION_NAMES,
    COMPARE_FUNCTION_NAMES,
    STENCIL_OPERATION_NAMES,
    CULL_MODE_NAMES,
    FRONT_FACE_NAMES,
    PRIMITIVE_TOPOLOGY_NAMES,
    INDEX_FORMAT_NAMES,
    VERTEX_STEP_MODE_NAMES,
    LOAD_OP_NAMES,
    STORE_OP_NAMES,
    TEXTURE_ASPECT_NAMES,
    VIEW_DIMENSION_NAMES,
    BIND_RESOURCE_TYPE,
    V2_OPCODES,
    OPCODE_COPY_TEXTURE,
    COPY_TEXTURE_PAYLOAD_BYTES,
    OPCODE_CLEAR_TEXTURE,
    CLEAR_TEXTURE_PAYLOAD_BYTES,
    SWAPCHAIN_TEXTURE_ID,
    MANIFEST_REFERENCE_FLAG,
    BINDING_ARRAYS_LAYOUT_FLAG,
    BINDING_ARRAYS_BG_FLAG,
    RT_ARENA_GROUP_INDEX,
    RT_ARENA_BINDING_MIN,
    RT_ARENA_BINDING_MAX,
    KEY_OFFSET,
    KEY_SIZE,
    VIEWPORT_PACKET_BYTES,
    SCISSOR_PACKET_BYTES,
    BLEND_CONSTANTS_PACKET_BYTES,
    STENCIL_REF_PACKET_BYTES,
    GPU_BUFFER_USAGE_INDEX,
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_BUFFER_USAGE_INDIRECT,
    GPU_BUFFER_USAGE_UNIFORM_STORAGE_COPY_DST,
    DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
    DEFAULT_MAX_UNIFORM_BUFFER_BINDING_SIZE,
    DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_WARNINGS,
    EMPTY_TEXTURE_VIEW_DESC,
    DEFAULT_ENTRY_POINTS,
    NORM16_TO_FLOAT16_FALLBACK,
    ALPHA_LESS_COLOR_FORMATS,
    DEPTH_TEXTURE_FORMATS,
    BLENDABLE_CORE_FORMATS,
    VERTEX_FORMAT_BYTE_SIZES,
  } = wgpuEnumTables;

  const nameOf = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'nameOf');
  const finiteOr = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'finiteOr');
  const validTargetSize = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'validTargetSize');
  const deviceHasFeature = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'deviceHasFeature');
  const getDeviceLimit = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'getDeviceLimit');
  const getMaxComputeWorkgroupsPerDimension = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'getMaxComputeWorkgroupsPerDimension');
  const isDepthTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isDepthTextureFormat');
  const isCombinedDepthStencilFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isCombinedDepthStencilFormat');
  const isDepthOrStencilTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isDepthOrStencilTextureFormat');
  const hasDepthAspect = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'hasDepthAspect');
  const hasStencilAspect = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'hasStencilAspect');
  const isBcCompressedFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isBcCompressedFormat');
  const isSrgbTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isSrgbTextureFormat');
  const getSrgbSiblingFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'getSrgbSiblingFormat');
  const isViewFormatCompatible = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isViewFormatCompatible');
  const resolveCompatibleViewFormats = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'resolveCompatibleViewFormats');
  const isFloat32TextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isFloat32TextureFormat');
  const isIntegerTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isIntegerTextureFormat');
  const isBlendableTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isBlendableTextureFormat');
  const resolveStorageTextureFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'resolveStorageTextureFormat');
  const isStorageBindingSupported = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isStorageBindingSupported');
  const isRenderAttachmentSupported = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isRenderAttachmentSupported');
  const isMultisampleSupported = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isMultisampleSupported');
  const resolveTextureSampleType = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'resolveTextureSampleType');
  const resolveEffectiveViewFormat = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'resolveEffectiveViewFormat');
  const isTextureSampleTypeCompatible = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isTextureSampleTypeCompatible');
  const isStorageAccessCompatible = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isStorageAccessCompatible');
  const isSamplerFilteringDesc = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'isSamplerFilteringDesc');
  const computeMaxMipLevels = bindExtractedFn(wgpuEnumTables, 'PlayGta6WgpuEnumTables', 'computeMaxMipLevels');

  const createRenderStateScratch = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'createRenderStateScratch');
  const decodeViewportPacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeViewportPacket');
  const decodeScissorPacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeScissorPacket');
  const decodeBlendConstantsPacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeBlendConstantsPacket');
  const decodeStencilRefPacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeStencilRefPacket');
  const decodePrimitiveTopologyPacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodePrimitiveTopologyPacket');
  const decodeBlendComponent = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeBlendComponent');
  const decodeStencilFace = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeStencilFace');
  const decodeSetBindGroup2Packet = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeSetBindGroup2Packet');
  const decodeSampler2Packet = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeSampler2Packet');
  const decodeTextureViewDesc = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeTextureViewDesc');
  const isMonomorphicTextureViewDesc =
    packetCodec && typeof packetCodec.isMonomorphicTextureViewDesc === 'function'
      ? packetCodec.isMonomorphicTextureViewDesc
      : () => false;
  const packTextureViewKeyFast =
    bindGroupFastpath && typeof bindGroupFastpath.packTextureViewKey === 'function'
      ? bindGroupFastpath.packTextureViewKey
      : null;
  const createTextureViewCacheRecordFast =
    bindGroupFastpath && typeof bindGroupFastpath.createTextureViewCacheRecord === 'function'
      ? bindGroupFastpath.createTextureViewCacheRecord
      : (defaultView = null) => ({ defaultView, byKey: null });
  const lookupTextureViewRecordFast =
    bindGroupFastpath && typeof bindGroupFastpath.lookupTextureViewRecord === 'function'
      ? bindGroupFastpath.lookupTextureViewRecord
      : null;
  const storeTextureViewRecordFast =
    bindGroupFastpath && typeof bindGroupFastpath.storeTextureViewRecord === 'function'
      ? bindGroupFastpath.storeTextureViewRecord
      : null;
  const clearDummyResourcesFast =
    bindGroupFastpath && typeof bindGroupFastpath.clearDummyResources === 'function'
      ? bindGroupFastpath.clearDummyResources
      : (dummiesMap) => {
          if (!dummiesMap) return 0;
          for (const entry of dummiesMap.values()) {
            if (entry && entry.texture && typeof entry.texture.destroy === 'function') {
              try {
                entry.texture.destroy();
              } catch (_) {}
            }
            if (entry && entry.buffer && typeof entry.buffer.destroy === 'function') {
              try {
                entry.buffer.destroy();
              } catch (_) {}
            }
          }
          dummiesMap.clear();
          return 0;
        };
  const decodeBindGroupLayoutEntry = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeBindGroupLayoutEntry');
  const decodeCreateTexture2 = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeCreateTexture2');
  const decodeRenderPipelineKey = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeRenderPipelineKey');
  const decodeBeginRenderPass = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeBeginRenderPass');
  const decodeCopyTexturePacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeCopyTexturePacket');
  const decodeClearTexturePacket = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'decodeClearTexturePacket');
  const clampViewportToTarget = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'clampViewportToTarget');
  const isViewportClamped = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'isViewportClamped');
  const clampScissorToTarget = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'clampScissorToTarget');
  const isScissorClamped = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'isScissorClamped');
  const sanitizeTextureDescriptor = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'sanitizeTextureDescriptor');
  const sanitizeColorTargetBlendState = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'sanitizeColorTargetBlendState');
  const sanitizeRenderPassAttachments = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'sanitizeRenderPassAttachments');
  const isDestroyedAttachmentView = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'isDestroyedAttachmentView');
  const getColorAttachmentByteCost = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'getColorAttachmentByteCost');
  const computeColorAttachmentBytesPerSample = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'computeColorAttachmentBytesPerSample');
  const sanitizeSamplerDescriptor = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'sanitizeSamplerDescriptor');
  const validateIndirectCommand = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'validateIndirectCommand');
  const validateComputeDispatch = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'validateComputeDispatch');
  const validateVertexBufferLayouts = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'validateVertexBufferLayouts');
  const normalizeDynamicOffsets = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'normalizeDynamicOffsets');
  const dynamicOffsetIndicesForLayoutEntries = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'dynamicOffsetIndicesForLayoutEntries');
  const buildTextureViewKey = bindExtractedFn(packetCodec, 'PlayGta6RenderPassPacketCodec', 'buildTextureViewKey');

  const findWgslStageEntryPoints = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'findWgslStageEntryPoints');
  const parseWgslFragmentOutputLocations = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'parseWgslFragmentOutputLocations');
  const parseWgslGroup0Bindings = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'parseWgslGroup0Bindings');
  const isExplicitLayoutCompatibleWithWgsl = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'isExplicitLayoutCompatibleWithWgsl');
  const resolveShaderEntryPoint = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'resolveShaderEntryPoint');
  const ensureShaderModuleCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'ensureShaderModule');
  const buildRenderPipelineDescriptorCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'buildRenderPipelineDescriptor');
  const createRenderPipelineCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'createRenderPipeline');
  const asyncPipelineCacheForCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'asyncPipelineCacheFor');
  const isAsyncPipelinePendingCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'isAsyncPipelinePending');
  const compilePipelineAsyncCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'compilePipelineAsync');
  const onAsyncPipelineSettledCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'onAsyncPipelineSettled');
  const recordAsyncPipelineFailureCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'recordAsyncPipelineFailure');
  const resolveAsyncPipelineNowCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'resolveAsyncPipelineNow');
  const compileRenderPipelineAsyncCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'compileRenderPipelineAsync');
  const installRenderPipelineCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'installRenderPipeline');
  const inspectComputeShaderEntryPointCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'inspectComputeShaderEntryPoint');
  const createComputePipelineCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'createComputePipeline');
  const installComputePipelineCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'installComputePipeline');
  const handleV1CreateComputePipelineCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'handleV1CreateComputePipeline');
  const handleV1CreateComputePipelineAsyncCodec = bindExtractedFn(pipelineCodec, 'PlayGta6PipelinePacketCodec', 'handleV1CreateComputePipelineAsync');

  const parseRemappedBgKeyPipelineCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'parseRemappedBgKeyPipeline');
  const parseRemappedBgKeyBindGroupIdCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'parseRemappedBgKeyBindGroupId');
  const addRemappedBgIndexesCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'addRemappedBgIndexes');
  const removeRemappedBgFromPipelineIndexCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'removeRemappedBgFromPipelineIndex');
  const removeRemappedBgFromBindGroupIndexCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'removeRemappedBgFromBindGroupIndex');
  const invalidateRemappedBindGroupsForPipelineCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'invalidateRemappedBindGroupsForPipeline');
  const invalidateRemappedBindGroupsForBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'invalidateRemappedBindGroupsForBindGroup');
  const cacheRemappedBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'cacheRemappedBindGroup');
  const cachePresentXBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'cachePresentXBindGroup');
  const invalidatePresentXCacheForResourceCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'invalidatePresentXCacheForResource');
  const invalidatePresentXCacheCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'invalidatePresentXCache');
  const getOrCreatePresentXPlaneBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'getOrCreatePresentXPlaneBindGroup');
  const createBindGroupLayoutCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'createBindGroupLayout');
  const emptyBindGroupLayoutCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'emptyBindGroupLayout');
  const createPipelineLayoutCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'createPipelineLayout');
  const layoutForCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'layoutFor');
  const resolveBindGroupDescriptorCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'resolveBindGroupDescriptor');
  const getOrCreateRemappedBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'getOrCreateRemappedBindGroup');
  const remapBufferResourceWithDynamicOffsetCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'remapBufferResourceWithDynamicOffset');
  const remapPickResourceForBindingCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'remapPickResourceForBinding');
  const dummyResourceCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'dummyResource');
  const fallbackResourceForLayoutEntryCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'fallbackResourceForLayoutEntry');
  const buildAllDummyEntriesForLayoutCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'buildAllDummyEntriesForLayout');
  const evictPaddedBuffersForSourceCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'evictPaddedBuffersForSource');
  const syncPaddedBuffersForWriteCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'syncPaddedBuffersForWrite');
  const createBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'createBindGroup');
  const sanitizeExplicitDynamicOffsetsCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'sanitizeExplicitDynamicOffsets');
  const setBindGroupCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'setBindGroup');
  const createSamplerCodec = bindExtractedFn(bindGroupCodec, 'PlayGta6BindGroupPacketCodec', 'createSampler');

  const MAX_TEXTURE_GENERATIONS = 16384;
  const MAX_SEEN_WARNING_KEYS = 4096;
  const MAX_TELEMETRY_WARNINGS = 32;
  // W101: upper bound on cached layout:'auto' remapped bind groups. Root-constant ring offsets rotate
  // per draw, so the (pipeline, bind group, dynamic offsets) key space is unbounded; evict LRU-first.
  const REMAPPED_BIND_GROUP_CACHE_LIMIT = 4096;
  // W186: upper bound on cached PresentX multi-plane (planeTextureId, viewFormat, sampler, pipeline/layout)
  // texture views & bind groups across frames; LRU-evicted and invalidated on handle/device/reset changes.
  const PRESENTX_BIND_GROUP_CACHE_LIMIT = 256;
  // W104: bound on distinct missing render-pass textures remembered for error deduplication.
  const MISSING_TEXTURE_REPORT_LIMIT = 4096;
  // W354: per-texture WeakMap GPUTextureView cache cap and fast pass state elision limits.
  const MAX_VIEWS_PER_TEXTURE = 64;
  const MAX_FAST_PASS_BG_SLOTS = 8;
  const MAX_FAST_PASS_DYN_OFFSETS = 8;
  const MAX_FRAME_CMD_POOL = 16384;
  const DEPTH_STENCIL_ATTACHMENT_OPTS = Object.freeze({ isDepthStencil: true });
  const SWAPCHAIN_VIEW_SENTINEL = Symbol('swapchainView');
  const HOOK_ORIG_FLUSH_PRESENT = '__playgta6RsOrigFlushPresent';
  const HOOK_ORIG_CREATE_COMPUTE_PIPELINE = '__playgta6RsOrigCreateComputePipeline';
  const HOOK_ACTIVE_HANDLER = '__playgta6RsActiveHandler';

// W302/W354: lightweight monomorphic pass-command objects for hot dynamic render-state packets,
// eliminating per-packet closures and redundant WebGPU state calls within the same render pass.
class SetViewportCommand {
  constructor(handler, x, y, width, height, minDepth, maxDepth) {
    this.type = 'renderState';
    this._handler = handler;
    this.x = x;
    this.y = y;
    this.width = width;
    this.height = height;
    this.minDepth = minDepth;
    this.maxDepth = maxDepth;
  }
  run(ctl) {
    if (!ctl || ctl.passKind !== 'render' || !ctl.pass) return;
    const h = this._handler;
    const targetSize = h._getActivePassTargetSize(ctl, h._scratch.targetSize);
    const raw = h._scratch.viewport;
    raw.x = this.x;
    raw.y = this.y;
    raw.width = this.width;
    raw.height = this.height;
    raw.minDepth = this.minDepth;
    raw.maxDepth = this.maxDepth;
    const vp = clampViewportToTarget(raw, targetSize, h._scratch.viewportClamped);
    const wasClamped = isViewportClamped(raw, vp);
    if (wasClamped) {
      h.telemetry.clampedViewports += 1;
      const tw = targetSize ? targetSize.width : -2;
      const th = targetSize ? targetSize.height : -2;
      if (h._lastWarnedVpClampW !== tw || h._lastWarnedVpClampH !== th) {
        h._lastWarnedVpClampW = tw;
        h._lastWarnedVpClampH = th;
        const targetTag = targetSize ? `${tw}x${th}` : 'unbounded';
        const warnKey = `clamp-viewport:${targetTag}`;
        if (!h._seenWarningKeys.has(warnKey)) {
          h._recordTelemetryWarningOnce(
            warnKey,
            `clamped viewport (${raw.x},${raw.y},${raw.width}x${raw.height},d=${raw.minDepth}..${raw.maxDepth}) to (${vp.x},${vp.y},${vp.width}x${vp.height},d=${vp.minDepth}..${vp.maxDepth}) for target ${targetTag}`
          );
        }
      }
    }
    const ps = h._syncPassState(ctl.pass, 'render');
    if (
      h.elideRedundantState &&
      ps.hasViewport &&
      ps.vpX === vp.x &&
      ps.vpY === vp.y &&
      ps.vpW === vp.width &&
      ps.vpH === vp.height &&
      ps.vpMinD === vp.minDepth &&
      ps.vpMaxD === vp.maxDepth &&
      (!wasClamped ||
        (ps.vpRawX === this.x &&
          ps.vpRawY === this.y &&
          ps.vpRawW === this.width &&
          ps.vpRawH === this.height &&
          ps.vpRawMinD === this.minDepth &&
          ps.vpRawMaxD === this.maxDepth))
    ) {
      h.telemetry.elidedViewportSets += 1;
      return;
    }
    ctl.pass.setViewport(vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth);
    ps.hasViewport = true;
    ps.vpX = vp.x;
    ps.vpY = vp.y;
    ps.vpW = vp.width;
    ps.vpH = vp.height;
    ps.vpMinD = vp.minDepth;
    ps.vpMaxD = vp.maxDepth;
    ps.vpRawX = this.x;
    ps.vpRawY = this.y;
    ps.vpRawW = this.width;
    ps.vpRawH = this.height;
    ps.vpRawMinD = this.minDepth;
    ps.vpRawMaxD = this.maxDepth;
  }
}

class SetScissorRectCommand {
  constructor(handler, x, y, width, height) {
    this.type = 'renderState';
    this._handler = handler;
    this.x = x;
    this.y = y;
    this.width = width;
    this.height = height;
  }
  run(ctl) {
    if (!ctl || ctl.passKind !== 'render' || !ctl.pass) return;
    const h = this._handler;
    const targetSize = h._getActivePassTargetSize(ctl, h._scratch.targetSize);
    const raw = h._scratch.scissor;
    raw.x = this.x;
    raw.y = this.y;
    raw.width = this.width;
    raw.height = this.height;
    const sc = clampScissorToTarget(raw, targetSize, h._scratch.scissorClamped);
    const wasClamped = isScissorClamped(raw, sc);
    if (wasClamped) {
      h.telemetry.clampedScissors += 1;
      const tw = targetSize ? targetSize.width : -2;
      const th = targetSize ? targetSize.height : -2;
      if (h._lastWarnedScClampW !== tw || h._lastWarnedScClampH !== th) {
        h._lastWarnedScClampW = tw;
        h._lastWarnedScClampH = th;
        const targetTag = targetSize ? `${tw}x${th}` : 'unbounded';
        const warnKey = `clamp-scissor:${targetTag}`;
        if (!h._seenWarningKeys.has(warnKey)) {
          h._recordTelemetryWarningOnce(
            warnKey,
            `clamped scissor (${raw.x},${raw.y},${raw.width}x${raw.height}) to (${sc.x},${sc.y},${sc.width}x${sc.height}) for target ${targetTag}`
          );
        }
      }
    }
    const ps = h._syncPassState(ctl.pass, 'render');
    if (
      h.elideRedundantState &&
      ps.hasScissor &&
      ps.scX === sc.x &&
      ps.scY === sc.y &&
      ps.scW === sc.width &&
      ps.scH === sc.height &&
      (!wasClamped ||
        (ps.scRawX === this.x &&
          ps.scRawY === this.y &&
          ps.scRawW === this.width &&
          ps.scRawH === this.height))
    ) {
      h.telemetry.elidedScissorSets += 1;
      return;
    }
    ctl.pass.setScissorRect(sc.x, sc.y, sc.width, sc.height);
    ps.hasScissor = true;
    ps.scX = sc.x;
    ps.scY = sc.y;
    ps.scW = sc.width;
    ps.scH = sc.height;
    ps.scRawX = this.x;
    ps.scRawY = this.y;
    ps.scRawW = this.width;
    ps.scRawH = this.height;
  }
}

class SetBlendConstantCommand {
  constructor(handler, r, g, b, a) {
    this.type = 'renderState';
    this._handler = handler;
    this.r = r;
    this.g = g;
    this.b = b;
    this.a = a;
    this._color = { r, g, b, a };
  }
  run(ctl) {
    if (!ctl || ctl.passKind !== 'render' || !ctl.pass) return;
    const h = this._handler;
    if (h) {
      const ps = h._syncPassState(ctl.pass, 'render');
      if (
        h.elideRedundantState &&
        ps.hasBlend &&
        ps.bcR === this.r &&
        ps.bcG === this.g &&
        ps.bcB === this.b &&
        ps.bcA === this.a
      ) {
        h.telemetry.elidedBlendConstantSets += 1;
        return;
      }
      const bc = this._color;
      bc.r = this.r;
      bc.g = this.g;
      bc.b = this.b;
      bc.a = this.a;
      ctl.pass.setBlendConstant(bc);
      ps.hasBlend = true;
      ps.bcR = this.r;
      ps.bcG = this.g;
      ps.bcB = this.b;
      ps.bcA = this.a;
      return;
    }
    const bc = this._color;
    bc.r = this.r;
    bc.g = this.g;
    bc.b = this.b;
    bc.a = this.a;
    ctl.pass.setBlendConstant(bc);
  }
}

class SetStencilReferenceCommand {
  constructor(handler, reference) {
    this.type = 'renderState';
    this._handler = handler;
    this.reference = reference;
  }
  run(ctl) {
    if (!ctl || ctl.passKind !== 'render' || !ctl.pass) return;
    const h = this._handler;
    if (h) {
      const ps = h._syncPassState(ctl.pass, 'render');
      if (h.elideRedundantState && ps.hasStencil && ps.stencilRef === this.reference) {
        h.telemetry.elidedStencilRefSets += 1;
        return;
      }
      ctl.pass.setStencilReference(this.reference);
      ps.hasStencil = true;
      ps.stencilRef = this.reference;
      return;
    }
    ctl.pass.setStencilReference(this.reference);
  }
}

// Zero-alloc sync of processor._activePassState when SetBindGroup2Command / RemappedSetBindGroupCommand
// executes directly (bypassing processor._passSetBindGroup) so _activePassState.bindGroups[slot]
// always matches what is actually bound on the GPU pass encoder.
function recordActivePassBindGroup(aps, slot, bindGroup, dynamicOffsets) {
  if (!aps) return;
  const hasDyn =
    dynamicOffsets !== undefined &&
    dynamicOffsets !== null &&
    (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets));
  const dynLen = hasDyn ? dynamicOffsets.length : 0;
  if (slot >= 0 && slot < 4) {
    aps.bindGroups[slot] = bindGroup;
    const prevDyn = aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[slot];
    if (prevDyn) {
      prevDyn.count = dynLen;
      for (let k = 0; k < dynLen; k += 1) {
        prevDyn.values[k] = dynamicOffsets[k] >>> 0;
      }
    }
    return;
  }
  if (!aps.extraBindGroups) return;
  let extra = aps.extraBindGroups.get(slot);
  if (!extra) {
    extra = { bindGroup: null, count: 0, values: [] };
    aps.extraBindGroups.set(slot, extra);
  }
  extra.bindGroup = bindGroup;
  extra.count = dynLen;
  for (let k = 0; k < dynLen; k += 1) {
    extra.values[k] = dynamicOffsets[k] >>> 0;
  }
}

// Attach non-enumerable owner texture metadata to GPUTextureView instances when absent so
// PassAliasResolver, buildRemappedAliasDesc, and render-pass usage tracking can always recover
// the owning GPUTexture on native Chrome WebGPU views (which expose texture.width > 0).
function attachTextureViewOwner(view, texture, viewDesc = null) {
  if (!view || typeof view !== 'object' || !texture || typeof texture !== 'object') return;
  try {
    if (view._wgpuOwnerTexture === undefined) {
      Object.defineProperty(view, '_wgpuOwnerTexture', {
        value: texture,
        writable: true,
        configurable: true,
        enumerable: false,
      });
    }
    if (typeof texture.width === 'number' && texture.width > 0) {
      if (view.texture === undefined) {
        Object.defineProperty(view, 'texture', {
          value: texture,
          writable: true,
          configurable: true,
          enumerable: false,
        });
      }
      if (viewDesc && typeof viewDesc === 'object' && view.viewDesc === undefined) {
        Object.defineProperty(view, 'viewDesc', {
          value: viewDesc,
          writable: true,
          configurable: true,
          enumerable: false,
        });
      }
    }
  } catch (_) {
    // Non-extensible / frozen mock view.
  }
}

// W354: monomorphic SetBindGroup2 command (self-serves _rsSetBindGroup & _wgpuMeta without extra objects).
class SetBindGroup2Command {
  constructor(handler, groupIndex, bindGroupId, bindGroup, bindGroupDesc, offsets) {
    this.type = 'renderState';
    this._handler = handler;
    this.kind = 'setBindGroup2';
    this.groupIndex = groupIndex;
    this.bindGroupId = bindGroupId;
    this.bindGroup = bindGroup;
    this.bindGroupDesc = bindGroupDesc;
    this.offsets = offsets;
    this._rsSetBindGroup = this;
    this._wgpuMeta = this;
  }
  run(ctl) {
    if (!ctl.pass || !this.bindGroup) return;
    const h = this._handler;
    let effectiveOffsets = this.offsets;
    // #1941 ExecuteIndirect parity: validate dynamic offset alignment, buffer bounds, and dummy
    // fallbacks on the explicit-layout pass path (without disturbing layout:'auto' remapping).
    if (
      h &&
      effectiveOffsets &&
      effectiveOffsets.length > 0 &&
      this.bindGroupDesc &&
      this.bindGroupDesc.dynamicSlotMeta
    ) {
      effectiveOffsets = h._sanitizeExplicitDynamicOffsets(
        this.bindGroupId,
        this.bindGroupDesc,
        effectiveOffsets
      );
    }
    const isElidablePass = ctl.passKind === 'render' || ctl.passKind === 'compute';
    const aps = h && h.processor ? h.processor._activePassState : null;
    const apsMatches =
      !aps ||
      (this.groupIndex >= 0 && this.groupIndex < 4
        ? aps.bindGroups[this.groupIndex] === this.bindGroup
        : true);
    if (
      h &&
      isElidablePass &&
      h.elideRedundantState &&
      !h._flushHasV1BindGroup &&
      apsMatches &&
      h._isPassBindGroupRedundant(ctl.pass, this.groupIndex, this.bindGroup, effectiveOffsets, ctl.passKind)
    ) {
      h.telemetry.elidedBindGroupSets += 1;
      return;
    }
    ctl.pass.setBindGroup(this.groupIndex, this.bindGroup, effectiveOffsets);
    if (h && isElidablePass) {
      h._recordPassBindGroup(ctl.pass, this.groupIndex, this.bindGroup, effectiveOffsets, ctl.passKind);
    }
    if (aps) {
      recordActivePassBindGroup(aps, this.groupIndex, this.bindGroup, effectiveOffsets);
    }
    const writableTexIds = this.bindGroupDesc && this.bindGroupDesc.writableStorageTexIds;
    if (writableTexIds && h) {
      const twins = h._textureTwins || (h.processor && h.processor._textureTwins) || null;
      if (twins && typeof twins.markTextureWritten === 'function') {
        for (let i = 0; i < writableTexIds.length; i += 1) {
          twins.markTextureWritten(writableTexIds[i]);
        }
      }
    }
  }
  resolveForDeferredBind(ctl, out) {
    const res = out || { bindGroup: null, bindGroupDesc: null, dynamicOffsets: null };
    res.bindGroup = this.bindGroup || null;
    res.bindGroupDesc = this.bindGroupDesc || null;
    res.dynamicOffsets = this.offsets || null;
    if (!ctl || !ctl.pass || !this.bindGroup) return res;
    const h = this._handler;
    let effectiveOffsets = this.offsets;
    if (
      h &&
      effectiveOffsets &&
      effectiveOffsets.length > 0 &&
      this.bindGroupDesc &&
      this.bindGroupDesc.dynamicSlotMeta
    ) {
      effectiveOffsets = h._sanitizeExplicitDynamicOffsets(
        this.bindGroupId,
        this.bindGroupDesc,
        effectiveOffsets
      );
    }
    res.dynamicOffsets = effectiveOffsets || null;
    return res;
  }
}

class RemappedSetBindGroupCommand {
  constructor(handler, bindGroup, bindGroupId) {
    this.type = 'renderState';
    this._handler = handler;
    this.kind = 'setBindGroup2';
    this.groupIndex = 0;
    this.bindGroupId = bindGroupId || 0;
    this.bindGroup = bindGroup;
    this._wgpuMeta = this;
  }
  run(ctl) {
    if (!ctl.pass || !this.bindGroup) return;
    const h = this._handler;
    const isElidablePass = ctl.passKind === 'render' || ctl.passKind === 'compute';
    const aps = h && h.processor ? h.processor._activePassState : null;
    const apsMatches = !aps || aps.bindGroups[0] === this.bindGroup;
    if (
      h &&
      isElidablePass &&
      h.elideRedundantState &&
      h.elideRemappedBindGroups &&
      !h._flushHasV1BindGroup &&
      apsMatches &&
      h._isPassBindGroupRedundant(ctl.pass, 0, this.bindGroup, null, ctl.passKind)
    ) {
      h.telemetry.elidedBindGroupSets += 1;
      return;
    }
    ctl.pass.setBindGroup(0, this.bindGroup);
    if (h && isElidablePass) {
      h._recordPassBindGroup(ctl.pass, 0, this.bindGroup, null, ctl.passKind);
    }
    if (aps) {
      recordActivePassBindGroup(aps, 0, this.bindGroup, null);
    }
    if (h && this.bindGroupId > 0) {
      const twins = h._textureTwins || (h.processor && h.processor._textureTwins) || null;
      if (twins && typeof twins.hasAnyTwins === 'function' && twins.hasAnyTwins()) {
        const bgDesc = h.bindGroupDescriptors ? h.bindGroupDescriptors.get(this.bindGroupId) : null;
        const writableTexIds = bgDesc && bgDesc.writableStorageTexIds;
        if (writableTexIds) {
          for (let i = 0; i < writableTexIds.length; i += 1) {
            twins.markTextureWritten(writableTexIds[i]);
          }
        }
      }
    }
  }
  resolveForDeferredBind(ctl, out) {
    const res = out || { bindGroup: null, bindGroupDesc: null, dynamicOffsets: null };
    res.bindGroup = this.bindGroup || null;
    const h = this._handler;
    res.bindGroupDesc =
      (this.bindGroup && this.bindGroup._aliasDesc) ||
      (h && this.bindGroupId > 0 && h.bindGroupDescriptors
        ? h.bindGroupDescriptors.get(this.bindGroupId) || null
        : null);
    res.dynamicOffsets = null;
    return res;
  }
}

class NoopRenderGroup0Command {
  constructor(bindGroupId) {
    this.type = 'renderState';
    this.kind = 'setBindGroup2';
    this.groupIndex = 0;
    this.bindGroupId = bindGroupId || 0;
    this._isNoopBindGroup = true;
    this._wgpuMeta = this;
  }
  run() {}
}

class BeginRenderPassCommand {
  constructor(handler, decoded, resolvers, targetAttachmentIsSwapchain, staticTargetSize) {
    this.type = 'renderState';
    this._handler = handler;
    this.kind = 'beginRenderPass';
    this._rsPassOp = 'beginRenderPass';
    this._wgpuMeta = this;
    this._decoded = decoded || { colors: [], depthStencil: null };
    if (!decoded) {
      Object.defineProperty(this._decoded, '_monomorphicViews', {
        value: true,
        enumerable: false,
        configurable: false,
        writable: false,
      });
    }
    this._resolvers = resolvers || { colors: [], depthStencil: null };
    this._targetIsSwapchain = Boolean(targetAttachmentIsSwapchain);
    this._staticTargetSizeSlot = { width: 0, height: 0 };
    this._staticTargetSize = staticTargetSize || null;
  }
  run(ctl) {
    const h = this._handler;
    // End any active pass and flush pending attachment proxy copies before emitting new proxy
    // pre-copies on ctl.encoder (WebGPU forbids copyTextureToTexture while a pass is open).
    if (ctl && ctl.pass && typeof ctl.endPass === 'function') {
      ctl.endPass();
    }
    h._flushActivePassProxies(ctl && ctl.encoder);
    h._activePass = null;
    h._activePassTargetSize = null;
    h._activePassRenderArea = null;
    h._resetPassState(null);
    h._clearActivePassFormats();
    const desc = h.buildRenderPassDescriptor(this._decoded, this._resolvers, ctl);
    const refSize = h._lastPassReferenceSize;
    h._lastPassReferenceSize = null;
    const pendingProxies = h._pendingPassProxies;
    const pendingRenderArea = h._pendingPassRenderArea;
    h._pendingPassProxies = null;
    h._pendingPassRenderArea = null;
    let hasColor = false;
    const colorAtts = desc.colorAttachments;
    if (Array.isArray(colorAtts)) {
      for (let i = 0; i < colorAtts.length; i += 1) {
        const c = colorAtts[i];
        if (c && c.view) {
          hasColor = true;
          break;
        }
      }
    }
    const hasDepthStencil = Boolean(desc.depthStencilAttachment && desc.depthStencilAttachment.view);
    const hasWritableDepth = Boolean(
      hasDepthStencil &&
        !desc.depthStencilAttachment.depthReadOnly &&
        desc.depthStencilAttachment.depthLoadOp !== undefined
    );
    if (!hasColor && !hasDepthStencil) {
      if (desc === h._scratchRpDescriptor) {
        h._clearScratchRenderPassDescriptor();
      }
      if (ctl && ctl.pass && typeof ctl.endPass === 'function') {
        ctl.endPass();
      }
      h._resetPassState(null);
      h._clearActivePassFormats();
      h._recordTelemetryWarningOnce(
        'rp-empty-attachments',
        'render pass: skipped beginRenderPass with zero valid color or depthStencil attachments'
      );
      return;
    }
    const twins = h._textureTwins || (h.processor && h.processor._textureTwins) || null;
    const trackTwinWrites = Boolean(
      twins &&
        typeof twins.markTextureWritten === 'function' &&
        (typeof twins.hasAnyTwins !== 'function' || twins.hasAnyTwins())
    );
    let pass = null;
    try {
      pass = ctl.beginRenderPass(desc);
      if (pass && trackTwinWrites) {
        const decodedColors = this._decoded && this._decoded.colors;
        if (Array.isArray(decodedColors) && Array.isArray(colorAtts)) {
          for (let i = 0; i < decodedColors.length; i += 1) {
            const dc = decodedColors[i];
            if (dc && dc.textureId && dc.textureId !== SWAPCHAIN_TEXTURE_ID && colorAtts[i] && colorAtts[i].view) {
              twins.markTextureWritten(dc.textureId);
            }
          }
        }
        const decodedDs = this._decoded && this._decoded.depthStencil;
        if (hasWritableDepth && decodedDs && decodedDs.textureId && decodedDs.textureId !== SWAPCHAIN_TEXTURE_ID) {
          twins.markTextureWritten(decodedDs.textureId);
        }
      }
    } finally {
      if (desc === h._scratchRpDescriptor) {
        h._clearScratchRenderPassDescriptor();
      }
    }
    const activePass = pass || (ctl && ctl.pass) || null;
    if (!activePass) {
      h._activePass = null;
      h._activePassProxies = null;
      h._activePassRenderArea = null;
      h._activePassTargetSize = null;
      h._resetPassState(null);
      h._clearActivePassFormats();
      return;
    }
    h._activePass = activePass;
    h._activePassProxies = pendingProxies;
    h._activePassRenderArea = pendingRenderArea;
    const ps = h._resetPassState(activePass, 'render');
    const resolvedTargetSize =
      pendingRenderArea ||
      refSize ||
      (this._targetIsSwapchain ? h._resolveSwapchainSize(ctl) : this._staticTargetSize);
    if (resolvedTargetSize && resolvedTargetSize.width > 0 && resolvedTargetSize.height > 0) {
      const slot = h._activePassTargetSizeSlot;
      slot.width = resolvedTargetSize.width;
      slot.height = resolvedTargetSize.height;
      h._activePassTargetSize = slot;
    } else {
      h._activePassTargetSize = null;
    }
    if (
      pendingRenderArea &&
      activePass &&
      typeof activePass.setScissorRect === 'function' &&
      (!refSize ||
        pendingRenderArea.width < refSize.width ||
        pendingRenderArea.height < refSize.height)
    ) {
      activePass.setScissorRect(0, 0, pendingRenderArea.width, pendingRenderArea.height);
      ps.hasScissor = true;
      ps.scX = 0;
      ps.scY = 0;
      ps.scW = pendingRenderArea.width;
      ps.scH = pendingRenderArea.height;
      ps.scRawX = 0;
      ps.scRawY = 0;
      ps.scRawW = pendingRenderArea.width;
      ps.scRawH = pendingRenderArea.height;
    }
  }
}

// ---- Packet handler ----

class RenderStatePackets {
  constructor(processor, options = {}) {
    this.processor = processor;
    this.device = processor.device;
    this._cachedDeviceGeneration =
      processor && Number.isInteger(processor._deviceGeneration) ? processor._deviceGeneration : 0;
    // Optional: (kind 'bindGroupLayout' | 'pipelineLayout', contentId: bigint) => GPU object, for
    // ManifestReference layouts loaded from layout-manifest.json (e.g. by reflection_loader.js).
    this.resolveManifestLayout =
      typeof options.resolveManifestLayout === 'function' ? options.resolveManifestLayout : null;
    // W167/W186: optional pipelineCache override (falls back to processor.pipelineCache).
    this.pipelineCache =
      options.pipelineCache && typeof options.pipelineCache === 'object' ? options.pipelineCache : null;
    this._textureTwins =
      options.textureTwins && typeof options.textureTwins === 'object'
        ? options.textureTwins
        : processor && processor._textureTwins && typeof processor._textureTwins === 'object'
          ? processor._textureTwins
          : null;
    // W163/W186: optional textureFormats / resolveStorageCompatibleFormat override.
    this._textureFormatsOptions =
      typeof options.resolveStorageCompatibleFormat === 'function' ||
      (options.textureFormats && typeof options.textureFormats === 'object')
        ? {
            resolveStorageCompatibleFormat: options.resolveStorageCompatibleFormat,
            textureFormats: options.textureFormats,
          }
        : null;
    this.bindGroupLayouts = new Map(); // id -> { layout, entries, sequentialBindings }
    this.pipelineLayouts = new Map(); // id -> GPUPipelineLayout
    this.pipelineLayoutMeta = new Map(); // id -> { groupCount, isSingleGroup0, sequentialGroup0, group0HasEntries, group0Entries }
    this.computePipelineMeta = new Map(); // id -> { id, csId, layoutId, entryPoint, hasComputeAttr, autoLayoutRemap, wgslBindings }
    this.renderPipelineAutoLayoutMeta = new Map(); // id -> { id, layoutId, autoLayoutRemap, wgslBindings }
    this.bindGroupDescriptors = new Map(); // id -> { id, layoutId, resources }
    this.sampleTypeHints = this._createSampleTypeHints(options);
    this.samplerMeta = new Map(); // id -> { comparison, filtering }
    // 'c|r:<pipeId>:<bgId>' (+ '@<dynOffsets>' when root-constant dynamic offsets are non-zero)
    // -> GPUBindGroup | null. LRU-bounded by remappedBindGroupCacheLimit.
    this.remappedBindGroups = new Map();
    // W363: O(affected) reverse indexes for bindGroupId / pipeline invalidation.
    this._remappedBgByBindGroupId = new Map();
    this._remappedBgByPipelineKey = new Map();
    this.remappedBindGroupCacheLimit =
      Number.isInteger(options.remappedBindGroupCacheLimit) && options.remappedBindGroupCacheLimit > 0
        ? options.remappedBindGroupCacheLimit
        : REMAPPED_BIND_GROUP_CACHE_LIMIT;
    // W363: Per-frame pooled v2 pass command objects (released by WgpuCommandProcessor._clearPassCommands).
    this._vpCmdPool = [];
    this._vpCmdPoolUsed = 0;
    this._scCmdPool = [];
    this._scCmdPoolUsed = 0;
    this._bcCmdPool = [];
    this._bcCmdPoolUsed = 0;
    this._srCmdPool = [];
    this._srCmdPoolUsed = 0;
    this._sbg2CmdPool = [];
    this._sbg2CmdPoolUsed = 0;
    this._remappedSbgCmdPool = [];
    this._remappedSbgCmdPoolUsed = 0;
    this._noopGroup0CmdPool = [];
    this._noopGroup0CmdPoolUsed = 0;
    // W373: Per-frame pooled BeginRenderPassCommand + SetBindGroup2 dynamic-offsets arrays.
    this._brpCmdPool = [];
    this._brpCmdPoolUsed = 0;
    this._dynOffsetsPool = [];
    this._dynOffsetsPoolUsed = 0;
    // W186: hot-path PresentX multi-plane cache keyed by (planeTextureId, viewFormat, sampler, pipeline/layout).
    this.presentxBindGroupCache = new Map();
    this.presentxBindGroupCacheLimit =
      Number.isInteger(options.presentxBindGroupCacheLimit) && options.presentxBindGroupCacheLimit > 0
        ? options.presentxBindGroupCacheLimit
        : PRESENTX_BIND_GROUP_CACHE_LIMIT;
    this._textureGenerations = new Map(); // textureId -> monotonic generation (LRU-bounded)
    this._nextTextureGeneration = 0;
    this._textureViewOwners = new Map(); // textureId -> GPUTexture handle for silent-replacement detection
    this._destroyed = false;
    this._lastBuiltRenderPipelineAutoLayout = null;
    // W103: pipeline id -> token for compiles still running in processor.asyncPipelineCache. A
    // pipeline stays "pending" here until its result is installed, so flushes never see a gap.
    this.pendingAsyncRenderPipelines = new Map();
    this.pendingAsyncComputePipelines = new Map();
    this.layoutsByContent = new Map(); // 'bgl:<hex>' / 'pl:<hex>' -> object
    this.textureViews = new Map(); // textureId -> Map(descKey -> GPUTextureView)
    // W354: WeakMap<GPUTexture, { defaultView, byKey }> caches GPUTextureViews by live texture object
    // identity (automatic GC when textures are replaced/collected, zero Dawn IPC spam).
    this._textureViewWeakCache = new WeakMap();
    // W354: WeakMap<GPUPipeline, GPUBindGroupLayout> caches group-0 layout lookups on PresentX / auto-remap paths.
    this._pipelineBglCache = new WeakMap();
    // W354/#2419: per-pass state-change filter (default enabled, including remapped bind groups
    // across both render and compute passes, reset cleanly on pass and pipeline-layout changes).
    this.elideRedundantState = options.elideRedundantState !== false;
    this.elideRemappedBindGroups = options.elideRemappedBindGroups !== false;
    this._flushHasV1BindGroup = false;
    this._passState = {
      pass: null,
      passKind: null,
      pipelineLayoutKey: null,
      hasViewport: false,
      vpX: 0,
      vpY: 0,
      vpW: 0,
      vpH: 0,
      vpMinD: 0,
      vpMaxD: 1,
      vpRawX: 0,
      vpRawY: 0,
      vpRawW: 0,
      vpRawH: 0,
      vpRawMinD: 0,
      vpRawMaxD: 1,
      hasScissor: false,
      scX: 0,
      scY: 0,
      scW: 0,
      scH: 0,
      scRawX: 0,
      scRawY: 0,
      scRawW: 0,
      scRawH: 0,
      hasBlend: false,
      bcR: 0,
      bcG: 0,
      bcB: 0,
      bcA: 0,
      hasStencil: false,
      stencilRef: 0,
      bgMask: 0,
      bgGroups: new Array(MAX_FAST_PASS_BG_SLOTS).fill(null),
      bgHasOffsets: new Uint8Array(MAX_FAST_PASS_BG_SLOTS),
      bgOffsetsLen: new Int32Array(MAX_FAST_PASS_BG_SLOTS),
      bgOffsetsData: new Uint32Array(MAX_FAST_PASS_BG_SLOTS * MAX_FAST_PASS_DYN_OFFSETS),
      bgOffsetsOverflow: new Array(MAX_FAST_PASS_BG_SLOTS).fill(null),
      bgOverflow: null,
    };
    this._scratchSwapchainFormatDesc = { format: '' };
    this._scratchBlendConstant = { r: 0, g: 0, b: 0, a: 0 };
    this._remapFastIndex =
      bindGroupFastpath && typeof bindGroupFastpath.RemapFastIndex === 'function'
        ? new bindGroupFastpath.RemapFastIndex()
        : null;
    this._remapEntryPool =
      bindGroupFastpath && typeof bindGroupFastpath.BindGroupEntryPool === 'function'
        ? new bindGroupFastpath.BindGroupEntryPool()
        : null;
    this._v2BindGroupDedupCache =
      bindGroupFastpath &&
      typeof bindGroupFastpath.BindGroupV2DedupCache === 'function' &&
      options.enableBindGroupV2Dedup !== false
        ? new bindGroupFastpath.BindGroupV2DedupCache(options.v2BindGroupDedupLimit)
        : null;
    this._deviceBufferLimitsCache =
      bindGroupFastpath && typeof bindGroupFastpath.createDeviceBufferLimitsCache === 'function'
        ? bindGroupFastpath.createDeviceBufferLimitsCache()
        : null;
    this._lastCreateBindGroup2Meta = {
      id: 0,
      layoutId: 0,
      hasCbv: false,
      hasTexture: false,
      hasSampler: false,
    };
    this._reuseRenderPassDescScratch = options.reuseRenderPassDescriptorScratch === true;
    this._scratchRpColorAttachments = [];
    this._scratchRpColorSlots = new Array(8);
    this._scratchRpColorClearSlots = new Array(8);
    for (let i = 0; i < 8; i += 1) {
      this._scratchRpColorClearSlots[i] = { r: 0, g: 0, b: 0, a: 1 };
      this._scratchRpColorSlots[i] = {
        view: null,
        loadOp: 'load',
        storeOp: 'store',
        clearValue: undefined,
        depthSlice: undefined,
      };
    }
    this._scratchRpDepthSlot = {
      view: null,
      depthReadOnly: undefined,
      depthLoadOp: undefined,
      depthStoreOp: undefined,
      depthClearValue: undefined,
      stencilReadOnly: undefined,
      stencilLoadOp: undefined,
      stencilStoreOp: undefined,
      stencilClearValue: undefined,
    };
    this._scratchRpDescriptor = {
      colorAttachments: this._scratchRpColorAttachments,
      depthStencilAttachment: undefined,
      timestampWrites: undefined,
    };
    Object.defineProperty(this._scratchRpDescriptor, '_isScratchPassDescriptor', {
      value: true,
      enumerable: false,
      configurable: false,
      writable: false,
    });
    this._scratchAttViewDesc = {
      format: undefined,
      dimension: undefined,
      aspect: undefined,
      baseMipLevel: undefined,
      mipLevelCount: undefined,
      baseArrayLayer: undefined,
      arrayLayerCount: undefined,
    };
    this._scratchBoundComputeGroupBglIds = new Int32Array(8);
    this._scratchBoundRenderGroupBglIds = new Int32Array(8);
    this._everSawSetIndexBuffer = false;
    this._scratchFilteredCmds = [];
    this._scratchTexMeta = {
      texture: null,
      meta: null,
      width: null,
      height: null,
      depthOrArrayLayers: 1,
      mipLevelCount: null,
      sampleCount: null,
      format: null,
      usage: null,
      dimension: null,
    };
    this._scratchTexMetaSize = {
      texture: null,
      meta: null,
      width: null,
      height: null,
      depthOrArrayLayers: 1,
      mipLevelCount: null,
      sampleCount: null,
      format: null,
      usage: null,
      dimension: null,
    };
    this._scratchSanitizeRpResult = {
      descriptor: null,
      referenceSize: null,
      sanitizedCount: 0,
      warnings: EMPTY_WARNINGS,
    };
    this._scratchSeenBindings = new Set();
    this._scratchRemapUsedIndices = new Set();
    this._scratchPresentXParams = {
      planeTextureId: 0,
      viewDesc: null,
      viewFormat: null,
      sampler: null,
      samplerId: 0,
      samplerKind: 'filtering',
      pipeline: null,
      pipelineId: 0,
      textureBinding: 0,
      samplerBinding: 1,
    };
    this._scratchPresentXResult = {
      view: null,
      bindGroup: null,
      hit: false,
      cacheKey: '',
    };
    this._lastRemappedBgKey = null;
    this._lastPresentXCacheKey = null;
    this._scratchLastRenderGroup0 = { bindGroupId: 0, bindGroupDesc: null, dynamicOffsets: EMPTY_DYNAMIC_OFFSETS };
    this._scratchLastComputeGroup0 = { bindGroupId: 0, bindGroupDesc: null, dynamicOffsets: EMPTY_DYNAMIC_OFFSETS };
    this._scratchRemapResult = { status: 'empty', bindGroup: null };
    this._scratchColorSizes = [];
    this._scratchColorSizeSlots = [
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
      { width: 0, height: 0 },
    ];
    this._scratchDepthSizeSlot = { width: 0, height: 0 };
    this._scratchColorSampleCounts = [];
    this._scratchColorFormats = [];
    this._scratchAttachmentSizes = {
      colors: this._scratchColorSizes,
      colorSampleCounts: this._scratchColorSampleCounts,
      colorFormats: this._scratchColorFormats,
      depthStencil: null,
      depthSampleCount: null,
      depthFormat: null,
      depthUsage: null,
      device: null,
    };
    this._activePassTargetSizeSlot = { width: 0, height: 0 };
    this.textureMeta = new Map(); // textureId -> { id, requestedFormat, format, bcFallback, usage, width, height }
    this.dummies = new Map();
    this._interstageFsModules = new Map();
    this._interstageCompatCache = new Map();
    this._paddedBufferCache = new Map();
    this._paddedBuffersBySourceId = new Map();
    this._attachmentProxyPlanner =
      attachmentProxyMod && typeof attachmentProxyMod.AttachmentProxyPlanner === 'function'
        ? new attachmentProxyMod.AttachmentProxyPlanner({
            maxEntries:
              Number.isInteger(options.maxAttachmentProxyTextures) &&
              options.maxAttachmentProxyTextures > 0
                ? options.maxAttachmentProxyTextures
                : 32,
            retireTexture:
              processor && typeof processor._retireOrDestroyGpuResource === 'function'
                ? (tex) => processor._retireOrDestroyGpuResource(tex, 0)
                : null,
          })
        : null;
    this._activePassProxies = null;
    this._activePassRenderArea = null;
    this._pendingPassProxies = null;
    this._pendingPassRenderArea = null;
    this.emptyLayout = null;
    this.emptyFragment = null;
    this.stats = { packets: 0, errors: 0 };
    this._pipelineCensus =
      pipelineCensusMod && typeof pipelineCensusMod.PipelineCensus === 'function'
        ? new pipelineCensusMod.PipelineCensus()
        : null;
    this._pipelineCensusLoggedAt = 0;
    this.telemetry = {
      legacyEntryPointRemaps: 0,
      depthCompareDefaults: 0,
      rootSigGroup0Layouts: 0,
      autoLayoutFallbacks: 0,
      bindGroupKindMismatches: 0,
      computePipelineCount: 0,
      computeDispatchCount: 0,
      skippedComputeDispatchCount: 0,
      clampedComputeDispatchCount: 0,
      texture2Count: 0,
      textureCopies: 0,
      textureCopiesMissing: 0,
      textureClears: 0,
      textureClearsMissing: 0,
      bcFormatFallbacks: 0,
      usageStrips: 0,
      unfilterableFloatFallbacks: 0,
      dynamicOffsetRemaps: 0,
      dynamicOffsetClamps: 0,
      remappedBindGroupEvictions: 0,
      asyncPipelineCompiles: 0,
      asyncPipelineFailures: 0,
      pendingAsyncPipelineSkips: 0,
      suppressedMissingTextureErrors: 0,
      presentxBindGroupCacheHits: 0,
      presentxBindGroupCacheMisses: 0,
      fallbackSamplersBound: 0,
      clampedViewports: 0,
      clampedScissors: 0,
      strippedNonBlendableBlends: 0,
      sanitizedAttachments: 0,
      attachmentProxiesUsed: 0,
      elidedViewportSets: 0,
      elidedScissorSets: 0,
      elidedBlendConstantSets: 0,
      elidedStencilRefSets: 0,
      elidedBindGroupSets: 0,
      textureViewCacheHits: 0,
      textureViewCacheMisses: 0,
      bindingArrayLayouts: 0,
      bindingArrayBindGroups: 0,
      rtArenaGroup3Binds: 0,
      missingResourceFallbacks: 0,
      bindGroupValidationFallbacks: 0,
      viewDimDummySubstitutions: 0,
      viewDimCoercions: 0,
      viewDimUnfixableKinds: new Map(),
      stageLimitLayoutSkips: 0,
      overLimitBindGroupLayouts: 0,
      overLimitPipelineLayouts: 0,
      remapLayoutsOverLimits: 0,
      remapOverLimitSkips: 0,
      unknownBindGroupErrors: 0,
      skippedUnboundPassOps: 0,
      skippedInvalidIndirectOps: 0,
      interstagePatchedPipelines: 0,
      interstageLocationRemapFixes: 0,
      interstageRemapCacheHits: 0,
      writeMasksCleared: 0,
      undersizedBufferZeroPads: 0,
      paddedBufferWriteSyncs: 0,
    };
    this._warningRing = new Array(MAX_TELEMETRY_WARNINGS);
    this._warningHead = 0;
    this._warningCount = 0;
    Object.defineProperty(this.telemetry, 'warnings', {
      enumerable: true,
      configurable: true,
      get: () => this._snapshotWarnings(),
    });
    this._seenWarningKeys = new Set();
    this._lastWarnedVpClampW = -1;
    this._lastWarnedVpClampH = -1;
    this._lastWarnedScClampW = -1;
    this._lastWarnedScClampH = -1;
    this._everSawSetIndexBuffer = false;
    this._swapchainFormatResolvers = new Map();
    this.lastError = null;
    this._packetError = null;
    // W104: 'gen:textureId' keys of missing render-pass attachments already reported once.
    this._reportedMissingTextures = new Set();
    this._suppressPacketError = false;
    this._activePass = null;
    this._activePassTargetSize = null;
    this._lastPassReferenceSize = null;
    // Authoritative post-rewrite formats for the currently built/active render pass (zero-alloc).
    this._activePassFormatsValid = false;
    this._activePassColorFormats = [];
    this._activePassDepthFormat = null;
    this._activePassSampleCount = 1;
    this._activePassDepthReadOnly = false;
    this._activePassStencilReadOnly = false;
    // W302: pre-allocated scratch bag and reusable END_RENDER_PASS command for zero-alloc hot paths.
    this._scratch = createRenderStateScratch();
    this._scratchSanitizeRpResult = this._scratch.sanitizeRenderPass;
    this._endRenderPassCmd = {
      type: 'renderState',
      _rsPassOp: 'endRenderPass',
      _wgpuMeta: { kind: 'endRenderPass' },
      run: (ctl) => {
        try {
          if (ctl && ctl.passKind === 'render' && typeof ctl.endPass === 'function') {
            ctl.endPass();
          }
        } finally {
          try {
            this._flushActivePassProxies(ctl && ctl.encoder);
          } finally {
            this._activePass = null;
            this._activePassTargetSize = null;
            this._activePassRenderArea = null;
            this._lastPassReferenceSize = null;
            this._resetPassState(null);
            this._clearActivePassFormats();
          }
        }
      },
    };
  }

  getEffectiveViewFormat(view) {
    return getEffectiveViewFormat(view);
  }

  _clearActivePassFormats() {
    this._activePassFormatsValid = false;
    this._activePassColorFormats.length = 0;
    this._activePassDepthFormat = null;
    this._activePassSampleCount = 1;
    this._activePassDepthReadOnly = false;
    this._activePassStencilReadOnly = false;
  }

  _clearScratchRenderPassDescriptor() {
    if (this._scratchRpColorAttachments) {
      this._scratchRpColorAttachments.length = 0;
    }
    if (this._scratchRpColorSlots) {
      for (let i = 0; i < this._scratchRpColorSlots.length; i += 1) {
        const slot = this._scratchRpColorSlots[i];
        slot.view = null;
        slot.clearValue = undefined;
        slot.depthSlice = undefined;
      }
    }
    if (this._scratchRpDepthSlot) {
      this._scratchRpDepthSlot.view = null;
    }
    if (this._scratchRpDescriptor) {
      this._scratchRpDescriptor.depthStencilAttachment = undefined;
      this._scratchRpDescriptor.timestampWrites = undefined;
    }
  }

  _resetPassBindGroups(pass, passKind = null) {
    const ps = this._passState;
    if (pass !== undefined && (ps.pass !== pass || (passKind !== null && ps.passKind !== passKind))) {
      return this._resetPassState(pass, passKind);
    }
    let mask = ps.bgMask;
    while (mask !== 0) {
      const bit = mask & -mask;
      const slot = 31 - Math.clz32(bit);
      mask ^= bit;
      ps.bgGroups[slot] = null;
      ps.bgHasOffsets[slot] = 0;
      ps.bgOffsetsLen[slot] = 0;
    }
    ps.bgMask = 0;
    if (ps.bgOverflow !== null && ps.bgOverflow.size > 0) {
      ps.bgOverflow.clear();
    }
    return ps;
  }

  _onPassPipelineLayoutChange(pass, layoutKey, passKind = null) {
    const ps = this._syncPassState(pass, passKind);
    if (ps.pipelineLayoutKey !== null && ps.pipelineLayoutKey !== layoutKey) {
      this._resetPassBindGroups(pass, passKind);
    }
    ps.pipelineLayoutKey = layoutKey;
  }

  _resetPassState(pass, passKind = null) {
    const ps = this._passState;
    ps.pass = pass;
    ps.passKind = passKind;
    ps.pipelineLayoutKey = null;
    ps.hasViewport = false;
    ps.hasScissor = false;
    ps.hasBlend = false;
    ps.hasStencil = false;
    let mask = ps.bgMask;
    while (mask !== 0) {
      const bit = mask & -mask;
      const slot = 31 - Math.clz32(bit);
      mask ^= bit;
      ps.bgGroups[slot] = null;
      ps.bgHasOffsets[slot] = 0;
      ps.bgOffsetsLen[slot] = 0;
    }
    ps.bgMask = 0;
    if (ps.bgOverflow !== null && ps.bgOverflow.size > 0) {
      ps.bgOverflow.clear();
    }
    return ps;
  }

  _syncPassState(pass, passKind = null) {
    const ps = this._passState;
    if (ps.pass !== pass || (passKind !== null && ps.passKind !== null && ps.passKind !== passKind)) {
      return this._resetPassState(pass, passKind);
    }
    if (passKind !== null && ps.passKind === null) {
      ps.passKind = passKind;
    }
    return ps;
  }

  _isPassBindGroupRedundant(pass, groupIndex, bindGroup, offsets, passKind = null) {
    if (!bindGroup || bindGroup.destroyed === true) return false;
    const ps = this._syncPassState(pass, passKind);
    const hasOff = offsets !== null && offsets !== undefined ? 1 : 0;
    const len = hasOff === 1 ? offsets.length : 0;
    if (groupIndex >= 0 && groupIndex < MAX_FAST_PASS_BG_SLOTS) {
      const bit = 1 << groupIndex;
      if ((ps.bgMask & bit) === 0 || ps.bgGroups[groupIndex] !== bindGroup) {
        return false;
      }
      if (ps.bgHasOffsets[groupIndex] !== hasOff) {
        // Treat null/undefined and empty [] offsets identically on the same bind group only when both have len === 0?
        // Preserve strict match between explicit offsets array presence and length.
        if (!(len === 0 && ps.bgOffsetsLen[groupIndex] === 0)) return false;
      }
      if (ps.bgOffsetsLen[groupIndex] !== len) return false;
      if (len === 0) return true;
      if (len <= MAX_FAST_PASS_DYN_OFFSETS) {
        const base = groupIndex * MAX_FAST_PASS_DYN_OFFSETS;
        const data = ps.bgOffsetsData;
        for (let i = 0; i < len; i += 1) {
          if (data[base + i] !== offsets[i]) return false;
        }
        return true;
      }
      const ov = ps.bgOffsetsOverflow[groupIndex];
      if (!ov || ov.length < len) return false;
      for (let i = 0; i < len; i += 1) {
        if (ov[i] !== offsets[i]) return false;
      }
      return true;
    }
    if (ps.bgOverflow === null) return false;
    const rec = ps.bgOverflow.get(groupIndex);
    if (!rec || rec.bindGroup !== bindGroup || rec.len !== len) return false;
    if (len === 0) return true;
    for (let i = 0; i < len; i += 1) {
      if (rec.offsets[i] !== offsets[i]) return false;
    }
    return true;
  }

  _recordPassBindGroup(pass, groupIndex, bindGroup, offsets, passKind = null) {
    const ps = this._syncPassState(pass, passKind);
    const hasOff = offsets !== null && offsets !== undefined ? 1 : 0;
    const len = hasOff === 1 ? offsets.length : 0;
    if (groupIndex >= 0 && groupIndex < MAX_FAST_PASS_BG_SLOTS) {
      const bit = 1 << groupIndex;
      ps.bgMask |= bit;
      ps.bgGroups[groupIndex] = bindGroup;
      ps.bgHasOffsets[groupIndex] = hasOff;
      ps.bgOffsetsLen[groupIndex] = len;
      if (len > 0) {
        if (len <= MAX_FAST_PASS_DYN_OFFSETS) {
          const base = groupIndex * MAX_FAST_PASS_DYN_OFFSETS;
          const data = ps.bgOffsetsData;
          for (let i = 0; i < len; i += 1) {
            data[base + i] = offsets[i];
          }
        } else {
          let ov = ps.bgOffsetsOverflow[groupIndex];
          if (!ov || ov.length < len) {
            ov = new Uint32Array(len);
            ps.bgOffsetsOverflow[groupIndex] = ov;
          }
          for (let i = 0; i < len; i += 1) {
            ov[i] = offsets[i];
          }
        }
      }
      return;
    }
    if (ps.bgOverflow === null) ps.bgOverflow = new Map();
    let rec = ps.bgOverflow.get(groupIndex);
    if (!rec) {
      rec = { bindGroup, len, offsets: len > 0 ? new Uint32Array(len) : null };
      ps.bgOverflow.set(groupIndex, rec);
    } else {
      rec.bindGroup = bindGroup;
      rec.len = len;
      if (len > 0 && (!rec.offsets || rec.offsets.length < len)) {
        rec.offsets = new Uint32Array(len);
      }
    }
    for (let i = 0; i < len; i += 1) {
      rec.offsets[i] = offsets[i];
    }
  }

  _getPipelineGroup0Layout(pipeline) {
    if (!pipeline || typeof pipeline.getBindGroupLayout !== 'function') return null;
    if (this._pipelineBglCache.has(pipeline)) {
      return this._pipelineBglCache.get(pipeline);
    }
    let layout = null;
    try {
      layout = pipeline.getBindGroupLayout(0) || null;
    } catch (_) {
      layout = null;
    }
    if (layout) {
      this._pipelineBglCache.set(pipeline, layout);
    }
    return layout;
  }

  getPipelineCensus() {
    return this._pipelineCensus ? this._pipelineCensus.snapshot() : null;
  }

  getStats() {
    return {
      packets: this.stats.packets,
      errors: this.stats.errors,
      legacyEntryPointRemaps: this.telemetry.legacyEntryPointRemaps,
      depthCompareDefaults: this.telemetry.depthCompareDefaults,
      rootSigGroup0Layouts: this.telemetry.rootSigGroup0Layouts,
      autoLayoutFallbacks: this.telemetry.autoLayoutFallbacks,
      bindGroupKindMismatches: this.telemetry.bindGroupKindMismatches,
      computePipelineCount: this.telemetry.computePipelineCount,
      computeDispatchCount: this.telemetry.computeDispatchCount,
      skippedComputeDispatchCount: this.telemetry.skippedComputeDispatchCount,
      clampedComputeDispatchCount: this.telemetry.clampedComputeDispatchCount,
      texture2Count: this.telemetry.texture2Count,
      bcFormatFallbacks: this.telemetry.bcFormatFallbacks,
      usageStrips: this.telemetry.usageStrips,
      unfilterableFloatFallbacks: this.telemetry.unfilterableFloatFallbacks,
      presentxBindGroupCacheHits: this.telemetry.presentxBindGroupCacheHits,
      presentxBindGroupCacheMisses: this.telemetry.presentxBindGroupCacheMisses,
      fallbackSamplersBound: this.telemetry.fallbackSamplersBound,
      clampedViewports: this.telemetry.clampedViewports,
      clampedScissors: this.telemetry.clampedScissors,
      strippedNonBlendableBlends: this.telemetry.strippedNonBlendableBlends,
      sanitizedAttachments: this.telemetry.sanitizedAttachments,
      attachmentProxiesUsed: this.telemetry.attachmentProxiesUsed,
      elidedViewportSets: this.telemetry.elidedViewportSets,
      elidedScissorSets: this.telemetry.elidedScissorSets,
      elidedBlendConstantSets: this.telemetry.elidedBlendConstantSets,
      elidedStencilRefSets: this.telemetry.elidedStencilRefSets,
      elidedBindGroupSets: this.telemetry.elidedBindGroupSets,
      textureViewCacheHits: this.telemetry.textureViewCacheHits,
      textureViewCacheMisses: this.telemetry.textureViewCacheMisses,
      bindingArrayLayouts: this.telemetry.bindingArrayLayouts,
      bindingArrayBindGroups: this.telemetry.bindingArrayBindGroups,
      rtArenaGroup3Binds: this.telemetry.rtArenaGroup3Binds,
      missingResourceFallbacks: this.telemetry.missingResourceFallbacks,
      bindGroupValidationFallbacks: this.telemetry.bindGroupValidationFallbacks,
      bindGroupValidationFallbackReasons: this._snapshotFallbackReasons(),
      viewDimDummySubstitutions: this.telemetry.viewDimDummySubstitutions,
      viewDimCoercions: this.telemetry.viewDimCoercions,
      viewDimUnfixableKinds: this._snapshotViewDimUnfixableKinds(),
      stageLimitLayoutSkips: this.telemetry.stageLimitLayoutSkips,
      overLimitBindGroupLayouts: this.telemetry.overLimitBindGroupLayouts,
      overLimitPipelineLayouts: this.telemetry.overLimitPipelineLayouts,
      remapLayoutsOverLimits: this.telemetry.remapLayoutsOverLimits,
      remapOverLimitSkips: this.telemetry.remapOverLimitSkips,
      unknownBindGroupErrors: this.telemetry.unknownBindGroupErrors,
      skippedUnboundPassOps: this.telemetry.skippedUnboundPassOps,
      skippedInvalidIndirectOps: this.telemetry.skippedInvalidIndirectOps,
      interstagePatchedPipelines: this.telemetry.interstagePatchedPipelines,
      interstageLocationRemapFixes: this.telemetry.interstageLocationRemapFixes,
      interstageRemapCacheHits: this.telemetry.interstageRemapCacheHits,
      writeMasksCleared: this.telemetry.writeMasksCleared,
      undersizedBufferZeroPads: this.telemetry.undersizedBufferZeroPads,
      paddedBufferWriteSyncs: this.telemetry.paddedBufferWriteSyncs,
      sampleTypeHintsCount: this.sampleTypeHints ? this.sampleTypeHints.size : 0,
      sampleTypeHintsConflictSummary: this.sampleTypeHints && typeof this.sampleTypeHints.getConflictSummary === 'function' ? this.sampleTypeHints.getConflictSummary() : null,
    };
  }

  _createSampleTypeHints(options = null) {
    if (options && options.sampleTypeHints && typeof options.sampleTypeHints.noteFromBindGroup === 'function') {
      return options.sampleTypeHints;
    }
    if (!sampleTypeHintsMod) {
      sampleTypeHintsMod =
        (typeof globalThis !== 'undefined' && globalThis.PlayGta6SampleTypeHints) ||
        (globalScope && globalScope.PlayGta6SampleTypeHints) ||
        null;
    }
    if (sampleTypeHintsMod && typeof sampleTypeHintsMod.createSampleTypeHints === 'function') {
      return sampleTypeHintsMod.createSampleTypeHints();
    }
    return null;
  }

  getSampleTypeHints() {
    if (!this.sampleTypeHints) {
      this.sampleTypeHints = this._createSampleTypeHints(null);
    }
    return this.sampleTypeHints;
  }

  getTelemetry() {
    const hintsRecorder = this.sampleTypeHints;
    const hintsCount = hintsRecorder ? hintsRecorder.size : 0;
    const out = {
      legacyEntryPointRemaps: this.telemetry.legacyEntryPointRemaps,
      depthCompareDefaults: this.telemetry.depthCompareDefaults,
      rootSigGroup0Layouts: this.telemetry.rootSigGroup0Layouts,
      autoLayoutFallbacks: this.telemetry.autoLayoutFallbacks,
      bindGroupKindMismatches: this.telemetry.bindGroupKindMismatches,
      computePipelineCount: this.telemetry.computePipelineCount,
      computeDispatchCount: this.telemetry.computeDispatchCount,
      skippedComputeDispatchCount: this.telemetry.skippedComputeDispatchCount,
      clampedComputeDispatchCount: this.telemetry.clampedComputeDispatchCount,
      texture2Count: this.telemetry.texture2Count,
      bcFormatFallbacks: this.telemetry.bcFormatFallbacks,
      usageStrips: this.telemetry.usageStrips,
      unfilterableFloatFallbacks: this.telemetry.unfilterableFloatFallbacks,
      dynamicOffsetRemaps: this.telemetry.dynamicOffsetRemaps,
      dynamicOffsetClamps: this.telemetry.dynamicOffsetClamps,
      remappedBindGroupEvictions: this.telemetry.remappedBindGroupEvictions,
      asyncPipelineCompiles: this.telemetry.asyncPipelineCompiles,
      asyncPipelineFailures: this.telemetry.asyncPipelineFailures,
      pendingAsyncPipelineSkips: this.telemetry.pendingAsyncPipelineSkips,
      suppressedMissingTextureErrors: this.telemetry.suppressedMissingTextureErrors,
      presentxBindGroupCacheHits: this.telemetry.presentxBindGroupCacheHits,
      presentxBindGroupCacheMisses: this.telemetry.presentxBindGroupCacheMisses,
      fallbackSamplersBound: this.telemetry.fallbackSamplersBound,
      clampedViewports: this.telemetry.clampedViewports,
      clampedScissors: this.telemetry.clampedScissors,
      strippedNonBlendableBlends: this.telemetry.strippedNonBlendableBlends,
      sanitizedAttachments: this.telemetry.sanitizedAttachments,
      attachmentProxiesUsed: this.telemetry.attachmentProxiesUsed,
      elidedViewportSets: this.telemetry.elidedViewportSets,
      elidedScissorSets: this.telemetry.elidedScissorSets,
      elidedBlendConstantSets: this.telemetry.elidedBlendConstantSets,
      elidedStencilRefSets: this.telemetry.elidedStencilRefSets,
      elidedBindGroupSets: this.telemetry.elidedBindGroupSets,
      textureViewCacheHits: this.telemetry.textureViewCacheHits,
      textureViewCacheMisses: this.telemetry.textureViewCacheMisses,
      bindingArrayLayouts: this.telemetry.bindingArrayLayouts,
      bindingArrayBindGroups: this.telemetry.bindingArrayBindGroups,
      rtArenaGroup3Binds: this.telemetry.rtArenaGroup3Binds,
      missingResourceFallbacks: this.telemetry.missingResourceFallbacks,
      bindGroupValidationFallbacks: this.telemetry.bindGroupValidationFallbacks,
      bindGroupValidationFallbackReasons: this._snapshotFallbackReasons(),
      viewDimDummySubstitutions: this.telemetry.viewDimDummySubstitutions,
      viewDimCoercions: this.telemetry.viewDimCoercions,
      viewDimUnfixableKinds: this._snapshotViewDimUnfixableKinds(),
      stageLimitLayoutSkips: this.telemetry.stageLimitLayoutSkips,
      overLimitBindGroupLayouts: this.telemetry.overLimitBindGroupLayouts,
      overLimitPipelineLayouts: this.telemetry.overLimitPipelineLayouts,
      remapLayoutsOverLimits: this.telemetry.remapLayoutsOverLimits,
      remapOverLimitSkips: this.telemetry.remapOverLimitSkips,
      unknownBindGroupErrors: this.telemetry.unknownBindGroupErrors,
      skippedUnboundPassOps: this.telemetry.skippedUnboundPassOps,
      skippedInvalidIndirectOps: this.telemetry.skippedInvalidIndirectOps,
      interstagePatchedPipelines: this.telemetry.interstagePatchedPipelines,
      interstageLocationRemapFixes: this.telemetry.interstageLocationRemapFixes,
      interstageRemapCacheHits: this.telemetry.interstageRemapCacheHits,
      writeMasksCleared: this.telemetry.writeMasksCleared,
      undersizedBufferZeroPads: this.telemetry.undersizedBufferZeroPads,
      paddedBufferWriteSyncs: this.telemetry.paddedBufferWriteSyncs,
      sampleTypeHintsCount: hintsCount,
      sampleTypeHintsConflictSummary: hintsRecorder && typeof hintsRecorder.getConflictSummary === 'function' ? hintsRecorder.getConflictSummary() : null,
      v2BindGroupDedup: this._v2BindGroupDedupCache && typeof this._v2BindGroupDedupCache.getStats === 'function' ? this._v2BindGroupDedupCache.getStats() : null,
      warnings: this._snapshotWarnings(),
    };
    if (hintsCount > 0 && hintsRecorder && typeof hintsRecorder.toArray === 'function') {
      out.sampleTypeHints = hintsRecorder.toArray();
    }
    if (hintsRecorder && hintsRecorder.nonIntegerCount > 0 && typeof hintsRecorder.getNonIntegerSlots === 'function') {
      out.nonIntegerSlots = hintsRecorder.getNonIntegerSlots();
    }
    return out;
  }

  _snapshotFallbackReasons() {
    const src = this.telemetry && this.telemetry.bindGroupValidationFallbackReasons;
    return src ? Object.assign({}, src) : {};
  }

  _snapshotViewDimUnfixableKinds() {
    const out = {};
    const kinds = this.telemetry && this.telemetry.viewDimUnfixableKinds;
    if (kinds instanceof Map) {
      kinds.forEach((v, k) => {
        out[k] = v;
      });
    } else if (kinds && typeof kinds === 'object') {
      for (const k in kinds) {
        if (Object.prototype.hasOwnProperty.call(kinds, k)) {
          out[k] = kinds[k];
        }
      }
    }
    return out;
  }

  _snapshotWarnings() {
    const count = this._warningCount;
    if (count === 0) return [];
    const out = new Array(count);
    const ring = this._warningRing;
    const cap = MAX_TELEMETRY_WARNINGS;
    let idx = this._warningHead;
    for (let i = 0; i < count; i += 1) {
      out[i] = ring[idx];
      idx += 1;
      if (idx === cap) idx = 0;
    }
    return out;
  }

  _recordTelemetryWarning(message) {
    if (typeof message !== 'string' || message.length === 0) return;
    const cap = MAX_TELEMETRY_WARNINGS;
    if (this._warningCount < cap) {
      let writeIdx = this._warningHead + this._warningCount;
      if (writeIdx >= cap) writeIdx -= cap;
      this._warningRing[writeIdx] = message;
      this._warningCount += 1;
    } else {
      this._warningRing[this._warningHead] = message;
      this._warningHead += 1;
      if (this._warningHead === cap) this._warningHead = 0;
    }
  }

  _recordTelemetryWarningOnce(key, message) {
    if (typeof key === 'string' && key.length > 0) {
      if (this._seenWarningKeys.has(key)) return;
      if (this._seenWarningKeys.size >= MAX_SEEN_WARNING_KEYS) {
        const oldestKey = this._seenWarningKeys.values().next().value;
        if (oldestKey !== undefined) {
          this._seenWarningKeys.delete(oldestKey);
        }
      }
      this._seenWarningKeys.add(key);
    }
    this._recordTelemetryWarning(message);
  }

  _resolveEntryPoint(shaderEntry, stage) {
    const resolved = resolveShaderEntryPoint(shaderEntry, stage);
    if (resolved.remapped) {
      this.telemetry.legacyEntryPointRemaps += 1;
      this._recordTelemetryWarning(
        `legacy entry point remapped: stage=${stage} default=${resolved.defaultEntryPoint} resolved=${resolved.entryPoint} reason=${resolved.reason}`
      );
    }
    return resolved.entryPoint;
  }

  // Returns true when the opcode belongs to ABI v2 (handled, possibly with an error recorded).
  handlePacket(opcode, view, offset, payloadBytes) {
    this._syncDeviceGeneration();
    this._packetError = null;
    this._suppressPacketError = false;
    switch (opcode) {
      case V2_OPCODES.CREATE_BIND_GROUP_LAYOUT: {
        const ok = this._createBindGroupLayout(view, offset, payloadBytes);
        if (this.processor._bgTrace) this._traceCreate('bgl', ok, view, offset, payloadBytes);
        return this._count(ok);
      }
      case V2_OPCODES.CREATE_PIPELINE_LAYOUT: {
        const ok = this._createPipelineLayout(view, offset, payloadBytes);
        if (this.processor._bgTrace) this._traceCreate('pl', ok, view, offset, payloadBytes);
        return this._count(ok);
      }
      case V2_OPCODES.CREATE_RENDER_PIPELINE2: {
        const ok = payloadBytes >= KEY_OFFSET + KEY_SIZE && this._createRenderPipeline(view, offset);
        if (this.processor._bgTrace) this._traceCreate('rp', ok, view, offset, payloadBytes);
        return this._count(ok);
      }
      case V2_OPCODES.CREATE_COMPUTE_PIPELINE2: {
        const ok = payloadBytes >= 32 && this._createComputePipeline(view, offset);
        if (this.processor._bgTrace) this._traceCreate('cp', ok, view, offset, payloadBytes);
        return this._count(ok);
      }
      case V2_OPCODES.BEGIN_RENDER_PASS:
        return this._count(payloadBytes >= 368 && this._beginRenderPass(view, offset));
      case V2_OPCODES.END_RENDER_PASS: {
        this.processor._passCommands.push(this._endRenderPassCmd);
        return this._count(true);
      }
      case V2_OPCODES.SET_VIEWPORT: {
        if (payloadBytes < VIEWPORT_PACKET_BYTES) return this._count(false);
        const vp = decodeViewportPacket(view, offset, this._scratch.viewport);
        if (!vp) return this._count(false);
        this.processor._passCommands.push(
          this._acquireSetViewportCommand(vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth)
        );
        return this._count(true);
      }
      case V2_OPCODES.SET_SCISSOR_RECT: {
        if (payloadBytes < SCISSOR_PACKET_BYTES) return this._count(false);
        const sc = decodeScissorPacket(view, offset, this._scratch.scissor);
        if (!sc) return this._count(false);
        this.processor._passCommands.push(
          this._acquireSetScissorRectCommand(sc.x, sc.y, sc.width, sc.height)
        );
        return this._count(true);
      }
      case V2_OPCODES.SET_BLEND_CONSTANT: {
        if (payloadBytes < BLEND_CONSTANTS_PACKET_BYTES) return this._count(false);
        const bc = decodeBlendConstantsPacket(view, offset, this._scratch.blendConstants);
        if (!bc) return this._count(false);
        this.processor._passCommands.push(
          this._acquireSetBlendConstantCommand(bc.r, bc.g, bc.b, bc.a)
        );
        return this._count(true);
      }
      case V2_OPCODES.SET_STENCIL_REFERENCE: {
        if (payloadBytes < STENCIL_REF_PACKET_BYTES) return this._count(false);
        const sr = decodeStencilRefPacket(view, offset, this._scratch.stencilRef);
        if (!sr) return this._count(false);
        this.processor._passCommands.push(this._acquireSetStencilReferenceCommand(sr.reference));
        return this._count(true);
      }
      case V2_OPCODES.CREATE_BIND_GROUP2: {
        const ok = this._createBindGroup(view, offset, payloadBytes);
        if (this.processor._bgTrace && payloadBytes >= 4) {
          const id = view.getUint32(offset, true);
          this.processor._bgTrace.noteCreate(
            id,
            ok,
            this.processor.bindGroups.has(id),
            this.processor,
            ok ? null : this._packetError
          );
        }
        return this._count(ok);
      }
      case V2_OPCODES.SET_BIND_GROUP2:
        return this._count(this._setBindGroup(view, offset, payloadBytes));
      case V2_OPCODES.CREATE_SAMPLER2:
        return this._count(payloadBytes >= 24 && this._createSampler(view, offset));
      case V2_OPCODES.CREATE_TEXTURE2:
        return this._count(this._createTexture2(view, offset, payloadBytes));
      case OPCODE_COPY_TEXTURE:
        return this._count(this._copyTexture(view, offset, payloadBytes));
      case OPCODE_CLEAR_TEXTURE:
        return this._count(this._clearTexture(view, offset, payloadBytes));
      default:
        return false;
    }
  }

  // bgTrace (#2419): a layout / pipeline create's result; a silent decode failure gets a reason too.
  _traceCreate(kind, ok, view, offset, payloadBytes) {
    if (payloadBytes < 4) return;
    const id = view.getUint32(offset, true);
    const error = ok ? null : this._packetError || `${kind} packet rejected (${payloadBytes} bytes)`;
    const pending =
      kind === 'rp' ? this.pendingAsyncRenderPipelines : kind === 'cp' ? this.pendingAsyncComputePipelines : null;
    const state = ok && pending && pending.has(id) ? 'pending' : null;
    this.processor._bgTrace.noteObjectCreate(kind, id, ok, this.processor, error, state);
  }

  _count(ok) {
    this.stats.packets += 1;
    if (!ok && this._suppressPacketError) {
      // W104: repeated error already reported once for this device generation.
      this._suppressPacketError = false;
      this.telemetry.suppressedMissingTextureErrors += 1;
      return true;
    }
    if (!ok) {
      this.stats.errors += 1;
      this.lastError = this._packetError || 'malformed or truncated v2 packet';
    }
    return true;
  }

  _acquireSetViewportCommand(x, y, width, height, minDepth, maxDepth) {
    const idx = this._vpCmdPoolUsed;
    this._vpCmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._vpCmdPool.length) {
      cmd = this._vpCmdPool[idx];
      cmd.x = x;
      cmd.y = y;
      cmd.width = width;
      cmd.height = height;
      cmd.minDepth = minDepth;
      cmd.maxDepth = maxDepth;
    } else {
      cmd = new SetViewportCommand(this, x, y, width, height, minDepth, maxDepth);
      this._vpCmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireSetScissorRectCommand(x, y, width, height) {
    const idx = this._scCmdPoolUsed;
    this._scCmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._scCmdPool.length) {
      cmd = this._scCmdPool[idx];
      cmd.x = x;
      cmd.y = y;
      cmd.width = width;
      cmd.height = height;
    } else {
      cmd = new SetScissorRectCommand(this, x, y, width, height);
      this._scCmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireSetBlendConstantCommand(r, g, b, a) {
    const idx = this._bcCmdPoolUsed;
    this._bcCmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._bcCmdPool.length) {
      cmd = this._bcCmdPool[idx];
      cmd.r = r;
      cmd.g = g;
      cmd.b = b;
      cmd.a = a;
    } else {
      cmd = new SetBlendConstantCommand(this, r, g, b, a);
      this._bcCmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireSetStencilReferenceCommand(reference) {
    const idx = this._srCmdPoolUsed;
    this._srCmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._srCmdPool.length) {
      cmd = this._srCmdPool[idx];
      cmd.reference = reference;
    } else {
      cmd = new SetStencilReferenceCommand(this, reference);
      this._srCmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireSetBindGroup2Command(groupIndex, bindGroupId, bindGroup, bindGroupDesc, offsets) {
    const idx = this._sbg2CmdPoolUsed;
    this._sbg2CmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._sbg2CmdPool.length) {
      cmd = this._sbg2CmdPool[idx];
      cmd.groupIndex = groupIndex;
      cmd.bindGroupId = bindGroupId;
      cmd.bindGroup = bindGroup;
      cmd.bindGroupDesc = bindGroupDesc;
      cmd.offsets = offsets;
      cmd._wgpuMeta = cmd;
    } else {
      cmd = new SetBindGroup2Command(this, groupIndex, bindGroupId, bindGroup, bindGroupDesc, offsets);
      this._sbg2CmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireRemappedSetBindGroupCommand(bindGroup, bindGroupId) {
    const idx = this._remappedSbgCmdPoolUsed;
    this._remappedSbgCmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._remappedSbgCmdPool.length) {
      cmd = this._remappedSbgCmdPool[idx];
      cmd.bindGroup = bindGroup;
      cmd.bindGroupId = bindGroupId || 0;
    } else {
      cmd = new RemappedSetBindGroupCommand(this, bindGroup, bindGroupId);
      this._remappedSbgCmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireNoopRenderGroup0Command(bindGroupId) {
    const idx = this._noopGroup0CmdPoolUsed;
    this._noopGroup0CmdPoolUsed = idx + 1;
    let cmd;
    if (idx < this._noopGroup0CmdPool.length) {
      cmd = this._noopGroup0CmdPool[idx];
      cmd.bindGroupId = bindGroupId || 0;
    } else {
      cmd = new NoopRenderGroup0Command(bindGroupId);
      this._noopGroup0CmdPool.push(cmd);
    }
    return cmd;
  }

  _acquireDynamicOffsetsArray(count) {
    const idx = this._dynOffsetsPoolUsed;
    this._dynOffsetsPoolUsed = idx + 1;
    let arr;
    if (idx < this._dynOffsetsPool.length) {
      arr = this._dynOffsetsPool[idx];
      arr.length = count;
    } else {
      arr = new Array(count);
      this._dynOffsetsPool.push(arr);
    }
    return arr;
  }

  _peekBeginRenderPassCommand() {
    const idx = this._brpCmdPoolUsed;
    if (idx < this._brpCmdPool.length) {
      return this._brpCmdPool[idx];
    }
    const cmd = new BeginRenderPassCommand(this, null, null, false, null);
    this._brpCmdPool.push(cmd);
    return cmd;
  }

  _releaseFramePools() {
    for (let i = 0; i < this._sbg2CmdPoolUsed; i += 1) {
      const cmd = this._sbg2CmdPool[i];
      cmd.bindGroup = null;
      cmd.bindGroupDesc = null;
      cmd.offsets = EMPTY_DYNAMIC_OFFSETS;
      cmd._wgpuMeta = cmd;
    }
    for (let i = 0; i < this._remappedSbgCmdPoolUsed; i += 1) {
      this._remappedSbgCmdPool[i].bindGroup = null;
    }
    for (let i = 0; i < this._brpCmdPoolUsed; i += 1) {
      const cmd = this._brpCmdPool[i];
      cmd._resolvers.colors.length = 0;
      cmd._resolvers.depthStencil = null;
      cmd._decoded.colors.length = 0;
      cmd._decoded.depthStencil = null;
      cmd._targetIsSwapchain = false;
      cmd._staticTargetSize = null;
    }
    this._vpCmdPoolUsed = 0;
    this._scCmdPoolUsed = 0;
    this._bcCmdPoolUsed = 0;
    this._srCmdPoolUsed = 0;
    this._sbg2CmdPoolUsed = 0;
    this._remappedSbgCmdPoolUsed = 0;
    this._noopGroup0CmdPoolUsed = 0;
    this._brpCmdPoolUsed = 0;
    this._dynOffsetsPoolUsed = 0;
    this._scratchFilteredCmds.length = 0;
    this._scratchTexMeta.texture = null;
    this._scratchTexMeta.meta = null;
    this._scratchTexMetaSize.texture = null;
    this._scratchTexMetaSize.meta = null;
    this._scratchSanitizeRpResult.descriptor = null;
    this._scratchSanitizeRpResult.referenceSize = null;
    this._scratchSanitizeRpResult.warnings = EMPTY_WARNINGS;
    this._scratchPresentXParams.viewDesc = null;
    this._scratchPresentXParams.sampler = null;
    this._scratchPresentXParams.pipeline = null;
    this._scratchPresentXResult.view = null;
    this._scratchPresentXResult.bindGroup = null;
    this._scratchLastRenderGroup0.bindGroupId = 0;
    this._scratchLastRenderGroup0.bindGroupDesc = null;
    this._scratchLastRenderGroup0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    this._scratchLastComputeGroup0.bindGroupId = 0;
    this._scratchLastComputeGroup0.bindGroupDesc = null;
    this._scratchLastComputeGroup0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    this._scratchRemapResult.status = 'empty';
    this._scratchRemapResult.bindGroup = null;
    this._clearScratchRenderPassDescriptor();
    if (this._vpCmdPool.length > MAX_FRAME_CMD_POOL) this._vpCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._scCmdPool.length > MAX_FRAME_CMD_POOL) this._scCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._bcCmdPool.length > MAX_FRAME_CMD_POOL) this._bcCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._srCmdPool.length > MAX_FRAME_CMD_POOL) this._srCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._sbg2CmdPool.length > MAX_FRAME_CMD_POOL) this._sbg2CmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._remappedSbgCmdPool.length > MAX_FRAME_CMD_POOL) this._remappedSbgCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._noopGroup0CmdPool.length > MAX_FRAME_CMD_POOL) this._noopGroup0CmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._brpCmdPool.length > MAX_FRAME_CMD_POOL) this._brpCmdPool.length = MAX_FRAME_CMD_POOL;
    if (this._dynOffsetsPool.length > MAX_FRAME_CMD_POOL) this._dynOffsetsPool.length = MAX_FRAME_CMD_POOL;
  }

  _parseRemappedBgKeyPipeline(key) {
    return parseRemappedBgKeyPipelineCodec(key);
  }

  _parseRemappedBgKeyBindGroupId(key) {
    return parseRemappedBgKeyBindGroupIdCodec(key);
  }

  _addRemappedBgIndexes(cacheKey, pipelineKey, bindGroupId) {
    return addRemappedBgIndexesCodec(this, cacheKey, pipelineKey, bindGroupId);
  }

  _removeRemappedBgFromPipelineIndex(cacheKey) {
    return removeRemappedBgFromPipelineIndexCodec(this, cacheKey);
  }

  _removeRemappedBgFromBindGroupIndex(cacheKey) {
    return removeRemappedBgFromBindGroupIndexCodec(this, cacheKey);
  }

  _invalidateRemappedBindGroupsForPipeline(pipelineId, isCompute) {
    return invalidateRemappedBindGroupsForPipelineCodec(this, pipelineId, isCompute);
  }

  _invalidateRemappedBindGroupsForBindGroup(bindGroupId) {
    return invalidateRemappedBindGroupsForBindGroupCodec(this, bindGroupId);
  }

  _cacheRemappedBindGroup(cacheKey, bindGroup, pipelineKey, bindGroupId) {
    return cacheRemappedBindGroupCodec(this, cacheKey, bindGroup, pipelineKey, bindGroupId);
  }

  // W186/W354: detect GPUDevice replacement or device-generation bump and flush device-bound caches.
  _syncDeviceGeneration() {
    const liveDevice = (this.processor && this.processor.device) || this.device;
    const liveGen =
      this.processor && Number.isInteger(this.processor._deviceGeneration)
        ? this.processor._deviceGeneration
        : this._cachedDeviceGeneration;
    if (liveDevice !== this.device || liveGen !== this._cachedDeviceGeneration) {
      this.invalidatePresentXCache();
      this.textureViews.clear();
      this._textureViewWeakCache = new WeakMap();
      this._pipelineBglCache = new WeakMap();
      this._textureViewOwners.clear();
      this._textureGenerations.clear();
      clearDummyResourcesFast(this.dummies);
      this._interstageFsModules.clear();
      this._interstageCompatCache.clear();
      this._clearPaddedBufferCache();
      if (this._attachmentProxyPlanner && typeof this._attachmentProxyPlanner.onDeviceLost === 'function') {
        this._attachmentProxyPlanner.onDeviceLost();
      }
      this._activePassProxies = null;
      this._activePassRenderArea = null;
      this._pendingPassProxies = null;
      this._pendingPassRenderArea = null;
      this._activePass = null;
      this._activePassTargetSize = null;
      this._lastPassReferenceSize = null;
      this.layoutsByContent.clear();
      this.remappedBindGroups.clear();
      if (this._remapFastIndex) this._remapFastIndex.clear();
      if (this._remapEntryPool) this._remapEntryPool.clear();
      if (this._v2BindGroupDedupCache) this._v2BindGroupDedupCache.clear();
      this._lastRemappedBgKey = null;
      this._remappedBgByBindGroupId.clear();
      this._remappedBgByPipelineKey.clear();
      this._releaseFramePools();
      this.emptyLayout = null;
      this.emptyFragment = null;
      this._resetPassState(null);
      this._clearActivePassFormats();
      this.device = liveDevice;
      this._cachedDeviceGeneration = liveGen;
      if (this._deviceBufferLimitsCache) {
        this._deviceBufferLimitsCache.device = null;
        this._deviceBufferLimitsCache.deviceGeneration = -1;
        this._deviceBufferLimitsCache.limitsRef = null;
      }
      return true;
    }
    return false;
  }

  _bumpTextureGeneration(textureId) {
    this._nextTextureGeneration += 1;
    const next = this._nextTextureGeneration;
    if (this._textureGenerations.has(textureId)) {
      this._textureGenerations.delete(textureId);
    } else if (this._textureGenerations.size >= MAX_TEXTURE_GENERATIONS) {
      const oldestTextureId = this._textureGenerations.keys().next().value;
      if (oldestTextureId !== undefined) {
        this._textureGenerations.delete(oldestTextureId);
      }
    }
    this._textureGenerations.set(textureId, next);
    return next;
  }

  _getTextureGeneration(textureId, liveTexture) {
    const prevOwner = this._textureViewOwners.get(textureId);
    if (liveTexture && prevOwner && prevOwner !== liveTexture) {
      this._textureViewWeakCache.delete(prevOwner);
      this.textureViews.delete(textureId);
      this._invalidatePresentXCacheForResource(textureId);
      this._textureViewOwners.set(textureId, liveTexture);
      return this._bumpTextureGeneration(textureId);
    }
    if (liveTexture && !prevOwner) {
      this._textureViewOwners.set(textureId, liveTexture);
    }
    return this._textureGenerations.get(textureId) || 0;
  }

  _getPipelineCache() {
    if (this.pipelineCache && typeof this.pipelineCache === 'object') {
      return this.pipelineCache;
    }
    if (this.processor && this.processor.pipelineCache && typeof this.processor.pipelineCache === 'object') {
      return this.processor.pipelineCache;
    }
    return null;
  }

  _resolveDefaultSamplerFromCache(samplerKind) {
    const cache = this._getPipelineCache();
    if (!cache || typeof cache.getOrCreateDefaultSampler !== 'function') {
      return null;
    }
    const kind =
      samplerKind === 'comparison' || samplerKind === 'non-filtering' || samplerKind === 'filtering'
        ? samplerKind
        : 'filtering';
    try {
      const sampler = cache.getOrCreateDefaultSampler(kind);
      return sampler || null;
    } catch (err) {
      this._recordTelemetryWarningOnce(
        `fallback-sampler-error:${kind}`,
        `pipelineCache.getOrCreateDefaultSampler(${kind}) failed: ${String(err && err.message ? err.message : err)}`
      );
      return null;
    }
  }

  _resolveStorageFormat(format) {
    return resolveStorageTextureFormat(format, this.device, this._textureFormatsOptions);
  }

  _cachePresentXBindGroup(cacheKey, entry) {
    return cachePresentXBindGroupCodec(this, cacheKey, entry);
  }

  _invalidatePresentXCacheForResource(resourceId) {
    return invalidatePresentXCacheForResourceCodec(this, resourceId);
  }

  invalidatePresentXCache(filter = null) {
    return invalidatePresentXCacheCodec(this, filter);
  }

  getOrCreatePresentXPlaneBindGroup(params, out = null) {
    return getOrCreatePresentXPlaneBindGroupCodec(this, params, out);
  }

  _flushActivePassProxies(encoder) {
    const proxies = this._activePassProxies;
    if (!proxies) return 0;
    this._activePassProxies = null;
    this._activePassRenderArea = null;
    if (this._attachmentProxyPlanner && encoder) {
      return this._attachmentProxyPlanner.flushPassProxies(encoder, proxies);
    }
    return 0;
  }

  _clearPaddedBufferCache() {
    if (this._paddedBuffersBySourceId) {
      this._paddedBuffersBySourceId.clear();
    }
    if (!this._paddedBufferCache || this._paddedBufferCache.size === 0) return;
    for (const rec of this._paddedBufferCache.values()) {
      const buf = rec && rec.buffer ? rec.buffer : rec;
      if (buf && typeof buf.destroy === 'function') {
        try {
          buf.destroy();
        } catch (_) {
          // Ignore teardown errors on lost/mock devices.
        }
      }
    }
    this._paddedBufferCache.clear();
  }

  invalidatePaddedBuffersForSource(resourceId) {
    if (!this._paddedBuffersBySourceId || this._paddedBuffersBySourceId.size === 0) return 0;
    return evictPaddedBuffersForSourceCodec(this, resourceId);
  }

  syncPaddedBuffersForWrite(resourceId, dstOffset, data) {
    if (!this._paddedBuffersBySourceId || this._paddedBuffersBySourceId.size === 0) return 0;
    return syncPaddedBuffersForWriteCodec(this, this.processor, resourceId, dstOffset, data);
  }

  reset() {
    this.invalidatePresentXCache();
    this.textureViews.clear();
    this._textureViewWeakCache = new WeakMap();
    this._pipelineBglCache = new WeakMap();
    this._textureViewOwners.clear();
    this._textureGenerations.clear();
    this.remappedBindGroups.clear();
    if (this._remapFastIndex) this._remapFastIndex.clear();
    if (this._remapEntryPool) this._remapEntryPool.clear();
    if (this._v2BindGroupDedupCache) this._v2BindGroupDedupCache.clear();
    this._lastRemappedBgKey = null;
    this._remappedBgByBindGroupId.clear();
    this._remappedBgByPipelineKey.clear();
    this._releaseFramePools();
    clearDummyResourcesFast(this.dummies);
    this._interstageFsModules.clear();
    this._interstageCompatCache.clear();
    this._clearPaddedBufferCache();
    if (this._attachmentProxyPlanner && typeof this._attachmentProxyPlanner.reset === 'function') {
      this._attachmentProxyPlanner.reset();
    }
    this._activePassProxies = null;
    this._activePassRenderArea = null;
    this._pendingPassProxies = null;
    this._pendingPassRenderArea = null;
    this.emptyLayout = null;
    this.emptyFragment = null;
    this._activePass = null;
    this._activePassTargetSize = null;
    this._activePassTargetSizeSlot.width = 0;
    this._activePassTargetSizeSlot.height = 0;
    this._lastPassReferenceSize = null;
    this._lastWarnedVpClampW = -1;
    this._lastWarnedVpClampH = -1;
    this._lastWarnedScClampW = -1;
    this._lastWarnedScClampH = -1;
    this._everSawSetIndexBuffer = false;
    this._scratchAttachmentSizes.depthStencil = null;
    this._scratchAttachmentSizes.depthSampleCount = null;
    this._scratchAttachmentSizes.depthFormat = null;
    this._scratchAttachmentSizes.depthUsage = null;
    this._scratchAttachmentSizes.device = null;
    this._resetPassState(null);
    this._clearActivePassFormats();
    if (this._passState && Array.isArray(this._passState.bgOffsetsOverflow)) {
      this._passState.bgOffsetsOverflow.fill(null);
    }
    if (this._deviceBufferLimitsCache) {
      this._deviceBufferLimitsCache.device = null;
      this._deviceBufferLimitsCache.deviceGeneration = -1;
      this._deviceBufferLimitsCache.limitsRef = null;
    }
  }

  onDeviceLost(newDevice) {
    this.reset();
    if (this._attachmentProxyPlanner && typeof this._attachmentProxyPlanner.onDeviceLost === 'function') {
      try {
        this._attachmentProxyPlanner.onDeviceLost();
      } catch (_) {
        // Ignore teardown failures on a lost device.
      }
    }
    this.layoutsByContent.clear();
    this.bindGroupLayouts.clear();
    this.pipelineLayouts.clear();
    this.pipelineLayoutMeta.clear();
    this.computePipelineMeta.clear();
    this.renderPipelineAutoLayoutMeta.clear();
    if (this.processor && typeof this.processor._unpinShaderModuleIds === 'function') {
      for (const tok of this.pendingAsyncRenderPipelines.values()) {
        if (tok) this.processor._unpinShaderModuleIds(tok.shaderIdA, tok.shaderIdB);
      }
      for (const tok of this.pendingAsyncComputePipelines.values()) {
        if (tok) this.processor._unpinShaderModuleIds(tok.shaderIdA, tok.shaderIdB);
      }
    }
    this.pendingAsyncRenderPipelines.clear();
    this.pendingAsyncComputePipelines.clear();
    this.bindGroupDescriptors.clear();
    this.samplerMeta.clear();
    this.textureMeta.clear();
    this._reportedMissingTextures.clear();
    if (arguments.length > 0 && newDevice && typeof newDevice === 'object') {
      this.device = newDevice;
      this._cachedDeviceGeneration =
        this.processor && Number.isInteger(this.processor._deviceGeneration)
          ? this.processor._deviceGeneration
          : this._cachedDeviceGeneration;
    } else {
      this.device = null;
      this._cachedDeviceGeneration = -1;
    }
    if (this.next && typeof this.next.onDeviceLost === 'function') {
      try {
        this.next.onDeviceLost(newDevice);
      } catch (_) {
        // Device-lost propagation must never throw.
      }
    }
  }

  destroy() {
    this.reset();
    if (this._attachmentProxyPlanner && typeof this._attachmentProxyPlanner.destroy === 'function') {
      this._attachmentProxyPlanner.destroy();
    }
    this.bindGroupLayouts.clear();
    this.pipelineLayouts.clear();
    this.pipelineLayoutMeta.clear();
    this.computePipelineMeta.clear();
    this.renderPipelineAutoLayoutMeta.clear();
    if (this.processor && typeof this.processor._unpinShaderModuleIds === 'function') {
      for (const tok of this.pendingAsyncRenderPipelines.values()) {
        if (tok) this.processor._unpinShaderModuleIds(tok.shaderIdA, tok.shaderIdB);
      }
      for (const tok of this.pendingAsyncComputePipelines.values()) {
        if (tok) this.processor._unpinShaderModuleIds(tok.shaderIdA, tok.shaderIdB);
      }
    }
    this.pendingAsyncRenderPipelines.clear();
    this.pendingAsyncComputePipelines.clear();
    this.bindGroupDescriptors.clear();
    this.samplerMeta.clear();
    this.layoutsByContent.clear();
    this.textureMeta.clear();
    this._textureGenerations.clear();
    this._reportedMissingTextures.clear();
    this._swapchainFormatResolvers.clear();
    this._vpCmdPool.length = 0;
    this._scCmdPool.length = 0;
    this._bcCmdPool.length = 0;
    this._srCmdPool.length = 0;
    this._sbg2CmdPool.length = 0;
    this._remappedSbgCmdPool.length = 0;
    this._noopGroup0CmdPool.length = 0;
    this._brpCmdPool.length = 0;
    this._dynOffsetsPool.length = 0;
    this._scratchFilteredCmds.length = 0;
    this._scratchSeenBindings.clear();
    this._scratchRemapUsedIndices.clear();
    this._warningRing.fill(undefined);
    this._warningHead = 0;
    this._warningCount = 0;
    if (this._seenWarningKeys && typeof this._seenWarningKeys.clear === 'function') {
      this._seenWarningKeys.clear();
    }
    this._destroyed = true;
  }

  // DestroyResource hook: forget layouts, metadata and cached views of `id`.
  destroyResource(id) {
    if (this.processor && this.processor._bgTrace) {
      this.processor._bgTrace.noteDestroy(id, this.processor);
      this.processor._bgTrace.noteObjectDestroy(id, this.processor);
    }
    this.bindGroupLayouts.delete(id);
    this.pipelineLayouts.delete(id);
    this.pipelineLayoutMeta.delete(id);
    this.computePipelineMeta.delete(id);
    this.renderPipelineAutoLayoutMeta.delete(id);
    const pendingRenderTok = this.pendingAsyncRenderPipelines.get(id);
    if (pendingRenderTok) {
      this.pendingAsyncRenderPipelines.delete(id);
      if (this.processor && typeof this.processor._unpinShaderModuleIds === 'function') {
        this.processor._unpinShaderModuleIds(pendingRenderTok.shaderIdA, pendingRenderTok.shaderIdB);
      }
    }
    const pendingComputeTok = this.pendingAsyncComputePipelines.get(id);
    if (pendingComputeTok) {
      this.pendingAsyncComputePipelines.delete(id);
      if (this.processor && typeof this.processor._unpinShaderModuleIds === 'function') {
        this.processor._unpinShaderModuleIds(pendingComputeTok.shaderIdA, pendingComputeTok.shaderIdB);
      }
    }
    this.bindGroupDescriptors.delete(id);
    this.samplerMeta.delete(id);
    this._invalidateRemappedBindGroupsForPipeline(id, true);
    this._invalidateRemappedBindGroupsForPipeline(id, false);
    this._invalidateRemappedBindGroupsForBindGroup(id);
    if (this._v2BindGroupDedupCache) {
      this._v2BindGroupDedupCache.invalidateResource(id);
    }
    this.invalidatePaddedBuffersForSource(id);
    const wasTrackedTexture =
      this.textureMeta.has(id) ||
      this.textureViews.has(id) ||
      this._textureViewOwners.has(id) ||
      this._textureGenerations.has(id) ||
      Boolean(this.processor && this.processor.textures && this.processor.textures.has(id)) ||
      Boolean(this.processor && this.processor._textureMeta && this.processor._textureMeta.has(id));
    this._invalidatePresentXCacheForResource(id);
    if (wasTrackedTexture) {
      this._bumpTextureGeneration(id);
    }
    const prevOwner = this._textureViewOwners.get(id);
    if (prevOwner) {
      this._textureViewWeakCache.delete(prevOwner);
      this._textureViewOwners.delete(id);
    }
    const liveTex = this.processor && this.processor.textures ? this.processor.textures.get(id) : null;
    if (liveTex && liveTex !== prevOwner) {
      this._textureViewWeakCache.delete(liveTex);
    }
    this.textureViews.delete(id);
    this.textureMeta.delete(id);
    if (
      this.processor &&
      this.processor._diagnosticsTracker &&
      typeof this.processor._diagnosticsTracker.removeResource === 'function'
    ) {
      this.processor._diagnosticsTracker.removeResource(id);
    }
    if (
      this.processor &&
      this.processor._pipelineMeta &&
      typeof this.processor._pipelineMeta.delete === 'function'
    ) {
      this.processor._pipelineMeta.delete(id);
    }
  }

  _queue(run) {
    this.processor._passCommands.push({ type: 'renderState', run });
  }

  _queueRender(fn) {
    this._queue((ctl) => {
      if (ctl.passKind === 'render') fn(ctl.pass);
    });
  }

  // ---- Layouts ----

  _createBindGroupLayout(view, offset, payloadBytes) {
    return createBindGroupLayoutCodec(this, view, offset, payloadBytes);
  }

  _emptyBindGroupLayout() {
    return emptyBindGroupLayoutCodec(this);
  }

  _createPipelineLayout(view, offset, payloadBytes) {
    return createPipelineLayoutCodec(this, view, offset, payloadBytes);
  }

  _layoutFor(layoutId) {
    return layoutForCodec(this, layoutId);
  }

  // ---- Pipelines (delegated to pipeline_packet_codec.js) ----

  _ensureShaderModule(id) {
    return ensureShaderModuleCodec(this, id);
  }

  buildRenderPipelineDescriptor(view, offset) {
    return buildRenderPipelineDescriptorCodec(this, view, offset);
  }

  _createRenderPipeline(view, offset) {
    if (this._pipelineCensus) {
      this._pipelineCensus.recordRender(view, offset);
      this._logPipelineCensus();
    }
    this._noteSampleTypeHintPipeline(view, offset, false);
    return createRenderPipelineCodec(this, view, offset);
  }

  // Sample-type hints at create time (#2419): register the pipeline's stage hashes under the bind
  // group layouts of its pipeline layout, so bind groups record their dummies before any draw runs.
  _noteSampleTypeHintPipeline(view, offset, isCompute) {
    const hints = this.sampleTypeHints;
    if (!hints || typeof hints.notePipelineLayout !== 'function') return;
    if (!view || offset + (isCompute ? 12 : 16) > view.byteLength) return;
    const layoutId = view.getUint32(offset + (isCompute ? 8 : 12), true);
    const layoutMeta = layoutId !== 0 ? this.pipelineLayoutMeta.get(layoutId) : null;
    if (!layoutMeta || !Array.isArray(layoutMeta.groupBglIds)) return;
    const shaders = this.processor && this.processor.shaderModules;
    if (!shaders) return;
    const stageHash = (shaderId) => {
      const mod = shaderId !== 0 ? shaders.get(shaderId) : null;
      return (mod && (mod.requestedHash || mod.resolvedHash || mod.hashHex)) || null;
    };
    const a = stageHash(view.getUint32(offset + 4, true));
    if (isCompute) {
      hints.notePipelineLayout(layoutMeta.groupBglIds, { isCompute: true, csHash: a });
    } else {
      const pipelineId = view.getUint32(offset, true);
      const fsId = view.getUint32(offset + 8, true);
      const fsMod = fsId !== 0 ? shaders.get(fsId) : null;
      const fsHash = (fsMod && (fsMod.requestedHash || fsMod.resolvedHash || fsMod.hashHex)) || null;
      const pMeta = this.processor._pipelineMeta ? this.processor._pipelineMeta.get(pipelineId) || null : null;
      const fsGroup0Shift =
        sampleTypeHintsMod && typeof sampleTypeHintsMod.resolveFsGroup0Shift === 'function'
          ? sampleTypeHintsMod.resolveFsGroup0Shift(layoutMeta, pMeta, fsMod)
          : layoutMeta.fsGroup0Shift || (pMeta && pMeta.fsGroup0Shift) || 0;
      hints.notePipelineLayout(layoutMeta.groupBglIds, { isCompute: false, vsHash: a, fsHash, fsGroup0Shift });
    }
  }

  // Throttled `[pipeline_census]` console line (#2419): create-packet classification plus the
  // async compile queue, so a run log shows requests vs distinct PSOs vs compiles over time.
  // Worker only (no importScripts in Node unit tests).
  _logPipelineCensus() {
    const census = this._pipelineCensus;
    if (!census || typeof importScripts !== 'function' || typeof console === 'undefined') return;
    const now = Date.now();
    if (now - this._pipelineCensusLoggedAt < 15000) return;
    this._pipelineCensusLoggedAt = now;
    let queue = '';
    const cache = this.processor && this.processor.asyncPipelineCache;
    if (cache && typeof cache.getStats === 'function') {
      try {
        const st = cache.getStats();
        queue =
          ` queue=queued:${st.queuedCount},inFlight:${st.inFlightCount},completed:${st.completedCount},` +
          `deduped:${st.dedupedCount},coalesced:${st.coalescedCompiles}`;
      } catch (_) {
        queue = '';
      }
    }
    const snap = census.snapshot();
    console.log(
      `[pipeline_census] ${formatCensusKind('render', snap.render)} ${formatCensusKind('compute', snap.compute)} ` +
        `pass=${snap.passVariants.created}{${formatCensusCounts(snap.passVariants.reasons)}} overflow=${snap.overflow}${queue}`
    );
  }

  _asyncPipelineCacheFor(kind) {
    return asyncPipelineCacheForCodec(this, kind);
  }

  isAsyncPipelinePending(id, isCompute) {
    return isAsyncPipelinePendingCodec(this, id, isCompute);
  }

  _compilePipelineAsync(asyncCache, kind, id, descriptor, fallbackDescriptor, install, shaderIdA = 0, shaderIdB = 0) {
    return compilePipelineAsyncCodec(
      this,
      asyncCache,
      kind,
      id,
      descriptor,
      fallbackDescriptor,
      install,
      shaderIdA,
      shaderIdB
    );
  }

  _onAsyncPipelineSettled(kind, id, token, result, install) {
    return onAsyncPipelineSettledCodec(this, kind, id, token, result, install);
  }

  /** #2419 computeNoSkip: see pipeline_packet_codec.js resolveAsyncPipelineNow. */
  resolveAsyncPipelineNow(kind, id) {
    return resolveAsyncPipelineNowCodec(this, kind, id);
  }

  _recordAsyncPipelineFailure(kind, id, err) {
    return recordAsyncPipelineFailureCodec(this, kind, id, err);
  }

  _compileRenderPipelineAsync(asyncCache, id, descriptor, info) {
    return compileRenderPipelineAsyncCodec(this, asyncCache, id, descriptor, info);
  }

  _installRenderPipeline(id, pipeline, descriptor, info) {
    return installRenderPipelineCodec(this, id, pipeline, descriptor, info);
  }

  _inspectComputeShaderEntryPoint(cs, csId) {
    return inspectComputeShaderEntryPointCodec(this, cs, csId);
  }

  _createComputePipeline(view, offset) {
    if (this._pipelineCensus) {
      this._pipelineCensus.recordComputeV2(view, offset);
      this._logPipelineCensus();
    }
    this._noteSampleTypeHintPipeline(view, offset, true);
    return createComputePipelineCodec(this, view, offset);
  }

  _installComputePipeline(id, pipeline, info) {
    return installComputePipelineCodec(this, id, pipeline, info);
  }

  _handleV1CreateComputePipeline(origHandler, view, payloadOffset) {
    if (this._pipelineCensus && view && payloadOffset + 8 <= view.byteLength) {
      this._pipelineCensus.recordCompute(view.getUint32(payloadOffset, true), view.getUint32(payloadOffset + 4, true));
    }
    return handleV1CreateComputePipelineCodec(this, origHandler, view, payloadOffset);
  }

  _handleV1CreateComputePipelineAsync(id, csId, cs, inspected, view, payloadOffset) {
    return handleV1CreateComputePipelineAsyncCodec(this, id, csId, cs, inspected, view, payloadOffset);
  }

  // ---- Bind-group remapping (delegated to bind_group_packet_codec.js) ----

  _resolveBindGroupDescriptor(bindGroupId) {
    return resolveBindGroupDescriptorCodec(this, bindGroupId);
  }

  _getOrCreateRemappedBindGroup(isCompute, pipelineId, pipeline, wgslBindings, bindGroupId, bindGroupDesc, dynamicOffsets, out = null) {
    return getOrCreateRemappedBindGroupCodec(this, isCompute, pipelineId, pipeline, wgslBindings, bindGroupId, bindGroupDesc, dynamicOffsets, out);
  }

  _remapBufferResourceWithDynamicOffset(r, b, dynOffsets, effectiveBgId) {
    return remapBufferResourceWithDynamicOffsetCodec(this, r, b, dynOffsets, effectiveBgId);
  }

  _remapPickResourceForBinding(b, available, usedIndices, dynOffsets, effectiveBgId) {
    return remapPickResourceForBindingCodec(this, b, available, usedIndices, dynOffsets, effectiveBgId);
  }

  // Guards queued compute dispatches against zero/oversized workgroup dimensions and missing
  // compute pipelines, and remaps @group(0) bind groups for pipelines that fell back to layout:'auto',
  // immediately before WgpuCommandProcessor._flushPresent() executes them.
  _preparePassCommandsForFlush() {
    this._syncDeviceGeneration();
    this._flushHasV1BindGroup = false;
    this._resetPassState(null);
    const cmds = this.processor && this.processor._passCommands;
    if (!Array.isArray(cmds) || cmds.length === 0) return;

    let activePassMode = null; // 'render' | 'compute' | null
    let activeComputePipelineId = null;
    let activeComputePipelineValid = false;
    let activeComputeAutoLayout = null;
    let activeComputeHasKnownLayout = false;
    let activeComputeRequiredGroupsMask = 0;
    let activeComputeExpectedBgls = null;
    let boundComputeGroupsMask = 0;
    let invalidComputeGroupsMask = 0;
    let failedComputeGroupsMask = 0;
    const boundComputeGroupBglIds = this._scratchBoundComputeGroupBglIds;
    boundComputeGroupBglIds.fill(-1);
    let hadExplicitSetComputePipeline = false;
    let group0BoundForCompute = false;
    let hasLastComputeGroup0 = false;
    const lastComputeGroup0 = this._scratchLastComputeGroup0;

    let activeRenderPipelineId = null;
    let activeRenderAutoLayout = null;
    let activeRenderHasKnownLayout = false;
    let activeRenderRequiredGroupsMask = 0;
    let activeRenderExpectsGroup0 = false;
    let activeRenderExpectedBgls = null;
    let boundRenderGroupsMask = 0;
    let invalidRenderGroupsMask = 0;
    let failedRenderGroupsMask = 0;
    const boundRenderGroupBglIds = this._scratchBoundRenderGroupBglIds;
    boundRenderGroupBglIds.fill(-1);
    let inExplicitRenderPass = false;
    let hasIndexBufferInPass = false;
    let hasPrePassIndexBuffer = false;
    const deviceHasStrictValidation = Boolean(
      this.device && typeof this.device.pushErrorScope === 'function'
    );
    let group0BoundForRender = false;
    let hasLastRenderGroup0 = false;
    const lastRenderGroup0 = this._scratchLastRenderGroup0;
    // W103: the bound pipeline is still compiling asynchronously; skip its draws/dispatches.
    let activeRenderPending = false;
    let activeComputePending = false;
    let overLimitRenderGroup0 = false;
    let overLimitComputeGroup0 = false;
    let activePassIsSwapchain = true;
    const presentPolicy = this.processor && this.processor._presentPolicy && typeof this.processor._presentPolicy.noteSkippedDrawInPass === 'function' ? this.processor._presentPolicy : null;
    const visualProbeEnabled = Boolean(
      this.processor && this.processor._visualProbe && this.processor._visualProbe.enabled
    );

    // Zero-alloc pass-command filtering:
    // - Clean frames: writeIdx === i, zero writes, zero allocations.
    // - Drops & 1-to-1 replacements: compact in-place on `cmds` (zero allocations).
    // - Insertions (auto-layout draw/dispatch injecting a bind-group cmd): spill into reusable
    //   `this._scratchFilteredCmds` only if `writeIdx === i`, then copy back into `cmds`.
    const cmdCount = cmds.length;
    let writeIdx = 0;
    let scratchOut = null;

    for (let i = 0; i < cmdCount; i += 1) {
      const cmd = cmds[i];
      if (!cmd) {
        continue;
      }

      if (cmd._rsInvalidBindGroup) {
        const gIdx = cmd._rsInvalidBindGroup.groupIndex;
        const bit = gIdx >= 0 && gIdx < 31 ? 1 << gIdx : 0;
        if (bit !== 0) {
          if (activePassMode === 'compute') {
            boundComputeGroupsMask &= ~bit;
            invalidComputeGroupsMask |= bit;
            failedComputeGroupsMask |= bit;
            if (gIdx >= 0 && gIdx < 8) boundComputeGroupBglIds[gIdx] = -1;
            if (gIdx === 0) {
              group0BoundForCompute = false;
              hasLastComputeGroup0 = false;
            }
          } else if (activePassMode === 'render') {
            boundRenderGroupsMask &= ~bit;
            invalidRenderGroupsMask |= bit;
            failedRenderGroupsMask |= bit;
            if (gIdx >= 0 && gIdx < 8) boundRenderGroupBglIds[gIdx] = -1;
            if (gIdx === 0) {
              group0BoundForRender = false;
              hasLastRenderGroup0 = false;
            }
          } else {
            boundComputeGroupsMask &= ~bit;
            invalidComputeGroupsMask |= bit;
            failedComputeGroupsMask |= bit;
            boundRenderGroupsMask &= ~bit;
            invalidRenderGroupsMask |= bit;
            failedRenderGroupsMask |= bit;
            if (gIdx >= 0 && gIdx < 8) {
              boundComputeGroupBglIds[gIdx] = -1;
              boundRenderGroupBglIds[gIdx] = -1;
            }
            if (gIdx === 0) {
              group0BoundForCompute = false;
              hasLastComputeGroup0 = false;
              group0BoundForRender = false;
              hasLastRenderGroup0 = false;
            }
          }
        }
        continue;
      }

      const passOpKind =
        (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;
      if (passOpKind === 'beginRenderPass' || passOpKind === 'endRenderPass') {
        const isBeginRenderPass = passOpKind === 'beginRenderPass';
        const preservePrePassIb =
          isBeginRenderPass &&
          !inExplicitRenderPass &&
          hasPrePassIndexBuffer &&
          cmd._targetIsSwapchain !== true;
        inExplicitRenderPass = isBeginRenderPass;
        activePassIsSwapchain = isBeginRenderPass ? cmd._targetIsSwapchain === true : true;
        hasPrePassIndexBuffer = false;
        activePassMode = isBeginRenderPass ? 'render' : null;
        activeComputePipelineId = null;
        activeComputePipelineValid = false;
        activeComputeAutoLayout = null;
        activeComputeHasKnownLayout = false;
        activeComputeRequiredGroupsMask = 0;
        activeComputeExpectedBgls = null;
        boundComputeGroupsMask = 0;
        invalidComputeGroupsMask = 0;
        failedComputeGroupsMask = 0;
        boundComputeGroupBglIds.fill(-1);
        hadExplicitSetComputePipeline = false;
        group0BoundForCompute = false;
        hasLastComputeGroup0 = false;
        activeRenderPipelineId = null;
        activeRenderAutoLayout = null;
        activeRenderHasKnownLayout = false;
        activeRenderRequiredGroupsMask = 0;
        activeRenderExpectsGroup0 = false;
        activeRenderExpectedBgls = null;
        boundRenderGroupsMask = 0;
        invalidRenderGroupsMask = 0;
        failedRenderGroupsMask = 0;
        boundRenderGroupBglIds.fill(-1);
        hasIndexBufferInPass = preservePrePassIb;
        group0BoundForRender = false;
        hasLastRenderGroup0 = false;
        activeRenderPending = false;
        activeComputePending = false;
        overLimitRenderGroup0 = false;
        overLimitComputeGroup0 = false;
        if (scratchOut !== null) scratchOut.push(cmd);
        else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (cmd.type === 'setIndexBuffer') {
        this._everSawSetIndexBuffer = true;
        const idxBuf = this.processor.buffers ? this.processor.buffers.get(cmd.bufferId) : null;
        const idxMeta =
          this.processor._bufferMeta && typeof this.processor._bufferMeta.get === 'function'
            ? this.processor._bufferMeta.get(cmd.bufferId)
            : null;
        const idxUsage =
          idxBuf && typeof idxBuf.usage === 'number'
            ? idxBuf.usage
            : idxMeta && typeof idxMeta.usage === 'number'
              ? idxMeta.usage
              : idxBuf && idxBuf.desc && typeof idxBuf.desc.usage === 'number'
                ? idxBuf.desc.usage
                : null;
        const idxValid = Boolean(
          idxBuf &&
            idxBuf.destroyed !== true &&
            (idxUsage === null || (idxUsage & GPU_BUFFER_USAGE_INDEX) !== 0)
        );
        hasIndexBufferInPass = idxValid;
        if (!inExplicitRenderPass) {
          hasPrePassIndexBuffer = idxValid;
        }
        if (scratchOut !== null) scratchOut.push(cmd);
        else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (cmd.type === 'setPipeline') {
        if (activePassMode === 'compute') {
          boundComputeGroupsMask = 0;
          invalidComputeGroupsMask = 0;
          failedComputeGroupsMask = 0;
          boundComputeGroupBglIds.fill(-1);
        }
        activePassMode = 'render';
        activeComputePipelineId = null;
        activeComputePipelineValid = false;
        activeComputeAutoLayout = null;
        activeComputeHasKnownLayout = false;
        activeComputeRequiredGroupsMask = 0;
        activeComputeExpectedBgls = null;
        hadExplicitSetComputePipeline = false;
        group0BoundForCompute = false;
        hasLastComputeGroup0 = false;
        activeComputePending = false;
        overLimitComputeGroup0 = false;
        overLimitRenderGroup0 = false;
        activeRenderPipelineId = cmd.pipelineId;
        activeRenderPending = this.isAsyncPipelinePending(cmd.pipelineId, false);
        if (activeRenderPending) {
          // Never bind an undefined pipeline; its draws are dropped until the compile resolves.
          activeRenderAutoLayout = null;
          activeRenderHasKnownLayout = false;
          activeRenderRequiredGroupsMask = 0;
          activeRenderExpectsGroup0 = false;
          activeRenderExpectedBgls = null;
          group0BoundForRender = false;
          continue;
        }
        const rMeta = this.renderPipelineAutoLayoutMeta.get(cmd.pipelineId) || null;
        activeRenderAutoLayout = rMeta && rMeta.autoLayoutRemap ? rMeta : null;
        if (activeRenderAutoLayout) {
          activeRenderHasKnownLayout = true;
          activeRenderRequiredGroupsMask = 0;
          activeRenderExpectsGroup0 = false;
          activeRenderExpectedBgls = null;
        } else {
          const rPipeMeta =
            this.processor && this.processor._pipelineMeta
              ? this.processor._pipelineMeta.get(cmd.pipelineId) || null
              : null;
          const rLayoutMeta =
            rPipeMeta && rPipeMeta.layoutId ? this.pipelineLayoutMeta.get(rPipeMeta.layoutId) || null : null;
          activeRenderHasKnownLayout = Boolean(rLayoutMeta);
          activeRenderRequiredGroupsMask = rLayoutMeta ? rLayoutMeta.requiredGroupsMask || 0 : 0;
          activeRenderExpectsGroup0 = Boolean(rPipeMeta && rPipeMeta.expectsGroup0);
          activeRenderExpectedBgls =
            rLayoutMeta && Array.isArray(rLayoutMeta.groupBglIds) ? rLayoutMeta.groupBglIds : null;
          if (activeRenderExpectedBgls) {
            for (let g = 0; g < 8; g += 1) {
              const gBit = 1 << g;
              if ((failedRenderGroupsMask & gBit) !== 0) {
                boundRenderGroupsMask &= ~gBit;
                invalidRenderGroupsMask |= gBit;
                continue;
              }
              const boundBgl = boundRenderGroupBglIds[g];
              if (boundBgl < 0) continue;
              const expectedBgl = g < activeRenderExpectedBgls.length ? activeRenderExpectedBgls[g] || 0 : 0;
              if (expectedBgl > 0 && boundBgl > 0 && boundBgl !== expectedBgl) {
                boundRenderGroupsMask &= ~gBit;
                invalidRenderGroupsMask |= gBit;
              } else {
                boundRenderGroupsMask |= gBit;
                invalidRenderGroupsMask &= ~gBit;
              }
            }
          } else {
            invalidRenderGroupsMask = failedRenderGroupsMask;
            for (let g = 0; g < 8; g += 1) {
              const gBit = 1 << g;
              if ((failedRenderGroupsMask & gBit) === 0 && boundRenderGroupBglIds[g] >= 0) {
                boundRenderGroupsMask |= gBit;
              }
            }
          }
        }
        group0BoundForRender = false;
        if (scratchOut !== null) scratchOut.push(cmd);
        else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (cmd.type === 'setComputePipeline') {
        if (activePassMode === 'render') {
          boundRenderGroupsMask = 0;
          invalidRenderGroupsMask = 0;
          failedRenderGroupsMask = 0;
          boundRenderGroupBglIds.fill(-1);
          hasIndexBufferInPass = false;
          hasPrePassIndexBuffer = false;
          inExplicitRenderPass = false; activePassIsSwapchain = true;
        }
        activePassMode = 'compute';
        activeRenderPipelineId = null;
        activeRenderAutoLayout = null;
        activeRenderHasKnownLayout = false;
        activeRenderRequiredGroupsMask = 0;
        activeRenderExpectsGroup0 = false;
        activeRenderExpectedBgls = null;
        group0BoundForRender = false;
        hasLastRenderGroup0 = false;
        activeRenderPending = false;
        overLimitRenderGroup0 = false;
        overLimitComputeGroup0 = false;
        hadExplicitSetComputePipeline = true;
        activeComputePipelineId = cmd.pipelineId;
        activeComputePending = this.isAsyncPipelinePending(cmd.pipelineId, true);
        if (activeComputePending) {
          activeComputePipelineValid = false;
          activeComputeAutoLayout = null;
          activeComputeHasKnownLayout = false;
          activeComputeRequiredGroupsMask = 0;
          activeComputeExpectedBgls = null;
          group0BoundForCompute = false;
          continue;
        }
        activeComputePipelineValid = Boolean(
          this.processor.computePipelines && this.processor.computePipelines.has(cmd.pipelineId)
        );
        if (!activeComputePipelineValid) {
          activeComputeAutoLayout = null;
          activeComputeHasKnownLayout = false;
          activeComputeRequiredGroupsMask = 0;
          activeComputeExpectedBgls = null;
          group0BoundForCompute = false;
          this._recordTelemetryWarningOnce(
            `missing-compute-pipeline:${cmd.pipelineId}`,
            `compute pipeline ${cmd.pipelineId} unavailable; subsequent dispatches will be skipped`
          );
          continue;
        }
        const cMeta = this.computePipelineMeta.get(cmd.pipelineId) || null;
        activeComputeAutoLayout = cMeta && cMeta.autoLayoutRemap ? cMeta : null;
        if (activeComputeAutoLayout) {
          activeComputeHasKnownLayout = true;
          activeComputeRequiredGroupsMask = 0;
          activeComputeExpectedBgls = null;
        } else {
          const cLayoutMeta =
            cMeta && cMeta.layoutId ? this.pipelineLayoutMeta.get(cMeta.layoutId) || null : null;
          activeComputeHasKnownLayout = Boolean(cLayoutMeta);
          activeComputeRequiredGroupsMask = cLayoutMeta ? cLayoutMeta.requiredGroupsMask || 0 : 0;
          activeComputeExpectedBgls =
            cLayoutMeta && Array.isArray(cLayoutMeta.groupBglIds) ? cLayoutMeta.groupBglIds : null;
          // #1941 ExecuteIndirect parity: switching compute pipelines (e.g. indirect_constants ->
          // indirect_clamp -> user compute) invalidates any previously bound group whose BGL differs
          // from the new pipeline's expected group BGL so stale groups never mask unbound slots.
          if (activeComputeExpectedBgls) {
            for (let g = 0; g < 8; g += 1) {
              const gBit = 1 << g;
              if ((failedComputeGroupsMask & gBit) !== 0) {
                boundComputeGroupsMask &= ~gBit;
                invalidComputeGroupsMask |= gBit;
                continue;
              }
              const boundBgl = boundComputeGroupBglIds[g];
              if (boundBgl < 0) continue;
              const expectedBgl = g < activeComputeExpectedBgls.length ? activeComputeExpectedBgls[g] || 0 : 0;
              if (expectedBgl > 0 && boundBgl > 0 && boundBgl !== expectedBgl) {
                boundComputeGroupsMask &= ~gBit;
                invalidComputeGroupsMask |= gBit;
              } else {
                boundComputeGroupsMask |= gBit;
                invalidComputeGroupsMask &= ~gBit;
              }
            }
          } else {
            invalidComputeGroupsMask = failedComputeGroupsMask;
            for (let g = 0; g < 8; g += 1) {
              const gBit = 1 << g;
              if ((failedComputeGroupsMask & gBit) === 0 && boundComputeGroupBglIds[g] >= 0) {
                boundComputeGroupsMask |= gBit;
              }
            }
          }
        }
        group0BoundForCompute = false;
        if (scratchOut !== null) scratchOut.push(cmd);
        else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      const isSetBgV1 = cmd.type === 'setBindGroup';
      if (isSetBgV1) {
        this._flushHasV1BindGroup = true;
      }
      const isSetBgV2 = Boolean(cmd._rsSetBindGroup || passOpKind === 'setBindGroup2');
      if (isSetBgV1 || isSetBgV2) {
        let groupIndex;
        let bindGroupId;
        let bindGroupDesc;
        let dynamicOffsets;
        if (cmd instanceof SetBindGroup2Command) {
          groupIndex = cmd.groupIndex;
          bindGroupId = cmd.bindGroupId;
          bindGroupDesc = cmd.bindGroupDesc || this._resolveBindGroupDescriptor(bindGroupId);
          // W373: SetBindGroup2Command.offsets comes directly from _setBindGroup (already normalized uint32 array or EMPTY_DYNAMIC_OFFSETS).
          dynamicOffsets = cmd.offsets;
        } else if (cmd._rsSetBindGroup) {
          groupIndex = cmd._rsSetBindGroup.groupIndex;
          bindGroupId = cmd._rsSetBindGroup.bindGroupId;
          bindGroupDesc =
            cmd._rsSetBindGroup.bindGroupDesc || this._resolveBindGroupDescriptor(bindGroupId);
          const rawOff = cmd._rsSetBindGroup.offsets || cmd._rsSetBindGroup.dynamicOffsets;
          dynamicOffsets = rawOff === EMPTY_DYNAMIC_OFFSETS ? EMPTY_DYNAMIC_OFFSETS : normalizeDynamicOffsets(rawOff);
        } else if (isSetBgV1) {
          groupIndex = cmd.groupIndex;
          bindGroupId = cmd.bindGroupId;
          bindGroupDesc = this._resolveBindGroupDescriptor(bindGroupId);
          dynamicOffsets = normalizeDynamicOffsets(cmd.dynamicOffsets || cmd.offsets);
        } else {
          groupIndex = cmd._wgpuMeta.groupIndex;
          bindGroupId = cmd._wgpuMeta.bindGroupId;
          bindGroupDesc = this._resolveBindGroupDescriptor(bindGroupId);
          dynamicOffsets = normalizeDynamicOffsets(
            cmd._wgpuMeta.dynamicOffsets || cmd._wgpuMeta.offsets
          );
        }

        const bgBit = groupIndex >= 0 && groupIndex < 31 ? 1 << groupIndex : 0;
        const bgLayoutId =
          bindGroupDesc && typeof bindGroupDesc.layoutId === 'number' ? bindGroupDesc.layoutId : 0;
        if (bgBit !== 0) {
          if (activePassMode === 'compute') {
            failedComputeGroupsMask &= ~bgBit;
            if (groupIndex >= 0 && groupIndex < 8) {
              boundComputeGroupBglIds[groupIndex] = bgLayoutId;
            }
            const expectedBgl =
              !activeComputeAutoLayout &&
              activeComputeExpectedBgls &&
              groupIndex >= 0 &&
              groupIndex < activeComputeExpectedBgls.length
                ? activeComputeExpectedBgls[groupIndex] || 0
                : 0;
            if (expectedBgl > 0 && bgLayoutId > 0 && bgLayoutId !== expectedBgl) {
              boundComputeGroupsMask &= ~bgBit;
              invalidComputeGroupsMask |= bgBit;
            } else {
              boundComputeGroupsMask |= bgBit;
              invalidComputeGroupsMask &= ~bgBit;
            }
          } else if (activePassMode === 'render') {
            failedRenderGroupsMask &= ~bgBit;
            if (groupIndex >= 0 && groupIndex < 8) {
              boundRenderGroupBglIds[groupIndex] = bgLayoutId;
            }
            const expectedBgl =
              !activeRenderAutoLayout &&
              activeRenderExpectedBgls &&
              groupIndex >= 0 &&
              groupIndex < activeRenderExpectedBgls.length
                ? activeRenderExpectedBgls[groupIndex] || 0
                : 0;
            if (expectedBgl > 0 && bgLayoutId > 0 && bgLayoutId !== expectedBgl) {
              boundRenderGroupsMask &= ~bgBit;
              invalidRenderGroupsMask |= bgBit;
            } else {
              boundRenderGroupsMask |= bgBit;
              invalidRenderGroupsMask &= ~bgBit;
            }
          } else {
            // Note: SetBindGroup2Command.run() is a no-op when ctl.pass is null, whereas v1
            // setBindGroup caches state on the processor. Only mark v1 binds outside an active pass.
            if (isSetBgV1) {
              boundComputeGroupsMask |= bgBit;
              invalidComputeGroupsMask &= ~bgBit;
              failedComputeGroupsMask &= ~bgBit;
              boundRenderGroupsMask |= bgBit;
              invalidRenderGroupsMask &= ~bgBit;
              failedRenderGroupsMask &= ~bgBit;
              if (groupIndex >= 0 && groupIndex < 8) {
                boundComputeGroupBglIds[groupIndex] = bgLayoutId;
                boundRenderGroupBglIds[groupIndex] = bgLayoutId;
              }
            }
          }
        }

        // #1977 parity: if a compute pipeline fell back to layout:'auto', an explicit-layout
        // RT arena bind group at group 3 is incompatible with its implicit layout; drop safely.
        if (
          activePassMode === 'compute' &&
          activeComputePipelineValid &&
          activeComputeAutoLayout &&
          groupIndex === RT_ARENA_GROUP_INDEX &&
          bindGroupDesc &&
          bindGroupDesc.hasRtArenaBindings
        ) {
          this._recordTelemetryWarningOnce(
            `skip-rt-group3-auto:${activeComputePipelineId || 0}`,
            `skipped explicit RT arena group 3 bind on layout:'auto' compute pipeline ${activeComputePipelineId || 0}`
          );
          continue;
        }

        if (groupIndex === 0) {
          if (activePassMode === 'compute') {
            lastComputeGroup0.bindGroupId = bindGroupId;
            lastComputeGroup0.bindGroupDesc = bindGroupDesc;
            lastComputeGroup0.dynamicOffsets = dynamicOffsets;
            hasLastComputeGroup0 = true;
            if (activeComputePipelineValid && activeComputeAutoLayout) {
              const pipeline = this.processor.computePipelines.get(activeComputePipelineId);
              const res = this._getOrCreateRemappedBindGroup(
                true,
                activeComputePipelineId,
                pipeline,
                activeComputeAutoLayout.wgslBindings,
                bindGroupId,
                bindGroupDesc,
                dynamicOffsets,
                this._scratchRemapResult
              );
              group0BoundForCompute = true;
              if (res.status === 'ok') {
                overLimitComputeGroup0 = false;
                const repl = this._acquireRemappedSetBindGroupCommand(res.bindGroup, bindGroupId);
                if (scratchOut !== null) scratchOut.push(repl);
                else {
                  cmds[writeIdx] = repl;
                  writeIdx += 1;
                }
                continue;
              }
              if (res.status === 'over_limit') {
                overLimitComputeGroup0 = true;
                boundComputeGroupsMask &= ~1;
                invalidComputeGroupsMask |= 1;
                failedComputeGroupsMask |= 1;
                boundComputeGroupBglIds[0] = -1;
                continue;
              }
              if (res.status === 'empty') {
                overLimitComputeGroup0 = false;
                continue;
              }
            }
          } else if (activePassMode === 'render') {
            lastRenderGroup0.bindGroupId = bindGroupId;
            lastRenderGroup0.bindGroupDesc = bindGroupDesc;
            lastRenderGroup0.dynamicOffsets = dynamicOffsets;
            hasLastRenderGroup0 = true;
            if (activeRenderAutoLayout) {
              const pipeline = this.processor.pipelines.get(activeRenderPipelineId);
              const res = this._getOrCreateRemappedBindGroup(
                false,
                activeRenderPipelineId,
                pipeline,
                activeRenderAutoLayout.wgslBindings,
                bindGroupId,
                bindGroupDesc,
                dynamicOffsets,
                this._scratchRemapResult
              );
              group0BoundForRender = true;
              if (res.status === 'ok') {
                overLimitRenderGroup0 = false;
                const repl = this._acquireRemappedSetBindGroupCommand(res.bindGroup, bindGroupId);
                if (scratchOut !== null) scratchOut.push(repl);
                else {
                  cmds[writeIdx] = repl;
                  writeIdx += 1;
                }
                continue;
              }
              if (res.status === 'over_limit') {
                overLimitRenderGroup0 = true;
                boundRenderGroupsMask &= ~1;
                invalidRenderGroupsMask |= 1;
                failedRenderGroupsMask |= 1;
                boundRenderGroupBglIds[0] = -1;
                continue;
              }
              if (res.status === 'empty') {
                overLimitRenderGroup0 = false;
                const noop = this._acquireNoopRenderGroup0Command(bindGroupId);
                if (scratchOut !== null) scratchOut.push(noop);
                else {
                  cmds[writeIdx] = noop;
                  writeIdx += 1;
                }
                continue;
              }
            }
          } else {
            lastRenderGroup0.bindGroupId = bindGroupId;
            lastRenderGroup0.bindGroupDesc = bindGroupDesc;
            lastRenderGroup0.dynamicOffsets = dynamicOffsets;
            hasLastRenderGroup0 = true;
            lastComputeGroup0.bindGroupId = bindGroupId;
            lastComputeGroup0.bindGroupDesc = bindGroupDesc;
            lastComputeGroup0.dynamicOffsets = dynamicOffsets;
            hasLastComputeGroup0 = true;
          }
        }
        // #2331 parity: an over-limit explicit bind group (cmd.bindGroup === null) only serves
        // auto-layout remapping above; never emit a null setBindGroup to an explicit pipeline.
        if (cmd instanceof SetBindGroup2Command && !cmd.bindGroup) {
          if (bgBit !== 0) {
            if (activePassMode === 'compute') {
              boundComputeGroupsMask &= ~bgBit;
              invalidComputeGroupsMask |= bgBit;
              failedComputeGroupsMask |= bgBit;
              if (groupIndex >= 0 && groupIndex < 8) boundComputeGroupBglIds[groupIndex] = -1;
            } else if (activePassMode === 'render') {
              boundRenderGroupsMask &= ~bgBit;
              invalidRenderGroupsMask |= bgBit;
              failedRenderGroupsMask |= bgBit;
              if (groupIndex >= 0 && groupIndex < 8) boundRenderGroupBglIds[groupIndex] = -1;
            }
          }
          continue;
        }
        if (scratchOut !== null) scratchOut.push(cmd);
        else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (
        cmd.type === 'draw' ||
        cmd.type === 'drawIndexed' ||
        cmd.type === 'drawIndirect' ||
        cmd.type === 'drawIndexedIndirect'
      ) {
        if (activePassMode === 'compute') {
          boundComputeGroupsMask = 0;
          invalidComputeGroupsMask = 0;
          failedComputeGroupsMask = 0;
          boundComputeGroupBglIds.fill(-1);
          activeComputeExpectedBgls = null;
        }
        activePassMode = 'render';
        activeComputePipelineId = null;
        activeComputePipelineValid = false;
        activeComputeAutoLayout = null;
        activeComputeRequiredGroupsMask = 0;
        activeComputeExpectedBgls = null;
        hadExplicitSetComputePipeline = false;
        group0BoundForCompute = false;
        hasLastComputeGroup0 = false;
        activeComputePending = false;
        if (activeRenderPending) {
          this.telemetry.pendingAsyncPipelineSkips += 1;
          if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
          if (visualProbeEnabled) {
            const skipMarker = { type: 'visualProbePendingSkip', pipelineId: activeRenderPipelineId };
            if (scratchOut !== null) scratchOut.push(skipMarker);
            else {
              cmds[writeIdx] = skipMarker;
              writeIdx += 1;
            }
          }
          continue;
        }
        if (
          cmd.type === 'drawIndexed' &&
          !hasIndexBufferInPass &&
          (this._everSawSetIndexBuffer || deviceHasStrictValidation)
        ) {
          this.telemetry.skippedUnboundPassOps += 1;
          if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
          this._recordTelemetryWarningOnce(
            `skip-draw:drawIndexed:no-index-buffer:${activeRenderPipelineId || 0}`,
            `skipped drawIndexed on pipeline ${activeRenderPipelineId || 0}: no valid index buffer bound in pass`
          );
          continue;
        }
        if (cmd.type === 'drawIndirect' || cmd.type === 'drawIndexedIndirect') {
          const indirectBuf = this.processor.buffers ? this.processor.buffers.get(cmd.bufferId) : null;
          const indirectMeta =
            this.processor._bufferMeta && typeof this.processor._bufferMeta.get === 'function'
              ? this.processor._bufferMeta.get(cmd.bufferId)
              : null;
          const indirectCheck = validateIndirectCommand(
            cmd.type,
            indirectBuf,
            cmd.offset,
            indirectMeta,
            this._scratch.indirectCheck
          );
          if (!indirectCheck.valid) {
            this.telemetry.skippedInvalidIndirectOps += 1;
            if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            this._recordTelemetryWarningOnce(
              `skip-indirect:${cmd.type}:${indirectCheck.reason}:${cmd.bufferId}`,
              `skipped ${cmd.type} on buffer ${cmd.bufferId} offset ${cmd.offset}: ${indirectCheck.reason}`
            );
            continue;
          }
          if (cmd.type === 'drawIndexedIndirect' && !hasIndexBufferInPass) {
            this.telemetry.skippedInvalidIndirectOps += 1;
            if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            this._recordTelemetryWarningOnce(
              `skip-indirect:drawIndexedIndirect:no-index-buffer:${activeRenderPipelineId || 0}`,
              `skipped drawIndexedIndirect on pipeline ${activeRenderPipelineId || 0}: no valid index buffer bound in pass`
            );
            continue;
          }
        }
        let injectedRenderCmd = null;
        if (activeRenderAutoLayout && overLimitRenderGroup0) {
          this.telemetry.skippedUnboundPassOps += 1;
          if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
          continue;
        }
        if (activeRenderAutoLayout && !group0BoundForRender) {
          const pipeline = this.processor.pipelines.get(activeRenderPipelineId);
          const srcBgId = hasLastRenderGroup0 ? lastRenderGroup0.bindGroupId : 0;
          const srcBgDesc = hasLastRenderGroup0 ? lastRenderGroup0.bindGroupDesc : null;
          const srcDynOff = hasLastRenderGroup0 ? lastRenderGroup0.dynamicOffsets : EMPTY_DYNAMIC_OFFSETS;
          const res = this._getOrCreateRemappedBindGroup(
            false,
            activeRenderPipelineId,
            pipeline,
            activeRenderAutoLayout.wgslBindings,
            srcBgId,
            srcBgDesc,
            srcDynOff,
            this._scratchRemapResult
          );
          group0BoundForRender = true;
          if (res.status === 'ok') {
            overLimitRenderGroup0 = false;
            injectedRenderCmd = this._acquireRemappedSetBindGroupCommand(res.bindGroup, srcBgId);
          } else if (res.status === 'over_limit') {
            overLimitRenderGroup0 = true;
            this.telemetry.skippedUnboundPassOps += 1;
            if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            continue;
          } else if (res.status === 'empty') {
            overLimitRenderGroup0 = false;
            injectedRenderCmd = this._acquireNoopRenderGroup0Command(srcBgId);
          }
        } else if (!activeRenderAutoLayout) {
          let badMask = 0;
          if (activeRenderHasKnownLayout) {
            const missingMask = activeRenderRequiredGroupsMask & ~boundRenderGroupsMask;
            const invalidMask = activeRenderRequiredGroupsMask & invalidRenderGroupsMask;
            // Pure unbound @group(0)-only when pipeMeta.expectsGroup0 is set is already guarded
            // in WgpuPassDispatch._executePresentRenderDraw with W83 diagnostic telemetry
            // (_unboundBindGroupCount / deduplicated gpu-validation-error). All BGL mismatches,
            // failed bind groups, and unbound @group(1..3) slots are skipped here before Dawn.
            const deferredGroup0Only =
              activeRenderExpectsGroup0 && invalidMask === 0 && missingMask === 1;
            badMask = deferredGroup0Only ? 0 : missingMask | invalidMask;
          } else {
            badMask = invalidRenderGroupsMask;
          }
          if (badMask !== 0) {
            this.telemetry.skippedUnboundPassOps += 1;
            if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            this._recordTelemetryWarningOnce(
              `skip-draw-unbound:${activeRenderPipelineId || 0}:${badMask}`,
              `skipped render draw on pipeline ${activeRenderPipelineId || 0}: required bind group mask 0x${badMask.toString(16)} failed to create, is mismatched, or is unbound`
            );
            continue;
          }
        }
        if (activeRenderPipelineId && hasLastRenderGroup0 && lastRenderGroup0.bindGroupDesc && sampleTypeHintsMod && typeof sampleTypeHintsMod.noteActivePipelineNonInteger === 'function') {
          const nonIntList = !activeRenderAutoLayout ? (lastRenderGroup0.bindGroupDesc.sampleTypeNonIntegers || lastRenderGroup0.bindGroupDesc.sampleTypeReverseMismatches) : lastRenderGroup0.bindGroupDesc.sampleTypeReverseMismatches;
          if (nonIntList) sampleTypeHintsMod.noteActivePipelineNonInteger(this, false, activeRenderPipelineId, 0, nonIntList);
        }
        if (injectedRenderCmd !== null) {
          if (scratchOut !== null) {
            scratchOut.push(injectedRenderCmd, cmd);
          } else if (writeIdx < i) {
            cmds[writeIdx] = injectedRenderCmd;
            cmds[writeIdx + 1] = cmd;
            writeIdx += 2;
          } else {
            scratchOut = this._scratchFilteredCmds;
            scratchOut.length = writeIdx;
            for (let k = 0; k < writeIdx; k += 1) scratchOut[k] = cmds[k];
            scratchOut.push(injectedRenderCmd, cmd);
          }
        } else if (scratchOut !== null) {
          scratchOut.push(cmd);
        } else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (cmd.type === 'dispatchCompute' || cmd.type === 'dispatchIndirect') {
        if (activeComputePending) {
          this.telemetry.pendingAsyncPipelineSkips += 1;
          continue;
        }
        if (hadExplicitSetComputePipeline && !activeComputePipelineValid) {
          this.telemetry.skippedComputeDispatchCount += 1;
          this._recordTelemetryWarningOnce(
            `skip-dispatch-no-pipeline:${activeComputePipelineId}`,
            `skipped compute dispatch: compute pipeline ${activeComputePipelineId} is unavailable`
          );
          continue;
        }
        if (cmd.type === 'dispatchIndirect') {
          const indirectBuf = this.processor.buffers ? this.processor.buffers.get(cmd.bufferId) : null;
          const indirectMeta =
            this.processor._bufferMeta && typeof this.processor._bufferMeta.get === 'function'
              ? this.processor._bufferMeta.get(cmd.bufferId)
              : null;
          const indirectCheck = validateIndirectCommand(
            'dispatchIndirect',
            indirectBuf,
            cmd.offset,
            indirectMeta,
            this._scratch.indirectCheck
          );
          if (!indirectCheck.valid) {
            this.telemetry.skippedInvalidIndirectOps += 1;
            this.telemetry.skippedComputeDispatchCount += 1;
            this._recordTelemetryWarningOnce(
              `skip-indirect:dispatchIndirect:${indirectCheck.reason}:${cmd.bufferId}`,
              `skipped dispatchIndirect on buffer ${cmd.bufferId} offset ${cmd.offset}: ${indirectCheck.reason}`
            );
            continue;
          }
        }
        if (cmd.type === 'dispatchCompute') {
          const rawX = cmd.workgroupX;
          const rawY = cmd.workgroupY;
          const rawZ = cmd.workgroupZ;
          const check = validateComputeDispatch(rawX, rawY, rawZ, this.device, this._scratch.computeDispatch);
          if (check.skip) {
            this.telemetry.skippedComputeDispatchCount += 1;
            this._recordTelemetryWarningOnce(
              `skip-dispatch-zero:${rawX}x${rawY}x${rawZ}`,
              `skipped compute dispatch with zero or invalid workgroups (${rawX}x${rawY}x${rawZ})`
            );
            continue;
          }
          if (check.clamped) {
            cmd.workgroupX = check.x;
            cmd.workgroupY = check.y;
            cmd.workgroupZ = check.z;
            this.telemetry.clampedComputeDispatchCount += 1;
            this._recordTelemetryWarningOnce(
              `clamp-dispatch:${rawX}x${rawY}x${rawZ}:${check.maxWorkgroupsPerDimension}`,
              `clamped compute dispatch from ${rawX}x${rawY}x${rawZ} to ${check.x}x${check.y}x${check.z} (limit=${check.maxWorkgroupsPerDimension})`
            );
          }
        }
        let injectedComputeCmd = null;
        if (activeComputeAutoLayout && overLimitComputeGroup0) {
          this.telemetry.skippedUnboundPassOps += 1;
          this.telemetry.skippedComputeDispatchCount += 1;
          continue;
        }
        if (activeComputeAutoLayout && !group0BoundForCompute) {
          const pipeline = this.processor.computePipelines.get(activeComputePipelineId);
          const srcBgId = hasLastComputeGroup0 ? lastComputeGroup0.bindGroupId : 0;
          const srcBgDesc = hasLastComputeGroup0 ? lastComputeGroup0.bindGroupDesc : null;
          const srcDynOff = hasLastComputeGroup0 ? lastComputeGroup0.dynamicOffsets : EMPTY_DYNAMIC_OFFSETS;
          const res = this._getOrCreateRemappedBindGroup(
            true,
            activeComputePipelineId,
            pipeline,
            activeComputeAutoLayout.wgslBindings,
            srcBgId,
            srcBgDesc,
            srcDynOff,
            this._scratchRemapResult
          );
          group0BoundForCompute = true;
          if (res.status === 'ok') {
            overLimitComputeGroup0 = false;
            injectedComputeCmd = this._acquireRemappedSetBindGroupCommand(res.bindGroup, srcBgId);
          } else if (res.status === 'over_limit') {
            overLimitComputeGroup0 = true;
            this.telemetry.skippedUnboundPassOps += 1;
            this.telemetry.skippedComputeDispatchCount += 1;
            continue;
          }
        } else if (
          !activeComputeAutoLayout &&
          (activeComputeHasKnownLayout
            ? (activeComputeRequiredGroupsMask & (~boundComputeGroupsMask | invalidComputeGroupsMask)) !== 0
            : invalidComputeGroupsMask !== 0)
        ) {
          const missingMask = activeComputeHasKnownLayout
            ? activeComputeRequiredGroupsMask & (~boundComputeGroupsMask | invalidComputeGroupsMask)
            : invalidComputeGroupsMask;
          this.telemetry.skippedUnboundPassOps += 1;
          this.telemetry.skippedComputeDispatchCount += 1;
          this._recordTelemetryWarningOnce(
            `skip-dispatch-unbound:${activeComputePipelineId || 0}:${missingMask}`,
            `skipped compute dispatch on pipeline ${activeComputePipelineId || 0}: required bind group mask 0x${missingMask.toString(16)} is unbound or mismatched`
          );
          continue;
        }
        this.telemetry.computeDispatchCount += 1;
        if (
          this.processor &&
          this.processor._diagnosticsTracker &&
          activeComputePipelineId
        ) {
          this.processor._diagnosticsTracker.recordComputeDispatch(activeComputePipelineId, false);
        }
        if (activeComputePipelineId && hasLastComputeGroup0 && lastComputeGroup0.bindGroupDesc && sampleTypeHintsMod && typeof sampleTypeHintsMod.noteActivePipelineNonInteger === 'function') {
          const nonIntList = !activeComputeAutoLayout ? (lastComputeGroup0.bindGroupDesc.sampleTypeNonIntegers || lastComputeGroup0.bindGroupDesc.sampleTypeReverseMismatches) : lastComputeGroup0.bindGroupDesc.sampleTypeReverseMismatches;
          if (nonIntList) sampleTypeHintsMod.noteActivePipelineNonInteger(this, true, activeComputePipelineId, 0, nonIntList);
        }
        if (injectedComputeCmd !== null) {
          if (scratchOut !== null) {
            scratchOut.push(injectedComputeCmd, cmd);
          } else if (writeIdx < i) {
            cmds[writeIdx] = injectedComputeCmd;
            cmds[writeIdx + 1] = cmd;
            writeIdx += 2;
          } else {
            scratchOut = this._scratchFilteredCmds;
            scratchOut.length = writeIdx;
            for (let k = 0; k < writeIdx; k += 1) scratchOut[k] = cmds[k];
            scratchOut.push(injectedComputeCmd, cmd);
          }
        } else if (scratchOut !== null) {
          scratchOut.push(cmd);
        } else {
          if (writeIdx !== i) cmds[writeIdx] = cmd;
          writeIdx += 1;
        }
        continue;
      }

      if (scratchOut !== null) scratchOut.push(cmd);
      else {
        if (writeIdx !== i) cmds[writeIdx] = cmd;
        writeIdx += 1;
      }
    }

    if (scratchOut !== null) {
      const outLen = scratchOut.length;
      cmds.length = outLen;
      for (let k = 0; k < outLen; k += 1) {
        cmds[k] = scratchOut[k];
        scratchOut[k] = undefined;
      }
      scratchOut.length = 0;
    } else if (writeIdx !== cmdCount) {
      cmds.length = writeIdx;
    }
    lastRenderGroup0.bindGroupId = 0;
    lastRenderGroup0.bindGroupDesc = null;
    lastRenderGroup0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    lastComputeGroup0.bindGroupId = 0;
    lastComputeGroup0.bindGroupDesc = null;
    lastComputeGroup0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    this._scratchRemapResult.status = 'empty';
    this._scratchRemapResult.bindGroup = null;
  }

  // ---- Textures and views ----

  _createTexture2(view, offset, payloadBytes) {
    const decoded = decodeCreateTexture2(view, offset, payloadBytes, this._scratch.createTexture2);
    if (decoded.error) {
      this._packetError = decoded.error;
      return false;
    }
    const sanitized = sanitizeTextureDescriptor(
      decoded.descriptor,
      this.device,
      this._textureFormatsOptions
    );
    // Always include GPUTextureUsage.COPY_SRC (0x01) on STORAGE_BINDING (0x08) or
    // RENDER_ATTACHMENT (0x10) textures so PassAliasResolver can scratch-copy aliased
    // TextureBinding|Storage(write-only) textures cleanly without hitting unfixableTexCopySrc.
    if (
      sanitized.descriptor &&
      typeof sanitized.descriptor.usage === 'number' &&
      (sanitized.descriptor.usage & (0x08 | 0x10)) !== 0 &&
      (sanitized.descriptor.usage & 0x01) === 0
    ) {
      sanitized.descriptor.usage = (sanitized.descriptor.usage | 0x01) >>> 0;
    }
    for (let i = 0; i < sanitized.warnings.length; i += 1) {
      const w = sanitized.warnings[i];
      this._recordTelemetryWarningOnce(w.key, w.message);
    }
    if (sanitized.bcFallback) {
      this.telemetry.bcFormatFallbacks += 1;
    }
    if (sanitized.strippedUsages.length > 0) {
      this.telemetry.usageStrips += sanitized.strippedUsages.length;
    }

    const id = decoded.id;
    const prevTexture = this.processor && this.processor.textures ? this.processor.textures.get(id) : null;
    if (prevTexture) {
      this._textureViewWeakCache.delete(prevTexture);
    }
    const prevOwner = this._textureViewOwners.get(id);
    if (prevOwner) {
      this._textureViewWeakCache.delete(prevOwner);
    }
    if (typeof this.processor._destroyTextureIfPresent === 'function') {
      this.processor._destroyTextureIfPresent(id);
    }
    this._invalidatePresentXCacheForResource(id);
    this._bumpTextureGeneration(id);
    this._textureViewOwners.delete(id);
    this.textureViews.delete(id);
    this.textureMeta.delete(id);

    let texture;
    try {
      texture = this.device.createTexture(sanitized.descriptor);
    } catch (err) {
      this._packetError = `CreateTexture2 ${id}: ${String(err && err.message ? err.message : err)}`;
      return false;
    }
    this.processor.textures.set(id, texture);
    this._textureViewOwners.set(id, texture);
    let defaultView = null;
    if (texture && typeof texture.createView === 'function') {
      try {
        defaultView = texture.createView();
      } catch (_) {
        defaultView = null;
      }
      if (defaultView && typeof defaultView === 'object') {
        attachTextureViewOwner(defaultView, texture);
        if (sanitized.descriptor && typeof sanitized.descriptor.format === 'string') {
          _effectiveViewFormatByView.set(defaultView, sanitized.descriptor.format);
        }
      }
      if (defaultView && this.processor.textureViews) {
        this.processor.textureViews.set(id, defaultView);
      }
    }
    if (this.processor.resourceRegistry && typeof this.processor.resourceRegistry.register === 'function') {
      this.processor.resourceRegistry.register('texture', id, texture, {
        byteSize: 0,
        label: `texture:${id}`,
      });
      if (defaultView) {
        this.processor.resourceRegistry.register('textureView', id, defaultView, {
          byteSize: 0,
          label: `textureView:${id}`,
        });
      }
    }
    this.textureMeta.set(id, {
      id,
      requestedFormat: sanitized.originalFormat,
      format: sanitized.effectiveFormat,
      bcFallback: sanitized.bcFallback,
      formatFallback: sanitized.formatFallback,
      usage: sanitized.descriptor.usage,
      dimension: sanitized.descriptor.dimension,
      mipLevelCount: sanitized.descriptor.mipLevelCount,
      sampleCount: sanitized.descriptor.sampleCount,
      width: sanitized.descriptor.size.width,
      height: sanitized.descriptor.size.height,
      depthOrArrayLayers: sanitized.descriptor.size.depthOrArrayLayers,
      viewFormats: sanitized.descriptor.viewFormats || null,
    });
    if (this._v2BindGroupDedupCache) {
      this._v2BindGroupDedupCache.invalidateResource(id);
    }
    this.telemetry.texture2Count += 1;
    return true;
  }

  _clearTexture(view, offset, payloadBytes) {
    const decoded = decodeClearTexturePacket(view, offset, payloadBytes, this._scratch.clearTexture);
    if (!decoded) {
      this._packetError = `ClearTexture: payload ${payloadBytes} < ${CLEAR_TEXTURE_PAYLOAD_BYTES} bytes`;
      return false;
    }
    const textureId = decoded.textureId;
    const meta = this.textureMeta.get(textureId) || null;
    if (this.processor && typeof this.processor._clearTextureById === 'function') {
      const result = this.processor._clearTextureById(textureId, meta);
      if (result.status === 'cleared') {
        this.telemetry.textureClears += 1;
        return true;
      }
      if (result.status === 'missing') {
        this.telemetry.textureClearsMissing += 1;
        return true;
      }
      this._packetError = result.error || `ClearTexture ${textureId}: invalid texture`;
      return false;
    }
    this.telemetry.textureClearsMissing += 1;
    return true;
  }

  _copyTexture(view, offset, payloadBytes) {
    const decoded = decodeCopyTexturePacket(view, offset, payloadBytes, this._scratch.copyTexture);
    if (!decoded) {
      this._packetError = `CopyTexture: payload ${payloadBytes} < ${COPY_TEXTURE_PAYLOAD_BYTES} bytes`;
      return false;
    }
    if (this.processor && typeof this.processor._copyTextureFromView === 'function') {
      const result = this.processor._copyTextureFromView(view, offset, this.textureMeta);
      if (result.status === 'copied') {
        this.telemetry.textureCopies += 1;
        return true;
      }
      if (result.status === 'noop') {
        return true;
      }
      if (result.status === 'missing') {
        this.telemetry.textureCopiesMissing += 1;
      }
      this._packetError = result.error || 'CopyTexture: invalid copy parameters';
      return false;
    }
    this.telemetry.textureCopiesMissing += 1;
    this._packetError = 'CopyTexture: processor does not support CopyTexture';
    return false;
  }

  _resolveTextureMetaFull(textureId, out = null) {
    const meta = this.textureMeta.get(textureId) || null;
    const texture =
      this.processor && this.processor.textures ? this.processor.textures.get(textureId) || null : null;
    const desc = texture && texture.desc ? texture.desc : null;
    const width =
      (texture && typeof texture.width === 'number' && texture.width > 0 ? texture.width : null) ||
      (meta && typeof meta.width === 'number' && meta.width > 0 ? meta.width : null);
    const height =
      (texture && typeof texture.height === 'number' && texture.height > 0 ? texture.height : null) ||
      (meta && typeof meta.height === 'number' && meta.height > 0 ? meta.height : null);
    const depthOrArrayLayers =
      (texture && typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
        ? texture.depthOrArrayLayers
        : null) ||
      (meta && typeof meta.depthOrArrayLayers === 'number' && meta.depthOrArrayLayers > 0
        ? meta.depthOrArrayLayers
        : 1);
    const mipLevelCount =
      (texture && typeof texture.mipLevelCount === 'number' && texture.mipLevelCount >= 1
        ? texture.mipLevelCount
        : null) ||
      (meta && typeof meta.mipLevelCount === 'number' && meta.mipLevelCount >= 1
        ? meta.mipLevelCount
        : null);
    const sampleCount =
      (texture && typeof texture.sampleCount === 'number' && texture.sampleCount >= 1
        ? texture.sampleCount
        : null) ||
      (meta && typeof meta.sampleCount === 'number' && meta.sampleCount >= 1
        ? meta.sampleCount
        : null) ||
      (desc && typeof desc.sampleCount === 'number' && desc.sampleCount >= 1
        ? desc.sampleCount
        : null);
    const format =
      (meta && typeof meta.format === 'string' ? meta.format : null) ||
      (texture && typeof texture.format === 'string' ? texture.format : null) ||
      (desc && typeof desc.format === 'string' ? desc.format : null);
    const usage =
      meta && typeof meta.usage === 'number'
        ? meta.usage
        : texture && typeof texture.usage === 'number'
          ? texture.usage
          : desc && typeof desc.usage === 'number'
            ? desc.usage
            : null;
    const dimension =
      (texture && typeof texture.dimension === 'string' ? texture.dimension : null) ||
      (meta && typeof meta.dimension === 'string' ? meta.dimension : null) ||
      (desc && typeof desc.dimension === 'string' ? desc.dimension : null);
    if (out) {
      out.texture = texture;
      out.meta = meta;
      out.width = width;
      out.height = height;
      out.depthOrArrayLayers = depthOrArrayLayers;
      out.mipLevelCount = mipLevelCount;
      out.sampleCount = sampleCount;
      out.format = format;
      out.usage = usage;
      out.dimension = dimension;
      return out;
    }
    return {
      texture,
      meta,
      width,
      height,
      depthOrArrayLayers,
      mipLevelCount,
      sampleCount,
      format,
      usage,
      dimension,
    };
  }

  _resolveTextureFormat(textureId, viewDesc) {
    if (viewDesc && typeof viewDesc.format === 'string' && viewDesc.format !== 'undefined') {
      const meta = this.textureMeta.get(textureId);
      if (meta && meta.bcFallback && isBcCompressedFormat(viewDesc.format)) {
        return meta.format;
      }
      if (
        meta &&
        meta.formatFallback &&
        viewDesc.format === 'depth32float-stencil8' &&
        meta.format === 'depth24plus-stencil8'
      ) {
        return meta.format;
      }
      return viewDesc.format;
    }
    const meta = this.textureMeta.get(textureId);
    if (meta && meta.format) return meta.format;
    const texture = this.processor.textures.get(textureId);
    if (!texture) return null;
    if (typeof texture.format === 'string') return texture.format;
    if (texture.desc && typeof texture.desc.format === 'string') return texture.desc.format;
    return null;
  }

  _resolveActualTextureDimension(texture, meta) {
    if (texture && typeof texture.dimension === 'string') return texture.dimension;
    if (texture && texture.desc && typeof texture.desc.dimension === 'string') {
      return texture.desc.dimension;
    }
    if (meta && typeof meta.dimension === 'string') return meta.dimension;
    return null;
  }

  // W354: WeakMap<GPUTexture, { defaultView, byKey }> texture-view cache respecting W347 1D->2D
  // promoted LUT coercion and reverse 1D guard, with zero descriptor allocation on cache hits.
  getOrCreateTextureView(texture, desc = null, meta = null, textureIdForError = 0) {
    if (!texture || typeof texture !== 'object') return null;
    if (texture.destroyed === true) {
      this._textureViewWeakCache.delete(texture);
      return null;
    }
    if (typeof texture.createView !== 'function') return null;
    if (textureIdForError > 0) {
      const prevOwner = this._textureViewOwners.get(textureIdForError);
      if (prevOwner !== texture) {
        if (prevOwner) {
          this._textureViewWeakCache.delete(prevOwner);
        }
        this._textureViewOwners.set(textureIdForError, texture);
      }
    }

    const hasDesc = Boolean(desc && typeof desc === 'object');
    if (!hasDesc || desc === EMPTY_TEXTURE_VIEW_DESC) {
      let defaultRecord = this._textureViewWeakCache.get(texture);
      if (defaultRecord && defaultRecord.defaultView) {
        if (defaultRecord.defaultView.destroyed !== true) {
          this.telemetry.textureViewCacheHits += 1;
          return defaultRecord.defaultView;
        }
        defaultRecord.defaultView = null;
      }
      this.telemetry.textureViewCacheMisses += 1;
      let defaultView;
      try {
        defaultView = hasDesc ? texture.createView(desc) : texture.createView();
      } catch (err) {
        if (textureIdForError) {
          this._packetError = `texture ${textureIdForError} createView: ${String(
            err && err.message ? err.message : err
          )}`;
        }
        return null;
      }
      if (defaultView && typeof defaultView === 'object') {
        attachTextureViewOwner(defaultView, texture);
        const defaultTexFmt =
          (meta && typeof meta.format === 'string' ? meta.format : null) ||
          (typeof texture.format === 'string' ? texture.format : null) ||
          (texture.desc && typeof texture.desc.format === 'string' ? texture.desc.format : null);
        if (defaultTexFmt) {
          _effectiveViewFormatByView.set(defaultView, defaultTexFmt);
        }
        if (!defaultRecord) {
          this._textureViewWeakCache.set(texture, createTextureViewCacheRecordFast(defaultView));
        } else {
          defaultRecord.defaultView = defaultView;
        }
      }
      return defaultView;
    }

    let effFormat = typeof desc.format === 'string' && desc.format !== '' ? desc.format : '';
    let effDim = typeof desc.dimension === 'string' && desc.dimension !== '' ? desc.dimension : '';
    let effAspect = typeof desc.aspect === 'string' && desc.aspect !== '' ? desc.aspect : '';
    let effBaseMip = desc.baseMipLevel !== undefined ? desc.baseMipLevel : undefined;
    let effMipCount = desc.mipLevelCount !== undefined ? desc.mipLevelCount : undefined;
    let effBaseLayer = desc.baseArrayLayer !== undefined ? desc.baseArrayLayer : undefined;
    let effLayerCount = desc.arrayLayerCount !== undefined ? desc.arrayLayerCount : undefined;
    // Channel swizzle (texture-component-swizzle): feature-gated, never packed, requires TEXTURE_BINDING usage.
    const rawSwizzle = typeof desc.swizzle === 'string' && desc.swizzle !== '' && desc.swizzle !== 'rgba' ? desc.swizzle : '';
    const effSwizzle = rawSwizzle && deviceHasFeature(this.device || (this.processor && this.processor.device), 'texture-component-swizzle') ? rawSwizzle : '';
    let modified = Boolean((desc.swizzle !== undefined && !effSwizzle) || (effSwizzle && desc.usage !== GPU_TEXTURE_USAGE_TEXTURE_BINDING));

    const actualTexFormat =
      (meta && typeof meta.format === 'string' ? meta.format : null) ||
      (typeof texture.format === 'string' ? texture.format : null) ||
      (texture.desc && typeof texture.desc.format === 'string' ? texture.desc.format : null);

    if (effFormat && meta) {
      if (meta.bcFallback && isBcCompressedFormat(effFormat)) {
        effFormat = meta.format;
        modified = true;
      } else if (
        meta.formatFallback &&
        effFormat === 'depth32float-stencil8' &&
        meta.format === 'depth24plus-stencil8'
      ) {
        effFormat = meta.format;
        modified = true;
      } else if (
        meta.formatFallback &&
        Object.prototype.hasOwnProperty.call(NORM16_TO_FLOAT16_FALLBACK, effFormat) &&
        NORM16_TO_FLOAT16_FALLBACK[effFormat] === meta.format
      ) {
        effFormat = meta.format;
        modified = true;
      }
    }

    // WebGPU forbids `-srgb` views on textures created with STORAGE_BINDING usage or linear
    // textures whose viewFormats omit the requested `-srgb` format; rewrite to linear sibling.
    if (effFormat && isSrgbTextureFormat(effFormat)) {
      const linearSibling = getSrgbSiblingFormat(effFormat);
      if (linearSibling) {
        let procMeta = null;
        if (this.processor) {
          if (
            textureIdForError &&
            this.processor._textureMeta &&
            typeof this.processor._textureMeta.get === 'function'
          ) {
            procMeta = this.processor._textureMeta.get(textureIdForError) || null;
          }
          if (
            !procMeta &&
            this.processor._textureObjMeta &&
            typeof this.processor._textureObjMeta.get === 'function'
          ) {
            procMeta = this.processor._textureObjMeta.get(texture) || null;
          }
        }
        const texDesc = texture.desc && typeof texture.desc === 'object' ? texture.desc : null;
        const hasStorageBinding =
          (typeof texture.usage === 'number' &&
            (texture.usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) ||
          (meta !== null &&
            typeof meta.usage === 'number' &&
            (meta.usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) ||
          (procMeta !== null &&
            typeof procMeta.usage === 'number' &&
            (procMeta.usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) ||
          (texDesc !== null &&
            typeof texDesc.usage === 'number' &&
            (texDesc.usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0);

        let missingSrgbViewFormat = false;
        if (!hasStorageBinding) {
          const baseTexFormat =
            actualTexFormat || (procMeta && typeof procMeta.format === 'string' ? procMeta.format : null);
          if (baseTexFormat && !isSrgbTextureFormat(baseTexFormat)) {
            if (Array.isArray(texture.viewFormats)) {
              missingSrgbViewFormat = !texture.viewFormats.includes(effFormat);
            } else if (texDesc && Array.isArray(texDesc.viewFormats)) {
              missingSrgbViewFormat = !texDesc.viewFormats.includes(effFormat);
            } else if (meta && 'viewFormats' in meta) {
              missingSrgbViewFormat = !(
                Array.isArray(meta.viewFormats) && meta.viewFormats.includes(effFormat)
              );
            } else if (procMeta && 'viewFormats' in procMeta) {
              missingSrgbViewFormat = !(
                Array.isArray(procMeta.viewFormats) && procMeta.viewFormats.includes(effFormat)
              );
            } else if (texDesc && typeof texDesc.format === 'string' && !Array.isArray(texDesc.viewFormats)) {
              missingSrgbViewFormat = true;
            }
          }
        }
        if (hasStorageBinding || missingSrgbViewFormat) {
          effFormat = linearSibling;
          modified = true;
        }
      }
    }

    // Sanitize aspect against actual texture format (e.g. stencil-only on depth-only or depth/stencil aspect on color).
    if (effAspect && actualTexFormat) {
      if (effAspect === 'depth-only' && !hasDepthAspect(actualTexFormat)) {
        effAspect = 'all';
        modified = true;
      } else if (effAspect === 'stencil-only' && !hasStencilAspect(actualTexFormat)) {
        effAspect = 'all';
        modified = true;
      }
    }

    if (effAspect === 'depth-only') {
      if (effFormat === 'depth32float-stencil8') {
        effFormat = 'depth32float';
        modified = true;
      } else if (effFormat === 'depth24plus-stencil8') {
        effFormat = 'depth24plus';
        modified = true;
      }
    } else if (effAspect === 'stencil-only') {
      if (effFormat === 'depth32float-stencil8' || effFormat === 'depth24plus-stencil8') {
        effFormat = 'stencil8';
        modified = true;
      }
    }

    // Reject incompatible view format before Dawn creates an error view (except valid depth/stencil sub-aspects).
    if (effFormat && actualTexFormat) {
      const effectiveBaseForAspect = resolveEffectiveViewFormat(actualTexFormat, effAspect || 'all');
      if (
        !isViewFormatCompatible(actualTexFormat, effFormat) &&
        !isViewFormatCompatible(effectiveBaseForAspect, effFormat)
      ) {
        if (textureIdForError) {
          this._packetError = `texture ${textureIdForError} createView: incompatible view format ${effFormat} for ${actualTexFormat}`;
        }
        return null;
      }
    }

    const actualTexDim = this._resolveActualTextureDimension(texture, meta);
    const isPromoted1DTo2D = Boolean(
      (meta && meta.promoted1DTo2D === true) ||
        texture.promoted1DTo2D === true ||
        (texture.desc && texture.desc.promoted1DTo2D === true)
    );
    const texMipCount =
      typeof texture.mipLevelCount === 'number' && texture.mipLevelCount >= 1
        ? texture.mipLevelCount
        : texture.desc &&
            typeof texture.desc.mipLevelCount === 'number' &&
            texture.desc.mipLevelCount >= 1
          ? texture.desc.mipLevelCount
          : meta && typeof meta.mipLevelCount === 'number' && meta.mipLevelCount >= 1
            ? meta.mipLevelCount
            : isPromoted1DTo2D
              ? 1
              : null;
    const texLayers =
      typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers >= 1
        ? texture.depthOrArrayLayers
        : texture.desc &&
            texture.desc.size &&
            typeof texture.desc.size.depthOrArrayLayers === 'number' &&
            texture.desc.size.depthOrArrayLayers >= 1
          ? texture.desc.size.depthOrArrayLayers
          : meta && typeof meta.depthOrArrayLayers === 'number' && meta.depthOrArrayLayers >= 1
            ? meta.depthOrArrayLayers
            : null;

    if (hasDesc && effDim === '1d' && (actualTexDim === '2d' || isPromoted1DTo2D)) {
      // W347: W341/W342 promote 1D LUT textures (e.g. 4096x1) to WebGPU dimension '2d';
      // coerce explicit '1d' view descriptors to '2d' with valid single-layer/mip bounds.
      effDim = '2d';
      effBaseLayer = 0;
      effLayerCount = 1;
      if (isPromoted1DTo2D || texMipCount === 1) {
        if (effBaseMip !== undefined && effBaseMip !== 0) {
          effBaseMip = 0;
        }
        effMipCount = 1;
      }
      modified = true;
    } else if (
      actualTexDim === '1d' &&
      hasDesc &&
      effDim &&
      effDim !== 'undefined' &&
      effDim !== '1d'
    ) {
      // W347: Reverse guard — real WebGPU '1d' textures only allow '1d' views (1 mip, 1 layer).
      effDim = '1d';
      if (effBaseLayer !== undefined && effBaseLayer !== 0) effBaseLayer = 0;
      if (effLayerCount !== undefined && effLayerCount !== 1) effLayerCount = 1;
      if (effBaseMip !== undefined && effBaseMip !== 0) effBaseMip = 0;
      if (effMipCount !== undefined && effMipCount !== 1) effMipCount = 1;
      modified = true;
    }

    // Clamp mip/layer ranges against known texture bounds so Dawn never rejects OOB views.
    if (texMipCount !== null) {
      if (effBaseMip !== undefined && effBaseMip >= texMipCount) {
        effBaseMip = Math.max(0, texMipCount - 1);
        modified = true;
      }
      const bMipVal = effBaseMip !== undefined ? effBaseMip : 0;
      if (effMipCount !== undefined && bMipVal + effMipCount > texMipCount) {
        effMipCount = Math.max(1, texMipCount - bMipVal);
        modified = true;
      }
    }
    if (effDim === '3d' || actualTexDim === '3d') {
      if (effBaseLayer !== undefined && effBaseLayer !== 0) {
        effBaseLayer = undefined;
        modified = true;
      }
      if (effLayerCount !== undefined && effLayerCount !== 1) {
        effLayerCount = undefined;
        modified = true;
      }
    } else {
      if (texLayers !== null) {
        if (effBaseLayer !== undefined && effBaseLayer >= texLayers) {
          effBaseLayer = Math.max(0, texLayers - 1);
          modified = true;
        }
        const bLayVal = effBaseLayer !== undefined ? effBaseLayer : 0;
        if (effLayerCount !== undefined && bLayVal + effLayerCount > texLayers) {
          effLayerCount = Math.max(1, texLayers - bLayVal);
          modified = true;
        }
      }
      if (effDim === '2d' && effLayerCount !== undefined && effLayerCount > 1) {
        effLayerCount = 1;
        modified = true;
      }
    }

    const bMip = effBaseMip || 0;
    const mCnt = effMipCount || 0;
    const bLay = effBaseLayer || 0;
    const lCnt = effLayerCount || 0;
    const isDefaultKey =
      !effFormat && !effDim && !effAspect && !bMip && !mCnt && !bLay && !lCnt && !effSwizzle;

    let record = this._textureViewWeakCache.get(texture);
    if (isDefaultKey) {
      if (record && record.defaultView) {
        if (record.defaultView.destroyed !== true) {
          this.telemetry.textureViewCacheHits += 1;
          return record.defaultView;
        }
        record.defaultView = null;
      }
      this.telemetry.textureViewCacheMisses += 1;
      let view;
      try {
        view = hasDesc
          ? texture.createView(
              isMonomorphicTextureViewDesc(desc) || modified ? EMPTY_TEXTURE_VIEW_DESC : desc
            )
          : texture.createView();
      } catch (err) {
        if (textureIdForError) {
          this._packetError = `texture ${textureIdForError} createView: ${String(
            err && err.message ? err.message : err
          )}`;
        }
        return null;
      }
      if (view && typeof view === 'object') {
        attachTextureViewOwner(view, texture);
        if (actualTexFormat) {
          _effectiveViewFormatByView.set(view, actualTexFormat);
        }
        if (!record) {
          this._textureViewWeakCache.set(texture, createTextureViewCacheRecordFast(view));
        } else {
          record.defaultView = view;
        }
      }
      return view;
    }

    const packedKey =
      packTextureViewKeyFast && !effSwizzle
        ? packTextureViewKeyFast(effFormat, effDim, effAspect, bMip, mCnt, bLay, lCnt)
        : -1;
    const fallbackKey =
      packedKey < 0
        ? `${effFormat}|${effDim}|${effAspect}|${bMip}|${mCnt}|${bLay}|${lCnt}` +
          (effSwizzle ? `|${effSwizzle}` : '')
        : '';
    if (record) {
      let cached = null;
      if (lookupTextureViewRecordFast) {
        cached = lookupTextureViewRecordFast(record, packedKey, fallbackKey);
      } else if (record.byKey !== null) {
        cached = record.byKey.get(fallbackKey) || null;
        if (cached && cached.destroyed === true) {
          record.byKey.delete(fallbackKey);
          cached = null;
        }
      }
      if (cached) {
        this.telemetry.textureViewCacheHits += 1;
        return cached;
      }
    }

    this.telemetry.textureViewCacheMisses += 1;
    let createDesc;
    if (
      !modified &&
      hasDesc &&
      desc !== this._scratchAttViewDesc &&
      desc !== this._scratchSwapchainFormatDesc &&
      !isMonomorphicTextureViewDesc(desc)
    ) {
      createDesc = desc;
    } else if (!modified && desc === this._scratchSwapchainFormatDesc) {
      createDesc = { format: desc.format };
    } else {
      createDesc = {};
      if (hasDesc && desc.label !== undefined) createDesc.label = desc.label;
      if (effFormat) createDesc.format = effFormat;
      if (effDim) createDesc.dimension = effDim;
      if (effAspect) createDesc.aspect = effAspect;
      if (effBaseMip !== undefined) createDesc.baseMipLevel = effBaseMip;
      if (effMipCount !== undefined) createDesc.mipLevelCount = effMipCount;
      if (effBaseLayer !== undefined) createDesc.baseArrayLayer = effBaseLayer;
      if (effLayerCount !== undefined) createDesc.arrayLayerCount = effLayerCount;
      if (effSwizzle) {
        createDesc.swizzle = effSwizzle;
        createDesc.usage = GPU_TEXTURE_USAGE_TEXTURE_BINDING;
      }
    }

    let textureView;
    try {
      textureView = texture.createView(createDesc);
    } catch (err) {
      if (textureIdForError) {
        this._packetError = `texture ${textureIdForError} createView: ${String(
          err && err.message ? err.message : err
        )}`;
      }
      return null;
    }
    if (textureView && typeof textureView === 'object') {
      attachTextureViewOwner(textureView, texture, createDesc);
      const recordedFmt =
        effFormat ||
        (actualTexFormat
          ? resolveEffectiveViewFormat(actualTexFormat, effAspect || 'all') || actualTexFormat
          : null);
      if (recordedFmt) {
        _effectiveViewFormatByView.set(textureView, recordedFmt);
      }
      if (!record) {
        record = createTextureViewCacheRecordFast(null);
        this._textureViewWeakCache.set(texture, record);
      }
      if (storeTextureViewRecordFast) {
        storeTextureViewRecordFast(record, packedKey, fallbackKey, textureView, MAX_VIEWS_PER_TEXTURE);
      } else {
        if (record.byKey === null) {
          record.byKey = new Map();
        } else if (record.byKey.size >= MAX_VIEWS_PER_TEXTURE) {
          const oldestKey = record.byKey.keys().next().value;
          record.byKey.delete(oldestKey);
        }
        record.byKey.set(fallbackKey, textureView);
      }
    }
    return textureView;
  }

  _textureView(textureId, desc) {
    this._syncDeviceGeneration();
    const texture = this.processor.textures.get(textureId);
    if (!texture || texture.destroyed === true || typeof texture.createView !== 'function') {
      if (texture && texture.destroyed === true) {
        this._textureViewWeakCache.delete(texture);
        this.textureViews.delete(textureId);
      }
      return null;
    }
    this._getTextureGeneration(textureId, texture);
    const meta =
      this.textureMeta.get(textureId) ||
      (this.processor &&
      this.processor._textureMeta &&
      typeof this.processor._textureMeta.get === 'function'
        ? this.processor._textureMeta.get(textureId) || null
        : null);
    return this.getOrCreateTextureView(texture, desc, meta, textureId);
  }

  // Attachment view resolver; the canvas texture only exists at Present (ctl.swapchainView).
  // W354 + Dawn parity: non-swapchain attachments enforce single-mip/single-layer views when the
  // underlying texture is mipmapped/layered/3D, and depth-stencil attachments always use aspect 'all'.
  _attachmentView(textureId, desc, options = null) {
    if (textureId === SWAPCHAIN_TEXTURE_ID) {
      const requestedFormat =
        desc && typeof desc.format === 'string' && desc.format !== 'undefined' ? desc.format : null;
      if (!requestedFormat) {
        return SWAPCHAIN_VIEW_SENTINEL;
      }
      let cachedResolver = this._swapchainFormatResolvers.get(requestedFormat);
      if (cachedResolver !== undefined) {
        return cachedResolver;
      }
      cachedResolver = (ctl) => {
        if (
          ctl &&
          ctl.swapchainTexture &&
          ctl.swapchainTexture.destroyed !== true &&
          typeof ctl.swapchainTexture.createView === 'function' &&
          this.processor &&
          this.processor._swapchainViewFormat &&
          this.processor._swapchainViewFormat !== requestedFormat &&
          (!this.processor._swapchain || !this.processor._swapchain.usesBlitFallback)
        ) {
          const swapBaseFmt =
            typeof ctl.swapchainTexture.format === 'string'
              ? ctl.swapchainTexture.format
              : this.processor._swapchainFormat || null;
          // #1896 parity: never attempt a cross-channel view (e.g. rgba8unorm on bgra8unorm).
          if (!swapBaseFmt || isViewFormatCompatible(swapBaseFmt, requestedFormat)) {
            const formatDesc = this._scratchSwapchainFormatDesc;
            formatDesc.format = requestedFormat;
            const cachedView = this.getOrCreateTextureView(ctl.swapchainTexture, formatDesc, null, 0);
            if (cachedView) return cachedView;
          }
        }
        return ctl.swapchainView;
      };
      if (this._swapchainFormatResolvers.size >= 32) {
        const oldestFmt = this._swapchainFormatResolvers.keys().next().value;
        if (oldestFmt !== undefined) {
          this._swapchainFormatResolvers.delete(oldestFmt);
        }
      }
      this._swapchainFormatResolvers.set(requestedFormat, cachedResolver);
      return cachedResolver;
    }
    const isDepthStencil = Boolean(options && options.isDepthStencil);
    const full = this._resolveTextureMetaFull(textureId, this._scratchTexMeta);
    const hasDesc = Boolean(desc && typeof desc === 'object');
    const actualDim = full.dimension || '2d';
    const is3d = actualDim === '3d';
    const isMultiMip = full.mipLevelCount !== null && full.mipLevelCount > 1;
    const isLayered = !is3d && full.depthOrArrayLayers > 1;
    const badAspect =
      isDepthStencil && hasDesc && (desc.aspect === 'depth-only' || desc.aspect === 'stencil-only');
    const badMipCount = hasDesc && desc.mipLevelCount !== undefined && desc.mipLevelCount !== 1;
    const badLayerCount = !is3d && hasDesc && desc.arrayLayerCount !== undefined && desc.arrayLayerCount !== 1;
    const badDim =
      hasDesc &&
      desc.dimension &&
      desc.dimension !== 'undefined' &&
      (is3d ? desc.dimension !== '3d' : desc.dimension !== '2d');

    if (isMultiMip || isLayered || is3d || badAspect || badMipCount || badLayerCount || badDim) {
      const attDesc = this._scratchAttViewDesc;
      attDesc.format = hasDesc ? desc.format : undefined;
      attDesc.dimension = hasDesc ? desc.dimension : undefined;
      attDesc.aspect = hasDesc ? desc.aspect : undefined;
      attDesc.baseMipLevel = hasDesc ? desc.baseMipLevel : undefined;
      attDesc.mipLevelCount = hasDesc ? desc.mipLevelCount : undefined;
      attDesc.baseArrayLayer = hasDesc ? desc.baseArrayLayer : undefined;
      attDesc.arrayLayerCount = hasDesc ? desc.arrayLayerCount : undefined;
      if (badAspect) {
        attDesc.aspect = 'all';
        if (full.format && attDesc.format && attDesc.format !== full.format) {
          attDesc.format = undefined;
        }
      }
      const rawBaseMip = typeof attDesc.baseMipLevel === 'number' && attDesc.baseMipLevel > 0 ? Math.floor(attDesc.baseMipLevel) : 0;
      const clampedMip =
        full.mipLevelCount !== null ? Math.min(full.mipLevelCount - 1, rawBaseMip) : rawBaseMip;
      attDesc.baseMipLevel = clampedMip > 0 ? clampedMip : undefined;
      attDesc.mipLevelCount = 1;
      if (is3d) {
        attDesc.dimension = '3d';
        attDesc.baseArrayLayer = undefined;
        attDesc.arrayLayerCount = undefined;
      } else {
        attDesc.dimension = '2d';
        const rawBaseLayer =
          typeof attDesc.baseArrayLayer === 'number' && attDesc.baseArrayLayer > 0
            ? Math.floor(attDesc.baseArrayLayer)
            : 0;
        const clampedLayer = Math.min(Math.max(0, full.depthOrArrayLayers - 1), rawBaseLayer);
        attDesc.baseArrayLayer = clampedLayer > 0 ? clampedLayer : undefined;
        attDesc.arrayLayerCount = 1;
      }
      return this._textureView(textureId, attDesc);
    }
    return this._textureView(textureId, desc);
  }

  _resolveAttachmentEntry(entry, ctl) {
    if (entry === SWAPCHAIN_VIEW_SENTINEL) return ctl.swapchainView;
    if (typeof entry === 'function') return entry(ctl);
    return entry;
  }

  _textureAttachmentSize(textureId, viewDesc, out = null) {
    const full = this._resolveTextureMetaFull(textureId, this._scratchTexMetaSize);
    const base = validTargetSize(full.width, full.height, out);
    if (!base) return null;
    const rawMip =
      viewDesc && typeof viewDesc.baseMipLevel === 'number' && viewDesc.baseMipLevel > 0
        ? Math.floor(viewDesc.baseMipLevel)
        : 0;
    const mip =
      full.mipLevelCount !== null ? Math.min(full.mipLevelCount - 1, rawMip) : rawMip;
    if (mip === 0) return base;
    const scale = mip >= 31 ? Infinity : Math.pow(2, mip);
    base.width = scale === Infinity ? 1 : Math.max(1, Math.floor(base.width / scale));
    base.height = scale === Infinity ? 1 : Math.max(1, Math.floor(base.height / scale));
    return base;
  }

  _resolveSwapchainSize(ctl, out = null) {
    if (ctl) {
      if (ctl.swapchainTexture) {
        const fromTex = validTargetSize(ctl.swapchainTexture.width, ctl.swapchainTexture.height, out);
        if (fromTex) return fromTex;
      }
      const fromCtl =
        validTargetSize(ctl.swapchainWidth, ctl.swapchainHeight, out) ||
        validTargetSize(ctl.canvasWidth, ctl.canvasHeight, out);
      if (fromCtl) return fromCtl;
      if (typeof ctl.getCanvasTexture === 'function') {
        try {
          const tex = ctl.getCanvasTexture();
          if (tex) {
            const fromGetter = validTargetSize(tex.width, tex.height, out);
            if (fromGetter) return fromGetter;
          }
        } catch (_) {
          // Fall through to remaining swapchain size probes.
        }
      }
      if (ctl.swapchainView) {
        const fromView =
          validTargetSize(ctl.swapchainView.width, ctl.swapchainView.height, out) ||
          (ctl.swapchainView.texture &&
            validTargetSize(ctl.swapchainView.texture.width, ctl.swapchainView.texture.height, out));
        if (fromView) return fromView;
      }
    }
    const proc = this.processor;
    if (proc) {
      if (proc._swapchain && !proc._swapchain.isDestroyed) {
        const fromSwapchain = validTargetSize(proc._swapchain.width, proc._swapchain.height, out);
        if (fromSwapchain) return fromSwapchain;
      }
      if (proc.canvas) {
        const fromProcCanvas = validTargetSize(proc.canvas.width, proc.canvas.height, out);
        if (fromProcCanvas) return fromProcCanvas;
      }
      if (proc.ctx) {
        if (proc.ctx.canvas) {
          const fromCtxCanvas = validTargetSize(proc.ctx.canvas.width, proc.ctx.canvas.height, out);
          if (fromCtxCanvas) return fromCtxCanvas;
        }
        if (typeof proc.ctx.getCurrentTexture === 'function') {
          try {
            const current = proc.ctx.getCurrentTexture();
            if (current) {
              const fromCurrent = validTargetSize(current.width, current.height, out);
              if (fromCurrent) return fromCurrent;
            }
          } catch (_) {
            // Fall back to null when swapchain texture dimensions cannot be queried.
          }
        }
      }
    }
    return null;
  }

  _getActivePassTargetSize(ctl, out = null) {
    if (this._activePass !== null && ctl.pass === this._activePass) {
      return this._activePassTargetSize;
    }
    this._activePass = null;
    this._activePassTargetSize = null;
    return this._resolveSwapchainSize(ctl, out);
  }

  // The exact GPURenderPassDescriptor for a decoded BeginRenderPass (views resolved via `ctl`).
  buildRenderPassDescriptor(decoded, resolvers, ctl) {
    const colorCount = decoded.colors.length;
    const colorSizes = this._scratchColorSizes;
    const colorSampleCounts = this._scratchColorSampleCounts;
    const colorFormats = this._scratchColorFormats;
    colorSizes.length = colorCount;
    colorSampleCounts.length = colorCount;
    colorFormats.length = colorCount;
    const colorSizeSlots = this._scratchColorSizeSlots;
    const canReuseScratchDesc =
      colorCount <= 8 &&
      (this._reuseRenderPassDescScratch ||
        Boolean(
          ctl &&
            ctl.encoder &&
            ((typeof GPUCommandEncoder !== 'undefined' && ctl.encoder instanceof GPUCommandEncoder) ||
              ctl.encoder._noRetainPassDescriptor === true)
        ));
    let colorAttachments;
    if (canReuseScratchDesc) {
      colorAttachments = this._scratchRpColorAttachments;
      colorAttachments.length = colorCount;
    } else {
      colorAttachments = new Array(colorCount);
    }
    for (let i = 0; i < colorCount; i += 1) {
      const c = decoded.colors[i];
      if (!c) {
        colorSizes[i] = null;
        colorSampleCounts[i] = null;
        colorFormats[i] = null;
        colorAttachments[i] = null;
        continue;
      }
      const isSwap = c.textureId === SWAPCHAIN_TEXTURE_ID;
      const full = isSwap ? null : this._resolveTextureMetaFull(c.textureId, this._scratchTexMeta);
      // Drop color attachments lacking RENDER_ATTACHMENT usage or carrying a depth/stencil format.
      if (!isSwap && full) {
        const cFmt = (c.view && c.view.format) || full.format;
        if (full.usage !== null && (full.usage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0) {
          this.telemetry.sanitizedAttachments += 1;
          this._recordTelemetryWarningOnce(
            `rp-color-no-ra:${c.textureId}`,
            `render pass: dropped colorAttachments[${i}] (texture ${c.textureId}) lacking RENDER_ATTACHMENT usage`
          );
          colorSizes[i] = null;
          colorSampleCounts[i] = null;
          colorFormats[i] = null;
          colorAttachments[i] = null;
          continue;
        }
        if (cFmt && isDepthOrStencilTextureFormat(cFmt)) {
          this.telemetry.sanitizedAttachments += 1;
          this._recordTelemetryWarningOnce(
            `rp-color-ds-format:${c.textureId}:${cFmt}`,
            `render pass: dropped colorAttachments[${i}] with depth-stencil format ${cFmt}`
          );
          colorSizes[i] = null;
          colorSampleCounts[i] = null;
          colorFormats[i] = null;
          colorAttachments[i] = null;
          continue;
        }
      }
      const resolvedColorView = this._resolveAttachmentEntry(resolvers.colors[i], ctl);
      const colorTexDestroyed = Boolean(
        isDestroyedAttachmentView(resolvedColorView) ||
          (!isSwap && full && full.texture && full.texture.destroyed === true) ||
          (isSwap && ctl && ctl.swapchainTexture && ctl.swapchainTexture.destroyed === true)
      );
      if (colorTexDestroyed) {
        this.telemetry.sanitizedAttachments += 1;
        this._recordTelemetryWarningOnce(
          `rp-color-destroyed:${c.textureId}`,
          `render pass: dropped colorAttachments[${i}] (texture ${c.textureId}) with missing or destroyed view`
        );
        colorSizes[i] = null;
        colorSampleCounts[i] = null;
        colorFormats[i] = null;
        colorAttachments[i] = null;
        continue;
      }
      const sizeSlot = i < colorSizeSlots.length ? colorSizeSlots[i] : null;
      colorSizes[i] = isSwap
        ? this._resolveSwapchainSize(ctl, sizeSlot)
        : this._textureAttachmentSize(c.textureId, c.view, sizeSlot);
      colorSampleCounts[i] = isSwap ? 1 : full && full.sampleCount !== null ? full.sampleCount : null;
      const resolvedViewFmt =
        (resolvedColorView && typeof resolvedColorView === 'object'
          ? _effectiveViewFormatByView.get(resolvedColorView) || null
          : null) ||
        (resolvedColorView && typeof resolvedColorView.format === 'string'
          ? resolvedColorView.format
          : null);
      colorFormats[i] = isSwap
        ? resolvedViewFmt ||
          (c.view && c.view.format) ||
          (this.processor && this.processor._swapchainViewFormat) ||
          (this.processor && this.processor._swapchainFormat) ||
          null
        : resolvedViewFmt || (c.view && c.view.format) || (full ? full.format : null);
      const loadOp = c.loadOp === 'clear' || c.loadOp === 'load' ? c.loadOp : 'load';
      const storeOp = c.storeOp === 'discard' || c.storeOp === 'store' ? c.storeOp : 'store';
      let attachment;
      if (canReuseScratchDesc) {
        attachment = this._scratchRpColorSlots[i];
        attachment.view = resolvedColorView;
        attachment.loadOp = loadOp;
        attachment.storeOp = storeOp;
        if (loadOp === 'clear') {
          const cv = this._scratchRpColorClearSlots[i];
          cv.r = finiteOr(c.clearValue && c.clearValue.r, 0) || 0;
          cv.g = finiteOr(c.clearValue && c.clearValue.g, 0) || 0;
          cv.b = finiteOr(c.clearValue && c.clearValue.b, 0) || 0;
          cv.a = finiteOr(c.clearValue && c.clearValue.a, 1) || 0;
          attachment.clearValue = cv;
        } else {
          attachment.clearValue = undefined;
        }
        attachment.depthSlice = undefined;
      } else {
        attachment = {
          view: resolvedColorView,
          loadOp,
          storeOp,
        };
        if (loadOp === 'clear') {
          attachment.clearValue = {
            r: finiteOr(c.clearValue && c.clearValue.r, 0) || 0,
            g: finiteOr(c.clearValue && c.clearValue.g, 0) || 0,
            b: finiteOr(c.clearValue && c.clearValue.b, 0) || 0,
            a: finiteOr(c.clearValue && c.clearValue.a, 1) || 0,
          };
        }
      }
      // WebGPU requires depthSlice on 3D color attachments.
      if (!isSwap && full && full.dimension === '3d') {
        const mip =
          c.view && typeof c.view.baseMipLevel === 'number' && c.view.baseMipLevel > 0
            ? Math.floor(c.view.baseMipLevel)
            : 0;
        const mipDepth = Math.max(1, Math.floor(full.depthOrArrayLayers / Math.pow(2, Math.min(30, mip))));
        const rawSlice =
          c.view && typeof c.view.baseArrayLayer === 'number' && c.view.baseArrayLayer > 0
            ? Math.floor(c.view.baseArrayLayer)
            : 0;
        attachment.depthSlice = Math.min(mipDepth - 1, Math.max(0, rawSlice));
      }
      colorAttachments[i] = attachment;
    }
    let descriptor;
    if (canReuseScratchDesc) {
      descriptor = this._scratchRpDescriptor;
      descriptor.colorAttachments = colorAttachments;
      descriptor.depthStencilAttachment = undefined;
      descriptor.timestampWrites = undefined;
    } else {
      descriptor = { colorAttachments };
    }
    const d = decoded.depthStencil;
    let depthStencilSize = null;
    let depthSampleCount = null;
    let depthFormat = null;
    let depthUsage = null;
    if (d && d.textureId !== SWAPCHAIN_TEXTURE_ID) {
      const dsFull = this._resolveTextureMetaFull(d.textureId, this._scratchTexMeta);
      const resolvedDsView = this._resolveAttachmentEntry(resolvers.depthStencil, ctl);
      const dsDestroyed = Boolean(
        isDestroyedAttachmentView(resolvedDsView) ||
          (dsFull.texture && dsFull.texture.destroyed === true)
      );
      if (dsDestroyed) {
        this.telemetry.sanitizedAttachments += 1;
        this._recordTelemetryWarningOnce(
          `rp-depth-destroyed:${d.textureId}`,
          `render pass: dropped depthStencilAttachment (texture ${d.textureId}) with missing or destroyed view`
        );
      } else {
      const resolvedDsViewFmt =
        (resolvedDsView && typeof resolvedDsView === 'object'
          ? _effectiveViewFormatByView.get(resolvedDsView) || null
          : null) ||
        (resolvedDsView && typeof resolvedDsView.format === 'string' ? resolvedDsView.format : null);
      depthFormat = resolvedDsViewFmt || dsFull.format || (d.view && d.view.format) || null;
      depthUsage = dsFull.usage;
      depthSampleCount = dsFull.sampleCount;
      depthStencilSize = this._textureAttachmentSize(d.textureId, d.view, this._scratchDepthSizeSlot);
      let ds;
      if (canReuseScratchDesc) {
        ds = this._scratchRpDepthSlot;
        ds.view = resolvedDsView;
        ds.depthReadOnly = undefined;
        ds.depthLoadOp = undefined;
        ds.depthStoreOp = undefined;
        ds.depthClearValue = undefined;
        ds.stencilReadOnly = undefined;
        ds.stencilLoadOp = undefined;
        ds.stencilStoreOp = undefined;
        ds.stencilClearValue = undefined;
      } else {
        ds = { view: resolvedDsView };
      }
      const hasDepth = depthFormat ? hasDepthAspect(depthFormat) : null;
      const hasStencil = depthFormat ? hasStencilAspect(depthFormat) : null;

      // WebGPU depth-stencil rules:
      // - Forbid depthLoadOp/depthStoreOp/depthClearValue when depthReadOnly: true or !hasDepth.
      // - Require valid depthLoadOp ('load'|'clear') & depthStoreOp ('store'|'discard') when !depthReadOnly && hasDepth.
      if (hasDepth !== false) {
        if (d.depthReadOnly) {
          ds.depthReadOnly = true;
        } else if (hasDepth === true || d.depthLoadOp !== 0 || d.depthStoreOp !== 0) {
          const rawDL = d.depthLoadOp !== 0 ? nameOf(LOAD_OP_NAMES, d.depthLoadOp) : undefined;
          const rawDS = d.depthStoreOp !== 0 ? nameOf(STORE_OP_NAMES, d.depthStoreOp) : undefined;
          ds.depthLoadOp = rawDL === 'clear' || rawDL === 'load' ? rawDL : 'load';
          ds.depthStoreOp = rawDS === 'discard' || rawDS === 'store' ? rawDS : 'store';
          if (ds.depthLoadOp === 'clear') {
            // Pass raw depthClearValue so sanitizeRenderPassAttachments clamps and accounts for it in telemetry.
            ds.depthClearValue = d.depthClearValue;
          }
        }
      }
      if (hasStencil !== false) {
        if (d.stencilReadOnly) {
          ds.stencilReadOnly = true;
        } else if (hasStencil === true || d.stencilLoadOp !== 0 || d.stencilStoreOp !== 0) {
          const rawSL = d.stencilLoadOp !== 0 ? nameOf(LOAD_OP_NAMES, d.stencilLoadOp) : undefined;
          const rawSS = d.stencilStoreOp !== 0 ? nameOf(STORE_OP_NAMES, d.stencilStoreOp) : undefined;
          ds.stencilLoadOp = rawSL === 'clear' || rawSL === 'load' ? rawSL : 'load';
          ds.stencilStoreOp = rawSS === 'discard' || rawSS === 'store' ? rawSS : 'store';
          if (ds.stencilLoadOp === 'clear') {
            ds.stencilClearValue = finiteOr(d.stencilClearValue, 0) >>> 0;
          }
        }
      }
      descriptor.depthStencilAttachment = ds;
      }
    } else if (d && d.textureId === SWAPCHAIN_TEXTURE_ID) {
      this.telemetry.sanitizedAttachments += 1;
      this._recordTelemetryWarningOnce(
        'rp-depth-swapchain',
        'render pass: dropped swapchain texture bound as depthStencilAttachment'
      );
    }
    this._pendingPassProxies = null;
    this._pendingPassRenderArea = null;
    if (
      this._attachmentProxyPlanner &&
      ctl &&
      ctl.encoder &&
      descriptor.depthStencilAttachment &&
      (depthSampleCount === null || depthSampleCount === 1) &&
      depthStencilSize &&
      depthStencilSize.width > 0 &&
      depthStencilSize.height > 0
    ) {
      let hasSizeMismatch = false;
      for (let i = 0; i < colorCount; i += 1) {
        const cSz = colorSizes[i];
        if (
          colorAttachments[i] &&
          cSz &&
          (cSz.width !== depthStencilSize.width || cSz.height !== depthStencilSize.height)
        ) {
          hasSizeMismatch = true;
          break;
        }
      }
      if (hasSizeMismatch) {
        const proxySlots = new Array(colorCount);
        for (let i = 0; i < colorCount; i += 1) {
          const c = decoded.colors[i];
          const att = colorAttachments[i];
          const cSz = colorSizes[i];
          if (!c || !att || !cSz) {
            proxySlots[i] = null;
            continue;
          }
          const isSwap = c.textureId === SWAPCHAIN_TEXTURE_ID;
          const full = isSwap ? null : this._resolveTextureMetaFull(c.textureId, this._scratchTexMeta);
          const rawMip = c.view && typeof c.view.baseMipLevel === 'number' && c.view.baseMipLevel > 0 ? Math.floor(c.view.baseMipLevel) : 0;
          const clampedMip =
            full && full.mipLevelCount !== null ? Math.min(full.mipLevelCount - 1, rawMip) : rawMip;
          const rawLayer = c.view && typeof c.view.baseArrayLayer === 'number' && c.view.baseArrayLayer > 0 ? Math.floor(c.view.baseArrayLayer) : 0;
          const clampedLayer =
            full && full.depthOrArrayLayers >= 1
              ? Math.min(full.depthOrArrayLayers - 1, rawLayer)
              : rawLayer;
          proxySlots[i] = {
            textureId: c.textureId,
            swapchain: isSwap,
            texture: full ? full.texture : null,
            width: cSz.width,
            height: cSz.height,
            dimension: full ? full.dimension : null,
            sampleCount: colorSampleCounts[i],
            textureFormat: full ? full.format : colorFormats[i],
            viewFormat: colorFormats[i],
            usage: full ? full.usage : null,
            mipLevel: clampedMip,
            mipLevelCount: full ? full.mipLevelCount : null,
            arrayLayer: clampedLayer,
            depthOrArrayLayers: full ? full.depthOrArrayLayers : null,
            loadOp: att.loadOp,
            storeOp: att.storeOp,
          };
        }
        const proxyResult = this._attachmentProxyPlanner.preparePassProxies(
          this.device,
          ctl.encoder,
          descriptor,
          proxySlots,
          depthStencilSize,
          colorSizes,
          depthSampleCount
        );
        if (proxyResult) {
          this._pendingPassProxies = proxyResult.proxies;
          this._pendingPassRenderArea = proxyResult.renderArea;
          if (Array.isArray(proxyResult.proxies)) {
            for (let pi = 0; pi < proxyResult.proxies.length; pi += 1) {
              const p = proxyResult.proxies[pi];
              if (!p) continue;
              const pAtt = descriptor.colorAttachments[p.slotIndex];
              const pFmt = p.slotIndex < colorFormats.length ? colorFormats[p.slotIndex] : null;
              if (pAtt && pAtt.view && typeof pAtt.view === 'object' && pFmt) {
                _effectiveViewFormatByView.set(pAtt.view, pFmt);
              }
            }
          }
          this.telemetry.attachmentProxiesUsed += proxyResult.proxiedCount;
          this._recordTelemetryWarningOnce(
            `rp-attachment-proxy:${proxyResult.passSize.width}x${proxyResult.passSize.height}:${proxyResult.renderArea.width}x${proxyResult.renderArea.height}`,
            `render pass: proxied ${proxyResult.proxiedCount} mismatched color attachment(s) to depth size ${proxyResult.passSize.width}x${proxyResult.passSize.height} (render area ${proxyResult.renderArea.width}x${proxyResult.renderArea.height})`
          );
        }
      }
    }
    this._scratchAttachmentSizes.colors = colorSizes;
    this._scratchAttachmentSizes.colorSampleCounts = colorSampleCounts;
    this._scratchAttachmentSizes.colorFormats = colorFormats;
    this._scratchAttachmentSizes.depthStencil = depthStencilSize;
    this._scratchAttachmentSizes.depthSampleCount = depthSampleCount;
    this._scratchAttachmentSizes.depthFormat = depthFormat;
    this._scratchAttachmentSizes.depthUsage = depthUsage;
    this._scratchAttachmentSizes.device = this.device;
    let sanitized;
    try {
      sanitized = sanitizeRenderPassAttachments(
        descriptor,
        this._scratchAttachmentSizes,
        this._scratchSanitizeRpResult
      );
      this._lastPassReferenceSize = sanitized.referenceSize;
      if (sanitized.sanitizedCount > 0) {
        this.telemetry.sanitizedAttachments += sanitized.sanitizedCount;
        for (let i = 0; i < sanitized.warnings.length; i += 1) {
          const w = sanitized.warnings[i];
          this._recordTelemetryWarningOnce(w.key, w.message);
        }
      }
      const outDesc = sanitized.descriptor;
      const outColors = outDesc && Array.isArray(outDesc.colorAttachments) ? outDesc.colorAttachments : null;
      const activeColors = this._activePassColorFormats;
      activeColors.length = outColors ? outColors.length : 0;
      let effectiveSampleCount = 1;
      let foundSampleCount = false;
      if (outColors) {
        for (let i = 0; i < outColors.length; i += 1) {
          const att = outColors[i];
          if (att && att.view) {
            activeColors[i] = i < colorFormats.length ? colorFormats[i] || null : null;
            if (!foundSampleCount && i < colorSampleCounts.length && colorSampleCounts[i] > 0) {
              effectiveSampleCount = colorSampleCounts[i];
              foundSampleCount = true;
            }
          } else {
            activeColors[i] = null;
          }
        }
      }
      const outDs = outDesc && outDesc.depthStencilAttachment ? outDesc.depthStencilAttachment : null;
      if (outDs && outDs.view) {
        this._activePassDepthFormat = depthFormat || null;
        this._activePassDepthReadOnly = Boolean(outDs.depthReadOnly === true);
        this._activePassStencilReadOnly = Boolean(outDs.stencilReadOnly === true);
        if (!foundSampleCount && depthSampleCount !== null && depthSampleCount > 0) {
          effectiveSampleCount = depthSampleCount;
          foundSampleCount = true;
        }
      } else {
        this._activePassDepthFormat = null;
        this._activePassDepthReadOnly = false;
        this._activePassStencilReadOnly = false;
      }
      this._activePassSampleCount = effectiveSampleCount;
      this._activePassFormatsValid = true;
      return outDesc;
    } finally {
      colorSizes.length = 0;
      colorSampleCounts.length = 0;
      colorFormats.length = 0;
      this._scratchAttachmentSizes.depthStencil = null;
      this._scratchAttachmentSizes.depthSampleCount = null;
      this._scratchAttachmentSizes.depthFormat = null;
      this._scratchAttachmentSizes.depthUsage = null;
      this._scratchAttachmentSizes.device = null;
      this._scratchTexMeta.texture = null;
      this._scratchTexMeta.meta = null;
      this._scratchTexMetaSize.texture = null;
      this._scratchTexMetaSize.meta = null;
      this._scratchSanitizeRpResult.descriptor = null;
      this._scratchSanitizeRpResult.referenceSize = null;
      this._scratchSanitizeRpResult.warnings = EMPTY_WARNINGS;
    }
  }

  // W104: report a missing render-pass attachment once per texture id and device generation
  // instead of once per frame.
  _missingRenderPassTexture(textureId) {
    this._packetError = `render pass: unknown texture ${textureId}`;
    const generation =
      this.processor && Number.isInteger(this.processor._deviceGeneration)
        ? this.processor._deviceGeneration
        : 0;
    const key = `${generation}:${textureId}`;
    if (this._reportedMissingTextures.has(key)) {
      this._suppressPacketError = true;
    } else {
      if (this._reportedMissingTextures.size >= MISSING_TEXTURE_REPORT_LIMIT) {
        this._reportedMissingTextures.clear();
      }
      this._reportedMissingTextures.add(key);
    }
    return false;
  }

  _beginRenderPass(view, offset) {
    const cmd = this._peekBeginRenderPassCommand();
    const decoded = decodeBeginRenderPass(view, offset, cmd._decoded);
    const colorCount = decoded.colors.length;
    const colorResolvers = cmd._resolvers.colors;
    colorResolvers.length = colorCount;
    cmd._resolvers.depthStencil = null;
    let targetAttachment = null;
    for (let i = 0; i < colorCount; i += 1) {
      const c = decoded.colors[i];
      if (!c) {
        colorResolvers[i] = null;
        continue;
      }
      if (!targetAttachment) targetAttachment = c;
      if (
        c.textureId === SWAPCHAIN_TEXTURE_ID &&
        c.view &&
        c.view.format &&
        c.view.format !== 'undefined' &&
        typeof this.processor.setSwapchainFormat === 'function'
      ) {
        // #709: match canvas swapchain format to the stream's declared attachment format.
        this.processor.setSwapchainFormat(c.view.format);
      }
      const resolver = this._attachmentView(c.textureId, c.view);
      if (!resolver) {
        colorResolvers.length = 0;
        cmd._resolvers.depthStencil = null;
        decoded.colors.length = 0;
        decoded.depthStencil = null;
        return this._missingRenderPassTexture(c.textureId);
      }
      colorResolvers[i] = resolver;
    }
    let dsResolver = null;
    if (decoded.depthStencil) {
      if (!targetAttachment) targetAttachment = decoded.depthStencil;
      dsResolver = this._attachmentView(
        decoded.depthStencil.textureId,
        decoded.depthStencil.view,
        DEPTH_STENCIL_ATTACHMENT_OPTS
      );
      if (!dsResolver) {
        colorResolvers.length = 0;
        cmd._resolvers.depthStencil = null;
        decoded.colors.length = 0;
        decoded.depthStencil = null;
        return this._missingRenderPassTexture(decoded.depthStencil.textureId);
      }
    }
    cmd._resolvers.depthStencil = dsResolver;
    const targetIsSwapchain = Boolean(targetAttachment && targetAttachment.textureId === SWAPCHAIN_TEXTURE_ID);
    const staticTargetSize =
      targetAttachment && !targetIsSwapchain
        ? this._textureAttachmentSize(
            targetAttachment.textureId,
            targetAttachment.view,
            cmd._staticTargetSizeSlot
          )
        : null;
    cmd._targetIsSwapchain = targetIsSwapchain;
    cmd._staticTargetSize = staticTargetSize;
    this._brpCmdPoolUsed += 1;
    this.processor._passCommands.push(cmd);
    return true;
  }

  // ---- Bind groups ----

  _dummyResource(layoutEntry, ownerKey = '') {
    return dummyResourceCodec(this, layoutEntry, ownerKey);
  }

  _fallbackResourceForLayoutEntry(layoutEntry, countSamplerFallback = true, ownerKey = '') {
    return fallbackResourceForLayoutEntryCodec(this, layoutEntry, countSamplerFallback, ownerKey);
  }

  _buildAllDummyEntriesForLayout(layoutEntries, layoutId = 0) {
    return buildAllDummyEntriesForLayoutCodec(this, layoutEntries, layoutId);
  }

  _createBindGroup(view, offset, payloadBytes) {
    return createBindGroupCodec(this, view, offset, payloadBytes);
  }

  _sanitizeExplicitDynamicOffsets(bindGroupId, bindGroupDesc, rawOffsets) {
    return sanitizeExplicitDynamicOffsetsCodec(this, bindGroupId, bindGroupDesc, rawOffsets);
  }

  _setBindGroup(view, offset, payloadBytes) {
    return setBindGroupCodec(this, view, offset, payloadBytes);
  }

  _createSampler(view, offset) {
    return createSamplerCodec(this, view, offset);
  }
}

function installRenderStatePackets(processor, options = {}) {
  const handler = new RenderStatePackets(processor, options);
  processor.extension = handler;

  if (processor && typeof processor === 'object') {
    processor[HOOK_ACTIVE_HANDLER] = handler;

    if (typeof processor._flushPresent === 'function' && !processor[HOOK_ORIG_FLUSH_PRESENT]) {
      const origFlushPresent = processor._flushPresent;
      processor[HOOK_ORIG_FLUSH_PRESENT] = origFlushPresent;
      processor._flushPresent = function hardenedFlushPresent() {
        const activeHandler = this[HOOK_ACTIVE_HANDLER];
        if (activeHandler && typeof activeHandler._preparePassCommandsForFlush === 'function') {
          activeHandler._preparePassCommandsForFlush();
        }
        return origFlushPresent.apply(this, arguments);
      };
    }

    if (
      typeof processor._handleCreateComputePipeline === 'function' &&
      !processor[HOOK_ORIG_CREATE_COMPUTE_PIPELINE]
    ) {
      const origCreateComputePipeline = processor._handleCreateComputePipeline;
      processor[HOOK_ORIG_CREATE_COMPUTE_PIPELINE] = origCreateComputePipeline;
      processor._handleCreateComputePipeline = function hardenedHandleCreateComputePipeline(
        view,
        payloadOffset
      ) {
        const activeHandler = this[HOOK_ACTIVE_HANDLER];
        if (activeHandler && typeof activeHandler._handleV1CreateComputePipeline === 'function') {
          activeHandler._handleV1CreateComputePipeline(origCreateComputePipeline, view, payloadOffset);
          return;
        }
        origCreateComputePipeline.call(this, view, payloadOffset);
      };
    }
  }

  return handler;
}

const exportedApi = {
  RenderStatePackets,
  installRenderStatePackets,
  createRenderStateScratch,
  decodeViewportPacket,
  decodeScissorPacket,
  decodeBlendConstantsPacket,
  decodeStencilRefPacket,
  decodePrimitiveTopologyPacket,
  decodeBlendComponent,
  decodeStencilFace,
  decodeSetBindGroup2Packet,
  decodeSampler2Packet,
  clampViewportToTarget,
  clampScissorToTarget,
  decodeRenderPipelineKey,
  decodeBeginRenderPass,
  decodeTextureViewDesc,
  decodeBindGroupLayoutEntry,
  decodeCreateTexture2,
  decodeCopyTexturePacket,
  decodeClearTexturePacket,
  sanitizeTextureDescriptor,
  sanitizeColorTargetBlendState,
  sanitizeRenderPassAttachments,
  getColorAttachmentByteCost,
  computeColorAttachmentBytesPerSample,
  isDestroyedAttachmentView,
  getEffectiveViewFormat,
  sanitizeSamplerDescriptor,
  validateIndirectCommand,
  validateComputeDispatch,
  getMaxComputeWorkgroupsPerDimension,
  deviceHasFeature,
  isBcCompressedFormat,
  isSrgbTextureFormat,
  getSrgbSiblingFormat,
  isViewFormatCompatible,
  resolveCompatibleViewFormats,
  hasDepthAspect,
  hasStencilAspect,
  isDepthOrStencilTextureFormat,
  isFloat32TextureFormat,
  isIntegerTextureFormat,
  isBlendableTextureFormat,
  isStorageBindingSupported,
  resolveStorageTextureFormat,
  isRenderAttachmentSupported,
  isMultisampleSupported,
  resolveTextureSampleType,
  resolveEffectiveViewFormat,
  isTextureSampleTypeCompatible,
  isStorageAccessCompatible,
  computeMaxMipLevels,
  resolveShaderEntryPoint,
  findWgslStageEntryPoints,
  parseWgslFragmentOutputLocations,
  parseWgslGroup0Bindings,
  isExplicitLayoutCompatibleWithWgsl,
  validateVertexBufferLayouts,
  GPU_BUFFER_USAGE_INDEX,
  GPU_BUFFER_USAGE_INDIRECT,
  DEFAULT_ENTRY_POINTS,
  DEPTH_TEXTURE_FORMATS,
  BLENDABLE_CORE_FORMATS,
  VERTEX_FORMAT_BYTE_SIZES,
  V2_OPCODES,
  OPCODE_COPY_TEXTURE,
  COPY_TEXTURE_PAYLOAD_BYTES,
  OPCODE_CLEAR_TEXTURE,
  CLEAR_TEXTURE_PAYLOAD_BYTES,
  SWAPCHAIN_TEXTURE_ID,
  BINDING_ARRAYS_LAYOUT_FLAG,
  BINDING_ARRAYS_BG_FLAG,
  RT_ARENA_GROUP_INDEX,
  RT_ARENA_BINDING_MIN,
  RT_ARENA_BINDING_MAX,
  TEXTURE_FORMAT_NAMES,
  TEXTURE_DIMENSION_NAMES,
  VERTEX_FORMAT_NAMES,
  BLEND_FACTOR_NAMES,
  BLEND_OPERATION_NAMES,
  COMPARE_FUNCTION_NAMES,
  STENCIL_OPERATION_NAMES,
  CULL_MODE_NAMES,
  FRONT_FACE_NAMES,
  PRIMITIVE_TOPOLOGY_NAMES,
  INDEX_FORMAT_NAMES,
  VERTEX_STEP_MODE_NAMES,
  LOAD_OP_NAMES,
  STORE_OP_NAMES,
  TEXTURE_ASPECT_NAMES,
  VIEW_DIMENSION_NAMES,
};

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6RenderState = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6RenderState = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
