'use strict';

// O(1) kind-masked DestroyResource router for ABI v2 RenderStatePackets resources (#2419).
// Routes each DestroyResource(id, kindMask) strictly to the maps/invalidation helpers
// relevant to the resource's recorded ResourceKindIndex bitmask, avoiding ~22 unfiltered
// Map probes and preventing transient GPUBindGroup/pipeline destroys from thrashing
// processor._resourceMutationEpoch.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6V2ResourceDestroyRouter) and Node.js CommonJS (module.exports).

(function (root) {
  const KIND_NONE = 0;
  const KIND_BUFFER = 1 << 0; // 1
  const KIND_TEXTURE = 1 << 1; // 2
  const KIND_SAMPLER = 1 << 2; // 4
  const KIND_BIND_GROUP = 1 << 3; // 8
  const KIND_BIND_GROUP_LAYOUT = 1 << 4; // 16
  const KIND_RENDER_PIPELINE = 1 << 5; // 32
  const KIND_SHADER_MODULE = 1 << 6; // 64
  const KIND_VIEW = 1 << 9; // 512
  const KIND_COMPUTE_PIPELINE = 1 << 11; // 2048
  const KIND_PIPELINE_LAYOUT = 1 << 12; // 4096
  const KIND_PENDING_RANGED_PIPELINE = 1 << 13; // 8192

  const KIND_ANY_TEXTURE = KIND_TEXTURE | KIND_VIEW;
  const KIND_ANY_RENDER_PIPELINE = KIND_RENDER_PIPELINE | KIND_PENDING_RANGED_PIPELINE;
  const KIND_ANY_COMPUTE_PIPELINE = KIND_COMPUTE_PIPELINE | KIND_PENDING_RANGED_PIPELINE;
  const KIND_ANY_PIPELINE = KIND_RENDER_PIPELINE | KIND_COMPUTE_PIPELINE | KIND_PENDING_RANGED_PIPELINE;
  // Only resources that can be referenced as an entry/layout inside another GPUBindGroup
  // can invalidate live bind groups or require a _resourceMutationEpoch bump on destroy.
  const KIND_BG_ENTRY_RESOURCE =
    KIND_BUFFER | KIND_TEXTURE | KIND_VIEW | KIND_SAMPLER | KIND_BIND_GROUP_LAYOUT;
  const KIND_PRESENTX_RESOURCE =
    KIND_ANY_TEXTURE | KIND_SAMPLER | KIND_BIND_GROUP_LAYOUT | KIND_ANY_PIPELINE;
  const KIND_DIAGNOSTICS_RESOURCE = KIND_BIND_GROUP | KIND_ANY_PIPELINE;
  const KIND_ALL = 0xffff;

  function resolveKindIndexMod() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceKindIndex) return globalThis.PlayGta6ResourceKindIndex;
    if (root && root.PlayGta6ResourceKindIndex) return root.PlayGta6ResourceKindIndex;
    if (typeof require === 'function') {
      try { return require('./resource_kind_index.js'); } catch (_) {}
    }
    return null;
  }

  function resolveLayoutCodecMod() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutCodec) return globalThis.PlayGta6BindGroupLayoutCodec;
    if (root && root.PlayGta6BindGroupLayoutCodec) return root.PlayGta6BindGroupLayoutCodec;
    return null;
  }

  function normalizeDestroyKindMask(kindMask) {
    if (typeof kindMask !== 'number') return KIND_ALL;
    const masked = kindMask & 0xffff;
    return masked !== 0 ? masked : KIND_ALL;
  }

  function shouldBumpEpochOnDestroy(mask, fallback) {
    return Boolean(fallback) || (normalizeDestroyKindMask(mask) & KIND_BG_ENTRY_RESOURCE) !== 0;
  }

  function markV2ResourceKind(processor, id, kindMask) {
    if (!processor || typeof processor !== 'object' || typeof id !== 'number' || id < 0) return;
    let idx = processor._resourceKindIndex;
    if (!idx) {
      const mod = resolveKindIndexMod();
      if (!mod || typeof mod.getOrCreateProcessorKindIndex !== 'function') return;
      idx = mod.getOrCreateProcessorKindIndex(processor);
    }
    if (idx) idx.mark(id, kindMask);
  }

  function destroyV2Resource(handler, id, kindMask, deps) {
    if (!handler) return;
    const mask = normalizeDestroyKindMask(kindMask);
    const proc = handler.processor || null;

    if (proc && proc._bgTrace) {
      proc._bgTrace.noteDestroy(id, proc);
      proc._bgTrace.noteObjectDestroy(id, proc);
    }

    if ((mask & KIND_BIND_GROUP_LAYOUT) !== 0) handler.bindGroupLayouts.delete(id);

    if ((mask & KIND_PIPELINE_LAYOUT) !== 0) {
      handler.pipelineLayouts.delete(id);
      handler.pipelineLayoutMeta.delete(id);
    }

    if ((mask & KIND_ANY_COMPUTE_PIPELINE) !== 0) {
      handler.computePipelineMeta.delete(id);
      const pendingComputeTok = handler.pendingAsyncComputePipelines.get(id);
      if (pendingComputeTok) {
        handler.pendingAsyncComputePipelines.delete(id);
        if (proc && typeof proc._unpinShaderModuleIds === 'function') {
          proc._unpinShaderModuleIds(pendingComputeTok.shaderIdA, pendingComputeTok.shaderIdB);
        }
      }
      handler._invalidateRemappedBindGroupsForPipeline(id, true);
    }

    if ((mask & KIND_ANY_RENDER_PIPELINE) !== 0) {
      handler.renderPipelineAutoLayoutMeta.delete(id);
      const pendingRenderTok = handler.pendingAsyncRenderPipelines.get(id);
      if (pendingRenderTok) {
        handler.pendingAsyncRenderPipelines.delete(id);
        if (proc && typeof proc._unpinShaderModuleIds === 'function') {
          proc._unpinShaderModuleIds(pendingRenderTok.shaderIdA, pendingRenderTok.shaderIdB);
        }
      }
      handler._invalidateRemappedBindGroupsForPipeline(id, false);
      if (proc && proc._pipelineMeta && typeof proc._pipelineMeta.delete === 'function') {
        proc._pipelineMeta.delete(id);
      }
    }

    const isBindGroup = (mask & KIND_BIND_GROUP) !== 0;
    const isBgEntryResource = (mask & KIND_BG_ENTRY_RESOURCE) !== 0;

    if (isBindGroup) handler.bindGroupDescriptors.delete(id);
    if ((mask & KIND_SAMPLER) !== 0) handler.samplerMeta.delete(id);

    if (isBindGroup || isBgEntryResource) {
      let invBgOnly = deps && deps.invalidateRemappedBindGroupsForBindGroupOnly;
      let invResOnly = deps && deps.invalidateRemappedBindGroupsForResourceOnly;
      if (typeof invBgOnly !== 'function' || typeof invResOnly !== 'function') {
        const layoutCodec = resolveLayoutCodecMod();
        if (layoutCodec) {
          if (typeof invBgOnly !== 'function') invBgOnly = layoutCodec.invalidateRemappedBindGroupsForBindGroupOnly;
          if (typeof invResOnly !== 'function') invResOnly = layoutCodec.invalidateRemappedBindGroupsForResourceOnly;
        }
      }
      if (isBindGroup) {
        if (typeof invBgOnly === 'function') invBgOnly(handler, id);
        else if (!isBgEntryResource) handler._invalidateRemappedBindGroupsForBindGroup(id);
      }
      if (isBgEntryResource) {
        if (typeof invResOnly === 'function') invResOnly(handler, id);
        else handler._invalidateRemappedBindGroupsForBindGroup(id);
        if (handler._v2BindGroupDedupCache) handler._v2BindGroupDedupCache.invalidateResource(id);
      }
    }

    if ((mask & KIND_BUFFER) !== 0) handler.invalidatePaddedBuffersForSource(id);
    if ((mask & KIND_PRESENTX_RESOURCE) !== 0) handler._invalidatePresentXCacheForResource(id);

    if ((mask & KIND_ANY_TEXTURE) !== 0) {
      const wasTrackedTexture =
        handler.textureMeta.has(id) ||
        handler.textureViews.has(id) ||
        handler._textureViewOwners.has(id) ||
        handler._textureGenerations.has(id) ||
        Boolean(proc && proc.textures && proc.textures.has(id)) ||
        Boolean(proc && proc._textureMeta && proc._textureMeta.has(id));
      if (wasTrackedTexture) handler._bumpTextureGeneration(id);
      const prevOwner = handler._textureViewOwners.get(id);
      if (prevOwner) {
        handler._textureViewWeakCache.delete(prevOwner);
        handler._textureViewOwners.delete(id);
      }
      const liveTex = proc && proc.textures ? proc.textures.get(id) : null;
      if (liveTex && liveTex !== prevOwner) handler._textureViewWeakCache.delete(liveTex);
      handler.textureViews.delete(id);
      handler.textureMeta.delete(id);
    }

    if (
      (mask & KIND_DIAGNOSTICS_RESOURCE) !== 0 &&
      proc &&
      proc._diagnosticsTracker &&
      typeof proc._diagnosticsTracker.removeResource === 'function'
    ) {
      proc._diagnosticsTracker.removeResource(id);
    }

    const preflightMod = deps && deps.passFlushPreflightMod ? deps.passFlushPreflightMod : null;
    if (preflightMod && proc && proc._passCommands && proc._passCommands.length > 0) {
      preflightMod.markFramePreflightDirty(proc, preflightMod.PREFLIGHT_FLAG_RESOURCE_MUTATED);
    }
  }

  const api = Object.freeze({
    KIND_NONE, KIND_BUFFER, KIND_TEXTURE, KIND_SAMPLER, KIND_BIND_GROUP,
    KIND_BIND_GROUP_LAYOUT, KIND_RENDER_PIPELINE, KIND_SHADER_MODULE, KIND_VIEW,
    KIND_COMPUTE_PIPELINE, KIND_PIPELINE_LAYOUT, KIND_PENDING_RANGED_PIPELINE,
    KIND_ANY_TEXTURE, KIND_ANY_RENDER_PIPELINE, KIND_ANY_COMPUTE_PIPELINE,
    KIND_ANY_PIPELINE, KIND_BG_ENTRY_RESOURCE, KIND_PRESENTX_RESOURCE,
    KIND_DIAGNOSTICS_RESOURCE, KIND_ALL,
    normalizeDestroyKindMask, shouldBumpEpochOnDestroy, markV2ResourceKind, destroyV2Resource,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6V2ResourceDestroyRouter = api;
  if (root && typeof root === 'object') root.PlayGta6V2ResourceDestroyRouter = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
