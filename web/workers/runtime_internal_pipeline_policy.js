'use strict';

// Synchronous compile policy for small runtime/bridge-synthesized inline compute pipelines
// (indirect_clamp, indirect_constants, ro_pack_copy, uav_clear, copy_compute, st_spill) (#2419).
// Guest shaders come from the shader pack (source === 'pack') or fallbacks and continue to
// compile asynchronously through AsyncPipelineCache.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6RuntimeInternalPipelinePolicy)
// and Node CommonJS (module.exports) compatible; zero leaked top-level lexical bindings.
(function (root) {
  if (root && typeof root === 'object' && root.PlayGta6RuntimeInternalPipelinePolicy) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6RuntimeInternalPipelinePolicy;
    }
    return;
  }

  const MAX_SYNC_INLINE_COMPUTE_WGSL_BYTES = 16384;
  const MIN_BRIDGE_GROUP0_BINDINGS = 2;

  // Zero-alloc scalar lookup of the uncompacted WGSL byte length for a shaderModules entry.
  function resolveInlineComputeWgslBytes(csEntry) {
    if (!csEntry || typeof csEntry !== 'object') return -1;
    const wb = csEntry.wgslBytes;
    if (typeof wb === 'number' && Number.isFinite(wb) && wb > 0) return Math.floor(wb);
    const wl = csEntry.wgslLength;
    if (typeof wl === 'number' && Number.isFinite(wl) && wl > 0) return Math.floor(wl);
    const cwb = csEntry._compiledWgslBytes;
    if (typeof cwb === 'number' && Number.isFinite(cwb) && cwb > 0) return Math.floor(cwb);
    const mod = csEntry.module;
    if (mod && typeof mod === 'object') {
      const tag = mod.__pg6Shader;
      if (tag && typeof tag.bytes === 'number' && Number.isFinite(tag.bytes) && tag.bytes > 0) {
        return Math.floor(tag.bytes);
      }
    }
    const cl = csEntry.codeLen;
    if (typeof cl === 'number' && Number.isFinite(cl) && cl > 0) return Math.floor(cl);
    if (typeof csEntry.code === 'string' && csEntry.code.length > 0 && csEntry._wasCompacted !== true) {
      return csEntry.code.length;
    }
    return -1;
  }

  // Returns true when `csEntry` is a small bridge/runtime-synthesized inline compute shader
  // (<= 16 KiB) with an explicit single-group bridge layout (>= 2 @group(0) bindings) that
  // must compile synchronously so immediately following DispatchIndirect / DrawIndirect /
  // ro_pack / uav_clear / st_spill dispatches are never skipped.
  function shouldCompileComputePipelineSync(handler, csEntry, csId, layoutId) {
    if (!csEntry || typeof csEntry !== 'object') return false;
    if (csEntry.source !== 'inline') return false;
    if (csEntry.pendingRanged === true || csEntry.lazyRanged != null) return false;
    if (csEntry.oversizedFallback === true) return false;
    if (handler && typeof handler === 'object') {
      const proc = handler.processor;
      if (proc && proc._disableSyncInternalComputePipelines === true) return false;
      if (handler.device && typeof handler.device.createComputePipeline !== 'function') {
        return false;
      }
      if (handler.pipelineLayoutMeta instanceof Map) {
        if (!(layoutId > 0)) return false;
        const layoutMeta = handler.pipelineLayoutMeta.get(layoutId);
        if (!layoutMeta || layoutMeta.isSingleGroup0 !== true) return false;
        const entries = layoutMeta.group0Entries;
        if (!Array.isArray(entries) || entries.length < MIN_BRIDGE_GROUP0_BINDINGS) {
          return false;
        }
      }
    }
    const wgslBytes = resolveInlineComputeWgslBytes(csEntry);
    return wgslBytes > 0 && wgslBytes <= MAX_SYNC_INLINE_COMPUTE_WGSL_BYTES;
  }

  // Compiles an internal compute pipeline synchronously with clean fallback to `layout: 'auto'`
  // if the explicit pipeline layout throws on the target GPU/Dawn implementation.
  function compileComputePipelineSyncWithFallback(handler, id, layoutId, descriptor, info) {
    let pipeline;
    let usedFallback = false;
    try {
      pipeline = handler.device.createComputePipeline(descriptor);
    } catch (err) {
      if (!info.autoLayoutRemap && descriptor && descriptor.layout !== 'auto') {
        try {
          pipeline = handler.device.createComputePipeline({ ...descriptor, layout: 'auto' });
          usedFallback = true;
        } catch (fallbackErr) {
          err = fallbackErr;
        }
      }
      if (!pipeline) {
        handler._packetError = `compute pipeline ${id}: ${String(
          err && err.message ? err.message : err
        )}`;
        if (handler.processor && typeof handler.processor._evictColdShaderModules === 'function') {
          handler.processor._evictColdShaderModules();
        }
        return false;
      }
    }
    if (usedFallback && typeof handler._recordTelemetryWarningOnce === 'function') {
      handler._recordTelemetryWarningOnce(
        `sync-auto-layout:compute:${id}:${layoutId}`,
        `compute pipeline ${id}: explicit layout ${layoutId} rejected by sync compile; using layout:'auto'`
      );
    }
    const finalInfo = usedFallback ? { ...info, autoLayoutRemap: true } : info;
    handler._installComputePipeline(id, pipeline, finalInfo);
    return true;
  }

  const exportedApi = Object.freeze({
    MAX_SYNC_INLINE_COMPUTE_WGSL_BYTES,
    resolveInlineComputeWgslBytes,
    shouldCompileComputePipelineSync,
    compileComputePipelineSyncWithFallback,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6RuntimeInternalPipelinePolicy = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6RuntimeInternalPipelinePolicy = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
