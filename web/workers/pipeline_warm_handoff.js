'use strict';

// Synchronous zero-skip warm-list handoff & lazyRanged pack-hash dedupe helpers for
// web/workers/pipeline_packet_codec.js (#2419).
//
// UMD: classic Web Workers (importScripts -> globalThis.PlayGta6PipelineWarmHandoff)
// and Node CommonJS (module.exports), with zero leaked top-level lexical bindings.
(function initPlayGta6PipelineWarmHandoff(root) {
  function normalizePackKey(value) {
    let hex =
      typeof value === 'bigint'
        ? value.toString(16)
        : typeof value === 'string'
          ? value.trim().toLowerCase()
          : '';
    if (hex.startsWith('0x')) hex = hex.slice(2);
    if (!/^[0-9a-f]{1,16}$/.test(hex) || /^0+$/.test(hex)) return null;
    return hex.padStart(16, '0');
  }

  function getWarmListForHandler(handler) {
    if (!handler || typeof handler !== 'object') return null;
    const dev = handler.device;
    const fromDev = dev && typeof dev === 'object' ? dev.__playgta6WarmList : null;
    if (fromDev && typeof fromDev.tryAcquireBuiltPipeline === 'function') {
      return fromDev;
    }
    const proc = handler.processor;
    const fromProc = proc && typeof proc === 'object' ? proc._pipelineWarmList : null;
    if (fromProc && typeof fromProc.tryAcquireBuiltPipeline === 'function') {
      return fromProc;
    }
    return null;
  }

  function hasBuiltStageEntry(warmList, entry) {
    if (!entry || typeof entry !== 'object') return false;
    if (entry.module && warmList._moduleInfo && typeof warmList._moduleHash === 'function') {
      const m = warmList._moduleInfo.get(entry.module);
      if (m && warmList._builtModules.has(warmList._moduleHash(m))) return true;
    }
    if (warmList._builtPackKeys && warmList._builtPackKeys.size > 0) {
      const rawPack =
        (typeof entry.resolvedHash === 'string' && entry.resolvedHash) ||
        (typeof entry.requestedHash === 'string' && entry.requestedHash) ||
        (typeof entry.hashHex === 'string' && entry.hashHex) ||
        '';
      if (rawPack) {
        const pk = normalizePackKey(rawPack);
        if (pk && warmList._builtPackKeys.has(pk)) return true;
      }
    }
    if (
      typeof entry.code === 'string' &&
      entry.code.length > 0 &&
      typeof warmList._hashModuleCode === 'function'
    ) {
      if (
        typeof entry._pg6WarmModuleHash !== 'string' ||
        entry._pg6WarmCodeLen !== entry.code.length
      ) {
        entry._pg6WarmModuleHash = warmList._hashModuleCode(entry.code);
        entry._pg6WarmCodeLen = entry.code.length;
      }
      return warmList._builtModules.has(entry._pg6WarmModuleHash);
    }
    return false;
  }

  function hasBuiltForStages(handler, entryA, entryB) {
    const warmList = getWarmListForHandler(handler);
    if (!warmList || !warmList.enabled || warmList._destroyed) return false;
    if (!warmList._device || handler.device !== warmList._device) return false;
    if (!warmList._built || warmList._built.size === 0) return false;
    if (!warmList._builtModules || warmList._builtModules.size === 0) return false;
    if (entryA && !hasBuiltStageEntry(warmList, entryA)) return false;
    if (entryB && !hasBuiltStageEntry(warmList, entryB)) return false;
    return Boolean(entryA || entryB);
  }

  function tryAcquireWarmBuilt(handler, kind, descriptor) {
    const warmList = getWarmListForHandler(handler);
    if (!warmList) return null;
    return warmList.tryAcquireBuiltPipeline(kind, descriptor, handler.device);
  }

  function clearPendingAsyncForWarmInstall(
    handler,
    asyncCache,
    kind,
    id,
    unpinTokenIfOwned,
    invalidatePassCompatibleRenderPipelines
  ) {
    const isCompute = kind === 'compute';
    const pending = isCompute
      ? handler.pendingAsyncComputePipelines
      : handler.pendingAsyncRenderPipelines;
    const prevToken = pending && typeof pending.get === 'function' ? pending.get(id) : null;
    if (prevToken && typeof unpinTokenIfOwned === 'function') {
      unpinTokenIfOwned(handler, pending, id, prevToken);
    }
    if (!isCompute && typeof invalidatePassCompatibleRenderPipelines === 'function') {
      invalidatePassCompatibleRenderPipelines(handler, id);
    }
    if (asyncCache && typeof asyncCache.delete === 'function') {
      asyncCache.delete(id);
    }
  }

  function encodeLazyRangedPackHash(entry) {
    if (
      !entry ||
      typeof entry !== 'object' ||
      !entry.lazyRanged ||
      typeof entry.lazyRanged !== 'object' ||
      entry.oversizedRejected ||
      entry.rangedFailed
    ) {
      return '';
    }
    if (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0) {
      return entry.requestedHash;
    }
    if (
      typeof entry.lazyRanged.lookupHashHex === 'string' &&
      entry.lazyRanged.lookupHashHex.length > 0
    ) {
      return entry.lazyRanged.lookupHashHex;
    }
    return '';
  }

  const api = Object.freeze({
    getWarmListForHandler,
    hasBuiltStageEntry,
    hasBuiltForStages,
    tryAcquireWarmBuilt,
    clearPendingAsyncForWarmInstall,
    encodeLazyRangedPackHash,
  });

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineWarmHandoff = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
