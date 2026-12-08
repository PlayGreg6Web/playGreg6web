// Subresource-granular dirty tracking, fullscreen twin copy loops, and active-attachment
// exclusion helpers for TextureTwinManager (#2419).
//
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuTextureTwinsRefresh,
// idempotent double-load safe) and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuTextureTwinsRefresh) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuTextureTwinsRefresh;
    }
    return;
  }

  const MAX_TRACKED_MIPS = 32;
  const MAX_LAYER_BITSET_WORDS = 4096;
  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;

  function createDirtySubresourceState(mipLevelCount, depthOrArrayLayers, is3d) {
    const mips = typeof mipLevelCount === 'number' && Number.isFinite(mipLevelCount) && mipLevelCount >= 1
      ? Math.floor(mipLevelCount) : 1;
    const layers = typeof depthOrArrayLayers === 'number' && Number.isFinite(depthOrArrayLayers) && depthOrArrayLayers >= 1
      ? Math.floor(depthOrArrayLayers) : 1;
    const wordsPerMip = layers > 1 ? (layers + 31) >>> 5 : 0;
    const canTrackGranular = mips <= MAX_TRACKED_MIPS && (layers === 1 || mips * wordsPerMip <= MAX_LAYER_BITSET_WORDS);
    return {
      mipLevelCount: mips,
      depthOrArrayLayers: layers,
      is3d: Boolean(is3d),
      wordsPerMip,
      canTrackGranular,
      dirtyAll: true,
      dirtyMipMask: mips >= MAX_TRACKED_MIPS ? 0xffffffff : ((1 << mips) - 1) >>> 0,
      layerBits: null,
    };
  }

  function markDirtyAll(state) {
    if (!state) return;
    state.dirtyAll = true;
    state.dirtyMipMask = state.mipLevelCount >= MAX_TRACKED_MIPS ? 0xffffffff : ((1 << state.mipLevelCount) - 1) >>> 0;
  }

  function clearDirtySubresources(state) {
    if (!state) return;
    if (state.layerBits && (state.dirtyAll || state.dirtyMipMask !== 0)) state.layerBits.fill(0);
    state.dirtyAll = false;
    state.dirtyMipMask = 0;
  }

  function hasAnyDirtySubresource(state) {
    return Boolean(state && (state.dirtyAll || state.dirtyMipMask !== 0));
  }

  function markDirtySubresource(state, mipLevel, baseLayer, layerCount) {
    if (!state) return false;
    if (mipLevel === undefined || mipLevel === null || typeof mipLevel !== 'number' || !Number.isFinite(mipLevel) || mipLevel < 0) {
      markDirtyAll(state);
      return true;
    }
    const mip = Math.floor(mipLevel);
    if (mip >= state.mipLevelCount) return false;
    if (!state.canTrackGranular || mip >= MAX_TRACKED_MIPS) {
      markDirtyAll(state);
      return true;
    }
    const mipSlices = state.is3d ? (mip >= 31 ? 1 : Math.max(1, state.depthOrArrayLayers >>> mip)) : state.depthOrArrayLayers;
    let start = 0;
    let end = mipSlices;
    if (baseLayer !== undefined && baseLayer !== null) {
      if (typeof baseLayer !== 'number' || !Number.isFinite(baseLayer)) {
        markDirtyAll(state);
        return true;
      }
      start = Math.max(0, Math.floor(baseLayer));
      if (layerCount === undefined || layerCount === null) {
        end = Math.min(mipSlices, start + 1);
      } else if (typeof layerCount === 'number' && Number.isFinite(layerCount)) {
        const count = Math.floor(layerCount);
        end = Math.min(mipSlices, start + (count > 0 ? count : 1));
      }
    }
    if (start >= end) return false;
    if (state.dirtyAll) return true;
    state.dirtyMipMask = (state.dirtyMipMask | (1 << mip)) >>> 0;
    if (state.depthOrArrayLayers === 1) return true;
    let bits = state.layerBits;
    if (!bits) {
      bits = new Uint32Array(state.mipLevelCount * state.wordsPerMip);
      state.layerBits = bits;
    }
    const mipBase = mip * state.wordsPerMip;
    for (let l = start; l < end; l += 1) {
      const wIdx = mipBase + (l >>> 5);
      bits[wIdx] = (bits[wIdx] | (1 << (l & 31))) >>> 0;
    }
    return true;
  }

  function isMipDirty(state, mipLevel) {
    if (!state || state.dirtyAll) return true;
    if (mipLevel < 0 || mipLevel >= MAX_TRACKED_MIPS) return false;
    return ((state.dirtyMipMask >>> 0) & (1 << mipLevel)) !== 0;
  }

  function isSubresourceDirty(state, mipLevel, layer) {
    if (!state || state.dirtyAll) return true;
    if (mipLevel < 0 || mipLevel >= MAX_TRACKED_MIPS) return false;
    if (((state.dirtyMipMask >>> 0) & (1 << mipLevel)) === 0) return false;
    if (state.depthOrArrayLayers === 1) return layer === 0;
    const bits = state.layerBits;
    if (!bits) return false;
    const wIdx = mipLevel * state.wordsPerMip + (layer >>> 5);
    return wIdx < bits.length && ((bits[wIdx] >>> 0) & (1 << (layer & 31))) !== 0;
  }

  function isTexIdExcluded(excludeIds, texId) {
    if (!excludeIds) return false;
    if (typeof excludeIds.has === 'function') return excludeIds.has(texId);
    return Array.isArray(excludeIds) ? excludeIds.includes(texId) : false;
  }

  function hasExcludeIds(excludeIds) {
    if (!excludeIds) return false;
    if (typeof excludeIds.has === 'function') return excludeIds.size > 0;
    return Array.isArray(excludeIds) && excludeIds.length > 0;
  }

  function isEntryRefreshable(entry) {
    return Boolean(
      entry &&
        !entry.destroyed &&
        entry.sourceTexture &&
        entry.sourceTexture.destroyed !== true &&
        entry.twinTexture &&
        entry.twinTexture.destroyed !== true
    );
  }

  function finishEntryRefresh(mgr, entry, dirtyState, statKey, copied, skipped) {
    entry.twinGen = entry.writeGen;
    entry.dirty = false;
    clearDirtySubresources(dirtyState);
    if (copied > 0) {
      mgr._stats[statKey] += 1;
      mgr._stats.subresourcesRefreshed += copied;
    }
    if (skipped > 0) mgr._stats.subresourcesSkipped += skipped;
    return copied > 0;
  }

  function refresh2dSubresources(mgr, encoder, entry, pipeline, bgl, srcAspect, isDepth, dirtyState) {
    const device = mgr._device, mips = entry.mipLevelCount, slices = entry.depthOrArrayLayers;
    let copied = 0, skipped = 0;
    for (let m = 0; m < mips; m += 1) {
      if (dirtyState && !isMipDirty(dirtyState, m)) { skipped += slices; continue; }
      for (let l = 0; l < slices; l += 1) {
        if (dirtyState && !isSubresourceDirty(dirtyState, m, l)) { skipped += 1; continue; }
        const slotIdx = m * slices + l;
        let slot = mgr._copySlot(entry, slotIdx, bgl);
        if (!slot) {
          const srcDesc = srcAspect
            ? { dimension: '2d', aspect: srcAspect, baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 }
            : { dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 };
          const srcView = entry.sourceTexture.createView(srcDesc);
          const dstView = entry.twinTexture.createView({ dimension: '2d', format: entry.twinFormat, aspect: 'all', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
          const bg = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: srcView }] });
          slot = mgr._storeCopySlot(entry, slotIdx, bgl, dstView, bg);
        }
        mgr._drawTwinCopyPass(encoder, pipeline, slot, isDepth);
        copied += 1;
      }
    }
    return { copied, skipped };
  }

  function refreshColorTwinEntry(mgr, encoder, entry, pipeRec, is3d, srcAspect, statKey, clearValueZero) {
    if (!isEntryRefreshable(entry)) return false;
    const dirtyState = entry.dirtyState || null;
    if (entry.twinGen === entry.writeGen) { entry.dirty = false; clearDirtySubresources(dirtyState); return false; }
    if (!pipeRec) return false;
    const { pipeline, bgl } = pipeRec;
    if (!is3d) {
      const { copied, skipped } = refresh2dSubresources(mgr, encoder, entry, pipeline, bgl, srcAspect, false, dirtyState);
      return finishEntryRefresh(mgr, entry, dirtyState, statKey, copied, skipped);
    }
    const device = mgr._device, mips = entry.mipLevelCount;
    let copied = 0, skipped = 0;
    for (let m = 0; m < mips; m += 1) {
      const slices = Math.max(1, entry.depthOrArrayLayers >>> m);
      if (dirtyState && !isMipDirty(dirtyState, m)) { skipped += slices; continue; }
      let slot = null;
      for (let l = 0; l < slices; l += 1) {
        if (dirtyState && !isSubresourceDirty(dirtyState, m, l)) { skipped += 1; continue; }
        if (!slot) {
          slot = mgr._copySlot(entry, m, bgl);
          if (!slot) {
            const srcView = entry.sourceTexture.createView({ dimension: '3d', baseMipLevel: m, mipLevelCount: 1 });
            const dstView = entry.twinTexture.createView({ dimension: '3d', format: entry.twinFormat, aspect: 'all', baseMipLevel: m, mipLevelCount: 1 });
            const bg = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: srcView }] });
            slot = mgr._storeCopySlot(entry, m, bgl, dstView, bg);
          }
        }
        const pass = encoder.beginRenderPass({ colorAttachments: [{ view: slot.dstView, depthSlice: l, loadOp: 'clear', storeOp: 'store', clearValue: clearValueZero }] });
        if (pass) { pass.setPipeline(pipeline); pass.setBindGroup(0, slot.bg); pass.draw(3, 1, 0, l); pass.end(); }
        copied += 1;
      }
    }
    return finishEntryRefresh(mgr, entry, dirtyState, statKey, copied, skipped);
  }

  function refreshFloatDepthEntry(mgr, encoder, entry) {
    if (!isEntryRefreshable(entry)) return false;
    const dirtyState = entry.dirtyState || null;
    if (entry.twinGen === entry.writeGen) {
      entry.dirty = false;
      clearDirtySubresources(dirtyState);
      return false;
    }
    const pipeRec = mgr._getFloatDepthCopyPipeline();
    if (!pipeRec) return false;
    const { copied, skipped } = refresh2dSubresources(mgr, encoder, entry, pipeRec.pipeline, pipeRec.bgl, null, true, dirtyState);
    return finishEntryRefresh(mgr, entry, dirtyState, 'floatDepthTwinCopies', copied, skipped);
  }

  function refreshPendingTwinEntries(mgr, encoder, excludeIds) {
    if (mgr._dirtyCount === 0) return 0;
    if (
      mgr._destroyed ||
      !mgr._device ||
      !encoder ||
      typeof encoder.beginRenderPass !== 'function' ||
      typeof mgr._device.createBindGroup !== 'function'
    ) {
      return 0;
    }
    const useExcludes = hasExcludeIds(excludeIds);
    let refreshed = 0;

    if (mgr._dirtyDepthIds.size > 0) {
      for (const texId of mgr._dirtyDepthIds) {
        if (useExcludes && isTexIdExcluded(excludeIds, texId)) {
          mgr._stats.excludedFromRefresh += 1;
          continue;
        }
        if (useExcludes) mgr._dirtyDepthIds.delete(texId);
        const entry = mgr._depthTwinSources.get(texId);
        if (!entry || entry.destroyed) continue;
        if (entry.sourceTexture && entry.sourceTexture.destroyed === true) {
          mgr._depthTwinSources.delete(texId);
          mgr._destroyEntry(entry, false);
          continue;
        }
        try {
          const copied = entry.kind === 'float-depth'
            ? mgr._refreshFloatDepthEntry(encoder, entry)
            : mgr._refreshDepthEntry(encoder, entry);
          if (copied) refreshed += 1;
        } catch (_) {
          entry.dirty = false;
          clearDirtySubresources(entry.dirtyState);
        }
      }
      if (!useExcludes) mgr._dirtyDepthIds.clear();
    }

    if (mgr._dirtyNormIds.size > 0) {
      for (const texId of mgr._dirtyNormIds) {
        if (useExcludes && isTexIdExcluded(excludeIds, texId)) {
          mgr._stats.excludedFromRefresh += 1;
          continue;
        }
        if (useExcludes) mgr._dirtyNormIds.delete(texId);
        const entry = mgr._normTwinSources.get(texId);
        if (!entry || entry.destroyed) continue;
        if (entry.sourceTexture && entry.sourceTexture.destroyed === true) {
          mgr._normTwinSources.delete(texId);
          mgr._destroyEntry(entry, false);
          continue;
        }
        try {
          let copied = false;
          if (entry.kind === 'uint32-float') copied = mgr._refreshUint32FloatEntry(encoder, entry);
          else if (entry.kind === 'stencil-float') copied = mgr._refreshStencilFloatEntry(encoder, entry);
          else copied = mgr._refreshNormEntry(encoder, entry);
          if (copied) refreshed += 1;
        } catch (_) {
          entry.dirty = false;
          clearDirtySubresources(entry.dirtyState);
        }
      }
      if (!useExcludes) mgr._dirtyNormIds.clear();
    }

    mgr._dirtyCount = mgr._dirtyDepthIds.size + mgr._dirtyNormIds.size;
    return refreshed;
  }

  /**
   * Collects texture IDs of writable attachments in the pending render pass that are NOT
   * referenced/sampled by any bound group in `aliasDescs`. Keeping them dirty defers the copy
   * until a pass actually samples them (100% lossless).
   */
  function collectExcludedWritableAttachmentIds(twins, descScratch, activeAtts, aliasDescs, outSet) {
    if (!outSet || !twins || twins.dirtyCount === 0) return null;
    outSet.clear();
    const texObjToId = twins._texObjToId || null;
    const addWritable = (texId, texObj) => {
      if (Number.isInteger(texId) && texId > 0 && texId !== SWAPCHAIN_TEXTURE_ID) {
        outSet.add(texId);
      } else if (texObj && texObjToId) {
        const mapped = texObjToId.get(texObj);
        if (mapped > 0 && mapped !== SWAPCHAIN_TEXTURE_ID) outSet.add(mapped);
      }
    };

    if (Array.isArray(activeAtts) && activeAtts.length > 0) {
      for (let i = 0; i < activeAtts.length; i += 1) {
        const a = activeAtts[i];
        if (a && (a.isColor || a.writableDepth || a.writableStencil)) addWritable(a.textureId, a.texture);
      }
    } else if (descScratch && descScratch.desc) {
      const colors = descScratch.desc.colorAttachments;
      const colorMeta = descScratch.colorMeta;
      if (Array.isArray(colors)) {
        for (let i = 0; i < colors.length; i += 1) {
          const c = colors[i];
          if (!c || !c.view) continue;
          const cm = colorMeta && i < colorMeta.length ? colorMeta[i] : null;
          addWritable(cm ? cm.textureId : c.textureId, c.view.texture);
        }
      }
      const ds = descScratch.desc.depthStencilAttachment;
      const dm = descScratch.depthMeta;
      if (ds && ds.view) {
        const writable = dm ? dm.writable : Boolean((!ds.depthReadOnly && ds.depthLoadOp !== undefined) || (!ds.stencilReadOnly && ds.stencilLoadOp !== undefined));
        if (writable) addWritable(dm ? dm.textureId : ds.textureId, ds.view.texture);
      }
    }

    if (outSet.size === 0) return null;

    if (Array.isArray(aliasDescs)) {
      const twinTexToId = twins._twinTexToId || null;
      for (let g = 0; g < aliasDescs.length && outSet.size > 0; g += 1) {
        const d = aliasDescs[g];
        const list = d ? (Array.isArray(d.entries) ? d.entries : Array.isArray(d.resources) ? d.resources : null) : null;
        if (!list) continue;
        for (let i = 0; i < list.length && outSet.size > 0; i += 1) {
          const e = list[i];
          if (!e || e.isDummy === true || e.entryUsedDummy === true) continue;
          if (Number.isInteger(e.textureId) && e.textureId > 0) outSet.delete(e.textureId);
          if (Number.isInteger(e.planeTextureId) && e.planeTextureId > 0) outSet.delete(e.planeTextureId);
          if (e.texture && texObjToId) {
            const id = texObjToId.get(e.texture);
            if (id) outSet.delete(id);
          }
          const view = e.boundResource || e.resource;
          const viewTex = view && typeof view === 'object' ? view.texture : null;
          if (viewTex) {
            if (texObjToId) {
              const srcId = texObjToId.get(viewTex);
              if (srcId) outSet.delete(srcId);
            }
            if (twinTexToId) {
              const twinId = twinTexToId.get(viewTex);
              if (twinId) outSet.delete(twinId);
            }
          }
        }
      }
    }

    return outSet.size > 0 ? outSet : null;
  }

  function markAttachmentSubresourceWritten(twins, texId, texObj, mipLevel, baseLayer, layerCount) {
    if (!twins) return;
    if (Number.isInteger(texId) && texId > 0 && texId !== SWAPCHAIN_TEXTURE_ID) {
      if (typeof twins.markTextureSubresourceWritten === 'function' && Number.isInteger(mipLevel) && mipLevel >= 0) {
        twins.markTextureSubresourceWritten(texId, mipLevel, baseLayer, layerCount);
      } else if (typeof twins.markTextureWritten === 'function') {
        twins.markTextureWritten(texId);
      }
    } else if (texObj) {
      if (typeof twins.markTextureObjectSubresourceWritten === 'function' && Number.isInteger(mipLevel) && mipLevel >= 0) {
        twins.markTextureObjectSubresourceWritten(texObj, mipLevel, baseLayer, layerCount);
      } else if (typeof twins.markTextureObjectWritten === 'function') {
        twins.markTextureObjectWritten(texObj);
      }
    }
  }

  const exportedApi = Object.freeze({
    MAX_TRACKED_MIPS,
    MAX_LAYER_BITSET_WORDS,
    createDirtySubresourceState,
    markDirtyAll,
    markDirtySubresource,
    isMipDirty,
    isSubresourceDirty,
    clearDirtySubresources,
    hasAnyDirtySubresource,
    refreshColorTwinEntry,
    refreshFloatDepthEntry,
    refreshPendingTwinEntries,
    collectExcludedWritableAttachmentIds,
    markAttachmentSubresourceWritten,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuTextureTwinsRefresh = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
