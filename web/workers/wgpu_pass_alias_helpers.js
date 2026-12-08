'use strict';

// Render-pass reload scratch snapshots, active attachment slot tracking,
// sibling codec/guard/resolver lookups, and bind-group alias & BGL compatibility
// helpers extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassAliasHelpers) and Node.js CommonJS (module.exports).

(function (root) {
  const BIND_RESOURCE_TYPE = Object.freeze({
    BUFFER: 0,
    TEXTURE_VIEW: 1,
    SAMPLER: 2,
  });
  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08;
  const MAX_RENDER_PASS_ATTACHMENTS = 9;
  const COMBINED_DEPTH_STENCIL_FORMATS = new Set([
    'depth24plus-stencil8',
    'depth32float-stencil8',
  ]);
  const FORCED_ASPECT_DEPTH_ONLY = Object.freeze({ aspect: 'depth-only' });
  const FORCED_ASPECT_STENCIL_ONLY = Object.freeze({ aspect: 'stencil-only' });
  const WGPU_META_BEGIN_RENDER_PASS = Object.freeze({ kind: 'beginRenderPass' });

  const SWAPCHAIN_TEX_ID = 0xffffffff;
  // Lazy resolvers for sibling helpers (zero load-time importScripts side effects).
  let cachedLayoutGuards = null;
  let cachedPassAliasResolverMod = null;
  let cachedBindGroupCodec = null;
  let cachedPipelineCodec = null;
  let cachedPassPerfHelpers = null;
  let cachedBindGroupAliasSummary = null;
  let cachedPassAliasPreflight = null;
  const _scratchV1TexOwner = { texObj: null, texId: 0 };
  const _immediateReadTexScratch = { desc: null, ps: null, count: 0, texObjs: [], texIds: [], entries: [] };

  function resolvePassAliasPreflight() {
    if (cachedPassAliasPreflight !== null) return cachedPassAliasPreflight;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) {
      return (cachedPassAliasPreflight = globalThis.PlayGta6WgpuPassAliasPreflight);
    }
    if (root && root.PlayGta6WgpuPassAliasPreflight) {
      return (cachedPassAliasPreflight = root.PlayGta6WgpuPassAliasPreflight);
    }
    if (typeof importScripts === 'function') {
      try { importScripts('./wgpu_pass_alias_preflight.js'); } catch (_) {}
      const loaded = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) || (root && root.PlayGta6WgpuPassAliasPreflight) || null;
      if (loaded) return (cachedPassAliasPreflight = loaded);
    }
    if (typeof require === 'function') {
      try { const m = require('./wgpu_pass_alias_preflight.js'); if (m) return (cachedPassAliasPreflight = m); } catch (_) {}
    }
    return null;
  }

  function resolveBindGroupAliasSummary() {
    if (cachedBindGroupAliasSummary !== null) return cachedBindGroupAliasSummary;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuBindGroupAliasSummary) {
      cachedBindGroupAliasSummary = globalThis.PlayGta6WgpuBindGroupAliasSummary;
      return cachedBindGroupAliasSummary;
    }
    if (root && root.PlayGta6WgpuBindGroupAliasSummary) {
      cachedBindGroupAliasSummary = root.PlayGta6WgpuBindGroupAliasSummary;
      return cachedBindGroupAliasSummary;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_bindgroup_alias_summary.js');
        if (mod) { cachedBindGroupAliasSummary = mod; return mod; }
      } catch (_) {}
    }
    return null;
  }

  function getAliasSummaryForDesc(desc) {
    if (!desc) return null;
    const mod = resolveBindGroupAliasSummary();
    return mod && typeof mod.getBindGroupAliasSummary === 'function' ? mod.getBindGroupAliasSummary(desc) : null;
  }

  function clearImmediateReadTexScratch() {
    const n = _immediateReadTexScratch.count;
    for (let k = 0; k < n; k += 1) { _immediateReadTexScratch.texObjs[k] = null; _immediateReadTexScratch.entries[k] = null; }
    _immediateReadTexScratch.count = 0;
    _immediateReadTexScratch.desc = null;
    _immediateReadTexScratch.ps = null;
  }

  function resolvePassPerfHelpers() {
    if (cachedPassPerfHelpers !== null) return cachedPassPerfHelpers;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassPerfHelpers) {
      cachedPassPerfHelpers = globalThis.PlayGta6WgpuPassPerfHelpers;
      return cachedPassPerfHelpers;
    }
    if (root && root.PlayGta6WgpuPassPerfHelpers) {
      cachedPassPerfHelpers = root.PlayGta6WgpuPassPerfHelpers;
      return cachedPassPerfHelpers;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_pass_perf_helpers.js');
        if (mod) {
          cachedPassPerfHelpers = mod;
          return mod;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function createRenderPassReloadScratch() {
    const colorSlots = Array.from({ length: 8 }, () => ({
      view: null,
      resolveTarget: undefined,
      loadOp: 'load',
      storeOp: 'store',
      depthSlice: undefined,
      textureId: undefined,
    }));
    const depthSlot = {
      view: null,
      depthReadOnly: undefined,
      depthLoadOp: undefined,
      depthStoreOp: undefined,
      stencilReadOnly: undefined,
      stencilLoadOp: undefined,
      stencilStoreOp: undefined,
      textureId: undefined,
    };
    const colorAttachments = [];
    const desc = {
      colorAttachments,
      depthStencilAttachment: undefined,
      occlusionQuerySet: undefined,
      maxDrawCount: undefined,
      label: undefined,
    };
    return { colorSlots, depthSlot, colorAttachments, desc };
  }

  function createRenderPassAttachmentSlot() {
    return {
      texture: null,
      textureId: 0,
      format: null,
      width: 0,
      height: 0,
      depthOrArrayLayers: 1,
      sampleCount: 1,
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
      isColor: false,
      writableDepth: false,
      writableStencil: false,
    };
  }

  function createRenderPassAttachmentPool() {
    return Array.from({ length: MAX_RENDER_PASS_ATTACHMENTS }, createRenderPassAttachmentSlot);
  }

  function clearRenderPassReloadScratch(ps) {
    if (!ps || !ps.activeRenderPassReloadScratch) return;
    const scratch = ps.activeRenderPassReloadScratch;
    scratch.colorAttachments.length = 0;
    const slots = scratch.colorSlots;
    for (let i = 0; i < slots.length; i += 1) {
      const slot = slots[i];
      slot.view = null;
      slot.resolveTarget = undefined;
      slot.depthSlice = undefined;
      slot.textureId = undefined;
    }
    const ds = scratch.depthSlot;
    ds.view = null;
    ds.depthReadOnly = undefined;
    ds.depthLoadOp = undefined;
    ds.depthStoreOp = undefined;
    ds.stencilReadOnly = undefined;
    ds.stencilLoadOp = undefined;
    ds.stencilStoreOp = undefined;
    ds.textureId = undefined;
    scratch.desc.depthStencilAttachment = undefined;
    scratch.desc.occlusionQuerySet = undefined;
    scratch.desc.maxDrawCount = undefined;
    scratch.desc.label = undefined;
  }

  function snapshotRenderPassReloadDesc(ps, descriptor) {
    if (!ps || !descriptor || typeof descriptor !== 'object') return null;
    const scratch =
      ps.activeRenderPassReloadScratch ||
      (ps.activeRenderPassReloadScratch = createRenderPassReloadScratch());
    clearRenderPassReloadScratch(ps);
    const srcColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : null;
    const dstColors = scratch.colorAttachments;
    const slots = scratch.colorSlots;
    let hasAnyAttachment = false;
    if (srcColors) {
      dstColors.length = srcColors.length;
      for (let i = 0; i < srcColors.length; i += 1) {
        const att = srcColors[i];
        if (!att || !att.view) {
          dstColors[i] = null;
          continue;
        }
        hasAnyAttachment = true;
        let slot = i < slots.length ? slots[i] : null;
        if (!slot) {
          slot = {
            view: null,
            resolveTarget: undefined,
            loadOp: 'load',
            storeOp: 'store',
            depthSlice: undefined,
            textureId: undefined,
          };
          slots.push(slot);
        }
        slot.view = att.view;
        slot.resolveTarget = att.resolveTarget;
        slot.loadOp = 'load';
        slot.storeOp = att.storeOp === 'discard' || att.storeOp === 'store' ? att.storeOp : 'store';
        slot.depthSlice = att.depthSlice;
        slot.textureId = att.textureId;
        dstColors[i] = slot;
      }
    }
    const srcDs = descriptor.depthStencilAttachment;
    if (srcDs && srcDs.view) {
      hasAnyAttachment = true;
      const dstDs = scratch.depthSlot;
      dstDs.view = srcDs.view;
      dstDs.depthReadOnly = srcDs.depthReadOnly;
      dstDs.depthLoadOp = srcDs.depthLoadOp === 'clear' ? 'load' : srcDs.depthLoadOp;
      dstDs.depthStoreOp = srcDs.depthStoreOp;
      dstDs.stencilReadOnly = srcDs.stencilReadOnly;
      dstDs.stencilLoadOp = srcDs.stencilLoadOp === 'clear' ? 'load' : srcDs.stencilLoadOp;
      dstDs.stencilStoreOp = srcDs.stencilStoreOp;
      dstDs.textureId = srcDs.textureId;
      scratch.desc.depthStencilAttachment = dstDs;
    } else {
      scratch.desc.depthStencilAttachment = undefined;
    }
    if (!hasAnyAttachment) {
      clearRenderPassReloadScratch(ps);
      return null;
    }
    scratch.desc.occlusionQuerySet = descriptor.occlusionQuerySet;
    scratch.desc.maxDrawCount = descriptor.maxDrawCount;
    scratch.desc.label = typeof descriptor.label === 'string' ? descriptor.label : undefined;
    return scratch.desc;
  }

  function cloneRenderPassReloadDesc(reloadDesc) {
    const srcColors = Array.isArray(reloadDesc.colorAttachments) ? reloadDesc.colorAttachments : [];
    const colorAttachments = new Array(srcColors.length);
    for (let i = 0; i < srcColors.length; i += 1) {
      const att = srcColors[i];
      if (!att || !att.view) {
        colorAttachments[i] = null;
        continue;
      }
      const copy = {
        view: att.view,
        loadOp: 'load',
        storeOp: att.storeOp === 'discard' || att.storeOp === 'store' ? att.storeOp : 'store',
      };
      if (att.resolveTarget !== undefined) copy.resolveTarget = att.resolveTarget;
      if (att.depthSlice !== undefined) copy.depthSlice = att.depthSlice;
      if (att.textureId !== undefined) copy.textureId = att.textureId;
      colorAttachments[i] = copy;
    }
    const out = { colorAttachments };
    if (reloadDesc.label !== undefined) out.label = reloadDesc.label;
    if (reloadDesc.occlusionQuerySet !== undefined) out.occlusionQuerySet = reloadDesc.occlusionQuerySet;
    if (reloadDesc.maxDrawCount !== undefined) out.maxDrawCount = reloadDesc.maxDrawCount;
    const srcDs = reloadDesc.depthStencilAttachment;
    if (srcDs && srcDs.view) {
      const ds = { view: srcDs.view };
      if (srcDs.depthReadOnly !== undefined) ds.depthReadOnly = srcDs.depthReadOnly;
      if (srcDs.depthLoadOp !== undefined) {
        ds.depthLoadOp = srcDs.depthLoadOp === 'clear' ? 'load' : srcDs.depthLoadOp;
      }
      if (srcDs.depthStoreOp !== undefined) ds.depthStoreOp = srcDs.depthStoreOp;
      if (srcDs.stencilReadOnly !== undefined) ds.stencilReadOnly = srcDs.stencilReadOnly;
      if (srcDs.stencilLoadOp !== undefined) {
        ds.stencilLoadOp = srcDs.stencilLoadOp === 'clear' ? 'load' : srcDs.stencilLoadOp;
      }
      if (srcDs.stencilStoreOp !== undefined) ds.stencilStoreOp = srcDs.stencilStoreOp;
      if (srcDs.textureId !== undefined) ds.textureId = srcDs.textureId;
      out.depthStencilAttachment = ds;
    }
    return out;
  }

  function clearRenderPassUsageTracking(ps) {
    if (!ps) return;
    if (ps.renderPassReadTex && ps.renderPassReadTex.size > 0) ps.renderPassReadTex.clear();
    if (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) ps.renderPassWriteTex.clear();
    if (ps.renderPassReadBuf && ps.renderPassReadBuf.size > 0) ps.renderPassReadBuf.clear();
    if (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0) ps.renderPassWriteBuf.clear();
    const pf = resolvePassAliasPreflight();
    if (pf) pf.clearRenderPassTexSubresourceTracking(ps);
  }

  function clearActiveRenderPassAttachments(ps) {
    if (!ps) return;
    const atts = ps.activeRenderPassAttachments;
    if (Array.isArray(atts)) {
      atts.length = 0;
    }
    const pool = ps.activeRenderPassAttachmentPool;
    if (Array.isArray(pool)) {
      for (let i = 0; i < pool.length; i += 1) {
        const slot = pool[i];
        if (slot) {
          slot.texture = null;
          slot.textureId = 0;
          slot.format = null;
          slot.width = 0;
          slot.height = 0;
          slot.depthOrArrayLayers = 1;
          slot.sampleCount = 1;
          slot.baseMipLevel = 0;
          slot.mipLevelCount = 1;
          slot.baseArrayLayer = 0;
          slot.arrayLayerCount = 1;
          slot.isColor = false;
          slot.writableDepth = false;
          slot.writableStencil = false;
        }
      }
    }
  }

  function formatHasDepthAspect(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0) return true;
    return fmt !== 'stencil8';
  }

  function formatHasStencilAspect(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0) return false;
    return (
      fmt === 'stencil8' ||
      fmt === 'depth24plus-stencil8' ||
      fmt === 'depth32float-stencil8'
    );
  }

  function fillRenderPassAttachmentSlot(
    slot,
    processor,
    ps,
    texMetaMap,
    swapFmt,
    att,
    isColor,
    explicitTextureId,
    explicitViewDesc
  ) {
    let texId = 0;
    if (Number.isInteger(explicitTextureId) && explicitTextureId > 0) {
      texId = explicitTextureId;
    } else if (att && Number.isInteger(att.textureId) && att.textureId > 0) {
      texId = att.textureId;
    } else if (att && att.view && Number.isInteger(att.view.textureId) && att.view.textureId > 0) {
      texId = att.view.textureId;
    }
    let texObj = null;
    if (att && att.texture && typeof att.texture === 'object') {
      texObj = att.texture;
    } else if (att && att.view && att.view.texture && typeof att.view.texture === 'object') {
      texObj = att.view.texture;
    } else if (texId === SWAPCHAIN_TEXTURE_ID) {
      texObj = ps ? ps.swapchainTexture || null : null;
    } else if (texId > 0 && processor && processor.textures) {
      texObj = processor.textures.get(texId) || null;
    }
    const isSwap = Boolean(
      texId === SWAPCHAIN_TEXTURE_ID ||
        (ps && ps.swapchainTexture && texObj === ps.swapchainTexture)
    );
    const tm = !isSwap && texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null;
    const vd =
      explicitViewDesc ||
      (att && att.viewDesc) ||
      (att && att.view && att.view.viewDesc) ||
      (att && att.view && att.view.desc) ||
      (att && att.view) ||
      null;
    const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;

    const fmt =
      (att && typeof att.format === 'string' && att.format) ||
      (vd && typeof vd.format === 'string' && vd.format) ||
      (tm && typeof tm.format === 'string' && tm.format) ||
      (texObj && typeof texObj.format === 'string' && texObj.format) ||
      (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format) ||
      (isSwap ? swapFmt : null);

    const width =
      (att && typeof att.width === 'number' && att.width >= 1 && Math.floor(att.width)) ||
      (tm && typeof tm.width === 'number' && tm.width >= 1 && Math.floor(tm.width)) ||
      (texObj && typeof texObj.width === 'number' && texObj.width >= 1 && Math.floor(texObj.width)) ||
      (descSize && typeof descSize.width === 'number' && descSize.width >= 1 && Math.floor(descSize.width)) ||
      0;
    const height =
      (att && typeof att.height === 'number' && att.height >= 1 && Math.floor(att.height)) ||
      (tm && typeof tm.height === 'number' && tm.height >= 1 && Math.floor(tm.height)) ||
      (texObj && typeof texObj.height === 'number' && texObj.height >= 1 && Math.floor(texObj.height)) ||
      (descSize && typeof descSize.height === 'number' && descSize.height >= 1 && Math.floor(descSize.height)) ||
      0;
    const depthOrArrayLayers =
      (att && typeof att.depthOrArrayLayers === 'number' && att.depthOrArrayLayers >= 1 && Math.floor(att.depthOrArrayLayers)) ||
      (tm && typeof tm.depthOrArrayLayers === 'number' && tm.depthOrArrayLayers >= 1 && Math.floor(tm.depthOrArrayLayers)) ||
      (texObj && typeof texObj.depthOrArrayLayers === 'number' && texObj.depthOrArrayLayers >= 1 && Math.floor(texObj.depthOrArrayLayers)) ||
      (descSize && typeof descSize.depthOrArrayLayers === 'number' && descSize.depthOrArrayLayers >= 1 && Math.floor(descSize.depthOrArrayLayers)) ||
      1;
    const sampleCount =
      (att && typeof att.sampleCount === 'number' && att.sampleCount >= 1 && Math.floor(att.sampleCount)) ||
      (tm && typeof tm.sampleCount === 'number' && tm.sampleCount >= 1 && Math.floor(tm.sampleCount)) ||
      (texObj && typeof texObj.sampleCount === 'number' && texObj.sampleCount >= 1 && Math.floor(texObj.sampleCount)) ||
      (texObj && texObj.desc && typeof texObj.desc.sampleCount === 'number' && texObj.desc.sampleCount >= 1 && Math.floor(texObj.desc.sampleCount)) ||
      1;
    const baseMipLevel =
      att && typeof att.baseMipLevel === 'number' && att.baseMipLevel >= 0
        ? Math.floor(att.baseMipLevel)
        : vd && typeof vd.baseMipLevel === 'number' && vd.baseMipLevel >= 0
          ? Math.floor(vd.baseMipLevel)
          : 0;
    const mipLevelCount =
      att && typeof att.mipLevelCount === 'number' && att.mipLevelCount >= 1
        ? Math.floor(att.mipLevelCount)
        : vd && typeof vd.mipLevelCount === 'number' && vd.mipLevelCount >= 1
          ? Math.floor(vd.mipLevelCount)
          : 1;
    const baseArrayLayer =
      att && typeof att.baseArrayLayer === 'number' && att.baseArrayLayer >= 0
        ? Math.floor(att.baseArrayLayer)
        : vd && typeof vd.baseArrayLayer === 'number' && vd.baseArrayLayer >= 0
          ? Math.floor(vd.baseArrayLayer)
          : 0;
    const arrayLayerCount =
      att && typeof att.arrayLayerCount === 'number' && att.arrayLayerCount >= 1
        ? Math.floor(att.arrayLayerCount)
        : vd && typeof vd.arrayLayerCount === 'number' && vd.arrayLayerCount >= 1
          ? Math.floor(vd.arrayLayerCount)
          : 1;

    slot.texture = texObj;
    slot.textureId = texId;
    slot.format = fmt;
    slot.width = width;
    slot.height = height;
    slot.depthOrArrayLayers = depthOrArrayLayers;
    slot.sampleCount = sampleCount;
    slot.baseMipLevel = baseMipLevel;
    slot.mipLevelCount = mipLevelCount;
    slot.baseArrayLayer = baseArrayLayer;
    slot.arrayLayerCount = arrayLayerCount;
    slot.isColor = Boolean(isColor);
    if (isColor) {
      slot.writableDepth = false;
      slot.writableStencil = false;
    } else {
      const hasKnownFmt = typeof fmt === 'string' && fmt.length > 0;
      const hasDepth = hasKnownFmt ? formatHasDepthAspect(fmt) : true;
      const hasStencil = hasKnownFmt
        ? formatHasStencilAspect(fmt)
        : Boolean(
            att &&
              (att.stencilReadOnly === false ||
                (att.stencilLoadOp !== undefined && att.stencilLoadOp !== 0) ||
                (att.stencilStoreOp !== undefined && att.stencilStoreOp !== 0))
          );
      slot.writableDepth = Boolean(hasDepth && (!att || att.depthReadOnly !== true));
      slot.writableStencil = Boolean(hasStencil && (!att || att.stencilReadOnly !== true));
    }
    return slot;
  }

  function populateActiveRenderPassAttachmentsFromDescriptor(processor, ps, descriptor) {
    if (!ps) return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    if (!descriptor || typeof descriptor !== 'object') return atts;
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap =
      (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    const swapFmt =
      (ps.swapchainTexture && ps.swapchainTexture.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    let count = 0;
    const colors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : null;
    if (colors) {
      const maxColors = Math.min(colors.length, 8);
      for (let i = 0; i < maxColors; i += 1) {
        const att = colors[i];
        if (!att || !att.view) continue;
        const slot = pool[count];
        fillRenderPassAttachmentSlot(slot, processor, ps, texMetaMap, swapFmt, att, true, 0, null);
        if (slot.texture !== null || slot.textureId > 0) {
          atts.push(slot);
          count += 1;
        }
      }
    }
    const ds = descriptor.depthStencilAttachment;
    if (ds && ds.view && count < pool.length) {
      const slot = pool[count];
      fillRenderPassAttachmentSlot(slot, processor, ps, texMetaMap, swapFmt, ds, false, 0, null);
      if (slot.texture !== null || slot.textureId > 0) {
        atts.push(slot);
      }
    }
    return atts;
  }

  function populateActiveRenderPassAttachmentsFromDecoded(processor, ps, decoded, descOverride = null) {
    if (!ps || !decoded || typeof decoded !== 'object') return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap =
      (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    const swapFmt =
      (ps.swapchainTexture && ps.swapchainTexture.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    const reloadDesc = descOverride || ps.activeRenderPassDesc || null;
    const reloadColors =
      reloadDesc && Array.isArray(reloadDesc.colorAttachments) ? reloadDesc.colorAttachments : null;
    let count = 0;
    if (Array.isArray(decoded.colors)) {
      const maxColors = Math.min(decoded.colors.length, 8);
      for (let i = 0; i < maxColors; i += 1) {
        const c = decoded.colors[i];
        if (!c || !c.textureId) continue;
        if (reloadColors && (!reloadColors[i] || !reloadColors[i].view)) continue;
        const slot = pool[count];
        fillRenderPassAttachmentSlot(
          slot,
          processor,
          ps,
          texMetaMap,
          swapFmt,
          reloadColors ? reloadColors[i] : null,
          true,
          c.textureId,
          c.view || null
        );
        if (slot.texture !== null || slot.textureId > 0) {
          atts.push(slot);
          count += 1;
        }
      }
    }
    const d = decoded.depthStencil;
    const reloadDs = reloadDesc ? reloadDesc.depthStencilAttachment : null;
    if (
      d &&
      d.textureId &&
      d.textureId !== SWAPCHAIN_TEXTURE_ID &&
      (!reloadDesc || (reloadDs && reloadDs.view)) &&
      count < pool.length
    ) {
      const slot = pool[count];
      fillRenderPassAttachmentSlot(
        slot,
        processor,
        ps,
        texMetaMap,
        swapFmt,
        d,
        false,
        d.textureId,
        d.view || null
      );
      if (slot.texture === null && reloadDs && reloadDs.view && reloadDs.view.texture && typeof reloadDs.view.texture === 'object') {
        slot.texture = reloadDs.view.texture;
      }
      if (slot.texture !== null || slot.textureId > 0) {
        atts.push(slot);
      }
    }
    return atts;
  }

  function populateSwapchainRenderPassAttachment(processor, ps) {
    if (!ps) return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    const tex = ps.swapchainTexture || null;
    if (!tex && !ps.swapchainView) return atts;
    const slot = pool[0];
    const swapFmt =
      (tex && tex.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    const descSize = tex && tex.desc && tex.desc.size ? tex.desc.size : null;
    const sw = ps.activeSwapchain || null;
    slot.texture = tex;
    slot.textureId = SWAPCHAIN_TEXTURE_ID;
    slot.format = swapFmt;
    slot.width =
      (tex && typeof tex.width === 'number' && tex.width >= 1 && Math.floor(tex.width)) ||
      (descSize && typeof descSize.width === 'number' && descSize.width >= 1 && Math.floor(descSize.width)) ||
      (sw && typeof sw.width === 'number' && sw.width >= 1 && Math.floor(sw.width)) ||
      (processor && typeof processor._viewportWidth === 'number' && processor._viewportWidth >= 1 && Math.floor(processor._viewportWidth)) ||
      0;
    slot.height =
      (tex && typeof tex.height === 'number' && tex.height >= 1 && Math.floor(tex.height)) ||
      (descSize && typeof descSize.height === 'number' && descSize.height >= 1 && Math.floor(descSize.height)) ||
      (sw && typeof sw.height === 'number' && sw.height >= 1 && Math.floor(sw.height)) ||
      (processor && typeof processor._viewportHeight === 'number' && processor._viewportHeight >= 1 && Math.floor(processor._viewportHeight)) ||
      0;
    slot.depthOrArrayLayers = 1;
    slot.sampleCount =
      (tex && typeof tex.sampleCount === 'number' && tex.sampleCount >= 1 && Math.floor(tex.sampleCount)) ||
      1;
    slot.baseMipLevel = 0;
    slot.mipLevelCount = 1;
    slot.baseArrayLayer = 0;
    slot.arrayLayerCount = 1;
    slot.isColor = true;
    slot.writableDepth = false;
    slot.writableStencil = false;
    atts.push(slot);
    return atts;
  }

  function resolveLayoutGuards() {
    if (cachedLayoutGuards !== null) {
      return cachedLayoutGuards;
    }
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (root && root.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_layout_guards.js');
        if (mod) {
          cachedLayoutGuards = mod;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./bind_group_layout_guards.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
        if (root && root.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  function resolveBindGroupCodec() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupPacketCodec) {
      return globalThis.PlayGta6BindGroupPacketCodec;
    }
    if (root && root.PlayGta6BindGroupPacketCodec) {
      return root.PlayGta6BindGroupPacketCodec;
    }
    if (cachedBindGroupCodec !== null) return cachedBindGroupCodec;
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_packet_codec.js');
        if (mod) {
          cachedBindGroupCodec = mod;
          return mod;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function resolvePipelineCodec() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelinePacketCodec) {
      return globalThis.PlayGta6PipelinePacketCodec;
    }
    if (root && root.PlayGta6PipelinePacketCodec) {
      return root.PlayGta6PipelinePacketCodec;
    }
    if (cachedPipelineCodec !== null) return cachedPipelineCodec;
    if (typeof require === 'function') {
      try {
        const mod = require('./pipeline_packet_codec.js');
        if (mod) {
          cachedPipelineCodec = mod;
          return mod;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function resolvePassAliasResolverModule() {
    if (cachedPassAliasResolverMod !== null) {
      return cachedPassAliasResolverMod;
    }
    if (typeof globalThis !== 'undefined') {
      if (globalThis.PlayGta6WgpuPassAliasResolver) {
        cachedPassAliasResolverMod = globalThis.PlayGta6WgpuPassAliasResolver;
        return cachedPassAliasResolverMod;
      }
      if (globalThis.PlayGta6PassAliasResolver) {
        cachedPassAliasResolverMod = globalThis.PlayGta6PassAliasResolver;
        return cachedPassAliasResolverMod;
      }
    }
    if (root) {
      if (root.PlayGta6WgpuPassAliasResolver) {
        cachedPassAliasResolverMod = root.PlayGta6WgpuPassAliasResolver;
        return cachedPassAliasResolverMod;
      }
      if (root.PlayGta6PassAliasResolver) {
        cachedPassAliasResolverMod = root.PlayGta6PassAliasResolver;
        return cachedPassAliasResolverMod;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_pass_alias_resolver.js');
        if (mod) {
          cachedPassAliasResolverMod = mod;
          return cachedPassAliasResolverMod;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function hasRenderAttachmentTextureConflictSafe(activeGroupDescs, renderPassAttachments) {
    if (!Array.isArray(renderPassAttachments) || renderPassAttachments.length === 0) {
      return false;
    }
    const mod = resolvePassAliasResolverModule();
    if (mod && typeof mod.hasRenderAttachmentTextureConflict === 'function') {
      return Boolean(mod.hasRenderAttachmentTextureConflict(activeGroupDescs, renderPassAttachments));
    }
    return false;
  }

  function hasAnyActiveGroupDesc(activeGroupDescs) {
    if (!activeGroupDescs) return false;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      if (activeGroupDescs[g]) return true;
    }
    return false;
  }

  // Zero-alloc view of effective bind group descriptors for PassAliasResolver (honoring
  // auto-layout remapped bind groups' auto BGL + subset of bound entries, and skipped slots).
  function populateActiveAliasGroupDescs(ps, maxGroups = 4) {
    if (!ps || !ps.activeGroupDescs) return null;
    const out = ps.activeAliasGroupDescs || (ps.activeAliasGroupDescs = [null, null, null, null]);
    const bgs = ps.activeGroupBindGroups;
    const rawDescs = ps.activeGroupDescs;
    const autoMask = ps.autoLayoutBoundGroupsMask || 0;
    const limit = typeof maxGroups === 'number' && maxGroups >= 0 && maxGroups < 4 ? maxGroups : 4;
    for (let g = 0; g < 4; g += 1) {
      if (g >= limit) { out[g] = null; continue; }
      const bg = bgs ? bgs[g] : null;
      if (bg && bg._aliasDesc) {
        out[g] = bg._aliasDesc;
      } else if (!bg && (autoMask & (1 << g)) !== 0) {
        out[g] = null;
      } else {
        out[g] = rawDescs[g] || null;
      }
    }
    return out;
  }

  function isEntryAliasDetached(e) {
    return !e || e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true;
  }

  function extractEntryBufferObj(e) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return null;
    if (e.buffer && typeof e.buffer === 'object') return e.buffer;
    if (e.bufferObj && typeof e.bufferObj === 'object') return e.bufferObj;
    const br = e.boundResource;
    if (br && typeof br === 'object' && br.buffer && typeof br.buffer === 'object') return br.buffer;
    const res = e.resource;
    if (res && typeof res === 'object' && res.buffer && typeof res.buffer === 'object') return res.buffer;
    return null;
  }

  function extractEntryTextureObj(e) {
    if (isEntryAliasDetached(e)) return null;
    if (e.texture && typeof e.texture === 'object') return e.texture;
    if (e.textureObj && typeof e.textureObj === 'object') return e.textureObj;
    const br = e.boundResource;
    if (br && typeof br === 'object') {
      if (br.texture && typeof br.texture === 'object') return br.texture;
      if (br._wgpuOwnerTexture && typeof br._wgpuOwnerTexture === 'object') return br._wgpuOwnerTexture;
    }
    const res = e.resource;
    if (res && typeof res === 'object') {
      if (res.texture && typeof res.texture === 'object') return res.texture;
      if (res._wgpuOwnerTexture && typeof res._wgpuOwnerTexture === 'object') return res._wgpuOwnerTexture;
    }
    return null;
  }

  function extractEntryTextureId(e) {
    if (isEntryAliasDetached(e)) return 0;
    if (Number.isInteger(e.textureId) && e.textureId > 0) return e.textureId;
    if (Number.isInteger(e.planeTextureId) && e.planeTextureId > 0) return e.planeTextureId;
    return 0;
  }

  function isEntryWritableBuf(e) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return false;
    if (typeof e.isWritableBuffer === 'boolean') return e.isWritableBuffer;
    const t = e.type || e.kind || e.bufferType;
    if (t === 'storage' || e.access === 'read-write') return true;
    return false;
  }

  function isEntryReadBuf(e, hasBufObj) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return false;
    if (isEntryWritableBuf(e)) return false;
    if (e.isReadOnlyBuffer === true || e.isUniformBuffer === true) return true;
    if (e.isReadOnlyBuffer === false && e.isWritableBuffer === false) return false;
    const t = e.type || e.kind || e.bufferType;
    if (t === 'uniform' || t === 'read-only-storage' || e.access === 'read-only') return true;
    return hasBufObj;
  }

  function isEntryWritableTex(e) {
    if (isEntryAliasDetached(e)) return false;
    if (typeof e.isWritableTexture === 'boolean') return e.isWritableTexture;
    if (e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write') return true;
    if (e.type === 'storage-texture' || e.type === 'write-only' || e.type === 'read-write') return true;
    if (e.kind === 'storage-texture' && e.access !== 'read-only') return true;
    return false;
  }

  function isEntryReadTex(e, hasTexIdentity) {
    if (isEntryAliasDetached(e)) return false;
    if (isEntryWritableTex(e)) return false;
    if (e.isSampledTexture === true) return true;
    if (e.isSampledTexture === false && e.isWritableTexture === false) return false;
    if (e.type === 'texture' || e.type === 'sampled-texture' || e.type === 'read-only-storage-texture') {
      return true;
    }
    if (e.storageTextureAccess === 'read-only') return true;
    if (e.kind === 'texture' || (e.kind === 'storage-texture' && e.access === 'read-only')) return true;
    return hasTexIdentity;
  }

  function bglSingleEntryCompatible(a, b) {
    if (!a || !b) return false;
    if (a.binding !== b.binding || a.visibility !== b.visibility) return false;
    if ((a.bindingArraySize || 0) !== (b.bindingArraySize || 0)) return false;
    const hasBufA = Boolean(a.buffer);
    const hasBufB = Boolean(b.buffer);
    if (hasBufA !== hasBufB) return false;
    if (hasBufA) {
      if ((a.buffer.type || 'uniform') !== (b.buffer.type || 'uniform')) return false;
      if (Boolean(a.buffer.hasDynamicOffset) !== Boolean(b.buffer.hasDynamicOffset)) return false;
      if ((a.buffer.minBindingSize || 0) !== (b.buffer.minBindingSize || 0)) return false;
    }
    const hasSmpA = Boolean(a.sampler);
    const hasSmpB = Boolean(b.sampler);
    if (hasSmpA !== hasSmpB) return false;
    if (hasSmpA) {
      if ((a.sampler.type || 'filtering') !== (b.sampler.type || 'filtering')) return false;
    }
    const hasTexA = Boolean(a.texture);
    const hasTexB = Boolean(b.texture);
    if (hasTexA !== hasTexB) return false;
    if (hasTexA) {
      if ((a.texture.sampleType || 'float') !== (b.texture.sampleType || 'float')) return false;
      if ((a.texture.viewDimension || '2d') !== (b.texture.viewDimension || '2d')) return false;
      if (Boolean(a.texture.multisampled) !== Boolean(b.texture.multisampled)) return false;
    }
    const hasStA = Boolean(a.storageTexture);
    const hasStB = Boolean(b.storageTexture);
    if (hasStA !== hasStB) return false;
    if (hasStA) {
      if ((a.storageTexture.access || 'write-only') !== (b.storageTexture.access || 'write-only')) {
        return false;
      }
      if (a.storageTexture.format !== b.storageTexture.format) return false;
      if ((a.storageTexture.viewDimension || '2d') !== (b.storageTexture.viewDimension || '2d')) {
        return false;
      }
    }
    return true;
  }

  function areBglEntriesCompatible(rsExt, actualBglId, expectedBglId) {
    if (actualBglId === expectedBglId) return true;
    if (!rsExt || !rsExt.bindGroupLayouts) return false;
    const recA = rsExt.bindGroupLayouts.get(actualBglId);
    const recB = rsExt.bindGroupLayouts.get(expectedBglId);
    if (!recA || !recB) return false;
    if (recA.layout && recB.layout && recA.layout === recB.layout) return true;
    const perfHelpers = resolvePassPerfHelpers();
    const memo =
      perfHelpers && typeof perfHelpers.getOrCreateBglCompatMemo === 'function'
        ? perfHelpers.getOrCreateBglCompatMemo(rsExt)
        : null;
    if (memo) {
      const cached = memo.get(actualBglId, expectedBglId, recA, recB);
      if (cached !== undefined) return cached;
    }
    const entriesA = recA.entries;
    const entriesB = recB.entries;
    if (!Array.isArray(entriesA) || !Array.isArray(entriesB)) {
      if (memo) memo.set(actualBglId, expectedBglId, recA, recB, false);
      return false;
    }
    if (entriesA.length !== entriesB.length) {
      if (memo) memo.set(actualBglId, expectedBglId, recA, recB, false);
      return false;
    }
    const mapB = recB.entryByBinding;
    let compatible = true;
    for (let i = 0; i < entriesA.length; i += 1) {
      const ea = entriesA[i];
      if (!ea) {
        compatible = false;
        break;
      }
      let eb = mapB ? mapB.get(ea.binding) : null;
      if (!eb && !mapB) {
        for (let j = 0; j < entriesB.length; j += 1) {
          if (entriesB[j] && entriesB[j].binding === ea.binding) {
            eb = entriesB[j];
            break;
          }
        }
      }
      if (!bglSingleEntryCompatible(ea, eb)) {
        compatible = false;
        break;
      }
    }
    if (memo) memo.set(actualBglId, expectedBglId, recA, recB, compatible);
    return compatible;
  }

  // Zero-alloc check for buffer/texture read+write aliasing across bound bind-group descriptors.
  // Returns bitmask: 0 = none, 1 = buffer alias, 2 = texture alias, 3 = both.
  function detectPotentialPassAliasMask(activeGroupDescs) {
    if (!activeGroupDescs) return 0;
    let hasAnyWritableBuf = false;
    let hasAnyWritableTex = false;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      const desc = activeGroupDescs[g];
      if (!desc) continue;
      const summary = getAliasSummaryForDesc(desc);
      if (summary) {
        if (summary.hasWritableBuffer) hasAnyWritableBuf = true;
        if (summary.hasWritableTexture) hasAnyWritableTex = true;
        if (hasAnyWritableBuf && hasAnyWritableTex) break;
        continue;
      }
      if (desc.hasWritableBuffer === true) hasAnyWritableBuf = true;
      if (desc.hasWritableTexture === true) hasAnyWritableTex = true;
      if (hasAnyWritableBuf && hasAnyWritableTex) break;
      if (desc.hasWritableBuffer === undefined || desc.hasWritableTexture === undefined) {
        const list = Array.isArray(desc.entries) ? desc.entries : Array.isArray(desc.resources) ? desc.resources : null;
        if (list) {
          for (let i = 0; i < list.length; i += 1) {
            const r = list[i];
            if (!r) continue;
            if (isEntryWritableBuf(r)) hasAnyWritableBuf = true;
            if (isEntryWritableTex(r)) hasAnyWritableTex = true;
            if (hasAnyWritableBuf && hasAnyWritableTex) break;
          }
        }
      }
    }
    if (!hasAnyWritableBuf && !hasAnyWritableTex) return 0;

    let mask = 0;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      const desc = activeGroupDescs[g];
      if (!desc) continue;
      const summary = getAliasSummaryForDesc(desc);
      if (summary && !summary.hasWritableResource) continue;
      const list = Array.isArray(desc.entries) ? desc.entries : Array.isArray(desc.resources) ? desc.resources : null;
      if (!list) continue;
      if ((mask & 1) === 0 && hasAnyWritableBuf && (!summary || summary.writableBufEntryIndices.length > 0)) {
        const wIdxs = summary ? summary.writableBufEntryIndices : null;
        const wLen = wIdxs ? wIdxs.length : list.length;
        for (let wi = 0; wi < wLen; wi += 1) {
          const r = list[wIdxs ? wIdxs[wi] : wi];
          if (!r || r.entryUsedDummy === true || r.isDummy === true || (!wIdxs && !isEntryWritableBuf(r))) continue;
          const wBuf = extractEntryBufferObj(r);
          if (!wBuf) continue;
          for (let g2 = 0; g2 < activeGroupDescs.length; g2 += 1) {
            const desc2 = activeGroupDescs[g2];
            if (!desc2) continue;
            const s2 = getAliasSummaryForDesc(desc2);
            if (s2 && s2.bufEntryIndices.length === 0) continue;
            const list2 = Array.isArray(desc2.entries) ? desc2.entries : Array.isArray(desc2.resources) ? desc2.resources : null;
            if (!list2) continue;
            const bIdxs = s2 ? s2.bufEntryIndices : null;
            const bLen = bIdxs ? bIdxs.length : list2.length;
            for (let j = 0; j < bLen; j += 1) {
              const o = list2[bIdxs ? bIdxs[j] : j];
              if (!o || o === r || o.entryUsedDummy === true || o.isDummy === true) continue;
              if (extractEntryBufferObj(o) === wBuf) { mask |= 1; break; }
            }
            if ((mask & 1) !== 0) break;
          }
          if ((mask & 1) !== 0) break;
        }
      }
      if ((mask & 2) === 0 && hasAnyWritableTex && (!summary || summary.writableTexEntryIndices.length > 0)) {
        const wtIdxs = summary ? summary.writableTexEntryIndices : null;
        const wtLen = wtIdxs ? wtIdxs.length : list.length;
        for (let wi = 0; wi < wtLen; wi += 1) {
          const r = list[wtIdxs ? wtIdxs[wi] : wi];
          if (!r || isEntryAliasDetached(r) || (!wtIdxs && !isEntryWritableTex(r))) continue;
          const wTex = extractEntryTextureObj(r);
          const wTexId = extractEntryTextureId(r);
          if (!wTex && wTexId <= 0) continue;
          for (let g2 = 0; g2 < activeGroupDescs.length; g2 += 1) {
            const desc2 = activeGroupDescs[g2];
            if (!desc2) continue;
            const s2 = getAliasSummaryForDesc(desc2);
            if (s2 && s2.texEntryIndices.length === 0) continue;
            const list2 = Array.isArray(desc2.entries) ? desc2.entries : Array.isArray(desc2.resources) ? desc2.resources : null;
            if (!list2) continue;
            const tIdxs = s2 ? s2.texEntryIndices : null;
            const tLen = tIdxs ? tIdxs.length : list2.length;
            for (let j = 0; j < tLen; j += 1) {
              const o = list2[tIdxs ? tIdxs[j] : j];
              if (!o || o === r || isEntryAliasDetached(o)) continue;
              const oTex = extractEntryTextureObj(o);
              const oTexId = extractEntryTextureId(o);
              if ((wTex && oTex === wTex) || (wTexId > 0 && oTexId === wTexId)) { mask |= 2; break; }
            }
            if ((mask & 2) !== 0) break;
          }
          if ((mask & 2) !== 0) break;
        }
      }
      if (mask === 3) return 3;
    }
    return mask;
  }

  function hasPotentialPassAlias(activeGroupDescs) {
    return detectPotentialPassAliasMask(activeGroupDescs) !== 0;
  }

  function clearDeferredRenderBindGroups(ps) {
    if (!ps) return;
    ps.deferredRenderBindGroupsMask = 0;
    ps.deferredRenderBindGroupFromV2Mask = 0;
    ps.deferredRenderBindGroupIsRemappedMask = 0;
  }

  function clearFrameGroupBindings(ps) {
    if (!ps || !ps.frameGroupIds) return;
    for (let g = 0; g < 4; g += 1) {
      ps.frameGroupIds[g] = 0;
      ps.frameGroupBindGroups[g] = null;
      ps.frameGroupDescs[g] = null;
      ps.frameGroupDynamicOffsets[g] = null;
      ps.frameGroupPassKinds[g] = null;
    }
  }

  function dynamicOffsetsEqual(a, b) {
    const lenA = a && (Array.isArray(a) || ArrayBuffer.isView(a)) ? a.length : 0;
    const lenB = b && (Array.isArray(b) || ArrayBuffer.isView(b)) ? b.length : 0;
    if (lenA !== lenB) return false;
    for (let i = 0; i < lenA; i += 1) {
      if ((a[i] >>> 0) !== (b[i] >>> 0)) return false;
    }
    return true;
  }

  function isLikelySamplerResource(processor, res) {
    if (!res || typeof res !== 'object') return false;
    if (res.kind === 'GPUSampler') return true;
    if (res.desc && ('magFilter' in res.desc || 'compare' in res.desc || 'addressModeU' in res.desc)) {
      return true;
    }
    if (processor && processor.samplers && processor.samplers.size > 0) {
      for (const s of processor.samplers.values()) {
        if (s === res) return true;
      }
    }
    return false;
  }

  function resolveV1TextureViewOwner(processor, viewRes, outPair) {
    outPair.texObj = null;
    outPair.texId = 0;
    if (!viewRes || typeof viewRes !== 'object') return false;
    const ownerTex =
      (viewRes.texture && typeof viewRes.texture === 'object' && viewRes.texture) ||
      (viewRes._wgpuOwnerTexture && typeof viewRes._wgpuOwnerTexture === 'object' && viewRes._wgpuOwnerTexture) ||
      null;
    if (ownerTex) {
      outPair.texObj = ownerTex;
      if (Number.isInteger(viewRes.textureId) && viewRes.textureId > 0) {
        outPair.texId = viewRes.textureId;
      }
      return true;
    }
    if (processor && processor.textureViews && processor.textureViews.size > 0) {
      for (const [tid, v] of processor.textureViews.entries()) {
        if (v === viewRes) {
          outPair.texId = tid;
          outPair.texObj = processor.textures ? processor.textures.get(tid) || null : null;
          return true;
        }
      }
    }
    return false;
  }

  // Zero-alloc WebGPU render-pass safety check: returns true ONLY when emitting pass.setBindGroup
  // immediately is provably incapable of causing any render-pass usage conflict (strictly read-only
  // bind group, no prior writes or pending deferred groups on this pass, no STORAGE_BINDING texture,
  // and no overlap with any active render-pass attachment). All other render-pass bind groups are
  // deferred until executePresentRenderDraw strictly after _prepareRenderDrawPassSyncAndAliases.
  function canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId = 0) {
    if (!ps) return false;
    if (ps.deferredRenderBindGroupsMask !== 0) return false;
    if (
      (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) ||
      (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0)
    ) {
      return false;
    }
    const activeAtts = ps.activeRenderPassAttachments;
    const hasAtts = Boolean(activeAtts && activeAtts.length > 0);
    const texMap = processor && processor.textures ? processor.textures : null;
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap = (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    if (!effectiveDesc) {
      const v1Meta =
        bindGroupId > 0 && processor && processor._bindGroupMeta
          ? processor._bindGroupMeta.get(bindGroupId) || null
          : null;
      if (!v1Meta || !Array.isArray(v1Meta.entries)) return false;
      const entries = v1Meta.entries;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || !e.resource) continue;
        const res = e.resource;
        if (res.buffer && typeof res.buffer === 'object') {
          const buf = res.buffer;
          const bUsage =
            typeof buf.usage === 'number'
              ? buf.usage
              : buf.desc && typeof buf.desc.usage === 'number'
                ? buf.desc.usage
                : null;
          if (bUsage !== null && (bUsage & 0x80) !== 0 && (bUsage & 0x40) === 0) {
            return false;
          }
          continue;
        }
        if (isLikelySamplerResource(processor, res)) {
          continue;
        }
        if (resolveV1TextureViewOwner(processor, res, _scratchV1TexOwner)) {
          const texObj = _scratchV1TexOwner.texObj;
          const texId = _scratchV1TexOwner.texId;
          const tm = texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null;
          const usage =
            texObj && typeof texObj.usage === 'number'
              ? texObj.usage
              : texObj && texObj.desc && typeof texObj.desc.usage === 'number'
                ? texObj.desc.usage
                : tm && typeof tm.usage === 'number'
                  ? tm.usage
                  : null;
          _scratchV1TexOwner.texObj = null;
          _scratchV1TexOwner.texId = 0;
          if (usage === null || (usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) {
            return false;
          }
          if (hasAtts) {
            for (let a = 0; a < activeAtts.length; a += 1) {
              const att = activeAtts[a];
              if (!att) continue;
              if (
                (texObj && att.texture && texObj === att.texture) ||
                (texId > 0 && att.textureId > 0 && texId === att.textureId)
              ) {
                return false;
              }
            }
          }
          continue;
        }
        return false;
      }
      return true;
    }
    if (effectiveDesc.hasWritableTexture !== false || effectiveDesc.hasWritableBuffer !== false) {
      return false;
    }
    const list = Array.isArray(effectiveDesc.entries)
      ? effectiveDesc.entries
      : Array.isArray(effectiveDesc.resources)
        ? effectiveDesc.resources
        : null;
    if (!list) return false;
    clearImmediateReadTexScratch();
    const summary = getAliasSummaryForDesc(effectiveDesc);
    if (summary) {
      if (summary.hasWritableResource) return false;
      if (summary.texEntryIndices.length === 0) {
        _immediateReadTexScratch.desc = effectiveDesc;
        _immediateReadTexScratch.ps = ps;
        return true;
      }
    }
    const texIdxs = summary ? summary.texEntryIndices : null;
    const scanLen = texIdxs ? texIdxs.length : list.length;
    let recCount = 0;
    for (let i = 0; i < scanLen; i += 1) {
      const e = list[texIdxs ? texIdxs[i] : i];
      if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
      if (isEntryWritableTex(e) || (!texIdxs && isEntryWritableBuf(e))) {
        clearImmediateReadTexScratch();
        return false;
      }
      if (e.isTwinView === true) continue;
      let texId = extractEntryTextureId(e);
      let texObj = extractEntryTextureObj(e);
      if (!texObj && texId > 0 && texMap) texObj = texMap.get(texId) || null;
      const isTextureEntry =
        texIdxs !== null ||
        Boolean(
          texObj || texId > 0 || e.isSampledTexture === true || e.isWritableTexture === true ||
            e.type === 'texture' || e.type === 'sampled-texture' || e.type === 'storage-texture' ||
            e.type === 'read-only-storage-texture' || e.kind === 'texture' || e.kind === 'storage-texture' ||
            e.texture || e.textureObj
        );
      if (!isTextureEntry) continue;
      if (!texObj && texId === 0) {
        const viewCand = e.boundResource || e.resource || null;
        if (viewCand && resolveV1TextureViewOwner(processor, viewCand, _scratchV1TexOwner)) {
          texObj = _scratchV1TexOwner.texObj;
          texId = _scratchV1TexOwner.texId;
          _scratchV1TexOwner.texObj = null;
          _scratchV1TexOwner.texId = 0;
        }
        if (!texObj && texId === 0) { clearImmediateReadTexScratch(); return false; }
      }
      const tm = e.textureMeta || (texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null);
      const usage =
        texObj && typeof texObj.usage === 'number'
          ? texObj.usage
          : texObj && texObj.desc && typeof texObj.desc.usage === 'number'
            ? texObj.desc.usage
            : tm && typeof tm.usage === 'number'
              ? tm.usage
              : null;
      if (usage === null || (usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) {
        clearImmediateReadTexScratch();
        return false;
      }
      if (hasAtts) {
        for (let a = 0; a < activeAtts.length; a += 1) {
          const att = activeAtts[a];
          if (!att) continue;
          if ((texObj && att.texture && texObj === att.texture) || (texId > 0 && att.textureId > 0 && texId === att.textureId)) {
            clearImmediateReadTexScratch();
            return false;
          }
        }
      }
      if ((texObj || texId > 0) && isEntryReadTex(e, true)) {
        _immediateReadTexScratch.texObjs[recCount] = texObj;
        _immediateReadTexScratch.texIds[recCount] = texId;
        _immediateReadTexScratch.entries[recCount] = e;
        recCount += 1;
        _immediateReadTexScratch.count = recCount;
      }
    }
    _immediateReadTexScratch.desc = effectiveDesc;
    _immediateReadTexScratch.ps = ps;
    return true;
  }

  function recordSingleBindGroupReadUsages(processor, ps, desc, bindGroupId = 0) {
    if (!ps) return;
    const readTex = ps.renderPassReadTex || (ps.renderPassReadTex = new Set());
    const readBuf = ps.renderPassReadBuf || (ps.renderPassReadBuf = new Set());
    const pf = resolvePassAliasPreflight();
    const recordReadTex = (texObj, texId, entry) => {
      if (pf) pf.recordTexSubresourceUsage(ps, false, texObj, texId, entry, null);
      if (texObj) readTex.add(texObj);
      if (texId > 0) readTex.add(texId);
    };
    if (!desc) {
      const v1Meta =
        bindGroupId > 0 && processor && processor._bindGroupMeta
          ? processor._bindGroupMeta.get(bindGroupId) || null
          : null;
      if (!v1Meta || !Array.isArray(v1Meta.entries)) return;
      const entries = v1Meta.entries;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || !e.resource) continue;
        if (e.resource.buffer && typeof e.resource.buffer === 'object') {
          readBuf.add(e.resource.buffer);
        } else if (resolveV1TextureViewOwner(processor, e.resource, _scratchV1TexOwner)) {
          recordReadTex(_scratchV1TexOwner.texObj, _scratchV1TexOwner.texId, null);
          _scratchV1TexOwner.texObj = null;
          _scratchV1TexOwner.texId = 0;
        }
      }
      return;
    }
    const list = Array.isArray(desc.entries) ? desc.entries : Array.isArray(desc.resources) ? desc.resources : null;
    if (!list) return;
    const summary = getAliasSummaryForDesc(desc);
    const hitScratch = _immediateReadTexScratch.desc === desc && _immediateReadTexScratch.ps === ps;
    if (hitScratch) {
      for (let k = 0, n = _immediateReadTexScratch.count; k < n; k += 1) {
        recordReadTex(_immediateReadTexScratch.texObjs[k], _immediateReadTexScratch.texIds[k], _immediateReadTexScratch.entries[k]);
      }
      clearImmediateReadTexScratch();
    }
    const texMap = processor && processor.textures ? processor.textures : null;
    if (summary) {
      if (!hitScratch) {
        const ti = summary.texEntryIndices;
        for (let k = 0, len = ti.length; k < len; k += 1) {
          const e = list[ti[k]];
          if (!e || e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true) continue;
          const texId = extractEntryTextureId(e);
          let texObj = extractEntryTextureObj(e);
          if (!texObj && texId > 0 && texMap) texObj = texMap.get(texId) || null;
          if ((texObj || texId > 0) && isEntryReadTex(e, true)) recordReadTex(texObj, texId, e);
        }
      }
      const rb = summary.readBufEntryIndices;
      for (let k = 0, len = rb.length; k < len; k += 1) {
        const bufObj = extractEntryBufferObj(list[rb[k]]);
        if (bufObj) readBuf.add(bufObj);
      }
      return;
    }
    for (let i = 0; i < list.length; i += 1) {
      const e = list[i];
      if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
      if (!hitScratch && e.isTwinView !== true) {
        const texId = extractEntryTextureId(e);
        let texObj = extractEntryTextureObj(e);
        if (!texObj && texId > 0 && texMap) texObj = texMap.get(texId) || null;
        if ((texObj || texId > 0) && isEntryReadTex(e, true)) recordReadTex(texObj, texId, e);
      }
      const bufObj = extractEntryBufferObj(e);
      if (bufObj && isEntryReadBuf(e, true)) readBuf.add(bufObj);
    }
  }

  function getRemappedBgForSlot(remappedBindGroups, slot) {
    if (!remappedBindGroups) return null;
    if (remappedBindGroups instanceof Map) {
      return remappedBindGroups.get(slot) || null;
    }
    if (Array.isArray(remappedBindGroups)) {
      return remappedBindGroups[slot] || null;
    }
    if (typeof remappedBindGroups === 'object') {
      return remappedBindGroups[slot] || null;
    }
    return null;
  }

  function isSwapchainBeginRenderPass(cmd) {
    if (!cmd) return false;
    if (cmd._targetIsSwapchain === true) return true;
    const decoded = cmd._decoded;
    if (decoded && Array.isArray(decoded.colors)) {
      for (let j = 0; j < decoded.colors.length; j += 1) {
        const c = decoded.colors[j];
        if (c && c.textureId === SWAPCHAIN_TEX_ID) return true;
      }
    }
    return false;
  }

  const api = {
    clearRenderPassReloadScratch,
    snapshotRenderPassReloadDesc,
    cloneRenderPassReloadDesc,
    clearRenderPassUsageTracking,
    clearActiveRenderPassAttachments,
    formatHasDepthAspect,
    formatHasStencilAspect,
    fillRenderPassAttachmentSlot,
    populateActiveRenderPassAttachmentsFromDescriptor,
    populateActiveRenderPassAttachmentsFromDecoded,
    populateSwapchainRenderPassAttachment,
    resolveLayoutGuards,
    resolveBindGroupCodec,
    resolvePipelineCodec,
    resolvePassAliasResolverModule,
    hasRenderAttachmentTextureConflictSafe,
    hasAnyActiveGroupDesc,
    populateActiveAliasGroupDescs,
    isEntryAliasDetached,
    extractEntryBufferObj,
    extractEntryTextureObj,
    extractEntryTextureId,
    isEntryWritableBuf,
    isEntryReadBuf,
    isEntryWritableTex,
    isEntryReadTex,
    bglSingleEntryCompatible,
    areBglEntriesCompatible,
    detectPotentialPassAliasMask,
    hasPotentialPassAlias,
    clearDeferredRenderBindGroups,
    clearFrameGroupBindings,
    dynamicOffsetsEqual,
    isLikelySamplerResource,
    resolveV1TextureViewOwner,
    canEmitRenderBindGroupImmediately,
    recordSingleBindGroupReadUsages,
    getRemappedBgForSlot,
    isSwapchainBeginRenderPass,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassAliasHelpers = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
