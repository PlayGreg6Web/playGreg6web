'use strict';

// Lazy render-pass materialization, pre-open alias resolution, empty 0-draw no-op
// render-pass elision, conservative clear-pass fusion, and pre-pass v1 state buffering (#2419).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuLazyRenderPass) and Node.js CommonJS (module.exports).
(function initPlayGta6WgpuLazyRenderPass(root) {
  if (root && typeof root === 'object' && root.PlayGta6WgpuLazyRenderPass) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6WgpuLazyRenderPass;
    return;
  }

  const OP_PIPE = 1, OP_VB = 2, OP_IB = 3, OP_VP = 4, OP_SC = 5, OP_BC = 6, OP_STENCIL = 7, OP_BG = 8, OP_RUN = 9;
  const DS_FIELDS = ['depthReadOnly', 'depthLoadOp', 'depthStoreOp', 'depthClearValue', 'stencilReadOnly', 'stencilLoadOp', 'stencilStoreOp', 'stencilClearValue', 'textureId'];
  const PREINTERNED_LABELS = Object.freeze(Array.from({ length: 32 }, (_, i) => `render_${i}`));
  let cachedTwinRefreshMod = null;
  function resolveTwinRefreshMod() {
    if (cachedTwinRefreshMod) return cachedTwinRefreshMod;
    const live = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuTextureTwinsRefresh) || (root && root.PlayGta6WgpuTextureTwinsRefresh) || null;
    if (live) return (cachedTwinRefreshMod = live);
    if (typeof importScripts === 'function') {
      try { importScripts('./wgpu_texture_twins_refresh.js'); } catch (_) {}
      const loaded = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuTextureTwinsRefresh) || (root && root.PlayGta6WgpuTextureTwinsRefresh) || null;
      if (loaded) return (cachedTwinRefreshMod = loaded);
    }
    if (typeof require === 'function') {
      try { const mod = require('./wgpu_texture_twins_refresh.js'); if (mod) return (cachedTwinRefreshMod = mod); } catch (_) {}
    }
    return null;
  }
  const createAttMetaSlot = () => ({ textureId: 0, mipLevel: 0, baseLayer: 0, layerCount: 1, writable: false });
  const pickNonNegInt = (a, b, c, d, fallback) => {
    if (typeof a === 'number' && Number.isFinite(a) && a >= 0) return Math.floor(a);
    if (typeof b === 'number' && Number.isFinite(b) && b >= 0) return Math.floor(b);
    if (typeof c === 'number' && Number.isFinite(c) && c >= 0) return Math.floor(c);
    if (typeof d === 'number' && Number.isFinite(d) && d >= 0) return Math.floor(d);
    return fallback;
  };
  const canWritePassTimestamp = (pt) => Boolean(pt && typeof pt.getPassTimestampWrites === 'function' && (typeof pt.hasSlot !== 'function' || pt.hasSlot()));
  const resolvePassLabel = (pt, desc, idx) => (desc && typeof desc.label === 'string' && desc.label.length > 0) ? desc.label : (pt && typeof pt.getPassLabel === 'function') ? pt.getPassLabel('render', idx) : (idx >= 0 && idx < PREINTERNED_LABELS.length ? PREINTERNED_LABELS[idx] : `render_${idx}`);
  const getSlot = (col, g) => (!col ? null : typeof col.get === 'function' ? col.get(g) || null : typeof col === 'object' ? col[g] || null : null);
  const isVisualProbeOn = (pd, p) => Boolean((pd._visualProbe && pd._visualProbe.enabled) || (p._visualProbe && p._visualProbe.enabled));
  const createOpSlot = () => ({ op: 0, a: 0, b: 0, c: 0, d: 0, e: 0, f: 0, obj: null, obj2: null, obj3: null, str: '', hasDyn: false, dynArr: [] });
  const createOpLog = () => ({ count: 0, slots: Array.from({ length: 16 }, createOpSlot) });
  const createColorSlot = () => ({ view: null, resolveTarget: undefined, loadOp: 'load', storeOp: 'store', clearValue: undefined, _clearColor: { r: 0, g: 0, b: 0, a: 1 }, depthSlice: undefined, textureId: undefined });

  function pushOp(log, op) {
    const idx = log.count;
    if (idx >= log.slots.length) log.slots.push(createOpSlot());
    const s = log.slots[idx]; s.op = op; s.obj = s.obj2 = s.obj3 = null; s.hasDyn = false; s.dynArr.length = 0;
    log.count = idx + 1; return s;
  }
  function clearOpLog(log) {
    for (let i = 0, n = log.count; i < n; i += 1) { const s = log.slots[i]; s.op = 0; s.obj = s.obj2 = s.obj3 = null; s.hasDyn = false; s.dynArr.length = 0; }
    log.count = 0;
  }
  function copyDynInto(slot, offsets) {
    if (offsets != null && (Array.isArray(offsets) || ArrayBuffer.isView(offsets))) {
      slot.hasDyn = true; slot.dynArr.length = offsets.length;
      for (let k = 0; k < offsets.length; k += 1) slot.dynArr[k] = offsets[k] >>> 0;
    } else { slot.hasDyn = false; slot.dynArr.length = 0; }
  }
  function createPassDescScratch() {
    const colorAttachments = [], colorSlots = Array.from({ length: 8 }, createColorSlot);
    const colorMeta = Array.from({ length: 8 }, createAttMetaSlot);
    const depthSlot = { view: null, depthReadOnly: undefined, depthLoadOp: undefined, depthStoreOp: undefined, depthClearValue: undefined, stencilReadOnly: undefined, stencilLoadOp: undefined, stencilStoreOp: undefined, stencilClearValue: undefined, textureId: undefined };
    const depthMeta = createAttMetaSlot();
    return { desc: { colorAttachments, depthStencilAttachment: undefined, label: undefined, occlusionQuerySet: undefined, maxDrawCount: undefined, timestampWrites: undefined, _isScratchPassDescriptor: true }, colorAttachments, colorSlots, colorMeta, depthSlot, depthMeta };
  }
  function clearPassDescScratch(s) {
    for (let i = 0; i < s.colorSlots.length; i += 1) { const c = s.colorSlots[i]; c.view = null; c.resolveTarget = c.clearValue = c.depthSlice = c.textureId = undefined; c.loadOp = 'load'; c.storeOp = 'store'; }
    for (let i = 0; i < s.colorMeta.length; i += 1) { const m = s.colorMeta[i]; m.textureId = 0; m.mipLevel = 0; m.baseLayer = 0; m.layerCount = 1; m.writable = false; }
    s.colorAttachments.length = 0; s.depthSlot.view = null;
    for (let i = 0; i < DS_FIELDS.length; i += 1) s.depthSlot[DS_FIELDS[i]] = undefined;
    s.depthMeta.textureId = 0; s.depthMeta.mipLevel = 0; s.depthMeta.baseLayer = 0; s.depthMeta.layerCount = 1; s.depthMeta.writable = false;
    s.desc.depthStencilAttachment = s.desc.label = s.desc.occlusionQuerySet = s.desc.maxDrawCount = s.desc.timestampWrites = undefined;
  }
  function copyClearValueInto(dst, src) {
    if (Array.isArray(src)) { dst.r = src[0] ?? 0; dst.g = src[1] ?? 0; dst.b = src[2] ?? 0; dst.a = src[3] ?? 1; }
    else if (src && typeof src === 'object') { dst.r = src.r ?? 0; dst.g = src.g ?? 0; dst.b = src.b ?? 0; dst.a = src.a ?? 1; }
    else { dst.r = 0; dst.g = 0; dst.b = 0; dst.a = 1; }
  }
  function clonePassDesc(desc) {
    const srcColors = Array.isArray(desc.colorAttachments) ? desc.colorAttachments : [], colorAttachments = new Array(srcColors.length);
    for (let i = 0; i < srcColors.length; i += 1) {
      const a = srcColors[i]; if (!a || !a.view) { colorAttachments[i] = null; continue; }
      const c = { view: a.view, loadOp: a.loadOp, storeOp: a.storeOp };
      if (a.resolveTarget !== undefined) c.resolveTarget = a.resolveTarget;
      if (a.loadOp === 'clear' && a.clearValue !== undefined) c.clearValue = { r: a.clearValue.r, g: a.clearValue.g, b: a.clearValue.b, a: a.clearValue.a };
      if (a.depthSlice !== undefined) c.depthSlice = a.depthSlice;
      if (a.textureId !== undefined) c.textureId = a.textureId;
      colorAttachments[i] = c;
    }
    const out = { colorAttachments };
    if (desc.label !== undefined) out.label = desc.label;
    if (desc.occlusionQuerySet !== undefined) out.occlusionQuerySet = desc.occlusionQuerySet;
    if (desc.maxDrawCount !== undefined) out.maxDrawCount = desc.maxDrawCount;
    if (desc.timestampWrites !== undefined) out.timestampWrites = desc.timestampWrites;
    const ds = desc.depthStencilAttachment;
    if (ds && ds.view) {
      const d = { view: ds.view };
      for (let i = 0; i < DS_FIELDS.length; i += 1) { const k = DS_FIELDS[i]; if (ds[k] !== undefined) d[k] = ds[k]; }
      out.depthStencilAttachment = d;
    }
    return out;
  }
  function createPendingPassRecorder(log) {
    return {
      _isLazyRenderPassRecorder: true,
      setPipeline(p) { pushOp(log, OP_PIPE).obj = p; },
      setVertexBuffer(slot, buf, off, size) { const s = pushOp(log, OP_VB); s.a = slot; s.obj = buf; s.b = off; s.c = size; },
      setIndexBuffer(buf, fmt, off, size) { const s = pushOp(log, OP_IB); s.obj = buf; s.str = fmt; s.a = off; s.b = size; },
      setViewport(x, y, w, h, minD, maxD) { const s = pushOp(log, OP_VP); s.a = x; s.b = y; s.c = w; s.d = h; s.e = minD; s.f = maxD; },
      setScissorRect(x, y, w, h) { const s = pushOp(log, OP_SC); s.a = x; s.b = y; s.c = w; s.d = h; },
      setBlendConstant(c) { const s = pushOp(log, OP_BC); if (Array.isArray(c)) { s.a = c[0]; s.b = c[1]; s.c = c[2]; s.d = c[3]; } else if (c) { s.a = c.r; s.b = c.g; s.c = c.b; s.d = c.a; } },
      setStencilReference(ref) { pushOp(log, OP_STENCIL).a = ref; },
      setBindGroup(slot, bg, dyn) { const s = pushOp(log, OP_BG); s.a = slot; s.obj = bg; copyDynInto(s, dyn); },
      end() {},
    };
  }
  function createLazyState() {
    const opLog = createOpLog();
    const pending = { active: false, hasClearOrDiscard: false, hasDiscard: false, hasResolveTarget: false, hasTimestampOrOcclusion: false, mustMaterialize: false, canClearFuse: false, decoded: null, origDescriptor: null, descScratch: createPassDescScratch(), opLog, recorderPass: createPendingPassRecorder(opLog) };
    return { pending, fusionClear: { active: false, descScratch: createPassDescScratch(), decoded: null }, prePass: { hasPipeline: false, hasVb: false, bgMask: 0, opLog: createOpLog() }, clearedAttsScratch: [], twinExcludeIdsScratch: new Set(), blendScratch: { r: 0, g: 0, b: 0, a: 0 } };
  }
  const getLazyState = (ps) => (!ps ? null : ps._lazyRenderPassState || (ps._lazyRenderPassState = createLazyState()));
  function resetPendingPass(pending) {
    pending.active = pending.hasClearOrDiscard = pending.hasDiscard = pending.hasResolveTarget = pending.hasTimestampOrOcclusion = pending.mustMaterialize = pending.canClearFuse = false;
    pending.decoded = pending.origDescriptor = null; clearPassDescScratch(pending.descScratch); clearOpLog(pending.opLog);
  }
  function clearPrePassState(ps, clearProcessorSlots, processor) {
    const st = ps && ps._lazyRenderPassState; if (!st || st.prePass.opLog.count === 0) return false;
    const pp = st.prePass, hadPipe = pp.hasPipeline, hadVb = pp.hasVb, hadBgMask = pp.bgMask;
    pp.hasPipeline = pp.hasVb = false; pp.bgMask = 0; clearOpLog(pp.opLog);
    if (clearProcessorSlots && processor) {
      if (hadPipe) { ps.activePipelineId = ps.activePipeline = ps.activePipelineMeta = ps.activePipelinePassFormatsChecked = null; ps.activePipelinePassPending = ps.activePipelinePassIncompatible = false; }
      if (hadVb && processor._boundVertexBuffers && processor._boundVertexBuffers.size > 0) { for (const e of processor._boundVertexBuffers.values()) { if (e) e.buffer = null; } processor._boundVertexBuffers.clear(); }
      for (let g = 0; hadBgMask !== 0 && g < 4; g += 1) {
        if ((hadBgMask & (1 << g)) === 0) continue;
        if (ps.activeGroupIds) ps.activeGroupIds[g] = 0;
        if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[g] = null;
        if (ps.activeGroupDescs) ps.activeGroupDescs[g] = null;
        if (ps.activeGroupDynamicOffsets) ps.activeGroupDynamicOffsets[g] = null;
        if (processor._boundBindGroups) processor._boundBindGroups.delete(g);
        if (g === 0) ps.group0Entry = null;
      }
    }
    return true;
  }
  function resetLazyStateOnFrameEnd(ps) {
    const st = ps && ps._lazyRenderPassState; if (!st) return;
    resetPendingPass(st.pending); st.fusionClear.active = false; st.fusionClear.decoded = null; clearPassDescScratch(st.fusionClear.descScratch);
    clearPrePassState(ps, false, null); st.clearedAttsScratch.length = 0; st.twinExcludeIdsScratch.clear(); if (ps) ps.pendingRenderPass = null;
  }
  const isFrameGraphTracerCapturing = (pd) => Boolean(pd && Object.prototype.hasOwnProperty.call(pd, 'beginExtensionRenderPass') && Object.prototype.hasOwnProperty.call(pd, 'executePresentRenderDraw') && Object.prototype.hasOwnProperty.call(pd, 'endPresentActivePass'));
  function markDescriptorTwinsWritten(twins, descScratch) {
    if (!twins || !descScratch || !descScratch.desc || typeof twins.hasAnyTwins !== 'function' || !twins.hasAnyTwins()) return;
    const rm = resolveTwinRefreshMod();
    const mark = (texId, texObj, mipLevel, baseLayer, layerCount) => {
      if (rm) { rm.markAttachmentSubresourceWritten(twins, texId, texObj, mipLevel, baseLayer, layerCount); return; }
      if (Number.isInteger(texId) && texId > 0) twins.markTextureWritten(texId);
      else if (texObj && typeof twins.markTextureObjectWritten === 'function') twins.markTextureObjectWritten(texObj);
    };
    const colors = descScratch.desc.colorAttachments, colorMeta = descScratch.colorMeta;
    for (let i = 0; Array.isArray(colors) && i < colors.length; i += 1) {
      const a = colors[i]; if (!a || !a.view) continue;
      const m = colorMeta && i < colorMeta.length ? colorMeta[i] : null;
      mark(m ? m.textureId : a.textureId, a.view.texture, m ? m.mipLevel : 0, m ? m.baseLayer : 0, m ? m.layerCount : 1);
    }
    const ds = descScratch.desc.depthStencilAttachment, dm = descScratch.depthMeta;
    if (ds && ds.view && (dm ? dm.writable : (!ds.depthReadOnly && ds.depthLoadOp !== undefined))) {
      mark(dm ? dm.textureId : ds.textureId, ds.view.texture, dm ? dm.mipLevel : 0, dm ? dm.baseLayer : 0, dm ? dm.layerCount : 1);
    }
  }
  function snapshotDescriptorIntoPending(pending, descriptor, timerActive, decoded) {
    const s = pending.descScratch; clearPassDescScratch(s);
    const srcColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : [];
    const decColors = decoded && Array.isArray(decoded.colors) ? decoded.colors : null;
    s.colorAttachments.length = srcColors.length;
    let hasClear = false, hasDiscard = false, hasResolve = false, hasAnyAtt = false;
    for (let i = 0; i < srcColors.length; i += 1) {
      const a = srcColors[i]; if (!a || !a.view) { s.colorAttachments[i] = null; continue; }
      hasAnyAtt = true;
      let slot = i < s.colorSlots.length ? s.colorSlots[i] : null;
      if (!slot) { slot = createColorSlot(); s.colorSlots.push(slot); }
      let meta = i < s.colorMeta.length ? s.colorMeta[i] : null;
      if (!meta) { meta = createAttMetaSlot(); s.colorMeta.push(meta); }
      slot.view = a.view; slot.resolveTarget = a.resolveTarget; slot.depthSlice = a.depthSlice; slot.textureId = a.textureId;
      slot.loadOp = a.loadOp === 'clear' ? 'clear' : 'load'; slot.storeOp = a.storeOp === 'discard' ? 'discard' : 'store';
      if (slot.loadOp === 'clear') { hasClear = true; copyClearValueInto(slot._clearColor, a.clearValue); slot.clearValue = slot._clearColor; } else slot.clearValue = undefined;
      if (slot.storeOp === 'discard') hasDiscard = true;
      if (a.resolveTarget != null) hasResolve = true;
      const dc = decColors && i < decColors.length ? decColors[i] : null;
      const dcv = dc && dc.view ? dc.view : null;
      const avd = a.view && (a.view.viewDesc || a.view.desc) ? (a.view.viewDesc || a.view.desc) : null;
      meta.textureId = pickNonNegInt(dc && dc.textureId, a.textureId, a.view && a.view.textureId, 0, 0);
      meta.mipLevel = pickNonNegInt(dcv && dcv.baseMipLevel, avd && avd.baseMipLevel, a.view && a.view.baseMipLevel, 0, 0);
      if (a.depthSlice !== undefined && Number.isFinite(a.depthSlice) && a.depthSlice >= 0) {
        meta.baseLayer = Math.floor(a.depthSlice); meta.layerCount = 1;
      } else {
        meta.baseLayer = pickNonNegInt(dcv && dcv.baseArrayLayer, avd && avd.baseArrayLayer, a.view && a.view.baseArrayLayer, 0, 0);
        const lc = pickNonNegInt(dcv && dcv.arrayLayerCount, avd && avd.arrayLayerCount, a.view && a.view.arrayLayerCount, 1, 1);
        meta.layerCount = lc > 0 ? lc : 1;
      }
      meta.writable = true;
      s.colorAttachments[i] = slot;
    }
    const srcDs = descriptor.depthStencilAttachment;
    if (srcDs && srcDs.view) {
      hasAnyAtt = true; const ds = s.depthSlot; ds.view = srcDs.view;
      for (let i = 0; i < DS_FIELDS.length; i += 1) { const k = DS_FIELDS[i]; ds[k] = srcDs[k]; }
      if (ds.depthLoadOp === 'clear' || ds.stencilLoadOp === 'clear') hasClear = true;
      if (ds.depthStoreOp === 'discard' || ds.stencilStoreOp === 'discard') hasDiscard = true;
      const dds = decoded && decoded.depthStencil ? decoded.depthStencil : null;
      const ddsv = dds && dds.view ? dds.view : null;
      const dvd = srcDs.view && (srcDs.view.viewDesc || srcDs.view.desc) ? (srcDs.view.viewDesc || srcDs.view.desc) : null;
      const dm = s.depthMeta;
      dm.textureId = pickNonNegInt(dds && dds.textureId, srcDs.textureId, srcDs.view && srcDs.view.textureId, 0, 0);
      dm.mipLevel = pickNonNegInt(ddsv && ddsv.baseMipLevel, dvd && dvd.baseMipLevel, srcDs.view && srcDs.view.baseMipLevel, 0, 0);
      dm.baseLayer = pickNonNegInt(ddsv && ddsv.baseArrayLayer, dvd && dvd.baseArrayLayer, srcDs.view && srcDs.view.baseArrayLayer, 0, 0);
      const dlc = pickNonNegInt(ddsv && ddsv.arrayLayerCount, dvd && dvd.arrayLayerCount, srcDs.view && srcDs.view.arrayLayerCount, 1, 1);
      dm.layerCount = dlc > 0 ? dlc : 1;
      dm.writable = Boolean((!ds.depthReadOnly && ds.depthLoadOp !== undefined) || (!ds.stencilReadOnly && ds.stencilLoadOp !== undefined));
      s.desc.depthStencilAttachment = ds;
    }
    s.desc.label = typeof descriptor.label === 'string' ? descriptor.label : undefined;
    s.desc.occlusionQuerySet = descriptor.occlusionQuerySet; s.desc.maxDrawCount = descriptor.maxDrawCount; s.desc.timestampWrites = descriptor.timestampWrites;
    const hasTsOrOcc = descriptor.timestampWrites !== undefined || descriptor.occlusionQuerySet !== undefined || timerActive;
    pending.hasClearOrDiscard = hasClear || hasDiscard; pending.hasDiscard = hasDiscard;
    pending.hasResolveTarget = hasResolve; pending.hasTimestampOrOcclusion = hasTsOrOcc;
    pending.mustMaterialize = pending.hasClearOrDiscard || hasResolve || hasTsOrOcc;
    pending.canClearFuse = hasClear && !hasDiscard && !hasResolve && !hasTsOrOcc;
    pending.origDescriptor = descriptor._isScratchPassDescriptor === true ? null : descriptor;
    return hasAnyAtt;
  }
  function canDecodedBeginRenderPassFuse(prevDec, nextDec) {
    if (!prevDec || !nextDec) return false;
    const pc = prevDec.colors, nc = nextDec.colors, pLen = Array.isArray(pc) ? pc.length : 0, nLen = Array.isArray(nc) ? nc.length : 0;
    if (pLen !== nLen) return false;
    for (let i = 0; i < pLen; i += 1) {
      const a = pc[i], b = nc[i];
      if ((!a) !== (!b) || (a && (a.textureId !== b.textureId || a.mipLevel !== b.mipLevel || a.arrayLayer !== b.arrayLayer || a.resolveTextureId || b.resolveTextureId || (a.loadOp === 'clear' && b.loadOp === 'clear')))) return false;
    }
    const pd = prevDec.depthStencil, nd = nextDec.depthStencil;
    return (!pd) === (!nd) && !(pd && (pd.textureId !== nd.textureId || pd.mipLevel !== nd.mipLevel || pd.arrayLayer !== nd.arrayLayer));
  }
  function tryFuseClearIntoPending(fusionClear, pending) {
    if (!fusionClear.active || pending.hasTimestampOrOcclusion || pending.hasResolveTarget) return false;
    const prev = fusionClear.descScratch.desc, next = pending.descScratch.desc, pc = prev.colorAttachments, nc = next.colorAttachments;
    if (pc.length !== nc.length) return false;
    for (let i = 0; i < pc.length; i += 1) {
      const a = pc[i], b = nc[i];
      if ((!a || !a.view) !== (!b || !b.view) || (a && a.view && (a.view !== b.view || a.depthSlice !== b.depthSlice || (a.loadOp === 'clear' && b.loadOp !== 'load')))) return false;
    }
    const pd = prev.depthStencilAttachment, nd = next.depthStencilAttachment;
    if ((!pd || !pd.view) !== (!nd || !nd.view) || (pd && pd.view && (pd.view !== nd.view || (pd.depthLoadOp === 'clear' && (nd.depthReadOnly || nd.depthLoadOp !== 'load')) || (pd.stencilLoadOp === 'clear' && (nd.stencilReadOnly || nd.stencilLoadOp !== 'load'))))) return false;
    for (let i = 0; i < pc.length; i += 1) { const a = pc[i], b = nc[i]; if (a && a.view && a.loadOp === 'clear') { b.loadOp = 'clear'; copyClearValueInto(b._clearColor, a.clearValue); b.clearValue = b._clearColor; } }
    if (pd && pd.view) { if (pd.depthLoadOp === 'clear') { nd.depthLoadOp = 'clear'; nd.depthClearValue = pd.depthClearValue; pending.descScratch.depthMeta.writable = true; } if (pd.stencilLoadOp === 'clear') { nd.stencilLoadOp = 'clear'; nd.stencilClearValue = pd.stencilClearValue; pending.descScratch.depthMeta.writable = true; } }
    pending.hasClearOrDiscard = pending.mustMaterialize = true; pending.canClearFuse = !pending.hasDiscard && !pending.hasResolveTarget && !pending.hasTimestampOrOcclusion;
    return true;
  }
  function openRawRenderPass(passDispatch, processor, desc, origDesc) {
    const ps = processor._presentState; let appliedTs = false;
    if (ps.timerSupported && desc.timestampWrites === undefined && canWritePassTimestamp(processor.passTimer)) {
      const pt = processor.passTimer, tsWrites = pt.getPassTimestampWrites(resolvePassLabel(pt, desc, ps.renderPassIdx), 'render', processor._resolveShaderHashForPipeline(ps.activePipelineId, 'render'));
      if (tsWrites) { desc.timestampWrites = tsWrites; appliedTs = true; if (origDesc) origDesc.timestampWrites = tsWrites; }
    }
    ps.renderPassIdx += 1;
    const passDesc = passDispatch._canReusePassDescScratch(ps.encoder) ? desc : clonePassDesc(desc);
    try { return ps.encoder.beginRenderPass(passDesc); }
    catch (err) { processor._recordOpValidationError('BeginRenderPass', err); return null; }
    finally { if (appliedTs) desc.timestampWrites = undefined; }
  }
  function replayCommonStateOp(processor, pass, e, direct, blendScratch, canReuse) {
    if (direct) {
      if (e.op === OP_PIPE && e.obj) pass.setPipeline(e.obj);
      else if (e.op === OP_VB && e.obj) { if (e.c !== undefined) pass.setVertexBuffer(e.a, e.obj, e.b, e.c); else pass.setVertexBuffer(e.a, e.obj, e.b); }
      else if (e.op === OP_IB && e.obj) { if (e.b !== undefined) pass.setIndexBuffer(e.obj, e.str, e.a, e.b); else pass.setIndexBuffer(e.obj, e.str, e.a); }
      else if (e.op === OP_VP) pass.setViewport(e.a, e.b, e.c, e.d, e.e, e.f);
      else if (e.op === OP_SC) pass.setScissorRect(e.a, e.b, e.c, e.d);
      else if (e.op === OP_BC) { if (canReuse) { blendScratch.r = e.a; blendScratch.g = e.b; blendScratch.b = e.c; blendScratch.a = e.d; pass.setBlendConstant(blendScratch); } else pass.setBlendConstant({ r: e.a, g: e.b, b: e.c, a: e.d }); }
      else if (e.op === OP_STENCIL) pass.setStencilReference(e.a);
      else if (e.op === OP_BG && e.obj) { if (e.hasDyn) pass.setBindGroup(e.a, e.obj, canReuse ? e.dynArr : e.dynArr.slice()); else pass.setBindGroup(e.a, e.obj); }
      return;
    }
    if (e.op === OP_VB && e.obj) processor._passSetVertexBuffer(pass, e.a, e.obj, e.b, e.c);
    else if (e.op === OP_IB && e.obj) processor._passSetIndexBuffer(pass, e.obj, e.str, e.a, e.b);
    else if (e.op === OP_VP) processor._passSetViewport(pass, e.a, e.b, e.c, e.d, e.e, e.f);
    else if (e.op === OP_SC) processor._passSetScissorRect(pass, e.a, e.b, e.c, e.d);
    else if (e.op === OP_BC) processor._passSetBlendConstant(pass, e.a, e.b, e.c, e.d);
    else if (e.op === OP_STENCIL) processor._passSetStencilReference(pass, e.a);
  }
  function materializeClearOnlyDescriptor(passDispatch, processor, descScratch, origDesc, opLog, blendScratch) {
    const ps = processor._presentState; if (!ps || !ps.encoder) return false;
    const desc = descScratch.desc;
    const canReuse = passDispatch._canReusePassDescScratch(ps.encoder), pass = openRawRenderPass(passDispatch, processor, desc, origDesc);
    if (!pass) return false;
    ps.renderPassOpened = true;
    markDescriptorTwinsWritten(processor._textureTwins || null, descScratch);
    if (opLog && opLog.count > 0) for (let i = 0, n = opLog.count; i < n; i += 1) { try { replayCommonStateOp(processor, pass, opLog.slots[i], true, blendScratch, canReuse); } catch (_) {} }
    try { pass.end(); } catch (err) { processor._recordOpValidationError('EndRenderPass', err); }
    passDispatch._lazyPassesClearOnlyMaterialized = (passDispatch._lazyPassesClearOnlyMaterialized || 0) + 1;
    return true;
  }
  function flushDeferredClearForFusion(passDispatch, processor) {
    const ps = processor && processor._presentState, st = ps && ps._lazyRenderPassState;
    if (!st || !st.fusionClear.active) return false;
    const fc = st.fusionClear; fc.active = false; fc.decoded = null;
    const didOpen = materializeClearOnlyDescriptor(passDispatch, processor, fc.descScratch, null, null, st.blendScratch);
    clearPassDescScratch(fc.descScratch);
    if (didOpen) { ps.chunkPassCount = (ps.chunkPassCount || 0) + 1; passDispatch._maybeFlushSubmitChunkAtPassBoundary(processor); }
    return didOpen;
  }
  function maybeStashPendingClearForFusion(passDispatch, processor, rsExt, nextCmd) {
    const ps = processor && processor._presentState, st = ps && ps._lazyRenderPassState;
    if (!st || !st.pending.active || !st.pending.canClearFuse || st.pending.opLog.count > 0 || !nextCmd) return false;
    if ((rsExt && rsExt._activePassProxies !== null) || !nextCmd._wgpuMeta || nextCmd._wgpuMeta.kind !== 'beginRenderPass' || !canDecodedBeginRenderPassFuse(st.pending.decoded, nextCmd._decoded)) return false;
    const tmp = st.fusionClear.descScratch; st.fusionClear.descScratch = st.pending.descScratch; st.pending.descScratch = tmp;
    st.fusionClear.decoded = st.pending.decoded; st.fusionClear.active = true; resetPendingPass(st.pending);
    ps.pendingRenderPass = ps.activePass = ps.activePassKind = ps.activeRenderPassDesc = null;
    ps.activeRenderPassIsSwapchain = ps.passHasAppliedAliasRemap = false; processor._clearPresentPassBindings();
    return true;
  }
  function hasClearedAttachmentConflict(pending, activeAtts, aliasDescs, hasConflictFn, scratch) {
    if (!pending.hasClearOrDiscard || !Array.isArray(activeAtts) || activeAtts.length === 0 || !hasConflictFn) return false;
    const desc = pending.descScratch.desc, colors = desc.colorAttachments, ds = desc.depthStencilAttachment;
    scratch.length = 0; let cIdx = 0;
    for (let i = 0; i < activeAtts.length; i += 1) {
      const a = activeAtts[i]; if (!a) continue;
      if (a.isColor) { while (cIdx < colors.length && (!colors[cIdx] || !colors[cIdx].view)) cIdx += 1; if (cIdx < colors.length && colors[cIdx].loadOp === 'clear') scratch.push(a); cIdx += 1; }
      else if (ds && ds.view && (ds.depthLoadOp === 'clear' || ds.stencilLoadOp === 'clear')) scratch.push(a);
    }
    if (scratch.length === 0) return false;
    const hit = Boolean(hasConflictFn(aliasDescs, scratch)); scratch.length = 0; return hit;
  }
  function beginLazyExtensionRenderPass(passDispatch, processor, descriptor, deps, fastPathMod) {
    const ps = processor._presentState;
    if (ps.activePass || ps.activePassKind !== null) processor._endPresentActivePass();
    if (!ps.encoder) return null;
    const st = getLazyState(ps);
    if (clearPrePassState(ps, true, processor)) passDispatch._prePassSwapchainPassesAvoided = (passDispatch._prePassSwapchainPassesAvoided || 0) + 1;
    const pending = st.pending; resetPendingPass(pending);
    const pendingDecoded = ps._pendingDecodedBeginRenderPass || null, timerActive = Boolean(ps.timerSupported && canWritePassTimestamp(processor.passTimer));
    if (!descriptor || typeof descriptor !== 'object' || !snapshotDescriptorIntoPending(pending, descriptor, timerActive, pendingDecoded)) { flushDeferredClearForFusion(passDispatch, processor); return null; }
    pending.decoded = pendingDecoded;
    if (st.fusionClear.active) {
      if (tryFuseClearIntoPending(st.fusionClear, pending)) {
        st.fusionClear.active = false; st.fusionClear.decoded = null; clearPassDescScratch(st.fusionClear.descScratch);
        passDispatch._lazyPassesClearFused = (passDispatch._lazyPassesClearFused || 0) + 1;
      } else { flushDeferredClearForFusion(passDispatch, processor); if (!ps.encoder) { resetPendingPass(pending); return null; } }
    }
    if (fastPathMod) fastPathMod.prepareBeginExtensionRenderPassAttachments(processor, ps, descriptor, deps.populateActiveRenderPassAttachmentsFromDescriptor, deps.populateActiveRenderPassAttachmentsFromDecoded);
    else deps.populateActiveRenderPassAttachmentsFromDescriptor(processor, ps, descriptor);
    pending.active = true; ps.pendingRenderPass = pending; ps.activePass = pending.recorderPass; ps.activePassKind = 'render';
    ps.activeRenderPassDesc = deps.snapshotRenderPassReloadDesc(ps, pending.descScratch.desc); ps.activeRenderPassIsSwapchain = ps.passHasAppliedAliasRemap = false;
    deps.clearRenderPassUsageTracking(ps); deps.clearDeferredRenderBindGroups(ps);
    passDispatch._updatePassFormatsFromDescriptor(processor, pending.descScratch.desc);
    if (fastPathMod) fastPathMod.markBeginExtensionRenderPassPopulated(ps, pending.recorderPass);
    if (deps.clearCachedPassTargetSize) deps.clearCachedPassTargetSize(ps);
    processor._resetActivePassState();
    if (isVisualProbeOn(passDispatch, processor)) passDispatch._beginVisualProbeRenderPass(processor, false, pending.descScratch.desc, null, null);
    return pending.recorderPass;
  }
  function bindResolvedSlot(passDispatch, processor, realPass, g, remapped, remappedDyn, defMask, fallbackBg, fallbackDyn, rsExt, twins, deps) {
    const ps = processor._presentState, remBg = getSlot(remapped, g), origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
    const bg = remBg || ((defMask & (1 << g)) !== 0 ? origBg : fallbackBg);
    if (!bg || bg === deps.SENTINEL_BOUND_BIND_GROUP) return false;
    const isAuto = Boolean((origBg && (origBg._aliasDesc || origBg._remappedForPipeline)) || (bg._aliasDesc || bg._remappedForPipeline));
    const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
    const gDesc = (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) || (rsExt && rsExt.bindGroupDescriptors && gId ? rsExt.bindGroupDescriptors.get(gId) || null : null);
    let dyn = isAuto ? null : (getSlot(remappedDyn, g) || fallbackDyn);
    if (dyn && dyn.length > 0 && gDesc && gDesc.dynamicSlotMeta) dyn = passDispatch._sanitizeDynamicOffsetsForGroup(processor, rsExt, gId, gDesc, dyn, deps.SKIP_TELEMETRY_SANITIZE_OPTS);
    try {
      processor._passSetBindGroup(realPass, g, bg, dyn);
      if (remBg) ps.passHasAppliedAliasRemap = true;
      if (rsExt && typeof rsExt._recordPassBindGroup === 'function') rsExt._recordPassBindGroup(realPass, g, bg, dyn, 'render');
      if (twins && typeof twins.markTextureWritten === 'function' && gDesc && gDesc.writableStorageTexIds) { for (let ti = 0; ti < gDesc.writableStorageTexIds.length; ti += 1) twins.markTextureWritten(gDesc.writableStorageTexIds[ti]); }
    } catch (err) { processor._recordOpValidationError('SetBindGroup', err); }
    return true;
  }
  function materializeLazyRenderPassForDraw(passDispatch, processor, rsExt, deps, fastPathMod) {
    const ps = processor._presentState, st = ps && ps._lazyRenderPassState;
    if (!st || !st.pending.active) return ps ? ps.activePass : null;
    const pending = st.pending, desc = pending.descScratch.desc; ps.pendingRenderPass = ps.activePass = null;
    if (!ps.encoder) { resetPendingPass(pending); ps.activePassKind = null; return null; }
    const twins = processor._textureTwins || null;
    const twinLazy = processor._twinLazyRefresh || null;
    const groupCount = typeof passDispatch._activeRenderLayoutGroupCount === 'function' ? passDispatch._activeRenderLayoutGroupCount(processor, ps) : 4;
    const allAliasDescs = deps.populateActiveAliasGroupDescs(ps);
    const activeAtts = ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0 ? ps.activeRenderPassAttachments : null;
    if (twins && typeof twins.refreshPendingTwins === 'function') {
      const rm = resolveTwinRefreshMod();
      const excludeIds = !twinLazy && rm && twins.dirtyCount > 0 ? rm.collectExcludedWritableAttachmentIds(twins, pending.descScratch, activeAtts, allAliasDescs, st.twinExcludeIdsScratch) : null;
      twins.refreshPendingTwins(ps.encoder, excludeIds);
    }
    const aliasDescs = groupCount < 4 ? deps.populateActiveAliasGroupDescs(ps, groupCount) : allAliasDescs;
    if (twinLazy && twinLazy.needsReadRefresh(ps, aliasDescs, groupCount)) {
      twinLazy.refreshPending(ps.encoder);
    }
    const clearedAttConflict = hasClearedAttachmentConflict(pending, activeAtts, aliasDescs, deps.hasRenderAttachmentTextureConflictSafe, st.clearedAttsScratch);
    let aliasRes = null;
    if (!clearedAttConflict) {
      const resolver = processor._passAliasResolver;
      if (resolver && typeof resolver.resolvePassAliases === 'function') {
        const aliasMask = deps.detectPotentialPassAliasMask(aliasDescs), hasAttConflict = deps.hasRenderAttachmentTextureConflictSafe(aliasDescs, activeAtts);
        if ((aliasMask !== 0 || hasAttConflict) && deps.canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask, hasAttConflict)) {
          const hadBefore = passDispatch._captureUnfixableTexCounts(resolver);
          try { aliasRes = resolver.resolvePassAliases(ps.encoder, aliasDescs, ps.activeGroupDynamicOffsets, activeAtts); passDispatch._passAliasResolutions += 1; if (aliasRes && aliasRes.postPassMerges) ps.pendingPostPassMerges = aliasRes.postPassMerges; }
          catch (err) { processor._recordOpValidationError('PassAliasResolve', err); }
          passDispatch._warnUnfixableTexAliases(processor, resolver, Boolean((aliasMask & 2) !== 0 || hasAttConflict), aliasRes, hadBefore);
        }
      }
      ps.aliasResolvedGen = ps.bindGroupStateGen;
      ps.aliasResolvedGroups = groupCount;
    } else {
      ps.aliasResolvedGen = -1;
      ps.aliasResolvedGroups = 0;
    }
    const realPass = openRawRenderPass(passDispatch, processor, desc, pending.origDescriptor);
    if (!realPass) {
      resetPendingPass(pending); ps.activePass = ps.activePassKind = null; if (fastPathMod) fastPathMod.markBeginExtensionRenderPassPopulated(ps, null);
      deps.clearActiveRenderPassAttachments(ps); processor._resetActivePassState(); return null;
    }
    ps.activePass = realPass; ps.activePassKind = 'render'; ps.renderPassOpened = true; ps.activeRenderPassIsSwapchain = ps.passHasAppliedAliasRemap = false;
    if (fastPathMod) fastPathMod.markBeginExtensionRenderPassPopulated(ps, realPass);
    markDescriptorTwinsWritten(twins, pending.descScratch);
    if (deps.notePassOpened) deps.notePassOpened(ps);
    if (deps.clearCachedPassTargetSize) deps.clearCachedPassTargetSize(ps);
    processor._resetActivePassState();
    if (rsExt) { if (rsExt._activePass === pending.recorderPass) rsExt._activePass = realPass; if (rsExt._passState && rsExt._passState.pass === pending.recorderPass) rsExt._passState.pass = realPass; }
    const rem = aliasRes && aliasRes.remappedBindGroups ? aliasRes.remappedBindGroups : null, remDyn = aliasRes && aliasRes.remappedDynamicOffsets ? aliasRes.remappedDynamicOffsets : null;
    const defMask = ps.deferredRenderBindGroupsMask || 0, prevFromV2Mask = ps.deferredRenderBindGroupFromV2Mask || 0, prevRemappedMask = ps.deferredRenderBindGroupIsRemappedMask || 0;
    const canReuse = passDispatch._canReusePassDescScratch(ps.encoder);
    if (!clearedAttConflict) deps.clearDeferredRenderBindGroups(ps);
    let emittedBgMask = 0, deferredPastLayoutMask = 0;
    for (let i = 0, n = pending.opLog.count; i < n; i += 1) {
      const e = pending.opLog.slots[i];
      try {
        if (e.op === OP_PIPE) { if (e.obj && e.obj.destroyed !== true) processor._passSetPipeline(realPass, e.obj); }
        else if (e.op === OP_BG) {
          if (clearedAttConflict) continue;
          const dyn = e.hasDyn ? (canReuse ? e.dynArr : e.dynArr.slice()) : null;
          if (e.a >= 0 && e.a < 4) {
            if (e.a >= groupCount) {
              const curBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[e.a] : null;
              if (curBg && curBg !== deps.SENTINEL_BOUND_BIND_GROUP) deferredPastLayoutMask = (deferredPastLayoutMask | (1 << e.a)) >>> 0;
            } else if (bindResolvedSlot(passDispatch, processor, realPass, e.a, rem, remDyn, defMask, e.obj, dyn, rsExt, twins, deps)) {
              emittedBgMask |= (1 << e.a);
            }
          } else if (e.obj) processor._passSetBindGroup(realPass, e.a, e.obj, dyn || undefined);
        } else replayCommonStateOp(processor, realPass, e, false, st.blendScratch, canReuse);
      } catch (err) { processor._recordOpValidationError('LazyPassReplay', err); }
    }
    if (!clearedAttConflict) {
      for (let g = 0; g < 4; g += 1) {
        if (g >= groupCount) {
          const curBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
          if (curBg && curBg !== deps.SENTINEL_BOUND_BIND_GROUP) deferredPastLayoutMask = (deferredPastLayoutMask | (1 << g)) >>> 0;
          continue;
        }
        if ((emittedBgMask & (1 << g)) === 0) bindResolvedSlot(passDispatch, processor, realPass, g, rem, remDyn, defMask, null, ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null, rsExt, twins, deps);
      }
      if (deferredPastLayoutMask !== 0) {
        ps.deferredRenderBindGroupsMask = deferredPastLayoutMask;
        ps.deferredRenderBindGroupFromV2Mask = (prevFromV2Mask & deferredPastLayoutMask) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (prevRemappedMask & deferredPastLayoutMask) >>> 0;
      }
      if (aliasRes) passDispatch._lazyPreOpenAliasAvoidedReopens = (passDispatch._lazyPreOpenAliasAvoidedReopens || 0) + 1;
    }
    resetPendingPass(pending); return realPass;
  }
  function endLazyRenderPassIfPending(passDispatch, processor, deps) {
    const ps = processor._presentState, st = ps && ps._lazyRenderPassState;
    if (st && st.fusionClear.active) flushDeferredClearForFusion(passDispatch, processor);
    if (!st || !st.pending.active) return false;
    const pending = st.pending, mustMat = pending.mustMaterialize, recorderRef = pending.recorderPass;
    ps.pendingRenderPass = ps.activePass = ps.activePassKind = null;
    let materialized = false;
    if (mustMat && ps.encoder) materialized = materializeClearOnlyDescriptor(passDispatch, processor, pending.descScratch, pending.origDescriptor, pending.opLog, st.blendScratch);
    else passDispatch._lazyPassesElided = (passDispatch._lazyPassesElided || 0) + 1;
    if (isVisualProbeOn(passDispatch, processor)) passDispatch._flushVisualProbeActivePass(processor);
    resetPendingPass(pending); ps.activeRenderPassDesc = null; ps.activeRenderPassIsSwapchain = ps.passHasAppliedAliasRemap = false;
    if (deps.invalidateDrawWatermarks) deps.invalidateDrawWatermarks(ps);
    if (deps.clearCachedPassTargetSize) deps.clearCachedPassTargetSize(ps);
    deps.clearActiveRenderPassAttachments(ps); deps.clearRenderPassReloadScratch(ps); deps.clearRenderPassUsageTracking(ps); deps.clearDeferredRenderBindGroups(ps);
    passDispatch._computePassHasPipeline = ps.computePassHasPipeline = false; passDispatch._flushPendingPostPassMerges(processor); processor._clearPresentPassBindings();
    const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
    if (rsExt) {
      if (typeof rsExt._resetPassState === 'function') rsExt._resetPassState(null);
      if (typeof rsExt._clearActivePassFormats === 'function' && rsExt._activePass === recorderRef) rsExt._clearActivePassFormats();
      if (rsExt._activePass === recorderRef) rsExt._activePass = null;
      if (ps.encoder && typeof rsExt._flushActivePassProxies === 'function') { try { rsExt._flushActivePassProxies(ps.encoder); } catch (err) { processor._recordOpValidationError('EndRenderPass', err); } }
    }
    ps.activeComputePassDispatches = 0;
    if (materialized) { ps.chunkPassCount = (ps.chunkPassCount || 0) + 1; passDispatch._maybeFlushSubmitChunkAtPassBoundary(processor); }
    return true;
  }
  function recordPrePassPipeline(processor, ps, cmd, basePipeline) {
    const pp = getLazyState(ps).prePass; pp.hasPipeline = true; const s = pushOp(pp.opLog, OP_PIPE); s.a = cmd.pipelineId; s.obj = basePipeline;
    ps.activePipelineId = cmd.pipelineId; ps.activePipelineMeta = processor._pipelineMeta.get(cmd.pipelineId) || null; ps.activePipeline = basePipeline;
    ps.specializedActiveKey = null; ps.autoLayoutBoundGroupsMask = 0; ps.activePipelinePassPending = ps.activePipelinePassIncompatible = false;
    ps.activePipelinePassFormatsChecked = ps.verifiedRenderPass = null; ps.lastWatermarkRenderIdentityGen = -1;
    if (basePipeline) { if (processor._pipelineBudget) processor._pipelineBudget.noteUsed('render', cmd.pipelineId); }
    else if (!processor.isAsyncPipelinePending(cmd.pipelineId)) { processor._recordOpValidationError('SetPipeline', `render pipeline ${cmd.pipelineId} not found`); if (processor._bgTrace) processor._bgTrace.noteUnknownObject('rp', cmd.pipelineId, 'set_pipeline', 0, processor); }
  }
  function recordPrePassVertexBuffer(passDispatch, processor, ps, cmd, buffer) {
    passDispatch._everSawSetVertexBuffer = true; processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
    const pp = getLazyState(ps).prePass; pp.hasVb = true; const s = pushOp(pp.opLog, OP_VB); s.a = cmd.slot; s.obj = buffer; s.b = cmd.offset; s.c = cmd.size;
  }
  const recordPrePassIndexBuffer = (ps, c, buf) => { const s = pushOp(getLazyState(ps).prePass.opLog, OP_IB); s.obj = buf; s.str = c.indexFormat; s.a = c.offset; s.b = c.size; };
  function recordPrePassBindGroup(passDispatch, processor, ps, cmd, bindGroup, bgMeta, extBgDesc) {
    passDispatch._recordActiveGroupSlot(processor, cmd.groupIndex, cmd.bindGroupId, bindGroup, extBgDesc, cmd.dynamicOffsets, null);
    const pp = getLazyState(ps).prePass; if (cmd.groupIndex >= 0 && cmd.groupIndex < 4) pp.bgMask = (pp.bgMask | (1 << cmd.groupIndex)) >>> 0;
    const s = pushOp(pp.opLog, OP_BG); s.a = cmd.groupIndex; s.b = cmd.bindGroupId; s.obj = bindGroup; s.obj2 = bgMeta; s.obj3 = extBgDesc; copyDynInto(s, cmd.dynamicOffsets);
  }
  function recordPrePassStateCmd(ps, cmd) {
    const log = getLazyState(ps).prePass.opLog;
    if (cmd.type === 'setViewport') { const s = pushOp(log, OP_VP); s.a = cmd.x; s.b = cmd.y; s.c = cmd.width; s.d = cmd.height; s.e = cmd.minDepth; s.f = cmd.maxDepth; }
    else if (cmd.type === 'setScissorRect') { const s = pushOp(log, OP_SC); s.a = cmd.x; s.b = cmd.y; s.c = cmd.width; s.d = cmd.height; }
    else if (cmd.type === 'setBlendConstant') { const s = pushOp(log, OP_BC); s.a = cmd.r; s.b = cmd.g; s.c = cmd.b; s.d = cmd.a; }
    else if (cmd.type === 'setStencilReference') pushOp(log, OP_STENCIL).a = cmd.reference;
  }
  function maybeRecordPrePassRenderStateCmd(ps, cmd) {
    const st = ps && ps._lazyRenderPassState;
    if (!st || st.prePass.opLog.count === 0 || !cmd || cmd._wgpuMeta || typeof cmd.run !== 'function') return false;
    pushOp(st.prePass.opLog, OP_RUN).obj = cmd; return true;
  }
  function replayPrePassStateToPass(passDispatch, processor, pass, rsExt, passControl, overLimitBgMeta) {
    const ps = processor._presentState, st = ps && ps._lazyRenderPassState;
    if (!st || st.prePass.opLog.count === 0 || !pass) return;
    const pp = st.prePass, log = pp.opLog, n = log.count, canReuse = passDispatch._canReusePassDescScratch(ps.encoder);
    pp.hasPipeline = pp.hasVb = false; pp.bgMask = 0;
    const apsBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
    for (let i = 0; i < n; i += 1) {
      const e = log.slots[i];
      if (e.op === OP_PIPE) {
        const pid = e.a, livePipe = processor.pipelines.get(pid) || e.obj || null;
        if (ps.activePipelineId === pid && ps.specializedActiveKey === null && !ps.activePipelinePassPending && !ps.activePipelinePassIncompatible && livePipe && livePipe === ps.activePipeline && livePipe.destroyed !== true && ps.activePipelinePassFormatsChecked === ps.activePassFormats && processor._activePassState && processor._activePassState.pipeline === livePipe) {
          processor._redundantStateCallsSkipped += 1; processor._redundantStateSkippedBreakdown.pipeline += 1; continue;
        }
        ps.activePipelineId = pid; ps.activePipelineMeta = processor._pipelineMeta.get(pid) || null; ps.specializedActiveKey = null; ps.autoLayoutBoundGroupsMask = 0;
        ps.activePipelinePassPending = ps.activePipelinePassIncompatible = false; ps.activePipelinePassFormatsChecked = null;
        if (rsExt && typeof rsExt._onPassPipelineLayoutChange === 'function') {
          const isAuto = Boolean(rsExt.renderPipelineAutoLayoutMeta && rsExt.renderPipelineAutoLayoutMeta.has(pid));
          const rLid = !isAuto && ps.activePipelineMeta && ps.activePipelineMeta.layoutId ? ps.activePipelineMeta.layoutId : 0;
          rsExt._onPassPipelineLayoutChange(pass, rLid > 0 ? rLid : -(pid || 1), 'render');
        }
        if (livePipe) {
          const c = passDispatch._resolvePassCompatibleRenderPipeline(processor, pid, livePipe, rsExt, passDispatch._scratchPassCompatResult);
          ps.activePipelinePassFormatsChecked = ps.activePassFormats;
          if (c.status === 'pending') { ps.activePipeline = null; ps.activePipelinePassPending = true; }
          else if (c.status === 'incompatible' || !c.pipeline) { ps.activePipeline = null; ps.activePipelinePassIncompatible = true; }
          else { try { processor._passSetPipeline(pass, c.pipeline); ps.activePipeline = c.pipeline; } catch (err) { ps.activePipeline = null; processor._recordOpValidationError('SetPipeline', err); } }
        } else ps.activePipeline = null;
      } else if (e.op === OP_BG && e.obj) {
        if (ps.passHasAppliedAliasRemap && e.a >= 0 && e.a < 4 && apsBgs && apsBgs[e.a]) continue;
        try {
          const bgRes = passDispatch._applyBindGroupWithAutoLayoutGuard(processor, pass, false, e.a, e.b, e.obj, e.obj3, e.hasDyn ? (canReuse ? e.dynArr : e.dynArr.slice()) : null, false, rsExt, null, passControl, null, passDispatch._scratchApplyBgResult);
          if (bgRes.overLimits) processor._bindPresentBindGroup(e.a, e.b, null, e.obj2 || overLimitBgMeta);
          else if (bgRes.remappedBg && bgRes.remappedBg !== e.obj) processor._bindPresentBindGroup(e.a, e.b, bgRes.remappedBg, e.obj2);
        } catch (err) { processor._recordOpValidationError('SetBindGroup', err); }
      } else if (e.op === OP_RUN && e.obj && typeof e.obj.run === 'function') {
        try { e.obj.run(passControl); } catch (err) { processor._recordOpValidationError('RenderStatePassCommand', err); }
      } else { try { replayCommonStateOp(processor, pass, e, false, st.blendScratch, canReuse); } catch (err) { processor._recordOpValidationError('PrePassReplay', err); } }
    }
    clearOpLog(log);
  }

  const api = Object.freeze({
    getLazyState, resetLazyStateOnFrameEnd, clearPrePassState, isFrameGraphTracerCapturing,
    beginLazyExtensionRenderPass, materializeLazyRenderPassForDraw, endLazyRenderPassIfPending,
    maybeStashPendingClearForFusion, flushDeferredClearForFusion,
    recordPrePassPipeline, recordPrePassVertexBuffer, recordPrePassIndexBuffer, recordPrePassBindGroup,
    recordPrePassStateCmd, maybeRecordPrePassRenderStateCmd, replayPrePassStateToPass,
  });
  if (root && typeof root === 'object') root.PlayGta6WgpuLazyRenderPass = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
