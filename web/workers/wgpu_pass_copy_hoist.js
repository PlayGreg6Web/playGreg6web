'use strict';

// Pre-replay copyBuffer hoisting + same-target render-pass & compute-pass coalescing (#2419).
// Render: BeginPass1 ... [Body1] ... EndPass1 -> [0..K copyBuffer] -> BeginPass2(same targets, load).
// Compute: [Compute C1 (>=1 dispatch)] -> [1..K copyBuffer] -> [Compute C2 (... >=1 dispatch)].
// Hoists hazard-free copies in exact order before pass/segment start to eliminate pass splits.
// Zero external dependencies; zero per-frame allocations (reusable scratch arrays/sets).
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6WgpuPassCopyHoist) and Node CommonJS.
(function initPlayGta6WgpuPassCopyHoist(root) {
  if (root && typeof root === 'object' && root.PlayGta6WgpuPassCopyHoist) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6WgpuPassCopyHoist;
    return;
  }

  const INDIRECT_DRAW_BYTES = 16;
  const INDIRECT_DRAW_INDEXED_BYTES = 20;
  const INDIRECT_DISPATCH_BYTES = 12;
  const DYN_VIEWPORT = 1;
  const DYN_SCISSOR = 2;
  const DYN_BLEND_CONST = 4;
  const DYN_STENCIL_REF = 8;

  function createFootprint() {
    return {
      hasDraw: false, hasUnknown: false, hasUnknownWritableTex: false, hasObjKeys: false,
      mutatedDynMask: 0, preDrawDynMask: 0,
      readBufKeys: [], readBufStarts: [], readBufEnds: [], readBufCount: 0, readBufKeySet: new Set(),
      writableBufs: new Set(), writableTexs: new Set(), sampledTexs: new Set(),
    };
  }

  function createActiveSlots() {
    return [
      { active: false, known: false, recorded: false, desc: null, dynOffsets: null },
      { active: false, known: false, recorded: false, desc: null, dynOffsets: null },
      { active: false, known: false, recorded: false, desc: null, dynOffsets: null },
      { active: false, known: false, recorded: false, desc: null, dynOffsets: null },
    ];
  }

  function clearActiveSlots(slots) {
    for (let g = 0; g < 4; g += 1) {
      const s = slots[g];
      s.active = s.known = s.recorded = false;
      s.desc = s.dynOffsets = null;
    }
  }

  function markActiveSlotsUnrecorded(slots) {
    for (let g = 0; g < 4; g += 1) slots[g].recorded = false;
  }

  function resetFootprint(fp) {
    fp.hasDraw = fp.hasUnknown = fp.hasUnknownWritableTex = fp.hasObjKeys = false;
    fp.mutatedDynMask = 0;
    fp.preDrawDynMask = 0;
    for (let i = 0, n = fp.readBufCount; i < n; i += 1) fp.readBufKeys[i] = null;
    fp.readBufCount = 0;
    fp.readBufKeySet.clear();
    fp.writableBufs.clear();
    fp.writableTexs.clear();
    fp.sampledTexs.clear();
  }

  let fallbackScratch = null;
  function getScratch(processor) {
    const create = () => ({ out: [], hoistedCopies: [], passBody: [], p1: createFootprint(), p2: createFootprint(), activeSlots: createActiveSlots() });
    if (processor && typeof processor === 'object') {
      return processor._passCopyHoistScratch || (processor._passCopyHoistScratch = create());
    }
    return fallbackScratch || (fallbackScratch = create());
  }

  function clearCmdArray(arr) {
    for (let i = 0, n = arr.length; i < n; i += 1) arr[i] = null;
    arr.length = 0;
  }

  function intervalsOverlap(aStart, aEnd, bStart, bEnd) {
    return aStart < bEnd && bStart < aEnd;
  }

  function addReadBufRange(fp, key, start, end) {
    const idx = fp.readBufCount;
    fp.readBufKeys[idx] = key; fp.readBufStarts[idx] = start; fp.readBufEnds[idx] = end;
    fp.readBufCount = idx + 1;
    fp.readBufKeySet.add(key);
    if (typeof key !== 'number') fp.hasObjKeys = true;
  }

  function overlapsReadBufRange(fp, key, start, end) {
    if (!fp.readBufKeySet.has(key)) return false;
    const keys = fp.readBufKeys, starts = fp.readBufStarts, ends = fp.readBufEnds;
    for (let i = 0, n = fp.readBufCount; i < n; i += 1) {
      if (keys[i] === key && intervalsOverlap(starts[i], ends[i], start, end)) return true;
    }
    return false;
  }

  const isBeginRenderPass = (cmd) => Boolean(cmd && typeof cmd === 'object' && cmd._decoded && (cmd.type === 'beginRenderPass' || (cmd.type === 'renderState' && cmd._wgpuMeta && cmd._wgpuMeta.kind === 'beginRenderPass')));
  const isEndRenderPass = (cmd) => Boolean(cmd && typeof cmd === 'object' && (cmd.type === 'endRenderPass' || (cmd.type === 'renderState' && cmd._wgpuMeta && cmd._wgpuMeta.kind === 'endRenderPass')));
  const normalizeLoadOp = (v) => (v === 'load' || v === 1 ? 'load' : v === 'clear' || v === 2 ? 'clear' : (v === 'undefined' || v === 0 || v === undefined ? 'undefined' : 'unknown'));
  const normalizeStoreOp = (v, colorDefaultStore) => (v === 'store' || v === 1 ? 'store' : v === 'discard' || v === 2 ? 'discard' : (v === 'undefined' || v === 0 || v === undefined ? (colorDefaultStore ? 'store' : 'undefined') : 'unknown'));

  function classifyDynamicRenderStateMask(cmd) {
    if (!cmd || cmd._wgpuMeta || cmd._rsPassOp || cmd.kind !== undefined) return 0;
    if (typeof cmd.minDepth === 'number' && typeof cmd.maxDepth === 'number' && typeof cmd.width === 'number') return DYN_VIEWPORT;
    if (typeof cmd.x === 'number' && typeof cmd.y === 'number' && typeof cmd.width === 'number' && typeof cmd.height === 'number' && cmd.minDepth === undefined) return DYN_SCISSOR;
    if (typeof cmd.r === 'number' && typeof cmd.g === 'number' && typeof cmd.b === 'number' && typeof cmd.a === 'number') return DYN_BLEND_CONST;
    return typeof cmd.reference === 'number' ? DYN_STENCIL_REF : 0;
  }

  function recordDynamicStateMask(fp, mask) {
    fp.mutatedDynMask |= mask;
    if (!fp.hasDraw) fp.preDrawDynMask |= mask;
  }

  function hasPassSpecialFlags(cmd) {
    const dec = cmd._decoded;
    return Boolean(
      cmd.timestampWrites != null || cmd.occlusionQuerySet != null ||
      cmd._hasProxies === true || cmd._useProxy === true || cmd.hasProxies === true || cmd.proxy != null ||
      (dec && (dec.timestampWrites != null || dec.occlusionQuerySet != null || dec.hasProxies === true || dec.proxy != null))
    );
  }

  function attachmentViewsMatch(a, b) {
    if ((a.mipLevel || 0) !== (b.mipLevel || 0) || (a.arrayLayer || 0) !== (b.arrayLayer || 0)) return false;
    if (a.depthSlice !== b.depthSlice || (a.sampleCount || 0) !== (b.sampleCount || 0)) return false;
    const va = a.view, vb = b.view;
    if (va === vb) return true;
    return (va ? va.format : undefined) === (vb ? vb.format : undefined) &&
      (va ? va.dimension : undefined) === (vb ? vb.dimension : undefined) &&
      (va ? va.aspect : undefined) === (vb ? vb.aspect : undefined) &&
      ((va && va.baseMipLevel) || 0) === ((vb && vb.baseMipLevel) || 0) &&
      ((va && va.baseArrayLayer) || 0) === ((vb && vb.baseArrayLayer) || 0) &&
      (va ? va.mipLevelCount : undefined) === (vb ? vb.mipLevelCount : undefined) &&
      (va ? va.arrayLayerCount : undefined) === (vb ? vb.arrayLayerCount : undefined);
  }

  function attachmentResolversMatch(r1, r2) {
    if (r1 === r2) return true;
    if (!r1 || !r2 || typeof r1 !== 'object' || typeof r2 !== 'object') return false;
    const t1 = r1._wgpuOwnerTexture || r1.texture || null;
    const t2 = r2._wgpuOwnerTexture || r2.texture || null;
    return Boolean(t1 && t2 && t1 === t2);
  }

  function canCoalesceDepthStencilAspect(s1Raw, s2Raw, l2Raw) {
    const s1 = normalizeStoreOp(s1Raw, false), s2 = normalizeStoreOp(s2Raw, false), l2 = normalizeLoadOp(l2Raw);
    if (s1 === 'discard' || s2 === 'discard' || s1 === 'unknown' || s2 === 'unknown' || s1 !== s2) return false;
    return l2 === 'load' || (l2 === 'undefined' && s2 === 'undefined');
  }

  function canCoalesceRenderPasses(p1, p2) {
    if (!isBeginRenderPass(p1) || !isBeginRenderPass(p2) || p1.type !== p2.type) return false;
    if (hasPassSpecialFlags(p1) || hasPassSpecialFlags(p2)) return false;
    if (typeof p1._targetIsSwapchain === 'boolean' && typeof p2._targetIsSwapchain === 'boolean' && p1._targetIsSwapchain !== p2._targetIsSwapchain) return false;
    const d1 = p1._decoded, d2 = p2._decoded;
    if (!d1 || !d2 || !Array.isArray(d1.colors) || !Array.isArray(d2.colors)) return false;
    if ((d1.sampleCount || 0) !== (d2.sampleCount || 0) || d1.colors.length !== d2.colors.length) return false;

    const colorLen = d1.colors.length;
    const r1 = p1._resolvers || null, r2 = p2._resolvers || null;
    if (r1 && r2 && (!Array.isArray(r1.colors) || !Array.isArray(r2.colors) || r1.colors.length !== colorLen || r2.colors.length !== colorLen)) return false;

    let hasAnyAttachment = false;
    for (let i = 0; i < colorLen; i += 1) {
      const c1 = d1.colors[i], c2 = d2.colors[i];
      if (!c1 && !c2) continue;
      if (!c1 || !c2 || !(c1.textureId > 0) || c1.textureId !== c2.textureId) return false;
      if (c1.resolveTextureId || c2.resolveTextureId || c1.resolveTarget != null || c2.resolveTarget != null) return false;
      if (!attachmentViewsMatch(c1, c2)) return false;
      if (r1 && r2 && !attachmentResolversMatch(r1.colors[i], r2.colors[i])) return false;
      if (normalizeStoreOp(c1.storeOp, true) !== 'store' || normalizeStoreOp(c2.storeOp, true) !== 'store') return false;
      if (normalizeLoadOp(c2.loadOp) !== 'load') return false;
      hasAnyAttachment = true;
    }

    const ds1 = d1.depthStencil || null, ds2 = d2.depthStencil || null;
    if ((!ds1) !== (!ds2)) return false;
    if (ds1) {
      if (!(ds1.textureId > 0) || ds1.textureId !== ds2.textureId) return false;
      if (ds1.resolveTextureId || ds2.resolveTextureId || ds1.resolveTarget != null || ds2.resolveTarget != null) return false;
      if (!attachmentViewsMatch(ds1, ds2)) return false;
      if (r1 && r2 && !attachmentResolversMatch(r1.depthStencil, r2.depthStencil)) return false;
      const dRo1 = Boolean(ds1.depthReadOnly), dRo2 = Boolean(ds2.depthReadOnly);
      const sRo1 = Boolean(ds1.stencilReadOnly), sRo2 = Boolean(ds2.stencilReadOnly);
      if (dRo1 !== dRo2 || sRo1 !== sRo2) return false;
      if (!dRo1 && !canCoalesceDepthStencilAspect(ds1.depthStoreOp, ds2.depthStoreOp, ds2.depthLoadOp)) return false;
      if (!sRo1 && !canCoalesceDepthStencilAspect(ds1.stencilStoreOp, ds2.stencilStoreOp, ds2.stencilLoadOp)) return false;
      hasAnyAttachment = true;
    }
    return hasAnyAttachment;
  }

  function resolveBindGroupDesc(processor, rsExt, cmd, bgId) {
    if (cmd && cmd.bindGroupDesc && typeof cmd.bindGroupDesc === 'object') return cmd.bindGroupDesc;
    if (cmd && !cmd._rsSetBindGroup && cmd.bindGroup && cmd.bindGroup._aliasDesc) return cmd.bindGroup._aliasDesc;
    if (bgId > 0) {
      const d =
        (rsExt && rsExt.bindGroupDescriptors && typeof rsExt.bindGroupDescriptors.get === 'function' && rsExt.bindGroupDescriptors.get(bgId)) ||
        (processor && processor.bindGroupDescriptors && typeof processor.bindGroupDescriptors.get === 'function' && processor.bindGroupDescriptors.get(bgId)) ||
        (processor && processor.bindGroupDescs && typeof processor.bindGroupDescs.get === 'function' && processor.bindGroupDescs.get(bgId)) ||
        null;
      if (d) return d;
      if (processor && processor.bindGroups && typeof processor.bindGroups.get === 'function') {
        const bg = processor.bindGroups.get(bgId);
        if (bg && bg._aliasDesc) return bg._aliasDesc;
      }
    }
    return (cmd && cmd.bindGroup && cmd.bindGroup._aliasDesc) || null;
  }

  function inspectBindGroupDesc(bgDesc, dynOffsets, fp) {
    const list = bgDesc && (Array.isArray(bgDesc.resources) ? bgDesc.resources : Array.isArray(bgDesc.entries) ? bgDesc.entries : null);
    if (!list) { fp.hasUnknown = true; return; }
    const dynSlotMeta = Array.isArray(bgDesc.dynamicSlotMeta) ? bgDesc.dynamicSlotMeta : null;
    for (let i = 0, len = list.length; i < len; i += 1) {
      const e = list[i];
      if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
      const rawType = e.bufferType || (e.type !== 'buffer' ? e.type : null) || e.kind || null;
      const br = e.boundResource || e.resource || null;
      const isBuf = Boolean(
        typeof e.isWritableBuffer === 'boolean' || e.isReadOnlyBuffer === true || e.isUniformBuffer === true ||
        rawType === 'storage' || rawType === 'read-only-storage' || rawType === 'uniform' ||
        (Number.isInteger(e.bufferId) && e.bufferId > 0) || e.buffer || e.bufferObj || (br && br.buffer)
      );
      if (isBuf) {
        let writable;
        if (typeof e.isWritableBuffer === 'boolean') writable = e.isWritableBuffer;
        else if (rawType === 'storage' || e.access === 'read-write') writable = true;
        else if (e.isReadOnlyBuffer === true || e.isUniformBuffer === true || rawType === 'uniform' || rawType === 'read-only-storage' || e.access === 'read-only') writable = false;
        else { fp.hasUnknown = true; return; }
        const key = Number.isInteger(e.bufferId) && e.bufferId > 0 ? e.bufferId : (e.buffer || e.bufferObj || (br && br.buffer) || null);
        if (!key) { fp.hasUnknown = true; return; }
        const baseOff = typeof e.offset === 'number' && Number.isFinite(e.offset) && e.offset >= 0 ? e.offset
          : br && typeof br.offset === 'number' && Number.isFinite(br.offset) && br.offset >= 0 ? br.offset : 0;
        const rawSize = typeof e.size === 'number' && Number.isFinite(e.size) && e.size > 0 ? e.size
          : br && typeof br.size === 'number' && Number.isFinite(br.size) && br.size > 0 ? br.size : 0;
        let rStart = baseOff, rEnd = rawSize > 0 ? baseOff + rawSize : Infinity;
        if (e.hasDynamicOffset === true) {
          const dynIdx = e.dynamicOffsetIndex;
          const dOff = Number.isInteger(dynIdx) && dynIdx >= 0 && dynOffsets && dynIdx < dynOffsets.length ? dynOffsets[dynIdx] : -1;
          const slotMeta = dynSlotMeta && dynIdx >= 0 ? dynSlotMeta[dynIdx] : null;
          const validDyn = typeof dOff === 'number' && Number.isFinite(dOff) && Number.isInteger(dOff) && dOff >= 0 &&
            rawSize > 0 && (!slotMeta || slotMeta.bufferSize == null || baseOff + dOff + rawSize <= slotMeta.bufferSize);
          if (validDyn) { rStart = baseOff + dOff; rEnd = rStart + rawSize; }
          else { rStart = 0; rEnd = Infinity; }
        }
        if (writable) {
          fp.writableBufs.add(key);
          if (typeof key !== 'number') fp.hasObjKeys = true;
        }
        addReadBufRange(fp, key, rStart, rEnd);
        continue;
      }
      const isWritableTex = Boolean(
        e.isWritableTexture === true || e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write' ||
        rawType === 'storage-texture' || rawType === 'write-only' || rawType === 'read-write'
      );
      const texKey = Number.isInteger(e.planeTextureId) && e.planeTextureId > 0 ? e.planeTextureId
        : Number.isInteger(e.textureId) && e.textureId > 0 ? e.textureId
          : (e.texture || e.textureObj || (br && (br._wgpuOwnerTexture || br.texture)) || null);
      if (isWritableTex) {
        if (texKey) { fp.writableTexs.add(texKey); if (typeof texKey !== 'number') fp.hasObjKeys = true; }
        else fp.hasUnknownWritableTex = true;
      } else if (texKey && (typeof texKey === 'number' || e.isSampledTexture === true || rawType === 'texture' || rawType === 'sampled-texture' || rawType === 'read-only-storage-texture' || e.texture || e.textureObj)) {
        fp.sampledTexs.add(texKey);
        if (typeof texKey !== 'number') fp.hasObjKeys = true;
      }
    }
    if (Array.isArray(bgDesc.writableStorageTexIds)) {
      for (let i = 0; i < bgDesc.writableStorageTexIds.length; i += 1) {
        if (bgDesc.writableStorageTexIds[i] > 0) fp.writableTexs.add(bgDesc.writableStorageTexIds[i]);
      }
    }
  }

  function inspectBindGroupCmd(cmd, bgId, dynOffsets, processor, rsExt, fp) {
    inspectBindGroupDesc(resolveBindGroupDesc(processor, rsExt, cmd, bgId), dynOffsets, fp);
  }

  function recordRenderPassCommand(cmd, processor, rsExt, fp) {
    if (!cmd || typeof cmd !== 'object') return false;
    switch (cmd.type) {
      case 'draw':
      case 'drawIndexed':
        fp.hasDraw = true;
        return true;
      case 'drawIndirect':
      case 'drawIndexedIndirect': {
        fp.hasDraw = true;
        if (!(cmd.bufferId > 0)) { fp.hasUnknown = true; return true; }
        const off = cmd.offset, stride = cmd.type === 'drawIndexedIndirect' ? INDIRECT_DRAW_INDEXED_BYTES : INDIRECT_DRAW_BYTES;
        const ok = typeof off === 'number' && Number.isFinite(off) && off >= 0;
        addReadBufRange(fp, cmd.bufferId, ok ? off : 0, ok ? off + stride : Infinity);
        return true;
      }
      case 'setVertexBuffer':
      case 'setIndexBuffer': {
        if (!(cmd.bufferId > 0)) { fp.hasUnknown = true; return true; }
        const off = typeof cmd.offset === 'number' && Number.isFinite(cmd.offset) && cmd.offset >= 0 ? cmd.offset : 0;
        addReadBufRange(fp, cmd.bufferId, off, typeof cmd.size === 'number' && Number.isFinite(cmd.size) && cmd.size > 0 ? off + cmd.size : Infinity);
        return true;
      }
      case 'setPipeline':
      case 'visualProbePendingSkip':
        return true;
      case 'setViewport':
        recordDynamicStateMask(fp, DYN_VIEWPORT);
        return true;
      case 'setScissorRect':
        recordDynamicStateMask(fp, DYN_SCISSOR);
        return true;
      case 'setBlendConstant':
        recordDynamicStateMask(fp, DYN_BLEND_CONST);
        return true;
      case 'setStencilReference':
        recordDynamicStateMask(fp, DYN_STENCIL_REF);
        return true;
      case 'setBindGroup':
        inspectBindGroupCmd(cmd, cmd.bindGroupId, cmd.dynamicOffsets || null, processor, rsExt, fp);
        return true;
      case 'renderState': {
        const meta = cmd._wgpuMeta || null;
        const kind = (meta && meta.kind) || cmd._rsPassOp || cmd.kind || null;
        if (kind === 'setBindGroup2') {
          if (cmd._isNoopBindGroup === true) return true;
          inspectBindGroupCmd(cmd, (meta && meta.bindGroupId) || cmd.bindGroupId || 0, cmd.offsets || cmd.dynamicOffsets || null, processor, rsExt, fp);
          return true;
        }
        if (cmd._rsInvalidBindGroup) return true;
        const dynMask = classifyDynamicRenderStateMask(cmd);
        if (dynMask !== 0) {
          recordDynamicStateMask(fp, dynMask);
          return true;
        }
        return false;
      }
      default:
        return false;
    }
  }

  function copyHasHazardWithFootprint(copy, fp, processor) {
    const srcId = copy.srcBufferId;
    const dstId = copy.bufferId !== undefined ? copy.bufferId : copy.dstBufferId;
    const srcOff = copy.srcOffset;
    const dstOff = copy.offset !== undefined ? copy.offset : copy.dstOffset;
    const size = copy.size;
    if (!(srcId > 0) || !(dstId > 0) || srcId === dstId ||
        typeof srcOff !== 'number' || !Number.isFinite(srcOff) || srcOff < 0 ||
        typeof dstOff !== 'number' || !Number.isFinite(dstOff) || dstOff < 0 ||
        typeof size !== 'number' || !Number.isFinite(size) || size <= 0) return true;
    if (fp.writableBufs.has(srcId) || fp.writableBufs.has(dstId)) return true; // RAW / WAW
    if (overlapsReadBufRange(fp, dstId, dstOff, dstOff + size)) return true; // WAR
    if (fp.hasObjKeys) {
      const bufs = processor && processor.buffers && typeof processor.buffers.get === 'function' ? processor.buffers : null;
      const srcObj = bufs ? bufs.get(srcId) || null : null;
      const dstObj = bufs ? bufs.get(dstId) || null : null;
      if (!srcObj || !dstObj || fp.writableBufs.has(srcObj) || fp.writableBufs.has(dstObj)) return true;
      if (overlapsReadBufRange(fp, dstObj, dstOff, dstOff + size)) return true;
    }
    return false;
  }

  function setContainsKey(set, key, objMap) {
    if (set.size === 0) return false;
    if (set.has(key)) return true;
    return typeof key === 'number' && Boolean(objMap && set.has(objMap.get(key)));
  }

  function pass2HasConflictWithPass1(p1Cmd, fp1, fp2, processor) {
    if (fp2.hasUnknown || fp1.hasUnknownWritableTex || fp2.hasUnknownWritableTex) return true;
    // WebGPU beginRenderPass() resets viewport/scissor/blendConstant/stencilReference to defaults.
    // Coalescing would leak Pass 1's mutated dynamic state into Pass 2 unless Pass 2 resets it before drawing.
    if (fp2.hasDraw && (fp1.mutatedDynMask & ~fp2.preDrawDynMask) !== 0) return true;
    const needObjMap = fp1.hasObjKeys || fp2.hasObjKeys;
    const texMap = needObjMap && processor && processor.textures && typeof processor.textures.get === 'function' ? processor.textures : null;
    const bufMap = needObjMap && processor && processor.buffers && typeof processor.buffers.get === 'function' ? processor.buffers : null;
    if (fp2.sampledTexs.size > 0) {
      const dec = p1Cmd._decoded;
      for (let i = 0; i < dec.colors.length; i += 1) {
        const c = dec.colors[i];
        if (c && c.textureId > 0 && setContainsKey(fp2.sampledTexs, c.textureId, texMap)) return true;
      }
      const ds = dec.depthStencil;
      if (ds && ds.textureId > 0 && (!ds.depthReadOnly || !ds.stencilReadOnly) && setContainsKey(fp2.sampledTexs, ds.textureId, texMap)) return true;
    }
    for (const k of fp1.writableBufs) if (setContainsKey(fp2.readBufKeySet, k, bufMap) || setContainsKey(fp2.writableBufs, k, bufMap)) return true;
    for (const k of fp2.writableBufs) if (setContainsKey(fp1.readBufKeySet, k, bufMap)) return true;
    if (needObjMap && bufMap) {
      for (const k of fp2.readBufKeySet) if (typeof k === 'number' && fp1.writableBufs.has(bufMap.get(k))) return true;
      for (const k of fp1.readBufKeySet) if (typeof k === 'number' && fp2.writableBufs.has(bufMap.get(k))) return true;
    }
    for (const k of fp1.writableTexs) if (setContainsKey(fp2.sampledTexs, k, texMap) || setContainsKey(fp2.writableTexs, k, texMap)) return true;
    for (const k of fp2.writableTexs) if (setContainsKey(fp1.sampledTexs, k, texMap)) return true;
    return false;
  }

  function flushActivePass(out, hoistedCopies, passBody, endCmd) {
    for (let i = 0, n = hoistedCopies.length; i < n; i += 1) out.push(hoistedCopies[i]);
    for (let i = 0, n = passBody.length; i < n; i += 1) out.push(passBody[i]);
    if (endCmd) out.push(endCmd);
    clearCmdArray(hoistedCopies);
    clearCmdArray(passBody);
  }

  function initActiveSlotsFromProcessor(activeSlots, processor, rsExt) {
    let overflow = false;
    const ps = processor && processor._presentState ? processor._presentState : null;
    const ids = ps && ps.activeGroupIds ? ps.activeGroupIds : null;
    const descs = ps && ps.activeGroupDescs ? ps.activeGroupDescs : null;
    const bgs = ps && ps.activeGroupBindGroups ? ps.activeGroupBindGroups : null;
    const dyns = ps && ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets : null;
    for (let g = 0; g < 4; g += 1) {
      const slot = activeSlots[g];
      const bgId = ids && ids[g] > 0 ? ids[g] : 0;
      const bg = bgs && bgs[g] ? bgs[g] : null;
      const desc = (descs && descs[g]) || (bg && bg._aliasDesc) || (bgId > 0 ? resolveBindGroupDesc(processor, rsExt, null, bgId) : null);
      if (bgId > 0 || bg || desc) {
        slot.active = true;
        slot.desc = desc || null;
        slot.dynOffsets = dyns && dyns[g] ? dyns[g] : null;
        slot.known = Boolean(desc && (Array.isArray(desc.resources) || Array.isArray(desc.entries)));
        slot.recorded = false;
      } else {
        slot.active = slot.known = slot.recorded = false;
        slot.desc = slot.dynOffsets = null;
      }
    }
    if (ids && ids.length > 4) for (let g = 4; g < ids.length; g += 1) if (ids[g] > 0) overflow = true;
    if (descs && descs.length > 4) for (let g = 4; g < descs.length; g += 1) if (descs[g]) overflow = true;
    if (bgs && bgs.length > 4) for (let g = 4; g < bgs.length; g += 1) if (bgs[g]) overflow = true;
    return overflow;
  }

  function updateActiveSlot(activeSlots, groupIndex, desc, dynOffsets) {
    if (!Number.isInteger(groupIndex) || groupIndex < 0 || groupIndex >= 4) return true;
    const slot = activeSlots[groupIndex];
    slot.active = true;
    slot.desc = desc || null;
    slot.dynOffsets = dynOffsets || null;
    slot.known = Boolean(desc && (Array.isArray(desc.resources) || Array.isArray(desc.entries)));
    slot.recorded = false;
    return false;
  }

  function recordActiveSlotsForComputeDispatch(activeSlots, slotsOverflow, fp) {
    fp.hasDraw = true;
    if (slotsOverflow) { fp.hasUnknown = true; return; }
    let anyActive = false;
    for (let g = 0; g < 4; g += 1) {
      const slot = activeSlots[g];
      if (!slot.active) continue;
      anyActive = true;
      if (!slot.known) { fp.hasUnknown = true; continue; }
      if (!slot.recorded) {
        inspectBindGroupDesc(slot.desc, slot.dynOffsets, fp);
        slot.recorded = true;
      }
    }
    if (!anyActive) fp.hasUnknown = true;
  }

  function hasFollowingComputeDispatch(cmds, startIdx, len) {
    for (let j = startIdx; j < len; j += 1) {
      const c = cmds[j];
      if (!c || typeof c !== 'object') return false;
      const t = c.type;
      if (t === 'dispatchCompute' || t === 'dispatchIndirect' || t === 'dispatchWorkgroupsIndirect') return true;
      if (t === 'setComputePipeline' || t === 'setBindGroup' || t === 'copyBuffer' || t === 'visualProbePendingSkip') continue;
      if (t === 'renderState') {
        const meta = c._wgpuMeta || null;
        const kind = (meta && meta.kind) || c._rsPassOp || c.kind || null;
        if (kind === 'setBindGroup2' || c._rsInvalidBindGroup) continue;
        return false;
      }
      return false;
    }
    return false;
  }

  function hoistComputeCopyBuffers(processor, rsExt, cmds, sc) {
    const out = sc.out, hoistedCopies = sc.hoistedCopies, compBody = sc.passBody, fp = sc.p1, activeSlots = sc.activeSlots;
    clearCmdArray(out);
    clearCmdArray(hoistedCopies);
    clearCmdArray(compBody);
    resetFootprint(fp);
    let slotsOverflow = initActiveSlotsFromProcessor(activeSlots, processor, rsExt);
    let inRenderPass = false, inCompute = false, splitsEliminated = 0, hoistedCopyCount = 0;

    const flushCompute = () => {
      if (!inCompute) return;
      flushActivePass(out, hoistedCopies, compBody, null);
      inCompute = false;
      resetFootprint(fp);
      markActiveSlotsUnrecorded(activeSlots);
    };

    const resetComputeBarrier = () => {
      flushCompute();
      clearActiveSlots(activeSlots);
      slotsOverflow = false;
    };

    for (let i = 0, len = cmds.length; i < len; i += 1) {
      const cmd = cmds[i];
      if (!cmd || typeof cmd !== 'object') {
        resetComputeBarrier();
        out.push(cmd);
        continue;
      }
      if (inRenderPass) {
        out.push(cmd);
        if (isEndRenderPass(cmd)) {
          inRenderPass = false;
          clearActiveSlots(activeSlots);
          slotsOverflow = false;
        }
        continue;
      }
      if (isBeginRenderPass(cmd)) {
        resetComputeBarrier();
        inRenderPass = true;
        out.push(cmd);
        continue;
      }
      const t = cmd.type;
      if (t === 'copyBuffer') {
        let copyEnd = i + 1;
        while (copyEnd < len && cmds[copyEnd] && cmds[copyEnd].type === 'copyBuffer') copyEnd += 1;
        const copyCount = copyEnd - i;
        let canHoist = inCompute && fp.hasDraw && !fp.hasUnknown && hasFollowingComputeDispatch(cmds, copyEnd, len);
        for (let k = i; canHoist && k < copyEnd; k += 1) {
          if (copyHasHazardWithFootprint(cmds[k], fp, processor)) canHoist = false;
        }
        if (canHoist) {
          for (let k = i; k < copyEnd; k += 1) hoistedCopies.push(cmds[k]);
          hoistedCopyCount += copyCount;
          splitsEliminated += 1;
          i = copyEnd - 1;
          continue;
        }
        flushCompute();
        for (let k = i; k < copyEnd; k += 1) out.push(cmds[k]);
        i = copyEnd - 1;
        continue;
      }
      if (t === 'setComputePipeline' || t === 'visualProbePendingSkip') {
        if (!inCompute) { inCompute = true; resetFootprint(fp); markActiveSlotsUnrecorded(activeSlots); }
        compBody.push(cmd);
        continue;
      }
      if (t === 'dispatchCompute' || t === 'dispatchIndirect' || t === 'dispatchWorkgroupsIndirect') {
        if (!inCompute) { inCompute = true; resetFootprint(fp); markActiveSlotsUnrecorded(activeSlots); }
        recordActiveSlotsForComputeDispatch(activeSlots, slotsOverflow, fp);
        if (t !== 'dispatchCompute') {
          const bufId = cmd.bufferId !== undefined ? cmd.bufferId : cmd.indirectBufferId;
          const off = cmd.offset !== undefined ? cmd.offset : cmd.indirectOffset;
          const key = bufId > 0 ? bufId : (cmd.buffer || null);
          if (!key) { fp.hasUnknown = true; }
          else {
            const ok = typeof off === 'number' && Number.isFinite(off) && off >= 0;
            addReadBufRange(fp, key, ok ? off : 0, ok ? off + INDIRECT_DISPATCH_BYTES : Infinity);
          }
        }
        compBody.push(cmd);
        continue;
      }
      if (t === 'setBindGroup') {
        if (!inCompute) { inCompute = true; resetFootprint(fp); markActiveSlotsUnrecorded(activeSlots); }
        const desc = resolveBindGroupDesc(processor, rsExt, cmd, cmd.bindGroupId || 0);
        if (updateActiveSlot(activeSlots, cmd.groupIndex, desc, cmd.dynamicOffsets || null)) slotsOverflow = true;
        compBody.push(cmd);
        continue;
      }
      if (t === 'renderState') {
        const meta = cmd._wgpuMeta || null;
        const kind = (meta && meta.kind) || cmd._rsPassOp || cmd.kind || null;
        if (kind === 'setBindGroup2') {
          if (!inCompute) { inCompute = true; resetFootprint(fp); markActiveSlotsUnrecorded(activeSlots); }
          if (cmd._isNoopBindGroup !== true) {
            const gi = meta && meta.groupIndex !== undefined ? meta.groupIndex : cmd.groupIndex;
            const bgId = (meta && meta.bindGroupId) || cmd.bindGroupId || 0;
            const desc = resolveBindGroupDesc(processor, rsExt, cmd, bgId);
            if (updateActiveSlot(activeSlots, gi, desc, cmd.offsets || cmd.dynamicOffsets || null)) slotsOverflow = true;
          }
          compBody.push(cmd);
          continue;
        }
        if (cmd._rsInvalidBindGroup) {
          if (!inCompute) { inCompute = true; resetFootprint(fp); markActiveSlotsUnrecorded(activeSlots); }
          if (updateActiveSlot(activeSlots, cmd._rsInvalidBindGroup.groupIndex, null, null)) slotsOverflow = true;
          compBody.push(cmd);
          continue;
        }
      }
      resetComputeBarrier();
      out.push(cmd);
    }

    flushCompute();
    if (splitsEliminated > 0) {
      for (let i = 0, outLen = out.length; i < outLen; i += 1) cmds[i] = out[i];
      cmds.length = out.length;
      if (processor && typeof processor === 'object') {
        processor._computeCopyHoists = (processor._computeCopyHoists || 0) + hoistedCopyCount;
        processor._computePassSplitsEliminated = (processor._computePassSplitsEliminated || 0) + splitsEliminated;
      }
    }
    clearCmdArray(out);
    clearCmdArray(hoistedCopies);
    clearCmdArray(compBody);
    resetFootprint(fp);
    clearActiveSlots(activeSlots);
    return splitsEliminated;
  }

  function hoistCopyBuffersAndCoalescePasses(processor, cmds) {
    if (!Array.isArray(cmds) || cmds.length < 3 || (processor && processor._disablePassCopyHoist === true)) return 0;

    const rsExt = processor && typeof processor._getRenderStateExtension === 'function'
      ? processor._getRenderStateExtension()
      : processor && processor.extension ? processor.extension : null;
    const sc = getScratch(processor);
    const out = sc.out, hoistedCopies = sc.hoistedCopies, passBody = sc.passBody, fp1 = sc.p1, fp2 = sc.p2;
    clearCmdArray(out);
    clearCmdArray(hoistedCopies);
    clearCmdArray(passBody);

    let inPass = false, activeBeginCmd = null, coalescedCount = 0, hoistedCount = 0;
    let sawComputeDispatch = false, sawCopyBuffer = false;

    for (let i = 0, len = cmds.length; i < len; i += 1) {
      const cmd = cmds[i];
      if (cmd) {
        const ct = cmd.type;
        if (ct === 'copyBuffer') sawCopyBuffer = true;
        else if (ct === 'dispatchCompute' || ct === 'dispatchIndirect' || ct === 'dispatchWorkgroupsIndirect') sawComputeDispatch = true;
      }
      if (!inPass) {
        if (isBeginRenderPass(cmd)) { inPass = true; activeBeginCmd = cmd; resetFootprint(fp1); passBody.push(cmd); }
        else out.push(cmd);
        continue;
      }
      if (isEndRenderPass(cmd)) {
        let copyEnd = i + 1;
        while (copyEnd < len && cmds[copyEnd] && cmds[copyEnd].type === 'copyBuffer') copyEnd += 1;
        const copyCount = copyEnd - (i + 1);
        const nextBegin = copyEnd < len ? cmds[copyEnd] : null;
        let canMerge = fp1.hasDraw && !fp1.hasUnknown && nextBegin !== null && canCoalesceRenderPasses(activeBeginCmd, nextBegin);
        for (let k = i + 1; canMerge && k < copyEnd; k += 1) {
          if (copyHasHazardWithFootprint(cmds[k], fp1, processor)) canMerge = false;
        }
        if (canMerge) {
          resetFootprint(fp2);
          for (let j = copyEnd + 1; j < len; j += 1) {
            if (isEndRenderPass(cmds[j]) || !recordRenderPassCommand(cmds[j], processor, rsExt, fp2)) break;
          }
          if (pass2HasConflictWithPass1(activeBeginCmd, fp1, fp2, processor)) canMerge = false;
        }
        if (canMerge) {
          for (let k = i + 1; k < copyEnd; k += 1) hoistedCopies.push(cmds[k]);
          hoistedCount += copyCount;
          coalescedCount += 1;
          i = copyEnd;
          continue;
        }
        flushActivePass(out, hoistedCopies, passBody, cmd);
        inPass = false;
        activeBeginCmd = null;
        continue;
      }
      if (recordRenderPassCommand(cmd, processor, rsExt, fp1)) { passBody.push(cmd); continue; }
      flushActivePass(out, hoistedCopies, passBody, null);
      inPass = false;
      activeBeginCmd = null;
      if (isBeginRenderPass(cmd)) { inPass = true; activeBeginCmd = cmd; resetFootprint(fp1); passBody.push(cmd); }
      else out.push(cmd);
    }

    if (inPass) flushActivePass(out, hoistedCopies, passBody, null);
    if (coalescedCount > 0) {
      for (let i = 0, outLen = out.length; i < outLen; i += 1) cmds[i] = out[i];
      cmds.length = out.length;
      if (processor && typeof processor === 'object') {
        processor._passCopyHoists = (processor._passCopyHoists || 0) + hoistedCount;
        processor._sameTargetPassesCoalesced = (processor._sameTargetPassesCoalesced || 0) + coalescedCount;
      }
    }
    clearCmdArray(out);
    clearCmdArray(hoistedCopies);
    clearCmdArray(passBody);
    resetFootprint(fp1);
    resetFootprint(fp2);

    let computeSplits = 0;
    if (sawComputeDispatch && sawCopyBuffer) {
      computeSplits = hoistComputeCopyBuffers(processor, rsExt, cmds, sc);
    }
    return coalescedCount + computeSplits;
  }

  const api = Object.freeze({ hoistCopyBuffersAndCoalescePasses, canCoalesceRenderPasses, intervalsOverlap });
  if (root && typeof root === 'object') root.PlayGta6WgpuPassCopyHoist = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
