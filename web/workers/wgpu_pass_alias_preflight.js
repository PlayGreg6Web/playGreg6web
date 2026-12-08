'use strict';

// Zero-alloc render-pass alias preflight & subresource-aware cross-draw tracking (#2419).
// Eliminates false render-pass splits from stale groups past the active render pipeline layout,
// disjoint writable buffer ranges / texture subresources, and disjoint cross-draw texture mips/layers.
// 100% lossless: conservatively reports a conflict when sizes/subresources are unknown and enforces
// WebGPU whole-buffer read+write usage-scope rules.
// UMD: classic Web Worker (importScripts -> globalThis.PlayGta6WgpuPassAliasPreflight) & Node CJS.

(function (root) {
  const INF_RANGE = 0x7fffffff;
  const VALID_VIEW_DIMS = new Set(['1d', '2d', '2d-array', 'cube', 'cube-array', '3d']);
  const NON_COMPUTE_POST_SPLIT_TYPES = new Set([
    'copyBuffer', 'copyTexture', 'copyBufferToTexture', 'clearTexture', 'readback', 'present',
    'setPipeline', 'setVertexBuffer', 'setIndexBuffer', 'setViewport', 'setScissorRect',
    'setBlendConstant', 'setStencilReference', 'draw', 'drawIndexed', 'drawIndirect',
    'drawIndexedIndirect', 'beginRenderPass', 'beginExtensionRenderPass', 'endRenderPass',
  ]);
  const NON_COMPUTE_POST_SPLIT_KINDS = new Set([
    'beginRenderPass', 'beginExtensionRenderPass', 'endRenderPass', 'clearTexture',
    'copyBuffer', 'copyTexture', 'readbackBuffer', 'readbackTexture', 'readback',
  ]);
  const _bufObjs = new Array(64).fill(null), _bufIds = new Array(64).fill(0);
  const _bufOffs = new Array(64).fill(0), _bufEnds = new Array(64).fill(0);
  const _bufUnknown = new Array(64).fill(false), _bufWritable = new Array(64).fill(false);
  const _bufHasDyn = new Array(64).fill(false);
  const _texObjs = new Array(64).fill(null), _texIds = new Array(64).fill(0);
  const _texBaseMip = new Array(64).fill(0), _texEndMip = new Array(64).fill(0);
  const _texBaseLayer = new Array(64).fill(0), _texEndLayer = new Array(64).fill(0);
  const _texWritable = new Array(64).fill(false);
  const _scratchRange = { baseMip: 0, endMip: 1, baseLayer: 0, endLayer: 1 };

  const posIntOr = (a, b, c, fb) =>
    typeof a === 'number' && Number.isFinite(a) && a >= 1 ? Math.floor(a)
      : typeof b === 'number' && Number.isFinite(b) && b >= 1 ? Math.floor(b)
      : typeof c === 'number' && Number.isFinite(c) && c >= 1 ? Math.floor(c) : fb;
  const nonNegIntOr = (v, fb) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : fb);
  const isDetached = (e) => !e || e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true;
  const extractBufObj = (e) => {
    if (e.buffer && typeof e.buffer === 'object') return e.buffer;
    if (e.bufferObj && typeof e.bufferObj === 'object') return e.bufferObj;
    const res = e.boundResource !== undefined ? e.boundResource : e.resource;
    return res && typeof res === 'object' && res.buffer && typeof res.buffer === 'object' ? res.buffer : null;
  };
  const extractTexObj = (e) => {
    if (e.texture && typeof e.texture === 'object') return e.texture;
    if (e.textureObj && typeof e.textureObj === 'object') return e.textureObj;
    const br = e.boundResource;
    if (br && typeof br === 'object') return (br.texture && typeof br.texture === 'object' ? br.texture : br._wgpuOwnerTexture && typeof br._wgpuOwnerTexture === 'object' ? br._wgpuOwnerTexture : null);
    const res = e.resource;
    if (res && typeof res === 'object') return (res.texture && typeof res.texture === 'object' ? res.texture : res._wgpuOwnerTexture && typeof res._wgpuOwnerTexture === 'object' ? res._wgpuOwnerTexture : null);
    return null;
  };
  const extractTexId = (e) => (Number.isInteger(e.textureId) && e.textureId > 0 ? e.textureId : Number.isInteger(e.planeTextureId) && e.planeTextureId > 0 ? e.planeTextureId : 0);
  const extractBufId = (e) => (typeof e.bufferId === 'number' && Number.isFinite(e.bufferId) && e.bufferId > 0 ? Math.floor(e.bufferId) : 0);
  const isWritableBuf = (e) => (typeof e.isWritableBuffer === 'boolean' ? e.isWritableBuffer : (e.type || e.kind || e.bufferType) === 'storage' || e.access === 'read-write');
  const isReadOnlyBuf = (e) => (typeof e.isReadOnlyBuffer === 'boolean' ? e.isReadOnlyBuffer : e.isUniformBuffer === true || (e.type || e.kind || e.bufferType) === 'read-only-storage' || (e.type || e.kind || e.bufferType) === 'uniform' || e.access === 'read-only');
  const isWritableTex = (e) => (typeof e.isWritableTexture === 'boolean' ? e.isWritableTexture : e.type === 'storage-texture' || e.type === 'write-only' || e.type === 'read-write' || e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write' || (e.kind === 'storage-texture' && e.access !== 'read-only'));
  const isSampledTex = (e) => (typeof e.isSampledTexture === 'boolean' ? e.isSampledTexture : e.type === 'texture' || e.type === 'sampled-texture' || e.type === 'read-only-storage-texture' || e.storageTextureAccess === 'read-only' || e.kind === 'texture' || (e.kind === 'storage-texture' && e.access === 'read-only'));
  const resolveTotalBufSize = (buf, e) => posIntOr(buf && buf.size, buf && buf.desc && buf.desc.size, e && e.bufferSize, buf && buf.size === 0 ? 0 : -1);
  // Mirrors _activeComputeLayoutGroupCount for render pipelines. Returns 4 when unknown/auto.
  function activeRenderLayoutGroupCount(processor, ps) {
    if (!ps || ps.activePipelineId === null || ps.activePipelineId === undefined) return 4;
    const rsExt = processor && typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
    if (!rsExt || !rsExt.pipelineLayoutMeta) return 4;
    const pid = ps.activePipelineId;
    if (rsExt.renderPipelineAutoLayoutMeta && rsExt.renderPipelineAutoLayoutMeta.has(pid)) return 4;
    const psMeta = ps.activePipelineMeta;
    const pMeta =
      (psMeta && (psMeta.id === undefined || psMeta.id === pid) ? psMeta : null) ||
      (processor._pipelineMeta && typeof processor._pipelineMeta.get === 'function' ? processor._pipelineMeta.get(pid) || null : null) ||
      (rsExt.renderPipelineMeta && typeof rsExt.renderPipelineMeta.get === 'function' ? rsExt.renderPipelineMeta.get(pid) || null : null);
    if (!pMeta || pMeta.autoLayoutRemap || !(pMeta.layoutId > 0)) return 4;
    const plMeta = rsExt.pipelineLayoutMeta.get(pMeta.layoutId);
    const n = plMeta && typeof plMeta.groupCount === 'number' ? plMeta.groupCount : 4;
    return n >= 0 && n < 4 ? n : 4;
  }
  // Mirrors activeRenderLayoutGroupCount for compute pipelines and caches on ps for watermark stamping.
  function activeComputeLayoutGroupCount(processor, ps, pipelineIdOverride = null) {
    const rsExt = processor && typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
    const metas = rsExt && rsExt.computePipelineMeta;
    const pid = pipelineIdOverride != null ? pipelineIdOverride : ps ? ps.activeComputePipelineId : null;
    const cMeta = metas && pid != null ? metas.get(pid) : null;
    let res = 4;
    if (cMeta && !cMeta.autoLayoutRemap && cMeta.layoutId > 0 && rsExt.pipelineLayoutMeta) {
      const plMeta = rsExt.pipelineLayoutMeta.get(cMeta.layoutId);
      const n = plMeta && typeof plMeta.groupCount === 'number' ? plMeta.groupCount : 4;
      if (n >= 0 && n < 4) res = n;
    }
    if (pipelineIdOverride == null && ps) {
      ps.activeComputeLayoutGroups = res;
      ps.activeComputeLayoutPipelineId = ps.activeComputePipelineId;
    }
    return res;
  }
  function resolveEntryTexSubresource(e, texObj, texMeta, out) {
    const br = e.boundResource !== undefined ? e.boundResource : e.resource;
    const vd = e.viewDesc || (br && (br.viewDesc || br._wgpuViewDesc || br.desc)) || null;
    const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;
    const rawDim = (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) || (texObj && typeof texObj.dimension === 'string' && texObj.dimension) || (texObj && texObj.desc && typeof texObj.desc.dimension === 'string' && texObj.desc.dimension) || '2d';
    const is3d = rawDim === '3d' || rawDim === '3D', is1d = rawDim === '1d' || rawDim === '1D';
    const totalMips = posIntOr(texMeta && texMeta.mipLevelCount, texObj && texObj.mipLevelCount, texObj && texObj.desc && texObj.desc.mipLevelCount, 0);
    const rawBM = nonNegIntOr(vd ? vd.baseMipLevel : br ? br.baseMipLevel : 0, 0);
    const rawMC = nonNegIntOr(vd ? vd.mipLevelCount : br ? br.mipLevelCount : 0, 0);
    if (totalMips > 0) {
      const bm = rawBM < totalMips ? rawBM : totalMips - 1;
      const avail = totalMips - bm;
      out.baseMip = bm; out.endMip = bm + (rawMC > 0 ? Math.min(rawMC, avail) : avail);
    } else {
      out.baseMip = rawBM; out.endMip = rawMC > 0 ? rawBM + rawMC : INF_RANGE;
    }
    if (is3d || is1d) { out.baseLayer = 0; out.endLayer = 1; return out; }
    const totalLayers = posIntOr(texMeta && texMeta.depthOrArrayLayers, texObj && texObj.depthOrArrayLayers, descSize && descSize.depthOrArrayLayers, 0);
    const rawBL = nonNegIntOr(vd ? vd.baseArrayLayer : br ? br.baseArrayLayer : 0, 0);
    const rawLC = nonNegIntOr(vd ? vd.arrayLayerCount : br ? br.arrayLayerCount : 0, 0);
    const rawVD = (vd && typeof vd.dimension === 'string' && VALID_VIEW_DIMS.has(vd.dimension) && vd.dimension) || (br && typeof br.dimension === 'string' && VALID_VIEW_DIMS.has(br.dimension) && br.dimension) || (typeof e.viewDimension === 'string' && VALID_VIEW_DIMS.has(e.viewDimension) && e.viewDimension) || null;
    if (totalLayers > 0) {
      const bl = rawBL < totalLayers ? rawBL : totalLayers - 1;
      const avail = totalLayers - bl;
      const vDim = rawVD || (totalLayers > 1 ? '2d-array' : '2d');
      const cnt = rawLC > 0 ? Math.min(rawLC, avail) : (vDim === '2d-array' || vDim === 'cube-array') ? avail : vDim === 'cube' ? Math.min(6, avail) : 1;
      out.baseLayer = bl; out.endLayer = bl + cnt;
    } else {
      out.baseLayer = rawBL;
      out.endLayer = rawLC > 0 ? rawBL + rawLC : rawVD === '2d' ? rawBL + 1 : rawVD === 'cube' ? rawBL + 6 : INF_RANGE;
    }
    return out;
  }

  // Zero-alloc exact conflict + dynamic-offset-sensitivity mask matching PassAliasResolver rules:
  //   bit 0 (1): actual buffer conflict (RO+RW same buffer, or overlapping/unknown RW+RW)
  //   bit 1 (2): actual texture conflict (overlapping mip/layer on sampled+RW or RW+RW)
  //   bit 2 (4): actual render-attachment texture conflict (overlapping mip/layer)
  //   bit 4 (16): currently-disjoint RW+RW buffer pair with >=1 dynamic offset (watermark must re-check)
  function analyzeActualAliasConflictMask(activeDescs, activeDynOffsets, activeAttachments, activeGroupCount) {
    if (!Array.isArray(activeDescs) || activeDescs.length === 0) return 0;
    const limit = typeof activeGroupCount === 'number' && activeGroupCount >= 0 && activeGroupCount < activeDescs.length ? activeGroupCount : activeDescs.length;
    let bufCount = 0, texCount = 0, hasWritableBuf = false, hasWritableTex = false;
    for (let g = 0; g < limit; g += 1) {
      const gd = activeDescs[g];
      if (!gd) continue;
      const list = Array.isArray(gd.entries) ? gd.entries : Array.isArray(gd.resources) ? gd.resources : null;
      if (!list) continue;
      const dynOffs = Array.isArray(activeDynOffsets) && activeDynOffsets[g] ? activeDynOffsets[g] : null;
      let nextImplicitDyn = 0;
      for (let i = 0, len = list.length; i < len; i += 1) {
        const e = list[i];
        if (!e) continue;
        if (isDetached(e)) {
          if (e.hasDynamicOffset === true && !(typeof e.dynamicOffsetIndex === 'number' && e.dynamicOffsetIndex >= 0) && !(typeof e.dynRank === 'number' && e.dynRank >= 0)) nextImplicitDyn += 1;
          continue;
        }
        const nonBuf = e.isWritableBuffer === false && e.isReadOnlyBuffer === false;
        const wBuf = !nonBuf && isWritableBuf(e), rBuf = !nonBuf && isReadOnlyBuf(e);
        const buf = nonBuf ? null : extractBufObj(e);
        if (!nonBuf && (wBuf || rBuf || buf !== null)) {
          const dynIdx = typeof e.dynamicOffsetIndex === 'number' && e.dynamicOffsetIndex >= 0 ? Math.floor(e.dynamicOffsetIndex) : typeof e.dynRank === 'number' && e.dynRank >= 0 ? Math.floor(e.dynRank) : e.hasDynamicOffset === true ? nextImplicitDyn++ : -1;
          const bid = extractBufId(e);
          if (buf === null && bid === 0) continue;
          if (wBuf) hasWritableBuf = true;
          const br = e.boundResource !== undefined ? e.boundResource : e.resource;
          const effOff = nonNegIntOr(e.offset !== undefined ? e.offset : br ? br.offset : 0, 0) + (dynIdx >= 0 && dynOffs && dynIdx < dynOffs.length ? nonNegIntOr(dynOffs[dynIdx], 0) : 0);
          const totalSz = resolveTotalBufSize(buf, e);
          const rawSz = nonNegIntOr(e.size !== undefined ? e.size : br ? br.size : 0, 0);
          const effSz = rawSz > 0 ? (totalSz >= 0 ? Math.min(rawSz, Math.max(0, totalSz - effOff)) : rawSz) : (totalSz >= 0 ? Math.max(0, totalSz - effOff) : 0);
          _bufObjs[bufCount] = buf; _bufIds[bufCount] = bid; _bufOffs[bufCount] = effOff; _bufEnds[bufCount] = effOff + effSz;
          _bufUnknown[bufCount] = rawSz === 0 && totalSz < 0; _bufWritable[bufCount] = wBuf; _bufHasDyn[bufCount] = dynIdx >= 0;
          bufCount += 1;
          continue;
        }
        if (e.isWritableTexture === false && e.isSampledTexture === false) continue;
        const wTex = isWritableTex(e), sTex = isSampledTex(e), tex = extractTexObj(e), tid = extractTexId(e);
        if ((!wTex && !sTex && tex === null && tid === 0) || (tex === null && tid === 0)) continue;
        if (wTex) hasWritableTex = true;
        resolveEntryTexSubresource(e, tex, e.textureMeta || null, _scratchRange);
        _texObjs[texCount] = tex; _texIds[texCount] = tid;
        _texBaseMip[texCount] = _scratchRange.baseMip; _texEndMip[texCount] = _scratchRange.endMip;
        _texBaseLayer[texCount] = _scratchRange.baseLayer; _texEndLayer[texCount] = _scratchRange.endLayer;
        _texWritable[texCount] = wTex;
        texCount += 1;
      }
    }

    let mask = 0;
    if (hasWritableBuf && bufCount > 1) {
      for (let i = 0; i < bufCount && (mask & 1) === 0; i += 1) {
        for (let j = i + 1; j < bufCount; j += 1) {
          if (!_bufWritable[i] && !_bufWritable[j]) continue;
          if (!((_bufObjs[i] !== null && _bufObjs[i] === _bufObjs[j]) || (_bufIds[i] > 0 && _bufIds[i] === _bufIds[j]))) continue;
          if (_bufWritable[i] !== _bufWritable[j]) { mask |= 1; break; }
          if (_bufUnknown[i] || _bufUnknown[j] || (_bufOffs[i] < _bufEnds[j] && _bufOffs[j] < _bufEnds[i] && _bufEnds[i] > _bufOffs[i] && _bufEnds[j] > _bufOffs[j])) { mask |= 1; break; }
          if (_bufHasDyn[i] || _bufHasDyn[j]) mask |= 16;
        }
      }
    }
    if (hasWritableTex && texCount > 1) {
      for (let i = 0; i < texCount && (mask & 2) === 0; i += 1) {
        for (let j = i + 1; j < texCount; j += 1) {
          if (!_texWritable[i] && !_texWritable[j]) continue;
          if (!((_texObjs[i] !== null && _texObjs[i] === _texObjs[j]) || (_texIds[i] > 0 && _texIds[i] === _texIds[j]))) continue;
          if (_texBaseMip[i] < _texEndMip[j] && _texBaseMip[j] < _texEndMip[i] && _texBaseLayer[i] < _texEndLayer[j] && _texBaseLayer[j] < _texEndLayer[i]) { mask |= 2; break; }
        }
      }
    }
    if (texCount > 0 && Array.isArray(activeAttachments) && activeAttachments.length > 0) {
      for (let a = 0; a < activeAttachments.length && (mask & 4) === 0; a += 1) {
        const att = activeAttachments[a];
        if (!att || !(att.isColor === true || att.writableDepth === true || att.writableStencil === true)) continue;
        const attTex = att.texture && typeof att.texture === 'object' ? att.texture : null;
        const attTid = Number.isInteger(att.textureId) && att.textureId > 0 ? att.textureId : 0;
        if (attTex === null && attTid === 0) continue;
        const aBM = nonNegIntOr(att.baseMipLevel, 0), aEM = aBM + posIntOr(att.mipLevelCount, null, null, 1);
        const aBL = nonNegIntOr(att.baseArrayLayer, 0), aEL = aBL + posIntOr(att.arrayLayerCount, null, null, 1);
        for (let i = 0; i < texCount; i += 1) {
          if (!((attTex !== null && _texObjs[i] === attTex) || (attTid > 0 && _texIds[i] === attTid))) continue;
          if (_texBaseMip[i] < aEM && aBM < _texEndMip[i] && _texBaseLayer[i] < aEL && aBL < _texEndLayer[i]) { mask |= 4; break; }
        }
      }
    }
    for (let k = 0; k < bufCount; k += 1) _bufObjs[k] = null;
    for (let k = 0; k < texCount; k += 1) _texObjs[k] = null;
    return mask;
  }

  function hasActualRenderAliasConflict(activeDescs, activeDynOffsets, activeAttachments, activeGroupCount) {
    return (analyzeActualAliasConflictMask(activeDescs, activeDynOffsets, activeAttachments, activeGroupCount) & 7) !== 0;
  }

  function hasActualComputeAliasConflict(activeDescs, activeDynOffsets, activeGroupCount) {
    return (analyzeActualAliasConflictMask(activeDescs, activeDynOffsets, null, activeGroupCount) & 3) !== 0;
  }

  // Returns true when `nextCmd` after a compute-pass chunk split is end-of-frame or a non-compute /
  // pass-ending command, so eagerly calling `beginComputePass()` would create an empty 0-dispatch pass.
  function shouldSkipPostSplitComputeReopen(nextCmd) {
    if (nextCmd === undefined || nextCmd === null) return true;
    const t = nextCmd.type;
    if (typeof t === 'string' && NON_COMPUTE_POST_SPLIT_TYPES.has(t)) return true;
    const mk = nextCmd._wgpuMeta && nextCmd._wgpuMeta.kind;
    if (typeof mk === 'string' && NON_COMPUTE_POST_SPLIT_KINDS.has(mk)) return true;
    return false;
  }

  function clearTexRangeList(list) {
    if (!list || list.count === 0) return;
    for (let i = 0, n = list.count; i < n; i += 1) list.objs[i] = null;
    list.count = 0;
  }
  function clearRenderPassTexSubresourceTracking(ps) {
    if (!ps) return;
    if (ps.renderPassReadTexRanges) clearTexRangeList(ps.renderPassReadTexRanges);
    if (ps.renderPassWriteTexRanges) clearTexRangeList(ps.renderPassWriteTexRanges);
  }
  function recordTexSubresourceUsage(ps, isWrite, texObj, texId, entry, texMeta) {
    if (!ps) return;
    const set = isWrite ? ps.renderPassWriteTex : ps.renderPassReadTex;
    let list = isWrite ? ps.renderPassWriteTexRanges : ps.renderPassReadTexRanges;
    if (!list) {
      list = { count: 0, objs: [], ids: [], baseMips: [], endMips: [], baseLayers: [], endLayers: [] };
      if (isWrite) ps.renderPassWriteTexRanges = list; else ps.renderPassReadTexRanges = list;
    } else if (set && set.size === 0 && list.count > 0) clearTexRangeList(list);
    let bm = 0, em = INF_RANGE, bl = 0, el = INF_RANGE;
    if (entry) {
      resolveEntryTexSubresource(entry, texObj, texMeta || entry.textureMeta || null, _scratchRange);
      bm = _scratchRange.baseMip; em = _scratchRange.endMip; bl = _scratchRange.baseLayer; el = _scratchRange.endLayer;
    }
    const tid = texId > 0 ? texId : 0, obj = texObj || null;
    for (let i = 0, n = list.count; i < n; i += 1) {
      if (list.objs[i] === obj && list.ids[i] === tid && list.baseMips[i] === bm && list.endMips[i] === em && list.baseLayers[i] === bl && list.endLayers[i] === el) return;
    }
    const idx = list.count;
    list.objs[idx] = obj; list.ids[idx] = tid; list.baseMips[idx] = bm; list.endMips[idx] = em; list.baseLayers[idx] = bl; list.endLayers[idx] = el;
    list.count = idx + 1;
  }
  function texOverlapsRecordedRanges(list, texObj, texId, bm, em, bl, el) {
    if (!list || list.count === 0) return true;
    let found = false;
    for (let i = 0, n = list.count; i < n; i += 1) {
      if (!((texObj !== null && list.objs[i] === texObj) || (texId > 0 && list.ids[i] === texId))) continue;
      found = true;
      if (bm < list.endMips[i] && list.baseMips[i] < em && bl < list.endLayers[i] && list.baseLayers[i] < el) return true;
    }
    return !found;
  }

  function hasCrossDrawRenderPassConflict(processor, descs, maxGroups, h) {
    const ps = processor._presentState;
    if (!ps || !descs) return false;
    const readTex = ps.renderPassReadTex, writeTex = ps.renderPassWriteTex;
    const readBuf = ps.renderPassReadBuf, writeBuf = ps.renderPassWriteBuf;
    const hasRT = Boolean(readTex && readTex.size > 0), hasWT = Boolean(writeTex && writeTex.size > 0);
    const hasRB = Boolean(readBuf && readBuf.size > 0), hasWB = Boolean(writeBuf && writeBuf.size > 0);
    if (!hasRT && !hasWT && !hasRB && !hasWB) return false;
    const limit = typeof maxGroups === 'number' && maxGroups >= 0 && maxGroups < descs.length ? maxGroups : descs.length;
    if (!hasWT && !hasWB) {
      let curMayWrite = false;
      for (let g = 0; g < limit; g += 1) {
        const d = descs[g];
        if (d && (d.hasWritableTexture !== false || d.hasWritableBuffer !== false)) { curMayWrite = true; break; }
      }
      if (!curMayWrite) return false;
    }
    const rRanges = hasRT ? ps.renderPassReadTexRanges || null : null;
    const wRanges = hasWT ? ps.renderPassWriteTexRanges || null : null;
    const texMap = processor.textures || null, texMetaMap = processor._textureMeta || null;
    for (let g = 0; g < limit; g += 1) {
      const desc = descs[g];
      const list = desc ? (Array.isArray(desc.entries) ? desc.entries : Array.isArray(desc.resources) ? desc.resources : null) : null;
      if (!list) continue;
      for (let i = 0; i < list.length; i += 1) {
        const e = list[i];
        if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
        if (e.isTwinView !== true) {
          const texId = h.extractEntryTextureId(e);
          let texObj = h.extractEntryTextureObj(e);
          if (!texObj && texId > 0 && texMap) texObj = texMap.get(texId) || null;
          if (texObj || texId > 0) {
            const tm = e.textureMeta || (texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null);
            if (h.isEntryWritableTex(e)) {
              const inR = hasRT && ((texObj && readTex.has(texObj)) || (texId > 0 && readTex.has(texId)));
              const inW = hasWT && ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId)));
              if (inR || inW) {
                resolveEntryTexSubresource(e, texObj, tm, _scratchRange);
                if ((inR && texOverlapsRecordedRanges(rRanges, texObj, texId, _scratchRange.baseMip, _scratchRange.endMip, _scratchRange.baseLayer, _scratchRange.endLayer)) ||
                    (inW && texOverlapsRecordedRanges(wRanges, texObj, texId, _scratchRange.baseMip, _scratchRange.endMip, _scratchRange.baseLayer, _scratchRange.endLayer))) return true;
              }
            } else if (h.isEntryReadTex(e, true) && hasWT && ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId)))) {
              resolveEntryTexSubresource(e, texObj, tm, _scratchRange);
              if (texOverlapsRecordedRanges(wRanges, texObj, texId, _scratchRange.baseMip, _scratchRange.endMip, _scratchRange.baseLayer, _scratchRange.endLayer)) return true;
            }
          }
        }
        const bufObj = h.extractEntryBufferObj(e);
        if (bufObj) {
          if (h.isEntryWritableBuf(e)) { if (hasRB && readBuf.has(bufObj)) return true; }
          else if (h.isEntryReadBuf(e, true) && hasWB && writeBuf.has(bufObj)) return true;
        }
      }
    }
    return false;
  }

  function recordDrawPassResourceUsages(processor, descs, aliasApplied, maxGroups, h) {
    const ps = processor._presentState;
    if (!ps || !descs) return;
    const readTex = ps.renderPassReadTex || (ps.renderPassReadTex = new Set());
    const writeTex = ps.renderPassWriteTex || (ps.renderPassWriteTex = new Set());
    const readBuf = ps.renderPassReadBuf || (ps.renderPassReadBuf = new Set());
    const writeBuf = ps.renderPassWriteBuf || (ps.renderPassWriteBuf = new Set());
    if (readTex.size === 0 && ps.renderPassReadTexRanges) clearTexRangeList(ps.renderPassReadTexRanges);
    if (writeTex.size === 0 && ps.renderPassWriteTexRanges) clearTexRangeList(ps.renderPassWriteTexRanges);
    const limit = typeof maxGroups === 'number' && maxGroups >= 0 && maxGroups < descs.length ? maxGroups : descs.length;
    const texMap = processor.textures || null, texMetaMap = processor._textureMeta || null;
    for (let passIdx = 0, passes = aliasApplied ? 2 : 1; passIdx < passes; passIdx += 1) {
      const writesOnly = aliasApplied && passIdx === 0, readsOnly = aliasApplied && passIdx === 1;
      for (let g = 0; g < limit; g += 1) {
        const desc = descs[g];
        const list = desc ? (Array.isArray(desc.entries) ? desc.entries : Array.isArray(desc.resources) ? desc.resources : null) : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const e = list[i];
          if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
          if (e.isTwinView !== true) {
            const texId = h.extractEntryTextureId(e);
            let texObj = h.extractEntryTextureObj(e);
            if (!texObj && texId > 0 && texMap) texObj = texMap.get(texId) || null;
            if (texObj || texId > 0) {
              const tm = e.textureMeta || (texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null);
              if (h.isEntryWritableTex(e)) {
                if (!readsOnly) {
                  if (texObj) writeTex.add(texObj);
                  if (texId > 0) writeTex.add(texId);
                  recordTexSubresourceUsage(ps, true, texObj, texId, e, tm);
                }
              } else if (h.isEntryReadTex(e, true) && !writesOnly) {
                let swapped = false;
                if (aliasApplied && ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId)))) {
                  resolveEntryTexSubresource(e, texObj, tm, _scratchRange);
                  swapped = texOverlapsRecordedRanges(ps.renderPassWriteTexRanges || null, texObj, texId, _scratchRange.baseMip, _scratchRange.endMip, _scratchRange.baseLayer, _scratchRange.endLayer);
                }
                if (!swapped) {
                  if (texObj) readTex.add(texObj);
                  if (texId > 0) readTex.add(texId);
                  recordTexSubresourceUsage(ps, false, texObj, texId, e, tm);
                }
              }
            }
          }
          const bufObj = h.extractEntryBufferObj(e);
          if (bufObj) {
            if (h.isEntryWritableBuf(e)) { if (!readsOnly) writeBuf.add(bufObj); }
            else if (h.isEntryReadBuf(e, true) && !writesOnly && !(aliasApplied && writeBuf.has(bufObj))) readBuf.add(bufObj);
          }
        }
      }
    }
  }

  const api = Object.freeze({ INF_RANGE, activeRenderLayoutGroupCount, activeComputeLayoutGroupCount, resolveEntryTexSubresource, analyzeActualAliasConflictMask, hasActualRenderAliasConflict, hasActualComputeAliasConflict, shouldSkipPostSplitComputeReopen, clearRenderPassTexSubresourceTracking, recordTexSubresourceUsage, hasCrossDrawRenderPassConflict, recordDrawPassResourceUsages });
  if (root && typeof root === 'object') root.PlayGta6WgpuPassAliasPreflight = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
