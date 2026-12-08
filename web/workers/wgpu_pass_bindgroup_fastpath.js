'use strict';

// Bind-group identity vs state generation split, exact SetBindGroup2 rebind short-circuit,
// O(1) dynamic-offset-only SetBindGroup2 fast path, alias-free watermark preservation,
// and BeginRenderPass rebuild dedup (#2419). Dual classic Web Worker & Node CommonJS.
(function initPlayGta6WgpuPassBindGroupFastPath(root) {
  let _cachedPreflight = null;
  let _cachedAliasHelpers = null;
  function resolveOptionalSibling(globalKey, relPath) {
    return (typeof globalThis !== 'undefined' && globalThis[globalKey]) || (root && root[globalKey]) ||
      (typeof require === 'function' ? (() => { try { return require(relPath); } catch (_) { return null; } })() : null);
  }
  const resolveAliasPreflight = () => _cachedPreflight || (_cachedPreflight = resolveOptionalSibling('PlayGta6WgpuPassAliasPreflight', './wgpu_pass_alias_preflight.js'));
  const resolveAliasHelpers = () => _cachedAliasHelpers || (_cachedAliasHelpers = resolveOptionalSibling('PlayGta6WgpuPassAliasHelpers', './wgpu_pass_alias_helpers.js'));

  function dynamicOffsetsEqualFast(a, b) {
    const lenA = a && (Array.isArray(a) || ArrayBuffer.isView(a)) ? a.length : 0;
    const lenB = b && (Array.isArray(b) || ArrayBuffer.isView(b)) ? b.length : 0;
    if (lenA !== lenB) return false;
    for (let i = 0; i < lenA; i += 1) if ((a[i] >>> 0) !== (b[i] >>> 0)) return false;
    return true;
  }

  function activePassOffsetsMatch(prevDyn, offsets) {
    const len = offsets !== undefined && offsets !== null && (Array.isArray(offsets) || ArrayBuffer.isView(offsets)) ? offsets.length : 0;
    if ((prevDyn ? prevDyn.count | 0 : 0) !== len) return false;
    if (len === 0) return true;
    const vals = prevDyn.values;
    for (let i = 0; i < len; i += 1) if (vals[i] !== (offsets[i] >>> 0)) return false;
    return true;
  }

  function invalidateIdentityWatermarks(ps) {
    if (!ps) return;
    ps.lastWatermarkRenderIdentityGen = -1; ps.lastWatermarkRenderAliasMask = -1;
    ps.lastWatermarkComputeIdentityGen = -1; ps.lastWatermarkComputeAliasMask = -1;
  }

  function bumpBindGroupIdentityAndStateGen(ps, invalidateDrawWatermarks) {
    if (!ps) return;
    ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
    ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
    ps.passHasAppliedAliasRemap = false;
    invalidateIdentityWatermarks(ps);
    if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
    else ps.verifiedComputePass = null;
  }

  function invalidateAliasSensitiveWatermarks(ps) {
    if (ps.verifiedRenderPass !== null && ps.lastWatermarkRenderAliasMask !== 0) {
      ps.verifiedRenderPass = null; ps.lastWatermarkRenderIdentityGen = -1; ps.lastWatermarkRenderAliasMask = -1;
    }
    if (ps.verifiedComputePass !== null && ps.lastWatermarkComputeAliasMask !== 0) {
      ps.verifiedComputePass = null; ps.lastWatermarkComputeIdentityGen = -1; ps.lastWatermarkComputeAliasMask = -1;
    }
  }

  function recordActiveGroupSlotWithIdentity(ps, groupIndex, bindGroupId, bindGroup, resolvedDesc, effectiveOffsets, isLiveBindGroup, invalidateDrawWatermarks) {
    if (!ps || !ps.activeGroupDescs || !Number.isInteger(groupIndex) || groupIndex < 0 || groupIndex >= 4) return false;
    const nextId = bindGroupId || 0, nextBg = bindGroup || null, nextDesc = resolvedDesc || null, nextOff = effectiveOffsets || null;
    const prevOff = ps.activeGroupDynamicOffsets[groupIndex];
    const identityChanged = Boolean(nextBg && nextBg.destroyed === true) ||
      ps.activeGroupIds[groupIndex] !== nextId || ps.activeGroupBindGroups[groupIndex] !== nextBg || ps.activeGroupDescs[groupIndex] !== nextDesc;
    const offsetsChanged = !identityChanged && !dynamicOffsetsEqualFast(prevOff, nextOff);
    ps.activeGroupIds[groupIndex] = nextId; ps.activeGroupBindGroups[groupIndex] = nextBg;
    ps.activeGroupDescs[groupIndex] = nextDesc; ps.activeGroupDynamicOffsets[groupIndex] = nextOff;
    if (ps.frameGroupIds && isLiveBindGroup(nextBg) && !nextBg._remappedForPipeline && !nextBg._aliasDesc) {
      ps.frameGroupIds[groupIndex] = nextId; ps.frameGroupBindGroups[groupIndex] = nextBg;
      ps.frameGroupDescs[groupIndex] = nextDesc; ps.frameGroupDynamicOffsets[groupIndex] = nextOff;
      ps.frameGroupPassKinds[groupIndex] = ps.activePassKind || 'prepass';
    }
    if (identityChanged) { bumpBindGroupIdentityAndStateGen(ps, invalidateDrawWatermarks); return true; }
    if (offsetsChanged) {
      ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
      if (ps.passHasAppliedAliasRemap === true) {
        ps.passHasAppliedAliasRemap = false; invalidateIdentityWatermarks(ps);
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps); else ps.verifiedComputePass = null;
      } else {
        invalidateAliasSensitiveWatermarks(ps);
      }
    }
    return false;
  }

  function tryShortCircuitExactSetBindGroup2(processor, ps, rsExt, cmd, meta) {
    if (!ps || !ps.activePass || !cmd || !meta) return false;
    if (cmd._isNoopBindGroup === true) return true;
    const g = meta.groupIndex;
    if (g < 0 || g >= 4 || (g | 0) !== g) return false;
    const passKind = ps.activePassKind;
    if (passKind !== 'render' && passKind !== 'compute') return false;
    const bg = cmd.bindGroup;
    if (!bg || bg.destroyed === true || !rsExt || !rsExt.elideRedundantState || rsExt._flushHasV1BindGroup) return false;
    if ((!cmd._rsSetBindGroup || Boolean(bg._remappedForPipeline || bg._aliasDesc)) && !rsExt.elideRemappedBindGroups) return false;
    if (ps.passHasAppliedAliasRemap === true) return false;
    const bit = 1 << g;
    if ((ps.deferredRenderBindGroupsMask & bit) !== 0 || (ps.overLimitGroupsMask & bit) !== 0) return false;
    const bgId = meta.bindGroupId || 0;
    if (!ps.activeGroupIds || !ps.activeGroupBindGroups || ps.activeGroupIds[g] !== bgId || ps.activeGroupBindGroups[g] !== bg) return false;
    const cmdDesc = cmd.bindGroupDesc || null;
    if (cmdDesc !== null && ps.activeGroupDescs && ps.activeGroupDescs[g] !== cmdDesc) return false;
    const aps = processor && processor._activePassState;
    if (!aps || aps.bindGroups[g] !== bg) return false;
    const offsets = cmd.offsets || null;
    if (!activePassOffsetsMatch(aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[g], offsets)) return false;
    if (!dynamicOffsetsEqualFast(ps.activeGroupDynamicOffsets && ps.activeGroupDynamicOffsets[g], offsets)) return false;
    if (typeof rsExt._isPassBindGroupRedundant === 'function' && !rsExt._isPassBindGroupRedundant(ps.activePass, g, bg, offsets, passKind)) return false;
    if (g === 0 && ps.group0Entry && (ps.group0Entry.bindGroupId !== bgId || ps.group0Entry.bindGroup !== bg)) return false;
    if (rsExt.telemetry) rsExt.telemetry.elidedBindGroupSets += 1;
    ps.exactBindGroupShortCircuits = (ps.exactBindGroupShortCircuits || 0) + 1;
    return true;
  }

  function copyDynamicOffsetsIntoSlotRing(ps, slot, offsets, len) {
    let ring = ps._fastDynOffRing, flips = ps._fastDynOffFlip;
    if (!ring) { ring = ps._fastDynOffRing = [null, null, null, null, null, null, null, null]; flips = ps._fastDynOffFlip = [0, 0, 0, 0]; }
    const flip = flips[slot] ^ 1; flips[slot] = flip;
    const idx = (slot << 1) | flip;
    let dst = ring[idx];
    if (!dst) dst = ring[idx] = new Array(len); else dst.length = len;
    for (let i = 0; i < len; i += 1) dst[i] = offsets[i] >>> 0;
    return dst;
  }

  function isActivePipelineAutoLayoutFast(processor, ps, rsExt, isCompute) {
    if (isCompute) {
      const activeId = ps.activeComputePipelineId;
      const activePipe = ps.activeComputePipeline || (activeId !== null && activeId !== undefined && processor.computePipelines ? processor.computePipelines.get(activeId) || null : null);
      if (activePipe && (activePipe.layout === 'auto' || activePipe._isAutoLayout === true)) return true;
      const cMeta = rsExt && activeId && rsExt.computePipelineMeta ? rsExt.computePipelineMeta.get(activeId) : null;
      return Boolean(cMeta && (cMeta.autoLayoutRemap === true || cMeta.layoutId === 0));
    }
    const activeId = ps.activePipelineId;
    const activePipe = ps.activePipeline || (activeId !== null && activeId !== undefined && processor.pipelines ? processor.pipelines.get(activeId) || null : null);
    if (activePipe && (activePipe.layout === 'auto' || activePipe._isAutoLayout === true)) return true;
    if (!activeId) return false;
    const rAuto = rsExt && rsExt.renderPipelineAutoLayoutMeta ? rsExt.renderPipelineAutoLayoutMeta.get(activeId) : null;
    if (rAuto && rAuto.autoLayoutRemap === true) return true;
    const pMeta = ps.activePipelineMeta || (processor._pipelineMeta ? processor._pipelineMeta.get(activeId) || null : null);
    return Boolean(pMeta && (pMeta.autoLayoutRemap === true || (pMeta.isV2 === true && pMeta.layoutId === 0)));
  }

  function areExplicitDynamicOffsetsValidFast(processor, rsExt, gDesc, offsets) {
    const slotMetaList = gDesc && gDesc.dynamicSlotMeta;
    if (!Array.isArray(slotMetaList) || !offsets || !(Array.isArray(offsets) || ArrayBuffer.isView(offsets))) return false;
    const len = offsets.length;
    if (len === 0 || len !== slotMetaList.length) return false;
    const device = (rsExt && rsExt.device) || (processor && processor.device) || null;
    const devLimits = device && device.limits ? device.limits : null;
    const cache = rsExt && rsExt._deviceBufferLimitsCache;
    const devGen = rsExt && typeof rsExt._cachedDeviceGeneration === 'number' ? rsExt._cachedDeviceGeneration : 0;
    let uniformAlign = 256, storageAlign = 256;
    if (cache && cache.device === device && cache.deviceGeneration === devGen && cache.limitsRef === devLimits) {
      uniformAlign = cache.minUniformAlign || 256; storageAlign = cache.minStorageAlign || 256;
    } else if (devLimits) {
      const u = devLimits.minUniformBufferOffsetAlignment, s = devLimits.minStorageBufferOffsetAlignment;
      if (typeof u === 'number' && Number.isFinite(u) && u > 0) uniformAlign = Math.floor(u);
      if (typeof s === 'number' && Number.isFinite(s) && s > 0) storageAlign = Math.floor(s);
    }
    for (let i = 0; i < len; i += 1) {
      const sm = slotMetaList[i];
      if (!sm || sm.isDummy) return false;
      const off = offsets[i];
      if (typeof off !== 'number' || !Number.isFinite(off) || !Number.isInteger(off) || off < 0) return false;
      const align = typeof sm.alignment === 'number' && sm.alignment > 0 ? sm.alignment : (sm.type === 'uniform' ? uniformAlign : storageAlign);
      if (align > 1) {
        if ((off >>> 0) === off && (align & (align - 1)) === 0) { if ((off & (align - 1)) !== 0) return false; }
        else if (off % align !== 0) return false;
      }
      if (sm.bufferSize !== null && sm.bufferSize !== undefined && !((sm.baseOffset || 0) + off + (sm.bindingSize || 0) <= sm.bufferSize)) return false;
    }
    return true;
  }

  function tryFastUpdateDynamicOffsetsSetBindGroup2(processor, ps, rsExt, cmd, meta) {
    if (!processor || !ps || !ps.activePass || ps.pendingRenderPass || !cmd || !meta) return false;
    if (cmd._isNoopBindGroup === true || !cmd._rsSetBindGroup || typeof processor._passSetBindGroup !== 'function') return false;
    const passKind = ps.activePassKind;
    if (passKind !== 'compute' && passKind !== 'render') return false;
    const isCompute = passKind === 'compute', slot = meta.groupIndex;
    if (slot < 0 || slot >= 4 || (slot | 0) !== slot) return false;
    const bit = 1 << slot;
    if ((ps.deferredRenderBindGroupsMask & bit) !== 0 || (ps.overLimitGroupsMask & bit) !== 0) return false;
    if (!isCompute && ps.deferredRenderBindGroupsMask !== 0) return false;
    const bgId = meta.bindGroupId || 0, bg = cmd.bindGroup;
    if (bgId <= 0 || !bg || bg.destroyed === true || bg._aliasDesc || bg._remappedForPipeline || ps.passHasAppliedAliasRemap === true) return false;
    if (!ps.activeGroupIds || !ps.activeGroupBindGroups || !ps.activeGroupDescs || ps.activeGroupIds[slot] !== bgId || ps.activeGroupBindGroups[slot] !== bg) return false;
    const aps = processor._activePassState;
    if (!aps || aps.bindGroups[slot] !== bg) return false;
    if (slot === 0 && ps.group0Entry && (ps.group0Entry.bindGroupId !== bgId || ps.group0Entry.bindGroup !== bg)) return false;
    const boundEntry = processor._boundBindGroups ? processor._boundBindGroups.get(slot) : null;
    if (boundEntry && (boundEntry.bindGroupId !== bgId || boundEntry.bindGroup !== bg)) return false;
    const gDesc = ps.activeGroupDescs[slot], offsets = cmd.offsets;
    if (!gDesc || (cmd.bindGroupDesc && cmd.bindGroupDesc !== gDesc) || !areExplicitDynamicOffsetsValidFast(processor, rsExt, gDesc, offsets)) return false;
    if (activePassOffsetsMatch(aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[slot], offsets) && dynamicOffsetsEqualFast(ps.activeGroupDynamicOffsets && ps.activeGroupDynamicOffsets[slot], offsets)) return false;
    if (isActivePipelineAutoLayoutFast(processor, ps, rsExt, isCompute)) return false;
    let aliasHelpers = null;
    if (!isCompute) {
      if ((ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) || (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0) || gDesc.hasWritableTexture !== false || gDesc.hasWritableBuffer !== false) return false;
      aliasHelpers = resolveAliasHelpers();
      if (aliasHelpers && typeof aliasHelpers.canEmitRenderBindGroupImmediately === 'function' && !aliasHelpers.canEmitRenderBindGroupImmediately(processor, ps, gDesc, bgId)) return false;
    }
    processor._passSetBindGroup(ps.activePass, slot, bg, offsets);
    const copiedOffsets = copyDynamicOffsetsIntoSlotRing(ps, slot, offsets, offsets.length);
    if (ps.activeGroupDynamicOffsets) ps.activeGroupDynamicOffsets[slot] = copiedOffsets;
    if (ps.frameGroupDynamicOffsets) {
      if (ps.frameGroupIds) ps.frameGroupIds[slot] = bgId;
      if (ps.frameGroupBindGroups) ps.frameGroupBindGroups[slot] = bg;
      if (ps.frameGroupDescs) ps.frameGroupDescs[slot] = gDesc;
      ps.frameGroupDynamicOffsets[slot] = copiedOffsets;
      if (ps.frameGroupPassKinds) ps.frameGroupPassKinds[slot] = passKind;
    }
    if (rsExt && typeof rsExt._recordPassBindGroup === 'function') rsExt._recordPassBindGroup(ps.activePass, slot, bg, offsets, passKind);
    if (!isCompute && aliasHelpers && typeof aliasHelpers.recordSingleBindGroupReadUsages === 'function') aliasHelpers.recordSingleBindGroupReadUsages(processor, ps, gDesc, bgId);
    if (gDesc.writableStorageTexIds && rsExt) {
      const twins = rsExt._textureTwins || (processor && processor._textureTwins) || null;
      if (twins && typeof twins.markTextureWritten === 'function') {
        for (let i = 0; i < gDesc.writableStorageTexIds.length; i += 1) twins.markTextureWritten(gDesc.writableStorageTexIds[i]);
      }
    }
    ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
    invalidateAliasSensitiveWatermarks(ps);
    processor._fastDynamicOffsetUpdates = (processor._fastDynamicOffsetUpdates || 0) + 1;
    return true;
  }

  function computeActiveGroupsAliasMask(ps, isRender, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, groupCount) {
    if (!ps || !populateActiveAliasGroupDescs) return 8;
    const limit = typeof groupCount === 'number' && groupCount >= 0 && groupCount < 4 ? groupCount : 4;
    const rawDescs = populateActiveAliasGroupDescs(ps, limit);
    if (!rawDescs) return 8;
    let aliasDescs = rawDescs;
    if (limit < rawDescs.length && (rawDescs[limit] || (limit + 1 < rawDescs.length && rawDescs[limit + 1]) || (limit + 2 < rawDescs.length && rawDescs[limit + 2]) || (limit + 3 < rawDescs.length && rawDescs[limit + 3]))) {
      aliasDescs = ps._watermarkAliasDescs || (ps._watermarkAliasDescs = [null, null, null, null]);
      for (let g = 0; g < 4; g += 1) aliasDescs[g] = g < limit ? rawDescs[g] : null;
    }
    let mask = 0;
    const bgs = ps.activeGroupBindGroups;
    for (let g = 0; g < limit; g += 1) { if (bgs && bgs[g] && !aliasDescs[g]) { mask |= 8; break; } }
    let coarse = detectPotentialPassAliasMask ? (detectPotentialPassAliasMask(aliasDescs) | 0) : 0;
    const atts = isRender && ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0 ? ps.activeRenderPassAttachments : null;
    if (atts && hasRenderAttachmentTextureConflictSafe && hasRenderAttachmentTextureConflictSafe(aliasDescs, atts)) coarse |= 4;
    if (coarse !== 0) {
      const pf = resolveAliasPreflight();
      mask |= pf && typeof pf.analyzeActualAliasConflictMask === 'function' ? pf.analyzeActualAliasConflictMask(aliasDescs, ps.activeGroupDynamicOffsets, atts, limit) : coarse;
    }
    return mask;
  }

  function isRenderDrawWatermarkValidFast(processor, ps, pass, activePipelineId, activePipeline, baseIsValid) {
    if (baseIsValid && baseIsValid(processor, ps, pass, activePipelineId, activePipeline)) return true;
    if (!ps || !pass || activePipelineId === null || !activePipeline || activePipeline.destroyed === true) return false;
    if (ps.specializedActiveKey !== null || ps.deferredRenderBindGroupsMask !== 0 || (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) || ps.passHasAppliedAliasRemap === true || (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) || (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0)) return false;
    const aps = processor && processor._activePassState;
    if (!aps || aps.pipeline !== activePipeline) return false;
    return ps.verifiedRenderPass === pass && ps.verifiedRenderPassId === (ps.activePassId | 0) && ps.verifiedRenderPipeId === activePipelineId && ps.verifiedRenderPipe === activePipeline && ps.verifiedRenderVbGen === (ps.vbStateGen || 0) && ps.lastWatermarkRenderAliasMask === 0 && ps.lastWatermarkRenderIdentityGen === (ps.bindGroupIdentityGen || 0);
  }

  function stampRenderDrawWatermarkFast(processor, ps, pass, activePipelineId, activePipeline, baseStamp, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, groupCount) {
    if (baseStamp) baseStamp(processor, ps, pass, activePipelineId, activePipeline);
    if (!ps || ps.verifiedRenderPass !== pass) return;
    const pf = resolveAliasPreflight();
    const gc = typeof groupCount === 'number' ? groupCount : (pf && typeof pf.activeRenderLayoutGroupCount === 'function' ? pf.activeRenderLayoutGroupCount(processor, ps) : 4);
    ps.lastWatermarkRenderIdentityGen = ps.bindGroupIdentityGen || 0;
    ps.lastWatermarkRenderAliasMask = computeActiveGroupsAliasMask(ps, true, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, gc);
  }

  function isComputeDispatchWatermarkValidFast(ps, pass, activePipe, baseIsValid) {
    if (baseIsValid && baseIsValid(ps, pass, activePipe)) return true;
    if (!ps || !pass || !activePipe || activePipe.destroyed === true) return false;
    if ((ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) || ps.passHasAppliedAliasRemap === true) return false;
    return ps.verifiedComputePass === pass && ps.verifiedComputePassId === (ps.activePassId | 0) && ps.verifiedComputePipe === activePipe && ps.lastWatermarkComputeAliasMask === 0 && ps.lastWatermarkComputeIdentityGen === (ps.bindGroupIdentityGen || 0);
  }

  function stampComputeDispatchWatermarkFast(ps, pass, activePipe, baseStamp, detectPotentialPassAliasMask, populateActiveAliasGroupDescs, groupCount) {
    if (baseStamp) baseStamp(ps, pass, activePipe);
    if (!ps || ps.verifiedComputePass !== pass) return;
    const gc = typeof groupCount === 'number' ? groupCount : (ps.activeComputeLayoutPipelineId === ps.activeComputePipelineId && typeof ps.activeComputeLayoutGroups === 'number') ? ps.activeComputeLayoutGroups : 4;
    ps.lastWatermarkComputeIdentityGen = ps.bindGroupIdentityGen || 0;
    ps.lastWatermarkComputeAliasMask = computeActiveGroupsAliasMask(ps, false, detectPotentialPassAliasMask, null, populateActiveAliasGroupDescs, gc);
  }

  function prepareBeginExtensionRenderPassAttachments(processor, ps, descriptor, populateFromDescriptor, populateFromDecoded) {
    if (!ps) return;
    const pendingDecoded = ps._pendingDecodedBeginRenderPass || null;
    ps._pendingDecodedBeginRenderPass = null; ps._beginRenderPassPopulatedPass = null; ps._beginRenderPassPopulatedDecoded = null;
    if (pendingDecoded && typeof populateFromDecoded === 'function') { populateFromDecoded(processor, ps, pendingDecoded, descriptor); ps._beginRenderPassPopulatedDecoded = pendingDecoded; }
    else if (typeof populateFromDescriptor === 'function') populateFromDescriptor(processor, ps, descriptor);
  }

  function markBeginExtensionRenderPassPopulated(ps, pass) {
    if (!ps) return;
    if (pass && ps._beginRenderPassPopulatedDecoded) ps._beginRenderPassPopulatedPass = pass;
    else { ps._beginRenderPassPopulatedPass = null; ps._beginRenderPassPopulatedDecoded = null; }
  }

  function canSkipDecodedBeginRenderPassRebuild(ps, decoded, rsExt) {
    if (!ps || !decoded || !rsExt || rsExt._activePassFormatsValid !== true || ps._beginRenderPassPopulatedPass !== ps.activePass || ps._beginRenderPassPopulatedDecoded !== decoded || ps.activePassFormats !== ps.activePassFormatsScratch) return false;
    const scratch = ps.activePassFormatsScratch, decodedColors = decoded.colors, scratchColors = scratch && scratch.colorFormats;
    const reloadColors = ps.activeRenderPassDesc && Array.isArray(ps.activeRenderPassDesc.colorAttachments) ? ps.activeRenderPassDesc.colorAttachments : null;
    if (Array.isArray(decodedColors)) {
      if (!Array.isArray(scratchColors) || scratchColors.length !== decodedColors.length) return false;
      for (let i = 0; i < decodedColors.length; i += 1) {
        if (!decodedColors[i] || (reloadColors && (i >= reloadColors.length || !reloadColors[i] || !reloadColors[i].view))) continue;
        if (!scratchColors[i]) return false;
      }
    }
    const d = decoded.depthStencil;
    return !(d && Number.isInteger(d.textureId) && d.textureId > 0 && d.textureId !== 0xffffffff && (!ps.activeRenderPassDesc || (ps.activeRenderPassDesc.depthStencilAttachment && ps.activeRenderPassDesc.depthStencilAttachment.view)) && !scratch.depthFormat);
  }

  const api = Object.freeze({
    dynamicOffsetsEqualFast, activePassOffsetsMatch, invalidateIdentityWatermarks, bumpBindGroupIdentityAndStateGen,
    recordActiveGroupSlotWithIdentity, tryShortCircuitExactSetBindGroup2, areExplicitDynamicOffsetsValidFast,
    tryFastUpdateDynamicOffsetsSetBindGroup2, computeActiveGroupsAliasMask, isRenderDrawWatermarkValidFast,
    stampRenderDrawWatermarkFast, isComputeDispatchWatermarkValidFast, stampComputeDispatchWatermarkFast,
    prepareBeginExtensionRenderPassAttachments, markBeginExtensionRenderPassPopulated, canSkipDecodedBeginRenderPassRebuild,
  });

  if (root && typeof root === 'object') root.PlayGta6WgpuPassBindGroupFastPath = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
