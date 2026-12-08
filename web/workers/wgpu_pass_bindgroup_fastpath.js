'use strict';

// Bind-group identity vs state generation split, exact SetBindGroup2 rebind short-circuit,
// alias-free dynamic-offset watermark preservation, and BeginRenderPass rebuild dedup (#2419).
//
// Zero external dependencies; dual classic Web Worker
// (importScripts -> globalThis.PlayGta6WgpuPassBindGroupFastPath) and Node CommonJS.
(function initPlayGta6WgpuPassBindGroupFastPath(root) {
  let _cachedPreflight = null;
  function resolveAliasPreflight() {
    return _cachedPreflight || (_cachedPreflight = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) || (root && root.PlayGta6WgpuPassAliasPreflight) || (typeof require === 'function' ? (() => { try { return require('./wgpu_pass_alias_preflight.js'); } catch (_) { return null; } })() : null));
  }
  function dynamicOffsetsEqualFast(a, b) {
    const lenA = a && (Array.isArray(a) || ArrayBuffer.isView(a)) ? a.length : 0;
    const lenB = b && (Array.isArray(b) || ArrayBuffer.isView(b)) ? b.length : 0;
    if (lenA !== lenB) return false;
    for (let i = 0; i < lenA; i += 1) {
      if ((a[i] >>> 0) !== (b[i] >>> 0)) return false;
    }
    return true;
  }

  function activePassOffsetsMatch(prevDyn, offsets) {
    const hasOff = offsets !== undefined && offsets !== null && (Array.isArray(offsets) || ArrayBuffer.isView(offsets));
    const len = hasOff ? offsets.length : 0;
    const prevLen = prevDyn ? prevDyn.count | 0 : 0;
    if (prevLen !== len) return false;
    if (len === 0) return true;
    const vals = prevDyn.values;
    for (let i = 0; i < len; i += 1) {
      if (vals[i] !== (offsets[i] >>> 0)) return false;
    }
    return true;
  }

  function invalidateIdentityWatermarks(ps) {
    if (!ps) return;
    ps.lastWatermarkRenderIdentityGen = -1;
    ps.lastWatermarkRenderAliasMask = -1;
    ps.lastWatermarkComputeIdentityGen = -1;
    ps.lastWatermarkComputeAliasMask = -1;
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

  /**
   * Records an active bind-group slot while distinguishing identity changes
   * (`bindGroupId`/`bindGroup`/`resolvedDesc` changed -> bumps `bindGroupIdentityGen` and
   * `bindGroupStateGen`, invalidates all watermarks) from dynamic-offset-only updates (bumps
   * `bindGroupStateGen` only and preserves identity watermarks when `lastWatermark*AliasMask === 0`).
   */
  function recordActiveGroupSlotWithIdentity(
    ps, groupIndex, bindGroupId, bindGroup, resolvedDesc, effectiveOffsets, isLiveBindGroup, invalidateDrawWatermarks
  ) {
    if (!ps || !ps.activeGroupDescs || !Number.isInteger(groupIndex) || groupIndex < 0 || groupIndex >= 4) {
      return false;
    }
    const nextId = bindGroupId || 0;
    const nextBg = bindGroup || null;
    const nextDesc = resolvedDesc || null;
    const nextOff = effectiveOffsets || null;
    const prevId = ps.activeGroupIds[groupIndex];
    const prevBg = ps.activeGroupBindGroups[groupIndex];
    const prevDesc = ps.activeGroupDescs[groupIndex];
    const prevOff = ps.activeGroupDynamicOffsets[groupIndex];
    const bgDestroyed = Boolean(nextBg && nextBg.destroyed === true);
    const identityChanged = bgDestroyed || prevId !== nextId || prevBg !== nextBg || prevDesc !== nextDesc;
    const offsetsChanged = !identityChanged && !dynamicOffsetsEqualFast(prevOff, nextOff);

    ps.activeGroupIds[groupIndex] = nextId;
    ps.activeGroupBindGroups[groupIndex] = nextBg;
    ps.activeGroupDescs[groupIndex] = nextDesc;
    ps.activeGroupDynamicOffsets[groupIndex] = nextOff;
    if (ps.frameGroupIds && isLiveBindGroup(nextBg) && !nextBg._remappedForPipeline && !nextBg._aliasDesc) {
      ps.frameGroupIds[groupIndex] = nextId;
      ps.frameGroupBindGroups[groupIndex] = nextBg;
      ps.frameGroupDescs[groupIndex] = nextDesc;
      ps.frameGroupDynamicOffsets[groupIndex] = nextOff;
      ps.frameGroupPassKinds[groupIndex] = ps.activePassKind || 'prepass';
    }

    if (identityChanged) {
      bumpBindGroupIdentityAndStateGen(ps, invalidateDrawWatermarks);
      return true;
    }
    if (offsetsChanged) {
      ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
      if (ps.passHasAppliedAliasRemap === true) {
        ps.passHasAppliedAliasRemap = false;
        invalidateIdentityWatermarks(ps);
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        else ps.verifiedComputePass = null;
      } else {
        if (ps.verifiedRenderPass !== null && ps.lastWatermarkRenderAliasMask !== 0) {
          ps.verifiedRenderPass = null;
          ps.lastWatermarkRenderIdentityGen = -1;
          ps.lastWatermarkRenderAliasMask = -1;
        }
        if (ps.verifiedComputePass !== null && ps.lastWatermarkComputeAliasMask !== 0) {
          ps.verifiedComputePass = null;
          ps.lastWatermarkComputeIdentityGen = -1;
          ps.lastWatermarkComputeAliasMask = -1;
        }
      }
    }
    return false;
  }

  /**
   * Zero-alloc exact `(groupIndex, bindGroupId, bindGroup, dynamicOffsets)` rebind short-circuit
   * on an open render/compute pass. Preserves `elideRedundantState`, `_flushHasV1BindGroup`,
   * `elideRemappedBindGroups`, `_onPassPipelineLayoutChange` (`_isPassBindGroupRedundant`),
   * `elidedBindGroupSets` telemetry, and active draw/dispatch watermarks.
   */
  function tryShortCircuitExactSetBindGroup2(processor, ps, rsExt, cmd, meta) {
    if (!ps || !ps.activePass || !cmd || !meta) return false;
    if (cmd._isNoopBindGroup === true) return true;
    const g = meta.groupIndex;
    if (g < 0 || g >= 4 || (g | 0) !== g) return false;
    const passKind = ps.activePassKind;
    if (passKind !== 'render' && passKind !== 'compute') return false;
    const bg = cmd.bindGroup;
    if (!bg || bg.destroyed === true) return false;
    if (!rsExt || !rsExt.elideRedundantState || rsExt._flushHasV1BindGroup) return false;
    const isRemapped = !cmd._rsSetBindGroup || Boolean(bg._remappedForPipeline || bg._aliasDesc);
    if (isRemapped && !rsExt.elideRemappedBindGroups) return false;
    if (ps.passHasAppliedAliasRemap === true) return false;
    const bit = 1 << g;
    if ((ps.deferredRenderBindGroupsMask & bit) !== 0 || (ps.overLimitGroupsMask & bit) !== 0) return false;
    const bgId = meta.bindGroupId || 0;
    if (!ps.activeGroupIds || !ps.activeGroupBindGroups || ps.activeGroupIds[g] !== bgId || ps.activeGroupBindGroups[g] !== bg) {
      return false;
    }
    const cmdDesc = cmd.bindGroupDesc || null;
    if (cmdDesc !== null && ps.activeGroupDescs && ps.activeGroupDescs[g] !== cmdDesc) return false;
    const aps = processor && processor._activePassState;
    if (!aps || aps.bindGroups[g] !== bg) return false;
    const offsets = cmd.offsets || null;
    if (!activePassOffsetsMatch(aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[g], offsets)) return false;
    if (!dynamicOffsetsEqualFast(ps.activeGroupDynamicOffsets && ps.activeGroupDynamicOffsets[g], offsets)) return false;
    if (typeof rsExt._isPassBindGroupRedundant === 'function' && !rsExt._isPassBindGroupRedundant(ps.activePass, g, bg, offsets, passKind)) {
      return false;
    }
    if (g === 0 && ps.group0Entry && (ps.group0Entry.bindGroupId !== bgId || ps.group0Entry.bindGroup !== bg)) {
      return false;
    }
    if (rsExt.telemetry) rsExt.telemetry.elidedBindGroupSets += 1;
    ps.exactBindGroupShortCircuits = (ps.exactBindGroupShortCircuits || 0) + 1;
    return true;
  }

  // Computes layout-masked exact alias/dynamic-sensitivity mask across active groups 0..limit-1.
  function computeActiveGroupsAliasMask(
    ps, isRender, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, groupCount
  ) {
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
    for (let g = 0; g < limit; g += 1) {
      if (bgs && bgs[g] && !aliasDescs[g]) { mask |= 8; break; }
    }
    let coarse = detectPotentialPassAliasMask ? (detectPotentialPassAliasMask(aliasDescs) | 0) : 0;
    const atts = isRender && ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0 ? ps.activeRenderPassAttachments : null;
    if (atts && hasRenderAttachmentTextureConflictSafe && hasRenderAttachmentTextureConflictSafe(aliasDescs, atts)) coarse |= 4;
    if (coarse !== 0) {
      const pf = resolveAliasPreflight();
      mask |= pf && typeof pf.analyzeActualAliasConflictMask === 'function'
        ? pf.analyzeActualAliasConflictMask(aliasDescs, ps.activeGroupDynamicOffsets, atts, limit)
        : coarse;
    }
    return mask;
  }

  function isRenderDrawWatermarkValidFast(processor, ps, pass, activePipelineId, activePipeline, baseIsValid) {
    if (baseIsValid && baseIsValid(processor, ps, pass, activePipelineId, activePipeline)) return true;
    if (!ps || !pass || activePipelineId === null || !activePipeline || activePipeline.destroyed === true) return false;
    if (
      ps.specializedActiveKey !== null ||
      ps.deferredRenderBindGroupsMask !== 0 ||
      (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
      ps.passHasAppliedAliasRemap === true ||
      (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) ||
      (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0)
    ) {
      return false;
    }
    const aps = processor && processor._activePassState;
    if (!aps || aps.pipeline !== activePipeline) return false;
    return (
      ps.verifiedRenderPass === pass &&
      ps.verifiedRenderPassId === (ps.activePassId | 0) &&
      ps.verifiedRenderPipeId === activePipelineId &&
      ps.verifiedRenderPipe === activePipeline &&
      ps.verifiedRenderVbGen === (ps.vbStateGen || 0) &&
      ps.lastWatermarkRenderAliasMask === 0 &&
      ps.lastWatermarkRenderIdentityGen === (ps.bindGroupIdentityGen || 0)
    );
  }

  function stampRenderDrawWatermarkFast(
    processor, ps, pass, activePipelineId, activePipeline, baseStamp,
    detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, groupCount
  ) {
    if (baseStamp) baseStamp(processor, ps, pass, activePipelineId, activePipeline);
    if (!ps || ps.verifiedRenderPass !== pass) return;
    const pf = resolveAliasPreflight();
    const gc = typeof groupCount === 'number' ? groupCount : (pf && typeof pf.activeRenderLayoutGroupCount === 'function' ? pf.activeRenderLayoutGroupCount(processor, ps) : 4);
    ps.lastWatermarkRenderIdentityGen = ps.bindGroupIdentityGen || 0;
    ps.lastWatermarkRenderAliasMask = computeActiveGroupsAliasMask(
      ps, true, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs, gc
    );
  }

  function isComputeDispatchWatermarkValidFast(ps, pass, activePipe, baseIsValid) {
    if (baseIsValid && baseIsValid(ps, pass, activePipe)) return true;
    if (!ps || !pass || !activePipe || activePipe.destroyed === true) return false;
    if ((ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) || ps.passHasAppliedAliasRemap === true) return false;
    return (
      ps.verifiedComputePass === pass &&
      ps.verifiedComputePassId === (ps.activePassId | 0) &&
      ps.verifiedComputePipe === activePipe &&
      ps.lastWatermarkComputeAliasMask === 0 &&
      ps.lastWatermarkComputeIdentityGen === (ps.bindGroupIdentityGen || 0)
    );
  }

  function stampComputeDispatchWatermarkFast(
    ps, pass, activePipe, baseStamp, detectPotentialPassAliasMask, populateActiveAliasGroupDescs, groupCount
  ) {
    if (baseStamp) baseStamp(ps, pass, activePipe);
    if (!ps || ps.verifiedComputePass !== pass) return;
    const gc = typeof groupCount === 'number' ? groupCount
      : (ps.activeComputeLayoutPipelineId === ps.activeComputePipelineId && typeof ps.activeComputeLayoutGroups === 'number')
        ? ps.activeComputeLayoutGroups : 4;
    ps.lastWatermarkComputeIdentityGen = ps.bindGroupIdentityGen || 0;
    ps.lastWatermarkComputeAliasMask = computeActiveGroupsAliasMask(
      ps, false, detectPotentialPassAliasMask, null, populateActiveAliasGroupDescs, gc
    );
  }

  function prepareBeginExtensionRenderPassAttachments(
    processor, ps, descriptor, populateFromDescriptor, populateFromDecoded
  ) {
    if (!ps) return;
    const pendingDecoded = ps._pendingDecodedBeginRenderPass || null;
    ps._pendingDecodedBeginRenderPass = null;
    ps._beginRenderPassPopulatedPass = null;
    ps._beginRenderPassPopulatedDecoded = null;
    if (pendingDecoded && typeof populateFromDecoded === 'function') {
      populateFromDecoded(processor, ps, pendingDecoded, descriptor);
      ps._beginRenderPassPopulatedDecoded = pendingDecoded;
    } else if (typeof populateFromDescriptor === 'function') {
      populateFromDescriptor(processor, ps, descriptor);
    }
  }

  function markBeginExtensionRenderPassPopulated(ps, pass) {
    if (!ps) return;
    if (pass && ps._beginRenderPassPopulatedDecoded) {
      ps._beginRenderPassPopulatedPass = pass;
    } else {
      ps._beginRenderPassPopulatedPass = null;
      ps._beginRenderPassPopulatedDecoded = null;
    }
  }

  function canSkipDecodedBeginRenderPassRebuild(ps, decoded, rsExt) {
    if (
      !ps || !decoded || !rsExt || rsExt._activePassFormatsValid !== true ||
      ps._beginRenderPassPopulatedPass !== ps.activePass ||
      ps._beginRenderPassPopulatedDecoded !== decoded ||
      ps.activePassFormats !== ps.activePassFormatsScratch
    ) {
      return false;
    }
    const scratch = ps.activePassFormatsScratch;
    const decodedColors = decoded.colors;
    const scratchColors = scratch && scratch.colorFormats;
    const reloadColors =
      ps.activeRenderPassDesc && Array.isArray(ps.activeRenderPassDesc.colorAttachments)
        ? ps.activeRenderPassDesc.colorAttachments
        : null;
    if (Array.isArray(decodedColors)) {
      if (!Array.isArray(scratchColors) || scratchColors.length !== decodedColors.length) return false;
      for (let i = 0; i < decodedColors.length; i += 1) {
        if (!decodedColors[i]) continue;
        if (reloadColors && (i >= reloadColors.length || !reloadColors[i] || !reloadColors[i].view)) continue;
        if (!scratchColors[i]) return false;
      }
    }
    const d = decoded.depthStencil;
    if (
      d && Number.isInteger(d.textureId) && d.textureId > 0 && d.textureId !== 0xffffffff &&
      (!ps.activeRenderPassDesc || (ps.activeRenderPassDesc.depthStencilAttachment && ps.activeRenderPassDesc.depthStencilAttachment.view)) &&
      !scratch.depthFormat
    ) {
      return false;
    }
    return true;
  }

  const api = Object.freeze({
    dynamicOffsetsEqualFast,
    activePassOffsetsMatch,
    invalidateIdentityWatermarks,
    bumpBindGroupIdentityAndStateGen,
    recordActiveGroupSlotWithIdentity,
    tryShortCircuitExactSetBindGroup2,
    computeActiveGroupsAliasMask,
    isRenderDrawWatermarkValidFast,
    stampRenderDrawWatermarkFast,
    isComputeDispatchWatermarkValidFast,
    stampComputeDispatchWatermarkFast,
    prepareBeginExtensionRenderPassAttachments,
    markBeginExtensionRenderPassPopulated,
    canSkipDecodedBeginRenderPassRebuild,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassBindGroupFastPath = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
