'use strict';

// Pass-command flush preflight & frame-level dirty-flag tracker (#2419, Track A2):
// - Zero-alloc per-frame dirty bitmask (`processor._framePreflightFlags`) updated at packet enqueue
//   so clean steady-state frames fast-skip the redundant full `_passCommands` traversal in O(1).
// - When dirty, executes exact lossless validation, auto-layout group-0 remapping, indirect
//   validation (with `_preflightCheckedGen` stamping & cached buffer lookup), and in-place compaction.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassFlushPreflight) and Node.js CommonJS (module.exports).

(function (root) {
  const PREFLIGHT_FLAG_NONE = 0, PREFLIGHT_FLAG_AUTO_LAYOUT = 1 << 0, PREFLIGHT_FLAG_PENDING_PIPELINE = 1 << 1;
  const PREFLIGHT_FLAG_INDIRECT = 1 << 2, PREFLIGHT_FLAG_UNVALIDATED_DISPATCH = 1 << 3, PREFLIGHT_FLAG_BIND_GROUP_CHECK = 1 << 4;
  const PREFLIGHT_FLAG_INDEX_BUFFER_CHECK = 1 << 5, PREFLIGHT_FLAG_RESOURCE_MUTATED = 1 << 6, PREFLIGHT_FLAG_UNTRACKED = 1 << 7;
  const GPU_BUFFER_USAGE_INDEX_FALLBACK = 0x0010, RT_ARENA_GROUP_INDEX_FALLBACK = 3, MAX_CLEAN_DIAG_COMPUTE_PIPES = 16384;

  function createTrack(bglIds) {
    return {
      pipeId: null, pipeValid: false, autoLayout: null, hasKnownLayout: false,
      reqMask: 0, expectsGroup0: false, expectedBgls: null,
      boundMask: 0, invalidMask: 0, failedMask: 0,
      bglIds: bglIds || new Int32Array(8).fill(-1),
      g0Bound: false, hasLastG0: false, pending: false, overLimit: false, hadExplicitPipe: false,
    };
  }

  function resetTrack(t, clearBindings) {
    t.pipeId = null; t.pipeValid = false; t.autoLayout = null; t.hasKnownLayout = false;
    t.reqMask = 0; t.expectsGroup0 = false; t.expectedBgls = null;
    t.g0Bound = false; t.hasLastG0 = false; t.pending = false; t.overLimit = false; t.hadExplicitPipe = false;
    if (clearBindings) { t.boundMask = 0; t.invalidMask = 0; t.failedMask = 0; t.bglIds.fill(-1); }
  }

  function clearTrackPipeline(t) {
    t.autoLayout = null; t.hasKnownLayout = false; t.reqMask = 0;
    t.expectsGroup0 = false; t.expectedBgls = null; t.g0Bound = false;
  }

  function revalidateTrackBgls(t) {
    const exp = t.expectedBgls, failed = t.failedMask, bglIds = t.bglIds;
    let bMask = t.boundMask, iMask = exp ? t.invalidMask : failed;
    const expLen = exp ? exp.length : 0;
    for (let g = 0; g < 8; g += 1) {
      const bit = 1 << g;
      if (!exp) { if ((failed & bit) === 0 && bglIds[g] >= 0) bMask |= bit; continue; }
      if ((failed & bit) !== 0) { bMask &= ~bit; iMask |= bit; continue; }
      const boundBgl = bglIds[g];
      if (boundBgl < 0) continue;
      const expectedBgl = g < expLen ? exp[g] || 0 : 0;
      if (expectedBgl > 0 && boundBgl > 0 && boundBgl !== expectedBgl) { bMask &= ~bit; iMask |= bit; }
      else { bMask |= bit; iMask &= ~bit; }
    }
    t.boundMask = bMask; t.invalidMask = iMask;
  }

  function applyExplicitLayoutToTrack(t, layoutMeta, expectsGroup0) {
    t.hasKnownLayout = Boolean(layoutMeta);
    t.reqMask = layoutMeta ? layoutMeta.requiredGroupsMask || 0 : 0;
    t.expectsGroup0 = Boolean(expectsGroup0);
    t.expectedBgls = layoutMeta && Array.isArray(layoutMeta.groupBglIds) ? layoutMeta.groupBglIds : null;
    revalidateTrackBgls(t);
  }

  function applyTrackBindGroup(t, gIdx, bgBit, bgLayoutId) {
    t.failedMask &= ~bgBit;
    if (gIdx >= 0 && gIdx < 8) t.bglIds[gIdx] = bgLayoutId;
    const exp = !t.autoLayout && t.expectedBgls && gIdx >= 0 && gIdx < t.expectedBgls.length ? t.expectedBgls[gIdx] || 0 : 0;
    if (exp > 0 && bgLayoutId > 0 && bgLayoutId !== exp) { t.boundMask &= ~bgBit; t.invalidMask |= bgBit; }
    else { t.boundMask |= bgBit; t.invalidMask &= ~bgBit; }
  }

  function markTrackSlotInvalid(t, gIdx, bit, clearG0) {
    t.boundMask &= ~bit; t.invalidMask |= bit; t.failedMask |= bit;
    if (gIdx >= 0 && gIdx < 8) t.bglIds[gIdx] = -1;
    if (clearG0 && gIdx === 0) { t.g0Bound = false; t.hasLastG0 = false; }
  }

  function computeBadGroupMask(t, isCompute) {
    if (!t.hasKnownLayout) return t.invalidMask;
    const missing = t.reqMask & ~t.boundMask, invalid = t.reqMask & t.invalidMask;
    return !isCompute && t.expectsGroup0 && invalid === 0 && missing === 1 ? 0 : missing | invalid;
  }

  function createFramePreflightState() {
    return {
      syncedArray: null, syncedLen: 0, activePassMode: null,
      inExplicitRenderPass: false, hasIndexBufferInPass: false, hasPrePassIndexBuffer: false,
      enqR: createTrack(), enqC: createTrack(), walkR: createTrack(), walkC: createTrack(),
      indCache: { bufId: -1, buf: null, meta: null },
      bgScratch: { gIdx: 0, bgId: 0, bgDesc: null, dynOff: null, isSbg2: false },
      waitOpts: { processor: null, rsExt: null, isSwapchain: false },
      cleanComputeDispatches: 0, cleanComputePipeIds: [], cleanComputePipeCount: 0,
      _cachedMaxWgDevice: null, _cachedMaxWg: 65535, preflightGen: 1, fastSkips: 0, fullWalks: 0,
    };
  }

  function resetFramePreflightState(pf, cmdsRef) {
    pf.syncedArray = cmdsRef || null; pf.syncedLen = 0; pf.activePassMode = null;
    pf.inExplicitRenderPass = false; pf.hasIndexBufferInPass = false; pf.hasPrePassIndexBuffer = false;
    resetTrack(pf.enqR, true); resetTrack(pf.enqC, true);
    pf.cleanComputeDispatches = 0; pf.cleanComputePipeCount = 0;
  }

  function resetFramePreflight(processor, pf) {
    if (processor) processor._framePreflightFlags = PREFLIGHT_FLAG_NONE;
    const state = pf || (processor && processor._framePreflightState) || null;
    if (state) resetFramePreflightState(state, processor ? processor._passCommands : null);
  }
  function markFramePreflightDirty(processor, flag) {
    if (processor) processor._framePreflightFlags = ((processor._framePreflightFlags | 0) | (flag | 0)) >>> 0;
  }
  function syncEnqueuePrecheck(processor, pf, prevLen) {
    const cmds = processor._passCommands;
    if (!cmds) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNTRACKED); return false; }
    if (prevLen === 0 && (pf.syncedLen !== 0 || pf.syncedArray !== cmds)) resetFramePreflightState(pf, cmds);
    else if (pf.syncedArray !== cmds || prevLen !== pf.syncedLen) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNTRACKED); return false; }
    return true;
  }
  function isIndexBufferValid(processor, bufferId, indexUsageBit) {
    const idxBuf = processor.buffers ? processor.buffers.get(bufferId) : null;
    const idxMeta = processor._bufferMeta && typeof processor._bufferMeta.get === 'function' ? processor._bufferMeta.get(bufferId) : null;
    const idxUsage = idxBuf && typeof idxBuf.usage === 'number' ? idxBuf.usage
      : idxMeta && typeof idxMeta.usage === 'number' ? idxMeta.usage
      : idxBuf && idxBuf.desc && typeof idxBuf.desc.usage === 'number' ? idxBuf.desc.usage : null;
    return Boolean(idxBuf && idxBuf.destroyed !== true && (idxUsage === null || (idxUsage & indexUsageBit) !== 0));
  }
  function noteBenignCommands(processor, prevLen) {
    if (!processor || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (pf && syncEnqueuePrecheck(processor, pf, prevLen)) pf.syncedLen = processor._passCommands.length;
  }
  function notePassBoundary(processor, isBeginRenderPass, targetIsSwapchain, prevLen) {
    if (!processor || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    const preservePrePassIb = isBeginRenderPass && !pf.inExplicitRenderPass && pf.hasPrePassIndexBuffer && !targetIsSwapchain;
    pf.inExplicitRenderPass = isBeginRenderPass; pf.hasPrePassIndexBuffer = false;
    pf.activePassMode = isBeginRenderPass ? 'render' : null;
    resetTrack(pf.enqC, true); resetTrack(pf.enqR, true);
    pf.hasIndexBufferInPass = preservePrePassIb; pf.syncedLen = processor._passCommands.length;
  }
  function noteSetIndexBuffer(processor, handler, bufferId, prevLen) {
    if (handler) handler._everSawSetIndexBuffer = true;
    if (!processor || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    const valid = isIndexBufferValid(processor, bufferId, GPU_BUFFER_USAGE_INDEX_FALLBACK);
    pf.hasIndexBufferInPass = valid; if (!pf.inExplicitRenderPass) pf.hasPrePassIndexBuffer = valid;
    pf.syncedLen = processor._passCommands.length;
  }

  function noteSetPipeline(processor, handler, pipelineId, pipelineObj, prevLen) {
    if (!processor || !handler || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    if (handler.isAsyncPipelinePending(pipelineId, false)) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_PENDING_PIPELINE); return; }
    const rAutoMap = handler.renderPipelineAutoLayoutMeta;
    const rMeta = rAutoMap && rAutoMap.size > 0 ? rAutoMap.get(pipelineId) || null : null;
    if ((rMeta && rMeta.autoLayoutRemap) || (!pipelineObj && (!processor.pipelines || !processor.pipelines.has(pipelineId)))) {
      markFramePreflightDirty(processor, PREFLIGHT_FLAG_AUTO_LAYOUT); return;
    }
    resetTrack(pf.enqC, pf.activePassMode === 'compute');
    pf.activePassMode = 'render'; pf.enqR.pipeId = pipelineId;
    const rPipeMeta = processor._pipelineMeta ? processor._pipelineMeta.get(pipelineId) || null : null;
    const rLayoutMeta = rPipeMeta && rPipeMeta.layoutId ? handler.pipelineLayoutMeta.get(rPipeMeta.layoutId) || null : null;
    applyExplicitLayoutToTrack(pf.enqR, rLayoutMeta, rPipeMeta && rPipeMeta.expectsGroup0);
    pf.syncedLen = processor._passCommands.length;
  }

  function noteSetComputePipeline(processor, handler, pipelineId, prevLen) {
    if (!processor || !handler || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    if (handler.isAsyncPipelinePending(pipelineId, true)) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_PENDING_PIPELINE); return; }
    if (!processor.computePipelines || !processor.computePipelines.has(pipelineId)) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_AUTO_LAYOUT); return; }
    const cMeta = handler.computePipelineMeta ? handler.computePipelineMeta.get(pipelineId) || null : null;
    if (cMeta && cMeta.autoLayoutRemap) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_AUTO_LAYOUT); return; }
    if (pf.activePassMode === 'render') { pf.hasIndexBufferInPass = false; pf.hasPrePassIndexBuffer = false; pf.inExplicitRenderPass = false; }
    resetTrack(pf.enqR, pf.activePassMode === 'render');
    pf.activePassMode = 'compute'; pf.enqC.hadExplicitPipe = true; pf.enqC.pipeId = pipelineId; pf.enqC.pipeValid = true;
    const cLayoutMeta = cMeta && cMeta.layoutId ? handler.pipelineLayoutMeta.get(cMeta.layoutId) || null : null;
    applyExplicitLayoutToTrack(pf.enqC, cLayoutMeta, false);
    pf.syncedLen = processor._passCommands.length;
  }

  function noteSetBindGroupV1(processor) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); }

  function noteSetBindGroup2(processor, handler, pushedCmd, ok, prevLen) {
    if (!processor || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState, cmds = processor._passCommands;
    if (!pf) return;
    if (!cmds) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNTRACKED); return; }
    if (!ok) { if (cmds.length > prevLen) markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); return; }
    if (!syncEnqueuePrecheck(processor, pf, prevLen)) return;
    if (cmds.length !== prevLen + 1 || !pushedCmd || !pushedCmd.bindGroup || pushedCmd._rsInvalidBindGroup) {
      markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); return;
    }
    const gIdx = pushedCmd.groupIndex;
    const bgDesc = pushedCmd.bindGroupDesc || (handler && handler._resolveBindGroupDescriptor(pushedCmd.bindGroupId));
    if (gIdx === 0 && bgDesc && (bgDesc.sampleTypeNonIntegers || bgDesc.sampleTypeReverseMismatches)) {
      markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); return;
    }
    const bgBit = gIdx >= 0 && gIdx < 31 ? 1 << gIdx : 0;
    const bgLayoutId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
    if (bgBit !== 0) {
      if (pf.activePassMode === 'compute') applyTrackBindGroup(pf.enqC, gIdx, bgBit, bgLayoutId);
      else if (pf.activePassMode === 'render') applyTrackBindGroup(pf.enqR, gIdx, bgBit, bgLayoutId);
    }
    pf.syncedLen = cmds.length;
  }

  function noteRenderDraw(processor, handler, isIndexed, prevLen) {
    if (!processor || !handler || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    resetTrack(pf.enqC, pf.activePassMode === 'compute');
    pf.activePassMode = 'render';
    if (isIndexed && !pf.hasIndexBufferInPass && (handler._everSawSetIndexBuffer || Boolean(handler.device && typeof handler.device.pushErrorScope === 'function'))) {
      markFramePreflightDirty(processor, PREFLIGHT_FLAG_INDEX_BUFFER_CHECK); return;
    }
    if (computeBadGroupMask(pf.enqR, false) !== 0) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); return; }
    pf.syncedLen = processor._passCommands.length;
  }

  function noteComputeDispatch(processor, handler, x, y, z, prevLen, getMaxWgFn) {
    if (!processor || !handler || (processor._framePreflightFlags | 0) !== 0) return;
    const pf = processor._framePreflightState;
    if (!pf || !syncEnqueuePrecheck(processor, pf, prevLen)) return;
    const c = pf.enqC;
    if (c.hadExplicitPipe && !c.pipeValid) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNVALIDATED_DISPATCH); return; }
    const dev = handler.device || processor.device || null;
    let maxWg = pf._cachedMaxWg;
    if (dev !== pf._cachedMaxWgDevice) {
      pf._cachedMaxWgDevice = dev;
      maxWg = typeof getMaxWgFn === 'function' ? getMaxWgFn(dev)
        : dev && dev.limits && typeof dev.limits.maxComputeWorkgroupsPerDimension === 'number' && dev.limits.maxComputeWorkgroupsPerDimension > 0
          ? dev.limits.maxComputeWorkgroupsPerDimension : 65535;
      pf._cachedMaxWg = maxWg;
    }
    if (!(x >= 1 && y >= 1 && z >= 1 && x <= maxWg && y <= maxWg && z <= maxWg && (x | 0) === x && (y | 0) === y && (z | 0) === z)) {
      markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNVALIDATED_DISPATCH); return;
    }
    if (computeBadGroupMask(c, true) !== 0) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_BIND_GROUP_CHECK); return; }
    pf.cleanComputeDispatches += 1;
    if (processor._diagnosticsTracker && c.pipeId) {
      if (pf.cleanComputePipeCount >= MAX_CLEAN_DIAG_COMPUTE_PIPES) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_UNVALIDATED_DISPATCH); return; }
      pf.cleanComputePipeIds[pf.cleanComputePipeCount] = c.pipeId;
      pf.cleanComputePipeCount += 1;
    }
    pf.syncedLen = processor._passCommands.length;
  }

  function noteIndirectCommand(processor) { markFramePreflightDirty(processor, PREFLIGHT_FLAG_INDIRECT); }

  function checkIndirectCached(proc, handler, cType, cmd, preflightGen, indCache, validateIndirectCommand) {
    if (cmd._preflightCheckedGen === preflightGen) return true;
    if (cmd.bufferId !== indCache.bufId) {
      indCache.bufId = cmd.bufferId;
      indCache.buf = proc.buffers ? proc.buffers.get(cmd.bufferId) : null;
      indCache.meta = proc._bufferMeta && typeof proc._bufferMeta.get === 'function' ? proc._bufferMeta.get(cmd.bufferId) : null;
    }
    const res = validateIndirectCommand(cType, indCache.buf, cmd.offset, indCache.meta, handler._scratch.indirectCheck);
    if (!res.valid) {
      handler.telemetry.skippedInvalidIndirectOps += 1;
      handler._recordTelemetryWarningOnce(`skip-indirect:${cType}:${res.reason}:${cmd.bufferId}`, `skipped ${cType} on buffer ${cmd.bufferId} offset ${cmd.offset}: ${res.reason}`);
      return false;
    }
    cmd._preflightCheckedGen = preflightGen;
    return true;
  }

  function noteSampleTypeHint(mod, handler, isCompute, track, lastG0) {
    if (!track.pipeId || !track.hasLastG0 || !lastG0.bindGroupDesc || !mod || typeof mod.noteActivePipelineNonInteger !== 'function') return;
    const list = !track.autoLayout
      ? lastG0.bindGroupDesc.sampleTypeNonIntegers || lastG0.bindGroupDesc.sampleTypeReverseMismatches
      : lastG0.bindGroupDesc.sampleTypeReverseMismatches;
    if (list) mod.noteActivePipelineNonInteger(handler, isCompute, track.pipeId, 0, list);
  }

  function extractBgFields(handler, cmd, isSetBgV1, SetBindGroup2Command, EMPTY_DYNAMIC_OFFSETS, normalizeDynamicOffsets, out) {
    const isSbg2 = Boolean(SetBindGroup2Command && cmd instanceof SetBindGroup2Command);
    out.isSbg2 = isSbg2;
    if (isSbg2) {
      out.gIdx = cmd.groupIndex; out.bgId = cmd.bindGroupId;
      out.bgDesc = cmd.bindGroupDesc || handler._resolveBindGroupDescriptor(cmd.bindGroupId); out.dynOff = cmd.offsets;
    } else if (cmd._rsSetBindGroup) {
      const s = cmd._rsSetBindGroup, raw = s.offsets || s.dynamicOffsets;
      out.gIdx = s.groupIndex; out.bgId = s.bindGroupId;
      out.bgDesc = s.bindGroupDesc || handler._resolveBindGroupDescriptor(s.bindGroupId);
      out.dynOff = raw === EMPTY_DYNAMIC_OFFSETS ? EMPTY_DYNAMIC_OFFSETS : normalizeDynamicOffsets(raw);
    } else {
      const s = isSetBgV1 ? cmd : cmd._wgpuMeta;
      out.gIdx = s.groupIndex; out.bgId = s.bindGroupId;
      out.bgDesc = handler._resolveBindGroupDescriptor(s.bindGroupId);
      out.dynOff = normalizeDynamicOffsets(s.dynamicOffsets || s.offsets);
    }
    return out;
  }

  function remapAutoGroup0(handler, proc, isCompute, track, bgId, bgDesc, dynOff) {
    const pipe = isCompute ? proc.computePipelines.get(track.pipeId) : proc.pipelines.get(track.pipeId);
    const res = handler._getOrCreateRemappedBindGroup(isCompute, track.pipeId, pipe, track.autoLayout.wgslBindings, bgId, bgDesc, dynOff, handler._scratchRemapResult);
    track.g0Bound = true;
    return res;
  }

  function hasSubsequentDrawInPass(cmds, startIdx, cmdCount) {
    for (let j = startIdx; j < cmdCount; j += 1) {
      const next = cmds[j];
      if (!next) continue;
      const nt = next.type;
      if (nt === 'draw' || nt === 'drawIndexed' || nt === 'drawIndirect' || nt === 'drawIndexedIndirect') return true;
      if (nt === 'setPipeline' || nt === 'setComputePipeline') return false;
      const pk = (next._wgpuMeta && next._wgpuMeta.kind) || next._rsPassOp || null;
      if (pk === 'beginRenderPass' || pk === 'endRenderPass') return false;
    }
    return false;
  }

  function hasSubsequentDispatchInPass(cmds, startIdx, cmdCount) {
    for (let j = startIdx; j < cmdCount; j += 1) {
      const next = cmds[j];
      if (!next) continue;
      const nt = next.type;
      if (nt === 'dispatchCompute' || nt === 'dispatchIndirect') return true;
      if (nt === 'setComputePipeline' || nt === 'setPipeline') return false;
      const pk = (next._wgpuMeta && next._wgpuMeta.kind) || next._rsPassOp || null;
      if (pk === 'beginRenderPass' || pk === 'endRenderPass') return false;
    }
    return false;
  }

  function preparePassCommandsForFlush(handler, deps) {
    const genBefore = handler._cachedDeviceGeneration;
    handler._syncDeviceGeneration();
    handler._flushHasV1BindGroup = false;
    handler._resetPassState(null);
    const proc = handler.processor, cmds = proc && proc._passCommands;
    if (!Array.isArray(cmds) || cmds.length === 0) { resetFramePreflight(proc); return false; }

    const pf = proc._framePreflightState || null;
    if (handler._cachedDeviceGeneration !== genBefore) markFramePreflightDirty(proc, PREFLIGHT_FLAG_RESOURCE_MUTATED);
    if (pf && (proc._framePreflightFlags | 0) === PREFLIGHT_FLAG_NONE && pf.syncedArray === cmds && pf.syncedLen === cmds.length) {
      if (pf.cleanComputeDispatches > 0) {
        handler.telemetry.computeDispatchCount += pf.cleanComputeDispatches;
        const diag = proc._diagnosticsTracker;
        if (diag && pf.cleanComputePipeCount > 0) {
          const ids = pf.cleanComputePipeIds;
          for (let k = 0, n = pf.cleanComputePipeCount; k < n; k += 1) diag.recordComputeDispatch(ids[k], false);
        }
      }
      pf.fastSkips += 1;
      resetFramePreflight(proc, pf);
      return true;
    }

    const {
      SetBindGroup2Command, EMPTY_DYNAMIC_OFFSETS, normalizeDynamicOffsets,
      validateIndirectCommand, validateComputeDispatch, getSampleTypeHintsMod,
      GPU_BUFFER_USAGE_INDEX = GPU_BUFFER_USAGE_INDEX_FALLBACK,
      RT_ARENA_GROUP_INDEX = RT_ARENA_GROUP_INDEX_FALLBACK,
    } = deps;
    const sampleTypeHintsMod = typeof getSampleTypeHintsMod === 'function' ? getSampleTypeHintsMod() : null;
    const r = pf ? pf.walkR : createTrack(handler._scratchBoundRenderGroupBglIds);
    const c = pf ? pf.walkC : createTrack(handler._scratchBoundComputeGroupBglIds);
    resetTrack(r, true); resetTrack(c, true);
    const lastRenderG0 = handler._scratchLastRenderGroup0, lastComputeG0 = handler._scratchLastComputeGroup0;
    const indCache = pf ? pf.indCache : { bufId: -1, buf: null, meta: null };
    indCache.bufId = -1; indCache.buf = null; indCache.meta = null;
    const bgScratch = pf ? pf.bgScratch : { gIdx: 0, bgId: 0, bgDesc: null, dynOff: null, isSbg2: false };
    const waitOpts = pf ? pf.waitOpts : { processor: null, rsExt: null, isSwapchain: false };
    const pipelineWait =
      proc._presentPipelineWait && typeof proc._presentPipelineWait.tryResolveInPreflight === 'function'
        ? proc._presentPipelineWait
        : null;

    let activePassMode = null, inExplicitRenderPass = false, hasIndexBufferInPass = false;
    let hasPrePassIndexBuffer = false, activePassIsSwapchain = true;
    const deviceHasStrictValidation = Boolean(handler.device && typeof handler.device.pushErrorScope === 'function');
    const presentPolicy = proc._presentPolicy && typeof proc._presentPolicy.noteSkippedDrawInPass === 'function' ? proc._presentPolicy : null;
    const visualProbeEnabled = Boolean(proc._visualProbe && proc._visualProbe.enabled);
    let hasRenderAutoLayouts = Boolean(handler.renderPipelineAutoLayoutMeta && handler.renderPipelineAutoLayoutMeta.size > 0);
    let preflightGen = 1;
    if (pf) {
      preflightGen = ((pf.preflightGen | 0) + 1) | 0;
      if (preflightGen === 0) preflightGen = 1;
      pf.preflightGen = preflightGen; pf.fullWalks += 1;
    }

    const cmdCount = cmds.length;
    let writeIdx = 0, scratchOut = null;
    const emitOne = (item, idx) => { if (scratchOut !== null) scratchOut.push(item); else { if (writeIdx !== idx || item !== cmds[idx]) cmds[writeIdx] = item; writeIdx += 1; } };
    const emitPair = (first, second, idx) => {
      if (scratchOut !== null) scratchOut.push(first, second);
      else if (writeIdx < idx) { cmds[writeIdx] = first; cmds[writeIdx + 1] = second; writeIdx += 2; }
      else {
        scratchOut = handler._scratchFilteredCmds; scratchOut.length = writeIdx;
        for (let k = 0; k < writeIdx; k += 1) scratchOut[k] = cmds[k];
        scratchOut.push(first, second);
      }
    };

    for (let i = 0; i < cmdCount; i += 1) {
      const cmd = cmds[i];
      if (!cmd) continue;
      const cType = cmd.type;
      if (cType === 'setVertexBuffer' || cType === 'copyBuffer' || cType === 'setViewport' || cType === 'setScissorRect' || cType === 'setBlendConstant' || cType === 'setStencilReference') {
        emitOne(cmd, i); continue;
      }
      if (cmd._rsInvalidBindGroup) {
        const gIdx = cmd._rsInvalidBindGroup.groupIndex, bit = gIdx >= 0 && gIdx < 31 ? 1 << gIdx : 0;
        if (bit !== 0) {
          if (activePassMode !== 'render') markTrackSlotInvalid(c, gIdx, bit, true);
          if (activePassMode !== 'compute') markTrackSlotInvalid(r, gIdx, bit, true);
        }
        continue;
      }
      const passOpKind = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;
      if (passOpKind === 'beginRenderPass' || passOpKind === 'endRenderPass') {
        const isBegin = passOpKind === 'beginRenderPass';
        const preservePrePassIb = isBegin && !inExplicitRenderPass && hasPrePassIndexBuffer && cmd._targetIsSwapchain !== true;
        inExplicitRenderPass = isBegin; activePassIsSwapchain = isBegin ? cmd._targetIsSwapchain === true : true;
        hasPrePassIndexBuffer = false; activePassMode = isBegin ? 'render' : null;
        resetTrack(c, true); resetTrack(r, true); hasIndexBufferInPass = preservePrePassIb;
        emitOne(cmd, i); continue;
      }
      if (cType === 'setIndexBuffer') {
        handler._everSawSetIndexBuffer = true;
        const idxValid = isIndexBufferValid(proc, cmd.bufferId, GPU_BUFFER_USAGE_INDEX);
        hasIndexBufferInPass = idxValid; if (!inExplicitRenderPass) hasPrePassIndexBuffer = idxValid;
        emitOne(cmd, i); continue;
      }
      if (cType === 'setPipeline') {
        resetTrack(c, activePassMode === 'compute');
        activePassMode = 'render'; r.overLimit = false; r.pipeId = cmd.pipelineId;
        r.pending = handler.isAsyncPipelinePending(cmd.pipelineId, false);
        if (r.pending && pipelineWait && hasSubsequentDrawInPass(cmds, i + 1, cmdCount)) {
          waitOpts.processor = proc; waitOpts.rsExt = handler; waitOpts.isSwapchain = activePassIsSwapchain;
          if (pipelineWait.tryResolveInPreflight('render', cmd.pipelineId, waitOpts)) {
            r.pending = handler.isAsyncPipelinePending(cmd.pipelineId, false);
            if (!r.pending && !hasRenderAutoLayouts && handler.renderPipelineAutoLayoutMeta && handler.renderPipelineAutoLayoutMeta.size > 0) {
              hasRenderAutoLayouts = true;
            }
          }
        }
        if (r.pending) { clearTrackPipeline(r); continue; }
        const rMeta = hasRenderAutoLayouts ? handler.renderPipelineAutoLayoutMeta.get(cmd.pipelineId) || null : null;
        r.autoLayout = rMeta && rMeta.autoLayoutRemap ? rMeta : null;
        if (r.autoLayout) { r.hasKnownLayout = true; r.reqMask = 0; r.expectsGroup0 = false; r.expectedBgls = null; }
        else {
          const rPipeMeta = proc._pipelineMeta ? proc._pipelineMeta.get(cmd.pipelineId) || null : null;
          const rLayoutMeta = rPipeMeta && rPipeMeta.layoutId ? handler.pipelineLayoutMeta.get(rPipeMeta.layoutId) || null : null;
          applyExplicitLayoutToTrack(r, rLayoutMeta, rPipeMeta && rPipeMeta.expectsGroup0);
        }
        r.g0Bound = false; emitOne(cmd, i); continue;
      }
      if (cType === 'setComputePipeline') {
        if (activePassMode === 'render') { hasIndexBufferInPass = false; hasPrePassIndexBuffer = false; inExplicitRenderPass = false; activePassIsSwapchain = true; }
        resetTrack(r, activePassMode === 'render');
        activePassMode = 'compute'; c.overLimit = false; c.hadExplicitPipe = true; c.pipeId = cmd.pipelineId;
        c.pending = handler.isAsyncPipelinePending(cmd.pipelineId, true);
        if (c.pending && pipelineWait && hasSubsequentDispatchInPass(cmds, i + 1, cmdCount)) {
          waitOpts.processor = proc; waitOpts.rsExt = handler; waitOpts.isSwapchain = false;
          if (pipelineWait.tryResolveInPreflight('compute', cmd.pipelineId, waitOpts)) {
            c.pending = handler.isAsyncPipelinePending(cmd.pipelineId, true);
          }
        }
        if (c.pending) { c.pipeValid = false; clearTrackPipeline(c); continue; }
        c.pipeValid = Boolean(proc.computePipelines && proc.computePipelines.has(cmd.pipelineId));
        if (!c.pipeValid) {
          clearTrackPipeline(c);
          handler._recordTelemetryWarningOnce(`missing-compute-pipeline:${cmd.pipelineId}`, `compute pipeline ${cmd.pipelineId} unavailable; subsequent dispatches will be skipped`);
          continue;
        }
        const cMeta = handler.computePipelineMeta.get(cmd.pipelineId) || null;
        c.autoLayout = cMeta && cMeta.autoLayoutRemap ? cMeta : null;
        if (c.autoLayout) { c.hasKnownLayout = true; c.reqMask = 0; c.expectedBgls = null; }
        else {
          const cLayoutMeta = cMeta && cMeta.layoutId ? handler.pipelineLayoutMeta.get(cMeta.layoutId) || null : null;
          applyExplicitLayoutToTrack(c, cLayoutMeta, false);
        }
        c.g0Bound = false; emitOne(cmd, i); continue;
      }

      const isSetBgV1 = cType === 'setBindGroup';
      if (isSetBgV1) handler._flushHasV1BindGroup = true;
      if (isSetBgV1 || Boolean(cmd._rsSetBindGroup || passOpKind === 'setBindGroup2')) {
        const bg = extractBgFields(handler, cmd, isSetBgV1, SetBindGroup2Command, EMPTY_DYNAMIC_OFFSETS, normalizeDynamicOffsets, bgScratch);
        const gIdx = bg.gIdx, bgId = bg.bgId, bgDesc = bg.bgDesc, dynOff = bg.dynOff;
        const bgBit = gIdx >= 0 && gIdx < 31 ? 1 << gIdx : 0;
        const bgLayoutId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
        if (bgBit !== 0) {
          if (activePassMode === 'compute') applyTrackBindGroup(c, gIdx, bgBit, bgLayoutId);
          else if (activePassMode === 'render') applyTrackBindGroup(r, gIdx, bgBit, bgLayoutId);
          else if (isSetBgV1) {
            c.boundMask |= bgBit; c.invalidMask &= ~bgBit; c.failedMask &= ~bgBit;
            r.boundMask |= bgBit; r.invalidMask &= ~bgBit; r.failedMask &= ~bgBit;
            if (gIdx >= 0 && gIdx < 8) { c.bglIds[gIdx] = bgLayoutId; r.bglIds[gIdx] = bgLayoutId; }
          }
        }
        if (activePassMode === 'compute' && c.pipeValid && c.autoLayout && gIdx === RT_ARENA_GROUP_INDEX && bgDesc && bgDesc.hasRtArenaBindings) {
          handler._recordTelemetryWarningOnce(`skip-rt-group3-auto:${c.pipeId || 0}`, `skipped explicit RT arena group 3 bind on layout:'auto' compute pipeline ${c.pipeId || 0}`);
          continue;
        }
        if (gIdx === 0) {
          if (activePassMode !== 'render') { lastComputeG0.bindGroupId = bgId; lastComputeG0.bindGroupDesc = bgDesc; lastComputeG0.dynamicOffsets = dynOff; c.hasLastG0 = true; }
          if (activePassMode !== 'compute') { lastRenderG0.bindGroupId = bgId; lastRenderG0.bindGroupDesc = bgDesc; lastRenderG0.dynamicOffsets = dynOff; r.hasLastG0 = true; }
          if (activePassMode === 'compute' && c.pipeValid && c.autoLayout) {
            const res = remapAutoGroup0(handler, proc, true, c, bgId, bgDesc, dynOff);
            if (res.status === 'ok') { c.overLimit = false; emitOne(handler._acquireRemappedSetBindGroupCommand(res.bindGroup, bgId), i); continue; }
            if (res.status === 'over_limit') { c.overLimit = true; markTrackSlotInvalid(c, 0, 1, false); continue; }
            if (res.status === 'empty') { c.overLimit = false; continue; }
          } else if (activePassMode === 'render' && r.autoLayout) {
            const res = remapAutoGroup0(handler, proc, false, r, bgId, bgDesc, dynOff);
            if (res.status === 'ok') { r.overLimit = false; emitOne(handler._acquireRemappedSetBindGroupCommand(res.bindGroup, bgId), i); continue; }
            if (res.status === 'over_limit') { r.overLimit = true; markTrackSlotInvalid(r, 0, 1, false); continue; }
            if (res.status === 'empty') { r.overLimit = false; emitOne(handler._acquireNoopRenderGroup0Command(bgId), i); continue; }
          }
        }
        if (bg.isSbg2 && !cmd.bindGroup) {
          if (bgBit !== 0) {
            if (activePassMode === 'compute') markTrackSlotInvalid(c, gIdx, bgBit, false);
            else if (activePassMode === 'render') markTrackSlotInvalid(r, gIdx, bgBit, false);
          }
          continue;
        }
        emitOne(cmd, i); continue;
      }

      if (cType === 'draw' || cType === 'drawIndexed' || cType === 'drawIndirect' || cType === 'drawIndexedIndirect') {
        resetTrack(c, activePassMode === 'compute'); activePassMode = 'render';
        if (r.pending) {
          handler.telemetry.pendingAsyncPipelineSkips += 1;
          if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
          if (visualProbeEnabled) emitOne({ type: 'visualProbePendingSkip', pipelineId: r.pipeId }, i);
          continue;
        }
        if (cType === 'drawIndexed' && !hasIndexBufferInPass && (handler._everSawSetIndexBuffer || deviceHasStrictValidation)) {
          handler.telemetry.skippedUnboundPassOps += 1; if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
          handler._recordTelemetryWarningOnce(`skip-draw:drawIndexed:no-index-buffer:${r.pipeId || 0}`, `skipped drawIndexed on pipeline ${r.pipeId || 0}: no valid index buffer bound in pass`); continue;
        }
        if (cType === 'drawIndirect' || cType === 'drawIndexedIndirect') {
          if (!checkIndirectCached(proc, handler, cType, cmd, preflightGen, indCache, validateIndirectCommand)) {
            if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain); continue;
          }
          if (cType === 'drawIndexedIndirect' && !hasIndexBufferInPass) {
            handler.telemetry.skippedInvalidIndirectOps += 1; if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            handler._recordTelemetryWarningOnce(`skip-indirect:drawIndexedIndirect:no-index-buffer:${r.pipeId || 0}`, `skipped drawIndexedIndirect on pipeline ${r.pipeId || 0}: no valid index buffer bound in pass`); continue;
          }
        }
        let injectedRenderCmd = null;
        if (r.autoLayout && r.overLimit) { handler.telemetry.skippedUnboundPassOps += 1; if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain); continue; }
        if (r.autoLayout && !r.g0Bound) {
          const srcBgId = r.hasLastG0 ? lastRenderG0.bindGroupId : 0;
          const res = remapAutoGroup0(handler, proc, false, r, srcBgId, r.hasLastG0 ? lastRenderG0.bindGroupDesc : null, r.hasLastG0 ? lastRenderG0.dynamicOffsets : EMPTY_DYNAMIC_OFFSETS);
          if (res.status === 'ok') { r.overLimit = false; injectedRenderCmd = handler._acquireRemappedSetBindGroupCommand(res.bindGroup, srcBgId); }
          else if (res.status === 'over_limit') { r.overLimit = true; handler.telemetry.skippedUnboundPassOps += 1; if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain); continue; }
          else if (res.status === 'empty') { r.overLimit = false; injectedRenderCmd = handler._acquireNoopRenderGroup0Command(srcBgId); }
        } else if (!r.autoLayout) {
          const badMask = computeBadGroupMask(r, false);
          if (badMask !== 0) {
            handler.telemetry.skippedUnboundPassOps += 1; if (presentPolicy) presentPolicy.noteSkippedDrawInPass(activePassIsSwapchain);
            handler._recordTelemetryWarningOnce(`skip-draw-unbound:${r.pipeId || 0}:${badMask}`, `skipped render draw on pipeline ${r.pipeId || 0}: required bind group mask 0x${badMask.toString(16)} failed to create, is mismatched, or is unbound`); continue;
          }
        }
        noteSampleTypeHint(sampleTypeHintsMod, handler, false, r, lastRenderG0);
        if (injectedRenderCmd !== null) emitPair(injectedRenderCmd, cmd, i); else emitOne(cmd, i);
        continue;
      }

      if (cType === 'dispatchCompute' || cType === 'dispatchIndirect') {
        if (c.pending) { handler.telemetry.pendingAsyncPipelineSkips += 1; continue; }
        if (c.hadExplicitPipe && !c.pipeValid) {
          handler.telemetry.skippedComputeDispatchCount += 1;
          handler._recordTelemetryWarningOnce(`skip-dispatch-no-pipeline:${c.pipeId}`, `skipped compute dispatch: compute pipeline ${c.pipeId} is unavailable`); continue;
        }
        if (cType === 'dispatchIndirect') {
          if (!checkIndirectCached(proc, handler, 'dispatchIndirect', cmd, preflightGen, indCache, validateIndirectCommand)) { handler.telemetry.skippedComputeDispatchCount += 1; continue; }
        } else {
          const rawX = cmd.workgroupX, rawY = cmd.workgroupY, rawZ = cmd.workgroupZ;
          const check = validateComputeDispatch(rawX, rawY, rawZ, handler.device, handler._scratch.computeDispatch);
          if (check.skip) {
            handler.telemetry.skippedComputeDispatchCount += 1;
            handler._recordTelemetryWarningOnce(`skip-dispatch-zero:${rawX}x${rawY}x${rawZ}`, `skipped compute dispatch with zero or invalid workgroups (${rawX}x${rawY}x${rawZ})`); continue;
          }
          if (check.clamped) {
            cmd.workgroupX = check.x; cmd.workgroupY = check.y; cmd.workgroupZ = check.z; handler.telemetry.clampedComputeDispatchCount += 1;
            handler._recordTelemetryWarningOnce(`clamp-dispatch:${rawX}x${rawY}x${rawZ}:${check.maxWorkgroupsPerDimension}`, `clamped compute dispatch from ${rawX}x${rawY}x${rawZ} to ${check.x}x${check.y}x${check.z} (limit=${check.maxWorkgroupsPerDimension})`);
          }
        }
        let injectedComputeCmd = null;
        if (c.autoLayout && c.overLimit) { handler.telemetry.skippedUnboundPassOps += 1; handler.telemetry.skippedComputeDispatchCount += 1; continue; }
        if (c.autoLayout && !c.g0Bound) {
          const srcBgId = c.hasLastG0 ? lastComputeG0.bindGroupId : 0;
          const res = remapAutoGroup0(handler, proc, true, c, srcBgId, c.hasLastG0 ? lastComputeG0.bindGroupDesc : null, c.hasLastG0 ? lastComputeG0.dynamicOffsets : EMPTY_DYNAMIC_OFFSETS);
          if (res.status === 'ok') { c.overLimit = false; injectedComputeCmd = handler._acquireRemappedSetBindGroupCommand(res.bindGroup, srcBgId); }
          else if (res.status === 'over_limit') { c.overLimit = true; handler.telemetry.skippedUnboundPassOps += 1; handler.telemetry.skippedComputeDispatchCount += 1; continue; }
        } else if (!c.autoLayout) {
          const badMask = computeBadGroupMask(c, true);
          if (badMask !== 0) {
            handler.telemetry.skippedUnboundPassOps += 1; handler.telemetry.skippedComputeDispatchCount += 1;
            handler._recordTelemetryWarningOnce(`skip-dispatch-unbound:${c.pipeId || 0}:${badMask}`, `skipped compute dispatch on pipeline ${c.pipeId || 0}: required bind group mask 0x${badMask.toString(16)} is unbound or mismatched`); continue;
          }
        }
        handler.telemetry.computeDispatchCount += 1;
        if (proc._diagnosticsTracker && c.pipeId) proc._diagnosticsTracker.recordComputeDispatch(c.pipeId, false);
        noteSampleTypeHint(sampleTypeHintsMod, handler, true, c, lastComputeG0);
        if (injectedComputeCmd !== null) emitPair(injectedComputeCmd, cmd, i); else emitOne(cmd, i);
        continue;
      }
      emitOne(cmd, i);
    }

    if (scratchOut !== null) {
      const outLen = scratchOut.length; cmds.length = outLen;
      for (let k = 0; k < outLen; k += 1) { cmds[k] = scratchOut[k]; scratchOut[k] = undefined; }
      scratchOut.length = 0;
    } else if (writeIdx !== cmdCount) cmds.length = writeIdx;
    lastRenderG0.bindGroupId = 0; lastRenderG0.bindGroupDesc = null; lastRenderG0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    lastComputeG0.bindGroupId = 0; lastComputeG0.bindGroupDesc = null; lastComputeG0.dynamicOffsets = EMPTY_DYNAMIC_OFFSETS;
    handler._scratchRemapResult.status = 'empty'; handler._scratchRemapResult.bindGroup = null;
    indCache.bufId = -1; indCache.buf = null; indCache.meta = null; bgScratch.bgDesc = null; bgScratch.dynOff = null;
    waitOpts.processor = null; waitOpts.rsExt = null; waitOpts.isSwapchain = false;
    resetFramePreflight(proc, pf);
    return false;
  }

  const api = {
    PREFLIGHT_FLAG_NONE, PREFLIGHT_FLAG_AUTO_LAYOUT, PREFLIGHT_FLAG_PENDING_PIPELINE,
    PREFLIGHT_FLAG_INDIRECT, PREFLIGHT_FLAG_UNVALIDATED_DISPATCH, PREFLIGHT_FLAG_BIND_GROUP_CHECK,
    PREFLIGHT_FLAG_INDEX_BUFFER_CHECK, PREFLIGHT_FLAG_RESOURCE_MUTATED, PREFLIGHT_FLAG_UNTRACKED,
    createFramePreflightState, resetFramePreflight, markFramePreflightDirty,
    noteBenignCommands, notePassBoundary, noteSetIndexBuffer, noteSetPipeline,
    noteSetComputePipeline, noteSetBindGroupV1, noteSetBindGroup2,
    noteRenderDraw, noteComputeDispatch, noteIndirectCommand, preparePassCommandsForFlush,
  };

  if (root && typeof root === 'object') root.PlayGta6WgpuPassFlushPreflight = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
