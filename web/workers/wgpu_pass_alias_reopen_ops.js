'use strict';

// Compute/render resource alias resolution, indirect-buffer alias workarounds,
// submit-chunk & compute pass splitting, cross-draw conflict detection, and
// active render-pass reopen/end extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassAliasReopenOps) and Node.js CommonJS (module.exports).

(function (root) {
  const DEFAULT_SUBMIT_CHUNK_CLOCK_STRIDE = 8;

  let cachedPreflightMod = null;
  function resolvePassAliasPreflight() {
    if (cachedPreflightMod !== null) return cachedPreflightMod;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) {
      return (cachedPreflightMod = globalThis.PlayGta6WgpuPassAliasPreflight);
    }
    if (root && root.PlayGta6WgpuPassAliasPreflight) {
      return (cachedPreflightMod = root.PlayGta6WgpuPassAliasPreflight);
    }
    if (typeof importScripts === 'function') {
      try { importScripts('./wgpu_pass_alias_preflight.js'); } catch (_) {}
      const loaded = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) || (root && root.PlayGta6WgpuPassAliasPreflight) || null;
      if (loaded) return (cachedPreflightMod = loaded);
    }
    if (typeof require === 'function') {
      try { const m = require('./wgpu_pass_alias_preflight.js'); if (m) return (cachedPreflightMod = m); } catch (_) {}
    }
    return null;
  }

  function installWgpuPassAliasReopenOps(TargetProto, deps) {
    const {
      BUFFER_USAGE_COPY_DST,
      BUFFER_USAGE_COPY_SRC,
      BUFFER_USAGE_INDIRECT,
      DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS,
      DEFAULT_PENDING_UPLOAD_SPLIT_OPS,
      DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES,
      DEFAULT_SUBMIT_CHUNK_MAX_DRAWS,
      DEFAULT_SUBMIT_CHUNK_MAX_PASSES,
      INDIRECT_DISPATCH_BYTES,
      SKIP_TELEMETRY_SANITIZE_OPTS,
      canResolverHandleAliasOnEncoder,
      clearActiveRenderPassAttachments,
      clearDeferredRenderBindGroups,
      clearRenderPassReloadScratch,
      clearRenderPassUsageTracking,
      cloneRenderPassReloadDesc,
      detectPotentialPassAliasMask,
      extractEntryBufferObj,
      extractEntryTextureId,
      extractEntryTextureObj,
      getRemappedBgForSlot,
      hasRenderAttachmentTextureConflictSafe,
      isEntryReadBuf,
      isEntryReadTex,
      isEntryWritableBuf,
      isEntryWritableTex,
      populateActiveAliasGroupDescs,
      shouldFlushSubmitChunkAtPassBoundary,
      resolveAdaptiveMaxDispatchesPerComputePass,
      submitSingleCommandBuffer,
      invalidateDrawWatermarks,
      notePassOpened,
      clearCachedPassTargetSize,
      cacheActivePassTargetSize,
    } = deps;

    TargetProto._captureUnfixableTexCounts = function _captureUnfixableTexCounts(resolver) {
      const buf = this._scratchUnfixableBefore;
      const st = resolver && (resolver._stats || (typeof resolver.getStats === 'function' ? resolver.getStats() : null));
      if (!st) {
        buf[0] = 0;
        buf[1] = 0;
        buf[2] = 0;
        buf[3] = 0;
        buf[4] = 0;
        return false;
      }
      buf[0] = st.unfixableTexWriters || 0;
      buf[1] = st.unfixableTexCopySrc || 0;
      buf[2] = st.unfixableTexMs || 0;
      buf[3] = st.unfixableTexDepth || 0;
      buf[4] = st.unfixableTexCompressed || 0;
      return true;
    };

    TargetProto._warnUnfixableTexAliases = function _warnUnfixableTexAliases(processor, resolver, hadTexAlias, aliasRes, hadBefore) {
      if (!processor || typeof processor._logDiagnostic !== 'function' || !resolver) return;
      const st = resolver._stats || (typeof resolver.getStats === 'function' ? resolver.getStats() : null);
      const before = this._scratchUnfixableBefore;
      let newReasonsMask = 0;
      if (hadBefore && st) {
        if ((st.unfixableTexWriters || 0) > before[0]) newReasonsMask |= 1;
        if ((st.unfixableTexCopySrc || 0) > before[1]) newReasonsMask |= 2;
        if ((st.unfixableTexMs || 0) > before[2]) newReasonsMask |= 4;
        if ((st.unfixableTexDepth || 0) > before[3]) newReasonsMask |= 8;
        if ((st.unfixableTexCompressed || 0) > before[4]) newReasonsMask |= 16;
      }
      if (newReasonsMask === 0 && hadTexAlias && !aliasRes) {
        newReasonsMask |= 32;
      }
      const unwarned = newReasonsMask & ~this._warnedUnfixableTexMask;
      if (unwarned === 0) return;
      this._warnedUnfixableTexMask = (this._warnedUnfixableTexMask | unwarned) >>> 0;
      const reasons = [];
      if ((unwarned & 1) !== 0) reasons.push('unfixableTexWriters');
      if ((unwarned & 2) !== 0) reasons.push('unfixableTexCopySrc');
      if ((unwarned & 4) !== 0) reasons.push('unfixableTexMs');
      if ((unwarned & 8) !== 0) reasons.push('unfixableTexDepth');
      if ((unwarned & 16) !== 0) reasons.push('unfixableTexCompressed');
      if ((unwarned & 32) !== 0) reasons.push('nullAliasResult');
      let statsSummary = '';
      if (typeof resolver.getStats === 'function') {
        try {
          const full = resolver.getStats();
          if (full && typeof full === 'object') {
            statsSummary = ` stats={writers:${full.unfixableTexWriters || 0},copySrc:${full.unfixableTexCopySrc || 0},ms:${full.unfixableTexMs || 0},depth:${full.unfixableTexDepth || 0},compressed:${full.unfixableTexCompressed || 0},texCopies:${full.texCopies || 0},remapped:${full.remappedBindGroups || 0}}`;
          }
        } catch (_) {
          statsSummary = '';
        }
      }
      processor._logDiagnostic(
        'warn',
        `[wgpu_pass_dispatch] PassAliasResolver could not fix render-pass texture alias (${reasons.join(',')})${statsSummary}`
      );
    };

    TargetProto._flushDeferredRenderBindGroups = function _flushDeferredRenderBindGroups(processor, pass, rsExt) {
      const ps = processor._presentState;
      if (!ps || !pass || !ps.deferredRenderBindGroupsMask) return;
      const mask = ps.deferredRenderBindGroupsMask;
      const groupCount = this._activeRenderLayoutGroupCount(processor, ps);
      const flushMask = groupCount < 4 ? (mask & ((1 << groupCount) - 1)) >>> 0 : mask;
      if (flushMask === 0) return;
      const keepMask = (mask & ~flushMask) >>> 0;
      const fromV2Mask = ps.deferredRenderBindGroupFromV2Mask || 0;
      const remappedMask = ps.deferredRenderBindGroupIsRemappedMask || 0;
      ps.deferredRenderBindGroupsMask = keepMask;
      ps.deferredRenderBindGroupFromV2Mask = (fromV2Mask & keepMask) >>> 0;
      ps.deferredRenderBindGroupIsRemappedMask = (remappedMask & keepMask) >>> 0;
      const pendingRemapped = ps.pendingAliasRemappedBindGroups || null;
      const pendingRemappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      if (pendingRemapped) {
        ps.pendingAliasRemappedBindGroups = null;
        ps.pendingAliasRemappedDynamicOffsets = null;
      }
      const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
      const trackTwins = Boolean(twins && typeof twins.markTextureWritten === 'function');
      for (let g = 0; g < groupCount; g += 1) {
        const bit = 1 << g;
        if ((flushMask & bit) === 0) continue;
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const aliasBg = pendingRemapped ? getRemappedBgForSlot(pendingRemapped, g) : null;
        const bg = aliasBg || origBg;
        if (!bg) continue;
        const isAutoRemapped = Boolean(
          (remappedMask & bit) !== 0 || (origBg && (origBg._aliasDesc || origBg._remappedForPipeline))
        );
        let dyn = isAutoRemapped
          ? null
          : (pendingRemappedDyn ? getRemappedBgForSlot(pendingRemappedDyn, g) : null) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        if (!isAutoRemapped && dyn && dyn.length > 0 && gDesc && gDesc.dynamicSlotMeta) {
          dyn = this._sanitizeDynamicOffsetsForGroup(
            processor,
            rsExt,
            gId,
            gDesc,
            dyn,
            SKIP_TELEMETRY_SANITIZE_OPTS
          );
        }
        const isFromV2 = (fromV2Mask & bit) !== 0;
        if (isFromV2 && rsExt) {
          const allowElide = Boolean(
            rsExt.elideRedundantState &&
              !rsExt._flushHasV1BindGroup &&
              (!isAutoRemapped || rsExt.elideRemappedBindGroups)
          );
          if (
            allowElide &&
            typeof rsExt._isPassBindGroupRedundant === 'function' &&
            rsExt._isPassBindGroupRedundant(pass, g, bg, dyn, 'render') &&
            this._activePassBindGroupMatches(processor, g, bg, dyn)
          ) {
            rsExt.telemetry.elidedBindGroupSets += 1;
            continue;
          }
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          if (aliasBg) {
            ps.passHasAppliedAliasRemap = true;
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, 'render');
          }
          if (trackTwins) {
            const writableTexIds = gDesc && gDesc.writableStorageTexIds;
            if (writableTexIds) {
              for (let ti = 0; ti < writableTexIds.length; ti += 1) {
                twins.markTextureWritten(writableTexIds[ti]);
              }
            }
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
    };

    // Number of bind groups a dispatch of the active compute pipeline uses (#2419). A dispatch's
    // usage scope holds only the groups in its pipeline layout (WebGPU dispatch validation; Dawn
    // AddDispatchSyncScope), so groups left bound past the layout by an earlier pipeline (a
    // consumer's group-3 ro_pack / st_spill slice while the runtime's single-group slab copy or
    // scatter runs) cannot conflict. 4 (all) when the layout is unknown or auto.
    TargetProto._activeComputeLayoutGroupCount = function _activeComputeLayoutGroupCount(processor, ps, pipelineIdOverride = null) {
      const pf = resolvePassAliasPreflight();
      return pf && typeof pf.activeComputeLayoutGroupCount === 'function' ? pf.activeComputeLayoutGroupCount(processor, ps, pipelineIdOverride) : 4;
    };

    TargetProto._resolveAliasesBeforeComputeDispatch = function _resolveAliasesBeforeComputeDispatch(processor) {
      const ps = processor._presentState;
      const groupCount = ps ? this._activeComputeLayoutGroupCount(processor, ps) : 4;
      const twinLazy = processor._twinLazyRefresh;
      if (twinLazy && ps && ps.encoder && ps.activePass && ps.activePassKind === 'compute') {
        if (twinLazy.needsReadRefresh(ps, populateActiveAliasGroupDescs(ps), groupCount)) {
          const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
          if (this._reopenComputePassAround(processor, rsExt, twinLazy.betweenFn)) twinLazy.stats.readSplits += 1;
          else twinLazy.noteUnserved();
        }
      }
      const resolver = processor._passAliasResolver;
      if (!ps || !ps.encoder || !resolver || typeof resolver.resolvePassAliases !== 'function') {
        return ps ? ps.activePass : null;
      }
      // A check at this bind-group state covers this dispatch if it looked at least at its groups.
      if (
        ps.aliasResolvedGen === ps.bindGroupStateGen &&
        (typeof ps.aliasResolvedGroups !== 'number' || ps.aliasResolvedGroups >= groupCount)
      ) {
        return ps.activePass;
      }
      const descs = populateActiveAliasGroupDescs(ps, groupCount);
      const aliasMask = detectPotentialPassAliasMask(descs);
      const pf = aliasMask !== 0 ? resolvePassAliasPreflight() : null;
      if (
        aliasMask === 0 ||
        !canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask) ||
        (pf && typeof pf.hasActualComputeAliasConflict === 'function' && !pf.hasActualComputeAliasConflict(descs, ps.activeGroupDynamicOffsets, groupCount))
      ) {
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        ps.aliasResolvedGroups = groupCount;
        return ps.activePass;
      }
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      if (ps.activePass) {
        try {
          ps.activePass.end();
        } catch (err) {
          processor._recordOpValidationError('EndComputePass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      if (!ps.encoder) {
        processor._resetActivePassState();
        return null;
      }
      let aliasRes = null;
      try {
        aliasRes = resolver.resolvePassAliases(ps.encoder, descs, ps.activeGroupDynamicOffsets);
        this._passAliasResolutions += 1;
      } catch (err) {
        processor._recordOpValidationError('PassAliasResolve', err);
      }
      ps.aliasResolvedGen = ps.bindGroupStateGen;
      ps.aliasResolvedGroups = groupCount;
      if (aliasRes && aliasRes.postPassMerges) {
        ps.pendingPostPassMerges = aliasRes.postPassMerges;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        ps.activePass = null;
        ps.activePassKind = null;
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      if (notePassOpened) notePassOpened(ps);
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      const remapped = aliasRes && aliasRes.remappedBindGroups ? aliasRes.remappedBindGroups : null;
      const remappedDyn = aliasRes && aliasRes.remappedDynamicOffsets ? aliasRes.remappedDynamicOffsets : null;
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, remapped, remappedDyn, savedPipeId);
      return newPass;
    };

    TargetProto._acquireIndirectArgsScratchBuffer = function _acquireIndirectArgsScratchBuffer(processor) {
      const device = processor && processor.device;
      if (!device || typeof device.createBuffer !== 'function') return null;
      if (
        this._indirectArgsScratchBuffer &&
        this._indirectArgsScratchDevice === device &&
        this._indirectArgsScratchBuffer.destroyed !== true
      ) {
        return this._indirectArgsScratchBuffer;
      }
      if (this._indirectArgsScratchBuffer) {
        try {
          if (typeof this._indirectArgsScratchBuffer.destroy === 'function') {
            this._indirectArgsScratchBuffer.destroy();
          }
        } catch (_) {
          // Ignore stale buffer destroy errors.
        }
        this._indirectArgsScratchBuffer = null;
        this._indirectArgsScratchDevice = null;
      }
      try {
        const buf = device.createBuffer({
          label: 'playgta6-indirect-alias-scratch',
          size: 32,
          usage: BUFFER_USAGE_INDIRECT | BUFFER_USAGE_COPY_DST,
        });
        this._indirectArgsScratchBuffer = buf;
        this._indirectArgsScratchDevice = device;
        return buf;
      } catch (_) {
        return null;
      }
    };

    // Dynamic offsets the pass applied to the groups a split / reopen rebinds (#2419). An alias-remapped
    // group (a dynamic uniform copied to a small scratch buffer) was bound with that slot's offset
    // zeroed; rebinding it with ps.activeGroupDynamicOffsets would apply the guest's ring offset to
    // the scratch buffer (validation error, whole command buffer dropped). Fills only slots holding a
    // group other than the guest's own, before _resetActivePassState clears the record; null if none.
    TargetProto._snapshotSubstituteDynamicOffsets = function _snapshotSubstituteDynamicOffsets(processor, savedBgs, out) {
      const ps = processor._presentState;
      const aps = processor._activePassState;
      const dyns = aps && Array.isArray(aps.bindGroupDynamicOffsets) ? aps.bindGroupDynamicOffsets : null;
      let any = false;
      for (let g = 0; g < 4; g += 1) {
        out[g] = null;
        const bg = savedBgs[g];
        const d = dyns ? dyns[g] : null;
        if (!bg || !d || !(d.count > 0)) continue;
        if (ps && ps.activeGroupBindGroups && ps.activeGroupBindGroups[g] === bg) continue;
        out[g] = d.values.slice(0, d.count);
        any = true;
      }
      return any ? out : null;
    };

    // Ends the active compute pass, runs `between(encoder)` outside any pass (false aborts), and opens
    // a new compute pass with the same pipeline and bind groups. Returns the new pass, or null.
    TargetProto._reopenComputePassAround = function _reopenComputePassAround(processor, rsExt, between) {
      const ps = processor._presentState;
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      const activePassBgs =
        processor._activePassState && Array.isArray(processor._activePassState.bindGroups)
          ? processor._activePassState.bindGroups
          : null;
      const savedBgs = this._scratchSavedIndirectBgs || (this._scratchSavedIndirectBgs = [null, null, null, null]);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = activePassBgs ? activePassBgs[g] : null;
      }
      const savedDyn = this._snapshotSubstituteDynamicOffsets(
        processor,
        savedBgs,
        this._scratchSavedIndirectDyn || (this._scratchSavedIndirectDyn = [null, null, null, null])
      );
      if (ps.activePass) {
        try {
          ps.activePass.end();
        } catch (err) {
          processor._recordOpValidationError('EndComputePass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      if (!ps.encoder || !between(ps.encoder) || !ps.encoder) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = null;
        return null;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        ps.activePass = null;
        ps.activePassKind = null;
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      if (notePassOpened) notePassOpened(ps);
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, savedBgs, savedDyn, savedPipeId);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = null;
        if (savedDyn) savedDyn[g] = null;
      }
      return newPass;
    };

    // GPU breadcrumbs (#2419): reads back an indirect dispatch's arguments. The copy goes in its own
    // submit ahead of the dispatch, so a dispatch that hangs the GPU still reports what it read.
    TargetProto._captureIndirectArgsForBreadcrumbs = function _captureIndirectArgsForBreadcrumbs(processor, indirectBuf, indirectOffset, rsExt) {
      const bc = processor._gpuBreadcrumbs;
      const ps = processor._presentState;
      if (!bc || !ps || !ps.encoder || !ps.activePass || ps.activePassKind !== 'compute' || !bc.canCaptureIndirectArgs(indirectBuf)) {
        return null;
      }
      // The pass is reopened either way: the caller's pass has ended.
      return this._reopenComputePassAround(processor, rsExt, (encoder) => {
        if (bc.captureIndirectArgs(encoder, indirectBuf, indirectOffset)) {
          this._maybeFlushSubmitChunkAtPassBoundary(processor, true);
        }
        return true;
      });
    };

    // Resolves WebGPU `usage (Indirect|Storage(read-write))` validation conflicts when a compute
    // dispatchWorkgroupsIndirect reads args from a buffer that is simultaneously bound as writable
    // storage in one of the dispatch's active bind groups (0..3) (#2419, Chrome Iter 33).
    TargetProto._resolveIndirectBufferAliasForComputeDispatch = function _resolveIndirectBufferAliasForComputeDispatch(processor, indirectBuf, indirectOffset, rsExt) {
      const ps = processor && processor._presentState;
      if (
        !ps ||
        !ps.encoder ||
        !indirectBuf ||
        typeof ps.encoder.copyBufferToBuffer !== 'function'
      ) {
        return null;
      }
      const groupCount = this._activeComputeLayoutGroupCount(processor, ps);
      const descs = populateActiveAliasGroupDescs(ps, groupCount);
      let hasConflict = false;
      for (let g = 0, limit = descs ? Math.min(descs.length, groupCount) : 0; g < limit; g += 1) {
        const desc = descs[g];
        if (!desc) continue;
        const list = Array.isArray(desc.entries)
          ? desc.entries
          : Array.isArray(desc.resources)
            ? desc.resources
            : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const r = list[i];
          if (!r || r.entryUsedDummy === true || r.isDummy === true) continue;
          if (!isEntryWritableBuf(r)) continue;
          if (extractEntryBufferObj(r) === indirectBuf) {
            hasConflict = true;
            break;
          }
        }
        if (hasConflict) break;
      }
      if (!hasConflict) {
        return null;
      }
      if (
        typeof indirectBuf.usage === 'number' &&
        indirectBuf.usage !== 0 &&
        (indirectBuf.usage & BUFFER_USAGE_COPY_SRC) === 0
      ) {
        return null;
      }
      if (
        !Number.isFinite(indirectOffset) ||
        indirectOffset < 0 ||
        (indirectOffset & 3) !== 0 ||
        (typeof indirectBuf.size === 'number' &&
          indirectOffset + INDIRECT_DISPATCH_BYTES > indirectBuf.size)
      ) {
        return null;
      }
      const scratchBuf = this._acquireIndirectArgsScratchBuffer(processor);
      if (!scratchBuf) {
        return null;
      }
      const newPass = this._reopenComputePassAround(processor, rsExt, (encoder) => {
        try {
          encoder.copyBufferToBuffer(indirectBuf, indirectOffset, scratchBuf, 0, INDIRECT_DISPATCH_BYTES);
        } catch (err) {
          processor._recordOpValidationError('CopyIndirectArgs', err);
          return false;
        }
        return true;
      });
      if (!newPass) {
        return null;
      }
      const out = this._scratchIndirectAliasResult || (this._scratchIndirectAliasResult = { pass: null, buffer: null, offset: 0 });
      out.pass = newPass;
      out.buffer = scratchBuf;
      out.offset = 0;
      return out;
    };

    // Flush the open GPUCommandEncoder as a bounded mid-frame queue.submit() chunk at a clean
    // pass boundary (ps.activePass === null) to prevent Windows WDDM 2-second TDR hangs on
    // heavy 3D frames with thousands of passes/dispatches (100% lossless FIFO queue order).
    TargetProto._maybeFlushSubmitChunkAtPassBoundary = function _maybeFlushSubmitChunkAtPassBoundary(processor, force = false) {
      const ps = processor && processor._presentState;
      if (
        !ps ||
        ps.allowMidFrameSubmitSplit !== true ||
        !ps.encoder ||
        ps.activePass !== null ||
        processor._deviceLost === true ||
        processor._destroyed === true
      ) {
        return false;
      }
      const device = processor.device;
      if (
        !device ||
        typeof device.createCommandEncoder !== 'function' ||
        !device.queue ||
        typeof device.queue.submit !== 'function'
      ) {
        return false;
      }
      const clockStride =
        typeof processor._submitChunkClockCheckStride === 'number' &&
        processor._submitChunkClockCheckStride >= 1
          ? processor._submitChunkClockCheckStride | 0
          : DEFAULT_SUBMIT_CHUNK_CLOCK_STRIDE;
      const shouldFlush = shouldFlushSubmitChunkAtPassBoundary
        ? shouldFlushSubmitChunkAtPassBoundary(
            processor,
            ps,
            this._scratchSubmitChunkLimits,
            force,
            clockStride
          )
        : force ||
          ((typeof processor._submitChunkMaxPasses === 'number' ? processor._submitChunkMaxPasses : DEFAULT_SUBMIT_CHUNK_MAX_PASSES) > 0 &&
            (ps.chunkPassCount || 0) >= (typeof processor._submitChunkMaxPasses === 'number' ? processor._submitChunkMaxPasses : DEFAULT_SUBMIT_CHUNK_MAX_PASSES)) ||
          ((typeof processor._submitChunkMaxDispatches === 'number' ? processor._submitChunkMaxDispatches : DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES) > 0 &&
            (ps.chunkDispatchCount || 0) >= (typeof processor._submitChunkMaxDispatches === 'number' ? processor._submitChunkMaxDispatches : DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES)) ||
          ((typeof processor._submitChunkMaxDraws === 'number' ? processor._submitChunkMaxDraws : DEFAULT_SUBMIT_CHUNK_MAX_DRAWS) > 0 &&
            (ps.chunkDrawCount || 0) >= (typeof processor._submitChunkMaxDraws === 'number' ? processor._submitChunkMaxDraws : DEFAULT_SUBMIT_CHUNK_MAX_DRAWS));
      if (!shouldFlush) {
        return false;
      }

      // ?submitBatch=K (gpu_submit_batch.js): the chunk is held and submitted with the next ones.
      const batcher = processor._submitBatcher || null;
      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.flush === 'function'
      ) {
        if (batcher) batcher.writeAhead(() => processor.uniformRing.flush());
        else processor.uniformRing.flush();
      }
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }

      const finishedEncoder = ps.encoder;
      let chunkCb = null;
      try {
        chunkCb = finishedEncoder.finish();
      } catch (err) {
        processor._notePresentSubmitFailure(err);
      }
      let chunkSubmitted = false;
      if (chunkCb !== null) {
        try {
          if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('chunk');
          if (batcher) {
            const hasBlockingRb = typeof batcher.hasBlockingRecordedReadbacks === 'function' && batcher.hasBlockingRecordedReadbacks();
            batcher.defer(chunkCb, hasBlockingRb);
          } else if (submitSingleCommandBuffer) {
            submitSingleCommandBuffer(device.queue, chunkCb, this._scratchSubmitList, true);
            chunkSubmitted = true;
          } else {
            device.queue.submit([chunkCb]);
            chunkSubmitted = true;
          }
          this._midFrameSubmitChunks += 1;
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        }
      }
      if (
        chunkSubmitted &&
        Array.isArray(processor._recordedReadbacks) &&
        processor._recordedReadbacks.length > 0 &&
        typeof processor._startRecordedReadbacks === 'function'
      ) {
        processor._startRecordedReadbacks(true);
      }
      let nextEncoder = null;
      try {
        nextEncoder = device.createCommandEncoder();
      } catch (err) {
        processor._notePresentSubmitFailure(err);
      }
      ps.lastFinishedEncoder = finishedEncoder;
      ps.encoder = nextEncoder;
      if (processor._passControl) {
        processor._passControl.encoder = nextEncoder;
      }
      ps.chunkPassCount = 0;
      ps.chunkDispatchCount = 0;
      ps.chunkDrawCount = 0;
      ps.chunkStartMs = typeof processor._getNowMs === 'function' ? processor._getNowMs() : 0;
      return nextEncoder !== null;
    };

    // #2419: right after a blocking read-back's copy, cut the chunk so the copy goes out in a submit
    // that ends with it and its mapAsync starts now. Back-to-back read-backs share one cut; a
    // read-back that ends the replay is submitted by the final submit anyway.
    TargetProto._cutSubmitAfterBlockingReadback = function _cutSubmitAfterBlockingReadback(processor, cmd, nextCmd) {
      const ps = processor && processor._presentState;
      if (!ps || !cmd) return false;
      if (cmd.nonBlocking !== true) ps.blockingReadbackCutPending = true;
      if (nextCmd && nextCmd.type === 'readback') return false;
      const wanted = ps.blockingReadbackCutPending === true;
      ps.blockingReadbackCutPending = false;
      if (!wanted || !nextCmd || !this._maybeFlushSubmitChunkAtPassBoundary(processor, true)) return false;
      processor._earlyReadbackSubmits = (processor._earlyReadbackSubmits || 0) + 1;
      return true;
    };

    // Split overly long compute passes (> DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS dispatches) so
    // a mid-frame submit cut can fall inside a monolithic compute pass (parity with native #2627).
    TargetProto._noteComputeDispatchAndMaybeSplitPass = function _noteComputeDispatchAndMaybeSplitPass(processor, rsExt, nextCmd) {
      const ps = processor && processor._presentState;
      if (!ps) return false;
      ps.chunkDispatchCount = (ps.chunkDispatchCount || 0) + 1;
      ps.activeComputePassDispatches = (ps.activeComputePassDispatches || 0) + 1;
      if (
        ps.allowMidFrameSubmitSplit !== true ||
        !ps.activePass ||
        ps.activePassKind !== 'compute' ||
        !ps.encoder
      ) {
        return false;
      }
      const maxPerPass = resolveAdaptiveMaxDispatchesPerComputePass
        ? resolveAdaptiveMaxDispatchesPerComputePass(processor)
        : typeof processor._maxDispatchesPerComputePass === 'number'
          ? processor._maxDispatchesPerComputePass
          : DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS;
      if (maxPerPass <= 0 || ps.activeComputePassDispatches < maxPerPass) {
        return false;
      }
      const hasNextHint = arguments.length >= 3 || processor._hasNextReplayCmd === true;
      const pf = hasNextHint ? resolvePassAliasPreflight() : null;
      const skipReopen = Boolean(pf && typeof pf.shouldSkipPostSplitComputeReopen === 'function' && pf.shouldSkipPostSplitComputeReopen(arguments.length >= 3 ? nextCmd : processor._nextReplayCmd));
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      const activePassBgs =
        !skipReopen && processor._activePassState && Array.isArray(processor._activePassState.bindGroups)
          ? processor._activePassState.bindGroups
          : null;
      const savedBgs = this._scratchSavedChunkBgs;
      let savedDyn = null;
      if (!skipReopen) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = activePassBgs ? activePassBgs[g] : null;
        savedDyn = this._snapshotSubstituteDynamicOffsets(processor, savedBgs, this._scratchSavedChunkDyn || (this._scratchSavedChunkDyn = [null, null, null, null]));
      }
      try {
        ps.activePass.end();
      } catch (err) {
        processor._recordOpValidationError('EndComputePass', err);
      }
      ps.activePass = null;
      ps.activePassKind = null;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = false;
      ps.passHasAppliedAliasRemap = false;
      clearActiveRenderPassAttachments(ps);
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      clearDeferredRenderBindGroups(ps);
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      this._flushPendingPostPassMerges(processor);
      ps.activeComputePassDispatches = 0;
      ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
      this._maybeFlushSubmitChunkAtPassBoundary(processor);
      if (skipReopen || !ps.encoder) {
        if (!skipReopen) for (let g = 0; g < 4; g += 1) { savedBgs[g] = null; if (savedDyn) savedDyn[g] = null; }
        ps.verifiedComputePass = null;
        processor._resetActivePassState();
        if (skipReopen) { this._computePassChunkSplits += 1; return true; }
        return false;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = null;
        processor._resetActivePassState();
        return false;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      if (notePassOpened) notePassOpened(ps);
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, savedBgs, savedDyn, savedPipeId);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = null;
        if (savedDyn) savedDyn[g] = null;
      }
      this._computePassChunkSplits += 1;
      return true;
    };

    // Separate heavy pre-pass upload/detile bursts (pendingEncoder) from the frame's 3D render/
    // compute passes so the first queue.submit() never combines a >1s upload burst with 3D passes.
    TargetProto._maybeFlushHeavyPendingEncoderBeforePasses = function _maybeFlushHeavyPendingEncoderBeforePasses(processor, pendingEncoder, hadUploads, hadDetile, uploadOps) {
      if (
        !pendingEncoder ||
        !hadUploads ||
        !processor ||
        processor._deviceLost === true ||
        processor._destroyed === true ||
        !processor._passCommands ||
        processor._passCommands.length === 0
      ) {
        return pendingEncoder;
      }
      const splitOps =
        typeof processor._pendingUploadSplitOps === 'number'
          ? processor._pendingUploadSplitOps
          : DEFAULT_PENDING_UPLOAD_SPLIT_OPS;
      if (!hadDetile && !(splitOps > 0 && uploadOps >= splitOps)) {
        return pendingEncoder;
      }
      const device = processor.device;
      if (!device || !device.queue || typeof device.queue.submit !== 'function') {
        return pendingEncoder;
      }
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        !processor.stagingPool._deviceLost &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }
      try {
        const uploadCb = pendingEncoder.finish();
        if (uploadCb !== null) {
          if (submitSingleCommandBuffer) {
            submitSingleCommandBuffer(device.queue, uploadCb, this._scratchSubmitList, this._reusePassDescScratch);
          } else {
            device.queue.submit([uploadCb]);
          }
          this._midFrameSubmitChunks += 1;
        }
        return null;
      } catch (err) {
        processor._notePresentSubmitFailure(err);
        return null;
      }
    };

    const _crossDrawHelperBag = {
      extractEntryBufferObj,
      extractEntryTextureId,
      extractEntryTextureObj,
      isEntryReadBuf,
      isEntryReadTex,
      isEntryWritableBuf,
      isEntryWritableTex,
    };

    TargetProto._activeRenderLayoutGroupCount = function _activeRenderLayoutGroupCount(processor, ps) {
      const pf = resolvePassAliasPreflight();
      return pf ? pf.activeRenderLayoutGroupCount(processor, ps) : 4;
    };

    TargetProto._hasCrossDrawRenderPassConflict = function _hasCrossDrawRenderPassConflict(processor, descs, maxGroups) {
      const pf = resolvePassAliasPreflight();
      if (pf) {
        const ps = processor && processor._presentState;
        const limit =
          typeof maxGroups === 'number'
            ? maxGroups
            : ps && ps.activePassKind === 'render'
              ? pf.activeRenderLayoutGroupCount(processor, ps)
              : 4;
        return pf.hasCrossDrawRenderPassConflict(processor, descs, limit, _crossDrawHelperBag);
      }
      return false;
    };

    TargetProto._recordDrawPassResourceUsages = function _recordDrawPassResourceUsages(processor, descs, aliasApplied, maxGroups) {
      const pf = resolvePassAliasPreflight();
      if (pf) {
        const ps = processor && processor._presentState;
        const limit =
          typeof maxGroups === 'number'
            ? maxGroups
            : ps && ps.activePassKind === 'render'
              ? pf.activeRenderLayoutGroupCount(processor, ps)
              : 4;
        pf.recordDrawPassResourceUsages(processor, descs, aliasApplied, limit, _crossDrawHelperBag);
      }
    };

    TargetProto._reopenActiveRenderPass = function _reopenActiveRenderPass(processor, resolveAliases = false, aliasDescs = null, aliasGroupCount = 4, between = null) {
      const ps = processor._presentState;
      const out = this._scratchReopenResult;
      out.pass = null;
      out.aliasRes = null;
      if (!ps || !ps.encoder) {
        return out;
      }
      const canReopenExtension = Boolean(ps.activePassKind === 'render' && ps.activeRenderPassDesc);
      const isSwapchainPass = Boolean(
        ps.activePassKind === 'render' &&
          ps.activeRenderPassIsSwapchain === true &&
          !ps.activeRenderPassDesc &&
          ps.swapchainView
      );
      if (ps.activePass && !canReopenExtension && !isSwapchainPass) {
        out.pass = ps.activePass;
        return out;
      }

      const oldPass = ps.activePass;
      const savedPipe = ps.activePipeline;
      const savedPassState = processor._activePassState;
      const savedVbs = this._reopenSavedVbs;
      const savedExtraVbs = this._reopenSavedExtraVbs;
      savedExtraVbs.length = 0;
      let savedVbCount = 0;
      if (savedPassState && Array.isArray(savedPassState.vertexBuffers)) {
        for (let s = 0; s < savedPassState.vertexBuffers.length; s += 1) {
          const vb = savedPassState.vertexBuffers[s];
          if (vb && vb.valid && vb.buffer) {
            const dst = savedVbs[savedVbCount];
            dst.slot = s;
            dst.buffer = vb.buffer;
            dst.offset = vb.offset;
            dst.size = vb.size;
            savedVbCount += 1;
          }
        }
      }
      if (savedPassState && savedPassState.extraVertexBuffers && savedPassState.extraVertexBuffers.size > 0) {
        savedPassState.extraVertexBuffers.forEach((vb, slot) => {
          if (vb && vb.valid && vb.buffer) {
            savedExtraVbs.push({ slot, buffer: vb.buffer, offset: vb.offset, size: vb.size });
          }
        });
      }
      const savedHasIb = Boolean(savedPassState && savedPassState.indexBuffer && savedPassState.indexBuffer.valid && savedPassState.indexBuffer.buffer);
      const savedIb = this._reopenSavedIb;
      if (savedHasIb) {
        savedIb.buffer = savedPassState.indexBuffer.buffer;
        savedIb.format = savedPassState.indexBuffer.format;
        savedIb.offset = savedPassState.indexBuffer.offset;
        savedIb.size = savedPassState.indexBuffer.size;
      }
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const rsPs = rsExt && rsExt._passState && rsExt._passState.pass === oldPass ? rsExt._passState : null;
      const savedHasVp = Boolean(
        (savedPassState && savedPassState.viewport && savedPassState.viewport.valid) ||
          (rsPs && rsPs.hasViewport)
      );
      const savedVp = this._reopenSavedVp;
      if (savedPassState && savedPassState.viewport && savedPassState.viewport.valid) {
        savedVp.x = savedPassState.viewport.x;
        savedVp.y = savedPassState.viewport.y;
        savedVp.w = savedPassState.viewport.w;
        savedVp.h = savedPassState.viewport.h;
        savedVp.minDepth = savedPassState.viewport.minDepth;
        savedVp.maxDepth = savedPassState.viewport.maxDepth;
      } else if (rsPs && rsPs.hasViewport) {
        savedVp.x = rsPs.vpX;
        savedVp.y = rsPs.vpY;
        savedVp.w = rsPs.vpW;
        savedVp.h = rsPs.vpH;
        savedVp.minDepth = rsPs.vpMinD;
        savedVp.maxDepth = rsPs.vpMaxD;
      }
      const savedHasSc = Boolean(
        (savedPassState && savedPassState.scissor && savedPassState.scissor.valid) ||
          (rsPs && rsPs.hasScissor)
      );
      const savedSc = this._reopenSavedSc;
      if (savedPassState && savedPassState.scissor && savedPassState.scissor.valid) {
        savedSc.x = savedPassState.scissor.x;
        savedSc.y = savedPassState.scissor.y;
        savedSc.w = savedPassState.scissor.w;
        savedSc.h = savedPassState.scissor.h;
      } else if (rsPs && rsPs.hasScissor) {
        savedSc.x = rsPs.scX;
        savedSc.y = rsPs.scY;
        savedSc.w = rsPs.scW;
        savedSc.h = rsPs.scH;
      }
      const savedHasBc = Boolean(
        (savedPassState && savedPassState.blendConstant && savedPassState.blendConstant.valid) ||
          (rsPs && rsPs.hasBlend)
      );
      const savedBc = this._reopenSavedBc;
      if (savedPassState && savedPassState.blendConstant && savedPassState.blendConstant.valid) {
        savedBc.r = savedPassState.blendConstant.r;
        savedBc.g = savedPassState.blendConstant.g;
        savedBc.b = savedPassState.blendConstant.b;
        savedBc.a = savedPassState.blendConstant.a;
      } else if (rsPs && rsPs.hasBlend) {
        savedBc.r = rsPs.bcR;
        savedBc.g = rsPs.bcG;
        savedBc.b = rsPs.bcB;
        savedBc.a = rsPs.bcA;
      }
      const savedHasStencilRef = Boolean(
        (savedPassState && savedPassState.hasStencilRef) || (rsPs && rsPs.hasStencil)
      );
      const savedStencilRef =
        savedPassState && savedPassState.hasStencilRef
          ? savedPassState.stencilRef
          : rsPs && rsPs.hasStencil
            ? rsPs.stencilRef
            : 0;
      const savedExtDesc = ps.activeRenderPassDesc;
      const savedIsSwapchain = isSwapchainPass;
      const savedFormats = ps.activePassFormats;
      let savedRsTargetW = 0;
      let savedRsTargetH = 0;
      let savedRsTargetSizeObj = null;
      if (canReopenExtension && rsExt && rsExt._activePassTargetSize) {
        const ts = rsExt._activePassTargetSize;
        if (
          typeof ts.width === 'number' &&
          typeof ts.height === 'number' &&
          Number.isFinite(ts.width) &&
          Number.isFinite(ts.height) &&
          ts.width >= 1 &&
          ts.height >= 1
        ) {
          savedRsTargetW = Math.floor(ts.width);
          savedRsTargetH = Math.floor(ts.height);
          savedRsTargetSizeObj = ts;
        }
      }

      if (oldPass) {
        try {
          oldPass.end();
        } catch (err) {
          processor._recordOpValidationError('EndRenderPass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        this._flushPendingPostPassMerges(processor);
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      clearRenderPassUsageTracking(ps);
      ps.passHasAppliedAliasRemap = false;
      if (!ps.encoder) {
        for (let i = 0; i < savedVbCount; i += 1) savedVbs[i].buffer = null;
        savedExtraVbs.length = 0;
        savedIb.buffer = null;
        clearActiveRenderPassAttachments(ps);
        clearDeferredRenderBindGroups(ps);
        processor._resetActivePassState();
        return out;
      }
      if (between) between(ps.encoder); // e.g. lazy twin copies (wgpu_twin_lazy_refresh.js)

      let aliasRes = null;
      if (resolveAliases && processor._passAliasResolver && typeof processor._passAliasResolver.resolvePassAliases === 'function') {
        const resolver = processor._passAliasResolver;
        const hadBefore = this._captureUnfixableTexCounts(resolver);
        const activeAtts =
          ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0
            ? ps.activeRenderPassAttachments
            : null;
        const hadTexAlias = Boolean(
          (detectPotentialPassAliasMask(aliasDescs) & 2) !== 0 ||
            hasRenderAttachmentTextureConflictSafe(aliasDescs, activeAtts)
        );
        try {
          aliasRes = resolver.resolvePassAliases(
            ps.encoder,
            aliasDescs,
            ps.activeGroupDynamicOffsets,
            activeAtts
          );
          this._passAliasResolutions += 1;
        } catch (err) {
          processor._recordOpValidationError('PassAliasResolve', err);
        }
        this._warnUnfixableTexAliases(processor, resolver, hadTexAlias, aliasRes, hadBefore);
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        ps.aliasResolvedGroups = aliasGroupCount;
        if (aliasRes && aliasRes.postPassMerges) {
          ps.pendingPostPassMerges = aliasRes.postPassMerges;
        }
      } else {
        ps.aliasResolvedGen = -1;
        ps.aliasResolvedGroups = 0;
      }

      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let newPass = null;
      try {
        if (canReopenExtension && savedExtDesc) {
          const reloadDesc = reuseScratch ? savedExtDesc : cloneRenderPassReloadDesc(savedExtDesc);
          newPass = ps.encoder.beginRenderPass(reloadDesc);
        } else if (savedIsSwapchain && ps.swapchainView) {
          if (reuseScratch) {
            const att = this._scratchSwapchainAttachment;
            att.view = ps.swapchainView;
            att.loadOp = 'load';
            att.storeOp = 'store';
            att.clearValue = undefined;
            const passDesc = this._scratchSwapchainPassDesc;
            passDesc.timestampWrites = undefined;
            try {
              newPass = ps.encoder.beginRenderPass(passDesc);
            } finally {
              att.view = null;
              att.clearValue = undefined;
              passDesc.timestampWrites = undefined;
            }
          } else {
            newPass = ps.encoder.beginRenderPass({
              colorAttachments: [{ view: ps.swapchainView, loadOp: 'load', storeOp: 'store' }],
            });
          }
        }
      } catch (err) {
        processor._recordOpValidationError('BeginRenderPass', err);
        newPass = null;
      }

      if (!newPass) {
        for (let i = 0; i < savedVbCount; i += 1) savedVbs[i].buffer = null;
        savedExtraVbs.length = 0;
        savedIb.buffer = null;
        ps.activePass = null;
        ps.activePassKind = null;
        clearActiveRenderPassAttachments(ps);
        clearDeferredRenderBindGroups(ps);
        processor._resetActivePassState();
        return out;
      }

      ps.activePass = newPass;
      ps.activePassKind = 'render';
      ps.activeRenderPassDesc = canReopenExtension ? savedExtDesc : null;
      ps.activeRenderPassIsSwapchain = canReopenExtension ? false : savedIsSwapchain;
      ps.activePassFormats = savedFormats;
      if (notePassOpened) notePassOpened(ps);
      processor._resetActivePassState();

      if (rsExt) {
        if (canReopenExtension) {
          rsExt._activePass = newPass;
          if (savedRsTargetW > 0 && savedRsTargetH > 0) {
            if (rsExt._activePassTargetSizeSlot) {
              rsExt._activePassTargetSizeSlot.width = savedRsTargetW;
              rsExt._activePassTargetSizeSlot.height = savedRsTargetH;
              rsExt._activePassTargetSize = rsExt._activePassTargetSizeSlot;
            } else {
              rsExt._activePassTargetSize = savedRsTargetSizeObj;
            }
          }
        } else if (rsExt._activePass === oldPass) {
          rsExt._activePass = newPass;
        }
        if (typeof rsExt._resetPassState === 'function') {
          rsExt._resetPassState(null);
        } else if (rsExt._passState) {
          rsExt._passState.pass = null;
        }
      }
      if (cacheActivePassTargetSize) cacheActivePassTargetSize(processor, ps, newPass, rsExt);

      if (savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
        } catch (err) {
          processor._recordOpValidationError('SetPipeline', err);
        }
      }
      for (let i = 0; i < savedVbCount; i += 1) {
        const vb = savedVbs[i];
        try {
          processor._passSetVertexBuffer(newPass, vb.slot, vb.buffer, vb.offset, vb.size);
        } catch (err) {
          processor._recordOpValidationError('SetVertexBuffer', err);
        }
        vb.buffer = null;
      }
      for (let i = 0; i < savedExtraVbs.length; i += 1) {
        const vb = savedExtraVbs[i];
        try {
          processor._passSetVertexBuffer(newPass, vb.slot, vb.buffer, vb.offset, vb.size);
        } catch (err) {
          processor._recordOpValidationError('SetVertexBuffer', err);
        }
      }
      savedExtraVbs.length = 0;
      if (savedHasIb && savedIb.buffer) {
        try {
          processor._passSetIndexBuffer(newPass, savedIb.buffer, savedIb.format, savedIb.offset, savedIb.size);
        } catch (err) {
          processor._recordOpValidationError('SetIndexBuffer', err);
        }
      }
      savedIb.buffer = null;
      if (savedHasVp) {
        try {
          processor._passSetViewport(
            newPass,
            savedVp.x,
            savedVp.y,
            savedVp.w,
            savedVp.h,
            savedVp.minDepth,
            savedVp.maxDepth
          );
        } catch (err) {
          processor._recordOpValidationError('SetViewport', err);
        }
      }
      if (savedHasSc) {
        try {
          processor._passSetScissorRect(newPass, savedSc.x, savedSc.y, savedSc.w, savedSc.h);
        } catch (err) {
          processor._recordOpValidationError('SetScissorRect', err);
        }
      }
      if (savedHasBc) {
        try {
          processor._passSetBlendConstant(newPass, savedBc.r, savedBc.g, savedBc.b, savedBc.a);
        } catch (err) {
          processor._recordOpValidationError('SetBlendConstant', err);
        }
      }
      if (savedHasStencilRef) {
        try {
          processor._passSetStencilReference(newPass, savedStencilRef);
        } catch (err) {
          processor._recordOpValidationError('SetStencilReference', err);
        }
      }

      const effectiveGroupCount =
        typeof aliasGroupCount === 'number' && aliasGroupCount >= 0 && aliasGroupCount < 4
          ? aliasGroupCount
          : 4;
      const prevFromV2Mask = ps.deferredRenderBindGroupFromV2Mask || 0;
      const prevRemappedMask = ps.deferredRenderBindGroupIsRemappedMask || 0;
      let deferredPastLayoutMask = 0;
      const remapped = aliasRes && aliasRes.remappedBindGroups ? aliasRes.remappedBindGroups : null;
      const remappedDyn = aliasRes && aliasRes.remappedDynamicOffsets ? aliasRes.remappedDynamicOffsets : null;
      const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
      const trackTwins = Boolean(twins && typeof twins.markTextureWritten === 'function');
      for (let g = 0; g < 4; g += 1) {
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        if (g >= effectiveGroupCount) {
          if (origBg) deferredPastLayoutMask = (deferredPastLayoutMask | (1 << g)) >>> 0;
          continue;
        }
        const remappedBg = getRemappedBgForSlot(remapped, g);
        const bg = remappedBg || origBg;
        if (!bg) continue;
        const isAutoRemapped = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        if (!isAutoRemapped && dyn && dyn.length > 0) {
          dyn = this._sanitizeDynamicOffsetsForGroup(processor, rsExt, gId, gDesc, dyn);
        }
        try {
          processor._passSetBindGroup(newPass, g, bg, dyn);
          if (remappedBg) {
            ps.passHasAppliedAliasRemap = true;
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(newPass, g, bg, dyn, 'render');
          }
          if (trackTwins) {
            const writableTexIds = gDesc && gDesc.writableStorageTexIds;
            if (writableTexIds) {
              for (let ti = 0; ti < writableTexIds.length; ti += 1) {
                twins.markTextureWritten(writableTexIds[ti]);
              }
            }
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
      clearDeferredRenderBindGroups(ps);
      if (deferredPastLayoutMask !== 0) {
        ps.deferredRenderBindGroupsMask = deferredPastLayoutMask;
        ps.deferredRenderBindGroupFromV2Mask = (prevFromV2Mask & deferredPastLayoutMask) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (prevRemappedMask & deferredPastLayoutMask) >>> 0;
      }
      const recordGroups = Math.min(effectiveGroupCount, this._activeRenderLayoutGroupCount(processor, ps));
      this._recordDrawPassResourceUsages(
        processor,
        populateActiveAliasGroupDescs(ps, recordGroups),
        Boolean(aliasRes),
        recordGroups
      );
      out.pass = newPass;
      out.aliasRes = aliasRes;
      return out;
    };

    TargetProto._prepareRenderDrawPassSyncAndAliases = function _prepareRenderDrawPassSyncAndAliases(processor) {
      const ps = processor._presentState;
      this._lastRenderDrawAliasApplied = Boolean(ps && ps.passHasAppliedAliasRemap === true);
      if (!ps || !ps.encoder || ps.activePassKind !== 'render') {
        return ps ? ps.activePass : null;
      }
      const pf = resolvePassAliasPreflight();
      const groupCount = pf ? pf.activeRenderLayoutGroupCount(processor, ps) : 4;
      const descs = populateActiveAliasGroupDescs(ps, groupCount);
      const twinLazy = processor._twinLazyRefresh;
      const needsTwinRefresh = Boolean(twinLazy && twinLazy.needsReadRefresh(ps, descs, groupCount));
      const needsCrossDrawSplit = this._hasCrossDrawRenderPassConflict(processor, descs, groupCount);
      const resolver = processor._passAliasResolver;
      const hasResolver = Boolean(resolver && typeof resolver.resolvePassAliases === 'function');
      const alreadyResolved =
        ps.aliasResolvedGen === ps.bindGroupStateGen &&
        (typeof ps.aliasResolvedGroups !== 'number' || ps.aliasResolvedGroups >= groupCount);
      let needsWithinDrawAlias = false;
      if (hasResolver && (needsCrossDrawSplit || needsTwinRefresh || !alreadyResolved)) {
        const aliasMask = detectPotentialPassAliasMask(descs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
          descs,
          ps.activeRenderPassAttachments
        );
        if (
          (aliasMask !== 0 || hasAttConflict) &&
          canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask, hasAttConflict)
        ) {
          // Preflight exact byte-range / mip-layer overlap before paying a render-pass split.
          if (
            !hasAttConflict &&
            pf &&
            !pf.hasActualRenderAliasConflict(descs, ps.activeGroupDynamicOffsets, null, groupCount)
          ) {
            if (!needsCrossDrawSplit && !needsTwinRefresh) {
              ps.aliasResolvedGen = ps.bindGroupStateGen;
              ps.aliasResolvedGroups = groupCount;
            }
          } else {
            needsWithinDrawAlias = true;
          }
        } else if (!needsCrossDrawSplit && !needsTwinRefresh) {
          ps.aliasResolvedGen = ps.bindGroupStateGen;
          ps.aliasResolvedGroups = groupCount;
        }
      }

      const canReopen = Boolean(
        ps.activeRenderPassDesc || (ps.activeRenderPassIsSwapchain === true && ps.swapchainView)
      );
      if (needsWithinDrawAlias) {
        const reopen = this._reopenActiveRenderPass(
          processor, true, descs, groupCount, needsTwinRefresh ? twinLazy.betweenFn : null
        );
        if (needsTwinRefresh) {
          if (canReopen && reopen.pass) twinLazy.stats.readSplits += 1;
          else twinLazy.noteUnserved();
        }
        this._lastRenderDrawAliasApplied = Boolean(reopen.aliasRes || ps.passHasAppliedAliasRemap === true);
        return reopen.pass || ps.activePass;
      }
      if (needsTwinRefresh || needsCrossDrawSplit) {
        if (canReopen) {
          const reopen = this._reopenActiveRenderPass(
            processor, false, null, groupCount, needsTwinRefresh ? twinLazy.betweenFn : null
          );
          if (reopen.pass) {
            if (needsTwinRefresh) twinLazy.stats.readSplits += 1;
            if (needsCrossDrawSplit) this._crossDrawPassSplits += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            ps.aliasResolvedGroups = groupCount;
            this._lastRenderDrawAliasApplied = false;
            return reopen.pass;
          }
        }
        if (needsTwinRefresh) twinLazy.noteUnserved();
      }
      return ps.activePass;
    };

    TargetProto._resolveAliasesBeforeRenderDraw = function _resolveAliasesBeforeRenderDraw(processor) {
      const ps = processor._presentState;
      const resolver = processor._passAliasResolver;
      if (!ps || !ps.encoder || !resolver || typeof resolver.resolvePassAliases !== 'function') {
        return ps ? ps.activePass : null;
      }
      const pf = resolvePassAliasPreflight();
      const groupCount = pf ? pf.activeRenderLayoutGroupCount(processor, ps) : 4;
      if (
        ps.aliasResolvedGen === ps.bindGroupStateGen &&
        (typeof ps.aliasResolvedGroups !== 'number' || ps.aliasResolvedGroups >= groupCount)
      ) {
        return ps.activePass;
      }
      const descs = populateActiveAliasGroupDescs(ps, groupCount);
      const aliasMask = detectPotentialPassAliasMask(descs);
      const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
        descs,
        ps.activeRenderPassAttachments
      );
      if (
        (aliasMask === 0 && !hasAttConflict) ||
        !canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask, hasAttConflict) ||
        (!hasAttConflict &&
          pf &&
          !pf.hasActualRenderAliasConflict(descs, ps.activeGroupDynamicOffsets, null, groupCount))
      ) {
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        ps.aliasResolvedGroups = groupCount;
        return ps.activePass;
      }
      const reopen = this._reopenActiveRenderPass(processor, true, descs, groupCount);
      return reopen.pass;
    };

    TargetProto.endPresentActivePass = function endPresentActivePass(processor) {
      const ps = processor._presentState;
      if (ps.activePass || ps.activePassKind !== null) {
        const activePass = ps.activePass;
        const wasRender = ps.activePassKind === 'render';
        if (activePass) {
          try {
            activePass.end();
          } catch (err) {
            processor._recordOpValidationError('EndRenderPass', err);
          }
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        processor._clearPresentPassBindings();
        const rsExt = processor._getRenderStateExtension();
        if (rsExt && typeof rsExt._resetPassState === 'function') {
          rsExt._resetPassState(null);
        }
        if (
          wasRender &&
          rsExt &&
          typeof rsExt._clearActivePassFormats === 'function' &&
          activePass &&
          rsExt._activePass === activePass
        ) {
          rsExt._clearActivePassFormats();
        }
        if (wasRender && ps.encoder) {
          if (rsExt && typeof rsExt._flushActivePassProxies === 'function') {
            try {
              rsExt._flushActivePassProxies(ps.encoder);
            } catch (err) {
              processor._recordOpValidationError('EndRenderPass', err);
            }
          }
        }
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
    };
  }

  const api = {
    installWgpuPassAliasReopenOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassAliasReopenOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
