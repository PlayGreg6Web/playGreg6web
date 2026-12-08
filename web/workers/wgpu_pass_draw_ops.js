'use strict';

// Render/compute pass opening, extension render pass begin, async pipeline
// promotion, render draw execution, sample-type hints, and frame draw summary
// extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassDrawOps) and Node.js CommonJS (module.exports).

(function (root) {
  const PREINTERNED_RENDER_PASS_LABELS = Object.freeze(Array.from({ length: 32 }, (_, i) => `render_${i}`));
  const PREINTERNED_COMPUTE_PASS_LABELS = Object.freeze(Array.from({ length: 32 }, (_, i) => `compute_${i}`));
  const SWAPCHAIN_DEMAND_OPTS = Object.freeze({ isSwapchainPass: true });
  function canWritePassTimestamp(pt) {
    return Boolean(pt && typeof pt.getPassTimestampWrites === 'function' && (typeof pt.hasSlot !== 'function' || pt.hasSlot()));
  }
  function resolvePassSlotLabel(pt, isCompute, idx) {
    if (pt && typeof pt.getPassLabel === 'function') return pt.getPassLabel(isCompute ? 'compute' : 'render', idx);
    const table = isCompute ? PREINTERNED_COMPUTE_PASS_LABELS : PREINTERNED_RENDER_PASS_LABELS;
    return idx >= 0 && idx < table.length ? table[idx] : `${isCompute ? 'compute' : 'render'}_${idx}`;
  }
  function installWgpuPassDrawOps(TargetProto, deps) {
    const {
      SENTINEL_BOUND_BIND_GROUP,
      SKIP_TELEMETRY_SANITIZE_OPTS,
      areBglEntriesCompatible,
      canResolverHandleAliasOnEncoder,
      clearActiveRenderPassAttachments,
      clearDeferredRenderBindGroups,
      clearRenderPassReloadScratch,
      clearRenderPassUsageTracking,
      detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs,
      populateActiveRenderPassAttachmentsFromDescriptor, populateActiveRenderPassAttachmentsFromDecoded,
      populateSwapchainRenderPassAttachment, resolveBindGroupCodec, snapshotRenderPassReloadDesc,
      toNonNegativeInt, notePassOpened, isRenderDrawWatermarkValid, stampRenderDrawWatermark,
      cacheActivePassTargetSize, clearCachedPassTargetSize,
    } = deps;
    const fastPathMod = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassBindGroupFastPath) || (root && root.PlayGta6WgpuPassBindGroupFastPath) || (typeof require === 'function' ? (() => { try { return require('./wgpu_pass_bindgroup_fastpath.js'); } catch (_) { return null; } })() : null);
    let _pfMod = null;
    const getPreflightMod = () => _pfMod || (_pfMod = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassAliasPreflight) || (root && root.PlayGta6WgpuPassAliasPreflight) || (typeof require === 'function' ? (() => { try { return require('./wgpu_pass_alias_preflight.js'); } catch (_) { return null; } })() : null));
    const lazyPassMod =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuLazyRenderPass) ||
      (root && root.PlayGta6WgpuLazyRenderPass) ||
      (typeof importScripts === 'function' ? (() => { try { importScripts('./wgpu_lazy_render_pass.js'); return (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuLazyRenderPass) || (root && root.PlayGta6WgpuLazyRenderPass) || null; } catch (_) { return null; } })() : null) ||
      (typeof require === 'function' ? (() => { try { return require('./wgpu_lazy_render_pass.js'); } catch (_) { return null; } })() : null);
    const origEndPresentActivePass = TargetProto.endPresentActivePass;
    if (typeof origEndPresentActivePass === 'function' && lazyPassMod) {
      TargetProto.endPresentActivePass = function endPresentActivePass(processor) {
        if (lazyPassMod.endLazyRenderPassIfPending(this, processor, deps)) return;
        return origEndPresentActivePass.call(this, processor);
      };
    }

    TargetProto.ensurePresentRenderPass = function ensurePresentRenderPass(processor, pipelineIdHint = null) {
      const ps = processor._presentState;
      if (ps.activePassKind === 'render' && ps.activePass) return ps.activePass;
      if (lazyPassMod) lazyPassMod.flushDeferredClearForFusion(this, processor);
      processor._endPresentActivePass();
      if (!ps.encoder) return null;
      if (
        !ps._skipTwinRefreshForFallbackClear &&
        processor._textureTwins &&
        typeof processor._textureTwins.refreshPendingTwins === 'function'
      ) {
        processor._textureTwins.refreshPendingTwins(ps.encoder);
      }
      populateSwapchainRenderPassAttachment(processor, ps);
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.resolvePassAliases === 'function' &&
        ps.encoder
      ) {
        const aliasDescs = populateActiveAliasGroupDescs(ps);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
          aliasDescs,
          ps.activeRenderPassAttachments
        );
        if (
          canResolverHandleAliasOnEncoder(
            processor._passAliasResolver,
            ps.encoder,
            aliasMask,
            hasAttConflict
          )
        ) {
          const resolver = processor._passAliasResolver;
          const hadBefore = this._captureUnfixableTexCounts(resolver);
          let aliasRes = null;
          try {
            const activeAtts =
              ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0
                ? ps.activeRenderPassAttachments
                : null;
            aliasRes = resolver.resolvePassAliases(
              ps.encoder,
              aliasDescs,
              ps.activeGroupDynamicOffsets,
              activeAtts
            );
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) {
              ps.pendingPostPassMerges = aliasRes.postPassMerges;
            }
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
          this._warnUnfixableTexAliases(
            processor,
            resolver,
            Boolean((aliasMask & 2) !== 0 || hasAttConflict),
            aliasRes,
            hadBefore
          );
        }
      }
      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let attachment;
      let passDesc;
      const swapLoadOp = ps.renderPassOpened ? 'load' : 'clear';
      if (reuseScratch) {
        attachment = this._scratchSwapchainAttachment;
        attachment.view = ps.swapchainView;
        attachment.loadOp = swapLoadOp;
        attachment.storeOp = 'store';
        attachment.clearValue = ps.renderPassOpened ? undefined : processor._clearColor;
        passDesc = this._scratchSwapchainPassDesc;
        passDesc.timestampWrites = undefined;
      } else {
        attachment = {
          view: ps.swapchainView,
          loadOp: swapLoadOp,
          storeOp: 'store',
        };
        if (!ps.renderPassOpened) {
          attachment.clearValue = processor._clearColor;
        }
        passDesc = {
          colorAttachments: [attachment],
        };
      }
      if (ps.timerSupported && canWritePassTimestamp(processor.passTimer)) {
        const pid = pipelineIdHint !== null ? pipelineIdHint : ps.activePipelineId;
        const tsWrites = processor.passTimer.getPassTimestampWrites(
          resolvePassSlotLabel(processor.passTimer, false, ps.renderPassIdx), 'render',
          processor._resolveShaderHashForPipeline(pid, 'render')
        );
        if (tsWrites) passDesc.timestampWrites = tsWrites;
      }
      ps.renderPassIdx += 1;
      let pass = null;
      try {
        pass = ps.encoder.beginRenderPass(passDesc);
      } finally {
        if (reuseScratch) {
          attachment.view = null;
          attachment.clearValue = undefined;
          passDesc.timestampWrites = undefined;
        }
      }
      if (!pass) {
        ps.activePass = null;
        ps.activePassKind = null;
        clearActiveRenderPassAttachments(ps);
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass;
      ps.activePassKind = 'render';
      ps.renderPassOpened = true;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = true;
      ps.passHasAppliedAliasRemap = false;
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      clearDeferredRenderBindGroups(ps);
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      const fmtScratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      fmtScratch.colorFormats.length = 1;
      fmtScratch.colorFormats[0] = swapFmt;
      fmtScratch.depthFormat = null;
      fmtScratch.sampleCount = 1;
      fmtScratch.depthReadOnly = false;
      fmtScratch.stencilReadOnly = false;
      ps.activePassFormats = fmtScratch;
      ps.activePipelinePassFormatsChecked = null;
      if (notePassOpened) notePassOpened(ps);
      if (cacheActivePassTargetSize) cacheActivePassTargetSize(processor, ps, pass, null);
      processor._resetActivePassState();
      this._applyPendingAliasRemappedBindGroups(processor, pass);
      if (lazyPassMod) {
        const rsExtSwap = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
        lazyPassMod.replayPrePassStateToPass(this, processor, pass, rsExtSwap, processor._passControl, deps.OVER_LIMIT_BG_META);
      }
      if (
        (this._visualProbe && this._visualProbe.enabled) ||
        (processor._visualProbe && processor._visualProbe.enabled)
      ) {
        this._beginVisualProbeRenderPass(processor, true, null, swapFmt, swapLoadOp);
      }
      return ps.activePass;
    };

    TargetProto.ensurePresentComputePass = function ensurePresentComputePass(processor, pipelineIdHint = null) {
      const ps = processor._presentState;
      if (ps.activePassKind === 'compute' && ps.activePass) return ps.activePass;
      if (lazyPassMod) lazyPassMod.flushDeferredClearForFusion(this, processor);
      processor._endPresentActivePass();
      if (lazyPassMod) lazyPassMod.clearPrePassState(ps, false, null);
      if (!ps.encoder) return null;
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      if (
        !ps._skipTwinRefreshForFallbackClear &&
        processor._textureTwins &&
        typeof processor._textureTwins.refreshPendingTwins === 'function'
      ) {
        processor._textureTwins.refreshPendingTwins(ps.encoder);
      }
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.resolvePassAliases === 'function' &&
        ps.encoder
      ) {
        const groupCount = typeof this._activeComputeLayoutGroupCount === 'function' ? this._activeComputeLayoutGroupCount(processor, ps, pipelineIdHint) : 4;
        const aliasDescs = populateActiveAliasGroupDescs(ps, groupCount);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        const pf = aliasMask !== 0 ? getPreflightMod() : null;
        const hasActual = aliasMask !== 0 && (!pf || typeof pf.hasActualComputeAliasConflict !== 'function' || pf.hasActualComputeAliasConflict(aliasDescs, ps.activeGroupDynamicOffsets, groupCount));
        if (hasActual && canResolverHandleAliasOnEncoder(processor._passAliasResolver, ps.encoder, aliasMask)) {
          try {
            const aliasRes = processor._passAliasResolver.resolvePassAliases(ps.encoder, aliasDescs, ps.activeGroupDynamicOffsets);
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            ps.aliasResolvedGroups = groupCount;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) {
              ps.pendingPostPassMerges = aliasRes.postPassMerges;
            }
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
        } else if (!hasActual) {
          ps.aliasResolvedGen = ps.bindGroupStateGen;
          ps.aliasResolvedGroups = groupCount;
        }
      }
      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let pass = null;
      const pt = processor.passTimer;
      const tsWrites = ps.timerSupported && canWritePassTimestamp(pt)
        ? pt.getPassTimestampWrites(
            resolvePassSlotLabel(pt, true, ps.computePassIdx), 'compute',
            processor._resolveShaderHashForPipeline(pipelineIdHint !== null ? pipelineIdHint : ps.activeComputePipelineId, 'compute')
          )
        : undefined;
      ps.computePassIdx += 1;
      if (tsWrites) {
        if (reuseScratch) {
          const cDesc = this._scratchComputePassDesc;
          cDesc.timestampWrites = tsWrites;
          try {
            pass = ps.encoder.beginComputePass(cDesc);
          } finally {
            cDesc.timestampWrites = undefined;
          }
        } else {
          pass = ps.encoder.beginComputePass({ timestampWrites: tsWrites });
        }
      } else {
        pass = ps.encoder.beginComputePass();
      }
      if (!pass) {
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
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass;
      ps.activePassKind = 'compute';
      clearActiveRenderPassAttachments(ps);
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      if (notePassOpened) notePassOpened(ps);
      if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
      processor._resetActivePassState();
      const pendingRemapped = ps.pendingAliasRemappedBindGroups || null;
      const pendingRemappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      this._rebindActiveComputeBindGroups(
        processor,
        pass,
        rsExt,
        pendingRemapped,
        pendingRemappedDyn,
        pipelineIdHint
      );
      if (
        (this._visualProbe && this._visualProbe.enabled) ||
        (processor._visualProbe && processor._visualProbe.enabled)
      ) {
        this._flushVisualProbeActivePass(processor);
      }
      return ps.activePass;
    };

    TargetProto.beginExtensionRenderPass = function beginExtensionRenderPass(processor, descriptor) {
      if (lazyPassMod && !lazyPassMod.isFrameGraphTracerCapturing(this)) {
        return lazyPassMod.beginLazyExtensionRenderPass(this, processor, descriptor, deps, fastPathMod);
      }
      const ps = processor._presentState;
      if (lazyPassMod) {
        lazyPassMod.flushDeferredClearForFusion(this, processor);
        lazyPassMod.clearPrePassState(ps, true, processor);
      }
      processor._endPresentActivePass();
      if (!ps.encoder) return null;
      const twins = processor._textureTwins || null;
      if (twins && typeof twins.refreshPendingTwins === 'function') twins.refreshPendingTwins(ps.encoder);
      if (fastPathMod) fastPathMod.prepareBeginExtensionRenderPassAttachments(processor, ps, descriptor, populateActiveRenderPassAttachmentsFromDescriptor, populateActiveRenderPassAttachmentsFromDecoded);
      else populateActiveRenderPassAttachmentsFromDescriptor(processor, ps, descriptor);
      if (processor._passAliasResolver && typeof processor._passAliasResolver.resolvePassAliases === 'function' && ps.encoder) {
        const aliasDescs = populateActiveAliasGroupDescs(ps);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(aliasDescs, ps.activeRenderPassAttachments);
        if (canResolverHandleAliasOnEncoder(processor._passAliasResolver, ps.encoder, aliasMask, hasAttConflict)) {
          const resolver = processor._passAliasResolver;
          const hadBefore = this._captureUnfixableTexCounts(resolver);
          let aliasRes = null;
          try {
            const activeAtts = ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0 ? ps.activeRenderPassAttachments : null;
            aliasRes = resolver.resolvePassAliases(ps.encoder, aliasDescs, ps.activeGroupDynamicOffsets, activeAtts);
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) ps.pendingPostPassMerges = aliasRes.postPassMerges;
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
          this._warnUnfixableTexAliases(processor, resolver, Boolean((aliasMask & 2) !== 0 || hasAttConflict), aliasRes, hadBefore);
        }
      }
      let appliedScratchTsWrites = false;
      if (ps.timerSupported && descriptor && descriptor.timestampWrites === undefined && canWritePassTimestamp(processor.passTimer)) {
        const pt = processor.passTimer;
        const passLabel = typeof descriptor.label === 'string' && descriptor.label.length > 0 ? descriptor.label : resolvePassSlotLabel(pt, false, ps.renderPassIdx);
        const tsWrites = pt.getPassTimestampWrites(passLabel, 'render', processor._resolveShaderHashForPipeline(ps.activePipelineId, 'render'));
        if (tsWrites) {
          descriptor.timestampWrites = tsWrites;
          appliedScratchTsWrites = Boolean(descriptor._isScratchPassDescriptor === true);
        }
      }
      ps.renderPassIdx += 1;
      let pass = null;
      try {
        pass = ps.encoder.beginRenderPass(descriptor);
      } finally {
        if (appliedScratchTsWrites) descriptor.timestampWrites = undefined;
      }
      if (!pass) {
        ps.activePass = ps.activePassKind = null;
        if (fastPathMod) fastPathMod.markBeginExtensionRenderPassPopulated(ps, null);
        clearActiveRenderPassAttachments(ps);
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass; ps.activePassKind = 'render'; ps.renderPassOpened = true;
      ps.activeRenderPassDesc = snapshotRenderPassReloadDesc(ps, descriptor);
      ps.activeRenderPassIsSwapchain = ps.passHasAppliedAliasRemap = false;
      clearRenderPassUsageTracking(ps); clearDeferredRenderBindGroups(ps);
      this._updatePassFormatsFromDescriptor(processor, descriptor);
      if (fastPathMod) fastPathMod.markBeginExtensionRenderPassPopulated(ps, pass);
      if (twins && descriptor && typeof twins.hasAnyTwins === 'function' && twins.hasAnyTwins()) {
        const useSubres = typeof twins.markTextureSubresourceWritten === 'function';
        const useObjSubres = typeof twins.markTextureObjectSubresourceWritten === 'function';
        const markAtt = (att) => {
          const vd = att.view && (att.view.viewDesc || att.view.desc || att.view);
          const mip = vd && typeof vd.baseMipLevel === 'number' && vd.baseMipLevel >= 0 ? Math.floor(vd.baseMipLevel) : 0;
          const hasSlice = att.depthSlice !== undefined && Number.isFinite(att.depthSlice);
          const layer = hasSlice ? Math.floor(att.depthSlice) : (vd && typeof vd.baseArrayLayer === 'number' && vd.baseArrayLayer >= 0 ? Math.floor(vd.baseArrayLayer) : 0);
          const count = hasSlice ? 1 : (vd && typeof vd.arrayLayerCount === 'number' && vd.arrayLayerCount > 0 ? Math.floor(vd.arrayLayerCount) : 1);
          if (Number.isInteger(att.textureId) && att.textureId > 0) {
            if (useSubres) twins.markTextureSubresourceWritten(att.textureId, mip, layer, count);
            else twins.markTextureWritten(att.textureId);
          } else if (att.view.texture) {
            if (useObjSubres) twins.markTextureObjectSubresourceWritten(att.view.texture, mip, layer, count);
            else if (typeof twins.markTextureObjectWritten === 'function') twins.markTextureObjectWritten(att.view.texture);
          }
        };
        const colors = descriptor.colorAttachments;
        if (Array.isArray(colors)) {
          for (let i = 0; i < colors.length; i += 1) {
            if (colors[i] && colors[i].view) markAtt(colors[i]);
          }
        }
        const ds = descriptor.depthStencilAttachment;
        if (ds && ds.view && ((!ds.depthReadOnly && ds.depthLoadOp !== undefined) || (!ds.stencilReadOnly && ds.stencilLoadOp !== undefined))) {
          markAtt(ds);
        }
      }
      if (notePassOpened) notePassOpened(ps);
      if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
      processor._resetActivePassState();
      this._applyPendingAliasRemappedBindGroups(processor, pass);
      if ((this._visualProbe && this._visualProbe.enabled) || (processor._visualProbe && processor._visualProbe.enabled)) {
        this._beginVisualProbeRenderPass(processor, false, descriptor, null, null);
      }
      return ps.activePass;
    };

    TargetProto._promotePendingAsyncPipeline = function _promotePendingAsyncPipeline(processor, pipelineId, kind) {
      const targetKind = kind === 'compute' ? 'compute' : 'render';
      // If the pipeline is still waiting in _pendingRangedPipelines for its ranged shader module(s)
      // to compile, record demand promotion so: (a) its shader jumps ahead in _rangedShaderCompileQueue,
      // and (b) onRangedShaderSettled immediately promotes the newly-enqueued AsyncPipelineCache job
      // to DEMAND instead of letting actively-dispatched 3D compute pipelines starve behind renders.
      const pendingRec =
        processor && processor._pendingRangedPipelines
          ? processor._pendingRangedPipelines.get(pipelineId) || null
          : null;
      if (pendingRec) {
        const nextHits = (pendingRec.demandHits || 0) + 1;
        pendingRec.demandHits = nextHits;
        const firstDemand = pendingRec.promotedDemand !== true;
        if (firstDemand) {
          pendingRec.promotedDemand = true;
        }
        if ((firstDemand || (nextHits <= 64 && (nextHits & (nextHits - 1)) === 0)) &&
            Array.isArray(pendingRec.shaderIds) && processor._inFlightRangedShaders &&
            processor.wgslPackCache && typeof processor.wgslPackCache.promotePendingFetch === 'function') {
          for (let i = 0; i < pendingRec.shaderIds.length; i += 1) {
            const fl = processor._inFlightRangedShaders.get(pendingRec.shaderIds[i]);
            if (fl && fl.hashHex && !fl._fetchPromoted) {
              if (processor.wgslPackCache.promotePendingFetch(fl.hashHex)) fl._fetchPromoted = true;
            }
          }
        }
        if (firstDemand || (nextHits <= 64 && (nextHits & (nextHits - 1)) === 0)) {
          const q = processor._rangedShaderCompileQueue;
          const sids = pendingRec.shaderIds;
          if (Array.isArray(q) && q.length > 0 && Array.isArray(sids) && sids.length > 0) {
            for (let i = 0; i < q.length; i += 1) {
              const job = q[i];
              if (job && job.shaderId !== undefined && sids.includes(job.shaderId)) {
                job.demandPromoted = true;
                if (!(typeof job.demandHits === 'number' && job.demandHits >= nextHits)) {
                  job.demandHits = nextHits;
                }
              }
            }
          }
        }
      }
      const asyncCache = processor && processor.asyncPipelineCache;
      if (!asyncCache) {
        return;
      }
      // Elevate actively-dispatched compute pipelines (deferred lighting, visibility buffer,
      // tonemapping) to the same DEMAND/CRITICAL priority as actively-drawn render pipelines
      // so 3D compute passes never starve behind hundreds of DEMAND material render pipelines.
      if (typeof asyncCache.promoteOnDraw === 'function') {
        // compile_demand_priority.js (?compilePriority=demand): draws in the swapchain pass feed the final image.
        const ps = asyncCache.demandPriority && targetKind === 'render' ? processor._presentState : null;
        asyncCache.promoteOnDraw(pipelineId, targetKind, ps && ps.activeRenderPassIsSwapchain === true ? SWAPCHAIN_DEMAND_OPTS : null);
      } else if (typeof asyncCache.promote === 'function') {
        asyncCache.promote(pipelineId, 'critical', targetKind);
      }
    };

    TargetProto.executePresentRenderDraw = function executePresentRenderDraw(processor, drawOpName, cmd, isIndexed, indirectBuffer = null) {
      if (
        !(this._visualProbe && this._visualProbe.enabled) &&
        !(processor._visualProbe && processor._visualProbe.enabled)
      ) {
        return this._executePresentRenderDrawInner(processor, drawOpName, cmd, isIndexed, indirectBuffer);
      }
      const prevDrawn = processor._drawCallCount;
      this._executePresentRenderDrawInner(processor, drawOpName, cmd, isIndexed, indirectBuffer);
      this._recordVisualProbeDrawOutcome(processor, processor._drawCallCount > prevDrawn);
    };

    TargetProto._executePresentRenderDrawInner = function _executePresentRenderDrawInner(processor, drawOpName, cmd, isIndexed, indirectBuffer = null) {
      const ps = processor._presentState;
      let pass = ps.activePassKind === 'render' && ps.activePass ? ps.activePass : processor._ensurePresentRenderPass(ps.activePipelineId);
      if (!pass) return;
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const isIndirect = indirectBuffer !== null;
      const count = isIndirect ? 1 : isIndexed ? cmd.indexCount : cmd.vertexCount;
      const instanceCount = isIndirect ? 1 : cmd.instanceCount;
      if (!ps.activePipelineMeta || ps.activePipelineMeta.isFallback) processor._maybeSpecializeFallbackPipeline(pass, count, instanceCount);
      const activePipelineId = ps.activePipelineId;
      const pipeMeta =
        activePipelineId !== null
          ? ps.activePipelineMeta !== undefined
            ? ps.activePipelineMeta
            : processor._pipelineMeta.get(activePipelineId) || null
          : null;
      if (pipeMeta && pipeMeta.isMeshDraw && ps.lastMeshStageSkipped) {
        processor._pendingAsyncPipelineSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        return;
      }
      let activePipeline =
        activePipelineId !== null
          ? ps.activePipeline || processor.pipelines.get(activePipelineId) || null
          : null;
      if (
        activePipelineId !== null &&
        ps.specializedActiveKey === null &&
        ps.activePassFormats &&
        (ps.activePipelinePassPending ||
          ps.activePipelinePassIncompatible ||
          ps.activePipelinePassFormatsChecked !== ps.activePassFormats)
      ) {
        const basePipe = processor.pipelines.get(activePipelineId) || activePipeline || null;
        if (basePipe) {
          const compatRes = this._resolvePassCompatibleRenderPipeline(processor, activePipelineId, basePipe, rsExt, this._scratchPassCompatResult);
          ps.activePipelinePassFormatsChecked = ps.activePassFormats;
          if (compatRes.status === 'pending') {
            ps.activePipelinePassPending = true; ps.activePipelinePassIncompatible = false; ps.activePipeline = null;
            const ck = compatRes.cacheKey || (compatRes.variantKey ? `pass-compat:${compatRes.variantKey}` : null), pcc = !ck ? processor._passCompatibleRenderPipelines : null, pKeys = pcc && pcc.byPipelineId ? pcc.byPipelineId.get(activePipelineId) : null;
            let promoted = Boolean(ck && (this._promotePendingAsyncPipeline(processor, ck, 'render'), true));
            if (!promoted && pKeys && pcc.pendingPassCompatiblePipelines) { for (const vk of pKeys) if (pcc.pendingPassCompatiblePipelines.has(vk)) { this._promotePendingAsyncPipeline(processor, `pass-compat:${vk}`, 'render'); promoted = true; } }
            if (!promoted) this._promotePendingAsyncPipeline(processor, activePipelineId, 'render');
            processor._pendingAsyncPipelineSkips += 1; return;
          }
          if (compatRes.status === 'incompatible' || !compatRes.pipeline) {
            ps.activePipelinePassPending = false;
            ps.activePipelinePassIncompatible = true;
            ps.activePipeline = null;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            return;
          }
          ps.activePipelinePassPending = false;
          ps.activePipelinePassIncompatible = false;
          const activePassState = processor._activePassState || null;
          if (
            compatRes.pipeline !== ps.activePipeline ||
            (activePassState && activePassState.pipeline !== compatRes.pipeline)
          ) {
            try {
              if (typeof processor._passSetPipeline === 'function') {
                processor._passSetPipeline(pass, compatRes.pipeline);
              }
              ps.activePipeline = compatRes.pipeline;
              activePipeline = compatRes.pipeline;
              ps.autoLayoutBoundGroupsMask = 0;
            } catch (err) {
              ps.activePipeline = null;
              processor._recordOpValidationError('SetPipeline', err);
              return;
            }
          }
        }
      }
      if (
        activePipeline &&
        activePipeline.destroyed !== true &&
        ps.specializedActiveKey === null &&
        processor._activePassState &&
        processor._activePassState.pipeline !== activePipeline &&
        typeof processor._passSetPipeline === 'function'
      ) {
        try {
          processor._passSetPipeline(pass, activePipeline);
          ps.activePipeline = activePipeline;
        } catch (err) {
          ps.activePipeline = null;
          processor._recordOpValidationError('SetPipeline', err);
          return;
        }
      }
      const requireBoundRenderPipeline = Boolean(
        (typeof GPUDevice !== 'undefined' && processor.device instanceof GPUDevice) ||
          this._inCoalescedPresent ||
          rsExt !== null ||
          ps.activeRenderPassDesc !== null ||
          (processor.pipelines && processor.pipelines.size > 0) ||
          (processor._pipelineMeta && processor._pipelineMeta.size > 0)
      );
      if (requireBoundRenderPipeline && activePipelineId === null && ps.specializedActiveKey === null) {
        this._noPipelineDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(null, true, 0);
        }
        return;
      }
      if (activePipelineId !== null && !activePipeline && ps.specializedActiveKey === null) {
        if (ps.activePipelinePassPending || processor.isAsyncPipelinePending(activePipelineId)) {
          // #2419 ?pipelineWaitMs (present_pipeline_wait.js): build a swapchain pass's pipeline now and re-run the draw.
          if (processor._presentPipelineWait && processor._presentPipelineWait.tryResolve(processor, ps, activePipelineId)) { ps.activePipelinePassFormatsChecked = null; return this._executePresentRenderDrawInner(processor, drawOpName, cmd, isIndexed, indirectBuffer); }
          // W103 / #2419 / #663: still compiling; immediately promote actively-drawn render
          // pipeline to CRITICAL/DEMAND priority (zero-alloc) so it preempts queued compiles.
          this._promotePendingAsyncPipeline(processor, activePipelineId, 'render');
          processor._pendingAsyncPipelineSkips += 1;
          return;
        }
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        processor._recordOpValidationError(
          drawOpName,
          `skipped draw: render pipeline ${activePipelineId} is unavailable`
        );
        return;
      }
      const drawWatermarkHit = Boolean(fastPathMod ? fastPathMod.isRenderDrawWatermarkValidFast(processor, ps, pass, activePipelineId, activePipeline, isRenderDrawWatermarkValid) : isRenderDrawWatermarkValid && isRenderDrawWatermarkValid(processor, ps, pass, activePipelineId, activePipeline));
      if (!drawWatermarkHit) {
        if (!this._ensureAutoLayoutGroupsBound(processor, pass, false, rsExt, true)) {
          this._overLimitDrawSkips += 1;
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
          return;
        }
        if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, false, rsExt, true)) {
          this._bglMismatchDrawSkips += 1;
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
          return;
        }
      }
      if (isIndexed && !isIndirect && processor._activePassState) {
        const ib = processor._activePassState.indexBuffer;
        if (ib && ib.valid) {
          if (!ib.buffer || ib.buffer.destroyed === true) {
            this._indexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName}: bound index buffer is destroyed`
            );
            return;
          }
          if (pipeMeta && pipeMeta.stripIndexFormat && ib.format !== pipeMeta.stripIndexFormat) {
            this._indexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName}: stripIndexFormat '${pipeMeta.stripIndexFormat}' does not match bound index buffer format '${ib.format}'`
            );
            return;
          }
          if (typeof ib.buffer.size === 'number' && Number.isFinite(ib.buffer.size)) {
            const elemBytes = ib.format === 'uint32' ? 4 : 2;
            const ibOff = typeof ib.offset === 'number' && ib.offset >= 0 ? ib.offset : 0;
            const availFromBuf = Math.max(0, ib.buffer.size - ibOff);
            const effectiveIbSize =
              typeof ib.size === 'number' && Number.isFinite(ib.size) && ib.size >= 0
                ? Math.min(ib.size, availFromBuf)
                : availFromBuf;
            const requiredIbBytes = (cmd.firstIndex + cmd.indexCount) * elemBytes;
            if (requiredIbBytes > effectiveIbSize) {
              this._indexBufferValidationSkips += 1;
              processor._skippedDrawCount += 1;
              if (processor._diagnosticsTracker) {
                processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
              }
              processor._recordOpValidationError(
                drawOpName,
                `skipped ${drawOpName}: index range [${cmd.firstIndex}, ${cmd.firstIndex + cmd.indexCount}) (${requiredIbBytes}B) exceeds bound index buffer size ${effectiveIbSize}B`
              );
              return;
            }
          }
        }
      }
      if (
        ps.specializedActiveKey === null &&
        pipeMeta &&
        Array.isArray(pipeMeta.vertexSlotMeta) &&
        pipeMeta.vertexSlotMeta.length > 0 &&
        processor._activePassState
      ) {
        const aps = processor._activePassState;
        const vSlots = pipeMeta.vertexSlotMeta;
        const requireBoundVertexSlots = Boolean(
          this._everSawSetVertexBuffer ||
            (typeof GPUDevice !== 'undefined' && processor.device instanceof GPUDevice) ||
            (processor.device && typeof processor.device.pushErrorScope === 'function')
        );
        for (let vi = 0; vi < vSlots.length; vi += 1) {
          const sm = vSlots[vi];
          if (!sm) continue;
          const slotIdx = sm.slot;
          const vbEntry =
            slotIdx >= 0 && slotIdx < 8
              ? aps.vertexBuffers[slotIdx]
              : aps.extraVertexBuffers
                ? aps.extraVertexBuffers.get(slotIdx)
                : null;
          const isDestroyed = Boolean(vbEntry && vbEntry.buffer && vbEntry.buffer.destroyed === true);
          const isMissing = !vbEntry || !vbEntry.valid || !vbEntry.buffer;
          if (isDestroyed || (isMissing && requireBoundVertexSlots)) {
            this._vertexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName} on pipeline ${activePipelineId}: required vertex buffer slot ${slotIdx} is unbound or destroyed`
            );
            return;
          }
        }
      }
      const group0Entry = ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
      if (!drawWatermarkHit) {
      if (
        (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
        (group0Entry && group0Entry.overLimits === true && !group0Entry.bindGroup)
      ) {
        this._overLimitDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        return;
      }
      const activeBg0 =
        (ps.activeGroupBindGroups && ps.activeGroupBindGroups[0]) ||
        (processor._activePassState && processor._activePassState.bindGroups && processor._activePassState.bindGroups[0]) ||
        null;
      const hasLiveGroup0 = Boolean(
        (group0Entry && group0Entry.bindGroup) ||
          (activeBg0 && activeBg0 !== SENTINEL_BOUND_BIND_GROUP && activeBg0.destroyed !== true)
      );
      if (pipeMeta && pipeMeta.expectsGroup0 && !hasLiveGroup0) {
        processor._unboundBindGroupCount += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        processor._recordOpValidationError(drawOpName, `skipped draw on pipeline ${activePipelineId}: expected @group(0) bind group is not bound`);
        return;
      }
      if (requireBoundRenderPipeline && ps.specializedActiveKey === null && processor._activePassState && !processor._activePassState.pipeline) {
        this._noPipelineDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        return;
      }
      if (ps.pendingRenderPass && lazyPassMod) {
        pass = lazyPassMod.materializeLazyRenderPassForDraw(this, processor, rsExt, deps, fastPathMod);
        if (!pass) return;
      }
      const syncedPass = this._prepareRenderDrawPassSyncAndAliases(processor);
      if (syncedPass) pass = syncedPass;
      this._flushDeferredRenderBindGroups(processor, pass, rsExt);
      // Hard pre-draw @group(0) verification: guarantee slot 0 is physically bound on `pass`
      // before Draw / DrawIndexed / DrawIndirect / DrawIndexedIndirect, or cleanly skip if
      // the active render pipeline expects @group(0) and no compatible bind group is available.
      if (processor._activePassState && !processor._activePassState.bindGroups[0]) {
        const bg0 = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[0] : null;
        const activePipeForCheck =
          activePipeline ||
          (activePipelineId !== null
            ? ps.activePipeline || (processor.pipelines ? processor.pipelines.get(activePipelineId) || null : null)
            : null);
        const bgCodec = resolveBindGroupCodec();
        const isAutoForCheck = Boolean(
          bgCodec &&
            typeof bgCodec.isPipelineAutoLayout === 'function' &&
            activePipeForCheck &&
            bgCodec.isPipelineAutoLayout(rsExt, false, activePipelineId, activePipeForCheck)
        );
        const plMetaForCheck =
          !isAutoForCheck && activePipelineId !== null && rsExt
            ? this._resolveExplicitPipelineLayoutMeta(processor, false, activePipelineId, rsExt)
            : null;
        if (
          bg0 &&
          bg0 !== SENTINEL_BOUND_BIND_GROUP &&
          bg0.destroyed !== true &&
          ps.specializedActiveKey === null
        ) {
          let bg0Compat = false;
          if (isAutoForCheck) {
            bg0Compat = Boolean(
              bg0._remappedForPipeline === activePipeForCheck ||
                bg0._v1DirectForPipeline === activePipeForCheck
            );
          } else {
            bg0Compat = Boolean(!bg0._remappedForPipeline && !bg0._aliasDesc);
            if (
              bg0Compat &&
              plMetaForCheck &&
              Array.isArray(plMetaForCheck.groupBglIds) &&
              plMetaForCheck.groupBglIds[0] > 0
            ) {
              const g0Id = ps.activeGroupIds ? ps.activeGroupIds[0] : 0;
              const g0Desc =
                (ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
                (rsExt && rsExt.bindGroupDescriptors && g0Id > 0
                  ? rsExt.bindGroupDescriptors.get(g0Id) || null
                  : null);
              const actualBglId = g0Desc && typeof g0Desc.layoutId === 'number' ? g0Desc.layoutId : 0;
              if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, plMetaForCheck.groupBglIds[0])) {
                bg0Compat = false;
              }
            }
          }
          if (bg0Compat) {
            const isAutoRemapped0 = Boolean(bg0._aliasDesc || bg0._remappedForPipeline);
            let dyn0 = isAutoRemapped0
              ? null
              : ps.activeGroupDynamicOffsets
                ? ps.activeGroupDynamicOffsets[0]
                : null;
            if (!isAutoRemapped0 && dyn0 && dyn0.length > 0) {
              const g0Id = ps.activeGroupIds ? ps.activeGroupIds[0] : 0;
              const g0Desc =
                (ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
                (rsExt && rsExt.bindGroupDescriptors && g0Id > 0
                  ? rsExt.bindGroupDescriptors.get(g0Id) || null
                  : null);
              if (g0Desc && g0Desc.dynamicSlotMeta) {
                dyn0 = this._sanitizeDynamicOffsetsForGroup(
                  processor,
                  rsExt,
                  g0Id,
                  g0Desc,
                  dyn0,
                  SKIP_TELEMETRY_SANITIZE_OPTS
                );
              }
            }
            try {
              processor._passSetBindGroup(pass, 0, bg0, dyn0);
              if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                rsExt._recordPassBindGroup(pass, 0, bg0, dyn0, 'render');
              }
            } catch (err) {
              processor._recordOpValidationError('SetBindGroup', err);
            }
          }
        }
        if (
          !processor._activePassState.bindGroups[0] &&
          requireBoundRenderPipeline &&
          ps.specializedActiveKey === null
        ) {
          const autoMeta =
            rsExt && rsExt.renderPipelineAutoLayoutMeta && activePipelineId !== null
              ? rsExt.renderPipelineAutoLayoutMeta.get(activePipelineId) || null
              : null;
          const autoExpectsG0 = Boolean(
            autoMeta &&
              autoMeta.expectsGroup0 !== false &&
              (autoMeta.expectsGroup0 === true ||
                !Array.isArray(autoMeta.wgslBindings) ||
                autoMeta.wgslBindings.length > 0 ||
                (autoMeta._wgslBindingsByGroup instanceof Map &&
                  Array.isArray(autoMeta._wgslBindingsByGroup.get(0)) &&
                  autoMeta._wgslBindingsByGroup.get(0).length > 0))
          );
          const explicitExpectsG0 = Boolean(
            plMetaForCheck &&
              Array.isArray(plMetaForCheck.groupBglIds) &&
              plMetaForCheck.groupBglIds[0] > 0
          );
          const expectsG0 = Boolean(
            (pipeMeta && pipeMeta.expectsGroup0) || explicitExpectsG0 || autoExpectsG0
          );
          if (expectsG0) {
            processor._unboundBindGroupCount += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName} on pipeline ${activePipelineId}: @group(0) bind group is not bound on active render pass`
            );
            return;
          }
        }
      }
      this._recordDrawPassResourceUsages(processor, populateActiveAliasGroupDescs(ps), this._lastRenderDrawAliasApplied);
      }
      try {
        if (isIndirect) {
          if (isIndexed) {
            pass.drawIndexedIndirect(indirectBuffer, cmd.offset);
          } else {
            pass.drawIndirect(indirectBuffer, cmd.offset);
          }
          const vp = (this._visualProbe && this._visualProbe.enabled) ? this._visualProbe : (processor._visualProbe && processor._visualProbe.enabled) ? processor._visualProbe : null;
          if (vp && typeof vp.noteIndirectDraw === 'function') vp.noteIndirectDraw(isIndexed ? 'drawIndexedIndirect' : 'drawIndirect', activePipelineId, indirectBuffer, cmd.offset, ps, processor);
        } else if (isIndexed) {
          pass.drawIndexed(
            cmd.indexCount,
            cmd.instanceCount,
            cmd.firstIndex,
            cmd.baseVertex,
            cmd.firstInstance
          );
        } else {
          pass.draw(cmd.vertexCount, cmd.instanceCount, cmd.firstVertex, cmd.firstInstance);
        }
      } catch (err) {
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        if (/\b(?:group|bind\s*group)\b/i.test(String(err))) {
          processor._unboundBindGroupCount += 1;
        }
        processor._recordOpValidationError(drawOpName, err);
        return;
      }
      processor._drawCallCount += 1;
      processor._frameDrawsThisFrame += 1;
      if (ps) {
        ps.chunkDrawCount = (ps.chunkDrawCount || 0) + 1;
      }
      if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDraw(activePipelineId);
      if (!drawWatermarkHit) {
        if (ps.specializedActiveKey === null && activePipelineId !== null) {
          this._noteSampleTypeHintsForActivePass(processor, false, activePipelineId, rsExt);
        }
        if (fastPathMod) fastPathMod.stampRenderDrawWatermarkFast(processor, ps, pass, activePipelineId, activePipeline, stampRenderDrawWatermark, detectPotentialPassAliasMask, hasRenderAttachmentTextureConflictSafe, populateActiveAliasGroupDescs);
        else if (stampRenderDrawWatermark) stampRenderDrawWatermark(processor, ps, pass, activePipelineId, activePipeline);
      }
      if (
        processor._diagnosticsTracker &&
        typeof processor._diagnosticsTracker.recordDraw === 'function' &&
        activePipelineId !== null
      ) {
        const g0Id =
          group0Entry && typeof group0Entry.bindGroupId === 'number' ? group0Entry.bindGroupId : 0;
        let g0Flags =
          g0Id > 0 && typeof processor._diagnosticsTracker.getBindGroupFlags === 'function'
            ? processor._diagnosticsTracker.getBindGroupFlags(g0Id) || 0
            : 0;
        if (group0Entry && group0Entry.bindGroup) {
          if (group0Entry.bindGroup._hasDummyBindings) g0Flags |= 1;
          if (group0Entry.bindGroup._hasZeroPadCbv) g0Flags |= 2;
        }
        processor._diagnosticsTracker.recordDraw(activePipelineId, false, g0Flags);
      }
      const isClearPipe = Boolean(pipeMeta && pipeMeta.isClear === true);
      if (pipeMeta && pipeMeta.isRealPack && ps.specializedActiveKey === null) {
        processor._realPackDrawCount += 1;
        processor._frameRealPackDrawsThisFrame += 1;
      } else if (
        (pipeMeta && (pipeMeta.isFallback || pipeMeta.usesFallbackShader)) ||
        ps.specializedActiveKey !== null
      ) {
        processor._fallbackDrawCount += 1;
        processor._frameFallbackDrawsThisFrame += 1;
      }
      if (!isClearPipe) {
        processor._frameNonClearDrawsThisFrame += 1;
      }
    };

    function resolveGroupSampleTypeDummies(bg, desc) {
      if (bg && bg._remappedForPipeline) {
        return bg._sampleTypeDummies && bg._sampleTypeDummies.length > 0
          ? bg._sampleTypeDummies
          : null;
      }
      if (bg) {
        if (bg._sampleTypeDummies && bg._sampleTypeDummies.length > 0) return bg._sampleTypeDummies;
        if (
          bg._aliasDesc &&
          bg._aliasDesc.sampleTypeDummies &&
          bg._aliasDesc.sampleTypeDummies.length > 0
        ) {
          return bg._aliasDesc.sampleTypeDummies;
        }
      }
      return desc && desc.sampleTypeDummies && desc.sampleTypeDummies.length > 0
        ? desc.sampleTypeDummies
        : null;
    }

    function resolveGroupSampleTypeReverseMismatches(bg, desc) {
      if (bg) {
        if (bg._sampleTypeReverseMismatches && bg._sampleTypeReverseMismatches.length > 0) {
          return bg._sampleTypeReverseMismatches;
        }
        if (
          bg._aliasDesc &&
          bg._aliasDesc.sampleTypeReverseMismatches &&
          bg._aliasDesc.sampleTypeReverseMismatches.length > 0
        ) {
          return bg._aliasDesc.sampleTypeReverseMismatches;
        }
      }
      return desc && desc.sampleTypeReverseMismatches && desc.sampleTypeReverseMismatches.length > 0
        ? desc.sampleTypeReverseMismatches
        : null;
    }

    TargetProto._noteSampleTypeHintsForActivePass = function _noteSampleTypeHintsForActivePass(processor, isCompute, pipelineId, rsExt) {
      if (!rsExt || pipelineId === null || pipelineId === undefined) return;
      const hints =
        rsExt.sampleTypeHints ||
        (typeof rsExt.getSampleTypeHints === 'function' ? rsExt.getSampleTypeHints() : null);
      if (!hints) return;
      const canNoteDummies =
        typeof hints.noteFromBindGroup === 'function' && hints.size < hints.maxHints;
      const canNoteNonInt = typeof hints.noteNonIntegerFromBindGroup === 'function';
      if (!canNoteDummies && !canNoteNonInt) return;
      const ps = processor._presentState;
      if (!ps) return;
      const bgs = ps.activeGroupBindGroups;
      const rawDescs = ps.activeGroupDescs;
      const activeIds = ps.activeGroupIds;
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      if (!bgs && !rawDescs && !passBgs) return;
      const autoMask = ps.autoLayoutBoundGroupsMask || 0;
      const descMap = rsExt.bindGroupDescriptors || null;

      // Zero-alloc hot-path fast scan: exit immediately when no active group has dummies or reverse mismatches.
      let anyWork = false;
      for (let g = 0; g < 4; g += 1) {
        const bg = (passBgs && passBgs[g]) || (bgs && bgs[g]) || null;
        if (!bg && (autoMask & (1 << g)) !== 0) continue;
        const desc =
          (rawDescs && rawDescs[g]) ||
          (descMap && activeIds && activeIds[g] > 0 ? descMap.get(activeIds[g]) || null : null);
        if (
          (canNoteDummies && resolveGroupSampleTypeDummies(bg, desc) !== null) ||
          (canNoteNonInt && resolveGroupSampleTypeReverseMismatches(bg, desc) !== null)
        ) {
          anyWork = true;
          break;
        }
      }
      if (!anyWork) return;

      const stageInfo = this._scratchSampleTypeStageInfo;
      const shaderModules = processor.shaderModules || null;
      const diagTracker = processor._diagnosticsTracker || null;
      if (isCompute) {
        let csHash = null;
        let csShift = 0;
        const cMeta =
          (rsExt.computePipelineMeta ? rsExt.computePipelineMeta.get(pipelineId) || null : null) ||
          (processor._computePipelineMeta ? processor._computePipelineMeta.get(pipelineId) || null : null);
        if (cMeta) {
          if (cMeta.csHash) csHash = cMeta.csHash;
          if (typeof cMeta.csGroup0Shift === 'number' && cMeta.csGroup0Shift > 0) {
            csShift = cMeta.csGroup0Shift;
          } else if (typeof cMeta.group0Shift === 'number' && cMeta.group0Shift > 0) {
            csShift = cMeta.group0Shift;
          }
          const csShaderId = cMeta.csId || cMeta.csShaderId || 0;
          if ((!csHash || csShift === 0) && csShaderId && shaderModules) {
            const csMod = shaderModules.get(csShaderId) || null;
            if (csMod) {
              if (!csHash) csHash = csMod.resolvedHash || csMod.requestedHash || csMod.hashHex || null;
              if (csShift === 0) {
                const s = csMod.group0Shift || csMod.group0_binding_shift || 0;
                if (typeof s === 'number' && s > 0) csShift = s;
              }
            }
          }
        }
        if (!csHash && diagTracker && diagTracker._computePipelines) {
          const diagRec = diagTracker._computePipelines.get(pipelineId) || null;
          if (diagRec && diagRec.csHash) csHash = diagRec.csHash;
        }
        if (!csHash) return;
        stageInfo.isCompute = true;
        stageInfo.csHash = csHash;
        stageInfo.csGroup0Shift = csShift;
        stageInfo.vsHash = null;
        stageInfo.fsHash = null;
        stageInfo.vsGroup0Shift = 0;
        stageInfo.fsGroup0Shift = 0;
      } else {
        let vsHash = null;
        let fsHash = null;
        let vsShift = 0;
        let fsShift = 0;
        const pMeta = processor._pipelineMeta ? processor._pipelineMeta.get(pipelineId) || null : null;
        if (pMeta) {
          if (pMeta.vsHash) vsHash = pMeta.vsHash;
          if (pMeta.fsHash) fsHash = pMeta.fsHash;
          if (typeof pMeta.vsGroup0Shift === 'number' && pMeta.vsGroup0Shift > 0) vsShift = pMeta.vsGroup0Shift;
          if (pMeta.layoutId && rsExt.pipelineLayoutMeta) {
            const layoutMeta = rsExt.pipelineLayoutMeta.get(pMeta.layoutId) || null;
            if (layoutMeta && typeof layoutMeta.fsGroup0Shift === 'number' && layoutMeta.fsGroup0Shift > 0) {
              fsShift = layoutMeta.fsGroup0Shift;
            }
          }
          if (fsShift === 0 && typeof pMeta.fsGroup0Shift === 'number' && pMeta.fsGroup0Shift > 0) {
            fsShift = pMeta.fsGroup0Shift;
          }
          const vsShaderId = pMeta.vsShaderId || pMeta.vsId || 0;
          const fsShaderId = pMeta.fsShaderId || pMeta.fsId || 0;
          if (shaderModules) {
            if ((!vsHash || vsShift === 0) && vsShaderId) {
              const vsMod = shaderModules.get(vsShaderId) || null;
              if (vsMod) {
                if (!vsHash) vsHash = vsMod.resolvedHash || vsMod.requestedHash || vsMod.hashHex || null;
                if (vsShift === 0) {
                  const s = vsMod.group0Shift || vsMod.group0_binding_shift || 0;
                  if (typeof s === 'number' && s > 0) vsShift = s;
                }
              }
            }
            if ((!fsHash || fsShift === 0) && fsShaderId) {
              const fsMod = shaderModules.get(fsShaderId) || null;
              if (fsMod) {
                if (!fsHash) fsHash = fsMod.resolvedHash || fsMod.requestedHash || fsMod.hashHex || null;
                if (fsShift === 0) {
                  const s = fsMod.fsGroup0Shift || fsMod.group0Shift || fsMod.group0_binding_shift || 0;
                  if (typeof s === 'number' && s > 0) fsShift = s;
                }
              }
            }
          }
        }
        if ((!vsHash || !fsHash) && diagTracker && diagTracker._renderPipelines) {
          const diagRec = diagTracker._renderPipelines.get(pipelineId) || null;
          if (diagRec) {
            if (!vsHash && diagRec.vsHash) vsHash = diagRec.vsHash;
            if (!fsHash && diagRec.fsHash) fsHash = diagRec.fsHash;
          }
        }
        if (!vsHash && !fsHash) return;
        stageInfo.isCompute = false;
        stageInfo.csHash = null;
        stageInfo.csGroup0Shift = 0;
        stageInfo.vsHash = vsHash;
        stageInfo.fsHash = fsHash;
        stageInfo.vsGroup0Shift = vsShift;
        stageInfo.fsGroup0Shift = fsShift;
      }

      for (let g = 0; g < 4; g += 1) {
        const bg = (passBgs && passBgs[g]) || (bgs && bgs[g]) || null;
        if (!bg && (autoMask & (1 << g)) !== 0) continue;
        const desc =
          (rawDescs && rawDescs[g]) ||
          (descMap && activeIds && activeIds[g] > 0 ? descMap.get(activeIds[g]) || null : null);
        if (canNoteNonInt) {
          const reverseMismatches = resolveGroupSampleTypeReverseMismatches(bg, desc);
          if (reverseMismatches !== null) {
            hints.noteNonIntegerFromBindGroup(reverseMismatches, g, stageInfo);
          }
        }
        if (canNoteDummies && hints.size < hints.maxHints) {
          const dummies = resolveGroupSampleTypeDummies(bg, desc);
          if (dummies !== null) {
            hints.noteFromBindGroup(dummies, g, stageInfo);
          }
        }
      }
    };

    TargetProto.ensurePresentFrameDrawSummary = function ensurePresentFrameDrawSummary(processor) {
      const ps = processor._presentState;
      if (ps.cachedFrameSummary !== null) {
        return ps.cachedFrameSummary;
      }
      let rawSummary = null;
      if (processor.drawExecutor && typeof processor.drawExecutor.getFrameDrawSummary === 'function') {
        try {
          rawSummary = processor.drawExecutor.getFrameDrawSummary(processor._frameDrawSummaryOpts);
        } catch (_) {
          rawSummary = processor.drawExecutor.getFrameDrawSummary();
        }
      }
      const summary = processor._frameSummaryScratch;
      if (rawSummary && typeof rawSummary === 'object') {
        summary.hasNonClearDraw =
          Boolean(rawSummary.hasNonClearDraw === true) ||
          processor._frameNonClearDrawsThisFrame > 0;
        summary.realPackDrawsThisFrame =
          toNonNegativeInt(rawSummary.realPackDrawsThisFrame, 0) +
          processor._frameRealPackDrawsThisFrame;
        summary.fallbackDrawsThisFrame =
          toNonNegativeInt(rawSummary.fallbackDrawsThisFrame, 0) +
          processor._frameFallbackDrawsThisFrame;
        summary.drawsThisFrame =
          toNonNegativeInt(rawSummary.drawsThisFrame, 0) + processor._frameDrawsThisFrame;
      } else {
        summary.hasNonClearDraw = processor._frameNonClearDrawsThisFrame > 0;
        summary.realPackDrawsThisFrame = processor._frameRealPackDrawsThisFrame;
        summary.fallbackDrawsThisFrame = processor._frameFallbackDrawsThisFrame;
        summary.drawsThisFrame = processor._frameDrawsThisFrame;
      }
      ps.cachedFrameSummary = summary;
      return summary;
    };

    const MAX_VISUAL_PROBE_FRAME_PASSES = 2048;

    TargetProto._flushVisualProbeActivePass = function _flushVisualProbeActivePass() {
      const rec = this._visualProbePass;
      if (!rec) return;
      this._visualProbePass = null;
      if (!Array.isArray(this._visualProbeFramePasses)) {
        this._visualProbeFramePasses = [];
      }
      if (this._visualProbeFramePasses.length < MAX_VISUAL_PROBE_FRAME_PASSES) {
        this._visualProbeFramePasses.push(rec);
      }
    };

    TargetProto._beginVisualProbeRenderPass = function _beginVisualProbeRenderPass(
      processor,
      isSwapchain,
      descriptor,
      swapFmt,
      swapLoadOp
    ) {
      this._flushVisualProbeActivePass();
      const recordedCount = Array.isArray(this._visualProbeFramePasses)
        ? this._visualProbeFramePasses.length
        : 0;
      if (recordedCount >= MAX_VISUAL_PROBE_FRAME_PASSES) {
        return;
      }
      const ps = processor._presentState;
      const colorTargets = [];
      let depthTarget = null;
      if (isSwapchain) {
        colorTargets.push({
          id: 'swapchain',
          format: swapFmt || 'bgra8unorm',
          width: ((ps.swapchainTexture && ps.swapchainTexture.width) || processor._viewportWidth || 0) | 0,
          height: ((ps.swapchainTexture && ps.swapchainTexture.height) || processor._viewportHeight || 0) | 0,
          loadOp: swapLoadOp || 'load',
          storeOp: 'store',
        });
      } else if (descriptor && typeof descriptor === 'object') {
        const activeAtts = Array.isArray(ps.activeRenderPassAttachments) ? ps.activeRenderPassAttachments : [];
        const tpExt =
          typeof processor._getTexturePacketsExtension === 'function'
            ? processor._getTexturePacketsExtension()
            : null;
        const tpMeta = tpExt && tpExt._textureMeta ? tpExt._textureMeta : null;
        const procMeta = processor._textureMeta || null;
        const resolveAtt = (att, isColor, slotHint, fallbackId) => {
          const texId =
            Number.isInteger(att.textureId) && att.textureId > 0
              ? att.textureId
              : att.view && Number.isInteger(att.view.textureId) && att.view.textureId > 0
                ? att.view.textureId
                : slotHint && Number.isInteger(slotHint.textureId) && slotHint.textureId > 0
                  ? slotHint.textureId
                  : 0;
          const texObj = (att.view && att.view.texture) || (slotHint && slotHint.texture) || (texId > 0 && processor.textures ? processor.textures.get(texId) : null);
          const tm = texId > 0 ? (tpMeta && tpMeta.get(texId)) || (procMeta && procMeta.get(texId)) || null : null;
          const out = {
            id: texId === 0xffffffff ? 'swapchain' : texId > 0 ? texId : fallbackId,
            format: (slotHint && slotHint.format) || (tm && tm.format) || (texObj && texObj.format) || undefined,
            width: (((slotHint && slotHint.width) || (tm && tm.width) || (texObj && texObj.width) || 0) | 0),
            height: (((slotHint && slotHint.height) || (tm && tm.height) || (texObj && texObj.height) || 0) | 0),
          };
          if (isColor) {
            if (typeof att.loadOp === 'string') out.loadOp = att.loadOp;
            if (typeof att.storeOp === 'string') out.storeOp = att.storeOp;
          } else {
            if (typeof att.depthLoadOp === 'string') out.depthLoadOp = att.depthLoadOp;
            if (typeof att.depthStoreOp === 'string') out.depthStoreOp = att.depthStoreOp;
          }
          return out;
        };
        const rawColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : [];
        let colorAttCursor = 0;
        for (let i = 0; i < rawColors.length; i += 1) {
          const att = rawColors[i];
          if (!att || !att.view) continue;
          let slotHint = null;
          while (colorAttCursor < activeAtts.length) {
            const cand = activeAtts[colorAttCursor++];
            if (cand && cand.isColor) { slotHint = cand; break; }
          }
          colorTargets.push(resolveAtt(att, true, slotHint, i));
        }
        const dsAtt = descriptor.depthStencilAttachment;
        if (dsAtt && dsAtt.view) {
          let depthSlot = null;
          for (let i = 0; i < activeAtts.length; i += 1) {
            if (activeAtts[i] && !activeAtts[i].isColor) { depthSlot = activeAtts[i]; break; }
          }
          depthTarget = resolveAtt(dsAtt, false, depthSlot, 'depth');
        }
      }
      this._visualProbePass = {
        passIdx: recordedCount,
        colorTargets,
        depthTarget,
        drawCount: 0,
        drawnCount: 0,
        skippedCount: 0,
        viewport: null,
        depthCompare: null,
        depthWriteEnabled: null,
        cullMode: null,
        topology: null,
        vertexShaderHash: null,
        fragmentShaderHash: null,
        _hasDrawnPipeline: false,
      };
    };

    TargetProto._recordVisualProbeDrawOutcome = function _recordVisualProbeDrawOutcome(
      processor,
      wasDrawn,
      pipelineIdOverride = null
    ) {
      const rec = this._visualProbePass;
      if (!rec) return;
      rec.drawCount += 1;
      if (wasDrawn) rec.drawnCount += 1;
      else rec.skippedCount += 1;

      const ps = processor._presentState;
      const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
      const rsPs = rsExt && rsExt._passState ? rsExt._passState : null;
      const apsVp = processor._activePassState && processor._activePassState.viewport ? processor._activePassState.viewport : null;
      const preferUpdate = wasDrawn && !rec._hasDrawnPipeline;
      if (rsPs && rsPs.hasViewport && (rec.viewport === null || preferUpdate)) {
        rec.viewport = { x: rsPs.vpX, y: rsPs.vpY, width: rsPs.vpW, height: rsPs.vpH, minDepth: rsPs.vpMinD, maxDepth: rsPs.vpMaxD };
      } else if (apsVp && apsVp.valid && (rec.viewport === null || preferUpdate)) {
        rec.viewport = { x: apsVp.x, y: apsVp.y, width: apsVp.w, height: apsVp.h, minDepth: apsVp.minDepth, maxDepth: apsVp.maxDepth };
      } else if (rec.viewport === null) {
        const t0 = (rec.colorTargets && rec.colorTargets[0]) || rec.depthTarget || null;
        const vw = (t0 && t0.width > 0 ? t0.width : processor._viewportWidth) || 0;
        const vh = (t0 && t0.height > 0 ? t0.height : processor._viewportHeight) || 0;
        if (vw > 0 && vh > 0) {
          rec.viewport = { x: 0, y: 0, width: vw, height: vh, minDepth: 0, maxDepth: 1 };
        }
      }

      const activePipelineId =
        pipelineIdOverride !== undefined && pipelineIdOverride !== null
          ? pipelineIdOverride
          : ps
            ? ps.activePipelineId
            : null;
      if (activePipelineId === null) {
        if (wasDrawn) rec._hasDrawnPipeline = true;
        return;
      }
      const pipeMeta =
        (ps && ps.activePipelineId === activePipelineId ? ps.activePipelineMeta : null) ||
        (processor._pipelineMeta ? processor._pipelineMeta.get(activePipelineId) || null : null);
      const asyncEntry =
        processor.asyncPipelineCache && processor.asyncPipelineCache._entries
          ? processor.asyncPipelineCache._entries.get(activePipelineId) || null
          : null;
      const pendingDesc =
        asyncEntry && asyncEntry.job && asyncEntry.job.descriptor
          ? asyncEntry.job.descriptor
          : asyncEntry && asyncEntry.descriptor
            ? asyncEntry.descriptor
            : null;
      const tpl = (pipeMeta && pipeMeta.descriptorTemplate) || pendingDesc || null;
      const prim = (tpl && tpl.primitive) || (pipeMeta && pipeMeta.primitive) || null;
      const ds = (tpl && tpl.depthStencil) || (pipeMeta && pipeMeta.depthStencil) || null;
      const topology =
        (prim && typeof prim.topology === 'string' ? prim.topology : null) ||
        (pipeMeta && typeof pipeMeta.topology === 'string' ? pipeMeta.topology : null);
      const cullMode =
        (prim && typeof prim.cullMode === 'string' ? prim.cullMode : null) ||
        (pipeMeta && typeof pipeMeta.cullMode === 'string' ? pipeMeta.cullMode : null) ||
        (prim || (pipeMeta && pipeMeta.isV2 === false) ? 'none' : null);
      const depthCompare =
        (ds && typeof ds.depthCompare === 'string' ? ds.depthCompare : null) ||
        (pipeMeta && typeof pipeMeta.depthCompare === 'string' ? pipeMeta.depthCompare : null);
      const depthWriteEnabled =
        ds && typeof ds.depthWriteEnabled === 'boolean'
          ? ds.depthWriteEnabled
          : pipeMeta && typeof pipeMeta.depthWriteEnabled === 'boolean'
            ? pipeMeta.depthWriteEnabled
            : null;
      const shaderModules = processor.shaderModules || null;
      const hashFromMod = (m) =>
        !m ? null : (m.__pg6Shader && m.__pg6Shader.hash) || m.resolvedHash || m.requestedHash || m.hashHex || null;
      const hashFromId = (sid) => (sid && shaderModules ? hashFromMod(shaderModules.get(sid) || null) : null);
      let vsHash = (pipeMeta && (pipeMeta.vertexShaderHash || pipeMeta.vsHash)) || null;
      let fsHash = (pipeMeta && (pipeMeta.fragmentShaderHash || pipeMeta.fsHash)) || null;
      if (!vsHash && pipeMeta && pipeMeta.vsShaderId) vsHash = hashFromId(pipeMeta.vsShaderId);
      if (!fsHash && pipeMeta && pipeMeta.fsShaderId) fsHash = hashFromId(pipeMeta.fsShaderId);
      if ((!vsHash || !fsHash) && rsExt) {
        const pendingTok =
          (rsExt.pendingAsyncRenderPipelines && rsExt.pendingAsyncRenderPipelines.get(activePipelineId)) ||
          (rsExt.pendingAsyncComputePipelines && rsExt.pendingAsyncComputePipelines.get(activePipelineId)) ||
          null;
        if (pendingTok) {
          if (!vsHash) vsHash = hashFromId(pendingTok.shaderIdA || pendingTok._rawShaderIdA || 0);
          if (!fsHash) fsHash = hashFromId(pendingTok.shaderIdB || pendingTok._rawShaderIdB || 0);
        }
      }
      if ((!vsHash || !fsHash) && processor._pendingRangedPipelines) {
        const rangedRec = processor._pendingRangedPipelines.get(activePipelineId) || null;
        if (rangedRec && Array.isArray(rangedRec.shaderIds)) {
          if (!vsHash && rangedRec.shaderIds[0]) vsHash = hashFromId(rangedRec.shaderIds[0]);
          if (!fsHash && rangedRec.shaderIds[1]) fsHash = hashFromId(rangedRec.shaderIds[1]);
        }
      }
      if ((!vsHash || !fsHash) && pendingDesc) {
        if (!vsHash) {
          vsHash =
            pendingDesc.vertexShaderHash || pendingDesc.vsHash ||
            hashFromMod(pendingDesc.vertex && pendingDesc.vertex.module) ||
            hashFromMod(pendingDesc.compute && pendingDesc.compute.module);
        }
        if (!fsHash) {
          fsHash =
            pendingDesc.fragmentShaderHash || pendingDesc.fsHash ||
            hashFromMod(pendingDesc.fragment && pendingDesc.fragment.module);
        }
      }
      const diagTracker = processor._diagnosticsTracker || null;
      if ((!vsHash || !fsHash) && diagTracker && diagTracker._renderPipelines) {
        const diagRec = diagTracker._renderPipelines.get(activePipelineId) || null;
        if (diagRec) {
          if (!vsHash && diagRec.vsHash) vsHash = diagRec.vsHash;
          if (!fsHash && diagRec.fsHash) fsHash = diagRec.fsHash;
        }
      }
      if (topology !== null && (rec.topology === null || preferUpdate)) rec.topology = topology;
      if (cullMode !== null && (rec.cullMode === null || preferUpdate)) rec.cullMode = cullMode;
      if (depthCompare !== null && (rec.depthCompare === null || preferUpdate)) rec.depthCompare = depthCompare;
      if (depthWriteEnabled !== null && (rec.depthWriteEnabled === null || preferUpdate)) rec.depthWriteEnabled = depthWriteEnabled;
      if (vsHash !== null && (rec.vertexShaderHash === null || preferUpdate)) rec.vertexShaderHash = String(vsHash);
      if (fsHash !== null && (rec.fragmentShaderHash === null || preferUpdate)) rec.fragmentShaderHash = String(fsHash);
      if (wasDrawn) rec._hasDrawnPipeline = true;
    };
  }

  const api = {
    installWgpuPassDrawOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassDrawOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
