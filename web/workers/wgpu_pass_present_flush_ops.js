'use strict';

// Present frame flush, pass replay, readback-only flush, and queue submission
// extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassPresentFlushOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuPassPresentFlushOps(TargetProto, deps) {
    const {
      DRAIN_DEFERRED_OPTS_DEFERRED, DRAIN_DEFERRED_OPTS_IMMEDIATE, OVER_LIMIT_BG_META,
      SENTINEL_BOUND_BIND_GROUP, clearFrameGroupBindings, readbackFlushNeedsSwapchain,
      validateBindGroupSlotAndOffsets, submitSingleCommandBuffer, invalidateDrawWatermarks,
      isComputeDispatchWatermarkValid, stampComputeDispatchWatermark, clearCachedPassTargetSize,
      detectPotentialPassAliasMask, populateActiveAliasGroupDescs,
    } = deps;
    const fastPathMod = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassBindGroupFastPath) || (root && root.PlayGta6WgpuPassBindGroupFastPath) || (typeof require === 'function' ? (() => { try { return require('./wgpu_pass_bindgroup_fastpath.js'); } catch (_) { return null; } })() : null);
    const lazyPassMod =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuLazyRenderPass) ||
      (root && root.PlayGta6WgpuLazyRenderPass) ||
      (typeof importScripts === 'function' ? (() => { try { importScripts('./wgpu_lazy_render_pass.js'); return (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuLazyRenderPass) || (root && root.PlayGta6WgpuLazyRenderPass) || null; } catch (_) { return null; } })() : null) ||
      (typeof require === 'function' ? (() => { try { return require('./wgpu_lazy_render_pass.js'); } catch (_) { return null; } })() : null);
    const copyHoistMod =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassCopyHoist) ||
      (root && root.PlayGta6WgpuPassCopyHoist) ||
      (typeof importScripts === 'function' ? (() => { try { importScripts('./wgpu_pass_copy_hoist.js'); return (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuPassCopyHoist) || (root && root.PlayGta6WgpuPassCopyHoist) || null; } catch (_) { return null; } })() : null) ||
      (typeof require === 'function' ? (() => { try { return require('./wgpu_pass_copy_hoist.js'); } catch (_) { return null; } })() : null);

    /**
     * @param {{ readbackOnly?: boolean }} [opts] G66: `readbackOnly` submits the recorded work up to
     *   the last read-back without presenting (no frame accounting, no frame reset), so the staging
     *   maps can start while the title waits on the fence that guards the read-back.
     */
    TargetProto.flushPresent = function flushPresent(processor, opts) {
      const readbackOnly = Boolean(opts && opts.readbackOnly === true);
      const visualProbe =
        this._visualProbe && this._visualProbe.enabled
          ? this._visualProbe
          : processor._visualProbe && processor._visualProbe.enabled
            ? processor._visualProbe
            : null;
      if (visualProbe) {
        this._visualProbePass = null;
      }
      let pendingEncoder = processor._pendingEncoder;
      const hadPendingUploads = processor._hasPendingUploadCommands === true;
      const hadPendingDetile = processor._hasPendingGpuDetile === true;
      const pendingUploadOps = processor._pendingUploadOpCount || 0;
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingGpuDetile = false;
      processor._pendingUploadOpCount = 0;
      if (pendingEncoder) {
        if (
          processor._stagingHelper &&
          typeof processor._stagingHelper.clearPendingEncoderTextureWrites === 'function'
        ) {
          processor._stagingHelper.clearPendingEncoderTextureWrites(pendingEncoder);
        }
        if (
          processor._resourceOps &&
          typeof processor._resourceOps.clearPendingEncoderTextureWrites === 'function'
        ) {
          processor._resourceOps.clearPendingEncoderTextureWrites(processor, pendingEncoder);
        }
        const tpExt =
          typeof processor._getTexturePacketsExtension === 'function'
            ? processor._getTexturePacketsExtension()
            : null;
        if (tpExt && tpExt._pendingStagedTextures && typeof tpExt._pendingStagedTextures.clear === 'function') {
          tpExt._pendingStagedTextures.clear();
        }
        pendingEncoder = this._maybeFlushHeavyPendingEncoderBeforePasses(
          processor,
          pendingEncoder,
          hadPendingUploads,
          hadPendingDetile,
          pendingUploadOps
        );
      }

      const profilePresent = processor._stallProfileActive === true && processor._stallProfileDetailed === true;
      const pStartMs = profilePresent ? processor._getNowMs() : 0;
      const needsSwapchainTarget = !readbackOnly || readbackFlushNeedsSwapchain(processor, processor._passCommands);
      let encoder;
      let activeSwapchain = null;
      let useSwapchainBlitFallback = false;
      let swapchainTexture = null;
      let swapchainView = null;
      let canvasTexture = null;
      let canvasView = null;
      try {
        encoder = pendingEncoder || processor.device.createCommandEncoder();
        if (needsSwapchainTarget) {
          const getTexStartMs = profilePresent ? processor._getNowMs() : 0;
          const presentTarget = processor._presentSurface.acquirePresentTarget(
            processor.ctx,
            processor,
            processor._presentTargetScratch
          );
          if (profilePresent) {
            processor._stallPresentBreakdown.getTexMs += processor._getNowMs() - getTexStartMs;
          }
          activeSwapchain = presentTarget.activeSwapchain;
          useSwapchainBlitFallback = presentTarget.useSwapchainBlitFallback;
          canvasTexture = presentTarget.canvasTexture;
          canvasView = presentTarget.canvasView;
          swapchainTexture = presentTarget.swapchainTexture;
          swapchainView = presentTarget.swapchainView;
        }
      } catch (err) {
        processor._notePresentSubmitFailure(err);
        if (readbackOnly) {
          processor._startRecordedReadbacks(false);
          return;
        }
        if (visualProbe) {
          this._visualProbePass = null;
          this._visualProbeFramePasses = null;
          if (typeof visualProbe.resetIndirect === 'function') visualProbe.resetIndirect();
        }
        processor._drainDeferredGpuDestroys(null, DRAIN_DEFERRED_OPTS_IMMEDIATE);
        processor._endSubsystemsForFrame(null);
        processor._resetFrameState();
        return;
      }

      const ps = processor._presentState;
      ps.encoder = encoder;
      ps.lastFinishedEncoder = null;
      ps.activeSwapchain = activeSwapchain;
      ps.swapchainTexture = swapchainTexture;
      ps.swapchainView = swapchainView;
      ps.activePass = null;
      ps.activePassKind = null;
      // After an early read-back flush the canvas already holds this frame's work: keep it.
      ps.renderPassOpened = readbackOnly || processor._earlyFlushedThisFrame === true;
      ps.renderPassIdx = 0;
      ps.computePassIdx = 0;
      ps.chunkPassCount = 0;
      ps.chunkDispatchCount = 0;
      ps.chunkDrawCount = 0;
      ps.chunkStartMs = typeof processor._getNowMs === 'function' ? processor._getNowMs() : 0;
      ps.activeComputePassDispatches = 0;
      ps.allowMidFrameSubmitSplit = true;
      ps.timerSupported = Boolean(processor.passTimer && processor.passTimer.supported);
      ps.activePipelineId = null;
      ps.activePipeline = null;
      ps.activeComputePipelineId = null;
      ps.lastMeshStageSkipped = false;
      ps.specializedActiveKey = null;
      ps.cachedFrameSummary = null;
      if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
      else { ps.verifiedComputePass = null; ps.verifiedComputePipe = null; ps.verifiedComputeBgGen = -1; }
      if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
      clearFrameGroupBindings(ps);
      processor._clearPresentPassBindings();
      if (lazyPassMod) lazyPassMod.resetLazyStateOnFrameEnd(ps);

      const passControl = processor._passControl;
      passControl.encoder = encoder;
      passControl.swapchainTexture = swapchainTexture;
      passControl.swapchainView = swapchainView;
      passControl.canvasWidth = processor._viewportWidth > 0 ? processor._viewportWidth : undefined;
      passControl.canvasHeight = processor._viewportHeight > 0 ? processor._viewportHeight : undefined;
      passControl.swapchainWidth =
        activeSwapchain && activeSwapchain.width > 0 ? activeSwapchain.width : undefined;
      passControl.swapchainHeight =
        activeSwapchain && activeSwapchain.height > 0 ? activeSwapchain.height : undefined;

      let submitted = false;
      let timerResolved = false;
      let presentSceneTransition = false;
      let presentResolutionChanged = false;
      let presentIsIdleFrame = false;
      try {
      const cmdsStartMs = profilePresent ? processor._getNowMs() : 0;
      const rsExt = processor._getRenderStateExtension();
      const hasRsPipelineLayoutHook = Boolean(
        rsExt && typeof rsExt._onPassPipelineLayoutChange === 'function'
      );
      const cmds = processor._passCommands;
      if (copyHoistMod && processor._disablePassCopyHoist !== true && cmds.length >= 3) {
        copyHoistMod.hoistCopyBuffersAndCoalescePasses(processor, cmds);
      }
      for (let i = 0, cmdLen = cmds.length; i < cmdLen; i += 1) {
        const cmd = cmds[i];
        switch (cmd.type) {
          case 'setPipeline': {
            const basePipeline = processor.pipelines.get(cmd.pipelineId) || cmd.pipeline || null;
            if (
              ps.activePassKind === 'render' && ps.activePass && ps.activePipelineId === cmd.pipelineId &&
              ps.specializedActiveKey === null && !ps.activePipelinePassPending && !ps.activePipelinePassIncompatible &&
              basePipeline !== null && basePipeline === ps.activePipeline && basePipeline.destroyed !== true &&
              ps.activePipelinePassFormatsChecked === ps.activePassFormats &&
              processor._activePassState && processor._activePassState.pipeline === basePipeline
            ) {
              processor._redundantStateCallsSkipped += 1;
              processor._redundantStateSkippedBreakdown.pipeline += 1;
              break;
            }
            if (lazyPassMod && !(ps.activePassKind === 'render' && ps.activePass)) {
              if (ps.activePassKind === 'compute') processor._endPresentActivePass();
              lazyPassMod.recordPrePassPipeline(processor, ps, cmd, basePipeline);
              break;
            }
            const pass = ps.activePassKind === 'render' && ps.activePass ? ps.activePass : processor._ensurePresentRenderPass(cmd.pipelineId);
            ps.activePipelineId = cmd.pipelineId;
            ps.activePipelineMeta = processor._pipelineMeta.get(cmd.pipelineId) || null;
            ps.specializedActiveKey = null;
            ps.autoLayoutBoundGroupsMask = 0;
            ps.activePipelinePassPending = false;
            ps.activePipelinePassIncompatible = false;
            ps.activePipelinePassFormatsChecked = null;
            ps.verifiedRenderPass = null;
            ps.lastWatermarkRenderIdentityGen = -1;
            if (hasRsPipelineLayoutHook) {
              const isAutoRender = Boolean(
                rsExt.renderPipelineAutoLayoutMeta &&
                  rsExt.renderPipelineAutoLayoutMeta.has(cmd.pipelineId)
              );
              const rLayoutId =
                !isAutoRender && ps.activePipelineMeta && ps.activePipelineMeta.layoutId
                  ? ps.activePipelineMeta.layoutId
                  : 0;
              rsExt._onPassPipelineLayoutChange(
                pass,
                rLayoutId > 0 ? rLayoutId : -(cmd.pipelineId || 1),
                'render'
              );
            }
            if (basePipeline) {
              if (processor._pipelineBudget) processor._pipelineBudget.noteUsed('render', cmd.pipelineId);
              const compatRes = this._resolvePassCompatibleRenderPipeline(processor, cmd.pipelineId, basePipeline, rsExt, this._scratchPassCompatResult);
              ps.activePipelinePassFormatsChecked = ps.activePassFormats;
              if (compatRes.status === 'pending') {
                ps.activePipeline = null;
                ps.activePipelinePassPending = true;
              } else if (compatRes.status === 'incompatible' || !compatRes.pipeline) {
                ps.activePipeline = null;
                ps.activePipelinePassIncompatible = true;
              } else {
                try {
                  processor._passSetPipeline(pass, compatRes.pipeline);
                  ps.activePipeline = compatRes.pipeline;
                } catch (err) {
                  ps.activePipeline = null;
                  processor._recordOpValidationError('SetPipeline', err);
                }
              }
            } else {
              ps.activePipeline = null;
              if (!processor.isAsyncPipelinePending(cmd.pipelineId)) {
                processor._recordOpValidationError(
                  'SetPipeline',
                  `render pipeline ${cmd.pipelineId} not found`
                );
                if (processor._bgTrace) processor._bgTrace.noteUnknownObject('rp', cmd.pipelineId, 'set_pipeline', 0, processor);
              }
            }
            break;
          }
          case 'setVertexBuffer': {
            const buffer = processor.buffers.get(cmd.bufferId);
            if (lazyPassMod && !(ps.activePassKind === 'render' && ps.activePass)) {
              if (ps.activePassKind === 'compute') processor._endPresentActivePass();
              if (buffer) lazyPassMod.recordPrePassVertexBuffer(this, processor, ps, cmd, buffer);
              break;
            }
            const pass = processor._ensurePresentRenderPass();
            if (buffer) {
              processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
              try { processor._passSetVertexBuffer(pass, cmd.slot, buffer, cmd.offset, cmd.size); } catch (err) { processor._recordOpValidationError('SetVertexBuffer', err); }
            }
            break;
          }
          case 'setIndexBuffer': {
            const buffer = processor.buffers.get(cmd.bufferId);
            if (lazyPassMod && !(ps.activePassKind === 'render' && ps.activePass)) {
              if (ps.activePassKind === 'compute') processor._endPresentActivePass();
              if (buffer) lazyPassMod.recordPrePassIndexBuffer(ps, cmd, buffer);
              break;
            }
            const pass = processor._ensurePresentRenderPass();
            if (buffer) {
              try { processor._passSetIndexBuffer(pass, buffer, cmd.indexFormat, cmd.offset, cmd.size); } catch (err) { processor._recordOpValidationError('SetIndexBuffer', err); }
            }
            break;
          }
          case 'setBindGroup': {
            const bgCheck = validateBindGroupSlotAndOffsets(
              cmd.groupIndex,
              cmd.dynamicOffsets,
              processor.device,
              this._scratchBindGroupCheck
            );
            if (!bgCheck.valid) {
              this._bindGroupValidationSkips += 1;
              processor._recordOpValidationError(
                'SetBindGroup',
                bgCheck.reason === 'group-index-exceeds-limit'
                  ? `@group(${cmd.groupIndex}) exceeds device limit maxBindGroups=${bgCheck.maxBindGroups}`
                  : bgCheck.reason === 'invalid-dynamic-offset'
                    ? `invalid dynamic offset at index ${bgCheck.badOffsetIndex} for @group(${cmd.groupIndex})`
                    : `invalid group index ${cmd.groupIndex}`
              );
              break;
            }
            const bindGroup = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
            const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
            const isOverLimitBg = Boolean(
              (bgMeta && bgMeta.overLimits === true) || (bindGroup && bindGroup.overLimits === true)
            );
            if (isOverLimitBg && !bindGroup) {
              processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
              break;
            }
            if (bindGroup || bgMeta) {
              processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bindGroup || null, bgMeta);
            } else {
              processor._recordOpValidationError(
                'SetBindGroup',
                `bind group ${cmd.bindGroupId} not found for @group(${cmd.groupIndex})`
              );
            }
            if (bindGroup && !isOverLimitBg) {
              const extBgDesc = rsExt && rsExt.bindGroupDescriptors ? rsExt.bindGroupDescriptors.get(cmd.bindGroupId) || null : null;
              if (lazyPassMod && !ps.activePass && processor._bindGroupKinds.get(cmd.bindGroupId) !== 'compute') {
                lazyPassMod.recordPrePassBindGroup(this, processor, ps, cmd, bindGroup, bgMeta, extBgDesc);
                break;
              }
              const pass =
                ps.activePass ||
                (processor._bindGroupKinds.get(cmd.bindGroupId) === 'compute'
                  ? processor._ensurePresentComputePass()
                  : processor._ensurePresentRenderPass());
              try {
                const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                  processor, pass, ps.activePassKind === 'compute', cmd.groupIndex, cmd.bindGroupId, bindGroup,
                  extBgDesc, cmd.dynamicOffsets, false, rsExt, null, passControl, null, this._scratchApplyBgResult
                );
                if (bgRes.overLimits) processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
                else if (bgRes.remappedBg && bgRes.remappedBg !== bindGroup) processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
              } catch (err) {
                processor._recordOpValidationError('SetBindGroup', err);
              }
            }
            break;
          }
          case 'setViewport':
          case 'setScissorRect':
          case 'setBlendConstant':
          case 'setStencilReference': {
            if (lazyPassMod && !(ps.activePassKind === 'render' && ps.activePass)) {
              if (ps.activePassKind === 'compute') processor._endPresentActivePass();
              lazyPassMod.recordPrePassStateCmd(ps, cmd);
              break;
            }
            const pass = processor._ensurePresentRenderPass();
            try {
              if (cmd.type === 'setViewport') processor._passSetViewport(pass, cmd.x, cmd.y, cmd.width, cmd.height, cmd.minDepth, cmd.maxDepth);
              else if (cmd.type === 'setScissorRect') processor._passSetScissorRect(pass, cmd.x, cmd.y, cmd.width, cmd.height);
              else if (cmd.type === 'setBlendConstant') processor._passSetBlendConstant(pass, cmd.r, cmd.g, cmd.b, cmd.a);
              else processor._passSetStencilReference(pass, cmd.reference);
            } catch (err) {
              processor._recordOpValidationError(cmd.type, err);
            }
            break;
          }
          case 'draw': {
            processor._executePresentRenderDraw('Draw', cmd, false);
            break;
          }
          case 'drawIndexed': {
            processor._executePresentRenderDraw('DrawIndexed', cmd, true);
            break;
          }
          case 'setComputePipeline': {
            const pipeline = processor.computePipelines.get(cmd.pipelineId);
            if (
              ps.activePassKind === 'compute' && ps.activePass && ps.activeComputePipelineId === cmd.pipelineId &&
              this._computePassHasPipeline && ps.computePassHasPipeline &&
              pipeline && pipeline.destroyed !== true && pipeline === ps.activeComputePipeline &&
              processor._activePassState && processor._activePassState.pipeline === pipeline
            ) {
              processor._redundantStateCallsSkipped += 1;
              processor._redundantStateSkippedBreakdown.pipeline += 1;
              break;
            }
            if (visualProbe && ps.activePassKind === 'render' && typeof visualProbe.noteIndirectDispatch === 'function') {
              processor._endPresentActivePass();
              visualProbe.noteIndirectDispatch('flushPendingCopies', 0, null, 0, ps, processor);
            }
            const pass = ps.activePassKind === 'compute' && ps.activePass ? ps.activePass : processor._ensurePresentComputePass(cmd.pipelineId);
            ps.activeComputePipelineId = cmd.pipelineId;
            ps.activeComputePipeline = null;
            ps.autoLayoutBoundGroupsMask = 0;
            ps.verifiedComputePass = null;
            ps.lastWatermarkComputeIdentityGen = -1;
            this._computePassHasPipeline = false;
            ps.computePassHasPipeline = false;
            if (hasRsPipelineLayoutHook) {
              const cMeta = rsExt.computePipelineMeta
                ? rsExt.computePipelineMeta.get(cmd.pipelineId) || null
                : null;
              const cLayoutId =
                cMeta && !cMeta.autoLayoutRemap && cMeta.layoutId ? cMeta.layoutId : 0;
              rsExt._onPassPipelineLayoutChange(
                pass,
                cLayoutId > 0 ? cLayoutId : -(cmd.pipelineId || 1),
                'compute'
              );
            }
            if (pipeline && pipeline.destroyed !== true && pass) {
              if (processor._pipelineBudget) processor._pipelineBudget.noteUsed('compute', cmd.pipelineId);
              try {
                processor._passSetPipeline(pass, pipeline);
                ps.activeComputePipeline = pipeline;
                this._computePassHasPipeline = true;
                ps.computePassHasPipeline = true;
              } catch (err) {
                if (processor._activePassState) processor._activePassState.pipeline = null;
                ps.activeComputePipeline = null;
                this._computePassHasPipeline = false;
                ps.computePassHasPipeline = false;
                processor._recordOpValidationError('SetComputePipeline', err);
              }
            } else {
              if (processor._activePassState) processor._activePassState.pipeline = null;
              if (!processor.isAsyncPipelinePending(cmd.pipelineId)) {
                processor._recordOpValidationError(
                  'SetComputePipeline',
                  `compute pipeline ${cmd.pipelineId} not found`
                );
                if (processor._bgTrace) processor._bgTrace.noteUnknownObject('cp', cmd.pipelineId, 'set_pipeline', 0, processor);
              }
            }
            break;
          }
          case 'dispatchCompute': {
            ps.lastMeshStageSkipped = true;
            const activeComputeId = ps.activeComputePipelineId;
            const liveActiveCompute =
              ps.activeComputePipeline !== null && ps.activeComputePipeline.destroyed !== true
                ? ps.activeComputePipeline
                : null;
            if (activeComputeId !== null && !liveActiveCompute && !processor.computePipelines.get(activeComputeId)) {
              if (processor.isAsyncPipelinePending(activeComputeId)) {
                this._promotePendingAsyncPipeline(processor, activeComputeId, 'compute');
                processor._pendingAsyncPipelineSkips += 1;
                if (visualProbe && this._visualProbePass) {
                  this._recordVisualProbeEarlySkip(processor, activeComputeId);
                }
                break;
              }
              processor._recordOpValidationError(
                'DispatchCompute',
                `skipped dispatch: compute pipeline ${activeComputeId} is unavailable`
              );
              break;
            }
            if (!this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const computeG0 =
              ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
            if (
              (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
              (computeG0 && computeG0.overLimits === true && !computeG0.bindGroup)
            ) {
              this._overLimitDispatchSkips += 1;
              break;
            }
            let pass = ps.activePassKind === 'compute' && ps.activePass ? ps.activePass : processor._ensurePresentComputePass();
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const computeWatermarkHit = Boolean(
              fastPathMod
                ? fastPathMod.isComputeDispatchWatermarkValidFast(ps, pass, liveActiveCompute, isComputeDispatchWatermarkValid)
                : isComputeDispatchWatermarkValid
                  ? isComputeDispatchWatermarkValid(ps, pass, liveActiveCompute)
                  : liveActiveCompute !== null && ps.verifiedComputePass === pass &&
                    ps.verifiedComputePipe === liveActiveCompute && ps.verifiedComputeBgGen === ps.bindGroupStateGen
            );
            if (!computeWatermarkHit) {
              if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt)) {
                if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) this._overLimitDispatchSkips += 1;
                else { this._bglMismatchDispatchSkips += 1; processor._unboundBindGroupCount += 1; }
                break;
              }
              if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, rsExt)) {
                this._bglMismatchDispatchSkips += 1;
                break;
              }
              const aliasedComputePass = this._resolveAliasesBeforeComputeDispatch(processor);
              if (aliasedComputePass) pass = aliasedComputePass;
              if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                this._noPipelineDispatchSkips += 1;
                break;
              }
              if (!this._verifyComputePassBindGroupsBeforeDispatch(processor, pass, activeComputeId, 'DispatchCompute', rsExt)) {
                break;
              }
            }
            try {
              pass.dispatchWorkgroups(cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ);
              ps.lastMeshStageSkipped = false;
              processor._computeDispatchCount += 1;
              if (visualProbe && typeof visualProbe.noteIndirectDispatch === 'function') {
                visualProbe.noteIndirectDispatch('dispatch', activeComputeId, null, 0, ps, processor, cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ);
              }
              if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
              if (!computeWatermarkHit) {
                this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, rsExt);
                if (fastPathMod) fastPathMod.stampComputeDispatchWatermarkFast(ps, pass, liveActiveCompute, stampComputeDispatchWatermark, detectPotentialPassAliasMask, populateActiveAliasGroupDescs);
                else if (stampComputeDispatchWatermark) stampComputeDispatchWatermark(ps, pass, liveActiveCompute);
                else if (liveActiveCompute !== null) { ps.verifiedComputePass = pass; ps.verifiedComputePipe = liveActiveCompute; ps.verifiedComputeBgGen = ps.bindGroupStateGen; }
              }
              this._noteComputeDispatchAndMaybeSplitPass(processor, rsExt);
            } catch (err) {
              processor._recordOpValidationError('DispatchCompute', err);
            }
            break;
          }
          case 'drawIndirect':
          case 'drawIndexedIndirect': {
            const indexed = cmd.type === 'drawIndexedIndirect';
            const opName = indexed ? 'DrawIndexedIndirect' : 'DrawIndirect';
            const buffer = this._validateIndirectForPass(
              processor,
              cmd.type,
              opName,
              cmd.bufferId,
              cmd.offset,
              true
            );
            if (!buffer) {
              if (visualProbe && this._visualProbePass) {
                this._recordVisualProbeEarlySkip(processor, ps.activePipelineId);
              }
              break;
            }
            processor._executePresentRenderDraw(opName, cmd, indexed, buffer);
            break;
          }
          case 'dispatchIndirect': {
            ps.lastMeshStageSkipped = true;
            const activeComputeId = ps.activeComputePipelineId;
            if (activeComputeId !== null && !processor.computePipelines.get(activeComputeId)) {
              if (processor.isAsyncPipelinePending(activeComputeId)) {
                this._promotePendingAsyncPipeline(processor, activeComputeId, 'compute');
                processor._pendingAsyncPipelineSkips += 1;
                if (visualProbe && this._visualProbePass) {
                  this._recordVisualProbeEarlySkip(processor, activeComputeId);
                }
                break;
              }
              processor._recordOpValidationError(
                'DispatchIndirect',
                `skipped dispatch: compute pipeline ${activeComputeId} is unavailable`
              );
              break;
            }
            if (!this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const computeIndG0 =
              ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
            if (
              (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
              (computeIndG0 && computeIndG0.overLimits === true && !computeIndG0.bindGroup)
            ) {
              this._overLimitDispatchSkips += 1;
              break;
            }
            const buffer = this._validateIndirectForPass(
              processor,
              'dispatchIndirect',
              'DispatchIndirect',
              cmd.bufferId,
              cmd.offset,
              false
            );
            if (!buffer) {
              break;
            }
            let pass = processor._ensurePresentComputePass();
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const liveIndCompute = ps.activeComputePipeline !== null && ps.activeComputePipeline.destroyed !== true ? ps.activeComputePipeline : null;
            const indWatermarkHit = Boolean(fastPathMod ? fastPathMod.isComputeDispatchWatermarkValidFast(ps, pass, liveIndCompute, isComputeDispatchWatermarkValid) : isComputeDispatchWatermarkValid && isComputeDispatchWatermarkValid(ps, pass, liveIndCompute));
            if (!indWatermarkHit) {
              if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt)) {
                if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) this._overLimitDispatchSkips += 1;
                else { this._bglMismatchDispatchSkips += 1; processor._unboundBindGroupCount += 1; }
                break;
              }
              if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, rsExt)) {
                this._bglMismatchDispatchSkips += 1;
                break;
              }
              const aliasedIndPass = this._resolveAliasesBeforeComputeDispatch(processor);
              if (aliasedIndPass) pass = aliasedIndPass;
              if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                this._noPipelineDispatchSkips += 1;
                break;
              }
              if (!this._verifyComputePassBindGroupsBeforeDispatch(processor, pass, activeComputeId, 'DispatchIndirect', rsExt)) {
                break;
              }
            }
            let dispatchBuf = buffer;
            let dispatchOff = cmd.offset;
            const indirectAliasRes = this._resolveIndirectBufferAliasForComputeDispatch(
              processor,
              buffer,
              cmd.offset,
              rsExt
            );
            if (indirectAliasRes) {
              if (indirectAliasRes.pass) pass = indirectAliasRes.pass;
              dispatchBuf = indirectAliasRes.buffer;
              dispatchOff = indirectAliasRes.offset;
            }
            if (processor._gpuBreadcrumbs) {
              const capturePass = this._captureIndirectArgsForBreadcrumbs(processor, dispatchBuf, dispatchOff, rsExt);
              if (capturePass) pass = capturePass;
            }
            if (visualProbe && typeof visualProbe.noteIndirectDispatch === 'function') {
              const probeBuf = typeof dispatchBuf.usage === 'number' && (dispatchBuf.usage & 0x0004) === 0 ? buffer : dispatchBuf;
              visualProbe.noteIndirectDispatch('dispatchIndirect', activeComputeId, probeBuf, probeBuf === dispatchBuf ? dispatchOff : cmd.offset, ps, processor);
              if (ps.activePass && ps.activePassKind === 'compute') pass = ps.activePass;
            }
            try {
              pass.dispatchWorkgroupsIndirect(dispatchBuf, dispatchOff);
              ps.lastMeshStageSkipped = false;
              processor._computeDispatchCount += 1;
              if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
              if (!indWatermarkHit) {
                this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, rsExt);
                if (fastPathMod) fastPathMod.stampComputeDispatchWatermarkFast(ps, pass, liveIndCompute, stampComputeDispatchWatermark, detectPotentialPassAliasMask, populateActiveAliasGroupDescs);
                else if (stampComputeDispatchWatermark) stampComputeDispatchWatermark(ps, pass, liveIndCompute);
              }
              this._noteComputeDispatchAndMaybeSplitPass(processor, rsExt);
            } catch (err) {
              processor._recordOpValidationError('DispatchIndirect', err);
            }
            break;
          }
          case 'copyBuffer':
            if (lazyPassMod) lazyPassMod.flushDeferredClearForFusion(this, processor);
            i = this.encodeCopyBufferRun(processor, cmds, i, rsExt, true);
            break;
          case 'readback':
            if (lazyPassMod) lazyPassMod.flushDeferredClearForFusion(this, processor);
            try { cmd.run(passControl); } catch (err) { processor._recordOpValidationError('Readback', err); }
            // #2419: the title waits on a blocking read-back; submit up to its copy now so the map
            // resolves when the GPU reaches it, not after the rest of the frame.
            this._cutSubmitAfterBlockingReadback(processor, cmd, cmds[i + 1]);
            break;
          case 'visualProbePendingSkip': {
            if (visualProbe && this._visualProbePass) {
              this._recordVisualProbeEarlySkip(processor, cmd.pipelineId);
            }
            break;
          }
          case 'renderState':
          default:
            if (typeof cmd.run === 'function') {
              const meta = cmd._wgpuMeta || null;
              try {
                if (meta && meta.kind === 'setBindGroup2') {
                  if (fastPathMod && fastPathMod.tryShortCircuitExactSetBindGroup2(processor, ps, rsExt, cmd, meta)) break;
                  if (fastPathMod && fastPathMod.tryFastUpdateDynamicOffsetsSetBindGroup2(processor, ps, rsExt, cmd, meta)) break;
                  const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                  const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                  const extBgDesc = cmd.bindGroupDesc || (rsExt && rsExt.bindGroupDescriptors ? rsExt.bindGroupDescriptors.get(meta.bindGroupId) || null : null);
                  const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                  const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                    processor, ps.activePass, ps.activePassKind === 'compute',
                    meta.groupIndex, meta.bindGroupId, bg, extBgDesc, cmd.offsets || null,
                    isAlreadyRemapped, rsExt, cmd, passControl, cmd, this._scratchApplyBgResult
                  );
                  if (ps.activePass) {
                    if (bgRes.ranDirectly && !cmd.bindGroup) processor._invalidateActivePassBindGroup(meta.groupIndex);
                    if (!bgRes.isNoop) {
                      const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                      const isOverLimitBg = Boolean(
                        bgRes.overLimits ||
                          (!effectiveBg && !bgRes.unbound && ((bgMeta && bgMeta.overLimits === true) || (extBgDesc && extBgDesc.overLimits === true)))
                      );
                      processor._bindPresentBindGroup(
                        meta.groupIndex, meta.bindGroupId,
                        isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                        isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                      );
                    }
                  }
                } else {
                  ps.verifiedComputePass = null;
                  const isBeginRp = Boolean(meta && meta.kind === 'beginRenderPass');
                  const isEndRp = Boolean(meta && meta.kind === 'endRenderPass');
                  if (lazyPassMod && !ps.activePass && !isBeginRp && !isEndRp && lazyPassMod.maybeRecordPrePassRenderStateCmd(ps, cmd)) break;
                  if (lazyPassMod) {
                    if (isEndRp && i + 1 < cmdLen) lazyPassMod.maybeStashPendingClearForFusion(this, processor, rsExt, cmds[i + 1]);
                    else if (isBeginRp) lazyPassMod.maybeStashPendingClearForFusion(this, processor, rsExt, cmd);
                  }
                  if (isBeginRp) ps._pendingDecodedBeginRenderPass = cmd._decoded || null;
                  cmd.run(passControl);
                  if (isBeginRp) {
                    ps._pendingDecodedBeginRenderPass = null;
                    if (lazyPassMod) lazyPassMod.flushDeferredClearForFusion(this, processor);
                  }
                  if (visualProbe && !ps.activePass && typeof visualProbe.noteIndirectDispatch === 'function') {
                    visualProbe.noteIndirectDispatch('flushPendingCopies', 0, null, 0, ps, processor);
                  }
                  if (isBeginRp && ps.activePassKind === 'render') {
                    this._updatePassFormatsFromDecodedBeginRenderPass(processor, cmd._decoded);
                  }
                }
              } catch (err) {
                processor._recordOpValidationError(meta && meta.kind ? meta.kind : 'RenderStatePassCommand', err);
              }
            }
            break;
        }
      }

      ps.allowMidFrameSubmitSplit = false;
      processor._endPresentActivePass();
      if (lazyPassMod) {
        lazyPassMod.flushDeferredClearForFusion(this, processor);
        lazyPassMod.clearPrePassState(ps, false, null);
      }
      if (visualProbe && typeof visualProbe.noteIndirectDispatch === 'function') {
        visualProbe.noteIndirectDispatch('flushPendingCopies', 0, null, 0, ps, processor);
      }
      if (visualProbe && typeof this._flushVisualProbeActivePass === 'function') {
        this._flushVisualProbeActivePass(processor);
      }
      encoder = ps.encoder;
      if (!ps.renderPassOpened && !readbackOnly && encoder) {
        ps._skipTwinRefreshForFallbackClear = true;
        try {
          processor._ensurePresentRenderPass();
        } catch (err) {
          processor._recordOpValidationError('BeginRenderPass', this._sanitizeGpuErrorDetail(err));
        } finally {
          ps._skipTwinRefreshForFallbackClear = false;
        }
        processor._endPresentActivePass();
        if (visualProbe && typeof this._flushVisualProbeActivePass === 'function') {
          this._flushVisualProbeActivePass(processor);
        }
        encoder = ps.encoder;
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.cmdsMs += processor._getNowMs() - cmdsStartMs;
      }

      // W112 / W121: Blit the offscreen intermediate render-target texture onto the canvas
      // right before finishing and submitting when blit fallback is active (zero overhead
      // when usesBlitFallback === false).
      const blitStartMs = profilePresent ? processor._getNowMs() : 0;
      if (!readbackOnly && useSwapchainBlitFallback && encoder) {
        processor._presentSurface.encodeBlitIfNeeded(encoder, canvasView, activeSwapchain, (err) => {
          processor._recordOpValidationError('SwapchainBlit', this._sanitizeGpuErrorDetail(err));
        });
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.blitMs += processor._getNowMs() - blitStartMs;
      }
      // #2419 ?presentPolicy (present_policy.js): keep a copy of a fully rendered frame, or draw the
      // last one over a frame whose swapchain passes skipped draws or that dropped async-pipeline work.
      if (!readbackOnly && processor._presentPolicy && encoder) {
        const rs = processor.extension && processor.extension.telemetry;
        const asyncSkips = processor._pendingAsyncPipelineSkips + ((rs && rs.pendingAsyncPipelineSkips) || 0);
        processor._presentPolicy.finishFrame(processor.device, encoder, canvasTexture, asyncSkips);
      }

      // W338 / W348: While waiting for first-visible-frame on a real WebGPU device with COPY_SRC
      // swapchain readback support, encode 8 small horizontal strip copies before encoder.finish()
      // (throttled to >= 250 ms and strictly non-overlapping; zero work once first-visible-frame fires).
      // Once swapchain probe capability is established on this device (`_swapchainProbeSupported === true`),
      // keep `swapchainProbeActive = true` for EVERY frame (including clear-only frames, throttled frames,
      // frames while a readback is in flight, and transient resize frames) so nothing can fall through to
      // the unverified fallback path until real non-black pixels are read back.
      const swapchainAlreadyVisible = Boolean(
        activeSwapchain &&
          (activeSwapchain.hasVisibleContent === true ||
            activeSwapchain.hasFirstVisibleFrame === true)
      );
      if (swapchainAlreadyVisible && processor._swapchainProbeBuffer) {
        processor._destroySwapchainProbeBuffer();
      }
      let swapchainProbeActive = Boolean(
        !processor._firstVisibleFrameNotified &&
          !swapchainAlreadyVisible &&
          processor._requireNonBlackFrameExplicit !== false &&
          processor._swapchainProbeSupported === true
      );
      let pendingSwapchainProbe = null;
      if (
        !readbackOnly &&
        !processor._firstVisibleFrameNotified &&
        !swapchainAlreadyVisible &&
        processor._requireNonBlackFrameExplicit !== false &&
        processor._swapchainProbeSupported !== false &&
        encoder &&
        typeof encoder.copyTextureToBuffer === 'function'
      ) {
        const preSummary = processor._ensurePresentFrameDrawSummary();
        const hasDrawCandidate =
          processor._realPackDrawCount > 0 ||
          preSummary.realPackDrawsThisFrame > 0 ||
          preSummary.hasNonClearDraw;
        if (swapchainProbeActive || hasDrawCandidate) {
          if (
            activeSwapchain &&
            typeof activeSwapchain.ensureCopySrcUsage === 'function' &&
            activeSwapchain.hasCopySrcUsage === false &&
            processor._swapchainProbeSupported !== false
          ) {
            try {
              activeSwapchain.ensureCopySrcUsage();
            } catch (_) {
              // Ignore best-effort COPY_SRC restore errors.
            }
          }
          const probeCap = processor._resolveSwapchainProbeCapability(encoder, canvasTexture);
          if (probeCap !== null) {
            swapchainProbeActive = true;
            if (processor._pendingFrameLuminance === null && !processor._swapchainProbeInFlight) {
              const probeNowMs = processor._getNowMs();
              const intervalElapsed =
                !Number.isFinite(processor._swapchainProbeLastStartMs) ||
                probeNowMs - processor._swapchainProbeLastStartMs >= processor._swapchainProbeIntervalMs;
              if (intervalElapsed) {
                pendingSwapchainProbe = processor._encodeSwapchainProbeCopies(
                  encoder,
                  canvasTexture,
                  probeCap,
                  probeNowMs,
                  preSummary
                );
                if (processor._swapchainProbeSupported === false) {
                  swapchainProbeActive = false;
                }
              }
            }
          }
        }
      }

      if (!readbackOnly && encoder && ps.timerSupported && typeof processor.passTimer.resolveFrame === 'function') {
        timerResolved = Boolean(processor.passTimer.resolveFrame(encoder));
      }

      // Flush batched per-draw dynamic uniform constants once before queue submission.
      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.flush === 'function'
      ) {
        processor.uniformRing.flush();
      }

      // Unmap any mapped staging chunks before queue submission.
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }

      // W99: guard encoder.finish() and queue.submit() separately so a torn-down WebGPU instance
      // (`OperationError`) is recorded as a sanitized Present event without crashing the worker.
      let commandBuffer = null;
      const finishStartMs = profilePresent ? processor._getNowMs() : 0;
      if (encoder) {
        try {
          commandBuffer = encoder.finish();
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        }
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.finishMs += processor._getNowMs() - finishStartMs;
      }
      if (commandBuffer !== null) {
        const submitStartMs = processor._gpuStallWarnMs > 0 || profilePresent ? processor._getNowMs() : 0;
        try {
          if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('present');
          if (submitSingleCommandBuffer) submitSingleCommandBuffer(processor.device.queue, commandBuffer, this._scratchSubmitList, this._reusePassDescScratch);
          else processor.device.queue.submit([commandBuffer]);
          submitted = true;
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        }
        if (profilePresent) {
          processor._stallPresentBreakdown.submitMs += processor._getNowMs() - submitStartMs;
          processor._stallPresentBreakdown.count += 1;
          const totalPresentMs = processor._getNowMs() - pStartMs;
          const accountedMs =
            processor._stallPresentBreakdown.getTexMs +
            processor._stallPresentBreakdown.cmdsMs +
            processor._stallPresentBreakdown.blitMs +
            processor._stallPresentBreakdown.finishMs +
            processor._stallPresentBreakdown.submitMs;
          if (totalPresentMs > accountedMs) {
            processor._stallPresentBreakdown.otherMs += totalPresentMs - accountedMs;
          }
        }
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall(
            'queue.submit',
            submitStartMs,
            null,
            processor._frameDrawsThisFrame,
            processor._computeDispatchCount
          );
        }
      }
      processor._startRecordedReadbacks(submitted);
      if (readbackOnly) {
        if (submitted && needsSwapchainTarget) processor._earlyFlushedThisFrame = true;
        return;
      }

      if (submitted) {
        const presentTs = processor._getNowMs();
        processor.frameCount += 1;
        processor._presentCount += 1;
        if (processor._pipelineBudget) processor._pipelineBudget.onFrame();
        if (processor._bgTrace) processor._bgTrace.noteFrame(processor);
        const curWidth =
          (swapchainTexture &&
            typeof swapchainTexture.width === 'number' &&
            swapchainTexture.width > 0 &&
            Math.floor(swapchainTexture.width)) ||
          (activeSwapchain &&
            typeof activeSwapchain.width === 'number' &&
            activeSwapchain.width > 0 &&
            Math.floor(activeSwapchain.width)) ||
          processor._viewportWidth ||
          0;
        const curHeight =
          (swapchainTexture &&
            typeof swapchainTexture.height === 'number' &&
            swapchainTexture.height > 0 &&
            Math.floor(swapchainTexture.height)) ||
          (activeSwapchain &&
            typeof activeSwapchain.height === 'number' &&
            activeSwapchain.height > 0 &&
            Math.floor(activeSwapchain.height)) ||
          processor._viewportHeight ||
          0;
        presentSceneTransition =
          processor._pendingSceneTransition ||
          (processor._lastPresentSource !== null && processor._lastPresentSource !== 'command-buffer');
        presentResolutionChanged =
          processor._lastPresentWidth > 0 &&
          curWidth > 0 &&
          (curWidth !== processor._lastPresentWidth || curHeight !== processor._lastPresentHeight);
        processor._pendingSceneTransition = false;
        processor._lastPresentSource = 'command-buffer';
        if (curWidth > 0 && curHeight > 0) {
          processor._lastPresentWidth = curWidth;
          processor._lastPresentHeight = curHeight;
        }

        if (processor.frameCount === 1) {
          processor._notifyFirstPresent({
            frameIndex: 0,
            framesPresented: 1,
            source: 'command-buffer',
            timestampMs: presentTs,
            gpuAdapter: processor._gpuAdapter,
          });
        }

        const summary = processor._ensurePresentFrameDrawSummary();
        presentIsIdleFrame = summary.drawsThisFrame === 0;

        // W348: While a non-black pixel gate is active (async swapchain luminance probe OR
        // explicit requireNonBlackFrame), NEVER mark activeSwapchain as having visible content
        // on an unverified / black frame. Doing so would leak hasVisibleContent=true and
        // visiblePresentsTotal>0 into swapchain stats & gpu-telemetry and let
        // swapchainReportedFirstVisible bypass the pixel probe.
        const pixelGateActive =
          !processor._firstVisibleFrameNotified &&
          (swapchainProbeActive || processor._requireNonBlackFrame);

        let syncGate = null;
        let syncVisibleConfirmed = false;
        if (pixelGateActive) {
          const shouldEvalSyncGate =
            processor._pendingFrameLuminance !== null ||
            processor._nonBlackPixelProbe !== null ||
            (processor._requireNonBlackFrame && summary.hasNonClearDraw);
          if (shouldEvalSyncGate) {
            syncGate = processor._evaluateCommandBufferNonBlackGate(
              null,
              activeSwapchain,
              curWidth,
              curHeight,
              summary
            );
            if (syncGate.evaluated) {
              processor._lastSampledMaxLuma = Math.max(
                0,
                Math.min(255, Math.floor(syncGate.maxLuma || 0))
              );
              syncVisibleConfirmed = syncGate.visible === true;
            }
          }
        }

        const swapchainFrameVisible = pixelGateActive
          ? syncVisibleConfirmed
          : summary.hasNonClearDraw;

        let swapchainReportedFirstVisible = false;
        let markResult = null;
        if (activeSwapchain && typeof activeSwapchain.markFrameContent === 'function') {
          const prevSwapVisible = Boolean(
            activeSwapchain.hasFirstVisibleFrame === true ||
              activeSwapchain.hasVisibleContent === true
          );
          const markPayload = processor._markFrameContentScratch;
          markPayload.hasNonClearDraw = swapchainFrameVisible;
          markPayload.nonClearDraw = swapchainFrameVisible;
          markPayload.hasVisibleContent = swapchainFrameVisible;
          markPayload.hasDraws = swapchainFrameVisible;
          markPayload.realPackDraws = swapchainFrameVisible ? summary.realPackDrawsThisFrame : 0;
          markPayload.fallbackDraws = swapchainFrameVisible ? summary.fallbackDrawsThisFrame : 0;
          markPayload.drawsThisFrame = summary.drawsThisFrame;
          markPayload.timestampMs = presentTs;
          try {
            markResult = activeSwapchain.markFrameContent(markPayload);
          } catch (_) {
            markResult = null;
          }
          if (typeof activeSwapchain.recordFramePresented === 'function') {
            try {
              activeSwapchain.recordFramePresented(presentTs);
            } catch (_) {
              // Swapchain telemetry must never break frame presentation.
            }
          }
          if (!pixelGateActive) {
            const nextSwapVisible = Boolean(
              activeSwapchain.hasFirstVisibleFrame === true ||
                activeSwapchain.hasVisibleContent === true
            );
            if (
              (!prevSwapVisible && nextSwapVisible) ||
              (markResult &&
                typeof markResult === 'object' &&
                (markResult.firstVisible === true ||
                  markResult.firstVisibleFrame === true ||
                  markResult.isFirstVisibleFrame === true ||
                  markResult.hasFirstVisibleFrame === true))
            ) {
              swapchainReportedFirstVisible = true;
            }
          }
        } else if (activeSwapchain && typeof activeSwapchain.recordFramePresented === 'function') {
          try {
            activeSwapchain.recordFramePresented(presentTs);
          } catch (_) {
            // Swapchain telemetry must never break frame presentation.
          }
        }

        if (pixelGateActive && !processor._firstVisibleFrameNotified) {
          if (syncVisibleConfirmed) {
            const firstPresentMs =
              processor._firstPresentMs !== null ? processor._firstPresentMs : presentTs;
            const blackLoadingMs = Math.max(0, presentTs - firstPresentMs);
            processor._firstVisibleFrameMs = presentTs;
            processor._blackLoadingMs = blackLoadingMs;
            processor._notifyFirstVisibleFrame({
              type: 'first-visible-frame',
              firstVisibleFrame: true,
              firstVisibleFrameMs: presentTs,
              firstPresentMs,
              blackLoadingMs,
              presentCount: processor._presentCount,
              realPackDrawsThisFrame: summary.realPackDrawsThisFrame,
              fallbackDrawsThisFrame: summary.fallbackDrawsThisFrame,
              drawsThisFrame: summary.drawsThisFrame,
              maxLuma: processor._lastSampledMaxLuma,
              suppressedBlackFrames: processor._suppressedBlackFrames,
              gpuAdapter: processor._gpuAdapter,
            });
          } else {
            if (syncGate && syncGate.evaluated && !syncGate.visible) {
              processor._suppressedBlackFrames += 1;
            } else if (
              !swapchainProbeActive &&
              processor._requireNonBlackFrame &&
              summary.hasNonClearDraw
            ) {
              processor._suppressedBlackFrames += 1;
            }
            if (
              swapchainProbeActive &&
              !processor._firstVisibleFrameNotified &&
              pendingSwapchainProbe !== null
            ) {
              processor._startSwapchainProbeReadback(pendingSwapchainProbe);
            }
          }
        } else if (
          (summary.hasNonClearDraw || swapchainReportedFirstVisible) &&
          !processor._firstVisibleFrameNotified &&
          processor._swapchainProbeFallbackWarned !== true
        ) {
          // A probe that gave up after failures leaves first-visible-frame unverified: draws alone are
          // not pixels (ROADMAP S5).
          const firstVisibleFrameMs =
            activeSwapchain &&
            typeof activeSwapchain.firstVisibleFrameMs === 'number' &&
            Number.isFinite(activeSwapchain.firstVisibleFrameMs)
              ? activeSwapchain.firstVisibleFrameMs
              : activeSwapchain &&
                  typeof activeSwapchain.firstVisiblePresentMs === 'number' &&
                  Number.isFinite(activeSwapchain.firstVisiblePresentMs)
                ? activeSwapchain.firstVisiblePresentMs
                : presentTs;
          const firstPresentMs =
            processor._firstPresentMs !== null ? processor._firstPresentMs : firstVisibleFrameMs;
          const blackLoadingMs = Math.max(0, firstVisibleFrameMs - firstPresentMs);
          processor._firstVisibleFrameMs = firstVisibleFrameMs;
          processor._blackLoadingMs = blackLoadingMs;
          processor._notifyFirstVisibleFrame({
            type: 'first-visible-frame',
            firstVisibleFrame: true,
            firstVisibleFrameMs,
            firstPresentMs,
            blackLoadingMs,
            presentCount: processor._presentCount,
            realPackDrawsThisFrame: summary.realPackDrawsThisFrame,
            fallbackDrawsThisFrame: summary.fallbackDrawsThisFrame,
            drawsThisFrame: summary.drawsThisFrame,
            gpuAdapter: processor._gpuAdapter,
          });
        }

        if (
          processor.gpuRecorder &&
          typeof processor.gpuRecorder.isSpikeTriggerEnabled === 'function' &&
          processor.gpuRecorder.isSpikeTriggerEnabled() &&
          typeof processor.gpuRecorder.endFrame === 'function'
        ) {
          try {
            const frameDurationMs =
              typeof processor._frameStartMs === 'number' && Number.isFinite(processor._frameStartMs)
                ? Math.max(0, presentTs - processor._frameStartMs)
                : 0;
            processor.gpuRecorder.endFrame(frameDurationMs);
          } catch (_) {
            // Recorder spike auto-capture errors must never break presentation.
          }
        }
        processor._frameStartMs = null;
        if (visualProbe) {
          this._emitVisualProbeFrame(
            processor,
            visualProbe,
            summary,
            canvasTexture,
            swapchainTexture,
            curWidth,
            curHeight
          );
        }
      }

      } finally {
        if (visualProbe) {
          this._visualProbePass = null;
          if (!readbackOnly) {
            this._visualProbeFramePasses = null;
            if (typeof visualProbe.resetIndirect === 'function') visualProbe.resetIndirect();
          }
        }
        ps.allowMidFrameSubmitSplit = false;
        // Release per-frame GPU object references held by presentState / passControl even on error.
        if (ps.activePass || ps.activePassKind !== null) {
          processor._endPresentActivePass();
        } else {
          processor._clearPresentPassBindings();
        }
        if (lazyPassMod) lazyPassMod.resetLazyStateOnFrameEnd(ps);
        ps.encoder = null;
        ps.lastFinishedEncoder = null;
        ps.activeSwapchain = null;
        ps.swapchainTexture = null;
        ps.swapchainView = null;
        ps.activePass = null;
        ps.activePassKind = null;
        ps.cachedFrameSummary = null;
        ps.verifiedComputePass = null;
        ps.verifiedComputePipe = null;
        ps._pendingDecodedBeginRenderPass = null;
        ps._beginRenderPassPopulatedPass = null;
        ps._beginRenderPassPopulatedDecoded = null;
        passControl.encoder = null;
        passControl.swapchainTexture = null;
        passControl.swapchainView = null;
      }

      const hasDeferredDestroys = processor._deferredGpuDestroys.length > 0;
      const needsWorkDoneFence =
        submitted &&
        (hasDeferredDestroys ||
          Boolean(
            processor.uniformRing &&
              !processor.uniformRing._destroyed &&
              typeof processor.uniformRing.endFrame === 'function'
          ) ||
          Boolean(
            processor.resourceRegistry &&
              !processor.resourceRegistry._destroyed &&
              typeof processor.resourceRegistry.endFrame === 'function'
          ));
      const workDoneFence = needsWorkDoneFence ? processor._getWorkDoneFence() : null;
      if (hasDeferredDestroys) {
        processor._drainDeferredGpuDestroys(
          workDoneFence,
          !submitted || workDoneFence === null
            ? DRAIN_DEFERRED_OPTS_IMMEDIATE
            : DRAIN_DEFERRED_OPTS_DEFERRED
        );
      }
      const frameHints = processor._frameHintsScratch;
      frameHints.sceneTransition = presentSceneTransition;
      frameHints.resolutionChanged = presentResolutionChanged;
      frameHints.isIdleFrame = presentIsIdleFrame;
      processor._endSubsystemsForFrame(workDoneFence, frameHints);

      if (submitted) {
        processor._advanceUniformRingForFrame(processor.frameCount);
      }

      if (
        submitted &&
        timerResolved &&
        processor.passTimer &&
        (typeof processor.passTimer.flushReadbacks === 'function' ||
          typeof processor.passTimer.collectCompletedReadback === 'function')
      ) {
        const readbackPromise =
          typeof processor.passTimer.flushReadbacks === 'function'
            ? Promise.resolve(processor.passTimer.flushReadbacks()).then(
                (results) => {
                  if (Array.isArray(results) && results.length > 0 && !processor._destroyed) {
                    const latest = results[results.length - 1];
                    if (latest) {
                      processor._lastPassTimings = latest;
                    }
                    return latest || null;
                  }
                  return null;
                },
                () => null
              )
            : Promise.resolve(processor.passTimer.collectCompletedReadback()).then(
                (timing) => {
                  if (timing && !processor._destroyed) {
                    processor._lastPassTimings = timing;
                  }
                  return timing;
                },
                () => null
              );
        if (processor._pendingTimerReadbacks.size >= 64) {
          const oldestPromise = processor._pendingTimerReadbacks.values().next().value;
          if (oldestPromise !== undefined) {
            processor._pendingTimerReadbacks.delete(oldestPromise);
          }
        }
        processor._pendingTimerReadbacks.add(readbackPromise);
        readbackPromise.finally(() => {
          processor._pendingTimerReadbacks.delete(readbackPromise);
        });
      }

      processor._resetFrameState();
      processor._pumpPrewarmBridge();
    };

    TargetProto._recordVisualProbeEarlySkip = function _recordVisualProbeEarlySkip(processor, pipelineId) {
      if (!this._visualProbePass) return;
      if (typeof this._recordVisualProbeDrawOutcome === 'function') {
        this._recordVisualProbeDrawOutcome(processor, false, pipelineId);
        return;
      }
      this._visualProbePass.drawCount += 1;
      this._visualProbePass.skippedCount += 1;
    };

    TargetProto._emitVisualProbeFrame = function _emitVisualProbeFrame(
      processor,
      visualProbe,
      summary,
      canvasTexture,
      swapchainTexture,
      curWidth,
      curHeight
    ) {
      if (!visualProbe || !visualProbe.enabled) return;
      if (typeof this._flushVisualProbeActivePass === 'function') {
        this._flushVisualProbeActivePass(processor);
      }
      const framePasses = Array.isArray(this._visualProbeFramePasses) ? this._visualProbeFramePasses : [];
      this._visualProbeFramePasses = null;
      let passDrawsTotal = 0;
      for (let i = 0; i < framePasses.length; i += 1) {
        passDrawsTotal += framePasses[i].drawCount | 0;
      }
      const drawCount = Math.max(
        summary && Number.isFinite(summary.drawsThisFrame) ? summary.drawsThisFrame : 0,
        passDrawsTotal
      );
      const shouldCapture =
        typeof visualProbe.beginFrame === 'function'
          ? Boolean(visualProbe.beginFrame(processor.frameCount, drawCount, framePasses.length))
          : false;
      if (typeof visualProbe.recordPassSummary === 'function') {
        for (let i = 0; i < framePasses.length; i += 1) {
          visualProbe.recordPassSummary(framePasses[i]);
        }
      }
      if (!shouldCapture) {
        if (typeof visualProbe.resetIndirect === 'function') visualProbe.resetIndirect();
        return;
      }

      const explicitLogFn =
        typeof processor._visualProbeLogFn === 'function' ? processor._visualProbeLogFn : null;
      const logFn =
        explicitLogFn ||
        (processor._logger && typeof processor._logger.log === 'function'
          ? (line) => processor._logger.log(line)
          : typeof console !== 'undefined' && typeof console.log === 'function'
            ? (line) => console.log(line)
            : null);

      if (logFn) {
        let drawsLine = '';
        if (typeof visualProbe.formatPassReport === 'function') {
          const raw = visualProbe.formatPassReport();
          if (typeof raw === 'string' && raw.length > 0) {
            drawsLine = raw.startsWith('[visual_probe_passes] ')
              ? '[visual_probe_draws] ' + raw.slice('[visual_probe_passes] '.length)
              : raw.startsWith('[visual_probe_draws] ')
                ? raw
                : '[visual_probe_draws] ' + raw;
          }
        }
        if (!drawsLine) {
          drawsLine =
            '[visual_probe_draws] ' +
            JSON.stringify({
              frameIndex: processor.frameCount,
              passCount: framePasses.length,
              totalDraws: drawCount,
              passes: framePasses,
            });
        }
        try {
          logFn(drawsLine);
        } catch (_) {
          // Non-fatal diagnostic log failure.
        }
      }

      if (typeof visualProbe.captureFrameTextures === 'function' && processor.device) {
        const candidates = [];
        const tpExt =
          typeof processor._getTexturePacketsExtension === 'function'
            ? processor._getTexturePacketsExtension()
            : null;
        const tpMeta = tpExt && tpExt._textureMeta ? tpExt._textureMeta : null;
        const procMeta = processor._textureMeta || null;
        const presentTex =
          canvasTexture &&
          canvasTexture.destroyed !== true &&
          (typeof canvasTexture.usage !== 'number' || (canvasTexture.usage & 0x01) !== 0)
            ? canvasTexture
            : swapchainTexture && swapchainTexture.destroyed !== true
              ? swapchainTexture
              : canvasTexture && canvasTexture.destroyed !== true
                ? canvasTexture
                : null;
        if (presentTex) {
          candidates.push({
            id: 'swapchain',
            format: presentTex.format || processor._swapchainFormat || processor.format || 'bgra8unorm',
            width: (presentTex.width | 0) || curWidth,
            height: (presentTex.height | 0) || curHeight,
            dimension: presentTex.dimension || '2d',
            usage: presentTex.usage,
            sampleCount: presentTex.sampleCount !== undefined ? presentTex.sampleCount : 1,
            isSwapchain: true,
            label: typeof presentTex.label === 'string' ? presentTex.label : 'swapchain',
            texture: presentTex,
          });
        }
        const depthTwinMap =
          processor._textureTwins &&
          processor._textureTwins._depthTwinSources &&
          typeof processor._textureTwins._depthTwinSources.get === 'function'
            ? processor._textureTwins._depthTwinSources
            : null;
        if (processor.textures && typeof processor.textures.entries === 'function') {
          for (const [texId, tex] of processor.textures.entries()) {
            if (!tex || tex.destroyed === true) continue;
            const m = (tpMeta && tpMeta.get(texId)) || (procMeta && procMeta.get(texId)) || null;
            const twinEntry = depthTwinMap ? depthTwinMap.get(texId) : null;
            const floatTwin =
              twinEntry &&
              !twinEntry.destroyed &&
              twinEntry.kind === 'depth' &&
              twinEntry.twinTexture &&
              twinEntry.twinTexture.destroyed !== true &&
              (twinEntry.twinFormat === 'r32float' || twinEntry.twinFormat === 'r16float')
                ? twinEntry
                : null;
            const cand = {
              id: texId,
              format: (m && m.format) || tex.format || '',
              width: (m && m.width) || tex.width || 0,
              height: (m && m.height) || tex.height || 0,
              dimension: (m && m.dimension) || tex.dimension || '2d',
              usage: tex.usage !== undefined ? tex.usage : m ? m.usage : undefined,
              sampleCount:
                tex.sampleCount !== undefined
                  ? tex.sampleCount
                  : m && m.sampleCount !== undefined
                    ? m.sampleCount
                    : 1,
              isSwapchain: false,
              label:
                typeof tex.label === 'string'
                  ? tex.label
                  : m && typeof m.label === 'string'
                    ? m.label
                    : null,
              texture: tex,
            };
            if (floatTwin) {
              cand.floatTwinTexture = floatTwin.twinTexture;
              cand.floatTwinFormat = floatTwin.twinFormat;
            }
            candidates.push(cand);
          }
        }
        try {
          const captureOpts = { frameIndex: processor.frameCount };
          if (explicitLogFn) captureOpts.logFn = explicitLogFn;
          const pending = visualProbe.captureFrameTextures(processor.device, candidates, captureOpts);
          if (pending && typeof pending.then === 'function') {
            processor._lastVisualProbeCapturePromise = pending.catch(() => []);
          }
          if (typeof visualProbe.captureFrameIndirect === 'function') {
            const pInd = visualProbe.captureFrameIndirect(processor.device, captureOpts);
            if (pInd && typeof pInd.then === 'function') {
              processor._lastVisualProbeIndirectPromise = pInd.catch(() => null);
            }
          }
        } catch (_) {
          // Non-fatal: visual probe capture must never disrupt presentation.
        }
      }
    };
  }

  const api = {
    installWgpuPassPresentFlushOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassPresentFlushOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
