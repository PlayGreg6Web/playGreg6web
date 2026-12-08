'use strict';

// Intermediate Present coalescing and pre-pass render/compute state replay
// extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassCoalesceOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuPassCoalesceOps(TargetProto, deps) {
    const {
      DRAIN_DEFERRED_OPTS_DEFERRED,
      OVER_LIMIT_BG_META,
      SENTINEL_BOUND_BIND_GROUP,
      SKIP_TELEMETRY_SANITIZE_OPTS,
      clearFrameGroupBindings,
      isSwapchainBeginRenderPass,
      validateBindGroupSlotAndOffsets,
      submitSingleCommandBuffer,
    } = deps;

    TargetProto._clearCoalescePrePassState = function _clearCoalescePrePassState() {
      const vbs = this._coalescePrePassVbs;
      for (let s = 0; s < 8; s += 1) {
        vbs[s].valid = false;
      }
      this._coalescePrePassIb.valid = false;
      const bgs = this._coalescePrePassBgs;
      for (let g = 0; g < 4; g += 1) {
        bgs[g].kind = 0;
        bgs[g].bindGroup = null;
        bgs[g].dynamicOffsets = null;
        bgs[g].cmd = null;
      }
      this._coalescePrePassViewport.valid = false;
      this._coalescePrePassScissor.valid = false;
      this._coalescePrePassRunCmds.length = 0;
    };

    TargetProto._bindRenderPipelineOnPass = function _bindRenderPipelineOnPass(processor, pass, pipelineId, fallbackPipeline, renderStateExt) {
      const ps = processor._presentState;
      if (processor._pipelineBudget) processor._pipelineBudget.noteUsed('render', pipelineId);
      ps.activePipelineId = pipelineId;
      ps.activePipelineMeta = processor._pipelineMeta.get(pipelineId) || null;
      ps.specializedActiveKey = null;
      ps.autoLayoutBoundGroupsMask = 0;
      ps.activePipelinePassPending = false;
      ps.activePipelinePassIncompatible = false;
      ps.activePipelinePassFormatsChecked = null;
      if (renderStateExt && typeof renderStateExt._onPassPipelineLayoutChange === 'function') {
        const isAutoRender = Boolean(
          renderStateExt.renderPipelineAutoLayoutMeta &&
            renderStateExt.renderPipelineAutoLayoutMeta.has(pipelineId)
        );
        const rLayoutId =
          !isAutoRender && ps.activePipelineMeta && ps.activePipelineMeta.layoutId
            ? ps.activePipelineMeta.layoutId
            : 0;
        renderStateExt._onPassPipelineLayoutChange(
          pass,
          rLayoutId > 0 ? rLayoutId : -(pipelineId || 1),
          'render'
        );
      }
      const basePipeline = processor.pipelines.get(pipelineId) || fallbackPipeline || null;
      if (basePipeline) {
        const compatRes = this._resolvePassCompatibleRenderPipeline(
          processor,
          pipelineId,
          basePipeline,
          renderStateExt,
          this._scratchPassCompatResult
        );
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
      }
    };

    TargetProto._applyCoalescePrePassState = function _applyCoalescePrePassState(processor, pass, renderStateExt, passControl) {
      const vbs = this._coalescePrePassVbs;
      for (let s = 0; s < 8; s += 1) {
        const slot = vbs[s];
        if (!slot.valid) continue;
        const buffer = processor.buffers.get(slot.bufferId);
        if (buffer) {
          processor._bindPresentVertexBuffer(s, slot.bufferId, buffer, slot.offset);
          try {
            processor._passSetVertexBuffer(pass, s, buffer, slot.offset, slot.size);
          } catch (err) {
            processor._recordOpValidationError('SetVertexBuffer', err);
          }
        }
      }
      const ib = this._coalescePrePassIb;
      if (ib.valid) {
        const buffer = processor.buffers.get(ib.bufferId);
        if (buffer) {
          try {
            processor._passSetIndexBuffer(pass, buffer, ib.indexFormat, ib.offset, ib.size);
          } catch (err) {
            processor._recordOpValidationError('SetIndexBuffer', err);
          }
        }
      }
      const vp = this._coalescePrePassViewport;
      if (vp.valid) {
        try {
          processor._passSetViewport(pass, vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth);
        } catch (err) {
          processor._recordOpValidationError('SetViewport', err);
        }
      }
      const sc = this._coalescePrePassScissor;
      if (sc.valid) {
        try {
          processor._passSetScissorRect(pass, sc.x, sc.y, sc.width, sc.height);
        } catch (err) {
          processor._recordOpValidationError('SetScissorRect', err);
        }
      }
      const runCmds = this._coalescePrePassRunCmds;
      for (let r = 0, rLen = runCmds.length; r < rLen; r += 1) {
        const rCmd = runCmds[r];
        if (!rCmd || typeof rCmd.run !== 'function') continue;
        try {
          rCmd.run(passControl);
        } catch (err) {
          const rMeta = rCmd._wgpuMeta || null;
          processor._recordOpValidationError(
            rMeta && rMeta.kind ? rMeta.kind : 'RenderStatePassCommand',
            err
          );
        }
      }
      const bgs = this._coalescePrePassBgs;
      for (let g = 0; g < 4; g += 1) {
        const slot = bgs[g];
        if (slot.kind === 1) {
          const bg = processor.bindGroups.get(slot.bindGroupId) || slot.bindGroup || null;
          const bgMeta = processor._bindGroupMeta.get(slot.bindGroupId) || null;
          const isOverLimitBg = Boolean(
            (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
          );
          if (isOverLimitBg && !bg) {
            processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, null, bgMeta);
            continue;
          }
          if (bg || bgMeta) {
            processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, bg || null, bgMeta);
          }
          if (bg && !isOverLimitBg) {
            const extBgDesc =
              renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(slot.bindGroupId) || null
                : null;
            try {
              const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                processor,
                pass,
                false,
                slot.groupIndex,
                slot.bindGroupId,
                bg,
                extBgDesc,
                slot.dynamicOffsets,
                false,
                renderStateExt,
                null,
                passControl,
                null,
                this._scratchApplyBgResult
              );
              if (bgRes.overLimits) {
                processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
              } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, bgRes.remappedBg, bgMeta);
              }
            } catch (err) {
              processor._recordOpValidationError('SetBindGroup', err);
            }
          }
        } else if (slot.kind === 2 && slot.cmd && typeof slot.cmd.run === 'function') {
          const cmd = slot.cmd;
          const meta = cmd._wgpuMeta || null;
          if (meta && meta.kind === 'setBindGroup2') {
            const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
            const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
            const extBgDesc =
              cmd.bindGroupDesc ||
              (renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                : null);
            const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
            try {
              const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                processor,
                pass,
                false,
                meta.groupIndex,
                meta.bindGroupId,
                bg,
                extBgDesc,
                cmd.offsets || null,
                isAlreadyRemapped,
                renderStateExt,
                cmd,
                passControl,
                cmd,
                this._scratchApplyBgResult
              );
              if (bgRes.ranDirectly && !cmd.bindGroup) {
                processor._invalidateActivePassBindGroup(meta.groupIndex);
              }
              if (!bgRes.isNoop) {
                const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                const isOverLimitBg = Boolean(
                  bgRes.overLimits ||
                    (!effectiveBg &&
                      !bgRes.unbound &&
                      ((bgMeta && bgMeta.overLimits === true) ||
                        (extBgDesc && extBgDesc.overLimits === true)))
                );
                processor._bindPresentBindGroup(
                  meta.groupIndex,
                  meta.bindGroupId,
                  isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                  isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                );
              }
            } catch (err) {
              processor._recordOpValidationError('setBindGroup2', err);
            }
          }
        }
      }
    };

    /**
     * Wave-4 (#663) + Render-Parity Fix A: Coalesce a superseded intermediate Present without
     * acquiring the swapchain texture or issuing a redundant swapchain blit. Preserves all staging
     * uploads, compute dispatches, texture copies, and OFFSCREEN render passes (skipping only
     * swapchain-targeting render passes), then resets per-frame pass state.
     */
    TargetProto.coalesceIntermediatePresent = function coalesceIntermediatePresent(processor) {
      const renderStateExt =
        typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : processor.extension || null;
      if (
        processor._passCommands &&
        processor._passCommands.length > 0 &&
        renderStateExt &&
        typeof renderStateExt._preparePassCommandsForFlush === 'function'
      ) {
        renderStateExt._preparePassCommandsForFlush();
      }

      const cmds = processor._passCommands;

      let hasCoalescedGpuWork = false;
      for (let i = 0, n = cmds.length; i < n; i += 1) {
        const cmd = cmds[i];
        if (!cmd) continue;
        const t = cmd.type;
        if (
          t === 'dispatchCompute' ||
          t === 'dispatchIndirect' ||
          t === 'copyTexture' ||
          t === 'copyBufferToTexture' ||
          t === 'copyBuffer' ||
          t === 'readback'
        ) {
          hasCoalescedGpuWork = true;
          break;
        }
        const passOpKind = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;
        if (passOpKind === 'beginRenderPass' && !isSwapchainBeginRenderPass(cmd)) {
          hasCoalescedGpuWork = true;
          break;
        }
      }

      if (!hasCoalescedGpuWork) {
        if (processor._pendingEncoder && processor._hasPendingUploadCommands) {
          processor._flushPendingUploads(false);
        } else if (processor._pendingEncoder) {
          const clearedEnc = processor._pendingEncoder;
          processor._pendingEncoder = null;
          processor._hasPendingUploadCommands = false;
          processor._hasPendingGpuDetile = false;
          if (
            processor._stagingHelper &&
            typeof processor._stagingHelper.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._stagingHelper.clearPendingEncoderTextureWrites(clearedEnc);
          }
          if (
            processor._resourceOps &&
            typeof processor._resourceOps.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._resourceOps.clearPendingEncoderTextureWrites(processor, clearedEnc);
          }
        }
      } else if (processor.device && typeof processor.device.createCommandEncoder === 'function') {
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
        try {
          let encoder = pendingEncoder || processor.device.createCommandEncoder();
          const ps = processor._presentState;
          const passControl = processor._passControl;
          ps.encoder = encoder;
          ps.lastFinishedEncoder = null;
          ps.activeSwapchain = null;
          ps.swapchainTexture = null;
          ps.swapchainView = null;
          ps.activePass = null;
          ps.activePassKind = null;
          ps.renderPassOpened = false;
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
          clearFrameGroupBindings(ps);
          processor._clearPresentPassBindings();

          passControl.encoder = encoder;
          passControl.swapchainTexture = null;
          passControl.swapchainView = null;
          passControl.canvasWidth =
            processor._viewportWidth > 0 ? processor._viewportWidth : undefined;
          passControl.canvasHeight =
            processor._viewportHeight > 0 ? processor._viewportHeight : undefined;
          passControl.swapchainWidth = undefined;
          passControl.swapchainHeight = undefined;

          let inOffscreenRenderPass = false;
          let inSwapchainRenderPass = false;
          let pendingPrePassPipelineId = null;
          let pendingPrePassPipeline = null;
          let hasPrePassState = false;
          this._inCoalescedPresent = true;
          this._clearCoalescePrePassState();
          for (let i = 0, n = cmds.length; i < n; i += 1) {
            const cmd = cmds[i];
            if (!cmd) continue;
            const passOpKind = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;

            if (passOpKind === 'beginRenderPass') {
              if (isSwapchainBeginRenderPass(cmd)) {
                processor._endPresentActivePass();
                inOffscreenRenderPass = false;
                inSwapchainRenderPass = true;
                pendingPrePassPipelineId = null;
                pendingPrePassPipeline = null;
                if (hasPrePassState) {
                  this._clearCoalescePrePassState();
                  hasPrePassState = false;
                }
                continue;
              }
              inSwapchainRenderPass = false;
              inOffscreenRenderPass = false;
              const prePassPipelineId = pendingPrePassPipelineId;
              const prePassPipeline = pendingPrePassPipeline;
              const replayPrePassState = hasPrePassState;
              pendingPrePassPipelineId = null;
              pendingPrePassPipeline = null;
              hasPrePassState = false;
              if (typeof cmd.run === 'function') {
                try {
                  cmd.run(passControl);
                  inOffscreenRenderPass = ps.activePassKind === 'render' && ps.activePass !== null;
                  if (inOffscreenRenderPass) {
                    this._updatePassFormatsFromDecodedBeginRenderPass(processor, cmd._decoded);
                    if (prePassPipelineId !== null) {
                      this._bindRenderPipelineOnPass(
                        processor,
                        ps.activePass,
                        prePassPipelineId,
                        prePassPipeline,
                        renderStateExt
                      );
                    }
                    if (replayPrePassState) {
                      this._applyCoalescePrePassState(processor, ps.activePass, renderStateExt, passControl);
                    }
                  }
                } catch (err) {
                  processor._recordOpValidationError('BeginRenderPass', err);
                  inOffscreenRenderPass = false;
                }
              }
              if (replayPrePassState) {
                this._clearCoalescePrePassState();
              }
              continue;
            }

            if (passOpKind === 'endRenderPass') {
              if (inOffscreenRenderPass) {
                if (typeof cmd.run === 'function') {
                  try {
                    cmd.run(passControl);
                  } catch (err) {
                    processor._recordOpValidationError('EndRenderPass', err);
                  }
                } else {
                  processor._endPresentActivePass();
                }
                inOffscreenRenderPass = false;
              }
              inSwapchainRenderPass = false;
              pendingPrePassPipelineId = null;
              pendingPrePassPipeline = null;
              if (hasPrePassState) {
                this._clearCoalescePrePassState();
                hasPrePassState = false;
              }
              continue;
            }

            if (cmd.type === 'copyTexture' && cmd.copyParams) {
              processor._endPresentActivePass();
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              encoder = ps.encoder;
              if (encoder) {
                try {
                  processor._encodeCopyTextureOnEncoder(encoder, cmd.copyParams);
                } catch (err) {
                  processor._recordOpValidationError(
                    cmd.copyParams.transcode ? 'CopyTextureTranscode' : 'CopyTexture',
                    err
                  );
                }
              }
              continue;
            }

            if (cmd.type === 'copyBuffer') {
              i = this.encodeCopyBufferRun(processor, cmds, i, renderStateExt);
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              encoder = ps.encoder;
              continue;
            }

            if (cmd.type === 'copyBufferToTexture' && typeof cmd.run === 'function') {
              processor._endPresentActivePass();
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              encoder = ps.encoder;
              cmd.run(passControl);
              continue;
            }

            if (cmd.type === 'readback' && typeof cmd.run === 'function') {
              processor._endPresentActivePass();
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              encoder = ps.encoder;
              try {
                cmd.run(passControl);
              } catch (err) {
                processor._recordOpValidationError('Readback', err);
              }
              if (this._cutSubmitAfterBlockingReadback(processor, cmd, cmds[i + 1])) encoder = ps.encoder;
              continue;
            }

            if (cmd.type === 'setComputePipeline') {
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              const pass = processor._ensurePresentComputePass(cmd.pipelineId);
              ps.activeComputePipelineId = cmd.pipelineId;
              ps.activeComputePipeline = null;
              ps.autoLayoutBoundGroupsMask = 0;
              this._computePassHasPipeline = false;
              ps.computePassHasPipeline = false;
              if (renderStateExt && typeof renderStateExt._onPassPipelineLayoutChange === 'function') {
                const cMeta = renderStateExt.computePipelineMeta
                  ? renderStateExt.computePipelineMeta.get(cmd.pipelineId) || null
                  : null;
                const cLayoutId =
                  cMeta && !cMeta.autoLayoutRemap && cMeta.layoutId ? cMeta.layoutId : 0;
                renderStateExt._onPassPipelineLayoutChange(
                  pass,
                  cLayoutId > 0 ? cLayoutId : -(cmd.pipelineId || 1),
                  'compute'
                );
              }
              const pipeline = processor.computePipelines.get(cmd.pipelineId);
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
              } else if (processor._activePassState) {
                processor._activePassState.pipeline = null;
              }
              continue;
            }

            if (cmd.type === 'dispatchCompute') {
              inOffscreenRenderPass = false;
              ps.lastMeshStageSkipped = true;
              const activeComputeId = ps.activeComputePipelineId;
              if (
                activeComputeId !== null &&
                processor.computePipelines.get(activeComputeId) &&
                this._computePassHasPipeline &&
                ps.computePassHasPipeline
              ) {
                const computeG0 =
                  ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
                if (
                  (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
                  (computeG0 && computeG0.overLimits === true && !computeG0.bindGroup)
                ) {
                  this._overLimitDispatchSkips += 1;
                  continue;
                }
                let pass = processor._ensurePresentComputePass();
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, renderStateExt)) {
                  if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                    this._overLimitDispatchSkips += 1;
                  } else {
                    this._bglMismatchDispatchSkips += 1;
                    processor._unboundBindGroupCount += 1;
                  }
                  continue;
                }
                if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, renderStateExt)) {
                  this._bglMismatchDispatchSkips += 1;
                  continue;
                }
                const aliasedPass = this._resolveAliasesBeforeComputeDispatch(processor);
                if (aliasedPass) pass = aliasedPass;
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (
                  !this._verifyComputePassBindGroupsBeforeDispatch(
                    processor,
                    pass,
                    activeComputeId,
                    'DispatchCompute',
                    renderStateExt
                  )
                ) {
                  continue;
                }
                try {
                  pass.dispatchWorkgroups(cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ);
                  ps.lastMeshStageSkipped = false;
                  processor._computeDispatchCount += 1;
                  if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
                  this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, renderStateExt);
                  this._noteComputeDispatchAndMaybeSplitPass(processor, renderStateExt);
                } catch (err) {
                  processor._recordOpValidationError('DispatchCompute', err);
                }
              } else {
                this._noPipelineDispatchSkips += 1;
              }
              continue;
            }

            if (cmd.type === 'dispatchIndirect') {
              inOffscreenRenderPass = false;
              ps.lastMeshStageSkipped = true;
              const activeComputeId = ps.activeComputePipelineId;
              if (
                activeComputeId !== null &&
                processor.computePipelines.get(activeComputeId) &&
                this._computePassHasPipeline &&
                ps.computePassHasPipeline
              ) {
                const computeIndG0 =
                  ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
                if (
                  (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
                  (computeIndG0 && computeIndG0.overLimits === true && !computeIndG0.bindGroup)
                ) {
                  this._overLimitDispatchSkips += 1;
                  continue;
                }
                const buf = this._validateIndirectForPass(
                  processor,
                  'dispatchIndirect',
                  'DispatchIndirect',
                  cmd.bufferId,
                  cmd.offset,
                  false
                );
                if (!buf) {
                  continue;
                }
                let pass = processor._ensurePresentComputePass();
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, renderStateExt)) {
                  if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                    this._overLimitDispatchSkips += 1;
                  } else {
                    this._bglMismatchDispatchSkips += 1;
                    processor._unboundBindGroupCount += 1;
                  }
                  continue;
                }
                if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, renderStateExt)) {
                  this._bglMismatchDispatchSkips += 1;
                  continue;
                }
                const aliasedPass = this._resolveAliasesBeforeComputeDispatch(processor);
                if (aliasedPass) pass = aliasedPass;
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (
                  !this._verifyComputePassBindGroupsBeforeDispatch(
                    processor,
                    pass,
                    activeComputeId,
                    'DispatchIndirect',
                    renderStateExt
                  )
                ) {
                  continue;
                }
                let dispatchBuf = buf;
                let dispatchOff = cmd.offset;
                const indirectAliasRes = this._resolveIndirectBufferAliasForComputeDispatch(
                  processor,
                  buf,
                  cmd.offset,
                  renderStateExt
                );
                if (indirectAliasRes) {
                  if (indirectAliasRes.pass) pass = indirectAliasRes.pass;
                  dispatchBuf = indirectAliasRes.buffer;
                  dispatchOff = indirectAliasRes.offset;
                }
                if (processor._gpuBreadcrumbs) {
                  const capturePass = this._captureIndirectArgsForBreadcrumbs(processor, dispatchBuf, dispatchOff, renderStateExt);
                  if (capturePass) pass = capturePass;
                }
                try {
                  pass.dispatchWorkgroupsIndirect(dispatchBuf, dispatchOff);
                  ps.lastMeshStageSkipped = false;
                  processor._computeDispatchCount += 1;
                  if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
                  this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, renderStateExt);
                  this._noteComputeDispatchAndMaybeSplitPass(processor, renderStateExt);
                } catch (err) {
                  processor._recordOpValidationError('DispatchIndirect', err);
                }
              } else {
                this._noPipelineDispatchSkips += 1;
              }
              continue;
            }

            if (cmd.type === 'setBindGroup') {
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
                continue;
              }
              if (inOffscreenRenderPass && ps.activePassKind === 'render' && ps.activePass) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                  continue;
                }
                if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (bg && !isOverLimitBg) {
                  const extBgDesc =
                    renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                      : null;
                  try {
                    const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                      processor,
                      ps.activePass,
                      false,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets,
                      false,
                      renderStateExt,
                      null,
                      passControl,
                      null,
                      this._scratchApplyBgResult
                    );
                    if (bgRes.overLimits) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
                    } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
                    }
                  } catch (err) {
                    processor._recordOpValidationError('SetBindGroup', err);
                  }
                }
              } else if (
                ps.activePassKind === 'compute' ||
                processor._bindGroupKinds.get(cmd.bindGroupId) === 'compute'
              ) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                  continue;
                }
                if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (bg && !isOverLimitBg) {
                  const extBgDesc =
                    renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                      : null;
                  try {
                    const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                      processor,
                      processor._ensurePresentComputePass(),
                      true,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets,
                      false,
                      renderStateExt,
                      null,
                      passControl,
                      null,
                      this._scratchApplyBgResult
                    );
                    if (bgRes.overLimits) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
                    } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
                    }
                  } catch (err) {
                    processor._recordOpValidationError('SetBindGroup', err);
                  }
                }
              } else if (!inSwapchainRenderPass) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                } else if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (cmd.groupIndex >= 0 && cmd.groupIndex < 4) {
                  if (bg && !isOverLimitBg) {
                    const extBgDesc =
                      renderStateExt && renderStateExt.bindGroupDescriptors
                        ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                        : null;
                    this._recordActiveGroupSlot(
                      processor,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets || null
                    );
                  }
                  const slot = this._coalescePrePassBgs[cmd.groupIndex];
                  slot.kind = 1;
                  slot.groupIndex = cmd.groupIndex;
                  slot.bindGroupId = cmd.bindGroupId;
                  slot.bindGroup = cmd.bindGroup || null;
                  slot.dynamicOffsets = cmd.dynamicOffsets || null;
                  slot.cmd = null;
                  hasPrePassState = true;
                }
              }
              continue;
            }

            if (inOffscreenRenderPass && ps.activePassKind === 'render' && ps.activePass) {
              switch (cmd.type) {
                case 'setPipeline': {
                  this._bindRenderPipelineOnPass(
                    processor,
                    ps.activePass,
                    cmd.pipelineId,
                    cmd.pipeline || null,
                    renderStateExt
                  );
                  break;
                }
                case 'setVertexBuffer': {
                  const buffer = processor.buffers.get(cmd.bufferId);
                  if (buffer) {
                    processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
                    try {
                      processor._passSetVertexBuffer(
                        ps.activePass,
                        cmd.slot,
                        buffer,
                        cmd.offset,
                        cmd.size
                      );
                    } catch (err) {
                      processor._recordOpValidationError('SetVertexBuffer', err);
                    }
                  }
                  break;
                }
                case 'setIndexBuffer': {
                  const buffer = processor.buffers.get(cmd.bufferId);
                  if (buffer) {
                    try {
                      processor._passSetIndexBuffer(
                        ps.activePass,
                        buffer,
                        cmd.indexFormat,
                        cmd.offset,
                        cmd.size
                      );
                    } catch (err) {
                      processor._recordOpValidationError('SetIndexBuffer', err);
                    }
                  }
                  break;
                }
                case 'setViewport': {
                  try {
                    processor._passSetViewport(
                      ps.activePass,
                      cmd.x,
                      cmd.y,
                      cmd.width,
                      cmd.height,
                      cmd.minDepth,
                      cmd.maxDepth
                    );
                  } catch (err) {
                    processor._recordOpValidationError('SetViewport', err);
                  }
                  break;
                }
                case 'setScissorRect': {
                  try {
                    processor._passSetScissorRect(ps.activePass, cmd.x, cmd.y, cmd.width, cmd.height);
                  } catch (err) {
                    processor._recordOpValidationError('SetScissorRect', err);
                  }
                  break;
                }
                case 'setBlendConstant': {
                  try {
                    processor._passSetBlendConstant(ps.activePass, cmd.r, cmd.g, cmd.b, cmd.a);
                  } catch (err) {
                    processor._recordOpValidationError('SetBlendConstant', err);
                  }
                  break;
                }
                case 'setStencilReference': {
                  try {
                    processor._passSetStencilReference(ps.activePass, cmd.reference);
                  } catch (err) {
                    processor._recordOpValidationError('SetStencilReference', err);
                  }
                  break;
                }
                case 'draw':
                  processor._executePresentRenderDraw('Draw', cmd, false);
                  break;
                case 'drawIndexed':
                  processor._executePresentRenderDraw('DrawIndexed', cmd, true);
                  break;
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
                  if (buffer) {
                    processor._executePresentRenderDraw(opName, cmd, indexed, buffer);
                  }
                  break;
                }
                case 'visualProbePendingSkip':
                  if (
                    ((this._visualProbe && this._visualProbe.enabled) ||
                      (processor._visualProbe && processor._visualProbe.enabled)) &&
                    this._visualProbePass &&
                    typeof this._recordVisualProbeEarlySkip === 'function'
                  ) {
                    this._recordVisualProbeEarlySkip(processor, cmd.pipelineId);
                  }
                  break;
                default:
                  if (typeof cmd.run === 'function') {
                    const meta = cmd._wgpuMeta || null;
                    try {
                      if (meta && meta.kind === 'setBindGroup2' && ps.activePass) {
                        const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                        const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                        const extBgDesc =
                          cmd.bindGroupDesc ||
                          (renderStateExt && renderStateExt.bindGroupDescriptors
                            ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                            : null);
                        const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                        const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                          processor,
                          ps.activePass,
                          false,
                          meta.groupIndex,
                          meta.bindGroupId,
                          bg,
                          extBgDesc,
                          cmd.offsets || null,
                          isAlreadyRemapped,
                          renderStateExt,
                          cmd,
                          passControl,
                          cmd,
                          this._scratchApplyBgResult
                        );
                        if (bgRes.ranDirectly && !cmd.bindGroup) {
                          processor._invalidateActivePassBindGroup(meta.groupIndex);
                        }
                        if (!bgRes.isNoop) {
                          const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                          const isOverLimitBg = Boolean(
                            bgRes.overLimits ||
                              (!effectiveBg &&
                                !bgRes.unbound &&
                                ((bgMeta && bgMeta.overLimits === true) ||
                                  (extBgDesc && extBgDesc.overLimits === true)))
                          );
                          processor._bindPresentBindGroup(
                            meta.groupIndex,
                            meta.bindGroupId,
                            isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                            isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                          );
                        }
                      } else {
                        cmd.run(passControl);
                      }
                    } catch (err) {
                      processor._recordOpValidationError(
                        meta && meta.kind ? meta.kind : 'RenderStatePassCommand',
                        err
                      );
                    }
                  }
                  break;
              }
              continue;
            }

            if (ps.activePassKind === 'compute' && typeof cmd.run === 'function') {
              const meta = cmd._wgpuMeta || null;
              try {
                if (meta && meta.kind === 'setBindGroup2' && ps.activePass) {
                  const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                  const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                  const extBgDesc =
                    cmd.bindGroupDesc ||
                    (renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                      : null);
                  const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                  const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                    processor,
                    ps.activePass,
                    true,
                    meta.groupIndex,
                    meta.bindGroupId,
                    bg,
                    extBgDesc,
                    cmd.offsets || null,
                    isAlreadyRemapped,
                    renderStateExt,
                    cmd,
                    passControl,
                    cmd,
                    this._scratchApplyBgResult
                  );
                  if (bgRes.ranDirectly && !cmd.bindGroup) {
                    processor._invalidateActivePassBindGroup(meta.groupIndex);
                  }
                  if (!bgRes.isNoop) {
                    const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                    const isOverLimitBg = Boolean(
                      bgRes.overLimits ||
                        (!effectiveBg &&
                          !bgRes.unbound &&
                          ((bgMeta && bgMeta.overLimits === true) ||
                            (extBgDesc && extBgDesc.overLimits === true)))
                    );
                    processor._bindPresentBindGroup(
                      meta.groupIndex,
                      meta.bindGroupId,
                      isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                      isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                    );
                  }
                } else {
                  cmd.run(passControl);
                }
              } catch (err) {
                processor._recordOpValidationError(
                  meta && meta.kind ? meta.kind : 'RenderStatePassCommand',
                  err
                );
              }
              continue;
            }

            if (!inSwapchainRenderPass) {
              if (cmd.type === 'setPipeline') {
                if (ps.activePassKind === 'compute') {
                  processor._endPresentActivePass();
                }
                pendingPrePassPipelineId = cmd.pipelineId;
                pendingPrePassPipeline = cmd.pipeline || null;
                ps.activePipelineId = cmd.pipelineId;
                ps.activePipelineMeta = processor._pipelineMeta.get(cmd.pipelineId) || null;
                ps.activePipeline = null;
                ps.specializedActiveKey = null;
                ps.autoLayoutBoundGroupsMask = 0;
                ps.activePipelinePassPending = false;
                ps.activePipelinePassIncompatible = false;
                ps.activePipelinePassFormatsChecked = null;
                continue;
              }
              if (cmd.type === 'setVertexBuffer') {
                const buffer = processor.buffers.get(cmd.bufferId);
                if (buffer) {
                  processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
                  if (cmd.slot >= 0 && cmd.slot < 8) {
                    const slot = this._coalescePrePassVbs[cmd.slot];
                    slot.valid = true;
                    slot.bufferId = cmd.bufferId;
                    slot.offset = cmd.offset;
                    slot.size = cmd.size;
                    hasPrePassState = true;
                  }
                }
                continue;
              }
              if (cmd.type === 'setIndexBuffer') {
                const buffer = processor.buffers.get(cmd.bufferId);
                if (buffer) {
                  const ib = this._coalescePrePassIb;
                  ib.valid = true;
                  ib.bufferId = cmd.bufferId;
                  ib.indexFormat = cmd.indexFormat;
                  ib.offset = cmd.offset;
                  ib.size = cmd.size;
                  hasPrePassState = true;
                }
                continue;
              }
              if (cmd.type === 'setViewport') {
                const vp = this._coalescePrePassViewport;
                vp.valid = true;
                vp.x = cmd.x;
                vp.y = cmd.y;
                vp.width = cmd.width;
                vp.height = cmd.height;
                vp.minDepth = cmd.minDepth;
                vp.maxDepth = cmd.maxDepth;
                hasPrePassState = true;
                continue;
              }
              if (cmd.type === 'setScissorRect') {
                const sc = this._coalescePrePassScissor;
                sc.valid = true;
                sc.x = cmd.x;
                sc.y = cmd.y;
                sc.width = cmd.width;
                sc.height = cmd.height;
                hasPrePassState = true;
                continue;
              }
              if (
                cmd.type === 'draw' ||
                cmd.type === 'drawIndexed' ||
                cmd.type === 'drawIndirect' ||
                cmd.type === 'drawIndexedIndirect'
              ) {
                if (hasPrePassState) {
                  this._clearCoalescePrePassState();
                  hasPrePassState = false;
                }
                continue;
              }
              if (typeof cmd.run === 'function') {
                const meta = cmd._wgpuMeta || null;
                if (meta && meta.kind === 'setBindGroup2' && meta.groupIndex >= 0 && meta.groupIndex < 4) {
                  if (!cmd._isNoopBindGroup) {
                    const preBg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                    const preBgDesc =
                      cmd.bindGroupDesc ||
                      (renderStateExt && renderStateExt.bindGroupDescriptors
                        ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                        : null);
                    this._recordActiveGroupSlot(
                      processor,
                      meta.groupIndex,
                      meta.bindGroupId,
                      preBg,
                      preBgDesc,
                      cmd.offsets || null,
                      SKIP_TELEMETRY_SANITIZE_OPTS
                    );
                  }
                  const slot = this._coalescePrePassBgs[meta.groupIndex];
                  slot.kind = 2;
                  slot.groupIndex = meta.groupIndex;
                  slot.bindGroupId = meta.bindGroupId;
                  slot.bindGroup = null;
                  slot.dynamicOffsets = null;
                  slot.cmd = cmd;
                  hasPrePassState = true;
                } else if (!meta && cmd.type === 'renderState' && this._coalescePrePassRunCmds.length < 16) {
                  this._coalescePrePassRunCmds.push(cmd);
                  hasPrePassState = true;
                }
              }
            }
          }

          ps.allowMidFrameSubmitSplit = false;
          processor._endPresentActivePass();
          const finalEncoder = ps.encoder;
          passControl.encoder = null;
          ps.encoder = null;
          ps.lastFinishedEncoder = null;

          let timerResolved = false;
          if (ps.timerSupported && typeof processor.passTimer.resolveFrame === 'function') {
            timerResolved = Boolean(processor.passTimer.resolveFrame(finalEncoder));
          }
          const cb = finalEncoder ? finalEncoder.finish() : null;
          let submitted = false;
          if (cb && processor.device.queue && typeof processor.device.queue.submit === 'function') {
            const submitStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
            if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('present');
            if (submitSingleCommandBuffer) {
              submitSingleCommandBuffer(processor.device.queue, cb, this._scratchSubmitList, this._reusePassDescScratch);
            } else {
              processor.device.queue.submit([cb]);
            }
            submitted = true;
            if (processor._gpuStallWarnMs > 0) {
              processor._maybeWarnGpuStall(
                'queue.submit',
                submitStartMs,
                null,
                processor._frameDrawsThisFrame,
                processor._computeDispatchCount
              );
            }
            if (
              timerResolved &&
              processor.passTimer &&
              typeof processor.passTimer.flushReadbacks === 'function'
            ) {
              const rp = Promise.resolve(processor.passTimer.flushReadbacks()).then(
                (results) => {
                  if (Array.isArray(results) && results.length > 0 && !processor._destroyed) {
                    const latest = results[results.length - 1];
                    if (latest) processor._lastPassTimings = latest;
                    return latest || null;
                  }
                  return null;
                },
                () => null
              );
              processor._pendingTimerReadbacks.add(rp);
              rp.finally(() => {
                processor._pendingTimerReadbacks.delete(rp);
              });
            }
          }
          if (
            typeof processor._startRecordedReadbacks === 'function' &&
            Array.isArray(processor._recordedReadbacks) &&
            processor._recordedReadbacks.length > 0
          ) {
            processor._startRecordedReadbacks(submitted);
          }
        } catch (err) {
          processor._notePresentSubmitFailure(err);
          if (
            typeof processor._startRecordedReadbacks === 'function' &&
            Array.isArray(processor._recordedReadbacks) &&
            processor._recordedReadbacks.length > 0
          ) {
            processor._startRecordedReadbacks(false);
          }
        } finally {
          const ps = processor._presentState;
          const passControl = processor._passControl;
          if (ps) {
            ps.allowMidFrameSubmitSplit = false;
          }
          if (ps && (ps.activePass || ps.activePassKind !== null)) {
            processor._endPresentActivePass();
          } else {
            processor._clearPresentPassBindings();
          }
          if (ps) {
            ps.encoder = null;
            ps.lastFinishedEncoder = null;
            ps.activeSwapchain = null;
            ps.swapchainTexture = null;
            ps.swapchainView = null;
            ps.activePass = null;
            ps.activePassKind = null;
            ps.cachedFrameSummary = null;
          }
          if (passControl) {
            passControl.encoder = null;
            passControl.swapchainTexture = null;
            passControl.swapchainView = null;
          }
          this._inCoalescedPresent = false;
          this._clearCoalescePrePassState();
        }
      }

      if (processor._deferredGpuDestroys.length > 0) {
        processor._drainDeferredGpuDestroys(null, DRAIN_DEFERRED_OPTS_DEFERRED);
      }
      processor._resetFrameState();
      processor._coalescedPresents += 1;
      processor._pumpPrewarmBridge();
    };
  }

  const api = {
    installWgpuPassCoalesceOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassCoalesceOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
