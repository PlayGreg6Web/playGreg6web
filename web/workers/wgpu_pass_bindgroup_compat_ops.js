'use strict';

// Explicit/auto-layout bind-group compatibility verification and auto-layout
// guard remapping extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassBindGroupCompatOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuPassBindGroupCompatOps(TargetProto, deps) {
    const {
      SKIP_TELEMETRY_SANITIZE_OPTS,
      areBglEntriesCompatible,
      canEmitRenderBindGroupImmediately,
      dynamicOffsetsEqual,
      isLiveBindGroup,
      recordSingleBindGroupReadUsages,
      resolveBindGroupCodec,
    } = deps;

    TargetProto._verifyComputePassBindGroupsBeforeDispatch = function _verifyComputePassBindGroupsBeforeDispatch(processor, pass, activeComputeId, opName, rsExt) {
      const ps = processor._presentState;
      if (!ps || !pass) return false;
      const activePipe =
        ps.activeComputePipeline ||
        (activeComputeId !== null && activeComputeId !== undefined && processor.computePipelines
          ? processor.computePipelines.get(activeComputeId) || null
          : null);
      if (!activePipe || activePipe.destroyed === true) return false;

      const bgCodec = resolveBindGroupCodec();
      const isAuto = Boolean(
        rsExt &&
          bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, true, activeComputeId, activePipe)
      );
      const requiredMask = isAuto
        ? this._resolveAutoComputeRequiredGroupsMask(processor, activeComputeId, activePipe, rsExt)
        : this._resolveExplicitRequiredGroupsMask(
            processor,
            true,
            activeComputeId,
            activePipe,
            rsExt
          );
      if (requiredMask === 0) return true;

      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      const plMeta =
        !isAuto && rsExt
          ? this._resolveExplicitPipelineLayoutMeta(processor, true, activeComputeId, rsExt)
          : null;
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;

      for (let g = 0; g < 4; g += 1) {
        if ((requiredMask & (1 << g)) === 0) continue;
        const curPassBg = passBgs ? passBgs[g] : null;
        if (isLiveBindGroup(curPassBg)) continue;

        // Last-chance physical recovery onto `pass` for slot `g`.
        if (!isAuto) {
          const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
          const curActiveBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
          const bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
          const bgDesc =
            (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
            (rsExt && rsExt.bindGroupDescriptors && bgId > 0
              ? rsExt.bindGroupDescriptors.get(bgId) || null
              : null);
          let bound = false;
          if (isLiveBindGroup(curActiveBg) && !curActiveBg._remappedForPipeline && !curActiveBg._aliasDesc) {
            const actualBglId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
            if (
              expectedBglId === 0 ||
              actualBglId === 0 ||
              areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)
            ) {
              bound = this._bindExplicitGroupOnPass(
                processor,
                pass,
                g,
                curActiveBg,
                bgId,
                bgDesc,
                rsExt,
                true
              );
            }
          }
          if (!bound && bgId > 0) {
            bound = Boolean(
              this._tryRebindRawExplicitBindGroup(
                processor,
                pass,
                g,
                bgId,
                expectedBglId,
                rsExt,
                false
              )
            );
          }
        } else {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask & ~(1 << g)) >>> 0;
          this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt, false);
        }

        const verifiedBg = passBgs
          ? passBgs[g]
          : ps.activeGroupBindGroups
            ? ps.activeGroupBindGroups[g]
            : null;
        if (!isLiveBindGroup(verifiedBg)) {
          this._bglMismatchDispatchSkips += 1;
          processor._unboundBindGroupCount += 1;
          processor._recordOpValidationError(
            opName,
            `skipped ${opName} on compute pipeline ${activeComputeId}: required @group(${g}) bind group is not bound on active compute pass`
          );
          return false;
        }
      }
      return true;
    };

    TargetProto._ensureExplicitLayoutGroupsCompatible = function _ensureExplicitLayoutGroupsCompatible(processor, pass, isCompute, rsExt, deferBind = false) {
      const ps = processor._presentState;
      const bgCodec = resolveBindGroupCodec();
      if (!ps || !pass || !rsExt) return true;
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      if (activeId === null || activeId === undefined) return true;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (processor.computePipelines ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (processor.pipelines ? processor.pipelines.get(activeId) || null : null);
      if (!activePipe) return true;
      const isAuto = Boolean(
        bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)
      );
      if (isAuto) return true;

      const plMeta = this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt);
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
      const requiredMask = plMeta && typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
      const bglMap = rsExt.bindGroupLayouts || null;
      const maxGroup = groupBglIds ? Math.min(4, groupBglIds.length) : 4;
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;

      for (let g = 0; g < maxGroup; g += 1) {
        const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
        const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
        const isEmptyExplicitBgl = Boolean(
          bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
        );
        const isRequired =
          (requiredMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyExplicitBgl);
        const isDeferredSlot = Boolean(!isCompute && (ps.deferredRenderBindGroupsMask & (1 << g)) !== 0);
        const curPassBg = passBgs ? passBgs[g] : null;
        const curActiveBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const effectiveBg = isDeferredSlot ? curActiveBg || null : curPassBg || curActiveBg || null;
        const bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const bgDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt.bindGroupDescriptors && bgId > 0 ? rsExt.bindGroupDescriptors.get(bgId) || null : null);

        const isAutoRemappedBg = Boolean(
          effectiveBg && (effectiveBg._remappedForPipeline || effectiveBg._aliasDesc)
        );
        if (isAutoRemappedBg) {
          const recovered = this._tryRebindRawExplicitBindGroup(
            processor,
            pass,
            g,
            bgId,
            expectedBglId,
            rsExt,
            deferBind
          );
          if (recovered) {
            continue;
          }
          if (isRequired || !plMeta) {
            if (isCompute) processor._unboundBindGroupCount += 1;
            return false;
          }
          continue;
        }

        if (expectedBglId > 0 && effectiveBg) {
          const actualBglId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
          if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)) {
            const recovered = this._tryRebindRawExplicitBindGroup(
              processor,
              pass,
              g,
              bgId,
              expectedBglId,
              rsExt,
              deferBind
            );
            if (recovered) {
              continue;
            }
            return false;
          }
        }

        // For compute dispatches, every required group 0..3 MUST be physically bound on `pass`
        // (`processor._activePassState.bindGroups[g]`). Bind compatible `ps.activeGroupBindGroups[g]`
        // or recover from `processor.bindGroups` if missing; otherwise skip cleanly so Dawn never
        // encodes `No bind group set at group index g`.
        if (isCompute && isRequired) {
          const boundOnPass = passBgs ? isLiveBindGroup(passBgs[g]) : isLiveBindGroup(effectiveBg);
          if (!boundOnPass) {
            let recovered = false;
            if (isLiveBindGroup(curActiveBg) && !curActiveBg._remappedForPipeline && !curActiveBg._aliasDesc) {
              recovered = this._bindExplicitGroupOnPass(
                processor,
                pass,
                g,
                curActiveBg,
                bgId,
                bgDesc,
                rsExt,
                true
              );
            }
            if (!recovered && bgId > 0) {
              recovered = Boolean(
                this._tryRebindRawExplicitBindGroup(
                  processor,
                  pass,
                  g,
                  bgId,
                  expectedBglId,
                  rsExt,
                  false
                )
              );
            }
            if (
              !recovered &&
              ps.frameGroupBindGroups &&
              (g > 0 ||
                (ps.frameGroupPassKinds &&
                  (ps.frameGroupPassKinds[0] === 'compute' ||
                    ps.frameGroupPassKinds[0] === 'prepass')))
            ) {
              const fBg = ps.frameGroupBindGroups[g];
              const fId = ps.frameGroupIds ? ps.frameGroupIds[g] : 0;
              const fDesc =
                (ps.frameGroupDescs ? ps.frameGroupDescs[g] : null) ||
                (rsExt.bindGroupDescriptors && fId > 0
                  ? rsExt.bindGroupDescriptors.get(fId) || null
                  : null);
              if (isLiveBindGroup(fBg) && !fBg._remappedForPipeline && !fBg._aliasDesc) {
                const fLayoutId = fDesc && typeof fDesc.layoutId === 'number' ? fDesc.layoutId : 0;
                if (
                  expectedBglId === 0 ||
                  fLayoutId === 0 ||
                  areBglEntriesCompatible(rsExt, fLayoutId, expectedBglId)
                ) {
                  if (ps.activeGroupDynamicOffsets && ps.frameGroupDynamicOffsets) {
                    ps.activeGroupDynamicOffsets[g] = ps.frameGroupDynamicOffsets[g];
                  }
                  recovered = this._bindExplicitGroupOnPass(
                    processor,
                    pass,
                    g,
                    fBg,
                    fId,
                    fDesc,
                    rsExt,
                    true
                  );
                  if (recovered && fId > 0 && ps.activeGroupIds) {
                    ps.activeGroupIds[g] = fId;
                  }
                }
              }
            }
            const nowBound = passBgs
              ? isLiveBindGroup(passBgs[g])
              : isLiveBindGroup(ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null);
            if (!nowBound) {
              processor._unboundBindGroupCount += 1;
              return false;
            }
          }
        }
      }
      return true;
    };

    function writeApplyBgResult(
      out,
      remappedBg,
      overLimits,
      isNoop = false,
      deferred = false,
      unbound = false,
      ranDirectly = false
    ) {
      out.handled = true;
      out.remappedBg = remappedBg;
      out.overLimits = overLimits;
      out.isNoop = isNoop;
      out.deferred = deferred;
      out.unbound = unbound;
      out.ranDirectly = ranDirectly;
      return out;
    }

    TargetProto._recordDeferredBindGroupSlot = function _recordDeferredBindGroupSlot(
      processor,
      ps,
      rsExt,
      groupIndex,
      prevBit,
      prevWasDeferred,
      prevActiveBg,
      prevActiveDyn,
      prevStateGen,
      isFromV2,
      bindGroupDesc,
      effBg,
      effDesc,
      effDyn,
      isRemappedFlag,
      outResult
    ) {
      const out = outResult || this._scratchApplyBgResult;
      if (!effBg) {
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask =
          (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
        return writeApplyBgResult(out, null, false, false, true, false, false);
      }
      ps.activeGroupBindGroups[groupIndex] = effBg;
      if (effDesc) ps.activeGroupDescs[groupIndex] = effDesc;
      ps.activeGroupDynamicOffsets[groupIndex] = effDyn;
      if (
        prevWasDeferred &&
        prevActiveBg === effBg &&
        effBg.destroyed !== true &&
        dynamicOffsetsEqual(prevActiveDyn, effDyn)
      ) {
        if (isFromV2) {
          if (
            rsExt &&
            rsExt.elideRedundantState &&
            !rsExt._flushHasV1BindGroup &&
            (!isRemappedFlag || rsExt.elideRemappedBindGroups)
          ) {
            rsExt.telemetry.elidedBindGroupSets += 1;
          }
        } else {
          processor._redundantStateCallsSkipped += 1;
          processor._redundantStateSkippedBreakdown.bindGroup += 1;
        }
        ps.bindGroupStateGen = prevStateGen;
      }
      ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | prevBit) >>> 0;
      if (isFromV2) {
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask | prevBit) >>> 0;
      } else {
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
      }
      if (isRemappedFlag) {
        ps.deferredRenderBindGroupIsRemappedMask =
          (ps.deferredRenderBindGroupIsRemappedMask | prevBit) >>> 0;
      } else {
        ps.deferredRenderBindGroupIsRemappedMask =
          (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
      }
      const writableTexIds =
        (effDesc && effDesc.writableStorageTexIds) ||
        (effBg && effBg._aliasDesc && effBg._aliasDesc.writableStorageTexIds) ||
        (bindGroupDesc && bindGroupDesc.writableStorageTexIds) ||
        null;
      if (writableTexIds) {
        const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
        if (twins && typeof twins.markTextureWritten === 'function') {
          for (let ti = 0; ti < writableTexIds.length; ti += 1) {
            twins.markTextureWritten(writableTexIds[ti]);
          }
        }
      }
      return writeApplyBgResult(out, effBg, false, false, true, false, false);
    };

    TargetProto._applyBindGroupWithAutoLayoutGuard = function _applyBindGroupWithAutoLayoutGuard(
      processor,
      pass,
      isCompute,
      groupIndex,
      bindGroupId,
      bindGroup,
      bindGroupDesc,
      dynamicOffsets,
      isAlreadyRemapped,
      rsExt,
      runCmdFn,
      passControl,
      deferRenderCmd = null,
      outResult = null
    ) {
      const out = outResult || {
        handled: true,
        remappedBg: null,
        overLimits: false,
        isNoop: false,
        deferred: false,
        unbound: false,
        ranDirectly: false,
      };
      const ps = processor._presentState;
      if (deferRenderCmd && deferRenderCmd._isNoopBindGroup === true) {
        return writeApplyBgResult(out, null, false, true, false, false, false);
      }
      const hasRunFn = typeof runCmdFn === 'function';
      const runDirectObj =
        !hasRunFn && runCmdFn && typeof runCmdFn.run === 'function' ? runCmdFn : null;
      const hasDirectRun = hasRunFn || runDirectObj !== null;
      const isRenderDeferSlot = Boolean(
        !isCompute && pass && ps && Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 4
      );
      const isFromV2 = Boolean(hasDirectRun || deferRenderCmd);
      const prevBit = isRenderDeferSlot ? 1 << groupIndex : 0;
      const prevWasDeferred = Boolean(isRenderDeferSlot && (ps.deferredRenderBindGroupsMask & prevBit) !== 0);
      const prevActiveBg =
        isRenderDeferSlot && ps.activeGroupBindGroups ? ps.activeGroupBindGroups[groupIndex] : null;
      const prevActiveDyn =
        isRenderDeferSlot && ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[groupIndex] : null;
      const prevStateGen = ps ? ps.bindGroupStateGen || 0 : 0;

      const bgCodec = resolveBindGroupCodec();
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (activeId !== null ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (activeId !== null ? processor.pipelines.get(activeId) || null : null);
      const isAuto = Boolean(
        bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          activePipe &&
          bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)
      );
      const isV2DirectCmd = Boolean(runDirectObj !== null && runDirectObj._rsSetBindGroup);
      const isRawRedundant = Boolean(
        isV2DirectCmd &&
          !isAuto &&
          pass &&
          bindGroup &&
          rsExt &&
          rsExt.elideRedundantState &&
          !rsExt._flushHasV1BindGroup &&
          (!processor._activePassState ||
            (groupIndex >= 0 && groupIndex < 4
              ? processor._activePassState.bindGroups[groupIndex] === bindGroup
              : true)) &&
          typeof rsExt._isPassBindGroupRedundant === 'function' &&
          rsExt._isPassBindGroupRedundant(
            pass,
            groupIndex,
            bindGroup,
            dynamicOffsets,
            isCompute ? 'compute' : 'render'
          )
      );
      const runTelemetryOnce = Boolean(
        isV2DirectCmd &&
          !isAuto &&
          pass &&
          bindGroup &&
          !(activePipe && (bindGroup._remappedForPipeline || bindGroup._aliasDesc)) &&
          !isRawRedundant
      );

      const sanitizedOffsets = this._recordActiveGroupSlot(
        processor,
        groupIndex,
        bindGroupId,
        bindGroup,
        bindGroupDesc,
        dynamicOffsets,
        hasDirectRun && !runTelemetryOnce ? SKIP_TELEMETRY_SANITIZE_OPTS : null
      );
      let setTransientSanitized = false;
      if (hasDirectRun && ps && dynamicOffsets && dynamicOffsets.length > 0) {
        const cachedDesc =
          bindGroupDesc ||
          (ps.activeGroupDescs && groupIndex >= 0 && groupIndex < 4 ? ps.activeGroupDescs[groupIndex] : null);
        if (cachedDesc && cachedDesc.dynamicSlotMeta) {
          ps._lastSanitizedBgId = bindGroupId || 0;
          ps._lastSanitizedBgDesc = cachedDesc;
          ps._lastSanitizedRawOffsets = dynamicOffsets;
          ps._lastSanitizedOffsets = sanitizedOffsets;
          ps._lastSanitizedHasTelemetry = runTelemetryOnce;
          setTransientSanitized = true;
        }
      }
      try {

      if (!isAuto) {
        // Never bind a bind group remapped for a layout:'auto' pipeline onto an explicit pipeline;
        // recover the raw explicit bind group if its layout matches, otherwise skip binding cleanly
        // so the dispatch/draw guard catches it without emitting a mismatched BGL WebGPU error.
        if (activePipe && bindGroup && (bindGroup._remappedForPipeline || bindGroup._aliasDesc)) {
          const plMeta = this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt);
          const expectedBglId =
            plMeta && Array.isArray(plMeta.groupBglIds) && groupIndex >= 0 && groupIndex < plMeta.groupBglIds.length
              ? plMeta.groupBglIds[groupIndex] || 0
              : 0;
          const recovered = this._tryRebindRawExplicitBindGroup(
            processor,
            pass,
            groupIndex,
            bindGroupId,
            expectedBglId,
            rsExt,
            isRenderDeferSlot
          );
          if (recovered) {
            if (isRenderDeferSlot) {
              if (isFromV2) {
                ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask | prevBit) >>> 0;
              } else {
                ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
              }
            }
            return writeApplyBgResult(out, recovered, false, false, isRenderDeferSlot, false, false);
          }
          if (isRenderDeferSlot) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          }
          return writeApplyBgResult(out, null, false, false, false, true, false);
        }
        const effectiveDesc =
          (bindGroup && bindGroup._aliasDesc) ||
          (ps && ps.activeGroupDescs && groupIndex >= 0 && groupIndex < 4 ? ps.activeGroupDescs[groupIndex] : null) ||
          bindGroupDesc ||
          null;
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          let effBg = bindGroup || null;
          let effDesc = effectiveDesc;
          let effDyn = sanitizedOffsets;
          if (deferRenderCmd && typeof deferRenderCmd.resolveForDeferredBind === 'function') {
            const resolved = deferRenderCmd.resolveForDeferredBind(
              passControl,
              this._scratchDeferredBindResolve
            );
            effBg = resolved.bindGroup;
            effDesc = resolved.bindGroupDesc || effDesc;
            effDyn = resolved.dynamicOffsets;
          }
          return this._recordDeferredBindGroupSlot(
            processor, ps, rsExt, groupIndex, prevBit, prevWasDeferred,
            prevActiveBg, prevActiveDyn, prevStateGen, isFromV2, bindGroupDesc,
            effBg, effDesc, effDyn, false, out
          );
        }
        let ranDirectly = false;
        if (hasRunFn) {
          ranDirectly = true;
          runCmdFn(passControl);
        } else if (runDirectObj !== null) {
          ranDirectly = true;
          runDirectObj.run(passControl);
        } else if (pass && bindGroup) {
          processor._passSetBindGroup(pass, groupIndex, bindGroup, sanitizedOffsets);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(
              pass,
              groupIndex,
              bindGroup,
              sanitizedOffsets,
              isCompute ? 'compute' : 'render'
            );
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return writeApplyBgResult(out, bindGroup, false, false, false, false, ranDirectly);
      }
      const isPassCompatVariant = Boolean(
        !isCompute &&
          activeId !== null &&
          activePipe &&
          processor.pipelines &&
          activePipe !== processor.pipelines.get(activeId)
      );
      if (
        isAlreadyRemapped &&
        !isPassCompatVariant &&
        this._isBindGroupRemappedForActivePipeline(bindGroup, bindGroupId, isCompute, activeId, activePipe, rsExt)
      ) {
        bindGroup._remappedForPipeline = activePipe;
        const effectiveDesc =
          bindGroup._aliasDesc ||
          (ps && ps.activeGroupDescs && groupIndex >= 0 && groupIndex < 4 ? ps.activeGroupDescs[groupIndex] : null) ||
          bindGroupDesc ||
          null;
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
        }
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          return this._recordDeferredBindGroupSlot(
            processor, ps, rsExt, groupIndex, prevBit, prevWasDeferred,
            prevActiveBg, prevActiveDyn, prevStateGen, isFromV2, bindGroupDesc,
            bindGroup, bindGroupDesc || null, null, true, out
          );
        }
        let ranDirectly = false;
        if (hasRunFn) {
          ranDirectly = true;
          runCmdFn(passControl);
        } else if (runDirectObj !== null) {
          ranDirectly = true;
          runDirectObj.run(passControl);
        } else if (pass && bindGroup) {
          processor._passSetBindGroup(pass, groupIndex, bindGroup, null);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, groupIndex, bindGroup, null, isCompute ? 'compute' : 'render');
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return writeApplyBgResult(out, bindGroup, false, false, false, false, ranDirectly);
      }
      // For v1 bind groups (layoutId === 0) at group 0 on a non-remap v1 auto pipeline, preserve
      // direct bind if the bind group's layout already matches pipeline.getBindGroupLayout(0).
      if (
        groupIndex === 0 &&
        bindGroup &&
        (!bindGroupDesc || !bindGroupDesc.layoutId) &&
        !(isCompute
          ? rsExt && rsExt.computePipelineMeta && rsExt.computePipelineMeta.get(activeId)?.autoLayoutRemap
          : rsExt && rsExt.renderPipelineAutoLayoutMeta && rsExt.renderPipelineAutoLayoutMeta.get(activeId)?.autoLayoutRemap)
      ) {
        let bgl0 = null;
        try {
          bgl0 = typeof activePipe.getBindGroupLayout === 'function' ? activePipe.getBindGroupLayout(0) : null;
        } catch (_) {
          bgl0 = null;
        }
        const bgLayout = (bindGroup.desc && bindGroup.desc.layout) || (bindGroupDesc && bindGroupDesc.layout) || null;
        if (bgl0 && bgLayout === bgl0) {
          bindGroup._v1DirectForPipeline = activePipe;
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | 1) >>> 0;
          const effectiveDesc =
            bindGroup._aliasDesc ||
            (ps && ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
            bindGroupDesc ||
            null;
          if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
            let effBg = bindGroup;
            let effDesc = effectiveDesc;
            let effDyn = sanitizedOffsets;
            if (deferRenderCmd && typeof deferRenderCmd.resolveForDeferredBind === 'function') {
              const resolved = deferRenderCmd.resolveForDeferredBind(
                passControl,
                this._scratchDeferredBindResolve
              );
              effBg = resolved.bindGroup;
              effDesc = resolved.bindGroupDesc || effDesc;
              effDyn = resolved.dynamicOffsets;
            }
            return this._recordDeferredBindGroupSlot(
              processor, ps, rsExt, groupIndex, prevBit, prevWasDeferred,
              prevActiveBg, prevActiveDyn, prevStateGen, isFromV2, bindGroupDesc,
              effBg, effDesc, effDyn, false, out
            );
          }
          let ranDirectly = false;
          if (hasRunFn) {
            ranDirectly = true;
            runCmdFn(passControl);
          } else if (runDirectObj !== null) {
            ranDirectly = true;
            runDirectObj.run(passControl);
          } else if (pass) {
            processor._passSetBindGroup(pass, 0, bindGroup, sanitizedOffsets);
            if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
              rsExt._recordPassBindGroup(
                pass,
                0,
                bindGroup,
                sanitizedOffsets,
                isCompute ? 'compute' : 'render'
              );
            }
          }
          if (isRenderDeferSlot) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
            recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
          }
          return writeApplyBgResult(out, bindGroup, false, false, false, false, ranDirectly);
        }
      }

      const resolvedDesc =
        bindGroupDesc ||
        (rsExt && typeof bgCodec.resolveBindGroupDescriptor === 'function'
          ? bgCodec.resolveBindGroupDescriptor(rsExt, bindGroupId)
          : null);
      const wgslBindings =
        typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
          ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, isCompute, activeId, groupIndex)
          : null;
      const remapRes =
        rsExt && typeof bgCodec.remapBindGroupForAutoLayout === 'function'
          ? bgCodec.remapBindGroupForAutoLayout(
              rsExt,
              isCompute,
              activeId,
              activePipe,
              groupIndex,
              wgslBindings,
              bindGroupId,
              resolvedDesc,
              dynamicOffsets,
              this._scratchAutoRemapResult
            )
          : this._scratchAutoRemapResult;
      if (!(rsExt && typeof bgCodec.remapBindGroupForAutoLayout === 'function')) {
        remapRes.status = 'empty';
        remapRes.bindGroup = null;
      }
      if (remapRes.status === 'ok' && remapRes.bindGroup) {
        remapRes.bindGroup._remappedForPipeline = activePipe;
        const effectiveDesc = remapRes.bindGroup._aliasDesc || resolvedDesc || null;
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
          if (groupIndex < 4) {
            if (ps.activeGroupBindGroups[groupIndex] !== remapRes.bindGroup) {
              ps.activeGroupBindGroups[groupIndex] = remapRes.bindGroup;
              ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
              ps.lastWatermarkRenderIdentityGen = -1;
              ps.lastWatermarkComputeIdentityGen = -1;
            }
          }
        }
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          return this._recordDeferredBindGroupSlot(
            processor, ps, rsExt, groupIndex, prevBit, prevWasDeferred,
            prevActiveBg, prevActiveDyn, prevStateGen, isFromV2, bindGroupDesc,
            remapRes.bindGroup, resolvedDesc, null, true, out
          );
        }
        if (pass) {
          processor._passSetBindGroup(pass, groupIndex, remapRes.bindGroup, null);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(
              pass,
              groupIndex,
              remapRes.bindGroup,
              null,
              isCompute ? 'compute' : 'render'
            );
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return writeApplyBgResult(out, remapRes.bindGroup, false, false, false, false, false);
      }
      if (remapRes.status === 'over_limit') {
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
        }
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.overLimitGroupsMask = (ps.overLimitGroupsMask | (1 << groupIndex)) >>> 0;
        }
        return writeApplyBgResult(out, null, true, false, false, false, false);
      }
      // Unused group index on a layout:'auto' pipeline (or getBindGroupLayout threw): skip cleanly,
      // and unset any stale bind group left in that slot by a prior pipeline in the same pass.
      if (isRenderDeferSlot) {
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
      }
      if (
        pass &&
        processor._activePassState &&
        Number.isInteger(groupIndex) &&
        groupIndex >= 0 &&
        groupIndex < 4 &&
        processor._activePassState.bindGroups[groupIndex] !== null
      ) {
        try {
          processor._passSetBindGroup(pass, groupIndex, null, null);
        } catch (_) {
          processor._activePassState.bindGroups[groupIndex] = null;
        }
        if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
          rsExt._recordPassBindGroup(pass, groupIndex, null, null, isCompute ? 'compute' : 'render');
        }
      }
      if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
        ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
        if (groupIndex < 4 && ps.activeGroupBindGroups && ps.activeGroupBindGroups[groupIndex] !== null) {
          ps.activeGroupBindGroups[groupIndex] = null;
          ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
          ps.lastWatermarkRenderIdentityGen = -1;
          ps.lastWatermarkComputeIdentityGen = -1;
        }
      }
      return writeApplyBgResult(out, null, false, false, false, true, false);
      } finally {
        if (setTransientSanitized) {
          ps._lastSanitizedBgId = 0;
          ps._lastSanitizedBgDesc = null;
          ps._lastSanitizedRawOffsets = null;
          ps._lastSanitizedOffsets = null;
          ps._lastSanitizedHasTelemetry = false;
        }
      }
    };

    TargetProto._ensureAutoLayoutGroupsBound = function _ensureAutoLayoutGroupsBound(processor, pass, isCompute, rsExt, deferBind = false) {
      const ps = processor._presentState;
      const bgCodec = resolveBindGroupCodec();
      if (!ps || !pass || !bgCodec || !rsExt || typeof bgCodec.isPipelineAutoLayout !== 'function') {
        return true;
      }
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (activeId !== null ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (activeId !== null ? processor.pipelines.get(activeId) || null : null);
      if (!activePipe || !bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)) {
        return true;
      }
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      const autoReqMask = isCompute
        ? this._resolveAutoComputeRequiredGroupsMask(processor, activeId, activePipe, rsExt)
        : 0;
      for (let g = 0; g < 4; g += 1) {
        const bit = 1 << g;
        const groupRequired = isCompute && (autoReqMask & bit) !== 0;
        const curBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const curPassBg = passBgs ? passBgs[g] : null;
        if ((ps.autoLayoutBoundGroupsMask & bit) !== 0) {
          if (isCompute) {
            if (
              isLiveBindGroup(curBg) &&
              (curBg._remappedForPipeline === activePipe || curBg._v1DirectForPipeline === activePipe)
            ) {
              if (passBgs && curPassBg !== curBg) {
                const rebindDyn =
                  curBg._v1DirectForPipeline === activePipe && ps.activeGroupDynamicOffsets
                    ? ps.activeGroupDynamicOffsets[g]
                    : null;
                processor._passSetBindGroup(pass, g, curBg, rebindDyn);
                if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                  rsExt._recordPassBindGroup(pass, g, curBg, rebindDyn, 'compute');
                }
              }
              continue;
            }
            if (!curBg && !groupRequired) {
              continue;
            }
          } else if (
            !curBg ||
            curBg._remappedForPipeline === activePipe ||
            curBg._v1DirectForPipeline === activePipe
          ) {
            continue;
          }
        }
        let bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        let bgDesc = ps.activeGroupDescs ? ps.activeGroupDescs[g] : null;
        let dynOff = ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null;
        if (
          isCompute &&
          !bgId &&
          !bgDesc &&
          ps.frameGroupIds &&
          (g > 0 ||
            (ps.frameGroupPassKinds &&
              (ps.frameGroupPassKinds[0] === 'compute' ||
                ps.frameGroupPassKinds[0] === 'prepass')))
        ) {
          bgId = ps.frameGroupIds[g] || 0;
          bgDesc = ps.frameGroupDescs ? ps.frameGroupDescs[g] : null;
          dynOff = ps.frameGroupDynamicOffsets ? ps.frameGroupDynamicOffsets[g] : null;
        }
        const wgslBindings =
          typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
            ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, isCompute, activeId, g)
            : null;
        const shaderUsesGroup = (Array.isArray(wgslBindings) && wgslBindings.length > 0) || groupRequired;
        if (!shaderUsesGroup && !bgId && !bgDesc) {
          ps.overLimitGroupsMask = ((ps.overLimitGroupsMask || 0) & ~bit) >>> 0;
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        if (Array.isArray(wgslBindings) && wgslBindings.length === 0 && !groupRequired) {
          ps.overLimitGroupsMask = ((ps.overLimitGroupsMask || 0) & ~bit) >>> 0;
          if (g === 0 && ps.group0Entry && ps.group0Entry.overLimits === true && !ps.group0Entry.bindGroup) {
            ps.group0Entry = null;
          }
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        const res = bgCodec.remapBindGroupForAutoLayout(
          rsExt,
          isCompute,
          activeId,
          activePipe,
          g,
          wgslBindings,
          bgId,
          bgDesc,
          dynOff,
          this._scratchAutoRemapResult
        );
        if (res.status === 'over_limit') {
          ps.overLimitGroupsMask = (ps.overLimitGroupsMask | bit) >>> 0;
          return false;
        }
        if (res.status === 'ok' && isLiveBindGroup(res.bindGroup)) {
          res.bindGroup._remappedForPipeline = activePipe;
          const changed = res.bindGroup !== curBg;
          if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[g] = res.bindGroup;
          ps.overLimitGroupsMask = ((ps.overLimitGroupsMask || 0) & ~bit) >>> 0;
          if (g === 0) {
            const prevG0 = ps.group0Entry;
            ps.group0Entry =
              prevG0 && typeof prevG0 === 'object'
                ? { ...prevG0, bindGroup: res.bindGroup, overLimits: false }
                : { bindGroup: res.bindGroup, bindGroupId: bgId || 0, overLimits: false };
          }
          if (deferBind && !isCompute) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | bit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask | bit) >>> 0;
            ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
            ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
            ps.passHasAppliedAliasRemap = false;
            ps.lastWatermarkRenderIdentityGen = -1;
          } else {
            processor._passSetBindGroup(pass, g, res.bindGroup, null);
            if (isCompute && changed) {
              ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
              ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
              ps.passHasAppliedAliasRemap = false;
              ps.lastWatermarkComputeIdentityGen = -1;
            }
            if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
              rsExt._recordPassBindGroup(pass, g, res.bindGroup, null, isCompute ? 'compute' : 'render');
            }
          }
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        if (isCompute && groupRequired) {
          // Check if a compatible direct bind group already matches pipeline.getBindGroupLayout(g).
          let matchedDirect = false;
          const candBg =
            isLiveBindGroup(curBg)
              ? curBg
              : bgId > 0 && processor.bindGroups
                ? processor.bindGroups.get(bgId) || null
                : null;
          if (isLiveBindGroup(candBg)) {
            let bgl = null;
            try {
              bgl = typeof activePipe.getBindGroupLayout === 'function' ? activePipe.getBindGroupLayout(g) : null;
            } catch (_) {
              bgl = null;
            }
            const candLayout =
              (candBg.desc && candBg.desc.layout) ||
              candBg.layout ||
              (bgDesc && bgDesc.layout) ||
              null;
            if (
              candBg._remappedForPipeline === activePipe ||
              candBg._v1DirectForPipeline === activePipe ||
              (bgl && candLayout === bgl)
            ) {
              if (bgl && candLayout === bgl && !candBg._remappedForPipeline) {
                candBg._v1DirectForPipeline = activePipe;
              }
              const useDyn = candBg._remappedForPipeline === activePipe ? null : dynOff;
              try {
                processor._passSetBindGroup(pass, g, candBg, useDyn);
                if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[g] = candBg;
                if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                  rsExt._recordPassBindGroup(pass, g, candBg, useDyn, 'compute');
                }
                matchedDirect = true;
              } catch (err) {
                processor._recordOpValidationError('SetBindGroup', err);
              }
            }
          }
          if (!matchedDirect) {
            return false;
          }
        }
        ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
      }
      return true;
    };

    TargetProto._activePassBindGroupMatches = function _activePassBindGroupMatches(processor, slot, bg, dyn) {
      const aps = processor && processor._activePassState;
      if (!aps) return true;
      const hasDyn =
        dyn !== undefined && dyn !== null && (Array.isArray(dyn) || ArrayBuffer.isView(dyn));
      const dynLen = hasDyn ? dyn.length : 0;
      if (slot >= 0 && slot < 4) {
        if (aps.bindGroups[slot] !== bg) return false;
        const prevDyn = aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[slot];
        if (!prevDyn || prevDyn.count !== dynLen) return false;
        for (let k = 0; k < dynLen; k += 1) {
          if (prevDyn.values[k] !== (dyn[k] >>> 0)) return false;
        }
        return true;
      }
      const extra = aps.extraBindGroups ? aps.extraBindGroups.get(slot) : null;
      if (!extra || extra.bindGroup !== bg || extra.count !== dynLen) return false;
      for (let k = 0; k < dynLen; k += 1) {
        if (extra.values[k] !== (dyn[k] >>> 0)) return false;
      }
      return true;
    };
  }

  const api = {
    installWgpuPassBindGroupCompatOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassBindGroupCompatOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
