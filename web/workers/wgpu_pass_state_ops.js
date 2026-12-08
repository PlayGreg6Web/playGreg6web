'use strict';

// ABI v2 extension packet dispatch and zero-alloc active pass state-diff
// setters extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassStateOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuPassStateOps(TargetProto, deps) {
    const {
      BIND_RESOURCE_TYPE,
      BUFFER_USAGE_INDEX,
      BUFFER_USAGE_VERTEX,
      OPCODES,
      WGPU_META_BEGIN_RENDER_PASS,
      WGPU_META_END_RENDER_PASS,
      clampScissorValues,
      clampViewportValues,
      clearActiveRenderPassAttachments,
      clearDeferredRenderBindGroups,
      clearRenderPassReloadScratch,
      clearRenderPassUsageTracking,
      opcodeLabel,
      resolveMaxVertexBuffers,
      invalidateBglCompatMemoForId,
      invalidateDrawWatermarks,
      clearCachedPassTargetSize,
    } = deps;
    const aliasSumMod =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuBindGroupAliasSummary) ||
      (root && root.PlayGta6WgpuBindGroupAliasSummary) ||
      (typeof require === 'function' ? (() => { try { return require('./wgpu_bindgroup_alias_summary.js'); } catch (_) { return null; } })() : null);
    const kindIdxMod =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceKindIndex) ||
      (root && root.PlayGta6ResourceKindIndex) ||
      (typeof require === 'function' ? (() => { try { return require('./resource_kind_index.js'); } catch (_) { return null; } })() : null);
    const _KIND_SAMPLER = 4;
    const _KIND_BIND_GROUP = 8;
    const _KIND_BGL = 16;
    const _KIND_RENDER_PIPELINE = 32;
    const _KIND_ANY_TEXTURE = 2 | 512;
    const _KIND_COMPUTE_PIPELINE = 2048;
    const _KIND_PIPELINE_LAYOUT = 4096;

    function markV2Kind(processor, id, mask) {
      if (!processor || typeof id !== 'number' || id < 0) return;
      let idx = processor._resourceKindIndex;
      if (!idx) {
        const mod =
          kindIdxMod ||
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceKindIndex) ||
          null;
        if (mod && typeof mod.getOrCreateProcessorKindIndex === 'function') {
          idx = mod.getOrCreateProcessorKindIndex(processor);
        }
      }
      if (idx) idx.mark(id, mask);
    }

    TargetProto.dispatchExtensionPacket = function dispatchExtensionPacket(processor, opcode, view, payloadOffset, payloadBytes) {
      if (!processor.extension || typeof processor.extension.handlePacket !== 'function') {
        return;
      }
      let pendingRangedPipeline = false;
      if (opcode === OPCODES.CREATE_RENDER_PIPELINE2 && payloadBytes >= 16 + 376) {
        const pipeId = view.getUint32(payloadOffset, true);
        const vsShaderId = view.getUint32(payloadOffset + 4, true);
        const fsShaderId = view.getUint32(payloadOffset + 8, true);
        const pendingRanged = processor._registerPendingRangedPipeline(
          pipeId,
          'render2',
          OPCODES.CREATE_RENDER_PIPELINE2,
          fsShaderId !== 0 ? [vsShaderId, fsShaderId] : [vsShaderId],
          view,
          payloadOffset,
          payloadBytes
        );
        pendingRangedPipeline = pendingRanged.pending;
        if (pendingRanged.deferredOnly) {
          const rs =
            typeof processor._getRenderStateExtension === 'function'
              ? processor._getRenderStateExtension()
              : processor.extension;
          if (rs && typeof rs._noteSampleTypeHintPipeline === 'function') {
            rs._noteSampleTypeHintPipeline(view, payloadOffset, false);
          }
          return;
        }
      } else if (opcode === OPCODES.CREATE_COMPUTE_PIPELINE2 && payloadBytes >= 32) {
        const pipeId = view.getUint32(payloadOffset, true);
        const csShaderId = view.getUint32(payloadOffset + 4, true);
        const pendingRanged = processor._registerPendingRangedPipeline(
          pipeId,
          'compute2',
          OPCODES.CREATE_COMPUTE_PIPELINE2,
          [csShaderId],
          view,
          payloadOffset,
          payloadBytes
        );
        pendingRangedPipeline = pendingRanged.pending;
        if (pendingRanged.deferredOnly) {
          const rs =
            typeof processor._getRenderStateExtension === 'function'
              ? processor._getRenderStateExtension()
              : processor.extension;
          if (rs && typeof rs._noteSampleTypeHintPipeline === 'function') {
            rs._noteSampleTypeHintPipeline(view, payloadOffset, true);
          }
          return;
        }
      }
      const renderStateExt = processor._getRenderStateExtension();
      const prevRsErrors =
        renderStateExt && renderStateExt.stats && typeof renderStateExt.stats.errors === 'number'
          ? renderStateExt.stats.errors
          : 0;
      const prevExtErrors =
        processor.extension.stats && typeof processor.extension.stats.errors === 'number'
          ? processor.extension.stats.errors
          : 0;
      const prevCmdLen = processor._passCommands.length;

      let handled = false;
      try {
        handled = Boolean(processor.extension.handlePacket(opcode, view, payloadOffset, payloadBytes));
      } catch (err) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(opcodeLabel(opcode), err);
        }
        return true;
      }

      if (
        renderStateExt &&
        renderStateExt.stats &&
        typeof renderStateExt.stats.errors === 'number' &&
        renderStateExt.stats.errors > prevRsErrors
      ) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(
            opcodeLabel(opcode),
            renderStateExt.lastError || 'malformed or invalid ABI v2 packet'
          );
        }
        return true;
      }

      if (
        processor.extension !== renderStateExt &&
        processor.extension.stats &&
        typeof processor.extension.stats.errors === 'number' &&
        processor.extension.stats.errors > prevExtErrors
      ) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(
            opcodeLabel(opcode),
            processor.extension.lastError || 'malformed or invalid extension packet'
          );
        }
        return true;
      }

      if (!handled) {
        return false;
      }

      switch (opcode) {
        case OPCODES.CREATE_TEXTURE2: {
          if (payloadBytes >= 32) {
            const id = view.getUint32(payloadOffset, true);
            processor._reconcileTrackedTextureAfterExternalCreate(id, view, payloadOffset, true);
            markV2Kind(processor, id, _KIND_ANY_TEXTURE);
          }
          break;
        }
        case OPCODES.CREATE_BIND_GROUP_LAYOUT: {
          if (payloadBytes >= 24) {
            const id = view.getUint32(payloadOffset, true);
            const count = view.getUint32(payloadOffset + 4, true);
            const flags = view.getUint32(payloadOffset + 8, true);
            processor._invalidateBindGroupReuseFor(`bgl:${id}`, null);
            if (invalidateBglCompatMemoForId) {
              invalidateBglCompatMemoForId(renderStateExt, id);
            }
            const extBgl =
              renderStateExt && renderStateExt.bindGroupLayouts
                ? renderStateExt.bindGroupLayouts.get(id) || null
                : null;
            processor._v2BindGroupLayouts.set(id, {
              id,
              entryCount: count,
              isManifestRef: (flags & 0x1) !== 0,
              overLimits: Boolean(extBgl && extBgl.overLimits === true),
              overLimitsReason: extBgl && extBgl.overLimitsReason ? extBgl.overLimitsReason : null,
            });
            markV2Kind(processor, id, _KIND_BGL);
          }
          break;
        }
        case OPCODES.CREATE_PIPELINE_LAYOUT: {
          if (payloadBytes >= 24) {
            const id = view.getUint32(payloadOffset, true);
            const count = view.getUint32(payloadOffset + 4, true);
            const flags = view.getUint32(payloadOffset + 8, true);
            const isManifestRef = (flags & 0x1) !== 0;
            let groupLayoutIds = null;
            if (!isManifestRef && 24 + count * 4 <= payloadBytes) {
              groupLayoutIds = [];
              for (let g = 0; g < count; g += 1) {
                groupLayoutIds.push(view.getUint32(payloadOffset + 24 + g * 4, true));
              }
            }
            const extPlMeta =
              renderStateExt && renderStateExt.pipelineLayoutMeta
                ? renderStateExt.pipelineLayoutMeta.get(id) || null
                : null;
            processor._v2PipelineLayouts.set(id, {
              id,
              groupLayoutIds,
              isManifestRef,
              overLimits: Boolean(extPlMeta && extPlMeta.overLimits === true),
              overLimitsReason:
                extPlMeta && extPlMeta.overLimitsReason ? extPlMeta.overLimitsReason : null,
            });
            markV2Kind(processor, id, _KIND_PIPELINE_LAYOUT);
          }
          break;
        }
        case OPCODES.CREATE_RENDER_PIPELINE2: {
          if (payloadBytes >= 16 + 376) {
            const id = view.getUint32(payloadOffset, true);
            const vsShaderId = view.getUint32(payloadOffset + 4, true);
            const fsShaderId = view.getUint32(payloadOffset + 8, true);
            const layoutId = view.getUint32(payloadOffset + 12, true);
            const vsEntry = processor.shaderModules.get(vsShaderId) || null;
            const fsEntry = fsShaderId !== 0 ? processor.shaderModules.get(fsShaderId) || null : null;

            const isFallback = Boolean(
              (vsEntry && vsEntry.source === 'builtin') || (fsEntry && fsEntry.source === 'builtin')
            );
            const usesFallbackShader = Boolean(
              (vsEntry && (vsEntry.source === 'builtin' || vsEntry.source === 'fallback')) ||
                (fsEntry && (fsEntry.source === 'builtin' || fsEntry.source === 'fallback'))
            );
            const isRealPack = Boolean(
              vsEntry &&
                vsEntry.source === 'pack' &&
                (fsShaderId === 0 || (fsEntry && fsEntry.source === 'pack'))
            );
            const effectiveFallbackProfile =
              vsEntry && vsEntry.fallbackProfile && vsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
                ? vsEntry.fallbackProfile
                : fsEntry && fsEntry.fallbackProfile && fsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
                  ? fsEntry.fallbackProfile
                  : isFallback
                    ? this._fallbackProfile.DEFAULT
                    : null;

            let expectsGroup0 = Boolean(
              this._wgslDeclaresGroup0(vsEntry && vsEntry.code) || this._wgslDeclaresGroup0(fsEntry && fsEntry.code)
            );
            if (layoutId !== 0) {
              const plMeta = processor._v2PipelineLayouts.get(layoutId) || null;
              if (plMeta && Array.isArray(plMeta.groupLayoutIds)) {
                const resolvedBgls = plMeta.groupLayoutIds.map((bglId) => {
                  if (bglId === 0 || !renderStateExt) return null;
                  const rec = renderStateExt.bindGroupLayouts.get(bglId);
                  return rec ? rec.layout : null;
                });
                processor._pipelineBindGroupLayouts.set(id, resolvedBgls);
                const group0BglId = plMeta.groupLayoutIds.length > 0 ? plMeta.groupLayoutIds[0] : 0;
                if (group0BglId !== 0) {
                  const bglMeta = processor._v2BindGroupLayouts.get(group0BglId) || null;
                  const extBgl = renderStateExt
                    ? renderStateExt.bindGroupLayouts.get(group0BglId)
                    : null;
                  if (
                    (bglMeta && (bglMeta.entryCount > 0 || bglMeta.isManifestRef)) ||
                    (extBgl && Array.isArray(extBgl.entries) && extBgl.entries.length > 0)
                  ) {
                    expectsGroup0 = true;
                  }
                }
              }
            } else {
              processor._pipelineBindGroupLayouts.delete(id);
            }

            const keyBase = payloadOffset + 16;
            const bufferCount = Math.min(view.getUint32(keyBase + 172, true), 8);
            const vertexStride = bufferCount > 0 ? view.getUint32(keyBase + 180, true) : 0;

            const prevMeta = processor._pipelineMeta.get(id) || null;
            const nextMeta = {
              id,
              vsShaderId,
              fsShaderId,
              layoutId,
              vertexStride,
              topology: 'triangle-list',
              isV2: true,
              hasReflectedLayout: layoutId !== 0,
              isRealPack,
              isFallback,
              usesFallbackShader,
              expectsGroup0,
              fallbackProfile: effectiveFallbackProfile,
            };
            if (prevMeta) {
              if (prevMeta.interstagePatched) {
                nextMeta.interstagePatched = true;
              }
              if (prevMeta.isMeshDraw) {
                nextMeta.isMeshDraw = true;
              }
              const nonEnumMetaKeys = [
                'colorFormats',
                'depthFormat',
                'sampleCount',
                'depthWriteEnabled',
                'writesStencil',
                'vertexSlotMeta',
                'stripIndexFormat',
                'descriptorTemplate',
              ];
              for (let mk = 0; mk < nonEnumMetaKeys.length; mk += 1) {
                const prop = nonEnumMetaKeys[mk];
                if (Object.prototype.hasOwnProperty.call(prevMeta, prop)) {
                  Object.defineProperty(nextMeta, prop, {
                    value: prevMeta[prop],
                    enumerable: false,
                    configurable: true,
                    writable: true,
                  });
                }
              }
            }
            processor._pipelineMeta.set(id, nextMeta);
            processor._invalidateBindGroupReuseFor(`pipe:${id}`, null);
            processor._invalidateSpecializedPipelinesFor(id);
            markV2Kind(processor, id, _KIND_RENDER_PIPELINE);
          }
          break;
        }
        case OPCODES.CREATE_COMPUTE_PIPELINE2: {
          if (payloadBytes >= 4) {
            const id = view.getUint32(payloadOffset, true);
            if (payloadBytes >= 12) {
              const csShaderId = view.getUint32(payloadOffset + 4, true);
              const layoutId = view.getUint32(payloadOffset + 8, true);
              if (layoutId !== 0) {
                const plMeta = processor._v2PipelineLayouts.get(layoutId) || null;
                if (plMeta && Array.isArray(plMeta.groupLayoutIds)) {
                  const resolvedBgls = plMeta.groupLayoutIds.map((bglId) => {
                    if (bglId === 0 || !renderStateExt) return null;
                    const rec = renderStateExt.bindGroupLayouts.get(bglId);
                    return rec ? rec.layout : null;
                  });
                  processor._computePipelineBindGroupLayouts.set(id, resolvedBgls);
                }
              } else {
                processor._computePipelineBindGroupLayouts.delete(id);
              }
              if (processor._computePipelineMeta) {
                processor._computePipelineMeta.set(id, {
                  csShaderId,
                  layoutId,
                  isV2: true,
                });
              }
            }
            processor._invalidateBindGroupReuseFor(`pipe:${id}`, null);
            markV2Kind(processor, id, _KIND_COMPUTE_PIPELINE);
          }
          break;
        }
        case OPCODES.CREATE_SAMPLER2: {
          if (payloadBytes >= 4) {
            const id = view.getUint32(payloadOffset, true);
            processor._invalidateBindGroupReuseFor(`smp:${id}`, null);
            markV2Kind(processor, id, _KIND_SAMPLER);
          }
          break;
        }
        case OPCODES.CREATE_BIND_GROUP2: {
          if (payloadBytes >= 16) {
            const id = view.getUint32(payloadOffset, true);
            const lastMeta =
              renderStateExt &&
              renderStateExt._lastCreateBindGroup2Meta &&
              renderStateExt._lastCreateBindGroup2Meta.id === id
                ? renderStateExt._lastCreateBindGroup2Meta
                : null;
            let layoutId;
            let hasCbv = false;
            let hasTexture = false;
            let hasSampler = false;
            if (lastMeta) {
              layoutId = lastMeta.layoutId;
              hasCbv = lastMeta.hasCbv;
              hasTexture = lastMeta.hasTexture;
              hasSampler = lastMeta.hasSampler;
            } else {
              layoutId = view.getUint32(payloadOffset + 4, true);
              const count = view.getUint32(payloadOffset + 8, true);
              if (16 + count * 48 <= payloadBytes) {
                for (let i = 0; i < count; i += 1) {
                  const entryType = view.getUint32(payloadOffset + 16 + i * 48 + 4, true);
                  if (entryType === BIND_RESOURCE_TYPE.BUFFER) hasCbv = true;
                  else if (entryType === BIND_RESOURCE_TYPE.TEXTURE_VIEW) hasTexture = true;
                  else if (entryType === BIND_RESOURCE_TYPE.SAMPLER) hasSampler = true;
                }
              }
            }
            const extBgDesc =
              renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(id) || null
                : null;
            if (extBgDesc) {
              const sumMod = aliasSumMod || (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuBindGroupAliasSummary) || null;
              if (sumMod && typeof sumMod.attachBindGroupAliasSummary === 'function') {
                sumMod.attachBindGroupAliasSummary(extBgDesc);
              }
            }
            const bgOverLimits = Boolean(extBgDesc && extBgDesc.overLimits === true);
            const existingMeta = processor._bindGroupMeta.get(id);
            if (existingMeta && existingMeta.isV2) {
              existingMeta.pipelineId = 0;
              existingMeta.layoutId = layoutId;
              existingMeta.groupIndex = 0;
              existingMeta.hasCbv = hasCbv;
              existingMeta.hasTexture = hasTexture;
              existingMeta.hasSampler = hasSampler;
              existingMeta.entries = null;
              existingMeta.overLimits = bgOverLimits;
            } else {
              processor._bindGroupMeta.set(id, {
                id,
                pipelineId: 0,
                layoutId,
                isV2: true,
                groupIndex: 0,
                hasCbv,
                hasTexture,
                hasSampler,
                entries: null,
                overLimits: bgOverLimits,
              });
            }
            processor._invalidateSpecializedBindGroupsFor(id);
            markV2Kind(processor, id, _KIND_BIND_GROUP);
          }
          break;
        }
        case OPCODES.SET_BIND_GROUP2: {
          if (payloadBytes >= 16 && processor._passCommands.length > prevCmdLen) {
            const pushedCmd = processor._passCommands[processor._passCommands.length - 1];
            if (!pushedCmd._wgpuMeta || pushedCmd._wgpuMeta.kind !== 'setBindGroup2') {
              const gi = pushedCmd._rsSetBindGroup === pushedCmd ? pushedCmd.groupIndex : view.getUint32(payloadOffset, true);
              const bgId = pushedCmd._rsSetBindGroup === pushedCmd ? pushedCmd.bindGroupId : view.getUint32(payloadOffset + 4, true);
              pushedCmd._wgpuMeta = processor._acquireSetBindGroup2Meta(gi, bgId);
            }
          }
          break;
        }
        case OPCODES.BEGIN_RENDER_PASS: {
          if (processor._passCommands.length > prevCmdLen) {
            processor._passCommands[processor._passCommands.length - 1]._wgpuMeta = WGPU_META_BEGIN_RENDER_PASS;
          }
          break;
        }
        case OPCODES.END_RENDER_PASS: {
          if (processor._passCommands.length > prevCmdLen) {
            processor._passCommands[processor._passCommands.length - 1]._wgpuMeta = WGPU_META_END_RENDER_PASS;
          }
          break;
        }
        default:
          break;
      }
      return true;
    };

    /** W103: reflected bind group layout of a pipeline that is still compiling asynchronously. */
    TargetProto.pendingAsyncPipelineBindGroupLayout = function pendingAsyncPipelineBindGroupLayout(processor, pipelineId, groupIndex) {
      if (!processor.isAsyncPipelinePending(pipelineId)) {
        return null;
      }
      const reflected =
        processor._pipelineBindGroupLayouts.get(pipelineId) ||
        processor._computePipelineBindGroupLayouts.get(pipelineId);
      return reflected && reflected[groupIndex] ? reflected[groupIndex] : null;
    };

    TargetProto.resetActivePassState = function resetActivePassState(processor) {
      const s = processor._activePassState;
      s.pipeline = null;
      for (let i = 0; i < 4; i += 1) {
        s.bindGroups[i] = null;
        s.bindGroupDynamicOffsets[i].count = 0;
      }
      if (s.extraBindGroups.size > 0) {
        s.extraBindGroups.clear();
      }
      for (let i = 0; i < 8; i += 1) {
        const vb = s.vertexBuffers[i];
        vb.valid = false;
        vb.buffer = null;
        vb.offset = 0;
        vb.size = undefined;
      }
      if (s.extraVertexBuffers.size > 0) {
        s.extraVertexBuffers.clear();
      }
      const ib = s.indexBuffer;
      ib.valid = false;
      ib.buffer = null;
      ib.format = '';
      ib.offset = 0;
      ib.size = undefined;
      s.viewport.valid = false;
      s.scissor.valid = false;
      s.hasStencilRef = false;
      s.stencilRef = 0;
      s.blendConstant.valid = false;
      if (processor._presentState) {
        const ps = processor._presentState;
        ps.lastWatermarkRenderIdentityGen = -1;
        ps.lastWatermarkRenderAliasMask = -1;
        ps.lastWatermarkComputeIdentityGen = -1;
        ps.lastWatermarkComputeAliasMask = -1;
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        else ps.verifiedComputePass = null;
      }
    };

    TargetProto.invalidateActivePassBindGroup = function invalidateActivePassBindGroup(processor, slot) {
      const s = processor._activePassState;
      if (slot >= 0 && slot < 4) {
        s.bindGroups[slot] = null;
        s.bindGroupDynamicOffsets[slot].count = 0;
      } else if (s.extraBindGroups.has(slot)) {
        s.extraBindGroups.delete(slot);
      }
      if (processor._presentState) {
        const ps = processor._presentState;
        ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
        ps.lastWatermarkRenderIdentityGen = -1;
        ps.lastWatermarkRenderAliasMask = -1;
        ps.lastWatermarkComputeIdentityGen = -1;
        ps.lastWatermarkComputeAliasMask = -1;
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        else ps.verifiedComputePass = null;
      }
    };

    TargetProto.passSetPipeline = function passSetPipeline(processor, pass, pipeline) {
      const s = processor._activePassState;
      if (s.pipeline === pipeline && (!pipeline || pipeline.destroyed !== true)) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.pipeline += 1;
        return false;
      }
      pass.setPipeline(pipeline);
      s.pipeline = pipeline;
      if (processor._pipelineBudget) processor._pipelineBudget.noteUsedObject(pipeline);
      return true;
    };

    TargetProto.passSetBindGroup = function passSetBindGroup(processor, pass, slot, bindGroup, dynamicOffsets) {
      const s = processor._activePassState;
      const isLiveBg = !bindGroup || bindGroup.destroyed !== true;
      const hasDyn =
        dynamicOffsets !== undefined &&
        dynamicOffsets !== null &&
        (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets));
      const dynLen = hasDyn ? dynamicOffsets.length : 0;

      if (slot >= 0 && slot < 4) {
        const prevBg = s.bindGroups[slot];
        const prevDyn = s.bindGroupDynamicOffsets[slot];
        if (isLiveBg && prevBg === bindGroup && prevDyn.count === dynLen) {
          let sameOffsets = true;
          for (let k = 0; k < dynLen; k += 1) {
            if (prevDyn.values[k] !== (dynamicOffsets[k] >>> 0)) {
              sameOffsets = false;
              break;
            }
          }
          if (sameOffsets) {
            processor._redundantStateCallsSkipped += 1;
            processor._redundantStateSkippedBreakdown.bindGroup += 1;
            return false;
          }
        }
        if (dynamicOffsets !== undefined && dynamicOffsets !== null) {
          pass.setBindGroup(slot, bindGroup, dynamicOffsets);
        } else {
          pass.setBindGroup(slot, bindGroup);
        }
        s.bindGroups[slot] = bindGroup;
        prevDyn.count = dynLen;
        for (let k = 0; k < dynLen; k += 1) {
          prevDyn.values[k] = dynamicOffsets[k] >>> 0;
        }
        return true;
      }

      let extra = s.extraBindGroups.get(slot);
      if (isLiveBg && extra && extra.bindGroup === bindGroup && extra.count === dynLen) {
        let sameOffsets = true;
        for (let k = 0; k < dynLen; k += 1) {
          if (extra.values[k] !== (dynamicOffsets[k] >>> 0)) {
            sameOffsets = false;
            break;
          }
        }
        if (sameOffsets) {
          processor._redundantStateCallsSkipped += 1;
          processor._redundantStateSkippedBreakdown.bindGroup += 1;
          return false;
        }
      }
      if (dynamicOffsets !== undefined && dynamicOffsets !== null) {
        pass.setBindGroup(slot, bindGroup, dynamicOffsets);
      } else {
        pass.setBindGroup(slot, bindGroup);
      }
      if (!extra) {
        extra = { bindGroup: null, count: 0, values: [] };
        s.extraBindGroups.set(slot, extra);
      }
      extra.bindGroup = bindGroup;
      extra.count = dynLen;
      for (let k = 0; k < dynLen; k += 1) {
        extra.values[k] = dynamicOffsets[k] >>> 0;
      }
      return true;
    };

    TargetProto.passSetVertexBuffer = function passSetVertexBuffer(processor, pass, slot, buffer, offset, size) {
      this._everSawSetVertexBuffer = true;
      if (
        typeof slot !== 'number' ||
        !Number.isFinite(slot) ||
        !Number.isInteger(slot) ||
        slot < 0
      ) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const maxVertexBuffers = resolveMaxVertexBuffers(processor && processor.device);
      if (maxVertexBuffers !== null && slot >= maxVertexBuffers) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const s = processor._activePassState;
      let vb;
      if (slot >= 0 && slot < 8) {
        vb = s.vertexBuffers[slot];
      } else {
        vb = s.extraVertexBuffers.get(slot);
        if (!vb) {
          vb = { valid: false, buffer: null, offset: 0, size: undefined };
          s.extraVertexBuffers.set(slot, vb);
        }
      }
      if (!buffer || buffer.destroyed === true) {
        this._vertexBufferValidationSkips += 1;
        vb.valid = false;
        vb.buffer = null;
        if (processor._presentState) {
          processor._presentState.vbStateGen = (processor._presentState.vbStateGen || 0) + 1;
        }
        return false;
      }
      if (typeof buffer.usage === 'number' && (buffer.usage & BUFFER_USAGE_VERTEX) === 0) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const effOffset = offset === undefined ? 0 : offset;
      if (
        typeof effOffset !== 'number' ||
        !Number.isFinite(effOffset) ||
        !Number.isInteger(effOffset) ||
        effOffset < 0 ||
        effOffset % 4 !== 0
      ) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const bufSize =
        typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0
          ? buffer.size
          : null;
      if (bufSize !== null && effOffset > bufSize) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      let effSize = size;
      if (effSize !== undefined) {
        if (typeof effSize !== 'number' || !Number.isFinite(effSize) || effSize < 0) {
          this._vertexBufferValidationSkips += 1;
          return false;
        }
        if (bufSize !== null && effOffset + effSize > bufSize) {
          effSize = bufSize - effOffset;
        }
      }
      if (
        vb.valid &&
        vb.buffer === buffer &&
        buffer.destroyed !== true &&
        vb.offset === effOffset &&
        vb.size === effSize
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.vertexBuffer += 1;
        return false;
      }
      if (effSize !== undefined) {
        pass.setVertexBuffer(slot, buffer, effOffset, effSize);
      } else {
        pass.setVertexBuffer(slot, buffer, effOffset);
      }
      vb.valid = true;
      vb.buffer = buffer;
      vb.offset = effOffset;
      vb.size = effSize;
      if (processor._presentState) {
        processor._presentState.vbStateGen = (processor._presentState.vbStateGen || 0) + 1;
      }
      return true;
    };

    TargetProto.passSetIndexBuffer = function passSetIndexBuffer(processor, pass, buffer, format, offset, size) {
      const ib = processor._activePassState.indexBuffer;
      if (!buffer || buffer.destroyed === true) {
        this._indexBufferValidationSkips += 1;
        ib.valid = false;
        ib.buffer = null;
        return false;
      }
      if (typeof buffer.usage === 'number' && (buffer.usage & BUFFER_USAGE_INDEX) === 0) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const effFormat = format === 'uint32' ? 'uint32' : format === 'uint16' ? 'uint16' : null;
      if (!effFormat) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const align = effFormat === 'uint32' ? 4 : 2;
      const effOffset = offset === undefined ? 0 : offset;
      if (
        typeof effOffset !== 'number' ||
        !Number.isFinite(effOffset) ||
        !Number.isInteger(effOffset) ||
        effOffset < 0 ||
        effOffset % align !== 0
      ) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const bufSize =
        typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0
          ? buffer.size
          : null;
      if (bufSize !== null && effOffset > bufSize) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      let effSize = size;
      if (effSize !== undefined) {
        if (typeof effSize !== 'number' || !Number.isFinite(effSize) || effSize < 0) {
          this._indexBufferValidationSkips += 1;
          return false;
        }
        if (bufSize !== null && effOffset + effSize > bufSize) {
          effSize = bufSize - effOffset;
        }
      }
      if (
        ib.valid &&
        ib.buffer === buffer &&
        buffer.destroyed !== true &&
        ib.format === effFormat &&
        ib.offset === effOffset &&
        ib.size === effSize
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.indexBuffer += 1;
        return false;
      }
      if (effSize !== undefined) {
        pass.setIndexBuffer(buffer, effFormat, effOffset, effSize);
      } else {
        pass.setIndexBuffer(buffer, effFormat, effOffset);
      }
      ib.valid = true;
      ib.buffer = buffer;
      ib.format = effFormat;
      ib.offset = effOffset;
      ib.size = effSize;
      return true;
    };

    TargetProto.passSetViewport = function passSetViewport(processor, pass, x, y, w, h, minDepth, maxDepth) {
      const targetSize = this._resolveActivePassTargetSize(processor, pass, this._scratchTargetSize);
      const clamped = clampViewportValues(x, y, w, h, minDepth, maxDepth, targetSize, this._scratchViewport);
      const cx = clamped.x;
      const cy = clamped.y;
      const cw = clamped.width;
      const ch = clamped.height;
      const cMinD = clamped.minDepth;
      const cMaxD = clamped.maxDepth;
      const vp = processor._activePassState.viewport;
      if (
        vp.valid &&
        vp.x === cx &&
        vp.y === cy &&
        vp.w === cw &&
        vp.h === ch &&
        vp.minDepth === cMinD &&
        vp.maxDepth === cMaxD
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.viewport += 1;
        return false;
      }
      pass.setViewport(cx, cy, cw, ch, cMinD, cMaxD);
      vp.valid = true;
      vp.x = cx;
      vp.y = cy;
      vp.w = cw;
      vp.h = ch;
      vp.minDepth = cMinD;
      vp.maxDepth = cMaxD;
      return true;
    };

    TargetProto.passSetScissorRect = function passSetScissorRect(processor, pass, x, y, w, h) {
      const targetSize = this._resolveActivePassTargetSize(processor, pass, this._scratchTargetSize);
      const clamped = clampScissorValues(x, y, w, h, targetSize, this._scratchScissor);
      const cx = clamped.x;
      const cy = clamped.y;
      const cw = clamped.width;
      const ch = clamped.height;
      const sc = processor._activePassState.scissor;
      if (sc.valid && sc.x === cx && sc.y === cy && sc.w === cw && sc.h === ch) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.scissor += 1;
        return false;
      }
      pass.setScissorRect(cx, cy, cw, ch);
      sc.valid = true;
      sc.x = cx;
      sc.y = cy;
      sc.w = cw;
      sc.h = ch;
      return true;
    };

    TargetProto.passSetStencilReference = function passSetStencilReference(processor, pass, ref) {
      const s = processor._activePassState;
      if (s.hasStencilRef && s.stencilRef === ref) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.stencilRef += 1;
        return false;
      }
      pass.setStencilReference(ref);
      s.hasStencilRef = true;
      s.stencilRef = ref;
      return true;
    };

    TargetProto.passSetBlendConstant = function passSetBlendConstant(processor, pass, r, g, b, a) {
      const bc = processor._activePassState.blendConstant;
      if (bc.valid && bc.r === r && bc.g === g && bc.b === b && bc.a === a) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.blendConstant += 1;
        return false;
      }
      const scratch = this._blendConstantScratch;
      scratch.r = r;
      scratch.g = g;
      scratch.b = b;
      scratch.a = a;
      pass.setBlendConstant(scratch);
      bc.valid = true;
      bc.r = r;
      bc.g = g;
      bc.b = b;
      bc.a = a;
      return true;
    };

    TargetProto.clearPresentPassBindings = function clearPresentPassBindings(processor) {
      processor._resetActivePassState();
      this._computePassHasPipeline = false;
      const ps = processor._presentState;
      ps.activePipelineId = null;
      ps.activePipeline = null;
      ps.activePipelineMeta = null;
      ps.group0Entry = null;
      ps.activeComputePipelineId = null;
      ps.activeComputePipeline = null;
      ps.computePassHasPipeline = false;
      ps.specializedActiveKey = null;
      ps.overLimitGroupsMask = 0;
      ps.activePassFormats = null;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = false;
      ps.passHasAppliedAliasRemap = false;
      ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
      ps.lastWatermarkRenderIdentityGen = -1;
      ps.lastWatermarkRenderAliasMask = -1;
      ps.lastWatermarkComputeIdentityGen = -1;
      ps.lastWatermarkComputeAliasMask = -1;
      ps._pendingDecodedBeginRenderPass = null;
      ps._beginRenderPassPopulatedPass = null;
      ps._beginRenderPassPopulatedDecoded = null;
      if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
      if (clearCachedPassTargetSize) clearCachedPassTargetSize(ps);
      clearActiveRenderPassAttachments(ps);
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      ps.activePipelinePassPending = false;
      ps.activePipelinePassIncompatible = false;
      ps.activePipelinePassFormatsChecked = null;
      ps.pendingPostPassMerges = null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      ps.aliasResolvedGen = -1;
      ps.autoLayoutBoundGroupsMask = 0;
      clearDeferredRenderBindGroups(ps);
      if (ps.activeGroupDescs) {
        for (let g = 0; g < 4; g += 1) {
          ps.activeGroupDescs[g] = null;
          if (ps.activeAliasGroupDescs) ps.activeAliasGroupDescs[g] = null;
          ps.activeGroupIds[g] = 0;
          ps.activeGroupBindGroups[g] = null;
          ps.activeGroupDynamicOffsets[g] = null;
        }
      }
      if (processor._boundBindGroups.size > 0) {
        for (const entry of processor._boundBindGroups.values()) {
          if (entry) {
            entry.bindGroup = null;
            entry.meta = null;
            entry.entries = null;
            entry.desc = null;
          }
        }
        processor._boundBindGroups.clear();
      }
      if (processor._boundVertexBuffers.size > 0) {
        for (const entry of processor._boundVertexBuffers.values()) {
          if (entry) {
            entry.buffer = null;
          }
        }
        processor._boundVertexBuffers.clear();
      }
    };

    TargetProto.bindPresentVertexBuffer = function bindPresentVertexBuffer(processor, slot, bufferId, buffer, offset) {
      let entry = processor._boundVertexBufferSlots.get(slot);
      if (!entry) {
        entry = { bufferId: 0, buffer: null, offset: 0, stride: undefined };
        processor._boundVertexBufferSlots.set(slot, entry);
      }
      entry.bufferId = bufferId;
      entry.buffer = buffer;
      entry.offset = offset;
      entry.stride =
        typeof buffer.stride === 'number'
          ? buffer.stride
          : typeof buffer.arrayStride === 'number'
            ? buffer.arrayStride
            : undefined;
      processor._boundVertexBuffers.set(slot, entry);
    };

    TargetProto.bindPresentBindGroup = function bindPresentBindGroup(processor, groupIndex, bindGroupId, bindGroup, bgMeta) {
      const nextOverLimits = Boolean(
        (bgMeta && bgMeta.overLimits === true) || (bindGroup && bindGroup.overLimits === true)
      );
      const existingBound = processor._boundBindGroups.get(groupIndex);
      if (
        existingBound &&
        existingBound.bindGroupId === bindGroupId &&
        existingBound.bindGroup === bindGroup &&
        existingBound.meta === bgMeta &&
        existingBound.overLimits === nextOverLimits &&
        (!processor._presentState || groupIndex !== 0 || processor._presentState.group0Entry === existingBound)
      ) {
        return;
      }
      let entry = processor._boundBindGroupSlots.get(groupIndex);
      if (!entry) {
        entry = {
          bindGroupId: 0,
          bindGroup: null,
          meta: null,
          hasCbv: false,
          hasTexture: false,
          hasSampler: false,
          entries: null,
          desc: null,
        };
        processor._boundBindGroupSlots.set(groupIndex, entry);
      }
      entry.bindGroupId = bindGroupId;
      entry.bindGroup = bindGroup;
      entry.meta = bgMeta;
      entry.overLimits = nextOverLimits;
      entry.hasCbv = Boolean(bgMeta && bgMeta.hasCbv);
      entry.hasTexture = Boolean(bgMeta && bgMeta.hasTexture);
      entry.hasSampler = Boolean(bgMeta && bgMeta.hasSampler);
      entry.entries = bgMeta ? bgMeta.entries : null;
      entry.desc = bindGroup && bindGroup.desc ? bindGroup.desc : null;
      processor._boundBindGroups.set(groupIndex, entry);
      if (processor._presentState) {
        processor._presentState.verifiedRenderPass = null;
        if (groupIndex === 0) {
          processor._presentState.group0Entry = entry;
        }
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          const bit = 1 << groupIndex;
          if (entry.overLimits === true && !entry.bindGroup) {
            processor._presentState.overLimitGroupsMask =
              (processor._presentState.overLimitGroupsMask | bit) >>> 0;
          } else {
            processor._presentState.overLimitGroupsMask =
              (processor._presentState.overLimitGroupsMask & ~bit) >>> 0;
          }
        }
      }
    };
  }

  const api = {
    installWgpuPassStateOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassStateOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
