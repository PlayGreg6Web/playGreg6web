'use strict';

// Render-pass format tracking, pass-compatible render pipeline resolution,
// explicit pipeline layout metadata, dynamic-offset sanitization, and compute
// bind-group rebinding extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassPipelineCompatOps) and Node.js CommonJS (module.exports).

(function (root) {
  function resolveOptionalSibling(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) return globalThis[globalKey];
    if (root && root[globalKey]) return root[globalKey];
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_) {}
    }
    return null;
  }

  function installWgpuPassPipelineCompatOps(TargetProto, deps) {
    const fastPathMod = resolveOptionalSibling(
      'PlayGta6WgpuPassBindGroupFastPath',
      './wgpu_pass_bindgroup_fastpath.js'
    );
    const {
      SKIP_TELEMETRY_SANITIZE_OPTS,
      SWAPCHAIN_TEXTURE_ID,
      areBglEntriesCompatible,
      getRemappedBgForSlot,
      isLiveBindGroup,
      passFormatsEqual,
      populateActiveAliasGroupDescs,
      populateActiveRenderPassAttachmentsFromDecoded,
      resolveBindGroupCodec,
      resolvePipelineCodec,
      invalidateDrawWatermarks,
      cacheActivePassTargetSize,
    } = deps;

    function writePassCompatResult(out, status, pipeline) {
      if (out) {
        out.status = status;
        out.pipeline = pipeline;
        return out;
      }
      return { status, pipeline };
    }

    TargetProto._flushPendingPostPassMerges = function _flushPendingPostPassMerges(processor) {
      const ps = processor._presentState;
      if (!ps || !ps.pendingPostPassMerges) return;
      const merges = ps.pendingPostPassMerges;
      ps.pendingPostPassMerges = null;
      const resolver = processor._passAliasResolver;
      if (
        ps.encoder &&
        resolver &&
        typeof resolver.runPostPassMerges === 'function' &&
        (!Array.isArray(merges) || merges.length > 0)
      ) {
        try {
          resolver.runPostPassMerges(ps.encoder, merges);
        } catch (err) {
          processor._recordOpValidationError('PassAliasPostMerge', err);
        }
      }
    };

    TargetProto._getFallbackSanitizeHandler = function _getFallbackSanitizeHandler(processor, rsExt = null) {
      const h = this._scratchSanitizeHandler;
      h.device = (rsExt && rsExt.device) || (processor && processor.device) || null;
      h.processor = processor || null;
      return h;
    };

    TargetProto._sanitizeDynamicOffsetsForGroup = function _sanitizeDynamicOffsetsForGroup(
      processor,
      rsExt,
      bindGroupId,
      bindGroupDesc,
      dynamicOffsets,
      options = null
    ) {
      if (
        !dynamicOffsets ||
        dynamicOffsets.length === 0 ||
        !bindGroupDesc ||
        !bindGroupDesc.dynamicSlotMeta
      ) {
        return dynamicOffsets;
      }
      const skipTelemetry = Boolean(options && options.skipTelemetry === true);
      if (
        skipTelemetry &&
        fastPathMod &&
        typeof fastPathMod.areExplicitDynamicOffsetsValidFast === 'function' &&
        fastPathMod.areExplicitDynamicOffsetsValidFast(processor, rsExt, bindGroupDesc, dynamicOffsets)
      ) {
        return dynamicOffsets;
      }
      if (!skipTelemetry && rsExt && typeof rsExt._sanitizeExplicitDynamicOffsets === 'function') {
        return rsExt._sanitizeExplicitDynamicOffsets(bindGroupId, bindGroupDesc, dynamicOffsets);
      }
      const bgCodec = resolveBindGroupCodec();
      if (bgCodec && typeof bgCodec.sanitizeExplicitDynamicOffsets === 'function') {
        const useRsExt = Boolean(
          !skipTelemetry &&
            rsExt &&
            rsExt.telemetry &&
            typeof rsExt._recordTelemetryWarningOnce === 'function'
        );
        const handler = useRsExt ? rsExt : this._getFallbackSanitizeHandler(processor, rsExt);
        return bgCodec.sanitizeExplicitDynamicOffsets(
          handler,
          bindGroupId,
          bindGroupDesc,
          dynamicOffsets
        );
      }
      return dynamicOffsets;
    };

    TargetProto._recordActiveGroupSlot = function _recordActiveGroupSlot(
      processor,
      groupIndex,
      bindGroupId,
      bindGroup,
      bindGroupDesc,
      dynamicOffsets,
      options = null
    ) {
      const ps = processor._presentState;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      const resolvedDesc =
        bindGroupDesc ||
        (rsExt && rsExt.bindGroupDescriptors && bindGroupId
          ? rsExt.bindGroupDescriptors.get(bindGroupId) || null
          : null);
      const effectiveOffsets =
        dynamicOffsets && dynamicOffsets.length > 0 && resolvedDesc && resolvedDesc.dynamicSlotMeta
          ? this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              bindGroupId || 0,
              resolvedDesc,
              dynamicOffsets,
              options
            )
          : dynamicOffsets || null;
      if (!ps || !ps.activeGroupDescs) return effectiveOffsets;
      if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 4) {
        if (fastPathMod && typeof fastPathMod.recordActiveGroupSlotWithIdentity === 'function') {
          fastPathMod.recordActiveGroupSlotWithIdentity(
            ps,
            groupIndex,
            bindGroupId,
            bindGroup,
            resolvedDesc,
            effectiveOffsets,
            isLiveBindGroup,
            invalidateDrawWatermarks
          );
        } else {
          ps.activeGroupIds[groupIndex] = bindGroupId || 0;
          ps.activeGroupBindGroups[groupIndex] = bindGroup || null;
          ps.activeGroupDescs[groupIndex] = resolvedDesc || null;
          ps.activeGroupDynamicOffsets[groupIndex] = effectiveOffsets || null;
          if (
            ps.frameGroupIds &&
            isLiveBindGroup(bindGroup) &&
            !bindGroup._remappedForPipeline &&
            !bindGroup._aliasDesc
          ) {
            ps.frameGroupIds[groupIndex] = bindGroupId || 0;
            ps.frameGroupBindGroups[groupIndex] = bindGroup;
            ps.frameGroupDescs[groupIndex] = resolvedDesc || null;
            ps.frameGroupDynamicOffsets[groupIndex] = effectiveOffsets || null;
            ps.frameGroupPassKinds[groupIndex] = ps.activePassKind || 'prepass';
          }
          ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
          ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
          ps.passHasAppliedAliasRemap = false;
          if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
          else ps.verifiedComputePass = null;
        }
      }
      return effectiveOffsets;
    };

    TargetProto._applyPendingAliasRemappedBindGroups = function _applyPendingAliasRemappedBindGroups(processor, pass) {
      const ps = processor._presentState;
      if (!ps || !pass || !ps.pendingAliasRemappedBindGroups) return;
      const remapped = ps.pendingAliasRemappedBindGroups;
      const remappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      let boundAny = false;
      for (let g = 0; g < 4; g += 1) {
        const bg = getRemappedBgForSlot(remapped, g);
        if (!bg) continue;
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const isAutoRemapped = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        if (!isAutoRemapped && dyn && dyn.length > 0) {
          const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
          const gDesc =
            (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
            (rsExt && rsExt.bindGroupDescriptors && gId
              ? rsExt.bindGroupDescriptors.get(gId) || null
              : null);
          dyn = this._sanitizeDynamicOffsetsForGroup(processor, rsExt, gId, gDesc, dyn);
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          ps.passHasAppliedAliasRemap = true;
          boundAny = true;
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, ps.activePassKind || null);
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
      if (boundAny && ps.activePassKind === 'render') {
        this._recordDrawPassResourceUsages(processor, populateActiveAliasGroupDescs(ps), true);
      }
    };

    TargetProto._updatePassFormatsFromDescriptor = function _updatePassFormatsFromDescriptor(processor, descriptor) {
      const ps = processor._presentState;
      if (!ps) return null;
      const scratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      const colors = scratch.colorFormats;
      colors.length = 0;
      let sampleCount = 1;
      let foundSampleCount = false;
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const hasRsActiveFormats = Boolean(rsExt && rsExt._activePassFormatsValid === true);
      const rsColorFormats =
        hasRsActiveFormats && Array.isArray(rsExt._activePassColorFormats)
          ? rsExt._activePassColorFormats
          : null;
      const hasGetEffViewFmt = Boolean(rsExt && typeof rsExt.getEffectiveViewFormat === 'function');
      const texMetaMap = (rsExt && rsExt.textureMeta) || processor._textureMeta || null;
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      if (descriptor && Array.isArray(descriptor.colorAttachments)) {
        const atts = descriptor.colorAttachments;
        for (let i = 0; i < atts.length; i += 1) {
          const att = atts[i];
          if (!att || !att.view) {
            colors.push(null);
            continue;
          }
          const rsColorFmt = rsColorFormats && i < rsColorFormats.length ? rsColorFormats[i] || null : null;
          const viewEffFmt = hasGetEffViewFmt ? rsExt.getEffectiveViewFormat(att.view) : null;
          let fmt =
            rsColorFmt ||
            viewEffFmt ||
            att.format ||
            (att.view && att.view.format) ||
            (att.view && att.view.texture && att.view.texture.format) ||
            null;
          if (!fmt && att.view === ps.swapchainView) {
            fmt = swapFmt;
          } else if (!fmt && Number.isInteger(att.textureId)) {
            if (att.textureId === SWAPCHAIN_TEXTURE_ID) {
              fmt = swapFmt;
            } else if (att.textureId > 0) {
              const tm = texMetaMap && texMetaMap.get(att.textureId);
              const tObj = processor.textures && processor.textures.get(att.textureId);
              fmt = (tm && tm.format) || (tObj && tObj.format) || null;
              if (!foundSampleCount) {
                const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
                if (sc > 0) {
                  sampleCount = sc;
                  foundSampleCount = true;
                }
              }
            }
          }
          if (!foundSampleCount) {
            const sc =
              (typeof att.sampleCount === 'number' && att.sampleCount > 0 && att.sampleCount) ||
              (att.view && att.view.texture && typeof att.view.texture.sampleCount === 'number' && att.view.texture.sampleCount > 0 && att.view.texture.sampleCount) ||
              0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
          colors.push(fmt);
        }
      }
      let depthFormat = null;
      let depthReadOnly = false;
      let stencilReadOnly = false;
      const ds = descriptor && descriptor.depthStencilAttachment;
      if (ds && ds.view) {
        depthReadOnly = Boolean(ds.depthReadOnly === true);
        stencilReadOnly = Boolean(ds.stencilReadOnly === true);
        const rsDepthFmt = hasRsActiveFormats ? rsExt._activePassDepthFormat || null : null;
        const dsViewEffFmt = hasGetEffViewFmt ? rsExt.getEffectiveViewFormat(ds.view) : null;
        depthFormat =
          rsDepthFmt ||
          dsViewEffFmt ||
          ds.format ||
          (ds.view && ds.view.format) ||
          (ds.view && ds.view.texture && ds.view.texture.format) ||
          null;
        if (!depthFormat && Number.isInteger(ds.textureId) && ds.textureId > 0) {
          const tm = texMetaMap && texMetaMap.get(ds.textureId);
          const tObj = processor.textures && processor.textures.get(ds.textureId);
          depthFormat = (tm && tm.format) || (tObj && tObj.format) || null;
          if (!foundSampleCount) {
            const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
        }
        if (!foundSampleCount) {
          const sc =
            (typeof ds.sampleCount === 'number' && ds.sampleCount > 0 && ds.sampleCount) ||
            (ds.view && ds.view.texture && typeof ds.view.texture.sampleCount === 'number' && ds.view.texture.sampleCount > 0 && ds.view.texture.sampleCount) ||
            0;
          if (sc > 0) {
            sampleCount = sc;
            foundSampleCount = true;
          }
        }
      }
      if (!foundSampleCount && hasRsActiveFormats && rsExt._activePassSampleCount > 0) {
        sampleCount = rsExt._activePassSampleCount;
      }
      scratch.depthFormat = depthFormat;
      scratch.sampleCount = sampleCount;
      scratch.depthReadOnly = depthReadOnly;
      scratch.stencilReadOnly = stencilReadOnly;
      ps.activePassFormats = scratch;
      ps.activePipelinePassFormatsChecked = null;
      return scratch;
    };

    TargetProto._updatePassFormatsFromDecodedBeginRenderPass = function _updatePassFormatsFromDecodedBeginRenderPass(processor, decoded) {
      const ps = processor._presentState;
      if (!ps || !decoded || ps.activePassKind !== 'render') return;
      const scratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      if (
        fastPathMod &&
        typeof fastPathMod.canSkipDecodedBeginRenderPassRebuild === 'function' &&
        fastPathMod.canSkipDecodedBeginRenderPassRebuild(ps, decoded, rsExt)
      ) {
        if (cacheActivePassTargetSize && ps.activePass) {
          cacheActivePassTargetSize(processor, ps, ps.activePass, rsExt);
        }
        return;
      }
      const hasRsActiveFormats = Boolean(rsExt && rsExt._activePassFormatsValid === true);
      const rsColorFormats =
        hasRsActiveFormats && Array.isArray(rsExt._activePassColorFormats)
          ? rsExt._activePassColorFormats
          : null;
      const reloadColors =
        ps.activeRenderPassDesc && Array.isArray(ps.activeRenderPassDesc.colorAttachments)
          ? ps.activeRenderPassDesc.colorAttachments
          : null;
      const texMetaMap = (rsExt && rsExt.textureMeta) || processor._textureMeta || null;
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      let sampleCount = scratch.sampleCount || 1;
      let foundSampleCount = false;
      if (Array.isArray(decoded.colors)) {
        const colors = scratch.colorFormats;
        const len = decoded.colors.length;
        if (colors.length < len) colors.length = len;
        for (let i = 0; i < len; i += 1) {
          const c = decoded.colors[i];
          const rsColorFmt = rsColorFormats && i < rsColorFormats.length ? rsColorFormats[i] || null : null;
          if (rsColorFmt) {
            colors[i] = rsColorFmt;
            continue;
          }
          if (
            hasRsActiveFormats &&
            reloadColors &&
            (i >= reloadColors.length || !reloadColors[i] || !reloadColors[i].view)
          ) {
            colors[i] = null;
            continue;
          }
          if (!c || (colors[i] !== null && colors[i] !== undefined)) {
            if (!c && i < colors.length && colors[i] === undefined) colors[i] = null;
            continue;
          }
          let fmt = (c.view && c.view.format) || null;
          if (c.textureId === SWAPCHAIN_TEXTURE_ID) {
            fmt = fmt || swapFmt;
          } else if (Number.isInteger(c.textureId) && c.textureId > 0) {
            const tm = texMetaMap && texMetaMap.get(c.textureId);
            const tObj = processor.textures && processor.textures.get(c.textureId);
            fmt = fmt || (tm && tm.format) || (tObj && tObj.format) || null;
            if (!foundSampleCount) {
              const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
              if (sc > 0) {
                sampleCount = sc;
                foundSampleCount = true;
              }
            }
          }
          colors[i] = fmt;
        }
      }
      const d = decoded.depthStencil;
      const hasLiveDs = Boolean(
        d &&
          Number.isInteger(d.textureId) &&
          d.textureId > 0 &&
          d.textureId !== SWAPCHAIN_TEXTURE_ID &&
          (!ps.activeRenderPassDesc ||
            (ps.activeRenderPassDesc.depthStencilAttachment &&
              ps.activeRenderPassDesc.depthStencilAttachment.view))
      );
      if (hasLiveDs) {
        if (hasRsActiveFormats && rsExt._activePassDepthFormat) {
          scratch.depthFormat = rsExt._activePassDepthFormat;
        } else if (!scratch.depthFormat) {
          const tm = texMetaMap && texMetaMap.get(d.textureId);
          const tObj = processor.textures && processor.textures.get(d.textureId);
          scratch.depthFormat = (d.view && d.view.format) || (tm && tm.format) || (tObj && tObj.format) || null;
          if (!foundSampleCount) {
            const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
        }
        if (hasRsActiveFormats) {
          scratch.depthReadOnly = Boolean(rsExt._activePassDepthReadOnly === true);
          scratch.stencilReadOnly = Boolean(rsExt._activePassStencilReadOnly === true);
        } else {
          scratch.depthReadOnly = Boolean(d.depthReadOnly === true);
          scratch.stencilReadOnly = Boolean(d.stencilReadOnly === true);
        }
      } else if (!d || !d.textureId || d.textureId === SWAPCHAIN_TEXTURE_ID) {
        scratch.depthReadOnly = false;
        scratch.stencilReadOnly = false;
      }
      if (!foundSampleCount && hasRsActiveFormats && rsExt._activePassSampleCount > 0) {
        sampleCount = rsExt._activePassSampleCount;
      }
      scratch.sampleCount = sampleCount;
      ps.activePassFormats = scratch;
      ps.activePipelinePassFormatsChecked = null;
      populateActiveRenderPassAttachmentsFromDecoded(processor, ps, decoded);
      if (cacheActivePassTargetSize && ps.activePass) {
        cacheActivePassTargetSize(processor, ps, ps.activePass, rsExt);
      }
    };

    TargetProto._resolvePassCompatibleRenderPipeline = function _resolvePassCompatibleRenderPipeline(
      processor,
      pipelineId,
      basePipeline,
      rsExt,
      outResult = null
    ) {
      const ps = processor._presentState;
      const passFormats = ps && ps.activePassFormats;
      if (!passFormats || !pipelineId || !basePipeline || !rsExt) {
        return writePassCompatResult(outResult, 'ok', basePipeline);
      }
      if (processor.pipelines && !processor.pipelines.get(pipelineId)) {
        return writePassCompatResult(outResult, 'ok', basePipeline);
      }
      const pc = resolvePipelineCodec();
      if (!pc || typeof pc.getOrCreatePassCompatibleRenderPipeline !== 'function') {
        return writePassCompatResult(outResult, 'ok', basePipeline);
      }
      const pipeMeta =
        ps.activePipelineMeta !== undefined && ps.activePipelineMeta !== null
          ? ps.activePipelineMeta
          : processor._pipelineMeta
            ? processor._pipelineMeta.get(pipelineId) || null
            : null;
      const hasKnownPipeFormats = Boolean(
        pipeMeta &&
          (Array.isArray(pipeMeta.colorFormats) ||
            pipeMeta.depthFormat !== undefined ||
            typeof pipeMeta.sampleCount === 'number')
      );
      if (pipeMeta && pipeMeta.isV2 === false && !hasKnownPipeFormats && !pipeMeta.descriptorTemplate) {
        return writePassCompatResult(outResult, 'ok', basePipeline);
      }
      if (hasKnownPipeFormats && passFormatsEqual(pipeMeta, passFormats)) {
        return writePassCompatResult(outResult, 'ok', basePipeline);
      }
      let compat = null;
      try {
        compat = pc.getOrCreatePassCompatibleRenderPipeline(
          rsExt,
          pipelineId,
          passFormats.colorFormats,
          passFormats.depthFormat,
          passFormats.sampleCount,
          Boolean(passFormats.depthReadOnly),
          Boolean(passFormats.stencilReadOnly)
        );
      } catch (err) {
        processor._recordOpValidationError('SetPipeline', err);
        return writePassCompatResult(outResult, 'incompatible', null);
      }
      if (compat && typeof compat === 'object') {
        if (compat.pending === true || compat.status === 'pending' || compat.status === 'compiling') {
          this._passCompatPendingSkips += 1;
          return writePassCompatResult(outResult, 'pending', null);
        }
        if (compat.incompatible === true || compat.status === 'incompatible' || compat.skip === true) {
          return writePassCompatResult(outResult, 'incompatible', null);
        }
        if ('pipeline' in compat) {
          if (compat.pipeline) {
            if (compat.pipeline !== basePipeline) this._passCompatPipelineSwaps += 1;
            return writePassCompatResult(outResult, 'ok', compat.pipeline);
          }
          this._passCompatPendingSkips += 1;
          return writePassCompatResult(outResult, 'pending', null);
        }
        if (compat !== basePipeline) this._passCompatPipelineSwaps += 1;
        return writePassCompatResult(outResult, 'ok', compat);
      }
      // getOrCreatePassCompatibleRenderPipeline explicitly returns null when the pipeline's
      // attachment state (tracked via _pipelineMeta OR internal sidecar) mismatches the active
      // pass and the compatible variant is still compiling or unavailable — never fall back to
      // injecting the incompatible basePipeline.
      this._passCompatPendingSkips += 1;
      return writePassCompatResult(outResult, 'pending', null);
    };

    TargetProto._resolveExplicitPipelineLayoutMeta = function _resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt) {
      if (!rsExt || !rsExt.pipelineLayoutMeta || activeId === null || activeId === undefined) {
        return null;
      }
      let layoutId = 0;
      if (isCompute) {
        const cMeta = rsExt.computePipelineMeta ? rsExt.computePipelineMeta.get(activeId) || null : null;
        if (cMeta && typeof cMeta.layoutId === 'number' && cMeta.layoutId > 0) {
          layoutId = cMeta.layoutId;
        }
      } else {
        const ps = processor._presentState;
        const pMeta =
          (ps && ps.activePipelineMeta) ||
          (processor._pipelineMeta ? processor._pipelineMeta.get(activeId) || null : null);
        if (pMeta && typeof pMeta.layoutId === 'number' && pMeta.layoutId > 0) {
          layoutId = pMeta.layoutId;
        }
      }
      return layoutId > 0 ? rsExt.pipelineLayoutMeta.get(layoutId) || null : null;
    };

    TargetProto._isBindGroupRemappedForActivePipeline = function _isBindGroupRemappedForActivePipeline(bindGroup, bindGroupId, isCompute, activeId, activePipe, rsExt) {
      if (!bindGroup || !activePipe) return false;
      if (bindGroup._remappedForPipeline === activePipe) return true;
      if (bindGroup._remappedForPipeline !== undefined && bindGroup._remappedForPipeline !== activePipe) {
        return false;
      }
      if (!bindGroup._aliasDesc) {
        return false;
      }
      if (rsExt && rsExt._remapFastIndex && activeId !== null && activeId !== undefined) {
        const fastHit = rsExt._remapFastIndex.get(Boolean(isCompute), activeId, bindGroupId || 0);
        if (fastHit && fastHit.value === bindGroup) {
          bindGroup._remappedForPipeline = activePipe;
          return true;
        }
      }
      if (bindGroup._aliasDesc.layout && typeof activePipe.getBindGroupLayout === 'function') {
        try {
          const bgl0 = activePipe.getBindGroupLayout(0);
          if (bgl0 && bindGroup._aliasDesc.layout === bgl0) {
            bindGroup._remappedForPipeline = activePipe;
            return true;
          }
        } catch (_) {
          // Ignore getBindGroupLayout errors and fall through to cache index lookup.
        }
      }
      if (
        rsExt &&
        rsExt._remappedBgByPipelineKey &&
        rsExt.remappedBindGroups &&
        activeId !== null &&
        activeId !== undefined
      ) {
        const pipeKey = `${isCompute ? 'c' : 'r'}:${activeId}`;
        const keySet = rsExt._remappedBgByPipelineKey.get(pipeKey);
        if (keySet && keySet.size > 0) {
          const ownKey = bindGroup._remapCacheKey;
          if (ownKey !== undefined && keySet.has(ownKey) && rsExt.remappedBindGroups.get(ownKey) === bindGroup) {
            bindGroup._remappedForPipeline = activePipe;
            return true;
          }
          for (const k of keySet) {
            if (rsExt.remappedBindGroups.get(k) === bindGroup) {
              bindGroup._remappedForPipeline = activePipe;
              return true;
            }
          }
        }
      }
      return false;
    };

    TargetProto._tryRebindRawExplicitBindGroup = function _tryRebindRawExplicitBindGroup(
      processor,
      pass,
      groupIndex,
      bindGroupId,
      expectedBglId,
      rsExt,
      deferBind = false
    ) {
      if (!pass || !bindGroupId || !processor.bindGroups) return null;
      const rawBg = processor.bindGroups.get(bindGroupId) || null;
      if (!rawBg || rawBg.destroyed === true || rawBg._remappedForPipeline || rawBg._aliasDesc) {
        return null;
      }
      const rawDesc =
        rsExt && rsExt.bindGroupDescriptors ? rsExt.bindGroupDescriptors.get(bindGroupId) || null : null;
      if (expectedBglId > 0) {
        const rawLayoutId = rawDesc && typeof rawDesc.layoutId === 'number' ? rawDesc.layoutId : 0;
        if (rawLayoutId > 0 && !areBglEntriesCompatible(rsExt, rawLayoutId, expectedBglId)) {
          return null;
        }
      }
      const ps = processor._presentState;
      let dyn = ps && ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[groupIndex] : null;
      const requiredDynCount =
        rawDesc && Array.isArray(rawDesc.dynamicSlotMeta) ? rawDesc.dynamicSlotMeta.length : 0;
      if (requiredDynCount > 0) {
        if (!dyn || dyn.length !== requiredDynCount) {
          return null;
        }
        if (rsExt && typeof rsExt._sanitizeExplicitDynamicOffsets === 'function') {
          dyn = rsExt._sanitizeExplicitDynamicOffsets(bindGroupId, rawDesc, dyn);
        }
      } else {
        dyn = null;
      }
      if (deferBind && ps && groupIndex >= 0 && groupIndex < 4) {
        const bit = 1 << groupIndex;
        if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[groupIndex] = rawBg;
        if (rawDesc && ps.activeGroupDescs) ps.activeGroupDescs[groupIndex] = rawDesc;
        if (ps.activeGroupDynamicOffsets) ps.activeGroupDynamicOffsets[groupIndex] = dyn;
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | bit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~bit) >>> 0;
        ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
        if (fastPathMod) fastPathMod.invalidateIdentityWatermarks(ps);
        this._explicitBgRebinds += 1;
        return rawBg;
      }
      try {
        processor._passSetBindGroup(pass, groupIndex, rawBg, dyn);
      } catch (err) {
        processor._recordOpValidationError('SetBindGroup', err);
        return null;
      }
      if (ps && ps.activeGroupBindGroups && groupIndex >= 0 && groupIndex < 4) {
        const bit = 1 << groupIndex;
        ps.activeGroupBindGroups[groupIndex] = rawBg;
        if (rawDesc) ps.activeGroupDescs[groupIndex] = rawDesc;
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~bit) >>> 0;
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~bit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~bit) >>> 0;
        ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
        if (fastPathMod) fastPathMod.invalidateIdentityWatermarks(ps);
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        else ps.verifiedComputePass = null;
      }
      if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
        rsExt._recordPassBindGroup(pass, groupIndex, rawBg, dyn, ps ? ps.activePassKind : null);
      }
      this._explicitBgRebinds += 1;
      return rawBg;
    };

    TargetProto._resolveExplicitRequiredGroupsMask = function _resolveExplicitRequiredGroupsMask(processor, isCompute, activeId, activePipe, rsExt) {
      let mask = 0;
      const plMeta = rsExt
        ? this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt)
        : null;
      if (plMeta) {
        const groupBglIds = Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
        const reqMask = typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
        const bglMap = rsExt && rsExt.bindGroupLayouts ? rsExt.bindGroupLayouts : null;
        const maxGroup = groupBglIds ? Math.min(4, groupBglIds.length) : 4;
        for (let g = 0; g < maxGroup; g += 1) {
          const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
          const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
          const isEmptyBgl = Boolean(
            bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
          );
          if ((reqMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyBgl)) {
            mask |= 1 << g;
          }
        }
        return mask;
      }
      const bgls =
        activePipe &&
        activePipe.desc &&
        activePipe.desc.layout &&
        Array.isArray(activePipe.desc.layout.bindGroupLayouts)
          ? activePipe.desc.layout.bindGroupLayouts
          : null;
      if (bgls) {
        const maxGroup = Math.min(4, bgls.length);
        for (let g = 0; g < maxGroup; g += 1) {
          const bgl = bgls[g];
          if (bgl && Array.isArray(bgl.entries) && bgl.entries.length > 0) {
            mask |= 1 << g;
          }
        }
      }
      return mask;
    };

    TargetProto._resolveAutoComputeRequiredGroupsMask = function _resolveAutoComputeRequiredGroupsMask(processor, activeId, activePipe, rsExt) {
      let mask = 0;
      const bgCodec = resolveBindGroupCodec();
      const cMeta =
        rsExt && rsExt.computePipelineMeta && activeId !== null && activeId !== undefined
          ? rsExt.computePipelineMeta.get(activeId) || null
          : null;
      const origPlMeta =
        cMeta &&
        typeof cMeta.layoutId === 'number' &&
        cMeta.layoutId > 0 &&
        rsExt &&
        rsExt.pipelineLayoutMeta
          ? rsExt.pipelineLayoutMeta.get(cMeta.layoutId) || null
          : null;
      for (let g = 0; g < 4; g += 1) {
        const wgslBindings =
          bgCodec && rsExt && typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
            ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, true, activeId, g)
            : null;
        if (Array.isArray(wgslBindings)) {
          if (wgslBindings.length > 0) {
            mask |= 1 << g;
          }
          continue;
        }
        if (origPlMeta && ((origPlMeta.requiredGroupsMask || 0) & (1 << g)) !== 0) {
          mask |= 1 << g;
          continue;
        }
        if (activePipe && typeof activePipe.getBindGroupLayout === 'function') {
          try {
            const bgl = activePipe.getBindGroupLayout(g);
            if (bgl && Array.isArray(bgl.entries) && bgl.entries.length > 0) {
              mask |= 1 << g;
            }
          } catch (_) {
            // Unused group on layout:'auto' pipeline.
          }
        }
      }
      return mask;
    };

    TargetProto._bindExplicitGroupOnPass = function _bindExplicitGroupOnPass(processor, pass, groupIndex, bg, bgId, bgDesc, rsExt, isCompute) {
      if (!pass || !isLiveBindGroup(bg) || bg._remappedForPipeline || bg._aliasDesc) {
        return false;
      }
      const ps = processor._presentState;
      let dyn =
        ps && ps.activeGroupDynamicOffsets && groupIndex >= 0 && groupIndex < 4
          ? ps.activeGroupDynamicOffsets[groupIndex]
          : null;
      const requiredDynCount =
        bgDesc && Array.isArray(bgDesc.dynamicSlotMeta) ? bgDesc.dynamicSlotMeta.length : 0;
      if (requiredDynCount > 0) {
        if (!dyn || dyn.length !== requiredDynCount) {
          return false;
        }
        dyn = this._sanitizeDynamicOffsetsForGroup(
          processor,
          rsExt,
          bgId || 0,
          bgDesc,
          dyn,
          SKIP_TELEMETRY_SANITIZE_OPTS
        );
      } else if (bgDesc && Array.isArray(bgDesc.dynamicSlotMeta)) {
        dyn = null;
      }
      try {
        processor._passSetBindGroup(pass, groupIndex, bg, dyn);
      } catch (err) {
        processor._recordOpValidationError('SetBindGroup', err);
        return false;
      }
      if (ps && ps.activeGroupBindGroups && groupIndex >= 0 && groupIndex < 4) {
        ps.activeGroupBindGroups[groupIndex] = bg;
        if (bgDesc) ps.activeGroupDescs[groupIndex] = bgDesc;
        ps.bindGroupIdentityGen = (ps.bindGroupIdentityGen || 0) + 1;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
        if (fastPathMod) fastPathMod.invalidateIdentityWatermarks(ps);
        if (invalidateDrawWatermarks) invalidateDrawWatermarks(ps);
        else ps.verifiedComputePass = null;
      }
      if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
        rsExt._recordPassBindGroup(pass, groupIndex, bg, dyn, isCompute ? 'compute' : 'render');
      }
      this._explicitBgRebinds += 1;
      return true;
    };

    TargetProto._rebindActiveComputeBindGroups = function _rebindActiveComputeBindGroups(
      processor,
      pass,
      rsExt,
      remapped = null,
      remappedDyn = null,
      pipelineIdHint = null
    ) {
      const ps = processor._presentState;
      if (!ps || !pass) return;
      const targetPipeId =
        pipelineIdHint !== null && pipelineIdHint !== undefined
          ? pipelineIdHint
          : ps.activeComputePipelineId;
      const targetPipe =
        targetPipeId !== null && targetPipeId !== undefined
          ? ps.activeComputePipelineId === targetPipeId && ps.activeComputePipeline
            ? ps.activeComputePipeline
            : processor.computePipelines
              ? processor.computePipelines.get(targetPipeId) || null
              : null
          : null;
      const bgCodec = resolveBindGroupCodec();
      const isAuto = Boolean(
        targetPipe &&
          rsExt &&
          bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, true, targetPipeId, targetPipe)
      );
      const plMeta =
        targetPipe && !isAuto && rsExt
          ? this._resolveExplicitPipelineLayoutMeta(processor, true, targetPipeId, rsExt)
          : null;
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
      const requiredMask =
        plMeta && typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
      const bglMap = rsExt && rsExt.bindGroupLayouts ? rsExt.bindGroupLayouts : null;

      for (let g = 0; g < 4; g += 1) {
        const remappedBg = getRemappedBgForSlot(remapped, g);
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        let gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        let gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId > 0
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        let fallbackFrameBg = null;
        let fallbackFrameDyn = null;
        if (
          !isLiveBindGroup(origBg) &&
          gId === 0 &&
          g > 0 &&
          ps.frameGroupBindGroups
        ) {
          const fBg = ps.frameGroupBindGroups[g];
          if (isLiveBindGroup(fBg) && !fBg._remappedForPipeline && !fBg._aliasDesc) {
            fallbackFrameBg = fBg;
            gId = ps.frameGroupIds ? ps.frameGroupIds[g] : 0;
            gDesc =
              (ps.frameGroupDescs ? ps.frameGroupDescs[g] : null) ||
              (rsExt && rsExt.bindGroupDescriptors && gId > 0
                ? rsExt.bindGroupDescriptors.get(gId) || null
                : null);
            fallbackFrameDyn = ps.frameGroupDynamicOffsets ? ps.frameGroupDynamicOffsets[g] : null;
          }
        }

        let bg = null;
        let isAutoRemapped = false;
        let usedRemapped = false;

        if (isLiveBindGroup(remappedBg)) {
          const origIsAuto = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
          if (!targetPipe || isAuto === origIsAuto || (!isAuto && !origIsAuto)) {
            bg = remappedBg;
            isAutoRemapped = origIsAuto;
            usedRemapped = true;
          }
        }

        if (!bg && targetPipe) {
          if (isAuto) {
            if (
              isLiveBindGroup(origBg) &&
              (origBg._remappedForPipeline === targetPipe || origBg._v1DirectForPipeline === targetPipe)
            ) {
              bg = origBg;
              isAutoRemapped = Boolean(origBg._remappedForPipeline === targetPipe);
            }
          } else {
            const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
            const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
            const isEmptyBgl = Boolean(
              bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
            );
            const isRequired =
              (requiredMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyBgl);
            if (!plMeta || isRequired || expectedBglId > 0) {
              let cand =
                isLiveBindGroup(origBg) && !origBg._remappedForPipeline && !origBg._aliasDesc
                  ? origBg
                  : fallbackFrameBg;
              if (!cand && gId > 0 && processor.bindGroups) {
                const rawBg = processor.bindGroups.get(gId) || null;
                if (isLiveBindGroup(rawBg) && !rawBg._remappedForPipeline && !rawBg._aliasDesc) {
                  cand = rawBg;
                }
              }
              if (cand) {
                let compat = true;
                if (expectedBglId > 0) {
                  const actualBglId =
                    gDesc && typeof gDesc.layoutId === 'number' ? gDesc.layoutId : 0;
                  if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)) {
                    compat = false;
                  }
                }
                if (compat) {
                  bg = cand;
                }
              }
            }
          }
        }

        if (!bg) continue;

        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (fallbackFrameBg && bg === fallbackFrameBg
              ? fallbackFrameDyn
              : ps.activeGroupDynamicOffsets
                ? ps.activeGroupDynamicOffsets[g]
                : null);
        if (!isAutoRemapped) {
          const requiredDynCount =
            gDesc && Array.isArray(gDesc.dynamicSlotMeta) ? gDesc.dynamicSlotMeta.length : 0;
          if (requiredDynCount > 0) {
            if (!dyn || dyn.length !== requiredDynCount) {
              continue;
            }
            dyn = this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              gId,
              gDesc,
              dyn,
              SKIP_TELEMETRY_SANITIZE_OPTS
            );
          } else if (gDesc && Array.isArray(gDesc.dynamicSlotMeta)) {
            dyn = null;
          } else if (dyn && dyn.length > 0 && gDesc) {
            dyn = this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              gId,
              gDesc,
              dyn,
              SKIP_TELEMETRY_SANITIZE_OPTS
            );
          }
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          if (usedRemapped) {
            ps.passHasAppliedAliasRemap = true;
          } else if (ps.activeGroupBindGroups && !isLiveBindGroup(ps.activeGroupBindGroups[g])) {
            ps.activeGroupBindGroups[g] = bg;
            if (gId > 0 && ps.activeGroupIds && !ps.activeGroupIds[g]) {
              ps.activeGroupIds[g] = gId;
            }
            if (gDesc && ps.activeGroupDescs && !ps.activeGroupDescs[g]) {
              ps.activeGroupDescs[g] = gDesc;
            }
            if (dyn && ps.activeGroupDynamicOffsets && !ps.activeGroupDynamicOffsets[g]) {
              ps.activeGroupDynamicOffsets[g] = dyn;
            }
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, 'compute');
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
    };
  }

  const api = {
    installWgpuPassPipelineCompatOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassPipelineCompatOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
