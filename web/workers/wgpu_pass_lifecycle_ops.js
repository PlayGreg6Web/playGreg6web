'use strict';

// Pass target-size resolution, dummy-view & indirect guards, reset/device-lost
// cleanup, command-pool/frame subsystem lifecycle, and GPU stall profiling
// extracted from web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassLifecycleOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuPassLifecycleOps(TargetProto, deps) {
    const {
      COMBINED_DEPTH_STENCIL_FORMATS,
      DEFAULT_CLEAR_COLOR,
      FORCED_ASPECT_DEPTH_ONLY,
      FORCED_ASPECT_STENCIL_ONLY,
      MAX_PASS_COMMAND_POOL_SIZE,
      clearActiveRenderPassAttachments,
      clearDeferredRenderBindGroups,
      clearFrameGroupBindings,
      clearRenderPassReloadScratch,
      clearRenderPassUsageTracking,
      createPassCommandSlot,
      ensureSubmitLifetimeGuard,
      flushSubmitLifetimeGuard,
      opcodeLabel,
      resolveLayoutGuards,
      validateIndirectBufferCommand,
    } = deps;

    TargetProto._canReusePassDescScratch = function _canReusePassDescScratch(encoder) {
      if (this._reusePassDescScratch) return true;
      if (!encoder || typeof encoder !== 'object') return false;
      if (encoder._noRetainPassDescriptor === true) return true;
      return typeof GPUCommandEncoder !== 'undefined' && encoder instanceof GPUCommandEncoder;
    };

    TargetProto._resolveActivePassTargetSize = function _resolveActivePassTargetSize(processor, pass, out) {
      if (!processor) return null;
      const rsExt =
        typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : processor.extension || null;
      if (rsExt && rsExt._activePass !== null && rsExt._activePass === pass) {
        const ts = rsExt._activePassTargetSize;
        if (
          ts &&
          typeof ts.width === 'number' &&
          typeof ts.height === 'number' &&
          Number.isFinite(ts.width) &&
          Number.isFinite(ts.height) &&
          ts.width >= 1 &&
          ts.height >= 1
        ) {
          out.width = Math.floor(ts.width);
          out.height = Math.floor(ts.height);
          return out;
        }
      }
      const ps = processor._presentState;
      if (ps) {
        const tex = ps.swapchainTexture;
        if (
          tex &&
          typeof tex.width === 'number' &&
          typeof tex.height === 'number' &&
          Number.isFinite(tex.width) &&
          Number.isFinite(tex.height) &&
          tex.width >= 1 &&
          tex.height >= 1
        ) {
          out.width = Math.floor(tex.width);
          out.height = Math.floor(tex.height);
          return out;
        }
        const sw = ps.activeSwapchain;
        if (
          sw &&
          typeof sw.width === 'number' &&
          typeof sw.height === 'number' &&
          Number.isFinite(sw.width) &&
          Number.isFinite(sw.height) &&
          sw.width >= 1 &&
          sw.height >= 1
        ) {
          out.width = Math.floor(sw.width);
          out.height = Math.floor(sw.height);
          return out;
        }
      }
      if (
        typeof processor._viewportWidth === 'number' &&
        typeof processor._viewportHeight === 'number' &&
        Number.isFinite(processor._viewportWidth) &&
        Number.isFinite(processor._viewportHeight) &&
        processor._viewportWidth >= 1 &&
        processor._viewportHeight >= 1
      ) {
        out.width = Math.floor(processor._viewportWidth);
        out.height = Math.floor(processor._viewportHeight);
        return out;
      }
      const canvas = processor.ctx && processor.ctx.canvas ? processor.ctx.canvas : processor.canvas;
      if (
        canvas &&
        typeof canvas.width === 'number' &&
        typeof canvas.height === 'number' &&
        Number.isFinite(canvas.width) &&
        Number.isFinite(canvas.height) &&
        canvas.width >= 1 &&
        canvas.height >= 1
      ) {
        out.width = Math.floor(canvas.width);
        out.height = Math.floor(canvas.height);
        return out;
      }
      return null;
    };

    TargetProto._getDummyViewCacheForDevice = function _getDummyViewCacheForDevice(device) {
      if (!device || typeof device !== 'object') return null;
      let cache = this._dummyViewCachesByDevice.get(device);
      if (cache !== undefined) {
        return cache;
      }
      const guards = resolveLayoutGuards();
      if (!guards || typeof guards.createDummyTextureViewCache !== 'function') {
        return null;
      }
      cache = guards.createDummyTextureViewCache({ device, maxEntries: 64 });
      this._dummyViewCachesByDevice.set(device, cache);
      return cache;
    };

    /**
     * Guard a texture/view candidate against `layoutEntry` (`viewDimension` + `sampleType`),
     * coercing compatible 2D-family slices or substituting a cached dimension- and sampleType-
     * matched dummy view on unfixable mismatch (#2401 parity). Zero-alloc on hot paths.
     */
    TargetProto.guardTextureViewForLayoutEntry = function guardTextureViewForLayoutEntry(processor, textureOrMeta, viewDesc, layoutEntry) {
      const device = processor && processor.device ? processor.device : null;
      const guards = resolveLayoutGuards();
      if (!guards || typeof guards.evaluateTextureBindingCompatibility !== 'function') {
        if (textureOrMeta && typeof textureOrMeta.createView === 'function') {
          return viewDesc ? textureOrMeta.createView(viewDesc) : textureOrMeta.createView();
        }
        return textureOrMeta || null;
      }

      const compat = guards.evaluateTextureBindingCompatibility(
        textureOrMeta,
        viewDesc,
        layoutEntry,
        device,
        this._scratchTexCompat
      );

      if (compat.useDummy) {
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(this._viewDimGuardTracker, compat.mismatchKind);
        } else {
          this._viewDimGuardTracker.viewDimDummySubstitutions += 1;
        }
        if (compat.sampleTypeCompatible === false) {
          this._viewDimGuardTracker.sampleTypeDummySubstitutions += 1;
        }
        const cache = this._getDummyViewCacheForDevice(device);
        return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
      }

      const texObj = textureOrMeta && textureOrMeta.texObj ? textureOrMeta.texObj : textureOrMeta;
      const texMeta = textureOrMeta && textureOrMeta.texMeta ? textureOrMeta.texMeta : null;
      const texFormat =
        (texObj && typeof texObj.format === 'string' && texObj.format) ||
        (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
        (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format) ||
        null;
      const needsCombinedAspect = Boolean(
        texFormat &&
          COMBINED_DEPTH_STENCIL_FORMATS.has(texFormat) &&
          (!viewDesc || !viewDesc.aspect || viewDesc.aspect === 'all')
      );
      const forcedAspect = needsCombinedAspect
        ? layoutEntry && layoutEntry.texture && layoutEntry.texture.sampleType === 'uint'
          ? 'stencil-only'
          : 'depth-only'
        : null;

      if (compat.fit === guards.VIEW_FIT.COERCED && texObj && typeof texObj.createView === 'function') {
        let coercedDesc;
        const effDim = compat.coercedDimension || (viewDesc && viewDesc.dimension) || '2d';
        const is3D = effDim === '3d';
        if (
          forcedAspect !== null ||
          (viewDesc &&
            typeof viewDesc === 'object' &&
            (viewDesc.format !== undefined ||
              viewDesc.aspect !== undefined ||
              viewDesc.baseMipLevel !== undefined ||
              viewDesc.mipLevelCount !== undefined ||
              viewDesc.usage !== undefined))
        ) {
          coercedDesc = {
            ...(viewDesc || {}),
            dimension: effDim,
          };
          if (forcedAspect !== null) {
            coercedDesc.aspect = forcedAspect;
          }
          if (is3D) {
            coercedDesc.baseArrayLayer = 0;
            delete coercedDesc.arrayLayerCount;
          } else {
            if (compat.coercedBaseArrayLayer !== null) {
              coercedDesc.baseArrayLayer = compat.coercedBaseArrayLayer;
            }
            if (compat.coercedArrayLayerCount !== null) {
              coercedDesc.arrayLayerCount = compat.coercedArrayLayerCount;
            }
          }
        } else {
          coercedDesc = this._scratchCoercedViewDesc;
          coercedDesc.dimension = effDim;
          coercedDesc.baseArrayLayer = is3D
            ? 0
            : compat.coercedBaseArrayLayer !== null
              ? compat.coercedBaseArrayLayer
              : 0;
          coercedDesc.arrayLayerCount = is3D
            ? undefined
            : compat.coercedArrayLayerCount !== null
              ? compat.coercedArrayLayerCount
              : undefined;
        }
        try {
          const view = texObj.createView(coercedDesc);
          if (view) {
            this._viewDimGuardTracker.viewDimCoercions += 1;
            return view;
          }
        } catch (_err) {
          // Fall through to cached dummy view.
        }
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(
            this._viewDimGuardTracker,
            `${compat.sourceViewDim}->${compat.targetViewDim}`
          );
        }
        const cache = this._getDummyViewCacheForDevice(device);
        return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
      }

      if (texObj && typeof texObj.createView === 'function') {
        try {
          if (forcedAspect !== null) {
            if (!viewDesc || typeof viewDesc !== 'object') {
              return texObj.createView(
                forcedAspect === 'stencil-only' ? FORCED_ASPECT_STENCIL_ONLY : FORCED_ASPECT_DEPTH_ONLY
              );
            }
            const aspectDesc = { aspect: forcedAspect };
            if (viewDesc.label !== undefined) aspectDesc.label = viewDesc.label;
            if (viewDesc.format !== undefined) aspectDesc.format = viewDesc.format;
            if (viewDesc.dimension !== undefined) aspectDesc.dimension = viewDesc.dimension;
            if (viewDesc.baseMipLevel !== undefined) aspectDesc.baseMipLevel = viewDesc.baseMipLevel;
            if (viewDesc.mipLevelCount !== undefined) aspectDesc.mipLevelCount = viewDesc.mipLevelCount;
            if (viewDesc.baseArrayLayer !== undefined) aspectDesc.baseArrayLayer = viewDesc.baseArrayLayer;
            if (viewDesc.arrayLayerCount !== undefined) aspectDesc.arrayLayerCount = viewDesc.arrayLayerCount;
            if (viewDesc.usage !== undefined) aspectDesc.usage = viewDesc.usage;
            return texObj.createView(aspectDesc);
          }
          return viewDesc ? texObj.createView(viewDesc) : texObj.createView();
        } catch (_err) {
          const cache = this._getDummyViewCacheForDevice(device);
          return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
        }
      }
      return texObj || null;
    };

    TargetProto.invalidateDeviceGuards = function invalidateDeviceGuards(processorOrDevice) {
      const device =
        processorOrDevice && processorOrDevice.device
          ? processorOrDevice.device
          : processorOrDevice;
      if (device && typeof device === 'object') {
        const cache = this._dummyViewCachesByDevice.get(device);
        if (cache) {
          try {
            cache.destroy();
          } catch (_) {
            // Ignore teardown errors on a lost/mock device.
          }
          this._dummyViewCachesByDevice.delete(device);
        }
      }
    };

    TargetProto.reset = function reset(processor) {
      this._scratchSwapchainAttachment.view = null;
      this._scratchSwapchainAttachment.clearValue = undefined;
      this._scratchSwapchainPassDesc.timestampWrites = undefined;
      this._scratchComputePassDesc.timestampWrites = undefined;
      for (let i = 0; i < this._batchSlicePool.length; i += 1) {
        this._batchSlicePool[i].view = null;
      }
      this._computePassHasPipeline = false;
      this._inCoalescedPresent = false;
      this._everSawSetVertexBuffer = false;
      this._clearCoalescePrePassState();
      if (!processor || typeof processor !== 'object') {
        return;
      }
      const ps = processor._presentState;
      if (ps) {
        ps.encoder = null;
        ps.lastFinishedEncoder = null;
        ps.activeSwapchain = null;
        ps.swapchainTexture = null;
        ps.swapchainView = null;
        ps.activePass = null;
        ps.activePassKind = null;
        ps.renderPassOpened = false;
        ps.renderPassIdx = 0;
        ps.computePassIdx = 0;
        ps.activePipelineId = null;
        ps.activePipeline = null;
        ps.activePipelineMeta = null;
        ps.group0Entry = null;
        ps.activeComputePipelineId = null;
        ps.activeComputePipeline = null;
        ps.computePassHasPipeline = false;
        ps.specializedActiveKey = null;
        ps.cachedFrameSummary = null;
        ps.overLimitGroupsMask = 0;
        ps.activePassFormats = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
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
        ps.bindGroupStateGen = 0;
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
        clearFrameGroupBindings(ps);
      }
      const pc = processor._passControl;
      if (pc) {
        pc.encoder = null;
        pc.swapchainTexture = null;
        pc.swapchainView = null;
      }
      if (processor._activePassState) {
        this.resetActivePassState(processor);
      }
      if (processor._boundBindGroups || processor._boundVertexBuffers) {
        this.clearPresentPassBindings(processor);
      }
      if (processor._boundBindGroupSlots && processor._boundBindGroupSlots.size > 0) {
        for (const entry of processor._boundBindGroupSlots.values()) {
          if (entry) {
            entry.bindGroup = null;
            entry.meta = null;
            entry.entries = null;
            entry.desc = null;
          }
        }
      }
      if (processor._boundVertexBufferSlots && processor._boundVertexBufferSlots.size > 0) {
        for (const entry of processor._boundVertexBufferSlots.values()) {
          if (entry) {
            entry.buffer = null;
          }
        }
      }
      if (Array.isArray(processor._passCommandPool)) {
        this.clearPassCommands(processor);
      }
    };

    TargetProto.onDeviceLost = function onDeviceLost(processorOrDevice) {
      if (
        (this._midFrameSubmitChunks > 0 || this._computePassChunkSplits > 0) &&
        typeof console !== 'undefined' &&
        typeof console.warn === 'function'
      ) {
        try {
          console.warn(
            `[wgpu_pass_dispatch] device lost telemetry: midFrameSubmitChunks=${this._midFrameSubmitChunks}, computePassChunkSplits=${this._computePassChunkSplits}`
          );
        } catch (_) {
          // Ignore logging errors during device loss.
        }
      }
      if (this._indirectArgsScratchBuffer) {
        try {
          if (typeof this._indirectArgsScratchBuffer.destroy === 'function') {
            this._indirectArgsScratchBuffer.destroy();
          }
        } catch (_) {
          // Ignore destroy errors during device loss / teardown.
        }
        this._indirectArgsScratchBuffer = null;
        this._indirectArgsScratchDevice = null;
      }
      this.invalidateDeviceGuards(processorOrDevice);
      const isProcessor = Boolean(
        processorOrDevice &&
          typeof processorOrDevice === 'object' &&
          (processorOrDevice._presentState ||
            processorOrDevice._activePassState ||
            Array.isArray(processorOrDevice._passCommandPool))
      );
      if (!isProcessor) {
        this.reset(null);
        return;
      }
      const processor = processorOrDevice;
      this.reset(processor);
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingGpuDetile = false;
      processor._cachedCmdBuffer = null;
      processor._cachedCmdView = null;
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.onDeviceLost === 'function'
      ) {
        try {
          processor._passAliasResolver.onDeviceLost();
        } catch (_) {
          // Device-lost cleanup must never throw.
        }
      }
      let ext = processor.extension;
      while (ext) {
        try {
          if (typeof ext.onDeviceLost === 'function') {
            ext.onDeviceLost();
          } else if (typeof ext.reset === 'function') {
            ext.reset();
          }
        } catch (_) {
          // Device-lost cleanup must never throw.
        }
        ext = ext.next || null;
      }
    };

    TargetProto._validateIndirectForPass = function _validateIndirectForPass(processor, kind, opName, bufferId, offset, isRender) {
      const buffer = processor.buffers.get(bufferId);
      if (!buffer) {
        this._indirectValidationSkips += 1;
        if (isRender) {
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker && processor._presentState) {
            processor._diagnosticsTracker.recordDraw(processor._presentState.activePipelineId, true, 0);
          }
        }
        processor._recordOpValidationError(opName, `indirect buffer ${bufferId} not found`);
        return null;
      }
      const bufMeta = processor._bufferMeta ? processor._bufferMeta.get(bufferId) || null : null;
      const check = validateIndirectBufferCommand(
        kind,
        buffer,
        offset,
        bufMeta,
        this._scratchIndirectCheck
      );
      if (!check.valid) {
        this._indirectValidationSkips += 1;
        if (isRender) {
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker && processor._presentState) {
            processor._diagnosticsTracker.recordDraw(processor._presentState.activePipelineId, true, 0);
          }
        }
        let detail;
        if (check.reason === 'missing-or-destroyed') {
          detail = `indirect buffer ${bufferId} is destroyed`;
        } else if (check.reason === 'missing-indirect-usage') {
          detail = `indirect buffer ${bufferId} lacks GPUBufferUsage.INDIRECT (usage=0x${(check.usage >>> 0).toString(16)})`;
        } else if (check.reason === 'unaligned-or-invalid-offset') {
          detail = `indirect buffer ${bufferId} offset ${offset} is not a 4-byte-aligned non-negative integer`;
        } else {
          detail = `indirect buffer ${bufferId} range [${offset}, ${offset + check.requiredBytes}) exceeds buffer size ${check.bufferSize}`;
        }
        processor._recordOpValidationError(opName, detail);
        return null;
      }
      return buffer;
    };

    TargetProto.acquirePassCommand = function acquirePassCommand(processor, type) {
      const idx = processor._passCommandPoolUsed;
      processor._passCommandPoolUsed = idx + 1;
      let slot;
      if (idx < processor._passCommandPool.length) {
        slot = processor._passCommandPool[idx];
      } else {
        slot = createPassCommandSlot();
        processor._passCommandPool.push(slot);
      }
      slot.type = type;
      slot._wgpuMeta = null;
      return slot;
    };

    TargetProto.acquireSetBindGroup2Meta = function acquireSetBindGroup2Meta(processor, groupIndex, bindGroupId) {
      const idx = processor._setBindGroup2MetaPoolUsed;
      processor._setBindGroup2MetaPoolUsed = idx + 1;
      let meta;
      if (idx < processor._setBindGroup2MetaPool.length) {
        meta = processor._setBindGroup2MetaPool[idx];
        meta.groupIndex = groupIndex;
        meta.bindGroupId = bindGroupId;
      } else {
        meta = { kind: 'setBindGroup2', groupIndex, bindGroupId };
        processor._setBindGroup2MetaPool.push(meta);
      }
      return meta;
    };

    TargetProto.clearPassCommands = function clearPassCommands(processor) {
      const used = processor._passCommandPoolUsed;
      const pool = processor._passCommandPool;
      for (let i = 0; i < used; i += 1) {
        const slot = pool[i];
        slot.pipeline = null;
        slot.bindGroup = null;
        slot.dynamicOffsets = null;
        slot.size = undefined;
        slot._wgpuMeta = null;
      }
      processor._passCommandPoolUsed = 0;
      processor._setBindGroup2MetaPoolUsed = 0;
      if (pool.length > MAX_PASS_COMMAND_POOL_SIZE) {
        pool.length = MAX_PASS_COMMAND_POOL_SIZE;
      }
      if (processor._setBindGroup2MetaPool.length > MAX_PASS_COMMAND_POOL_SIZE) {
        processor._setBindGroup2MetaPool.length = MAX_PASS_COMMAND_POOL_SIZE;
      }
      processor._reusablePassCommands.length = 0;
      if (processor._passCommands !== processor._reusablePassCommands) {
        if (Array.isArray(processor._passCommands)) {
          processor._passCommands.length = 0;
        }
        processor._passCommands = processor._reusablePassCommands;
      }
      let ext = processor.extension;
      while (ext) {
        if (typeof ext._releaseFramePools === 'function') {
          ext._releaseFramePools();
        }
        ext = ext.next || null;
      }
    };

    TargetProto.getCachedDataView = function getCachedDataView(processor, buffer) {
      if (processor._cachedCmdBuffer === buffer && processor._cachedCmdView !== null) {
        return processor._cachedCmdView;
      }
      const view = new DataView(buffer);
      processor._cachedCmdBuffer = buffer;
      processor._cachedCmdView = view;
      return view;
    };

    TargetProto.resetFrameState = function resetFrameState(processor) {
      processor._earlyFlushedThisFrame = false;
      processor._readbackFlushWanted = false;
      if (this._visualProbePass) this._visualProbePass = null;
      if (this._visualProbeFramePasses) this._visualProbeFramePasses = null;
      processor._clearColor = DEFAULT_CLEAR_COLOR;
      if (
        processor._resourceOps &&
        typeof processor._resourceOps.clearQueuedCopyTextures === 'function'
      ) {
        processor._resourceOps.clearQueuedCopyTextures();
      }
      processor._clearPassCommands();
      processor._resetPerFrameDrawCounters();
      if (flushSubmitLifetimeGuard !== null) flushSubmitLifetimeGuard(processor);
    };

    TargetProto.ensurePendingEncoder = function ensurePendingEncoder(processor) {
      if (!processor._pendingEncoder && processor.device && typeof processor.device.createCommandEncoder === 'function') {
        processor._pendingEncoder = processor.device.createCommandEncoder();
        processor._hasPendingUploadCommands = false;
      }
      return processor._pendingEncoder;
    };

    TargetProto.advanceUniformRingForFrame = function advanceUniformRingForFrame(processor, frameIndex) {
      if (!processor.uniformRing || processor.uniformRing._destroyed) {
        return false;
      }
      if (processor._uniformRingFrameIndex === frameIndex) {
        return false;
      }
      if (typeof processor.uniformRing.advanceFrame === 'function') {
        try {
          processor.uniformRing.advanceFrame(frameIndex);
          processor._uniformRingFrameIndex = frameIndex;
          return true;
        } catch (_) {
          return false;
        }
      }
      if (typeof processor.uniformRing.beginFrame === 'function') {
        try {
          processor.uniformRing.beginFrame(frameIndex);
          processor._uniformRingFrameIndex = frameIndex;
          return true;
        } catch (_) {
          return false;
        }
      }
      return false;
    };

    TargetProto.beginSubsystemsForFrame = function beginSubsystemsForFrame(processor, frameIndex) {
      processor._frameStartMs = processor._getNowMs();
      if (ensureSubmitLifetimeGuard !== null) ensureSubmitLifetimeGuard(processor);
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.beginFrame === 'function'
      ) {
        processor.stagingPool.beginFrame(frameIndex);
      }
      processor._advanceUniformRingForFrame(frameIndex);
      if (
        processor.passTimer &&
        !processor.passTimer.isDestroyed &&
        typeof processor.passTimer.beginFrame === 'function'
      ) {
        processor.passTimer.beginFrame();
      }
      if (
        processor.gpuRecorder &&
        typeof processor.gpuRecorder.isSpikeTriggerEnabled === 'function' &&
        processor.gpuRecorder.isSpikeTriggerEnabled() &&
        typeof processor.gpuRecorder.beginFrame === 'function'
      ) {
        try {
          processor.gpuRecorder.beginFrame();
        } catch (_) {
          // Recorder telemetry must never break frame begin.
        }
      }
      if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.beginFrame === 'function'
      ) {
        const current =
          typeof processor.resourceRegistry.getStats === 'function'
            ? processor.resourceRegistry.getStats().currentFrame
            : 0;
        const targetFrame = Math.max(frameIndex, current);
        processor.resourceRegistry.beginFrame(targetFrame);
      }
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.beginFrame === 'function'
      ) {
        try {
          processor.resourceTable.beginFrame();
        } catch (_) {
          // ResourceTable beginFrame errors must not break frame begin.
        }
      }
      if (
        processor.drawExecutor &&
        typeof processor.drawExecutor.beginFrame === 'function'
      ) {
        processor.drawExecutor.beginFrame();
      }
      processor._resetPerFrameDrawCounters();
      processor._frameBegunForIndex = frameIndex;
    };

    TargetProto.ensureFrameBegun = function ensureFrameBegun(processor) {
      if (processor._frameBegunForIndex !== processor.frameCount) {
        processor._beginSubsystemsForFrame(processor.frameCount);
      }
    };

    TargetProto.endSubsystemsForFrame = function endSubsystemsForFrame(processor, workDoneFence = null, frameHints = null) {
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.endFrame === 'function'
      ) {
        processor.stagingPool.endFrame();
      }
      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.endFrame === 'function'
      ) {
        try {
          if (workDoneFence && typeof workDoneFence.then === 'function') {
            processor._uniformRingEndFrameOptsScratch.fence = workDoneFence;
            processor.uniformRing.endFrame(processor._uniformRingEndFrameOptsScratch);
            processor._uniformRingEndFrameOptsScratch.fence = null;
          } else {
            processor.uniformRing.endFrame();
          }
        } catch (_) {
          processor._uniformRingEndFrameOptsScratch.fence = null;
          // UniformRing endFrame errors must not break presentation.
        }
      }
      if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.endFrame === 'function'
      ) {
        processor.resourceRegistry.endFrame(workDoneFence);
      }
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.endFrame === 'function'
      ) {
        try {
          processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
        } catch (_) {
          // ResourceTable endFrame errors must not break presentation.
        }
      }
      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.endFrame === 'function'
      ) {
        processor.rtPool.endFrame();
      }
      const hints = frameHints && typeof frameHints === 'object' ? frameHints : null;
      if (hints && (hints.sceneTransition || hints.resolutionChanged)) {
        processor.trimTransientMemory({ maxIdleFrames: processor._oversizedRtReclaimIdleFrames });
      } else if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.reclaimOversizedIdle === 'function'
      ) {
        const shouldReclaim = Boolean(
          (hints && hints.isIdleFrame) ||
            (processor.frameCount > 0 &&
              processor.frameCount % processor._oversizedRtReclaimIntervalFrames === 0)
        );
        if (shouldReclaim) {
          processor.reclaimOversizedRenderTargets(processor._oversizedRtReclaimIdleFrames);
        }
      }
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.endFrame === 'function'
      ) {
        try {
          processor._passAliasResolver.endFrame();
        } catch (_) {
          // PassAliasResolver endFrame errors must not break presentation.
        }
      }
      processor._frameBegunForIndex = -1;
    };

    /**
     * Return a work-done fence for the most recent submission, or null when the queue fence is
     * unavailable. The returned promise never rejects: a torn-down/lost GPU instance
     * (`OperationError: A valid external Instance reference no longer exists.`) either throws
     * synchronously or rejects the fence, and both are recorded as a sanitized validation event
     * instead of escaping as an uncaught worker exception or unhandled rejection.
     *
     * @returns {Promise<void> | null}
     */
    TargetProto.getWorkDoneFence = function getWorkDoneFence(processor) {
      let queue = null;
      try {
        queue = processor.device ? processor.device.queue : null;
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
      if (!queue || typeof queue.onSubmittedWorkDone !== 'function') {
        return null;
      }
      let fence;
      try {
        fence = queue.onSubmittedWorkDone();
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
      if (!fence || typeof fence.then !== 'function') {
        return null;
      }
      try {
        return Promise.resolve(fence).then(
          processor._onWorkDoneFenceResolved,
          processor._onWorkDoneFenceRejected
        );
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
    };

    /**
     * Record a failed/rejected `onSubmittedWorkDone()` fence once per processor lifetime as a
     * sanitized validation event; subsequent failures only bump the counter.
     *
     * @param {unknown} err
     */
    TargetProto.noteWorkDoneFenceFailure = function noteWorkDoneFenceFailure(processor, err) {
      processor._workDoneFenceFailures += 1;
      if (processor._destroyed) {
        return;
      }
      // W100: a torn-down instance / lost device on the fence path triggers recovery.
      processor._maybeSignalDeviceLostFromError(err, 'work-done-fence');
      if (processor._workDoneFenceFailures !== 1) {
        return;
      }
      try {
        processor._recordOpValidationError('OnSubmittedWorkDone', this._sanitizeGpuErrorDetail(err));
      } catch (_) {
        // Never let telemetry recording escape from fence handling.
      }
    };

    /**
     * Record a failed present encode/submit (e.g. torn-down WebGPU instance) as a sanitized
     * `Present:` validation event without throwing.
     *
     * @param {unknown} err
     */
    TargetProto.notePresentSubmitFailure = function notePresentSubmitFailure(processor, err) {
      processor._presentSubmitFailures += 1;
      try {
        processor._recordOpValidationError('Present', this._sanitizeGpuErrorDetail(err));
      } catch (_) {
        // Never let telemetry recording escape from the present path.
      }
      // W100: a torn-down instance / lost device on the present path triggers recovery.
      processor._maybeSignalDeviceLostFromError(err, 'present');
    };

    /**
     * W100: emit a concise diagnostic line through the configured logger (default `console`).
     *
     * @param {'info' | 'warn' | 'error'} level
     * @param {string} message
     */
    TargetProto.logDiagnostic = function logDiagnostic(processor, level, message) {
      const logger = processor._logger;
      if (!logger) {
        return;
      }
      try {
        if (typeof logger === 'function') {
          logger(level, message);
        } else if (typeof logger[level] === 'function') {
          logger[level](message);
        } else if (typeof logger.log === 'function') {
          logger.log(message);
        }
      } catch (_) {
        // Logging must never break the render loop.
      }
    };

    TargetProto.resetStallProfileScratch = function resetStallProfileScratch(processor) {
      processor._stallOpCount.fill(0);
      processor._stallOpMs.fill(0);
      processor._stallOpMaxMs.fill(0);
      processor._stallOpBytes.fill(0);
      processor._stallBatchPackets = 0;
      processor._stallBatchBytes = 0;
      processor._stallReplayMs = 0;
      processor._stallSlowPacketLogs = 0;
      const pb = processor._stallPresentBreakdown;
      pb.count = 0;
      pb.getTexMs = 0;
      pb.cmdsMs = 0;
      pb.blitMs = 0;
      pb.probeMs = 0;
      pb.finishMs = 0;
      pb.submitMs = 0;
      pb.otherMs = 0;
    };

    TargetProto.formatStallProfileSummary = function formatStallProfileSummary(processor) {
      const counts = processor._stallOpCount;
      const ms = processor._stallOpMs;
      const maxMs = processor._stallOpMaxMs;
      const bytes = processor._stallOpBytes;
      const entries = [];
      for (let op = 0; op < 65; op += 1) {
        if (counts[op] > 0) {
          entries.push({
            op,
            count: counts[op],
            ms: ms[op],
            maxMs: maxMs[op],
            bytes: bytes[op],
          });
        }
      }
      entries.sort((a, b) => b.ms - a.ms || b.count - a.count);
      const topParts = [];
      const limit = Math.min(5, entries.length);
      for (let i = 0; i < limit; i += 1) {
        const e = entries[i];
        const name = e.op < 64 ? opcodeLabel(e.op) : 'Other';
        const mbPart = e.bytes >= 1024 * 1024 ? `,${(e.bytes / (1024 * 1024)).toFixed(1)}MB` : '';
        topParts.push(`${name}:${e.count}/${Math.round(e.ms)}ms(max=${Math.round(e.maxMs)}ms${mbPart})`);
      }
      const pb = processor._stallPresentBreakdown;
      const presentPart =
        pb.count > 0
          ? ` present(${pb.count})=[getTex=${Math.round(pb.getTexMs)}ms,cmds=${Math.round(pb.cmdsMs)}ms,blit=${Math.round(pb.blitMs)}ms,probe=${Math.round(pb.probeMs)}ms,finish=${Math.round(pb.finishMs)}ms,submit=${Math.round(pb.submitMs)}ms,other=${Math.round(pb.otherMs)}ms]`
          : '';
      return `packets=${processor._stallBatchPackets} bytes=${processor._stallBatchBytes} replayMs=${Math.round(processor._stallReplayMs)} topOps=[${topParts.join(',')}]${presentPart}`;
    };

    /**
     * Wave-5 (#663, #1077): Emit a rate-limited sanitized warning whenever a single GPU
     * operation (`executeCommandBuffer`, `queue.submit`, `createShaderModule`,
     * `createRenderPipeline`) exceeds `_gpuStallWarnMs` (default 1000ms).
     */
    TargetProto.maybeWarnGpuStall = function maybeWarnGpuStall(processor, opName, startMs, shaderHash = null, drawsCount = null, dispatchesCount = null, detail = null) {
      if (processor._gpuStallWarnMs <= 0 || typeof startMs !== 'number') {
        return false;
      }
      const endMs = processor._getNowMs();
      const durationMs = endMs - startMs;
      if (!Number.isFinite(durationMs) || durationMs <= processor._gpuStallWarnMs) {
        return false;
      }
      const op = typeof opName === 'string' && opName.length > 0 ? opName : 'gpu';
      const lastWarnMs = processor._gpuStallWarnLastByOp.get(op);
      if (
        lastWarnMs !== undefined &&
        processor._gpuStallWarnMinIntervalMs > 0 &&
        endMs - lastWarnMs < processor._gpuStallWarnMinIntervalMs
      ) {
        return false;
      }
      processor._gpuStallWarnLastByOp.set(op, endMs);
      processor._gpuStallWarnCount += 1;
      const cleanShader =
        shaderHash !== null && shaderHash !== undefined && String(shaderHash).length > 0
          ? this._sanitizeValidationErrorMessage(String(shaderHash))
          : null;
      const draws =
        typeof drawsCount === 'number' && Number.isFinite(drawsCount)
          ? Math.max(0, Math.floor(drawsCount))
          : processor._frameDrawsThisFrame;
      const dispatches =
        typeof dispatchesCount === 'number' && Number.isFinite(dispatchesCount)
          ? Math.max(0, Math.floor(dispatchesCount))
          : processor._computeDispatchCount;
      const shaderPart = cleanShader ? ` shader=${cleanShader}` : '';
      const cleanDetail =
        typeof detail === 'string' && detail.length > 0 ? ` ${detail}` : '';
      processor._logDiagnostic(
        'warn',
        `[wgpu_worker] GPU stall: op=${op} durationMs=${Math.round(durationMs)} frame=${processor.frameCount}${shaderPart} draws=${draws} dispatches=${dispatches}${cleanDetail}`
      );
      return true;
    };
  }

  const api = {
    installWgpuPassLifecycleOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassLifecycleOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
