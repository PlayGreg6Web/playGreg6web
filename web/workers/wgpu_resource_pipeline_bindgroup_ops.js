'use strict';

// Shader reflection pipeline layouts, render/compute pipeline creation, sampler
// creation, and bind-group reuse cache & metadata tracking extracted from
// web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourcePipelineBindGroupOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourcePipelineBindGroupOps(TargetProto, deps) {
    const {
      ADDRESS_MODE_NAMES,
      BIND_RESOURCE_TYPE,
      COMBINED_DEPTH_STENCIL_ASPECT_FORMATS,
      FILTER_MODE_NAMES,
      FROZEN_ASPECT_VIEW_DESC_DEPTH,
      FROZEN_ASPECT_VIEW_DESC_STENCIL,
      FROZEN_STORAGE_VIEW_DESCS,
      FROZEN_VIEW_DIM_DESCS,
      MAX_CACHED_BIND_GROUPS,
      OPCODES,
      TEXTURE_USAGE,
      TOPOLOGY_NAMES,
    } = deps;

    TargetProto.getBindGroupLayout = function getBindGroupLayout(processor, pipelineId, groupIndex) {
      const reflectedRender = processor._pipelineBindGroupLayouts.get(pipelineId);
      if (reflectedRender && reflectedRender[groupIndex]) {
        return reflectedRender[groupIndex];
      }
      const reflectedCompute = processor._computePipelineBindGroupLayouts.get(pipelineId);
      if (reflectedCompute && reflectedCompute[groupIndex]) {
        return reflectedCompute[groupIndex];
      }
      const pipeline = processor.pipelines.get(pipelineId) || processor.computePipelines.get(pipelineId);
      if (pipeline && typeof pipeline.getBindGroupLayout === 'function') {
        return pipeline.getBindGroupLayout(groupIndex);
      }
      return null;
    };

    TargetProto.resolveShaderReflection = function resolveShaderReflection(processor, shaderId, shaderEntry, stageName) {
      if (
        !processor.reflectionRegistry ||
        typeof processor.reflectionRegistry.getShaderReflection !== 'function'
      ) {
        return null;
      }
      if (typeof processor.reflectionRegistry.getStats === 'function') {
        const stats = processor.reflectionRegistry.getStats();
        if (stats && stats.shaderCount === 0) {
          return null;
        }
      }

      const explicitKey = processor._shaderReflectionKeys.get(shaderId);
      if (explicitKey !== undefined) {
        const hit = processor.reflectionRegistry.getShaderReflection(explicitKey);
        if (hit) return hit;
      }

      if (shaderEntry) {
        const hashCandidates = [
          shaderEntry.hashHex,
          shaderEntry.resolvedHash,
          shaderEntry.requestedHash,
        ];
        for (let hi = 0; hi < hashCandidates.length; hi += 1) {
          const h = hashCandidates[hi];
          if (typeof h === 'string' && h.length > 0) {
            const byHash = processor.reflectionRegistry.getShaderReflection(h);
            if (byHash) return byHash;
          }
        }
      }

      if (shaderEntry && shaderEntry.entryPoint && stageName) {
        const byStageName = processor.reflectionRegistry.getShaderReflection(
          `${stageName}:${shaderEntry.entryPoint}`
        );
        if (byStageName) return byStageName;
      }

      return null;
    };

    TargetProto.buildReflectedPipelineLayout = function buildReflectedPipelineLayout(processor, reflections, label) {
      if (
        !processor.reflectionRegistry ||
        !Array.isArray(reflections) ||
        reflections.length === 0 ||
        !processor.device ||
        typeof processor.device.createPipelineLayout !== 'function'
      ) {
        return null;
      }

      const cache = processor.pipelineCache;
      const hasCacheBgl =
        Boolean(cache) &&
        (typeof cache.createBindGroupLayoutFromReflection === 'function' ||
          typeof cache.getOrCreateBindGroupLayout === 'function');
      if (!hasCacheBgl && typeof processor.device.createBindGroupLayout !== 'function') {
        return null;
      }

      const capturedBgls = [];
      const capturedGroupDescs = [];
      let overLimitBgl = false;
      const collectorCache = {
        createBindGroupLayoutFromReflection: (desc) => {
          let bgl;
          if (cache && typeof cache.createBindGroupLayoutFromReflection === 'function') {
            bgl = cache.createBindGroupLayoutFromReflection(desc);
          } else if (cache && typeof cache.getOrCreateBindGroupLayout === 'function') {
            bgl = cache.getOrCreateBindGroupLayout(desc);
          } else {
            const guards =
              (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) || null;
            if (guards && typeof guards.checkPerStageBindingLimits === 'function') {
              const check = guards.checkPerStageBindingLimits(desc, processor.device);
              if (!check.ok) {
                overLimitBgl = true;
                return null;
              }
            }
            bgl = processor.device.createBindGroupLayout(desc);
          }
          if (!bgl) {
            overLimitBgl = true;
            return null;
          }
          capturedBgls.push(bgl);
          capturedGroupDescs.push(desc);
          return bgl;
        },
      };

      const layoutOptions = label ? { label } : {};
      const pipelineLayout = processor.reflectionRegistry.buildPipelineLayout(
        processor.device,
        collectorCache,
        reflections,
        layoutOptions
      );
      if (!pipelineLayout || overLimitBgl) {
        return null;
      }
      return {
        pipelineLayout,
        bindGroupLayouts: capturedBgls,
        groupDescriptors: capturedGroupDescs,
      };
    };

    TargetProto._unlinkBindGroupMetaRefs = function _unlinkBindGroupMetaRefs(processor, bgId) {
      if (!this._bindGroupMetaOwnedDeps || !this._bindGroupMetaRefs || !processor) {
        return;
      }
      const ownedMap = this._bindGroupMetaOwnedDeps.get(processor);
      if (!ownedMap) {
        return;
      }
      const prevDeps = ownedMap.get(bgId);
      if (!prevDeps) {
        return;
      }
      ownedMap.delete(bgId);
      const refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        return;
      }
      for (let i = 0; i < prevDeps.length; i += 1) {
        const set = refMap.get(prevDeps[i]);
        if (set) {
          set.delete(bgId);
          if (set.size === 0) {
            refMap.delete(prevDeps[i]);
          }
        }
      }
    };

    TargetProto._trackBindGroupMetaRefs = function _trackBindGroupMetaRefs(processor, bgId, resourceDepKeys) {
      if (!this._bindGroupMetaOwnedDeps || !this._bindGroupMetaRefs || !processor) {
        return;
      }
      this._unlinkBindGroupMetaRefs(processor, bgId);
      if (!Array.isArray(resourceDepKeys) || resourceDepKeys.length === 0) {
        return;
      }
      let ownedMap = this._bindGroupMetaOwnedDeps.get(processor);
      if (!ownedMap) {
        ownedMap = new Map();
        this._bindGroupMetaOwnedDeps.set(processor, ownedMap);
      }
      let refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        refMap = new Map();
        this._bindGroupMetaRefs.set(processor, refMap);
      }
      const tracked = [];
      for (let i = 0; i < resourceDepKeys.length; i += 1) {
        const dk = resourceDepKeys[i];
        if (
          !dk ||
          (!dk.startsWith('buf:') &&
            !dk.startsWith('tex:') &&
            !dk.startsWith('texv:') &&
            !dk.startsWith('smp:'))
        ) {
          continue;
        }
        tracked.push(dk);
        let set = refMap.get(dk);
        if (!set) {
          set = new Set();
          refMap.set(dk, set);
        }
        set.add(bgId);
      }
      if (tracked.length > 0) {
        ownedMap.set(bgId, tracked);
      }
    };

    TargetProto._pruneBindGroupMetaForResource = function _pruneBindGroupMetaForResource(processor, depKey, destroyedObj, destroyedObjAlt = null) {
      if (!this._bindGroupMetaRefs || !processor || !processor._bindGroupMeta || !depKey) {
        return 0;
      }
      const refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        return 0;
      }
      const bgIds = refMap.get(depKey);
      if (!bgIds || bgIds.size === 0) {
        return 0;
      }
      const snapshotIds = Array.from(bgIds);
      refMap.delete(depKey);
      const isSet = destroyedObj instanceof Set;
      const hasAnyTarget = Boolean(destroyedObj || destroyedObjAlt);
      let pruned = 0;
      for (let i = 0; i < snapshotIds.length; i += 1) {
        const bgId = snapshotIds[i];
        const meta = processor._bindGroupMeta.get(bgId);
        if (meta && Array.isArray(meta.entries) && meta.entries.length > 0) {
          if (hasAnyTarget) {
            const kept = [];
            let droppedAny = false;
            for (let j = 0; j < meta.entries.length; j += 1) {
              const entry = meta.entries[j];
              const res = entry && entry.resource;
              let matches = false;
              if (res && typeof res === 'object') {
                if (isSet) {
                  matches =
                    destroyedObj.has(res) ||
                    (res.buffer !== undefined && res.buffer !== null && destroyedObj.has(res.buffer)) ||
                    (destroyedObjAlt !== null &&
                      (res === destroyedObjAlt || res.buffer === destroyedObjAlt));
                } else {
                  matches =
                    (destroyedObj !== null &&
                      destroyedObj !== undefined &&
                      (res === destroyedObj || res.buffer === destroyedObj)) ||
                    (destroyedObjAlt !== null &&
                      (res === destroyedObjAlt || res.buffer === destroyedObjAlt));
                }
              }
              if (matches) {
                droppedAny = true;
              } else {
                kept.push(entry);
              }
            }
            if (droppedAny) {
              meta.entries = kept;
              pruned += 1;
            }
          } else {
            meta.entries = [];
            pruned += 1;
          }
        }
        if (typeof processor._invalidateSpecializedBindGroupsFor === 'function') {
          processor._invalidateSpecializedBindGroupsFor(bgId);
        }
      }
      return pruned;
    };

    TargetProto.getGpuObjectId = function getGpuObjectId(processor, obj) {
      if (!obj || typeof obj !== 'object') {
        return 0;
      }
      let id = processor._gpuObjectIds.get(obj);
      if (id === undefined) {
        id = processor._nextGpuObjectId;
        processor._nextGpuObjectId += 1;
        processor._gpuObjectIds.set(obj, id);
      }
      return id;
    };

    TargetProto.clearBindGroupReuseCache = function clearBindGroupReuseCache(processor) {
      if (processor._bindGroupReuseCache) {
        processor._bindGroupReuseCache.clear();
      }
      if (processor._bindGroupDeps) {
        processor._bindGroupDeps.clear();
      }
      processor._gpuObjectIds = new WeakMap();
    };

    TargetProto.evictBindGroupReuseKey = function evictBindGroupReuseKey(processor, sigKey) {
      const rec = processor._bindGroupReuseCache.get(sigKey);
      if (!rec) {
        return;
      }
      processor._bindGroupReuseCache.delete(sigKey);
      const deps = rec.depKeys;
      for (let i = 0; i < deps.length; i += 1) {
        const dk = deps[i];
        const set = processor._bindGroupDeps.get(dk);
        if (set) {
          set.delete(sigKey);
          if (set.size === 0) {
            processor._bindGroupDeps.delete(dk);
          }
        }
      }
    };

    TargetProto.invalidateBindGroupReuseFor = function invalidateBindGroupReuseFor(processor, depKey, obj = null) {
      if (depKey && processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        const set = processor._bindGroupDeps.get(depKey);
        if (set) {
          const keys = Array.from(set);
          for (let i = 0; i < keys.length; i += 1) {
            processor._evictBindGroupReuseKey(keys[i]);
          }
        }
      }
      if (obj && typeof obj === 'object' && processor._gpuObjectIds) {
        const objId = processor._gpuObjectIds.get(obj);
        if (objId !== undefined) {
          const objDepKey = `obj:${objId}`;
          const objSet = processor._bindGroupDeps.get(objDepKey);
          if (objSet) {
            const keys = Array.from(objSet);
            for (let i = 0; i < keys.length; i += 1) {
              processor._evictBindGroupReuseKey(keys[i]);
            }
          }
          processor._gpuObjectIds.delete(obj);
        }
      }
    };

    /**
     * Zero-array/object-allocation bind-group reuse key computation for cache lookups.
     * Avoids allocating `objIds` / `entriesSnapshot` on `_bindGroupReuseCache` hits.
     */
    TargetProto.computeBindGroupReuseKey = function computeBindGroupReuseKey(processor, layout, finalEntries) {
      if (!layout || typeof layout !== 'object' || !Array.isArray(finalEntries)) {
        return null;
      }
      if (layout.destroyed === true) {
        return null;
      }
      const layoutObjId = processor._getGpuObjectId(layout);
      if (layoutObjId === 0) {
        return null;
      }
      let key = `${layoutObjId}|${finalEntries.length}`;
      for (let i = 0; i < finalEntries.length; i += 1) {
        const entry = finalEntries[i];
        if (!entry || typeof entry !== 'object') {
          return null;
        }
        const res = entry.resource;
        if (!res || typeof res !== 'object') {
          return null;
        }
        if (res.buffer && typeof res.buffer === 'object') {
          if (res.buffer.destroyed === true) {
            return null;
          }
          const bufObjId = processor._getGpuObjectId(res.buffer);
          if (bufObjId === 0) {
            return null;
          }
          const off = res.offset !== undefined ? res.offset : 0;
          const sz = res.size !== undefined ? res.size : '';
          key += `|${entry.binding}:B:${bufObjId}:${off}:${sz}`;
        } else {
          if (res.destroyed === true) {
            return null;
          }
          const resObjId = processor._getGpuObjectId(res);
          if (resObjId === 0) {
            return null;
          }
          key += `|${entry.binding}:O:${resObjId}`;
        }
      }
      return key;
    };

    TargetProto.buildBindGroupReuseSignature = function buildBindGroupReuseSignature(processor, layout, finalEntries) {
      if (!layout || typeof layout !== 'object' || !Array.isArray(finalEntries)) {
        return null;
      }
      if (layout.destroyed === true) {
        return null;
      }
      const layoutObjId = processor._getGpuObjectId(layout);
      if (layoutObjId === 0) {
        return null;
      }
      let key = `${layoutObjId}|${finalEntries.length}`;
      const objIds = [layoutObjId];
      const entriesSnapshot = new Array(finalEntries.length);
      for (let i = 0; i < finalEntries.length; i += 1) {
        const entry = finalEntries[i];
        if (!entry || typeof entry !== 'object') {
          return null;
        }
        const res = entry.resource;
        if (!res || typeof res !== 'object') {
          return null;
        }
        if (res.buffer && typeof res.buffer === 'object') {
          if (res.buffer.destroyed === true) {
            return null;
          }
          const bufObjId = processor._getGpuObjectId(res.buffer);
          if (bufObjId === 0) {
            return null;
          }
          const off = res.offset !== undefined ? res.offset : 0;
          const sz = res.size !== undefined ? res.size : '';
          key += `|${entry.binding}:B:${bufObjId}:${off}:${sz}`;
          objIds.push(bufObjId);
          entriesSnapshot[i] = {
            binding: entry.binding,
            isBuffer: true,
            obj: res.buffer,
            offset: off,
            size: res.size,
          };
        } else {
          if (res.destroyed === true) {
            return null;
          }
          const resObjId = processor._getGpuObjectId(res);
          if (resObjId === 0) {
            return null;
          }
          key += `|${entry.binding}:O:${resObjId}`;
          objIds.push(resObjId);
          entriesSnapshot[i] = {
            binding: entry.binding,
            isBuffer: false,
            obj: res,
            offset: 0,
            size: undefined,
          };
        }
      }
      return { sigKey: key, objIds, entriesSnapshot };
    };

    TargetProto.isBindGroupCacheEntryLive = function isBindGroupCacheEntryLive(processor, cached, layout, finalEntries) {
      if (!cached || !cached.bindGroup || cached.layout !== layout || layout.destroyed === true) {
        return false;
      }
      const snap = cached.entriesSnapshot;
      if (!Array.isArray(snap) || !Array.isArray(finalEntries) || snap.length !== finalEntries.length) {
        return false;
      }
      for (let i = 0; i < snap.length; i += 1) {
        const prev = snap[i];
        const cur = finalEntries[i];
        if (!cur || cur.binding !== prev.binding) {
          return false;
        }
        const res = cur.resource;
        if (!res || typeof res !== 'object') {
          return false;
        }
        if (prev.isBuffer) {
          if (
            res.buffer !== prev.obj ||
            res.buffer.destroyed === true ||
            (res.offset !== undefined ? res.offset : 0) !== prev.offset ||
            res.size !== prev.size
          ) {
            return false;
          }
        } else if (res !== prev.obj || res.destroyed === true) {
          return false;
        }
      }
      return true;
    };

    TargetProto.storeBindGroupReuseEntry = function storeBindGroupReuseEntry(processor, sigKey, bindGroup, layout, entriesSnapshot, depKeys) {
      if (processor._bindGroupReuseCache.has(sigKey)) {
        processor._evictBindGroupReuseKey(sigKey);
      } else if (processor._bindGroupReuseCache.size >= MAX_CACHED_BIND_GROUPS) {
        const oldestKey = processor._bindGroupReuseCache.keys().next().value;
        if (oldestKey !== undefined) {
          processor._evictBindGroupReuseKey(oldestKey);
        }
      }
      const uniqueDeps = [];
      const seen = new Set();
      for (let i = 0; i < depKeys.length; i += 1) {
        const dk = depKeys[i];
        if (dk && !seen.has(dk)) {
          seen.add(dk);
          uniqueDeps.push(dk);
          let set = processor._bindGroupDeps.get(dk);
          if (!set) {
            set = new Set();
            processor._bindGroupDeps.set(dk, set);
          }
          set.add(sigKey);
        }
      }
      processor._bindGroupReuseCache.set(sigKey, {
        bindGroup,
        layout,
        entriesSnapshot,
        depKeys: uniqueDeps,
        depKeySet: seen,
      });
    };

    TargetProto.handleCreateRenderPipeline = function handleCreateRenderPipeline(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const vsShaderId = view.getUint32(payloadOffset + 4, true);
      const fsShaderId = view.getUint32(payloadOffset + 8, true);
      const vertexStride = view.getUint32(payloadOffset + 12, true);
      const topologyCode = view.getUint32(payloadOffset + 16, true);
      // Reserved pipeline flags at payloadOffset + 20 for future blend/depth state.

      const pendingRanged = processor._registerPendingRangedPipeline(
        id,
        'render',
        OPCODES.CREATE_RENDER_PIPELINE,
        fsShaderId !== 0 ? [vsShaderId, fsShaderId] : [vsShaderId],
        view,
        payloadOffset,
        24
      );
      if (pendingRanged.deferredOnly) {
        return;
      }

      const vsEntry = processor.ensureShaderModule(vsShaderId);
      if (!vsEntry) {
        processor._recordOpValidationError(
          'CreateRenderPipeline',
          `pipeline ${id}: unknown vertex shader module ${vsShaderId}`
        );
        return;
      }
      const fsEntry = fsShaderId !== 0 ? processor.ensureShaderModule(fsShaderId) : null;
      if (fsShaderId !== 0 && !fsEntry) {
        processor._recordOpValidationError(
          'CreateRenderPipeline',
          `pipeline ${id}: unknown fragment shader module ${fsShaderId}`
        );
        return;
      }

      const isFallback = Boolean(
        (vsEntry && vsEntry.source === 'builtin') || (fsEntry && fsEntry.source === 'builtin')
      );
      const usesFallbackShader = Boolean(
        (vsEntry && (vsEntry.source === 'builtin' || vsEntry.source === 'fallback')) ||
          (fsEntry && (fsEntry.source === 'builtin' || fsEntry.source === 'fallback'))
      );
      const isRealPack = Boolean(
        vsEntry && vsEntry.source === 'pack' && (fsShaderId === 0 || (fsEntry && fsEntry.source === 'pack'))
      );
      const expectsGroup0 = Boolean(
        this._wgslDeclaresGroup0(vsEntry && vsEntry.code) || this._wgslDeclaresGroup0(fsEntry && fsEntry.code)
      );
      const effectiveFallbackProfile =
        vsEntry && vsEntry.fallbackProfile && vsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
          ? vsEntry.fallbackProfile
          : fsEntry && fsEntry.fallbackProfile && fsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
            ? fsEntry.fallbackProfile
            : isFallback
              ? this._fallbackProfile.DEFAULT
              : null;

      const vsRefl = processor._resolveShaderReflection(vsShaderId, vsEntry, 'vertex');
      const fsRefl = fsEntry ? processor._resolveShaderReflection(fsShaderId, fsEntry, 'fragment') : null;
      if (processor.pipelineCache && typeof processor.pipelineCache.registerShaderModuleReflection === 'function') {
        if (vsRefl && vsEntry && vsEntry.module) {
          try {
            processor.pipelineCache.registerShaderModuleReflection(vsEntry.module, vsRefl);
          } catch (_) {
            // Non-fatal: ignore custom mock registration errors.
          }
        }
        if (fsRefl && fsEntry && fsEntry.module) {
          try {
            processor.pipelineCache.registerShaderModuleReflection(fsEntry.module, fsRefl);
          } catch (_) {
            // Non-fatal: ignore custom mock registration errors.
          }
        }
      }
      const matchedRefls = [];
      if (vsRefl) matchedRefls.push(vsRefl);
      if (fsRefl) matchedRefls.push(fsRefl);

      const reflected = processor._buildReflectedPipelineLayout(matchedRefls, `render-pipeline-${id}`);
      if (reflected) {
        processor._pipelineBindGroupLayouts.set(id, reflected.bindGroupLayouts);
        processor._pipelineReflectionGroups.set(id, reflected.groupDescriptors || []);
      } else {
        processor._pipelineBindGroupLayouts.delete(id);
        processor._pipelineReflectionGroups.delete(id);
      }

      const topology = TOPOLOGY_NAMES[topologyCode] || 'triangle-list';
      let vertexBuffers;
      if (effectiveFallbackProfile === this._fallbackProfile.FULLSCREEN_TRIANGLE_CBV && !vsRefl) {
        vertexBuffers = [];
      } else if (
        effectiveFallbackProfile === this._fallbackProfile.SPLASH_RECT_24B &&
        vertexStride === this._texturedQuad24bStride &&
        !vsRefl
      ) {
        vertexBuffers = [
          {
            arrayStride: this._fallbackVertexLayoutSplashRect24b.arrayStride,
            stepMode: this._fallbackVertexLayoutSplashRect24b.stepMode,
            attributes: this._fallbackVertexLayoutSplashRect24b.attributes.map((a) => ({ ...a })),
          },
        ];
      } else if (
        effectiveFallbackProfile === this._fallbackProfile.TEXTURED_QUAD_24B &&
        vertexStride === this._texturedQuad24bStride &&
        !vsRefl
      ) {
        vertexBuffers = [
          {
            arrayStride: this._fallbackVertexLayout24b.arrayStride,
            stepMode: this._fallbackVertexLayout24b.stepMode,
            attributes: this._fallbackVertexLayout24b.attributes.map((a) => ({ ...a })),
          },
        ];
      } else {
        vertexBuffers =
          vertexStride > 0
            ? [
                {
                  arrayStride: vertexStride,
                  attributes: [
                    {
                      shaderLocation: 0,
                      offset: 0,
                      format: vertexStride >= 12 ? 'float32x3' : vertexStride >= 8 ? 'float32x2' : 'float32',
                    },
                  ],
                },
              ]
            : [];
      }

      if (
        vsRefl &&
        vertexStride > 0 &&
        Array.isArray(vsRefl.vertexInputs) &&
        vsRefl.vertexInputs.length > 0 &&
        processor.reflectionRegistry &&
        typeof processor.reflectionRegistry.buildVertexBufferLayouts === 'function'
      ) {
        try {
          const reflectedVbl = processor.reflectionRegistry.buildVertexBufferLayouts(vsRefl, vertexStride);
          if (Array.isArray(reflectedVbl) && reflectedVbl.length > 0) {
            vertexBuffers = reflectedVbl;
          }
        } catch (_) {
          // Keep default single-attribute vertex layout when stride/format overrides don't match.
        }
      }

      const descriptor = {
        layout: reflected ? reflected.pipelineLayout : 'auto',
        vertex: {
          module: vsEntry.module,
          entryPoint: vsRefl && vsRefl.entryPoint ? vsRefl.entryPoint : 'vs_main',
          buffers: vertexBuffers,
        },
        primitive: {
          topology,
        },
      };

      if (fsEntry) {
        descriptor.fragment = {
          module: fsEntry.module,
          entryPoint: fsRefl && fsRefl.entryPoint ? fsRefl.entryPoint : 'fs_main',
          targets: [{ format: processor._getRenderTargetFormat() }],
        };
      }

      const vsGen = processor._shaderModuleGenerations.get(vsShaderId) || 0;
      const fsGen = fsShaderId !== 0 ? processor._shaderModuleGenerations.get(fsShaderId) || 0 : 0;
      const rtFormat = fsEntry ? processor._getRenderTargetFormat() : 'none';
      const renderFastKey = `v1r:${vsGen}:${fsGen}:${vertexStride}:${topology}:${rtFormat}:${reflected ? 'r' : 'a'}:${effectiveFallbackProfile || ''}`;

      let pipeline;
      const pipeStallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
      const pipeStallShaderHash =
        (vsEntry && (vsEntry.requestedHash || vsEntry.hashHex)) ||
        (fsEntry && (fsEntry.requestedHash || fsEntry.hashHex)) ||
        null;
      try {
        if (processor.pipelineCache && typeof processor.pipelineCache.getFastRenderPipeline === 'function') {
          pipeline = processor.pipelineCache.getFastRenderPipeline(renderFastKey, descriptor);
        } else if (
          processor.pipelineCache &&
          typeof processor.pipelineCache.getOrCreateRenderPipeline === 'function'
        ) {
          pipeline = processor.pipelineCache.getOrCreateRenderPipeline(descriptor, renderFastKey);
        } else {
          pipeline = processor.device.createRenderPipeline(descriptor);
        }
      } catch (err) {
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall('createRenderPipeline', pipeStallStartMs, pipeStallShaderHash);
        }
        if (!pendingRanged.pending) {
          processor._recordOpValidationError('CreateRenderPipeline', err);
        }
        return;
      }
      if (processor._gpuStallWarnMs > 0) {
        processor._maybeWarnGpuStall('createRenderPipeline', pipeStallStartMs, pipeStallShaderHash);
      }
      if (!pipeline) {
        // W268 negative-cached (quarantined) or failed pipeline compile — skip cleanly.
        return;
      }
      const prevPipeline = processor.pipelines.get(id);
      if (prevPipeline && prevPipeline !== pipeline) {
        processor._invalidateBindGroupReuseFor(`pipe:${id}`, prevPipeline);
      }
      processor.pipelines.set(id, pipeline);
      processor._pipelineMeta.set(id, {
        id,
        vsShaderId,
        fsShaderId,
        vertexStride,
        topology,
        isV2: false,
        hasReflectedLayout: Boolean(reflected),
        isRealPack,
        isFallback,
        usesFallbackShader,
        expectsGroup0,
        fallbackProfile: effectiveFallbackProfile,
      });
      processor._invalidateSpecializedPipelinesFor(id);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('renderPipeline', id, pipeline, {
          byteSize: 0,
          label: `renderPipeline:${id}`,
        });
      }
      if (typeof processor._evictColdShaderModules === 'function') {
        processor._evictColdShaderModules();
      }
    };

    TargetProto.handleCreateSampler = function handleCreateSampler(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const addressModeU = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 4, true)] || 'clamp-to-edge';
      const addressModeV = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 8, true)] || 'clamp-to-edge';
      const addressModeW = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 12, true)] || 'clamp-to-edge';
      const magFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 16, true)] || 'nearest';
      const minFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 20, true)] || 'nearest';
      const mipmapFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 24, true)] || 'nearest';
      const maxAnisotropy = Math.max(1, view.getUint32(payloadOffset + 28, true));

      const prevSampler = processor.samplers.get(id);
      if (prevSampler) {
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`smp:${id}`, prevSampler);
        }
        this._pruneBindGroupMetaForResource(processor, `smp:${id}`, prevSampler);
      }
      const sampler = processor.device.createSampler({
        addressModeU,
        addressModeV,
        addressModeW,
        magFilter,
        minFilter,
        mipmapFilter,
        maxAnisotropy,
      });
      processor.samplers.set(id, sampler);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('sampler', id, sampler, {
          byteSize: 0,
          label: `sampler:${id}`,
        });
      }
    };

    TargetProto.handleCreateComputePipeline = function handleCreateComputePipeline(processor, view, payloadOffset) {
      const built = processor._buildComputePipelineDescriptorV1(view, payloadOffset);
      if (!built) return;
      const csGen = processor._shaderModuleGenerations.get(built.csShaderId) || 0;
      const computeFastKey = `v1c:${csGen}:${built.reflected ? 'r' : 'a'}`;
      let pipeline;
      try {
        if (processor.pipelineCache && typeof processor.pipelineCache.getFastComputePipeline === 'function') {
          pipeline = processor.pipelineCache.getFastComputePipeline(computeFastKey, built.descriptor);
        } else if (
          processor.pipelineCache &&
          typeof processor.pipelineCache.getOrCreateComputePipeline === 'function'
        ) {
          pipeline = processor.pipelineCache.getOrCreateComputePipeline(built.descriptor, computeFastKey);
        } else {
          pipeline = processor.device.createComputePipeline(built.descriptor);
        }
      } catch (err) {
        if (!processor._pendingRangedPipelines.has(built.id)) {
          processor._recordOpValidationError('CreateComputePipeline', err);
        }
        return;
      }
      if (!pipeline) {
        // W268 negative-cached (quarantined) or failed compute pipeline compile — skip cleanly.
        return;
      }
      processor._computePipelineMeta.set(built.id, { csShaderId: built.csShaderId });
      processor._registerComputePipelineV1(built.id, pipeline);
    };

    /**
     * Decode a v1 CreateComputePipeline payload into a descriptor (reflected explicit layout when
     * available, else 'auto'). Records the reflected bind group layouts for getBindGroupLayout().
     *
     * @returns {{ id: number, csShaderId: number, reflected: boolean, descriptor: GPUComputePipelineDescriptor } | null}
     */
    TargetProto.buildComputePipelineDescriptorV1 = function buildComputePipelineDescriptorV1(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const csShaderId = view.getUint32(payloadOffset + 4, true);
      // Reserved flags at payloadOffset + 8 and reserved at payloadOffset + 12.

      const csEntry = processor.ensureShaderModule(csShaderId);
      if (!csEntry) return null;

      const csRefl = processor._resolveShaderReflection(csShaderId, csEntry, 'compute');
      const reflected = csRefl
        ? processor._buildReflectedPipelineLayout([csRefl], `compute-pipeline-${id}`)
        : null;
      if (reflected) {
        processor._computePipelineBindGroupLayouts.set(id, reflected.bindGroupLayouts);
        processor._computePipelineReflectionGroups.set(id, reflected.groupDescriptors || []);
      } else {
        processor._computePipelineBindGroupLayouts.delete(id);
        processor._computePipelineReflectionGroups.delete(id);
      }

      return {
        id,
        csShaderId,
        reflected: Boolean(reflected),
        descriptor: {
          layout: reflected ? reflected.pipelineLayout : 'auto',
          compute: {
            module: csEntry.module,
            entryPoint: csRefl && csRefl.entryPoint ? csRefl.entryPoint : 'cs_main',
          },
        },
      };
    };

    TargetProto.registerComputePipelineV1 = function registerComputePipelineV1(processor, id, pipeline) {
      const prevCompute = processor.computePipelines.get(id);
      if (prevCompute && prevCompute !== pipeline) {
        processor._invalidateBindGroupReuseFor(`pipe:${id}`, prevCompute);
      }
      processor.computePipelines.set(id, pipeline);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('computePipeline', id, pipeline, {
          byteSize: 0,
          label: `computePipeline:${id}`,
        });
      }
      if (typeof processor._evictColdShaderModules === 'function') {
        processor._evictColdShaderModules();
      }
    };

    TargetProto.handleCreateBindGroup = function handleCreateBindGroup(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const pipelineId = view.getUint32(payloadOffset + 4, true);
      const groupIndex = view.getUint32(payloadOffset + 8, true);
      const entryCount = view.getUint32(payloadOffset + 12, true);
      if (16 + entryCount * 32 > payloadBytes) {
        processor._recordOpValidationError(
          'CreateBindGroup',
          `bind group ${id}: truncated payload (${payloadBytes}B < ${16 + entryCount * 32}B)`
        );
        return;
      }

      const renderPipeline = processor.pipelines.get(pipelineId);
      const computePipeline = processor.computePipelines.get(pipelineId);
      const pipeline = renderPipeline || computePipeline;
      const pipeMeta = processor._pipelineMeta.get(pipelineId) || null;
      const renderStateExt = processor._getRenderStateExtension();

      let layout = null;
      let layoutDepKey = pipeline ? `pipe:${pipelineId}` : `bgl:${pipelineId}`;
      if (!pipeline) {
        const bglRec =
          renderStateExt && renderStateExt.bindGroupLayouts
            ? renderStateExt.bindGroupLayouts.get(pipelineId)
            : null;
        const pendingLayout =
          bglRec && bglRec.layout
            ? null
            : processor._pendingAsyncPipelineBindGroupLayout(pipelineId, groupIndex);
        if (bglRec && bglRec.layout) {
          layout = bglRec.layout;
        } else if (pendingLayout) {
          layout = pendingLayout;
          layoutDepKey = `pipe:${pipelineId}`;
        } else {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: unknown pipeline or bind group layout ${pipelineId}`
          );
          return;
        }
      } else if (pipeMeta && pipeMeta.isFallback) {
        try {
          layout = processor.getBindGroupLayout(pipelineId, groupIndex);
        } catch (_) {
          layout = null;
        }
      } else {
        try {
          layout = processor.getBindGroupLayout(pipelineId, groupIndex);
        } catch (err) {
          processor._recordOpValidationError('CreateBindGroup', err);
          return;
        }
        if (!layout) {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: pipeline ${pipelineId} has no bind group layout for @group(${groupIndex})`
          );
          return;
        }
      }

      const layoutGroupForSynth = processor._getBindGroupLayoutEntriesForSynthesis(
        pipelineId,
        groupIndex,
        pipeMeta,
        renderStateExt
      );
      const layoutEntriesArr = Array.isArray(layoutGroupForSynth)
        ? layoutGroupForSynth
        : layoutGroupForSynth && Array.isArray(layoutGroupForSynth.entries)
          ? layoutGroupForSynth.entries
          : null;

      const entries = [];
      const depKeys = [`bg:${id}`, layoutDepKey];
      let hasCbv = false;
      let hasTexture = false;
      let hasSampler = false;
      for (let i = 0; i < entryCount; i++) {
        const entryOffset = payloadOffset + 16 + i * 32;
        const binding = view.getUint32(entryOffset, true);
        const resourceType = view.getUint32(entryOffset + 4, true);
        const resourceId = view.getUint32(entryOffset + 8, true);
        const offset = Number(view.getBigUint64(entryOffset + 16, true));
        const size = Number(view.getBigUint64(entryOffset + 24, true));

        if (resourceType === BIND_RESOURCE_TYPE.BUFFER) {
          const buffer = processor.buffers.get(resourceId);
          if (!buffer || buffer.destroyed === true) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown buffer ${resourceId}`
            );
            return;
          }
          const resource = { buffer, offset };
          if (size > 0) {
            resource.size = size;
          }
          hasCbv = true;
          depKeys.push(`buf:${resourceId}`);
          entries.push({ binding, resource });
        } else if (resourceType === BIND_RESOURCE_TYPE.TEXTURE_VIEW) {
          const texture = processor.textures.get(resourceId) || null;
          let layoutEntry = null;
          if (layoutEntriesArr !== null) {
            for (let li = 0; li < layoutEntriesArr.length; li += 1) {
              const cand = layoutEntriesArr[li];
              if (cand && cand.binding === binding) {
                layoutEntry = cand;
                break;
              }
            }
          }
          let textureView = null;
          if (texture && texture.destroyed === true) {
            textureView = null;
          } else if (texture && typeof texture.createView === 'function') {
            const texMeta = processor._textureMeta ? processor._textureMeta.get(resourceId) || null : null;
            const texFmt =
              (typeof texture.format === 'string' && texture.format) ||
              (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
              (texture.desc && typeof texture.desc.format === 'string' && texture.desc.format) ||
              null;
            const texDim =
              (typeof texture.dimension === 'string' && texture.dimension) ||
              (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) ||
              (texture.desc && typeof texture.desc.dimension === 'string' && texture.desc.dimension) ||
              '2d';
            const isCombinedDepthStencil = Boolean(
              texFmt && Object.prototype.hasOwnProperty.call(COMBINED_DEPTH_STENCIL_ASPECT_FORMATS, texFmt)
            );
            if (isCombinedDepthStencil) {
              const wantAspect =
                layoutEntry && layoutEntry.texture && layoutEntry.texture.sampleType === 'uint'
                  ? 'stencil-only'
                  : 'depth-only';
              const wantViewDim =
                layoutEntry && layoutEntry.texture && layoutEntry.texture.viewDimension
                  ? layoutEntry.texture.viewDimension
                  : null;
              const aspectViewDesc = wantViewDim
                ? { aspect: wantAspect, dimension: wantViewDim }
                : wantAspect === 'stencil-only'
                  ? FROZEN_ASPECT_VIEW_DESC_STENCIL
                  : FROZEN_ASPECT_VIEW_DESC_DEPTH;
              textureView = processor._createSafeTextureView(texture, aspectViewDesc, resourceId);
            } else if (layoutEntry && layoutEntry.storageTexture) {
              const wantDim =
                texDim === '3d'
                  ? '3d'
                  : layoutEntry.storageTexture.viewDimension || '2d';
              const storageViewDesc =
                FROZEN_STORAGE_VIEW_DESCS[wantDim] ||
                (wantDim === '2d'
                  ? FROZEN_STORAGE_VIEW_DESCS['2d']
                  : {
                      dimension: wantDim,
                      baseMipLevel: 0,
                      mipLevelCount: 1,
                      usage: TEXTURE_USAGE.STORAGE_BINDING,
                    });
              textureView = processor._createSafeTextureView(texture, storageViewDesc, resourceId);
            } else if (
              layoutEntry &&
              layoutEntry.texture &&
              typeof layoutEntry.texture.viewDimension === 'string' &&
              layoutEntry.texture.viewDimension !== '' &&
              (layoutEntry.texture.viewDimension === 'cube' ||
                layoutEntry.texture.viewDimension === 'cube-array' ||
                layoutEntry.texture.viewDimension === '2d-array' ||
                (layoutEntry.texture.viewDimension === '2d' &&
                  texDim === '2d' &&
                  ((typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 1) ||
                    (texMeta && texMeta.depthOrArrayLayers > 1))))
            ) {
              const dimDesc =
                FROZEN_VIEW_DIM_DESCS[layoutEntry.texture.viewDimension] || {
                  dimension: layoutEntry.texture.viewDimension,
                };
              textureView = processor._createSafeTextureView(texture, dimDesc, resourceId);
            }
          }
          if (!textureView && (!texture || texture.destroyed !== true)) {
            const cachedDefault = processor.textureViews.get(resourceId);
            if (cachedDefault && cachedDefault.destroyed !== true) {
              textureView = cachedDefault;
            } else if (texture && typeof texture.createView === 'function') {
              textureView = processor._createSafeTextureView(texture, null, resourceId);
              if (textureView) {
                processor.textureViews.set(resourceId, textureView);
                if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
                  processor.resourceRegistry.register('textureView', resourceId, textureView, {
                    byteSize: 0,
                    label: `textureView:${resourceId}`,
                  });
                }
              }
            }
          }
          if (!textureView) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown texture ${resourceId}`
            );
            return;
          }
          hasTexture = true;
          depKeys.push(`tex:${resourceId}`, `texv:${resourceId}`);
          entries.push({ binding, resource: textureView });
        } else if (resourceType === BIND_RESOURCE_TYPE.SAMPLER) {
          let sampler = processor.samplers.get(resourceId);
          if (!sampler && resourceId === 0 && typeof processor.device.createSampler === 'function') {
            sampler = processor.getOrCreateDefaultSampler('filtering');
            if (sampler) {
              processor._fallbackSamplerBindingsSynthesized += 1;
            }
          }
          if (!sampler) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown sampler ${resourceId}`
            );
            return;
          }
          hasSampler = true;
          depKeys.push(`smp:${resourceId}`);
          entries.push({ binding, resource: sampler });
        } else {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: binding ${binding} invalid resourceType ${resourceType}`
          );
          return;
        }
      }

      let finalEntries = entries;
      if (
        layoutGroupForSynth &&
        processor.device &&
        typeof processor.device.createSampler === 'function'
      ) {
        const synth = processor.synthesizeFallbackSamplerEntries(layoutGroupForSynth, finalEntries);
        if (synth && synth.synthesizedCount > 0 && Array.isArray(synth.entries)) {
          finalEntries = synth.entries;
          hasSampler = true;
        }
      }

      processor._bindGroupMeta.set(id, {
        id,
        pipelineId,
        groupIndex,
        hasCbv,
        hasTexture,
        hasSampler,
        entries: finalEntries,
      });
      this._trackBindGroupMetaRefs(processor, id, depKeys);
      processor._invalidateSpecializedBindGroupsFor(id);

      if (!layout) {
        return;
      }

      const bgKind = computePipeline && !renderPipeline ? 'compute' : 'render';
      const reuseCache = processor._bindGroupReuseCache || null;
      const sigKey = reuseCache ? this.computeBindGroupReuseKey(processor, layout, finalEntries) : null;
      if (sigKey !== null && reuseCache) {
        const cached = reuseCache.get(sigKey);
        if (cached && processor._isBindGroupCacheEntryLive(cached, layout, finalEntries)) {
          processor._bindGroupReuseHits += 1;
          // Refresh O(1) LRU recency on hit so hot 3D frame bind groups stay resident.
          if (reuseCache.size > 1) {
            reuseCache.delete(sigKey);
            reuseCache.set(sigKey, cached);
          }
          // Track this bind group ID as also referencing the cached entry so DestroyResource(id) invalidates it.
          const bgDep = `bg:${id}`;
          const alreadyTracked = cached.depKeySet
            ? cached.depKeySet.has(bgDep)
            : cached.depKeys.includes(bgDep);
          if (!alreadyTracked) {
            cached.depKeys.push(bgDep);
            if (cached.depKeySet) {
              cached.depKeySet.add(bgDep);
            }
            let set = processor._bindGroupDeps.get(bgDep);
            if (!set) {
              set = new Set();
              processor._bindGroupDeps.set(bgDep, set);
            }
            set.add(sigKey);
          }
          processor.bindGroups.set(id, cached.bindGroup);
          processor._bindGroupKinds.set(id, bgKind);
          if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
            processor.resourceRegistry.register('bindGroup', id, cached.bindGroup, {
              byteSize: 0,
              label: `bindGroup:${id}`,
            });
          }
          if (typeof processor._onBindGroupCreated === 'function') {
            processor._onBindGroupCreated(id, pipelineId || 0);
          }
          return;
        }
      }

      const prevBindGroup = processor.bindGroups.get(id) || null;
      if (prevBindGroup && processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        processor._invalidateBindGroupReuseFor(`bg:${id}`, prevBindGroup);
      }

      let bindGroup;
      try {
        bindGroup = processor.device.createBindGroup({
          layout,
          entries: finalEntries,
        });
      } catch (err) {
        processor._recordOpValidationError('CreateBindGroup', err);
        return;
      }
      processor.bindGroups.set(id, bindGroup);
      processor._bindGroupKinds.set(id, bgKind);
      if (sigKey !== null && bindGroup && reuseCache) {
        const sigInfo = processor._buildBindGroupReuseSignature(layout, finalEntries);
        if (sigInfo) {
          for (let i = 0; i < sigInfo.objIds.length; i += 1) {
            depKeys.push(`obj:${sigInfo.objIds[i]}`);
          }
          processor._storeBindGroupReuseEntry(
            sigInfo.sigKey,
            bindGroup,
            layout,
            sigInfo.entriesSnapshot,
            depKeys
          );
        }
      }
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('bindGroup', id, bindGroup, {
          byteSize: 0,
          label: `bindGroup:${id}`,
        });
      }
      if (typeof processor._onBindGroupCreated === 'function') {
        processor._onBindGroupCreated(id, pipelineId || 0);
      }
    };
  }

  const api = {
    installWgpuResourcePipelineBindGroupOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourcePipelineBindGroupOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
