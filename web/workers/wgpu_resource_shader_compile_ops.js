'use strict';

// Shader module compilation, interstage WGSL retention, ranged shader resolve,
// and pending ranged pipeline replay extracted from web/workers/wgpu_resource_ops.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceShaderCompileOps) and Node.js CommonJS (module.exports).

(function (root) {
  function installWgpuResourceShaderCompileOps(TargetProto, deps) {
    const {
      MAX_CACHED_BUILTIN_SHADER_MODULES,
      OPCODES,
      SHADER_STAGE,
    } = deps;

    TargetProto._getMaxWgslCompileBytesForStage = function _getMaxWgslCompileBytesForStage(processor, stage) {
      const isGraphicsStage = stage === SHADER_STAGE.VERTEX || stage === SHADER_STAGE.FRAGMENT;
      if (
        isGraphicsStage &&
        typeof processor._maxGraphicsWgslCompileBytes === 'number' &&
        processor._maxGraphicsWgslCompileBytes >= 0
      ) {
        return processor._maxGraphicsWgslCompileBytes;
      }
      return processor._maxWgslCompileBytes;
    };

    TargetProto.compileShaderModuleEntry = function compileShaderModuleEntry(processor, id, entry, allowDirectThrowOnEmpty) {
      if (!processor.device) {
        return null;
      }
      if (entry.oversizedRejected === true) {
        return null;
      }
      const stageName = this._stageCodeToName(entry.stage) || 'vertex';
      const recordCompileFailure = () => {
        if (
          !processor.shaderFallbackRouter ||
          typeof processor.shaderFallbackRouter.recordMissingShader !== 'function'
        ) {
          return;
        }
        const failHash = entry.requestedHash || entry.hashHex;
        if (!failHash) {
          return;
        }
        try {
          processor.shaderFallbackRouter.recordMissingShader(
            failHash,
            stageName,
            'compile_failed'
          );
        } catch (_) {
          // Never allow telemetry tracking errors to interrupt shader compilation.
        }
      };

      const maxBytes = this._getMaxWgslCompileBytesForStage(processor, entry.stage);
      const rawCodeLen = typeof entry.code === 'string' ? entry.code.length : 0;
      let code =
        maxBytes > 0 && rawCodeLen > maxBytes
          ? entry.code
          : this._applyRtBvhPreludeIfNeeded(entry.code);
      let codeBytes = typeof code === 'string' ? code.length : 0;

      // Wave-4 (#663, #1077, #2419): Hard WGSL single-shader byte-size cap (default 4 MiB).
      // Permits real un-collapsed 3D compute/graphics shaders (500 KiB - 3 MiB) while still
      // blocking pathologically oversized/corrupt payloads before device.createShaderModule().
      if (maxBytes > 0 && codeBytes > maxBytes) {
        processor._oversizedWgslFallbacks += 1;
        const failHash = entry.requestedHash || entry.hashHex;
        if (failHash) {
          processor._recordOversizedShaderHash(failHash);
        }
        recordCompileFailure();
        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.resolve === 'function' &&
          entry.source !== 'builtin'
        ) {
          const hintProfile = entry.fallbackProfile || processor._defaultFallbackProfile;
          const lookupKey = failHash || this._fnv1a64Hex(`oversized:${stageName}:${id}`);
          const fb = this._callFallbackRouterResolve(
            processor.shaderFallbackRouter,
            lookupKey,
            stageName,
            hintProfile
          );
          if (
            fb &&
            typeof fb.wgsl === 'string' &&
            fb.wgsl.length > 0 &&
            fb.wgsl.length <= maxBytes &&
            fb.source !== 'pack'
          ) {
            const fbCode = this._applyRtBvhPreludeIfNeeded(fb.wgsl);
            if (typeof fbCode === 'string' && fbCode.length > 0 && fbCode.length <= maxBytes) {
              entry.code = fb.wgsl;
              entry.codeLen = fb.wgsl.length;
              entry.isInlineCode = false;
              entry.source = fb.source || 'builtin';
              entry.entryPoint = fb.entryPoint || this._extractWgslEntryPoint(fb.wgsl, entry.stage);
              entry.fallbackProfile = this._normalizeFallbackProfileName(fb.profile || hintProfile);
              entry.oversizedFallback = true;
              processor._recordFallbackProfileUsage(entry.fallbackProfile);
              code = fbCode;
              codeBytes = fbCode.length;
            } else {
              entry.oversizedRejected = true;
              return null;
            }
          } else {
            entry.oversizedRejected = true;
            return null;
          }
        } else {
          entry.oversizedRejected = true;
          return null;
        }
      }

      let module = null;
      let compilationInfoPromise = null;
      const canReuseBuiltinModule =
        entry.source === 'builtin' &&
        !allowDirectThrowOnEmpty &&
        typeof code === 'string' &&
        code.length > 0;
      const builtinCacheKey = canReuseBuiltinModule ? `${entry.stage}:${code}` : null;
      const cachedBuiltin =
        builtinCacheKey !== null ? processor._cachedBuiltinShaderModules.get(builtinCacheKey) || null : null;

      if (typeof code === 'string') {
        const hdr = code.length > 2048 ? code.slice(0, 2048) : code;
        const sgPos = hdr.indexOf('enable subgroups;');
        if (sgPos >= 0 && hdr.indexOf('subgroup_uniformity') < 0) {
          const sgIdx = sgPos + 'enable subgroups;'.length;
          code = code.slice(0, sgIdx) + '\ndiagnostic(off, subgroup_uniformity);' + code.slice(sgIdx);
        }
      }
      if (cachedBuiltin && cachedBuiltin.module) {
        module = cachedBuiltin.module;
        compilationInfoPromise = cachedBuiltin.compilationInfoPromise || null;
      } else {
        const shaderStallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
        const shaderStallHash = entry.requestedHash || entry.hashHex || null;
        if (allowDirectThrowOnEmpty && !entry.oversizedFallback) {
          module = processor.device.createShaderModule({ code });
        } else {
          try {
            module = processor.device.createShaderModule({ code });
          } catch (err) {
            if (processor._gpuStallWarnMs > 0) {
              processor._maybeWarnGpuStall('createShaderModule', shaderStallStartMs, shaderStallHash);
            }
            recordCompileFailure();
            if (!entry.oversizedFallback) {
              processor._recordOpValidationError('CreateShaderModule', err);
            }
            return null;
          }
        }
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall('createShaderModule', shaderStallStartMs, shaderStallHash);
        }
        // #2419: pipeline compile stalls name the shaders (pack hash + WGSL size) they waited on.
        if (module && typeof module === 'object') {
          try {
            Object.defineProperty(module, '__pg6Shader', {
              value: { hash: shaderStallHash, bytes: codeBytes },
              configurable: true,
            });
          } catch (_) {
            // Non-extensible module objects (test doubles): stall logs show '?'.
          }
        }
        const isPrevalidatedShader =
          entry.source === 'pack' || entry.source === 'builtin' || entry.source === 'fallback';
        const isMegaPackShader =
          entry.source === 'pack' && this._shouldAwaitMegaPackCompilationInfo(processor, codeBytes);
        const shouldInspectCompilationInfo =
          !isPrevalidatedShader ||
          isMegaPackShader ||
          processor._awaitPackShaderCompilationInfo === true ||
          processor._inspectPackShaderCompilationInfo === true ||
          this._awaitPackShaderCompilationInfo === true ||
          this._inspectPackShaderCompilationInfo === true;
        if (shouldInspectCompilationInfo && module && typeof module.getCompilationInfo === 'function') {
          try {
            compilationInfoPromise = Promise.resolve(module.getCompilationInfo()).then(
              (info) => {
                if (processor._gpuStallWarnMs > 0) {
                  const infoMs = processor._getNowMs() - shaderStallStartMs;
                  if (infoMs > processor._gpuStallWarnMs) {
                    processor._logDiagnostic(
                      'warn',
                      `[wgpu_worker] GPU stall: op=shaderCompilationInfo durationMs=${Math.round(infoMs)} id=${id} stage=${stageName} shader=${shaderStallHash || 'inline'} bytes=${codeBytes} frame=${processor.frameCount}`
                    );
                  }
                }
                if (processor._destroyed || !info || !Array.isArray(info.messages)) {
                  return;
                }
                let hadError = false;
                for (let i = 0; i < info.messages.length; i += 1) {
                  const m = info.messages[i];
                  if (m && m.type === 'error') {
                    hadError = true;
                    const loc =
                      typeof m.lineNum === 'number' && m.lineNum > 0 ? ` (line ${m.lineNum})` : '';
                    processor._recordOpValidationError(
                      'CreateShaderModule',
                      `shader ${id}${loc}: ${m.message || 'WGSL compilation error'}`
                    );
                  }
                }
                if (hadError) {
                  recordCompileFailure();
                }
              },
              () => {}
            );
          } catch (_) {
            compilationInfoPromise = null;
            // Non-fatal: ignore compilation info inspection errors on mock devices.
          }
        }
        if (builtinCacheKey !== null && module) {
          if (
            !processor._cachedBuiltinShaderModules.has(builtinCacheKey) &&
            processor._cachedBuiltinShaderModules.size >= MAX_CACHED_BUILTIN_SHADER_MODULES
          ) {
            const oldestKey = processor._cachedBuiltinShaderModules.keys().next().value;
            if (oldestKey !== undefined) {
              processor._cachedBuiltinShaderModules.delete(oldestKey);
            }
          }
          processor._cachedBuiltinShaderModules.set(builtinCacheKey, {
            module,
            compilationInfoPromise,
          });
        }
      }
      entry.module = module;
      entry._compilationInfoPromise = compilationInfoPromise;
      processor._materializedShaderCount += 1;
      if (typeof processor._noteShaderModuleLive === 'function') {
        processor._noteShaderModuleLive(id, entry);
      }
      processor._registerShaderModuleWithPipelineCache(id, entry, code);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        const byteSize =
          entry.isInlineCode && code === entry.code
            ? Math.max(0, Math.trunc(entry.codeLen || 0))
            : codeBytes;
        processor.resourceRegistry.register('shaderModule', id, module, {
          byteSize,
          label: `shaderModule:${id}`,
        });
      }
      // Retain graphics VS & FS WGSL before >4 KiB metadata compaction so CreateRenderPipeline2 can
      // run VS->PS inter-stage compatibility patching and fragment output location inspection even
      // in ranged shader-pack mode (strictly LRU-bounded for #1077 memory hygiene).
      if (
        (entry.stage === SHADER_STAGE.VERTEX || entry.stage === SHADER_STAGE.FRAGMENT) &&
        typeof code === 'string' &&
        code.length > 0
      ) {
        this._retainGraphicsInterstageCode(processor, id, entry, code);
      }
      // Capture full static reachable @group(0..3) bindings + exact struct/array minBindingSize
      // BEFORE >2 KiB metadata compaction strips struct definitions and function bodies (#2419, #663).
      let packMetaStub;
      if (
        entry.source !== 'builtin' &&
        typeof code === 'string' &&
        code.length > 0 &&
        code.trim() !== '@group(0) // compacted'
      ) {
        let bgCodec =
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupPacketCodec) ||
          this._cachedBindGroupPacketCodec ||
          null;
        if (!bgCodec && typeof require === 'function') {
          try {
            bgCodec = require('./bind_group_packet_codec.js');
            this._cachedBindGroupPacketCodec = bgCodec;
          } catch (_) {
            bgCodec = null;
          }
        }
        if (bgCodec && typeof bgCodec.parseWgslStaticReachableBindings === 'function') {
          const stageName = this._stageCodeToName(entry.stage);
          // #2419: precomputed pack metadata (<pack>.wgslmeta.json, wgsl_pack_meta.js) skips the parse.
          const packMeta = processor._wgslPackMeta
            ? processor._wgslPackMetaMode === 'verify'
              ? processor._wgslPackMetaApi.resolveForEntry(
                  processor,
                  entry,
                  stageName,
                  () => bgCodec.parseWgslStaticReachableBindings(code, stageName || null, entry.entryPoint || null),
                  () => this._compactWgslForMetadata(entry.code)
                )
              : processor._wgslPackMetaApi.resolveForEntry(processor, entry, stageName)
            : null;
          if (packMeta) {
            entry._parsedWgslBindings = packMeta.parsed;
            if (packMeta.stub !== null) packMetaStub = packMeta.stub;
          } else {
            try {
              entry._parsedWgslBindings = bgCodec.parseWgslStaticReachableBindings(
                code,
                stageName || null,
                entry.entryPoint || null
              );
            } catch (_) {
              // Non-fatal: downstream can fall back to reflection/code parsing.
            }
          }
        }
      }
      // #1077: Release full WGSL text after GPUShaderModule compilation, retaining only a compact
      // metadata stub (@group(0..3) bindings + stage entry points) for downstream pipeline creation.
      if (
        entry.source !== 'builtin' &&
        typeof entry.code === 'string' &&
        entry.code.length > this._compactWgslThresholdChars
      ) {
        if (packMetaStub !== undefined) {
          entry.code = packMetaStub;
          if (processor._wgslPackMetaStats) processor._wgslPackMetaStats.stubHits += 1;
        } else {
          entry.code = this._compactWgslForMetadata(entry.code);
        }
        entry._wasCompacted = true;
      }
      return entry;
    };

    TargetProto._retainGraphicsInterstageCode = function _retainGraphicsInterstageCode(processor, id, entry, code) {
      if (!entry || typeof code !== 'string' || code.length === 0) return;
      if (entry.stage === SHADER_STAGE.FRAGMENT) {
        const pipeCodec =
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelinePacketCodec) || null;
        if (pipeCodec && typeof pipeCodec.parseWgslFragmentOutputLocations === 'function') {
          const parsedOuts = pipeCodec.parseWgslFragmentOutputLocations(code, entry.entryPoint || null);
          if (parsedOuts instanceof Set) {
            entry._fragmentOutputLocations = parsedOuts;
          }
        }
        // #1077 / #2085: fragment stages that declare FSSM `ps_inputs` inter-stage reflection keep
        // their full WGSL outside the LRU so CreateRenderPipeline2 can always apply the
        // SPI_PS_INPUT_CNTL `@location` remap after post-compile metadata compaction.
        if (processor.reflectionRegistry) {
          const refl =
            typeof processor._resolveShaderReflection === 'function'
              ? processor._resolveShaderReflection(id, entry, 'fragment')
              : null;
          const psInputs =
            refl &&
            (Array.isArray(refl.psInputs)
              ? refl.psInputs
              : Array.isArray(refl.ps_inputs)
                ? refl.ps_inputs
                : null);
          if (psInputs && psInputs.length > 0) {
            this._releaseGraphicsInterstageCode(processor, id);
            entry._interstageCode = code;
            return;
          }
        }
      }
      // Small shaders are not compacted by _compactWgslForMetadata, so entry.code already holds the
      // full text; still expose _interstageCode only when compaction will strip entry.code or when
      // code differs from entry.code (e.g. RT BVH prelude), bounded by a 24 MiB / 1024-entry LRU.
      const willCompact =
        entry.source !== 'builtin' &&
        typeof entry.code === 'string' &&
        entry.code.length > this._compactWgslThresholdChars;
      if (!willCompact && entry.code === code) {
        entry._interstageCode = code;
        return;
      }
      const MAX_INTERSTAGE_CODE_BYTES = 24 * 1024 * 1024;
      const MAX_INTERSTAGE_CODE_ENTRIES = 1024;
      const byteLen = code.length;
      if (byteLen > MAX_INTERSTAGE_CODE_BYTES) return;
      if (!processor._interstageCodeLru) {
        processor._interstageCodeLru = new Map();
        processor._interstageCodeBytes = 0;
      }
      const lru = processor._interstageCodeLru;
      const prev = lru.get(id);
      if (prev) {
        lru.delete(id);
        processor._interstageCodeBytes = Math.max(0, (processor._interstageCodeBytes || 0) - prev.bytes);
      }
      while (
        lru.size > 0 &&
        (lru.size >= MAX_INTERSTAGE_CODE_ENTRIES ||
          (processor._interstageCodeBytes || 0) + byteLen > MAX_INTERSTAGE_CODE_BYTES)
      ) {
        const oldestId = lru.keys().next().value;
        if (oldestId === undefined) break;
        const oldest = lru.get(oldestId);
        lru.delete(oldestId);
        if (oldest) {
          processor._interstageCodeBytes = Math.max(
            0,
            (processor._interstageCodeBytes || 0) - oldest.bytes
          );
          if (oldest.entry && oldest.entry._interstageCode) {
            oldest.entry._interstageCode = null;
          }
        }
      }
      entry._interstageCode = code;
      lru.set(id, { entry, bytes: byteLen });
      processor._interstageCodeBytes = (processor._interstageCodeBytes || 0) + byteLen;
    };

    TargetProto._releaseGraphicsInterstageCode = function _releaseGraphicsInterstageCode(processor, id) {
      if (!processor || !processor._interstageCodeLru) return;
      const prev = processor._interstageCodeLru.get(id);
      if (!prev) return;
      processor._interstageCodeLru.delete(id);
      processor._interstageCodeBytes = Math.max(0, (processor._interstageCodeBytes || 0) - prev.bytes);
      if (prev.entry) {
        prev.entry._interstageCode = null;
      }
    };

    TargetProto.triggerLazyRangedShaderResolve = function triggerLazyRangedShaderResolve(processor, id, entry) {
      if (!entry || !entry.lazyRanged) {
        return null;
      }
      const lazy = entry.lazyRanged;
      entry.lazyRanged = null;
      processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
      if (processor._shaderModuleGenerations.get(id) !== lazy.shaderGen) {
        return null;
      }
      return processor._scheduleRangedShaderResolve(
        id,
        lazy.stage,
        lazy.lookupHashHex,
        lazy.shaderGen,
        lazy.packCache,
        lazy.lookupKey
      );
    };

    /**
     * W106: return the shader module entry for `id`, materializing the underlying GPUShaderModule
     * on first pipeline reference when `lazyShaderCompile` is enabled.
     */
    TargetProto.ensureShaderModule = function ensureShaderModule(processor, id) {
      const entry = processor.shaderModules.get(id);
      if (!entry) {
        return null;
      }
      if (entry.module) {
        if (typeof processor._noteShaderModuleLive === 'function') {
          processor._noteShaderModuleLive(id, entry);
        }
        return entry;
      }
      if (entry.oversizedRejected) {
        return null;
      }
      if (entry._evictedByLru === true && typeof processor._rematerializeEvictedShaderEntry === 'function') {
        return processor._rematerializeEvictedShaderEntry(id, entry);
      }
      if (entry.lazyRanged) {
        processor._triggerLazyRangedShaderResolve(id, entry);
        return null;
      }
      if (entry.pendingRanged) {
        return null;
      }
      return processor._compileShaderModuleEntry(id, entry, false);
    };

    /**
     * W136: await settlement of all currently in-flight ranged shader fetches and queued compiles.
     */
    TargetProto.flushPendingRangedShaders = async function flushPendingRangedShaders(processor) {
      while (processor._inFlightRangedShaders.size > 0) {
        const pending = Array.from(processor._inFlightRangedShaders.values(), (r) => r.promise).filter(Boolean);
        if (pending.length === 0) {
          break;
        }
        await Promise.allSettled(pending);
      }
    };

    TargetProto.isRangedShaderPending = function isRangedShaderPending(processor, shaderId) {
      if (!shaderId) {
        return false;
      }
      if (processor._inFlightRangedShaders.has(shaderId)) {
        return true;
      }
      const entry = processor.shaderModules.get(shaderId);
      return Boolean(entry && entry.pendingRanged === true);
    };

    TargetProto.copyPacketPayload = function copyPacketPayload(view, payloadOffset, payloadBytes) {
      const raw = new Uint8Array(view.buffer, view.byteOffset + payloadOffset, payloadBytes);
      return raw.slice();
    };

    TargetProto.registerPendingRangedPipeline = function registerPendingRangedPipeline(processor, id, kind, opcode, shaderIds, view, payloadOffset, payloadBytes) {
      const uniqueShaderIds = [];
      let anyPending = false;
      let deferredOnly = false;
      if (shaderIds.length >= 2) {
        let firstLazy = null;
        let secondLazy = null;
        for (let i = 0; i < shaderIds.length; i += 1) {
          const sid = shaderIds[i];
          if (!sid) continue;
          const entry = processor.shaderModules.get(sid);
          const lazy = entry && entry.lazyRanged;
          if (!lazy || !lazy.packCache || lazy.lookupKey === undefined) continue;
          if (processor._shaderModuleGenerations && processor._shaderModuleGenerations.get(sid) !== lazy.shaderGen) continue;
          if (firstLazy === null) {
            firstLazy = lazy;
          } else if (lazy.packCache === firstLazy.packCache && lazy.lookupKey !== firstLazy.lookupKey) {
            secondLazy = lazy;
            break;
          }
        }
        if (
          firstLazy !== null &&
          secondLazy !== null &&
          typeof firstLazy.packCache.prefetchHashes === 'function'
        ) {
          const entriesMap = firstLazy.packCache._shaderEntries;
          const recA = entriesMap && typeof entriesMap.get === 'function' ? entriesMap.get(firstLazy.lookupKey) : null;
          const recB = entriesMap && typeof entriesMap.get === 'function' ? entriesMap.get(secondLazy.lookupKey) : null;
          if (!recA || !recB || recA.pack === recB.pack) {
            const pf = firstLazy.packCache.prefetchHashes([firstLazy.lookupKey, secondLazy.lookupKey]);
            if (pf && typeof pf.catch === 'function') {
              pf.catch(() => {});
            }
          }
        }
      }
      for (let i = 0; i < shaderIds.length; i += 1) {
        const sid = shaderIds[i];
        if (!sid) {
          continue;
        }
        if (!uniqueShaderIds.includes(sid)) {
          uniqueShaderIds.push(sid);
        }
        const entry = processor.shaderModules.get(sid);
        if (entry && entry.lazyRanged) {
          processor._triggerLazyRangedShaderResolve(sid, entry);
        }
        const sidPending = processor._isRangedShaderPending(sid);
        if (sidPending) {
          anyPending = true;
        }
        if (
          (entry && entry.pendingRanged === true) ||
          (sidPending && (!entry || entry.rangedFailed === true || (!entry.module && !entry.code)))
        ) {
          deferredOnly = true;
        }
      }
      if (!anyPending) {
        processor._pendingRangedPipelines.delete(id);
        return { pending: false, deferredOnly: false };
      }
      if (
        !processor._pendingRangedPipelines.has(id) &&
        processor._pendingRangedPipelines.size >= processor._maxPendingRangedPipelines
      ) {
        const oldestId = processor._pendingRangedPipelines.keys().next().value;
        if (oldestId !== undefined) {
          processor._pendingRangedPipelines.delete(oldestId);
        }
      }
      const prevPending = processor._pendingRangedPipelines.get(id);
      processor._pendingRangedPipelines.set(id, {
        id,
        kind,
        opcode,
        shaderIds: uniqueShaderIds,
        payload: processor._copyPacketPayload(view, payloadOffset, payloadBytes),
        deviceGeneration: processor._deviceGeneration,
        deferredOnly,
        hadReadyShader: false,
        promotedDemand: Boolean(prevPending && prevPending.promotedDemand === true),
        demandHits:
          prevPending && typeof prevPending.demandHits === 'number' && prevPending.demandHits > 0
            ? prevPending.demandHits
            : 0,
        pendingSinceMs:
          prevPending && typeof prevPending.pendingSinceMs === 'number'
            ? prevPending.pendingSinceMs
            : typeof processor._getNowMs === 'function'
              ? processor._getNowMs()
              : Date.now(),
      });
      return { pending: true, deferredOnly };
    };

    TargetProto.onRangedShaderSettled = function onRangedShaderSettled(processor, shaderId, succeeded) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
        return;
      }
      if (processor._pendingRangedPipelines.size === 0) {
        return;
      }
      const readyToBuild = [];
      for (const [pipeId, rec] of processor._pendingRangedPipelines.entries()) {
        if (!rec || rec.deviceGeneration !== processor._deviceGeneration) {
          processor._pendingRangedPipelines.delete(pipeId);
          continue;
        }
        if (!rec.shaderIds.includes(shaderId)) {
          continue;
        }
        if (succeeded) {
          rec.hadReadyShader = true;
        }
        let stillPending = false;
        for (let i = 0; i < rec.shaderIds.length; i += 1) {
          if (processor._isRangedShaderPending(rec.shaderIds[i])) {
            stillPending = true;
            break;
          }
        }
        if (!stillPending) {
          processor._pendingRangedPipelines.delete(pipeId);
          if (rec.hadReadyShader) {
            readyToBuild.push(rec);
          }
        }
      }

      const batchLru = readyToBuild.length > 1 ? processor._shaderModuleLru || null : null;
      let batchPinnedIds = null;
      if (batchLru && typeof batchLru.pin === 'function' && typeof batchLru.unpin === 'function') {
        batchPinnedIds = [];
        for (let i = 0; i < readyToBuild.length; i += 1) {
          const sids = readyToBuild[i].shaderIds;
          for (let j = 0; j < sids.length; j += 1) {
            const sid = sids[j];
            if (sid && batchLru.has(sid)) {
              batchLru.pin(sid);
              batchPinnedIds.push(sid);
            }
          }
        }
      }
      try {
        for (let i = 0; i < readyToBuild.length; i += 1) {
          const rec = readyToBuild[i];
          if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
            break;
          }
          if (rec.deviceGeneration !== processor._deviceGeneration) {
            continue;
          }
          let allShadersReady = true;
          for (let j = 0; j < rec.shaderIds.length; j += 1) {
            const entry = processor.shaderModules.get(rec.shaderIds[j]);
            if (!entry || entry.pendingRanged || entry.rangedFailed || entry.oversizedRejected) {
              allShadersReady = false;
              break;
            }
          }
          if (!allShadersReady) {
            // #2419: building an earlier pipeline of this batch can LRU-evict a shader this one
            // needs; eviction re-arms it as lazy/pending ranged. Re-queue instead of dropping the
            // pipeline (it would never be rebuilt: draws then hit "render pipeline N not found").
            let requeue = false;
            for (let j = 0; j < rec.shaderIds.length; j += 1) {
              const sid = rec.shaderIds[j];
              const entry = processor.shaderModules.get(sid);
              if (entry && entry.lazyRanged) {
                processor._triggerLazyRangedShaderResolve(sid, entry);
              }
              if (processor._isRangedShaderPending(sid)) {
                requeue = true;
              }
            }
            if (requeue) {
              processor._pendingRangedPipelines.set(rec.id, rec);
            }
            continue;
          }
          const view = new DataView(rec.payload.buffer, rec.payload.byteOffset, rec.payload.byteLength);
          if (rec.opcode === OPCODES.CREATE_RENDER_PIPELINE) {
            processor._handleCreateRenderPipeline(view, 0);
          } else if (rec.opcode === OPCODES.CREATE_COMPUTE_PIPELINE) {
            processor._handleCreateComputePipeline(view, 0);
          } else if (
            rec.opcode === OPCODES.CREATE_RENDER_PIPELINE2 ||
            rec.opcode === OPCODES.CREATE_COMPUTE_PIPELINE2
          ) {
            processor._dispatchExtensionPacket(rec.opcode, view, 0, rec.payload.byteLength);
          }
          if (rec.promotedDemand === true && processor.asyncPipelineCache) {
            const targetKind =
              rec.kind === 'compute' || rec.kind === 'compute2' ? 'compute' : 'render';
            if (typeof processor.asyncPipelineCache.promoteOnDraw === 'function') {
              processor.asyncPipelineCache.promoteOnDraw(rec.id, targetKind);
            } else if (typeof processor.asyncPipelineCache.promote === 'function') {
              processor.asyncPipelineCache.promote(rec.id, 'critical', targetKind);
            }
          }
        }
      } finally {
        if (batchPinnedIds !== null) {
          for (let i = 0; i < batchPinnedIds.length; i += 1) {
            batchLru.unpin(batchPinnedIds[i]);
          }
        }
      }
    };

    TargetProto.invalidatePipelinesReferencingShader = function invalidatePipelinesReferencingShader(processor, shaderId) {
      for (const [pipeId, pipeMeta] of processor._pipelineMeta.entries()) {
        if (pipeMeta && (pipeMeta.vsShaderId === shaderId || pipeMeta.fsShaderId === shaderId)) {
          processor._invalidateSpecializedPipelinesFor(pipeId);
        }
      }
    };

    // #2419: every 10 s while ranged shaders resolve, log the fetch-path counters
    // (wgpk_fetch_stats.js) next to the pack semaphore and the worker's ranged queues.
    const logRangedFetchStats = (processor) => {
      const statsMod = root && root.PlayGta6WgpkFetchStats;
      if (!statsMod || typeof processor._logDiagnostic !== 'function') return;
      const nowMs = statsMod.nowMs();
      if (nowMs - (processor._rangedFetchStatsLogMs || 0) < 10000) return;
      processor._rangedFetchStatsLogMs = nowMs;
      let inFlight = 0;
      let waiters = 0;
      let active = 0;
      let limit = 0;
      let dedup = 0;
      const packs = processor.wgslPackCache && processor.wgslPackCache._packs;
      if (packs && typeof packs.values === 'function') {
        for (const pack of packs.values()) {
          if (!pack || pack.mode !== 'ranged') continue;
          inFlight += pack._inFlightFetches ? pack._inFlightFetches.size : 0;
          waiters += pack._rangeFetchWaiters ? pack._rangeFetchWaiters.length : 0;
          active += pack._activeRangeFetches || 0;
          limit = Math.max(limit, pack._maxConcurrentRangeFetches || 0);
          dedup += pack._inFlightCoalesced || 0;
        }
      }
      processor._logDiagnostic(
        'info',
        `[ranged_fetch] ${statsMod.formatFetchStatsLine(statsMod.summarizeFetchStats(statsMod.getSharedFetchStats()))} ` +
          `inFlight=${inFlight} active=${active} limit=${limit} waiters=${waiters} dedup=${dedup} ` +
          `rangedShaders=${processor._inFlightRangedShaders.size} pendingPipes=${processor._pendingRangedPipelines ? processor._pendingRangedPipelines.size : 0} ` +
          `compileQueue=${(processor._rangedShaderCompileQueue || []).length} lazy=${processor._liveDeferredRangedShaderCount} ` +
          `frame=${processor.frameCount}`
      );
      try {
        logRangedStuckPipelines(processor, typeof processor._getNowMs === 'function' ? processor._getNowMs() : Date.now());
        const stage = attachPipelineStageStats(processor);
        if (stage) stage.maybeLog(processor, (line) => processor._logDiagnostic('info', line), 0);
      } catch (_) {
        // Diagnostics must never interrupt shader resolution.
      }
    };

    // #2419: per-stage compile latency (async_pipeline_stage_stats.js), attached on first use and
    // also logged from the cache's own job start/end so it keeps reporting after fetches stop.
    const attachPipelineStageStats = (processor) => {
      const cache = processor.asyncPipelineCache;
      if (!cache || typeof cache !== 'object') return null;
      if (cache._stageStats) return cache._stageStats;
      let mod = root && root.PlayGta6AsyncPipelineStageStats;
      if (!mod && typeof importScripts === 'function') {
        try { importScripts('./async_pipeline_stage_stats.js'); mod = root.PlayGta6AsyncPipelineStageStats; } catch (_) {}
      }
      if (!mod && typeof require === 'function') {
        try { mod = require('./async_pipeline_stage_stats.js'); } catch (_) {}
      }
      if (!mod || typeof mod.attach !== 'function') return null;
      return mod.attach(cache, {
        log: typeof processor._logDiagnostic === 'function' ? (line) => processor._logDiagnostic('info', line) : null,
        processor,
      });
    };
    TargetProto.attachPipelineStageStats = function attachPipelineStageStatsProto(processor) {
      return attachPipelineStageStats(processor);
    };

    // #2419: pipelines waiting > 60 s on ranged shaders, grouped by the state of each stage
    // (fetch in flight / fetched and queued for compile / module state), plus the pump flags.
    const logRangedStuckPipelines = (processor, nowMs) => {
      const pending = processor._pendingRangedPipelines;
      if (!pending || pending.size === 0) return;
      const queued = new Map();
      const q = processor._rangedShaderCompileQueue || [];
      for (let i = 0; i < q.length; i += 1) {
        if (q[i] && q[i].shaderId !== undefined) queued.set(q[i].shaderId, q[i]);
      }
      const megaBytes = 256 * 1024;
      const groups = new Map();
      const samples = [];
      let stuck = 0;
      for (const rec of pending.values()) {
        const since = rec && typeof rec.pendingSinceMs === 'number' ? rec.pendingSinceMs : nowMs;
        if (!rec || nowMs - since < 60000) continue;
        stuck += 1;
        const parts = [];
        for (let i = 0; i < rec.shaderIds.length; i += 1) {
          const sid = rec.shaderIds[i];
          const fl = processor._inFlightRangedShaders.get(sid);
          const job = queued.get(sid);
          const entry = processor.shaderModules.get(sid);
          let s = fl ? (fl.fetchedAtMs > 0 ? 'fetched' : 'fetching') : 'noFetch';
          if (job) s += job.byteLength >= megaBytes ? '+qMega' : job.isGraphics === false ? '+qCompute' : '+qGfx';
          if (fl && !job && fl.fetchedAtMs > 0) s += '+notQueued';
          s += entry ? (entry.module ? '+mod' : entry.lazyRanged ? '+lazy' : entry.pendingRanged ? '+pend' : '+noMod') : '+noEntry';
          if (fl && processor._shaderModuleGenerations.get(sid) !== fl.gen) s += '+staleGen';
          parts.push(s);
        }
        const key = `${rec.kind}:${parts.join('|')}`;
        groups.set(key, (groups.get(key) || 0) + 1);
        if (samples.length < 3) {
          const ages = rec.shaderIds.map((sid) => {
            const job = queued.get(sid);
            const fl = processor._inFlightRangedShaders.get(sid);
            return `${fl ? fl.hashHex : '?'}:${job ? Math.round((nowMs - job.enqueuedMs) / 1000) + 's/' + job.byteLength + 'B' : '-'}`;
          });
          samples.push(`${rec.id}@${Math.round((nowMs - since) / 1000)}s[${ages.join(',')}]`);
        }
      }
      if (stuck === 0) return;
      const apc = processor.asyncPipelineCache;
      const top = Array.from(groups.entries()).sort((a, b) => b[1] - a[1]).slice(0, 6);
      processor._logDiagnostic(
        'info',
        `[ranged_stuck] pipes>60s=${stuck} groups=${top.map(([k, n]) => `${n}x${k}`).join(' ; ')} ` +
          `pump{yielding=${processor._rangedShaderCompileYielding === true} megaInFlight=${processor._rangedShaderMegaInFlight === true} ` +
          `active=${processor._activeRangedShaderCompiles} timer=${processor._rangedShaderCompilePumpTimer !== null} ` +
          `pipeYieldMs=${processor._rangedShaderPipelineYieldStartMs ? Math.round(nowMs - processor._rangedShaderPipelineYieldStartMs) : 0} ` +
          `waitIdle=${processor._rangedShaderWaitingForPipelineIdle === true} atCap=${typeof processor._isAsyncPipelineCacheAtCapacity === 'function' && processor._isAsyncPipelineCacheAtCapacity()} ` +
          `pipeCache=${apc ? `${apc._inFlight}/${apc._queue ? apc._queue.length : '?'}` : '-'}} samples=${samples.join(' ')}`
      );
    };

    TargetProto.scheduleRangedShaderResolve = function scheduleRangedShaderResolve(processor, id, stage, lookupHashHex, shaderGen, packCache, lookupKey) {
      logRangedFetchStats(processor);
      const existing = processor._inFlightRangedShaders.get(id);
      if (
        existing &&
        existing.hashHex === lookupHashHex &&
        existing.stage === stage &&
        existing.deviceGeneration === processor._deviceGeneration &&
        existing.packCache === packCache
      ) {
        existing.gen = shaderGen;
        return existing.promise;
      }

      const deviceGeneration = processor._deviceGeneration;
      const record = {
        id,
        stage,
        hashHex: lookupHashHex,
        gen: shaderGen,
        deviceGeneration,
        packCache,
        promise: null,
        fetchedAtMs: 0,
      };
      processor._inFlightRangedShaders.set(id, record);
      processor._rangedShaderFetches += 1;

      const isStillCurrent = () =>
        !processor._destroyed &&
        !processor._deviceLost &&
        !processor._deviceRecovering &&
        Boolean(processor.device) &&
        processor._deviceGeneration === deviceGeneration &&
        processor._shaderModuleGenerations.get(id) === record.gen;

      const cleanup = () => {
        if (processor._inFlightRangedShaders.get(id) === record) {
          processor._inFlightRangedShaders.delete(id);
        }
      };

      const stageName = this._stageCodeToName(stage) || 'vertex';

      const recordRangedPackHit = () => {
        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.recordPackHit === 'function'
        ) {
          try {
            processor.shaderFallbackRouter.recordPackHit(lookupHashHex, stageName);
          } catch (_) {
            // Never allow telemetry tracking errors to interrupt shader resolution.
          }
        }
      };

      const failCurrent = (errMsg) => {
        const cur = processor.shaderModules.get(id);
        if (cur && cur.lazyRanged) {
          cur.lazyRanged = null;
          processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
        }
        if (cur && cur.pendingRanged) {
          cur.pendingRanged = false;
          cur.rangedFailed = true;
          if (
            !cur.module &&
            cur.source !== 'pack' &&
            cur.source !== 'builtin' &&
            cur.source !== 'fallback'
          ) {
            processor.shaderModules.delete(id);
          }
        }
        processor._rangedShaderErrors += 1;
        if (errMsg !== undefined && errMsg !== null) {
          processor._recordOpValidationError('CreateShaderModule', errMsg);
          if (
            processor.shaderFallbackRouter &&
            typeof processor.shaderFallbackRouter.recordMissingShader === 'function' &&
            lookupHashHex
          ) {
            try {
              processor.shaderFallbackRouter.recordMissingShader(lookupHashHex, stageName, 'not_in_pack');
            } catch (_) {
              // Never allow telemetry tracking errors to interrupt shader resolution.
            }
          }
        }
        processor._onRangedShaderSettled(id, false);
      };

      const commitCompiledEntry = (compiled) => {
        const prev = processor.shaderModules.get(id);
        if (prev && prev.lazyRanged) {
          prev.lazyRanged = null;
          processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
        }
        processor.shaderModules.set(id, compiled);
        processor._shaderModuleGenerations.set(id, ++processor._nextShaderModuleGen);
        processor._invalidatePipelinesReferencingShader(id);
        processor._rangedShaderReady += 1;
        const statsMod = root && root.PlayGta6WgpkFetchStats;
        if (statsMod && record.fetchedAtMs > 0) {
          statsMod.recordMs(statsMod.getSharedFetchStats().compileQueueWait, statsMod.nowMs() - record.fetchedAtMs);
        }
        if (compiled && compiled.source === 'pack') {
          recordRangedPackHit();
        }
        processor._onRangedShaderSettled(id, true);
        return compiled;
      };

      let fetchPromise;
      try {
        fetchPromise = Promise.resolve(packCache.getWgslAsync(lookupKey));
      } catch (err) {
        cleanup();
        if (isStillCurrent()) {
          failCurrent(err);
        }
        return Promise.resolve(null);
      }

      const settledPromise = fetchPromise
        .then(
          (rawResult) => {
            const statsMod = root && root.PlayGta6WgpkFetchStats;
            record.fetchedAtMs = statsMod ? statsMod.nowMs() : 0;
            logRangedFetchStats(processor);
            if (!isStillCurrent()) {
              cleanup();
              return null;
            }
            const hit = this._unwrapPackLookupResult(rawResult);
            const wgsl = hit && typeof hit.wgsl === 'string' ? hit.wgsl : null;
            if (!wgsl || wgsl.length === 0) {
              cleanup();
              failCurrent(`shader ${id}: ranged WGSL fetch for ${lookupHashHex} returned empty payload`);
              return null;
            }
            let metaEntryPoint = hit && hit.entryPoint ? hit.entryPoint : null;
            if (!metaEntryPoint && typeof packCache.getShaderMetadata === 'function') {
              try {
                const meta = packCache.getShaderMetadata(lookupKey);
                if (meta && typeof meta.entryPoint === 'string' && meta.entryPoint.length > 0) {
                  metaEntryPoint = meta.entryPoint;
                }
              } catch (_) {
                // Optional metadata lookup failure is non-fatal.
              }
            }
            const realEntry = {
              module: null,
              stage,
              code: wgsl,
              codeLen: wgsl.length,
              isInlineCode: false,
              hashHex: lookupHashHex,
              entryPoint: metaEntryPoint || this._extractWgslEntryPoint(wgsl, stage),
              source: 'pack',
              requestedHash: lookupHashHex,
              resolvedHash: lookupHashHex,
              fallbackProfile: null,
              _rangedPackRef: { packCache, lookupKey, lookupHashHex },
            };
            // Wave-5 (#663, #1077): Quarantine oversized ranged WGSL immediately BEFORE ever
            // entering _rangedShaderCompileQueue or calling device.createShaderModule().
            const maxBytes = this._getMaxWgslCompileBytesForStage(processor, stage);
            if (maxBytes > 0 && wgsl.length > maxBytes) {
              const compiled = processor._compileShaderModuleEntry(id, realEntry, false);
              cleanup();
              if (!isStillCurrent()) {
                return null;
              }
              if (!compiled) {
                if (realEntry.oversizedRejected) {
                  const cur = processor.shaderModules.get(id);
                  if (cur && cur.pendingRanged) {
                    cur.pendingRanged = false;
                    cur.oversizedRejected = true;
                  }
                  processor._onRangedShaderSettled(id, false);
                  return null;
                }
                failCurrent(null);
                return null;
              }
              return commitCompiledEntry(compiled);
            }
            return processor._enqueueRangedShaderCompile(
              () => {
                if (!isStillCurrent()) {
                  cleanup();
                  return null;
                }
                const compiled = processor._compileShaderModuleEntry(id, realEntry, false);
                const isPrevalidated = Boolean(
                  compiled &&
                    (compiled.source === 'pack' ||
                      compiled.source === 'builtin' ||
                      compiled.source === 'fallback')
                );
                const isMegaPackShader =
                  compiled &&
                  compiled.source === 'pack' &&
                  this._shouldAwaitMegaPackCompilationInfo(processor, wgsl.length);
                const awaitCompileInfo = Boolean(
                  compiled &&
                    compiled._compilationInfoPromise &&
                    (!isPrevalidated ||
                      isMegaPackShader ||
                      processor._awaitPackShaderCompilationInfo === true ||
                      this._awaitPackShaderCompilationInfo === true)
                );
                return {
                  compilationPromise: awaitCompileInfo ? compiled._compilationInfoPromise : null,
                  finalize: () => {
                    cleanup();
                    if (!isStillCurrent()) {
                      return null;
                    }
                    if (!compiled) {
                      if (realEntry.oversizedRejected) {
                        const cur = processor.shaderModules.get(id);
                        if (cur && cur.pendingRanged) {
                          cur.pendingRanged = false;
                          cur.oversizedRejected = true;
                        }
                        processor._onRangedShaderSettled(id, false);
                        return null;
                      }
                      failCurrent(null);
                      return null;
                    }
                    return commitCompiledEntry(compiled);
                  },
                };
              },
              { shaderId: id, stage, byteLength: wgsl.length }
            );
          },
          (err) => {
            cleanup();
            if (
              !processor._destroyed &&
              processor._deviceGeneration === deviceGeneration &&
              processor._shaderModuleGenerations.get(id) === record.gen
            ) {
              failCurrent(err);
            }
            return null;
          }
        )
        .then(
          (res) => {
            cleanup();
            return res;
          },
          () => {
            cleanup();
            return null;
          }
        );

      record.promise = settledPromise;
      return settledPromise;
    };

    TargetProto.handleCreateShaderModule = function handleCreateShaderModule(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const stage = view.getUint32(payloadOffset + 4, true);
      const codeLen = view.getUint32(payloadOffset + 8, true);
      if (16 + codeLen > payloadBytes) {
        processor._recordOpValidationError(
          'CreateShaderModule',
          `shader ${id}: truncated payload (${payloadBytes}B < ${16 + codeLen}B)`
        );
        return;
      }

      const rawBytes = new Uint8Array(view.buffer, view.byteOffset + payloadOffset + 16, codeLen);
      const isShared = typeof SharedArrayBuffer !== 'undefined' && view.buffer instanceof SharedArrayBuffer;
      const rawCode = processor._decoder.decode(isShared ? rawBytes.slice() : rawBytes);
      const trimmed = rawCode.trim();
      const hashOnlyHex = this._parseHashOnlyShaderPayload(trimmed);

      const prevShaderEntry = processor.shaderModules.get(id);
      this._releaseGraphicsInterstageCode(processor, id);
      if (processor._shaderModuleLru) {
        processor._shaderModuleLru.delete(id);
      }
      if (prevShaderEntry && prevShaderEntry.lazyRanged) {
        prevShaderEntry.lazyRanged = null;
        processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
      }

      const shaderGen = ++processor._nextShaderModuleGen;
      processor._shaderModuleGenerations.set(id, shaderGen);

      const resolved = processor._resolveShaderPayload(id, stage, rawCode, trimmed, hashOnlyHex);

      // W136: On sync miss for a hash lookup, check whether a ranged pack cache indexes this hash
      // and supports on-demand HTTP 206 Range resolution via `getWgslAsync(hash)`.
      let rangedPackCache = null;
      let rangedLookupKey = null;
      const isQuarantinedOversized =
        resolved.lookupHashHex !== null && processor._oversizedShaderHashes.has(resolved.lookupHashHex);
      if (resolved.source !== 'pack' && resolved.lookupHashHex !== null && !isQuarantinedOversized) {
        const candidatePackCache =
          processor.wgslPackCache ||
          (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) ||
          null;
        if (candidatePackCache && typeof candidatePackCache.getWgslAsync === 'function') {
          const alreadyInMemory =
            processor.shaderFallbackRouter &&
            processor.shaderFallbackRouter._packLoader !== candidatePackCache
              ? this._lookupFromPackCache(candidatePackCache, resolved.lookupHashHex)
              : null;
          if (!alreadyInMemory) {
            const hasCheck = this._resolvePackCacheHasKey(candidatePackCache, resolved.lookupHashHex);
            if (hasCheck.matched) {
              rangedPackCache = candidatePackCache;
              rangedLookupKey = hasCheck.key;
            }
          }
        }
      }

      const wasInFlightRanged = processor._inFlightRangedShaders.has(id);
      const stageMaxWgslBytes = this._getMaxWgslCompileBytesForStage(processor, stage);
      if (rangedPackCache && stageMaxWgslBytes > 0 && typeof rangedPackCache.getShaderMetadata === 'function') {
        let rangedKnownBytes = null;
        try {
          const meta = rangedPackCache.getShaderMetadata(rangedLookupKey);
          if (meta && typeof meta.length === 'number' && Number.isFinite(meta.length) && meta.length > 0) {
            rangedKnownBytes = meta.length;
          }
        } catch (_) {
          // Optional metadata lookup failure is non-fatal.
        }
        if (rangedKnownBytes !== null && rangedKnownBytes > stageMaxWgslBytes) {
          // Wave-5 (#663, #1077): Quarantine oversized ranged shaders immediately from index metadata
          // BEFORE HTTP 206 fetch, _rangedShaderCompileQueue, or device.createShaderModule().
          processor._inFlightRangedShaders.delete(id);
          processor._oversizedWgslFallbacks += 1;
          if (resolved.lookupHashHex) {
            processor._recordOversizedShaderHash(resolved.lookupHashHex);
          }
          if (
            processor.shaderFallbackRouter &&
            typeof processor.shaderFallbackRouter.recordMissingShader === 'function' &&
            resolved.lookupHashHex
          ) {
            try {
              processor.shaderFallbackRouter.recordMissingShader(
                resolved.lookupHashHex,
                this._stageCodeToName(stage) || 'vertex',
                'compile_failed'
              );
            } catch (_) {
              // Never allow telemetry tracking errors to interrupt shader compilation.
            }
          }
          if (
            processor.shaderFallbackRouter &&
            resolved.source === 'builtin' &&
            typeof resolved.code === 'string' &&
            resolved.code.length > 0 &&
            resolved.code.length <= stageMaxWgslBytes
          ) {
            const fbEntry = {
              module: null,
              stage,
              code: resolved.code,
              codeLen: resolved.code.length,
              isInlineCode: false,
              hashHex: resolved.hashHex,
              entryPoint: resolved.entryPoint,
              source: resolved.source,
              requestedHash: resolved.requestedHash,
              resolvedHash: resolved.resolvedHash,
              fallbackProfile: resolved.fallbackProfile,
              oversizedFallback: true,
            };
            const compiledFb = processor._compileShaderModuleEntry(id, fbEntry, false);
            if (compiledFb) {
              processor.shaderModules.set(id, compiledFb);
            }
            if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
              processor._onRangedShaderSettled(id, Boolean(compiledFb));
            }
            return;
          }
          if (wasInFlightRanged) {
            processor.shaderModules.delete(id);
          }
          if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
            processor._onRangedShaderSettled(id, false);
          }
          return;
        }
      }
      if (!rangedPackCache) {
        processor._inFlightRangedShaders.delete(id);
      }

      const entry = {
        module: null,
        stage,
        code: resolved.code,
        codeLen,
        isInlineCode: resolved.code === rawCode,
        hashHex: resolved.hashHex,
        entryPoint: resolved.entryPoint,
        source: resolved.source,
        requestedHash: resolved.requestedHash,
        resolvedHash: resolved.resolvedHash,
        fallbackProfile: resolved.fallbackProfile,
      };

      // Wave-4 (#663, #1077): Defer throwaway builtin fallback shader & pipeline compilation when
      // a ranged shader-pack index match exists so we compile 1 real pipeline instead of 2 per PSO.
      if (
        rangedPackCache &&
        (processor.shaderFallbackRouter === null || processor._deferRangedFallbackPipelines)
      ) {
        entry.pendingRanged = true;
        if (processor._lazyRangedShaderCompile) {
          processor._inFlightRangedShaders.delete(id);
          entry.lazyRanged = {
            stage,
            lookupHashHex: resolved.lookupHashHex,
            shaderGen,
            packCache: rangedPackCache,
            lookupKey: rangedLookupKey,
          };
          processor._deferredShaderCount += 1;
          processor._liveDeferredRangedShaderCount += 1;
          processor.shaderModules.set(id, entry);
          if (processor._pendingRangedPipelines.size > 0) {
            for (const rec of processor._pendingRangedPipelines.values()) {
              if (rec && Array.isArray(rec.shaderIds) && rec.shaderIds.includes(id)) {
                processor._triggerLazyRangedShaderResolve(id, entry);
                break;
              }
            }
          }
          return;
        }
        processor.shaderModules.set(id, entry);
        processor._scheduleRangedShaderResolve(
          id,
          stage,
          resolved.lookupHashHex,
          shaderGen,
          rangedPackCache,
          rangedLookupKey
        );
        return;
      }

      const isEntryOversized =
        stageMaxWgslBytes > 0 &&
        typeof entry.code === 'string' &&
        entry.code.length > stageMaxWgslBytes;
      const shouldDefer =
        !isEntryOversized &&
        (processor._lazyShaderCompile === true ||
          (processor._lazyShaderCompile === 'pack' && entry.source === 'pack'));
      if (shouldDefer) {
        processor._deferredShaderCount += 1;
        processor.shaderModules.set(id, entry);
        if (rangedPackCache) {
          processor._scheduleRangedShaderResolve(
            id,
            stage,
            resolved.lookupHashHex,
            shaderGen,
            rangedPackCache,
            rangedLookupKey
          );
        } else if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
          processor._onRangedShaderSettled(id, true);
        }
        return;
      }

      const allowDirectThrowOnEmpty =
        processor.shaderFallbackRouter === null &&
        !processor._captureValidationErrors &&
        processor._validationErrorCallbacks.size === 0 &&
        trimmed.length === 0;
      const compiled = processor._compileShaderModuleEntry(id, entry, allowDirectThrowOnEmpty);
      if (compiled) {
        processor.shaderModules.set(id, compiled);
      }
      if (rangedPackCache) {
        processor._scheduleRangedShaderResolve(
          id,
          stage,
          resolved.lookupHashHex,
          shaderGen,
          rangedPackCache,
          rangedLookupKey
        );
      } else if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
        processor._onRangedShaderSettled(id, Boolean(compiled));
      }
    };
  }

  const api = {
    installWgpuResourceShaderCompileOps,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceShaderCompileOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
