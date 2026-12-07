// Async-first pass-compatible render pipeline compilation, structural variant
// deduplication, and bounded in-flight promise tracking (Track W3).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6PipelinePassCompatAsync)
// and Node CommonJS (module.exports) compatible, with zero leaked top-level bindings.

(function (globalScope) {
  'use strict';

  const MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS = 256;
  const DEFAULT_FRAGMENT_ENTRY = 'fs_main';
  const EMPTY_FRAGMENT_WGSL = '@fragment fn fs_main() {}\n';
  const SWAPCHAIN_TARGET_FORMATS = new Set(['bgra8unorm', 'bgra8unorm-srgb', 'rgba8unorm', 'rgba8unorm-srgb']);
  const STENCIL_ASPECT_FORMATS = new Set(['stencil8', 'depth24plus-stencil8', 'depth32float-stencil8']);
  const FALLBACK_ALPHA_LESS_FORMATS = new Set([
    'r8unorm', 'r8snorm', 'r8uint', 'r8sint', 'r16uint', 'r16sint', 'r16float',
    'rg8unorm', 'rg8snorm', 'rg8uint', 'rg8sint', 'r32uint', 'r32sint', 'r32float',
    'rg16uint', 'rg16sint', 'rg16float', 'rg32uint', 'rg32sint', 'rg32float', 'rg11b10ufloat',
  ]);

  const _objectWeakIds = new WeakMap();
  let _nextObjectWeakId = 1;
  const _singleFmtScratch = [''];
  const _swapchainPairScratch = ['', ''];

  function getObjectWeakId(obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = _objectWeakIds.get(obj);
    if (id === undefined) {
      id = _nextObjectWeakId++;
      _objectWeakIds.set(obj, id);
    }
    return id;
  }

  function resolveSwapchainPriorityHelper() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6SwapchainCompilePriority) {
      return globalThis.PlayGta6SwapchainCompilePriority;
    }
    return globalScope && globalScope.PlayGta6SwapchainCompilePriority || null;
  }

  function resolveProcessorSwapchainFormat(proc) {
    if (!proc || typeof proc !== 'object') return null;
    if (typeof proc.format === 'string' && proc.format.length > 0) return proc.format;
    if (typeof proc._getRenderTargetFormat === 'function') {
      try {
        const fmt = proc._getRenderTargetFormat();
        if (typeof fmt === 'string' && fmt.length > 0) return fmt;
      } catch (_) {}
    }
    return null;
  }

  function isSwapchainFormat(format, proc = null) {
    if (typeof format !== 'string' || format.length === 0) return false;
    const procFmt = resolveProcessorSwapchainFormat(proc);
    if (procFmt) {
      if (format === procFmt) return true;
      const sibling = procFmt.endsWith('-srgb') ? procFmt.slice(0, -5) : `${procFmt}-srgb`;
      if (format === sibling) return true;
      return SWAPCHAIN_TARGET_FORMATS.has(format) && SWAPCHAIN_TARGET_FORMATS.has(procFmt);
    }
    return SWAPCHAIN_TARGET_FORMATS.has(format);
  }

  function isSwapchainRenderTargetSpec(colorFormats, depthFormat, proc = null) {
    if ((typeof depthFormat === 'string' && depthFormat.length > 0) || !Array.isArray(colorFormats) || colorFormats.length !== 1) {
      return false;
    }
    const entry = colorFormats[0];
    const fmt = typeof entry === 'string' ? entry : entry && typeof entry.format === 'string' ? entry.format : null;
    if (!fmt) return false;
    const helper = resolveSwapchainPriorityHelper();
    if (helper) {
      try {
        if (typeof helper.isSwapchainTargetRenderMeta === 'function') {
          _singleFmtScratch[0] = fmt;
          const procFmt = resolveProcessorSwapchainFormat(proc);
          if (procFmt) {
            _swapchainPairScratch[0] = procFmt;
            _swapchainPairScratch[1] = procFmt.endsWith('-srgb') ? procFmt.slice(0, -5) : `${procFmt}-srgb`;
            return Boolean(helper.isSwapchainTargetRenderMeta(_singleFmtScratch, false, _swapchainPairScratch));
          }
          return Boolean(helper.isSwapchainTargetRenderMeta(_singleFmtScratch, false));
        }
        if (typeof helper.isSwapchainRenderTargetSpec === 'function') {
          return Boolean(helper.isSwapchainRenderTargetSpec(colorFormats, depthFormat, proc));
        }
      } catch (_) {}
    }
    return isSwapchainFormat(fmt, proc);
  }

  function isSwapchainRenderDescriptor(descriptor, proc = null) {
    if (!descriptor || typeof descriptor !== 'object') return false;
    const helper = resolveSwapchainPriorityHelper();
    if (helper && typeof helper.isSwapchainRenderPipelineDescriptor === 'function') {
      try { return Boolean(helper.isSwapchainRenderPipelineDescriptor(descriptor, proc)); } catch (_) {}
    }
    if (descriptor.depthStencil && typeof descriptor.depthStencil.format === 'string' && descriptor.depthStencil.format.length > 0) {
      return false;
    }
    const targets = descriptor.fragment && Array.isArray(descriptor.fragment.targets)
      ? descriptor.fragment.targets
      : Array.isArray(descriptor.targets) ? descriptor.targets : null;
    return isSwapchainRenderTargetSpec(targets, null, proc);
  }

  function getPassCompatibleVariantCache(handlerOrProc, device, createIfMissing) {
    const owner = (handlerOrProc && handlerOrProc.processor) || handlerOrProc;
    if (!owner || typeof owner !== 'object') return null;
    let cache = owner._passCompatibleRenderPipelines;
    if (!cache) {
      if (!createIfMissing) return null;
      cache = {
        device: device || null,
        generation: 1,
        entries: new Map(),
        pendingPassCompatiblePipelines: new Map(),
        byPipelineId: new Map(),
      };
      owner._passCompatibleRenderPipelines = cache;
      return cache;
    }
    if (!cache.pendingPassCompatiblePipelines) cache.pendingPassCompatiblePipelines = new Map();
    if (typeof cache.generation !== 'number') cache.generation = 1;
    if (device && cache.device !== device) {
      cache.generation += 1;
      cache.entries.clear();
      cache.pendingPassCompatiblePipelines.clear();
      cache.byPipelineId.clear();
      cache.device = device;
    }
    return cache;
  }

  function registerVariantOwner(cache, pipelineId, variantKey, record) {
    if (pipelineId === undefined || pipelineId === null) return;
    if (record) {
      if (!(record.pipelineIds instanceof Set)) record.pipelineIds = new Set();
      record.pipelineIds.add(pipelineId);
    }
    let keySet = cache.byPipelineId.get(pipelineId);
    if (!keySet) {
      keySet = new Set();
      cache.byPipelineId.set(pipelineId, keySet);
    }
    keySet.add(variantKey);
  }

  function removeOwnerFromMapEntry(map, variantKey, pipelineId) {
    const rec = map.get(variantKey);
    if (!rec) return false;
    if (rec.pipelineIds instanceof Set) {
      rec.pipelineIds.delete(pipelineId);
      return rec.pipelineIds.size === 0 ? map.delete(variantKey) : false;
    }
    return map.delete(variantKey);
  }

  function detachRecordOwners(cache, variantKey, record) {
    if (!record) return;
    const owners = record.pipelineIds instanceof Set ? record.pipelineIds : record.pipelineId !== undefined ? [record.pipelineId] : null;
    if (!owners) return;
    for (const ownerId of owners) {
      const ownerSet = cache.byPipelineId.get(ownerId);
      if (ownerSet) {
        ownerSet.delete(variantKey);
        if (ownerSet.size === 0) cache.byPipelineId.delete(ownerId);
      }
    }
  }

  function invalidatePassCompatibleRenderPipelines(handlerOrProc, pipelineId) {
    const cache = getPassCompatibleVariantCache(handlerOrProc, null, false);
    if (!cache) return 0;
    const keys = cache.byPipelineId.get(pipelineId);
    if (!keys || keys.size === 0) return 0;
    let removed = 0;
    for (const k of keys) {
      if (removeOwnerFromMapEntry(cache.entries, k, pipelineId)) removed += 1;
      removeOwnerFromMapEntry(cache.pendingPassCompatiblePipelines, k, pipelineId);
    }
    cache.byPipelineId.delete(pipelineId);
    return removed;
  }

  function clearPassCompatibleRenderPipelines(handlerOrProc) {
    const cache = getPassCompatibleVariantCache(handlerOrProc, null, false);
    if (!cache) return;
    cache.generation = (cache.generation || 0) + 1;
    cache.entries.clear();
    if (cache.pendingPassCompatiblePipelines) cache.pendingPassCompatiblePipelines.clear();
    cache.byPipelineId.clear();
    cache.device = null;
  }

  function setPassCompatibleVariantEntry(cache, pipelineId, variantKey, record) {
    if (cache.entries.has(variantKey)) {
      cache.entries.delete(variantKey);
    } else {
      while (cache.entries.size >= MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS) {
        const oldestKey = cache.entries.keys().next().value;
        if (oldestKey === undefined) break;
        const oldestRec = cache.entries.get(oldestKey);
        cache.entries.delete(oldestKey);
        detachRecordOwners(cache, oldestKey, oldestRec);
      }
    }
    if (!(record.pipelineIds instanceof Set)) record.pipelineIds = new Set();
    if (pipelineId !== undefined && pipelineId !== null) record.pipelineIds.add(pipelineId);
    cache.entries.set(variantKey, record);
    for (const ownerId of record.pipelineIds) registerVariantOwner(cache, ownerId, variantKey, null);
  }

  function buildPassCompatibleVariantKey(
    basePipeline, baseMeta, passColorFormats, passColorCount,
    normDepth, normSamples, needsDepthReadOnlyPatch, needsStencilReadOnlyPatch,
    getWeakIdFn = getObjectWeakId
  ) {
    let colorSig = '';
    for (let i = 0; i < passColorCount; i += 1) {
      if (i > 0) colorSig += ',';
      colorSig += passColorFormats[i] || '_';
    }
    const baseIdentity =
      baseMeta && typeof baseMeta.dedupeKey === 'string' && baseMeta.dedupeKey.length > 0
        ? `D:${baseMeta.dedupeKey}`
        : `P${getWeakIdFn(basePipeline)}`;
    const effDro = needsDepthReadOnlyPatch ? 1 : 0;
    const effSro = needsStencilReadOnlyPatch ? 1 : 0;
    return effDro || effSro
      ? `${baseIdentity}|${colorSig}|d:${normDepth || ''}|s:${normSamples}|dro:${effDro}|sro:${effSro}`
      : `${baseIdentity}|${colorSig}|d:${normDepth || ''}|s:${normSamples}`;
  }

  function buildPatchedRenderPipelineDescriptor(
    handler, proc, device, pipelineId, tpl, meta, sidecar,
    passColorFormats, passColorCount, normDepth, normSamples,
    needsDepthReadOnlyPatch, needsStencilReadOnlyPatch, touchedPackState, deps
  ) {
    const vsShaderId = (meta && meta.vsShaderId) || (sidecar && sidecar.vsShaderId) || 0;
    const fsShaderId = (meta && meta.fsShaderId) || (sidecar && sidecar.fsShaderId) || 0;
    const vsModule = deps.resolveStageModuleForVariant(
      handler, proc, tpl.vertex ? tpl.vertex.module : null, vsShaderId, touchedPackState
    );
    if (!vsModule) return null;

    let fsModule = null;
    let fsEntryPoint = deps.defaultFragmentEntryPoint || DEFAULT_FRAGMENT_ENTRY;
    if (tpl.fragment) {
      fsModule = deps.resolveStageModuleForVariant(handler, proc, tpl.fragment.module, fsShaderId, touchedPackState);
      if (!fsModule) return null;
      fsEntryPoint = tpl.fragment.entryPoint || fsEntryPoint;
    } else if (passColorCount > 0) {
      if (!handler.emptyFragment && typeof device.createShaderModule === 'function') {
        handler.emptyFragment = device.createShaderModule({ code: deps.emptyFragmentWgsl || EMPTY_FRAGMENT_WGSL });
      }
      fsModule = handler.emptyFragment || null;
      if (!fsModule) return null;
    }

    let patchedTargets = null;
    if (passColorCount > 0) {
      const tplTargets = tpl.fragment && Array.isArray(tpl.fragment.targets) ? tpl.fragment.targets : null;
      patchedTargets = new Array(passColorCount);
      for (let i = 0; i < passColorCount; i += 1) {
        const pf = passColorFormats[i] || null;
        if (!pf) { patchedTargets[i] = null; continue; }
        const orig = tplTargets && i < tplTargets.length ? tplTargets[i] : null;
        if (orig) {
          const cloned = deps.cloneColorTargetDescriptor(orig, pf);
          const checked = deps.sanitizeColorTargetBlendState(cloned, device, passColorCount);
          patchedTargets[i] = checked ? checked.target : cloned;
        } else {
          patchedTargets[i] = { format: pf, writeMask: 0 };
        }
      }
    } else if (fsModule) {
      patchedTargets = [];
    }

    const topology = (tpl.primitive && tpl.primitive.topology) || 'triangle-list';
    let patchedDepthStencil = undefined;
    if (normDepth) {
      const rawDs = tpl.depthStencil
        ? deps.cloneDepthStencilDescriptor(tpl.depthStencil, normDepth)
        : { format: normDepth, depthWriteEnabled: false, depthCompare: 'always' };
      patchedDepthStencil = deps.sanitizeRenderPipelineDepthStencil(rawDs, topology, device, pipelineId, null);
      if (!patchedDepthStencil) return null;
      if (needsDepthReadOnlyPatch || needsStencilReadOnlyPatch) {
        patchedDepthStencil = deps.cloneDepthStencilDescriptor(patchedDepthStencil);
        if (needsDepthReadOnlyPatch) patchedDepthStencil.depthWriteEnabled = false;
        if (needsStencilReadOnlyPatch) {
          patchedDepthStencil.stencilWriteMask = 0;
          const sf = patchedDepthStencil.stencilFront;
          const sb = patchedDepthStencil.stencilBack;
          patchedDepthStencil.stencilFront = { compare: (sf && sf.compare) || 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' };
          patchedDepthStencil.stencilBack = { compare: (sb && sb.compare) || 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' };
        }
      }
    }

    const alphaLessFormats = deps.alphaLessColorFormats || FALLBACK_ALPHA_LESS_FORMATS;
    const patchedMultisample = tpl.multisample
      ? { ...tpl.multisample, count: normSamples }
      : { count: normSamples, mask: 0xffffffff, alphaToCoverageEnabled: false };
    if (patchedMultisample.alphaToCoverageEnabled) {
      const target0 = Array.isArray(patchedTargets) && patchedTargets.length > 0 ? patchedTargets[0] : null;
      if (patchedMultisample.count <= 1 || !target0 || alphaLessFormats.has(target0.format)) {
        patchedMultisample.alphaToCoverageEnabled = false;
      }
    }

    const patchedDesc = {
      layout: tpl.layout,
      vertex: { module: vsModule, entryPoint: tpl.vertex.entryPoint, buffers: tpl.vertex.buffers },
      primitive: tpl.primitive ? { ...tpl.primitive } : { topology: 'triangle-list' },
      multisample: patchedMultisample,
    };
    if (patchedDepthStencil) patchedDesc.depthStencil = patchedDepthStencil;
    if (fsModule && patchedTargets !== null) {
      patchedDesc.fragment = { module: fsModule, entryPoint: fsEntryPoint, targets: patchedTargets };
    }
    return patchedDesc;
  }

  function launchAsyncPassCompatibleCompile(
    cache, device, asyncCache, pipelineId, basePipeline, variantKey,
    patchedDesc, depthOnlyFallbackDesc, isSwapchainTarget
  ) {
    if (cache.pendingPassCompatiblePipelines.size >= MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS) return null;
    const compileGen = cache.generation;
    const pendingRec = {
      pipelineId, pipelineIds: new Set([pipelineId]), basePipeline, generation: compileGen, promise: null,
    };
    cache.pendingPassCompatiblePipelines.set(variantKey, pendingRec);
    registerVariantOwner(cache, pipelineId, variantKey, null);

    const compileOpts = {
      dedupeKey: `pass-compat:${variantKey}`,
      priority: isSwapchainTarget ? 'critical' : 'high',
      tier: isSwapchainTarget ? 0 : 1,
      swapchainTarget: Boolean(isSwapchainTarget),
      fallbackDescriptor: depthOnlyFallbackDesc || null,
    };

    const failOutcome = () => ({ stale: false, pipeline: null });
    let compilePromise;
    try {
      if (asyncCache && typeof asyncCache.getOrCreateRenderPipelineAsync === 'function') {
        compilePromise = Promise.resolve(asyncCache.getOrCreateRenderPipelineAsync(variantKey, patchedDesc, compileOpts)).then(
          (res) => {
            if (res && typeof res === 'object' && 'status' in res) {
              return res.status === 'stale' || res.status === 'deleted'
                ? { stale: true, pipeline: null }
                : { stale: false, pipeline: res.pipeline || null };
            }
            return { stale: false, pipeline: res || null };
          },
          failOutcome
        );
      } else if (asyncCache && typeof asyncCache.compileRenderPipeline === 'function') {
        compilePromise = Promise.resolve(
          asyncCache.compileRenderPipeline(`pass-compat:${variantKey}`, patchedDesc, compileOpts)
        ).then(
          (res) => !res || res.status === 'stale' || res.status === 'deleted'
            ? { stale: true, pipeline: null }
            : { stale: false, pipeline: res.status === 'ready' && res.pipeline ? res.pipeline : null },
          failOutcome
        );
      } else if (typeof device.createRenderPipelineAsync === 'function') {
        compilePromise = Promise.resolve(device.createRenderPipelineAsync(patchedDesc)).then(
          (variant) => ({ stale: false, pipeline: variant || null }),
          () => depthOnlyFallbackDesc
            ? Promise.resolve(device.createRenderPipelineAsync(depthOnlyFallbackDesc)).then(
                (variant) => ({ stale: false, pipeline: variant || null }),
                failOutcome
              )
            : failOutcome()
        );
      } else {
        cache.pendingPassCompatiblePipelines.delete(variantKey);
        return null;
      }
    } catch (_) {
      cache.pendingPassCompatiblePipelines.delete(variantKey);
      setPassCompatibleVariantEntry(cache, pipelineId, variantKey, {
        pipelineId, pipelineIds: new Set(pendingRec.pipelineIds), basePipeline,
        pipeline: null, failed: true, pending: false,
      });
      return null;
    }

    pendingRec.promise = compilePromise;
    compilePromise.then((outcome) => {
      if (
        cache.device !== device ||
        cache.generation !== compileGen ||
        cache.pendingPassCompatiblePipelines.get(variantKey) !== pendingRec
      ) return;
      cache.pendingPassCompatiblePipelines.delete(variantKey);
      if ((outcome && outcome.stale === true) || pendingRec.pipelineIds.size === 0) return;
      const variant = outcome && outcome.pipeline ? outcome.pipeline : null;
      setPassCompatibleVariantEntry(cache, pendingRec.pipelineId, variantKey, {
        pipelineId: pendingRec.pipelineId,
        pipelineIds: new Set(pendingRec.pipelineIds),
        basePipeline,
        pipeline: variant,
        failed: !variant,
        pending: false,
      });
    });

    return null;
  }

  function getOrCreatePassCompatibleRenderPipeline(
    handler, pipelineId, passColorFormats, passDepthFormat = null,
    passSampleCount = 1, passDepthReadOnly = false, passStencilReadOnly = false,
    options = null, deps = null
  ) {
    if (!handler || !deps) return null;
    const proc = handler.processor || handler;
    const basePipeline = proc && proc.pipelines && typeof proc.pipelines.get === 'function' ? proc.pipelines.get(pipelineId) : null;
    if (!basePipeline) return null;

    const meta = proc && proc._pipelineMeta && typeof proc._pipelineMeta.get === 'function' ? proc._pipelineMeta.get(pipelineId) : null;
    const sidecar = typeof basePipeline === 'object' && deps.renderPipelineTemplateByObj
      ? deps.renderPipelineTemplateByObj.get(basePipeline) || null
      : null;
    if (!meta && !sidecar) return basePipeline;

    const passColorCount = Array.isArray(passColorFormats) ? passColorFormats.length : 0;
    const normDepth = typeof passDepthFormat === 'string' && passDepthFormat.length > 0 ? passDepthFormat : null;
    const normSamples = typeof passSampleCount === 'number' && Number.isFinite(passSampleCount) && passSampleCount >= 1
      ? Math.floor(passSampleCount) : 1;
    const tpl = meta && 'descriptorTemplate' in meta ? meta.descriptorTemplate : sidecar ? sidecar.descriptorTemplate : null;
    const metaDepthWriteEnabled = meta && typeof meta.depthWriteEnabled === 'boolean'
      ? meta.depthWriteEnabled
      : sidecar && typeof sidecar.depthWriteEnabled === 'boolean'
        ? sidecar.depthWriteEnabled
        : Boolean(tpl && tpl.depthStencil && tpl.depthStencil.depthWriteEnabled === true);
    const metaWritesStencil = meta && typeof meta.writesStencil === 'boolean'
      ? meta.writesStencil
      : sidecar && typeof sidecar.writesStencil === 'boolean'
        ? sidecar.writesStencil
        : deps.doesDepthStencilWriteStencil(tpl && tpl.depthStencil);
    const hasStencil = typeof deps.hasStencilAspect === 'function'
      ? Boolean(normDepth && deps.hasStencilAspect(normDepth))
      : Boolean(normDepth && STENCIL_ASPECT_FORMATS.has(normDepth));
    const needsDepthReadOnlyPatch = Boolean(normDepth && passDepthReadOnly && metaDepthWriteEnabled);
    const needsStencilReadOnlyPatch = Boolean(normDepth && passStencilReadOnly && metaWritesStencil && hasStencil);

    // Zero-alloc O(1) fast path when formats, sampleCount, and effective read-only state match.
    const metaColors = meta && Array.isArray(meta.colorFormats)
      ? meta.colorFormats : sidecar && Array.isArray(sidecar.colorFormats) ? sidecar.colorFormats : null;
    const metaDepth = meta && 'depthFormat' in meta ? meta.depthFormat || null : sidecar ? sidecar.depthFormat || null : null;
    const metaSamples = meta && typeof meta.sampleCount === 'number' && meta.sampleCount >= 1
      ? meta.sampleCount : sidecar && typeof sidecar.sampleCount === 'number' && sidecar.sampleCount >= 1 ? sidecar.sampleCount : 1;
    if (
      !needsDepthReadOnlyPatch && !needsStencilReadOnlyPatch &&
      metaDepth === normDepth && metaSamples === normSamples &&
      Array.isArray(metaColors) && metaColors.length === passColorCount
    ) {
      let allMatch = true;
      for (let i = 0; i < passColorCount; i += 1) {
        if ((passColorFormats[i] || null) !== (metaColors[i] || null)) { allMatch = false; break; }
      }
      if (allMatch) return basePipeline;
    }

    const device = handler.device || (proc && proc.device) || null;
    if (!tpl || !device) return null;

    const variantKey = buildPassCompatibleVariantKey(
      basePipeline, meta, passColorFormats, passColorCount, normDepth, normSamples,
      needsDepthReadOnlyPatch, needsStencilReadOnlyPatch, deps.getDedupeWeakId || getObjectWeakId
    );
    const cache = getPassCompatibleVariantCache(handler, device, true);
    if (!cache) return null;

    const existing = cache.entries.get(variantKey);
    if (existing) {
      if (variantKey.charCodeAt(0) !== 68 /* 'D' */ && existing.basePipeline !== basePipeline) {
        invalidatePassCompatibleRenderPipelines(handler, pipelineId);
      } else {
        registerVariantOwner(cache, pipelineId, variantKey, existing);
        if (cache.entries.size > 1) {
          cache.entries.delete(variantKey);
          cache.entries.set(variantKey, existing);
        }
        return existing.failed || existing.pending ? null : existing.pipeline || null;
      }
    }

    const inFlight = cache.pendingPassCompatiblePipelines.get(variantKey);
    if (inFlight && inFlight.generation === cache.generation) {
      registerVariantOwner(cache, pipelineId, variantKey, inFlight);
      return null;
    }

    if (handler._pipelineCensus && typeof deps.passVariantReasons === 'function') {
      handler._pipelineCensus.recordPassVariant(
        deps.passVariantReasons(metaColors, passColorFormats, metaDepth, normDepth, metaSamples, normSamples)
          .concat(needsDepthReadOnlyPatch ? ['depthReadOnly'] : [])
          .concat(needsStencilReadOnlyPatch ? ['stencilReadOnly'] : [])
      );
    }

    const touchedPackState = { touched: false };
    try {
      const patchedDesc = buildPatchedRenderPipelineDescriptor(
        handler, proc, device, pipelineId, tpl, meta, sidecar,
        passColorFormats, passColorCount, normDepth, normSamples,
        needsDepthReadOnlyPatch, needsStencilReadOnlyPatch, touchedPackState, deps
      );
      if (!patchedDesc) return null;

      let depthOnlyFallbackDesc = null;
      if (passColorCount === 0 && normDepth && patchedDesc.fragment) {
        depthOnlyFallbackDesc = { ...patchedDesc };
        delete depthOnlyFallbackDesc.fragment;
      }

      const opts = options && typeof options === 'object' ? options : null;
      const preferSync = Boolean(opts && opts.preferSync === true);
      const asyncOnly = Boolean(opts && opts.asyncOnly === true);
      const hasAsyncDevice = typeof device.createRenderPipelineAsync === 'function';
      const hasSyncDevice = typeof device.createRenderPipeline === 'function';
      const rawAsyncCache = proc && proc.asyncPipelineCache ? proc.asyncPipelineCache : null;
      const asyncCache = rawAsyncCache &&
        (typeof rawAsyncCache.getOrCreateRenderPipelineAsync === 'function' ||
          (hasAsyncDevice && typeof rawAsyncCache.compileRenderPipeline === 'function'))
        ? rawAsyncCache : null;
      const asyncExplicitlyDisabled = Boolean(
        proc && Object.prototype.hasOwnProperty.call(proc, 'asyncPipelineCache') && proc.asyncPipelineCache === null
      );
      const useAsync = !preferSync &&
        (asyncOnly || Boolean(asyncCache) || (hasAsyncDevice && (!hasSyncDevice || !asyncExplicitlyDisabled)));

      if (useAsync) {
        return launchAsyncPassCompatibleCompile(
          cache, device, asyncCache, pipelineId, basePipeline, variantKey,
          patchedDesc, depthOnlyFallbackDesc, isSwapchainRenderTargetSpec(passColorFormats, normDepth, proc)
        );
      }

      if (hasSyncDevice) {
        let variant = null;
        try {
          variant = device.createRenderPipeline(patchedDesc);
        } catch (_) {
          if (depthOnlyFallbackDesc) {
            try { variant = device.createRenderPipeline(depthOnlyFallbackDesc); } catch (_e) { variant = null; }
          }
        }
        setPassCompatibleVariantEntry(cache, pipelineId, variantKey, {
          pipelineId, pipelineIds: new Set([pipelineId]), basePipeline,
          pipeline: variant || null, failed: !variant, pending: false,
        });
        return variant || null;
      }
      return null;
    } finally {
      if (touchedPackState.touched && proc && typeof proc._evictColdShaderModules === 'function') {
        proc._evictColdShaderModules();
      }
    }
  }

  const exportedApi = Object.freeze({
    MAX_PASS_COMPATIBLE_PIPELINE_VARIANTS,
    SWAPCHAIN_TARGET_FORMATS,
    getObjectWeakId,
    isSwapchainFormat,
    isSwapchainRenderTargetSpec,
    isSwapchainRenderDescriptor,
    getPassCompatibleVariantCache,
    invalidatePassCompatibleRenderPipelines,
    clearPassCompatibleRenderPipelines,
    reset: clearPassCompatibleRenderPipelines,
    destroy: clearPassCompatibleRenderPipelines,
    buildPassCompatibleVariantKey,
    getOrCreatePassCompatibleRenderPipeline,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6PipelinePassCompatAsync = exportedApi;
  else if (globalScope) globalScope.PlayGta6PipelinePassCompatAsync = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
