// Reflection & pipeline WGSL binding lookup, auto-layout resource selection,
// dynamic-offset buffer folding, and dependency recording helpers split out of
// web/workers/bind_group_packet_codec.js.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupRemapPicker)
// and Node CommonJS (module.exports) compatible, with zero top-level lexical leaks.

(function (globalScope) {
  'use strict';

  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (globalScope && globalScope[globalKey]) {
      return globalScope[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
      } catch (_) {
        // Optional sibling unavailable in mocked worker context.
      }
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
        return globalThis[globalKey];
      }
      if (globalScope && globalScope[globalKey]) {
        return globalScope[globalKey];
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_) {
        // Optional sibling unavailable in Node context.
      }
    }
    return null;
  }

  const enums = resolveSiblingModule('PlayGta6WgpuEnumTables', './wgpu_enum_tables.js');
  if (!enums) {
    throw new Error(
      'bind_group_remap_picker.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const wgslParser = resolveSiblingModule(
    'PlayGta6WgslBindingParser',
    './wgsl_binding_parser.js'
  );
  if (!wgslParser) {
    throw new Error(
      'bind_group_remap_picker.js requires wgsl_binding_parser.js (globalThis.PlayGta6WgslBindingParser)'
    );
  }

  const fallbackRes = resolveSiblingModule(
    'PlayGta6BindGroupFallbackResources',
    './bind_group_fallback_resources.js'
  );
  if (!fallbackRes) {
    throw new Error(
      'bind_group_remap_picker.js requires bind_group_fallback_resources.js (globalThis.PlayGta6BindGroupFallbackResources)'
    );
  }

  let pipelineCodecRef = null;
  function getPipelineCodec() {
    if (pipelineCodecRef) return pipelineCodecRef;
    pipelineCodecRef = resolveSiblingModule(
      'PlayGta6PipelinePacketCodec',
      './pipeline_packet_codec.js'
    );
    return pipelineCodecRef;
  }

  let wgslCompatRef = null;
  function getWgslCompat() {
    if (wgslCompatRef) return wgslCompatRef;
    wgslCompatRef = resolveSiblingModule('PlayGta6WgslCompat', './wgsl_compat.js');
    return wgslCompatRef;
  }

  const {
    GPU_BUFFER_USAGE_UNIFORM,
    GPU_BUFFER_USAGE_STORAGE,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_TEXTURE_VIEW_DESC,
    isCombinedDepthStencilFormat,
    resolveEffectiveViewFormat,
    isTextureSampleTypeCompatible,
  } = enums;

  const {
    attachBindingVisibility,
    cloneBindingWithVisibility,
    withStageVisibility,
    extractBindingMinSize,
    synthLayoutEntryForWgslBinding,
    parseWgslStaticReachableBindings,
    mergeReachableBindingLists,
    fillGroupRemapMinBindingSizes,
  } = wgslParser;

  const {
    classifyIntegerTextureSampleType,
    getLayoutGuards,
    getCachedDeviceBufferLimits,
    copyViewDescWithOverrides,
    isBufferBindingResource,
    isNonBufferBindingResource,
    isSamplerResource,
    isTextureViewResource,
    isMarkedDestroyedObject,
    resolveTextureTwins,
    resolveRemapTextureViewForSampleType,
    countBindGroupFallback,
    acquireZeroPaddedBufferCopy,
  } = fallbackRes;

  const _scratchViewDimParams = {
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    width: null,
    height: null,
    viewDimension: null,
    baseArrayLayer: 0,
    arrayLayerCount: 0,
    entryViewDimension: '2d',
    isStorageTexture: false,
    multisampled: false,
  };
  const _scratchViewDimResult = {
    fit: 'same',
    compatible: true,
    useDummy: false,
    coercedDimension: null,
    coercedBaseArrayLayer: null,
    coercedArrayLayerCount: null,
    sourceViewDim: '2d',
    targetViewDim: '2d',
    mismatchKind: null,
  };
  const _scratchRemapSampleTypeOut = {
    ok: true,
    view: null,
    rejectedIntFormat: null,
    rejectedIntSampleType: null,
  };

  function resolveShaderHashKey(mod) {
    if (!mod || typeof mod !== 'object') return null;
    if (typeof mod.resolvedHash === 'string' && mod.resolvedHash.length > 0) return mod.resolvedHash;
    if (typeof mod.requestedHash === 'string' && mod.requestedHash.length > 0) return mod.requestedHash;
    if (typeof mod.hashHex === 'string' && mod.hashHex.length > 0) return mod.hashHex;
    return null;
  }

  function resolveShaderSourceForModule(pc, mod, proc = null, stageName = null) {
    if (!mod) return '';
    if (pc && typeof pc.getShaderSourceText === 'function') {
      const src = pc.getShaderSourceText(mod);
      if (typeof src === 'string' && src.length > 0) return src;
    }
    if (typeof mod._interstageCode === 'string' && mod._interstageCode.length > 0) {
      return mod._interstageCode;
    }
    if (typeof mod.code === 'string' && mod.code.length > 0) return mod.code;
    if (typeof mod.wgsl === 'string' && mod.wgsl.length > 0) return mod.wgsl;
    const compat = getWgslCompat();
    if (compat && typeof compat.getRegisteredShaderModuleSource === 'function' && mod.module) {
      const regSrc = compat.getRegisteredShaderModuleSource(mod.module);
      if (typeof regSrc === 'string' && regSrc.length > 0) return regSrc;
    }
    const hashKey = resolveShaderHashKey(mod);
    if (hashKey && proc && proc.wgslPackCache && typeof proc.wgslPackCache.getWgsl === 'function') {
      try {
        const packSrc =
          (stageName && proc.wgslPackCache.getWgsl(hashKey, stageName)) ||
          proc.wgslPackCache.getWgsl(hashKey);
        if (typeof packSrc === 'string' && packSrc.length > 0) return packSrc;
      } catch (_) {
        // Non-fatal: fall through to reflection or empty source.
      }
    }
    return '';
  }

  function resolveStageReflectionForModule(proc, mod, stageName = null, shaderId = 0) {
    if (!mod) return null;
    if (mod.reflection && typeof mod.reflection === 'object') return mod.reflection;
    if (!proc) return null;
    if (typeof proc._resolveShaderReflection === 'function') {
      try {
        const direct = proc._resolveShaderReflection(shaderId || 0, mod, stageName);
        if (direct && typeof direct === 'object') return direct;
      } catch (_) {
        // Non-fatal.
      }
    }
    const reg = proc.reflectionRegistry;
    if (!reg || typeof reg !== 'object') return null;
    const hashKey = resolveShaderHashKey(mod);
    if (!hashKey) return null;
    try {
      if (typeof reg.getStageReflection === 'function') return reg.getStageReflection(hashKey) || null;
      if (typeof reg.getStage === 'function') return reg.getStage(hashKey) || null;
      if (typeof reg.getShaderReflection === 'function') return reg.getShaderReflection(hashKey) || null;
    } catch (_) {
      return null;
    }
    return null;
  }

  function extractReflectionBindingsByGroup(stageReflections) {
    if (!Array.isArray(stageReflections) || stageReflections.length === 0) return null;
    let sawSchema = false;
    const byGroupMap = new Map();
    const setVis = (o, v) => { if (v > 0) Object.defineProperty(o, 'visibility', { value: v, enumerable: false, configurable: true, writable: true }); return o; };
    const stageVisBit = (s) => (s === 'vertex' || s === 'vs' ? 1 : s === 'fragment' || s === 'fs' || s === 'ps' || s === 'pixel' ? 2 : s === 'compute' || s === 'cs' ? 4 : 0);
    const addEntry = (gIdx, entry, vis) => {
      if (!entry || !Number.isInteger(entry.binding)) return;
      if (vis > 0) setVis(entry, ((entry.visibility || 0) | vis) >>> 0);
      let gMap = byGroupMap.get(gIdx);
      if (!gMap) { gMap = new Map(); byGroupMap.set(gIdx, gMap); }
      const existing = gMap.get(entry.binding);
      if (!existing) { gMap.set(entry.binding, entry); return; }
      const maxMin = Math.max(extractBindingMinSize(existing), extractBindingMinSize(entry));
      const mergedVis = (((existing.visibility || 0) | (entry.visibility || 0)) >>> 0);
      const base = existing.kind === 'read-only-storage' && entry.kind === 'storage' ? entry : existing;
      const needsMin = maxMin > extractBindingMinSize(base);
      const needsVis = mergedVis !== 0 && base.visibility !== mergedVis;
      if (needsMin || needsVis) {
        const next = { ...base };
        if (needsMin) next.minBindingSize = maxMin;
        setVis(next, mergedVis || base.visibility || 0);
        gMap.set(entry.binding, next);
      } else if (base !== existing) {
        gMap.set(entry.binding, base);
      }
    };
    for (let si = 0; si < stageReflections.length; si += 1) {
      const stageRefl = stageReflections[si];
      if (!stageRefl || typeof stageRefl !== 'object') continue;
      const defaultStageVis = typeof stageRefl.stage === 'string' ? stageVisBit(stageRefl.stage.toLowerCase()) : 0;
      const groupLists =
        (Array.isArray(stageRefl.bindGroupLayouts) && stageRefl.bindGroupLayouts) ||
        (Array.isArray(stageRefl.groupLayouts) && stageRefl.groupLayouts) ||
        (Array.isArray(stageRefl.group_layouts) && stageRefl.group_layouts) ||
        null;
      if (groupLists) {
        sawSchema = true;
        for (let i = 0; i < groupLists.length; i += 1) {
          const item = groupLists[i];
          const gIdx = item && typeof item === 'object' && Number.isInteger(item.group) ? item.group : i;
          const entries = Array.isArray(item) ? item : item && Array.isArray(item.entries) ? item.entries : null;
          if (!entries) continue;
          for (let j = 0; j < entries.length; j += 1) {
            const le = entries[j];
            if (!le || !Number.isInteger(le.binding)) continue;
            const leVis = (typeof le.visibility === 'number' && le.visibility > 0 ? le.visibility : defaultStageVis) >>> 0;
            if (le.buffer) {
              const bType = le.buffer.type || 'uniform';
              const e = { binding: le.binding, kind: bType === 'storage' || bType === 'read-only-storage' ? bType : 'uniform' };
              const minSz = extractBindingMinSize(le);
              if (minSz > 0) e.minBindingSize = minSz;
              addEntry(gIdx, e, leVis);
            } else if (le.storageTexture) {
              addEntry(gIdx, {
                binding: le.binding,
                kind: 'storage-texture',
                storageFormat: le.storageTexture.format || 'rgba8unorm',
                viewDimension: le.storageTexture.viewDimension || '2d',
                storageAccess: le.storageTexture.access || 'write-only',
              }, leVis);
            } else if (le.texture) {
              addEntry(gIdx, {
                binding: le.binding,
                kind: 'texture',
                sampleType: le.texture.sampleType || 'float',
                viewDimension: le.texture.viewDimension || '2d',
                multisampled: Boolean(le.texture.multisampled),
              }, leVis);
            } else if (le.sampler) {
              addEntry(gIdx, { binding: le.binding, kind: 'sampler', comparison: le.sampler.type === 'comparison' }, leVis);
            }
          }
        }
      }
      if (Array.isArray(stageRefl.bindings)) {
        sawSchema = true;
        for (let i = 0; i < stageRefl.bindings.length; i += 1) {
          const b = stageRefl.bindings[i];
          if (!b || !Number.isInteger(b.binding)) continue;
          const gIdx = Number.isInteger(b.group) ? b.group : 0;
          const rawKind = typeof b.kind === 'string' ? b.kind.toLowerCase() : '';
          let kind = null;
          if (rawKind === 'uniform' || rawKind === 'uniform_buffer') kind = 'uniform';
          else if (rawKind === 'storage' || rawKind === 'storage_buffer') kind = 'storage';
          else if (rawKind === 'read-only-storage' || rawKind === 'read_only_storage') kind = 'read-only-storage';
          else if (rawKind === 'sampler' || rawKind === 'comparison_sampler') kind = 'sampler';
          else if (rawKind === 'storage-texture' || rawKind === 'storage_texture') kind = 'storage-texture';
          else if (rawKind === 'texture' || rawKind === 'sampled_texture' || rawKind === 'depth_texture') kind = 'texture';
          if (!kind) continue;
          const e = { binding: b.binding, kind };
          const bVis = (typeof b.visibility === 'number' && b.visibility > 0 ? b.visibility : defaultStageVis) >>> 0;
          const minSz = extractBindingMinSize(b);
          if (minSz > 0) e.minBindingSize = minSz;
          if (kind === 'sampler') e.comparison = Boolean(b.comparison || rawKind === 'comparison_sampler');
          if (kind === 'texture') {
            if (b.sampleType || b.sample_type) e.sampleType = b.sampleType || b.sample_type;
            if (b.viewDimension || b.view_dimension) e.viewDimension = b.viewDimension || b.view_dimension;
            if (b.multisampled) e.multisampled = true;
          }
          if (kind === 'storage-texture') {
            if (b.storageFormat || b.storage_format || b.format) {
              e.storageFormat = b.storageFormat || b.storage_format || b.format;
            }
            if (b.viewDimension || b.view_dimension) e.viewDimension = b.viewDimension || b.view_dimension;
            if (b.storageAccess || b.access) e.storageAccess = b.storageAccess || b.access;
          }
          addEntry(gIdx, e, bVis);
        }
      }
    }
    if (!sawSchema) return null;
    const out = new Map();
    for (const [gIdx, gMap] of byGroupMap.entries()) {
      out.set(gIdx, Array.from(gMap.values()).sort((a, b) => a.binding - b.binding));
    }
    return out;
  }

  function resolvePipelineMetaRecord(handler, isCompute, pipelineId) {
    if (!handler || !pipelineId) return null;
    if (isCompute) {
      return (handler.computePipelineMeta && handler.computePipelineMeta.get(pipelineId)) || null;
    }
    const proc = handler.processor || null;
    return (
      (handler.renderPipelineAutoLayoutMeta && handler.renderPipelineAutoLayoutMeta.get(pipelineId)) ||
      (proc && proc._pipelineMeta && proc._pipelineMeta.get(pipelineId)) ||
      null
    );
  }

  function mergeMetaMinSizesIntoBindings(bindings, metaBindings) {
    if (!Array.isArray(bindings) || bindings.length === 0) return bindings;
    if (!Array.isArray(metaBindings) || metaBindings.length === 0) return bindings;
    let mutated = false;
    let out = null;
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (!b || (b.kind !== 'uniform' && b.kind !== 'storage' && b.kind !== 'read-only-storage')) {
        continue;
      }
      let metaMin = 0;
      for (let j = 0; j < metaBindings.length; j += 1) {
        const mb = metaBindings[j];
        if (mb && mb.binding === b.binding) {
          const m = extractBindingMinSize(mb);
          if (m > metaMin) metaMin = m;
        }
      }
      const curMin = extractBindingMinSize(b);
      if (metaMin > curMin) {
        if (!out) out = bindings.slice();
        out[i] = cloneBindingWithVisibility(b, metaMin, 0);
        mutated = true;
      }
    }
    return mutated ? out : bindings;
  }

  function resolvePipelineWgslBindingsForGroup(handler, isCompute, pipelineId, groupIndex) {
    if (!handler || !pipelineId || !Number.isInteger(groupIndex) || groupIndex < 0) return null;
    const proc = handler.processor || null;
    const meta = resolvePipelineMetaRecord(handler, isCompute, pipelineId);
    if (meta && meta._wgslBindingsByGroup instanceof Map) {
      return meta._wgslBindingsByGroup.get(groupIndex) || EMPTY_DYNAMIC_OFFSETS;
    }
    const pc = getPipelineCodec();
    const shaderModules = proc && proc.shaderModules;
    if (!shaderModules) {
      return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
        ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, null, null)
        : null;
    }
    const wgslSources = [];
    const stageReflections = [];
    let mergedByGroup = null;
    let maxReachableGroup = -1;
    let hadDeadDeclsByGroup = null;
    let resolvedFromSource = false;

    const isUsableWgslSource = (src) =>
      typeof src === 'string' && src.length > 0 && src.trim() !== '@group(0) // compacted';
    const mergeGroupMapInto = (targetMap, srcMap, stageVis = 0) => {
      if (!srcMap) return;
      for (const [gIdx, rawList] of srcMap.entries()) {
        if (!Array.isArray(rawList) || rawList.length === 0) continue;
        if (gIdx > maxReachableGroup) maxReachableGroup = gIdx;
        const list = stageVis > 0 ? withStageVisibility(rawList, stageVis) : rawList;
        const prev = targetMap.get(gIdx);
        targetMap.set(gIdx, prev ? mergeReachableBindingLists(prev, list) : list);
      }
    };

    if (isCompute) {
      const csId = meta && meta.csId ? meta.csId : 0;
      const csMod = csId ? shaderModules.get(csId) : null;
      const csRefl = resolveStageReflectionForModule(proc, csMod, 'compute', csId);
      if (csRefl) stageReflections.push(csRefl);
      const csPreParsed =
        csMod &&
        !csMod._interstageCode &&
        csMod._parsedWgslBindings &&
        csMod._parsedWgslBindings.byGroup instanceof Map
          ? csMod._parsedWgslBindings
          : null;
      if (csPreParsed) {
        mergedByGroup = new Map();
        mergeGroupMapInto(mergedByGroup, csPreParsed.byGroup, 4);
        if (typeof csPreParsed.maxReachableGroup === 'number' && csPreParsed.maxReachableGroup > maxReachableGroup) {
          maxReachableGroup = csPreParsed.maxReachableGroup;
        }
        hadDeadDeclsByGroup = csPreParsed.hadDeadDeclsByGroup || null;
        resolvedFromSource = true;
      } else {
        const rawCsSrc = resolveShaderSourceForModule(pc, csMod, proc, 'compute');
        const csSrc = isUsableWgslSource(rawCsSrc) ? rawCsSrc : '';
        if (csSrc && !(csMod && csMod._wasCompacted && meta && meta.wgslBindingsByGroup instanceof Map)) {
          wgslSources.push(csSrc);
          const csEntryPoint = (meta && meta.entryPoint) || null;
          const parsed = parseWgslStaticReachableBindings(csSrc, 'compute', csEntryPoint);
          mergedByGroup = new Map();
          mergeGroupMapInto(mergedByGroup, parsed.byGroup, 4);
          maxReachableGroup = parsed.maxReachableGroup;
          hadDeadDeclsByGroup = parsed.hadDeadDeclsByGroup;
          resolvedFromSource = true;
        } else if (meta && meta.wgslBindingsByGroup instanceof Map) {
          mergedByGroup = new Map();
          mergeGroupMapInto(mergedByGroup, meta.wgslBindingsByGroup, 4);
          if (typeof meta.wgslMaxReachableGroup === 'number' && meta.wgslMaxReachableGroup > maxReachableGroup) {
            maxReachableGroup = meta.wgslMaxReachableGroup;
          }
          hadDeadDeclsByGroup = meta.wgslHadDeadDeclsByGroup || null;
          resolvedFromSource = true;
        } else {
          const reflMap = stageReflections.length > 0 ? extractReflectionBindingsByGroup(stageReflections) : null;
          if (reflMap) {
            mergedByGroup = new Map();
            mergeGroupMapInto(mergedByGroup, reflMap);
          }
          if (meta && Array.isArray(meta.wgslBindings) && meta.wgslBindings.length > 0) {
            if (!mergedByGroup) mergedByGroup = new Map();
            const prev0 = mergedByGroup.get(0);
            mergedByGroup.set(0, prev0 ? mergeReachableBindingLists(prev0, meta.wgslBindings) : meta.wgslBindings);
            if (maxReachableGroup < 0) maxReachableGroup = 0;
          }
          if (mergedByGroup) {
            resolvedFromSource = true;
          }
        }
      }
      if (!mergedByGroup) {
        return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
          ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, stageReflections, null)
          : null;
      }
    } else {
      const pMeta = proc && proc._pipelineMeta ? proc._pipelineMeta.get(pipelineId) || null : null;
      const vsId = (pMeta && pMeta.vsShaderId) || (meta && meta.vsId) || 0;
      const fsId = (pMeta && pMeta.fsShaderId) || (meta && meta.fsId) || 0;
      const vsMod = vsId ? shaderModules.get(vsId) : null;
      const fsMod = fsId ? shaderModules.get(fsId) : null;
      const vsPreParsed =
        vsMod &&
        !vsMod._interstageCode &&
        vsMod._parsedWgslBindings &&
        vsMod._parsedWgslBindings.byGroup instanceof Map
          ? vsMod._parsedWgslBindings
          : null;
      const fsPreParsed =
        fsMod &&
        !fsMod._interstageCode &&
        fsMod._parsedWgslBindings &&
        fsMod._parsedWgslBindings.byGroup instanceof Map
          ? fsMod._parsedWgslBindings
          : null;
      const rawVsSrc = vsPreParsed ? '' : resolveShaderSourceForModule(pc, vsMod, proc, 'vertex');
      const rawFsSrc = fsPreParsed ? '' : resolveShaderSourceForModule(pc, fsMod, proc, 'fragment');
      const vsSrc = isUsableWgslSource(rawVsSrc) ? rawVsSrc : '';
      const fsSrc = isUsableWgslSource(rawFsSrc) ? rawFsSrc : '';
      const vsRefl = resolveStageReflectionForModule(proc, vsMod, 'vertex', vsId);
      const fsRefl = resolveStageReflectionForModule(proc, fsMod, 'fragment', fsId);
      if (vsRefl) stageReflections.push(vsRefl);
      if (fsRefl) stageReflections.push(fsRefl);

      const hasVs = vsId !== 0;
      const hasFs = fsId !== 0;
      const missingActiveStageSrc = (hasVs && !vsSrc && !vsPreParsed) || (hasFs && !fsSrc && !fsPreParsed);

      if (vsPreParsed || fsPreParsed || vsSrc || fsSrc || stageReflections.length > 0) {
        if (vsSrc) wgslSources.push(vsSrc);
        if (fsSrc) wgslSources.push(fsSrc);
        const vsEp = (pMeta && pMeta.vsEntryPoint) || (meta && meta.vsEntryPoint) || null;
        const fsEp = (pMeta && pMeta.fsEntryPoint) || (meta && meta.fsEntryPoint) || null;
        mergedByGroup = new Map();
        hadDeadDeclsByGroup = new Set();

        if (vsPreParsed) {
          if (typeof vsPreParsed.maxReachableGroup === 'number' && vsPreParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = vsPreParsed.maxReachableGroup;
          }
          if (vsPreParsed.hadDeadDeclsByGroup) {
            for (const dg of vsPreParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          }
          mergeGroupMapInto(mergedByGroup, vsPreParsed.byGroup, 1);
        } else if (vsSrc) {
          const vsParsed = parseWgslStaticReachableBindings(vsSrc, 'vertex', vsEp);
          if (vsParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = vsParsed.maxReachableGroup;
          }
          for (const dg of vsParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          mergeGroupMapInto(mergedByGroup, vsParsed.byGroup, 1);
        } else if (hasVs && vsRefl) {
          mergeGroupMapInto(mergedByGroup, extractReflectionBindingsByGroup([vsRefl]), 1);
        }

        if (fsPreParsed) {
          if (typeof fsPreParsed.maxReachableGroup === 'number' && fsPreParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = fsPreParsed.maxReachableGroup;
          }
          if (fsPreParsed.hadDeadDeclsByGroup) {
            for (const dg of fsPreParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          }
          mergeGroupMapInto(mergedByGroup, fsPreParsed.byGroup, 2);
        } else if (fsSrc) {
          const fsParsed = parseWgslStaticReachableBindings(fsSrc, 'fragment', fsEp);
          if (fsParsed.maxReachableGroup > maxReachableGroup) {
            maxReachableGroup = fsParsed.maxReachableGroup;
          }
          for (const dg of fsParsed.hadDeadDeclsByGroup) hadDeadDeclsByGroup.add(dg);
          mergeGroupMapInto(mergedByGroup, fsParsed.byGroup, 2);
        } else if (hasFs && fsRefl) {
          mergeGroupMapInto(mergedByGroup, extractReflectionBindingsByGroup([fsRefl]), 2);
        }

        // If any active stage's WGSL source was evicted from ShaderModuleLru or destroyed after
        // pipeline creation, preserve the group-0 bindings captured at CreateRenderPipeline2 time
        // so we never create an empty entries:[] bind group against a non-empty auto BGL (#2419).
        if (
          missingActiveStageSrc &&
          meta &&
          Array.isArray(meta.wgslBindings) &&
          meta.wgslBindings.length > 0
        ) {
          const prev0 = mergedByGroup.get(0);
          mergedByGroup.set(
            0,
            prev0 ? mergeReachableBindingLists(prev0, meta.wgslBindings) : meta.wgslBindings
          );
          if (maxReachableGroup < 0) maxReachableGroup = 0;
        }
        resolvedFromSource = !missingActiveStageSrc || stageReflections.length > 0;
      }
      if (!mergedByGroup) {
        return groupIndex === 0 && meta && Array.isArray(meta.wgslBindings)
          ? fillGroupRemapMinBindingSizes(meta.wgslBindings, 0, stageReflections, null)
          : null;
      }
    }

    const filledByGroup = new Map();
    if (mergedByGroup) {
      for (const [gIdx, list] of mergedByGroup.entries()) {
        let filled = fillGroupRemapMinBindingSizes(list, gIdx, stageReflections, wgslSources);
        if (gIdx === 0 && meta && Array.isArray(meta.wgslBindings) && meta.wgslBindings.length > 0) {
          filled = mergeMetaMinSizesIntoBindings(filled, meta.wgslBindings);
        }
        filledByGroup.set(gIdx, filled);
      }
    }
    if (meta && typeof meta === 'object') {
      meta._wgslBindingsByGroup = filledByGroup;
      meta._wgslBindingsFromSource = resolvedFromSource;
      meta._wgslMaxReachableGroup = maxReachableGroup;
      meta._wgslHadDeadDeclsByGroup = hadDeadDeclsByGroup;
    }
    return filledByGroup.get(groupIndex) || EMPTY_DYNAMIC_OFFSETS;
  }

  function synthesizeWgslBindingsFromAutoBgl(autoBgl, available, allowAvailableFallback = true) {
    if (autoBgl && Array.isArray(autoBgl.entries)) {
      // Explicit autoBgl.entries is authoritative (including an empty [] layout — never fall
      // through to `available` and inject dead bindings that aren't in the BGL!).
      if (autoBgl.entries.length === 0) return EMPTY_DYNAMIC_OFFSETS;
      const out = [];
      for (let i = 0; i < autoBgl.entries.length; i += 1) {
        const le = autoBgl.entries[i];
        if (!le || !Number.isInteger(le.binding)) continue;
        let entry = null;
        if (le.buffer) {
          const bType = le.buffer.type || 'uniform';
          entry = {
            binding: le.binding,
            kind:
              bType === 'storage' || bType === 'read-only-storage' ? bType : 'uniform',
          };
          const minSz = extractBindingMinSize(le);
          if (minSz > 0) entry.minBindingSize = minSz;
        } else if (le.storageTexture) {
          entry = {
            binding: le.binding,
            kind: 'storage-texture',
            storageFormat: le.storageTexture.format || 'rgba8unorm',
            viewDimension: le.storageTexture.viewDimension || '2d',
            access: le.storageTexture.access || 'write-only',
          };
        } else if (le.texture) {
          entry = {
            binding: le.binding,
            kind: 'texture',
            sampleType: le.texture.sampleType || 'float',
            viewDimension: le.texture.viewDimension || '2d',
            multisampled: Boolean(le.texture.multisampled),
          };
        } else if (le.sampler) {
          entry = {
            binding: le.binding,
            kind: 'sampler',
            comparison: le.sampler.type === 'comparison',
          };
        }
        if (entry) {
          if (typeof le.visibility === 'number' && le.visibility > 0) attachBindingVisibility(entry, le.visibility);
          out.push(entry);
        }
      }
      return out;
    }
    if (allowAvailableFallback && Array.isArray(available) && available.length > 0) {
      const out = [];
      for (let i = 0; i < available.length; i += 1) {
        const r = available[i];
        if (!r || !Number.isInteger(r.binding) || !r.kind) continue;
        const entry = { binding: r.binding, kind: r.kind };
        const minSz = extractBindingMinSize(r);
        if (minSz > 0) entry.minBindingSize = minSz;
        if (r.kind === 'sampler') entry.comparison = Boolean(r.comparison);
        if (r.kind === 'texture') {
          entry.viewDimension = r.viewDimension || '2d';
          entry.multisampled = Boolean(r.multisampled);
        }
        if (r.kind === 'storage-texture') {
          entry.viewDimension = r.viewDimension || '2d';
          if (r.textureFormat) entry.storageFormat = r.textureFormat;
        }
        out.push(entry);
      }
      if (out.length > 0) return out;
    }
    return null;
  }

  // Filters `bindings` against an auto-layout BGL when `autoBgl.entries` is introspectable,
  // dropping any binding not present in the BGL and raising `minBindingSize` to match the BGL.
  function refineBindingsAgainstAutoBgl(bindings, autoBgl) {
    if (!Array.isArray(bindings) || !autoBgl || !Array.isArray(autoBgl.entries)) {
      return bindings;
    }
    if (autoBgl.entries.length === 0) return EMPTY_DYNAMIC_OFFSETS;
    let out = null;
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (!b || !Number.isInteger(b.binding)) {
        if (!out) out = bindings.slice(0, i);
        continue;
      }
      let matchLe = null;
      for (let j = 0; j < autoBgl.entries.length; j += 1) {
        const le = autoBgl.entries[j];
        if (le && le.binding === b.binding) {
          matchLe = le;
          break;
        }
      }
      if (!matchLe) {
        if (!out) out = bindings.slice(0, i);
        continue;
      }
      let eff = b;
      const bglVis = typeof matchLe.visibility === 'number' && matchLe.visibility > 0 ? matchLe.visibility >>> 0 : 0;
      const bglMin =
        b.kind === 'uniform' || b.kind === 'storage' || b.kind === 'read-only-storage'
          ? extractBindingMinSize(matchLe)
          : 0;
      const needsMin = bglMin > extractBindingMinSize(b);
      const needsVis = bglVis > 0 && bglVis !== (b.visibility || 0);
      if (needsMin || needsVis) {
        eff = cloneBindingWithVisibility(b, needsMin ? bglMin : 0, 0);
        if (bglVis > 0) attachBindingVisibility(eff, bglVis);
        if (!out) out = bindings.slice(0, i);
      }
      if (out) out.push(eff);
    }
    return out || bindings;
  }

  // Folds r's dynamic offset into a static { buffer, offset, size } binding, clamped so that
  // offset + size never exceeds the GPUBuffer size, and widens or zero-pads undersized CBVs/storage
  // buffers to satisfy the WGSL binding's `minBindingSize`; an unrecoverable OOB offset binds a dummy.
  function remapBufferResourceWithDynamicOffset(handler, r, b, dynOffsets, effectiveBgId) {
    const base = r.resource;
    if (!base || !base.buffer || base.buffer.destroyed === true) {
      handler._remapLastUsedDummy = true;
      return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
    }
    const dIdx = r && r.hasDynamicOffset ? r.dynamicOffsetIndex : -1;
    const dyn =
      Number.isInteger(dIdx) && dIdx >= 0 && dIdx < dynOffsets.length ? dynOffsets[dIdx] : 0;
    const isUniform = b.kind === 'uniform';
    const rawMinBinding = extractBindingMinSize(b);
    const neededMin =
      rawMinBinding > 0
        ? isUniform
          ? rawMinBinding
          : Math.ceil(rawMinBinding / 4) * 4
        : 0;
    const cachedLimits = getCachedDeviceBufferLimits(handler);
    const maxBindingSize = isUniform
      ? cachedLimits.maxUniformBindingSize
      : cachedLimits.maxStorageBindingSize;
    const effectiveOffset = (Number(base.offset) || 0) + (dyn > 0 ? dyn : 0);
    const explicitAlign = isUniform
      ? cachedLimits.explicitUniformAlign
      : cachedLimits.explicitStorageAlign;
    if (effectiveOffset > 0 && explicitAlign > 1 && effectiveOffset % explicitAlign !== 0) {
      handler.telemetry.dynamicOffsetClamps += 1;
      handler._recordTelemetryWarningOnce(
        `remap-dyn-offset-unaligned:${effectiveBgId}:${r.binding}:${explicitAlign}`,
        `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} offset ${effectiveOffset} not aligned to ${explicitAlign}B; using dummy buffer`
      );
      handler._remapLastUsedDummy = true;
      return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
    }
    const procBufMeta =
      Number.isInteger(r.bufferId) &&
      r.bufferId > 0 &&
      handler.processor &&
      handler.processor._bufferMeta &&
      typeof handler.processor._bufferMeta.get === 'function'
        ? handler.processor._bufferMeta.get(r.bufferId)
        : null;
    const bufferSize =
      base.buffer && typeof base.buffer.size === 'number' && Number.isFinite(base.buffer.size) && base.buffer.size > 0
        ? base.buffer.size
        : typeof r.bufferSize === 'number' && Number.isFinite(r.bufferSize) && r.bufferSize > 0
          ? r.bufferSize
          : procBufMeta && typeof procBufMeta.byteSize === 'number' && procBufMeta.byteSize > 0
            ? procBufMeta.byteSize
            : base.buffer &&
                base.buffer.desc &&
                typeof base.buffer.desc.size === 'number' &&
                base.buffer.desc.size > 0
              ? base.buffer.desc.size
              : null;
    let size = typeof base.size === 'number' && base.size > 0 ? base.size : null;
    if (dyn <= 0) {
      const boundSize =
        size !== null ? size : bufferSize !== null ? bufferSize - effectiveOffset : null;
      const needsClamp = boundSize !== null && boundSize > maxBindingSize;
      const needsStorageAlign =
        !isUniform && boundSize !== null && (boundSize < 4 || boundSize % 4 !== 0);
      const needsMinSizeFix = neededMin > 0 && boundSize !== null && boundSize < neededMin;
      if (!needsClamp && !needsStorageAlign && !needsMinSizeFix) return base;
    }
    let remaining = null;
    if (bufferSize !== null) {
      if (effectiveOffset >= bufferSize) {
        handler.telemetry.dynamicOffsetClamps += 1;
        handler._recordTelemetryWarningOnce(
          `remap-dyn-offset-oob:${effectiveBgId}:${r.binding}`,
          `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} dynamic offset ${dyn} exceeds buffer size ${bufferSize}; using dummy buffer`
        );
        handler._remapLastUsedDummy = true;
        return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
      }
      remaining = bufferSize - effectiveOffset;
      if (size !== null && size > remaining) {
        size = remaining;
        handler.telemetry.dynamicOffsetClamps += 1;
        handler._recordTelemetryWarningOnce(
          `remap-dyn-offset-clamp:${effectiveBgId}:${r.binding}`,
          `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} size clamped to ${remaining} at dynamic offset ${dyn}`
        );
      }
      const effBound = size !== null ? size : remaining;
      if (effBound > maxBindingSize) {
        size = isUniform ? maxBindingSize : Math.floor(maxBindingSize / 4) * 4;
      }
      if (!isUniform) {
        const storageBound = size !== null ? size : remaining;
        if (storageBound < 4 && neededMin <= 0) {
          handler._remapLastUsedDummy = true;
          return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
        }
        if (storageBound >= 4 && storageBound % 4 !== 0) {
          size = Math.floor(storageBound / 4) * 4;
        }
      }
    } else if (size !== null && size > maxBindingSize) {
      size = isUniform ? maxBindingSize : Math.floor(maxBindingSize / 4) * 4;
    }

    if (neededMin > 0) {
      const currentBound = size !== null ? size : remaining;
      if (currentBound !== null && currentBound < neededMin) {
        if (remaining !== null && remaining >= neededMin && neededMin <= maxBindingSize) {
          size = neededMin;
          handler._recordTelemetryWarningOnce(
            `remap-buffer-widen:${effectiveBgId}:${r.binding}:${neededMin}`,
            `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} size widened from ${currentBound}B to minBindingSize ${neededMin}B`
          );
        } else {
          const copyable = remaining !== null ? Math.min(currentBound, remaining) : currentBound;
          const srcBufId =
            typeof r.bufferId === 'number' && r.bufferId > 0
              ? r.bufferId
              : typeof r.resourceId === 'number' && r.resourceId > 0
                ? r.resourceId
                : 0;
          const paddedBuf =
            neededMin <= maxBindingSize
              ? acquireZeroPaddedBufferCopy(
                  handler,
                  srcBufId,
                  base.buffer,
                  r.bufferUsage,
                  effectiveOffset,
                  copyable,
                  neededMin
                )
              : null;
          if (paddedBuf) {
            if (dyn > 0) handler.telemetry.dynamicOffsetRemaps += 1;
            handler.telemetry.undersizedBufferZeroPads =
              (handler.telemetry.undersizedBufferZeroPads || 0) + 1;
            handler._remapLastUsedZeroPad = true;
            handler._recordTelemetryWarningOnce(
              `remap-buffer-zeropad:${effectiveBgId}:${r.binding}:${neededMin}`,
              `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} copied ${copyable}B into zero-padded ${neededMin}B buffer`
            );
            return { buffer: paddedBuf, offset: 0, size: neededMin };
          }
          countBindGroupFallback(handler, 'remap_buffer_undersized');
          handler._remapLastUsedDummy = true;
          handler._recordTelemetryWarningOnce(
            `remap-buffer-undersized:${effectiveBgId}:${r.binding}:${neededMin}`,
            `auto-layout remap: bind group ${effectiveBgId} binding ${r.binding} buffer (${currentBound}B) smaller than minBindingSize ${neededMin}B; using dummy buffer`
          );
          return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
        }
      }
    }

    if (!isUniform) {
      const finalStorageBound = size !== null ? size : remaining;
      if (finalStorageBound !== null && finalStorageBound < 4) {
        handler._remapLastUsedDummy = true;
        return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
      }
    }

    if (dyn > 0) handler.telemetry.dynamicOffsetRemaps += 1;
    const folded = { buffer: base.buffer, offset: effectiveOffset };
    if (size !== null) folded.size = size;
    return folded;
  }

  function recordRemapDepResourceId(deps, rid) {
    if (!deps || !Number.isInteger(rid) || rid <= 0) return;
    if (deps.resourceIds === null) {
      deps.resourceIds = [rid];
    } else if (deps.resourceIds.indexOf(rid) === -1) {
      deps.resourceIds.push(rid);
    }
  }

  function recordRemapBoundExtraObject(deps, boundRes) {
    if (!deps || !boundRes || typeof boundRes !== 'object') return;
    const obj = boundRes.buffer ? boundRes.buffer : boundRes;
    if (!obj || typeof obj !== 'object') return;
    if (deps.extraObjs === null) {
      deps.extraObjs = [obj];
    } else if (deps.extraObjs.indexOf(obj) === -1) {
      deps.extraObjs.push(obj);
    }
  }

  function recordRemapTextureDep(deps, texId, texObj) {
    if (!deps || !Number.isInteger(texId) || texId <= 0 || !texObj) return;
    recordRemapDepResourceId(deps, texId);
    if (deps.texIds === null) {
      deps.texIds = [texId];
      deps.texObjs = [texObj];
    } else if (deps.texIds.indexOf(texId) === -1) {
      deps.texIds.push(texId);
      deps.texObjs.push(texObj);
    }
  }

  function recordRemapBufferDep(deps, bufId, bufObj) {
    if (!deps || !Number.isInteger(bufId) || bufId <= 0 || !bufObj) return;
    recordRemapDepResourceId(deps, bufId);
    if (deps.bufIds === null) {
      deps.bufIds = [bufId];
      deps.bufObjs = [bufObj];
    } else if (deps.bufIds.indexOf(bufId) === -1) {
      deps.bufIds.push(bufId);
      deps.bufObjs.push(bufObj);
    }
  }

  function recordRemapSamplerDep(deps, smpId, smpObj) {
    if (!deps || !Number.isInteger(smpId) || smpId <= 0 || !smpObj) return;
    recordRemapDepResourceId(deps, smpId);
    if (deps.smpIds === null) {
      deps.smpIds = [smpId];
      deps.smpObjs = [smpObj];
    } else if (deps.smpIds.indexOf(smpId) === -1) {
      deps.smpIds.push(smpId);
      deps.smpObjs.push(smpObj);
    }
  }

  function isSampleTypeMismatchDummyEntry(r) {
    if (!r || !r.isDummy || r.kind !== 'texture') return false;
    if (r.sampleTypeMismatch === true) {
      return Boolean(r.sampleTypeMismatchFormat || r.textureFormat);
    }
    if (r.sampleTypeMismatchType === 'uint' || r.sampleTypeMismatchType === 'sint') {
      return Boolean(r.sampleTypeMismatchFormat || r.textureFormat);
    }
    if (
      r.textureFormat &&
      Number.isInteger(r.planeTextureId) &&
      r.planeTextureId > 0 &&
      classifyIntegerTextureSampleType(r.textureFormat) !== null
    ) {
      return true;
    }
    return false;
  }

  function remapPickResourceForBinding(
    handler,
    b,
    available,
    usedIndices,
    dynOffsets,
    effectiveBgId,
    preferExactBinding = false
  ) {
    const guards = getLayoutGuards();
    const proc = handler.processor || null;
    const activeDeps = handler._activeRemapDeps || null;
    let rejectedUnfixableViewDimKind = null;
    let rejectedIntCandIdx = -1;
    let rejectedIntCandFormat = null;
    let rejectedIntCandSampleType = null;
    let exactIdx = -1;
    if (preferExactBinding && Number.isInteger(b.binding)) {
      for (let k = 0; k < available.length; k += 1) {
        if (!usedIndices.has(k) && available[k] && available[k].binding === b.binding) {
          exactIdx = k;
          break;
        }
      }
    }
    const scanLen = available.length;
    for (let pass = 0; pass < 2; pass += 1) {
      for (let step = 0; step < scanLen; step += 1) {
        let i;
        if (exactIdx >= 0) {
          if (step === 0) i = exactIdx;
          else i = step <= exactIdx ? step - 1 : step;
        } else {
          i = step;
        }
        if (usedIndices.has(i)) continue;
        const r = available[i];
        if (!r) continue;
        if (r.isDummy) {
          if (
            pass === 0 &&
            b.kind === 'texture' &&
            rejectedIntCandIdx < 0 &&
            isSampleTypeMismatchDummyEntry(r)
          ) {
            const expSt = (b && b.sampleType) || 'float';
            if (expSt !== 'uint' && expSt !== 'sint' && expSt !== 'depth') {
              const expectedDim = b.viewDimension || '2d';
              const candViewDim =
                r.viewDimension || (r.resource && r.resource.viewDesc && r.resource.viewDesc.dimension) || null;
              const usageOk =
                r.textureUsage === null ||
                r.textureUsage === undefined ||
                (r.textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) !== 0;
              const dimOk = !candViewDim || candViewDim === expectedDim;
              const msOk =
                r.multisampled === undefined ||
                r.multisampled === null ||
                Boolean(r.multisampled) === Boolean(b.multisampled);
              if (usageOk && dimOk && msOk) {
                const rawFmt = r.sampleTypeMismatchFormat || r.textureFormat;
                const candAspect = (r.viewDesc && r.viewDesc.aspect) || 'all';
                const effFmt = resolveEffectiveViewFormat(rawFmt, candAspect);
                const intSt = r.sampleTypeMismatchType || classifyIntegerTextureSampleType(effFmt);
                if (intSt) {
                  rejectedIntCandIdx = i;
                  rejectedIntCandFormat = effFmt;
                  rejectedIntCandSampleType = intSt;
                }
              }
            }
          }
          continue;
        }
        if (!r.resource || r.resource.destroyed === true) continue;
        if (isMarkedDestroyedObject(handler, r.resource)) continue;
        if (b.kind === 'uniform') {
          if (
            !isBufferBindingResource(r.resource) ||
            r.resource.buffer.destroyed === true ||
            isMarkedDestroyedObject(handler, r.resource.buffer)
          ) {
            continue;
          }
          const isBuf =
            r.kind === 'uniform' || r.kind === 'storage' || r.kind === 'read-only-storage';
          if (!isBuf) continue;
          if (pass === 0 && r.kind !== 'uniform') continue;
          if (r.bufferUsage !== null && r.bufferUsage !== undefined) {
            if ((r.bufferUsage & GPU_BUFFER_USAGE_UNIFORM) === 0) continue;
          } else if (r.kind !== 'uniform') {
            continue;
          }
          let bufCand = r;
          let liveBufForDep = r.bufferObj || r.resource.buffer;
          if (Number.isInteger(r.bufferId) && r.bufferId > 0 && proc && proc.buffers) {
            const liveBuf = proc.buffers.get(r.bufferId);
            if (!liveBuf || liveBuf.destroyed === true) continue;
            if (r.bufferObj && liveBuf !== r.bufferObj) {
              // Buffer ID was recreated with a new GPUBuffer; bind the new live buffer.
              const newRes = { buffer: liveBuf, offset: r.resource.offset || 0 };
              if (typeof r.resource.size === 'number') newRes.size = r.resource.size;
              bufCand = {
                binding: r.binding,
                kind: r.kind,
                resource: newRes,
                bufferId: r.bufferId,
                bufferUsage: typeof liveBuf.usage === 'number' ? liveBuf.usage : r.bufferUsage,
                bufferSize: typeof liveBuf.size === 'number' ? liveBuf.size : undefined,
                hasDynamicOffset: r.hasDynamicOffset,
                dynamicOffsetIndex: r.dynamicOffsetIndex,
              };
            }
            liveBufForDep = liveBuf;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.bufferId) && r.bufferId > 0) {
            recordRemapBufferDep(activeDeps, r.bufferId, liveBufForDep);
          }
          return handler._remapBufferResourceWithDynamicOffset(bufCand, b, dynOffsets, effectiveBgId);
        }
        if (b.kind === 'read-only-storage' || b.kind === 'storage') {
          if (
            !isBufferBindingResource(r.resource) ||
            r.resource.buffer.destroyed === true ||
            isMarkedDestroyedObject(handler, r.resource.buffer)
          ) {
            continue;
          }
          const isBuf =
            r.kind === 'uniform' || r.kind === 'storage' || r.kind === 'read-only-storage';
          if (!isBuf) continue;
          if (
            pass === 0 &&
            !(r.kind === b.kind || (b.kind === 'read-only-storage' && r.kind === 'storage'))
          ) {
            continue;
          }
          if (r.bufferUsage !== null && r.bufferUsage !== undefined) {
            if ((r.bufferUsage & GPU_BUFFER_USAGE_STORAGE) === 0) continue;
          } else if (
            !(
              r.kind === 'storage' ||
              (b.kind === 'read-only-storage' && r.kind === 'read-only-storage')
            )
          ) {
            continue;
          }
          let bufCand = r;
          let liveBufForDep = r.bufferObj || r.resource.buffer;
          if (Number.isInteger(r.bufferId) && r.bufferId > 0 && proc && proc.buffers) {
            const liveBuf = proc.buffers.get(r.bufferId);
            if (!liveBuf || liveBuf.destroyed === true) continue;
            if (r.bufferObj && liveBuf !== r.bufferObj) {
              const newRes = { buffer: liveBuf, offset: r.resource.offset || 0 };
              if (typeof r.resource.size === 'number') newRes.size = r.resource.size;
              bufCand = {
                binding: r.binding,
                kind: r.kind,
                resource: newRes,
                bufferId: r.bufferId,
                bufferUsage: typeof liveBuf.usage === 'number' ? liveBuf.usage : r.bufferUsage,
                bufferSize: typeof liveBuf.size === 'number' ? liveBuf.size : undefined,
                hasDynamicOffset: r.hasDynamicOffset,
                dynamicOffsetIndex: r.dynamicOffsetIndex,
              };
            }
            liveBufForDep = liveBuf;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.bufferId) && r.bufferId > 0) {
            recordRemapBufferDep(activeDeps, r.bufferId, liveBufForDep);
          }
          return handler._remapBufferResourceWithDynamicOffset(bufCand, b, dynOffsets, effectiveBgId);
        }
        if (pass > 0) continue;
        if (b.kind === 'texture') {
          if (r.kind !== 'texture') continue;
          if (!isNonBufferBindingResource(r.resource) || isSamplerResource(r.resource)) continue;
          if (r.resource.texture && r.resource.texture.destroyed === true) continue;
          let chosenView = r.resource;
          let liveTexForDep = r.textureObj || null;
          if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && proc && proc.textures) {
            const liveTex = proc.textures.get(r.planeTextureId);
            if (!liveTex || liveTex.destroyed === true) continue;
            liveTexForDep = liveTex;
            if (r.textureObj && liveTex !== r.textureObj) {
              const refreshedView = handler._textureView(
                r.planeTextureId,
                r.viewDesc || EMPTY_TEXTURE_VIEW_DESC
              );
              if (!refreshedView || refreshedView.destroyed === true) {
                handler._packetError = null;
                continue;
              }
              chosenView = refreshedView;
            }
          }
          if (
            r.textureUsage !== null &&
            r.textureUsage !== undefined &&
            (r.textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
          ) {
            continue;
          }
          const expectedDim = b.viewDimension || '2d';
          const candViewDim =
            r.viewDimension ||
            (chosenView && chosenView.viewDesc && chosenView.viewDesc.dimension) ||
            null;
          if (guards && (r.textureDimension || candViewDim)) {
            const p = _scratchViewDimParams;
            p.textureDimension = r.textureDimension || (candViewDim === '3d' ? '3d' : candViewDim === '1d' ? '1d' : '2d');
            p.depthOrArrayLayers =
              typeof r.depthOrArrayLayers === 'number' && r.depthOrArrayLayers > 0
                ? r.depthOrArrayLayers
                : 1;
            p.width = null;
            p.height = null;
            p.viewDimension = candViewDim;
            p.baseArrayLayer =
              r.viewDesc && typeof r.viewDesc.baseArrayLayer === 'number'
                ? r.viewDesc.baseArrayLayer
                : 0;
            p.arrayLayerCount =
              r.viewDesc && typeof r.viewDesc.arrayLayerCount === 'number'
                ? r.viewDesc.arrayLayerCount
                : 0;
            p.entryViewDimension = expectedDim;
            p.isStorageTexture = false;
            p.multisampled = Boolean(b.multisampled);
            const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
            if (vd.useDummy) {
              if (!rejectedUnfixableViewDimKind && r.binding === b.binding) {
                rejectedUnfixableViewDimKind = vd.mismatchKind;
              }
              continue;
            }
          }
          if (candViewDim && candViewDim !== expectedDim) continue;
          if (
            r.multisampled !== undefined &&
            r.multisampled !== null &&
            Boolean(r.multisampled) !== Boolean(b.multisampled)
          ) {
            continue;
          }
          const sampleRes = resolveRemapTextureViewForSampleType(
            handler,
            proc,
            r,
            b,
            chosenView,
            liveTexForDep,
            _scratchRemapSampleTypeOut
          );
          if (!sampleRes.ok) {
            if (rejectedIntCandIdx < 0 && sampleRes.rejectedIntSampleType) {
              rejectedIntCandIdx = i;
              rejectedIntCandFormat = sampleRes.rejectedIntFormat;
              rejectedIntCandSampleType = sampleRes.rejectedIntSampleType;
            }
            sampleRes.view = null;
            continue;
          }
          chosenView = sampleRes.view;
          sampleRes.view = null;
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && liveTexForDep) {
            recordRemapTextureDep(activeDeps, r.planeTextureId, liveTexForDep);
          }
          return chosenView;
        }
        if (b.kind === 'storage-texture') {
          if (r.kind !== 'storage-texture') continue;
          if (!isNonBufferBindingResource(r.resource) || isSamplerResource(r.resource)) continue;
          if (r.resource.texture && r.resource.texture.destroyed === true) continue;
          if (r.multisampled === true) continue;
          let chosenView = r.resource;
          let liveTexForDep = r.textureObj || null;
          if (Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && proc && proc.textures) {
            const liveTex = proc.textures.get(r.planeTextureId);
            if (!liveTex || liveTex.destroyed === true) continue;
            liveTexForDep = liveTex;
            if (r.textureObj && liveTex !== r.textureObj) {
              const refreshViewDesc =
                r.viewDesc && r.viewDesc.mipLevelCount === 1
                  ? r.viewDesc
                  : copyViewDescWithOverrides(r.viewDesc || EMPTY_TEXTURE_VIEW_DESC, {
                      mipLevelCount: 1,
                    });
              const refreshedView = handler._textureView(
                r.planeTextureId,
                refreshViewDesc
              );
              if (!refreshedView || refreshedView.destroyed === true) {
                handler._packetError = null;
                continue;
              }
              chosenView = refreshedView;
            }
          }
          if (
            r.textureUsage !== null &&
            r.textureUsage !== undefined &&
            (r.textureUsage & GPU_TEXTURE_USAGE_STORAGE_BINDING) === 0
          ) {
            continue;
          }
          const expectedDim = b.viewDimension || '2d';
          const candViewDim =
            r.viewDimension ||
            (chosenView && chosenView.viewDesc && chosenView.viewDesc.dimension) ||
            null;
          if (guards && (r.textureDimension || candViewDim)) {
            const p = _scratchViewDimParams;
            p.textureDimension = r.textureDimension || (candViewDim === '3d' ? '3d' : candViewDim === '1d' ? '1d' : '2d');
            p.depthOrArrayLayers =
              typeof r.depthOrArrayLayers === 'number' && r.depthOrArrayLayers > 0
                ? r.depthOrArrayLayers
                : 1;
            p.width = null;
            p.height = null;
            p.viewDimension = candViewDim;
            p.baseArrayLayer =
              r.viewDesc && typeof r.viewDesc.baseArrayLayer === 'number'
                ? r.viewDesc.baseArrayLayer
                : 0;
            p.arrayLayerCount =
              r.viewDesc && typeof r.viewDesc.arrayLayerCount === 'number'
                ? r.viewDesc.arrayLayerCount
                : 0;
            p.entryViewDimension = expectedDim;
            p.isStorageTexture = true;
            p.multisampled = false;
            const vd = guards.evaluateViewDimensionCompatibility(p, _scratchViewDimResult);
            if (vd.useDummy) {
              if (!rejectedUnfixableViewDimKind && r.binding === b.binding) {
                rejectedUnfixableViewDimKind = vd.mismatchKind;
              }
              continue;
            }
          }
          if (candViewDim && candViewDim !== expectedDim) continue;
          if (r.textureFormat && b.storageFormat && r.textureFormat !== b.storageFormat) {
            continue;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.planeTextureId) && r.planeTextureId > 0 && liveTexForDep) {
            recordRemapTextureDep(activeDeps, r.planeTextureId, liveTexForDep);
          }
          if (
            b.access !== 'read-only' &&
            Number.isInteger(r.planeTextureId) &&
            r.planeTextureId > 0
          ) {
            const twins = resolveTextureTwins(handler);
            if (twins && typeof twins.markTextureWritten === 'function') {
              twins.markTextureWritten(r.planeTextureId);
            }
          }
          return chosenView;
        }
        if (b.kind === 'sampler') {
          if (r.kind !== 'sampler') continue;
          if (!isNonBufferBindingResource(r.resource) || isTextureViewResource(r.resource)) {
            continue;
          }
          let chosenSmp = r.resource;
          if (Number.isInteger(r.samplerId) && r.samplerId > 0 && proc && proc.samplers) {
            const liveSmp = proc.samplers.get(r.samplerId);
            if (!liveSmp || liveSmp.destroyed === true) continue;
            chosenSmp = liveSmp;
          }
          if (
            r.comparison !== undefined &&
            r.comparison !== null &&
            Boolean(r.comparison) !== Boolean(b.comparison)
          ) {
            continue;
          }
          usedIndices.add(i);
          if (activeDeps && Number.isInteger(r.samplerId) && r.samplerId > 0) {
            recordRemapSamplerDep(activeDeps, r.samplerId, chosenSmp);
          }
          return chosenSmp;
        }
      }
    }
    if (b.kind === 'sampler') {
      const samplerKind = b.comparison ? 'comparison' : 'filtering';
      const fallbackSampler = handler._resolveDefaultSamplerFromCache(samplerKind);
      if (fallbackSampler) {
        handler.telemetry.fallbackSamplersBound += 1;
        return fallbackSampler;
      }
    }
    if (rejectedUnfixableViewDimKind && guards && handler.telemetry) {
      guards.recordViewDimUnfixable(handler.telemetry, rejectedUnfixableViewDimKind);
    }
    if (rejectedIntCandIdx >= 0 && rejectedIntCandSampleType) {
      if (!handler._remapDummyFloatTexBindings) {
        handler._remapDummyFloatTexBindings = [];
      }
      handler._remapDummyFloatTexBindings.push(b);
    }
    handler._remapLastUsedDummy = true;
    return handler._dummyResource(synthLayoutEntryForWgslBinding(b), b.binding);
  }

  // Post-pick pass (after all explicit uint/sint bindings have claimed their real integer views):
  // pair any remaining dummy float texture slots with still-unused integer textures in `available`
  // so auto-layout remaps record sample-type hints without stealing integer views from uint/sint slots.
  function collectRemapSampleTypeDummies(
    handler,
    dummyFloatBindings,
    available,
    usedIndices,
    preferExactBinding
  ) {
    if (!dummyFloatBindings || dummyFloatBindings.length === 0 || !available || available.length === 0) {
      return null;
    }
    let out = null;
    const scanLen = available.length;
    const matchedBindingCount = dummyFloatBindings.length;
    const matchedBindings = preferExactBinding && matchedBindingCount > 1 ? new Uint8Array(matchedBindingCount) : null;
    const passStart = matchedBindings ? 0 : 1;
    for (let pass = passStart; pass < 2; pass += 1) {
      const exactOnly = pass === 0;
      for (let bi = 0; bi < matchedBindingCount; bi += 1) {
        if (matchedBindings && matchedBindings[bi]) continue;
        const b = dummyFloatBindings[bi];
        if (!b || b.kind !== 'texture') continue;
        const expectedDim = b.viewDimension || '2d';
        let exactIdx = -1;
        if (preferExactBinding && Number.isInteger(b.binding)) {
          for (let k = 0; k < scanLen; k += 1) {
            if (!usedIndices.has(k) && available[k] && available[k].binding === b.binding) {
              exactIdx = k;
              break;
            }
          }
        }
        if (exactOnly && exactIdx < 0) continue;
        const steps = exactOnly ? 1 : scanLen;
        for (let step = 0; step < steps; step += 1) {
          const i = exactIdx >= 0 ? (step === 0 ? exactIdx : step <= exactIdx ? step - 1 : step) : step;
          if (usedIndices.has(i)) continue;
          const r = available[i];
          if (!r) continue;
          const isMismatchDummy = isSampleTypeMismatchDummyEntry(r);
          if (!isMismatchDummy && (!r.resource || r.isDummy || r.resource.destroyed === true)) continue;
          if (r.kind !== 'texture') continue;
          const rawFormat = isMismatchDummy
            ? r.sampleTypeMismatchFormat || r.textureFormat
            : r.textureFormat;
          if (!rawFormat) continue;
          if (
            r.textureUsage !== null &&
            r.textureUsage !== undefined &&
            (r.textureUsage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0
          ) {
            continue;
          }
          const candViewDim =
            r.viewDimension || (r.resource && r.resource.viewDesc && r.resource.viewDesc.dimension) || null;
          if (candViewDim && candViewDim !== expectedDim) continue;
          if (
            r.multisampled !== undefined &&
            r.multisampled !== null &&
            Boolean(r.multisampled) !== Boolean(b.multisampled)
          ) {
            continue;
          }
          const candAspect = (r.viewDesc && r.viewDesc.aspect) || 'all';
          const effectiveCandFormat = resolveEffectiveViewFormat(rawFormat, candAspect);
          const intSampleType =
            (isMismatchDummy && r.sampleTypeMismatchType) ||
            classifyIntegerTextureSampleType(effectiveCandFormat);
          if (!intSampleType) continue;
          usedIndices.add(i);
          if (matchedBindings) matchedBindings[bi] = 1;
          if (out === null) out = [];
          out.push({
            binding: b.binding,
            format: effectiveCandFormat,
            sampleType: intSampleType,
          });
          break;
        }
      }
    }
    return out;
  }

  const exportedApi = Object.freeze({
    resolveShaderHashKey,
    resolveShaderSourceForModule,
    resolveStageReflectionForModule,
    extractReflectionBindingsByGroup,
    resolvePipelineMetaRecord,
    mergeMetaMinSizesIntoBindings,
    resolvePipelineWgslBindingsForGroup,
    synthesizeWgslBindingsFromAutoBgl,
    refineBindingsAgainstAutoBgl,
    remapBufferResourceWithDynamicOffset,
    recordRemapDepResourceId,
    recordRemapBoundExtraObject,
    recordRemapTextureDep,
    recordRemapBufferDep,
    recordRemapSamplerDep,
    remapPickResourceForBinding,
    collectRemapSampleTypeDummies,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupRemapPicker = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupRemapPicker = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
