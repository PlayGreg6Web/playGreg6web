'use strict';

// S6 shader reflection manifest loader, stage binding join diagnostics, and ReflectionRegistry.
// Delegates manifest/sidecar parsing & hashing to web/workers/reflection_parser.js
// and BindGroupLayout/VertexBufferLayout building & LRU caching to web/workers/reflection_layout_builder.js.
// Zero external dependencies; UMD export for classic Web Workers
// (globalThis.PlayGta6ReflectionLoader) and Node.js CommonJS (module.exports).
(function (root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6ReflectionLoader &&
    typeof root.PlayGta6ReflectionLoader.ReflectionRegistry === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6ReflectionLoader;
    }
    return;
  }

  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (root && root[globalKey]) {
      return root[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
        if (root && root[globalKey]) {
          return root[globalKey];
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    return null;
  }

  const parser = resolveSiblingModule('PlayGta6ReflectionParser', './reflection_parser.js');
  if (!parser) {
    throw new Error('PlayGta6ReflectionParser is unavailable; load ./reflection_parser.js before ./reflection_loader.js');
  }
  const layoutBuilder = resolveSiblingModule('PlayGta6ReflectionLayoutBuilder', './reflection_layout_builder.js');
  if (!layoutBuilder) {
    throw new Error('PlayGta6ReflectionLayoutBuilder is unavailable; load ./reflection_layout_builder.js before ./reflection_loader.js');
  }

  let cachedReflectedLayoutCacheMod = null;
  function resolveReflectedLayoutCacheModule() {
    if (cachedReflectedLayoutCacheMod !== null) {
      return cachedReflectedLayoutCacheMod;
    }
    const mod = resolveSiblingModule('PlayGta6ReflectedLayoutCache', './reflected_layout_cache.js');
    if (mod) {
      cachedReflectedLayoutCacheMod = mod;
    }
    return mod;
  }

  function invokeCachedDescriptorLimitCheck(descriptors, device, options, limitScratch) {
    return checkBindGroupLayoutDescriptorsLimits(descriptors, device, options, limitScratch);
  }

  function invokeCachedBglCreate(desc, pipelineCache, device, mode) {
    if (mode === 1) return pipelineCache.createBindGroupLayoutFromReflection(desc);
    if (mode === 2) return pipelineCache.getOrCreateBindGroupLayout(desc);
    return device.createBindGroupLayout(desc);
  }

  // Shared constants & helpers from reflection_parser.js (strict === identity)
  const {
    LAYOUT_MANIFEST_SCHEMA_VERSION,
    STAGE_REFLECTION_SCHEMA,
    STAGE_REFLECTION_VERSION,
    STAGE_REFLECTION_MIN_VERSION,
    STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET,
    STAGE_REFLECTION_VERSION_UNRESOLVED,
    STAGE_REFLECTION_MAX_VERSION,
    MAX_WEBGPU_BIND_GROUPS,
    MAX_REFLECTED_GROUPS,
    MAX_HEAP_INDEX_SHIFT,
    MAX_LANE_INDEXED_WINDOW,
    MAX_MESH_VERTICES,
    MAX_MESH_PRIMITIVES,
    MAX_MESH_ATTRIBUTES,
    RT_ARENA_BIND_GROUP,
    RT_ARENA_FIRST_BINDING,
    RT_ARENA_LAST_BINDING,
    RT_ARENA_FULL_MASK,
    RO_PACK_BIND_GROUP,
    RO_PACK_BINDING,
    RO_PACK_MAX_ENTRIES,
    ST_SPILL_BIND_GROUP,
    ST_SPILL_BINDING,
    ST_SPILL_MAX_ENTRIES,
    INLINE_SAMPLER_SDWORD_COUNT,
    GRAPHICS_USER_DATA_BASE,
    COMPUTE_USER_DATA_BASE,
    MESH_USER_DATA_BASE,
    TABLE_SLOT_BYTES,
    UNBOUNDED_DESCRIPTOR_COUNT,
    DESCRIPTOR_RANGE_OFFSET_APPEND,
    UNIFORM_MIN_BINDING_SIZE_ALIGNMENT,
    STORAGE_MIN_BINDING_SIZE_ALIGNMENT,
    DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE,
    MAX_NEGATIVE_STRING_KEY_LENGTH,
    DIAGNOSTIC_CODES,
    SHADER_STAGE_BITS,
    STAGE_ORDER,
    STAGE_REFLECTION_KIND_MAP,
    EMPTY_ARRAY,
    VERTEX_FORMAT_BYTE_SIZES,
    MAX_SAFE_INTEGER_BIGINT,
    U32_MAX,
    ReflectionError,
    ManifestValidationError,
    BindingConflictError,
    ShaderNotFoundError,
    VertexLayoutError,
    isPlainObject,
    isNonNegativeInt,
    isValidCbvIndexStride,
    decodeJsonPayloadInput,
    clearParserCaches,
    sanitizeNonNegativeInt,
    rememberBoundedNegativeKey,
    normalizeDiagnosticStage,
    lookupFastHash,
    computeLookupHitRate,
    fnv1a64,
    normalizeShaderHash,
    formatShaderHash,
    lookupByNormalizedHash,
    computeBindGroupLayoutHash,
    computePipelineLayoutHash,
    parseBindingSource,
    parseMeshOutputLayout,
    parseRoPackLayout,
    parseStSpillLayout,
    parseReflectionManifest,
    parseStageReflectionSidecar,
  } = parser;

  // Shared layout builders & bounded LRU helpers from reflection_layout_builder.js (strict === identity)
  const {
    DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE,
    DEFAULT_VERTEX_LAYOUT_CACHE_SIZE,
    DEFAULT_WEBGPU_LAYOUT_LIMITS,
    lruMapGet,
    lruMapSet,
    createBoundedLayoutCache,
    deepFreezeBindGroupLayoutDescriptors,
    deepFreezeVertexBufferLayouts,
    buildBindGroupLayoutCacheKey,
    buildVertexLayoutCacheKey,
    buildBindGroupLayoutDescriptors,
    buildVertexBufferLayouts,
    checkBindGroupLayoutDescriptorsLimits,
    checkVertexBufferLayoutsLimits,
    applyStageLimitGuardToDescriptors,
  } = layoutBuilder;

  // ---------------------------------------------------------------------------
  // Stage Reflection Join Diagnostics & Static-Sampler Fallback Metadata (W171)
  // ---------------------------------------------------------------------------

  const ACCEPTED_DESCRIPTOR_CLASSES = Object.freeze({
    uniform: Object.freeze(['cbv', 'srv']),
    read_only_storage: Object.freeze(['srv', 'uav', 'cbv']),
    storage: Object.freeze(['uav']),
    storage_texture: Object.freeze(['uav']),
    texture: Object.freeze(['srv']),
    sampler: Object.freeze(['sampler']),
    comparison_sampler: Object.freeze(['sampler']),
  });

  const DESCRIPTOR_CLASS_LABELS = Object.freeze({
    cbv: 'CBV',
    srv: 'SRV',
    uav: 'UAV',
    sampler: 'sampler',
  });

  const ACCEPTED_BINDING_KINDS = Object.freeze([
    'uniform',
    'read_only_storage',
    'storage',
    'storage_texture',
    'texture',
    'sampler',
    'comparison_sampler',
  ]);

  const ACCEPTED_DESCRIPTOR_CLASS_LABELS = Object.freeze({
    uniform: Object.freeze(['CBV', 'SRV']),
    read_only_storage: Object.freeze(['SRV', 'UAV', 'CBV']),
    storage: Object.freeze(['UAV']),
    storage_texture: Object.freeze(['UAV']),
    texture: Object.freeze(['SRV']),
    sampler: Object.freeze(['sampler']),
    comparison_sampler: Object.freeze(['sampler']),
  });

  function formatDescriptorClass(cls) {
    return DESCRIPTOR_CLASS_LABELS[cls] || String(cls);
  }


  const ROOT_PARAM_TYPE_LOOKUP = Object.assign(Object.create(null), {
    table: 'table',
    descriptor_table: 'table',
    descriptortable: 'table',
    constants: 'constants',
    root_constants: 'constants',
    rootconstants: 'constants',
    constants32bit: 'constants',
    '32bit_constants': 'constants',
    cbv: 'cbv',
    root_cbv: 'cbv',
    rootcbv: 'cbv',
    srv: 'srv',
    root_srv: 'srv',
    rootsrv: 'srv',
    uav: 'uav',
    root_uav: 'uav',
    rootuav: 'uav',
  });

  const DESCRIPTOR_RANGE_TYPE_LOOKUP = Object.assign(Object.create(null), {
    srv: 'srv',
    t: 'srv',
    uav: 'uav',
    u: 'uav',
    cbv: 'cbv',
    b: 'cbv',
    sampler: 'sampler',
    s: 'sampler',
  });

  const KIND_LOOKUP = Object.assign(Object.create(null), STAGE_REFLECTION_KIND_MAP);

  function normalizeRootParameterType(rawType) {
    if (typeof rawType === 'number' && Number.isInteger(rawType)) {
      if (rawType === 0) return 'table';
      if (rawType === 1) return 'constants';
      if (rawType === 2) return 'cbv';
      if (rawType === 3) return 'srv';
      if (rawType === 4) return 'uav';
      return null;
    }
    if (typeof rawType !== 'string') return null;
    const direct = ROOT_PARAM_TYPE_LOOKUP[rawType];
    if (direct !== undefined) return direct;
    const lower = ROOT_PARAM_TYPE_LOOKUP[rawType.trim().toLowerCase()];
    return lower !== undefined ? lower : null;
  }

  function normalizeDescriptorRangeType(rawType) {
    if (typeof rawType === 'number' && Number.isInteger(rawType)) {
      if (rawType === 0) return 'srv';
      if (rawType === 1) return 'uav';
      if (rawType === 2) return 'cbv';
      if (rawType === 3) return 'sampler';
      return null;
    }
    if (typeof rawType !== 'string') return null;
    const direct = DESCRIPTOR_RANGE_TYPE_LOOKUP[rawType];
    if (direct !== undefined) return direct;
    const lower = DESCRIPTOR_RANGE_TYPE_LOOKUP[rawType.trim().toLowerCase()];
    return lower !== undefined ? lower : null;
  }

  function normalizeDescriptorRange(rawRange, path) {
    if (!isPlainObject(rawRange)) {
      throw new TypeError(`${path} must be an object`);
    }
    const rawType =
      rawRange.type !== undefined
        ? rawRange.type
        : rawRange.range_type !== undefined
          ? rawRange.range_type
          : rawRange.rangeType;
    const type = normalizeDescriptorRangeType(rawType);
    if (!type) {
      throw new TypeError(`${path}.type has unsupported descriptor range type ${JSON.stringify(rawType)}`);
    }

    const rawCount =
      rawRange.count !== undefined
        ? rawRange.count
        : rawRange.num_descriptors !== undefined
          ? rawRange.num_descriptors
          : rawRange.numDescriptors !== undefined
            ? rawRange.numDescriptors
            : 1;
    let count;
    if (
      rawCount === -1 ||
      rawCount === Infinity ||
      rawCount === UNBOUNDED_DESCRIPTOR_COUNT ||
      rawCount === 'unbounded' ||
      rawCount === null
    ) {
      count = UNBOUNDED_DESCRIPTOR_COUNT;
    } else if (isNonNegativeInt(rawCount)) {
      count = rawCount;
    } else {
      throw new TypeError(`${path}.count must be a non-negative integer or unbounded (-1), got ${JSON.stringify(rawCount)}`);
    }

    const rawBaseReg =
      rawRange.base_register !== undefined
        ? rawRange.base_register
        : rawRange.base_shader_register !== undefined
          ? rawRange.base_shader_register
          : rawRange.baseShaderRegister !== undefined
            ? rawRange.baseShaderRegister
            : rawRange.register !== undefined
              ? rawRange.register
              : 0;
    if (!isNonNegativeInt(rawBaseReg)) {
      throw new TypeError(`${path}.base_register must be a non-negative integer, got ${JSON.stringify(rawBaseReg)}`);
    }

    const rawSpace =
      rawRange.space !== undefined
        ? rawRange.space
        : rawRange.register_space !== undefined
          ? rawRange.register_space
          : rawRange.registerSpace !== undefined
            ? rawRange.registerSpace
            : 0;
    if (!isNonNegativeInt(rawSpace)) {
      throw new TypeError(`${path}.space must be a non-negative integer, got ${JSON.stringify(rawSpace)}`);
    }

    const rawOffset =
      rawRange.offset !== undefined
        ? rawRange.offset
        : rawRange.offset_in_descriptors_from_table_start !== undefined
          ? rawRange.offset_in_descriptors_from_table_start
          : rawRange.offsetInDescriptorsFromTableStart;
    let offset;
    if (
      rawOffset === undefined ||
      rawOffset === null ||
      rawOffset === -1 ||
      rawOffset === DESCRIPTOR_RANGE_OFFSET_APPEND ||
      rawOffset === 'append'
    ) {
      offset = DESCRIPTOR_RANGE_OFFSET_APPEND;
    } else if (isNonNegativeInt(rawOffset)) {
      offset = rawOffset;
    } else {
      throw new TypeError(`${path}.offset must be a non-negative integer or append (-1), got ${JSON.stringify(rawOffset)}`);
    }

    return {
      type,
      count,
      baseRegister: rawBaseReg,
      space: rawSpace,
      offset,
    };
  }

  function normalizeRootSignatureSpec(rootSignatureSpec, defaultUserDataBase, options = {}) {
    if (!isPlainObject(rootSignatureSpec)) {
      throw new TypeError('rootSignatureSpec must be an object');
    }

    const rawUserDataBase =
      options.userDataBase !== undefined
        ? options.userDataBase
        : rootSignatureSpec.userDataBase !== undefined
          ? rootSignatureSpec.userDataBase
          : rootSignatureSpec.user_data_base !== undefined
            ? rootSignatureSpec.user_data_base
            : defaultUserDataBase;
    if (!isNonNegativeInt(rawUserDataBase)) {
      throw new RangeError(`userDataBase must be a non-negative integer, got ${JSON.stringify(rawUserDataBase)}`);
    }

    const rawTableSlotBytes =
      options.tableSlotBytes !== undefined
        ? options.tableSlotBytes
        : rootSignatureSpec.tableSlotBytes !== undefined
          ? rootSignatureSpec.tableSlotBytes
          : rootSignatureSpec.table_slot_bytes !== undefined
            ? rootSignatureSpec.table_slot_bytes
            : TABLE_SLOT_BYTES;
    if (!isNonNegativeInt(rawTableSlotBytes) || rawTableSlotBytes <= 0) {
      throw new RangeError(
        `tableSlotBytes must be a positive integer, got ${JSON.stringify(rawTableSlotBytes)}`
      );
    }

    const rawParams =
      rootSignatureSpec.parameters !== undefined
        ? rootSignatureSpec.parameters
        : rootSignatureSpec.root_parameters !== undefined
          ? rootSignatureSpec.root_parameters
          : rootSignatureSpec.rootParameters !== undefined
            ? rootSignatureSpec.rootParameters
            : [];
    if (!Array.isArray(rawParams)) {
      throw new TypeError('rootSignatureSpec.parameters must be an array');
    }

    const parameters = [];
    let currentSgpr = rawUserDataBase;
    for (let i = 0; i < rawParams.length; i += 1) {
      const rawParam = rawParams[i];
      const pPath = `rootSignatureSpec.parameters[${i}]`;
      if (!isPlainObject(rawParam)) {
        throw new TypeError(`${pPath} must be an object`);
      }
      const rawType =
        rawParam.type !== undefined
          ? rawParam.type
          : rawParam.parameter_type !== undefined
            ? rawParam.parameter_type
            : rawParam.parameterType;
      const type = normalizeRootParameterType(rawType);
      if (!type) {
        throw new TypeError(`${pPath}.type has unsupported root parameter type ${JSON.stringify(rawType)}`);
      }

      const rawExplicitSgpr =
        rawParam.user_sgpr !== undefined ? rawParam.user_sgpr : rawParam.userSgpr;
      let startSgpr = currentSgpr;
      if (rawExplicitSgpr !== undefined && rawExplicitSgpr !== null) {
        if (!isNonNegativeInt(rawExplicitSgpr)) {
          throw new TypeError(`${pPath}.user_sgpr must be a non-negative integer`);
        }
        startSgpr = rawExplicitSgpr;
      }

      let dwords;
      let num32BitValues = 0;
      let ranges = [];
      const shaderRegister =
        rawParam.shader_register !== undefined
          ? rawParam.shader_register
          : rawParam.shaderRegister !== undefined
            ? rawParam.shaderRegister
            : rawParam.register !== undefined
              ? rawParam.register
              : 0;
      const registerSpace =
        rawParam.register_space !== undefined
          ? rawParam.register_space
          : rawParam.registerSpace !== undefined
            ? rawParam.registerSpace
            : rawParam.space !== undefined
              ? rawParam.space
              : 0;

      if (type === 'table') {
        dwords = 1;
        const rawRanges =
          rawParam.ranges !== undefined
            ? rawParam.ranges
            : rawParam.descriptor_ranges !== undefined
              ? rawParam.descriptor_ranges
              : rawParam.descriptorRanges !== undefined
                ? rawParam.descriptorRanges
                : [];
        if (!Array.isArray(rawRanges)) {
          throw new TypeError(`${pPath}.ranges must be an array`);
        }
        ranges = new Array(rawRanges.length);
        for (let rIdx = 0; rIdx < rawRanges.length; rIdx += 1) {
          ranges[rIdx] = normalizeDescriptorRange(rawRanges[rIdx], `${pPath}.ranges[${rIdx}]`);
        }
      } else if (type === 'constants') {
        const rawNum =
          rawParam.num_32bit_values !== undefined
            ? rawParam.num_32bit_values
            : rawParam.num32BitValues !== undefined
              ? rawParam.num32BitValues
              : rawParam.numValues !== undefined
                ? rawParam.numValues
                : rawParam.dwords !== undefined
                  ? rawParam.dwords
                  : rawParam.count !== undefined
                    ? rawParam.count
                    : 1;
        if (!isNonNegativeInt(rawNum)) {
          throw new TypeError(`${pPath}.num_32bit_values must be a non-negative integer, got ${JSON.stringify(rawNum)}`);
        }
        num32BitValues = rawNum;
        dwords = rawNum;
      } else {
        dwords = 2;
      }

      parameters.push({
        index: i,
        type,
        startSgpr,
        endSgpr: startSgpr + dwords,
        dwords,
        num32BitValues,
        shaderRegister: isNonNegativeInt(shaderRegister) ? shaderRegister : 0,
        registerSpace: isNonNegativeInt(registerSpace) ? registerSpace : 0,
        ranges,
      });
      currentSgpr = startSgpr + dwords;
    }

    const rawStaticSamplers =
      rootSignatureSpec.static_samplers !== undefined
        ? rootSignatureSpec.static_samplers
        : rootSignatureSpec.staticSamplers;
    let staticSamplerCount = 0;
    let staticSamplers = null;
    if (rawStaticSamplers === undefined || rawStaticSamplers === null) {
      staticSamplerCount = 0;
      staticSamplers = [];
    } else if (Array.isArray(rawStaticSamplers)) {
      staticSamplerCount = rawStaticSamplers.length;
      staticSamplers = rawStaticSamplers;
    } else if (isNonNegativeInt(rawStaticSamplers)) {
      staticSamplerCount = rawStaticSamplers;
      staticSamplers = null;
    } else {
      throw new TypeError(
        `rootSignatureSpec.static_samplers must be an array or non-negative integer, got ${JSON.stringify(rawStaticSamplers)}`
      );
    }

    return {
      userDataBase: rawUserDataBase,
      tableSlotBytes: rawTableSlotBytes,
      parameters,
      staticSamplerCount,
      staticSamplers,
    };
  }

  function resolveTableSlot(param, slot) {
    let next = 0;
    for (let i = 0; i < param.ranges.length; i += 1) {
      const r = param.ranges[i];
      const start = r.offset === DESCRIPTOR_RANGE_OFFSET_APPEND ? next : r.offset;
      const unbounded = r.count === UNBOUNDED_DESCRIPTOR_COUNT;
      if (slot >= start && (unbounded || slot < start + r.count)) {
        return {
          cls: r.type,
          shaderRegister: r.baseRegister + (slot - start),
          registerSpace: r.space,
          rangeIndex: i,
        };
      }
      next = unbounded ? Number.MAX_SAFE_INTEGER : start + r.count;
    }
    return null;
  }

  function findRootParameterStartingAt(parameters, userSgpr) {
    for (let i = 0; i < parameters.length; i += 1) {
      if (parameters[i].startSgpr === userSgpr) {
        return parameters[i];
      }
    }
    return null;
  }

  function findRootParameterCovering(parameters, userSgpr) {
    for (let i = 0; i < parameters.length; i += 1) {
      const p = parameters[i];
      if (userSgpr >= p.startSgpr && userSgpr < p.endSgpr) {
        return p;
      }
    }
    return null;
  }

  function isNormalizedIndexOffset(idxOff) {
    if (!isPlainObject(idxOff)) return false;
    const userSgpr = idxOff.userSgpr !== undefined ? idxOff.userSgpr : idxOff.user_sgpr;
    return isNonNegativeInt(userSgpr) && isValidCbvIndexStride(idxOff.stride);
  }

  function isValidCbvRef(cbv) {
    if (!isPlainObject(cbv) || !isNonNegativeInt(cbv.userSgpr)) return false;
    if (cbv.kind === 'table') {
      return isNonNegativeInt(cbv.tableByteOffset);
    }
    return cbv.kind === 'root_descriptor' || cbv.kind === 'root_constants';
  }

  function isNormalizedCbvSpec(spec, allowCbvIndexOffset = true) {
    if (!isPlainObject(spec) || !isValidCbvRef(spec.cbv)) return false;
    const idxOff = spec.indexOffset !== undefined ? spec.indexOffset : spec.index_offset;
    const cbvIdxOff =
      spec.cbvIndexOffset !== undefined ? spec.cbvIndexOffset : spec.cbv_index_offset;
    const hasIdxOff = idxOff !== undefined && idxOff !== null;
    const hasCbvIdxOff = cbvIdxOff !== undefined;
    if (hasCbvIdxOff) {
      if (!allowCbvIndexOffset) return false;
      if (hasIdxOff) return false;
      if (!isPlainObject(cbvIdxOff)) return false;
      if (!isValidCbvIndexStride(cbvIdxOff.stride)) return false;
      if (!isNormalizedCbvSpec(cbvIdxOff, false)) return false;
    } else if (hasIdxOff && !isNormalizedIndexOffset(idxOff)) {
      return false;
    }
    return (
      isNonNegativeInt(spec.byteOffset) &&
      spec.byteOffset % 4 === 0 &&
      isNonNegativeInt(spec.bitOffset) &&
      spec.bitOffset <= MAX_HEAP_INDEX_SHIFT &&
      isNonNegativeInt(spec.mask) &&
      spec.mask > 0
    );
  }

  function isNormalizedBindingSource(rawSource) {
    if (!isPlainObject(rawSource) || typeof rawSource.kind !== 'string') {
      return false;
    }
    switch (rawSource.kind) {
      case 'table':
        return isNonNegativeInt(rawSource.userSgpr) && isNonNegativeInt(rawSource.tableByteOffset);
      case 'root_constants':
        return isNonNegativeInt(rawSource.userSgpr);
      case 'root_descriptor':
        if (!isNonNegativeInt(rawSource.userSgpr)) return false;
        if (rawSource.rootTableOffsetGiven === true) {
          return isNonNegativeInt(rawSource.tableByteOffset);
        }
        return true;
      case 'static_sampler':
        return isNonNegativeInt(rawSource.index);
      case 'inline_sampler':
        return (
          Array.isArray(rawSource.sdwords) &&
          rawSource.sdwords.length === INLINE_SAMPLER_SDWORD_COUNT &&
          rawSource.sdwords.every(isNonNegativeInt)
        );
      case 'sampler_heap':
        return (
          isNonNegativeInt(rawSource.baseUserSgpr) &&
          isNonNegativeInt(rawSource.stride) &&
          rawSource.stride > 0 &&
          isNonNegativeInt(rawSource.indexUserSgpr) &&
          isNonNegativeInt(rawSource.indexShift) &&
          rawSource.indexShift <= MAX_HEAP_INDEX_SHIFT
        );
      case 'resource_heap':
        if (rawSource.resourceHeap === true) {
          return rawSource.userSgpr === undefined || isNonNegativeInt(rawSource.userSgpr);
        }
        return (
          isNonNegativeInt(rawSource.baseUserSgpr) &&
          isNonNegativeInt(rawSource.stride) &&
          rawSource.stride > 0 &&
          isNonNegativeInt(rawSource.indexUserSgpr) &&
          isNonNegativeInt(rawSource.indexShift) &&
          rawSource.indexShift <= MAX_HEAP_INDEX_SHIFT
        );
      case 'cbv_indexed_sampler_heap':
      case 'cbv_indexed_resource_heap':
        return (
          isNormalizedCbvSpec(rawSource) &&
          isNonNegativeInt(rawSource.shift) &&
          rawSource.shift <= MAX_HEAP_INDEX_SHIFT &&
          isNonNegativeInt(rawSource.stride)
        );
      case 'lane_indexed_sampler_heap':
      case 'lane_indexed_resource_heap':
        return (
          isNonNegativeInt(rawSource.maxCount) &&
          rawSource.maxCount >= 1 &&
          rawSource.maxCount <= MAX_LANE_INDEXED_WINDOW &&
          isNonNegativeInt(rawSource.shift) &&
          rawSource.shift <= MAX_HEAP_INDEX_SHIFT &&
          isNonNegativeInt(rawSource.stride) &&
          (rawSource.hasWindowBase !== true || isNormalizedCbvSpec(rawSource.windowBase))
        );
      case 'unresolved':
        return rawSource.unresolved === true;
      case 'rt_arena':
        return rawSource.rtArena === true;
      case 'ro_pack':
        return rawSource.roPack === true;
      case 'st_spill':
        return rawSource.stSpill === true;
      default:
        return false;
    }
  }

  function resolveDiagnosticBindingKind(binding, layoutEntry) {
    if (binding.kind !== undefined && binding.kind !== null) {
      if (typeof binding.kind === 'string') {
        let mapped = KIND_LOOKUP[binding.kind];
        if (mapped === undefined) {
          mapped = KIND_LOOKUP[binding.kind.trim().toLowerCase()];
        }
        if (mapped) {
          return { kind: mapped, rawKind: binding.kind };
        }
      }
      return { kind: null, rawKind: binding.kind };
    }

    const entry = layoutEntry || (isPlainObject(binding.layoutEntry) ? binding.layoutEntry : null);
    if (entry) {
      if (entry.buffer) {
        const bType = entry.buffer.type || 'uniform';
        const mapped =
          typeof bType === 'string'
            ? KIND_LOOKUP[bType] || KIND_LOOKUP[bType.toLowerCase()]
            : KIND_LOOKUP[String(bType).toLowerCase()];
        return { kind: mapped || 'uniform', rawKind: bType };
      }
      if (entry.texture) {
        return { kind: 'texture', rawKind: 'texture' };
      }
      if (entry.storageTexture) {
        return { kind: 'storage_texture', rawKind: 'storageTexture' };
      }
      if (entry.sampler) {
        return {
          kind: entry.sampler.type === 'comparison' ? 'comparison_sampler' : 'sampler',
          rawKind: entry.sampler.type || 'sampler',
        };
      }
    }

    if (binding.buffer) {
      const bType = binding.buffer.type || 'uniform';
      const mapped =
        typeof bType === 'string'
          ? KIND_LOOKUP[bType] || KIND_LOOKUP[bType.toLowerCase()]
          : KIND_LOOKUP[String(bType).toLowerCase()];
      return { kind: mapped || 'uniform', rawKind: bType };
    }
    if (binding.texture) {
      return { kind: 'texture', rawKind: 'texture' };
    }
    if (binding.storageTexture || binding.storage_texture) {
      return { kind: 'storage_texture', rawKind: 'storageTexture' };
    }
    if (binding.sampler) {
      return {
        kind: binding.sampler.type === 'comparison' ? 'comparison_sampler' : 'sampler',
        rawKind: binding.sampler.type || 'sampler',
      };
    }

    if (typeof binding.resource === 'string') {
      const rawRes = binding.resource;
      const res =
        rawRes === 'texture' ||
        rawRes === 'storageTexture' ||
        rawRes === 'sampler' ||
        rawRes === 'buffer'
          ? rawRes
          : rawRes.trim();
      if (res === 'texture') return { kind: 'texture', rawKind: res };
      if (res === 'storageTexture') return { kind: 'storage_texture', rawKind: res };
      if (res === 'sampler') return { kind: 'sampler', rawKind: res };
      if (res === 'buffer') {
        if (binding.root_constants === true || binding.rootConstants === true) {
          return { kind: 'uniform', rawKind: res };
        }
        if (binding.register && binding.register.class === 'b') {
          return { kind: 'uniform', rawKind: res };
        }
        if (binding.register && binding.register.class === 't') {
          return { kind: 'read_only_storage', rawKind: res };
        }
        if (binding.register && binding.register.class === 'u') {
          return { kind: 'storage', rawKind: res };
        }
        return { kind: 'uniform', rawKind: res };
      }
    }

    return { kind: null, rawKind: binding.resource !== undefined ? binding.resource : null };
  }

  function formatCbvDesc(cbv) {
    if (cbv.kind === 'root_descriptor') return `root CBV at s${cbv.userSgpr}`;
    if (cbv.kind === 'root_constants') return `root constants at s${cbv.userSgpr}`;
    return `table + ${cbv.tableByteOffset} at s${cbv.userSgpr}`;
  }

  function formatCbvOffset(spec, depth = 0) {
    if (depth === 0) {
      const cbvIdxOff =
        spec.cbvIndexOffset !== undefined ? spec.cbvIndexOffset : spec.cbv_index_offset;
      if (cbvIdxOff) {
        const outerStr = `cb(${formatCbvDesc(cbvIdxOff.cbv)})${formatCbvOffset(cbvIdxOff, 1)}`;
        if (cbvIdxOff.stride === 1) {
          return `[${spec.byteOffset} + (${outerStr} & ~3)]`;
        }
        return `[${spec.byteOffset} + ${outerStr} * ${cbvIdxOff.stride}]`;
      }
    }
    const idxOff = spec.indexOffset !== undefined ? spec.indexOffset : spec.index_offset;
    if (idxOff) {
      const idxSgpr = idxOff.userSgpr !== undefined ? idxOff.userSgpr : idxOff.user_sgpr;
      if (idxOff.stride === 1) {
        return `[${spec.byteOffset} + (s${idxSgpr} & ~3)]`;
      }
      return `[${spec.byteOffset} + s${idxSgpr} * ${idxOff.stride}]`;
    }
    return `[${spec.byteOffset}]`;
  }

  function formatBindingSourceKey(group, binding, source) {
    const base = `@group(${group}) @binding(${binding})`;
    if (!source) return base;
    switch (source.kind) {
      case 'table':
        return `${base} <- table at s${source.userSgpr} + ${source.tableByteOffset}`;
      case 'root_constants':
        return `${base} <- root constants at s${source.userSgpr}`;
      case 'root_descriptor':
        return source.rootTableOffsetGiven === true
          ? `${base} <- root descriptor at s${source.userSgpr} (table + ${source.tableByteOffset})`
          : `${base} <- root descriptor at s${source.userSgpr}`;
      case 'static_sampler':
        return `${base} <- static sampler ${source.index}`;
      case 'inline_sampler': {
        const w = source.sdwords;
        const hexWords =
          `${(w[0] >>> 0).toString(16).padStart(8, '0')} ` +
          `${(w[1] >>> 0).toString(16).padStart(8, '0')} ` +
          `${(w[2] >>> 0).toString(16).padStart(8, '0')} ` +
          `${(w[3] >>> 0).toString(16).padStart(8, '0')}`;
        return `${base} <- inline sampler ${hexWords}`;
      }
      case 'sampler_heap':
        return `${base} <- sampler heap[s${source.indexUserSgpr} << ${source.indexShift}]`;
      case 'resource_heap':
        if (source.resourceHeap === true) {
          return source.userSgpr !== undefined
            ? `${base} <- resource heap (s${source.userSgpr})`
            : `${base} <- resource heap`;
        }
        return `${base} <- resource heap[s${source.indexUserSgpr} << ${source.indexShift}]`;
      case 'cbv_indexed_sampler_heap':
      case 'cbv_indexed_resource_heap': {
        const heapName = source.kind === 'cbv_indexed_sampler_heap' ? 'sampler' : 'resource';
        const scaleStr =
          source.stride !== 0 && source.stride !== 1 << source.shift
            ? ` * ${source.stride}`
            : ` << ${source.shift}`;
        return `${base} <- ${heapName} heap[cb(${formatCbvDesc(source.cbv)})${formatCbvOffset(source)}${scaleStr}]`;
      }
      case 'lane_indexed_sampler_heap':
      case 'lane_indexed_resource_heap': {
        const heapName = source.kind === 'lane_indexed_sampler_heap' ? 'sampler' : 'resource';
        const baseStr =
          source.hasWindowBase && source.windowBase
            ? `cb(${formatCbvDesc(source.windowBase.cbv)})${formatCbvOffset(source.windowBase)}`
            : '0';
        const scaleStr =
          source.stride !== 0 && source.stride !== 1 << source.shift
            ? ` * ${source.stride}`
            : ` << ${source.shift}`;
        return `${base} <- ${heapName} heap[(${baseStr} + lane)${scaleStr}] x ${source.maxCount}`;
      }
      case 'unresolved':
        return source.reason ? `${base} <- unresolved (${source.reason})` : `${base} <- unresolved`;
      case 'rt_arena':
        return `${base} <- rt_arena`;
      case 'ro_pack':
        return `${base} <- ro_pack`;
      case 'st_spill':
        return `${base} <- st_spill`;
      default:
        return base;
    }
  }

  function extractStaticSamplerComparisonMode(staticSamplerDesc) {
    if (!isPlainObject(staticSamplerDesc)) return null;
    if (typeof staticSamplerDesc.comparison === 'boolean') {
      return staticSamplerDesc.comparison;
    }
    if (typeof staticSamplerDesc.isComparison === 'boolean') {
      return staticSamplerDesc.isComparison;
    }
    if (typeof staticSamplerDesc.type === 'string') {
      const t = staticSamplerDesc.type;
      if (t === 'comparison') return true;
      if (t === 'filtering' || t === 'non-filtering') return false;
      const lower = t.trim().toLowerCase();
      if (lower === 'comparison') return true;
      if (lower === 'filtering' || lower === 'non-filtering') return false;
    }
    if (typeof staticSamplerDesc.compare === 'string' && staticSamplerDesc.compare.length > 0) {
      return true;
    }
    return null;
  }

  function buildStaticSamplerFallbackEntry(bindingInfo, staticSamplerIndex, reason, detailMessage) {
    const isComparison = bindingInfo.kind === 'comparison_sampler';
    const samplerType = isComparison ? 'comparison' : 'filtering';
    const fallbackDescriptor = isComparison
      ? {
          label:
            staticSamplerIndex !== null
              ? `fallback_static_sampler_${staticSamplerIndex}_comparison`
              : `fallback_sampler_g${bindingInfo.group}_b${bindingInfo.binding}_comparison`,
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
          addressModeW: 'clamp-to-edge',
          magFilter: 'linear',
          minFilter: 'linear',
          mipmapFilter: 'nearest',
          compare: 'less-equal',
          maxAnisotropy: 1,
        }
      : {
          label:
            staticSamplerIndex !== null
              ? `fallback_static_sampler_${staticSamplerIndex}_filtering`
              : `fallback_sampler_g${bindingInfo.group}_b${bindingInfo.binding}_filtering`,
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
          addressModeW: 'clamp-to-edge',
          magFilter: 'linear',
          minFilter: 'linear',
          mipmapFilter: 'linear',
          maxAnisotropy: 1,
        };

    return {
      group: bindingInfo.group,
      binding: bindingInfo.binding,
      name: bindingInfo.name,
      kind: bindingInfo.kind,
      samplerType,
      staticSamplerIndex,
      reason,
      message: detailMessage,
      fallbackDescriptor,
    };
  }

  function buildGroupLayoutLookup(stageReflection) {
    const lookup = new Map();
    if (isPlainObject(stageReflection) && Array.isArray(stageReflection.bindGroupLayouts)) {
      for (let i = 0; i < stageReflection.bindGroupLayouts.length; i += 1) {
        const bgl = stageReflection.bindGroupLayouts[i];
        if (!bgl || !Array.isArray(bgl.entries)) continue;
        const group = isNonNegativeInt(bgl.group) ? bgl.group : i;
        for (let j = 0; j < bgl.entries.length; j += 1) {
          const entry = bgl.entries[j];
          if (entry && isNonNegativeInt(entry.binding)) {
            const slotKey =
              group < 65536 && entry.binding < 65536
                ? group * 65536 + entry.binding
                : `${group}:${entry.binding}`;
            lookup.set(slotKey, entry);
          }
        }
      }
    }
    return lookup;
  }

  function extractMinBindingSizeBytes(rawBinding, layoutEntry) {
    if (rawBinding.min_binding_size_bytes !== undefined && rawBinding.min_binding_size_bytes !== null) {
      return rawBinding.min_binding_size_bytes;
    }
    if (rawBinding.minBindingSizeBytes !== undefined && rawBinding.minBindingSizeBytes !== null) {
      return rawBinding.minBindingSizeBytes;
    }
    if (rawBinding.min_binding_size !== undefined && rawBinding.min_binding_size !== null) {
      return rawBinding.min_binding_size;
    }
    if (rawBinding.minBindingSize !== undefined && rawBinding.minBindingSize !== null) {
      return rawBinding.minBindingSize;
    }
    if (layoutEntry && layoutEntry.buffer && layoutEntry.buffer.minBindingSize !== undefined) {
      return layoutEntry.buffer.minBindingSize;
    }
    if (rawBinding.buffer && rawBinding.buffer.minBindingSize !== undefined) {
      return rawBinding.buffer.minBindingSize;
    }
    return null;
  }

  /**
   * Detect reflected sampler slots whose `static_sampler` index is missing from `rootSignatureSpec`
   * (and optionally missing descriptor-table sampler slots) and synthesize default WebGPU
   * filtering / comparison sampler fallback metadata for callers.
   *
   * @param {object} stageReflection
   * @param {object | null | undefined} [rootSignatureSpec]
   * @param {{ includeMissingTableSamplers?: boolean, compute?: boolean, userDataBase?: number, tableSlotBytes?: number }} [options]
   * @returns {{
   *   needed: boolean,
   *   count: number,
   *   filteringCount: number,
   *   comparisonCount: number,
   *   slots: Array<object>,
   *   bySlot: Map<string, object>,
   *   byStaticSamplerIndex: Map<number, object>
   * }}
   */
  function resolveStageDefaultUserDataBase(stageReflection, compute) {
    if (
      stageReflection &&
      (stageReflection.hasMeshOutput === true ||
        isPlainObject(stageReflection.meshOutput) ||
        isPlainObject(stageReflection.mesh_output))
    ) {
      return MESH_USER_DATA_BASE;
    }
    return compute ? COMPUTE_USER_DATA_BASE : GRAPHICS_USER_DATA_BASE;
  }

  const MAX_CBV_EFF_BYTE_OFFSET = Number.MAX_SAFE_INTEGER - 4;

  function isValidU32Number(val) {
    return typeof val === 'number' && (val >>> 0) === val;
  }

  /**
   * Scale a 32-bit descriptor-heap index to a byte offset with RDNA2 32-bit hardware wrap
   * semantics matching `scaled_heap_index` in `runtime/gpu/descriptor_heap.cpp`.
   *
   * @param {number} index
   * @param {number} shift
   * @param {number} stride
   * @returns {number}
   */
  function scaleHeapIndex(index, shift, stride) {
    const u32Index = index >>> 0;
    if (stride !== 0) {
      return Math.imul(u32Index, stride >>> 0) >>> 0;
    }
    return (u32Index << shift) >>> 0;
  }

  function computeRcByteOffset(idxOff, readRootConstant, baseByteOffset) {
    if (!isPlainObject(idxOff) || typeof readRootConstant !== 'function') {
      return -1;
    }
    const idxSgpr = idxOff.userSgpr !== undefined ? idxOff.userSgpr : idxOff.user_sgpr;
    const idxStride = idxOff.stride;
    if (!isNonNegativeInt(idxSgpr) || !isValidCbvIndexStride(idxStride)) {
      return -1;
    }
    const rcVal = readRootConstant(idxSgpr);
    if (!isValidU32Number(rcVal)) {
      return -1;
    }
    const scaled = idxStride === 1 ? (rcVal & ~3) >>> 0 : rcVal * idxStride;
    if (scaled > MAX_CBV_EFF_BYTE_OFFSET - baseByteOffset) {
      return -1;
    }
    return baseByteOffset + scaled;
  }

  /**
   * Zero-allocation, 64-bit safe-integer, overflow/bounds-checked evaluator for a normalized
   * CBV dword descriptor (`cbv_indexed_*_heap`, `lane_indexed_*_heap.windowBase`, or depth-1
   * `cbv_index_offset`), matching `cb_index_dword` in `runtime/gpu/descriptor_heap.cpp`.
   *
   * Returns the unsigned 32-bit dword (`0..0xFFFFFFFF`) or `null` on missing CBV/root constant,
   * invalid/mutually-exclusive/nested spec, or 64-bit safe-integer overflow.
   *
   * @param {object} cbvSpec
   * @param {(cbv: object, byteOffset: number) => number | null | undefined} readCbvDword
   * @param {((userSgpr: number) => number | null | undefined) | null} [readRootConstant]
   * @returns {number | null}
   */
  function evaluateCbvDword(cbvSpec, readCbvDword, readRootConstant = null) {
    if (!isPlainObject(cbvSpec) || !isValidCbvRef(cbvSpec.cbv) || typeof readCbvDword !== 'function') {
      return null;
    }
    const baseByteOffset = cbvSpec.byteOffset;
    if (
      !isNonNegativeInt(baseByteOffset) ||
      baseByteOffset % 4 !== 0 ||
      !isNonNegativeInt(cbvSpec.bitOffset) ||
      cbvSpec.bitOffset > MAX_HEAP_INDEX_SHIFT ||
      !isNonNegativeInt(cbvSpec.mask) ||
      cbvSpec.mask === 0
    ) {
      return null;
    }

    const idxOff = cbvSpec.indexOffset !== undefined ? cbvSpec.indexOffset : cbvSpec.index_offset;
    const cbvIdxOff =
      cbvSpec.cbvIndexOffset !== undefined ? cbvSpec.cbvIndexOffset : cbvSpec.cbv_index_offset;
    const hasIdxOff = idxOff !== undefined && idxOff !== null;
    const hasCbvIdxOff = cbvIdxOff !== undefined;
    if (hasIdxOff && hasCbvIdxOff) {
      return null;
    }

    let effByteOffset = baseByteOffset;
    if (hasCbvIdxOff) {
      if (!isPlainObject(cbvIdxOff) || !isValidCbvRef(cbvIdxOff.cbv)) {
        return null;
      }
      if (cbvIdxOff.cbvIndexOffset !== undefined || cbvIdxOff.cbv_index_offset !== undefined) {
        return null;
      }
      const outerByteOffset = cbvIdxOff.byteOffset;
      const outerBitOffset = cbvIdxOff.bitOffset;
      const outerMask = cbvIdxOff.mask;
      const outerStride = cbvIdxOff.stride;
      if (
        !isNonNegativeInt(outerByteOffset) ||
        outerByteOffset % 4 !== 0 ||
        !isNonNegativeInt(outerBitOffset) ||
        outerBitOffset > MAX_HEAP_INDEX_SHIFT ||
        !isNonNegativeInt(outerMask) ||
        outerMask === 0 ||
        !isValidCbvIndexStride(outerStride)
      ) {
        return null;
      }
      let outerEffOffset = outerByteOffset;
      const outerIdxOff =
        cbvIdxOff.indexOffset !== undefined ? cbvIdxOff.indexOffset : cbvIdxOff.index_offset;
      if (outerIdxOff !== undefined && outerIdxOff !== null) {
        outerEffOffset = computeRcByteOffset(outerIdxOff, readRootConstant, outerEffOffset);
        if (outerEffOffset < 0) {
          return null;
        }
      }
      const outerDword = readCbvDword(cbvIdxOff.cbv, outerEffOffset);
      if (!isValidU32Number(outerDword)) {
        return null;
      }
      const outerVal = ((outerDword >>> outerBitOffset) & outerMask) >>> 0;
      const scaled = outerStride === 1 ? (outerVal & ~3) >>> 0 : outerVal * outerStride;
      if (scaled > MAX_CBV_EFF_BYTE_OFFSET - effByteOffset) {
        return null;
      }
      effByteOffset += scaled;
    } else if (hasIdxOff) {
      effByteOffset = computeRcByteOffset(idxOff, readRootConstant, effByteOffset);
      if (effByteOffset < 0) {
        return null;
      }
    }

    const innerDword = readCbvDword(cbvSpec.cbv, effByteOffset);
    if (!isValidU32Number(innerDword)) {
      return null;
    }
    return innerDword;
  }

  /**
   * Zero-allocation evaluator for a normalized `cbv_indexed_*_heap` or `lane_indexed_*_heap`
   * binding source into its unsigned 32-bit descriptor-heap byte offset, matching
   * `heap_byte_offset` in `runtime/gpu/descriptor_heap.cpp`.
   *
   * @param {object} source
   * @param {(cbv: object, byteOffset: number) => number | null | undefined} readCbvDword
   * @param {((userSgpr: number) => number | null | undefined) | null} [readRootConstant]
   * @param {number} [bias]
   * @returns {number | null}
   */
  function evaluateCbvHeapByteOffset(source, readCbvDword, readRootConstant = null, bias = 0) {
    if (!isPlainObject(source) || !isValidU32Number(bias)) {
      return null;
    }
    const shift = source.shift;
    const stride = source.stride;
    if (!isNonNegativeInt(shift) || shift > MAX_HEAP_INDEX_SHIFT || !isNonNegativeInt(stride)) {
      return null;
    }
    const kind = source.kind;
    if (kind === 'cbv_indexed_resource_heap' || kind === 'cbv_indexed_sampler_heap') {
      const innerDword = evaluateCbvDword(source, readCbvDword, readRootConstant);
      if (innerDword === null) {
        return null;
      }
      const innerVal = ((innerDword >>> source.bitOffset) & source.mask) >>> 0;
      return scaleHeapIndex((innerVal + bias) >>> 0, shift, stride);
    }
    if (kind === 'lane_indexed_resource_heap' || kind === 'lane_indexed_sampler_heap') {
      if (
        !isNonNegativeInt(source.maxCount) ||
        source.maxCount < 1 ||
        source.maxCount > MAX_LANE_INDEXED_WINDOW
      ) {
        return null;
      }
      if (!source.hasWindowBase || !source.windowBase) {
        return scaleHeapIndex(bias, shift, stride);
      }
      const wb = source.windowBase;
      const innerDword = evaluateCbvDword(wb, readCbvDword, readRootConstant);
      if (innerDword === null) {
        return null;
      }
      const innerVal = ((innerDword >>> wb.bitOffset) & wb.mask) >>> 0;
      return scaleHeapIndex((innerVal + bias) >>> 0, shift, stride);
    }
    return null;
  }

  function validateCbvDwordAgainstRootSignature(
    rs,
    cbvSpec,
    key,
    group,
    binding,
    kind,
    name,
    source,
    emit,
    allowCbvIndexOffset = true
  ) {
    const cbv = cbvSpec.cbv;
    let resolvedIndexOffset = null;
    let resolvedCbvIndexOffset = null;
    const idxOff = cbvSpec.indexOffset !== undefined ? cbvSpec.indexOffset : cbvSpec.index_offset;
    const cbvIdxOff =
      cbvSpec.cbvIndexOffset !== undefined ? cbvSpec.cbvIndexOffset : cbvSpec.cbv_index_offset;
    const hasIdxOff = idxOff !== undefined && idxOff !== null;
    const hasCbvIdxOff = cbvIdxOff !== undefined && cbvIdxOff !== null;
    if (hasIdxOff && hasCbvIdxOff) {
      emit(
        group,
        binding,
        kind,
        DIAGNOSTIC_CODES.INVALID_SOURCE,
        'at most one of index_offset or cbv_index_offset',
        { indexOffset: idxOff, cbvIndexOffset: cbvIdxOff },
        `${key}: index_offset and cbv_index_offset are mutually exclusive`,
        name,
        source
      );
      return null;
    }
    if (hasCbvIdxOff) {
      if (!allowCbvIndexOffset) {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.INVALID_SOURCE,
          'max cbv_index_offset depth 1',
          cbvIdxOff,
          `${key}: cbv_index_offset cannot be nested (max depth 1)`,
          name,
          source
        );
        return null;
      }
      const outerJoin = validateCbvDwordAgainstRootSignature(
        rs,
        cbvIdxOff,
        key,
        group,
        binding,
        kind,
        name,
        source,
        emit,
        false
      );
      if (!outerJoin) {
        return null;
      }
      resolvedCbvIndexOffset = {
        parameterIndex: outerJoin.parameterIndex,
        cbvSource: outerJoin.cbvSource,
        cbTableSlot: outerJoin.cbTableSlot,
        byteOffset: cbvIdxOff.byteOffset,
        bitOffset: cbvIdxOff.bitOffset,
        mask: cbvIdxOff.mask,
        stride: cbvIdxOff.stride,
      };
      if (outerJoin.indexOffset) {
        resolvedCbvIndexOffset.indexOffset = outerJoin.indexOffset;
        resolvedCbvIndexOffset.index_offset = outerJoin.indexOffset;
      }
    } else if (hasIdxOff) {
      const idxSgpr = idxOff.userSgpr !== undefined ? idxOff.userSgpr : idxOff.user_sgpr;
      const idxStride = idxOff.stride;
      const coveringIdx = findRootParameterCovering(rs.parameters, idxSgpr);
      if (!coveringIdx || coveringIdx.type !== 'constants') {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT,
          { userSgpr: idxSgpr, parameterType: 'constants', indexOffset: true },
          coveringIdx
            ? {
                userSgpr: idxSgpr,
                parameterIndex: coveringIdx.index,
                parameterType: coveringIdx.type,
              }
            : { userSgpr: idxSgpr, parameterIndex: null, parameterType: null },
          `${key}: index_offset s${idxSgpr} is not inside a root-constants parameter`,
          name,
          source
        );
        return null;
      }
      resolvedIndexOffset = {
        parameterIndex: coveringIdx.index,
        dwordOffset: idxSgpr - coveringIdx.startSgpr,
        userSgpr: idxSgpr,
        user_sgpr: idxSgpr,
        stride: idxStride,
      };
    }
    const param = findRootParameterStartingAt(rs.parameters, cbv.userSgpr);
    if (!param) {
      emit(
        group,
        binding,
        kind,
        DIAGNOSTIC_CODES.ROOT_PARAMETER_NOT_FOUND,
        { userSgpr: cbv.userSgpr, parameterType: cbv.kind },
        { userSgpr: cbv.userSgpr, userDataBase: rs.userDataBase },
        `${key}: no root parameter starts at s${cbv.userSgpr}`,
        name,
        source
      );
      return null;
    }
    const pname = `root parameter ${param.index}`;
    let joined;
    if (cbv.kind === 'root_descriptor') {
      if (param.type !== 'cbv') {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
          'cbv',
          param.type,
          `${key}: ${pname} is not a root CBV`,
          name,
          source
        );
        return null;
      }
      joined = { parameterIndex: param.index, cbvSource: 'root_descriptor', cbTableSlot: 0 };
    } else if (cbv.kind === 'root_constants') {
      if (param.type !== 'constants' || cbvSpec.byteOffset / 4 >= param.num32BitValues) {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
          { type: 'constants', minDwords: cbvSpec.byteOffset / 4 + 1 },
          { type: param.type, num32BitValues: param.num32BitValues },
          `${key}: ${pname} is not root constants covering byte ${cbvSpec.byteOffset}`,
          name,
          source
        );
        return null;
      }
      joined = { parameterIndex: param.index, cbvSource: 'root_constants', cbTableSlot: 0 };
    } else {
      // table CBV
      let isSamplerTable = false;
      for (let ri = 0; ri < param.ranges.length; ri += 1) {
        if (param.ranges[ri].type === 'sampler') {
          isSamplerTable = true;
          break;
        }
      }
      if (param.type !== 'table' || isSamplerTable) {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
          'resource_table',
          isSamplerTable ? 'sampler_table' : param.type,
          `${key}: ${pname} is not a CBV_SRV_UAV descriptor table`,
          name,
          source
        );
        return null;
      }
      if (cbv.tableByteOffset % rs.tableSlotBytes !== 0) {
        emit(
          group,
          binding,
          kind,
          DIAGNOSTIC_CODES.TABLE_OFFSET_UNALIGNED,
          { tableSlotBytes: rs.tableSlotBytes },
          { tableByteOffset: cbv.tableByteOffset, remainder: cbv.tableByteOffset % rs.tableSlotBytes },
          `${key}: ${pname}: byte offset ${cbv.tableByteOffset} is not a descriptor boundary`,
          name,
          source
        );
        return null;
      }
      joined = {
        parameterIndex: param.index,
        cbvSource: 'table',
        cbTableSlot: cbv.tableByteOffset / rs.tableSlotBytes,
      };
    }
    if (resolvedIndexOffset) {
      joined.indexOffset = resolvedIndexOffset;
    }
    if (resolvedCbvIndexOffset) {
      joined.cbvIndexOffset = resolvedCbvIndexOffset;
    }
    return joined;
  }

  function synthesizeMissingStaticSamplers(stageReflection, rootSignatureSpec = null, options = {}) {
    if (!isPlainObject(stageReflection)) {
      throw new TypeError('stageReflection must be an object');
    }
    if (options !== undefined && !isPlainObject(options)) {
      throw new TypeError('options must be an object');
    }

    const stage = normalizeDiagnosticStage(stageReflection.stage) || 'fragment';
    const compute =
      typeof options.compute === 'boolean' ? options.compute : stage === 'compute';
    const defaultBase = resolveStageDefaultUserDataBase(stageReflection, compute);
    const normalizedRs =
      rootSignatureSpec !== null && rootSignatureSpec !== undefined
        ? normalizeRootSignatureSpec(rootSignatureSpec, defaultBase, options)
        : normalizeRootSignatureSpec({ parameters: [], static_samplers: [] }, defaultBase, options);

    const includeMissingTableSamplers = Boolean(options.includeMissingTableSamplers);
    const includeExcludedBindings = Boolean(options.includeExcludedBindings);
    let layoutLookup = null;
    const bindings = Array.isArray(stageReflection.bindings) ? stageReflection.bindings : EMPTY_ARRAY;

    const slots = [];
    const bySlot = new Map();
    const byStaticSamplerIndex = new Map();
    let filteringCount = 0;
    let comparisonCount = 0;

    for (let i = 0; i < bindings.length; i += 1) {
      const raw = bindings[i];
      if (!isPlainObject(raw)) continue;
      if (!includeExcludedBindings && (raw.in_layout === false || raw.inLayout === false)) {
        continue;
      }

      const group = isNonNegativeInt(raw.group) ? raw.group : 0;
      const binding = isNonNegativeInt(raw.binding) ? raw.binding : i;
      const name = typeof raw.name === 'string' ? raw.name : null;
      let layoutEntry = isPlainObject(raw.layoutEntry) ? raw.layoutEntry : null;
      if (layoutEntry === null) {
        if (layoutLookup === null) {
          layoutLookup = buildGroupLayoutLookup(stageReflection);
        }
        const slotLookupKey =
          group < 65536 && binding < 65536 ? group * 65536 + binding : `${group}:${binding}`;
        layoutEntry = layoutLookup.get(slotLookupKey) || null;
      }
      const { kind } = resolveDiagnosticBindingKind(raw, layoutEntry);
      if (kind !== 'sampler' && kind !== 'comparison_sampler') {
        continue;
      }

      let source = null;
      if (raw.source !== undefined && raw.source !== null) {
        if (isNormalizedBindingSource(raw.source)) {
          source = raw.source;
        } else {
          try {
            source = parseBindingSource(raw.source, `bindings[${i}].source`);
          } catch (_err) {
            continue;
          }
        }
      }
      if (!source) continue;

      let fallbackEntry = null;
      if (source.kind === 'static_sampler') {
        const idx = source.index;
        const missing =
          idx >= normalizedRs.staticSamplerCount ||
          (Array.isArray(normalizedRs.staticSamplers) &&
            (normalizedRs.staticSamplers[idx] === null ||
              normalizedRs.staticSamplers[idx] === undefined));
        if (missing) {
          const key = formatBindingSourceKey(group, binding, source);
          fallbackEntry = buildStaticSamplerFallbackEntry(
            { group, binding, name, kind },
            idx,
            DIAGNOSTIC_CODES.STATIC_SAMPLER_MISSING,
            `${key}: missing static sampler ${idx} (root signature defines ${normalizedRs.staticSamplerCount}); synthesize default ${kind === 'comparison_sampler' ? 'comparison' : 'filtering'} sampler`
          );
          if (!byStaticSamplerIndex.has(idx)) {
            byStaticSamplerIndex.set(idx, fallbackEntry);
          }
        }
      } else if (includeMissingTableSamplers && source.kind === 'table') {
        const param = findRootParameterStartingAt(normalizedRs.parameters, source.userSgpr);
        const misaligned = source.tableByteOffset % normalizedRs.tableSlotBytes !== 0;
        const slotInfo =
          param && param.type === 'table' && !misaligned
            ? resolveTableSlot(param, source.tableByteOffset / normalizedRs.tableSlotBytes)
            : null;
        if (!slotInfo || slotInfo.cls !== 'sampler') {
          const key = formatBindingSourceKey(group, binding, source);
          fallbackEntry = buildStaticSamplerFallbackEntry(
            { group, binding, name, kind },
            null,
            !param
              ? DIAGNOSTIC_CODES.ROOT_PARAMETER_NOT_FOUND
              : param.type !== 'table'
                ? DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH
                : misaligned
                  ? DIAGNOSTIC_CODES.TABLE_OFFSET_UNALIGNED
                  : !slotInfo
                    ? DIAGNOSTIC_CODES.TABLE_DESCRIPTOR_MISSING
                    : DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
            `${key}: table sampler slot unavailable; synthesize default ${kind === 'comparison_sampler' ? 'comparison' : 'filtering'} sampler`
          );
        }
      }

      if (fallbackEntry) {
        slots.push(fallbackEntry);
        bySlot.set(`${group}:${binding}`, fallbackEntry);
        if (fallbackEntry.samplerType === 'comparison') {
          comparisonCount += 1;
        } else {
          filteringCount += 1;
        }
      }
    }

    if (slots.length > 1) {
      slots.sort((a, b) => a.group - b.group || a.binding - b.binding);
    }

    return {
      needed: slots.length > 0,
      count: slots.length,
      filteringCount,
      comparisonCount,
      slots,
      bySlot,
      byStaticSamplerIndex,
    };
  }

  /**
   * Validate each reflected binding's `source` (`table`, `static_sampler`, `root_constants`,
   * `root_descriptor`, `sampler_heap`, `resource_heap`), descriptor class compatibility,
   * storage texture format presence, and `min_binding_size_bytes` alignment against a D3D12
   * root signature layout, returning structured mismatch diagnostics.
   *
   * @param {object} stageReflection
   * @param {object} rootSignatureSpec
   * @param {{
   *   compute?: boolean,
   *   userDataBase?: number,
   *   tableSlotBytes?: number,
   *   uniformMinBindingSizeAlignment?: number,
   *   storageMinBindingSizeAlignment?: number,
   *   synthesizeMissingStaticSamplers?: boolean,
   *   includeExcludedBindings?: boolean,
   * }} [options]
   * @returns {object}
   */
  function diagnoseStageBindings(stageReflection, rootSignatureSpec, options = {}) {
    if (!isPlainObject(stageReflection)) {
      throw new TypeError('stageReflection must be an object');
    }
    if (options !== undefined && !isPlainObject(options)) {
      throw new TypeError('options must be an object');
    }

    const stage = normalizeDiagnosticStage(stageReflection.stage) || 'fragment';
    const compute =
      typeof options.compute === 'boolean' ? options.compute : stage === 'compute';
    const defaultBase = resolveStageDefaultUserDataBase(stageReflection, compute);
    const rs = normalizeRootSignatureSpec(rootSignatureSpec, defaultBase, options);
    const bindingArraysEnabled = Boolean(options.bindingArrays);
    const stageRtArenaMask =
      typeof stageReflection.rtArenaMask === 'number'
        ? stageReflection.rtArenaMask
        : typeof stageReflection.rt_arena_mask === 'number'
          ? stageReflection.rt_arena_mask
          : stageReflection.rt_arena === true
            ? RT_ARENA_FULL_MASK
            : 0;
    const stageRoPack = isPlainObject(stageReflection.roPack)
      ? stageReflection.roPack
      : isPlainObject(stageReflection.ro_pack)
        ? stageReflection.ro_pack
        : null;
    const stageHasRoPack = stageReflection.hasRoPack === true || stageRoPack !== null;
    const stageStSpill = isPlainObject(stageReflection.stSpill)
      ? stageReflection.stSpill
      : isPlainObject(stageReflection.st_spill)
        ? stageReflection.st_spill
        : null;
    const stageHasStSpill = stageReflection.hasStSpill === true || stageStSpill !== null;
    const stageRectListExpanded =
      stageReflection.rectListExpanded === true || stageReflection.rect_list_expanded === true;

    const uniformAlign =
      options.uniformMinBindingSizeAlignment !== undefined
        ? options.uniformMinBindingSizeAlignment
        : UNIFORM_MIN_BINDING_SIZE_ALIGNMENT;
    const storageAlign =
      options.storageMinBindingSizeAlignment !== undefined
        ? options.storageMinBindingSizeAlignment
        : STORAGE_MIN_BINDING_SIZE_ALIGNMENT;
    if (!isNonNegativeInt(uniformAlign) || uniformAlign <= 0) {
      throw new RangeError(
        `uniformMinBindingSizeAlignment must be a positive integer, got ${JSON.stringify(uniformAlign)}`
      );
    }
    if (!isNonNegativeInt(storageAlign) || storageAlign <= 0) {
      throw new RangeError(
        `storageMinBindingSizeAlignment must be a positive integer, got ${JSON.stringify(storageAlign)}`
      );
    }

    const allowStaticSamplerFallback = Boolean(options.synthesizeMissingStaticSamplers);
    const includeExcludedBindings = Boolean(options.includeExcludedBindings);
    let layoutLookup = null;
    const rawBindings = Array.isArray(stageReflection.bindings) ? stageReflection.bindings : EMPTY_ARRAY;

    const diagnostics = [];
    const resolvedBindings = [];
    const staticSamplerFallbacks = [];
    const codeCounts = {};

    const emit = (group, binding, kind, code, expected, actual, message, name, source) => {
      codeCounts[code] = (codeCounts[code] || 0) + 1;
      diagnostics.push({
        group,
        binding,
        kind: kind || 'unknown',
        code,
        expected,
        actual,
        message,
        name: name || null,
        source: source || null,
      });
    };

    let checkedCount = 0;
    let unresolvedCount = 0;
    let laneIndexedBindingsCount = 0;
    let laneIndexedArraysCount = 0;
    let rootDescriptorTablesCount = 0;

    for (let i = 0; i < rawBindings.length; i += 1) {
      const raw = rawBindings[i];
      if (!isPlainObject(raw)) {
        emit(
          0,
          i,
          'unknown',
          DIAGNOSTIC_CODES.INVALID_SOURCE,
          'binding object',
          raw,
          `bindings[${i}]: binding record must be an object`,
          null,
          null
        );
        continue;
      }
      if (!includeExcludedBindings && (raw.in_layout === false || raw.inLayout === false)) {
        continue;
      }
      checkedCount += 1;

      const group = isNonNegativeInt(raw.group) ? raw.group : 0;
      const binding = isNonNegativeInt(raw.binding) ? raw.binding : i;
      const name = typeof raw.name === 'string' ? raw.name : null;
      let layoutEntry = isPlainObject(raw.layoutEntry) ? raw.layoutEntry : null;
      if (layoutEntry === null) {
        if (layoutLookup === null) {
          layoutLookup = buildGroupLayoutLookup(stageReflection);
        }
        const slotLookupKey =
          group < 65536 && binding < 65536 ? group * 65536 + binding : `${group}:${binding}`;
        layoutEntry = layoutLookup.get(slotLookupKey) || null;
      }

      const { kind, rawKind } = resolveDiagnosticBindingKind(raw, layoutEntry);

      // Parse or accept pre-normalized source
      let source = null;
      let sourceOk = true;
      if (raw.source === undefined || raw.source === null) {
        sourceOk = false;
        emit(
          group,
          binding,
          kind || 'unknown',
          DIAGNOSTIC_CODES.MISSING_SOURCE,
          'binding source (table, root_constants, root_descriptor, static_sampler, inline_sampler, sampler_heap, resource_heap, cbv_indexed_*_heap, lane_indexed_*_heap, or unresolved)',
          null,
          `@group(${group}) @binding(${binding}): missing binding source`,
          name,
          null
        );
      } else if (isNormalizedBindingSource(raw.source)) {
        source = raw.source;
      } else {
        try {
          source = parseBindingSource(raw.source, `bindings[${i}].source`);
        } catch (err) {
          sourceOk = false;
          emit(
            group,
            binding,
            kind || 'unknown',
            DIAGNOSTIC_CODES.INVALID_SOURCE,
            'valid WgslBindingSource object',
            raw.source,
            `@group(${group}) @binding(${binding}): invalid binding source (${err.message})`,
            name,
            null
          );
        }
      }

      if (source && source.kind === 'rt_arena') {
        if (
          group !== RT_ARENA_BIND_GROUP ||
          binding < RT_ARENA_FIRST_BINDING ||
          binding > RT_ARENA_LAST_BINDING
        ) {
          emit(
            group,
            binding,
            kind || 'unknown',
            DIAGNOSTIC_CODES.RT_ARENA_GROUP_CONFLICT,
            { group: RT_ARENA_BIND_GROUP, bindingRange: [RT_ARENA_FIRST_BINDING, RT_ARENA_LAST_BINDING] },
            { group, binding },
            `@group(${group}) @binding(${binding}): an rt_arena binding must be group ${RT_ARENA_BIND_GROUP}, binding ${RT_ARENA_FIRST_BINDING}..${RT_ARENA_LAST_BINDING}`,
            name,
            source
          );
        }
        continue;
      }

      if (source && source.kind === 'ro_pack') {
        if (
          group !== RO_PACK_BIND_GROUP ||
          binding !== RO_PACK_BINDING ||
          kind !== 'read_only_storage'
        ) {
          emit(
            group,
            binding,
            kind || 'unknown',
            DIAGNOSTIC_CODES.RO_PACK_GROUP_CONFLICT,
            { group: RO_PACK_BIND_GROUP, binding: RO_PACK_BINDING, kind: 'read_only_storage' },
            { group, binding, kind: kind || 'unknown' },
            `@group(${group}) @binding(${binding}): an ro_pack binding must be group ${RO_PACK_BIND_GROUP}, binding ${RO_PACK_BINDING}, kind "read_only_storage"`,
            name,
            source
          );
        }
        continue;
      }

      if (source && source.kind === 'st_spill') {
        if (
          group !== ST_SPILL_BIND_GROUP ||
          binding !== ST_SPILL_BINDING ||
          kind !== 'storage'
        ) {
          emit(
            group,
            binding,
            kind || 'unknown',
            DIAGNOSTIC_CODES.ST_SPILL_GROUP_CONFLICT,
            { group: ST_SPILL_BIND_GROUP, binding: ST_SPILL_BINDING, kind: 'storage' },
            { group, binding, kind: kind || 'unknown' },
            `@group(${group}) @binding(${binding}): an st_spill binding must be group ${ST_SPILL_BIND_GROUP}, binding ${ST_SPILL_BINDING}, kind "storage"`,
            name,
            source
          );
        }
        continue;
      }

      if (stageRtArenaMask !== 0 && group >= RT_ARENA_BIND_GROUP) {
        emit(
          group,
          binding,
          kind || 'unknown',
          DIAGNOSTIC_CODES.RT_ARENA_GROUP_CONFLICT,
          { maxGroup: RT_ARENA_BIND_GROUP - 1 },
          { group, rtArenaMask: stageRtArenaMask },
          `@group(${group}) @binding(${binding}): rt_arena stage cannot join bindings in group ${group} (runtime owns group ${RT_ARENA_BIND_GROUP})`,
          name,
          source
        );
      }
      if (stageHasRoPack && group >= RO_PACK_BIND_GROUP) {
        emit(
          group,
          binding,
          kind || 'unknown',
          DIAGNOSTIC_CODES.RO_PACK_GROUP_CONFLICT,
          { maxGroup: RO_PACK_BIND_GROUP - 1 },
          { group, hasRoPack: true },
          `@group(${group}) @binding(${binding}): ro_pack stage cannot join user bindings in group ${group} (runtime owns group ${RO_PACK_BIND_GROUP})`,
          name,
          source
        );
      }
      if (stageHasStSpill && group >= ST_SPILL_BIND_GROUP) {
        emit(
          group,
          binding,
          kind || 'unknown',
          DIAGNOSTIC_CODES.ST_SPILL_GROUP_CONFLICT,
          { maxGroup: ST_SPILL_BIND_GROUP - 1 },
          { group, hasStSpill: true },
          `@group(${group}) @binding(${binding}): st_spill stage cannot join user bindings in group ${group} (runtime owns group ${ST_SPILL_BIND_GROUP})`,
          name,
          source
        );
      }

      let cachedKey = null;
      const getKey = () => {
        if (cachedKey === null) {
          cachedKey = formatBindingSourceKey(group, binding, source);
        }
        return cachedKey;
      };

      let bindingFailed = !sourceOk;
      if (!kind) {
        bindingFailed = true;
        emit(
          group,
          binding,
          'unknown',
          DIAGNOSTIC_CODES.UNKNOWN_BINDING_KIND,
          ACCEPTED_BINDING_KINDS.slice(),
          rawKind,
          `${getKey()}: unrecognized binding kind ${JSON.stringify(rawKind)}`,
          name,
          source
        );
      }

      // Check min_binding_size_bytes alignment regardless of source join result
      const minBindingSizeBytes = extractMinBindingSizeBytes(raw, layoutEntry);
      if (minBindingSizeBytes !== null) {
        const isBufferKind =
          kind === 'uniform' || kind === 'storage' || kind === 'read_only_storage';
        if (
          typeof minBindingSizeBytes !== 'number' ||
          !Number.isInteger(minBindingSizeBytes) ||
          minBindingSizeBytes < 0
        ) {
          bindingFailed = true;
          emit(
            group,
            binding,
            kind || 'unknown',
            DIAGNOSTIC_CODES.MIN_BINDING_SIZE_MISALIGNED,
            {
              type: 'non-negative integer',
              alignment: kind === 'uniform' ? uniformAlign : storageAlign,
            },
            { minBindingSizeBytes },
            `${getKey()}: invalid min_binding_size_bytes ${JSON.stringify(minBindingSizeBytes)} (expected non-negative integer)`,
            name,
            source
          );
        } else if (isBufferKind && minBindingSizeBytes > 0) {
          const requiredAlign = kind === 'uniform' ? uniformAlign : storageAlign;
          const remainder = minBindingSizeBytes % requiredAlign;
          if (remainder !== 0) {
            const alignedSizeBytes =
              Math.ceil(minBindingSizeBytes / requiredAlign) * requiredAlign;
            bindingFailed = true;
            emit(
              group,
              binding,
              kind,
              DIAGNOSTIC_CODES.MIN_BINDING_SIZE_MISALIGNED,
              {
                alignment: requiredAlign,
                alignedSizeBytes,
              },
              {
                minBindingSizeBytes,
                remainder,
              },
              `${getKey()}: ${kind} min_binding_size_bytes (${minBindingSizeBytes}) is not aligned to ${requiredAlign} bytes (next aligned size: ${alignedSizeBytes})`,
              name,
              source
            );
          }
        } else if (!isBufferKind && kind && minBindingSizeBytes > 0) {
          bindingFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.MIN_BINDING_SIZE_UNEXPECTED,
            0,
            minBindingSizeBytes,
            `${getKey()}: non-buffer ${kind} binding should not specify non-zero min_binding_size_bytes (${minBindingSizeBytes})`,
            name,
            source
          );
        }
      }

      // Storage texture format check (matching runtime/gpu/stage_reflection.cpp:720)
      if (kind === 'storage_texture') {
        const fmt =
          raw.storage_format !== undefined && raw.storage_format !== null
            ? raw.storage_format
            : raw.storageFormat !== undefined && raw.storageFormat !== null
              ? raw.storageFormat
              : layoutEntry && layoutEntry.storageTexture
                ? layoutEntry.storageTexture.format
                : raw.storageTexture
                  ? raw.storageTexture.format
                  : null;
        if (fmt === null || fmt === 0 || fmt === '') {
          bindingFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.MISSING_STORAGE_FORMAT,
            'non-empty WebGPU storage texture format',
            fmt,
            `${getKey()}: a storage texture needs its format`,
            name,
            source
          );
        }
      }

      if (!sourceOk || !kind) {
        continue;
      }

      // Join source against root signature layout
      let resolvedClass = null;
      let resolvedParamIndex = null;
      let resolvedRegister = 0;
      let resolvedSpace = 0;
      let resolvedRootConstants = false;
      let resolvedHeap = null;
      let resolvedInlineSampler = false;
      let resolvedUnresolved = false;
      let resolvedBindingArraySize = 0;
      let synthesizedFallback = null;
      let joinFailed = false;

      if (source.kind === 'sampler_heap' || source.kind === 'resource_heap') {
        const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
        if ((source.kind === 'sampler_heap') !== samplerKind) {
          joinFailed = true;
          const heapLabel = source.kind === 'sampler_heap' ? 'sampler' : 'resource';
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.HEAP_KIND_MISMATCH,
            samplerKind ? 'sampler_heap' : 'resource_heap',
            source.kind,
            `${getKey()}: a ${kind} binding cannot come from the ${heapLabel} heap`,
            name,
            source
          );
        }

        if (source.kind === 'resource_heap' && source.resourceHeap === true) {
          const covering =
            source.userSgpr !== undefined
              ? findRootParameterCovering(rs.parameters, source.userSgpr)
              : null;
          if (!joinFailed) {
            resolvedParamIndex = covering ? covering.index : null;
            resolvedClass =
              kind === 'uniform'
                ? 'cbv'
                : kind === 'storage' || kind === 'storage_texture'
                  ? 'uav'
                  : 'srv';
            resolvedHeap = {
              kind: 'resource_heap',
              resourceHeap: true,
              parameterIndex: resolvedParamIndex,
              userSgpr: source.userSgpr !== undefined ? source.userSgpr : null,
            };
          }
        } else {
          const covering = findRootParameterCovering(rs.parameters, source.indexUserSgpr);
          if (!covering || covering.type !== 'constants') {
            joinFailed = true;
            emit(
              group,
              binding,
              kind,
              DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT,
              { userSgpr: source.indexUserSgpr, parameterType: 'constants' },
              covering
                ? {
                    userSgpr: source.indexUserSgpr,
                    parameterIndex: covering.index,
                    parameterType: covering.type,
                  }
                : { userSgpr: source.indexUserSgpr, parameterIndex: null, parameterType: null },
              `${getKey()}: s${source.indexUserSgpr} is not inside a root-constants parameter`,
              name,
              source
            );
          }
          if (!joinFailed) {
            resolvedParamIndex = covering.index;
            resolvedClass =
              kind === 'uniform'
                ? 'cbv'
                : samplerKind
                  ? 'sampler'
                  : kind === 'storage' || kind === 'storage_texture'
                    ? 'uav'
                    : 'srv';
            resolvedHeap = {
              kind: source.kind,
              parameterIndex: covering.index,
              dwordOffset: source.indexUserSgpr - covering.startSgpr,
              baseUserSgpr: source.baseUserSgpr,
              stride: source.stride,
              shift: source.indexShift,
            };
          }
        }
      } else if (
        source.kind === 'cbv_indexed_sampler_heap' ||
        source.kind === 'cbv_indexed_resource_heap'
      ) {
        const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
        const isSamplerHeap = source.kind === 'cbv_indexed_sampler_heap';
        if (isSamplerHeap !== samplerKind) {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.HEAP_KIND_MISMATCH,
            samplerKind ? 'cbv_indexed_sampler_heap' : 'cbv_indexed_resource_heap',
            source.kind,
            `${getKey()}: a ${kind} binding cannot come from the ${isSamplerHeap ? 'sampler' : 'resource'} heap`,
            name,
            source
          );
        } else {
          const cbvJoin = validateCbvDwordAgainstRootSignature(
            rs,
            source,
            getKey(),
            group,
            binding,
            kind,
            name,
            source,
            emit
          );
          if (!cbvJoin) {
            joinFailed = true;
          } else {
            resolvedParamIndex = cbvJoin.parameterIndex;
            resolvedClass =
              kind === 'uniform'
                ? 'cbv'
                : samplerKind
                  ? 'sampler'
                  : kind === 'storage' || kind === 'storage_texture'
                    ? 'uav'
                    : 'srv';
            resolvedHeap = {
              kind: source.kind,
              parameterIndex: cbvJoin.parameterIndex,
              cbvSource: cbvJoin.cbvSource,
              cbTableSlot: cbvJoin.cbTableSlot,
              byteOffset: source.byteOffset,
              bitOffset: source.bitOffset,
              mask: source.mask,
              shift: source.shift,
              stride: source.stride,
            };
            if (cbvJoin.indexOffset) {
              resolvedHeap.indexOffset = cbvJoin.indexOffset;
              resolvedHeap.index_offset = cbvJoin.indexOffset;
            }
            if (cbvJoin.cbvIndexOffset) {
              resolvedHeap.cbvIndexOffset = cbvJoin.cbvIndexOffset;
              resolvedHeap.cbv_index_offset = cbvJoin.cbvIndexOffset;
            }
          }
        }
      } else if (
        source.kind === 'lane_indexed_sampler_heap' ||
        source.kind === 'lane_indexed_resource_heap'
      ) {
        const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
        const isSamplerHeap = source.kind === 'lane_indexed_sampler_heap';
        if (isSamplerHeap !== samplerKind) {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.HEAP_KIND_MISMATCH,
            samplerKind ? 'lane_indexed_sampler_heap' : 'lane_indexed_resource_heap',
            source.kind,
            `${getKey()}: a ${kind} binding cannot come from the ${isSamplerHeap ? 'sampler' : 'resource'} heap`,
            name,
            source
          );
        } else {
          let wbJoin = null;
          if (source.hasWindowBase && source.windowBase) {
            wbJoin = validateCbvDwordAgainstRootSignature(
              rs,
              source.windowBase,
              getKey(),
              group,
              binding,
              kind,
              name,
              source,
              emit
            );
            if (!wbJoin) {
              joinFailed = true;
            }
          }
          if (!joinFailed && !bindingArraysEnabled) {
            joinFailed = true;
            laneIndexedBindingsCount += 1;
            emit(
              group,
              binding,
              kind,
              DIAGNOSTIC_CODES.BINDING_ARRAYS_UNSUPPORTED,
              { bindingArrays: true, maxCount: source.maxCount },
              { bindingArrays: false },
              `${getKey()}: lane-indexed heap window of ${source.maxCount} descriptors needs a binding array; consumer does not bind binding arrays`,
              name,
              source
            );
          } else if (!joinFailed) {
            laneIndexedArraysCount += 1;
            resolvedBindingArraySize = source.maxCount;
            resolvedParamIndex = wbJoin ? wbJoin.parameterIndex : null;
            resolvedClass =
              kind === 'uniform'
                ? 'cbv'
                : samplerKind
                  ? 'sampler'
                  : kind === 'storage' || kind === 'storage_texture'
                    ? 'uav'
                    : 'srv';
            resolvedHeap = {
              kind: source.kind,
              maxCount: source.maxCount,
              shift: source.shift,
              stride: source.stride,
              hasWindowBase: source.hasWindowBase,
              parameterIndex: wbJoin ? wbJoin.parameterIndex : null,
              cbvSource: wbJoin ? wbJoin.cbvSource : 'constant',
              cbTableSlot: wbJoin ? wbJoin.cbTableSlot : 0,
            };
            if (wbJoin && wbJoin.indexOffset) {
              resolvedHeap.indexOffset = wbJoin.indexOffset;
              resolvedHeap.index_offset = wbJoin.indexOffset;
            }
            if (wbJoin && wbJoin.cbvIndexOffset) {
              resolvedHeap.cbvIndexOffset = wbJoin.cbvIndexOffset;
              resolvedHeap.cbv_index_offset = wbJoin.cbvIndexOffset;
            }
          }
        }
      } else if (source.kind === 'unresolved') {
        if (kind === 'storage' || kind === 'storage_texture') {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.UNRESOLVED_WRITABLE_BINDING,
            ['uniform', 'read_only_storage', 'texture', 'sampler', 'comparison_sampler'],
            kind,
            `${getKey()}: a ${kind} binding cannot have an unresolved source`,
            name,
            source
          );
        } else {
          const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
          resolvedClass = kind === 'uniform' ? 'cbv' : samplerKind ? 'sampler' : 'srv';
          resolvedUnresolved = true;
          unresolvedCount += 1;
        }
      } else if (source.kind === 'inline_sampler') {
        const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
        if (!samplerKind) {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
            ACCEPTED_DESCRIPTOR_CLASS_LABELS[kind].slice(),
            formatDescriptorClass('sampler'),
            `${getKey()}: a ${kind} binding cannot take an inline sampler`,
            name,
            source
          );
        } else {
          resolvedClass = 'sampler';
          resolvedInlineSampler = true;
        }
      } else if (source.kind === 'static_sampler') {
        const idx = source.index;
        const samplerKind = kind === 'sampler' || kind === 'comparison_sampler';
        const missing =
          idx >= rs.staticSamplerCount ||
          (Array.isArray(rs.staticSamplers) &&
            (rs.staticSamplers[idx] === null || rs.staticSamplers[idx] === undefined));

        if (!samplerKind) {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
            ACCEPTED_DESCRIPTOR_CLASS_LABELS[kind].slice(),
            formatDescriptorClass('sampler'),
            `${getKey()}: a ${kind} binding cannot take a sampler`,
            name,
            source
          );
        } else if (missing) {
          if (allowStaticSamplerFallback) {
            synthesizedFallback = buildStaticSamplerFallbackEntry(
              { group, binding, name, kind },
              idx,
              DIAGNOSTIC_CODES.STATIC_SAMPLER_MISSING,
              `${getKey()}: missing static sampler ${idx} (root signature defines ${rs.staticSamplerCount}); synthesized default ${kind === 'comparison_sampler' ? 'comparison' : 'filtering'} sampler`
            );
            staticSamplerFallbacks.push(synthesizedFallback);
            resolvedClass = 'sampler';
            resolvedRegister = idx;
            resolvedSpace = 0;
          } else {
            joinFailed = true;
            emit(
              group,
              binding,
              kind,
              DIAGNOSTIC_CODES.STATIC_SAMPLER_MISSING,
              {
                staticSamplerCount: rs.staticSamplerCount,
                validRange: rs.staticSamplerCount > 0 ? [0, rs.staticSamplerCount - 1] : null,
              },
              { staticSamplerIndex: idx },
              `${getKey()}: no static sampler ${idx} (root signature defines ${rs.staticSamplerCount})`,
              name,
              source
            );
          }
        } else {
          const desc = Array.isArray(rs.staticSamplers) ? rs.staticSamplers[idx] : null;
          const explicitComparison = extractStaticSamplerComparisonMode(desc);
          if (explicitComparison !== null) {
            const wantsComparison = kind === 'comparison_sampler';
            if (wantsComparison !== explicitComparison) {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
                wantsComparison ? 'comparison_sampler' : 'filtering_sampler',
                explicitComparison ? 'comparison_sampler' : 'filtering_sampler',
                `${getKey()}: static sampler ${idx} is ${explicitComparison ? 'comparison' : 'filtering'} but binding expects ${kind}`,
                name,
                source
              );
            }
          }
          if (!joinFailed) {
            resolvedClass = 'sampler';
            if (isPlainObject(desc)) {
              const sReg =
                desc.shader_register !== undefined
                  ? desc.shader_register
                  : desc.shaderRegister !== undefined
                    ? desc.shaderRegister
                    : desc.register;
              const sSpace =
                desc.register_space !== undefined
                  ? desc.register_space
                  : desc.registerSpace !== undefined
                    ? desc.registerSpace
                    : desc.space;
              resolvedRegister = isNonNegativeInt(sReg) ? sReg : idx;
              resolvedSpace = isNonNegativeInt(sSpace) ? sSpace : 0;
            } else {
              resolvedRegister = idx;
            }
          }
        }
      } else {
        // table / root_constants / root_descriptor: root parameter must START at user_sgpr
        const param = findRootParameterStartingAt(rs.parameters, source.userSgpr);
        if (!param) {
          joinFailed = true;
          const covering = findRootParameterCovering(rs.parameters, source.userSgpr);
          const insideDetail = covering
            ? ` (inside root parameter ${covering.index} [${covering.type}] spanning s${covering.startSgpr}..s${covering.endSgpr - 1})`
            : '';
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.ROOT_PARAMETER_NOT_FOUND,
            {
              userSgpr: source.userSgpr,
              parameterType:
                source.kind === 'table'
                  ? 'table'
                  : source.kind === 'root_constants'
                    ? 'constants'
                    : ['cbv', 'srv', 'uav'],
            },
            {
              userSgpr: source.userSgpr,
              userDataBase: rs.userDataBase,
              coveringParameterIndex: covering ? covering.index : null,
              coveringParameterType: covering ? covering.type : null,
              availableStartSgprs: rs.parameters.map((p) => p.startSgpr),
            },
            `${getKey()}: no root parameter starts at s${source.userSgpr}${insideDetail}`,
            name,
            source
          );
        } else {
          resolvedParamIndex = param.index;
          const pname = `root parameter ${param.index}`;

          if (source.kind === 'table') {
            if (param.type !== 'table') {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
                'table',
                param.type,
                `${getKey()}: ${pname} is not a descriptor table (got ${param.type})`,
                name,
                source
              );
            } else if (source.tableByteOffset % rs.tableSlotBytes !== 0) {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.TABLE_OFFSET_UNALIGNED,
                { tableSlotBytes: rs.tableSlotBytes },
                {
                  tableByteOffset: source.tableByteOffset,
                  remainder: source.tableByteOffset % rs.tableSlotBytes,
                },
                `${getKey()}: ${pname} has no descriptor at byte offset ${source.tableByteOffset} (not a multiple of ${rs.tableSlotBytes} bytes)`,
                name,
                source
              );
            } else {
              const slot = source.tableByteOffset / rs.tableSlotBytes;
              const slotInfo = resolveTableSlot(param, slot);
              if (!slotInfo) {
                joinFailed = true;
                emit(
                  group,
                  binding,
                  kind,
                  DIAGNOSTIC_CODES.TABLE_DESCRIPTOR_MISSING,
                  {
                    parameterIndex: param.index,
                    tableByteOffset: source.tableByteOffset,
                    slot,
                  },
                  {
                    parameterIndex: param.index,
                    rangeCount: param.ranges.length,
                  },
                  `${getKey()}: ${pname} has no descriptor at byte offset ${source.tableByteOffset}`,
                  name,
                  source
                );
              } else {
                resolvedClass = slotInfo.cls;
                resolvedRegister = slotInfo.shaderRegister;
                resolvedSpace = slotInfo.registerSpace;
              }
            }
          } else if (source.kind === 'root_constants') {
            if (param.type !== 'constants') {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
                'constants',
                param.type,
                `${getKey()}: ${pname} is not root constants (got ${param.type})`,
                name,
                source
              );
            } else if (kind !== 'uniform') {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
                'uniform',
                kind,
                `${getKey()}: root constants bind as a uniform buffer only`,
                name,
                source
              );
            } else {
              resolvedClass = 'cbv';
              resolvedRegister = param.shaderRegister;
              resolvedSpace = param.registerSpace;
              resolvedRootConstants = true;
            }
          } else if (source.kind === 'root_descriptor') {
            if (param.type === 'table' && source.rootTableOffsetGiven === true) {
              const effOffset = source.tableByteOffset;
              if (effOffset % rs.tableSlotBytes !== 0) {
                joinFailed = true;
                emit(
                  group,
                  binding,
                  kind,
                  DIAGNOSTIC_CODES.TABLE_OFFSET_UNALIGNED,
                  { tableSlotBytes: rs.tableSlotBytes },
                  {
                    tableByteOffset: effOffset,
                    remainder: effOffset % rs.tableSlotBytes,
                  },
                  `${getKey()}: ${pname} has no descriptor at byte offset ${effOffset} (not a multiple of ${rs.tableSlotBytes} bytes)`,
                  name,
                  source
                );
              } else {
                const slot = effOffset / rs.tableSlotBytes;
                const slotInfo = resolveTableSlot(param, slot);
                if (!slotInfo) {
                  joinFailed = true;
                  emit(
                    group,
                    binding,
                    kind,
                    DIAGNOSTIC_CODES.TABLE_DESCRIPTOR_MISSING,
                    { parameterIndex: param.index, tableByteOffset: effOffset, slot },
                    { parameterIndex: param.index, rangeCount: param.ranges.length },
                    `${getKey()}: ${pname} has no descriptor at byte offset ${effOffset}`,
                    name,
                    source
                  );
                } else {
                  resolvedClass = slotInfo.cls;
                  resolvedRegister = slotInfo.shaderRegister;
                  resolvedSpace = slotInfo.registerSpace;
                  rootDescriptorTablesCount += 1;
                }
              }
            } else if (param.type !== 'cbv' && param.type !== 'srv' && param.type !== 'uav') {
              joinFailed = true;
              emit(
                group,
                binding,
                kind,
                DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH,
                ['cbv', 'srv', 'uav'],
                param.type,
                `${getKey()}: ${pname} is not a root descriptor (got ${param.type})`,
                name,
                source
              );
            } else {
              resolvedClass = param.type;
              resolvedRegister = param.shaderRegister;
              resolvedSpace = param.registerSpace;
            }
          }
        }
      }

      if (!joinFailed && !resolvedRootConstants && resolvedClass !== null) {
        const accepted = ACCEPTED_DESCRIPTOR_CLASSES[kind] || EMPTY_ARRAY;
        if (!accepted.includes(resolvedClass)) {
          joinFailed = true;
          emit(
            group,
            binding,
            kind,
            DIAGNOSTIC_CODES.DESCRIPTOR_TYPE_MISMATCH,
            (ACCEPTED_DESCRIPTOR_CLASS_LABELS[kind] || EMPTY_ARRAY).slice(),
            formatDescriptorClass(resolvedClass),
            `${getKey()}: a ${kind} binding cannot take a ${formatDescriptorClass(resolvedClass)}`,
            name,
            source
          );
        }
      }

      if (!joinFailed && !bindingFailed) {
        resolvedBindings.push({
          group,
          binding,
          name,
          kind,
          source,
          parameterIndex: resolvedParamIndex,
          registerClass: resolvedClass,
          shaderRegister: resolvedRegister,
          registerSpace: resolvedSpace,
          rootConstants: resolvedRootConstants,
          heap: resolvedHeap,
          inlineSampler: resolvedInlineSampler,
          inlineSamplerSdwords: resolvedInlineSampler ? source.sdwords.slice() : null,
          unresolved: resolvedUnresolved,
          bindingArraySize: resolvedBindingArraySize,
          minBindingSizeBytes: minBindingSizeBytes !== null ? minBindingSizeBytes : 0,
          synthesizedStaticSampler: Boolean(synthesizedFallback),
          fallbackDescriptor: synthesizedFallback ? synthesizedFallback.fallbackDescriptor : null,
        });
      }
    }

    return {
      ok: diagnostics.length === 0,
      stage,
      compute,
      userDataBase: rs.userDataBase,
      tableSlotBytes: rs.tableSlotBytes,
      rtArenaMask: stageRtArenaMask,
      hasRoPack: stageHasRoPack,
      hasStSpill: stageHasStSpill,
      rectListExpanded: stageRectListExpanded,
      bindingCount: checkedCount,
      resolvedBindings,
      diagnostics,
      staticSamplerFallbacks,
      summary: {
        totalBindings: checkedCount,
        resolvedCount: resolvedBindings.length,
        mismatchCount: diagnostics.length,
        synthesizedStaticSamplers: staticSamplerFallbacks.length,
        unresolvedBindings: unresolvedCount,
        laneIndexedBindings: laneIndexedBindingsCount,
        laneIndexedArrays: laneIndexedArraysCount,
        rootDescriptorTables: rootDescriptorTablesCount,
        codes: codeCounts,
      },
    };
  }


  // ---------------------------------------------------------------------------
  // ReflectionRegistry
  // ---------------------------------------------------------------------------


  /**
   * Registry for S6 shader reflection manifests with multi-stage bind group layout merging,
   * WebGPU PipelineLayout construction via `WebGpuPipelineCache`, and vertex buffer layout generation.
   */
  class ReflectionRegistry {
    /**
     * @param {{
     *   fetch?: typeof fetch,
     *   maxBindGroups?: number,
     *   maxNegativeLookupCacheSize?: number,
     *   maxLayoutDescriptorCacheSize?: number,
     *   maxVertexLayoutCacheSize?: number,
     * }} [options]
     */
    constructor(options = {}) {
      if (options !== undefined && !isPlainObject(options)) {
        throw new TypeError('ReflectionRegistry options must be an object');
      }
      this._fetch = typeof options.fetch === 'function' ? options.fetch : null;
      this._maxBindGroups =
        options.maxBindGroups !== undefined ? options.maxBindGroups : MAX_WEBGPU_BIND_GROUPS;
      if (
        !Number.isInteger(this._maxBindGroups) ||
        this._maxBindGroups < 1 ||
        this._maxBindGroups > MAX_REFLECTED_GROUPS
      ) {
        throw new RangeError(
          `maxBindGroups must be an integer in 1..${MAX_REFLECTED_GROUPS}, got ${this._maxBindGroups}`
        );
      }
      this._maxNegativeLookupCacheSize =
        options.maxNegativeLookupCacheSize !== undefined
          ? options.maxNegativeLookupCacheSize
          : DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE;
      if (
        !Number.isInteger(this._maxNegativeLookupCacheSize) ||
        this._maxNegativeLookupCacheSize < 0
      ) {
        throw new RangeError(
          `maxNegativeLookupCacheSize must be a non-negative integer, got ${this._maxNegativeLookupCacheSize}`
        );
      }
      this._maxLayoutDescriptorCacheSize =
        options.maxLayoutDescriptorCacheSize !== undefined
          ? options.maxLayoutDescriptorCacheSize
          : DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE;
      if (
        !Number.isInteger(this._maxLayoutDescriptorCacheSize) ||
        this._maxLayoutDescriptorCacheSize < 0
      ) {
        throw new RangeError(
          `maxLayoutDescriptorCacheSize must be a non-negative integer, got ${this._maxLayoutDescriptorCacheSize}`
        );
      }
      this._maxVertexLayoutCacheSize =
        options.maxVertexLayoutCacheSize !== undefined
          ? options.maxVertexLayoutCacheSize
          : DEFAULT_VERTEX_LAYOUT_CACHE_SIZE;
      if (
        !Number.isInteger(this._maxVertexLayoutCacheSize) ||
        this._maxVertexLayoutCacheSize < 0
      ) {
        throw new RangeError(
          `maxVertexLayoutCacheSize must be a non-negative integer, got ${this._maxVertexLayoutCacheSize}`
        );
      }

      this._shadersByHash = new Map();
      this._byHashBigInt = this._shadersByHash;
      this._byHashSafeInt = new Map();
      this._shadersByHex = new Map();
      this._shadersByBareHex = new Map();
      this._shadersByName = new Map();
      this._negativeHashCache = new Set();
      this._negativeQueryCache = new Set();
      this._layoutDescriptorCache = new Map();
      this._vertexLayoutCache = new Map();
      this._inFlightFetches = new Map();
      this._generation = 0;
      this._destroyed = false;
      this._limitScratch = {
        ok: true,
        stage: null,
        category: null,
        count: 0,
        limit: 0,
        reason: null,
      };
      this._bindGroupLayouts = new Map();
      this._pipelineLayouts = new Map();
      this._pipelines = new Map();
      this._reflectedLayoutCache = null;
      this._lastBglPipelineCache = null;
      this._lastBglPipelineCacheGen = -1;
      this._registerConvention = { source: 'dxc-spirv', shifts: { b: 0, t: 0, u: 0, s: 0 } };
      this._samplerHeapBindings = 0;
      this._resourceHeapStages = 0;
      this._resourceHeapBindings = 0;
      this._inlineSamplerStages = 0;
      this._inlineSamplerBindings = 0;
      this._vertexIndexStages = 0;
      this._unresolvedBindings = 0;
      this._cbvIndexedHeapBindings = 0;
      this._laneIndexedHeapBindings = 0;
      this._meshOutputStages = 0;
      this._rtArenaStages = 0;
      this._roPackStages = 0;
      this._stSpillStages = 0;
      this._rectListExpandedStages = 0;

      this._stats = {
        manifestsLoaded: 0,
        sidecarsLoaded: 0,
        layoutsBuilt: 0,
        pipelineLayoutsBuilt: 0,
        overLimitLayoutsSkipped: 0,
        vertexLayoutsBuilt: 0,
        layoutDescriptorCacheHits: 0,
        vertexLayoutCacheHits: 0,
        lookupHits: 0,
        lookupMisses: 0,
        fastHashLookups: 0,
        fastHashHits: 0,
        negativeLookupHits: 0,
        bindingConflicts: 0,
      };
    }

    _getReflectedLayoutCache() {
      if (this._reflectedLayoutCache !== null) {
        return this._reflectedLayoutCache;
      }
      const mod = resolveReflectedLayoutCacheModule();
      if (mod && typeof mod.createReflectedLayoutCache === 'function') {
        this._reflectedLayoutCache = mod.createReflectedLayoutCache();
      }
      return this._reflectedLayoutCache;
    }

    _invalidateLayoutCaches() {
      if (this._layoutDescriptorCache.size > 0) {
        this._layoutDescriptorCache.clear();
      }
      if (this._vertexLayoutCache.size > 0) {
        this._vertexLayoutCache.clear();
      }
      if (this._reflectedLayoutCache !== null) {
        this._reflectedLayoutCache.clear();
      }
      this._lastBglPipelineCache = null;
      this._lastBglPipelineCacheGen = -1;
    }

    _registerShaderRecord(shader, indexEntryNames = true, skipCacheInvalidation = false) {
      if (!skipCacheInvalidation) {
        this._invalidateLayoutCaches();
      }

      const previous = this._shadersByHash.get(shader.hash);
      if (previous) {
        this._samplerHeapBindings -= previous.samplerHeapBindings || 0;
        this._resourceHeapBindings -= previous.resourceHeapBindings || 0;
        this._inlineSamplerBindings -= previous.inlineSamplerBindings || 0;
        this._unresolvedBindings -= previous.unresolvedBindings || 0;
        this._cbvIndexedHeapBindings -= previous.cbvIndexedHeapBindings || 0;
        this._laneIndexedHeapBindings -= previous.laneIndexedHeapBindings || 0;
        if (previous.hasInlineSampler) {
          this._inlineSamplerStages -= 1;
        }
        if (previous.hasResourceHeap || (previous.resourceHeapBindings || 0) > 0) {
          this._resourceHeapStages -= 1;
        }
        if (previous.isVertexIndexStage) {
          this._vertexIndexStages -= 1;
        }
        if (previous.hasMeshOutput) {
          this._meshOutputStages -= 1;
        }
        if (previous.hasRtArena || (previous.rtArenaMask || 0) !== 0) {
          this._rtArenaStages -= 1;
        }
        if (previous.hasRoPack || isPlainObject(previous.roPack) || isPlainObject(previous.ro_pack)) {
          this._roPackStages -= 1;
        }
        if (previous.hasStSpill || isPlainObject(previous.stSpill) || isPlainObject(previous.st_spill)) {
          this._stSpillStages -= 1;
        }
        if (previous.rectListExpanded === true || previous.rect_list_expanded === true) {
          this._rectListExpandedStages -= 1;
        }
      }

      this._samplerHeapBindings += shader.samplerHeapBindings || 0;
      this._resourceHeapBindings += shader.resourceHeapBindings || 0;
      this._inlineSamplerBindings += shader.inlineSamplerBindings || 0;
      this._unresolvedBindings += shader.unresolvedBindings || 0;
      this._cbvIndexedHeapBindings += shader.cbvIndexedHeapBindings || 0;
      this._laneIndexedHeapBindings += shader.laneIndexedHeapBindings || 0;
      if (shader.hasInlineSampler) {
        this._inlineSamplerStages += 1;
      }
      if (shader.hasResourceHeap || (shader.resourceHeapBindings || 0) > 0) {
        this._resourceHeapStages += 1;
      }
      if (shader.isVertexIndexStage) {
        this._vertexIndexStages += 1;
      }
      if (shader.hasMeshOutput) {
        this._meshOutputStages += 1;
      }
      if (shader.hasRtArena || (shader.rtArenaMask || 0) !== 0) {
        this._rtArenaStages += 1;
      }
      if (shader.hasRoPack || isPlainObject(shader.roPack) || isPlainObject(shader.ro_pack)) {
        this._roPackStages += 1;
      }
      if (shader.hasStSpill || isPlainObject(shader.stSpill) || isPlainObject(shader.st_spill)) {
        this._stSpillStages += 1;
      }
      if (shader.rectListExpanded === true || shader.rect_list_expanded === true) {
        this._rectListExpandedStages += 1;
      }

      const bareHex = shader.bareHashHex || shader.hashHex.slice(2);
      this._shadersByHash.set(shader.hash, shader);
      if (shader.hash <= MAX_SAFE_INTEGER_BIGINT) {
        const safeInt = Number(shader.hash);
        this._byHashSafeInt.set(safeInt, shader);
        this._negativeHashCache.delete(safeInt);
      } else {
        this._negativeHashCache.delete(shader.hash);
      }
      this._shadersByHex.set(shader.hashHex, shader);
      this._shadersByBareHex.set(bareHex, shader);

      if (indexEntryNames) {
        this._indexShaderName(shader.entryPoint, shader);
        this._indexShaderName(`${shader.stage}:${shader.entryPoint}`, shader);
        if (shader.name && shader.name !== shader.entryPoint) {
          this._indexShaderName(shader.name, shader);
        }
      } else if (shader.name) {
        this._indexShaderName(shader.name, shader);
      }
    }

    /**
     * Parse and register an S6 reflection manifest (`layout-manifest.json`) or a
     * `playgta6-stage-reflection` v1 sidecar (`*.reflect.json`).
     * Multiple manifests/sidecars may be loaded; later entries overwrite matching hashes.
     *
     * @param {string | object} jsonOrObject
     * @returns {object} Parsed manifest or stage-reflection sidecar
     */
    loadManifest(jsonOrObject) {
      let input = decodeJsonPayloadInput(jsonOrObject);
      if (
        isPlainObject(input) &&
        input.schema === STAGE_REFLECTION_SCHEMA &&
        input.schema_version === undefined
      ) {
        const result = this.loadStageReflection(input);
        input = null;
        return result;
      }

      const parsed = parseReflectionManifest(input);
      input = null;
      this._destroyed = false;
      this._registerConvention = parsed.registerConvention;

      this._invalidateLayoutCaches();
      for (const [idHex, bgl] of parsed.bindGroupLayouts.entries()) {
        this._bindGroupLayouts.set(idHex, bgl);
      }
      for (const [idHex, pl] of parsed.pipelineLayouts.entries()) {
        this._pipelineLayouts.set(idHex, pl);
      }
      for (const shader of parsed.shaders.values()) {
        this._registerShaderRecord(shader, true, true);
      }
      if (this._negativeQueryCache.size > 0) {
        this._negativeQueryCache.clear();
      }
      for (const [key, pipeline] of parsed.pipelines.entries()) {
        this._pipelines.set(key, pipeline);
      }

      this._stats.manifestsLoaded += 1;
      return parsed;
    }

    /**
     * Parse and register a `playgta6-stage-reflection` v1 sidecar (`*.reflect.json`).
     *
     * @param {string | object} jsonOrObject
     * @returns {object} Parsed stage reflection sidecar
     */
    loadStageReflection(jsonOrObject) {
      const parsed = parseStageReflectionSidecar(jsonOrObject, {
        maxNegativeLookupCacheSize: this._maxNegativeLookupCacheSize,
      });
      this._destroyed = false;
      this._invalidateLayoutCaches();
      if (this._shadersByHash.size === 0) {
        // Fresh empty-registry fast path (99% boot path): all stage hashes within `parsed`
        // are already guaranteed unique by `parseStageReflectionSidecar`, so skip per-stage
        // overwrite probes and accumulate summary counters in O(1).
        const byHash = this._shadersByHash;
        const bySafeInt = this._byHashSafeInt;
        const byHex = this._shadersByHex;
        const byBareHex = this._shadersByBareHex;
        const byName = this._shadersByName;
        const hasNegHash = this._negativeHashCache.size > 0;
        for (const stage of parsed.stages.values()) {
          const h = stage.hash;
          byHash.set(h, stage);
          if (h <= MAX_SAFE_INTEGER_BIGINT) {
            bySafeInt.set(Number(h), stage);
          }
          byHex.set(stage.hashHex, stage);
          byBareHex.set(stage.bareHashHex || stage.hashHex.slice(2), stage);
          if (stage.name) {
            byName.set(stage.name, stage);
          }
        }
        if (hasNegHash) {
          this._negativeHashCache.clear();
        }
        this._samplerHeapBindings = parsed.samplerHeapBindings || 0;
        this._resourceHeapStages = parsed.resourceHeapStages || 0;
        this._resourceHeapBindings = parsed.resourceHeapBindings || 0;
        this._inlineSamplerStages = parsed.inlineSamplerStages || 0;
        this._inlineSamplerBindings = parsed.inlineSamplerBindings || 0;
        this._vertexIndexStages = parsed.vertexIndexStages || 0;
        this._unresolvedBindings = parsed.unresolvedBindings || 0;
        this._cbvIndexedHeapBindings = parsed.cbvIndexedHeapBindings || 0;
        this._laneIndexedHeapBindings = parsed.laneIndexedHeapBindings || 0;
        this._meshOutputStages = parsed.meshOutputStages || 0;
        this._rtArenaStages = parsed.rtArenaStages || 0;
        this._roPackStages = parsed.roPackStages || 0;
        this._stSpillStages = parsed.stSpillStages || 0;
        this._rectListExpandedStages = parsed.rectListExpandedStages || 0;
      } else {
        for (const stage of parsed.stages.values()) {
          this._registerShaderRecord(stage, false, true);
        }
      }
      if (this._negativeQueryCache.size > 0) {
        this._negativeQueryCache.clear();
      }
      this._stats.manifestsLoaded += 1;
      this._stats.sidecarsLoaded += 1;
      return parsed;
    }

    _indexShaderName(name, shader) {
      this._shadersByName.set(name, shader);
    }

    _fetchAndRegister(kind, url, fetchImpl, fetchInit) {
      const label = kind === 'sidecar' ? 'stage reflection sidecar' : 'reflection manifest';
      const methodName = kind === 'sidecar' ? 'loadStageReflectionUrl' : 'loadManifestUrl';
      if (typeof url !== 'string' || url.length === 0) {
        return Promise.reject(new TypeError('url must be a non-empty string'));
      }
      const fetcher = fetchImpl || this._fetch || globalThis.fetch;
      if (typeof fetcher !== 'function') {
        return Promise.reject(
          new ReflectionError(`No fetch implementation available for ${methodName}`, 'NO_FETCH')
        );
      }

      const canCoalesce =
        (fetchImpl === undefined || fetchImpl === null || fetchImpl === this._fetch) &&
        (fetchInit === undefined || fetchInit === null);
      const inFlightKey = canCoalesce ? `${kind}|${url}` : null;
      if (inFlightKey !== null) {
        const existing = this._inFlightFetches.get(inFlightKey);
        if (existing !== undefined) {
          return existing;
        }
      }

      const startGen = this._generation;
      const retries =
        fetchInit && typeof fetchInit.retries === 'number' && Number.isFinite(fetchInit.retries) && fetchInit.retries > 0
          ? Math.min(8, Math.floor(fetchInit.retries))
          : 0;
      const retryDelayMs =
        fetchInit &&
        typeof fetchInit.retryDelayMs === 'number' &&
        Number.isFinite(fetchInit.retryDelayMs) &&
        fetchInit.retryDelayMs > 0
          ? Math.floor(fetchInit.retryDelayMs)
          : 0;

      const runFetch = async () => {
        let lastErr = null;
        for (let attempt = 0; attempt <= retries; attempt += 1) {
          if (this._destroyed || this._generation !== startGen) {
            throw new ReflectionError(
              `Aborted ${label} fetch from "${url}" after registry clear/destroy`,
              'FETCH_ABORTED',
              { url }
            );
          }
          let response;
          try {
            response = await fetcher(url, fetchInit);
          } catch (err) {
            lastErr = err;
            const isAbort = err && err.name === 'AbortError';
            if (isAbort || attempt >= retries || this._destroyed || this._generation !== startGen) {
              throw err;
            }
            if (retryDelayMs > 0 && typeof setTimeout === 'function') {
              await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
            }
            continue;
          }

          if (!response || !response.ok) {
            const status = response ? response.status : 'unknown';
            const statusText = response && response.statusText ? ` ${response.statusText}` : '';
            const httpErr = new ReflectionError(
              `Failed to fetch ${label} from "${url}": HTTP ${status}${statusText}`,
              'FETCH_FAILED',
              { url, status }
            );
            const retryableHttp = typeof status === 'number' && status >= 500 && status <= 599;
            if (!retryableHttp || attempt >= retries || this._destroyed || this._generation !== startGen) {
              throw httpErr;
            }
            lastErr = httpErr;
            if (retryDelayMs > 0 && typeof setTimeout === 'function') {
              await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
            }
            continue;
          }

          let payload;
          try {
            if (typeof response.text === 'function') {
              payload = await response.text();
            } else if (typeof response.arrayBuffer === 'function') {
              payload = await response.arrayBuffer();
            } else if (typeof response.json === 'function') {
              payload = await response.json();
            } else {
              throw new ReflectionError(
                `Response for ${label} from "${url}" has no text(), arrayBuffer(), or json() reader`,
                'FETCH_FAILED',
                { url }
              );
            }
          } catch (err) {
            if (err instanceof ReflectionError) {
              throw err;
            }
            const readErr = new ReflectionError(
              `Failed to read ${label} body from "${url}": ${err instanceof Error ? err.message : String(err)}`,
              'FETCH_FAILED',
              { url }
            );
            if (attempt >= retries || this._destroyed || this._generation !== startGen) {
              throw readErr;
            }
            lastErr = readErr;
            if (retryDelayMs > 0 && typeof setTimeout === 'function') {
              await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
            }
            continue;
          }

          if (this._destroyed || this._generation !== startGen) {
            throw new ReflectionError(
              `Aborted ${label} registration from "${url}" after registry clear/destroy`,
              'FETCH_ABORTED',
              { url }
            );
          }

          return kind === 'sidecar' ? this.loadStageReflection(payload) : this.loadManifest(payload);
        }
        throw lastErr || new ReflectionError(`Failed to fetch ${label} from "${url}"`, 'FETCH_FAILED', { url });
      };

      const promise = runFetch();
      if (inFlightKey !== null) {
        this._inFlightFetches.set(inFlightKey, promise);
        promise.then(
          () => {
            if (this._inFlightFetches.get(inFlightKey) === promise) {
              this._inFlightFetches.delete(inFlightKey);
            }
          },
          () => {
            if (this._inFlightFetches.get(inFlightKey) === promise) {
              this._inFlightFetches.delete(inFlightKey);
            }
          }
        );
      }
      return promise;
    }

    /**
     * Fetch an S6 `layout-manifest.json` or `*.reflect.json` sidecar from a URL and register it.
     *
     * @param {string} url
     * @param {typeof fetch} [fetchImpl]
     * @param {RequestInit} [fetchInit]
     * @returns {Promise<object>} Parsed manifest or sidecar
     */
    loadManifestUrl(url, fetchImpl, fetchInit) {
      return this._fetchAndRegister('manifest', url, fetchImpl, fetchInit);
    }

    /**
     * Fetch a `playgta6-stage-reflection` v1 sidecar (`*.reflect.json`) from a URL and register it.
     *
     * @param {string} url
     * @param {typeof fetch} [fetchImpl]
     * @param {RequestInit} [fetchInit]
     * @returns {Promise<object>} Parsed stage reflection sidecar
     */
    loadStageReflectionUrl(url, fetchImpl, fetchInit) {
      return this._fetchAndRegister('sidecar', url, fetchImpl, fetchInit);
    }

    /**
     * Zero-allocation O(1) lookup of a registered shader/stage reflection by `BigInt` or
     * non-negative safe-integer hash, avoiding `'0x...'` hex string formatting and
     * normalization on hot PSO creation and draw probes (W318).
     *
     * Optionally filters by `stage` (`'vertex'`, `'fragment'`, `'pixel'`, `'compute'`, or
     * `SHADER_STAGE_BITS` bitmask). Unknown hashes are cached in a bounded negative-miss cache.
     *
     * @param {bigint | number} hashBigIntOrNum
     * @param {string | number | null | undefined} [stage]
     * @returns {object | undefined}
     */
    getStageByHashFast(hashBigIntOrNum, stage) {
      return lookupFastHash(
        hashBigIntOrNum,
        stage,
        this._byHashBigInt,
        this._byHashSafeInt,
        this._negativeHashCache,
        this._maxNegativeLookupCacheSize,
        this._stats
      );
    }

    /**
     * Fast O(1) lookup of a registered shader/stage reflection by `BigInt` hash, safe integer,
     * `'0x...'` hex string, bare 16-hex-char string, short hex string, or shader `name` /
     * `entry_point` / `"<stage>:<entry_point>"`.
     *
     * @param {bigint | string | number} hashOrName
     * @returns {object | undefined}
     */
    getShaderReflection(hashOrName) {
      if (typeof hashOrName === 'bigint' || typeof hashOrName === 'number') {
        return this.getStageByHashFast(hashOrName);
      }

      if (
        typeof hashOrName === 'string' &&
        this._maxNegativeLookupCacheSize > 0 &&
        hashOrName.length > 0 &&
        hashOrName.length <= MAX_NEGATIVE_STRING_KEY_LENGTH &&
        this._negativeQueryCache.has(hashOrName)
      ) {
        this._negativeQueryCache.delete(hashOrName);
        this._negativeQueryCache.add(hashOrName);
        this._stats.negativeLookupHits += 1;
        this._stats.lookupMisses += 1;
        return undefined;
      }

      const found = lookupByNormalizedHash(
        hashOrName,
        this._shadersByHex,
        this._shadersByBareHex,
        this._shadersByHash,
        this._shadersByName,
        this._byHashSafeInt
      );

      if (found !== undefined) {
        this._stats.lookupHits += 1;
      } else {
        if (
          typeof hashOrName === 'string' &&
          this._maxNegativeLookupCacheSize > 0 &&
          hashOrName.length > 0 &&
          hashOrName.length <= MAX_NEGATIVE_STRING_KEY_LENGTH
        ) {
          rememberBoundedNegativeKey(
            this._negativeQueryCache,
            hashOrName,
            this._maxNegativeLookupCacheSize
          );
        }
        this._stats.lookupMisses += 1;
      }
      return found;
    }

    /**
     * Fast O(1) lookup of a registered stage reflection by normalized hash or name.
     * Alias for `getShaderReflection(hashOrName)`.
     *
     * @param {bigint | string | number} hashOrName
     * @returns {object | undefined}
     */
    getStageReflection(hashOrName) {
      return this.getShaderReflection(hashOrName);
    }

    /**
     * Look up a pre-merged pipeline reflection from `manifest.pipelines` by `"0x...+0x..."` key
     * or by an array of shader hashes (in any order).
     *
     * @param {string | Array<bigint | string | number>} hashesOrKey
     * @returns {object | undefined}
     */
    getPipelineReflection(hashesOrKey) {
      if (typeof hashesOrKey === 'string') {
        const directRaw = this._pipelines.get(hashesOrKey);
        if (directRaw) return directRaw;
        const trimmed = hashesOrKey.trim();
        const direct = trimmed !== hashesOrKey ? this._pipelines.get(trimmed) : undefined;
        if (direct) return direct;
        const plusIdx = trimmed.indexOf('+');
        if (plusIdx < 0) {
          if (trimmed.length === 0) return undefined;
          const sh = this.getShaderReflection(trimmed);
          return sh ? this._pipelines.get(sh.hashHex) : undefined;
        }
        // Zero-array-alloc fast path for standard 2-stage "hashA+hashB" pipeline keys.
        if (trimmed.indexOf('+', plusIdx + 1) < 0) {
          const left = trimmed.slice(0, plusIdx).trim();
          const right = trimmed.slice(plusIdx + 1).trim();
          if (left.length > 0 && right.length > 0) {
            const s0 = this.getShaderReflection(left);
            if (!s0) return undefined;
            const s1 = this.getShaderReflection(right);
            if (!s1) return undefined;
            const cmp =
              STAGE_ORDER[s0.stage] - STAGE_ORDER[s1.stage] ||
              (s0.hash < s1.hash ? -1 : s0.hash > s1.hash ? 1 : 0);
            const key = cmp <= 0 ? `${s0.hashHex}+${s1.hashHex}` : `${s1.hashHex}+${s0.hashHex}`;
            return this._pipelines.get(key);
          }
        }
        const rawParts = trimmed.split('+');
        const parts = [];
        for (let i = 0; i < rawParts.length; i += 1) {
          const p = rawParts[i].trim();
          if (p.length > 0) {
            parts.push(p);
          }
        }
        if (parts.length > 0) {
          return this.getPipelineReflection(parts);
        }
        return undefined;
      }
      if (!Array.isArray(hashesOrKey) || hashesOrKey.length === 0) {
        return undefined;
      }
      const len = hashesOrKey.length;
      if (len === 1) {
        const sh = this.getShaderReflection(hashesOrKey[0]);
        return sh ? this._pipelines.get(sh.hashHex) : undefined;
      }
      if (len === 2) {
        const s0 = this.getShaderReflection(hashesOrKey[0]);
        if (!s0) return undefined;
        const s1 = this.getShaderReflection(hashesOrKey[1]);
        if (!s1) return undefined;
        const cmp =
          STAGE_ORDER[s0.stage] - STAGE_ORDER[s1.stage] ||
          (s0.hash < s1.hash ? -1 : s0.hash > s1.hash ? 1 : 0);
        const key = cmp <= 0 ? `${s0.hashHex}+${s1.hashHex}` : `${s1.hashHex}+${s0.hashHex}`;
        return this._pipelines.get(key);
      }
      const members = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const sh = this.getShaderReflection(hashesOrKey[i]);
        if (!sh) return undefined;
        members[i] = sh;
      }
      members.sort(
        (a, b) =>
          STAGE_ORDER[a.stage] - STAGE_ORDER[b.stage] ||
          (a.hash < b.hash ? -1 : a.hash > b.hash ? 1 : 0)
      );
      let canonicalKey = members[0].hashHex;
      for (let i = 1; i < len; i += 1) {
        canonicalKey += `+${members[i].hashHex}`;
      }
      return this._pipelines.get(canonicalKey);
    }

    /**
     * Resolve a list of shader hashes, names, or reflection objects into normalized
     * `ShaderReflection` objects.
     */
    _resolveSingleReflection(item, index) {
      if (isPlainObject(item)) {
        return item;
      }
      if (typeof item === 'bigint' || typeof item === 'string' || typeof item === 'number') {
        const refl = this.getShaderReflection(item);
        if (!refl) {
          throw new ShaderNotFoundError(item);
        }
        return refl;
      }
      throw new TypeError(
        `Shader specifier at index ${index} must be a shader hash, name, or reflection object`
      );
    }

    _resolveReflections(shaderHashesOrReflections) {
      const items = Array.isArray(shaderHashesOrReflections)
        ? shaderHashesOrReflections
        : shaderHashesOrReflections &&
            typeof shaderHashesOrReflections[Symbol.iterator] === 'function' &&
            typeof shaderHashesOrReflections !== 'string'
          ? Array.from(shaderHashesOrReflections)
          : [shaderHashesOrReflections];

      const resolved = new Array(items.length);
      for (let i = 0; i < items.length; i += 1) {
        resolved[i] = this._resolveSingleReflection(items[i], i);
      }
      return resolved;
    }

    /**
     * Merge one or more shaders (by hash, name, or reflection object) into WebGPU
     * `GPUBindGroupLayoutDescriptor[]` sorted by group (`0..3`) and ascending `binding`,
     * OR-ing `visibility` bitmasks across stages and rejecting incompatible collisions.
     *
     * Caches immutable descriptors in a bounded LRU cache keyed by registered stage hashes
     * and options (automatically invalidated on registry mutation, `onDeviceLost()`, or `clear()`).
     * Device-specific stage/binding limit guards (`options.device` / `options.limits`) are applied
     * cleanly on both cache hits and misses without ever poisoning cached descriptors.
     *
     * @param {Array<bigint | string | number | object> | bigint | string | number | object} shaderHashesOrReflections
     * @param {{ maxBindGroups?: number, requireLayoutComplete?: boolean, device?: object, limits?: object, enforceStageLimits?: boolean, throwOnStageLimitExceeded?: boolean, stageLimitTracker?: object, onStageLimitExceeded?: Function }} [options]
     * @returns {Array<{ entries: Array<object> }> | null}
     */
    buildBindGroupLayoutDescriptors(shaderHashesOrReflections, options = {}) {
      const maxBindGroups =
        options && options.maxBindGroups !== undefined ? options.maxBindGroups : this._maxBindGroups;
      if (!Number.isInteger(maxBindGroups) || maxBindGroups < 1 || maxBindGroups > MAX_REFLECTED_GROUPS) {
        throw new RangeError(
          `maxBindGroups must be an integer in 1..${MAX_REFLECTED_GROUPS}, got ${maxBindGroups}`
        );
      }
      const requireLayoutComplete = Boolean(options && options.requireLayoutComplete);
      const hasLimitGuard = Boolean(
        options &&
          typeof options === 'object' &&
          (options.device || options.limits || options.enforceStageLimits === true)
      );

      // Zero-array-alloc fast path for 1-stage and 2-stage calls (99.9% of draw/compute PSO lookups).
      let resolved = null;
      let singleResolved = null;
      let cacheKey = null;
      const isArr = Array.isArray(shaderHashesOrReflections);
      const isSingleInput =
        !isArr &&
        (typeof shaderHashesOrReflections === 'bigint' ||
          typeof shaderHashesOrReflections === 'string' ||
          typeof shaderHashesOrReflections === 'number' ||
          isPlainObject(shaderHashesOrReflections));

      if (isSingleInput || (isArr && shaderHashesOrReflections.length === 1)) {
        const r0 = this._resolveSingleReflection(
          isArr ? shaderHashesOrReflections[0] : shaderHashesOrReflections,
          0
        );
        singleResolved = r0;
        if (
          this._maxLayoutDescriptorCacheSize > 0 &&
          typeof r0.hash === 'bigint' &&
          typeof r0.hashHex === 'string' &&
          this._shadersByHash.get(r0.hash) === r0
        ) {
          cacheKey = `${maxBindGroups}|${requireLayoutComplete ? 1 : 0}|${r0.hashHex}`;
        }
      } else if (isArr && shaderHashesOrReflections.length === 2) {
        const r0 = this._resolveSingleReflection(shaderHashesOrReflections[0], 0);
        const r1 = this._resolveSingleReflection(shaderHashesOrReflections[1], 1);
        if (
          this._maxLayoutDescriptorCacheSize > 0 &&
          typeof r0.hash === 'bigint' &&
          typeof r0.hashHex === 'string' &&
          this._shadersByHash.get(r0.hash) === r0 &&
          typeof r1.hash === 'bigint' &&
          typeof r1.hashHex === 'string' &&
          this._shadersByHash.get(r1.hash) === r1
        ) {
          const h0 = r0.hashHex;
          const h1 = r1.hashHex;
          cacheKey =
            h0 <= h1
              ? `${maxBindGroups}|${requireLayoutComplete ? 1 : 0}|${h0}+${h1}`
              : `${maxBindGroups}|${requireLayoutComplete ? 1 : 0}|${h1}+${h0}`;
        }
        if (cacheKey !== null) {
          const cached2 = lruMapGet(this._layoutDescriptorCache, cacheKey);
          if (cached2 !== undefined) {
            this._stats.layoutDescriptorCacheHits += 1;
            const guarded2 = hasLimitGuard
              ? applyStageLimitGuardToDescriptors(cached2, options)
              : cached2;
            if (!guarded2) {
              this._stats.overLimitLayoutsSkipped += 1;
              return null;
            }
            this._stats.layoutsBuilt += guarded2.length;
            return guarded2;
          }
        }
        resolved = [r0, r1];
      } else {
        resolved = this._resolveReflections(shaderHashesOrReflections);
        cacheKey =
          this._maxLayoutDescriptorCacheSize > 0
            ? buildBindGroupLayoutCacheKey(
                resolved,
                this._shadersByHash,
                maxBindGroups,
                requireLayoutComplete
              )
            : null;
      }

      if (cacheKey !== null) {
        const cached = lruMapGet(this._layoutDescriptorCache, cacheKey);
        if (cached !== undefined) {
          this._stats.layoutDescriptorCacheHits += 1;
          const guarded = hasLimitGuard
            ? applyStageLimitGuardToDescriptors(cached, options)
            : cached;
          if (!guarded) {
            this._stats.overLimitLayoutsSkipped += 1;
            return null;
          }
          this._stats.layoutsBuilt += guarded.length;
          return guarded;
        }
      }

      try {
        const freeze = cacheKey !== null;
        const out = buildBindGroupLayoutDescriptors(
          resolved !== null ? resolved : singleResolved,
          {
            maxBindGroups,
            requireLayoutComplete,
            freeze,
          }
        );
        if (freeze) {
          lruMapSet(this._layoutDescriptorCache, cacheKey, out, this._maxLayoutDescriptorCacheSize);
        }
        const guarded = hasLimitGuard ? applyStageLimitGuardToDescriptors(out, options) : out;
        if (!guarded) {
          this._stats.overLimitLayoutsSkipped += 1;
          return null;
        }
        this._stats.layoutsBuilt += guarded.length;
        return guarded;
      } catch (err) {
        if (err instanceof BindingConflictError) {
          this._stats.bindingConflicts += 1;
        }
        throw err;
      }
    }

    /**
     * Build deduplicated `GPUBindGroupLayout`s via `pipelineCache.createBindGroupLayoutFromReflection(...)`
     * (falling back to `device.createBindGroupLayout(...)` when no `pipelineCache` is provided)
     * and construct a WebGPU `GPUPipelineLayout` via `device.createPipelineLayout({ bindGroupLayouts })`.
     *
     * @param {GPUDevice} device
     * @param {object | null | undefined} pipelineCache
     * @param {Array<bigint | string | number | object> | bigint | string | number | object} shaderHashesOrReflections
     * @param {{ label?: string, maxBindGroups?: number, requireLayoutComplete?: boolean }} [options]
     * @returns {GPUPipelineLayout | null}
     */
    buildPipelineLayout(device, pipelineCache, shaderHashesOrReflections, options = {}) {
      if (!device || typeof device.createPipelineLayout !== 'function') {
        throw new TypeError('device must provide a createPipelineLayout(descriptor) method');
      }

      const hasDescOpts =
        options && typeof options === 'object' &&
        (options.maxBindGroups !== undefined || options.requireLayoutComplete !== undefined);
      const descOptions = hasDescOpts
        ? { maxBindGroups: options.maxBindGroups, requireLayoutComplete: options.requireLayoutComplete }
        : undefined;
      const descriptors = this.buildBindGroupLayoutDescriptors(shaderHashesOrReflections, descOptions);
      if (!descriptors) {
        this._stats.overLimitLayoutsSkipped += 1;
        return null;
      }

      const layoutCache = this._getReflectedLayoutCache();
      if (layoutCache !== null && pipelineCache && typeof pipelineCache._generation === 'number') {
        if (this._lastBglPipelineCache === pipelineCache && this._lastBglPipelineCacheGen !== pipelineCache._generation) {
          layoutCache.clearDevice(device);
        }
        this._lastBglPipelineCache = pipelineCache;
        this._lastBglPipelineCacheGen = pipelineCache._generation;
      }

      if (!(options && options.bypassStageLimitGuard === true) && typeof checkBindGroupLayoutDescriptorsLimits === 'function') {
        const hasCustomLimits = Boolean(options && options.limits);
        const allowVsWritable = Boolean(options && options.allowVertexWritableStorage === true);
        const limitCheck =
          layoutCache !== null && !hasCustomLimits && !allowVsWritable && Object.isFrozen(descriptors)
            ? layoutCache.getCachedLimitCheck(
                device, descriptors, invokeCachedDescriptorLimitCheck, device, options, this._limitScratch
              )
            : checkBindGroupLayoutDescriptorsLimits(
                descriptors, hasCustomLimits ? options.limits : device, options, this._limitScratch
              );
        if (limitCheck && !limitCheck.ok) {
          if (
            options &&
            (options.stageLimitTracker || typeof options.onStageLimitExceeded === 'function' || options.throwOnStageLimitExceeded === true)
          ) {
            applyStageLimitGuardToDescriptors(descriptors, {
              device,
              limits: options.limits,
              enforceStageLimits: true,
              allowVertexWritableStorage: options.allowVertexWritableStorage,
              stageLimitTracker: options.stageLimitTracker,
              onStageLimitExceeded: options.onStageLimitExceeded,
              throwOnStageLimitExceeded: options.throwOnStageLimitExceeded,
            });
          }
          this._stats.overLimitLayoutsSkipped += 1;
          return null;
        }
      }
      const bindGroupLayouts = new Array(descriptors.length);

      const useReflectionCache =
        Boolean(pipelineCache) && typeof pipelineCache.createBindGroupLayoutFromReflection === 'function';
      const useBasicCache =
        !useReflectionCache && Boolean(pipelineCache) && typeof pipelineCache.getOrCreateBindGroupLayout === 'function';

      if (!useReflectionCache && !useBasicCache && typeof device.createBindGroupLayout !== 'function') {
        throw new TypeError('device must provide createBindGroupLayout(descriptor) when no pipelineCache is supplied');
      }

      const bglMode = useReflectionCache ? 1 : useBasicCache ? 2 : 0;
      const trackPipelineCacheHits =
        bglMode > 0 && Boolean(pipelineCache._stats) && typeof pipelineCache._stats.layoutHits === 'number';
      for (let g = 0; g < descriptors.length; g += 1) {
        const desc = descriptors[g];
        let bgl;
        if (layoutCache !== null && Object.isFrozen(desc)) {
          const prevHits = layoutCache._stats.bglHits;
          bgl = layoutCache.getOrCreateCachedBindGroupLayout(
            device, desc, invokeCachedBglCreate, pipelineCache, device, bglMode
          );
          if (bgl && trackPipelineCacheHits && layoutCache._stats.bglHits > prevHits) {
            pipelineCache._stats.layoutHits += 1;
          }
        } else {
          bgl = invokeCachedBglCreate(desc, pipelineCache, device, bglMode);
        }
        if (!bgl) {
          this._stats.overLimitLayoutsSkipped += 1;
          return null;
        }
        bindGroupLayouts[g] = bgl;
      }

      const explicitLabel = options && typeof options.label === 'string' && options.label.length > 0 ? options.label : '';
      const useCachedPipelineLayout =
        layoutCache !== null && (explicitLabel.length === 0 || (options && options.cachePipelineLayout === true));
      const pipelineLayout = useCachedPipelineLayout
        ? layoutCache.getOrCreateCachedPipelineLayout(device, bindGroupLayouts, explicitLabel || undefined)
        : device.createPipelineLayout(explicitLabel ? { label: explicitLabel, bindGroupLayouts } : { bindGroupLayouts });
      if (!pipelineLayout) {
        return null;
      }
      if (options && options.outDetails && typeof options.outDetails === 'object') {
        options.outDetails.bindGroupLayouts = bindGroupLayouts;
        options.outDetails.groupDescriptors = descriptors;
      }
      this._stats.pipelineLayoutsBuilt += 1;
      return pipelineLayout;
    }

    /**
     * Build WebGPU `GPUVertexBufferLayout[]` from a vertex shader reflection (object, hash,
     * name, or raw `vertex_inputs` array) and optional explicit byte stride.
     *
     * Caches immutable layouts in a bounded LRU cache keyed by registered vertex stage hash
     * and options (automatically invalidated on registry mutation or `clear()`).
     *
     * @param {object | Array<object> | bigint | string | number} vertexReflection
     * @param {number | object} [strideOrOptions]
     * @param {object} [extraOptions]
     * @returns {Array<{ arrayStride: number, stepMode: string, attributes: Array<{ shaderLocation: number, offset: number, format: string }> }>}
     */
    buildVertexBufferLayouts(vertexReflection, strideOrOptions, extraOptions) {
      let target = vertexReflection;
      if (
        typeof vertexReflection === 'bigint' ||
        typeof vertexReflection === 'string' ||
        typeof vertexReflection === 'number'
      ) {
        const refl = this.getShaderReflection(vertexReflection);
        if (!refl) {
          throw new ShaderNotFoundError(vertexReflection);
        }
        target = refl;
      }

      let cacheKey = null;
      if (
        this._maxVertexLayoutCacheSize > 0 &&
        target !== null &&
        typeof target === 'object' &&
        typeof target.hash === 'bigint' &&
        typeof target.hashHex === 'string' &&
        this._shadersByHash.get(target.hash) === target
      ) {
        cacheKey = buildVertexLayoutCacheKey(target, strideOrOptions, extraOptions);
      }

      if (cacheKey !== null) {
        const cached = lruMapGet(this._vertexLayoutCache, cacheKey);
        if (cached !== undefined) {
          this._stats.vertexLayoutCacheHits += 1;
          this._stats.vertexLayoutsBuilt += 1;
          return cached;
        }
      }

      const layouts = buildVertexBufferLayouts(target, strideOrOptions, extraOptions);
      const out = cacheKey !== null ? deepFreezeVertexBufferLayouts(layouts) : layouts;
      if (cacheKey !== null) {
        lruMapSet(this._vertexLayoutCache, cacheKey, out, this._maxVertexLayoutCacheSize);
      }
      this._stats.vertexLayoutsBuilt += 1;
      return out;
    }

    /**
     * Validate a registered shader (by hash, name, or reflection object) against a root
     * signature layout using `diagnoseStageBindings`.
     *
     * @param {bigint | string | number | object} shaderHashOrReflection
     * @param {object} rootSignatureSpec
     * @param {object} [options]
     * @returns {object}
     */
    diagnoseStageBindings(shaderHashOrReflection, rootSignatureSpec, options = {}) {
      const [resolved] = this._resolveReflections(shaderHashOrReflection);
      return diagnoseStageBindings(resolved, rootSignatureSpec, options);
    }

    /**
     * Detect missing `static_sampler` slots on a registered shader (by hash, name, or
     * reflection object) and return fallback sampler metadata via `synthesizeMissingStaticSamplers`.
     *
     * @param {bigint | string | number | object} shaderHashOrReflection
     * @param {object | null | undefined} [rootSignatureSpec]
     * @param {object} [options]
     * @returns {object}
     */
    synthesizeMissingStaticSamplers(shaderHashOrReflection, rootSignatureSpec = null, options = {}) {
      const [resolved] = this._resolveReflections(shaderHashOrReflection);
      return synthesizeMissingStaticSamplers(resolved, rootSignatureSpec, options);
    }

    /**
     * Reset cumulative telemetry counters (`lookupHits`, `lookupMisses`, `fastHashLookups`,
     * `fastHashHits`, `negativeLookupHits`, `manifestsLoaded`, `sidecarsLoaded`,
     * `layoutsBuilt`, `pipelineLayoutsBuilt`, `vertexLayoutsBuilt`,
     * `layoutDescriptorCacheHits`, `vertexLayoutCacheHits`, `bindingConflicts`)
     * without clearing indexed shaders or stages.
     */
    resetStats() {
      this._stats.manifestsLoaded = 0;
      this._stats.sidecarsLoaded = 0;
      this._stats.layoutsBuilt = 0;
      this._stats.pipelineLayoutsBuilt = 0;
      this._stats.overLimitLayoutsSkipped = 0;
      this._stats.vertexLayoutsBuilt = 0;
      this._stats.layoutDescriptorCacheHits = 0;
      this._stats.vertexLayoutCacheHits = 0;
      this._stats.lookupHits = 0;
      this._stats.lookupMisses = 0;
      this._stats.fastHashLookups = 0;
      this._stats.fastHashHits = 0;
      this._stats.negativeLookupHits = 0;
      this._stats.bindingConflicts = 0;
    }

    /**
     * Clear all loaded manifests and optionally reset telemetry counters.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    clear(options = {}) {
      this._generation += 1;
      this._inFlightFetches.clear();
      this._shadersByHash.clear();
      this._byHashSafeInt.clear();
      this._shadersByHex.clear();
      this._shadersByBareHex.clear();
      this._shadersByName.clear();
      this._negativeHashCache.clear();
      this._negativeQueryCache.clear();
      this._layoutDescriptorCache.clear();
      this._vertexLayoutCache.clear();
      if (this._reflectedLayoutCache !== null) {
        this._reflectedLayoutCache.clear({ resetStats: Boolean(options && options.resetStats) });
      }
      this._lastBglPipelineCache = null;
      this._lastBglPipelineCacheGen = -1;
      this._bindGroupLayouts.clear();
      this._pipelineLayouts.clear();
      this._pipelines.clear();
      this._samplerHeapBindings = 0;
      this._resourceHeapStages = 0;
      this._resourceHeapBindings = 0;
      this._inlineSamplerStages = 0;
      this._inlineSamplerBindings = 0;
      this._vertexIndexStages = 0;
      this._unresolvedBindings = 0;
      this._cbvIndexedHeapBindings = 0;
      this._laneIndexedHeapBindings = 0;
      this._meshOutputStages = 0;
      this._rtArenaStages = 0;
      this._roPackStages = 0;
      this._stSpillStages = 0;
      this._rectListExpandedStages = 0;

      if (options && options.resetStats) {
        this.resetStats();
      }
    }

    /**
     * Handle WebGPU `device.lost`: invalidate all derived layout descriptor caches and
     * negative-lookup caches cleanly so a recreated device with different limits never
     * inherits stale cached layouts. Keeps parsed CPU reflection metadata intact unless
     * `options.clearReflections === true`.
     *
     * @param {{ clearReflections?: boolean, resetStats?: boolean }} [options]
     */
    onDeviceLost(options = {}) {
      this._invalidateLayoutCaches();
      this._negativeHashCache.clear();
      this._negativeQueryCache.clear();
      if (options && options.clearReflections === true) {
        this.clear({ resetStats: Boolean(options.resetStats) });
      }
    }

    /**
     * Reset all loaded reflections, bounded caches, and telemetry counters cleanly.
     *
     * @param {{ resetStats?: boolean }} [options]
     */
    reset(options = {}) {
      const resetStats = !options || options.resetStats !== false;
      this._destroyed = false;
      this.clear({ resetStats });
    }

    /**
     * Tear down all loaded reflections, bounded caches, in-flight fetches, telemetry counters,
     * and fetch handle.
     */
    destroy() {
      this._destroyed = true;
      this.clear({ resetStats: true });
      this._fetch = null;
    }

    /**
     * Return a telemetry snapshot for the registry.
     */
    getStats() {
      const stagesIndexed = this._shadersByHash.size;
      const lookupHits = sanitizeNonNegativeInt(this._stats.lookupHits);
      const lookupMisses = sanitizeNonNegativeInt(this._stats.lookupMisses);
      const fastHashLookups = sanitizeNonNegativeInt(this._stats.fastHashLookups);
      const fastHashHits = Math.min(
        sanitizeNonNegativeInt(this._stats.fastHashHits),
        fastHashLookups
      );
      const negativeLookupHits = Math.min(
        sanitizeNonNegativeInt(this._stats.negativeLookupHits),
        lookupMisses
      );
      const layoutDescriptorCacheHits = sanitizeNonNegativeInt(
        this._stats.layoutDescriptorCacheHits
      );
      const vertexLayoutCacheHits = sanitizeNonNegativeInt(this._stats.vertexLayoutCacheHits);
      return {
        manifestsLoaded: this._stats.manifestsLoaded,
        sidecarsLoaded: this._stats.sidecarsLoaded,
        shaderCount: stagesIndexed,
        stageCount: stagesIndexed,
        stagesIndexed,
        bindGroupLayoutCount: this._bindGroupLayouts.size,
        pipelineLayoutCount: this._pipelineLayouts.size,
        pipelineCount: this._pipelines.size,
        layoutsBuilt: this._stats.layoutsBuilt,
        pipelineLayoutsBuilt: this._stats.pipelineLayoutsBuilt,
        overLimitLayoutsSkipped: this._stats.overLimitLayoutsSkipped,
        vertexLayoutsBuilt: this._stats.vertexLayoutsBuilt,
        layoutDescriptorCacheHits,
        vertexLayoutCacheHits,
        lookupHits,
        lookupMisses,
        lookupHitRate: computeLookupHitRate(lookupHits, lookupMisses),
        fastHashLookups,
        fastHashHits,
        negativeLookupHits,
        bindingConflicts: this._stats.bindingConflicts,
        samplerHeapBindings: this._samplerHeapBindings,
        resourceHeapStages: this._resourceHeapStages,
        resourceHeapBindings: this._resourceHeapBindings,
        inlineSamplerStages: this._inlineSamplerStages,
        inlineSamplerBindings: this._inlineSamplerBindings,
        vertexIndexStages: this._vertexIndexStages,
        unresolvedBindings: this._unresolvedBindings,
        cbvIndexedHeapBindings: this._cbvIndexedHeapBindings,
        laneIndexedHeapBindings: this._laneIndexedHeapBindings,
        meshOutputStages: this._meshOutputStages,
        rtArenaStages: this._rtArenaStages,
        roPackStages: this._roPackStages,
        stSpillStages: this._stSpillStages,
        rectListExpandedStages: this._rectListExpandedStages,
      };
    }
  }

  const exportedApi = {
    LAYOUT_MANIFEST_SCHEMA_VERSION,
    STAGE_REFLECTION_SCHEMA,
    STAGE_REFLECTION_VERSION,
    STAGE_REFLECTION_MIN_VERSION,
    STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET,
    STAGE_REFLECTION_VERSION_UNRESOLVED,
    STAGE_REFLECTION_MAX_VERSION,
    MAX_WEBGPU_BIND_GROUPS,
    MAX_HEAP_INDEX_SHIFT,
    MAX_LANE_INDEXED_WINDOW,
    MAX_MESH_VERTICES,
    MAX_MESH_PRIMITIVES,
    MAX_MESH_ATTRIBUTES,
    RT_ARENA_BIND_GROUP,
    RT_ARENA_FIRST_BINDING,
    RT_ARENA_LAST_BINDING,
    RT_ARENA_FULL_MASK,
    RO_PACK_BIND_GROUP,
    RO_PACK_BINDING,
    RO_PACK_MAX_ENTRIES,
    ST_SPILL_BIND_GROUP,
    ST_SPILL_BINDING,
    ST_SPILL_MAX_ENTRIES,
    INLINE_SAMPLER_SDWORD_COUNT,
    GRAPHICS_USER_DATA_BASE,
    COMPUTE_USER_DATA_BASE,
    MESH_USER_DATA_BASE,
    TABLE_SLOT_BYTES,
    UNIFORM_MIN_BINDING_SIZE_ALIGNMENT,
    STORAGE_MIN_BINDING_SIZE_ALIGNMENT,
    DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE,
    DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE,
    DEFAULT_VERTEX_LAYOUT_CACHE_SIZE,
    DEFAULT_WEBGPU_LAYOUT_LIMITS,
    DIAGNOSTIC_CODES,
    SHADER_STAGE_BITS,
    VERTEX_FORMAT_BYTE_SIZES,
    ReflectionError,
    ManifestValidationError,
    BindingConflictError,
    ShaderNotFoundError,
    VertexLayoutError,
    fnv1a64,
    normalizeShaderHash,
    formatShaderHash,
    computeBindGroupLayoutHash,
    computePipelineLayoutHash,
    decodeJsonPayloadInput,
    clearParserCaches,
    createBoundedLayoutCache,
    parseBindingSource,
    parseMeshOutputLayout,
    parseRoPackLayout,
    parseStSpillLayout,
    parseReflectionManifest,
    parseStageReflectionSidecar,
    isValidCbvIndexStride,
    formatBindingSourceKey,
    scaleHeapIndex,
    evaluateCbvDword,
    evaluateCbvHeapByteOffset,
    buildBindGroupLayoutDescriptors,
    checkBindGroupLayoutDescriptorsLimits,
    checkVertexBufferLayoutsLimits,
    buildVertexBufferLayouts,
    diagnoseStageBindings,
    synthesizeMissingStaticSamplers,
    ReflectionRegistry,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ReflectionLoader = exportedApi;
  } else if (root) {
    root.PlayGta6ReflectionLoader = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
