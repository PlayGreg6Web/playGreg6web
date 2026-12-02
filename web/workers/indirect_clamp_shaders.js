'use strict';

// Cross-GPU WGSL indirect-argument clamp compute shaders, layout builders, parameter packing,
// WeakMap device-scoped pipeline caching, and GpuIndirectClampPass executor (W378 / G66).
// Zero external dependencies; dual UMD export for classic Web Workers
// (globalThis.PlayGta6IndirectClampShaders) and Node.js CommonJS (module.exports).

(function (root) {
  const U32_MAX = 0xffffffff;
  const INDIRECT_OFFSET_ALIGNMENT = 4;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;
  const DEFAULT_MAX_INDIRECT_BATCH_COUNT = 4096;
  const DEFAULT_CLAMP_WORKGROUP_SIZE = 64;
  const CLAMP_PARAMS_UNIFORM_BYTES = 48; // 12 x u32
  const CLAMP_PARAMS_SLOT_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
  const DISPATCH_MESH_CLAMP_OUTPUT_BYTES = 28; // 12B dispatch + 16B drawIndirect pair (G66 #1537)
  const DEFAULT_CLAMP_PARAMS_SLOTS = 64;
  const DEFAULT_CLAMP_OUTPUT_BYTES = 65536; // 64 KiB managed clamped indirect ring

  // WebGPU GPUBufferUsage bitmask values with headless/Node fallbacks.
  const BUFFER_USAGE = Object.freeze({
    COPY_SRC:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_SRC === 'number'
        ? GPUBufferUsage.COPY_SRC
        : 0x0004,
    COPY_DST:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
        ? GPUBufferUsage.COPY_DST
        : 0x0008,
    UNIFORM:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.UNIFORM === 'number'
        ? GPUBufferUsage.UNIFORM
        : 0x0040,
    STORAGE:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.STORAGE === 'number'
        ? GPUBufferUsage.STORAGE
        : 0x0080,
    INDIRECT:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.INDIRECT === 'number'
        ? GPUBufferUsage.INDIRECT
        : 0x0100,
  });

  const SHADER_STAGE_COMPUTE =
    typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number'
      ? GPUShaderStage.COMPUTE
      : 0x0004;

  const INDIRECT_CLAMP_KIND = Object.freeze({
    DRAW: 'draw',
    DRAW_INDEXED: 'drawIndexed',
    DISPATCH: 'dispatch',
    DISPATCH_MESH: 'dispatchMesh',
  });

  const RANGE_NOT_INDIRECT = 3;
  const RANGE_DESTROYED_BUFFER = 4;
  const RANGE_MISALIGNED_OFFSET = 5;
  const RANGE_OUT_OF_BOUNDS = 8;

  function createStandaloneEmptyStats() {
    return {
      indirectDrawsEncoded: 0,
      indirectIndexedDrawsEncoded: 0,
      indirectDispatchesEncoded: 0,
      boundsRejectedCount: 0,
      zeroBatchSkips: 0,
      batchLimitRejectedCount: 0,
      batchClampedCount: 0,
      indirectDraws: 0,
      indirectIndexedDraws: 0,
      indirectDispatches: 0,
      clampedOrSkippedInvalid: 0,
      maxMultiDrawCount: 0,
      validatedIndirectDraws: 0,
      skippedOutOfBoundsDraws: 0,
      skippedMisalignedDraws: 0,
      skippedZeroCountDraws: 0,
      batchesDispatched: 0,
      commandsValidated: 0,
      zeroCountElided: 0,
      outOfBoundsElided: 0,
      gpuClampPassesEncoded: 0,
      gpuClampCommandsClamped: 0,
      gpuClampPipelinesCreated: 0,
      gpuClampPipelineCacheHits: 0,
      gpuClampFirstInstanceZeroed: 0,
      gpuClampCountBuffersBound: 0,
      meshOrchestrationsEncoded: 0,
      meshIndirectDispatches: 0,
      meshZeroCountElided: 0,
    };
  }

  let _localModuleStats = createStandaloneEmptyStats();

  const _standaloneTelemetry = {
    createEmptyStats: createStandaloneEmptyStats,
    recordStat(field, delta = 1, instanceStats = null) {
      if (!delta) return;
      _localModuleStats[field] += delta;
      if (instanceStats) instanceStats[field] += delta;
    },
    recordBoundsRejection(instanceStats = null) {
      _localModuleStats.boundsRejectedCount += 1;
      _localModuleStats.clampedOrSkippedInvalid += 1;
      if (instanceStats) {
        instanceStats.boundsRejectedCount += 1;
        instanceStats.clampedOrSkippedInvalid += 1;
      }
    },
    recordRangeRejection(status, instanceStats = null, skippedCount = 1, elided = false) {
      _standaloneTelemetry.recordBoundsRejection(instanceStats);
      const delta = skippedCount > 0 ? skippedCount : 1;
      if (status === RANGE_MISALIGNED_OFFSET) {
        _standaloneTelemetry.recordStat('skippedMisalignedDraws', delta, instanceStats);
      } else if (status === RANGE_OUT_OF_BOUNDS) {
        _standaloneTelemetry.recordStat('skippedOutOfBoundsDraws', delta, instanceStats);
        if (elided) {
          _standaloneTelemetry.recordStat('outOfBoundsElided', delta, instanceStats);
        }
      }
    },
    recordBatchClamped(instanceStats = null) {
      _localModuleStats.batchClampedCount += 1;
      _localModuleStats.clampedOrSkippedInvalid += 1;
      if (instanceStats) {
        instanceStats.batchClampedCount += 1;
        instanceStats.clampedOrSkippedInvalid += 1;
      }
    },
    recordBatchLimitRejected(instanceStats = null) {
      _localModuleStats.boundsRejectedCount += 1;
      _localModuleStats.batchLimitRejectedCount += 1;
      _localModuleStats.clampedOrSkippedInvalid += 1;
      if (instanceStats) {
        instanceStats.boundsRejectedCount += 1;
        instanceStats.batchLimitRejectedCount += 1;
        instanceStats.clampedOrSkippedInvalid += 1;
      }
    },
  };

  function resolveInitialTelemetry() {
    const codec =
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6IndirectCommandCodec) ||
      (root && root.PlayGta6IndirectCommandCodec) ||
      null;
    if (codec && codec._telemetry && typeof codec._telemetry.recordStat === 'function') {
      return codec._telemetry;
    }
    return _standaloneTelemetry;
  }

  let _telemetry = resolveInitialTelemetry();

  function _attachTelemetry(sink) {
    if (sink && typeof sink.recordStat === 'function') {
      _telemetry = sink;
    }
  }

  function createEmptyStats() {
    return _telemetry.createEmptyStats();
  }

  function recordStat(field, delta, instanceStats) {
    _telemetry.recordStat(field, delta, instanceStats);
  }

  function recordBoundsRejection(instanceStats) {
    _telemetry.recordBoundsRejection(instanceStats);
  }

  function recordRangeRejection(status, instanceStats, skippedCount, elided) {
    _telemetry.recordRangeRejection(status, instanceStats, skippedCount, elided);
  }

  function recordBatchClamped(instanceStats) {
    _telemetry.recordBatchClamped(instanceStats);
  }

  function recordBatchLimitRejected(instanceStats) {
    _telemetry.recordBatchLimitRejected(instanceStats);
  }

  function assertPositiveInteger(value, name) {
    if (!Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got ${value}`);
    }
  }

  function isNonNegSafeIntFast(value) {
    if (typeof value !== 'number') {
      return false;
    }
    if (value >= 0 && value <= 0x7fffffff) {
      return (value | 0) === value;
    }
    return value > 0x7fffffff && Number.isSafeInteger(value);
  }

  function isPosSafeIntFast(value) {
    if (typeof value !== 'number') {
      return false;
    }
    if (value >= 1 && value <= 0x7fffffff) {
      return (value | 0) === value;
    }
    return value > 0x7fffffff && Number.isSafeInteger(value);
  }

  function isAligned4Fast(value) {
    return value <= 0x7fffffff ? (value & 3) === 0 : value % INDIRECT_OFFSET_ALIGNMENT === 0;
  }

  function resolveOutTarget(options, out) {
    if (out !== undefined && out !== null && typeof out === 'object') {
      return out;
    }
    if (
      options !== undefined &&
      options !== null &&
      typeof options === 'object' &&
      options.out !== undefined &&
      options.out !== null &&
      typeof options.out === 'object'
    ) {
      return options.out;
    }
    return null;
  }

  const _deviceClampPipelineCache = new WeakMap();
  const _deviceDefaultClampExecutors = new WeakMap();
  const MAX_WGSL_CACHE_ENTRIES = 64;
  const MAX_DEVICE_CLAMP_PIPELINES = 64;
  const _wgslCache = new Map();
  let _wgslCacheHits = 0;
  let _wgslCacheMisses = 0;

  /**
   * Check whether a WebGPU device exposes the `indirect-first-instance` feature.
   *
   * @param {object | null | undefined} device
   * @returns {boolean}
   */
  function deviceSupportsIndirectFirstInstance(device) {
    if (!device || typeof device !== 'object') {
      return false;
    }
    if (device.features && typeof device.features.has === 'function') {
      return Boolean(device.features.has('indirect-first-instance'));
    }
    return false;
  }

  /**
   * Resolve `maxComputeWorkgroupsPerDimension` from a WebGPU device (default 65535).
   *
   * @param {object | null | undefined} device
   * @param {number} [overrideLimit]
   * @returns {number}
   */
  function resolveMaxComputeWorkgroups(device, overrideLimit) {
    if (isPosSafeIntFast(overrideLimit)) {
      return overrideLimit;
    }
    const raw =
      device &&
      device.limits &&
      typeof device.limits.maxComputeWorkgroupsPerDimension === 'number'
        ? Math.floor(device.limits.maxComputeWorkgroupsPerDimension)
        : 0;
    return isPosSafeIntFast(raw) ? raw : DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
  }

  function clampInputWordCount(kind) {
    if (kind === INDIRECT_CLAMP_KIND.DRAW) return 4;
    if (kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED) return 5;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH) return 3;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) return 3;
    throw new TypeError(`unknown indirect clamp kind '${kind}'`);
  }

  function clampOutputWordCount(kind) {
    if (kind === INDIRECT_CLAMP_KIND.DRAW) return 4;
    if (kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED) return 5;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH) return 3;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) return 7;
    throw new TypeError(`unknown indirect clamp kind '${kind}'`);
  }

  function clampKindNumericId(kind) {
    if (kind === INDIRECT_CLAMP_KIND.DRAW) return 0;
    if (kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED) return 1;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH) return 2;
    if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) return 3;
    throw new TypeError(`unknown indirect clamp kind '${kind}'`);
  }

  const CLAMP_BIND_GROUP_LAYOUT_ENTRIES = Object.freeze([
    Object.freeze({
      binding: 0,
      visibility: SHADER_STAGE_COMPUTE,
      buffer: Object.freeze({
        type: 'uniform',
        hasDynamicOffset: true,
        minBindingSize: CLAMP_PARAMS_UNIFORM_BYTES,
      }),
    }),
    Object.freeze({
      binding: 1,
      visibility: SHADER_STAGE_COMPUTE,
      buffer: Object.freeze({ type: 'read-only-storage' }),
    }),
    Object.freeze({
      binding: 2,
      visibility: SHADER_STAGE_COMPUTE,
      buffer: Object.freeze({ type: 'read-only-storage' }),
    }),
    Object.freeze({
      binding: 3,
      visibility: SHADER_STAGE_COMPUTE,
      buffer: Object.freeze({ type: 'storage' }),
    }),
  ]);

  /**
   * Return the immutable 4-entry `GPUBindGroupLayoutDescriptor.entries` array shared by all
   * cross-GPU indirect-argument clamp compute pipelines (zero allocations per call).
   *
   * @returns {readonly object[]}
   */
  function buildClampBindGroupLayoutEntries() {
    return CLAMP_BIND_GROUP_LAYOUT_ENTRIES;
  }

  /**
   * Zero-allocation scalar packer for the 48-byte (12 x u32) `ClampParams` uniform struct.
   */
  function packClampParamsFields(
    outU32,
    srcOffset,
    stride,
    dstOffset,
    commandCount,
    countOffset,
    hasCountBuffer,
    maxElementCount,
    maxInstanceCount,
    maxGroupX,
    maxGroupY,
    maxGroupZ,
    zeroFirstInstance
  ) {
    outU32[0] = (srcOffset / 4) >>> 0;
    outU32[1] = (stride / 4) >>> 0;
    outU32[2] = (dstOffset / 4) >>> 0;
    outU32[3] = commandCount >>> 0;
    outU32[4] = (countOffset / 4) >>> 0;
    outU32[5] = hasCountBuffer ? 1 : 0;
    outU32[6] = maxElementCount >>> 0;
    outU32[7] = maxInstanceCount >>> 0;
    outU32[8] = maxGroupX >>> 0;
    outU32[9] = maxGroupY >>> 0;
    outU32[10] = maxGroupZ >>> 0;
    outU32[11] = zeroFirstInstance ? 1 : 0;
    return outU32;
  }

  /**
   * Pack a `ClampParams` descriptor object into a 12-element `Uint32Array` (allocates only
   * when `outU32` is omitted).
   *
   * @param {object} params
   * @param {Uint32Array} [outU32]
   * @returns {Uint32Array}
   */
  function packClampParams(params, outU32) {
    const p = params && typeof params === 'object' ? params : {};
    const target = outU32 instanceof Uint32Array ? outU32 : new Uint32Array(CLAMP_PARAMS_UNIFORM_BYTES >>> 2);
    return packClampParamsFields(
      target,
      p.srcOffset || 0,
      p.stride || 0,
      p.dstOffset || 0,
      p.commandCount || 0,
      p.countOffset || 0,
      Boolean(p.hasCountBuffer),
      p.maxElementCount !== undefined ? p.maxElementCount : U32_MAX,
      p.maxInstanceCount !== undefined ? p.maxInstanceCount : U32_MAX,
      p.maxGroupX !== undefined ? p.maxGroupX : DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
      p.maxGroupY !== undefined ? p.maxGroupY : DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
      p.maxGroupZ !== undefined ? p.maxGroupZ : DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
      Boolean(p.zeroFirstInstance)
    );
  }

  const CLAMP_WGSL_PREFIX =
    'struct ClampParams {\n' +
    '  src_word: u32,\n' +
    '  stride_words: u32,\n' +
    '  dst_word: u32,\n' +
    '  command_count: u32,\n' +
    '  count_word: u32,\n' +
    '  has_count_buffer: u32,\n' +
    '  max_element_count: u32,\n' +
    '  max_instance_count: u32,\n' +
    '  max_group_x: u32,\n' +
    '  max_group_y: u32,\n' +
    '  max_group_z: u32,\n' +
    '  flags: u32,\n' +
    '}\n' +
    '@group(0) @binding(0) var<uniform> params: ClampParams;\n' +
    '@group(0) @binding(1) var<storage, read> src_args: array<u32>;\n' +
    '@group(0) @binding(2) var<storage, read> count_buf: array<u32>;\n' +
    '@group(0) @binding(3) var<storage, read_write> dst_args: array<u32>;\n' +
    '\n' +
    '@compute @workgroup_size(';

  const MAX_U32_BYTE_OFFSET = U32_MAX * 4;
  const MAX_RETIRED_BUFFERS = 16;

  function buildClampWgslSuffix(inWords, outWords, bodyStr) {
    return (
      ')\n' +
      'fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n' +
      '  let i = gid.x;\n' +
      '  if (i >= params.command_count) {\n' +
      '    return;\n' +
      '  }\n' +
      `  let in_words = ${inWords}u;\n` +
      `  let out_words = ${outWords}u;\n` +
      '  let dst_len = arrayLength(&dst_args);\n' +
      '  if (params.dst_word >= dst_len || i >= (dst_len - params.dst_word) / out_words) {\n' +
      '    return;\n' +
      '  }\n' +
      '  let out_base = params.dst_word + i * out_words;\n' +
      '  var effective_count = params.command_count;\n' +
      '  if (params.has_count_buffer != 0u) {\n' +
      '    effective_count = 0u;\n' +
      '    if (params.count_word < arrayLength(&count_buf)) {\n' +
      '      effective_count = min(count_buf[params.count_word], params.command_count);\n' +
      '    }\n' +
      '  }\n' +
      '  let src_len = arrayLength(&src_args);\n' +
      '  var live = false;\n' +
      '  if (i < effective_count && params.stride_words >= in_words && params.src_word < src_len && in_words <= src_len - params.src_word) {\n' +
      '    live = i <= (src_len - params.src_word - in_words) / params.stride_words;\n' +
      '  }\n' +
      '  if (!live) {\n' +
      '    for (var k = 0u; k < out_words; k = k + 1u) {\n' +
      '      dst_args[out_base + k] = 0u;\n' +
      '    }\n' +
      '    return;\n' +
      '  }\n' +
      '  let src_base = params.src_word + i * params.stride_words;\n' +
      bodyStr +
      '}\n'
    );
  }

  const CLAMP_WGSL_SUFFIX_BY_KIND = Object.freeze({
    [INDIRECT_CLAMP_KIND.DRAW]: buildClampWgslSuffix(
      4,
      4,
      '  let first_vertex = src_args[src_base + 2u];\n' +
        '  var vertex_count = 0u;\n' +
        '  if (first_vertex < params.max_element_count) {\n' +
        '    vertex_count = min(src_args[src_base + 0u], params.max_element_count - first_vertex);\n' +
        '  }\n' +
        '  let instance_count = min(src_args[src_base + 1u], params.max_instance_count);\n' +
        '  var first_instance = src_args[src_base + 3u];\n' +
        '  if ((params.flags & 1u) != 0u) {\n' +
        '    first_instance = 0u;\n' +
        '  }\n' +
        '  dst_args[out_base + 0u] = vertex_count;\n' +
        '  dst_args[out_base + 1u] = instance_count;\n' +
        '  dst_args[out_base + 2u] = first_vertex;\n' +
        '  dst_args[out_base + 3u] = first_instance;\n'
    ),
    [INDIRECT_CLAMP_KIND.DRAW_INDEXED]: buildClampWgslSuffix(
      5,
      5,
      '  let first_index = src_args[src_base + 2u];\n' +
        '  var index_count = 0u;\n' +
        '  if (first_index < params.max_element_count) {\n' +
        '    index_count = min(src_args[src_base + 0u], params.max_element_count - first_index);\n' +
        '  }\n' +
        '  let instance_count = min(src_args[src_base + 1u], params.max_instance_count);\n' +
        '  let base_vertex_bits = src_args[src_base + 3u];\n' +
        '  var first_instance = src_args[src_base + 4u];\n' +
        '  if ((params.flags & 1u) != 0u) {\n' +
        '    first_instance = 0u;\n' +
        '  }\n' +
        '  dst_args[out_base + 0u] = index_count;\n' +
        '  dst_args[out_base + 1u] = instance_count;\n' +
        '  dst_args[out_base + 2u] = first_index;\n' +
        '  dst_args[out_base + 3u] = base_vertex_bits;\n' +
        '  dst_args[out_base + 4u] = first_instance;\n'
    ),
    [INDIRECT_CLAMP_KIND.DISPATCH]: buildClampWgslSuffix(
      3,
      3,
      '  dst_args[out_base + 0u] = min(src_args[src_base + 0u], params.max_group_x);\n' +
        '  dst_args[out_base + 1u] = min(src_args[src_base + 1u], params.max_group_y);\n' +
        '  dst_args[out_base + 2u] = min(src_args[src_base + 2u], params.max_group_z);\n'
    ),
    [INDIRECT_CLAMP_KIND.DISPATCH_MESH]: buildClampWgslSuffix(
      3,
      7,
      '  let gx = min(src_args[src_base + 0u], params.max_group_x);\n' +
        '  let gy = min(src_args[src_base + 1u], params.max_group_y);\n' +
        '  let gz = min(src_args[src_base + 2u], params.max_group_z);\n' +
        '  var vertex_count = 0u;\n' +
        '  if (gx > 0u && gy > 0u && gz > 0u && params.max_element_count > 0u) {\n' +
        '    let max_groups_before_cap = params.max_instance_count / params.max_element_count;\n' +
        '    if (max_groups_before_cap == 0u || gx > max_groups_before_cap || gy > max_groups_before_cap / gx) {\n' +
        '      vertex_count = params.max_instance_count;\n' +
        '    } else {\n' +
        '      let gxy = gx * gy;\n' +
        '      if (gz > max_groups_before_cap / gxy) {\n' +
        '        vertex_count = params.max_instance_count;\n' +
        '      } else {\n' +
        '        let total_groups = gxy * gz;\n' +
        '        vertex_count = total_groups * params.max_element_count;\n' +
        '      }\n' +
        '    }\n' +
        '  }\n' +
        '  let inst_count = select(0u, 1u, vertex_count > 0u);\n' +
        '  let out_gx = select(0u, gx, vertex_count > 0u);\n' +
        '  let out_gy = select(0u, gy, vertex_count > 0u);\n' +
        '  let out_gz = select(0u, gz, vertex_count > 0u);\n' +
        '  dst_args[out_base + 0u] = out_gx;\n' +
        '  dst_args[out_base + 1u] = out_gy;\n' +
        '  dst_args[out_base + 2u] = out_gz;\n' +
        '  dst_args[out_base + 3u] = vertex_count;\n' +
        '  dst_args[out_base + 4u] = inst_count;\n' +
        '  dst_args[out_base + 5u] = 0u;\n' +
        '  dst_args[out_base + 6u] = 0u;\n'
    ),
  });

  function _getOrGenerateClampWgsl(kind, wgSize) {
    const kindId = clampKindNumericId(kind);
    const cacheKey = (kindId << 9) | wgSize;
    const cached = _wgslCache.get(cacheKey);
    if (cached !== undefined) {
      _wgslCacheHits += 1;
      // Refresh LRU order only when cache is near eviction.
      if (_wgslCache.size >= MAX_WGSL_CACHE_ENTRIES) {
        _wgslCache.delete(cacheKey);
        _wgslCache.set(cacheKey, cached);
      }
      return cached;
    }
    _wgslCacheMisses += 1;
    const wgsl = `${CLAMP_WGSL_PREFIX}${wgSize}${CLAMP_WGSL_SUFFIX_BY_KIND[kind]}`;
    if (_wgslCache.size >= MAX_WGSL_CACHE_ENTRIES) {
      const oldestKey = _wgslCache.keys().next().value;
      _wgslCache.delete(oldestKey);
    }
    _wgslCache.set(cacheKey, wgsl);
    return wgsl;
  }

  /**
   * Generate (or retrieve from bounded LRU cache) a WGSL compute shader that clamps GPU-written
   * indirect argument records (`drawIndirect` 16B, `drawIndexedIndirect` 20B,
   * `dispatchIndirect` 12B, or `dispatchMesh` 12B -> 28B dispatch+draw pair) into a validated
   * output indirect buffer without CPU readbacks, mirroring the G66 (#1533 / #1537) compute clamp design.
   *
   * @param {string} kind One of INDIRECT_CLAMP_KIND ('draw' | 'drawIndexed' | 'dispatch' | 'dispatchMesh').
   * @param {{ workgroupSize?: number }} [options]
   * @returns {string}
   */
  function generateIndirectClampWgsl(kind, options) {
    const wgSize =
      options && options.workgroupSize !== undefined
        ? options.workgroupSize
        : DEFAULT_CLAMP_WORKGROUP_SIZE;
    // Validate kind first (throws TypeError on unknown kind) to preserve exact validation order.
    clampKindNumericId(kind);
    if (!Number.isInteger(wgSize) || wgSize < 1 || wgSize > 256) {
      throw new RangeError(`workgroupSize must be an integer in [1, 256], got ${wgSize}`);
    }
    return _getOrGenerateClampWgsl(kind, wgSize);
  }

  /**
   * Clear module-level WGSL memoization cache and (when `device` is supplied) evict
   * device-scoped clamp pipelines and default clamp executor references cleanly.
   *
   * @param {object} [device]
   */
  function clearCaches(device) {
    _wgslCache.clear();
    _wgslCacheHits = 0;
    _wgslCacheMisses = 0;
    if (device && typeof device === 'object') {
      const perDevice = _deviceClampPipelineCache.get(device);
      if (perDevice) {
        perDevice.clear();
        _deviceClampPipelineCache.delete(device);
      }
      const defaultExec = _deviceDefaultClampExecutors.get(device);
      if (defaultExec && typeof defaultExec.destroy === 'function') {
        defaultExec.destroy();
      }
      _deviceDefaultClampExecutors.delete(device);
    }
  }

  function getCacheStats() {
    return {
      wgslCacheSize: _wgslCache.size,
      maxWgslCacheEntries: MAX_WGSL_CACHE_ENTRIES,
      wgslCacheHits: _wgslCacheHits,
      wgslCacheMisses: _wgslCacheMisses,
    };
  }

  function _getOrCreateIndirectClampPipelineInternal(device, kind, wgSize, statsTarget, out) {
    let perDevice = _deviceClampPipelineCache.get(device);
    if (!perDevice) {
      perDevice = new Map();
      _deviceClampPipelineCache.set(device, perDevice);
    }
    const kindId = clampKindNumericId(kind);
    const key = (kindId << 9) | wgSize;
    const cached = perDevice.get(key);
    if (cached) {
      if (cached.pipeline && cached.pipeline.destroyed !== true) {
        if (perDevice.size >= MAX_DEVICE_CLAMP_PIPELINES) {
          perDevice.delete(key);
          perDevice.set(key, cached);
        }
        recordStat('gpuClampPipelineCacheHits', 1, statsTarget);
        if (out !== null) {
          out.kind = cached.kind;
          out.workgroupSize = cached.workgroupSize;
          out.wgsl = cached.wgsl;
          out.module = cached.module;
          out.bindGroupLayout = cached.bindGroupLayout;
          out.pipelineLayout = cached.pipelineLayout;
          out.pipeline = cached.pipeline;
          out.hasDynamicParamsOffset = cached.hasDynamicParamsOffset;
          out.cacheHit = true;
          return out;
        }
        return {
          kind: cached.kind,
          workgroupSize: cached.workgroupSize,
          wgsl: cached.wgsl,
          module: cached.module,
          bindGroupLayout: cached.bindGroupLayout,
          pipelineLayout: cached.pipelineLayout,
          pipeline: cached.pipeline,
          hasDynamicParamsOffset: cached.hasDynamicParamsOffset,
          cacheHit: true,
        };
      }
      perDevice.delete(key);
    }

    const wgsl = _getOrGenerateClampWgsl(kind, wgSize);
    const module = device.createShaderModule({
      label: `playgta6:indirect_clamp:${kind}`,
      code: wgsl,
    });

    let bindGroupLayout = null;
    let pipelineLayout = null;
    let hasDynamicParamsOffset = false;
    if (
      typeof device.createBindGroupLayout === 'function' &&
      typeof device.createPipelineLayout === 'function'
    ) {
      bindGroupLayout = device.createBindGroupLayout({
        label: `playgta6:indirect_clamp_bgl:${kind}`,
        entries: CLAMP_BIND_GROUP_LAYOUT_ENTRIES,
      });
      pipelineLayout = device.createPipelineLayout({
        label: `playgta6:indirect_clamp_pl:${kind}`,
        bindGroupLayouts: [bindGroupLayout],
      });
      hasDynamicParamsOffset = true;
    }

    const pipeline = device.createComputePipeline({
      label: `playgta6:indirect_clamp_pipe:${kind}`,
      layout: pipelineLayout || 'auto',
      compute: {
        module,
        entryPoint: 'cs_main',
      },
    });
    if (!bindGroupLayout && pipeline && typeof pipeline.getBindGroupLayout === 'function') {
      bindGroupLayout = pipeline.getBindGroupLayout(0);
    }

    const entry = {
      kind,
      workgroupSize: wgSize,
      wgsl,
      module,
      bindGroupLayout,
      pipelineLayout,
      pipeline,
      hasDynamicParamsOffset,
    };
    if (perDevice.size >= MAX_DEVICE_CLAMP_PIPELINES) {
      const oldestKey = perDevice.keys().next().value;
      perDevice.delete(oldestKey);
    }
    perDevice.set(key, entry);
    recordStat('gpuClampPipelinesCreated', 1, statsTarget);
    if (out !== null) {
      out.kind = entry.kind;
      out.workgroupSize = entry.workgroupSize;
      out.wgsl = entry.wgsl;
      out.module = entry.module;
      out.bindGroupLayout = entry.bindGroupLayout;
      out.pipelineLayout = entry.pipelineLayout;
      out.pipeline = entry.pipeline;
      out.hasDynamicParamsOffset = entry.hasDynamicParamsOffset;
      out.cacheHit = false;
      return out;
    }
    return {
      kind: entry.kind,
      workgroupSize: entry.workgroupSize,
      wgsl: entry.wgsl,
      module: entry.module,
      bindGroupLayout: entry.bindGroupLayout,
      pipelineLayout: entry.pipelineLayout,
      pipeline: entry.pipeline,
      hasDynamicParamsOffset: entry.hasDynamicParamsOffset,
      cacheHit: false,
    };
  }

  /**
   * Look up or create a cached `GPUComputePipeline` for GPU-side indirect argument clamping,
   * keyed by `(device, kind, workgroupSize)` inside a device-scoped `WeakMap` so destroyed
   * devices are garbage-collected automatically.
   */
  function getOrCreateIndirectClampPipeline(device, kind, options) {
    if (
      !device ||
      typeof device !== 'object' ||
      typeof device.createShaderModule !== 'function' ||
      typeof device.createComputePipeline !== 'function'
    ) {
      throw new TypeError(
        'getOrCreateIndirectClampPipeline requires a GPUDevice with createShaderModule() and createComputePipeline()'
      );
    }
    clampInputWordCount(kind);
    const wgSize =
      options && options.workgroupSize !== undefined
        ? options.workgroupSize
        : DEFAULT_CLAMP_WORKGROUP_SIZE;
    if (!Number.isInteger(wgSize) || wgSize < 1 || wgSize > 256) {
      throw new RangeError(`workgroupSize must be an integer in [1, 256], got ${wgSize}`);
    }
    const statsTarget = options && options._statsTarget ? options._statsTarget : null;
    const out = options && options.out && typeof options.out === 'object' ? options.out : null;
    return _getOrCreateIndirectClampPipelineInternal(device, kind, wgSize, statsTarget, out);
  }

  function writeClampPassResult(
    target,
    ok,
    encoded,
    kind,
    commandCount,
    workgroupsX,
    dstBuffer,
    dstOffset,
    dstByteLength,
    recordBytes,
    stride,
    zeroedFirstInstance,
    hasCountBuffer,
    cacheHit,
    reason
  ) {
    if (target !== null) {
      target.ok = ok;
      target.encoded = encoded;
      target.kind = kind;
      target.commandCount = commandCount;
      target.workgroupsX = workgroupsX;
      target.dstBuffer = dstBuffer;
      target.dstOffset = dstOffset;
      target.dstByteLength = dstByteLength;
      target.recordBytes = recordBytes;
      target.stride = stride;
      target.zeroedFirstInstance = zeroedFirstInstance;
      target.hasCountBuffer = hasCountBuffer;
      target.cacheHit = cacheHit;
      target.reason = reason;
      return target;
    }
    return {
      ok,
      encoded,
      kind,
      commandCount,
      workgroupsX,
      dstBuffer,
      dstOffset,
      dstByteLength,
      recordBytes,
      stride,
      zeroedFirstInstance,
      hasCountBuffer,
      cacheHit,
      reason,
    };
  }

  /**
   * Reusable GPU-side `ExecuteIndirect` compute clamp pass manager (`GpuIndirectClampPass`,
   * aliased as `IndirectClampExecutor`). Caches per-kind `GPUComputePipeline` objects via
   * device WeakMap, caches bind groups per `(pipeline, srcBuffer, countBuffer, dstBuffer)`,
   * manages a 256B-aligned uniform parameter ring + optional clamped indirect output ring,
   * and encodes clamp dispatches with zero per-draw GC allocations on the hot path.
   */
  class GpuIndirectClampPass {
    constructor(options) {
      if (!options || typeof options !== 'object' || !options.device) {
        throw new TypeError('GpuIndirectClampPass requires an options object with a device');
      }
      this.device = options.device;
      this.workgroupSize =
        options.workgroupSize === undefined
          ? DEFAULT_CLAMP_WORKGROUP_SIZE
          : options.workgroupSize;
      if (!Number.isInteger(this.workgroupSize) || this.workgroupSize < 1 || this.workgroupSize > 256) {
        throw new RangeError(`workgroupSize must be an integer in [1, 256], got ${this.workgroupSize}`);
      }
      this.maxParamsSlots =
        options.maxParamsSlots === undefined ? DEFAULT_CLAMP_PARAMS_SLOTS : options.maxParamsSlots;
      assertPositiveInteger(this.maxParamsSlots, 'maxParamsSlots');
      this.outputRingBytes =
        options.outputRingBytes === undefined
          ? DEFAULT_CLAMP_OUTPUT_BYTES
          : options.outputRingBytes;
      assertPositiveInteger(this.outputRingBytes, 'outputRingBytes');
      if (!isAligned4Fast(this.outputRingBytes)) {
        this.outputRingBytes = Math.ceil(this.outputRingBytes / 4) * 4;
      }
      this.indirectFirstInstance =
        options.indirectFirstInstance !== undefined
          ? Boolean(options.indirectFirstInstance)
          : deviceSupportsIndirectFirstInstance(this.device);
      this.maxComputeWorkgroupsPerDimension = resolveMaxComputeWorkgroups(
        this.device,
        options.maxComputeWorkgroupsPerDimension
      );
      this.label = options.label || 'playgta6-indirect-clamp';
      this.destroyed = false;

      // Reusable hot-path scratch objects (zero per-draw heap allocations).
      this._paramsU32 = new Uint32Array(CLAMP_PARAMS_UNIFORM_BYTES >>> 2);
      this._dynOffsets = new Uint32Array(1);
      this._computePassDesc = { label: `${this.label}:pass` };
      this._bgEntries = [
        { binding: 0, resource: { buffer: null, offset: 0, size: CLAMP_PARAMS_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: null } },
        { binding: 2, resource: { buffer: null } },
        { binding: 3, resource: { buffer: null } },
      ];
      this._bgDescriptor = {
        label: `${this.label}:bg`,
        layout: null,
        entries: this._bgEntries,
      };
      this._scratchResult = writeClampPassResult(
        null,
        false,
        false,
        INDIRECT_CLAMP_KIND.DRAW,
        0,
        0,
        null,
        0,
        0,
        0,
        0,
        false,
        false,
        false,
        null
      );

      this._paramsBuffer = null;
      this._paramsSlotCursor = 0;
      this._outputRingBuffer = null;
      this._outputRingCursor = 0;
      this._retiredBuffers = [];

      // Bind-group cache keyed by integer resource IDs to avoid per-draw createBindGroup().
      this._resourceIds = new WeakMap();
      this._nextResourceId = 0;
      this._bgCache = new Map();
      this._maxBgCacheEntries = 256;
      this._lastBgPipe = null;
      this._lastBgParams = null;
      this._lastBgKeyOffset = -1;
      this._lastBgSrc = null;
      this._lastBgCount = null;
      this._lastBgDst = null;
      this._lastBg = null;
      this._pipeCache = [null, null, null, null];
      this._pipeInfoScratch = {
        kind: INDIRECT_CLAMP_KIND.DRAW,
        workgroupSize: this.workgroupSize,
        wgsl: '',
        module: null,
        bindGroupLayout: null,
        pipelineLayout: null,
        pipeline: null,
        hasDynamicParamsOffset: false,
        cacheHit: false,
      };
      this._stats = createEmptyStats();
      this._bgCacheHits = 0;
      this._bgCacheMisses = 0;
    }

    _clearLastBgFastPath() {
      this._lastBgPipe = null;
      this._lastBgParams = null;
      this._lastBgKeyOffset = -1;
      this._lastBgSrc = null;
      this._lastBgCount = null;
      this._lastBgDst = null;
      this._lastBg = null;
    }

    _resolveClampPipeline(kind) {
      const idx = clampKindNumericId(kind);
      const cached = this._pipeCache[idx];
      if (cached !== null && cached.pipeline && cached.pipeline.destroyed !== true) {
        recordStat('gpuClampPipelineCacheHits', 1, this._stats);
        const out = this._pipeInfoScratch;
        out.kind = cached.kind;
        out.workgroupSize = cached.workgroupSize;
        out.wgsl = cached.wgsl;
        out.module = cached.module;
        out.bindGroupLayout = cached.bindGroupLayout;
        out.pipelineLayout = cached.pipelineLayout;
        out.pipeline = cached.pipeline;
        out.hasDynamicParamsOffset = cached.hasDynamicParamsOffset;
        out.cacheHit = true;
        return out;
      }
      const info = _getOrCreateIndirectClampPipelineInternal(
        this.device,
        kind,
        this.workgroupSize,
        this._stats,
        this._pipeInfoScratch
      );
      this._pipeCache[idx] = {
        kind: info.kind,
        workgroupSize: info.workgroupSize,
        wgsl: info.wgsl,
        module: info.module,
        bindGroupLayout: info.bindGroupLayout,
        pipelineLayout: info.pipelineLayout,
        pipeline: info.pipeline,
        hasDynamicParamsOffset: info.hasDynamicParamsOffset,
      };
      return info;
    }

    _getResId(obj) {
      if (!obj || typeof obj !== 'object') {
        return 0;
      }
      let id = this._resourceIds.get(obj);
      if (id === undefined) {
        this._nextResourceId += 1;
        id = this._nextResourceId;
        this._resourceIds.set(obj, id);
      }
      return id;
    }

    _ensureParamsBuffer(hasDynamicOffset) {
      const neededSlots = hasDynamicOffset ? this.maxParamsSlots : 1;
      const neededBytes = neededSlots * CLAMP_PARAMS_SLOT_STRIDE;
      if (
        this._paramsBuffer &&
        this._paramsBuffer.destroyed !== true &&
        (typeof this._paramsBuffer.size !== 'number' || this._paramsBuffer.size >= neededBytes)
      ) {
        return this._paramsBuffer;
      }
      if (this._paramsBuffer && typeof this._paramsBuffer.destroy === 'function') {
        try {
          this._paramsBuffer.destroy();
        } catch (_err) {
          // Ignore already-destroyed device buffer.
        }
      }
      this._paramsBuffer = this.device.createBuffer({
        label: `${this.label}:params`,
        size: neededBytes,
        usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
      });
      this._paramsSlotCursor = 0;
      this._bgCache.clear();
      this._clearLastBgFastPath();
      return this._paramsBuffer;
    }

    _retireBuffer(buf) {
      if (!buf || typeof buf !== 'object') {
        return;
      }
      if (this._retiredBuffers.length >= MAX_RETIRED_BUFFERS) {
        const oldest = this._retiredBuffers.shift();
        if (oldest && typeof oldest.destroy === 'function') {
          try {
            oldest.destroy();
          } catch (_err) {
            // Ignore cleanup errors on already-lost devices.
          }
        }
      }
      this._retiredBuffers.push(buf);
    }

    _destroyRetiredBuffers() {
      const retired = this._retiredBuffers;
      for (let i = 0; i < retired.length; i += 1) {
        const buf = retired[i];
        if (buf && typeof buf.destroy === 'function') {
          try {
            buf.destroy();
          } catch (_err) {
            // Ignore cleanup errors on already-lost devices.
          }
        }
      }
      retired.length = 0;
    }

    _ensureOutputRingBuffer(minBytes) {
      if (
        this._outputRingBuffer &&
        this._outputRingBuffer.destroyed !== true &&
        (typeof this._outputRingBuffer.size !== 'number' || this._outputRingBuffer.size >= minBytes)
      ) {
        return this._outputRingBuffer;
      }
      const nextSize = Math.max(this.outputRingBytes, Math.ceil(minBytes / 4) * 4);
      if (this._outputRingBuffer) {
        // Retire instead of destroying immediately so earlier clamp passes recorded
        // into the same unsubmitted GPUCommandEncoder remain valid on submit.
        this._retireBuffer(this._outputRingBuffer);
      }
      this._outputRingBuffer = this.device.createBuffer({
        label: `${this.label}:output-ring`,
        size: nextSize,
        usage:
          BUFFER_USAGE.INDIRECT |
          BUFFER_USAGE.STORAGE |
          BUFFER_USAGE.COPY_DST |
          BUFFER_USAGE.COPY_SRC,
      });
      this.outputRingBytes = nextSize;
      this._outputRingCursor = 0;
      this._bgCache.clear();
      this._clearLastBgFastPath();
      return this._outputRingBuffer;
    }

    _allocateOutputWindow(byteLength) {
      const alignedLen = Math.ceil(byteLength / 4) * 4;
      const buf = this._ensureOutputRingBuffer(alignedLen);
      const bufSize = typeof buf.size === 'number' ? buf.size : this.outputRingBytes;
      if (this._outputRingCursor + alignedLen > bufSize) {
        this._outputRingCursor = 0;
      }
      const offset = this._outputRingCursor;
      this._outputRingCursor += alignedLen;
      return offset;
    }

    _getOrCreateClampBindGroup(pipeInfo, paramsBuffer, srcBuffer, countBuffer, dstBuffer, paramsOffset) {
      const dynamic = pipeInfo.hasDynamicParamsOffset;
      const keyOffset = dynamic ? 0 : paramsOffset;

      // Zero-allocation direct-reference fast path (avoids string key concat & Map lookup).
      if (
        this._lastBg !== null &&
        this._lastBg.destroyed !== true &&
        this._lastBgPipe === pipeInfo.pipeline &&
        this._lastBgParams === paramsBuffer &&
        this._lastBgKeyOffset === keyOffset &&
        this._lastBgSrc === srcBuffer &&
        this._lastBgCount === countBuffer &&
        this._lastBgDst === dstBuffer &&
        paramsBuffer.destroyed !== true &&
        srcBuffer.destroyed !== true &&
        countBuffer.destroyed !== true &&
        dstBuffer.destroyed !== true
      ) {
        this._bgCacheHits += 1;
        return this._lastBg;
      }

      const key =
        `${this._getResId(pipeInfo.pipeline)}:` +
        `${this._getResId(paramsBuffer)}:${keyOffset}:` +
        `${this._getResId(srcBuffer)}:` +
        `${this._getResId(countBuffer)}:` +
        `${this._getResId(dstBuffer)}`;

      const cached = this._bgCache.get(key);
      if (
        cached &&
        cached.bg &&
        cached.bg.destroyed !== true &&
        cached.paramsBuffer === paramsBuffer &&
        cached.srcBuffer === srcBuffer &&
        cached.countBuffer === countBuffer &&
        cached.dstBuffer === dstBuffer &&
        paramsBuffer.destroyed !== true &&
        srcBuffer.destroyed !== true &&
        countBuffer.destroyed !== true &&
        dstBuffer.destroyed !== true
      ) {
        if (this._bgCache.size >= this._maxBgCacheEntries) {
          this._bgCache.delete(key);
          this._bgCache.set(key, cached);
        }
        this._bgCacheHits += 1;
        this._lastBgPipe = pipeInfo.pipeline;
        this._lastBgParams = paramsBuffer;
        this._lastBgKeyOffset = keyOffset;
        this._lastBgSrc = srcBuffer;
        this._lastBgCount = countBuffer;
        this._lastBgDst = dstBuffer;
        this._lastBg = cached.bg;
        return cached.bg;
      }

      this._bgCacheMisses += 1;
      this._bgEntries[0].resource.buffer = paramsBuffer;
      this._bgEntries[0].resource.offset = keyOffset;
      this._bgEntries[0].resource.size = CLAMP_PARAMS_UNIFORM_BYTES;
      this._bgEntries[1].resource.buffer = srcBuffer;
      this._bgEntries[2].resource.buffer = countBuffer;
      this._bgEntries[3].resource.buffer = dstBuffer;
      this._bgDescriptor.layout = pipeInfo.bindGroupLayout;

      const bg = this.device.createBindGroup(this._bgDescriptor);
      if (this._bgCache.size >= this._maxBgCacheEntries) {
        const oldestKey = this._bgCache.keys().next().value;
        this._bgCache.delete(oldestKey);
      }
      this._bgCache.set(key, {
        bg,
        paramsBuffer,
        srcBuffer,
        countBuffer,
        dstBuffer,
      });
      this._lastBgPipe = pipeInfo.pipeline;
      this._lastBgParams = paramsBuffer;
      this._lastBgKeyOffset = keyOffset;
      this._lastBgSrc = srcBuffer;
      this._lastBgCount = countBuffer;
      this._lastBgDst = dstBuffer;
      this._lastBg = bg;
      return bg;
    }

    /**
     * Evict any cached clamp bind groups referencing `buffer` (call when destroying or
     * recreating a GPU buffer so Chrome WebGPU never reuses a stale bind group).
     *
     * @param {object | null | undefined} buffer
     * @returns {number} Number of evicted bind-group cache entries
     */
    invalidateBuffer(buffer) {
      if (!buffer || typeof buffer !== 'object') {
        return 0;
      }
      if (
        this._lastBgParams === buffer ||
        this._lastBgSrc === buffer ||
        this._lastBgCount === buffer ||
        this._lastBgDst === buffer
      ) {
        this._clearLastBgFastPath();
      }
      let evicted = 0;
      if (this._bgCache.size > 0) {
        for (const [key, entry] of this._bgCache.entries()) {
          if (
            entry &&
            (entry.paramsBuffer === buffer ||
              entry.srcBuffer === buffer ||
              entry.countBuffer === buffer ||
              entry.dstBuffer === buffer)
          ) {
            this._bgCache.delete(key);
            evicted += 1;
          }
        }
      }
      return evicted;
    }

    /**
     * Reset per-frame parameter-slot and output-ring cursors (call at frame start).
     */
    resetFrame() {
      this._paramsSlotCursor = 0;
      this._outputRingCursor = 0;
      if (this._retiredBuffers.length > 0) {
        this._destroyRetiredBuffers();
      }
    }

    /**
     * Encode a GPU compute clamp pass for `kind` ('draw' | 'drawIndexed' | 'dispatch' | 'dispatchMesh').
     * Accepts either a `GPUCommandEncoder` (opens and ends a compute pass) or an active
     * `GPUComputePassEncoder` (encodes directly onto the open pass for batching).
     * Pass a preallocated `out` object (or `options.out`) for zero per-draw GC allocations.
     */
    encodeClamp(passOrEncoder, kind, options, out) {
      const hasOpts = options !== undefined && options !== null && typeof options === 'object';
      const outTarget = resolveOutTarget(options, out);
      if (this.destroyed) {
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          0,
          0,
          false,
          false,
          false,
          'DESTROYED'
        );
      }

      let inWords;
      let outWords;
      if (kind === INDIRECT_CLAMP_KIND.DRAW) {
        inWords = 4;
        outWords = 4;
      } else if (kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED) {
        inWords = 5;
        outWords = 5;
      } else if (kind === INDIRECT_CLAMP_KIND.DISPATCH) {
        inWords = 3;
        outWords = 3;
      } else if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) {
        inWords = 3;
        outWords = 7;
      } else {
        recordBoundsRejection(this._stats);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          0,
          0,
          false,
          false,
          false,
          'UNKNOWN_KIND'
        );
      }

      const inBytes = inWords * 4;
      const outBytes = outWords * 4;
      const isEncoder = Boolean(
        passOrEncoder && typeof passOrEncoder.beginComputePass === 'function'
      );
      const isComputePass = Boolean(
        passOrEncoder &&
          typeof passOrEncoder.setPipeline === 'function' &&
          typeof passOrEncoder.setBindGroup === 'function' &&
          typeof passOrEncoder.dispatchWorkgroups === 'function'
      );
      if (!isEncoder && !isComputePass) {
        recordBoundsRejection(this._stats);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'INVALID_PASS_OR_ENCODER'
        );
      }

      if (!hasOpts) {
        recordBoundsRejection(this._stats);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'INVALID_OPTIONS'
        );
      }

      const srcBuffer = options.srcBuffer !== undefined ? options.srcBuffer : options.buffer;
      const srcOffset =
        options.srcOffset !== undefined
          ? options.srcOffset
          : options.offset !== undefined
            ? options.offset
            : 0;
      const stride = options.stride !== undefined ? options.stride : inBytes;
      const rawCount =
        options.commandCount !== undefined
          ? options.commandCount
          : options.count !== undefined
            ? options.count
            : options.maxCommandCount !== undefined
              ? options.maxCommandCount
              : 1;
      const maxBatch =
        options.maxIndirectBatchCount !== undefined
          ? options.maxIndirectBatchCount
          : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
      const clampBatch = options.clampBatch !== false;

      if (!isNonNegSafeIntFast(rawCount)) {
        recordBoundsRejection(this._stats);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'INVALID_COUNT'
        );
      }
      if (rawCount === 0) {
        recordStat('zeroBatchSkips', 1, this._stats);
        recordStat('zeroCountElided', 1, this._stats);
        return writeClampPassResult(
          outTarget,
          true,
          false,
          kind,
          0,
          0,
          options.dstBuffer || null,
          options.dstOffset || 0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'ZERO_COUNT'
        );
      }

      let commandCount = rawCount;
      const maxCommandsForWorkgroups =
        this.maxComputeWorkgroupsPerDimension * this.workgroupSize;
      const effectiveMaxBatch = isPosSafeIntFast(maxBatch)
        ? Math.min(maxBatch, maxCommandsForWorkgroups)
        : maxCommandsForWorkgroups;
      if (commandCount > effectiveMaxBatch) {
        if (!clampBatch) {
          recordBatchLimitRejected(this._stats);
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            false,
            false,
            'BATCH_LIMIT_EXCEEDED'
          );
        }
        commandCount = effectiveMaxBatch;
        recordBatchClamped(this._stats);
      }

      if (
        !srcBuffer ||
        typeof srcBuffer !== 'object' ||
        srcBuffer.destroyed === true ||
        (typeof srcBuffer.usage === 'number' && (srcBuffer.usage & BUFFER_USAGE.STORAGE) === 0)
      ) {
        recordRangeRejection(
          srcBuffer && srcBuffer.destroyed ? RANGE_DESTROYED_BUFFER : RANGE_NOT_INDIRECT,
          this._stats,
          commandCount,
          true
        );
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          srcBuffer && srcBuffer.destroyed ? 'DESTROYED_BUFFER' : 'INVALID_SRC_BUFFER'
        );
      }
      if (
        typeof srcBuffer.size === 'number' &&
        (!Number.isSafeInteger(srcBuffer.size) || srcBuffer.size < 4)
      ) {
        recordRangeRejection(RANGE_OUT_OF_BOUNDS, this._stats, commandCount, true);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'OUT_OF_BOUNDS'
        );
      }
      if (
        !isNonNegSafeIntFast(srcOffset) ||
        !isAligned4Fast(srcOffset) ||
        srcOffset > MAX_U32_BYTE_OFFSET
      ) {
        recordRangeRejection(
          srcOffset > MAX_U32_BYTE_OFFSET ? RANGE_OUT_OF_BOUNDS : RANGE_MISALIGNED_OFFSET,
          this._stats,
          commandCount,
          true
        );
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          srcOffset > MAX_U32_BYTE_OFFSET ? 'OUT_OF_BOUNDS' : 'MISALIGNED_OFFSET'
        );
      }
      if (
        !isPosSafeIntFast(stride) ||
        stride < inBytes ||
        !isAligned4Fast(stride) ||
        stride > MAX_U32_BYTE_OFFSET
      ) {
        recordBoundsRejection(this._stats);
        return writeClampPassResult(
          outTarget,
          false,
          false,
          kind,
          0,
          0,
          null,
          0,
          0,
          outBytes,
          outBytes,
          false,
          false,
          false,
          'INVALID_STRIDE'
        );
      }

      const countBuffer = options.countBuffer || null;
      const countOffset = options.countOffset !== undefined ? options.countOffset : 0;
      const hasCountBuffer = countBuffer !== null;
      if (hasCountBuffer) {
        if (
          typeof countBuffer !== 'object' ||
          countBuffer.destroyed === true ||
          (typeof countBuffer.usage === 'number' &&
            (countBuffer.usage & BUFFER_USAGE.STORAGE) === 0) ||
          (typeof countBuffer.size === 'number' &&
            (!Number.isSafeInteger(countBuffer.size) || countBuffer.size < 4))
        ) {
          recordBoundsRejection(this._stats);
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            true,
            false,
            'INVALID_COUNT_BUFFER'
          );
        }
        if (
          !isNonNegSafeIntFast(countOffset) ||
          !isAligned4Fast(countOffset) ||
          countOffset > MAX_U32_BYTE_OFFSET
        ) {
          recordRangeRejection(
            countOffset > MAX_U32_BYTE_OFFSET ? RANGE_OUT_OF_BOUNDS : RANGE_MISALIGNED_OFFSET,
            this._stats,
            1,
            true
          );
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            true,
            false,
            countOffset > MAX_U32_BYTE_OFFSET ? 'OUT_OF_BOUNDS' : 'MISALIGNED_COUNT_OFFSET'
          );
        }
      }

      const dstByteLength = commandCount * outBytes;
      let dstBuffer = options.dstBuffer || null;
      let dstOffset = options.dstOffset !== undefined ? options.dstOffset : 0;
      if (dstBuffer !== null) {
        if (
          typeof dstBuffer !== 'object' ||
          dstBuffer.destroyed === true ||
          (typeof dstBuffer.usage === 'number' &&
            ((dstBuffer.usage & BUFFER_USAGE.STORAGE) === 0 ||
              (dstBuffer.usage & BUFFER_USAGE.INDIRECT) === 0))
        ) {
          recordRangeRejection(RANGE_DESTROYED_BUFFER, this._stats, commandCount, true);
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            hasCountBuffer,
            false,
            'INVALID_DST_BUFFER'
          );
        }
        if (dstBuffer === srcBuffer || (hasCountBuffer && dstBuffer === countBuffer)) {
          recordBoundsRejection(this._stats);
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            hasCountBuffer,
            false,
            'ALIASED_BUFFER'
          );
        }
        if (
          !isNonNegSafeIntFast(dstOffset) ||
          !isAligned4Fast(dstOffset) ||
          dstOffset > MAX_U32_BYTE_OFFSET
        ) {
          recordRangeRejection(
            dstOffset > MAX_U32_BYTE_OFFSET ? RANGE_OUT_OF_BOUNDS : RANGE_MISALIGNED_OFFSET,
            this._stats,
            commandCount,
            true
          );
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            hasCountBuffer,
            false,
            dstOffset > MAX_U32_BYTE_OFFSET ? 'OUT_OF_BOUNDS' : 'MISALIGNED_DST_OFFSET'
          );
        }
        if (
          !Number.isSafeInteger(dstOffset + dstByteLength) ||
          (typeof dstBuffer.size === 'number' &&
            (!Number.isSafeInteger(dstBuffer.size) ||
              dstBuffer.size < 4 ||
              dstOffset + dstByteLength > dstBuffer.size))
        ) {
          recordRangeRejection(RANGE_OUT_OF_BOUNDS, this._stats, commandCount, true);
          return writeClampPassResult(
            outTarget,
            false,
            false,
            kind,
            0,
            0,
            null,
            0,
            0,
            outBytes,
            outBytes,
            false,
            hasCountBuffer,
            false,
            'OUT_OF_BOUNDS'
          );
        }
      } else {
        dstOffset = this._allocateOutputWindow(dstByteLength);
        dstBuffer = this._outputRingBuffer;
      }

      const pipeInfo = this._resolveClampPipeline(kind);

      const paramsBuffer = this._ensureParamsBuffer(pipeInfo.hasDynamicParamsOffset);
      let paramsOffset = 0;
      if (pipeInfo.hasDynamicParamsOffset) {
        if (this._paramsSlotCursor >= this.maxParamsSlots) {
          this._paramsSlotCursor = 0;
        }
        paramsOffset = this._paramsSlotCursor * CLAMP_PARAMS_SLOT_STRIDE;
        this._paramsSlotCursor += 1;
      }

      const allowFirstInstance =
        options.indirectFirstInstance !== undefined
          ? Boolean(options.indirectFirstInstance)
          : this.indirectFirstInstance;
      const isDrawKind =
        kind === INDIRECT_CLAMP_KIND.DRAW || kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED;
      const zeroFirstInstance = isDrawKind && !allowFirstInstance;

      let maxElementCount = U32_MAX;
      if (kind === INDIRECT_CLAMP_KIND.DRAW) {
        if (isNonNegSafeIntFast(options.maxVertexCount)) {
          maxElementCount = Math.min(options.maxVertexCount, U32_MAX);
        }
      } else if (kind === INDIRECT_CLAMP_KIND.DRAW_INDEXED) {
        if (isNonNegSafeIntFast(options.maxIndexCount)) {
          maxElementCount = Math.min(options.maxIndexCount, U32_MAX);
        }
      } else if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) {
        maxElementCount = isNonNegSafeIntFast(options.maxMeshVerticesPerGroup)
          ? Math.min(options.maxMeshVerticesPerGroup, U32_MAX)
          : 256 * 3;
      }

      let maxInstanceCount = U32_MAX;
      if (kind === INDIRECT_CLAMP_KIND.DISPATCH_MESH) {
        if (isNonNegSafeIntFast(options.maxMeshTotalVertices)) {
          maxInstanceCount = Math.min(options.maxMeshTotalVertices, U32_MAX);
        }
      } else if (isNonNegSafeIntFast(options.maxInstanceCount)) {
        maxInstanceCount = Math.min(options.maxInstanceCount, U32_MAX);
      }

      const maxGroupDefault = this.maxComputeWorkgroupsPerDimension;
      const maxGroupX = isNonNegSafeIntFast(options.maxWorkgroupsX)
        ? Math.min(options.maxWorkgroupsX, maxGroupDefault)
        : maxGroupDefault;
      const maxGroupY = isNonNegSafeIntFast(options.maxWorkgroupsY)
        ? Math.min(options.maxWorkgroupsY, maxGroupDefault)
        : maxGroupDefault;
      const maxGroupZ = isNonNegSafeIntFast(options.maxWorkgroupsZ)
        ? Math.min(options.maxWorkgroupsZ, maxGroupDefault)
        : maxGroupDefault;

      const u32 = packClampParamsFields(
        this._paramsU32,
        srcOffset,
        stride,
        dstOffset,
        commandCount,
        countOffset,
        hasCountBuffer,
        maxElementCount,
        maxInstanceCount,
        maxGroupX,
        maxGroupY,
        maxGroupZ,
        zeroFirstInstance
      );

      if (this.device.queue && typeof this.device.queue.writeBuffer === 'function') {
        this.device.queue.writeBuffer(paramsBuffer, paramsOffset, u32);
      }

      const effectiveCountBuf = hasCountBuffer ? countBuffer : srcBuffer;
      const bindGroup = this._getOrCreateClampBindGroup(
        pipeInfo,
        paramsBuffer,
        srcBuffer,
        effectiveCountBuf,
        dstBuffer,
        paramsOffset
      );

      const workgroupsX = Math.ceil(commandCount / this.workgroupSize);
      const computePass = isComputePass
        ? passOrEncoder
        : passOrEncoder.beginComputePass(this._computePassDesc);

      computePass.setPipeline(pipeInfo.pipeline);
      if (pipeInfo.hasDynamicParamsOffset) {
        this._dynOffsets[0] = paramsOffset;
        computePass.setBindGroup(0, bindGroup, this._dynOffsets);
      } else {
        computePass.setBindGroup(0, bindGroup);
      }
      computePass.dispatchWorkgroups(workgroupsX, 1, 1);

      if (!isComputePass && typeof computePass.end === 'function') {
        computePass.end();
      }

      recordStat('gpuClampPassesEncoded', 1, this._stats);
      recordStat('gpuClampCommandsClamped', commandCount, this._stats);
      if (zeroFirstInstance) {
        recordStat('gpuClampFirstInstanceZeroed', commandCount, this._stats);
      }
      if (hasCountBuffer) {
        recordStat('gpuClampCountBuffersBound', 1, this._stats);
      }

      return writeClampPassResult(
        outTarget,
        true,
        true,
        kind,
        commandCount,
        workgroupsX,
        dstBuffer,
        dstOffset,
        dstByteLength,
        outBytes,
        outBytes,
        zeroFirstInstance,
        hasCountBuffer,
        pipeInfo.cacheHit,
        null
      );
    }

    clampDrawIndirect(passOrEncoder, options, out) {
      return this.encodeClamp(passOrEncoder, INDIRECT_CLAMP_KIND.DRAW, options, out);
    }

    clampDrawIndexedIndirect(passOrEncoder, options, out) {
      return this.encodeClamp(passOrEncoder, INDIRECT_CLAMP_KIND.DRAW_INDEXED, options, out);
    }

    clampDispatchIndirect(passOrEncoder, options, out) {
      return this.encodeClamp(passOrEncoder, INDIRECT_CLAMP_KIND.DISPATCH, options, out);
    }

    clampDispatchMeshIndirect(passOrEncoder, options, out) {
      return this.encodeClamp(passOrEncoder, INDIRECT_CLAMP_KIND.DISPATCH_MESH, options, out);
    }

    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      target.gpuClampPassesEncoded = this._stats.gpuClampPassesEncoded;
      target.gpuClampCommandsClamped = this._stats.gpuClampCommandsClamped;
      target.gpuClampPipelinesCreated = this._stats.gpuClampPipelinesCreated;
      target.gpuClampPipelineCacheHits = this._stats.gpuClampPipelineCacheHits;
      target.gpuClampFirstInstanceZeroed = this._stats.gpuClampFirstInstanceZeroed;
      target.gpuClampCountBuffersBound = this._stats.gpuClampCountBuffersBound;
      target.boundsRejectedCount = this._stats.boundsRejectedCount;
      target.batchClampedCount = this._stats.batchClampedCount;
      target.batchLimitRejectedCount = this._stats.batchLimitRejectedCount;
      target.zeroBatchSkips = this._stats.zeroBatchSkips;
      target.zeroCountElided = this._stats.zeroCountElided;
      target.bindGroupCacheHits = this._bgCacheHits;
      target.bindGroupCacheMisses = this._bgCacheMisses;
      target.bindGroupCacheSize = this._bgCache.size;
      target.indirectFirstInstance = this.indirectFirstInstance;
      target.maxComputeWorkgroupsPerDimension = this.maxComputeWorkgroupsPerDimension;
      target.destroyed = this.destroyed;
      return target;
    }

    resetStats() {
      this._stats = createEmptyStats();
      this._bgCacheHits = 0;
      this._bgCacheMisses = 0;
    }

    _releaseGpuResources() {
      if (this._paramsBuffer && typeof this._paramsBuffer.destroy === 'function') {
        try {
          this._paramsBuffer.destroy();
        } catch (_err) {
          // Ignore device-lost cleanup errors.
        }
      }
      if (this._outputRingBuffer && typeof this._outputRingBuffer.destroy === 'function') {
        try {
          this._outputRingBuffer.destroy();
        } catch (_err) {
          // Ignore device-lost cleanup errors.
        }
      }
      this._destroyRetiredBuffers();
      this._paramsBuffer = null;
      this._outputRingBuffer = null;
      this._paramsSlotCursor = 0;
      this._outputRingCursor = 0;
      this._bgCache.clear();
      this._clearLastBgFastPath();
      this._pipeCache[0] = null;
      this._pipeCache[1] = null;
      this._pipeCache[2] = null;
      this._pipeCache[3] = null;
      this._pipeInfoScratch.module = null;
      this._pipeInfoScratch.bindGroupLayout = null;
      this._pipeInfoScratch.pipelineLayout = null;
      this._pipeInfoScratch.pipeline = null;
      this._bgEntries[0].resource.buffer = null;
      this._bgEntries[1].resource.buffer = null;
      this._bgEntries[2].resource.buffer = null;
      this._bgEntries[3].resource.buffer = null;
      this._bgDescriptor.layout = null;
      this._scratchResult.dstBuffer = null;
    }

    /**
     * Reset device-bound buffers, bind-group cache, and pipeline slots without marking the
     * executor destroyed (suitable for device-lost recovery / rebind).
     */
    reset(nextDevice) {
      this._releaseGpuResources();
      if (nextDevice && typeof nextDevice === 'object') {
        this.device = nextDevice;
        this.indirectFirstInstance = deviceSupportsIndirectFirstInstance(nextDevice);
        this.maxComputeWorkgroupsPerDimension = resolveMaxComputeWorkgroups(nextDevice);
      }
    }

    destroy() {
      if (this.destroyed) {
        return;
      }
      this.destroyed = true;
      this._releaseGpuResources();
    }
  }

  /**
   * Standalone helper to encode a GPU compute clamp pass for `draw`, `drawIndexed`,
   * `dispatch`, or `dispatchMesh` indirect arguments, caching pipelines & parameter rings
   * per `GPUDevice` via `WeakMap` (or using a caller-supplied `options.clampExecutor`).
   */
  function encodeClampedIndirectPass(passOrEncoder, kind, options, out) {
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    let executor = hasOpts ? options.clampExecutor || null : null;
    if (!executor) {
      const device = hasOpts ? options.device : null;
      if (!device || typeof device !== 'object') {
        throw new TypeError(
          'encodeClampedIndirectPass requires options.clampExecutor or options.device'
        );
      }
      executor = _deviceDefaultClampExecutors.get(device);
      if (!executor || executor.destroyed) {
        executor = new GpuIndirectClampPass({
          device,
          workgroupSize: options.workgroupSize,
          indirectFirstInstance: options.indirectFirstInstance,
          maxComputeWorkgroupsPerDimension: options.maxComputeWorkgroupsPerDimension,
        });
        _deviceDefaultClampExecutors.set(device, executor);
      }
    }
    return executor.encodeClamp(passOrEncoder, kind, options, out);
  }

  const exportedApi = Object.freeze({
    U32_MAX,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    DEFAULT_MAX_INDIRECT_BATCH_COUNT,
    DEFAULT_CLAMP_WORKGROUP_SIZE,
    CLAMP_PARAMS_UNIFORM_BYTES,
    CLAMP_PARAMS_SLOT_STRIDE,
    DISPATCH_MESH_CLAMP_OUTPUT_BYTES,
    DEFAULT_CLAMP_PARAMS_SLOTS,
    DEFAULT_CLAMP_OUTPUT_BYTES,
    SHADER_STAGE_COMPUTE,
    INDIRECT_CLAMP_KIND,
    CLAMP_BIND_GROUP_LAYOUT_ENTRIES,
    MAX_WGSL_CACHE_ENTRIES,
    MAX_DEVICE_CLAMP_PIPELINES,
    deviceSupportsIndirectFirstInstance,
    resolveMaxComputeWorkgroups,
    clampInputWordCount,
    clampOutputWordCount,
    clampKindNumericId,
    buildClampBindGroupLayoutEntries,
    packClampParamsFields,
    packClampParams,
    generateIndirectClampWgsl,
    getOrCreateIndirectClampPipeline,
    writeClampPassResult,
    encodeClampedIndirectPass,
    clearCaches,
    reset: clearCaches,
    getCacheStats,
    GpuIndirectClampPass,
    IndirectClampExecutor: GpuIndirectClampPass,
    _attachTelemetry,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IndirectClampShaders = exportedApi;
  } else if (root) {
    root.PlayGta6IndirectClampShaders = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
