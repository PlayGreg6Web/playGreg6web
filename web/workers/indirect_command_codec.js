'use strict';

// Command-signature layout definitions, record/batch codec, draw/dispatch argument validation,
// multi-draw buffer planning, and shared telemetry helpers for WebGPU indirect execution.
// Zero external dependencies; dual UMD export for classic Web Workers
// (globalThis.PlayGta6IndirectCommandCodec) and Node.js CommonJS (module.exports).

(function (root) {
  const U32_MAX = 0xffffffff;
  const I32_MIN = -0x80000000;
  const I32_MAX = 0x7fffffff;
  const INDIRECT_OFFSET_ALIGNMENT = 4;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;
  const DEFAULT_MAX_INDIRECT_BATCH_COUNT = 4096;
  const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  const HAS_SHARED_ARRAY_BUFFER = typeof SharedArrayBuffer === 'function';

  // WeakMap-cached full-buffer Uint8Array views (zero retention leaks, zero per-call
  // DataView/Uint8Array wrapper allocations when encoding/decoding ArrayBuffer or typed views).
  const _bufferU8Cache = new WeakMap();

  function getCachedU8View(buffer) {
    let view = _bufferU8Cache.get(buffer);
    if (view === undefined) {
      view = new Uint8Array(buffer);
      _bufferU8Cache.set(buffer, view);
    }
    return view;
  }

  function isRawArrayBuffer(value) {
    return (
      value instanceof ArrayBuffer ||
      (HAS_SHARED_ARRAY_BUFFER && value instanceof SharedArrayBuffer)
    );
  }

  const _tmpBatchCount = {
    count: 0,
    requestedCount: 0,
    clamped: false,
    maxIndirectBatchCount: DEFAULT_MAX_INDIRECT_BATCH_COUNT,
  };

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

  const INDIRECT_KIND = Object.freeze({
    DRAW: 'draw',
    DRAW_INDEXED: 'drawIndexed',
    DISPATCH: 'dispatch',
  });

  // Field layouts: byte offsets in the record. `signed` marks i32 fields.
  const DRAW_INDIRECT_LAYOUT = Object.freeze({
    byteSize: 16,
    fields: Object.freeze({
      vertexCount: Object.freeze({ offset: 0, signed: false }),
      instanceCount: Object.freeze({ offset: 4, signed: false }),
      firstVertex: Object.freeze({ offset: 8, signed: false }),
      firstInstance: Object.freeze({ offset: 12, signed: false }),
    }),
  });
  const DRAW_INDEXED_INDIRECT_LAYOUT = Object.freeze({
    byteSize: 20,
    fields: Object.freeze({
      indexCount: Object.freeze({ offset: 0, signed: false }),
      instanceCount: Object.freeze({ offset: 4, signed: false }),
      firstIndex: Object.freeze({ offset: 8, signed: false }),
      baseVertex: Object.freeze({ offset: 12, signed: true }),
      firstInstance: Object.freeze({ offset: 16, signed: false }),
    }),
  });
  const DISPATCH_INDIRECT_LAYOUT = Object.freeze({
    byteSize: 12,
    fields: Object.freeze({
      x: Object.freeze({ offset: 0, signed: false }),
      y: Object.freeze({ offset: 4, signed: false }),
      z: Object.freeze({ offset: 8, signed: false }),
    }),
  });

  const LAYOUTS = Object.freeze({
    [INDIRECT_KIND.DRAW]: DRAW_INDIRECT_LAYOUT,
    [INDIRECT_KIND.DRAW_INDEXED]: DRAW_INDEXED_INDIRECT_LAYOUT,
    [INDIRECT_KIND.DISPATCH]: DISPATCH_INDIRECT_LAYOUT,
  });

  const DRAW_INDIRECT_BYTES = DRAW_INDIRECT_LAYOUT.byteSize;
  const DRAW_INDEXED_INDIRECT_BYTES = DRAW_INDEXED_INDIRECT_LAYOUT.byteSize;
  const DISPATCH_INDIRECT_BYTES = DISPATCH_INDIRECT_LAYOUT.byteSize;

  // WGSL structs that alias the indirect buffer in a culling compute shader.
  // A struct of N u32/i32 members has size 4N and alignment 4, so `array<T>` has stride 4N:
  // 16 for DrawIndirectArgs and 20 (NOT 16 or 32) for DrawIndexedIndirectArgs. Slot `i` lives
  // at byte offset `i * stride`, so `args[i].instance_count` is at `i * 20 + 4`.
  const WGSL_STRUCTS = Object.freeze({
    [INDIRECT_KIND.DRAW]: [
      'struct DrawIndirectArgs {',
      '  vertex_count: u32,',
      '  instance_count: u32,',
      '  first_vertex: u32,',
      '  first_instance: u32,',
      '}',
    ].join('\n'),
    [INDIRECT_KIND.DRAW_INDEXED]: [
      'struct DrawIndexedIndirectArgs {',
      '  index_count: u32,',
      '  instance_count: u32,',
      '  first_index: u32,',
      '  base_vertex: i32,',
      '  first_instance: u32,',
      '}',
    ].join('\n'),
    [INDIRECT_KIND.DISPATCH]: [
      'struct DispatchIndirectArgs {',
      '  x: u32,',
      '  y: u32,',
      '  z: u32,',
      '}',
    ].join('\n'),
  });

  // Fast-path validation status codes (zero allocation on hot paths).
  const RANGE_OK = 0;
  const RANGE_INVALID_OFFSET = 1;
  const RANGE_INVALID_RECORD_SIZE = 2;
  const RANGE_NOT_INDIRECT = 3;
  const RANGE_DESTROYED_BUFFER = 4;
  const RANGE_MISALIGNED_OFFSET = 5;
  const RANGE_INVALID_OPT_BUFFER_SIZE = 6;
  const RANGE_INVALID_BUFFER_SIZE = 7;
  const RANGE_OUT_OF_BOUNDS = 8;

  const RANGE_CODE_TO_REASON = Object.freeze([
    null,
    'INVALID_OFFSET',
    'INVALID_RECORD_SIZE',
    'NOT_INDIRECT',
    'DESTROYED_BUFFER',
    'MISALIGNED_OFFSET',
    'OUT_OF_BOUNDS',
    'OUT_OF_BOUNDS',
    'OUT_OF_BOUNDS',
  ]);

  function createEmptyStats() {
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

  let moduleStats = createEmptyStats();

  function recordStat(field, delta = 1, instanceStats = null) {
    if (!delta) {
      return;
    }
    moduleStats[field] += delta;
    if (instanceStats) {
      instanceStats[field] += delta;
    }
  }

  function recordMaxStat(field, value, instanceStats = null) {
    if (value > moduleStats[field]) {
      moduleStats[field] = value;
    }
    if (instanceStats && value > instanceStats[field]) {
      instanceStats[field] = value;
    }
  }

  function recordEncodedKind(kind, count, instanceStats = null) {
    if (!count) {
      return;
    }
    moduleStats.validatedIndirectDraws += count;
    if (instanceStats) {
      instanceStats.validatedIndirectDraws += count;
    }
    if (kind === INDIRECT_KIND.DRAW) {
      moduleStats.indirectDrawsEncoded += count;
      moduleStats.indirectDraws += count;
      if (instanceStats) {
        instanceStats.indirectDrawsEncoded += count;
        instanceStats.indirectDraws += count;
      }
    } else if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      moduleStats.indirectIndexedDrawsEncoded += count;
      moduleStats.indirectIndexedDraws += count;
      if (instanceStats) {
        instanceStats.indirectIndexedDrawsEncoded += count;
        instanceStats.indirectIndexedDraws += count;
      }
    } else if (kind === INDIRECT_KIND.DISPATCH) {
      moduleStats.indirectDispatchesEncoded += count;
      moduleStats.indirectDispatches += count;
      if (instanceStats) {
        instanceStats.indirectDispatchesEncoded += count;
        instanceStats.indirectDispatches += count;
      }
    }
  }

  function recordBoundsRejection(instanceStats = null) {
    moduleStats.boundsRejectedCount += 1;
    moduleStats.clampedOrSkippedInvalid += 1;
    if (instanceStats) {
      instanceStats.boundsRejectedCount += 1;
      instanceStats.clampedOrSkippedInvalid += 1;
    }
  }

  function isOutOfBoundsRangeStatus(status) {
    return (
      status === RANGE_OUT_OF_BOUNDS ||
      status === RANGE_INVALID_OFFSET ||
      status === RANGE_INVALID_OPT_BUFFER_SIZE ||
      status === RANGE_INVALID_BUFFER_SIZE
    );
  }

  function recordRangeRejection(status, instanceStats = null, skippedCount = 1, elided = false) {
    recordBoundsRejection(instanceStats);
    const delta = skippedCount > 0 ? skippedCount : 1;
    if (status === RANGE_MISALIGNED_OFFSET) {
      recordStat('skippedMisalignedDraws', delta, instanceStats);
    } else if (isOutOfBoundsRangeStatus(status)) {
      recordStat('skippedOutOfBoundsDraws', delta, instanceStats);
      if (elided) {
        recordStat('outOfBoundsElided', delta, instanceStats);
      }
    }
  }

  function recordBatchClamped(instanceStats = null) {
    moduleStats.batchClampedCount += 1;
    moduleStats.clampedOrSkippedInvalid += 1;
    if (instanceStats) {
      instanceStats.batchClampedCount += 1;
      instanceStats.clampedOrSkippedInvalid += 1;
    }
  }

  function recordBatchLimitRejected(instanceStats = null) {
    moduleStats.boundsRejectedCount += 1;
    moduleStats.batchLimitRejectedCount += 1;
    moduleStats.clampedOrSkippedInvalid += 1;
    if (instanceStats) {
      instanceStats.boundsRejectedCount += 1;
      instanceStats.batchLimitRejectedCount += 1;
      instanceStats.clampedOrSkippedInvalid += 1;
    }
  }

  /**
   * Return a sanitized numeric snapshot of module-level indirect execution telemetry.
   *
   * @returns {object}
   */
  function getStats() {
    return {
      indirectDrawsEncoded: moduleStats.indirectDrawsEncoded,
      indirectIndexedDrawsEncoded: moduleStats.indirectIndexedDrawsEncoded,
      indirectDispatchesEncoded: moduleStats.indirectDispatchesEncoded,
      boundsRejectedCount: moduleStats.boundsRejectedCount,
      zeroBatchSkips: moduleStats.zeroBatchSkips,
      batchLimitRejectedCount: moduleStats.batchLimitRejectedCount,
      batchClampedCount: moduleStats.batchClampedCount,
      indirectDraws: moduleStats.indirectDraws,
      indirectIndexedDraws: moduleStats.indirectIndexedDraws,
      indirectDispatches: moduleStats.indirectDispatches,
      clampedOrSkippedInvalid: moduleStats.clampedOrSkippedInvalid,
      maxMultiDrawCount: moduleStats.maxMultiDrawCount,
      validatedIndirectDraws: moduleStats.validatedIndirectDraws,
      skippedOutOfBoundsDraws: moduleStats.skippedOutOfBoundsDraws,
      skippedMisalignedDraws: moduleStats.skippedMisalignedDraws,
      skippedZeroCountDraws: moduleStats.skippedZeroCountDraws,
      batchesDispatched: moduleStats.batchesDispatched,
      commandsValidated: moduleStats.commandsValidated,
      zeroCountElided: moduleStats.zeroCountElided,
      outOfBoundsElided: moduleStats.outOfBoundsElided,
      gpuClampPassesEncoded: moduleStats.gpuClampPassesEncoded,
      gpuClampCommandsClamped: moduleStats.gpuClampCommandsClamped,
      gpuClampPipelinesCreated: moduleStats.gpuClampPipelinesCreated,
      gpuClampPipelineCacheHits: moduleStats.gpuClampPipelineCacheHits,
      gpuClampFirstInstanceZeroed: moduleStats.gpuClampFirstInstanceZeroed,
      gpuClampCountBuffersBound: moduleStats.gpuClampCountBuffersBound,
      meshOrchestrationsEncoded: moduleStats.meshOrchestrationsEncoded,
      meshIndirectDispatches: moduleStats.meshIndirectDispatches,
      meshZeroCountElided: moduleStats.meshZeroCountElided,
    };
  }

  /**
   * Reset module-level indirect execution telemetry counters to zero.
   */
  function resetStats() {
    moduleStats.indirectDrawsEncoded = 0;
    moduleStats.indirectIndexedDrawsEncoded = 0;
    moduleStats.indirectDispatchesEncoded = 0;
    moduleStats.boundsRejectedCount = 0;
    moduleStats.zeroBatchSkips = 0;
    moduleStats.batchLimitRejectedCount = 0;
    moduleStats.batchClampedCount = 0;
    moduleStats.indirectDraws = 0;
    moduleStats.indirectIndexedDraws = 0;
    moduleStats.indirectDispatches = 0;
    moduleStats.clampedOrSkippedInvalid = 0;
    moduleStats.maxMultiDrawCount = 0;
    moduleStats.validatedIndirectDraws = 0;
    moduleStats.skippedOutOfBoundsDraws = 0;
    moduleStats.skippedMisalignedDraws = 0;
    moduleStats.skippedZeroCountDraws = 0;
    moduleStats.batchesDispatched = 0;
    moduleStats.commandsValidated = 0;
    moduleStats.zeroCountElided = 0;
    moduleStats.outOfBoundsElided = 0;
    moduleStats.gpuClampPassesEncoded = 0;
    moduleStats.gpuClampCommandsClamped = 0;
    moduleStats.gpuClampPipelinesCreated = 0;
    moduleStats.gpuClampPipelineCacheHits = 0;
    moduleStats.gpuClampFirstInstanceZeroed = 0;
    moduleStats.gpuClampCountBuffersBound = 0;
    moduleStats.meshOrchestrationsEncoded = 0;
    moduleStats.meshIndirectDispatches = 0;
    moduleStats.meshZeroCountElided = 0;
  }

  const _telemetry = Object.freeze({
    createEmptyStats,
    recordStat,
    recordMaxStat,
    recordEncodedKind,
    recordBoundsRejection,
    isOutOfBoundsRangeStatus,
    recordRangeRejection,
    recordBatchClamped,
    recordBatchLimitRejected,
    getStats,
    resetStats,
  });

  /**
   * Error raised for arguments that WebGPU would reject (or that cannot be encoded).
   * `code` is a stable machine-readable identifier.
   */
  class IndirectDrawError extends Error {
    /**
     * @param {string} code
     * @param {string} message
     */
    constructor(code, message) {
      super(message);
      this.name = 'IndirectDrawError';
      this.code = code;
    }
  }

  function assertNonNegativeInteger(value, name) {
    if (!Number.isInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative integer, got ${value}`);
    }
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

  function layoutFor(kind) {
    const layout = LAYOUTS[kind];
    if (!layout) {
      throw new TypeError(`unknown indirect kind '${kind}'`);
    }
    return layout;
  }

  /**
   * Byte size of one indirect record of `kind` (16 / 20 / 12).
   *
   * @param {string} kind One of INDIRECT_KIND.
   * @returns {number}
   */
  function recordByteSize(kind) {
    return layoutFor(kind).byteSize;
  }

  /**
   * WGSL source of the struct aliasing a record of `kind`.
   *
   * @param {string} kind One of INDIRECT_KIND.
   * @returns {string}
   */
  function wgslStructSource(kind) {
    layoutFor(kind);
    return WGSL_STRUCTS[kind];
  }

  /**
   * WGSL array stride (bytes) for `array<Struct>` of `kind`; equals the record size.
   *
   * @param {string} kind
   * @returns {number}
   */
  function wgslArrayStride(kind) {
    return layoutFor(kind).byteSize;
  }

  function checkField(kind, name, value, signed) {
    if (typeof value !== 'number') {
      throw new TypeError(`${kind}.${name} must be an integer, got ${value}`);
    }
    if (signed) {
      if ((value | 0) !== value) {
        if (!Number.isInteger(value)) {
          throw new TypeError(`${kind}.${name} must be an integer, got ${value}`);
        }
        throw new RangeError(`${kind}.${name} must be in [${I32_MIN}, ${I32_MAX}], got ${value}`);
      }
      return value;
    }
    if ((value >>> 0) !== value) {
      if (!Number.isInteger(value)) {
        throw new TypeError(`${kind}.${name} must be an integer, got ${value}`);
      }
      throw new RangeError(`${kind}.${name} must be in [0, ${U32_MAX}], got ${value}`);
    }
    return value;
  }

  /**
   * Validate field types and ranges of a record and apply defaults. Only `firstVertex`,
   * `firstIndex`, `baseVertex` and `firstInstance` default to 0; counts are required.
   * Pass an optional preallocated `out` object to avoid per-call allocations.
   *
   * @param {string} kind One of INDIRECT_KIND.
   * @param {object} record
   * @param {object} [out]
   * @returns {object}
   */
  function normalizeRecord(kind, record, out) {
    layoutFor(kind);
    if (record === null || typeof record !== 'object') {
      throw new TypeError(`${kind} record must be an object`);
    }
    const target = out !== undefined && out !== null && typeof out === 'object' ? out : null;
    if (kind === INDIRECT_KIND.DRAW) {
      const vertexCount = checkField(kind, 'vertexCount', record.vertexCount, false);
      const instanceCount = checkField(kind, 'instanceCount', record.instanceCount, false);
      const firstVertex = checkField(
        kind,
        'firstVertex',
        record.firstVertex === undefined ? 0 : record.firstVertex,
        false
      );
      const firstInstance = checkField(
        kind,
        'firstInstance',
        record.firstInstance === undefined ? 0 : record.firstInstance,
        false
      );
      if (target !== null) {
        target.vertexCount = vertexCount;
        target.instanceCount = instanceCount;
        target.firstVertex = firstVertex;
        target.firstInstance = firstInstance;
        return target;
      }
      return { vertexCount, instanceCount, firstVertex, firstInstance };
    }
    if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      const indexCount = checkField(kind, 'indexCount', record.indexCount, false);
      const instanceCount = checkField(kind, 'instanceCount', record.instanceCount, false);
      const firstIndex = checkField(
        kind,
        'firstIndex',
        record.firstIndex === undefined ? 0 : record.firstIndex,
        false
      );
      const baseVertex = checkField(
        kind,
        'baseVertex',
        record.baseVertex === undefined ? 0 : record.baseVertex,
        true
      );
      const firstInstance = checkField(
        kind,
        'firstInstance',
        record.firstInstance === undefined ? 0 : record.firstInstance,
        false
      );
      if (target !== null) {
        target.indexCount = indexCount;
        target.instanceCount = instanceCount;
        target.firstIndex = firstIndex;
        target.baseVertex = baseVertex;
        target.firstInstance = firstInstance;
        return target;
      }
      return { indexCount, instanceCount, firstIndex, baseVertex, firstInstance };
    }
    const x = checkField(kind, 'x', record.x, false);
    const y = checkField(kind, 'y', record.y, false);
    const z = checkField(kind, 'z', record.z, false);
    if (target !== null) {
      target.x = x;
      target.y = y;
      target.z = z;
      return target;
    }
    return { x, y, z };
  }

  function writeU32BytesLE(bytes, offset, value) {
    bytes[offset] = value & 0xff;
    bytes[offset + 1] = (value >>> 8) & 0xff;
    bytes[offset + 2] = (value >>> 16) & 0xff;
    bytes[offset + 3] = (value >>> 24) & 0xff;
  }

  function readU32BytesLE(bytes, offset) {
    return (
      (bytes[offset] |
        (bytes[offset + 1] << 8) |
        (bytes[offset + 2] << 16) |
        (bytes[offset + 3] << 24)) >>>
      0
    );
  }

  function readI32BytesLE(bytes, offset) {
    return (
      bytes[offset] |
      (bytes[offset + 1] << 8) |
      (bytes[offset + 2] << 16) |
      (bytes[offset + 3] << 24)
    );
  }

  function assertTargetBounds(byteLength, byteOffset, neededBytes, label) {
    assertNonNegativeInteger(byteOffset, 'byteOffset');
    if (byteOffset + neededBytes > byteLength) {
      throw new RangeError(
        `${label}: ${neededBytes} bytes at offset ${byteOffset} exceed target of ${byteLength} bytes`
      );
    }
  }

  function writeDrawFieldsToTarget(target, byteOffset, f0, f1, f2, f3) {
    if (target instanceof Uint8Array) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDIRECT_BYTES, 'encode draw');
      writeU32BytesLE(target, byteOffset, f0);
      writeU32BytesLE(target, byteOffset + 4, f1);
      writeU32BytesLE(target, byteOffset + 8, f2);
      writeU32BytesLE(target, byteOffset + 12, f3);
      return;
    }
    if (
      IS_LITTLE_ENDIAN &&
      (target instanceof Uint32Array || target instanceof Int32Array) &&
      isAligned4Fast(byteOffset)
    ) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDIRECT_BYTES, 'encode draw');
      const idx = byteOffset <= 0x7fffffff ? byteOffset >>> 2 : byteOffset / 4;
      target[idx] = f0;
      target[idx + 1] = f1;
      target[idx + 2] = f2;
      target[idx + 3] = f3;
      return;
    }
    if (target instanceof DataView) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDIRECT_BYTES, 'encode draw');
      target.setUint32(byteOffset, f0, true);
      target.setUint32(byteOffset + 4, f1, true);
      target.setUint32(byteOffset + 8, f2, true);
      target.setUint32(byteOffset + 12, f3, true);
      return;
    }
    if (ArrayBuffer.isView(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDIRECT_BYTES, 'encode draw');
      const u8 = getCachedU8View(target.buffer);
      const off = target.byteOffset + byteOffset;
      writeU32BytesLE(u8, off, f0);
      writeU32BytesLE(u8, off + 4, f1);
      writeU32BytesLE(u8, off + 8, f2);
      writeU32BytesLE(u8, off + 12, f3);
      return;
    }
    if (isRawArrayBuffer(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDIRECT_BYTES, 'encode draw');
      const u8 = getCachedU8View(target);
      writeU32BytesLE(u8, byteOffset, f0);
      writeU32BytesLE(u8, byteOffset + 4, f1);
      writeU32BytesLE(u8, byteOffset + 8, f2);
      writeU32BytesLE(u8, byteOffset + 12, f3);
      return;
    }
    throw new TypeError('encode draw expects an ArrayBuffer, DataView, or typed array');
  }

  function writeDrawIndexedFieldsToTarget(target, byteOffset, f0, f1, f2, f3i, f4) {
    if (target instanceof Uint8Array) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDEXED_INDIRECT_BYTES, 'encode drawIndexed');
      writeU32BytesLE(target, byteOffset, f0);
      writeU32BytesLE(target, byteOffset + 4, f1);
      writeU32BytesLE(target, byteOffset + 8, f2);
      writeU32BytesLE(target, byteOffset + 12, f3i);
      writeU32BytesLE(target, byteOffset + 16, f4);
      return;
    }
    if (
      IS_LITTLE_ENDIAN &&
      (target instanceof Uint32Array || target instanceof Int32Array) &&
      isAligned4Fast(byteOffset)
    ) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDEXED_INDIRECT_BYTES, 'encode drawIndexed');
      const idx = byteOffset <= 0x7fffffff ? byteOffset >>> 2 : byteOffset / 4;
      target[idx] = f0;
      target[idx + 1] = f1;
      target[idx + 2] = f2;
      target[idx + 3] = f3i >>> 0;
      target[idx + 4] = f4;
      return;
    }
    if (target instanceof DataView) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDEXED_INDIRECT_BYTES, 'encode drawIndexed');
      target.setUint32(byteOffset, f0, true);
      target.setUint32(byteOffset + 4, f1, true);
      target.setUint32(byteOffset + 8, f2, true);
      target.setInt32(byteOffset + 12, f3i, true);
      target.setUint32(byteOffset + 16, f4, true);
      return;
    }
    if (ArrayBuffer.isView(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDEXED_INDIRECT_BYTES, 'encode drawIndexed');
      const u8 = getCachedU8View(target.buffer);
      const off = target.byteOffset + byteOffset;
      writeU32BytesLE(u8, off, f0);
      writeU32BytesLE(u8, off + 4, f1);
      writeU32BytesLE(u8, off + 8, f2);
      writeU32BytesLE(u8, off + 12, f3i);
      writeU32BytesLE(u8, off + 16, f4);
      return;
    }
    if (isRawArrayBuffer(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DRAW_INDEXED_INDIRECT_BYTES, 'encode drawIndexed');
      const u8 = getCachedU8View(target);
      writeU32BytesLE(u8, byteOffset, f0);
      writeU32BytesLE(u8, byteOffset + 4, f1);
      writeU32BytesLE(u8, byteOffset + 8, f2);
      writeU32BytesLE(u8, byteOffset + 12, f3i);
      writeU32BytesLE(u8, byteOffset + 16, f4);
      return;
    }
    throw new TypeError('encode drawIndexed expects an ArrayBuffer, DataView, or typed array');
  }

  function writeDispatchFieldsToTarget(target, byteOffset, f0, f1, f2) {
    if (target instanceof Uint8Array) {
      assertTargetBounds(target.byteLength, byteOffset, DISPATCH_INDIRECT_BYTES, 'encode dispatch');
      writeU32BytesLE(target, byteOffset, f0);
      writeU32BytesLE(target, byteOffset + 4, f1);
      writeU32BytesLE(target, byteOffset + 8, f2);
      return;
    }
    if (
      IS_LITTLE_ENDIAN &&
      (target instanceof Uint32Array || target instanceof Int32Array) &&
      isAligned4Fast(byteOffset)
    ) {
      assertTargetBounds(target.byteLength, byteOffset, DISPATCH_INDIRECT_BYTES, 'encode dispatch');
      const idx = byteOffset <= 0x7fffffff ? byteOffset >>> 2 : byteOffset / 4;
      target[idx] = f0;
      target[idx + 1] = f1;
      target[idx + 2] = f2;
      return;
    }
    if (target instanceof DataView) {
      assertTargetBounds(target.byteLength, byteOffset, DISPATCH_INDIRECT_BYTES, 'encode dispatch');
      target.setUint32(byteOffset, f0, true);
      target.setUint32(byteOffset + 4, f1, true);
      target.setUint32(byteOffset + 8, f2, true);
      return;
    }
    if (ArrayBuffer.isView(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DISPATCH_INDIRECT_BYTES, 'encode dispatch');
      const u8 = getCachedU8View(target.buffer);
      const off = target.byteOffset + byteOffset;
      writeU32BytesLE(u8, off, f0);
      writeU32BytesLE(u8, off + 4, f1);
      writeU32BytesLE(u8, off + 8, f2);
      return;
    }
    if (isRawArrayBuffer(target)) {
      assertTargetBounds(target.byteLength, byteOffset, DISPATCH_INDIRECT_BYTES, 'encode dispatch');
      const u8 = getCachedU8View(target);
      writeU32BytesLE(u8, byteOffset, f0);
      writeU32BytesLE(u8, byteOffset + 4, f1);
      writeU32BytesLE(u8, byteOffset + 8, f2);
      return;
    }
    throw new TypeError('encode dispatch expects an ArrayBuffer, DataView, or typed array');
  }

  /**
   * Encode one record of `kind` into `target` at `byteOffset` (little-endian).
   * Zero-allocation fast path for `Uint8Array`, 4-byte-aligned `Uint32Array`, and `DataView`.
   *
   * @param {string} kind One of INDIRECT_KIND.
   * @param {object} record
   * @param {ArrayBuffer|DataView|ArrayBufferView} target
   * @param {number} [byteOffset=0]
   * @returns {number} Bytes written.
   */
  function encodeRecord(kind, record, target, byteOffset = 0) {
    layoutFor(kind);
    if (record === null || typeof record !== 'object') {
      throw new TypeError(`${kind} record must be an object`);
    }
    if (kind === INDIRECT_KIND.DRAW) {
      const vertexCount = checkField(kind, 'vertexCount', record.vertexCount, false);
      const instanceCount = checkField(kind, 'instanceCount', record.instanceCount, false);
      const firstVertex = checkField(
        kind,
        'firstVertex',
        record.firstVertex === undefined ? 0 : record.firstVertex,
        false
      );
      const firstInstance = checkField(
        kind,
        'firstInstance',
        record.firstInstance === undefined ? 0 : record.firstInstance,
        false
      );
      writeDrawFieldsToTarget(target, byteOffset, vertexCount, instanceCount, firstVertex, firstInstance);
      return DRAW_INDIRECT_BYTES;
    }
    if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      const indexCount = checkField(kind, 'indexCount', record.indexCount, false);
      const instanceCount = checkField(kind, 'instanceCount', record.instanceCount, false);
      const firstIndex = checkField(
        kind,
        'firstIndex',
        record.firstIndex === undefined ? 0 : record.firstIndex,
        false
      );
      const baseVertex = checkField(
        kind,
        'baseVertex',
        record.baseVertex === undefined ? 0 : record.baseVertex,
        true
      );
      const firstInstance = checkField(
        kind,
        'firstInstance',
        record.firstInstance === undefined ? 0 : record.firstInstance,
        false
      );
      writeDrawIndexedFieldsToTarget(
        target,
        byteOffset,
        indexCount,
        instanceCount,
        firstIndex,
        baseVertex,
        firstInstance
      );
      return DRAW_INDEXED_INDIRECT_BYTES;
    }
    const x = checkField(kind, 'x', record.x, false);
    const y = checkField(kind, 'y', record.y, false);
    const z = checkField(kind, 'z', record.z, false);
    writeDispatchFieldsToTarget(target, byteOffset, x, y, z);
    return DISPATCH_INDIRECT_BYTES;
  }

  /**
   * Decode one record of `kind` from `source` at `byteOffset`.
   * Pass an optional preallocated `out` object to avoid per-call allocations.
   *
   * @param {string} kind One of INDIRECT_KIND.
   * @param {ArrayBuffer|DataView|ArrayBufferView} source
   * @param {number} [byteOffset=0]
   * @param {object} [out]
   * @returns {object}
   */
  function decodeRecord(kind, source, byteOffset = 0, out) {
    const layout = layoutFor(kind);
    const target = out !== undefined && out !== null && typeof out === 'object' ? out : null;
    const isU8 = source instanceof Uint8Array;
    const isAlignedU32 =
      !isU8 &&
      IS_LITTLE_ENDIAN &&
      (source instanceof Uint32Array || source instanceof Int32Array) &&
      isAligned4Fast(byteOffset);

    if (isU8) {
      assertTargetBounds(source.byteLength, byteOffset, layout.byteSize, `decode ${kind}`);
      if (kind === INDIRECT_KIND.DRAW) {
        const vertexCount = readU32BytesLE(source, byteOffset);
        const instanceCount = readU32BytesLE(source, byteOffset + 4);
        const firstVertex = readU32BytesLE(source, byteOffset + 8);
        const firstInstance = readU32BytesLE(source, byteOffset + 12);
        if (target !== null) {
          target.vertexCount = vertexCount;
          target.instanceCount = instanceCount;
          target.firstVertex = firstVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { vertexCount, instanceCount, firstVertex, firstInstance };
      }
      if (kind === INDIRECT_KIND.DRAW_INDEXED) {
        const indexCount = readU32BytesLE(source, byteOffset);
        const instanceCount = readU32BytesLE(source, byteOffset + 4);
        const firstIndex = readU32BytesLE(source, byteOffset + 8);
        const baseVertex = readI32BytesLE(source, byteOffset + 12);
        const firstInstance = readU32BytesLE(source, byteOffset + 16);
        if (target !== null) {
          target.indexCount = indexCount;
          target.instanceCount = instanceCount;
          target.firstIndex = firstIndex;
          target.baseVertex = baseVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { indexCount, instanceCount, firstIndex, baseVertex, firstInstance };
      }
      const x = readU32BytesLE(source, byteOffset);
      const y = readU32BytesLE(source, byteOffset + 4);
      const z = readU32BytesLE(source, byteOffset + 8);
      if (target !== null) {
        target.x = x;
        target.y = y;
        target.z = z;
        return target;
      }
      return { x, y, z };
    }

    if (isAlignedU32) {
      assertTargetBounds(source.byteLength, byteOffset, layout.byteSize, `decode ${kind}`);
      const idx = byteOffset <= 0x7fffffff ? byteOffset >>> 2 : byteOffset / 4;
      if (kind === INDIRECT_KIND.DRAW) {
        const vertexCount = source[idx] >>> 0;
        const instanceCount = source[idx + 1] >>> 0;
        const firstVertex = source[idx + 2] >>> 0;
        const firstInstance = source[idx + 3] >>> 0;
        if (target !== null) {
          target.vertexCount = vertexCount;
          target.instanceCount = instanceCount;
          target.firstVertex = firstVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { vertexCount, instanceCount, firstVertex, firstInstance };
      }
      if (kind === INDIRECT_KIND.DRAW_INDEXED) {
        const indexCount = source[idx] >>> 0;
        const instanceCount = source[idx + 1] >>> 0;
        const firstIndex = source[idx + 2] >>> 0;
        const baseVertex = source[idx + 3] | 0;
        const firstInstance = source[idx + 4] >>> 0;
        if (target !== null) {
          target.indexCount = indexCount;
          target.instanceCount = instanceCount;
          target.firstIndex = firstIndex;
          target.baseVertex = baseVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { indexCount, instanceCount, firstIndex, baseVertex, firstInstance };
      }
      const x = source[idx] >>> 0;
      const y = source[idx + 1] >>> 0;
      const z = source[idx + 2] >>> 0;
      if (target !== null) {
        target.x = x;
        target.y = y;
        target.z = z;
        return target;
      }
      return { x, y, z };
    }

    if (source instanceof DataView) {
      assertTargetBounds(source.byteLength, byteOffset, layout.byteSize, `decode ${kind}`);
      if (kind === INDIRECT_KIND.DRAW) {
        const vertexCount = source.getUint32(byteOffset, true);
        const instanceCount = source.getUint32(byteOffset + 4, true);
        const firstVertex = source.getUint32(byteOffset + 8, true);
        const firstInstance = source.getUint32(byteOffset + 12, true);
        if (target !== null) {
          target.vertexCount = vertexCount;
          target.instanceCount = instanceCount;
          target.firstVertex = firstVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { vertexCount, instanceCount, firstVertex, firstInstance };
      }
      if (kind === INDIRECT_KIND.DRAW_INDEXED) {
        const indexCount = source.getUint32(byteOffset, true);
        const instanceCount = source.getUint32(byteOffset + 4, true);
        const firstIndex = source.getUint32(byteOffset + 8, true);
        const baseVertex = source.getInt32(byteOffset + 12, true);
        const firstInstance = source.getUint32(byteOffset + 16, true);
        if (target !== null) {
          target.indexCount = indexCount;
          target.instanceCount = instanceCount;
          target.firstIndex = firstIndex;
          target.baseVertex = baseVertex;
          target.firstInstance = firstInstance;
          return target;
        }
        return { indexCount, instanceCount, firstIndex, baseVertex, firstInstance };
      }
      const x = source.getUint32(byteOffset, true);
      const y = source.getUint32(byteOffset + 4, true);
      const z = source.getUint32(byteOffset + 8, true);
      if (target !== null) {
        target.x = x;
        target.y = y;
        target.z = z;
        return target;
      }
      return { x, y, z };
    }

    let bytes;
    let absOff;
    if (ArrayBuffer.isView(source)) {
      assertTargetBounds(source.byteLength, byteOffset, layout.byteSize, `decode ${kind}`);
      bytes = getCachedU8View(source.buffer);
      absOff = source.byteOffset + byteOffset;
    } else if (isRawArrayBuffer(source)) {
      assertTargetBounds(source.byteLength, byteOffset, layout.byteSize, `decode ${kind}`);
      bytes = getCachedU8View(source);
      absOff = byteOffset;
    } else {
      throw new TypeError(`decode ${kind} expects an ArrayBuffer, DataView, or typed array`);
    }

    if (kind === INDIRECT_KIND.DRAW) {
      const vertexCount = readU32BytesLE(bytes, absOff);
      const instanceCount = readU32BytesLE(bytes, absOff + 4);
      const firstVertex = readU32BytesLE(bytes, absOff + 8);
      const firstInstance = readU32BytesLE(bytes, absOff + 12);
      if (target !== null) {
        target.vertexCount = vertexCount;
        target.instanceCount = instanceCount;
        target.firstVertex = firstVertex;
        target.firstInstance = firstInstance;
        return target;
      }
      return { vertexCount, instanceCount, firstVertex, firstInstance };
    }
    if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      const indexCount = readU32BytesLE(bytes, absOff);
      const instanceCount = readU32BytesLE(bytes, absOff + 4);
      const firstIndex = readU32BytesLE(bytes, absOff + 8);
      const baseVertex = readI32BytesLE(bytes, absOff + 12);
      const firstInstance = readU32BytesLE(bytes, absOff + 16);
      if (target !== null) {
        target.indexCount = indexCount;
        target.instanceCount = instanceCount;
        target.firstIndex = firstIndex;
        target.baseVertex = baseVertex;
        target.firstInstance = firstInstance;
        return target;
      }
      return { indexCount, instanceCount, firstIndex, baseVertex, firstInstance };
    }
    const x = readU32BytesLE(bytes, absOff);
    const y = readU32BytesLE(bytes, absOff + 4);
    const z = readU32BytesLE(bytes, absOff + 8);
    if (target !== null) {
      target.x = x;
      target.y = y;
      target.z = z;
      return target;
    }
    return { x, y, z };
  }

  /**
   * Zero-allocation `drawIndirect` record encoder (16 bytes) writing directly into `target` at `byteOffset`.
   */
  function encodeDrawIndirectInto(record, target, byteOffset = 0) {
    return encodeRecord(INDIRECT_KIND.DRAW, record, target, byteOffset);
  }

  /**
   * Zero-allocation `drawIndexedIndirect` record encoder (20 bytes) writing directly into `target` at `byteOffset`.
   */
  function encodeDrawIndexedIndirectInto(record, target, byteOffset = 0) {
    return encodeRecord(INDIRECT_KIND.DRAW_INDEXED, record, target, byteOffset);
  }

  /**
   * Zero-allocation `dispatchWorkgroupsIndirect` record encoder (12 bytes) writing directly into `target` at `byteOffset`.
   */
  function encodeDispatchIndirectInto(record, target, byteOffset = 0) {
    return encodeRecord(INDIRECT_KIND.DISPATCH, record, target, byteOffset);
  }

  /**
   * Encode a `drawIndirect` record (16 bytes) into a new Uint8Array.
   */
  function encodeDrawIndirect(record) {
    const bytes = new Uint8Array(DRAW_INDIRECT_BYTES);
    encodeRecord(INDIRECT_KIND.DRAW, record, bytes, 0);
    return bytes;
  }

  /**
   * Encode a `drawIndexedIndirect` record (20 bytes, i32 baseVertex) into a new Uint8Array.
   */
  function encodeDrawIndexedIndirect(record) {
    const bytes = new Uint8Array(DRAW_INDEXED_INDIRECT_BYTES);
    encodeRecord(INDIRECT_KIND.DRAW_INDEXED, record, bytes, 0);
    return bytes;
  }

  /**
   * Encode a `dispatchWorkgroupsIndirect` record (12 bytes) into a new Uint8Array.
   */
  function encodeDispatchIndirect(record) {
    const bytes = new Uint8Array(DISPATCH_INDIRECT_BYTES);
    encodeRecord(INDIRECT_KIND.DISPATCH, record, bytes, 0);
    return bytes;
  }

  /**
   * Decode a 16-byte drawIndirect record.
   */
  function decodeDrawIndirect(source, byteOffset = 0, out) {
    return decodeRecord(INDIRECT_KIND.DRAW, source, byteOffset, out);
  }

  /**
   * Decode a 20-byte drawIndexedIndirect record.
   */
  function decodeDrawIndexedIndirect(source, byteOffset = 0, out) {
    return decodeRecord(INDIRECT_KIND.DRAW_INDEXED, source, byteOffset, out);
  }

  /**
   * Decode a 12-byte dispatchWorkgroupsIndirect record.
   */
  function decodeDispatchIndirect(source, byteOffset = 0, out) {
    return decodeRecord(INDIRECT_KIND.DISPATCH, source, byteOffset, out);
  }

  /**
   * Encode N records of `kind` at `stride` bytes apart.
   *
   * `firstInstance != 0` requires the `indirect-first-instance` feature. By default this
   * throws IndirectDrawError('FIRST_INSTANCE_UNSUPPORTED') naming the record index; with
   * `patchFirstInstance: true` the field is written as 0 and the index is reported instead.
   *
   * Zero-allocation fast path when `options.out` (destination `Uint8Array`), `options.patchedOut`
   * (reusable `number[]`), and `options.resultOut` (or 4th arg `resultOut`) are provided.
   */
  function encodeBatch(kind, records, options, resultOut) {
    const layout = layoutFor(kind);
    if (!Array.isArray(records)) {
      throw new TypeError('records must be an array');
    }
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const stride = hasOpts && options.stride !== undefined ? options.stride : layout.byteSize;
    if (!isPosSafeIntFast(stride) || stride < layout.byteSize || !isAligned4Fast(stride)) {
      recordBoundsRejection(null);
      throw new RangeError(
        `stride must be a multiple of 4 and >= ${layout.byteSize} for ${kind}, got ${stride}`
      );
    }
    const outOffset = hasOpts && options.outOffset !== undefined ? options.outOffset : 0;
    if (!isNonNegSafeIntFast(outOffset)) {
      recordBoundsRejection(null);
      throw new RangeError(`outOffset must be a non-negative integer, got ${outOffset}`);
    }
    const resTarget =
      resultOut !== undefined && resultOut !== null && typeof resultOut === 'object'
        ? resultOut
        : hasOpts &&
            options.resultOut !== undefined &&
            options.resultOut !== null &&
            typeof options.resultOut === 'object'
          ? options.resultOut
          : null;
    const patched =
      hasOpts && Array.isArray(options.patchedOut)
        ? ((options.patchedOut.length = 0), options.patchedOut)
        : [];

    const batch = resolveBatchCountInto(_tmpBatchCount, records.length, hasOpts ? options : null, null);
    if (batch.count === 0) {
      recordStat('zeroBatchSkips');
      const bytes = hasOpts && options.out !== undefined ? options.out : new Uint8Array(0);
      if (!(bytes instanceof Uint8Array)) {
        throw new TypeError('out must be a Uint8Array');
      }
      if (resTarget !== null) {
        resTarget.bytes = bytes;
        resTarget.stride = stride;
        resTarget.patched = patched;
        return resTarget;
      }
      return { bytes, stride, patched };
    }
    const total = stride * (batch.count - 1) + layout.byteSize;
    const bytes = hasOpts && options.out !== undefined ? options.out : new Uint8Array(total);
    if (!(bytes instanceof Uint8Array)) {
      throw new TypeError('out must be a Uint8Array');
    }
    if (!Number.isSafeInteger(outOffset + total) || outOffset + total > bytes.byteLength) {
      recordBoundsRejection(null);
      throw new RangeError(
        `encodeBatch ${kind}: ${total} bytes at offset ${outOffset} exceed target of ${bytes.byteLength} bytes`
      );
    }

    const allowFirstInstance = hasOpts && Boolean(options.indirectFirstInstance);
    const patchFirstInstance = hasOpts && Boolean(options.patchFirstInstance);

    if (kind === INDIRECT_KIND.DRAW) {
      for (let i = 0, off = outOffset; i < batch.count; i += 1, off += stride) {
        const rec = records[i];
        if (rec === null || typeof rec !== 'object') {
          throw new TypeError(`${kind} record must be an object`);
        }
        const vertexCount = checkField(kind, 'vertexCount', rec.vertexCount, false);
        const instanceCount = checkField(kind, 'instanceCount', rec.instanceCount, false);
        const firstVertex = checkField(
          kind,
          'firstVertex',
          rec.firstVertex === undefined ? 0 : rec.firstVertex,
          false
        );
        let firstInstance = checkField(
          kind,
          'firstInstance',
          rec.firstInstance === undefined ? 0 : rec.firstInstance,
          false
        );
        if (firstInstance !== 0 && !allowFirstInstance) {
          if (!patchFirstInstance) {
            throw new IndirectDrawError(
              'FIRST_INSTANCE_UNSUPPORTED',
              `record ${i}: firstInstance=${firstInstance} requires the ` +
                `'indirect-first-instance' feature`
            );
          }
          firstInstance = 0;
          patched.push(i);
        }
        writeU32BytesLE(bytes, off, vertexCount);
        writeU32BytesLE(bytes, off + 4, instanceCount);
        writeU32BytesLE(bytes, off + 8, firstVertex);
        writeU32BytesLE(bytes, off + 12, firstInstance);
      }
    } else if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      for (let i = 0, off = outOffset; i < batch.count; i += 1, off += stride) {
        const rec = records[i];
        if (rec === null || typeof rec !== 'object') {
          throw new TypeError(`${kind} record must be an object`);
        }
        const indexCount = checkField(kind, 'indexCount', rec.indexCount, false);
        const instanceCount = checkField(kind, 'instanceCount', rec.instanceCount, false);
        const firstIndex = checkField(
          kind,
          'firstIndex',
          rec.firstIndex === undefined ? 0 : rec.firstIndex,
          false
        );
        const baseVertex = checkField(
          kind,
          'baseVertex',
          rec.baseVertex === undefined ? 0 : rec.baseVertex,
          true
        );
        let firstInstance = checkField(
          kind,
          'firstInstance',
          rec.firstInstance === undefined ? 0 : rec.firstInstance,
          false
        );
        if (firstInstance !== 0 && !allowFirstInstance) {
          if (!patchFirstInstance) {
            throw new IndirectDrawError(
              'FIRST_INSTANCE_UNSUPPORTED',
              `record ${i}: firstInstance=${firstInstance} requires the ` +
                `'indirect-first-instance' feature`
            );
          }
          firstInstance = 0;
          patched.push(i);
        }
        writeU32BytesLE(bytes, off, indexCount);
        writeU32BytesLE(bytes, off + 4, instanceCount);
        writeU32BytesLE(bytes, off + 8, firstIndex);
        writeU32BytesLE(bytes, off + 12, baseVertex);
        writeU32BytesLE(bytes, off + 16, firstInstance);
      }
    } else {
      for (let i = 0, off = outOffset; i < batch.count; i += 1, off += stride) {
        const rec = records[i];
        if (rec === null || typeof rec !== 'object') {
          throw new TypeError(`${kind} record must be an object`);
        }
        const x = checkField(kind, 'x', rec.x, false);
        const y = checkField(kind, 'y', rec.y, false);
        const z = checkField(kind, 'z', rec.z, false);
        writeU32BytesLE(bytes, off, x);
        writeU32BytesLE(bytes, off + 4, y);
        writeU32BytesLE(bytes, off + 8, z);
      }
    }

    if (resTarget !== null) {
      resTarget.bytes = bytes;
      resTarget.stride = stride;
      resTarget.patched = patched;
      return resTarget;
    }
    return { bytes, stride, patched };
  }

  /**
   * Resolve effective known buffer byte size without allocating.
   * Returns:
   *  - `>= 0`: known effective byte size
   *  - `-1`: unknown size (neither buffer.size nor explicitBufferSize set)
   *  - `-2`: invalid explicitBufferSize
   *  - `-3`: invalid buffer.size
   */
  function resolveEffectiveBufferSizeFast(buffer, explicitBufferSize) {
    const hasOpt = explicitBufferSize !== undefined && explicitBufferSize !== null;
    if (hasOpt && !isNonNegSafeIntFast(explicitBufferSize)) {
      return -2;
    }
    const bufSize = buffer ? buffer.size : undefined;
    const hasBuf = bufSize !== undefined && bufSize !== null;
    if (hasBuf && !isNonNegSafeIntFast(bufSize)) {
      return -3;
    }
    if (hasOpt && hasBuf) {
      return bufSize < explicitBufferSize ? bufSize : explicitBufferSize;
    }
    if (hasOpt) {
      return explicitBufferSize;
    }
    if (hasBuf) {
      return bufSize;
    }
    return -1;
  }

  function fastCheckIndirectRangeWithSize(buffer, offset, recordSize, effectiveSize) {
    if (!isNonNegSafeIntFast(offset)) {
      return RANGE_INVALID_OFFSET;
    }
    if (!isPosSafeIntFast(recordSize)) {
      return RANGE_INVALID_RECORD_SIZE;
    }
    if (!buffer || typeof buffer !== 'object') {
      return RANGE_NOT_INDIRECT;
    }
    if (buffer.destroyed === true) {
      return RANGE_DESTROYED_BUFFER;
    }
    if ((buffer.usage & BUFFER_USAGE.INDIRECT) === 0) {
      return RANGE_NOT_INDIRECT;
    }
    if (!isAligned4Fast(offset)) {
      return RANGE_MISALIGNED_OFFSET;
    }
    if (effectiveSize === -2) {
      return RANGE_INVALID_OPT_BUFFER_SIZE;
    }
    if (effectiveSize === -3) {
      return RANGE_INVALID_BUFFER_SIZE;
    }
    if (effectiveSize >= 0) {
      const end = offset + recordSize;
      if (end > effectiveSize || (end > 0x7fffffff && !Number.isSafeInteger(end))) {
        return RANGE_OUT_OF_BOUNDS;
      }
    } else if (offset + recordSize > 0x7fffffff && !Number.isSafeInteger(offset + recordSize)) {
      return RANGE_OUT_OF_BOUNDS;
    }
    return RANGE_OK;
  }

  /**
   * Zero-allocation fast-path range validation for WebGPU indirect buffers.
   * Checks offset type/non-negativity, recordSize, INDIRECT usage, destroyed state,
   * 4-byte offset alignment, and buffer bounds whenever size is known.
   *
   * @returns {number} One of RANGE_* codes (`0` = valid).
   */
  function fastCheckIndirectRange(buffer, offset, recordSize, explicitBufferSize) {
    return fastCheckIndirectRangeWithSize(
      buffer,
      offset,
      recordSize,
      resolveEffectiveBufferSizeFast(buffer, explicitBufferSize)
    );
  }

  function throwForRangeCode(code, buffer, offset, recordSize, explicitBufferSize, knownEffectiveSize) {
    if (code === RANGE_INVALID_OFFSET) {
      throw new RangeError(`indirectOffset must be a non-negative integer, got ${offset}`);
    }
    if (code === RANGE_INVALID_RECORD_SIZE) {
      throw new RangeError(`recordSize must be a positive integer, got ${recordSize}`);
    }
    if (code === RANGE_DESTROYED_BUFFER) {
      throw new IndirectDrawError('DESTROYED_BUFFER', 'indirect buffer is destroyed');
    }
    if (code === RANGE_NOT_INDIRECT) {
      throw new IndirectDrawError('NOT_INDIRECT', 'indirect buffer lacks INDIRECT usage');
    }
    if (code === RANGE_MISALIGNED_OFFSET) {
      throw new IndirectDrawError(
        'MISALIGNED_OFFSET',
        `indirectOffset ${offset} is not a multiple of ${INDIRECT_OFFSET_ALIGNMENT}`
      );
    }
    if (code === RANGE_INVALID_OPT_BUFFER_SIZE) {
      throw new IndirectDrawError(
        'OUT_OF_BOUNDS',
        `bufferSize must be a non-negative integer, got ${explicitBufferSize}`
      );
    }
    if (code === RANGE_INVALID_BUFFER_SIZE) {
      throw new IndirectDrawError(
        'OUT_OF_BOUNDS',
        `buffer.size must be a non-negative integer, got ${buffer && buffer.size}`
      );
    }
    const effectiveSize =
      knownEffectiveSize !== undefined
        ? knownEffectiveSize
        : resolveEffectiveBufferSizeFast(buffer, explicitBufferSize);
    throw new IndirectDrawError(
      'OUT_OF_BOUNDS',
      `indirect record at ${offset}+${recordSize} exceeds buffer size ${effectiveSize >= 0 ? effectiveSize : 'MAX_SAFE_INTEGER'}`
    );
  }

  /**
   * Non-throwing, zero-allocation fast-path predicate checking whether an indirect
   * buffer range satisfies WebGPU alignment, usage, liveness, and bounds rules.
   */
  function isValidIndirectRange(buffer, offset, recordSize, options) {
    const explicitSize = options !== undefined && options !== null ? options.bufferSize : undefined;
    return fastCheckIndirectRange(buffer, offset, recordSize, explicitSize) === RANGE_OK;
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

  /**
   * Non-throwing range validation returning structured status without mutating telemetry.
   * Supports an optional pre-allocated `out` scratch object (via `options.out` or 5th arg)
   * to avoid per-draw allocations on hot paths.
   */
  function checkIndirectRange(buffer, offset, recordSize, options, out) {
    const explicitSize = options !== undefined && options !== null ? options.bufferSize : undefined;
    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    const status = fastCheckIndirectRangeWithSize(buffer, offset, recordSize, effectiveSize);
    const outTarget = resolveOutTarget(options, out);
    const ok = status === RANGE_OK;
    const code = RANGE_CODE_TO_REASON[status];
    const bufferSize = effectiveSize >= 0 ? effectiveSize : null;
    if (outTarget !== null) {
      outTarget.ok = ok;
      outTarget.code = code;
      outTarget.offset = offset;
      outTarget.recordSize = recordSize;
      outTarget.bufferSize = bufferSize;
      return outTarget;
    }
    return {
      ok,
      code,
      offset,
      recordSize,
      bufferSize,
    };
  }

  /**
   * Return true when a CPU-side indirect record encodes zero primitives or zero workgroups
   * and can be safely elided without issuing a WebGPU pass call.
   */
  function isZeroCountRecord(kind, record) {
    layoutFor(kind);
    if (!record || typeof record !== 'object') {
      return false;
    }
    if (kind === INDIRECT_KIND.DRAW) {
      return record.vertexCount === 0 || record.instanceCount === 0;
    }
    if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      return record.indexCount === 0 || record.instanceCount === 0;
    }
    return record.x === 0 || record.y === 0 || record.z === 0;
  }

  function prepareShadowSource(source) {
    if (source === undefined || source === null) {
      return null;
    }
    if (ArrayBuffer.isView(source) || isRawArrayBuffer(source)) {
      return source;
    }
    return null;
  }

  /**
   * Zero-allocation zero-count check against a CPU shadow buffer at `byteOffset`.
   * Checks uint32 == 0 directly on Uint8Array / Uint32Array / Int32Array / DataView /
   * ArrayBuffer / any ArrayBufferView without allocating temporary DataView wrappers.
   */
  function isZeroCountShadowAt(kind, source, byteOffset) {
    if (source === null || source === undefined) {
      return false;
    }
    const layout = LAYOUTS[kind];
    if (!layout || !isNonNegSafeIntFast(byteOffset)) {
      return false;
    }
    const recordSize = layout.byteSize;
    if (source instanceof Uint8Array) {
      if (byteOffset + recordSize > source.byteLength) {
        return false;
      }
      if ((source[byteOffset] | source[byteOffset + 1] | source[byteOffset + 2] | source[byteOffset + 3]) === 0) {
        return true;
      }
      if ((source[byteOffset + 4] | source[byteOffset + 5] | source[byteOffset + 6] | source[byteOffset + 7]) === 0) {
        return true;
      }
      if (kind === INDIRECT_KIND.DISPATCH) {
        return (
          (source[byteOffset + 8] | source[byteOffset + 9] | source[byteOffset + 10] | source[byteOffset + 11]) === 0
        );
      }
      return false;
    }
    if (source instanceof Uint32Array || source instanceof Int32Array) {
      if (byteOffset + recordSize > source.byteLength) {
        return false;
      }
      if (isAligned4Fast(byteOffset)) {
        const idx = byteOffset <= 0x7fffffff ? byteOffset >>> 2 : byteOffset / 4;
        if (source[idx] === 0 || source[idx + 1] === 0) {
          return true;
        }
        return kind === INDIRECT_KIND.DISPATCH && source[idx + 2] === 0;
      }
    }
    if (source instanceof DataView) {
      if (byteOffset + recordSize > source.byteLength) {
        return false;
      }
      if (kind === INDIRECT_KIND.DRAW || kind === INDIRECT_KIND.DRAW_INDEXED) {
        return source.getUint32(byteOffset, true) === 0 || source.getUint32(byteOffset + 4, true) === 0;
      }
      return (
        source.getUint32(byteOffset, true) === 0 ||
        source.getUint32(byteOffset + 4, true) === 0 ||
        source.getUint32(byteOffset + 8, true) === 0
      );
    }
    let bytes;
    let absOff;
    if (ArrayBuffer.isView(source)) {
      if (byteOffset + recordSize > source.byteLength) {
        return false;
      }
      bytes = getCachedU8View(source.buffer);
      absOff = source.byteOffset + byteOffset;
    } else if (isRawArrayBuffer(source)) {
      if (byteOffset + recordSize > source.byteLength) {
        return false;
      }
      bytes = getCachedU8View(source);
      absOff = byteOffset;
    } else {
      return false;
    }
    if ((bytes[absOff] | bytes[absOff + 1] | bytes[absOff + 2] | bytes[absOff + 3]) === 0) {
      return true;
    }
    if ((bytes[absOff + 4] | bytes[absOff + 5] | bytes[absOff + 6] | bytes[absOff + 7]) === 0) {
      return true;
    }
    if (kind === INDIRECT_KIND.DISPATCH) {
      return (bytes[absOff + 8] | bytes[absOff + 9] | bytes[absOff + 10] | bytes[absOff + 11]) === 0;
    }
    return false;
  }

  function hasZeroCountOption(kind, options) {
    if (!options || typeof options !== 'object') {
      return false;
    }
    if (options.drawCount === 0) {
      return true;
    }
    const rec = options.record !== undefined ? options.record : options.args;
    if (rec && typeof rec === 'object' && isZeroCountRecord(kind, rec)) {
      return true;
    }
    if (kind === INDIRECT_KIND.DRAW) {
      if (options.vertexCount === 0 || options.instanceCount === 0) {
        return true;
      }
    } else if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      if (options.indexCount === 0 || options.instanceCount === 0) {
        return true;
      }
    } else if (kind === INDIRECT_KIND.DISPATCH) {
      if (options.x === 0 || options.y === 0 || options.z === 0) {
        return true;
      }
    }
    return false;
  }

  function writeValidationResult(
    target,
    ok,
    code,
    kind,
    offset,
    recordSize,
    requiredStrideBytes,
    bufferSize,
    zeroCount
  ) {
    if (target !== null) {
      target.ok = ok;
      target.valid = ok;
      target.code = code;
      target.reason = code;
      target.kind = kind;
      target.offset = offset;
      target.recordSize = recordSize;
      target.requiredStrideBytes = requiredStrideBytes;
      target.bufferSize = bufferSize;
      target.zeroCount = zeroCount;
      return target;
    }
    return {
      ok,
      valid: ok,
      code,
      reason: code,
      kind,
      offset,
      recordSize,
      requiredStrideBytes,
      bufferSize,
      zeroCount,
    };
  }

  /**
   * Non-throwing strict validation for an indirect argument buffer draw/dispatch:
   * checks `offset >= 0`, `offset % 4 === 0`, `INDIRECT` usage, liveness, and
   * `offset + requiredStrideBytes <= bufferSize` (16B drawIndirect, 20B drawIndexedIndirect,
   * 12B dispatchWorkgroupsIndirect), plus zero-count detection. Does not mutate telemetry.
   */
  function validateIndirectBufferArgs(kind, buffer, offset = 0, options, out) {
    const layout = LAYOUTS[kind];
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const outTarget = resolveOutTarget(options, out);
    const explicitSize = hasOpts ? options.bufferSize : undefined;
    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    const knownBufferSize = effectiveSize >= 0 ? effectiveSize : null;

    if (!layout) {
      return writeValidationResult(
        outTarget,
        false,
        'UNKNOWN_KIND',
        kind,
        offset,
        0,
        0,
        knownBufferSize,
        false
      );
    }

    const recordSize = layout.byteSize;
    const requiredStrideBytes =
      hasOpts && options.requiredStrideBytes !== undefined
        ? options.requiredStrideBytes
        : hasOpts && options.stride !== undefined
          ? options.stride
          : recordSize;

    if (
      !isPosSafeIntFast(requiredStrideBytes) ||
      requiredStrideBytes < recordSize ||
      !isAligned4Fast(requiredStrideBytes)
    ) {
      return writeValidationResult(
        outTarget,
        false,
        'INVALID_STRIDE',
        kind,
        offset,
        recordSize,
        isPosSafeIntFast(requiredStrideBytes) ? requiredStrideBytes : 0,
        knownBufferSize,
        false
      );
    }

    if (hasOpts && options.count === 0) {
      if (!isNonNegSafeIntFast(offset)) {
        return writeValidationResult(
          outTarget,
          false,
          'INVALID_OFFSET',
          kind,
          offset,
          recordSize,
          requiredStrideBytes,
          knownBufferSize,
          true
        );
      }
      if (!isAligned4Fast(offset)) {
        return writeValidationResult(
          outTarget,
          false,
          'MISALIGNED_OFFSET',
          kind,
          offset,
          recordSize,
          requiredStrideBytes,
          knownBufferSize,
          true
        );
      }
      return writeValidationResult(
        outTarget,
        true,
        'ZERO_COUNT',
        kind,
        offset,
        recordSize,
        requiredStrideBytes,
        knownBufferSize,
        true
      );
    }

    const status = fastCheckIndirectRangeWithSize(buffer, offset, requiredStrideBytes, effectiveSize);
    if (status !== RANGE_OK) {
      return writeValidationResult(
        outTarget,
        false,
        RANGE_CODE_TO_REASON[status],
        kind,
        offset,
        recordSize,
        requiredStrideBytes,
        knownBufferSize,
        false
      );
    }

    const zeroCount =
      hasOpts &&
      options.elideZeroCount !== false &&
      (hasZeroCountOption(kind, options) || isZeroCountShadowAt(kind, options.shadowData, offset));

    return writeValidationResult(
      outTarget,
      true,
      zeroCount ? 'ZERO_COUNT' : null,
      kind,
      offset,
      recordSize,
      requiredStrideBytes,
      knownBufferSize,
      zeroCount
    );
  }

  /**
   * Hot-path zero-allocation indirect draw/indexed-draw argument validator.
   * Accepts either `(kind, buffer, offset, options, out)` or `(buffer, offset, optionsOrIndexed, out)`.
   */
  function validateIndirectDrawArgs(kindOrBuffer, bufferOrOffset, offsetOrOptions, optionsOrOut, outArg) {
    if (typeof kindOrBuffer === 'string') {
      return validateIndirectBufferArgs(
        kindOrBuffer,
        bufferOrOffset,
        offsetOrOptions === undefined ? 0 : offsetOrOptions,
        optionsOrOut,
        outArg
      );
    }
    const buffer = kindOrBuffer;
    const offset = bufferOrOffset === undefined ? 0 : bufferOrOffset;
    if (typeof offsetOrOptions === 'boolean') {
      return validateIndirectBufferArgs(
        offsetOrOptions ? INDIRECT_KIND.DRAW_INDEXED : INDIRECT_KIND.DRAW,
        buffer,
        offset,
        undefined,
        optionsOrOut
      );
    }
    const options = offsetOrOptions;
    const kind =
      options !== undefined && options !== null && typeof options === 'object'
        ? options.kind !== undefined
          ? options.kind
          : options.indexed
            ? INDIRECT_KIND.DRAW_INDEXED
            : INDIRECT_KIND.DRAW
        : INDIRECT_KIND.DRAW;
    return validateIndirectBufferArgs(kind, buffer, offset, options, optionsOrOut);
  }

  function maxRecordsFittingBuffer(bufferSize, firstOffset, stride, recordSize) {
    if (firstOffset < 0 || firstOffset >= bufferSize) {
      return 0;
    }
    const remaining = bufferSize - firstOffset;
    if (remaining < recordSize) {
      return 0;
    }
    return 1 + Math.floor((remaining - recordSize) / stride);
  }

  function resolveBatchCountInto(out, requestedCount, options, statsTarget) {
    if (!isNonNegSafeIntFast(requestedCount)) {
      recordBoundsRejection(statsTarget);
      throw new RangeError(`count must be a non-negative integer, got ${requestedCount}`);
    }
    const maxIndirectBatchCount =
      options && options.maxIndirectBatchCount !== undefined
        ? options.maxIndirectBatchCount
        : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
    assertPositiveInteger(maxIndirectBatchCount, 'maxIndirectBatchCount');
    if (requestedCount === 0) {
      out.count = 0;
      out.requestedCount = 0;
      out.clamped = false;
      out.maxIndirectBatchCount = maxIndirectBatchCount;
      return out;
    }
    if (requestedCount > maxIndirectBatchCount) {
      if (options && options.clampBatch) {
        recordBatchClamped(statsTarget);
        out.count = maxIndirectBatchCount;
        out.requestedCount = requestedCount;
        out.clamped = true;
        out.maxIndirectBatchCount = maxIndirectBatchCount;
        return out;
      }
      recordBatchLimitRejected(statsTarget);
      throw new IndirectDrawError(
        'BATCH_LIMIT_EXCEEDED',
        `indirect batch count ${requestedCount} exceeds maxIndirectBatchCount ${maxIndirectBatchCount}`
      );
    }
    out.count = requestedCount;
    out.requestedCount = requestedCount;
    out.clamped = false;
    out.maxIndirectBatchCount = maxIndirectBatchCount;
    return out;
  }

  function resolveBatchCount(requestedCount, options, statsTarget) {
    return resolveBatchCountInto(
      { count: 0, requestedCount: 0, clamped: false, maxIndirectBatchCount: DEFAULT_MAX_INDIRECT_BATCH_COUNT },
      requestedCount,
      options,
      statsTarget
    );
  }

  /**
   * Validate an indirect buffer range as WebGPU does for draw/dispatch indirect calls:
   * INDIRECT usage, non-destroyed, offset multiple of 4, and offset + recordSize <= bufferSize
   * whenever `buffer.size` or `options.bufferSize` is known.
   */
  function validateIndirectRange(buffer, offset, recordSize, options) {
    const explicitSize = options !== undefined && options !== null ? options.bufferSize : undefined;
    const status = fastCheckIndirectRange(buffer, offset, recordSize, explicitSize);
    if (status === RANGE_OK) {
      return;
    }
    const statsTarget = options !== undefined && options !== null ? options._statsTarget || null : null;
    recordRangeRejection(status, statsTarget, 1);
    throwForRangeCode(status, buffer, offset, recordSize, explicitSize);
  }

  function writeStepPlanResult(
    target,
    valid,
    reason,
    requestedCount,
    effectiveCount,
    clamped,
    clampedReason,
    recordSize,
    stride,
    firstOffset,
    lastOffset,
    requiredBytes,
    bufferSize
  ) {
    if (target !== null) {
      target.valid = valid;
      target.reason = reason;
      target.requestedCount = requestedCount;
      target.effectiveCount = effectiveCount;
      target.clamped = clamped;
      target.clampedReason = clampedReason;
      target.recordSize = recordSize;
      target.stride = stride;
      target.firstOffset = firstOffset;
      target.lastOffset = lastOffset;
      target.requiredBytes = requiredBytes;
      target.bufferSize = bufferSize;
      return target;
    }
    return {
      valid,
      reason,
      requestedCount,
      effectiveCount,
      clamped,
      clampedReason,
      recordSize,
      stride,
      firstOffset,
      lastOffset,
      requiredBytes,
      bufferSize,
    };
  }

  function computeIndirectBatchStepPlanInto(
    target,
    buffer,
    recordSize,
    requestedCount,
    firstSlot,
    baseOffset,
    stride,
    explicitSize,
    maxBatch,
    clampBatch,
    clampToBuffer
  ) {
    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    const knownBufferSize = effectiveSize >= 0 ? effectiveSize : null;
    const safeReq = isNonNegSafeIntFast(requestedCount) ? requestedCount : 0;
    const safeRec = isPosSafeIntFast(recordSize) ? recordSize : 0;
    const safeStride = isPosSafeIntFast(stride) ? stride : 0;
    const safeBase = isNonNegSafeIntFast(baseOffset) ? baseOffset : 0;

    if (!isPosSafeIntFast(recordSize)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_RECORD_SIZE',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isNonNegSafeIntFast(firstSlot)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_OFFSET',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isNonNegSafeIntFast(baseOffset)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_OFFSET',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isPosSafeIntFast(stride) || stride < recordSize || !isAligned4Fast(stride)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_STRIDE',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isPosSafeIntFast(maxBatch)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_BATCH_LIMIT',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isNonNegSafeIntFast(requestedCount)) {
      return writeStepPlanResult(
        target,
        false,
        'INVALID_COUNT',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!buffer || typeof buffer !== 'object') {
      return writeStepPlanResult(
        target,
        false,
        'NOT_INDIRECT',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (buffer.destroyed === true) {
      return writeStepPlanResult(
        target,
        false,
        'DESTROYED_BUFFER',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if ((buffer.usage & BUFFER_USAGE.INDIRECT) === 0) {
      return writeStepPlanResult(
        target,
        false,
        'NOT_INDIRECT',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (effectiveSize === -2 || effectiveSize === -3) {
      return writeStepPlanResult(
        target,
        false,
        'OUT_OF_BOUNDS',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }

    const firstOffset = baseOffset + firstSlot * stride;
    if (!isNonNegSafeIntFast(firstOffset)) {
      return writeStepPlanResult(
        target,
        false,
        'OUT_OF_BOUNDS',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }
    if (!isAligned4Fast(firstOffset)) {
      return writeStepPlanResult(
        target,
        false,
        'MISALIGNED_OFFSET',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }

    if (requestedCount === 0) {
      return writeStepPlanResult(
        target,
        true,
        null,
        0,
        0,
        false,
        null,
        recordSize,
        stride,
        firstOffset,
        firstOffset,
        0,
        knownBufferSize
      );
    }

    let effectiveCount = requestedCount;
    let clampedByBatch = false;
    let clampedByBuffer = false;

    if (effectiveCount > maxBatch) {
      if (!clampBatch) {
        return writeStepPlanResult(
          target,
          false,
          'BATCH_LIMIT_EXCEEDED',
          safeReq,
          0,
          false,
          null,
          safeRec,
          safeStride,
          safeBase,
          0,
          0,
          knownBufferSize
        );
      }
      effectiveCount = maxBatch;
      clampedByBatch = true;
    }

    if (effectiveSize >= 0) {
      const maxFit = maxRecordsFittingBuffer(effectiveSize, firstOffset, stride, recordSize);
      if (effectiveCount > maxFit) {
        if (!clampToBuffer || maxFit === 0) {
          return writeStepPlanResult(
            target,
            false,
            'OUT_OF_BOUNDS',
            safeReq,
            0,
            false,
            null,
            safeRec,
            safeStride,
            safeBase,
            0,
            0,
            knownBufferSize
          );
        }
        effectiveCount = maxFit;
        clampedByBuffer = true;
      }
    }

    const requiredBytes = stride * (effectiveCount - 1) + recordSize;
    const endByte = firstOffset + requiredBytes;
    if (!Number.isSafeInteger(endByte) || (effectiveSize >= 0 && endByte > effectiveSize)) {
      return writeStepPlanResult(
        target,
        false,
        'OUT_OF_BOUNDS',
        safeReq,
        0,
        false,
        null,
        safeRec,
        safeStride,
        safeBase,
        0,
        0,
        knownBufferSize
      );
    }

    const clamped = clampedByBatch || clampedByBuffer;
    const clampedReason =
      clampedByBatch && clampedByBuffer
        ? 'CLAMPED_TO_BATCH_LIMIT_AND_BUFFER'
        : clampedByBatch
          ? 'CLAMPED_TO_BATCH_LIMIT'
          : clampedByBuffer
            ? 'CLAMPED_TO_BUFFER'
            : null;

    return writeStepPlanResult(
      target,
      true,
      clampedReason,
      requestedCount,
      effectiveCount,
      clamped,
      clampedReason,
      recordSize,
      stride,
      firstOffset,
      firstOffset + (effectiveCount - 1) * stride,
      requiredBytes,
      knownBufferSize
    );
  }

  /**
   * Compute a non-throwing, validated/clamped stepping plan for a D3D12 `ExecuteIndirect`
   * style indirect draw/dispatch batch (`count >= 1`, arbitrary 4-byte-aligned `stride >= recordSize`).
   * Does not issue GPU commands or mutate telemetry.
   */
  function computeIndirectBatchStepPlan(buffer, options, out) {
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const outTarget = resolveOutTarget(options, out);
    let recordSize;
    if (hasOpts && options.recordSize !== undefined) {
      recordSize = options.recordSize;
    } else if (hasOpts && options.kind !== undefined) {
      const layout = LAYOUTS[options.kind];
      recordSize = layout ? layout.byteSize : -1;
    } else {
      recordSize = hasOpts && options.indexed ? DRAW_INDEXED_INDIRECT_BYTES : DRAW_INDIRECT_BYTES;
    }

    const requestedCount = hasOpts
      ? options.count !== undefined
        ? options.count
        : options.maxCommandCount !== undefined
          ? options.maxCommandCount
          : 1
      : 1;
    const firstSlot = hasOpts && options.firstSlot !== undefined ? options.firstSlot : 0;
    const baseOffset = hasOpts && options.baseOffset !== undefined ? options.baseOffset : 0;
    const stride = hasOpts && options.stride !== undefined ? options.stride : recordSize;
    const clampBatch = !hasOpts || options.clampBatch !== false;
    const clampToBuffer = !hasOpts || options.clampToBuffer !== false;
    const maxBatch =
      hasOpts && options.maxIndirectBatchCount !== undefined
        ? options.maxIndirectBatchCount
        : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
    const explicitSize = hasOpts ? options.bufferSize : undefined;

    return computeIndirectBatchStepPlanInto(
      outTarget,
      buffer,
      recordSize,
      requestedCount,
      firstSlot,
      baseOffset,
      stride,
      explicitSize,
      maxBatch,
      clampBatch,
      clampToBuffer
    );
  }

  function validateIndirectBatch(buffer, options, out) {
    if (!options || typeof options !== 'object') {
      throw new TypeError('options must be an object');
    }
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = options._statsTarget || null;
    const recordSize =
      options.recordSize !== undefined
        ? options.recordSize
        : options.kind !== undefined
          ? recordByteSize(options.kind)
          : options.indexed
            ? DRAW_INDEXED_INDIRECT_BYTES
            : DRAW_INDIRECT_BYTES;
    if (!isPosSafeIntFast(recordSize)) {
      recordBoundsRejection(statsTarget);
      throw new RangeError(`recordSize must be a positive integer, got ${recordSize}`);
    }
    const stride = options.stride === undefined ? recordSize : options.stride;
    const firstSlot = options.firstSlot || 0;
    const baseOffset = options.baseOffset || 0;
    if (!isNonNegSafeIntFast(firstSlot)) {
      recordBoundsRejection(statsTarget);
      throw new RangeError(`firstSlot must be a non-negative integer, got ${firstSlot}`);
    }
    if (!isNonNegSafeIntFast(baseOffset)) {
      recordBoundsRejection(statsTarget);
      throw new RangeError(`baseOffset must be a non-negative integer, got ${baseOffset}`);
    }
    if (!isPosSafeIntFast(stride) || stride < recordSize || !isAligned4Fast(stride)) {
      recordBoundsRejection(statsTarget);
      throw new RangeError(`stride must be a multiple of 4 and >= ${recordSize}, got ${stride}`);
    }
    const batch = resolveBatchCountInto(_tmpBatchCount, options.count, options, statsTarget);
    const firstOffset = baseOffset + firstSlot * stride;
    if (batch.count === 0) {
      if (outTarget !== null) {
        outTarget.count = 0;
        outTarget.requestedCount = batch.requestedCount;
        outTarget.clamped = false;
        outTarget.recordSize = recordSize;
        outTarget.stride = stride;
        outTarget.firstOffset = firstOffset;
        outTarget.requiredBytes = 0;
        return outTarget;
      }
      return {
        count: 0,
        requestedCount: batch.requestedCount,
        clamped: false,
        recordSize,
        stride,
        firstOffset,
        requiredBytes: 0,
      };
    }
    const requiredBytes = stride * (batch.count - 1) + recordSize;
    const status = fastCheckIndirectRange(buffer, firstOffset, requiredBytes, options.bufferSize);
    if (status !== RANGE_OK) {
      recordRangeRejection(status, statsTarget, 1);
      throwForRangeCode(status, buffer, firstOffset, requiredBytes, options.bufferSize);
    }
    if (outTarget !== null) {
      outTarget.count = batch.count;
      outTarget.requestedCount = batch.requestedCount;
      outTarget.clamped = batch.clamped;
      outTarget.recordSize = recordSize;
      outTarget.stride = stride;
      outTarget.firstOffset = firstOffset;
      outTarget.requiredBytes = requiredBytes;
      return outTarget;
    }
    return {
      count: batch.count,
      requestedCount: batch.requestedCount,
      clamped: batch.clamped,
      recordSize,
      stride,
      firstOffset,
      requiredBytes,
    };
  }

  /**
   * Validate dispatch counts against `maxComputeWorkgroupsPerDimension`.
   */
  function validateDispatchCounts(counts, limit = DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION, out) {
    assertPositiveInteger(limit, 'maxComputeWorkgroupsPerDimension');
    if (!counts || typeof counts !== 'object') {
      throw new TypeError('dispatch counts must be an object');
    }
    const x = checkField('dispatch', 'x', counts.x, false);
    if (x > limit) {
      throw new IndirectDrawError(
        'DISPATCH_LIMIT',
        `dispatch x=${x} exceeds maxComputeWorkgroupsPerDimension ${limit}`
      );
    }
    const y = checkField('dispatch', 'y', counts.y === undefined ? 1 : counts.y, false);
    if (y > limit) {
      throw new IndirectDrawError(
        'DISPATCH_LIMIT',
        `dispatch y=${y} exceeds maxComputeWorkgroupsPerDimension ${limit}`
      );
    }
    const z = checkField('dispatch', 'z', counts.z === undefined ? 1 : counts.z, false);
    if (z > limit) {
      throw new IndirectDrawError(
        'DISPATCH_LIMIT',
        `dispatch z=${z} exceeds maxComputeWorkgroupsPerDimension ${limit}`
      );
    }
    if (out !== undefined && out !== null && typeof out === 'object') {
      out.x = x;
      out.y = y;
      out.z = z;
      return out;
    }
    return { x, y, z };
  }

  /**
   * Plan the dispatches needed to cover `itemCount` items with `workgroupSize` items per
   * workgroup. Pass an optional preallocated `out` array to avoid per-call allocations.
   */
  function planDispatches(
    itemCount,
    workgroupSize,
    limit = DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    out
  ) {
    assertNonNegativeInteger(itemCount, 'itemCount');
    assertPositiveInteger(workgroupSize, 'workgroupSize');
    assertPositiveInteger(limit, 'maxComputeWorkgroupsPerDimension');
    const total = Math.ceil(itemCount / workgroupSize);
    const reuse = Array.isArray(out);
    const plan = reuse ? out : [];
    let count = 0;
    for (let first = 0; first < total; first += limit) {
      const x = limit < total - first ? limit : total - first;
      const firstItem = first * workgroupSize;
      if (reuse && count < plan.length && plan[count] && typeof plan[count] === 'object') {
        const entry = plan[count];
        entry.x = x;
        entry.y = 1;
        entry.z = 1;
        entry.firstWorkgroup = first;
        entry.firstItem = firstItem;
      } else {
        plan[count] = {
          x,
          y: 1,
          z: 1,
          firstWorkgroup: first,
          firstItem,
        };
      }
      count += 1;
    }
    if (reuse) {
      plan.length = count;
    }
    return plan;
  }

  /**
   * Encode planned dispatches onto a compute pass encoder via `dispatchWorkgroups`.
   */
  function encodeDispatches(pass, plan, beforeEach) {
    const len = plan.length;
    for (let i = 0; i < len; i += 1) {
      const dispatch = plan[i];
      if (beforeEach) {
        beforeEach(dispatch, i);
      }
      pass.dispatchWorkgroups(dispatch.x, dispatch.y, dispatch.z);
    }
    return len;
  }

  /**
   * Encode a validated 12-byte `dispatchWorkgroupsIndirect` record for `itemCount` items.
   */
  function encodeDispatchForItems(
    itemCount,
    workgroupSize,
    limit = DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    out,
    outOffset = 0
  ) {
    assertNonNegativeInteger(itemCount, 'itemCount');
    assertPositiveInteger(workgroupSize, 'workgroupSize');
    assertPositiveInteger(limit, 'maxComputeWorkgroupsPerDimension');
    const x = checkField('dispatch', 'x', Math.ceil(itemCount / workgroupSize), false);
    if (x > limit) {
      throw new IndirectDrawError(
        'DISPATCH_LIMIT',
        `dispatch x=${x} exceeds maxComputeWorkgroupsPerDimension ${limit}`
      );
    }
    const target = out !== undefined && out !== null ? out : new Uint8Array(DISPATCH_INDIRECT_BYTES);
    writeDispatchFieldsToTarget(target, outOffset, x, 1, 1);
    return target;
  }

  const exportedApi = Object.freeze({
    U32_MAX,
    I32_MIN,
    I32_MAX,
    INDIRECT_OFFSET_ALIGNMENT,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    DEFAULT_MAX_INDIRECT_BATCH_COUNT,
    IS_LITTLE_ENDIAN,
    DRAW_INDIRECT_BYTES,
    DRAW_INDEXED_INDIRECT_BYTES,
    DISPATCH_INDIRECT_BYTES,
    BUFFER_USAGE,
    INDIRECT_KIND,
    DRAW_INDIRECT_LAYOUT,
    DRAW_INDEXED_INDIRECT_LAYOUT,
    DISPATCH_INDIRECT_LAYOUT,
    LAYOUTS,
    WGSL_STRUCTS,
    RANGE_OK,
    RANGE_INVALID_OFFSET,
    RANGE_INVALID_RECORD_SIZE,
    RANGE_NOT_INDIRECT,
    RANGE_DESTROYED_BUFFER,
    RANGE_MISALIGNED_OFFSET,
    RANGE_INVALID_OPT_BUFFER_SIZE,
    RANGE_INVALID_BUFFER_SIZE,
    RANGE_OUT_OF_BOUNDS,
    RANGE_CODE_TO_REASON,
    IndirectDrawError,
    assertNonNegativeInteger,
    assertPositiveInteger,
    isNonNegSafeIntFast,
    isPosSafeIntFast,
    isAligned4Fast,
    layoutFor,
    recordByteSize,
    wgslStructSource,
    wgslArrayStride,
    checkField,
    normalizeRecord,
    writeU32BytesLE,
    readU32BytesLE,
    readI32BytesLE,
    encodeRecord,
    decodeRecord,
    encodeDrawIndirect,
    encodeDrawIndexedIndirect,
    encodeDispatchIndirect,
    encodeDrawIndirectInto,
    encodeDrawIndexedIndirectInto,
    encodeDispatchIndirectInto,
    decodeDrawIndirect,
    decodeDrawIndexedIndirect,
    decodeDispatchIndirect,
    encodeBatch,
    resolveEffectiveBufferSizeFast,
    fastCheckIndirectRangeWithSize,
    fastCheckIndirectRange,
    throwForRangeCode,
    isValidIndirectRange,
    resolveOutTarget,
    checkIndirectRange,
    isZeroCountRecord,
    prepareShadowSource,
    isZeroCountShadowAt,
    hasZeroCountOption,
    validateIndirectBufferArgs,
    validateIndirectDrawArgs,
    maxRecordsFittingBuffer,
    resolveBatchCountInto,
    resolveBatchCount,
    validateIndirectRange,
    computeIndirectBatchStepPlanInto,
    computeIndirectBatchStepPlan,
    validateIndirectBatch,
    validateDispatchCounts,
    planDispatches,
    encodeDispatches,
    encodeDispatchForItems,
    createEmptyStats,
    recordStat,
    recordMaxStat,
    recordEncodedKind,
    recordBoundsRejection,
    isOutOfBoundsRangeStatus,
    recordRangeRejection,
    recordBatchClamped,
    recordBatchLimitRejected,
    getStats,
    resetStats,
    _telemetry,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IndirectCommandCodec = exportedApi;
    if (
      globalThis.PlayGta6IndirectClampShaders &&
      typeof globalThis.PlayGta6IndirectClampShaders._attachTelemetry === 'function'
    ) {
      globalThis.PlayGta6IndirectClampShaders._attachTelemetry(_telemetry);
    }
  } else if (root) {
    root.PlayGta6IndirectCommandCodec = exportedApi;
    if (
      root.PlayGta6IndirectClampShaders &&
      typeof root.PlayGta6IndirectClampShaders._attachTelemetry === 'function'
    ) {
      root.PlayGta6IndirectClampShaders._attachTelemetry(_telemetry);
    }
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
