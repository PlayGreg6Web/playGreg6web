'use strict';

// WebGPU indirect draw / dispatch argument helper for compute-driven meshlet culling.
// Zero external dependencies; UMD export for Web Workers (globalThis.PlayGta6IndirectDraw)
// and Node.js (module.exports). Pairs with the mesh-compute WGSL lowering (S5): a culling
// compute pass overwrites `instanceCount` (0 = culled) of per-draw records in place, and
// the render pass then consumes them through drawIndirect / drawIndexedIndirect.
//
// Command-signature layouts, record/batch codec, validation, and buffer planning live in
// web/workers/indirect_command_codec.js (`PlayGta6IndirectCommandCodec`). Cross-GPU WGSL
// indirect-argument clamp compute shaders, layout builders, parameter packing, and
// GpuIndirectClampPass live in web/workers/indirect_clamp_shaders.js
// (`PlayGta6IndirectClampShaders`).

(function (root) {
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
        // Optional sibling module unavailable in isolated environments.
      }
    }
    return null;
  }

  function bindExtractedFn(mod, globalKey, fnName) {
    if (mod && typeof mod[fnName] === 'function') {
      return mod[fnName];
    }
    return function deferredExtractedHelper() {
      const live =
        (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
        (root && root[globalKey]) ||
        null;
      if (live && typeof live[fnName] === 'function') {
        return live[fnName].apply(live, arguments);
      }
      throw new Error(`${globalKey}.${fnName} is unavailable; load sibling worker helper scripts`);
    };
  }

  function bindExtractedClass(mod, globalKey, className) {
    if (mod && typeof mod[className] === 'function') {
      return mod[className];
    }
    return class DeferredExtractedClass {
      constructor() {
        const live =
          (typeof globalThis !== 'undefined' && globalThis[globalKey]) ||
          (root && root[globalKey]) ||
          null;
        if (live && typeof live[className] === 'function') {
          return Reflect.construct(live[className], arguments, new.target === DeferredExtractedClass ? live[className] : new.target);
        }
        throw new Error(`${globalKey}.${className} is unavailable; load sibling worker helper scripts`);
      }
    };
  }

  const commandCodec = resolveSiblingModule('PlayGta6IndirectCommandCodec', './indirect_command_codec.js');
  const clampShaders = resolveSiblingModule('PlayGta6IndirectClampShaders', './indirect_clamp_shaders.js');

  if (
    commandCodec &&
    commandCodec._telemetry &&
    clampShaders &&
    typeof clampShaders._attachTelemetry === 'function'
  ) {
    clampShaders._attachTelemetry(commandCodec._telemetry);
  }

  const U32_MAX = commandCodec ? commandCodec.U32_MAX : 0xffffffff;
  const IS_LITTLE_ENDIAN = commandCodec
    ? Boolean(commandCodec.IS_LITTLE_ENDIAN)
    : new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  const INDIRECT_OFFSET_ALIGNMENT = commandCodec ? commandCodec.INDIRECT_OFFSET_ALIGNMENT : 4;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = commandCodec
    ? commandCodec.DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION
    : 65535;
  const DEFAULT_MAX_INDIRECT_BATCH_COUNT = commandCodec
    ? commandCodec.DEFAULT_MAX_INDIRECT_BATCH_COUNT
    : 4096;
  const DEFAULT_CLAMP_WORKGROUP_SIZE = clampShaders ? clampShaders.DEFAULT_CLAMP_WORKGROUP_SIZE : 64;
  const CLAMP_PARAMS_UNIFORM_BYTES = clampShaders ? clampShaders.CLAMP_PARAMS_UNIFORM_BYTES : 48;
  const CLAMP_PARAMS_SLOT_STRIDE = clampShaders ? clampShaders.CLAMP_PARAMS_SLOT_STRIDE : 256;
  const DISPATCH_MESH_CLAMP_OUTPUT_BYTES = clampShaders
    ? clampShaders.DISPATCH_MESH_CLAMP_OUTPUT_BYTES
    : 28;
  const MAX_DIRTY_RANGE_POOL_SIZE = 64;
  const MAX_DIRTY_RANGES = 256;
  const DEFAULT_MAX_INDIRECT_ARGS_CAPACITY = 1048576;

  const BUFFER_USAGE = commandCodec
    ? commandCodec.BUFFER_USAGE
    : Object.freeze({
        COPY_SRC: 0x0004,
        COPY_DST: 0x0008,
        UNIFORM: 0x0040,
        STORAGE: 0x0080,
        INDIRECT: 0x0100,
      });

  const INDIRECT_KIND = commandCodec
    ? commandCodec.INDIRECT_KIND
    : Object.freeze({
        DRAW: 'draw',
        DRAW_INDEXED: 'drawIndexed',
        DISPATCH: 'dispatch',
      });

  const INDIRECT_CLAMP_KIND = clampShaders
    ? clampShaders.INDIRECT_CLAMP_KIND
    : Object.freeze({
        DRAW: 'draw',
        DRAW_INDEXED: 'drawIndexed',
        DISPATCH: 'dispatch',
        DISPATCH_MESH: 'dispatchMesh',
      });

  const DRAW_INDIRECT_LAYOUT = commandCodec ? commandCodec.DRAW_INDIRECT_LAYOUT : Object.freeze({ byteSize: 16, fields: Object.freeze({}) });
  const DRAW_INDEXED_INDIRECT_LAYOUT = commandCodec
    ? commandCodec.DRAW_INDEXED_INDIRECT_LAYOUT
    : Object.freeze({ byteSize: 20, fields: Object.freeze({}) });
  const DISPATCH_INDIRECT_LAYOUT = commandCodec
    ? commandCodec.DISPATCH_INDIRECT_LAYOUT
    : Object.freeze({ byteSize: 12, fields: Object.freeze({}) });
  const LAYOUTS = commandCodec
    ? commandCodec.LAYOUTS
    : Object.freeze({
        [INDIRECT_KIND.DRAW]: DRAW_INDIRECT_LAYOUT,
        [INDIRECT_KIND.DRAW_INDEXED]: DRAW_INDEXED_INDIRECT_LAYOUT,
        [INDIRECT_KIND.DISPATCH]: DISPATCH_INDIRECT_LAYOUT,
      });

  const DRAW_INDIRECT_BYTES = commandCodec ? commandCodec.DRAW_INDIRECT_BYTES : 16;
  const DRAW_INDEXED_INDIRECT_BYTES = commandCodec ? commandCodec.DRAW_INDEXED_INDIRECT_BYTES : 20;
  const DISPATCH_INDIRECT_BYTES = commandCodec ? commandCodec.DISPATCH_INDIRECT_BYTES : 12;

  const RANGE_OK = commandCodec ? commandCodec.RANGE_OK : 0;
  const RANGE_INVALID_OFFSET = commandCodec ? commandCodec.RANGE_INVALID_OFFSET : 1;
  const RANGE_NOT_INDIRECT = commandCodec ? commandCodec.RANGE_NOT_INDIRECT : 3;
  const RANGE_DESTROYED_BUFFER = commandCodec ? commandCodec.RANGE_DESTROYED_BUFFER : 4;
  const RANGE_MISALIGNED_OFFSET = commandCodec ? commandCodec.RANGE_MISALIGNED_OFFSET : 5;
  const RANGE_INVALID_OPT_BUFFER_SIZE = commandCodec ? commandCodec.RANGE_INVALID_OPT_BUFFER_SIZE : 6;
  const RANGE_INVALID_BUFFER_SIZE = commandCodec ? commandCodec.RANGE_INVALID_BUFFER_SIZE : 7;
  const RANGE_OUT_OF_BOUNDS = commandCodec ? commandCodec.RANGE_OUT_OF_BOUNDS : 8;
  const RANGE_CODE_TO_REASON = commandCodec
    ? commandCodec.RANGE_CODE_TO_REASON
    : Object.freeze([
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

  const IndirectDrawError = bindExtractedClass(commandCodec, 'PlayGta6IndirectCommandCodec', 'IndirectDrawError');
  const assertNonNegativeInteger = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'assertNonNegativeInteger');
  const assertPositiveInteger = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'assertPositiveInteger');
  const isNonNegSafeIntFast = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isNonNegSafeIntFast');
  const isPosSafeIntFast = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isPosSafeIntFast');
  const isAligned4Fast = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isAligned4Fast');
  const layoutFor = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'layoutFor');
  const recordByteSize = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordByteSize');
  const wgslStructSource = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'wgslStructSource');
  const wgslArrayStride = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'wgslArrayStride');
  const checkField = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'checkField');
  const normalizeRecord = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'normalizeRecord');
  const writeU32BytesLE = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'writeU32BytesLE');
  const encodeRecord = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeRecord');
  const decodeRecord = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'decodeRecord');
  const encodeDrawIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDrawIndirect');
  const encodeDrawIndexedIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDrawIndexedIndirect');
  const encodeDispatchIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDispatchIndirect');
  const encodeDrawIndirectInto = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDrawIndirectInto');
  const encodeDrawIndexedIndirectInto = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDrawIndexedIndirectInto');
  const encodeDispatchIndirectInto = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDispatchIndirectInto');
  const decodeDrawIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'decodeDrawIndirect');
  const decodeDrawIndexedIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'decodeDrawIndexedIndirect');
  const decodeDispatchIndirect = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'decodeDispatchIndirect');
  const encodeBatch = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeBatch');
  const resolveEffectiveBufferSizeFast = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'resolveEffectiveBufferSizeFast');
  const fastCheckIndirectRangeWithSize = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'fastCheckIndirectRangeWithSize');
  const fastCheckIndirectRange = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'fastCheckIndirectRange');
  const throwForRangeCode = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'throwForRangeCode');
  const isValidIndirectRange = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isValidIndirectRange');
  const resolveOutTarget = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'resolveOutTarget');
  const checkIndirectRange = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'checkIndirectRange');
  const isZeroCountRecord = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isZeroCountRecord');
  const prepareShadowSource = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'prepareShadowSource');
  const isZeroCountShadowAt = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'isZeroCountShadowAt');
  const hasZeroCountOption = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'hasZeroCountOption');
  const validateIndirectBufferArgs = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'validateIndirectBufferArgs');
  const validateIndirectDrawArgs = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'validateIndirectDrawArgs');
  const maxRecordsFittingBuffer = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'maxRecordsFittingBuffer');
  const resolveBatchCountInto = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'resolveBatchCountInto');
  const validateIndirectRange = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'validateIndirectRange');
  const computeIndirectBatchStepPlanInto = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'computeIndirectBatchStepPlanInto');
  const computeIndirectBatchStepPlan = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'computeIndirectBatchStepPlan');
  const validateIndirectBatch = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'validateIndirectBatch');
  const validateDispatchCounts = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'validateDispatchCounts');
  const planDispatches = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'planDispatches');
  const encodeDispatches = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDispatches');
  const encodeDispatchForItems = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'encodeDispatchForItems');

  const createEmptyStats = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'createEmptyStats');
  const recordStat = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordStat');
  const recordMaxStat = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordMaxStat');
  const recordEncodedKind = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordEncodedKind');
  const recordBoundsRejection = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordBoundsRejection');
  const recordRangeRejection = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordRangeRejection');
  const recordBatchClamped = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordBatchClamped');
  const recordBatchLimitRejected = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'recordBatchLimitRejected');
  const getStats = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'getStats');
  const resetStats = bindExtractedFn(commandCodec, 'PlayGta6IndirectCommandCodec', 'resetStats');

  const deviceSupportsIndirectFirstInstance = bindExtractedFn(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'deviceSupportsIndirectFirstInstance'
  );
  const resolveMaxComputeWorkgroups = bindExtractedFn(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'resolveMaxComputeWorkgroups'
  );
  const generateIndirectClampWgsl = bindExtractedFn(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'generateIndirectClampWgsl'
  );
  const getOrCreateIndirectClampPipeline = bindExtractedFn(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'getOrCreateIndirectClampPipeline'
  );
  const encodeClampedIndirectPass = bindExtractedFn(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'encodeClampedIndirectPass'
  );
  const GpuIndirectClampPass = bindExtractedClass(
    clampShaders,
    'PlayGta6IndirectClampShaders',
    'GpuIndirectClampPass'
  );

  function compareDirtyRangeStart(a, b) {
    return a.start - b.start;
  }

  const _tmpBatchCount = {
    count: 0,
    requestedCount: 0,
    clamped: false,
    maxIndirectBatchCount: DEFAULT_MAX_INDIRECT_BATCH_COUNT,
  };
  const _tmpStepPlan = {
    valid: false,
    reason: null,
    requestedCount: 0,
    effectiveCount: 0,
    clamped: false,
    clampedReason: null,
    recordSize: 0,
    stride: 0,
    firstOffset: 0,
    lastOffset: 0,
    requiredBytes: 0,
    bufferSize: null,
  };

  function visibleAt(mask, i) {
    if (mask === undefined || mask === null) {
      return true;
    }
    return Boolean(mask[i]);
  }

  function hasPassIndirectMethod(pass, kind) {
    if (!pass) return false;
    if (kind === INDIRECT_KIND.DRAW) return typeof pass.drawIndirect === 'function';
    if (kind === INDIRECT_KIND.DRAW_INDEXED) return typeof pass.drawIndexedIndirect === 'function';
    return typeof pass.dispatchWorkgroupsIndirect === 'function';
  }

  function hasPassNativeMultiDraw(pass, kind) {
    if (!pass) return false;
    if (kind === INDIRECT_KIND.DRAW) return typeof pass.multiDrawIndirect === 'function';
    if (kind === INDIRECT_KIND.DRAW_INDEXED) return typeof pass.multiDrawIndexedIndirect === 'function';
    return false;
  }

  function callPassIndirect(pass, kind, buffer, offset) {
    if (kind === INDIRECT_KIND.DRAW) {
      pass.drawIndirect(buffer, offset);
    } else if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      pass.drawIndexedIndirect(buffer, offset);
    } else {
      pass.dispatchWorkgroupsIndirect(buffer, offset);
    }
  }

  function callPassNativeMultiDraw(pass, kind, buffer, offset, count) {
    if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      pass.multiDrawIndexedIndirect(buffer, offset, count);
    } else {
      pass.multiDrawIndirect(buffer, offset, count);
    }
  }

  function emitIndirectLoop(pass, kind, buffer, firstOffset, stride, count) {
    if (kind === INDIRECT_KIND.DRAW) {
      for (let i = 0, offset = firstOffset; i < count; i += 1, offset += stride) {
        pass.drawIndirect(buffer, offset);
      }
    } else if (kind === INDIRECT_KIND.DRAW_INDEXED) {
      for (let i = 0, offset = firstOffset; i < count; i += 1, offset += stride) {
        pass.drawIndexedIndirect(buffer, offset);
      }
    } else {
      for (let i = 0, offset = firstOffset; i < count; i += 1, offset += stride) {
        pass.dispatchWorkgroupsIndirect(buffer, offset);
      }
    }
  }

  function writeEncodeSingleResult(target, offset, byteSize, executed, skipped, reason) {
    if (target !== null) {
      target.offset = offset;
      target.byteSize = byteSize;
      target.executed = executed;
      target.skipped = skipped;
      target.reason = reason;
      return target;
    }
    if (executed && !skipped) {
      return { offset, byteSize };
    }
    return {
      offset,
      byteSize,
      executed,
      skipped,
      reason,
    };
  }

  function encodeIndirectSingle(pass, kind, recordBytes, method, buffer, indirectOffset, options, out) {
    const hasOpts = options !== undefined && options !== null;
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = hasOpts ? options._statsTarget || null : null;
    const skipInvalid = hasOpts && Boolean(options.skipInvalid);
    recordStat('commandsValidated', 1, statsTarget);
    if (hasOpts && options.count === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      recordStat('zeroCountElided', 1, statsTarget);
      return writeEncodeSingleResult(outTarget, indirectOffset, recordBytes, false, true, 'ZERO_COUNT');
    }
    if (!hasPassIndirectMethod(pass, kind)) {
      if (skipInvalid) {
        recordBoundsRejection(statsTarget);
        return writeEncodeSingleResult(outTarget, indirectOffset, recordBytes, false, true, 'MISSING_PASS_METHOD');
      }
      throw new TypeError(`pass must implement ${method}`);
    }
    const explicitSize = hasOpts ? options.bufferSize : undefined;
    const status = fastCheckIndirectRange(buffer, indirectOffset, recordBytes, explicitSize);
    if (status !== RANGE_OK) {
      recordRangeRejection(status, statsTarget, 1, skipInvalid);
      if (skipInvalid) {
        return writeEncodeSingleResult(outTarget, indirectOffset, recordBytes, false, true, RANGE_CODE_TO_REASON[status]);
      }
      throwForRangeCode(status, buffer, indirectOffset, recordBytes, explicitSize);
    }
    if (
      hasOpts &&
      options.elideZeroCount !== false &&
      (hasZeroCountOption(kind, options) || isZeroCountShadowAt(kind, options.shadowData, indirectOffset))
    ) {
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      recordStat('zeroCountElided', 1, statsTarget);
      return writeEncodeSingleResult(outTarget, indirectOffset, recordBytes, false, true, 'ZERO_COUNT');
    }
    callPassIndirect(pass, kind, buffer, indirectOffset);
    recordEncodedKind(kind, 1, statsTarget);
    return writeEncodeSingleResult(outTarget, indirectOffset, recordBytes, true, false, null);
  }

  /**
   * Validate indirect offset alignment/bounds (16 bytes) and issue one `drawIndirect`.
   */
  function encodeIndirectDraw(pass, buffer, indirectOffset = 0, options, out) {
    return encodeIndirectSingle(
      pass,
      INDIRECT_KIND.DRAW,
      DRAW_INDIRECT_BYTES,
      'drawIndirect',
      buffer,
      indirectOffset,
      options,
      out
    );
  }

  /**
   * Validate indirect offset alignment/bounds (20 bytes) and issue one `drawIndexedIndirect`.
   */
  function encodeIndirectDrawIndexed(pass, buffer, indirectOffset = 0, options, out) {
    return encodeIndirectSingle(
      pass,
      INDIRECT_KIND.DRAW_INDEXED,
      DRAW_INDEXED_INDIRECT_BYTES,
      'drawIndexedIndirect',
      buffer,
      indirectOffset,
      options,
      out
    );
  }

  /**
   * Validate indirect offset alignment/bounds (12 bytes) and issue one `dispatchWorkgroupsIndirect`.
   */
  function encodeIndirectDispatch(pass, buffer, indirectOffset = 0, options, out) {
    return encodeIndirectSingle(
      pass,
      INDIRECT_KIND.DISPATCH,
      DISPATCH_INDIRECT_BYTES,
      'dispatchWorkgroupsIndirect',
      buffer,
      indirectOffset,
      options,
      out
    );
  }

  /**
   * Issue draws for `count` consecutive slots on a render pass encoder. Baseline WebGPU has no
   * multiDrawIndirect, so each visible slot becomes one `drawIndirect`/`drawIndexedIndirect`.
   * With `useNative` and a pass exposing `multiDrawIndirect`/`multiDrawIndexedIndirect`
   * (experimental `chromium-experimental-multi-draw-indirect`), contiguous visible runs are
   * issued as one native call each when records are tightly packed (`stride === recordSize`).
   *
   * @param {object} pass GPURenderPassEncoder.
   * @param {{usage:number,size?:number,destroyed?:boolean}} buffer Indirect buffer.
   * @param {object} options
   * @param {boolean} [options.indexed=false] Use drawIndexedIndirect records (20 bytes).
   * @param {number} [options.firstSlot=0]
   * @param {number} options.count
   * @param {number} [options.baseOffset=0] Byte offset of slot 0.
   * @param {number} [options.stride] Bytes between slots (default record size).
   * @param {number} [options.bufferSize] Optional explicit buffer byte length.
   * @param {ArrayLike<boolean|number>} [options.visibility] CPU mask indexed from `firstSlot`; falsy skips.
   * @param {boolean} [options.useNative=false] Prefer native multi-draw when available.
   * @param {number} [options.maxIndirectBatchCount=4096] Maximum draws allowed per batch.
   * @param {boolean} [options.clampBatch=false] Clamp oversized batches instead of throwing.
   * @param {boolean} [options.clampToBuffer=false] Clamp count to records fitting within known buffer size.
   * @param {boolean} [options.skipInvalid=false] Skip invalid ranges/args instead of throwing.
   * @returns {{calls:number, draws:number, skipped:number, native:boolean}}
   */
  function writeMultiDrawResult(target, calls, draws, skipped, native) {
    if (target !== null) {
      target.calls = calls;
      target.draws = draws;
      target.skipped = skipped;
      target.native = native;
      return target;
    }
    return { calls, draws, skipped, native };
  }

  function encodeMultiDraw(pass, buffer, options, out) {
    if (!options || typeof options !== 'object') {
      throw new TypeError('options must be an object');
    }
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = options._statsTarget || null;
    const indexed = Boolean(options.indexed);
    const kind = indexed ? INDIRECT_KIND.DRAW_INDEXED : INDIRECT_KIND.DRAW;
    const recordSize = indexed ? DRAW_INDEXED_INDIRECT_BYTES : DRAW_INDIRECT_BYTES;
    const stride = options.stride === undefined ? recordSize : options.stride;
    const firstSlot = options.firstSlot || 0;
    const baseOffset = options.baseOffset || 0;
    const skipInvalid = Boolean(options.skipInvalid);
    const clampToBuffer = Boolean(options.clampToBuffer);
    const native =
      Boolean(options.useNative) &&
      stride === recordSize &&
      hasPassNativeMultiDraw(pass, kind);

    const reqCountFallback = isNonNegSafeIntFast(options.count) && options.count > 0 ? options.count : 1;
    if (!isNonNegSafeIntFast(firstSlot)) {
      recordRangeRejection(RANGE_INVALID_OFFSET, statsTarget, reqCountFallback);
      if (skipInvalid) {
        return writeMultiDrawResult(outTarget, 0, 0, isNonNegSafeIntFast(options.count) ? options.count : 0, native);
      }
      throw new RangeError(`firstSlot must be a non-negative integer, got ${firstSlot}`);
    }
    if (!isNonNegSafeIntFast(baseOffset)) {
      recordRangeRejection(RANGE_INVALID_OFFSET, statsTarget, reqCountFallback);
      if (skipInvalid) {
        return writeMultiDrawResult(outTarget, 0, 0, isNonNegSafeIntFast(options.count) ? options.count : 0, native);
      }
      throw new RangeError(`baseOffset must be a non-negative integer, got ${baseOffset}`);
    }
    if (!isPosSafeIntFast(stride) || stride < recordSize || !isAligned4Fast(stride)) {
      if (isPosSafeIntFast(stride) && !isAligned4Fast(stride)) {
        recordRangeRejection(RANGE_MISALIGNED_OFFSET, statsTarget, reqCountFallback);
      } else {
        recordBoundsRejection(statsTarget);
      }
      if (skipInvalid) {
        return writeMultiDrawResult(outTarget, 0, 0, isNonNegSafeIntFast(options.count) ? options.count : 0, native);
      }
      throw new RangeError(`stride must be a multiple of 4 and >= ${recordSize}, got ${stride}`);
    }

    let batchCount;
    let batchClamped = false;
    if (skipInvalid) {
      const requested = options.count;
      const maxBatch =
        options.maxIndirectBatchCount !== undefined
          ? options.maxIndirectBatchCount
          : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
      if (!isNonNegSafeIntFast(requested) || !isPosSafeIntFast(maxBatch)) {
        recordBoundsRejection(statsTarget);
        return writeMultiDrawResult(outTarget, 0, 0, 0, native);
      }
      if (requested > maxBatch) {
        if (options.clampBatch) {
          recordBatchClamped(statsTarget);
          batchCount = maxBatch;
          batchClamped = true;
        } else {
          recordBatchLimitRejected(statsTarget);
          return writeMultiDrawResult(outTarget, 0, 0, requested, native);
        }
      } else {
        batchCount = requested;
      }
    } else {
      const batch = resolveBatchCountInto(_tmpBatchCount, options.count, options, statsTarget);
      batchCount = batch.count;
      batchClamped = batch.clamped;
    }

    if (batchCount === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      return writeMultiDrawResult(outTarget, 0, 0, 0, native);
    }

    const firstOffset = baseOffset + firstSlot * stride;
    const explicitSize = options.bufferSize;
    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    let effectiveCount = batchCount;
    let clampedSkipped = 0;

    if (clampToBuffer) {
      const baseStatus = fastCheckIndirectRangeWithSize(buffer, firstOffset, recordSize, effectiveSize);
      if (baseStatus !== RANGE_OK && baseStatus !== RANGE_OUT_OF_BOUNDS) {
        recordRangeRejection(baseStatus, statsTarget, effectiveCount, skipInvalid);
        if (skipInvalid) {
          return writeMultiDrawResult(outTarget, 0, 0, effectiveCount, native);
        }
        throwForRangeCode(baseStatus, buffer, firstOffset, recordSize, explicitSize, effectiveSize);
      }
      if (effectiveSize >= 0 && isNonNegSafeIntFast(firstOffset)) {
        const maxFit = maxRecordsFittingBuffer(effectiveSize, firstOffset, stride, recordSize);
        if (effectiveCount > maxFit) {
          clampedSkipped = effectiveCount - maxFit;
          effectiveCount = maxFit;
          recordStat('skippedOutOfBoundsDraws', clampedSkipped, statsTarget);
          recordStat('outOfBoundsElided', clampedSkipped, statsTarget);
          if (!batchClamped) {
            if (maxFit === 0) {
              recordBoundsRejection(statsTarget);
            } else {
              recordBatchClamped(statsTarget);
            }
          }
          if (effectiveCount === 0) {
            recordStat('commandsValidated', clampedSkipped, statsTarget);
            return writeMultiDrawResult(outTarget, 0, 0, clampedSkipped, native);
          }
        }
      }
    }

    const hasVisibility = options.visibility !== undefined && options.visibility !== null;
    const shadowSource =
      options.elideZeroCount !== false ? prepareShadowSource(options.shadowData) : null;

    if (!hasVisibility && !shadowSource) {
      const spanBytes = stride * (effectiveCount - 1) + recordSize;
      const status = fastCheckIndirectRangeWithSize(buffer, firstOffset, spanBytes, effectiveSize);
      if (status !== RANGE_OK) {
        recordRangeRejection(status, statsTarget, effectiveCount, skipInvalid);
        recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
        if (skipInvalid) {
          return writeMultiDrawResult(outTarget, 0, 0, effectiveCount + clampedSkipped, native);
        }
        throwForRangeCode(status, buffer, firstOffset, spanBytes, explicitSize, effectiveSize);
      }
      if (native) {
        callPassNativeMultiDraw(pass, kind, buffer, firstOffset, effectiveCount);
        recordEncodedKind(kind, effectiveCount, statsTarget);
        recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
        recordStat('batchesDispatched', 1, statsTarget);
        recordMaxStat('maxMultiDrawCount', effectiveCount, statsTarget);
        return writeMultiDrawResult(outTarget, 1, effectiveCount, clampedSkipped, true);
      }
      emitIndirectLoop(pass, kind, buffer, firstOffset, stride, effectiveCount);
      recordEncodedKind(kind, effectiveCount, statsTarget);
      recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
      recordStat('batchesDispatched', 1, statsTarget);
      recordMaxStat('maxMultiDrawCount', effectiveCount, statsTarget);
      return writeMultiDrawResult(outTarget, effectiveCount, effectiveCount, clampedSkipped, false);
    }

    // Visibility-masked and/or CPU shadow zero-count elision path: validate bounds atomically
    // before emitting any pass commands.
    const visibility = hasVisibility ? options.visibility : null;
    let maxVisIdx = effectiveCount - 1;
    if (hasVisibility) {
      maxVisIdx = -1;
      for (let i = effectiveCount - 1; i >= 0; i -= 1) {
        if (visibleAt(visibility, i)) {
          maxVisIdx = i;
          break;
        }
      }
      if (maxVisIdx === -1) {
        recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
        return writeMultiDrawResult(outTarget, 0, 0, effectiveCount + clampedSkipped, native);
      }
    }

    const maxVisOffset = firstOffset + maxVisIdx * stride;
    const status = fastCheckIndirectRangeWithSize(buffer, maxVisOffset, recordSize, effectiveSize);
    if (status !== RANGE_OK) {
      recordRangeRejection(status, statsTarget, effectiveCount, skipInvalid);
      recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
      if (skipInvalid) {
        return writeMultiDrawResult(outTarget, 0, 0, effectiveCount + clampedSkipped, native);
      }
      throwForRangeCode(status, buffer, maxVisOffset, recordSize, explicitSize, effectiveSize);
    }

    let calls = 0;
    let draws = 0;
    let zeroSkipped = 0;
    let skipped = clampedSkipped + (effectiveCount - 1 - maxVisIdx);

    if (native) {
      let i = 0;
      while (i <= maxVisIdx) {
        const isVis = !hasVisibility || visibleAt(visibility, i);
        const isZero = isVis && shadowSource !== null && isZeroCountShadowAt(kind, shadowSource, firstOffset + i * stride);
        if (!isVis || isZero) {
          if (isZero) {
            zeroSkipped += 1;
          }
          skipped += 1;
          i += 1;
          continue;
        }
        let runEnd = i + 1;
        while (runEnd <= maxVisIdx) {
          if (hasVisibility && !visibleAt(visibility, runEnd)) {
            break;
          }
          if (shadowSource !== null && isZeroCountShadowAt(kind, shadowSource, firstOffset + runEnd * stride)) {
            break;
          }
          runEnd += 1;
        }
        const runCount = runEnd - i;
        callPassNativeMultiDraw(pass, kind, buffer, firstOffset + i * stride, runCount);
        calls += 1;
        draws += runCount;
        i = runEnd;
      }
    } else {
      for (let i = 0, offset = firstOffset; i <= maxVisIdx; i += 1, offset += stride) {
        if (hasVisibility && !visibleAt(visibility, i)) {
          skipped += 1;
          continue;
        }
        if (shadowSource !== null && isZeroCountShadowAt(kind, shadowSource, offset)) {
          zeroSkipped += 1;
          skipped += 1;
          continue;
        }
        if (indexed) {
          pass.drawIndexedIndirect(buffer, offset);
        } else {
          pass.drawIndirect(buffer, offset);
        }
        calls += 1;
        draws += 1;
      }
    }

    recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
    if (zeroSkipped > 0) {
      recordStat('skippedZeroCountDraws', zeroSkipped, statsTarget);
      recordStat('zeroCountElided', zeroSkipped, statsTarget);
    }
    if (draws > 0) {
      recordEncodedKind(kind, draws, statsTarget);
      recordStat('batchesDispatched', 1, statsTarget);
      recordMaxStat('maxMultiDrawCount', draws, statsTarget);
    }
    return writeMultiDrawResult(outTarget, calls, draws, skipped, native);
  }

  function writeMultiDispatchResult(target, calls, dispatches, skipped, clamped) {
    if (target !== null) {
      target.calls = calls;
      target.dispatches = dispatches;
      target.skipped = skipped;
      target.clamped = clamped;
      return target;
    }
    return { calls, dispatches, skipped, clamped };
  }

  function encodeMultiDispatchIndirect(pass, buffer, options, out) {
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const outTarget = resolveOutTarget(options, out);
    const skipInvalid = hasOpts && Boolean(options.skipInvalid);
    const statsTarget = hasOpts ? options._statsTarget || null : null;
    if (!pass || typeof pass.dispatchWorkgroupsIndirect !== 'function') {
      if (skipInvalid) {
        recordBoundsRejection(statsTarget);
        return writeMultiDispatchResult(outTarget, 0, 0, 0, false);
      }
      throw new TypeError('pass must implement dispatchWorkgroupsIndirect');
    }
    if (!hasOpts) {
      throw new TypeError('options must be an object');
    }
    const recordSize = DISPATCH_INDIRECT_BYTES;
    const stride = options.stride === undefined ? recordSize : options.stride;
    const firstSlot = options.firstSlot || 0;
    const baseOffset = options.baseOffset || 0;
    const clampToBuffer = Boolean(options.clampToBuffer);

    const reqCountFallback = isNonNegSafeIntFast(options.count) && options.count > 0 ? options.count : 1;
    if (!isNonNegSafeIntFast(firstSlot)) {
      recordRangeRejection(RANGE_INVALID_OFFSET, statsTarget, reqCountFallback);
      if (skipInvalid) {
        return writeMultiDispatchResult(
          outTarget,
          0,
          0,
          isNonNegSafeIntFast(options.count) ? options.count : 0,
          false
        );
      }
      throw new RangeError(`firstSlot must be a non-negative integer, got ${firstSlot}`);
    }
    if (!isNonNegSafeIntFast(baseOffset)) {
      recordRangeRejection(RANGE_INVALID_OFFSET, statsTarget, reqCountFallback);
      if (skipInvalid) {
        return writeMultiDispatchResult(
          outTarget,
          0,
          0,
          isNonNegSafeIntFast(options.count) ? options.count : 0,
          false
        );
      }
      throw new RangeError(`baseOffset must be a non-negative integer, got ${baseOffset}`);
    }
    if (!isPosSafeIntFast(stride) || stride < recordSize || !isAligned4Fast(stride)) {
      if (isPosSafeIntFast(stride) && !isAligned4Fast(stride)) {
        recordRangeRejection(RANGE_MISALIGNED_OFFSET, statsTarget, reqCountFallback);
      } else {
        recordBoundsRejection(statsTarget);
      }
      if (skipInvalid) {
        return writeMultiDispatchResult(
          outTarget,
          0,
          0,
          isNonNegSafeIntFast(options.count) ? options.count : 0,
          false
        );
      }
      throw new RangeError(`stride must be a multiple of 4 and >= ${recordSize}, got ${stride}`);
    }

    let batchCount;
    let clamped = false;
    if (skipInvalid) {
      const requested = options.count;
      const maxBatch =
        options.maxIndirectBatchCount !== undefined
          ? options.maxIndirectBatchCount
          : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
      if (!isNonNegSafeIntFast(requested) || !isPosSafeIntFast(maxBatch)) {
        recordBoundsRejection(statsTarget);
        return writeMultiDispatchResult(outTarget, 0, 0, 0, false);
      }
      if (requested > maxBatch) {
        if (options.clampBatch) {
          recordBatchClamped(statsTarget);
          batchCount = maxBatch;
          clamped = true;
        } else {
          recordBatchLimitRejected(statsTarget);
          return writeMultiDispatchResult(outTarget, 0, 0, requested, false);
        }
      } else {
        batchCount = requested;
      }
    } else {
      const batch = resolveBatchCountInto(_tmpBatchCount, options.count, options, statsTarget);
      batchCount = batch.count;
      clamped = batch.clamped;
    }

    if (batchCount === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      return writeMultiDispatchResult(outTarget, 0, 0, 0, false);
    }

    const firstOffset = baseOffset + firstSlot * stride;
    const explicitSize = options.bufferSize;
    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    let effectiveCount = batchCount;
    let clampedSkipped = 0;

    if (clampToBuffer) {
      const baseStatus = fastCheckIndirectRangeWithSize(buffer, firstOffset, recordSize, effectiveSize);
      if (baseStatus !== RANGE_OK && baseStatus !== RANGE_OUT_OF_BOUNDS) {
        recordRangeRejection(baseStatus, statsTarget, effectiveCount, skipInvalid);
        if (skipInvalid) {
          return writeMultiDispatchResult(outTarget, 0, 0, effectiveCount, clamped);
        }
        throwForRangeCode(baseStatus, buffer, firstOffset, recordSize, explicitSize, effectiveSize);
      }
      if (effectiveSize >= 0 && isNonNegSafeIntFast(firstOffset)) {
        const maxFit = maxRecordsFittingBuffer(effectiveSize, firstOffset, stride, recordSize);
        if (effectiveCount > maxFit) {
          clampedSkipped = effectiveCount - maxFit;
          effectiveCount = maxFit;
          recordStat('skippedOutOfBoundsDraws', clampedSkipped, statsTarget);
          recordStat('outOfBoundsElided', clampedSkipped, statsTarget);
          if (!clamped) {
            if (maxFit === 0) {
              recordBoundsRejection(statsTarget);
            } else {
              recordBatchClamped(statsTarget);
            }
          }
          clamped = true;
          if (effectiveCount === 0) {
            recordStat('commandsValidated', clampedSkipped, statsTarget);
            return writeMultiDispatchResult(outTarget, 0, 0, clampedSkipped, true);
          }
        }
      }
    }

    const hasVisibility = options.visibility !== undefined && options.visibility !== null;
    const shadowSource =
      options.elideZeroCount !== false ? prepareShadowSource(options.shadowData) : null;

    if (!hasVisibility && !shadowSource) {
      const spanBytes = stride * (effectiveCount - 1) + recordSize;
      const status = fastCheckIndirectRangeWithSize(buffer, firstOffset, spanBytes, effectiveSize);
      if (status !== RANGE_OK) {
        recordRangeRejection(status, statsTarget, effectiveCount, skipInvalid);
        recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
        if (skipInvalid) {
          return writeMultiDispatchResult(outTarget, 0, 0, effectiveCount + clampedSkipped, clamped);
        }
        throwForRangeCode(status, buffer, firstOffset, spanBytes, explicitSize, effectiveSize);
      }
      for (let i = 0, offset = firstOffset; i < effectiveCount; i += 1, offset += stride) {
        pass.dispatchWorkgroupsIndirect(buffer, offset);
      }
      recordEncodedKind(INDIRECT_KIND.DISPATCH, effectiveCount, statsTarget);
      recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
      recordStat('batchesDispatched', 1, statsTarget);
      recordMaxStat('maxMultiDrawCount', effectiveCount, statsTarget);
      return writeMultiDispatchResult(outTarget, effectiveCount, effectiveCount, clampedSkipped, clamped);
    }

    const visibility = hasVisibility ? options.visibility : null;
    let maxVisIdx = effectiveCount - 1;
    if (hasVisibility) {
      maxVisIdx = -1;
      for (let i = effectiveCount - 1; i >= 0; i -= 1) {
        if (visibleAt(visibility, i)) {
          maxVisIdx = i;
          break;
        }
      }
      if (maxVisIdx === -1) {
        recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
        return writeMultiDispatchResult(outTarget, 0, 0, effectiveCount + clampedSkipped, clamped);
      }
    }

    const maxVisOffset = firstOffset + maxVisIdx * stride;
    const status = fastCheckIndirectRangeWithSize(buffer, maxVisOffset, recordSize, effectiveSize);
    if (status !== RANGE_OK) {
      recordRangeRejection(status, statsTarget, effectiveCount, skipInvalid);
      recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
      if (skipInvalid) {
        return writeMultiDispatchResult(outTarget, 0, 0, effectiveCount + clampedSkipped, clamped);
      }
      throwForRangeCode(status, buffer, maxVisOffset, recordSize, explicitSize, effectiveSize);
    }

    let dispatches = 0;
    let zeroSkipped = 0;
    let skipped = clampedSkipped + (effectiveCount - 1 - maxVisIdx);
    for (let i = 0, offset = firstOffset; i <= maxVisIdx; i += 1, offset += stride) {
      if (hasVisibility && !visibleAt(visibility, i)) {
        skipped += 1;
        continue;
      }
      if (shadowSource !== null && isZeroCountShadowAt(INDIRECT_KIND.DISPATCH, shadowSource, offset)) {
        zeroSkipped += 1;
        skipped += 1;
        continue;
      }
      pass.dispatchWorkgroupsIndirect(buffer, offset);
      dispatches += 1;
    }
    recordStat('commandsValidated', effectiveCount + clampedSkipped, statsTarget);
    if (zeroSkipped > 0) {
      recordStat('skippedZeroCountDraws', zeroSkipped, statsTarget);
      recordStat('zeroCountElided', zeroSkipped, statsTarget);
    }
    if (dispatches > 0) {
      recordEncodedKind(INDIRECT_KIND.DISPATCH, dispatches, statsTarget);
      recordStat('batchesDispatched', 1, statsTarget);
      recordMaxStat('maxMultiDrawCount', dispatches, statsTarget);
    }
    return writeMultiDispatchResult(outTarget, dispatches, dispatches, skipped, clamped);
  }

  /**
   * Safe-by-default D3D12 `ExecuteIndirect` fast-path executor for `draw`, `drawIndexed`,
   * and `dispatch`. Validates argument buffer usage, liveness, 4-byte offset alignment,
   * stride, and bounds before issuing any WebGPU pass command; steps offsets (`argOffset + i * stride`)
   * for multi-draw (`count > 1`) batches, clamping or skipping invalid arguments cleanly
   * instead of triggering WebGPU validation errors.
   *
   * @param {object} pass GPURenderPassEncoder or GPUComputePassEncoder.
   * @param {string} kind INDIRECT_KIND ('draw' | 'drawIndexed' | 'dispatch').
   * @param {{usage:number, size?:number, destroyed?:boolean}} buffer Indirect argument buffer.
   * @param {number} [argOffset=0] Byte offset of the first indirect command.
   * @param {object} [options]
   * @param {number} [options.count=1] Number of commands (`maxCommandCount` alias accepted).
   * @param {number} [options.maxCommandCount] Alias for `count`.
   * @param {number} [options.stride] Byte stride between commands (default record size: 16 / 20 / 12).
   * @param {number} [options.firstSlot=0] Starting slot index added to `argOffset`.
   * @param {number} [options.bufferSize] Optional explicit buffer byte length.
   * @param {number} [options.maxIndirectBatchCount=4096] Maximum commands per ExecuteIndirect batch.
   * @param {boolean} [options.clampBatch=true] Clamp oversized counts instead of rejecting.
   * @param {boolean} [options.clampToBuffer=true] Clamp counts overflowing bufferSize to fitting records.
   * @param {ArrayLike<boolean|number>} [options.visibility] Optional CPU visibility mask.
   * @param {boolean} [options.useNative=false] Use native multiDraw* when tightly packed & available.
   * @param {boolean} [options.strict=false] Throw on invalid arguments instead of skipping.
   * @returns {{
   *   ok: boolean,
   *   executed: number,
   *   calls: number,
   *   requestedCount: number,
   *   clamped: boolean,
   *   skipped: number,
   *   reason: string | null,
   *   native: boolean,
   *   firstOffset: number,
   *   stride: number
   * }}
   */
  function writeExecuteResult(
    target,
    ok,
    executed,
    calls,
    requestedCount,
    clamped,
    skipped,
    reason,
    native,
    firstOffset,
    stride
  ) {
    if (target !== null) {
      target.ok = ok;
      target.executed = executed;
      target.calls = calls;
      target.requestedCount = requestedCount;
      target.clamped = clamped;
      target.skipped = skipped;
      target.reason = reason;
      target.native = native;
      target.firstOffset = firstOffset;
      target.stride = stride;
      return target;
    }
    return {
      ok,
      executed,
      calls,
      requestedCount,
      clamped,
      skipped,
      reason,
      native,
      firstOffset,
      stride,
    };
  }

  function executeIndirect(pass, kind, buffer, argOffset = 0, options, out) {
    const layout = LAYOUTS[kind];
    const hasOpts = options !== undefined && options !== null;
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = hasOpts ? options._statsTarget || null : null;
    const strict = hasOpts && Boolean(options.strict);

    if (!layout) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        throw new TypeError(`unknown indirect kind '${kind}'`);
      }
      return writeExecuteResult(
        outTarget,
        false,
        0,
        0,
        0,
        false,
        0,
        'UNKNOWN_KIND',
        false,
        0,
        0
      );
    }

    const recordSize = layout.byteSize;
    if (!hasPassIndirectMethod(pass, kind)) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        const method =
          kind === INDIRECT_KIND.DRAW
            ? 'drawIndirect'
            : kind === INDIRECT_KIND.DRAW_INDEXED
              ? 'drawIndexedIndirect'
              : 'dispatchWorkgroupsIndirect';
        throw new TypeError(`pass must implement ${method}`);
      }
      const reqFallback = hasOpts && isNonNegSafeIntFast(options.count) ? options.count : 1;
      return writeExecuteResult(
        outTarget,
        false,
        0,
        0,
        reqFallback,
        false,
        reqFallback,
        'MISSING_PASS_METHOD',
        false,
        isNonNegSafeIntFast(argOffset) ? argOffset : 0,
        recordSize
      );
    }

    const requestedCount = hasOpts
      ? options.count !== undefined
        ? options.count
        : options.maxCommandCount !== undefined
          ? options.maxCommandCount
          : 1
      : 1;
    const firstSlot = hasOpts && options.firstSlot !== undefined ? options.firstSlot : 0;
    const stride = hasOpts && options.stride !== undefined ? options.stride : recordSize;
    const explicitSize = hasOpts ? options.bufferSize : undefined;
    const clampBatch = !hasOpts || options.clampBatch !== false;
    const clampToBuffer = !hasOpts || options.clampToBuffer !== false;
    const maxBatch =
      hasOpts && options.maxIndirectBatchCount !== undefined
        ? options.maxIndirectBatchCount
        : DEFAULT_MAX_INDIRECT_BATCH_COUNT;

    // Ultra-fast zero-allocation path for the common single-command ExecuteIndirect (count === 1,
    // firstSlot === 0, no visibility mask).
    const hasVisibility = hasOpts && options.visibility !== undefined && options.visibility !== null;
    const elideZeroCount = !hasOpts || options.elideZeroCount !== false;
    const shadowSource =
      hasOpts && elideZeroCount && options.shadowData !== undefined && options.shadowData !== null
        ? prepareShadowSource(options.shadowData)
        : null;
    if (
      requestedCount === 1 &&
      firstSlot === 0 &&
      stride === recordSize &&
      !hasVisibility &&
      isPosSafeIntFast(maxBatch)
    ) {
      recordStat('commandsValidated', 1, statsTarget);
      const status = fastCheckIndirectRange(buffer, argOffset, recordSize, explicitSize);
      if (status === RANGE_OK) {
        if (
          hasOpts &&
          elideZeroCount &&
          (hasZeroCountOption(kind, options) || isZeroCountShadowAt(kind, shadowSource, argOffset))
        ) {
          recordStat('skippedZeroCountDraws', 1, statsTarget);
          recordStat('zeroCountElided', 1, statsTarget);
          return writeExecuteResult(
            outTarget,
            true,
            0,
            0,
            1,
            false,
            1,
            'ZERO_COUNT',
            false,
            argOffset,
            recordSize
          );
        }
        callPassIndirect(pass, kind, buffer, argOffset);
        recordEncodedKind(kind, 1, statsTarget);
        return writeExecuteResult(
          outTarget,
          true,
          1,
          1,
          1,
          false,
          0,
          null,
          false,
          argOffset,
          recordSize
        );
      }
      recordRangeRejection(status, statsTarget, 1, !strict);
      if (strict) {
        throwForRangeCode(status, buffer, argOffset, recordSize, explicitSize);
      }
      return writeExecuteResult(
        outTarget,
        false,
        0,
        0,
        1,
        false,
        1,
        RANGE_CODE_TO_REASON[status],
        false,
        isNonNegSafeIntFast(argOffset) ? argOffset : 0,
        recordSize
      );
    }

    const plan = computeIndirectBatchStepPlanInto(
      _tmpStepPlan,
      buffer,
      recordSize,
      requestedCount,
      firstSlot,
      argOffset,
      stride,
      explicitSize,
      maxBatch,
      clampBatch,
      clampToBuffer
    );

    if (!plan.valid) {
      const skippedCount = plan.requestedCount > 0 ? plan.requestedCount : 1;
      recordStat('commandsValidated', skippedCount, statsTarget);
      if (plan.reason === 'BATCH_LIMIT_EXCEEDED') {
        recordBatchLimitRejected(statsTarget);
      } else if (
        plan.reason === 'MISALIGNED_OFFSET' ||
        (plan.reason === 'INVALID_STRIDE' && isPosSafeIntFast(stride) && !isAligned4Fast(stride))
      ) {
        recordRangeRejection(RANGE_MISALIGNED_OFFSET, statsTarget, skippedCount, !strict);
      } else if (plan.reason === 'OUT_OF_BOUNDS' || plan.reason === 'INVALID_OFFSET') {
        recordRangeRejection(RANGE_OUT_OF_BOUNDS, statsTarget, skippedCount, !strict);
      } else {
        recordBoundsRejection(statsTarget);
      }
      if (strict) {
        if (plan.reason === 'INVALID_OFFSET' || plan.reason === 'INVALID_STRIDE' || plan.reason === 'INVALID_COUNT' || plan.reason === 'INVALID_BATCH_LIMIT') {
          throw new RangeError(`executeIndirect ${kind} failed: ${plan.reason}`);
        }
        throw new IndirectDrawError(plan.reason, `executeIndirect ${kind} failed: ${plan.reason}`);
      }
      return writeExecuteResult(
        outTarget,
        false,
        0,
        0,
        plan.requestedCount,
        false,
        plan.requestedCount,
        plan.reason,
        false,
        plan.firstOffset,
        plan.stride
      );
    }

    if (plan.effectiveCount === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      return writeExecuteResult(
        outTarget,
        true,
        0,
        0,
        0,
        false,
        0,
        null,
        false,
        plan.firstOffset,
        plan.stride
      );
    }

    let oobClamped = 0;
    if (plan.clamped) {
      recordBatchClamped(statsTarget);
      const countAfterBatchClamp =
        clampBatch && plan.requestedCount > maxBatch ? maxBatch : plan.requestedCount;
      oobClamped = countAfterBatchClamp - plan.effectiveCount;
      if (oobClamped > 0) {
        recordStat('skippedOutOfBoundsDraws', oobClamped, statsTarget);
        recordStat('outOfBoundsElided', oobClamped, statsTarget);
      }
    }

    const clampedSkipped = plan.requestedCount - plan.effectiveCount;
    recordStat('commandsValidated', plan.effectiveCount + oobClamped, statsTarget);
    if (hasOpts && elideZeroCount && hasZeroCountOption(kind, options)) {
      recordStat('skippedZeroCountDraws', plan.effectiveCount, statsTarget);
      recordStat('zeroCountElided', plan.effectiveCount, statsTarget);
      return writeExecuteResult(
        outTarget,
        true,
        0,
        0,
        plan.requestedCount,
        plan.clamped,
        clampedSkipped + plan.effectiveCount,
        plan.clampedReason || 'ZERO_COUNT',
        false,
        plan.firstOffset,
        plan.stride
      );
    }

    const native =
      Boolean(hasOpts && options.useNative) &&
      plan.stride === recordSize &&
      hasPassNativeMultiDraw(pass, kind);

    let calls = 0;
    let executed = 0;
    let zeroSkipped = 0;
    let skipped = clampedSkipped;

    if (!hasVisibility && !shadowSource) {
      if (native) {
        callPassNativeMultiDraw(pass, kind, buffer, plan.firstOffset, plan.effectiveCount);
        calls = 1;
        executed = plan.effectiveCount;
      } else {
        emitIndirectLoop(pass, kind, buffer, plan.firstOffset, plan.stride, plan.effectiveCount);
        calls = plan.effectiveCount;
        executed = plan.effectiveCount;
      }
    } else {
      const visibility = hasVisibility ? options.visibility : null;
      if (native) {
        let i = 0;
        while (i < plan.effectiveCount) {
          const isVis = !hasVisibility || visibleAt(visibility, i);
          const isZero =
            isVis &&
            shadowSource !== null &&
            isZeroCountShadowAt(kind, shadowSource, plan.firstOffset + i * plan.stride);
          if (!isVis || isZero) {
            if (isZero) {
              zeroSkipped += 1;
            }
            skipped += 1;
            i += 1;
            continue;
          }
          let runEnd = i + 1;
          while (runEnd < plan.effectiveCount) {
            if (hasVisibility && !visibleAt(visibility, runEnd)) {
              break;
            }
            if (
              shadowSource !== null &&
              isZeroCountShadowAt(kind, shadowSource, plan.firstOffset + runEnd * plan.stride)
            ) {
              break;
            }
            runEnd += 1;
          }
          const runCount = runEnd - i;
          callPassNativeMultiDraw(pass, kind, buffer, plan.firstOffset + i * plan.stride, runCount);
          calls += 1;
          executed += runCount;
          i = runEnd;
        }
      } else {
        for (
          let i = 0, offset = plan.firstOffset;
          i < plan.effectiveCount;
          i += 1, offset += plan.stride
        ) {
          if (hasVisibility && !visibleAt(visibility, i)) {
            skipped += 1;
            continue;
          }
          if (shadowSource !== null && isZeroCountShadowAt(kind, shadowSource, offset)) {
            zeroSkipped += 1;
            skipped += 1;
            continue;
          }
          callPassIndirect(pass, kind, buffer, offset);
          calls += 1;
          executed += 1;
        }
      }
    }

    if (zeroSkipped > 0) {
      recordStat('skippedZeroCountDraws', zeroSkipped, statsTarget);
      recordStat('zeroCountElided', zeroSkipped, statsTarget);
    }
    if (executed > 0) {
      recordEncodedKind(kind, executed, statsTarget);
      if (plan.requestedCount > 1 || executed > 1) {
        recordStat('batchesDispatched', 1, statsTarget);
        recordMaxStat('maxMultiDrawCount', executed, statsTarget);
      }
    }

    return writeExecuteResult(
      outTarget,
      true,
      executed,
      calls,
      plan.requestedCount,
      plan.clamped,
      skipped,
      plan.clampedReason || (executed === 0 && zeroSkipped > 0 ? 'ZERO_COUNT' : null),
      native,
      plan.firstOffset,
      plan.stride
    );
  }

  /**
   * Safe-by-default `ExecuteIndirect` helper for non-indexed `drawIndirect` (16-byte record).
   */
  function executeIndirectDraw(pass, buffer, argOffset = 0, options, out) {
    return executeIndirect(pass, INDIRECT_KIND.DRAW, buffer, argOffset, options, out);
  }

  /**
   * Safe-by-default `ExecuteIndirect` helper for indexed `drawIndexedIndirect` (20-byte record).
   */
  function executeIndirectDrawIndexed(pass, buffer, argOffset = 0, options, out) {
    return executeIndirect(pass, INDIRECT_KIND.DRAW_INDEXED, buffer, argOffset, options, out);
  }

  /**
   * Safe-by-default `ExecuteIndirect` helper for compute `dispatchWorkgroupsIndirect` (12-byte record).
   */
  function executeIndirectDispatch(pass, buffer, argOffset = 0, options, out) {
    return executeIndirect(pass, INDIRECT_KIND.DISPATCH, buffer, argOffset, options, out);
  }

  function writeDispatchResult(
    target,
    ok,
    dispatched,
    executed,
    skipped,
    elided,
    reason,
    offset,
    byteSize,
    indexed
  ) {
    if (target !== null) {
      target.ok = ok;
      target.dispatched = dispatched;
      target.executed = executed;
      target.skipped = skipped;
      target.elided = elided;
      target.reason = reason;
      target.offset = offset;
      target.byteSize = byteSize;
      target.indexed = indexed;
      return target;
    }
    return {
      ok,
      dispatched,
      executed,
      skipped,
      elided,
      reason,
      offset,
      byteSize,
      indexed,
    };
  }

  function dispatchIndirectSingle(pass, kind, buffer, indirectOffset, options, out) {
    const indexed = kind === INDIRECT_KIND.DRAW_INDEXED;
    const recordSize = indexed ? DRAW_INDEXED_INDIRECT_BYTES : DRAW_INDIRECT_BYTES;
    const hasOpts = options !== undefined && options !== null;
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = hasOpts ? options._statsTarget || null : null;
    const strict = hasOpts && Boolean(options.strict);

    recordStat('commandsValidated', 1, statsTarget);

    if (hasOpts && options.count === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      recordStat('zeroCountElided', 1, statsTarget);
      return writeDispatchResult(
        outTarget,
        true,
        false,
        0,
        1,
        true,
        'ZERO_COUNT',
        indirectOffset,
        recordSize,
        indexed
      );
    }

    if (
      !pass ||
      (indexed
        ? typeof pass.drawIndexedIndirect !== 'function'
        : typeof pass.drawIndirect !== 'function')
    ) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        throw new TypeError(`pass must implement ${indexed ? 'drawIndexedIndirect' : 'drawIndirect'}`);
      }
      return writeDispatchResult(
        outTarget,
        false,
        false,
        0,
        1,
        true,
        'MISSING_PASS_METHOD',
        indirectOffset,
        recordSize,
        indexed
      );
    }

    const explicitSize = hasOpts ? options.bufferSize : undefined;
    const status = fastCheckIndirectRange(buffer, indirectOffset, recordSize, explicitSize);
    if (status !== RANGE_OK) {
      recordRangeRejection(status, statsTarget, 1, !strict);
      if (strict) {
        throwForRangeCode(status, buffer, indirectOffset, recordSize, explicitSize);
      }
      return writeDispatchResult(
        outTarget,
        false,
        false,
        0,
        1,
        true,
        RANGE_CODE_TO_REASON[status],
        indirectOffset,
        recordSize,
        indexed
      );
    }

    if (
      hasOpts &&
      options.elideZeroCount !== false &&
      (hasZeroCountOption(kind, options) ||
        isZeroCountShadowAt(kind, options.shadowData, indirectOffset))
    ) {
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      recordStat('zeroCountElided', 1, statsTarget);
      return writeDispatchResult(
        outTarget,
        true,
        false,
        0,
        1,
        true,
        'ZERO_COUNT',
        indirectOffset,
        recordSize,
        indexed
      );
    }

    if (indexed) {
      pass.drawIndexedIndirect(buffer, indirectOffset);
    } else {
      pass.drawIndirect(buffer, indirectOffset);
    }
    recordEncodedKind(kind, 1, statsTarget);
    return writeDispatchResult(
      outTarget,
      true,
      true,
      1,
      0,
      false,
      null,
      indirectOffset,
      recordSize,
      indexed
    );
  }

  /**
   * Hot-path zero-allocation indirect draw dispatcher (16-byte DrawIndirectArgs).
   * Preserves 100% of W269 alignment, usage, liveness, bounds, and zero-count checks.
   * When `out` (via 5th arg or `options.out`) is provided, mutates and returns `out`
   * with zero per-draw object allocations.
   *
   * @param {{drawIndirect: Function}} pass GPURenderPassEncoder.
   * @param {{usage:number, size?:number, destroyed?:boolean}} buffer Indirect buffer.
   * @param {number} [indirectOffset=0]
   * @param {object} [options]
   * @param {object} [out] Optional pre-allocated scratch result object.
   */
  function dispatchIndirectDraw(pass, buffer, indirectOffset = 0, options, out) {
    return dispatchIndirectSingle(pass, INDIRECT_KIND.DRAW, buffer, indirectOffset, options, out);
  }

  /**
   * Hot-path zero-allocation indexed indirect draw dispatcher (20-byte DrawIndexedIndirectArgs).
   * Preserves 100% of W269 alignment, usage, liveness, bounds, and zero-count checks.
   * When `out` (via 5th arg or `options.out`) is provided, mutates and returns `out`
   * with zero per-draw object allocations.
   *
   * @param {{drawIndexedIndirect: Function}} pass GPURenderPassEncoder.
   * @param {{usage:number, size?:number, destroyed?:boolean}} buffer Indirect buffer.
   * @param {number} [indirectOffset=0]
   * @param {object} [options]
   * @param {object} [out] Optional pre-allocated scratch result object.
   */
  function dispatchIndexedIndirectDraw(pass, buffer, indirectOffset = 0, options, out) {
    return dispatchIndirectSingle(
      pass,
      INDIRECT_KIND.DRAW_INDEXED,
      buffer,
      indirectOffset,
      options,
      out
    );
  }

  function writeBatchDispatchResult(
    target,
    ok,
    dispatched,
    calls,
    validated,
    requestedCount,
    clamped,
    skipped,
    zeroCountElided,
    outOfBoundsElided,
    visibilitySkipped,
    reason,
    native,
    firstOffset,
    stride
  ) {
    if (target !== null) {
      target.ok = ok;
      target.dispatched = dispatched;
      target.executed = dispatched;
      target.calls = calls;
      target.validated = validated;
      target.requestedCount = requestedCount;
      target.clamped = clamped;
      target.skipped = skipped;
      target.zeroCountElided = zeroCountElided;
      target.outOfBoundsElided = outOfBoundsElided;
      target.visibilitySkipped = visibilitySkipped;
      target.reason = reason;
      target.native = native;
      target.firstOffset = firstOffset;
      target.stride = stride;
      return target;
    }
    return {
      ok,
      dispatched,
      executed: dispatched,
      calls,
      validated,
      requestedCount,
      clamped,
      skipped,
      zeroCountElided,
      outOfBoundsElided,
      visibilitySkipped,
      reason,
      native,
      firstOffset,
      stride,
    };
  }

  /**
   * Single-pass, zero-per-command-allocation batched multi-draw-indirect validation & dispatch.
   * Validates consecutive indirect command structs (`firstOffset + i * stride`) in one pass,
   * cleanly eliding zero-count and out-of-bounds commands while preserving 100% of W269 checks.
   * Supports an optional pre-allocated `out` scratch result object (via 4th arg or `options.out`).
   *
   * @param {object} pass GPURenderPassEncoder or GPUComputePassEncoder.
   * @param {{usage:number, size?:number, destroyed?:boolean}} buffer Indirect buffer.
   * @param {object} [options]
   * @param {boolean} [options.indexed=false] Use 20-byte drawIndexedIndirect records when `kind` omitted.
   * @param {string} [options.kind] Explicit INDIRECT_KIND ('draw' | 'drawIndexed' | 'dispatch').
   * @param {number} [options.count] Number of consecutive indirect command structs.
   * @param {number} [options.maxCommandCount] Alias for `count`.
   * @param {number} [options.baseOffset=0] Byte offset of slot 0 (`offset` / `argOffset` aliases accepted).
   * @param {number} [options.firstSlot=0] Starting command slot index.
   * @param {number} [options.stride] Byte stride between consecutive structs (default record size).
   * @param {number} [options.bufferSize] Optional explicit buffer byte length.
   * @param {ArrayBuffer|DataView|ArrayBufferView} [options.shadowData] Optional CPU shadow bytes for zero-count elision.
   * @param {object[]} [options.records] Optional CPU record array for zero-count elision.
   * @param {ArrayLike<boolean|number>} [options.visibility] Optional CPU visibility mask.
   * @param {boolean} [options.elideZeroCount=true] Elide zero-count commands cleanly.
   * @param {boolean} [options.useNative=false] Coalesce contiguous valid runs into native multiDraw* calls when available.
   * @param {number} [options.maxIndirectBatchCount=4096] Maximum commands per batch.
   * @param {boolean} [options.clampBatch=true] Clamp oversized batches instead of rejecting.
   * @param {boolean} [options.strict=false] Throw on fatal pass/buffer/alignment/stride errors.
   * @param {object} [options.out] Optional pre-allocated scratch result object.
   * @param {object} [out] Optional pre-allocated scratch result object.
   */
  function dispatchIndirectBatch(pass, buffer, options, out) {
    const hasOpts = options !== undefined && options !== null && typeof options === 'object';
    const outTarget = resolveOutTarget(options, out);
    const statsTarget = hasOpts ? options._statsTarget || null : null;
    const strict = hasOpts && Boolean(options.strict);

    const kind =
      hasOpts && options.kind !== undefined
        ? options.kind
        : hasOpts && options.indexed
          ? INDIRECT_KIND.DRAW_INDEXED
          : INDIRECT_KIND.DRAW;
    const layout = LAYOUTS[kind];
    if (!layout) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        throw new TypeError(`unknown indirect kind '${kind}'`);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        0,
        0,
        false,
        0,
        0,
        0,
        0,
        'UNKNOWN_KIND',
        false,
        0,
        0
      );
    }

    const recordSize = layout.byteSize;
    const records = hasOpts && Array.isArray(options.records) ? options.records : null;
    const requestedCount = hasOpts
      ? options.count !== undefined
        ? options.count
        : options.maxCommandCount !== undefined
          ? options.maxCommandCount
          : records !== null
            ? records.length
            : 0
      : 0;
    const baseOffset = hasOpts
      ? options.baseOffset !== undefined
        ? options.baseOffset
        : options.offset !== undefined
          ? options.offset
          : options.argOffset !== undefined
            ? options.argOffset
            : 0
      : 0;
    const firstSlot = hasOpts && options.firstSlot !== undefined ? options.firstSlot : 0;
    const stride = hasOpts && options.stride !== undefined ? options.stride : recordSize;
    const maxBatch =
      hasOpts && options.maxIndirectBatchCount !== undefined
        ? options.maxIndirectBatchCount
        : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
    const clampBatch = !hasOpts || options.clampBatch !== false;
    const explicitSize = hasOpts ? options.bufferSize : undefined;

    if (!hasPassIndirectMethod(pass, kind)) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        const method =
          kind === INDIRECT_KIND.DRAW
            ? 'drawIndirect'
            : kind === INDIRECT_KIND.DRAW_INDEXED
              ? 'drawIndexedIndirect'
              : 'dispatchWorkgroupsIndirect';
        throw new TypeError(`pass must implement ${method}`);
      }
      const reqValid = isNonNegSafeIntFast(requestedCount) ? requestedCount : 0;
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        0,
        reqValid,
        false,
        reqValid,
        0,
        0,
        0,
        'MISSING_PASS_METHOD',
        false,
        isNonNegSafeIntFast(baseOffset) ? baseOffset : 0,
        isPosSafeIntFast(stride) ? stride : recordSize
      );
    }

    if (!isNonNegSafeIntFast(requestedCount)) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        throw new RangeError(`count must be a non-negative integer, got ${requestedCount}`);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        0,
        0,
        false,
        0,
        0,
        0,
        0,
        'INVALID_COUNT',
        false,
        isNonNegSafeIntFast(baseOffset) ? baseOffset : 0,
        isPosSafeIntFast(stride) ? stride : recordSize
      );
    }

    if (!isPosSafeIntFast(maxBatch)) {
      recordBoundsRejection(statsTarget);
      if (strict) {
        throw new RangeError(`maxIndirectBatchCount must be a positive integer, got ${maxBatch}`);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        0,
        requestedCount,
        false,
        requestedCount,
        0,
        0,
        0,
        'INVALID_BATCH_LIMIT',
        false,
        isNonNegSafeIntFast(baseOffset) ? baseOffset : 0,
        isPosSafeIntFast(stride) ? stride : recordSize
      );
    }

    if (!isNonNegSafeIntFast(firstSlot) || !isNonNegSafeIntFast(baseOffset)) {
      const skippedCount = requestedCount > 0 ? requestedCount : 1;
      recordRangeRejection(RANGE_INVALID_OFFSET, statsTarget, skippedCount, !strict);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throw new RangeError(`baseOffset/firstSlot must be non-negative integers`);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        requestedCount,
        0,
        'INVALID_OFFSET',
        false,
        0,
        isPosSafeIntFast(stride) ? stride : recordSize
      );
    }

    if (!isPosSafeIntFast(stride) || stride < recordSize || !isAligned4Fast(stride)) {
      const skippedCount = requestedCount > 0 ? requestedCount : 1;
      if (isPosSafeIntFast(stride) && !isAligned4Fast(stride)) {
        recordRangeRejection(RANGE_MISALIGNED_OFFSET, statsTarget, skippedCount, false);
      } else {
        recordBoundsRejection(statsTarget);
      }
      if (strict) {
        throw new RangeError(`stride must be a multiple of 4 and >= ${recordSize}, got ${stride}`);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        0,
        requestedCount,
        false,
        requestedCount,
        0,
        0,
        0,
        'INVALID_STRIDE',
        false,
        baseOffset,
        0
      );
    }

    const firstOffset = baseOffset + firstSlot * stride;
    if (!isNonNegSafeIntFast(firstOffset)) {
      const skippedCount = requestedCount > 0 ? requestedCount : 1;
      recordRangeRejection(RANGE_OUT_OF_BOUNDS, statsTarget, skippedCount, !strict);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throw new IndirectDrawError('OUT_OF_BOUNDS', 'indirect batch firstOffset overflow');
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        requestedCount,
        0,
        'OUT_OF_BOUNDS',
        false,
        0,
        stride
      );
    }

    if (!isAligned4Fast(firstOffset)) {
      const skippedCount = requestedCount > 0 ? requestedCount : 1;
      recordRangeRejection(RANGE_MISALIGNED_OFFSET, statsTarget, skippedCount, false);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throwForRangeCode(RANGE_MISALIGNED_OFFSET, buffer, firstOffset, recordSize, explicitSize);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        0,
        0,
        'MISALIGNED_OFFSET',
        false,
        firstOffset,
        stride
      );
    }

    if (requestedCount === 0) {
      recordStat('zeroBatchSkips', 1, statsTarget);
      recordStat('skippedZeroCountDraws', 1, statsTarget);
      return writeBatchDispatchResult(
        outTarget,
        true,
        0,
        0,
        0,
        0,
        false,
        0,
        0,
        0,
        0,
        null,
        false,
        firstOffset,
        stride
      );
    }

    if (!buffer || typeof buffer !== 'object' || (buffer.usage & BUFFER_USAGE.INDIRECT) === 0) {
      recordRangeRejection(RANGE_NOT_INDIRECT, statsTarget, requestedCount, false);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throwForRangeCode(RANGE_NOT_INDIRECT, buffer, firstOffset, recordSize, explicitSize);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        0,
        0,
        'NOT_INDIRECT',
        false,
        firstOffset,
        stride
      );
    }

    if (buffer.destroyed === true) {
      recordRangeRejection(RANGE_DESTROYED_BUFFER, statsTarget, requestedCount, false);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throwForRangeCode(RANGE_DESTROYED_BUFFER, buffer, firstOffset, recordSize, explicitSize);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        0,
        0,
        'DESTROYED_BUFFER',
        false,
        firstOffset,
        stride
      );
    }

    const effectiveSize = resolveEffectiveBufferSizeFast(buffer, explicitSize);
    if (effectiveSize === -2 || effectiveSize === -3) {
      const code = effectiveSize === -2 ? RANGE_INVALID_OPT_BUFFER_SIZE : RANGE_INVALID_BUFFER_SIZE;
      recordRangeRejection(code, statsTarget, requestedCount, !strict);
      recordStat('commandsValidated', requestedCount, statsTarget);
      if (strict) {
        throwForRangeCode(code, buffer, firstOffset, recordSize, explicitSize);
      }
      return writeBatchDispatchResult(
        outTarget,
        false,
        0,
        0,
        requestedCount,
        requestedCount,
        false,
        requestedCount,
        0,
        requestedCount,
        0,
        'OUT_OF_BOUNDS',
        false,
        firstOffset,
        stride
      );
    }

    let effectiveCount = requestedCount;
    let clampedByBatch = false;
    if (effectiveCount > maxBatch) {
      if (!clampBatch) {
        recordBatchLimitRejected(statsTarget);
        if (strict) {
          throw new IndirectDrawError(
            'BATCH_LIMIT_EXCEEDED',
            `indirect batch count ${requestedCount} exceeds maxIndirectBatchCount ${maxBatch}`
          );
        }
        return writeBatchDispatchResult(
          outTarget,
          false,
          0,
          0,
          0,
          requestedCount,
          false,
          requestedCount,
          0,
          0,
          0,
          'BATCH_LIMIT_EXCEEDED',
          false,
          firstOffset,
          stride
        );
      }
      effectiveCount = maxBatch;
      clampedByBatch = true;
      recordBatchClamped(statsTarget);
    }

    const hasVisibility = hasOpts && options.visibility !== undefined && options.visibility !== null;
    const visibility = hasVisibility ? options.visibility : null;
    const elideZeroCount = !hasOpts || options.elideZeroCount !== false;
    const shadowSource =
      hasOpts && elideZeroCount && options.shadowData !== undefined && options.shadowData !== null
        ? prepareShadowSource(options.shadowData)
        : null;
    const batchZeroOption = hasOpts && elideZeroCount && hasZeroCountOption(kind, options);
    const native =
      Boolean(hasOpts && options.useNative) &&
      stride === recordSize &&
      hasPassNativeMultiDraw(pass, kind);

    let dispatched = 0;
    let calls = 0;
    let validated = 0;
    let zeroElided = 0;
    let oobElided = 0;
    let visSkipped = 0;
    let runStartOffset = 0;
    let runCount = 0;

    for (let i = 0, offset = firstOffset; i < effectiveCount; i += 1, offset += stride) {
      const end = offset + recordSize;
      if (
        (effectiveSize >= 0 && end > effectiveSize) ||
        (end > 0x7fffffff && !Number.isSafeInteger(end))
      ) {
        if (native && runCount > 0) {
          callPassNativeMultiDraw(pass, kind, buffer, runStartOffset, runCount);
          calls += 1;
          dispatched += runCount;
          runCount = 0;
        }
        const remainingOob = effectiveCount - i;
        oobElided += remainingOob;
        validated += remainingOob;
        break;
      }

      validated += 1;

      if (hasVisibility && !visibleAt(visibility, i)) {
        if (native && runCount > 0) {
          callPassNativeMultiDraw(pass, kind, buffer, runStartOffset, runCount);
          calls += 1;
          dispatched += runCount;
          runCount = 0;
        }
        visSkipped += 1;
        continue;
      }

      if (
        elideZeroCount &&
        (batchZeroOption ||
          (shadowSource !== null && isZeroCountShadowAt(kind, shadowSource, offset)) ||
          (records !== null && i < records.length && isZeroCountRecord(kind, records[i])))
      ) {
        if (native && runCount > 0) {
          callPassNativeMultiDraw(pass, kind, buffer, runStartOffset, runCount);
          calls += 1;
          dispatched += runCount;
          runCount = 0;
        }
        zeroElided += 1;
        continue;
      }

      if (native) {
        if (runCount === 0) {
          runStartOffset = offset;
          runCount = 1;
        } else {
          runCount += 1;
        }
      } else {
        callPassIndirect(pass, kind, buffer, offset);
        calls += 1;
        dispatched += 1;
      }
    }

    if (native && runCount > 0) {
      callPassNativeMultiDraw(pass, kind, buffer, runStartOffset, runCount);
      calls += 1;
      dispatched += runCount;
      runCount = 0;
    }

    recordStat('commandsValidated', validated, statsTarget);
    if (zeroElided > 0) {
      recordStat('skippedZeroCountDraws', zeroElided, statsTarget);
      recordStat('zeroCountElided', zeroElided, statsTarget);
    }
    const allOob = oobElided === effectiveCount && dispatched === 0 && zeroElided === 0 && visSkipped === 0;
    if (oobElided > 0) {
      recordStat('skippedOutOfBoundsDraws', oobElided, statsTarget);
      recordStat('outOfBoundsElided', oobElided, statsTarget);
      if (allOob) {
        recordBoundsRejection(statsTarget);
      } else if (!clampedByBatch) {
        recordBatchClamped(statsTarget);
      }
    }
    if (dispatched > 0) {
      recordEncodedKind(kind, dispatched, statsTarget);
      recordStat('batchesDispatched', 1, statsTarget);
      recordMaxStat('maxMultiDrawCount', dispatched, statsTarget);
    }

    const clampedByBuffer = oobElided > 0 && !allOob;
    const clamped = clampedByBatch || clampedByBuffer;
    const reason = allOob
      ? 'OUT_OF_BOUNDS'
      : clampedByBatch && clampedByBuffer
        ? 'CLAMPED_TO_BATCH_LIMIT_AND_BUFFER'
        : clampedByBatch
          ? 'CLAMPED_TO_BATCH_LIMIT'
          : clampedByBuffer
            ? 'CLAMPED_TO_BUFFER'
            : dispatched === 0 && zeroElided > 0
              ? 'ZERO_COUNT'
              : null;

    return writeBatchDispatchResult(
      outTarget,
      !allOob,
      dispatched,
      calls,
      validated,
      requestedCount,
      clamped,
      requestedCount - dispatched,
      zeroElided,
      oobElided,
      visSkipped,
      reason,
      native,
      firstOffset,
      stride
    );
  }

  /**
   * Fixed-record indirect argument buffer with stable per-draw slots, for compute-driven
   * culling. The GPU buffer has `INDIRECT | STORAGE | COPY_DST` (+ `COPY_SRC` by default,
   * needed for growth and debug readback). Slot `i` is at byte offset `i * stride`
   * (stride == record size). A culling compute shader binds `getStorageBinding()` as
   * `var<storage, read_write> args: array<DrawIndexedIndirectArgs>` (see wgslStructSource)
   * and writes `args[i].instance_count = 0` to cull; the CPU never reads that back, so
   * `getArgs` returns the last CPU-written values.
   */
  class IndirectArgsBuffer {
    /**
     * @param {object} options
     * @param {GPUDevice} options.device
     * @param {string} [options.kind='drawIndexed'] INDIRECT_KIND.DRAW or DRAW_INDEXED.
     * @param {number} [options.capacity=256] Initial draw capacity (slots).
     * @param {boolean} [options.copySrc=true] Add COPY_SRC (required for growth).
     * @param {boolean} [options.autoGrow=true] Grow on allocate when full.
     * @param {number} [options.growthFactor=2]
     * @param {number} [options.mergeGap=0] Dirty ranges closer than this many bytes are merged.
     * @param {boolean} [options.indirectFirstInstance=false]
     * @param {boolean} [options.patchFirstInstance=false]
     * @param {string} [options.label]
     * @param {(info:{buffer:object, oldBuffer:object, capacity:number, oldCapacity:number}) => void} [options.onGrow]
     */
    constructor(options) {
      if (!options || !options.device) {
        throw new TypeError('IndirectArgsBuffer requires a device');
      }
      const kind = options.kind || INDIRECT_KIND.DRAW_INDEXED;
      if (kind !== INDIRECT_KIND.DRAW && kind !== INDIRECT_KIND.DRAW_INDEXED) {
        throw new TypeError(`kind must be 'draw' or 'drawIndexed', got '${kind}'`);
      }
      const capacity = options.capacity === undefined ? 256 : options.capacity;
      assertPositiveInteger(capacity, 'capacity');
      const maxCapacity =
        options.maxCapacity === undefined
          ? Math.max(DEFAULT_MAX_INDIRECT_ARGS_CAPACITY, capacity)
          : options.maxCapacity;
      assertPositiveInteger(maxCapacity, 'maxCapacity');
      if (maxCapacity < capacity) {
        throw new RangeError(`maxCapacity (${maxCapacity}) must be >= capacity (${capacity})`);
      }
      this.device = options.device;
      this.kind = kind;
      this.stride = recordByteSize(kind);
      this.copySrc = options.copySrc !== false;
      this.autoGrow = options.autoGrow !== false;
      this.maxCapacity = maxCapacity;
      this.growthFactor = options.growthFactor === undefined ? 2 : options.growthFactor;
      if (!(this.growthFactor > 1)) {
        throw new RangeError('growthFactor must be > 1');
      }
      this.mergeGap = options.mergeGap || 0;
      this.indirectFirstInstance = Boolean(options.indirectFirstInstance);
      this.patchFirstInstance = Boolean(options.patchFirstInstance);
      const maxIndirectBatchCount =
        options.maxIndirectBatchCount === undefined
          ? DEFAULT_MAX_INDIRECT_BATCH_COUNT
          : options.maxIndirectBatchCount;
      assertPositiveInteger(maxIndirectBatchCount, 'maxIndirectBatchCount');
      this.maxIndirectBatchCount = maxIndirectBatchCount;
      this.clampBatch = Boolean(options.clampBatch);
      this.label = options.label || 'indirect-args';
      this.onGrow = options.onGrow || null;
      this.capacity = capacity;
      this.shadow = new Uint8Array(capacity * this.stride);
      this._shadowU32 =
        IS_LITTLE_ENDIAN && (this.shadow.byteOffset & 3) === 0 && (this.shadow.byteLength & 3) === 0
          ? new Uint32Array(this.shadow.buffer, this.shadow.byteOffset, this.shadow.byteLength >>> 2)
          : null;
      this.buffer = this._createBuffer(capacity);
      this.freeSlots = [];
      this.nextSlot = 0;
      this._liveFlags = new Uint8Array(capacity);
      this._liveCount = 0;
      this.dirty = [];
      this._dirtyRangePool = [];
      this._dirtyUnsorted = false;
      this._encodeDrawsOpts = {
        indexed: kind === INDIRECT_KIND.DRAW_INDEXED,
        firstSlot: 0,
        count: 0,
        baseOffset: 0,
        stride: this.stride,
        bufferSize: undefined,
        visibility: undefined,
        shadowData: undefined,
        elideZeroCount: undefined,
        useNative: false,
        maxIndirectBatchCount: maxIndirectBatchCount,
        clampBatch: this.clampBatch,
        clampToBuffer: false,
        skipInvalid: false,
        out: undefined,
        _statsTarget: null,
      };
      this._executeDrawsOpts = {
        firstSlot: 0,
        count: 0,
        stride: this.stride,
        bufferSize: undefined,
        visibility: undefined,
        shadowData: undefined,
        elideZeroCount: undefined,
        useNative: false,
        maxIndirectBatchCount: maxIndirectBatchCount,
        clampBatch: true,
        clampToBuffer: true,
        strict: false,
        out: undefined,
        _statsTarget: null,
      };
      this.destroyed = false;
      this._stats = createEmptyStats();
      this._encodeDrawsOpts._statsTarget = this._stats;
      this._executeDrawsOpts._statsTarget = this._stats;
    }

    _createBuffer(capacity) {
      let usage = BUFFER_USAGE.INDIRECT | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST;
      if (this.copySrc) {
        usage |= BUFFER_USAGE.COPY_SRC;
      }
      return this.device.createBuffer({ label: this.label, size: capacity * this.stride, usage });
    }

    _assertAlive() {
      if (this.destroyed) {
        throw new IndirectDrawError('DESTROYED', 'IndirectArgsBuffer is destroyed');
      }
    }

    _assertLive(slot) {
      assertNonNegativeInteger(slot, 'slot');
      if (slot >= this.capacity || this._liveFlags[slot] === 0) {
        throw new IndirectDrawError('BAD_SLOT', `slot ${slot} is not allocated`);
      }
    }

    /** Number of currently allocated slots. */
    get liveCount() {
      return this._liveCount;
    }

    /**
     * Byte offset of a slot in the GPU buffer; stable across frames and growth.
     * @param {number} slot
     * @returns {number}
     */
    slotOffset(slot) {
      assertNonNegativeInteger(slot, 'slot');
      return slot * this.stride;
    }

    /**
     * Allocate a slot (reusing freed slots first, most recently freed first), optionally
     * writing initial args. Without args the record is zeroed so a stale record cannot draw.
     *
     * @param {object} [record] Initial args.
     * @returns {number} Slot index.
     */
    allocate(record) {
      this._assertAlive();
      let slot;
      if (this.freeSlots.length > 0) {
        slot = this.freeSlots.pop();
      } else {
        if (this.nextSlot >= this.capacity) {
          if (!this.autoGrow || this.capacity >= this.maxCapacity) {
            throw new IndirectDrawError('FULL', `indirect args buffer is full (${this.capacity} slots)`);
          }
          const targetCap = Math.min(
            this.maxCapacity,
            Math.max(this.nextSlot + 1, Math.ceil(this.capacity * this.growthFactor))
          );
          this.grow(targetCap);
        }
        slot = this.nextSlot;
        this.nextSlot += 1;
      }
      this._liveFlags[slot] = 1;
      this._liveCount += 1;
      if (record) {
        this.setArgs(slot, record);
      } else {
        this.shadow.fill(0, slot * this.stride, (slot + 1) * this.stride);
        this._markDirty(slot * this.stride, this.stride);
      }
      return slot;
    }

    /**
     * Release a slot for reuse. Its record is zeroed (instanceCount 0) on the next flush.
     * @param {number} slot
     */
    free(slot) {
      this._assertAlive();
      this._assertLive(slot);
      this._liveFlags[slot] = 0;
      this._liveCount -= 1;
      this.freeSlots.push(slot);
      this.shadow.fill(0, slot * this.stride, (slot + 1) * this.stride);
      this._markDirty(slot * this.stride, this.stride);
    }

    /**
     * Write CPU args for a slot (staged; call flush() to upload). Applies the
     * `indirect-first-instance` policy configured on the buffer with zero heap allocations.
     *
     * @param {number} slot
     * @param {object} record
     */
    setArgs(slot, record) {
      this._assertAlive();
      this._assertLive(slot);
      if (record === null || typeof record !== 'object') {
        throw new TypeError(`${this.kind} record must be an object`);
      }
      const off = slot * this.stride;
      if (this.kind === INDIRECT_KIND.DRAW) {
        const vertexCount = checkField(this.kind, 'vertexCount', record.vertexCount, false);
        const instanceCount = checkField(this.kind, 'instanceCount', record.instanceCount, false);
        const firstVertex = checkField(
          this.kind,
          'firstVertex',
          record.firstVertex === undefined ? 0 : record.firstVertex,
          false
        );
        let firstInstance = checkField(
          this.kind,
          'firstInstance',
          record.firstInstance === undefined ? 0 : record.firstInstance,
          false
        );
        if (firstInstance !== 0 && !this.indirectFirstInstance) {
          if (!this.patchFirstInstance) {
            throw new IndirectDrawError(
              'FIRST_INSTANCE_UNSUPPORTED',
              `record 0: firstInstance=${firstInstance} requires the 'indirect-first-instance' feature`
            );
          }
          firstInstance = 0;
        }
        const u32 = this._shadowU32;
        if (u32 !== null && u32.buffer === this.shadow.buffer) {
          const w = off <= 0x7fffffff ? off >>> 2 : off / 4;
          u32[w] = vertexCount;
          u32[w + 1] = instanceCount;
          u32[w + 2] = firstVertex;
          u32[w + 3] = firstInstance;
        } else {
          writeU32BytesLE(this.shadow, off, vertexCount);
          writeU32BytesLE(this.shadow, off + 4, instanceCount);
          writeU32BytesLE(this.shadow, off + 8, firstVertex);
          writeU32BytesLE(this.shadow, off + 12, firstInstance);
        }
      } else {
        const indexCount = checkField(this.kind, 'indexCount', record.indexCount, false);
        const instanceCount = checkField(this.kind, 'instanceCount', record.instanceCount, false);
        const firstIndex = checkField(
          this.kind,
          'firstIndex',
          record.firstIndex === undefined ? 0 : record.firstIndex,
          false
        );
        const baseVertex = checkField(
          this.kind,
          'baseVertex',
          record.baseVertex === undefined ? 0 : record.baseVertex,
          true
        );
        let firstInstance = checkField(
          this.kind,
          'firstInstance',
          record.firstInstance === undefined ? 0 : record.firstInstance,
          false
        );
        if (firstInstance !== 0 && !this.indirectFirstInstance) {
          if (!this.patchFirstInstance) {
            throw new IndirectDrawError(
              'FIRST_INSTANCE_UNSUPPORTED',
              `record 0: firstInstance=${firstInstance} requires the 'indirect-first-instance' feature`
            );
          }
          firstInstance = 0;
        }
        const u32 = this._shadowU32;
        if (u32 !== null && u32.buffer === this.shadow.buffer) {
          const w = off <= 0x7fffffff ? off >>> 2 : off / 4;
          u32[w] = indexCount;
          u32[w + 1] = instanceCount;
          u32[w + 2] = firstIndex;
          u32[w + 3] = baseVertex >>> 0;
          u32[w + 4] = firstInstance;
        } else {
          writeU32BytesLE(this.shadow, off, indexCount);
          writeU32BytesLE(this.shadow, off + 4, instanceCount);
          writeU32BytesLE(this.shadow, off + 8, firstIndex);
          writeU32BytesLE(this.shadow, off + 12, baseVertex);
          writeU32BytesLE(this.shadow, off + 16, firstInstance);
        }
      }
      this._markDirty(off, this.stride);
    }

    /**
     * Last CPU-written args of a slot (GPU-side culling edits are not reflected).
     * @param {number} slot
     * @param {object} [out] Optional preallocated scratch target.
     * @returns {object}
     */
    getArgs(slot, out) {
      this._assertLive(slot);
      const src =
        this._shadowU32 !== null && this._shadowU32.buffer === this.shadow.buffer
          ? this._shadowU32
          : this.shadow;
      return decodeRecord(this.kind, src, slot * this.stride, out);
    }

    _coalesceDirtyInPlace() {
      const dirty = this.dirty;
      const len = dirty.length;
      if (len <= 1) {
        this._dirtyUnsorted = false;
        return len;
      }
      if (this._dirtyUnsorted) {
        dirty.sort(compareDirtyRangeStart);
      }
      this._dirtyUnsorted = false;
      let writeIdx = 0;
      let cur = dirty[0];
      const gap = this.mergeGap;
      for (let i = 1; i < len; i += 1) {
        const range = dirty[i];
        if (range.start <= cur.end + gap) {
          if (range.end > cur.end) {
            cur.end = range.end;
          }
          if (this._dirtyRangePool.length < MAX_DIRTY_RANGE_POOL_SIZE) {
            this._dirtyRangePool.push(range);
          }
        } else {
          writeIdx += 1;
          dirty[writeIdx] = range;
          cur = range;
        }
      }
      const mergedCount = writeIdx + 1;
      dirty.length = mergedCount;
      return mergedCount;
    }

    _markDirty(start, length) {
      const end = start + length;
      const dirty = this.dirty;
      const len = dirty.length;
      if (len > 0) {
        const last = dirty[len - 1];
        if (start >= last.start) {
          if (start <= last.end + this.mergeGap) {
            if (end > last.end) {
              last.end = end;
            }
            return;
          }
        } else {
          this._dirtyUnsorted = true;
        }
      }
      if (len >= MAX_DIRTY_RANGES) {
        const merged = this._coalesceDirtyInPlace();
        if (merged >= MAX_DIRTY_RANGES) {
          // Collapse into one bounding range so dirty tracking stays strictly bounded.
          const first = dirty[0];
          const tail = dirty[merged - 1];
          first.start = Math.min(first.start, start);
          first.end = Math.max(tail.end, end);
          for (let i = 1; i < merged; i += 1) {
            if (this._dirtyRangePool.length < MAX_DIRTY_RANGE_POOL_SIZE) {
              this._dirtyRangePool.push(dirty[i]);
            }
          }
          dirty.length = 1;
          return;
        }
      }
      let entry;
      if (this._dirtyRangePool.length > 0) {
        entry = this._dirtyRangePool.pop();
        entry.start = start;
        entry.end = end;
      } else {
        entry = { start, end };
      }
      dirty.push(entry);
    }

    /**
     * Upload dirty ranges with `queue.writeBuffer`, coalescing overlapping, adjacent (and,
     * with `mergeGap`, nearby) ranges into one write each with zero per-flush array allocations.
     *
     * @returns {number} Number of writeBuffer calls issued.
     */
    flush() {
      this._assertAlive();
      const dirty = this.dirty;
      if (dirty.length === 0) {
        return 0;
      }
      const mergedCount = this._coalesceDirtyInPlace();
      const queue = this.device.queue;
      const supportsOffsetWrite =
        (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) ||
        queue.writeBuffer.length >= 5;
      const shadowLen = this.shadow.byteLength;
      for (let i = 0; i < mergedCount; i += 1) {
        const range = dirty[i];
        const start = range.start;
        const end = range.end;
        if (start === 0 && end === shadowLen) {
          queue.writeBuffer(this.buffer, 0, this.shadow);
        } else if (supportsOffsetWrite) {
          queue.writeBuffer(this.buffer, start, this.shadow, start, end - start);
        } else {
          queue.writeBuffer(this.buffer, start, this.shadow.subarray(start, end));
        }
        if (this._dirtyRangePool.length < MAX_DIRTY_RANGE_POOL_SIZE) {
          this._dirtyRangePool.push(range);
        }
      }
      dirty.length = 0;
      return mergedCount;
    }

    /**
     * Storage binding info for the culling compute shader (whole buffer, offset 0).
     * Binding `size` is capacity * stride (a multiple of 4).
     *
     * @returns {{buffer: object, offset: number, size: number, stride: number, instanceCountOffset: number, bindGroupLayoutEntry: object, wgsl: string}}
     */
    getStorageBinding() {
      this._assertAlive();
      return {
        buffer: this.buffer,
        offset: 0,
        size: this.capacity * this.stride,
        stride: this.stride,
        instanceCountOffset: layoutFor(this.kind).fields.instanceCount.offset,
        bindGroupLayoutEntry: { buffer: { type: 'storage' } },
        wgsl: wgslStructSource(this.kind),
      };
    }

    /**
     * Grow to at least `minCapacity` slots: allocate a bigger buffer, copy the old contents
     * on the GPU (so culling results survive), submit, destroy the old buffer, and notify
     * `onGrow` so bind groups referencing the old buffer can be rebuilt. Slots keep indices.
     * Pending dirty ranges stay pending and target the new buffer on flush.
     *
     * @param {number} minCapacity
     * @returns {boolean} True when a reallocation happened.
     */
    grow(minCapacity) {
      this._assertAlive();
      assertPositiveInteger(minCapacity, 'minCapacity');
      if (minCapacity <= this.capacity) {
        return false;
      }
      if (minCapacity > this.maxCapacity) {
        throw new IndirectDrawError(
          'FULL',
          `indirect args buffer growth to ${minCapacity} exceeds maxCapacity (${this.maxCapacity})`
        );
      }
      if (!this.copySrc) {
        throw new IndirectDrawError('GROW_UNSUPPORTED', 'growth requires copySrc: true');
      }
      const oldBuffer = this.buffer;
      const oldCapacity = this.capacity;
      const newBuffer = this._createBuffer(minCapacity);
      try {
        const encoder = this.device.createCommandEncoder({ label: `${this.label}-grow` });
        encoder.copyBufferToBuffer(oldBuffer, 0, newBuffer, 0, oldCapacity * this.stride);
        this.device.queue.submit([encoder.finish()]);
      } catch (err) {
        if (newBuffer && typeof newBuffer.destroy === 'function') {
          try {
            newBuffer.destroy();
          } catch (_destroyErr) {
            // Ignore cleanup errors on failed grow.
          }
        }
        throw err;
      }
      const shadow = new Uint8Array(minCapacity * this.stride);
      shadow.set(this.shadow);
      this.shadow = shadow;
      this._shadowU32 =
        IS_LITTLE_ENDIAN && (shadow.byteOffset & 3) === 0 && (shadow.byteLength & 3) === 0
          ? new Uint32Array(shadow.buffer, shadow.byteOffset, shadow.byteLength >>> 2)
          : null;
      const nextLiveFlags = new Uint8Array(minCapacity);
      nextLiveFlags.set(this._liveFlags);
      this._liveFlags = nextLiveFlags;
      this.buffer = newBuffer;
      this.capacity = minCapacity;
      if (oldBuffer && typeof oldBuffer.destroy === 'function') {
        try {
          oldBuffer.destroy();
        } catch (_err) {
          // Ignore cleanup errors on already-lost GPU devices.
        }
      }
      if (this.onGrow) {
        this.onGrow({ buffer: newBuffer, oldBuffer, capacity: minCapacity, oldCapacity });
      }
      return true;
    }

    /**
     * Encode draws for `count` slots from `firstSlot` on a render pass (see encodeMultiDraw).
     *
     * @param {object} pass GPURenderPassEncoder.
     * @param {object} [options] firstSlot, count (default: all slots handed out), visibility, useNative, maxIndirectBatchCount, clampBatch.
     * @returns {{calls:number, draws:number, skipped:number, native:boolean}}
     */
    encodeDraws(pass, options, out) {
      this._assertAlive();
      const hasOpts = options !== undefined && options !== null && typeof options === 'object';
      const firstSlot = hasOpts && options.firstSlot !== undefined ? options.firstSlot : 0;
      assertNonNegativeInteger(firstSlot, 'firstSlot');
      const count =
        hasOpts && options.count !== undefined
          ? options.count
          : Math.max(0, this.nextSlot - firstSlot);
      const o = this._encodeDrawsOpts;
      o.indexed = this.kind === INDIRECT_KIND.DRAW_INDEXED;
      o.firstSlot = firstSlot;
      o.count = count;
      o.baseOffset = hasOpts && options.baseOffset !== undefined ? options.baseOffset : 0;
      o.stride = this.stride;
      o.bufferSize = hasOpts ? options.bufferSize : undefined;
      o.visibility = hasOpts ? options.visibility : undefined;
      o.shadowData =
        hasOpts && options.shadowData !== undefined
          ? options.shadowData
          : hasOpts && options.elideZeroCount === true
            ? this.shadow
            : undefined;
      o.elideZeroCount = hasOpts ? options.elideZeroCount : undefined;
      o.useNative = hasOpts && Boolean(options.useNative);
      o.maxIndirectBatchCount =
        hasOpts && options.maxIndirectBatchCount !== undefined
          ? options.maxIndirectBatchCount
          : this.maxIndirectBatchCount;
      o.clampBatch = hasOpts && options.clampBatch !== undefined ? options.clampBatch : this.clampBatch;
      o.clampToBuffer = hasOpts && Boolean(options.clampToBuffer);
      o.skipInvalid = hasOpts && Boolean(options.skipInvalid);
      o.out = out !== undefined ? out : hasOpts ? options.out : undefined;
      o._statsTarget = this._stats;
      try {
        return encodeMultiDraw(pass, this.buffer, o, o.out);
      } finally {
        o.visibility = undefined;
        o.shadowData = undefined;
        o.out = undefined;
      }
    }

    /**
     * Safe-by-default `ExecuteIndirect` draw execution covering `count` slots from `firstSlot`
     * (see `executeIndirect`).
     *
     * @param {object} pass GPURenderPassEncoder.
     * @param {object} [options] firstSlot, count (default: handed-out slots), visibility, useNative, maxIndirectBatchCount, clampBatch, clampToBuffer, strict, elideZeroCount.
     * @param {object} [out] Optional preallocated scratch result object.
     */
    executeDraws(pass, options, out) {
      this._assertAlive();
      const hasOpts = options !== undefined && options !== null && typeof options === 'object';
      const firstSlot = hasOpts && options.firstSlot !== undefined ? options.firstSlot : 0;
      const count =
        hasOpts && options.count !== undefined
          ? options.count
          : Math.max(0, this.nextSlot - firstSlot);
      const o = this._executeDrawsOpts;
      o.firstSlot = firstSlot;
      o.count = count;
      o.stride = this.stride;
      o.bufferSize = hasOpts ? options.bufferSize : undefined;
      o.visibility = hasOpts ? options.visibility : undefined;
      o.shadowData =
        hasOpts && options.shadowData !== undefined
          ? options.shadowData
          : hasOpts && options.elideZeroCount === true
            ? this.shadow
            : undefined;
      o.elideZeroCount = hasOpts ? options.elideZeroCount : undefined;
      o.useNative = hasOpts && Boolean(options.useNative);
      o.maxIndirectBatchCount =
        hasOpts && options.maxIndirectBatchCount !== undefined
          ? options.maxIndirectBatchCount
          : this.maxIndirectBatchCount;
      o.clampBatch = hasOpts && options.clampBatch !== undefined ? options.clampBatch : true;
      o.clampToBuffer = hasOpts && options.clampToBuffer !== undefined ? options.clampToBuffer : true;
      o.strict = hasOpts && Boolean(options.strict);
      o.out = out !== undefined ? out : hasOpts ? options.out : undefined;
      o._statsTarget = this._stats;
      try {
        return executeIndirect(pass, this.kind, this.buffer, 0, o, o.out);
      } finally {
        o.visibility = undefined;
        o.shadowData = undefined;
        o.out = undefined;
      }
    }

    /**
     * Return a sanitized numeric snapshot of this buffer's indirect execution telemetry.
     *
     * @returns {{
     *   indirectDrawsEncoded: number,
     *   indirectIndexedDrawsEncoded: number,
     *   indirectDispatchesEncoded: number,
     *   boundsRejectedCount: number,
     *   zeroBatchSkips: number,
     *   batchLimitRejectedCount: number,
     *   batchClampedCount: number,
     *   indirectDraws: number,
     *   indirectIndexedDraws: number,
     *   indirectDispatches: number,
     *   clampedOrSkippedInvalid: number,
     *   maxMultiDrawCount: number,
     *   validatedIndirectDraws: number,
     *   skippedOutOfBoundsDraws: number,
     *   skippedMisalignedDraws: number,
     *   skippedZeroCountDraws: number,
     *   batchesDispatched: number,
     *   commandsValidated: number,
     *   zeroCountElided: number,
     *   outOfBoundsElided: number,
     *   liveSlots: number,
     *   capacity: number,
     *   stride: number,
     *   maxIndirectBatchCount: number,
     *   destroyed: boolean
     * }}
     */
    getStats() {
      return {
        indirectDrawsEncoded: this._stats.indirectDrawsEncoded,
        indirectIndexedDrawsEncoded: this._stats.indirectIndexedDrawsEncoded,
        indirectDispatchesEncoded: this._stats.indirectDispatchesEncoded,
        boundsRejectedCount: this._stats.boundsRejectedCount,
        zeroBatchSkips: this._stats.zeroBatchSkips,
        batchLimitRejectedCount: this._stats.batchLimitRejectedCount,
        batchClampedCount: this._stats.batchClampedCount,
        indirectDraws: this._stats.indirectDraws,
        indirectIndexedDraws: this._stats.indirectIndexedDraws,
        indirectDispatches: this._stats.indirectDispatches,
        clampedOrSkippedInvalid: this._stats.clampedOrSkippedInvalid,
        maxMultiDrawCount: this._stats.maxMultiDrawCount,
        validatedIndirectDraws: this._stats.validatedIndirectDraws,
        skippedOutOfBoundsDraws: this._stats.skippedOutOfBoundsDraws,
        skippedMisalignedDraws: this._stats.skippedMisalignedDraws,
        skippedZeroCountDraws: this._stats.skippedZeroCountDraws,
        batchesDispatched: this._stats.batchesDispatched,
        commandsValidated: this._stats.commandsValidated,
        zeroCountElided: this._stats.zeroCountElided,
        outOfBoundsElided: this._stats.outOfBoundsElided,
        gpuClampPassesEncoded: this._stats.gpuClampPassesEncoded,
        gpuClampCommandsClamped: this._stats.gpuClampCommandsClamped,
        gpuClampPipelinesCreated: this._stats.gpuClampPipelinesCreated,
        gpuClampPipelineCacheHits: this._stats.gpuClampPipelineCacheHits,
        gpuClampFirstInstanceZeroed: this._stats.gpuClampFirstInstanceZeroed,
        gpuClampCountBuffersBound: this._stats.gpuClampCountBuffersBound,
        meshOrchestrationsEncoded: this._stats.meshOrchestrationsEncoded,
        meshIndirectDispatches: this._stats.meshIndirectDispatches,
        meshZeroCountElided: this._stats.meshZeroCountElided,
        liveSlots: this._liveCount,
        capacity: this.capacity,
        stride: this.stride,
        maxIndirectBatchCount: this.maxIndirectBatchCount,
        destroyed: this.destroyed,
      };
    }

    /**
     * Reset this buffer's indirect execution telemetry counters to zero without allocating.
     */
    resetStats() {
      const s = this._stats;
      s.indirectDrawsEncoded = 0;
      s.indirectIndexedDrawsEncoded = 0;
      s.indirectDispatchesEncoded = 0;
      s.boundsRejectedCount = 0;
      s.zeroBatchSkips = 0;
      s.batchLimitRejectedCount = 0;
      s.batchClampedCount = 0;
      s.indirectDraws = 0;
      s.indirectIndexedDraws = 0;
      s.indirectDispatches = 0;
      s.clampedOrSkippedInvalid = 0;
      s.maxMultiDrawCount = 0;
      s.validatedIndirectDraws = 0;
      s.skippedOutOfBoundsDraws = 0;
      s.skippedMisalignedDraws = 0;
      s.skippedZeroCountDraws = 0;
      s.batchesDispatched = 0;
      s.commandsValidated = 0;
      s.zeroCountElided = 0;
      s.outOfBoundsElided = 0;
      s.gpuClampPassesEncoded = 0;
      s.gpuClampCommandsClamped = 0;
      s.gpuClampPipelinesCreated = 0;
      s.gpuClampPipelineCacheHits = 0;
      s.gpuClampFirstInstanceZeroed = 0;
      s.gpuClampCountBuffersBound = 0;
      s.meshOrchestrationsEncoded = 0;
      s.meshIndirectDispatches = 0;
      s.meshZeroCountElided = 0;
    }

    /**
     * Reset all slot allocations, pending dirty ranges, shadow bytes, and telemetry while
     * keeping the underlying GPU buffer alive for reuse.
     */
    reset() {
      this._assertAlive();
      const prevUsed = this.nextSlot;
      if (prevUsed > 0) {
        this.shadow.fill(0, 0, prevUsed * this.stride);
        this._liveFlags.fill(0, 0, prevUsed);
      }
      this._liveCount = 0;
      this.freeSlots.length = 0;
      this.nextSlot = 0;
      for (let i = 0; i < this.dirty.length; i += 1) {
        if (this._dirtyRangePool.length < MAX_DIRTY_RANGE_POOL_SIZE) {
          this._dirtyRangePool.push(this.dirty[i]);
        }
      }
      this.dirty.length = 0;
      this._dirtyUnsorted = false;
      this.resetStats();
    }

    /**
     * Handle WebGPU device loss cleanly: releases the old GPU buffer, clears staged slot and
     * dirty-range state, and (when `nextDevice` is provided) allocates a fresh GPU buffer on
     * the replacement device so 3D world streaming can resume with zero GPU buffer leaks.
     */
    onDeviceLost(nextDevice) {
      if (this.buffer && typeof this.buffer.destroy === 'function') {
        try {
          this.buffer.destroy();
        } catch (_err) {
          // Ignore cleanup errors on already-lost GPU devices.
        }
      }
      this.dirty.length = 0;
      this._dirtyRangePool.length = 0;
      this._dirtyUnsorted = false;
      this.shadow.fill(0);
      this._liveFlags.fill(0);
      this._liveCount = 0;
      this.freeSlots.length = 0;
      this.nextSlot = 0;
      this._encodeDrawsOpts.visibility = undefined;
      this._encodeDrawsOpts.shadowData = undefined;
      this._encodeDrawsOpts.out = undefined;
      this._executeDrawsOpts.visibility = undefined;
      this._executeDrawsOpts.shadowData = undefined;
      this._executeDrawsOpts.out = undefined;
      if (nextDevice && typeof nextDevice === 'object') {
        this.device = nextDevice;
        this.buffer = this._createBuffer(this.capacity);
        this.destroyed = false;
        this._encodeDrawsOpts._statsTarget = this._stats;
        this._executeDrawsOpts._statsTarget = this._stats;
      } else {
        this.destroyed = true;
      }
    }

    /** Destroy the GPU buffer; further use throws. Idempotent. */
    destroy() {
      if (this.destroyed) {
        return;
      }
      this.destroyed = true;
      if (this.buffer && typeof this.buffer.destroy === 'function') {
        try {
          this.buffer.destroy();
        } catch (_err) {
          // Ignore cleanup errors on already-lost GPU devices.
        }
      }
      this.dirty.length = 0;
      this._dirtyRangePool.length = 0;
      this._dirtyUnsorted = false;
      this._liveFlags.fill(0);
      this._liveCount = 0;
      this.freeSlots.length = 0;
      this.nextSlot = 0;
      this.onGrow = null;
      this._encodeDrawsOpts.visibility = undefined;
      this._encodeDrawsOpts.shadowData = undefined;
      this._encodeDrawsOpts.out = undefined;
      this._encodeDrawsOpts._statsTarget = null;
      this._executeDrawsOpts.visibility = undefined;
      this._executeDrawsOpts.shadowData = undefined;
      this._executeDrawsOpts.out = undefined;
      this._executeDrawsOpts._statsTarget = null;
    }
  }

  // ---------------------------------------------------------------------------
  // W378: Mesh Compute-Then-Draw Orchestration (delegates GPU clamp to indirect_clamp_shaders.js)
  // ---------------------------------------------------------------------------

  function writeMeshOrchestrationResult(
    target,
    ok,
    executed,
    elided,
    indirectDispatch,
    dispatchClamped,
    drawClamped,
    indexed,
    drawsIssued,
    drawIndirectBuffer,
    drawIndirectOffset,
    reason
  ) {
    if (target !== null) {
      target.ok = ok;
      target.executed = executed;
      target.elided = elided;
      target.indirectDispatch = indirectDispatch;
      target.dispatchClamped = dispatchClamped;
      target.drawClamped = drawClamped;
      target.indexed = indexed;
      target.drawsIssued = drawsIssued;
      target.drawIndirectBuffer = drawIndirectBuffer;
      target.drawIndirectOffset = drawIndirectOffset;
      target.reason = reason;
      return target;
    }
    return {
      ok,
      executed,
      elided,
      indirectDispatch,
      dispatchClamped,
      drawClamped,
      indexed,
      drawsIssued,
      drawIndirectBuffer,
      drawIndirectOffset,
      reason,
    };
  }

  const _meshClampScratch = {
    ok: false,
    encoded: false,
    kind: INDIRECT_CLAMP_KIND.DISPATCH,
    commandCount: 0,
    workgroupsX: 0,
    dstBuffer: null,
    dstOffset: 0,
    dstByteLength: 0,
    recordBytes: 0,
    stride: 0,
    zeroedFirstInstance: false,
    hasCountBuffer: false,
    cacheHit: false,
    reason: null,
  };
  const _meshClampOptsScratch = {
    device: null,
    clampExecutor: null,
    srcBuffer: null,
    srcOffset: 0,
    dstBuffer: null,
    dstOffset: 0,
    countBuffer: null,
    countOffset: 0,
    commandCount: 1,
    stride: undefined,
    maxVertexCount: undefined,
    maxIndexCount: undefined,
    maxInstanceCount: undefined,
    maxWorkgroupsX: undefined,
    maxWorkgroupsY: undefined,
    maxWorkgroupsZ: undefined,
    indirectFirstInstance: undefined,
  };
  const _meshDrawSingleScratch = {
    ok: false,
    dispatched: false,
    executed: 0,
    skipped: 0,
    elided: false,
    reason: null,
    offset: 0,
    byteSize: 0,
    indexed: false,
  };
  const _meshDrawBatchScratch = {
    ok: false,
    dispatched: 0,
    executed: 0,
    calls: 0,
    validated: 0,
    requestedCount: 0,
    clamped: false,
    skipped: 0,
    zeroCountElided: 0,
    outOfBoundsElided: 0,
    visibilitySkipped: 0,
    reason: null,
    native: false,
    firstOffset: 0,
    stride: 0,
  };
  const _meshDrawBatchOptsScratch = {
    indexed: false,
    count: 1,
    baseOffset: 0,
    stride: DRAW_INDIRECT_BYTES,
    useNative: false,
    maxIndirectBatchCount: undefined,
    clampBatch: undefined,
    bufferSize: undefined,
    visibility: undefined,
    shadowData: undefined,
    elideZeroCount: undefined,
  };

  function clearMeshClampScratchRefs() {
    _meshClampOptsScratch.device = null;
    _meshClampOptsScratch.clampExecutor = null;
    _meshClampOptsScratch.srcBuffer = null;
    _meshClampOptsScratch.dstBuffer = null;
    _meshClampOptsScratch.countBuffer = null;
    _meshClampScratch.dstBuffer = null;
    _meshDrawBatchOptsScratch.visibility = undefined;
    _meshDrawBatchOptsScratch.shadowData = undefined;
  }

  function clearCaches(device) {
    clearMeshClampScratchRefs();
    if (clampShaders && typeof clampShaders.clearCaches === 'function') {
      clampShaders.clearCaches(device);
    }
  }

  function onDeviceLost(device) {
    clearCaches(device);
  }

  /**
   * Orchestrate a lowered mesh-shader compute-then-draw pipeline (#1537 / #1552):
   * 1. Optional GPU clamp of indirect mesh dispatch arguments.
   * 2. Compute pass executing the lowered mesh shader (direct `dispatchWorkgroups` or
   *    indirect `dispatchWorkgroupsIndirect`), generating mesh output buffers + draw-indirect args.
   * 3. Optional GPU clamp of generated `drawIndirect` / `drawIndexedIndirect` arguments.
   * 4. Render pass executing `drawIndirect` / `drawIndexedIndirect` over the generated mesh output.
   *
   * Zero per-draw heap allocations when `out` (or `spec.out`) is supplied.
   *
   * @param {object} encoder GPUCommandEncoder (optional if both `spec.computePass` and `spec.renderPass` are supplied)
   * @param {object} spec
   * @param {object} [out] Optional preallocated scratch result object
   */
  function encodeMeshComputeThenDraw(encoder, spec, out) {
    const outTarget = resolveOutTarget(spec, out);
    if (!spec || typeof spec !== 'object') {
      recordBoundsRejection(null);
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        0,
        null,
        0,
        'INVALID_SPEC'
      );
    }

    const indexed = Boolean(spec.indexed);
    const indirectDispatch = Boolean(
      spec.indirectDispatch === true || spec.dispatchIndirectBuffer
    );
    const drawCount = spec.drawCount !== undefined ? spec.drawCount : 1;
    if (!isNonNegSafeIntFast(drawCount)) {
      recordBoundsRejection(null);
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        indirectDispatch,
        false,
        false,
        indexed,
        0,
        null,
        0,
        'INVALID_DRAW_COUNT'
      );
    }
    if (drawCount === 0) {
      recordStat('meshZeroCountElided', 1, null);
      recordStat('zeroCountElided', 1, null);
      return writeMeshOrchestrationResult(
        outTarget,
        true,
        false,
        true,
        indirectDispatch,
        false,
        false,
        indexed,
        0,
        spec.drawIndirectBuffer || null,
        spec.drawIndirectOffset || 0,
        'ZERO_COUNT'
      );
    }

    let gx = 0;
    let gy = 1;
    let gz = 1;
    if (!indirectDispatch) {
      gx = spec.workgroupCountX !== undefined ? spec.workgroupCountX : spec.x !== undefined ? spec.x : 0;
      gy = spec.workgroupCountY !== undefined ? spec.workgroupCountY : spec.y !== undefined ? spec.y : 1;
      gz = spec.workgroupCountZ !== undefined ? spec.workgroupCountZ : spec.z !== undefined ? spec.z : 1;
      if (
        !isNonNegSafeIntFast(gx) ||
        !isNonNegSafeIntFast(gy) ||
        !isNonNegSafeIntFast(gz)
      ) {
        recordBoundsRejection(null);
        return writeMeshOrchestrationResult(
          outTarget,
          false,
          false,
          false,
          false,
          false,
          false,
          indexed,
          0,
          null,
          0,
          'INVALID_WORKGROUP_COUNT'
        );
      }
      if (gx === 0 || gy === 0 || gz === 0) {
        recordStat('meshZeroCountElided', 1, null);
        recordStat('zeroCountElided', 1, null);
        return writeMeshOrchestrationResult(
          outTarget,
          true,
          false,
          true,
          false,
          false,
          false,
          indexed,
          0,
          spec.drawIndirectBuffer || null,
          spec.drawIndirectOffset || 0,
          'ZERO_COUNT'
        );
      }
      const maxWg = resolveMaxComputeWorkgroups(
        spec.device,
        spec.maxComputeWorkgroupsPerDimension
      );
      if (gx > maxWg) gx = maxWg;
      if (gy > maxWg) gy = maxWg;
      if (gz > maxWg) gz = maxWg;
    }

    if (
      !spec.meshPipeline ||
      spec.meshPipeline.destroyed === true ||
      !spec.renderPipeline ||
      spec.renderPipeline.destroyed === true
    ) {
      recordBoundsRejection(null);
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        indirectDispatch,
        false,
        false,
        indexed,
        0,
        null,
        0,
        !spec.meshPipeline
          ? 'MISSING_MESH_PIPELINE'
          : spec.meshPipeline.destroyed === true
            ? 'DESTROYED_MESH_PIPELINE'
            : !spec.renderPipeline
              ? 'MISSING_RENDER_PIPELINE'
              : 'DESTROYED_RENDER_PIPELINE'
      );
    }

    const rawDrawBuf = spec.drawIndirectBuffer || null;
    const rawDrawOff = spec.drawIndirectOffset !== undefined ? spec.drawIndirectOffset : 0;
    const recordBytes = indexed ? DRAW_INDEXED_INDIRECT_BYTES : DRAW_INDIRECT_BYTES;
    const drawStride = spec.drawStride !== undefined ? spec.drawStride : recordBytes;

    // 1. Optional GPU clamp of indirect mesh dispatch buffer.
    let dispatchBuf = spec.dispatchIndirectBuffer || null;
    let dispatchOff = spec.dispatchIndirectOffset !== undefined ? spec.dispatchIndirectOffset : 0;
    let dispatchClamped = false;
    const hasClampCap = Boolean(spec.clampExecutor || spec.device);

    if (indirectDispatch) {
      if (
        spec.clampDispatch !== false &&
        hasClampCap &&
        (spec.clampComputePass || (encoder && typeof encoder.beginComputePass === 'function'))
      ) {
        const co = _meshClampOptsScratch;
        co.device = spec.device || null;
        co.clampExecutor = spec.clampExecutor || null;
        co.srcBuffer = dispatchBuf;
        co.srcOffset = dispatchOff;
        co.dstBuffer = spec.clampedDispatchBuffer || null;
        co.dstOffset = spec.clampedDispatchOffset !== undefined ? spec.clampedDispatchOffset : 0;
        co.countBuffer = spec.dispatchCountBuffer || null;
        co.countOffset = spec.dispatchCountOffset !== undefined ? spec.dispatchCountOffset : 0;
        co.commandCount = 1;
        co.stride = DISPATCH_INDIRECT_BYTES;
        co.maxVertexCount = undefined;
        co.maxIndexCount = undefined;
        co.maxInstanceCount = undefined;
        co.maxWorkgroupsX = spec.maxWorkgroupsX;
        co.maxWorkgroupsY = spec.maxWorkgroupsY;
        co.maxWorkgroupsZ = spec.maxWorkgroupsZ;
        co.indirectFirstInstance = undefined;
        let clampedDispatchOk = false;
        let clampedDispatchBuf = null;
        let clampedDispatchOff = 0;
        let clampedDispatchEncoded = false;
        let clampedDispatchReason = null;
        try {
          const clampRes = encodeClampedIndirectPass(
            spec.clampComputePass || encoder,
            INDIRECT_CLAMP_KIND.DISPATCH,
            co,
            _meshClampScratch
          );
          clampedDispatchOk = clampRes.ok;
          clampedDispatchBuf = clampRes.dstBuffer;
          clampedDispatchOff = clampRes.dstOffset;
          clampedDispatchEncoded = clampRes.encoded;
          clampedDispatchReason = clampRes.reason;
        } finally {
          clearMeshClampScratchRefs();
        }
        if (!clampedDispatchOk) {
          return writeMeshOrchestrationResult(
            outTarget,
            false,
            false,
            false,
            true,
            false,
            false,
            indexed,
            0,
            null,
            0,
            clampedDispatchReason || 'DISPATCH_CLAMP_FAILED'
          );
        }
        if (!clampedDispatchEncoded) {
          recordStat('meshZeroCountElided', 1, null);
          return writeMeshOrchestrationResult(
            outTarget,
            true,
            false,
            true,
            true,
            false,
            false,
            indexed,
            0,
            rawDrawBuf,
            rawDrawOff,
            clampedDispatchReason || 'ZERO_COUNT'
          );
        }
        dispatchBuf = clampedDispatchBuf;
        dispatchOff = clampedDispatchOff;
        dispatchClamped = clampedDispatchEncoded;
      } else {
        const dispatchStatus = fastCheckIndirectRange(
          dispatchBuf,
          dispatchOff,
          DISPATCH_INDIRECT_BYTES,
          undefined
        );
        if (dispatchStatus !== RANGE_OK) {
          recordRangeRejection(dispatchStatus, null, 1, true);
          return writeMeshOrchestrationResult(
            outTarget,
            false,
            false,
            false,
            true,
            false,
            false,
            indexed,
            0,
            null,
            0,
            'INVALID_DISPATCH_BUFFER'
          );
        }
      }
    }

    // 2. Mesh compute pass: run lowered mesh shader writing output geometry + draw-indirect args.
    const ownedComputePass = !spec.computePass;
    const computePass =
      spec.computePass ||
      (encoder && typeof encoder.beginComputePass === 'function'
        ? encoder.beginComputePass(spec.computePassDescriptor)
        : null);
    const hasComputeDispatchFn = computePass
      ? indirectDispatch
        ? typeof computePass.dispatchWorkgroupsIndirect === 'function'
        : typeof computePass.dispatchWorkgroups === 'function'
      : false;
    if (!computePass || typeof computePass.setPipeline !== 'function' || !hasComputeDispatchFn) {
      if (ownedComputePass && computePass && typeof computePass.end === 'function') {
        computePass.end();
      }
      recordBoundsRejection(null);
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        indirectDispatch,
        dispatchClamped,
        false,
        indexed,
        0,
        null,
        0,
        'INVALID_COMPUTE_PASS'
      );
    }

    try {
      computePass.setPipeline(spec.meshPipeline);
      if (Array.isArray(spec.meshBindGroups)) {
        for (let i = 0; i < spec.meshBindGroups.length; i += 1) {
          const bg = spec.meshBindGroups[i];
          if (!bg) continue;
          const groupIdx = Number.isInteger(bg.groupIndex) ? bg.groupIndex : i;
          if (groupIdx < 0) continue;
          const handle = bg.bindGroup !== undefined ? bg.bindGroup : bg;
          if (!handle || handle.destroyed === true) continue;
          if (bg.dynamicOffsets) {
            if (
              bg.dynamicOffsetsDataStart !== undefined &&
              bg.dynamicOffsetsDataLength !== undefined
            ) {
              computePass.setBindGroup(
                groupIdx,
                handle,
                bg.dynamicOffsets,
                bg.dynamicOffsetsDataStart,
                bg.dynamicOffsetsDataLength
              );
            } else {
              computePass.setBindGroup(groupIdx, handle, bg.dynamicOffsets);
            }
          } else {
            computePass.setBindGroup(groupIdx, handle);
          }
        }
      }
      if (indirectDispatch) {
        computePass.dispatchWorkgroupsIndirect(dispatchBuf, dispatchOff);
        recordStat('meshIndirectDispatches', 1, null);
        recordEncodedKind(INDIRECT_KIND.DISPATCH, 1, null);
      } else {
        computePass.dispatchWorkgroups(gx, gy, gz);
      }
    } finally {
      if (ownedComputePass && typeof computePass.end === 'function') {
        computePass.end();
      }
    }

    // 3. Optional GPU clamp of generated draw-indirect arguments.
    let finalDrawBuf = rawDrawBuf;
    let finalDrawOff = rawDrawOff;
    let finalDrawStride = drawStride;
    let effectiveDrawCount = drawCount;
    let drawClamped = false;
    if (
      spec.clampDrawIndirect !== false &&
      hasClampCap &&
      (spec.drawClampComputePass || (encoder && typeof encoder.beginComputePass === 'function'))
    ) {
      const co = _meshClampOptsScratch;
      co.device = spec.device || null;
      co.clampExecutor = spec.clampExecutor || null;
      co.srcBuffer = rawDrawBuf;
      co.srcOffset = rawDrawOff;
      co.dstBuffer = spec.clampedDrawBuffer || null;
      co.dstOffset = spec.clampedDrawOffset !== undefined ? spec.clampedDrawOffset : 0;
      co.countBuffer = spec.drawCountBuffer || null;
      co.countOffset = spec.drawCountOffset !== undefined ? spec.drawCountOffset : 0;
      co.commandCount = drawCount;
      co.stride = drawStride;
      co.maxVertexCount = spec.maxVertexCount;
      co.maxIndexCount = spec.maxIndexCount;
      co.maxInstanceCount = spec.maxInstanceCount;
      co.maxWorkgroupsX = undefined;
      co.maxWorkgroupsY = undefined;
      co.maxWorkgroupsZ = undefined;
      co.indirectFirstInstance = spec.indirectFirstInstance;
      let drawClampOk = false;
      let drawClampBuf = null;
      let drawClampOff = 0;
      let drawClampStride = drawStride;
      let drawClampCount = drawCount;
      let drawClampEncoded = false;
      let drawClampReason = null;
      try {
        const drawClampRes = encodeClampedIndirectPass(
          spec.drawClampComputePass || encoder,
          indexed ? INDIRECT_CLAMP_KIND.DRAW_INDEXED : INDIRECT_CLAMP_KIND.DRAW,
          co,
          _meshClampScratch
        );
        drawClampOk = drawClampRes.ok;
        drawClampBuf = drawClampRes.dstBuffer;
        drawClampOff = drawClampRes.dstOffset;
        drawClampStride = drawClampRes.stride;
        drawClampCount = drawClampRes.commandCount;
        drawClampEncoded = drawClampRes.encoded;
        drawClampReason = drawClampRes.reason;
      } finally {
        clearMeshClampScratchRefs();
      }
      if (!drawClampOk) {
        return writeMeshOrchestrationResult(
          outTarget,
          false,
          false,
          false,
          indirectDispatch,
          dispatchClamped,
          false,
          indexed,
          0,
          null,
          0,
          drawClampReason || 'DRAW_CLAMP_FAILED'
        );
      }
      if (!drawClampEncoded) {
        recordStat('meshZeroCountElided', 1, null);
        return writeMeshOrchestrationResult(
          outTarget,
          true,
          false,
          true,
          indirectDispatch,
          dispatchClamped,
          false,
          indexed,
          0,
          drawClampBuf,
          drawClampOff,
          drawClampReason || 'ZERO_COUNT'
        );
      }
      finalDrawBuf = drawClampBuf;
      finalDrawOff = drawClampOff;
      finalDrawStride = drawClampStride;
      if (isPosSafeIntFast(drawClampCount)) {
        effectiveDrawCount = drawClampCount;
      }
      drawClamped = drawClampEncoded;
    }

    // 4. Render pass: bind generated mesh output buffers + pipeline and issue drawIndirect/drawIndexedIndirect.
    const ownedRenderPass = !spec.renderPass;
    const renderPass =
      spec.renderPass ||
      (encoder && typeof encoder.beginRenderPass === 'function'
        ? encoder.beginRenderPass(spec.renderPassDescriptor)
        : null);
    if (!renderPass || typeof renderPass.setPipeline !== 'function') {
      if (ownedRenderPass && renderPass && typeof renderPass.end === 'function') {
        renderPass.end();
      }
      recordBoundsRejection(null);
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        indirectDispatch,
        dispatchClamped,
        drawClamped,
        indexed,
        0,
        finalDrawBuf,
        finalDrawOff,
        'INVALID_RENDER_PASS'
      );
    }

    let drawsIssued = 0;
    let drawOk = true;
    let drawReason = null;
    let earlyReturnReason = null;
    try {
      renderPass.setPipeline(spec.renderPipeline);
      if (Array.isArray(spec.renderBindGroups)) {
        for (let i = 0; i < spec.renderBindGroups.length; i += 1) {
          const bg = spec.renderBindGroups[i];
          if (!bg) continue;
          const groupIdx = Number.isInteger(bg.groupIndex) ? bg.groupIndex : i;
          if (groupIdx < 0) continue;
          const handle = bg.bindGroup !== undefined ? bg.bindGroup : bg;
          if (!handle || handle.destroyed === true) continue;
          if (bg.dynamicOffsets) {
            if (
              bg.dynamicOffsetsDataStart !== undefined &&
              bg.dynamicOffsetsDataLength !== undefined
            ) {
              renderPass.setBindGroup(
                groupIdx,
                handle,
                bg.dynamicOffsets,
                bg.dynamicOffsetsDataStart,
                bg.dynamicOffsetsDataLength
              );
            } else {
              renderPass.setBindGroup(groupIdx, handle, bg.dynamicOffsets);
            }
          } else {
            renderPass.setBindGroup(groupIdx, handle);
          }
        }
      }
      if (Array.isArray(spec.vertexBuffers)) {
        for (let i = 0; i < spec.vertexBuffers.length; i += 1) {
          const vb = spec.vertexBuffers[i];
          if (!vb) continue;
          const slot = Number.isInteger(vb.slot) ? vb.slot : i;
          const buf = vb.buffer !== undefined ? vb.buffer : vb;
          const off = vb.offset !== undefined ? vb.offset : 0;
          const hasExplicitSize = vb.size !== undefined && vb.size !== null;
          let vbValid =
            slot >= 0 &&
            Boolean(buf) &&
            buf.destroyed !== true &&
            isNonNegSafeIntFast(off) &&
            isAligned4Fast(off);
          if (vbValid && hasExplicitSize && !isPosSafeIntFast(vb.size)) {
            vbValid = false;
          }
          if (vbValid && typeof buf.size === 'number') {
            if (
              !isNonNegSafeIntFast(buf.size) ||
              off >= buf.size ||
              (hasExplicitSize && (!Number.isSafeInteger(off + vb.size) || off + vb.size > buf.size))
            ) {
              vbValid = false;
            }
          }
          if (!vbValid) {
            recordBoundsRejection(null);
            earlyReturnReason = 'INVALID_VERTEX_BUFFER';
            break;
          }
          if (hasExplicitSize) {
            renderPass.setVertexBuffer(slot, buf, off, vb.size);
          } else {
            renderPass.setVertexBuffer(slot, buf, off);
          }
        }
      }
      if (earlyReturnReason === null && indexed && spec.indexBuffer) {
        const ib = spec.indexBuffer;
        const ibBuf = ib.buffer !== undefined ? ib.buffer : ib;
        const ibFmt = ib.format || ib.indexFormat || 'uint32';
        const ibOff = ib.offset !== undefined ? ib.offset : 0;
        const hasExplicitSize = ib.size !== undefined && ib.size !== null;
        const ibAlign = ibFmt === 'uint16' ? 2 : ibFmt === 'uint32' ? 4 : 0;
        let ibValid =
          ibAlign !== 0 &&
          Boolean(ibBuf) &&
          ibBuf.destroyed !== true &&
          isNonNegSafeIntFast(ibOff) &&
          ibOff % ibAlign === 0;
        if (ibValid && hasExplicitSize && !isPosSafeIntFast(ib.size)) {
          ibValid = false;
        }
        if (ibValid && typeof ibBuf.size === 'number') {
          if (
            !isNonNegSafeIntFast(ibBuf.size) ||
            ibOff >= ibBuf.size ||
            (hasExplicitSize && (!Number.isSafeInteger(ibOff + ib.size) || ibOff + ib.size > ibBuf.size))
          ) {
            ibValid = false;
          }
        }
        if (!ibValid) {
          recordBoundsRejection(null);
          earlyReturnReason = 'INVALID_INDEX_BUFFER';
        } else if (hasExplicitSize) {
          renderPass.setIndexBuffer(ibBuf, ibFmt, ibOff, ib.size);
        } else {
          renderPass.setIndexBuffer(ibBuf, ibFmt, ibOff);
        }
      }

      if (earlyReturnReason === null) {
        if (effectiveDrawCount === 1) {
          const dr = dispatchIndirectSingle(
            renderPass,
            indexed ? INDIRECT_KIND.DRAW_INDEXED : INDIRECT_KIND.DRAW,
            finalDrawBuf,
            finalDrawOff,
            null,
            _meshDrawSingleScratch
          );
          drawOk = dr.ok;
          drawsIssued = dr.executed;
          drawReason = dr.reason;
        } else {
          const bo = _meshDrawBatchOptsScratch;
          bo.indexed = indexed;
          bo.count = effectiveDrawCount;
          bo.baseOffset = finalDrawOff;
          bo.stride = finalDrawStride;
          bo.useNative = Boolean(spec.useNativeMultiDraw);
          bo.maxIndirectBatchCount = spec.maxIndirectBatchCount;
          bo.clampBatch = spec.clampBatch;
          bo.bufferSize = drawClamped ? undefined : spec.bufferSize;
          bo.visibility = spec.visibility;
          bo.shadowData = drawClamped ? undefined : spec.shadowData;
          bo.elideZeroCount = spec.elideZeroCount;
          const br = dispatchIndirectBatch(
            renderPass,
            finalDrawBuf,
            bo,
            _meshDrawBatchScratch
          );
          drawOk = br.ok;
          drawsIssued = br.dispatched;
          drawReason = br.reason;
        }
      }
    } finally {
      _meshDrawBatchOptsScratch.visibility = undefined;
      _meshDrawBatchOptsScratch.shadowData = undefined;
      if (ownedRenderPass && typeof renderPass.end === 'function') {
        renderPass.end();
      }
    }

    if (earlyReturnReason !== null) {
      return writeMeshOrchestrationResult(
        outTarget,
        false,
        false,
        false,
        indirectDispatch,
        dispatchClamped,
        drawClamped,
        indexed,
        0,
        finalDrawBuf,
        finalDrawOff,
        earlyReturnReason
      );
    }

    if (drawOk && drawsIssued > 0) {
      recordStat('meshOrchestrationsEncoded', 1, null);
    }

    return writeMeshOrchestrationResult(
      outTarget,
      drawOk,
      drawOk && drawsIssued > 0,
      false,
      indirectDispatch,
      dispatchClamped,
      drawClamped,
      indexed,
      drawsIssued,
      finalDrawBuf,
      finalDrawOff,
      drawReason
    );
  }

  const exportedApi = Object.freeze({
    U32_MAX,
    INDIRECT_OFFSET_ALIGNMENT,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    DEFAULT_MAX_INDIRECT_BATCH_COUNT,
    DEFAULT_CLAMP_WORKGROUP_SIZE,
    CLAMP_PARAMS_UNIFORM_BYTES,
    CLAMP_PARAMS_SLOT_STRIDE,
    DISPATCH_MESH_CLAMP_OUTPUT_BYTES,
    DRAW_INDIRECT_BYTES,
    DRAW_INDEXED_INDIRECT_BYTES,
    DISPATCH_INDIRECT_BYTES,
    BUFFER_USAGE,
    INDIRECT_KIND,
    INDIRECT_CLAMP_KIND,
    DRAW_INDIRECT_LAYOUT,
    DRAW_INDEXED_INDIRECT_LAYOUT,
    DISPATCH_INDIRECT_LAYOUT,
    IndirectDrawError,
    recordByteSize,
    wgslStructSource,
    wgslArrayStride,
    deviceSupportsIndirectFirstInstance,
    resolveMaxComputeWorkgroups,
    generateIndirectClampWgsl,
    getOrCreateIndirectClampPipeline,
    encodeClampedIndirectPass,
    encodeMeshComputeThenDraw,
    GpuIndirectClampPass,
    IndirectClampExecutor: GpuIndirectClampPass,
    normalizeRecord,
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
    isValidIndirectRange,
    checkIndirectRange,
    isZeroCountRecord,
    validateIndirectBufferArgs,
    validateIndirectDrawArgs,
    validateIndirectRange,
    computeIndirectBatchStepPlan,
    validateIndirectBatch,
    validateDispatchCounts,
    planDispatches,
    encodeDispatches,
    encodeDispatchForItems,
    encodeIndirectDraw,
    encodeIndirectDrawIndexed,
    encodeIndirectDispatch,
    encodeMultiDraw,
    encodeMultiDispatchIndirect,
    executeIndirect,
    executeIndirectDraw,
    executeIndirectDrawIndexed,
    executeIndirectDispatch,
    dispatchIndirectDraw,
    dispatchIndexedIndirectDraw,
    dispatchIndirectBatch,
    getStats,
    resetStats,
    clearCaches,
    onDeviceLost,
    IndirectArgsBuffer,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IndirectDraw = exportedApi;
  } else if (root) {
    root.PlayGta6IndirectDraw = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
