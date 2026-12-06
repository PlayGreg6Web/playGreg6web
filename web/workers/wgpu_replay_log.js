'use strict';

// Zero-alloc live-resource replay log keys, numeric buffer metadata, and shadow-buffer
// write tracker for WebGPU device-loss recovery (#2419).
//
// Zero external dependencies; UMD export for classic Web Workers
// (`importScripts` + `globalThis.PlayGta6WgpuReplayLog`) and Node.js CommonJS (`module.exports`).
// Zero top-level lexical bindings (idempotent double-load).
(function initPlayGta6WgpuReplayLog(root) {
  if (root && typeof root === 'object' && root.PlayGta6WgpuReplayLog) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpuReplayLog;
    }
    return;
  }

  const OPCODES_LOCAL = Object.freeze({
    CREATE_BUFFER: 3,
    WRITE_BUFFER: 4,
    CREATE_SHADER_MODULE: 5,
    CREATE_RENDER_PIPELINE: 8,
    DESTROY_RESOURCE: 11,
    CREATE_TEXTURE: 12,
    CREATE_SAMPLER: 14,
    CREATE_BIND_GROUP: 15,
    CREATE_COMPUTE_PIPELINE: 19,
    CREATE_BIND_GROUP_LAYOUT: 22,
    CREATE_PIPELINE_LAYOUT: 23,
    CREATE_RENDER_PIPELINE2: 24,
    CREATE_COMPUTE_PIPELINE2: 25,
    CREATE_BIND_GROUP2: 32,
    CREATE_SAMPLER2: 34,
    CREATE_TEXTURE2: 35,
  });

  const BUFFER_USAGE_MAP_READ = 0x0001;
  const BUFFER_USAGE_MAP_WRITE = 0x0002;
  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const BUFFER_USAGE_COPY_DST = 0x0008;
  const BUFFER_USAGE_INDEX = 0x0010;
  const BUFFER_USAGE_VERTEX = 0x0020;
  const BUFFER_USAGE_UNIFORM = 0x0040;
  const BUFFER_USAGE_STORAGE = 0x0080;
  const BUFFER_USAGE_INDIRECT = 0x0100;
  const BUFFER_USAGE_QUERY_RESOLVE = 0x0200;

  const BUFFER_USAGE_STAGING_MAP = BUFFER_USAGE_MAP_READ | BUFFER_USAGE_MAP_WRITE;
  const BUFFER_USAGE_GPU_BINDABLE =
    BUFFER_USAGE_INDEX |
    BUFFER_USAGE_VERTEX |
    BUFFER_USAGE_UNIFORM |
    BUFFER_USAGE_STORAGE |
    BUFFER_USAGE_INDIRECT;

  // Compact numeric key encoding (`kindCode * 2^32 + (resourceId >>> 0)`).
  // Max value: 9 * 2^32 + 0xffffffff = 42,949,672,959 << Number.MAX_SAFE_INTEGER.
  const REPLAY_KEY_STRIDE = 0x100000000;
  const REPLAY_KIND_BUFFER = 1;
  const REPLAY_KIND_TEXTURE = 2;
  const REPLAY_KIND_SAMPLER = 3;
  const REPLAY_KIND_SHADER_MODULE = 4;
  const REPLAY_KIND_BIND_GROUP_LAYOUT = 5;
  const REPLAY_KIND_PIPELINE_LAYOUT = 6;
  const REPLAY_KIND_RENDER_PIPELINE = 7;
  const REPLAY_KIND_COMPUTE_PIPELINE = 8;
  const REPLAY_KIND_BIND_GROUP = 9;
  const REPLAY_KIND_COUNT = 9;

  const REPLAY_BUFFER_KEY_BASE = REPLAY_KIND_BUFFER * REPLAY_KEY_STRIDE;
  const REPLAY_BUFFER_KEY_LIMIT = (REPLAY_KIND_BUFFER + 1) * REPLAY_KEY_STRIDE;

  const REPLAY_KIND_NAME_TO_CODE = Object.freeze({
    buffer: REPLAY_KIND_BUFFER,
    texture: REPLAY_KIND_TEXTURE,
    sampler: REPLAY_KIND_SAMPLER,
    shaderModule: REPLAY_KIND_SHADER_MODULE,
    bindGroupLayout: REPLAY_KIND_BIND_GROUP_LAYOUT,
    pipelineLayout: REPLAY_KIND_PIPELINE_LAYOUT,
    renderPipeline: REPLAY_KIND_RENDER_PIPELINE,
    computePipeline: REPLAY_KIND_COMPUTE_PIPELINE,
    bindGroup: REPLAY_KIND_BIND_GROUP,
  });

  // opcode -> [resource kind, replay phase (1 = leaf resources ... 5 = bind groups), numeric kindCode]
  const REPLAY_CREATE_OPCODES = new Map([
    [OPCODES_LOCAL.CREATE_BUFFER, ['buffer', 1, REPLAY_KIND_BUFFER]],
    [OPCODES_LOCAL.CREATE_TEXTURE, ['texture', 1, REPLAY_KIND_TEXTURE]],
    [OPCODES_LOCAL.CREATE_TEXTURE2, ['texture', 1, REPLAY_KIND_TEXTURE]],
    [OPCODES_LOCAL.CREATE_SAMPLER, ['sampler', 1, REPLAY_KIND_SAMPLER]],
    [OPCODES_LOCAL.CREATE_SAMPLER2, ['sampler', 1, REPLAY_KIND_SAMPLER]],
    [OPCODES_LOCAL.CREATE_SHADER_MODULE, ['shaderModule', 1, REPLAY_KIND_SHADER_MODULE]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP_LAYOUT, ['bindGroupLayout', 2, REPLAY_KIND_BIND_GROUP_LAYOUT]],
    [OPCODES_LOCAL.CREATE_PIPELINE_LAYOUT, ['pipelineLayout', 3, REPLAY_KIND_PIPELINE_LAYOUT]],
    [OPCODES_LOCAL.CREATE_RENDER_PIPELINE, ['renderPipeline', 4, REPLAY_KIND_RENDER_PIPELINE]],
    [OPCODES_LOCAL.CREATE_RENDER_PIPELINE2, ['renderPipeline', 4, REPLAY_KIND_RENDER_PIPELINE]],
    [OPCODES_LOCAL.CREATE_COMPUTE_PIPELINE, ['computePipeline', 4, REPLAY_KIND_COMPUTE_PIPELINE]],
    [OPCODES_LOCAL.CREATE_COMPUTE_PIPELINE2, ['computePipeline', 4, REPLAY_KIND_COMPUTE_PIPELINE]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP, ['bindGroup', 5, REPLAY_KIND_BIND_GROUP]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP2, ['bindGroup', 5, REPLAY_KIND_BIND_GROUP]],
  ]);

  const REPLAY_RESOURCE_KINDS = Object.freeze([
    'buffer',
    'texture',
    'sampler',
    'shaderModule',
    'bindGroupLayout',
    'pipelineLayout',
    'renderPipeline',
    'computePipeline',
    'bindGroup',
  ]);

  function readU16LE(viewOrBytes, offset) {
    if (typeof viewOrBytes.getUint16 === 'function') {
      return viewOrBytes.getUint16(offset, true);
    }
    return viewOrBytes[offset] | (viewOrBytes[offset + 1] << 8);
  }

  function readU32LE(viewOrBytes, offset) {
    if (typeof viewOrBytes.getUint32 === 'function') {
      return viewOrBytes.getUint32(offset, true);
    }
    return (
      (viewOrBytes[offset] |
        (viewOrBytes[offset + 1] << 8) |
        (viewOrBytes[offset + 2] << 16) |
        (viewOrBytes[offset + 3] << 24)) >>>
      0
    );
  }

  function readU64LESafe(viewOrBytes, offset) {
    const lo = readU32LE(viewOrBytes, offset);
    const hi = readU32LE(viewOrBytes, offset + 4);
    return hi <= 0x1fffff ? hi * REPLAY_KEY_STRIDE + lo : Number.MAX_SAFE_INTEGER + 1;
  }

  /**
   * True when a buffer's usage flags represent a GPU-bindable COPY_DST buffer whose
   * CPU writes should be mirrored for device-loss recovery. Excludes non-COPY_DST buffers,
   * CPU-mappable readback/upload staging buffers (MAP_READ / MAP_WRITE), pure copy-only
   * staging buffers (COPY_SRC | COPY_DST), and pure QUERY_RESOLVE buffers.
   */
  function isShadowEligibleBufferUsage(usage) {
    return (
      (usage & BUFFER_USAGE_COPY_DST) !== 0 &&
      (usage & BUFFER_USAGE_STAGING_MAP) === 0 &&
      (usage & BUFFER_USAGE_GPU_BINDABLE) !== 0
    );
  }

  function makeReplayKey(kindCode, resourceId) {
    return kindCode * REPLAY_KEY_STRIDE + (resourceId >>> 0);
  }

  function makeReplayKeyForEntry(entry) {
    if (!entry) return undefined;
    if (typeof entry.key === 'number') return entry.key;
    const code =
      typeof entry.kindCode === 'number'
        ? entry.kindCode
        : REPLAY_KIND_NAME_TO_CODE[entry.kind];
    return code !== undefined ? makeReplayKey(code, entry.id) : `${entry.kind}:${entry.id}`;
  }

  function normalizeReplayKey(key) {
    if (typeof key === 'number') return key;
    if (typeof key === 'string') {
      const colon = key.indexOf(':');
      if (colon > 0 && colon + 1 < key.length) {
        const kindCode = REPLAY_KIND_NAME_TO_CODE[key.slice(0, colon)];
        if (kindCode !== undefined) {
          const id = Number(key.slice(colon + 1));
          if (Number.isInteger(id) && id >= 0 && id <= 0xffffffff) {
            return kindCode * REPLAY_KEY_STRIDE + id;
          }
        }
      }
    }
    return key;
  }

  function isReplayBufferKey(key) {
    return (
      typeof key === 'number' &&
      key >= REPLAY_BUFFER_KEY_BASE &&
      key < REPLAY_BUFFER_KEY_LIMIT
    );
  }

  /**
   * Numeric-keyed replay log Map (`kindCode * 2^32 + id -> entry`) with transparent
   * legacy `'kind:id'` string-key normalization and automatic `_bufferReplayMeta` coherence.
   */
  class ReplayLogMap extends Map {
    constructor(bufferMetaMap) {
      super();
      this._bufferMeta = bufferMetaMap || null;
    }

    get(key) {
      return super.get(typeof key === 'number' ? key : normalizeReplayKey(key));
    }

    has(key) {
      return super.has(typeof key === 'number' ? key : normalizeReplayKey(key));
    }

    set(key, value) {
      const nk = typeof key === 'number' ? key : normalizeReplayKey(key);
      if (this._bufferMeta && isReplayBufferKey(nk)) {
        const bufId = nk - REPLAY_BUFFER_KEY_BASE;
        if (this._bufferMeta.has(bufId)) {
          this._bufferMeta.delete(bufId);
        }
      }
      return super.set(nk, value);
    }

    delete(key) {
      const nk = typeof key === 'number' ? key : normalizeReplayKey(key);
      if (this._bufferMeta && isReplayBufferKey(nk)) {
        this._bufferMeta.delete(nk - REPLAY_BUFFER_KEY_BASE);
      }
      return super.delete(nk);
    }

    clear() {
      if (this._bufferMeta) {
        this._bufferMeta.clear();
      }
      super.clear();
    }
  }

  function createReplayLogMap(bufferMetaMap) {
    return new ReplayLogMap(bufferMetaMap);
  }

  function clearReplayLog(processor) {
    if (processor._replayLog) processor._replayLog.clear();
    if (processor._bufferReplayMeta) processor._bufferReplayMeta.clear();
    if (processor._replayBindGroupKeys) processor._replayBindGroupKeys.clear();
    if (processor._replayKeysById) processor._replayKeysById.clear();
    if (processor._replayBindGroupDeps) processor._replayBindGroupDeps.clear();
    if (processor._replayDepToBindGroups) processor._replayDepToBindGroups.clear();
    processor._replayBindGroupTailId = undefined;
    processor._replayBindGroupBytes = 0;
    processor._replayLogBytes = 0;
    if (processor._replayAsyncDeltaKeys) processor._replayAsyncDeltaKeys.clear();
    if (processor._replayAsyncDestroyedIds) processor._replayAsyncDestroyedIds.clear();
    if (processor._replayAsyncShadowIds) processor._replayAsyncShadowIds.clear();
    if (typeof processor._clearShadowBuffers === 'function') processor._clearShadowBuffers();
  }

  function deleteOneReplayEntry(processor, key) {
    const entry = processor._replayLog.get(key);
    if (entry) {
      processor._replayLog.delete(key);
      const bytes = entry.payload.byteLength;
      processor._replayLogBytes = Math.max(0, processor._replayLogBytes - bytes);
      if (entry.kind === 'bindGroup') {
        processor._replayBindGroupBytes = Math.max(
          0,
          (processor._replayBindGroupBytes || 0) - bytes
        );
      }
    }
    if (processor._replayAsyncActive && !processor._replayingResources) {
      processor._replayAsyncDeltaKeys.delete(key);
    }
  }

  function forgetReplayEntriesById(processor, id) {
    const idx = processor._replayKeysById;
    if (idx) {
      const stored = idx.get(id);
      if (stored !== undefined) {
        idx.delete(id);
        if (typeof stored === 'number' || typeof stored === 'string') {
          deleteOneReplayEntry(processor, stored);
        } else {
          for (const key of stored) {
            deleteOneReplayEntry(processor, key);
          }
        }
      }
    } else {
      for (let kindCode = 1; kindCode <= REPLAY_KIND_COUNT; kindCode += 1) {
        deleteOneReplayEntry(processor, makeReplayKey(kindCode, id));
      }
    }
    if (processor._bufferReplayMeta) {
      processor._bufferReplayMeta.delete(id);
    }
  }

  function recordBufferReplayMeta(processor, id, view, payloadOffset, payloadBytes, entry) {
    if (payloadBytes < 16) return;
    const usage = readU32LE(view, payloadOffset + 4);
    const byteSize = readU64LESafe(view, payloadOffset + 8);
    if (!processor._bufferReplayMeta) {
      processor._bufferReplayMeta = new Map();
    }
    processor._bufferReplayMeta.set(id, {
      usage,
      byteSize,
      entry,
      shadowEligible: isShadowEligibleBufferUsage(usage),
    });
  }

  function recordShadowBufferWrite(processor, view, payloadOffset, payloadBytes) {
    if (
      !processor._resourceReplayEnabled ||
      !processor._shadowBufferReplayEnabled ||
      processor._replayingResources ||
      !processor.replayShadows ||
      payloadBytes < 16 ||
      !view
    ) {
      return;
    }
    const id = readU32LE(view, payloadOffset);
    const dstOffset = readU32LE(view, payloadOffset + 4);
    const dataLen = readU32LE(view, payloadOffset + 8);
    if (dataLen === 0 || 16 + dataLen > payloadBytes) {
      return;
    }

    let meta = processor._bufferReplayMeta ? processor._bufferReplayMeta.get(id) : undefined;
    if (meta === undefined) {
      // Fallback for callers that populated _replayLog directly without recordReplayPacket.
      const created = processor._replayLog
        ? processor._replayLog.get(makeReplayKey(REPLAY_KIND_BUFFER, id))
        : undefined;
      if (!created || !created.payload || created.payload.byteLength < 16) {
        return;
      }
      const usage = readU32LE(created.payload, 4);
      const byteSize = readU64LESafe(created.payload, 8);
      meta = {
        usage,
        byteSize,
        entry: created,
        shadowEligible: isShadowEligibleBufferUsage(usage),
      };
      if (processor._bufferReplayMeta) {
        processor._bufferReplayMeta.set(id, meta);
      }
    }

    const byteSize = meta.byteSize;
    if (
      !meta.shadowEligible ||
      !Number.isSafeInteger(byteSize) ||
      byteSize < 4 ||
      dstOffset >= byteSize
    ) {
      return;
    }
    if (
      byteSize > processor._shadowBufferMaxBytes ||
      byteSize > processor._shadowBufferTotalMaxBytes
    ) {
      if (
        typeof processor.replayShadows.has === 'function' &&
        processor.replayShadows.has(id) &&
        typeof processor._dropShadowBuffer === 'function'
      ) {
        processor._dropShadowBuffer(id);
      }
      return;
    }
    const srcBuffer = view.buffer;
    const srcByteOffset = (view.byteOffset || 0) + payloadOffset + 16;
    const maxCopy = byteSize - dstOffset;
    const copyLen = dataLen <= maxCopy ? dataLen : maxCopy;
    if (copyLen <= 0 || !srcBuffer || srcByteOffset + copyLen > srcBuffer.byteLength) {
      return;
    }

    const bytesBefore = processor._shadowBufferBytes;
    const recorded =
      typeof processor.replayShadows.recordWriteView === 'function'
        ? processor.replayShadows.recordWriteView(
            id,
            dstOffset,
            byteSize,
            srcBuffer,
            srcByteOffset,
            dataLen
          )
        : processor.replayShadows.recordWrite(
            id,
            dstOffset,
            new Uint8Array(srcBuffer, srcByteOffset, dataLen),
            byteSize
          );

    if (!recorded) {
      return;
    }
    if (processor._replayAsyncActive && !processor._replayingResources) {
      processor._replayAsyncShadowIds.add(id);
    }

    const deltaBytes = processor._shadowBufferBytes - bytesBefore;
    if (
      deltaBytes > 0 &&
      processor.memoryPressure &&
      typeof processor.memoryPressure.notifyAllocation === 'function'
    ) {
      processor.memoryPressure.notifyAllocation(deltaBytes);
    }
  }

  function hasAnyLiveReplayEntryForId(processor, id) {
    if (processor._replayKeysById) {
      return processor._replayKeysById.has(id);
    }
    for (let kindCode = 1; kindCode <= REPLAY_KIND_COUNT; kindCode += 1) {
      if (processor._replayLog.has(makeReplayKey(kindCode, id))) {
        return true;
      }
    }
    return false;
  }

  const api = Object.freeze({
    BUFFER_USAGE_MAP_READ,
    BUFFER_USAGE_MAP_WRITE,
    BUFFER_USAGE_COPY_SRC,
    BUFFER_USAGE_COPY_DST,
    BUFFER_USAGE_INDEX,
    BUFFER_USAGE_VERTEX,
    BUFFER_USAGE_UNIFORM,
    BUFFER_USAGE_STORAGE,
    BUFFER_USAGE_INDIRECT,
    BUFFER_USAGE_QUERY_RESOLVE,
    BUFFER_USAGE_STAGING_MAP,
    BUFFER_USAGE_GPU_BINDABLE,
    REPLAY_KEY_STRIDE,
    REPLAY_KIND_BUFFER,
    REPLAY_KIND_TEXTURE,
    REPLAY_KIND_SAMPLER,
    REPLAY_KIND_SHADER_MODULE,
    REPLAY_KIND_BIND_GROUP_LAYOUT,
    REPLAY_KIND_PIPELINE_LAYOUT,
    REPLAY_KIND_RENDER_PIPELINE,
    REPLAY_KIND_COMPUTE_PIPELINE,
    REPLAY_KIND_BIND_GROUP,
    REPLAY_KIND_COUNT,
    REPLAY_KIND_NAME_TO_CODE,
    REPLAY_CREATE_OPCODES,
    REPLAY_RESOURCE_KINDS,
    ReplayLogMap,
    createReplayLogMap,
    readU16LE,
    readU32LE,
    readU64LESafe,
    isShadowEligibleBufferUsage,
    makeReplayKey,
    makeReplayKeyForEntry,
    normalizeReplayKey,
    isReplayBufferKey,
    clearReplayLog,
    forgetReplayEntriesById,
    recordBufferReplayMeta,
    recordShadowBufferWrite,
    hasAnyLiveReplayEntryForId,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuReplayLog = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
