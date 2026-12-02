'use strict';

(function (root) {
  // Binary GPU command stream frame recorder & .pg6trace exporter.
  // Packet framing contract: runtime/abi/playgta6_abi.h & docs/gpu_commands.md.
  // Exported .pg6trace byte streams are directly consumable by tools/gpu_trace.py.

  const ABI_VERSION = 1;
  const PACKET_HEADER_BYTES = 8;
  const WRITE_TEXTURE_HEADER_BYTES = 48;
  const DEFAULT_START_FRAME = 0;
  const DEFAULT_MAX_FRAMES = 60;
  const DEFAULT_MAX_BYTES = 16 * 1024 * 1024;
  const DEFAULT_MAX_RECORDED_BYTES = DEFAULT_MAX_BYTES;
  const DEFAULT_SKIP_WRITE_TEXTURE_ABOVE_BYTES = 0;
  const DEFAULT_SPIKE_BUDGET_MS = 33.333;
  const DEFAULT_SPIKE_MAX_SNAPSHOTS = 4;
  const MAX_SKIPPED_UPLOAD_METADATA_ENTRIES = 256;
  const MAX_REPLAY_ERROR_ENTRIES = 256;
  const FRAME_CAPTURE_SCHEMA = 'playgta6-frame-capture';
  const FRAME_CAPTURE_SCHEMA_VERSION = 1;
  const EMPTY_UINT8 = new Uint8Array(0);

  // Frozen zero-allocation return singletons for inactive bypass / no-op paths.
  const EMPTY_CHUNK_RESULT = Object.freeze({
    recordedBytes: 0,
    packetsParsed: 0,
    completedFrames: 0,
    droppedFrames: 0,
    skippedLargeUploadPackets: 0,
    skippedLargeUploadBytes: 0,
  });

  const EMPTY_END_FRAME_RESULT = Object.freeze({
    spiked: false,
    captured: false,
    dropped: false,
    evictedFrames: 0,
    frameDurationMs: 0,
    byteLength: 0,
    packetCount: 0,
  });

  const OPCODES = Object.freeze({
    NOP: 0,
    BEGIN_FRAME: 1,
    CLEAR_COLOR: 2,
    CREATE_BUFFER: 3,
    WRITE_BUFFER: 4,
    CREATE_SHADER_MODULE: 5,
    DRAW: 6,
    PRESENT: 7,
    CREATE_RENDER_PIPELINE: 8,
    SET_PIPELINE: 9,
    SET_VERTEX_BUFFER: 10,
    DESTROY_RESOURCE: 11,
    CREATE_TEXTURE: 12,
    WRITE_TEXTURE: 13,
    CREATE_SAMPLER: 14,
    CREATE_BIND_GROUP: 15,
    SET_BIND_GROUP: 16,
    SET_INDEX_BUFFER: 17,
    DRAW_INDEXED: 18,
    CREATE_COMPUTE_PIPELINE: 19,
    SET_COMPUTE_PIPELINE: 20,
    DISPATCH_COMPUTE: 21,
    CREATE_BIND_GROUP_LAYOUT: 22,
    CREATE_PIPELINE_LAYOUT: 23,
    CREATE_RENDER_PIPELINE2: 24,
    CREATE_COMPUTE_PIPELINE2: 25,
    BEGIN_RENDER_PASS: 26,
    END_RENDER_PASS: 27,
    SET_VIEWPORT: 28,
    SET_SCISSOR_RECT: 29,
    SET_BLEND_CONSTANT: 30,
    SET_STENCIL_REFERENCE: 31,
    CREATE_BIND_GROUP2: 32,
    SET_BIND_GROUP2: 33,
    CREATE_SAMPLER2: 34,
    CREATE_TEXTURE2: 35,
    DRAW_INDIRECT: 36,
    DRAW_INDEXED_INDIRECT: 37,
    DISPATCH_INDIRECT: 38,
    READBACK_BUFFER: 39,
    READBACK_TEXTURE: 40,
  });

  // Canonical opcode names matching runtime/abi/playgta6_abi.h and tools/gpu_trace.py.
  const OPCODE_NAMES = Object.freeze({
    0: 'Nop',
    1: 'BeginFrame',
    2: 'ClearColor',
    3: 'CreateBuffer',
    4: 'WriteBuffer',
    5: 'CreateShaderModule',
    6: 'Draw',
    7: 'Present',
    8: 'CreateRenderPipeline',
    9: 'SetPipeline',
    10: 'SetVertexBuffer',
    11: 'DestroyResource',
    12: 'CreateTexture',
    13: 'WriteTexture',
    14: 'CreateSampler',
    15: 'CreateBindGroup',
    16: 'SetBindGroup',
    17: 'SetIndexBuffer',
    18: 'DrawIndexed',
    19: 'CreateComputePipeline',
    20: 'SetComputePipeline',
    21: 'DispatchCompute',
    22: 'CreateBindGroupLayout',
    23: 'CreatePipelineLayout',
    24: 'CreateRenderPipeline2',
    25: 'CreateComputePipeline2',
    26: 'BeginRenderPass',
    27: 'EndRenderPass',
    28: 'SetViewport',
    29: 'SetScissorRect',
    30: 'SetBlendConstant',
    31: 'SetStencilReference',
    32: 'CreateBindGroup2',
    33: 'SetBindGroup2',
    34: 'CreateSampler2',
    35: 'CreateTexture2',
    36: 'DrawIndirect',
    37: 'DrawIndexedIndirect',
    38: 'DispatchIndirect',
    39: 'ReadbackBuffer',
    40: 'ReadbackTexture',
  });

  const OPCODE_NAME_ARRAY = Object.freeze([
    'Nop',
    'BeginFrame',
    'ClearColor',
    'CreateBuffer',
    'WriteBuffer',
    'CreateShaderModule',
    'Draw',
    'Present',
    'CreateRenderPipeline',
    'SetPipeline',
    'SetVertexBuffer',
    'DestroyResource',
    'CreateTexture',
    'WriteTexture',
    'CreateSampler',
    'CreateBindGroup',
    'SetBindGroup',
    'SetIndexBuffer',
    'DrawIndexed',
    'CreateComputePipeline',
    'SetComputePipeline',
    'DispatchCompute',
    'CreateBindGroupLayout',
    'CreatePipelineLayout',
    'CreateRenderPipeline2',
    'CreateComputePipeline2',
    'BeginRenderPass',
    'EndRenderPass',
    'SetViewport',
    'SetScissorRect',
    'SetBlendConstant',
    'SetStencilReference',
    'CreateBindGroup2',
    'SetBindGroup2',
    'CreateSampler2',
    'CreateTexture2',
    'DrawIndirect',
    'DrawIndexedIndirect',
    'DispatchIndirect',
    'ReadbackBuffer',
    'ReadbackTexture',
  ]);
  const KNOWN_OPCODE_COUNT = OPCODE_NAME_ARRAY.length;
  const SPIKE_STAGING_INITIAL_BYTES = 65536;

  function getOpcodeName(opcode) {
    if (typeof opcode === 'number' && (opcode | 0) === opcode && opcode >= 0 && opcode < KNOWN_OPCODE_COUNT) {
      return OPCODE_NAME_ARRAY[opcode];
    }
    return `Unknown(${opcode})`;
  }

  function readU16LE(buf, offset) {
    return buf[offset] | (buf[offset + 1] << 8);
  }

  function readU32LE(buf, offset) {
    return (
      (buf[offset] |
        (buf[offset + 1] << 8) |
        (buf[offset + 2] << 16) |
        (buf[offset + 3] << 24)) >>>
      0
    );
  }

  function fillChunkResult(
    out,
    recordedBytes,
    packetsParsed,
    completedFrames,
    droppedFrames,
    skippedLargeUploadPackets,
    skippedLargeUploadBytes
  ) {
    if (out && typeof out === 'object') {
      out.recordedBytes = recordedBytes;
      out.packetsParsed = packetsParsed;
      out.completedFrames = completedFrames;
      out.droppedFrames = droppedFrames;
      out.skippedLargeUploadPackets = skippedLargeUploadPackets;
      out.skippedLargeUploadBytes = skippedLargeUploadBytes;
      return out;
    }
    return {
      recordedBytes,
      packetsParsed,
      completedFrames,
      droppedFrames,
      skippedLargeUploadPackets,
      skippedLargeUploadBytes,
    };
  }

  function fillEndFrameResult(
    out,
    spiked,
    captured,
    dropped,
    evictedFrames,
    frameDurationMs,
    byteLength,
    packetCount
  ) {
    if (out && typeof out === 'object') {
      out.spiked = spiked;
      out.captured = captured;
      out.dropped = dropped;
      out.evictedFrames = evictedFrames;
      out.frameDurationMs = frameDurationMs;
      out.byteLength = byteLength;
      out.packetCount = packetCount;
      return out;
    }
    return {
      spiked,
      captured,
      dropped,
      evictedFrames,
      frameDurationMs,
      byteLength,
      packetCount,
    };
  }

  function isArrayBufferObject(input) {
    if (input instanceof ArrayBuffer) {
      return true;
    }
    return (
      input !== null &&
      typeof input === 'object' &&
      Object.prototype.toString.call(input) === '[object ArrayBuffer]'
    );
  }

  function isSharedArrayBufferObject(input) {
    if (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer) {
      return true;
    }
    return (
      input !== null &&
      typeof input === 'object' &&
      Object.prototype.toString.call(input) === '[object SharedArrayBuffer]'
    );
  }

  // Node 20 + Node 24 + browser compatible detached ArrayBuffer check (never relies
  // solely on ArrayBuffer.prototype.detached which was added in Node 21 / V8 11.8).
  function isArrayBufferDetached(ab) {
    if (!ab || typeof ab !== 'object') {
      return false;
    }
    if (typeof ab.detached === 'boolean') {
      return ab.detached;
    }
    if (isSharedArrayBufferObject(ab)) {
      return false;
    }
    try {
      if (ab.byteLength > 0) {
        return false;
      }
      new Uint8Array(ab);
      return false;
    } catch (_) {
      return true;
    }
  }

  function safeByteLength(input) {
    if (!input || typeof input !== 'object') {
      return 0;
    }
    // Fast path for non-detached Uint8Array (zero-alloc, no try/catch).
    if (input instanceof Uint8Array) {
      return input.byteLength;
    }
    if (ArrayBuffer.isView(input)) {
      if (isArrayBufferDetached(input.buffer)) {
        return 0;
      }
      try {
        return input.byteLength;
      } catch (_) {
        return 0;
      }
    }
    if (isArrayBufferObject(input)) {
      if (isArrayBufferDetached(input)) {
        return 0;
      }
      return input.byteLength;
    }
    if (isSharedArrayBufferObject(input)) {
      return input.byteLength;
    }
    return typeof input.byteLength === 'number' && input.byteLength > 0 ? input.byteLength : 0;
  }

  function isBinaryInput(input) {
    if (
      input instanceof Uint8Array ||
      ArrayBuffer.isView(input) ||
      isArrayBufferObject(input) ||
      isSharedArrayBufferObject(input)
    ) {
      return true;
    }
    return false;
  }

  function toUint8Array(input, caller = 'GpuFrameRecorder.recordChunk') {
    if (input instanceof Uint8Array) {
      if (input.byteLength === 0) {
        return EMPTY_UINT8;
      }
      return input;
    }
    if (ArrayBuffer.isView(input)) {
      if (isArrayBufferDetached(input.buffer)) {
        return EMPTY_UINT8;
      }
      try {
        const len = input.byteLength;
        if (len === 0) {
          return EMPTY_UINT8;
        }
        return new Uint8Array(input.buffer, input.byteOffset, len);
      } catch (_) {
        return EMPTY_UINT8;
      }
    }
    if (isArrayBufferObject(input)) {
      if (isArrayBufferDetached(input)) {
        return EMPTY_UINT8;
      }
      if (input.byteLength === 0) {
        return EMPTY_UINT8;
      }
      try {
        return new Uint8Array(input);
      } catch (_) {
        return EMPTY_UINT8;
      }
    }
    if (isSharedArrayBufferObject(input)) {
      if (input.byteLength === 0) {
        return EMPTY_UINT8;
      }
      return new Uint8Array(input);
    }
    throw new TypeError(
      `${caller} expects a Uint8Array, ArrayBufferView, ArrayBuffer, or SharedArrayBuffer`
    );
  }

  function copyBytes(view) {
    const copy = new Uint8Array(view.byteLength);
    copy.set(view);
    return copy;
  }

  function concatChunks(chunks, totalBytes) {
    const out = new Uint8Array(totalBytes);
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      out.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
    return out;
  }

  function cloneCounts(counts) {
    const out = {};
    const keys = Object.keys(counts);
    for (let i = 0; i < keys.length; i++) {
      out[keys[i]] = counts[keys[i]];
    }
    return out;
  }

  function resolveMaxBytesOption(opts, fallback) {
    const hasMaxBytes = opts.maxBytes !== undefined;
    const hasMaxRecordedBytes = opts.maxRecordedBytes !== undefined;
    if (hasMaxBytes) {
      if (!Number.isInteger(opts.maxBytes) || opts.maxBytes < 1) {
        throw new RangeError(`maxBytes must be a positive integer, got ${opts.maxBytes}`);
      }
    }
    if (hasMaxRecordedBytes) {
      if (!Number.isInteger(opts.maxRecordedBytes) || opts.maxRecordedBytes < 1) {
        throw new RangeError(
          `maxRecordedBytes must be a positive integer, got ${opts.maxRecordedBytes}`
        );
      }
    }
    if (hasMaxBytes && hasMaxRecordedBytes) {
      return Math.min(opts.maxBytes, opts.maxRecordedBytes);
    }
    if (hasMaxRecordedBytes) {
      return opts.maxRecordedBytes;
    }
    if (hasMaxBytes) {
      return opts.maxBytes;
    }
    return fallback;
  }

  function resolveSkipWriteTextureAboveBytesOption(opts, fallback) {
    const hasPrimary = opts.skipWriteTextureAboveBytes !== undefined;
    const hasAlias = opts.skipLargeWriteTextureBytes !== undefined;
    if (hasPrimary) {
      if (
        !Number.isInteger(opts.skipWriteTextureAboveBytes) ||
        opts.skipWriteTextureAboveBytes < 0
      ) {
        throw new RangeError(
          `skipWriteTextureAboveBytes must be a non-negative integer, got ${opts.skipWriteTextureAboveBytes}`
        );
      }
    }
    if (hasAlias) {
      if (
        !Number.isInteger(opts.skipLargeWriteTextureBytes) ||
        opts.skipLargeWriteTextureBytes < 0
      ) {
        throw new RangeError(
          `skipLargeWriteTextureBytes must be a non-negative integer, got ${opts.skipLargeWriteTextureBytes}`
        );
      }
    }
    if (hasPrimary) {
      return opts.skipWriteTextureAboveBytes;
    }
    if (hasAlias) {
      return opts.skipLargeWriteTextureBytes;
    }
    return fallback;
  }

  function parseWriteTextureMetadata(buf, payloadOffset, payloadBytes, packetBytes, frameSequence) {
    const texelBytes =
      payloadBytes > WRITE_TEXTURE_HEADER_BYTES ? payloadBytes - WRITE_TEXTURE_HEADER_BYTES : 0;
    return {
      frameSequence,
      textureId: readU32LE(buf, payloadOffset),
      mipLevel: readU32LE(buf, payloadOffset + 4),
      width: readU32LE(buf, payloadOffset + 20),
      height: readU32LE(buf, payloadOffset + 24),
      depthOrArrayLayers: readU32LE(buf, payloadOffset + 28),
      bytesPerRow: readU32LE(buf, payloadOffset + 32),
      rowsPerImage: readU32LE(buf, payloadOffset + 36),
      dataLen: readU32LE(buf, payloadOffset + 40),
      texelBytes,
      packetBytes,
    };
  }

  function cloneSkippedLargeUploads(entries) {
    const out = new Array(entries.length);
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      out[i] = {
        frameSequence: e.frameSequence,
        textureId: e.textureId,
        mipLevel: e.mipLevel,
        width: e.width,
        height: e.height,
        depthOrArrayLayers: e.depthOrArrayLayers,
        bytesPerRow: e.bytesPerRow,
        rowsPerImage: e.rowsPerImage,
        dataLen: e.dataLen,
        texelBytes: e.texelBytes,
        packetBytes: e.packetBytes,
      };
    }
    return out;
  }

  /**
   * Bounded ring-buffered in-browser GPU command stream frame recorder.
   *
   * Parses raw `playgta6::GpuPacketHeader` (`<HHI`: opcode, flags, payload_bytes)
   * packets across arbitrarily chunked buffers, groups complete frames delimited by
   * `BeginFrame` (1) .. `Present` (7), evicts oldest frames when `maxFrames` or
   * `maxBytes`/`maxRecordedBytes` caps are exceeded, optionally skips oversized
   * `WriteTexture` payloads above `skipWriteTextureAboveBytes` (recording metadata
   * and counters instead), and exports `.pg6trace` byte blobs compatible with
   * `tools/gpu_trace.py`.
   */
  class GpuFrameRecorder {
    static ABI_VERSION = ABI_VERSION;
    static PACKET_HEADER_BYTES = PACKET_HEADER_BYTES;
    static WRITE_TEXTURE_HEADER_BYTES = WRITE_TEXTURE_HEADER_BYTES;
    static DEFAULT_START_FRAME = DEFAULT_START_FRAME;
    static DEFAULT_MAX_FRAMES = DEFAULT_MAX_FRAMES;
    static DEFAULT_MAX_BYTES = DEFAULT_MAX_BYTES;
    static DEFAULT_MAX_RECORDED_BYTES = DEFAULT_MAX_RECORDED_BYTES;
    static DEFAULT_SKIP_WRITE_TEXTURE_ABOVE_BYTES = DEFAULT_SKIP_WRITE_TEXTURE_ABOVE_BYTES;
    static DEFAULT_SPIKE_BUDGET_MS = DEFAULT_SPIKE_BUDGET_MS;
    static DEFAULT_SPIKE_MAX_SNAPSHOTS = DEFAULT_SPIKE_MAX_SNAPSHOTS;
    static OPCODES = OPCODES;
    static OPCODE_NAMES = OPCODE_NAMES;

    constructor(options = {}) {
      const opts = options || {};
      const maxFrames = opts.maxFrames !== undefined ? opts.maxFrames : DEFAULT_MAX_FRAMES;
      const maxBytes = resolveMaxBytesOption(opts, DEFAULT_MAX_BYTES);
      const startFrame = opts.startFrame !== undefined ? opts.startFrame : DEFAULT_START_FRAME;
      const autoStart = opts.autoStart !== undefined ? Boolean(opts.autoStart) : false;
      const stopOnBudget =
        opts.stopOnBudget !== undefined
          ? Boolean(opts.stopOnBudget)
          : opts.startFrame !== undefined;
      const skipWriteTextureAboveBytes = resolveSkipWriteTextureAboveBytesOption(
        opts,
        DEFAULT_SKIP_WRITE_TEXTURE_ABOVE_BYTES
      );

      if (!Number.isInteger(maxFrames) || maxFrames < 1) {
        throw new RangeError(`maxFrames must be a positive integer, got ${maxFrames}`);
      }
      if (!Number.isInteger(startFrame) || startFrame < 0) {
        throw new RangeError(`startFrame must be a non-negative integer, got ${startFrame}`);
      }
      if (opts.now !== undefined && typeof opts.now !== 'function') {
        throw new TypeError('GpuFrameRecorder option now must be a function');
      }

      this._now = opts.now || defaultNowMs;
      this._maxFrames = maxFrames;
      this._maxBytes = maxBytes;
      this._startFrame = startFrame;
      this._stopOnBudget = stopOnBudget;
      this._skipWriteTextureAboveBytes = skipWriteTextureAboveBytes;
      this._recording = autoStart;

      this._frames = [];
      this._frameHead = 0;
      this._totalBytes = 0;
      this._peakRecordedBytes = 0;
      this._totalPackets = 0;
      this._opcodeCounts = {};
      this._evictedFrames = 0;
      this._droppedFrames = 0;
      this._droppedRingPackets = 0;
      this._droppedBudgetFrames = 0;
      this._budgetReached = false;
      this._capturedFrames = 0;
      this._observedFrames = 0;
      this._skippedFrames = 0;
      this._skippedLargeUploadPackets = 0;
      this._skippedLargeUploadBytes = 0;
      this._skippedLargeUploads = [];
      this._nextFrameSeq = 0;

      this._activeFrame = null;
      this._pendingChunks = [];
      this._pendingBytes = 0;
      this._pendingNeededBytes = PACKET_HEADER_BYTES;
      this._skipBytesRemaining = 0;
      this._ingestResult = { completed: 0, dropped: 0 };

      // W325: zero-overhead inactive bypass & 30 FPS frame-spike auto-snapshot trigger.
      // Pre-allocated reusable staging state & typed buffers eliminate per-frame GC churn.
      this._spikeTriggerEnabled = false;
      this._spikeBudgetMs = DEFAULT_SPIKE_BUDGET_MS;
      this._spikeMaxSnapshots = DEFAULT_SPIKE_MAX_SNAPSHOTS;
      this._spikeFrameActive = false;
      this._spikeFrameStartMs = 0;
      this._spikeStagingBuf = null;
      this._spikeKnownOpcodeCounts = new Int32Array(KNOWN_OPCODE_COUNT);
      this._spikeUnknownOpcodeCounts = null;
      this._spikeSkippedLargeUploads = [];
      this._spikeStaging = {
        active: false,
        oversized: false,
        byteLength: 0,
        packetCount: 0,
        skippedLargeUploadPackets: 0,
        skippedLargeUploadBytes: 0,
      };
      this._spikePendingChunks = [];
      this._spikePendingBytes = 0;
      this._spikePendingNeededBytes = PACKET_HEADER_BYTES;
      this._spikeSkipBytesRemaining = 0;
      this._spikeSnapshotsCaptured = 0;
      this._lastSpikeFrameMs = 0;
      this._bypassedPackets = 0;
      this._interceptors = new Set();
      this._destroyed = false;
    }

    _resetSpikeStaging(releaseBuffer = false) {
      this._spikeFrameActive = false;
      this._spikeFrameStartMs = 0;
      this._spikeStaging.active = false;
      this._spikeStaging.oversized = false;
      this._spikeStaging.byteLength = 0;
      this._spikeStaging.packetCount = 0;
      this._spikeStaging.skippedLargeUploadPackets = 0;
      this._spikeStaging.skippedLargeUploadBytes = 0;
      this._spikeKnownOpcodeCounts.fill(0);
      this._spikeUnknownOpcodeCounts = null;
      this._spikeSkippedLargeUploads.length = 0;
      this._spikePendingChunks.length = 0;
      this._spikePendingBytes = 0;
      this._spikePendingNeededBytes = PACKET_HEADER_BYTES;
      this._spikeSkipBytesRemaining = 0;
      if (releaseBuffer) {
        this._spikeStagingBuf = null;
      }
    }

    _ensureSpikeStagingCapacity(requiredBytes) {
      if (requiredBytes > this._maxBytes) {
        return false;
      }
      const existing = this._spikeStagingBuf;
      if (existing !== null && existing.byteLength >= requiredBytes) {
        return true;
      }
      let nextCap =
        existing !== null
          ? existing.byteLength
          : Math.min(SPIKE_STAGING_INITIAL_BYTES, this._maxBytes);
      if (nextCap < 64) {
        nextCap = Math.min(64, this._maxBytes);
      }
      while (nextCap < requiredBytes) {
        nextCap *= 2;
      }
      if (nextCap > this._maxBytes) {
        nextCap = this._maxBytes;
      }
      const grown = new Uint8Array(nextCap);
      if (existing !== null && this._spikeStaging.byteLength > 0) {
        grown.set(existing.subarray(0, this._spikeStaging.byteLength), 0);
      }
      this._spikeStagingBuf = grown;
      return true;
    }

    _appendSpikeBytes(buf, start, end) {
      const byteLen = end - start;
      if (byteLen <= 0) {
        return true;
      }
      const staging = this._spikeStaging;
      const nextLen = staging.byteLength + byteLen;
      if (!this._ensureSpikeStagingCapacity(nextLen)) {
        return false;
      }
      const srcSlice =
        start === 0 && end === buf.byteLength ? buf : buf.subarray(start, end);
      this._spikeStagingBuf.set(srcSlice, staging.byteLength);
      staging.byteLength = nextLen;
      return true;
    }

    _resetPartialState(releaseSpikeBuffer = false) {
      this._activeFrame = null;
      this._pendingChunks.length = 0;
      this._pendingBytes = 0;
      this._pendingNeededBytes = PACKET_HEADER_BYTES;
      this._skipBytesRemaining = 0;
      this._resetSpikeStaging(releaseSpikeBuffer);
    }

    _shouldSkipLargeWriteTexture(opcode, payloadBytes) {
      if (this._skipWriteTextureAboveBytes <= 0 || opcode !== OPCODES.WRITE_TEXTURE) {
        return false;
      }
      if (payloadBytes <= WRITE_TEXTURE_HEADER_BYTES) {
        return false;
      }
      return payloadBytes - WRITE_TEXTURE_HEADER_BYTES > this._skipWriteTextureAboveBytes;
    }

    _recordSkippedLargeWriteTexture(view, payloadOffset, payloadBytes, packetLen) {
      if (!this._activeFrame || this._activeFrame.skip) {
        return false;
      }
      this._skippedLargeUploadPackets += 1;
      this._skippedLargeUploadBytes += packetLen;
      this._activeFrame.skippedLargeUploadPackets += 1;
      this._activeFrame.skippedLargeUploadBytes += packetLen;
      if (this._skippedLargeUploads.length < MAX_SKIPPED_UPLOAD_METADATA_ENTRIES) {
        this._skippedLargeUploads.push(
          parseWriteTextureMetadata(view, payloadOffset, payloadBytes, packetLen, this._nextFrameSeq)
        );
      }
      return true;
    }

    _retainedFrameCount() {
      return this._frames.length - this._frameHead;
    }

    _triggerBudgetStop() {
      this._budgetReached = true;
      this._droppedBudgetFrames += 1;
      this._droppedFrames += 1;
      this._recording = false;
      this._resetPartialState();
    }

    start() {
      if (this._destroyed) {
        return this;
      }
      this._recording = true;
      return this;
    }

    /**
     * Starts a bounded capture session with optional frame-window, byte-budget,
     * and large-upload filter controls (`startFrame`, `maxFrames`, `maxBytes` /
     * `maxRecordedBytes`, `skipWriteTextureAboveBytes`). By default stops cleanly
     * once `maxFrames` or `maxBytes` would be exceeded (`stopOnBudget: true`) and
     * clears prior captured frames (`clear: true`).
     *
     * @param {{
     *   startFrame?: number,
     *   maxFrames?: number,
     *   maxBytes?: number,
     *   maxRecordedBytes?: number,
     *   skipWriteTextureAboveBytes?: number,
     *   skipLargeWriteTextureBytes?: number,
     *   stopOnBudget?: boolean,
     *   clear?: boolean
     * }} [options]
     */
    startCapture(options = {}) {
      if (this._destroyed) {
        return this;
      }
      const opts = options || {};
      const nextStartFrame =
        opts.startFrame !== undefined ? opts.startFrame : this._startFrame;
      const nextMaxFrames =
        opts.maxFrames !== undefined ? opts.maxFrames : this._maxFrames;
      const nextMaxBytes = resolveMaxBytesOption(opts, this._maxBytes);
      const nextSkipWriteTextureAboveBytes = resolveSkipWriteTextureAboveBytesOption(
        opts,
        this._skipWriteTextureAboveBytes
      );
      const nextStopOnBudget =
        opts.stopOnBudget !== undefined ? Boolean(opts.stopOnBudget) : true;
      const shouldClear = opts.clear !== undefined ? Boolean(opts.clear) : true;

      if (!Number.isInteger(nextStartFrame) || nextStartFrame < 0) {
        throw new RangeError(
          `startFrame must be a non-negative integer, got ${nextStartFrame}`
        );
      }
      if (!Number.isInteger(nextMaxFrames) || nextMaxFrames < 1) {
        throw new RangeError(`maxFrames must be a positive integer, got ${nextMaxFrames}`);
      }

      this._startFrame = nextStartFrame;
      this._maxFrames = nextMaxFrames;
      this._maxBytes = nextMaxBytes;
      this._skipWriteTextureAboveBytes = nextSkipWriteTextureAboveBytes;
      this._stopOnBudget = nextStopOnBudget;

      if (shouldClear) {
        this.clear();
      } else {
        this._budgetReached = false;
        this._resetPartialState();
      }

      this._spikeTriggerEnabled = false;
      this._recording = true;
      return this;
    }

    /**
     * Enables the 30 FPS frame-spike auto-snapshot trigger. When active, frames
     * delimited by `beginFrame()` / `endFrame(frameDurationMs)` are staged in a
     * bounded buffer and retained strictly when `frameDurationMs > budgetMs`,
     * never exceeding `maxSnapshots` or the recorder's `maxRecordedBytes` ring cap.
     *
     * @param {{
     *   budgetMs?: number,
     *   maxSnapshots?: number,
     *   maxBytes?: number,
     *   maxRecordedBytes?: number
     * }} [options]
     */
    enableSpikeTrigger(options = {}) {
      if (this._destroyed) {
        return this;
      }
      const opts = options || {};
      const budgetMs =
        opts.budgetMs !== undefined ? opts.budgetMs : DEFAULT_SPIKE_BUDGET_MS;
      const maxSnapshots =
        opts.maxSnapshots !== undefined ? opts.maxSnapshots : DEFAULT_SPIKE_MAX_SNAPSHOTS;
      const maxBytes = resolveMaxBytesOption(opts, this._maxBytes);

      if (typeof budgetMs !== 'number' || !Number.isFinite(budgetMs) || budgetMs <= 0) {
        throw new RangeError(`budgetMs must be a positive finite number, got ${budgetMs}`);
      }
      if (!Number.isInteger(maxSnapshots) || maxSnapshots < 1) {
        throw new RangeError(`maxSnapshots must be a positive integer, got ${maxSnapshots}`);
      }

      this._spikeBudgetMs = budgetMs;
      this._spikeMaxSnapshots = maxSnapshots;
      this._maxBytes = maxBytes;
      this._spikeTriggerEnabled = true;
      this._resetSpikeStaging();

      while (
        this._retainedFrameCount() > this._spikeMaxSnapshots ||
        this._totalBytes > this._maxBytes
      ) {
        if (!this._evictOldestFrame()) {
          break;
        }
      }

      return this;
    }

    disableSpikeTrigger() {
      this._spikeTriggerEnabled = false;
      this._resetSpikeStaging(true);
      return this;
    }

    isSpikeTriggerEnabled() {
      return this._spikeTriggerEnabled;
    }

    /**
     * Opens a staged frame window for the 30 FPS frame-spike trigger.
     * Zero-allocation in both disabled and steady-state enabled modes.
     */
    beginFrame() {
      if (this._destroyed || !this._spikeTriggerEnabled) {
        return this;
      }
      this._spikeFrameActive = true;
      this._spikeFrameStartMs = this._now();
      const staging = this._spikeStaging;
      staging.active = true;
      staging.oversized = false;
      staging.byteLength = 0;
      staging.packetCount = 0;
      staging.skippedLargeUploadPackets = 0;
      staging.skippedLargeUploadBytes = 0;
      this._spikeKnownOpcodeCounts.fill(0);
      this._spikeUnknownOpcodeCounts = null;
      this._spikeSkippedLargeUploads.length = 0;
      this._spikePendingChunks.length = 0;
      this._spikePendingBytes = 0;
      this._spikePendingNeededBytes = PACKET_HEADER_BYTES;
      this._spikeSkipBytesRemaining = 0;
      return this;
    }

    /**
     * Closes a staged frame window opened by `beginFrame()`. Retains the staged
     * command snapshot strictly if `frameDurationMs > budgetMs` (within both
     * `maxSnapshots` and `maxRecordedBytes` ring bounds); otherwise discards it.
     * Pass an optional reusable `out` object for zero-allocation steady-state calls.
     *
     * @param {number} [frameDurationMs]
     * @param {object} [out]
     */
    endFrame(frameDurationMs, out) {
      if (!this._spikeTriggerEnabled || !this._spikeFrameActive) {
        if (out && typeof out === 'object') {
          return fillEndFrameResult(out, false, false, false, 0, 0, 0, 0);
        }
        return EMPTY_END_FRAME_RESULT;
      }

      let durationMs;
      if (frameDurationMs === undefined) {
        const rawElapsed = this._now() - this._spikeFrameStartMs;
        durationMs = Number.isFinite(rawElapsed) && rawElapsed >= 0 ? rawElapsed : 0;
      } else {
        if (
          typeof frameDurationMs !== 'number' ||
          !Number.isFinite(frameDurationMs) ||
          frameDurationMs < 0
        ) {
          throw new RangeError(
            `frameDurationMs must be a non-negative finite number, got ${frameDurationMs}`
          );
        }
        durationMs = frameDurationMs;
      }

      const staging = this._spikeStaging;
      const packetCount = staging.packetCount;
      const byteLength = staging.byteLength;
      const oversized = staging.oversized;
      const skippedLargeUploadPackets = staging.skippedLargeUploadPackets;
      const skippedLargeUploadBytes = staging.skippedLargeUploadBytes;

      const spiked = durationMs > this._spikeBudgetMs;
      if (!spiked || !staging.active || packetCount === 0) {
        this._resetSpikeStaging(false);
        return fillEndFrameResult(out, spiked, false, false, 0, durationMs, 0, 0);
      }

      this._observedFrames += 1;

      if (oversized || byteLength > this._maxBytes) {
        this._resetSpikeStaging(true);
        this._nextFrameSeq += 1;
        this._capturedFrames += 1;
        this._droppedFrames += 1;
        this._droppedRingPackets += packetCount;
        this._lastSpikeFrameMs = durationMs;
        return fillEndFrameResult(out, true, false, true, 0, durationMs, byteLength, packetCount);
      }

      const frameBytes =
        byteLength > 0 && this._spikeStagingBuf !== null
          ? this._spikeStagingBuf.slice(0, byteLength)
          : new Uint8Array(0);
      const opcodeCounts = {};
      const knownCounts = this._spikeKnownOpcodeCounts;
      for (let op = 0; op < KNOWN_OPCODE_COUNT; op += 1) {
        const count = knownCounts[op];
        if (count > 0) {
          const opName = OPCODE_NAME_ARRAY[op];
          opcodeCounts[opName] = count;
          this._opcodeCounts[opName] = (this._opcodeCounts[opName] || 0) + count;
        }
      }
      if (this._spikeUnknownOpcodeCounts !== null) {
        const unknown = this._spikeUnknownOpcodeCounts;
        for (const key in unknown) {
          if (Object.prototype.hasOwnProperty.call(unknown, key)) {
            const count = unknown[key];
            opcodeCounts[key] = count;
            this._opcodeCounts[key] = (this._opcodeCounts[key] || 0) + count;
          }
        }
      }

      const frameSequence = this._nextFrameSeq++;
      if (skippedLargeUploadPackets > 0) {
        this._skippedLargeUploadPackets += skippedLargeUploadPackets;
        this._skippedLargeUploadBytes += skippedLargeUploadBytes;
        const skippedEntries = this._spikeSkippedLargeUploads;
        for (
          let i = 0;
          i < skippedEntries.length &&
          this._skippedLargeUploads.length < MAX_SKIPPED_UPLOAD_METADATA_ENTRIES;
          i++
        ) {
          const entry = skippedEntries[i];
          entry.frameSequence = frameSequence;
          this._skippedLargeUploads.push(entry);
        }
      }

      this._resetSpikeStaging(false);

      const frame = {
        sequence: frameSequence,
        data: frameBytes,
        byteLength: frameBytes.byteLength,
        packetCount,
        opcodeCounts,
        skippedLargeUploadPackets,
        skippedLargeUploadBytes,
        frameDurationMs: durationMs,
        spikeSnapshot: true,
      };
      this._capturedFrames += 1;

      let evictedNow = 0;
      while (
        this._retainedFrameCount() >= this._spikeMaxSnapshots ||
        this._totalBytes + frame.byteLength > this._maxBytes
      ) {
        if (!this._evictOldestFrame()) {
          break;
        }
        evictedNow += 1;
      }

      this._frames.push(frame);
      this._totalBytes += frame.byteLength;
      this._totalPackets += frame.packetCount;
      if (this._totalBytes > this._peakRecordedBytes) {
        this._peakRecordedBytes = this._totalBytes;
      }

      this._spikeSnapshotsCaptured += 1;
      this._lastSpikeFrameMs = durationMs;

      return fillEndFrameResult(
        out,
        true,
        true,
        false,
        evictedNow,
        durationMs,
        frame.byteLength,
        frame.packetCount
      );
    }

    stop() {
      this._recording = false;
      this._spikeTriggerEnabled = false;
      this._resetPartialState(true);
      return this;
    }

    clear() {
      this._frames = [];
      this._frameHead = 0;
      this._totalBytes = 0;
      this._peakRecordedBytes = 0;
      this._totalPackets = 0;
      this._opcodeCounts = {};
      this._evictedFrames = 0;
      this._droppedFrames = 0;
      this._droppedRingPackets = 0;
      this._droppedBudgetFrames = 0;
      this._budgetReached = false;
      this._capturedFrames = 0;
      this._observedFrames = 0;
      this._skippedFrames = 0;
      this._skippedLargeUploadPackets = 0;
      this._skippedLargeUploadBytes = 0;
      this._skippedLargeUploads = [];
      this._nextFrameSeq = 0;
      this._spikeSnapshotsCaptured = 0;
      this._lastSpikeFrameMs = 0;
      this._bypassedPackets = 0;
      this._resetPartialState(true);
      return this;
    }

    /**
     * Resets all retained frames, partial staging state, and telemetry counters.
     */
    reset() {
      return this.clear();
    }

    /**
     * Handles WebGPU `device.lost` recovery by discarding any partial in-flight
     * command frame and releasing temporary staging buffers while preserving
     * already-completed frames for post-mortem diagnostics.
     */
    onDeviceLost() {
      this._resetPartialState(true);
      return this;
    }

    /**
     * Idempotently stops recording, disables spike triggering, detaches active
     * interceptors, and releases all retained frames and pre-allocated staging buffers.
     */
    destroy() {
      this._destroyed = true;
      this._recording = false;
      this._spikeTriggerEnabled = false;
      if (this._interceptors.size > 0) {
        const detachers = Array.from(this._interceptors);
        this._interceptors.clear();
        for (let i = 0; i < detachers.length; i++) {
          try {
            detachers[i]();
          } catch (_) {
            // Ignore interceptor restore errors during teardown.
          }
        }
      }
      this.clear();
      return this;
    }

    /**
     * Resets cumulative recorder telemetry counters (evictions, drops, skipped
     * large uploads, spike trigger & bypass telemetry) and re-baselines
     * `peakRecordedBytes` to current live `recordedBytes` without discarding
     * retained frames.
     *
     * @returns {object} Fresh `getStats()` snapshot after reset.
     */
    resetStats() {
      this._peakRecordedBytes = this._totalBytes;
      this._evictedFrames = 0;
      this._droppedFrames = 0;
      this._droppedRingPackets = 0;
      this._droppedBudgetFrames = 0;
      this._skippedFrames = 0;
      this._skippedLargeUploadPackets = 0;
      this._skippedLargeUploadBytes = 0;
      this._skippedLargeUploads = [];
      this._spikeSnapshotsCaptured = 0;
      this._lastSpikeFrameMs = 0;
      this._bypassedPackets = 0;
      return this.getStats();
    }

    isRecording() {
      return this._recording;
    }

    _evictOldestFrame() {
      if (this._frameHead >= this._frames.length) {
        return false;
      }
      const evicted = this._frames[this._frameHead];
      this._frames[this._frameHead] = undefined;
      this._frameHead += 1;

      if (this._frameHead > 64 && this._frameHead * 2 >= this._frames.length) {
        this._frames = this._frames.slice(this._frameHead);
        this._frameHead = 0;
      }

      this._totalBytes -= evicted.byteLength;
      this._totalPackets -= evicted.packetCount;

      const evictedCounts = evicted.opcodeCounts;
      for (const key in evictedCounts) {
        if (Object.prototype.hasOwnProperty.call(evictedCounts, key)) {
          const nextCount = (this._opcodeCounts[key] || 0) - evictedCounts[key];
          if (nextCount > 0) {
            this._opcodeCounts[key] = nextCount;
          } else {
            delete this._opcodeCounts[key];
          }
        }
      }

      this._evictedFrames += 1;
      this._droppedFrames += 1;
      this._droppedRingPackets += evicted.packetCount;
      return true;
    }

    _commitActiveFrame() {
      const active = this._activeFrame;
      this._activeFrame = null;
      const res = this._ingestResult;
      if (!active || active.skip) {
        res.completed = 0;
        res.dropped = 0;
        return res;
      }

      this._observedFrames += 1;

      if (active.oversized) {
        this._nextFrameSeq += 1;
        this._capturedFrames += 1;
        this._droppedFrames += 1;
        this._droppedRingPackets += active.packetCount;
        res.completed = 1;
        res.dropped = 1;
        return res;
      }

      if (this._stopOnBudget) {
        if (
          this._retainedFrameCount() >= this._maxFrames ||
          this._totalBytes + active.byteLength > this._maxBytes
        ) {
          this._triggerBudgetStop();
          res.completed = 0;
          res.dropped = 1;
          return res;
        }
      }

      const frameBytes = concatChunks(active.chunks, active.byteLength);
      const frame = {
        sequence: this._nextFrameSeq++,
        data: frameBytes,
        byteLength: frameBytes.byteLength,
        packetCount: active.packetCount,
        opcodeCounts: active.opcodeCounts,
        skippedLargeUploadPackets: active.skippedLargeUploadPackets,
        skippedLargeUploadBytes: active.skippedLargeUploadBytes,
      };
      this._capturedFrames += 1;

      if (frame.byteLength > this._maxBytes) {
        this._droppedFrames += 1;
        this._droppedRingPackets += frame.packetCount;
        res.completed = 1;
        res.dropped = 1;
        return res;
      }

      let droppedNow = 0;
      while (
        this._retainedFrameCount() >= this._maxFrames ||
        this._totalBytes + frame.byteLength > this._maxBytes
      ) {
        if (!this._evictOldestFrame()) {
          break;
        }
        droppedNow += 1;
      }

      this._frames.push(frame);
      this._totalBytes += frame.byteLength;
      this._totalPackets += frame.packetCount;
      if (this._totalBytes > this._peakRecordedBytes) {
        this._peakRecordedBytes = this._totalBytes;
      }

      const frameCounts = frame.opcodeCounts;
      for (const key in frameCounts) {
        if (Object.prototype.hasOwnProperty.call(frameCounts, key)) {
          this._opcodeCounts[key] = (this._opcodeCounts[key] || 0) + frameCounts[key];
        }
      }

      res.completed = 1;
      res.dropped = droppedNow;
      return res;
    }

    _ingestPacket(opcode, packetBytesCopy) {
      if (opcode === OPCODES.BEGIN_FRAME) {
        const skip = this._observedFrames < this._startFrame;
        // Start a fresh frame; any unclosed prior frame without Present is discarded.
        this._activeFrame = skip
          ? {
              skip: true,
              oversized: false,
              chunks: null,
              byteLength: 0,
              packetCount: 0,
              opcodeCounts: null,
              skippedLargeUploadPackets: 0,
              skippedLargeUploadBytes: 0,
            }
          : {
              skip: false,
              oversized: false,
              chunks: [],
              byteLength: 0,
              packetCount: 0,
              opcodeCounts: {},
              skippedLargeUploadPackets: 0,
              skippedLargeUploadBytes: 0,
            };
      }

      const res = this._ingestResult;
      if (!this._activeFrame) {
        // Ignore packets outside a BeginFrame..Present boundary.
        res.completed = 0;
        res.dropped = 0;
        return res;
      }

      if (this._activeFrame.skip) {
        if (opcode === OPCODES.PRESENT) {
          this._activeFrame = null;
          this._observedFrames += 1;
          this._skippedFrames += 1;
          this._nextFrameSeq += 1;
        }
        res.completed = 0;
        res.dropped = 0;
        return res;
      }

      const opName = getOpcodeName(opcode);
      this._activeFrame.chunks.push(packetBytesCopy);
      this._activeFrame.byteLength += packetBytesCopy.byteLength;
      this._activeFrame.packetCount += 1;
      this._activeFrame.opcodeCounts[opName] =
        (this._activeFrame.opcodeCounts[opName] || 0) + 1;

      if (opcode === OPCODES.PRESENT) {
        return this._commitActiveFrame();
      }

      res.completed = 0;
      res.dropped = 0;
      return res;
    }

    _recordSpikeChunk(bytes, out) {
      let src = toUint8Array(bytes);
      const srcLen = src.byteLength;
      if (srcLen === 0) {
        return out && typeof out === 'object' ? fillChunkResult(out, 0, 0, 0, 0, 0, 0) : EMPTY_CHUNK_RESULT;
      }

      const staging = this._spikeStaging;
      if (!staging.active) {
        this._bypassedPackets += 1;
        return out && typeof out === 'object' ? fillChunkResult(out, 0, 0, 0, 0, 0, 0) : EMPTY_CHUNK_RESULT;
      }

      if (this._spikeSkipBytesRemaining > 0) {
        if (src.byteLength <= this._spikeSkipBytesRemaining) {
          this._spikeSkipBytesRemaining -= src.byteLength;
          return fillChunkResult(out, srcLen, 0, 0, 0, 0, 0);
        }
        src = src.subarray(this._spikeSkipBytesRemaining);
        this._spikeSkipBytesRemaining = 0;
      }

      let buf;
      if (this._spikePendingBytes > 0) {
        const combinedLen = this._spikePendingBytes + src.byteLength;
        if (combinedLen < this._spikePendingNeededBytes) {
          this._spikePendingChunks.push(copyBytes(src));
          this._spikePendingBytes = combinedLen;
          return fillChunkResult(out, srcLen, 0, 0, 0, 0, 0);
        }

        buf = new Uint8Array(combinedLen);
        let writeOffset = 0;
        for (let i = 0; i < this._spikePendingChunks.length; i++) {
          buf.set(this._spikePendingChunks[i], writeOffset);
          writeOffset += this._spikePendingChunks[i].byteLength;
        }
        buf.set(src, writeOffset);
        this._spikePendingChunks.length = 0;
        this._spikePendingBytes = 0;
        this._spikePendingNeededBytes = PACKET_HEADER_BYTES;
      } else {
        buf = src;
      }

      const len = buf.byteLength;
      let offset = 0;
      let packetsParsed = 0;
      let chunkSkippedPackets = 0;
      let chunkSkippedBytes = 0;
      let copyRunStart = -1;
      const knownCounts = this._spikeKnownOpcodeCounts;

      while (offset + PACKET_HEADER_BYTES <= len) {
        const opcode = readU16LE(buf, offset);
        const payloadBytes = readU32LE(buf, offset + 4);
        const packetLen = PACKET_HEADER_BYTES + payloadBytes;

        if (this._shouldSkipLargeWriteTexture(opcode, payloadBytes)) {
          const minHeaderLen = PACKET_HEADER_BYTES + WRITE_TEXTURE_HEADER_BYTES;
          if (offset + minHeaderLen > len) {
            this._spikePendingNeededBytes = minHeaderLen;
            break;
          }

          if (copyRunStart !== -1) {
            this._appendSpikeBytes(buf, copyRunStart, offset);
            copyRunStart = -1;
          }

          staging.skippedLargeUploadPackets += 1;
          staging.skippedLargeUploadBytes += packetLen;
          if (this._spikeSkippedLargeUploads.length < MAX_SKIPPED_UPLOAD_METADATA_ENTRIES) {
            this._spikeSkippedLargeUploads.push(
              parseWriteTextureMetadata(
                buf,
                offset + PACKET_HEADER_BYTES,
                payloadBytes,
                packetLen,
                this._nextFrameSeq
              )
            );
          }
          chunkSkippedPackets += 1;
          chunkSkippedBytes += packetLen;
          packetsParsed += 1;

          if (offset + packetLen > len) {
            this._spikeSkipBytesRemaining = packetLen - (len - offset);
            offset = len;
            break;
          }
          offset += packetLen;
          continue;
        }

        const pendingRunBytes = copyRunStart !== -1 ? offset - copyRunStart : 0;
        if (!staging.oversized && staging.byteLength + pendingRunBytes + packetLen > this._maxBytes) {
          // Immediately release staged buffer so an oversized spike frame can never
          // exceed maxRecordedBytes (16 MiB ring cap) in renderer RAM.
          staging.byteLength += pendingRunBytes;
          copyRunStart = -1;
          staging.oversized = true;
          this._spikeStagingBuf = null;
        }

        if (staging.oversized) {
          staging.byteLength += packetLen;
          staging.packetCount += 1;
          packetsParsed += 1;
          if (offset + packetLen > len) {
            this._spikeSkipBytesRemaining = packetLen - (len - offset);
            offset = len;
            break;
          }
          offset += packetLen;
          continue;
        }

        if (offset + packetLen > len) {
          this._spikePendingNeededBytes = packetLen;
          break;
        }

        if (copyRunStart === -1) {
          copyRunStart = offset;
        }
        staging.packetCount += 1;
        if (opcode < KNOWN_OPCODE_COUNT) {
          knownCounts[opcode] += 1;
        } else {
          if (this._spikeUnknownOpcodeCounts === null) {
            this._spikeUnknownOpcodeCounts = {};
          }
          const opName = getOpcodeName(opcode);
          this._spikeUnknownOpcodeCounts[opName] =
            (this._spikeUnknownOpcodeCounts[opName] || 0) + 1;
        }
        packetsParsed += 1;
        offset += packetLen;
      }

      if (copyRunStart !== -1 && !staging.oversized) {
        this._appendSpikeBytes(buf, copyRunStart, offset);
      }

      if (offset < len) {
        const remainder = copyBytes(buf.subarray(offset, len));
        this._spikePendingChunks.length = 0;
        this._spikePendingChunks.push(remainder);
        this._spikePendingBytes = remainder.byteLength;
        if (remainder.byteLength >= PACKET_HEADER_BYTES) {
          const remOpcode = readU16LE(remainder, 0);
          const remPayloadBytes = readU32LE(remainder, 4);
          if (this._shouldSkipLargeWriteTexture(remOpcode, remPayloadBytes)) {
            this._spikePendingNeededBytes = PACKET_HEADER_BYTES + WRITE_TEXTURE_HEADER_BYTES;
          } else {
            this._spikePendingNeededBytes = PACKET_HEADER_BYTES + remPayloadBytes;
          }
        } else {
          this._spikePendingNeededBytes = PACKET_HEADER_BYTES;
        }
      }

      return fillChunkResult(
        out,
        srcLen,
        packetsParsed,
        0,
        0,
        chunkSkippedPackets,
        chunkSkippedBytes
      );
    }

    /**
     * Records a chunk of raw binary GPU command packets.
     * Supports arbitrary splits across packet headers, payloads, and frame boundaries.
     * When inactive (neither recording nor inside a spike-trigger frame), returns a
     * frozen singleton immediately with zero allocations.
     *
     * @param {Uint8Array|ArrayBufferView|ArrayBuffer|SharedArrayBuffer} bytes
     * @param {object} [out] Optional reusable result object for zero-allocation steady-state calls.
     * @returns {{
     *   recordedBytes: number,
     *   packetsParsed: number,
     *   completedFrames: number,
     *   droppedFrames: number,
     *   skippedLargeUploadPackets: number,
     *   skippedLargeUploadBytes: number
     * }}
     */
    recordChunk(bytes, out) {
      if (this._destroyed) {
        return out && typeof out === 'object' ? fillChunkResult(out, 0, 0, 0, 0, 0, 0) : EMPTY_CHUNK_RESULT;
      }
      if (!this._recording && (!this._spikeTriggerEnabled || !this._spikeFrameActive)) {
        if (safeByteLength(bytes) > 0) {
          this._bypassedPackets += 1;
        }
        return out && typeof out === 'object' ? fillChunkResult(out, 0, 0, 0, 0, 0, 0) : EMPTY_CHUNK_RESULT;
      }

      if (this._spikeTriggerEnabled && this._spikeFrameActive) {
        return this._recordSpikeChunk(bytes, out);
      }

      let src = toUint8Array(bytes);
      const srcLen = src.byteLength;
      if (srcLen === 0) {
        return out && typeof out === 'object' ? fillChunkResult(out, 0, 0, 0, 0, 0, 0) : EMPTY_CHUNK_RESULT;
      }

      if (this._skipBytesRemaining > 0) {
        if (src.byteLength <= this._skipBytesRemaining) {
          this._skipBytesRemaining -= src.byteLength;
          return fillChunkResult(out, srcLen, 0, 0, 0, 0, 0);
        }
        src = src.subarray(this._skipBytesRemaining);
        this._skipBytesRemaining = 0;
      }

      let buf;
      if (this._pendingBytes > 0) {
        const combinedLen = this._pendingBytes + src.byteLength;
        if (combinedLen < this._pendingNeededBytes) {
          this._pendingChunks.push(copyBytes(src));
          this._pendingBytes = combinedLen;
          return fillChunkResult(out, srcLen, 0, 0, 0, 0, 0);
        }

        buf = new Uint8Array(combinedLen);
        let writeOffset = 0;
        for (let i = 0; i < this._pendingChunks.length; i++) {
          buf.set(this._pendingChunks[i], writeOffset);
          writeOffset += this._pendingChunks[i].byteLength;
        }
        buf.set(src, writeOffset);
        this._pendingChunks.length = 0;
        this._pendingBytes = 0;
        this._pendingNeededBytes = PACKET_HEADER_BYTES;
      } else {
        buf = src;
      }

      const len = buf.byteLength;
      let offset = 0;
      let packetsParsed = 0;
      let completedFrames = 0;
      let droppedFrames = 0;
      let chunkSkippedPackets = 0;
      let chunkSkippedBytes = 0;
      let copyRunStart = -1;

      while (offset + PACKET_HEADER_BYTES <= len) {
        const opcode = readU16LE(buf, offset);
        // flags at offset + 2 (uint16 LE) preserved verbatim in raw packet bytes.
        const payloadBytes = readU32LE(buf, offset + 4);
        const packetLen = PACKET_HEADER_BYTES + payloadBytes;
        const skipLargeWriteTexture = this._shouldSkipLargeWriteTexture(opcode, payloadBytes);

        if (skipLargeWriteTexture) {
          const minHeaderLen = PACKET_HEADER_BYTES + WRITE_TEXTURE_HEADER_BYTES;
          if (offset + minHeaderLen > len) {
            this._pendingNeededBytes = minHeaderLen;
            break;
          }

          if (
            copyRunStart !== -1 &&
            this._activeFrame &&
            !this._activeFrame.skip &&
            !this._activeFrame.oversized
          ) {
            this._activeFrame.chunks.push(copyBytes(buf.subarray(copyRunStart, offset)));
            copyRunStart = -1;
          }

          if (
            this._recordSkippedLargeWriteTexture(
              buf,
              offset + PACKET_HEADER_BYTES,
              payloadBytes,
              packetLen
            )
          ) {
            chunkSkippedPackets += 1;
            chunkSkippedBytes += packetLen;
          }
          packetsParsed += 1;

          if (offset + packetLen > len) {
            this._skipBytesRemaining = packetLen - (len - offset);
            offset = len;
            break;
          }
          offset += packetLen;
          continue;
        }

        if (opcode === OPCODES.BEGIN_FRAME) {
          copyRunStart = -1;
          if (this._observedFrames < this._startFrame) {
            this._activeFrame = {
              skip: true,
              oversized: false,
              chunks: null,
              byteLength: 0,
              packetCount: 0,
              opcodeCounts: null,
              skippedLargeUploadPackets: 0,
              skippedLargeUploadBytes: 0,
            };
            packetsParsed += 1;
            if (offset + packetLen > len) {
              this._skipBytesRemaining = packetLen - (len - offset);
              offset = len;
              break;
            }
            offset += packetLen;
            continue;
          }

          if (this._stopOnBudget) {
            if (
              this._retainedFrameCount() >= this._maxFrames ||
              this._totalBytes + packetLen > this._maxBytes
            ) {
              this._triggerBudgetStop();
              droppedFrames += 1;
              return fillChunkResult(
                out,
                srcLen,
                packetsParsed,
                completedFrames,
                droppedFrames,
                chunkSkippedPackets,
                chunkSkippedBytes
              );
            }
          } else if (packetLen > this._maxBytes) {
            // Stream-skip oversized BeginFrame without buffering unbounded pending RAM.
            this._activeFrame = {
              skip: false,
              oversized: true,
              chunks: null,
              byteLength: packetLen,
              packetCount: 1,
              opcodeCounts: {},
              skippedLargeUploadPackets: 0,
              skippedLargeUploadBytes: 0,
            };
            packetsParsed += 1;
            if (offset + packetLen > len) {
              this._skipBytesRemaining = packetLen - (len - offset);
              offset = len;
              break;
            }
            offset += packetLen;
            continue;
          }
        } else if (!this._activeFrame) {
          // Out-of-frame packet: stream-skip in both ring and stopOnBudget modes.
          packetsParsed += 1;
          if (offset + packetLen > len) {
            this._skipBytesRemaining = packetLen - (len - offset);
            offset = len;
            break;
          }
          offset += packetLen;
          continue;
        } else if (this._activeFrame.skip) {
          // Packet inside a startFrame-skipped frame: stream-skip without buffering payload RAM.
          packetsParsed += 1;
          if (opcode === OPCODES.PRESENT) {
            this._activeFrame = null;
            this._observedFrames += 1;
            this._skippedFrames += 1;
            this._nextFrameSeq += 1;
          }
          if (offset + packetLen > len) {
            this._skipBytesRemaining = packetLen - (len - offset);
            offset = len;
            break;
          }
          offset += packetLen;
          continue;
        } else if (this._stopOnBudget) {
          if (this._totalBytes + this._activeFrame.byteLength + packetLen > this._maxBytes) {
            this._triggerBudgetStop();
            droppedFrames += 1;
            return fillChunkResult(
              out,
              srcLen,
              packetsParsed,
              completedFrames,
              droppedFrames,
              chunkSkippedPackets,
              chunkSkippedBytes
            );
          }
        } else {
          if (
            !this._activeFrame.oversized &&
            this._activeFrame.byteLength + packetLen > this._maxBytes
          ) {
            // Release buffered chunks immediately so an oversized or unclosed frame
            // can never grow beyond maxRecordedBytes in renderer RAM.
            copyRunStart = -1;
            this._activeFrame.oversized = true;
            this._activeFrame.chunks = null;
          }
          if (this._activeFrame.oversized) {
            this._activeFrame.byteLength += packetLen;
            this._activeFrame.packetCount += 1;
            packetsParsed += 1;
            if (opcode === OPCODES.PRESENT) {
              const res = this._commitActiveFrame();
              completedFrames += res.completed;
              droppedFrames += res.dropped;
            }
            if (offset + packetLen > len) {
              this._skipBytesRemaining = packetLen - (len - offset);
              offset = len;
              break;
            }
            offset += packetLen;
            continue;
          }
        }

        if (offset + packetLen > len) {
          this._pendingNeededBytes = packetLen;
          break;
        }

        if (opcode === OPCODES.BEGIN_FRAME) {
          const opName = getOpcodeName(opcode);
          const opcodeCounts = {};
          opcodeCounts[opName] = 1;
          this._activeFrame = {
            skip: false,
            oversized: false,
            chunks: [],
            byteLength: packetLen,
            packetCount: 1,
            opcodeCounts,
            skippedLargeUploadPackets: 0,
            skippedLargeUploadBytes: 0,
          };
          copyRunStart = offset;
          packetsParsed += 1;
          offset += packetLen;
          continue;
        }

        if (copyRunStart === -1) {
          copyRunStart = offset;
        }
        const opName = getOpcodeName(opcode);
        this._activeFrame.byteLength += packetLen;
        this._activeFrame.packetCount += 1;
        this._activeFrame.opcodeCounts[opName] =
          (this._activeFrame.opcodeCounts[opName] || 0) + 1;
        packetsParsed += 1;
        offset += packetLen;

        if (opcode === OPCODES.PRESENT) {
          this._activeFrame.chunks.push(copyBytes(buf.subarray(copyRunStart, offset)));
          copyRunStart = -1;
          const res = this._commitActiveFrame();
          completedFrames += res.completed;
          droppedFrames += res.dropped;
          if (!this._recording) {
            return fillChunkResult(
              out,
              srcLen,
              packetsParsed,
              completedFrames,
              droppedFrames,
              chunkSkippedPackets,
              chunkSkippedBytes
            );
          }
        }
      }

      if (
        copyRunStart !== -1 &&
        this._activeFrame &&
        !this._activeFrame.skip &&
        !this._activeFrame.oversized
      ) {
        this._activeFrame.chunks.push(copyBytes(buf.subarray(copyRunStart, offset)));
      }

      if (offset < len) {
        const remainder = copyBytes(buf.subarray(offset, len));
        this._pendingChunks.length = 0;
        this._pendingChunks.push(remainder);
        this._pendingBytes = remainder.byteLength;
        if (remainder.byteLength >= PACKET_HEADER_BYTES) {
          const remOpcode = readU16LE(remainder, 0);
          const remPayloadBytes = readU32LE(remainder, 4);
          if (this._shouldSkipLargeWriteTexture(remOpcode, remPayloadBytes)) {
            this._pendingNeededBytes = PACKET_HEADER_BYTES + WRITE_TEXTURE_HEADER_BYTES;
          } else {
            this._pendingNeededBytes = PACKET_HEADER_BYTES + remPayloadBytes;
          }
        } else {
          this._pendingNeededBytes = PACKET_HEADER_BYTES;
        }
      }

      return fillChunkResult(
        out,
        srcLen,
        packetsParsed,
        completedFrames,
        droppedFrames,
        chunkSkippedPackets,
        chunkSkippedBytes
      );
    }

    /**
     * Exports retained complete frames as a flat `.pg6trace` Uint8Array containing
     * concatenated raw `GpuPacketHeader` + payload packets directly readable by
     * `tools/gpu_trace.py`.
     *
     * @param {{ frameStart?: number, frameCount?: number }} [options]
     * @returns {Uint8Array}
     */
    exportTraceBytes(options) {
      const opts = options || {};
      const available = this._retainedFrameCount();

      const frameStart = opts.frameStart !== undefined ? opts.frameStart : 0;
      if (!Number.isInteger(frameStart) || frameStart < 0) {
        throw new RangeError(`frameStart must be a non-negative integer, got ${frameStart}`);
      }

      let frameCount;
      if (opts.frameCount !== undefined) {
        if (!Number.isInteger(opts.frameCount) || opts.frameCount < 0) {
          throw new RangeError(`frameCount must be a non-negative integer, got ${opts.frameCount}`);
        }
        frameCount = opts.frameCount;
      } else {
        frameCount = available;
      }

      const startIdx = Math.min(frameStart, available);
      const endIdx = Math.min(startIdx + frameCount, available);
      if (endIdx <= startIdx) {
        return new Uint8Array(0);
      }

      let totalBytes = 0;
      for (let i = startIdx; i < endIdx; i++) {
        totalBytes += this._frames[this._frameHead + i].byteLength;
      }

      const out = new Uint8Array(totalBytes);
      let writeOffset = 0;
      for (let i = startIdx; i < endIdx; i++) {
        const frameData = this._frames[this._frameHead + i].data;
        out.set(frameData, writeOffset);
        writeOffset += frameData.byteLength;
      }
      return out;
    }

    /**
     * Returns JSON-safe capture telemetry including frame-window, budget,
     * ring-eviction, and large-WriteTexture-filter counters.
     */
    getStats() {
      const available = this._retainedFrameCount();
      return {
        abiVersion: ABI_VERSION,
        frameCount: available,
        totalBytes: this._totalBytes,
        totalPackets: this._totalPackets,
        recordedBytes: this._totalBytes,
        peakRecordedBytes: this._peakRecordedBytes,
        recordedPackets: this._totalPackets,
        opcodeCounts: cloneCounts(this._opcodeCounts),
        evictedFrames: this._evictedFrames,
        droppedFrames: this._droppedFrames,
        droppedRingPackets: this._droppedRingPackets,
        capturedFrames: this._capturedFrames,
        capturedBytes: this._totalBytes,
        droppedBudgetFrames: this._droppedBudgetFrames,
        budgetReached: this._budgetReached,
        startFrame: this._startFrame,
        observedFrames: this._observedFrames,
        skippedFrames: this._skippedFrames,
        skippedLargeUploadPackets: this._skippedLargeUploadPackets,
        skippedLargeUploadBytes: this._skippedLargeUploadBytes,
        skipWriteTextureAboveBytes: this._skipWriteTextureAboveBytes,
        stopOnBudget: this._stopOnBudget,
        recording: this._recording,
        maxFrames: this._maxFrames,
        maxBytes: this._maxBytes,
        maxRecordedBytes: this._maxBytes,
        spikeTriggerEnabled: this._spikeTriggerEnabled,
        spikeBudgetMs: this._spikeBudgetMs,
        spikeMaxSnapshots: this._spikeMaxSnapshots,
        spikeSnapshotsCaptured: this._spikeSnapshotsCaptured,
        lastSpikeFrameMs: this._lastSpikeFrameMs,
        bypassedPackets: this._bypassedPackets,
      };
    }

    /**
     * Returns a JSON-safe summary of recorded frames, byte usage, opcode histogram,
     * dropped frame/packet counts, skipped large-upload metadata, budget telemetry,
     * and recording state.
     */
    exportMetadata() {
      const available = this._retainedFrameCount();
      const frames = new Array(available);
      for (let i = 0; i < available; i++) {
        const frame = this._frames[this._frameHead + i];
        const entry = {
          index: i,
          sequence: frame.sequence,
          byteLength: frame.byteLength,
          packetCount: frame.packetCount,
          opcodeCounts: cloneCounts(frame.opcodeCounts),
          skippedLargeUploadPackets: frame.skippedLargeUploadPackets,
          skippedLargeUploadBytes: frame.skippedLargeUploadBytes,
        };
        if (frame.spikeSnapshot) {
          entry.spikeSnapshot = true;
          entry.frameDurationMs = frame.frameDurationMs;
        }
        frames[i] = entry;
      }

      const stats = this.getStats();
      stats.frames = frames;
      stats.skippedLargeUploads = cloneSkippedLargeUploads(this._skippedLargeUploads);
      return stats;
    }

    /**
     * Non-invasively wraps a WgpuCommandProcessor's `executeCommandBuffer(bytes)`
     * so all command buffers executed directly or via `drainRing()` are captured
     * while recording is active. Call `detach()` on the returned handle to restore
     * the original method.
     *
     * @param {{ executeCommandBuffer: Function }} processor
     */
    createInterceptor(processor) {
      if (!processor || typeof processor.executeCommandBuffer !== 'function') {
        throw new TypeError(
          'createInterceptor requires a processor with an executeCommandBuffer(bytes) method'
        );
      }

      const recorder = this;
      const original = processor.executeCommandBuffer;
      if (this._destroyed) {
        const noopDetach = () => false;
        return {
          processor,
          recorder,
          executeCommandBuffer() {
            return original.apply(processor, arguments);
          },
          execute() {
            return original.apply(processor, arguments);
          },
          isAttached() {
            return false;
          },
          detach: noopDetach,
          restore: noopDetach,
        };
      }
      const hadOwn = Object.prototype.hasOwnProperty.call(processor, 'executeCommandBuffer');
      const ownDescriptor = hadOwn
        ? Object.getOwnPropertyDescriptor(processor, 'executeCommandBuffer')
        : null;

      let attached = true;
      const chunkResultScratch = {
        recordedBytes: 0,
        packetsParsed: 0,
        completedFrames: 0,
        droppedFrames: 0,
        skippedLargeUploadPackets: 0,
        skippedLargeUploadBytes: 0,
      };

      function interceptedExecuteCommandBuffer(input) {
        if (attached && !recorder._destroyed) {
          if (
            recorder._recording ||
            (recorder._spikeTriggerEnabled && recorder._spikeFrameActive)
          ) {
            if (isBinaryInput(input)) {
              recorder.recordChunk(input, chunkResultScratch);
            }
          } else if (isBinaryInput(input) && safeByteLength(input) > 0) {
            recorder._bypassedPackets += 1;
          }
        }
        return original.apply(processor, arguments);
      }

      let patched = false;
      const canPatch =
        !Object.isFrozen(processor) &&
        (!hadOwn ? Object.isExtensible(processor) : Boolean(ownDescriptor && (ownDescriptor.writable || ownDescriptor.configurable)));

      if (canPatch) {
        try {
          processor.executeCommandBuffer = interceptedExecuteCommandBuffer;
          patched = processor.executeCommandBuffer === interceptedExecuteCommandBuffer;
        } catch (_err) {
          patched = false;
        }
      }

      function detach() {
        if (!attached) {
          return false;
        }
        attached = false;
        recorder._interceptors.delete(detach);
        if (patched && processor.executeCommandBuffer === interceptedExecuteCommandBuffer) {
          if (hadOwn && ownDescriptor) {
            Object.defineProperty(processor, 'executeCommandBuffer', ownDescriptor);
          } else {
            delete processor.executeCommandBuffer;
          }
        }
        return true;
      }

      this._interceptors.add(detach);

      return {
        processor,
        recorder,
        executeCommandBuffer() {
          if (patched) {
            return processor.executeCommandBuffer.apply(processor, arguments);
          }
          return interceptedExecuteCommandBuffer.apply(processor, arguments);
        },
        execute() {
          return this.executeCommandBuffer.apply(this, arguments);
        },
        isAttached() {
          return attached;
        },
        detach,
        restore: detach,
      };
    }
  }

  function createInterceptor(processor, recorderOrOptions) {
    const recorder =
      recorderOrOptions instanceof GpuFrameRecorder
        ? recorderOrOptions
        : new GpuFrameRecorder(recorderOrOptions);
    return recorder.createInterceptor(processor);
  }

  function defaultNowMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function isPlainObject(value) {
    return value !== null && typeof value === 'object' && !Array.isArray(value);
  }

  function assertNonNegativeInteger(value, fieldName) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      throw new RangeError(`${fieldName} must be a non-negative integer`);
    }
    return value;
  }

  function assertNonNegativeFiniteNumber(value, fieldName) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(`${fieldName} must be a non-negative finite number`);
    }
    return value;
  }

  function sanitizeTraceName(rawTrace) {
    if (rawTrace === undefined || rawTrace === null) {
      return '';
    }
    if (typeof rawTrace !== 'string') {
      throw new TypeError('sidecar.trace must be a string');
    }
    const trimmed = rawTrace.trim();
    if (!trimmed) {
      return '';
    }
    const normalized = trimmed.replace(/\\/g, '/');
    const parts = normalized.split('/').filter((segment) => segment.length > 0);
    if (parts.length === 0) {
      return '';
    }
    const base = parts[parts.length - 1];
    if (base === '.' || base === '..' || /^[A-Za-z]:$/.test(base)) {
      return '';
    }
    return base;
  }

  function formatErrorMessage(err) {
    if (err instanceof Error) {
      return err.message || err.name || 'Error';
    }
    return String(err);
  }

  function cloneSidecar(sidecar) {
    return {
      schema: sidecar.schema,
      schemaVersion: sidecar.schemaVersion,
      trace: sidecar.trace,
      payloads: sidecar.payloads,
      payloadsOmitted: sidecar.payloadsOmitted,
      framesRequested: sidecar.framesRequested,
      framesComplete: sidecar.framesComplete,
      presentsSeen: sidecar.presentsSeen,
      packets: sidecar.packets,
      bytes: sidecar.bytes,
      omittedBytes: sidecar.omittedBytes,
      frames: sidecar.frames.map((f) => ({
        index: f.index,
        offset: f.offset,
        bytes: f.bytes,
        packets: f.packets,
      })),
      presents: sidecar.presents.map((p) => ({
        index: p.index,
        wallMs: p.wallMs,
        dispatches: p.dispatches,
        importCalls: p.importCalls,
        reservedBytes: p.reservedBytes,
        committedBytes: p.committedBytes,
      })),
      omitted: sidecar.omitted.map((o) => ({
        packet: o.packet,
        opcode: o.opcode,
        opcodeName: o.opcodeName,
        length: o.length,
        fnv1a64: o.fnv1a64,
      })),
    };
  }

  /**
   * Walks a flat binary `GpuPacketHeader` (`u16 opcode, u16 flags, u32 payloadSize`)
   * `.pg6trace` stream and splits it into frame slices delimited by `Present` (opcode 7),
   * matching `runtime/gpu/frame_capture.h`:
   *   - frame 0 = everything up to and including the first `Present`
   *   - frame i = packets after `Present i-1` up to and including `Present i`
   *   - trailing partial frame (if packets or truncated bytes remain after the last `Present`)
   *
   * Handles zero-length payloads and `--gpu-capture` omitted-payload packets cleanly.
   *
   * @param {Uint8Array|ArrayBufferView|ArrayBuffer|SharedArrayBuffer} bytes
   * @returns {Array<{
   *   index: number,
   *   offset: number,
   *   byteLength: number,
   *   bytes: Uint8Array,
   *   packetCount: number,
   *   opcodeCounts: Record<string, number>,
   *   hasPresent: boolean,
   *   complete: boolean,
   *   truncated: boolean,
   *   truncatedBytes: number
   * }>}
   */
  function splitTraceIntoFrames(bytes) {
    const src = toUint8Array(bytes, 'splitTraceIntoFrames');
    const len = src.byteLength;
    if (len === 0) {
      return [];
    }

    const frames = [];

    let offset = 0;
    let frameStart = 0;
    let packetCount = 0;
    let opcodeCounts = {};
    let truncated = false;
    let truncatedBytes = 0;

    while (offset < len) {
      if (offset + PACKET_HEADER_BYTES > len) {
        truncated = true;
        truncatedBytes = len - offset;
        break;
      }

      const opcode = readU16LE(src, offset);
      // flags at offset + 2 (uint16 LE) preserved verbatim in frame slice.
      const payloadSize = readU32LE(src, offset + 4);
      const packetLen = PACKET_HEADER_BYTES + payloadSize;

      if (offset + packetLen > len) {
        truncated = true;
        truncatedBytes = len - offset;
        break;
      }

      const opName = getOpcodeName(opcode);
      opcodeCounts[opName] = (opcodeCounts[opName] || 0) + 1;
      packetCount += 1;
      offset += packetLen;

      if (opcode === OPCODES.PRESENT) {
        const frameBytes = copyBytes(src.subarray(frameStart, offset));
        frames.push({
          index: frames.length,
          offset: frameStart,
          byteLength: frameBytes.byteLength,
          bytes: frameBytes,
          packetCount,
          opcodeCounts,
          hasPresent: true,
          complete: true,
          truncated: false,
          truncatedBytes: 0,
        });
        frameStart = offset;
        packetCount = 0;
        opcodeCounts = {};
      }
    }

    if (packetCount > 0 || truncated) {
      const frameBytes = copyBytes(src.subarray(frameStart, offset));
      frames.push({
        index: frames.length,
        offset: frameStart,
        byteLength: frameBytes.byteLength,
        bytes: frameBytes,
        packetCount,
        opcodeCounts,
        hasPresent: false,
        complete: false,
        truncated,
        truncatedBytes,
      });
    }

    return frames;
  }

  /**
   * Validates and normalizes a `playgta6-frame-capture` (`schema_version: 1`) JSON
   * sidecar produced by `--gpu-capture` (`runtime/gpu/frame_capture.cpp`) without
   * leaking host filesystem paths.
   *
   * @param {string|object} jsonOrObject
   */
  function parseFrameCaptureSidecar(jsonOrObject) {
    let raw;
    if (typeof jsonOrObject === 'string') {
      try {
        raw = JSON.parse(jsonOrObject);
      } catch (err) {
        throw new SyntaxError(`Invalid frame capture sidecar JSON: ${formatErrorMessage(err)}`);
      }
    } else if (isPlainObject(jsonOrObject)) {
      raw = jsonOrObject;
    } else {
      throw new TypeError('parseFrameCaptureSidecar expects a JSON string or plain object');
    }

    if (!isPlainObject(raw)) {
      throw new TypeError('Frame capture sidecar root must be a JSON object');
    }

    if (raw.schema !== FRAME_CAPTURE_SCHEMA) {
      throw new Error(
        `Unsupported frame capture sidecar schema: expected "${FRAME_CAPTURE_SCHEMA}"`
      );
    }

    const schemaVersion = raw.schema_version !== undefined ? raw.schema_version : raw.schemaVersion;
    if (schemaVersion !== FRAME_CAPTURE_SCHEMA_VERSION) {
      throw new Error(
        `Unsupported frame capture sidecar schema_version: expected ${FRAME_CAPTURE_SCHEMA_VERSION}`
      );
    }

    if (raw.payloads !== 'omitted' && raw.payloads !== 'kept') {
      throw new Error('Frame capture sidecar payloads must be "omitted" or "kept"');
    }

    const trace = sanitizeTraceName(raw.trace);

    if (!Array.isArray(raw.frames)) {
      throw new TypeError('Frame capture sidecar frames must be an array');
    }
    const frames = raw.frames.map((entry, idx) => {
      if (!isPlainObject(entry)) {
        throw new TypeError(`sidecar.frames[${idx}] must be an object`);
      }
      return {
        index: assertNonNegativeInteger(entry.index, `sidecar.frames[${idx}].index`),
        offset: assertNonNegativeInteger(entry.offset, `sidecar.frames[${idx}].offset`),
        bytes: assertNonNegativeInteger(entry.bytes, `sidecar.frames[${idx}].bytes`),
        packets: assertNonNegativeInteger(entry.packets, `sidecar.frames[${idx}].packets`),
      };
    });

    if (raw.presents !== undefined && !Array.isArray(raw.presents)) {
      throw new TypeError('Frame capture sidecar presents must be an array');
    }
    const presents = (raw.presents || []).map((entry, idx) => {
      if (!isPlainObject(entry)) {
        throw new TypeError(`sidecar.presents[${idx}] must be an object`);
      }
      const wallMsRaw = entry.wall_ms !== undefined ? entry.wall_ms : entry.wallMs;
      const importCallsRaw =
        entry.import_calls !== undefined ? entry.import_calls : entry.importCalls;
      const reservedBytesRaw =
        entry.reserved_bytes !== undefined ? entry.reserved_bytes : entry.reservedBytes;
      const committedBytesRaw =
        entry.committed_bytes !== undefined ? entry.committed_bytes : entry.committedBytes;
      return {
        index: assertNonNegativeInteger(entry.index, `sidecar.presents[${idx}].index`),
        wallMs: assertNonNegativeFiniteNumber(wallMsRaw, `sidecar.presents[${idx}].wall_ms`),
        dispatches:
          entry.dispatches === undefined
            ? 0
            : assertNonNegativeInteger(entry.dispatches, `sidecar.presents[${idx}].dispatches`),
        importCalls:
          importCallsRaw === undefined
            ? 0
            : assertNonNegativeInteger(importCallsRaw, `sidecar.presents[${idx}].import_calls`),
        reservedBytes:
          reservedBytesRaw === undefined
            ? 0
            : assertNonNegativeInteger(
                reservedBytesRaw,
                `sidecar.presents[${idx}].reserved_bytes`
              ),
        committedBytes:
          committedBytesRaw === undefined
            ? 0
            : assertNonNegativeInteger(
                committedBytesRaw,
                `sidecar.presents[${idx}].committed_bytes`
              ),
      };
    });

    if (raw.omitted !== undefined && !Array.isArray(raw.omitted)) {
      throw new TypeError('Frame capture sidecar omitted must be an array');
    }
    const omitted = (raw.omitted || []).map((entry, idx) => {
      if (!isPlainObject(entry)) {
        throw new TypeError(`sidecar.omitted[${idx}] must be an object`);
      }
      const packet = assertNonNegativeInteger(entry.packet, `sidecar.omitted[${idx}].packet`);
      const opcode = assertNonNegativeInteger(entry.opcode, `sidecar.omitted[${idx}].opcode`);
      if (opcode > 0xffff) {
        throw new RangeError(`sidecar.omitted[${idx}].opcode must fit in uint16`);
      }
      const length = assertNonNegativeInteger(entry.length, `sidecar.omitted[${idx}].length`);
      if (typeof entry.fnv1a64 !== 'string' || !/^0x[0-9a-fA-F]{1,16}$/.test(entry.fnv1a64)) {
        throw new TypeError(`sidecar.omitted[${idx}].fnv1a64 must be a 0x-prefixed hex string`);
      }
      return {
        packet,
        opcode,
        opcodeName: getOpcodeName(opcode),
        length,
        fnv1a64: entry.fnv1a64.toLowerCase(),
      };
    });

    const framesRequestedRaw =
      raw.frames_requested !== undefined ? raw.frames_requested : raw.framesRequested;
    const framesCompleteRaw =
      raw.frames_complete !== undefined ? raw.frames_complete : raw.framesComplete;
    const presentsSeenRaw =
      raw.presents_seen !== undefined ? raw.presents_seen : raw.presentsSeen;
    const omittedBytesRaw =
      raw.omitted_bytes !== undefined ? raw.omitted_bytes : raw.omittedBytes;

    const sumFramePackets = frames.reduce((acc, f) => acc + f.packets, 0);
    const sumFrameBytes = frames.reduce((acc, f) => acc + f.bytes, 0);
    const sumOmittedBytes = omitted.reduce((acc, o) => acc + o.length, 0);

    const framesRequested =
      framesRequestedRaw === undefined
        ? frames.length
        : assertNonNegativeInteger(framesRequestedRaw, 'sidecar.frames_requested');
    const framesComplete =
      framesCompleteRaw === undefined
        ? frames.length
        : assertNonNegativeInteger(framesCompleteRaw, 'sidecar.frames_complete');
    const presentsSeen =
      presentsSeenRaw === undefined
        ? presents.length
        : assertNonNegativeInteger(presentsSeenRaw, 'sidecar.presents_seen');
    const packets =
      raw.packets === undefined
        ? sumFramePackets
        : assertNonNegativeInteger(raw.packets, 'sidecar.packets');
    const bytes =
      raw.bytes === undefined
        ? sumFrameBytes
        : assertNonNegativeInteger(raw.bytes, 'sidecar.bytes');
    const omittedBytes =
      omittedBytesRaw === undefined
        ? sumOmittedBytes
        : assertNonNegativeInteger(omittedBytesRaw, 'sidecar.omitted_bytes');

    return {
      schema: FRAME_CAPTURE_SCHEMA,
      schemaVersion: FRAME_CAPTURE_SCHEMA_VERSION,
      trace,
      payloads: raw.payloads,
      payloadsOmitted: raw.payloads === 'omitted',
      framesRequested,
      framesComplete,
      presentsSeen,
      packets,
      bytes,
      omittedBytes,
      frames,
      presents,
      omitted,
    };
  }

  function resolveProcessorInvoker(processor) {
    if (!processor || typeof processor !== 'object') {
      throw new TypeError(
        'GpuTraceReplayer requires a processor with executeBatch(bytes) or executeCommandBuffer(bytes)'
      );
    }
    if (typeof processor.executeBatch === 'function') {
      return (slice) => processor.executeBatch(slice);
    }
    if (typeof processor.executeCommandBuffer === 'function') {
      return (slice) => processor.executeCommandBuffer(slice);
    }
    if (typeof processor.execute === 'function') {
      return (slice) => processor.execute(slice);
    }
    throw new TypeError(
      'GpuTraceReplayer requires a processor with executeBatch(bytes) or executeCommandBuffer(bytes)'
    );
  }

  /**
   * Replays `.pg6trace` and native `--gpu-capture` (`playgta6-frame-capture`)
   * binary GPU command streams frame-by-frame into any processor exposing
   * `executeBatch(bytes)` or `executeCommandBuffer(bytes)` (such as `WgpuCommandProcessor`).
   */
  class GpuTraceReplayer {
    static ABI_VERSION = ABI_VERSION;
    static PACKET_HEADER_BYTES = PACKET_HEADER_BYTES;
    static FRAME_CAPTURE_SCHEMA = FRAME_CAPTURE_SCHEMA;
    static FRAME_CAPTURE_SCHEMA_VERSION = FRAME_CAPTURE_SCHEMA_VERSION;
    static OPCODES = OPCODES;
    static OPCODE_NAMES = OPCODE_NAMES;

    constructor(options = {}) {
      const opts = options || {};
      if (opts.now !== undefined && typeof opts.now !== 'function') {
        throw new TypeError('GpuTraceReplayer option now must be a function');
      }
      this._now = opts.now || defaultNowMs;
      this._loaded = false;
      this._frames = [];
      this._sidecar = null;
      this._sourceByteLength = 0;
      this._totalBytes = 0;
      this._totalPackets = 0;
      this._completeFrameCount = 0;
      this._truncatedFrameCount = 0;
      this._opcodeCounts = {};
      this._resetReplayStats();
    }

    _resetReplayStats() {
      this._replayCount = 0;
      this._replaySucceeded = 0;
      this._replayFailed = 0;
      this._replayTotalDurationMs = 0;
      this._replayTotalPackets = 0;
      this._replayTotalBytes = 0;
      this._replayErrors = [];
    }

    reset() {
      this._loaded = false;
      this._frames = [];
      this._sidecar = null;
      this._sourceByteLength = 0;
      this._totalBytes = 0;
      this._totalPackets = 0;
      this._completeFrameCount = 0;
      this._truncatedFrameCount = 0;
      this._opcodeCounts = {};
      this._resetReplayStats();
      return this;
    }

    destroy() {
      return this.reset();
    }

    /**
     * Loads a flat `.pg6trace` binary command stream and optional
     * `playgta6-frame-capture` JSON sidecar.
     *
     * @param {Uint8Array|ArrayBufferView|ArrayBuffer|SharedArrayBuffer} bytes
     * @param {string|object|null} [sidecar]
     * @returns {GpuTraceReplayer}
     */
    loadTrace(bytes, sidecar) {
      const src = toUint8Array(bytes, 'GpuTraceReplayer.loadTrace');
      const parsedSidecar =
        sidecar !== undefined && sidecar !== null ? parseFrameCaptureSidecar(sidecar) : null;
      const frames = splitTraceIntoFrames(src);

      let totalBytes = 0;
      let totalPackets = 0;
      let completeFrameCount = 0;
      let truncatedFrameCount = 0;
      const opcodeCounts = {};

      for (let i = 0; i < frames.length; i++) {
        const frame = frames[i];
        totalBytes += frame.byteLength;
        totalPackets += frame.packetCount;
        if (frame.hasPresent) {
          completeFrameCount += 1;
        }
        if (frame.truncated) {
          truncatedFrameCount += 1;
        }
        const keys = Object.keys(frame.opcodeCounts);
        for (let k = 0; k < keys.length; k++) {
          const opName = keys[k];
          opcodeCounts[opName] = (opcodeCounts[opName] || 0) + frame.opcodeCounts[opName];
        }
      }

      this._loaded = true;
      this._frames = frames;
      this._sidecar = parsedSidecar;
      this._sourceByteLength = src.byteLength;
      this._totalBytes = totalBytes;
      this._totalPackets = totalPackets;
      this._completeFrameCount = completeFrameCount;
      this._truncatedFrameCount = truncatedFrameCount;
      this._opcodeCounts = opcodeCounts;
      this._resetReplayStats();

      return this;
    }

    getFrameCount() {
      return this._frames.length;
    }

    getFrame(index) {
      if (!Number.isInteger(index) || index < 0 || index >= this._frames.length) {
        throw new RangeError(
          `Frame index ${index} out of range (loaded frames: ${this._frames.length})`
        );
      }
      const frame = this._frames[index];
      return {
        index: frame.index,
        offset: frame.offset,
        byteLength: frame.byteLength,
        bytes: copyBytes(frame.bytes),
        packetCount: frame.packetCount,
        opcodeCounts: cloneCounts(frame.opcodeCounts),
        hasPresent: frame.hasPresent,
        complete: frame.complete,
        truncated: frame.truncated,
        truncatedBytes: frame.truncatedBytes,
      };
    }

    /**
     * Replays a single loaded frame slice into `processor`.
     *
     * @param {number} index
     * @param {{ executeBatch?: Function, executeCommandBuffer?: Function, execute?: Function }} processor
     */
    replayFrame(index, processor) {
      const invoke = resolveProcessorInvoker(processor);
      if (!Number.isInteger(index) || index < 0 || index >= this._frames.length) {
        throw new RangeError(
          `Frame index ${index} out of range (loaded frames: ${this._frames.length})`
        );
      }

      const frame = this._frames[index];
      const sliceCopy = copyBytes(frame.bytes);
      const startMs = this._now();
      let ok = true;
      let error = null;
      let result = null;

      try {
        const ret = invoke(sliceCopy);
        if (ret !== undefined) {
          result = ret;
        }
      } catch (err) {
        ok = false;
        error = formatErrorMessage(err);
      }

      const rawElapsed = this._now() - startMs;
      const durationMs = Number.isFinite(rawElapsed) && rawElapsed >= 0 ? rawElapsed : 0;

      this._replayCount += 1;
      if (ok) {
        this._replaySucceeded += 1;
      } else {
        this._replayFailed += 1;
        if (this._replayErrors.length < MAX_REPLAY_ERROR_ENTRIES) {
          this._replayErrors.push({ frameIndex: index, error });
        }
      }
      this._replayTotalDurationMs += durationMs;
      this._replayTotalPackets += frame.packetCount;
      this._replayTotalBytes += frame.byteLength;

      return {
        frameIndex: index,
        packetCount: frame.packetCount,
        byteLength: frame.byteLength,
        opcodeCounts: cloneCounts(frame.opcodeCounts),
        hasPresent: frame.hasPresent,
        truncated: frame.truncated,
        ok,
        error,
        durationMs,
        result,
      };
    }

    /**
     * Replays all loaded frames in order into `processor` and returns per-frame
     * results plus aggregate execution telemetry.
     *
     * @param {{ executeBatch?: Function, executeCommandBuffer?: Function, execute?: Function }} processor
     * @param {{ stopOnError?: boolean }} [options]
     */
    replayAll(processor, options = {}) {
      resolveProcessorInvoker(processor);
      const opts = options || {};
      const stopOnError = Boolean(opts.stopOnError);

      const results = [];
      const errors = [];
      const opcodeCounts = {};
      let succeededFrames = 0;
      let failedFrames = 0;
      let totalPackets = 0;
      let totalBytes = 0;
      let totalDurationMs = 0;
      let truncatedFrames = 0;

      for (let i = 0; i < this._frames.length; i++) {
        const frameRes = this.replayFrame(i, processor);
        results.push(frameRes);
        totalPackets += frameRes.packetCount;
        totalBytes += frameRes.byteLength;
        totalDurationMs += frameRes.durationMs;
        if (frameRes.truncated) {
          truncatedFrames += 1;
        }
        const keys = Object.keys(frameRes.opcodeCounts);
        for (let k = 0; k < keys.length; k++) {
          const opName = keys[k];
          opcodeCounts[opName] = (opcodeCounts[opName] || 0) + frameRes.opcodeCounts[opName];
        }
        if (frameRes.ok) {
          succeededFrames += 1;
        } else {
          failedFrames += 1;
          errors.push({ frameIndex: frameRes.frameIndex, error: frameRes.error });
          if (stopOnError) {
            break;
          }
        }
      }

      return {
        ok: failedFrames === 0,
        frameCount: this._frames.length,
        replayedFrames: results.length,
        succeededFrames,
        failedFrames,
        totalPackets,
        totalBytes,
        totalDurationMs,
        opcodeCounts,
        truncatedFrames,
        payloadsOmitted: Boolean(this._sidecar && this._sidecar.payloadsOmitted),
        omittedPayloadCount: this._sidecar ? this._sidecar.omitted.length : 0,
        omittedBytes: this._sidecar ? this._sidecar.omittedBytes : 0,
        errors,
        frames: results,
      };
    }

    /**
     * Returns a JSON-safe summary of the loaded trace, normalized sidecar (if any),
     * and cumulative replay telemetry.
     */
    getSummary() {
      return {
        abiVersion: ABI_VERSION,
        loaded: this._loaded,
        frameCount: this._frames.length,
        completeFrameCount: this._completeFrameCount,
        truncatedFrameCount: this._truncatedFrameCount,
        totalBytes: this._totalBytes,
        sourceByteLength: this._sourceByteLength,
        totalPackets: this._totalPackets,
        opcodeCounts: cloneCounts(this._opcodeCounts),
        sidecar: this._sidecar ? cloneSidecar(this._sidecar) : null,
        payloadsOmitted: Boolean(this._sidecar && this._sidecar.payloadsOmitted),
        omittedPayloadCount: this._sidecar ? this._sidecar.omitted.length : 0,
        omittedBytes: this._sidecar ? this._sidecar.omittedBytes : 0,
        replay: {
          replayedFrames: this._replayCount,
          succeededFrames: this._replaySucceeded,
          failedFrames: this._replayFailed,
          totalDurationMs: this._replayTotalDurationMs,
          totalPackets: this._replayTotalPackets,
          totalBytes: this._replayTotalBytes,
          errors: this._replayErrors.map((e) => ({
            frameIndex: e.frameIndex,
            error: e.error,
          })),
        },
      };
    }
  }

  const exportsObj = {
    GpuFrameRecorder,
    GpuTraceReplayer,
    createInterceptor,
    splitTraceIntoFrames,
    parseFrameCaptureSidecar,
    FRAME_CAPTURE_SCHEMA,
    FRAME_CAPTURE_SCHEMA_VERSION,
    ABI_VERSION,
    PACKET_HEADER_BYTES,
    WRITE_TEXTURE_HEADER_BYTES,
    DEFAULT_START_FRAME,
    DEFAULT_MAX_FRAMES,
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_RECORDED_BYTES,
    DEFAULT_SKIP_WRITE_TEXTURE_ABOVE_BYTES,
    DEFAULT_SPIKE_BUDGET_MS,
    DEFAULT_SPIKE_MAX_SNAPSHOTS,
    OPCODES,
    OPCODE_NAMES,
    getOpcodeName,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6GpuRecorder = exportsObj;
  } else if (root) {
    root.PlayGta6GpuRecorder = exportsObj;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
