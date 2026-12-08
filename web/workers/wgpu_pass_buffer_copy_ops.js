'use strict';

// #2419 CopyBuffer (kGpuOpcodeCopyBuffer = 57, runtime/abi/playgta6_abi.h): one packet per runtime
// buffer copy (ro_pack entry / header copies, dyn-heap arena refreshes, relocation-home copies,
// GPU-ordered CopyBufferRegion) where the runtime used to send a params WriteBuffer +
// SetComputePipeline + SetBindGroup2 + DispatchCompute. The packet queues a 'copyBuffer' pass
// command; at replay a run of consecutive copies is encoded with copyBufferToBuffer outside any pass.
// An open render pass ends first. An open compute pass ends and is reopened after the run with the
// same pipeline and bind groups 0..3 with their dynamic offsets (_reopenComputePassAround), so the
// dispatches that follow see the state they had. The runtime relies on it: after a run of copy
// packets it sets a pipeline or group only when the stage's own state changed
// (runtime/gpu/state_bridge.cpp prepare_ro_pack).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6WgpuPassBufferCopyOps) and Node CommonJS.
(function (root) {
  const OPCODE_COPY_BUFFER = 57;
  const COPY_BUFFER_PAYLOAD_BYTES = 32;
  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const BUFFER_USAGE_COPY_DST = 0x0008;

  function readU64(view, off) {
    return view.getUint32(off, true) + view.getUint32(off + 4, true) * 0x100000000;
  }

  function bufferUsage(processor, id, buffer) {
    if (typeof buffer.usage === 'number' && buffer.usage !== 0) return buffer.usage;
    const meta = processor._bufferMeta ? processor._bufferMeta.get(id) : null;
    return meta && typeof meta.usage === 'number' ? meta.usage : -1;
  }

  function bufferBytes(processor, id, buffer) {
    if (typeof buffer.size === 'number') return buffer.size;
    const meta = processor._bufferMeta ? processor._bufferMeta.get(id) : null;
    return meta && typeof meta.byteSize === 'number' ? meta.byteSize : -1;
  }

  /** Why `cmd` cannot be encoded as copyBufferToBuffer, or null. Usage / size checks only when known. */
  function copyBufferError(processor, cmd, src, dst) {
    if (!src || src.destroyed === true) return `unknown source buffer ${cmd.srcBufferId}`;
    if (!dst || dst.destroyed === true) return `unknown destination buffer ${cmd.bufferId}`;
    if (src === dst) return `source and destination are one buffer (${cmd.srcBufferId})`;
    if (cmd.size <= 0 || cmd.size % 4 !== 0 || cmd.srcOffset % 4 !== 0 || cmd.offset % 4 !== 0) {
      return `offsets ${cmd.srcOffset} -> ${cmd.offset} and size ${cmd.size} must be multiples of 4`;
    }
    const srcUsage = bufferUsage(processor, cmd.srcBufferId, src);
    if (srcUsage !== -1 && (srcUsage & BUFFER_USAGE_COPY_SRC) === 0) {
      return `source buffer ${cmd.srcBufferId} lacks COPY_SRC usage`;
    }
    const dstUsage = bufferUsage(processor, cmd.bufferId, dst);
    if (dstUsage !== -1 && (dstUsage & BUFFER_USAGE_COPY_DST) === 0) {
      return `destination buffer ${cmd.bufferId} lacks COPY_DST usage`;
    }
    const srcBytes = bufferBytes(processor, cmd.srcBufferId, src);
    const dstBytes = bufferBytes(processor, cmd.bufferId, dst);
    if ((srcBytes !== -1 && cmd.srcOffset + cmd.size > srcBytes) || (dstBytes !== -1 && cmd.offset + cmd.size > dstBytes)) {
      return `range out of bounds (${cmd.srcOffset}+${cmd.size} of ${srcBytes}, ${cmd.offset}+${cmd.size} of ${dstBytes})`;
    }
    return null;
  }

  /**
   * True when the command after a copyBuffer run is guaranteed to end or bypass any open compute
   * pass (BeginRenderPass, EndRenderPass, Present / end-of-flush, Readback, texture/query ops,
   * or render-only draw commands), so reopening an empty 0-dispatch compute pass would be pure waste.
   */
  function shouldSkipComputePassReopen(nextCmd, endSkipsReopen) {
    if (!nextCmd) return endSkipsReopen === true;
    const t = nextCmd.type;
    if (
      t === 'beginRenderPass' ||
      t === 'endRenderPass' ||
      t === 'present' ||
      t === 'readback' ||
      t === 'copyTexture' ||
      t === 'clearTexture' ||
      t === 'copyBufferToTexture' ||
      t === 'copyTextureToBuffer' ||
      t === 'resolveQuerySet' ||
      t === 'setPipeline' ||
      t === 'setVertexBuffer' ||
      t === 'setIndexBuffer' ||
      t === 'setViewport' ||
      t === 'setScissorRect' ||
      t === 'setBlendConstant' ||
      t === 'setStencilReference' ||
      t === 'draw' ||
      t === 'drawIndexed' ||
      t === 'drawIndirect' ||
      t === 'drawIndexedIndirect'
    ) {
      return true;
    }
    const kind =
      (nextCmd._wgpuMeta && nextCmd._wgpuMeta.kind) ||
      nextCmd._rsPassOp ||
      nextCmd.kind ||
      null;
    if (
      kind === 'beginRenderPass' ||
      kind === 'endRenderPass' ||
      kind === 'copyTexture' ||
      kind === 'CopyTexture' ||
      kind === 'CopyTextureTranscode' ||
      kind === 'clearTexture' ||
      kind === 'ClearTexture' ||
      kind === 'copyBufferToTexture' ||
      kind === 'OrderedWriteTexture' ||
      kind === 'copyTextureToBuffer' ||
      kind === 'resolveQuerySet' ||
      kind === 'ResolveQuerySet'
    ) {
      return true;
    }
    return false;
  }

  function installWgpuPassBufferCopyOps(TargetProto) {
    /** Queues a CopyBuffer packet as a 'copyBuffer' pass command (dst in bufferId / offset). */
    TargetProto.queueCopyBuffer = function queueCopyBuffer(processor, view, payloadOffset, payloadBytes) {
      if (payloadBytes < COPY_BUFFER_PAYLOAD_BYTES) {
        processor._recordOpValidationError(
          'CopyBuffer',
          `truncated payload (${payloadBytes}B < ${COPY_BUFFER_PAYLOAD_BYTES}B)`
        );
        return;
      }
      const cmd = processor._acquirePassCommand('copyBuffer');
      cmd.bufferId = view.getUint32(payloadOffset, true);
      cmd.srcBufferId = view.getUint32(payloadOffset + 4, true);
      cmd.offset = readU64(view, payloadOffset + 8);
      cmd.srcOffset = readU64(view, payloadOffset + 16);
      cmd.size = readU64(view, payloadOffset + 24);
      processor._passCommands.push(cmd);
      this._copyBufferPackets = (this._copyBufferPackets || 0) + 1;
    };

    TargetProto._encodeCopyBuffer = function _encodeCopyBuffer(processor, encoder, cmd) {
      const src = processor.buffers.get(cmd.srcBufferId);
      const dst = processor.buffers.get(cmd.bufferId);
      const error = copyBufferError(processor, cmd, src, dst);
      if (error !== null) {
        this._copyBufferErrors = (this._copyBufferErrors || 0) + 1;
        processor._recordOpValidationError('CopyBuffer', error);
        return;
      }
      try {
        encoder.copyBufferToBuffer(src, cmd.srcOffset, dst, cmd.offset, cmd.size);
        this._copyBufferCopies = (this._copyBufferCopies || 0) + 1;
      } catch (err) {
        this._copyBufferErrors = (this._copyBufferErrors || 0) + 1;
        processor._recordOpValidationError('CopyBuffer', err);
      }
    };

    TargetProto._encodeCopyBufferSlice = function _encodeCopyBufferSlice(processor, encoder, cmds, startIdx, endIdx) {
      for (let k = startIdx; k <= endIdx; k += 1) this._encodeCopyBuffer(processor, encoder, cmds[k]);
      return true;
    };

    /**
     * Encodes cmds[i] and the 'copyBuffer' commands right after it; returns the index of the last one.
     * Zero per-run closure allocation. Skips reopening an empty compute pass when the next command
     * is render/end/present work (or end-of-flush when `endSkipsReopen === true`).
     */
    TargetProto.encodeCopyBufferRun = function encodeCopyBufferRun(processor, cmds, i, rsExt, endSkipsReopen = false) {
      let last = i;
      while (last + 1 < cmds.length && cmds[last + 1] && cmds[last + 1].type === 'copyBuffer') last += 1;
      const ps = processor._presentState;
      if (!ps || !ps.encoder) {
        this._copyBufferErrors = (this._copyBufferErrors || 0) + (last - i + 1);
        processor._recordOpValidationError('CopyBuffer', 'no command encoder');
        return last;
      }
      if (ps.activePass && ps.activePassKind === 'compute') {
        const nextCmd = last + 1 < cmds.length ? cmds[last + 1] : null;
        if (shouldSkipComputePassReopen(nextCmd, endSkipsReopen)) {
          processor._endPresentActivePass();
          if (ps.encoder) this._encodeCopyBufferSlice(processor, ps.encoder, cmds, i, last);
          this._copyBufferReopenSkips = (this._copyBufferReopenSkips || 0) + 1;
        } else {
          if (!this._boundCopyRunCallback) {
            this._boundCopyRunCallback = (encoder) =>
              this._encodeCopyBufferSlice(
                this._copyRunProc,
                encoder,
                this._copyRunCmds,
                this._copyRunStart,
                this._copyRunEnd
              );
          }
          this._copyRunProc = processor;
          this._copyRunCmds = cmds;
          this._copyRunStart = i;
          this._copyRunEnd = last;
          try {
            this._reopenComputePassAround(processor, rsExt, this._boundCopyRunCallback);
          } finally {
            this._copyRunProc = null;
            this._copyRunCmds = null;
          }
        }
      } else {
        if (ps.activePass || ps.activePassKind !== null) processor._endPresentActivePass();
        if (ps.encoder) this._encodeCopyBufferSlice(processor, ps.encoder, cmds, i, last);
      }
      this._copyBufferRuns = (this._copyBufferRuns || 0) + 1;
      return last;
    };
  }

  const api = {
    OPCODE_COPY_BUFFER,
    COPY_BUFFER_PAYLOAD_BYTES,
    copyBufferError,
    shouldSkipComputePassReopen,
    installWgpuPassBufferCopyOps,
  };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6WgpuPassBufferCopyOps = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
