'use strict';

// SAB ring attachment/draining, command-view/buffer/batch execution, submit
// split, and primary opcode packet dispatch extracted from
// web/workers/wgpu_pass_dispatch.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassStreamOps) and Node.js CommonJS (module.exports).

(function (root) {
  // Wave 6G-1 (#2419): Raised 256 -> 1024 so time-sliced drain budgets govern yielding cleanly
  // without arbitrary 16k-packet cutoffs on ~80k-packet 3D frames.
  const MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN = 1024;
  const LEGACY_PASS_DISPATCH_DRAIN_BATCH_CAP = 256;
  const GPU_OPCODE_PRESENT = 7;
  // GpuPacketHeader::flags bit 0 (runtime/abi/playgta6_abi.h kGpuPacketFlagNonBlockingReadback).
  const GPU_PACKET_FLAG_NON_BLOCKING_READBACK = 1;

  function installWgpuPassStreamOps(TargetProto, deps) {
    const {
      CLEAR_TEXTURE_PAYLOAD_BYTES,
      COPY_TEXTURE_PAYLOAD_BYTES,
      DEFAULT_CLEAR_COLOR,
      DRAIN_RING_REUSE_OPTS,
      INDEX_FORMAT_NAMES,
      MAX_BATCH_SLICE_POOL_SIZE,
      MAX_ZERO_ALLOC_RING_DRAIN_BATCHES,
      OPCODES,
      OPCODE_CLEAR_TEXTURE,
      OPCODE_COPY_TEXTURE,
      OPCODE_NAMES,
      OPCODE_SUBMIT_SPLIT,
      OPCODE_COPY_BUFFER,
      REPLAY_OPCODE_MASK,
      opcodeLabel,
      readUint64AsNumber,
      resolveCommandInputSlice,
      scanCommandViewPresents,
      syncDeviceRecoveryGenerationOnRingAttach,
      invalidateBglCompatMemoForId,
    } = deps;
    const maxRingDrainBatches =
      typeof MAX_ZERO_ALLOC_RING_DRAIN_BATCHES === 'number' &&
      MAX_ZERO_ALLOC_RING_DRAIN_BATCHES > 0 &&
      MAX_ZERO_ALLOC_RING_DRAIN_BATCHES !== LEGACY_PASS_DISPATCH_DRAIN_BATCH_CAP
        ? MAX_ZERO_ALLOC_RING_DRAIN_BATCHES
        : MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN;
    const hasStandardPresentOpcode = !OPCODES || OPCODES.PRESENT === GPU_OPCODE_PRESENT;

    function flushCoalescedBufferWrites(processor) {
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.flushPendingWrites === 'function') {
        helper.flushPendingWrites();
      }
    }

    function flushCoalescedBufferWritesForBuffer(processor, buffer, bufferId) {
      const helper = processor && processor._stagingHelper;
      if (!helper) return;
      if (typeof helper.flushPendingWritesForBuffer === 'function') {
        helper.flushPendingWritesForBuffer(buffer !== undefined && buffer !== null ? buffer : bufferId);
      } else if (typeof helper.flushPendingWrites === 'function') {
        helper.flushPendingWrites();
      }
    }

    function ringHasUnreadBytes(ring, reportedRemaining) {
      if (reportedRemaining > 0) return true;
      if (ring && typeof ring.availableBytes === 'function') {
        try {
          return ring.availableBytes() > 0;
        } catch (_) {
          return false;
        }
      }
      return false;
    }

    function hasPendingBlockingRecordedReadbacks(processor) {
      const list = processor && processor._recordedReadbacks;
      if (!Array.isArray(list) || list.length === 0) return false;
      for (let i = 0, len = list.length; i < len; i += 1) {
        const entry = list[i];
        if (entry && !(entry.req && entry.req.nonBlocking === true)) return true;
      }
      return false;
    }

    TargetProto.dispatchSingleRingPacket = function dispatchSingleRingPacket(processor, view, pktStart, opcode, payloadBytes) {
      const payloadOffset = pktStart + 8;
      const totalPktBytes = 8 + payloadBytes;
      if (processor._deviceRecovering) {
        processor._droppedWhileRecoveringCount += 1;
        if (processor._resourceReplayEnabled && !processor._replayingResources) {
          const replayKind = opcode < 64 ? REPLAY_OPCODE_MASK[opcode] : 0;
          if (replayKind === 1 || (replayKind === 2 && processor._shadowBufferReplayEnabled)) {
            processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
          }
        }
        return true;
      }
      processor._packetCount += 1;
      processor._bytesProcessed += totalPktBytes;
      let deferWriteShadow = false;
      if (processor._resourceReplayEnabled && !processor._replayingResources) {
        const replayKind = opcode < 64 ? REPLAY_OPCODE_MASK[opcode] : 0;
        if (replayKind === 1) {
          if (opcode === OPCODES.CREATE_BUFFER && payloadBytes >= 4) {
            const createBufId = view.getUint32(payloadOffset, true);
            const prevBuf = processor.buffers.get(createBufId);
            if (prevBuf !== undefined) {
              flushCoalescedBufferWritesForBuffer(processor, prevBuf, createBufId);
            }
          }
          processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
        } else if (replayKind === 2 && processor._shadowBufferReplayEnabled) {
          deferWriteShadow = true;
        }
      }
      processor._deferWriteBufferShadowMirror = deferWriteShadow;
      processor._drainIntoPresents += processor._dispatchPacket(opcode, view, payloadOffset, payloadBytes);
      processor._deferWriteBufferShadowMirror = false;
      if (processor._deviceRecovering) {
        return false;
      }
      return true;
    };

    TargetProto.attachRing = function attachRing(processor, ringOrSab, options = {}) {
      if (options && typeof options.preferDrainInto === 'boolean') {
        processor._preferDrainInto = options.preferDrainInto;
      }
      if (
        ringOrSab &&
        (typeof ringOrSab.drainInto === 'function' ||
          typeof ringOrSab.drainBatchZeroAlloc === 'function' ||
          typeof ringOrSab.drainTo === 'function')
      ) {
        processor.ring = ringOrSab;
        if (syncDeviceRecoveryGenerationOnRingAttach) {
          syncDeviceRecoveryGenerationOnRingAttach(processor, processor.ring);
        }
        return processor.ring;
      }
      const RingCtor = this._resolveGpuRingBuffer(options.GpuRingBuffer || processor._GpuRingBuffer);
      const ctorOptions = {};
      if (options.byteOffset !== undefined) {
        ctorOptions.byteOffset = options.byteOffset;
      }
      if (options.initialize !== undefined) {
        ctorOptions.initialize = options.initialize;
      }
      if (options.capacityBytes !== undefined) {
        ctorOptions.capacityBytes = options.capacityBytes;
      }
      processor.ring = new RingCtor(ringOrSab, ctorOptions);
      if (syncDeviceRecoveryGenerationOnRingAttach) {
        syncDeviceRecoveryGenerationOnRingAttach(processor, processor.ring);
      }
      return processor.ring;
    };

    TargetProto.drainRing = function drainRing(processor, options = null) {
      const reuseResult = Boolean(options && options.reuseResult === true);
      if (processor._destroyed || !processor.ring || !processor.device || !processor.ctx) {
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = 0;
          out.bytesDrained = 0;
          return out;
        }
        return { frameCount: processor.frameCount, presents: 0, bytesDrained: 0 };
      }
      let presents = 0;
      const hasDrainInto = typeof processor.ring.drainInto === 'function';
      const hasDrainBatchZeroAlloc = typeof processor.ring.drainBatchZeroAlloc === 'function';
      const useDrainInto =
        hasDrainInto &&
        (options && options.useDrainInto === true
          ? true
          : options && options.useDrainInto === false
            ? false
            : !hasDrainBatchZeroAlloc || processor._preferDrainInto === true);

      // Wave-5/6 (#2191): Single-pass zero-copy per-packet ring draining via `drainInto`.
      if (useDrainInto) {
        let bytesDrained = 0;
        let lastRemainingBytes = 0;
        let stoppedBySlicer = false;
        processor._deferReadbackFlushDepth = (processor._deferReadbackFlushDepth || 0) + 1;
        try {
          for (let batch = 0; batch < maxRingDrainBatches; batch += 1) {
            processor._drainIntoPresents = 0;
            const res = processor.ring.drainInto(processor._onDrainIntoPacket, processor._drainIntoOpts);
            presents += processor._drainIntoPresents;
            const batchBytes =
              res && typeof res === 'object' && typeof res.bytes === 'number'
                ? res.bytes
                : typeof res === 'number' && Number.isFinite(res)
                  ? res
                  : 0;
            if (batchBytes > 0) {
              bytesDrained += batchBytes;
              processor._zeroAllocDrains += 1;
              processor._drainIntoDrains += 1;
            }
            const remainingBytes =
              res && typeof res === 'object' && typeof res.remainingBytes === 'number'
                ? res.remainingBytes
                : 0;
            lastRemainingBytes = remainingBytes;
            if (batchBytes <= 0 || remainingBytes <= 0) {
              break;
            }
            // #2419: time-sliced drain (ring_drain_slicer.js) stops at a batch boundary past its deadline.
            if (processor._drainSlicer && processor._drainSlicer.expired()) {
              stoppedBySlicer = true;
              break;
            }
          }
        } finally {
          processor._deferReadbackFlushDepth -= 1;
        }
        flushCoalescedBufferWrites(processor);
        if (processor._readbackFlushWanted && !processor._deferReadbackFlushDepth) {
          if (!stoppedBySlicer && ringHasUnreadBytes(processor.ring, lastRemainingBytes)) {
            processor._deferredReadbackFlushes = (processor._deferredReadbackFlushes || 0) + 1;
          } else {
            processor._flushReadbacksNow();
          }
        }
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = presents;
          out.bytesDrained = bytesDrained;
          return out;
        }
        return { frameCount: processor.frameCount, presents, bytesDrained };
      }

      // W284 / W359: Prefer zero-alloc direct-view span draining when supported by the attached ring.
      if (hasDrainBatchZeroAlloc) {
        let bytesDrained = 0;
        let lastRemainingBytes = 0;
        let stoppedBySlicer = false;
        processor._deferReadbackFlushDepth = (processor._deferReadbackFlushDepth || 0) + 1;
        try {
          for (let batch = 0; batch < maxRingDrainBatches; batch += 1) {
            processor._zeroAllocDrainPresents = 0;
            processor._zeroAllocDrainSpanBytes = 0;
            const res = processor.ring.drainBatchZeroAlloc(
              processor._onZeroAllocDrainSpan,
              processor._zeroAllocDrainOpts
            );
            presents += processor._zeroAllocDrainPresents;
            const batchBytes =
              res && typeof res === 'object' && typeof res.bytes === 'number'
                ? res.bytes
                : typeof res === 'number' && Number.isFinite(res)
                  ? res
                  : processor._zeroAllocDrainSpanBytes;
            if (batchBytes > 0) {
              bytesDrained += batchBytes;
              processor._zeroAllocDrains += 1;
            }
            const remainingBytes =
              res && typeof res === 'object' && typeof res.remainingBytes === 'number'
                ? res.remainingBytes
                : 0;
            lastRemainingBytes = remainingBytes;
            if (batchBytes <= 0 || remainingBytes <= 0) {
              break;
            }
            // #2419: time-sliced drain (ring_drain_slicer.js) stops at a batch boundary past its deadline.
            if (processor._drainSlicer && processor._drainSlicer.expired()) {
              stoppedBySlicer = true;
              break;
            }
          }
        } finally {
          processor._deferReadbackFlushDepth -= 1;
        }
        flushCoalescedBufferWrites(processor);
        if (processor._readbackFlushWanted && !processor._deferReadbackFlushDepth) {
          if (!stoppedBySlicer && ringHasUnreadBytes(processor.ring, lastRemainingBytes)) {
            processor._deferredReadbackFlushes = (processor._deferredReadbackFlushes || 0) + 1;
          } else {
            processor._flushReadbacksNow();
          }
        }
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = presents;
          out.bytesDrained = bytesDrained;
          return out;
        }
        return { frameCount: processor.frameCount, presents, bytesDrained };
      }
      const coalesceRing = processor._coalescePresentsEnabled !== false;
      let bytesDrained = 0;
      processor._deferReadbackFlushDepth = (processor._deferReadbackFlushDepth || 0) + 1;
      try {
        bytesDrained = processor.ring.drainTo((bytes) => {
          if (processor.executeCommandBuffer !== (this._processorProto ? this._processorProto.executeCommandBuffer : Object.getPrototypeOf(processor).executeCommandBuffer)) {
            const result = processor.executeCommandBuffer(bytes, DRAIN_RING_REUSE_OPTS);
            presents += result.presents;
            return;
          }
          const view = processor._getCachedDataView(bytes.buffer);
          presents += processor._executeCommandView(
            view,
            bytes.byteOffset,
            bytes.byteOffset + bytes.byteLength,
            coalesceRing,
            false
          );
        });
      } finally {
        processor._deferReadbackFlushDepth -= 1;
      }
      flushCoalescedBufferWrites(processor);
      if (processor._readbackFlushWanted && !processor._deferReadbackFlushDepth) {
        if (ringHasUnreadBytes(processor.ring, 0)) {
          processor._deferredReadbackFlushes = (processor._deferredReadbackFlushes || 0) + 1;
        } else {
          processor._flushReadbacksNow();
        }
      }
      if (reuseResult) {
        const out = processor._drainRingResultScratch;
        out.frameCount = processor.frameCount;
        out.presents = presents;
        out.bytesDrained = bytesDrained;
        return out;
      }
      return { frameCount: processor.frameCount, presents, bytesDrained };
    };

    /**
     * Wave-4 (#663): Zero-alloc header walk counting OPCODES.PRESENT packets in [startOffset, endOffset).
     */
    TargetProto.scanCommandViewPresents = function scanCommandViewPresents(processor, view, startOffset, endOffset) {
      const out = processor._presentScanScratch;
      out.count = 0;
      out.lastOffset = -1;
      if (!view) {
        return out;
      }
      let offset = startOffset;
      while (offset + 8 <= endOffset) {
        const opcode = view.getUint16(offset, true);
        const payloadBytes = view.getUint32(offset + 4, true);
        const payloadOffset = offset + 8;
        if (payloadOffset + payloadBytes > endOffset) {
          break;
        }
        if (opcode === OPCODES.PRESENT) {
          out.count += 1;
          out.lastOffset = offset;
        }
        offset = payloadOffset + payloadBytes;
      }
      return out;
    };

    TargetProto.executeCommandView = function executeCommandView(
      processor,
      view,
      startOffset,
      endOffset,
      coalescePresents = false,
      deferFinalPresent = false,
      preScannedPresents = null
    ) {
      if (processor._deviceRecovering) {
        // W100: drop submissions for the lost device while recovery is in flight.
        processor._droppedWhileRecoveringCount += 1;
        // W104 / W346: resources the guest creates meanwhile are still recorded for replay
        // only when resource replay is enabled.
        if (view && processor._resourceReplayEnabled && !processor._replayingResources) {
          processor._recordReplayPacketsFrom(view, startOffset, endOffset);
        }
        return 0;
      }

      let offset = startOffset;
      let presents = 0;

      let lastPresentOffset = -1;
      let shouldCoalesceIntermediate = false;
      if (deferFinalPresent || coalescePresents) {
        let scan = preScannedPresents;
        if (scan === null) {
          const activeSpan = hasStandardPresentOpcode && processor.ring ? processor.ring._activeSpan : null;
          if (
            activeSpan &&
            activeSpan.presentScanned === true &&
            activeSpan.dataView === view &&
            activeSpan.viewOffset === startOffset &&
            activeSpan.viewOffset + activeSpan.byteLength === endOffset
          ) {
            if (activeSpan.presentScan) {
              scan = activeSpan.presentScan;
            } else {
              scan = processor._presentScanScratch;
              scan.count = activeSpan.presentCount | 0;
              scan.lastOffset =
                typeof activeSpan.lastPresentOffset === 'number' ? activeSpan.lastPresentOffset : -1;
            }
          } else {
            scan = processor._scanCommandViewPresents(view, startOffset, endOffset);
          }
        }
        const scanCount =
          typeof scan.count === 'number' ? scan.count : (scan.presentCount | 0);
        const scanLastOffset =
          typeof scan.lastOffset === 'number'
            ? scan.lastOffset
            : typeof scan.lastPresentOffset === 'number'
              ? scan.lastPresentOffset
              : -1;
        if (deferFinalPresent) {
          shouldCoalesceIntermediate = scanCount >= 1;
          lastPresentOffset = -1;
        } else if (scanCount > 1) {
          shouldCoalesceIntermediate = true;
          lastPresentOffset = scanLastOffset;
        }
      }

      const prevPendingHints = processor._pendingCommandStreamShaderProfiles;
      const prevPendingView = processor._pendingCommandStreamView;
      const prevPendingStart = processor._pendingCommandStreamStartOffset;
      const prevPendingEnd = processor._pendingCommandStreamEndOffset;
      const prevPendingScanned = processor._pendingCommandStreamScanned;
      // W346: Defer fallback profile lookahead scanning until a CreateShaderModule packet
      // actually misses the WGSL pack; steady-state & pack-backed submissions walk once.
      processor._pendingCommandStreamShaderProfiles = null;
      processor._pendingCommandStreamView = view;
      processor._pendingCommandStreamStartOffset = startOffset;
      processor._pendingCommandStreamEndOffset = endOffset;
      processor._pendingCommandStreamScanned = false;
      const profileOps = processor._stallProfileActive === true;
      let detailedTiming = profileOps && processor._stallProfileDetailed === true;
      try {
        while (offset + 8 <= endOffset) {
          const opcode = view.getUint16(offset, true);
          const payloadBytes = view.getUint32(offset + 4, true);
          const payloadOffset = offset + 8;
          if (payloadOffset + payloadBytes > endOffset) {
            processor._recordOpValidationError(
              'CommandStream',
              `truncated packet ${opcodeLabel(opcode)} (need ${payloadBytes}B, remaining ${endOffset - payloadOffset}B)`
            );
            break;
          }

          const totalPktBytes = 8 + payloadBytes;
          processor._packetCount += 1;
          processor._bytesProcessed += totalPktBytes;

          const slot = opcode <= 63 ? opcode : 64;
          if (profileOps) {
            processor._stallBatchPackets += 1;
            processor._stallBatchBytes += totalPktBytes;
            processor._stallOpCount[slot] += 1;
            processor._stallOpBytes[slot] += totalPktBytes;
            if (!detailedTiming && (processor._stallBatchPackets & 127) === 0) {
              if (processor._getNowMs() - processor._stallExecStartMs >= 250) {
                detailedTiming = true;
                processor._stallProfileDetailed = true;
              }
            }
          }

          const tPktStart = detailedTiming ? processor._getNowMs() : 0;
          let deferWriteShadow = false;
          if (processor._resourceReplayEnabled && !processor._replayingResources) {
            const replayKind = opcode < 64 ? REPLAY_OPCODE_MASK[opcode] : 0;
            if (replayKind === 1) {
              if (opcode === OPCODES.CREATE_BUFFER && payloadBytes >= 4) {
                const createBufId = view.getUint32(payloadOffset, true);
                const prevBuf = processor.buffers.get(createBufId);
                if (prevBuf !== undefined) {
                  flushCoalescedBufferWritesForBuffer(processor, prevBuf, createBufId);
                }
              }
              processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
            } else if (replayKind === 2 && processor._shadowBufferReplayEnabled) {
              deferWriteShadow = true;
            }
          }
          if (
            opcode === OPCODES.PRESENT &&
            shouldCoalesceIntermediate &&
            (deferFinalPresent || offset < lastPresentOffset) &&
            !processor._readbackFlushWanted &&
            !hasPendingBlockingRecordedReadbacks(processor)
          ) {
            flushCoalescedBufferWrites(processor);
            processor._coalesceIntermediatePresent();
          } else {
            processor._deferWriteBufferShadowMirror = deferWriteShadow;
            presents += processor._dispatchPacket(opcode, view, payloadOffset, payloadBytes);
            processor._deferWriteBufferShadowMirror = false;
          }
          if (detailedTiming) {
            const tPktEnd = processor._getNowMs();
            const opDur = tPktEnd - tPktStart;
            processor._stallOpMs[slot] += opDur;
            if (opDur > processor._stallOpMaxMs[slot]) {
              processor._stallOpMaxMs[slot] = opDur;
            }
            if (opDur > processor._gpuStallWarnMs && processor._stallSlowPacketLogs < 10) {
              processor._stallSlowPacketLogs += 1;
              const resId = payloadBytes >= 4 ? view.getUint32(payloadOffset, true) : 0;
              let extra = '';
              if (opcode === OPCODES.WRITE_TEXTURE && payloadBytes >= 48) {
                const wtW = view.getUint32(payloadOffset + 20, true);
                const wtH = view.getUint32(payloadOffset + 24, true);
                const wtD = view.getUint32(payloadOffset + 28, true);
                const wtBpr = view.getUint32(payloadOffset + 32, true);
                const wtRpi = view.getUint32(payloadOffset + 36, true);
                const wtLen = view.getUint32(payloadOffset + 40, true);
                const tMeta = processor._textureMeta.get(resId);
                const fmt = tMeta ? tMeta.format : '?';
                const aPipe = processor.asyncPipelineCache;
                const pIn = aPipe && typeof aPipe._inFlight === 'number' ? aPipe._inFlight : 0;
                const pQ = aPipe && Array.isArray(aPipe._queue) ? aPipe._queue.length : 0;
                extra = ` tex=${wtW}x${wtH}x${wtD} fmt=${fmt} bpr=${wtBpr} rpi=${wtRpi} dataLen=${wtLen} pipeInFlight=${pIn} pipeQ=${pQ} shActive=${processor._activeRangedShaderCompiles} shQ=${processor._rangedShaderCompileQueue.length}`;
              }
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] slow packet: op=${opcodeLabel(opcode)} durMs=${Math.round(opDur)} payloadBytes=${payloadBytes} id=${resId} pktIdx=${processor._stallBatchPackets} frame=${processor.frameCount}${extra}`
              );
            }
            if (tPktEnd - processor._stallLastProgressMs >= Math.max(5000, processor._gpuStallWarnMs * 5)) {
              processor._stallLastProgressMs = tPktEnd;
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] GPU stall progress: elapsedMs=${Math.round(tPktEnd - processor._stallExecStartMs)} offset=${offset}/${endOffset} curOp=${opcodeLabel(opcode)} ${processor._formatStallProfileSummary()}`
              );
            }
          }

          offset = payloadOffset + payloadBytes;
          if (processor._deviceRecovering) {
            // W100: device loss detected mid-buffer; skip the remaining packets cleanly.
            // W104 / W346: still record the skipped resource packets when replay is enabled.
            if (processor._resourceReplayEnabled && !processor._replayingResources) {
              processor._recordReplayPacketsFrom(view, offset, endOffset);
            }
            break;
          }
        }
      } finally {
        processor._pendingCommandStreamShaderProfiles = prevPendingHints;
        processor._pendingCommandStreamView = prevPendingView;
        processor._pendingCommandStreamStartOffset = prevPendingStart;
        processor._pendingCommandStreamEndOffset = prevPendingEnd;
        processor._pendingCommandStreamScanned = prevPendingScanned;
      }
      flushCoalescedBufferWrites(processor);
      if (processor._readbackFlushWanted) {
        if (processor._deferReadbackFlushDepth > 0) {
          processor._deferredReadbackFlushes = (processor._deferredReadbackFlushes || 0) + 1;
        } else {
          processor._flushReadbacksNow();
        }
      }

      return presents;
    };

    TargetProto.resolveCommandInputSlice = function resolveCommandInputSlice(processor, input, byteLengthOpt, out = null) {
      if (input instanceof DataView) {
        if (out) {
          out.view = input;
          out.startOffset = 0;
          out.endOffset = input.byteLength;
          return out;
        }
        return { view: input, startOffset: 0, endOffset: input.byteLength };
      }
      if (
        input instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)
      ) {
        const view = processor._getCachedDataView(input);
        const optLen = typeof byteLengthOpt === 'number' ? byteLengthOpt : -1;
        const endOffset =
          optLen >= 0 && optLen <= input.byteLength && Number.isInteger(optLen)
            ? optLen
            : input.byteLength;
        if (out) {
          out.view = view;
          out.startOffset = 0;
          out.endOffset = endOffset;
          return out;
        }
        return { view, startOffset: 0, endOffset };
      }
      if (ArrayBuffer.isView(input)) {
        const view = processor._getCachedDataView(input.buffer);
        const startOffset = input.byteOffset;
        const endOffset = startOffset + input.byteLength;
        if (out) {
          out.view = view;
          out.startOffset = startOffset;
          out.endOffset = endOffset;
          return out;
        }
        return { view, startOffset, endOffset };
      }
      return null;
    };

    TargetProto.executeCommandBuffer = function executeCommandBuffer(processor, input, options = null) {
      const reuseResult = Boolean(options && options.reuseResult === true);
      if (processor._destroyed || !processor.device || !processor.ctx) {
        if (reuseResult) {
          const out = processor._executeResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = 0;
          return out;
        }
        return { frameCount: processor.frameCount, presents: 0 };
      }
      let view;
      let startOffset = 0;
      let endOffset = 0;
      if (input instanceof DataView) {
        view = input;
        startOffset = 0;
        endOffset = input.byteLength;
      } else if (
        input instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)
      ) {
        view = processor._getCachedDataView(input);
        startOffset = 0;
        const optLen =
          options && typeof options.byteLength === 'number' ? options.byteLength : -1;
        endOffset =
          optLen >= 0 && optLen <= input.byteLength && Number.isInteger(optLen)
            ? optLen
            : input.byteLength;
      } else if (ArrayBuffer.isView(input)) {
        view = processor._getCachedDataView(input.buffer);
        startOffset = input.byteOffset;
        endOffset = startOffset + input.byteLength;
      } else if (processor._deviceRecovering) {
        view = null;
      } else {
        throw new TypeError(
          'WgpuCommandProcessor.executeCommandBuffer expects an ArrayBuffer, SharedArrayBuffer, or ArrayBufferView'
        );
      }

      const deferFinalPresent = Boolean(options && options.deferFinalPresent === true);
      let coalescePresents = false;
      let preScannedPresents = null;
      if (options && typeof options.coalescePresents === 'boolean') {
        coalescePresents = options.coalescePresents;
      } else if (options && typeof options.coalescePresent === 'boolean') {
        coalescePresents = options.coalescePresent;
      } else if (!deferFinalPresent && processor._coalescePresentsEnabled && view && endOffset - startOffset >= 24) {
        // Coalesce stall backlogs of >= 3 Presents packed into a single buffer while keeping
        // explicit 2-frame command-buffer unit tests intact.
        preScannedPresents = processor._scanCommandViewPresents(view, startOffset, endOffset);
        if (preScannedPresents.count >= 3) {
          coalescePresents = true;
        }
      }

      const execStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
      const drawsBefore = processor._drawCallCount;
      const dispatchesBefore = processor._computeDispatchCount;
      const prevProfileActive = processor._stallProfileActive;
      const prevProfileDetailed = processor._stallProfileDetailed;
      const shouldProfileStall = processor._gpuStallWarnMs > 0 && !prevProfileActive;
      if (shouldProfileStall) {
        processor._resetStallProfileScratch();
        processor._stallProfileActive = true;
        // Never force per-packet performance.now() eagerly on >= 512 KiB Bink/render batches;
        // rely on lazy slow-batch promotion (>= 250 ms elapsed) inside executeCommandView.
        processor._stallProfileDetailed = false;
        processor._stallExecStartMs = execStartMs;
        processor._stallLastProgressMs = execStartMs;
      }
      let presents = 0;
      try {
        presents = processor._executeCommandView(
          view,
          startOffset,
          endOffset,
          coalescePresents,
          deferFinalPresent,
          preScannedPresents
        );
      } finally {
        processor._stallProfileActive = prevProfileActive;
        processor._stallProfileDetailed = prevProfileDetailed;
      }
      if (processor._gpuStallWarnMs > 0) {
        const execElapsedMs = processor._getNowMs() - execStartMs;
        if (execElapsedMs > processor._gpuStallWarnMs) {
          const detail = shouldProfileStall ? processor._formatStallProfileSummary() : null;
          processor._maybeWarnGpuStall(
            'executeCommandBuffer',
            execStartMs,
            null,
            processor._drawCallCount - drawsBefore,
            processor._computeDispatchCount - dispatchesBefore,
            detail
          );
        }
      }
      if (reuseResult) {
        const out = processor._executeResultScratch;
        out.frameCount = processor.frameCount;
        out.presents = presents;
        return out;
      }
      return { frameCount: processor.frameCount, presents };
    };

    /**
     * Wave-4 (#663): Execute a backlog of queued command batches in order while coalescing all
     * redundant intermediate Presents across the queue into at most one final swapchain Present.
     * All non-Present resource/state commands from every batch execute in exact order.
     */
    TargetProto.executeCommandBatches = function executeCommandBatches(processor, batches, options = null) {
      if (processor._destroyed || !processor.device || !processor.ctx || !Array.isArray(batches) || batches.length === 0) {
        return { frameCount: processor.frameCount, presents: 0, coalescedPresents: 0 };
      }
      const coalesce =
        options && typeof options.coalescePresents === 'boolean'
          ? options.coalescePresents
          : processor._coalescePresentsEnabled !== false;
      const beforeCoalesced = processor._coalescedPresents;

      const batchCount = batches.length;
      const pool = this._batchSlicePool;
      const slices = batchCount <= MAX_BATCH_SLICE_POOL_SIZE ? pool : new Array(batchCount);
      while (pool.length < Math.min(batchCount, MAX_BATCH_SLICE_POOL_SIZE)) {
        pool.push({ view: null, startOffset: 0, endOffset: 0 });
      }
      const useOwnResolver =
        processor._resolveCommandInputSlice ===
        (this._processorProto
          ? this._processorProto._resolveCommandInputSlice
          : Object.getPrototypeOf(processor)._resolveCommandInputSlice);
      let lastPresentBatchIdx = -1;
      let totalPresents = 0;
      try {
        for (let i = 0; i < batchCount; i += 1) {
          const item = batches[i];
          const raw =
            item && typeof item === 'object' && !(item instanceof ArrayBuffer) && !ArrayBuffer.isView(item)
              ? item.cmdBuffer || item.buffer || item.commands || item.data || null
              : item;
          const byteLen =
            item && typeof item === 'object' && typeof item.byteLength === 'number'
              ? item.byteLength
              : -1;
          let resolved = null;
          if (raw) {
            if (useOwnResolver && i < pool.length) {
              resolved = this.resolveCommandInputSlice(processor, raw, byteLen, pool[i]);
              if (!resolved) {
                pool[i].view = null;
              }
            } else {
              resolved = processor._resolveCommandInputSlice(raw, byteLen);
              if (slices === pool) {
                if (resolved) {
                  pool[i].view = resolved.view;
                  pool[i].startOffset = resolved.startOffset;
                  pool[i].endOffset = resolved.endOffset;
                  resolved = pool[i];
                } else {
                  pool[i].view = null;
                }
              } else {
                slices[i] = resolved;
              }
            }
          } else if (slices === pool) {
            pool[i].view = null;
          } else {
            slices[i] = null;
          }
          if (coalesce && resolved && resolved.view) {
            const scan = processor._scanCommandViewPresents(
              resolved.view,
              resolved.startOffset,
              resolved.endOffset
            );
            if (scan.count > 0) {
              lastPresentBatchIdx = i;
            }
          }
        }

        processor._deferReadbackFlushDepth = (processor._deferReadbackFlushDepth || 0) + 1;
        try {
          for (let i = 0; i < batchCount; i += 1) {
            const s = slices[i];
            if (!s || !s.view) {
              continue;
            }
            const deferFinal = coalesce && lastPresentBatchIdx >= 0 && i < lastPresentBatchIdx;
            const coalesceInternal = coalesce && lastPresentBatchIdx >= 0 && i <= lastPresentBatchIdx;
            totalPresents += processor._executeCommandView(
              s.view,
              s.startOffset,
              s.endOffset,
              coalesceInternal,
              deferFinal
            );
          }
        } finally {
          processor._deferReadbackFlushDepth -= 1;
        }
      } finally {
        const clearLimit = Math.min(batchCount, pool.length);
        for (let i = 0; i < clearLimit; i += 1) {
          pool[i].view = null;
        }
      }
      flushCoalescedBufferWrites(processor);
      if (processor._readbackFlushWanted && !processor._deferReadbackFlushDepth) {
        processor._flushReadbacksNow();
      }

      return {
        frameCount: processor.frameCount,
        presents: totalPresents,
        coalescedPresents: Math.max(0, processor._coalescedPresents - beforeCoalesced),
      };
    };

    /**
     * #2419: a WriteBuffer is applied when its packet arrives, ahead of the passes queued before it.
     * The runtime emits a submit split between command lists whose root-constant ring writes would
     * reuse an offset inside one span (runtime/gpu/ring_span_guard.h): submit the queued passes
     * now, without presenting, so the writes that follow land after them.
     */
    TargetProto.submitSplit = function submitSplit(processor) {
      this._submitSplits += 1;
      flushCoalescedBufferWrites(processor);
      if (processor._destroyed || !processor.device || !processor.ctx || processor._deviceRecovering) return;
      if (!processor._passCommands || processor._passCommands.length === 0) return;
      try {
        processor._flushPresent({ readbackOnly: true });
      } finally {
        processor._clearPassCommands();
      }
      this._submitSplitFlushes += 1;
    };

    /**
     * Dispatch one packet of a command stream. Returns the number of presents (0 or 1).
     */
    // #2419 computeNoSkip (opt-in, ?computeNoSkip=1): a compute pipeline still compiling is built
    // synchronously at SetComputePipeline instead of its dispatches being skipped. A skipped
    // GPU-driven writer dispatch leaves its indirect args at 0 and so zeroes every later
    // ExecuteIndirect that consumes them. The GPU queue orders the compile before the dispatch, so
    // the JS thread never waits. Pipelines whose ranged WGSL is still being fetched cannot be built
    // yet and keep the skip path ('ranged'); 'started' = its shader is being re-fetched first.
    TargetProto._resolveComputePipelineNow = function _resolveComputePipelineNow(processor, pipelineId) {
      if (!processor._computeNoSkipStats) {
        processor._computeNoSkipStats = { ready: 0, started: 0, ranged: 0, unavailable: 0, syncMs: 0, maxSyncMs: 0 };
      }
      const stats = processor._computeNoSkipStats;
      const maxSyncBytes =
        typeof processor._computeNoSkipMaxWgslBytes === 'number' && processor._computeNoSkipMaxWgslBytes > 0
          ? processor._computeNoSkipMaxWgslBytes
          : 32768;
      const asyncCache = processor && processor.asyncPipelineCache;
      const cacheEntry = asyncCache && asyncCache._entries ? asyncCache._entries.get(pipelineId) : null;
      const jobWgslBytes =
        cacheEntry && cacheEntry.job && typeof cacheEntry.job.wgslBytes === 'number'
          ? cacheEntry.job.wgslBytes
          : 0;
      if (jobWgslBytes > maxSyncBytes) {
        return false;
      }
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const t0 = processor._getNowMs();
      const status =
        rsExt && typeof rsExt.resolveAsyncPipelineNow === 'function'
          ? rsExt.resolveAsyncPipelineNow('compute', pipelineId)
          : 'unavailable';
      const ms = processor._getNowMs() - t0;
      stats.syncMs += ms;
      if (ms > stats.maxSyncMs) stats.maxSyncMs = ms;
      if (status === 'ready' || status === 'started') {
        stats[status] += 1;
      } else if (processor._pendingRangedPipelines && processor._pendingRangedPipelines.has(pipelineId)) {
        stats.ranged += 1;
      } else {
        stats.unavailable += 1;
      }
      const total = stats.ready + stats.started + stats.ranged + stats.unavailable;
      if ((total & (total - 1)) === 0 || total % 4096 === 0) {
        processor._logDiagnostic(
          'info',
          `[compute_no_skip] ready=${stats.ready} started=${stats.started} ranged=${stats.ranged} ` +
            `unavailable=${stats.unavailable} syncMs=${Math.round(stats.syncMs)} maxSyncMs=${Math.round(stats.maxSyncMs)} ` +
            `pendingSkips=${processor._pendingAsyncPipelineSkips} frame=${processor.frameCount}`
        );
      }
      return status === 'ready';
    };

    TargetProto.dispatchPacket = function dispatchPacket(processor, opcode, view, payloadOffset, payloadBytes) {
      const pfMod = processor._framePreflightMod || null;
      switch (opcode) {
        case OPCODES.NOP:
          break;
        case OPCODES.BEGIN_FRAME:
          flushCoalescedBufferWrites(processor);
          if (processor._pendingEncoder && processor._frameBegunForIndex === -1) {
            processor._flushPendingUploads(true);
          }
          processor._resetFrameState();
          if (pfMod && processor._passCommands.length === 0) {
            pfMod.resetFramePreflight(processor);
          }
          if (processor._frameBegunForIndex === processor.frameCount) {
            if (processor.drawExecutor && typeof processor.drawExecutor.beginFrame === 'function') {
              processor.drawExecutor.beginFrame();
            }
          } else {
            processor._ensureFrameBegun();
          }
          break;
        case OPCODES.CLEAR_COLOR:
          if (payloadBytes >= 16) {
            const r = view.getFloat32(payloadOffset, true);
            const g = view.getFloat32(payloadOffset + 4, true);
            const b = view.getFloat32(payloadOffset + 8, true);
            const a = view.getFloat32(payloadOffset + 12, true);
            if (
              r === DEFAULT_CLEAR_COLOR.r &&
              g === DEFAULT_CLEAR_COLOR.g &&
              b === DEFAULT_CLEAR_COLOR.b &&
              a === DEFAULT_CLEAR_COLOR.a
            ) {
              processor._clearColor = DEFAULT_CLEAR_COLOR;
            } else if (
              processor._lastCustomClearColor !== null &&
              r === processor._lastCustomClearColor.r &&
              g === processor._lastCustomClearColor.g &&
              b === processor._lastCustomClearColor.b &&
              a === processor._lastCustomClearColor.a
            ) {
              processor._clearColor = processor._lastCustomClearColor;
            } else {
              processor._lastCustomClearColor = Object.freeze({ r, g, b, a });
              processor._clearColor = processor._lastCustomClearColor;
            }
          } else {
            processor._recordOpValidationError('ClearColor', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.CREATE_BUFFER:
          if (payloadBytes >= 16) {
            const createId = view.getUint32(payloadOffset, true);
            const prevBuf = processor.buffers.get(createId);
            if (prevBuf !== undefined) {
              flushCoalescedBufferWritesForBuffer(processor, prevBuf, createId);
            }
            processor._handleCreateBuffer(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.WRITE_BUFFER: {
          const needShadowMirror = processor._deferWriteBufferShadowMirror === true;
          processor._deferWriteBufferShadowMirror = false;
          if (payloadBytes >= 16) {
            const helper = processor._stagingHelper;
            let wasDeferred = false;
            if (helper) {
              helper._activeWriteBufferId = view.getUint32(payloadOffset, true);
              helper._deferShadowMirror = needShadowMirror;
              helper._shadowMirrorDeferred = false;
              try {
                processor._handleWriteBuffer(view, payloadOffset, payloadBytes);
                wasDeferred = helper._shadowMirrorDeferred === true;
              } finally {
                helper._activeWriteBufferId = -1;
                helper._deferShadowMirror = false;
                helper._shadowMirrorDeferred = false;
              }
            } else {
              processor._handleWriteBuffer(view, payloadOffset, payloadBytes);
            }
            if (needShadowMirror && !wasDeferred) {
              processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
            }
          } else {
            processor._recordOpValidationError('WriteBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        }
        case OPCODES.CREATE_SHADER_MODULE:
          if (payloadBytes >= 16) {
            processor._handleCreateShaderModule(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError(
              'CreateShaderModule',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.CREATE_RENDER_PIPELINE:
          if (payloadBytes >= 24) {
            processor._handleCreateRenderPipeline(view, payloadOffset);
            if (pfMod && processor._passCommands.length > 0) {
              pfMod.markFramePreflightDirty(processor, pfMod.PREFLIGHT_FLAG_RESOURCE_MUTATED);
            }
          } else {
            processor._recordOpValidationError(
              'CreateRenderPipeline',
              `truncated payload (${payloadBytes}B < 24B)`
            );
          }
          break;
        case OPCODES.SET_PIPELINE:
          if (payloadBytes >= 4) {
            const pipelineId = view.getUint32(payloadOffset, true);
            const cmd = processor._acquirePassCommand('setPipeline');
            cmd.pipelineId = pipelineId;
            cmd.pipeline = processor.pipelines.get(pipelineId) || null;
            if (!cmd.pipeline && processor.isAsyncPipelinePending(pipelineId)) {
              this._promotePendingAsyncPipeline(processor, pipelineId, 'render');
            }
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteSetPipeline(processor, rsExt, pipelineId, cmd.pipeline, prevLen);
            }
          } else {
            processor._recordOpValidationError('SetPipeline', `truncated payload (${payloadBytes}B < 4B)`);
          }
          break;
        case OPCODES.SET_VERTEX_BUFFER:
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('setVertexBuffer');
            cmd.slot = view.getUint32(payloadOffset, true);
            cmd.bufferId = view.getUint32(payloadOffset + 4, true);
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteBenignCommands(processor, prevLen);
          } else {
            processor._recordOpValidationError('SetVertexBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.DRAW:
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('draw');
            cmd.vertexCount = view.getUint32(payloadOffset, true);
            cmd.instanceCount = view.getUint32(payloadOffset + 4, true);
            cmd.firstVertex = view.getUint32(payloadOffset + 8, true);
            cmd.firstInstance = view.getUint32(payloadOffset + 12, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteRenderDraw(processor, rsExt, false, prevLen);
            }
          } else {
            processor._recordOpValidationError('Draw', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.PRESENT:
          flushCoalescedBufferWrites(processor);
          processor._flushPresent();
          processor._readbackFlushWanted = false;
          processor._hasPendingBlockingReadback = false;
          return 1;
        case OPCODES.DESTROY_RESOURCE:
          if (payloadBytes >= 4) {
            const destroyId = view.getUint32(payloadOffset, true);
            const opsIdx = processor._resourceKindIndex;
            const destroyKindMask = opsIdx ? opsIdx.get(destroyId) : 0;
            if (destroyKindMask === 0 || (destroyKindMask & 1) !== 0) {
              const destroyBuf = processor.buffers.get(destroyId);
              if (destroyBuf !== undefined) {
                flushCoalescedBufferWritesForBuffer(processor, destroyBuf, destroyId);
              }
            }
            if ((destroyKindMask === 0 || (destroyKindMask & 16) !== 0) && invalidateBglCompatMemoForId && typeof processor._getRenderStateExtension === 'function') {
              const rsExt = processor._getRenderStateExtension();
              if (
                rsExt &&
                ((processor._v2BindGroupLayouts && processor._v2BindGroupLayouts.has(destroyId)) ||
                  (rsExt.bindGroupLayouts && rsExt.bindGroupLayouts.has(destroyId)))
              ) {
                invalidateBglCompatMemoForId(rsExt, destroyId);
              }
            }
            if (pfMod && processor._passCommands.length > 0) {
              pfMod.markFramePreflightDirty(processor, pfMod.PREFLIGHT_FLAG_RESOURCE_MUTATED);
            }
            processor._handleDestroyResource(destroyId);
          }
          break;
        case OPCODES.CREATE_TEXTURE:
          if (payloadBytes >= 32) {
            processor._handleCreateTexture(view, payloadOffset);
            if (processor._handleCreateTexture !== (this._processorProto ? this._processorProto._handleCreateTexture : Object.getPrototypeOf(processor)._handleCreateTexture)) {
              const texId = view.getUint32(payloadOffset, true);
              processor._reconcileTrackedTextureAfterExternalCreate(texId, view, payloadOffset, false);
            }
          } else {
            processor._recordOpValidationError('CreateTexture', `truncated payload (${payloadBytes}B < 32B)`);
          }
          break;
        case OPCODES.CREATE_TEXTURE2:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 40) {
            processor._handleCreateTexture2(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateTexture2', `truncated payload (${payloadBytes}B < 40B)`);
          }
          break;
        case OPCODES.WRITE_TEXTURE:
          flushCoalescedBufferWrites(processor);
          if (payloadBytes >= 48) {
            const prevLen = processor._passCommands.length;
            processor._handleWriteTexture(view, payloadOffset, payloadBytes);
            if (pfMod && processor._passCommands.length > prevLen) {
              pfMod.noteBenignCommands(processor, prevLen);
            }
          } else {
            processor._recordOpValidationError('WriteTexture', `truncated payload (${payloadBytes}B < 48B)`);
          }
          break;
        case OPCODE_COPY_TEXTURE:
          flushCoalescedBufferWrites(processor);
          if (payloadBytes >= COPY_TEXTURE_PAYLOAD_BYTES) {
            if (processor.extension) {
              const prevLen = processor._passCommands.length;
              const handled = processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
              if (!handled) {
                processor._handleCopyTexture(view, payloadOffset);
                if (pfMod && processor._passCommands.length > prevLen) {
                  pfMod.noteBenignCommands(processor, prevLen);
                }
              }
            } else {
              const prevLen = processor._passCommands.length;
              processor._handleCopyTexture(view, payloadOffset);
              if (pfMod && processor._passCommands.length > prevLen) {
                pfMod.noteBenignCommands(processor, prevLen);
              }
            }
          } else {
            processor._recordOpValidationError(
              'CopyTexture',
              `truncated payload (${payloadBytes}B < ${COPY_TEXTURE_PAYLOAD_BYTES}B)`
            );
          }
          break;
        case OPCODE_CLEAR_TEXTURE:
          flushCoalescedBufferWrites(processor);
          if (payloadBytes >= CLEAR_TEXTURE_PAYLOAD_BYTES) {
            if (processor.extension) {
              const prevLen = processor._passCommands.length;
              const handled = processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
              if (!handled) {
                processor._handleClearTexture(view, payloadOffset);
                if (pfMod && processor._passCommands.length > prevLen) {
                  pfMod.noteBenignCommands(processor, prevLen);
                }
              }
            } else {
              const prevLen = processor._passCommands.length;
              processor._handleClearTexture(view, payloadOffset);
              if (pfMod && processor._passCommands.length > prevLen) {
                pfMod.noteBenignCommands(processor, prevLen);
              }
            }
          } else {
            processor._recordOpValidationError(
              'ClearTexture',
              `truncated payload (${payloadBytes}B < ${CLEAR_TEXTURE_PAYLOAD_BYTES}B)`
            );
          }
          break;
        case OPCODES.CREATE_SAMPLER:
          if (payloadBytes >= 32) {
            processor._handleCreateSampler(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateSampler', `truncated payload (${payloadBytes}B < 32B)`);
          }
          break;
        case OPCODES.CREATE_BIND_GROUP:
          if (payloadBytes >= 16) {
            processor._handleCreateBindGroup(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.SET_BIND_GROUP:
          if (payloadBytes >= 8) {
            const groupIndex = view.getUint32(payloadOffset, true);
            const bindGroupId = view.getUint32(payloadOffset + 4, true);
            processor._touchReplayBindGroup(bindGroupId);
            const cmd = processor._acquirePassCommand('setBindGroup');
            cmd.groupIndex = groupIndex;
            cmd.bindGroupId = bindGroupId;
            cmd.bindGroup = processor.bindGroups.get(bindGroupId) || null;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteSetBindGroupV1(processor);
          } else {
            processor._recordOpValidationError('SetBindGroup', `truncated payload (${payloadBytes}B < 8B)`);
          }
          break;
        case OPCODES.SET_INDEX_BUFFER:
          if (payloadBytes >= 16) {
            const formatCode = view.getUint32(payloadOffset + 4, true);
            const cmd = processor._acquirePassCommand('setIndexBuffer');
            cmd.bufferId = view.getUint32(payloadOffset, true);
            cmd.indexFormat = INDEX_FORMAT_NAMES[formatCode] || 'uint16';
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteSetIndexBuffer(processor, rsExt, cmd.bufferId, prevLen);
            }
          } else {
            processor._recordOpValidationError('SetIndexBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.DRAW_INDEXED:
          if (payloadBytes >= 20) {
            const cmd = processor._acquirePassCommand('drawIndexed');
            cmd.indexCount = view.getUint32(payloadOffset, true);
            cmd.instanceCount = view.getUint32(payloadOffset + 4, true);
            cmd.firstIndex = view.getUint32(payloadOffset + 8, true);
            cmd.baseVertex = view.getInt32(payloadOffset + 12, true);
            cmd.firstInstance = view.getUint32(payloadOffset + 16, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteRenderDraw(processor, rsExt, true, prevLen);
            }
          } else {
            processor._recordOpValidationError('DrawIndexed', `truncated payload (${payloadBytes}B < 20B)`);
          }
          break;
        case OPCODES.CREATE_COMPUTE_PIPELINE:
          if (payloadBytes >= 16) {
            const cpId = view.getUint32(payloadOffset, true);
            const csShaderId = view.getUint32(payloadOffset + 4, true);
            const pendingRanged = processor._registerPendingRangedPipeline(
              cpId,
              'compute',
              OPCODES.CREATE_COMPUTE_PIPELINE,
              [csShaderId],
              view,
              payloadOffset,
              16
            );
            if (!pendingRanged.deferredOnly) {
              processor._handleCreateComputePipeline(view, payloadOffset);
            }
            if (pfMod && processor._passCommands.length > 0) {
              pfMod.markFramePreflightDirty(processor, pfMod.PREFLIGHT_FLAG_RESOURCE_MUTATED);
            }
          } else {
            processor._recordOpValidationError(
              'CreateComputePipeline',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.SET_COMPUTE_PIPELINE:
          if (payloadBytes >= 4) {
            const pipelineId = view.getUint32(payloadOffset, true);
            const cmd = processor._acquirePassCommand('setComputePipeline');
            cmd.pipelineId = pipelineId;
            if (
              !processor.computePipelines.has(pipelineId) &&
              processor.isAsyncPipelinePending(pipelineId) &&
              !(processor._computeNoSkip === true && this._resolveComputePipelineNow(processor, pipelineId))
            ) {
              this._promotePendingAsyncPipeline(processor, pipelineId, 'compute');
            }
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteSetComputePipeline(processor, rsExt, pipelineId, prevLen);
            }
          }
          break;
        case OPCODES.READBACK_BUFFER:
        case OPCODES.READBACK_TEXTURE: {
          flushCoalescedBufferWrites(processor);
          const pktFlags = payloadOffset >= 6 && view ? view.getUint16(payloadOffset - 6, true) : 0;
          const nonBlocking = (pktFlags & GPU_PACKET_FLAG_NON_BLOCKING_READBACK) !== 0;
          const prevLen = processor._passCommands.length;
          processor._handleReadback(opcode, view, payloadOffset, payloadBytes, nonBlocking);
          if (pfMod && processor._passCommands.length > prevLen) {
            pfMod.noteBenignCommands(processor, prevLen);
          }
          break;
        }
        case OPCODES.DISPATCH_COMPUTE:
          if (payloadBytes >= 12) {
            const cmd = processor._acquirePassCommand('dispatchCompute');
            cmd.workgroupX = view.getUint32(payloadOffset, true);
            cmd.workgroupY = view.getUint32(payloadOffset + 4, true);
            cmd.workgroupZ = view.getUint32(payloadOffset + 8, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) {
              const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : processor.extension;
              pfMod.noteComputeDispatch(processor, rsExt, cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ, prevLen);
            }
          }
          break;
        case OPCODES.DRAW_INDIRECT:
        case OPCODES.DRAW_INDEXED_INDIRECT:
        case OPCODES.DISPATCH_INDIRECT:
          // G66 ExecuteIndirect: GpuIndirectPayload { u32 buffer_id, u32 reserved, u64 offset }.
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand(
              opcode === OPCODES.DRAW_INDIRECT
                ? 'drawIndirect'
                : opcode === OPCODES.DRAW_INDEXED_INDIRECT
                  ? 'drawIndexedIndirect'
                  : 'dispatchIndirect'
            );
            cmd.bufferId = view.getUint32(payloadOffset, true);
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            cmd._preflightCheckedGen = 0;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteIndirectCommand(processor);
          } else {
            processor._recordOpValidationError(OPCODE_NAMES[opcode], `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_VIEWPORT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 24) {
            const cmd = processor._acquirePassCommand('setViewport');
            cmd.x = view.getFloat32(payloadOffset, true);
            cmd.y = view.getFloat32(payloadOffset + 4, true);
            cmd.width = view.getFloat32(payloadOffset + 8, true);
            cmd.height = view.getFloat32(payloadOffset + 12, true);
            cmd.minDepth = view.getFloat32(payloadOffset + 16, true);
            cmd.maxDepth = view.getFloat32(payloadOffset + 20, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteBenignCommands(processor, prevLen);
          } else {
            processor._recordOpValidationError('SetViewport', `truncated payload (${payloadBytes}B < 24B)`);
          }
          break;
        case OPCODES.SET_SCISSOR_RECT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('setScissorRect');
            cmd.x = view.getUint32(payloadOffset, true);
            cmd.y = view.getUint32(payloadOffset + 4, true);
            cmd.width = view.getUint32(payloadOffset + 8, true);
            cmd.height = view.getUint32(payloadOffset + 12, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteBenignCommands(processor, prevLen);
          } else {
            processor._recordOpValidationError('SetScissorRect', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_BLEND_CONSTANT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 16) {
            const rawR = view.getFloat32(payloadOffset, true);
            const rawG = view.getFloat32(payloadOffset + 4, true);
            const rawB = view.getFloat32(payloadOffset + 8, true);
            const rawA = view.getFloat32(payloadOffset + 12, true);
            const cmd = processor._acquirePassCommand('setBlendConstant');
            cmd.r = Number.isFinite(rawR) ? rawR || 0 : 0;
            cmd.g = Number.isFinite(rawG) ? rawG || 0 : 0;
            cmd.b = Number.isFinite(rawB) ? rawB || 0 : 0;
            cmd.a = Number.isFinite(rawA) ? rawA || 0 : 0;
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteBenignCommands(processor, prevLen);
          } else {
            processor._recordOpValidationError('SetBlendConstant', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_STENCIL_REFERENCE:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 4) {
            const cmd = processor._acquirePassCommand('setStencilReference');
            cmd.reference = view.getUint32(payloadOffset, true);
            const prevLen = processor._passCommands.length;
            processor._passCommands.push(cmd);
            if (pfMod) pfMod.noteBenignCommands(processor, prevLen);
          } else {
            processor._recordOpValidationError('SetStencilReference', `truncated payload (${payloadBytes}B < 4B)`);
          }
          break;
        case OPCODES.CREATE_BIND_GROUP2:
        case OPCODES.SET_BIND_GROUP2:
        case OPCODES.BEGIN_RENDER_PASS:
        case OPCODES.END_RENDER_PASS:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          }
          break;
        case OPCODE_SUBMIT_SPLIT:
          this.submitSplit(processor);
          break;
        case OPCODE_COPY_BUFFER: {
          if (payloadBytes >= 8) {
            const dstId = view.getUint32(payloadOffset, true);
            const srcId = view.getUint32(payloadOffset + 4, true);
            const dstBuf = processor.buffers.get(dstId);
            const srcBuf = processor.buffers.get(srcId);
            if (dstBuf !== undefined) flushCoalescedBufferWritesForBuffer(processor, dstBuf, dstId);
            if (srcBuf !== undefined && srcBuf !== dstBuf) flushCoalescedBufferWritesForBuffer(processor, srcBuf, srcId);
          } else {
            flushCoalescedBufferWrites(processor);
          }
          const prevLen = processor._passCommands.length;
          this.queueCopyBuffer(processor, view, payloadOffset, payloadBytes);
          if (pfMod && processor._passCommands.length > prevLen) {
            pfMod.noteBenignCommands(processor, prevLen);
          }
          break;
        }
        default:
          flushCoalescedBufferWrites(processor);
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          }
          break;
      }
      return 0;
    };
  }

  const api = {
    installWgpuPassStreamOps,
    MAX_ZERO_ALLOC_RING_BATCHES_PER_DRAIN,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassStreamOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
