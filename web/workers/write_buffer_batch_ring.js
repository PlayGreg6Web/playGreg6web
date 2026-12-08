'use strict';

// Zero-alloc multi-slot contiguous WriteBuffer batch ring for WebGPU worker upload paths (#2419).
// Fixed table of K=8 active contiguous runs backed by one bounded reusable Uint8Array slab
// (default 8 x 64 KiB = 512 KiB). Coalesces small/medium SAB WriteBuffer packets across up to K
// interleaved GPUBuffers BEFORE Chrome's AllowSharedBufferSource queue.writeBuffer path, and
// optionally mirrors coalesced runs into CPU device-loss recovery shadows once per flush.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WriteBufferBatchRing) and Node.js CommonJS (module.exports).

(function initPlayGta6WriteBufferBatchRing(root) {
  if (root && root.PlayGta6WriteBufferBatchRing && typeof root.PlayGta6WriteBufferBatchRing.WriteBufferBatchRing === 'function') {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6WriteBufferBatchRing;
    return;
  }

  const WEBGPU_BUFFER_ALIGNMENT = 4;
  const DEFAULT_SLOT_COUNT = 8;
  const MAX_SLOT_COUNT = 32;
  const DEFAULT_SLOT_CAPACITY_BYTES = 64 * 1024;
  const DEFAULT_MAX_NEW_WRITE_BYTES = 16 * 1024;
  const MAX_SLOT_CAPACITY_BYTES = 1024 * 1024;
  const SMALL_COPY_LOOP_LIMIT = 256;
  const REPLAY_KEY_STRIDE = 0x100000000;
  const REPLAY_KIND_BUFFER = 1;
  const BUFFER_USAGE_STAGING_MAP = 0x0003;
  const BUFFER_USAGE_GPU_BINDABLE = 0x01f0;

  const alignUp4 = (v) => ((v & 3) === 0 ? v : v + (4 - (v & 3)));
  const normalizeSlotCount = (raw) => (typeof raw === 'number' && Number.isFinite(raw) && raw >= 1 ? Math.min(MAX_SLOT_COUNT, Math.floor(raw)) : DEFAULT_SLOT_COUNT);
  const normalizeSlotCapacity = (raw) => {
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < WEBGPU_BUFFER_ALIGNMENT) return DEFAULT_SLOT_CAPACITY_BYTES;
    const clamped = Math.min(MAX_SLOT_CAPACITY_BYTES, Math.floor(raw));
    return Math.max(WEBGPU_BUFFER_ALIGNMENT, clamped - (clamped % WEBGPU_BUFFER_ALIGNMENT));
  };
  const queueSupportsRangeWrite = (queue) => Boolean(
    queue && typeof queue.writeBuffer === 'function' &&
    ((typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) || queue._supportsWriteBufferRange === true || queue.writeBuffer.length >= 5)
  );
  const readU32LEBytes = (u8, o) => (u8[o] | (u8[o + 1] << 8) | (u8[o + 2] << 16) | (u8[o + 3] << 24)) >>> 0;

  function copyBytesIntoSlab(slab, dstOff, srcBytes, srcOffset, byteLength) {
    if (srcOffset === 0 && byteLength === srcBytes.byteLength) {
      slab.set(srcBytes, dstOff);
    } else if (byteLength <= SMALL_COPY_LOOP_LIMIT) {
      for (let i = 0; i < byteLength; i += 1) slab[dstOff + i] = srcBytes[srcOffset + i];
    } else {
      slab.set(srcBytes.subarray(srcOffset, srcOffset + byteLength), dstOff);
    }
  }

  function emitStagedWrite(queue, buffer, dstOffset, slab, scratchOffset, rawLen) {
    const alignedLen = alignUp4(rawLen);
    for (let i = rawLen; i < alignedLen; i += 1) slab[scratchOffset + i] = 0;
    if (queueSupportsRangeWrite(queue)) queue.writeBuffer(buffer, dstOffset, slab, scratchOffset, alignedLen);
    else queue.writeBuffer(buffer, dstOffset, slab.subarray(scratchOffset, scratchOffset + alignedLen));
  }

  function mirrorCoalescedShadowWrite(processor, id, dstOffset, slab, scratchOffset, dataLen) {
    if (!processor || !processor._resourceReplayEnabled || !processor._shadowBufferReplayEnabled || processor._replayingResources || !processor.replayShadows || dataLen <= 0) {
      return false;
    }
    let meta = processor._bufferReplayMeta ? processor._bufferReplayMeta.get(id) : undefined;
    if (meta === undefined) {
      const created = processor._replayLog ? processor._replayLog.get(REPLAY_KIND_BUFFER * REPLAY_KEY_STRIDE + (id >>> 0)) : undefined;
      if (!created || !created.payload || created.payload.byteLength < 16) return false;
      const p = created.payload;
      const usage = readU32LEBytes(p, 4);
      const byteSize = readU32LEBytes(p, 8) + readU32LEBytes(p, 12) * 0x100000000;
      meta = { usage, byteSize, entry: created, shadowEligible: (usage & BUFFER_USAGE_STAGING_MAP) === 0 && (usage & BUFFER_USAGE_GPU_BINDABLE) !== 0 };
      if (processor._bufferReplayMeta) processor._bufferReplayMeta.set(id, meta);
    }
    const byteSize = meta.byteSize;
    if (!meta.shadowEligible || !Number.isSafeInteger(byteSize) || byteSize < 4 || dstOffset >= byteSize) return false;
    if (byteSize > processor._shadowBufferMaxBytes || byteSize > processor._shadowBufferTotalMaxBytes) {
      if (typeof processor.replayShadows.has === 'function' && processor.replayShadows.has(id) && typeof processor._dropShadowBuffer === 'function') {
        processor._dropShadowBuffer(id);
      }
      return false;
    }
    const copyLen = Math.min(dataLen, byteSize - dstOffset);
    if (copyLen <= 0 || scratchOffset + copyLen > slab.byteLength) return false;
    const bytesBefore = processor._shadowBufferBytes;
    const recorded = typeof processor.replayShadows.recordWriteView === 'function'
      ? processor.replayShadows.recordWriteView(id, dstOffset, byteSize, slab.buffer, slab.byteOffset + scratchOffset, dataLen)
      : processor.replayShadows.recordWrite(id, dstOffset, slab.subarray(scratchOffset, scratchOffset + dataLen), byteSize);
    if (!recorded) return false;
    if (processor._replayAsyncActive && !processor._replayingResources && processor._replayAsyncShadowIds) processor._replayAsyncShadowIds.add(id);
    const deltaBytes = processor._shadowBufferBytes - bytesBefore;
    if (deltaBytes > 0 && processor.memoryPressure && typeof processor.memoryPressure.notifyAllocation === 'function') {
      processor.memoryPressure.notifyAllocation(deltaBytes);
    }
    return true;
  }

  function clearSlot(s) {
    s.active = false; s.queue = null; s.buffer = null; s.bufferId = -1;
    s.baseOffset = 0; s.endOffset = 0; s.lastTouchGen = 0;
    s.shadowHost = null; s.shadowDirty = false;
  }

  class WriteBufferBatchRing {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      const rawCap = opts ? (opts.slotCapacityBytes !== undefined ? opts.slotCapacityBytes : opts.capacityBytes) : undefined;
      this._slotCount = normalizeSlotCount(opts ? opts.slotCount : undefined);
      this._slotCapacity = normalizeSlotCapacity(rawCap);
      const rawMaxNew = opts && typeof opts.maxNewWriteBytes === 'number' && Number.isFinite(opts.maxNewWriteBytes)
        ? Math.floor(opts.maxNewWriteBytes) : DEFAULT_MAX_NEW_WRITE_BYTES;
      this._maxNewWriteBytes = Math.max(WEBGPU_BUFFER_ALIGNMENT, Math.min(this._slotCapacity, rawMaxNew - (rawMaxNew % WEBGPU_BUFFER_ALIGNMENT) || WEBGPU_BUFFER_ALIGNMENT));
      this._slab = opts && opts.preallocate === true ? new Uint8Array(this._slotCount * this._slotCapacity) : null;
      this._slots = new Array(this._slotCount);
      for (let i = 0; i < this._slotCount; i += 1) {
        this._slots[i] = {
          active: false, queue: null, buffer: null, bufferId: -1, baseOffset: 0, endOffset: 0,
          scratchOffset: i * this._slotCapacity, lastTouchGen: 0, shadowHost: null, shadowDirty: false,
        };
      }
      this._activeCount = 0;
      this._gen = 0;
      this.lastEnqueueDeferredShadow = false;
      this.packetsIn = 0;
      this.flushesOut = 0;
      this.bytesCoalesced = 0;
      this.mergedPackets = 0;
      this.evictions = 0;
      this.shadowFlushes = 0;
      this.shadowMergedPackets = 0;
    }

    get capacity() { return this._slotCapacity; }
    get slotCapacity() { return this._slotCapacity; }
    get slotCount() { return this._slotCount; }
    get maxNewWriteBytes() { return this._maxNewWriteBytes; }
    get activeSlotCount() { return this._activeCount; }
    get hasPending() { return this._activeCount > 0; }
    get stagingByteLength() { return this._slab !== null ? this._slab.byteLength : 0; }

    get pendingBytes() {
      if (this._activeCount === 0) return 0;
      let total = 0;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        const s = this._slots[i];
        if (s.active) total += s.endOffset - s.baseOffset;
      }
      return total;
    }

    _ensureSlab() {
      if (this._slab === null) this._slab = new Uint8Array(this._slotCount * this._slotCapacity);
      return this._slab;
    }

    shouldCoalesce(buffer, dstOffset, alignedLen) {
      if ((dstOffset & 3) !== 0 || alignedLen <= 0 || alignedLen > this._slotCapacity) return false;
      if (alignedLen <= this._maxNewWriteBytes) return true;
      if (this._activeCount === 0) return false;
      const newEnd = dstOffset + alignedLen;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        const s = this._slots[i];
        if (!s.active || s.buffer !== buffer) continue;
        if (dstOffset >= s.baseOffset && dstOffset <= s.endOffset) {
          return alignUp4((newEnd > s.endOffset ? newEnd : s.endOffset) - s.baseOffset) <= this._slotCapacity;
        }
        if (dstOffset < s.baseOffset && newEnd >= s.baseOffset) {
          return alignUp4((newEnd > s.endOffset ? newEnd : s.endOffset) - dstOffset) <= this._slotCapacity;
        }
        return false;
      }
      return false;
    }

    _flushSlot(slot, emitToQueue) {
      if (!slot.active) return 0;
      const { queue, buffer, bufferId, baseOffset, endOffset, scratchOffset, shadowHost, shadowDirty } = slot;
      const rawLen = endOffset - baseOffset;
      clearSlot(slot);
      this._activeCount -= 1;
      if (rawLen <= 0 || this._slab === null) return 0;
      if (shadowDirty && shadowHost !== null && bufferId >= 0) {
        mirrorCoalescedShadowWrite(shadowHost, bufferId, baseOffset, this._slab, scratchOffset, rawLen);
        this.shadowFlushes += 1;
      }
      if (!emitToQueue || !buffer || buffer.destroyed === true || !queue || typeof queue.writeBuffer !== 'function') return 0;
      emitStagedWrite(queue, buffer, baseOffset, this._slab, scratchOffset, rawLen);
      this.flushesOut += 1;
      return 1;
    }

    enqueue(queue, buffer, dstOffset, srcData, srcOffset = 0, byteLength = undefined, bufferId = -1, shadowHost = null) {
      this.lastEnqueueDeferredShadow = false;
      if (!queue || typeof queue.writeBuffer !== 'function' || !buffer || buffer.destroyed === true) return false;
      if (typeof dstOffset !== 'number' || !Number.isFinite(dstOffset) || dstOffset < 0) return false;
      let srcBytes;
      if (srcData instanceof Uint8Array) srcBytes = srcData;
      else if (ArrayBuffer.isView(srcData)) srcBytes = new Uint8Array(srcData.buffer, srcData.byteOffset, srcData.byteLength);
      else if (srcData instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && srcData instanceof SharedArrayBuffer)) {
        srcBytes = new Uint8Array(srcData);
      } else return false;
      const off = typeof srcOffset === 'number' && srcOffset > 0 ? Math.floor(srcOffset) : 0;
      const len = typeof byteLength === 'number' && Number.isFinite(byteLength) ? Math.floor(byteLength) : srcBytes.byteLength - off;
      if (len <= 0 || off + len > srcBytes.byteLength) return false;

      this.packetsIn += 1;
      const newStart = dstOffset;
      const newEnd = dstOffset + len;
      const alignedLen = alignUp4(len);
      const normBufId = typeof bufferId === 'number' && bufferId >= 0 ? bufferId : -1;
      const wantShadow = shadowHost !== null && shadowHost !== undefined && normBufId >= 0;

      let matchSlot = null;
      let freeSlot = null;
      let lruSlot = null;
      let lruGen = Infinity;
      const slots = this._slots;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        const s = slots[i];
        if (s.active) {
          if (s.buffer === buffer) { matchSlot = s; break; }
          if (s.lastTouchGen < lruGen) { lruGen = s.lastTouchGen; lruSlot = s; }
        } else if (freeSlot === null) freeSlot = s;
      }

      if ((dstOffset & 3) !== 0 || alignedLen > this._slotCapacity) {
        if (matchSlot !== null) this._flushSlot(matchSlot, true);
        const tmpSlot = matchSlot || freeSlot || lruSlot;
        if (tmpSlot.active) { this._flushSlot(tmpSlot, true); this.evictions += 1; }
        const slab = this._ensureSlab();
        for (let pos = 0; pos < len; pos += this._slotCapacity) {
          const chunkLen = Math.min(this._slotCapacity, len - pos);
          copyBytesIntoSlab(slab, tmpSlot.scratchOffset, srcBytes, off + pos, chunkLen);
          emitStagedWrite(queue, buffer, dstOffset + pos, slab, tmpSlot.scratchOffset, chunkLen);
          this.flushesOut += 1;
        }
        return true;
      }

      if (matchSlot !== null) {
        const shadowOk = matchSlot.shadowDirty === wantShadow && (!wantShadow || (matchSlot.shadowHost === shadowHost && matchSlot.bufferId === normBufId));
        if (matchSlot.queue === queue && shadowOk) {
          if (newStart >= matchSlot.baseOffset && newStart <= matchSlot.endOffset) {
            const mergedEnd = newEnd > matchSlot.endOffset ? newEnd : matchSlot.endOffset;
            if (alignUp4(mergedEnd - matchSlot.baseOffset) <= this._slotCapacity) {
              copyBytesIntoSlab(this._ensureSlab(), matchSlot.scratchOffset + (newStart - matchSlot.baseOffset), srcBytes, off, len);
              matchSlot.endOffset = mergedEnd;
              matchSlot.lastTouchGen = ++this._gen;
              this.mergedPackets += 1;
              this.bytesCoalesced += len;
              if (wantShadow) { this.lastEnqueueDeferredShadow = true; this.shadowMergedPackets += 1; }
              return true;
            }
          } else if (newStart < matchSlot.baseOffset && newEnd >= matchSlot.baseOffset) {
            const shift = matchSlot.baseOffset - newStart;
            const mergedEnd = newEnd > matchSlot.endOffset ? newEnd : matchSlot.endOffset;
            if (alignUp4(mergedEnd - newStart) <= this._slotCapacity) {
              const slab = this._ensureSlab();
              slab.copyWithin(matchSlot.scratchOffset + shift, matchSlot.scratchOffset, matchSlot.scratchOffset + (matchSlot.endOffset - matchSlot.baseOffset));
              copyBytesIntoSlab(slab, matchSlot.scratchOffset, srcBytes, off, len);
              matchSlot.baseOffset = newStart;
              matchSlot.endOffset = mergedEnd;
              matchSlot.lastTouchGen = ++this._gen;
              this.mergedPackets += 1;
              this.bytesCoalesced += len;
              if (wantShadow) { this.lastEnqueueDeferredShadow = true; this.shadowMergedPackets += 1; }
              return true;
            }
          }
        }
        this._flushSlot(matchSlot, true);
      }

      const target = matchSlot !== null ? matchSlot : freeSlot !== null ? freeSlot : lruSlot;
      if (target.active) { this._flushSlot(target, true); this.evictions += 1; }
      copyBytesIntoSlab(this._ensureSlab(), target.scratchOffset, srcBytes, off, len);
      target.active = true; target.queue = queue; target.buffer = buffer; target.bufferId = normBufId;
      target.baseOffset = newStart; target.endOffset = newEnd; target.lastTouchGen = ++this._gen;
      target.shadowHost = wantShadow ? shadowHost : null; target.shadowDirty = wantShadow;
      this._activeCount += 1;
      if (wantShadow) this.lastEnqueueDeferredShadow = true;
      return true;
    }

    flushBuffer(bufferOrId) {
      if (this._activeCount === 0 || bufferOrId === null || bufferOrId === undefined) return 0;
      const isNum = typeof bufferOrId === 'number';
      let emitted = 0;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        const s = this._slots[i];
        if (!s.active) continue;
        if (isNum ? s.bufferId === bufferOrId : s.buffer === bufferOrId) {
          emitted += this._flushSlot(s, true);
          if (!isNum || this._activeCount === 0) break;
        }
      }
      return emitted;
    }

    flush() {
      if (this._activeCount === 0) return 0;
      let emitted = 0;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        if (this._slots[i].active) emitted += this._flushSlot(this._slots[i], true);
      }
      return emitted;
    }

    flushShadowsOnly() {
      if (this._activeCount === 0) return 0;
      let flushed = 0;
      for (let i = 0, k = this._slotCount; i < k; i += 1) {
        if (this._slots[i].active && this._slots[i].shadowDirty) { this._flushSlot(this._slots[i], false); flushed += 1; }
      }
      return flushed;
    }

    reset(releaseStaging = false) {
      for (let i = 0, k = this._slotCount; i < k; i += 1) clearSlot(this._slots[i]);
      this._activeCount = 0; this._gen = 0; this.lastEnqueueDeferredShadow = false;
      if (releaseStaging === true) this._slab = null;
    }

    trimStaging() {
      if (this._slab === null || this._activeCount > 0) return 0;
      const bytes = this._slab.byteLength;
      this._slab = null;
      return bytes;
    }

    getStats() {
      return {
        packetsIn: this.packetsIn, flushesOut: this.flushesOut, bytesCoalesced: this.bytesCoalesced,
        mergedPackets: this.mergedPackets, evictions: this.evictions,
        shadowFlushes: this.shadowFlushes, shadowMergedPackets: this.shadowMergedPackets,
        pendingBytes: this.pendingBytes, activeSlots: this._activeCount,
        slotCount: this._slotCount, capacity: this._slotCapacity, maxNewWriteBytes: this._maxNewWriteBytes,
      };
    }
  }

  const createWriteBufferBatchRing = (options) => new WriteBufferBatchRing(options);
  const exportedApi = Object.freeze({
    WriteBufferBatchRing, createWriteBufferBatchRing, mirrorCoalescedShadowWrite,
    WEBGPU_BUFFER_ALIGNMENT, DEFAULT_SLOT_COUNT, MAX_SLOT_COUNT,
    DEFAULT_SLOT_CAPACITY_BYTES, DEFAULT_MAX_NEW_WRITE_BYTES, MAX_SLOT_CAPACITY_BYTES,
  });

  if (root && typeof root === 'object') root.PlayGta6WriteBufferBatchRing = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
