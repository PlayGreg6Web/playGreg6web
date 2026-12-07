'use strict';

// Zero-alloc steady-state WriteBuffer batch coalescer for WebGPU worker upload paths (#2419).
// Accumulates consecutive contiguous or overlapping WriteBuffer ranges targeting the same
// GPUBuffer into a bounded reusable non-shared Uint8Array staging buffer, preserving exact
// last-writer-wins byte semantics and strict lossless ordering (never overwrites gaps).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WriteBufferCoalescer) and Node.js CommonJS (module.exports).

(function initPlayGta6WriteBufferCoalescer(root) {
  if (
    root &&
    root.PlayGta6WriteBufferCoalescer &&
    typeof root.PlayGta6WriteBufferCoalescer.WriteBufferCoalescer === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WriteBufferCoalescer;
    }
    return;
  }

  const WEBGPU_BUFFER_ALIGNMENT = 4;
  const DEFAULT_COALESCER_CAPACITY_BYTES = 256 * 1024;
  const MAX_COALESCER_CAPACITY_BYTES = 4 * 1024 * 1024;
  const SMALL_COPY_LOOP_LIMIT = 256;

  function alignUp4(value) {
    const rem = value & 3;
    return rem === 0 ? value : value + (4 - rem);
  }

  function normalizeCapacity(raw) {
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < WEBGPU_BUFFER_ALIGNMENT) {
      return DEFAULT_COALESCER_CAPACITY_BYTES;
    }
    const clamped = Math.min(MAX_COALESCER_CAPACITY_BYTES, Math.floor(raw));
    const aligned = clamped - (clamped % WEBGPU_BUFFER_ALIGNMENT);
    return aligned >= WEBGPU_BUFFER_ALIGNMENT ? aligned : WEBGPU_BUFFER_ALIGNMENT;
  }

  function queueSupportsRangeWrite(queue) {
    if (!queue || typeof queue.writeBuffer !== 'function') {
      return false;
    }
    if (typeof GPUQueue !== 'undefined' && queue instanceof GPUQueue) {
      return true;
    }
    return queue._supportsWriteBufferRange === true || queue.writeBuffer.length >= 5;
  }

  function copyBytesIntoStaging(staging, dstRel, srcBytes, srcOffset, byteLength) {
    if (srcOffset === 0 && byteLength === srcBytes.byteLength) {
      staging.set(srcBytes, dstRel);
      return;
    }
    if (byteLength <= SMALL_COPY_LOOP_LIMIT) {
      for (let i = 0; i < byteLength; i += 1) {
        staging[dstRel + i] = srcBytes[srcOffset + i];
      }
      return;
    }
    staging.set(srcBytes.subarray(srcOffset, srcOffset + byteLength), dstRel);
  }

  function emitStagedWrite(queue, buffer, dstOffset, staging, rawLen) {
    const alignedLen = alignUp4(rawLen);
    if (alignedLen !== rawLen) {
      for (let i = rawLen; i < alignedLen; i += 1) {
        staging[i] = 0;
      }
    }
    if (queueSupportsRangeWrite(queue)) {
      queue.writeBuffer(buffer, dstOffset, staging, 0, alignedLen);
    } else {
      queue.writeBuffer(buffer, dstOffset, staging.subarray(0, alignedLen));
    }
  }

  class WriteBufferCoalescer {
    /**
     * @param {{ capacityBytes?: number, preallocate?: boolean }} [options]
     */
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._capacity = normalizeCapacity(opts ? opts.capacityBytes : undefined);
      this._staging = opts && opts.preallocate === true ? new Uint8Array(this._capacity) : null;

      this._queue = null;
      this._buffer = null;
      this._baseOffset = 0;
      this._endOffset = 0;

      // Lightweight zero-alloc diagnostic counters.
      this.packetsIn = 0;
      this.flushesOut = 0;
      this.bytesCoalesced = 0;
      this.mergedPackets = 0;
    }

    get capacity() {
      return this._capacity;
    }

    get hasPending() {
      return this._buffer !== null && this._endOffset > this._baseOffset;
    }

    get pendingBytes() {
      return this._buffer !== null ? this._endOffset - this._baseOffset : 0;
    }

    get stagingByteLength() {
      return this._staging !== null ? this._staging.byteLength : 0;
    }

    _ensureStaging() {
      if (this._staging === null) {
        this._staging = new Uint8Array(this._capacity);
      }
      return this._staging;
    }

    /**
     * Enqueue a buffer write `[dstOffset, dstOffset + byteLength)`.
     *
     * Merges into the active pending write when targeting the exact same `GPUBuffer` & `GPUQueue`
     * with a contiguous or overlapping byte range that fits within `capacity`. Otherwise flushes
     * the pending write first to preserve strict lossless ordering (never overwrites gaps).
     *
     * @param {GPUQueue} queue
     * @param {GPUBuffer} buffer
     * @param {number} dstOffset
     * @param {Uint8Array | ArrayBufferView | ArrayBuffer | SharedArrayBuffer} srcData
     * @param {number} [srcOffset=0]
     * @param {number} [byteLength]
     * @returns {boolean} True if accepted/handled.
     */
    enqueue(queue, buffer, dstOffset, srcData, srcOffset = 0, byteLength = undefined) {
      if (!queue || typeof queue.writeBuffer !== 'function' || !buffer || buffer.destroyed === true) {
        return false;
      }
      if (typeof dstOffset !== 'number' || !Number.isFinite(dstOffset) || dstOffset < 0) {
        return false;
      }

      let srcBytes;
      if (srcData instanceof Uint8Array) {
        srcBytes = srcData;
      } else if (ArrayBuffer.isView(srcData)) {
        srcBytes = new Uint8Array(srcData.buffer, srcData.byteOffset, srcData.byteLength);
      } else if (
        srcData instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && srcData instanceof SharedArrayBuffer)
      ) {
        srcBytes = new Uint8Array(srcData);
      } else {
        return false;
      }

      const off = typeof srcOffset === 'number' && srcOffset > 0 ? Math.floor(srcOffset) : 0;
      const len =
        typeof byteLength === 'number' && Number.isFinite(byteLength)
          ? Math.floor(byteLength)
          : srcBytes.byteLength - off;
      if (len <= 0 || off + len > srcBytes.byteLength) {
        return false;
      }

      this.packetsIn += 1;

      const newStart = dstOffset;
      const newEnd = dstOffset + len;
      const alignedLen = alignUp4(len);

      // Unaligned destination offset or single write larger than staging capacity: flush pending
      // first, then emit safely through the reusable non-shared staging buffer in bounded chunks.
      if (dstOffset % WEBGPU_BUFFER_ALIGNMENT !== 0 || alignedLen > this._capacity) {
        if (this._buffer !== null) {
          this.flush();
        }
        const staging = this._ensureStaging();
        const cap = this._capacity;
        for (let pos = 0; pos < len; pos += cap) {
          const chunkLen = Math.min(cap, len - pos);
          copyBytesIntoStaging(staging, 0, srcBytes, off + pos, chunkLen);
          emitStagedWrite(queue, buffer, dstOffset + pos, staging, chunkLen);
          this.flushesOut += 1;
        }
        return true;
      }

      if (this._buffer !== null) {
        if (this._buffer === buffer && this._queue === queue) {
          // Case A: Forward contiguous or overlapping on the right/interior (gap === 0).
          if (newStart >= this._baseOffset && newStart <= this._endOffset) {
            const mergedEnd = newEnd > this._endOffset ? newEnd : this._endOffset;
            if (alignUp4(mergedEnd - this._baseOffset) <= this._capacity) {
              const staging = this._ensureStaging();
              copyBytesIntoStaging(staging, newStart - this._baseOffset, srcBytes, off, len);
              this._endOffset = mergedEnd;
              this.mergedPackets += 1;
              this.bytesCoalesced += len;
              return true;
            }
          } else if (newStart < this._baseOffset && newEnd >= this._baseOffset) {
            // Case B: Backward contiguous or overlapping on the left (gap === 0).
            const shift = this._baseOffset - newStart;
            const mergedEnd = newEnd > this._endOffset ? newEnd : this._endOffset;
            if (alignUp4(mergedEnd - newStart) <= this._capacity) {
              const staging = this._ensureStaging();
              staging.copyWithin(shift, 0, this._endOffset - this._baseOffset);
              copyBytesIntoStaging(staging, 0, srcBytes, off, len);
              this._baseOffset = newStart;
              this._endOffset = mergedEnd;
              this.mergedPackets += 1;
              this.bytesCoalesced += len;
              return true;
            }
          }
        }
        // Different buffer, different queue, non-contiguous gap > 0, or capacity overflow: flush now.
        this.flush();
      }

      const staging = this._ensureStaging();
      copyBytesIntoStaging(staging, 0, srcBytes, off, len);
      this._queue = queue;
      this._buffer = buffer;
      this._baseOffset = newStart;
      this._endOffset = newEnd;
      return true;
    }

    /**
     * Flush any pending coalesced write to `queue.writeBuffer`.
     * @returns {number} Number of `queue.writeBuffer` calls emitted (0 or 1).
     */
    flush() {
      const buffer = this._buffer;
      if (buffer === null) {
        return 0;
      }
      const queue = this._queue;
      const baseOffset = this._baseOffset;
      const rawLen = this._endOffset - baseOffset;

      this._queue = null;
      this._buffer = null;
      this._baseOffset = 0;
      this._endOffset = 0;

      if (rawLen <= 0 || buffer.destroyed === true || !queue || typeof queue.writeBuffer !== 'function') {
        return 0;
      }
      emitStagedWrite(queue, buffer, baseOffset, this._staging, rawLen);
      this.flushesOut += 1;
      return 1;
    }

    /**
     * Discard any pending write (used on device loss or processor destroy) without touching the queue.
     * @param {boolean} [releaseStaging=false]
     */
    reset(releaseStaging = false) {
      this._queue = null;
      this._buffer = null;
      this._baseOffset = 0;
      this._endOffset = 0;
      if (releaseStaging === true) {
        this._staging = null;
      }
    }

    /**
     * Reclaim the CPU staging buffer when idle (never drops unflushed pending writes).
     * @returns {number} Reclaimed byte count.
     */
    trimStaging() {
      if (this._staging === null || this.hasPending) {
        return 0;
      }
      const bytes = this._staging.byteLength;
      this._staging = null;
      return bytes;
    }

    getStats() {
      return {
        packetsIn: this.packetsIn,
        flushesOut: this.flushesOut,
        bytesCoalesced: this.bytesCoalesced,
        mergedPackets: this.mergedPackets,
        pendingBytes: this.pendingBytes,
        capacity: this._capacity,
      };
    }
  }

  function createWriteBufferCoalescer(options) {
    return new WriteBufferCoalescer(options);
  }

  const exportedApi = Object.freeze({
    WriteBufferCoalescer,
    createWriteBufferCoalescer,
    WEBGPU_BUFFER_ALIGNMENT,
    DEFAULT_COALESCER_CAPACITY_BYTES,
    MAX_COALESCER_CAPACITY_BYTES,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WriteBufferCoalescer = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
