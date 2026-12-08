'use strict';

// Bounded pooled Uint8Array slab for transient staged CreateBindGroup(2) replay payloads (#2419).
// Eliminates per-packet Uint8Array().slice() GC churn on the hot path:
//   - Bump-allocates 4-byte aligned slices inside a single lazily allocated slab (default 2 MiB).
//   - O(1) live-entry tracking resets the bump cursor to 0 whenever liveCount reaches 0
//     (the common case since >90% of bind groups are destroyed within the same frame).
//   - On wrap with surviving entries, performs a single-pass in-place copyWithin compaction
//     (valid because pending Map insertion order is strictly ascending slabOffset order).
//   - Cleanly falls back to standalone Uint8Array copies for oversize payloads or full slabs.
//
// UMD: classic Web Worker (importScripts -> globalThis.PlayGta6ReplayBgSlab) & Node CommonJS.

(function initPlayGta6ReplayBgSlab(root) {
  const DEFAULT_SLAB_BYTES = 2 * 1024 * 1024; // 2 MiB
  const MIN_SLAB_BYTES = 4096;
  const MAX_SLAB_ENTRY_BYTES = 65536;

  function copyFromDataView(srcView, srcOffset, dstBytes, dstView, dstOffset, byteLen) {
    const words = byteLen >>> 2;
    let sp = srcOffset;
    let dp = dstOffset;
    for (let i = 0; i < words; i += 1, sp += 4, dp += 4) {
      dstView.setUint32(dp, srcView.getUint32(sp, true), true);
    }
    const tail = byteLen & 3;
    for (let i = 0; i < tail; i += 1) {
      dstBytes[dp + i] = srcView.getUint8(sp + i);
    }
  }

  function allocateStandalone(entry, view, payloadOffset, payloadBytes) {
    entry.slabOwned = false;
    entry.slabOffset = 0;
    entry.slabLen = 0;
    entry.payloadBytes = payloadBytes;
    entry.payload = new Uint8Array(
      view.buffer,
      view.byteOffset + payloadOffset,
      payloadBytes
    ).slice();
  }

  class ReplayBgSlab {
    constructor(capacityBytes = DEFAULT_SLAB_BYTES) {
      const cap =
        typeof capacityBytes === 'number' && Number.isFinite(capacityBytes) && capacityBytes >= MIN_SLAB_BYTES
          ? (Math.floor(capacityBytes) & ~3)
          : DEFAULT_SLAB_BYTES;
      this.capacity = cap;
      this._maxEntryBytes = Math.min(MAX_SLAB_ENTRY_BYTES, cap >>> 2);
      this._buf = null;
      this._bytes = null;
      this._view = null;
      this.offset = 0;
      this.liveCount = 0;
      this.liveBytes = 0;
      this.slabAllocs = 0;
      this.standaloneFallbacks = 0;
      this.resets = 0;
      this.compactions = 0;
    }

    _ensureBacking() {
      if (this._buf !== null) return;
      this._buf = new ArrayBuffer(this.capacity);
      this._bytes = new Uint8Array(this._buf);
      this._view = new DataView(this._buf);
    }

    getDataView() {
      return this._view;
    }

    getStats() {
      return {
        capacity: this.capacity,
        offset: this.offset,
        liveCount: this.liveCount,
        liveBytes: this.liveBytes,
        slabAllocs: this.slabAllocs,
        standaloneFallbacks: this.standaloneFallbacks,
        resets: this.resets,
        compactions: this.compactions,
      };
    }

    compact(pendingMap) {
      if (this.liveCount <= 0) {
        this.liveCount = 0;
        this.liveBytes = 0;
        if (this.offset > 0) {
          this.offset = 0;
          this.resets += 1;
        }
        return true;
      }
      if (!pendingMap || !this._bytes) return false;
      let writePos = 0;
      let seenLive = 0;
      const bytes = this._bytes;
      for (const e of pendingMap.values()) {
        if (!e || !e.slabOwned) continue;
        if (e.slabOffset < writePos) {
          // Safety guard: should never happen under ascending insertion order.
          return false;
        }
        if (e.slabOffset !== writePos) {
          bytes.copyWithin(writePos, e.slabOffset, e.slabOffset + e.payloadBytes);
          e.slabOffset = writePos;
        }
        writePos += e.slabLen;
        seenLive += 1;
      }
      this.offset = writePos;
      this.liveBytes = writePos;
      this.liveCount = seenLive;
      this.compactions += 1;
      return true;
    }

    alloc(entry, view, payloadOffset, payloadBytes, pendingMap) {
      if (payloadBytes <= 0 || payloadBytes > this._maxEntryBytes) {
        allocateStandalone(entry, view, payloadOffset, payloadBytes);
        this.standaloneFallbacks += 1;
        return false;
      }
      this._ensureBacking();
      const alignedLen = (payloadBytes + 3) & ~3;
      if (this.liveCount === 0 && this.offset > 0) {
        this.offset = 0;
        this.liveBytes = 0;
        this.resets += 1;
      }
      if (this.offset + alignedLen > this.capacity) {
        if (this.liveBytes + alignedLen <= this.capacity && this.compact(pendingMap) && this.offset + alignedLen <= this.capacity) {
          // Compacted cleanly in-place.
        } else {
          allocateStandalone(entry, view, payloadOffset, payloadBytes);
          this.standaloneFallbacks += 1;
          return false;
        }
      }
      const off = this.offset;
      copyFromDataView(view, payloadOffset, this._bytes, this._view, off, payloadBytes);
      entry.slabOwned = true;
      entry.slabOffset = off;
      entry.slabLen = alignedLen;
      entry.payloadBytes = payloadBytes;
      entry.payload = null;
      this.offset = off + alignedLen;
      this.liveCount += 1;
      this.liveBytes += alignedLen;
      this.slabAllocs += 1;
      return true;
    }

    free(entry) {
      if (!entry || !entry.slabOwned) return;
      entry.slabOwned = false;
      this.liveCount -= 1;
      this.liveBytes -= entry.slabLen;
      if (this.liveCount <= 0) {
        this.liveCount = 0;
        this.liveBytes = 0;
        if (this.offset > 0) {
          this.offset = 0;
          this.resets += 1;
        }
      }
    }

    sliceEntry(entry) {
      if (!entry) return new Uint8Array(0);
      if (entry.payload) return entry.payload;
      if (!entry.slabOwned || !this._bytes) return new Uint8Array(0);
      return this._bytes.slice(entry.slabOffset, entry.slabOffset + entry.payloadBytes);
    }

    clear() {
      this.offset = 0;
      this.liveCount = 0;
      this.liveBytes = 0;
    }
  }

  const api = Object.freeze({
    DEFAULT_SLAB_BYTES,
    MIN_SLAB_BYTES,
    MAX_SLAB_ENTRY_BYTES,
    ReplayBgSlab,
  });

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.PlayGta6ReplayBgSlab = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
