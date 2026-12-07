'use strict';

// Bucketed per-frame/per-fence deferred retirement queue & fixed-capacity zero-alloc
// stale-handle ring buffer for WebGPU resource lifecycle management.
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6RetireBatchQueue) and Node.js CommonJS (module.exports).

(function (root) {
  const DEFAULT_STALE_CAPACITY = 16384;
  const DEFAULT_FAST_HANDLE_LIMIT = 65536;
  const MAX_POOLED_BATCHES = 64;
  const MAX_POOLED_ENTRY_ARRAY = 4096;

  /** Fixed-capacity O(1) zero-alloc stale-handle ring with Set-compatible API. */
  class StaleHandleRing {
    constructor(capacity = DEFAULT_STALE_CAPACITY, fastLimit = DEFAULT_FAST_HANDLE_LIMIT) {
      this._capacity = typeof capacity === 'number' && Number.isSafeInteger(capacity) && capacity >= 1 ? capacity : DEFAULT_STALE_CAPACITY;
      this._fastLimit = typeof fastLimit === 'number' && Number.isSafeInteger(fastLimit) && fastLimit >= 0 ? fastLimit : DEFAULT_FAST_HANDLE_LIMIT;
      this._allocated = false;
      this._keys = null; this._prev = null; this._next = null;
      this._denseSlot = null; this._overflowSlot = null;
      this._head = -1; this._tail = -1; this._freeHead = -1;
      this._allocCursor = 0; this._size = 0;
    }

    get size() { return this._size; }
    get capacity() { return this._capacity; }

    _ensureAllocated() {
      if (this._allocated) return;
      const cap = this._capacity;
      this._keys = new Float64Array(cap);
      this._prev = new Int32Array(cap);
      this._next = new Int32Array(cap);
      this._denseSlot = this._fastLimit > 0 ? (cap < 65536 ? new Uint16Array(this._fastLimit) : new Int32Array(this._fastLimit)) : null;
      this._allocated = true;
    }

    _getSlot(h) {
      if (!this._allocated || typeof h !== 'number' || h < 0) return -1;
      if (h < this._fastLimit && (h | 0) === h) return this._denseSlot[h] - 1;
      if (this._overflowSlot !== null && Number.isSafeInteger(h)) {
        const s = this._overflowSlot.get(h);
        return s !== undefined ? s : -1;
      }
      return -1;
    }

    _setSlot(h, node) {
      if (h < this._fastLimit && (h | 0) === h) { this._denseSlot[h] = node + 1; return; }
      if (this._overflowSlot === null) this._overflowSlot = new Map();
      this._overflowSlot.set(h, node);
    }

    _clearSlot(h) {
      if (h < this._fastLimit && (h | 0) === h) this._denseSlot[h] = 0;
      else if (this._overflowSlot !== null) this._overflowSlot.delete(h);
    }

    _unlink(node) {
      const p = this._prev[node]; const n = this._next[node];
      if (p !== -1) this._next[p] = n; else this._head = n;
      if (n !== -1) this._prev[n] = p; else this._tail = p;
      this._prev[node] = -1; this._next[node] = -1;
    }

    _appendTail(node) {
      const t = this._tail;
      this._prev[node] = t; this._next[node] = -1;
      if (t !== -1) this._next[t] = node; else this._head = node;
      this._tail = node;
    }

    has(h) {
      if (this._size === 0 || !this._allocated || typeof h !== 'number' || h < 0) return false;
      if (h < this._fastLimit && (h | 0) === h) return this._denseSlot[h] !== 0;
      return this._overflowSlot !== null && this._overflowSlot.has(h);
    }

    add(h) {
      if (typeof h !== 'number' || h < 0 || !Number.isSafeInteger(h)) return this;
      this._ensureAllocated();
      const existing = this._getSlot(h);
      if (existing !== -1) {
        if (existing !== this._tail) { this._unlink(existing); this._appendTail(existing); }
        return this;
      }
      let node;
      if (this._size >= this._capacity) {
        node = this._head;
        this._clearSlot(this._keys[node]);
        this._unlink(node);
      } else {
        if (this._freeHead !== -1) { node = this._freeHead; this._freeHead = this._next[node]; }
        else node = this._allocCursor++;
        this._size += 1;
      }
      this._keys[node] = h;
      this._setSlot(h, node);
      this._appendTail(node);
      return this;
    }

    delete(h) {
      if (this._size === 0) return false;
      const node = this._getSlot(h);
      if (node === -1) return false;
      this._clearSlot(h);
      this._unlink(node);
      this._next[node] = this._freeHead;
      this._freeHead = node;
      this._size -= 1;
      return true;
    }

    clear() {
      if (this._size === 0) return;
      for (let cur = this._head; cur !== -1; cur = this._next[cur]) {
        const k = this._keys[cur];
        if (k >= 0 && k < this._fastLimit && (k | 0) === k) this._denseSlot[k] = 0;
      }
      if (this._overflowSlot !== null && this._overflowSlot.size > 0) this._overflowSlot.clear();
      this._head = -1; this._tail = -1; this._freeHead = -1;
      this._allocCursor = 0; this._size = 0;
    }
  }

  /** Bucketed per-frame/per-fence deferred retirement queue with pooled batch objects. */
  class RetireBatchQueue {
    constructor() {
      this._openBatch = null; this._sealedBatches = []; this._pool = [];
      this._totalCount = 0; this._totalBytes = 0; this._fenceDoneBatchCount = 0;
      this._nextToken = 1; this._nextFenceId = 1;
    }

    get length() { return this._totalCount; }
    get totalCount() { return this._totalCount; }
    get pendingBytes() { return this._totalBytes; }
    get hasFenceDonePending() { return this._fenceDoneBatchCount > 0; }
    get hasUnsealed() { return this._openBatch !== null && this._openBatch.entries.length > this._openBatch.head; }
    get batchCount() { return this._sealedBatches.length + (this.hasUnsealed ? 1 : 0); }

    _acquireBatch(retireFrame, sealed, hasFence, retireFence) {
      const b = this._pool.length > 0 ? this._pool.pop() : { entries: [] };
      b.retireFrame = retireFrame; b.retireFence = retireFence;
      b.sealed = sealed; b.hasFence = hasFence; b.fenceDone = false; b.fenceFailed = false;
      b.bytes = 0; b.head = 0; b._active = true; b._token = this._nextToken++;
      b.entries.length = 0;
      return b;
    }

    _recycleBatch(b) {
      if (!b) return;
      b._active = false; b._token = 0; b.bytes = 0; b.head = 0;
      if (b.entries.length > MAX_POOLED_ENTRY_ARRAY) b.entries = []; else b.entries.length = 0;
      if (this._pool.length < MAX_POOLED_BATCHES) this._pool.push(b);
    }

    _drainBatch(b, onEntry) {
      const entries = b.entries;
      const start = b.head; const end = entries.length;
      if (typeof onEntry === 'function') {
        for (let i = start; i < end; i += 1) {
          const entry = entries[i]; entries[i] = undefined; onEntry(entry);
        }
      }
      this._recycleBatch(b);
      return end - start;
    }

    _collectBatches(mode, argA, argB, onEntry) {
      const batches = this._sealedBatches;
      let writeIdx = 0; let single = null; let ready = null;
      for (let i = 0; i < batches.length; i += 1) {
        const b = batches[i];
        const eligible = mode === 0
          ? b.hasFence && (b.fenceDone || (argA && b.retireFence > 0 && b.retireFence <= argB))
          : b.hasFence ? b.fenceDone || (b.fenceFailed && argA - b.retireFrame >= argB) : argA - b.retireFrame >= argB;
        if (eligible) {
          this._totalCount = Math.max(0, this._totalCount - (b.entries.length - b.head));
          this._totalBytes = Math.max(0, this._totalBytes - b.bytes);
          if (b.fenceDone) this._fenceDoneBatchCount = Math.max(0, this._fenceDoneBatchCount - 1);
          b._active = false;
          if (single === null && ready === null) single = b;
          else if (ready === null) { ready = [single, b]; single = null; } else ready.push(b);
        } else {
          if (writeIdx !== i) batches[writeIdx] = b;
          writeIdx += 1;
        }
      }
      batches.length = writeIdx;
      const open = this._openBatch;
      if (mode === 1 && open !== null && open.entries.length > open.head && argA - open.retireFrame >= argB) {
        this._openBatch = null;
        this._totalCount = Math.max(0, this._totalCount - (open.entries.length - open.head));
        this._totalBytes = Math.max(0, this._totalBytes - open.bytes);
        open._active = false;
        if (single === null && ready === null) single = open;
        else if (ready === null) { ready = [single, open]; single = null; } else ready.push(open);
      }
      if (single !== null) return this._drainBatch(single, onEntry);
      if (ready === null) return 0;
      let collected = 0;
      for (let i = 0; i < ready.length; i += 1) collected += this._drainBatch(ready[i], onEntry);
      return collected;
    }

    push(entry, retireFrame = 0, byteSize = 0, retireFence = 0) {
      const safeBytes = typeof byteSize === 'number' && byteSize > 0 ? byteSize : 0;
      let b;
      if (typeof retireFence === 'number' && retireFence > 0) {
        const sealed = this._sealedBatches;
        b = sealed.length > 0 ? sealed[sealed.length - 1] : null;
        if (!b || !b.hasFence || b.fenceDone || b.fenceFailed || b.retireFence !== retireFence || b.retireFrame !== retireFrame) {
          b = this._acquireBatch(retireFrame, true, true, retireFence);
          sealed.push(b);
        }
      } else {
        if (this._openBatch !== null && this._openBatch.retireFrame !== retireFrame) this.sealOpenBatch(false, 0);
        if (this._openBatch === null) this._openBatch = this._acquireBatch(retireFrame, false, false, 0);
        b = this._openBatch;
      }
      b.entries.push(entry); b.bytes += safeBytes;
      this._totalCount += 1; this._totalBytes += safeBytes;
      return b;
    }

    sealOpenBatch(hasFence = false, fenceId = 0) {
      const b = this._openBatch;
      if (b === null || b.entries.length <= b.head) {
        if (b !== null) { this._openBatch = null; this._recycleBatch(b); }
        return null;
      }
      this._openBatch = null;
      b.sealed = true; b.hasFence = Boolean(hasFence);
      b.retireFence = b.hasFence ? (typeof fenceId === 'number' && fenceId > 0 ? fenceId : this._nextFenceId++) : 0;
      b.fenceDone = false; b.fenceFailed = false;
      this._sealedBatches.push(b);
      return b;
    }

    sealOpenBatchEpoch() { return this.sealOpenBatch(false, 0); }

    markBatchFenceDone(b, token) {
      if (!b || !b._active || (token !== undefined && b._token !== token) || !b.hasFence || b.fenceDone) return false;
      b.fenceDone = true; this._fenceDoneBatchCount += 1; return true;
    }

    markBatchFenceFailed(b, token) {
      if (!b || !b._active || (token !== undefined && b._token !== token) || !b.hasFence) return false;
      b.fenceFailed = true; return true;
    }

    collectFenceDone(completedFenceOrCb, maybeCb) {
      const hasCutoff = typeof completedFenceOrCb === 'number';
      if (!hasCutoff && this._fenceDoneBatchCount === 0) return 0;
      if (this._sealedBatches.length === 0) { this._fenceDoneBatchCount = 0; return 0; }
      const onEntry = hasCutoff ? (typeof maybeCb === 'function' ? maybeCb : null) : (typeof completedFenceOrCb === 'function' ? completedFenceOrCb : null);
      return this._collectBatches(0, hasCutoff, hasCutoff ? completedFenceOrCb : -1, onEntry);
    }

    collect(currentFrame, framesInFlight, force, onEntry) {
      if (this._totalCount === 0) return 0;
      return force ? this.drainAll(onEntry) : this._collectBatches(1, currentFrame, framesInFlight, onEntry);
    }

    _trimBatch(b, shouldContinue, onEntry, getByteSize) {
      const entries = b.entries;
      let popped = 0;
      while (b.head < entries.length && shouldContinue()) {
        const entry = entries[b.head]; entries[b.head++] = undefined;
        const sz = typeof getByteSize === 'function' ? getByteSize(entry) : 0;
        b.bytes = Math.max(0, b.bytes - sz);
        this._totalBytes = Math.max(0, this._totalBytes - sz);
        this._totalCount = Math.max(0, this._totalCount - 1);
        popped += 1;
        if (typeof onEntry === 'function') onEntry(entry);
      }
      return popped;
    }

    trimOldestUntil(shouldContinue, onEntry, getByteSize) {
      if (this._totalCount === 0 || typeof shouldContinue !== 'function') return 0;
      let popped = 0; let dropLeading = 0;
      const batches = this._sealedBatches;
      for (let bi = 0; bi < batches.length && shouldContinue(); bi += 1) {
        const b = batches[bi];
        popped += this._trimBatch(b, shouldContinue, onEntry, getByteSize);
        if (b.head >= b.entries.length) {
          if (b.fenceDone) this._fenceDoneBatchCount = Math.max(0, this._fenceDoneBatchCount - 1);
          this._recycleBatch(b); dropLeading += 1;
        } else break;
      }
      if (dropLeading > 0) {
        const rem = batches.length - dropLeading;
        for (let i = 0; i < rem; i += 1) batches[i] = batches[i + dropLeading];
        batches.length = rem;
      }
      if (this._openBatch !== null && shouldContinue()) {
        popped += this._trimBatch(this._openBatch, shouldContinue, onEntry, getByteSize);
        if (this._openBatch.head >= this._openBatch.entries.length) {
          const done = this._openBatch; this._openBatch = null; this._recycleBatch(done);
        }
      }
      return popped;
    }

    forEachPending(fn) {
      if (typeof fn !== 'function' || this._totalCount === 0) return;
      for (let bi = 0; bi < this._sealedBatches.length; bi += 1) {
        const b = this._sealedBatches[bi];
        for (let i = b.head; i < b.entries.length; i += 1) fn(b.entries[i]);
      }
      if (this._openBatch !== null) {
        for (let i = this._openBatch.head; i < this._openBatch.entries.length; i += 1) fn(this._openBatch.entries[i]);
      }
    }

    drainAll(onEntry) {
      this._nextToken += 1;
      const batches = this._sealedBatches; const open = this._openBatch;
      this._sealedBatches = []; this._openBatch = null;
      this._totalCount = 0; this._totalBytes = 0; this._fenceDoneBatchCount = 0;
      let drained = 0;
      for (let i = 0; i < batches.length; i += 1) { batches[i]._active = false; drained += this._drainBatch(batches[i], onEntry); }
      if (open !== null) { open._active = false; drained += this._drainBatch(open, onEntry); }
      return drained;
    }

    clear() { return this.drainAll(null); }
    reset() { return this.drainAll(null); }
  }

  const api = Object.freeze({
    DEFAULT_STALE_CAPACITY, DEFAULT_FAST_HANDLE_LIMIT, MAX_POOLED_BATCHES,
    StaleHandleRing, RetireBatchQueue,
    createStaleHandleRing: (cap, fl) => new StaleHandleRing(cap, fl),
    createRetireBatchQueue: () => new RetireBatchQueue(),
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6RetireBatchQueue = api;
  if (root && typeof root === 'object') root.PlayGta6RetireBatchQueue = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
