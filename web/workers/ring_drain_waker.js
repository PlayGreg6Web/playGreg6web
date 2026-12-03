'use strict';

// Direct ring wake-up for the WebGPU worker (#2419). The worker used to drain the SAB command ring
// only on `drain-ring` messages, which the producer pthreads send through the coordinator worker
// (loader.js). The coordinator also calls the runtime's diagnostics export every 2 s; when that call
// blocked on a runtime lock held by a producer that was itself waiting for ring space, nobody
// relayed `drain-ring`, the ring stayed full and the producer waited out its whole 30 s deadline.
//
// Here the worker waits on the ring header's NOTIFY_SEQ word with `Atomics.waitAsync` (every
// producer write bumps and notifies it) and drains on each wake, so the drain no longer depends on
// the coordinator. A bounded wait doubles as a watchdog: when it times out with bytes still on the
// ring (a drain that stopped without progress, no new write to notify), it drains again. A wake
// while the time-sliced drain (ring_drain_slicer.js) has a continuation pending leaves the bytes to
// that continuation. The relayed `drain-ring` messages stay as they are; a redundant drain of an
// empty ring is cheap.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6RingDrainWaker) and Node CommonJS.
(function initPlayGta6RingDrainWaker(root) {
  const NOTIFY_SEQ = 7;
  const DEFAULT_WATCHDOG_MS = 250;

  function ringHeader(ring) {
    const hdr = ring && ring.headerI32;
    if (!(hdr instanceof Int32Array) || hdr.length <= NOTIFY_SEQ) return null;
    if (typeof SharedArrayBuffer === 'undefined' || !(hdr.buffer instanceof SharedArrayBuffer)) return null;
    return hdr;
  }

  function ringUsed(ring) {
    try {
      return typeof ring.availableBytes === 'function' ? ring.availableBytes() : 0;
    } catch (_) {
      return 0;
    }
  }

  class RingDrainWaker {
    /**
     * @param {object} processor   executor whose `ring` / `_destroyed` / `_drainSlicer` are read
     * @param {() => void} drain   the handler's own drain-ring path
     */
    constructor(processor, drain, options = {}) {
      this.processor = processor;
      this._drain = drain;
      this.watchdogMs =
        Number.isFinite(options.watchdogMs) && options.watchdogMs > 0 ? options.watchdogMs : DEFAULT_WATCHDOG_MS;
      this._ring = null;
      this._hdr = null;
      this._waiting = false;
      this._stopped = false;
      this._onWake = (value) => this._wake(value);
      this.stats = { wakes: 0, drains: 0, watchdogDrains: 0 };
    }

    /** Starts (or moves) the wait onto the processor's current ring; O(1) when already waiting on it. */
    arm() {
      const ring = this.processor && this.processor.ring;
      if (this._stopped || !ring || (ring === this._ring && this._waiting)) return false;
      const hdr = ringHeader(ring);
      if (!hdr || typeof Atomics.waitAsync !== 'function') return false;
      this._ring = ring;
      this._hdr = hdr;
      if (!this._waiting) this._wait();
      return true;
    }

    stop() {
      this._stopped = true;
    }

    _wait() {
      const hdr = this._hdr;
      let res;
      try {
        res = Atomics.waitAsync(hdr, NOTIFY_SEQ, Atomics.load(hdr, NOTIFY_SEQ), this.watchdogMs);
      } catch (_) {
        this._waiting = false;
        return;
      }
      this._waiting = true;
      if (res.async) res.value.then(this._onWake);
      else Promise.resolve(res.value).then(this._onWake);
    }

    // `_waiting` stays true through the drain, so a drain-ring re-arm from inside it is a no-op.
    _wake(value) {
      const processor = this.processor;
      const ring = this._ring;
      if (this._stopped || !processor || processor._destroyed || ring !== processor.ring || ring.isShutdown) {
        this._waiting = false;
        if (!this._stopped && processor && !processor._destroyed) this.arm();
        return;
      }
      this.stats.wakes += 1;
      const slicer = processor._drainSlicer;
      if (!(slicer && slicer.pending) && ringUsed(ring) > 0) {
        this.stats.drains += 1;
        if (value === 'timed-out') this.stats.watchdogDrains += 1;
        try {
          this._drain();
        } catch (_) {
          // The drain path reports its own errors.
        }
      }
      if (!this._stopped && !processor._destroyed && ring === processor.ring) this._wait();
      else this._waiting = false;
    }
  }

  /** Worker side: one waker per processor, armed from the drain-ring path (no-op without waitAsync / SAB). */
  function armFor(processor, drain, options) {
    if (!processor) return null;
    let waker = processor._ringDrainWaker;
    if (!waker) {
      if (typeof Atomics === 'undefined' || typeof Atomics.waitAsync !== 'function') return null;
      waker = new RingDrainWaker(processor, drain, options);
      processor._ringDrainWaker = waker;
    }
    waker.arm();
    return waker;
  }

  const api = { RingDrainWaker, armFor, DEFAULT_WATCHDOG_MS };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6RingDrainWaker = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
