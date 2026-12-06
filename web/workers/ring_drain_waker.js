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
  // padding[1] (byte offset 36); word 8 (padding[0], offset 32) is reserved for DEVICE_RECOVERY_GEN (#3147).
  const WAKER_FLAGS_IDX = 9;
  const WAKER_ARMED_BIT = 1 << 0;
  const DEFAULT_WATCHDOG_MS = 250;

  function ringHeader(ring) {
    const hdr = ring && ring.headerI32;
    if (!(hdr instanceof Int32Array) || hdr.length <= NOTIFY_SEQ) return null;
    if (typeof SharedArrayBuffer === 'undefined' || !(hdr.buffer instanceof SharedArrayBuffer)) return null;
    return hdr;
  }

  function setWakerArmed(hdr) {
    if (!hdr || hdr.length <= WAKER_FLAGS_IDX || typeof Atomics === 'undefined') return;
    try {
      Atomics.or(hdr, WAKER_FLAGS_IDX, WAKER_ARMED_BIT);
    } catch (_) {
      // Ignore invalid/detached header views.
    }
  }

  function clearWakerArmed(hdr) {
    if (!hdr || hdr.length <= WAKER_FLAGS_IDX || typeof Atomics === 'undefined') return;
    try {
      Atomics.and(hdr, WAKER_FLAGS_IDX, ~WAKER_ARMED_BIT);
    } catch (_) {
      // Ignore invalid/detached header views.
    }
  }

  function isWakerArmed(ring) {
    const hdr = ring && (ring.headerI32 || ring.headerU32);
    if (!hdr || hdr.length <= WAKER_FLAGS_IDX) return false;
    if (typeof Atomics === 'undefined' || typeof Atomics.load !== 'function') return false;
    try {
      return (Atomics.load(hdr, WAKER_FLAGS_IDX) & WAKER_ARMED_BIT) !== 0;
    } catch (_) {
      return false;
    }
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
      this._onWakeError = () => {
        this._waiting = false;
        clearWakerArmed(this._hdr);
      };
      this.stats = { wakes: 0, drains: 0, watchdogDrains: 0 };
    }

    get isArmed() {
      return this._waiting && !this._stopped && isWakerArmed(this._ring);
    }

    /** Alias for `arm()` to start the Atomics.waitAsync loop on the processor's current ring. */
    start() {
      return this.arm();
    }

    /** Starts (or moves) the wait onto the processor's current ring; O(1) when already waiting on it. */
    arm() {
      const ring = this.processor && this.processor.ring;
      if (this._stopped || !ring || ring.isShutdown || (ring === this._ring && this._waiting)) return false;
      const hdr = ringHeader(ring);
      if (!hdr || typeof Atomics === 'undefined' || typeof Atomics.waitAsync !== 'function') {
        if (this._hdr && this._hdr !== hdr) clearWakerArmed(this._hdr);
        return false;
      }
      if (this._hdr && this._hdr !== hdr) {
        clearWakerArmed(this._hdr);
      }
      this._ring = ring;
      this._hdr = hdr;
      if (!this._waiting) {
        return this._wait();
      }
      return true;
    }

    stop() {
      this._stopped = true;
      this._waiting = false;
      const hdr = this._hdr;
      clearWakerArmed(hdr);
      if (hdr && typeof Atomics !== 'undefined' && typeof Atomics.notify === 'function') {
        try {
          Atomics.notify(hdr, NOTIFY_SEQ, 1);
        } catch (_) {
          // Ignore detached/invalid header views.
        }
      }
    }

    _wait(expectedSeq) {
      const hdr = this._hdr;
      const seq = expectedSeq !== undefined ? expectedSeq : Atomics.load(hdr, NOTIFY_SEQ);
      let res;
      try {
        res = Atomics.waitAsync(hdr, NOTIFY_SEQ, seq, this.watchdogMs);
      } catch (_) {
        this._waiting = false;
        clearWakerArmed(hdr);
        return false;
      }
      this._waiting = true;
      // Publish WAKER_ARMED_BIT after waitAsync registers on NOTIFY_SEQ so any producer that
      // observes the bit after its Atomics.add/notify is guaranteed to wake this wait (or caused
      // waitAsync to resolve immediately with 'not-equal').
      setWakerArmed(hdr);
      if (res && res.async) res.value.then(this._onWake, this._onWakeError);
      else Promise.resolve(res ? res.value : 'not-equal').then(this._onWake, this._onWakeError);
      return true;
    }

    // `_waiting` stays true through the drain, so a drain-ring re-arm from inside it is a no-op.
    _wake(value) {
      const processor = this.processor;
      const ring = this._ring;
      const hdr = this._hdr;
      if (this._stopped || !processor || processor._destroyed || !ring || ring !== processor.ring || ring.isShutdown) {
        this._waiting = false;
        clearWakerArmed(hdr);
        if (!this._stopped && processor && !processor._destroyed && processor.ring && processor.ring !== ring) {
          this.arm();
        }
        return;
      }
      this.stats.wakes += 1;
      let seqBeforeDrain;
      const slicer = processor._drainSlicer;
      if (!(slicer && slicer.pending)) {
        // Snapshot NOTIFY_SEQ before checking ringUsed/draining so any write arriving after drain
        // checks emptiness (and skipping postMessage because WAKER_ARMED_BIT is set) causes the
        // next _wait(seqBeforeDrain) to return 'not-equal' immediately instead of sleeping.
        seqBeforeDrain = Atomics.load(hdr, NOTIFY_SEQ);
        if (ringUsed(ring) > 0) {
          this.stats.drains += 1;
          if (value === 'timed-out') this.stats.watchdogDrains += 1;
          try {
            this._drain();
          } catch (_) {
            // The drain path reports its own errors.
          }
        }
      }
      if (!this._stopped && !processor._destroyed && ring === processor.ring && !ring.isShutdown) {
        this._wait(seqBeforeDrain);
      } else {
        this._waiting = false;
        clearWakerArmed(hdr);
      }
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

  const api = {
    RingDrainWaker,
    armFor,
    isWakerArmed,
    DEFAULT_WATCHDOG_MS,
    WAKER_FLAGS_IDX,
    WAKER_ARMED_BIT,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6RingDrainWaker = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
