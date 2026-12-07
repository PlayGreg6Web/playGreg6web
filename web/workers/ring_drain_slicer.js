'use strict';

// Time-sliced SAB ring drain for the browser executor (#2419). On by default (6 ms slices);
// `?drainSliceMs=N` sets the slice, `?drainSliceMs=0` turns it off (worker option `drainSliceMs`).
//
// From world load the title waits on tens of GPU read-backs per second. Their mapAsync callbacks
// reach the worker within ~2 ms, but `drainRing` used to run until the ring was empty (tasks of
// 16-235 ms), so the callbacks queued behind it for p50 27-104 ms / p90 ~411 ms while the GPU idled.
// Here a drain stops at the first ring batch boundary past its deadline, the worker yields one
// macrotask (MessageChannel, so no 4 ms timer clamp) for map callbacks and other tasks, and then
// continues the drain from the message handler.
//
// Safe point: a batch boundary is a packet boundary, the same place a drain already stops whenever
// the ring is momentarily empty (mid-frame, mid-pass recording). Encoders the processor holds across
// packets are plain JS state; canvas textures are acquired and submitted inside one Present packet.
// Ordering: a message that executes command buffers outside the ring (cmdBuffer / submit / batch
// queue) first drains the rest of the ring unsliced, as the loader posts `drain-ring` before them.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6RingDrainSlicer) and Node CommonJS.
(function initPlayGta6RingDrainSlicer(root) {
  const DEFAULT_SLICE_MS = 12;
  const MAX_SLICE_MS = 100;
  // Pure unclamped MessageChannel continuation by default (0 = disabled) to avoid Chrome's
  // >=4 ms nested setTimeout(0) clamp. Callers may still opt into periodic timer yields via
  // explicit `timerYieldEvery: N` (or `true`, which uses EXPLICIT_TIMER_YIELD_EVERY).
  const DEFAULT_TIMER_YIELD_EVERY = 0;
  const EXPLICIT_TIMER_YIELD_EVERY = 32;
  // Ring packets per batch while slicing: the deadline is checked between batches.
  // Raised 64 -> 512 (Wave 6G-1, #2419) to avoid ~1,250/frame batch fragmentation and
  // per-batch flushCoalescedBufferWrites() churn on ~80k-packet 3D frames while keeping
  // slice deadline granularity well under the 12 ms budget.
  const DEFAULT_BATCH_PACKETS = 512;
  // Upper bound on repeated synchronous drains in settleBefore* to guard against pathological rings.
  const MAX_UNBOUNDED_DRAIN_ITERS = 4096;
  // GpuRingBuffer.HEADER_INDEX.READ_POS (web/workers/gpu_ring.js).
  const GPU_RING_HDR_READ_POS = 5;

  function ringAvailableBytes(ring) {
    if (!ring || typeof ring.availableBytes !== 'function') return 0;
    try {
      const avail = ring.availableBytes();
      return typeof avail === 'number' && avail > 0 ? avail : 0;
    } catch (_) {
      return 0;
    }
  }

  function ringReadPos(ring) {
    if (!ring) return null;
    try {
      if (typeof ring.readPos === 'number') return ring.readPos;
      if (ring.headerU32 && typeof Atomics !== 'undefined' && typeof Atomics.load === 'function') {
        return Atomics.load(ring.headerU32, GPU_RING_HDR_READ_POS);
      }
    } catch (_) {
      // Ignore detached or mock ring access errors.
    }
    return null;
  }

  function defaultNow() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  /** Slice length in ms from a query/worker option: default when absent, 0 (off) for 0/false/off. */
  function resolveSliceMs(value) {
    if (value === undefined || value === null || value === '' || value === true) return DEFAULT_SLICE_MS;
    if (value === false || value === 'false' || value === 'off') return 0;
    const n = Number(value);
    if (!Number.isFinite(n)) return DEFAULT_SLICE_MS;
    if (n <= 0) return 0;
    return Math.min(MAX_SLICE_MS, n);
  }

  /** Consecutive MessageChannel slice count before yielding via setTimeout(0); 0/false disables. */
  function resolveTimerYieldEvery(value) {
    if (value === undefined || value === null || value === '') {
      return DEFAULT_TIMER_YIELD_EVERY;
    }
    if (value === true || value === 'true') {
      return EXPLICIT_TIMER_YIELD_EVERY;
    }
    if (value === false || value === 'false' || value === 'off') return 0;
    const n = Number(value);
    if (!Number.isFinite(n)) return DEFAULT_TIMER_YIELD_EVERY;
    if (n <= 0) return 0;
    return Math.max(1, Math.floor(n));
  }

  /** One-macrotask yield: MessageChannel (unclamped), setTimeout(0) where there is none. */
  function createMacrotaskScheduler() {
    if (typeof MessageChannel === 'function') {
      const channel = new MessageChannel();
      const queue = [];
      const hasRef = typeof channel.port1.ref === 'function';
      const hasUnref = typeof channel.port1.unref === 'function';
      let closed = false;
      channel.port1.onmessage = () => {
        const fn = queue.shift();
        if (queue.length === 0 && hasUnref) channel.port1.unref();
        if (fn) fn();
      };
      // Node: keep port1 unref'd while idle so an unused slicer never holds the process open,
      // but ref() while a queued yield is in flight so Node cannot emit beforeExit mid-drain.
      if (hasUnref) channel.port1.unref();
      const schedule = (fn) => {
        if (closed) return;
        queue.push(fn);
        if (queue.length === 1 && hasRef) channel.port1.ref();
        try {
          channel.port2.postMessage(0);
        } catch (err) {
          queue.pop();
          if (queue.length === 0 && hasUnref) channel.port1.unref();
          throw err;
        }
      };
      schedule.close = () => {
        if (closed) return;
        closed = true;
        queue.length = 0;
        channel.port1.onmessage = null;
        if (hasUnref) channel.port1.unref();
        try { channel.port1.close(); } catch (_) {}
        try { channel.port2.close(); } catch (_) {}
      };
      return schedule;
    }
    return (fn) => setTimeout(fn, 0);
  }

  /** Ring messages that execute command buffers outside the ring and so must follow its bytes. */
  function needsRingOrder(payload) {
    return Boolean(
      payload &&
        (payload.cmdBuffer ||
          payload.type === 'execute-batch-queue' ||
          payload.type === 'submit' ||
          payload.type === 'executeBatch')
    );
  }

  class RingDrainSlicer {
    constructor(processor, sliceMs, options = {}) {
      this.processor = processor;
      this.sliceMs = sliceMs;
      this._now = typeof options.now === 'function' ? options.now : defaultNow;
      this._ownsScheduler = typeof options.schedule !== 'function';
      this._schedule = this._ownsScheduler ? createMacrotaskScheduler() : options.schedule;
      this._setTimeoutFn =
        typeof options.setTimeout === 'function'
          ? options.setTimeout
          : typeof options.setTimeoutFn === 'function'
            ? options.setTimeoutFn
            : typeof setTimeout === 'function'
              ? setTimeout
              : null;
      this._clearTimeoutFn =
        typeof options.clearTimeout === 'function'
          ? options.clearTimeout
          : typeof options.clearTimeoutFn === 'function'
            ? options.clearTimeoutFn
            : typeof clearTimeout === 'function'
              ? clearTimeout
              : null;
      this.timerYieldEvery = resolveTimerYieldEvery(options.timerYieldEvery);
      this.deadlineMs = 0;
      this.unbounded = false;
      this.lastBytesDrained = 0;
      this.pending = false;
      this._pendingKind = 0; // 0 = none, 1 = channel, 2 = timer
      this._pendingContinue = null;
      this._pendingTimerId = null;
      this._channelInFlight = false;
      this._consecutiveChannelYields = 0;
      this._disposed = false;
      this.stats = { drains: 0, cutDrains: 0, yields: 0, timerYields: 0, orderFlushes: 0 };

      this._onChannelTick = () => {
        this._channelInFlight = false;
        if (this._disposed || !this.pending || this._pendingKind !== 1) return;
        const fn = this._pendingContinue;
        this.pending = false;
        this._pendingKind = 0;
        this._pendingContinue = null;
        this.stats.yields += 1;
        if (!this.processor._destroyed && typeof fn === 'function') fn();
      };

      this._onTimerTick = () => {
        if (this._disposed || !this.pending || this._pendingKind !== 2) return;
        const fn = this._pendingContinue;
        this.pending = false;
        this._pendingKind = 0;
        this._pendingContinue = null;
        this._pendingTimerId = null;
        this._consecutiveChannelYields = 0;
        this.stats.yields += 1;
        this.stats.timerYields += 1;
        if (!this.processor._destroyed && typeof fn === 'function') fn();
      };
    }

    /** True once the running drain is past its deadline (checked between ring batches). */
    expired() {
      return this.deadlineMs > 0 && this._now() >= this.deadlineMs;
    }

    /** Runs one drain with a deadline (none while `unbounded`). */
    run(inner, opts) {
      this.deadlineMs = this.unbounded ? 0 : this._now() + this.sliceMs;
      this.stats.drains += 1;
      try {
        const res = inner.call(this.processor, opts);
        this.lastBytesDrained = res && res.bytesDrained > 0 ? res.bytesDrained : 0;
        return res;
      } finally {
        this.deadlineMs = 0;
      }
    }

    _cancelPending() {
      this.pending = false;
      this._pendingKind = 0;
      this._pendingContinue = null;
      if (this._pendingTimerId !== null) {
        const timerId = this._pendingTimerId;
        this._pendingTimerId = null;
        const clearFn = this._clearTimeoutFn;
        if (typeof clearFn === 'function') {
          try {
            clearFn(timerId);
          } catch (_) {
            // Ignore host clearTimeout errors during teardown.
          }
        }
      }
    }

    /**
     * After a drain: when it made progress but left bytes in the ring, yields one macrotask and
     * then calls `continueDrain` (the handler's own drain-ring path). Returns true when scheduled.
     */
    afterDrain(result, continueDrain) {
      const processor = this.processor;
      if (this.unbounded || this.pending || this._disposed || processor._destroyed) return false;
      const avail = ringAvailableBytes(processor.ring);
      if (!(avail > 0)) {
        this._consecutiveChannelYields = 0;
        return false;
      }
      if (!result || !(result.bytesDrained > 0)) return false;
      this.pending = true;
      this._pendingContinue = continueDrain;
      this.stats.cutDrains += 1;
      const useTimer =
        this.timerYieldEvery > 0 &&
        this._setTimeoutFn !== null &&
        this._consecutiveChannelYields + 1 >= this.timerYieldEvery;
      if (useTimer) {
        this._pendingKind = 2;
        this._pendingTimerId = null;
        const scheduleTimer = this._setTimeoutFn;
        const timerId = scheduleTimer(this._onTimerTick, 0);
        if (this.pending && this._pendingKind === 2) {
          this._pendingTimerId = timerId;
        }
      } else {
        this._pendingKind = 1;
        this._consecutiveChannelYields += 1;
        if (!this._channelInFlight) {
          this._channelInFlight = true;
          this._schedule(this._onChannelTick);
        }
      }
      return true;
    }

    /** Before a message that must follow the ring bytes: drains pending or unread ring bytes unsliced. */
    settleBefore(payload, continueDrain) {
      if (!needsRingOrder(payload) || !this.processor || this.processor._destroyed || this._disposed) {
        return false;
      }
      const ring = this.processor.ring;
      if (!this.pending && !(ringAvailableBytes(ring) > 0)) return false;
      this._cancelPending();
      this._consecutiveChannelYields = 0;
      this.stats.orderFlushes += 1;
      this.unbounded = true;
      try {
        // Small batches can hit the drain's batch cap before the ring is empty: repeat while it moves.
        let iters = 0;
        do {
          iters += 1;
          this.lastBytesDrained = 0;
          continueDrain();
        } while (
          iters < MAX_UNBOUNDED_DRAIN_ITERS &&
          this.lastBytesDrained > 0 &&
          !this.processor._destroyed &&
          !this._disposed &&
          ringAvailableBytes(ring) > 0
        );
      } finally {
        this.unbounded = false;
      }
      return true;
    }

    /** Cancels any pending continuation timer/channel tick and closes owned MessageChannel ports. */
    dispose() {
      this._disposed = true;
      this._cancelPending();
      this._consecutiveChannelYields = 0;
      if (this._ownsScheduler && this._schedule && typeof this._schedule.close === 'function') {
        this._schedule.close();
      }
    }

    summary() {
      return { sliceMs: this.sliceMs, timerYieldEvery: this.timerYieldEvery, ...this.stats };
    }
  }

  /**
   * Worker handler helper: before executing any message that carries commands outside the SAB ring,
   * synchronously drain unread ring bytes both when time-slicing is active (`processor._drainSlicer`)
   * and when slicing is disabled/null (`drainSliceMs === 0`).
   */
  function settleBeforeMessage(processor, payload, continueDrain) {
    if (!processor || processor._destroyed || !needsRingOrder(payload)) return false;
    const slicer = processor._drainSlicer;
    if (slicer && typeof slicer.settleBefore === 'function') {
      return slicer.settleBefore(payload, continueDrain);
    }
    if (typeof processor.drainRing !== 'function' || typeof continueDrain !== 'function') return false;
    const ring = processor.ring;
    let avail = ringAvailableBytes(ring);
    if (!(avail > 0)) return false;
    let iters = 0;
    while (avail > 0 && !processor._destroyed && iters < MAX_UNBOUNDED_DRAIN_ITERS) {
      iters += 1;
      const beforeAvail = avail;
      const beforeReadPos = ringReadPos(ring);
      continueDrain();
      avail = ringAvailableBytes(ring);
      if (!(avail > 0)) break;
      const afterReadPos = beforeReadPos !== null ? ringReadPos(ring) : null;
      if (afterReadPos !== null ? afterReadPos === beforeReadPos : avail >= beforeAvail) {
        break;
      }
    }
    return true;
  }

  /**
   * Worker init: installs the slicer as `processor._drainSlicer` (unless the slice resolves to 0),
   * wrapping the instance's drainRing and shrinking its ring batches so the deadline is checked often.
   */
  function install(processor, value, options) {
    const sliceMs = resolveSliceMs(value);
    if (!processor || sliceMs <= 0 || typeof processor.drainRing !== 'function') return null;
    const opts = options || {};
    const slicer = new RingDrainSlicer(processor, sliceMs, opts);
    const batchPackets = Number.isSafeInteger(opts.batchPackets) && opts.batchPackets > 0
      ? opts.batchPackets
      : DEFAULT_BATCH_PACKETS;
    if (processor._zeroAllocDrainOpts) processor._zeroAllocDrainOpts.maxPackets = batchPackets;
    if (processor._drainIntoOpts) processor._drainIntoOpts.maxPackets = batchPackets;
    const inner = processor.drainRing;
    processor.drainRing = function drainRingSliced(drainOpts) {
      return slicer.run(inner, drainOpts);
    };
    processor._drainSlicer = slicer;
    return slicer;
  }

  const api = {
    RingDrainSlicer,
    install,
    resolveSliceMs,
    resolveTimerYieldEvery,
    needsRingOrder,
    settleBeforeMessage,
    createMacrotaskScheduler,
    DEFAULT_SLICE_MS,
    DEFAULT_BATCH_PACKETS,
    DEFAULT_TIMER_YIELD_EVERY,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6RingDrainSlicer = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
