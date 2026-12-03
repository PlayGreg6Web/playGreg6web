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
  const DEFAULT_SLICE_MS = 6;
  const MAX_SLICE_MS = 100;
  // Ring packets per batch while slicing: the deadline is checked between batches.
  const DEFAULT_BATCH_PACKETS = 64;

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

  /** One-macrotask yield: MessageChannel (unclamped), setTimeout(0) where there is none. */
  function createMacrotaskScheduler() {
    if (typeof MessageChannel === 'function') {
      const channel = new MessageChannel();
      const queue = [];
      channel.port1.onmessage = () => {
        const fn = queue.shift();
        if (fn) fn();
      };
      // Node: a pending yield must not hold the process open on its own.
      if (typeof channel.port1.unref === 'function') channel.port1.unref();
      return (fn) => {
        queue.push(fn);
        channel.port2.postMessage(0);
      };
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
      this._schedule =
        typeof options.schedule === 'function' ? options.schedule : createMacrotaskScheduler();
      this.deadlineMs = 0;
      this.unbounded = false;
      this.lastBytesDrained = 0;
      this.pending = false;
      this.stats = { drains: 0, cutDrains: 0, yields: 0, orderFlushes: 0 };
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

    /**
     * After a drain: when it made progress but left bytes in the ring, yields one macrotask and
     * then calls `continueDrain` (the handler's own drain-ring path). Returns true when scheduled.
     */
    afterDrain(result, continueDrain) {
      const processor = this.processor;
      if (this.pending || processor._destroyed || !result || !(result.bytesDrained > 0)) return false;
      const ring = processor.ring;
      const avail = ring && typeof ring.availableBytes === 'function' ? ring.availableBytes() : 0;
      if (!(avail > 0)) return false;
      this.pending = true;
      this.stats.cutDrains += 1;
      this._schedule(() => {
        this.pending = false;
        this.stats.yields += 1;
        if (!processor._destroyed) continueDrain();
      });
      return true;
    }

    /** Before a message that must follow the ring bytes: drains a pending remainder unsliced. */
    settleBefore(payload, continueDrain) {
      if (!this.pending || !needsRingOrder(payload)) return;
      this.stats.orderFlushes += 1;
      const ring = this.processor.ring;
      this.unbounded = true;
      try {
        // Small batches can hit the drain's batch cap before the ring is empty: repeat while it moves.
        do {
          this.lastBytesDrained = 0;
          continueDrain();
        } while (
          this.lastBytesDrained > 0 &&
          !this.processor._destroyed &&
          ring && typeof ring.availableBytes === 'function' && ring.availableBytes() > 0
        );
      } finally {
        this.unbounded = false;
      }
    }

    summary() {
      return { sliceMs: this.sliceMs, ...this.stats };
    }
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
    needsRingOrder,
    createMacrotaskScheduler,
    DEFAULT_SLICE_MS,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6RingDrainSlicer = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
