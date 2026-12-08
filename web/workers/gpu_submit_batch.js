'use strict';

// Batching of mid-frame submit chunks (#2419). On by default at 8 command buffers per queue.submit
// (every boot study ran `?submitBatch=8`); `?submitBatch=K` (K = 2..64) overrides it, `?submitBatch=0`
// (worker option `submitBatch: 0`) submits every chunk on its own, `run_browser_boot.py --submit-batch K`.
//
// The pass dispatcher cuts a frame into chunks at pass boundaries (`?submitCap=8`: 8 dispatches /
// 4 passes / 64 draws each) and submits every chunk on its own, ~2,000 queue.submit calls per present
// in game. With this on, a chunk's command buffer is held and submitted together with the next K - 1
// chunks in one queue.submit([...]). Queue order is unchanged: the held buffers go out ahead of
// anything else that reaches the queue.
// - queue.submit from any other path: the held buffers are prepended to that submit.
// - queue.writeBuffer / writeTexture / copyExternalImageToTexture / onSubmittedWorkDone: the held
//   buffers are submitted first, so a write never lands before work recorded ahead of it and a
//   work-done fence (staging remaps, deferred destroys) covers them.
// - the dispatcher's own uniform-ring flush at a chunk cut writes only ranges the next chunk reads
//   (fresh ring offsets of this frame), so it may run ahead of the held buffers (`writeAhead`).
// - deferred GPU destroys drain only after the held buffers are submitted, and every _flushPresent
//   (Present, read-back flush, submit split) ends with nothing held, so mapAsync of a read-back
//   always follows the submit that wrote it.
// Note: Dawn's D3D12 backend records all buffers of one submit into one ExecuteCommandLists, so on
// the GPU a batch of K chunks is one list of up to K x submitCap dispatches. Off with gpuBreadcrumbs
// (it needs one submit per chunk).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuSubmitBatch) and Node CommonJS.
(function initPlayGta6GpuSubmitBatch(root) {
  const MAX_BUFFERS_PER_SUBMIT = 64;
  const DEFAULT_SUBMIT_BATCH = 8;
  const WINDOW_MS = 10000;
  const CUT_REASONS = ['full', 'submit', 'write', 'workDone', 'destroy', 'end'];

  /** `submitBatch` option / query value -> command buffers per submit (2..64), or 0 when off. */
  function resolveSubmitBatch(value) {
    const n = typeof value === 'string' && /^\d{1,3}$/.test(value) ? Number(value) : value;
    if (typeof n !== 'number' || !Number.isInteger(n) || n < 2) return 0;
    return Math.min(n, MAX_BUFFERS_PER_SUBMIT);
  }

  function nowMs() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  class SubmitBatcher {
    constructor(queue, maxBuffers, opts = {}) {
      this.queue = queue;
      this.maxBuffers = maxBuffers;
      this.pending = [];
      this.ahead = false;
      this._submit = queue.submit.bind(queue);
      this._log = typeof opts.log === 'function' ? opts.log : null;
      this._now = typeof opts.now === 'function' ? opts.now : nowMs;
      this._getFrame = typeof opts.getFrame === 'function' ? opts.getFrame : () => 0;
      this._processor = opts.processor && typeof opts.processor === 'object' ? opts.processor : null;
      this._windowStart = -1;
      this._windowFrame = 0;
      this.stats = this._zeroStats();
      this.totals = this._zeroStats();
    }

    _zeroStats() {
      const cuts = {};
      for (const r of CUT_REASONS) cuts[r] = 0;
      return { chunks: 0, submits: 0, cuts };
    }

    /** Wraps the queue entry points that must see the held buffers first. */
    wrapQueue() {
      const q = this.queue;
      q.submit = (buffers) => {
        if (this.pending.length === 0) {
          this._submit(buffers);
          return;
        }
        const merged = this._take('submit');
        for (let i = 0; i < buffers.length; i += 1) merged.push(buffers[i]);
        this._submit(merged);
      };
      const cutBefore = (name, reason) => {
        if (typeof q[name] !== 'function') return;
        const orig = q[name].bind(q);
        q[name] = (...args) => {
          if (this.pending.length > 0 && !(this.ahead && reason === 'write')) this.flush(reason);
          return orig(...args);
        };
      };
      cutBefore('writeBuffer', 'write');
      cutBefore('writeTexture', 'write');
      cutBefore('copyExternalImageToTexture', 'write');
      cutBefore('onSubmittedWorkDone', 'workDone');
    }

    /** Returns true when the attached processor has any pending blocking recorded readback. */
    hasBlockingRecordedReadbacks() {
      const processor = this._processor;
      if (!processor) return false;
      const rbBatcher = processor._readbackSlabBatcher;
      if (rbBatcher && typeof rbBatcher.hasBlockingPending === 'function' && rbBatcher.hasBlockingPending()) {
        return true;
      }
      const list = processor._recordedReadbacks;
      if (!Array.isArray(list) || list.length === 0) return false;
      for (let i = 0, len = list.length; i < len; i += 1) {
        const entry = list[i];
        if (entry && !(entry.req && entry.req.nonBlocking === true)) return true;
      }
      return false;
    }

    /** Holds one finished chunk; submits immediately on blocking readback or once full. */
    defer(cb, hasBlockingReadback = false) {
      this.pending.push(cb);
      this.stats.chunks += 1;
      this.totals.chunks += 1;
      if (hasBlockingReadback === true) {
        this.flush('readback');
        return true;
      }
      if (this.pending.length >= this.maxBuffers) {
        this.flush('full');
        return true;
      }
      return false;
    }

    /** Runs `fn` with queue writes allowed ahead of the held buffers. */
    writeAhead(fn) {
      const prev = this.ahead;
      this.ahead = true;
      try {
        return fn();
      } finally {
        this.ahead = prev;
      }
    }

    /** Submits the held buffers (if any) in one queue.submit. */
    flush(reason) {
      if (this.pending.length === 0) return false;
      this._submit(this._take(reason));
      this._startPendingReadbacks(reason);
      return true;
    }

    /**
     * Immediately start mapAsync for readbacks whose copy command buffers were just submitted,
     * skipping only if an unsubmitted open encoder currently owns a recorded readback.
     */
    _startPendingReadbacks(reason) {
      const processor = this._processor;
      if (
        !processor ||
        !Array.isArray(processor._recordedReadbacks) ||
        processor._recordedReadbacks.length === 0 ||
        typeof processor._startRecordedReadbacks !== 'function'
      ) {
        return;
      }
      if (reason !== 'full' && reason !== 'readback' && reason !== 'end' && reason !== 'destroy') {
        const ps = processor._presentState;
        const openEnc = ps && ps.encoder && ps.encoder !== ps.lastFinishedEncoder ? ps.encoder : null;
        if (openEnc) {
          const list = processor._recordedReadbacks;
          for (let i = 0; i < list.length; i += 1) {
            if (list[i] && list[i].encoder === openEnc) return;
          }
        }
      }
      processor._startRecordedReadbacks(true);
    }

    _take(reason) {
      const list = this.pending;
      this.pending = [];
      this.stats.submits += 1;
      this.totals.submits += 1;
      this.stats.cuts[reason] = (this.stats.cuts[reason] || 0) + 1;
      this.totals.cuts[reason] = (this.totals.cuts[reason] || 0) + 1;
      this._maybeEmit();
      return list;
    }

    /** One `[submit_batch]` line per 10 s window: chunks held and the submits they went out in. */
    _maybeEmit() {
      if (!this._log) return;
      const t = this._now();
      if (this._windowStart < 0) {
        this._windowStart = t;
        this._windowFrame = this._getFrame();
        return;
      }
      if (t - this._windowStart < WINDOW_MS) return;
      const frame = this._getFrame();
      const presents = Math.max(0, frame - this._windowFrame);
      const s = this.stats;
      const per = (n) => (presents > 0 ? Math.round(n / presents) : n);
      try {
        this._log(`[submit_batch] ${JSON.stringify({
          windowMs: Math.round(t - this._windowStart),
          presents,
          batch: this.maxBuffers,
          chunksPerPresent: per(s.chunks),
          submitsPerPresent: per(s.submits),
          cuts: s.cuts,
        })}`);
      } catch (_) {
        // Diagnostics never throw into the packet loop.
      }
      this.stats = this._zeroStats();
      this._windowStart = t;
      this._windowFrame = frame;
    }
  }

  /** Wraps the processor hooks that must not see held buffers. */
  function wrapProcessor(processor, batcher) {
    const flushPresent = processor._flushPresent;
    if (typeof flushPresent === 'function') {
      processor._flushPresent = function batchedFlushPresent(...args) {
        try {
          return flushPresent.apply(this, args);
        } finally {
          try {
            batcher.flush('end');
          } catch (err) {
            if (typeof processor._notePresentSubmitFailure === 'function') processor._notePresentSubmitFailure(err);
          }
        }
      };
    }
    const drain = processor._drainDeferredGpuDestroys;
    if (typeof drain === 'function') {
      processor._drainDeferredGpuDestroys = function batchedDrainDeferredGpuDestroys(...args) {
        batcher.flush('destroy');
        return drain.apply(this, args);
      };
    }
  }

  /** Installs the batcher on `processor` (processor._submitBatcher); unset = DEFAULT_SUBMIT_BATCH, 0 = off; returns it, or null when off. */
  function installIfEnabled(device, processor, value, opts = {}) {
    const maxBuffers = resolveSubmitBatch(value === undefined || value === null ? DEFAULT_SUBMIT_BATCH : value);
    if (maxBuffers <= 0 || !processor || typeof processor !== 'object' || processor._gpuBreadcrumbs) return null;
    const queue = device && device.queue;
    if (!queue || typeof queue.submit !== 'function' || processor._submitBatcher) return null;
    const batcher = new SubmitBatcher(queue, maxBuffers, {
      log: opts.log || (typeof console !== 'undefined' ? (line) => console.warn(line) : null),
      now: opts.now,
      getFrame: () => (typeof processor.frameCount === 'number' ? processor.frameCount : 0),
      processor,
    });
    batcher.wrapQueue();
    wrapProcessor(processor, batcher);
    processor._submitBatcher = batcher;
    return batcher;
  }

  const api = { DEFAULT_SUBMIT_BATCH, resolveSubmitBatch, SubmitBatcher, installIfEnabled };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuSubmitBatch = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
