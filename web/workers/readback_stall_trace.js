'use strict';

// Opt-in read-back / ring-drain stall trace for the browser executor (#2419). Off by default:
// `?rbTrace=1`, worker option `rbTrace`.
//
// From world load (~330 s) the title issues GPU read-backs at tens per second, and the runtime holds
// every queue signal behind an outstanding read-back (runtime/gpu/d3d12_readback.h) until the worker
// has copied, submitted, mapped and delivered it. This trace times those legs in the worker and
// splits the worker's idle time between ring drains by what was outstanding when it went idle:
//   decode -> submit   ReadbackBuffer/Texture packet decoded until its copy was submitted
//   submit -> deliver  queue.submit until mapAsync resolved and the bytes were in guest memory
//   gap.backlog        idle although the previous drain left bytes in the ring
//   gap.maps           idle while blocking read-back maps were in flight (waiting on the GPU
//                      process; ignores non-blocking speculative maps when tracked); when the last
//                      blocking map lands mid-gap, the rest of the gap is re-classified
//   gap.compiles       idle while async pipeline compiles were queued or running
//   gap.none           idle with nothing outstanding (waiting on the producer)
// `installIfEnabled` wraps the processor's own drainRing / _handleReadback / _startRecordedReadbacks
// instance methods (no hot-path edits); the delivery hook is `noteDelivered` in the read-back finish.
// A summary per window goes to the console as one `[rb_trace] {...}` line.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6ReadbackStallTrace) and Node CommonJS.
(function initPlayGta6ReadbackStallTrace(root) {
  const SEQ_RING = 4096;
  const SEQ_MASK = SEQ_RING - 1;
  // Seq ranges of evicted (never submitted) read-backs the delivery FIFO steps over.
  const SKIP_RING = 64;
  // Upper bounds (ms) of the latency histogram buckets; the last bucket is open-ended.
  const BUCKET_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
  const DEFAULT_SUMMARY_EVERY_MS = 10000;
  const GAP_BACKLOG = 0;
  const GAP_MAPS = 1;
  const GAP_COMPILES = 2;
  const GAP_NONE = 3;

  function isEnabled(value) {
    return value === true || value === 1 || value === '1' || value === 'true';
  }

  function defaultNow() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  class LatencyHistogram {
    constructor() {
      this.counts = new Uint32Array(BUCKET_MS.length + 1);
      this.n = 0;
      this.sum = 0;
      this.max = 0;
    }

    add(ms) {
      const v = ms > 0 ? ms : 0;
      let i = 0;
      while (i < BUCKET_MS.length && v > BUCKET_MS[i]) i += 1;
      this.counts[i] += 1;
      this.n += 1;
      this.sum += v;
      if (v > this.max) this.max = v;
    }

    /** Upper bound of the bucket holding quantile q (the max for the open bucket). */
    quantile(q) {
      if (this.n === 0) return 0;
      const target = Math.ceil(q * this.n);
      let seen = 0;
      for (let i = 0; i < this.counts.length; i += 1) {
        seen += this.counts[i];
        if (seen >= target) return i < BUCKET_MS.length ? Math.min(BUCKET_MS[i], this.max) : this.max;
      }
      return this.max;
    }

    summary() {
      return {
        n: this.n,
        avg: this.n ? round1(this.sum / this.n) : 0,
        p50: round1(this.quantile(0.5)),
        p90: round1(this.quantile(0.9)),
        max: round1(this.max),
      };
    }

    reset() {
      this.counts.fill(0);
      this.n = 0;
      this.sum = 0;
      this.max = 0;
    }
  }

  function round1(v) {
    return Math.round(v * 10) / 10;
  }

  class ReadbackStallTrace {
    constructor(options = {}) {
      this._now = typeof options.now === 'function' ? options.now : defaultNow;
      this._log = typeof options.log === 'function' ? options.log : null;
      this._summaryEveryMs =
        typeof options.summaryEveryMs === 'number' && options.summaryEveryMs >= 0
          ? options.summaryEveryMs
          : DEFAULT_SUMMARY_EVERY_MS;
      this._decodeAt = new Float64Array(SEQ_RING);
      this._submitAt = new Float64Array(SEQ_RING);
      this.decodeSeq = 0;
      this.blockingDecoded = 0;
      this.nonBlockingDecoded = 0;
      this.submitSeq = 0;
      this.deliverSeq = 0;
      this._skipFrom = new Float64Array(SKIP_RING);
      this._skipTo = new Float64Array(SKIP_RING);
      this._skipHead = 0;
      this._skipTail = 0;
      this.decodeToSubmit = new LatencyHistogram();
      this.submitToDeliver = new LatencyHistogram();
      this.gapMs = new Float64Array(4);
      this.gapCount = new Uint32Array(4);
      this.busyMs = 0;
      this._bgIssuedBase = 0;
      this._bgSkippedBase = 0;
      this.drains = 0;
      this.drainBytes = 0;
      this.ringUsedMax = 0;
      this.ringUsedSum = 0;
      this.mapsInFlightMax = 0;
      this.blockingMapsInFlightMax = 0;
      this.compileQueueMax = 0;
      this.unsubmitted = 0;
      this._lastDrainEnd = -1;
      this._idleClass = GAP_NONE;
      this._inDrain = false;
      this._processor = null;
      this._windowStart = -1;
      this._windowFrames = 0;
      this.summaries = 0;
    }

    /** A ReadbackBuffer/ReadbackTexture packet was decoded (stream order). */
    noteDecode(nonBlocking = false) {
      this._decodeAt[this.decodeSeq & SEQ_MASK] = this._now();
      this.decodeSeq += 1;
      if (nonBlocking === true) this.nonBlockingDecoded += 1;
      else this.blockingDecoded += 1;
    }

    /** `count` recorded read-backs reached `_startRecordedReadbacks` (submitted or failed). */
    noteSubmit(count, submitted) {
      const t = this._now();
      // Evicted (never submitted) read-backs would desync the FIFO: skip to the newest `count`.
      if (this.decodeSeq - this.submitSeq > count) {
        if (this._skipTail - this._skipHead >= SKIP_RING) this._skipHead += 1;
        this._skipFrom[this._skipTail % SKIP_RING] = this.submitSeq;
        this._skipTo[this._skipTail % SKIP_RING] = this.decodeSeq - count;
        this._skipTail += 1;
        this.submitSeq = this.decodeSeq - count;
      }
      for (let i = 0; i < count; i += 1) {
        const seq = this.submitSeq;
        if (seq < this.decodeSeq) this.decodeToSubmit.add(t - this._decodeAt[seq & SEQ_MASK]);
        this._submitAt[seq & SEQ_MASK] = t;
        this.submitSeq = seq + 1;
      }
      if (!submitted) this.unsubmitted += count;
    }

    /** One read-back finished (bytes delivered or failed) in its mapAsync callback. */
    noteDelivered() {
      while (this._skipHead < this._skipTail && this._skipFrom[this._skipHead % SKIP_RING] <= this.deliverSeq) {
        const to = this._skipTo[this._skipHead % SKIP_RING];
        if (to > this.deliverSeq) this.deliverSeq = to;
        this._skipHead += 1;
      }
      if (this.submitSeq - this.deliverSeq > SEQ_RING) this.deliverSeq = this.submitSeq - SEQ_RING;
      if (this.deliverSeq >= this.submitSeq) return;
      const t = this._now();
      this.submitToDeliver.add(t - this._submitAt[this.deliverSeq & SEQ_MASK]);
      this.deliverSeq += 1;
      this._splitMapsGap(t);
    }

    // The last in-flight blocking map landed while the worker was idle in a `maps` gap: book the
    // time so far as maps and re-classify the rest (otherwise a producer stall reads as map wait).
    _splitMapsGap(t) {
      const processor = this._processor;
      if (this._inDrain || this._idleClass !== GAP_MAPS || this._lastDrainEnd < 0 || !processor) return;
      if (activeBlockingMaps(processor) > 0) return;
      if (t > this._lastDrainEnd) this.gapMs[GAP_MAPS] += t - this._lastDrainEnd;
      this.gapCount[GAP_MAPS] += 1;
      this._lastDrainEnd = t;
      this._idleClass = classifyIdle(processor, 0);
    }

    drainStart(processor) {
      const t = this._now();
      this._inDrain = true;
      if (this._windowStart < 0) {
        this._windowStart = t;
        this._windowFrames = processor ? processor.frameCount || 0 : 0;
      }
      if (this._lastDrainEnd >= 0 && t > this._lastDrainEnd) {
        this.gapMs[this._idleClass] += t - this._lastDrainEnd;
        this.gapCount[this._idleClass] += 1;
      }
      const used = ringUsed(processor);
      this.ringUsedSum += used;
      if (used > this.ringUsedMax) this.ringUsedMax = used;
      return t;
    }

    drainEnd(processor, startMs, bytesDrained) {
      const t = this._now();
      this._inDrain = false;
      this._processor = processor || null;
      this.busyMs += t - startMs;
      this.drains += 1;
      this.drainBytes += bytesDrained > 0 ? bytesDrained : 0;
      const maps = processor && processor._inFlightReadbackMaps > 0 ? processor._inFlightReadbackMaps : 0;
      const blockingMaps =
        processor && processor._inFlightBlockingReadbackMaps > 0 ? processor._inFlightBlockingReadbackMaps : 0;
      const compiles = compileBacklog(processor);
      if (maps > this.mapsInFlightMax) this.mapsInFlightMax = maps;
      if (blockingMaps > this.blockingMapsInFlightMax) this.blockingMapsInFlightMax = blockingMaps;
      if (compiles > this.compileQueueMax) this.compileQueueMax = compiles;
      this._idleClass = classifyIdle(processor, activeBlockingMaps(processor));
      this._lastDrainEnd = t;
      if (this._summaryEveryMs > 0 && t - this._windowStart >= this._summaryEveryMs) {
        this._emit(this.takeSummary(processor, t));
      }
    }

    takeSummary(processor, nowMs) {
      const t = typeof nowMs === 'number' ? nowMs : this._now();
      const frames = processor ? processor.frameCount || 0 : 0;
      const stats = processor && processor.readbackStats ? processor.readbackStats : null;
      const out = {
        t: round1(t / 1000),
        windowMs: Math.round(this._windowStart >= 0 ? t - this._windowStart : 0),
        presents: frames - this._windowFrames,
        drains: this.drains,
        busyMs: Math.round(this.busyMs),
        gapMs: {
          backlog: Math.round(this.gapMs[GAP_BACKLOG]),
          maps: Math.round(this.gapMs[GAP_MAPS]),
          compiles: Math.round(this.gapMs[GAP_COMPILES]),
          none: Math.round(this.gapMs[GAP_NONE]),
        },
        drainedKB: Math.round(this.drainBytes / 1024),
        ringUsedKB: {
          avg: this.drains ? Math.round(this.ringUsedSum / this.drains / 1024) : 0,
          max: Math.round(this.ringUsedMax / 1024),
        },
        readbacks: {
          decoded: this.decodeSeq,
          blockingDecoded: this.blockingDecoded,
          nonBlockingDecoded: this.nonBlockingDecoded,
          submitted: this.submitSeq,
          delivered: this.deliverSeq,
          unsubmitted: this.unsubmitted,
          failedTotal: stats ? stats.failed || 0 : 0,
          decodeToSubmitMs: this.decodeToSubmit.summary(),
          submitToDeliverMs: this.submitToDeliver.summary(),
          mapsInFlightMax: this.mapsInFlightMax,
          blockingMapsInFlightMax: this.blockingMapsInFlightMax,
        },
        compileBacklogMax: this.compileQueueMax,
      };
      // Cumulative time-sliced drain counters (ring_drain_slicer.js) when slicing is on.
      if (processor && processor._drainSlicer) out.drainSlice = processor._drainSlicer.summary();
      // Cumulative direct ring wake-ups (ring_drain_waker.js).
      if (processor && processor._ringDrainWaker) out.ringWaker = { ...processor._ringDrainWaker.stats };
      // Pass setBindGroup calls issued / skipped by pass_bind_group_dedup.js in this window.
      const bgDedup = typeof globalThis !== 'undefined' ? globalThis.PlayGta6PassBindGroupDedup : null;
      if (bgDedup && bgDedup.stats) {
        out.setBindGroup = {
          issued: bgDedup.stats.issued - this._bgIssuedBase,
          skipped: bgDedup.stats.skipped - this._bgSkippedBase,
        };
        this._bgIssuedBase = bgDedup.stats.issued;
        this._bgSkippedBase = bgDedup.stats.skipped;
      }
      if (processor && processor._replayBgPending) out.replayBgStaged = processor._replayBgPending.size;
      this.decodeToSubmit.reset();
      this.submitToDeliver.reset();
      this.gapMs.fill(0);
      this.gapCount.fill(0);
      this.busyMs = 0;
      this.drains = 0;
      this.drainBytes = 0;
      this.ringUsedMax = 0;
      this.ringUsedSum = 0;
      this.mapsInFlightMax = 0;
      this.blockingMapsInFlightMax = 0;
      this.compileQueueMax = 0;
      this._windowStart = t;
      this._windowFrames = frames;
      this.summaries += 1;
      return out;
    }

    _emit(obj) {
      const line = `[rb_trace] ${JSON.stringify(obj)}`;
      try {
        if (this._log) this._log(line);
        else if (typeof console !== 'undefined') console.warn(line);
      } catch (_) {
        // Diagnostics never throw into the packet loop.
      }
    }
  }

  function ringUsed(processor) {
    const ring = processor && processor.ring;
    if (!ring || typeof ring.availableBytes !== 'function') return 0;
    try {
      return ring.availableBytes() || 0;
    } catch (_) {
      return 0;
    }
  }

  function activeBlockingMaps(processor) {
    if (!processor) return 0;
    if (typeof processor._inFlightBlockingReadbackMaps === 'number') {
      return processor._inFlightBlockingReadbackMaps > 0 ? processor._inFlightBlockingReadbackMaps : 0;
    }
    return processor._inFlightReadbackMaps > 0 ? processor._inFlightReadbackMaps : 0;
  }

  function classifyIdle(processor, maps) {
    if (ringUsed(processor) > 0) return GAP_BACKLOG;
    const blockingMaps = typeof maps === 'number' ? maps : activeBlockingMaps(processor);
    if (blockingMaps > 0) return GAP_MAPS;
    return compileBacklog(processor) > 0 ? GAP_COMPILES : GAP_NONE;
  }

  function compileBacklog(processor) {
    const cache = processor && processor.asyncPipelineCache;
    if (!cache) return 0;
    const queued = cache._queue && typeof cache._queue.length === 'number' ? cache._queue.length : 0;
    const inFlight = typeof cache._inFlight === 'number' ? cache._inFlight : 0;
    return queued + inFlight;
  }

  /**
   * Worker init: installs the trace as `processor._rbTrace` when the `rbTrace` option is on and wraps
   * the processor's drainRing / _handleReadback / _startRecordedReadbacks on the instance.
   */
  function installIfEnabled(processor, value, options) {
    if (!processor || !isEnabled(value)) return null;
    const trace = new ReadbackStallTrace(options || {});
    processor._rbTrace = trace;
    const drainRing = processor.drainRing;
    if (typeof drainRing === 'function') {
      processor.drainRing = function drainRingTraced(opts) {
        const t0 = trace.drainStart(processor);
        const res = drainRing.call(processor, opts);
        trace.drainEnd(processor, t0, res && typeof res.bytesDrained === 'number' ? res.bytesDrained : 0);
        return res;
      };
    }
    const handleReadback = processor._handleReadback;
    if (typeof handleReadback === 'function') {
      processor._handleReadback = function handleReadbackTraced(opcode, view, payloadOffset, payloadBytes, nonBlocking) {
        trace.noteDecode(nonBlocking === true);
        return handleReadback.call(processor, opcode, view, payloadOffset, payloadBytes, nonBlocking);
      };
    }
    const startRecorded = processor._startRecordedReadbacks;
    if (typeof startRecorded === 'function') {
      processor._startRecordedReadbacks = function startRecordedReadbacksTraced(submitted) {
        const list = processor._recordedReadbacks;
        const count = Array.isArray(list) ? list.length : 0;
        if (count > 0) trace.noteSubmit(count, submitted);
        return startRecorded.call(processor, submitted);
      };
    }
    return trace;
  }

  const api = { ReadbackStallTrace, LatencyHistogram, installIfEnabled, isEnabled };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6ReadbackStallTrace = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
