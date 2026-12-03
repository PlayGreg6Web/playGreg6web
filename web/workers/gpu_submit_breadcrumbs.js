'use strict';

// Opt-in GPU submit breadcrumbs for the browser executor (#2419). Off by default: `?gpuBreadcrumbs=1`
// (or `=N`, N = 2..64 compute dispatches per submit), worker option `gpuBreadcrumbs`.
//
// When on, the pass dispatcher submits small chunks (N dispatches / 4 passes / 64 draws per
// queue.submit) and notes every dispatch (pipeline id, workgroups or indirect buffer, bound groups
// and their dummy / zero-pad flags) and draw (pipeline id) into the open chunk. Every submit gets a
// sequence number and a queue.onSubmittedWorkDone() completion time. On device.lost the ring is
// logged as one `[gpu_breadcrumbs]` JSON line: the first submits without a completion time (or whose
// completion arrived with the loss) hold the hanging job, named by its shader hashes.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuSubmitBreadcrumbs) and Node CommonJS.
(function initPlayGta6GpuSubmitBreadcrumbs(root) {
  const DEFAULT_DISPATCHES_PER_SUBMIT = 8;
  const MAX_DISPATCHES_PER_SUBMIT = 64;
  const PASSES_PER_SUBMIT = 4;
  const DRAWS_PER_SUBMIT = 64;
  const DEFAULT_RING_SIZE = 256;
  // Unfinished submits stay past DEFAULT_RING_SIZE (a hang leaves thousands queued behind it), up to this.
  const MAX_PENDING_RECORDS = 16384;
  const MAX_DISPATCH_NOTES = 64;
  const MAX_DRAW_PIPELINES = 16;
  // Submits completed this close to the loss are reported as "doneAtLoss": a lost device may resolve
  // every pending onSubmittedWorkDone() at once.
  const DONE_AT_LOSS_MS = 50;
  const DUMP_INFLIGHT = 8;
  const DUMP_DONE = 4;

  /** `gpuBreadcrumbs` option / query value -> dispatches per submit, or 0 when off (1/true = default). */
  function resolveDispatchesPerSubmit(value) {
    if (value === true || value === 'true') return DEFAULT_DISPATCHES_PER_SUBMIT;
    const n = typeof value === 'string' && /^\d+$/.test(value) ? Number(value) : value;
    if (typeof n !== 'number' || !Number.isInteger(n) || n <= 0) return 0;
    return n === 1 ? DEFAULT_DISPATCHES_PER_SUBMIT : Math.min(n, MAX_DISPATCHES_PER_SUBMIT);
  }

  function hex(v) {
    return typeof v === 'string' && v.length > 0 ? v : null;
  }

  class GpuSubmitBreadcrumbs {
    constructor(options = {}) {
      this.dispatchesPerSubmit =
        resolveDispatchesPerSubmit(options.dispatchesPerSubmit) || DEFAULT_DISPATCHES_PER_SUBMIT;
      this.ringSize = Number.isInteger(options.ringSize) && options.ringSize > 0 ? options.ringSize : DEFAULT_RING_SIZE;
      this._now =
        typeof options.now === 'function'
          ? options.now
          : () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
      this._log = typeof options.log === 'function' ? options.log : null;
      this._ring = [];
      this._seq = 0;
      this._lastDoneSeq = 0;
      this._lastDoneAt = -1;
      this._evictedNotDone = 0;
      this._evictedDone = [];  // the last DUMP_DONE records evicted done (their completion times)
      this._claim = null;
      this._dispatches = [];
      this._dispatchCount = 0;
      this._draws = new Map();
      this._drawCount = 0;
      this._dumped = null;
      this._device = null;
    }

    /** Sets the pass dispatcher's submit-chunk limits so a hang narrows to a few dispatches. */
    configureProcessor(processor) {
      if (!processor || typeof processor !== 'object') return;
      processor._submitChunkMaxDispatches = this.dispatchesPerSubmit;
      processor._maxDispatchesPerComputePass = this.dispatchesPerSubmit;
      processor._submitChunkMaxPasses = PASSES_PER_SUBMIT;
      processor._submitChunkMaxDraws = DRAWS_PER_SUBMIT;
      processor._gpuBreadcrumbs = this;
    }

    /** Wraps device.queue.submit (every submit gets a record) and logs the dump on device.lost. */
    install(device, processor = null) {
      if (!device || !device.queue || typeof device.queue.submit !== 'function' || this._device === device) {
        return false;
      }
      this._device = device;
      const queue = device.queue;
      const submit = queue.submit.bind(queue);
      queue.submit = (buffers) => {
        const result = submit(buffers);
        this._onSubmit(queue);
        return result;
      };
      if (device.lost && typeof device.lost.then === 'function') {
        device.lost.then(
          (info) => this._onLost(processor, info),
          () => {}
        );
      }
      if (processor) this.configureProcessor(processor);
      return true;
    }

    /** The next submit carries the dispatches and draws noted since the last pass submit. */
    markPassSubmit(tag) {
      this._claim = typeof tag === 'string' ? tag : 'pass';
    }

    noteDispatch(processor, pipelineId, cmd) {
      this._dispatchCount += 1;
      if (this._dispatches.length >= MAX_DISPATCH_NOTES) return;
      const note = { p: pipelineId };
      if (cmd && cmd.type === 'dispatchIndirect') {
        note.ind = [cmd.bufferId, cmd.offset];
      } else if (cmd) {
        note.wg = [cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ];
      }
      const groups = processor && processor._boundBindGroups;
      const tracker = processor && processor._diagnosticsTracker;
      if (groups && typeof groups.get === 'function') {
        const bg = [];
        for (let g = 0; g < 4; g += 1) {
          const e = groups.get(g);
          const id = e && Number.isInteger(e.bindGroupId) ? e.bindGroupId : 0;
          // flags: 1 = dummy binding (an unresolved resource), 2 = zero-pad CBV
          const flags = id > 0 && tracker && typeof tracker.getBindGroupFlags === 'function' ? tracker.getBindGroupFlags(id) : 0;
          bg.push(flags !== 0 ? [id, flags] : id);
        }
        note.bg = bg;
      }
      this._dispatches.push(note);
    }

    noteDraw(pipelineId) {
      this._drawCount += 1;
      const n = this._draws.get(pipelineId);
      if (n !== undefined) {
        this._draws.set(pipelineId, n + 1);
      } else if (this._draws.size < MAX_DRAW_PIPELINES) {
        this._draws.set(pipelineId, 1);
      }
    }

    _onSubmit(queue) {
      this._seq += 1;
      const rec = { seq: this._seq, tag: this._claim || 'other', t: this._now(), done: -1 };
      if (this._claim !== null) {
        rec.nDisp = this._dispatchCount;
        rec.disp = this._dispatches;
        rec.nDraw = this._drawCount;
        rec.draws = this._draws.size > 0 ? Array.from(this._draws) : [];
        this._dispatches = [];
        this._dispatchCount = 0;
        this._draws = new Map();
        this._drawCount = 0;
        this._claim = null;
      }
      this._ring.push(rec);
      // Completions arrive in order: once the oldest record is unfinished, keep it (it may be the hang).
      while (this._ring.length > this.ringSize && (this._ring[0].done >= 0 || this._ring.length > MAX_PENDING_RECORDS)) {
        const old = this._ring.shift();
        if (old.done < 0) {
          this._evictedNotDone += 1;
        } else {
          this._evictedDone.push(old);
          if (this._evictedDone.length > DUMP_DONE) this._evictedDone.shift();
        }
      }
      if (typeof queue.onSubmittedWorkDone === 'function') {
        try {
          queue.onSubmittedWorkDone().then(
            () => {
              rec.done = this._now();
              if (rec.seq > this._lastDoneSeq) {
                this._lastDoneSeq = rec.seq;
                this._lastDoneAt = rec.done;
              }
            },
            () => {}
          );
        } catch (_) {
          // A lost device may throw here; the record stays without a completion time.
        }
      }
    }

    /** Ring summary: the oldest submits not done before the loss, plus the last done ones. */
    dump(processor = null, info = null) {
      const lossAt = this._now();
      const tracker = processor && processor._diagnosticsTracker;
      const name = (pid) => {
        if (!tracker) return null;
        const c = tracker._computePipelines && tracker._computePipelines.get(pid);
        if (c) return { cs: hex(c.csHash) };
        const r = tracker._renderPipelines && tracker._renderPipelines.get(pid);
        if (r) return { vs: hex(r.vsHash), fs: hex(r.fsHash) };
        return null;
      };
      const pipelines = {};
      const describe = (rec) => {
        const out = Object.assign({}, rec);
        if (rec.done >= 0) out.done = Math.round(rec.done);
        out.t = Math.round(rec.t);
        for (const d of rec.disp || []) {
          if (!(d.p in pipelines)) pipelines[d.p] = name(d.p);
        }
        for (const [pid] of rec.draws || []) {
          if (!(pid in pipelines)) pipelines[pid] = name(pid);
        }
        return out;
      };
      const notDone = (rec) => rec.done < 0 || lossAt - rec.done < DONE_AT_LOSS_MS;
      const first = this._ring.findIndex(notDone);
      const inflight = first < 0 ? [] : this._ring.slice(first, first + DUMP_INFLIGHT);
      const doneBefore = this._evictedDone.concat(first < 0 ? this._ring : this._ring.slice(0, first)).slice(-DUMP_DONE);
      return {
        lossAt: Math.round(lossAt),
        reason: info && typeof info.message === 'string' ? info.message.slice(0, 200) : null,
        dispatchesPerSubmit: this.dispatchesPerSubmit,
        submits: this._seq,
        lastDoneSeq: this._lastDoneSeq,
        lastDoneAt: Math.round(this._lastDoneAt),
        evictedNotDone: this._evictedNotDone,
        notDone: first < 0 ? 0 : this._ring.length - first,
        inflight: inflight.map(describe),
        doneBefore: doneBefore.map(describe),
        pipelines,
      };
    }

    _onLost(processor, info) {
      if (this._dumped !== null) return;
      this._dumped = this.dump(processor, info);
      const line = `[gpu_breadcrumbs] ${JSON.stringify(this._dumped)}`;
      try {
        if (this._log) this._log(line);
        else if (typeof console !== 'undefined') console.error(line);
      } catch (_) {
        // Logging must never throw out of device.lost.
      }
    }
  }

  const api = {
    DEFAULT_DISPATCHES_PER_SUBMIT,
    resolveDispatchesPerSubmit,
    GpuSubmitBreadcrumbs,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuSubmitBreadcrumbs = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
