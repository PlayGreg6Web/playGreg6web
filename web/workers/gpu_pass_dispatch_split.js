'use strict';

// Per-dispatch GPU timestamps for `?gpuPassTime` (gpu_pass_timestamps.js; #2419). WebGPU core can only
// timestamp pass boundaries, so a compute pass is split at its first indirect dispatch: the dispatches
// before it stay one timed pass, and from there on every dispatch gets its own pass (state re-applied,
// debug groups re-opened) with its own query pair. That is
// lossless: compute passes carry no attachments and the dispatches keep their order.
//
// Armed by the first slow pass (>= the slow-pass threshold) that has an indirect dispatch, so passes before
// that are untouched. The first split passes and every slow one log `[gpu_dispatch_time]` (bounded): per dispatch the pipeline id,
// shader id, grid or indirect args (copied from the indirect buffer right before its pass), bound bind-group
// ids with their dummy / zero-pad flags, and GPU ms. A per-pipeline aggregate (with the shader hash, for
// local reflection lookups; keep it out of public posts) goes into `[gpu_pass_time]`.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuPassDispatchSplit) and Node CommonJS.
(function initPlayGta6GpuPassDispatchSplit(root) {
  const MAX_SPLIT_LOGS = 96;
  const FIRST_SPLIT_LOGS = 8;
  const MAX_AGG_PIPELINES = 64;
  const ARGS_STRIDE = 16;
  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const DEBUG_METHODS = new Set(['pushDebugGroup', 'popDebugGroup', 'insertDebugMarker']);

  function methodNames(pass) {
    const names = new Set();
    for (let o = pass; o && o !== Object.prototype; o = Object.getPrototypeOf(o)) {
      for (const name of Object.getOwnPropertyNames(o)) {
        if (name === 'constructor') continue;
        const d = Object.getOwnPropertyDescriptor(o, name);
        if (d && typeof d.value === 'function') names.add(name);
      }
    }
    return names;
  }

  class DispatchSplitter {
    /** `owner` is the GpuPassTimestamps instance (query slots, pipeline ids, logging). */
    constructor(owner, options = {}) {
      this.owner = owner;
      this.armed = options.armed === true;
      this.splitPasses = 0;
      this.splitLogs = 0;
      this.untimedDispatches = 0;
      this._agg = new Map();  // pipeline id -> { n, ind, sumMs, maxMs, wg }
    }

    /** Arms splitting once a slow pass with an indirect dispatch has been timed. */
    onPassTimed(rec) {
      if (!this.armed && rec.k === 'c' && rec.nInd > 0 && rec.ms >= this.owner.slowPassMs) this.armed = true;
    }

    /**
     * Wraps a timed compute pass: its first indirect dispatch (when armed) turns the rest of it into one
     * pass per dispatch. `begin` is the encoder's unwrapped beginComputePass.
     */
    wrap(encoder, begin, desc, pass, note, encState) {
      if (!pass || !note) return pass;
      const self = this;
      const owner = this.owner;
      const ctx = { cur: pass, grp: null, dispatched: 0, state: new Map(), debug: [], pipelineId: -1 };
      const prev = new Map();
      for (const name of methodNames(pass)) prev.set(name, pass[name]);
      const call = (name, args) => (ctx.grp === null ? prev.get(name).apply(pass, args) : ctx.cur[name](...args));
      for (const name of prev.keys()) {
        pass[name] = function (...args) {
          if (name === 'setPipeline') ctx.pipelineId = owner._pipelineId(args[0]);
          if (name === 'pushDebugGroup') ctx.debug.push(args[0]);
          else if (name === 'popDebugGroup') ctx.debug.pop();
          else if (name.startsWith('set')) {
            const copy = args.map((a) => (ArrayBuffer.isView(a) ? a.slice() : a));
            ctx.state.set(name === 'setPipeline' ? name : `${name}:${args[0]}`, [name, copy]);
          }
          if (name === 'dispatchWorkgroups' || name === 'dispatchWorkgroupsIndirect') {
            if (ctx.grp === null && self.armed && name === 'dispatchWorkgroupsIndirect') {
              self._start(ctx, note, prev);
            }
            if (ctx.grp !== null) return self._dispatch(ctx, encoder, begin, desc, encState, name, args);
            ctx.dispatched += 1;
          }
          if (name === 'end' && ctx.grp !== null) {
            const r = call(name, args);
            self._close(ctx.grp);
            return r;
          }
          return call(name, args);
        };
      }
      return pass;
    }

    _start(ctx, note, prev) {
      // Close the first pass: with only state in it, its time is dropped; else it is the group's first
      // entry (`pre` = its direct dispatches). Each dispatch from here on is timed alone.
      for (let i = ctx.debug.length; i > 0; i -= 1) prev.get('popDebugGroup').call(ctx.cur);
      prev.get('end').call(ctx.cur);
      ctx.cur = null;
      const grp = { pass: (this.splitPasses += 1), n: 0, done: 0, closed: false, d: [] };
      ctx.grp = grp;
      if (ctx.dispatched === 0) {
        note.drop = true;
        return;
      }
      const d = { i: 0, pre: ctx.dispatched, p: note.p[0] === undefined ? -1 : note.p[0], cs: -1, g: [note.wg, 1, 1], ms: null };
      d.cs = this.owner._shaderId(d.p);
      grp.d.push(d);
      note.grp = grp;
      note.dis = d;
      grp.n = 1;
    }

    _dispatch(ctx, encoder, begin, desc, encState, name, args) {
      const owner = this.owner;
      const grp = ctx.grp;
      if (ctx.cur !== null) {
        for (let i = ctx.debug.length; i > 0; i -= 1) ctx.cur.popDebugGroup();
        ctx.cur.end();
      }
      const note = owner._claimPass(encState, 'c');
      const d = { i: grp.d.length, p: ctx.pipelineId, cs: owner._shaderId(ctx.pipelineId), ms: null };
      if (name === 'dispatchWorkgroupsIndirect') {
        d.ind = 1;
        const buf = args[0];
        const slot = note ? note.slot : null;
        if (slot && buf && !(typeof buf.usage === 'number' && buf.usage !== 0 && (buf.usage & BUFFER_USAGE_COPY_SRC) === 0)) {
          try {
            encoder.copyBufferToBuffer(buf, Number(args[1]) || 0, slot.read, slot.argOff + note.index * ARGS_STRIDE, 12);
            slot.hasArgs = true;
            note.args = true;
          } catch (_) {
            // Args stay unknown.
          }
        }
      } else {
        d.g = [args[0] >>> 0, (args[1] === undefined ? 1 : args[1]) >>> 0, (args[2] === undefined ? 1 : args[2]) >>> 0];
      }
      d.bg = owner._boundGroups();
      ctx.cur = begin.call(encoder, note ? owner._withWrites(desc, note) : desc);
      for (const [method, a] of ctx.state.values()) ctx.cur[method](...a);
      for (const label of ctx.debug) ctx.cur.pushDebugGroup(label);
      grp.d.push(d);
      if (note) {
        note.grp = grp;
        note.dis = d;
        grp.n += 1;
      } else {
        this.untimedDispatches += 1;
      }
      return ctx.cur[name](...args);
    }

    _close(grp) {
      grp.closed = true;
      this._maybeEmit(grp);
    }

    /** A split sub-pass resolved: `ms` null when its timestamps were invalid; `args` the indirect args. */
    onNoteTimed(note, ms, args) {
      const grp = note.grp;
      const d = note.dis;
      d.ms = ms === null ? null : Math.round(ms * 1000) / 1000;
      if (args) d.args = args;
      grp.done += 1;
      if (ms !== null) {
        let a = this._agg.get(d.p);
        if (!a && this._agg.size < MAX_AGG_PIPELINES) this._agg.set(d.p, (a = { p: d.p, cs: d.cs, h: this.owner._shaderHash(d.cs), n: 0, ind: 0, sumMs: 0, maxMs: 0, maxWg: 0 }));
        if (a) {
          a.n += 1;
          if (d.ind) a.ind += 1;
          a.sumMs += ms;
          if (ms > a.maxMs) a.maxMs = ms;
          const wg = d.g ? d.g[0] * d.g[1] * d.g[2] : d.args ? d.args[0] * d.args[1] * d.args[2] : 0;
          if (wg > a.maxWg) a.maxWg = wg;
        }
      }
      this._maybeEmit(grp);
    }

    _maybeEmit(grp) {
      if (!grp.closed || grp.done < grp.n) return;
      let sum = 0;
      for (const d of grp.d) sum += d.ms || 0;
      this.owner._recordSplitPass(grp, sum);
      // The first few split passes, then only slow ones (fast passes must not use up the log budget).
      if (this.splitLogs < MAX_SPLIT_LOGS && (this.splitLogs < FIRST_SPLIT_LOGS || sum >= this.owner.slowPassMs)) {
        this.splitLogs += 1;
        this.owner._emit(`[gpu_dispatch_time] ${JSON.stringify({ n: grp.pass, ms: Math.round(sum * 100) / 100, t: Math.round(this.owner._now()), d: grp.d })}`);
      }
    }

    summary() {
      const per = Array.from(this._agg.values())
        .sort((a, b) => b.sumMs - a.sumMs)
        .slice(0, 12)
        .map((a) => ({ p: a.p, cs: a.cs, h: a.h, n: a.n, ind: a.ind, sumMs: Math.round(a.sumMs), avgMs: Math.round((a.sumMs / a.n) * 100) / 100, maxMs: Math.round(a.maxMs * 100) / 100, maxWg: a.maxWg }));
      return { armed: this.armed, splitPasses: this.splitPasses, untimedDispatches: this.untimedDispatches, perPipeline: per };
    }
  }

  const api = { ARGS_STRIDE, DispatchSplitter };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuPassDispatchSplit = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
