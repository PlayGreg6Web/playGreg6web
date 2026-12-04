'use strict';

// Opt-in per-pass GPU timestamps for the browser executor (#2419). Off by default: `?gpuPassTime=N`
// (N = slow-pass threshold in ms, 1 = default 100 ms), worker option `gpuPassTime`,
// `run_browser_boot.py --gpu-pass-time N`. Needs the `timestamp-query` device feature (the worker
// requests it only when this is on; Chrome quantizes the values to 100 us without
// `--enable-dawn-features=allow_unsafe_apis`).
//
// The CPU-side times of gpu_submit_breadcrumbs.js hold the GPU process's callback latency, which is
// seconds when Chrome's GPU process is backed up. These are GPU clock times of each compute / render
// pass: every pass without its own timestampWrites gets a begin/end pair in a per-submit query set,
// resolved by a command buffer appended to the same queue.submit and read back with mapAsync. Each pass
// also notes its pipelines (internal ids), dispatch / draw counts, the largest direct grid and the
// indirect count. A pass at or over the threshold is logged as `[gpu_pass_time_slow]` (bounded); the
// histogram and the slowest passes are logged as `[gpu_pass_time]` every SUMMARY_MS and on device.lost
// (with the last timed passes), so a GPU hang (DXGI_ERROR_DEVICE_HUNG at ~2 s) can be told apart from
// a congested GPU process. A compute pass that opens with an indirect dispatch is split into one timed
// pass per dispatch once a slow indirect pass was seen (gpu_pass_dispatch_split.js, `[gpu_dispatch_time]`).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuPassTimestamps) and Node CommonJS.
(function initPlayGta6GpuPassTimestamps(root) {
  const DEFAULT_SLOW_PASS_MS = 100;
  const MAX_PASSES_PER_SLOT = 64;
  const MAX_SLOTS = 256;
  const RECENT_PASSES = 32;
  const TOP_PASSES = 8;
  const MAX_SLOW_LOGS = 128;
  const MAX_PIPELINES_PER_PASS = 4;
  const SUMMARY_MS = 60000;
  // Upper bucket edges in ms; the last bucket is open.
  const BUCKETS_MS = [1, 10, 50, 100, 250, 500, 1000, 2000];
  const BUFFER_USAGE_MAP_READ = 0x0001;
  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const BUFFER_USAGE_COPY_DST = 0x0008;
  const BUFFER_USAGE_QUERY_RESOLVE = 0x0200;
  const MAP_MODE_READ = 0x0001;
  const ARGS_STRIDE = 16;  // per pass: indirect args copied by the dispatch splitter

  function loadDispatchSplit() {
    const key = 'PlayGta6GpuPassDispatchSplit';
    if (root && root[key]) return root[key];
    try {
      if (typeof importScripts === 'function') importScripts('./gpu_pass_dispatch_split.js');
      else if (typeof require === 'function') return require('./gpu_pass_dispatch_split.js');
    } catch (_) {
      // Optional: per-dispatch splitting stays off.
    }
    return (root && root[key]) || null;
  }

  /** `gpuPassTime` option / query value -> slow-pass threshold in ms, or 0 when off (1/true = default). */
  function resolveSlowPassMs(value) {
    if (value === true || value === 'true') return DEFAULT_SLOW_PASS_MS;
    const n = typeof value === 'string' && /^\d{1,5}$/.test(value) ? Number(value) : value;
    if (typeof n !== 'number' || !Number.isInteger(n) || n <= 0) return 0;
    return n === 1 ? DEFAULT_SLOW_PASS_MS : n;
  }

  function bucketOf(ms) {
    for (let i = 0; i < BUCKETS_MS.length; i += 1) {
      if (ms < BUCKETS_MS[i]) return i;
    }
    return BUCKETS_MS.length;
  }

  class GpuPassTimestamps {
    constructor(options = {}) {
      this.slowPassMs = resolveSlowPassMs(options.slowPassMs) || DEFAULT_SLOW_PASS_MS;
      this._now =
        typeof options.now === 'function'
          ? options.now
          : () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
      this._log = typeof options.log === 'function' ? options.log : null;
      this.summaryMs = Number.isFinite(options.summaryMs) ? options.summaryMs : SUMMARY_MS;
      this._device = null;
      this._processor = null;
      this._createEncoder = null;
      this._free = [];
      this._slotCount = 0;
      this._cbSlots = new WeakMap();  // finished command buffer -> its encoder's slot
      this._pipelineIds = new WeakMap();
      this._recent = [];
      this._top = [];
      this.hist = new Array(BUCKETS_MS.length + 1).fill(0);
      this.timedPasses = 0;
      this.untimedPasses = 0;  // no free slot, or the slot was full
      this.invalidPasses = 0;  // timestamps missing / end before begin
      this.slowPasses = 0;
      this.maxPassMs = 0;
      this.sumPassMs = 0;
      this.submits = 0;
      this._lastSummaryAt = 0;
      this._dumped = false;
      const split = options.split === true ? loadDispatchSplit() : null;
      this._split = split ? new split.DispatchSplitter(this, { armed: options.splitArmed === true }) : null;
    }

    /** Wraps device.createCommandEncoder / queue.submit; returns false without `timestamp-query`. */
    install(device, processor = null) {
      if (
        !device ||
        this._device === device ||
        !device.features ||
        typeof device.features.has !== 'function' ||
        !device.features.has('timestamp-query') ||
        typeof device.createQuerySet !== 'function' ||
        typeof device.createCommandEncoder !== 'function' ||
        !device.queue ||
        typeof device.queue.submit !== 'function'
      ) {
        return false;
      }
      this._device = device;
      this._processor = processor;
      const createEncoder = device.createCommandEncoder.bind(device);
      this._createEncoder = createEncoder;
      device.createCommandEncoder = (desc) => this._wrapEncoder(createEncoder(desc));
      const queue = device.queue;
      const submit = queue.submit.bind(queue);
      queue.submit = (buffers) => submit(this._onSubmit(buffers));
      if (device.lost && typeof device.lost.then === 'function') {
        device.lost.then(
          (info) => this._onLost(info),
          () => {}
        );
      }
      this._lastSummaryAt = this._now();
      return true;
    }

    // Each encoder writes into its own slot, so a slot is resolved by the submit that runs its passes.
    _wrapEncoder(encoder) {
      if (!encoder) return encoder;
      const self = this;
      const state = { slot: null };
      for (const [name, kind] of [['beginComputePass', 'c'], ['beginRenderPass', 'r']]) {
        const begin = encoder[name];
        if (typeof begin !== 'function') continue;
        encoder[name] = function (desc) {
          const note = desc && desc.timestampWrites ? null : self._claimPass(state, kind);
          const pass = begin.call(encoder, note ? self._withWrites(desc, note) : desc);
          if (!note) return pass;
          const wrapped = self._wrapPass(pass, note);
          return kind === 'c' && self._split ? self._split.wrap(encoder, begin, desc, wrapped, note, state) : wrapped;
        };
      }
      const finish = encoder.finish;
      if (typeof finish === 'function') {
        encoder.finish = function (...args) {
          const cb = finish.apply(encoder, args);
          if (state.slot !== null && cb && typeof cb === 'object') self._cbSlots.set(cb, state.slot);
          state.slot = null;
          return cb;
        };
      }
      return encoder;
    }

    _withWrites(desc, note) {
      const out = Object.assign({}, desc || {});
      out.timestampWrites = {
        querySet: note.slot.querySet,
        beginningOfPassWriteIndex: note.index * 2,
        endOfPassWriteIndex: note.index * 2 + 1,
      };
      return out;
    }

    /** A query pair in the encoder's slot, or null (counted untimed) when none is free or it is full. */
    _claimPass(state, kind) {
      if (state.slot === null) state.slot = this._takeSlot();
      const slot = state.slot;
      if (slot === null || slot.notes.length >= MAX_PASSES_PER_SLOT) {
        this.untimedPasses += 1;
        return null;
      }
      const note = { slot, index: slot.notes.length, k: kind, p: [], nDisp: 0, nInd: 0, nDraw: 0, wg: 0 };
      slot.notes.push(note);
      return note;
    }

    _takeSlot() {
      if (this._free.length > 0) return this._free.pop();
      if (this._slotCount >= MAX_SLOTS) return null;
      const device = this._device;
      try {
        const bytes = MAX_PASSES_PER_SLOT * 2 * 8;
        const slot = {
          querySet: device.createQuerySet({ type: 'timestamp', count: MAX_PASSES_PER_SLOT * 2 }),
          resolve: device.createBuffer({ size: bytes, usage: BUFFER_USAGE_QUERY_RESOLVE | BUFFER_USAGE_COPY_SRC }),
          read: device.createBuffer({ size: bytes + MAX_PASSES_PER_SLOT * ARGS_STRIDE, usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST }),
          argOff: bytes,
          hasArgs: false,
          notes: [],
        };
        this._slotCount += 1;
        return slot;
      } catch (_) {
        return null;
      }
    }

    _wrapPass(pass, note) {
      if (!pass) return pass;
      const self = this;
      const wrap = (name, fn) => {
        const orig = pass[name];
        if (typeof orig !== 'function') return;
        pass[name] = function (...args) {
          fn(args);
          return orig.apply(pass, args);
        };
      };
      wrap('setPipeline', (a) => {
        const id = self._pipelineId(a[0]);
        if (note.p.length < MAX_PIPELINES_PER_PASS && !note.p.includes(id)) note.p.push(id);
      });
      wrap('dispatchWorkgroups', (a) => {
        note.nDisp += 1;
        const wg = (a[0] >>> 0) * ((a[1] === undefined ? 1 : a[1]) >>> 0) * ((a[2] === undefined ? 1 : a[2]) >>> 0);
        if (wg > note.wg) note.wg = wg;
      });
      wrap('dispatchWorkgroupsIndirect', () => {
        note.nDisp += 1;
        note.nInd += 1;
      });
      for (const name of ['draw', 'drawIndexed']) wrap(name, () => { note.nDraw += 1; });
      for (const name of ['drawIndirect', 'drawIndexedIndirect']) {
        wrap(name, () => {
          note.nDraw += 1;
          note.nInd += 1;
        });
      }
      return pass;
    }

    /** Internal pipeline id (processor map key) of a GPU pipeline object; -1 when unknown. */
    _pipelineId(pipeline) {
      if (!pipeline || typeof pipeline !== 'object') return -1;
      const known = this._pipelineIds.get(pipeline);
      if (known !== undefined) return known;
      let id = -1;
      const proc = this._processor;
      for (const map of proc ? [proc.computePipelines, proc.pipelines] : []) {
        if (!map || typeof map.forEach !== 'function' || id !== -1) continue;
        for (const [key, value] of map) {
          if (value === pipeline || (value && value.pipeline === pipeline)) {
            id = key;
            break;
          }
        }
      }
      this._pipelineIds.set(pipeline, id);
      return id;
    }

    /** Internal shader id of a compute pipeline id; -1 when unknown. */
    _shaderId(pipelineId) {
      const meta = this._processor && this._processor._computePipelineMeta;
      const m = meta && typeof meta.get === 'function' ? meta.get(pipelineId) : null;
      return m && Number.isInteger(m.csShaderId) ? m.csShaderId : -1;
    }

    /** Pack hash of an internal shader id; null when unknown. */
    _shaderHash(shaderId) {
      const mods = this._processor && this._processor.shaderModules;
      const m = shaderId >= 0 && mods && typeof mods.get === 'function' ? mods.get(shaderId) : null;
      return (m && (m.resolvedHash || m.requestedHash || m.hashHex)) || null;
    }

    /** Bound bind-group ids of groups 0..3; [id, flags] when flagged (1 = dummy binding, 2 = zero-pad CBV). */
    _boundGroups() {
      const proc = this._processor;
      const groups = proc && proc._boundBindGroups;
      if (!groups || typeof groups.get !== 'function') return null;
      const tracker = proc._diagnosticsTracker;
      const out = [];
      for (let g = 0; g < 4; g += 1) {
        const e = groups.get(g);
        const id = e && Number.isInteger(e.bindGroupId) ? e.bindGroupId : 0;
        const flags = id > 0 && tracker && typeof tracker.getBindGroupFlags === 'function' ? tracker.getBindGroupFlags(id) : 0;
        out.push(flags !== 0 ? [id, flags] : id);
      }
      return out;
    }

    /** Appends one resolve + copy of the submitted encoders' slots to this submit; maps them after. */
    _onSubmit(buffers) {
      this.submits += 1;
      const list = Array.isArray(buffers) ? buffers : Array.from(buffers || []);
      let slots = null;
      for (const cb of list) {
        const slot = cb && typeof cb === 'object' ? this._cbSlots.get(cb) : undefined;
        if (slot === undefined) continue;
        this._cbSlots.delete(cb);
        if (slot.notes.length === 0) this._retire(slot, true);
        else (slots || (slots = [])).push(slot);
      }
      if (slots === null) return buffers;
      let resolveCb = null;
      try {
        const enc = this._createEncoder();
        for (const slot of slots) {
          const n = slot.notes.length * 2;
          enc.resolveQuerySet(slot.querySet, 0, n, slot.resolve, 0);
          enc.copyBufferToBuffer(slot.resolve, 0, slot.read, 0, n * 8);
        }
        resolveCb = enc.finish();
      } catch (_) {
        for (const slot of slots) this._retire(slot, false);
        return buffers;
      }
      // Map once the submit has been issued (the wrapper submits the returned list right after this).
      Promise.resolve().then(() => {
        for (const slot of slots) this._map(slot);
      });
      return list.concat([resolveCb]);
    }

    _map(slot) {
      const n = slot.notes.length * 2;
      const mapBytes = slot.hasArgs ? slot.argOff + MAX_PASSES_PER_SLOT * ARGS_STRIDE : n * 8;
      let mapped;
      try {
        mapped = slot.read.mapAsync(MAP_MODE_READ, 0, mapBytes);
      } catch (_) {
        this._retire(slot, false);
        return;
      }
      Promise.resolve(mapped).then(
        () => {
          try {
            const range = slot.read.getMappedRange(0, mapBytes);
            const t = new BigUint64Array(range, 0, n);
            const a = slot.hasArgs ? new Uint32Array(range, slot.argOff, MAX_PASSES_PER_SLOT * (ARGS_STRIDE / 4)) : null;
            for (let i = 0; i < slot.notes.length; i += 1) {
              const note = slot.notes[i];
              const begin = t[i * 2];
              const end = t[i * 2 + 1];
              const ok = !(begin === 0n || end < begin);
              if (!ok) this.invalidPasses += 1;
              if (note.grp) {
                const k = i * (ARGS_STRIDE / 4);
                this._split.onNoteTimed(note, ok ? Number(end - begin) / 1e6 : null, a && note.args ? [a[k], a[k + 1], a[k + 2]] : null);
              } else if (ok && !note.drop) {
                this._record(note, Number(end - begin) / 1e6);
              }
            }
            slot.read.unmap();
          } catch (_) {
            // Unreadable range: drop this slot's passes.
          }
          this._retire(slot, true);
          this._maybeSummary();
        },
        () => this._retire(slot, false)
      );
    }

    _retire(slot, reuse) {
      slot.notes = [];
      slot.hasArgs = false;
      if (reuse && !this._dumped) {
        this._free.push(slot);
        return;
      }
      this._slotCount -= 1;
      for (const r of [slot.querySet, slot.resolve, slot.read]) {
        try {
          if (r && typeof r.destroy === 'function') r.destroy();
        } catch (_) {
          // Ignore teardown errors on a lost device.
        }
      }
    }

    _record(note, ms) {
      this._recordRec({ k: note.k, ms: Math.round(ms * 100) / 100, p: note.p, nDisp: note.nDisp, nInd: note.nInd, nDraw: note.nDraw, wg: note.wg, t: Math.round(this._now()) }, ms);
    }

    /** A split pass (all its dispatches resolved) counts as one pass of the summed dispatch time. */
    _recordSplitPass(grp, ms) {
      const p = [];
      let nInd = 0;
      let wg = 0;
      for (const d of grp.d) {
        if (p.length < MAX_PIPELINES_PER_PASS && !p.includes(d.p)) p.push(d.p);
        if (d.ind) nInd += 1;
        else if (d.g[0] * d.g[1] * d.g[2] > wg) wg = d.g[0] * d.g[1] * d.g[2];
      }
      this._recordRec({ k: 'c', ms: Math.round(ms * 100) / 100, p, nDisp: grp.d.length, nInd, nDraw: 0, wg, t: Math.round(this._now()), split: grp.pass }, ms);
    }

    _recordRec(rec, ms) {
      if (this._split) this._split.onPassTimed(rec);
      this.timedPasses += 1;
      this.sumPassMs += ms;
      if (ms > this.maxPassMs) this.maxPassMs = ms;
      this.hist[bucketOf(ms)] += 1;
      this._recent.push(rec);
      if (this._recent.length > RECENT_PASSES) this._recent.shift();
      if (this._top.length < TOP_PASSES || ms > this._top[this._top.length - 1].ms) {
        this._top.push(rec);
        this._top.sort((a, b) => b.ms - a.ms);
        if (this._top.length > TOP_PASSES) this._top.pop();
      }
      if (ms >= this.slowPassMs) {
        this.slowPasses += 1;
        if (this.slowPasses <= MAX_SLOW_LOGS) this._emit(`[gpu_pass_time_slow] ${JSON.stringify(Object.assign({ n: this.slowPasses }, rec))}`);
      }
    }

    summary(extra = null) {
      return Object.assign(
        {
          slowPassMs: this.slowPassMs,
          submits: this.submits,
          timed: this.timedPasses,
          untimed: this.untimedPasses,
          invalid: this.invalidPasses,
          slow: this.slowPasses,
          maxMs: Math.round(this.maxPassMs * 100) / 100,
          avgMs: this.timedPasses > 0 ? Math.round((this.sumPassMs / this.timedPasses) * 1000) / 1000 : 0,
          bucketsMs: BUCKETS_MS,
          hist: this.hist.slice(),
          slotsInFlight: this._slotCount - this._free.length,
          top: this._top.slice(),
          split: this._split ? this._split.summary() : undefined,
        },
        extra || {}
      );
    }

    _maybeSummary() {
      const now = this._now();
      if (this.summaryMs > 0 && now - this._lastSummaryAt >= this.summaryMs) {
        this._lastSummaryAt = now;
        this._emit(`[gpu_pass_time] ${JSON.stringify(this.summary())}`);
      }
    }

    _onLost(info) {
      if (this._dumped) return;
      this._dumped = true;
      const reason = info && typeof info.message === 'string' ? info.message.slice(0, 200) : null;
      this._emit(`[gpu_pass_time] ${JSON.stringify(this.summary({ lossAt: Math.round(this._now()), reason, recent: this._recent.slice() }))}`);
    }

    _emit(line) {
      try {
        if (this._log) this._log(line);
        else if (typeof console !== 'undefined') console.error(line);
      } catch (_) {
        // Logging must never throw out of a GPU callback.
      }
    }
  }

  /** Worker init: device features to request for `value` (timestamp-query when on). */
  function requiredFeaturesFor(value) {
    return resolveSlowPassMs(value) > 0 ? ['timestamp-query'] : [];
  }

  /** Worker init: installs pass timestamps on `device` when the `gpuPassTime` option is on. */
  function installIfEnabled(device, processor, value) {
    const slowPassMs = resolveSlowPassMs(value);
    if (slowPassMs <= 0) return null;
    const pt = new GpuPassTimestamps({ slowPassMs, split: true });
    return pt.install(device, processor) ? pt : null;
  }

  const api = {
    DEFAULT_SLOW_PASS_MS,
    MAX_PASSES_PER_SLOT,
    resolveSlowPassMs,
    requiredFeaturesFor,
    installIfEnabled,
    GpuPassTimestamps,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuPassTimestamps = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
