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
// a congested GPU process.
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
          return note ? self._wrapPass(pass, note) : pass;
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
          read: device.createBuffer({ size: bytes, usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST }),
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
      let mapped;
      try {
        mapped = slot.read.mapAsync(MAP_MODE_READ, 0, n * 8);
      } catch (_) {
        this._retire(slot, false);
        return;
      }
      Promise.resolve(mapped).then(
        () => {
          try {
            const t = new BigUint64Array(slot.read.getMappedRange(0, n * 8));
            for (let i = 0; i < slot.notes.length; i += 1) {
              const begin = t[i * 2];
              const end = t[i * 2 + 1];
              if (begin === 0n || end < begin) this.invalidPasses += 1;
              else this._record(slot.notes[i], Number(end - begin) / 1e6);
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
      const rec = { k: note.k, ms: Math.round(ms * 100) / 100, p: note.p, nDisp: note.nDisp, nInd: note.nInd, nDraw: note.nDraw, wg: note.wg, t: Math.round(this._now()) };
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
    const pt = new GpuPassTimestamps({ slowPassMs });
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
