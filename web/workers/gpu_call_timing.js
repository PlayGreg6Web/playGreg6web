'use strict';

// Opt-in WebGPU call timing for the browser executor (#2419). Off by default:
// `?gpuCallTiming=1`, worker option `gpuCallTiming`, `run_browser_boot.py --gpu-call-timing`.
//
// During world load the worker thread sometimes stops for 5-36 s inside one WebGPU call
// (CreateBindGroup2 / WriteBuffer / WriteTexture packets get the blame). The suspicion is that
// Chrome's WebGPU client blocks when the GPU process is busy (wire transfer buffer full, or a call
// that waits on the GPU process synchronously). This trace times every call on the WebGPU
// prototypes the executor uses with performance.now():
//   - every call slower than `slowMs` (default 250) goes to the console as one
//     `[gpu_call_slow] {...}` line: method, argument summary (sizes, formats, ids), frame,
//     current packet opcode, ring read/write position, and the worker time since the last call;
//   - once per `summaryEveryMs` (default 1000) a `[gpu_call] {...}` line with call count, time
//     inside WebGPU calls, a duration histogram, and the top methods by time in that second.
// Prototype methods are wrapped once per global (no hot-path edits); `installIfEnabled` also wraps
// the processor's own `_dispatchPacket` on the instance to remember the current opcode.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuCallTiming) and Node CommonJS.
(function initPlayGta6GpuCallTiming(root) {
  // Upper bounds (ms) of the call-duration histogram buckets; the last bucket is open-ended.
  const BUCKET_MS = [0.1, 1, 4, 16, 64, 250, 1000, 4000];
  const DEFAULT_SLOW_MS = 250;
  const DEFAULT_SUMMARY_EVERY_MS = 1000;
  const TOP_METHODS = 5;
  const MAX_SLOW_LINES = 2000;
  // WebGPU interfaces whose prototype methods get timed; each entry is [global name, label].
  const INTERFACES = [
    ['GPUDevice', 'device'],
    ['GPUQueue', 'queue'],
    ['GPUBuffer', 'buffer'],
    ['GPUTexture', 'texture'],
    ['GPUCommandEncoder', 'encoder'],
    ['GPURenderPassEncoder', 'rpass'],
    ['GPUComputePassEncoder', 'cpass'],
    ['GPURenderBundleEncoder', 'bundle'],
    ['GPUQuerySet', 'queryset'],
    ['GPUCanvasContext', 'canvas'],
  ];
  const WRAPPED = typeof Symbol === 'function' ? Symbol.for('playgta6.gpuCallTiming') : '__gpuCallTiming';

  function isEnabled(value) {
    return value === true || value === 1 || value === '1' || value === 'true';
  }

  function defaultNow() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function round1(v) {
    return Math.round(v * 10) / 10;
  }

  function descLabel(obj) {
    if (!obj || typeof obj !== 'object') return undefined;
    return typeof obj.label === 'string' && obj.label ? obj.label.slice(0, 48) : undefined;
  }

  function byteLen(v) {
    if (!v) return undefined;
    if (typeof v.byteLength === 'number') return v.byteLength;
    if (typeof v.length === 'number') return v.length;
    return undefined;
  }

  function extentOf(size) {
    if (!size) return undefined;
    if (Array.isArray(size)) return size.join('x');
    if (typeof size === 'object') {
      const w = size.width || 0;
      const h = size.height || 1;
      const d = size.depthOrArrayLayers || 1;
      return `${w}x${h}x${d}`;
    }
    return String(size);
  }

  /** Compact argument summary: sizes, formats, entry counts. Never copies payload bytes. */
  function summarizeArgs(method, args) {
    try {
      const a0 = args[0];
      switch (method) {
        case 'writeBuffer': {
          const dataBytes = byteLen(args[2]);
          return {
            size: typeof args[4] === 'number' ? args[4] : dataBytes,
            dataBytes,
            offset: args[1],
            bufSize: a0 && typeof a0.size === 'number' ? a0.size : undefined,
          };
        }
        case 'writeTexture': {
          const dst = a0 || {};
          const tex = dst.texture || {};
          const layout = args[2] || {};
          return {
            bytes: byteLen(args[1]),
            extent: extentOf(args[3]),
            format: tex.format,
            mip: dst.mipLevel || 0,
            bytesPerRow: layout.bytesPerRow,
          };
        }
        case 'createBindGroup':
          return {
            entries: a0 && Array.isArray(a0.entries) ? a0.entries.length : undefined,
            label: descLabel(a0),
          };
        case 'createBindGroupLayout':
        case 'createPipelineLayout':
          return {
            entries: a0 && Array.isArray(a0.entries) ? a0.entries.length : a0 && Array.isArray(a0.bindGroupLayouts) ? a0.bindGroupLayouts.length : undefined,
            label: descLabel(a0),
          };
        case 'createBuffer':
          return { size: a0 && a0.size, usage: a0 && a0.usage, mapped: Boolean(a0 && a0.mappedAtCreation) };
        case 'createTexture':
          return {
            extent: extentOf(a0 && a0.size),
            format: a0 && a0.format,
            mips: a0 && a0.mipLevelCount,
            usage: a0 && a0.usage,
          };
        case 'createShaderModule':
          return { codeBytes: a0 && typeof a0.code === 'string' ? a0.code.length : undefined, label: descLabel(a0) };
        case 'submit':
          return { buffers: Array.isArray(a0) ? a0.length : undefined };
        case 'mapAsync':
          return { mode: a0, offset: args[1], size: args[2] };
        case 'getMappedRange':
          return { offset: a0, size: args[1] };
        case 'copyBufferToBuffer':
          return { size: args[4] };
        case 'copyBufferToTexture':
        case 'copyTextureToBuffer':
        case 'copyTextureToTexture':
          return { extent: extentOf(args[2]) };
        default:
          return descLabel(a0) ? { label: descLabel(a0) } : undefined;
      }
    } catch (_) {
      return undefined;
    }
  }

  class CallHistogram {
    constructor() {
      this.counts = new Uint32Array(BUCKET_MS.length + 1);
    }

    add(ms) {
      let i = 0;
      while (i < BUCKET_MS.length && ms > BUCKET_MS[i]) i += 1;
      this.counts[i] += 1;
    }

    /** `{ "<=0.1": n, ..., ">4000": n }` with empty buckets left out. */
    toObject() {
      const out = {};
      for (let i = 0; i < this.counts.length; i += 1) {
        if (this.counts[i] === 0) continue;
        const key = i < BUCKET_MS.length ? `<=${BUCKET_MS[i]}` : `>${BUCKET_MS[BUCKET_MS.length - 1]}`;
        out[key] = this.counts[i];
      }
      return out;
    }

    reset() {
      this.counts.fill(0);
    }
  }

  class GpuCallTiming {
    constructor(options = {}) {
      this._now = typeof options.now === 'function' ? options.now : defaultNow;
      this._log = typeof options.log === 'function' ? options.log : null;
      this.slowMs = typeof options.slowMs === 'number' && options.slowMs >= 0 ? options.slowMs : DEFAULT_SLOW_MS;
      this.summaryEveryMs =
        typeof options.summaryEveryMs === 'number' && options.summaryEveryMs >= 0
          ? options.summaryEveryMs
          : DEFAULT_SUMMARY_EVERY_MS;
      this.processor = null;
      this.opcode = -1;
      this.depth = 0;
      this.hist = new CallHistogram();
      this.byMethod = new Map();
      this.calls = 0;
      this.callMs = 0;
      this.maxMs = 0;
      this.maxMethod = '';
      this.lastCallEnd = -1;
      this.maxGapMs = 0;
      this.slowTotal = 0;
      this.slowMsTotal = 0;
      this.slowLines = 0;
      this.summaries = 0;
      this._windowStart = -1;
      this._windowFrames = 0;
      // Optional per-call-site census (gpu_call_site_census.js); null when unavailable.
      this.sites = options.sites || null;
    }

    /** Called around every wrapped WebGPU call; `t0`/`t1` are this clock's values. */
    record(name, t0, t1, args) {
      const ms = t1 > t0 ? t1 - t0 : 0;
      const gapMs = this.lastCallEnd >= 0 && t0 > this.lastCallEnd ? t0 - this.lastCallEnd : 0;
      this.lastCallEnd = t1;
      if (gapMs > this.maxGapMs) this.maxGapMs = gapMs;
      this.calls += 1;
      this.callMs += ms;
      this.hist.add(ms);
      if (ms > this.maxMs) {
        this.maxMs = ms;
        this.maxMethod = name;
      }
      let slot = this.byMethod.get(name);
      if (!slot) {
        slot = { n: 0, ms: 0, max: 0 };
        this.byMethod.set(name, slot);
      }
      slot.n += 1;
      slot.ms += ms;
      if (ms > slot.max) slot.max = ms;
      if (ms > this.slowMs) {
        this.slowTotal += 1;
        this.slowMsTotal += ms;
        if (this.slowLines < MAX_SLOW_LINES) {
          this.slowLines += 1;
          this._emit('[gpu_call_slow]', this._slowRecord(name, ms, gapMs, args));
        }
      }
      if (this.sites) {
        this.sites.note(name, args);
        if (this.sites.due(t1, this._frame())) this._emit('[gpu_call_sites]', this._sitesRecord(t1));
      }
      if (this._windowStart < 0) {
        this._windowStart = t0;
        this._windowFrames = this._frame();
      } else if (this.summaryEveryMs > 0 && t1 - this._windowStart >= this.summaryEveryMs) {
        this._emit('[gpu_call]', this.flush(t1));
      }
    }

    /** Census window plus the cumulative pass-alias counters (they explain pass splits). */
    _sitesRecord(t) {
      const out = this.sites.flush(t, this._frame());
      const p = this.processor;
      try {
        const st = p && p._passAliasResolver && typeof p._passAliasResolver.getStats === 'function' ? p._passAliasResolver.getStats() : null;
        if (st) {
          out.alias = {
            resolutions: p._passDispatch ? p._passDispatch._passAliasResolutions : undefined,
            fastPathHits: st.fastPathHits,
            passesResolved: st.passesResolved,
            roBufferCopies: st.roBufferCopies,
            rwBufferAliases: st.rwBufferAliases,
            texCopies: st.texCopies,
            remappedBindGroupsCreated: st.remappedBindGroupsCreated,
          };
        }
        const tw = p && p._textureTwins && typeof p._textureTwins.getStats === 'function' ? p._textureTwins.getStats() : null;
        if (tw) out.twinCopySlotHits = tw.copySlotHits;
      } catch (_) {
        // Diagnostics never throw into the packet loop.
      }
      return out;
    }

    _frame() {
      const p = this.processor;
      return p && typeof p.frameCount === 'number' ? p.frameCount : 0;
    }

    _slowRecord(name, ms, gapMs, args) {
      const p = this.processor;
      const ring = p && p.ring;
      const out = {
        method: name,
        ms: round1(ms),
        frame: this._frame(),
        opcode: this.opcode,
        sinceLastCallMs: round1(gapMs),
        args: summarizeArgs(name.slice(name.indexOf('.') + 1), args),
      };
      if (ring) {
        try {
          out.ring = { read: ring.readPos, write: ring.writePos };
        } catch (_) {
          // Ring header unavailable (detached / mock).
        }
      }
      if (p && p.asyncPipelineCache) {
        const cache = p.asyncPipelineCache;
        out.psoQueued = cache._queue && typeof cache._queue.length === 'number' ? cache._queue.length : undefined;
        out.psoInFlight = typeof cache._inFlight === 'number' ? cache._inFlight : undefined;
      }
      return out;
    }

    /** Window summary; resets the per-window counters. */
    flush(t) {
      const frames = this._frame();
      const top = [];
      for (const [name, s] of this.byMethod) top.push([name, s]);
      top.sort((x, y) => y[1].ms - x[1].ms);
      const topOut = {};
      for (let i = 0; i < top.length && i < TOP_METHODS; i += 1) {
        const [name, s] = top[i];
        topOut[name] = { n: s.n, ms: round1(s.ms), max: round1(s.max) };
      }
      const windowMs = this._windowStart >= 0 && t > this._windowStart ? t - this._windowStart : 0;
      const out = {
        windowMs: Math.round(windowMs),
        frame: frames,
        presents: frames - this._windowFrames,
        calls: this.calls,
        callMs: round1(this.callMs),
        maxMs: round1(this.maxMs),
        maxMethod: this.maxMethod || undefined,
        maxGapMs: round1(this.maxGapMs),
        hist: this.hist.toObject(),
        top: topOut,
        slowTotal: this.slowTotal,
        slowMsTotal: Math.round(this.slowMsTotal),
      };
      this.hist.reset();
      this.byMethod.clear();
      this.calls = 0;
      this.callMs = 0;
      this.maxMs = 0;
      this.maxMethod = '';
      this.maxGapMs = 0;
      this._windowStart = t;
      this._windowFrames = frames;
      this.summaries += 1;
      return out;
    }

    _emit(tag, obj) {
      const line = `${tag} ${JSON.stringify(obj)}`;
      try {
        if (this._log) this._log(line);
        else if (typeof console !== 'undefined') console.warn(line);
      } catch (_) {
        // Diagnostics never throw into the packet loop.
      }
    }
  }

  /**
   * Wrap every own function on `proto` with a timer that reports to `getTiming()`. Getters and the
   * constructor are left alone; a prototype is wrapped at most once.
   */
  function wrapPrototype(proto, label, getTiming, now) {
    if (!proto || proto[WRAPPED]) return 0;
    let wrapped = 0;
    for (const key of Object.getOwnPropertyNames(proto)) {
      if (key === 'constructor') continue;
      const desc = Object.getOwnPropertyDescriptor(proto, key);
      if (!desc || typeof desc.value !== 'function' || desc.writable === false) continue;
      const original = desc.value;
      const name = `${label}.${key}`;
      const timed = function gpuCallTimed(...args) {
        const timing = getTiming();
        if (!timing || timing.depth > 0) return original.apply(this, args);
        timing.depth += 1;
        const t0 = now();
        try {
          return original.apply(this, args);
        } finally {
          timing.depth -= 1;
          timing.record(name, t0, now(), args);
        }
      };
      Object.defineProperty(proto, key, { ...desc, value: timed });
      wrapped += 1;
    }
    Object.defineProperty(proto, WRAPPED, { value: true });
    return wrapped;
  }

  let active = null;

  /** The call-site census (gpu_call_site_census.js) when that sibling module loads, else null. */
  function createSiteCensus() {
    let mod = root && root.PlayGta6GpuCallSiteCensus;
    try {
      if (!mod && typeof importScripts === 'function') {
        importScripts('./gpu_call_site_census.js');
        mod = root && root.PlayGta6GpuCallSiteCensus;
      }
      if (!mod && typeof require === 'function') mod = require('./gpu_call_site_census.js');
    } catch (_) {
      mod = null;
    }
    return mod && mod.GpuCallSiteCensus ? new mod.GpuCallSiteCensus() : null;
  }

  /**
   * Worker init: installs the timer as `processor._gpuCallTiming` when the `gpuCallTiming` option is
   * on. `options.globals` (default globalThis) supplies the WebGPU interfaces, `options.now` the clock.
   */
  function installIfEnabled(processor, value, options) {
    if (!isEnabled(value)) return null;
    const opts = options || {};
    const timing = new GpuCallTiming({ ...opts, sites: opts.sites === undefined ? createSiteCensus() : opts.sites });
    timing.processor = processor || null;
    active = timing;
    const globals = opts.globals || (typeof globalThis !== 'undefined' ? globalThis : null);
    const now = typeof opts.now === 'function' ? opts.now : defaultNow;
    let wrapped = 0;
    if (globals) {
      for (const [ifaceName, label] of INTERFACES) {
        const iface = globals[ifaceName];
        if (iface && iface.prototype) wrapped += wrapPrototype(iface.prototype, label, () => active, now);
      }
    }
    timing.wrappedMethods = wrapped;
    if (processor) {
      processor._gpuCallTiming = timing;
      const dispatchPacket = processor._dispatchPacket;
      if (typeof dispatchPacket === 'function') {
        processor._dispatchPacket = function dispatchPacketTimed(opcode, view, payloadOffset, payloadBytes) {
          timing.opcode = opcode;
          return dispatchPacket.call(processor, opcode, view, payloadOffset, payloadBytes);
        };
      }
    }
    timing._emit('[gpu_call]', { installed: true, wrappedMethods: wrapped, slowMs: timing.slowMs });
    return timing;
  }

  const api = { GpuCallTiming, CallHistogram, installIfEnabled, isEnabled, summarizeArgs, wrapPrototype };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuCallTiming = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
