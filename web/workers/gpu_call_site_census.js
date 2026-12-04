'use strict';

// Opt-in call-site census for the hot WebGPU calls (#2419). Rides on gpu_call_timing.js
// (`?gpuCallTiming=1`, `run_browser_boot.py --gpu-call-timing`): every `sampleEvery`-th call of
// createBindGroup / writeBuffer / setBindGroup / beginComputePass / beginRenderPass captures a stack
// and is attributed to the first `depth` worker frames above the wrapper (`fn@file:line`). Once per
// `summaryEveryMs` (default 10 s) one `[gpu_call_sites] {...}` line lists, per method, the total
// calls, calls per present and the top sites with their estimated share. Function names and line
// numbers only; no payloads are recorded. For writeBuffer it also counts calls that continue the
// previous write on the same buffer (the coalescing headroom) and their bytes.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuCallSiteCensus) and Node CommonJS.
(function initPlayGta6GpuCallSiteCensus(root) {
  const DEFAULT_METHODS = [
    'device.createBindGroup',
    'queue.writeBuffer',
    'cpass.setBindGroup',
    'encoder.beginComputePass',
    'encoder.beginRenderPass',
  ];
  const DEFAULT_SAMPLE_EVERY = 32;
  const DEFAULT_DEPTH = 3;
  const DEFAULT_SUMMARY_EVERY_MS = 10000;
  const TOP_SITES = 10;
  const MAX_SITES_PER_METHOD = 256;
  // Frames from the diagnostics themselves never name a call site.
  const SKIP_FILES = new Set(['gpu_call_site_census.js', 'gpu_call_timing.js']);
  const FRAME_RE = /^\s*at (?:(?:async )?(.+?) \()?\S*?([\w.-]+\.m?js):(\d+):\d+\)?\s*$/;

  /** `fn@file:line` for each stack line that names a JS file, diagnostics frames dropped. */
  function parseFrames(stack, depth) {
    const out = [];
    if (typeof stack !== 'string') return out;
    const lines = stack.split('\n');
    for (let i = 0; i < lines.length && out.length < depth; i += 1) {
      const m = FRAME_RE.exec(lines[i]);
      if (!m || SKIP_FILES.has(m[2])) continue;
      out.push(`${m[1] || '<anon>'}@${m[2]}:${m[3]}`);
    }
    return out;
  }

  function captureStack() {
    const limit = Error.stackTraceLimit;
    try {
      Error.stackTraceLimit = 16;
      return new Error().stack;
    } catch (_) {
      return '';
    } finally {
      Error.stackTraceLimit = limit;
    }
  }

  class GpuCallSiteCensus {
    constructor(options = {}) {
      this.methods = new Set(Array.isArray(options.methods) ? options.methods : DEFAULT_METHODS);
      this.sampleEvery = options.sampleEvery > 0 ? options.sampleEvery | 0 : DEFAULT_SAMPLE_EVERY;
      this.depth = options.depth > 0 ? options.depth | 0 : DEFAULT_DEPTH;
      this.summaryEveryMs = options.summaryEveryMs >= 0 ? options.summaryEveryMs : DEFAULT_SUMMARY_EVERY_MS;
      this._capture = typeof options.captureStack === 'function' ? options.captureStack : captureStack;
      // method -> { n, sampled, sites: Map<site, count> }
      this.byMethod = new Map();
      this._windowStart = -1;
      this._windowFrame = 0;
      this._lastWriteBuf = null;
      this._lastWriteEnd = -1;
      this.writeContiguous = 0;
      this.writeBytes = 0;
    }

    /** writeBuffer(buffer, offset, data, dataOffset?, size?): contiguity with the previous write. */
    _noteWrite(args) {
      const buf = args[0];
      const offset = typeof args[1] === 'number' ? args[1] : 0;
      const data = args[2];
      const bytes = typeof args[4] === 'number' ? args[4] : data && typeof data.byteLength === 'number' ? data.byteLength : 0;
      if (buf === this._lastWriteBuf && offset === this._lastWriteEnd) this.writeContiguous += 1;
      this._lastWriteBuf = buf;
      this._lastWriteEnd = offset + bytes;
      this.writeBytes += bytes;
    }

    /** One wrapped call of `name`; returns true when this call was sampled. */
    note(name, args) {
      if (!this.methods.has(name)) {
        if (name !== 'queue.writeBuffer') this._lastWriteBuf = null;
        return false;
      }
      if (name === 'queue.writeBuffer') {
        if (args) this._noteWrite(args);
      } else {
        this._lastWriteBuf = null;
      }
      let slot = this.byMethod.get(name);
      if (!slot) {
        slot = { n: 0, sampled: 0, sites: new Map() };
        this.byMethod.set(name, slot);
      }
      slot.n += 1;
      if (slot.n % this.sampleEvery !== 0) return false;
      slot.sampled += 1;
      const frames = parseFrames(this._capture(), this.depth);
      const key = frames.length ? frames.join(' < ') : '<unknown>';
      const prev = slot.sites.get(key);
      if (prev !== undefined) slot.sites.set(key, prev + 1);
      else if (slot.sites.size < MAX_SITES_PER_METHOD) slot.sites.set(key, 1);
      else slot.sites.set('<other>', (slot.sites.get('<other>') || 0) + 1);
      return true;
    }

    /** True when a summary is due at time `t` (starts the window on first use). */
    due(t, frame) {
      if (this._windowStart < 0) {
        this._windowStart = t;
        this._windowFrame = frame;
        return false;
      }
      return this.summaryEveryMs > 0 && t - this._windowStart >= this.summaryEveryMs;
    }

    /** Window summary; resets the per-window counters. */
    flush(t, frame) {
      const presents = Math.max(0, frame - this._windowFrame);
      const methods = {};
      for (const [name, slot] of this.byMethod) {
        const sites = [];
        for (const [site, c] of slot.sites) sites.push([site, c]);
        sites.sort((a, b) => b[1] - a[1]);
        const top = {};
        for (let i = 0; i < sites.length && i < TOP_SITES; i += 1) {
          top[sites[i][0]] = slot.sampled ? Math.round((sites[i][1] * 1000) / slot.sampled) / 10 : 0;
        }
        methods[name] = {
          n: slot.n,
          perPresent: presents ? Math.round(slot.n / presents) : undefined,
          sampled: slot.sampled,
          sitesPct: top,
        };
      }
      const out = { windowMs: Math.round(t - this._windowStart), frame, presents, methods };
      out.writeBuffer = { contiguous: this.writeContiguous, bytes: this.writeBytes };
      this.writeContiguous = 0;
      this.writeBytes = 0;
      this.byMethod.clear();
      this._windowStart = t;
      this._windowFrame = frame;
      return out;
    }
  }

  const api = { GpuCallSiteCensus, parseFrames, DEFAULT_METHODS };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuCallSiteCensus = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
