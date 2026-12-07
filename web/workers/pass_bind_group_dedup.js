'use strict';

// Per-encoder setBindGroup dedup for the WebGPU worker (#2419). On by default; `?bgFastPath=0`
// (worker option `bgFastPath: false`) installs the wrapper in count-only mode.
//
// In game the worker issues ~30k setBindGroup calls per present, most of them at flushPresent and
// after pass splits, through several call paths that each keep their own (partial) tracking. This
// wraps GPURenderPassEncoder / GPUComputePassEncoder.prototype.setBindGroup once per global and
// skips a call when the same encoder already has the same group with the same dynamic offsets in
// that slot. A WebGPU pass keeps its bind groups across setPipeline, so an identical call is a
// no-op; a new pass is a new encoder object, so the tracking resets on every pass by construction.
// One tracked encoder per interface (zero allocation per pass); switching between two open passes
// just resets the tracking and issues the call.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PassBindGroupDedup) and Node CommonJS.
(function initPlayGta6PassBindGroupDedup(root) {
  const MAX_SLOTS = 8;
  // Dynamic offsets per slot that are compared; a longer list is always issued.
  const MAX_DYN = 16;
  const INTERFACES = ['GPURenderPassEncoder', 'GPUComputePassEncoder'];
  const WRAPPED = typeof Symbol === 'function' ? Symbol.for('playgta6.passBindGroupDedup') : '__passBgDedup';

  // Cumulative counters (all encoders); readers take deltas.
  const stats = { issued: 0, skipped: 0 };

  class EncoderBindState {
    constructor() {
      this.pass = null;
      this.mask = 0;
      this.groups = new Array(MAX_SLOTS).fill(null);
      this.dynLen = new Int32Array(MAX_SLOTS);
      this.dyn = new Uint32Array(MAX_SLOTS * MAX_DYN);
    }

    reset(pass) {
      this.pass = pass;
      if (this.mask !== 0) {
        this.groups.fill(null);
        this.mask = 0;
      }
    }

    /** True when `pass` already holds `group` in `slot` with the same `len` offsets from `start`. */
    matches(pass, slot, group, offsets, start, len) {
      if (this.pass !== pass) this.reset(pass);
      if (slot < 0 || slot >= MAX_SLOTS || (slot | 0) !== slot || len < 0 || len > MAX_DYN) return false;
      if ((this.mask & (1 << slot)) === 0 || this.groups[slot] !== group || this.dynLen[slot] !== len) {
        return false;
      }
      const base = slot * MAX_DYN;
      for (let i = 0; i < len; i += 1) {
        if (this.dyn[base + i] !== offsets[start + i] >>> 0) return false;
      }
      return true;
    }

    /** Records a bind the encoder accepted; `len < 0` (not comparable) forgets the slot. */
    record(slot, group, offsets, start, len) {
      if (slot < 0 || slot >= MAX_SLOTS || (slot | 0) !== slot) return;
      const bit = 1 << slot;
      if (len < 0 || len > MAX_DYN) {
        this.mask &= ~bit;
        this.groups[slot] = null;
        return;
      }
      this.mask |= bit;
      this.groups[slot] = group;
      this.dynLen[slot] = len;
      const base = slot * MAX_DYN;
      for (let i = 0; i < len; i += 1) this.dyn[base + i] = offsets[start + i] >>> 0;
    }
  }

  // Offsets length for the (offsets), (offsets, start, len) and (no offsets) forms; -1 = not comparable.
  function offsetsLength(offsets, start, len) {
    if (offsets === undefined || offsets === null) return 0;
    if (start !== undefined) {
      return typeof len === 'number' && typeof start === 'number' ? len : -1;
    }
    return typeof offsets.length === 'number' ? offsets.length : -1;
  }

  function wrapInterface(proto, dedup) {
    const orig = proto.setBindGroup;
    if (typeof orig !== 'function' || orig[WRAPPED]) return false;
    const state = new EncoderBindState();
    const wrapped = function setBindGroup(index, bindGroup, offsets, start, len) {
      const n = dedup ? offsetsLength(offsets, start, len) : -1;
      const from = start === undefined ? 0 : start;
      if (n >= 0 && state.matches(this, index, bindGroup, offsets, from, n)) {
        stats.skipped += 1;
        return undefined;
      }
      stats.issued += 1;
      let res;
      if (offsets === undefined) res = orig.call(this, index, bindGroup);
      else if (start === undefined) res = orig.call(this, index, bindGroup, offsets);
      else res = orig.call(this, index, bindGroup, offsets, start, len);
      // Recorded only after the encoder accepted the call: a throwing call is never skipped later.
      if (dedup) {
        if (state.pass !== this) state.reset(this);
        state.record(index, bindGroup, offsets, from, n);
      }
      return res;
    };
    try {
      Object.defineProperty(wrapped, WRAPPED, { value: orig });
      Object.defineProperty(wrapped, 'length', { value: orig.length });
    } catch (_) {
      // Frozen function objects only lose the marker.
    }
    proto.setBindGroup = wrapped;
    return true;
  }

  /**
   * Worker init: wraps the pass encoder prototypes of `scope` (default globalThis) once.
   * `enabled === false` counts calls without skipping any. Returns the number of wrapped interfaces.
   */
  function install(enabled, scope) {
    const g = scope || (typeof globalThis !== 'undefined' ? globalThis : null);
    if (!g) return 0;
    const dedup = enabled !== false && enabled !== 0 && enabled !== '0';
    let n = 0;
    for (let i = 0; i < INTERFACES.length; i += 1) {
      const ctor = g[INTERFACES[i]];
      if (ctor && ctor.prototype && wrapInterface(ctor.prototype, dedup)) n += 1;
    }
    return n;
  }

  const api = { install, stats, EncoderBindState, wrapInterface, MAX_SLOTS, MAX_DYN };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PassBindGroupDedup = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
