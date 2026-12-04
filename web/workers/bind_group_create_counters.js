'use strict';

// Zero-alloc per-site counters for device.createBindGroup() attribution (#2419 / #3091).
// Tracks every worker-side GPUBindGroup creation site in fixed Uint32Arrays keyed by GPUDevice
// (with a 1-slot fast-path cache) so live Chrome runs can report exact per-site churn with
// zero per-call heap allocations.
//
// UMD dual-compatible: classic Web Workers (importScripts -> globalThis.PlayGta6BindGroupCreateCounters)
// and Node CommonJS (module.exports).
(function initPlayGta6BindGroupCreateCounters(root) {
  if (root && typeof root === 'object' && root.PlayGta6BindGroupCreateCounters) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6BindGroupCreateCounters;
    }
    return;
  }

  const SITE_NAMES = Object.freeze([
    'v2_packet',
    'v2_budget_replay',
    'v2_stale_replay',
    'v2_dummy_fallback',
    'auto_remap_g0',
    'auto_remap_g0_dyn',
    'auto_remap_g0_nonlive',
    'auto_remap_g13',
    'auto_remap_g13_dyn',
    'auto_remap_fallback',
    'presentx_plane',
    'stale_rebuild',
    'budget_rebuild',
    'pass_alias_resolve',
    'pass_alias_merge',
    'tex_twin_3d',
    'tex_twin_color',
    'tex_twin_depth',
    'v1_create',
    'fallback_spec',
    'helper_misc',
  ]);

  const SITE = Object.freeze({
    V2_PACKET: 0,
    V2_BUDGET_REPLAY: 1,
    V2_STALE_REPLAY: 2,
    V2_DUMMY_FALLBACK: 3,
    AUTO_REMAP_G0: 4,
    AUTO_REMAP_G0_DYN: 5,
    AUTO_REMAP_G0_NONLIVE: 6,
    AUTO_REMAP_G13: 7,
    AUTO_REMAP_G13_DYN: 8,
    AUTO_REMAP_FALLBACK: 9,
    PRESENTX_PLANE: 10,
    STALE_REBUILD: 11,
    BUDGET_REBUILD: 12,
    PASS_ALIAS_RESOLVE: 13,
    PASS_ALIAS_MERGE: 14,
    TEX_TWIN_3D: 15,
    TEX_TWIN_COLOR: 16,
    TEX_TWIN_DEPTH: 17,
    V1_CREATE: 18,
    FALLBACK_SPEC: 19,
    HELPER_MISC: 20,
  });

  const SITE_COUNT = SITE_NAMES.length;
  const REPLAY_CTX_NONE = 0;
  const REPLAY_CTX_BUDGET = 1;
  const REPLAY_CTX_STALE = 2;

  class BindGroupCreateCounters {
    constructor() {
      this._totals = new Uint32Array(SITE_COUNT);
      this._window = new Uint32Array(SITE_COUNT);
      this._replayContext = REPLAY_CTX_NONE;
      this._totalAll = 0;
      this._windowAll = 0;
    }

    bump(siteId) {
      if (siteId >= 0 && siteId < SITE_COUNT) {
        this._totals[siteId] += 1;
        this._window[siteId] += 1;
        this._totalAll += 1;
        this._windowAll += 1;
      }
    }

    bumpV2Create() {
      const ctx = this._replayContext;
      const siteId =
        ctx === REPLAY_CTX_BUDGET
          ? SITE.V2_BUDGET_REPLAY
          : ctx === REPLAY_CTX_STALE
            ? SITE.V2_STALE_REPLAY
            : SITE.V2_PACKET;
      this.bump(siteId);
    }

    setReplayContext(ctx) {
      const prev = this._replayContext;
      this._replayContext = ctx | 0;
      return prev;
    }

    snapshotWindowAndReset() {
      const sites = {};
      let sum = 0;
      for (let i = 0; i < SITE_COUNT; i += 1) {
        const n = this._window[i];
        if (n > 0) {
          sites[SITE_NAMES[i]] = n;
          sum += n;
          this._window[i] = 0;
        }
      }
      this._windowAll = 0;
      return { total: sum, sites };
    }

    snapshotTotals() {
      const sites = {};
      for (let i = 0; i < SITE_COUNT; i += 1) {
        const n = this._totals[i];
        if (n > 0) {
          sites[SITE_NAMES[i]] = n;
        }
      }
      return { total: this._totalAll, sites };
    }

    reset() {
      this._totals.fill(0);
      this._window.fill(0);
      this._replayContext = REPLAY_CTX_NONE;
      this._totalAll = 0;
      this._windowAll = 0;
    }
  }

  const _byDevice = new WeakMap();
  let _lastDevice = null;
  let _lastCounters = null;

  function getForDevice(device) {
    if (!device || typeof device !== 'object') return null;
    if (device === _lastDevice) return _lastCounters;
    let c = _byDevice.get(device);
    if (!c) {
      c = new BindGroupCreateCounters();
      _byDevice.set(device, c);
    }
    _lastDevice = device;
    _lastCounters = c;
    return c;
  }

  function bump(device, siteId) {
    const c = getForDevice(device);
    if (c) c.bump(siteId);
  }

  function bumpV2Create(device) {
    const c = getForDevice(device);
    if (c) c.bumpV2Create();
  }

  function setReplayContext(device, ctx) {
    const c = getForDevice(device);
    return c ? c.setReplayContext(ctx) : REPLAY_CTX_NONE;
  }

  const api = Object.freeze({
    SITE,
    SITE_NAMES,
    SITE_COUNT,
    REPLAY_CTX_NONE,
    REPLAY_CTX_BUDGET,
    REPLAY_CTX_STALE,
    BindGroupCreateCounters,
    getForDevice,
    bump,
    bumpV2Create,
    setReplayContext,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6BindGroupCreateCounters = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
