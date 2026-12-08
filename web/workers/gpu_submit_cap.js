'use strict';

// Submit-size cap for the browser executor (#2419). On by default at 8 dispatches per queue.submit
// (every boot study ran `?submitCap=8`); `?submitCap=N` (N = 1..64 compute dispatches) overrides it,
// `?submitCap=0` (worker option `submitCap: 0`) keeps the dispatcher's own limits,
// `run_browser_boot.py --submit-cap N`. Not applied by default while `?gpuBreadcrumbs` sets its own split.
//
// The pass dispatcher already cuts a frame into mid-frame submits at pass boundaries (defaults: 64
// dispatches / 32 passes / 128 draws, 64 dispatches per compute pass). This only lowers those limits,
// without the bookkeeping of gpu_submit_breadcrumbs.js (no completion callbacks, no indirect-argument
// copies), so a run can tell "smaller submits avoid the DXGI_ERROR_DEVICE_HUNG device loss" apart from
// "the breadcrumb side effects avoid it". Passes and draws scale with N: ceil(N / 2) and 8 * N, both
// clamped to the defaults, so N = 8 gives the same 8 / 4 / 64 split as `?gpuBreadcrumbs=8`.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuSubmitCap) and Node CommonJS.
(function initPlayGta6GpuSubmitCap(root) {
  const MAX_DISPATCHES_PER_SUBMIT = 64;
  const MAX_PASSES_PER_SUBMIT = 32;
  const MAX_DRAWS_PER_SUBMIT = 128;
  const DEFAULT_SUBMIT_CAP = 8;

  /** `submitCap` option / query value -> dispatches per submit (1..64), or 0 when off. */
  function resolveSubmitCap(value) {
    const n = typeof value === 'string' && /^\d{1,3}$/.test(value) ? Number(value) : value;
    if (typeof n !== 'number' || !Number.isInteger(n) || n <= 0) return 0;
    return Math.min(n, MAX_DISPATCHES_PER_SUBMIT);
  }

  /** Limits the pass dispatcher applies for a cap of `dispatches`. */
  function limitsFor(dispatches) {
    return {
      dispatches,
      passes: Math.min(MAX_PASSES_PER_SUBMIT, Math.ceil(dispatches / 2)),
      draws: Math.min(MAX_DRAWS_PER_SUBMIT, 8 * dispatches),
    };
  }

  /** Applies the cap to `processor` (unset = DEFAULT_SUBMIT_CAP, 0 = off); returns the limits, or null when off. */
  function installIfEnabled(processor, value) {
    if (!processor || typeof processor !== 'object') return null;
    if (value === undefined || value === null) {
      if (processor._gpuBreadcrumbs) return null;
      value = DEFAULT_SUBMIT_CAP;
    }
    const dispatches = resolveSubmitCap(value);
    if (dispatches <= 0) return null;
    const limits = limitsFor(dispatches);
    processor._submitChunkMaxDispatches = limits.dispatches;
    processor._maxDispatchesPerComputePass = limits.dispatches;
    processor._submitChunkMaxPasses = limits.passes;
    processor._submitChunkMaxDraws = limits.draws;
    return limits;
  }

  const api = { DEFAULT_SUBMIT_CAP, resolveSubmitCap, limitsFor, installIfEnabled };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuSubmitCap = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
