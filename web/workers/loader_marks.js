'use strict';

// Loader phase timing marks (#2419): wasm fetch / compile / instantiate, pthread pool spawn / ready,
// first guest thread start. Marks are plain `performance.now()` reads stored in a bounded array
// (epoch-based, so the page can place worker marks on its own timeline) and flushed to the page as one
// `{ type: 'loader-marks' }` message when a phase-ending mark (FLUSH_ON) lands; no timers. The page exposes them as
// `window.__playgta6LoaderMarks`; `tools/run_browser_boot.py` folds them into boot-report.json.
//
// Dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_marks.js')` -> `globalThis.PlayGta6LoaderMarks`) and Node.js CommonJS.

(function initPlayGta6LoaderMarks(root) {
  const MAX_MARKS = 256;
  const FLUSH_ON = new Set([
    'wasm.compile_end',
    'runtime_wasm.instantiate_end',
    'runtime_module.create_end',
    'pthread.all_ready',
    'pthread.first_run_delivered',
  ]);
  const MESSAGE_TYPE = 'loader-marks';

  let marks = [];
  let send = null;

  function epochNowMs() {
    const perf = typeof performance !== 'undefined' ? performance : null;
    if (perf && typeof perf.now === 'function' && Number.isFinite(perf.timeOrigin)) {
      return perf.timeOrigin + perf.now();
    }
    return Date.now();
  }

  function clean(detail) {
    const out = {};
    if (!detail || typeof detail !== 'object') return out;
    for (const key of Object.keys(detail)) {
      const v = detail[key];
      if (typeof v === 'number' && Number.isFinite(v)) out[key] = v;
      else if (typeof v === 'boolean') out[key] = v;
      else if (typeof v === 'string') out[key] = v.length > 64 ? v.slice(0, 64) : v;
    }
    return out;
  }

  function flush() {
    if (typeof send !== 'function' || marks.length === 0) return false;
    try {
      send({ type: MESSAGE_TYPE, marks: marks.slice() });
      return true;
    } catch {
      return false;
    }
  }

  /** Records `name` at the current time (epoch ms). Names are `<group>.<event>`; `detail` is flat numbers/strings. */
  function mark(name, detail) {
    if (typeof name !== 'string' || name.length === 0) return;
    if (marks.length >= MAX_MARKS) return;
    const entry = clean(detail);
    entry.n = name;
    entry.t = Math.round(epochNowMs() * 10) / 10;
    marks.push(entry);
    if (FLUSH_ON.has(name)) flush();
  }

  /** Same as `mark`, but a no-op when `name` was already recorded (first-occurrence marks). */
  function markOnce(name, detail) {
    for (let i = 0; i < marks.length; i += 1) {
      if (marks[i].n === name) return;
    }
    mark(name, detail);
  }

  function configure(options) {
    send = options && typeof options.send === 'function' ? options.send : null;
  }

  function getMarks() {
    return marks.slice();
  }

  function reset() {
    marks = [];
  }

  const api = { MESSAGE_TYPE, mark, markOnce, configure, flush, getMarks, reset };
  if (root) root.PlayGta6LoaderMarks = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
