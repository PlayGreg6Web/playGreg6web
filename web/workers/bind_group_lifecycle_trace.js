'use strict';

// Opt-in bind-group id lifecycle trace for the browser executor (#2419). Off by default: `?bgTrace=1`,
// worker option `bgTrace`.
//
// Records, per bind-group id, the worker-side events (CreateBindGroup2 ok / failed / descriptor-only,
// DestroyResource, worker budget eviction or resource prune, rebuild on bind) with the frame they
// happened in. A SetBindGroup2 that names an id the worker does not hold is classified by that id's
// history:
//   not_created_yet  - no create seen and the id is above every id created so far (create ordered later)
//   never_created    - no create seen, id below the created high-water (create dropped or on another path)
//   destroyed        - the runtime's DestroyResource came before the set
//   worker_evicted / worker_pruned - our worker budget dropped it and the rebuild on bind failed
//   create_failed / descriptor_only - the create packet failed validation / built no GPUBindGroup
// Counts go to `summary()`; the first unknown ids and a periodic summary are logged as `[bg_trace]` lines.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6BindGroupLifecycleTrace) and Node CommonJS.
(function initPlayGta6BindGroupLifecycleTrace(root) {
  const EV = Object.freeze({
    CREATE_OK: 1,
    CREATE_FAIL: 2,
    CREATE_DESCRIPTOR_ONLY: 3,
    DESTROY: 4,
    WORKER_EVICT: 5,
    WORKER_PRUNE: 6,
    REBUILD_OK: 7,
    REBUILD_FAIL: 8,
    SET_UNKNOWN: 9,
  });
  const EV_NAMES = [
    '',
    'create',
    'create_fail',
    'create_descriptor_only',
    'destroy',
    'worker_evict',
    'worker_prune',
    'rebuild',
    'rebuild_fail',
    'set_unknown',
  ];
  const CAUSE_BY_EVENT = [
    'never_created',
    'live_but_missing',
    'create_failed',
    'descriptor_only',
    'destroyed',
    'worker_evicted',
    'worker_pruned',
  ];
  const HISTORY = 6;
  const DEFAULT_MAX_IDS = 262144;
  const DEFAULT_LOG_UNKNOWN = 16;
  const DEFAULT_SUMMARY_EVERY_FRAMES = 600;
  // Also on wall time: at world load the title presents ~1 frame/s.
  const DEFAULT_SUMMARY_EVERY_MS = 30000;
  const MAX_UNKNOWN_IDS = 4096;
  const TOP_UNKNOWN_IDS = 8;
  const MAX_CREATE_FAIL_REASONS = 32;

  function isEnabled(value) {
    return value === true || value === 1 || value === '1' || value === 'true';
  }

  function frameOf(processor) {
    return processor && typeof processor.frameCount === 'number' ? processor.frameCount : 0;
  }

  function frameDeltaBucket(d) {
    if (d <= 0) return 'same_frame';
    if (d === 1) return '1';
    if (d <= 10) return '2_10';
    if (d <= 100) return '11_100';
    return 'over_100';
  }

  class BindGroupLifecycleTrace {
    constructor(options = {}) {
      this.maxIds = Number.isInteger(options.maxIds) && options.maxIds > 0 ? options.maxIds : DEFAULT_MAX_IDS;
      this.logUnknown = Number.isInteger(options.logUnknown) ? options.logUnknown : DEFAULT_LOG_UNKNOWN;
      this.summaryEveryFrames = Number.isInteger(options.summaryEveryFrames)
        ? options.summaryEveryFrames
        : DEFAULT_SUMMARY_EVERY_FRAMES;
      this.summaryEveryMs = Number.isInteger(options.summaryEveryMs) ? options.summaryEveryMs : DEFAULT_SUMMARY_EVERY_MS;
      this._now = typeof options.now === 'function' ? options.now : () => Date.now();
      this._log = typeof options.log === 'function' ? options.log : null;
      // id -> unknown sets, for the ids sets hit most (bounded).
      this._unknownIds = new Map();
      // id -> { cause event (last create/destroy/evict), its frame, history [ev, frame, ...], unknown sets }
      this._ids = new Map();
      this.maxCreatedId = 0;
      this.events = new Array(EV_NAMES.length).fill(0);
      this.unknownSets = 0;
      this.unknownByCause = Object.create(null);
      this.unknownIdsByCause = Object.create(null);
      this.destroyedSetDelay = Object.create(null);
      this.createdAfterUnknown = 0;
      this.createFailReasons = Object.create(null);
      this._createFailReasonCount = 0;
      this.trimmed = 0;
      this._logged = 0;
      this._lastSummaryFrame = 0;
      this._lastSummaryMs = this._now();
    }

    _state(id, create) {
      let s = this._ids.get(id);
      if (!s && create) {
        if (this._ids.size >= this.maxIds) this._trim();
        s = { kind: 0, kindFrame: 0, history: [], unknown: 0, cause: null };
        this._ids.set(id, s);
      }
      return s || null;
    }

    _trim() {
      // Oldest tenth first (Map keeps insertion order, ids are allocated ascending).
      let drop = Math.max(1, this.maxIds >> 3);
      for (const id of this._ids.keys()) {
        if (drop-- <= 0) break;
        this._ids.delete(id);
        this.trimmed += 1;
      }
    }

    _note(s, ev, frame) {
      this.events[ev] += 1;
      s.history.push(ev, frame);
      if (s.history.length > HISTORY * 2) s.history.splice(0, 2);
    }

    _record(id, ev, processor, makeState) {
      if (!(id > 0)) return null;
      const s = this._state(id, makeState);
      if (!s) return null;
      const frame = frameOf(processor);
      this._note(s, ev, frame);
      return s;
    }

    /**
     * After a CreateBindGroup2 packet: `ok` false = the packet failed (`error`: its packet error);
     * `live` = a GPUBindGroup exists.
     */
    noteCreate(id, ok, live, processor, error) {
      const ev = !ok ? EV.CREATE_FAIL : live ? EV.CREATE_OK : EV.CREATE_DESCRIPTOR_ONLY;
      if (!ok) this._countCreateFailReason(error);
      const s = this._record(id, ev, processor, true);
      if (!s) return;
      if (s.unknown > 0 && ev === EV.CREATE_OK) this.createdAfterUnknown += 1;
      s.kind = ev;
      s.kindFrame = frameOf(processor);
      s.cause = null;
      if (id > this.maxCreatedId) this.maxCreatedId = id;
    }

    /** DestroyResource for an id the trace saw created (other resource ids are ignored). */
    noteDestroy(id, processor) {
      const s = this._record(id, EV.DESTROY, processor, false);
      if (!s) return;
      s.kind = EV.DESTROY;
      s.kindFrame = frameOf(processor);
    }

    /** Worker budget dropped the live GPUBindGroup (`pruned`: a resource it binds was destroyed). */
    noteWorkerEvict(id, pruned, processor) {
      const ev = pruned ? EV.WORKER_PRUNE : EV.WORKER_EVICT;
      const s = this._record(id, ev, processor, false);
      if (!s) return;
      s.kind = ev;
      s.kindFrame = frameOf(processor);
    }

    noteRebuild(id, ok, processor) {
      this._record(id, ok ? EV.REBUILD_OK : EV.REBUILD_FAIL, processor, false);
    }

    /** SetBindGroup2 named `id` and the worker holds no bind group for it. Returns the cause. */
    noteUnknown(id, processor) {
      const frame = frameOf(processor);
      this.unknownSets += 1;
      this.events[EV.SET_UNKNOWN] += 1;
      let s = this._ids.get(id) || null;
      let cause;
      if (s && s.cause) {
        cause = s.cause;
      } else {
        if (!s || s.kind === 0) {
          cause = id > this.maxCreatedId ? 'not_created_yet' : 'never_created';
        } else {
          cause = CAUSE_BY_EVENT[s.kind] || 'unknown';
        }
        if (!s) s = this._state(id, true);
        s.cause = cause;
        this.unknownIdsByCause[cause] = (this.unknownIdsByCause[cause] || 0) + 1;
        if (cause === 'destroyed') {
          const b = frameDeltaBucket(frame - s.kindFrame);
          this.destroyedSetDelay[b] = (this.destroyedSetDelay[b] || 0) + 1;
        }
        if (this._logged < this.logUnknown) {
          this._logged += 1;
          this._emit({
            unknown: id,
            cause,
            frame,
            maxCreatedId: this.maxCreatedId,
            history: this._historyNames(s),
          });
        }
      }
      s.unknown += 1;
      if (this._unknownIds.has(id) || this._unknownIds.size < MAX_UNKNOWN_IDS) {
        this._unknownIds.set(id, (this._unknownIds.get(id) || 0) + 1);
      }
      s.history.push(EV.SET_UNKNOWN, frame);
      if (s.history.length > HISTORY * 2) s.history.splice(0, 2);
      this.unknownByCause[cause] = (this.unknownByCause[cause] || 0) + 1;
      return cause;
    }

    /** Called once per presented frame; logs the summary every `summaryEveryFrames` or `summaryEveryMs`. */
    noteFrame(processor) {
      if (this.summaryEveryFrames <= 0) return;
      const frame = frameOf(processor);
      const now = this._now();
      if (
        frame - this._lastSummaryFrame < this.summaryEveryFrames &&
        (this.summaryEveryMs <= 0 || now - this._lastSummaryMs < this.summaryEveryMs)
      ) {
        return;
      }
      this._lastSummaryFrame = frame;
      this._lastSummaryMs = now;
      if (this.unknownSets > 0 || this.events[EV.CREATE_OK] > 0) this._emit({ summary: this.summary(), frame });
    }

    _countCreateFailReason(error) {
      // Ids and numbers folded out so one message shape is one key.
      const key = typeof error === 'string' && error ? error.replace(/[0-9]+/g, 'N').slice(0, 160) : 'unknown';
      if (this.createFailReasons[key] === undefined) {
        if (this._createFailReasonCount >= MAX_CREATE_FAIL_REASONS) {
          this.createFailReasons.other = (this.createFailReasons.other || 0) + 1;
          return;
        }
        this._createFailReasonCount += 1;
        this.createFailReasons[key] = 0;
      }
      this.createFailReasons[key] += 1;
    }

    _topUnknownIds() {
      const top = [];
      for (const [id, sets] of this._unknownIds) top.push([id, sets]);
      top.sort((a, b) => b[1] - a[1]);
      return top.slice(0, TOP_UNKNOWN_IDS).map(([id, sets]) => {
        const s = this._ids.get(id);
        return { id, sets, cause: s ? s.cause : null };
      });
    }

    _historyNames(s) {
      const out = [];
      for (let i = 0; i + 1 < s.history.length; i += 2) out.push(`${EV_NAMES[s.history[i]]}@${s.history[i + 1]}`);
      return out;
    }

    summary() {
      const events = {};
      for (let i = 1; i < EV_NAMES.length; i += 1) events[EV_NAMES[i]] = this.events[i];
      return {
        unknownSets: this.unknownSets,
        unknownByCause: { ...this.unknownByCause },
        unknownIdsByCause: { ...this.unknownIdsByCause },
        destroyedSetDelayFrames: { ...this.destroyedSetDelay },
        createdAfterUnknown: this.createdAfterUnknown,
        createFailReasons: { ...this.createFailReasons },
        topUnknownIds: this._topUnknownIds(),
        maxCreatedId: this.maxCreatedId,
        trackedIds: this._ids.size,
        trimmedIds: this.trimmed,
        events,
      };
    }

    _emit(obj) {
      const line = `[bg_trace] ${JSON.stringify(obj)}`;
      try {
        if (this._log) this._log(line);
        else if (typeof console !== 'undefined') console.warn(line);
      } catch (_) {
        // Diagnostics never throw into the packet loop.
      }
    }
  }

  /** Worker init: installs the trace as `processor._bgTrace` when the `bgTrace` option is on. */
  function installIfEnabled(processor, value, options) {
    if (!processor || !isEnabled(value)) return null;
    const trace = new BindGroupLifecycleTrace(options || {});
    processor._bgTrace = trace;
    return trace;
  }

  const api = { EV, BindGroupLifecycleTrace, installIfEnabled, isEnabled };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6BindGroupLifecycleTrace = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
