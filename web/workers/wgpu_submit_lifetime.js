// Submit-lifetime guard for GPUTexture.destroy() in the browser WebGPU worker (#2419).
//
// WebGPU rejects a whole queue.submit() ("Destroyed texture ... used in a submit") when any texture
// referenced by its command buffers was destroyed before the submit, which drops the frame's work.
// The worker records a frame's passes (bind groups, attachments, copies) into pass commands and a
// pending upload encoder and submits them only at Present, but several retire paths can call
// texture.destroy() in between: the 128 MiB proactive async deferred-destroy flush takes its
// onSubmittedWorkDone() fence *before* the frame's submit, so that fence can resolve (and destroy)
// while the frame that still references the texture is being recorded; direct destroys in packet
// codecs and caches do the same. Destroying after the referencing submit is legal (the GPU keeps
// the memory until its work completes), so this guard defers every destroy issued while the
// processor holds unsubmitted work and replays it right after the frame is submitted.
//
// The guard patches GPUTexture.prototype.destroy once per worker and forwards to the active guard.
// Textures it destroys get the label `pg6:destroyed` (`pg6:destroyed-deferred` when they were held
// back), so a later "Destroyed texture" validation warning names the path class: a labelled texture
// was destroyed through the guard while idle (a stale reference reused in a later frame), an
// unlabelled one bypassed it. Deferral call sites are sampled into getStats().topDeferCallers.
//
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuSubmitLifetime,
// idempotent double-load safe) and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuSubmitLifetime) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuSubmitLifetime;
    }
    return;
  }

  const HOOK_KEY = '__pg6SubmitLifetimeRawDestroy';
  const LABEL_DESTROYED = 'pg6:destroyed';
  const LABEL_DESTROYED_DEFERRED = 'pg6:destroyed-deferred';
  // Caller sampling: the first deferrals, then one in STACK_SAMPLE_EVERY (stack capture is not free).
  const STACK_SAMPLE_FIRST = 64;
  const STACK_SAMPLE_EVERY = 256;
  const MAX_CALLER_KEYS = 32;
  const LOG_INTERVAL_MS = 10000;

  let activeGuard = null;

  // First stack frame outside this module and the hook, reduced to a function name and file
  // basename (no host paths or URLs).
  function callerTag(stack) {
    if (typeof stack !== 'string') return 'unknown';
    const lines = stack.split('\n');
    for (let i = 1; i < lines.length; i += 1) {
      const line = lines[i];
      if (line.indexOf('wgpu_submit_lifetime.js') !== -1) continue;
      const m = /at\s+(?:(\S+)\s+\()?(?:.*[/\\])?([^/\\:()\s]+):(\d+)/.exec(line);
      if (m) return `${m[1] || '<anon>'}@${m[2]}:${m[3]}`;
    }
    return 'unknown';
  }

  class SubmitLifetimeGuard {
    /**
     * @param {() => boolean} isWorkPending true while recorded but not yet submitted work exists
     * @param {{ log?: (msg: string) => void, now?: () => number, sampleCallers?: boolean }} [options]
     */
    constructor(isWorkPending, options = {}) {
      this._isWorkPending = typeof isWorkPending === 'function' ? isWorkPending : () => false;
      this._log = typeof options.log === 'function' ? options.log : null;
      this._now = typeof options.now === 'function' ? options.now : () => Date.now();
      this._sampleCallers = options.sampleCallers !== false;
      this._pending = [];
      this._pendingSet = new Set();
      this._rawDestroy = null;
      this._callers = new Map();
      this._lastLogMs = 0;
      this._lastLoggedDeferred = 0;
      this.deferred = 0;
      this.deferredDestroyed = 0;
      this.immediate = 0;
      this.flushes = 0;
      this.maxPending = 0;
    }

    get pendingCount() {
      return this._pending.length;
    }

    _workPending() {
      try {
        return Boolean(this._isWorkPending());
      } catch (_) {
        return false;
      }
    }

    _destroyNow(resource, deferred) {
      if (!resource.label) {
        try {
          resource.label = deferred ? LABEL_DESTROYED_DEFERRED : LABEL_DESTROYED;
        } catch (_) {
          // Labels are diagnostics only.
        }
      }
      try {
        this._rawDestroy.call(resource);
      } catch (_) {
        // Destroying on a lost or torn-down device is safe to ignore.
      }
    }

    _noteCaller() {
      if (!this._sampleCallers) return;
      const n = this.deferred;
      if (n > STACK_SAMPLE_FIRST && n % STACK_SAMPLE_EVERY !== 0) return;
      const tag = callerTag(new Error().stack);
      if (this._callers.has(tag) || this._callers.size < MAX_CALLER_KEYS) {
        this._callers.set(tag, (this._callers.get(tag) || 0) + 1);
      }
    }

    /** Destroy `resource` now when no unsubmitted work exists, else after the next idle flush. */
    destroy(resource) {
      if (!resource || this._rawDestroy === null) return;
      if (this._pendingSet.has(resource)) return;
      if (!this._workPending()) {
        this.flushIfIdle();
        this.immediate += 1;
        this._destroyNow(resource, false);
        return;
      }
      this._pendingSet.add(resource);
      this._pending.push(resource);
      this.deferred += 1;
      if (this._pending.length > this.maxPending) this.maxPending = this._pending.length;
      this._noteCaller();
    }

    /** Destroy every held-back resource once the processor has submitted all recorded work. */
    flushIfIdle() {
      if (this._pending.length === 0 || this._workPending()) return 0;
      return this.flushAll();
    }

    /** Destroy every held-back resource unconditionally (teardown / device loss). */
    flushAll() {
      const batch = this._pending;
      if (batch.length === 0) return 0;
      this._pending = [];
      this._pendingSet.clear();
      for (let i = 0; i < batch.length; i += 1) {
        this._destroyNow(batch[i], true);
      }
      this.deferredDestroyed += batch.length;
      this.flushes += 1;
      this._maybeLog();
      return batch.length;
    }

    _maybeLog() {
      if (this._log === null || this.deferred === this._lastLoggedDeferred) return;
      const now = this._now();
      if (now - this._lastLogMs < LOG_INTERVAL_MS) return;
      this._lastLogMs = now;
      this._lastLoggedDeferred = this.deferred;
      const s = this.getStats();
      const top = s.topDeferCallers.map((c) => `${c.caller}=${c.count}`).join(',');
      this._log(
        `[submit_lifetime] deferred=${s.deferred} immediate=${s.immediate} flushes=${s.flushes} ` +
          `maxPending=${s.maxPending} callers{${top}}`
      );
    }

    getStats() {
      const topDeferCallers = Array.from(this._callers, ([caller, count]) => ({ caller, count }))
        .sort((a, b) => b.count - a.count)
        .slice(0, 8);
      return {
        deferred: this.deferred,
        deferredDestroyed: this.deferredDestroyed,
        immediate: this.immediate,
        flushes: this.flushes,
        pending: this._pending.length,
        maxPending: this.maxPending,
        topDeferCallers,
      };
    }

    /** Route `proto.destroy` (GPUTexture.prototype by default) through this guard. */
    install(proto) {
      if (!proto || typeof proto.destroy !== 'function') return false;
      if (!Object.prototype.hasOwnProperty.call(proto, HOOK_KEY)) {
        const raw = proto.destroy;
        Object.defineProperty(proto, HOOK_KEY, { value: raw, configurable: true });
        proto.destroy = function pg6SubmitLifetimeDestroy() {
          const guard = activeGuard;
          if (guard !== null && guard._rawDestroy === raw) {
            guard.destroy(this);
            return undefined;
          }
          return raw.call(this);
        };
      }
      this._rawDestroy = proto[HOOK_KEY];
      activeGuard = this;
      return true;
    }

    /** Stop routing destroys through this guard and release everything it still holds. */
    detach() {
      this.flushAll();
      if (activeGuard === this) activeGuard = null;
    }
  }

  function defaultTexturePrototype() {
    const T = globalScope && globalScope.GPUTexture;
    return typeof T === 'function' && T.prototype ? T.prototype : null;
  }

  function processorHasUnsubmittedWork(processor) {
    if (processor._destroyed || processor._deviceLost || processor._deviceRecovering) return false;
    // Recorded-but-unsubmitted work: the upload encoder, the frame's pass commands (bind groups,
    // attachments), and the encoder of a Present that is being encoded right now.
    if (processor._pendingEncoder) return true;
    const cmds = processor._passCommands;
    if (Array.isArray(cmds) && cmds.length > 0) return true;
    const ps = processor._presentState;
    return Boolean(ps && ps.encoder);
  }

  /**
   * Install (once) and return the processor's guard, or null where GPUTexture is unavailable.
   * Re-activates the processor's guard if another processor in the same worker took over.
   */
  function ensureSubmitLifetimeGuard(processor, proto = defaultTexturePrototype()) {
    if (!processor || typeof processor !== 'object') return null;
    let guard = processor._submitLifetimeGuard || null;
    if (guard !== null) {
      if (activeGuard !== guard) guard.install(proto);
      return guard;
    }
    if (!proto) return null;
    const log =
      typeof console !== 'undefined' && typeof console.info === 'function'
        ? (msg) => console.info(msg)
        : null;
    guard = new SubmitLifetimeGuard(() => processorHasUnsubmittedWork(processor), { log });
    if (!guard.install(proto)) return null;
    processor._submitLifetimeGuard = guard;
    return guard;
  }

  /** Destroy textures held back for the processor once its recorded work has been submitted. */
  function flushSubmitLifetimeGuard(processor) {
    const guard = processor ? processor._submitLifetimeGuard : null;
    return guard ? guard.flushIfIdle() : 0;
  }

  const exportedApi = Object.freeze({
    SubmitLifetimeGuard,
    ensureSubmitLifetimeGuard,
    flushSubmitLifetimeGuard,
    callerTag,
    LABEL_DESTROYED,
    LABEL_DESTROYED_DEFERRED,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuSubmitLifetime = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
