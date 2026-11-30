// Cohesive lifecycle helpers for main-thread WebAudio (`web/audio/audio_engine.js`):
// - CancellableTimerTracker: deterministic timeout registry preventing leaked retry timers on destroy().
// - VisibilityAudioController: tab `visibilitychange` suspend/resume without losing ring sync or leaking listeners.
// - WorkletRecoveryController: `AudioWorkletNode` `processorerror` detection, bounded auto-recovery, and fallback.
//
// Zero external dependencies; standard ES module compatible with Browser and Node.js.

export const DEFAULT_MAX_WORKLET_RECOVERIES = 2;

function sanitizeNonNegInt(value, fallback = 0) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return fallback;
  }
  return Math.floor(value);
}

/**
 * Tracks active `setTimeout` handles and their pending Promise resolvers so
 * `cancelAll()` deterministically cancels every timer and resolves waiters
 * immediately during `AudioEngine.destroy()` — zero leaked handles.
 */
export class CancellableTimerTracker {
  constructor(options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    this._setTimeout =
      typeof opts.setTimeoutFn === 'function'
        ? opts.setTimeoutFn
        : typeof setTimeout === 'function'
          ? (fn, ms) => setTimeout(fn, ms)
          : null;
    this._clearTimeout =
      typeof opts.clearTimeoutFn === 'function'
        ? opts.clearTimeoutFn
        : typeof clearTimeout === 'function'
          ? (id) => clearTimeout(id)
          : null;
    this._pending = new Set();
    this._destroyed = false;
  }

  get activeCount() {
    return this._pending.size;
  }

  /**
   * Waits for `delayMs` milliseconds. Resolves to `true` when the timer fires
   * normally, or `false` immediately if cancelled via `cancelAll()`.
   *
   * @param {number} delayMs
   * @returns {Promise<boolean>}
   */
  wait(delayMs) {
    if (this._destroyed) {
      return Promise.resolve(false);
    }
    const ms = sanitizeNonNegInt(delayMs, 0);
    if (ms <= 0 || !this._setTimeout) {
      return Promise.resolve(true);
    }
    return new Promise((resolve) => {
      const entry = {
        id: null,
        settled: false,
        resolve,
      };
      const finish = (completed) => {
        if (entry.settled) {
          return;
        }
        entry.settled = true;
        this._pending.delete(entry);
        entry.id = null;
        resolve(completed);
      };
      entry.cancel = () => {
        if (entry.settled) {
          return;
        }
        const id = entry.id;
        entry.id = null;
        if (id !== null && this._clearTimeout) {
          try {
            this._clearTimeout(id);
          } catch {
            // Ignore clearTimeout errors during teardown.
          }
        }
        finish(false);
      };
      this._pending.add(entry);
      try {
        const handle = this._setTimeout(() => finish(true), ms);
        if (handle && typeof handle.unref === 'function') {
          handle.unref();
        }
        entry.id = handle;
      } catch {
        finish(false);
      }
    });
  }

  cancelAll() {
    this._destroyed = true;
    if (this._pending.size === 0) {
      return;
    }
    const entries = Array.from(this._pending);
    for (let i = 0; i < entries.length; i++) {
      entries[i].cancel();
    }
    this._pending.clear();
  }

  reset() {
    this.cancelAll();
    this._destroyed = false;
  }
}

/**
 * Manages tab `visibilitychange` suspend/resume for `AudioEngine` without
 * losing ring synchronization or leaking DOM event listeners.
 */
export class VisibilityAudioController {
  /**
   * @param {object} callbacks
   * @param {() => boolean} callbacks.isDestroyed
   * @param {() => string} callbacks.getContextState
   * @param {() => Promise<boolean>} callbacks.suspend
   * @param {(opts?: object) => Promise<boolean>} callbacks.resume
   * @param {(opts?: object) => Promise<object>} [callbacks.recoverFromInterruption]
   * @param {() => void} [callbacks.armGestureFallback]
   * @param {(state: string, extra?: object) => void} [callbacks.onWorkerState]
   */
  constructor(callbacks = {}) {
    this._cb = callbacks && typeof callbacks === 'object' ? callbacks : {};
    this._target = null;
    this._listener = null;
    this._attached = false;
    this._suspendedByVisibility = false;
    this._suspendCount = 0;
    this._resumeCount = 0;
    this._lastHidden = false;
  }

  get attached() {
    return this._attached;
  }

  get suspendedByVisibility() {
    return this._suspendedByVisibility;
  }

  get suspendCount() {
    return this._suspendCount;
  }

  get resumeCount() {
    return this._resumeCount;
  }

  /**
   * Attaches a `visibilitychange` listener to `target` (defaults to `document`).
   * Idempotently replaces any prior listener so repeated calls never leak.
   *
   * @param {EventTarget} [target]
   * @returns {() => void} Cleanup function.
   */
  attach(target = undefined) {
    this.detach();
    let resolved = target || null;
    if (!resolved) {
      try {
        if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
          resolved = document;
        }
      } catch {
        resolved = null;
      }
    }
    if (!resolved || typeof resolved.addEventListener !== 'function') {
      return () => {};
    }

    const onVisibilityChange = () => {
      let hidden = false;
      try {
        if (typeof resolved.hidden === 'boolean') {
          hidden = resolved.hidden;
        } else if (typeof resolved.visibilityState === 'string') {
          hidden = resolved.visibilityState === 'hidden';
        }
      } catch {
        hidden = false;
      }
      void this.handleVisibilityChange(hidden);
    };

    try {
      resolved.addEventListener('visibilitychange', onVisibilityChange);
      this._target = resolved;
      this._listener = onVisibilityChange;
      this._attached = true;
    } catch {
      this._target = null;
      this._listener = null;
      this._attached = false;
      return () => {};
    }

    return () => this.detach();
  }

  /**
   * Handles a visibility transition (`hidden === true` -> suspend running context
   * and switch worker to background drain; `hidden === false` -> resume with
   * backlog resync & click-free fade-in, or arm gesture fallback if blocked).
   * Never throws or leaks unhandled rejections.
   *
   * @param {boolean} hidden
   * @returns {Promise<{ action: 'suspended'|'resumed'|'gesture-fallback'|'noop', hidden: boolean, ok: boolean }>}
   */
  async handleVisibilityChange(hidden) {
    const isHidden = Boolean(hidden);
    this._lastHidden = isHidden;
    if (this._cb.isDestroyed && this._cb.isDestroyed()) {
      return { action: 'noop', hidden: isHidden, ok: false };
    }

    const ctxState = this._cb.getContextState ? this._cb.getContextState() : null;
    if (!ctxState || ctxState === 'closed' || ctxState === 'idle' || ctxState === 'unsupported' || ctxState === 'error') {
      return { action: 'noop', hidden: isHidden, ok: true };
    }

    if (isHidden) {
      if (ctxState !== 'running') {
        return { action: 'noop', hidden: true, ok: true };
      }
      this._suspendedByVisibility = true;
      let suspended = false;
      try {
        suspended = this._cb.suspend ? Boolean(await this._cb.suspend()) : false;
      } catch {
        suspended = false;
      }
      if (this._cb.isDestroyed && this._cb.isDestroyed()) {
        this._suspendedByVisibility = false;
        return { action: 'noop', hidden: true, ok: false };
      }
      if (suspended) {
        this._suspendCount += 1;
        if (this._cb.onWorkerState) {
          try {
            this._cb.onWorkerState('suspended', { hidden: true });
          } catch {
            // Ignore worker notification errors.
          }
        }
        return { action: 'suspended', hidden: true, ok: true };
      }
      this._suspendedByVisibility = false;
      return { action: 'noop', hidden: true, ok: false };
    }

    // Tab became visible again.
    const shouldResume =
      this._suspendedByVisibility || ctxState === 'interrupted';
    if (!shouldResume) {
      return { action: 'noop', hidden: false, ok: true };
    }
    if (ctxState === 'running') {
      this._suspendedByVisibility = false;
      return { action: 'noop', hidden: false, ok: true };
    }

    this._suspendedByVisibility = false;
    let resumed = false;
    try {
      if (ctxState === 'interrupted' && this._cb.recoverFromInterruption) {
        const rec = await this._cb.recoverFromInterruption();
        resumed = Boolean(rec && rec.ok);
      } else if (this._cb.resume) {
        resumed = Boolean(await this._cb.resume());
      }
    } catch {
      resumed = false;
    }

    if (this._cb.isDestroyed && this._cb.isDestroyed()) {
      return { action: 'noop', hidden: false, ok: false };
    }

    if (resumed) {
      this._resumeCount += 1;
      return { action: 'resumed', hidden: false, ok: true };
    }

    if (this._cb.armGestureFallback) {
      try {
        this._cb.armGestureFallback();
      } catch {
        // Ignore gesture fallback errors.
      }
    }
    return { action: 'gesture-fallback', hidden: false, ok: false };
  }

  resetStats() {
    this._suspendCount = 0;
    this._resumeCount = 0;
    this._suspendedByVisibility = false;
  }

  detach() {
    const target = this._target;
    const listener = this._listener;
    this._target = null;
    this._listener = null;
    this._attached = false;
    this._suspendedByVisibility = false;
    if (target && listener && typeof target.removeEventListener === 'function') {
      try {
        target.removeEventListener('visibilitychange', listener);
      } catch {
        // Ignore teardown errors on DOM listener removal.
      }
    }
  }
}

/**
 * Monitors `AudioWorkletNode` `processorerror` events, attempts bounded
 * automatic worklet node recreation attached to the same SAB ring, and falls
 * back gracefully to worker headless-drain if recovery fails or is exhausted.
 */
export class WorkletRecoveryController {
  constructor(options = {}) {
    const opts = options && typeof options === 'object' ? options : {};
    this._maxRecoveries = sanitizeNonNegInt(
      opts.maxWorkletRecoveries,
      DEFAULT_MAX_WORKLET_RECOVERIES
    );
    this._autoRecover = opts.autoRecoverWorklet !== false;
    this._node = null;
    this._handler = null;
    this._usedAddEventListener = false;
    this._errorCount = 0;
    this._recoveryCount = 0;
    this._recoveryAttempts = 0;
    this._recovering = false;
    this._fallbackActive = false;
  }

  get errorCount() {
    return this._errorCount;
  }

  get recoveryCount() {
    return this._recoveryCount;
  }

  get fallbackActive() {
    return this._fallbackActive;
  }

  /**
   * Attaches a `processorerror` handler to `node` (detaching any prior node).
   *
   * @param {object|null} node AudioWorkletNode instance.
   * @param {(err: Error, event: any) => void} onProcessorError
   */
  attachNode(node, onProcessorError) {
    this.detachNode();
    if (!node || typeof node !== 'object' || typeof onProcessorError !== 'function') {
      return;
    }
    const handler = (event) => {
      let msg = 'AudioWorklet processorerror';
      if (event && typeof event === 'object') {
        if (typeof event.message === 'string' && event.message.length > 0) {
          msg = event.message;
        } else if (event.error && typeof event.error.message === 'string') {
          msg = event.error.message;
        }
      }
      const err =
        event && event.error instanceof Error ? event.error : new Error(msg);
      onProcessorError(err, event);
    };

    try {
      if (typeof node.addEventListener === 'function') {
        node.addEventListener('processorerror', handler);
        this._node = node;
        this._handler = handler;
        this._usedAddEventListener = true;
      } else if ('onprocessorerror' in node || typeof node === 'object') {
        node.onprocessorerror = handler;
        this._node = node;
        this._handler = handler;
        this._usedAddEventListener = false;
      }
    } catch {
      this._node = null;
      this._handler = null;
      this._usedAddEventListener = false;
    }
  }

  detachNode() {
    const node = this._node;
    const handler = this._handler;
    const usedAddListener = this._usedAddEventListener;
    this._node = null;
    this._handler = null;
    this._usedAddEventListener = false;
    if (!node || !handler) {
      return;
    }
    try {
      if (usedAddListener && typeof node.removeEventListener === 'function') {
        node.removeEventListener('processorerror', handler);
      } else if (node.onprocessorerror === handler) {
        node.onprocessorerror = null;
      }
    } catch {
      // Ignore teardown errors on AudioWorkletNode listener removal.
    }
  }

  /**
   * Records a `processorerror` and attempts bounded node recreation via
   * `recreateFn`, falling back to `fallbackFn` when auto-recovery is disabled,
   * exhausted, or throws.
   *
   * @param {() => boolean} recreateFn Returns true if fresh worklet node was created and wired.
   * @param {() => void} fallbackFn Invoked when worklet cannot be recovered.
   * @returns {{ recovered: boolean, fallbackActive: boolean, errorCount: number, recoveryCount: number }}
   */
  handleError(recreateFn, fallbackFn) {
    this._errorCount += 1;
    if (this._recovering) {
      return {
        recovered: false,
        fallbackActive: this._fallbackActive,
        errorCount: this._errorCount,
        recoveryCount: this._recoveryCount,
      };
    }

    if (this._autoRecover && this._recoveryAttempts < this._maxRecoveries && typeof recreateFn === 'function') {
      this._recovering = true;
      this._recoveryAttempts += 1;
      let recreated = false;
      try {
        recreated = Boolean(recreateFn());
      } catch {
        recreated = false;
      } finally {
        this._recovering = false;
      }
      if (recreated) {
        this._recoveryCount += 1;
        this._fallbackActive = false;
        return {
          recovered: true,
          fallbackActive: false,
          errorCount: this._errorCount,
          recoveryCount: this._recoveryCount,
        };
      }
    }

    this._fallbackActive = true;
    if (typeof fallbackFn === 'function') {
      try {
        fallbackFn();
      } catch {
        // Ignore fallback errors.
      }
    }
    return {
      recovered: false,
      fallbackActive: true,
      errorCount: this._errorCount,
      recoveryCount: this._recoveryCount,
    };
  }

  resetStats() {
    this._errorCount = 0;
    this._recoveryCount = 0;
    this._recoveryAttempts = 0;
    this._fallbackActive = false;
  }

  destroy() {
    this.detachNode();
    this._recovering = false;
  }
}
