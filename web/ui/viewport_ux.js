// Viewport gameplay UX controller for Chrome 3D gameplay:
// - User-gesture AudioContext unlock (resumes suspended/interrupted audio cleanly)
// - Pointer Lock management for 3D camera look (safe Promise/void handling, never swallows Escape)
// - Fullscreen toggle/state sync (safe headless/declined error handling, zero layout reads)
// - 100% lossless quality invariant: NEVER modifies canvas.width, canvas.height, or DPR scaling.
// Zero external dependencies; ES module compatible with Browser and Node.js.

function safeSetDatasetAttr(el, key, value) {
  if (!el || typeof el !== 'object') {
    return false;
  }
  const strValue = String(value);
  try {
    if (el.dataset && typeof el.dataset === 'object') {
      if (el.dataset[key] === strValue) {
        return false;
      }
      el.dataset[key] = strValue;
      return true;
    }
  } catch {
    // Ignore read-only mock dataset properties.
  }
  return false;
}

function toErrorMessage(err, fallback = 'Unknown error') {
  if (err && typeof err === 'object' && typeof err.message === 'string' && err.message.trim()) {
    return err.message.trim();
  }
  if (typeof err === 'string' && err.trim()) {
    return err.trim();
  }
  return fallback;
}

function getErrorName(err) {
  if (err && typeof err === 'object' && typeof err.name === 'string' && err.name.trim()) {
    return err.name.trim();
  }
  return 'Error';
}

function isEditableTarget(target) {
  if (!target || typeof target !== 'object') {
    return false;
  }
  const tag = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true;
  }
  if (target.isContentEditable === true) {
    return true;
  }
  if (typeof target.getAttribute === 'function') {
    try {
      const ce = target.getAttribute('contenteditable');
      if (ce === '' || ce === 'true' || ce === 'plaintext-only') {
        return true;
      }
    } catch {
      // Ignore mock getAttribute errors.
    }
  }
  return false;
}

export class ViewportUxController {
  /**
   * @param {{
   *   canvas?: object|null,
   *   fullscreenTarget?: object|null,
   *   documentObj?: object|null,
   *   windowObj?: object|null,
   *   audioContext?: object|null,
   *   getAudioContext?: (() => object|null)|null,
   *   unlockAudio?: ((source: string) => any)|null,
   *   autoPointerLockOnClick?: boolean,
   *   unadjustedMovement?: boolean,
   *   pointerLockEnabled?: boolean,
   *   unlockAudioOnGesture?: boolean,
   *   shouldAllowPointerLock?: ((event: any) => boolean)|null,
   *   onPointerLockChange?: ((locked: boolean, info: object) => void)|null,
   *   onPointerLockError?: ((info: object) => void)|null,
   *   onFullscreenChange?: ((active: boolean, info: object) => void)|null,
   *   onAudioUnlock?: ((result: object) => void)|null,
   *   now?: (() => number),
   * }} [options]
   */
  constructor(options = {}) {
    if (options !== undefined && (options === null || typeof options !== 'object')) {
      throw new TypeError('ViewportUxController options must be an object');
    }

    const {
      canvas = null,
      fullscreenTarget = null,
      documentObj = typeof document !== 'undefined' ? document : null,
      windowObj = typeof window !== 'undefined' ? window : null,
      audioContext = null,
      getAudioContext = null,
      unlockAudio = null,
      autoPointerLockOnClick = true,
      unadjustedMovement = true,
      pointerLockEnabled = true,
      unlockAudioOnGesture = true,
      shouldAllowPointerLock = null,
      onPointerLockChange = null,
      onPointerLockError = null,
      onFullscreenChange = null,
      onAudioUnlock = null,
      now = () => Date.now(),
    } = options;

    this._canvas = canvas && typeof canvas === 'object' ? canvas : null;
    this._fullscreenTarget =
      fullscreenTarget && typeof fullscreenTarget === 'object'
        ? fullscreenTarget
        : this._canvas;
    this._document = documentObj && typeof documentObj === 'object' ? documentObj : null;
    this._window = windowObj && typeof windowObj === 'object' ? windowObj : null;
    this._audioContext = audioContext && typeof audioContext === 'object' ? audioContext : null;
    this._getAudioContext = typeof getAudioContext === 'function' ? getAudioContext : null;
    this._customUnlockAudio = typeof unlockAudio === 'function' ? unlockAudio : null;

    this._autoPointerLockOnClick = Boolean(autoPointerLockOnClick);
    this._unadjustedMovement = Boolean(unadjustedMovement);
    this._pointerLockEnabled = Boolean(pointerLockEnabled);
    this._unlockAudioOnGesture = Boolean(unlockAudioOnGesture);
    this._shouldAllowPointerLock =
      typeof shouldAllowPointerLock === 'function' ? shouldAllowPointerLock : null;
    this._onPointerLockChange =
      typeof onPointerLockChange === 'function' ? onPointerLockChange : null;
    this._onPointerLockError =
      typeof onPointerLockError === 'function' ? onPointerLockError : null;
    this._onFullscreenChange =
      typeof onFullscreenChange === 'function' ? onFullscreenChange : null;
    this._onAudioUnlock = typeof onAudioUnlock === 'function' ? onAudioUnlock : null;
    this._now = typeof now === 'function' ? now : () => Date.now();

    this._listeners = [];
    this._destroyed = false;

    this._pointerLocked = false;
    this._pointerLockPending = false;
    this._lastPointerLockError = null;

    this._fullscreen = false;
    this._lastFullscreenError = null;

    this._audioUnlocked = false;
    this._audioState = this._readAudioState();
    if (this._audioState === 'running' || this._audioState === 'active') {
      this._audioUnlocked = true;
    }
    this._audioUnlockAttempts = 0;
    this._lastAudioUnlockError = null;
    this._audioUnlockInFlight = null;

    this._syncPointerLockStateFromDocument(false);
    this._syncFullscreenStateFromDocument(false);
    this._syncDatasetAttributes();
    this._attachListeners();
  }

  _addListener(target, type, handler, options) {
    if (
      !target ||
      typeof target !== 'object' ||
      typeof target.addEventListener !== 'function' ||
      typeof target.removeEventListener !== 'function'
    ) {
      return;
    }
    try {
      target.addEventListener(type, handler, options);
      this._listeners.push({ target, type, handler, options });
    } catch {
      // Ignore listener attachment errors on lightweight mock targets.
    }
  }

  _attachListeners() {
    if (this._canvas) {
      this._addListener(this._canvas, 'pointerdown', this._handleCanvasPointerDown, {
        passive: true,
      });
      this._addListener(this._canvas, 'click', this._handleCanvasClick);
    }

    if (this._document) {
      this._addListener(this._document, 'pointerlockchange', this._handlePointerLockChange);
      this._addListener(this._document, 'pointerlockerror', this._handlePointerLockError);
      this._addListener(this._document, 'fullscreenchange', this._handleFullscreenChange);
      this._addListener(this._document, 'fullscreenerror', this._handleFullscreenError);
    }

    const gestureTarget = this._window || this._document;
    if (gestureTarget && this._unlockAudioOnGesture) {
      this._addListener(gestureTarget, 'keydown', this._handleGestureKeyDown, { passive: true });
    }
  }

  _resolveAudioContext() {
    if (this._getAudioContext) {
      try {
        const resolved = this._getAudioContext();
        if (resolved && typeof resolved === 'object') {
          return resolved;
        }
      } catch {
        // Ignore resolver errors.
      }
    }
    return this._audioContext;
  }

  _readAudioState() {
    const ctx = this._resolveAudioContext();
    if (!ctx || typeof ctx !== 'object') {
      return this._audioUnlocked ? 'running' : 'unknown';
    }
    if (typeof ctx.state === 'string' && ctx.state.length > 0) {
      return ctx.state;
    }
    return this._audioUnlocked ? 'running' : 'unknown';
  }

  _syncDatasetAttributes() {
    if (this._canvas) {
      safeSetDatasetAttr(this._canvas, 'pointerLocked', this._pointerLocked ? 'true' : 'false');
      safeSetDatasetAttr(this._canvas, 'audioUnlocked', this._audioUnlocked ? 'true' : 'false');
    }
    const fsTarget = this._fullscreenTarget || this._canvas;
    if (fsTarget) {
      safeSetDatasetAttr(fsTarget, 'fullscreen', this._fullscreen ? 'true' : 'false');
    }
  }

  _syncPointerLockStateFromDocument(emitCallback = true) {
    const prev = this._pointerLocked;
    let next = false;
    if (this._document && this._canvas) {
      try {
        next = this._document.pointerLockElement === this._canvas;
      } catch {
        next = false;
      }
    }
    this._pointerLocked = next;
    this._pointerLockPending = false;
    if (next) {
      this._lastPointerLockError = null;
    }
    this._syncDatasetAttributes();
    if (emitCallback && next !== prev && this._onPointerLockChange) {
      try {
        this._onPointerLockChange(next, {
          locked: next,
          timestampMs: this._now(),
        });
      } catch {
        // Ignore observer callback errors.
      }
    }
    return next;
  }

  _syncFullscreenStateFromDocument(emitCallback = true) {
    const prev = this._fullscreen;
    let next = false;
    if (this._document) {
      try {
        const currentEl =
          this._document.fullscreenElement ?? this._document.webkitFullscreenElement ?? null;
        if (currentEl) {
          const target = this._fullscreenTarget || this._canvas;
          next = !target || currentEl === target || currentEl === this._canvas;
        }
      } catch {
        next = false;
      }
    }
    this._fullscreen = next;
    if (next) {
      this._lastFullscreenError = null;
    }
    this._syncDatasetAttributes();
    if (emitCallback && next !== prev && this._onFullscreenChange) {
      try {
        this._onFullscreenChange(next, {
          fullscreen: next,
          timestampMs: this._now(),
        });
      } catch {
        // Ignore observer callback errors.
      }
    }
    return next;
  }

  _handleCanvasPointerDown = (event) => {
    if (this._destroyed) return;
    if (event && typeof event.button === 'number' && event.button !== 0) {
      return;
    }
    if (this._unlockAudioOnGesture) {
      void this.unlockAudio('canvas-pointerdown');
    }
  };

  _handleCanvasClick = (event) => {
    if (this._destroyed) return;
    if (event && typeof event.button === 'number' && event.button !== 0) {
      return;
    }
    if (event && (event.ctrlKey || event.altKey || event.metaKey)) {
      return;
    }
    if (this._unlockAudioOnGesture) {
      void this.unlockAudio('canvas-click');
    }
    if (!this._autoPointerLockOnClick || !this._pointerLockEnabled) {
      return;
    }
    if (this.isPointerLocked()) {
      return;
    }
    if (this._shouldAllowPointerLock) {
      try {
        if (this._shouldAllowPointerLock(event) === false) {
          return;
        }
      } catch {
        return;
      }
    }
    void this.requestPointerLock();
  };

  _handleGestureKeyDown = (event) => {
    if (this._destroyed) return;
    // Never swallow Escape or interfere with keyboard navigation / menus.
    const key = event && typeof event.key === 'string' ? event.key : '';
    if (key === 'Escape' || isEditableTarget(event && event.target)) {
      return;
    }
    if (!this._audioUnlocked) {
      void this.unlockAudio('keydown');
    }
  };

  _handlePointerLockChange = () => {
    if (this._destroyed) return;
    this._syncPointerLockStateFromDocument(true);
  };

  _handlePointerLockError = (event) => {
    if (this._destroyed) return;
    this._pointerLockPending = false;
    this._pointerLocked = false;
    this._lastPointerLockError = 'pointerlockerror';
    this._syncDatasetAttributes();
    if (this._onPointerLockError) {
      try {
        this._onPointerLockError({
          error: this._lastPointerLockError,
          event: event || null,
          timestampMs: this._now(),
        });
      } catch {
        // Ignore observer callback errors.
      }
    }
  };

  _handleFullscreenChange = () => {
    if (this._destroyed) return;
    this._syncFullscreenStateFromDocument(true);
  };

  _handleFullscreenError = () => {
    if (this._destroyed) return;
    this._lastFullscreenError = 'fullscreenerror';
    this._syncFullscreenStateFromDocument(true);
  };

  /**
   * Resumes a suspended/interrupted Web Audio `AudioContext` (or invokes the
   * configured `unlockAudio` hook) cleanly. Coalesces concurrent unlock calls
   * and never throws unhandled rejections.
   *
   * @param {string} [source='manual']
   * @returns {Promise<{ ok: boolean, unlocked: boolean, state: string, source: string, error: string|null }>}
   */
  async unlockAudio(source = 'manual') {
    if (this._destroyed) {
      return {
        ok: false,
        unlocked: false,
        state: 'destroyed',
        source,
        error: 'ViewportUxController destroyed',
      };
    }

    const ctx = this._resolveAudioContext();
    const currentState = this._readAudioState();
    this._audioState = currentState;

    if (
      (currentState === 'running' || currentState === 'active') &&
      !this._customUnlockAudio
    ) {
      this._audioUnlocked = true;
      this._lastAudioUnlockError = null;
      this._syncDatasetAttributes();
      return {
        ok: true,
        unlocked: true,
        state: currentState,
        source,
        error: null,
      };
    }

    if (this._audioUnlockInFlight) {
      return this._audioUnlockInFlight;
    }

    const runUnlock = async () => {
      this._audioUnlockAttempts += 1;
      let lastErr = null;

      try {
        if (this._customUnlockAudio) {
          const customRes = this._customUnlockAudio(source);
          if (customRes && typeof customRes.then === 'function') {
            await customRes;
          }
        }
      } catch (err) {
        lastErr = toErrorMessage(err, 'Audio unlock callback failed');
      }

      const activeCtx = this._resolveAudioContext();
      if (activeCtx && typeof activeCtx === 'object') {
        const stateBefore = typeof activeCtx.state === 'string' ? activeCtx.state : 'unknown';
        if (stateBefore !== 'running' && stateBefore !== 'closed') {
          if (typeof activeCtx.resume === 'function') {
            try {
              const resumeRes = activeCtx.resume();
              if (resumeRes && typeof resumeRes.then === 'function') {
                await resumeRes;
              }
            } catch (err) {
              lastErr = toErrorMessage(err, 'AudioContext.resume() rejected');
            }
          }
        }
      }

      const stateAfter = this._readAudioState();
      this._audioState = stateAfter;
      const unlocked =
        stateAfter === 'running' ||
        stateAfter === 'active' ||
        (!activeCtx && Boolean(this._customUnlockAudio) && lastErr === null);

      this._audioUnlocked = unlocked;
      this._lastAudioUnlockError = unlocked ? null : lastErr;
      this._syncDatasetAttributes();

      const result = {
        ok: unlocked,
        unlocked,
        state: stateAfter,
        source,
        error: this._lastAudioUnlockError,
      };

      if (!this._destroyed && this._onAudioUnlock) {
        try {
          this._onAudioUnlock(result);
        } catch {
          // Ignore callback errors.
        }
      }
      return result;
    };

    const promise = runUnlock().finally(() => {
      if (this._audioUnlockInFlight === promise) {
        this._audioUnlockInFlight = null;
      }
    });
    this._audioUnlockInFlight = promise;
    return promise;
  }

  /**
   * Returns whether pointer lock is currently active on the bound canvas.
   *
   * @returns {boolean}
   */
  isPointerLocked() {
    if (this._destroyed || !this._canvas) {
      return false;
    }
    if (this._document) {
      try {
        if ('pointerLockElement' in this._document) {
          this._pointerLocked = this._document.pointerLockElement === this._canvas;
        }
      } catch {
        // Keep last tracked state.
      }
    }
    return this._pointerLocked;
  }

  /**
   * Requests Pointer Lock on the bound canvas without throwing unhandled
   * rejections when declined or unavailable (e.g. headless Chrome or sandboxed iframe).
   *
   * @param {{ unadjustedMovement?: boolean }} [options]
   * @returns {Promise<{ ok: boolean, locked: boolean, unsupported?: boolean, error: string|null }>}
   */
  async requestPointerLock(options = {}) {
    if (this._destroyed || !this._canvas) {
      return {
        ok: false,
        locked: false,
        error: this._destroyed ? 'ViewportUxController destroyed' : 'No canvas bound',
      };
    }
    if (!this._pointerLockEnabled) {
      return {
        ok: false,
        locked: this.isPointerLocked(),
        error: 'Pointer lock disabled',
      };
    }
    if (this.isPointerLocked()) {
      return {
        ok: true,
        locked: true,
        error: null,
      };
    }
    if (typeof this._canvas.requestPointerLock !== 'function') {
      this._lastPointerLockError = 'Pointer Lock API unavailable';
      return {
        ok: false,
        locked: false,
        unsupported: true,
        error: this._lastPointerLockError,
      };
    }

    const wantUnadjusted =
      options && typeof options === 'object' && options.unadjustedMovement !== undefined
        ? Boolean(options.unadjustedMovement)
        : this._unadjustedMovement;

    this._pointerLockPending = true;

    const invokeLock = async (withOptions) => {
      const res = withOptions
        ? this._canvas.requestPointerLock({ unadjustedMovement: true })
        : this._canvas.requestPointerLock();
      if (res && typeof res.then === 'function') {
        await res;
      }
    };

    try {
      if (wantUnadjusted) {
        try {
          await invokeLock(true);
        } catch (err) {
          const name = getErrorName(err);
          // Fallback to standard requestPointerLock() when unadjustedMovement is unsupported.
          if (name === 'NotSupportedError' || name === 'TypeError') {
            await invokeLock(false);
          } else {
            throw err;
          }
        }
      } else {
        await invokeLock(false);
      }

      if (this._destroyed) {
        return { ok: false, locked: false, error: 'ViewportUxController destroyed' };
      }

      const locked = this._syncPointerLockStateFromDocument(true);
      this._lastPointerLockError = null;
      return {
        ok: true,
        locked,
        error: null,
      };
    } catch (err) {
      this._pointerLockPending = false;
      this._pointerLocked = this.isPointerLocked();
      this._lastPointerLockError = toErrorMessage(err, 'Pointer lock request failed');
      this._syncDatasetAttributes();
      if (!this._destroyed && this._onPointerLockError) {
        try {
          this._onPointerLockError({
            error: this._lastPointerLockError,
            name: getErrorName(err),
            timestampMs: this._now(),
          });
        } catch {
          // Ignore callback errors.
        }
      }
      return {
        ok: false,
        locked: this._pointerLocked,
        error: this._lastPointerLockError,
      };
    }
  }

  /**
   * Releases Pointer Lock cleanly without throwing if already unlocked or unavailable.
   *
   * @returns {Promise<{ ok: boolean, locked: boolean, error: string|null }>}
   */
  async exitPointerLock() {
    if (this._destroyed) {
      return { ok: false, locked: false, error: 'ViewportUxController destroyed' };
    }
    if (!this._document || typeof this._document.exitPointerLock !== 'function') {
      this._pointerLocked = false;
      this._pointerLockPending = false;
      this._syncDatasetAttributes();
      return { ok: true, locked: false, error: null };
    }
    try {
      const res = this._document.exitPointerLock();
      if (res && typeof res.then === 'function') {
        await res;
      }
      const locked = this._syncPointerLockStateFromDocument(true);
      return { ok: true, locked, error: null };
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to exit pointer lock');
      return { ok: false, locked: this.isPointerLocked(), error };
    }
  }

  /**
   * Toggles Pointer Lock state on the bound canvas.
   *
   * @param {{ unadjustedMovement?: boolean }} [options]
   */
  async togglePointerLock(options = {}) {
    if (this.isPointerLocked()) {
      return this.exitPointerLock();
    }
    return this.requestPointerLock(options);
  }

  /**
   * Returns whether fullscreen is currently active.
   *
   * @returns {boolean}
   */
  isFullscreen() {
    if (this._destroyed) {
      return false;
    }
    if (this._document) {
      try {
        if ('fullscreenElement' in this._document || 'webkitFullscreenElement' in this._document) {
          this._syncFullscreenStateFromDocument(false);
        }
      } catch {
        // Keep tracked state.
      }
    }
    return this._fullscreen;
  }

  /**
   * Enters fullscreen on `fullscreenTarget` (or bound canvas) without throwing
   * unhandled rejections in headless/restricted browsers.
   *
   * @returns {Promise<{ ok: boolean, fullscreen: boolean, unsupported?: boolean, error: string|null }>}
   */
  async requestFullscreen() {
    if (this._destroyed) {
      return { ok: false, fullscreen: false, error: 'ViewportUxController destroyed' };
    }
    const target = this._fullscreenTarget || this._canvas;
    const reqFn =
      target && typeof target.requestFullscreen === 'function'
        ? target.requestFullscreen.bind(target)
        : target && typeof target.webkitRequestFullscreen === 'function'
          ? target.webkitRequestFullscreen.bind(target)
          : null;

    if (!reqFn) {
      this._lastFullscreenError = 'Fullscreen API unavailable';
      return {
        ok: false,
        fullscreen: false,
        unsupported: true,
        error: this._lastFullscreenError,
      };
    }

    try {
      const res = reqFn();
      if (res && typeof res.then === 'function') {
        await res;
      }
      if (this._destroyed) {
        return { ok: false, fullscreen: false, error: 'ViewportUxController destroyed' };
      }
      const active = this._syncFullscreenStateFromDocument(true);
      this._lastFullscreenError = null;
      return { ok: true, fullscreen: active, error: null };
    } catch (err) {
      this._lastFullscreenError = toErrorMessage(err, 'Fullscreen request failed');
      return {
        ok: false,
        fullscreen: this.isFullscreen(),
        error: this._lastFullscreenError,
      };
    }
  }

  /**
   * Exits fullscreen cleanly without throwing when already exited or unavailable.
   *
   * @returns {Promise<{ ok: boolean, fullscreen: boolean, error: string|null }>}
   */
  async exitFullscreen() {
    if (this._destroyed) {
      return { ok: false, fullscreen: false, error: 'ViewportUxController destroyed' };
    }
    const exitFn =
      this._document && typeof this._document.exitFullscreen === 'function'
        ? this._document.exitFullscreen.bind(this._document)
        : this._document && typeof this._document.webkitExitFullscreen === 'function'
          ? this._document.webkitExitFullscreen.bind(this._document)
          : null;

    if (!exitFn) {
      this._fullscreen = false;
      this._syncDatasetAttributes();
      return { ok: true, fullscreen: false, error: null };
    }

    try {
      const res = exitFn();
      if (res && typeof res.then === 'function') {
        await res;
      }
      const active = this._syncFullscreenStateFromDocument(true);
      return { ok: true, fullscreen: active, error: null };
    } catch (err) {
      const error = toErrorMessage(err, 'Failed to exit fullscreen');
      this._lastFullscreenError = error;
      return { ok: false, fullscreen: this.isFullscreen(), error };
    }
  }

  /**
   * Toggles fullscreen state cleanly.
   */
  async toggleFullscreen() {
    if (this.isFullscreen()) {
      return this.exitFullscreen();
    }
    return this.requestFullscreen();
  }

  /**
   * Enables or disables automatic Pointer Lock requests.
   *
   * @param {boolean} enabled
   * @returns {boolean}
   */
  setPointerLockEnabled(enabled) {
    this._pointerLockEnabled = Boolean(enabled);
    return this._pointerLockEnabled;
  }

  /**
   * Updates the bound AudioContext or resolver dynamically (e.g. once created post-boot).
   *
   * @param {object|null} audioContextOrResolver
   */
  setAudioContext(audioContextOrResolver) {
    if (typeof audioContextOrResolver === 'function') {
      this._getAudioContext = audioContextOrResolver;
      this._audioContext = null;
    } else {
      this._audioContext =
        audioContextOrResolver && typeof audioContextOrResolver === 'object'
          ? audioContextOrResolver
          : null;
    }
    this._audioState = this._readAudioState();
    this._audioUnlocked = this._audioState === 'running' || this._audioState === 'active';
    this._syncDatasetAttributes();
  }

  /**
   * Returns a defensive snapshot of viewport UX state.
   */
  getState() {
    return {
      pointerLocked: this.isPointerLocked(),
      pointerLockPending: this._pointerLockPending,
      pointerLockEnabled: this._pointerLockEnabled,
      lastPointerLockError: this._lastPointerLockError,
      fullscreen: this.isFullscreen(),
      lastFullscreenError: this._lastFullscreenError,
      audioUnlocked: this._audioUnlocked,
      audioState: this._readAudioState(),
      audioUnlockAttempts: this._audioUnlockAttempts,
      lastAudioUnlockError: this._lastAudioUnlockError,
      listenerCount: this._listeners.length,
      destroyed: this._destroyed,
    };
  }

  /**
   * Detaches all DOM/window listeners cleanly and prevents further state mutations.
   * Idempotent.
   */
  destroy() {
    if (this._destroyed) {
      return;
    }
    this._destroyed = true;
    for (const entry of this._listeners) {
      try {
        entry.target.removeEventListener(entry.type, entry.handler, entry.options);
      } catch {
        // Ignore teardown errors from detached/mock targets.
      }
    }
    this._listeners = [];
    this._pointerLockPending = false;
    this._audioUnlockInFlight = null;
  }
}

export function createViewportUxController(options = {}) {
  return new ViewportUxController(options);
}

export default ViewportUxController;
