'use strict';

// Lossless CPU memory pressure coordinator (Wave-10 Track 1 / Issue #2293, refs #1077).
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6MemoryPressure) and Node.js CommonJS (module.exports).
//
// Coordinates CPU-side trimmable memory pools (e.g. redundant device-loss replay shadow buffers
// already uploaded to VRAM and idle staging pool capacity) in deterministic priority order
// (higher priority trimmed first). Strictly lossless: never caps texture mips, never downscales
// resolution, and never mutates active GPU visual resources.

(function (root) {
  const DEFAULT_SOFT_LIMIT_BYTES = 64 * 1024 * 1024; // 64 MiB
  const DEFAULT_HARD_LIMIT_BYTES = 96 * 1024 * 1024; // 96 MiB
  const DEFAULT_HYSTERESIS_RATIO = 0.85;
  const DEFAULT_MIN_RECOVERY_SAMPLES = 1;
  const DEFAULT_COOLDOWN_MS = 0;
  const DEFAULT_TRIM_COOLDOWN_MS = 0;
  const DEFAULT_MAX_POOLS = 64;
  const DEFAULT_MAX_LISTENERS = 32;

  const PRESSURE_LEVEL = Object.freeze({
    NONE: 'normal',
    NORMAL: 'normal',
    MODERATE: 'moderate',
    HIGH: 'high',
    CRITICAL: 'critical',
  });

  function defaultNowMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function levelSeverity(level) {
    if (level === PRESSURE_LEVEL.CRITICAL) return 3;
    if (level === PRESSURE_LEVEL.HIGH) return 2;
    if (level === PRESSURE_LEVEL.MODERATE) return 1;
    return 0;
  }

  function compactNonNull(list) {
    let write = 0;
    for (let i = 0; i < list.length; i += 1) {
      if (list[i] !== null) {
        if (write !== i) {
          list[write] = list[i];
        }
        write += 1;
      }
    }
    list.length = write;
  }

  function countNonNull(list) {
    let count = 0;
    for (let i = 0; i < list.length; i += 1) {
      if (list[i] !== null) {
        count += 1;
      }
    }
    return count;
  }

  function assertNonNegativeInteger(value, name) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative integer, got ${value}`);
    }
    return value;
  }

  function assertNonNegativeFinite(value, name) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative finite number, got ${value}`);
    }
    return value;
  }

  function assertPositiveInteger(value, name) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got ${value}`);
    }
    return value;
  }

  function assertHysteresisRatio(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > 1) {
      throw new RangeError(`hysteresisRatio must be a finite number in (0, 1], got ${value}`);
    }
    return value;
  }

  function computeRecoveryWatermarks(
    softLimitBytes,
    hardLimitBytes,
    hysteresisRatio,
    opts,
    highLimitBytes = null
  ) {
    const defaultNormalRecovery = Math.floor(softLimitBytes * hysteresisRatio);
    const rawNormalRecovery =
      opts && opts.normalRecoveryBytes !== undefined
        ? assertNonNegativeInteger(opts.normalRecoveryBytes, 'normalRecoveryBytes')
        : defaultNormalRecovery;
    const normalRecoveryBytes = Math.min(rawNormalRecovery, softLimitBytes);

    const defaultModerateRecovery =
      hardLimitBytes > softLimitBytes
        ? Math.max(softLimitBytes, Math.floor(hardLimitBytes * hysteresisRatio))
        : Math.floor(hardLimitBytes * hysteresisRatio);
    const rawModerateRecovery =
      opts && opts.moderateRecoveryBytes !== undefined
        ? assertNonNegativeInteger(opts.moderateRecoveryBytes, 'moderateRecoveryBytes')
        : defaultModerateRecovery;
    const moderateRecoveryBytes = Math.max(
      normalRecoveryBytes,
      Math.min(rawModerateRecovery, hardLimitBytes)
    );

    let highRecoveryBytes = moderateRecoveryBytes;
    if (highLimitBytes !== null) {
      const defaultHighRecovery =
        highLimitBytes > softLimitBytes
          ? Math.max(softLimitBytes, Math.floor(highLimitBytes * hysteresisRatio))
          : Math.floor(highLimitBytes * hysteresisRatio);
      const rawHighRecovery =
        opts && opts.highRecoveryBytes !== undefined
          ? assertNonNegativeInteger(opts.highRecoveryBytes, 'highRecoveryBytes')
          : defaultHighRecovery;
      highRecoveryBytes = Math.max(
        normalRecoveryBytes,
        Math.min(rawHighRecovery, highLimitBytes)
      );
    } else if (opts && opts.highRecoveryBytes !== undefined) {
      highRecoveryBytes = Math.max(
        normalRecoveryBytes,
        Math.min(
          assertNonNegativeInteger(opts.highRecoveryBytes, 'highRecoveryBytes'),
          hardLimitBytes
        )
      );
    }

    return { normalRecoveryBytes, moderateRecoveryBytes, highRecoveryBytes };
  }

  function sanitizeNonNegativeNumber(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return Math.floor(value);
  }

  function normalizePressureLevel(level) {
    if (typeof level !== 'string') {
      throw new RangeError(
        `pressure level must be 'none', 'normal', 'moderate', 'high', or 'critical', got ${String(level)}`
      );
    }
    if (
      level === PRESSURE_LEVEL.NORMAL ||
      level === PRESSURE_LEVEL.MODERATE ||
      level === PRESSURE_LEVEL.HIGH ||
      level === PRESSURE_LEVEL.CRITICAL
    ) {
      return level;
    }
    if (level === 'none' || level === 'low' || level === 'nominal') {
      return PRESSURE_LEVEL.NORMAL;
    }
    const normalized = level.trim().toLowerCase();
    if (
      normalized === 'none' ||
      normalized === 'low' ||
      normalized === 'nominal' ||
      normalized === PRESSURE_LEVEL.NORMAL
    ) {
      return PRESSURE_LEVEL.NORMAL;
    }
    if (
      normalized === 'elevated' ||
      normalized === 'fair' ||
      normalized === PRESSURE_LEVEL.MODERATE
    ) {
      return PRESSURE_LEVEL.MODERATE;
    }
    if (normalized === 'high' || normalized === 'serious') {
      return PRESSURE_LEVEL.HIGH;
    }
    if (normalized === PRESSURE_LEVEL.CRITICAL) {
      return PRESSURE_LEVEL.CRITICAL;
    }
    throw new RangeError(
      `pressure level must be 'none', 'normal', 'moderate', 'high', or 'critical', got ${level}`
    );
  }

  function comparePoolPriorityDesc(a, b) {
    if (a.priority !== b.priority) {
      return b.priority - a.priority;
    }
    return a.order - b.order;
  }

  /**
   * Lossless CPU-side memory pressure coordinator.
   *
   * Pools are trimmed strictly in descending `priority` order (higher priority trimmed first,
   * registration order breaking ties) so redundant CPU shadow copies are reclaimed before idle
   * staging capacity. Steady-state `notifyAllocation()` and `getTotalBytes()` perform zero heap
   * allocations and zero `JSON.stringify` / `Object.keys` / `Object.entries` calls.
   */
  class MemoryPressureController {
    /**
     * @param {{
     *   softLimitBytes?: number,
     *   hardLimitBytes?: number,
     *   moderateTargetBytes?: number,
     *   criticalTargetBytes?: number,
     *   onTrim?: (summary: object) => void,
     *   onWarning?: (message: string, meta?: object) => void,
     * }} [options]
     */
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('MemoryPressureController options must be an object');
      }
      const opts = options || {};

      const softLimitBytes =
        opts.softLimitBytes !== undefined
          ? assertNonNegativeInteger(opts.softLimitBytes, 'softLimitBytes')
          : DEFAULT_SOFT_LIMIT_BYTES;
      const defaultHard = Math.max(softLimitBytes, DEFAULT_HARD_LIMIT_BYTES);
      const hardLimitBytes =
        opts.hardLimitBytes !== undefined
          ? assertNonNegativeInteger(opts.hardLimitBytes, 'hardLimitBytes')
          : defaultHard;
      if (hardLimitBytes < softLimitBytes) {
        throw new RangeError(
          `hardLimitBytes (${hardLimitBytes}) must be >= softLimitBytes (${softLimitBytes})`
        );
      }

      let highLimitBytes = null;
      if (opts.highLimitBytes !== undefined && opts.highLimitBytes !== null) {
        highLimitBytes = assertNonNegativeInteger(opts.highLimitBytes, 'highLimitBytes');
        if (highLimitBytes < softLimitBytes || highLimitBytes > hardLimitBytes) {
          throw new RangeError(
            `highLimitBytes (${highLimitBytes}) must be in [softLimitBytes (${softLimitBytes}), hardLimitBytes (${hardLimitBytes})]`
          );
        }
      }

      const moderateTargetBytes =
        opts.moderateTargetBytes !== undefined
          ? assertNonNegativeInteger(opts.moderateTargetBytes, 'moderateTargetBytes')
          : Math.floor(softLimitBytes * 0.5);
      const criticalTargetBytes =
        opts.criticalTargetBytes !== undefined
          ? assertNonNegativeInteger(opts.criticalTargetBytes, 'criticalTargetBytes')
          : 0;
      const clampedModerate = Math.min(moderateTargetBytes, softLimitBytes);
      const clampedCritical = Math.min(criticalTargetBytes, clampedModerate);
      const rawHighTarget =
        opts.highTargetBytes !== undefined
          ? assertNonNegativeInteger(opts.highTargetBytes, 'highTargetBytes')
          : Math.floor(clampedModerate * 0.5);
      const clampedHighTarget = Math.max(clampedCritical, Math.min(rawHighTarget, clampedModerate));

      const hysteresisRatio =
        opts.hysteresisRatio !== undefined
          ? assertHysteresisRatio(opts.hysteresisRatio)
          : DEFAULT_HYSTERESIS_RATIO;
      const minRecoverySamples =
        opts.minRecoverySamples !== undefined
          ? assertPositiveInteger(opts.minRecoverySamples, 'minRecoverySamples')
          : DEFAULT_MIN_RECOVERY_SAMPLES;
      const cooldownMs =
        opts.cooldownMs !== undefined
          ? assertNonNegativeFinite(opts.cooldownMs, 'cooldownMs')
          : DEFAULT_COOLDOWN_MS;
      const trimCooldownMs =
        opts.trimCooldownMs !== undefined
          ? assertNonNegativeFinite(opts.trimCooldownMs, 'trimCooldownMs')
          : DEFAULT_TRIM_COOLDOWN_MS;
      const maxPools =
        opts.maxPools !== undefined
          ? assertPositiveInteger(opts.maxPools, 'maxPools')
          : DEFAULT_MAX_POOLS;
      const maxListeners =
        opts.maxListeners !== undefined
          ? assertPositiveInteger(opts.maxListeners, 'maxListeners')
          : DEFAULT_MAX_LISTENERS;
      if (opts.now !== undefined && typeof opts.now !== 'function') {
        throw new TypeError('now must be a function');
      }

      const watermarks = computeRecoveryWatermarks(
        softLimitBytes,
        hardLimitBytes,
        hysteresisRatio,
        opts,
        highLimitBytes
      );

      this._softLimitBytes = softLimitBytes;
      this._highLimitBytes = highLimitBytes;
      this._hardLimitBytes = hardLimitBytes;
      this._moderateTargetBytes = clampedModerate;
      this._highTargetBytes = clampedHighTarget;
      this._criticalTargetBytes = clampedCritical;
      this._hysteresisRatio = hysteresisRatio;
      this._normalRecoveryBytes = watermarks.normalRecoveryBytes;
      this._moderateRecoveryBytes = watermarks.moderateRecoveryBytes;
      this._highRecoveryBytes = watermarks.highRecoveryBytes;
      this._minRecoverySamples = minRecoverySamples;
      this._cooldownMs = cooldownMs;
      this._trimCooldownMs = trimCooldownMs;
      this._maxPools = maxPools;
      this._maxListeners = maxListeners;
      this._now = opts.now || defaultNowMs;
      this._recoveryStreak = 0;

      // Bounded, error-isolated listener registries (flat arrays for zero-alloc dispatch).
      this._levelListeners = [];
      this._levelDispatchDepth = 0;
      this._levelListenersDirty = false;

      this._trimListeners = [];
      this._trimDispatchDepth = 0;
      this._trimListenersDirty = false;

      this._warningListeners = [];
      this._warningDispatchDepth = 0;
      this._warningListenersDirty = false;

      this._onTrim = typeof opts.onTrim === 'function' ? opts.onTrim : null;
      this._onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
      this._onLevelChange = typeof opts.onLevelChange === 'function' ? opts.onLevelChange : null;
      if (this._onLevelChange !== null) {
        this._levelListeners.push(this._onLevelChange);
      }
      if (this._onTrim !== null) {
        this._trimListeners.push(this._onTrim);
      }
      if (this._onWarning !== null) {
        this._warningListeners.push(this._onWarning);
      }

      // Pre-sorted pool array for zero-alloc hot-path iteration + Map for O(1) lookup.
      this._pools = [];
      this._poolByName = new Map();
      this._nextOrder = 0;

      this._level = PRESSURE_LEVEL.NORMAL;
      this._levelTransitions = 0;
      this._trimPasses = 0;
      this._bytesReclaimed = 0;
      this._pressureEvents = 0;
      this._hardLimitEvents = 0;
      this._listenerErrors = 0;
      this._rejectedListeners = 0;
      this._rejectedPools = 0;
      this._cooldownSuppressedRecoveries = 0;
      this._cooldownSkippedTrims = 0;
      this._lastEscalationTimeMs = -Infinity;
      this._lastTransitionTimeMs = -Infinity;
      this._lastTrimTimeMs = -Infinity;
      this._lastTrimLevelSeverity = 0;
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
      this._destroyed = false;
    }

    get softLimitBytes() {
      return this._softLimitBytes;
    }

    get highLimitBytes() {
      return this._highLimitBytes;
    }

    get hardLimitBytes() {
      return this._hardLimitBytes;
    }

    get moderateTargetBytes() {
      return this._moderateTargetBytes;
    }

    get highTargetBytes() {
      return this._highTargetBytes;
    }

    get criticalTargetBytes() {
      return this._criticalTargetBytes;
    }

    get hysteresisRatio() {
      return this._hysteresisRatio;
    }

    get normalRecoveryBytes() {
      return this._normalRecoveryBytes;
    }

    get moderateRecoveryBytes() {
      return this._moderateRecoveryBytes;
    }

    get highRecoveryBytes() {
      return this._highRecoveryBytes;
    }

    get minRecoverySamples() {
      return this._minRecoverySamples;
    }

    get cooldownMs() {
      return this._cooldownMs;
    }

    get trimCooldownMs() {
      return this._trimCooldownMs;
    }

    get maxPools() {
      return this._maxPools;
    }

    get maxListeners() {
      return this._maxListeners;
    }

    get listenerCount() {
      return countNonNull(this._levelListeners);
    }

    get trimListenerCount() {
      return countNonNull(this._trimListeners);
    }

    get warningListenerCount() {
      return countNonNull(this._warningListeners);
    }

    get level() {
      return this._level;
    }

    get poolCount() {
      return this._pools.length;
    }

    get destroyed() {
      return this._destroyed;
    }

    _safeNowMs() {
      try {
        const t = this._now();
        return typeof t === 'number' && Number.isFinite(t) ? t : 0;
      } catch (_) {
        return 0;
      }
    }

    _isDeescalationCooldownActive(nowMs) {
      if (this._cooldownMs <= 0 || !Number.isFinite(this._lastEscalationTimeMs)) {
        return false;
      }
      const elapsed = nowMs - this._lastEscalationTimeMs;
      return elapsed >= 0 && elapsed < this._cooldownMs;
    }

    /**
     * Update soft/hard budget limits at runtime.
     *
     * @param {{
     *   softLimitBytes?: number,
     *   highLimitBytes?: number | null,
     *   hardLimitBytes?: number,
     *   moderateTargetBytes?: number,
     *   highTargetBytes?: number,
     *   criticalTargetBytes?: number,
     *   hysteresisRatio?: number,
     *   normalRecoveryBytes?: number,
     *   moderateRecoveryBytes?: number,
     *   highRecoveryBytes?: number,
     *   minRecoverySamples?: number,
     *   cooldownMs?: number,
     *   trimCooldownMs?: number,
     * }} limits
     */
    setLimits(limits) {
      if (!limits || typeof limits !== 'object') {
        throw new TypeError('setLimits expects an options object');
      }
      const nextSoft =
        limits.softLimitBytes !== undefined
          ? assertNonNegativeInteger(limits.softLimitBytes, 'softLimitBytes')
          : this._softLimitBytes;
      const nextHard =
        limits.hardLimitBytes !== undefined
          ? assertNonNegativeInteger(limits.hardLimitBytes, 'hardLimitBytes')
          : Math.max(nextSoft, this._hardLimitBytes);
      if (nextHard < nextSoft) {
        throw new RangeError(
          `hardLimitBytes (${nextHard}) must be >= softLimitBytes (${nextSoft})`
        );
      }
      let nextHigh = this._highLimitBytes;
      if (limits.highLimitBytes !== undefined) {
        if (limits.highLimitBytes === null) {
          nextHigh = null;
        } else {
          nextHigh = assertNonNegativeInteger(limits.highLimitBytes, 'highLimitBytes');
          if (nextHigh < nextSoft || nextHigh > nextHard) {
            throw new RangeError(
              `highLimitBytes (${nextHigh}) must be in [softLimitBytes (${nextSoft}), hardLimitBytes (${nextHard})]`
            );
          }
        }
      } else if (nextHigh !== null) {
        nextHigh = Math.max(nextSoft, Math.min(nextHigh, nextHard));
      }

      const nextModerate =
        limits.moderateTargetBytes !== undefined
          ? assertNonNegativeInteger(limits.moderateTargetBytes, 'moderateTargetBytes')
          : Math.floor(nextSoft * 0.5);
      const clampedModerate = Math.min(nextModerate, nextSoft);
      const nextCritical =
        limits.criticalTargetBytes !== undefined
          ? assertNonNegativeInteger(limits.criticalTargetBytes, 'criticalTargetBytes')
          : Math.min(this._criticalTargetBytes, clampedModerate);
      const clampedCritical = Math.min(nextCritical, clampedModerate);
      const rawHighTarget =
        limits.highTargetBytes !== undefined
          ? assertNonNegativeInteger(limits.highTargetBytes, 'highTargetBytes')
          : Math.floor(clampedModerate * 0.5);
      const clampedHighTarget = Math.max(clampedCritical, Math.min(rawHighTarget, clampedModerate));

      const nextHysteresisRatio =
        limits.hysteresisRatio !== undefined
          ? assertHysteresisRatio(limits.hysteresisRatio)
          : this._hysteresisRatio;
      const nextMinRecoverySamples =
        limits.minRecoverySamples !== undefined
          ? assertPositiveInteger(limits.minRecoverySamples, 'minRecoverySamples')
          : this._minRecoverySamples;
      const nextCooldownMs =
        limits.cooldownMs !== undefined
          ? assertNonNegativeFinite(limits.cooldownMs, 'cooldownMs')
          : this._cooldownMs;
      const nextTrimCooldownMs =
        limits.trimCooldownMs !== undefined
          ? assertNonNegativeFinite(limits.trimCooldownMs, 'trimCooldownMs')
          : this._trimCooldownMs;

      const watermarks = computeRecoveryWatermarks(
        nextSoft,
        nextHard,
        nextHysteresisRatio,
        limits,
        nextHigh
      );

      this._softLimitBytes = nextSoft;
      this._highLimitBytes = nextHigh;
      this._hardLimitBytes = nextHard;
      this._moderateTargetBytes = clampedModerate;
      this._highTargetBytes = clampedHighTarget;
      this._criticalTargetBytes = clampedCritical;
      this._hysteresisRatio = nextHysteresisRatio;
      this._normalRecoveryBytes = watermarks.normalRecoveryBytes;
      this._moderateRecoveryBytes = watermarks.moderateRecoveryBytes;
      this._highRecoveryBytes = watermarks.highRecoveryBytes;
      this._minRecoverySamples = nextMinRecoverySamples;
      this._cooldownMs = nextCooldownMs;
      this._trimCooldownMs = nextTrimCooldownMs;
      this._recoveryStreak = 0;
    }

    _addBoundedListener(list, depthField, dirtyField, fn, label) {
      if (typeof fn !== 'function') {
        throw new TypeError(`${label} listener must be a function`);
      }
      if (this._destroyed) {
        return null;
      }
      const existingIdx = list.indexOf(fn);
      if (existingIdx !== -1) {
        return () => this._removeBoundedListener(list, depthField, dirtyField, fn);
      }
      if (countNonNull(list) >= this._maxListeners) {
        this._rejectedListeners += 1;
        if (list !== this._warningListeners) {
          this._warn(`memory pressure ${label} listener registry full (max ${this._maxListeners})`, {
            registry: label,
            maxListeners: this._maxListeners,
          });
        }
        return null;
      }
      list.push(fn);
      return () => this._removeBoundedListener(list, depthField, dirtyField, fn);
    }

    _removeBoundedListener(list, depthField, dirtyField, fn) {
      if (typeof fn !== 'function') {
        return false;
      }
      const idx = list.indexOf(fn);
      if (idx === -1) {
        return false;
      }
      if (this[depthField] > 0) {
        list[idx] = null;
        this[dirtyField] = true;
      } else {
        list.splice(idx, 1);
      }
      return true;
    }

    /**
     * Register a bounded level-change listener `(nextLevel, prevLevel, totalBytes) => void`.
     * Returns an idempotent unsubscribe function, or `null` if destroyed or at `maxListeners`.
     *
     * @param {(nextLevel: string, prevLevel: string, totalBytes: number) => void} listener
     * @returns {(() => boolean) | null}
     */
    onLevelChange(listener) {
      return this._addBoundedListener(
        this._levelListeners,
        '_levelDispatchDepth',
        '_levelListenersDirty',
        listener,
        'levelChange'
      );
    }

    /**
     * Alias for `onLevelChange(listener)` for standard observer registration.
     *
     * @param {(nextLevel: string, prevLevel: string, totalBytes: number) => void} listener
     * @returns {(() => boolean) | null}
     */
    addListener(listener) {
      return this.onLevelChange(listener);
    }

    /**
     * Register a bounded trim-pass listener `(summary) => void`.
     * Returns an idempotent unsubscribe function, or `null` if destroyed or at `maxListeners`.
     *
     * @param {(summary: object) => void} listener
     * @returns {(() => boolean) | null}
     */
    onTrim(listener) {
      return this._addBoundedListener(
        this._trimListeners,
        '_trimDispatchDepth',
        '_trimListenersDirty',
        listener,
        'trim'
      );
    }

    /**
     * Register a bounded diagnostic warning listener `(message, meta) => void`.
     * Returns an idempotent unsubscribe function, or `null` if destroyed or at `maxListeners`.
     *
     * @param {(message: string, meta?: object) => void} listener
     * @returns {(() => boolean) | null}
     */
    onWarning(listener) {
      return this._addBoundedListener(
        this._warningListeners,
        '_warningDispatchDepth',
        '_warningListenersDirty',
        listener,
        'warning'
      );
    }

    /**
     * Remove a previously registered listener from level, trim, and warning registries.
     *
     * @param {Function} listener
     * @returns {boolean}
     */
    removeListener(listener) {
      let removed = false;
      if (
        this._removeBoundedListener(
          this._levelListeners,
          '_levelDispatchDepth',
          '_levelListenersDirty',
          listener
        )
      ) {
        removed = true;
      }
      if (
        this._removeBoundedListener(
          this._trimListeners,
          '_trimDispatchDepth',
          '_trimListenersDirty',
          listener
        )
      ) {
        removed = true;
      }
      if (
        this._removeBoundedListener(
          this._warningListeners,
          '_warningDispatchDepth',
          '_warningListenersDirty',
          listener
        )
      ) {
        removed = true;
      }
      return removed;
    }

    /**
     * Register a trimmable CPU memory pool.
     * Higher `priority` values are trimmed first.
     *
     * @param {{
     *   name: string,
     *   getBytes: () => number,
     *   trimToBytes: (targetBytes: number, level?: string) => (number | { reclaimedBytes?: number } | void),
     *   priority?: number,
     *   minRetainBytes?: number,
     * }} descriptor
     * @returns {boolean}
     */
    registerPool(descriptor) {
      if (this._destroyed) {
        return false;
      }
      if (!descriptor || typeof descriptor !== 'object') {
        throw new TypeError('registerPool expects a pool descriptor object');
      }
      const rawName = descriptor.name;
      if (typeof rawName !== 'string' || rawName.trim().length === 0) {
        throw new TypeError('pool.name must be a non-empty string');
      }
      const name = rawName.trim();
      if (typeof descriptor.getBytes !== 'function') {
        throw new TypeError(`pool '${name}' requires a getBytes() function`);
      }
      if (typeof descriptor.trimToBytes !== 'function') {
        throw new TypeError(`pool '${name}' requires a trimToBytes(targetBytes) function`);
      }
      const priority =
        descriptor.priority !== undefined ? descriptor.priority : 0;
      if (typeof priority !== 'number' || !Number.isFinite(priority)) {
        throw new RangeError(`pool '${name}' priority must be a finite number`);
      }
      const minRetainBytes =
        descriptor.minRetainBytes !== undefined
          ? assertNonNegativeInteger(descriptor.minRetainBytes, 'minRetainBytes')
          : 0;

      const existing = this._poolByName.get(name);
      if (existing) {
        existing.getBytes = descriptor.getBytes;
        existing.trimToBytes = descriptor.trimToBytes;
        existing.priority = priority;
        existing.minRetainBytes = minRetainBytes;
        this._pools.sort(comparePoolPriorityDesc);
        return true;
      }

      if (this._pools.length >= this._maxPools) {
        this._rejectedPools += 1;
        this._warn(`memory pool registry full (max ${this._maxPools}), ignoring '${name}'`, {
          pool: name,
          maxPools: this._maxPools,
        });
        return false;
      }

      const entry = {
        name,
        getBytes: descriptor.getBytes,
        trimToBytes: descriptor.trimToBytes,
        priority,
        minRetainBytes,
        order: this._nextOrder,
        lastBytes: 0,
        reclaimedBytes: 0,
        trimCalls: 0,
      };
      this._nextOrder += 1;
      this._poolByName.set(name, entry);
      this._pools.push(entry);
      this._pools.sort(comparePoolPriorityDesc);
      return true;
    }

    /**
     * Unregister a pool by name.
     *
     * @param {string} name
     * @returns {boolean}
     */
    unregisterPool(name) {
      if (typeof name !== 'string' || name.length === 0) {
        return false;
      }
      let key = name;
      let entry = this._poolByName.get(key);
      if (!entry) {
        const trimmed = name.trim();
        if (trimmed.length === 0 || trimmed === name) {
          return false;
        }
        key = trimmed;
        entry = this._poolByName.get(key);
        if (!entry) {
          return false;
        }
      }
      this._poolByName.delete(key);
      const idx = this._pools.indexOf(entry);
      if (idx !== -1) {
        this._pools.splice(idx, 1);
      }
      return true;
    }

    hasPool(name) {
      if (typeof name !== 'string' || name.length === 0) {
        return false;
      }
      if (this._poolByName.has(name)) {
        return true;
      }
      const trimmed = name.trim();
      return trimmed.length > 0 && trimmed !== name && this._poolByName.has(trimmed);
    }

    _warn(message, meta) {
      const list = this._warningListeners;
      if (list.length === 0) {
        return;
      }
      this._warningDispatchDepth += 1;
      try {
        const len = list.length;
        for (let i = 0; i < len; i += 1) {
          const fn = list[i];
          if (fn === null) continue;
          try {
            fn(message, meta);
          } catch (_) {
            this._listenerErrors += 1;
          }
        }
      } finally {
        this._warningDispatchDepth -= 1;
        if (this._warningDispatchDepth === 0 && this._warningListenersDirty) {
          compactNonNull(list);
          this._warningListenersDirty = false;
        }
      }
    }

    _readPoolBytes(pool) {
      try {
        const raw = pool.getBytes();
        const sanitized = sanitizeNonNegativeNumber(raw);
        pool.lastBytes = sanitized;
        return sanitized;
      } catch (err) {
        this._warn(`memory pool '${pool.name}' getBytes() failed`, { pool: pool.name });
        return 0;
      }
    }

    /**
     * Sum tracked CPU bytes across all registered pools with zero allocations.
     *
     * @returns {number}
     */
    getTotalBytes() {
      const pools = this._pools;
      let total = 0;
      for (let i = 0; i < pools.length; i += 1) {
        total += this._readPoolBytes(pools[i]);
      }
      return total;
    }

    _transitionLevel(nextLevel, totalBytes) {
      const prevLevel = this._level;
      if (nextLevel === prevLevel) {
        return;
      }
      const nowMs = this._cooldownMs > 0 ? this._safeNowMs() : 0;
      if (levelSeverity(nextLevel) > levelSeverity(prevLevel)) {
        this._lastEscalationTimeMs = nowMs;
      }
      this._lastTransitionTimeMs = nowMs;
      this._level = nextLevel;
      this._levelTransitions += 1;

      const list = this._levelListeners;
      if (list.length === 0) {
        return;
      }
      this._levelDispatchDepth += 1;
      try {
        const len = list.length;
        for (let i = 0; i < len; i += 1) {
          const fn = list[i];
          if (fn === null) continue;
          try {
            fn(nextLevel, prevLevel, totalBytes);
          } catch (_) {
            this._listenerErrors += 1;
          }
        }
      } finally {
        this._levelDispatchDepth -= 1;
        if (this._levelDispatchDepth === 0 && this._levelListenersDirty) {
          compactNonNull(list);
          this._levelListenersDirty = false;
        }
      }
    }

    _emitTrim(summary) {
      const list = this._trimListeners;
      if (list.length === 0) {
        return;
      }
      this._trimDispatchDepth += 1;
      try {
        const len = list.length;
        for (let i = 0; i < len; i += 1) {
          const fn = list[i];
          if (fn === null) continue;
          try {
            fn(summary);
          } catch (_) {
            this._listenerErrors += 1;
          }
        }
      } finally {
        this._trimDispatchDepth -= 1;
        if (this._trimDispatchDepth === 0 && this._trimListenersDirty) {
          compactNonNull(list);
          this._trimListenersDirty = false;
        }
      }
    }

    /**
     * Evaluate the next pressure tier with upward immediacy, downward hysteresis, and
     * optional de-escalation cooldown (`cooldownMs`).
     * Upward transitions (`normal -> moderate -> high -> critical`) take effect immediately on
     * spikes; downward transitions require `totalBytes` to fall to or below the recovery watermark
     * for `minRecoverySamples` consecutive evaluations AND `cooldownMs` to have elapsed since
     * the last escalation, preventing border oscillation thrashing.
     */
    _evaluateLevelWithHysteresis(totalBytes) {
      if (totalBytes > this._hardLimitBytes) {
        this._recoveryStreak = 0;
        this._transitionLevel(PRESSURE_LEVEL.CRITICAL, totalBytes);
        return this._level;
      }

      if (this._level === PRESSURE_LEVEL.CRITICAL) {
        if (totalBytes > this._moderateRecoveryBytes) {
          this._recoveryStreak = 0;
          return this._level;
        }
        if (this._cooldownMs > 0 && this._isDeescalationCooldownActive(this._safeNowMs())) {
          this._cooldownSuppressedRecoveries += 1;
          return this._level;
        }
        this._recoveryStreak += 1;
        if (this._recoveryStreak < this._minRecoverySamples) {
          return this._level;
        }
        this._recoveryStreak = 0;
        let nextAfterCritical;
        if (this._highLimitBytes !== null && totalBytes > this._highRecoveryBytes) {
          nextAfterCritical = PRESSURE_LEVEL.HIGH;
        } else if (totalBytes <= this._normalRecoveryBytes) {
          nextAfterCritical = PRESSURE_LEVEL.NORMAL;
        } else {
          nextAfterCritical = PRESSURE_LEVEL.MODERATE;
        }
        this._transitionLevel(nextAfterCritical, totalBytes);
        return this._level;
      }

      if (this._highLimitBytes !== null && totalBytes > this._highLimitBytes) {
        this._recoveryStreak = 0;
        this._transitionLevel(PRESSURE_LEVEL.HIGH, totalBytes);
        return this._level;
      }

      if (this._level === PRESSURE_LEVEL.HIGH) {
        const highWatermark =
          this._highLimitBytes !== null ? this._highRecoveryBytes : this._moderateRecoveryBytes;
        if (totalBytes > highWatermark) {
          this._recoveryStreak = 0;
          return this._level;
        }
        if (this._cooldownMs > 0 && this._isDeescalationCooldownActive(this._safeNowMs())) {
          this._cooldownSuppressedRecoveries += 1;
          return this._level;
        }
        this._recoveryStreak += 1;
        if (this._recoveryStreak < this._minRecoverySamples) {
          return this._level;
        }
        this._recoveryStreak = 0;
        const nextAfterHigh =
          totalBytes <= this._normalRecoveryBytes
            ? PRESSURE_LEVEL.NORMAL
            : PRESSURE_LEVEL.MODERATE;
        this._transitionLevel(nextAfterHigh, totalBytes);
        return this._level;
      }

      if (totalBytes > this._softLimitBytes) {
        this._recoveryStreak = 0;
        this._transitionLevel(PRESSURE_LEVEL.MODERATE, totalBytes);
        return this._level;
      }

      if (this._level === PRESSURE_LEVEL.MODERATE) {
        if (totalBytes > this._normalRecoveryBytes) {
          this._recoveryStreak = 0;
          return this._level;
        }
        if (this._cooldownMs > 0 && this._isDeescalationCooldownActive(this._safeNowMs())) {
          this._cooldownSuppressedRecoveries += 1;
          return this._level;
        }
        this._recoveryStreak += 1;
        if (this._recoveryStreak < this._minRecoverySamples) {
          return this._level;
        }
        this._recoveryStreak = 0;
        this._transitionLevel(PRESSURE_LEVEL.NORMAL, totalBytes);
        return this._level;
      }

      this._recoveryStreak = 0;
      return this._level;
    }

    /**
     * Zero-allocation steady-state hook invoked after a tracked pool grows by `deltaBytes`.
     * Immediately returns `0` when total tracked bytes remain within `softLimitBytes`.
     * When `softLimitBytes`, `highLimitBytes`, or `hardLimitBytes` is exceeded, deterministically
     * trims pools in priority order and returns reclaimed bytes.
     *
     * @param {number} [deltaBytes=0]
     * @returns {number} Bytes reclaimed during this notification (0 in steady state).
     */
    notifyAllocation(deltaBytes = 0) {
      if (this._destroyed || this._pools.length === 0) {
        return 0;
      }
      if (typeof deltaBytes === 'number' && deltaBytes < 0) {
        return 0;
      }
      const total = this.getTotalBytes();
      if (total <= this._softLimitBytes) {
        if (this._level !== PRESSURE_LEVEL.NORMAL) {
          this._evaluateLevelWithHysteresis(total);
        }
        return 0;
      }

      const hitHardLimit = total > this._hardLimitBytes;
      if (hitHardLimit) {
        this._hardLimitEvents += 1;
        this._pressureEvents += 1;
        this._recoveryStreak = 0;
        const prevSev = levelSeverity(this._level);
        this._transitionLevel(PRESSURE_LEVEL.CRITICAL, total);
        if (
          this._trimCooldownMs > 0 &&
          prevSev >= levelSeverity(PRESSURE_LEVEL.CRITICAL) &&
          this._lastTrimLevelSeverity >= levelSeverity(PRESSURE_LEVEL.CRITICAL) &&
          Number.isFinite(this._lastTrimTimeMs)
        ) {
          const elapsed = this._safeNowMs() - this._lastTrimTimeMs;
          if (elapsed >= 0 && elapsed < this._trimCooldownMs) {
            this._cooldownSkippedTrims += 1;
            return 0;
          }
        }
        const hardTarget =
          this._softLimitBytes < this._hardLimitBytes
            ? this._softLimitBytes
            : this._moderateTargetBytes;
        return this._trimPoolsToTargetRaw(total, hardTarget, PRESSURE_LEVEL.CRITICAL);
      }

      const hitHighLimit = this._highLimitBytes !== null && total > this._highLimitBytes;
      const targetLevel = hitHighLimit ? PRESSURE_LEVEL.HIGH : PRESSURE_LEVEL.MODERATE;
      const targetSev = levelSeverity(targetLevel);
      const prevSev = levelSeverity(this._level);

      this._recoveryStreak = 0;
      if (targetSev > prevSev) {
        this._transitionLevel(targetLevel, total);
      }
      if (
        this._trimCooldownMs > 0 &&
        targetSev <= prevSev &&
        targetSev <= this._lastTrimLevelSeverity &&
        Number.isFinite(this._lastTrimTimeMs)
      ) {
        const elapsed = this._safeNowMs() - this._lastTrimTimeMs;
        if (elapsed >= 0 && elapsed < this._trimCooldownMs) {
          this._cooldownSkippedTrims += 1;
          return 0;
        }
      }
      const trimTarget = hitHighLimit ? this._highTargetBytes : this._softLimitBytes;
      return this._trimPoolsToTargetRaw(total, trimTarget, targetLevel);
    }

    /**
     * Internal trim loop returning only reclaimed bytes (avoids allocating a summary object
     * unless `onTrim` listeners are installed).
     */
    _trimPoolsToTargetRaw(initialTotal, targetBytes, level) {
      const pools = this._pools;
      let currentTotal = initialTotal;
      if (currentTotal <= targetBytes || pools.length === 0) {
        this._lastTrimPoolsTrimmed = 0;
        this._lastTrimFinalTotal = currentTotal;
        return 0;
      }

      let reclaimedTotal = 0;
      let poolsTrimmed = 0;
      const allowZeroRetain = level === PRESSURE_LEVEL.CRITICAL;

      for (let i = 0; i < pools.length && currentTotal > targetBytes; i += 1) {
        const pool = pools[i];
        const beforePoolBytes = this._readPoolBytes(pool);
        if (beforePoolBytes <= 0) {
          continue;
        }
        const excess = currentTotal - targetBytes;
        const minRetain = allowZeroRetain ? 0 : Math.min(beforePoolBytes, pool.minRetainBytes);
        const poolTarget = Math.max(minRetain, beforePoolBytes - excess);
        if (poolTarget >= beforePoolBytes) {
          continue;
        }

        let reportedReclaimed = 0;
        try {
          const res = pool.trimToBytes(poolTarget, level);
          if (typeof res === 'number' && Number.isFinite(res) && res > 0) {
            reportedReclaimed = Math.floor(res);
          } else if (
            res &&
            typeof res === 'object' &&
            typeof res.reclaimedBytes === 'number' &&
            Number.isFinite(res.reclaimedBytes) &&
            res.reclaimedBytes > 0
          ) {
            reportedReclaimed = Math.floor(res.reclaimedBytes);
          }
        } catch (_) {
          this._warn(`memory pool '${pool.name}' trimToBytes() failed`, { pool: pool.name });
          continue;
        }

        const afterPoolBytes = this._readPoolBytes(pool);
        const measuredReclaimed =
          beforePoolBytes > afterPoolBytes ? beforePoolBytes - afterPoolBytes : 0;
        const reclaimed =
          measuredReclaimed > 0
            ? measuredReclaimed
            : Math.min(beforePoolBytes, reportedReclaimed);

        pool.trimCalls += 1;
        if (reclaimed > 0) {
          pool.reclaimedBytes += reclaimed;
          reclaimedTotal += reclaimed;
          poolsTrimmed += 1;
          currentTotal = Math.max(0, currentTotal - reclaimed);
        }
      }

      this._trimPasses += 1;
      this._bytesReclaimed += reclaimedTotal;
      if (this._trimCooldownMs > 0) {
        this._lastTrimTimeMs = this._safeNowMs();
      }
      this._lastTrimLevelSeverity = levelSeverity(level);

      const finalTotal = this.getTotalBytes();
      this._lastTrimPoolsTrimmed = poolsTrimmed;
      this._lastTrimFinalTotal = finalTotal;

      this._evaluateLevelWithHysteresis(finalTotal);

      if (this._trimListeners.length > 0 && reclaimedTotal > 0) {
        this._emitTrim({
          level,
          bytesBefore: initialTotal,
          bytesAfter: finalTotal,
          bytesReclaimed: reclaimedTotal,
          targetBytes,
          poolsTrimmed,
        });
      }

      return reclaimedTotal;
    }

    /**
     * Enforce the configured soft/hard budget (or an explicit `targetBytes` cap),
     * trimming registered pools in descending priority order until within target.
     *
     * @param {number | { targetBytes?: number, level?: string }} [targetOrOptions]
     * @returns {{
     *   trimmed: boolean,
     *   level: string,
     *   bytesBefore: number,
     *   bytesAfter: number,
     *   bytesReclaimed: number,
     *   targetBytes: number,
     *   poolsTrimmed: number,
     * }}
     */
    enforceBudget(targetOrOptions) {
      if (this._destroyed) {
        return {
          trimmed: false,
          level: this._level,
          bytesBefore: 0,
          bytesAfter: 0,
          bytesReclaimed: 0,
          targetBytes: 0,
          poolsTrimmed: 0,
        };
      }

      let explicitTarget = null;
      let explicitLevel = null;
      if (typeof targetOrOptions === 'number') {
        explicitTarget = assertNonNegativeInteger(targetOrOptions, 'targetBytes');
      } else if (targetOrOptions && typeof targetOrOptions === 'object') {
        if (targetOrOptions.targetBytes !== undefined) {
          explicitTarget = assertNonNegativeInteger(targetOrOptions.targetBytes, 'targetBytes');
        }
        if (targetOrOptions.level !== undefined) {
          explicitLevel = normalizePressureLevel(targetOrOptions.level);
        }
      }

      const bytesBefore = this.getTotalBytes();
      const hitHardLimit = bytesBefore > this._hardLimitBytes;
      let targetBytes = explicitTarget !== null ? explicitTarget : this._softLimitBytes;
      let effectiveLevel = explicitLevel || this._level;

      if (hitHardLimit) {
        this._hardLimitEvents += 1;
        if (explicitLevel === null) {
          this._pressureEvents += 1;
          effectiveLevel = PRESSURE_LEVEL.CRITICAL;
        }
        if (explicitTarget === null && this._softLimitBytes >= this._hardLimitBytes) {
          targetBytes = this._moderateTargetBytes;
        }
      } else if (
        this._highLimitBytes !== null &&
        bytesBefore > this._highLimitBytes &&
        explicitLevel === null
      ) {
        effectiveLevel = PRESSURE_LEVEL.HIGH;
      } else if (bytesBefore > this._softLimitBytes && explicitLevel === null) {
        effectiveLevel = PRESSURE_LEVEL.MODERATE;
      }

      if (bytesBefore <= targetBytes) {
        this._evaluateLevelWithHysteresis(bytesBefore);
        return {
          trimmed: false,
          level: this._level,
          bytesBefore,
          bytesAfter: bytesBefore,
          bytesReclaimed: 0,
          targetBytes,
          poolsTrimmed: 0,
        };
      }

      if (effectiveLevel !== this._level && effectiveLevel !== PRESSURE_LEVEL.NORMAL) {
        this._recoveryStreak = 0;
        this._transitionLevel(effectiveLevel, bytesBefore);
      }

      const bytesReclaimed = this._trimPoolsToTargetRaw(bytesBefore, targetBytes, effectiveLevel);
      const bytesAfter = this._lastTrimFinalTotal;
      const poolsTrimmed = this._lastTrimPoolsTrimmed;

      return {
        trimmed: bytesReclaimed > 0,
        level: this._level,
        bytesBefore,
        bytesAfter,
        bytesReclaimed,
        targetBytes,
        poolsTrimmed,
      };
    }

    /**
     * Apply an explicit memory-pressure level (`'none' | 'normal' | 'moderate' | 'high' | 'critical'`).
     * Strictly trims only registered CPU-side trimmable pools in descending priority order.
     *
     * @param {'none' | 'normal' | 'moderate' | 'high' | 'critical'} level
     * @param {{ targetBytes?: number, force?: boolean }} [options]
     * @returns {{
     *   trimmed: boolean,
     *   level: string,
     *   requestedLevel: string,
     *   bytesBefore: number,
     *   bytesAfter: number,
     *   bytesReclaimed: number,
     *   targetBytes: number,
     *   poolsTrimmed: number,
     * }}
     */
    applyPressure(level, options) {
      const normalized = normalizePressureLevel(level);
      if (this._destroyed) {
        return {
          trimmed: false,
          level: PRESSURE_LEVEL.NORMAL,
          requestedLevel: normalized,
          bytesBefore: 0,
          bytesAfter: 0,
          bytesReclaimed: 0,
          targetBytes: 0,
          poolsTrimmed: 0,
        };
      }

      const force = Boolean(options && typeof options === 'object' && options.force === true);
      if (
        normalized === PRESSURE_LEVEL.MODERATE ||
        normalized === PRESSURE_LEVEL.HIGH ||
        normalized === PRESSURE_LEVEL.CRITICAL
      ) {
        this._pressureEvents += 1;
      }

      let targetBytes;
      if (options && typeof options === 'object' && options.targetBytes !== undefined) {
        targetBytes = assertNonNegativeInteger(options.targetBytes, 'targetBytes');
      } else if (normalized === PRESSURE_LEVEL.CRITICAL) {
        targetBytes = this._criticalTargetBytes;
      } else if (normalized === PRESSURE_LEVEL.HIGH) {
        targetBytes = this._highTargetBytes;
      } else if (normalized === PRESSURE_LEVEL.MODERATE) {
        targetBytes = this._moderateTargetBytes;
      } else {
        targetBytes = this._softLimitBytes;
      }

      const bytesBefore = this.getTotalBytes();
      const targetSev = levelSeverity(normalized);
      const currentSev = levelSeverity(this._level);
      const cooldownBlocksDeescalation =
        !force &&
        targetSev < currentSev &&
        this._cooldownMs > 0 &&
        this._isDeescalationCooldownActive(this._safeNowMs());

      if (bytesBefore <= targetBytes) {
        if (cooldownBlocksDeescalation) {
          this._cooldownSuppressedRecoveries += 1;
        } else {
          this._recoveryStreak = 0;
          this._transitionLevel(
            normalized === PRESSURE_LEVEL.NORMAL ? PRESSURE_LEVEL.NORMAL : normalized,
            bytesBefore
          );
        }
        return {
          trimmed: false,
          level: this._level,
          requestedLevel: normalized,
          bytesBefore,
          bytesAfter: bytesBefore,
          bytesReclaimed: 0,
          targetBytes,
          poolsTrimmed: 0,
        };
      }

      if (normalized !== PRESSURE_LEVEL.NORMAL) {
        if (cooldownBlocksDeescalation) {
          this._cooldownSuppressedRecoveries += 1;
        } else {
          this._recoveryStreak = 0;
          this._transitionLevel(normalized, bytesBefore);
        }
      }

      const bytesReclaimed = this._trimPoolsToTargetRaw(bytesBefore, targetBytes, normalized);
      const bytesAfter = this._lastTrimFinalTotal;
      const poolsTrimmed = this._lastTrimPoolsTrimmed;

      if (normalized === PRESSURE_LEVEL.NORMAL && bytesAfter <= this._softLimitBytes) {
        if (
          !force &&
          this._cooldownMs > 0 &&
          levelSeverity(this._level) > 0 &&
          this._isDeescalationCooldownActive(this._safeNowMs())
        ) {
          this._cooldownSuppressedRecoveries += 1;
        } else {
          this._recoveryStreak = 0;
          this._transitionLevel(PRESSURE_LEVEL.NORMAL, bytesAfter);
        }
      }

      return {
        trimmed: bytesReclaimed > 0,
        level: this._level,
        requestedLevel: normalized,
        bytesBefore,
        bytesAfter,
        bytesReclaimed,
        targetBytes,
        poolsTrimmed,
      };
    }

    /**
     * Return a fresh sanitized telemetry snapshot.
     */
    getStats() {
      const pools = this._pools;
      const poolBreakdown = {};
      let totalBytes = 0;
      for (let i = 0; i < pools.length; i += 1) {
        const pool = pools[i];
        const bytes = this._readPoolBytes(pool);
        totalBytes += bytes;
        poolBreakdown[pool.name] = {
          bytes,
          priority: pool.priority,
          reclaimedBytes: pool.reclaimedBytes,
          trimCalls: pool.trimCalls,
        };
      }

      return {
        totalBytes,
        softLimitBytes: this._softLimitBytes,
        highLimitBytes: this._highLimitBytes,
        hardLimitBytes: this._hardLimitBytes,
        moderateTargetBytes: this._moderateTargetBytes,
        highTargetBytes: this._highTargetBytes,
        criticalTargetBytes: this._criticalTargetBytes,
        hysteresisRatio: this._hysteresisRatio,
        normalRecoveryBytes: this._normalRecoveryBytes,
        moderateRecoveryBytes: this._moderateRecoveryBytes,
        highRecoveryBytes: this._highRecoveryBytes,
        minRecoverySamples: this._minRecoverySamples,
        cooldownMs: this._cooldownMs,
        trimCooldownMs: this._trimCooldownMs,
        cooldownSuppressedRecoveries: this._cooldownSuppressedRecoveries,
        cooldownSkippedTrims: this._cooldownSkippedTrims,
        recoveryStreak: this._recoveryStreak,
        level: this._level,
        levelTransitions: this._levelTransitions,
        trimPasses: this._trimPasses,
        bytesReclaimed: this._bytesReclaimed,
        pressureEvents: this._pressureEvents,
        hardLimitEvents: this._hardLimitEvents,
        maxPools: this._maxPools,
        maxListeners: this._maxListeners,
        listenerCount: countNonNull(this._levelListeners),
        listenerErrors: this._listenerErrors,
        rejectedListeners: this._rejectedListeners,
        rejectedPools: this._rejectedPools,
        losslessOnly: true,
        visualDowngradeAllowed: false,
        poolCount: pools.length,
        poolBreakdown,
      };
    }

    /**
     * Reset transient pressure state (e.g. on device rebind) while keeping registered pools
     * and listeners intact. Pass `{ resetCounters: true }` to also zero cumulative telemetry
     * counters.
     *
     * @param {{ resetCounters?: boolean }} [options]
     */
    reset(options) {
      this._level = PRESSURE_LEVEL.NORMAL;
      this._recoveryStreak = 0;
      this._lastEscalationTimeMs = -Infinity;
      this._lastTransitionTimeMs = -Infinity;
      this._lastTrimTimeMs = -Infinity;
      this._lastTrimLevelSeverity = 0;
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._levelTransitions = 0;
        this._trimPasses = 0;
        this._bytesReclaimed = 0;
        this._pressureEvents = 0;
        this._hardLimitEvents = 0;
        this._listenerErrors = 0;
        this._rejectedListeners = 0;
        this._rejectedPools = 0;
        this._cooldownSuppressedRecoveries = 0;
        this._cooldownSkippedTrims = 0;
        for (let i = 0; i < this._pools.length; i += 1) {
          this._pools[i].reclaimedBytes = 0;
          this._pools[i].trimCalls = 0;
        }
      }
    }

    /**
     * Alias for `reset()` during WebGPU device-loss recovery.
     */
    onDeviceLost(options) {
      this.reset(options);
    }

    /**
     * Unregister all pools and reset transient pressure state.
     */
    clear() {
      this._pools.length = 0;
      this._poolByName.clear();
      this._level = PRESSURE_LEVEL.NORMAL;
      this._recoveryStreak = 0;
      this._lastEscalationTimeMs = -Infinity;
      this._lastTransitionTimeMs = -Infinity;
      this._lastTrimTimeMs = -Infinity;
      this._lastTrimLevelSeverity = 0;
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
    }

    /**
     * Permanently release all pool and listener references on worker teardown.
     */
    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.clear();
      if (this._levelDispatchDepth > 0) {
        this._levelListeners.fill(null);
        this._levelListenersDirty = true;
      } else {
        this._levelListeners.length = 0;
      }
      if (this._trimDispatchDepth > 0) {
        this._trimListeners.fill(null);
        this._trimListenersDirty = true;
      } else {
        this._trimListeners.length = 0;
      }
      if (this._warningDispatchDepth > 0) {
        this._warningListeners.fill(null);
        this._warningListenersDirty = true;
      } else {
        this._warningListeners.length = 0;
      }
      this._onTrim = null;
      this._onWarning = null;
      this._onLevelChange = null;
    }
  }

  function createMemoryPressureController(options) {
    return new MemoryPressureController(options);
  }

  const exportedApi = Object.freeze({
    DEFAULT_SOFT_LIMIT_BYTES,
    DEFAULT_HARD_LIMIT_BYTES,
    DEFAULT_HYSTERESIS_RATIO,
    DEFAULT_MIN_RECOVERY_SAMPLES,
    DEFAULT_COOLDOWN_MS,
    DEFAULT_TRIM_COOLDOWN_MS,
    DEFAULT_MAX_POOLS,
    DEFAULT_MAX_LISTENERS,
    PRESSURE_LEVEL,
    normalizePressureLevel,
    MemoryPressureController,
    createMemoryPressureController,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6MemoryPressure = exportedApi;
  } else if (root) {
    root.PlayGta6MemoryPressure = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
