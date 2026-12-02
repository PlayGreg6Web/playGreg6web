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

  const PRESSURE_LEVEL = Object.freeze({
    NORMAL: 'normal',
    MODERATE: 'moderate',
    CRITICAL: 'critical',
  });

  function assertNonNegativeInteger(value, name) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative integer, got ${value}`);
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

  function computeRecoveryWatermarks(softLimitBytes, hardLimitBytes, hysteresisRatio, opts) {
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

    return { normalRecoveryBytes, moderateRecoveryBytes };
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
        `pressure level must be 'normal', 'moderate', or 'critical', got ${String(level)}`
      );
    }
    if (
      level === PRESSURE_LEVEL.NORMAL ||
      level === PRESSURE_LEVEL.MODERATE ||
      level === PRESSURE_LEVEL.CRITICAL
    ) {
      return level;
    }
    const normalized = level.trim().toLowerCase();
    if (normalized === 'low') {
      return PRESSURE_LEVEL.NORMAL;
    }
    if (normalized === 'elevated' || normalized === 'high') {
      return PRESSURE_LEVEL.MODERATE;
    }
    if (
      normalized !== PRESSURE_LEVEL.NORMAL &&
      normalized !== PRESSURE_LEVEL.MODERATE &&
      normalized !== PRESSURE_LEVEL.CRITICAL
    ) {
      throw new RangeError(
        `pressure level must be 'normal', 'moderate', or 'critical', got ${level}`
      );
    }
    return normalized;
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

      const moderateTargetBytes =
        opts.moderateTargetBytes !== undefined
          ? assertNonNegativeInteger(opts.moderateTargetBytes, 'moderateTargetBytes')
          : Math.floor(softLimitBytes * 0.5);
      const criticalTargetBytes =
        opts.criticalTargetBytes !== undefined
          ? assertNonNegativeInteger(opts.criticalTargetBytes, 'criticalTargetBytes')
          : 0;
      const hysteresisRatio =
        opts.hysteresisRatio !== undefined
          ? assertHysteresisRatio(opts.hysteresisRatio)
          : DEFAULT_HYSTERESIS_RATIO;
      const minRecoverySamples =
        opts.minRecoverySamples !== undefined
          ? assertPositiveInteger(opts.minRecoverySamples, 'minRecoverySamples')
          : DEFAULT_MIN_RECOVERY_SAMPLES;
      const watermarks = computeRecoveryWatermarks(
        softLimitBytes,
        hardLimitBytes,
        hysteresisRatio,
        opts
      );

      this._softLimitBytes = softLimitBytes;
      this._hardLimitBytes = hardLimitBytes;
      this._moderateTargetBytes = Math.min(moderateTargetBytes, softLimitBytes);
      this._criticalTargetBytes = Math.min(criticalTargetBytes, this._moderateTargetBytes);
      this._hysteresisRatio = hysteresisRatio;
      this._normalRecoveryBytes = watermarks.normalRecoveryBytes;
      this._moderateRecoveryBytes = watermarks.moderateRecoveryBytes;
      this._minRecoverySamples = minRecoverySamples;
      this._recoveryStreak = 0;

      this._onTrim = typeof opts.onTrim === 'function' ? opts.onTrim : null;
      this._onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
      this._onLevelChange = typeof opts.onLevelChange === 'function' ? opts.onLevelChange : null;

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
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
      this._destroyed = false;
    }

    get softLimitBytes() {
      return this._softLimitBytes;
    }

    get hardLimitBytes() {
      return this._hardLimitBytes;
    }

    get moderateTargetBytes() {
      return this._moderateTargetBytes;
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

    get minRecoverySamples() {
      return this._minRecoverySamples;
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

    /**
     * Update soft/hard budget limits at runtime.
     *
     * @param {{
     *   softLimitBytes?: number,
     *   hardLimitBytes?: number,
     *   moderateTargetBytes?: number,
     *   criticalTargetBytes?: number,
     *   hysteresisRatio?: number,
     *   normalRecoveryBytes?: number,
     *   moderateRecoveryBytes?: number,
     *   minRecoverySamples?: number,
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
      const nextModerate =
        limits.moderateTargetBytes !== undefined
          ? assertNonNegativeInteger(limits.moderateTargetBytes, 'moderateTargetBytes')
          : Math.floor(nextSoft * 0.5);
      const nextCritical =
        limits.criticalTargetBytes !== undefined
          ? assertNonNegativeInteger(limits.criticalTargetBytes, 'criticalTargetBytes')
          : Math.min(this._criticalTargetBytes, nextModerate);
      const nextHysteresisRatio =
        limits.hysteresisRatio !== undefined
          ? assertHysteresisRatio(limits.hysteresisRatio)
          : this._hysteresisRatio;
      const nextMinRecoverySamples =
        limits.minRecoverySamples !== undefined
          ? assertPositiveInteger(limits.minRecoverySamples, 'minRecoverySamples')
          : this._minRecoverySamples;
      const watermarks = computeRecoveryWatermarks(
        nextSoft,
        nextHard,
        nextHysteresisRatio,
        limits
      );

      this._softLimitBytes = nextSoft;
      this._hardLimitBytes = nextHard;
      this._moderateTargetBytes = Math.min(nextModerate, nextSoft);
      this._criticalTargetBytes = Math.min(nextCritical, this._moderateTargetBytes);
      this._hysteresisRatio = nextHysteresisRatio;
      this._normalRecoveryBytes = watermarks.normalRecoveryBytes;
      this._moderateRecoveryBytes = watermarks.moderateRecoveryBytes;
      this._minRecoverySamples = nextMinRecoverySamples;
      this._recoveryStreak = 0;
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
      const entry = this._poolByName.get(name);
      if (!entry) {
        return false;
      }
      this._poolByName.delete(name);
      const idx = this._pools.indexOf(entry);
      if (idx !== -1) {
        this._pools.splice(idx, 1);
      }
      return true;
    }

    hasPool(name) {
      return typeof name === 'string' && this._poolByName.has(name);
    }

    _warn(message, meta) {
      if (this._onWarning !== null) {
        try {
          this._onWarning(message, meta);
        } catch (_) {
          // Diagnostic hooks must never disrupt memory-pressure handling.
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
      this._level = nextLevel;
      this._levelTransitions += 1;
      if (this._onLevelChange !== null) {
        try {
          this._onLevelChange(nextLevel, prevLevel, totalBytes);
        } catch (_) {
          // Diagnostic hooks must never disrupt memory-pressure handling.
        }
      }
    }

    /**
     * Evaluate the next pressure tier with upward immediacy and downward hysteresis.
     * Upward transitions (`normal -> moderate -> critical`) take effect immediately on spikes;
     * downward transitions require `totalBytes` to fall to or below the recovery watermark for
     * `minRecoverySamples` consecutive evaluations, preventing border oscillation thrashing.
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
        this._recoveryStreak += 1;
        if (this._recoveryStreak < this._minRecoverySamples) {
          return this._level;
        }
        this._recoveryStreak = 0;
        const nextAfterCritical =
          totalBytes <= this._normalRecoveryBytes
            ? PRESSURE_LEVEL.NORMAL
            : PRESSURE_LEVEL.MODERATE;
        this._transitionLevel(nextAfterCritical, totalBytes);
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
     * When `softLimitBytes` or `hardLimitBytes` is exceeded, deterministically trims pools
     * in priority order and returns reclaimed bytes.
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
        this._transitionLevel(PRESSURE_LEVEL.CRITICAL, total);
        const hardTarget =
          this._softLimitBytes < this._hardLimitBytes
            ? this._softLimitBytes
            : this._moderateTargetBytes;
        return this._trimPoolsToTargetRaw(total, hardTarget, PRESSURE_LEVEL.CRITICAL);
      }

      this._recoveryStreak = 0;
      this._transitionLevel(PRESSURE_LEVEL.MODERATE, total);
      return this._trimPoolsToTargetRaw(total, this._softLimitBytes, PRESSURE_LEVEL.MODERATE);
    }

    /**
     * Internal trim loop returning only reclaimed bytes (avoids allocating a summary object
     * unless `onTrim` is installed).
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

      const finalTotal = this.getTotalBytes();
      this._lastTrimPoolsTrimmed = poolsTrimmed;
      this._lastTrimFinalTotal = finalTotal;

      this._evaluateLevelWithHysteresis(finalTotal);

      if (this._onTrim !== null && reclaimedTotal > 0) {
        try {
          this._onTrim({
            level,
            bytesBefore: initialTotal,
            bytesAfter: finalTotal,
            bytesReclaimed: reclaimedTotal,
            targetBytes,
            poolsTrimmed,
          });
        } catch (_) {
          // Never let observer callbacks throw into the caller.
        }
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
     * Apply an explicit memory-pressure level (`'normal' | 'moderate' | 'critical'`).
     * Strictly trims only registered CPU-side trimmable pools in descending priority order.
     *
     * @param {'normal' | 'moderate' | 'critical'} level
     * @param {{ targetBytes?: number }} [options]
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

      if (normalized === PRESSURE_LEVEL.MODERATE || normalized === PRESSURE_LEVEL.CRITICAL) {
        this._pressureEvents += 1;
      }

      let targetBytes;
      if (options && typeof options === 'object' && options.targetBytes !== undefined) {
        targetBytes = assertNonNegativeInteger(options.targetBytes, 'targetBytes');
      } else if (normalized === PRESSURE_LEVEL.CRITICAL) {
        targetBytes = this._criticalTargetBytes;
      } else if (normalized === PRESSURE_LEVEL.MODERATE) {
        targetBytes = this._moderateTargetBytes;
      } else {
        targetBytes = this._softLimitBytes;
      }

      const bytesBefore = this.getTotalBytes();
      if (bytesBefore <= targetBytes) {
        this._recoveryStreak = 0;
        this._transitionLevel(
          normalized === PRESSURE_LEVEL.NORMAL ? PRESSURE_LEVEL.NORMAL : normalized,
          bytesBefore
        );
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
        this._recoveryStreak = 0;
        this._transitionLevel(normalized, bytesBefore);
      }

      const bytesReclaimed = this._trimPoolsToTargetRaw(bytesBefore, targetBytes, normalized);
      const bytesAfter = this._lastTrimFinalTotal;
      const poolsTrimmed = this._lastTrimPoolsTrimmed;

      if (normalized === PRESSURE_LEVEL.NORMAL && bytesAfter <= this._softLimitBytes) {
        this._recoveryStreak = 0;
        this._transitionLevel(PRESSURE_LEVEL.NORMAL, bytesAfter);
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
        hardLimitBytes: this._hardLimitBytes,
        moderateTargetBytes: this._moderateTargetBytes,
        criticalTargetBytes: this._criticalTargetBytes,
        hysteresisRatio: this._hysteresisRatio,
        normalRecoveryBytes: this._normalRecoveryBytes,
        moderateRecoveryBytes: this._moderateRecoveryBytes,
        minRecoverySamples: this._minRecoverySamples,
        recoveryStreak: this._recoveryStreak,
        level: this._level,
        levelTransitions: this._levelTransitions,
        trimPasses: this._trimPasses,
        bytesReclaimed: this._bytesReclaimed,
        pressureEvents: this._pressureEvents,
        hardLimitEvents: this._hardLimitEvents,
        losslessOnly: true,
        visualDowngradeAllowed: false,
        poolCount: pools.length,
        poolBreakdown,
      };
    }

    /**
     * Reset transient pressure state (e.g. on device rebind) while keeping registered pools intact.
     * Pass `{ resetCounters: true }` to also zero cumulative telemetry counters.
     *
     * @param {{ resetCounters?: boolean }} [options]
     */
    reset(options) {
      this._level = PRESSURE_LEVEL.NORMAL;
      this._recoveryStreak = 0;
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._levelTransitions = 0;
        this._trimPasses = 0;
        this._bytesReclaimed = 0;
        this._pressureEvents = 0;
        this._hardLimitEvents = 0;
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
      this._lastTrimPoolsTrimmed = 0;
      this._lastTrimFinalTotal = 0;
    }

    /**
     * Permanently release all pool references on worker teardown.
     */
    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.clear();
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
    PRESSURE_LEVEL,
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
