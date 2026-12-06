// Transient WebGPU / D3D12 OOM classification & bounded retry controller for AsyncPipelineCache.
//
// Prevents transient VRAM spikes (e.g. D3D12 E_OUTOFMEMORY / 0x8007000E / GPUOutOfMemoryError)
// from permanently quarantining critical 3D compute/render pipelines (such as GPU culling) for
// the rest of the session. Dual classic Web Worker (importScripts -> globalThis) and Node CJS.

(function (root) {
  'use strict';

  const DEFAULT_MAX_OOM_RETRIES = 3;
  const DEFAULT_OOM_RETRY_DELAY_MS = 500;
  const DEFAULT_MAX_OOM_RETRY_DELAY_MS = 4000;
  const DEFAULT_MAX_OOM_TRACKED_KEYS = 512;

  const OOM_ERROR_PATTERN =
    /\bE_OUTOFMEMORY\b|0x8007000e|\bout\s+of\s+(?:video\s+|gpu\s+)?memory\b|\bGPUOutOfMemoryError\b/i;

  function isOutOfMemoryError(err, depth = 0) {
    if (!err || depth > 4) return false;
    if (typeof err === 'string') return OOM_ERROR_PATTERN.test(err);
    if (typeof err !== 'object') return false;
    if (typeof GPUOutOfMemoryError === 'function' && err instanceof GPUOutOfMemoryError) {
      return true;
    }
    if (typeof err.name === 'string' && err.name === 'GPUOutOfMemoryError') {
      return true;
    }
    if (typeof err.message === 'string' && OOM_ERROR_PATTERN.test(err.message)) {
      return true;
    }
    if (err.cause && err.cause !== err) {
      return isOutOfMemoryError(err.cause, depth + 1);
    }
    return false;
  }

  function normalizeNonNegInt(value, fallback) {
    const n = Number(value);
    return Number.isInteger(n) && n >= 0 ? n : fallback;
  }

  function normalizePosInt(value, fallback) {
    const n = Number(value);
    return Number.isInteger(n) && n >= 1 ? n : fallback;
  }

  function jobOomKey(job) {
    if (!job) return 'unknown';
    return job.dedupeMapKey !== null && job.dedupeMapKey !== undefined
      ? job.dedupeMapKey
      : `${job.kind}\0id:${job.ownerId}`;
  }

  function createController(opts = {}, setTimeoutFn = null, clearTimeoutFn = null) {
    const maxRetries = normalizeNonNegInt(opts.maxOomRetries, DEFAULT_MAX_OOM_RETRIES);
    const baseDelayMs = normalizeNonNegInt(opts.oomRetryDelayMs, DEFAULT_OOM_RETRY_DELAY_MS);
    const maxDelayMs = Math.max(
      baseDelayMs,
      normalizeNonNegInt(opts.maxOomRetryDelayMs, DEFAULT_MAX_OOM_RETRY_DELAY_MS)
    );
    const maxTrackedKeys = normalizePosInt(opts.maxOomTrackedKeys, DEFAULT_MAX_OOM_TRACKED_KEYS);

    /** Bounded LRU map: pipelineKey -> OOM attempt count */
    const attemptsByKey = new Map();
    /** Pending retry timers keyed by job object */
    const pendingTimers = new Map();
    let totalRetriesScheduled = 0;

    function touchKeyCount(key, nextCount) {
      if (attemptsByKey.has(key)) {
        attemptsByKey.delete(key);
      }
      attemptsByKey.set(key, nextCount);
      while (attemptsByKey.size > maxTrackedKeys) {
        const oldest = attemptsByKey.keys().next().value;
        attemptsByKey.delete(oldest);
      }
    }

    function cancelTimerForJob(job) {
      const timerId = pendingTimers.get(job);
      if (timerId === undefined) return false;
      pendingTimers.delete(job);
      if (typeof clearTimeoutFn === 'function') {
        try {
          clearTimeoutFn(timerId);
        } catch {
          // ignore timer teardown errors
        }
      }
      return true;
    }

    function tryScheduleRetry(cache, job, error) {
      if (!cache || !job || !isOutOfMemoryError(error)) return false;
      if (maxRetries <= 0 || typeof setTimeoutFn !== 'function') return false;
      if (!job.descriptor || !job.ids || job.ids.size === 0) return false;
      if (pendingTimers.has(job)) return true;

      const key = jobOomKey(job);
      const prev = attemptsByKey.get(key) || 0;
      if (prev >= maxRetries) {
        return false;
      }

      const attempt = prev + 1;
      touchKeyCount(key, attempt);
      totalRetriesScheduled += 1;

      const gen = cache.generation;
      const delayMs = Math.min(maxDelayMs, baseDelayMs * Math.pow(2, attempt - 1));
      cache._releaseJobSlot(job);
      if (cache._watchdog) cache._watchdog.trackEnd(job);
      job.started = false;
      if (typeof cache._log === 'function') {
        const wgslBytes = typeof job.wgslBytes === 'number' && job.wgslBytes > 0 ? job.wgslBytes : 0;
        cache._log(
          'warn',
          `pipeline compile hit transient OOM; scheduling bounded retry (id=${job.ownerId} kind=${job.kind} attempt=${attempt}/${maxRetries} delayMs=${delayMs}${wgslBytes > 0 ? ` wgslBytes=${wgslBytes}` : ''})`,
          { kind: job.kind, attempt, maxRetries, delayMs, id: job.ownerId, wgslBytes }
        );
      }

      let timerId = null;
      const fire = () => {
        pendingTimers.delete(job);
        if (job.generation !== cache.generation || gen !== cache.generation) {
          cache._checkIdle();
          return;
        }
        if (!job.ids || job.ids.size === 0 || !job.descriptor) {
          if (job.dedupeMapKey !== null && cache._dedupe && cache._dedupe.get(job.dedupeMapKey) === job) {
            cache._dedupe.delete(job.dedupeMapKey);
          }
          cache._finishJobLifecycle(job);
          cache._checkIdle();
          return;
        }
        cache._enqueueJob(job);
        cache._pump();
      };

      try {
        timerId = setTimeoutFn(fire, delayMs);
      } catch {
        return false;
      }
      pendingTimers.set(job, timerId);
      // Pump other queued work immediately while this job backs off.
      cache._pump();
      return true;
    }

    function recordTerminalFailure(job) {
      const key = jobOomKey(job);
      const prev = attemptsByKey.get(key) || 0;
      if (prev >= maxRetries) {
        return true; // retry budget exhausted -> allow quarantine to avoid infinite loop
      }
      touchKeyCount(key, prev + 1);
      return false; // still within transient retry budget -> do not quarantine
    }

    function clearKey(job) {
      if (!job) return;
      attemptsByKey.delete(jobOomKey(job));
      cancelTimerForJob(job);
    }

    function cancelJob(job) {
      if (!job) return false;
      return cancelTimerForJob(job);
    }

    function clearKeyCounts() {
      attemptsByKey.clear();
    }

    function reset() {
      for (const timerId of pendingTimers.values()) {
        if (typeof clearTimeoutFn === 'function') {
          try {
            clearTimeoutFn(timerId);
          } catch {
            // ignore
          }
        }
      }
      pendingTimers.clear();
      attemptsByKey.clear();
    }

    return {
      get pendingCount() {
        return pendingTimers.size;
      },
      get totalRetriesScheduled() {
        return totalRetriesScheduled;
      },
      get maxRetries() {
        return maxRetries;
      },
      tryScheduleRetry,
      recordTerminalFailure,
      clearKey,
      cancelJob,
      clearKeyCounts,
      reset,
    };
  }

  const api = Object.freeze({
    DEFAULT_MAX_OOM_RETRIES,
    DEFAULT_OOM_RETRY_DELAY_MS,
    DEFAULT_MAX_OOM_RETRY_DELAY_MS,
    DEFAULT_MAX_OOM_TRACKED_KEYS,
    isOutOfMemoryError,
    createController,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6AsyncPipelineOomRetry = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(
  typeof globalThis !== 'undefined'
    ? globalThis
    : typeof self !== 'undefined'
      ? self
      : typeof window !== 'undefined'
        ? window
        : this
);
