// Active-compile tracker & bounded mega-hold watchdog for AsyncPipelineCache.
//
// Prevents a single pathological mega compute shader compile (e.g. >1 MiB WGSL taking 90+ s in
// DXC/Dawn) from holding the exclusive `_megaInFlight` lock indefinitely and starving hundreds of
// queued demand pipelines (lighting, sky, tonemap, G-buffer). When a mega job exceeds
// `megaHoldTimeoutMs`, its exclusive slot is released cleanly (without double-decrementing when
// the underlying Dawn promise eventually resolves and installs into the cache).
//
// Zero external dependencies; UMD export for classic Web Workers (importScripts -> globalThis)
// and Node.js CommonJS (module.exports).

(function (root) {
  'use strict';

  const DEFAULT_BROWSER_MEGA_HOLD_TIMEOUT_MS = 30000;

  function normalizeTimeoutMs(value) {
    if (value === undefined || value === null || value === 0 || value === false) return 0;
    const n = Number(value);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
  }

  function createWatchdog(opts = {}, setTimeoutFn = null, clearTimeoutFn = null, nowFn = null) {
    const megaHoldTimeoutMs = normalizeTimeoutMs(opts.megaHoldTimeoutMs);
    const now = typeof nowFn === 'function' ? nowFn : () => Date.now();
    /** Map<job, { startedAtMs: number, phase: 'onStart' | 'device', timerId: any, releasedSlot: boolean }> */
    const active = new Map();
    let holdTimeouts = 0;

    function cancelTimer(rec) {
      if (!rec || rec.timerId === null || rec.timerId === undefined) return;
      const tid = rec.timerId;
      rec.timerId = null;
      if (typeof clearTimeoutFn === 'function') {
        try {
          clearTimeoutFn(tid);
        } catch {
          // ignore teardown errors
        }
      }
    }

    function armMegaTimer(cache, job, rec) {
      if (!cache || !job || !rec) return;
      if (megaHoldTimeoutMs <= 0 || !job.isMegaShader || rec.releasedSlot || rec.timerId !== null) return;
      if (typeof setTimeoutFn !== 'function') return;
      const gen = cache.generation;
      const elapsedSoFar = Math.max(0, now() - rec.startedAtMs);
      const delayMs = Math.max(1, megaHoldTimeoutMs - elapsedSoFar);
      const fire = () => {
        rec.timerId = null;
        if (job.generation !== cache.generation || gen !== cache.generation || job._lifecycleFinished || rec.releasedSlot) {
          return;
        }
        rec.releasedSlot = true;
        job._slotReleasedByWatchdog = true;
        holdTimeouts += 1;
        const elapsedMs = Math.max(0, Math.round(now() - rec.startedAtMs));
        const queued = cache._queue ? cache._queue.length : 0;
        if (typeof cache._log === 'function') {
          cache._log(
            'warn',
            `[wgpu_worker] asyncPipeline mega hold timeout after ${elapsedMs}ms (releasing slot so ${queued} queued pipelines proceed)`,
            {
              id: job.ownerId,
              kind: job.kind,
              phase: rec.phase,
              elapsedMs,
              wgslBytes: job.wgslBytes ?? null,
              shaders: job.shaders || null,
              queued,
            }
          );
        }
        cache._releaseJobSlot(job);
        cache._pump();
        cache._checkIdle();
      };
      try {
        rec.timerId = setTimeoutFn(fire, delayMs);
      } catch {
        rec.timerId = null;
      }
    }

    function trackStart(cache, job) {
      if (!job) return;
      let rec = active.get(job);
      if (!rec) {
        rec = {
          startedAtMs: job.startedAtMs || now(),
          phase: 'onStart',
          timerId: null,
          releasedSlot: false,
        };
        active.set(job, rec);
      }
      job._slotReleasedByWatchdog = false;
      armMegaTimer(cache, job, rec);
    }

    function markIssued(cache, job) {
      if (!job) return;
      let rec = active.get(job);
      if (!rec) {
        rec = {
          startedAtMs: job.startedAtMs || now(),
          phase: 'device',
          timerId: null,
          releasedSlot: Boolean(job._slotReleasedByWatchdog),
        };
        active.set(job, rec);
      } else {
        rec.phase = 'device';
      }
      armMegaTimer(cache, job, rec);
    }

    function trackEnd(job) {
      if (!job) return;
      const rec = active.get(job);
      if (!rec) return;
      cancelTimer(rec);
      active.delete(job);
    }

    function formatActiveSummary(nowMs) {
      if (active.size === 0) return '';
      const t = Number.isFinite(nowMs) ? nowMs : now();
      const parts = [];
      for (const [job, rec] of active.entries()) {
        const ageMs = Math.max(0, Math.round(t - rec.startedAtMs));
        const tag = job.shaders ? job.shaders : `bytes=${job.wgslBytes ?? '?'}`;
        const flags =
          (job.isMegaShader ? 'mega,' : '') +
          (rec.releasedSlot ? 'released,' : '') +
          rec.phase;
        parts.push(`${job.ownerId}(${job.kind},${flags},${ageMs}ms,${tag})`);
        if (parts.length >= 4) break;
      }
      return parts.join(';');
    }

    function reset() {
      for (const rec of active.values()) {
        cancelTimer(rec);
      }
      active.clear();
    }

    return {
      get megaHoldTimeoutMs() {
        return megaHoldTimeoutMs;
      },
      get activeCount() {
        return active.size;
      },
      get holdTimeouts() {
        return holdTimeouts;
      },
      trackStart,
      markIssued,
      trackEnd,
      formatActiveSummary,
      reset,
    };
  }

  const api = Object.freeze({
    DEFAULT_BROWSER_MEGA_HOLD_TIMEOUT_MS,
    createWatchdog,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6AsyncPipelineWatchdog = api;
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
