// #2419: compile-slot policy and slot occupancy for AsyncPipelineCache.
//
// Occupancy (always on): time-weighted busy and idle slot time while jobs are queued, the idle time
// split by what held the slots (an exclusive mega compile, the readback defer timer, pacing, the
// picker), how long a mega compile ran alone or next to other compiles, and device compile latency
// bucketed by how many compiles were in Chrome at issue (does p50 grow with concurrency?).
//
// Policy (`enabled`): three changes, each with a safety net that falls back to the old behaviour.
//  - Mega lane: a mega compile no longer drains every slot first and then runs alone; it takes one
//    slot and the other slots keep compiling. Only one mega at a time. Once a mega has run for
//    `megaSoloAfterMs` the cache stops starting new jobs next to it (the old exclusive rule), and
//    the #3113 watchdog still frees its slot after `megaHoldTimeoutMs`.
//  - Adaptive slots: every `windowJobs` non-mega compiles the limit goes up by one (to `maxLimit`)
//    while device p50/p95 stay low and the backlog is deep, and down by one (to the base limit)
//    when they grow. A compile over `hangRiskMs` or a watchdog hold timeout drops to the base limit
//    with the mega lane closed for `cooldownMs`. After a device loss (cache reset) the policy stays
//    at the base limit with no mega lane for the rest of the session.
//  - Aged demand: while a demand job has waited `agedDemandMs`, the readback defer before a compile
//    start is bounded by `agedDeferMs` instead of the cache's `maxDeferStartMs`.
//
// The cache calls `megaLane` and `deferBoundMs()`; attach() wraps the cache's watchdog hooks and
// `_pump` for the rest. Counts and timings only. UMD export for classic Web Workers
// (importScripts -> globalThis) and Node.js CommonJS (module.exports).

(function (root) {
  'use strict';

  const DEFAULTS = Object.freeze({
    enabled: true,
    maxLimit: 5,
    windowJobs: 24,
    raiseP50Ms: 400,
    raiseP95Ms: 2500,
    lowerP50Ms: 900,
    lowerP95Ms: 4000,
    minBacklogPerSlot: 4,
    hangRiskMs: 10000,
    cooldownMs: 60000,
    megaSoloAfterMs: 10000,
    agedDemandMs: 2000,
    agedDeferMs: 50,
  });
  const DEMAND_PRIORITY = 20; // async_pipeline_cache.js PIPELINE_PRIORITY_LANE.HIGH (isDemandJob)
  const LAT_BUCKETS = 6; // device compiles in flight at issue: 1..5, 6+
  const LAT_RING = 128;
  const IDLE_REASONS = ['mega', 'defer', 'pacing', 'held'];

  function num(v, fallback) {
    const n = Number(v);
    return Number.isFinite(n) && n >= 0 ? n : fallback;
  }

  function percentile(sorted, n, q) {
    return n === 0 ? 0 : sorted[Math.min(n - 1, Math.floor(q * (n - 1) + 0.5))];
  }

  function isDemand(job) {
    return job.drawn === true || job.priority >= DEMAND_PRIORITY;
  }

  /**
   * Attaches the policy to `cache` (idempotent) and returns it.
   * @param {object} cache AsyncPipelineCache instance
   * @param {object} [opts] overrides of DEFAULTS, plus `now`
   */
  function attach(cache, opts = {}) {
    if (!cache || typeof cache !== 'object') return null;
    if (cache._slotPolicy) return cache._slotPolicy;
    const cfg = {};
    for (const k of Object.keys(DEFAULTS)) {
      cfg[k] = k === 'enabled' ? (opts.enabled === undefined ? DEFAULTS.enabled : opts.enabled !== false) : num(opts[k], DEFAULTS[k]);
    }
    const now = typeof opts.now === 'function'
      ? opts.now
      : (typeof cache._now === 'function' ? () => cache._now() : () => Date.now());
    const baseLimit = Number.isFinite(cache._concurrencyLimit) ? cache._concurrencyLimit : 0;
    const adaptive = cfg.enabled && baseLimit > 0 && cfg.maxLimit > baseLimit;

    // Occupancy integration: the interval since `lastMs` is charged to the state seen at `lastMs`.
    const occ = {
      lastMs: now(), inFlight: 0, limit: baseLimit, queued: 0, megaInFlight: 0, devInFlight: 0, idleReason: 3,
      busySlotMs: 0, idleSlotMs: [0, 0, 0, 0], queuedMs: 0, devInFlightMs: 0,
      megaSoloMs: 0, megaSharedMs: 0, done: 0, windowStartMs: now(),
    };
    const latRings = [];
    for (let i = 0; i < LAT_BUCKETS; i += 1) latRings.push({ buf: new Float64Array(LAT_RING), head: 0, count: 0 });
    const scratch = new Float64Array(Math.max(LAT_RING, cfg.windowJobs));
    const win = new Float64Array(Math.max(1, cfg.windowJobs));
    let winCount = 0;
    let devInFlight = 0;
    let megaJob = null;
    let megaIssuedMs = 0;
    let hangSignal = false;
    let lastHoldTimeouts = 0;
    let cooldownUntilMs = 0;
    let deviceLost = false;
    const counters = { raises: 0, lowers: 0, hangBackoffs: 0, agedDeferBounds: 0, peakLimit: baseLimit };

    function idleReasonNow() {
      if (cache._megaInFlight > 0 && !policy.megaLane) return 0;
      if (cache._pumpTimer !== null && cache._pumpTimer !== undefined) return cache._pumpTimerIsDefer === true ? 1 : 2;
      return 3;
    }

    function sample() {
      const t = now();
      const dt = t - occ.lastMs;
      if (dt > 0) {
        occ.busySlotMs += occ.inFlight * dt;
        occ.devInFlightMs += occ.devInFlight * dt;
        if (occ.queued > 0) {
          occ.queuedMs += dt;
          const free = occ.limit - occ.inFlight;
          if (free > 0) occ.idleSlotMs[occ.idleReason] += free * dt;
          if (occ.megaInFlight > 0) {
            if (occ.inFlight > occ.megaInFlight) occ.megaSharedMs += dt;
            else occ.megaSoloMs += dt;
          }
        }
      }
      occ.lastMs = t;
      occ.inFlight = cache._inFlight | 0;
      occ.limit = Number.isFinite(cache._concurrencyLimit) ? cache._concurrencyLimit : occ.inFlight;
      occ.queued = Array.isArray(cache._queue) ? cache._queue.length : 0;
      occ.megaInFlight = cache._megaInFlight | 0;
      occ.devInFlight = devInFlight;
      occ.idleReason = idleReasonNow();
    }

    function setLimit(limit) {
      if (limit === cache._concurrencyLimit) return;
      if (limit > counters.peakLimit) counters.peakLimit = limit;
      sample();
      cache.setMaxConcurrentCompiles(limit);
    }

    function evaluateWindow(t) {
      const n = winCount;
      winCount = 0;
      for (let i = 0; i < n; i += 1) scratch[i] = win[i];
      const sorted = scratch.subarray(0, n);
      sorted.sort();
      const p50 = percentile(sorted, n, 0.5);
      const p95 = percentile(sorted, n, 0.95);
      const limit = cache._concurrencyLimit;
      if (deviceLost || t < cooldownUntilMs) return;
      if (p50 > cfg.lowerP50Ms || p95 > cfg.lowerP95Ms) {
        if (limit > baseLimit) { counters.lowers += 1; setLimit(limit - 1); }
        return;
      }
      const backlog = Array.isArray(cache._queue) ? cache._queue.length : 0;
      if (p50 <= cfg.raiseP50Ms && p95 <= cfg.raiseP95Ms && limit < cfg.maxLimit && backlog >= limit * cfg.minBacklogPerSlot) {
        counters.raises += 1;
        setLimit(limit + 1);
      }
    }

    function backOffForHang(t) {
      hangSignal = false;
      counters.hangBackoffs += 1;
      cooldownUntilMs = t + cfg.cooldownMs;
      winCount = 0;
      if (adaptive) setLimit(baseLimit);
    }

    function onDeviceDone(job, t) {
      const ms = t - job._slotIssuedMs;
      const at = job._slotIssuedAt;
      const ring = latRings[Math.min(LAT_BUCKETS, Math.max(1, at)) - 1];
      ring.buf[ring.head] = ms;
      ring.head = (ring.head + 1) % LAT_RING;
      if (ring.count < LAT_RING) ring.count += 1;
      occ.done += 1;
      if (!cfg.enabled) return;
      if (ms >= cfg.hangRiskMs) hangSignal = true;
      const holds = cache._watchdog ? cache._watchdog.holdTimeouts | 0 : 0;
      if (holds > lastHoldTimeouts) { lastHoldTimeouts = holds; hangSignal = true; }
      if (hangSignal) { backOffForHang(t); return; }
      if (!adaptive || job.isMegaShader) return;
      win[winCount] = ms;
      winCount += 1;
      if (winCount >= win.length) evaluateWindow(t);
    }

    const base = cache._watchdog || null;
    const wrapped = {
      get megaHoldTimeoutMs() { return base ? base.megaHoldTimeoutMs : 0; },
      get activeCount() { return base ? base.activeCount : 0; },
      get holdTimeouts() { return base ? base.holdTimeouts : 0; },
      trackStart(c, job) {
        // An OOM retry re-queues an issued job without trackEnd; it is no longer in Chrome.
        if (job && job._slotIssued === true) {
          job._slotIssued = false;
          if (devInFlight > 0) devInFlight -= 1;
          if (job === megaJob) megaJob = null;
        }
        if (base) base.trackStart(c, job);
        sample();
      },
      markIssued(c, job) {
        if (job && job._slotIssued !== true) {
          job._slotIssued = true;
          job._slotIssuedMs = now();
          devInFlight += 1;
          job._slotIssuedAt = devInFlight;
          if (job.isMegaShader && (megaJob === null || megaJob._slotHeld !== true || megaJob._slotReleasedByWatchdog === true)) { megaJob = job; megaIssuedMs = job._slotIssuedMs; }
          sample();
        }
        if (base) base.markIssued(c, job);
      },
      trackEnd(job) {
        if (base) base.trackEnd(job);
        if (job && job._slotIssued === true) {
          if (job === megaJob) megaJob = null;
          if (job.generation === cache.generation) {
            if (devInFlight > 0) devInFlight -= 1;
            onDeviceDone(job, now());
          }
          job._slotIssued = false;
        }
        sample();
      },
      formatActiveSummary(nowMs) { return base ? base.formatActiveSummary(nowMs) : ''; },
      reset() {
        if (base) base.reset();
        // reset() runs on device recovery (new device) and teardown; either way stay conservative.
        devInFlight = 0;
        megaJob = null;
        winCount = 0;
        if (cfg.enabled && cache.generation > 0) deviceLost = true;
        if (deviceLost && adaptive && cache._concurrencyLimit !== baseLimit) cache._concurrencyLimit = baseLimit;
        sample();
      },
    };
    cache._watchdog = wrapped;

    const origPump = cache._pump;
    cache._pump = function pumpWithOccupancy() {
      origPump.call(cache);
      sample();
    };

    const policy = {
      cfg,
      baseLimit,
      counters,
      /** Whether a mega compile may share the slots with other compiles right now. */
      get megaLane() {
        if (!cfg.enabled || deviceLost || now() < cooldownUntilMs) return false;
        // Only a mega that still holds its slot can close the lane.
        if (cache._megaInFlight === 0 || megaJob === null || megaJob._slotHeld !== true) return true;
        return megaJob._slotReleasedByWatchdog === true || now() - megaIssuedMs < cfg.megaSoloAfterMs;
      },
      /** Readback defer bound for the next compile start (`bound` = the cache's maxDeferStartMs). */
      deferBoundMs(c, bound) {
        if (!cfg.enabled || cfg.agedDeferMs >= bound || c._queuedDemandCount <= 0) return bound;
        const q = c._queue;
        const cutoff = now() - cfg.agedDemandMs;
        for (let i = 0; i < q.length; i += 1) {
          const job = q[i];
          if (job && job.enqueuedAtMs <= cutoff && isDemand(job)) {
            counters.agedDeferBounds += 1;
            return cfg.agedDeferMs;
          }
        }
        return bound;
      },
      sample,
      /** Occupancy since the previous snapshot(reset=true), plus cumulative latency by concurrency. */
      snapshot(reset = false) {
        sample();
        const t = occ.lastMs;
        const spanMs = Math.max(1, t - occ.windowStartMs);
        const lat = [];
        for (let i = 0; i < LAT_BUCKETS; i += 1) {
          const r = latRings[i];
          for (let j = 0; j < r.count; j += 1) scratch[j] = r.buf[j];
          const sorted = scratch.subarray(0, r.count);
          sorted.sort();
          lat.push({ n: r.count, p50: Math.round(percentile(sorted, r.count, 0.5)), p95: Math.round(percentile(sorted, r.count, 0.95)) });
        }
        const idle = {};
        for (let i = 0; i < IDLE_REASONS.length; i += 1) idle[IDLE_REASONS[i]] = Math.round(occ.idleSlotMs[i]);
        const out = {
          spanMs: Math.round(spanMs),
          limit: cache._concurrencyLimit,
          megaLane: policy.megaLane,
          enabled: cfg.enabled,
          deviceLost,
          busySlotMs: Math.round(occ.busySlotMs),
          idleSlotMs: idle,
          queuedMs: Math.round(occ.queuedMs),
          megaSoloMs: Math.round(occ.megaSoloMs),
          megaSharedMs: Math.round(occ.megaSharedMs),
          avgDevInFlight: occ.devInFlightMs / spanMs,
          done: occ.done,
          perSec: (occ.done * 1000) / spanMs,
          lat,
          counters: { ...counters },
        };
        if (reset) {
          occ.busySlotMs = 0;
          occ.idleSlotMs.fill(0);
          occ.queuedMs = 0;
          occ.devInFlightMs = 0;
          occ.megaSoloMs = 0;
          occ.megaSharedMs = 0;
          occ.done = 0;
          occ.windowStartMs = t;
        }
        return out;
      },
    };
    cache._slotPolicy = policy;
    sample();
    return policy;
  }

  /** One sanitized `occ{...}` fragment for the `[pso_stage]` line: counts, ms and rates only. */
  function formatFragment(s) {
    const pct = (ms) => Math.round((100 * ms) / Math.max(1, s.spanMs * Math.max(1, s.limit)));
    const i = s.idleSlotMs;
    const lat = s.lat.map((b, k) => `${k + 1}${k + 1 === LAT_BUCKETS ? '+' : ''}:${b.n}:${b.p50}/${b.p95}`).join(',');
    const c = s.counters;
    return (
      `occ{policy=${s.enabled ? 1 : 0} limit=${s.limit} lane=${s.megaLane ? 1 : 0} lost=${s.deviceLost ? 1 : 0}` +
      ` span=${s.spanMs} queuedMs=${s.queuedMs} busy=${pct(s.busySlotMs)}%` +
      ` idle=mega${pct(i.mega)}%/defer${pct(i.defer)}%/pace${pct(i.pacing)}%/held${pct(i.held)}%` +
      ` megaSolo=${s.megaSoloMs} megaShared=${s.megaSharedMs} devInFlight=${s.avgDevInFlight.toFixed(2)}` +
      ` done=${s.done} perSec=${s.perSec.toFixed(2)} lat@inflight=${lat}` +
      ` raises=${c.raises} lowers=${c.lowers} peak=${c.peakLimit} hang=${c.hangBackoffs} agedDefer=${c.agedDeferBounds}}`
    );
  }

  const api = Object.freeze({ DEFAULTS, attach, formatFragment });

  if (root && typeof root === 'object') {
    root.PlayGta6AsyncPipelineSlotPolicy = api;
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
