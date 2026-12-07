// #2419: per-stage latency of AsyncPipelineCache compiles, split by pipeline kind.
//
// Stages of one job: queue (enqueue -> slot taken), shader (slot taken -> descriptor issued, i.e.
// the onStart hook waiting for a ranged shader module), device (issued -> createXPipelineAsync
// settled). attach() wraps the cache's watchdog hooks (trackStart / markIssued / trackEnd), so the
// cache itself is untouched. snapshot() also counts what is waiting right now: queued jobs, held
// slots, ranged pipelines that wait for their shader modules, and the pump blockers.
//
// Counts and timings only. UMD export for classic Web Workers (importScripts -> globalThis) and
// Node.js CommonJS (module.exports).

(function (root) {
  'use strict';

  const RING = 512;
  const STUCK_MS = 60000;
  const DEMAND_PRIORITY = 20; // async_pipeline_cache.js PIPELINE_PRIORITY_LANE.HIGH (isDemandJob)
  const MEGA_SHADER_BYTES = 256 * 1024;
  const DEFAULT_LOG_INTERVAL_MS = 10000;
  const KINDS = ['compute', 'render'];
  const STAGES = ['queue', 'shader', 'device', 'total'];

  function createRing() {
    return { buf: new Float64Array(RING), head: 0, count: 0, max: 0 };
  }

  function pushRing(ring, ms) {
    const v = Number.isFinite(ms) && ms > 0 ? ms : 0;
    ring.buf[ring.head] = v;
    ring.head = (ring.head + 1) % RING;
    if (ring.count < RING) ring.count += 1;
    if (v > ring.max) ring.max = v;
  }

  function ringPercentiles(ring, scratch) {
    const n = ring.count;
    if (n === 0) return { n: 0, p50: 0, p95: 0, max: 0 };
    for (let i = 0; i < n; i += 1) scratch[i] = ring.buf[i];
    const sorted = scratch.subarray(0, n);
    sorted.sort();
    const at = (q) => Math.round(sorted[Math.min(n - 1, Math.floor(q * (n - 1) + 0.5))]);
    return { n, p50: at(0.5), p95: at(0.95), max: Math.round(ring.max) };
  }

  function kindKey(kind) {
    return kind === 'compute' ? 'compute' : 'render';
  }

  function isRangedComputeRec(rec) {
    return rec && typeof rec.kind === 'string' && rec.kind.indexOf('compute') === 0;
  }

  /**
   * Wraps `cache._watchdog` with stage timing. Idempotent; returns the stats object.
   * @param {object} cache AsyncPipelineCache instance
   * @param {{ now?: () => number }} [opts]
   */
  function attach(cache, opts = {}) {
    if (!cache || typeof cache !== 'object') return null;
    if (cache._stageStats) return cache._stageStats;
    const now = typeof opts.now === 'function'
      ? opts.now
      : (typeof cache._now === 'function' ? () => cache._now() : () => Date.now());
    const base = cache._watchdog || null;
    const rings = {};
    const ended = {};
    for (const k of KINDS) {
      rings[k] = {};
      for (const s of STAGES) rings[k][s] = createRing();
      ended[k] = { done: 0, aborted: 0 };
    }
    const active = new Set();
    const scratch = new Float64Array(RING);
    const autoLog = typeof opts.log === 'function' ? opts.log : null;
    const autoProcessor = opts.processor || null;
    const autoLogTick = () => {
      if (autoLog !== null) maybeLog(autoProcessor, autoLog);
    };

    const wrapped = {
      get megaHoldTimeoutMs() { return base ? base.megaHoldTimeoutMs : 0; },
      get activeCount() { return base ? base.activeCount : active.size; },
      get holdTimeouts() { return base ? base.holdTimeouts : 0; },
      trackStart(c, job) {
        if (job) {
          job._stageStartMs = typeof job.startedAtMs === 'number' && job.startedAtMs > 0 ? job.startedAtMs : now();
          job._stageIssuedMs = 0;
          active.add(job);
        }
        if (base) base.trackStart(c, job);
        autoLogTick();
      },
      markIssued(c, job) {
        if (job) job._stageIssuedMs = now();
        if (base) base.markIssued(c, job);
      },
      trackEnd(job) {
        if (job && active.delete(job)) {
          const t = now();
          const k = kindKey(job.kind);
          const r = rings[k];
          const start = job._stageStartMs || t;
          const enq = typeof job.enqueuedAtMs === 'number' && job.enqueuedAtMs > 0 ? job.enqueuedAtMs : start;
          pushRing(r.queue, start - enq);
          if (job._stageIssuedMs > 0) {
            pushRing(r.shader, job._stageIssuedMs - start);
            pushRing(r.device, t - job._stageIssuedMs);
            pushRing(r.total, t - enq);
            ended[k].done += 1;
          } else {
            ended[k].aborted += 1;
          }
        }
        if (base) base.trackEnd(job);
        autoLogTick();
      },
      formatActiveSummary(nowMs) {
        return base ? base.formatActiveSummary(nowMs) : '';
      },
      reset() {
        active.clear();
        if (base) base.reset();
      },
    };
    cache._watchdog = wrapped;

    function snapshot(processor) {
      const t = now();
      const out = { stages: {}, ended: {}, queued: {}, slots: {}, ranged: null, blockers: null };
      for (const k of KINDS) {
        const st = {};
        for (const s of STAGES) st[s] = ringPercentiles(rings[k][s], scratch);
        out.stages[k] = st;
        out.ended[k] = { ...ended[k] };
        out.queued[k] = { n: 0, demand: 0, mega: 0, stuck: 0, maxAgeMs: 0 };
        out.slots[k] = { shader: 0, device: 0, stuck: 0, maxAgeMs: 0 };
      }
      const q = Array.isArray(cache._queue) ? cache._queue : [];
      for (let i = 0; i < q.length; i += 1) {
        const job = q[i];
        if (!job) continue;
        const b = out.queued[kindKey(job.kind)];
        const age = typeof job.enqueuedAtMs === 'number' ? t - job.enqueuedAtMs : 0;
        b.n += 1;
        if (job.drawn === true || job.priority >= DEMAND_PRIORITY) b.demand += 1;
        if (job.isMegaShader) b.mega += 1;
        if (age >= STUCK_MS) b.stuck += 1;
        if (age > b.maxAgeMs) b.maxAgeMs = Math.round(age);
      }
      for (const job of active) {
        const b = out.slots[kindKey(job.kind)];
        const age = t - (job._stageStartMs || t);
        if (job._stageIssuedMs > 0) b.device += 1;
        else b.shader += 1;
        if (age >= STUCK_MS) b.stuck += 1;
        if (age > b.maxAgeMs) b.maxAgeMs = Math.round(age);
      }
      out.blockers = {
        inFlight: cache._inFlight | 0,
        limit: cache._concurrencyLimit | 0,
        megaInFlight: cache._megaInFlight | 0,
        deferTimer: cache._pumpTimer !== null && cache._pumpTimer !== undefined && cache._pumpTimerIsDefer === true,
        megaComputeDeferTimer: cache._megaComputeDeferTimer !== null && cache._megaComputeDeferTimer !== undefined,
        externalDeferYields: cache._externalDeferYields | 0,
        lazyHolds: cache._lazyPso && cache._lazyPso.stats ? cache._lazyPso.stats.holds | 0 : 0,
      };
      if (processor && processor._pendingRangedPipelines) out.ranged = snapshotRanged(processor, t);
      // Interval occupancy from async_pipeline_slot_policy.js (reset at each log line).
      out.occ = cache._slotPolicy && typeof cache._slotPolicy.snapshot === 'function' ? cache._slotPolicy.snapshot(true) : null;
      return out;
    }

    let lastLogMs = 0;
    function maybeLog(processor, logFn, intervalMs = DEFAULT_LOG_INTERVAL_MS) {
      if (typeof logFn !== 'function') return false;
      const t = now();
      if (lastLogMs !== 0 && t - lastLogMs < intervalMs) return false;
      lastLogMs = t;
      logFn(formatLine(snapshot(processor)));
      return true;
    }

    const stats = { snapshot, maybeLog, base };
    cache._stageStats = stats;
    return stats;
  }

  /** Pipelines that wait for ranged shader modules before they reach the cache, by shader stage. */
  function snapshotRanged(processor, t) {
    const out = {
      compute: { n: 0, stuck: 0, fetching: 0, queued: 0, queuedMega: 0, compiling: 0, other: 0 },
      render: { n: 0, stuck: 0, fetching: 0, queued: 0, queuedMega: 0, compiling: 0, other: 0 },
      compileQueue: { compute: 0, computeMega: 0, gfx: 0, gfxMega: 0, maxAgeMs: 0 },
      pump: processor._rangedPumpStats ? { ...processor._rangedPumpStats } : null,
    };
    const cq = Array.isArray(processor._rangedShaderCompileQueue) ? processor._rangedShaderCompileQueue : [];
    const queuedIds = new Map();
    for (let i = 0; i < cq.length; i += 1) {
      const job = cq[i];
      if (!job) continue;
      const mega = typeof job.byteLength === 'number' && job.byteLength >= MEGA_SHADER_BYTES;
      if (job.isGraphics === false) out.compileQueue[mega ? 'computeMega' : 'compute'] += 1;
      else out.compileQueue[mega ? 'gfxMega' : 'gfx'] += 1;
      const age = typeof job.enqueuedMs === 'number' ? t - job.enqueuedMs : 0;
      if (age > out.compileQueue.maxAgeMs) out.compileQueue.maxAgeMs = Math.round(age);
      if (job.shaderId !== undefined) queuedIds.set(job.shaderId, mega);
    }
    const inFlight = processor._inFlightRangedShaders;
    for (const rec of processor._pendingRangedPipelines.values()) {
      if (!rec) continue;
      const b = isRangedComputeRec(rec) ? out.compute : out.render;
      b.n += 1;
      const since = typeof rec.pendingSinceMs === 'number' ? rec.pendingSinceMs : t;
      if (t - since < STUCK_MS) continue;
      b.stuck += 1;
      // Classify a stuck pipeline by its slowest shader stage: fetching > queued > compiling.
      let stage = 'other';
      const ids = Array.isArray(rec.shaderIds) ? rec.shaderIds : [];
      for (let i = 0; i < ids.length; i += 1) {
        const fl = inFlight && typeof inFlight.get === 'function' ? inFlight.get(ids[i]) : null;
        if (fl && !(fl.fetchedAtMs > 0)) { stage = 'fetching'; break; }
        if (queuedIds.has(ids[i])) { stage = queuedIds.get(ids[i]) ? 'queuedMega' : 'queued'; continue; }
        if (fl && stage === 'other') stage = 'compiling';
      }
      b[stage] += 1;
    }
    return out;
  }

  function fmtStage(p) {
    return p.n === 0 ? '-' : `${p.p50}/${p.p95}/${p.max}`;
  }

  /** One sanitized `[pso_stage]` line: counts and ms only. */
  function formatLine(s) {
    const parts = ['[pso_stage]'];
    for (const k of KINDS) {
      const st = s.stages[k];
      const e = s.ended[k];
      const q = s.queued[k];
      const sl = s.slots[k];
      parts.push(
        `${k}{done=${e.done} aborted=${e.aborted}` +
          ` queue=${fmtStage(st.queue)} shader=${fmtStage(st.shader)} device=${fmtStage(st.device)} total=${fmtStage(st.total)}` +
          ` queued=${q.n} demand=${q.demand} mega=${q.mega} queued>60s=${q.stuck} oldest=${q.maxAgeMs}` +
          ` slots=${sl.shader}+${sl.device} slots>60s=${sl.stuck}}`
      );
    }
    const b = s.blockers;
    parts.push(
      `cache{inFlight=${b.inFlight}/${b.limit} mega=${b.megaInFlight} defer=${b.deferTimer} megaDefer=${b.megaComputeDeferTimer}` +
        ` deferYields=${b.externalDeferYields} lazyHolds=${b.lazyHolds}}`
    );
    const r = s.ranged;
    if (r) {
      const fr = (x) => `${x.n}/${x.stuck}[f${x.fetching} q${x.queued} qm${x.queuedMega} c${x.compiling} o${x.other}]`;
      const c = r.compileQueue;
      parts.push(
        `ranged{compute=${fr(r.compute)} render=${fr(r.render)}` +
          ` cq=c${c.compute}+cm${c.computeMega}+g${c.gfx}+gm${c.gfxMega} cqOldest=${c.maxAgeMs}}`
      );
      const p = r.pump;
      if (p) {
        parts.push(
          `pump{compiles=${p.compiles} urgent=${p.urgentCompiles} bypass=${p.urgentBypasses}` +
            ` rbYields=${p.readbackYields} capYields=${p.capacityYields} syncMs=${Math.round(p.syncMs)} maxSyncMs=${Math.round(p.maxSyncMs)}}`
        );
      }
    }
    if (s.occ) {
      const occMod = root && root.PlayGta6AsyncPipelineSlotPolicy ? root.PlayGta6AsyncPipelineSlotPolicy : null;
      if (occMod) parts.push(occMod.formatFragment(s.occ));
    }
    return parts.join(' ');
  }

  const api = Object.freeze({ attach, formatLine, snapshotRanged, STUCK_MS });

  if (root && typeof root === 'object') {
    root.PlayGta6AsyncPipelineStageStats = api;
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
