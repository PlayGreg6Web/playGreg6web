'use strict';

// Ranged WGPK fetch-path counters (#2419): per-shader requests issued / completed / failed,
// re-fetches of a shader whose text was already fetched once (LRU eviction or release),
// semaphore wait vs network time per HTTP 206 request, and the worker-side time a fetched
// shader waits in the ranged compile queue. Latencies go into fixed log2 millisecond
// histograms (no per-request allocation); percentiles are bucket upper bounds.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpkFetchStats), Browser/Node ESM side-effect import,
// and Node.js CommonJS (module.exports).

(function initPlayGta6WgpkFetchStats(root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6WgpkFetchStats &&
    typeof root.PlayGta6WgpkFetchStats.createFetchStats === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpkFetchStats;
    }
    return;
  }

  // Bucket 0: < 1 ms; bucket i (1..N-2): [2^(i-1), 2^i) ms; last bucket: everything longer.
  const HIST_BUCKETS = 20;

  function nowMs() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function createHistogram() {
    return { buckets: new Uint32Array(HIST_BUCKETS), count: 0, sumMs: 0, maxMs: 0 };
  }

  function recordMs(hist, ms) {
    const v = typeof ms === 'number' && ms > 0 ? ms : 0;
    let idx = 0;
    if (v >= 1) {
      idx = Math.min(HIST_BUCKETS - 1, 1 + Math.floor(Math.log2(v)));
    }
    hist.buckets[idx] += 1;
    hist.count += 1;
    hist.sumMs += v;
    if (v > hist.maxMs) hist.maxMs = v;
  }

  /** Upper bound (ms) of the bucket holding quantile `q` (0..1); 0 when empty. */
  function percentileMs(hist, q) {
    if (!hist || hist.count === 0) return 0;
    const target = Math.max(1, Math.ceil(hist.count * q));
    let seen = 0;
    for (let i = 0; i < HIST_BUCKETS; i += 1) {
      seen += hist.buckets[i];
      if (seen >= target) {
        return i === HIST_BUCKETS - 1 ? Math.ceil(hist.maxMs) : i === 0 ? 1 : 2 ** i;
      }
    }
    return Math.ceil(hist.maxMs);
  }

  function summarizeHistogram(hist) {
    return {
      count: hist.count,
      p50Ms: percentileMs(hist, 0.5),
      p90Ms: percentileMs(hist, 0.9),
      maxMs: Math.ceil(hist.maxMs),
      avgMs: hist.count > 0 ? Math.round(hist.sumMs / hist.count) : 0,
    };
  }

  function createFetchStats() {
    return {
      // Per-shader getWgslAsync misses that started a fetch, and how they settled.
      shaderFetchesIssued: 0,
      shaderFetchesCompleted: 0,
      shaderFetchesFailed: 0,
      // Misses for a shader whose text was fetched before (evicted / released, fetched again).
      shaderRefetches: 0,
      shaderLatency: createHistogram(),
      // HTTP 206 requests (shader payloads, prefetch batches, continuations, retries).
      httpRequests: 0,
      httpFailures: 0,
      httpBytes: 0,
      slotWait: createHistogram(),
      network: createHistogram(),
      peakSlotWaiters: 0,
      // Worker side: fetched WGSL -> module committed (ranged compile queue + compile).
      compileQueueWait: createHistogram(),
      startedMs: nowMs(),
    };
  }

  function noteSlotWaiters(stats, waiters) {
    if (stats && waiters > stats.peakSlotWaiters) stats.peakSlotWaiters = waiters;
  }

  function summarizeFetchStats(stats) {
    if (!stats) return null;
    const elapsedS = Math.max(0.001, (nowMs() - stats.startedMs) / 1000);
    return {
      elapsedS: Math.round(elapsedS),
      shaderFetchesIssued: stats.shaderFetchesIssued,
      shaderFetchesCompleted: stats.shaderFetchesCompleted,
      shaderFetchesFailed: stats.shaderFetchesFailed,
      shaderRefetches: stats.shaderRefetches,
      shaderFetchesPerS: Math.round((stats.shaderFetchesCompleted / elapsedS) * 10) / 10,
      shaderLatency: summarizeHistogram(stats.shaderLatency),
      httpRequests: stats.httpRequests,
      httpFailures: stats.httpFailures,
      httpBytes: stats.httpBytes,
      slotWait: summarizeHistogram(stats.slotWait),
      network: summarizeHistogram(stats.network),
      peakSlotWaiters: stats.peakSlotWaiters,
      compileQueueWait: summarizeHistogram(stats.compileQueueWait),
    };
  }

  function formatHist(label, s) {
    return `${label}=${s.p50Ms}/${s.p90Ms}/${s.maxMs}ms`;
  }

  /** One-line `key=value` digest of `summarizeFetchStats` for worker diagnostics. */
  function formatFetchStatsLine(summary) {
    if (!summary) return '';
    return (
      `issued=${summary.shaderFetchesIssued} done=${summary.shaderFetchesCompleted} ` +
      `failed=${summary.shaderFetchesFailed} refetch=${summary.shaderRefetches} ` +
      `rate=${summary.shaderFetchesPerS}/s ${formatHist('lat', summary.shaderLatency)} ` +
      `http=${summary.httpRequests} httpFail=${summary.httpFailures} ` +
      `MiB=${Math.round(summary.httpBytes / 104857.6) / 10} ` +
      `${formatHist('slotWait', summary.slotWait)} ${formatHist('net', summary.network)} ` +
      `peakWaiters=${summary.peakSlotWaiters} ${formatHist('compileQ', summary.compileQueueWait)}`
    );
  }

  // One record per worker realm: the fetcher records into it and the worker diagnostics read it.
  let shared = createFetchStats();

  function getSharedFetchStats() {
    return shared;
  }

  function resetSharedFetchStats() {
    shared = createFetchStats();
    return shared;
  }

  /** Count one HTTP 206 request: `slotWaitStartMs` is when it started waiting for a range slot. */
  function trackHttpRequest(request, slotWaitStartMs) {
    const stats = shared;
    const netStartMs = nowMs();
    recordMs(stats.slotWait, netStartMs - slotWaitStartMs);
    stats.httpRequests += 1;
    return request.then(
      (chunk) => {
        recordMs(stats.network, nowMs() - netStartMs);
        const bytes = chunk && chunk.bytes ? chunk.bytes.byteLength : 0;
        stats.httpBytes += typeof bytes === 'number' && bytes > 0 ? bytes : 0;
        return chunk;
      },
      (err) => {
        recordMs(stats.network, nowMs() - netStartMs);
        stats.httpFailures += 1;
        throw err;
      }
    );
  }

  /** Count one per-shader payload fetch; `entry` is the pack's TOC entry (marks it fetched once). */
  function trackShaderFetch(fetchPromise, entry) {
    const stats = shared;
    const startMs = nowMs();
    stats.shaderFetchesIssued += 1;
    if (entry._rangedFetchedOnce === true) {
      stats.shaderRefetches += 1;
    }
    fetchPromise.then(
      (wgsl) => {
        recordMs(stats.shaderLatency, nowMs() - startMs);
        if (typeof wgsl === 'string') {
          stats.shaderFetchesCompleted += 1;
          entry._rangedFetchedOnce = true;
        } else {
          stats.shaderFetchesFailed += 1;
        }
      },
      () => {
        recordMs(stats.shaderLatency, nowMs() - startMs);
        stats.shaderFetchesFailed += 1;
      }
    );
  }

  const api = Object.freeze({
    HIST_BUCKETS,
    nowMs,
    createHistogram,
    recordMs,
    percentileMs,
    summarizeHistogram,
    createFetchStats,
    noteSlotWaiters,
    summarizeFetchStats,
    formatFetchStatsLine,
    getSharedFetchStats,
    resetSharedFetchStats,
    trackHttpRequest,
    trackShaderFetch,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpkFetchStats = api;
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
