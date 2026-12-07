'use strict';

// Bounded same-band demand-waiter coalescing, claimed-peer lifecycle tracking, and
// batch distribution / fallback settlement for web/workers/wgpk_range_fetcher.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpkDemandCoalescer), Browser/Node ESM
// side-effect import, and Node.js CommonJS (module.exports).

(function initPlayGta6WgpkDemandCoalescer(root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6WgpkDemandCoalescer &&
    typeof root.PlayGta6WgpkDemandCoalescer.claimCoalescedDemandPeers === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpkDemandCoalescer;
    }
    return;
  }

  /** Tight bounds for coalescing queued demand waiters into one HTTP 206 Range fetch. */
  const DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES = 1024 * 1024; // 1 MiB
  const HIGH_BACKLOG_COALESCE_MAX_SPAN_BYTES = 2 * 1024 * 1024; // 2 MiB when >= 32 waiters queued
  const DEFAULT_DEMAND_COALESCE_MAX_ENTRIES = 16;
  const DEFAULT_DEMAND_COALESCE_SCAN_LIMIT = 256;
  const DEFAULT_MAX_COALESCE_GAP_BYTES = 64 * 1024; // 64 KiB
  const HIGH_BACKLOG_COALESCE_GAP_BYTES = 256 * 1024; // 256 KiB when >= 32 waiters queued
  const HIGH_BACKLOG_WAITERS_THRESHOLD = 32;

  /**
   * Scan up to `scanLimit` same-band waiters in `pack._rangeFetchWaiters` (`ahead === leadAhead`)
   * and claim nearby demand entries within `<= maxSpan` (1 MiB) and `<= maxGap` (64 KiB),
   * capped at `<= maxEntries` (16). Claimed peers are removed from `_rangeFetchWaiters` and
   * tracked in `pack._claimedCoalescedWaiters` so `reset()` / `destroy()` / `signal` abort can
   * cancel them immediately without waiting for the lead fetch.
   */
  function claimCoalescedDemandPeers(pack, leadDemand, leadAhead, coalesceEntryRanges, options = null) {
    const waiters = pack && pack._rangeFetchWaiters;
    if (
      !leadDemand ||
      leadDemand.keys ||
      !Array.isArray(waiters) ||
      waiters.length === 0 ||
      typeof coalesceEntryRanges !== 'function'
    ) {
      return null;
    }

    const highBacklog = waiters.length >= HIGH_BACKLOG_WAITERS_THRESHOLD;
    let maxSpan = highBacklog
      ? HIGH_BACKLOG_COALESCE_MAX_SPAN_BYTES
      : DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES;
    const clampSpan =
      pack._hasExplicitPrefetchSpan === true ||
      (pack._hasExplicitPrefetchSpan === undefined &&
        typeof pack._prefetchMaxSpanBytes === 'number' &&
        pack._prefetchMaxSpanBytes > 0 &&
        pack._prefetchMaxSpanBytes !== HIGH_BACKLOG_COALESCE_MAX_SPAN_BYTES);
    if (
      clampSpan &&
      typeof pack._prefetchMaxSpanBytes === 'number' &&
      pack._prefetchMaxSpanBytes > 0 &&
      pack._prefetchMaxSpanBytes < maxSpan
    ) {
      maxSpan = pack._prefetchMaxSpanBytes;
    }
    if (
      typeof pack._maxRangeChunkBytes === 'number' &&
      pack._maxRangeChunkBytes > 0 &&
      pack._maxRangeChunkBytes < maxSpan
    ) {
      maxSpan = pack._maxRangeChunkBytes;
    }
    if (leadDemand.length > maxSpan) {
      return null;
    }

    let maxGap = highBacklog ? HIGH_BACKLOG_COALESCE_GAP_BYTES : DEFAULT_MAX_COALESCE_GAP_BYTES;
    const clampGap =
      pack._hasExplicitPrefetchGap === true ||
      (pack._hasExplicitPrefetchGap === undefined &&
        typeof pack._prefetchMaxGapBytes === 'number' &&
        pack._prefetchMaxGapBytes >= 0 &&
        pack._prefetchMaxGapBytes !== DEFAULT_MAX_COALESCE_GAP_BYTES);
    if (
      clampGap &&
      typeof pack._prefetchMaxGapBytes === 'number' &&
      pack._prefetchMaxGapBytes >= 0 &&
      pack._prefetchMaxGapBytes < maxGap
    ) {
      maxGap = pack._prefetchMaxGapBytes;
    }

    const scanLimit =
      options && typeof options.scanLimit === 'number' && options.scanLimit > 0
        ? options.scanLimit
        : DEFAULT_DEMAND_COALESCE_SCAN_LIMIT;
    const maxEntries =
      options && typeof options.maxEntries === 'number' && options.maxEntries > 0
        ? options.maxEntries
        : DEFAULT_DEMAND_COALESCE_MAX_ENTRIES;

    const targetAhead = Boolean(leadAhead);
    const minStart = leadDemand.end - maxSpan;
    const maxEnd = leadDemand.start + maxSpan;

    let items = null;
    let sameBandScanned = 0;
    for (let i = 0; i < waiters.length; i += 1) {
      const w = waiters[i];
      if (!w) continue;
      if (targetAhead) {
        if (w.ahead !== true) continue;
      } else if (w.ahead === true) {
        continue;
      }
      if (w.priority || !w.demand || w.demand.keys || w.settled) continue;
      sameBandScanned += 1;
      const d = w.demand;
      if (
        d.generation === leadDemand.generation &&
        d.resetGen === leadDemand.resetGen &&
        d.length <= maxSpan &&
        d.start >= minStart &&
        d.end <= maxEnd
      ) {
        if (items === null) {
          items = [{ start: leadDemand.start, length: leadDemand.length, waiter: null }];
        }
        items.push({ start: d.start, length: d.length, waiter: w });
      }
      if (sameBandScanned >= scanLimit) break;
    }
    if (items === null) {
      return null;
    }

    const spans = coalesceEntryRanges(items, {
      maxCoalesceGapBytes: maxGap,
      maxCoalesceSpanBytes: maxSpan,
    });
    let span = null;
    for (let i = 0; i < spans.length && span === null; i += 1) {
      const es = spans[i].entries;
      for (let j = 0; j < es.length; j += 1) {
        if (es[j].waiter === null) {
          span = spans[i];
          break;
        }
      }
    }
    if (span === null || span.entries.length <= 1) {
      return null;
    }

    let chosen = span.entries;
    let batchStart = span.start;
    let batchEnd = span.end;
    let gapBytes = span.gapBytes;
    if (chosen.length > maxEntries) {
      let leadIdx = 0;
      for (let i = 0; i < chosen.length; i += 1) {
        if (chosen[i].waiter === null) {
          leadIdx = i;
          break;
        }
      }
      const sliceStart = Math.max(0, Math.min(leadIdx, chosen.length - maxEntries));
      chosen = chosen.slice(sliceStart, sliceStart + maxEntries);
      batchStart = chosen[0].start;
      batchEnd = chosen[0].start + chosen[0].length;
      gapBytes = 0;
      for (let i = 1; i < chosen.length; i += 1) {
        const s = chosen[i].start;
        const e = s + chosen[i].length;
        if (s > batchEnd) gapBytes += s - batchEnd;
        if (e > batchEnd) batchEnd = e;
      }
    }

    const claimed = new Set();
    let tracked = pack._claimedCoalescedWaiters;
    if (!tracked) {
      tracked = new Set();
      pack._claimedCoalescedWaiters = tracked;
    }
    for (let i = 0; i < chosen.length; i += 1) {
      const w = chosen[i].waiter;
      if (w !== null) {
        claimed.add(w);
        tracked.add(w);
      }
    }

    let writeIdx = 0;
    for (let i = 0; i < waiters.length; i += 1) {
      if (!claimed.has(waiters[i])) {
        waiters[writeIdx] = waiters[i];
        writeIdx += 1;
      }
    }
    waiters.length = writeIdx;

    return {
      start: batchStart,
      end: batchEnd,
      rangeEnd: batchEnd - 1,
      gapBytes,
      entries: chosen,
    };
  }

  /**
   * Settle all claimed peers of a coalesced batch either with an abort error (rejecting
   * each peer) or with `{ _coalescedFallback: true }` so each peer retries cleanly on its
   * own semaphore acquisition AFTER the batch's slot has already been released.
   */
  function settleCoalescedPeers(pack, batch, abortErr) {
    if (!batch || !Array.isArray(batch.entries)) {
      return;
    }
    const tracked = pack && pack._claimedCoalescedWaiters;
    for (let i = 0; i < batch.entries.length; i += 1) {
      const w = batch.entries[i].waiter;
      if (w !== null) {
        if (tracked) tracked.delete(w);
        if (abortErr) {
          w.cancel(abortErr);
        } else {
          w.resolve({ _coalescedFallback: true });
        }
      }
    }
  }

  /**
   * Synchronously cancel all currently claimed coalesced peer waiters on `pack`
   * (invoked by `abortQueuedRangeFetchesOnPack` on `reset()` / `destroy()`).
   */
  function abortClaimedCoalescedPeers(pack, err) {
    const tracked = pack && pack._claimedCoalescedWaiters;
    if (!tracked || tracked.size === 0) {
      return 0;
    }
    const snapshot = Array.from(tracked);
    tracked.clear();
    let cancelled = 0;
    for (let i = 0; i < snapshot.length; i += 1) {
      const w = snapshot[i];
      if (w && typeof w.cancel === 'function' && w.cancel(err) !== false) {
        cancelled += 1;
      }
    }
    return cancelled;
  }

  /**
   * Slice a completed coalesced HTTP 206/200 chunk into per-entry payloads, resolving
   * every claimed peer (or handing back `_coalescedFallback` for out-of-range tails) and
   * returning the lead entry's chunk.
   */
  function distributeCoalescedBatchChunk(pack, batch, chunk, sanitizeNonNegativeInt) {
    const tracked = pack && pack._claimedCoalescedWaiters;
    const totalForChunk =
      chunk.totalSize !== undefined && chunk.totalSize !== null
        ? chunk.totalSize
        : chunk.contentRange
          ? chunk.contentRange.total
          : null;
    let leadChunk = null;
    let delivered = 0;
    for (let i = 0; i < batch.entries.length; i += 1) {
      const item = batch.entries[i];
      if (item.waiter !== null && tracked) {
        tracked.delete(item.waiter);
      }
      const relStart = chunk.status === 206 ? item.start - batch.start : item.start;
      const relEnd = relStart + item.length;
      if (relStart < 0 || relEnd > chunk.bytes.byteLength) {
        if (item.waiter !== null) {
          item.waiter.resolve({ _coalescedFallback: true });
        }
        continue;
      }
      delivered += 1;
      const entryChunk = {
        status: 206,
        bytes: chunk.bytes.subarray(relStart, relEnd),
        contentRange: {
          start: item.start,
          end: item.start + item.length - 1,
          total: totalForChunk,
        },
        contentLength: item.length,
        etag: chunk.etag,
        lastModified: chunk.lastModified,
        totalSize: chunk.totalSize,
        _coalescedPeer: item.waiter !== null,
      };
      if (item.waiter !== null) {
        item.waiter.resolve({ _coalescedChunk: entryChunk });
      } else {
        leadChunk = entryChunk;
      }
    }
    if (delivered > 1) {
      pack._coalescedRangeFetches += 1;
      pack._coalescedEntriesFetched += delivered;
      pack._httpRequestsSavedByCoalescing += delivered - 1;
      pack._coalescedGapBytes += sanitizeNonNegativeInt(batch.gapBytes, 0);
      pack._statsVersion += 1;
    }
    return { leadChunk, delivered };
  }

  const DEFAULT_MAX_CONSECUTIVE_AHEAD_FETCHES = 2;
  const SMALL_RANGE_FETCH_BYTES = 32 * 1024;

  function isLargeRangeFetchWaiter(waiter) {
    const len = waiter && waiter.demand && waiter.demand.length;
    return typeof len === 'number' && Number.isFinite(len) && len > SMALL_RANGE_FETCH_BYTES;
  }

  /**
   * Tier rank within a single band (`ahead` or non-`ahead`):
   *   0 = demandPromoted + small (<= 32 KiB) — critical VisBuffer/lighting/tonemap/composite/HUD
   *   1 = demandPromoted + large (> 32 KiB)
   *   2 = non-demanded + small (<= 32 KiB)
   *   3 = non-demanded + large (> 32 KiB)
   * Preserves FIFO order within each tier (keeping existing coalescing & test order intact).
   */
  function getWaiterBandRank(waiter) {
    const demanded = Boolean(waiter && waiter.demandPromoted === true);
    const large = isLargeRangeFetchWaiter(waiter);
    if (demanded) return large ? 1 : 0;
    return large ? 3 : 2;
  }

  function pickBestInBand(waiters, wantAhead) {
    let bestIdx = -1;
    let bestRank = 99;
    for (let i = 0; i < waiters.length; i += 1) {
      const cand = waiters[i];
      if (!cand || cand.settled || cand.priority === true) continue;
      const isAhead = cand.ahead === true;
      if (isAhead !== wantAhead) {
        if (wantAhead && !isAhead) break;
        continue;
      }
      const rank = getWaiterBandRank(cand);
      if (rank < bestRank) {
        bestIdx = i;
        bestRank = rank;
        if (rank === 0) break;
      }
    }
    return bestIdx;
  }

  function pickNextRangeFetchWaiter(pack) {
    const waiters = pack && pack._rangeFetchWaiters;
    if (!Array.isArray(waiters) || waiters.length === 0) return null;
    while (waiters.length > 0 && (!waiters[0] || waiters[0].settled === true)) {
      waiters.shift();
    }
    if (waiters.length === 0) return null;
    const head = waiters[0];
    if (head && head.priority === true) {
      return waiters.shift();
    }
    const maxAhead =
      typeof pack._maxConsecutiveAheadFetches === 'number' && pack._maxConsecutiveAheadFetches >= 1
        ? pack._maxConsecutiveAheadFetches
        : DEFAULT_MAX_CONSECUTIVE_AHEAD_FETCHES;
    if (head && head.ahead === true) {
      const consecutive = pack._consecutiveAheadFetches || 0;
      if (consecutive >= maxAhead) {
        const computeIdx = pickBestInBand(waiters, false);
        if (computeIdx !== -1) {
          pack._consecutiveAheadFetches = 0;
          return waiters.splice(computeIdx, 1)[0];
        }
      }
      pack._consecutiveAheadFetches = consecutive + 1;
      const aheadIdx = pickBestInBand(waiters, true);
      if (aheadIdx > 0) {
        return waiters.splice(aheadIdx, 1)[0];
      }
      return waiters.shift();
    }
    pack._consecutiveAheadFetches = 0;
    const computeIdx = pickBestInBand(waiters, false);
    if (computeIdx > 0) {
      return waiters.splice(computeIdx, 1)[0];
    }
    return waiters.shift();
  }

  function buildPrefetchBatchFetchOpts(batch) {
    const entries = batch && Array.isArray(batch.entries) ? batch.entries : null;
    if (!entries || entries.length === 0) return null;
    const keys = new Set();
    let firstKey;
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (entry && entry.key !== undefined) {
        if (firstKey === undefined) firstKey = entry.key;
        keys.add(entry.key);
      }
    }
    if (keys.size === 0) return null;
    return {
      demand: {
        key: firstKey,
        keys,
        length: typeof batch.spanBytes === 'number' ? batch.spanBytes : 0,
      },
    };
  }

  function promoteRangeFetchWaiter(pack, key) {
    const waiters = pack && pack._rangeFetchWaiters;
    if (!Array.isArray(waiters) || waiters.length === 0 || !key) return false;
    let targetIdx = -1;
    for (let i = 0; i < waiters.length; i += 1) {
      const w = waiters[i];
      if (
        w &&
        !w.settled &&
        w.demand &&
        (w.demand.key === key || (w.demand.keys && w.demand.keys.has(key)))
      ) {
        if (w.priority === true) return false;
        if (w.ahead === true) {
          if (w.demandPromoted === true) {
            w.demandHits = (w.demandHits || 1) + 1;
            return false;
          }
          w.demandPromoted = true;
          w.demandHits = 1;
          return true;
        }
        targetIdx = i;
        break;
      }
    }
    if (targetIdx === -1) return false;
    const [waiter] = waiters.splice(targetIdx, 1);
    waiter.ahead = true;
    waiter.demandPromoted = true;
    waiter.demandHits = (waiter.demandHits || 0) + 1;
    let insertIdx = 0;
    while (
      insertIdx < waiters.length &&
      waiters[insertIdx] &&
      (waiters[insertIdx].priority === true || waiters[insertIdx].ahead === true)
    ) {
      insertIdx += 1;
    }
    waiters.splice(insertIdx, 0, waiter);
    return true;
  }

  const api = Object.freeze({
    DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES,
    HIGH_BACKLOG_COALESCE_MAX_SPAN_BYTES,
    DEFAULT_DEMAND_COALESCE_MAX_ENTRIES,
    DEFAULT_DEMAND_COALESCE_SCAN_LIMIT,
    DEFAULT_MAX_COALESCE_GAP_BYTES,
    HIGH_BACKLOG_COALESCE_GAP_BYTES,
    HIGH_BACKLOG_WAITERS_THRESHOLD,
    DEFAULT_MAX_CONSECUTIVE_AHEAD_FETCHES,
    buildPrefetchBatchFetchOpts,
    claimCoalescedDemandPeers,
    settleCoalescedPeers,
    abortClaimedCoalescedPeers,
    distributeCoalescedBatchChunk,
    pickNextRangeFetchWaiter,
    promoteRangeFetchWaiter,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpkDemandCoalescer = api;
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
