'use strict';

// Cohesive adaptive slab-vs-chunk fetch tier classifier for ImmutableHttpfsCache.
// Eliminates read amplification on random archive seeks (e.g., 4-64 KiB .rpf reads)
// by fetching aligned chunks on random/probe access while automatically promoting
// sequential streams and video files (.bk2/.bik) to multi-megabyte slabs + prefetch.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6IoAdaptiveSlab) and Node.js CommonJS (module.exports).

(function initPlayGta6IoAdaptiveSlab(globalScope) {
  const DEFAULT_MAX_TRACKED_URLS = 512;
  const MAX_TRACKED_URLS_LIMIT = 4096;
  const DEFAULT_PROMOTE_SEQUENTIAL_READS = 3;
  const DEFAULT_PROMOTE_SEQUENTIAL_BYTES = 256 * 1024;
  const DEFAULT_DEMOTE_RANDOM_READS = 2;
  const DEFAULT_LARGE_READ_SLAB_BYTES = 1024 * 1024;
  const DEFAULT_CONTIGUOUS_GAP_BYTES = 64 * 1024;
  const MAX_CONTIGUOUS_GAP_BYTES = 1024 * 1024;
  const MAX_BACKWARD_JITTER_BYTES = 2 * 1024 * 1024;
  const MAX_DISTANT_SEEK_WINDOW_BYTES = 16 * 1024 * 1024;
  const MIN_ONE_SHOT_SLAB_BYTES = 64 * 1024;
  const DEFAULT_MAX_ONE_SHOT_SLAB_AMP = 1.5;
  const MAX_SEQ_BYTES_TRACKED = 64 * 1024 * 1024;
  const MAX_THRESHOLD_COUNT = 64;
  const MAX_DEMOTION_STREAK = 4;
  const VIDEO_STREAM_RE = /\.(?:bk2|bik)(?:[?#].*)?$/i;

  function toPosInt(value, fallback, maxLimit = Number.MAX_SAFE_INTEGER) {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
      return fallback;
    }
    return value > maxLimit ? maxLimit : value;
  }

  function sanitizeOptSize(value) {
    return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : 0;
  }

  function isSafeRange(offset, length) {
    return (
      typeof offset === 'number' &&
      typeof length === 'number' &&
      Number.isSafeInteger(offset) &&
      Number.isSafeInteger(length) &&
      offset >= 0 &&
      length > 0 &&
      offset <= Number.MAX_SAFE_INTEGER - length
    );
  }

  function isVideoStreamUrl(url) {
    return typeof url === 'string' && url.length >= 4 && VIDEO_STREAM_RE.test(url);
  }

  class AdaptiveSlabPolicy {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxTrackedUrls = toPosInt(
        opts.maxTrackedUrls,
        DEFAULT_MAX_TRACKED_URLS,
        MAX_TRACKED_URLS_LIMIT,
      );
      this._promoteThreshold = toPosInt(
        opts.promoteSequentialReads,
        DEFAULT_PROMOTE_SEQUENTIAL_READS,
        MAX_THRESHOLD_COUNT,
      );
      this._promoteSequentialBytes = toPosInt(
        opts.promoteSequentialBytes,
        DEFAULT_PROMOTE_SEQUENTIAL_BYTES,
        MAX_SEQ_BYTES_TRACKED,
      );
      this._demoteThreshold = toPosInt(
        opts.demoteRandomReads,
        DEFAULT_DEMOTE_RANDOM_READS,
        MAX_THRESHOLD_COUNT,
      );
      this._largeReadSlabBytes = toPosInt(
        opts.largeReadSlabBytes,
        DEFAULT_LARGE_READ_SLAB_BYTES,
        MAX_SEQ_BYTES_TRACKED,
      );
      this._contiguousGapBytes = toPosInt(
        opts.contiguousGapBytes,
        DEFAULT_CONTIGUOUS_GAP_BYTES,
        MAX_CONTIGUOUS_GAP_BYTES,
      );

      // O(1) bounded LRU map:
      // url -> { tier: 0|1, lastOffset, lastEndOffset, frontierEndOffset, seqCount, seqBytes, randCount, demotionStreak, tier1ProgressBytes }
      this._urls = new Map();
      this._mruUrl = undefined;
      this._stats = {
        chunkRoutedReads: 0,
        slabRoutedReads: 0,
        sequentialPromotions: 0,
        randomDemotions: 0,
        distantSeekDemotions: 0,
        hysteresisHoldoffs: 0,
        videoFastPathReads: 0,
        largeReadPromotions: 0,
        chunkOpenProbes: 0,
        evictions: 0,
        invalidRangeReads: 0,
      };
    }

    _getOrCreateState(url) {
      let st = this._urls.get(url);
      if (st !== undefined) {
        if (url !== this._mruUrl) {
          this._urls.delete(url);
          this._urls.set(url, st);
          this._mruUrl = url;
        }
        return st;
      }
      while (this._urls.size >= this._maxTrackedUrls) {
        const oldest = this._urls.keys().next().value;
        if (oldest === undefined) break;
        this._urls.delete(oldest);
        if (this._mruUrl === oldest) {
          this._mruUrl = undefined;
        }
        this._stats.evictions += 1;
      }
      st = {
        tier: 0,
        lastOffset: -1,
        lastEndOffset: -1,
        frontierEndOffset: -1,
        seqCount: 0,
        seqBytes: 0,
        randCount: 0,
        demotionStreak: 0,
        tier1ProgressBytes: 0,
      };
      this._urls.set(url, st);
      this._mruUrl = url;
      return st;
    }

    shouldUseSlabForOpen(url) {
      if (isVideoStreamUrl(url)) {
        return true;
      }
      this._stats.chunkOpenProbes += 1;
      return false;
    }

    isUrlInSlabTier(url) {
      if (isVideoStreamUrl(url)) {
        return true;
      }
      if (typeof url !== 'string' || url.length === 0) {
        return false;
      }
      const st = this._urls.get(url);
      return Boolean(st && st.tier === 1);
    }

    _updatePattern(url, offset, length, gapLimit, slabSize, chunkSize) {
      const st = this._getOrCreateState(url);
      const endOffset = offset + length;
      const effChunk =
        chunkSize > 0
          ? Math.min(chunkSize, MAX_CONTIGUOUS_GAP_BYTES)
          : DEFAULT_CONTIGUOUS_GAP_BYTES;
      const effSlab =
        slabSize > 0
          ? Math.min(Math.max(slabSize, effChunk), MAX_DISTANT_SEEK_WINDOW_BYTES)
          : 2 * 1024 * 1024;
      if (st.lastEndOffset >= 0) {
        const frontier = st.frontierEndOffset >= 0 ? st.frontierEndOffset : st.lastEndOffset;
        const backwardJitter = Math.min(
          8 * Math.max(effChunk, 64 * 1024),
          effSlab,
          MAX_BACKWARD_JITTER_BYTES,
        );
        const minContiguousOffset = frontier > backwardJitter ? frontier - backwardJitter : 0;
        const maxContiguousOffset =
          frontier <= Number.MAX_SAFE_INTEGER - gapLimit
            ? frontier + gapLimit
            : Number.MAX_SAFE_INTEGER;
        const maxLastEndGap =
          st.lastEndOffset <= Number.MAX_SAFE_INTEGER - gapLimit
            ? st.lastEndOffset + gapLimit
            : Number.MAX_SAFE_INTEGER;
        const isContiguous =
          st.tier === 1 || st.seqCount > 0
            ? offset >= minContiguousOffset && offset <= maxContiguousOffset
            : offset >= st.lastOffset && offset <= maxLastEndGap;
        if (isContiguous) {
          const forwardAdvance = endOffset > frontier ? endOffset - frontier : 0;
          if (forwardAdvance > 0 || offset !== st.lastOffset) {
            st.seqCount = Math.min(st.seqCount + 1, 1024);
          }
          st.seqBytes = Math.min(st.seqBytes + forwardAdvance, MAX_SEQ_BYTES_TRACKED);
          if (endOffset > frontier) {
            st.frontierEndOffset = endOffset;
          }
          st.randCount = 0;
          if (st.tier === 1) {
            if (forwardAdvance > 0) {
              st.tier1ProgressBytes = Math.min(
                st.tier1ProgressBytes + forwardAdvance,
                MAX_SEQ_BYTES_TRACKED,
              );
              if (st.demotionStreak > 0 && st.tier1ProgressBytes >= effSlab) {
                st.demotionStreak = 0;
              }
            }
          } else {
            const minSeqBytes =
              slabSize > 0
                ? Math.min(
                    this._promoteSequentialBytes,
                    Math.max(effChunk * 2, Math.floor(effSlab / 4)),
                  )
                : this._promoteSequentialBytes;
            const largeSequentialThreshold = Math.max(effSlab, this._largeReadSlabBytes);
            const baseWouldPromote =
              (st.seqCount >= this._promoteThreshold && st.seqBytes >= minSeqBytes) ||
              (st.seqCount >= 1 && forwardAdvance > 0 && st.seqBytes >= largeSequentialThreshold);
            const streak = st.demotionStreak;
            const effPromoteReads =
              streak > 0 ? Math.min(32, this._promoteThreshold + streak) : this._promoteThreshold;
            const hystScale = streak + 1;
            const effMinSeqBytes =
              streak > 0 ? Math.min(MAX_SEQ_BYTES_TRACKED, minSeqBytes * hystScale) : minSeqBytes;
            const effLargeSeqBytes =
              streak > 0
                ? Math.min(MAX_SEQ_BYTES_TRACKED, largeSequentialThreshold * hystScale)
                : largeSequentialThreshold;
            const shouldPromote =
              (st.seqCount >= effPromoteReads && st.seqBytes >= effMinSeqBytes) ||
              (st.seqCount >= 1 && forwardAdvance > 0 && st.seqBytes >= effLargeSeqBytes);
            if (shouldPromote) {
              st.tier = 1;
              st.tier1ProgressBytes = 0;
              this._stats.sequentialPromotions += 1;
            } else if (baseWouldPromote && streak > 0) {
              this._stats.hysteresisHoldoffs += 1;
            }
          }
        } else {
          const lowerBound = frontier > effSlab ? frontier - effSlab : 0;
          const upperBound =
            frontier <= Number.MAX_SAFE_INTEGER - effSlab
              ? frontier + effSlab
              : Number.MAX_SAFE_INTEGER;
          const isDistantSeek = offset < lowerBound || offset > upperBound;
          st.randCount = Math.min(st.randCount + 1, 1024);
          st.seqCount = 0;
          st.seqBytes = Math.min(length, MAX_SEQ_BYTES_TRACKED);
          st.frontierEndOffset = endOffset;
          if (st.tier === 1 && (isDistantSeek || st.randCount >= this._demoteThreshold)) {
            st.tier = 0;
            st.tier1ProgressBytes = 0;
            st.demotionStreak = Math.min(st.demotionStreak + 1, MAX_DEMOTION_STREAK);
            this._stats.randomDemotions += 1;
            if (isDistantSeek) {
              this._stats.distantSeekDemotions += 1;
            }
          }
        }
      } else {
        st.seqBytes = Math.min(length, MAX_SEQ_BYTES_TRACKED);
        st.frontierEndOffset = endOffset;
      }
      st.lastOffset = offset;
      st.lastEndOffset = endOffset;
      return st;
    }

    /**
     * Record a synchronous RAM cache hit (chunk or slab) so sequential runs stay tracked
     * across cached chunks/slabs without false jump demotions at slab boundaries.
     */
    observeHit(url, offset, length, chunkSize, slabSize = 0) {
      if (
        typeof url !== 'string' ||
        url.length === 0 ||
        !isSafeRange(offset, length) ||
        isVideoStreamUrl(url)
      ) {
        return;
      }
      const safeChunk = sanitizeOptSize(chunkSize);
      const safeSlab = sanitizeOptSize(slabSize);
      const gap = Math.min(
        Math.max(this._contiguousGapBytes, safeChunk),
        MAX_CONTIGUOUS_GAP_BYTES,
      );
      this._updatePattern(url, offset, length, gap, safeSlab, safeChunk);
    }

    /**
     * Classify a cache-miss read as `'slab'` (multi-MiB + prefetch) or `'chunk'` (coalesced aligned chunks).
     */
    classifyRead(url, offset, length, slabSize, chunkSize) {
      if (isVideoStreamUrl(url)) {
        this._stats.videoFastPathReads += 1;
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      if (typeof url !== 'string' || url.length === 0 || !isSafeRange(offset, length)) {
        this._stats.invalidRangeReads += 1;
        this._stats.chunkRoutedReads += 1;
        return 'chunk';
      }
      const safeSlab = sanitizeOptSize(slabSize);
      const safeChunk = sanitizeOptSize(chunkSize);
      if (safeSlab > 0 && safeChunk > 0 && safeSlab <= safeChunk) {
        // Pathological slabSize <= chunkSize offers zero streaming gain; stay in chunk tier.
        this._stats.chunkRoutedReads += 1;
        return 'chunk';
      }
      const gap = Math.min(
        Math.max(this._contiguousGapBytes, safeChunk),
        MAX_CONTIGUOUS_GAP_BYTES,
      );
      const st = this._updatePattern(url, offset, length, gap, safeSlab, safeChunk);
      if (st.tier === 1) {
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      const minLargeFloor =
        safeChunk > 0
          ? Math.min(this._largeReadSlabBytes, Math.max(MIN_ONE_SHOT_SLAB_BYTES, safeChunk * 2))
          : Math.min(this._largeReadSlabBytes, MIN_ONE_SHOT_SLAB_BYTES);
      const largeThreshold = Math.max(
        minLargeFloor,
        Math.min(safeSlab > 0 ? safeSlab : this._largeReadSlabBytes, this._largeReadSlabBytes),
      );
      if (length >= largeThreshold) {
        // Only route an isolated non-sequential large read to slab mode when slab rounding
        // keeps read amplification <= 1.5x; otherwise coalesced aligned chunks fetch the exact
        // range in 1 HTTP 206 request without wasting 2-4 MiB or latching tier=1 on random seeks.
        let lowAmpForSlab = true;
        if (safeSlab > 0) {
          const firstSlab = Math.floor(offset / safeSlab);
          const lastSlab = Math.floor((offset + length - 1) / safeSlab);
          const slabCount = lastSlab - firstSlab + 1;
          lowAmpForSlab = slabCount <= (length * DEFAULT_MAX_ONE_SHOT_SLAB_AMP) / safeSlab;
        }
        if (lowAmpForSlab) {
          this._stats.largeReadPromotions += 1;
          this._stats.slabRoutedReads += 1;
          return 'slab';
        }
      }
      this._stats.chunkRoutedReads += 1;
      return 'chunk';
    }

    delete(url) {
      if (this._mruUrl === url) {
        this._mruUrl = undefined;
      }
      return this._urls.delete(url);
    }

    clear() {
      this._urls.clear();
      this._mruUrl = undefined;
    }

    resetStats() {
      this._stats.chunkRoutedReads = 0;
      this._stats.slabRoutedReads = 0;
      this._stats.sequentialPromotions = 0;
      this._stats.randomDemotions = 0;
      this._stats.distantSeekDemotions = 0;
      this._stats.hysteresisHoldoffs = 0;
      this._stats.videoFastPathReads = 0;
      this._stats.largeReadPromotions = 0;
      this._stats.chunkOpenProbes = 0;
      this._stats.evictions = 0;
      this._stats.invalidRangeReads = 0;
    }

    readStatsInto(target) {
      const out = target && typeof target === 'object' ? target : {};
      out.trackedUrls = this._urls.size;
      out.maxTrackedUrls = this._maxTrackedUrls;
      out.chunkRoutedReads = this._stats.chunkRoutedReads;
      out.slabRoutedReads = this._stats.slabRoutedReads;
      out.sequentialPromotions = this._stats.sequentialPromotions;
      out.randomDemotions = this._stats.randomDemotions;
      out.distantSeekDemotions = this._stats.distantSeekDemotions;
      out.hysteresisHoldoffs = this._stats.hysteresisHoldoffs;
      out.videoFastPathReads = this._stats.videoFastPathReads;
      out.largeReadPromotions = this._stats.largeReadPromotions;
      out.chunkOpenProbes = this._stats.chunkOpenProbes;
      out.evictions = this._stats.evictions;
      out.invalidRangeReads = this._stats.invalidRangeReads;
      return out;
    }

    getStats() {
      return this.readStatsInto({});
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_TRACKED_URLS,
    MAX_TRACKED_URLS_LIMIT,
    DEFAULT_PROMOTE_SEQUENTIAL_READS,
    DEFAULT_PROMOTE_SEQUENTIAL_BYTES,
    DEFAULT_DEMOTE_RANDOM_READS,
    DEFAULT_LARGE_READ_SLAB_BYTES,
    MAX_CONTIGUOUS_GAP_BYTES,
    MAX_BACKWARD_JITTER_BYTES,
    isVideoStreamUrl,
    AdaptiveSlabPolicy,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6IoAdaptiveSlab = exportedApi;
  } else if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6IoAdaptiveSlab = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
