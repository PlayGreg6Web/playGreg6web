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
  const DEFAULT_PROMOTE_SEQUENTIAL_READS = 3;
  const DEFAULT_PROMOTE_SEQUENTIAL_BYTES = 256 * 1024;
  const DEFAULT_DEMOTE_RANDOM_READS = 2;
  const DEFAULT_LARGE_READ_SLAB_BYTES = 1024 * 1024;
  const DEFAULT_CONTIGUOUS_GAP_BYTES = 64 * 1024;
  const DEFAULT_MAX_ONE_SHOT_SLAB_AMP = 1.5;
  const MAX_SEQ_BYTES_TRACKED = 64 * 1024 * 1024;
  const VIDEO_STREAM_RE = /\.(?:bk2|bik)(?:[?#].*)?$/i;

  function toPosInt(value, fallback) {
    return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
      ? value
      : fallback;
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
    return typeof url === 'string' && VIDEO_STREAM_RE.test(url);
  }

  class AdaptiveSlabPolicy {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxTrackedUrls = toPosInt(opts.maxTrackedUrls, DEFAULT_MAX_TRACKED_URLS);
      this._promoteThreshold = toPosInt(
        opts.promoteSequentialReads,
        DEFAULT_PROMOTE_SEQUENTIAL_READS,
      );
      this._promoteSequentialBytes = toPosInt(
        opts.promoteSequentialBytes,
        DEFAULT_PROMOTE_SEQUENTIAL_BYTES,
      );
      this._demoteThreshold = toPosInt(
        opts.demoteRandomReads,
        DEFAULT_DEMOTE_RANDOM_READS,
      );
      this._largeReadSlabBytes = toPosInt(
        opts.largeReadSlabBytes,
        DEFAULT_LARGE_READ_SLAB_BYTES,
      );
      this._contiguousGapBytes = toPosInt(
        opts.contiguousGapBytes,
        DEFAULT_CONTIGUOUS_GAP_BYTES,
      );

      // O(1) bounded LRU map:
      // url -> { tier: 0|1, lastOffset, lastEndOffset, frontierEndOffset, seqCount, seqBytes, randCount }
      this._urls = new Map();
      this._mruUrl = undefined;
      this._stats = {
        chunkRoutedReads: 0,
        slabRoutedReads: 0,
        sequentialPromotions: 0,
        randomDemotions: 0,
        distantSeekDemotions: 0,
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
      const effChunk = chunkSize > 0 ? chunkSize : DEFAULT_CONTIGUOUS_GAP_BYTES;
      const effSlab = slabSize > 0 ? slabSize : 2 * 1024 * 1024;
      if (st.lastEndOffset >= 0) {
        const frontier = st.frontierEndOffset >= 0 ? st.frontierEndOffset : st.lastEndOffset;
        const backwardJitter = Math.min(8 * Math.max(effChunk, 64 * 1024), effSlab);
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
          const minSeqBytes =
            slabSize > 0
              ? Math.min(
                  this._promoteSequentialBytes,
                  Math.max(effChunk * 2, Math.floor(slabSize / 4)),
                )
              : this._promoteSequentialBytes;
          const largeSequentialThreshold = Math.max(effSlab, this._largeReadSlabBytes);
          const shouldPromote =
            (st.seqCount >= this._promoteThreshold && st.seqBytes >= minSeqBytes) ||
            (st.seqCount >= 1 && forwardAdvance > 0 && st.seqBytes >= largeSequentialThreshold);
          if (st.tier === 0 && shouldPromote) {
            st.tier = 1;
            this._stats.sequentialPromotions += 1;
          }
        } else {
          const lowerBound = frontier > effSlab ? frontier - effSlab : 0;
          const upperBound =
            frontier <= Number.MAX_SAFE_INTEGER - effSlab
              ? frontier + effSlab
              : Number.MAX_SAFE_INTEGER;
          const isDistantSeek = offset < lowerBound || offset > upperBound;
          st.randCount += 1;
          st.seqCount = 0;
          st.seqBytes = Math.min(length, MAX_SEQ_BYTES_TRACKED);
          st.frontierEndOffset = endOffset;
          if (st.tier === 1 && (isDistantSeek || st.randCount >= this._demoteThreshold)) {
            st.tier = 0;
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
      const gap = Math.max(this._contiguousGapBytes, safeChunk);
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
      const gap = Math.max(this._contiguousGapBytes, safeChunk);
      const st = this._updatePattern(url, offset, length, gap, safeSlab, safeChunk);
      if (st.tier === 1) {
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      const largeThreshold = Math.min(
        safeSlab > 0 ? safeSlab : this._largeReadSlabBytes,
        this._largeReadSlabBytes,
      );
      if (length >= largeThreshold) {
        // Only route an isolated non-sequential large read to slab mode when slab rounding
        // keeps read amplification <= 1.5x; otherwise coalesced aligned chunks fetch the exact
        // range in 1 HTTP 206 request without wasting 2-4 MiB or latching tier=1 on random seeks.
        let lowAmpForSlab = true;
        if (safeSlab > 0) {
          const firstSlab = Math.floor(offset / safeSlab);
          const lastSlab = Math.floor((offset + length - 1) / safeSlab);
          const slabSpan = (lastSlab - firstSlab + 1) * safeSlab;
          lowAmpForSlab = slabSpan <= length * DEFAULT_MAX_ONE_SHOT_SLAB_AMP;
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
      this._stats.videoFastPathReads = 0;
      this._stats.largeReadPromotions = 0;
      this._stats.chunkOpenProbes = 0;
      this._stats.evictions = 0;
      this._stats.invalidRangeReads = 0;
    }

    getStats() {
      return {
        trackedUrls: this._urls.size,
        maxTrackedUrls: this._maxTrackedUrls,
        chunkRoutedReads: this._stats.chunkRoutedReads,
        slabRoutedReads: this._stats.slabRoutedReads,
        sequentialPromotions: this._stats.sequentialPromotions,
        randomDemotions: this._stats.randomDemotions,
        distantSeekDemotions: this._stats.distantSeekDemotions,
        videoFastPathReads: this._stats.videoFastPathReads,
        largeReadPromotions: this._stats.largeReadPromotions,
        chunkOpenProbes: this._stats.chunkOpenProbes,
        evictions: this._stats.evictions,
        invalidRangeReads: this._stats.invalidRangeReads,
      };
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_TRACKED_URLS,
    DEFAULT_PROMOTE_SEQUENTIAL_READS,
    DEFAULT_PROMOTE_SEQUENTIAL_BYTES,
    DEFAULT_DEMOTE_RANDOM_READS,
    DEFAULT_LARGE_READ_SLAB_BYTES,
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
