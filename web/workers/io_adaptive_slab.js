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
  const DEFAULT_DEMOTE_RANDOM_READS = 4;
  const DEFAULT_LARGE_READ_SLAB_BYTES = 256 * 1024;
  const DEFAULT_CONTIGUOUS_GAP_BYTES = 64 * 1024;
  const VIDEO_STREAM_RE = /\.(?:bk2|bik)(?:[?#].*)?$/i;

  function toPosInt(value, fallback) {
    return Number.isInteger(value) && value > 0 ? value : fallback;
  }

  function isVideoStreamUrl(url) {
    return typeof url === 'string' && VIDEO_STREAM_RE.test(url);
  }

  class AdaptiveSlabPolicy {
    constructor(options = {}) {
      this._maxTrackedUrls = toPosInt(options.maxTrackedUrls, DEFAULT_MAX_TRACKED_URLS);
      this._promoteThreshold = toPosInt(
        options.promoteSequentialReads,
        DEFAULT_PROMOTE_SEQUENTIAL_READS,
      );
      this._demoteThreshold = toPosInt(
        options.demoteRandomReads,
        DEFAULT_DEMOTE_RANDOM_READS,
      );
      this._largeReadSlabBytes = toPosInt(
        options.largeReadSlabBytes,
        DEFAULT_LARGE_READ_SLAB_BYTES,
      );
      this._contiguousGapBytes = toPosInt(
        options.contiguousGapBytes,
        DEFAULT_CONTIGUOUS_GAP_BYTES,
      );

      // url -> { tier: 0|1, lastOffset: number, lastEndOffset: number, seqCount: number, randCount: number }
      this._urls = new Map();
      this._stats = {
        chunkRoutedReads: 0,
        slabRoutedReads: 0,
        sequentialPromotions: 0,
        randomDemotions: 0,
        videoFastPathReads: 0,
        largeReadPromotions: 0,
        chunkOpenProbes: 0,
      };
    }

    _getOrCreateState(url) {
      let st = this._urls.get(url);
      if (st !== undefined) {
        return st;
      }
      while (this._urls.size >= this._maxTrackedUrls) {
        const oldest = this._urls.keys().next().value;
        if (oldest === undefined) break;
        this._urls.delete(oldest);
      }
      st = {
        tier: 0,
        lastOffset: -1,
        lastEndOffset: -1,
        seqCount: 0,
        randCount: 0,
      };
      this._urls.set(url, st);
      return st;
    }

    shouldUseSlabForOpen(url) {
      if (isVideoStreamUrl(url)) {
        return true;
      }
      this._stats.chunkOpenProbes += 1;
      return false;
    }

    _updatePattern(url, offset, length, gapLimit) {
      const st = this._getOrCreateState(url);
      const endOffset = offset + length;
      if (st.lastEndOffset >= 0) {
        const isForwardContiguous =
          offset >= st.lastOffset && offset <= st.lastEndOffset + gapLimit;
        if (isForwardContiguous) {
          st.seqCount += 1;
          st.randCount = 0;
          if (st.tier === 0 && st.seqCount >= this._promoteThreshold) {
            st.tier = 1;
            this._stats.sequentialPromotions += 1;
          }
        } else {
          st.randCount += 1;
          st.seqCount = 0;
          if (st.tier === 1 && st.randCount >= this._demoteThreshold) {
            st.tier = 0;
            this._stats.randomDemotions += 1;
          }
        }
      }
      st.lastOffset = offset;
      st.lastEndOffset = endOffset;
      return st;
    }

    /**
     * Record a synchronous RAM cache hit so sequential reads across cached chunks still promote.
     */
    observeHit(url, offset, length, chunkSize) {
      if (typeof url !== 'string' || length <= 0 || isVideoStreamUrl(url)) {
        return;
      }
      const gap = Math.max(this._contiguousGapBytes, chunkSize || 0);
      this._updatePattern(url, offset, length, gap);
    }

    /**
     * Classify a cache-miss read as `'slab'` (multi-MiB + prefetch) or `'chunk'` (small aligned).
     */
    classifyRead(url, offset, length, slabSize, chunkSize) {
      if (isVideoStreamUrl(url)) {
        this._stats.videoFastPathReads += 1;
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      const gap = Math.max(this._contiguousGapBytes, chunkSize || 0);
      const st = this._updatePattern(url, offset, length, gap);
      const largeThreshold = Math.min(
        slabSize > 0 ? slabSize : this._largeReadSlabBytes,
        this._largeReadSlabBytes,
      );
      if (length >= largeThreshold) {
        if (st.tier === 0) {
          st.tier = 1;
          this._stats.largeReadPromotions += 1;
        }
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      if (st.tier === 1) {
        this._stats.slabRoutedReads += 1;
        return 'slab';
      }
      this._stats.chunkRoutedReads += 1;
      return 'chunk';
    }

    clear() {
      this._urls.clear();
    }

    getStats() {
      return {
        trackedUrls: this._urls.size,
        chunkRoutedReads: this._stats.chunkRoutedReads,
        slabRoutedReads: this._stats.slabRoutedReads,
        sequentialPromotions: this._stats.sequentialPromotions,
        randomDemotions: this._stats.randomDemotions,
        videoFastPathReads: this._stats.videoFastPathReads,
        largeReadPromotions: this._stats.largeReadPromotions,
        chunkOpenProbes: this._stats.chunkOpenProbes,
      };
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_PROMOTE_SEQUENTIAL_READS,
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
