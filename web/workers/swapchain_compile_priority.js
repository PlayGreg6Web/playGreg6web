// Track W2: Swapchain & small-shader compile priority policy for AsyncPipelineCache.
//
// Gives swapchain-targeting render passes (UI/HUD/present blits) and small (<32 KiB)
// render/compute shaders strict priority over large/ubershader DEMAND compiles while
// preserving FIFO tie-breaking within each WGSL size bucket and full backward compatibility
// when wgslBytes is absent.
//
// Dual classic Web Worker (`importScripts` -> `globalThis.PlayGta6SwapchainCompilePriority`)
// and Node CommonJS (`module.exports`). Pure, zero-alloc hot path.

(function (globalScope) {
  'use strict';

  const SWAPCHAIN_DEMAND = 140;
  const SMALL_RENDER_DEMAND = 120;
  const SMALL_COMPUTE_DEMAND = 110;
  const DEMAND = 100;
  const SMALL_WGSL_BYTES_THRESHOLD = 32768;

  const BUCKET_0_MAX_BYTES = 16384;
  const BUCKET_1_MAX_BYTES = 49152;
  const BUCKET_2_MAX_BYTES = 131072;

  function isStandardSwapchainFormat(fmt) {
    return (
      fmt === 'bgra8unorm' ||
      fmt === 'bgra8unorm-srgb' ||
      fmt === 'rgba8unorm' ||
      fmt === 'rgba8unorm-srgb' ||
      fmt === 'rgba16float' ||
      fmt === 'rgb10a2unorm'
    );
  }

  /**
   * Pure, zero-alloc classifier for swapchain-targeting single-RT depthless render passes.
   * @param {readonly string[] | null | undefined} colorFormats
   * @param {boolean} hasDepth
   * @param {readonly string[] | Set<string> | string | null | undefined} [swapchainFormats]
   * @returns {boolean}
   */
  function isSwapchainTargetRenderMeta(colorFormats, hasDepth, swapchainFormats) {
    if (!colorFormats || typeof colorFormats.length !== 'number' || colorFormats.length !== 1 || hasDepth) {
      return false;
    }
    const fmt = colorFormats[0];
    if (typeof fmt !== 'string' || fmt.length === 0) {
      return false;
    }
    if (swapchainFormats !== undefined && swapchainFormats !== null) {
      if (typeof swapchainFormats === 'string') {
        if (swapchainFormats.length > 0) return fmt === swapchainFormats;
      } else if (swapchainFormats instanceof Set) {
        if (swapchainFormats.size > 0) return swapchainFormats.has(fmt);
      } else if (Array.isArray(swapchainFormats)) {
        const len = swapchainFormats.length;
        if (len > 0) {
          for (let i = 0; i < len; i += 1) {
            if (swapchainFormats[i] === fmt) return true;
          }
          return false;
        }
      }
    }
    return isStandardSwapchainFormat(fmt);
  }

  /**
   * Coarse WGSL byte-size bucket for shortest-job-first tie-breaking within equal priority.
   * Returns 0 for (0, 16 KiB], 1 for (16 KiB, 48 KiB], 2 for (48 KiB, 128 KiB], 3 otherwise.
   * @param {number | null | undefined} wgslBytes
   * @returns {0 | 1 | 2 | 3}
   */
  function wgslSizeBucket(wgslBytes) {
    if (typeof wgslBytes !== 'number' || !Number.isFinite(wgslBytes) || wgslBytes <= 0) {
      return 3;
    }
    if (wgslBytes <= BUCKET_0_MAX_BYTES) return 0;
    if (wgslBytes <= BUCKET_1_MAX_BYTES) return 1;
    if (wgslBytes <= BUCKET_2_MAX_BYTES) return 2;
    return 3;
  }

  /**
   * Compute the effective DEMAND priority score for a drawn pipeline job.
   * Ordering: SWAPCHAIN_DEMAND (140) > SMALL_RENDER_DEMAND (120) > SMALL_COMPUTE_DEMAND (110) > DEMAND (100).
   * Preserves any higher existing `job.priority` or `opts.minPriority`.
   * @param {{ kind?: string, wgslBytes?: number | null, isSwapchainTarget?: boolean, priority?: number | null } | null | undefined} job
   * @param {{ swapchainTarget?: boolean, isSwapchainPass?: boolean, minPriority?: number | null, kind?: string, wgslBytes?: number | null } | null | undefined} [opts]
   * @returns {number}
   */
  function resolveDemandPriority(job, opts) {
    let floor = DEMAND;
    if (opts && typeof opts.minPriority === 'number' && Number.isFinite(opts.minPriority) && opts.minPriority > floor) {
      floor = opts.minPriority;
    }
    if (job && typeof job.priority === 'number' && Number.isFinite(job.priority) && job.priority > floor) {
      floor = job.priority;
    }
    const isSwapchain = Boolean(
      (opts && (opts.swapchainTarget || opts.isSwapchainPass)) ||
      (job && job.isSwapchainTarget)
    );
    if (isSwapchain) {
      return floor > SWAPCHAIN_DEMAND ? floor : SWAPCHAIN_DEMAND;
    }
    const bytes = job && typeof job.wgslBytes === 'number' && Number.isFinite(job.wgslBytes) && job.wgslBytes > 0
      ? job.wgslBytes
      : (opts && typeof opts.wgslBytes === 'number' && Number.isFinite(opts.wgslBytes) && opts.wgslBytes > 0 ? opts.wgslBytes : 0);
    if (bytes > 0 && bytes <= SMALL_WGSL_BYTES_THRESHOLD) {
      const kind = (job && job.kind) || (opts && opts.kind) || 'render';
      const smallPriority = kind === 'compute' ? SMALL_COMPUTE_DEMAND : SMALL_RENDER_DEMAND;
      return floor > smallPriority ? floor : smallPriority;
    }
    return floor;
  }

  /**
   * Binary-heap priority comparator for AsyncPipelineCache jobs.
   * Primary: higher numeric priority wins.
   * Secondary (only when both jobs are >= DEMAND and have matching mega-shader status):
   *   1) swapchain-target jobs beat non-swapchain jobs,
   *   2) smaller wgslSizeBucket beats larger wgslSizeBucket when both have known positive wgslBytes.
   * Tertiary: lower seq wins (strict FIFO within equal priority & bucket).
   * @param {object} a
   * @param {object} b
   * @returns {boolean}
   */
  function jobHasHigherPriority(a, b) {
    if (a.priority !== b.priority) {
      return a.priority > b.priority;
    }
    if (a.priority >= DEMAND && b.priority >= DEMAND) {
      const aMega = Boolean(a.isMega || a.isMegaShader);
      const bMega = Boolean(b.isMega || b.isMegaShader);
      if (aMega === bMega) {
        const aSwap = Boolean(a.isSwapchainTarget);
        const bSwap = Boolean(b.isSwapchainTarget);
        if (aSwap !== bSwap) {
          return aSwap;
        }
        if (a.wgslBytes > 0 && b.wgslBytes > 0) {
          const aBucket = wgslSizeBucket(a.wgslBytes);
          const bBucket = wgslSizeBucket(b.wgslBytes);
          if (aBucket !== bBucket) {
            return aBucket < bBucket;
          }
        }
      }
    }
    return a.seq < b.seq;
  }

  const exportedApi = Object.freeze({
    SWAPCHAIN_DEMAND,
    SMALL_RENDER_DEMAND,
    SMALL_COMPUTE_DEMAND,
    DEMAND,
    SMALL_WGSL_BYTES_THRESHOLD,
    isSwapchainTargetRenderMeta,
    wgslSizeBucket,
    resolveDemandPriority,
    jobHasHigherPriority,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6SwapchainCompilePriority = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6SwapchainCompilePriority = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
