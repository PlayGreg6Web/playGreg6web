// Rolling frame telemetry ring and HUD performance profiler for playgta6web.
// Zero external dependencies; clean ES module compatible with <script type="module">
// and Node.js ESM imports. Designed for zero heap allocations on hot record*() paths.

export const DEFAULT_WINDOW_SIZE = 120;
export const DEFAULT_JANK_THRESHOLD_MS = 33.34;
export const DEFAULT_TARGET_FPS = 30;
export const DEFAULT_FRAME_BUDGET_MS = 33.333;
export const DEFAULT_HUD_INTERVAL_MS = 250;
export const BYTES_PER_MB = 1024 * 1024;
export const PERF_PHASES = Object.freeze({
  BOOT: 'boot',
  LOADING_ASSETS: 'loading_assets',
  GAMEPLAY: 'gameplay',
  MENU: 'menu',
});
export const FRAME_BOTTLENECKS = Object.freeze({
  WITHIN_BUDGET: 'within_budget',
  IO_BOUND: 'io_bound',
  SHADER_COMPILE_BOUND: 'shader_compile_bound',
  GPU_BOUND: 'gpu_bound',
  CPU_BOUND: 'cpu_bound',
});

const PERF_PHASE_VALUES = Object.freeze(Object.values(PERF_PHASES));
const PERF_PHASE_SET = new Set(PERF_PHASE_VALUES);

function sanitizePhase(phase, fallback = PERF_PHASES.BOOT) {
  if (typeof phase !== 'string') {
    return fallback;
  }
  if (PERF_PHASE_SET.has(phase)) {
    return phase;
  }
  const normalized = phase.trim().toLowerCase().replace(/[\s-]+/g, '_');
  return PERF_PHASE_SET.has(normalized) ? normalized : fallback;
}

function defaultNow() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function defaultSetInterval(fn, ms) {
  if (typeof globalThis !== 'undefined' && typeof globalThis.setInterval === 'function') {
    return globalThis.setInterval(fn, ms);
  }
  throw new Error('setInterval is unavailable in this environment');
}

function defaultClearInterval(id) {
  if (typeof globalThis !== 'undefined' && typeof globalThis.clearInterval === 'function') {
    globalThis.clearInterval(id);
  }
}

function sanitizeNonNegativeNumber(value, fallback = 0) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return fallback;
  }
  return value;
}

function classifyFrameBottleneckComponents(
  frameMs,
  ioWaitMs,
  shaderCompileMs,
  gpuMs,
  cpuMs,
  budgetMs
) {
  if (frameMs <= budgetMs) {
    return FRAME_BOTTLENECKS.WITHIN_BUDGET;
  }

  // Deterministic tie-breaking priority:
  // io_bound > shader_compile_bound > gpu_bound > cpu_bound.
  // Over-budget frames with no positive stage breakdown fall back to cpu_bound.
  let winner = FRAME_BOTTLENECKS.CPU_BOUND;
  let bestMs = cpuMs;

  if (gpuMs > 0 && gpuMs >= bestMs) {
    winner = FRAME_BOTTLENECKS.GPU_BOUND;
    bestMs = gpuMs;
  }
  if (shaderCompileMs > 0 && shaderCompileMs >= bestMs) {
    winner = FRAME_BOTTLENECKS.SHADER_COMPILE_BOUND;
    bestMs = shaderCompileMs;
  }
  if (ioWaitMs > 0 && ioWaitMs >= bestMs) {
    winner = FRAME_BOTTLENECKS.IO_BOUND;
    bestMs = ioWaitMs;
  }

  return winner;
}

/**
 * Deterministically classifies why a frame exceeded the target frame budget (default 33.333 ms / 30 FPS).
 * Sanitizes NaN, Infinity, negative, or missing fields safely to 0.
 *
 * @param {object} [sample]
 * @param {number} [sample.frameMs] Total wall-clock frame duration in milliseconds.
 * @param {number} [sample.ioWaitMs] Time spent waiting on HTTP Range / OPFS / VFS I/O in ms.
 * @param {number} [sample.shaderCompileMs] Time spent compiling WGSL shaders or WebGPU pipelines in ms.
 * @param {number} [sample.gpuMs] GPU execution / submission time in ms.
 * @param {number} [sample.cpuMs] CPU / Wasm simulation & command encoding time in ms.
 * @param {number} [budgetMs=33.333] Target frame budget in milliseconds (defaults to 33.333 ms for 30 FPS).
 * @returns {'within_budget'|'io_bound'|'shader_compile_bound'|'gpu_bound'|'cpu_bound'}
 */
export function classifyFrameBottleneck(sample, budgetMs = DEFAULT_FRAME_BUDGET_MS) {
  const effectiveBudgetMs =
    typeof budgetMs === 'number' && Number.isFinite(budgetMs) && budgetMs > 0
      ? budgetMs
      : DEFAULT_FRAME_BUDGET_MS;

  if (!sample || typeof sample !== 'object') {
    return FRAME_BOTTLENECKS.WITHIN_BUDGET;
  }

  const ioWaitMs = sanitizeNonNegativeNumber(sample.ioWaitMs, 0);
  const shaderCompileMs = sanitizeNonNegativeNumber(sample.shaderCompileMs, 0);
  const gpuMs = sanitizeNonNegativeNumber(sample.gpuMs, 0);
  const cpuMs = sanitizeNonNegativeNumber(sample.cpuMs, 0);
  const frameMs =
    sample.frameMs !== undefined
      ? sanitizeNonNegativeNumber(sample.frameMs, 0)
      : ioWaitMs + shaderCompileMs + gpuMs + cpuMs;

  return classifyFrameBottleneckComponents(
    frameMs,
    ioWaitMs,
    shaderCompileMs,
    gpuMs,
    cpuMs,
    effectiveBudgetMs
  );
}

function percentileFromSorted(sorted, count, fraction) {
  if (count <= 0) {
    return 0;
  }
  const idx = Math.min(count - 1, Math.max(0, Math.ceil(fraction * count) - 1));
  return sanitizeNonNegativeNumber(sorted[idx], 0);
}

/**
 * Rolling performance monitor aggregating:
 * - Frame pacing (FPS, 1% low FPS, avg/min/p50/p95/p99/max frame time, jank frames) via fixed-capacity Float64Array ring
 * - GPU worker batch throughput (packets/sec, draw calls/frame, cumulative packet/draw/compute/byte totals)
 * - HTTP Range / OPFS I/O streaming throughput (MB/s, cache hit ratio, memory & OPFS hit counts)
 * - AudioWorklet ring telemetry (buffered frames, underruns, underrun frames, active voices)
 * - Optional periodic push to `window.playgta6Hud.updateMetrics(...)`
 */
export class PerfMonitor {
  /**
   * @param {object} [options]
   * @param {number} [options.windowSize=120] Fixed ring capacity for rolling frame statistics.
   * @param {number} [options.jankThresholdMs=33.34] Frame delta threshold above which a frame counts as jank.
   * @param {number} [options.targetFps=30] Target frame rate for budget compliance tracking.
   * @param {number} [options.budgetMs=33.333] Target per-frame budget in milliseconds.
   * @param {number} [options.gpuWindowSize] Fixed ring capacity for GPU batch rate aggregation (defaults to windowSize).
   * @param {number} [options.ioWindowSize] Fixed ring capacity for I/O throughput aggregation (defaults to windowSize).
   * @param {string} [options.initialPhase='boot'] Initial telemetry phase (`PERF_PHASES`).
   * @param {() => number} [options.now] Monotonic clock returning milliseconds.
   * @param {(fn: () => void, ms: number) => any} [options.setInterval] Injectable interval scheduler.
   * @param {(id: any) => void} [options.clearInterval] Injectable interval canceller.
   */
  constructor(options = {}) {
    if (options !== undefined && (options === null || typeof options !== 'object')) {
      throw new TypeError('PerfMonitor options must be an object');
    }

    const {
      windowSize = DEFAULT_WINDOW_SIZE,
      jankThresholdMs = DEFAULT_JANK_THRESHOLD_MS,
      targetFps,
      budgetMs,
      gpuWindowSize = windowSize,
      ioWindowSize = windowSize,
      initialPhase = PERF_PHASES.BOOT,
      now = defaultNow,
      setInterval: setIntervalImpl = defaultSetInterval,
      clearInterval: clearIntervalImpl = defaultClearInterval,
    } = options;

    if (!Number.isInteger(windowSize) || windowSize < 1) {
      throw new RangeError(`windowSize must be a positive integer, got ${windowSize}`);
    }
    if (typeof jankThresholdMs !== 'number' || !Number.isFinite(jankThresholdMs) || jankThresholdMs <= 0) {
      throw new RangeError(`jankThresholdMs must be a positive finite number, got ${jankThresholdMs}`);
    }
    let resolvedTargetFps = DEFAULT_TARGET_FPS;
    let resolvedBudgetMs = DEFAULT_FRAME_BUDGET_MS;
    if (targetFps !== undefined) {
      if (typeof targetFps !== 'number' || !Number.isFinite(targetFps) || targetFps <= 0) {
        throw new RangeError(`targetFps must be a positive finite number, got ${targetFps}`);
      }
      resolvedTargetFps = targetFps;
      resolvedBudgetMs = Math.round((1000 / resolvedTargetFps) * 1000) / 1000;
    }
    if (budgetMs !== undefined) {
      if (typeof budgetMs !== 'number' || !Number.isFinite(budgetMs) || budgetMs <= 0) {
        throw new RangeError(`budgetMs must be a positive finite number, got ${budgetMs}`);
      }
      resolvedBudgetMs = budgetMs;
      if (targetFps === undefined) {
        resolvedTargetFps =
          resolvedBudgetMs === DEFAULT_FRAME_BUDGET_MS
            ? DEFAULT_TARGET_FPS
            : 1000 / resolvedBudgetMs;
      }
    }
    if (!Number.isInteger(gpuWindowSize) || gpuWindowSize < 1) {
      throw new RangeError(`gpuWindowSize must be a positive integer, got ${gpuWindowSize}`);
    }
    if (!Number.isInteger(ioWindowSize) || ioWindowSize < 1) {
      throw new RangeError(`ioWindowSize must be a positive integer, got ${ioWindowSize}`);
    }
    if (typeof now !== 'function') {
      throw new TypeError('now must be a function returning milliseconds');
    }
    if (typeof setIntervalImpl !== 'function') {
      throw new TypeError('setInterval must be a function');
    }
    if (typeof clearIntervalImpl !== 'function') {
      throw new TypeError('clearInterval must be a function');
    }

    this._windowSize = windowSize;
    this._jankThresholdMs = jankThresholdMs;
    this._targetFps = resolvedTargetFps;
    this._budgetMs = resolvedBudgetMs;
    this._gpuWindowSize = gpuWindowSize;
    this._ioWindowSize = ioWindowSize;
    this._initialPhase = sanitizePhase(initialPhase, PERF_PHASES.BOOT);
    this._now = now;
    this._setInterval = setIntervalImpl;
    this._clearInterval = clearIntervalImpl;

    // Frame timing ring buffers (pre-allocated, zero allocations on hot path).
    this._frameDeltas = new Float64Array(windowSize);
    this._scratchSorted = new Float64Array(windowSize);
    this._frameDrawCalls = new Float64Array(windowSize);

    // Pre-allocated bottleneck counter map (mutated in place on hot path).
    this._bottleneckCounts = {
      within_budget: 0,
      io_bound: 0,
      shader_compile_bound: 0,
      gpu_bound: 0,
      cpu_bound: 0,
    };

    // Per-phase frame timing ring buffers (pre-allocated, zero allocations on hot path).
    this._phaseBuckets = Object.create(null);
    for (let i = 0; i < PERF_PHASE_VALUES.length; i += 1) {
      const phase = PERF_PHASE_VALUES[i];
      this._phaseBuckets[phase] = {
        deltas: new Float64Array(windowSize),
        writeIdx: 0,
        sampleCount: 0,
        frameCount: 0,
        version: 0,
        cachedStats: {
          frameCount: 0,
          avgFps: 0,
          onePercentLowFps: 0,
          avgFrameMs: 0,
          p95FrameMs: 0,
          p99FrameMs: 0,
          maxFrameMs: 0,
        },
        cachedStatsVersion: -1,
      };
    }
    this._cachedPhaseKey = null;
    this._currentPhaseBucket = null;

    // Fine-grained version caches: avoid re-sorting `_scratchSorted` on GPU/IO/audio
    // mutations, avoid re-summing GPU/IO rings on frame-only mutations, and reuse the
    // internal snapshot tree in-place instead of allocating temporary objects on recompute.
    this._snapshotVersion = 0;
    this._frameVersion = 0;
    this._gpuVersion = 0;
    this._ioVersion = 0;
    this._cachedFrameStatsVersion = -1;
    this._cachedAvgFrameTimeMs = 0;
    this._cachedMinFrameTimeMs = 0;
    this._cachedP50FrameTimeMs = 0;
    this._cachedP95FrameTimeMs = 0;
    this._cachedP99FrameTimeMs = 0;
    this._cachedMaxFrameTimeMs = 0;
    this._cachedWindowJankFrames = 0;
    this._cachedFps = 0;
    this._cachedOnePercentLowFps = 0;
    this._cachedGpuSumVersion = -1;
    this._cachedGpuPacketsSum = 0;
    this._cachedGpuDurationSumMs = 0;
    this._cachedIoSumVersion = -1;
    this._cachedIoBytesSum = 0;
    this._cachedIoDurationSumMs = 0;
    this._cachedSnapshotVersion = -1;
    this._cachedSnapshotHasPhases = false;
    this._cachedSnapshot = {
      windowSize: this._windowSize,
      jankThresholdMs: this._jankThresholdMs,
      targetFps: this._targetFps,
      budgetMs: this._budgetMs,
      framesWithin30FpsBudget: 0,
      framesOver30FpsBudget: 0,
      fps30ComplianceRate: 0,
      dominantBottleneck: FRAME_BOTTLENECKS.WITHIN_BUDGET,
      bottleneckCounts: {
        within_budget: 0,
        io_bound: 0,
        shader_compile_bound: 0,
        gpu_bound: 0,
        cpu_bound: 0,
      },
      currentPhase: this._initialPhase,
      phases: {
        boot: this._phaseBuckets.boot.cachedStats,
        loading_assets: this._phaseBuckets.loading_assets.cachedStats,
        gameplay: this._phaseBuckets.gameplay.cachedStats,
        menu: this._phaseBuckets.menu.cachedStats,
      },
      budget: {
        targetFps: this._targetFps,
        budgetMs: this._budgetMs,
        framesWithin30FpsBudget: 0,
        framesOver30FpsBudget: 0,
        fps30ComplianceRate: 0,
        dominantBottleneck: FRAME_BOTTLENECKS.WITHIN_BUDGET,
        lastBottleneck: FRAME_BOTTLENECKS.WITHIN_BUDGET,
        bottleneckCounts: {
          within_budget: 0,
          io_bound: 0,
          shader_compile_bound: 0,
          gpu_bound: 0,
          cpu_bound: 0,
        },
      },
      frames: {
        fps: 0,
        onePercentLowFps: 0,
        fps1PctLow: 0,
        avgFrameTimeMs: 0,
        minFrameTimeMs: 0,
        p50FrameTimeMs: 0,
        p95FrameTimeMs: 0,
        p99FrameTimeMs: 0,
        p50FrameMs: 0,
        p95FrameMs: 0,
        p99FrameMs: 0,
        p50Ms: 0,
        p95Ms: 0,
        p99Ms: 0,
        maxFrameTimeMs: 0,
        totalFrames: 0,
        jankFrames: 0,
        jankFrameCount: 0,
        windowJankFrames: 0,
        sampleCount: 0,
        targetFps: this._targetFps,
        budgetMs: this._budgetMs,
        framesWithin30FpsBudget: 0,
        framesOver30FpsBudget: 0,
        fps30ComplianceRate: 0,
        dominantBottleneck: FRAME_BOTTLENECKS.WITHIN_BUDGET,
        bottleneckCounts: {
          within_budget: 0,
          io_bound: 0,
          shader_compile_bound: 0,
          gpu_bound: 0,
          cpu_bound: 0,
        },
      },
      gpu: {
        gpuPacketsPerSec: 0,
        drawCallsPerFrame: 0,
        totalGpuPackets: 0,
        totalDrawCalls: 0,
        totalComputeDispatches: 0,
        totalGpuBytes: 0,
        totalBatches: 0,
      },
      io: {
        cacheHitRate: 0,
        ioThroughputMBps: 0,
        totalBytesRead: 0,
        cacheHits: 0,
        opfsCacheHits: 0,
        cacheMisses: 0,
        totalReads: 0,
      },
      audio: {
        bufferedFrames: 0,
        underruns: 0,
        underrunFrames: 0,
        activeVoices: 0,
      },
    };

    // GPU batch rate ring buffers (pre-allocated).
    this._gpuPacketsRing = new Float64Array(gpuWindowSize);
    this._gpuDurationsRing = new Float64Array(gpuWindowSize);

    // I/O read throughput ring buffers (pre-allocated).
    this._ioBytesRing = new Float64Array(ioWindowSize);
    this._ioDurationsRing = new Float64Array(ioWindowSize);

    // HUD attachment state (preserved across reset()).
    this._hud = null;
    this._hudTimerId = null;

    this.reset();
  }

  get windowSize() {
    return this._windowSize;
  }

  get jankThresholdMs() {
    return this._jankThresholdMs;
  }

  get targetFps() {
    return this._targetFps;
  }

  get budgetMs() {
    return this._budgetMs;
  }

  get isHudAttached() {
    return this._hudTimerId !== null;
  }

  get currentPhase() {
    return this._currentPhase;
  }

  getTotalFrames() {
    return this._totalFrames;
  }

  /**
   * Sets the active telemetry phase for phase-segmented frame-time histograms.
   * Invalid or unrecognized values are safely sanitized to `'boot'`.
   *
   * @param {string} [phase] One of `PERF_PHASES` (`'boot'`, `'loading_assets'`, `'gameplay'`, `'menu'`).
   * @returns {string} The sanitized active phase.
   */
  setPhase(phase) {
    const sanitized = sanitizePhase(phase, PERF_PHASES.BOOT);
    if (sanitized !== this._currentPhase) {
      this._currentPhase = sanitized;
      this._cachedPhaseKey = sanitized;
      this._currentPhaseBucket = this._phaseBuckets[sanitized] || null;
      this._snapshotVersion += 1;
    }
    return sanitized;
  }

  /**
   * Resets all frame, phase, GPU, I/O, and audio telemetry counters and rolling rings.
   * Keeps any attached HUD timer active so subsequent ticks push fresh values.
   */
  reset() {
    const rawNowMs = this._now();
    const nowMs = typeof rawNowMs === 'number' && Number.isFinite(rawNowMs) ? rawNowMs : 0;

    this._frameDeltas.fill(0);
    this._scratchSorted.fill(0);
    this._frameDrawCalls.fill(0);
    this._frameWriteIdx = 0;
    this._frameCount = 0;
    this._frameDrawWriteIdx = 0;
    this._frameDrawCount = 0;
    this._frameDrawSum = 0;
    this._pendingFrameDrawCalls = 0;
    this._totalFrames = 0;
    this._jankFrames = 0;
    this._lastFrameTimestamp = null;

    this._framesWithin30FpsBudget = 0;
    this._framesOver30FpsBudget = 0;
    this._bottleneckCounts.within_budget = 0;
    this._bottleneckCounts.io_bound = 0;
    this._bottleneckCounts.shader_compile_bound = 0;
    this._bottleneckCounts.gpu_bound = 0;
    this._bottleneckCounts.cpu_bound = 0;
    this._lastBottleneck = FRAME_BOTTLENECKS.WITHIN_BUDGET;

    this._currentPhase = this._initialPhase;
    this._cachedPhaseKey = this._initialPhase;
    this._currentPhaseBucket = this._phaseBuckets[this._initialPhase] || null;
    for (let i = 0; i < PERF_PHASE_VALUES.length; i += 1) {
      const bucket = this._phaseBuckets[PERF_PHASE_VALUES[i]];
      bucket.deltas.fill(0);
      bucket.writeIdx = 0;
      bucket.sampleCount = 0;
      bucket.frameCount = 0;
      bucket.version += 1;
      bucket.cachedStatsVersion = -1;
      const stats = bucket.cachedStats;
      if (stats) {
        stats.frameCount = 0;
        stats.avgFps = 0;
        stats.onePercentLowFps = 0;
        stats.avgFrameMs = 0;
        stats.p95FrameMs = 0;
        stats.p99FrameMs = 0;
        stats.maxFrameMs = 0;
      }
    }

    this._gpuPacketsRing.fill(0);
    this._gpuDurationsRing.fill(0);
    this._gpuWriteIdx = 0;
    this._gpuCount = 0;
    this._gpuEpochMs = nowMs;
    this._gpuLastTimestamp = null;
    this._totalGpuBatches = 0;
    this._totalGpuPackets = 0;
    this._totalDrawCalls = 0;
    this._totalComputeDispatches = 0;
    this._totalGpuBytes = 0;

    this._ioBytesRing.fill(0);
    this._ioDurationsRing.fill(0);
    this._ioWriteIdx = 0;
    this._ioCount = 0;
    this._ioEpochMs = nowMs;
    this._ioLastTimestamp = null;
    this._totalBytesRead = 0;
    this._cacheHits = 0;
    this._opfsCacheHits = 0;
    this._cacheMisses = 0;

    this._audioBufferedFrames = 0;
    this._audioUnderruns = 0;
    this._audioUnderrunFrames = 0;
    this._audioActiveVoices = 0;

    this._frameVersion += 1;
    this._gpuVersion += 1;
    this._ioVersion += 1;
    this._snapshotVersion += 1;
    this._cachedFrameStatsVersion = -1;
    this._cachedGpuSumVersion = -1;
    this._cachedIoSumVersion = -1;
    this._cachedSnapshotVersion = -1;
    this._cachedSnapshotHasPhases = false;
  }

  /**
   * Internal zero-allocation helper to commit a frame delta to global, active-phase,
   * and 30 FPS budget / bottleneck counters.
   * @param {number} dtMs
   * @param {object|null} [breakdown]
   * @returns {'within_budget'|'io_bound'|'shader_compile_bound'|'gpu_bound'|'cpu_bound'}
   */
  _pushFrameDelta(dtMs, breakdown = null) {
    const safeDtMs = sanitizeNonNegativeNumber(dtMs, 0);
    this._frameDeltas[this._frameWriteIdx] = safeDtMs;
    this._frameWriteIdx += 1;
    if (this._frameWriteIdx === this._windowSize) {
      this._frameWriteIdx = 0;
    }
    if (this._frameCount < this._windowSize) {
      this._frameCount += 1;
    }
    if (safeDtMs > this._jankThresholdMs) {
      this._jankFrames += 1;
    }

    const ioWaitMs =
      breakdown && typeof breakdown === 'object'
        ? sanitizeNonNegativeNumber(breakdown.ioWaitMs, 0)
        : 0;
    const shaderCompileMs =
      breakdown && typeof breakdown === 'object'
        ? sanitizeNonNegativeNumber(breakdown.shaderCompileMs, 0)
        : 0;
    const gpuMs =
      breakdown && typeof breakdown === 'object'
        ? sanitizeNonNegativeNumber(breakdown.gpuMs, 0)
        : 0;
    const cpuMs =
      breakdown && typeof breakdown === 'object'
        ? sanitizeNonNegativeNumber(breakdown.cpuMs, 0)
        : 0;

    const bottleneck = classifyFrameBottleneckComponents(
      safeDtMs,
      ioWaitMs,
      shaderCompileMs,
      gpuMs,
      cpuMs,
      this._budgetMs
    );

    if (bottleneck === FRAME_BOTTLENECKS.WITHIN_BUDGET) {
      this._framesWithin30FpsBudget += 1;
    } else {
      this._framesOver30FpsBudget += 1;
    }
    this._bottleneckCounts[bottleneck] += 1;
    this._lastBottleneck = bottleneck;

    const bucket =
      this._currentPhase === this._cachedPhaseKey
        ? this._currentPhaseBucket
        : this._phaseBuckets[sanitizePhase(this._currentPhase, PERF_PHASES.BOOT)];
    if (bucket) {
      bucket.deltas[bucket.writeIdx] = safeDtMs;
      bucket.writeIdx += 1;
      if (bucket.writeIdx === this._windowSize) {
        bucket.writeIdx = 0;
      }
      if (bucket.sampleCount < this._windowSize) {
        bucket.sampleCount += 1;
      }
      bucket.frameCount += 1;
      bucket.version += 1;
    }

    this._frameVersion += 1;
    this._snapshotVersion += 1;
    return bottleneck;
  }

  /**
   * Internal zero-allocation helper to flush per-frame draw calls into the rolling window.
   */
  _commitFrameDrawCalls() {
    const idx = this._frameDrawWriteIdx;
    if (this._frameDrawCount === this._windowSize) {
      this._frameDrawSum -= this._frameDrawCalls[idx];
    } else {
      this._frameDrawCount += 1;
    }
    const drawCalls = this._pendingFrameDrawCalls;
    this._frameDrawCalls[idx] = drawCalls;
    this._frameDrawSum += drawCalls;
    this._pendingFrameDrawCalls = 0;

    this._frameDrawWriteIdx = idx + 1;
    if (this._frameDrawWriteIdx === this._windowSize) {
      this._frameDrawWriteIdx = 0;
    }
  }

  /**
   * Records a frame presentation timestamp in milliseconds.
   * The first call establishes the baseline timestamp; subsequent calls record deltas
   * into the fixed-capacity Float64Array ring without heap allocations.
   *
   * @param {number} [timestampMs] Optional explicit timestamp (defaults to `now()`).
   * @param {object} [breakdown] Optional stage breakdown `{ ioWaitMs, shaderCompileMs, gpuMs, cpuMs }` for bottleneck classification.
   * @returns {number|null} Recorded frame delta in ms, or null on the initial baseline frame.
   */
  recordFrame(timestampMs, breakdown = null) {
    const ts =
      typeof timestampMs === 'number' && Number.isFinite(timestampMs)
        ? timestampMs
        : this._now();

    this._totalFrames += 1;
    this._commitFrameDrawCalls();

    let deltaMs = null;
    if (this._lastFrameTimestamp !== null) {
      const rawDelta = ts - this._lastFrameTimestamp;
      deltaMs = Number.isFinite(rawDelta) && rawDelta > 0 ? rawDelta : 0;
      this._pushFrameDelta(deltaMs, breakdown);
    } else {
      this._snapshotVersion += 1;
    }

    if (Number.isFinite(ts)) {
      this._lastFrameTimestamp = ts;
    }
    return deltaMs;
  }

  /**
   * Records an explicit frame delta duration in milliseconds directly into the ring buffer.
   * Zero heap allocations on the hot path.
   *
   * @param {number} dtMs Non-negative finite frame duration in milliseconds.
   * @param {object} [breakdown] Optional stage breakdown `{ ioWaitMs, shaderCompileMs, gpuMs, cpuMs }` for bottleneck classification.
   * @returns {number} Recorded frame delta in ms.
   */
  recordFrameTimeMs(dtMs, breakdown = null) {
    if (typeof dtMs !== 'number' || !Number.isFinite(dtMs) || dtMs < 0) {
      throw new RangeError(`dtMs must be a non-negative finite number, got ${dtMs}`);
    }

    this._totalFrames += 1;
    this._commitFrameDrawCalls();
    this._pushFrameDelta(dtMs, breakdown);

    if (this._lastFrameTimestamp !== null) {
      this._lastFrameTimestamp += dtMs;
    }
    return dtMs;
  }

  /**
   * Records a frame along with per-stage timing breakdown (`ioWaitMs`, `shaderCompileMs`,
   * `gpuMs`, `cpuMs`) for 30 FPS budget compliance tracking and automatic bottleneck classification.
   * Zero heap allocations on the hot path; NaN/negative values are safely sanitized to 0.
   *
   * @param {object} sample
   * @param {number} [sample.frameMs] Total frame duration in ms.
   * @param {number} [sample.timestampMs] Optional monotonic frame timestamp when `frameMs` is omitted.
   * @param {number} [sample.ioWaitMs] Time spent waiting on I/O in ms.
   * @param {number} [sample.shaderCompileMs] Time spent compiling shaders/pipelines in ms.
   * @param {number} [sample.gpuMs] GPU time in ms.
   * @param {number} [sample.cpuMs] CPU/Wasm time in ms.
   * @returns {'within_budget'|'io_bound'|'shader_compile_bound'|'gpu_bound'|'cpu_bound'|null}
   */
  recordDetailedFrame(sample) {
    if (!sample || typeof sample !== 'object') {
      return null;
    }

    if (
      sample.frameMs === undefined &&
      typeof sample.timestampMs === 'number' &&
      Number.isFinite(sample.timestampMs)
    ) {
      const deltaMs = this.recordFrame(sample.timestampMs, sample);
      return deltaMs === null ? null : this._lastBottleneck;
    }

    const ioWaitMs = sanitizeNonNegativeNumber(sample.ioWaitMs, 0);
    const shaderCompileMs = sanitizeNonNegativeNumber(sample.shaderCompileMs, 0);
    const gpuMs = sanitizeNonNegativeNumber(sample.gpuMs, 0);
    const cpuMs = sanitizeNonNegativeNumber(sample.cpuMs, 0);
    const frameMs =
      sample.frameMs !== undefined
        ? sanitizeNonNegativeNumber(sample.frameMs, 0)
        : ioWaitMs + shaderCompileMs + gpuMs + cpuMs;

    this._totalFrames += 1;
    this._commitFrameDrawCalls();
    const bottleneck = this._pushFrameDelta(frameMs, sample);

    if (this._lastFrameTimestamp !== null) {
      this._lastFrameTimestamp += frameMs;
    }
    return bottleneck;
  }

  /**
   * Records a GPU worker command batch. Zero heap allocations on the hot path.
   *
   * @param {object} [batch]
   * @param {number} [batch.packets=0]
   * @param {number} [batch.drawCalls=0]
   * @param {number} [batch.computeDispatches=0]
   * @param {number} [batch.bytes=0]
   * @param {number} [batch.durationMs] Optional explicit batch time span in ms.
   * @param {number} [batch.timestampMs] Optional explicit timestamp in ms.
   */
  recordGpuBatch(batch) {
    if (!batch || typeof batch !== 'object') {
      return;
    }

    const packets = sanitizeNonNegativeNumber(batch.packets, 0);
    const drawCalls = sanitizeNonNegativeNumber(batch.drawCalls, 0);
    const computeDispatches = sanitizeNonNegativeNumber(batch.computeDispatches, 0);
    const bytes = sanitizeNonNegativeNumber(batch.bytes, 0);

    const hasExplicitTimestamp =
      typeof batch.timestampMs === 'number' && Number.isFinite(batch.timestampMs);
    const ts = hasExplicitTimestamp ? batch.timestampMs : this._now();

    let dtMs = 0;
    if (typeof batch.durationMs === 'number' && Number.isFinite(batch.durationMs) && batch.durationMs > 0) {
      dtMs = batch.durationMs;
    } else if (this._gpuLastTimestamp !== null) {
      const diff = ts - this._gpuLastTimestamp;
      dtMs = diff > 0 ? diff : 0;
    } else if (!hasExplicitTimestamp) {
      const diff = ts - this._gpuEpochMs;
      dtMs = diff > 0 ? diff : 0;
    }
    if (Number.isFinite(ts)) {
      this._gpuLastTimestamp = ts;
    }

    this._totalGpuBatches += 1;
    this._totalGpuPackets += packets;
    this._totalDrawCalls += drawCalls;
    this._totalComputeDispatches += computeDispatches;
    this._totalGpuBytes += bytes;
    this._pendingFrameDrawCalls += drawCalls;

    this._gpuPacketsRing[this._gpuWriteIdx] = packets;
    this._gpuDurationsRing[this._gpuWriteIdx] = dtMs;
    this._gpuWriteIdx += 1;
    if (this._gpuWriteIdx === this._gpuWindowSize) {
      this._gpuWriteIdx = 0;
    }
    if (this._gpuCount < this._gpuWindowSize) {
      this._gpuCount += 1;
    }
    this._gpuVersion += 1;
    this._snapshotVersion += 1;
  }

  /**
   * Records an HTTP Range / OPFS I/O read operation. Zero heap allocations on the hot path.
   *
   * @param {object} [read]
   * @param {number} [read.bytes=0]
   * @param {boolean} [read.cacheHit]
   * @param {boolean} [read.opfsHit=false]
   * @param {number} [read.durationMs] Optional transfer/read duration in ms.
   * @param {number} [read.timestampMs] Optional explicit timestamp in ms.
   */
  recordIoRead(read) {
    if (!read || typeof read !== 'object') {
      return;
    }

    const bytes = sanitizeNonNegativeNumber(read.bytes, 0);
    const opfsHit = Boolean(read.opfsHit);
    const cacheHit = read.cacheHit !== undefined ? Boolean(read.cacheHit) || opfsHit : opfsHit;

    const hasExplicitTimestamp =
      typeof read.timestampMs === 'number' && Number.isFinite(read.timestampMs);
    const ts = hasExplicitTimestamp ? read.timestampMs : this._now();

    let dtMs = 0;
    if (typeof read.durationMs === 'number' && Number.isFinite(read.durationMs) && read.durationMs > 0) {
      dtMs = read.durationMs;
    } else if (this._ioLastTimestamp !== null) {
      const diff = ts - this._ioLastTimestamp;
      dtMs = diff > 0 ? diff : 0;
    } else if (!hasExplicitTimestamp) {
      const diff = ts - this._ioEpochMs;
      dtMs = diff > 0 ? diff : 0;
    }
    if (Number.isFinite(ts)) {
      this._ioLastTimestamp = ts;
    }

    this._totalBytesRead += bytes;
    if (cacheHit) {
      this._cacheHits += 1;
    } else {
      this._cacheMisses += 1;
    }
    if (opfsHit) {
      this._opfsCacheHits += 1;
    }

    this._ioBytesRing[this._ioWriteIdx] = bytes;
    this._ioDurationsRing[this._ioWriteIdx] = dtMs;
    this._ioWriteIdx += 1;
    if (this._ioWriteIdx === this._ioWindowSize) {
      this._ioWriteIdx = 0;
    }
    if (this._ioCount < this._ioWindowSize) {
      this._ioCount += 1;
    }
    this._ioVersion += 1;
    this._snapshotVersion += 1;
  }

  /**
   * Updates the latest AudioWorklet / SAB ring buffer telemetry values.
   * Accepts partial updates or full `AudioEngine.getTelemetry()` snapshots.
   * Zero heap allocations on the hot path.
   *
   * @param {object} [telemetry]
   * @param {number} [telemetry.bufferedFrames]
   * @param {number} [telemetry.underruns]
   * @param {number} [telemetry.underrunFrames]
   * @param {number} [telemetry.activeVoices]
   */
  updateAudioTelemetry(telemetry) {
    if (!telemetry || typeof telemetry !== 'object') {
      return;
    }
    let changed = false;
    if (telemetry.bufferedFrames !== undefined) {
      const next = sanitizeNonNegativeNumber(
        telemetry.bufferedFrames,
        this._audioBufferedFrames
      );
      if (next !== this._audioBufferedFrames) {
        this._audioBufferedFrames = next;
        changed = true;
      }
    }
    if (telemetry.underruns !== undefined) {
      const next = sanitizeNonNegativeNumber(
        telemetry.underruns,
        this._audioUnderruns
      );
      if (next !== this._audioUnderruns) {
        this._audioUnderruns = next;
        changed = true;
      }
    }
    if (telemetry.underrunFrames !== undefined) {
      const next = sanitizeNonNegativeNumber(
        telemetry.underrunFrames,
        this._audioUnderrunFrames
      );
      if (next !== this._audioUnderrunFrames) {
        this._audioUnderrunFrames = next;
        changed = true;
      }
    }
    if (telemetry.activeVoices !== undefined) {
      const next = sanitizeNonNegativeNumber(
        telemetry.activeVoices,
        this._audioActiveVoices
      );
      if (next !== this._audioActiveVoices) {
        this._audioActiveVoices = next;
        changed = true;
      }
    }
    if (changed) {
      this._snapshotVersion += 1;
    }
  }

  /**
   * Computes sanitized rolling histogram stats for a single phase bucket using
   * the pre-allocated `_scratchSorted` buffer.
   *
   * @param {{ deltas: Float64Array, sampleCount: number, frameCount: number }} bucket
   */
  _computePhaseStats(bucket) {
    const count = Math.min(bucket.sampleCount, bucket.deltas.length);
    const frameCount = sanitizeNonNegativeNumber(bucket.frameCount, 0);
    const target = bucket.cachedStats || {
      frameCount: 0,
      avgFps: 0,
      onePercentLowFps: 0,
      avgFrameMs: 0,
      p95FrameMs: 0,
      p99FrameMs: 0,
      maxFrameMs: 0,
    };

    if (count <= 0) {
      target.frameCount = frameCount;
      target.avgFps = 0;
      target.onePercentLowFps = 0;
      target.avgFrameMs = 0;
      target.p95FrameMs = 0;
      target.p99FrameMs = 0;
      target.maxFrameMs = 0;
      return target;
    }

    let sum = 0;
    for (let i = 0; i < count; i += 1) {
      const dt = sanitizeNonNegativeNumber(bucket.deltas[i], 0);
      this._scratchSorted[i] = dt;
      sum += dt;
    }

    const sorted = this._scratchSorted.subarray(0, count);
    sorted.sort();

    const avgFrameMs = sanitizeNonNegativeNumber(sum / count, 0);
    const p95FrameMs = percentileFromSorted(sorted, count, 0.95);
    const p99FrameMs = percentileFromSorted(sorted, count, 0.99);
    const maxFrameMs = sanitizeNonNegativeNumber(sorted[count - 1], 0);
    const avgFps = avgFrameMs > 0 ? sanitizeNonNegativeNumber(1000 / avgFrameMs, 0) : 0;
    const onePercentLowFps =
      p99FrameMs > 0 ? sanitizeNonNegativeNumber(1000 / p99FrameMs, 0) : 0;

    target.frameCount = frameCount;
    target.avgFps = avgFps;
    target.onePercentLowFps = onePercentLowFps;
    target.avgFrameMs = avgFrameMs;
    target.p95FrameMs = p95FrameMs;
    target.p99FrameMs = p99FrameMs;
    target.maxFrameMs = maxFrameMs;
    return target;
  }

  /**
   * Copies sanitized cumulative bottleneck counts into a target object in-place.
   */
  _writeBottleneckCounts(target) {
    target.within_budget = sanitizeNonNegativeNumber(this._bottleneckCounts.within_budget, 0);
    target.io_bound = sanitizeNonNegativeNumber(this._bottleneckCounts.io_bound, 0);
    target.shader_compile_bound = sanitizeNonNegativeNumber(
      this._bottleneckCounts.shader_compile_bound,
      0
    );
    target.gpu_bound = sanitizeNonNegativeNumber(this._bottleneckCounts.gpu_bound, 0);
    target.cpu_bound = sanitizeNonNegativeNumber(this._bottleneckCounts.cpu_bound, 0);
    return target;
  }

  /**
   * Returns a fresh sanitized copy of cumulative bottleneck counts.
   */
  _copyBottleneckCounts() {
    return this._writeBottleneckCounts({
      within_budget: 0,
      io_bound: 0,
      shader_compile_bound: 0,
      gpu_bound: 0,
      cpu_bound: 0,
    });
  }

  /**
   * Computes the dominant over-budget bottleneck, or `'within_budget'` when no
   * over-budget frames have been observed.
   *
   * @param {{ io_bound: number, shader_compile_bound: number, gpu_bound: number, cpu_bound: number }} counts
   * @returns {'within_budget'|'io_bound'|'shader_compile_bound'|'gpu_bound'|'cpu_bound'}
   */
  _computeDominantBottleneck(counts) {
    const io = counts.io_bound;
    const shader = counts.shader_compile_bound;
    const gpu = counts.gpu_bound;
    const cpu = counts.cpu_bound;

    if (io === 0 && shader === 0 && gpu === 0 && cpu === 0) {
      return FRAME_BOTTLENECKS.WITHIN_BUDGET;
    }

    // Deterministic tie-breaking matching classifyFrameBottleneck priority:
    // io_bound > shader_compile_bound > gpu_bound > cpu_bound.
    let winner = FRAME_BOTTLENECKS.CPU_BOUND;
    let best = cpu;

    if (gpu > 0 && gpu >= best) {
      winner = FRAME_BOTTLENECKS.GPU_BOUND;
      best = gpu;
    }
    if (shader > 0 && shader >= best) {
      winner = FRAME_BOTTLENECKS.SHADER_COMPILE_BOUND;
      best = shader;
    }
    if (io > 0 && io >= best) {
      winner = FRAME_BOTTLENECKS.IO_BOUND;
      best = io;
    }

    return winner;
  }

  /**
   * Computes or returns the version-cached internal telemetry snapshot in-place so repeated
   * `getSnapshot()`, `getSummary()`, and `toHudMetrics()` calls skip redundant Float64Array
   * sorts, ring re-sums, and internal object allocations.
   *
   * @param {boolean} [includePhases=true] Pass `false` for `getSummary()` / `toHudMetrics()`
   *   so HUD ticks skip sorting per-phase histograms when phases are not read.
   */
  _getOrComputeSnapshot(includePhases = true) {
    const c = this._cachedSnapshot;
    const baseClean = this._cachedSnapshotVersion === this._snapshotVersion;
    if (baseClean && (!includePhases || this._cachedSnapshotHasPhases)) {
      return c;
    }

    if (!baseClean) {
      const count = this._frameCount;
      if (this._cachedFrameStatsVersion !== this._frameVersion) {
        let avgFrameTimeMs = 0;
        let minFrameTimeMs = 0;
        let p50FrameTimeMs = 0;
        let p95FrameTimeMs = 0;
        let p99FrameTimeMs = 0;
        let maxFrameTimeMs = 0;
        let windowJankFrames = 0;

        if (count > 0) {
          let sum = 0;
          for (let i = 0; i < count; i += 1) {
            const dt = sanitizeNonNegativeNumber(this._frameDeltas[i], 0);
            this._scratchSorted[i] = dt;
            sum += dt;
            if (dt > this._jankThresholdMs) {
              windowJankFrames += 1;
            }
          }

          const sorted = this._scratchSorted.subarray(0, count);
          sorted.sort();

          avgFrameTimeMs = sanitizeNonNegativeNumber(sum / count, 0);
          minFrameTimeMs = sanitizeNonNegativeNumber(sorted[0], 0);
          p50FrameTimeMs = percentileFromSorted(sorted, count, 0.5);
          p95FrameTimeMs = percentileFromSorted(sorted, count, 0.95);
          p99FrameTimeMs = percentileFromSorted(sorted, count, 0.99);
          maxFrameTimeMs = sanitizeNonNegativeNumber(sorted[count - 1], 0);
        }

        this._cachedAvgFrameTimeMs = avgFrameTimeMs;
        this._cachedMinFrameTimeMs = minFrameTimeMs;
        this._cachedP50FrameTimeMs = p50FrameTimeMs;
        this._cachedP95FrameTimeMs = p95FrameTimeMs;
        this._cachedP99FrameTimeMs = p99FrameTimeMs;
        this._cachedMaxFrameTimeMs = maxFrameTimeMs;
        this._cachedWindowJankFrames = windowJankFrames;
        this._cachedFps =
          avgFrameTimeMs > 0 ? sanitizeNonNegativeNumber(1000 / avgFrameTimeMs, 0) : 0;
        this._cachedOnePercentLowFps =
          p99FrameTimeMs > 0 ? sanitizeNonNegativeNumber(1000 / p99FrameTimeMs, 0) : 0;
        this._cachedFrameStatsVersion = this._frameVersion;
      }

      const fps = this._cachedFps;
      const onePercentLowFps = this._cachedOnePercentLowFps;

      // Rolling GPU packet throughput & draw calls per frame (re-summed only on GPU batch changes).
      if (this._cachedGpuSumVersion !== this._gpuVersion) {
        let gpuPacketsSum = 0;
        let gpuDurationSumMs = 0;
        for (let i = 0; i < this._gpuCount; i += 1) {
          gpuPacketsSum += this._gpuPacketsRing[i];
          gpuDurationSumMs += this._gpuDurationsRing[i];
        }
        this._cachedGpuPacketsSum = gpuPacketsSum;
        this._cachedGpuDurationSumMs = gpuDurationSumMs;
        this._cachedGpuSumVersion = this._gpuVersion;
      }

      let gpuPacketsPerSec = 0;
      if (this._cachedGpuDurationSumMs > 0) {
        gpuPacketsPerSec = (this._cachedGpuPacketsSum * 1000) / this._cachedGpuDurationSumMs;
      } else if (this._totalGpuPackets > 0 && fps > 0 && this._totalFrames > 0) {
        gpuPacketsPerSec = (this._totalGpuPackets / this._totalFrames) * fps;
      }

      let drawCallsPerFrame = 0;
      if (this._frameDrawCount > 0) {
        if (this._pendingFrameDrawCalls > 0) {
          if (this._frameDrawCount === this._windowSize) {
            const oldest = this._frameDrawCalls[this._frameDrawWriteIdx];
            drawCallsPerFrame =
              (this._frameDrawSum - oldest + this._pendingFrameDrawCalls) / this._frameDrawCount;
          } else {
            drawCallsPerFrame =
              (this._frameDrawSum + this._pendingFrameDrawCalls) / this._frameDrawCount;
          }
        } else {
          drawCallsPerFrame = this._frameDrawSum / this._frameDrawCount;
        }
      }

      // Rolling I/O throughput (MB/s) & cumulative cache hit ratio (re-summed only on I/O changes).
      if (this._cachedIoSumVersion !== this._ioVersion) {
        let ioBytesSum = 0;
        let ioDurationSumMs = 0;
        for (let i = 0; i < this._ioCount; i += 1) {
          ioBytesSum += this._ioBytesRing[i];
          ioDurationSumMs += this._ioDurationsRing[i];
        }
        this._cachedIoBytesSum = ioBytesSum;
        this._cachedIoDurationSumMs = ioDurationSumMs;
        this._cachedIoSumVersion = this._ioVersion;
      }

      const ioThroughputMBps =
        this._cachedIoDurationSumMs > 0 && this._cachedIoBytesSum > 0
          ? (this._cachedIoBytesSum * 1000) / (this._cachedIoDurationSumMs * BYTES_PER_MB)
          : 0;

      const totalReads = this._cacheHits + this._cacheMisses;
      const cacheHitRate = totalReads > 0 ? this._cacheHits / totalReads : 0;

      const currentPhase =
        this._currentPhase === this._cachedPhaseKey
          ? this._currentPhase
          : sanitizePhase(this._currentPhase, PERF_PHASES.BOOT);

      const bc = this._writeBottleneckCounts(c.bottleneckCounts);
      this._writeBottleneckCounts(c.budget.bottleneckCounts);
      this._writeBottleneckCounts(c.frames.bottleneckCounts);

      const framesWithin30FpsBudget = sanitizeNonNegativeNumber(this._framesWithin30FpsBudget, 0);
      const framesOver30FpsBudget = sanitizeNonNegativeNumber(this._framesOver30FpsBudget, 0);
      const totalBudgetFrames = framesWithin30FpsBudget + framesOver30FpsBudget;
      const rawComplianceRate =
        totalBudgetFrames > 0 ? framesWithin30FpsBudget / totalBudgetFrames : 0;
      const fps30ComplianceRate = Math.min(
        1,
        Math.max(0, sanitizeNonNegativeNumber(rawComplianceRate, 0))
      );
      const dominantBottleneck = this._computeDominantBottleneck(bc);

      c.framesWithin30FpsBudget = framesWithin30FpsBudget;
      c.framesOver30FpsBudget = framesOver30FpsBudget;
      c.fps30ComplianceRate = fps30ComplianceRate;
      c.dominantBottleneck = dominantBottleneck;
      c.currentPhase = currentPhase;

      const budget = c.budget;
      budget.framesWithin30FpsBudget = framesWithin30FpsBudget;
      budget.framesOver30FpsBudget = framesOver30FpsBudget;
      budget.fps30ComplianceRate = fps30ComplianceRate;
      budget.dominantBottleneck = dominantBottleneck;
      budget.lastBottleneck = this._lastBottleneck;

      const frames = c.frames;
      frames.fps = fps;
      frames.onePercentLowFps = onePercentLowFps;
      frames.fps1PctLow = onePercentLowFps;
      frames.avgFrameTimeMs = this._cachedAvgFrameTimeMs;
      frames.minFrameTimeMs = this._cachedMinFrameTimeMs;
      frames.p50FrameTimeMs = this._cachedP50FrameTimeMs;
      frames.p95FrameTimeMs = this._cachedP95FrameTimeMs;
      frames.p99FrameTimeMs = this._cachedP99FrameTimeMs;
      frames.p50FrameMs = this._cachedP50FrameTimeMs;
      frames.p95FrameMs = this._cachedP95FrameTimeMs;
      frames.p99FrameMs = this._cachedP99FrameTimeMs;
      frames.p50Ms = this._cachedP50FrameTimeMs;
      frames.p95Ms = this._cachedP95FrameTimeMs;
      frames.p99Ms = this._cachedP99FrameTimeMs;
      frames.maxFrameTimeMs = this._cachedMaxFrameTimeMs;
      frames.totalFrames = this._totalFrames;
      frames.jankFrames = this._jankFrames;
      frames.jankFrameCount = this._jankFrames;
      frames.windowJankFrames = this._cachedWindowJankFrames;
      frames.sampleCount = count;
      frames.framesWithin30FpsBudget = framesWithin30FpsBudget;
      frames.framesOver30FpsBudget = framesOver30FpsBudget;
      frames.fps30ComplianceRate = fps30ComplianceRate;
      frames.dominantBottleneck = dominantBottleneck;

      const gpu = c.gpu;
      gpu.gpuPacketsPerSec = gpuPacketsPerSec;
      gpu.drawCallsPerFrame = drawCallsPerFrame;
      gpu.totalGpuPackets = this._totalGpuPackets;
      gpu.totalDrawCalls = this._totalDrawCalls;
      gpu.totalComputeDispatches = this._totalComputeDispatches;
      gpu.totalGpuBytes = this._totalGpuBytes;
      gpu.totalBatches = this._totalGpuBatches;

      const io = c.io;
      io.cacheHitRate = cacheHitRate;
      io.ioThroughputMBps = ioThroughputMBps;
      io.totalBytesRead = this._totalBytesRead;
      io.cacheHits = this._cacheHits;
      io.opfsCacheHits = this._opfsCacheHits;
      io.cacheMisses = this._cacheMisses;
      io.totalReads = totalReads;

      const audio = c.audio;
      audio.bufferedFrames = this._audioBufferedFrames;
      audio.underruns = this._audioUnderruns;
      audio.underrunFrames = this._audioUnderrunFrames;
      audio.activeVoices = this._audioActiveVoices;

      this._cachedSnapshotVersion = this._snapshotVersion;
      this._cachedSnapshotHasPhases = false;
    }

    if (includePhases && !this._cachedSnapshotHasPhases) {
      const phases = c.phases;
      for (let i = 0; i < PERF_PHASE_VALUES.length; i += 1) {
        const phase = PERF_PHASE_VALUES[i];
        const bucket = this._phaseBuckets[phase];
        if (bucket.cachedStatsVersion !== bucket.version) {
          bucket.cachedStats = this._computePhaseStats(bucket);
          bucket.cachedStatsVersion = bucket.version;
        }
        phases[phase] = bucket.cachedStats;
      }
      this._cachedSnapshotHasPhases = true;
    }

    return c;
  }

  /**
   * Computes a structured telemetry snapshot across frames, 30 FPS budget/bottlenecks,
   * phases, GPU, I/O, and audio. Cached by `_snapshotVersion` between mutations while
   * returning caller-safe shallow copies with a fresh `timestampMs`.
   */
  getSnapshot() {
    const c = this._getOrComputeSnapshot();
    const p = c.phases;
    return {
      timestampMs: this._now(),
      windowSize: c.windowSize,
      jankThresholdMs: c.jankThresholdMs,
      targetFps: c.targetFps,
      budgetMs: c.budgetMs,
      framesWithin30FpsBudget: c.framesWithin30FpsBudget,
      framesOver30FpsBudget: c.framesOver30FpsBudget,
      fps30ComplianceRate: c.fps30ComplianceRate,
      dominantBottleneck: c.dominantBottleneck,
      bottleneckCounts: { ...c.bottleneckCounts },
      currentPhase: c.currentPhase,
      phases: {
        boot: { ...p.boot },
        loading_assets: { ...p.loading_assets },
        gameplay: { ...p.gameplay },
        menu: { ...p.menu },
      },
      budget: {
        ...c.budget,
        bottleneckCounts: { ...c.budget.bottleneckCounts },
      },
      frames: {
        ...c.frames,
        bottleneckCounts: { ...c.frames.bottleneckCounts },
      },
      gpu: { ...c.gpu },
      io: { ...c.io },
      audio: { ...c.audio },
    };
  }

  /**
   * Alias for `getSnapshot()`, returning the complete sanitized telemetry & 30 FPS budget stats.
   */
  getStats() {
    return this.getSnapshot();
  }

  /**
   * Returns a flat frame-pacing summary including rolling P50/P95/P99 frame times,
   * average and 1% low FPS, jank counters, and 30 FPS budget / bottleneck metrics.
   */
  getSummary() {
    const snap = this._getOrComputeSnapshot(false);
    return {
      timestampMs: this._now(),
      windowSize: snap.windowSize,
      jankThresholdMs: snap.jankThresholdMs,
      targetFps: snap.targetFps,
      budgetMs: snap.budgetMs,
      sampleCount: snap.frames.sampleCount,
      totalFrames: snap.frames.totalFrames,
      fps: snap.frames.fps,
      onePercentLowFps: snap.frames.onePercentLowFps,
      fps1PctLow: snap.frames.fps1PctLow,
      avgFrameTimeMs: snap.frames.avgFrameTimeMs,
      minFrameTimeMs: snap.frames.minFrameTimeMs,
      p50FrameTimeMs: snap.frames.p50FrameTimeMs,
      p95FrameTimeMs: snap.frames.p95FrameTimeMs,
      p99FrameTimeMs: snap.frames.p99FrameTimeMs,
      p50FrameMs: snap.frames.p50FrameMs,
      p95FrameMs: snap.frames.p95FrameMs,
      p99FrameMs: snap.frames.p99FrameMs,
      p50Ms: snap.frames.p50Ms,
      p95Ms: snap.frames.p95Ms,
      p99Ms: snap.frames.p99Ms,
      maxFrameTimeMs: snap.frames.maxFrameTimeMs,
      jankFrames: snap.frames.jankFrames,
      jankFrameCount: snap.frames.jankFrameCount,
      windowJankFrames: snap.frames.windowJankFrames,
      framesWithin30FpsBudget: snap.framesWithin30FpsBudget,
      framesOver30FpsBudget: snap.framesOver30FpsBudget,
      fps30ComplianceRate: snap.fps30ComplianceRate,
      dominantBottleneck: snap.dominantBottleneck,
      bottleneckCounts: { ...snap.bottleneckCounts },
    };
  }

  /**
   * Returns a flat metrics payload matching the `window.playgta6Hud.updateMetrics(...)`
   * contract in `web/index.html` without clobbering unrelated HUD fields
   * (`pointerLock`, `gamepad`, `status`).
   */
  toHudMetrics() {
    const snap = this._getOrComputeSnapshot(false);
    return {
      fps: snap.frames.fps,
      onePercentLowFps: snap.frames.onePercentLowFps,
      fps1PctLow: snap.frames.fps1PctLow,
      gpuPackets: snap.gpu.totalGpuPackets,
      opfsCacheHits: snap.io.opfsCacheHits,
      cacheHits: snap.io.cacheHits,
      avgFrameTimeMs: snap.frames.avgFrameTimeMs,
      minFrameTimeMs: snap.frames.minFrameTimeMs,
      p50FrameTimeMs: snap.frames.p50FrameTimeMs,
      p95FrameTimeMs: snap.frames.p95FrameTimeMs,
      p99FrameTimeMs: snap.frames.p99FrameTimeMs,
      p50FrameMs: snap.frames.p50FrameMs,
      p95FrameMs: snap.frames.p95FrameMs,
      p99FrameMs: snap.frames.p99FrameMs,
      p50Ms: snap.frames.p50Ms,
      p95Ms: snap.frames.p95Ms,
      p99Ms: snap.frames.p99Ms,
      maxFrameTimeMs: snap.frames.maxFrameTimeMs,
      totalFrames: snap.frames.totalFrames,
      jankFrames: snap.frames.jankFrames,
      jankFrameCount: snap.frames.jankFrameCount,
      windowJankFrames: snap.frames.windowJankFrames,
      targetFps: snap.targetFps,
      budgetMs: snap.budgetMs,
      framesWithin30FpsBudget: snap.framesWithin30FpsBudget,
      framesOver30FpsBudget: snap.framesOver30FpsBudget,
      fps30ComplianceRate: snap.fps30ComplianceRate,
      dominantBottleneck: snap.dominantBottleneck,
      bottleneckCounts: { ...snap.bottleneckCounts },
      gpuPacketsPerSec: snap.gpu.gpuPacketsPerSec,
      drawCallsPerFrame: snap.gpu.drawCallsPerFrame,
      cacheHitRate: snap.io.cacheHitRate,
      ioThroughputMBps: snap.io.ioThroughputMBps,
      totalBytesRead: snap.io.totalBytesRead,
      cacheMisses: snap.io.cacheMisses,
      audioBufferedFrames: snap.audio.bufferedFrames,
      audioUnderruns: snap.audio.underruns,
      audioUnderrunFrames: snap.audio.underrunFrames,
      audioActiveVoices: snap.audio.activeVoices,
    };
  }

  /**
   * Immediately pushes the current `toHudMetrics()` payload to the attached HUD, if any.
   * @returns {object|null} The pushed metrics payload, or null if no HUD is attached.
   */
  pushHudMetrics() {
    if (!this._hud || typeof this._hud.updateMetrics !== 'function') {
      return null;
    }
    const metrics = this.toHudMetrics();
    this._hud.updateMetrics(metrics);
    return metrics;
  }

  /**
   * Starts periodically pushing `toHudMetrics()` to `hud.updateMetrics(...)`.
   * Replaces any previously attached HUD timer to avoid leaks.
   *
   * @param {{ updateMetrics: (metrics: object) => void }} hud
   * @param {number} [intervalMs=250]
   * @returns {() => void} Detach function.
   */
  attachHud(hud, intervalMs = DEFAULT_HUD_INTERVAL_MS) {
    if (!hud || typeof hud !== 'object' || typeof hud.updateMetrics !== 'function') {
      throw new TypeError('attachHud requires a HUD object with an updateMetrics(metrics) function');
    }
    if (typeof intervalMs !== 'number' || !Number.isFinite(intervalMs) || intervalMs <= 0) {
      throw new RangeError(`intervalMs must be a positive finite number, got ${intervalMs}`);
    }

    this.detachHud();

    this._hud = hud;
    this._hudTimerId = this._setInterval(() => {
      try {
        this.pushHudMetrics();
      } catch {
        // Periodic HUD push errors must never break the interval loop.
      }
    }, intervalMs);

    return () => {
      this.detachHud();
    };
  }

  /**
   * Stops periodic HUD metric updates and releases the HUD reference. Idempotent.
   */
  detachHud() {
    if (this._hudTimerId !== null) {
      const id = this._hudTimerId;
      this._hudTimerId = null;
      this._clearInterval(id);
    }
    this._hud = null;
  }

  /**
   * Detaches any active HUD timer and resets all rolling buffers/counters. Idempotent.
   */
  destroy() {
    this.detachHud();
    this.reset();
  }
}

export default PerfMonitor;
