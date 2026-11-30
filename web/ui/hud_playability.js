// Playability classification, dominant-bottleneck analysis, validation/diagnostic
// summary reducers, and telemetry/boot state normalization helpers for playgta6web's
// browser HUD controller.
// Zero DOM dependencies; pure ES module compatible with Browser and Node.js.

import {
  AUDIO_OUTPUT_STATE,
  AUDIO_OUTPUT_STATE_ALIASES,
  AUDIO_TELEMETRY_FIELD_KEYS,
  BOOT_MILESTONE_INDEX,
  BOOT_MILESTONE_TIMING_KEYS,
  BOOT_MILESTONE_TOKEN_RE,
  BOOT_MODE,
  BOOT_MODE_ALIASES,
  BOOT_MODE_META,
  BOOT_STATUS_MILESTONE_RE,
  BYTES_PER_MIB,
  CORE_BOOT_MILESTONES,
  DOMINANT_BOTTLENECK,
  DOMINANT_BOTTLENECK_SET,
  FPS_WINDOW_MS,
  FRAME_BUDGET_TELEMETRY_FIELD_KEYS,
  GPU_TELEMETRY_FIELD_KEYS,
  GUEST_AUDIO_TELEMETRY_FIELD_KEYS,
  INDIRECT_DISPATCH_MODE,
  INDIRECT_DISPATCH_MODE_ALIASES,
  IO_TELEMETRY_FIELD_KEYS,
  MAX_FPS_CLOCK_JUMP_MS,
  MAX_FPS_SAMPLES,
  MAX_SIDE_MODULE_NAMES,
  MEMORY_TELEMETRY_FIELD_KEYS,
  OPFS_TELEMETRY_FIELD_KEYS,
  PLAYABILITY_STATE,
  POST_INIT_BOOT_STAGE_RE,
  POST_INIT_BOOT_STAGES,
  POST_PRESENT_BOOT_MILESTONE_SET,
  PROGRESS_LOG_FAILURE_RE,
  PTHREAD_TELEMETRY_FIELD_KEYS,
  RUNTIME_INIT_RE,
  RUNTIME_STARTING_RE,
  SIDE_MODULE_LAYOUT_RE,
  SIDE_MODULE_LOAD_RE,
} from './hud_constants.js';
import {
  computeOpfsHitRatePct,
  formatAudioDrainedDurationSec,
  formatAudioRingSummary,
  formatBlackLoadingMs,
  formatDiagnosticsSummary,
  formatFirstVisibleFrameMs,
  formatFrameBudgetStatus,
  formatFrameBudgetValueText,
  formatGpuMemoryValueText,
  formatGuestAudioStatus,
  formatIoMailboxLanes,
  formatIoValueText,
  formatLoadingStatus,
  formatMemoryByteSize,
  formatMemoryStats,
  formatMemoryValueText,
  formatOnePercentLowFps,
  formatOpfsValueText,
  formatOpfsWarmBootStatus,
  formatP99FrameMs,
  formatPerfMetricsSummary,
  formatShaderStreamingValueText,
  formatZeroCopyUploads,
  hasAnyDefinedKey,
  isPlainObject,
  normalizeSwapchainColorMode,
  pickFirstDefined,
  pickTelemetryField,
  safeGet,
  sanitizeFps30ComplianceRate,
  sanitizeGpuAdapterLabel,
  sanitizeMailboxLanes,
  sanitizePercentage,
  sanitizeSideModuleName,
  sanitizeSwapchainFormatToken,
  sanitizeToneMapModeToken,
  sanitizeValidationErrorMessage,
  toNonNegativeFiniteNumber,
  toNonNegativeInt,
  toUnitIntervalNumber,
} from './hud_formatters.js';

const WS_OR_HYPHEN_RE = /[\s-]+/g;

// Hoisted telemetry field-key tables (zero per-frame array allocations across 60 Hz HUD reducers).
const MEM_USED_MB_KEYS = Object.freeze([
  'jsHeapUsedMb',
  'js_heap_used_mb',
  'heapUsedMb',
  'heap_used_mb',
]);
const MEM_USED_BYTES_KEYS = Object.freeze([
  'usedJSHeapSize',
  'jsHeapUsedBytes',
  'js_heap_used_bytes',
]);
const MEM_TOTAL_MB_KEYS = Object.freeze([
  'jsHeapTotalMb',
  'js_heap_total_mb',
  'heapTotalMb',
  'heap_total_mb',
]);
const MEM_TOTAL_BYTES_KEYS = Object.freeze([
  'totalJSHeapSize',
  'jsHeapTotalBytes',
  'js_heap_total_bytes',
]);
const MEM_TOTAL_LIVE_GPU_KEYS = Object.freeze(['totalLiveGpuBytes', 'total_live_gpu_bytes']);
const GPU_MEMORY_BYTE_FIELDS = Object.freeze([
  ['liveBufferBytes', Object.freeze(['liveBufferBytes', 'live_buffer_bytes'])],
  ['liveTextureBytes', Object.freeze(['liveTextureBytes', 'live_texture_bytes'])],
  ['peakBufferBytes', Object.freeze(['peakBufferBytes', 'peak_buffer_bytes'])],
  ['peakTextureBytes', Object.freeze(['peakTextureBytes', 'peak_texture_bytes'])],
  ['stagingPoolBytes', Object.freeze(['stagingPoolBytes', 'staging_pool_bytes'])],
  ['totalLiveGpuBytes', MEM_TOTAL_LIVE_GPU_KEYS],
  ['vramBytes', Object.freeze(['vramBytes', 'vram_bytes'])],
  ['wasmLinearMemoryBytes', Object.freeze(['wasmLinearMemoryBytes', 'wasm_linear_memory_bytes'])],
]);

const GPU_REAL_PACK_KEYS = Object.freeze([
  'realPackDrawCount',
  'real_pack_draw_count',
  'realDrawCount',
  'packDrawCount',
]);
const GPU_FALLBACK_KEYS = Object.freeze(['fallbackDrawCount', 'fallback_draw_count']);
const GPU_PRESENT_KEYS = Object.freeze([
  'presentCount',
  'present_count',
  'presents',
  'framesPresented',
  'frames_presented',
]);
const GPU_FPS_KEYS = Object.freeze(['fps']);
const GPU_TIMESTAMP_KEYS = Object.freeze(['timestampMs', 'timestamp']);
const GPU_UNBOUND_KEYS = Object.freeze(['unboundBindGroupCount', 'unbound_bind_group_count']);
const GPU_SKIPPED_KEYS = Object.freeze(['skippedDrawCount', 'skipped_draw_count']);
const GPU_VALIDATION_ERR_KEYS = Object.freeze(['validationErrorCount', 'validation_error_count']);
const GPU_ONE_PCT_LOW_KEYS = Object.freeze([
  'onePercentLowFps',
  'one_percent_low_fps',
  'fps1PercentLow',
  'low1PercentFps',
]);
const GPU_DIRECT_P99_KEYS = Object.freeze(['p99FrameMs', 'p99_frame_ms']);
const GPU_PERF_P99_KEYS = Object.freeze(['p99FrameTimeMs', 'p99_frame_time_ms']);
const GPU_ZERO_COPY_KEYS = Object.freeze([
  'zeroCopyUploads',
  'zero_copy_uploads',
  'binkZeroCopyUploads',
  'bink_zero_copy_uploads',
  'zeroCopyFramesForwarded',
  'zero_copy_frames_forwarded',
  'zeroCopyFrames',
  'binkZeroCopyFrames',
]);
const GPU_SHADER_READY_KEYS = Object.freeze(['rangedShaderReady', 'ranged_shader_ready']);
const GPU_SHADER_FETCHES_KEYS = Object.freeze(['rangedShaderFetches', 'ranged_shader_fetches']);
const GPU_SHADER_ERRORS_KEYS = Object.freeze(['rangedShaderErrors', 'ranged_shader_errors']);
const GPU_SHADER_PENDING_KEYS = Object.freeze([
  'asyncShaderPendingCount',
  'async_shader_pending_count',
]);
const GPU_RANGED_ACTIVE_KEYS = Object.freeze(['rangedPackActive', 'ranged_pack_active']);
const GPU_SWAP_FORMAT_KEYS = Object.freeze(['swapchainFormat', 'swapchain_format', 'streamFormat']);
const GPU_TONE_MAP_KEYS = Object.freeze(['toneMapMode', 'tone_map_mode']);
const GPU_IS_HDR_KEYS = Object.freeze(['isHdrStream', 'is_hdr_stream']);
const GPU_TONE_ACTIVE_KEYS = Object.freeze(['toneMapActive', 'tone_map_active']);
const GPU_APPLY_SRGB_KEYS = Object.freeze(['applySrgbEncode', 'apply_srgb_encode']);
const GPU_COLOR_MODE_KEYS = Object.freeze(['swapchainColorMode', 'swapchain_color_mode']);
const GPU_ADAPTER_KEYS = Object.freeze([
  'gpuAdapter',
  'gpu_adapter',
  'adapterLabel',
  'adapter_label',
  'adapterInfo',
  'adapter_info',
]);
const GPU_BLACK_LOADING_KEYS = Object.freeze([
  'blackLoadingMs',
  'black_loading_ms',
  'blackScreenMs',
  'black_screen_ms',
]);
const GPU_FIRST_VISIBLE_KEYS = Object.freeze([
  'firstVisibleFrameMs',
  'first_visible_frame_ms',
  'firstVisibleMs',
  'first_visible_ms',
  'timeToFirstVisibleFrameMs',
  'time_to_first_visible_frame_ms',
]);
const GPU_LOADING_ASSETS_KEYS = Object.freeze([
  'loadingAssets',
  'loading_assets',
  'isLoadingAssets',
  'is_loading_assets',
]);

const AUDIO_OUTPUT_KEYS = Object.freeze([
  'outputState',
  'output_state',
  'state',
  'contextState',
]);
const AUDIO_DRAINED_KEYS = Object.freeze([
  'framesDrained',
  'frames_drained',
  'drainedFrames',
  'totalPulledFrames',
]);
const AUDIO_UNDERRUNS_KEYS = Object.freeze(['underruns', 'underrunCount', 'underrun_count']);
const AUDIO_OVERRUNS_KEYS = Object.freeze([
  'overruns',
  'overrunCount',
  'overrun_count',
  'overflows',
]);
const AUDIO_GUEST_RING_KEYS = Object.freeze([
  'guestRingAttached',
  'guest_ring_attached',
  'ringAttached',
  'pcmRingAttached',
]);
const AUDIO_GUEST_DRAINED_KEYS = Object.freeze([
  'guestFramesDrained',
  'guest_frames_drained',
  'guestDrainedFrames',
  'guest_drained_frames',
]);
const AUDIO_GUEST_UNDERRUNS_KEYS = Object.freeze([
  'guestUnderruns',
  'guest_underruns',
  'guestUnderrunCount',
  'guest_underrun_count',
]);
const AUDIO_GUEST_PEAK_KEYS = Object.freeze([
  'guestPeakLevel',
  'guest_peak_level',
  'guestPeak',
  'guest_peak',
]);

const PTHREAD_SPAWNED_KEYS = Object.freeze([
  'pthreadSpawnedCount',
  'pthread_spawned_count',
  'spawnedCount',
  'spawned',
]);
const PTHREAD_ACTIVE_KEYS = Object.freeze([
  'pthreadActiveCount',
  'pthread_active_count',
  'activeCount',
  'active',
]);
const PTHREAD_PEAK_KEYS = Object.freeze([
  'pthreadPeakCount',
  'pthread_peak_count',
  'peakCount',
  'peak',
]);
const PTHREAD_QUEUE_KEYS = Object.freeze([
  'pthreadLoadQueueDepth',
  'pthread_load_queue_depth',
  'loadQueueDepth',
  'queueDepth',
]);
const PTHREAD_DISPATCH_KEYS = Object.freeze([
  'indirectDispatch',
  'indirect_dispatch',
  'dispatchMode',
  'dispatch_mode',
]);

const FB_RATE_KEYS = Object.freeze([
  'fps30ComplianceRate',
  'fps30_compliance_rate',
  'complianceRate30Fps',
  'compliance_rate_30fps',
  'fps30Compliance',
  'fps30_compliance',
]);
const FB_BOTTLENECK_KEYS = Object.freeze([
  'dominantBottleneck',
  'dominant_bottleneck',
  'bottleneck',
]);
const FB_JITTER_KEYS = Object.freeze(['frameJitterMs', 'frame_jitter_ms']);

const IO_LANE_KEYS = Object.freeze([
  'mailboxLanes',
  'mailbox_lanes',
  'ioMailboxLanes',
  'io_mailbox_lanes',
]);
const IO_LANE_ALIAS_KEYS = Object.freeze([...IO_LANE_KEYS, 'lanes']);
const IO_ACTIVE_KEYS = Object.freeze([
  'activeMailboxLanes',
  'active_mailbox_lanes',
  'httpfsActiveConcurrency',
  'httpfs_active_concurrency',
]);
const IO_ACTIVE_ALIAS_KEYS = Object.freeze([
  'activeMailboxLanes',
  'active_mailbox_lanes',
  'activeLanes',
  'active_lanes',
  'httpfsActiveConcurrency',
  'httpfs_active_concurrency',
]);
const IO_PEAK_KEYS = Object.freeze([
  'peakMailboxLanes',
  'peak_mailbox_lanes',
  'httpfsPeakConcurrency',
  'httpfs_peak_concurrency',
  'maxMailboxLanes',
  'max_mailbox_lanes',
]);
const IO_PEAK_ALIAS_KEYS = Object.freeze([
  'peakMailboxLanes',
  'peak_mailbox_lanes',
  'peakLanes',
  'peak_lanes',
  'httpfsPeakConcurrency',
  'httpfs_peak_concurrency',
  'maxMailboxLanes',
  'max_mailbox_lanes',
]);
const IO_HIT_PCT_KEYS = Object.freeze([
  'rangeCacheHitRatePct',
  'range_cache_hit_rate_pct',
  'slabHitRatePct',
  'slab_hit_rate_pct',
  'httpfsHitRatePct',
  'httpfs_hit_rate_pct',
]);
const IO_HIT_RATIO_KEYS = Object.freeze([
  'rangeCacheHitRate',
  'range_cache_hit_rate',
  'slabHitRate',
  'slab_hit_rate',
]);

const OPFS_HITS_KEYS = Object.freeze([
  'opfsHits',
  'opfs_hits',
  'opfsCacheHits',
  'opfs_cache_hits',
]);
const OPFS_MISSES_KEYS = Object.freeze([
  'opfsMisses',
  'opfs_misses',
  'opfsCacheMisses',
  'opfs_cache_misses',
]);
const OPFS_WRITES_KEYS = Object.freeze(['opfsWrites', 'opfs_writes']);
const OPFS_INVALIDATIONS_KEYS = Object.freeze(['opfsInvalidations', 'opfs_invalidations']);
const OPFS_BYTES_KEYS = Object.freeze(['bytesFromOpfs', 'bytes_from_opfs']);
const OPFS_NET_BYTES_KEYS = Object.freeze(['bytesFromNetwork', 'bytes_from_network']);
const OPFS_HIT_PCT_KEYS = Object.freeze([
  'opfsHitRatePct',
  'opfs_hit_rate_pct',
  'warmBootHitRatePct',
  'warm_boot_hit_rate_pct',
]);
const OPFS_HIT_RATIO_KEYS = Object.freeze(['opfsHitRate', 'opfs_hit_rate']);
const FRAME_STATS_PRESENT_KEYS = Object.freeze([
  'presentCount',
  'present_count',
  'framesPresented',
  'frames_presented',
]);
const SPLASH_PRESENT_KEYS = Object.freeze([
  'framesPresented',
  'frames_presented',
  'presentCount',
  'present_count',
  'frameCount',
]);
const SPLASH_ZERO_COPY_KEYS = Object.freeze([
  'zeroCopyUploads',
  'zero_copy_uploads',
  'binkZeroCopyUploads',
  'zeroCopyFramesForwarded',
  'zero_copy_frames_forwarded',
]);

function getSafeNowMs(state) {
  if (state && typeof state._safeNowMs === 'function') {
    return state._safeNowMs();
  }
  if (state && typeof state._now === 'function') {
    try {
      const val = state._now();
      return typeof val === 'number' && Number.isFinite(val) ? val : Date.now();
    } catch {
      return Date.now();
    }
  }
  return Date.now();
}

function isSmokeSessionOrMode(state) {
  if (!state) {
    return false;
  }
  if (typeof state._isActiveSmokeSession === 'function' && state._isActiveSmokeSession()) {
    return true;
  }
  if (typeof state.getBootMode === 'function') {
    return state.getBootMode() === BOOT_MODE.SMOKE;
  }
  return state._explicitBootMode === BOOT_MODE.SMOKE;
}

/**
 * Normalizes a boot-mode string or alias into one of:
 * `'real-wasm64'`, `'smoke'`, or `'idle'`.
 * Unknown values always fall back to `'idle'` so smoke or unverified states are
 * never mislabeled as real recompiled game frames.
 *
 * @param {unknown} raw
 * @returns {'real-wasm64'|'smoke'|'idle'}
 */
export function normalizeBootMode(raw) {
  if (typeof raw !== 'string') {
    return BOOT_MODE.IDLE;
  }
  if (Object.prototype.hasOwnProperty.call(BOOT_MODE_ALIASES, raw)) {
    return BOOT_MODE_ALIASES[raw];
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return BOOT_MODE.IDLE;
  }
  return Object.prototype.hasOwnProperty.call(BOOT_MODE_ALIASES, normalized)
    ? BOOT_MODE_ALIASES[normalized]
    : BOOT_MODE.IDLE;
}

/**
 * Strictly allowlists a dominant frame-budget bottleneck label to one of:
 * `'within_budget' | 'io_bound' | 'shader_compile_bound' | 'gpu_bound' | 'cpu_bound'`,
 * returning `null` for any unknown, empty, or hostile input.
 *
 * @param {unknown} raw
 * @returns {'within_budget'|'io_bound'|'shader_compile_bound'|'gpu_bound'|'cpu_bound'|null}
 */
export function normalizeDominantBottleneck(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  if (DOMINANT_BOTTLENECK_SET.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toLowerCase().replace(WS_OR_HYPHEN_RE, '_');
  if (!normalized || !DOMINANT_BOTTLENECK_SET.has(normalized)) {
    return null;
  }
  return normalized;
}

/**
 * Normalizes an AudioContext/mixer output state into one of:
 * `'active'`, `'suspended'`, or `'headless-drain'`.
 * Unknown or hostile values safely fall back to `'suspended'`.
 *
 * @param {unknown} raw
 * @returns {'active'|'suspended'|'headless-drain'}
 */
export function normalizeAudioOutputState(raw) {
  if (typeof raw !== 'string') {
    return AUDIO_OUTPUT_STATE.SUSPENDED;
  }
  if (Object.prototype.hasOwnProperty.call(AUDIO_OUTPUT_STATE_ALIASES, raw)) {
    return AUDIO_OUTPUT_STATE_ALIASES[raw];
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return AUDIO_OUTPUT_STATE.SUSPENDED;
  }
  return Object.prototype.hasOwnProperty.call(AUDIO_OUTPUT_STATE_ALIASES, normalized)
    ? AUDIO_OUTPUT_STATE_ALIASES[normalized]
    : AUDIO_OUTPUT_STATE.SUSPENDED;
}

/**
 * Normalizes a Wasm64 indirect-call dispatch mode into one of:
 * `'shard'`, `'table'`, or `'unknown'`.
 * Unknown or hostile values safely fall back to `'unknown'`.
 *
 * @param {unknown} raw
 * @returns {'shard'|'table'|'unknown'}
 */
export function normalizeIndirectDispatchMode(raw) {
  if (typeof raw !== 'string') {
    return INDIRECT_DISPATCH_MODE.UNKNOWN;
  }
  if (Object.prototype.hasOwnProperty.call(INDIRECT_DISPATCH_MODE_ALIASES, raw)) {
    return INDIRECT_DISPATCH_MODE_ALIASES[raw];
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return INDIRECT_DISPATCH_MODE.UNKNOWN;
  }
  return Object.prototype.hasOwnProperty.call(INDIRECT_DISPATCH_MODE_ALIASES, normalized)
    ? INDIRECT_DISPATCH_MODE_ALIASES[normalized]
    : INDIRECT_DISPATCH_MODE.UNKNOWN;
}

export function resolveFrameBudgetState(rate, bottleneck) {
  if (rate === null && bottleneck === null) {
    return '';
  }
  if (rate !== null && rate < 0.75) {
    return 'err';
  }
  if (
    (rate !== null && rate < 0.95) ||
    (bottleneck !== null && bottleneck !== DOMINANT_BOTTLENECK.WITHIN_BUDGET)
  ) {
    return 'warn';
  }
  return 'ok';
}

export function resolveMemoryState(usedMb, totalMb) {
  if (usedMb === null && totalMb === null) {
    return '';
  }
  if (usedMb !== null && usedMb >= 1024) {
    return 'warn';
  }
  return 'ok';
}

export function resolveIoMailboxState(lanes, rangeCacheHitRatePct = null) {
  if (lanes === null && rangeCacheHitRatePct === null) {
    return '';
  }
  if (lanes !== null) {
    return lanes > 1 ? 'ok' : 'warn';
  }
  return rangeCacheHitRatePct >= 50 ? 'ok' : 'info';
}

export function resolveOpfsWarmBootState(opfsHitRatePct, opfsHits, opfsWrites) {
  if (opfsHitRatePct !== null) {
    if (opfsHitRatePct >= 50) return 'ok';
    if (opfsHitRatePct > 0) return 'info';
    return 'warn';
  }
  if (opfsHits > 0 || opfsWrites > 0) {
    return 'info';
  }
  return '';
}

export function normalizeBootMilestone(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  if (BOOT_MILESTONE_INDEX.has(raw)) {
    return raw;
  }
  const normalized = raw.trim().toUpperCase();
  if (!normalized || !BOOT_MILESTONE_INDEX.has(normalized)) {
    return null;
  }
  return normalized;
}

export function defaultMilestoneProgressPct(stage) {
  const idx = BOOT_MILESTONE_INDEX.get(stage);
  if (idx === undefined) {
    return 0;
  }
  return Math.min(100, Math.round(((idx + 1) / CORE_BOOT_MILESTONES.length) * 100));
}

export function resolvePlayabilityState(bootStage) {
  if (bootStage === 'IN_GAME') return PLAYABILITY_STATE.IN_GAME;
  if (bootStage === 'MAIN_MENU') return PLAYABILITY_STATE.MAIN_MENU;
  if (bootStage === 'INTRO_VIDEO') return PLAYABILITY_STATE.INTRO_VIDEO;
  if (bootStage === 'START_SCREEN') return PLAYABILITY_STATE.START_SCREEN;
  if (bootStage === 'FIRST_VISIBLE_FRAME' || bootStage === 'FIRST_PRESENT') {
    return PLAYABILITY_STATE.FIRST_PRESENT;
  }
  return PLAYABILITY_STATE.BOOTING;
}

export function extractBootMilestoneFromText(raw) {
  if (typeof raw !== 'string' || raw.indexOf('_') === -1) {
    return null;
  }
  const text = raw.trim();
  if (!text || PROGRESS_LOG_FAILURE_RE.test(text)) {
    return null;
  }
  const statusMatch = BOOT_STATUS_MILESTONE_RE.exec(text);
  if (statusMatch) {
    const stage = normalizeBootMilestone(statusMatch[2]);
    if (stage) {
      const pct = toNonNegativeFiniteNumber(statusMatch[1], null);
      return {
        stage,
        progressPct: pct !== null ? Math.min(100, pct) : defaultMilestoneProgressPct(stage),
      };
    }
  }
  let highestStage = null;
  let highestIdx = -1;
  BOOT_MILESTONE_TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = BOOT_MILESTONE_TOKEN_RE.exec(text)) !== null) {
    const stage = normalizeBootMilestone(m[1]);
    if (stage) {
      const idx = BOOT_MILESTONE_INDEX.get(stage);
      if (idx > highestIdx) {
        highestIdx = idx;
        highestStage = stage;
      }
    }
  }
  if (!highestStage) {
    return null;
  }
  return {
    stage: highestStage,
    progressPct: defaultMilestoneProgressPct(highestStage),
  };
}

/**
 * Parses loader/session progress log labels emitted on `BroadcastChannel('game-progress')`
 * or `hud.appendLog(...)` to detect split-module layout announcements, individual
 * `guest_part_*.wasm` loads, runtime restarts, and Wasm64 runtime initialization.
 *
 * @param {unknown} raw
 * @returns {
 *   | { kind: 'layout', sideModuleCount: number }
 *   | { kind: 'module', moduleName: string }
 *   | { kind: 'runtime_initialized' }
 *   | { kind: 'runtime_starting' }
 *   | null
 * }
 */
export function parseSideModuleProgressLabel(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const text = raw.trim();
  if (!text) {
    return null;
  }

  const moduleMatch = SIDE_MODULE_LOAD_RE.exec(text);
  if (moduleMatch) {
    const rawName = moduleMatch[1] || moduleMatch[2] || '';
    const moduleName = sanitizeSideModuleName(rawName);
    if (moduleName) {
      return { kind: 'module', moduleName };
    }
    return null;
  }

  const layoutMatch = SIDE_MODULE_LAYOUT_RE.exec(text);
  if (layoutMatch) {
    return {
      kind: 'layout',
      sideModuleCount: toNonNegativeInt(layoutMatch[1], 0),
    };
  }

  if (!PROGRESS_LOG_FAILURE_RE.test(text)) {
    if (RUNTIME_INIT_RE.test(text) || POST_INIT_BOOT_STAGE_RE.test(text)) {
      return { kind: 'runtime_initialized' };
    }
  }

  if (RUNTIME_STARTING_RE.test(text)) {
    return { kind: 'runtime_starting' };
  }

  return null;
}

export function classifyGpuValidationErrorType(raw) {
  if (typeof raw !== 'string') {
    return null;
  }
  const normalized = raw.trim().toLowerCase();
  if (!normalized) {
    return null;
  }
  if (
    normalized === 'out-of-memory' ||
    normalized === 'out_of_memory' ||
    normalized === 'outofmemory' ||
    normalized === 'oom' ||
    normalized.includes('outofmemory') ||
    normalized.includes('out-of-memory') ||
    normalized.includes('out_of_memory')
  ) {
    return 'out-of-memory';
  }
  if (normalized === 'device-lost' || normalized === 'device_lost' || normalized.includes('lost')) {
    return 'device-lost';
  }
  if (normalized === 'internal' || normalized.includes('internal')) {
    return 'internal';
  }
  if (normalized === 'validation' || normalized.includes('validation')) {
    return 'validation';
  }
  return null;
}

export function normalizeValidationErrorType(record) {
  if (!record || typeof record !== 'object') {
    return 'validation';
  }
  const errObj = record.error && typeof record.error === 'object' ? record.error : null;
  return (
    classifyGpuValidationErrorType(record.type) ||
    classifyGpuValidationErrorType(record.errorType) ||
    classifyGpuValidationErrorType(record.category) ||
    classifyGpuValidationErrorType(record.name) ||
    classifyGpuValidationErrorType(record.constructor && record.constructor.name) ||
    (errObj &&
      (classifyGpuValidationErrorType(errObj.type) ||
        classifyGpuValidationErrorType(errObj.name) ||
        classifyGpuValidationErrorType(errObj.constructor && errObj.constructor.name))) ||
    'validation'
  );
}

export function normalizeValidationErrorRecord(
  record,
  fallbackSeq,
  maxMessageLength,
  nowFn = () => Date.now()
) {
  if (record === null || record === undefined) {
    return null;
  }

  const isObj = typeof record === 'object';
  const type = normalizeValidationErrorType(record);
  const message = sanitizeValidationErrorMessage(record, maxMessageLength);

  let seq = fallbackSeq;
  if (isObj && typeof record.seq === 'number' && Number.isFinite(record.seq) && record.seq > 0) {
    seq = Math.floor(record.seq);
  }

  let timestampMs;
  if (
    isObj &&
    typeof record.timestampMs === 'number' &&
    Number.isFinite(record.timestampMs) &&
    record.timestampMs >= 0
  ) {
    timestampMs = record.timestampMs;
  } else if (
    isObj &&
    typeof record.timestamp === 'number' &&
    Number.isFinite(record.timestamp) &&
    record.timestamp >= 0
  ) {
    timestampMs = record.timestamp;
  } else {
    const nowVal = typeof nowFn === 'function' ? nowFn() : Date.now();
    timestampMs = typeof nowVal === 'number' && Number.isFinite(nowVal) ? nowVal : Date.now();
  }

  const normalized = {
    seq,
    type,
    message,
    timestampMs,
  };

  if (isObj && typeof record.source === 'string' && record.source.trim().length > 0) {
    normalized.source = sanitizeValidationErrorMessage(record.source, 64);
  }

  return normalized;
}

/**
 * Deduplicates sanitized GPU validation errors grouped by `(type, message)` with
 * occurrence counts and first/last timestamps for clean diagnostic export.
 */
export function deduplicateValidationErrors(validationErrors) {
  const grouped = new Map();
  if (!Array.isArray(validationErrors)) {
    return [];
  }
  for (let i = 0; i < validationErrors.length; i += 1) {
    const entry = validationErrors[i];
    if (!entry) continue;
    const type = entry.type || 'validation';
    const message = entry.message || 'WebGPU validation error';
    const key = `${type}|${message}`;
    const ts =
      typeof entry.timestampMs === 'number' && Number.isFinite(entry.timestampMs)
        ? entry.timestampMs
        : null;
    const existing = grouped.get(key);
    if (!existing) {
      grouped.set(key, {
        type,
        message,
        occurrences: 1,
        firstSeenMs: ts,
        lastSeenMs: ts,
        source: entry.source || null,
      });
    } else {
      existing.occurrences += 1;
      if (ts !== null) {
        if (existing.firstSeenMs === null || ts < existing.firstSeenMs) {
          existing.firstSeenMs = ts;
        }
        if (existing.lastSeenMs === null || ts > existing.lastSeenMs) {
          existing.lastSeenMs = ts;
        }
      }
    }
  }
  return Array.from(grouped.values()).sort(
    (a, b) => b.occurrences - a.occurrences || a.message.localeCompare(b.message)
  );
}

/**
 * Builds a defensive summary of live WebGPU validation errors including total count,
 * bounded history size, latest sanitized error record/message, and formatted status text.
 */
export function buildValidationSummary(validationErrors, totalCount, maxHistory) {
  const list = Array.isArray(validationErrors) ? validationErrors : [];
  const count = totalCount;
  const historySize = list.length;
  const latest = historySize > 0 ? list[historySize - 1] : null;
  const latestMessage = latest ? latest.message : null;
  const hasErrors = count > 0;

  let statusText;
  if (!hasErrors) {
    statusText = '0 WebGPU validation errors';
  } else if (latestMessage) {
    statusText = `${count} WebGPU validation error${count === 1 ? '' : 's'}: ${latestMessage}`;
  } else {
    statusText = `${count} WebGPU validation error${count === 1 ? '' : 's'}`;
  }

  return {
    count,
    historySize,
    maxHistory,
    hasErrors,
    latestError: latest ? { ...latest } : null,
    latestMessage,
    errors: list.map((entry) => ({ ...entry })),
    statusText,
  };
}

export function createInitialGpuTelemetry() {
  return {
    realPackDrawCount: 0,
    fallbackDrawCount: 0,
    presentCount: 0,
    unboundBindGroupCount: 0,
    skippedDrawCount: 0,
    validationErrorCount: 0,
    onePercentLowFps: null,
    p99FrameMs: null,
    zeroCopyUploads: null,
    gpuAdapter: null,
    blackLoadingMs: null,
    firstVisibleFrameMs: null,
    loadingAssets: false,
    rangedShaderReady: null,
    rangedShaderFetches: null,
    rangedShaderErrors: null,
    asyncShaderPendingCount: null,
    rangedPackActive: null,
    swapchainFormat: null,
    swapchainColorMode: null,
    toneMapMode: null,
    isHdrStream: false,
    toneMapActive: false,
    applySrgbEncode: null,
    updatedAtMs: null,
  };
}

export function createInitialAudioTelemetry() {
  return {
    outputState: AUDIO_OUTPUT_STATE.SUSPENDED,
    framesDrained: 0,
    underruns: 0,
    overruns: 0,
    guestRingAttached: false,
    guestFramesDrained: 0,
    guestUnderruns: 0,
    guestPeakLevel: 0,
    updatedAtMs: null,
  };
}

export function createInitialPthreadTelemetry() {
  return {
    pthreadSpawnedCount: 0,
    pthreadActiveCount: 0,
    pthreadPeakCount: 0,
    pthreadLoadQueueDepth: 0,
    indirectDispatch: INDIRECT_DISPATCH_MODE.UNKNOWN,
    updatedAtMs: null,
  };
}

export function createInitialFrameBudgetTelemetry() {
  return {
    fps30ComplianceRate: null,
    dominantBottleneck: null,
    frameJitterMs: null,
    updatedAtMs: null,
  };
}

export function createInitialMemoryTelemetry() {
  return {
    jsHeapUsedMb: null,
    jsHeapTotalMb: null,
    liveBufferBytes: null,
    liveTextureBytes: null,
    peakBufferBytes: null,
    peakTextureBytes: null,
    stagingPoolBytes: null,
    totalLiveGpuBytes: null,
    vramBytes: null,
    wasmLinearMemoryBytes: null,
    updatedAtMs: null,
  };
}

export function createInitialIoTelemetry() {
  return {
    mailboxLanes: null,
    activeMailboxLanes: null,
    peakMailboxLanes: null,
    rangeCacheHitRatePct: null,
    updatedAtMs: null,
  };
}

export function createInitialOpfsTelemetry() {
  return {
    opfsHits: 0,
    opfsMisses: 0,
    opfsWrites: 0,
    opfsInvalidations: 0,
    bytesFromOpfs: 0,
    bytesFromNetwork: 0,
    opfsHitRatePct: null,
    updatedAtMs: null,
  };
}

export function createInitialBootMilestoneTimings() {
  return {
    firstPresentMs: null,
    firstVisibleFrameMs: null,
    bootToStartScreenMs: null,
    bootToIntroVideoMs: null,
    bootToMainMenuMs: null,
    bootToInGameMs: null,
  };
}

/**
 * Creates a standalone HUD playability/telemetry state bag matching the fields
 * operated on by the state reducers in this module. Useful for standalone tests
 * and headless diagnostic tools.
 *
 * @param {{ now?: () => number, bootMode?: string|null }} [options]
 */
export function createHudPlayabilityState(options = {}) {
  const now = typeof options.now === 'function' ? options.now : () => Date.now();
  return {
    _now: now,
    _hasCustomNow: typeof options.now === 'function',
    _explicitBootMode:
      typeof options.bootMode === 'string' && options.bootMode.trim().length > 0
        ? normalizeBootMode(options.bootMode)
        : null,
    _visible: true,
    _scriptedInputPreset: null,
    _sideModuleCount: 0,
    _sideModuleTotalKnown: false,
    _loadedSideModuleCount: 0,
    _loadedSideModuleNames: [],
    _currentSideModule: null,
    _runtimeInitialized: false,
    _liveFramesPresented: 0,
    _liveFps: 0,
    _fpsSamples: [],
    _bootStage: null,
    _bootStageIndex: -1,
    _bootProgressPct: 0,
    _bootReadyForSplash: false,
    _bootElapsedMs: null,
    _bootMilestoneTimings: createInitialBootMilestoneTimings(),
    _lastPushedBootStage: null,
    _lastPushedProgressPct: -1,
    _lastConciseHudStatus: null,
    _validationErrors: [],
    _validationErrorCount: 0,
    _validationErrorSeq: 0,
    _gpuTelemetry: createInitialGpuTelemetry(),
    _lastRawGpuAdapter: undefined,
    _audioTelemetry: createInitialAudioTelemetry(),
    _pthreadTelemetry: createInitialPthreadTelemetry(),
    _frameBudgetTelemetry: createInitialFrameBudgetTelemetry(),
    _memoryTelemetry: createInitialMemoryTelemetry(),
    _ioTelemetry: createInitialIoTelemetry(),
    _opfsTelemetry: createInitialOpfsTelemetry(),
    _explicitOpfsHitRatePct: null,
    _hasGpuTelemetry: false,
    _hasAudioTelemetry: false,
    _hasGuestAudioTelemetry: false,
    _hasPthreadTelemetry: false,
    _hasFrameBudgetTelemetry: false,
    _hasMemoryTelemetry: false,
    _hasIoTelemetry: false,
    _hasOpfsTelemetry: false,
  };
}

export function recordLiveFramesState(state, frameCount, opts = {}) {
  const parsedFrames = toNonNegativeInt(frameCount, null);
  const explicitFps = toNonNegativeFiniteNumber(opts.fps, null);
  let framesChanged = false;
  let fpsChanged = false;

  if (explicitFps !== null && explicitFps > 0) {
    const roundedExplicit = Math.round(explicitFps * 10) / 10;
    if (roundedExplicit !== state._liveFps) {
      state._liveFps = roundedExplicit;
      fpsChanged = true;
    }
  }

  if (parsedFrames === null) {
    return { framesChanged, fpsChanged };
  }

  const effectiveFrames = opts.allowReset
    ? parsedFrames
    : Math.max(state._liveFramesPresented, parsedFrames);
  const deltaFrames = effectiveFrames - state._liveFramesPresented;
  if (effectiveFrames !== state._liveFramesPresented) {
    state._liveFramesPresented = effectiveFrames;
    framesChanged = true;
  }
  if (effectiveFrames > state._gpuTelemetry.presentCount) {
    state._gpuTelemetry.presentCount = effectiveFrames;
  }

  if (opts.allowReset && effectiveFrames === 0) {
    state._fpsSamples = [];
    if (state._liveFps !== 0) {
      state._liveFps = 0;
      fpsChanged = true;
    }
    return { framesChanged, fpsChanged };
  }

  if (deltaFrames > 0 || (effectiveFrames > 0 && state._fpsSamples.length === 0)) {
    const nowMs = getSafeNowMs(state);
    const rawExplicitTs = toNonNegativeFiniteNumber(opts.timestampMs, null);
    let ts = nowMs;
    if (rawExplicitTs !== null) {
      if (!state._hasCustomNow) {
        ts = rawExplicitTs;
      } else if (
        state._fpsSamples.length > 0 &&
        nowMs === state._fpsSamples[state._fpsSamples.length - 1].timestampMs &&
        rawExplicitTs > state._fpsSamples[state._fpsSamples.length - 1].timestampMs
      ) {
        ts = rawExplicitTs;
      }
    }

    if (state._fpsSamples.length === 0) {
      state._fpsSamples.push({ frames: effectiveFrames, timestampMs: ts });
    } else {
      const last = state._fpsSamples[state._fpsSamples.length - 1];
      if (ts < last.timestampMs || ts - last.timestampMs > MAX_FPS_CLOCK_JUMP_MS) {
        state._fpsSamples = [{ frames: effectiveFrames, timestampMs: ts }];
      } else if (ts === last.timestampMs) {
        last.frames = Math.max(last.frames, effectiveFrames);
      } else {
        state._fpsSamples.push({ frames: effectiveFrames, timestampMs: ts });
        while (
          state._fpsSamples.length > 2 &&
          (state._fpsSamples.length > MAX_FPS_SAMPLES ||
            ts - state._fpsSamples[1].timestampMs > FPS_WINDOW_MS)
        ) {
          state._fpsSamples.shift();
        }
      }
    }

    if (explicitFps === null || explicitFps <= 0) {
      const oldest = state._fpsSamples[0];
      const newest = state._fpsSamples[state._fpsSamples.length - 1];
      const dtMs = newest.timestampMs - oldest.timestampMs;
      const df = newest.frames - oldest.frames;
      if (dtMs > 0 && df > 0) {
        const computed = (df * 1000) / dtMs;
        if (Number.isFinite(computed) && computed > 0) {
          const rounded = Math.round(computed * 10) / 10;
          if (rounded !== state._liveFps) {
            state._liveFps = rounded;
            fpsChanged = true;
          }
        }
      }
    }
  }

  return { framesChanged, fpsChanged };
}

export function applyBootStageState(state, input, opts = {}) {
  if (input === null || input === undefined) {
    return false;
  }
  let rawStage = null;
  let rawPct = null;
  let rawReady = null;
  let rawElapsed = null;

  if (typeof input === 'string') {
    rawStage = input;
  } else if (isPlainObject(input)) {
    rawStage = safeGet(input, 'stage') ?? safeGet(input, 'milestone') ?? null;
    const pctField = safeGet(input, 'progressPct');
    if (pctField !== undefined && pctField !== null) {
      rawPct = toNonNegativeFiniteNumber(pctField, null);
    } else {
      const reached = toNonNegativeFiniteNumber(safeGet(input, 'milestonesReached'), null);
      const total = toNonNegativeFiniteNumber(safeGet(input, 'totalMilestones'), null);
      if (reached !== null && total !== null && total > 0) {
        rawPct = Math.min(100, (reached / total) * 100);
      }
    }
    const readyField = safeGet(input, 'readyForSplash');
    if (typeof readyField === 'boolean') {
      rawReady = readyField;
    }
    const elapsedField = safeGet(input, 'elapsedMs');
    if (elapsedField !== undefined && elapsedField !== null) {
      rawElapsed = toNonNegativeFiniteNumber(elapsedField, null);
    }
  } else {
    return false;
  }

  const milestone = normalizeBootMilestone(rawStage);
  if (!milestone) {
    if (rawReady === true) {
      return applyBootStageState(
        state,
        { stage: 'FIRST_PRESENT', progressPct: 100, readyForSplash: true, elapsedMs: rawElapsed },
        opts
      );
    }
    return false;
  }

  const nextIdx = BOOT_MILESTONE_INDEX.get(milestone);
  if (!opts.allowReset && nextIdx < state._bootStageIndex) {
    return false;
  }

  let changed = false;
  if (milestone !== state._bootStage) {
    state._bootStage = milestone;
    state._bootStageIndex = nextIdx;
    changed = true;
  }

  const computedPct =
    rawPct !== null ? Math.min(100, rawPct) : defaultMilestoneProgressPct(milestone);
  if (opts.allowReset || computedPct > state._bootProgressPct || changed) {
    const nextPct = opts.allowReset ? computedPct : Math.max(state._bootProgressPct, computedPct);
    if (nextPct !== state._bootProgressPct) {
      state._bootProgressPct = nextPct;
      changed = true;
    }
  }

  const nextReady =
    milestone === 'FIRST_PRESENT' ||
    POST_PRESENT_BOOT_MILESTONE_SET.has(milestone) ||
    rawReady === true;
  if (nextReady && !state._bootReadyForSplash) {
    state._bootReadyForSplash = true;
    if (state._bootProgressPct < 100) {
      state._bootProgressPct = 100;
    }
    changed = true;
  }

  if (rawElapsed !== null && rawElapsed !== state._bootElapsedMs) {
    state._bootElapsedMs = rawElapsed;
  }

  if (isPlainObject(input)) {
    for (let i = 0; i < BOOT_MILESTONE_TIMING_KEYS.length; i += 1) {
      const tKey = BOOT_MILESTONE_TIMING_KEYS[i];
      const rawTiming = safeGet(input, tKey);
      if (rawTiming !== undefined && rawTiming !== null) {
        const parsedTiming = toNonNegativeFiniteNumber(rawTiming, null);
        if (parsedTiming !== null && state._bootMilestoneTimings[tKey] !== parsedTiming) {
          state._bootMilestoneTimings[tKey] = parsedTiming;
          changed = true;
        }
      }
    }
  }
  if (rawElapsed !== null) {
    if (milestone === 'FIRST_PRESENT' && state._bootMilestoneTimings.firstPresentMs === null) {
      state._bootMilestoneTimings.firstPresentMs = rawElapsed;
    } else if (
      milestone === 'FIRST_VISIBLE_FRAME' &&
      state._bootMilestoneTimings.firstVisibleFrameMs === null
    ) {
      state._bootMilestoneTimings.firstVisibleFrameMs = rawElapsed;
    } else if (
      milestone === 'START_SCREEN' &&
      state._bootMilestoneTimings.bootToStartScreenMs === null
    ) {
      state._bootMilestoneTimings.bootToStartScreenMs = rawElapsed;
    } else if (
      milestone === 'INTRO_VIDEO' &&
      state._bootMilestoneTimings.bootToIntroVideoMs === null
    ) {
      state._bootMilestoneTimings.bootToIntroVideoMs = rawElapsed;
    } else if (
      milestone === 'MAIN_MENU' &&
      state._bootMilestoneTimings.bootToMainMenuMs === null
    ) {
      state._bootMilestoneTimings.bootToMainMenuMs = rawElapsed;
    } else if (milestone === 'IN_GAME' && state._bootMilestoneTimings.bootToInGameMs === null) {
      state._bootMilestoneTimings.bootToInGameMs = rawElapsed;
    }
  }

  if (POST_INIT_BOOT_STAGES.has(milestone) && !isSmokeSessionOrMode(state)) {
    state._runtimeInitialized = true;
    if (state._sideModuleCount > 0 && state._loadedSideModuleCount < state._sideModuleCount) {
      state._loadedSideModuleCount = state._sideModuleCount;
      changed = true;
    }
  }

  return changed;
}

export function applyMemoryTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;

  const rawUsedMb = pickTelemetryField(primary, secondary, MEM_USED_MB_KEYS);
  if (rawUsedMb !== undefined) {
    state._memoryTelemetry.jsHeapUsedMb = toNonNegativeFiniteNumber(rawUsedMb, null);
    touched = true;
  } else {
    const rawUsedBytes = pickTelemetryField(primary, secondary, MEM_USED_BYTES_KEYS);
    if (rawUsedBytes !== undefined) {
      const bytes = toNonNegativeFiniteNumber(rawUsedBytes, null);
      state._memoryTelemetry.jsHeapUsedMb =
        bytes !== null ? Math.round((bytes / BYTES_PER_MIB) * 100) / 100 : null;
      touched = true;
    }
  }

  const rawTotalMb = pickTelemetryField(primary, secondary, MEM_TOTAL_MB_KEYS);
  if (rawTotalMb !== undefined) {
    state._memoryTelemetry.jsHeapTotalMb = toNonNegativeFiniteNumber(rawTotalMb, null);
    touched = true;
  } else {
    const rawTotalBytes = pickTelemetryField(primary, secondary, MEM_TOTAL_BYTES_KEYS);
    if (rawTotalBytes !== undefined) {
      const bytes = toNonNegativeFiniteNumber(rawTotalBytes, null);
      state._memoryTelemetry.jsHeapTotalMb =
        bytes !== null ? Math.round((bytes / BYTES_PER_MIB) * 100) / 100 : null;
      touched = true;
    }
  }

  const gpuMemSub =
    (isPlainObject(safeGet(primary, 'gpuMemory')) && safeGet(primary, 'gpuMemory')) ||
    (isPlainObject(safeGet(primary, 'gpu_memory')) && safeGet(primary, 'gpu_memory')) ||
    (secondary && isPlainObject(safeGet(secondary, 'gpuMemory')) && safeGet(secondary, 'gpuMemory')) ||
    null;
  const memPrimary = gpuMemSub || primary;
  const memSecondary = gpuMemSub ? primary : secondary;

  let sawExplicitTotalLive = false;
  for (let i = 0; i < GPU_MEMORY_BYTE_FIELDS.length; i += 1) {
    const prop = GPU_MEMORY_BYTE_FIELDS[i][0];
    const keys = GPU_MEMORY_BYTE_FIELDS[i][1];
    const raw = pickTelemetryField(memPrimary, memSecondary, keys);
    if (raw !== undefined) {
      state._memoryTelemetry[prop] = raw === null ? null : toNonNegativeInt(raw, null);
      if (prop === 'totalLiveGpuBytes') {
        sawExplicitTotalLive = true;
      }
      touched = true;
    }
  }

  if (
    !sawExplicitTotalLive &&
    (state._memoryTelemetry.liveBufferBytes !== null ||
      state._memoryTelemetry.liveTextureBytes !== null)
  ) {
    state._memoryTelemetry.totalLiveGpuBytes =
      (state._memoryTelemetry.liveBufferBytes || 0) +
      (state._memoryTelemetry.liveTextureBytes || 0);
  }

  if (touched) {
    state._hasMemoryTelemetry =
      state._memoryTelemetry.jsHeapUsedMb !== null ||
      state._memoryTelemetry.jsHeapTotalMb !== null ||
      state._memoryTelemetry.liveBufferBytes !== null ||
      state._memoryTelemetry.liveTextureBytes !== null ||
      state._memoryTelemetry.peakBufferBytes !== null ||
      state._memoryTelemetry.peakTextureBytes !== null ||
      state._memoryTelemetry.totalLiveGpuBytes !== null ||
      state._memoryTelemetry.vramBytes !== null ||
      state._memoryTelemetry.wasmLinearMemoryBytes !== null;
    state._memoryTelemetry.updatedAtMs = getSafeNowMs(state);
  }
  return touched;
}

export function applyGpuTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;

  const realPack = pickTelemetryField(primary, secondary, GPU_REAL_PACK_KEYS);
  if (realPack !== undefined) {
    state._gpuTelemetry.realPackDrawCount = toNonNegativeInt(realPack, 0);
    touched = true;
  }

  const fallback = pickTelemetryField(primary, secondary, GPU_FALLBACK_KEYS);
  if (fallback !== undefined) {
    state._gpuTelemetry.fallbackDrawCount = toNonNegativeInt(fallback, 0);
    touched = true;
  }

  const present = pickTelemetryField(primary, secondary, GPU_PRESENT_KEYS);
  const explicitFps = pickTelemetryField(primary, secondary, GPU_FPS_KEYS);
  const explicitTs = pickTelemetryField(primary, secondary, GPU_TIMESTAMP_KEYS);
  if (present !== undefined) {
    const parsedPresent = toNonNegativeInt(present, 0);
    state._gpuTelemetry.presentCount = parsedPresent;
    recordLiveFramesState(state, parsedPresent, {
      fps: explicitFps,
      timestampMs: explicitTs,
    });
    touched = true;
  } else if (explicitFps !== undefined) {
    const { fpsChanged } = recordLiveFramesState(state, null, { fps: explicitFps });
    if (fpsChanged) {
      touched = true;
    }
  }

  const unbound = pickTelemetryField(primary, secondary, GPU_UNBOUND_KEYS);
  if (unbound !== undefined) {
    state._gpuTelemetry.unboundBindGroupCount = toNonNegativeInt(unbound, 0);
    touched = true;
  }

  const skipped = pickTelemetryField(primary, secondary, GPU_SKIPPED_KEYS);
  if (skipped !== undefined) {
    state._gpuTelemetry.skippedDrawCount = toNonNegativeInt(skipped, 0);
    touched = true;
  }

  const validationErrs = pickTelemetryField(primary, secondary, GPU_VALIDATION_ERR_KEYS);
  if (validationErrs !== undefined) {
    const sanitizedValErrs = toNonNegativeInt(validationErrs, 0);
    state._gpuTelemetry.validationErrorCount = sanitizedValErrs;
    if (sanitizedValErrs > state._validationErrorCount) {
      state._validationErrorCount = sanitizedValErrs;
    } else if (
      sanitizedValErrs === 0 &&
      state._validationErrors.length === 0 &&
      state._validationErrorCount > 0
    ) {
      state._validationErrorCount = 0;
      state._lastConciseHudStatus = null;
    }
    touched = true;
  }

  const rawOnePercentLow = pickTelemetryField(primary, secondary, GPU_ONE_PCT_LOW_KEYS);
  if (rawOnePercentLow !== undefined) {
    state._gpuTelemetry.onePercentLowFps = toNonNegativeFiniteNumber(rawOnePercentLow, null);
    touched = true;
  }

  const rawDirectP99 = pickTelemetryField(primary, secondary, GPU_DIRECT_P99_KEYS);
  if (rawDirectP99 !== undefined) {
    state._gpuTelemetry.p99FrameMs = toNonNegativeFiniteNumber(rawDirectP99, null);
    touched = true;
  } else {
    const rawPerfP99 = pickTelemetryField(primary, secondary, GPU_PERF_P99_KEYS);
    if (rawPerfP99 !== undefined) {
      const parsedPerfP99 = toNonNegativeFiniteNumber(rawPerfP99, null);
      if (parsedPerfP99 !== null && parsedPerfP99 > 0) {
        state._gpuTelemetry.p99FrameMs = parsedPerfP99;
        touched = true;
      }
    }
  }

  const rawZeroCopy = pickTelemetryField(primary, secondary, GPU_ZERO_COPY_KEYS);
  if (rawZeroCopy !== undefined) {
    state._gpuTelemetry.zeroCopyUploads = toNonNegativeInt(rawZeroCopy, null);
    touched = true;
  }

  const rawShaderReady = pickTelemetryField(primary, secondary, GPU_SHADER_READY_KEYS);
  if (rawShaderReady !== undefined) {
    state._gpuTelemetry.rangedShaderReady =
      rawShaderReady === null ? null : toNonNegativeInt(rawShaderReady, null);
    touched = true;
  }

  const rawShaderFetches = pickTelemetryField(primary, secondary, GPU_SHADER_FETCHES_KEYS);
  if (rawShaderFetches !== undefined) {
    state._gpuTelemetry.rangedShaderFetches =
      rawShaderFetches === null ? null : toNonNegativeInt(rawShaderFetches, null);
    touched = true;
  }

  const rawShaderErrors = pickTelemetryField(primary, secondary, GPU_SHADER_ERRORS_KEYS);
  if (rawShaderErrors !== undefined) {
    state._gpuTelemetry.rangedShaderErrors =
      rawShaderErrors === null ? null : toNonNegativeInt(rawShaderErrors, null);
    touched = true;
  }

  const rawShaderPending = pickTelemetryField(primary, secondary, GPU_SHADER_PENDING_KEYS);
  if (rawShaderPending !== undefined) {
    state._gpuTelemetry.asyncShaderPendingCount =
      rawShaderPending === null ? null : toNonNegativeInt(rawShaderPending, null);
    touched = true;
  }

  const rawRangedActive = pickTelemetryField(primary, secondary, GPU_RANGED_ACTIVE_KEYS);
  if (rawRangedActive !== undefined) {
    state._gpuTelemetry.rangedPackActive =
      rawRangedActive === null ? null : Boolean(rawRangedActive);
    touched = true;
  }

  const rawSwapFormat = pickTelemetryField(primary, secondary, GPU_SWAP_FORMAT_KEYS);
  if (rawSwapFormat !== undefined) {
    state._gpuTelemetry.swapchainFormat = sanitizeSwapchainFormatToken(rawSwapFormat);
    touched = true;
  }

  const rawToneMap = pickTelemetryField(primary, secondary, GPU_TONE_MAP_KEYS);
  if (rawToneMap !== undefined) {
    state._gpuTelemetry.toneMapMode = sanitizeToneMapModeToken(rawToneMap);
    touched = true;
  }

  const rawIsHdr = pickTelemetryField(primary, secondary, GPU_IS_HDR_KEYS);
  if (rawIsHdr !== undefined) {
    state._gpuTelemetry.isHdrStream = Boolean(rawIsHdr);
    touched = true;
  }

  const rawToneActive = pickTelemetryField(primary, secondary, GPU_TONE_ACTIVE_KEYS);
  if (rawToneActive !== undefined) {
    state._gpuTelemetry.toneMapActive = Boolean(rawToneActive);
    touched = true;
  }

  const rawApplySrgb = pickTelemetryField(primary, secondary, GPU_APPLY_SRGB_KEYS);
  if (rawApplySrgb !== undefined) {
    state._gpuTelemetry.applySrgbEncode =
      typeof rawApplySrgb === 'boolean' ? rawApplySrgb : null;
    touched = true;
  }

  const rawColorMode = pickTelemetryField(primary, secondary, GPU_COLOR_MODE_KEYS);
  if (rawColorMode !== undefined) {
    state._gpuTelemetry.swapchainColorMode =
      rawColorMode === null
        ? null
        : normalizeSwapchainColorMode(rawColorMode, state._gpuTelemetry);
    touched = true;
  } else if (
    rawSwapFormat !== undefined ||
    rawToneMap !== undefined ||
    rawIsHdr !== undefined ||
    rawToneActive !== undefined ||
    rawApplySrgb !== undefined
  ) {
    const derivedColorMode = normalizeSwapchainColorMode(null, state._gpuTelemetry);
    if (derivedColorMode !== null) {
      state._gpuTelemetry.swapchainColorMode = derivedColorMode;
    }
  }

  const nestedGpuMemory =
    (isPlainObject(safeGet(primary, 'gpuMemory')) && safeGet(primary, 'gpuMemory')) ||
    (isPlainObject(safeGet(primary, 'gpu_memory')) && safeGet(primary, 'gpu_memory')) ||
    null;
  if (nestedGpuMemory) {
    if (applyMemoryTelemetryState(state, nestedGpuMemory, primary)) {
      touched = true;
    }
  } else if (hasAnyDefinedKey(primary, MEMORY_TELEMETRY_FIELD_KEYS)) {
    if (applyMemoryTelemetryState(state, primary)) {
      touched = true;
    }
  }

  const rawGpuAdapter = pickTelemetryField(primary, secondary, GPU_ADAPTER_KEYS);
  if (rawGpuAdapter !== undefined) {
    if (typeof rawGpuAdapter !== 'string' || rawGpuAdapter !== state._lastRawGpuAdapter) {
      state._gpuTelemetry.gpuAdapter = sanitizeGpuAdapterLabel(rawGpuAdapter);
      state._lastRawGpuAdapter = typeof rawGpuAdapter === 'string' ? rawGpuAdapter : undefined;
    }
    touched = true;
  }

  const rawBlackLoadingMs = pickTelemetryField(primary, secondary, GPU_BLACK_LOADING_KEYS);
  if (rawBlackLoadingMs !== undefined) {
    state._gpuTelemetry.blackLoadingMs = toNonNegativeFiniteNumber(rawBlackLoadingMs, null);
    touched = true;
  }

  const rawFirstVisibleFrameMs = pickTelemetryField(primary, secondary, GPU_FIRST_VISIBLE_KEYS);
  if (rawFirstVisibleFrameMs !== undefined) {
    state._gpuTelemetry.firstVisibleFrameMs = toNonNegativeFiniteNumber(
      rawFirstVisibleFrameMs,
      null
    );
    touched = true;
  }

  const rawLoadingAssets = pickTelemetryField(primary, secondary, GPU_LOADING_ASSETS_KEYS);
  if (rawLoadingAssets !== undefined) {
    state._gpuTelemetry.loadingAssets = rawLoadingAssets === true;
    touched = true;
  } else if (
    rawFirstVisibleFrameMs !== undefined &&
    state._gpuTelemetry.firstVisibleFrameMs !== null
  ) {
    state._gpuTelemetry.loadingAssets = false;
  }

  if (touched) {
    state._hasGpuTelemetry = true;
    state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
  }
  return touched;
}

export function applyAudioTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;
  let guestTouched = false;

  const outputState = pickTelemetryField(primary, secondary, AUDIO_OUTPUT_KEYS);
  if (outputState !== undefined) {
    state._audioTelemetry.outputState = normalizeAudioOutputState(outputState);
    touched = true;
  }

  const framesDrained = pickTelemetryField(primary, secondary, AUDIO_DRAINED_KEYS);
  if (framesDrained !== undefined) {
    state._audioTelemetry.framesDrained = toNonNegativeInt(framesDrained, 0);
    touched = true;
  }

  const underruns = pickTelemetryField(primary, secondary, AUDIO_UNDERRUNS_KEYS);
  if (underruns !== undefined) {
    state._audioTelemetry.underruns = toNonNegativeInt(underruns, 0);
    touched = true;
  }

  const overruns = pickTelemetryField(primary, secondary, AUDIO_OVERRUNS_KEYS);
  if (overruns !== undefined) {
    state._audioTelemetry.overruns = toNonNegativeInt(overruns, 0);
    touched = true;
  }

  const guestRingAttached = pickTelemetryField(primary, secondary, AUDIO_GUEST_RING_KEYS);
  if (guestRingAttached !== undefined) {
    state._audioTelemetry.guestRingAttached = guestRingAttached === true;
    guestTouched = true;
    touched = true;
  }

  const guestFramesDrained = pickTelemetryField(primary, secondary, AUDIO_GUEST_DRAINED_KEYS);
  if (guestFramesDrained !== undefined) {
    state._audioTelemetry.guestFramesDrained = toNonNegativeInt(guestFramesDrained, 0);
    guestTouched = true;
    touched = true;
  }

  const guestUnderruns = pickTelemetryField(primary, secondary, AUDIO_GUEST_UNDERRUNS_KEYS);
  if (guestUnderruns !== undefined) {
    state._audioTelemetry.guestUnderruns = toNonNegativeInt(guestUnderruns, 0);
    guestTouched = true;
    touched = true;
  }

  const guestPeakLevel = pickTelemetryField(primary, secondary, AUDIO_GUEST_PEAK_KEYS);
  if (guestPeakLevel !== undefined) {
    state._audioTelemetry.guestPeakLevel = toUnitIntervalNumber(guestPeakLevel, 0);
    guestTouched = true;
    touched = true;
  }

  if (guestTouched) {
    state._hasGuestAudioTelemetry = true;
  }
  if (touched) {
    state._hasAudioTelemetry = true;
    state._audioTelemetry.updatedAtMs = getSafeNowMs(state);
  }
  return touched;
}

export function applyPthreadTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;

  const spawned = pickTelemetryField(primary, secondary, PTHREAD_SPAWNED_KEYS);
  if (spawned !== undefined) {
    state._pthreadTelemetry.pthreadSpawnedCount = toNonNegativeInt(spawned, 0);
    touched = true;
  }

  const active = pickTelemetryField(primary, secondary, PTHREAD_ACTIVE_KEYS);
  if (active !== undefined) {
    state._pthreadTelemetry.pthreadActiveCount = toNonNegativeInt(active, 0);
    touched = true;
  }

  const peak = pickTelemetryField(primary, secondary, PTHREAD_PEAK_KEYS);
  if (peak !== undefined) {
    const sanitizedPeak = toNonNegativeInt(peak, 0);
    state._pthreadTelemetry.pthreadPeakCount = Math.max(
      state._pthreadTelemetry.pthreadPeakCount,
      sanitizedPeak,
      state._pthreadTelemetry.pthreadActiveCount
    );
    touched = true;
  } else if (active !== undefined) {
    state._pthreadTelemetry.pthreadPeakCount = Math.max(
      state._pthreadTelemetry.pthreadPeakCount,
      state._pthreadTelemetry.pthreadActiveCount
    );
  }

  const queueDepth = pickTelemetryField(primary, secondary, PTHREAD_QUEUE_KEYS);
  if (queueDepth !== undefined) {
    state._pthreadTelemetry.pthreadLoadQueueDepth = toNonNegativeInt(queueDepth, 0);
    touched = true;
  }

  const dispatch = pickTelemetryField(primary, secondary, PTHREAD_DISPATCH_KEYS);
  if (dispatch !== undefined) {
    state._pthreadTelemetry.indirectDispatch = normalizeIndirectDispatchMode(dispatch);
    touched = true;
  }

  if (touched) {
    state._hasPthreadTelemetry = true;
    state._pthreadTelemetry.updatedAtMs = getSafeNowMs(state);
  }
  return touched;
}

export function applyFrameBudgetTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;

  const rawRate = pickTelemetryField(primary, secondary, FB_RATE_KEYS);
  if (rawRate !== undefined) {
    state._frameBudgetTelemetry.fps30ComplianceRate = sanitizeFps30ComplianceRate(rawRate);
    touched = true;
  }

  const rawBottleneck = pickTelemetryField(primary, secondary, FB_BOTTLENECK_KEYS);
  if (rawBottleneck !== undefined) {
    state._frameBudgetTelemetry.dominantBottleneck = normalizeDominantBottleneck(rawBottleneck);
    touched = true;
  }

  const rawJitter = pickTelemetryField(primary, secondary, FB_JITTER_KEYS);
  if (rawJitter !== undefined) {
    state._frameBudgetTelemetry.frameJitterMs = toNonNegativeFiniteNumber(rawJitter, null);
    touched = true;
  }

  if (touched) {
    state._hasFrameBudgetTelemetry =
      state._frameBudgetTelemetry.fps30ComplianceRate !== null ||
      state._frameBudgetTelemetry.dominantBottleneck !== null ||
      state._frameBudgetTelemetry.frameJitterMs !== null;
    state._frameBudgetTelemetry.updatedAtMs = getSafeNowMs(state);
  }
  return touched;
}

export function applyIoTelemetryState(state, input, outer = null, opts = {}) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;

  const laneKeys = opts.allowLanesAlias ? IO_LANE_ALIAS_KEYS : IO_LANE_KEYS;

  const rawLanes = pickTelemetryField(primary, secondary, laneKeys);
  if (rawLanes !== undefined) {
    state._ioTelemetry.mailboxLanes = sanitizeMailboxLanes(rawLanes);
    touched = true;
  }

  const activeKeys = opts.allowLanesAlias ? IO_ACTIVE_ALIAS_KEYS : IO_ACTIVE_KEYS;
  const rawActive = pickTelemetryField(primary, secondary, activeKeys);
  if (rawActive !== undefined) {
    state._ioTelemetry.activeMailboxLanes = toNonNegativeInt(rawActive, null);
    touched = true;
  }

  const peakKeys = opts.allowLanesAlias ? IO_PEAK_ALIAS_KEYS : IO_PEAK_KEYS;
  const rawPeak = pickTelemetryField(primary, secondary, peakKeys);
  if (rawPeak !== undefined) {
    state._ioTelemetry.peakMailboxLanes = toNonNegativeInt(rawPeak, null);
    touched = true;
  } else if (rawActive !== undefined && state._ioTelemetry.activeMailboxLanes !== null) {
    state._ioTelemetry.peakMailboxLanes = Math.max(
      state._ioTelemetry.peakMailboxLanes ?? 0,
      state._ioTelemetry.activeMailboxLanes
    );
  }

  const rawHitPct = pickTelemetryField(primary, secondary, IO_HIT_PCT_KEYS);
  if (rawHitPct !== undefined) {
    state._ioTelemetry.rangeCacheHitRatePct = sanitizePercentage(rawHitPct, false);
    touched = true;
  } else {
    const rawHitRatio = pickTelemetryField(primary, secondary, IO_HIT_RATIO_KEYS);
    if (rawHitRatio !== undefined) {
      state._ioTelemetry.rangeCacheHitRatePct = sanitizePercentage(rawHitRatio, true);
      touched = true;
    }
  }

  if (!touched) {
    return false;
  }
  state._hasIoTelemetry =
    state._ioTelemetry.mailboxLanes !== null ||
    state._ioTelemetry.activeMailboxLanes !== null ||
    state._ioTelemetry.peakMailboxLanes !== null ||
    state._ioTelemetry.rangeCacheHitRatePct !== null;
  state._ioTelemetry.updatedAtMs = getSafeNowMs(state);
  return true;
}

export function applyOpfsTelemetryState(state, input, outer = null) {
  if (!isPlainObject(input)) {
    return false;
  }
  const nestedStats = safeGet(input, 'stats');
  const primary = isPlainObject(nestedStats) ? nestedStats : input;
  const secondary = primary === input ? outer : input;

  let touched = false;
  let countsTouched = false;

  const rawHits = pickTelemetryField(primary, secondary, OPFS_HITS_KEYS);
  if (rawHits !== undefined) {
    state._opfsTelemetry.opfsHits = toNonNegativeInt(rawHits, 0);
    countsTouched = true;
    touched = true;
  }

  const rawMisses = pickTelemetryField(primary, secondary, OPFS_MISSES_KEYS);
  if (rawMisses !== undefined) {
    state._opfsTelemetry.opfsMisses = toNonNegativeInt(rawMisses, 0);
    countsTouched = true;
    touched = true;
  }

  const rawWrites = pickTelemetryField(primary, secondary, OPFS_WRITES_KEYS);
  if (rawWrites !== undefined) {
    state._opfsTelemetry.opfsWrites = toNonNegativeInt(rawWrites, 0);
    touched = true;
  }

  const rawInvalidations = pickTelemetryField(primary, secondary, OPFS_INVALIDATIONS_KEYS);
  if (rawInvalidations !== undefined) {
    state._opfsTelemetry.opfsInvalidations = toNonNegativeInt(rawInvalidations, 0);
    touched = true;
  }

  const rawBytesOpfs = pickTelemetryField(primary, secondary, OPFS_BYTES_KEYS);
  if (rawBytesOpfs !== undefined) {
    state._opfsTelemetry.bytesFromOpfs = toNonNegativeInt(rawBytesOpfs, 0);
    countsTouched = true;
    touched = true;
  }

  const rawBytesNet = pickTelemetryField(primary, secondary, OPFS_NET_BYTES_KEYS);
  if (rawBytesNet !== undefined) {
    state._opfsTelemetry.bytesFromNetwork = toNonNegativeInt(rawBytesNet, 0);
    countsTouched = true;
    touched = true;
  }

  let hasExplicitRate = false;
  const rawExplicitPct = pickTelemetryField(primary, secondary, OPFS_HIT_PCT_KEYS);
  const rawExplicitRatio = pickTelemetryField(primary, secondary, OPFS_HIT_RATIO_KEYS);
  if (rawExplicitPct !== undefined) {
    state._explicitOpfsHitRatePct = sanitizePercentage(rawExplicitPct, false);
    hasExplicitRate = true;
    touched = true;
  } else if (rawExplicitRatio !== undefined) {
    state._explicitOpfsHitRatePct = sanitizePercentage(rawExplicitRatio, true);
    hasExplicitRate = true;
    touched = true;
  } else if (countsTouched) {
    state._explicitOpfsHitRatePct = null;
  }

  if (!touched) {
    return false;
  }

  state._opfsTelemetry.opfsHitRatePct = hasExplicitRate
    ? state._explicitOpfsHitRatePct
    : computeOpfsHitRatePct(
        state._opfsTelemetry.opfsHits,
        state._opfsTelemetry.opfsMisses,
        state._opfsTelemetry.bytesFromOpfs,
        state._opfsTelemetry.bytesFromNetwork,
        state._explicitOpfsHitRatePct
      );
  state._hasOpfsTelemetry =
    state._opfsTelemetry.opfsHitRatePct !== null ||
    state._opfsTelemetry.opfsHits > 0 ||
    state._opfsTelemetry.opfsMisses > 0 ||
    state._opfsTelemetry.opfsWrites > 0 ||
    state._opfsTelemetry.opfsInvalidations > 0 ||
    state._opfsTelemetry.bytesFromOpfs > 0 ||
    state._opfsTelemetry.bytesFromNetwork > 0;
  state._opfsTelemetry.updatedAtMs = getSafeNowMs(state);
  return true;
}

export function applyStructuredTelemetryState(state, payload, opts = {}) {
  if (!isPlainObject(payload)) {
    return false;
  }
  let changed = false;

  const rawType = safeGet(payload, 'type');
  const msgType = typeof rawType === 'string' ? rawType.trim().toLowerCase() : '';

  const gpuNested =
    (isPlainObject(safeGet(payload, 'gpu')) && safeGet(payload, 'gpu')) ||
    (isPlainObject(safeGet(payload, 'gpuStats')) && safeGet(payload, 'gpuStats')) ||
    (isPlainObject(safeGet(payload, 'gpu-stats')) && safeGet(payload, 'gpu-stats')) ||
    null;

  if (gpuNested) {
    if (applyGpuTelemetryState(state, gpuNested, payload)) {
      changed = true;
    }
  } else if (
    msgType === 'gpu-stats' ||
    msgType === 'gpu-telemetry' ||
    msgType === 'frame-presented' ||
    hasAnyDefinedKey(payload, GPU_TELEMETRY_FIELD_KEYS)
  ) {
    if (applyGpuTelemetryState(state, payload)) {
      changed = true;
    }
  } else if (opts.includeFrameStatsPresent === true) {
    const frameStats = safeGet(payload, 'frameStats');
    if (isPlainObject(frameStats)) {
      const framePresent = pickFirstDefined(frameStats, FRAME_STATS_PRESENT_KEYS);
      const frameFps = pickFirstDefined(frameStats, GPU_FPS_KEYS);
      const frameTs = pickFirstDefined(frameStats, GPU_TIMESTAMP_KEYS);
      if (framePresent !== undefined) {
        const parsedPresent = toNonNegativeInt(framePresent, 0);
        state._gpuTelemetry.presentCount = parsedPresent;
        state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
        recordLiveFramesState(state, parsedPresent, {
          fps: frameFps,
          timestampMs: frameTs,
        });
        changed = true;
      }
    }
  }

  const framesNested =
    (isPlainObject(safeGet(payload, 'frames')) && safeGet(payload, 'frames')) ||
    (isPlainObject(safeGet(payload, 'frameStats')) && safeGet(payload, 'frameStats')) ||
    (isPlainObject(safeGet(payload, 'perf')) && safeGet(payload, 'perf')) ||
    null;
  if (framesNested) {
    const nestedLow = pickFirstDefined(framesNested, GPU_ONE_PCT_LOW_KEYS);
    if (nestedLow !== undefined) {
      state._gpuTelemetry.onePercentLowFps = toNonNegativeFiniteNumber(nestedLow, null);
      state._hasGpuTelemetry = true;
      state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
      changed = true;
    }
    const nestedDirectP99 = pickFirstDefined(framesNested, GPU_DIRECT_P99_KEYS);
    if (nestedDirectP99 !== undefined) {
      state._gpuTelemetry.p99FrameMs = toNonNegativeFiniteNumber(nestedDirectP99, null);
      state._hasGpuTelemetry = true;
      state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
      changed = true;
    } else {
      const nestedPerfP99 = pickFirstDefined(framesNested, GPU_PERF_P99_KEYS);
      if (nestedPerfP99 !== undefined) {
        const parsed = toNonNegativeFiniteNumber(nestedPerfP99, null);
        if (parsed !== null && parsed > 0) {
          state._gpuTelemetry.p99FrameMs = parsed;
          state._hasGpuTelemetry = true;
          state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
          changed = true;
        }
      }
    }
  }

  const binkNested =
    (isPlainObject(safeGet(payload, 'bink')) && safeGet(payload, 'bink')) ||
    (isPlainObject(safeGet(payload, 'binkStats')) && safeGet(payload, 'binkStats')) ||
    (isPlainObject(safeGet(payload, 'binkPresenter')) && safeGet(payload, 'binkPresenter')) ||
    null;
  if (binkNested) {
    const nestedZeroCopy = pickFirstDefined(binkNested, GPU_ZERO_COPY_KEYS);
    if (nestedZeroCopy !== undefined) {
      state._gpuTelemetry.zeroCopyUploads = toNonNegativeInt(nestedZeroCopy, null);
      state._hasGpuTelemetry = true;
      state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);
      changed = true;
    }
  }

  const audioNested =
    (isPlainObject(safeGet(payload, 'audio')) && safeGet(payload, 'audio')) ||
    (isPlainObject(safeGet(payload, 'audioStats')) && safeGet(payload, 'audioStats')) ||
    (isPlainObject(safeGet(payload, 'audio-stats')) && safeGet(payload, 'audio-stats')) ||
    null;

  if (audioNested) {
    if (applyAudioTelemetryState(state, audioNested)) {
      changed = true;
    }
    if (hasAnyDefinedKey(payload, GUEST_AUDIO_TELEMETRY_FIELD_KEYS)) {
      if (applyAudioTelemetryState(state, payload)) {
        changed = true;
      }
    }
  } else if (
    msgType === 'audio-stats' ||
    msgType === 'audio-telemetry' ||
    hasAnyDefinedKey(payload, AUDIO_TELEMETRY_FIELD_KEYS)
  ) {
    if (applyAudioTelemetryState(state, payload)) {
      changed = true;
    }
  }

  const pthreadNested =
    (isPlainObject(safeGet(payload, 'pthread')) && safeGet(payload, 'pthread')) ||
    (isPlainObject(safeGet(payload, 'pthreads')) && safeGet(payload, 'pthreads')) ||
    (isPlainObject(safeGet(payload, 'pthreadStats')) && safeGet(payload, 'pthreadStats')) ||
    (isPlainObject(safeGet(payload, 'pthread-stats')) && safeGet(payload, 'pthread-stats')) ||
    (isPlainObject(safeGet(payload, 'wasmLoader')) && safeGet(payload, 'wasmLoader')) ||
    null;

  if (pthreadNested) {
    if (applyPthreadTelemetryState(state, pthreadNested)) {
      changed = true;
    }
  } else if (
    msgType === 'pthread-stats' ||
    msgType === 'pthread-telemetry' ||
    msgType === 'wasm-stats' ||
    msgType === 'loader-stats' ||
    hasAnyDefinedKey(payload, PTHREAD_TELEMETRY_FIELD_KEYS)
  ) {
    if (applyPthreadTelemetryState(state, payload)) {
      changed = true;
    }
  }

  const frameBudgetNested =
    (isPlainObject(safeGet(payload, 'frameBudget')) && safeGet(payload, 'frameBudget')) ||
    (isPlainObject(safeGet(payload, 'frame_budget')) && safeGet(payload, 'frame_budget')) ||
    (isPlainObject(safeGet(payload, 'budget')) && safeGet(payload, 'budget')) ||
    null;
  if (frameBudgetNested) {
    if (applyFrameBudgetTelemetryState(state, frameBudgetNested, payload)) {
      changed = true;
    }
  } else {
    if (framesNested && hasAnyDefinedKey(framesNested, FRAME_BUDGET_TELEMETRY_FIELD_KEYS)) {
      if (applyFrameBudgetTelemetryState(state, framesNested)) {
        changed = true;
      }
    }
    if (gpuNested && hasAnyDefinedKey(gpuNested, FRAME_BUDGET_TELEMETRY_FIELD_KEYS)) {
      if (applyFrameBudgetTelemetryState(state, gpuNested)) {
        changed = true;
      }
    }
    if (
      msgType === 'frame-budget' ||
      msgType === 'perf-stats' ||
      hasAnyDefinedKey(payload, FRAME_BUDGET_TELEMETRY_FIELD_KEYS)
    ) {
      if (applyFrameBudgetTelemetryState(state, payload)) {
        changed = true;
      }
    }
  }

  const shaderPackNested =
    (isPlainObject(safeGet(payload, 'shaderPackStats')) && safeGet(payload, 'shaderPackStats')) ||
    (isPlainObject(safeGet(payload, 'shaderStreaming')) && safeGet(payload, 'shaderStreaming')) ||
    null;
  if (shaderPackNested) {
    if (applyGpuTelemetryState(state, shaderPackNested, payload)) {
      changed = true;
    }
  }

  const swapchainNested =
    (isPlainObject(safeGet(payload, 'swapchainStats')) && safeGet(payload, 'swapchainStats')) ||
    (isPlainObject(safeGet(payload, 'swapchain')) && safeGet(payload, 'swapchain')) ||
    null;
  if (swapchainNested) {
    if (applyGpuTelemetryState(state, swapchainNested, payload)) {
      changed = true;
    }
  }

  const gpuMemoryNested =
    (isPlainObject(safeGet(payload, 'gpuMemory')) && safeGet(payload, 'gpuMemory')) ||
    (isPlainObject(safeGet(payload, 'gpu_memory')) && safeGet(payload, 'gpu_memory')) ||
    null;
  if (gpuMemoryNested) {
    if (applyMemoryTelemetryState(state, gpuMemoryNested, payload)) {
      changed = true;
    }
  }

  const memoryNested =
    (isPlainObject(safeGet(payload, 'memory')) && safeGet(payload, 'memory')) ||
    (isPlainObject(safeGet(payload, 'memoryStats')) && safeGet(payload, 'memoryStats')) ||
    (isPlainObject(safeGet(payload, 'memory_stats')) && safeGet(payload, 'memory_stats')) ||
    (isPlainObject(safeGet(payload, 'heap')) && safeGet(payload, 'heap')) ||
    null;
  if (memoryNested) {
    if (applyMemoryTelemetryState(state, memoryNested, payload)) {
      changed = true;
    }
  } else {
    if (framesNested && hasAnyDefinedKey(framesNested, MEMORY_TELEMETRY_FIELD_KEYS)) {
      if (applyMemoryTelemetryState(state, framesNested)) {
        changed = true;
      }
    }
    if (
      msgType === 'memory-stats' ||
      msgType === 'perf-stats' ||
      hasAnyDefinedKey(payload, MEMORY_TELEMETRY_FIELD_KEYS)
    ) {
      if (applyMemoryTelemetryState(state, payload)) {
        changed = true;
      }
    }
  }

  const ioNested =
    (isPlainObject(safeGet(payload, 'io')) && safeGet(payload, 'io')) ||
    (isPlainObject(safeGet(payload, 'ioStats')) && safeGet(payload, 'ioStats')) ||
    (isPlainObject(safeGet(payload, 'io_stats')) && safeGet(payload, 'io_stats')) ||
    (isPlainObject(safeGet(payload, 'httpfs')) && safeGet(payload, 'httpfs')) ||
    (isPlainObject(safeGet(payload, 'httpfsStats')) && safeGet(payload, 'httpfsStats')) ||
    (isPlainObject(safeGet(payload, 'httpfs_stats')) && safeGet(payload, 'httpfs_stats')) ||
    null;
  if (ioNested) {
    if (applyIoTelemetryState(state, ioNested, payload, { allowLanesAlias: true })) {
      changed = true;
    }
    if (hasAnyDefinedKey(ioNested, OPFS_TELEMETRY_FIELD_KEYS)) {
      if (applyOpfsTelemetryState(state, ioNested)) {
        changed = true;
      }
    }
  } else {
    if (framesNested && hasAnyDefinedKey(framesNested, IO_TELEMETRY_FIELD_KEYS)) {
      if (applyIoTelemetryState(state, framesNested)) {
        changed = true;
      }
    }
    if (
      msgType === 'io-stats' ||
      msgType === 'httpfs-stats' ||
      hasAnyDefinedKey(payload, IO_TELEMETRY_FIELD_KEYS)
    ) {
      if (applyIoTelemetryState(state, payload)) {
        changed = true;
      }
    }
  }

  const opfsNested =
    (isPlainObject(safeGet(payload, 'opfs')) && safeGet(payload, 'opfs')) ||
    (isPlainObject(safeGet(payload, 'opfsTelemetry')) && safeGet(payload, 'opfsTelemetry')) ||
    (isPlainObject(safeGet(payload, 'opfs_telemetry')) && safeGet(payload, 'opfs_telemetry')) ||
    (isPlainObject(safeGet(payload, 'opfsStats')) && safeGet(payload, 'opfsStats')) ||
    (isPlainObject(safeGet(payload, 'opfs_stats')) && safeGet(payload, 'opfs_stats')) ||
    (isPlainObject(safeGet(payload, 'preloadTelemetry')) && safeGet(payload, 'preloadTelemetry')) ||
    (isPlainObject(safeGet(payload, 'preload_telemetry')) && safeGet(payload, 'preload_telemetry')) ||
    (isPlainObject(safeGet(payload, 'warmBoot')) && safeGet(payload, 'warmBoot')) ||
    (isPlainObject(safeGet(payload, 'warm_boot')) && safeGet(payload, 'warm_boot')) ||
    null;
  if (opfsNested) {
    if (applyOpfsTelemetryState(state, opfsNested, payload)) {
      changed = true;
    }
  } else if (
    msgType === 'opfs-stats' ||
    msgType === 'preload-telemetry' ||
    hasAnyDefinedKey(payload, OPFS_TELEMETRY_FIELD_KEYS)
  ) {
    if (applyOpfsTelemetryState(state, payload)) {
      changed = true;
    }
  }

  return changed;
}

export function applySideModuleProgressState(state, progress) {
  if (!progress || typeof progress !== 'object') {
    return;
  }

  const rawList =
    Array.isArray(progress.sideModules)
      ? progress.sideModules
      : Array.isArray(progress.sideModuleUrls)
        ? progress.sideModuleUrls
        : Array.isArray(progress.sideModuleNames)
          ? progress.sideModuleNames
          : null;

  const rawLoadedList =
    Array.isArray(progress.loadedModules)
      ? progress.loadedModules
      : Array.isArray(progress.loadedNames)
        ? progress.loadedNames
        : null;

  const explicitTotal =
    progress.sideModuleCount !== undefined
      ? progress.sideModuleCount
      : progress.side_module_count !== undefined
        ? progress.side_module_count
        : progress.totalCount !== undefined
          ? progress.totalCount
          : progress.total !== undefined
            ? progress.total
            : undefined;

  if (explicitTotal !== undefined) {
    state._sideModuleCount = toNonNegativeInt(explicitTotal, 0);
    state._sideModuleTotalKnown = state._sideModuleCount > 0;
  } else if (rawList !== null) {
    state._sideModuleCount = rawList.length;
    state._sideModuleTotalKnown = state._sideModuleCount > 0;
  }

  if (rawLoadedList !== null) {
    const seen = new Set();
    const cleaned = [];
    for (const item of rawLoadedList) {
      const name = sanitizeSideModuleName(
        typeof item === 'string'
          ? item
          : item && typeof item === 'object'
            ? item.name || item.url || item.path
            : null
      );
      const key = name ? name.toLowerCase() : null;
      if (name && key && !seen.has(key)) {
        seen.add(key);
        if (cleaned.length < MAX_SIDE_MODULE_NAMES) {
          cleaned.push(name);
        }
      }
    }
    state._loadedSideModuleNames = cleaned;
    state._currentSideModule = cleaned.length > 0 ? cleaned[cleaned.length - 1] : null;
  }

  const explicitLoaded =
    progress.loadedCount !== undefined
      ? progress.loadedCount
      : progress.loadedSideModules !== undefined
        ? progress.loadedSideModules
        : progress.loadedSideModuleCount !== undefined
          ? progress.loadedSideModuleCount
          : progress.loaded !== undefined
            ? progress.loaded
            : undefined;

  if (explicitLoaded !== undefined) {
    state._loadedSideModuleCount = toNonNegativeInt(explicitLoaded, 0);
    if (state._loadedSideModuleCount === 0 && rawLoadedList === null) {
      state._loadedSideModuleNames = [];
      state._currentSideModule = null;
      state._runtimeInitialized = false;
    }
  } else if (rawLoadedList !== null) {
    state._loadedSideModuleCount = state._loadedSideModuleNames.length;
  } else if (
    state._runtimeInitialized &&
    state._sideModuleCount > 0 &&
    state._loadedSideModuleCount < state._sideModuleCount &&
    !isSmokeSessionOrMode(state)
  ) {
    state._loadedSideModuleCount = state._sideModuleCount;
  }

  if (typeof progress.currentModule === 'string') {
    const safeCurrent = sanitizeSideModuleName(progress.currentModule);
    if (safeCurrent) {
      state._currentSideModule = safeCurrent;
    }
  }

  if (state._sideModuleCount > 0 && state._loadedSideModuleCount > state._sideModuleCount) {
    state._loadedSideModuleCount = state._sideModuleCount;
  }
  if (state._sideModuleCount === 0 && state._loadedSideModuleCount === 0) {
    state._sideModuleTotalKnown = false;
    state._loadedSideModuleNames = [];
    state._currentSideModule = null;
  }
}

export function applySplashFramePresentedState(state, event) {
  const reportedFrames = toNonNegativeInt(pickFirstDefined(event, SPLASH_PRESENT_KEYS), null);
  const nextFrames =
    reportedFrames !== null
      ? Math.max(state._liveFramesPresented, reportedFrames)
      : state._liveFramesPresented + 1;
  const explicitFps = toNonNegativeFiniteNumber(safeGet(event, 'fps'), null);
  const explicitTs = toNonNegativeFiniteNumber(
    safeGet(event, 'timestampMs') ?? safeGet(event, 'timestamp'),
    null
  );
  const rawZeroCopy = pickFirstDefined(event, SPLASH_ZERO_COPY_KEYS);
  if (rawZeroCopy !== undefined) {
    state._gpuTelemetry.zeroCopyUploads = toNonNegativeInt(rawZeroCopy, null);
  }

  const rawGpuAdapter = pickFirstDefined(event, GPU_ADAPTER_KEYS);
  if (rawGpuAdapter !== undefined) {
    if (typeof rawGpuAdapter !== 'string' || rawGpuAdapter !== state._lastRawGpuAdapter) {
      state._gpuTelemetry.gpuAdapter = sanitizeGpuAdapterLabel(rawGpuAdapter);
      state._lastRawGpuAdapter = typeof rawGpuAdapter === 'string' ? rawGpuAdapter : undefined;
    }
  }

  const rawBlackLoadingMs = pickFirstDefined(event, GPU_BLACK_LOADING_KEYS);
  if (rawBlackLoadingMs !== undefined) {
    state._gpuTelemetry.blackLoadingMs = toNonNegativeFiniteNumber(rawBlackLoadingMs, null);
  }

  const rawFirstVisibleFrameMs = pickFirstDefined(event, GPU_FIRST_VISIBLE_KEYS);
  if (rawFirstVisibleFrameMs !== undefined) {
    state._gpuTelemetry.firstVisibleFrameMs = toNonNegativeFiniteNumber(
      rawFirstVisibleFrameMs,
      null
    );
  }

  const rawLoadingAssets = pickFirstDefined(event, GPU_LOADING_ASSETS_KEYS);
  if (rawLoadingAssets !== undefined) {
    state._gpuTelemetry.loadingAssets = rawLoadingAssets === true;
  } else if (
    rawFirstVisibleFrameMs !== undefined &&
    state._gpuTelemetry.firstVisibleFrameMs !== null
  ) {
    state._gpuTelemetry.loadingAssets = false;
  }

  recordLiveFramesState(state, nextFrames, {
    fps: explicitFps,
    timestampMs: explicitTs,
  });
  state._hasGpuTelemetry = true;
  state._gpuTelemetry.updatedAtMs = getSafeNowMs(state);

  const firstPresent = safeGet(event, 'firstPresent') === true || nextFrames >= 1;
  if (firstPresent) {
    applyBootStageState(state, {
      stage: 'FIRST_PRESENT',
      progressPct: 100,
      readyForSplash: true,
    });
  }
}

export function patchExternalHudMetrics(state, metrics, incomingFrames, buildBootSummaryPayload) {
  const patched = { ...metrics };
  if (state._liveFramesPresented > 0) {
    const effectiveFrames =
      incomingFrames !== null
        ? Math.max(incomingFrames, state._liveFramesPresented)
        : state._liveFramesPresented;
    patched.framesPresented = effectiveFrames;
    if (patched.totalFrames !== undefined) {
      patched.totalFrames = Math.max(
        toNonNegativeInt(patched.totalFrames, 0),
        effectiveFrames
      );
    }
    if (
      patched.fps === undefined ||
      patched.fps === null ||
      (typeof patched.fps === 'number' && (!Number.isFinite(patched.fps) || patched.fps <= 0))
    ) {
      patched.fps = state._liveFps;
    }
  } else if (incomingFrames !== null && patched.framesPresented === undefined) {
    patched.framesPresented = incomingFrames;
  }

  if (patched.bootSummary === undefined) {
    const pendingBootSummary =
      typeof buildBootSummaryPayload === 'function' ? buildBootSummaryPayload(false) : null;
    if (pendingBootSummary) {
      patched.bootSummary = pendingBootSummary;
    }
  } else if (isPlainObject(patched.bootSummary) && state._bootStage) {
    const incomingStage = normalizeBootMilestone(safeGet(patched.bootSummary, 'stage'));
    const incomingIdx = incomingStage ? BOOT_MILESTONE_INDEX.get(incomingStage) : -1;
    if (incomingIdx < state._bootStageIndex) {
      patched.bootSummary = {
        ...patched.bootSummary,
        stage: state._bootStage,
        progressPct: state._bootProgressPct,
        readyForSplash: state._bootReadyForSplash,
      };
    }
    state._lastPushedBootStage = state._bootStage;
    state._lastPushedProgressPct = state._bootProgressPct;
  }

  return patched;
}

/**
 * Reduces tracked GPU, Audio, Pthread, FrameBudget, Memory, I/O, and OPFS telemetry
 * state into a defensive, formatted telemetry snapshot.
 */
export function buildTelemetrySnapshot(state) {
  const g = state._gpuTelemetry;
  const a = state._audioTelemetry;
  const p = state._pthreadTelemetry;
  const fb = state._frameBudgetTelemetry;
  const m = state._memoryTelemetry;
  const io = state._ioTelemetry;
  const opfs = state._opfsTelemetry;

  const effectivePresentCount = Math.max(g.presentCount, state._liveFramesPresented);
  const totalDrawCount = g.realPackDrawCount + g.fallbackDrawCount;
  const hasRealPackDraws = g.realPackDrawCount > 0;
  const hasFallbackDraws = g.fallbackDrawCount > 0;

  let gpuStatusText = '';
  if (hasRealPackDraws || hasFallbackDraws) {
    const drawPart = hasFallbackDraws
      ? `Draws: ${g.realPackDrawCount} real, ${g.fallbackDrawCount} fallback`
      : `Draws: ${g.realPackDrawCount} real`;
    gpuStatusText =
      effectivePresentCount > 0
        ? `${drawPart} (${effectivePresentCount} present${effectivePresentCount === 1 ? '' : 's'})`
        : drawPart;
  } else if (state._hasGpuTelemetry && effectivePresentCount > 0) {
    gpuStatusText = `Presents: ${effectivePresentCount} (0 draws)`;
  }

  let audioStatusText = '';
  const guestAudioStatusText = state._hasGuestAudioTelemetry ? formatGuestAudioStatus(a) : '';
  if (state._hasAudioTelemetry) {
    const details = [];
    if (a.framesDrained > 0) {
      details.push(`${a.framesDrained} drained`);
    }
    if (a.underruns > 0) {
      details.push(`${a.underruns} underrun${a.underruns === 1 ? '' : 's'}`);
    }
    if (a.overruns > 0) {
      details.push(`${a.overruns} overrun${a.overruns === 1 ? '' : 's'}`);
    }
    const baseAudioText =
      details.length > 0
        ? `Audio: ${a.outputState} (${details.join(', ')})`
        : `Audio: ${a.outputState}`;
    audioStatusText = guestAudioStatusText
      ? `${baseAudioText} · ${guestAudioStatusText}`
      : baseAudioText;
  }

  let pthreadStatusText = '';
  if (p.pthreadActiveCount > 0 || p.pthreadPeakCount > 0 || p.pthreadSpawnedCount > 0) {
    const peak = Math.max(p.pthreadPeakCount, p.pthreadActiveCount);
    const base = `Threads: ${p.pthreadActiveCount}/${peak}`;
    pthreadStatusText =
      p.indirectDispatch !== INDIRECT_DISPATCH_MODE.UNKNOWN
        ? `${base} [${p.indirectDispatch}]`
        : base;
  }

  const onePercentLowFpsText = formatOnePercentLowFps(g.onePercentLowFps);
  const p99FrameMsText = formatP99FrameMs(g.p99FrameMs);
  const zeroCopyUploadsText = formatZeroCopyUploads(g.zeroCopyUploads);
  const perfSummaryText = formatPerfMetricsSummary(g);
  const gpuAdapterText = g.gpuAdapter ? `GPU: ${g.gpuAdapter}` : '';
  const blackLoadingText = formatBlackLoadingMs(g.blackLoadingMs);
  const firstVisibleFrameText = formatFirstVisibleFrameMs(g.firstVisibleFrameMs);
  const loadingStatusText = formatLoadingStatus(g);

  const frameBudgetStatusText = formatFrameBudgetStatus(fb);
  const frameBudgetValueText = formatFrameBudgetValueText(
    fb.fps30ComplianceRate,
    fb.dominantBottleneck
  );
  const frameBudgetState = resolveFrameBudgetState(
    fb.fps30ComplianceRate,
    fb.dominantBottleneck
  );

  const memoryStatusText = formatMemoryStats(m);
  const memoryValueText = formatMemoryValueText(m.jsHeapUsedMb, m.jsHeapTotalMb);
  const memoryState = resolveMemoryState(m.jsHeapUsedMb, m.jsHeapTotalMb);

  const ioMailboxStatusText = formatIoMailboxLanes(io);
  const ioValueText = formatIoValueText(io);
  const ioMailboxState = resolveIoMailboxState(io.mailboxLanes, io.rangeCacheHitRatePct);

  const opfsStatusText = state._hasOpfsTelemetry ? formatOpfsWarmBootStatus(opfs) : '';
  const opfsValueText = state._hasOpfsTelemetry ? formatOpfsValueText(opfs) : '';
  const opfsState = state._hasOpfsTelemetry
    ? resolveOpfsWarmBootState(opfs.opfsHitRatePct, opfs.opfsHits, opfs.opfsWrites)
    : '';

  const audioRingSummaryText =
    state._hasGuestAudioTelemetry || a.framesDrained > 0 ? formatAudioRingSummary(a) : '';
  const drainedSeconds = a.framesDrained > 0 ? formatAudioDrainedDurationSec(a.framesDrained) : 0;
  const guestDrainedSeconds =
    a.guestFramesDrained > 0 ? formatAudioDrainedDurationSec(a.guestFramesDrained) : 0;

  const diagnosticsSummaryText = formatDiagnosticsSummary({
    frameBudget: fb,
    memory: m,
    io,
    opfs: state._hasOpfsTelemetry ? opfs : null,
    audio: state._hasGuestAudioTelemetry ? a : null,
  });

  return {
    gpu: {
      realPackDrawCount: g.realPackDrawCount,
      fallbackDrawCount: g.fallbackDrawCount,
      presentCount: effectivePresentCount,
      framesPresented: effectivePresentCount,
      fps: state._liveFps,
      onePercentLowFps: g.onePercentLowFps,
      p99FrameMs: g.p99FrameMs,
      zeroCopyUploads: g.zeroCopyUploads,
      onePercentLowFpsText,
      p99FrameMsText,
      zeroCopyUploadsText,
      perfSummaryText,
      gpuAdapter: g.gpuAdapter,
      gpuAdapterText,
      blackLoadingMs: g.blackLoadingMs,
      firstVisibleFrameMs: g.firstVisibleFrameMs,
      loadingAssets: g.loadingAssets,
      blackLoadingText,
      firstVisibleFrameText,
      loadingStatusText,
      rangedShaderReady: g.rangedShaderReady,
      rangedShaderFetches: g.rangedShaderFetches,
      rangedShaderErrors: g.rangedShaderErrors,
      asyncShaderPendingCount: g.asyncShaderPendingCount,
      rangedPackActive: g.rangedPackActive,
      shaderStreamingText: formatShaderStreamingValueText(g),
      swapchainFormat: g.swapchainFormat,
      swapchainColorMode: g.swapchainColorMode,
      toneMapMode: g.toneMapMode,
      isHdrStream: g.isHdrStream,
      toneMapActive: g.toneMapActive,
      applySrgbEncode: g.applySrgbEncode,
      unboundBindGroupCount: g.unboundBindGroupCount,
      skippedDrawCount: g.skippedDrawCount,
      validationErrorCount: g.validationErrorCount,
      totalDrawCount,
      hasRealPackDraws,
      hasFallbackDraws,
      updatedAtMs: g.updatedAtMs,
      statusText: gpuStatusText,
    },
    audio: {
      outputState: a.outputState,
      framesDrained: a.framesDrained,
      drainedSeconds,
      underruns: a.underruns,
      overruns: a.overruns,
      guestRingAttached: a.guestRingAttached,
      guestFramesDrained: a.guestFramesDrained,
      guestDrainedSeconds,
      guestUnderruns: a.guestUnderruns,
      guestPeakLevel: a.guestPeakLevel,
      guestStatusText: guestAudioStatusText,
      audioRingSummaryText,
      updatedAtMs: a.updatedAtMs,
      statusText: audioStatusText,
    },
    pthread: {
      pthreadSpawnedCount: p.pthreadSpawnedCount,
      pthreadActiveCount: p.pthreadActiveCount,
      pthreadPeakCount: p.pthreadPeakCount,
      pthreadLoadQueueDepth: p.pthreadLoadQueueDepth,
      indirectDispatch: p.indirectDispatch,
      updatedAtMs: p.updatedAtMs,
      statusText: pthreadStatusText,
    },
    frameBudget: {
      fps30ComplianceRate: fb.fps30ComplianceRate,
      dominantBottleneck: fb.dominantBottleneck,
      frameJitterMs: fb.frameJitterMs,
      valueText: frameBudgetValueText,
      statusText: frameBudgetStatusText,
      state: frameBudgetState,
      updatedAtMs: fb.updatedAtMs,
    },
    memory: {
      jsHeapUsedMb: m.jsHeapUsedMb,
      jsHeapTotalMb: m.jsHeapTotalMb,
      liveBufferBytes: m.liveBufferBytes,
      liveTextureBytes: m.liveTextureBytes,
      peakBufferBytes: m.peakBufferBytes,
      peakTextureBytes: m.peakTextureBytes,
      stagingPoolBytes: m.stagingPoolBytes,
      totalLiveGpuBytes: m.totalLiveGpuBytes,
      vramBytes: m.vramBytes,
      wasmLinearMemoryBytes: m.wasmLinearMemoryBytes,
      gpuMemoryText: formatGpuMemoryValueText(m),
      wasmMemoryText: formatMemoryByteSize(m.wasmLinearMemoryBytes),
      valueText: memoryValueText,
      statusText: memoryStatusText,
      state: memoryState,
      updatedAtMs: m.updatedAtMs,
    },
    io: {
      mailboxLanes: io.mailboxLanes,
      activeMailboxLanes: io.activeMailboxLanes,
      peakMailboxLanes: io.peakMailboxLanes,
      rangeCacheHitRatePct: io.rangeCacheHitRatePct,
      valueText: ioValueText,
      statusText: ioMailboxStatusText,
      state: ioMailboxState,
      updatedAtMs: io.updatedAtMs,
    },
    opfs: {
      opfsHits: opfs.opfsHits,
      opfsMisses: opfs.opfsMisses,
      opfsWrites: opfs.opfsWrites,
      opfsInvalidations: opfs.opfsInvalidations,
      bytesFromOpfs: opfs.bytesFromOpfs,
      bytesFromNetwork: opfs.bytesFromNetwork,
      opfsHitRatePct: opfs.opfsHitRatePct,
      valueText: opfsValueText,
      statusText: opfsStatusText,
      state: opfsState,
      updatedAtMs: opfs.updatedAtMs,
    },
    diagnosticsSummaryText,
  };
}

/**
 * Reduces boot mode, side-module progress, validation summary, telemetry, and
 * playability state into the complete boot status snapshot returned by `getBootStatus()`.
 */
export function buildBootStatusSnapshot(
  state,
  { bootMode, sideModules, validation, telemetry }
) {
  const meta = BOOT_MODE_META[bootMode] || BOOT_MODE_META[BOOT_MODE.IDLE];

  const parts = [meta.baseStatusText];
  if (sideModules.active && sideModules.statusText) {
    parts.push(sideModules.statusText);
  }
  if (telemetry.gpu.gpuAdapterText) {
    parts.push(telemetry.gpu.gpuAdapterText);
  }
  if (telemetry.gpu.loadingStatusText) {
    parts.push(telemetry.gpu.loadingStatusText);
  }
  if (telemetry.gpu.statusText) {
    parts.push(telemetry.gpu.statusText);
  }
  if (telemetry.gpu.perfSummaryText) {
    parts.push(telemetry.gpu.perfSummaryText);
  }
  if (telemetry.pthread.statusText) {
    parts.push(telemetry.pthread.statusText);
  }
  if (telemetry.audio.statusText) {
    parts.push(telemetry.audio.statusText);
  }
  if (validation.hasErrors) {
    parts.push(
      `${validation.count} WebGPU validation error${validation.count === 1 ? '' : 's'}`
    );
  }
  if (state._scriptedInputPreset) {
    parts.push(`Scripted input: ${state._scriptedInputPreset}`);
  }

  const statusLevel = validation.hasErrors ? 'error' : meta.statusLevel;

  return {
    bootMode,
    badgeText: meta.badgeText,
    badgeState: meta.badgeState,
    statusText: parts.join(' — '),
    statusLevel,
    isRealWasm64: bootMode === BOOT_MODE.REAL_WASM64,
    isSmoke: bootMode === BOOT_MODE.SMOKE,
    isIdle: bootMode === BOOT_MODE.IDLE,
    visible: state._visible,
    scriptedInputPreset: state._scriptedInputPreset,
    milestone: state._bootStage,
    bootStage: state._bootStage || 'BOOTING',
    playabilityState: resolvePlayabilityState(state._bootStage),
    bootMilestoneTimings: { ...state._bootMilestoneTimings },
    progressPct: state._bootProgressPct,
    readyForSplash: state._bootReadyForSplash,
    framesPresented: Math.max(telemetry.gpu.presentCount, state._liveFramesPresented),
    fps: state._liveFps,
    onePercentLowFps: telemetry.gpu.onePercentLowFps,
    p99FrameMs: telemetry.gpu.p99FrameMs,
    zeroCopyUploads: telemetry.gpu.zeroCopyUploads,
    perfSummaryText: telemetry.gpu.perfSummaryText,
    gpuAdapter: telemetry.gpu.gpuAdapter,
    blackLoadingMs: telemetry.gpu.blackLoadingMs,
    firstVisibleFrameMs: telemetry.gpu.firstVisibleFrameMs,
    loadingAssets: telemetry.gpu.loadingAssets,
    loadingStatusText: telemetry.gpu.loadingStatusText,
    guestRingAttached: telemetry.audio.guestRingAttached,
    guestFramesDrained: telemetry.audio.guestFramesDrained,
    guestUnderruns: telemetry.audio.guestUnderruns,
    guestPeakLevel: telemetry.audio.guestPeakLevel,
    guestAudioStatusText: telemetry.audio.guestStatusText,
    audioRingSummaryText: telemetry.audio.audioRingSummaryText,
    fps30ComplianceRate: telemetry.frameBudget.fps30ComplianceRate,
    dominantBottleneck: telemetry.frameBudget.dominantBottleneck,
    jsHeapUsedMb: telemetry.memory.jsHeapUsedMb,
    jsHeapTotalMb: telemetry.memory.jsHeapTotalMb,
    mailboxLanes: telemetry.io.mailboxLanes,
    activeMailboxLanes: telemetry.io.activeMailboxLanes,
    peakMailboxLanes: telemetry.io.peakMailboxLanes,
    rangeCacheHitRatePct: telemetry.io.rangeCacheHitRatePct,
    opfsHits: telemetry.opfs.opfsHits,
    opfsMisses: telemetry.opfs.opfsMisses,
    opfsWrites: telemetry.opfs.opfsWrites,
    opfsInvalidations: telemetry.opfs.opfsInvalidations,
    bytesFromOpfs: telemetry.opfs.bytesFromOpfs,
    bytesFromNetwork: telemetry.opfs.bytesFromNetwork,
    opfsHitRatePct: telemetry.opfs.opfsHitRatePct,
    opfsWarmBootStatusText: telemetry.opfs.statusText,
    diagnosticsSummaryText: telemetry.diagnosticsSummaryText,
    sideModules,
    validation,
    telemetry,
  };
}
