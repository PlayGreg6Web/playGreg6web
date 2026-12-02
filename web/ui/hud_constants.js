// Frozen HUD enums, telemetry field-key tables, limits, regex patterns, and
// canonical metadata for playgta6web's browser HUD controller.
// Zero external dependencies; pure ES module compatible with Browser and Node.js.

export const BOOT_MODE = Object.freeze({
  IDLE: 'idle',
  SMOKE: 'smoke',
  REAL_WASM64: 'real-wasm64',
});

export const AUDIO_OUTPUT_STATE = Object.freeze({
  ACTIVE: 'active',
  SUSPENDED: 'suspended',
  HEADLESS_DRAIN: 'headless-drain',
});

export const INDIRECT_DISPATCH_MODE = Object.freeze({
  SHARD: 'shard',
  TABLE: 'table',
  UNKNOWN: 'unknown',
});

export const DOMINANT_BOTTLENECK = Object.freeze({
  WITHIN_BUDGET: 'within_budget',
  IO_BOUND: 'io_bound',
  SHADER_COMPILE_BOUND: 'shader_compile_bound',
  GPU_BOUND: 'gpu_bound',
  CPU_BOUND: 'cpu_bound',
});

export const DOMINANT_BOTTLENECK_SET = new Set(Object.values(DOMINANT_BOTTLENECK));

export const BOOT_MODE_ALIASES = Object.freeze({
  'real-wasm64': BOOT_MODE.REAL_WASM64,
  real_wasm64: BOOT_MODE.REAL_WASM64,
  'real-game': BOOT_MODE.REAL_WASM64,
  real_game: BOOT_MODE.REAL_WASM64,
  'wasm-guest': BOOT_MODE.REAL_WASM64,
  wasm_guest: BOOT_MODE.REAL_WASM64,
  wasm64: BOOT_MODE.REAL_WASM64,
  wasm: BOOT_MODE.REAL_WASM64,
  running_wasm: BOOT_MODE.REAL_WASM64,
  smoke: BOOT_MODE.SMOKE,
  'smoke-demo': BOOT_MODE.SMOKE,
  smoke_demo: BOOT_MODE.SMOKE,
  running_smoke: BOOT_MODE.SMOKE,
  synthetic: BOOT_MODE.SMOKE,
});

export const AUDIO_OUTPUT_STATE_ALIASES = Object.freeze({
  active: AUDIO_OUTPUT_STATE.ACTIVE,
  running: AUDIO_OUTPUT_STATE.ACTIVE,
  playing: AUDIO_OUTPUT_STATE.ACTIVE,
  'headless-drain': AUDIO_OUTPUT_STATE.HEADLESS_DRAIN,
  headless_drain: AUDIO_OUTPUT_STATE.HEADLESS_DRAIN,
  headless: AUDIO_OUTPUT_STATE.HEADLESS_DRAIN,
  drain: AUDIO_OUTPUT_STATE.HEADLESS_DRAIN,
  draining: AUDIO_OUTPUT_STATE.HEADLESS_DRAIN,
  suspended: AUDIO_OUTPUT_STATE.SUSPENDED,
  paused: AUDIO_OUTPUT_STATE.SUSPENDED,
  closed: AUDIO_OUTPUT_STATE.SUSPENDED,
  idle: AUDIO_OUTPUT_STATE.SUSPENDED,
  muted: AUDIO_OUTPUT_STATE.SUSPENDED,
});

export const INDIRECT_DISPATCH_MODE_ALIASES = Object.freeze({
  shard: INDIRECT_DISPATCH_MODE.SHARD,
  sharded: INDIRECT_DISPATCH_MODE.SHARD,
  'shard-dispatch': INDIRECT_DISPATCH_MODE.SHARD,
  shard_dispatch: INDIRECT_DISPATCH_MODE.SHARD,
  'pg6-shard': INDIRECT_DISPATCH_MODE.SHARD,
  pg6_shard: INDIRECT_DISPATCH_MODE.SHARD,
  table: INDIRECT_DISPATCH_MODE.TABLE,
  'indirect-table': INDIRECT_DISPATCH_MODE.TABLE,
  indirect_table: INDIRECT_DISPATCH_MODE.TABLE,
  'wasm-table': INDIRECT_DISPATCH_MODE.TABLE,
  wasm_table: INDIRECT_DISPATCH_MODE.TABLE,
});

export const BYTES_PER_MIB = 1024 * 1024;

export const FRAME_BUDGET_TELEMETRY_FIELD_KEYS = Object.freeze([
  'fps30ComplianceRate',
  'fps30_compliance_rate',
  'complianceRate30Fps',
  'compliance_rate_30fps',
  'fps30Compliance',
  'fps30_compliance',
  'dominantBottleneck',
  'dominant_bottleneck',
  'bottleneck',
  'frameJitterMs',
  'frame_jitter_ms',
]);

export const MEMORY_TELEMETRY_FIELD_KEYS = Object.freeze([
  'jsHeapUsedMb',
  'js_heap_used_mb',
  'heapUsedMb',
  'heap_used_mb',
  'jsHeapTotalMb',
  'js_heap_total_mb',
  'heapTotalMb',
  'heap_total_mb',
  'usedJSHeapSize',
  'totalJSHeapSize',
  'jsHeapUsedBytes',
  'js_heap_used_bytes',
  'jsHeapTotalBytes',
  'js_heap_total_bytes',
  'liveBufferBytes',
  'live_buffer_bytes',
  'liveTextureBytes',
  'live_texture_bytes',
  'peakBufferBytes',
  'peak_buffer_bytes',
  'peakTextureBytes',
  'peak_texture_bytes',
  'stagingPoolBytes',
  'staging_pool_bytes',
  'totalLiveGpuBytes',
  'total_live_gpu_bytes',
  'vramBytes',
  'vram_bytes',
  'wasmLinearMemoryBytes',
  'wasm_linear_memory_bytes',
]);

export const IO_TELEMETRY_FIELD_KEYS = Object.freeze([
  'mailboxLanes',
  'mailbox_lanes',
  'ioMailboxLanes',
  'io_mailbox_lanes',
  'activeMailboxLanes',
  'active_mailbox_lanes',
  'httpfsActiveConcurrency',
  'httpfs_active_concurrency',
  'peakMailboxLanes',
  'peak_mailbox_lanes',
  'httpfsPeakConcurrency',
  'httpfs_peak_concurrency',
  'maxMailboxLanes',
  'max_mailbox_lanes',
  'rangeCacheHitRatePct',
  'range_cache_hit_rate_pct',
  'slabHitRatePct',
  'slab_hit_rate_pct',
  'httpfsHitRatePct',
  'httpfs_hit_rate_pct',
  'rangeCacheHitRate',
  'range_cache_hit_rate',
  'slabHitRate',
  'slab_hit_rate',
]);

export const OPFS_TELEMETRY_FIELD_KEYS = Object.freeze([
  'opfsHits',
  'opfs_hits',
  'opfsCacheHits',
  'opfs_cache_hits',
  'opfsMisses',
  'opfs_misses',
  'opfsCacheMisses',
  'opfs_cache_misses',
  'opfsWrites',
  'opfs_writes',
  'opfsInvalidations',
  'opfs_invalidations',
  'bytesFromOpfs',
  'bytes_from_opfs',
  'bytesFromNetwork',
  'bytes_from_network',
  'opfsHitRatePct',
  'opfs_hit_rate_pct',
  'opfsHitRate',
  'opfs_hit_rate',
  'warmBootHitRatePct',
  'warm_boot_hit_rate_pct',
]);

export const GPU_TELEMETRY_FIELD_KEYS = Object.freeze([
  'realPackDrawCount',
  'real_pack_draw_count',
  'realDrawCount',
  'packDrawCount',
  'fallbackDrawCount',
  'fallback_draw_count',
  'presentCount',
  'present_count',
  'presents',
  'framesPresented',
  'frames_presented',
  'unboundBindGroupCount',
  'unbound_bind_group_count',
  'skippedDrawCount',
  'skipped_draw_count',
  'validationErrorCount',
  'validation_error_count',
  'onePercentLowFps',
  'one_percent_low_fps',
  'fps1PercentLow',
  'low1PercentFps',
  'p99FrameMs',
  'p99_frame_ms',
  'p99FrameTimeMs',
  'p99_frame_time_ms',
  'zeroCopyUploads',
  'zero_copy_uploads',
  'binkZeroCopyUploads',
  'bink_zero_copy_uploads',
  'zeroCopyFramesForwarded',
  'zero_copy_frames_forwarded',
  'zeroCopyFrames',
  'binkZeroCopyFrames',
  'gpuAdapter',
  'gpu_adapter',
  'adapterLabel',
  'adapter_label',
  'adapterInfo',
  'adapter_info',
  'blackLoadingMs',
  'black_loading_ms',
  'blackScreenMs',
  'black_screen_ms',
  'firstVisibleFrameMs',
  'first_visible_frame_ms',
  'firstVisibleMs',
  'first_visible_ms',
  'timeToFirstVisibleFrameMs',
  'time_to_first_visible_frame_ms',
  'loadingAssets',
  'loading_assets',
  'isLoadingAssets',
  'is_loading_assets',
  'rangedShaderReady',
  'ranged_shader_ready',
  'rangedShaderFetches',
  'ranged_shader_fetches',
  'rangedShaderErrors',
  'ranged_shader_errors',
  'asyncShaderPendingCount',
  'async_shader_pending_count',
  'rangedPackActive',
  'ranged_pack_active',
  'swapchainFormat',
  'swapchain_format',
  'swapchainColorMode',
  'swapchain_color_mode',
  'toneMapMode',
  'tone_map_mode',
  'isHdrStream',
  'is_hdr_stream',
  'toneMapActive',
  'tone_map_active',
  'applySrgbEncode',
  'apply_srgb_encode',
]);

export const GUEST_AUDIO_TELEMETRY_FIELD_KEYS = Object.freeze([
  'guestRingAttached',
  'guest_ring_attached',
  'ringAttached',
  'pcmRingAttached',
  'guestFramesDrained',
  'guest_frames_drained',
  'guestDrainedFrames',
  'guest_drained_frames',
  'guestUnderruns',
  'guest_underruns',
  'guestUnderrunCount',
  'guest_underrun_count',
  'guestPeakLevel',
  'guest_peak_level',
  'guestPeak',
  'guest_peak',
]);

export const AUDIO_TELEMETRY_FIELD_KEYS = Object.freeze([
  'outputState',
  'output_state',
  'framesDrained',
  'frames_drained',
  'drainedFrames',
  'underruns',
  'underrunCount',
  'underrun_count',
  'overruns',
  'overrunCount',
  'overrun_count',
  'overflows',
  ...GUEST_AUDIO_TELEMETRY_FIELD_KEYS,
]);

export const PTHREAD_TELEMETRY_FIELD_KEYS = Object.freeze([
  'pthreadSpawnedCount',
  'pthread_spawned_count',
  'pthreadActiveCount',
  'pthread_active_count',
  'pthreadPeakCount',
  'pthread_peak_count',
  'pthreadLoadQueueDepth',
  'pthread_load_queue_depth',
  'indirectDispatch',
  'indirect_dispatch',
  'dispatchMode',
  'dispatch_mode',
]);

export const DEFAULT_MAX_VALIDATION_ERRORS = 32;
export const MAX_VALIDATION_ERROR_MESSAGE_LENGTH = 256;
export const MAX_GPU_ADAPTER_LABEL_LENGTH = 96;
export const DEFAULT_TOGGLE_KEY = 'F3';
export const DEFAULT_MIN_RENDER_INTERVAL_MS = 0;
export const DEFAULT_GAMEPLAY_RENDER_INTERVAL_MS = 250;
export const HIDDEN_HUD_MIN_RENDER_INTERVAL_MS = 500;
export const SCRIPTED_INPUT_PRESET_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/i;
export const MAX_SIDE_MODULE_NAMES = 64;
export const SIDE_MODULE_LAYOUT_RE =
  /\bsplit-module\b[^()\r\n]*?\(\s*(\d+)\s+side\s+modules?\s*\)/i;
export const SIDE_MODULE_LOAD_RE =
  /\b(?:loading|loaded)\s+wasm\s+side\s+module\s*\(([^)\r\n]+)\)|\bwasm\s+side\s+module\s+loaded\s*\(([^)\r\n]+)\)/i;
export const RUNTIME_STARTING_RE =
  /\bloading\s+emscripten\s+wasm64\s+runtime\b|\blaunching\s+wasm64\s+runtime\b/i;
export const RUNTIME_INIT_RE =
  /\b(?:playgta6web\s+)?wasm64\s+runtime\s+initialized\b/i;
export const POST_INIT_BOOT_STAGE_RE =
  /\[(?:boot|wasm)\][^\r\n]*\b(TLS_INIT|CRT_INITTERM|ENTRY_CALL|XMEM_INIT|GDK_INIT|D3D12_CREATE_DEVICE|BINK_OPEN|FIRST_PRESENT|FIRST_VISIBLE_FRAME|START_SCREEN|INTRO_VIDEO|MAIN_MENU|IN_GAME)\b/i;
export const PROGRESS_LOG_FAILURE_RE = /\b(?:fail(?:ed|s|ure)?|error|abort(?:ed)?)\b/i;

export const CORE_BOOT_MILESTONES = Object.freeze([
  'PGIM_LOAD',
  'TLS_INIT',
  'CRT_INITTERM',
  'ENTRY_CALL',
  'XMEM_INIT',
  'GDK_INIT',
  'D3D12_CREATE_DEVICE',
  'BINK_OPEN',
  'FIRST_PRESENT',
]);

export const POST_PRESENT_BOOT_MILESTONES = Object.freeze([
  'FIRST_VISIBLE_FRAME',
  'START_SCREEN',
  'INTRO_VIDEO',
  'MAIN_MENU',
  'IN_GAME',
]);

export const POST_PRESENT_BOOT_MILESTONE_SET = new Set(POST_PRESENT_BOOT_MILESTONES);

export const BOOT_MILESTONES = Object.freeze([
  ...CORE_BOOT_MILESTONES,
  ...POST_PRESENT_BOOT_MILESTONES,
]);

export const BOOT_MILESTONE_INDEX = new Map(BOOT_MILESTONES.map((name, idx) => [name, idx]));

export const BOOT_STATUS_MILESTONE_RE = new RegExp(
  `\\bBoot\\s+(\\d+(?:\\.\\d+)?)%\\s*:\\s*(${BOOT_MILESTONES.join('|')})\\b`,
  'i'
);

export const BOOT_MILESTONE_TOKEN_RE = new RegExp(`\\b(${BOOT_MILESTONES.join('|')})\\b`, 'gi');

export const BOOT_MILESTONE_TIMING_KEYS = Object.freeze([
  'firstPresentMs',
  'firstVisibleFrameMs',
  'bootToStartScreenMs',
  'bootToIntroVideoMs',
  'bootToMainMenuMs',
  'bootToInGameMs',
]);

export const FPS_WINDOW_MS = 2000;
export const MAX_FPS_SAMPLES = 32;
export const MAX_FPS_CLOCK_JUMP_MS = 60000;
export const DEFAULT_AUDIO_SAMPLE_RATE_HZ = 48000;

export const PLAYABILITY_STATE = Object.freeze({
  BOOTING: 'BOOTING',
  FIRST_PRESENT: 'FIRST_PRESENT',
  START_SCREEN: 'START_SCREEN',
  INTRO_VIDEO: 'INTRO_VIDEO',
  MAIN_MENU: 'MAIN_MENU',
  IN_GAME: 'IN_GAME',
});

export const POST_INIT_BOOT_STAGES = Object.freeze(
  new Set([
    'TLS_INIT',
    'CRT_INITTERM',
    'ENTRY_CALL',
    'XMEM_INIT',
    'GDK_INIT',
    'D3D12_CREATE_DEVICE',
    'BINK_OPEN',
    'FIRST_PRESENT',
    ...POST_PRESENT_BOOT_MILESTONES,
  ])
);

export const BOOT_MODE_META = Object.freeze({
  [BOOT_MODE.REAL_WASM64]: Object.freeze({
    badgeText: 'Real Wasm64',
    badgeState: 'ok',
    statusLevel: 'ok',
    baseStatusText: 'Real Wasm64 Guest',
  }),
  [BOOT_MODE.SMOKE]: Object.freeze({
    badgeText: 'Smoke Demo',
    badgeState: 'warn',
    statusLevel: 'warn',
    baseStatusText: 'Smoke Demo (Synthetic WebGPU — Not Real Game)',
  }),
  [BOOT_MODE.IDLE]: Object.freeze({
    badgeText: 'Idle',
    badgeState: 'info',
    statusLevel: 'info',
    baseStatusText: 'Idle',
  }),
});

export const SUPPORTED_DISPLAY_ELEMENTS = Object.freeze([
  'hudRootEl',
  'rootEl',
  'hudRoot',
  'scriptedInputBadge',
  'scriptedInputBadgeEl',
  'scriptedInputStatusEl',
  'bootModeBadge',
  'bootStatusEl',
  'sideModuleStatusEl',
  'validationCountEl',
  'validationLatestEl',
  'validationBannerEl',
  'framesEl',
  'fpsEl',
  'pillFpsEl',
  'onePercentLowFpsEl',
  'p99FrameMsEl',
  'zeroCopyUploadsEl',
  'binkZeroCopyEl',
  'bootStageEl',
  'bootProgressBarEl',
  'bootProgressFillEl',
  'bootElapsedEl',
  'gpuAdapterEl',
  'gpuAdapterBadgeEl',
  'loadingAssetsBadgeEl',
  'loadingAssetsEl',
  'blackLoadingEl',
  'firstVisibleFrameEl',
  'audioStatusEl',
  'guestAudioStatusEl',
  'audioRingEl',
  'frameBudgetEl',
  'fps30BudgetEl',
  'dominantBottleneckEl',
  'bottleneckEl',
  'memoryStatsEl',
  'jsHeapEl',
  'gpuMemoryEl',
  'vramStatsEl',
  'wasmMemoryEl',
  'shaderStreamingEl',
  'swapchainColorModeEl',
  'ioMailboxLanesEl',
  'mailboxLanesEl',
  'opfsWarmBootEl',
  'opfsHitRateEl',
  'diagnosticsSummaryEl',
  'diagnosticsPanelEl',
  'diagnosticsContainerEl',
]);

export const HUD_ACTIONS = Object.freeze({
  CLEAR_OPFS_CACHE: 'clear_opfs_cache',
  EXPORT_SAVES: 'export_saves',
  IMPORT_SAVES: 'import_saves',
  TOGGLE_GPU_RECORDING: 'toggle_gpu_recording',
  EXPORT_GPU_TRACE: 'export_gpu_trace',
  EXPORT_CRASH_REPORT: 'export_crash_report',
  EXPORT_MISSING_SHADERS: 'export_missing_shaders',
  SWITCH_INPUT_PROFILE: 'switch_input_profile',
  TOGGLE_SMOKE_DEMO: 'toggle_smoke_demo',
  RESTART_SESSION: 'restart_session',
});

export const DEFAULT_FILENAMES = Object.freeze({
  USERDATA_BACKUP: 'playgta6-userdata-backup.json',
  GPU_TRACE: 'playgta6-capture.pg6trace',
  CRASH_REPORT: 'playgta6-diagnostic-report.json',
  MISSING_SHADERS: 'playgta6-missing-shaders.json',
});

export const SUPPORTED_BUTTON_BINDINGS = Object.freeze([
  ['clearCacheBtn', 'click'],
  ['exportSavesBtn', 'click'],
  ['recordTraceBtn', 'click'],
  ['exportTraceBtn', 'click'],
  ['exportCrashBtn', 'click'],
  ['exportMissingShadersBtn', 'click'],
  ['restartBtn', 'click'],
  ['smokeDemoBtn', 'click'],
  ['profileSelect', 'change'],
]);

export const ALLOWED_SWAPCHAIN_FORMATS = new Set([
  'bgra8unorm',
  'bgra8unorm-srgb',
  'rgba8unorm',
  'rgba8unorm-srgb',
  'rgba16float',
  'rgb10a2unorm',
  'rgb10a2uint',
  'rg11b10ufloat',
  'rgb9e5ufloat',
  'rgba32float',
  'r8unorm',
  'rg8unorm',
  'r16float',
  'rg16float',
  'r32float',
  'rg32float',
]);

export const ALLOWED_SWAPCHAIN_COLOR_MODES = new Set([
  'sdr-srgb',
  'sdr-linear',
  'sdr-tonemap',
  'sdr-passthrough',
  'direct-srgb',
  'srgb-encode',
  'hdr-linear',
  'hdr-tonemap',
  'hdr-tonemap-aces',
  'hdr-tonemap-reinhard',
  'hdr-scrgb',
  'hdr-pq',
]);

export const ALLOWED_TONE_MAP_MODES = new Set(['none', 'reinhard', 'aces']);
