'use strict';

// Bounded, zero-alloc-on-hot-path WebGPU render-state & per-pipeline diagnostic census for
// WgpuCommandProcessor so browser diagnostic reports and `tools/run_browser_boot.py` expose
// Native-Dawn-grade pipeline, bind-group, interstage, and warning observability.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuDiagnosticsSummary) and Node.js CommonJS (module.exports).

(function (root) {
  function resolveFrameBreakdownModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuFrameBreakdown) {
      return globalThis.PlayGta6WgpuFrameBreakdown;
    }
    if (root && typeof root === 'object' && root.PlayGta6WgpuFrameBreakdown) {
      return root.PlayGta6WgpuFrameBreakdown;
    }
    if (typeof require === 'function') {
      try {
        return require('./wgpu_frame_breakdown.js');
      } catch (_) {
        // Optional sibling module unavailable in isolated VM test context.
      }
    }
    return null;
  }

  const MAX_LIVE_RENDER_PIPELINES = 512;
  const MAX_LIVE_COMPUTE_PIPELINES = 256;
  const MAX_RETIRED_PIPELINES = 256;
  const MAX_BIND_GROUP_FLAGS = 4096;
  const MAX_LAYOUT_OVER_LIMIT_ROWS = 64;
  const MAX_SEEN_BGL_OVER_LIMIT_IDS = 1024;
  const MAX_SEEN_REMAP_WARNING_KEYS = 256;
  const MAX_WARNINGS = 32;
  const MAX_WARNING_LENGTH = 240;
  const MAX_NON_INTEGER_SLOTS = 16384;
  const MAX_VIEW_DIM_UNFIXABLE_KINDS = 64;
  const DEFAULT_PACKET_TIMING_SAMPLE_STRIDE = 60;
  const ZERO_STAGE_HASH_HEX = '0x0000000000000000';
  const NON_INT_SLOT_HASH_RE = /^(?:wgpk:(?:(?:vertex|fragment|compute):)?)?(?:0[xX])?([0-9a-fA-F]{1,16})$/;
  const NON_INT_SLOT_FORMAT_RE = /^[a-z0-9][a-z0-9_-]{0,47}$/;
  const VIEW_DIM_KIND_KEY_RE = /^[A-Za-z0-9_.:>-]{1,64}$/;

  const FULL_RENDER_STATE_INT_KEYS = Object.freeze([
    'computeDispatchCount',
    'computePipelineCount',
    'skippedComputeDispatchCount',
    'clampedComputeDispatchCount',
    'autoLayoutFallbacks',
    'rootSigGroup0Layouts',
    'legacyEntryPointRemaps',
    'depthCompareDefaults',
    'bindGroupKindMismatches',
    'bindGroupValidationFallbacks',
    'missingResourceFallbacks',
    'fallbackSamplersBound',
    'dynamicOffsetRemaps',
    'dynamicOffsetClamps',
    'skippedInvalidIndirectOps',
    'interstagePatchedPipelines',
    'interstageLocationRemapFixes',
    'interstageRemapCacheHits',
    'undersizedBufferZeroPads',
    'paddedBufferWriteSyncs',
    'asyncPipelineCompiles',
    'asyncPipelineFailures',
    'pendingAsyncPipelineSkips',
    'stageLimitLayoutSkips',
    'overLimitBindGroupLayouts',
    'overLimitPipelineLayouts',
    'remapLayoutsOverLimits',
    'remapOverLimitSkips',
    'viewDimDummySubstitutions',
    'viewDimCoercions',
  ]);

  const OVER_LIMIT_STAGE_MAP = Object.freeze({
    vertex: 'vertex',
    vs: 'vertex',
    fragment: 'fragment',
    fs: 'fragment',
    ps: 'fragment',
    compute: 'compute',
    cs: 'compute',
  });

  const OVER_LIMIT_RESOURCE_TYPE_MAP = Object.freeze({
    uniformbuffers: 'uniform_buffers',
    uniform_buffers: 'uniform_buffers',
    'uniform buffers': 'uniform_buffers',
    maxuniformbufferspershaderstage: 'uniform_buffers',
    storagebuffers: 'storage_buffers',
    storage_buffers: 'storage_buffers',
    'storage buffers': 'storage_buffers',
    maxstoragebufferspershaderstage: 'storage_buffers',
    sampledtextures: 'sampled_textures',
    sampled_textures: 'sampled_textures',
    'sampled textures': 'sampled_textures',
    maxsampledtexturespershaderstage: 'sampled_textures',
    samplers: 'samplers',
    maxsamplerspershaderstage: 'samplers',
    storagetextures: 'storage_textures',
    storage_textures: 'storage_textures',
    'storage textures': 'storage_textures',
    maxstoragetexturespershaderstage: 'storage_textures',
  });

  const LAYOUT_OVER_LIMIT_REASON_RE = /([a-zA-Z _]+?)\s+(\d+)\s*>\s*(\d+)\s*\(([a-zA-Z]+)\)/;
  const REMAP_OVER_LIMIT_WARNING_RE =
    /^auto-layout remap \(([^)]+)\): reflected group \d+ exceeds device per-stage limit \(([^)]+)\)/;
  const PIPELINE_KEY_ID_RE = /^(render|compute):(\d+)$/;

  function toNonNegInt(value, fallback = 0) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return fallback;
  }

  function sanitizeHashHex(value) {
    if (typeof value !== 'string' || value.length === 0) return null;
    const trimmed = value.trim();
    if (/^0x[0-9a-fA-F]{1,16}$/.test(trimmed)) {
      return trimmed.toLowerCase();
    }
    if (/^[0-9a-fA-F]{8,16}$/.test(trimmed)) {
      return `0x${trimmed.toLowerCase()}`;
    }
    return null;
  }

  function sanitizeShortToken(value, maxLen = 40) {
    if (typeof value !== 'string' || value.length === 0) return null;
    const cleaned = value.replace(/[^A-Za-z0-9_.:/-]/g, '').slice(0, maxLen);
    return cleaned.length > 0 ? cleaned : null;
  }

  function sanitizeWarningText(value) {
    if (typeof value !== 'string') return null;
    // Redact any accidental Windows or POSIX local file paths.
    let s = value
      .replace(/[A-Za-z]:\\[^\s"'`]+/g, '<path>')
      .replace(/\/(?:Users|home|var|tmp|opt|mnt)\/[^\s"'`]+/g, '<path>')
      .replace(/[\r\n\t]+/g, ' ')
      .trim();
    if (s.length === 0) return null;
    if (s.length > MAX_WARNING_LENGTH) {
      s = `${s.slice(0, MAX_WARNING_LENGTH - 3)}...`;
    }
    return s;
  }

  function normalizeNonIntegerSlotHash(value) {
    if (typeof value === 'string') {
      const m = NON_INT_SLOT_HASH_RE.exec(value.trim());
      if (!m) return null;
      const full = `0x${m[1].toLowerCase().padStart(16, '0')}`;
      return full === ZERO_STAGE_HASH_HEX ? null : full;
    }
    if (typeof value === 'bigint') {
      if (value <= 0n || value > 0xffffffffffffffffn) return null;
      return `0x${value.toString(16).padStart(16, '0')}`;
    }
    if (typeof value === 'number') {
      if (!Number.isSafeInteger(value) || value <= 0) return null;
      return `0x${value.toString(16).padStart(16, '0')}`;
    }
    return null;
  }

  function normalizeNonIntegerSlotStage(stage) {
    if (stage === undefined || stage === null || stage === '') return '';
    if (stage === 0) return 'vertex';
    if (stage === 1) return 'fragment';
    if (stage === 2) return 'compute';
    if (typeof stage !== 'string') return null;
    const key = stage.trim().toLowerCase();
    if (key.length === 0) return '';
    return Object.prototype.hasOwnProperty.call(OVER_LIMIT_STAGE_MAP, key)
      ? OVER_LIMIT_STAGE_MAP[key]
      : null;
  }

  function sanitizeSampleTypeHintsConflictSummary(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    return {
      nonIntegerCount: toNonNegInt(raw.nonIntegerCount, 0),
      demotedCount: toNonNegInt(raw.demotedCount, 0),
      blockedCount: toNonNegInt(raw.blockedCount, 0),
      maxNonIntegerSlots: toNonNegInt(raw.maxNonIntegerSlots, 0),
      truncated: Boolean(raw.truncated),
    };
  }

  function sanitizeNonIntegerSlots(rawSlots) {
    if (!Array.isArray(rawSlots) || rawSlots.length === 0) return null;
    const out = [];
    for (let i = 0; i < rawSlots.length && out.length < MAX_NON_INTEGER_SLOTS; i += 1) {
      const entry = rawSlots[i];
      if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
      const hash = normalizeNonIntegerSlotHash(entry.hash);
      if (!hash) continue;
      const stage = normalizeNonIntegerSlotStage(entry.stage);
      if (stage === null) continue;
      const group = entry.group;
      const binding = entry.binding;
      if (
        typeof group !== 'number' ||
        !Number.isInteger(group) ||
        group < 0 ||
        group > 0xffffffff ||
        typeof binding !== 'number' ||
        !Number.isInteger(binding) ||
        binding < 0 ||
        binding > 0xffffffff
      ) {
        continue;
      }
      let format = '';
      if (typeof entry.format === 'string') {
        const norm = entry.format.trim().toLowerCase();
        if (norm.length > 0 && norm !== 'undefined' && NON_INT_SLOT_FORMAT_RE.test(norm)) {
          format = norm;
        }
      }
      out.push({ hash, stage, group, binding, format });
    }
    return out.length > 0 ? out : null;
  }

  function isSafeViewDimKindKey(k) {
    return (
      typeof k === 'string' &&
      k !== '__proto__' &&
      k !== 'constructor' &&
      k !== 'prototype' &&
      VIEW_DIM_KIND_KEY_RE.test(k)
    );
  }

  function sanitizeViewDimUnfixableKinds(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const out = {};
    let count = 0;
    if (raw instanceof Map) {
      for (const [k, v] of raw.entries()) {
        if (count >= MAX_VIEW_DIM_UNFIXABLE_KINDS) break;
        if (isSafeViewDimKindKey(k)) {
          out[k] = toNonNegInt(v, 0);
          count += 1;
        }
      }
    } else {
      const keys = Object.keys(raw);
      for (let i = 0; i < keys.length && count < MAX_VIEW_DIM_UNFIXABLE_KINDS; i += 1) {
        const k = keys[i];
        if (isSafeViewDimKindKey(k)) {
          out[k] = toNonNegInt(raw[k], 0);
          count += 1;
        }
      }
    }
    return out;
  }

  function extractFullRenderStateStats(renderStateTelemetry) {
    const src =
      renderStateTelemetry && typeof renderStateTelemetry === 'object' ? renderStateTelemetry : null;
    const out = {};
    for (let i = 0; i < FULL_RENDER_STATE_INT_KEYS.length; i += 1) {
      const k = FULL_RENDER_STATE_INT_KEYS[i];
      out[k] = src ? toNonNegInt(src[k], 0) : 0;
    }
    const reasons = src && src.bindGroupValidationFallbackReasons;
    if (reasons && typeof reasons === 'object') {
      const outReasons = {};
      for (const k of Object.keys(reasons)) {
        if (/^[a-z0-9_]{1,48}$/.test(k)) outReasons[k] = toNonNegInt(reasons[k], 0);
      }
      out.bindGroupValidationFallbackReasons = outReasons;
    }
    const viewDimKinds = sanitizeViewDimUnfixableKinds(src && src.viewDimUnfixableKinds);
    if (viewDimKinds !== null) {
      out.viewDimUnfixableKinds = viewDimKinds;
    }
    const conflictSummary = sanitizeSampleTypeHintsConflictSummary(
      src && src.sampleTypeHintsConflictSummary
    );
    if (conflictSummary !== null) {
      out.sampleTypeHintsConflictSummary = conflictSummary;
    }
    const nonIntegerSlots = sanitizeNonIntegerSlots(src && src.nonIntegerSlots);
    if (nonIntegerSlots !== null) {
      out.nonIntegerSlots = nonIntegerSlots;
    }
    const rawWarnings = src && Array.isArray(src.warnings) ? src.warnings : null;
    if (rawWarnings && rawWarnings.length > 0) {
      const warnings = [];
      for (let i = 0; i < rawWarnings.length && warnings.length < MAX_WARNINGS; i += 1) {
        const clean = sanitizeWarningText(rawWarnings[i]);
        if (clean) warnings.push(clean);
      }
      out.warnings = warnings;
    } else {
      out.warnings = [];
    }
    return out;
  }

  function evictOldestIfFull(map, limit) {
    while (map.size >= limit) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) break;
      map.delete(oldestKey);
    }
  }

  function formatRenderPipelineRecord(rec) {
    return {
      id: rec.id,
      vsHash: rec.vsHash,
      fsHash: rec.fsHash,
      draws: rec.draws,
      skippedDraws: rec.skippedDraws,
      drawsWithDummyBindings: rec.drawsWithDummyBindings,
      drawsWithZeroPadCbv: rec.drawsWithZeroPadCbv,
      isRealPack: rec.isRealPack,
      isFallback: rec.isFallback,
      fallbackProfile: rec.fallbackProfile,
      autoLayoutRemap: rec.autoLayoutRemap,
      interstagePatched: rec.interstagePatched,
      colorTargetCount: rec.colorTargetCount,
      format: rec.format,
      hasDepth: rec.hasDepth,
      topology: rec.topology,
    };
  }

  function formatComputePipelineRecord(rec) {
    return {
      id: rec.id,
      csHash: rec.csHash,
      dispatches: rec.dispatches,
      skippedDispatches: rec.skippedDispatches,
      autoLayoutRemap: rec.autoLayoutRemap,
    };
  }

  function normalizeOverLimitStage(raw) {
    if (typeof raw !== 'string' || raw.length === 0) return 'unknown';
    const key = raw.trim().toLowerCase();
    return Object.prototype.hasOwnProperty.call(OVER_LIMIT_STAGE_MAP, key)
      ? OVER_LIMIT_STAGE_MAP[key]
      : 'unknown';
  }

  function normalizeOverLimitResourceType(raw) {
    if (typeof raw !== 'string' || raw.length === 0) return 'unknown';
    const trimmed = raw.trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(OVER_LIMIT_RESOURCE_TYPE_MAP, trimmed)) {
      return OVER_LIMIT_RESOURCE_TYPE_MAP[trimmed];
    }
    const compact = trimmed.replace(/[^a-z0-9]/g, '');
    if (Object.prototype.hasOwnProperty.call(OVER_LIMIT_RESOURCE_TYPE_MAP, compact)) {
      return OVER_LIMIT_RESOURCE_TYPE_MAP[compact];
    }
    return sanitizeShortToken(trimmed.replace(/\s+/g, '_'), 32) || 'unknown';
  }

  function parseOverLimitReason(reason, out = null) {
    if (typeof reason !== 'string' || reason.length === 0) return null;
    const m = LAYOUT_OVER_LIMIT_REASON_RE.exec(reason);
    if (!m) return null;
    const target = out || { stage: 'unknown', resourceType: 'unknown', needed: 0, limit: 0 };
    target.resourceType = normalizeOverLimitResourceType(m[1]);
    target.needed = toNonNegInt(Number(m[2]), 0);
    target.limit = toNonNegInt(Number(m[3]), 0);
    target.stage = normalizeOverLimitStage(m[4]);
    return target;
  }

  function resolveShaderHashFromEntry(entry) {
    if (!entry || typeof entry !== 'object') return null;
    return sanitizeHashHex(entry.requestedHash || entry.resolvedHash || entry.hashHex || null);
  }

  function resolveRenderStateExtension(proc) {
    if (!proc || typeof proc !== 'object') return null;
    return proc.extension || proc.renderStateProcessor || proc._renderStatePackets || null;
  }

  function formatLayoutOverLimitRow(rec) {
    return {
      vsHash: rec.vsHash,
      fsHash: rec.fsHash,
      csHash: rec.csHash,
      stage: rec.stage,
      resourceType: rec.resourceType,
      needed: rec.needed,
      limit: rec.limit,
      pipelines: rec.pipelines,
    };
  }

  function compareLayoutOverLimitRows(a, b) {
    const overA = a.needed > a.limit ? a.needed - a.limit : 0;
    const overB = b.needed > b.limit ? b.needed - b.limit : 0;
    if (overB !== overA) return overB - overA;
    if (b.pipelines !== a.pipelines) return b.pipelines - a.pipelines;
    if (b.needed !== a.needed) return b.needed - a.needed;
    const keyA = `${a.vsHash || ''}|${a.fsHash || ''}|${a.csHash || ''}|${a.stage}|${a.resourceType}`;
    const keyB = `${b.vsHash || ''}|${b.fsHash || ''}|${b.csHash || ''}|${b.stage}|${b.resourceType}`;
    return keyA < keyB ? -1 : keyA > keyB ? 1 : 0;
  }

  function toOptionalNonNegInt(value) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return null;
  }

  function buildShaderModuleLruSummary(processor) {
    if (!processor || typeof processor !== 'object') return null;
    const lru = processor._shaderModuleLru || processor.shaderModuleLru || null;
    if (!lru || typeof lru !== 'object') return null;
    let raw = null;
    if (typeof lru.getTelemetry === 'function') {
      try {
        raw = lru.getTelemetry();
      } catch (_) {
        raw = null;
      }
    }
    if ((!raw || typeof raw !== 'object') && typeof lru.getStats === 'function') {
      try {
        raw = lru.getStats();
      } catch (_) {
        raw = null;
      }
    }
    if (!raw || typeof raw !== 'object') {
      raw = lru;
    }
    const rawMax =
      raw.maxLive !== undefined
        ? raw.maxLive
        : raw.capacity !== undefined
          ? raw.capacity
          : raw.maxEntries !== undefined
            ? raw.maxEntries
            : lru.maxLive;
    const maxEntries = toOptionalNonNegInt(rawMax);
    const live = toNonNegInt(
      raw.liveCount !== undefined
        ? raw.liveCount
        : raw.live !== undefined
          ? raw.live
          : raw.residentCount,
      0
    );
    const peakLive = toNonNegInt(
      raw.peakLiveCount !== undefined
        ? raw.peakLiveCount
        : raw.peakLive !== undefined
          ? raw.peakLive
          : raw.peak,
      0
    );
    const pinned = toNonNegInt(raw.pinnedCount !== undefined ? raw.pinnedCount : raw.pinned, 0);
    const evictions = toNonNegInt(raw.evictions !== undefined ? raw.evictions : raw.evicted, 0);
    const rematerializations = toNonNegInt(raw.rematerializations, 0);
    const rawTrackedWgslBytes =
      raw.wgslBytes !== undefined
        ? raw.wgslBytes
        : raw.residentWgslBytes !== undefined
          ? raw.residentWgslBytes
          : raw.residentBytes !== undefined
            ? raw.residentBytes
            : raw.liveWgslBytes;
    let liveWgslBytes = toNonNegInt(rawTrackedWgslBytes, 0);
    if (
      liveWgslBytes === 0 &&
      live > 0 &&
      lru._entries instanceof Map &&
      processor.shaderModules instanceof Map
    ) {
      for (const id of lru._entries.keys()) {
        const entry = processor.shaderModules.get(id);
        if (!entry) continue;
        if (
          typeof entry._compiledWgslBytes === 'number' &&
          Number.isFinite(entry._compiledWgslBytes) &&
          entry._compiledWgslBytes > 0
        ) {
          liveWgslBytes += Math.floor(entry._compiledWgslBytes);
        } else if (
          typeof entry.wgslBytes === 'number' &&
          Number.isFinite(entry.wgslBytes) &&
          entry.wgslBytes > 0
        ) {
          liveWgslBytes += Math.floor(entry.wgslBytes);
        } else if (typeof entry.code === 'string' && entry.code.length > 0) {
          liveWgslBytes += entry.code.length;
        } else if (typeof entry.codeLen === 'number' && Number.isFinite(entry.codeLen) && entry.codeLen > 0) {
          liveWgslBytes += Math.floor(entry.codeLen);
        }
      }
    }
    const rawMaxWgslBytes =
      raw.maxWgslBytes !== undefined
        ? raw.maxWgslBytes
        : raw.maxBytes !== undefined
          ? raw.maxBytes
          : lru.maxWgslBytes !== undefined
            ? lru.maxWgslBytes
            : lru.maxBytes;
    const maxWgslBytes = toOptionalNonNegInt(rawMaxWgslBytes);
    const rawHits =
      processor._shaderModuleLruHits !== undefined ? processor._shaderModuleLruHits : raw.hits;
    const rawMisses =
      processor._shaderModuleLruMisses !== undefined ? processor._shaderModuleLruMisses : raw.misses;
    return {
      live,
      capacity: maxEntries,
      peak: peakLive,
      pinned,
      evictions,
      rematerializations,
      wgslBytes: liveWgslBytes,
      maxWgslBytes,
      evicted: evictions,
      maxEntries,
      maxLive: maxEntries,
      liveCount: live,
      peakLive,
      peakLiveCount: peakLive,
      pinnedCount: pinned,
      hits: toNonNegInt(rawHits, 0),
      misses: toNonNegInt(rawMisses, 0),
      liveWgslBytes,
    };
  }

  class WgpuDiagnosticsTracker {
    constructor(options = {}) {
      this._maxRender = toNonNegInt(options.maxRenderPipelines, MAX_LIVE_RENDER_PIPELINES) || MAX_LIVE_RENDER_PIPELINES;
      this._maxCompute = toNonNegInt(options.maxComputePipelines, MAX_LIVE_COMPUTE_PIPELINES) || MAX_LIVE_COMPUTE_PIPELINES;
      this._maxRetired = toNonNegInt(options.maxRetiredPipelines, MAX_RETIRED_PIPELINES) || MAX_RETIRED_PIPELINES;
      this._maxBgFlags = toNonNegInt(options.maxBindGroupFlags, MAX_BIND_GROUP_FLAGS) || MAX_BIND_GROUP_FLAGS;
      this._maxLayoutOverLimitRows =
        toNonNegInt(options.maxLayoutOverLimitRows, MAX_LAYOUT_OVER_LIMIT_ROWS) ||
        MAX_LAYOUT_OVER_LIMIT_ROWS;
      this._processor =
        options.processor && typeof options.processor === 'object' ? options.processor : null;

      this._renderPipelines = new Map();
      this._computePipelines = new Map();
      this._retiredRender = new Map();
      this._retiredCompute = new Map();
      // Packed integer flags per bind group id: bit 0 = hasDummyBindings, bit 1 = hasZeroPadCbv
      this._bindGroupFlags = new Map();
      // Bounded (max 64 unique rows) per-shader/stage/resource over-limit layout census.
      this._layoutOverLimitRows = new Map();
      this._layoutOverLimitPipelines = 0;
      this._overLimitBindGroupLayouts = 0;
      this._overLimitPipelineLayouts = 0;
      this._layoutOverLimitRowsDropped = 0;
      this._seenBglOverLimitIds = new Set();
      this._seenRemapWarningKeys = new Set();
      this._reasonScratch = { stage: 'unknown', resourceType: 'unknown', needed: 0, limit: 0 };

      const fbMod =
        options.frameBreakdownModule && typeof options.frameBreakdownModule === 'object'
          ? options.frameBreakdownModule
          : resolveFrameBreakdownModule();
      this._fbMod = fbMod;
      this._quarantine =
        options.shaderQuarantine && typeof options.shaderQuarantine === 'object'
          ? options.shaderQuarantine
          : fbMod && typeof fbMod.ShaderQuarantine === 'function'
            ? new fbMod.ShaderQuarantine({
                skipShaders: options.skipShaders,
                safeSkips: options.safeSkips === true,
              })
            : null;
      this._frameBreakdown =
        options.frameBreakdown && typeof options.frameBreakdown === 'object'
          ? options.frameBreakdown
          : fbMod && typeof fbMod.FrameBreakdownTracker === 'function'
            ? new fbMod.FrameBreakdownTracker(options.frameBreakdownOptions || {})
            : null;
      this._memoryTimeline =
        options.memoryTimeline && typeof options.memoryTimeline === 'object'
          ? options.memoryTimeline
          : fbMod && typeof fbMod.MemoryTimeline === 'function'
            ? new fbMod.MemoryTimeline(options.memoryTimelineOptions || {})
            : null;
      this._activeComputePipelineId = null;
      this._timelineOriginMs = null;
      // Packet & draw timing gate (#2419 Wave 6G-2):
      // - true: time every heavy packet (including DISPATCH_COMPUTE/INDIRECT) and draw on every frame.
      // - false: never take per-packet / per-draw performance.now() timestamps.
      // - null (default when omitted): sample frame 0 and 1-in-N frames (default 60) so single-frame
      //   diagnostics/tests preserve full timings while steady-state gameplay cuts ~98.3% of clock calls.
      this._detailedPacketTiming =
        options.enableDetailedPacketTiming === true
          ? true
          : options.enableDetailedPacketTiming === false
            ? false
            : null;
      const rawStride = toNonNegInt(
        options.packetTimingSampleStride,
        DEFAULT_PACKET_TIMING_SAMPLE_STRIDE
      );
      this._packetTimingSampleStride = rawStride > 0 ? rawStride : DEFAULT_PACKET_TIMING_SAMPLE_STRIDE;
      this._packetTimingFrameIndex = 0;
      this._timingActiveThisFrame = this._detailedPacketTiming !== false;
    }

    get detailedPacketTiming() {
      return this._detailedPacketTiming;
    }

    get packetTimingSampleStride() {
      return this._packetTimingSampleStride;
    }

    get timingActiveThisFrame() {
      return this._timingActiveThisFrame;
    }

    setDetailedPacketTiming(enabled, sampleStride) {
      this._detailedPacketTiming = enabled === true ? true : enabled === false ? false : null;
      if (sampleStride !== undefined) {
        const s = toNonNegInt(sampleStride, DEFAULT_PACKET_TIMING_SAMPLE_STRIDE);
        this._packetTimingSampleStride = s > 0 ? s : DEFAULT_PACKET_TIMING_SAMPLE_STRIDE;
      }
      this._timingActiveThisFrame =
        this._detailedPacketTiming === true ||
        (this._detailedPacketTiming === null &&
          this._packetTimingFrameIndex % this._packetTimingSampleStride === 0);
    }

    configureShaderQuarantine(options = {}) {
      if (!this._quarantine) return;
      this._quarantine.configure(options);
      for (const rec of this._renderPipelines.values()) {
        this._quarantine.registerRenderPipeline(rec.id, rec.vsHash, rec.fsHash);
      }
      for (const rec of this._computePipelines.values()) {
        this._quarantine.registerComputePipeline(rec.id, rec.csHash);
      }
    }

    isShaderQuarantined(hash) {
      return Boolean(this._quarantine && this._quarantine.isShaderQuarantined(hash));
    }

    isPipelineQuarantined(vsHash, fsHash, csHash) {
      return Boolean(this._quarantine && this._quarantine.isPipelineQuarantined(vsHash, fsHash, csHash));
    }

    shouldSkipRenderDraw(pipelineId) {
      if (!this._quarantine || !this._quarantine.isRenderPipelineIdQuarantined(pipelineId)) {
        return false;
      }
      this._quarantine.recordSkippedDrawByPipelineId(pipelineId);
      this.recordDraw(pipelineId, true, 0);
      return true;
    }

    recordPassCmdDraw(durationMs) {
      if (!this._frameBreakdown) return;
      const kind = this._fbMod && this._fbMod.PASS_CMD_KIND ? this._fbMod.PASS_CMD_KIND.DRAWS : 0;
      this._frameBreakdown.recordPassCmd(kind, durationMs, 1);
    }

    // Zero-alloc per-packet hook: tracks active compute pipeline for quarantine skipping.
    beforePacket(opcode, view, payloadOffset, payloadBytes) {
      if (opcode === 20) {
        // SET_COMPUTE_PIPELINE
        if (view && payloadBytes >= 4) {
          this._activeComputePipelineId = view.getUint32(payloadOffset, true);
        }
        return false;
      }
      if (opcode === 21 || opcode === 38) {
        // DISPATCH_COMPUTE / DISPATCH_INDIRECT
        const cid = this._activeComputePipelineId;
        if (this._quarantine && cid !== null && this._quarantine.isComputePipelineIdQuarantined(cid)) {
          this._quarantine.recordSkippedDispatchByPipelineId(cid);
          this.recordComputeDispatch(cid, true);
          return true;
        }
      }
      return false;
    }

    needsDrawTiming() {
      return this._timingActiveThisFrame;
    }

    // Only time heavy packet categories on active timing frames to avoid ~65k/frame clock overhead.
    needsPacketTiming(opcode) {
      if (!this._timingActiveThisFrame) return false;
      if (opcode === 21 || opcode === 38) {
        // DISPATCH_COMPUTE / DISPATCH_INDIRECT only enqueue into _passCommands (~50 ns);
        // time only when explicit detailed packet timing is enabled.
        return this._detailedPacketTiming === true;
      }
      return (
        opcode === 4 || // WRITE_BUFFER
        opcode === 13 || // WRITE_TEXTURE
        opcode === 15 || // CREATE_BIND_GROUP
        opcode === 22 || // CREATE_BIND_GROUP_LAYOUT
        opcode === 32 || // CREATE_BIND_GROUP2
        opcode === 62 || // COPY_TEXTURE
        opcode === 63 // CLEAR_TEXTURE
      );
    }

    // Zero-alloc per-packet timing/count accumulator for frame_breakdown & pass_cmd_ms.
    afterPacket(opcode, durationMs) {
      if (!this._frameBreakdown) return;
      switch (opcode) {
        case 7: // PRESENT (timed in recordPresentFlush)
          return;
        case 15: // CREATE_BIND_GROUP
        case 22: // CREATE_BIND_GROUP_LAYOUT
        case 32: // CREATE_BIND_GROUP2
          this._frameBreakdown.recordPhase(1, durationMs); // BIND_GROUPS
          return;
        case 2: // CLEAR_COLOR
        case 4: // WRITE_BUFFER
        case 13: // WRITE_TEXTURE
        case 62: // COPY_TEXTURE
        case 63: // CLEAR_TEXTURE
          this._frameBreakdown.recordPhase(2, durationMs); // UPLOADS_AND_CLEARS
          this._frameBreakdown.recordPassCmd(4, durationMs, 1); // COPIES_AND_CLEARS
          return;
        case 16: // SET_BIND_GROUP
        case 33: // SET_BIND_GROUP2
          this._frameBreakdown.recordPassCmd(2, durationMs, 1); // BIND_GROUPS
          return;
        case 9: // SET_PIPELINE
        case 20: // SET_COMPUTE_PIPELINE
          this._frameBreakdown.recordPassCmd(3, durationMs, 1); // PIPELINE_SETS
          return;
        case 21: // DISPATCH_COMPUTE
        case 38: // DISPATCH_INDIRECT
          this._frameBreakdown.recordPhase(3, durationMs); // PASS_ENCODE
          this._frameBreakdown.recordPassCmd(1, durationMs, 1); // DISPATCHES
          return;
        default:
          if (durationMs > 0) {
            this._frameBreakdown.recordPhase(0, durationMs); // PACKET_DECODE
          }
          return;
      }
    }

    // Zero-alloc on non-sampled frames; records present flush breakdown + throttled memory_timeline.
    recordPresentFlush(processor, startMs, endMs) {
      const flushMs =
        typeof startMs === 'number' && typeof endMs === 'number' && endMs >= startMs
          ? endMs - startMs
          : 0;
      const frame =
        processor && typeof processor.frameCount === 'number' && Number.isFinite(processor.frameCount)
          ? Math.floor(processor.frameCount)
          : 0;
      if (this._frameBreakdown) {
        if (flushMs > 0) {
          this._frameBreakdown.recordPhase(3, flushMs); // PASS_ENCODE
        }
        this._frameBreakdown.endFrame(frame, endMs);
      }
      if (this._memoryTimeline && this._fbMod && typeof this._fbMod.sampleProcessorMemory === 'function') {
        const nowMs = typeof endMs === 'number' && Number.isFinite(endMs) ? endMs : 0;
        if (this._timelineOriginMs === null) {
          this._timelineOriginMs = nowMs;
        }
        const elapsedMs = nowMs >= this._timelineOriginMs ? nowMs - this._timelineOriginMs : 0;
        if (this._memoryTimeline.shouldSample(frame, elapsedMs)) {
          this._memoryTimeline.recordSample(
            this._fbMod.sampleProcessorMemory(processor, frame, elapsedMs)
          );
        }
      }
      this._packetTimingFrameIndex += 1;
      this._timingActiveThisFrame =
        this._detailedPacketTiming === true ||
        (this._detailedPacketTiming === null &&
          this._packetTimingFrameIndex % this._packetTimingSampleStride === 0);
    }

    recordRenderPipeline(id, info = {}) {
      if (!Number.isInteger(id) || id <= 0) return;
      if (!this._renderPipelines.has(id)) {
        evictOldestIfFull(this._renderPipelines, this._maxRender);
      }
      const vsHash = sanitizeHashHex(info.vsHash);
      const fsHash = sanitizeHashHex(info.fsHash);
      this._renderPipelines.set(id, {
        id,
        vsHash,
        fsHash,
        isRealPack: Boolean(info.isRealPack),
        isFallback: Boolean(info.isFallback),
        fallbackProfile: sanitizeShortToken(info.fallbackProfile, 40),
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
        interstagePatched: Boolean(info.interstagePatched),
        colorTargetCount: toNonNegInt(info.colorTargetCount, 0),
        format: sanitizeShortToken(info.format, 32),
        hasDepth: Boolean(info.hasDepth),
        topology: sanitizeShortToken(info.topology, 24),
        draws: 0,
        skippedDraws: 0,
        drawsWithDummyBindings: 0,
        drawsWithZeroPadCbv: 0,
      });
      if (this._quarantine) {
        this._quarantine.registerRenderPipeline(id, vsHash, fsHash);
      }
      this._noteOverLimitForRenderPipeline(id, vsHash, fsHash, info);
    }

    recordComputePipeline(id, info = {}) {
      if (!Number.isInteger(id) || id <= 0) return;
      if (!this._computePipelines.has(id)) {
        evictOldestIfFull(this._computePipelines, this._maxCompute);
      }
      const csHash = sanitizeHashHex(info.csHash);
      this._computePipelines.set(id, {
        id,
        csHash,
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
        dispatches: 0,
        skippedDispatches: 0,
      });
      if (this._quarantine) {
        this._quarantine.registerComputePipeline(id, csHash);
      }
      this._noteOverLimitForComputePipeline(id, csHash, info);
    }

    attachProcessor(processor) {
      this._processor = processor && typeof processor === 'object' ? processor : null;
    }

    // Bounded (max 64 unique rows) over-limit bind-group / pipeline layout recorder.
    // Duplicate keys update in-place with zero row object allocation; new keys past the cap
    // increment `rowsDropped` without allocating.
    recordLayoutOverLimit(entry = {}) {
      if (!entry || typeof entry !== 'object') return false;
      const vsHash = sanitizeHashHex(entry.vsHash !== undefined ? entry.vsHash : entry.vs);
      const fsHash = sanitizeHashHex(entry.fsHash !== undefined ? entry.fsHash : entry.fs);
      const csHash = sanitizeHashHex(entry.csHash !== undefined ? entry.csHash : entry.cs);

      let stage =
        typeof entry.stage === 'string' && entry.stage.length > 0
          ? normalizeOverLimitStage(entry.stage)
          : null;
      const rawType =
        entry.resourceType !== undefined
          ? entry.resourceType
          : entry.type !== undefined
            ? entry.type
            : entry.category;
      let resourceType =
        typeof rawType === 'string' && rawType.length > 0
          ? normalizeOverLimitResourceType(rawType)
          : null;
      let needed = toNonNegInt(
        entry.needed !== undefined ? entry.needed : entry.count,
        0
      );
      let limit = toNonNegInt(entry.limit, 0);

      if (
        typeof entry.reason === 'string' &&
        entry.reason.length > 0 &&
        (!stage || !resourceType || (needed === 0 && limit === 0))
      ) {
        const parsed = parseOverLimitReason(entry.reason, this._reasonScratch);
        if (parsed) {
          if (!stage) stage = parsed.stage;
          if (!resourceType) resourceType = parsed.resourceType;
          if (needed === 0) needed = parsed.needed;
          if (limit === 0) limit = parsed.limit;
        }
      }
      if (!stage) stage = 'unknown';
      if (!resourceType) resourceType = 'unknown';

      const isBgl = entry.isBindGroupLayout === true;
      const isPl = entry.isPipelineLayout === true;
      const hasExplicitPipelines = entry.pipelines !== undefined && entry.pipelines !== null;
      const pipelineInc = hasExplicitPipelines
        ? toNonNegInt(entry.pipelines, 0)
        : isBgl || isPl
          ? 0
          : 1;
      const counterInc = pipelineInc > 0 ? pipelineInc : 1;
      if (isBgl) {
        this._overLimitBindGroupLayouts += counterInc;
      } else if (isPl) {
        this._overLimitPipelineLayouts += counterInc;
        if (pipelineInc > 0) {
          this._layoutOverLimitPipelines += pipelineInc;
        }
      } else {
        this._layoutOverLimitPipelines += counterInc;
      }

      const key = `${vsHash || ''}|${fsHash || ''}|${csHash || ''}|${stage}|${resourceType}`;
      const existing = this._layoutOverLimitRows.get(key);
      if (existing) {
        existing.pipelines += pipelineInc;
        if (needed > existing.needed) existing.needed = needed;
        if (limit > 0) existing.limit = limit;
        return true;
      }
      if (this._layoutOverLimitRows.size >= this._maxLayoutOverLimitRows) {
        this._layoutOverLimitRowsDropped += 1;
        return false;
      }
      this._layoutOverLimitRows.set(key, {
        vsHash,
        fsHash,
        csHash,
        stage,
        resourceType,
        needed,
        limit,
        pipelines: pipelineInc,
      });
      return true;
    }

    _noteOverLimitForRenderPipeline(id, vsHash, fsHash, info) {
      if (info && info.overLimits === true) {
        this.recordLayoutOverLimit({
          vsHash,
          fsHash,
          csHash: null,
          stage: info.overLimitStage,
          resourceType: info.overLimitResourceType,
          needed: info.overLimitNeeded,
          limit: info.overLimitLimit,
          reason: info.overLimitsReason,
        });
        return;
      }
      const proc = this._processor;
      if (!proc) return;
      const pipeMeta = proc._pipelineMeta && typeof proc._pipelineMeta.get === 'function'
        ? proc._pipelineMeta.get(id)
        : null;
      if (!pipeMeta || !pipeMeta.layoutId) return;
      const rs = resolveRenderStateExtension(proc);
      const layoutMeta =
        rs && rs.pipelineLayoutMeta && typeof rs.pipelineLayoutMeta.get === 'function'
          ? rs.pipelineLayoutMeta.get(pipeMeta.layoutId)
          : null;
      if (layoutMeta && layoutMeta.overLimits === true) {
        this.recordLayoutOverLimit({
          vsHash,
          fsHash,
          csHash: null,
          reason: layoutMeta.overLimitsReason,
        });
      }
    }

    _noteOverLimitForComputePipeline(id, csHash, info) {
      if (info && info.overLimits === true) {
        this.recordLayoutOverLimit({
          vsHash: null,
          fsHash: null,
          csHash,
          stage: info.overLimitStage,
          resourceType: info.overLimitResourceType,
          needed: info.overLimitNeeded,
          limit: info.overLimitLimit,
          reason: info.overLimitsReason,
        });
        return;
      }
      const proc = this._processor;
      if (!proc) return;
      const rs = resolveRenderStateExtension(proc);
      const cMeta =
        rs && rs.computePipelineMeta && typeof rs.computePipelineMeta.get === 'function'
          ? rs.computePipelineMeta.get(id)
          : null;
      if (!cMeta || !cMeta.layoutId) return;
      const layoutMeta =
        rs.pipelineLayoutMeta && typeof rs.pipelineLayoutMeta.get === 'function'
          ? rs.pipelineLayoutMeta.get(cMeta.layoutId)
          : null;
      if (layoutMeta && layoutMeta.overLimits === true) {
        this.recordLayoutOverLimit({
          vsHash: null,
          fsHash: null,
          csHash,
          reason: layoutMeta.overLimitsReason,
        });
      }
    }

    _resolvePipelineHashesByKey(proc, rs, pipelineKey) {
      const m = PIPELINE_KEY_ID_RE.exec(pipelineKey);
      if (!m) return { vsHash: null, fsHash: null, csHash: null };
      const kind = m[1];
      const pid = Number(m[2]);
      if (kind === 'render') {
        const tracked = this._renderPipelines.get(pid);
        if (tracked) {
          return { vsHash: tracked.vsHash, fsHash: tracked.fsHash, csHash: null };
        }
        const meta = proc && proc._pipelineMeta && proc._pipelineMeta.get(pid);
        if (meta && proc.shaderModules) {
          return {
            vsHash: resolveShaderHashFromEntry(proc.shaderModules.get(meta.vsShaderId)),
            fsHash: resolveShaderHashFromEntry(proc.shaderModules.get(meta.fsShaderId)),
            csHash: null,
          };
        }
      } else if (kind === 'compute') {
        const tracked = this._computePipelines.get(pid);
        if (tracked) {
          return { vsHash: null, fsHash: null, csHash: tracked.csHash };
        }
        const meta = rs && rs.computePipelineMeta && rs.computePipelineMeta.get(pid);
        if (meta && proc && proc.shaderModules) {
          return {
            vsHash: null,
            fsHash: null,
            csHash: resolveShaderHashFromEntry(proc.shaderModules.get(meta.csId)),
          };
        }
      }
      return { vsHash: null, fsHash: null, csHash: null };
    }

    _hasPipelineRowForStageAndType(stage, resourceType) {
      for (const row of this._layoutOverLimitRows.values()) {
        if (
          row.stage === stage &&
          row.resourceType === resourceType &&
          (row.vsHash !== null || row.fsHash !== null || row.csHash !== null)
        ) {
          return true;
        }
      }
      return false;
    }

    _syncOverLimitFromProcessor(processor, renderStateTelemetry) {
      const proc = processor || this._processor;
      const rs = resolveRenderStateExtension(proc);
      const warnings =
        (rs && rs.telemetry && Array.isArray(rs.telemetry.warnings) && rs.telemetry.warnings) ||
        (renderStateTelemetry && Array.isArray(renderStateTelemetry.warnings) && renderStateTelemetry.warnings) ||
        null;
      if (warnings) {
        for (let i = 0; i < warnings.length; i += 1) {
          const w = warnings[i];
          if (typeof w !== 'string' || w.indexOf('auto-layout remap (') !== 0) continue;
          const m = REMAP_OVER_LIMIT_WARNING_RE.exec(w);
          if (!m) continue;
          const warnKey = `${m[1]}|${m[2]}`;
          if (this._seenRemapWarningKeys.has(warnKey)) continue;
          if (this._seenRemapWarningKeys.size >= MAX_SEEN_REMAP_WARNING_KEYS) continue;
          this._seenRemapWarningKeys.add(warnKey);
          const hashes = this._resolvePipelineHashesByKey(proc, rs, m[1]);
          this.recordLayoutOverLimit({
            vsHash: hashes.vsHash,
            fsHash: hashes.fsHash,
            csHash: hashes.csHash,
            reason: m[2],
          });
        }
      }
      if (rs && rs.bindGroupLayouts instanceof Map) {
        for (const [bglId, rec] of rs.bindGroupLayouts.entries()) {
          if (!rec || rec.overLimits !== true) continue;
          if (this._seenBglOverLimitIds.has(bglId)) continue;
          if (this._seenBglOverLimitIds.size >= MAX_SEEN_BGL_OVER_LIMIT_IDS) continue;
          this._seenBglOverLimitIds.add(bglId);
          const parsed = parseOverLimitReason(rec.overLimitsReason, this._reasonScratch);
          const stage = parsed ? parsed.stage : 'unknown';
          const resourceType = parsed ? parsed.resourceType : 'unknown';
          if (this._hasPipelineRowForStageAndType(stage, resourceType)) {
            this._overLimitBindGroupLayouts += 1;
          } else {
            this.recordLayoutOverLimit({
              vsHash: null,
              fsHash: null,
              csHash: null,
              stage,
              resourceType,
              needed: parsed ? parsed.needed : 0,
              limit: parsed ? parsed.limit : 0,
              pipelines: 0,
              isBindGroupLayout: true,
            });
          }
        }
      }
    }

    getLayoutOverLimitSummary(options = {}) {
      const proc = options.processor || this._processor;
      const rsObj = resolveRenderStateExtension(proc);
      const rsTelemetry =
        options.renderStateTelemetry || (rsObj && rsObj.telemetry) || null;
      this._syncOverLimitFromProcessor(proc, rsTelemetry);

      let cacheBgl = 0;
      let cachePl = 0;
      if (proc && proc.pipelineCache && typeof proc.pipelineCache.getStats === 'function') {
        try {
          const pcStats = proc.pipelineCache.getStats();
          if (pcStats && typeof pcStats === 'object') {
            cacheBgl = toNonNegInt(pcStats.overLimitBindGroupLayouts, 0);
            cachePl = toNonNegInt(pcStats.overLimitPipelineLayouts, 0);
          }
        } catch (_) {
          // Non-fatal on custom mock pipelineCache.
        }
      }
      const rsBgl = rsTelemetry ? toNonNegInt(rsTelemetry.overLimitBindGroupLayouts, 0) : 0;
      const rsPl = rsTelemetry ? toNonNegInt(rsTelemetry.overLimitPipelineLayouts, 0) : 0;
      const rsRemapOver = rsTelemetry ? toNonNegInt(rsTelemetry.remapLayoutsOverLimits, 0) : 0;
      const rsRemapSkips = rsTelemetry ? toNonNegInt(rsTelemetry.remapOverLimitSkips, 0) : 0;

      const overLimitBindGroupLayouts = Math.max(this._overLimitBindGroupLayouts, rsBgl + cacheBgl);
      const overLimitPipelineLayouts = Math.max(this._overLimitPipelineLayouts, rsPl + cachePl);
      const layoutOverLimitPipelines = Math.max(
        this._layoutOverLimitPipelines,
        overLimitPipelineLayouts + rsRemapOver
      );

      const sortedRows = [];
      for (const rec of this._layoutOverLimitRows.values()) {
        sortedRows.push(rec);
      }
      sortedRows.sort(compareLayoutOverLimitRows);

      return {
        layoutOverLimitPipelines,
        overLimitBindGroupLayouts,
        overLimitPipelineLayouts,
        remapLayoutsOverLimits: rsRemapOver,
        remapOverLimitSkips: rsRemapSkips,
        rowsDropped: this._layoutOverLimitRowsDropped,
        maxRows: this._maxLayoutOverLimitRows,
        rows: sortedRows.map(formatLayoutOverLimitRow),
      };
    }

    recordBindGroupFlags(bindGroupId, dummyBindingCount, zeroPadCount) {
      if (!Number.isInteger(bindGroupId) || bindGroupId <= 0) return;
      const flags = (dummyBindingCount > 0 ? 1 : 0) | (zeroPadCount > 0 ? 2 : 0);
      if (flags === 0) {
        this._bindGroupFlags.delete(bindGroupId);
        return;
      }
      if (!this._bindGroupFlags.has(bindGroupId)) {
        evictOldestIfFull(this._bindGroupFlags, this._maxBgFlags);
      }
      this._bindGroupFlags.set(bindGroupId, flags);
    }

    getBindGroupFlags(bindGroupId) {
      if (!Number.isInteger(bindGroupId) || bindGroupId <= 0 || this._bindGroupFlags.size === 0) {
        return 0;
      }
      return this._bindGroupFlags.get(bindGroupId) || 0;
    }

    // Zero-alloc hot path: single Map lookup + integer increments.
    recordDraw(pipelineId, skipped, group0Flags) {
      if (pipelineId === null || pipelineId === undefined) return;
      const rec = this._renderPipelines.get(pipelineId);
      if (!rec) return;
      if (skipped) {
        rec.skippedDraws += 1;
        return;
      }
      rec.draws += 1;
      if (group0Flags & 1) {
        rec.drawsWithDummyBindings += 1;
      }
      if (group0Flags & 2) {
        rec.drawsWithZeroPadCbv += 1;
      }
    }

    // Zero-alloc hot path: single Map lookup + integer increment.
    recordComputeDispatch(pipelineId, skipped) {
      if (pipelineId === null || pipelineId === undefined) return;
      const rec = this._computePipelines.get(pipelineId);
      if (!rec) return;
      if (skipped) {
        rec.skippedDispatches += 1;
      } else {
        rec.dispatches += 1;
      }
    }

    removeResource(id) {
      this._bindGroupFlags.delete(id);
      if (this._quarantine) {
        this._quarantine.removePipeline(id);
      }
      if (this._activeComputePipelineId === id) {
        this._activeComputePipelineId = null;
      }
      const rRec = this._renderPipelines.get(id);
      if (rRec) {
        this._renderPipelines.delete(id);
        if (rRec.draws > 0 || rRec.skippedDraws > 0) {
          evictOldestIfFull(this._retiredRender, this._maxRetired);
          this._retiredRender.set(`${id}:${rRec.vsHash || ''}:${rRec.fsHash || ''}`, rRec);
        }
      }
      const cRec = this._computePipelines.get(id);
      if (cRec) {
        this._computePipelines.delete(id);
        if (cRec.dispatches > 0 || cRec.skippedDispatches > 0) {
          evictOldestIfFull(this._retiredCompute, this._maxRetired);
          this._retiredCompute.set(`${id}:${cRec.csHash || ''}`, cRec);
        }
      }
    }

    reset() {
      this._renderPipelines.clear();
      this._computePipelines.clear();
      this._retiredRender.clear();
      this._retiredCompute.clear();
      this._bindGroupFlags.clear();
      this._layoutOverLimitRows.clear();
      this._seenBglOverLimitIds.clear();
      this._seenRemapWarningKeys.clear();
      this._layoutOverLimitPipelines = 0;
      this._overLimitBindGroupLayouts = 0;
      this._overLimitPipelineLayouts = 0;
      this._layoutOverLimitRowsDropped = 0;
      this._activeComputePipelineId = null;
      this._packetTimingFrameIndex = 0;
      this._timingActiveThisFrame = this._detailedPacketTiming !== false;
      if (this._quarantine) {
        this._quarantine.resetRuntimeState();
      }
    }

    onDeviceLost() {
      this.reset();
    }

    destroy() {
      this.reset();
      this._processor = null;
    }

    buildSummary(options = {}) {
      const topRenderLimit = toNonNegInt(options.topRenderLimit, 20) || 20;
      const topIssueLimit = toNonNegInt(options.topIssueLimit, 16) || 16;
      const topComputeLimit = toNonNegInt(options.topComputeLimit, 12) || 12;

      const allRender = [];
      let autoLayoutRenderPipelines = 0;
      let interstagePatchedPipelines = 0;
      let fallbackRenderPipelines = 0;
      let pipelinesWithDummyDraws = 0;
      let pipelinesWithZeroPadDraws = 0;
      let pipelinesWithSkippedDraws = 0;

      const collectRender = (rec) => {
        if (rec.autoLayoutRemap) autoLayoutRenderPipelines += 1;
        if (rec.interstagePatched) interstagePatchedPipelines += 1;
        if (rec.isFallback) fallbackRenderPipelines += 1;
        if (rec.drawsWithDummyBindings > 0) pipelinesWithDummyDraws += 1;
        if (rec.drawsWithZeroPadCbv > 0) pipelinesWithZeroPadDraws += 1;
        if (rec.skippedDraws > 0) pipelinesWithSkippedDraws += 1;
        if (rec.draws > 0 || rec.skippedDraws > 0) {
          allRender.push(rec);
        }
      };

      for (const rec of this._renderPipelines.values()) collectRender(rec);
      for (const rec of this._retiredRender.values()) collectRender(rec);

      allRender.sort((a, b) => (b.draws - a.draws) || (b.skippedDraws - a.skippedDraws) || (a.id - b.id));
      const topRenderPipelines = allRender.slice(0, topRenderLimit).map(formatRenderPipelineRecord);

      const issueCandidates = [];
      for (let i = 0; i < allRender.length; i += 1) {
        const r = allRender[i];
        if (
          r.skippedDraws > 0 ||
          r.drawsWithDummyBindings > 0 ||
          r.drawsWithZeroPadCbv > 0 ||
          r.autoLayoutRemap ||
          r.isFallback
        ) {
          issueCandidates.push(r);
        }
      }
      issueCandidates.sort((a, b) => {
        const scoreA = a.skippedDraws * 8 + a.drawsWithDummyBindings * 4 + a.drawsWithZeroPadCbv * 2 + a.draws;
        const scoreB = b.skippedDraws * 8 + b.drawsWithDummyBindings * 4 + b.drawsWithZeroPadCbv * 2 + b.draws;
        return (scoreB - scoreA) || (a.id - b.id);
      });
      const topIssuePipelines = issueCandidates.slice(0, topIssueLimit).map(formatRenderPipelineRecord);

      const allCompute = [];
      for (const rec of this._computePipelines.values()) {
        if (rec.dispatches > 0 || rec.skippedDispatches > 0) allCompute.push(rec);
      }
      for (const rec of this._retiredCompute.values()) {
        if (rec.dispatches > 0 || rec.skippedDispatches > 0) allCompute.push(rec);
      }
      allCompute.sort((a, b) => (b.dispatches - a.dispatches) || (b.skippedDispatches - a.skippedDispatches) || (a.id - b.id));
      const topComputePipelines = allCompute.slice(0, topComputeLimit).map(formatComputePipelineRecord);

      const summary = {
        liveRenderPipelines: this._renderPipelines.size,
        liveComputePipelines: this._computePipelines.size,
        drawnRenderPipelines: allRender.length,
        dispatchedComputePipelines: allCompute.length,
        autoLayoutRenderPipelines,
        interstagePatchedPipelines,
        fallbackRenderPipelines,
        pipelinesWithDummyDraws,
        pipelinesWithZeroPadDraws,
        pipelinesWithSkippedDraws,
        topRenderPipelines,
        topIssuePipelines,
        topComputePipelines,
        layoutOverLimit: this.getLayoutOverLimitSummary(options),
      };
      const proc = options.processor || this._processor;
      const shaderModuleLru = buildShaderModuleLruSummary(proc);
      if (shaderModuleLru !== null) {
        summary.shaderModuleLru = shaderModuleLru;
      }
      if (this._frameBreakdown) {
        summary.frame_breakdown = this._frameBreakdown.getFrameBreakdownSummary();
        summary.pass_cmd_ms = this._frameBreakdown.getPassCmdSummary();
      }
      if (this._memoryTimeline) {
        summary.memory_timeline = this._memoryTimeline.getSummary();
      }
      if (this._quarantine) {
        summary.shader_quarantine = this._quarantine.getSummary();
      }
      const bgCountersMod = typeof globalThis !== 'undefined' ? globalThis.PlayGta6BindGroupCreateCounters : null;
      if (bgCountersMod && proc && proc.device) {
        const bgc = bgCountersMod.getForDevice(proc.device);
        if (bgc) {
          summary.bindGroupCreateSites = bgc.snapshotTotals();
        }
      }
      return summary;
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_PACKET_TIMING_SAMPLE_STRIDE,
    FULL_RENDER_STATE_INT_KEYS,
    MAX_LAYOUT_OVER_LIMIT_ROWS,
    MAX_NON_INTEGER_SLOTS,
    MAX_VIEW_DIM_UNFIXABLE_KINDS,
    WgpuDiagnosticsTracker,
    extractFullRenderStateStats,
    parseOverLimitReason,
    buildShaderModuleLruSummary,
    sanitizeWarningText,
    sanitizeHashHex,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuDiagnosticsSummary = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6WgpuDiagnosticsSummary = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
