'use strict';

// Lightweight, zero-alloc-on-hot-path WebGPU executor diagnostics module:
//   1. ShaderQuarantine (#2514 parity with runtime/gpu/native_exec/shader_quarantine.h)
//   2. FrameBreakdownTracker + pass_cmd_ms (#2347/#2406 parity)
//   3. MemoryTimeline (#2203 parity with runtime/gpu/native_exec/memory_model.h)
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuFrameBreakdown) and Node.js CommonJS (module.exports).

(function (root) {
  // Known GPU-hang shader quarantine list matching tools/play_native.ps1 (-SafeSkips).
  const SAFE_SKIP_SHADERS = Object.freeze(['0x1d5ef96dc60f41ea']);

  const MAX_QUARANTINE_ENTRIES = 1024;
  const MAX_PIPELINE_QUARANTINE_CACHE = 4096;
  const MAX_INVALID_HASH_RECORDS = 16;

  const PHASE_PACKET_DECODE = 0;
  const PHASE_BIND_GROUPS = 1;
  const PHASE_UPLOADS_AND_CLEARS = 2;
  const PHASE_PASS_ENCODE = 3;
  const PHASE_PRESENT_ACQUIRE = 4;
  const PHASE_QUEUE_SUBMIT = 5;
  const PHASE_COUNT = 6;

  const FRAME_BREAKDOWN_PHASE = Object.freeze({
    PACKET_DECODE: PHASE_PACKET_DECODE,
    BIND_GROUPS: PHASE_BIND_GROUPS,
    UPLOADS_AND_CLEARS: PHASE_UPLOADS_AND_CLEARS,
    PASS_ENCODE: PHASE_PASS_ENCODE,
    PRESENT_ACQUIRE: PHASE_PRESENT_ACQUIRE,
    QUEUE_SUBMIT: PHASE_QUEUE_SUBMIT,
  });

  const FRAME_BREAKDOWN_PHASE_NAMES = Object.freeze([
    'packetDecodeMs',
    'bindGroupsMs',
    'uploadsAndClearsMs',
    'passEncodeMs',
    'presentAcquireMs',
    'queueSubmitMs',
  ]);

  const PHASE_NAME_TO_INDEX = Object.freeze(
    Object.assign(Object.create(null), {
      packetDecodeMs: PHASE_PACKET_DECODE,
      packetDecode: PHASE_PACKET_DECODE,
      decode: PHASE_PACKET_DECODE,
      bindGroupsMs: PHASE_BIND_GROUPS,
      bindGroups: PHASE_BIND_GROUPS,
      bg: PHASE_BIND_GROUPS,
      uploadsAndClearsMs: PHASE_UPLOADS_AND_CLEARS,
      uploadsAndClears: PHASE_UPLOADS_AND_CLEARS,
      upload: PHASE_UPLOADS_AND_CLEARS,
      passEncodeMs: PHASE_PASS_ENCODE,
      passEncode: PHASE_PASS_ENCODE,
      encode: PHASE_PASS_ENCODE,
      presentAcquireMs: PHASE_PRESENT_ACQUIRE,
      presentAcquire: PHASE_PRESENT_ACQUIRE,
      present: PHASE_PRESENT_ACQUIRE,
      queueSubmitMs: PHASE_QUEUE_SUBMIT,
      queueSubmit: PHASE_QUEUE_SUBMIT,
      submit: PHASE_QUEUE_SUBMIT,
    })
  );

  const PASS_CMD_DRAWS = 0;
  const PASS_CMD_DISPATCHES = 1;
  const PASS_CMD_BIND_GROUPS = 2;
  const PASS_CMD_PIPELINE_SETS = 3;
  const PASS_CMD_COPIES_AND_CLEARS = 4;
  const PASS_CMD_COUNT = 5;

  const PASS_CMD_KIND = Object.freeze({
    DRAWS: PASS_CMD_DRAWS,
    DISPATCHES: PASS_CMD_DISPATCHES,
    BIND_GROUPS: PASS_CMD_BIND_GROUPS,
    PIPELINE_SETS: PASS_CMD_PIPELINE_SETS,
    COPIES_AND_CLEARS: PASS_CMD_COPIES_AND_CLEARS,
  });

  const PASS_CMD_NAMES = Object.freeze([
    'draws',
    'dispatches',
    'bindGroups',
    'pipelineSets',
    'copiesAndClears',
  ]);

  const PASS_CMD_NAME_TO_INDEX = Object.freeze(
    Object.assign(Object.create(null), {
      draws: PASS_CMD_DRAWS,
      draw: PASS_CMD_DRAWS,
      dispatches: PASS_CMD_DISPATCHES,
      dispatch: PASS_CMD_DISPATCHES,
      bindGroups: PASS_CMD_BIND_GROUPS,
      bindGroup: PASS_CMD_BIND_GROUPS,
      pipelineSets: PASS_CMD_PIPELINE_SETS,
      pipelineSet: PASS_CMD_PIPELINE_SETS,
      copiesAndClears: PASS_CMD_COPIES_AND_CLEARS,
      copiesClears: PASS_CMD_COPIES_AND_CLEARS,
      copies: PASS_CMD_COPIES_AND_CLEARS,
      clears: PASS_CMD_COPIES_AND_CLEARS,
    })
  );

  const DEFAULT_ROLLING_WINDOW_FRAMES = 60;
  const DEFAULT_MEMORY_TIMELINE_CAPACITY = 256;
  const DEFAULT_MEMORY_TIMELINE_INTERVAL_MS = 1000;
  const DEFAULT_MEMORY_TIMELINE_FRAME_STRIDE = 60;
  const MAX_TAGGED_MEMORY_SAMPLES = 16;

  const UINT64_MAX = (1n << 64n) - 1n;
  const HEX_1_TO_16_RE = /^(?:0[xX])?([0-9a-fA-F]{1,16})$/;

  function toNonNegInt(value, fallback = 0) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return fallback;
  }

  function toNonNegNumber(value, fallback = 0) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return value;
    }
    return fallback;
  }

  function roundMs(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return Math.round(value * 1000) / 1000;
  }

  function evictOldestIfFull(map, limit) {
    while (map.size >= limit) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) break;
      map.delete(oldestKey);
    }
  }

  /**
   * Parse a 64-bit hex shader hash without losing precision via BigInt.
   * Accepts "0x...", bare 1..16 hex digits, BigInt (0..2^64-1), or safe non-negative integer.
   * Returns `{ hex: '0x' + 16 lower-hex digits, value: BigInt, isZero: boolean }` or `null`.
   */
  function parseShaderHashHex(raw) {
    if (typeof raw === 'bigint') {
      if (raw < 0n || raw > UINT64_MAX) return null;
      return {
        hex: `0x${raw.toString(16).padStart(16, '0')}`,
        value: raw,
        isZero: raw === 0n,
      };
    }
    if (typeof raw === 'number') {
      if (!Number.isSafeInteger(raw) || raw < 0) return null;
      const v = BigInt(raw);
      return {
        hex: `0x${v.toString(16).padStart(16, '0')}`,
        value: v,
        isZero: v === 0n,
      };
    }
    if (typeof raw !== 'string') return null;
    const trimmed = raw.trim();
    if (trimmed.length === 0) return null;
    const match = HEX_1_TO_16_RE.exec(trimmed);
    if (!match) return null;
    const v = BigInt(`0x${match[1]}`);
    return {
      hex: `0x${v.toString(16).padStart(16, '0')}`,
      value: v,
      isZero: v === 0n,
    };
  }

  /**
   * Normalize a non-zero 64-bit shader hash to canonical 18-char lowercase `0x...` hex.
   * Returns `null` for 0 ("unknown shader", never quarantined) or malformed input.
   */
  function normalizeShaderHashHex(raw) {
    const parsed = parseShaderHashHex(raw);
    if (!parsed || parsed.isZero) return null;
    return parsed.hex;
  }

  /**
   * Parse a comma-separated string or array of shader hashes (+ optional safeSkips).
   * Returns `{ hashes: string[], invalid: string[] }` deduplicated in order.
   */
  function parseSkipShaderList(input, options = {}) {
    const seen = new Set();
    const hashes = [];
    const invalid = [];

    const addToken = (rawToken) => {
      if (rawToken === null || rawToken === undefined) return;
      if (typeof rawToken === 'string') {
        const parts = rawToken.split(',');
        for (let i = 0; i < parts.length; i += 1) {
          const tok = parts[i].trim();
          if (tok.length === 0) continue;
          const parsed = parseShaderHashHex(tok);
          if (!parsed) {
            if (invalid.length < MAX_INVALID_HASH_RECORDS) {
              invalid.push(tok.slice(0, 48));
            }
            continue;
          }
          if (!parsed.isZero && !seen.has(parsed.hex) && hashes.length < MAX_QUARANTINE_ENTRIES) {
            seen.add(parsed.hex);
            hashes.push(parsed.hex);
          }
        }
        return;
      }
      const parsed = parseShaderHashHex(rawToken);
      if (!parsed) {
        if (invalid.length < MAX_INVALID_HASH_RECORDS) {
          invalid.push(String(rawToken).slice(0, 48));
        }
        return;
      }
      if (!parsed.isZero && !seen.has(parsed.hex) && hashes.length < MAX_QUARANTINE_ENTRIES) {
        seen.add(parsed.hex);
        hashes.push(parsed.hex);
      }
    };

    if (options && options.safeSkips === true) {
      for (let i = 0; i < SAFE_SKIP_SHADERS.length; i += 1) {
        addToken(SAFE_SKIP_SHADERS[i]);
      }
    }

    if (Array.isArray(input)) {
      for (let i = 0; i < input.length; i += 1) {
        addToken(input[i]);
      }
    } else if (input instanceof Set) {
      for (const item of input) {
        addToken(item);
      }
    } else if (input !== null && input !== undefined) {
      addToken(input);
    }

    return { hashes, invalid };
  }

  function isCanonicalLowerHex18(str) {
    if (typeof str !== 'string' || str.length !== 18) return false;
    if (str.charCodeAt(0) !== 48 || str.charCodeAt(1) !== 120) return false; // '0x'
    for (let i = 2; i < 18; i += 1) {
      const c = str.charCodeAt(i);
      const isDigit = c >= 48 && c <= 57;
      const isLowerHex = c >= 97 && c <= 102;
      if (!isDigit && !isLowerHex) return false;
    }
    return true;
  }

  class ShaderQuarantine {
    constructor(options = {}) {
      this._maxEntries =
        toNonNegInt(options.maxEntries, MAX_QUARANTINE_ENTRIES) || MAX_QUARANTINE_ENTRIES;
      this._maxPipelineCache =
        toNonNegInt(options.maxPipelineCache, MAX_PIPELINE_QUARANTINE_CACHE) ||
        MAX_PIPELINE_QUARANTINE_CACHE;
      // Canonical 18-char lowercase '0x...' -> { draws, dispatches, note }
      this._entries = new Map();
      // BigInt mirror -> canonical hex string for zero-alloc BigInt lookups
      this._bigIntToHex = new Map();
      // Pipeline id -> matching canonical quarantined shader hash
      this._quarantinedRenderPipelines = new Map();
      this._quarantinedComputePipelines = new Map();
      this._safeSkipsEnabled = false;
      this._drawsSkipped = 0;
      this._dispatchesSkipped = 0;
      this._invalidHashes = [];

      if (options.safeSkips === true || options.skipShaders !== undefined) {
        this.configure({
          skipShaders: options.skipShaders,
          safeSkips: options.safeSkips === true,
          replace: false,
        });
      }
    }

    get size() {
      return this._entries.size;
    }

    get empty() {
      return this._entries.size === 0;
    }

    get safeSkipsEnabled() {
      return this._safeSkipsEnabled;
    }

    get quarantinedDrawsSkipped() {
      return this._drawsSkipped;
    }

    get quarantinedDispatchesSkipped() {
      return this._dispatchesSkipped;
    }

    add(hash, note = '') {
      const parsed = parseShaderHashHex(hash);
      if (!parsed || parsed.isZero) return false;
      if (!this._entries.has(parsed.hex)) {
        if (this._entries.size >= this._maxEntries) {
          return false;
        }
        this._entries.set(parsed.hex, {
          draws: 0,
          dispatches: 0,
          note: typeof note === 'string' ? note.slice(0, 64) : '',
        });
        this._bigIntToHex.set(parsed.value, parsed.hex);
      }
      return true;
    }

    addList(input, note = '') {
      const parsed = parseSkipShaderList(input, { safeSkips: false });
      for (let i = 0; i < parsed.hashes.length; i += 1) {
        this.add(parsed.hashes[i], note);
      }
      for (let i = 0; i < parsed.invalid.length; i += 1) {
        if (this._invalidHashes.length < MAX_INVALID_HASH_RECORDS) {
          this._invalidHashes.push(parsed.invalid[i]);
        }
      }
      return parsed;
    }

    enableSafeSkips() {
      this._safeSkipsEnabled = true;
      for (let i = 0; i < SAFE_SKIP_SHADERS.length; i += 1) {
        this.add(SAFE_SKIP_SHADERS[i], 'safeSkips');
      }
    }

    configure(options = {}) {
      if (!options || typeof options !== 'object') return;
      if (options.replace === true) {
        this.clear();
      }
      if (options.safeSkips === true) {
        this.enableSafeSkips();
      }
      if (options.skipShaders !== undefined && options.skipShaders !== null) {
        this.addList(options.skipShaders, 'skipShaders');
      }
    }

    clear() {
      this._entries.clear();
      this._bigIntToHex.clear();
      this._quarantinedRenderPipelines.clear();
      this._quarantinedComputePipelines.clear();
      this._safeSkipsEnabled = false;
      this._drawsSkipped = 0;
      this._dispatchesSkipped = 0;
      this._invalidHashes.length = 0;
    }

    resetRuntimeState() {
      // Preserve configured quarantine hashes across device recovery; clear transient pipeline IDs.
      this._quarantinedRenderPipelines.clear();
      this._quarantinedComputePipelines.clear();
    }

    onDeviceLost() {
      this.resetRuntimeState();
    }

    destroy() {
      this.clear();
    }

    resetCounters() {
      this._drawsSkipped = 0;
      this._dispatchesSkipped = 0;
      for (const rec of this._entries.values()) {
        rec.draws = 0;
        rec.dispatches = 0;
      }
    }

    // O(1) zero-alloc lookup on canonical hex strings and BigInt hashes.
    resolveQuarantinedHash(hash) {
      if (this._entries.size === 0 || hash === null || hash === undefined || hash === '') {
        return null;
      }
      if (typeof hash === 'string') {
        if (this._entries.has(hash)) {
          return hash;
        }
        // Fast reject if already canonical 18-char lowercase hex and absent from Map.
        if (isCanonicalLowerHex18(hash)) {
          return null;
        }
        const norm = normalizeShaderHashHex(hash);
        return norm !== null && this._entries.has(norm) ? norm : null;
      }
      if (typeof hash === 'bigint') {
        return this._bigIntToHex.get(hash) || null;
      }
      const norm = normalizeShaderHashHex(hash);
      return norm !== null && this._entries.has(norm) ? norm : null;
    }

    isShaderQuarantined(hash) {
      return this.resolveQuarantinedHash(hash) !== null;
    }

    findQuarantinedHash(vsHash, fsHash, csHash) {
      if (this._entries.size === 0) return null;
      if (vsHash !== null && vsHash !== undefined) {
        const m = this.resolveQuarantinedHash(vsHash);
        if (m !== null) return m;
      }
      if (fsHash !== null && fsHash !== undefined) {
        const m = this.resolveQuarantinedHash(fsHash);
        if (m !== null) return m;
      }
      if (csHash !== null && csHash !== undefined) {
        const m = this.resolveQuarantinedHash(csHash);
        if (m !== null) return m;
      }
      return null;
    }

    isPipelineQuarantined(vsHash, fsHash, csHash) {
      return this.findQuarantinedHash(vsHash, fsHash, csHash) !== null;
    }

    registerRenderPipeline(pipelineId, vsHash, fsHash) {
      if (!Number.isInteger(pipelineId) || pipelineId <= 0) return false;
      if (this._entries.size === 0) {
        this._quarantinedRenderPipelines.delete(pipelineId);
        return false;
      }
      const matched = this.findQuarantinedHash(vsHash, fsHash, null);
      if (matched !== null) {
        if (!this._quarantinedRenderPipelines.has(pipelineId)) {
          evictOldestIfFull(this._quarantinedRenderPipelines, this._maxPipelineCache);
        }
        this._quarantinedRenderPipelines.set(pipelineId, matched);
        return true;
      }
      this._quarantinedRenderPipelines.delete(pipelineId);
      return false;
    }

    registerComputePipeline(pipelineId, csHash) {
      if (!Number.isInteger(pipelineId) || pipelineId <= 0) return false;
      if (this._entries.size === 0) {
        this._quarantinedComputePipelines.delete(pipelineId);
        return false;
      }
      const matched = this.resolveQuarantinedHash(csHash);
      if (matched !== null) {
        if (!this._quarantinedComputePipelines.has(pipelineId)) {
          evictOldestIfFull(this._quarantinedComputePipelines, this._maxPipelineCache);
        }
        this._quarantinedComputePipelines.set(pipelineId, matched);
        return true;
      }
      this._quarantinedComputePipelines.delete(pipelineId);
      return false;
    }

    removePipeline(pipelineId) {
      this._quarantinedRenderPipelines.delete(pipelineId);
      this._quarantinedComputePipelines.delete(pipelineId);
    }

    // Zero-alloc O(1) hot-path check by pipeline ID.
    isRenderPipelineIdQuarantined(pipelineId) {
      if (this._quarantinedRenderPipelines.size === 0 || pipelineId === null || pipelineId === undefined) {
        return false;
      }
      return this._quarantinedRenderPipelines.has(pipelineId);
    }

    // Zero-alloc O(1) hot-path check by pipeline ID.
    isComputePipelineIdQuarantined(pipelineId) {
      if (this._quarantinedComputePipelines.size === 0 || pipelineId === null || pipelineId === undefined) {
        return false;
      }
      return this._quarantinedComputePipelines.has(pipelineId);
    }

    recordSkippedDrawByPipelineId(pipelineId) {
      const matched = this._quarantinedRenderPipelines.get(pipelineId);
      if (!matched) return false;
      this._drawsSkipped += 1;
      const rec = this._entries.get(matched);
      if (rec) rec.draws += 1;
      return true;
    }

    recordSkippedDispatchByPipelineId(pipelineId) {
      const matched = this._quarantinedComputePipelines.get(pipelineId);
      if (!matched) return false;
      this._dispatchesSkipped += 1;
      const rec = this._entries.get(matched);
      if (rec) rec.dispatches += 1;
      return true;
    }

    recordSkippedDraw(vsHash, fsHash) {
      const matched = this.findQuarantinedHash(vsHash, fsHash, null);
      if (!matched) return false;
      this._drawsSkipped += 1;
      const rec = this._entries.get(matched);
      if (rec) rec.draws += 1;
      return true;
    }

    recordSkippedDispatch(csHash) {
      const matched = this.resolveQuarantinedHash(csHash);
      if (!matched) return false;
      this._dispatchesSkipped += 1;
      const rec = this._entries.get(matched);
      if (rec) rec.dispatches += 1;
      return true;
    }

    getSummary() {
      const quarantinedHashes = [];
      const perHashCounts = {};
      for (const [hex, rec] of this._entries.entries()) {
        quarantinedHashes.push(hex);
        perHashCounts[hex] = {
          draws: rec.draws,
          dispatches: rec.dispatches,
          total: rec.draws + rec.dispatches,
        };
      }
      const summary = {
        enabled: this._entries.size > 0,
        safeSkipsEnabled: this._safeSkipsEnabled,
        quarantinedCount: this._entries.size,
        quarantinedHashes,
        quarantinedDrawsSkipped: this._drawsSkipped,
        quarantinedDispatchesSkipped: this._dispatchesSkipped,
        totalSkipped: this._drawsSkipped + this._dispatchesSkipped,
        perHashCounts,
      };
      if (this._invalidHashes.length > 0) {
        summary.invalidHashes = this._invalidHashes.slice();
      }
      return summary;
    }
  }

  class FrameBreakdownTracker {
    constructor(options = {}) {
      const rollingCap =
        toNonNegInt(options.rollingWindowFrames, DEFAULT_ROLLING_WINDOW_FRAMES) ||
        DEFAULT_ROLLING_WINDOW_FRAMES;
      this._rollingCap = Math.max(4, Math.min(rollingCap, 1024));

      // Zero-alloc fixed typed arrays for current frame & cumulative phase accumulators.
      this._curPhases = new Float64Array(PHASE_COUNT);
      this._cumPhases = new Float64Array(PHASE_COUNT);
      this._lastPhases = new Float64Array(PHASE_COUNT);
      this._worstPhases = new Float64Array(PHASE_COUNT);

      // Zero-alloc fixed typed arrays for pass command breakdown.
      this._passCmdMs = new Float64Array(PASS_CMD_COUNT);
      this._passCmdCounts = new Float64Array(PASS_CMD_COUNT);

      // Pre-allocated rolling ring for rolling worst-frame snapshot (zero per-frame alloc).
      this._ringFrame = new Float64Array(this._rollingCap);
      this._ringTotalMs = new Float64Array(this._rollingCap);
      this._ringDraws = new Float64Array(this._rollingCap);
      this._ringDispatches = new Float64Array(this._rollingCap);
      this._ringPhases = new Float64Array(this._rollingCap * PHASE_COUNT);

      this._destroyed = false;
      this.reset();
    }

    get destroyed() {
      return this._destroyed;
    }

    get abortedFrames() {
      return this._abortedFrames;
    }

    reset() {
      this._curPhases.fill(0);
      this._cumPhases.fill(0);
      this._lastPhases.fill(0);
      this._worstPhases.fill(0);
      this._passCmdMs.fill(0);
      this._passCmdCounts.fill(0);
      this._ringFrame.fill(0);
      this._ringTotalMs.fill(0);
      this._ringDraws.fill(0);
      this._ringDispatches.fill(0);
      this._ringPhases.fill(0);

      this._frameCount = 0;
      this._abortedFrames = 0;
      this._cumTotalMs = 0;
      this._curFrameIndex = 0;
      this._hasCurFrameIndex = false;
      this._frameActive = false;
      this._curFrameStartMs = -1;
      this._curDraws = 0;
      this._curDispatches = 0;
      // Wall time between consecutive endFrame() calls (present to present), kept apart from the
      // phase sum so a phase sum larger than the frame's wall time shows up as a timing artifact.
      this._prevEndMs = -1;
      this._lastWallMs = -1;
      this._worstWallMs = -1;
      this._maxWallMs = -1;
      this._maxWallFrameIndex = 0;
      this._maxWallPhaseSum = 0;
      this._phaseOverWallFrames = 0;

      this._hasLastFrame = false;
      this._lastFrameIndex = 0;
      this._lastTotalMs = 0;
      this._lastDraws = 0;
      this._lastDispatches = 0;

      this._hasWorstFrame = false;
      this._worstFrameIndex = 0;
      this._worstTotalMs = -1;
      this._worstDraws = 0;
      this._worstDispatches = 0;

      this._ringPos = 0;
      this._ringLen = 0;
    }

    // Zero-alloc discard of an in-progress frame (e.g. device loss or aborted frame).
    abortFrame() {
      const cur = this._curPhases;
      for (let i = 0; i < PHASE_COUNT; i += 1) {
        cur[i] = 0;
      }
      if (this._frameActive) {
        this._abortedFrames += 1;
      }
      this._frameActive = false;
      this._hasCurFrameIndex = false;
      this._curFrameStartMs = -1;
      this._curDraws = 0;
      this._curDispatches = 0;
    }

    onDeviceLost(options = null) {
      if (options && typeof options === 'object' && options.reset === true) {
        this.reset();
        return;
      }
      this.abortFrame();
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.reset();
    }

    // Zero-alloc hot path.
    recordPhase(phase, durationMs) {
      if (this._destroyed) {
        return;
      }
      if (typeof durationMs !== 'number' || !Number.isFinite(durationMs) || durationMs <= 0) {
        return;
      }
      const idx = typeof phase === 'number' ? phase : PHASE_NAME_TO_INDEX[phase];
      if (typeof idx !== 'number' || (idx | 0) !== idx || idx < 0 || idx >= PHASE_COUNT) {
        return;
      }
      this._curPhases[idx] += durationMs;
    }

    // Zero-alloc hot path.
    recordPassCmd(kind, durationMs, count = 1) {
      if (this._destroyed) {
        return;
      }
      const idx = typeof kind === 'number' ? kind : PASS_CMD_NAME_TO_INDEX[kind];
      if (typeof idx !== 'number' || (idx | 0) !== idx || idx < 0 || idx >= PASS_CMD_COUNT) {
        return;
      }
      const ms = typeof durationMs === 'number' && Number.isFinite(durationMs) && durationMs > 0 ? durationMs : 0;
      const cnt =
        typeof count === 'number' && Number.isFinite(count)
          ? count > 0
            ? Math.floor(count)
            : 0
          : 1;
      this._passCmdMs[idx] += ms;
      this._passCmdCounts[idx] += cnt;
      if (idx === PASS_CMD_DRAWS) {
        this._curDraws += cnt;
      } else if (idx === PASS_CMD_DISPATCHES) {
        this._curDispatches += cnt;
      }
    }

    // Zero-alloc hot path.
    beginFrame(frameIndex, nowMs = -1) {
      if (this._destroyed) {
        return;
      }
      if (this._frameActive) {
        // Discard incomplete in-progress frame accumulators when a previous frame was aborted.
        this.abortFrame();
      }
      this._frameActive = true;
      this._hasCurFrameIndex = frameIndex !== undefined && frameIndex !== null;
      this._curFrameIndex = toNonNegInt(frameIndex, this._frameCount);
      this._curFrameStartMs = typeof nowMs === 'number' && Number.isFinite(nowMs) ? nowMs : -1;
    }

    // Zero-alloc hot path: rolls current accumulators into cumulative, lastFrame, worstFrame, and bounded rolling ring.
    endFrame(frameIndex = null, nowMs = -1, draws = null, dispatches = null) {
      if (this._destroyed) {
        return;
      }
      const resolvedFrame =
        frameIndex !== null && frameIndex !== undefined
          ? toNonNegInt(frameIndex, this._frameCount + 1)
          : this._hasCurFrameIndex
            ? this._curFrameIndex
            : this._frameCount + 1;
      const cur = this._curPhases;
      const phaseSum =
        cur[0] + cur[1] + cur[2] + cur[3] + cur[4] + cur[5];
      let totalMs = phaseSum;
      if (
        this._curFrameStartMs >= 0 &&
        typeof nowMs === 'number' &&
        Number.isFinite(nowMs) &&
        nowMs >= this._curFrameStartMs
      ) {
        const wallDelta = nowMs - this._curFrameStartMs;
        if (wallDelta > totalMs) {
          totalMs = wallDelta;
        }
      }
      let wallMs = -1;
      if (typeof nowMs === 'number' && Number.isFinite(nowMs) && nowMs >= 0) {
        if (this._prevEndMs >= 0 && nowMs >= this._prevEndMs) {
          wallMs = nowMs - this._prevEndMs;
        }
        this._prevEndMs = nowMs;
      }
      if (wallMs >= 0) {
        // 1 ms slack for clock granularity; anything above that cannot be real per-frame work.
        if (phaseSum > wallMs + 1) {
          this._phaseOverWallFrames += 1;
        }
        if (wallMs > this._maxWallMs) {
          this._maxWallMs = wallMs;
          this._maxWallFrameIndex = resolvedFrame;
          this._maxWallPhaseSum = phaseSum;
        }
      }
      const frameDraws = draws !== null && draws !== undefined ? toNonNegInt(draws, 0) : this._curDraws;
      const frameDispatches =
        dispatches !== null && dispatches !== undefined ? toNonNegInt(dispatches, 0) : this._curDispatches;

      this._frameCount += 1;
      this._cumTotalMs += totalMs;

      this._hasLastFrame = true;
      this._lastFrameIndex = resolvedFrame;
      this._lastTotalMs = totalMs;
      this._lastWallMs = wallMs;
      this._lastDraws = frameDraws;
      this._lastDispatches = frameDispatches;
      const cum = this._cumPhases;
      const last = this._lastPhases;
      for (let i = 0; i < PHASE_COUNT; i += 1) {
        const v = cur[i];
        cum[i] += v;
        last[i] = v;
      }

      if (!this._hasWorstFrame || totalMs > this._worstTotalMs) {
        this._hasWorstFrame = true;
        this._worstFrameIndex = resolvedFrame;
        this._worstTotalMs = totalMs;
        this._worstWallMs = wallMs;
        this._worstDraws = frameDraws;
        this._worstDispatches = frameDispatches;
        for (let i = 0; i < PHASE_COUNT; i += 1) {
          this._worstPhases[i] = cur[i];
        }
      }

      const slot = this._ringPos;
      this._ringFrame[slot] = resolvedFrame;
      this._ringTotalMs[slot] = totalMs;
      this._ringDraws[slot] = frameDraws;
      this._ringDispatches[slot] = frameDispatches;
      const base = slot * PHASE_COUNT;
      for (let i = 0; i < PHASE_COUNT; i += 1) {
        this._ringPhases[base + i] = cur[i];
      }
      this._ringPos = slot + 1 >= this._rollingCap ? 0 : slot + 1;
      if (this._ringLen < this._rollingCap) {
        this._ringLen += 1;
      }

      // Reset current frame accumulators in-place.
      for (let i = 0; i < PHASE_COUNT; i += 1) {
        cur[i] = 0;
      }
      this._frameActive = false;
      this._hasCurFrameIndex = false;
      this._curFrameStartMs = -1;
      this._curDraws = 0;
      this._curDispatches = 0;
    }

    _fillFrameSnapshot(target, frameIndex, totalMs, phasesArr, baseOffset, draws, dispatches, wallMs = -1) {
      target.frame = toNonNegInt(frameIndex, 0);
      target.totalMs = roundMs(totalMs);
      target.wallMs = wallMs >= 0 ? roundMs(wallMs) : null;
      target.packetDecodeMs = roundMs(phasesArr[baseOffset + PHASE_PACKET_DECODE]);
      target.bindGroupsMs = roundMs(phasesArr[baseOffset + PHASE_BIND_GROUPS]);
      target.uploadsAndClearsMs = roundMs(phasesArr[baseOffset + PHASE_UPLOADS_AND_CLEARS]);
      target.passEncodeMs = roundMs(phasesArr[baseOffset + PHASE_PASS_ENCODE]);
      target.presentAcquireMs = roundMs(phasesArr[baseOffset + PHASE_PRESENT_ACQUIRE]);
      target.queueSubmitMs = roundMs(phasesArr[baseOffset + PHASE_QUEUE_SUBMIT]);
      target.draws = toNonNegInt(draws, 0);
      target.dispatches = toNonNegInt(dispatches, 0);
      return target;
    }

    _findRollingWorstSlot() {
      if (this._ringLen === 0) {
        return -1;
      }
      let bestSlot = 0;
      let bestMs = -1;
      const ringTotal = this._ringTotalMs;
      for (let i = 0; i < this._ringLen; i += 1) {
        if (ringTotal[i] > bestMs) {
          bestMs = ringTotal[i];
          bestSlot = i;
        }
      }
      return bestSlot;
    }

    /**
     * Populate a compact zero-allocation HUD readout (`bg_ms`, `upload_ms`, `encode_ms`,
     * `worst_ms`, `rolling_worst_ms`) into optional reusable `out`.
     */
    getCompactBreakdown(out) {
      const target = out && typeof out === 'object' ? out : {};
      const frames = this._frameCount;
      const cum = this._cumPhases;
      const cumPhaseSum = cum[0] + cum[1] + cum[2] + cum[3] + cum[4] + cum[5];
      const effectiveCumTotal = Math.max(this._cumTotalMs, cumPhaseSum);
      const worstSlot = this._findRollingWorstSlot();

      target.frames = frames;
      target.decode_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_PACKET_DECODE]) : 0;
      target.bg_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_BIND_GROUPS]) : 0;
      target.upload_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_UPLOADS_AND_CLEARS]) : 0;
      target.encode_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_PASS_ENCODE]) : 0;
      target.present_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_PRESENT_ACQUIRE]) : 0;
      target.submit_ms = frames > 0 ? roundMs(this._lastPhases[PHASE_QUEUE_SUBMIT]) : 0;
      target.last_ms = this._hasLastFrame ? roundMs(this._lastTotalMs) : 0;
      target.avg_ms = frames > 0 ? roundMs(effectiveCumTotal / frames) : 0;
      target.worst_ms = this._hasWorstFrame ? roundMs(this._worstTotalMs) : 0;
      target.rolling_worst_ms = worstSlot >= 0 ? roundMs(this._ringTotalMs[worstSlot]) : 0;
      return target;
    }

    /**
     * Return frame breakdown summary. Pass a reusable `out` object for zero-allocation steady-state
     * telemetry reads.
     */
    getFrameBreakdownSummary(out) {
      const target = out && typeof out === 'object' ? out : {};
      const frames = this._frameCount;
      const cum = this._cumPhases;
      const cumPhaseSum = cum[0] + cum[1] + cum[2] + cum[3] + cum[4] + cum[5];
      const effectiveCumTotal = Math.max(this._cumTotalMs, cumPhaseSum);
      const denom = frames > 0 ? frames : 1;

      const cumulativeMs =
        target.cumulativeMs && typeof target.cumulativeMs === 'object'
          ? target.cumulativeMs
          : (target.cumulativeMs = {});
      cumulativeMs.totalMs = roundMs(effectiveCumTotal);
      cumulativeMs.packetDecodeMs = roundMs(cum[PHASE_PACKET_DECODE]);
      cumulativeMs.bindGroupsMs = roundMs(cum[PHASE_BIND_GROUPS]);
      cumulativeMs.uploadsAndClearsMs = roundMs(cum[PHASE_UPLOADS_AND_CLEARS]);
      cumulativeMs.passEncodeMs = roundMs(cum[PHASE_PASS_ENCODE]);
      cumulativeMs.presentAcquireMs = roundMs(cum[PHASE_PRESENT_ACQUIRE]);
      cumulativeMs.queueSubmitMs = roundMs(cum[PHASE_QUEUE_SUBMIT]);

      const avgPerFrameMs =
        target.avgPerFrameMs && typeof target.avgPerFrameMs === 'object'
          ? target.avgPerFrameMs
          : (target.avgPerFrameMs = {});
      if (frames > 0) {
        avgPerFrameMs.totalMs = roundMs(effectiveCumTotal / denom);
        avgPerFrameMs.packetDecodeMs = roundMs(cum[PHASE_PACKET_DECODE] / denom);
        avgPerFrameMs.bindGroupsMs = roundMs(cum[PHASE_BIND_GROUPS] / denom);
        avgPerFrameMs.uploadsAndClearsMs = roundMs(cum[PHASE_UPLOADS_AND_CLEARS] / denom);
        avgPerFrameMs.passEncodeMs = roundMs(cum[PHASE_PASS_ENCODE] / denom);
        avgPerFrameMs.presentAcquireMs = roundMs(cum[PHASE_PRESENT_ACQUIRE] / denom);
        avgPerFrameMs.queueSubmitMs = roundMs(cum[PHASE_QUEUE_SUBMIT] / denom);
      } else {
        avgPerFrameMs.totalMs = 0;
        avgPerFrameMs.packetDecodeMs = 0;
        avgPerFrameMs.bindGroupsMs = 0;
        avgPerFrameMs.uploadsAndClearsMs = 0;
        avgPerFrameMs.passEncodeMs = 0;
        avgPerFrameMs.presentAcquireMs = 0;
        avgPerFrameMs.queueSubmitMs = 0;
      }

      if (this._hasLastFrame) {
        const lastTarget =
          target.lastFrame && typeof target.lastFrame === 'object' ? target.lastFrame : {};
        target.lastFrame = this._fillFrameSnapshot(
          lastTarget,
          this._lastFrameIndex,
          this._lastTotalMs,
          this._lastPhases,
          0,
          this._lastDraws,
          this._lastDispatches,
          this._lastWallMs
        );
      } else {
        target.lastFrame = null;
      }

      if (this._hasWorstFrame) {
        const worstTarget =
          target.worstFrame && typeof target.worstFrame === 'object' ? target.worstFrame : {};
        target.worstFrame = this._fillFrameSnapshot(
          worstTarget,
          this._worstFrameIndex,
          this._worstTotalMs,
          this._worstPhases,
          0,
          this._worstDraws,
          this._worstDispatches,
          this._worstWallMs
        );
      } else {
        target.worstFrame = null;
      }

      const bestSlot = this._findRollingWorstSlot();
      if (bestSlot >= 0) {
        const rollingTarget =
          target.rollingWorstFrame && typeof target.rollingWorstFrame === 'object'
            ? target.rollingWorstFrame
            : {};
        target.rollingWorstFrame = this._fillFrameSnapshot(
          rollingTarget,
          this._ringFrame[bestSlot],
          this._ringTotalMs[bestSlot],
          this._ringPhases,
          bestSlot * PHASE_COUNT,
          this._ringDraws[bestSlot],
          this._ringDispatches[bestSlot]
        );
      } else {
        target.rollingWorstFrame = null;
      }

      if (this._maxWallMs >= 0) {
        const wallTarget =
          target.worstWallFrame && typeof target.worstWallFrame === 'object' ? target.worstWallFrame : {};
        wallTarget.frame = toNonNegInt(this._maxWallFrameIndex, 0);
        wallTarget.wallMs = roundMs(this._maxWallMs);
        wallTarget.phaseSumMs = roundMs(this._maxWallPhaseSum);
        target.worstWallFrame = wallTarget;
      } else {
        target.worstWallFrame = null;
      }
      target.phaseOverWallFrames = this._phaseOverWallFrames;
      target.frames = frames;
      target.rollingWindowFrames = this._ringLen;
      return target;
    }

    /**
     * Return pass command timing summary. Pass a reusable `out` object for zero-allocation
     * steady-state telemetry reads.
     */
    getPassCmdSummary(out) {
      let totalMs = 0;
      let totalCount = 0;
      const target = out && typeof out === 'object' ? out : {};
      for (let i = 0; i < PASS_CMD_COUNT; i += 1) {
        const ms = this._passCmdMs[i];
        const count = toNonNegInt(this._passCmdCounts[i], 0);
        totalMs += ms;
        totalCount += count;
        const name = PASS_CMD_NAMES[i];
        let slot = target[name];
        if (!slot || typeof slot !== 'object') {
          slot = {};
          target[name] = slot;
        }
        slot.totalMs = roundMs(ms);
        slot.count = count;
        slot.avgMs = count > 0 ? roundMs(ms / count) : 0;
      }
      target.totalMs = roundMs(totalMs);
      target.totalCount = totalCount;
      return target;
    }
  }

  function sanitizeMemorySample(raw, tag = null) {
    const src = raw && typeof raw === 'object' ? raw : {};
    const out = {
      tMs: toNonNegInt(src.tMs, 0),
      frame: toNonNegInt(src.frame, 0),
      liveBindGroups: toNonNegInt(src.liveBindGroups, 0),
      liveTextures: toNonNegInt(src.liveTextures, 0),
      liveBuffers: toNonNegInt(src.liveBuffers, 0),
      liveViews: toNonNegInt(src.liveViews, 0),
      liveDummies: toNonNegInt(src.liveDummies, 0),
      vramBytes: toNonNegInt(src.vramBytes, 0),
      jsHeapUsedBytes: toNonNegInt(src.jsHeapUsedBytes, 0),
    };
    if (typeof tag === 'string' && tag.length > 0) {
      out.tag = tag.slice(0, 32);
    }
    return out;
  }

  class MemoryTimeline {
    constructor(options = {}) {
      const cap =
        toNonNegInt(options.capacity, DEFAULT_MEMORY_TIMELINE_CAPACITY) ||
        DEFAULT_MEMORY_TIMELINE_CAPACITY;
      this._capacity = Math.max(4, Math.min(cap, 1024));
      this._initialIntervalMs =
        toNonNegNumber(options.intervalMs, DEFAULT_MEMORY_TIMELINE_INTERVAL_MS) ||
        DEFAULT_MEMORY_TIMELINE_INTERVAL_MS;
      this._initialFrameStride =
        options.frameStride === 0
          ? 0
          : toNonNegInt(options.frameStride, DEFAULT_MEMORY_TIMELINE_FRAME_STRIDE) ||
            DEFAULT_MEMORY_TIMELINE_FRAME_STRIDE;

      // Pre-allocated typed-array columns for zero-alloc periodic sample recording & in-place thinning.
      this._colTMs = new Float64Array(this._capacity);
      this._colFrame = new Float64Array(this._capacity);
      this._colBindGroups = new Float64Array(this._capacity);
      this._colTextures = new Float64Array(this._capacity);
      this._colBuffers = new Float64Array(this._capacity);
      this._colViews = new Float64Array(this._capacity);
      this._colDummies = new Float64Array(this._capacity);
      this._colVramBytes = new Float64Array(this._capacity);
      this._colJsHeapBytes = new Float64Array(this._capacity);

      this._peakRecord = {
        tMs: 0,
        frame: 0,
        liveBindGroups: 0,
        liveTextures: 0,
        liveBuffers: 0,
        liveViews: 0,
        liveDummies: 0,
        vramBytes: 0,
        jsHeapUsedBytes: 0,
      };
      this._latestRecord = {
        tMs: 0,
        frame: 0,
        liveBindGroups: 0,
        liveTextures: 0,
        liveBuffers: 0,
        liveViews: 0,
        liveDummies: 0,
        vramBytes: 0,
        jsHeapUsedBytes: 0,
      };
      this._latestTag = null;
      this._tagged = [];
      this._destroyed = false;
      this.reset();
    }

    get destroyed() {
      return this._destroyed;
    }

    reset() {
      this._colTMs.fill(0);
      this._colFrame.fill(0);
      this._colBindGroups.fill(0);
      this._colTextures.fill(0);
      this._colBuffers.fill(0);
      this._colViews.fill(0);
      this._colDummies.fill(0);
      this._colVramBytes.fill(0);
      this._colJsHeapBytes.fill(0);
      this._sampleLen = 0;
      this._tagged.length = 0;
      this._intervalMs = this._initialIntervalMs;
      this._frameStride = this._initialFrameStride;
      this._lastSampleTMs = -Infinity;
      this._lastSampleFrame = -Infinity;
      this._totalRecorded = 0;
      this._thinnedCount = 0;
      this._hasPeak = false;
      this._hasLatest = false;
      this._latestTag = null;
    }

    onDeviceLost(options = null) {
      if (options && typeof options === 'object' && options.reset === true) {
        this.reset();
      }
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.reset();
    }

    get capacity() {
      return this._capacity;
    }

    get length() {
      return this._sampleLen;
    }

    get intervalMs() {
      return this._intervalMs;
    }

    get frameStride() {
      return this._frameStride;
    }

    // Zero-alloc gate checked on every frame.
    shouldSample(frame, tMs) {
      if (this._destroyed) return false;
      if (this._sampleLen === 0) return true;
      if (typeof tMs === 'number' && Number.isFinite(tMs) && tMs - this._lastSampleTMs >= this._intervalMs) {
        return true;
      }
      if (
        this._frameStride > 0 &&
        typeof frame === 'number' &&
        Number.isFinite(frame) &&
        frame - this._lastSampleFrame >= this._frameStride
      ) {
        return true;
      }
      return false;
    }

    _notePeakRaw(
      tMs,
      frame,
      liveBindGroups,
      liveTextures,
      liveBuffers,
      liveViews,
      liveDummies,
      vramBytes,
      jsHeapUsedBytes
    ) {
      if (
        !this._hasPeak ||
        vramBytes > this._peakRecord.vramBytes ||
        (vramBytes === this._peakRecord.vramBytes &&
          jsHeapUsedBytes > this._peakRecord.jsHeapUsedBytes)
      ) {
        this._hasPeak = true;
        const p = this._peakRecord;
        p.tMs = tMs;
        p.frame = frame;
        p.liveBindGroups = liveBindGroups;
        p.liveTextures = liveTextures;
        p.liveBuffers = liveBuffers;
        p.liveViews = liveViews;
        p.liveDummies = liveDummies;
        p.vramBytes = vramBytes;
        p.jsHeapUsedBytes = jsHeapUsedBytes;
      }
    }

    // Zero-alloc for periodic samples; tagged samples are strictly capped at MAX_TAGGED_MEMORY_SAMPLES.
    recordSample(rawSample, options = null) {
      if (this._destroyed) {
        return false;
      }
      const tag =
        options && typeof options.tag === 'string' && options.tag.trim().length > 0
          ? options.tag.trim().slice(0, 32)
          : null;
      const src = rawSample && typeof rawSample === 'object' ? rawSample : null;
      const tMs = src ? toNonNegInt(src.tMs, 0) : 0;
      const frame = src ? toNonNegInt(src.frame, 0) : 0;
      const liveBindGroups = src ? toNonNegInt(src.liveBindGroups, 0) : 0;
      const liveTextures = src ? toNonNegInt(src.liveTextures, 0) : 0;
      const liveBuffers = src ? toNonNegInt(src.liveBuffers, 0) : 0;
      const liveViews = src ? toNonNegInt(src.liveViews, 0) : 0;
      const liveDummies = src ? toNonNegInt(src.liveDummies, 0) : 0;
      const vramBytes = src ? toNonNegInt(src.vramBytes, 0) : 0;
      const jsHeapUsedBytes = src ? toNonNegInt(src.jsHeapUsedBytes, 0) : 0;

      this._totalRecorded += 1;
      this._hasLatest = true;
      const latest = this._latestRecord;
      latest.tMs = tMs;
      latest.frame = frame;
      latest.liveBindGroups = liveBindGroups;
      latest.liveTextures = liveTextures;
      latest.liveBuffers = liveBuffers;
      latest.liveViews = liveViews;
      latest.liveDummies = liveDummies;
      latest.vramBytes = vramBytes;
      latest.jsHeapUsedBytes = jsHeapUsedBytes;
      this._latestTag = tag;

      this._notePeakRaw(
        tMs,
        frame,
        liveBindGroups,
        liveTextures,
        liveBuffers,
        liveViews,
        liveDummies,
        vramBytes,
        jsHeapUsedBytes
      );

      if (tag) {
        if (this._tagged.length < MAX_TAGGED_MEMORY_SAMPLES) {
          this._tagged.push(sanitizeMemorySample(rawSample, tag));
        }
        return true;
      }

      this._lastSampleTMs = tMs;
      this._lastSampleFrame = frame;

      const idx = this._sampleLen;
      this._colTMs[idx] = tMs;
      this._colFrame[idx] = frame;
      this._colBindGroups[idx] = liveBindGroups;
      this._colTextures[idx] = liveTextures;
      this._colBuffers[idx] = liveBuffers;
      this._colViews[idx] = liveViews;
      this._colDummies[idx] = liveDummies;
      this._colVramBytes[idx] = vramBytes;
      this._colJsHeapBytes[idx] = jsHeapUsedBytes;
      this._sampleLen = idx + 1;

      // Even thinning matching runtime/gpu/native_exec/memory_model.h:
      // when full, keep every second sample in-place and double intervals so length never exceeds capacity.
      if (this._sampleLen >= this._capacity) {
        let writeIdx = 0;
        for (let i = 0; i < this._sampleLen; i += 2) {
          if (writeIdx !== i) {
            this._colTMs[writeIdx] = this._colTMs[i];
            this._colFrame[writeIdx] = this._colFrame[i];
            this._colBindGroups[writeIdx] = this._colBindGroups[i];
            this._colTextures[writeIdx] = this._colTextures[i];
            this._colBuffers[writeIdx] = this._colBuffers[i];
            this._colViews[writeIdx] = this._colViews[i];
            this._colDummies[writeIdx] = this._colDummies[i];
            this._colVramBytes[writeIdx] = this._colVramBytes[i];
            this._colJsHeapBytes[writeIdx] = this._colJsHeapBytes[i];
          }
          writeIdx += 1;
        }
        this._sampleLen = writeIdx;
        if (this._intervalMs < Number.MAX_SAFE_INTEGER / 2) {
          this._intervalMs *= 2;
        }
        if (this._frameStride > 0 && this._frameStride < Number.MAX_SAFE_INTEGER / 2) {
          this._frameStride *= 2;
        }
        this._thinnedCount += 1;
      }
      return true;
    }

    // Zero-alloc when not due: only invokes sampleProvider() when a sample is due.
    maybeRecordSample(frame, tMs, sampleOrProvider) {
      if (!this.shouldSample(frame, tMs)) {
        return false;
      }
      const raw = typeof sampleOrProvider === 'function' ? sampleOrProvider() : sampleOrProvider;
      if (!raw || typeof raw !== 'object') {
        return false;
      }
      return this.recordSample(raw);
    }

    getSummary() {
      const len = this._sampleLen;
      const samples = new Array(len);
      for (let i = 0; i < len; i += 1) {
        samples[i] = {
          tMs: this._colTMs[i],
          frame: this._colFrame[i],
          liveBindGroups: this._colBindGroups[i],
          liveTextures: this._colTextures[i],
          liveBuffers: this._colBuffers[i],
          liveViews: this._colViews[i],
          liveDummies: this._colDummies[i],
          vramBytes: this._colVramBytes[i],
          jsHeapUsedBytes: this._colJsHeapBytes[i],
        };
      }
      let latest = null;
      if (this._hasLatest) {
        latest = {
          tMs: this._latestRecord.tMs,
          frame: this._latestRecord.frame,
          liveBindGroups: this._latestRecord.liveBindGroups,
          liveTextures: this._latestRecord.liveTextures,
          liveBuffers: this._latestRecord.liveBuffers,
          liveViews: this._latestRecord.liveViews,
          liveDummies: this._latestRecord.liveDummies,
          vramBytes: this._latestRecord.vramBytes,
          jsHeapUsedBytes: this._latestRecord.jsHeapUsedBytes,
        };
        if (this._latestTag !== null) {
          latest.tag = this._latestTag;
        }
      }
      const summary = {
        capacity: this._capacity,
        sampleCount: len,
        totalSamplesRecorded: this._totalRecorded,
        thinnedCount: this._thinnedCount,
        intervalMs: this._intervalMs,
        frameStride: this._frameStride,
        peak: this._hasPeak ? { ...this._peakRecord } : null,
        latest,
        samples,
      };
      if (this._tagged.length > 0) {
        summary.taggedSamples = this._tagged.map((s) => ({ ...s }));
      }
      return summary;
    }
  }

  /**
   * Read live GPU resource counts and memory usage from a WgpuCommandProcessor instance
   * (only called when MemoryTimeline.shouldSample() returns true).
   * Pass an optional reusable `out` object to populate in-place with zero allocations.
   */
  function sampleProcessorMemory(processor, frame, tMs, out) {
    let gpuMem = null;
    if (processor && typeof processor.getGpuMemoryStats === 'function') {
      try {
        gpuMem = processor.getGpuMemoryStats();
      } catch (_) {
        gpuMem = null;
      }
    }
    const ext = processor && processor.extension && typeof processor.extension === 'object'
      ? processor.extension
      : null;
    const liveBindGroups =
      processor && processor.bindGroups instanceof Map ? processor.bindGroups.size : 0;
    const liveTextures =
      processor && processor.textures instanceof Map ? processor.textures.size : 0;
    const liveBuffers =
      processor && processor.buffers instanceof Map ? processor.buffers.size : 0;
    const liveViews =
      processor && processor.textureViews instanceof Map ? processor.textureViews.size : 0;

    let liveDummies = 0;
    if (ext) {
      if (ext._dummyTextureViews instanceof Map) liveDummies += ext._dummyTextureViews.size;
      if (ext._dummyTextures instanceof Map) liveDummies += ext._dummyTextures.size;
      if (ext._dummyBuffers instanceof Map) liveDummies += ext._dummyBuffers.size;
      if (ext._dummySamplers instanceof Map) liveDummies += ext._dummySamplers.size;
      if (ext._dummyBuffer) liveDummies += 1;
      if (ext._dummyTexture) liveDummies += 1;
      if (ext._dummySampler) liveDummies += 1;
    }

    const vramBytes = gpuMem
      ? toNonNegInt(
          gpuMem.vramBytes !== undefined
            ? gpuMem.vramBytes
            : gpuMem.totalLiveGpuBytes !== undefined
              ? gpuMem.totalLiveGpuBytes
              : (gpuMem.liveBufferBytes || 0) + (gpuMem.liveTextureBytes || 0),
          0
        )
      : 0;

    let jsHeapUsedBytes = 0;
    try {
      if (
        typeof performance !== 'undefined' &&
        performance &&
        performance.memory &&
        typeof performance.memory.usedJSHeapSize === 'number' &&
        Number.isFinite(performance.memory.usedJSHeapSize)
      ) {
        jsHeapUsedBytes = Math.max(0, Math.floor(performance.memory.usedJSHeapSize));
      }
    } catch (_) {
      jsHeapUsedBytes = 0;
    }

    const target = out && typeof out === 'object' ? out : {};
    target.tMs = toNonNegInt(tMs, 0);
    target.frame = toNonNegInt(frame, 0);
    target.liveBindGroups = liveBindGroups;
    target.liveTextures = liveTextures;
    target.liveBuffers = liveBuffers;
    target.liveViews = liveViews;
    target.liveDummies = liveDummies;
    target.vramBytes = vramBytes;
    target.jsHeapUsedBytes = jsHeapUsedBytes;
    return target;
  }

  const exportedApi = Object.freeze({
    SAFE_SKIP_SHADERS,
    FRAME_BREAKDOWN_PHASE,
    FRAME_BREAKDOWN_PHASE_NAMES,
    PASS_CMD_KIND,
    PASS_CMD_NAMES,
    DEFAULT_ROLLING_WINDOW_FRAMES,
    DEFAULT_MEMORY_TIMELINE_CAPACITY,
    DEFAULT_MEMORY_TIMELINE_INTERVAL_MS,
    DEFAULT_MEMORY_TIMELINE_FRAME_STRIDE,
    parseShaderHashHex,
    normalizeShaderHashHex,
    parseSkipShaderList,
    ShaderQuarantine,
    FrameBreakdownTracker,
    MemoryTimeline,
    sampleProcessorMemory,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuFrameBreakdown = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6WgpuFrameBreakdown = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
