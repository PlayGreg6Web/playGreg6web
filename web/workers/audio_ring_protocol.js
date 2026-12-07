'use strict';

// SAB audio ring header/atomic helpers, GuestPcmRingReader, AudioRingBuffer,
// sanitized audio-stats telemetry builders, and worker message protocol codecs
// extracted from web/workers/audio_worker.js (Wave-13 Track 5 / Issue #2338).
//
// UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6AudioRingProtocol) and Node.js CommonJS (module.exports).

(function (root) {
  function resolveDspKernels() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6AudioDspKernels) {
      return globalThis.PlayGta6AudioDspKernels;
    }
    if (root && root.PlayGta6AudioDspKernels) {
      return root.PlayGta6AudioDspKernels;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./audio_dsp_kernels.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6AudioDspKernels) {
          return globalThis.PlayGta6AudioDspKernels;
        }
        if (root && root.PlayGta6AudioDspKernels) {
          return root.PlayGta6AudioDspKernels;
        }
      } catch (_err) {
        // Optional sibling script unavailable in isolated VM sandbox.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./audio_dsp_kernels.js');
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling module unavailable in isolated context.
      }
    }
    return null;
  }

  const dsp = resolveDspKernels();

  const DEFAULT_SAMPLE_RATE = dsp ? dsp.DEFAULT_SAMPLE_RATE : 48000;
  const MIN_SAMPLE_RATE = dsp ? dsp.MIN_SAMPLE_RATE : 8000;
  const MAX_SAMPLE_RATE = dsp ? dsp.MAX_SAMPLE_RATE : 384000;
  const DEFAULT_CHANNELS = dsp ? dsp.DEFAULT_CHANNELS : 2;
  const MAX_CHANNELS = dsp ? dsp.MAX_CHANNELS : 8;
  const DEFAULT_FADE_CURVE = dsp ? dsp.DEFAULT_FADE_CURVE : 'linear';
  const MAX_DECLICK_FRAMES = dsp ? dsp.MAX_DECLICK_FRAMES : 4096;
  const DEFAULT_SOFT_CLIP_KNEE = dsp ? dsp.DEFAULT_SOFT_CLIP_KNEE : 1.0;

  const clampVolume = dsp
    ? dsp.clampVolume
    : function clampVolumeFallback(value) {
        if (typeof value !== 'number' || !Number.isFinite(value)) return 1.0;
        if (value < 0) return 0.0;
        if (value > 1) return 1.0;
        return value;
      };

  const sanitizeNonNegInt = dsp
    ? dsp.sanitizeNonNegInt
    : function sanitizeNonNegIntFallback(value, fallback = 0) {
        if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return fallback;
        return Math.floor(value);
      };

  const sanitizePositiveInt = dsp
    ? dsp.sanitizePositiveInt
    : function sanitizePositiveIntFallback(value, fallback, minVal, maxVal) {
        if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
        const n = Math.floor(value);
        if (n < minVal) return fallback;
        if (maxVal !== undefined && n > maxVal) return maxVal;
        return n;
      };

  const sanitizeDeclickFrames = dsp
    ? dsp.sanitizeDeclickFrames
    : function sanitizeDeclickFramesFallback(value, fallback) {
        if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
        const n = Math.floor(value);
        if (n < 0) return fallback;
        if (n > MAX_DECLICK_FRAMES) return MAX_DECLICK_FRAMES;
        return n;
      };

  const sanitizeFadeCurve = dsp
    ? dsp.sanitizeFadeCurve
    : function sanitizeFadeCurveFallback(value, fallback = DEFAULT_FADE_CURVE) {
        if (value === 'cosine' || value === 'linear') return value;
        return fallback;
      };

  const sanitizeSampleRate = dsp
    ? dsp.sanitizeSampleRate
    : function sanitizeSampleRateFallback(value) {
        if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
          return DEFAULT_SAMPLE_RATE;
        }
        if (value < MIN_SAMPLE_RATE) return MIN_SAMPLE_RATE;
        if (value > MAX_SAMPLE_RATE) return MAX_SAMPLE_RATE;
        return Math.floor(value);
      };

  const isSharedArrayBuffer = dsp
    ? dsp.isSharedArrayBuffer
    : function isSharedArrayBufferFallback(buf) {
        return typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer;
      };

  const isDetachedArrayBuffer = dsp
    ? dsp.isDetachedArrayBuffer
    : function isDetachedArrayBufferFallback(buf) {
        if (!(buf instanceof ArrayBuffer)) return false;
        if (typeof buf.detached === 'boolean') return buf.detached;
        try {
          void buf.byteLength;
          return false;
        } catch (_err) {
          return true;
        }
      };

  function resolveLiveDsp() {
    return (
      dsp ||
      (typeof globalThis !== 'undefined' && globalThis.PlayGta6AudioDspKernels) ||
      (root && root.PlayGta6AudioDspKernels) ||
      null
    );
  }

  // Ring buffer capacity defaults.
  const DEFAULT_CAPACITY_FRAMES = 16384; // ~341 ms @ 48 kHz for jitter/hitch absorption
  const MAX_CAPACITY_FRAMES = 1048576;
  const MAX_PULL_SCRATCH_FRAMES = 65536; // Bounded planar-pull scratch cap (~512 KiB stereo)

  // Bounded headless/suspended drain defaults (48 kHz real-time paced)
  // and active-mode guest PCM pump cadence (well above Chrome's 4 ms timer clamp).
  const DEFAULT_DRAIN_INTERVAL_MS = 20;
  const DEFAULT_ACTIVE_PUMP_INTERVAL_MS = 8;
  const MIN_DRAIN_INTERVAL_MS = 4;
  const MAX_DRAIN_INTERVAL_MS = 250;
  const MAX_DRAIN_ELAPSED_MS = 100;

  // W293/W299: Target jitter/latency buffer tuning bounds (clamped to [10, 120] ms, default 30 ms).
  const DEFAULT_TARGET_LATENCY_MS = 30;
  const MIN_TARGET_LATENCY_MS = 10;
  const MAX_TARGET_LATENCY_MS = 120;

  const MAX_ID_STRING_LEN = 128;

  const OUTPUT_STATES = Object.freeze({
    ACTIVE: 'active',
    SUSPENDED: 'suspended',
    HEADLESS_DRAIN: 'headless-drain',
  });

  // W222: Bounded ring-overflow drop policies and underrun recovery defaults.
  const OVERFLOW_POLICIES = Object.freeze({
    DROP_TAIL: 'drop-tail',
    DROP_NEWEST: 'drop-newest',
    DROP_OLDEST: 'drop-oldest',
  });
  const DEFAULT_OVERFLOW_POLICY = OVERFLOW_POLICIES.DROP_TAIL;
  const DEFAULT_MAX_FILL_RATIO = 1.0;
  const DEFAULT_UNDERRUN_RECOVERY_FRAMES = 0;

  // W235: Host stereo PCM ring defaults mirroring runtime/os/audio_downmix.h (Playgta6AudioRing).
  const GUEST_PCM_RING_DEFAULT_SAMPLE_RATE = 48000;
  const GUEST_PCM_RING_CHANNELS = 2;
  const GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES = 1 << 17; // 131072 floats = 65536 stereo frames
  const GUEST_PCM_RING_MIN_CAPACITY_SAMPLES = 2;
  const GUEST_PCM_RING_MAX_CAPACITY_SAMPLES = 1 << 24;
  const GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES = 480; // 10 ms @ 48 kHz
  const GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES = 4096; // ~85 ms zero-alloc burst chunk
  const GUEST_PCM_RING_MAX_QUANTUM_FRAMES = 65536;
  const GUEST_TRIM_CROSSFADE_FRAMES = 64; // ~1.33 ms @ 48 kHz click-free backlog trim splice
  const GUEST_HIGH_WATERMARK_MS = 250; // Trim active guest-ring backlog only above 250 ms (>180 ms burst)
  const GUEST_TARGET_WATERMARK_MS = 96; // Post-trim steady cushion (~4608 frames @ 48 kHz)
  const GUEST_RESUME_HIGH_WATERMARK_MS = 120; // Trim stale backlog on resume/unlock above 120 ms
  const GUEST_RESUME_TARGET_WATERMARK_MS = 80; // Post-resume fresh cushion (~3840 frames @ 48 kHz)
  const GUEST_THROTTLED_DRAIN_HIGH_WATERMARK_MS = 200; // Trim during 1 Hz throttled background drain
  const ACTIVE_STALL_EVICT_MS = 60; // Dead-consumer wall-clock threshold (>21 ms OS hardware buffer / GPU jitter) before SPSC fallback
  const ACTIVE_STALL_EVICT_MAX_TICKS = 16; // Fallback tick bound if monotonic clock is frozen in tests

  // O43 (#1028/#663): Live audio-stats BroadcastChannel telemetry defaults matching
  // web/loader.js & web/app_bootstrap.js ('game-progress').
  const PROGRESS_CHANNEL_NAME = 'game-progress';
  const DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS = 1000;
  const MIN_TELEMETRY_BROADCAST_INTERVAL_MS = 50;
  const MAX_TELEMETRY_BROADCAST_INTERVAL_MS = 60000;

  // Atomic Int32 header layout at byte offset 0..32 of the SharedArrayBuffer.
  const HDR_WRITE_CURSOR = 0;
  const HDR_READ_CURSOR = 1;
  const HDR_CAPACITY_FRAMES = 2;
  const HDR_CHANNELS = 3;
  const HDR_UNDERRUNS = 4;
  const HDR_UNDERRUN_FRAMES = 5;
  const HDR_OVERFLOWS = 6;
  const HDR_DROPPED_FRAMES = 7;

  const RING_HEADER_INT32_COUNT = 8;
  const RING_HEADER_BYTES = RING_HEADER_INT32_COUNT * Int32Array.BYTES_PER_ELEMENT;

  function clampTargetLatencyMs(value, fallback = DEFAULT_TARGET_LATENCY_MS) {
    const safeFallback =
      typeof fallback === 'number' && Number.isFinite(fallback)
        ? fallback <= MIN_TARGET_LATENCY_MS
          ? MIN_TARGET_LATENCY_MS
          : fallback >= MAX_TARGET_LATENCY_MS
            ? MAX_TARGET_LATENCY_MS
            : fallback
        : DEFAULT_TARGET_LATENCY_MS;
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return safeFallback;
    }
    if (value <= MIN_TARGET_LATENCY_MS) return MIN_TARGET_LATENCY_MS;
    if (value >= MAX_TARGET_LATENCY_MS) return MAX_TARGET_LATENCY_MS;
    return value;
  }

  function sanitizeMessageId(id) {
    if (typeof id === 'number' && Number.isFinite(id)) {
      return id;
    }
    if (typeof id === 'string') {
      return id.length > MAX_ID_STRING_LEN ? id.slice(0, MAX_ID_STRING_LEN) : id;
    }
    return undefined;
  }

  function normalizeOutputState(value, fallback = OUTPUT_STATES.HEADLESS_DRAIN) {
    if (typeof value !== 'string') {
      return fallback;
    }
    const normalized = value.trim().toLowerCase();
    if (
      normalized === OUTPUT_STATES.ACTIVE ||
      normalized === 'running' ||
      normalized === 'worklet' ||
      normalized === 'live' ||
      normalized === 'playing'
    ) {
      return OUTPUT_STATES.ACTIVE;
    }
    if (normalized === OUTPUT_STATES.SUSPENDED || normalized === 'interrupted') {
      return OUTPUT_STATES.SUSPENDED;
    }
    if (
      normalized === OUTPUT_STATES.HEADLESS_DRAIN ||
      normalized === 'headless' ||
      normalized === 'unavailable' ||
      normalized === 'unsupported' ||
      normalized === 'closed' ||
      normalized === 'error'
    ) {
      return OUTPUT_STATES.HEADLESS_DRAIN;
    }
    return fallback;
  }

  function detectDefaultOutputState() {
    const hasAudioCtx =
      typeof globalThis !== 'undefined' &&
      (typeof globalThis.AudioContext === 'function' ||
        typeof globalThis.webkitAudioContext === 'function');
    const hasWorklet =
      typeof globalThis !== 'undefined' &&
      typeof globalThis.AudioWorkletNode === 'function';
    if (hasAudioCtx && hasWorklet) {
      return OUTPUT_STATES.ACTIVE;
    }
    return OUTPUT_STATES.HEADLESS_DRAIN;
  }

  function normalizeOverflowPolicy(value, fallback = DEFAULT_OVERFLOW_POLICY) {
    if (typeof value !== 'string') {
      return fallback;
    }
    const normalized = value.trim().toLowerCase();
    if (
      normalized === OVERFLOW_POLICIES.DROP_TAIL ||
      normalized === 'tail' ||
      normalized === 'partial'
    ) {
      return OVERFLOW_POLICIES.DROP_TAIL;
    }
    if (
      normalized === OVERFLOW_POLICIES.DROP_NEWEST ||
      normalized === 'newest' ||
      normalized === 'drop-packet'
    ) {
      return OVERFLOW_POLICIES.DROP_NEWEST;
    }
    if (
      normalized === OVERFLOW_POLICIES.DROP_OLDEST ||
      normalized === 'oldest' ||
      normalized === 'evict-oldest'
    ) {
      return OVERFLOW_POLICIES.DROP_OLDEST;
    }
    return fallback;
  }

  function sanitizeFillRatio(value, fallback = DEFAULT_MAX_FILL_RATIO) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return fallback;
    }
    if (value > 1.0) return 1.0;
    return value;
  }

  function sanitizeErrorMessage(err) {
    const raw =
      err && typeof err.message === 'string'
        ? err.message
        : String(err || 'Unknown audio worker error');
    // Strip control characters and clamp length to prevent noisy/leaky error strings.
    const clean = raw.replace(/[\r\n\t]+/g, ' ').trim();
    return clean.length > 200 ? clean.slice(0, 200) : clean;
  }

  /**
   * Filters a postMessage transfer list so SharedArrayBuffers, detached
   * ArrayBuffers, TypedArray views, and duplicates never trigger DataCloneError.
   *
   * @param {any[]} transfer
   * @returns {any[]}
   */
  function sanitizeTransferList(transfer) {
    if (!Array.isArray(transfer) || transfer.length === 0) {
      return [];
    }
    if (transfer.length === 1) {
      const item = transfer[0];
      if (!item || typeof item !== 'object' || isSharedArrayBuffer(item) || ArrayBuffer.isView(item) || (item instanceof ArrayBuffer && isDetachedArrayBuffer(item))) {
        return [];
      }
      return [item];
    }
    const out = [];
    const seen = new Set();
    for (let i = 0; i < transfer.length; i++) {
      const item = transfer[i];
      if (!item || typeof item !== 'object') {
        continue;
      }
      if (isSharedArrayBuffer(item)) {
        continue;
      }
      if (item instanceof ArrayBuffer && isDetachedArrayBuffer(item)) {
        continue;
      }
      if (ArrayBuffer.isView(item)) {
        continue;
      }
      if (!seen.has(item)) {
        seen.add(item);
        out.push(item);
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // SAB Ring Header & Atomic Cursor Helpers
  // ---------------------------------------------------------------------------

  function isPowerOfTwo(value) {
    return Number.isInteger(value) && value > 0 && (value & (value - 1)) === 0;
  }

  function sanitizeAlignedByteOffset(value, name) {
    let num = value;
    if (typeof num === 'bigint') {
      if (num < 0n || num > 9007199254740991n) {
        throw new RangeError(`${name} byte offset is out of safe range`);
      }
      num = Number(num);
    }
    if (typeof num !== 'number' || !Number.isFinite(num) || !Number.isInteger(num) || num < 0) {
      throw new RangeError(`${name} must be a non-negative integer byte offset, got ${value}`);
    }
    if (num % 4 !== 0) {
      throw new RangeError(`${name} (${num}) must be 4-byte aligned`);
    }
    return num;
  }

  function resolveGuestRingSab(descriptor) {
    if (!descriptor || typeof descriptor !== 'object' || Array.isArray(descriptor)) {
      throw new TypeError('Guest PCM ring descriptor must be an object');
    }
    const candidate =
      descriptor.sab !== undefined
        ? descriptor.sab
        : descriptor.buffer !== undefined
          ? descriptor.buffer
          : descriptor.memory && typeof descriptor.memory === 'object'
            ? descriptor.memory.buffer
            : undefined;
    if (!isSharedArrayBuffer(candidate)) {
      throw new TypeError('Guest PCM ring requires a SharedArrayBuffer');
    }
    return candidate;
  }

  function normalizeDoubleModuloCursor(cursor, modulus) {
    if (cursor >= 0 && cursor < modulus) {
      return cursor;
    }
    const norm = cursor % modulus;
    return norm < 0 ? norm + modulus : norm;
  }

  function computeRingUsedFrames(writeCursor, readCursor, capacityFrames, modulus) {
    const write = normalizeDoubleModuloCursor(writeCursor, modulus);
    const read = normalizeDoubleModuloCursor(readCursor, modulus);
    let used = write - read;
    if (used < 0) {
      used += modulus;
    }
    if (used < 0) return 0;
    if (used > capacityFrames) return capacityFrames;
    return used;
  }

  function initAudioRingHeader(ctrl, capacityFrames, channels) {
    Atomics.store(ctrl, HDR_WRITE_CURSOR, 0);
    Atomics.store(ctrl, HDR_READ_CURSOR, 0);
    Atomics.store(ctrl, HDR_CAPACITY_FRAMES, capacityFrames);
    Atomics.store(ctrl, HDR_CHANNELS, channels);
    Atomics.store(ctrl, HDR_UNDERRUNS, 0);
    Atomics.store(ctrl, HDR_UNDERRUN_FRAMES, 0);
    Atomics.store(ctrl, HDR_OVERFLOWS, 0);
    Atomics.store(ctrl, HDR_DROPPED_FRAMES, 0);
  }

  function resetAudioRingHeaderCounters(ctrl) {
    Atomics.store(ctrl, HDR_WRITE_CURSOR, 0);
    Atomics.store(ctrl, HDR_READ_CURSOR, 0);
    Atomics.store(ctrl, HDR_UNDERRUNS, 0);
    Atomics.store(ctrl, HDR_UNDERRUN_FRAMES, 0);
    Atomics.store(ctrl, HDR_OVERFLOWS, 0);
    Atomics.store(ctrl, HDR_DROPPED_FRAMES, 0);
  }

  function readAudioRingHeader(ctrl, out = null) {
    const target = out && typeof out === 'object' ? out : {};
    target.writeCursor = Atomics.load(ctrl, HDR_WRITE_CURSOR);
    target.readCursor = Atomics.load(ctrl, HDR_READ_CURSOR);
    target.capacityFrames = Atomics.load(ctrl, HDR_CAPACITY_FRAMES);
    target.channels = Atomics.load(ctrl, HDR_CHANNELS);
    target.underruns = Atomics.load(ctrl, HDR_UNDERRUNS) >>> 0;
    target.underrunFrames = Atomics.load(ctrl, HDR_UNDERRUN_FRAMES) >>> 0;
    target.overflows = Atomics.load(ctrl, HDR_OVERFLOWS) >>> 0;
    target.droppedFrames = Atomics.load(ctrl, HDR_DROPPED_FRAMES) >>> 0;
    return target;
  }

  // ---------------------------------------------------------------------------
  // Telemetry Snapshot Builders & Worker Message Protocol Codecs
  // ---------------------------------------------------------------------------

  /**
   * Builds a strictly sanitized `audio-stats` telemetry snapshot containing only
   * finite numeric counters, booleans, and whitelisted enum strings.
   * Strips raw buffers, SharedArrayBuffers, host paths, and unknown fields.
   *
   * @param {object|null} source
   * @param {{ now?: () => number, timestamp?: number }} [options]
   */
  function buildAudioTelemetrySnapshot(source, options = {}) {
    let raw = null;
    if (source && typeof source === 'object') {
      if (typeof source.getStats === 'function') {
        try {
          raw = source.getStats();
        } catch (_err) {
          raw = null;
        }
      } else {
        raw = source;
      }
    }

    const s = raw && typeof raw === 'object' ? raw : {};
    const rawTs =
      options.timestamp !== undefined
        ? options.timestamp
        : typeof options.now === 'function'
          ? options.now()
          : Date.now();
    const timestamp =
      typeof rawTs === 'number' && Number.isFinite(rawTs) && rawTs >= 0
        ? Math.floor(rawTs)
        : 0;

    const initialized = Boolean(s.initialized);
    const sampleRate = sanitizeSampleRate(s.sampleRate);
    const channels = sanitizePositiveInt(s.channels, DEFAULT_CHANNELS, 1, MAX_CHANNELS);
    const capacityFrames = sanitizeNonNegInt(s.capacityFrames, 0);
    const availableFrames = Math.min(
      sanitizeNonNegInt(s.availableFrames, 0),
      capacityFrames > 0 ? capacityFrames : sanitizeNonNegInt(s.availableFrames, 0)
    );
    const freeFrames =
      capacityFrames > 0
        ? Math.max(0, capacityFrames - availableFrames)
        : sanitizeNonNegInt(s.freeFrames, 0);
    const volume = clampVolume(s.volume !== undefined ? s.volume : 1.0);
    const muted = Boolean(s.muted);
    const effectiveGain = muted ? 0.0 : volume;
    const underruns = sanitizeNonNegInt(
      s.underruns !== undefined ? s.underruns : s.underrunCount,
      0
    );
    const underrunCount = sanitizeNonNegInt(
      s.underrunCount !== undefined ? s.underrunCount : underruns,
      underruns
    );
    const underrunFrames = sanitizeNonNegInt(s.underrunFrames, 0);
    const fadeOutCount = sanitizeNonNegInt(s.fadeOutCount, 0);
    const fadeInCount = sanitizeNonNegInt(s.fadeInCount, 0);
    const underrunFadeCount = sanitizeNonNegInt(
      s.underrunFadeCount !== undefined ? s.underrunFadeCount : fadeOutCount,
      fadeOutCount
    );
    const recoveryFadeCount = sanitizeNonNegInt(
      s.recoveryFadeCount !== undefined ? s.recoveryFadeCount : fadeInCount,
      fadeInCount
    );
    const rawPeakFill = sanitizeNonNegInt(s.peakFillFrames, 0);
    const peakFillFrames =
      capacityFrames > 0 ? Math.min(rawPeakFill, capacityFrames) : rawPeakFill;
    const rawMinFill = sanitizeNonNegInt(s.minFillFrames, 0);
    const minFillFrames =
      capacityFrames > 0 ? Math.min(rawMinFill, capacityFrames) : rawMinFill;
    const rawAvgFillRatio =
      typeof s.avgFillRatio === 'number' && Number.isFinite(s.avgFillRatio)
        ? s.avgFillRatio
        : 0.0;
    const avgFillRatio =
      rawAvgFillRatio < 0 ? 0.0 : rawAvgFillRatio > 1 ? 1.0 : rawAvgFillRatio;
    const overflows = sanitizeNonNegInt(s.overflows, 0);
    const overruns = sanitizeNonNegInt(
      s.overruns !== undefined ? s.overruns : overflows,
      overflows
    );
    const droppedFrames = sanitizeNonNegInt(s.droppedFrames, 0);
    const totalPushedFrames = sanitizeNonNegInt(s.totalPushedFrames, 0);
    const totalPulledFrames = sanitizeNonNegInt(s.totalPulledFrames, 0);
    const framesDrained = sanitizeNonNegInt(s.framesDrained, 0);
    const drainTicks = sanitizeNonNegInt(s.drainTicks, 0);
    const rejectedPackets = sanitizeNonNegInt(s.rejectedPackets, 0);
    const sabCopiedPackets = sanitizeNonNegInt(s.sabCopiedPackets, 0);
    const sanitizedSamples = sanitizeNonNegInt(
      s.sanitizedSamples !== undefined
        ? s.sanitizedSamples
        : s.nanSanitizedSamples !== undefined
          ? s.nanSanitizedSamples
          : s.sanitizedNonFiniteSamples,
      0
    );
    const nanSanitizedSamples = sanitizeNonNegInt(
      s.nanSanitizedSamples !== undefined ? s.nanSanitizedSamples : sanitizedSamples,
      sanitizedSamples
    );
    const sanitizedNonFiniteSamples = sanitizeNonNegInt(
      s.sanitizedNonFiniteSamples !== undefined
        ? s.sanitizedNonFiniteSamples
        : sanitizedSamples,
      sanitizedSamples
    );
    const downmixedFrames = sanitizeNonNegInt(s.downmixedFrames, 0);
    const resampledFrames = sanitizeNonNegInt(s.resampledFrames, 0);
    const clippedSamples = sanitizeNonNegInt(s.clippedSamples, 0);
    const softClippedSamples = sanitizeNonNegInt(s.softClippedSamples, 0);
    const targetLatencyMs = clampTargetLatencyMs(s.targetLatencyMs, DEFAULT_TARGET_LATENCY_MS);
    const zeroAllocDrains = sanitizeNonNegInt(s.zeroAllocDrains, 0);
    const activeVoicePeak = sanitizeNonNegInt(
      s.activeVoicePeak !== undefined ? s.activeVoicePeak : s.activeVoices,
      0
    );
    const packetsReceived = sanitizeNonNegInt(s.packetsReceived, 0);
    const framesDecoded = sanitizeNonNegInt(
      s.framesDecoded !== undefined ? s.framesDecoded : totalPushedFrames,
      0
    );
    const droppedPackets = sanitizeNonNegInt(s.droppedPackets, 0);
    const underrunRecoveries = sanitizeNonNegInt(s.underrunRecoveries, 0);
    const rawBufferFillPct =
      typeof s.bufferFillPct === 'number' && Number.isFinite(s.bufferFillPct)
        ? s.bufferFillPct
        : capacityFrames > 0
          ? (availableFrames / capacityFrames) * 100
          : 0.0;
    const bufferFillPct =
      rawBufferFillPct < 0 ? 0.0 : rawBufferFillPct > 100 ? 100.0 : rawBufferFillPct;
    const scratchAllocations = sanitizeNonNegInt(s.scratchAllocations, 0);
    const scratchReuses = sanitizeNonNegInt(s.scratchReuses, 0);
    const scratchBufferReuses = sanitizeNonNegInt(
      s.scratchBufferReuses !== undefined ? s.scratchBufferReuses : scratchReuses,
      scratchReuses
    );
    const fastCosineRamps = sanitizeNonNegInt(s.fastCosineRamps, 0);
    const overflowPolicy = normalizeOverflowPolicy(s.overflowPolicy, DEFAULT_OVERFLOW_POLICY);
    const maxFillRatio = sanitizeFillRatio(s.maxFillRatio, DEFAULT_MAX_FILL_RATIO);
    const outputState = normalizeOutputState(s.outputState, OUTPUT_STATES.HEADLESS_DRAIN);
    const guestRingAttached = Boolean(s.guestRingAttached);
    const guestFramesDrained = sanitizeNonNegInt(s.guestFramesDrained, 0);
    const guestUnderruns = sanitizeNonNegInt(s.guestUnderruns, 0);
    const guestOverruns = sanitizeNonNegInt(s.guestOverruns, 0);
    const rawGuestPeakLevel =
      typeof s.guestPeakLevel === 'number' && Number.isFinite(s.guestPeakLevel)
        ? s.guestPeakLevel
        : 0.0;
    const guestPeakLevel =
      rawGuestPeakLevel < 0 ? 0.0 : rawGuestPeakLevel > 1 ? 1.0 : rawGuestPeakLevel;

    return {
      type: 'audio-stats',
      timestamp,
      stats: {
        initialized,
        outputState,
        sampleRate,
        channels,
        capacityFrames,
        availableFrames,
        freeFrames,
        bufferFillPct,
        volume,
        muted,
        effectiveGain,
        framesDrained,
        packetsReceived,
        framesDecoded,
        droppedPackets,
        underruns,
        underrunCount,
        underrunFrames,
        underrunRecoveries,
        fadeOutCount,
        fadeInCount,
        underrunFadeCount,
        recoveryFadeCount,
        peakFillFrames,
        minFillFrames,
        avgFillRatio,
        overruns,
        overflows,
        overflowPolicy,
        maxFillRatio,
        targetLatencyMs,
        droppedFrames,
        totalPushedFrames,
        totalPulledFrames,
        drainTicks,
        rejectedPackets,
        sabCopiedPackets,
        sanitizedSamples,
        nanSanitizedSamples,
        sanitizedNonFiniteSamples,
        downmixedFrames,
        resampledFrames,
        clippedSamples,
        softClippedSamples,
        activeVoicePeak,
        scratchAllocations,
        scratchReuses,
        scratchBufferReuses,
        fastCosineRamps,
        zeroAllocDrains,
        guestRingAttached,
        guestFramesDrained,
        guestUnderruns,
        guestOverruns,
        guestPeakLevel,
      },
    };
  }

  function buildEmptyRingStats(worker) {
    return {
      capacityFrames: 0,
      channels: worker.channels,
      availableFrames: 0,
      freeFrames: 0,
      bufferFillPct: 0.0,
      volume: worker.volume,
      muted: worker.muted,
      effectiveGain: worker.effectiveGain(),
      declickFrames: worker._declickFrames,
      overflowPolicy: worker._overflowPolicy,
      maxFillRatio: worker._maxFillRatio,
      underrunRecoveryFrames: worker._underrunRecoveryFrames,
      underruns: 0,
      underrunCount: 0,
      underrunFrames: 0,
      underrunRecoveries: 0,
      fadeOutCount: 0,
      fadeInCount: 0,
      fastCosineRamps: 0,
      scratchBufferReuses: 0,
      peakFillFrames: 0,
      minFillFrames: 0,
      avgFillRatio: 0.0,
      overflows: 0,
      overruns: 0,
      droppedFrames: 0,
    };
  }

  function extractRingSabFromMessage(msg) {
    if (!msg || typeof msg !== 'object') {
      return null;
    }
    if (msg.ringSab !== undefined && msg.ringSab !== null) return msg.ringSab;
    if (msg.audioSab !== undefined && msg.audioSab !== null) return msg.audioSab;
    if (msg.sab !== undefined && msg.sab !== null) return msg.sab;
    return null;
  }

  function extractGuestRingDescriptor(msg) {
    if (!msg || typeof msg !== 'object') {
      return msg;
    }
    if (msg.ring && typeof msg.ring === 'object') return msg.ring;
    if (msg.descriptor && typeof msg.descriptor === 'object') return msg.descriptor;
    if (typeof msg.attachGuestPcmRing === 'object' && msg.attachGuestPcmRing !== null) {
      return msg.attachGuestPcmRing;
    }
    return msg;
  }

  function classifyAudioWorkerMessage(msg) {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) {
      return 'invalid';
    }
    if (msg.init || msg.type === 'init') return 'init';
    if (
      msg.attachRingSab ||
      msg.type === 'attach-ring-sab' ||
      msg.type === 'attachRingSab' ||
      msg.type === 'attach-sab'
    ) {
      return 'attach-ring-sab';
    }
    if (msg.pushPcm) return 'push-pcm';
    if (msg.pullPlanar) return 'pull-planar';
    if (msg.attachGuestPcmRing || msg.type === 'attach-guest-pcm-ring') {
      return 'attach-guest-pcm-ring';
    }
    if (msg.drainGuestPcmRing || msg.type === 'drain-guest-pcm-ring') {
      return 'drain-guest-pcm-ring';
    }
    if (msg.detachGuestPcmRing || msg.type === 'detach-guest-pcm-ring') {
      return 'detach-guest-pcm-ring';
    }
    if (msg.drain || msg.drainRing) return 'drain';
    if (
      msg.type === 'set-target-latency' ||
      msg.type === 'setTargetLatencyMs' ||
      msg.type === 'setTargetLatency' ||
      msg.setTargetLatency ||
      msg.setTargetLatencyMs
    ) {
      return 'set-target-latency';
    }
    if (msg.type === 'setFadeCurve' || msg.type === 'set-fade-curve' || msg.setFadeCurve) {
      return 'set-fade-curve';
    }
    if (msg.setSampleRate || msg.type === 'set-sample-rate' || msg.type === 'setSampleRate') {
      return 'set-sample-rate';
    }
    if (msg.setOutputState || msg.type === 'output-state' || msg.type === 'audio-context-state') {
      return 'set-output-state';
    }
    if (msg.setVolume || msg.type === 'setVolume' || msg.type === 'setMasterGain') {
      return 'set-volume';
    }
    if (msg.setMute || msg.type === 'setMuted' || msg.type === 'setMute') {
      return 'set-mute';
    }
    if (msg.reset || msg.type === 'reset') return 'reset';
    if (msg.destroy || msg.type === 'destroy') return 'destroy';
    if (msg.stop || msg.type === 'stop') return 'stop';
    if (msg.stats || msg.type === 'audio-stats' || msg.type === 'request-audio-stats') {
      return 'stats';
    }
    return 'unknown';
  }

  function formatFirstGuestDrainMilestoneLabel(guestFramesDrained, sampleRate, peakLevel) {
    const peak = Number.isFinite(peakLevel) ? peakLevel.toFixed(4) : '0.0000';
    return `[audio] first_guest_pcm_drain guest_frames_drained=${guestFramesDrained} sampleRate=${sampleRate} peak=${peak}`;
  }

  function buildAudioStatsReply(source, safeId, options) {
    const snapshot = buildAudioTelemetrySnapshot(source, options);
    return {
      type: 'audio-stats',
      id: safeId,
      stats: snapshot.stats,
      timestamp: snapshot.timestamp,
    };
  }

  // ---------------------------------------------------------------------------
  // Lock-Free SPSC Guest PCM Ring Reader (Playgta6AudioRing)
  // ---------------------------------------------------------------------------

  /**
   * Lock-free SPSC reader for the runtime's stereo interleaved float32 PCM ring
   * (`Playgta6AudioRing` in `runtime/os/audio_downmix.h`).
   *
   * - Free-running uint32 sample cursors wrapping at 2^32.
   * - Power-of-two float32 sample capacity (slot = index & (capacity - 1)).
   * - Zero per-quantum heap allocation during `readInto`.
   * - Non-finite sanitization, smooth soft-clipping into [-1, 1], underrun
   *   silence fill, and overrun drop accounting.
   */
  function copyTrimXfadeSpan(ringData, srcStart, dst, dstStart, count, xKnee, negXKnee, xHeadroom) {
    if (xHeadroom <= 0.0) {
      for (let i = 0; i < count; i++) {
        let v = ringData[srcStart + i];
        dst[dstStart + i] = v - v !== 0 ? 0.0 : v > xKnee ? 1.0 : v < negXKnee ? -1.0 : v;
      }
      return;
    }
    for (let i = 0; i < count; i++) {
      let v = ringData[srcStart + i];
      if (v - v !== 0) v = 0.0;
      else if (v > xKnee) { const c = xKnee + xHeadroom * Math.tanh((v - xKnee) / xHeadroom); v = c > 1.0 ? 1.0 : c; }
      else if (v < negXKnee) { const c = xKnee + xHeadroom * Math.tanh((-v - xKnee) / xHeadroom); v = c > 1.0 ? -1.0 : -c; }
      dst[dstStart + i] = v;
    }
  }

  class GuestPcmRingReader {
    constructor(descriptor) {
      const sab = resolveGuestRingSab(descriptor);

      const channels =
        descriptor.channels !== undefined ? descriptor.channels : GUEST_PCM_RING_CHANNELS;
      if (!Number.isInteger(channels) || channels !== GUEST_PCM_RING_CHANNELS) {
        throw new RangeError(
          `Guest PCM ring requires stereo (${GUEST_PCM_RING_CHANNELS}) channels, got ${channels}`
        );
      }

      const rawSampleRate =
        descriptor.sampleRate !== undefined
          ? descriptor.sampleRate
          : descriptor.sample_rate !== undefined
            ? descriptor.sample_rate
            : GUEST_PCM_RING_DEFAULT_SAMPLE_RATE;
      if (
        typeof rawSampleRate !== 'number' ||
        !Number.isFinite(rawSampleRate) ||
        rawSampleRate < MIN_SAMPLE_RATE ||
        rawSampleRate > MAX_SAMPLE_RATE
      ) {
        throw new RangeError(
          `Guest PCM ring sampleRate must be in [${MIN_SAMPLE_RATE}, ${MAX_SAMPLE_RATE}], got ${rawSampleRate}`
        );
      }
      const sampleRate = Math.floor(rawSampleRate);

      const rawBase =
        descriptor.dataByteOffset !== undefined
          ? descriptor.dataByteOffset
          : descriptor.base !== undefined
            ? descriptor.base
            : descriptor.dataOffset;
      const dataByteOffset = sanitizeAlignedByteOffset(rawBase, 'dataByteOffset');

      let capacitySamples;
      if (descriptor.capacitySamples !== undefined) {
        capacitySamples = descriptor.capacitySamples;
      } else if (descriptor.capacity !== undefined) {
        capacitySamples = descriptor.capacity;
      } else if (descriptor.capacityFrames !== undefined) {
        if (!Number.isInteger(descriptor.capacityFrames) || descriptor.capacityFrames <= 0) {
          throw new RangeError(
            `Guest PCM ring capacityFrames must be a positive integer, got ${descriptor.capacityFrames}`
          );
        }
        capacitySamples = descriptor.capacityFrames * channels;
      } else {
        throw new RangeError(
          'Guest PCM ring requires capacity, capacitySamples, or capacityFrames'
        );
      }

      if (
        !isPowerOfTwo(capacitySamples) ||
        capacitySamples < GUEST_PCM_RING_MIN_CAPACITY_SAMPLES ||
        capacitySamples > GUEST_PCM_RING_MAX_CAPACITY_SAMPLES
      ) {
        throw new RangeError(
          `Guest PCM ring capacitySamples must be a power of two in [${GUEST_PCM_RING_MIN_CAPACITY_SAMPLES}, ${GUEST_PCM_RING_MAX_CAPACITY_SAMPLES}], got ${capacitySamples}`
        );
      }

      const dataByteLength = capacitySamples * Float32Array.BYTES_PER_ELEMENT;
      if (dataByteOffset + dataByteLength > sab.byteLength) {
        throw new RangeError(
          `Guest PCM ring data region [${dataByteOffset}, ${dataByteOffset + dataByteLength}) exceeds SharedArrayBuffer byteLength (${sab.byteLength})`
        );
      }

      const rawReadOffset =
        descriptor.readIndexByteOffset !== undefined
          ? descriptor.readIndexByteOffset
          : descriptor.read_index_ptr !== undefined
            ? descriptor.read_index_ptr
            : descriptor.readIndexPtr !== undefined
              ? descriptor.readIndexPtr
              : descriptor.readIndexOffset;
      const rawWriteOffset =
        descriptor.writeIndexByteOffset !== undefined
          ? descriptor.writeIndexByteOffset
          : descriptor.write_index_ptr !== undefined
            ? descriptor.write_index_ptr
            : descriptor.writeIndexPtr !== undefined
              ? descriptor.writeIndexPtr
              : descriptor.writeIndexOffset;

      const readIndexByteOffset = sanitizeAlignedByteOffset(rawReadOffset, 'readIndexByteOffset');
      const writeIndexByteOffset = sanitizeAlignedByteOffset(rawWriteOffset, 'writeIndexByteOffset');

      if (readIndexByteOffset + Int32Array.BYTES_PER_ELEMENT > sab.byteLength) {
        throw new RangeError(
          `Guest PCM ring readIndexByteOffset (${readIndexByteOffset}) exceeds SharedArrayBuffer byteLength (${sab.byteLength})`
        );
      }
      if (writeIndexByteOffset + Int32Array.BYTES_PER_ELEMENT > sab.byteLength) {
        throw new RangeError(
          `Guest PCM ring writeIndexByteOffset (${writeIndexByteOffset}) exceeds SharedArrayBuffer byteLength (${sab.byteLength})`
        );
      }
      if (readIndexByteOffset === writeIndexByteOffset) {
        throw new RangeError(
          'Guest PCM ring readIndexByteOffset and writeIndexByteOffset must not alias'
        );
      }
      const dataEnd = dataByteOffset + dataByteLength;
      if (readIndexByteOffset >= dataByteOffset && readIndexByteOffset < dataEnd) {
        throw new RangeError('Guest PCM ring readIndexByteOffset overlaps PCM sample data');
      }
      if (writeIndexByteOffset >= dataByteOffset && writeIndexByteOffset < dataEnd) {
        throw new RangeError('Guest PCM ring writeIndexByteOffset overlaps PCM sample data');
      }

      this._sab = sab;
      this._dataByteOffset = dataByteOffset;
      this._readIndexByteOffset = readIndexByteOffset;
      this._writeIndexByteOffset = writeIndexByteOffset;
      this._capacitySamples = capacitySamples;
      this._capacityFrames = capacitySamples >>> 1;
      this._mask = capacitySamples - 1;
      this._channels = channels;
      this._sampleRate = sampleRate;

      // Pre-allocated views: zero per-quantum allocations during steady-state reads.
      this._data = new Float32Array(sab, dataByteOffset, capacitySamples);
      this._readCtrl = new Int32Array(sab, readIndexByteOffset, 1);
      this._writeCtrl = new Int32Array(sab, writeIndexByteOffset, 1);
      this._lastStereoFrame = new Float32Array(GUEST_PCM_RING_CHANNELS);
      this._trimXfadeSamples = new Float32Array(
        GUEST_TRIM_CROSSFADE_FRAMES * GUEST_PCM_RING_CHANNELS
      );
      this._pendingTrimXfadeFrames = 0;
      this._hasActiveAudio = false;
      this._inUnderrun = false;
      this._fadeInPos = 0;
      this._fadeInTotal = 0;
      this._underrunFadeCount = 0;
      this._recoveryFadeCount = 0;
      this._fastCosineRamps = 0;
      this._destroyed = false;
      this._reusableResult = {
        framesRead: 0,
        underrun: false,
        underrunFrames: 0,
        overrun: false,
        overrunDroppedFrames: 0,
        clippedSamples: 0,
        softClippedSamples: 0,
        sanitizedSamples: 0,
        underrunFade: false,
        recoveryFade: false,
        peakLevel: 0.0,
      };
    }

    get destroyed() {
      return this._destroyed;
    }

    get underrunFadeCount() {
      return this._underrunFadeCount;
    }

    get recoveryFadeCount() {
      return this._recoveryFadeCount;
    }

    get fastCosineRamps() {
      return this._fastCosineRamps;
    }

    resetFadeState() {
      this._lastStereoFrame[0] = 0.0;
      this._lastStereoFrame[1] = 0.0;
      this._trimXfadeSamples.fill(0);
      this._pendingTrimXfadeFrames = 0;
      this._hasActiveAudio = false;
      this._inUnderrun = false;
      this._fadeInPos = 0;
      this._fadeInTotal = 0;
      this._underrunFadeCount = 0;
      this._recoveryFadeCount = 0;
      this._fastCosineRamps = 0;
    }

    /**
     * Idempotent teardown: zeroes local fade/crossfade scratch and releases
     * SharedArrayBuffer views without clobbering the C++ producer's cursors.
     */
    destroy() {
      if (this._destroyed) {
        return;
      }
      this.resetFadeState();
      this._sab = null;
      this._data = null;
      this._readCtrl = null;
      this._writeCtrl = null;
      this._destroyed = true;
    }

    get sab() {
      return this._sab;
    }

    get dataByteOffset() {
      return this._dataByteOffset;
    }

    get readIndexByteOffset() {
      return this._readIndexByteOffset;
    }

    get writeIndexByteOffset() {
      return this._writeIndexByteOffset;
    }

    get capacitySamples() {
      return this._capacitySamples;
    }

    get capacityFrames() {
      return this._capacityFrames;
    }

    get channels() {
      return this._channels;
    }

    get sampleRate() {
      return this._sampleRate;
    }

    readCursor() {
      if (this._destroyed || !this._readCtrl) return 0;
      return Atomics.load(this._readCtrl, 0) >>> 0;
    }

    writeCursor() {
      if (this._destroyed || !this._writeCtrl) return 0;
      return Atomics.load(this._writeCtrl, 0) >>> 0;
    }

    readableSamples() {
      if (this._destroyed || !this._readCtrl || !this._writeCtrl) return 0;
      const write = Atomics.load(this._writeCtrl, 0) >>> 0;
      const read = Atomics.load(this._readCtrl, 0) >>> 0;
      return (write - read) >>> 0;
    }

    availableFrames() {
      if (this._destroyed) return 0;
      const readable = this.readableSamples();
      if (readable >= 0x80000000) {
        return 0;
      }
      const clamped = readable > this._capacitySamples ? this._capacitySamples : readable;
      return clamped >>> 1;
    }

    /**
     * Lock-free, zero-allocation SPSC consumer-side backlog trim.
     * Advances `_readCtrl` to leave at most `targetFrames` queued in the guest
     * ring. When `crossfadeFrames > 0` and audio is active, captures the old
     * head frames into `_trimXfadeSamples` (sanitized and soft-clipped into
     * `[-1, 1]`) so the next `readInto()` splices across the jump with a
     * click-free half-cosine crossfade.
     *
     * @param {number} targetFrames
     * @param {number} [crossfadeFrames=GUEST_TRIM_CROSSFADE_FRAMES]
     * @returns {number} Number of stale frames trimmed.
     */
    trimToFrames(targetFrames, crossfadeFrames = GUEST_TRIM_CROSSFADE_FRAMES) {
      if (this._destroyed || !this._readCtrl || !this._writeCtrl || !this._data) {
        return 0;
      }
      const target = sanitizeNonNegInt(targetFrames, 0);
      let read = Atomics.load(this._readCtrl, 0) >>> 0;
      const write = Atomics.load(this._writeCtrl, 0) >>> 0;
      let readableSamples = (write - read) >>> 0;
      if (readableSamples >= 0x80000000) {
        Atomics.store(this._readCtrl, 0, write | 0);
        this._pendingTrimXfadeFrames = 0;
        return 0;
      }
      if (readableSamples > this._capacitySamples) {
        const excessSamples = readableSamples - this._capacitySamples;
        const overrunFrames = Math.ceil(excessSamples / GUEST_PCM_RING_CHANNELS);
        read = (read + overrunFrames * GUEST_PCM_RING_CHANNELS) >>> 0;
        readableSamples = (write - read) >>> 0;
      }
      const availFrames = readableSamples >>> 1;
      if (availFrames <= target) {
        return 0;
      }
      const skipFrames = availFrames - target;
      const requestedXfade = sanitizeNonNegInt(crossfadeFrames, 0);
      if (
        requestedXfade > 0 &&
        this._hasActiveAudio &&
        this._pendingTrimXfadeFrames === 0
      ) {
        const xf = Math.min(requestedXfade, GUEST_TRIM_CROSSFADE_FRAMES, availFrames);
        const xfSamples = xf * GUEST_PCM_RING_CHANNELS;
        const startSlot = read & this._mask;
        const tailRoom = this._capacitySamples - startSlot;
        const firstSamples = xfSamples <= tailRoom ? xfSamples : tailRoom;
        const secondSamples = xfSamples - firstSamples;
        const ringData = this._data;
        const dst = this._trimXfadeSamples;
        const xKnee = DEFAULT_SOFT_CLIP_KNEE;
        const negXKnee = -xKnee;
        const xHeadroom = 1.0 - xKnee;
        copyTrimXfadeSpan(ringData, startSlot, dst, 0, firstSamples, xKnee, negXKnee, xHeadroom);
        if (secondSamples > 0) {
          copyTrimXfadeSpan(ringData, 0, dst, firstSamples, secondSamples, xKnee, negXKnee, xHeadroom);
        }
        this._pendingTrimXfadeFrames = xf;
      } else if (requestedXfade === 0) {
        this._pendingTrimXfadeFrames = 0;
      }
      const nextRead = (read + skipFrames * GUEST_PCM_RING_CHANNELS) >>> 0;
      Atomics.store(this._readCtrl, 0, nextRead | 0);
      return skipFrames;
    }

    /**
     * Reads up to `requestedFrames` interleaved stereo float32 frames into `output`.
     * Performs zero TypedArray/heap allocations and updates the atomic read cursor.
     *
     * @param {Float32Array} output Pre-allocated destination buffer (>= requestedFrames * 2).
     * @param {number} requestedFrames Stereo frames to read.
     * @param {{ softClip?: boolean, limiterKnee?: number, fillSilence?: boolean }} [options]
     * @param {object} [outResult] Optional reusable result object to populate in place.
     */
    readInto(output, requestedFrames, options, outResult) {
      if (!(output instanceof Float32Array)) {
        throw new TypeError('GuestPcmRingReader.readInto target must be a Float32Array');
      }
      if (!isSharedArrayBuffer(output.buffer) && isDetachedArrayBuffer(output.buffer)) {
        throw new TypeError('GuestPcmRingReader.readInto target buffer is detached');
      }
      const reqFrames = sanitizeNonNegInt(requestedFrames, 0);
      if (output.length < reqFrames * GUEST_PCM_RING_CHANNELS) {
        throw new RangeError(
          `GuestPcmRingReader.readInto output length (${output.length}) < requested stereo samples (${reqFrames * GUEST_PCM_RING_CHANNELS})`
        );
      }

      const res = outResult || this._reusableResult;
      res.framesRead = 0;
      res.underrun = false;
      res.underrunFrames = 0;
      res.overrun = false;
      res.overrunDroppedFrames = 0;
      res.clippedSamples = 0;
      res.softClippedSamples = 0;
      res.sanitizedSamples = 0;
      res.underrunFade = false;
      res.recoveryFade = false;
      res.peakLevel = 0.0;

      if (reqFrames <= 0) {
        return res;
      }

      const opts = options && typeof options === 'object' ? options : null;
      const fillSilence = opts && opts.fillSilence !== undefined ? Boolean(opts.fillSilence) : true;
      if (this._destroyed || !this._data || !this._readCtrl || !this._writeCtrl) {
        if (fillSilence) {
          output.fill(0, 0, reqFrames * GUEST_PCM_RING_CHANNELS);
        }
        res.underrun = true;
        res.underrunFrames = reqFrames;
        return res;
      }
      const softClip = opts && opts.softClip !== undefined ? Boolean(opts.softClip) : false;
      const rawKnee = opts && opts.limiterKnee !== undefined ? opts.limiterKnee : DEFAULT_SOFT_CLIP_KNEE;
      const knee =
        typeof rawKnee === 'number' && Number.isFinite(rawKnee) && rawKnee >= 0 && rawKnee <= 1.0
          ? rawKnee
          : DEFAULT_SOFT_CLIP_KNEE;
      const negKnee = -knee;
      const headroom = 1.0 - knee;
      const declickFrames =
        opts && opts.declickFrames !== undefined
          ? sanitizeDeclickFrames(opts.declickFrames, 0)
          : 0;
      const useCosine =
        !opts || opts.fadeCurve === undefined || opts.fadeCurve === 'cosine';

      let read = Atomics.load(this._readCtrl, 0) >>> 0;
      const write = Atomics.load(this._writeCtrl, 0) >>> 0;
      let readableSamples = (write - read) >>> 0;
      let overrun = false;
      let overrunDroppedFrames = 0;

      if (readableSamples > this._capacitySamples) {
        overrun = true;
        if (readableSamples >= 0x80000000) {
          // Read cursor got ahead of write cursor (e.g. out-of-band reset anomaly): resync to write.
          read = write;
          readableSamples = 0;
        } else {
          const excessSamples = readableSamples - this._capacitySamples;
          overrunDroppedFrames = Math.ceil(excessSamples / GUEST_PCM_RING_CHANNELS);
          const skipSamples = overrunDroppedFrames * GUEST_PCM_RING_CHANNELS;
          read = (read + skipSamples) >>> 0;
          readableSamples = (write - read) >>> 0;
        }
      }

      const availFrames = readableSamples >>> 1;
      const framesToRead = reqFrames <= availFrames ? reqFrames : availFrames;
      const samplesToRead = framesToRead * GUEST_PCM_RING_CHANNELS;

      let clippedSamples = 0;
      let softClippedSamples = 0;
      let sanitizedSamples = 0;
      let peakLevel = 0.0;

      if (samplesToRead > 0) {
        const startSlot = read & this._mask;
        const tailRoom = this._capacitySamples - startSlot;
        const firstSamples = samplesToRead <= tailRoom ? samplesToRead : tailRoom;
        const secondSamples = samplesToRead - firstSamples;
        const ringData = this._data;

        if (softClip) {
          for (let i = 0; i < firstSamples; i++) {
            let v = ringData[startSlot + i];
            if (v - v !== 0) {
              v = 0.0;
              sanitizedSamples += 1;
            } else if (v > knee) {
              clippedSamples += 1;
              softClippedSamples += 1;
              if (headroom <= 0.0) {
                v = 1.0;
              } else {
                const compressed = knee + headroom * Math.tanh((v - knee) / headroom);
                v = compressed > 1.0 ? 1.0 : compressed;
              }
            } else if (v < negKnee) {
              clippedSamples += 1;
              softClippedSamples += 1;
              if (headroom <= 0.0) {
                v = -1.0;
              } else {
                const compressed = knee + headroom * Math.tanh((-v - knee) / headroom);
                v = compressed > 1.0 ? -1.0 : -compressed;
              }
            }
            const absV = v < 0 ? -v : v;
            if (absV > peakLevel) {
              peakLevel = absV;
            }
            output[i] = v;
          }

          for (let i = 0; i < secondSamples; i++) {
            let v = ringData[i];
            if (v - v !== 0) {
              v = 0.0;
              sanitizedSamples += 1;
            } else if (v > knee) {
              clippedSamples += 1;
              softClippedSamples += 1;
              if (headroom <= 0.0) {
                v = 1.0;
              } else {
                const compressed = knee + headroom * Math.tanh((v - knee) / headroom);
                v = compressed > 1.0 ? 1.0 : compressed;
              }
            } else if (v < negKnee) {
              clippedSamples += 1;
              softClippedSamples += 1;
              if (headroom <= 0.0) {
                v = -1.0;
              } else {
                const compressed = knee + headroom * Math.tanh((-v - knee) / headroom);
                v = compressed > 1.0 ? -1.0 : -compressed;
              }
            }
            const absV = v < 0 ? -v : v;
            if (absV > peakLevel) {
              peakLevel = absV;
            }
            output[firstSamples + i] = v;
          }
        } else {
          for (let i = 0; i < firstSamples; i++) {
            let v = ringData[startSlot + i];
            if (v - v !== 0) {
              v = 0.0;
              sanitizedSamples += 1;
            } else if (v > 1.0) {
              v = 1.0;
              clippedSamples += 1;
            } else if (v < -1.0) {
              v = -1.0;
              clippedSamples += 1;
            }
            const absV = v < 0 ? -v : v;
            if (absV > peakLevel) {
              peakLevel = absV;
            }
            output[i] = v;
          }

          for (let i = 0; i < secondSamples; i++) {
            let v = ringData[i];
            if (v - v !== 0) {
              v = 0.0;
              sanitizedSamples += 1;
            } else if (v > 1.0) {
              v = 1.0;
              clippedSamples += 1;
            } else if (v < -1.0) {
              v = -1.0;
              clippedSamples += 1;
            }
            const absV = v < 0 ? -v : v;
            if (absV > peakLevel) {
              peakLevel = absV;
            }
            output[firstSamples + i] = v;
          }
        }

        read = (read + samplesToRead) >>> 0;
      }

      if (samplesToRead > 0 || overrun) {
        Atomics.store(this._readCtrl, 0, read | 0);
      }

      const kernels = resolveLiveDsp();

      // Click-free half-cosine crossfade across a consumer-side backlog trim boundary.
      if (framesToRead > 0 && this._pendingTrimXfadeFrames > 0) {
        const xfFrames =
          this._pendingTrimXfadeFrames < framesToRead
            ? this._pendingTrimXfadeFrames
            : framesToRead;
        if (kernels && typeof kernels.applyHalfCosineStereoCrossfade === 'function') {
          peakLevel = kernels.applyHalfCosineStereoCrossfade(
            output,
            this._trimXfadeSamples,
            xfFrames,
            peakLevel
          );
          this._fastCosineRamps += 1;
        } else {
          const oldBuf = this._trimXfadeSamples;
          const denom = xfFrames + 1;
          for (let f = 0; f < xfFrames; f++) {
            const wNew = (f + 1) / denom;
            const wOld = 1.0 - wNew;
            const base = f << 1;
            const l = oldBuf[base] * wOld + output[base] * wNew;
            const r = oldBuf[base + 1] * wOld + output[base + 1] * wNew;
            output[base] = l;
            output[base + 1] = r;
            const aL = l < 0 ? -l : l;
            const aR = r < 0 ? -r : r;
            if (aL > peakLevel) peakLevel = aL;
            if (aR > peakLevel) peakLevel = aR;
          }
        }
        this._pendingTrimXfadeFrames = 0;
      }

      // W272/W299 click-free half-cosine (or linear) recovery fade-in when audio resumes after underrun.
      if (framesToRead > 0 && declickFrames > 0 && fillSilence) {
        if (this._inUnderrun) {
          this._inUnderrun = false;
          this._fadeInPos = 0;
          this._fadeInTotal = declickFrames;
          this._recoveryFadeCount += 1;
          res.recoveryFade = true;
        }
        if (this._fadeInTotal > 0 && this._fadeInPos < this._fadeInTotal) {
          const remaining = this._fadeInTotal - this._fadeInPos;
          const rampCount = framesToRead < remaining ? framesToRead : remaining;
          const total = this._fadeInTotal;
          const startPos = this._fadeInPos;
          if (kernels) {
            if (useCosine) {
              kernels.applyHalfCosineFadeIn(output, GUEST_PCM_RING_CHANNELS, rampCount, startPos, total);
              this._fastCosineRamps += 1;
            } else {
              kernels.applyLinearFadeIn(output, GUEST_PCM_RING_CHANNELS, rampCount, startPos, total);
            }
          } else {
            for (let i = 0; i < rampCount; i++) {
              const g = (startPos + i) / total;
              const base = i << 1;
              output[base] *= g;
              output[base + 1] *= g;
            }
          }
          this._fadeInPos += rampCount;
          if (this._fadeInPos >= this._fadeInTotal) {
            this._fadeInPos = 0;
            this._fadeInTotal = 0;
          }
        }
      }

      if (framesToRead < reqFrames) {
        const missingFrames = reqFrames - framesToRead;
        if (declickFrames > 0 && fillSilence) {
          this._fadeInPos = 0;
          this._fadeInTotal = 0;
          if (framesToRead > 0 || this._hasActiveAudio) {
            if (
              framesToRead > 0 &&
              missingFrames < declickFrames &&
              framesToRead > missingFrames
            ) {
              const fadeFrames = declickFrames < framesToRead ? declickFrames : framesToRead;
              const fadeStart = framesToRead - fadeFrames;
              if (kernels) {
                if (useCosine) {
                  kernels.applyHalfCosineFadeOutInPlace(
                    output,
                    GUEST_PCM_RING_CHANNELS,
                    fadeStart,
                    fadeFrames
                  );
                  this._fastCosineRamps += 1;
                } else {
                  kernels.applyLinearFadeOutInPlace(
                    output,
                    GUEST_PCM_RING_CHANNELS,
                    fadeStart,
                    fadeFrames
                  );
                }
              } else {
                for (let i = 0; i < fadeFrames; i++) {
                  const g = (fadeFrames - 1 - i) / fadeFrames;
                  const base = (fadeStart + i) << 1;
                  output[base] *= g;
                  output[base + 1] *= g;
                }
              }
              output.fill(0, samplesToRead, reqFrames * GUEST_PCM_RING_CHANNELS);
            } else {
              if (framesToRead > 0) {
                const lastBase = (framesToRead - 1) * GUEST_PCM_RING_CHANNELS;
                this._lastStereoFrame[0] = output[lastBase];
                this._lastStereoFrame[1] = output[lastBase + 1];
              }
              const fadeFrames = declickFrames < missingFrames ? declickFrames : missingFrames;
              if (kernels) {
                if (useCosine) {
                  kernels.applyHalfCosineTailFadeOut(
                    output,
                    GUEST_PCM_RING_CHANNELS,
                    framesToRead,
                    fadeFrames,
                    this._lastStereoFrame,
                    false
                  );
                  this._fastCosineRamps += 1;
                } else {
                  kernels.applyLinearTailFadeOut(
                    output,
                    GUEST_PCM_RING_CHANNELS,
                    framesToRead,
                    fadeFrames,
                    this._lastStereoFrame,
                    false
                  );
                }
              } else {
                const l0 = this._lastStereoFrame[0];
                const r0 = this._lastStereoFrame[1];
                for (let i = 0; i < fadeFrames; i++) {
                  const g = (fadeFrames - 1 - i) / fadeFrames;
                  const base = (framesToRead + i) << 1;
                  output[base] = l0 * g;
                  output[base + 1] = r0 * g;
                }
              }
              if (framesToRead + fadeFrames < reqFrames) {
                output.fill(
                  0,
                  (framesToRead + fadeFrames) * GUEST_PCM_RING_CHANNELS,
                  reqFrames * GUEST_PCM_RING_CHANNELS
                );
              }
            }
            this._underrunFadeCount += 1;
            res.underrunFade = true;
            this._hasActiveAudio = false;
            this._lastStereoFrame[0] = 0.0;
            this._lastStereoFrame[1] = 0.0;
          } else {
            output.fill(0, samplesToRead, reqFrames * GUEST_PCM_RING_CHANNELS);
          }
          this._inUnderrun = true;
        } else if (fillSilence) {
          output.fill(0, samplesToRead, reqFrames * GUEST_PCM_RING_CHANNELS);
        }
        res.underrun = true;
        res.underrunFrames = missingFrames;
      } else if (framesToRead > 0) {
        const lastBase = (framesToRead - 1) * GUEST_PCM_RING_CHANNELS;
        const lastL = output[lastBase];
        const lastR = output[lastBase + 1];
        this._lastStereoFrame[0] = lastL - lastL === 0 ? lastL : 0.0;
        this._lastStereoFrame[1] = lastR - lastR === 0 ? lastR : 0.0;
        this._hasActiveAudio = true;
      }

      res.framesRead = framesToRead;
      res.overrun = overrun;
      res.overrunDroppedFrames = overrunDroppedFrames;
      res.clippedSamples = clippedSamples;
      res.softClippedSamples = softClippedSamples;
      res.sanitizedSamples = sanitizedSamples;
      res.peakLevel = peakLevel;
      return res;
    }
  }

  // ---------------------------------------------------------------------------
  // Lock-Free SPSC SharedArrayBuffer Audio Ring Buffer
  // ---------------------------------------------------------------------------

  /**
   * Lock-free Single-Producer / Single-Consumer (SPSC) PCM audio ring buffer
   * backed by a SharedArrayBuffer.
   *
   * Uses double-modulo cursors in [0, 2 * capacityFrames) so 100% of
   * capacityFrames are usable without a wasted sentinel slot and for any
   * positive capacityFrames (power-of-two or arbitrary).
   */
  class AudioRingBuffer {
    static HEADER_INT32_COUNT = RING_HEADER_INT32_COUNT;
    static HEADER_BYTES = RING_HEADER_BYTES;

    static byteLength(capacityFrames, channels = DEFAULT_CHANNELS) {
      if (!Number.isInteger(capacityFrames) || capacityFrames <= 0) {
        throw new RangeError(`capacityFrames must be a positive integer, got ${capacityFrames}`);
      }
      if (!Number.isInteger(channels) || channels <= 0) {
        throw new RangeError(`channels must be a positive integer, got ${channels}`);
      }
      return (
        RING_HEADER_BYTES +
        capacityFrames * channels * Float32Array.BYTES_PER_ELEMENT
      );
    }

    static create(
      capacityFrames = DEFAULT_CAPACITY_FRAMES,
      channels = DEFAULT_CHANNELS,
      options = {}
    ) {
      const byteLen = AudioRingBuffer.byteLength(capacityFrames, channels);
      const sab = new SharedArrayBuffer(byteLen);
      const opts = options && typeof options === 'object' ? options : {};
      return new AudioRingBuffer(sab, {
        ...opts,
        capacityFrames,
        channels,
        initialize: true,
      });
    }

    constructor(sab, options = {}) {
      if (typeof SharedArrayBuffer === 'undefined' || !(sab instanceof SharedArrayBuffer)) {
        throw new TypeError('AudioRingBuffer requires a SharedArrayBuffer');
      }
      if (sab.byteLength < RING_HEADER_BYTES) {
        throw new RangeError(
          `SharedArrayBuffer too small (${sab.byteLength} bytes; need > ${RING_HEADER_BYTES})`
        );
      }

      this._sab = sab;
      this._ctrl = new Int32Array(sab, 0, RING_HEADER_INT32_COUNT);

      const existingCap = Atomics.load(this._ctrl, HDR_CAPACITY_FRAMES);
      const existingCh = Atomics.load(this._ctrl, HDR_CHANNELS);
      const shouldInit = Boolean(options.initialize) || existingCap === 0;

      if (shouldInit) {
        const channels = options.channels !== undefined ? options.channels : DEFAULT_CHANNELS;
        if (!Number.isInteger(channels) || channels <= 0) {
          throw new RangeError(`channels must be a positive integer, got ${channels}`);
        }
        const maxFrames = Math.floor(
          (sab.byteLength - RING_HEADER_BYTES) /
            (channels * Float32Array.BYTES_PER_ELEMENT)
        );
        const capacityFrames =
          options.capacityFrames !== undefined ? options.capacityFrames : maxFrames;
        if (
          !Number.isInteger(capacityFrames) ||
          capacityFrames <= 0 ||
          capacityFrames > maxFrames
        ) {
          throw new RangeError(
            `capacityFrames (${capacityFrames}) exceeds SharedArrayBuffer capacity (${maxFrames})`
          );
        }

        initAudioRingHeader(this._ctrl, capacityFrames, channels);

        this._capacityFrames = capacityFrames;
        this._channels = channels;
      } else {
        const channels = existingCh > 0 ? existingCh : (options.channels || DEFAULT_CHANNELS);
        const requiredBytes = AudioRingBuffer.byteLength(existingCap, channels);
        if (sab.byteLength < requiredBytes) {
          throw new RangeError(
            `SharedArrayBuffer (${sab.byteLength} bytes) is smaller than header requires (${requiredBytes} bytes)`
          );
        }
        this._capacityFrames = existingCap;
        this._channels = channels;
      }

      this._modulus = this._capacityFrames * 2;
      this._samples = new Float32Array(
        sab,
        RING_HEADER_BYTES,
        this._capacityFrames * this._channels
      );

      this._volume = clampVolume(options.volume !== undefined ? options.volume : 1.0);
      this._muted = Boolean(options.muted);
      this._declickFrames = sanitizeDeclickFrames(options.declickFrames, 0);
      this._fadeCurve = sanitizeFadeCurve(
        options.fadeCurve,
        options.cosineRamp === true ? 'cosine' : DEFAULT_FADE_CURVE
      );
      this._overflowPolicy = normalizeOverflowPolicy(
        options.overflowPolicy,
        DEFAULT_OVERFLOW_POLICY
      );
      this._maxFillRatio = sanitizeFillRatio(options.maxFillRatio, DEFAULT_MAX_FILL_RATIO);
      this._underrunRecoveryFrames = sanitizeNonNegInt(
        options.underrunRecoveryFrames,
        DEFAULT_UNDERRUN_RECOVERY_FRAMES
      );
      this._lastOutputFrame = new Float32Array(this._channels);
      this._hasActiveAudio = false;
      this._inUnderrun = false;
      this._fadeInPos = 0;
      this._fadeInTotal = 0;
      this._fadeOutCount = 0;
      this._fadeInCount = 0;
      this._underrunRecoveries = 0;
      this._consecutiveUnderruns = 0;
      this._maxConsecutiveUnderruns = 0;
      this._peakFillFrames = 0;
      this._minFillFrames = Infinity;
      this._fillFramesSum = 0;
      this._fillSamples = 0;
      this._lastObservedFill = null;
      this._packetsReceived = 0;
      this._framesDecoded = 0;
      this._droppedPackets = 0;
      this._lastPushDroppedFrames = 0;
      this._lastPushOverflowed = false;
      this._fastCosineRamps = 0;
      this._sanitizedNonFiniteSamples = 0;
      this._destroyed = false;
      this._pushScratch = null;
      this._pushExtractResult = null;
      this._pushExtractOpts = null;
      this._pullScratch = null;
      this._pullScratchAllocations = 0;
      this._pullScratchReuses = 0;
    }

    get destroyed() {
      return this._destroyed;
    }

    get sanitizedNonFiniteSamples() {
      return this._sanitizedNonFiniteSamples;
    }

    get sab() {
      return this._sab;
    }

    get capacityFrames() {
      return this._capacityFrames;
    }

    get channels() {
      return this._channels;
    }

    get volume() {
      return this._volume;
    }

    get muted() {
      return this._muted;
    }

    get declickFrames() {
      return this._declickFrames;
    }

    get fadeCurve() {
      return this._fadeCurve;
    }

    get overflowPolicy() {
      return this._overflowPolicy;
    }

    get maxFillRatio() {
      return this._maxFillRatio;
    }

    get underrunRecoveryFrames() {
      return this._underrunRecoveryFrames;
    }

    get underruns() {
      if (this._destroyed || !this._ctrl) return 0;
      return Atomics.load(this._ctrl, HDR_UNDERRUNS) >>> 0;
    }

    get underrunCount() {
      return this.underruns;
    }

    get underrunFrames() {
      if (this._destroyed || !this._ctrl) return 0;
      return Atomics.load(this._ctrl, HDR_UNDERRUN_FRAMES) >>> 0;
    }

    get underrunRecoveries() {
      return this._underrunRecoveries;
    }

    get consecutiveUnderruns() {
      return this._consecutiveUnderruns;
    }

    get maxConsecutiveUnderruns() {
      return this._maxConsecutiveUnderruns;
    }

    get fadeOutCount() {
      return this._fadeOutCount;
    }

    get fadeInCount() {
      return this._fadeInCount;
    }

    get fastCosineRamps() {
      return this._fastCosineRamps;
    }

    get peakFillFrames() {
      return this._fillSamples > 0 ? this._peakFillFrames : 0;
    }

    get minFillFrames() {
      return this._fillSamples > 0 ? this._minFillFrames : 0;
    }

    get avgFillRatio() {
      if (this._fillSamples <= 0 || this._capacityFrames <= 0) {
        return 0.0;
      }
      const ratio = this._fillFramesSum / this._fillSamples / this._capacityFrames;
      if (ratio < 0) return 0.0;
      if (ratio > 1) return 1.0;
      return ratio;
    }

    get bufferFillPct() {
      if (this._capacityFrames <= 0) {
        return 0.0;
      }
      const pct = (this.availableFrames() / this._capacityFrames) * 100;
      if (pct < 0) return 0.0;
      if (pct > 100) return 100.0;
      return pct;
    }

    get overflows() {
      if (this._destroyed || !this._ctrl) return 0;
      return Atomics.load(this._ctrl, HDR_OVERFLOWS) >>> 0;
    }

    get overruns() {
      return this.overflows;
    }

    get droppedFrames() {
      if (this._destroyed || !this._ctrl) return 0;
      return Atomics.load(this._ctrl, HDR_DROPPED_FRAMES) >>> 0;
    }

    get packetsReceived() {
      return this._packetsReceived;
    }

    get framesDecoded() {
      return this._framesDecoded;
    }

    get droppedPackets() {
      return this._droppedPackets;
    }

    setVolume(volume) {
      this._volume = clampVolume(volume);
      return this._volume;
    }

    setMuted(muted) {
      this._muted = Boolean(muted);
      return this._muted;
    }

    setDeclickFrames(frames) {
      this._declickFrames = sanitizeDeclickFrames(frames, this._declickFrames);
      return this._declickFrames;
    }

    setFadeCurve(curve) {
      this._fadeCurve = sanitizeFadeCurve(curve, this._fadeCurve);
      return this._fadeCurve;
    }

    setOverflowPolicy(policy) {
      this._overflowPolicy = normalizeOverflowPolicy(policy, this._overflowPolicy);
      return this._overflowPolicy;
    }

    setMaxFillRatio(ratio) {
      this._maxFillRatio = sanitizeFillRatio(ratio, this._maxFillRatio);
      return this._maxFillRatio;
    }

    setUnderrunRecoveryFrames(frames) {
      this._underrunRecoveryFrames = sanitizeNonNegInt(frames, this._underrunRecoveryFrames);
      return this._underrunRecoveryFrames;
    }

    _normalizeCursor(cursor) {
      return normalizeDoubleModuloCursor(cursor, this._modulus);
    }

    _effectiveMaxFillFrames(override) {
      const cap = this._capacityFrames;
      if (typeof override === 'number' && Number.isFinite(override) && override > 0) {
        const n = Math.floor(override);
        return n < cap ? n : cap;
      }
      if (this._maxFillRatio >= 1.0) {
        return cap;
      }
      const scaled = Math.floor(cap * this._maxFillRatio);
      return scaled < 1 ? 1 : scaled > cap ? cap : scaled;
    }

    _recordFillSample(fillFrames) {
      const clamped =
        fillFrames < 0
          ? 0
          : fillFrames > this._capacityFrames
            ? this._capacityFrames
            : fillFrames;
      if (this._fillSamples === 0) {
        this._peakFillFrames = clamped;
        this._minFillFrames = clamped;
      } else {
        if (clamped > this._peakFillFrames) this._peakFillFrames = clamped;
        if (clamped < this._minFillFrames) this._minFillFrames = clamped;
      }
      this._fillFramesSum += clamped;
      this._fillSamples += 1;
      this._lastObservedFill = clamped;
    }

    _recordFillTransition(beforeFill, afterFill) {
      if (beforeFill !== afterFill && this._lastObservedFill !== beforeFill) {
        this._recordFillSample(beforeFill);
      }
      this._recordFillSample(afterFill);
    }

    effectiveGain() {
      return this._muted ? 0.0 : this._volume;
    }

    availableFrames() {
      if (this._destroyed || !this._ctrl) {
        return 0;
      }
      return computeRingUsedFrames(
        Atomics.load(this._ctrl, HDR_WRITE_CURSOR),
        Atomics.load(this._ctrl, HDR_READ_CURSOR),
        this._capacityFrames,
        this._modulus
      );
    }

    freeFrames() {
      if (this._destroyed || !this._ctrl) {
        return 0;
      }
      return this._capacityFrames - this.availableFrames();
    }

    /**
     * Pushes interleaved PCM float samples into the ring buffer.
     * Applies bounded overflow drop guards (`drop-tail`, `drop-newest`, or
     * `drop-oldest`) respecting `maxFillFrames` / `maxFillRatio`, performs zero
     * per-packet TypedArray allocation on steady-state Float32Array inputs, and
     * updates atomic overflow counters on drop.
     *
     * @param {Float32Array|ArrayBuffer|SharedArrayBuffer|number[]} samples Interleaved PCM samples.
     * @param {number|{ frameCount?: number, overflowPolicy?: string, maxFillFrames?: number }} [optionsOrFrameCount]
     * @returns {number} Number of complete frames written.
     */
    pushSamples(samples, optionsOrFrameCount) {
      if (this._destroyed || !this._ctrl || !this._samples) {
        this._lastPushDroppedFrames = 0;
        this._lastPushOverflowed = false;
        return 0;
      }
      let pcm;
      if (samples instanceof Float32Array && !isSharedArrayBuffer(samples.buffer)) {
        if (isDetachedArrayBuffer(samples.buffer)) {
          throw new TypeError('PCM TypedArray backing ArrayBuffer is detached');
        }
        pcm = samples;
      } else {
        const kernels = resolveLiveDsp();
        if (!kernels) {
          throw new Error('PlayGta6AudioDspKernels is unavailable for non-Float32Array PCM extraction');
        }
        if (!this._pushScratch) {
          this._pushScratch = new kernels.PcmScratchPool({ maxSamples: 16 * 1024 * 1024 });
          this._pushExtractResult = {
            ok: false,
            pcm: null,
            copiedFromSab: false,
            sanitizedSamples: 0,
            error: '',
          };
          this._pushExtractOpts = {
            maxPcmBytes: 64 * 1024 * 1024,
            scratch: this._pushScratch,
            outResult: this._pushExtractResult,
          };
        }
        const extracted = kernels.extractSafePcmSamples(samples, this._pushExtractOpts);
        if (!extracted.ok) {
          const errMsg = extracted.error;
          this._pushExtractResult.pcm = null;
          throw new TypeError(errMsg);
        }
        pcm = extracted.pcm;
        this._pushExtractResult.pcm = null;
      }

      const channels = this._channels;
      const maxAvailFrames = Math.floor(pcm.length / channels);
      let frameCountOpt;
      let policyOpt = this._overflowPolicy;
      let maxFillOpt;
      let preSanitized = false;

      if (typeof optionsOrFrameCount === 'number') {
        frameCountOpt = optionsOrFrameCount;
      } else if (optionsOrFrameCount && typeof optionsOrFrameCount === 'object') {
        if (optionsOrFrameCount.frameCount !== undefined) {
          frameCountOpt = optionsOrFrameCount.frameCount;
        }
        if (optionsOrFrameCount.overflowPolicy !== undefined) {
          policyOpt = normalizeOverflowPolicy(
            optionsOrFrameCount.overflowPolicy,
            this._overflowPolicy
          );
        }
        if (optionsOrFrameCount.maxFillFrames !== undefined) {
          maxFillOpt = optionsOrFrameCount.maxFillFrames;
        }
        if (optionsOrFrameCount.preSanitized === true) {
          preSanitized = true;
        }
      }

      const inputFrames =
        frameCountOpt !== undefined
          ? Math.min(sanitizeNonNegInt(frameCountOpt, 0), maxAvailFrames)
          : maxAvailFrames;

      this._lastPushDroppedFrames = 0;
      this._lastPushOverflowed = false;
      this._packetsReceived += 1;
      this._framesDecoded += inputFrames;

      if (inputFrames <= 0) {
        return 0;
      }

      const cap = this._capacityFrames;
      const maxFillFrames = this._effectiveMaxFillFrames(maxFillOpt);
      const write = this._normalizeCursor(Atomics.load(this._ctrl, HDR_WRITE_CURSOR));
      const rawReadInit = Atomics.load(this._ctrl, HDR_READ_CURSOR);
      let read = this._normalizeCursor(rawReadInit);
      let used = write - read;
      if (used < 0) {
        used += this._modulus;
      }
      if (used > cap) {
        used = cap;
      }

      const effectiveFree = maxFillFrames > used ? maxFillFrames - used : 0;
      let framesToWrite = 0;
      let srcFrameOffset = 0;
      let droppedFrames = 0;
      let overflowed = false;

      if (inputFrames <= effectiveFree) {
        framesToWrite = inputFrames;
      } else if (policyOpt === OVERFLOW_POLICIES.DROP_NEWEST) {
        framesToWrite = 0;
        droppedFrames = inputFrames;
        overflowed = true;
      } else if (policyOpt === OVERFLOW_POLICIES.DROP_OLDEST) {
        overflowed = true;
        let toEvict = 0;
        let trimmedInput = 0;
        if (inputFrames >= maxFillFrames) {
          toEvict = used;
          trimmedInput = inputFrames - maxFillFrames;
          srcFrameOffset = trimmedInput;
          framesToWrite = maxFillFrames;
        } else {
          toEvict = used + inputFrames - maxFillFrames;
          if (toEvict > used) {
            toEvict = used;
          }
          framesToWrite = inputFrames;
        }
        if (toEvict > 0) {
          // Converging CAS eviction so a concurrent SPSC consumer advancing
          // HDR_READ_CURSOR is never rolled backwards.
          let expectedRaw = rawReadInit;
          let actualEvicted = 0;
          for (let attempt = 0; attempt < 16; attempt++) {
            const normRead = this._normalizeCursor(expectedRaw);
            let curUsed = write - normRead;
            if (curUsed < 0) curUsed += this._modulus;
            if (curUsed > cap) curUsed = cap;
            const need = inputFrames >= maxFillFrames
              ? curUsed
              : Math.max(0, curUsed + inputFrames - maxFillFrames);
            const evictNow = need > curUsed ? curUsed : need;
            if (evictNow <= 0) {
              read = normRead;
              used = curUsed;
              actualEvicted = 0;
              break;
            }
            let nextRead = normRead + evictNow;
            if (nextRead >= this._modulus) {
              nextRead -= this._modulus;
            }
            const observed = Atomics.compareExchange(
              this._ctrl,
              HDR_READ_CURSOR,
              expectedRaw,
              nextRead
            );
            if (observed === expectedRaw) {
              read = nextRead;
              used = curUsed - evictNow;
              actualEvicted = evictNow;
              break;
            }
            expectedRaw = observed;
            read = this._normalizeCursor(observed);
            used = write - read;
            if (used < 0) used += this._modulus;
            if (used > cap) used = cap;
          }
          toEvict = actualEvicted;
          const availNow = maxFillFrames > used ? maxFillFrames - used : 0;
          if (framesToWrite > availNow) {
            const extraTrim = framesToWrite - availNow;
            srcFrameOffset += extraTrim;
            trimmedInput += extraTrim;
            framesToWrite = availNow;
          }
        }
        droppedFrames = toEvict + trimmedInput;
      } else {
        // Default: 'drop-tail' — write as many frames as fit without clobbering unread audio.
        framesToWrite = effectiveFree;
        droppedFrames = inputFrames - framesToWrite;
        overflowed = droppedFrames > 0;
      }

      if (framesToWrite > 0) {
        const writeSlot = write >= cap ? write - cap : write;
        const firstFrames = Math.min(framesToWrite, cap - writeSlot);
        const secondFrames = framesToWrite - firstFrames;
        const firstSampleCount = firstFrames * channels;
        const secondSampleCount = secondFrames * channels;
        const srcBase = srcFrameOffset * channels;
        const dstBase = writeSlot * channels;
        const ringSamples = this._samples;
        let sanitizedWrite = 0;

        if (preSanitized) {
          if (secondSampleCount === 0 && srcBase === 0 && firstSampleCount === pcm.length) {
            ringSamples.set(pcm, dstBase);
          } else {
            for (let i = 0; i < firstSampleCount; i++) {
              ringSamples[dstBase + i] = pcm[srcBase + i];
            }
            if (secondSampleCount > 0) {
              const srcSecondBase = srcBase + firstSampleCount;
              for (let i = 0; i < secondSampleCount; i++) {
                ringSamples[i] = pcm[srcSecondBase + i];
              }
            }
          }
        } else {
          for (let i = 0; i < firstSampleCount; i++) {
            const v = pcm[srcBase + i];
            if (v - v === 0) {
              ringSamples[dstBase + i] = v;
            } else {
              ringSamples[dstBase + i] = 0.0;
              sanitizedWrite += 1;
            }
          }

          if (secondSampleCount > 0) {
            const srcSecondBase = srcBase + firstSampleCount;
            for (let i = 0; i < secondSampleCount; i++) {
              const v = pcm[srcSecondBase + i];
              if (v - v === 0) {
                ringSamples[i] = v;
              } else {
                ringSamples[i] = 0.0;
                sanitizedWrite += 1;
              }
            }
          }
        }

        if (sanitizedWrite > 0) {
          this._sanitizedNonFiniteSamples += sanitizedWrite;
        }

        let nextWrite = write + framesToWrite;
        if (nextWrite >= this._modulus) {
          nextWrite -= this._modulus;
        }
        Atomics.store(this._ctrl, HDR_WRITE_CURSOR, nextWrite);
      }

      this._recordFillSample(used + framesToWrite);

      if (overflowed || droppedFrames > 0) {
        Atomics.add(this._ctrl, HDR_OVERFLOWS, 1);
        Atomics.add(this._ctrl, HDR_DROPPED_FRAMES, droppedFrames);
        this._droppedPackets += 1;
        this._lastPushDroppedFrames = droppedFrames;
        this._lastPushOverflowed = true;
      }

      return framesToWrite;
    }

    /**
     * Pulls interleaved PCM float samples out of the ring buffer into `output`.
     * Applies master volume / mute gain. On underrun, applies a smooth linear
     * or half-cosine de-click fade-out when `declickFrames > 0` (or zero-fills
     * when disabled) and increments atomic underrun counters. On recovery after
     * underrun, optionally waits for `underrunRecoveryFrames` to accumulate before
     * resuming with a matching fade-in. Steady-state pulls with no underrun remain
     * bit-exact unchanged with zero TypedArray allocations.
     *
     * @param {Float32Array} output Destination buffer (length = frames * channels).
     * @param {number} [gainOverride] Optional explicit gain override in [0, 1].
     * @param {number} [frameCount]
     * @returns {number} Number of real frames pulled before any underrun fill.
     */
    pullSamples(output, gainOverride, frameCount) {
      if (!(output instanceof Float32Array)) {
        throw new TypeError('pullSamples target must be a Float32Array');
      }
      if (!isSharedArrayBuffer(output.buffer) && isDetachedArrayBuffer(output.buffer)) {
        throw new TypeError('pullSamples target buffer is detached');
      }

      const channels = this._channels;
      const maxOutputFrames = Math.floor(output.length / channels);
      const requestedFrames =
        frameCount !== undefined
          ? Math.min(sanitizeNonNegInt(frameCount, 0), maxOutputFrames)
          : maxOutputFrames;
      if (requestedFrames <= 0) {
        return 0;
      }

      if (this._destroyed || !this._ctrl || !this._samples) {
        output.fill(0, 0, requestedFrames * channels);
        return 0;
      }

      const cap = this._capacityFrames;
      const rawRead = Atomics.load(this._ctrl, HDR_READ_CURSOR);
      const read = this._normalizeCursor(rawRead);
      const write = this._normalizeCursor(Atomics.load(this._ctrl, HDR_WRITE_CURSOR));
      let used = write - read;
      if (used < 0) {
        used += this._modulus;
      }
      if (used > cap) {
        used = cap;
      }

      // Optional underrun re-priming watermark: hold silence until enough frames
      // have accumulated to resume cleanly without immediate re-underrun buzz.
      if (this._inUnderrun && this._underrunRecoveryFrames > 0) {
        const recoveryTarget =
          this._underrunRecoveryFrames < cap ? this._underrunRecoveryFrames : cap;
        if (used < recoveryTarget) {
          output.fill(0, 0, requestedFrames * channels);
          this._recordFillTransition(used, used);
          this._consecutiveUnderruns += 1;
          if (this._consecutiveUnderruns > this._maxConsecutiveUnderruns) {
            this._maxConsecutiveUnderruns = this._consecutiveUnderruns;
          }
          Atomics.add(this._ctrl, HDR_UNDERRUNS, 1);
          Atomics.add(this._ctrl, HDR_UNDERRUN_FRAMES, requestedFrames);
          return 0;
        }
      }

      const framesToRead = requestedFrames <= used ? requestedFrames : used;
      const gain =
        gainOverride !== undefined ? clampVolume(gainOverride) : this.effectiveGain();

      if (framesToRead > 0) {
        const readSlot = read >= cap ? read - cap : read;
        const firstFrames = Math.min(framesToRead, cap - readSlot);
        const secondFrames = framesToRead - firstFrames;
        const firstSamples = firstFrames * channels;
        const secondSamples = secondFrames * channels;
        const ringSamples = this._samples;
        const srcBase = readSlot * channels;
        let sanitizedRead = 0;

        if (gain === 0.0) {
          output.fill(0, 0, framesToRead * channels);
        } else if (gain === 1.0) {
          for (let i = 0; i < firstSamples; i++) {
            const s = ringSamples[srcBase + i];
            if (s - s === 0) {
              output[i] = s;
            } else {
              output[i] = 0.0;
              sanitizedRead += 1;
            }
          }
          for (let i = 0; i < secondSamples; i++) {
            const s = ringSamples[i];
            if (s - s === 0) {
              output[firstSamples + i] = s;
            } else {
              output[firstSamples + i] = 0.0;
              sanitizedRead += 1;
            }
          }
        } else {
          for (let i = 0; i < firstSamples; i++) {
            const s = ringSamples[srcBase + i];
            if (s - s === 0) {
              const scaled = s * gain;
              output[i] = scaled - scaled === 0 ? scaled : 0.0;
            } else {
              output[i] = 0.0;
              sanitizedRead += 1;
            }
          }
          for (let i = 0; i < secondSamples; i++) {
            const s = ringSamples[i];
            if (s - s === 0) {
              const scaled = s * gain;
              output[firstSamples + i] = scaled - scaled === 0 ? scaled : 0.0;
            } else {
              output[firstSamples + i] = 0.0;
              sanitizedRead += 1;
            }
          }
        }

        if (sanitizedRead > 0) {
          this._sanitizedNonFiniteSamples += sanitizedRead;
        }

        let nextRead = read + framesToRead;
        if (nextRead >= this._modulus) {
          nextRead -= this._modulus;
        }
        if (typeof Atomics.compareExchange === 'function') {
          let expected = rawRead;
          let committed = false;
          for (let attempt = 0; attempt < 16; attempt++) {
            const observed = Atomics.compareExchange(this._ctrl, HDR_READ_CURSOR, expected, nextRead);
            if (observed === expected) {
              committed = true;
              break;
            }
            const obsNorm = this._normalizeCursor(observed);
            let ahead = nextRead - obsNorm;
            if (ahead < 0) ahead += this._modulus;
            if (ahead === 0 || ahead > cap) {
              committed = true;
              break;
            }
            expected = observed;
          }
          if (!committed) {
            Atomics.store(this._ctrl, HDR_READ_CURSOR, nextRead);
          }
        } else {
          Atomics.store(this._ctrl, HDR_READ_CURSOR, nextRead);
        }
      }

      const afterFill = Math.max(0, used - framesToRead);
      this._recordFillTransition(used, afterFill);

      const declickFrames = this._declickFrames;
      const useCosine = this._fadeCurve === 'cosine';
      const kernels = declickFrames > 0 ? resolveLiveDsp() : null;

      // Track recovery from underrun and apply smooth linear or half-cosine fade-in when enabled.
      if (framesToRead > 0) {
        if (this._inUnderrun) {
          this._inUnderrun = false;
          this._consecutiveUnderruns = 0;
          this._underrunRecoveries += 1;
          if (declickFrames > 0) {
            this._fadeInPos = 0;
            this._fadeInTotal = declickFrames;
            this._fadeInCount += 1;
          }
        }
        if (declickFrames > 0 && this._fadeInTotal > 0 && this._fadeInPos < this._fadeInTotal) {
          const remaining = this._fadeInTotal - this._fadeInPos;
          const rampCount = framesToRead < remaining ? framesToRead : remaining;
          const total = this._fadeInTotal;
          const startPos = this._fadeInPos;
          if (kernels) {
            if (useCosine) {
              kernels.applyHalfCosineFadeIn(output, channels, rampCount, startPos, total);
              this._fastCosineRamps += 1;
            } else {
              kernels.applyLinearFadeIn(output, channels, rampCount, startPos, total);
            }
          } else {
            for (let i = 0; i < rampCount; i++) {
              const g = (startPos + i) / total;
              const base = i * channels;
              for (let c = 0; c < channels; c++) {
                output[base + c] *= g;
              }
            }
          }
          this._fadeInPos += rampCount;
          if (this._fadeInPos >= this._fadeInTotal) {
            this._fadeInPos = 0;
            this._fadeInTotal = 0;
          }
        }
      }

      if (framesToRead < requestedFrames) {
        const missingFrames = requestedFrames - framesToRead;

        if (declickFrames > 0) {
          // Entering underrun cancels any partial recovery fade-in.
          this._fadeInPos = 0;
          this._fadeInTotal = 0;

          if (framesToRead > 0 || this._hasActiveAudio) {
            if (
              framesToRead > 0 &&
              missingFrames < declickFrames &&
              framesToRead > missingFrames
            ) {
              // Fade out the last available frames toward 0.0, then zero-fill missing tail.
              const fadeFrames =
                declickFrames < framesToRead ? declickFrames : framesToRead;
              const fadeStart = framesToRead - fadeFrames;
              if (kernels) {
                if (useCosine) {
                  kernels.applyHalfCosineFadeOutInPlace(output, channels, fadeStart, fadeFrames);
                  this._fastCosineRamps += 1;
                } else {
                  kernels.applyLinearFadeOutInPlace(output, channels, fadeStart, fadeFrames);
                }
              } else {
                for (let i = 0; i < fadeFrames; i++) {
                  const g = (fadeFrames - 1 - i) / fadeFrames;
                  const base = (fadeStart + i) * channels;
                  for (let c = 0; c < channels; c++) {
                    output[base + c] *= g;
                  }
                }
              }
              output.fill(0, framesToRead * channels, requestedFrames * channels);
            } else {
              // Ramp smoothly from the last output sample toward 0.0 over the missing tail.
              if (framesToRead > 0) {
                const lastBase = (framesToRead - 1) * channels;
                for (let c = 0; c < channels; c++) {
                  const v = output[lastBase + c];
                  this._lastOutputFrame[c] = v - v === 0 ? v : 0.0;
                }
              }
              const fadeFrames =
                declickFrames < missingFrames ? declickFrames : missingFrames;
              if (kernels) {
                if (useCosine) {
                  if (
                    kernels.applyHalfCosineTailFadeOut(
                      output,
                      channels,
                      framesToRead,
                      fadeFrames,
                      this._lastOutputFrame,
                      true
                    )
                  ) {
                    this._fastCosineRamps += 1;
                  }
                } else {
                  kernels.applyLinearTailFadeOut(
                    output,
                    channels,
                    framesToRead,
                    fadeFrames,
                    this._lastOutputFrame,
                    true
                  );
                }
              } else {
                for (let i = 0; i < fadeFrames; i++) {
                  const g = (fadeFrames - 1 - i) / fadeFrames;
                  const base = (framesToRead + i) * channels;
                  for (let c = 0; c < channels; c++) {
                    output[base + c] = this._lastOutputFrame[c] * g;
                  }
                }
              }
              if (framesToRead + fadeFrames < requestedFrames) {
                output.fill(
                  0,
                  (framesToRead + fadeFrames) * channels,
                  requestedFrames * channels
                );
              }
            }

            this._fadeOutCount += 1;
            this._hasActiveAudio = false;
            this._lastOutputFrame.fill(0);
          } else {
            output.fill(0, framesToRead * channels, requestedFrames * channels);
          }
        } else {
          output.fill(0, framesToRead * channels, requestedFrames * channels);
        }

        this._inUnderrun = true;
        this._consecutiveUnderruns += 1;
        if (this._consecutiveUnderruns > this._maxConsecutiveUnderruns) {
          this._maxConsecutiveUnderruns = this._consecutiveUnderruns;
        }
        Atomics.add(this._ctrl, HDR_UNDERRUNS, 1);
        Atomics.add(this._ctrl, HDR_UNDERRUN_FRAMES, missingFrames);
      } else {
        // Steady-state full pull: record trailing frame without mutating output.
        this._consecutiveUnderruns = 0;
        const lastBase = (requestedFrames - 1) * channels;
        for (let c = 0; c < channels; c++) {
          const v = output[lastBase + c];
          this._lastOutputFrame[c] = v - v === 0 ? v : 0.0;
        }
        this._hasActiveAudio = true;
      }

      return framesToRead;
    }

    /**
     * Pulls interleaved ring audio through an internal reusable bounded scratch
     * buffer and de-interleaves directly into caller-provided planar channel
     * buffers (`Float32Array[]`) with zero per-call TypedArray allocations in
     * steady state.
     *
     * @param {Float32Array[]} planarOutputs One Float32Array per channel.
     * @param {number} [frameCount]
     * @param {number} [gainOverride]
     * @returns {number} Number of real frames pulled before any underrun fill.
     */
    pullPlanarSamples(planarOutputs, frameCount, gainOverride) {
      const channels = this._channels;
      if (!Array.isArray(planarOutputs) || planarOutputs.length < channels) {
        throw new TypeError(
          `pullPlanarSamples requires an array of at least ${channels} Float32Array channel buffers`
        );
      }
      let minLen = Infinity;
      for (let c = 0; c < channels; c++) {
        const ch = planarOutputs[c];
        if (!(ch instanceof Float32Array)) {
          throw new TypeError(`pullPlanarSamples channel ${c} must be a Float32Array`);
        }
        if (ch.length < minLen) {
          minLen = ch.length;
        }
      }
      const requestedFrames =
        frameCount !== undefined
          ? Math.min(sanitizeNonNegInt(frameCount, 0), minLen)
          : minLen;
      if (requestedFrames <= 0) {
        return 0;
      }

      if (this._destroyed || !this._ctrl || !this._samples) {
        for (let c = 0; c < channels; c++) {
          planarOutputs[c].fill(0, 0, requestedFrames);
        }
        return 0;
      }

      const maxChunkFrames = MAX_PULL_SCRATCH_FRAMES;
      const chunkFrames =
        requestedFrames <= maxChunkFrames ? requestedFrames : maxChunkFrames;
      const neededSamples = chunkFrames * channels;
      if (!this._pullScratch || this._pullScratch.length < neededSamples) {
        this._pullScratch = new Float32Array(neededSamples);
        this._pullScratchAllocations += 1;
      } else {
        this._pullScratchReuses += 1;
      }

      const scratch = this._pullScratch;
      if (requestedFrames <= maxChunkFrames) {
        const framesRead = this.pullSamples(scratch, gainOverride, requestedFrames);
        const kernels = resolveLiveDsp();
        if (kernels && typeof kernels.deinterleavePcm === 'function') {
          kernels.deinterleavePcm(scratch, channels, requestedFrames, planarOutputs);
        } else if (channels === 2) {
          const outL = planarOutputs[0];
          const outR = planarOutputs[1];
          for (let f = 0; f < requestedFrames; f++) {
            const idx = f << 1;
            const l = scratch[idx];
            const r = scratch[idx + 1];
            outL[f] = l - l === 0 ? l : 0.0;
            outR[f] = r - r === 0 ? r : 0.0;
          }
        } else {
          for (let f = 0; f < requestedFrames; f++) {
            const base = f * channels;
            for (let c = 0; c < channels; c++) {
              const v = scratch[base + c];
              planarOutputs[c][f] = v - v === 0 ? v : 0.0;
            }
          }
        }
        return framesRead;
      }

      // Bounded chunked planar pull for oversized requests (zero subarray allocations).
      let totalFramesRead = 0;
      let offset = 0;
      while (offset < requestedFrames) {
        const rem = requestedFrames - offset;
        const step = rem <= maxChunkFrames ? rem : maxChunkFrames;
        totalFramesRead += this.pullSamples(scratch, gainOverride, step);
        if (channels === 2) {
          const outL = planarOutputs[0];
          const outR = planarOutputs[1];
          for (let f = 0; f < step; f++) {
            const idx = f << 1;
            const l = scratch[idx];
            const r = scratch[idx + 1];
            outL[offset + f] = l - l === 0 ? l : 0.0;
            outR[offset + f] = r - r === 0 ? r : 0.0;
          }
        } else {
          for (let f = 0; f < step; f++) {
            const base = f * channels;
            for (let c = 0; c < channels; c++) {
              const v = scratch[base + c];
              planarOutputs[c][offset + f] = v - v === 0 ? v : 0.0;
            }
          }
        }
        offset += step;
      }
      return totalFramesRead;
    }

    /**
     * Atomically advances the read cursor by up to `maxFrames` available frames
     * without allocating or copying samples and without recording underruns.
     * Keeps guest audio producers unblocked when Web Audio is suspended or absent.
     *
     * @param {number} [maxFrames] Maximum frames to discard (defaults to all available).
     * @returns {number} Actual number of frames discarded.
     */
    discardFrames(maxFrames, expectedReadCursor) {
      if (this._destroyed || !this._ctrl) {
        return 0;
      }
      const cap = this._capacityFrames;
      if (cap <= 0) {
        return 0;
      }

      let limit = cap;
      if (maxFrames !== undefined && maxFrames !== null) {
        if (typeof maxFrames !== 'number' || !Number.isFinite(maxFrames) || maxFrames <= 0) {
          return 0;
        }
        const floored = Math.floor(maxFrames);
        if (floored <= 0) {
          return 0;
        }
        limit = floored;
      }

      const requireExpected =
        typeof expectedReadCursor === 'number' && Number.isFinite(expectedReadCursor);
      const hasCas = typeof Atomics.compareExchange === 'function';
      const maxAttempts = requireExpected ? 1 : 16;
      let rawRead = requireExpected
        ? expectedReadCursor | 0
        : Atomics.load(this._ctrl, HDR_READ_CURSOR);

      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        const read = this._normalizeCursor(rawRead);
        const write = this._normalizeCursor(Atomics.load(this._ctrl, HDR_WRITE_CURSOR));
        let used = write - read;
        if (used < 0) {
          used += this._modulus;
        }
        if (used <= 0) {
          return 0;
        }
        if (used > cap) {
          used = cap;
        }
        const toDiscard = limit < used ? limit : used;
        let nextRead = read + toDiscard;
        if (nextRead >= this._modulus) {
          nextRead -= this._modulus;
        }
        if (!hasCas) {
          Atomics.store(this._ctrl, HDR_READ_CURSOR, nextRead);
          this._recordFillTransition(used, Math.max(0, used - toDiscard));
          return toDiscard;
        }
        const observed = Atomics.compareExchange(this._ctrl, HDR_READ_CURSOR, rawRead, nextRead);
        if (observed === rawRead) {
          this._recordFillTransition(used, Math.max(0, used - toDiscard));
          return toDiscard;
        }
        rawRead = observed;
      }
      return 0;
    }

    reset() {
      if (this._ctrl) {
        resetAudioRingHeaderCounters(this._ctrl);
      }
      this._lastOutputFrame.fill(0);
      this._hasActiveAudio = false;
      this._inUnderrun = false;
      this._fadeInPos = 0;
      this._fadeInTotal = 0;
      this._fadeOutCount = 0;
      this._fadeInCount = 0;
      this._underrunRecoveries = 0;
      this._consecutiveUnderruns = 0;
      this._maxConsecutiveUnderruns = 0;
      this._peakFillFrames = 0;
      this._minFillFrames = Infinity;
      this._fillFramesSum = 0;
      this._fillSamples = 0;
      this._lastObservedFill = null;
      this._packetsReceived = 0;
      this._framesDecoded = 0;
      this._droppedPackets = 0;
      this._lastPushDroppedFrames = 0;
      this._lastPushOverflowed = false;
      this._fastCosineRamps = 0;
      this._sanitizedNonFiniteSamples = 0;
      this._pullScratchReuses = 0;
      if (this._pushScratch) {
        this._pushScratch.resetStats();
      }
    }

    /**
     * Idempotent teardown: zeroes ring cursors/counters in the SAB header,
     * releases internal scratch buffers, and drops SharedArrayBuffer views.
     */
    destroy() {
      if (this._destroyed) {
        return;
      }
      this.reset();
      if (this._pushScratch && typeof this._pushScratch.clear === 'function') {
        this._pushScratch.clear();
      }
      this._pushScratch = null;
      this._pushExtractResult = null;
      this._pushExtractOpts = null;
      this._pullScratch = null;
      this._pullScratchAllocations = 0;
      this._pullScratchReuses = 0;
      this._samples = null;
      this._ctrl = null;
      this._sab = null;
      this._destroyed = true;
    }

    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      const overflows = this.overflows;
      const underruns = this.underruns;
      const availableFrames = this.availableFrames();
      const bufferFillPct =
        this._capacityFrames > 0
          ? Math.min(100, Math.max(0, (availableFrames / this._capacityFrames) * 100))
          : 0.0;
      target.capacityFrames = this._destroyed ? 0 : this._capacityFrames;
      target.channels = this._channels;
      target.availableFrames = availableFrames;
      target.freeFrames = this._destroyed ? 0 : this._capacityFrames - availableFrames;
      target.bufferFillPct = bufferFillPct;
      target.volume = this._volume;
      target.muted = this._muted;
      target.effectiveGain = this.effectiveGain();
      target.declickFrames = this._declickFrames;
      target.fadeCurve = this._fadeCurve;
      target.overflowPolicy = this._overflowPolicy;
      target.maxFillRatio = this._maxFillRatio;
      target.underrunRecoveryFrames = this._underrunRecoveryFrames;
      target.packetsReceived = this._packetsReceived;
      target.framesDecoded = this._framesDecoded;
      target.droppedPackets = this._droppedPackets;
      target.underruns = underruns;
      target.underrunCount = underruns;
      target.underrunFrames = this.underrunFrames;
      target.underrunRecoveries = this._underrunRecoveries;
      target.consecutiveUnderruns = this._consecutiveUnderruns;
      target.maxConsecutiveUnderruns = this._maxConsecutiveUnderruns;
      target.fadeOutCount = this._fadeOutCount;
      target.fadeInCount = this._fadeInCount;
      target.fastCosineRamps = this._fastCosineRamps;
      target.sanitizedNonFiniteSamples = this._sanitizedNonFiniteSamples;
      target.scratchBufferReuses =
        this._pullScratchReuses + (this._pushScratch ? this._pushScratch.reuses : 0);
      target.peakFillFrames = this.peakFillFrames;
      target.minFillFrames = this.minFillFrames;
      target.avgFillRatio = this.avgFillRatio;
      target.overflows = overflows;
      target.overruns = overflows;
      target.droppedFrames = this.droppedFrames;
      return target;
    }
  }

  const api = {
    DEFAULT_CAPACITY_FRAMES,
    MAX_CAPACITY_FRAMES,
    MAX_PULL_SCRATCH_FRAMES,
    DEFAULT_DRAIN_INTERVAL_MS,
    DEFAULT_ACTIVE_PUMP_INTERVAL_MS,
    MIN_DRAIN_INTERVAL_MS,
    MAX_DRAIN_INTERVAL_MS,
    MAX_DRAIN_ELAPSED_MS,
    DEFAULT_TARGET_LATENCY_MS,
    MIN_TARGET_LATENCY_MS,
    MAX_TARGET_LATENCY_MS,
    MAX_ID_STRING_LEN,
    OUTPUT_STATES,
    OVERFLOW_POLICIES,
    DEFAULT_OVERFLOW_POLICY,
    DEFAULT_MAX_FILL_RATIO,
    DEFAULT_UNDERRUN_RECOVERY_FRAMES,
    GUEST_PCM_RING_DEFAULT_SAMPLE_RATE,
    GUEST_PCM_RING_CHANNELS,
    GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES,
    GUEST_PCM_RING_MIN_CAPACITY_SAMPLES,
    GUEST_PCM_RING_MAX_CAPACITY_SAMPLES,
    GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES,
    GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES,
    GUEST_PCM_RING_MAX_QUANTUM_FRAMES,
    GUEST_TRIM_CROSSFADE_FRAMES,
    GUEST_HIGH_WATERMARK_MS,
    GUEST_TARGET_WATERMARK_MS,
    GUEST_RESUME_HIGH_WATERMARK_MS,
    GUEST_RESUME_TARGET_WATERMARK_MS,
    GUEST_THROTTLED_DRAIN_HIGH_WATERMARK_MS,
    ACTIVE_STALL_EVICT_MS,
    ACTIVE_STALL_EVICT_MAX_TICKS,
    PROGRESS_CHANNEL_NAME,
    DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS,
    MIN_TELEMETRY_BROADCAST_INTERVAL_MS,
    MAX_TELEMETRY_BROADCAST_INTERVAL_MS,
    HDR_WRITE_CURSOR,
    HDR_READ_CURSOR,
    HDR_CAPACITY_FRAMES,
    HDR_CHANNELS,
    HDR_UNDERRUNS,
    HDR_UNDERRUN_FRAMES,
    HDR_OVERFLOWS,
    HDR_DROPPED_FRAMES,
    RING_HEADER_INT32_COUNT,
    RING_HEADER_BYTES,
    clampTargetLatencyMs,
    sanitizeMessageId,
    normalizeOutputState,
    detectDefaultOutputState,
    normalizeOverflowPolicy,
    sanitizeFillRatio,
    sanitizeErrorMessage,
    sanitizeTransferList,
    isPowerOfTwo,
    sanitizeAlignedByteOffset,
    resolveGuestRingSab,
    normalizeDoubleModuloCursor,
    computeRingUsedFrames,
    initAudioRingHeader,
    resetAudioRingHeaderCounters,
    readAudioRingHeader,
    buildAudioTelemetrySnapshot,
    buildEmptyRingStats,
    extractRingSabFromMessage,
    extractGuestRingDescriptor,
    classifyAudioWorkerMessage,
    formatFirstGuestDrainMilestoneLabel,
    buildAudioStatsReply,
    GuestPcmRingReader,
    AudioRingBuffer,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6AudioRingProtocol = api;
  } else if (root && typeof root === 'object') {
    root.PlayGta6AudioRingProtocol = api;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
