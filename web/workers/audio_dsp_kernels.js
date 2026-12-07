'use strict';

// Pure zero-allocation audio DSP kernels, PCM conversion/validation helpers,
// fast cosine ramp recurrences, ITU-R BS.775 multi-channel downmix, smooth
// tanh soft-clip limiter, linear resampler, and reusable PcmScratchPool
// extracted from web/workers/audio_worker.js (Wave-13 Track 5 / Issue #2338).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6AudioDspKernels) and Node.js CommonJS (module.exports).

(function (root) {
  const DEFAULT_SAMPLE_RATE = 48000;
  const MIN_SAMPLE_RATE = 8000;
  const MAX_SAMPLE_RATE = 384000;
  const DEFAULT_CHANNELS = 2;
  const MAX_CHANNELS = 8;

  // Single-packet PCM safety bound (4 MiB = 524,288 stereo float32 frames ~= 10.9s @ 48 kHz).
  const DEFAULT_MAX_PCM_BYTES = 4 * 1024 * 1024;

  // Underrun de-click micro-fade ramp defaults (32 frames ~= 0.67 ms @ 48 kHz).
  const DEFAULT_DECLICK_FRAMES = 32;
  const MAX_DECLICK_FRAMES = 4096;
  const DEFAULT_FADE_CURVE = 'linear';
  const EMPTY_FLOAT32 = new Float32Array(0);
  const COS_RECURRENCE_RESYNC_MASK = 4095; // Re-sync cosine recurrence every 4096 frames
  const MAX_SCRATCH_VIEW_CACHE = 16;

  // Reusable internal extract options/result for downmixToStereo/resampleLinear when
  // callers pass a scratch pool (always cleared before returning to avoid retaining buffers).
  const _INTERNAL_EXTRACT_RESULT = {
    ok: false,
    pcm: null,
    copiedFromSab: false,
    sanitizedSamples: 0,
    error: '',
  };
  const _INTERNAL_EXTRACT_OPTS = {
    maxPcmBytes: 64 * 1024 * 1024,
    scratch: null,
    outResult: _INTERNAL_EXTRACT_RESULT,
  };

  // Multi-channel ITU-R BS.775 downmix, soft-clip limiter, and resampling safeguards.
  // Default knee = 1.0 provides 100% bit-exact linear passthrough on valid [-1.0, 1.0] PCM.
  const DEFAULT_SOFT_CLIP_KNEE = 1.0;
  const ITU_BS775_CENTER_GAIN = Math.SQRT1_2;
  const ITU_BS775_SURROUND_GAIN = Math.SQRT1_2;
  const ITU_BS775_LFE_GAIN = 0.0;
  const MAX_RESAMPLE_RATIO = 16;
  const DEFAULT_MAX_RESAMPLE_FRAMES = 524288;
  const SUPPORTED_DOWNMIX_CHANNELS = Object.freeze([1, 2, 4, 6, 8]);

  function clampVolume(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return 1.0;
    }
    if (value < 0) return 0.0;
    if (value > 1) return 1.0;
    return value;
  }

  function sanitizeNonNegInt(value, fallback = 0) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.floor(value);
  }

  function sanitizePositiveInt(value, fallback, minVal, maxVal) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return fallback;
    }
    const n = Math.floor(value);
    if (n < minVal) return fallback;
    if (maxVal !== undefined && n > maxVal) return maxVal;
    return n;
  }

  function sanitizeDeclickFrames(value, fallback) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return fallback;
    }
    const n = Math.floor(value);
    if (n < 0) return fallback;
    if (n > MAX_DECLICK_FRAMES) return MAX_DECLICK_FRAMES;
    return n;
  }

  function sanitizeFadeCurve(value, fallback = DEFAULT_FADE_CURVE) {
    if (value === 'cosine' || value === 'linear') {
      return value;
    }
    return fallback;
  }

  function sanitizeSampleRate(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return DEFAULT_SAMPLE_RATE;
    }
    if (value < MIN_SAMPLE_RATE) return MIN_SAMPLE_RATE;
    if (value > MAX_SAMPLE_RATE) return MAX_SAMPLE_RATE;
    return Math.floor(value);
  }

  function isSharedArrayBuffer(buf) {
    return typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer;
  }

  function isDetachedArrayBuffer(buf) {
    if (!(buf instanceof ArrayBuffer)) {
      return false;
    }
    if (typeof buf.detached === 'boolean') {
      return buf.detached;
    }
    try {
      // Accessing byteLength never throws in ES2024, but guard older engines.
      void buf.byteLength;
      return false;
    } catch (_err) {
      return true;
    }
  }

  function clampSample(value, min, max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
  }

  /**
   * De-interleaves interleaved PCM samples (`[L0, R0, L1, R1, ...]`) into
   * planar per-channel Float32Arrays (`[[L0, L1, ...], [R0, R1, ...]]`).
   * Writes into caller-provided `planarTargets` with zero TypedArray allocation
   * when supplied. Non-finite samples are sanitized to 0.0.
   *
   * @param {Float32Array} interleaved
   * @param {number} channels Channel count in [1, MAX_CHANNELS].
   * @param {number} [frameCount] Frames to convert (defaults to floor(interleaved.length / channels)).
   * @param {Float32Array[]} [planarTargets] Optional pre-allocated planar channel buffers.
   * @returns {Float32Array[]}
   */
  function deinterleavePcm(interleaved, channels, frameCount, planarTargets) {
    if (!Number.isInteger(channels) || channels < 1 || channels > MAX_CHANNELS) {
      throw new RangeError(
        `deinterleavePcm channels must be an integer in [1, ${MAX_CHANNELS}], got ${channels}`
      );
    }
    if (!ArrayBuffer.isView(interleaved) && !Array.isArray(interleaved)) {
      throw new TypeError('deinterleavePcm interleaved source must be a TypedArray or Array');
    }
    const maxFrames = Math.floor(interleaved.length / channels);
    const frames =
      frameCount !== undefined
        ? Math.min(sanitizeNonNegInt(frameCount, 0), maxFrames)
        : maxFrames;

    let targets;
    if (Array.isArray(planarTargets) && planarTargets.length >= channels) {
      for (let c = 0; c < channels; c++) {
        if (!(planarTargets[c] instanceof Float32Array) || planarTargets[c].length < frames) {
          throw new RangeError(
            `deinterleavePcm planar target channel ${c} must be a Float32Array of length >= ${frames}`
          );
        }
      }
      targets = planarTargets;
    } else {
      targets = new Array(channels);
      for (let c = 0; c < channels; c++) {
        targets[c] = new Float32Array(frames);
      }
    }

    if (frames <= 0) {
      return targets;
    }

    const isTyped = ArrayBuffer.isView(interleaved);
    if (channels === 2) {
      const ch0 = targets[0];
      const ch1 = targets[1];
      if (isTyped) {
        for (let f = 0; f < frames; f++) {
          const idx = f << 1;
          const l = interleaved[idx];
          const r = interleaved[idx + 1];
          ch0[f] = l - l === 0 ? l : 0.0;
          ch1[f] = r - r === 0 ? r : 0.0;
        }
      } else {
        for (let f = 0; f < frames; f++) {
          const idx = f << 1;
          const l = interleaved[idx];
          const r = interleaved[idx + 1];
          ch0[f] = Number.isFinite(l) ? l : 0.0;
          ch1[f] = Number.isFinite(r) ? r : 0.0;
        }
      }
    } else if (channels === 1) {
      const ch0 = targets[0];
      if (isTyped) {
        for (let f = 0; f < frames; f++) {
          const v = interleaved[f];
          ch0[f] = v - v === 0 ? v : 0.0;
        }
      } else {
        for (let f = 0; f < frames; f++) {
          const v = interleaved[f];
          ch0[f] = Number.isFinite(v) ? v : 0.0;
        }
      }
    } else if (isTyped) {
      for (let f = 0; f < frames; f++) {
        const base = f * channels;
        for (let c = 0; c < channels; c++) {
          const v = interleaved[base + c];
          targets[c][f] = v - v === 0 ? v : 0.0;
        }
      }
    } else {
      for (let f = 0; f < frames; f++) {
        const base = f * channels;
        for (let c = 0; c < channels; c++) {
          const v = interleaved[base + c];
          targets[c][f] = Number.isFinite(v) ? v : 0.0;
        }
      }
    }

    return targets;
  }

  /**
   * Interleaves planar per-channel Float32Arrays into a single interleaved
   * Float32Array. Writes into caller-provided `interleavedTarget` with zero
   * TypedArray allocation when supplied. Non-finite samples are sanitized to 0.0.
   *
   * @param {Float32Array[]} planarChannels
   * @param {number} [frameCount]
   * @param {Float32Array} [interleavedTarget]
   * @returns {Float32Array}
   */
  function interleavePcm(planarChannels, frameCount, interleavedTarget) {
    if (!Array.isArray(planarChannels) || planarChannels.length < 1 || planarChannels.length > MAX_CHANNELS) {
      throw new RangeError(
        `interleavePcm planarChannels must be an array of 1..${MAX_CHANNELS} channel buffers`
      );
    }
    const channels = planarChannels.length;
    let minLen = Infinity;
    for (let c = 0; c < channels; c++) {
      const ch = planarChannels[c];
      if (!(ch instanceof Float32Array)) {
        throw new TypeError(`interleavePcm channel ${c} must be a Float32Array`);
      }
      if (!isSharedArrayBuffer(ch.buffer) && isDetachedArrayBuffer(ch.buffer)) {
        throw new TypeError(`interleavePcm channel ${c} buffer is detached`);
      }
      if (ch.length < minLen) {
        minLen = ch.length;
      }
    }

    const frames =
      frameCount !== undefined
        ? Math.min(sanitizeNonNegInt(frameCount, 0), minLen)
        : minLen;
    const totalSamples = frames * channels;

    let out;
    if (interleavedTarget instanceof Float32Array && interleavedTarget.length >= totalSamples) {
      out = interleavedTarget;
    } else {
      out = new Float32Array(totalSamples);
    }

    if (frames <= 0) {
      return out;
    }

    if (channels === 2) {
      const ch0 = planarChannels[0];
      const ch1 = planarChannels[1];
      for (let f = 0; f < frames; f++) {
        const idx = f << 1;
        const l = ch0[f];
        const r = ch1[f];
        out[idx] = l - l === 0 ? l : 0.0;
        out[idx + 1] = r - r === 0 ? r : 0.0;
      }
    } else if (channels === 1) {
      const ch0 = planarChannels[0];
      for (let f = 0; f < frames; f++) {
        const v = ch0[f];
        out[f] = v - v === 0 ? v : 0.0;
      }
    } else {
      for (let f = 0; f < frames; f++) {
        const base = f * channels;
        for (let c = 0; c < channels; c++) {
          const v = planarChannels[c][f];
          out[base + c] = v - v === 0 ? v : 0.0;
        }
      }
    }

    return out;
  }

  /**
   * Reusable PCM scratch buffer pool supporting named interleaved slots and
   * per-channel planar scratch buffers so steady-state packet forwarding,
   * downmixing, resampling, and interleaved<->planar conversion perform zero
   * per-packet TypedArray allocations.
   */
  class PcmScratchPool {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxSamples = sanitizePositiveInt(
        opts.maxSamples,
        Math.floor(DEFAULT_MAX_PCM_BYTES / Float32Array.BYTES_PER_ELEMENT),
        1,
        16 * 1024 * 1024
      );
      this._slots = Object.create(null);
      this._slotCount = 0;

      this._planarBacking = [];
      this._planarViews = [];
      this._planarViewCache = Object.create(null);
      this._planarViewCacheSize = 0;
      this._planarChannels = 0;
      this._planarCapacityFrames = 0;
      this._planarViewFrames = 0;

      this._lastRawSab = null;
      this._lastRawSabSamples = 0;
      this._lastRawSabView = null;

      this._lastRawByteBuf = null;
      this._lastRawByteOffset = 0;
      this._lastRawByteLen = 0;
      this._lastRawByteView = null;

      this._lastRawF32Buf = null;
      this._lastRawF32Offset = 0;
      this._lastRawF32Len = 0;
      this._lastRawF32View = null;

      this._allocations = 0;
      this._reuses = 0;
    }

    get allocations() {
      return this._allocations;
    }

    get reuses() {
      return this._reuses;
    }

    get planarChannels() {
      return this._planarChannels;
    }

    get planarCapacityFrames() {
      return this._planarCapacityFrames;
    }

    _getOrCreateSlot(slotName, sampleCount, needBytes) {
      const count = sanitizeNonNegInt(sampleCount, 0);
      if (count > this._maxSamples) {
        throw new RangeError(
          `PCM scratch request (${count} samples) exceeds maxSamples (${this._maxSamples})`
        );
      }

      let slot = this._slots[slotName];
      if (!slot) {
        const cap = count > 0 ? count : 1;
        const backing = new Float32Array(cap);
        const byteBacking = needBytes ? new Uint8Array(backing.buffer) : null;
        const view = count === cap ? backing : backing.subarray(0, count);
        const byteLen = count * Float32Array.BYTES_PER_ELEMENT;
        const byteView = needBytes
          ? count === cap
            ? byteBacking
            : byteBacking.subarray(0, byteLen)
          : null;
        const viewCache = Object.create(null);
        viewCache[count] = view;
        const byteViewCache = Object.create(null);
        let byteViewCacheSize = 0;
        if (needBytes) {
          byteViewCache[byteLen] = byteView;
          byteViewCacheSize = 1;
        }
        slot = {
          backing,
          capacity: cap,
          view,
          viewLen: count,
          viewCache,
          viewCacheSize: 1,
          byteBacking,
          byteView,
          byteViewLen: needBytes ? byteLen : -1,
          byteViewCache,
          byteViewCacheSize,
          pair: { floats: null, bytes: null },
        };
        slot.pair.floats = slot.view;
        slot.pair.bytes = slot.byteView;
        this._slots[slotName] = slot;
        this._slotCount += 1;
        this._allocations += 1;
        return slot;
      }

      if (count > slot.capacity) {
        const backing = new Float32Array(count);
        slot.backing = backing;
        slot.capacity = count;
        slot.view = backing;
        slot.viewLen = count;
        slot.viewCache = Object.create(null);
        slot.viewCache[count] = backing;
        slot.viewCacheSize = 1;
        if (needBytes || slot.byteBacking !== null) {
          const byteLen = count * Float32Array.BYTES_PER_ELEMENT;
          slot.byteBacking = new Uint8Array(backing.buffer);
          slot.byteView = slot.byteBacking;
          slot.byteViewLen = byteLen;
          slot.byteViewCache = Object.create(null);
          slot.byteViewCache[byteLen] = slot.byteBacking;
          slot.byteViewCacheSize = 1;
        }
        slot.pair.floats = slot.view;
        slot.pair.bytes = slot.byteView;
        this._allocations += 1;
        return slot;
      }

      if (slot.viewLen !== count) {
        let cachedView = slot.viewCache[count];
        if (!cachedView) {
          cachedView = count === slot.capacity ? slot.backing : slot.backing.subarray(0, count);
          if (slot.viewCacheSize < MAX_SCRATCH_VIEW_CACHE) {
            slot.viewCache[count] = cachedView;
            slot.viewCacheSize += 1;
          }
        }
        slot.view = cachedView;
        slot.viewLen = count;
        slot.pair.floats = cachedView;
      }

      if (needBytes) {
        const byteLen = count * Float32Array.BYTES_PER_ELEMENT;
        if (!slot.byteBacking) {
          slot.byteBacking = new Uint8Array(slot.backing.buffer);
          slot.byteViewLen = -1;
          slot.byteViewCache = Object.create(null);
          slot.byteViewCacheSize = 0;
        }
        if (slot.byteViewLen !== byteLen) {
          let cachedByteView = slot.byteViewCache[byteLen];
          if (!cachedByteView) {
            cachedByteView =
              byteLen === slot.byteBacking.byteLength
                ? slot.byteBacking
                : slot.byteBacking.subarray(0, byteLen);
            if (slot.byteViewCacheSize < MAX_SCRATCH_VIEW_CACHE) {
              slot.byteViewCache[byteLen] = cachedByteView;
              slot.byteViewCacheSize += 1;
            }
          }
          slot.byteView = cachedByteView;
          slot.byteViewLen = byteLen;
          slot.pair.bytes = cachedByteView;
        }
      }

      this._reuses += 1;
      return slot;
    }

    acquireFloat32(slotName, sampleCount) {
      return this._getOrCreateSlot(slotName, sampleCount, false).view;
    }

    /**
     * Returns the pre-allocated backing `Float32Array` for `slotName` with length
     * `>= minSampleCount`. Unlike `acquireFloat32`, varying `minSampleCount` below
     * capacity never allocates a `.subarray()` wrapper, guaranteeing zero allocations
     * across variable-size stereo ring drains.
     *
     * @param {string} slotName
     * @param {number} minSampleCount
     * @returns {Float32Array}
     */
    acquireFloat32Backing(slotName, minSampleCount) {
      const count = sanitizeNonNegInt(minSampleCount, 0);
      if (count > this._maxSamples) {
        throw new RangeError(
          `PCM scratch request (${count} samples) exceeds maxSamples (${this._maxSamples})`
        );
      }

      let slot = this._slots[slotName];
      if (!slot) {
        const cap = count > 0 ? count : 1;
        const backing = new Float32Array(cap);
        const view = count === cap ? backing : backing.subarray(0, count);
        const viewCache = Object.create(null);
        viewCache[count] = view;
        slot = {
          backing,
          capacity: cap,
          view,
          viewLen: count,
          viewCache,
          viewCacheSize: 1,
          byteBacking: null,
          byteView: null,
          byteViewLen: -1,
          byteViewCache: Object.create(null),
          byteViewCacheSize: 0,
          pair: { floats: null, bytes: null },
        };
        slot.pair.floats = slot.view;
        slot.pair.bytes = null;
        this._slots[slotName] = slot;
        this._slotCount += 1;
        this._allocations += 1;
        return slot.backing;
      }

      if (count > slot.capacity) {
        const backing = new Float32Array(count);
        slot.backing = backing;
        slot.capacity = count;
        slot.view = backing;
        slot.viewLen = count;
        slot.viewCache = Object.create(null);
        slot.viewCache[count] = backing;
        slot.viewCacheSize = 1;
        if (slot.byteBacking !== null) {
          const byteLen = count * Float32Array.BYTES_PER_ELEMENT;
          slot.byteBacking = new Uint8Array(backing.buffer);
          slot.byteView = slot.byteBacking;
          slot.byteViewLen = byteLen;
          slot.byteViewCache = Object.create(null);
          slot.byteViewCache[byteLen] = slot.byteBacking;
          slot.byteViewCacheSize = 1;
        }
        slot.pair.floats = slot.view;
        slot.pair.bytes = slot.byteView;
        this._allocations += 1;
        return slot.backing;
      }

      this._reuses += 1;
      return slot.backing;
    }

    acquireFloat32WithBytes(slotName, sampleCount) {
      return this._getOrCreateSlot(slotName, sampleCount, true).pair;
    }

    acquireRawSabView(sab, sampleCount) {
      if (this._lastRawSab === sab && this._lastRawSabSamples === sampleCount && this._lastRawSabView) {
        return this._lastRawSabView;
      }
      const view = new Float32Array(sab, 0, sampleCount);
      this._lastRawSab = sab;
      this._lastRawSabSamples = sampleCount;
      this._lastRawSabView = view;
      return view;
    }

    acquireRawByteView(buf, byteOffset, byteLength) {
      if (
        this._lastRawByteBuf === buf &&
        this._lastRawByteOffset === byteOffset &&
        this._lastRawByteLen === byteLength &&
        this._lastRawByteView
      ) {
        return this._lastRawByteView;
      }
      const view = new Uint8Array(buf, byteOffset, byteLength);
      this._lastRawByteBuf = buf;
      this._lastRawByteOffset = byteOffset;
      this._lastRawByteLen = byteLength;
      this._lastRawByteView = view;
      return view;
    }

    acquireRawFloat32View(buf, byteOffset, sampleCount) {
      if (
        this._lastRawF32Buf === buf &&
        this._lastRawF32Offset === byteOffset &&
        this._lastRawF32Len === sampleCount &&
        this._lastRawF32View
      ) {
        return this._lastRawF32View;
      }
      const view = new Float32Array(buf, byteOffset, sampleCount);
      this._lastRawF32Buf = buf;
      this._lastRawF32Offset = byteOffset;
      this._lastRawF32Len = sampleCount;
      this._lastRawF32View = view;
      return view;
    }

    /**
     * Returns a reusable array of `channels` Float32Arrays each of exact length
     * `frameCount`. Steady-state calls with the same `(channels, frameCount)`
     * return the exact same Array and Float32Array instances with zero allocations.
     *
     * @param {number} channels
     * @param {number} frameCount
     * @returns {Float32Array[]}
     */
    acquirePlanar(channels, frameCount) {
      if (!Number.isInteger(channels) || channels < 1 || channels > MAX_CHANNELS) {
        throw new RangeError(
          `acquirePlanar channels must be an integer in [1, ${MAX_CHANNELS}], got ${channels}`
        );
      }
      const frames = sanitizeNonNegInt(frameCount, 0);
      if (frames * channels > this._maxSamples) {
        throw new RangeError(
          `Planar PCM scratch request (${frames}x${channels} samples) exceeds maxSamples (${this._maxSamples})`
        );
      }

      const needMoreChannels = channels > this._planarBacking.length;
      const needMoreFrames = frames > this._planarCapacityFrames;

      if (needMoreChannels || needMoreFrames) {
        const nextCap = needMoreFrames ? Math.max(frames, 1) : Math.max(this._planarCapacityFrames, 1);
        const targetChannelCount = Math.max(channels, this._planarBacking.length);
        if (needMoreFrames) {
          this._planarBacking = new Array(targetChannelCount);
          for (let c = 0; c < targetChannelCount; c++) {
            this._planarBacking[c] = new Float32Array(nextCap);
          }
          this._allocations += targetChannelCount;
          this._planarViewCache = Object.create(null);
          this._planarViewCacheSize = 0;
        } else {
          for (let c = this._planarBacking.length; c < targetChannelCount; c++) {
            this._planarBacking.push(new Float32Array(nextCap));
            this._allocations += 1;
          }
        }
        this._planarCapacityFrames = nextCap;
        const views = new Array(channels);
        for (let c = 0; c < channels; c++) {
          views[c] =
            frames === nextCap ? this._planarBacking[c] : this._planarBacking[c].subarray(0, frames);
        }
        const cacheKey = channels * 0x10000000 + frames;
        if (this._planarViewCacheSize < MAX_SCRATCH_VIEW_CACHE * 2) {
          this._planarViewCache[cacheKey] = views;
          this._planarViewCacheSize += 1;
        }
        this._planarViews = views;
        this._planarChannels = channels;
        this._planarViewFrames = frames;
        return this._planarViews;
      }

      if (channels !== this._planarChannels || frames !== this._planarViewFrames) {
        const cacheKey = channels * 0x10000000 + frames;
        let cached = this._planarViewCache[cacheKey];
        if (!cached) {
          cached = new Array(channels);
          for (let c = 0; c < channels; c++) {
            cached[c] =
              frames === this._planarCapacityFrames
                ? this._planarBacking[c]
                : this._planarBacking[c].subarray(0, frames);
          }
          if (this._planarViewCacheSize < MAX_SCRATCH_VIEW_CACHE * 2) {
            this._planarViewCache[cacheKey] = cached;
            this._planarViewCacheSize += 1;
          }
        }
        this._planarViews = cached;
        this._planarChannels = channels;
        this._planarViewFrames = frames;
      }

      this._reuses += 1;
      return this._planarViews;
    }

    deinterleave(interleaved, channels, frameCount) {
      if (!Number.isInteger(channels) || channels < 1 || channels > MAX_CHANNELS) {
        throw new RangeError(
          `deinterleave channels must be an integer in [1, ${MAX_CHANNELS}], got ${channels}`
        );
      }
      if (!ArrayBuffer.isView(interleaved) && !Array.isArray(interleaved)) {
        throw new TypeError('deinterleave source must be a TypedArray or Array');
      }
      const maxFrames = Math.floor(interleaved.length / channels);
      const frames =
        frameCount !== undefined
          ? Math.min(sanitizeNonNegInt(frameCount, 0), maxFrames)
          : maxFrames;
      const targets = this.acquirePlanar(channels, frames);
      return deinterleavePcm(interleaved, channels, frames, targets);
    }

    interleave(planarChannels, frameCount) {
      if (!Array.isArray(planarChannels) || planarChannels.length < 1 || planarChannels.length > MAX_CHANNELS) {
        throw new RangeError(
          `interleave planarChannels must be an array of 1..${MAX_CHANNELS} channel buffers`
        );
      }
      const channels = planarChannels.length;
      let minLen = Infinity;
      for (let c = 0; c < channels; c++) {
        const ch = planarChannels[c];
        if (!(ch instanceof Float32Array)) {
          throw new TypeError(`interleave channel ${c} must be a Float32Array`);
        }
        if (ch.length < minLen) {
          minLen = ch.length;
        }
      }
      const frames =
        frameCount !== undefined
          ? Math.min(sanitizeNonNegInt(frameCount, 0), minLen)
          : minLen;
      const target = this.acquireFloat32('interleave', frames * channels);
      return interleavePcm(planarChannels, frames, target);
    }

    resetStats() {
      this._allocations = 0;
      this._reuses = 0;
    }

    clear() {
      this._slots = Object.create(null);
      this._slotCount = 0;
      this._planarBacking = [];
      this._planarViews = [];
      this._planarViewCache = Object.create(null);
      this._planarViewCacheSize = 0;
      this._planarChannels = 0;
      this._planarCapacityFrames = 0;
      this._planarViewFrames = 0;
      this._lastRawSab = null;
      this._lastRawSabSamples = 0;
      this._lastRawSabView = null;
      this._lastRawByteBuf = null;
      this._lastRawByteOffset = 0;
      this._lastRawByteLen = 0;
      this._lastRawByteView = null;
      this._lastRawF32Buf = null;
      this._lastRawF32Offset = 0;
      this._lastRawF32Len = 0;
      this._lastRawF32View = null;
      this._allocations = 0;
      this._reuses = 0;
    }

    getStats() {
      return {
        allocations: this._allocations,
        reuses: this._reuses,
        planarChannels: this._planarChannels,
        planarCapacityFrames: this._planarCapacityFrames,
        slotCount: this._slotCount,
      };
    }
  }

  function finishExtractOk(outRes, pcm, copiedFromSab, sanitizedSamples) {
    if (outRes) {
      outRes.ok = true;
      outRes.pcm = pcm;
      outRes.copiedFromSab = copiedFromSab;
      outRes.sanitizedSamples = sanitizedSamples;
      outRes.error = '';
      return outRes;
    }
    return { ok: true, pcm, copiedFromSab, sanitizedSamples };
  }

  function finishExtractErr(outRes, error) {
    if (outRes) {
      outRes.ok = false;
      outRes.pcm = null;
      outRes.copiedFromSab = false;
      outRes.sanitizedSamples = 0;
      outRes.error = error;
      return outRes;
    }
    return { ok: false, error };
  }

  function finishPlanarErr(outRes, error) {
    if (outRes) {
      outRes.ok = false;
      outRes.pcm = null;
      outRes.copiedFromSab = false;
      outRes.sanitizedSamples = 0;
      outRes.channels = 0;
      outRes.error = error;
      return outRes;
    }
    return { ok: false, pcm: null, copiedFromSab: false, sanitizedSamples: 0, channels: 0, error };
  }

  /**
   * Validates and extracts PCM Float32 samples safely from any supported payload.
   * - Rejects null, malformed types, detached ArrayBuffers, and oversized payloads.
   * - Copies SharedArrayBuffer-backed views (and unaligned TypedArray views) into
   *   a fresh or reusable scratch ArrayBuffer-backed Float32Array to prevent
   *   concurrent mutation races and DataCloneError on transfer.
   * - Sanitizes non-finite float samples (NaN / +-Infinity) to 0.0.
   *
   * @param {any} samples
   * @param {{ maxPcmBytes?: number, scratch?: PcmScratchPool, outResult?: object }} [options]
   * @returns {{ ok: true, pcm: Float32Array, copiedFromSab: boolean, sanitizedSamples: number } | { ok: false, error: string }}
   */
  function extractSafePcmSamples(samples, options = {}) {
    const maxPcmBytes = sanitizePositiveInt(
      options && options.maxPcmBytes,
      DEFAULT_MAX_PCM_BYTES,
      Float32Array.BYTES_PER_ELEMENT,
      64 * 1024 * 1024
    );
    const maxSamples = Math.floor(maxPcmBytes / Float32Array.BYTES_PER_ELEMENT);
    const scratch =
      options &&
      options.scratch &&
      typeof options.scratch.acquireFloat32 === 'function'
        ? options.scratch
        : null;
    const outRes =
      options && options.outResult && typeof options.outResult === 'object'
        ? options.outResult
        : null;

    if (samples === null || samples === undefined) {
      return finishExtractErr(outRes, 'PCM samples missing or null');
    }

    // 1. Raw SharedArrayBuffer
    if (isSharedArrayBuffer(samples)) {
      const byteLen = samples.byteLength;
      if (byteLen > maxPcmBytes) {
        return finishExtractErr(
          outRes,
          `PCM payload (${byteLen} bytes) exceeds max allowed (${maxPcmBytes} bytes)`
        );
      }
      const sampleCount = Math.floor(byteLen / Float32Array.BYTES_PER_ELEMENT);
      const view =
        scratch && typeof scratch.acquireRawSabView === 'function'
          ? scratch.acquireRawSabView(samples, sampleCount)
          : new Float32Array(samples, 0, sampleCount);
      const copy = scratch
        ? scratch.acquireFloat32('extract', sampleCount)
        : new Float32Array(sampleCount);
      let sanitizedSamples = 0;
      for (let i = 0; i < sampleCount; i++) {
        const v = view[i];
        if (v - v === 0) {
          copy[i] = v;
        } else {
          copy[i] = 0.0;
          sanitizedSamples += 1;
        }
      }
      return finishExtractOk(outRes, copy, true, sanitizedSamples);
    }

    // 2. Raw ArrayBuffer
    if (samples instanceof ArrayBuffer) {
      if (isDetachedArrayBuffer(samples)) {
        return finishExtractErr(outRes, 'PCM ArrayBuffer is detached');
      }
      const byteLen = samples.byteLength;
      if (byteLen > maxPcmBytes) {
        return finishExtractErr(
          outRes,
          `PCM payload (${byteLen} bytes) exceeds max allowed (${maxPcmBytes} bytes)`
        );
      }
      const sampleCount = Math.floor(byteLen / Float32Array.BYTES_PER_ELEMENT);
      const view =
        scratch && typeof scratch.acquireRawFloat32View === 'function'
          ? scratch.acquireRawFloat32View(samples, 0, sampleCount)
          : new Float32Array(samples, 0, sampleCount);
      let sanitizedSamples = 0;
      let copy = null;
      for (let i = 0; i < sampleCount; i++) {
        const v = view[i];
        if (v - v !== 0) {
          if (!copy) {
            copy = scratch
              ? scratch.acquireFloat32('extract', sampleCount)
              : new Float32Array(sampleCount);
            copy.set(view);
          }
          copy[i] = 0.0;
          sanitizedSamples += 1;
        }
      }
      return finishExtractOk(outRes, copy || view, false, sanitizedSamples);
    }

    // 3. TypedArray or DataView (Float32Array, Uint8Array, etc.)
    if (ArrayBuffer.isView(samples)) {
      let backing;
      let byteOffset;
      let byteLength;
      try {
        backing = samples.buffer;
        byteOffset = samples.byteOffset;
        byteLength = samples.byteLength;
      } catch (_err) {
        return finishExtractErr(outRes, 'PCM TypedArray view is unreadable or detached');
      }

      if (!backing) {
        return finishExtractErr(outRes, 'PCM view has no backing buffer');
      }
      const fromSab = isSharedArrayBuffer(backing);
      if (!fromSab && isDetachedArrayBuffer(backing)) {
        return finishExtractErr(outRes, 'PCM TypedArray backing ArrayBuffer is detached');
      }
      if (byteLength > maxPcmBytes) {
        return finishExtractErr(
          outRes,
          `PCM payload (${byteLength} bytes) exceeds max allowed (${maxPcmBytes} bytes)`
        );
      }

      const alignedByteLength = byteLength & ~3;
      const sampleCount = alignedByteLength >>> 2;

      if (fromSab || (byteOffset & 3) !== 0) {
        // Always copy SAB-backed or unaligned views into a standalone or reusable scratch ArrayBuffer.
        let copy;
        let sanitizedSamples = 0;
        if (samples instanceof Float32Array) {
          copy = scratch
            ? scratch.acquireFloat32('extract', sampleCount)
            : new Float32Array(sampleCount);
          for (let i = 0; i < sampleCount; i++) {
            const v = samples[i];
            if (v - v === 0) {
              copy[i] = v;
            } else {
              copy[i] = 0.0;
              sanitizedSamples += 1;
            }
          }
          return finishExtractOk(outRes, copy, fromSab, sanitizedSamples);
        }

        if (scratch && typeof scratch.acquireFloat32WithBytes === 'function') {
          const pair = scratch.acquireFloat32WithBytes('extract', sampleCount);
          if (samples instanceof Uint8Array) {
            if (samples.byteLength === alignedByteLength) {
              pair.bytes.set(samples);
            } else {
              for (let i = 0; i < alignedByteLength; i++) {
                pair.bytes[i] = samples[i];
              }
            }
          } else {
            const srcBytes =
              typeof scratch.acquireRawByteView === 'function'
                ? scratch.acquireRawByteView(backing, byteOffset, alignedByteLength)
                : new Uint8Array(backing, byteOffset, alignedByteLength);
            pair.bytes.set(srcBytes);
          }
          copy = pair.floats;
        } else {
          const byteCopy = new Uint8Array(alignedByteLength);
          byteCopy.set(new Uint8Array(backing, byteOffset, alignedByteLength));
          copy = new Float32Array(byteCopy.buffer);
        }

        for (let i = 0; i < sampleCount; i++) {
          const v = copy[i];
          if (v - v !== 0) {
            copy[i] = 0.0;
            sanitizedSamples += 1;
          }
        }
        return finishExtractOk(outRes, copy, fromSab, sanitizedSamples);
      }

      const view =
        samples instanceof Float32Array
          ? samples
          : scratch && typeof scratch.acquireRawFloat32View === 'function'
            ? scratch.acquireRawFloat32View(backing, byteOffset, sampleCount)
            : new Float32Array(backing, byteOffset, sampleCount);
      let sanitizedSamples = 0;
      let copy = null;
      const len = view.length;
      for (let i = 0; i < len; i++) {
        const v = view[i];
        if (v - v !== 0) {
          if (!copy) {
            copy = scratch
              ? scratch.acquireFloat32('extract', len)
              : new Float32Array(len);
            copy.set(view);
          }
          copy[i] = 0.0;
          sanitizedSamples += 1;
        }
      }
      return finishExtractOk(outRes, copy || view, false, sanitizedSamples);
    }

    // 4. Plain JS number[]
    if (Array.isArray(samples)) {
      if (samples.length > maxSamples) {
        return finishExtractErr(
          outRes,
          `PCM array (${samples.length} samples) exceeds max allowed (${maxSamples} samples)`
        );
      }
      const out = scratch
        ? scratch.acquireFloat32('extract', samples.length)
        : new Float32Array(samples.length);
      let sanitizedSamples = 0;
      for (let i = 0; i < samples.length; i++) {
        const v = samples[i];
        if (typeof v !== 'number') {
          return finishExtractErr(outRes, `PCM array contains non-numeric element at index ${i}`);
        }
        if (v - v === 0) {
          out[i] = v;
        } else {
          out[i] = 0.0;
          sanitizedSamples += 1;
        }
      }
      return finishExtractOk(outRes, out, false, sanitizedSamples);
    }

    return finishExtractErr(
      outRes,
      'PCM samples must be a Float32Array, ArrayBuffer, SharedArrayBuffer, TypedArray, or number[]'
    );
  }

  /**
   * Validates and interleaves a planar `Float32Array[]` payload into the
   * scratch pool's `interleave` slot (or a new Float32Array when no scratch
   * pool is provided), writing into `outResult` with zero heap allocation in
   * steady state.
   *
   * @param {any} planarArr
   * @param {{ maxPcmBytes?: number, scratch?: PcmScratchPool, outResult?: object }} [options]
   */
  function extractPlanarPcmPayload(planarArr, options = {}) {
    const maxPcmBytes = sanitizePositiveInt(
      options && options.maxPcmBytes,
      DEFAULT_MAX_PCM_BYTES,
      Float32Array.BYTES_PER_ELEMENT,
      64 * 1024 * 1024
    );
    const scratch =
      options &&
      options.scratch &&
      typeof options.scratch.acquireFloat32 === 'function'
        ? options.scratch
        : null;
    const outRes =
      options && options.outResult && typeof options.outResult === 'object'
        ? options.outResult
        : null;

    if (!Array.isArray(planarArr) || planarArr.length < 1 || planarArr.length > MAX_CHANNELS) {
      return finishPlanarErr(outRes, 'Planar PCM payload must be an array of 1..8 Float32Array channel buffers');
    }

    let minFrames = Infinity;
    let copiedFromSab = false;
    for (let c = 0; c < planarArr.length; c++) {
      const ch = planarArr[c];
      if (!(ch instanceof Float32Array)) {
        return finishPlanarErr(outRes, `Planar PCM channel ${c} must be a Float32Array`);
      }
      if (isSharedArrayBuffer(ch.buffer)) {
        copiedFromSab = true;
      } else if (isDetachedArrayBuffer(ch.buffer)) {
        return finishPlanarErr(outRes, `Planar PCM channel ${c} backing ArrayBuffer is detached`);
      }
      if (ch.length < minFrames) {
        minFrames = ch.length;
      }
    }

    const chCount = planarArr.length;
    const totalBytes = minFrames * chCount * Float32Array.BYTES_PER_ELEMENT;
    if (totalBytes > maxPcmBytes) {
      return finishPlanarErr(outRes, `PCM payload (${totalBytes} bytes) exceeds max allowed (${maxPcmBytes} bytes)`);
    }

    let sanitizedSamples = 0;
    const interleaved = scratch
      ? scratch.acquireFloat32('interleave', minFrames * chCount)
      : new Float32Array(minFrames * chCount);
    if (chCount === 2) {
      const ch0 = planarArr[0];
      const ch1 = planarArr[1];
      for (let f = 0; f < minFrames; f++) {
        const base = f << 1;
        const l = ch0[f];
        const r = ch1[f];
        if (l - l === 0) {
          interleaved[base] = l;
        } else {
          interleaved[base] = 0.0;
          sanitizedSamples += 1;
        }
        if (r - r === 0) {
          interleaved[base + 1] = r;
        } else {
          interleaved[base + 1] = 0.0;
          sanitizedSamples += 1;
        }
      }
    } else if (chCount === 1) {
      const ch0 = planarArr[0];
      for (let f = 0; f < minFrames; f++) {
        const v = ch0[f];
        if (v - v === 0) {
          interleaved[f] = v;
        } else {
          interleaved[f] = 0.0;
          sanitizedSamples += 1;
        }
      }
    } else {
      for (let f = 0; f < minFrames; f++) {
        const base = f * chCount;
        for (let c = 0; c < chCount; c++) {
          const v = planarArr[c][f];
          if (v - v === 0) {
            interleaved[base + c] = v;
          } else {
            interleaved[base + c] = 0.0;
            sanitizedSamples += 1;
          }
        }
      }
    }

    if (outRes) {
      outRes.ok = true;
      outRes.pcm = interleaved;
      outRes.copiedFromSab = copiedFromSab;
      outRes.sanitizedSamples = sanitizedSamples;
      outRes.channels = chCount;
      outRes.error = '';
      return outRes;
    }
    return {
      ok: true,
      pcm: interleaved,
      copiedFromSab,
      sanitizedSamples,
      channels: chCount,
      error: '',
    };
  }

  /**
   * Produces a standalone Float32Array + safe transfer list `[pcm.buffer]`
   * suitable for `postMessage(..., transfer)`. Always copies SAB-backed or
   * sliced views so transfer never throws DataCloneError or detaches guest memory.
   *
   * @param {any} samples
   * @param {{ maxPcmBytes?: number }} [options]
   */
  function clonePcmForTransfer(samples, options = {}) {
    const res = extractSafePcmSamples(samples, options);
    if (!res.ok) {
      return res;
    }
    const pcm = res.pcm;
    const needsOwnedCopy =
      isSharedArrayBuffer(pcm.buffer) ||
      pcm.byteOffset !== 0 ||
      pcm.byteLength !== pcm.buffer.byteLength;
    if (needsOwnedCopy) {
      const owned = new Float32Array(pcm.length);
      owned.set(pcm);
      return {
        ok: true,
        pcm: owned,
        transfer: [owned.buffer],
        copiedFromSab: res.copiedFromSab,
        sanitizedSamples: res.sanitizedSamples,
      };
    }
    return {
      ok: true,
      pcm,
      transfer: [pcm.buffer],
      copiedFromSab: res.copiedFromSab,
      sanitizedSamples: res.sanitizedSamples,
    };
  }

  function toFloat32Array(samples) {
    const extracted = extractSafePcmSamples(samples, { maxPcmBytes: 64 * 1024 * 1024 });
    if (!extracted.ok) {
      throw new TypeError(extracted.error);
    }
    return extracted.pcm;
  }

  function softLimitPositive(absVal, knee, headroom) {
    if (headroom <= 0.0) {
      return 1.0;
    }
    const compressed = knee + headroom * Math.tanh((absVal - knee) / headroom);
    return compressed > 1.0 ? 1.0 : compressed;
  }

  function catmullRom(y0, y1, y2, y3, t) {
    const c1 = 0.5 * (y2 - y0);
    const c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    return ((c3 * t + c2) * t + c1) * t + y1;
  }

  /**
   * Smooth C1-continuous soft-clip peak limiter backed by Math.tanh.
   * Default knee = 1.0 passes valid full-scale [-1.0, 1.0] PCM 100% bit-exact
   * linearly and limits overflow peaks strictly for |x| > 1.0.
   * Non-finite inputs (NaN / +-Infinity) are sanitized to 0.0.
   *
   * @param {number} x
   * @param {number} [knee=1.0]
   * @returns {number}
   */
  function softClipSample(x, knee = DEFAULT_SOFT_CLIP_KNEE) {
    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee > 1.0) {
      throw new RangeError(`knee must be in [0, 1], got ${knee}`);
    }
    if (!Number.isFinite(x)) {
      return 0.0;
    }
    const absX = Math.abs(x);
    if (absX <= knee) {
      return x;
    }
    const headroom = 1.0 - knee;
    const bounded = softLimitPositive(absX, knee, headroom);
    return x < 0 ? -bounded : bounded;
  }

  /**
   * Zero-alloc in-place half-cosine fade-in recurrence across `rampCount` frames
   * starting at `startPos` out of `total` frames. Periodic resync every 4096 frames
   * guarantees < 1e-6 error with 0 Math.cos calls for standard short ramps.
   */
  function applyHalfCosineFadeIn(output, channels, rampCount, startPos, total) {
    const step = Math.PI / total;
    const halfStep = 0.5 * step;
    const s = Math.sin(halfStep);
    const k = 4.0 * s * s;
    const theta0 = startPos * step;
    let c = startPos === 0 ? 1.0 : Math.cos(theta0);
    let delta = startPos === 0 ? -0.5 * k : -2.0 * Math.sin(theta0 + halfStep) * s;
    if (channels === 2) {
      for (let f = 0; f < rampCount; f++) {
        const rampGain = 0.5 * (1.0 - c);
        const base = f * 2;
        output[base] *= rampGain;
        output[base + 1] *= rampGain;
        if (
          (f & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
          f + 1 < rampCount
        ) {
          const nextTheta = (startPos + f + 1) * step;
          c = Math.cos(nextTheta);
          delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
        } else {
          c += delta;
          delta -= k * c;
        }
      }
    } else {
      for (let f = 0; f < rampCount; f++) {
        const rampGain = 0.5 * (1.0 - c);
        const base = f * channels;
        for (let ch = 0; ch < channels; ch++) {
          output[base + ch] *= rampGain;
        }
        if (
          (f & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
          f + 1 < rampCount
        ) {
          const nextTheta = (startPos + f + 1) * step;
          c = Math.cos(nextTheta);
          delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
        } else {
          c += delta;
          delta -= k * c;
        }
      }
    }
  }

  /**
   * Zero-alloc in-place linear fade-in across `rampCount` frames starting at
   * `startPos` out of `total` frames.
   */
  function applyLinearFadeIn(output, channels, rampCount, startPos, total) {
    const invTotal = 1.0 / total;
    if (channels === 2) {
      for (let f = 0; f < rampCount; f++) {
        const rampGain = (startPos + f) * invTotal;
        const base = f * 2;
        output[base] *= rampGain;
        output[base + 1] *= rampGain;
      }
    } else {
      for (let f = 0; f < rampCount; f++) {
        const rampGain = (startPos + f) * invTotal;
        const base = f * channels;
        for (let ch = 0; ch < channels; ch++) {
          output[base + ch] *= rampGain;
        }
      }
    }
  }

  /**
   * Zero-alloc in-place half-cosine fade-out across `fadeFrames` starting at
   * frame `fadeStart`, terminating cleanly at exact 0.0 on the final frame.
   */
  function applyHalfCosineFadeOutInPlace(output, channels, fadeStart, fadeFrames) {
    const lastFade = fadeFrames - 1;
    if (lastFade > 0) {
      const step = Math.PI / fadeFrames;
      const halfStep = 0.5 * step;
      const s = Math.sin(halfStep);
      const k = 4.0 * s * s;
      let c = 1.0 - 0.5 * k;
      let delta = -0.5 * k - k * c;
      if (channels === 2) {
        for (let i = 0; i < lastFade; i++) {
          const rampGain = 0.5 * (1.0 + c);
          const base = (fadeStart + i) * 2;
          output[base] *= rampGain;
          output[base + 1] *= rampGain;
          if (
            (i & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
            i + 1 < lastFade
          ) {
            const nextTheta = (i + 2) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      } else {
        for (let i = 0; i < lastFade; i++) {
          const rampGain = 0.5 * (1.0 + c);
          const base = (fadeStart + i) * channels;
          for (let ch = 0; ch < channels; ch++) {
            output[base + ch] *= rampGain;
          }
          if (
            (i & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
            i + 1 < lastFade
          ) {
            const nextTheta = (i + 2) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      }
    }
    const endBase = (fadeStart + lastFade) * channels;
    for (let ch = 0; ch < channels; ch++) {
      output[endBase + ch] = 0.0;
    }
  }

  /**
   * Zero-alloc in-place linear fade-out across `fadeFrames` starting at `fadeStart`.
   */
  function applyLinearFadeOutInPlace(output, channels, fadeStart, fadeFrames) {
    const lastFade = fadeFrames - 1;
    const invFade = 1.0 / fadeFrames;
    if (channels === 2) {
      for (let i = 0; i < fadeFrames; i++) {
        const rampGain = i === lastFade ? 0.0 : (lastFade - i) * invFade;
        const base = (fadeStart + i) * 2;
        output[base] *= rampGain;
        output[base + 1] *= rampGain;
      }
    } else {
      for (let i = 0; i < fadeFrames; i++) {
        const rampGain = (lastFade - i) * invFade;
        const base = (fadeStart + i) * channels;
        for (let ch = 0; ch < channels; ch++) {
          output[base + ch] *= rampGain;
        }
      }
    }
  }

  /**
   * Zero-alloc half-cosine underrun tail fade-out from `lastFrame` toward 0.0
   * over `fadeFrames` starting at `outStartFrame`. Returns `true` when the fast
   * cosine recurrence ran (used to increment `fastCosineRamps` telemetry).
   */
  function applyHalfCosineTailFadeOut(
    output,
    channels,
    outStartFrame,
    fadeFrames,
    lastFrame,
    halfOnSingleFrame = true
  ) {
    const lastFade = fadeFrames - 1;
    if (fadeFrames === 1 && halfOnSingleFrame) {
      const base = outStartFrame * channels;
      for (let ch = 0; ch < channels; ch++) {
        output[base + ch] = lastFrame[ch] * 0.5;
      }
      return false;
    }
    if (lastFade > 0) {
      const step = Math.PI / fadeFrames;
      const halfStep = 0.5 * step;
      const s = Math.sin(halfStep);
      const k = 4.0 * s * s;
      let c = 1.0 - 0.5 * k;
      let delta = -0.5 * k - k * c;
      if (channels === 2) {
        const lastL = lastFrame[0];
        const lastR = lastFrame[1];
        for (let i = 0; i < lastFade; i++) {
          const rampGain = 0.5 * (1.0 + c);
          const base = (outStartFrame + i) * 2;
          output[base] = lastL * rampGain;
          output[base + 1] = lastR * rampGain;
          if (
            (i & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
            i + 1 < lastFade
          ) {
            const nextTheta = (i + 2) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      } else {
        for (let i = 0; i < lastFade; i++) {
          const rampGain = 0.5 * (1.0 + c);
          const base = (outStartFrame + i) * channels;
          for (let ch = 0; ch < channels; ch++) {
            output[base + ch] = lastFrame[ch] * rampGain;
          }
          if (
            (i & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK &&
            i + 1 < lastFade
          ) {
            const nextTheta = (i + 2) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      }
    }
    const endBase = (outStartFrame + lastFade) * channels;
    for (let ch = 0; ch < channels; ch++) {
      output[endBase + ch] = 0.0;
    }
    return true;
  }

  /**
   * Zero-alloc linear underrun tail fade-out from `lastFrame` toward 0.0.
   */
  function applyLinearTailFadeOut(
    output,
    channels,
    outStartFrame,
    fadeFrames,
    lastFrame,
    halfOnSingleFrame = true
  ) {
    if (fadeFrames === 1 && halfOnSingleFrame) {
      const base = outStartFrame * channels;
      for (let ch = 0; ch < channels; ch++) {
        output[base + ch] = lastFrame[ch] * 0.5;
      }
      return;
    }
    const lastFade = fadeFrames - 1;
    const invFade = 1.0 / fadeFrames;
    if (channels === 2) {
      const lastL = lastFrame[0];
      const lastR = lastFrame[1];
      for (let i = 0; i < fadeFrames; i++) {
        const rampGain = i === lastFade ? 0.0 : (lastFade - i) * invFade;
        const base = (outStartFrame + i) * 2;
        output[base] = lastL * rampGain;
        output[base + 1] = lastR * rampGain;
      }
    } else {
      for (let i = 0; i < fadeFrames; i++) {
        const rampGain = (lastFade - i) * invFade;
        const base = (outStartFrame + i) * channels;
        for (let ch = 0; ch < channels; ch++) {
          output[base + ch] = lastFrame[ch] * rampGain;
        }
      }
    }
  }

  /**
   * Zero-alloc half-cosine stereo crossfade blending `oldBuf` into `output` over
   * `xfFrames` stereo frames. Returns the updated peak amplitude (max of `peakLevel`
   * and blended output samples).
   */
  function applyHalfCosineStereoCrossfade(output, oldBuf, xfFrames, initialPeakLevel = 0.0) {
    let peakLevel = initialPeakLevel;
    const denom = xfFrames + 1;
    const step = Math.PI / denom;
    const halfStep = 0.5 * step;
    const s = Math.sin(halfStep);
    const k = 4.0 * s * s;
    let c = 1.0 - 0.5 * k;
    let delta = -0.5 * k - k * c;
    for (let f = 0; f < xfFrames; f++) {
      const wNew = 0.5 * (1.0 - c);
      const wOld = 1.0 - wNew;
      const base = f * 2;
      const l = oldBuf[base] * wOld + output[base] * wNew;
      const r = oldBuf[base + 1] * wOld + output[base + 1] * wNew;
      output[base] = l;
      output[base + 1] = r;
      const absL = l < 0 ? -l : l;
      const absR = r < 0 ? -r : r;
      if (absL > peakLevel) peakLevel = absL;
      if (absR > peakLevel) peakLevel = absR;
      if ((f & COS_RECURRENCE_RESYNC_MASK) === COS_RECURRENCE_RESYNC_MASK && f + 1 < xfFrames) {
        const nextTheta = (f + 2) * step;
        c = Math.cos(nextTheta);
        delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
      } else {
        c += delta;
        delta -= k * c;
      }
    }
    return peakLevel;
  }

  /**
   * W272-aligned zero-allocation in-place half-cosine gain ramp across `frameCount`
   * interleaved frames from `startGain` to `endGain`. Non-finite samples are sanitized to 0.0.
   *
   * @param {Float32Array|number[]} samples
   * @param {number} [channels=1]
   * @param {number} [frameCount]
   * @param {number} [startGain=1.0]
   * @param {number} [endGain=0.0]
   * @returns {Float32Array|number[]}
   */
  function applyFadeRamp(samples, channels = 1, frameCount, startGain = 1.0, endGain = 0.0) {
    if (!samples || typeof samples.length !== 'number') {
      throw new TypeError('applyFadeRamp requires a Float32Array or array-like sample buffer');
    }
    if (!Number.isInteger(channels) || channels <= 0) {
      throw new RangeError(`channels must be a positive integer, got ${channels}`);
    }
    const maxFrames = Math.floor(samples.length / channels);
    let n;
    if (frameCount === undefined || frameCount === null) {
      n = maxFrames;
    } else {
      if (typeof frameCount !== 'number' || !Number.isFinite(frameCount) || frameCount < 0) {
        throw new RangeError(`frameCount must be a non-negative finite number, got ${frameCount}`);
      }
      n = Math.floor(frameCount);
      if (n > maxFrames) n = maxFrames;
    }
    if (n <= 0) {
      return samples;
    }

    const g0 = typeof startGain === 'number' && Number.isFinite(startGain) ? startGain : 0.0;
    const g1 = typeof endGain === 'number' && Number.isFinite(endGain) ? endGain : 0.0;

    if (n === 1) {
      for (let c = 0; c < channels; c++) {
        const s = samples[c];
        samples[c] = g1 === 0.0 || s - s !== 0 ? 0.0 : s * g1;
      }
      return samples;
    }

    const gDiff = g1 - g0;
    const halfGDiff = 0.5 * gDiff;
    const lastIdx = n - 1;
    const step = Math.PI / lastIdx;
    const halfStep = 0.5 * step;
    const s = Math.sin(halfStep);
    const k = 4.0 * s * s;

    if (channels === 2) {
      // Exact start endpoint (f === 0 -> g0)
      if (g0 === 0.0) {
        samples[0] = 0.0;
        samples[1] = 0.0;
      } else {
        const s0 = samples[0];
        const s1 = samples[1];
        samples[0] = s0 - s0 !== 0 ? 0.0 : s0 * g0;
        samples[1] = s1 - s1 !== 0 ? 0.0 : s1 * g0;
      }
      // Interior frames (1 .. lastIdx - 1) using second-order cosine recurrence
      // c_{f+1} - 2*cos(step)*c_f + c_{f-1} = 0  <=>  c += delta; delta -= k * c
      // with periodic resync every 4096 frames for arbitrarily long ramps (< 1e-6 error).
      if (lastIdx > 1) {
        let c = 1.0 - 0.5 * k;
        let delta = -0.5 * k - k * c;
        for (let f = 1; f < lastIdx; f++) {
          const gain = g0 + halfGDiff * (1.0 - c);
          const base = f * 2;
          if (gain === 0.0) {
            samples[base] = 0.0;
            samples[base + 1] = 0.0;
          } else {
            const s0 = samples[base];
            const s1 = samples[base + 1];
            samples[base] = s0 - s0 !== 0 ? 0.0 : s0 * gain;
            samples[base + 1] = s1 - s1 !== 0 ? 0.0 : s1 * gain;
          }
          if ((f & COS_RECURRENCE_RESYNC_MASK) === 0 && f + 1 < lastIdx) {
            const nextTheta = (f + 1) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      }
      // Exact end endpoint (f === lastIdx -> g1)
      const endBase = lastIdx * 2;
      if (g1 === 0.0) {
        samples[endBase] = 0.0;
        samples[endBase + 1] = 0.0;
      } else {
        const s0 = samples[endBase];
        const s1 = samples[endBase + 1];
        samples[endBase] = s0 - s0 !== 0 ? 0.0 : s0 * g1;
        samples[endBase + 1] = s1 - s1 !== 0 ? 0.0 : s1 * g1;
      }
    } else if (channels === 1) {
      const startSample = samples[0];
      samples[0] = g0 === 0.0 || startSample - startSample !== 0 ? 0.0 : startSample * g0;
      if (lastIdx > 1) {
        let c = 1.0 - 0.5 * k;
        let delta = -0.5 * k - k * c;
        for (let f = 1; f < lastIdx; f++) {
          const gain = g0 + halfGDiff * (1.0 - c);
          const sv = samples[f];
          samples[f] = gain === 0.0 || sv - sv !== 0 ? 0.0 : sv * gain;
          if ((f & COS_RECURRENCE_RESYNC_MASK) === 0 && f + 1 < lastIdx) {
            const nextTheta = (f + 1) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      }
      const endSample = samples[lastIdx];
      samples[lastIdx] = g1 === 0.0 || endSample - endSample !== 0 ? 0.0 : endSample * g1;
    } else {
      if (g0 === 0.0) {
        for (let ch = 0; ch < channels; ch++) {
          samples[ch] = 0.0;
        }
      } else {
        for (let ch = 0; ch < channels; ch++) {
          const sv = samples[ch];
          samples[ch] = sv - sv !== 0 ? 0.0 : sv * g0;
        }
      }
      if (lastIdx > 1) {
        let c = 1.0 - 0.5 * k;
        let delta = -0.5 * k - k * c;
        for (let f = 1; f < lastIdx; f++) {
          const gain = g0 + halfGDiff * (1.0 - c);
          const base = f * channels;
          if (gain === 0.0) {
            for (let ch = 0; ch < channels; ch++) {
              samples[base + ch] = 0.0;
            }
          } else {
            for (let ch = 0; ch < channels; ch++) {
              const sv = samples[base + ch];
              samples[base + ch] = sv - sv !== 0 ? 0.0 : sv * gain;
            }
          }
          if ((f & COS_RECURRENCE_RESYNC_MASK) === 0 && f + 1 < lastIdx) {
            const nextTheta = (f + 1) * step;
            c = Math.cos(nextTheta);
            delta = -2.0 * Math.sin(nextTheta + halfStep) * s;
          } else {
            c += delta;
            delta -= k * c;
          }
        }
      }
      const endBase = lastIdx * channels;
      if (g1 === 0.0) {
        for (let ch = 0; ch < channels; ch++) {
          samples[endBase + ch] = 0.0;
        }
      } else {
        for (let ch = 0; ch < channels; ch++) {
          const sv = samples[endBase + ch];
          samples[endBase + ch] = sv - sv !== 0 ? 0.0 : sv * g1;
        }
      }
    }

    return samples;
  }

  /**
   * W272-aligned zero-allocation in-place non-finite sanitizer & smooth `tanh` soft-limiter.
   * Pass a reusable `outStats` object to avoid heap allocations on hot paths.
   *
   * @param {Float32Array|number[]} samples
   * @param {number} [count]
   * @param {number|object} [kneeOrOptions=DEFAULT_SOFT_CLIP_KNEE]
   * @param {{ softClippedSamples: number, nonFiniteSanitized: number }} [outStats]
   * @returns {{ softClippedSamples: number, nonFiniteSanitized: number }}
   */
  function sanitizeAndSoftLimitBuffer(
    samples,
    count,
    kneeOrOptions = DEFAULT_SOFT_CLIP_KNEE,
    outStats = null
  ) {
    if (!samples || typeof samples.length !== 'number') {
      throw new TypeError('sanitizeAndSoftLimitBuffer requires a Float32Array or array-like buffer');
    }

    let knee = DEFAULT_SOFT_CLIP_KNEE;
    let statsTarget = outStats;
    if (typeof kneeOrOptions === 'object' && kneeOrOptions !== null) {
      if (kneeOrOptions.knee !== undefined) {
        knee = kneeOrOptions.knee;
      } else if (kneeOrOptions.softLimitKnee !== undefined) {
        knee = kneeOrOptions.softLimitKnee;
      } else if (kneeOrOptions.limiterKnee !== undefined) {
        knee = kneeOrOptions.limiterKnee;
      }
      if (!statsTarget && kneeOrOptions.stats && typeof kneeOrOptions.stats === 'object') {
        statsTarget = kneeOrOptions.stats;
      } else if (
        !statsTarget &&
        kneeOrOptions.knee === undefined &&
        kneeOrOptions.softLimitKnee === undefined &&
        kneeOrOptions.limiterKnee === undefined
      ) {
        statsTarget = kneeOrOptions;
      }
    } else if (kneeOrOptions !== undefined) {
      knee = kneeOrOptions;
    }

    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee > 1.0) {
      throw new RangeError(`knee must be in [0, 1], got ${knee}`);
    }

    let n;
    if (count === undefined || count === null) {
      n = samples.length;
    } else {
      if (typeof count !== 'number' || !Number.isFinite(count) || count < 0) {
        throw new RangeError(`count must be a non-negative finite number, got ${count}`);
      }
      n = Math.floor(count);
      if (n > samples.length) n = samples.length;
    }

    const negKnee = -knee;
    const headroom = 1.0 - knee;
    let softClippedSamples = 0;
    let nonFiniteSanitized = 0;

    for (let i = 0; i < n; i++) {
      const s = samples[i];
      if (s - s !== 0) {
        samples[i] = 0.0;
        nonFiniteSanitized += 1;
      } else if (s > knee) {
        samples[i] = softLimitPositive(s, knee, headroom);
        softClippedSamples += 1;
      } else if (s < negKnee) {
        samples[i] = -softLimitPositive(-s, knee, headroom);
        softClippedSamples += 1;
      }
    }

    if (statsTarget) {
      statsTarget.softClippedSamples = (statsTarget.softClippedSamples || 0) + softClippedSamples;
      statsTarget.nonFiniteSanitized = (statsTarget.nonFiniteSanitized || 0) + nonFiniteSanitized;
      return statsTarget;
    }

    return { softClippedSamples, nonFiniteSanitized };
  }

  function validateDownmixGain(value, fallback, name) {
    if (value === undefined) {
      return fallback;
    }
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative finite number, got ${value}`);
    }
    return value;
  }

  /**
   * ITU-R BS.775 multi-channel (1, 2, 4, 5.1 [6ch], 7.1 [8ch]) to stereo downmix
   * with per-channel non-finite sanitization and smooth soft-clip peak limiting.
   *
   * @param {Float32Array|ArrayBuffer|SharedArrayBuffer|ArrayBufferView|number[]} samples
   * @param {number} channels Source channel count (1, 2, 4, 6, or 8).
   * @param {object} [options]
   * @returns {Float32Array} Interleaved stereo Float32Array.
   */
  function downmixToStereo(samples, channels, options = {}) {
    if (!Number.isInteger(channels) || !SUPPORTED_DOWNMIX_CHANNELS.includes(channels)) {
      throw new RangeError(
        `downmixToStereo channels must be one of ${SUPPORTED_DOWNMIX_CHANNELS.join(', ')}, got ${channels}`
      );
    }

    const opts = options && typeof options === 'object' ? options : {};
    const centerGain = validateDownmixGain(
      opts.centerGain !== undefined ? opts.centerGain : opts.centerWeight,
      ITU_BS775_CENTER_GAIN,
      'centerGain'
    );
    const surroundGain = validateDownmixGain(
      opts.surroundGain !== undefined ? opts.surroundGain : opts.surroundWeight,
      ITU_BS775_SURROUND_GAIN,
      'surroundGain'
    );
    const lfeGain = validateDownmixGain(
      opts.lfeGain !== undefined ? opts.lfeGain : opts.lfeWeight,
      ITU_BS775_LFE_GAIN,
      'lfeGain'
    );
    const softClip = opts.softClip !== undefined ? Boolean(opts.softClip) : true;
    const knee =
      opts.limiterKnee !== undefined
        ? opts.limiterKnee
        : opts.knee !== undefined
          ? opts.knee
          : DEFAULT_SOFT_CLIP_KNEE;
    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee > 1.0) {
      throw new RangeError(`limiterKnee must be in [0, 1], got ${knee}`);
    }

    let src;
    let nanSanitized = 0;
    if (samples instanceof Float32Array && !isSharedArrayBuffer(samples.buffer)) {
      if (isDetachedArrayBuffer(samples.buffer)) {
        throw new TypeError('PCM TypedArray backing ArrayBuffer is detached');
      }
      src = samples;
    } else {
      _INTERNAL_EXTRACT_OPTS.scratch = opts.scratch || null;
      const extracted = extractSafePcmSamples(samples, _INTERNAL_EXTRACT_OPTS);
      _INTERNAL_EXTRACT_OPTS.scratch = null;
      if (!extracted.ok) {
        const errMsg = extracted.error;
        _INTERNAL_EXTRACT_RESULT.pcm = null;
        throw new TypeError(errMsg);
      }
      src = extracted.pcm;
      nanSanitized += extracted.sanitizedSamples;
      _INTERNAL_EXTRACT_RESULT.pcm = null;
    }

    const frameCount = Math.floor(src.length / channels);
    const outSampleCount = frameCount * 2;
    let out;
    if (opts.output instanceof Float32Array && opts.output.length >= outSampleCount) {
      out =
        opts.output.length === outSampleCount
          ? opts.output
          : opts.output.subarray(0, outSampleCount);
    } else if (opts.scratch && typeof opts.scratch.acquireFloat32 === 'function') {
      out = opts.scratch.acquireFloat32('downmix', outSampleCount);
    } else {
      out = new Float32Array(outSampleCount);
    }
    let clipped = 0;
    let peak = 0.0;
    const negKnee = -knee;
    const headroom = 1.0 - knee;

    if (channels === 6) {
      // 5.1: FL, FR, FC, LFE, BL, BR
      for (let f = 0; f < frameCount; f++) {
        const base = f * 6;
        let fl = src[base];
        let fr = src[base + 1];
        let fc = src[base + 2];
        let lfe = src[base + 3];
        let bl = src[base + 4];
        let br = src[base + 5];

        if (fl - fl !== 0) { fl = 0.0; nanSanitized += 1; }
        if (fr - fr !== 0) { fr = 0.0; nanSanitized += 1; }
        if (fc - fc !== 0) { fc = 0.0; nanSanitized += 1; }
        if (lfe - lfe !== 0) { lfe = 0.0; nanSanitized += 1; }
        if (bl - bl !== 0) { bl = 0.0; nanSanitized += 1; }
        if (br - br !== 0) { br = 0.0; nanSanitized += 1; }

        let rawL = fl + fc * centerGain + bl * surroundGain + lfe * lfeGain;
        let rawR = fr + fc * centerGain + br * surroundGain + lfe * lfeGain;
        if (rawL - rawL !== 0) { rawL = 0.0; nanSanitized += 1; }
        if (rawR - rawR !== 0) { rawR = 0.0; nanSanitized += 1; }

        let outL;
        let outR;
        if (softClip) {
          if (rawL > knee) {
            clipped += 1;
            outL = softLimitPositive(rawL, knee, headroom);
          } else if (rawL < negKnee) {
            clipped += 1;
            outL = -softLimitPositive(-rawL, knee, headroom);
          } else {
            outL = rawL;
          }
          if (rawR > knee) {
            clipped += 1;
            outR = softLimitPositive(rawR, knee, headroom);
          } else if (rawR < negKnee) {
            clipped += 1;
            outR = -softLimitPositive(-rawR, knee, headroom);
          } else {
            outR = rawR;
          }
        } else {
          if (rawL > 1.0) { clipped += 1; outL = 1.0; }
          else if (rawL < -1.0) { clipped += 1; outL = -1.0; }
          else { outL = rawL; }
          if (rawR > 1.0) { clipped += 1; outR = 1.0; }
          else if (rawR < -1.0) { clipped += 1; outR = -1.0; }
          else { outR = rawR; }
        }

        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        const outIdx = f << 1;
        out[outIdx] = outL;
        out[outIdx + 1] = outR;
      }
    } else if (channels === 8) {
      // 7.1: FL, FR, FC, LFE, BL, BR, SL, SR
      for (let f = 0; f < frameCount; f++) {
        const base = f << 3;
        let fl = src[base];
        let fr = src[base + 1];
        let fc = src[base + 2];
        let lfe = src[base + 3];
        let bl = src[base + 4];
        let br = src[base + 5];
        let sl = src[base + 6];
        let sr = src[base + 7];

        if (fl - fl !== 0) { fl = 0.0; nanSanitized += 1; }
        if (fr - fr !== 0) { fr = 0.0; nanSanitized += 1; }
        if (fc - fc !== 0) { fc = 0.0; nanSanitized += 1; }
        if (lfe - lfe !== 0) { lfe = 0.0; nanSanitized += 1; }
        if (bl - bl !== 0) { bl = 0.0; nanSanitized += 1; }
        if (br - br !== 0) { br = 0.0; nanSanitized += 1; }
        if (sl - sl !== 0) { sl = 0.0; nanSanitized += 1; }
        if (sr - sr !== 0) { sr = 0.0; nanSanitized += 1; }

        let rawL = fl + fc * centerGain + (bl + sl) * surroundGain + lfe * lfeGain;
        let rawR = fr + fc * centerGain + (br + sr) * surroundGain + lfe * lfeGain;
        if (rawL - rawL !== 0) { rawL = 0.0; nanSanitized += 1; }
        if (rawR - rawR !== 0) { rawR = 0.0; nanSanitized += 1; }

        let outL;
        let outR;
        if (softClip) {
          if (rawL > knee) {
            clipped += 1;
            outL = softLimitPositive(rawL, knee, headroom);
          } else if (rawL < negKnee) {
            clipped += 1;
            outL = -softLimitPositive(-rawL, knee, headroom);
          } else {
            outL = rawL;
          }
          if (rawR > knee) {
            clipped += 1;
            outR = softLimitPositive(rawR, knee, headroom);
          } else if (rawR < negKnee) {
            clipped += 1;
            outR = -softLimitPositive(-rawR, knee, headroom);
          } else {
            outR = rawR;
          }
        } else {
          if (rawL > 1.0) { clipped += 1; outL = 1.0; }
          else if (rawL < -1.0) { clipped += 1; outL = -1.0; }
          else { outL = rawL; }
          if (rawR > 1.0) { clipped += 1; outR = 1.0; }
          else if (rawR < -1.0) { clipped += 1; outR = -1.0; }
          else { outR = rawR; }
        }

        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        const outIdx = f << 1;
        out[outIdx] = outL;
        out[outIdx + 1] = outR;
      }
    } else if (channels === 4) {
      // Quad: FL, FR, BL, BR
      for (let f = 0; f < frameCount; f++) {
        const base = f << 2;
        let fl = src[base];
        let fr = src[base + 1];
        let bl = src[base + 2];
        let br = src[base + 3];

        if (fl - fl !== 0) { fl = 0.0; nanSanitized += 1; }
        if (fr - fr !== 0) { fr = 0.0; nanSanitized += 1; }
        if (bl - bl !== 0) { bl = 0.0; nanSanitized += 1; }
        if (br - br !== 0) { br = 0.0; nanSanitized += 1; }

        let rawL = fl + bl * surroundGain;
        let rawR = fr + br * surroundGain;
        if (rawL - rawL !== 0) { rawL = 0.0; nanSanitized += 1; }
        if (rawR - rawR !== 0) { rawR = 0.0; nanSanitized += 1; }

        let outL;
        let outR;
        if (softClip) {
          if (rawL > knee) {
            clipped += 1;
            outL = softLimitPositive(rawL, knee, headroom);
          } else if (rawL < negKnee) {
            clipped += 1;
            outL = -softLimitPositive(-rawL, knee, headroom);
          } else {
            outL = rawL;
          }
          if (rawR > knee) {
            clipped += 1;
            outR = softLimitPositive(rawR, knee, headroom);
          } else if (rawR < negKnee) {
            clipped += 1;
            outR = -softLimitPositive(-rawR, knee, headroom);
          } else {
            outR = rawR;
          }
        } else {
          if (rawL > 1.0) { clipped += 1; outL = 1.0; }
          else if (rawL < -1.0) { clipped += 1; outL = -1.0; }
          else { outL = rawL; }
          if (rawR > 1.0) { clipped += 1; outR = 1.0; }
          else if (rawR < -1.0) { clipped += 1; outR = -1.0; }
          else { outR = rawR; }
        }

        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        const outIdx = f << 1;
        out[outIdx] = outL;
        out[outIdx + 1] = outR;
      }
    } else if (channels === 2) {
      for (let f = 0; f < frameCount; f++) {
        const base = f << 1;
        let rawL = src[base];
        let rawR = src[base + 1];
        if (rawL - rawL !== 0) { rawL = 0.0; nanSanitized += 1; }
        if (rawR - rawR !== 0) { rawR = 0.0; nanSanitized += 1; }

        let outL;
        let outR;
        if (softClip) {
          if (rawL > knee) {
            clipped += 1;
            outL = softLimitPositive(rawL, knee, headroom);
          } else if (rawL < negKnee) {
            clipped += 1;
            outL = -softLimitPositive(-rawL, knee, headroom);
          } else {
            outL = rawL;
          }
          if (rawR > knee) {
            clipped += 1;
            outR = softLimitPositive(rawR, knee, headroom);
          } else if (rawR < negKnee) {
            clipped += 1;
            outR = -softLimitPositive(-rawR, knee, headroom);
          } else {
            outR = rawR;
          }
        } else {
          if (rawL > 1.0) { clipped += 1; outL = 1.0; }
          else if (rawL < -1.0) { clipped += 1; outL = -1.0; }
          else { outL = rawL; }
          if (rawR > 1.0) { clipped += 1; outR = 1.0; }
          else if (rawR < -1.0) { clipped += 1; outR = -1.0; }
          else { outR = rawR; }
        }

        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        out[base] = outL;
        out[base + 1] = outR;
      }
    } else {
      // Mono -> Stereo
      for (let f = 0; f < frameCount; f++) {
        let m = src[f];
        if (m - m !== 0) { m = 0.0; nanSanitized += 1; }

        let outM;
        if (softClip) {
          if (m > knee) {
            clipped += 2;
            outM = softLimitPositive(m, knee, headroom);
          } else if (m < negKnee) {
            clipped += 2;
            outM = -softLimitPositive(-m, knee, headroom);
          } else {
            outM = m;
          }
        } else if (m > 1.0) {
          clipped += 2;
          outM = 1.0;
        } else if (m < -1.0) {
          clipped += 2;
          outM = -1.0;
        } else {
          outM = m;
        }

        const absM = outM < 0 ? -outM : outM;
        if (absM > peak) peak = absM;
        const outIdx = f << 1;
        out[outIdx] = outM;
        out[outIdx + 1] = outM;
      }
    }

    if (opts.stats && typeof opts.stats === 'object') {
      const dmFrames = channels > 2 ? frameCount : 0;
      opts.stats.downmixedFrames = (opts.stats.downmixedFrames || 0) + dmFrames;
      opts.stats.clippedSamples = (opts.stats.clippedSamples || 0) + clipped;
      opts.stats.nanSanitizedSamples = (opts.stats.nanSanitizedSamples || 0) + nanSanitized;
      opts.stats.peakLevel = Math.max(opts.stats.peakLevel || 0.0, peak);
    }

    return out;
  }

  function catmullRomBoundary(s0, s1, s2, atLast, i0, prevCount, prevFrames, src, ch, c, frac) {
    let sm = 0.0, hasSm = false;
    if (i0 >= 2) {
      const v = src[(i0 - 2) * ch + c];
      sm = v - v === 0 ? v : 0.0;
      hasSm = true;
    } else if (i0 === 1 && prevCount >= 1) {
      sm = prevFrames[ch + c]; hasSm = true;
    } else if (i0 === 0 && prevCount >= 2) {
      sm = prevFrames[c]; hasSm = true;
    }
    const hasSm2 = i0 >= 3;
    const rawSm2 = hasSm2 ? src[(i0 - 3) * ch + c] : 0.0;
    const sm2 = rawSm2 - rawSm2 === 0 ? rawSm2 : 0.0;
    const y2 = atLast
      ? hasSm2 ? 4.0 * s1 - 6.0 * s0 + 4.0 * sm - sm2 : hasSm ? 3.0 * s1 - 3.0 * s0 + sm : 2.0 * s1 - s0
      : s2;
    const y3 = hasSm2
      ? 5.0 * y2 - 10.0 * s1 + 10.0 * s0 - 5.0 * sm + sm2
      : hasSm ? 4.0 * y2 - 6.0 * s1 + 4.0 * s0 - sm : 3.0 * y2 - 3.0 * s1 + s0;
    return catmullRom(s0, s1, y2, y3, frac);
  }

  function resolveResampleOut(opts, sampleCount, returnBacking) {
    if (opts.output instanceof Float32Array && opts.output.length >= sampleCount) {
      return returnBacking || opts.output.length === sampleCount ? opts.output : opts.output.subarray(0, sampleCount);
    }
    if (opts.scratch) {
      if (returnBacking && typeof opts.scratch.acquireFloat32Backing === 'function') return opts.scratch.acquireFloat32Backing('resample', sampleCount);
      if (typeof opts.scratch.acquireFloat32 === 'function') return opts.scratch.acquireFloat32('resample', sampleCount);
    }
    return new Float32Array(sampleCount);
  }

  function saveResamplerCarryFrames(state, src, srcFrames, channels) {
    const needed = channels * 2;
    let prev = state.prevFrames;
    if (!(prev instanceof Float32Array) || prev.length < needed) {
      prev = new Float32Array(needed);
      state.prevFrames = prev;
      state.prevCount = 0;
    }
    const hadCarry = state.prevChannels === channels && state.prevCount > 0;
    if (srcFrames >= 2) {
      const b0 = (srcFrames - 2) * channels;
      const b1 = (srcFrames - 1) * channels;
      for (let c = 0; c < channels; c++) {
        const v0 = src[b0 + c], v1 = src[b1 + c];
        prev[c] = v0 - v0 === 0 ? v0 : 0.0;
        prev[channels + c] = v1 - v1 === 0 ? v1 : 0.0;
      }
      state.prevCount = 2;
    } else if (srcFrames === 1) {
      for (let c = 0; c < channels; c++) {
        if (hadCarry) prev[c] = prev[channels + c];
        const v1 = src[c];
        prev[channels + c] = v1 - v1 === 0 ? v1 : 0.0;
      }
      state.prevCount = hadCarry ? 2 : 1;
    }
    state.prevChannels = channels;
  }

  /**
   * Smooth 4-tap Catmull-Rom (cubic Hermite) PCM resampler with chunk-boundary
   * frame carry and safeguards for 44.1 kHz <-> 48 kHz and general Bink2 / XAudio2
   * sample-rate conversions. Zero allocations when `opts.scratch` and pre-allocated
   * `opts.state.prevFrames` are provided.
   *
   * @param {Float32Array|ArrayBuffer|SharedArrayBuffer|ArrayBufferView|number[]} samples
   * @param {number} channels Interleaved channel count (1..8).
   * @param {number} srcSampleRate Source sample rate in Hz.
   * @param {number} dstSampleRate Destination sample rate in Hz.
   * @param {object} [options]
   * @returns {Float32Array}
   */
  function resampleLinear(samples, channels, srcSampleRate, dstSampleRate, options = {}) {
    if (!Number.isInteger(channels) || channels < 1 || channels > MAX_CHANNELS) {
      throw new RangeError(
        `resampleLinear channels must be an integer in [1, ${MAX_CHANNELS}], got ${channels}`
      );
    }
    if (
      typeof srcSampleRate !== 'number' ||
      !Number.isFinite(srcSampleRate) ||
      srcSampleRate < MIN_SAMPLE_RATE ||
      srcSampleRate > MAX_SAMPLE_RATE
    ) {
      throw new RangeError(
        `srcSampleRate must be in [${MIN_SAMPLE_RATE}, ${MAX_SAMPLE_RATE}], got ${srcSampleRate}`
      );
    }
    if (
      typeof dstSampleRate !== 'number' ||
      !Number.isFinite(dstSampleRate) ||
      dstSampleRate < MIN_SAMPLE_RATE ||
      dstSampleRate > MAX_SAMPLE_RATE
    ) {
      throw new RangeError(
        `dstSampleRate must be in [${MIN_SAMPLE_RATE}, ${MAX_SAMPLE_RATE}], got ${dstSampleRate}`
      );
    }

    const ratio = dstSampleRate / srcSampleRate;
    if (
      !Number.isFinite(ratio) ||
      ratio <= 0 ||
      ratio > MAX_RESAMPLE_RATIO ||
      1.0 / ratio > MAX_RESAMPLE_RATIO
    ) {
      throw new RangeError(
        `Resample ratio (${srcSampleRate} -> ${dstSampleRate}) exceeds max guard (${MAX_RESAMPLE_RATIO}x)`
      );
    }

    const opts = options && typeof options === 'object' ? options : {};
    const maxOutputFrames =
      typeof opts.maxOutputFrames === 'number' &&
      Number.isFinite(opts.maxOutputFrames) &&
      opts.maxOutputFrames > 0
        ? Math.floor(opts.maxOutputFrames)
        : DEFAULT_MAX_RESAMPLE_FRAMES;
    const softClip = Boolean(opts.softClip);
    const knee =
      opts.limiterKnee !== undefined
        ? opts.limiterKnee
        : opts.knee !== undefined
          ? opts.knee
          : DEFAULT_SOFT_CLIP_KNEE;
    if (softClip && (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee > 1.0)) {
      throw new RangeError(`limiterKnee must be in [0, 1], got ${knee}`);
    }

    let src;
    let nanSanitized = 0;
    if (samples instanceof Float32Array && !isSharedArrayBuffer(samples.buffer)) {
      if (isDetachedArrayBuffer(samples.buffer)) {
        throw new TypeError('PCM TypedArray backing ArrayBuffer is detached');
      }
      src = samples;
    } else {
      _INTERNAL_EXTRACT_OPTS.scratch = opts.scratch || null;
      const extracted = extractSafePcmSamples(samples, _INTERNAL_EXTRACT_OPTS);
      _INTERNAL_EXTRACT_OPTS.scratch = null;
      if (!extracted.ok) {
        const errMsg = extracted.error;
        _INTERNAL_EXTRACT_RESULT.pcm = null;
        throw new TypeError(errMsg);
      }
      src = extracted.pcm;
      nanSanitized += extracted.sanitizedSamples;
      _INTERNAL_EXTRACT_RESULT.pcm = null;
    }

    const maxSrcFrames = Math.floor(src.length / channels);
    const srcFrames =
      opts.srcFrames !== undefined
        ? Math.min(sanitizeNonNegInt(opts.srcFrames, 0), maxSrcFrames)
        : maxSrcFrames;
    const statsObj = opts.stats && typeof opts.stats === 'object' ? opts.stats : null;
    if (srcFrames <= 0) {
      if (statsObj) statsObj.outputFrames = 0;
      return opts.returnBacking === true && opts.output instanceof Float32Array ? opts.output : EMPTY_FLOAT32;
    }

    const returnBacking = Boolean(opts.returnBacking);
    const state = opts.state && typeof opts.state === 'object' ? opts.state : null;
    const EPS = 1e-12;
    let clipped = 0;

    const prevFrames =
      state &&
      state.prevFrames instanceof Float32Array &&
      state.prevChannels === channels &&
      state.prevFrames.length >= channels * 2 &&
      state.prevCount > 0
        ? state.prevFrames
        : null;
    const prevCount = prevFrames ? (state.prevCount >= 2 ? 2 : 1) : 0;
    const minPhase = prevCount > 0 ? -1.0 : 0.0;

    let startPhase =
      state &&
      typeof state.phase === 'number' &&
      Number.isFinite(state.phase) &&
      state.phase >= minPhase - EPS
        ? state.phase
        : 0.0;
    if (startPhase < minPhase) {
      startPhase = minPhase;
    }

    if (srcSampleRate === dstSampleRate && Math.abs(startPhase) < EPS) {
      if (srcFrames > maxOutputFrames) {
        throw new RangeError(
          `Resampled output (${srcFrames} frames) exceeds maxOutputFrames (${maxOutputFrames})`
        );
      }
      const totalSamples = srcFrames * channels;
      const out = resolveResampleOut(opts, totalSamples, returnBacking);
      const negKnee = -knee;
      const headroom = 1.0 - knee;
      if (softClip) {
        for (let i = 0; i < totalSamples; i++) {
          let v = src[i];
          if (v - v !== 0) { v = 0.0; nanSanitized += 1; }
          else if (v > knee) { clipped += 1; v = softLimitPositive(v, knee, headroom); }
          else if (v < negKnee) { clipped += 1; v = -softLimitPositive(-v, knee, headroom); }
          out[i] = v;
        }
      } else {
        for (let i = 0; i < totalSamples; i++) {
          const v = src[i];
          if (v - v === 0) out[i] = v;
          else { out[i] = 0.0; nanSanitized += 1; }
        }
      }
      if (state) {
        saveResamplerCarryFrames(state, src, srcFrames, channels);
        state.phase = 0.0;
      }
      if (statsObj) {
        statsObj.outputFrames = srcFrames;
        statsObj.nanSanitizedSamples = (statsObj.nanSanitizedSamples || 0) + nanSanitized;
        statsObj.clippedSamples = (statsObj.clippedSamples || 0) + clipped;
      }
      return out;
    }

    const step = srcSampleRate / dstSampleRate;
    const lastFrame = srcFrames - 1;
    let outFrames;
    if (state !== null) {
      if (lastFrame - startPhase < -EPS) {
        saveResamplerCarryFrames(state, src, srcFrames, channels);
        const rem = startPhase - srcFrames;
        state.phase = Math.abs(rem) < EPS ? 0.0 : rem;
        if (statsObj) statsObj.outputFrames = 0;
        return EMPTY_FLOAT32;
      }
      outFrames = Math.floor((lastFrame - startPhase + EPS) / step) + 1;
    } else {
      if (srcFrames - startPhase <= EPS) {
        if (statsObj) statsObj.outputFrames = 0;
        return EMPTY_FLOAT32;
      }
      outFrames = Math.floor((srcFrames - startPhase - EPS) / step) + 1;
    }
    const targetOut =
      typeof opts.targetOutputFrames === 'number' &&
      Number.isFinite(opts.targetOutputFrames) &&
      opts.targetOutputFrames > 0
        ? Math.floor(opts.targetOutputFrames)
        : 0;
    if (targetOut > 0 && outFrames > targetOut) {
      outFrames = targetOut;
    }
    if (outFrames > maxOutputFrames) {
      throw new RangeError(
        `Resampled output (${outFrames} frames) exceeds maxOutputFrames (${maxOutputFrames})`
      );
    }

    const outSampleCount = outFrames * channels;
    const out = resolveResampleOut(opts, outSampleCount, returnBacking);
    const negKnee = -knee;
    const headroom = 1.0 - knee;

    if (channels === 2) {
      for (let f = 0; f < outFrames; f++) {
        const pos = startPhase + f * step;
        let i0 = Math.floor(pos);
        if (i0 < -1) i0 = -1;
        else if (i0 > lastFrame) i0 = lastFrame;
        if (i0 === -1 && prevCount < 1) i0 = 0;
        const frac = pos - i0;
        let l1, r1;
        if (i0 < 0) {
          l1 = prevFrames[2];
          r1 = prevFrames[3];
        } else {
          const b1 = i0 << 1;
          l1 = src[b1];
          r1 = src[b1 + 1];
          if (l1 - l1 !== 0) { l1 = 0.0; nanSanitized += 1; }
          if (r1 - r1 !== 0) { r1 = 0.0; nanSanitized += 1; }
        }
        let vL, vR;
        if (frac <= 0 || (i0 >= lastFrame && lastFrame < 1 && prevCount < 1)) {
          vL = l1; vR = r1;
        } else {
          let l0, r0, l2 = 0.0, r2 = 0.0, l3, r3;
          const atLast = i0 >= lastFrame;
          if (!atLast) {
            const b2 = (i0 + 1) << 1;
            l2 = src[b2]; r2 = src[b2 + 1];
            if (l2 - l2 !== 0) { l2 = 0.0; nanSanitized += 1; }
            if (r2 - r2 !== 0) { r2 = 0.0; nanSanitized += 1; }
          }
          if (i0 >= 1) {
            const b0 = (i0 - 1) << 1;
            l0 = src[b0]; r0 = src[b0 + 1];
            if (l0 - l0 !== 0) l0 = 0.0;
            if (r0 - r0 !== 0) r0 = 0.0;
          } else if (i0 === 0 && prevCount >= 1) { l0 = prevFrames[2]; r0 = prevFrames[3]; }
          else if (i0 === -1 && prevCount >= 2) { l0 = prevFrames[0]; r0 = prevFrames[1]; }
          else { l0 = 2.0 * l1 - l2; r0 = 2.0 * r1 - r2; }
          if (!atLast && i0 + 2 <= lastFrame) {
            const b3 = (i0 + 2) << 1;
            l3 = src[b3]; r3 = src[b3 + 1];
            if (l3 - l3 !== 0) l3 = 0.0;
            if (r3 - r3 !== 0) r3 = 0.0;
            vL = catmullRom(l0, l1, l2, l3, frac);
            vR = catmullRom(r0, r1, r2, r3, frac);
          } else {
            vL = catmullRomBoundary(l0, l1, l2, atLast, i0, prevCount, prevFrames, src, 2, 0, frac);
            vR = catmullRomBoundary(r0, r1, r2, atLast, i0, prevCount, prevFrames, src, 2, 1, frac);
          }
          if (vL - vL !== 0) { vL = 0.0; nanSanitized += 1; }
          if (vR - vR !== 0) { vR = 0.0; nanSanitized += 1; }
        }
        if (softClip) {
          if (vL > knee) { clipped += 1; vL = softLimitPositive(vL, knee, headroom); }
          else if (vL < negKnee) { clipped += 1; vL = -softLimitPositive(-vL, knee, headroom); }
          if (vR > knee) { clipped += 1; vR = softLimitPositive(vR, knee, headroom); }
          else if (vR < negKnee) { clipped += 1; vR = -softLimitPositive(-vR, knee, headroom); }
        }
        const outBase = f << 1;
        out[outBase] = vL;
        out[outBase + 1] = vR;
      }
    } else {
      for (let f = 0; f < outFrames; f++) {
        const pos = startPhase + f * step;
        let i0 = Math.floor(pos);
        if (i0 < -1) i0 = -1;
        else if (i0 > lastFrame) i0 = lastFrame;
        if (i0 === -1 && prevCount < 1) i0 = 0;
        const frac = pos - i0;
        const outBase = f * channels;
        const atLast = i0 >= lastFrame;
        const b1 = i0 >= 0 ? i0 * channels : 0;
        const b2 = (i0 + 1) * channels;
        const b0 = i0 >= 1 ? (i0 - 1) * channels : 0;
        const b3 = i0 + 2 <= lastFrame ? (i0 + 2) * channels : 0;
        for (let c = 0; c < channels; c++) {
          let s1 = i0 < 0 ? prevFrames[channels + c] : src[b1 + c];
          if (i0 >= 0 && s1 - s1 !== 0) { s1 = 0.0; nanSanitized += 1; }
          let val;
          if (frac <= 0 || (atLast && lastFrame < 1 && prevCount < 1)) {
            val = s1;
          } else {
            let s0, s2 = 0.0;
            if (!atLast) {
              s2 = src[b2 + c];
              if (s2 - s2 !== 0) { s2 = 0.0; nanSanitized += 1; }
            }
            if (i0 >= 1) {
              s0 = src[b0 + c];
              if (s0 - s0 !== 0) s0 = 0.0;
            } else if (i0 === 0 && prevCount >= 1) {
              s0 = prevFrames[channels + c];
            } else if (i0 === -1 && prevCount >= 2) {
              s0 = prevFrames[c];
            } else {
              s0 = 2.0 * s1 - s2;
            }
            if (!atLast && i0 + 2 <= lastFrame) {
              let s3 = src[b3 + c];
              if (s3 - s3 !== 0) s3 = 0.0;
              val = catmullRom(s0, s1, s2, s3, frac);
            } else {
              val = catmullRomBoundary(s0, s1, s2, atLast, i0, prevCount, prevFrames, src, channels, c, frac);
            }
            if (val - val !== 0) { val = 0.0; nanSanitized += 1; }
          }
          if (softClip) {
            if (val > knee) { clipped += 1; val = softLimitPositive(val, knee, headroom); }
            else if (val < negKnee) { clipped += 1; val = -softLimitPositive(-val, knee, headroom); }
          }
          out[outBase + c] = val;
        }
      }
    }

    if (state) {
      saveResamplerCarryFrames(state, src, srcFrames, channels);
      let nextPhase = startPhase + outFrames * step - srcFrames;
      if (!Number.isFinite(nextPhase) || Math.abs(nextPhase) < EPS) {
        nextPhase = 0.0;
      }
      state.phase = nextPhase;
    }

    if (statsObj) {
      statsObj.outputFrames = outFrames;
      statsObj.resampledFrames = (statsObj.resampledFrames || 0) + outFrames;
      statsObj.nanSanitizedSamples = (statsObj.nanSanitizedSamples || 0) + nanSanitized;
      statsObj.clippedSamples = (statsObj.clippedSamples || 0) + clipped;
    }

    return out;
  }

  const api = {
    DEFAULT_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    MAX_SAMPLE_RATE,
    DEFAULT_CHANNELS,
    MAX_CHANNELS,
    DEFAULT_MAX_PCM_BYTES,
    DEFAULT_DECLICK_FRAMES,
    MAX_DECLICK_FRAMES,
    DEFAULT_FADE_CURVE,
    EMPTY_FLOAT32,
    COS_RECURRENCE_RESYNC_MASK,
    MAX_SCRATCH_VIEW_CACHE,
    DEFAULT_SOFT_CLIP_KNEE,
    ITU_BS775_CENTER_GAIN,
    ITU_BS775_SURROUND_GAIN,
    ITU_BS775_LFE_GAIN,
    MAX_RESAMPLE_RATIO,
    DEFAULT_MAX_RESAMPLE_FRAMES,
    SUPPORTED_DOWNMIX_CHANNELS,
    clampVolume,
    sanitizeNonNegInt,
    sanitizePositiveInt,
    sanitizeDeclickFrames,
    sanitizeFadeCurve,
    sanitizeSampleRate,
    isSharedArrayBuffer,
    isDetachedArrayBuffer,
    clampSample,
    validateDownmixGain,
    deinterleavePcm,
    interleavePcm,
    PcmScratchPool,
    extractSafePcmSamples,
    extractPlanarPcmPayload,
    clonePcmForTransfer,
    toFloat32Array,
    softClipSample,
    applyFadeRamp,
    applyHalfCosineFadeIn,
    applyLinearFadeIn,
    applyHalfCosineFadeOutInPlace,
    applyLinearFadeOutInPlace,
    applyHalfCosineTailFadeOut,
    applyLinearTailFadeOut,
    applyHalfCosineStereoCrossfade,
    sanitizeAndSoftLimitBuffer,
    downmixToStereo,
    resampleLinear,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6AudioDspKernels = api;
  } else if (root && typeof root === 'object') {
    root.PlayGta6AudioDspKernels = api;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
