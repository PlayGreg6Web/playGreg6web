'use strict';

(function (root) {
  const DEFAULT_SAMPLE_RATE = 48000;
  const MIN_SAMPLE_RATE = 8000;
  const MAX_SAMPLE_RATE = 384000;
  const MAX_RESAMPLE_RATIO = 16;
  const DEFAULT_MAX_RESAMPLE_FRAMES = 524288;
  const DEFAULT_CHANNELS = 2;
  const DEFAULT_MAX_VOICES = 64;
  const MAX_VOICES_LIMIT = 4096;
  const DEFAULT_QUANTUM_FRAMES = 128;
  const DEFAULT_INITIAL_BUFFER_FRAMES = 1024;
  const DEFAULT_MAX_SCRATCH_FRAMES = 65536;
  const DEFAULT_GAIN_RAMP_FRAMES = 64;
  const DEFAULT_UNDERRUN_RAMP_FRAMES = 64;
  const DEFAULT_SOFT_CLIP_KNEE = 0.95;
  const DEFAULT_LIMITER_KNEE = DEFAULT_SOFT_CLIP_KNEE;
  const DEFAULT_SOFT_LIMIT_KNEE = 0.9;
  const DEFAULT_PEAK_LIMITER_KNEE = DEFAULT_SOFT_LIMIT_KNEE;
  const DEFAULT_PEAK_LIMITER_CEILING = 0.99;
  const DEFAULT_PEAK_LIMITER_ATTACK_MS = 0.5;
  const DEFAULT_PEAK_LIMITER_RELEASE_MS = 50.0;

  // ITU-R BS.775-3 multi-channel to stereo downmix weights (-3 dB center & surround, LFE omitted by default).
  const ITU_BS775_CENTER_GAIN = Math.SQRT1_2;
  const ITU_BS775_SURROUND_GAIN = Math.SQRT1_2;
  const ITU_BS775_LFE_GAIN = 0.0;
  const SUPPORTED_VOICE_CHANNELS = Object.freeze([1, 2, 4, 6, 8]);

  // Standard IMA / DVI ADPCM step-index adjustment table (16 4-bit nibble values).
  const IMA_INDEX_TABLE = Object.freeze([
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
  ]);

  // Standard IMA / DVI ADPCM 89-entry step-size quantization table.
  const IMA_STEP_TABLE = Object.freeze([
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
  ]);

  function clamp(value, min, max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
  }

  function sanitizeFiniteNonNeg(value) {
    return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0;
  }

  function sanitizeCount(value) {
    return typeof value === 'number' && Number.isFinite(value) && value > 0
      ? Math.floor(value)
      : 0;
  }

  function sanitizeUnitLevel(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return value > 1.0 ? 1.0 : value;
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
      void buf.byteLength;
      return false;
    } catch (_err) {
      return true;
    }
  }

  function toUint8Array(input) {
    if (input instanceof Uint8Array) {
      if (!isSharedArrayBuffer(input.buffer) && isDetachedArrayBuffer(input.buffer)) {
        throw new TypeError('Input TypedArray backing ArrayBuffer is detached');
      }
      return input;
    }
    if (input instanceof ArrayBuffer) {
      if (isDetachedArrayBuffer(input)) {
        throw new TypeError('Input ArrayBuffer is detached');
      }
      return new Uint8Array(input);
    }
    if (ArrayBuffer.isView(input)) {
      if (!isSharedArrayBuffer(input.buffer) && isDetachedArrayBuffer(input.buffer)) {
        throw new TypeError('Input TypedArray backing ArrayBuffer is detached');
      }
      return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    }
    if (Array.isArray(input)) {
      return Uint8Array.from(input);
    }
    throw new TypeError('Expected Uint8Array, ArrayBuffer, TypedArray, or number[]');
  }

  function toFloat32Samples(samples) {
    if (samples instanceof Float32Array) {
      if (!isSharedArrayBuffer(samples.buffer) && isDetachedArrayBuffer(samples.buffer)) {
        throw new TypeError('Voice Float32Array backing ArrayBuffer is detached');
      }
      return samples;
    }
    if (Array.isArray(samples)) {
      return Float32Array.from(samples);
    }
    if (samples instanceof ArrayBuffer) {
      if (isDetachedArrayBuffer(samples)) {
        throw new TypeError('Voice ArrayBuffer is detached');
      }
      return new Float32Array(samples);
    }
    if (ArrayBuffer.isView(samples)) {
      if (!isSharedArrayBuffer(samples.buffer) && isDetachedArrayBuffer(samples.buffer)) {
        throw new TypeError('Voice TypedArray backing ArrayBuffer is detached');
      }
      return new Float32Array(
        samples.buffer,
        samples.byteOffset,
        Math.floor(samples.byteLength / Float32Array.BYTES_PER_ELEMENT)
      );
    }
    throw new TypeError('Voice samples must be a Float32Array, TypedArray, ArrayBuffer, or number[]');
  }

  const INV_32768 = 1.0 / 32768.0;
  const COS_RECURRENCE_RESYNC_MASK = 4095;
  const MAX_SCRATCH_VIEW_CACHE = 16;

  /**
   * Decodes signed 16-bit little-endian PCM data into normalized Float32 samples in [-1, 1].
   *
   * @param {Int16Array|Uint8Array|ArrayBuffer|ArrayBufferView|number[]} bytesOrInt16
   * @param {number} [channels=1] Number of interleaved channels (used to align complete frames).
   * @returns {Float32Array}
   */
  function decodePcm16(bytesOrInt16, channels = 1) {
    if (!Number.isInteger(channels) || channels <= 0) {
      throw new RangeError(`channels must be a positive integer, got ${channels}`);
    }

    if (bytesOrInt16 instanceof Int16Array) {
      const sampleCount = Math.floor(bytesOrInt16.length / channels) * channels;
      const out = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        out[i] = bytesOrInt16[i] * INV_32768;
      }
      return out;
    }

    if (Array.isArray(bytesOrInt16)) {
      const sampleCount = Math.floor(bytesOrInt16.length / channels) * channels;
      const out = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        const clamped = clamp(bytesOrInt16[i] | 0, -32768, 32767);
        out[i] = clamped * INV_32768;
      }
      return out;
    }

    let bytes;
    if (bytesOrInt16 instanceof Uint8Array) {
      bytes = bytesOrInt16;
    } else if (bytesOrInt16 instanceof ArrayBuffer) {
      bytes = new Uint8Array(bytesOrInt16);
    } else if (ArrayBuffer.isView(bytesOrInt16)) {
      bytes = new Uint8Array(
        bytesOrInt16.buffer,
        bytesOrInt16.byteOffset,
        bytesOrInt16.byteLength
      );
    } else {
      throw new TypeError('decodePcm16 expects Int16Array, Uint8Array, ArrayBuffer, DataView, or number[]');
    }

    const totalSamples = bytes.byteLength >>> 1;
    const sampleCount = Math.floor(totalSamples / channels) * channels;
    const out = new Float32Array(sampleCount);
    for (let i = 0, off = 0; i < sampleCount; i++, off += 2) {
      const s = ((bytes[off] | (bytes[off + 1] << 8)) << 16) >> 16;
      out[i] = s * INV_32768;
    }
    return out;
  }

  /**
   * Decodes standard IMA / DVI ADPCM 4-bit compressed audio into normalized Float32 PCM in [-1, 1].
   *
   * Supports two layouts:
   * - Block-framed (`blockAlign > 0`, standard WAV / XAudio2 / AWC IMA-ADPCM):
   *   Each block begins with a 4-byte header per channel (`int16le predictor`,
   *   `uint8 stepIndex`, `uint8 reserved`). For mono, each remaining byte holds
   *   two 4-bit samples (low nibble first). For stereo/multi-channel, remaining
   *   data is interleaved in 4-byte (8-sample) words per channel.
   * - Raw stream (`blockAlign` omitted or 0):
   *   Headerless stream starting at predictor=0, stepIndex=0 per channel;
   *   low nibble then high nibble per byte, interleaved across channels.
   *
   * @param {Uint8Array|ArrayBuffer|ArrayBufferView|number[]} bytes
   * @param {number} [channels=1]
   * @param {number} [blockAlign=0]
   * @returns {Float32Array}
   */
  function decodeImaAdpcm(bytes, channels = 1, blockAlign = 0) {
    if (!Number.isInteger(channels) || channels <= 0) {
      throw new RangeError(`channels must be a positive integer, got ${channels}`);
    }
    if (blockAlign !== undefined && (!Number.isInteger(blockAlign) || blockAlign < 0)) {
      throw new RangeError(`blockAlign must be a non-negative integer, got ${blockAlign}`);
    }

    const data = toUint8Array(bytes);
    if (data.byteLength === 0) {
      return new Float32Array(0);
    }

    const scale = 1.0 / 32768.0;
    const stepTable = IMA_STEP_TABLE;
    const indexTable = IMA_INDEX_TABLE;

    // Mode 1: Block-framed IMA-ADPCM (WAV / XAudio2 / AWC block format).
    if (blockAlign > 0) {
      const headerBytes = 4 * channels;
      if (blockAlign < headerBytes) {
        throw new RangeError(
          `blockAlign (${blockAlign}) must be at least ${headerBytes} bytes for ${channels} channel(s)`
        );
      }

      const fullBlocks = Math.floor(data.byteLength / blockAlign);
      const remBytes = data.byteLength - fullBlocks * blockAlign;
      const chunkBytes = 4 * channels;
      const fullBlockPayload = blockAlign - headerBytes;
      const fullBlockFrames =
        channels === 1
          ? 1 + fullBlockPayload * 2
          : 1 + Math.floor(fullBlockPayload / chunkBytes) * 8;
      let totalFrames = fullBlocks * fullBlockFrames;
      if (remBytes >= headerBytes) {
        const tailPayload = remBytes - headerBytes;
        totalFrames +=
          channels === 1
            ? 1 + tailPayload * 2
            : 1 + Math.floor(tailPayload / chunkBytes) * 8;
      }

      const out = new Float32Array(totalFrames * channels);
      const predictors = channels > 1 ? new Int32Array(channels) : null;
      const stepIndices = channels > 1 ? new Int32Array(channels) : null;

      let outFrame = 0;
      for (let offset = 0; offset < data.byteLength; offset += blockAlign) {
        const blockLen =
          offset + blockAlign <= data.byteLength ? blockAlign : data.byteLength - offset;
        if (blockLen < headerBytes) {
          break;
        }

        let pos = offset + headerBytes;
        const blockEnd = offset + blockLen;

        if (channels === 1) {
          let pred = ((data[offset] | (data[offset + 1] << 8)) << 16) >> 16;
          let idx = data[offset + 2];
          if (idx > 88) idx = 88;
          out[outFrame++] = pred * scale;
          while (pos < blockEnd) {
            const byte = data[pos++];
            for (let half = 0; half < 2; half++) {
              const nib = half === 0 ? (byte & 0x0f) : (byte >>> 4);
              const step = stepTable[idx];
              let diff = step >> 3;
              if (nib & 1) diff += step >> 2;
              if (nib & 2) diff += step >> 1;
              if (nib & 4) diff += step;
              pred = (nib & 8) ? pred - diff : pred + diff;
              if (pred > 32767) pred = 32767; else if (pred < -32768) pred = -32768;
              idx += indexTable[nib];
              if (idx < 0) idx = 0; else if (idx > 88) idx = 88;
              out[outFrame++] = pred * scale;
            }
          }
        } else {
          for (let ch = 0; ch < channels; ch++) {
            const hdrOff = offset + (ch << 2);
            const pred = ((data[hdrOff] | (data[hdrOff + 1] << 8)) << 16) >> 16;
            let idx = data[hdrOff + 2];
            if (idx > 88) idx = 88;
            predictors[ch] = pred;
            stepIndices[ch] = idx;
            out[outFrame * channels + ch] = pred * scale;
          }
          outFrame += 1;

          while (pos + chunkBytes <= blockEnd) {
            for (let ch = 0; ch < channels; ch++) {
              let pred = predictors[ch], idx = stepIndices[ch];
              let outIdx = outFrame * channels + ch;
              for (let k = 0; k < 4; k++) {
                const byte = data[pos++];
                for (let half = 0; half < 2; half++) {
                  const nib = half === 0 ? (byte & 0x0f) : (byte >>> 4);
                  const step = stepTable[idx];
                  let diff = step >> 3;
                  if (nib & 1) diff += step >> 2;
                  if (nib & 2) diff += step >> 1;
                  if (nib & 4) diff += step;
                  pred = (nib & 8) ? pred - diff : pred + diff;
                  if (pred > 32767) pred = 32767; else if (pred < -32768) pred = -32768;
                  idx += indexTable[nib];
                  if (idx < 0) idx = 0; else if (idx > 88) idx = 88;
                  out[outIdx] = pred * scale;
                  outIdx += channels;
                }
              }
              predictors[ch] = pred;
              stepIndices[ch] = idx;
            }
            outFrame += 8;
          }
        }
      }

      return out;
    }

    // Mode 2: Raw headerless IMA-ADPCM stream (nibble-interleaved across channels).
    const totalNibbles = data.byteLength * 2;
    const totalFrames = Math.floor(totalNibbles / channels);
    const totalSamples = totalFrames * channels;
    const out = new Float32Array(totalSamples);

    if (channels === 1) {
      let pred = 0, idx = 0, sampleIdx = 0;
      for (let i = 0; i < data.byteLength && sampleIdx < totalSamples; i++) {
        const byte = data[i];
        for (let half = 0; half < 2 && sampleIdx < totalSamples; half++) {
          const nib = half === 0 ? (byte & 0x0f) : (byte >>> 4);
          const step = stepTable[idx];
          let diff = step >> 3;
          if (nib & 1) diff += step >> 2;
          if (nib & 2) diff += step >> 1;
          if (nib & 4) diff += step;
          pred = (nib & 8) ? pred - diff : pred + diff;
          if (pred > 32767) pred = 32767; else if (pred < -32768) pred = -32768;
          idx += indexTable[nib];
          if (idx < 0) idx = 0; else if (idx > 88) idx = 88;
          out[sampleIdx++] = pred * scale;
        }
      }
      return out;
    }

    if (channels === 2) {
      let p0 = 0, i0 = 0, p1 = 0, i1 = 0, sampleIdx = 0;
      for (let i = 0; i < data.byteLength && sampleIdx < totalSamples; i++) {
        const byte = data[i];
        let nib = byte & 0x0f, step = stepTable[i0], diff = step >> 3;
        if (nib & 1) diff += step >> 2;
        if (nib & 2) diff += step >> 1;
        if (nib & 4) diff += step;
        p0 = (nib & 8) ? p0 - diff : p0 + diff;
        if (p0 > 32767) p0 = 32767; else if (p0 < -32768) p0 = -32768;
        i0 += indexTable[nib];
        if (i0 < 0) i0 = 0; else if (i0 > 88) i0 = 88;
        out[sampleIdx++] = p0 * scale;

        nib = byte >>> 4; step = stepTable[i1]; diff = step >> 3;
        if (nib & 1) diff += step >> 2;
        if (nib & 2) diff += step >> 1;
        if (nib & 4) diff += step;
        p1 = (nib & 8) ? p1 - diff : p1 + diff;
        if (p1 > 32767) p1 = 32767; else if (p1 < -32768) p1 = -32768;
        i1 += indexTable[nib];
        if (i1 < 0) i1 = 0; else if (i1 > 88) i1 = 88;
        out[sampleIdx++] = p1 * scale;
      }
      return out;
    }

    const predictors = new Int32Array(channels);
    const stepIndices = new Int32Array(channels);
    let sampleIdx = 0, ch = 0;
    for (let i = 0; i < data.byteLength && sampleIdx < totalSamples; i++) {
      const byte = data[i];
      for (let half = 0; half < 2 && sampleIdx < totalSamples; half++) {
        const nib = half === 0 ? (byte & 0x0f) : (byte >>> 4);
        let idx = stepIndices[ch], pred = predictors[ch];
        const step = stepTable[idx];
        let diff = step >> 3;
        if (nib & 1) diff += step >> 2;
        if (nib & 2) diff += step >> 1;
        if (nib & 4) diff += step;
        pred = (nib & 8) ? pred - diff : pred + diff;
        if (pred > 32767) pred = 32767; else if (pred < -32768) pred = -32768;
        idx += indexTable[nib];
        if (idx < 0) idx = 0; else if (idx > 88) idx = 88;
        predictors[ch] = pred;
        stepIndices[ch] = idx;
        out[sampleIdx++] = pred * scale;
        if (++ch === channels) ch = 0;
      }
    }

    return out;
  }

  /**
   * Computes equal-power stereo panning gains for mono voices.
   * pan = -1 => (1, 0), pan = 0 => (sqrt(0.5), sqrt(0.5)), pan = +1 => (0, 1).
   */
  function computeMonoPanGains(pan) {
    const p = clamp(pan, -1.0, 1.0);
    if (p <= -1.0) return { left: 1.0, right: 0.0 };
    if (p >= 1.0) return { left: 0.0, right: 1.0 };
    if (p === 0.0) return { left: Math.SQRT1_2, right: Math.SQRT1_2 };
    const angle = (p + 1.0) * (Math.PI * 0.25);
    return {
      left: Math.cos(angle),
      right: Math.sin(angle),
    };
  }

  /**
   * Precomputes and stores scalar mono and stereo/surround equal-power pan
   * coefficients directly on a voice object so the hot mix loop performs
   * zero trigonometric calls and zero object allocations per quantum.
   */
  function updateVoicePanGains(voice) {
    const p = voice.pan;
    if (p <= -1.0) {
      voice.panL = 1.0;
      voice.panR = 0.0;
      voice.panLL = 1.0;
      voice.panLR = 1.0;
      voice.panRL = 0.0;
      voice.panRR = 0.0;
    } else if (p >= 1.0) {
      voice.panL = 0.0;
      voice.panR = 1.0;
      voice.panLL = 0.0;
      voice.panLR = 0.0;
      voice.panRL = 1.0;
      voice.panRR = 1.0;
    } else if (p === 0.0) {
      voice.panL = Math.SQRT1_2;
      voice.panR = Math.SQRT1_2;
      voice.panLL = 1.0;
      voice.panLR = 0.0;
      voice.panRL = 0.0;
      voice.panRR = 1.0;
    } else {
      const monoAngle = (p + 1.0) * (Math.PI * 0.25);
      voice.panL = Math.cos(monoAngle);
      voice.panR = Math.sin(monoAngle);
      if (p < 0.0) {
        const x = (p + 1.0) * (Math.PI * 0.5);
        voice.panLL = 1.0;
        voice.panLR = Math.cos(x);
        voice.panRL = 0.0;
        voice.panRR = Math.sin(x);
      } else {
        const x = p * (Math.PI * 0.5);
        voice.panLL = Math.cos(x);
        voice.panLR = 0.0;
        voice.panRL = Math.sin(x);
        voice.panRR = 1.0;
      }
    }
  }

  /**
   * Resolves a ramp specification (non-negative frame count or options object
   * with `rampFrames`, `frames`, `durationMs`, or `durationSec`) into an integer
   * frame count without allocating in the numeric fast path.
   */
  function resolveRampFrames(rampSpec, sampleRate, fallbackFrames) {
    if (rampSpec === undefined || rampSpec === null) {
      return fallbackFrames;
    }
    if (typeof rampSpec === 'number') {
      if (!Number.isFinite(rampSpec) || rampSpec < 0) {
        throw new RangeError(`rampFrames must be a non-negative finite number, got ${rampSpec}`);
      }
      return Math.floor(rampSpec);
    }
    if (typeof rampSpec === 'object') {
      if (rampSpec.rampFrames !== undefined) {
        const v = rampSpec.rampFrames;
        if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
          throw new RangeError(`rampFrames must be a non-negative finite number, got ${v}`);
        }
        return Math.floor(v);
      }
      if (rampSpec.frames !== undefined) {
        const v = rampSpec.frames;
        if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
          throw new RangeError(`frames must be a non-negative finite number, got ${v}`);
        }
        return Math.floor(v);
      }
      if (rampSpec.durationMs !== undefined) {
        const ms = rampSpec.durationMs;
        if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) {
          throw new RangeError(`durationMs must be a non-negative finite number, got ${ms}`);
        }
        return Math.round((ms / 1000.0) * sampleRate);
      }
      if (rampSpec.durationSec !== undefined) {
        const sec = rampSpec.durationSec;
        if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) {
          throw new RangeError(`durationSec must be a non-negative finite number, got ${sec}`);
        }
        return Math.round(sec * sampleRate);
      }
      return fallbackFrames;
    }
    throw new RangeError(`rampFrames must be a non-negative number or options object, got ${rampSpec}`);
  }

  /**
   * Smooth C1-continuous soft-clip limiter backed by Math.tanh.
   * Non-finite inputs (NaN / +-Infinity) are sanitized to 0.0.
   * Completely bit-exact for |x| <= knee and smoothly saturates toward +-1.0 beyond knee.
   *
   * @param {number} x Input sample value.
   * @param {number} [knee=0.95] Linear passthrough knee in [0, 1).
   * @returns {number} Finite sample strictly bounded inside [-1.0, 1.0].
   */
  function softClipSample(x, knee = DEFAULT_SOFT_CLIP_KNEE) {
    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= 1.0) {
      throw new RangeError(`knee must be in [0, 1), got ${knee}`);
    }
    if (!Number.isFinite(x)) {
      return 0.0;
    }
    const absX = Math.abs(x);
    if (absX <= knee) {
      return x;
    }
    const headroom = 1.0 - knee;
    const compressed = knee + headroom * Math.tanh((absX - knee) / headroom);
    const bounded = compressed > 1.0 ? 1.0 : compressed;
    return x < 0 ? -bounded : bounded;
  }

  /**
   * Sanitizes non-finite samples (`NaN` / `±Infinity`) to `0.0`, passes normal
   * audio `|x| <= knee` (default `0.9`) bit-exact linearly, and smoothly
   * soft-clips `|x| > knee` into `[-1.0, 1.0]` using a C1-continuous `tanh` knee.
   *
   * @param {number} x Input sample value.
   * @param {number} [knee=0.9] Linear passthrough threshold in `[0, 1)`.
   * @returns {number} Finite sample strictly bounded inside `[-1.0, 1.0]`.
   */
  function softLimitSample(x, knee = DEFAULT_SOFT_LIMIT_KNEE) {
    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= 1.0) {
      throw new RangeError(`knee must be in [0, 1), got ${knee}`);
    }
    if (typeof x !== 'number' || !Number.isFinite(x)) {
      return 0.0;
    }
    const absX = x < 0 ? -x : x;
    if (absX <= knee) {
      return x;
    }
    const headroom = 1.0 - knee;
    const compressed = knee + headroom * Math.tanh((absX - knee) / headroom);
    const bounded = compressed > 1.0 ? 1.0 : compressed;
    return x < 0 ? -bounded : bounded;
  }

  /**
   * Sanitizes non-finite samples to `0.0` and applies transparent `softLimitSample`
   * protection in place across `samples[0 .. count - 1]`.
   * Pass a reusable `outStats` object to avoid any heap allocation on hot paths.
   *
   * @param {Float32Array|number[]} samples
   * @param {number} [count] Number of samples to process (defaults to `samples.length`).
   * @param {number|object} [kneeOrOptions=0.9] Knee in `[0, 1)` or `{ knee, stats }`.
   * @param {{ softClippedSamples: number, nonFiniteSanitized: number }} [outStats]
   * @returns {{ softClippedSamples: number, nonFiniteSanitized: number }}
   */
  function sanitizeAndSoftLimitBuffer(samples, count, kneeOrOptions = DEFAULT_SOFT_LIMIT_KNEE, outStats = null) {
    if (!samples || typeof samples.length !== 'number') {
      throw new TypeError('sanitizeAndSoftLimitBuffer requires a Float32Array or array-like buffer');
    }

    let knee = DEFAULT_SOFT_LIMIT_KNEE;
    let statsTarget = outStats;
    if (typeof kneeOrOptions === 'object' && kneeOrOptions !== null) {
      if (kneeOrOptions.knee !== undefined) {
        knee = kneeOrOptions.knee;
      } else if (kneeOrOptions.softLimitKnee !== undefined) {
        knee = kneeOrOptions.softLimitKnee;
      }
      if (!statsTarget && kneeOrOptions.stats && typeof kneeOrOptions.stats === 'object') {
        statsTarget = kneeOrOptions.stats;
      } else if (
        !statsTarget &&
        kneeOrOptions.knee === undefined &&
        kneeOrOptions.softLimitKnee === undefined
      ) {
        statsTarget = kneeOrOptions;
      }
    } else if (kneeOrOptions !== undefined) {
      knee = kneeOrOptions;
    }

    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= 1.0) {
      throw new RangeError(`knee must be in [0, 1), got ${knee}`);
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
        const compressed = knee + headroom * Math.tanh((s - knee) / headroom);
        samples[i] = compressed > 1.0 ? 1.0 : compressed;
        softClippedSamples += 1;
      } else if (s < negKnee) {
        const compressed = knee + headroom * Math.tanh((-s - knee) / headroom);
        samples[i] = compressed > 1.0 ? -1.0 : -compressed;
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

  /**
   * Applies an in-place, zero-allocation half-cosine smooth gain ramp over
   * `frameCount` interleaved frames from `startGain` to `endGain`.
   *
   * @param {Float32Array|number[]} samples Interleaved PCM sample buffer modified in place.
   * @param {number} [channels=1] Number of interleaved channels (>= 1).
   * @param {number} [frameCount] Number of frames to ramp (clamped to buffer length).
   * @param {number} [startGain=1.0] Starting gain at frame 0.
   * @param {number} [endGain=0.0] Ending gain at frame `frameCount - 1`.
   * @returns {Float32Array|number[]} The mutated `samples` buffer.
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
    const sinHalf = Math.sin(0.5 * step);
    const k = 4.0 * sinHalf * sinHalf;
    let cosVal = 1.0;
    let cosDelta = -2.0 * sinHalf * sinHalf;

    if (channels === 2) {
      if (g0 === 0.0) {
        samples[0] = 0.0;
        samples[1] = 0.0;
      } else {
        const s0 = samples[0];
        const s1 = samples[1];
        samples[0] = s0 - s0 !== 0 ? 0.0 : s0 * g0;
        samples[1] = s1 - s1 !== 0 ? 0.0 : s1 * g0;
      }
      for (let f = 1; f < lastIdx; f++) {
        if ((f & COS_RECURRENCE_RESYNC_MASK) === 0) {
          cosVal = Math.cos(f * step);
          cosDelta = Math.cos((f + 1) * step) - cosVal;
        } else {
          cosVal += cosDelta;
          cosDelta -= k * cosVal;
        }
        const gain = g0 + halfGDiff * (1.0 - cosVal);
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
      }
      const lastBase = lastIdx * 2;
      if (g1 === 0.0) {
        samples[lastBase] = 0.0;
        samples[lastBase + 1] = 0.0;
      } else {
        const s0 = samples[lastBase];
        const s1 = samples[lastBase + 1];
        samples[lastBase] = s0 - s0 !== 0 ? 0.0 : s0 * g1;
        samples[lastBase + 1] = s1 - s1 !== 0 ? 0.0 : s1 * g1;
      }
    } else if (channels === 1) {
      const first = samples[0];
      samples[0] = g0 === 0.0 || first - first !== 0 ? 0.0 : first * g0;
      for (let f = 1; f < lastIdx; f++) {
        if ((f & COS_RECURRENCE_RESYNC_MASK) === 0) {
          cosVal = Math.cos(f * step);
          cosDelta = Math.cos((f + 1) * step) - cosVal;
        } else {
          cosVal += cosDelta;
          cosDelta -= k * cosVal;
        }
        const gain = g0 + halfGDiff * (1.0 - cosVal);
        const s = samples[f];
        samples[f] = gain === 0.0 || s - s !== 0 ? 0.0 : s * gain;
      }
      const last = samples[lastIdx];
      samples[lastIdx] = g1 === 0.0 || last - last !== 0 ? 0.0 : last * g1;
    } else {
      if (g0 === 0.0) {
        for (let c = 0; c < channels; c++) samples[c] = 0.0;
      } else {
        for (let c = 0; c < channels; c++) {
          const s = samples[c];
          samples[c] = s - s !== 0 ? 0.0 : s * g0;
        }
      }
      for (let f = 1; f < lastIdx; f++) {
        if ((f & COS_RECURRENCE_RESYNC_MASK) === 0) {
          cosVal = Math.cos(f * step);
          cosDelta = Math.cos((f + 1) * step) - cosVal;
        } else {
          cosVal += cosDelta;
          cosDelta -= k * cosVal;
        }
        const gain = g0 + halfGDiff * (1.0 - cosVal);
        const base = f * channels;
        if (gain === 0.0) {
          for (let c = 0; c < channels; c++) {
            samples[base + c] = 0.0;
          }
        } else {
          for (let c = 0; c < channels; c++) {
            const s = samples[base + c];
            samples[base + c] = s - s !== 0 ? 0.0 : s * gain;
          }
        }
      }
      const lastBase = lastIdx * channels;
      if (g1 === 0.0) {
        for (let c = 0; c < channels; c++) samples[lastBase + c] = 0.0;
      } else {
        for (let c = 0; c < channels; c++) {
          const s = samples[lastBase + c];
          samples[lastBase + c] = s - s !== 0 ? 0.0 : s * g1;
        }
      }
    }

    return samples;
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
   * Zero-allocation stereo-linked Soft-Knee Peak Limiter with fast attack,
   * smooth exponential release, C1-continuous tanh soft-knee ceiling guard,
   * and non-finite (NaN / +-Infinity) sample sanitization.
   *
   * Below `knee` (when envelope is released at 1.0), audio passes through
   * bit-exact with gain reduction === 1.0. Above `knee`, peaks are smoothly
   * attenuated toward `ceiling <= 1.0` without hard-clipping or square-wave
   * distortion, and gain releases smoothly back to 1.0 over `releaseMs`.
   */
  class SoftKneePeakLimiter {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const sampleRate =
        opts.sampleRate !== undefined ? opts.sampleRate : DEFAULT_SAMPLE_RATE;
      if (typeof sampleRate !== 'number' || !Number.isFinite(sampleRate) || sampleRate <= 0) {
        throw new RangeError(`sampleRate must be a positive finite number, got ${sampleRate}`);
      }

      const ceiling =
        opts.ceiling !== undefined ? opts.ceiling : DEFAULT_PEAK_LIMITER_CEILING;
      if (typeof ceiling !== 'number' || !Number.isFinite(ceiling) || ceiling <= 0 || ceiling > 1.0) {
        throw new RangeError(`ceiling must be in (0, 1.0], got ${ceiling}`);
      }

      const defaultKnee =
        DEFAULT_PEAK_LIMITER_KNEE < ceiling ? DEFAULT_PEAK_LIMITER_KNEE : ceiling * 0.9;
      const knee =
        opts.knee !== undefined
          ? opts.knee
          : opts.limiterKnee !== undefined
            ? opts.limiterKnee
            : defaultKnee;
      if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= ceiling) {
        throw new RangeError(`knee must be in [0, ceiling), got ${knee} (ceiling=${ceiling})`);
      }

      const attackMs =
        opts.attackMs !== undefined ? opts.attackMs : DEFAULT_PEAK_LIMITER_ATTACK_MS;
      if (typeof attackMs !== 'number' || !Number.isFinite(attackMs) || attackMs < 0) {
        throw new RangeError(`attackMs must be a non-negative finite number, got ${attackMs}`);
      }

      const releaseMs =
        opts.releaseMs !== undefined ? opts.releaseMs : DEFAULT_PEAK_LIMITER_RELEASE_MS;
      if (typeof releaseMs !== 'number' || !Number.isFinite(releaseMs) || releaseMs < 0) {
        throw new RangeError(`releaseMs must be a non-negative finite number, got ${releaseMs}`);
      }

      this.sampleRate = sampleRate;
      this.knee = knee;
      this.ceiling = ceiling;
      this.attackMs = attackMs;
      this.releaseMs = releaseMs;
      this._headroom = ceiling - knee;
      this._attackCoeff =
        attackMs > 0 ? Math.exp(-1.0 / ((attackMs / 1000.0) * sampleRate)) : 0.0;
      this._releaseCoeff =
        releaseMs > 0 ? Math.exp(-1.0 / ((releaseMs / 1000.0) * sampleRate)) : 0.0;

      // Envelope gain in (0, 1.0]; 1.0 === transparent bit-exact passthrough.
      this._gain = 1.0;
      this._minGain = 1.0;
      this._engagedCount = 0;
      this._clippedSamples = 0;
      this._nonFiniteSanitized = 0;
      this._peakOutputLevel = 0.0;
      this._frameOutL = 0.0;
      this._frameOutR = 0.0;
    }

    get currentGain() {
      return this._gain;
    }

    get gainReduction() {
      return this._minGain;
    }

    get engagedCount() {
      return this._engagedCount;
    }

    get nonFiniteSanitized() {
      return this._nonFiniteSanitized;
    }

    get clippedSamples() {
      return this._clippedSamples;
    }

    get peakOutputLevel() {
      return this._peakOutputLevel;
    }

    /**
     * Processes one stereo frame with zero heap allocations, storing outputs in
     * `this._frameOutL` and `this._frameOutR` and returning the applied gain in `(0, 1]`.
     *
     * @param {number} rawL
     * @param {number} rawR
     * @returns {number} Applied gain multiplier in `(0, 1.0]`.
     */
    processFrame(rawL, rawR) {
      let l = rawL;
      let r = rawR;
      if (l - l !== 0) {
        l = 0.0;
        this._nonFiniteSanitized += 1;
      }
      if (r - r !== 0) {
        r = 0.0;
        this._nonFiniteSanitized += 1;
      }

      const absL = l < 0 ? -l : l;
      const absR = r < 0 ? -r : r;
      const peak = absL > absR ? absL : absR;
      const knee = this.knee;
      const ceiling = this.ceiling;
      const headroom = this._headroom;

      let targetGain = 1.0;
      if (peak > knee) {
        const targetLevel = knee + headroom * Math.tanh((peak - knee) / headroom);
        const boundedLevel = targetLevel > ceiling ? ceiling : targetLevel;
        targetGain = boundedLevel / peak;
      }

      let g = this._gain;
      if (targetGain < g) {
        g =
          this._attackCoeff === 0.0
            ? targetGain
            : targetGain + this._attackCoeff * (g - targetGain);
        // Brickwall soft-knee catch: never allow non-zero attack to overshoot ceiling.
        if (peak > ceiling && peak * g > ceiling) {
          g = targetGain;
        }
      } else if (targetGain > g) {
        g =
          this._releaseCoeff === 0.0
            ? targetGain
            : targetGain + this._releaseCoeff * (g - targetGain);
        if (targetGain === 1.0 && 1.0 - g < 1e-6) {
          g = 1.0;
        }
      }
      if (g > 1.0) g = 1.0;
      else if (g <= 0.0 || g - g !== 0) g = 0.0;
      this._gain = g;

      let outL = g === 1.0 ? l : l * g;
      let outR = g === 1.0 ? r : r * g;
      if (outL - outL !== 0) outL = 0.0;
      if (outR - outR !== 0) outR = 0.0;

      if (g < 1.0 || peak > knee) {
        this._engagedCount += 1;
        if (g < this._minGain) {
          this._minGain = g;
        }
      }
      if (absL > knee) this._clippedSamples += 1;
      if (absR > knee) this._clippedSamples += 1;

      const oAbsL = outL < 0 ? -outL : outL;
      const oAbsR = outR < 0 ? -outR : outR;
      const outPeak = oAbsL > oAbsR ? oAbsL : oAbsR;
      if (outPeak > this._peakOutputLevel) {
        this._peakOutputLevel = outPeak;
      }

      this._frameOutL = outL;
      this._frameOutR = outR;
      return g;
    }

    /**
     * In-place, zero-allocation stereo interleaved limiting over `frameCount` frames.
     *
     * @param {Float32Array} interleavedStereo
     * @param {number} [frameCount]
     * @returns {number} Number of frames processed.
     */
    processInterleaved(interleavedStereo, frameCount) {
      if (!(interleavedStereo instanceof Float32Array)) {
        throw new TypeError('processInterleaved requires a Float32Array');
      }
      const maxFrames = interleavedStereo.length >>> 1;
      const frames =
        frameCount === undefined || frameCount === null ? maxFrames : frameCount;
      if (!Number.isInteger(frames) || frames < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frames}`);
      }
      if (interleavedStereo.length < frames * 2) {
        throw new RangeError(
          `interleavedStereo length (${interleavedStereo.length}) is smaller than required ${frames * 2} samples`
        );
      }
      if (frames === 0) {
        return 0;
      }
      const knee = this.knee;
      const ceiling = this.ceiling;
      const headroom = this._headroom;
      const attackCoeff = this._attackCoeff;
      const releaseCoeff = this._releaseCoeff;
      let g = this._gain;
      let minGain = this._minGain;
      let engagedCount = this._engagedCount;
      let clippedSamples = this._clippedSamples;
      let nonFiniteSanitized = this._nonFiniteSanitized;
      let peakOutputLevel = this._peakOutputLevel;
      let lastOutL = this._frameOutL;
      let lastOutR = this._frameOutR;

      for (let f = 0; f < frames; f++) {
        const base = f * 2;
        let l = interleavedStereo[base];
        let r = interleavedStereo[base + 1];
        if (l - l !== 0) {
          l = 0.0;
          nonFiniteSanitized += 1;
        }
        if (r - r !== 0) {
          r = 0.0;
          nonFiniteSanitized += 1;
        }

        const absL = l < 0 ? -l : l;
        const absR = r < 0 ? -r : r;
        const peak = absL > absR ? absL : absR;

        let targetGain = 1.0;
        if (peak > knee) {
          const targetLevel = knee + headroom * Math.tanh((peak - knee) / headroom);
          const boundedLevel = targetLevel > ceiling ? ceiling : targetLevel;
          targetGain = boundedLevel / peak;
        }

        if (targetGain < g) {
          g = attackCoeff === 0.0 ? targetGain : targetGain + attackCoeff * (g - targetGain);
          if (peak > ceiling && peak * g > ceiling) {
            g = targetGain;
          }
        } else if (targetGain > g) {
          g = releaseCoeff === 0.0 ? targetGain : targetGain + releaseCoeff * (g - targetGain);
          if (targetGain === 1.0 && 1.0 - g < 1e-6) {
            g = 1.0;
          }
        }
        if (g > 1.0) g = 1.0;
        else if (g <= 0.0 || g - g !== 0) g = 0.0;

        const outL = g === 1.0 ? l : l * g;
        const outR = g === 1.0 ? r : r * g;

        if (g < 1.0 || peak > knee) {
          engagedCount += 1;
          if (g < minGain) minGain = g;
        }
        if (absL > knee) clippedSamples += 1;
        if (absR > knee) clippedSamples += 1;

        const oAbsL = outL < 0 ? -outL : outL;
        const oAbsR = outR < 0 ? -outR : outR;
        const outPeak = oAbsL > oAbsR ? oAbsL : oAbsR;
        if (outPeak > peakOutputLevel) peakOutputLevel = outPeak;

        interleavedStereo[base] = outL;
        interleavedStereo[base + 1] = outR;
        lastOutL = outL;
        lastOutR = outR;
      }

      this._gain = g;
      this._minGain = minGain;
      this._engagedCount = engagedCount;
      this._clippedSamples = clippedSamples;
      this._nonFiniteSanitized = nonFiniteSanitized;
      this._peakOutputLevel = peakOutputLevel;
      this._frameOutL = lastOutL;
      this._frameOutR = lastOutR;
      return frames;
    }

    /**
     * In-place, zero-allocation stereo planar limiting over `frameCount` frames.
     *
     * @param {Float32Array} leftBuffer
     * @param {Float32Array} rightBuffer
     * @param {number} [frameCount]
     * @returns {number} Number of frames processed.
     */
    processPlanar(leftBuffer, rightBuffer, frameCount) {
      if (!(leftBuffer instanceof Float32Array) || !(rightBuffer instanceof Float32Array)) {
        throw new TypeError('processPlanar requires Float32Array left and right buffers');
      }
      const maxFrames =
        leftBuffer.length < rightBuffer.length ? leftBuffer.length : rightBuffer.length;
      const frames =
        frameCount === undefined || frameCount === null ? maxFrames : frameCount;
      if (!Number.isInteger(frames) || frames < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frames}`);
      }
      if (leftBuffer.length < frames || rightBuffer.length < frames) {
        throw new RangeError(
          `Planar buffers (${leftBuffer.length}, ${rightBuffer.length}) are smaller than required ${frames} frames`
        );
      }
      if (frames === 0) {
        return 0;
      }
      const knee = this.knee;
      const ceiling = this.ceiling;
      const headroom = this._headroom;
      const attackCoeff = this._attackCoeff;
      const releaseCoeff = this._releaseCoeff;
      let g = this._gain;
      let minGain = this._minGain;
      let engagedCount = this._engagedCount;
      let clippedSamples = this._clippedSamples;
      let nonFiniteSanitized = this._nonFiniteSanitized;
      let peakOutputLevel = this._peakOutputLevel;
      let lastOutL = this._frameOutL;
      let lastOutR = this._frameOutR;

      for (let f = 0; f < frames; f++) {
        let l = leftBuffer[f];
        let r = rightBuffer[f];
        if (l - l !== 0) {
          l = 0.0;
          nonFiniteSanitized += 1;
        }
        if (r - r !== 0) {
          r = 0.0;
          nonFiniteSanitized += 1;
        }

        const absL = l < 0 ? -l : l;
        const absR = r < 0 ? -r : r;
        const peak = absL > absR ? absL : absR;

        let targetGain = 1.0;
        if (peak > knee) {
          const targetLevel = knee + headroom * Math.tanh((peak - knee) / headroom);
          const boundedLevel = targetLevel > ceiling ? ceiling : targetLevel;
          targetGain = boundedLevel / peak;
        }

        if (targetGain < g) {
          g = attackCoeff === 0.0 ? targetGain : targetGain + attackCoeff * (g - targetGain);
          if (peak > ceiling && peak * g > ceiling) {
            g = targetGain;
          }
        } else if (targetGain > g) {
          g = releaseCoeff === 0.0 ? targetGain : targetGain + releaseCoeff * (g - targetGain);
          if (targetGain === 1.0 && 1.0 - g < 1e-6) {
            g = 1.0;
          }
        }
        if (g > 1.0) g = 1.0;
        else if (g <= 0.0 || g - g !== 0) g = 0.0;

        const outL = g === 1.0 ? l : l * g;
        const outR = g === 1.0 ? r : r * g;

        if (g < 1.0 || peak > knee) {
          engagedCount += 1;
          if (g < minGain) minGain = g;
        }
        if (absL > knee) clippedSamples += 1;
        if (absR > knee) clippedSamples += 1;

        const oAbsL = outL < 0 ? -outL : outL;
        const oAbsR = outR < 0 ? -outR : outR;
        const outPeak = oAbsL > oAbsR ? oAbsL : oAbsR;
        if (outPeak > peakOutputLevel) peakOutputLevel = outPeak;

        leftBuffer[f] = outL;
        rightBuffer[f] = outR;
        lastOutL = outL;
        lastOutR = outR;
      }

      this._gain = g;
      this._minGain = minGain;
      this._engagedCount = engagedCount;
      this._clippedSamples = clippedSamples;
      this._nonFiniteSanitized = nonFiniteSanitized;
      this._peakOutputLevel = peakOutputLevel;
      this._frameOutL = lastOutL;
      this._frameOutR = lastOutR;
      return frames;
    }

    resetStats() {
      this._minGain = this._gain;
      this._engagedCount = 0;
      this._clippedSamples = 0;
      this._nonFiniteSanitized = 0;
      this._peakOutputLevel = 0.0;
    }

    reset() {
      this._gain = 1.0;
      this._minGain = 1.0;
      this._engagedCount = 0;
      this._clippedSamples = 0;
      this._nonFiniteSanitized = 0;
      this._peakOutputLevel = 0.0;
      this._frameOutL = 0.0;
      this._frameOutR = 0.0;
    }

    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      target.sampleRate = this.sampleRate;
      target.knee = this.knee;
      target.ceiling = this.ceiling;
      target.attackMs = this.attackMs;
      target.releaseMs = this.releaseMs;
      target.currentGain = sanitizeUnitLevel(this._gain);
      target.peakLimiterGainReduction = sanitizeUnitLevel(this._minGain);
      target.peakLimiterEngagedCount = sanitizeCount(this._engagedCount);
      target.clippedSamples = sanitizeCount(this._clippedSamples);
      target.nonFiniteSanitized = sanitizeCount(this._nonFiniteSanitized);
      target.peakOutputLevel = sanitizeUnitLevel(this._peakOutputLevel);
      return target;
    }
  }

  /**
   * Zero-allocation multi-channel PCM (1, 2, 4, 5.1 [6ch], or 7.1 [8ch]) to
   * interleaved stereo Float32 downmix writing directly into caller-owned
   * `outStereo` (`outStereo.length >= frameCount * 2`), using ITU-R BS.775 weights:
   *   - 5.1 (FL, FR, FC, LFE, BL, BR):
   *       L = FL + 0.70710678 * FC + 0.70710678 * BL (+ lfeGain * LFE)
   *       R = FR + 0.70710678 * FC + 0.70710678 * BR (+ lfeGain * LFE)
   *   - 7.1 (FL, FR, FC, LFE, BL, BR, SL, SR):
   *       L = FL + 0.70710678 * FC + 0.70710678 * (BL + SL) (+ lfeGain * LFE)
   *       R = FR + 0.70710678 * FC + 0.70710678 * (BR + SR) (+ lfeGain * LFE)
   *
   * Sanitizes non-finite input samples per channel before summation and applies
   * soft-knee limiting (or an optional caller-supplied `SoftKneePeakLimiter`)
   * with zero per-call heap allocations when `samples` and `outStereo` are
   * pre-allocated `Float32Array` buffers.
   *
   * @param {Float32Array|ArrayBuffer|ArrayBufferView|number[]} samples
   * @param {number} channels Source interleaved channel count (1, 2, 4, 6, or 8).
   * @param {Float32Array} outStereo Pre-allocated destination stereo buffer.
   * @param {number} [frameCount] Number of frames to downmix (defaults to min available).
   * @param {object} [options]
   * @returns {number} Number of stereo frames written to `outStereo`.
   */
  function downmixToStereoInto(samples, channels, outStereo, frameCount, options) {
    if (!Number.isInteger(channels) || !SUPPORTED_VOICE_CHANNELS.includes(channels)) {
      throw new RangeError(
        `downmixToStereoInto channels must be one of ${SUPPORTED_VOICE_CHANNELS.join(', ')}, got ${channels}`
      );
    }
    if (!(outStereo instanceof Float32Array)) {
      throw new TypeError('downmixToStereoInto requires a Float32Array outStereo buffer');
    }

    const opts = options && typeof options === 'object' ? options : null;
    const centerGain = opts
      ? validateDownmixGain(
          opts.centerGain !== undefined ? opts.centerGain : opts.centerWeight,
          ITU_BS775_CENTER_GAIN,
          'centerGain'
        )
      : ITU_BS775_CENTER_GAIN;
    const surroundGain = opts
      ? validateDownmixGain(
          opts.surroundGain !== undefined ? opts.surroundGain : opts.surroundWeight,
          ITU_BS775_SURROUND_GAIN,
          'surroundGain'
        )
      : ITU_BS775_SURROUND_GAIN;
    const lfeGain = opts
      ? validateDownmixGain(
          opts.lfeGain !== undefined ? opts.lfeGain : opts.lfeWeight,
          ITU_BS775_LFE_GAIN,
          'lfeGain'
        )
      : ITU_BS775_LFE_GAIN;
    const softClip = opts && opts.softClip !== undefined ? Boolean(opts.softClip) : true;
    const limiter =
      opts && opts.limiter && typeof opts.limiter.processFrame === 'function'
        ? opts.limiter
        : null;
    const knee = opts
      ? opts.limiterKnee !== undefined
        ? opts.limiterKnee
        : opts.knee !== undefined
          ? opts.knee
          : DEFAULT_LIMITER_KNEE
      : DEFAULT_LIMITER_KNEE;
    if (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= 1.0) {
      throw new RangeError(`limiterKnee must be in [0, 1), got ${knee}`);
    }

    const src = samples instanceof Float32Array ? samples : toFloat32Samples(samples);
    const maxSrcFrames = Math.floor(src.length / channels);
    const maxOutFrames = outStereo.length >>> 1;

    let frames;
    if (frameCount === undefined || frameCount === null) {
      frames = maxSrcFrames < maxOutFrames ? maxSrcFrames : maxOutFrames;
    } else {
      if (!Number.isInteger(frameCount) || frameCount < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frameCount}`);
      }
      if (outStereo.length < frameCount * 2) {
        throw new RangeError(
          `outStereo length (${outStereo.length}) is smaller than required ${frameCount * 2} samples`
        );
      }
      frames = frameCount < maxSrcFrames ? frameCount : maxSrcFrames;
    }

    const negKnee = -knee;
    const headroom = 1.0 - knee;
    let nanSanitized = 0;
    let clipped = 0;
    let peak = 0.0;
    let minLimiterGain = 1.0;
    let limiterEngaged = 0;

    // Pass 1: hoist channel layout dispatch outside the frame loop and downmix
    // directly into `outStereo` (zero temporary buffers).
    if (channels === 6) {
      for (let f = 0, base = 0, outIdx = 0; f < frames; f++, base += 6, outIdx += 2) {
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
        outStereo[outIdx] = rawL;
        outStereo[outIdx + 1] = rawR;
      }
    } else if (channels === 8) {
      for (let f = 0, base = 0, outIdx = 0; f < frames; f++, base += 8, outIdx += 2) {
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
        outStereo[outIdx] = rawL;
        outStereo[outIdx + 1] = rawR;
      }
    } else if (channels === 4) {
      for (let f = 0, base = 0, outIdx = 0; f < frames; f++, base += 4, outIdx += 2) {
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
        outStereo[outIdx] = rawL;
        outStereo[outIdx + 1] = rawR;
      }
    } else if (channels === 2) {
      for (let f = 0, outIdx = 0; f < frames; f++, outIdx += 2) {
        let fl = src[outIdx];
        let fr = src[outIdx + 1];
        if (fl - fl !== 0) { fl = 0.0; nanSanitized += 1; }
        if (fr - fr !== 0) { fr = 0.0; nanSanitized += 1; }
        outStereo[outIdx] = fl;
        outStereo[outIdx + 1] = fr;
      }
    } else {
      for (let f = 0, outIdx = 0; f < frames; f++, outIdx += 2) {
        let m = src[f];
        if (m - m !== 0) { m = 0.0; nanSanitized += 1; }
        outStereo[outIdx] = m;
        outStereo[outIdx + 1] = m;
      }
    }

    // Pass 2: hoist limiter / soft-clip / hard-clip dispatch outside the loop.
    if (limiter) {
      const limKnee = limiter.knee;
      const negLimKnee = -limKnee;
      const limCeiling = limiter.ceiling;
      const limHeadroom = limiter._headroom;
      const attackCoeff = limiter._attackCoeff;
      const releaseCoeff = limiter._releaseCoeff;
      let g = limiter._gain;
      let limMinGain = limiter._minGain;
      let limEngaged = limiter._engagedCount;
      let limClipped = limiter._clippedSamples;
      let limPeakOut = limiter._peakOutputLevel;
      let lastOutL = limiter._frameOutL;
      let lastOutR = limiter._frameOutR;

      for (let f = 0, outIdx = 0; f < frames; f++, outIdx += 2) {
        const rawL = outStereo[outIdx];
        const rawR = outStereo[outIdx + 1];
        const absRawL = rawL < 0 ? -rawL : rawL;
        const absRawR = rawR < 0 ? -rawR : rawR;
        const framePeak = absRawL > absRawR ? absRawL : absRawR;

        let targetGain = 1.0;
        if (framePeak > limKnee) {
          const targetLevel = limKnee + limHeadroom * Math.tanh((framePeak - limKnee) / limHeadroom);
          const boundedLevel = targetLevel > limCeiling ? limCeiling : targetLevel;
          targetGain = boundedLevel / framePeak;
        }
        if (targetGain < g) {
          g = attackCoeff === 0.0 ? targetGain : targetGain + attackCoeff * (g - targetGain);
          if (framePeak > limCeiling && framePeak * g > limCeiling) {
            g = targetGain;
          }
        } else if (targetGain > g) {
          g = releaseCoeff === 0.0 ? targetGain : targetGain + releaseCoeff * (g - targetGain);
          if (targetGain === 1.0 && 1.0 - g < 1e-6) {
            g = 1.0;
          }
        }
        if (g > 1.0) g = 1.0;
        else if (g <= 0.0 || g - g !== 0) g = 0.0;

        const outL = g === 1.0 ? rawL : rawL * g;
        const outR = g === 1.0 ? rawR : rawR * g;

        if (g < 1.0 || framePeak > limKnee) {
          limEngaged += 1;
          if (g < limMinGain) limMinGain = g;
        }
        if (rawL > limKnee || rawL < negLimKnee) {
          clipped += 1;
          limClipped += 1;
        }
        if (rawR > limKnee || rawR < negLimKnee) {
          clipped += 1;
          limClipped += 1;
        }
        if (g < 1.0) {
          limiterEngaged += 1;
          if (g < minLimiterGain) minLimiterGain = g;
        }
        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        const outPeak = absL > absR ? absL : absR;
        if (outPeak > limPeakOut) limPeakOut = outPeak;
        if (outPeak > peak) peak = outPeak;
        outStereo[outIdx] = outL;
        outStereo[outIdx + 1] = outR;
        lastOutL = outL;
        lastOutR = outR;
      }

      limiter._gain = g;
      limiter._minGain = limMinGain;
      limiter._engagedCount = limEngaged;
      limiter._clippedSamples = limClipped;
      limiter._peakOutputLevel = limPeakOut;
      limiter._frameOutL = lastOutL;
      limiter._frameOutR = lastOutR;
    } else if (softClip) {
      for (let f = 0, outIdx = 0; f < frames; f++, outIdx += 2) {
        const rawL = outStereo[outIdx];
        const rawR = outStereo[outIdx + 1];
        let outL;
        let outR;
        let frameEngaged = false;
        if (rawL > knee) {
          clipped += 1;
          frameEngaged = true;
          const compressed = knee + headroom * Math.tanh((rawL - knee) / headroom);
          outL = compressed > 1.0 ? 1.0 : compressed;
          const gL = outL / rawL;
          if (gL < minLimiterGain) minLimiterGain = gL;
        } else if (rawL < negKnee) {
          clipped += 1;
          frameEngaged = true;
          const compressed = knee + headroom * Math.tanh((-rawL - knee) / headroom);
          outL = compressed > 1.0 ? -1.0 : -compressed;
          const gL = -outL / -rawL;
          if (gL < minLimiterGain) minLimiterGain = gL;
        } else {
          outL = rawL;
        }

        if (rawR > knee) {
          clipped += 1;
          frameEngaged = true;
          const compressed = knee + headroom * Math.tanh((rawR - knee) / headroom);
          outR = compressed > 1.0 ? 1.0 : compressed;
          const gR = outR / rawR;
          if (gR < minLimiterGain) minLimiterGain = gR;
        } else if (rawR < negKnee) {
          clipped += 1;
          frameEngaged = true;
          const compressed = knee + headroom * Math.tanh((-rawR - knee) / headroom);
          outR = compressed > 1.0 ? -1.0 : -compressed;
          const gR = -outR / -rawR;
          if (gR < minLimiterGain) minLimiterGain = gR;
        } else {
          outR = rawR;
        }

        if (frameEngaged) {
          limiterEngaged += 1;
        }
        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        outStereo[outIdx] = outL;
        outStereo[outIdx + 1] = outR;
      }
    } else {
      for (let f = 0, outIdx = 0; f < frames; f++, outIdx += 2) {
        const rawL = outStereo[outIdx];
        const rawR = outStereo[outIdx + 1];
        let outL;
        let outR;
        if (rawL > 1.0) { clipped += 1; outL = 1.0; }
        else if (rawL < -1.0) { clipped += 1; outL = -1.0; }
        else { outL = rawL; }

        if (rawR > 1.0) { clipped += 1; outR = 1.0; }
        else if (rawR < -1.0) { clipped += 1; outR = -1.0; }
        else { outR = rawR; }

        const absL = outL < 0 ? -outL : outL;
        const absR = outR < 0 ? -outR : outR;
        if (absL > peak) peak = absL;
        if (absR > peak) peak = absR;
        outStereo[outIdx] = outL;
        outStereo[outIdx + 1] = outR;
      }
    }

    if (opts && opts.stats && typeof opts.stats === 'object') {
      const dmFrames = channels > 2 ? frames : 0;
      opts.stats.downmixedFrames = (opts.stats.downmixedFrames || 0) + dmFrames;
      opts.stats.clippedSamples = (opts.stats.clippedSamples || 0) + clipped;
      opts.stats.nanSanitizedSamples = (opts.stats.nanSanitizedSamples || 0) + nanSanitized;
      opts.stats.peakLevel = Math.max(opts.stats.peakLevel || 0.0, peak);
      opts.stats.peakLimiterEngagedCount =
        (opts.stats.peakLimiterEngagedCount || 0) + limiterEngaged;
      const prevMin =
        typeof opts.stats.peakLimiterGainReduction === 'number' &&
        Number.isFinite(opts.stats.peakLimiterGainReduction)
          ? opts.stats.peakLimiterGainReduction
          : 1.0;
      opts.stats.peakLimiterGainReduction =
        minLimiterGain < prevMin ? minLimiterGain : prevMin;
    }

    return frames;
  }

  /**
   * Downmixes interleaved multi-channel PCM (1, 2, 4, 5.1 [6ch], or 7.1 [8ch])
   * into interleaved stereo Float32 PCM using ITU-R BS.775 weights.
   *
   * Pass `options.out` (pre-allocated `Float32Array` of length `>= frameCount * 2`)
   * and an optional reusable `options.stats` object for zero per-quantum heap
   * allocations.
   *
   * @param {Float32Array|ArrayBuffer|ArrayBufferView|number[]} samples
   * @param {number} channels Source interleaved channel count (1, 2, 4, 6, or 8).
   * @param {object} [options]
   * @returns {Float32Array} Interleaved stereo Float32Array (length = frameCount * 2).
   */
  function downmixToStereo(samples, channels, options = {}) {
    if (!Number.isInteger(channels) || !SUPPORTED_VOICE_CHANNELS.includes(channels)) {
      throw new RangeError(
        `downmixToStereo channels must be one of ${SUPPORTED_VOICE_CHANNELS.join(', ')}, got ${channels}`
      );
    }

    const opts = options && typeof options === 'object' ? options : {};
    const src = samples instanceof Float32Array ? samples : toFloat32Samples(samples);
    const frameCount = Math.floor(src.length / channels);
    const requiredSamples = frameCount * 2;

    let out;
    if (opts.out !== undefined && opts.out !== null) {
      if (!(opts.out instanceof Float32Array)) {
        throw new TypeError('downmixToStereo options.out must be a Float32Array');
      }
      if (opts.out.length < requiredSamples) {
        throw new RangeError(
          `downmixToStereo options.out length (${opts.out.length}) is smaller than required ${requiredSamples} samples`
        );
      }
      out = opts.out;
    } else {
      out = new Float32Array(requiredSamples);
    }

    downmixToStereoInto(src, channels, out, frameCount, opts);
    return out.length === requiredSamples ? out : out.subarray(0, requiredSamples);
  }

  /**
   * Smooth linear PCM resampler with safeguards for 44.1 kHz <-> 48 kHz and
   * general Xbox Series Bink2 / XAudio2 sample-rate conversions.
   *
   * Safeguards:
   * - Validates channel count, sample-rate range [8 kHz, 384 kHz], max conversion
   *   ratio (16x), and maximum output frame budget to prevent OOM allocations.
   * - Sanitizes non-finite input samples (NaN / +-Infinity) to 0.0 per channel
   *   before interpolation.
   * - Supports optional `options.state = { phase }` for drift-free fractional
   *   phase continuity across sequential audio chunks.
   *
   * @param {Float32Array|ArrayBuffer|ArrayBufferView|number[]} samples
   * @param {number} channels Interleaved channel count (1..8).
   * @param {number} srcSampleRate Source sample rate in Hz.
   * @param {number} dstSampleRate Destination sample rate in Hz.
   * @param {object} [options]
   * @returns {Float32Array}
   */
  function resampleLinear(samples, channels, srcSampleRate, dstSampleRate, options = {}) {
    if (!Number.isInteger(channels) || channels < 1 || channels > 8) {
      throw new RangeError(`resampleLinear channels must be an integer in [1, 8], got ${channels}`);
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
          : DEFAULT_LIMITER_KNEE;
    if (softClip && (typeof knee !== 'number' || !Number.isFinite(knee) || knee < 0 || knee >= 1.0)) {
      throw new RangeError(`limiterKnee must be in [0, 1), got ${knee}`);
    }

    const src = toFloat32Samples(samples);
    const srcFrames = Math.floor(src.length / channels);
    if (srcFrames <= 0) {
      return new Float32Array(0);
    }

    const state = opts.state && typeof opts.state === 'object' ? opts.state : null;
    const EPS = 1e-12;
    let nanSanitized = 0;
    let clipped = 0;

    // Fast same-rate passthrough when no fractional phase carry is active.
    const startPhase =
      state && typeof state.phase === 'number' && Number.isFinite(state.phase) && state.phase >= 0
        ? state.phase
        : 0.0;

    const negKnee = -knee;
    const headroom = 1.0 - knee;

    if (srcSampleRate === dstSampleRate && startPhase < EPS) {
      if (srcFrames > maxOutputFrames) {
        throw new RangeError(
          `Resampled output (${srcFrames} frames) exceeds maxOutputFrames (${maxOutputFrames})`
        );
      }
      const totalSamples = srcFrames * channels;
      let out;
      if (opts.out !== undefined && opts.out !== null) {
        if (!(opts.out instanceof Float32Array)) {
          throw new TypeError('resampleLinear options.out must be a Float32Array');
        }
        if (opts.out.length < totalSamples) {
          throw new RangeError(
            `resampleLinear options.out length (${opts.out.length}) is smaller than required ${totalSamples} samples`
          );
        }
        out = opts.out;
      } else {
        out = new Float32Array(totalSamples);
      }
      if (softClip) {
        for (let i = 0; i < totalSamples; i++) {
          let v = src[i];
          if (v - v !== 0) {
            v = 0.0;
            nanSanitized += 1;
          } else if (v > knee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((v - knee) / headroom);
            v = c > 1.0 ? 1.0 : c;
          } else if (v < negKnee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((-v - knee) / headroom);
            v = c > 1.0 ? -1.0 : -c;
          }
          out[i] = v;
        }
      } else {
        for (let i = 0; i < totalSamples; i++) {
          let v = src[i];
          if (v - v !== 0) {
            v = 0.0;
            nanSanitized += 1;
          }
          out[i] = v;
        }
      }
      if (state) {
        state.phase = 0.0;
      }
      if (opts.stats && typeof opts.stats === 'object') {
        opts.stats.nanSanitizedSamples = (opts.stats.nanSanitizedSamples || 0) + nanSanitized;
        opts.stats.clippedSamples = (opts.stats.clippedSamples || 0) + clipped;
      }
      return out.length === totalSamples ? out : out.subarray(0, totalSamples);
    }

    const step = srcSampleRate / dstSampleRate;
    if (srcFrames - startPhase <= EPS) {
      if (state) {
        const rem = startPhase - srcFrames;
        state.phase = rem > EPS ? rem : 0.0;
      }
      return new Float32Array(0);
    }

    const outFrames = Math.floor((srcFrames - startPhase - EPS) / step) + 1;
    if (outFrames > maxOutputFrames) {
      throw new RangeError(
        `Resampled output (${outFrames} frames) exceeds maxOutputFrames (${maxOutputFrames})`
      );
    }

    const outSamples = outFrames * channels;
    let out;
    if (opts.out !== undefined && opts.out !== null) {
      if (!(opts.out instanceof Float32Array)) {
        throw new TypeError('resampleLinear options.out must be a Float32Array');
      }
      if (opts.out.length < outSamples) {
        throw new RangeError(
          `resampleLinear options.out length (${opts.out.length}) is smaller than required ${outSamples} samples`
        );
      }
      out = opts.out;
    } else {
      out = new Float32Array(outSamples);
    }
    const lastFrame = srcFrames - 1;

    if (channels === 2) {
      if (softClip) {
        for (let f = 0; f < outFrames; f++) {
          const pos = startPhase + f * step;
          let i0 = Math.floor(pos);
          if (i0 < 0) i0 = 0;
          else if (i0 > lastFrame) i0 = lastFrame;
          const frac = pos - i0;
          const base0 = i0 * 2;
          const outBase = f * 2;

          let s0L = src[base0];
          let s0R = src[base0 + 1];
          if (s0L - s0L !== 0) { s0L = 0.0; nanSanitized += 1; }
          if (s0R - s0R !== 0) { s0R = 0.0; nanSanitized += 1; }

          let vL = s0L;
          let vR = s0R;
          if (frac > 0 && i0 < lastFrame) {
            const base1 = base0 + 2;
            let s1L = src[base1];
            let s1R = src[base1 + 1];
            if (s1L - s1L !== 0) { s1L = 0.0; nanSanitized += 1; }
            if (s1R - s1R !== 0) { s1R = 0.0; nanSanitized += 1; }
            vL = s0L + (s1L - s0L) * frac;
            vR = s0R + (s1R - s0R) * frac;
            if (vL - vL !== 0) { vL = 0.0; nanSanitized += 1; }
            if (vR - vR !== 0) { vR = 0.0; nanSanitized += 1; }
          }
          if (vL > knee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((vL - knee) / headroom);
            vL = c > 1.0 ? 1.0 : c;
          } else if (vL < negKnee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((-vL - knee) / headroom);
            vL = c > 1.0 ? -1.0 : -c;
          }
          if (vR > knee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((vR - knee) / headroom);
            vR = c > 1.0 ? 1.0 : c;
          } else if (vR < negKnee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((-vR - knee) / headroom);
            vR = c > 1.0 ? -1.0 : -c;
          }
          out[outBase] = vL;
          out[outBase + 1] = vR;
        }
      } else {
        for (let f = 0; f < outFrames; f++) {
          const pos = startPhase + f * step;
          let i0 = Math.floor(pos);
          if (i0 < 0) i0 = 0;
          else if (i0 > lastFrame) i0 = lastFrame;
          const frac = pos - i0;
          const base0 = i0 * 2;
          const outBase = f * 2;

          let s0L = src[base0];
          let s0R = src[base0 + 1];
          if (s0L - s0L !== 0) { s0L = 0.0; nanSanitized += 1; }
          if (s0R - s0R !== 0) { s0R = 0.0; nanSanitized += 1; }

          let vL = s0L;
          let vR = s0R;
          if (frac > 0 && i0 < lastFrame) {
            const base1 = base0 + 2;
            let s1L = src[base1];
            let s1R = src[base1 + 1];
            if (s1L - s1L !== 0) { s1L = 0.0; nanSanitized += 1; }
            if (s1R - s1R !== 0) { s1R = 0.0; nanSanitized += 1; }
            vL = s0L + (s1L - s0L) * frac;
            vR = s0R + (s1R - s0R) * frac;
            if (vL - vL !== 0) { vL = 0.0; nanSanitized += 1; }
            if (vR - vR !== 0) { vR = 0.0; nanSanitized += 1; }
          }
          out[outBase] = vL;
          out[outBase + 1] = vR;
        }
      }
    } else if (channels === 1) {
      if (softClip) {
        for (let f = 0; f < outFrames; f++) {
          const pos = startPhase + f * step;
          let i0 = Math.floor(pos);
          if (i0 < 0) i0 = 0;
          else if (i0 > lastFrame) i0 = lastFrame;
          const frac = pos - i0;

          let s0 = src[i0];
          if (s0 - s0 !== 0) { s0 = 0.0; nanSanitized += 1; }

          let val = s0;
          if (frac > 0 && i0 < lastFrame) {
            let s1 = src[i0 + 1];
            if (s1 - s1 !== 0) { s1 = 0.0; nanSanitized += 1; }
            val = s0 + (s1 - s0) * frac;
            if (val - val !== 0) { val = 0.0; nanSanitized += 1; }
          }
          if (val > knee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((val - knee) / headroom);
            val = c > 1.0 ? 1.0 : c;
          } else if (val < negKnee) {
            clipped += 1;
            const c = knee + headroom * Math.tanh((-val - knee) / headroom);
            val = c > 1.0 ? -1.0 : -c;
          }
          out[f] = val;
        }
      } else {
        for (let f = 0; f < outFrames; f++) {
          const pos = startPhase + f * step;
          let i0 = Math.floor(pos);
          if (i0 < 0) i0 = 0;
          else if (i0 > lastFrame) i0 = lastFrame;
          const frac = pos - i0;

          let s0 = src[i0];
          if (s0 - s0 !== 0) { s0 = 0.0; nanSanitized += 1; }

          let val = s0;
          if (frac > 0 && i0 < lastFrame) {
            let s1 = src[i0 + 1];
            if (s1 - s1 !== 0) { s1 = 0.0; nanSanitized += 1; }
            val = s0 + (s1 - s0) * frac;
            if (val - val !== 0) { val = 0.0; nanSanitized += 1; }
          }
          out[f] = val;
        }
      }
    } else {
      for (let f = 0; f < outFrames; f++) {
        const pos = startPhase + f * step;
        let i0 = Math.floor(pos);
        if (i0 < 0) i0 = 0;
        else if (i0 > lastFrame) i0 = lastFrame;
        const frac = pos - i0;
        const i1 = i0 < lastFrame ? i0 + 1 : lastFrame;
        const base0 = i0 * channels;
        const base1 = i1 * channels;
        const outBase = f * channels;

        for (let c = 0; c < channels; c++) {
          let s0 = src[base0 + c];
          if (s0 - s0 !== 0) {
            s0 = 0.0;
            nanSanitized += 1;
          }
          let val;
          if (frac <= 0 || i1 === i0) {
            val = s0;
          } else {
            let s1 = src[base1 + c];
            if (s1 - s1 !== 0) {
              s1 = 0.0;
              nanSanitized += 1;
            }
            val = s0 + (s1 - s0) * frac;
            if (val - val !== 0) {
              val = 0.0;
              nanSanitized += 1;
            }
          }
          if (softClip) {
            if (val > knee) {
              clipped += 1;
              const comp = knee + headroom * Math.tanh((val - knee) / headroom);
              val = comp > 1.0 ? 1.0 : comp;
            } else if (val < negKnee) {
              clipped += 1;
              const comp = knee + headroom * Math.tanh((-val - knee) / headroom);
              val = comp > 1.0 ? -1.0 : -comp;
            }
          }
          out[outBase + c] = val;
        }
      }
    }

    if (state) {
      let nextPhase = startPhase + outFrames * step - srcFrames;
      if (!Number.isFinite(nextPhase) || nextPhase < EPS) {
        nextPhase = 0.0;
      }
      state.phase = nextPhase;
    }

    if (opts.stats && typeof opts.stats === 'object') {
      opts.stats.resampledFrames = (opts.stats.resampledFrames || 0) + outFrames;
      opts.stats.nanSanitizedSamples = (opts.stats.nanSanitizedSamples || 0) + nanSanitized;
      opts.stats.clippedSamples = (opts.stats.clippedSamples || 0) + clipped;
    }

    return out.length === outSamples ? out : out.subarray(0, outSamples);
  }

  /**
   * Lock-free multi-voice stereo audio mixer with zero-allocation hot mix
   * passes backed by pre-allocated Float32Array accumulation buffers, smooth
   * per-voice & master gain ramping, equal-power panning, linear resampling,
   * seamless looping, non-finite sample sanitization, configurable soft-clip
   * tanh limiter, and direct SharedArrayBuffer AudioRingBuffer pumping.
   */
  class AudioMixer {
    constructor(options = {}) {
      const sampleRate =
        options.sampleRate !== undefined ? options.sampleRate : DEFAULT_SAMPLE_RATE;
      if (typeof sampleRate !== 'number' || !Number.isFinite(sampleRate) || sampleRate <= 0) {
        throw new RangeError(`sampleRate must be a positive finite number, got ${sampleRate}`);
      }

      const maxVoices =
        options.maxVoices !== undefined ? options.maxVoices : DEFAULT_MAX_VOICES;
      if (!Number.isInteger(maxVoices) || maxVoices <= 0 || maxVoices > MAX_VOICES_LIMIT) {
        throw new RangeError(
          `maxVoices must be a positive integer in [1, ${MAX_VOICES_LIMIT}], got ${maxVoices}`
        );
      }

      const voiceStealingOpt = options.voiceStealing;
      let voiceStealing = false;
      if (voiceStealingOpt === 'oldest' || voiceStealingOpt === 'quietest') {
        voiceStealing = voiceStealingOpt;
      } else if (voiceStealingOpt === true) {
        voiceStealing = 'oldest';
      }

      const masterGain =
        options.masterGain !== undefined
          ? options.masterGain
          : options.volume !== undefined
            ? options.volume
            : 1.0;
      if (typeof masterGain !== 'number' || !Number.isFinite(masterGain) || masterGain < 0) {
        throw new RangeError(`masterGain must be a non-negative finite number, got ${masterGain}`);
      }

      const muted = Boolean(options.muted);

      const softClip =
        options.softClip !== undefined ? Boolean(options.softClip) : true;

      const limiterKnee =
        options.limiterKnee !== undefined
          ? options.limiterKnee
          : options.softClipKnee !== undefined
            ? options.softClipKnee
            : options.softLimitKnee !== undefined
              ? options.softLimitKnee
              : DEFAULT_LIMITER_KNEE;
      if (
        typeof limiterKnee !== 'number' ||
        !Number.isFinite(limiterKnee) ||
        limiterKnee < 0 ||
        limiterKnee >= 1.0
      ) {
        throw new RangeError(`limiterKnee must be in [0, 1), got ${limiterKnee}`);
      }

      const initialBufferFrames =
        options.initialBufferFrames !== undefined
          ? options.initialBufferFrames
          : options.initialCapacityFrames !== undefined
            ? options.initialCapacityFrames
            : options.quantumFrames !== undefined
              ? options.quantumFrames
              : DEFAULT_INITIAL_BUFFER_FRAMES;
      if (!Number.isInteger(initialBufferFrames) || initialBufferFrames <= 0) {
        throw new RangeError(
          `initialBufferFrames must be a positive integer, got ${initialBufferFrames}`
        );
      }

      const defaultGainRampFrames =
        options.gainRampFrames !== undefined
          ? resolveRampFrames(options.gainRampFrames, sampleRate, 0)
          : options.rampFrames !== undefined
            ? resolveRampFrames(options.rampFrames, sampleRate, 0)
            : 0;

      const volumeRampFrames =
        options.volumeRampFrames !== undefined
          ? resolveRampFrames(options.volumeRampFrames, sampleRate, DEFAULT_GAIN_RAMP_FRAMES)
          : options.muteRampFrames !== undefined
            ? resolveRampFrames(options.muteRampFrames, sampleRate, DEFAULT_GAIN_RAMP_FRAMES)
            : defaultGainRampFrames > 0
              ? defaultGainRampFrames
              : DEFAULT_GAIN_RAMP_FRAMES;

      const underrunRampFrames =
        options.underrunRampFrames !== undefined
          ? resolveRampFrames(options.underrunRampFrames, sampleRate, DEFAULT_UNDERRUN_RAMP_FRAMES)
          : DEFAULT_UNDERRUN_RAMP_FRAMES;

      const reuseOutputBuffer = Boolean(options.reuseOutputBuffer);
      const initialEffectiveGain = muted ? 0.0 : masterGain;

      const peakLimiterOpt = options.peakLimiter;
      const hasEnvelopeLimiterOpts =
        peakLimiterOpt === true ||
        (peakLimiterOpt && typeof peakLimiterOpt === 'object') ||
        options.limiterCeiling !== undefined ||
        options.limiterAttackMs !== undefined ||
        options.limiterReleaseMs !== undefined;
      const peakLimiterEnabled = Boolean(softClip && hasEnvelopeLimiterOpts && peakLimiterOpt !== false);
      const peakLimiterCfg =
        peakLimiterOpt && typeof peakLimiterOpt === 'object' ? peakLimiterOpt : {};
      const resolvedLimiterCeiling =
        peakLimiterCfg.ceiling !== undefined
          ? peakLimiterCfg.ceiling
          : options.limiterCeiling !== undefined
            ? options.limiterCeiling
            : DEFAULT_PEAK_LIMITER_CEILING;
      const resolvedLimiterKnee =
        peakLimiterCfg.knee !== undefined
          ? peakLimiterCfg.knee
          : peakLimiterCfg.limiterKnee !== undefined
            ? peakLimiterCfg.limiterKnee
            : limiterKnee < resolvedLimiterCeiling
              ? limiterKnee
              : Math.min(DEFAULT_PEAK_LIMITER_KNEE, resolvedLimiterCeiling * 0.95);
      const resolvedLimiterAttackMs =
        peakLimiterCfg.attackMs !== undefined
          ? peakLimiterCfg.attackMs
          : options.limiterAttackMs !== undefined
            ? options.limiterAttackMs
            : DEFAULT_PEAK_LIMITER_ATTACK_MS;
      const resolvedLimiterReleaseMs =
        peakLimiterCfg.releaseMs !== undefined
          ? peakLimiterCfg.releaseMs
          : options.limiterReleaseMs !== undefined
            ? options.limiterReleaseMs
            : DEFAULT_PEAK_LIMITER_RELEASE_MS;

      const defaultMaxScratch =
        initialBufferFrames > DEFAULT_MAX_SCRATCH_FRAMES
          ? initialBufferFrames
          : DEFAULT_MAX_SCRATCH_FRAMES;
      const rawMaxScratch =
        options.maxScratchFrames !== undefined
          ? options.maxScratchFrames
          : defaultMaxScratch;
      if (
        !Number.isInteger(rawMaxScratch) ||
        rawMaxScratch < initialBufferFrames ||
        rawMaxScratch > DEFAULT_MAX_RESAMPLE_FRAMES
      ) {
        throw new RangeError(
          `maxScratchFrames must be an integer in [${initialBufferFrames}, ${DEFAULT_MAX_RESAMPLE_FRAMES}], got ${rawMaxScratch}`
        );
      }

      this.sampleRate = sampleRate;
      this.channels = DEFAULT_CHANNELS;
      this.maxVoices = maxVoices;
      this._voiceStealing = voiceStealing;
      this._maxScratchFrames = rawMaxScratch;
      this._muted = muted;
      this._masterGainUnmuted = masterGain;
      this._masterGain = initialEffectiveGain;
      this._masterGainTarget = initialEffectiveGain;
      this._masterGainRampRemaining = 0;
      this._masterGainRampStep = 0.0;
      this._defaultGainRampFrames = defaultGainRampFrames;
      this._volumeRampFrames = volumeRampFrames;
      this._underrunRampFrames = underrunRampFrames;
      this._reuseOutputBuffer = reuseOutputBuffer;
      this._softClip = softClip;
      this._limiterKnee = limiterKnee;
      this._peakLimiterEnabled = peakLimiterEnabled;
      this._peakLimiter = new SoftKneePeakLimiter({
        sampleRate,
        knee: resolvedLimiterKnee,
        ceiling: resolvedLimiterCeiling,
        attackMs: resolvedLimiterAttackMs,
        releaseMs: resolvedLimiterReleaseMs,
      });

      this._voices = new Map();
      this._voiceList = [];
      this._voicePool = [];
      this._finishedIds = [];
      this._nextVoiceId = 1;
      this._voicePoolReuses = 0;
      this._voicesStolen = 0;

      // Pre-allocated Float32Array stereo bus accumulation & scratch output buffers
      // so hot mix passes perform zero per-quantum heap allocations in steady state.
      const initialSamples = initialBufferFrames * DEFAULT_CHANNELS;
      this._mixScratch = new Float32Array(initialSamples);
      this._busLeftScratch = this._mixScratch.subarray(0, initialBufferFrames);
      this._busRightScratch = this._mixScratch.subarray(initialBufferFrames, initialSamples);
      this._outputScratch = new Float32Array(initialSamples);
      this._outputScratchView = this._outputScratch;
      this._outputScratchViewLen = initialSamples;
      this._outputScratchViewCache = Object.create(null);
      this._outputScratchViewCache[initialSamples] = this._outputScratch;
      this._outputScratchViewCacheSize = 1;
      this._monoScratch = new Float32Array(initialBufferFrames);
      this._monoScratchView = this._monoScratch;
      this._monoScratchViewLen = initialBufferFrames;
      this._monoScratchViewCache = Object.create(null);
      this._monoScratchViewCache[initialBufferFrames] = this._monoScratch;
      this._monoScratchViewCacheSize = 1;
      this._emptyFloat32 = new Float32Array(0);
      this._scratchReallocations = 0;

      // Per-quantum scalar scratch accumulators (zero heap objects per quantum).
      this._quantumSanitized = 0;
      this._quantumDownmixed = 0;
      this._quantumResampled = 0;
      this._quantumHadSignal = false;

      this._renderedFrames = 0;
      this._quantaMixed = 0;
      this._zeroAllocMixQuanta = 0;
      this._downmixedFrames = 0;
      this._resampledFrames = 0;
      this._ringUnderrunCount = 0;
      this._lastObservedRingUnderruns = 0;
      this._manualUnderrunQuanta = 0;
      this._underrunFadeOuts = 0;
      this._recoveryFadeIns = 0;
      this._resumeFadeIns = 0;
      this._recoveryFadeRemaining = 0;
      this._recoveryFadeTotal = 0;
      this._pumpRecoveryFadeRemaining = 0;
      this._pumpRecoveryFadeTotal = 0;
      this._underrunFadeOutPos = 0;
      this._underrunFadeOutTotal = 0;
      this._underrunFadeStartL = 0.0;
      this._underrunFadeStartR = 0.0;
      this._lastOutL = 0.0;
      this._lastOutR = 0.0;
      this._peakLeft = 0.0;
      this._peakRight = 0.0;
      this._peakOutputLevel = 0.0;
      this._peakLimiterGainReduction = 1.0;
      this._peakLimiterCurrentGain = 1.0;
      this._peakLimiterEngagedCount = 0;
      this._rmsLeftSumSq = 0.0;
      this._rmsRightSumSq = 0.0;
      this._rmsFrames = 0;
      this._clippedLeft = 0;
      this._clippedRight = 0;
      this._clippedSamples = 0;
      this._softClippedSamples = 0;
      this._sanitizedNonFiniteSamples = 0;
      this._gainRampsStarted = 0;
      this._activeVoicePeak = 0;
    }

    _ensureScratchCapacity(sampleCount) {
      if (sampleCount <= this._mixScratch.length) {
        return;
      }
      const maxSamples = this._maxScratchFrames * DEFAULT_CHANNELS;
      if (sampleCount > maxSamples) {
        throw new RangeError(
          `Mix scratch request (${sampleCount >>> 1} frames) exceeds maxScratchFrames (${this._maxScratchFrames})`
        );
      }
      let nextSamples =
        this._mixScratch.length > 0
          ? this._mixScratch.length
          : DEFAULT_QUANTUM_FRAMES * DEFAULT_CHANNELS;
      while (nextSamples < sampleCount && nextSamples < maxSamples) {
        nextSamples *= 2;
      }
      if (nextSamples > maxSamples) {
        nextSamples = maxSamples;
      }
      if (nextSamples < sampleCount) {
        nextSamples = sampleCount;
      }
      const nextFrames = nextSamples >>> 1;
      this._mixScratch = new Float32Array(nextSamples);
      this._busLeftScratch = this._mixScratch.subarray(0, nextFrames);
      this._busRightScratch = this._mixScratch.subarray(nextFrames, nextSamples);
      this._outputScratch = new Float32Array(nextSamples);
      this._outputScratchView = this._outputScratch;
      this._outputScratchViewLen = nextSamples;
      this._outputScratchViewCache = Object.create(null);
      this._outputScratchViewCache[nextSamples] = this._outputScratch;
      this._outputScratchViewCacheSize = 1;
      this._scratchReallocations += 1;
    }

    _ensureMonoScratchCapacity(frameCount) {
      if (frameCount <= this._monoScratch.length) {
        return;
      }
      const maxFrames = this._maxScratchFrames;
      if (frameCount > maxFrames) {
        throw new RangeError(
          `Mono scratch request (${frameCount} frames) exceeds maxScratchFrames (${maxFrames})`
        );
      }
      let nextFrames =
        this._monoScratch.length > 0 ? this._monoScratch.length : DEFAULT_QUANTUM_FRAMES;
      while (nextFrames < frameCount && nextFrames < maxFrames) {
        nextFrames *= 2;
      }
      if (nextFrames > maxFrames) {
        nextFrames = maxFrames;
      }
      if (nextFrames < frameCount) {
        nextFrames = frameCount;
      }
      this._monoScratch = new Float32Array(nextFrames);
      this._monoScratchView = this._monoScratch;
      this._monoScratchViewLen = nextFrames;
      this._monoScratchViewCache = Object.create(null);
      this._monoScratchViewCache[nextFrames] = this._monoScratch;
      this._monoScratchViewCacheSize = 1;
      this._scratchReallocations += 1;
    }

    _getScratchOutputView(sampleCount) {
      if (sampleCount === 0) {
        return this._emptyFloat32;
      }
      this._ensureScratchCapacity(sampleCount);
      if (
        this._outputScratchViewLen === sampleCount &&
        this._outputScratchView.buffer === this._outputScratch.buffer
      ) {
        return this._outputScratchView;
      }
      const cache = this._outputScratchViewCache;
      let view = cache[sampleCount];
      if (!view || view.buffer !== this._outputScratch.buffer) {
        view =
          sampleCount === this._outputScratch.length
            ? this._outputScratch
            : this._outputScratch.subarray(0, sampleCount);
        if (this._outputScratchViewCacheSize >= MAX_SCRATCH_VIEW_CACHE) {
          this._outputScratchViewCache = Object.create(null);
          this._outputScratchViewCacheSize = 0;
        }
        this._outputScratchViewCache[sampleCount] = view;
        this._outputScratchViewCacheSize += 1;
      }
      this._outputScratchView = view;
      this._outputScratchViewLen = sampleCount;
      return view;
    }

    _getMonoScratchView(frameCount) {
      if (frameCount === 0) {
        return this._emptyFloat32;
      }
      this._ensureMonoScratchCapacity(frameCount);
      if (
        this._monoScratchViewLen === frameCount &&
        this._monoScratchView.buffer === this._monoScratch.buffer
      ) {
        return this._monoScratchView;
      }
      const cache = this._monoScratchViewCache;
      let view = cache[frameCount];
      if (!view || view.buffer !== this._monoScratch.buffer) {
        view =
          frameCount === this._monoScratch.length
            ? this._monoScratch
            : this._monoScratch.subarray(0, frameCount);
        if (this._monoScratchViewCacheSize >= MAX_SCRATCH_VIEW_CACHE) {
          this._monoScratchViewCache = Object.create(null);
          this._monoScratchViewCacheSize = 0;
        }
        this._monoScratchViewCache[frameCount] = view;
        this._monoScratchViewCacheSize += 1;
      }
      this._monoScratchView = view;
      this._monoScratchViewLen = frameCount;
      return view;
    }

    _recycleVoice(voice) {
      if (!voice) return;
      voice.samples = null;
      voice.pendingAction = null;
      voice.stopped = true;
      voice.finished = true;
      if (this._voicePool.length < this.maxVoices) {
        this._voicePool.push(voice);
      }
    }

    _evictVoiceForStealing() {
      const list = this._voiceList;
      if (list.length === 0) {
        return false;
      }
      let victimIdx = -1;
      // Prefer already stopped or finished voices first.
      for (let i = 0; i < list.length; i++) {
        const v = list[i];
        if (v.stopped || v.finished) {
          victimIdx = i;
          break;
        }
      }
      if (victimIdx === -1) {
        if (this._voiceStealing === 'quietest') {
          let minGain = Infinity;
          for (let i = 0; i < list.length; i++) {
            const v = list[i];
            const eff = v.muted || v.paused ? 0.0 : v.currentGain;
            if (eff < minGain) {
              minGain = eff;
              victimIdx = i;
            }
          }
        } else {
          // 'oldest' (index 0 in FIFO voice list)
          victimIdx = 0;
        }
      }
      if (victimIdx < 0) {
        return false;
      }
      const victim = list[victimIdx];
      list.splice(victimIdx, 1);
      this._voices.delete(victim.id);
      this._recycleVoice(victim);
      this._voicesStolen += 1;
      return true;
    }

    _countActiveVoices() {
      let active = 0;
      const list = this._voiceList;
      for (let i = 0; i < list.length; i++) {
        const voice = list[i];
        if (!voice.stopped && !voice.finished) {
          active += 1;
        }
      }
      return active;
    }

    _updateActiveVoicePeak() {
      const active = this._countActiveVoices();
      if (active > this._activeVoicePeak) {
        this._activeVoicePeak = active;
      }
      return active;
    }

    get masterGain() {
      return this._masterGain;
    }

    get volume() {
      return this._masterGainUnmuted;
    }

    get muted() {
      return this._muted;
    }

    get effectiveGain() {
      return this._masterGain;
    }

    get peakLimiter() {
      return this._peakLimiter;
    }

    /**
     * Enables, disables, or reconfigures the integrated `SoftKneePeakLimiter`.
     *
     * @param {boolean|object} config
     * @returns {SoftKneePeakLimiter}
     */
    setPeakLimiter(config) {
      if (config === false) {
        this._peakLimiterEnabled = false;
        return this._peakLimiter;
      }
      if (config === true) {
        this._peakLimiterEnabled = true;
        return this._peakLimiter;
      }
      if (config && typeof config === 'object') {
        const enabled = config.enabled !== undefined ? Boolean(config.enabled) : true;
        const ceiling =
          config.ceiling !== undefined ? config.ceiling : this._peakLimiter.ceiling;
        const knee =
          config.knee !== undefined
            ? config.knee
            : config.limiterKnee !== undefined
              ? config.limiterKnee
              : Math.min(this._peakLimiter.knee, ceiling * 0.95);
        const attackMs =
          config.attackMs !== undefined ? config.attackMs : this._peakLimiter.attackMs;
        const releaseMs =
          config.releaseMs !== undefined ? config.releaseMs : this._peakLimiter.releaseMs;
        this._peakLimiter = new SoftKneePeakLimiter({
          sampleRate: this.sampleRate,
          knee,
          ceiling,
          attackMs,
          releaseMs,
        });
        this._peakLimiterEnabled = enabled;
        return this._peakLimiter;
      }
      throw new TypeError('setPeakLimiter expects a boolean or configuration object');
    }

    _scheduleMasterGainRamp(target, frames) {
      this._masterGainTarget = target;
      if (frames <= 0 || this._masterGain === target) {
        this._masterGain = target;
        this._masterGainRampRemaining = 0;
        this._masterGainRampStep = 0.0;
      } else {
        this._masterGainRampRemaining = frames;
        this._masterGainRampStep = (target - this._masterGain) / frames;
        this._gainRampsStarted += 1;
      }
    }

    setMasterGain(gain, rampFrames) {
      if (typeof gain !== 'number' || !Number.isFinite(gain)) {
        return this._masterGainTarget;
      }
      const target = gain < 0 ? 0.0 : gain;
      const frames = resolveRampFrames(
        rampFrames,
        this.sampleRate,
        this._defaultGainRampFrames
      );
      this._masterGainUnmuted = target;
      const effectiveTarget = this._muted ? 0.0 : target;
      this._scheduleMasterGainRamp(effectiveTarget, frames);
      return this._masterGainTarget;
    }

    /**
     * Smoothly ramps the master bus gain to `targetGain` over `rampFrames`
     * (defaults to `volumeRampFrames` / `DEFAULT_GAIN_RAMP_FRAMES`).
     *
     * @param {number} targetGain
     * @param {number|object} [rampFrames]
     * @returns {number}
     */
    rampMasterGain(targetGain, rampFrames) {
      const resolved = resolveRampFrames(
        rampFrames,
        this.sampleRate,
        this._volumeRampFrames
      );
      return this.setMasterGain(targetGain, resolved);
    }

    /**
     * Sets the logical master volume with smooth linear per-sample gain ramping
     * by default (`volumeRampFrames`, 64 frames @ 48 kHz) to prevent zipper noise
     * and clicks. Pass `rampFrames = 0` to snap immediately.
     *
     * @param {number} volume Non-negative finite volume multiplier.
     * @param {number|object} [rampFrames]
     * @returns {number} Updated logical master volume.
     */
    setVolume(volume, rampFrames) {
      if (typeof volume !== 'number' || !Number.isFinite(volume)) {
        return this._masterGainUnmuted;
      }
      const target = volume < 0 ? 0.0 : volume;
      const frames = resolveRampFrames(
        rampFrames,
        this.sampleRate,
        this._volumeRampFrames
      );
      this._masterGainUnmuted = target;
      if (!this._muted) {
        this._scheduleMasterGainRamp(target, frames);
      }
      return this._masterGainUnmuted;
    }

    /**
     * Mutes or unmutes the master bus using a smooth linear per-sample gain ramp
     * by default (`volumeRampFrames`, 64 frames @ 48 kHz) so toggling mute never
     * clicks or pops. Pass `rampFrames = 0` to snap immediately.
     *
     * @param {boolean} muted
     * @param {number|object} [rampFrames]
     * @returns {boolean} Updated mute state.
     */
    setMuted(muted, rampFrames) {
      const nextMuted = Boolean(muted);
      const frames = resolveRampFrames(
        rampFrames,
        this.sampleRate,
        this._volumeRampFrames
      );
      this._muted = nextMuted;
      const effectiveTarget = nextMuted ? 0.0 : this._masterGainUnmuted;
      this._scheduleMasterGainRamp(effectiveTarget, frames);
      return this._muted;
    }

    setMute(muted, rampFrames) {
      return this.setMuted(muted, rampFrames);
    }

    /**
     * Creates and starts a new mixer voice.
     *
     * @param {object} config
     * @param {Float32Array|ArrayBuffer|ArrayBufferView|number[]} config.samples
     * @param {number} [config.sampleRate]
     * @param {number} [config.channels=1] 1 (mono), 2 (stereo), 4 (quad), 6 (5.1), or 8 (7.1).
     * @param {number} [config.gain=1.0]
     * @param {number} [config.initialGain] Optional starting gain for fade-in ramps.
     * @param {number} [config.fadeInFrames=0] Optional fade-in ramp duration in output frames.
     * @param {number} [config.gainRampFrames] Optional default ramp duration for this voice.
     * @param {number} [config.pan=0.0] Equal-power pan in [-1, 1].
     * @param {boolean} [config.loop=false]
     * @param {number} [config.pitch=1.0] Playback rate multiplier (> 0).
     * @returns {number} Unique voice ID.
     */
    createVoice(config) {
      if (!config || typeof config !== 'object') {
        throw new TypeError('createVoice requires a configuration object');
      }
      if (this._voices.size >= this.maxVoices) {
        if (!this._voiceStealing || !this._evictVoiceForStealing()) {
          throw new RangeError(`Max voice limit (${this.maxVoices}) reached`);
        }
      }

      const samples = toFloat32Samples(config.samples);
      const sampleRate =
        config.sampleRate !== undefined ? config.sampleRate : this.sampleRate;
      if (typeof sampleRate !== 'number' || !Number.isFinite(sampleRate) || sampleRate <= 0) {
        throw new RangeError(`voice sampleRate must be positive, got ${sampleRate}`);
      }

      const channels = config.channels !== undefined ? config.channels : 1;
      if (!Number.isInteger(channels) || !SUPPORTED_VOICE_CHANNELS.includes(channels)) {
        throw new RangeError(
          `voice channels must be one of ${SUPPORTED_VOICE_CHANNELS.join(', ')}, got ${channels}`
        );
      }

      const centerGain = validateDownmixGain(
        config.centerGain !== undefined ? config.centerGain : config.centerWeight,
        ITU_BS775_CENTER_GAIN,
        'voice centerGain'
      );
      const surroundGain = validateDownmixGain(
        config.surroundGain !== undefined ? config.surroundGain : config.surroundWeight,
        ITU_BS775_SURROUND_GAIN,
        'voice surroundGain'
      );
      const lfeGain = validateDownmixGain(
        config.lfeGain !== undefined ? config.lfeGain : config.lfeWeight,
        ITU_BS775_LFE_GAIN,
        'voice lfeGain'
      );

      const gain =
        typeof config.gain === 'number' && Number.isFinite(config.gain)
          ? Math.max(0.0, config.gain)
          : 1.0;

      const voiceGainRampFrames =
        config.gainRampFrames !== undefined
          ? resolveRampFrames(config.gainRampFrames, this.sampleRate, 0)
          : null;

      const fadeInFrames =
        config.fadeInFrames !== undefined
          ? resolveRampFrames(config.fadeInFrames, this.sampleRate, 0)
          : 0;

      const explicitInitialGain =
        config.initialGain !== undefined
          ? config.initialGain
          : config.startGain;

      let startGain = gain;
      let initRampFrames = 0;
      if (
        typeof explicitInitialGain === 'number' &&
        Number.isFinite(explicitInitialGain)
      ) {
        startGain = Math.max(0.0, explicitInitialGain);
        if (fadeInFrames > 0) {
          initRampFrames = fadeInFrames;
        } else if (voiceGainRampFrames !== null && voiceGainRampFrames > 0) {
          initRampFrames = voiceGainRampFrames;
        } else if (this._defaultGainRampFrames > 0) {
          initRampFrames = this._defaultGainRampFrames;
        } else if (startGain !== gain) {
          initRampFrames = DEFAULT_GAIN_RAMP_FRAMES;
        }
      } else if (fadeInFrames > 0) {
        startGain = 0.0;
        initRampFrames = fadeInFrames;
      }

      const initRampRemaining = startGain !== gain && initRampFrames > 0 ? initRampFrames : 0;
      const initRampStep = initRampRemaining > 0 ? (gain - startGain) / initRampRemaining : 0.0;

      const pan =
        typeof config.pan === 'number' && Number.isFinite(config.pan)
          ? clamp(config.pan, -1.0, 1.0)
          : 0.0;

      const pitch =
        config.pitch !== undefined ? config.pitch : 1.0;
      if (typeof pitch !== 'number' || !Number.isFinite(pitch) || pitch <= 0) {
        throw new RangeError(`voice pitch must be a positive finite number, got ${pitch}`);
      }
      const stepCheck = (sampleRate * pitch) / this.sampleRate;
      if (!Number.isFinite(stepCheck) || stepCheck <= 0) {
        throw new RangeError(
          `voice resampling step is non-finite or non-positive (sampleRate=${sampleRate}, pitch=${pitch})`
        );
      }

      const loop = Boolean(config.loop);
      const voiceMuted = Boolean(config.muted);
      const frameCount = Math.floor(samples.length / channels);
      const voiceId = this._nextVoiceId++;

      const effectiveStartGain = voiceMuted ? 0.0 : startGain;
      const effectiveTargetGain = voiceMuted ? 0.0 : gain;
      const effectiveRampRemaining = voiceMuted ? 0 : initRampRemaining;
      const effectiveRampStep = voiceMuted ? 0.0 : initRampStep;

      let voice;
      if (this._voicePool.length > 0) {
        voice = this._voicePool.pop();
        voice.id = voiceId;
        voice.samples = samples;
        voice.frameCount = frameCount;
        voice.sampleRate = sampleRate;
        voice.channels = channels;
        voice.centerGain = centerGain;
        voice.surroundGain = surroundGain;
        voice.lfeGain = lfeGain;
        voice.gain = gain;
        voice.unmutedGain = gain;
        voice.muted = voiceMuted;
        voice.currentGain = effectiveStartGain;
        voice.targetGain = effectiveTargetGain;
        voice.gainRampRemaining = effectiveRampRemaining;
        voice.gainRampStep = effectiveRampStep;
        voice.gainRampFrames = voiceGainRampFrames;
        voice.pan = pan;
        voice.panL = Math.SQRT1_2;
        voice.panR = Math.SQRT1_2;
        voice.panLL = 1.0;
        voice.panLR = 0.0;
        voice.panRL = 0.0;
        voice.panRR = 1.0;
        voice.loop = loop;
        voice.pitch = pitch;
        voice.position = 0.0;
        voice.paused = false;
        voice.stopped = false;
        voice.finished = false;
        voice.pendingAction = null;
        this._voicePoolReuses += 1;
      } else {
        voice = {
          id: voiceId,
          samples,
          frameCount,
          sampleRate,
          channels,
          centerGain,
          surroundGain,
          lfeGain,
          gain,
          unmutedGain: gain,
          muted: voiceMuted,
          currentGain: effectiveStartGain,
          targetGain: effectiveTargetGain,
          gainRampRemaining: effectiveRampRemaining,
          gainRampStep: effectiveRampStep,
          gainRampFrames: voiceGainRampFrames,
          pan,
          panL: Math.SQRT1_2,
          panR: Math.SQRT1_2,
          panLL: 1.0,
          panLR: 0.0,
          panRL: 0.0,
          panRR: 1.0,
          loop,
          pitch,
          position: 0.0,
          paused: false,
          stopped: false,
          finished: false,
          pendingAction: null,
        };
      }
      updateVoicePanGains(voice);

      this._voices.set(voiceId, voice);
      this._voiceList.push(voice);

      this._updateActiveVoicePeak();
      return voiceId;
    }

    hasVoice(voiceId) {
      return this._voices.has(voiceId);
    }

    getVoiceGain(voiceId) {
      const voice = this._voices.get(voiceId);
      return voice ? voice.currentGain : null;
    }

    /**
     * Sets a voice's target gain with optional click-free linear ramping.
     *
     * @param {number} voiceId
     * @param {number} gain Non-negative target gain.
     * @param {number|object} [rampFrames] Optional ramp duration in output frames or `{ rampFrames | durationMs | durationSec }`.
     * @returns {boolean}
     */
    setVoiceGain(voiceId, gain, rampFrames) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      if (typeof gain !== 'number' || !Number.isFinite(gain)) {
        return false;
      }
      const target = gain < 0 ? 0.0 : gain;
      const defaultRamp =
        voice.gainRampFrames !== null
          ? voice.gainRampFrames
          : this._defaultGainRampFrames;
      const frames = resolveRampFrames(rampFrames, this.sampleRate, defaultRamp);

      voice.gain = target;
      voice.unmutedGain = target;
      if (voice.muted) {
        return true;
      }
      voice.targetGain = target;
      if (frames <= 0 || voice.currentGain === target) {
        voice.currentGain = target;
        voice.gainRampRemaining = 0;
        voice.gainRampStep = 0.0;
      } else {
        voice.gainRampRemaining = frames;
        voice.gainRampStep = (target - voice.currentGain) / frames;
        this._gainRampsStarted += 1;
      }
      return true;
    }

    /**
     * Smoothly mutes or unmutes a voice via linear per-sample gain ramping
     * (defaults to the voice's ramp length, mixer volumeRampFrames, or
     * `DEFAULT_GAIN_RAMP_FRAMES`). Pass `rampFrames = 0` to snap immediately.
     *
     * @param {number} voiceId
     * @param {boolean} muted
     * @param {number|object} [rampFrames]
     * @returns {boolean}
     */
    setVoiceMuted(voiceId, muted, rampFrames) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      const nextMuted = Boolean(muted);
      const fallback =
        voice.gainRampFrames !== null && voice.gainRampFrames > 0
          ? voice.gainRampFrames
          : this._volumeRampFrames;
      const frames = resolveRampFrames(rampFrames, this.sampleRate, fallback);

      voice.muted = nextMuted;
      const target = nextMuted ? 0.0 : voice.unmutedGain;
      voice.targetGain = target;
      if (frames <= 0 || voice.currentGain === target) {
        voice.currentGain = target;
        voice.gainRampRemaining = 0;
        voice.gainRampStep = 0.0;
      } else {
        voice.gainRampRemaining = frames;
        voice.gainRampStep = (target - voice.currentGain) / frames;
        this._gainRampsStarted += 1;
      }
      return true;
    }

    /**
     * Smoothly ramps a voice's gain from its current instantaneous gain to
     * `targetGain` over `rampFrames` output frames (defaults to voice/mixer
     * ramp length or `DEFAULT_GAIN_RAMP_FRAMES`).
     *
     * @param {number} voiceId
     * @param {number} targetGain
     * @param {number|object} [rampFrames]
     * @returns {boolean}
     */
    rampVoiceGain(voiceId, targetGain, rampFrames) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      const fallback =
        voice.gainRampFrames !== null && voice.gainRampFrames > 0
          ? voice.gainRampFrames
          : this._defaultGainRampFrames > 0
            ? this._defaultGainRampFrames
            : DEFAULT_GAIN_RAMP_FRAMES;
      const resolved = resolveRampFrames(rampFrames, this.sampleRate, fallback);
      return this.setVoiceGain(voiceId, targetGain, resolved);
    }

    setVoicePan(voiceId, pan) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      if (typeof pan !== 'number' || !Number.isFinite(pan)) {
        return false;
      }
      voice.pan = clamp(pan, -1.0, 1.0);
      updateVoicePanGains(voice);
      return true;
    }

    setVoicePitch(voiceId, pitch) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      if (typeof pitch !== 'number' || !Number.isFinite(pitch) || pitch <= 0) {
        throw new RangeError(`voice pitch must be a positive finite number, got ${pitch}`);
      }
      voice.pitch = pitch;
      return true;
    }

    pauseVoice(voiceId, rampFrames = 0) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      const frames = resolveRampFrames(rampFrames, this.sampleRate, 0);
      if (frames > 0 && !voice.paused && !voice.stopped && !voice.finished && voice.currentGain > 0.0) {
        voice.pendingAction = 'pause';
        voice.targetGain = 0.0;
        voice.gainRampRemaining = frames;
        voice.gainRampStep = (0.0 - voice.currentGain) / frames;
        this._gainRampsStarted += 1;
        return true;
      }
      voice.pendingAction = null;
      voice.paused = true;
      return true;
    }

    resumeVoice(voiceId, rampFrames = 0) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      const frames = resolveRampFrames(rampFrames, this.sampleRate, 0);
      const wasFadingOut = voice.pendingAction !== null || (voice.paused && voice.currentGain === 0.0 && !voice.muted && voice.unmutedGain > 0.0);
      voice.pendingAction = null;
      voice.paused = false;
      voice.stopped = false;
      voice.finished = false;
      const target = voice.muted ? 0.0 : voice.unmutedGain;
      if (frames > 0 && target !== voice.currentGain) {
        voice.targetGain = target;
        voice.gainRampRemaining = frames;
        voice.gainRampStep = (target - voice.currentGain) / frames;
        this._gainRampsStarted += 1;
      } else if (wasFadingOut) {
        voice.targetGain = target;
        voice.currentGain = target;
        voice.gainRampRemaining = 0;
        voice.gainRampStep = 0.0;
      }
      this._updateActiveVoicePeak();
      return true;
    }

    stopVoice(voiceId, rampFrames = 0) {
      const voice = this._voices.get(voiceId);
      if (!voice) return false;
      const frames = resolveRampFrames(rampFrames, this.sampleRate, 0);
      if (frames > 0 && !voice.stopped && !voice.paused && !voice.finished && voice.currentGain > 0.0) {
        voice.pendingAction = 'stop';
        voice.targetGain = 0.0;
        voice.gainRampRemaining = frames;
        voice.gainRampStep = (0.0 - voice.currentGain) / frames;
        this._gainRampsStarted += 1;
        return true;
      }
      voice.pendingAction = null;
      voice.stopped = true;
      voice.paused = false;
      voice.position = 0.0;
      voice.targetGain = voice.muted ? 0.0 : voice.unmutedGain;
      voice.currentGain = voice.targetGain;
      voice.gainRampRemaining = 0;
      voice.gainRampStep = 0.0;
      return true;
    }

    destroyVoice(voiceId) {
      const voice = this._voices.get(voiceId);
      if (!voice) {
        return false;
      }
      this._voices.delete(voiceId);
      const list = this._voiceList;
      for (let i = 0; i < list.length; i++) {
        if (list[i].id === voiceId) {
          list.splice(i, 1);
          break;
        }
      }
      this._recycleVoice(voice);
      return true;
    }

    /**
     * Records one or more underrun quanta in mixer telemetry (e.g. reported by
     * an AudioWorklet quantum callback or stream feeder).
     *
     * @param {number} [quanta=1]
     * @param {object} [options]
     * @param {boolean} [options.armRecovery=false] When true, arms a smooth cosine fade-in on recovery.
     * @returns {number} Updated total underrunQuanta count.
     */
    recordUnderrun(quanta = 1, options) {
      if (!Number.isInteger(quanta) || quanta < 0) {
        throw new RangeError(`quanta must be a non-negative integer, got ${quanta}`);
      }
      this._manualUnderrunQuanta += quanta;
      if (quanta > 0 && options && options.armRecovery) {
        this.armRecoveryFadeIn();
      }
      return this._ringUnderrunCount + this._manualUnderrunQuanta;
    }

    /**
     * Arms a smooth half-cosine fade-in (`0.0 -> 1.0`) for the next rendered
     * output frames after an underrun.
     *
     * @param {number|object} [rampFrames] Defaults to `underrunRampFrames` (64).
     * @returns {number} Armed fade-in frame count.
     */
    armRecoveryFadeIn(rampFrames) {
      const frames = resolveRampFrames(
        rampFrames,
        this.sampleRate,
        this._underrunRampFrames
      );
      if (frames > 0) {
        this._recoveryFadeTotal = frames;
        this._recoveryFadeRemaining = frames;
        this._recoveryFadeIns += 1;
        this._resumeFadeIns += 1;
      }
      return frames;
    }

    /**
     * Arms a smooth half-cosine fade-in (`0.0 -> 1.0`) when resuming after a
     * pause, tab-switch (`visibilitychange`), or AudioContext interruption.
     *
     * @param {number|object} [rampFrames] Defaults to `underrunRampFrames` (64).
     * @returns {number} Armed fade-in frame count.
     */
    armResumeFadeIn(rampFrames) {
      return this.armRecoveryFadeIn(rampFrames);
    }

    /**
     * Marks a clean suspend / pause transition (e.g. background tab switch) so
     * subsequent resume smoothly fades back in without clicks or pops.
     *
     * @param {number|object} [rampFrames] Optional fade-in length for resume.
     * @returns {number} Armed fade-in frame count.
     */
    notifySuspend(rampFrames) {
      this._lastOutL = 0.0;
      this._lastOutR = 0.0;
      this._peakLimiter._gain = 1.0;
      this._peakLimiterCurrentGain = 1.0;
      return this.armRecoveryFadeIn(rampFrames);
    }

    /**
     * Arms a smooth half-cosine fade-in upon AudioContext / tab resume.
     *
     * @param {number|object} [rampFrames]
     * @returns {number} Armed fade-in frame count.
     */
    notifyResume(rampFrames) {
      return this.armRecoveryFadeIn(rampFrames);
    }

    /**
     * Generates a click-free half-cosine fade-out from the last rendered stereo
     * sample `(lastOutL, lastOutR)` down to `0.0` over up to `underrunRampFrames`
     * frames and zero-fills any remaining frames, arming a smooth recovery fade-in.
     *
     * Pass a caller-supplied `Float32Array` as `targetBufferOrFrames` for zero
     * heap allocations, or a numeric frame count to return a new `Float32Array`.
     *
     * @param {Float32Array|number} targetBufferOrFrames
     * @param {number} [frameCount]
     * @returns {number|Float32Array} Frame count written (buffer mode) or new Float32Array (count mode).
     */
    renderUnderrunFadeOut(targetBufferOrFrames, frameCount) {
      let target;
      let frames;
      let returnBuffer = false;

      if (typeof targetBufferOrFrames === 'number') {
        if (!Number.isInteger(targetBufferOrFrames) || targetBufferOrFrames < 0) {
          throw new RangeError(`frameCount must be a non-negative integer, got ${targetBufferOrFrames}`);
        }
        frames = targetBufferOrFrames;
        target = new Float32Array(frames * 2);
        returnBuffer = true;
      } else if (targetBufferOrFrames instanceof Float32Array) {
        target = targetBufferOrFrames;
        frames = frameCount !== undefined ? frameCount : Math.floor(target.length / 2);
        if (!Number.isInteger(frames) || frames < 0) {
          throw new RangeError(`frameCount must be a non-negative integer, got ${frames}`);
        }
        if (target.length < frames * 2) {
          throw new RangeError(
            `targetBuffer length (${target.length}) is smaller than required ${frames * 2} samples`
          );
        }
      } else {
        throw new TypeError('renderUnderrunFadeOut expects a Float32Array or non-negative integer frameCount');
      }

      if (frames === 0) {
        return returnBuffer ? target : 0;
      }

      const rampTotal = this._underrunRampFrames;
      const safeLastL =
        this._lastOutL - this._lastOutL === 0
          ? clamp(this._lastOutL, -1.0, 1.0)
          : 0.0;
      const safeLastR =
        this._lastOutR - this._lastOutR === 0
          ? clamp(this._lastOutR, -1.0, 1.0)
          : 0.0;
      if (
        this._underrunFadeOutTotal === 0 &&
        rampTotal > 0 &&
        (safeLastL !== 0.0 || safeLastR !== 0.0)
      ) {
        this._underrunFadeStartL = safeLastL;
        this._underrunFadeStartR = safeLastR;
        this._underrunFadeOutPos = 0;
        this._underrunFadeOutTotal = rampTotal;
        this._underrunFadeOuts += 1;
      }

      if (this._underrunFadeOutTotal > 0) {
        const total = this._underrunFadeOutTotal;
        const startPos = this._underrunFadeOutPos;
        const remaining = total - startPos;
        const fadeCount = frames < remaining ? frames : remaining;
        const startL = this._underrunFadeStartL;
        const startR = this._underrunFadeStartR;

        if (startPos === 0 && fadeCount === total) {
          for (let f = 0; f < fadeCount; f++) {
            const base = f * 2;
            target[base] = startL;
            target[base + 1] = startR;
          }
          applyFadeRamp(target, 2, fadeCount, 1.0, 0.0);
        } else {
          const lastIdx = total - 1;
          const step = lastIdx > 0 ? Math.PI / lastIdx : 0.0;
          const sinHalf = Math.sin(0.5 * step);
          const k = 4.0 * sinHalf * sinHalf;
          let cosVal = startPos === 0 ? 1.0 : Math.cos(startPos * step);
          let cosDelta =
            startPos === 0
              ? -2.0 * sinHalf * sinHalf
              : Math.cos((startPos + 1) * step) - cosVal;
          for (let f = 0; f < fadeCount; f++) {
            const idx = startPos + f;
            let gain;
            if (lastIdx <= 0 || idx >= lastIdx) {
              gain = 0.0;
            } else if (idx === 0) {
              gain = 1.0;
            } else {
              gain = 0.5 * (1.0 + cosVal);
            }
            const base = f * 2;
            target[base] = gain === 0.0 ? 0.0 : startL * gain;
            target[base + 1] = gain === 0.0 ? 0.0 : startR * gain;
            if (f + 1 < fadeCount) {
              if (((f + 1) & COS_RECURRENCE_RESYNC_MASK) === 0) {
                cosVal = Math.cos((idx + 1) * step);
                cosDelta = Math.cos((idx + 2) * step) - cosVal;
              } else {
                cosVal += cosDelta;
                cosDelta -= k * cosVal;
              }
            }
          }
        }

        if (fadeCount < frames) {
          target.fill(0.0, fadeCount * 2, frames * 2);
        }

        this._underrunFadeOutPos = startPos + fadeCount;
        if (this._underrunFadeOutPos >= total) {
          this._underrunFadeOutPos = 0;
          this._underrunFadeOutTotal = 0;
          this._underrunFadeStartL = 0.0;
          this._underrunFadeStartR = 0.0;
          this._lastOutL = 0.0;
          this._lastOutR = 0.0;
          this.armRecoveryFadeIn();
        } else {
          const lastBase = (fadeCount - 1) * 2;
          this._lastOutL = target[lastBase];
          this._lastOutR = target[lastBase + 1];
        }
      } else {
        target.fill(0.0, 0, frames * 2);
        this.armRecoveryFadeIn();
      }

      this._peakLimiter._gain = 1.0;
      this._peakLimiterCurrentGain = 1.0;
      return returnBuffer ? target : frames;
    }

    /**
     * Applies an in-place zero-alloc half-cosine recovery fade-in chunk
     * spanning frames `[startPos .. startPos + rampCount - 1]` of `total`.
     *
     * @private
     */
    _applyCosineFadeInChunk(output, frameCount, startPos, total) {
      const remaining = total - startPos;
      const rampCount = frameCount < remaining ? frameCount : remaining;
      if (rampCount <= 0) {
        return 0;
      }
      if (startPos === 0 && rampCount === total) {
        applyFadeRamp(output, 2, total, 0.0, 1.0);
        return rampCount;
      }
      const lastIdx = total - 1;
      if (lastIdx <= 0) {
        return rampCount;
      }
      const step = Math.PI / lastIdx;
      const sinHalf = Math.sin(0.5 * step);
      const twoSinHalfSq = 2.0 * sinHalf * sinHalf;
      const k = 2.0 * twoSinHalfSq;
      let cosVal = startPos === 0 ? 1.0 : Math.cos(startPos * step);
      let cosDelta = startPos === 0 ? -twoSinHalfSq : Math.cos((startPos + 1) * step) - cosVal;
      for (let f = 0; f < rampCount; f++) {
        const idx = startPos + f;
        let gain;
        if (idx === 0) {
          gain = 0.0;
        } else if (idx >= lastIdx) {
          gain = 1.0;
        } else {
          gain = 0.5 * (1.0 - cosVal);
        }
        const base = f * 2;
        if (gain === 0.0) {
          output[base] = 0.0;
          output[base + 1] = 0.0;
        } else if (gain !== 1.0) {
          output[base] *= gain;
          output[base + 1] *= gain;
        }
        if (((f + 1) & COS_RECURRENCE_RESYNC_MASK) === 0) {
          cosVal = Math.cos((idx + 1) * step);
          cosDelta = Math.cos((idx + 2) * step) - cosVal;
        } else {
          cosVal += cosDelta;
          cosDelta -= k * cosVal;
        }
      }
      return rampCount;
    }

    /**
     * Applies an in-place zero-alloc half-cosine recovery fade-in chunk
     * spanning frames `[startPos .. startPos + rampCount - 1]` of `total`
     * onto planar stereo output buffers `(leftOut, rightOut)`.
     *
     * @private
     */
    _applyCosineFadeInChunkPlanar(leftOut, rightOut, frameCount, startPos, total) {
      const remaining = total - startPos;
      const rampCount = frameCount < remaining ? frameCount : remaining;
      if (rampCount <= 0) {
        return 0;
      }
      const lastIdx = total - 1;
      if (lastIdx <= 0) {
        return rampCount;
      }
      const step = Math.PI / lastIdx;
      const sinHalf = Math.sin(0.5 * step);
      const twoSinHalfSq = 2.0 * sinHalf * sinHalf;
      const k = 2.0 * twoSinHalfSq;
      let cosVal = startPos === 0 ? 1.0 : Math.cos(startPos * step);
      let cosDelta = startPos === 0 ? -twoSinHalfSq : Math.cos((startPos + 1) * step) - cosVal;
      for (let f = 0; f < rampCount; f++) {
        const idx = startPos + f;
        let gain;
        if (idx === 0) {
          gain = 0.0;
        } else if (idx >= lastIdx) {
          gain = 1.0;
        } else {
          gain = 0.5 * (1.0 - cosVal);
        }
        if (gain === 0.0) {
          leftOut[f] = 0.0;
          rightOut[f] = 0.0;
        } else if (gain !== 1.0) {
          leftOut[f] *= gain;
          rightOut[f] *= gain;
        }
        if (((f + 1) & COS_RECURRENCE_RESYNC_MASK) === 0) {
          cosVal = Math.cos((idx + 1) * step);
          cosDelta = Math.cos((idx + 2) * step) - cosVal;
        } else {
          cosVal += cosDelta;
          cosDelta -= k * cosVal;
        }
      }
      return rampCount;
    }

    /**
     * Zero-allocation stereo bus voice accumulation pass. Clears and accumulates
     * all active voices into the pre-allocated `_busLeftScratch` and
     * `_busRightScratch` Float32Array buffers, reaps finished one-shot voices in
     * place, and records per-quantum scalar counters on `this`.
     *
     * @private
     */
    _accumulateVoicesToBus(frameCount) {
      const busL = this._busLeftScratch;
      const busR = this._busRightScratch;
      busL.fill(0.0, 0, frameCount);
      busR.fill(0.0, 0, frameCount);

      const finishedIds = this._finishedIds;
      finishedIds.length = 0;
      const outSampleRate = this.sampleRate;
      const voiceList = this._voiceList;
      const voiceCount = voiceList.length;
      let sanitized = 0;
      let downmixed = 0;
      let resampled = 0;
      let anyVoiceRendered = false;
      let activeVoices = 0;

      for (let v = 0; v < voiceCount; v++) {
        const voice = voiceList[v];
        if (!voice.stopped && !voice.finished) {
          activeVoices += 1;
        }
        if (voice.paused || voice.stopped || voice.finished) {
          continue;
        }

        const srcFrames = voice.frameCount;
        const src = voice.samples;
        if (srcFrames <= 0 || !src || src.length < srcFrames * voice.channels) {
          if (!voice.loop || !src || src.length < srcFrames * voice.channels) {
            voice.finished = true;
            finishedIds.push(voice.id);
          }
          continue;
        }

        const step = (voice.sampleRate * voice.pitch) / outSampleRate;
        const isResampling = voice.sampleRate !== outSampleRate || voice.pitch !== 1.0;
        const loop = voice.loop;
        let pos = voice.position;
        let curGain = voice.currentGain;
        const targetGain = voice.targetGain;
        let rampRem = voice.gainRampRemaining;
        const rampStep = voice.gainRampStep;
        let voiceRendered = 0;

        if (voice.channels === 1) {
          const panL = voice.panL;
          const panR = voice.panR;

          if (!isResampling && pos === Math.floor(pos)) {
            if (rampRem === 0) {
              // Fast 1:1 steady-gain mono path (no per-sample floor/frac/ramp checks).
              const gL = curGain * panL;
              const gR = curGain * panR;
              let f = 0;
              let idx = pos;
              while (f < frameCount) {
                if (idx >= srcFrames) {
                  if (loop) {
                    idx %= srcFrames;
                  } else {
                    voice.finished = true;
                    finishedIds.push(voice.id);
                    break;
                  }
                }
                const avail = srcFrames - idx;
                const rem = frameCount - f;
                const chunk = rem < avail ? rem : avail;
                const fEnd = f + chunk;
                for (; f < fEnd; f++, idx++) {
                  let sample = src[idx];
                  if (sample - sample !== 0) {
                    sample = 0.0;
                    sanitized += 1;
                  }
                  busL[f] += sample * gL;
                  busR[f] += sample * gR;
                }
                voiceRendered += chunk;
              }
              pos = idx;
            } else {
              // Fast 1:1 ramping mono path (no per-sample floor/frac/interpolation checks).
              let f = 0;
              let idx = pos;
              while (f < frameCount) {
                if (idx >= srcFrames) {
                  if (loop) {
                    idx %= srcFrames;
                  } else {
                    voice.finished = true;
                    finishedIds.push(voice.id);
                    break;
                  }
                }
                const avail = srcFrames - idx;
                const rem = frameCount - f;
                const chunk = rem < avail ? rem : avail;
                const fEnd = f + chunk;
                for (; f < fEnd; f++, idx++) {
                  if (rampRem > 0) {
                    if (rampRem === 1) {
                      curGain = targetGain;
                      rampRem = 0;
                    } else {
                      curGain += rampStep;
                      rampRem -= 1;
                    }
                  }
                  let sample = src[idx];
                  if (sample - sample !== 0) {
                    sample = 0.0;
                    sanitized += 1;
                  }
                  const scaled = sample * curGain;
                  busL[f] += scaled * panL;
                  busR[f] += scaled * panR;
                }
                voiceRendered += chunk;
              }
              pos = idx;
            }
          } else if (rampRem === 0) {
            // Steady-gain resampled mono path (precomputed pan gains, no ramp branch).
            const gL = curGain * panL;
            const gR = curGain * panR;
            const lastSrcFrame = srcFrames - 1;
            for (let f = 0; f < frameCount; f++) {
              if (pos >= srcFrames) {
                if (loop) {
                  pos %= srcFrames;
                } else {
                  voice.finished = true;
                  finishedIds.push(voice.id);
                  break;
                }
              }
              const i0 = Math.floor(pos);
              const frac = pos - i0;
              let sample;
              if (frac === 0) {
                sample = src[i0];
              } else {
                const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                const s0 = src[i0];
                sample = s0 + (src[i1] - s0) * frac;
              }
              if (sample - sample !== 0) {
                sample = 0.0;
                sanitized += 1;
              }
              busL[f] += sample * gL;
              busR[f] += sample * gR;
              voiceRendered += 1;
              pos += step;
            }
          } else {
            for (let f = 0; f < frameCount; f++) {
              if (pos >= srcFrames) {
                if (loop) {
                  pos %= srcFrames;
                } else {
                  voice.finished = true;
                  finishedIds.push(voice.id);
                  break;
                }
              }

              if (rampRem > 0) {
                if (rampRem === 1) {
                  curGain = targetGain;
                  rampRem = 0;
                } else {
                  curGain += rampStep;
                  rampRem -= 1;
                }
              }

              const i0 = Math.floor(pos);
              const frac = pos - i0;
              let sample;
              if (frac === 0) {
                sample = src[i0];
              } else {
                let i1 = i0 + 1;
                if (i1 >= srcFrames) {
                  i1 = loop ? 0 : srcFrames - 1;
                }
                const s0 = src[i0];
                const s1 = src[i1];
                sample = s0 + (s1 - s0) * frac;
              }

              if (sample - sample !== 0) {
                sample = 0.0;
                sanitized += 1;
              }

              const scaled = sample * curGain;
              busL[f] += scaled * panL;
              busR[f] += scaled * panR;

              voiceRendered += 1;
              pos += step;
            }
          }

          if (!voice.finished && !loop && pos >= srcFrames) {
            voice.finished = true;
            finishedIds.push(voice.id);
          } else if (loop && pos >= srcFrames) {
            pos %= srcFrames;
          }
          voice.position = pos;
          voice.currentGain = curGain;
          voice.gainRampRemaining = rampRem;
          if (rampRem === 0) {
            voice.gainRampStep = 0.0;
          }
        } else if (voice.channels === 2) {
          // Stereo input with cached W3C Web Audio StereoPannerNode equal-power pan matrix.
          const ll = voice.panLL;
          const lr = voice.panLR;
          const rl = voice.panRL;
          const rr = voice.panRR;

          if (!isResampling && pos === Math.floor(pos)) {
            let f = 0;
            let idx = pos;
            if (rampRem === 0) {
              if (voice.pan === 0.0) {
                // Fast center-panned 1:1 stereo passthrough path.
                while (f < frameCount) {
                  if (idx >= srcFrames) {
                    if (loop) {
                      idx %= srcFrames;
                    } else {
                      voice.finished = true;
                      finishedIds.push(voice.id);
                      break;
                    }
                  }
                  const avail = srcFrames - idx;
                  const rem = frameCount - f;
                  const chunk = rem < avail ? rem : avail;
                  const fEnd = f + chunk;
                  for (; f < fEnd; f++, idx++) {
                    const base0 = idx * 2;
                    let rawL = src[base0];
                    let rawR = src[base0 + 1];
                    if (rawL - rawL !== 0) {
                      rawL = 0.0;
                      sanitized += 1;
                    }
                    if (rawR - rawR !== 0) {
                      rawR = 0.0;
                      sanitized += 1;
                    }
                    busL[f] += rawL * curGain;
                    busR[f] += rawR * curGain;
                  }
                  voiceRendered += chunk;
                }
              } else {
                const gLL = curGain * ll;
                const gLR = curGain * lr;
                const gRL = curGain * rl;
                const gRR = curGain * rr;
                while (f < frameCount) {
                  if (idx >= srcFrames) {
                    if (loop) {
                      idx %= srcFrames;
                    } else {
                      voice.finished = true;
                      finishedIds.push(voice.id);
                      break;
                    }
                  }
                  const avail = srcFrames - idx;
                  const rem = frameCount - f;
                  const chunk = rem < avail ? rem : avail;
                  const fEnd = f + chunk;
                  for (; f < fEnd; f++, idx++) {
                    const base0 = idx * 2;
                    let rawL = src[base0];
                    let rawR = src[base0 + 1];
                    if (rawL - rawL !== 0) {
                      rawL = 0.0;
                      sanitized += 1;
                    }
                    if (rawR - rawR !== 0) {
                      rawR = 0.0;
                      sanitized += 1;
                    }
                    busL[f] += rawL * gLL + rawR * gLR;
                    busR[f] += rawL * gRL + rawR * gRR;
                  }
                  voiceRendered += chunk;
                }
              }
            } else {
              // Fast 1:1 ramping stereo path (no per-sample floor/frac/interpolation).
              const centerPan = voice.pan === 0.0;
              while (f < frameCount) {
                if (idx >= srcFrames) {
                  if (loop) {
                    idx %= srcFrames;
                  } else {
                    voice.finished = true;
                    finishedIds.push(voice.id);
                    break;
                  }
                }
                const avail = srcFrames - idx;
                const rem = frameCount - f;
                const chunk = rem < avail ? rem : avail;
                const fEnd = f + chunk;
                if (centerPan) {
                  for (; f < fEnd; f++, idx++) {
                    if (rampRem > 0) {
                      if (rampRem === 1) {
                        curGain = targetGain;
                        rampRem = 0;
                      } else {
                        curGain += rampStep;
                        rampRem -= 1;
                      }
                    }
                    const base0 = idx * 2;
                    let rawL = src[base0];
                    let rawR = src[base0 + 1];
                    if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                    if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                    busL[f] += rawL * curGain;
                    busR[f] += rawR * curGain;
                  }
                } else {
                  for (; f < fEnd; f++, idx++) {
                    if (rampRem > 0) {
                      if (rampRem === 1) {
                        curGain = targetGain;
                        rampRem = 0;
                      } else {
                        curGain += rampStep;
                        rampRem -= 1;
                      }
                    }
                    const base0 = idx * 2;
                    let rawL = src[base0];
                    let rawR = src[base0 + 1];
                    if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                    if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                    const sL = rawL * curGain;
                    const sR = rawR * curGain;
                    busL[f] += sL * ll + sR * lr;
                    busR[f] += sL * rl + sR * rr;
                  }
                }
                voiceRendered += chunk;
              }
            }
            pos = idx;
          } else if (rampRem === 0) {
            // Steady-gain resampled stereo path (precomputed pan gains, no ramp branch).
            const lastSrcFrame = srcFrames - 1;
            if (voice.pan === 0.0) {
              for (let f = 0; f < frameCount; f++) {
                if (pos >= srcFrames) {
                  if (loop) {
                    pos %= srcFrames;
                  } else {
                    voice.finished = true;
                    finishedIds.push(voice.id);
                    break;
                  }
                }
                const i0 = Math.floor(pos);
                const frac = pos - i0;
                const base0 = i0 * 2;
                let l0 = src[base0], r0 = src[base0 + 1];
                if (l0 - l0 !== 0) { l0 = 0.0; sanitized += 1; }
                if (r0 - r0 !== 0) { r0 = 0.0; sanitized += 1; }
                let rawL = l0, rawR = r0;
                if (frac !== 0) {
                  const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                  const base1 = i1 * 2;
                  let l1 = src[base1], r1 = src[base1 + 1];
                  if (l1 - l1 !== 0) { l1 = 0.0; sanitized += 1; }
                  if (r1 - r1 !== 0) { r1 = 0.0; sanitized += 1; }
                  rawL = l0 + (l1 - l0) * frac;
                  rawR = r0 + (r1 - r0) * frac;
                  if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                  if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                }
                busL[f] += rawL * curGain;
                busR[f] += rawR * curGain;
                voiceRendered += 1;
                pos += step;
              }
            } else {
              const gLL = curGain * ll;
              const gLR = curGain * lr;
              const gRL = curGain * rl;
              const gRR = curGain * rr;
              for (let f = 0; f < frameCount; f++) {
                if (pos >= srcFrames) {
                  if (loop) {
                    pos %= srcFrames;
                  } else {
                    voice.finished = true;
                    finishedIds.push(voice.id);
                    break;
                  }
                }
                const i0 = Math.floor(pos);
                const frac = pos - i0;
                const base0 = i0 * 2;
                let l0 = src[base0], r0 = src[base0 + 1];
                if (l0 - l0 !== 0) { l0 = 0.0; sanitized += 1; }
                if (r0 - r0 !== 0) { r0 = 0.0; sanitized += 1; }
                let rawL = l0, rawR = r0;
                if (frac !== 0) {
                  const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                  const base1 = i1 * 2;
                  let l1 = src[base1], r1 = src[base1 + 1];
                  if (l1 - l1 !== 0) { l1 = 0.0; sanitized += 1; }
                  if (r1 - r1 !== 0) { r1 = 0.0; sanitized += 1; }
                  rawL = l0 + (l1 - l0) * frac;
                  rawR = r0 + (r1 - r0) * frac;
                  if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                  if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                }
                busL[f] += rawL * gLL + rawR * gLR;
                busR[f] += rawL * gRL + rawR * gRR;
                voiceRendered += 1;
                pos += step;
              }
            }
          } else {
            for (let f = 0; f < frameCount; f++) {
              if (pos >= srcFrames) {
                if (loop) {
                  pos %= srcFrames;
                } else {
                  voice.finished = true;
                  finishedIds.push(voice.id);
                  break;
                }
              }

              if (rampRem > 0) {
                if (rampRem === 1) {
                  curGain = targetGain;
                  rampRem = 0;
                } else {
                  curGain += rampStep;
                  rampRem -= 1;
                }
              }

              const i0 = Math.floor(pos);
              const frac = pos - i0;
              const base0 = i0 * 2;
              let l0 = src[base0], r0 = src[base0 + 1];
              if (l0 - l0 !== 0) { l0 = 0.0; sanitized += 1; }
              if (r0 - r0 !== 0) { r0 = 0.0; sanitized += 1; }
              let rawL = l0, rawR = r0;
              if (frac !== 0) {
                let i1 = i0 + 1;
                if (i1 >= srcFrames) {
                  i1 = loop ? 0 : srcFrames - 1;
                }
                const base1 = i1 * 2;
                let l1 = src[base1], r1 = src[base1 + 1];
                if (l1 - l1 !== 0) { l1 = 0.0; sanitized += 1; }
                if (r1 - r1 !== 0) { r1 = 0.0; sanitized += 1; }
                rawL = l0 + (l1 - l0) * frac;
                rawR = r0 + (r1 - r0) * frac;
                if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
              }

              const sL = rawL * curGain;
              const sR = rawR * curGain;

              busL[f] += sL * ll + sR * lr;
              busR[f] += sL * rl + sR * rr;

              voiceRendered += 1;
              pos += step;
            }
          }

          if (!voice.finished && !loop && pos >= srcFrames) {
            voice.finished = true;
            finishedIds.push(voice.id);
          } else if (loop && pos >= srcFrames) {
            pos %= srcFrames;
          }
          voice.position = pos;
          voice.currentGain = curGain;
          voice.gainRampRemaining = rampRem;
          if (rampRem === 0) {
            voice.gainRampStep = 0.0;
          }
        } else {
          // Multi-channel surround (4ch quad, 6ch 5.1, 8ch 7.1) ITU-R BS.775 downmix to stereo.
          const chCount = voice.channels;
          const centerGain = voice.centerGain;
          const surroundGain = voice.surroundGain;
          const lfeGain = voice.lfeGain;
          const ll = voice.panLL;
          const lr = voice.panLR;
          const rl = voice.panRL;
          const rr = voice.panRR;

          if (!isResampling && rampRem === 0 && pos === Math.floor(pos)) {
            // Chunked 1:1 steady-gain surround fast path with hoisted channel dispatch.
            const gLL = curGain * ll;
            const gLR = curGain * lr;
            const gRL = curGain * rl;
            const gRR = curGain * rr;
            const centerPan = voice.pan === 0.0;
            let f = 0;
            let idx = pos;
            while (f < frameCount) {
              if (idx >= srcFrames) {
                if (loop) {
                  idx %= srcFrames;
                } else {
                  voice.finished = true;
                  finishedIds.push(voice.id);
                  break;
                }
              }
              const avail = srcFrames - idx;
              const rem = frameCount - f;
              const chunk = rem < avail ? rem : avail;
              const fEnd = f + chunk;
              if (chCount === 6) {
                let base0 = idx * 6;
                for (; f < fEnd; f++, idx++, base0 += 6) {
                  let fl = src[base0];
                  let fr = src[base0 + 1];
                  let fc = src[base0 + 2];
                  let lfe = src[base0 + 3];
                  let bl = src[base0 + 4];
                  let br = src[base0 + 5];
                  if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                  if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                  if (fc - fc !== 0) { fc = 0.0; sanitized += 1; }
                  if (lfe - lfe !== 0) { lfe = 0.0; sanitized += 1; }
                  if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                  if (br - br !== 0) { br = 0.0; sanitized += 1; }
                  let rawL = fl + fc * centerGain + bl * surroundGain + lfe * lfeGain;
                  let rawR = fr + fc * centerGain + br * surroundGain + lfe * lfeGain;
                  if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                  if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                  if (centerPan) {
                    busL[f] += rawL * curGain;
                    busR[f] += rawR * curGain;
                  } else {
                    busL[f] += rawL * gLL + rawR * gLR;
                    busR[f] += rawL * gRL + rawR * gRR;
                  }
                }
              } else if (chCount === 8) {
                let base0 = idx * 8;
                for (; f < fEnd; f++, idx++, base0 += 8) {
                  let fl = src[base0];
                  let fr = src[base0 + 1];
                  let fc = src[base0 + 2];
                  let lfe = src[base0 + 3];
                  let bl = src[base0 + 4];
                  let br = src[base0 + 5];
                  let sl = src[base0 + 6];
                  let sr = src[base0 + 7];
                  if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                  if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                  if (fc - fc !== 0) { fc = 0.0; sanitized += 1; }
                  if (lfe - lfe !== 0) { lfe = 0.0; sanitized += 1; }
                  if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                  if (br - br !== 0) { br = 0.0; sanitized += 1; }
                  if (sl - sl !== 0) { sl = 0.0; sanitized += 1; }
                  if (sr - sr !== 0) { sr = 0.0; sanitized += 1; }
                  let rawL = fl + fc * centerGain + (bl + sl) * surroundGain + lfe * lfeGain;
                  let rawR = fr + fc * centerGain + (br + sr) * surroundGain + lfe * lfeGain;
                  if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                  if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                  if (centerPan) {
                    busL[f] += rawL * curGain;
                    busR[f] += rawR * curGain;
                  } else {
                    busL[f] += rawL * gLL + rawR * gLR;
                    busR[f] += rawL * gRL + rawR * gRR;
                  }
                }
              } else {
                let base0 = idx * 4;
                for (; f < fEnd; f++, idx++, base0 += 4) {
                  let fl = src[base0];
                  let fr = src[base0 + 1];
                  let bl = src[base0 + 2];
                  let br = src[base0 + 3];
                  if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                  if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                  if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                  if (br - br !== 0) { br = 0.0; sanitized += 1; }
                  let rawL = fl + bl * surroundGain;
                  let rawR = fr + br * surroundGain;
                  if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                  if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                  if (centerPan) {
                    busL[f] += rawL * curGain;
                    busR[f] += rawR * curGain;
                  } else {
                    busL[f] += rawL * gLL + rawR * gLR;
                    busR[f] += rawL * gRL + rawR * gRR;
                  }
                }
              }
              downmixed += chunk;
              voiceRendered += chunk;
            }
            pos = idx;
          } else {
            // Resampling or ramping surround path with hoisted channel dispatch.
            const lastSrcFrame = srcFrames - 1;
            if (chCount === 6) {
              for (let f = 0; f < frameCount; f++) {
                if (pos >= srcFrames) {
                  if (loop) { pos %= srcFrames; }
                  else { voice.finished = true; finishedIds.push(voice.id); break; }
                }
                if (rampRem > 0) {
                  if (rampRem === 1) { curGain = targetGain; rampRem = 0; }
                  else { curGain += rampStep; rampRem -= 1; }
                }
                const i0 = Math.floor(pos);
                const frac = pos - i0;
                const base0 = i0 * 6;
                let fl = src[base0], fr = src[base0 + 1], fc = src[base0 + 2];
                let lfe = src[base0 + 3], bl = src[base0 + 4], br = src[base0 + 5];
                if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                if (fc - fc !== 0) { fc = 0.0; sanitized += 1; }
                if (lfe - lfe !== 0) { lfe = 0.0; sanitized += 1; }
                if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                if (br - br !== 0) { br = 0.0; sanitized += 1; }
                if (frac !== 0) {
                  const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                  const base1 = i1 * 6;
                  let t = src[base1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fl += (t - fl) * frac;
                  t = src[base1 + 1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fr += (t - fr) * frac;
                  t = src[base1 + 2]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fc += (t - fc) * frac;
                  t = src[base1 + 3]; if (t - t !== 0) { t = 0.0; sanitized += 1; } lfe += (t - lfe) * frac;
                  t = src[base1 + 4]; if (t - t !== 0) { t = 0.0; sanitized += 1; } bl += (t - bl) * frac;
                  t = src[base1 + 5]; if (t - t !== 0) { t = 0.0; sanitized += 1; } br += (t - br) * frac;
                }
                let rawL = fl + fc * centerGain + bl * surroundGain + lfe * lfeGain;
                let rawR = fr + fc * centerGain + br * surroundGain + lfe * lfeGain;
                if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                const sL = rawL * curGain;
                const sR = rawR * curGain;
                busL[f] += sL * ll + sR * lr;
                busR[f] += sL * rl + sR * rr;
                downmixed += 1;
                voiceRendered += 1;
                pos += step;
              }
            } else if (chCount === 8) {
              for (let f = 0; f < frameCount; f++) {
                if (pos >= srcFrames) {
                  if (loop) { pos %= srcFrames; }
                  else { voice.finished = true; finishedIds.push(voice.id); break; }
                }
                if (rampRem > 0) {
                  if (rampRem === 1) { curGain = targetGain; rampRem = 0; }
                  else { curGain += rampStep; rampRem -= 1; }
                }
                const i0 = Math.floor(pos);
                const frac = pos - i0;
                const base0 = i0 * 8;
                let fl = src[base0], fr = src[base0 + 1], fc = src[base0 + 2], lfe = src[base0 + 3];
                let bl = src[base0 + 4], br = src[base0 + 5], sl = src[base0 + 6], sr = src[base0 + 7];
                if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                if (fc - fc !== 0) { fc = 0.0; sanitized += 1; }
                if (lfe - lfe !== 0) { lfe = 0.0; sanitized += 1; }
                if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                if (br - br !== 0) { br = 0.0; sanitized += 1; }
                if (sl - sl !== 0) { sl = 0.0; sanitized += 1; }
                if (sr - sr !== 0) { sr = 0.0; sanitized += 1; }
                if (frac !== 0) {
                  const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                  const base1 = i1 * 8;
                  let t = src[base1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fl += (t - fl) * frac;
                  t = src[base1 + 1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fr += (t - fr) * frac;
                  t = src[base1 + 2]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fc += (t - fc) * frac;
                  t = src[base1 + 3]; if (t - t !== 0) { t = 0.0; sanitized += 1; } lfe += (t - lfe) * frac;
                  t = src[base1 + 4]; if (t - t !== 0) { t = 0.0; sanitized += 1; } bl += (t - bl) * frac;
                  t = src[base1 + 5]; if (t - t !== 0) { t = 0.0; sanitized += 1; } br += (t - br) * frac;
                  t = src[base1 + 6]; if (t - t !== 0) { t = 0.0; sanitized += 1; } sl += (t - sl) * frac;
                  t = src[base1 + 7]; if (t - t !== 0) { t = 0.0; sanitized += 1; } sr += (t - sr) * frac;
                }
                let rawL = fl + fc * centerGain + (bl + sl) * surroundGain + lfe * lfeGain;
                let rawR = fr + fc * centerGain + (br + sr) * surroundGain + lfe * lfeGain;
                if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                const sL = rawL * curGain;
                const sR = rawR * curGain;
                busL[f] += sL * ll + sR * lr;
                busR[f] += sL * rl + sR * rr;
                downmixed += 1;
                voiceRendered += 1;
                pos += step;
              }
            } else {
              for (let f = 0; f < frameCount; f++) {
                if (pos >= srcFrames) {
                  if (loop) { pos %= srcFrames; }
                  else { voice.finished = true; finishedIds.push(voice.id); break; }
                }
                if (rampRem > 0) {
                  if (rampRem === 1) { curGain = targetGain; rampRem = 0; }
                  else { curGain += rampStep; rampRem -= 1; }
                }
                const i0 = Math.floor(pos);
                const frac = pos - i0;
                const base0 = i0 * 4;
                let fl = src[base0], fr = src[base0 + 1], bl = src[base0 + 2], br = src[base0 + 3];
                if (fl - fl !== 0) { fl = 0.0; sanitized += 1; }
                if (fr - fr !== 0) { fr = 0.0; sanitized += 1; }
                if (bl - bl !== 0) { bl = 0.0; sanitized += 1; }
                if (br - br !== 0) { br = 0.0; sanitized += 1; }
                if (frac !== 0) {
                  const i1 = i0 + 1 < srcFrames ? i0 + 1 : loop ? 0 : lastSrcFrame;
                  const base1 = i1 * 4;
                  let t = src[base1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fl += (t - fl) * frac;
                  t = src[base1 + 1]; if (t - t !== 0) { t = 0.0; sanitized += 1; } fr += (t - fr) * frac;
                  t = src[base1 + 2]; if (t - t !== 0) { t = 0.0; sanitized += 1; } bl += (t - bl) * frac;
                  t = src[base1 + 3]; if (t - t !== 0) { t = 0.0; sanitized += 1; } br += (t - br) * frac;
                }
                let rawL = fl + bl * surroundGain;
                let rawR = fr + br * surroundGain;
                if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
                if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }
                const sL = rawL * curGain;
                const sR = rawR * curGain;
                busL[f] += sL * ll + sR * lr;
                busR[f] += sL * rl + sR * rr;
                downmixed += 1;
                voiceRendered += 1;
                pos += step;
              }
            }
          }

          if (!voice.finished && !loop && pos >= srcFrames) {
            voice.finished = true;
            finishedIds.push(voice.id);
          } else if (loop && pos >= srcFrames) {
            pos %= srcFrames;
          }
          voice.position = pos;
          voice.currentGain = curGain;
          voice.gainRampRemaining = rampRem;
          if (rampRem === 0) {
            voice.gainRampStep = 0.0;
          }
        }

        if (voice.pendingAction !== null && voice.gainRampRemaining === 0) {
          if (voice.pendingAction === 'stop') {
            voice.stopped = true;
            voice.paused = false;
            voice.position = 0.0;
            voice.targetGain = voice.muted ? 0.0 : voice.unmutedGain;
            voice.currentGain = voice.targetGain;
          } else if (voice.pendingAction === 'pause') {
            voice.paused = true;
          }
          voice.pendingAction = null;
        }

        if (voiceRendered > 0) {
          anyVoiceRendered = true;
        }
        if (isResampling && voiceRendered > 0) {
          resampled += voiceRendered;
        }
      }

      if (activeVoices > this._activeVoicePeak) {
        this._activeVoicePeak = activeVoices;
      }

      // Automatically reap finished non-looping voices without allocating and
      // recycle voice objects into the bounded voice pool (dropping PCM refs).
      if (finishedIds.length > 0) {
        for (let i = 0; i < finishedIds.length; i++) {
          this._voices.delete(finishedIds[i]);
        }
        let writeIdx = 0;
        for (let i = 0; i < voiceList.length; i++) {
          const voice = voiceList[i];
          if (!voice.finished) {
            voiceList[writeIdx++] = voice;
          } else {
            this._recycleVoice(voice);
          }
        }
        voiceList.length = writeIdx;
        finishedIds.length = 0;
      }

      this._quantumSanitized = sanitized;
      this._quantumDownmixed = downmixed;
      this._quantumResampled = resampled;
      this._quantumHadSignal = anyVoiceRendered;
    }

    /**
     * Zero-allocation core stereo mix pass supporting both interleaved stereo
     * output (`interleavedOut`) and planar stereo output (`leftOut`, `rightOut`).
     * Reuses pre-allocated `_busLeftScratch` and `_busRightScratch` Float32Array
     * buffers, applies per-voice and master gain/mute ramping, non-finite
     * sanitization, smooth soft-clip / SoftKneePeakLimiter limiting, W272/W382
     * half-cosine recovery & resume fade-in, and updates sanitized telemetry.
     *
     * @private
     */
    _mixIntoCore(interleavedOut, leftOut, rightOut, frameCount, reallocsBefore) {
      if (frameCount === 0) {
        return 0;
      }

      if (this._underrunFadeOutTotal > 0) {
        this._underrunFadeOutPos = 0;
        this._underrunFadeOutTotal = 0;
        this._underrunFadeStartL = 0.0;
        this._underrunFadeStartR = 0.0;
        if (this._recoveryFadeRemaining === 0 && this._underrunRampFrames > 0) {
          this.armRecoveryFadeIn();
        }
      }

      const baselineReallocs =
        reallocsBefore !== undefined ? reallocsBefore : this._scratchReallocations;
      const sampleCount = frameCount * 2;
      this._ensureScratchCapacity(sampleCount);
      const zeroAllocQuantum = this._scratchReallocations === baselineReallocs;

      this._accumulateVoicesToBus(frameCount);

      const busL = this._busLeftScratch;
      const busR = this._busRightScratch;
      const softClip = this._softClip;
      const useEnvelopeLimiter = softClip && this._peakLimiterEnabled;
      const limiter = this._peakLimiter;
      const knee = useEnvelopeLimiter ? limiter.knee : this._limiterKnee;
      const negKnee = -knee;
      const headroom = 1.0 - knee;
      const hasRecoveryFade = this._recoveryFadeRemaining > 0 && this._quantumHadSignal;
      const isPlanar = leftOut !== null;

      let peakL = this._peakLeft;
      let peakR = this._peakRight;
      let sumSqL = 0.0;
      let sumSqR = 0.0;
      let clippedL = 0;
      let clippedR = 0;
      let sanitized = this._quantumSanitized;
      let minLimiterGain = this._peakLimiterGainReduction;
      let curLimiterGain = 1.0;
      let limiterEngaged = 0;

      let mg = this._masterGain;
      const mgTarget = this._masterGainTarget;
      let mgRem = this._masterGainRampRemaining;
      const mgStep = this._masterGainRampStep;
      const rampingMaster = mgRem > 0;

      if (!rampingMaster && !hasRecoveryFade && mg > 0.0 && softClip && !useEnvelopeLimiter) {
        // Dominant 375 Hz steady-gain soft-clip hot path (hoisted branches).
        if (isPlanar) {
          for (let f = 0; f < frameCount; f++) {
            let rawL = busL[f] * mg;
            if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
            let rawR = busR[f] * mg;
            if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }

            let outL = rawL;
            let outR = rawR;
            let frameGain = 1.0;
            let frameEngaged = false;
            if (rawL > knee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawL - knee) / headroom);
              outL = compressed > 1.0 ? 1.0 : compressed;
              const gL = outL / rawL;
              if (gL < frameGain) frameGain = gL;
            } else if (rawL < negKnee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawL - knee) / headroom);
              outL = compressed > 1.0 ? -1.0 : -compressed;
              const gL = -outL / -rawL;
              if (gL < frameGain) frameGain = gL;
            }
            if (rawR > knee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawR - knee) / headroom);
              outR = compressed > 1.0 ? 1.0 : compressed;
              const gR = outR / rawR;
              if (gR < frameGain) frameGain = gR;
            } else if (rawR < negKnee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawR - knee) / headroom);
              outR = compressed > 1.0 ? -1.0 : -compressed;
              const gR = -outR / -rawR;
              if (gR < frameGain) frameGain = gR;
            }
            curLimiterGain = frameGain;
            if (frameEngaged) {
              limiterEngaged += 1;
              if (frameGain < minLimiterGain) minLimiterGain = frameGain;
            }
            leftOut[f] = outL;
            rightOut[f] = outR;
            const absL = outL < 0 ? -outL : outL;
            const absR = outR < 0 ? -outR : outR;
            if (absL > peakL) peakL = absL;
            if (absR > peakR) peakR = absR;
            sumSqL += outL * outL;
            sumSqR += outR * outR;
          }
        } else {
          for (let f = 0, outIdx = 0; f < frameCount; f++, outIdx += 2) {
            let rawL = busL[f] * mg;
            if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
            let rawR = busR[f] * mg;
            if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }

            let outL = rawL;
            let outR = rawR;
            let frameGain = 1.0;
            let frameEngaged = false;
            if (rawL > knee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawL - knee) / headroom);
              outL = compressed > 1.0 ? 1.0 : compressed;
              const gL = outL / rawL;
              if (gL < frameGain) frameGain = gL;
            } else if (rawL < negKnee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawL - knee) / headroom);
              outL = compressed > 1.0 ? -1.0 : -compressed;
              const gL = -outL / -rawL;
              if (gL < frameGain) frameGain = gL;
            }
            if (rawR > knee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawR - knee) / headroom);
              outR = compressed > 1.0 ? 1.0 : compressed;
              const gR = outR / rawR;
              if (gR < frameGain) frameGain = gR;
            } else if (rawR < negKnee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawR - knee) / headroom);
              outR = compressed > 1.0 ? -1.0 : -compressed;
              const gR = -outR / -rawR;
              if (gR < frameGain) frameGain = gR;
            }
            curLimiterGain = frameGain;
            if (frameEngaged) {
              limiterEngaged += 1;
              if (frameGain < minLimiterGain) minLimiterGain = frameGain;
            }
            interleavedOut[outIdx] = outL;
            interleavedOut[outIdx + 1] = outR;
            const absL = outL < 0 ? -outL : outL;
            const absR = outR < 0 ? -outR : outR;
            if (absL > peakL) peakL = absL;
            if (absR > peakR) peakR = absR;
            sumSqL += outL * outL;
            sumSqR += outR * outR;
          }
        }
      } else if (!rampingMaster && !hasRecoveryFade && mg > 0.0 && useEnvelopeLimiter) {
        // Steady-gain SoftKneePeakLimiter hot path with inlined limiter state.
        const limCeiling = limiter.ceiling;
        const limHeadroom = limiter._headroom;
        const attackCoeff = limiter._attackCoeff;
        const releaseCoeff = limiter._releaseCoeff;
        let g = limiter._gain;
        let limMinGain = limiter._minGain;
        let limEngagedCount = limiter._engagedCount;
        let limClippedSamples = limiter._clippedSamples;
        let limPeakOut = limiter._peakOutputLevel;
        let lastOutL = limiter._frameOutL;
        let lastOutR = limiter._frameOutR;

        for (let f = 0; f < frameCount; f++) {
          let rawL = busL[f] * mg;
          if (rawL - rawL !== 0) { rawL = 0.0; sanitized += 1; }
          let rawR = busR[f] * mg;
          if (rawR - rawR !== 0) { rawR = 0.0; sanitized += 1; }

          const absRawL = rawL < 0 ? -rawL : rawL;
          const absRawR = rawR < 0 ? -rawR : rawR;
          const framePeak = absRawL > absRawR ? absRawL : absRawR;
          if (absRawL > knee) { clippedL += 1; limClippedSamples += 1; }
          if (absRawR > knee) { clippedR += 1; limClippedSamples += 1; }

          let targetGain = 1.0;
          if (framePeak > knee) {
            const targetLevel = knee + limHeadroom * Math.tanh((framePeak - knee) / limHeadroom);
            const boundedLevel = targetLevel > limCeiling ? limCeiling : targetLevel;
            targetGain = boundedLevel / framePeak;
          }
          if (targetGain < g) {
            g = attackCoeff === 0.0 ? targetGain : targetGain + attackCoeff * (g - targetGain);
            if (framePeak > limCeiling && framePeak * g > limCeiling) {
              g = targetGain;
            }
          } else if (targetGain > g) {
            g = releaseCoeff === 0.0 ? targetGain : targetGain + releaseCoeff * (g - targetGain);
            if (targetGain === 1.0 && 1.0 - g < 1e-6) {
              g = 1.0;
            }
          }
          if (g > 1.0) g = 1.0;
          else if (g <= 0.0 || g - g !== 0) g = 0.0;

          const outL = g === 1.0 ? rawL : rawL * g;
          const outR = g === 1.0 ? rawR : rawR * g;
          curLimiterGain = g;
          if (g < 1.0 || framePeak > knee) {
            limEngagedCount += 1;
            limiterEngaged += 1;
            if (g < limMinGain) limMinGain = g;
            if (g < minLimiterGain) minLimiterGain = g;
          }

          if (isPlanar) {
            leftOut[f] = outL;
            rightOut[f] = outR;
          } else {
            const outIdx = f * 2;
            interleavedOut[outIdx] = outL;
            interleavedOut[outIdx + 1] = outR;
          }
          const absL = outL < 0 ? -outL : outL;
          const absR = outR < 0 ? -outR : outR;
          const outPeak = absL > absR ? absL : absR;
          if (outPeak > limPeakOut) limPeakOut = outPeak;
          if (absL > peakL) peakL = absL;
          if (absR > peakR) peakR = absR;
          sumSqL += outL * outL;
          sumSqR += outR * outR;
          lastOutL = outL;
          lastOutR = outR;
        }

        limiter._gain = g;
        limiter._minGain = limMinGain;
        limiter._engagedCount = limEngagedCount;
        limiter._clippedSamples = limClippedSamples;
        limiter._peakOutputLevel = limPeakOut;
        limiter._frameOutL = lastOutL;
        limiter._frameOutR = lastOutR;
      } else {
        for (let f = 0; f < frameCount; f++) {
          if (rampingMaster && mgRem > 0) {
            if (mgRem === 1) {
              mg = mgTarget;
              mgRem = 0;
            } else {
              mg += mgStep;
              mgRem -= 1;
            }
          }

          let rawL = busL[f] * mg;
          if (rawL - rawL !== 0) {
            rawL = 0.0;
            sanitized += 1;
          } else if (mg === 0.0) {
            rawL = 0.0;
          }

          let rawR = busR[f] * mg;
          if (rawR - rawR !== 0) {
            rawR = 0.0;
            sanitized += 1;
          } else if (mg === 0.0) {
            rawR = 0.0;
          }

          let outL;
          let outR;
          if (useEnvelopeLimiter) {
            if (rawL > knee || rawL < negKnee) clippedL += 1;
            if (rawR > knee || rawR < negKnee) clippedR += 1;
            const g = limiter.processFrame(rawL, rawR);
            outL = limiter._frameOutL;
            outR = limiter._frameOutR;
            curLimiterGain = g;
            if (g < 1.0 || rawL > knee || rawL < negKnee || rawR > knee || rawR < negKnee) {
              limiterEngaged += 1;
              if (g < minLimiterGain) minLimiterGain = g;
            }
          } else if (softClip) {
            let frameGain = 1.0;
            let frameEngaged = false;
            if (rawL > knee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawL - knee) / headroom);
              outL = compressed > 1.0 ? 1.0 : compressed;
              const gL = outL / rawL;
              if (gL < frameGain) frameGain = gL;
            } else if (rawL < negKnee) {
              clippedL += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawL - knee) / headroom);
              outL = compressed > 1.0 ? -1.0 : -compressed;
              const gL = -outL / -rawL;
              if (gL < frameGain) frameGain = gL;
            } else {
              outL = rawL;
            }

            if (rawR > knee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((rawR - knee) / headroom);
              outR = compressed > 1.0 ? 1.0 : compressed;
              const gR = outR / rawR;
              if (gR < frameGain) frameGain = gR;
            } else if (rawR < negKnee) {
              clippedR += 1;
              frameEngaged = true;
              const compressed = knee + headroom * Math.tanh((-rawR - knee) / headroom);
              outR = compressed > 1.0 ? -1.0 : -compressed;
              const gR = -outR / -rawR;
              if (gR < frameGain) frameGain = gR;
            } else {
              outR = rawR;
            }

            curLimiterGain = frameGain;
            if (frameEngaged) {
              limiterEngaged += 1;
              if (frameGain < minLimiterGain) minLimiterGain = frameGain;
            }
          } else {
            if (rawL > 1.0) {
              clippedL += 1;
              outL = 1.0;
            } else if (rawL < -1.0) {
              clippedL += 1;
              outL = -1.0;
            } else {
              outL = rawL;
            }

            if (rawR > 1.0) {
              clippedR += 1;
              outR = 1.0;
            } else if (rawR < -1.0) {
              clippedR += 1;
              outR = -1.0;
            } else {
              outR = rawR;
            }
          }

          if (isPlanar) {
            leftOut[f] = outL;
            rightOut[f] = outR;
          } else {
            const outIdx = f * 2;
            interleavedOut[outIdx] = outL;
            interleavedOut[outIdx + 1] = outR;
          }

          if (!hasRecoveryFade) {
            const absL = outL < 0 ? -outL : outL;
            const absR = outR < 0 ? -outR : outR;
            if (absL > peakL) peakL = absL;
            if (absR > peakR) peakR = absR;
            sumSqL += outL * outL;
            sumSqR += outR * outR;
          }
        }
      }

      if (rampingMaster) {
        this._masterGain = mg;
        this._masterGainRampRemaining = mgRem;
        if (mgRem === 0) {
          this._masterGainRampStep = 0.0;
        }
      }

      if (hasRecoveryFade) {
        const total = this._recoveryFadeTotal;
        const startPos = total - this._recoveryFadeRemaining;
        const applied = isPlanar
          ? this._applyCosineFadeInChunkPlanar(leftOut, rightOut, frameCount, startPos, total)
          : this._applyCosineFadeInChunk(interleavedOut, frameCount, startPos, total);
        this._recoveryFadeRemaining -= applied;
        if (this._recoveryFadeRemaining <= 0) {
          this._recoveryFadeRemaining = 0;
          this._recoveryFadeTotal = 0;
        }
        if (isPlanar) {
          for (let f = 0; f < frameCount; f++) {
            const sL = leftOut[f];
            const sR = rightOut[f];
            const absL = sL < 0 ? -sL : sL;
            const absR = sR < 0 ? -sR : sR;
            if (absL > peakL) peakL = absL;
            if (absR > peakR) peakR = absR;
            sumSqL += sL * sL;
            sumSqR += sR * sR;
          }
        } else {
          for (let f = 0, outIdx = 0; f < frameCount; f++, outIdx += 2) {
            const sL = interleavedOut[outIdx];
            const sR = interleavedOut[outIdx + 1];
            const absL = sL < 0 ? -sL : sL;
            const absR = sR < 0 ? -sR : sR;
            if (absL > peakL) peakL = absL;
            if (absR > peakR) peakR = absR;
            sumSqL += sL * sL;
            sumSqR += sR * sR;
          }
        }
      }

      if (isPlanar) {
        const lastL = leftOut[frameCount - 1];
        const lastR = rightOut[frameCount - 1];
        this._lastOutL = lastL - lastL === 0 ? lastL : 0.0;
        this._lastOutR = lastR - lastR === 0 ? lastR : 0.0;
      } else {
        const lastBase = (frameCount - 1) * 2;
        const lastL = interleavedOut[lastBase];
        const lastR = interleavedOut[lastBase + 1];
        this._lastOutL = lastL - lastL === 0 ? lastL : 0.0;
        this._lastOutR = lastR - lastR === 0 ? lastR : 0.0;
      }

      const clipped = clippedL + clippedR;
      this._peakLeft = peakL;
      this._peakRight = peakR;
      this._peakOutputLevel = peakL > peakR ? peakL : peakR;
      this._peakLimiterGainReduction = minLimiterGain;
      this._peakLimiterCurrentGain = curLimiterGain;
      this._peakLimiterEngagedCount += limiterEngaged;
      this._rmsLeftSumSq += sumSqL;
      this._rmsRightSumSq += sumSqR;
      this._rmsFrames += frameCount;
      this._clippedLeft += clippedL;
      this._clippedRight += clippedR;
      this._clippedSamples += clipped;
      if (softClip) {
        this._softClippedSamples += clipped;
      }
      this._sanitizedNonFiniteSamples += sanitized;
      this._downmixedFrames += this._quantumDownmixed;
      this._resampledFrames += this._quantumResampled;
      this._renderedFrames += frameCount;
      this._quantaMixed += 1;
      if (zeroAllocQuantum) {
        this._zeroAllocMixQuanta += 1;
      }

      return frameCount;
    }

    /**
     * Zero-allocation core stereo mix pass into an interleaved stereo Float32Array.
     *
     * @private
     */
    _mixIntoBuffer(output, frameCount, reallocsBefore) {
      return this._mixIntoCore(output, null, null, frameCount, reallocsBefore);
    }

    /**
     * Zero-allocation stereo mix pass directly into caller-supplied planar
     * left/right Float32Array buffers (`leftBuffer.length >= frameCount`,
     * `rightBuffer.length >= frameCount`), ideal for Web Audio AudioWorklet
     * stereo outputs.
     *
     * @param {Float32Array} leftBuffer Destination left channel buffer.
     * @param {Float32Array} rightBuffer Destination right channel buffer.
     * @param {number} [frameCount] Number of stereo frames to mix.
     * @returns {number} Number of frames mixed.
     */
    mixIntoPlanar(leftBuffer, rightBuffer, frameCount) {
      if (!(leftBuffer instanceof Float32Array) || !(rightBuffer instanceof Float32Array)) {
        throw new TypeError('leftBuffer and rightBuffer must be Float32Array instances');
      }
      if (
        (!isSharedArrayBuffer(leftBuffer.buffer) && isDetachedArrayBuffer(leftBuffer.buffer)) ||
        (!isSharedArrayBuffer(rightBuffer.buffer) && isDetachedArrayBuffer(rightBuffer.buffer))
      ) {
        throw new TypeError('Planar output Float32Array backing ArrayBuffer is detached');
      }
      const maxFrames =
        leftBuffer.length < rightBuffer.length ? leftBuffer.length : rightBuffer.length;
      const frames = frameCount !== undefined ? frameCount : maxFrames;
      if (!Number.isInteger(frames) || frames < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frames}`);
      }
      if (leftBuffer.length < frames || rightBuffer.length < frames) {
        throw new RangeError(
          `Planar output buffers (${leftBuffer.length}, ${rightBuffer.length}) are smaller than required ${frames} frames`
        );
      }
      return this._mixIntoCore(null, leftBuffer, rightBuffer, frames, this._scratchReallocations);
    }

    /**
     * Zero-allocation stereo mix pass directly into a caller-supplied
     * interleaved stereo Float32Array (`targetBuffer.length >= frameCount * 2`).
     *
     * @param {Float32Array} targetBuffer Destination interleaved stereo buffer.
     * @param {number} [frameCount] Number of stereo frames to mix (defaults to `Math.floor(targetBuffer.length / 2)`).
     * @returns {number} Number of frames mixed.
     */
    mixInto(targetBuffer, frameCount) {
      if (!(targetBuffer instanceof Float32Array)) {
        throw new TypeError('targetBuffer must be a Float32Array');
      }
      if (!isSharedArrayBuffer(targetBuffer.buffer) && isDetachedArrayBuffer(targetBuffer.buffer)) {
        throw new TypeError('targetBuffer backing ArrayBuffer is detached');
      }
      const frames =
        frameCount !== undefined ? frameCount : Math.floor(targetBuffer.length / 2);
      if (!Number.isInteger(frames) || frames < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frames}`);
      }
      const sampleCount = frames * 2;
      if (targetBuffer.length < sampleCount) {
        throw new RangeError(
          `targetBuffer length (${targetBuffer.length}) is smaller than required ${sampleCount} samples`
        );
      }
      return this._mixIntoBuffer(targetBuffer, frames);
    }

    /**
     * Alias for `mixInto(targetBuffer, frameCount)`.
     *
     * @param {Float32Array} targetBuffer
     * @param {number} [frameCount]
     * @returns {number}
     */
    mix(targetBuffer, frameCount) {
      return this.mixInto(targetBuffer, frameCount);
    }

    /**
     * Alias for `mixInto(targetBuffer, frameCount)` for per-block mixing callers.
     *
     * @param {Float32Array} targetBuffer
     * @param {number} [frameCount]
     * @returns {number}
     */
    mixBlock(targetBuffer, frameCount) {
      return this.mixInto(targetBuffer, frameCount);
    }

    /**
     * Alias for `mixInto(targetBuffer, frameCount)`.
     *
     * @param {Float32Array} targetBuffer
     * @param {number} [frameCount]
     * @returns {number}
     */
    renderFramesInto(targetBuffer, frameCount) {
      return this.mixInto(targetBuffer, frameCount);
    }

    /**
     * Renders `frameCount` interleaved stereo Float32 frames from all active voices,
     * applying linear resampling, per-voice gain ramping, equal-power panning,
     * master gain, and soft-clip Math.tanh limiting. Finished non-looping voices
     * are automatically reaped.
     *
     * Pass an optional pre-allocated `targetBuffer` (or construct with
     * `{ reuseOutputBuffer: true }`) for zero per-quantum output allocations.
     *
     * @param {number} frameCount
     * @param {Float32Array} [targetBuffer] Optional caller-owned destination buffer.
     * @returns {Float32Array} Interleaved stereo Float32Array of length frameCount * 2.
     */
    renderFrames(frameCount, targetBuffer) {
      if (!Number.isInteger(frameCount) || frameCount < 0) {
        throw new RangeError(`frameCount must be a non-negative integer, got ${frameCount}`);
      }

      const sampleCount = frameCount * 2;
      if (targetBuffer !== undefined) {
        if (!(targetBuffer instanceof Float32Array)) {
          throw new TypeError('targetBuffer must be a Float32Array');
        }
        if (targetBuffer.length < sampleCount) {
          throw new RangeError(
            `targetBuffer length (${targetBuffer.length}) is smaller than required ${sampleCount} samples`
          );
        }
        if (frameCount > 0) {
          this._mixIntoBuffer(targetBuffer, frameCount);
        }
        return targetBuffer.length === sampleCount
          ? targetBuffer
          : targetBuffer.subarray(0, sampleCount);
      }

      if (this._reuseOutputBuffer) {
        const reallocsBefore = this._scratchReallocations;
        const outView = this._getScratchOutputView(sampleCount);
        if (frameCount > 0) {
          this._mixIntoBuffer(outView, frameCount, reallocsBefore);
        }
        return outView;
      }

      const output = new Float32Array(sampleCount);
      if (frameCount === 0) {
        return output;
      }
      this._mixIntoBuffer(output, frameCount, this._scratchReallocations);
      return output;
    }

    /**
     * Renders frames using pre-allocated Float32Array scratch buffers (zero
     * per-quantum allocations) and writes them into an AudioRingBuffer (from
     * audio_worker.js or any compatible ring exposing pushSamples()/write()),
     * respecting available free ring space so it never overflows.
     *
     * @param {object} audioRingBuffer AudioRingBuffer instance.
     * @param {number} [maxFrames] Optional upper bound on frames to render and push.
     * @returns {number} Number of frames written to the ring buffer.
     */
    pumpToRing(audioRingBuffer, maxFrames) {
      if (!audioRingBuffer || typeof audioRingBuffer !== 'object') {
        throw new TypeError('pumpToRing requires an AudioRingBuffer instance');
      }

      const ringUnderruns =
        typeof audioRingBuffer.underrunCount === 'number' &&
        Number.isFinite(audioRingBuffer.underrunCount) &&
        audioRingBuffer.underrunCount >= 0
          ? Math.floor(audioRingBuffer.underrunCount)
          : typeof audioRingBuffer.underruns === 'number' &&
              Number.isFinite(audioRingBuffer.underruns) &&
              audioRingBuffer.underruns >= 0
            ? Math.floor(audioRingBuffer.underruns)
            : typeof audioRingBuffer.underrunQuanta === 'number' &&
                Number.isFinite(audioRingBuffer.underrunQuanta) &&
                audioRingBuffer.underrunQuanta >= 0
              ? Math.floor(audioRingBuffer.underrunQuanta)
              : null;
      let detectedRingUnderrun = false;
      if (ringUnderruns !== null) {
        if (ringUnderruns > this._lastObservedRingUnderruns) {
          this._ringUnderrunCount += ringUnderruns - this._lastObservedRingUnderruns;
          detectedRingUnderrun = true;
        }
        this._lastObservedRingUnderruns = ringUnderruns;
      }

      const hasPushSamples = typeof audioRingBuffer.pushSamples === 'function';
      const hasWrite = !hasPushSamples && typeof audioRingBuffer.write === 'function';
      if (!hasPushSamples && !hasWrite) {
        throw new TypeError('audioRingBuffer must implement pushSamples() or write()');
      }

      let free;
      if (typeof audioRingBuffer.freeFrames === 'function') {
        free = audioRingBuffer.freeFrames();
      } else if (typeof audioRingBuffer.availableWrite === 'function') {
        free = audioRingBuffer.availableWrite();
      } else if (
        typeof audioRingBuffer.capacityFrames === 'number' &&
        typeof audioRingBuffer.availableFrames === 'function'
      ) {
        free = Math.max(0, audioRingBuffer.capacityFrames - audioRingBuffer.availableFrames());
      } else if (typeof maxFrames === 'number') {
        free = maxFrames;
      } else {
        throw new TypeError('Cannot determine available free space on audioRingBuffer');
      }

      let framesToRender = Math.max(0, Math.floor(free));
      if (maxFrames !== undefined && maxFrames !== null) {
        if (!Number.isInteger(maxFrames) || maxFrames < 0) {
          throw new RangeError(`maxFrames must be a non-negative integer, got ${maxFrames}`);
        }
        framesToRender = Math.min(framesToRender, maxFrames);
      }

      if (detectedRingUnderrun && this._underrunRampFrames > 0) {
        this._pumpRecoveryFadeTotal = this._underrunRampFrames;
        this._pumpRecoveryFadeRemaining = this._underrunRampFrames;
        this._recoveryFadeIns += 1;
        this._resumeFadeIns += 1;
      }

      if (framesToRender <= 0) {
        return 0;
      }

      const ringChannels =
        Number.isInteger(audioRingBuffer.channels) && audioRingBuffer.channels > 0
          ? audioRingBuffer.channels
          : DEFAULT_CHANNELS;

      if (ringChannels !== 1 && ringChannels !== 2) {
        throw new RangeError(`Unsupported audioRingBuffer channel count: ${ringChannels}`);
      }

      const canPushWithFrameCount =
        hasPushSamples && audioRingBuffer.pushSamples.length >= 2;
      const chunkCap = this._maxScratchFrames;
      let totalWritten = 0;
      let remaining = framesToRender;

      while (remaining > 0) {
        const chunkFrames = remaining <= chunkCap ? remaining : chunkCap;
        const reallocsBefore = this._scratchReallocations;
        let outBuf;
        if (canPushWithFrameCount) {
          this._ensureScratchCapacity(chunkFrames * 2);
          outBuf = this._outputScratch;
        } else {
          outBuf = this._getScratchOutputView(chunkFrames * 2);
        }
        let monoBuf = null;
        if (ringChannels === 1) {
          if (canPushWithFrameCount) {
            this._ensureMonoScratchCapacity(chunkFrames);
            monoBuf = this._monoScratch;
          } else {
            monoBuf = this._getMonoScratchView(chunkFrames);
          }
        }

        this._mixIntoBuffer(outBuf, chunkFrames, reallocsBefore);

        if (this._pumpRecoveryFadeRemaining > 0) {
          const total = this._pumpRecoveryFadeTotal;
          const startPos = total - this._pumpRecoveryFadeRemaining;
          const applied = this._applyCosineFadeInChunk(outBuf, chunkFrames, startPos, total);
          this._pumpRecoveryFadeRemaining -= applied;
          if (this._pumpRecoveryFadeRemaining <= 0) {
            this._pumpRecoveryFadeRemaining = 0;
            this._pumpRecoveryFadeTotal = 0;
          }
          const lastBase = (chunkFrames - 1) * 2;
          const lastL = outBuf[lastBase];
          const lastR = outBuf[lastBase + 1];
          this._lastOutL = lastL - lastL === 0 ? lastL : 0.0;
          this._lastOutR = lastR - lastR === 0 ? lastR : 0.0;
        }

        let written;
        if (ringChannels === 2) {
          written = canPushWithFrameCount
            ? audioRingBuffer.pushSamples(outBuf, chunkFrames)
            : hasPushSamples
              ? audioRingBuffer.pushSamples(outBuf)
              : audioRingBuffer.write(outBuf);
        } else {
          for (let f = 0; f < chunkFrames; f++) {
            const base = f * 2;
            monoBuf[f] = (outBuf[base] + outBuf[base + 1]) * 0.5;
          }
          written = canPushWithFrameCount
            ? audioRingBuffer.pushSamples(monoBuf, chunkFrames)
            : hasPushSamples
              ? audioRingBuffer.pushSamples(monoBuf)
              : audioRingBuffer.write(monoBuf);
        }

        totalWritten += written;
        remaining -= chunkFrames;
        if (written < chunkFrames) {
          break;
        }
      }

      return totalWritten;
    }

    /**
     * Clears all mixer telemetry and per-bus metering accumulators (`peakLeft`,
     * `peakRight`, `rmsLeft`, `rmsRight`, `clippedSamples`, `zeroAllocMixQuanta`,
     * limiter/underrun/fade counters, etc.) without disturbing active voices,
     * gain/mute state, or pre-allocated scratch buffers.
     */
    resetStats() {
      this._renderedFrames = 0;
      this._quantaMixed = 0;
      this._zeroAllocMixQuanta = 0;
      this._downmixedFrames = 0;
      this._resampledFrames = 0;
      this._ringUnderrunCount = 0;
      this._manualUnderrunQuanta = 0;
      this._underrunFadeOuts = 0;
      this._recoveryFadeIns = 0;
      this._resumeFadeIns = 0;
      this._peakLeft = 0.0;
      this._peakRight = 0.0;
      this._peakOutputLevel = 0.0;
      this._peakLimiterGainReduction = 1.0;
      this._peakLimiterCurrentGain = this._peakLimiter.currentGain;
      this._peakLimiterEngagedCount = 0;
      this._peakLimiter.resetStats();
      this._rmsLeftSumSq = 0.0;
      this._rmsRightSumSq = 0.0;
      this._rmsFrames = 0;
      this._clippedLeft = 0;
      this._clippedRight = 0;
      this._clippedSamples = 0;
      this._softClippedSamples = 0;
      this._sanitizedNonFiniteSamples = 0;
      this._scratchReallocations = 0;
      this._gainRampsStarted = 0;
      this._voicePoolReuses = 0;
      this._voicesStolen = 0;
      this._activeVoicePeak = this._countActiveVoices();
    }

    /**
     * Resets mixer voices (unless `{ clearVoices: false }`) and zeroes all mix
     * telemetry counters while retaining pre-allocated scratch buffers.
     *
     * @param {object} [options]
     * @param {boolean} [options.clearVoices=true] When true, clears all registered voices.
     */
    reset(options = {}) {
      const clearVoices =
        options && options.clearVoices !== undefined ? Boolean(options.clearVoices) : true;
      if (clearVoices) {
        const list = this._voiceList;
        for (let i = 0; i < list.length; i++) {
          this._recycleVoice(list[i]);
        }
        this._voices.clear();
        this._voiceList.length = 0;
      }
      this._finishedIds.length = 0;
      if (this._mixScratch.length > 0) {
        this._mixScratch.fill(0.0);
      }
      if (this._outputScratch.length > 0) {
        this._outputScratch.fill(0.0);
      }
      if (this._monoScratch.length > 0) {
        this._monoScratch.fill(0.0);
      }
      const effectiveTarget = this._muted ? 0.0 : this._masterGainUnmuted;
      this._masterGain = effectiveTarget;
      this._masterGainTarget = effectiveTarget;
      this._masterGainRampRemaining = 0;
      this._masterGainRampStep = 0.0;
      this._lastObservedRingUnderruns = 0;
      this._recoveryFadeRemaining = 0;
      this._recoveryFadeTotal = 0;
      this._pumpRecoveryFadeRemaining = 0;
      this._pumpRecoveryFadeTotal = 0;
      this._underrunFadeOutPos = 0;
      this._underrunFadeOutTotal = 0;
      this._underrunFadeStartL = 0.0;
      this._underrunFadeStartR = 0.0;
      this._lastOutL = 0.0;
      this._lastOutR = 0.0;
      this._peakLimiter.reset();
      this.resetStats();
    }

    /**
     * Tears down voices, pooled voice objects, scratch backing buffers, cached
     * subarray views, and limiter/ramp state. Safe to call multiple times
     * (idempotent) on worker shutdown or device loss.
     */
    destroy() {
      this.reset({ clearVoices: true });
      this._voicePool.length = 0;
      this._mixScratch = this._emptyFloat32;
      this._busLeftScratch = this._emptyFloat32;
      this._busRightScratch = this._emptyFloat32;
      this._outputScratch = this._emptyFloat32;
      this._outputScratchView = this._emptyFloat32;
      this._outputScratchViewLen = 0;
      this._outputScratchViewCache = Object.create(null);
      this._outputScratchViewCacheSize = 0;
      this._monoScratch = this._emptyFloat32;
      this._monoScratchView = this._emptyFloat32;
      this._monoScratchViewLen = 0;
      this._monoScratchViewCache = Object.create(null);
      this._monoScratchViewCacheSize = 0;
    }

    /**
     * Returns sanitized mixer diagnostics and per-bus peak/RMS/clip telemetry.
     * Pass an optional `out` object to populate in place with zero allocations.
     *
     * @param {object} [out]
     */
    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      let activeVoices = 0;
      let playingVoices = 0;
      let pausedVoices = 0;
      const list = this._voiceList;
      for (let i = 0; i < list.length; i++) {
        const voice = list[i];
        if (!voice.stopped && !voice.finished) {
          activeVoices += 1;
          if (voice.paused) {
            pausedVoices += 1;
          } else {
            playingVoices += 1;
          }
        }
      }

      const totalUnderruns = sanitizeCount(this._ringUnderrunCount + this._manualUnderrunQuanta);
      const peakLeft = sanitizeUnitLevel(this._peakLeft);
      const peakRight = sanitizeUnitLevel(this._peakRight);
      const peakLevel = peakLeft > peakRight ? peakLeft : peakRight;
      const rmsFrames = sanitizeCount(this._rmsFrames);
      const rmsLeft =
        rmsFrames > 0
          ? sanitizeUnitLevel(Math.sqrt(sanitizeFiniteNonNeg(this._rmsLeftSumSq) / rmsFrames))
          : 0;
      const rmsRight =
        rmsFrames > 0
          ? sanitizeUnitLevel(Math.sqrt(sanitizeFiniteNonNeg(this._rmsRightSumSq) / rmsFrames))
          : 0;
      const clippedLeft = sanitizeCount(this._clippedLeft);
      const clippedRight = sanitizeCount(this._clippedRight);
      const clippedSamples = sanitizeCount(this._clippedSamples);
      const softClippedSamples = sanitizeCount(this._softClippedSamples);
      const sanitizedNonFiniteSamples = sanitizeCount(this._sanitizedNonFiniteSamples);
      const renderedFrames = sanitizeCount(this._renderedFrames);
      const activeVoicePeak = sanitizeCount(this._activeVoicePeak);
      const effectiveGain = sanitizeFiniteNonNeg(this._masterGain);
      const peakLimiterGainReduction =
        typeof this._peakLimiterGainReduction === 'number' &&
        Number.isFinite(this._peakLimiterGainReduction) &&
        this._peakLimiterGainReduction >= 0
          ? this._peakLimiterGainReduction > 1.0
            ? 1.0
            : this._peakLimiterGainReduction
          : 1.0;
      const peakLimiterCurrentGain =
        typeof this._peakLimiterCurrentGain === 'number' &&
        Number.isFinite(this._peakLimiterCurrentGain) &&
        this._peakLimiterCurrentGain >= 0
          ? this._peakLimiterCurrentGain > 1.0
            ? 1.0
            : this._peakLimiterCurrentGain
          : 1.0;

      target.activeVoices = activeVoices;
      target.playingVoices = playingVoices;
      target.pausedVoices = pausedVoices;
      target.totalVoices = this._voices.size;
      target.maxVoices = this.maxVoices;
      target.voicePoolReuses = sanitizeCount(this._voicePoolReuses);
      target.voicesStolen = sanitizeCount(this._voicesStolen);
      target.sampleRate = this.sampleRate;
      target.channels = this.channels;
      target.masterGain = effectiveGain;
      target.masterGainTarget = sanitizeFiniteNonNeg(this._masterGainTarget);
      target.volume = sanitizeFiniteNonNeg(this._masterGainUnmuted);
      target.muted = Boolean(this._muted);
      target.effectiveGain = effectiveGain;
      target.gainRampActive = this._masterGainRampRemaining > 0;
      target.gainRampsStarted = sanitizeCount(this._gainRampsStarted);
      target.softClip = this._softClip;
      target.limiterKnee = this._peakLimiterEnabled ? this._peakLimiter.knee : this._limiterKnee;
      target.peakLimiterEnabled = Boolean(this._peakLimiterEnabled);
      target.peakLimiterCeiling = this._peakLimiterEnabled ? this._peakLimiter.ceiling : 1.0;
      target.peakLimiterGainReduction = peakLimiterGainReduction;
      target.peakLimiterCurrentGain = peakLimiterCurrentGain;
      target.peakLimiterEngagedCount = sanitizeCount(this._peakLimiterEngagedCount);
      target.gainRampFrames = this._defaultGainRampFrames;
      target.volumeRampFrames = this._volumeRampFrames;
      target.underrunRampFrames = this._underrunRampFrames;
      target.framesMixed = renderedFrames;
      target.renderedFrames = renderedFrames;
      target.quantaMixed = sanitizeCount(this._quantaMixed);
      target.zeroAllocMixQuanta = sanitizeCount(this._zeroAllocMixQuanta);
      target.downmixedFrames = sanitizeCount(this._downmixedFrames);
      target.resampledFrames = sanitizeCount(this._resampledFrames);
      target.underrunQuanta = totalUnderruns;
      target.underrunCount = totalUnderruns;
      target.underrunFadeOuts = sanitizeCount(this._underrunFadeOuts);
      target.recoveryFadeIns = sanitizeCount(this._recoveryFadeIns);
      target.resumeFadeIns = sanitizeCount(this._resumeFadeIns);
      target.peakLeft = peakLeft;
      target.peakRight = peakRight;
      target.rmsLeft = rmsLeft;
      target.rmsRight = rmsRight;
      target.peakLevel = peakLevel;
      target.peakOutputLevel = peakLevel;
      target.clippedLeft = clippedLeft;
      target.clippedRight = clippedRight;
      target.clippedSamples = clippedSamples;
      target.softClippedSamples = softClippedSamples;
      target.sanitizedNonFiniteSamples = sanitizedNonFiniteSamples;
      target.nanSanitizedSamples = sanitizedNonFiniteSamples;
      target.nonFiniteSanitized = sanitizedNonFiniteSamples;
      target.peakVoices = activeVoicePeak;
      target.activeVoicePeak = activeVoicePeak;
      target.scratchCapacityFrames = this._mixScratch.length >>> 1;
      target.maxScratchFrames = this._maxScratchFrames;
      target.scratchReallocations = sanitizeCount(this._scratchReallocations);
      return target;
    }
  }

  const exportsObj = {
    AudioMixer,
    SoftKneePeakLimiter,
    decodePcm16,
    decodeImaAdpcm,
    softClipSample,
    softLimitSample,
    sanitizeAndSoftLimitBuffer,
    applyFadeRamp,
    downmixToStereo,
    downmixToStereoInto,
    resampleLinear,
    DEFAULT_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    MAX_SAMPLE_RATE,
    MAX_RESAMPLE_RATIO,
    DEFAULT_MAX_RESAMPLE_FRAMES,
    DEFAULT_CHANNELS,
    DEFAULT_MAX_VOICES,
    MAX_VOICES_LIMIT,
    DEFAULT_QUANTUM_FRAMES,
    DEFAULT_INITIAL_BUFFER_FRAMES,
    DEFAULT_MAX_SCRATCH_FRAMES,
    DEFAULT_GAIN_RAMP_FRAMES,
    DEFAULT_UNDERRUN_RAMP_FRAMES,
    DEFAULT_SOFT_CLIP_KNEE,
    DEFAULT_SOFT_LIMIT_KNEE,
    DEFAULT_PEAK_LIMITER_KNEE,
    DEFAULT_PEAK_LIMITER_CEILING,
    DEFAULT_PEAK_LIMITER_ATTACK_MS,
    DEFAULT_PEAK_LIMITER_RELEASE_MS,
    ITU_BS775_CENTER_GAIN,
    ITU_BS775_SURROUND_GAIN,
    ITU_BS775_LFE_GAIN,
    SUPPORTED_VOICE_CHANNELS,
    IMA_INDEX_TABLE,
    IMA_STEP_TABLE,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6AudioMixer = exportsObj;
  } else if (root) {
    root.PlayGta6AudioMixer = exportsObj;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
