'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const dsp = require('../web/workers/audio_dsp_kernels.js');
const ringProto = require('../web/workers/audio_ring_protocol.js');
const audioWorklet = require('../web/workers/audio_worklet_processor.js');
const audioMixerMod = require('../web/workers/audio_mixer.js');
const audioWorkerMod = require('../web/workers/audio_worker.js');

const {
  resampleLinear,
  PcmScratchPool,
} = dsp;

const {
  AudioRingBuffer,
  GuestPcmRingReader,
  sanitizeTransferList,
  HDR_READ_CURSOR,
} = ringProto;

const { PlayGta6AudioWorkletProcessor } = audioWorklet;
const { AudioMixer, decodeImaAdpcm } = audioMixerMod;
const { AudioMixerWorker } = audioWorkerMod;

// Helper: build an in-memory guest PCM ring SAB + write interleaved stereo frames.
function createGuestRing(capacityFrames, sampleRate = 48000, channels = 2) {
  const capacitySamples = capacityFrames * channels;
  const dataByteOffset = 16;
  const totalBytes = dataByteOffset + capacitySamples * Float32Array.BYTES_PER_ELEMENT;
  const sab = new SharedArrayBuffer(totalBytes);
  const ctrl = new Uint32Array(sab, 0, 4);
  const samples = new Float32Array(sab, dataByteOffset, capacitySamples);
  ctrl[0] = 0; // read_index (sample units)
  ctrl[1] = 0; // write_index (sample units)

  function writeFrames(interleaved) {
    const sampleCount = interleaved.length;
    const mask = capacitySamples - 1;
    const w = Atomics.load(ctrl, 1) >>> 0;
    for (let i = 0; i < sampleCount; i++) {
      samples[(w + i) & mask] = interleaved[i];
    }
    Atomics.store(ctrl, 1, (w + sampleCount) >>> 0);
  }

  return {
    sab,
    ctrl,
    samples,
    capacityFrames,
    capacitySamples,
    sampleRate,
    channels,
    writeFrames,
    descriptor: {
      sab,
      dataByteOffset,
      readIndexByteOffset: 0,
      writeIndexByteOffset: 4,
      capacitySamples,
      sampleRate,
      channels,
    },
  };
}

// Helper: generate stereo sine/cosine waveform.
function makeStereoSine(frames, sampleRate, freqL = 440, freqR = 660, amp = 0.75) {
  const out = new Float32Array(frames * 2);
  const wL = (2 * Math.PI * freqL) / sampleRate;
  const wR = (2 * Math.PI * freqR) / sampleRate;
  for (let i = 0; i < frames; i++) {
    out[i * 2] = Math.sin(wL * i) * amp;
    out[i * 2 + 1] = Math.cos(wR * i) * amp;
  }
  return out;
}

// Independent IMA-ADPCM reference decoder (direct specification tables).
const REF_IMA_INDEX_TABLE = [
  -1, -1, -1, -1, 2, 4, 6, 8,
  -1, -1, -1, -1, 2, 4, 6, 8,
];
const REF_IMA_STEP_TABLE = [
  7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
  50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
  253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
  1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
  3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
  11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
  32767,
];

function refStepImaNibble(nibble, state) {
  const step = REF_IMA_STEP_TABLE[state.stepIndex];
  let diff = step >> 3;
  if (nibble & 1) diff += step >> 2;
  if (nibble & 2) diff += step >> 1;
  if (nibble & 4) diff += step;
  let pred = nibble & 8 ? state.predictor - diff : state.predictor + diff;
  if (pred > 32767) pred = 32767;
  else if (pred < -32768) pred = -32768;
  let idx = state.stepIndex + REF_IMA_INDEX_TABLE[nibble & 0x0f];
  if (idx < 0) idx = 0;
  else if (idx > 88) idx = 88;
  state.predictor = pred;
  state.stepIndex = idx;
  return pred * (1.0 / 32768.0);
}

function refDecodeImaRaw(bytes, channels, initPred, initIdx) {
  const totalSamples = bytes.length * 2;
  const out = new Float32Array(totalSamples);
  const states = Array.from({ length: channels }, () => ({
    predictor: initPred,
    stepIndex: initIdx,
  }));
  let outIdx = 0;
  let ch = 0;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    out[outIdx++] = refStepImaNibble(b & 0x0f, states[ch]);
    ch = (ch + 1) % channels;
    out[outIdx++] = refStepImaNibble((b >>> 4) & 0x0f, states[ch]);
    ch = (ch + 1) % channels;
  }
  return out;
}

function refDecodeImaBlockAligned(bytes, channels, blockAlign) {
  const headerBytes = channels * 4;
  const numBlocks = Math.floor(bytes.length / blockAlign);
  const payloadBytesPerBlock = blockAlign - headerBytes;
  const payloadFramesPerBlock = Math.floor((payloadBytesPerBlock * 2) / channels);
  const framesPerBlock = 1 + payloadFramesPerBlock;
  const out = new Float32Array(numBlocks * framesPerBlock * channels);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let outSample = 0;

  for (let blk = 0; blk < numBlocks; blk++) {
    const base = blk * blockAlign;
    const states = [];
    for (let c = 0; c < channels; c++) {
      const pred = dv.getInt16(base + c * 4, true);
      const rawIdx = bytes[base + c * 4 + 2];
      const idx = rawIdx > 88 ? 88 : rawIdx;
      states.push({ predictor: pred, stepIndex: idx });
      out[outSample++] = pred * (1.0 / 32768.0);
    }
    if (channels === 1) {
      let off = base + 4;
      const end = base + blockAlign;
      while (off < end) {
        const b = bytes[off++];
        out[outSample++] = refStepImaNibble(b & 0x0f, states[0]);
        out[outSample++] = refStepImaNibble((b >>> 4) & 0x0f, states[0]);
      }
    } else {
      const wordsPerGroup = channels * 4;
      let off = base + headerBytes;
      const end = base + blockAlign;
      while (off + wordsPerGroup <= end) {
        const chunkBase = outSample;
        for (let c = 0; c < channels; c++) {
          let f = 0;
          for (let byteIdx = 0; byteIdx < 4; byteIdx++) {
            const b = bytes[off++];
            out[chunkBase + f * channels + c] = refStepImaNibble(b & 0x0f, states[c]);
            f++;
            out[chunkBase + f * channels + c] = refStepImaNibble((b >>> 4) & 0x0f, states[c]);
            f++;
          }
        }
        outSample += 8 * channels;
      }
    }
  }
  return out;
}

// =============================================================================
// 1. audio_dsp_kernels.js fixes
// =============================================================================

test('audio_dsp_kernels: streaming Catmull-Rom is C1-smooth across chunk boundaries (< 1e-5 vs contiguous)', () => {
  const cases = [
    { srcRate: 44100, dstRate: 48000, chunkFrames: 441, freqL: 440, freqR: 880 },
    { srcRate: 44100, dstRate: 48000, chunkFrames: 256, freqL: 1000, freqR: 750 },
    { srcRate: 48000, dstRate: 44100, chunkFrames: 480, freqL: 440, freqR: 660 },
    { srcRate: 48000, dstRate: 44100, chunkFrames: 128, freqL: 1000, freqR: 500 },
  ];

  for (const tc of cases) {
    const totalFrames = tc.chunkFrames * 8;
    const fullSrc = makeStereoSine(totalFrames, tc.srcRate, tc.freqL, tc.freqR, 0.8);
    const fullRef = resampleLinear(fullSrc, 2, tc.srcRate, tc.dstRate, {
      srcFrames: totalFrames,
      state: null,
      maxOutputFrames: totalFrames * 2,
    });

    const state = { phase: 0, prevCount: 0, prevChannels: 0 };
    const chunks = [];
    const boundaryIndices = [];
    let totalOutFrames = 0;

    for (let offset = 0; offset < totalFrames; offset += tc.chunkFrames) {
      const len = Math.min(tc.chunkFrames, totalFrames - offset);
      const slice = fullSrc.subarray(offset * 2, (offset + len) * 2);
      const out = resampleLinear(slice, 2, tc.srcRate, tc.dstRate, {
        srcFrames: len,
        state,
        maxOutputFrames: len * 2,
      });
      if (totalOutFrames > 0) {
        boundaryIndices.push(totalOutFrames);
      }
      chunks.push(out.slice());
      totalOutFrames += out.length / 2;
    }

    const stitched = new Float32Array(totalOutFrames * 2);
    let writeOff = 0;
    for (const c of chunks) {
      stitched.set(c, writeOff);
      writeOff += c.length;
    }

    const compareFrames = Math.min(totalOutFrames, fullRef.length / 2) - 2;
    assert.ok(compareFrames > 100, 'should produce ample comparable frames');

    let maxDiff = 0;
    let maxBoundaryDiff = 0;
    const boundarySet = new Set();
    for (const b of boundaryIndices) {
      for (let d = -2; d <= 2; d++) boundarySet.add(b + d);
    }

    for (let f = 2; f < compareFrames; f++) {
      for (let c = 0; c < 2; c++) {
        const diff = Math.abs(stitched[f * 2 + c] - fullRef[f * 2 + c]);
        if (diff > maxDiff) maxDiff = diff;
        if (boundarySet.has(f) && diff > maxBoundaryDiff) {
          maxBoundaryDiff = diff;
        }
      }
    }

    assert.ok(
      maxDiff < 1e-5,
      `${tc.srcRate}->${tc.dstRate} (${tc.freqL}Hz, chunk=${tc.chunkFrames}): maxDiff=${maxDiff} >= 1e-5`
    );
    assert.ok(
      maxBoundaryDiff < 1e-5,
      `${tc.srcRate}->${tc.dstRate} boundary spike: maxBoundaryDiff=${maxBoundaryDiff} >= 1e-5`
    );
  }
});

test('audio_dsp_kernels: stereo softClip === true fast path matches generic multi-channel path bit-for-bit', () => {
  const frames = 256;
  const stereo = new Float32Array(frames * 2);
  const quad = new Float32Array(frames * 4);
  for (let i = 0; i < frames; i++) {
    let l = Math.sin(i * 0.13) * 1.85;
    let r = Math.cos(i * 0.19) * 2.15;
    if (i === 17) l = Number.NaN;
    if (i === 43) r = Number.POSITIVE_INFINITY;
    if (i === 91) l = Number.NEGATIVE_INFINITY;
    if (i === 120) r = -0.0;
    stereo[i * 2] = l;
    stereo[i * 2 + 1] = r;
    quad[i * 4] = l;
    quad[i * 4 + 1] = r;
    quad[i * 4 + 2] = l * 0.5;
    quad[i * 4 + 3] = r * 0.5;
  }

  for (const knee of [0.85, 0.9, 1.0]) {
    const statsStereo = {};
    const statsQuad = {};
    const outStereo = resampleLinear(stereo, 2, 44100, 48000, {
      srcFrames: frames,
      state: { phase: 0, prevCount: 0, prevChannels: 0 },
      maxOutputFrames: 512,
      softClip: true,
      limiterKnee: knee,
      stats: statsStereo,
    });
    const outQuad = resampleLinear(quad, 4, 44100, 48000, {
      srcFrames: frames,
      state: { phase: 0, prevCount: 0, prevChannels: 0 },
      maxOutputFrames: 512,
      softClip: true,
      limiterKnee: knee,
      stats: statsQuad,
    });

    const outFrames = outStereo.length / 2;
    assert.equal(outFrames, outQuad.length / 4);
    assert.ok(statsStereo.nanSanitizedSamples > 0);
    assert.ok(statsStereo.clippedSamples > 0);

    for (let f = 0; f < outFrames; f++) {
      const sL = outStereo[f * 2];
      const sR = outStereo[f * 2 + 1];
      const qL = outQuad[f * 4];
      const qR = outQuad[f * 4 + 1];
      assert.ok(Number.isFinite(sL) && Math.abs(sL) <= 1.0);
      assert.ok(Number.isFinite(sR) && Math.abs(sR) <= 1.0);
      assert.equal(
        sL,
        qL,
        `knee=${knee} frame=${f} L mismatch: stereo=${sL} vs generic=${qL}`
      );
      assert.equal(
        sR,
        qR,
        `knee=${knee} frame=${f} R mismatch: stereo=${sR} vs generic=${qR}`
      );
    }
  }
});

test('audio_dsp_kernels: returnBacking returns caller/scratch backing with zero subarray allocations and exact outputFrames', () => {
  const pool = new PcmScratchPool();
  const backing = pool.acquireFloat32Backing('resample', 1024 * 2);
  const src = makeStereoSine(441, 44100, 440, 660, 0.6);
  const state = { phase: 0, prevCount: 0, prevChannels: 0 };
  const stats = { outputFrames: 0, resampledFrames: 0, nanSanitizedSamples: 0, clippedSamples: 0 };

  const origSubarray = Float32Array.prototype.subarray;
  let subarrayCalls = 0;
  Float32Array.prototype.subarray = function (...args) {
    subarrayCalls++;
    return origSubarray.apply(this, args);
  };
  try {
    // Resampled path
    const res1 = resampleLinear(src, 2, 44100, 48000, {
      srcFrames: 441,
      state,
      maxOutputFrames: 1024,
      output: backing,
      returnBacking: true,
      stats,
    });
    assert.equal(res1, backing, 'should return exact caller backing Float32Array');
    assert.equal(stats.outputFrames, 479);
    assert.equal(subarrayCalls, 0, 'resampled returnBacking must not call subarray');

    // Same-rate path
    const res2 = resampleLinear(src, 2, 48000, 48000, {
      srcFrames: 441,
      state: null,
      maxOutputFrames: 1024,
      output: backing,
      returnBacking: true,
      stats,
    });
    assert.equal(res2, backing, 'same-rate returnBacking must return backing');
    assert.equal(stats.outputFrames, 441);
    assert.equal(subarrayCalls, 0, 'same-rate returnBacking must not call subarray');

    // Empty path
    const res3 = resampleLinear(src, 2, 44100, 48000, {
      srcFrames: 0,
      state,
      maxOutputFrames: 1024,
      output: backing,
      returnBacking: true,
      stats,
    });
    assert.equal(res3, backing);
    assert.equal(stats.outputFrames, 0);
    assert.equal(subarrayCalls, 0);
  } finally {
    Float32Array.prototype.subarray = origSubarray;
  }
});

// =============================================================================
// 2. audio_ring_protocol.js fixes
// =============================================================================

test('audio_ring_protocol: GuestPcmRingReader.trimToFrames zero-divisor guard produces zero NaNs when knee === 1.0', () => {
  const ring = createGuestRing(1024, 48000, 2);
  // Write 600 frames containing out-of-range samples, NaNs, and infinities right around the trim tail.
  const src = new Float32Array(600 * 2);
  for (let i = 0; i < 600; i++) {
    src[i * 2] = i % 7 === 0 ? Number.NaN : i % 5 === 0 ? 2.75 : -1.8;
    src[i * 2 + 1] = i % 11 === 0 ? Number.POSITIVE_INFINITY : i % 3 === 0 ? -3.5 : 1.9;
  }
  ring.writeFrames(src);

  const reader = new GuestPcmRingReader(ring.descriptor);
  // Read 16 frames first so _hasActiveAudio is true and trimToFrames engages crossfade capture.
  reader.readInto(new Float32Array(16 * 2), 16, { softClip: true, limiterKnee: 1.0 });
  // DEFAULT_SOFT_CLIP_KNEE is 1.0 (headroom === 0.0) — previously divided by 0.0 -> NaN!
  const trimmed = reader.trimToFrames(128, 64);
  assert.ok(trimmed > 0, `expected trimmed > 0, got ${trimmed}`);
  assert.ok(reader._pendingTrimXfadeFrames > 0, 'crossfade tail must be captured');

  for (let i = 0; i < reader._pendingTrimXfadeFrames * 2; i++) {
    const v = reader._trimXfadeSamples[i];
    assert.ok(Number.isFinite(v), `_trimXfadeSamples[${i}] must be finite, got ${v}`);
    assert.ok(Math.abs(v) <= 1.0, `_trimXfadeSamples[${i}] must be within [-1, 1], got ${v}`);
  }

  const out = new Float32Array(128 * 2);
  const res = reader.readInto(out, 128, { softClip: true, limiterKnee: 1.0 });
  assert.equal(res.framesRead, 128);
  for (let i = 0; i < out.length; i++) {
    assert.ok(Number.isFinite(out[i]), `post-trim readInto out[${i}] must be finite, got ${out[i]}`);
    assert.ok(Math.abs(out[i]) <= 1.0, `post-trim readInto out[${i}] out of [-1, 1]: ${out[i]}`);
  }
});

test('audio_ring_protocol: AudioRingBuffer preSanitized uses native TypedArray.set and zero subarray calls', () => {
  const ring = AudioRingBuffer.create(512, 2);
  const exactChunk = makeStereoSine(128, 48000, 440, 880, 0.5);

  const origSet = Float32Array.prototype.set;
  const origSubarray = Float32Array.prototype.subarray;
  let setCalls = 0;
  let subarrayCalls = 0;
  Float32Array.prototype.set = function (...args) {
    setCalls++;
    return origSet.apply(this, args);
  };
  Float32Array.prototype.subarray = function (...args) {
    subarrayCalls++;
    return origSubarray.apply(this, args);
  };
  try {
    // 1. Contiguous exact-length push -> should take native TypedArray.set fast path!
    const r1 = ring.pushSamples(exactChunk, { frameCount: 128, preSanitized: true });
    assert.equal(r1, 128);
    assert.ok(setCalls >= 1, 'exact contiguous preSanitized push must call TypedArray.set');
    assert.equal(subarrayCalls, 0, 'preSanitized push must never allocate via subarray');

    // 2. Oversized backing buffer + wrap-around push -> zero subarray calls, exact sample fidelity.
    const backing = new Float32Array(512 * 2);
    const wrapChunk = makeStereoSine(300, 48000, 330, 550, 0.6);
    origSet.call(backing, wrapChunk, 0);
    // Advance read cursor slightly so the next push wraps across ring end (512).
    const pulled = new Float32Array(128 * 2);
    ring.pullSamples(pulled, 128);
    for (let i = 0; i < exactChunk.length; i++) {
      assert.equal(pulled[i], exactChunk[i], `exact chunk sample ${i} mismatch`);
    }

    // Push 300 frames from 512-frame backing twice (second push wraps around capacity=512).
    const r2 = ring.pushSamples(backing, { frameCount: 300, preSanitized: true });
    assert.equal(r2, 300);
    const pull2 = new Float32Array(200 * 2);
    ring.pullSamples(pull2, 200);
    const r3 = ring.pushSamples(backing, { frameCount: 300, preSanitized: true });
    assert.equal(r3, 300);
    assert.equal(subarrayCalls, 0, 'wrapped/backing preSanitized pushes must never call subarray');

    const pullRest = new Float32Array(400 * 2);
    const pulledRest = ring.pullSamples(pullRest, 400);
    assert.equal(pulledRest, 400);
    // First 100 frames are tail of r2 (frames 200..299), next 300 frames are all of r3 (0..299).
    for (let i = 0; i < 100 * 2; i++) {
      assert.equal(pullRest[i], wrapChunk[200 * 2 + i]);
    }
    for (let i = 0; i < 300 * 2; i++) {
      assert.equal(pullRest[100 * 2 + i], wrapChunk[i]);
    }
  } finally {
    Float32Array.prototype.set = origSet;
    Float32Array.prototype.subarray = origSubarray;
  }
});

test('audio_ring_protocol: sanitizeTransferList 1-buffer fast path and AudioRingBuffer CAS convergence', () => {
  const ab = new ArrayBuffer(32);
  const sab = new SharedArrayBuffer(32);
  const view = new Float32Array(ab);

  assert.deepEqual(sanitizeTransferList([ab]), [ab]);
  assert.deepEqual(sanitizeTransferList([view]), []);
  assert.deepEqual(sanitizeTransferList([sab]), []);
  assert.deepEqual(sanitizeTransferList([null]), []);

  // Detached buffer check via structuredClone transfer.
  const detachMe = new ArrayBuffer(16);
  structuredClone(detachMe, { transfer: [detachMe] });
  assert.deepEqual(sanitizeTransferList([detachMe]), []);

  // CAS convergence on pullSamples under heavy contention (> 4 CAS failures).
  const ring = AudioRingBuffer.create(256, 2);
  const pcm = makeStereoSine(128, 48000, 440, 880, 0.5);
  ring.pushSamples(pcm, { frameCount: 128, preSanitized: true });

  const origCas = Atomics.compareExchange;
  let injectedFailures = 0;
  Atomics.compareExchange = function (arr, idx, expected, replacement) {
    if (idx === HDR_READ_CURSOR && injectedFailures < 6) {
      injectedFailures++;
      return (expected - 1) | 0; // force retry without advancing cursor
    }
    return origCas.call(Atomics, arr, idx, expected, replacement);
  };
  try {
    const out = new Float32Array(128 * 2);
    const res = ring.pullSamples(out, 128);
    assert.equal(res, 128);
    assert.equal(injectedFailures, 6);
    assert.equal(ring.availableFrames(), 0, 'CAS must converge and advance read cursor after 6 failures');
  } finally {
    Atomics.compareExchange = origCas;
  }
});

// =============================================================================
// 3. audio_worker.js fixes
// =============================================================================

test('audio_worker: resets _guestResamplerState on underrun, overrun, and backlog trim', () => {
  const guest = createGuestRing(2048, 44100, 2);
  const outRing = AudioRingBuffer.create(2048, 2);
  const worker = new AudioMixerWorker({
    sampleRate: 48000,
    channels: 2,
    autoStartTimer: false,
  });
  worker.attachRingSab(outRing.sab);
  worker.attachGuestPcmRing(guest.descriptor);

  // Feed 600 frames so draining 480 output frames does NOT underrun and carries history.
  guest.writeFrames(makeStereoSine(600, 44100, 440, 660, 0.5));
  const outBuf = new Float32Array(480 * 2);
  worker.drainGuestPcmRing(outBuf, { maxFrames: 480 });
  assert.ok(worker._guestResamplerState.prevCount > 0, 'resampler should have carried history');

  // Drain remaining frames + trigger direct-mode underrun.
  worker.drainGuestPcmRing(outBuf, { maxFrames: 480 });
  assert.equal(worker._guestResamplerState.phase, 0.0, 'direct underrun must reset phase');
  assert.equal(worker._guestResamplerState.prevCount, 0, 'direct underrun must reset prevCount');

  // Re-prime state and trigger backlog trim via _trimGuestBacklog.
  guest.writeFrames(makeStereoSine(1600, 44100, 440, 660, 0.5));
  worker.drainGuestPcmRing(outBuf, { maxFrames: 256 });
  assert.ok(worker._guestResamplerState.prevCount > 0);
  const trimmed = worker._trimGuestBacklog(256, 128, true);
  assert.ok(trimmed > 0, 'backlog trim should drop excess frames');
  assert.equal(worker._guestResamplerState.phase, 0.0, 'trim must reset resampler phase');
  assert.equal(worker._guestResamplerState.prevCount, 0, 'trim must reset resampler prevCount');

  // Re-prime state and trigger pump-mode underrun.
  guest.writeFrames(makeStereoSine(600, 44100, 440, 660, 0.5));
  worker.drainGuestPcmRing(441);
  assert.ok(worker._guestResamplerState.prevCount > 0);
  // Drain remaining + trigger underrun in pump mode.
  worker.drainGuestPcmRing(441);
  assert.equal(worker._guestResamplerState.phase, 0.0, 'pump underrun must reset resampler phase');
  assert.equal(worker._guestResamplerState.prevCount, 0, 'pump underrun must reset resampler prevCount');

  worker.destroy();
});

test('audio_worker: softened > 60 ms stall eviction tolerates single GC hiccup and bounds sustained stalls', () => {
  let fakeNow = 1000;
  const guest = createGuestRing(4096, 48000, 2);
  const outRing = AudioRingBuffer.create(512, 2);
  const worker = new AudioMixerWorker({
    sampleRate: 48000,
    channels: 2,
    autoStartTimer: false,
    now: () => fakeNow,
  });
  worker.attachRingSab(outRing.sab);
  worker.setOutputState('running');
  worker.attachGuestPcmRing({ ...guest.descriptor, quantumFrames: 256, autoPump: true });

  // Fill output ring completely to simulate worklet stall.
  outRing.pushSamples(makeStereoSine(512, 48000, 440, 440, 0.4), { frameCount: 512, preSanitized: true });
  guest.writeFrames(makeStereoSine(2048, 48000, 500, 500, 0.4));

  const readCursorBefore = Atomics.load(outRing._ctrl, HDR_READ_CURSOR) >>> 0;

  // Tick 1 (t=1000): detects full ring, starts stall timer (_stalledFullTicks=1).
  worker._pumpActiveGuestTick(fakeNow);
  assert.equal(Atomics.load(outRing._ctrl, HDR_READ_CURSOR) >>> 0, readCursorBefore);

  // Tick 2 (t=1075, +75ms single GC/compile hiccup, _stalledFullTicks=2): must NOT hard-evict yet!
  fakeNow = 1075;
  worker._pumpActiveGuestTick(fakeNow);
  assert.equal(
    Atomics.load(outRing._ctrl, HDR_READ_CURSOR) >>> 0,
    readCursorBefore,
    'single > 60 ms GC hiccup (tick 2) must NOT abruptly evict output ring'
  );

  // Tick 3 (t=1085, +85ms sustained multi-tick stall, _stalledFullTicks=3): soft-capped eviction!
  fakeNow = 1085;
  worker._pumpActiveGuestTick(fakeNow);
  const readCursorAfterTick3 = Atomics.load(outRing._ctrl, HDR_READ_CURSOR) >>> 0;
  const evictedTick3 = (readCursorAfterTick3 - readCursorBefore) >>> 0;
  assert.ok(evictedTick3 > 0, 'sustained stall (>= 60ms and >= 3 ticks) must advance read cursor');
  assert.ok(
    evictedTick3 <= 128,
    `early stall eviction (< 240ms) must be soft-capped <= 128 frames, got ${evictedTick3}`
  );

  // Prolonged stall (>= 240ms): allows full quantum eviction to keep latency bounded.
  fakeNow = 1350;
  worker._pumpActiveGuestTick(fakeNow);
  const readCursorAfterProlonged = Atomics.load(outRing._ctrl, HDR_READ_CURSOR) >>> 0;
  assert.ok(
    ((readCursorAfterProlonged - readCursorAfterTick3) >>> 0) > 0,
    'prolonged stall must continue bounding latency'
  );

  worker.destroy();
});

test('audio_worker: steady-state resampled guest drain performs zero subarray allocations', () => {
  const guest = createGuestRing(4096, 44100, 2);
  const outRing = AudioRingBuffer.create(4096, 2);
  const worker = new AudioMixerWorker({
    sampleRate: 48000,
    channels: 2,
    autoStartTimer: false,
  });
  worker.attachRingSab(outRing.sab);
  worker.setOutputState('running');
  worker.attachGuestPcmRing({ ...guest.descriptor, quantumFrames: 256 });

  const chunk = makeStereoSine(256, 44100, 440, 660, 0.5);
  const directOut = new Float32Array(256 * 2);

  // Warmup pass
  guest.writeFrames(chunk);
  worker.drainGuestPcmRing(directOut, { maxFrames: 256 });
  guest.writeFrames(chunk);
  worker.drainGuestPcmRing(256);
  outRing.pullSamples(new Float32Array(512 * 2), 512);

  const origSubarray = Float32Array.prototype.subarray;
  let subarrayCalls = 0;
  Float32Array.prototype.subarray = function (...args) {
    subarrayCalls++;
    return origSubarray.apply(this, args);
  };
  try {
    for (let i = 0; i < 6; i++) {
      guest.writeFrames(chunk);
      worker.drainGuestPcmRing(directOut, { maxFrames: 256 });
      guest.writeFrames(chunk);
      worker.drainGuestPcmRing(256);
      outRing.pullSamples(directOut, 256);
    }
    assert.equal(subarrayCalls, 0, 'steady-state resampled drains must not allocate subarrays');
  } finally {
    Float32Array.prototype.subarray = origSubarray;
  }

  worker.destroy();
});

// =============================================================================
// 4. audio_worklet_processor.js fixes
// =============================================================================

test('audio_worklet_processor: CAS contention beyond 4 attempts never replays stale audio or rolls cursor backward', () => {
  const ring = AudioRingBuffer.create(1024, 2);
  // Push 2 distinct quanta: quantum 0 = +0.25, quantum 1 = +0.75.
  const q0 = new Float32Array(128 * 2).fill(0.25);
  const q1 = new Float32Array(128 * 2).fill(0.75);
  ring.pushSamples(q0, { frameCount: 128, preSanitized: true });
  ring.pushSamples(q1, { frameCount: 128, preSanitized: true });

  const proc = new PlayGta6AudioWorkletProcessor({
    processorOptions: {
      sab: ring.sab,
      channels: 2,
      prebufferFrames: 0,
      fadeInFrames: 0,
      declickFrames: 0,
      smoothingFrames: 0,
    },
  });

  const outL = new Float32Array(128);
  const outR = new Float32Array(128);
  const outputs = [[outL, outR]];

  // Case A: CAS fails 6 times (> old 4-attempt cap) then succeeds on 7th attempt.
  const origCas = Atomics.compareExchange;
  let casFails = 0;
  Atomics.compareExchange = function (arr, idx, expected, replacement) {
    if (idx === HDR_READ_CURSOR && casFails < 6) {
      casFails++;
      return (expected - 1) | 0;
    }
    return origCas.call(Atomics, arr, idx, expected, replacement);
  };
  try {
    proc.process([], outputs);
    assert.equal(casFails, 6);
    assert.equal(Atomics.load(ring._ctrl, HDR_READ_CURSOR) >>> 0, 128);
    assert.ok(Math.abs(outL[64] - 0.25) < 1e-6);
  } finally {
    Atomics.compareExchange = origCas;
  }

  // Case B: CAS fails ALL 16 attempts while read cursor stays behind nextRead -> fallback store advances it!
  let allFails = 0;
  Atomics.compareExchange = function (arr, idx, expected, replacement) {
    if (idx === HDR_READ_CURSOR) {
      allFails++;
      return (expected - 1) | 0;
    }
    return origCas.call(Atomics, arr, idx, expected, replacement);
  };
  try {
    proc.process([], outputs);
    assert.equal(allFails, 16, 'must try all 16 CAS attempts before fallback store');
    assert.equal(Atomics.load(ring._ctrl, HDR_READ_CURSOR) >>> 0, 256, 'fallback store must advance cursor to prevent replay');
    assert.ok(Math.abs(outL[64] - 0.75) < 1e-6, 'must read quantum 1, never replaying quantum 0');
  } finally {
    Atomics.compareExchange = origCas;
  }

  // Case C: Concurrent producer trim already advanced read cursor PAST nextRead -> must NEVER roll backward!
  const q2 = new Float32Array(256 * 2).fill(0.5);
  ring.pushSamples(q2, { frameCount: 256, preSanitized: true });
  Atomics.compareExchange = function (arr, idx, expected, replacement) {
    if (idx === HDR_READ_CURSOR) {
      // Simulate producer concurrently advancing read cursor to 512 (past nextRead = 384).
      Atomics.store(arr, idx, 512);
      return 512;
    }
    return origCas.call(Atomics, arr, idx, expected, replacement);
  };
  try {
    proc.process([], outputs);
    assert.equal(
      Atomics.load(ring._ctrl, HDR_READ_CURSOR) >>> 0,
      512,
      'must never roll HDR_READ_CURSOR backward when producer already trimmed ahead'
    );
  } finally {
    Atomics.compareExchange = origCas;
  }
});

test('audio_worklet_processor: hoisted stereo fast path & deduplicated cosine-fade curve accuracy', () => {
  // Compare unguarded fast path (softLimit=false, clampLimit=0) vs guarded path on in-range stereo audio.
  const pcm = makeStereoSine(128, 48000, 440, 880, 0.7);
  for (const gain of [1.0, 0.5]) {
    const rFast = AudioRingBuffer.create(512, 2);
    const rGuard = AudioRingBuffer.create(512, 2);
    rFast.pushSamples(pcm, { frameCount: 128, preSanitized: true });
    rGuard.pushSamples(pcm, { frameCount: 128, preSanitized: true });

    const pFast = new PlayGta6AudioWorkletProcessor({
      processorOptions: {
        sab: rFast.sab,
        channels: 2,
        gain,
        prebufferFrames: 0,
        fadeInFrames: 0,
        declickFrames: 0,
        smoothingFrames: 0,
        softLimit: false,
        sampleClampLimit: 0,
      },
    });
    const pGuard = new PlayGta6AudioWorkletProcessor({
      processorOptions: {
        sab: rGuard.sab,
        channels: 2,
        gain,
        prebufferFrames: 0,
        fadeInFrames: 0,
        declickFrames: 0,
        smoothingFrames: 0,
        softLimit: true,
        softLimitKnee: 0.99,
        sampleClampLimit: 1.0,
      },
    });

    const outFast = [[new Float32Array(128), new Float32Array(128)]];
    const outGuard = [[new Float32Array(128), new Float32Array(128)]];
    pFast.process([], outFast);
    pGuard.process([], outGuard);

    for (let i = 0; i < 128; i++) {
      assert.equal(outFast[0][0][i], outGuard[0][0][i], `gain=${gain} L[${i}] mismatch`);
      assert.equal(outFast[0][1][i], outGuard[0][1][i], `gain=${gain} R[${i}] mismatch`);
    }
  }

  // Verify deduplicated cosine fade-in & underrun fade-out curves match exact 0.5*(1 ± cos(pi*t)) within < 1e-6.
  const fadeFrames = 64;
  const rFade2 = AudioRingBuffer.create(512, 2);
  const pFade2 = new PlayGta6AudioWorkletProcessor({
    processorOptions: {
      sab: rFade2.sab,
      channels: 2,
      prebufferFrames: 0,
      recoveryPrebufferFrames: 0,
      fadeInFrames: fadeFrames,
      declickFrames: fadeFrames,
      underrunRampFrames: fadeFrames,
      smoothingFrames: 0,
      softLimit: false,
      sampleClampLimit: 0,
    },
  });
  const qEmpty = [[new Float32Array(128), new Float32Array(128)]];
  pFade2.process([], qEmpty); // enters underrun state

  rFade2.pushSamples(new Float32Array(192 * 2).fill(1.0), { frameCount: 192, preSanitized: true });
  const qRecover = [[new Float32Array(128), new Float32Array(128)]];
  pFade2.process([], qRecover);

  for (let i = 0; i < fadeFrames; i++) {
    const expected = i === 0 ? 0.0 : 0.5 * (1.0 - Math.cos((Math.PI * i) / fadeFrames));
    assert.ok(
      Math.abs(qRecover[0][0][i] - expected) < 1e-6,
      `fade-in[${i}] got ${qRecover[0][0][i]}, expected ${expected}`
    );
  }
  assert.ok(Math.abs(qRecover[0][0][fadeFrames] - 1.0) < 1e-6);

  // Next quantum: 64 frames available -> plays 64 frames at 1.0, then underrun fade-out over frames 64..127!
  const qUnderrun = [[new Float32Array(128), new Float32Array(128)]];
  pFade2.process([], qUnderrun);
  for (let i = 0; i < 64; i++) {
    assert.ok(Math.abs(qUnderrun[0][0][i] - 1.0) < 1e-6, `pre-underrun audio[${i}] expected 1.0`);
  }
  for (let i = 0; i < 64; i++) {
    const expected = i === 63 ? 0.0 : 0.5 * (1.0 + Math.cos((Math.PI * (i + 1)) / 64));
    assert.ok(
      Math.abs(qUnderrun[0][0][64 + i] - expected) < 1e-6,
      `underrun fade-out[${i}] got ${qUnderrun[0][0][64 + i]}, expected ${expected}`
    );
  }
});

// =============================================================================
// 5. audio_mixer.js fixes
// =============================================================================

test('audio_mixer: sanitizes s0/s1 before linear interpolation on stereo and 5.1 resampled voices without NaN poisoning', () => {
  // Stereo resampled voice with isolated NaN & Infinity samples.
  const mixer = new AudioMixer({ sampleRate: 48000, softClip: false });
  const stereoSrc = new Float32Array([
    0.4, 0.6, // frame 0
    Number.NaN, 0.8, // frame 1 (L is NaN, R is finite 0.8)
    0.5, Number.POSITIVE_INFINITY, // frame 2 (L is finite 0.5, R is +Inf)
    0.3, 0.2, // frame 3
    0.1, 0.1, // frame 4
  ]);
  mixer.createVoice({ samples: stereoSrc, channels: 2, sampleRate: 24000, gain: 1.0, pan: 0.0, loop: false });
  const out = new Float32Array(8 * 2);
  mixer.mixInto(out, 8);

  for (let i = 0; i < out.length; i++) {
    assert.ok(Number.isFinite(out[i]), `stereo resampled out[${i}] must be finite, got ${out[i]}`);
  }
  // Frame 1 (pos = 0.5): L interpolates s0=0.4 and sanitized s1=0.0 -> 0.2 (NOT poisoned to 0.0 or NaN!).
  assert.ok(Math.abs(out[1 * 2] - 0.2) < 1e-6, `expected L[1]=0.2 after pre-interp s1 sanitize, got ${out[2]}`);
  // Frame 1 R interpolates 0.6 and 0.8 -> 0.7 cleanly.
  assert.ok(Math.abs(out[1 * 2 + 1] - 0.7) < 1e-6, `expected R[1]=0.7, got ${out[3]}`);
  // Frame 3 (pos = 1.5): L interpolates sanitized s0=0.0 and s1=0.5 -> 0.25!
  assert.ok(Math.abs(out[3 * 2] - 0.25) < 1e-6, `expected L[3]=0.25 after pre-interp s0 sanitize, got ${out[6]}`);
  // Frame 3 R interpolates 0.8 and sanitized +Inf=0.0 -> 0.4!
  assert.ok(Math.abs(out[3 * 2 + 1] - 0.4) < 1e-6, `expected R[3]=0.4 after pre-interp s1 sanitize, got ${out[7]}`);

  // 5.1 (6-channel) resampled voice with isolated NaN in FL channel.
  const mixer51 = new AudioMixer({ sampleRate: 48000, softClip: false });
  const src51 = new Float32Array(5 * 6);
  src51[0] = 0.6; // frame 0 FL
  src51[6] = Number.NaN; // frame 1 FL
  src51[12] = 0.4; // frame 2 FL
  src51[1] = 0.2; // frame 0 FR
  src51[7] = 0.8; // frame 1 FR
  src51[13] = 0.2; // frame 2 FR
  mixer51.createVoice({ samples: src51, channels: 6, sampleRate: 24000, gain: 1.0, pan: 0.0, loop: false });
  const out51 = new Float32Array(6 * 2);
  mixer51.mixInto(out51, 6);
  for (let i = 0; i < out51.length; i++) {
    assert.ok(Number.isFinite(out51[i]), `5.1 resampled out[${i}] must be finite, got ${out51[i]}`);
  }
  // Frame 1 (pos = 0.5): FL = 0.6*0.5 + 0.0*0.5 = 0.3, FR = 0.2*0.5 + 0.8*0.5 = 0.5.
  assert.ok(Math.abs(out51[1 * 2] - 0.3) < 1e-6, `5.1 FL[1] expected 0.3, got ${out51[2]}`);
  assert.ok(Math.abs(out51[1 * 2 + 1] - 0.5) < 1e-6, `5.1 FR[1] expected 0.5, got ${out51[3]}`);

  mixer.destroy();
  mixer51.destroy();
});

test('audio_mixer: recovery-fade fast path matches exact cosine curve in interleaved and planar modes', () => {
  const fadeLen = 192;
  for (const planar of [false, true]) {
    const mixer = new AudioMixer({
      sampleRate: 48000,
      softClip: false,
      underrunRampFrames: fadeLen,
    });
    const dc = new Float32Array(256 * 2).fill(1.0);
    mixer.createVoice({ samples: dc, channels: 2, sampleRate: 48000, gain: 1.0, pan: 0.0, loop: false });
    mixer.armRecoveryFadeIn(fadeLen);

    // Mix in two chunks of 128 frames to verify both startPos === 0 fast path (chunk 0) and continuation (chunk 1).
    const collectedL = new Float32Array(256);
    const collectedR = new Float32Array(256);
    for (let c = 0; c < 2; c++) {
      if (planar) {
        const l = new Float32Array(128);
        const r = new Float32Array(128);
        mixer.mixIntoPlanar(l, r, 128);
        collectedL.set(l, c * 128);
        collectedR.set(r, c * 128);
      } else {
        const inter = new Float32Array(128 * 2);
        mixer.mixInto(inter, 128);
        for (let i = 0; i < 128; i++) {
          collectedL[c * 128 + i] = inter[i * 2];
          collectedR[c * 128 + i] = inter[i * 2 + 1];
        }
      }
    }

    for (let i = 0; i < fadeLen; i++) {
      const expected = i === 0 ? 0.0 : 0.5 * (1.0 - Math.cos((Math.PI * i) / (fadeLen - 1)));
      assert.ok(
        Math.abs(collectedL[i] - expected) < 1e-6,
        `planar=${planar} L[${i}] got ${collectedL[i]}, expected ${expected}`
      );
      assert.ok(
        Math.abs(collectedR[i] - expected) < 1e-6,
        `planar=${planar} R[${i}] got ${collectedR[i]}, expected ${expected}`
      );
    }
    for (let i = fadeLen; i < 256; i++) {
      assert.ok(Math.abs(collectedL[i] - 1.0) < 1e-6, `planar=${planar} post-fade L[${i}] expected 1.0`);
    }
    mixer.destroy();
  }
});

test('audio_mixer: scalar-register decodeImaAdpcm is 100% bit-exact against reference decoder (Mode 1 & Mode 2)', () => {
  // Deterministic PRNG for reproducible test bytes across all nibble values (0..15) and extreme predictors.
  let seed = 0x12345678;
  function nextByte() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 24) & 0xff;
  }

  // Mode 2 (raw streams): mono, stereo, 3-channel (blockAlign = 0, initial pred=0, stepIndex=0)
  for (const channels of [1, 2, 3]) {
    const raw = new Uint8Array(96);
    for (let i = 0; i < raw.length; i++) raw[i] = nextByte();

    const actual = decodeImaAdpcm(raw, channels, 0);
    const expected = refDecodeImaRaw(raw, channels, 0, 0);
    assert.equal(actual.length, expected.length, `Mode 2 ch=${channels} length mismatch`);
    for (let i = 0; i < expected.length; i++) {
      assert.equal(
        actual[i],
        expected[i],
        `Mode 2 ch=${channels} sample[${i}] bit-exact mismatch: ${actual[i]} vs ${expected[i]}`
      );
    }
  }

  // Mode 1 (block-aligned MS-IMA): mono (blockAlign=64), stereo (blockAlign=128), 4-channel (blockAlign=256)
  const blockConfigs = [
    { channels: 1, blockAlign: 64, blocks: 3 },
    { channels: 2, blockAlign: 128, blocks: 3 },
    { channels: 4, blockAlign: 256, blocks: 2 },
  ];
  for (const cfg of blockConfigs) {
    const bytes = new Uint8Array(cfg.blockAlign * cfg.blocks);
    const dv = new DataView(bytes.buffer);
    for (let i = 0; i < bytes.length; i++) bytes[i] = nextByte();
    // Set explicit edge-case headers (including stepIndex > 88 clamp & negative/positive extremes).
    for (let b = 0; b < cfg.blocks; b++) {
      const base = b * cfg.blockAlign;
      for (let c = 0; c < cfg.channels; c++) {
        const pred = (b + c) % 3 === 0 ? -32768 : (b + c) % 3 === 1 ? 32767 : ((nextByte() - 128) * 200);
        dv.setInt16(base + c * 4, pred, true);
        bytes[base + c * 4 + 2] = c === 0 && b === 1 ? 120 : nextByte() % 89;
        bytes[base + c * 4 + 3] = 0;
      }
    }

    const actual = decodeImaAdpcm(bytes, cfg.channels, cfg.blockAlign);
    const expected = refDecodeImaBlockAligned(bytes, cfg.channels, cfg.blockAlign);
    assert.equal(actual.length, expected.length, `Mode 1 ch=${cfg.channels} length mismatch`);
    for (let i = 0; i < expected.length; i++) {
      assert.equal(
        actual[i],
        expected[i],
        `Mode 1 ch=${cfg.channels} sample[${i}] bit-exact mismatch: ${actual[i]} vs ${expected[i]}`
      );
    }
  }
});
