import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const mixerMod = require(path.join(WORKERS_DIR, 'audio_mixer.js'));
const ringMod = require(path.join(WORKERS_DIR, 'audio_ring_protocol.js'));
const workerMod = require(path.join(WORKERS_DIR, 'audio_worker.js'));

const {
  AudioMixer,
  SoftKneePeakLimiter,
  resampleLinear,
  MAX_VOICES_LIMIT,
  DEFAULT_MAX_SCRATCH_FRAMES,
} = mixerMod;

const {
  AudioRingBuffer,
  GuestPcmRingReader,
  MAX_PULL_SCRATCH_FRAMES,
  HDR_WRITE_CURSOR,
  HDR_READ_CURSOR,
  HDR_UNDERRUNS,
  HDR_OVERFLOWS,
  OVERFLOW_POLICIES,
  classifyAudioWorkerMessage,
} = ringMod;

const { AudioMixerWorker } = workerMod;

function createMockGuestRing({ capacitySamples = 4096, baseOffset = 64, sampleRate = 48000 } = {}) {
  const sab = new SharedArrayBuffer(baseOffset + capacitySamples * Float32Array.BYTES_PER_ELEMENT + 64);
  const readCtrl = new Int32Array(sab, 0, 1);
  const writeCtrl = new Int32Array(sab, 4, 1);
  const data = new Float32Array(sab, baseOffset, capacitySamples);
  const mask = capacitySamples - 1;
  return {
    sab,
    readCtrl,
    writeCtrl,
    data,
    descriptor: {
      sab,
      dataByteOffset: baseOffset,
      readIndexByteOffset: 0,
      writeIndexByteOffset: 4,
      capacitySamples,
      channels: 2,
      sampleRate,
    },
    push(samples) {
      let w = Atomics.load(writeCtrl, 0) >>> 0;
      for (let i = 0; i < samples.length; i++) {
        data[(w + i) & mask] = samples[i];
      }
      w = (w + samples.length) >>> 0;
      Atomics.store(writeCtrl, 0, w | 0);
      return samples.length;
    },
  };
}

function makeSine(frames, channels, freqHz, sampleRate = 48000, amp = 0.25) {
  const out = new Float32Array(frames * channels);
  for (let f = 0; f < frames; f++) {
    const val = Math.sin((2 * Math.PI * freqHz * f) / sampleRate) * amp;
    const base = f * channels;
    for (let c = 0; c < channels; c++) {
      out[base + c] = c % 2 === 0 ? val : -val * 0.9;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. Sustained 48 kHz Multi-Voice 3D-World Mixing & Zero-Alloc Hot Paths
// ---------------------------------------------------------------------------

test('3D-world streaming: 48 concurrent spatial/music/SFX voices pump across variable ring sizes with zero allocations', () => {
  const mixer = new AudioMixer({
    sampleRate: 48000,
    maxVoices: 64,
    initialBufferFrames: 2048,
    maxScratchFrames: 4096,
    softClip: true,
    peakLimiter: { knee: 0.9, ceiling: 0.99, attackMs: 0.5, releaseMs: 50 },
  });

  // Spawn 48 concurrent voices spanning mono, stereo, quad, 5.1, 7.1, 44.1 kHz & 48 kHz.
  const channelConfigs = [1, 2, 4, 6, 8];
  for (let i = 0; i < 48; i++) {
    const ch = channelConfigs[i % channelConfigs.length];
    const rate = i % 3 === 0 ? 44100 : 48000;
    const src = makeSine(512, ch, 110 + i * 27, rate, 0.08);
    const id = mixer.createVoice({
      samples: src,
      channels: ch,
      sampleRate: rate,
      gain: 0.5 + (i % 5) * 0.1,
      pan: ((i % 9) - 4) * 0.25,
      pitch: i % 4 === 0 ? 1.05 : 1.0,
      loop: true,
    });
    if (i % 6 === 0) {
      mixer.rampVoiceGain(id, 0.85, 256);
    }
  }

  const ring = AudioRingBuffer.create(4096, 2, { declickFrames: 32, fadeCurve: 'cosine' });
  const pullBuf = new Float32Array(2048 * 2);
  const mixerStatsOut = {};
  const ringStatsOut = {};
  const limStatsOut = {};

  // Warmup once so backing scratch is already sized for max quantum.
  assert.equal(mixer.pumpToRing(ring, 512), 512);
  assert.equal(ring.pullSamples(pullBuf, undefined, 512), 512);
  const reallocsBefore = mixer.getStats(mixerStatsOut).scratchReallocations;

  // Spy on Float32Array.prototype.subarray across 40 distinct variable quantum sizes
  // (> MAX_SCRATCH_VIEW_CACHE=16) to guarantee zero subarray/view churn in steady state.
  const origSubarray = Float32Array.prototype.subarray;
  let subarrayCalls = 0;
  Float32Array.prototype.subarray = function (...args) {
    subarrayCalls += 1;
    return origSubarray.apply(this, args);
  };

  let totalFramesPulled = 0;
  let maxAbs = 0;
  try {
    for (let q = 0; q < 240; q++) {
      // 40 distinct sizes: 96, 108, 120, ..., 564 frames.
      const quantumFrames = 96 + (q % 40) * 12;
      const written = mixer.pumpToRing(ring, quantumFrames);
      assert.equal(written, quantumFrames);

      const pulled = ring.pullSamples(pullBuf, undefined, quantumFrames);
      assert.equal(pulled, quantumFrames);
      totalFramesPulled += pulled;

      for (let i = 0; i < quantumFrames * 2; i++) {
        const s = pullBuf[i];
        assert.ok(Number.isFinite(s), `Non-finite output sample at q=${q}, i=${i}: ${s}`);
        const a = Math.abs(s);
        assert.ok(a <= 1.0 + 1e-6, `Sample exceeded [-1, 1]: ${s}`);
        if (a > maxAbs) maxAbs = a;
      }

      // Zero-alloc reusable telemetry polling.
      assert.strictEqual(mixer.getStats(mixerStatsOut), mixerStatsOut);
      assert.strictEqual(ring.getStats(ringStatsOut), ringStatsOut);
      assert.strictEqual(mixer.peakLimiter.getStats(limStatsOut), limStatsOut);
    }
  } finally {
    Float32Array.prototype.subarray = origSubarray;
  }

  assert.equal(subarrayCalls, 0, `Expected 0 subarray allocations across 40 variable sizes, got ${subarrayCalls}`);
  assert.equal(mixerStatsOut.scratchReallocations, reallocsBefore);
  assert.ok(totalFramesPulled >= 75000, `Expected sustained >75k frames, got ${totalFramesPulled}`);
  assert.ok(maxAbs > 0.1 && maxAbs <= 0.99 + 1e-5, `Expected active limited signal, got peak=${maxAbs}`);
  assert.equal(mixerStatsOut.activeVoicePeak, 48);
  assert.equal(ringStatsOut.overflows, 0);
  assert.equal(ringStatsOut.underruns, 0);

  // Zero-alloc resampleLinear({ out }) parity check.
  const src441 = makeSine(441, 2, 440, 44100, 0.5);
  const preallocOut = new Float32Array(480 * 2);
  const resampled = resampleLinear(src441, 2, 44100, 48000, { out: preallocOut });
  assert.strictEqual(resampled, preallocOut);
  assert.equal(resampled.length, 480 * 2);
  for (let i = 0; i < resampled.length; i++) {
    assert.ok(Number.isFinite(resampled[i]) && Math.abs(resampled[i]) <= 1.0);
  }

  mixer.destroy();
  ring.destroy();
});

// ---------------------------------------------------------------------------
// 2. NaN / ±Infinity Sanitization & Detached Buffer Hardening
// ---------------------------------------------------------------------------

test('NaN/Inf sanitization: direct SAB corruption, guest trim crossfade, worker pushPcm softClip, and detached voice buffers', () => {
  // A. Direct SAB corruption in AudioRingBuffer (e.g., rogue Wasm/shared-memory writer)
  const ring = AudioRingBuffer.create(64, 2, { declickFrames: 16, fadeCurve: 'cosine' });
  const clean = new Float32Array(16 * 2).fill(0.4);
  ring.pushSamples(clean);

  // Corrupt samples directly inside the SharedArrayBuffer backing Float32Array.
  const rawSabSamples = new Float32Array(ring.sab, ringMod.RING_HEADER_BYTES, 64 * 2);
  rawSabSamples[2] = Number.NaN;
  rawSabSamples[3] = Number.POSITIVE_INFINITY;
  rawSabSamples[6] = Number.NEGATIVE_INFINITY;
  rawSabSamples[30] = Number.NaN; // trailing frame sample -> must NOT poison _lastOutputFrame!

  const outGain1 = new Float32Array(16 * 2);
  assert.equal(ring.pullSamples(outGain1, 1.0, 16), 16);
  for (let i = 0; i < outGain1.length; i++) {
    assert.ok(Number.isFinite(outGain1[i]), `Sample ${i} must be finite, got ${outGain1[i]}`);
  }
  assert.equal(outGain1[2], 0.0);
  assert.equal(outGain1[3], 0.0);
  assert.equal(outGain1[6], 0.0);
  assert.equal(outGain1[30], 0.0);
  assert.equal(ring.sanitizedNonFiniteSamples, 4);

  // Trigger underrun immediately after corrupted trailing frame: fade-out must stay finite!
  const outUnderrun = new Float32Array(16 * 2);
  assert.equal(ring.pullSamples(outUnderrun, 1.0, 16), 0);
  for (let i = 0; i < outUnderrun.length; i++) {
    assert.ok(Number.isFinite(outUnderrun[i]), `Underrun fade sample ${i} must be finite`);
  }

  // Test gain != 1.0 path with direct SAB corruption after recovery fade-in completes.
  const clean32 = new Float32Array(32 * 2).fill(0.4);
  ring.pushSamples(clean32);
  const readSlot = Atomics.load(new Int32Array(ring.sab, 0, 8), HDR_READ_CURSOR) % 64;
  const corruptSlot = (readSlot + 20) % 64;
  rawSabSamples[corruptSlot * 2] = Number.POSITIVE_INFINITY;
  const outGainHalf = new Float32Array(32 * 2);
  assert.equal(ring.pullSamples(outGainHalf, 0.5, 32), 32);
  assert.equal(outGainHalf[20 * 2], 0.0);
  assert.ok(Math.abs(outGainHalf[20 * 2 + 1] - 0.2) < 1e-6);
  assert.equal(ring.sanitizedNonFiniteSamples, 5);
  ring.destroy();

  // B. GuestPcmRingReader.trimToFrames soft-clips/sanitizes stale head before crossfade.
  const guest = createMockGuestRing({ capacitySamples: 2048, sampleRate: 48000 });
  const reader = new GuestPcmRingReader(guest.descriptor);
  const head = new Float32Array(128 * 2).fill(0.5);
  guest.push(head);
  const warm = new Float32Array(64 * 2);
  reader.readInto(warm, 64, { softClip: true, declickFrames: 16 });

  // Push loud out-of-range + NaN/Inf backlog, then clean fresh tail.
  const loudStale = new Float32Array(256 * 2);
  for (let i = 0; i < loudStale.length; i++) {
    loudStale[i] = i % 10 === 0 ? Number.NaN : i % 10 === 1 ? Number.POSITIVE_INFINITY : 12.0;
  }
  const freshTail = new Float32Array(128 * 2).fill(-0.3);
  guest.push(loudStale);
  guest.push(freshTail);

  const trimmed = reader.trimToFrames(128, 32);
  assert.ok(trimmed > 0);
  const xfadeOut = new Float32Array(128 * 2);
  reader.readInto(xfadeOut, 128, { softClip: true, declickFrames: 16 });
  for (let i = 0; i < xfadeOut.length; i++) {
    assert.ok(
      Number.isFinite(xfadeOut[i]) && Math.abs(xfadeOut[i]) <= 1.0 + 1e-6,
      `Crossfade sample ${i} out of bounds: ${xfadeOut[i]}`
    );
  }
  reader.destroy();

  // C. AudioMixerWorker pushPcm softClip path sanitizes NaN/Inf without throwing on bad limiterKnee.
  const replies = [];
  const worker = new AudioMixerWorker((m) => replies.push(m), {
    outputState: 'active',
    autoDrain: false,
    softClip: true,
  });
  worker.handleMessage({ init: true, sampleRate: 48000, channels: 2, capacityFrames: 512 });

  const noisy = new Float32Array([0.5, -0.5, Number.NaN, Number.POSITIVE_INFINITY, 2.5, -2.5, Number.NEGATIVE_INFINITY, 0.25]);
  worker.handleMessage({
    pushPcm: true,
    id: 'clip-san',
    samples: noisy,
    softClip: true,
    limiterKnee: Number.NaN, // invalid knee must gracefully fall back without throwing
  });
  const pushAck = replies.find((r) => r.id === 'clip-san');
  assert.equal(pushAck.pushedFrames, 4);
  const wStats = worker.getStats();
  assert.equal(wStats.sanitizedSamples, 3);
  assert.equal(wStats.clippedSamples, 2);

  const pulled = new Float32Array(4 * 2);
  assert.equal(worker.pullSamples(pulled), 4);
  for (let i = 0; i < pulled.length; i++) {
    assert.ok(Number.isFinite(pulled[i]) && Math.abs(pulled[i]) <= 1.0);
  }
  assert.equal(pulled[2], 0.0);
  assert.equal(pulled[3], 0.0);
  assert.equal(pulled[6], 0.0);
  worker.destroy();

  // D. AudioMixer gracefully reaps a voice whose ArrayBuffer is detached mid-playback.
  const mixer = new AudioMixer({ sampleRate: 48000 });
  const ab = new ArrayBuffer(128 * 4);
  const view = new Float32Array(ab);
  view.fill(0.5);
  const voiceId = mixer.createVoice({ samples: view, channels: 1, loop: true });
  assert.equal(mixer.hasVoice(voiceId), true);

  // Transfer/detach the underlying ArrayBuffer mid-playback (Node 20+ safe).
  structuredClone(ab, { transfer: [ab] });
  assert.equal(ab.byteLength, 0);

  // Next mix quantum must cleanly reap the detached voice with zero throw & all finite output.
  const afterDetach = mixer.renderFrames(64);
  assert.equal(mixer.hasVoice(voiceId), false);
  for (let i = 0; i < afterDetach.length; i++) {
    assert.equal(afterDetach[i], 0.0);
  }

  // Creating a new voice from a detached ArrayBuffer must reject immediately.
  assert.throws(() => mixer.createVoice({ samples: new Float32Array(ab), channels: 1 }), TypeError);
  mixer.destroy();
});

// ---------------------------------------------------------------------------
// 3. Ring Wrap-Around, Overrun/Underrun Recovery & Bounded Planar Pull
// ---------------------------------------------------------------------------

test('ring wrap-around, CAS drop-oldest overrun, underrun recovery watermark, and bounded pullPlanarSamples', () => {
  // A. AudioRingBuffer drop-oldest + double-modulo wrap-around preserves newest frames cleanly.
  const ring = AudioRingBuffer.create(16, 2, {
    overflowPolicy: OVERFLOW_POLICIES.DROP_OLDEST,
    declickFrames: 4,
    fadeCurve: 'cosine',
    underrunRecoveryFrames: 8,
  });

  // Wrap cursors multiple times across double-modulo boundary.
  for (let iter = 0; iter < 10; iter++) {
    const pkt = new Float32Array(12 * 2);
    for (let f = 0; f < 12; f++) {
      const val = Math.fround((iter * 12 + f + 1) * 0.005);
      pkt[f * 2] = val;
      pkt[f * 2 + 1] = -val;
    }
    ring.pushSamples(pkt, 12);
    assert.ok(ring.availableFrames() <= 16);
  }
  assert.ok(ring.overflows > 0);
  assert.ok(ring.droppedFrames > 0);

  // Drain all 16 newest frames -> then trigger underrun -> verify underrunRecoveryFrames watermark holds silence until >=8 frames buffered.
  const buf = new Float32Array(16 * 2);
  assert.equal(ring.pullSamples(buf, 1.0, 16), 16);
  for (let i = 0; i < buf.length; i++) {
    assert.ok(Number.isFinite(buf[i]));
  }

  // Trigger underrun (fade out smoothly to 0.0).
  const underBuf = new Float32Array(8 * 2);
  assert.equal(ring.pullSamples(underBuf, 1.0, 8), 0);
  assert.equal(underBuf[7 * 2], 0.0);

  // Push only 4 frames (< underrunRecoveryFrames=8): must hold silence cleanly.
  ring.pushSamples(new Float32Array(4 * 2).fill(0.5), 4);
  const holdBuf = new Float32Array(4 * 2);
  assert.equal(ring.pullSamples(holdBuf, 1.0, 4), 0);
  assert.equal(ring.availableFrames(), 4);

  // Push 4 more frames (total 8 >= recoveryTarget): resumes with smooth fade-in starting at 0.0.
  ring.pushSamples(new Float32Array(4 * 2).fill(0.5), 4);
  const recBuf = new Float32Array(8 * 2);
  assert.equal(ring.pullSamples(recBuf, 1.0, 8), 8);
  assert.equal(recBuf[0], 0.0); // cosine fade-in starts at 0.0
  assert.equal(recBuf[7 * 2], 0.5); // steady state reached after 4-frame fade-in
  ring.destroy();

  // B. Bounded pullPlanarSamples chunks requests > MAX_PULL_SCRATCH_FRAMES without unbounded growth or subarray allocs.
  const largeFrames = MAX_PULL_SCRATCH_FRAMES + 256;
  const bigRing = AudioRingBuffer.create(1024, 2);
  const seed = new Float32Array(512 * 2);
  for (let f = 0; f < 512; f++) {
    seed[f * 2] = Math.fround(0.25);
    seed[f * 2 + 1] = Math.fround(-0.25);
  }
  bigRing.pushSamples(seed, 512);

  const planarL = new Float32Array(largeFrames);
  const planarR = new Float32Array(largeFrames);
  const origSubarray = Float32Array.prototype.subarray;
  let subarrayCalls = 0;
  Float32Array.prototype.subarray = function (...args) {
    subarrayCalls += 1;
    return origSubarray.apply(this, args);
  };
  let pulledFrames = 0;
  try {
    pulledFrames = bigRing.pullPlanarSamples([planarL, planarR], largeFrames);
  } finally {
    Float32Array.prototype.subarray = origSubarray;
  }

  assert.equal(pulledFrames, 512);
  assert.equal(subarrayCalls, 0);
  assert.equal(bigRing._pullScratch.length, MAX_PULL_SCRATCH_FRAMES * 2);
  assert.equal(planarL[0], Math.fround(0.25));
  assert.equal(planarR[511], Math.fround(-0.25));
  assert.equal(planarL[512], 0.0);
  assert.equal(planarL[largeFrames - 1], 0.0);
  bigRing.destroy();

  // C. GuestPcmRingReader uint32 rollover + overrun recovery + underrun/recovery fade.
  const guest = createMockGuestRing({ capacitySamples: 64, sampleRate: 48000 });
  const start = 0xfffffff0 >>> 0; // 16 samples before 2^32 rollover
  Atomics.store(guest.readCtrl, 0, start | 0);
  Atomics.store(guest.writeCtrl, 0, start | 0);
  const reader = new GuestPcmRingReader(guest.descriptor);

  // Overrun: push 48 frames (96 samples) into 32-frame (64-sample) ring across uint32 wrap.
  const burst = new Float32Array(48 * 2);
  for (let f = 0; f < 48; f++) {
    burst[f * 2] = Math.fround(0.01 * (f + 1));
    burst[f * 2 + 1] = Math.fround(-0.01 * (f + 1));
  }
  guest.push(burst);
  const readOut = new Float32Array(32 * 2);
  const res = reader.readInto(readOut, 32, { declickFrames: 8, fadeCurve: 'cosine' });
  assert.equal(res.overrun, true);
  assert.equal(res.overrunDroppedFrames, 16);
  assert.equal(res.framesRead, 32);
  assert.equal(readOut[0], Math.fround(0.17)); // frame 16 survived overrun drop

  // Stall -> underrun smooth fade-out -> resume smooth fade-in.
  const stallOut = new Float32Array(16 * 2);
  const stallRes = reader.readInto(stallOut, 16, { declickFrames: 8, fadeCurve: 'cosine' });
  assert.equal(stallRes.underrun, true);
  assert.equal(stallRes.underrunFade, true);
  assert.equal(stallOut[7 * 2], 0.0);
  assert.equal(stallOut[15 * 2], 0.0);

  guest.push(new Float32Array(16 * 2).fill(0.5));
  const recOut = new Float32Array(16 * 2);
  const recRes = reader.readInto(recOut, 16, { declickFrames: 8, fadeCurve: 'cosine' });
  assert.equal(recRes.recoveryFade, true);
  assert.equal(recOut[0], 0.0);
  assert.equal(recOut[15 * 2], 0.5);
  reader.destroy();
});

// ---------------------------------------------------------------------------
// 4. Bounded Voice Caps, Voice Pool Recycling, Voice Stealing & Scratch Caps
// ---------------------------------------------------------------------------

test('AudioMixer enforces bounded voice caps, recycles voice objects, supports voice stealing, and caps scratch memory', () => {
  // Invalid oversized maxVoices / maxScratchFrames rejected.
  assert.throws(() => new AudioMixer({ maxVoices: MAX_VOICES_LIMIT + 1 }), RangeError);
  assert.throws(() => new AudioMixer({ initialBufferFrames: 512, maxScratchFrames: 256 }), RangeError);

  // Voice pool recycling across 120 rapid one-shot SFX spawns/reaps.
  const poolMixer = new AudioMixer({ sampleRate: 48000, maxVoices: 8, initialBufferFrames: 256, maxScratchFrames: 1024 });
  const oneShotPcm = new Float32Array(64).fill(0.3);
  const scratchOut = new Float32Array(64 * 2);
  for (let wave = 0; wave < 15; wave++) {
    for (let v = 0; v < 8; v++) {
      poolMixer.createVoice({ samples: oneShotPcm, channels: 1, loop: false });
    }
    poolMixer.mixInto(scratchOut, 64); // All 8 one-shots finish and recycle into _voicePool.
  }
  const poolStats = poolMixer.getStats();
  assert.equal(poolStats.totalVoices, 0);
  assert.equal(poolStats.voicePoolReuses, 14 * 8);
  assert.ok(poolMixer._voicePool.length <= 8);

  // Oversized single render exceeding maxScratchFrames throws RangeError cleanly (bounded memory).
  assert.throws(() => poolMixer.renderFrames(2048), RangeError);
  assert.equal(poolStats.maxScratchFrames, 1024);

  // pumpToRing chunks cleanly when ring free space exceeds maxScratchFrames.
  const largeRing = AudioRingBuffer.create(2048, 2);
  poolMixer.createVoice({ samples: new Float32Array(64).fill(0.25), channels: 1, loop: true });
  const pumped = poolMixer.pumpToRing(largeRing, 1500);
  assert.equal(pumped, 1500);
  assert.ok(poolMixer.getStats().scratchCapacityFrames <= 1024);
  largeRing.destroy();
  poolMixer.destroy();

  // Voice stealing ('oldest' and 'quietest') keeps voice table strictly bounded at maxVoices.
  const oldestSteal = new AudioMixer({ sampleRate: 48000, maxVoices: 3, voiceStealing: 'oldest' });
  const id1 = oldestSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.9 });
  const id2 = oldestSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.5 });
  const id3 = oldestSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.8 });
  const id4 = oldestSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.7 });
  assert.equal(oldestSteal.hasVoice(id1), false, 'oldest voice must be evicted');
  assert.equal(oldestSteal.hasVoice(id2), true);
  assert.equal(oldestSteal.hasVoice(id3), true);
  assert.equal(oldestSteal.hasVoice(id4), true);
  assert.equal(oldestSteal.getStats().voicesStolen, 1);
  oldestSteal.destroy();

  const quietSteal = new AudioMixer({ sampleRate: 48000, maxVoices: 3, voiceStealing: 'quietest' });
  const q1 = quietSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.9 });
  const q2 = quietSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.05 });
  const q3 = quietSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.8 });
  const q4 = quietSteal.createVoice({ samples: oneShotPcm, loop: true, gain: 0.7 });
  assert.equal(quietSteal.hasVoice(q1), true);
  assert.equal(quietSteal.hasVoice(q2), false, 'quietest voice must be evicted');
  assert.equal(quietSteal.hasVoice(q3), true);
  assert.equal(quietSteal.hasVoice(q4), true);
  assert.equal(quietSteal.getStats().voicesStolen, 1);
  quietSteal.destroy();

  assert.ok(DEFAULT_MAX_SCRATCH_FRAMES >= 65536);
});

// ---------------------------------------------------------------------------
// 5. Clean Lifecycle Teardown (reset / destroy / stop / detach)
// ---------------------------------------------------------------------------

test('clean lifecycle teardown zeroes SAB pointers, clears timers & pools, and is idempotent', () => {
  let clearedTimers = 0;
  let activeTimers = 0;
  const channels = [];
  class FakeBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.closed = false;
      this.messages = [];
      channels.push(this);
    }
    postMessage(msg) {
      this.messages.push(msg);
    }
    close() {
      this.closed = true;
    }
  }

  const replies = [];
  const worker = new AudioMixerWorker((m) => replies.push(m), {
    outputState: 'active',
    autoDrain: true,
    telemetryBroadcast: true,
    BroadcastChannelCtor: FakeBroadcastChannel,
    setIntervalFn: (_fn, _ms) => {
      activeTimers += 1;
      return activeTimers;
    },
    clearIntervalFn: (_id) => {
      clearedTimers += 1;
    },
  });

  const ringSab = AudioRingBuffer.create(512, 2).sab;
  const ctrl = new Int32Array(ringSab, 0, ringMod.RING_HEADER_INT32_COUNT);
  const guest = createMockGuestRing({ capacitySamples: 1024, sampleRate: 48000 });
  guest.push(new Float32Array(128 * 2).fill(0.3));

  worker.handleMessage({ init: true, ringSab, sampleRate: 48000, channels: 2, outputState: 'active' });
  worker.handleMessage({
    type: 'attach-guest-pcm-ring',
    id: 'att',
    ...guest.descriptor,
    autoPump: true,
  });
  assert.ok(Atomics.load(ctrl, HDR_WRITE_CURSOR) > 0, 'active pump must advance ring write cursor');
  assert.ok(worker._drainTimer !== null, 'auto-pump timer must be running');

  // Message-driven destroy via { type: 'destroy' }
  assert.equal(classifyAudioWorkerMessage({ type: 'destroy' }), 'destroy');
  assert.equal(classifyAudioWorkerMessage({ type: 'setMasterGain' }), 'set-volume');
  assert.equal(classifyAudioWorkerMessage({ type: 'setMuted' }), 'set-mute');

  worker.handleMessage({ type: 'destroy', id: 'teardown-1' });
  const destroyAck = replies.find((r) => r.id === 'teardown-1');
  assert.equal(destroyAck.destroyed, true);
  assert.equal(destroyAck.stopped, true);

  // Verify SAB pointers zeroed, timer cleared, guest detached, ring nulled, scratch & channel cleaned.
  assert.equal(Atomics.load(ctrl, HDR_WRITE_CURSOR), 0);
  assert.equal(Atomics.load(ctrl, HDR_READ_CURSOR), 0);
  assert.equal(Atomics.load(ctrl, HDR_UNDERRUNS), 0);
  assert.equal(Atomics.load(ctrl, HDR_OVERFLOWS), 0);
  assert.equal(worker._drainTimer, null);
  assert.ok(clearedTimers >= activeTimers);
  assert.equal(worker.initialized, false);
  assert.equal(worker.ring, null);
  assert.equal(worker._guestRing, null);
  assert.equal(worker.getScratchStats().slotCount, 0);
  assert.ok(channels.every((ch) => ch.closed), 'BroadcastChannel must be closed on destroy');

  // Calling destroy() again is strictly idempotent and post-destroy operations are safe.
  assert.doesNotThrow(() => worker.destroy());
  const postDestroyOut = new Float32Array(32 * 2).fill(1.0);
  assert.equal(worker.pullSamples(postDestroyOut), 0);
  assert.equal(postDestroyOut[0], 0.0);

  // AudioRingBuffer & GuestPcmRingReader post-destroy safety.
  const standaloneRing = AudioRingBuffer.create(64, 2);
  standaloneRing.pushSamples(new Float32Array(16 * 2).fill(0.5));
  standaloneRing.destroy();
  standaloneRing.destroy();
  assert.equal(standaloneRing.destroyed, true);
  assert.equal(standaloneRing.availableFrames(), 0);
  assert.equal(standaloneRing.freeFrames(), 0);
  assert.equal(standaloneRing.pushSamples(new Float32Array(8 * 2).fill(0.2)), 0);
  const zOut = new Float32Array(8 * 2).fill(1.0);
  assert.equal(standaloneRing.pullSamples(zOut), 0);
  assert.equal(zOut[0], 0.0);

  const standaloneReader = new GuestPcmRingReader(guest.descriptor);
  standaloneReader.destroy();
  standaloneReader.destroy();
  assert.equal(standaloneReader.destroyed, true);
  assert.equal(standaloneReader.availableFrames(), 0);
  const rOut = new Float32Array(8 * 2).fill(1.0);
  const rRes = standaloneReader.readInto(rOut, 8);
  assert.equal(rRes.framesRead, 0);
  assert.equal(rRes.underrun, true);
  assert.equal(rOut[0], 0.0);

  // AudioMixer.destroy() releases scratch backing & voice pool and stays reusable if re-rendered.
  const m = new AudioMixer({ sampleRate: 48000, initialBufferFrames: 512 });
  m.createVoice({ samples: new Float32Array(64).fill(0.4), loop: true });
  m.renderFrames(128);
  m.destroy();
  m.destroy();
  assert.equal(m.getStats().scratchCapacityFrames, 0);
  assert.equal(m.getStats().totalVoices, 0);
  assert.equal(m._voicePool.length, 0);
  // Safe post-destroy reuse lazily re-acquires scratch without crashing.
  const silentAfter = m.renderFrames(64);
  assert.equal(silentAfter.length, 128);
  assert.equal(silentAfter[0], 0.0);
});

// ---------------------------------------------------------------------------
// 6. Dual Classic Web Worker (importScripts + globalThis) & Standalone VM Parity
// ---------------------------------------------------------------------------

test('classic Web Worker importScripts + standalone VM fallbacks & Node CommonJS export parity', () => {
  // A. Standalone audio_ring_protocol.js without audio_dsp_kernels.js handles declick & pullPlanarSamples.
  const standaloneSandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Int32Array,
    Float32Array,
    Atomics,
    Math,
    Number,
    Object,
    Array,
    Set,
    Error,
    TypeError,
    RangeError,
    Date,
  };
  const standaloneCtx = vm.createContext(standaloneSandbox);
  standaloneCtx.globalThis = standaloneCtx;
  standaloneCtx.self = standaloneCtx;
  vm.runInContext(
    fs.readFileSync(path.join(WORKERS_DIR, 'audio_ring_protocol.js'), 'utf8'),
    standaloneCtx,
    { filename: 'audio_ring_protocol.js' }
  );
  const proto = standaloneCtx.PlayGta6AudioRingProtocol;
  assert.ok(proto);
  const sRing = proto.AudioRingBuffer.create(64, 2, { declickFrames: 8, fadeCurve: 'cosine' });
  sRing.pushSamples(new Float32Array(16 * 2).fill(0.6));
  const pOut = [new Float32Array(16), new Float32Array(16)];
  assert.equal(sRing.pullPlanarSamples(pOut, 16), 16);
  assert.ok(Math.abs(pOut[0][0] - 0.6) < 1e-6);
  // Underrun fade-out & recovery fade-in in standalone mode (no audio_dsp_kernels.js) must not throw!
  const uOut = new Float32Array(16 * 2);
  assert.equal(sRing.pullSamples(uOut, 1.0, 16), 0);
  assert.equal(uOut[15 * 2], 0.0);
  sRing.pushSamples(new Float32Array(16 * 2).fill(0.6));
  assert.equal(sRing.pullSamples(uOut, 1.0, 16), 16);
  assert.equal(uOut[0], 0.0);
  sRing.destroy();

  // B. Full classic Web Worker double importScripts of all 3 modules + exact Node CommonJS parity.
  const workerSandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Int16Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    Atomics,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    Error,
    TypeError,
    RangeError,
    Date,
    setInterval: () => 1,
    clearInterval: () => {},
  };
  const wCtx = vm.createContext(workerSandbox);
  wCtx.globalThis = wCtx;
  wCtx.self = wCtx;
  wCtx.importScripts = (...files) => {
    for (const rel of files) {
      const full = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(fs.readFileSync(full, 'utf8'), wCtx, { filename: full });
    }
  };

  assert.doesNotThrow(() => {
    wCtx.importScripts('./audio_dsp_kernels.js', './audio_ring_protocol.js', './audio_mixer.js', './audio_worker.js');
    wCtx.importScripts('./audio_ring_protocol.js', './audio_mixer.js', './audio_worker.js');
  });

  assert.ok(wCtx.PlayGta6AudioRingProtocol);
  assert.ok(wCtx.PlayGta6AudioMixer);
  assert.ok(wCtx.PlayGta6Audio);
  assert.deepEqual(
    Object.keys(wCtx.PlayGta6Audio).sort(),
    Object.keys(workerMod).sort()
  );
  assert.deepEqual(
    Object.keys(wCtx.PlayGta6AudioMixer).sort(),
    Object.keys(mixerMod).sort()
  );
  assert.deepEqual(
    Object.keys(wCtx.PlayGta6AudioRingProtocol).sort(),
    Object.keys(ringMod).sort()
  );
});
