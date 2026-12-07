import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const dspMod = require('../web/workers/audio_dsp_kernels.js');
const ringMod = require('../web/workers/audio_ring_protocol.js');
const audioWorkerMod = require('../web/workers/audio_worker.js');

const {
  DEFAULT_SAMPLE_RATE,
  MIN_SAMPLE_RATE,
  MAX_SAMPLE_RATE,
  DEFAULT_CHANNELS,
  MAX_CHANNELS,
  DEFAULT_MAX_PCM_BYTES,
  DEFAULT_DECLICK_FRAMES,
  MAX_DECLICK_FRAMES,
  DEFAULT_FADE_CURVE,
  DEFAULT_SOFT_CLIP_KNEE,
  ITU_BS775_CENTER_GAIN,
  ITU_BS775_SURROUND_GAIN,
  ITU_BS775_LFE_GAIN,
  MAX_RESAMPLE_RATIO,
  DEFAULT_MAX_RESAMPLE_FRAMES,
  SUPPORTED_DOWNMIX_CHANNELS,
  PcmScratchPool,
  deinterleavePcm,
  interleavePcm,
  extractSafePcmSamples,
  extractPlanarPcmPayload,
  clonePcmForTransfer,
  softClipSample,
  applyFadeRamp,
  applyHalfCosineFadeIn,
  applyHalfCosineFadeOutInPlace,
  applyHalfCosineTailFadeOut,
  applyHalfCosineStereoCrossfade,
  sanitizeAndSoftLimitBuffer,
  downmixToStereo,
  resampleLinear,
} = dspMod;

const {
  AudioRingBuffer,
  GuestPcmRingReader,
  OUTPUT_STATES,
  OVERFLOW_POLICIES,
  DEFAULT_CAPACITY_FRAMES,
  MAX_CAPACITY_FRAMES,
  DEFAULT_DRAIN_INTERVAL_MS,
  DEFAULT_ACTIVE_PUMP_INTERVAL_MS,
  DEFAULT_TARGET_LATENCY_MS,
  MIN_TARGET_LATENCY_MS,
  MAX_TARGET_LATENCY_MS,
  DEFAULT_OVERFLOW_POLICY,
  DEFAULT_MAX_FILL_RATIO,
  DEFAULT_UNDERRUN_RECOVERY_FRAMES,
  GUEST_PCM_RING_DEFAULT_SAMPLE_RATE,
  GUEST_PCM_RING_CHANNELS,
  GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES,
  GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES,
  GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES,
  PROGRESS_CHANNEL_NAME,
  DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS,
  HDR_WRITE_CURSOR,
  HDR_READ_CURSOR,
  HDR_CAPACITY_FRAMES,
  HDR_CHANNELS,
  RING_HEADER_INT32_COUNT,
  RING_HEADER_BYTES,
  clampTargetLatencyMs,
  sanitizeTransferList,
  sanitizeErrorMessage,
  normalizeDoubleModuloCursor,
  computeRingUsedFrames,
  initAudioRingHeader,
  resetAudioRingHeaderCounters,
  readAudioRingHeader,
  buildAudioTelemetrySnapshot,
  extractRingSabFromMessage,
  extractGuestRingDescriptor,
  classifyAudioWorkerMessage,
  formatFirstGuestDrainMilestoneLabel,
  buildAudioStatsReply,
} = ringMod;

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Int16Array,
    Uint16Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    Float64Array,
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
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

function createMockGuestRing({ capacitySamples = 1024, baseOffset = 64, sampleRate = 48000 } = {}) {
  const sab = new SharedArrayBuffer(baseOffset + capacitySamples * 4 + 64);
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

// ---------------------------------------------------------------------------
// 1. Export Identity & Structural Modularization Guarantees
// ---------------------------------------------------------------------------

test('audio_worker.js preserves 100% of public exports with exact === identity to extracted modules', () => {
  const dspSharedKeys = [
    'PcmScratchPool',
    'DEFAULT_SAMPLE_RATE',
    'DEFAULT_CHANNELS',
    'MAX_CHANNELS',
    'DEFAULT_MAX_PCM_BYTES',
    'DEFAULT_DECLICK_FRAMES',
    'MAX_DECLICK_FRAMES',
    'DEFAULT_FADE_CURVE',
    'DEFAULT_SOFT_CLIP_KNEE',
    'ITU_BS775_CENTER_GAIN',
    'ITU_BS775_SURROUND_GAIN',
    'ITU_BS775_LFE_GAIN',
    'MAX_RESAMPLE_RATIO',
    'DEFAULT_MAX_RESAMPLE_FRAMES',
    'SUPPORTED_DOWNMIX_CHANNELS',
    'deinterleavePcm',
    'interleavePcm',
    'extractSafePcmSamples',
    'clonePcmForTransfer',
    'softClipSample',
    'applyFadeRamp',
    'sanitizeAndSoftLimitBuffer',
    'downmixToStereo',
    'resampleLinear',
  ];

  const ringSharedKeys = [
    'AudioRingBuffer',
    'GuestPcmRingReader',
    'OUTPUT_STATES',
    'OVERFLOW_POLICIES',
    'DEFAULT_CAPACITY_FRAMES',
    'MAX_CAPACITY_FRAMES',
    'DEFAULT_DRAIN_INTERVAL_MS',
    'DEFAULT_ACTIVE_PUMP_INTERVAL_MS',
    'DEFAULT_TARGET_LATENCY_MS',
    'MIN_TARGET_LATENCY_MS',
    'MAX_TARGET_LATENCY_MS',
    'DEFAULT_OVERFLOW_POLICY',
    'DEFAULT_MAX_FILL_RATIO',
    'DEFAULT_UNDERRUN_RECOVERY_FRAMES',
    'GUEST_PCM_RING_DEFAULT_SAMPLE_RATE',
    'GUEST_PCM_RING_CHANNELS',
    'GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES',
    'GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES',
    'GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES',
    'PROGRESS_CHANNEL_NAME',
    'DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS',
    'RING_HEADER_BYTES',
    'clampTargetLatencyMs',
    'sanitizeTransferList',
    'buildAudioTelemetrySnapshot',
  ];

  for (const key of dspSharedKeys) {
    assert.strictEqual(
      audioWorkerMod[key],
      dspMod[key],
      `audio_worker.js export "${key}" must be === audio_dsp_kernels.js.${key}`
    );
  }

  for (const key of ringSharedKeys) {
    assert.strictEqual(
      audioWorkerMod[key],
      ringMod[key],
      `audio_worker.js export "${key}" must be === audio_ring_protocol.js.${key}`
    );
  }

  assert.strictEqual(typeof audioWorkerMod.AudioMixerWorker, 'function');
  assert.strictEqual(
    Object.keys(audioWorkerMod).length,
    dspSharedKeys.length + ringSharedKeys.length + 1,
    'audio_worker.js must preserve exact 50-key public export surface'
  );
});

test('audio_worker.js line count is substantially reduced and delegates cleanly', () => {
  const workerSrc = readWorkerSource('audio_worker.js');
  const lineCount = workerSrc.split(/\r?\n/).length;
  assert.ok(
    lineCount < 3800,
    `Expected audio_worker.js to be < 3800 lines after extraction, got ${lineCount}`
  );
  assert.ok(workerSrc.includes('./audio_dsp_kernels.js'));
  assert.ok(workerSrc.includes('./audio_ring_protocol.js'));
  assert.ok(workerSrc.includes('PlayGta6AudioDspKernels'));
  assert.ok(workerSrc.includes('PlayGta6AudioRingProtocol'));
});

// ---------------------------------------------------------------------------
// 2. Classic Web Worker VM Compatibility (Standalone & Double importScripts)
// ---------------------------------------------------------------------------

test('classic Web Worker VM loads audio_dsp_kernels.js and audio_ring_protocol.js standalone and tolerates double importScripts', () => {
  const { ctx, imported } = createWorkerVm();

  assert.doesNotThrow(() => {
    ctx.importScripts('./audio_dsp_kernels.js');
    ctx.importScripts('./audio_dsp_kernels.js');
    ctx.importScripts('./audio_ring_protocol.js');
    ctx.importScripts('./audio_ring_protocol.js');
  }, 'double importScripts of both extracted modules must not throw SyntaxError');

  assert.equal(imported.length, 4);
  assert.ok(ctx.PlayGta6AudioDspKernels, 'globalThis.PlayGta6AudioDspKernels must exist');
  assert.ok(ctx.PlayGta6AudioRingProtocol, 'globalThis.PlayGta6AudioRingProtocol must exist');

  // Verify zero accidental global leakage outside the UMD namespace.
  assert.strictEqual(ctx.PcmScratchPool, undefined);
  assert.strictEqual(ctx.AudioRingBuffer, undefined);
  assert.strictEqual(ctx.GuestPcmRingReader, undefined);
  assert.strictEqual(ctx.applyFadeRamp, undefined);

  // Load audio_worker.js in the same classic Worker VM and assert exact === identity.
  const workerSrc = readWorkerSource('audio_worker.js');
  vm.runInContext(workerSrc, ctx, { filename: path.join(WORKERS_DIR, 'audio_worker.js') });

  assert.ok(ctx.PlayGta6Audio, 'globalThis.PlayGta6Audio must exist');
  assert.strictEqual(ctx.PlayGta6Audio.PcmScratchPool, ctx.PlayGta6AudioDspKernels.PcmScratchPool);
  assert.strictEqual(ctx.PlayGta6Audio.applyFadeRamp, ctx.PlayGta6AudioDspKernels.applyFadeRamp);
  assert.strictEqual(ctx.PlayGta6Audio.downmixToStereo, ctx.PlayGta6AudioDspKernels.downmixToStereo);
  assert.strictEqual(ctx.PlayGta6Audio.resampleLinear, ctx.PlayGta6AudioDspKernels.resampleLinear);
  assert.strictEqual(ctx.PlayGta6Audio.AudioRingBuffer, ctx.PlayGta6AudioRingProtocol.AudioRingBuffer);
  assert.strictEqual(ctx.PlayGta6Audio.GuestPcmRingReader, ctx.PlayGta6AudioRingProtocol.GuestPcmRingReader);
  assert.strictEqual(
    ctx.PlayGta6Audio.buildAudioTelemetrySnapshot,
    ctx.PlayGta6AudioRingProtocol.buildAudioTelemetrySnapshot
  );
  assert.strictEqual(ctx.PlayGta6Audio.OUTPUT_STATES, ctx.PlayGta6AudioRingProtocol.OUTPUT_STATES);
});

test('classic Dedicated Worker VM auto-imports sibling scripts and executes full 48 kHz audio lifecycle', () => {
  const posted = [];
  const { ctx, imported } = createWorkerVm({
    extraGlobals: {
      postMessage(msg) {
        posted.push(msg);
      },
    },
  });

  const workerSrc = readWorkerSource('audio_worker.js');
  vm.runInContext(workerSrc, ctx, { filename: path.join(WORKERS_DIR, 'audio_worker.js') });

  assert.ok(imported.includes('./audio_dsp_kernels.js'));
  assert.ok(imported.includes('./audio_ring_protocol.js'));
  assert.strictEqual(typeof ctx.self.onmessage, 'function');
  assert.ok(ctx.self.playGta6AudioWorker);

  // Boot worker -> push 5.1 surround + 44.1 kHz packet -> attach guest ring -> drain -> stats -> stop.
  ctx.self.onmessage({ data: { init: true, sampleRate: 48000, channels: 2, capacityFrames: 2048 } });
  assert.equal(posted[0].ready, true);
  assert.equal(posted[0].sampleRate, 48000);
  assert.equal(posted[0].channels, 2);

  const surround51 = new Float32Array(64 * 6);
  for (let f = 0; f < 64; f++) {
    surround51[f * 6 + 0] = 0.25;
    surround51[f * 6 + 1] = -0.25;
    surround51[f * 6 + 2] = 0.2;
    surround51[f * 6 + 4] = 0.1;
    surround51[f * 6 + 5] = -0.1;
  }
  ctx.self.onmessage({
    data: { pushPcm: true, id: 'p1', channels: 6, sampleRate: 44100, samples: surround51 },
  });
  const pushReply = posted.find((m) => m.id === 'p1');
  assert.ok(pushReply && pushReply.pushedFrames > 64, '44.1 -> 48 kHz downmixed packet must push');

  const guest = createMockGuestRing({ capacitySamples: 2048, sampleRate: 48000 });
  const stereo = new Float32Array(128 * 2).fill(0.35);
  guest.push(stereo);
  ctx.self.onmessage({
    data: { type: 'attach-guest-pcm-ring', id: 'g1', ...guest.descriptor },
  });
  assert.equal(posted.find((m) => m.id === 'g1').attached, true);

  ctx.self.onmessage({
    data: { type: 'drain-guest-pcm-ring', id: 'g2', maxFrames: 128 },
  });
  const drainReply = posted.find((m) => m.id === 'g2');
  assert.equal(drainReply.framesDrained, 128);
  assert.equal(drainReply.zeroAlloc, true);

  ctx.self.onmessage({ data: { stats: true, id: 's1' } });
  const statsReply = posted.find((m) => m.id === 's1');
  assert.equal(statsReply.type, 'audio-stats');
  assert.equal(statsReply.stats.downmixedFrames, 64);
  assert.ok(statsReply.stats.resampledFrames > 64);
  assert.equal(statsReply.stats.guestFramesDrained, 128);

  ctx.self.onmessage({ data: { stop: true, id: 'stop1' } });
  assert.equal(posted.find((m) => m.id === 'stop1').stopped, true);
});

test('audio_ring_protocol.js works standalone in isolated VM without importScripts or require for ring/protocol helpers', () => {
  const { ctx } = createWorkerVm({ withImportScripts: false });
  const ringSrc = readWorkerSource('audio_ring_protocol.js');
  vm.runInContext(ringSrc, ctx, { filename: path.join(WORKERS_DIR, 'audio_ring_protocol.js') });

  const proto = ctx.PlayGta6AudioRingProtocol;
  assert.ok(proto);
  assert.equal(proto.RING_HEADER_BYTES, 32);
  assert.equal(proto.clampTargetLatencyMs(200), 120);
  assert.equal(proto.clampTargetLatencyMs(5), 10);
  assert.equal(proto.classifyAudioWorkerMessage({ type: 'attach-guest-pcm-ring' }), 'attach-guest-pcm-ring');

  const ring = proto.AudioRingBuffer.create(64, 2);
  const pcm = new Float32Array(16 * 2).fill(0.5);
  assert.equal(ring.pushSamples(pcm), 16);
  const out = new Float32Array(16 * 2);
  assert.equal(ring.pullSamples(out), 16);
  assert.equal(out[0], 0.5);

  const snap = proto.buildAudioTelemetrySnapshot(ring, { timestamp: 4242 });
  assert.equal(snap.type, 'audio-stats');
  assert.equal(snap.timestamp, 4242);
  assert.equal(snap.stats.capacityFrames, 64);
});

// ---------------------------------------------------------------------------
// 3. DSP Kernel Bit/Sample Accuracy & Zero-Alloc Tests (audio_dsp_kernels.js)
// ---------------------------------------------------------------------------

test('audio_dsp_kernels.js cosine ramp recurrences match Math.cos < 1e-6 with 0 Math.cos calls for short ramps', () => {
  const frames = 256;
  const stereo = new Float32Array(frames * 2);
  for (let i = 0; i < stereo.length; i++) stereo[i] = 0.8;

  const origCos = Math.cos;
  let cosCalls = 0;
  Math.cos = (...args) => {
    cosCalls += 1;
    return origCos(...args);
  };
  try {
    applyFadeRamp(stereo, 2, frames, 0.2, 0.9);
  } finally {
    Math.cos = origCos;
  }

  assert.equal(cosCalls, 0);
  assert.ok(Math.abs(stereo[0] - 0.8 * 0.2) < 1e-6);
  assert.ok(Math.abs(stereo[(frames - 1) * 2] - 0.8 * 0.9) < 1e-6);
  for (let f = 1; f < frames - 1; f++) {
    const expectedGain = 0.2 + 0.7 * 0.5 * (1.0 - Math.cos((Math.PI * f) / (frames - 1)));
    assert.ok(Math.abs(stereo[f * 2] - Math.fround(0.8 * expectedGain)) < 1e-6);
  }

  // Test extracted fade-in, fade-out, tail fade-out, and stereo crossfade helpers.
  const bufIn = new Float32Array(32 * 2).fill(1.0);
  applyHalfCosineFadeIn(bufIn, 2, 32, 0, 32);
  assert.equal(bufIn[0], 0.0);
  assert.ok(Math.abs(bufIn[16 * 2] - 0.5) < 1e-6);

  const bufOut = new Float32Array(32 * 2).fill(1.0);
  applyHalfCosineFadeOutInPlace(bufOut, 2, 0, 32);
  assert.equal(bufOut[31 * 2], 0.0);
  assert.ok(Math.abs(bufOut[15 * 2] - 0.5) < 1e-6);

  const tailOut = new Float32Array(16 * 2);
  const ranCosine = applyHalfCosineTailFadeOut(tailOut, 2, 0, 16, new Float32Array([0.6, -0.6]), true);
  assert.equal(ranCosine, true);
  assert.equal(tailOut[15 * 2], 0.0);
  assert.ok(tailOut[0] > 0.5 && tailOut[0] < 0.6);

  const xfadeOld = new Float32Array(32 * 2).fill(0.4);
  const xfadeNew = new Float32Array(32 * 2).fill(-0.6);
  const peak = applyHalfCosineStereoCrossfade(xfadeNew, xfadeOld, 32, 0.0);
  assert.ok(peak >= 0.55 && peak <= 0.61);
  const refMid = 0.4 * (1 - 0.5 * (1 - Math.cos((Math.PI * 16) / 33))) + -0.6 * (0.5 * (1 - Math.cos((Math.PI * 16) / 33)));
  assert.ok(Math.abs(xfadeNew[15 * 2] - Math.fround(refMid)) < 1e-6);
});

test('audio_dsp_kernels.js soft-clip limiter, ITU-R BS.775 downmix, resampler, and PcmScratchPool stay bit-accurate', () => {
  // Soft-clip below knee is bit-exact; above knee is smoothly bounded in [-1, 1]; NaN -> 0.
  assert.strictEqual(softClipSample(0.5, 0.95), 0.5);
  assert.strictEqual(softClipSample(-0.95, 0.95), -0.95);
  assert.strictEqual(softClipSample(Number.NaN, 0.95), 0.0);
  assert.strictEqual(softClipSample(Number.POSITIVE_INFINITY, 0.95), 0.0);
  const limitedPos = softClipSample(2.5, 0.95);
  assert.ok(limitedPos > 0.95 && limitedPos <= 1.0);

  const limBuf = new Float32Array([0.4, -0.4, 1.5, -2.0, Number.NaN, Number.NEGATIVE_INFINITY]);
  const limStats = { softClippedSamples: 0, nonFiniteSanitized: 0 };
  const retStats = sanitizeAndSoftLimitBuffer(limBuf, limBuf.length, 0.95, limStats);
  assert.strictEqual(retStats, limStats);
  assert.equal(limStats.softClippedSamples, 2);
  assert.equal(limStats.nonFiniteSanitized, 2);
  assert.strictEqual(limBuf[0], Math.fround(0.4));
  assert.strictEqual(limBuf[4], 0.0);
  assert.strictEqual(limBuf[5], 0.0);

  // ITU-R BS.775 5.1 downmix with exact weights.
  const f51 = new Float32Array([0.2, 0.1, 0.4, 0.9, 0.2, -0.2]);
  const st = downmixToStereo(f51, 6, { softClip: false });
  assert.ok(Math.abs(st[0] - Math.fround(0.2 + 0.4 * ITU_BS775_CENTER_GAIN + 0.2 * ITU_BS775_SURROUND_GAIN)) < 1e-6);
  assert.ok(Math.abs(st[1] - Math.fround(0.1 + 0.4 * ITU_BS775_CENTER_GAIN - 0.2 * ITU_BS775_SURROUND_GAIN)) < 1e-6);
  assert.strictEqual(ITU_BS775_LFE_GAIN, 0.0);

  // 4-tap Catmull-Rom resampler 44.1 kHz -> 48 kHz preserves DC constant and carries boundary frames cleanly.
  const dc441 = new Float32Array(441 * 2).fill(0.375);
  const state = { phase: 0.0 };
  const rs48 = resampleLinear(dc441, 2, 44100, 48000, { state });
  assert.equal(rs48.length, 479 * 2);
  for (let i = 0; i < rs48.length; i++) {
    assert.ok(Math.abs(rs48[i] - 0.375) < 1e-6);
  }
  const rs48Next = resampleLinear(dc441, 2, 44100, 48000, { state });
  assert.equal(rs48Next.length, 480 * 2);
  for (let i = 0; i < rs48Next.length; i++) {
    assert.ok(Math.abs(rs48Next[i] - 0.375) < 1e-6);
  }

  // Planar <-> interleaved roundtrip + extractPlanarPcmPayload + clonePcmForTransfer + PcmScratchPool.
  const pool = new PcmScratchPool({ maxSamples: 4096 });
  const srcInterleaved = new Float32Array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3]);
  const planar = deinterleavePcm(srcInterleaved, 2, 3);
  const back = interleavePcm(planar, 3);
  assert.deepEqual(Array.from(back), Array.from(srcInterleaved));

  const outRes = { ok: false, pcm: null, copiedFromSab: false, sanitizedSamples: 0, channels: 0, error: '' };
  const extPlanar = extractPlanarPcmPayload(planar, { maxPcmBytes: 4096, scratch: pool, outResult: outRes });
  assert.strictEqual(extPlanar, outRes);
  assert.equal(extPlanar.ok, true);
  assert.equal(extPlanar.channels, 2);
  assert.deepEqual(Array.from(extPlanar.pcm), Array.from(srcInterleaved));

  const sab = new SharedArrayBuffer(16);
  new Float32Array(sab).set([0.25, -0.25, Number.NaN, 0.5]);
  const cloned = clonePcmForTransfer(new Float32Array(sab));
  assert.equal(cloned.ok, true);
  assert.equal(cloned.copiedFromSab, true);
  assert.equal(cloned.sanitizedSamples, 1);
  assert.equal(cloned.transfer.length, 1);
  assert.ok(cloned.transfer[0] instanceof ArrayBuffer);
  assert.deepEqual(Array.from(cloned.pcm), [0.25, -0.25, 0.0, 0.5]);

  // Verify basic constants range sanity.
  assert.equal(DEFAULT_SAMPLE_RATE, 48000);
  assert.equal(MIN_SAMPLE_RATE, 8000);
  assert.equal(MAX_SAMPLE_RATE, 384000);
  assert.equal(DEFAULT_CHANNELS, 2);
  assert.equal(MAX_CHANNELS, 8);
  assert.equal(DEFAULT_MAX_PCM_BYTES, 4 * 1024 * 1024);
  assert.equal(DEFAULT_DECLICK_FRAMES, 32);
  assert.equal(MAX_DECLICK_FRAMES, 4096);
  assert.equal(DEFAULT_FADE_CURVE, 'linear');
  assert.equal(DEFAULT_SOFT_CLIP_KNEE, 1.0);
  assert.equal(MAX_RESAMPLE_RATIO, 16);
  assert.equal(DEFAULT_MAX_RESAMPLE_FRAMES, 524288);
  assert.deepEqual(Array.from(SUPPORTED_DOWNMIX_CHANNELS), [1, 2, 4, 6, 8]);
});

// ---------------------------------------------------------------------------
// 4. SAB Ring Header, Atomic Cursors, Telemetry & Message Protocol Codecs
// ---------------------------------------------------------------------------

test('audio_ring_protocol.js SAB header helpers, uint32 wrap-around, telemetry, and message codecs work accurately', () => {
  // Atomic header init / read / reset helpers.
  const sab = new SharedArrayBuffer(RING_HEADER_BYTES + 64 * 2 * 4);
  const ctrl = new Int32Array(sab, 0, RING_HEADER_INT32_COUNT);
  initAudioRingHeader(ctrl, 64, 2);
  Atomics.store(ctrl, HDR_WRITE_CURSOR, 20);
  Atomics.store(ctrl, HDR_READ_CURSOR, 8);
  const hdr = readAudioRingHeader(ctrl);
  assert.equal(hdr.capacityFrames, 64);
  assert.equal(hdr.channels, 2);
  assert.equal(hdr.writeCursor, 20);
  assert.equal(hdr.readCursor, 8);
  assert.equal(computeRingUsedFrames(20, 8, 64, 128), 12);
  assert.equal(computeRingUsedFrames(10, 120, 64, 128), 18);
  assert.equal(normalizeDoubleModuloCursor(-4, 128), 124);

  resetAudioRingHeaderCounters(ctrl);
  const afterReset = readAudioRingHeader(ctrl);
  assert.equal(afterReset.writeCursor, 0);
  assert.equal(afterReset.readCursor, 0);
  assert.equal(afterReset.capacityFrames, 64);
  assert.equal(afterReset.channels, 2);

  // GuestPcmRingReader uint32 wrap-around across 2^32 boundary.
  const mock = createMockGuestRing({ capacitySamples: 64, sampleRate: 48000 });
  const startIdx = 0xfffffff8 >>> 0;
  Atomics.store(mock.readCtrl, 0, startIdx | 0);
  Atomics.store(mock.writeCtrl, 0, startIdx | 0);
  const reader = new GuestPcmRingReader(mock.descriptor);
  const wrapSamples = new Float32Array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.6, -0.6]);
  mock.push(wrapSamples);
  assert.equal(reader.availableFrames(), 6);
  const readOut = new Float32Array(6 * 2);
  const readRes = reader.readInto(readOut, 6, { softClip: true });
  assert.equal(readRes.framesRead, 6);
  assert.deepEqual(Array.from(readOut), Array.from(wrapSamples));
  assert.equal(reader.readCursor(), ((startIdx + 12) >>> 0));

  // Message codecs, transfer list sanitizer, error sanitizer, and telemetry snapshot builder.
  assert.equal(classifyAudioWorkerMessage(null), 'invalid');
  assert.equal(classifyAudioWorkerMessage({ init: true }), 'init');
  assert.equal(classifyAudioWorkerMessage({ type: 'attach-ring-sab' }), 'attach-ring-sab');
  assert.equal(classifyAudioWorkerMessage({ pushPcm: true }), 'push-pcm');
  assert.equal(classifyAudioWorkerMessage({ type: 'audio-context-state' }), 'set-output-state');
  assert.equal(classifyAudioWorkerMessage({ type: 'request-audio-stats' }), 'stats');
  assert.equal(classifyAudioWorkerMessage({ unknown: 1 }), 'unknown');

  const ab = new ArrayBuffer(16);
  const filtered = sanitizeTransferList([sab, ab, ab, new Float32Array(ab), null]);
  assert.deepEqual(filtered, [ab]);

  assert.strictEqual(extractRingSabFromMessage({ audioSab: sab }), sab);
  assert.strictEqual(extractRingSabFromMessage({ ringSab: sab }), sab);
  const innerDesc = { sab, capacitySamples: 64 };
  assert.strictEqual(extractGuestRingDescriptor({ descriptor: innerDesc }), innerDesc);

  const errMsg = sanitizeErrorMessage(new Error('line1\nline2\tline3'));
  assert.equal(errMsg, 'line1 line2 line3');

  const milestone = formatFirstGuestDrainMilestoneLabel(960, 48000, 0.45);
  assert.equal(milestone, '[audio] first_guest_pcm_drain guest_frames_drained=960 sampleRate=48000 peak=0.4500');

  const reply = buildAudioStatsReply(
    { initialized: true, framesDrained: 480, outputState: 'running', leakedHostPath: '/secret/game.rpf' },
    'req-9',
    { timestamp: 9999 }
  );
  assert.equal(reply.type, 'audio-stats');
  assert.equal(reply.id, 'req-9');
  assert.equal(reply.timestamp, 9999);
  assert.equal(reply.stats.outputState, OUTPUT_STATES.ACTIVE);
  assert.equal(reply.stats.framesDrained, 480);
  assert.equal('leakedHostPath' in reply.stats, false);

  // Constants sanity.
  assert.equal(DEFAULT_CAPACITY_FRAMES, 16384);
  assert.equal(MAX_CAPACITY_FRAMES, 1048576);
  assert.equal(DEFAULT_DRAIN_INTERVAL_MS, 20);
  assert.equal(DEFAULT_ACTIVE_PUMP_INTERVAL_MS, 8);
  assert.equal(DEFAULT_TARGET_LATENCY_MS, 30);
  assert.equal(MIN_TARGET_LATENCY_MS, 10);
  assert.equal(MAX_TARGET_LATENCY_MS, 120);
  assert.equal(DEFAULT_OVERFLOW_POLICY, OVERFLOW_POLICIES.DROP_TAIL);
  assert.equal(DEFAULT_MAX_FILL_RATIO, 1.0);
  assert.equal(DEFAULT_UNDERRUN_RECOVERY_FRAMES, 0);
  assert.equal(GUEST_PCM_RING_DEFAULT_SAMPLE_RATE, 48000);
  assert.equal(GUEST_PCM_RING_CHANNELS, 2);
  assert.equal(GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES, 1 << 17);
  assert.equal(GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES, 480);
  assert.equal(GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES, 4096);
  assert.equal(PROGRESS_CHANNEL_NAME, 'game-progress');
  assert.equal(DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS, 1000);
  assert.equal(HDR_CAPACITY_FRAMES, 2);
  assert.equal(HDR_CHANNELS, 3);
});
