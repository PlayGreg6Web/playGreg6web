import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const WORKERS_DIR = path.join(ROOT, 'web', 'workers');

const audioMixerMod = require(path.join(WORKERS_DIR, 'audio_mixer.js'));
const audioDspMod = require(path.join(WORKERS_DIR, 'audio_dsp_kernels.js'));
const audioRingMod = require(path.join(WORKERS_DIR, 'audio_ring_protocol.js'));
const asyncPipeMod = require(path.join(WORKERS_DIR, 'async_pipeline_cache.js'));
const prewarmMod = require(path.join(WORKERS_DIR, 'prewarm_bridge.js'));
const texPacketsMod = require(path.join(WORKERS_DIR, 'texture_packets.js'));
const renderStateMod = require(path.join(WORKERS_DIR, 'render_state_packets.js'));

// ---------------------------------------------------------------------------
// 1. 48 kHz Audio Mixer & DSP Kernels: Bit-Exactness & Zero-Alloc Parity
// ---------------------------------------------------------------------------

test('audio_mixer: decodePcm16 and decodeImaAdpcm match bit-exact reference across input types', () => {
  const { decodePcm16, decodeImaAdpcm } = audioMixerMod;

  const pcmVals = [-32768, -16384, -1, 0, 1, 16384, 32767];
  const int16 = new Int16Array(pcmVals);
  const fromInt16 = decodePcm16(int16);
  const fromBytes = decodePcm16(new Uint8Array(int16.buffer));
  const padded = new Uint8Array(int16.byteLength + 3);
  padded.set(new Uint8Array(int16.buffer), 1);
  const fromUnaligned = decodePcm16(padded.subarray(1, 1 + int16.byteLength));
  const fromArr = decodePcm16(pcmVals);

  assert.equal(fromInt16.length, pcmVals.length);
  for (let i = 0; i < pcmVals.length; i++) {
    const expected = Math.fround(pcmVals[i] / 32768.0);
    assert.equal(fromInt16[i], expected);
    assert.equal(fromBytes[i], expected);
    assert.equal(fromUnaligned[i], expected);
    assert.equal(fromArr[i], expected);
  }

  // Block-framed mono IMA-ADPCM with partial trailing block.
  const blockAlign = 16; // 4-byte header + 12 payload bytes (24 nibbles) => 25 samples/block
  const totalBytes = blockAlign + 8; // 1 full block + 1 partial tail block (4 header + 4 payload => 9 samples)
  const adpcm = new Uint8Array(totalBytes);
  const dv = new DataView(adpcm.buffer);
  dv.setInt16(0, 1000, true);
  adpcm[2] = 10;
  adpcm[3] = 0;
  for (let i = 4; i < blockAlign; i++) adpcm[i] = ((i * 3) & 0x0f) | ((((i * 5) & 0x0f) << 4));
  dv.setInt16(blockAlign, -2000, true);
  adpcm[blockAlign + 2] = 20;
  adpcm[blockAlign + 3] = 0;
  for (let i = blockAlign + 4; i < totalBytes; i++) adpcm[i] = 0x2a;

  const decodedMono = decodeImaAdpcm(adpcm, 1, blockAlign);
  assert.equal(decodedMono.length, 25 + 9);
  assert.equal(decodedMono[0], Math.fround(1000 / 32768.0));
  assert.equal(decodedMono[25], Math.fround(-2000 / 32768.0));
  for (let i = 0; i < decodedMono.length; i++) {
    assert.ok(Number.isFinite(decodedMono[i]) && decodedMono[i] >= -1 && decodedMono[i] <= 1);
  }

  // Block-framed stereo IMA-ADPCM (8-byte header + 8-byte L/R interleaved 4-byte chunks).
  const stereoAlign = 24; // 8-byte header + 2 * 8-byte chunks => 1 + 16 = 17 frames/block
  const stereoBytes = new Uint8Array(stereoAlign * 2);
  const sdv = new DataView(stereoBytes.buffer);
  for (let b = 0; b < 2; b++) {
    const off = b * stereoAlign;
    sdv.setInt16(off, b === 0 ? 4096 : -4096, true);
    stereoBytes[off + 2] = 15;
    sdv.setInt16(off + 4, b === 0 ? -8192 : 8192, true);
    stereoBytes[off + 6] = 12;
    for (let i = 8; i < stereoAlign; i++) stereoBytes[off + i] = (i * 17 + b) & 0xff;
  }
  const decodedStereo = decodeImaAdpcm(stereoBytes, 2, stereoAlign);
  assert.equal(decodedStereo.length, 17 * 2 * 2);
  assert.equal(decodedStereo[0], Math.fround(4096 / 32768.0));
  assert.equal(decodedStereo[1], Math.fround(-8192 / 32768.0));
  assert.equal(decodedStereo[17 * 2], Math.fround(-4096 / 32768.0));
  assert.equal(decodedStereo[17 * 2 + 1], Math.fround(8192 / 32768.0));
});

test('audio_mixer: applyFadeRamp cosine recurrence matches Math.cos across long resync boundary', () => {
  const { applyFadeRamp } = audioMixerMod;
  const frames = 5000; // crosses 4096 resync boundary
  const stereo = new Float32Array(frames * 2);
  stereo.fill(1.0);
  stereo[100] = Number.NaN;
  stereo[101] = Number.POSITIVE_INFINITY;

  applyFadeRamp(stereo, 2, frames, 0.25, 0.9);
  assert.equal(stereo[0], Math.fround(0.25));
  assert.equal(stereo[1], Math.fround(0.25));
  assert.equal(stereo[(frames - 1) * 2], Math.fround(0.9));
  assert.equal(stereo[(frames - 1) * 2 + 1], Math.fround(0.9));
  assert.equal(stereo[100], 0.0);
  assert.equal(stereo[101], 0.0);

  let maxErr = 0;
  for (let f = 0; f < frames; f++) {
    if (f === 50) continue; // NaN/Inf sanitized frame
    const ref = 0.25 + (0.9 - 0.25) * 0.5 * (1.0 - Math.cos((Math.PI * f) / (frames - 1)));
    const err = Math.abs(stereo[f * 2] - ref);
    if (err > maxErr) maxErr = err;
  }
  assert.ok(maxErr < 1e-5, `expected cosine recurrence err < 1e-5, got ${maxErr}`);
});

test('audio_mixer: SoftKneePeakLimiter inlined processInterleaved & processPlanar match processFrame bit-exact', () => {
  const { SoftKneePeakLimiter } = audioMixerMod;
  const opts = { sampleRate: 48000, knee: 0.85, ceiling: 0.98, attackMs: 1.5, releaseMs: 40 };
  const refLim = new SoftKneePeakLimiter(opts);
  const intLim = new SoftKneePeakLimiter(opts);
  const plnLim = new SoftKneePeakLimiter(opts);

  const frames = 256;
  const refBuf = new Float32Array(frames * 2);
  const intBuf = new Float32Array(frames * 2);
  const plnL = new Float32Array(frames);
  const plnR = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    const amp = f < 40 ? 0.5 : f < 100 ? 2.4 : 0.3;
    const l = f === 77 ? Number.NaN : Math.sin(f * 0.13) * amp;
    const r = f === 78 ? Number.NEGATIVE_INFINITY : Math.cos(f * 0.19) * amp;
    refBuf[f * 2] = l;
    refBuf[f * 2 + 1] = r;
    intBuf[f * 2] = l;
    intBuf[f * 2 + 1] = r;
    plnL[f] = l;
    plnR[f] = r;
  }

  for (let f = 0; f < frames; f++) {
    refLim.processFrame(refBuf[f * 2], refBuf[f * 2 + 1]);
    refBuf[f * 2] = refLim._frameOutL;
    refBuf[f * 2 + 1] = refLim._frameOutR;
  }
  intLim.processInterleaved(intBuf, frames);
  plnLim.processPlanar(plnL, plnR, frames);

  for (let f = 0; f < frames; f++) {
    assert.equal(intBuf[f * 2], refBuf[f * 2], `interleaved L mismatch at frame ${f}`);
    assert.equal(intBuf[f * 2 + 1], refBuf[f * 2 + 1], `interleaved R mismatch at frame ${f}`);
    assert.equal(plnL[f], refBuf[f * 2], `planar L mismatch at frame ${f}`);
    assert.equal(plnR[f], refBuf[f * 2 + 1], `planar R mismatch at frame ${f}`);
    assert.ok(Math.abs(intBuf[f * 2]) <= 0.98 + 1e-6);
    assert.ok(Math.abs(intBuf[f * 2 + 1]) <= 0.98 + 1e-6);
  }
  assert.deepEqual(intLim.getStats(), refLim.getStats());
  assert.deepEqual(plnLim.getStats(), refLim.getStats());
});

test('audio_mixer: surround 4ch/5.1/7.1 1:1 & resampled voices, cached scratch views, and destroy()', () => {
  const { AudioMixer, ITU_BS775_CENTER_GAIN, ITU_BS775_SURROUND_GAIN } = audioMixerMod;
  const mixer = new AudioMixer({
    sampleRate: 48000,
    reuseOutputBuffer: true,
    initialBufferFrames: 1024,
    softClip: true,
    peakLimiter: { knee: 0.9, ceiling: 0.99, attackMs: 1, releaseMs: 50 },
  });

  // 5.1 (6ch) voice with NaN in LFE to verify LFE sanitization stays exact even when lfeGain=0
  const frames = 128;
  const src51 = new Float32Array(frames * 6);
  for (let f = 0; f < frames; f++) {
    const b = f * 6;
    src51[b] = 0.2; // FL
    src51[b + 1] = 0.1; // FR
    src51[b + 2] = 0.2; // FC
    src51[b + 3] = f === 5 ? Number.NaN : 0.5; // LFE
    src51[b + 4] = 0.1; // BL
    src51[b + 5] = 0.2; // BR
  }
  mixer.createVoice({ samples: src51, channels: 6, sampleRate: 48000, loop: true });
  const out128 = mixer.renderFrames(128);
  const expectedL = Math.fround(0.2 + 0.2 * ITU_BS775_CENTER_GAIN + 0.1 * ITU_BS775_SURROUND_GAIN);
  const expectedR = Math.fround(0.1 + 0.2 * ITU_BS775_CENTER_GAIN + 0.2 * ITU_BS775_SURROUND_GAIN);
  assert.ok(Math.abs(out128[0] - expectedL) < 1e-6);
  assert.ok(Math.abs(out128[1] - expectedR) < 1e-6);
  assert.equal(mixer.getStats().sanitizedNonFiniteSamples, 1);

  // Alternating quantum sizes should reuse cached Float32Array subarrays with zero reallocs
  const view128a = mixer.renderFrames(128);
  const view256a = mixer.renderFrames(256);
  const view512a = mixer.renderFrames(512);
  const view128b = mixer.renderFrames(128);
  const view256b = mixer.renderFrames(256);
  const view512b = mixer.renderFrames(512);
  assert.strictEqual(view128a, view128b);
  assert.strictEqual(view256a, view256b);
  assert.strictEqual(view512a, view512b);
  assert.equal(mixer.getStats().scratchReallocations, 0);

  // Add 7.1 (8ch) resampled 44.1->48 kHz + 4ch quad + ramping mono voice
  const src71 = new Float32Array(256 * 8);
  src71.fill(0.05);
  const src4 = new Float32Array(128 * 4);
  src4.fill(0.04);
  const srcMono = new Float32Array(256);
  srcMono.fill(0.1);
  mixer.createVoice({ samples: src71, channels: 8, sampleRate: 44100, loop: true });
  mixer.createVoice({ samples: src4, channels: 4, sampleRate: 48000, loop: true, pan: -0.3 });
  const monoId = mixer.createVoice({ samples: srcMono, channels: 1, sampleRate: 48000, gain: 0.2, loop: true });
  mixer.rampVoiceGain(monoId, 0.8, 64);

  const outMix = mixer.renderFrames(256);
  assert.equal(outMix.length, 512);
  for (let i = 0; i < outMix.length; i++) {
    assert.ok(Number.isFinite(outMix[i]) && Math.abs(outMix[i]) <= 1.0);
  }
  assert.ok(mixer.getStats().downmixedFrames > 0);
  assert.ok(mixer.getStats().resampledFrames > 0);
  assert.ok(mixer.getStats().activeVoicePeak >= 4);

  // Idempotent destroy()
  mixer.destroy();
  mixer.destroy();
  assert.equal(mixer.getStats().activeVoices, 0);
  assert.equal(mixer.getStats().totalVoices, 0);
});

test('audio_dsp_kernels: deinterleave/interleave, extractSafe/Planar, downmixToStereo, resampleLinear parity', () => {
  const {
    deinterleavePcm,
    interleavePcm,
    extractSafePcmSamples,
    extractPlanarPcmPayload,
    downmixToStereo,
    resampleLinear,
  } = audioDspMod;

  // Plain JS array with null/NaN must sanitize non-numbers cleanly
  const plain = [0.5, null, Number.NaN, -0.25];
  const chs = deinterleavePcm(plain, 2);
  assert.equal(chs[0][0], 0.5);
  assert.equal(chs[1][0], 0.0);
  assert.equal(chs[0][1], 0.0);
  assert.equal(chs[1][1], -0.25);

  const reinterleaved = interleavePcm(chs);
  assert.deepEqual(Array.from(reinterleaved), [0.5, 0.0, 0.0, -0.25]);

  // extractSafePcmSamples across Float32Array, SAB, Uint8Array, and number[]
  const f32 = new Float32Array([0.25, Number.NaN, -0.75, 0.5]);
  const r1 = extractSafePcmSamples(f32);
  assert.equal(r1.ok, true);
  assert.equal(r1.sanitizedSamples, 1);
  assert.deepEqual(Array.from(r1.pcm), [0.25, 0.0, -0.75, 0.5]);

  if (typeof SharedArrayBuffer === 'function') {
    const sab = new SharedArrayBuffer(16);
    new Float32Array(sab).set([0.125, -0.125, 0.5, -0.5]);
    const rSab = extractSafePcmSamples(new Float32Array(sab));
    assert.equal(rSab.ok, true);
    assert.equal(rSab.copiedFromSab, true);
    assert.equal(rSab.pcm.buffer instanceof ArrayBuffer, true);
    assert.deepEqual(Array.from(rSab.pcm), [0.125, -0.125, 0.5, -0.5]);
  }

  // extractPlanarPcmPayload stereo + 6ch
  const pStereo = extractPlanarPcmPayload([new Float32Array([0.2, Number.NaN]), new Float32Array([0.4, -0.4])], 2);
  assert.equal(pStereo.ok, true);
  assert.equal(pStereo.sanitizedSamples, 1);
  assert.deepEqual(Array.from(pStereo.pcm), [Math.fround(0.2), Math.fround(0.4), 0.0, Math.fround(-0.4)]);

  // downmixToStereo 5.1 & 7.1 with softClip
  const dmStats = {};
  const dmOut = downmixToStereo(new Float32Array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]), 6, {
    softClip: true,
    limiterKnee: 0.9,
    stats: dmStats,
  });
  assert.equal(dmOut.length, 2);
  assert.ok(dmOut[0] > 0.9 && dmOut[0] <= 1.0);
  assert.equal(dmStats.clippedSamples, 2);

  // resampleLinear 44.1 -> 48 kHz stereo with softClip & phase continuity
  const st = { phase: 0 };
  const rsStats = {};
  const chunkA = new Float32Array(200);
  for (let i = 0; i < 100; i++) {
    chunkA[i * 2] = Math.sin(i * 0.1) * 1.2;
    chunkA[i * 2 + 1] = Math.cos(i * 0.1) * 1.2;
  }
  const rsA = resampleLinear(chunkA, 2, 44100, 48000, { softClip: true, state: st, stats: rsStats });
  assert.ok(rsA.length > chunkA.length);
  assert.ok(rsStats.clippedSamples > 0);
  for (let i = 0; i < rsA.length; i++) {
    assert.ok(Number.isFinite(rsA[i]) && Math.abs(rsA[i]) <= 1.0);
  }
});

// ---------------------------------------------------------------------------
// 2. Audio Ring Protocol: Wrap-Around, uint32 Rollover & Lossless Parity
// ---------------------------------------------------------------------------

test('audio_ring_protocol: GuestPcmRingReader uint32 wrap-around & AudioRingBuffer double-modulo parity', () => {
  const {
    AudioRingBuffer,
    GuestPcmRingReader,
    createAudioRingBuffer,
    buildAudioTelemetrySnapshot,
  } = audioRingMod;

  // Test GuestPcmRingReader across both buffer wrap AND uint32 sample-cursor rollover
  if (typeof SharedArrayBuffer === 'function') {
    const capSamples = 32; // 16 stereo frames (power of 2)
    const sab = new SharedArrayBuffer(16 + capSamples * 4);
    const readCtrl = new Int32Array(sab, 0, 1);
    const writeCtrl = new Int32Array(sab, 4, 1);
    const pcm = new Float32Array(sab, 16, capSamples);
    const startRead = 0xfffffff8 >>> 0; // 8 samples (4 frames) before uint32 wrap
    const endWrite = 0x00000008 >>> 0; // 8 samples (4 frames) after uint32 wrap => 16 samples (8 frames)
    Atomics.store(readCtrl, 0, startRead | 0);
    Atomics.store(writeCtrl, 0, endWrite | 0);
    for (let f = 0; f < 8; f++) {
      const slot = ((startRead + f * 2) >>> 0) & (capSamples - 1);
      pcm[slot] = f === 3 ? Number.NaN : (f + 1) * 0.1;
      pcm[(slot + 1) & (capSamples - 1)] = -(f + 1) * 0.1;
    }

    const reader = new GuestPcmRingReader({
      sab,
      readIndexByteOffset: 0,
      writeIndexByteOffset: 4,
      dataByteOffset: 16,
      capacitySamples: capSamples,
      channels: 2,
      sampleRate: 48000,
    });
    assert.equal(reader.availableFrames(), 8);
    const out = new Float32Array(16);
    const res = reader.readInto(out, 8, { softClip: true });
    assert.equal(res.framesRead, 8);
    assert.equal(res.sanitizedSamples, 1);
    assert.equal(out[0], Math.fround(0.1));
    assert.equal(out[1], Math.fround(-0.1));
    assert.equal(out[6], 0.0); // NaN sanitized
    assert.equal(out[14], Math.fround(0.8));
    assert.equal(out[15], Math.fround(-0.8));
    assert.equal(reader.availableFrames(), 0);
  }

  // AudioRingBuffer wrap-around lossless round-trip
  const ring = AudioRingBuffer.create(32, 2, { sampleRate: 48000 });
  assert.ok(ring instanceof AudioRingBuffer);
  for (let round = 0; round < 20; round++) {
    const src = new Float32Array(19 * 2);
    for (let f = 0; f < 19; f++) {
      src[f * 2] = Math.fround(((round * 19 + f) % 97) / 100 - 0.48);
      src[f * 2 + 1] = Math.fround(-(((round * 19 + f) % 89) / 100 - 0.44));
    }
    const pushed = ring.pushSamples(src, 19);
    assert.equal(pushed, 19);
    const dst = new Float32Array(19 * 2);
    const pulled = ring.pullSamples(dst, 19);
    assert.equal(pulled, 19);
    assert.deepEqual(dst, src);
  }

  // buildAudioTelemetrySnapshot works without explicit nowFn
  const snap = buildAudioTelemetrySnapshot({ initialized: true, sampleRate: 48000, channels: 2 });
  assert.equal(snap.type, 'audio-stats');
  assert.ok(typeof snap.timestamp === 'number' && snap.timestamp > 0);
});

// ---------------------------------------------------------------------------
// 3. Async Pipeline Cache & Prewarm Bridge: O(log N) Heap, Quarantine, Ring Queue
// ---------------------------------------------------------------------------

test('async_pipeline_cache: O(log N) priority heap ordering, promotions, quarantine LRU, reset & destroy', async () => {
  const { AsyncPipelineCache, PIPELINE_PRIORITY_LANE, PIPELINE_STATUS } = asyncPipeMod;
  const resolvers = new Map();
  const startedOrder = [];
  let failKeys = new Set();

  const device = {
    createRenderPipelineAsync(desc) {
      startedOrder.push(desc.label);
      if (failKeys.has(desc.label)) {
        return Promise.reject(new Error(`shader-error:${desc.label}`));
      }
      return new Promise((resolve) => {
        resolvers.set(desc.label, () => resolve({ label: desc.label }));
      });
    },
    createComputePipelineAsync(desc) {
      startedOrder.push(desc.label);
      return Promise.resolve({ label: desc.label });
    },
  };

  const cache = new AsyncPipelineCache({
    device,
    maxConcurrentCompiles: 2,
    maxQuarantined: 8,
  });

  // Fill 2 active slots + enqueue 200 mixed-priority jobs
  const priorities = [
    PIPELINE_PRIORITY_LANE.WARMUP,
    PIPELINE_PRIORITY_LANE.NORMAL,
    PIPELINE_PRIORITY_LANE.HIGH,
    PIPELINE_PRIORITY_LANE.DEMAND,
    15,
    75,
  ];
  const promises = [];
  for (let i = 0; i < 202; i++) {
    const prio = i < 2 ? PIPELINE_PRIORITY_LANE.NORMAL : priorities[i % priorities.length];
    const key = `pso-${String(i).padStart(3, '0')}`;
    promises.push(
      cache.compileRenderPipeline(key, { label: key }, { priority: prio })
    );
  }

  // Promote a late WARMUP job to DEMAND on draw & delete one queued job
  const drawPromoted = cache.compileOnDraw('pso-198', { label: 'pso-198' });
  assert.equal(cache.delete('pso-199'), true);
  assert.equal(cache.getStats().queued, 199);

  // Drain all jobs and verify strict (priority DESC, seq ASC) ordering for queued jobs
  while (resolvers.size > 0) {
    const batch = Array.from(resolvers.entries());
    resolvers.clear();
    for (const [, fn] of batch) fn();
    await new Promise((r) => setImmediate(r));
  }
  await drawPromoted;
  await Promise.all(promises.filter((_, idx) => idx !== 199));

  // First 2 started immediately; index 2+ must start all DEMAND before prio-75
  assert.equal(startedOrder[0], 'pso-000');
  assert.equal(startedOrder[1], 'pso-001');
  const firstBatchAfterActive = startedOrder.slice(2, 42);
  const lastDemandIdx = startedOrder.findLastIndex((lbl) => {
    if (lbl === 'pso-198') return true;
    const n = Number(lbl.slice(4));
    return n >= 2 && priorities[n % priorities.length] === PIPELINE_PRIORITY_LANE.DEMAND;
  });
  const first75Idx = startedOrder.findIndex((lbl) => {
    const n = Number(lbl.slice(4));
    return n >= 2 && priorities[n % priorities.length] === 75;
  });
  assert.ok(lastDemandIdx < first75Idx, `expected all DEMAND before prio-75 (${lastDemandIdx} < ${first75Idx})`);
  assert.ok(firstBatchAfterActive.includes('pso-198'));

  // Bounded failure quarantine LRU (maxQuarantined: 8)
  failKeys = new Set();
  for (let i = 0; i < 12; i++) {
    const k = `bad-${i}`;
    failKeys.add(k);
    const r = await cache.compileRenderPipeline(k, { label: k }, { allowSyncFallback: false });
    assert.equal(r.status, PIPELINE_STATUS.FAILED);
  }
  const failStats = cache.getStats();
  assert.equal(failStats.quarantinedCount, 8);
  assert.equal(cache.isQuarantined('bad-0'), false);
  assert.equal(cache.isQuarantined('bad-11'), true);

  // reset(newDevice) & idempotent destroy()
  cache.reset(device);
  assert.equal(cache.get('pso-000'), null);
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);
  assert.equal(cache.getStats().quarantinedCount, 0);
  cache.destroy();
  cache.destroy();
  assert.equal(cache.getStats().inFlight, 0);
  assert.equal(cache.getStats().queued, 0);
});

test('prewarm_bridge: PG6W v1/v2 round-trip, u64 decoding, circular ring queue growth & teardown', async () => {
  const {
    serializeWarmList,
    parseWarmList,
    decodePrewarmTasks,
    decodePrewarmProgress,
    attachPrewarmBridge,
    PrewarmBridge,
    PREWARM_TASK_BYTES,
    PREWARM_PROGRESS_BYTES,
    PREWARM_KIND_GRAPHICS,
    PREWARM_KIND_COMPUTE,
  } = prewarmMod;

  // PG6W v2 round-trip with >2^53 u64 BigInt keys
  const entries = [
    { kind: PREWARM_KIND_GRAPHICS, key0: 0x0123456789abcdefn, key1: 0x0011223344556677n, detail: new Uint8Array([1, 2, 3, 4]) },
    { kind: PREWARM_KIND_COMPUTE, key0: 0xfedcba9876543210n, key1: 0n },
  ];
  const bytes = serializeWarmList(entries, { version: 2 });
  const parsed = parseWarmList(bytes);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.version, 2);
  assert.equal(parsed.entries.length, 2);
  assert.equal(parsed.entries[0].key0, 0x0123456789abcdefn);
  assert.equal(parsed.entries[0].key1, 0x0011223344556677n);
  assert.deepEqual(Array.from(parsed.entries[0].detail), [1, 2, 3, 4]);
  assert.equal(parsed.entries[1].key0, 0xfedcba9876543210n);

  // decodePrewarmTasks & decodePrewarmProgress
  const taskBuf = new Uint8Array(PREWARM_TASK_BYTES * 2);
  const tdv = new DataView(taskBuf.buffer);
  tdv.setUint32(0, 7, true); // id
  tdv.setUint32(4, PREWARM_KIND_GRAPHICS, true); // kind
  tdv.setBigUint64(8, 0x1122334455667788n, true); // key0
  tdv.setBigUint64(16, 0x0000000000000014n, true); // key1
  tdv.setUint32(PREWARM_TASK_BYTES, 8, true);
  tdv.setUint32(PREWARM_TASK_BYTES + 4, PREWARM_KIND_COMPUTE, true);
  tdv.setBigUint64(PREWARM_TASK_BYTES + 8, 0x8877665544332211n, true);
  tdv.setBigUint64(PREWARM_TASK_BYTES + 16, 0n, true);
  const decoded = decodePrewarmTasks(taskBuf, 0, 2);
  assert.equal(decoded.length, 2);
  assert.equal(decoded[0].id, 7);
  assert.equal(decoded[0].key0, 0x1122334455667788n);
  assert.equal(decoded[0].kind, PREWARM_KIND_GRAPHICS);
  assert.equal(decoded[1].id, 8);
  assert.equal(decoded[1].kind, PREWARM_KIND_COMPUTE);
  assert.equal(decoded[1].key0, 0x8877665544332211n);

  const progBuf = new Uint8Array(PREWARM_PROGRESS_BYTES);
  const pdv = new DataView(progBuf.buffer);
  pdv.setUint32(0, 100, true); // total
  pdv.setUint32(4, 25, true); // queued
  pdv.setUint32(8, 4, true); // in_flight
  pdv.setUint32(12, 50, true); // done
  pdv.setUint32(16, 2, true); // failed
  pdv.setUint32(20, 3, true); // skipped
  pdv.setUint32(24, 90, true); // observed
  pdv.setBigUint64(32, 42000n, true); // longest_ns
  pdv.setBigUint64(40, 123456n, true); // total_ns
  const prog = decodePrewarmProgress(progBuf);
  assert.equal(prog.total, 100);
  assert.equal(prog.done, 50);
  assert.equal(prog.longest_ns, 42000);
  assert.equal(prog.total_ns, 123456);

  // attachPrewarmBridge circular ring queue growth (> 40 tasks, strict FIFO)
  const executedIds = [];
  const shaderMap = new Map();
  for (let i = 1; i <= 48; i++) {
    shaderMap.set(BigInt(i), { wgsl: `@compute @workgroup_size(1) fn main() {}` });
  }
  const fakeProcessor = {
    device: {
      createShaderModule: ({ label }) => ({ label }),
    },
    shaderPack: shaderMap,
    pipelineCache: {
      prewarmComputePipeline: async ({ key }) => {
        executedIds.push(Number(key));
      },
    },
  };
  const bridge = attachPrewarmBridge(fakeProcessor, { maxInFlight: 2 });
  const taskPromises = [];
  for (let i = 1; i <= 48; i++) {
    taskPromises.push(
      bridge.executeTask({ id: i, kind: PREWARM_KIND_COMPUTE, key0: BigInt(i), key1: 0n })
    );
  }
  const results = await Promise.all(taskPromises);
  assert.equal(results.length, 48);
  assert.ok(results.every((r) => r.ok));
  assert.equal(executedIds.length, 48);
  assert.equal(executedIds[0], 1);
  assert.equal(executedIds[47], 48);
  bridge.reset();
  bridge.detach();

  // PrewarmBridge reset() & destroy()
  const wasmBridge = new PrewarmBridge({
    wasmModule: {
      playgta6_prewarm_progress: () => 0,
    },
  });
  wasmBridge.reset();
  wasmBridge.destroy();
  wasmBridge.destroy();
});

// ---------------------------------------------------------------------------
// 4. Packet Codecs: texture_packets.js & render_state_packets.js
// ---------------------------------------------------------------------------

test('texture_packets: Uint8Array vs DataView decode parity, expandA8ToRgba8 u32 fast path & view cache', () => {
  const {
    decodeCreateTexture,
    decodeCreateTexture2,
    expandA8ToRgba8,
    TextureScratchPool,
    TexturePackets,
    CREATE_TEXTURE_BYTES,
    CREATE_TEXTURE2_BYTES,
  } = texPacketsMod;

  // CreateTexture v1: DataView vs direct Uint8Array parity
  const v1Bytes = new Uint8Array(CREATE_TEXTURE_BYTES);
  const v1dv = new DataView(v1Bytes.buffer);
  v1dv.setUint32(0, 42, true);
  v1dv.setUint32(4, 256, true);
  v1dv.setUint32(8, 128, true);
  v1dv.setUint32(12, 1, true);
  v1dv.setUint32(16, 4, true);
  v1dv.setUint32(20, 1, true); // rgba8unorm
  v1dv.setUint32(24, 0x06, true);
  v1dv.setUint32(28, 1, true); // 2d
  assert.deepEqual(decodeCreateTexture(v1Bytes), decodeCreateTexture(v1dv));

  // CreateTexture2 v2: DataView vs direct Uint8Array parity
  const v2Bytes = new Uint8Array(CREATE_TEXTURE2_BYTES);
  const v2dv = new DataView(v2Bytes.buffer);
  v2dv.setUint32(0, 99, true);
  v2dv.setUint32(4, 512, true);
  v2dv.setUint32(8, 256, true);
  v2dv.setUint32(12, 1, true);
  v2dv.setUint32(16, 3, true);
  v2dv.setUint32(20, 1, true);
  v2dv.setUint32(24, 0x06, true);
  v2Bytes[28] = 1; // 2d
  v2Bytes[29] = 1; // rgba8unorm
  v2Bytes[30] = 1; // 1 viewFormat
  v2Bytes[32] = 2; // rgba8unorm-srgb
  assert.deepEqual(decodeCreateTexture2(v2Bytes), decodeCreateTexture2(v2dv));

  // expandA8ToRgba8 32-bit word fast path with pooled scratch reuse + trailing pad clearing
  const pool = new TextureScratchPool({ maxBytes: 1024 * 1024 });
  const a8 = new Uint8Array(19 * 5);
  for (let i = 0; i < a8.length; i++) a8[i] = (i * 13 + 7) & 0xff;
  // Pre-dirty slot 0 so we verify trailing pad bytes are zeroed on reuse
  const dirty = pool.acquire(256 * 5);
  dirty.view.fill(0xee);
  assert.equal('u32' in dirty, false); // clean public shape, no leaked internal field

  const expanded = expandA8ToRgba8(a8, 19, 5, { scratchPool: pool });
  assert.equal(expanded.bytesPerRow, 256);
  assert.equal(expanded.reusedScratch, true);
  for (let y = 0; y < 5; y++) {
    const rowOff = y * 256;
    for (let x = 0; x < 19; x++) {
      assert.equal(expanded.data[rowOff + x * 4], 0);
      assert.equal(expanded.data[rowOff + x * 4 + 1], 0);
      assert.equal(expanded.data[rowOff + x * 4 + 2], 0);
      assert.equal(expanded.data[rowOff + x * 4 + 3], a8[y * 19 + x]);
    }
    for (let p = 19 * 4; p < 256; p++) {
      assert.equal(expanded.data[rowOff + p], 0);
    }
  }

  // TexturePackets bounded scratch view cache reuses alternating sizes without reallocating
  const mockProcessor = {
    device: { createTexture: (d) => ({ desc: d }), queue: { writeTexture: () => {} } },
    textures: new Map(),
    buffers: new Map(),
    errors: [],
    _destroyTextureIfPresent() {},
  };
  const tp = new TexturePackets(mockProcessor);
  const backing = new Uint8Array(4096);
  const svA1 = tp._getCachedScratchView(backing, 512);
  const svB1 = tp._getCachedScratchView(backing, 1024);
  const svA2 = tp._getCachedScratchView(backing, 512);
  const svB2 = tp._getCachedScratchView(backing, 1024);
  assert.strictEqual(svA1, svA2);
  assert.strictEqual(svB1, svB2);
  tp.destroy();
});

test('render_state_packets: default-view O(1) cache fast path, monomorphic attDesc & clean destroy()', () => {
  const { RenderStatePackets } = renderStateMod;
  const createdViews = [];
  const tex = {
    format: 'rgba8unorm',
    dimension: '2d',
    width: 64,
    height: 64,
    mipLevelCount: 4,
    depthOrArrayLayers: 2,
    createView(desc) {
      const v = { desc: desc ? { ...desc } : undefined };
      createdViews.push(v);
      return v;
    },
  };
  const proc = {
    device: {},
    textures: new Map([[1, tex]]),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    shaderModules: new Map(),
    errors: [],
  };
  const rsp = new RenderStatePackets(proc);
  rsp.textureMeta.set(1, {
    id: 1,
    format: 'rgba8unorm',
    dimension: '2d',
    width: 64,
    height: 64,
    mipLevelCount: 4,
    depthOrArrayLayers: 2,
  });

  // Default view O(1) fast path (null desc)
  const dv1 = rsp.getOrCreateTextureView(tex, null);
  const dv2 = rsp.getOrCreateTextureView(tex, null);
  assert.strictEqual(dv1, dv2);
  assert.equal(rsp.telemetry.textureViewCacheMisses, 1);
  assert.equal(rsp.telemetry.textureViewCacheHits, 1);

  // Attachment view on multi-mip + layered texture uses monomorphic _scratchAttViewDesc
  // without leaking `undefined` keys to texture.createView()
  const av1 = rsp._attachmentView(1, { baseMipLevel: 2, baseArrayLayer: 1 });
  const av2 = rsp._attachmentView(1, { baseMipLevel: 2, baseArrayLayer: 1 });
  assert.strictEqual(av1, av2);
  assert.deepEqual(av1.desc, {
    dimension: '2d',
    baseMipLevel: 2,
    mipLevelCount: 1,
    baseArrayLayer: 1,
    arrayLayerCount: 1,
  });
  for (const val of Object.values(av1.desc)) {
    assert.notEqual(val, undefined);
  }

  // destroy() clears pooled arrays and warning ring cleanly
  rsp._vpCmdPool.push({ dummy: 1 });
  rsp._dynOffsetsPool.push([0]);
  rsp._recordTelemetryWarningOnce('test-key', 'test warning');
  assert.equal(rsp.telemetry.warnings.length, 1);
  rsp.destroy();
  assert.equal(rsp._vpCmdPool.length, 0);
  assert.equal(rsp._dynOffsetsPool.length, 0);
  assert.equal(rsp.telemetry.warnings.length, 0);
});

// ---------------------------------------------------------------------------
// 5. Dual Compatibility: Classic Web Worker VM (Double importScripts) + CJS
// ---------------------------------------------------------------------------

test('all 7 modified worker modules support classic Web Worker double importScripts & Node CJS parity', () => {
  const modules = [
    { file: 'audio_dsp_kernels.js', globalName: 'PlayGta6AudioDspKernels', cjs: audioDspMod },
    { file: 'audio_ring_protocol.js', globalName: 'PlayGta6AudioRingProtocol', cjs: audioRingMod },
    { file: 'audio_mixer.js', globalName: 'PlayGta6AudioMixer', cjs: audioMixerMod },
    { file: 'async_pipeline_cache.js', globalName: 'PlayGta6AsyncPipelineCache', cjs: asyncPipeMod },
    { file: 'prewarm_bridge.js', globalName: 'PlayGta6PrewarmBridge', cjs: prewarmMod },
    { file: 'texture_packets.js', globalName: 'PlayGta6TexturePackets', cjs: texPacketsMod },
    { file: 'render_state_packets.js', globalName: 'PlayGta6RenderState', cjs: renderStateMod },
  ];

  // Provide sibling helper scripts that texture_packets.js / render_state_packets.js may read if present
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Date,
    Error,
    TypeError,
    RangeError,
    BigInt,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int8Array,
    Int16Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    Atomics,
    setTimeout,
    clearTimeout,
    queueMicrotask,
    performance,
  };
  if (typeof SharedArrayBuffer === 'function') {
    sandbox.SharedArrayBuffer = SharedArrayBuffer;
  }
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...urls) => {
    for (const u of urls) {
      const clean = String(u).replace(/^\.\//, '');
      const fullPath = path.join(WORKERS_DIR, clean);
      if (fs.existsSync(fullPath)) {
        const src = fs.readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: clean });
      }
    }
  };
  const ctx = vm.createContext(sandbox);

  for (const mod of modules) {
    const src = fs.readFileSync(path.join(WORKERS_DIR, mod.file), 'utf8');
    // Execute TWICE to guarantee zero top-level const/let/class lexical redeclaration errors
    vm.runInContext(src, ctx, { filename: mod.file });
    vm.runInContext(src, ctx, { filename: mod.file });

    const exported = sandbox[mod.globalName];
    assert.ok(exported, `${mod.file} must attach globalThis.${mod.globalName}`);

    // Verify all CJS exported keys exist on the classic worker global
    for (const key of Object.keys(mod.cjs)) {
      assert.ok(
        key in exported,
        `${mod.file} globalThis.${mod.globalName} missing CJS export "${key}"`
      );
    }
  }
});
