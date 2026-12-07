import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

import { AudioEngine } from '../web/audio/audio_engine.js';
import { createWorkerTelemetryRouter } from '../web/bootstrap/worker_telemetry_router.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const dspMod = require('../web/workers/audio_dsp_kernels.js');
const ringMod = require('../web/workers/audio_ring_protocol.js');
const workerMod = require('../web/workers/audio_worker.js');
const workletMod = require('../web/workers/audio_worklet_processor.js');

const {
  DEFAULT_SOFT_CLIP_KNEE,
  softClipSample,
  sanitizeAndSoftLimitBuffer,
  resampleLinear,
} = dspMod;
const {
  AudioRingBuffer,
  GuestPcmRingReader,
  HDR_WRITE_CURSOR,
  HDR_READ_CURSOR,
  RING_HEADER_INT32_COUNT,
} = ringMod;
const { AudioMixerWorker } = workerMod;
const {
  PlayGta6AudioWorkletProcessor,
  DEFAULT_SOFT_LIMIT_KNEE,
  softLimitSample,
} = workletMod;

function makePlanarOutput(channels = 2, frames = 128) {
  const out = [];
  for (let c = 0; c < channels; c++) {
    out.push(new Float32Array(frames));
  }
  return [out];
}

function createSimulatedGuestPcmRing({ capacitySamples = 131072, sampleRate = 48000 } = {}) {
  const sab = new SharedArrayBuffer(64 + capacitySamples * 4);
  const readCtrl = new Int32Array(sab, 0, 1);
  const writeCtrl = new Int32Array(sab, 4, 1);
  const data = new Float32Array(sab, 64, capacitySamples);
  const mask = capacitySamples - 1;

  function pushFrames(samples) {
    const write = Atomics.load(writeCtrl, 0) >>> 0;
    for (let i = 0; i < samples.length; i++) {
      data[(write + i) & mask] = samples[i];
    }
    Atomics.store(writeCtrl, 0, ((write + samples.length) >>> 0) | 0);
    return samples.length >>> 1;
  }

  return {
    sab,
    readCtrl,
    writeCtrl,
    pushFrames,
    descriptor: {
      sab,
      dataByteOffset: 64,
      readIndexByteOffset: 0,
      writeIndexByteOffset: 4,
      capacitySamples,
      channels: 2,
      sampleRate,
    },
  };
}

function createRealWorkletHost({ initialState = 'running', actualSampleRate = 48000 } = {}) {
  const state = { contexts: [], nodes: [], processors: [] };

  class MockAudioContext {
    constructor(opts = {}) {
      this.sampleRate = actualSampleRate || opts.sampleRate || 48000;
      this.state = initialState;
      this.currentTime = 1.0;
      this.destination = { kind: 'destination' };
      this._listeners = new Map();
      this.audioWorklet = { addModule: async () => {} };
      state.contexts.push(this);
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    }
    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    }
    createGain() {
      return {
        gain: {
          value: 1.0,
          cancelScheduledValues() {},
          setValueAtTime(v) { this.value = v; },
          linearRampToValueAtTime(v) { this.value = v; },
        },
        connect() {},
        disconnect() {},
      };
    }
    async suspend() { this.state = 'suspended'; }
    async resume() { this.state = 'running'; }
    async close() { this.state = 'closed'; }
  }

  class MockAudioWorkletNode {
    constructor(context, name, nodeOpts = {}) {
      this.context = context;
      this.name = name;
      this.options = nodeOpts;
      const proc = new PlayGta6AudioWorkletProcessor(nodeOpts);
      this._processor = proc;
      this.port = {
        onmessage: null,
        postMessage: (msg) => {
          if (proc.port && typeof proc.port.onmessage === 'function') {
            proc.port.onmessage({ data: msg });
          }
        },
        close() {},
      };
      state.nodes.push(this);
      state.processors.push(proc);
    }
    connect() {}
    disconnect() {}
  }

  return { MockAudioContext, MockAudioWorkletNode, state };
}

test('AudioEngine defaults prebufferOnStart: true (80ms cushion) with zero startup underruns on bursty 10ms feed, and honors prebufferOnStart: false opt-out', async () => {
  const host = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine = new AudioEngine({
    AudioContextCtor: host.MockAudioContext,
    AudioWorkletNodeCtor: host.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  assert.equal((await engine.start()).ok, true);

  const proc = host.state.processors[0];
  const nodeOpts = host.state.nodes[0].options.processorOptions;
  assert.equal(nodeOpts.prebufferOnStart, true);
  assert.equal(nodeOpts.prebufferFrames, 3840);
  assert.equal(proc.inRebuffer, true);

  const ring = new AudioRingBuffer(engine.sab);
  const out = makePlanarOutput(2, 128);

  // Feed 7 x 480-frame (10ms) bursts with interspersed worklet quanta: must hold silence with 0 underruns
  // instead of draining immediately on burst 1 and immediately starving!
  const burst = new Float32Array(480 * 2);
  burst.fill(0.5);
  for (let b = 0; b < 7; b++) {
    assert.equal(ring.pushSamples(burst), 480);
    for (let q = 0; q < 4; q++) {
      assert.equal(proc.process([], out), true);
      assert.ok(out[0][0].every((v) => v === 0.0));
    }
  }
  assert.equal(proc.inRebuffer, true);
  assert.equal(proc.underruns, 0);
  assert.equal(ring.availableFrames(), 3360);

  // 8th burst reaches 3840 frames (80ms cushion) -> exits prebuffer cleanly with 0 underruns!
  assert.equal(ring.pushSamples(burst), 480);
  assert.equal(proc.process([], out), true);
  assert.equal(proc.inRebuffer, false);
  assert.equal(proc.underruns, 0);
  assert.equal(proc.rebufferCount, 1);

  // Explicit opt-out prebufferOnStart: false drains immediately on first >= 128-frame burst.
  const host2 = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine2 = new AudioEngine({
    AudioContextCtor: host2.MockAudioContext,
    AudioWorkletNodeCtor: host2.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
    prebufferOnStart: false,
  });
  assert.equal((await engine2.start()).ok, true);
  const proc2 = host2.state.processors[0];
  assert.equal(host2.state.nodes[0].options.processorOptions.prebufferOnStart, false);
  assert.equal(proc2.inRebuffer, false);
  const ring2 = new AudioRingBuffer(engine2.sab);
  ring2.pushSamples(burst);
  assert.equal(proc2.process([], out), true);
  assert.equal(out[0][0][0], 0.5);

  await engine2.destroy();
  await engine.destroy();
});

test('SPSC HDR_READ_CURSOR CAS prevents producer/consumer cursor races and never rolls read cursor backwards', () => {
  // 1. AudioRingBuffer.discardFrames(maxFrames, expectedReadCursor) aborts cleanly if consumer moved cursor.
  const ring = AudioRingBuffer.create(512, 2);
  const ctrl = new Int32Array(ring.sab, 0, RING_HEADER_INT32_COUNT);
  const block = new Float32Array(512 * 2).fill(0.25);
  assert.equal(ring.pushSamples(block), 512);
  assert.equal(Atomics.load(ctrl, HDR_READ_CURSOR), 0);

  // Simulated worklet wakeup advances HDR_READ_CURSOR from 0 -> 128 before producer stall-evict CAS runs.
  Atomics.store(ctrl, HDR_READ_CURSOR, 128);
  assert.equal(
    ring.discardFrames(256, 0),
    0,
    'stall-evict discardFrames with stale expectedReadCursor must abort without mutating HDR_READ_CURSOR'
  );
  assert.equal(Atomics.load(ctrl, HDR_READ_CURSOR), 128);

  // Matching expectedReadCursor advances atomically via CAS.
  assert.equal(ring.discardFrames(128, 128), 128);
  assert.equal(Atomics.load(ctrl, HDR_READ_CURSOR), 256);

  // 2. PlayGta6AudioWorkletProcessor.process() forward-only CAS never rolls HDR_READ_CURSOR backwards
  //    if another writer advanced HDR_READ_CURSOR ahead mid-process() (including double-modulo wrap).
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'audio_worklet_processor.js'), 'utf8');
  let RegisteredProcessor = null;
  let injectedAdvance = 0;
  let casCalls = 0;

  class MockBase {
    constructor() {
      this.port = { onmessage: null, postMessage() {} };
    }
  }
  const sandbox = {
    AudioWorkletProcessor: MockBase,
    registerProcessor(_name, ctor) { RegisteredProcessor = ctor; },
    Atomics: {
      load: Atomics.load,
      store: Atomics.store,
      add: Atomics.add,
      compareExchange(ta, idx, expected, replacement) {
        casCalls += 1;
        if (injectedAdvance > 0 && idx === HDR_READ_CURSOR) {
          const cap = Atomics.load(ta, 2);
          const mod = cap * 2;
          const adv = injectedAdvance;
          injectedAdvance = 0;
          Atomics.store(ta, idx, (expected + adv) % mod);
        }
        return Atomics.compareExchange(ta, idx, expected, replacement);
      },
    },
    Array, Float32Array, Int32Array, Uint8Array, ArrayBuffer, SharedArrayBuffer,
    Object, Number, Math, Boolean, String, Error, TypeError, RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'audio_worklet_processor.js' });

  const raceRing = AudioRingBuffer.create(512, 2);
  const raceCtrl = new Int32Array(raceRing.sab, 0, RING_HEADER_INT32_COUNT);
  const proc = new RegisteredProcessor({ processorOptions: { sab: raceRing.sab } });
  const out = makePlanarOutput(2, 128);

  // Case A: Concurrent writer advances cursor 200 frames ahead (> 128 quantum) mid-process -> must NOT roll back to 128!
  assert.equal(raceRing.pushSamples(new Float32Array(512 * 2).fill(0.4)), 512);
  injectedAdvance = 200;
  assert.equal(proc.process([], out), true);
  assert.equal(Atomics.load(raceCtrl, HDR_READ_CURSOR), 200, 'worklet CAS must never roll HDR_READ_CURSOR backwards');
  assert.ok(casCalls >= 1);

  // Case B: Concurrent writer advances cursor only 64 frames (< 128 quantum) mid-process -> worklet advances forward to 200 + 128 = 328!
  injectedAdvance = 64;
  assert.equal(proc.process([], out), true);
  assert.equal(Atomics.load(raceCtrl, HDR_READ_CURSOR), 328);

  // Case C: Wrap-around across modulus (2 * 512 = 1024): cursor at 960, write at 448 (512 used),
  // concurrent writer advances 200 frames to (960 + 200) % 1024 = 136 -> worklet must keep 136, not roll back to 64!
  Atomics.store(raceCtrl, HDR_READ_CURSOR, 960);
  Atomics.store(raceCtrl, HDR_WRITE_CURSOR, 448);
  injectedAdvance = 200;
  assert.equal(proc.process([], out), true);
  assert.equal(Atomics.load(raceCtrl, HDR_READ_CURSOR), 136);
});

test('100% lossless full-scale [-1.0, 1.0] bit-exact passthrough across GuestPcmRingReader -> AudioMixerWorker -> AudioRingBuffer -> AudioWorkletProcessor', async () => {
  assert.equal(DEFAULT_SOFT_CLIP_KNEE, 1.0);
  assert.equal(DEFAULT_SOFT_LIMIT_KNEE, 1.0);

  // Unit checks on softClipSample, softLimitSample, sanitizeAndSoftLimitBuffer.
  const fullScaleSamples = [
    -1.0, -0.999999, -0.98, -0.95, -0.91, -0.9, -0.5, -0.0,
    0.0, 0.5, 0.9, 0.91, 0.95, 0.98, 0.999999, 1.0,
  ];
  for (const s of fullScaleSamples) {
    assert.ok(Object.is(softClipSample(s), s), `softClipSample(${s}) must be bit-exact`);
    assert.ok(Object.is(softLimitSample(s), s), `softLimitSample(${s}) must be bit-exact`);
  }
  assert.equal(softClipSample(2.5), 1.0);
  assert.equal(softClipSample(-3.2), -1.0);
  assert.equal(softLimitSample(2.5), 1.0);
  assert.equal(softLimitSample(-3.2), -1.0);
  assert.equal(softClipSample(Number.NaN), 0.0);
  assert.equal(softLimitSample(Number.POSITIVE_INFINITY), 0.0);
  assert.equal(softLimitSample(Number.NEGATIVE_INFINITY), 0.0);

  const limBuf = new Float32Array([-1.0, -0.96, 0.95, 0.99, 1.0, 1.5, -2.0, Number.NaN, Number.POSITIVE_INFINITY]);
  const limRes = sanitizeAndSoftLimitBuffer(limBuf, limBuf.length);
  assert.equal(limRes.softClippedSamples, 2);
  assert.equal(limRes.nonFiniteSanitized, 2);
  assert.equal(limBuf[0], -1.0);
  assert.equal(limBuf[1], Math.fround(-0.96));
  assert.equal(limBuf[2], Math.fround(0.95));
  assert.equal(limBuf[3], Math.fround(0.99));
  assert.equal(limBuf[4], 1.0);
  assert.equal(limBuf[5], 1.0);
  assert.equal(limBuf[6], -1.0);
  assert.equal(limBuf[7], 0.0);
  assert.equal(limBuf[8], 0.0);

  // Full end-to-end chain with default AudioEngine (softLimit: true, softLimitKnee: 1.0)
  // + AudioMixerWorker + GuestPcmRingReader (default softClip: false).
  const host = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine = new AudioEngine({
    AudioContextCtor: host.MockAudioContext,
    AudioWorkletNodeCtor: host.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
    prebufferOnStart: false,
  });
  await engine.start();
  const proc = host.state.processors[0];

  const worker = new AudioMixerWorker(() => {}, { autoDrain: false, declickFrames: 0 });
  worker.handleMessage({ type: 'init', sampleRate: 48000, channels: 2, ringSab: engine.sab });

  const guest = createSimulatedGuestPcmRing({ capacitySamples: 8192, sampleRate: 48000 });
  worker.attachGuestPcmRing(guest.descriptor);

  // Build 128 frames spanning full-scale [-1.0, 1.0], including (0.90, 1.0], plus NaN/Inf and >1.0 overflow.
  const input = new Float32Array(128 * 2);
  for (let f = 0; f < 128; f++) {
    const t = -1.0 + (2.0 * f) / 127;
    input[f * 2] = Math.fround(t);
    input[f * 2 + 1] = Math.fround(-t);
  }
  input[10 * 2] = Number.NaN;
  input[10 * 2 + 1] = Number.POSITIVE_INFINITY;
  input[11 * 2] = Number.NEGATIVE_INFINITY;
  input[11 * 2 + 1] = 2.5;
  input[12 * 2] = -3.7;
  input[12 * 2 + 1] = Math.fround(0.975);

  guest.pushFrames(input);
  const drainRes = worker.drainGuestPcmRing(128);
  assert.equal(drainRes.framesDrained, 128);
  assert.equal(drainRes.sanitizedNonFiniteSamples, 3);
  assert.equal(drainRes.softClippedSamples, 0);

  const out = makePlanarOutput(2, 128);
  assert.equal(proc.process([], out), true);
  assert.equal(out[0][0][10], 0.0);
  assert.equal(out[0][1][10], 0.0);
  assert.equal(out[0][0][11], 0.0);
  assert.equal(out[0][1][11], 1.0);
  assert.equal(out[0][0][12], -1.0);
  assert.equal(out[0][1][12], Math.fround(0.975));

  // Every valid [-1.0, 1.0] sample (including +/-0.91..+/-1.0) must be 100% bit-exact!
  for (let f = 0; f < 128; f++) {
    if (f === 10 || f === 11 || f === 12) continue;
    assert.equal(out[0][0][f], input[f * 2], `L frame ${f} (${input[f * 2]}) distorted to ${out[0][0][f]}`);
    assert.equal(out[0][1][f], input[f * 2 + 1], `R frame ${f} (${input[f * 2 + 1]}) distorted to ${out[0][1][f]}`);
  }
  assert.equal(proc.softClippedSamples, 0);

  worker.destroy();
  await engine.destroy();
});

test('4-tap Catmull-Rom chunk-boundary resampler eliminates flat-hold discontinuity across arbitrary chunk sizes with zero steady-state allocations', () => {
  // 1. Stream a 1 kHz stereo sine wave at 44.1 kHz -> 48 kHz across varying chunk sizes (including 1-frame chunks!).
  const srcRate = 44100;
  const dstRate = 48000;
  const freqHz = 1000;
  const amp = 0.85;
  const chunkSizes = [100, 137, 1, 1, 441, 256, 333, 512, 79, 441];
  const totalSrcFrames = chunkSizes.reduce((a, b) => a + b, 0);

  const fullSrc = new Float32Array(totalSrcFrames * 2);
  for (let f = 0; f < totalSrcFrames; f++) {
    const w = (2 * Math.PI * freqHz * f) / srcRate;
    fullSrc[f * 2] = Math.sin(w) * amp;
    fullSrc[f * 2 + 1] = Math.cos(w) * amp;
  }

  const state = {
    phase: 0.0,
    prevCount: 0,
    prevChannels: 0,
    prevFrames: new Float32Array(4),
  };
  const stitchedL = [];
  const stitchedR = [];
  const boundaryIndices = [];
  let srcOffset = 0;
  for (const len of chunkSizes) {
    const chunk = fullSrc.subarray(srcOffset * 2, (srcOffset + len) * 2);
    srcOffset += len;
    const rs = resampleLinear(chunk, 2, srcRate, dstRate, { state });
    const nFrames = rs.length >>> 1;
    if (stitchedL.length > 0 && nFrames > 0) {
      boundaryIndices.push(stitchedL.length);
    }
    for (let f = 0; f < nFrames; f++) {
      stitchedL.push(rs[f * 2]);
      stitchedR.push(rs[f * 2 + 1]);
    }
  }

  // Verify accuracy against exact analytical 48 kHz sine/cosine across EVERY sample including all chunk boundaries!
  let sumSq = 0;
  let maxErr = 0;
  const maxStepExpected = (2 * Math.PI * freqHz / dstRate) * amp + 0.005;
  for (let f = 0; f < stitchedL.length; f++) {
    const w = (2 * Math.PI * freqHz * f) / dstRate;
    const expL = Math.sin(w) * amp;
    const expR = Math.cos(w) * amp;
    const errL = Math.abs(stitchedL[f] - expL);
    const errR = Math.abs(stitchedR[f] - expR);
    sumSq += errL * errL + errR * errR;
    if (errL > maxErr) maxErr = errL;
    if (errR > maxErr) maxErr = errR;
    if (f > 0) {
      assert.ok(
        Math.abs(stitchedL[f] - stitchedL[f - 1]) <= maxStepExpected,
        `Chunk-boundary discontinuity L at f=${f}: ${stitchedL[f - 1]} -> ${stitchedL[f]}`
      );
      assert.ok(
        Math.abs(stitchedR[f] - stitchedR[f - 1]) <= maxStepExpected,
        `Chunk-boundary discontinuity R at f=${f}: ${stitchedR[f - 1]} -> ${stitchedR[f]}`
      );
    }
  }
  const rmsErr = Math.sqrt(sumSq / (stitchedL.length * 2));
  assert.ok(rmsErr < 0.0008, `4-tap Catmull-Rom RMS error too high: ${rmsErr}`);
  assert.ok(maxErr < 0.004, `4-tap Catmull-Rom max boundary error too high: ${maxErr}`);
  assert.ok(boundaryIndices.length >= 6);

  // 2. Also verify 48 kHz -> 96 kHz upsampling (2x) in direct output mode produces exact outputFrames with 0 allocations!
  const worker = new AudioMixerWorker(null, { outputState: 'active', autoDrain: false, declickFrames: 0 });
  worker.handleMessage({ init: true, sampleRate: 96000, channels: 2, capacityFrames: 4096, outputState: 'active' });
  const guest48 = createSimulatedGuestPcmRing({ capacitySamples: 16384, sampleRate: 48000 });
  worker.attachGuestPcmRing({ ...guest48.descriptor, quantumFrames: 512 });

  const src48 = new Float32Array(512 * 2);
  for (let f = 0; f < 512; f++) {
    src48[f * 2] = Math.sin((2 * Math.PI * 440 * f) / 48000) * 0.7;
    src48[f * 2 + 1] = -src48[f * 2];
  }
  const directOut = new Float32Array(256 * 2);
  const allocsAfterAttach = worker.getScratchStats().allocations;
  for (let q = 0; q < 20; q++) {
    guest48.pushFrames(src48);
    const r = worker.drainGuestPcmRing(directOut, { maxFrames: 256, reuse: true });
    assert.equal(r.zeroAlloc, true);
    assert.equal(r.outputFrames, 256);
    assert.equal(r.underrun, false);
  }
  assert.equal(worker.getScratchStats().allocations, allocsAfterAttach);
  worker.destroy();
});

test('worker_telemetry_router prioritizes guestFramesDrained when outputState === active so framesDrained never reports 0 during live playback', () => {
  const hudUpdates = [];
  const state = {
    destroyed: false,
    perfTelemetry: {},
    audioRingTelemetry: { audioRingAttached: false, audioRingLastReason: null, audioRingAttachAttempts: 0 },
    audioTelemetry: { hasReceivedStats: false, outputState: 'unknown', framesDrained: 0, underruns: 0, overruns: 0 },
    loaderTelemetry: { indirectDispatch: 'unknown' },
    session: null,
  };
  const router = createWorkerTelemetryRouter({
    windowObj: null,
    hud: null,
    perfMonitor: null,
    bootTracer: null,
    splashOverlay: null,
    gpuBootPanel: null,
    now: () => 1000,
    bootStartedAtMs: 0,
    isHudHidden: () => false,
    resolveHudTargets: () => [{ updateAudioStats: (p) => hudUpdates.push(p) }],
    resolveSanitizedPreferredShaderPackUrl: () => null,
    state,
    actions: { sampleJsHeapMemory: () => null, safeUpdateGpuBootPanel: () => {} },
  });

  // 1. Active mode with framesDrained: 0 (no discards!) and guestFramesDrained: 240000 -> reports 240000!
  router.handleAudioStatsMessage({
    type: 'audio-stats',
    stats: {
      outputState: 'active',
      framesDrained: 0,
      guestFramesDrained: 240000,
      underruns: 0,
      overruns: 0,
    },
  });
  assert.equal(state.audioTelemetry.outputState, 'running');
  assert.equal(state.audioTelemetry.framesDrained, 240000);
  assert.equal(hudUpdates[hudUpdates.length - 1].framesDrained, 240000);

  // 2. Active mode without guest ring (guestFramesDrained: 0, framesDrained: 512) falls back to 512.
  router.handleAudioStatsMessage({
    type: 'audio-stats',
    stats: { outputState: 'active', framesDrained: 512, guestFramesDrained: 0 },
  });
  assert.equal(state.audioTelemetry.framesDrained, 512);

  // 3. Suspended / headless-drain modes continue reading framesDrained directly.
  router.handleAudioStatsMessage({
    type: 'audio-stats',
    stats: { outputState: 'suspended', framesDrained: 960, guestFramesDrained: 4800 },
  });
  assert.equal(state.audioTelemetry.outputState, 'suspended');
  assert.equal(state.audioTelemetry.framesDrained, 960);

  router.handleAudioStatsMessage({
    type: 'audio-stats',
    stats: { outputState: 'headless-drain', framesDrained: 1440, guestFramesDrained: 9600 },
  });
  assert.equal(state.audioTelemetry.framesDrained, 1440);
});
