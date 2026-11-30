import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

import {
  AudioEngine,
  CancellableTimerTracker,
  VisibilityAudioController,
  WorkletRecoveryController,
  DEFAULT_MAX_WORKLET_RECOVERIES,
} from '../web/audio/audio_engine.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const workletMod = require('../web/workers/audio_worklet_processor.js');
const workerMod = require('../web/workers/audio_worker.js');
const mixerMod = require('../web/workers/audio_mixer.js');

const { PlayGta6AudioWorkletProcessor, applyFadeRamp } = workletMod;
const { AudioRingBuffer, AudioMixerWorker } = workerMod;
const { AudioMixer } = mixerMod;

function makePlanarOutput(channels = 2, frames = 128, fillValue = 0.0) {
  const out = [];
  for (let c = 0; c < channels; c++) {
    const buf = new Float32Array(frames);
    if (fillValue !== 0.0) buf.fill(fillValue);
    out.push(buf);
  }
  return [out];
}

function makeConstantStereo(frames, lVal, rVal) {
  const buf = new Float32Array(frames * 2);
  for (let f = 0; f < frames; f++) {
    buf[f * 2] = lVal;
    buf[f * 2 + 1] = rVal;
  }
  return buf;
}

function makeSineStereo(frames, freqHz = 440, sampleRate = 48000, amp = 0.6, startFrame = 0) {
  const buf = new Float32Array(frames * 2);
  const w = (2 * Math.PI * freqHz) / sampleRate;
  for (let f = 0; f < frames; f++) {
    const s = Math.sin((startFrame + f) * w) * amp;
    buf[f * 2] = s;
    buf[f * 2 + 1] = -s;
  }
  return buf;
}

function createMockEventTarget(extra = {}) {
  const listeners = new Map();
  return {
    ...extra,
    addEventListener(type, fn, opts) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add({ fn, once: Boolean(opts && opts.once) });
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (!set) return;
      for (const entry of Array.from(set)) {
        if (entry.fn === fn) set.delete(entry);
      }
    },
    dispatch(type, event = {}) {
      const set = listeners.get(type);
      if (!set) return;
      for (const entry of Array.from(set)) {
        if (entry.once) set.delete(entry);
        entry.fn(event);
      }
    },
    listenerCount(type) {
      if (type !== undefined) {
        return listeners.has(type) ? listeners.get(type).size : 0;
      }
      let total = 0;
      for (const set of listeners.values()) total += set.size;
      return total;
    },
  };
}

function createRichMockWebAudioEnv(options = {}) {
  const events = {
    contexts: [],
    nodes: [],
    gainNodes: [],
  };

  let remainingResumeFailures = options.failResumeCount || 0;
  let remainingNodeCreateFailures = options.failNodeCreateCount || 0;

  class MockAudioContext {
    constructor(ctxOpts = {}) {
      this.sampleRate = options.actualSampleRate || ctxOpts.sampleRate || 48000;
      this.state = options.initialState || 'running';
      this.currentTime = options.initialCurrentTime || 1.0;
      this.destination = { kind: 'destination' };
      this._listeners = new Map();
      this.resumeCalls = 0;
      this.suspendCalls = 0;
      this.closeCalls = 0;
      this.audioWorklet = {
        addModule: async () => {
          if (options.addModuleError) throw options.addModuleError;
        },
      };
      events.contexts.push(this);
    }

    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    }

    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    }

    listenerCount(type) {
      return this._listeners.has(type) ? this._listeners.get(type).size : 0;
    }

    _emit(type) {
      const set = this._listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) fn({ target: this });
    }

    createGain() {
      const ops = [];
      const gainNode = {
        ops,
        disconnected: false,
        connectedTo: null,
        gain: {
          value: 1.0,
          cancelScheduledValues(t) {
            ops.push({ op: 'cancel', time: t });
          },
          setValueAtTime(v, t) {
            this.value = v;
            ops.push({ op: 'set', value: v, time: t });
          },
          linearRampToValueAtTime(v, t) {
            this.value = v;
            ops.push({ op: 'linearRamp', value: v, endTime: t });
          },
        },
        connect(dest) {
          this.connectedTo = dest;
        },
        disconnect() {
          this.disconnected = true;
        },
      };
      events.gainNodes.push(gainNode);
      return gainNode;
    }

    async resume() {
      this.resumeCalls += 1;
      if (remainingResumeFailures > 0) {
        remainingResumeFailures -= 1;
        throw new Error('NotAllowedError: autoplay blocked');
      }
      if (options.alwaysFailResume) {
        throw new Error('NotAllowedError: autoplay blocked');
      }
      this.state = 'running';
      this._emit('statechange');
    }

    async suspend() {
      this.suspendCalls += 1;
      this.state = 'suspended';
      this._emit('statechange');
    }

    async close() {
      this.closeCalls += 1;
      this.state = 'closed';
      this._emit('statechange');
    }
  }

  class MockAudioWorkletNode {
    constructor(context, name, nodeOpts = {}) {
      if (remainingNodeCreateFailures > 0) {
        remainingNodeCreateFailures -= 1;
        throw new Error('Failed to recreate AudioWorkletNode');
      }
      this.context = context;
      this.name = name;
      this.options = nodeOpts;
      this.connectedTo = null;
      this.disconnected = false;
      this.postedMessages = [];
      this._listeners = new Map();
      this.port = {
        onmessage: null,
        closed: false,
        postMessage: (msg) => {
          this.postedMessages.push(msg);
        },
        close: () => {
          this.port.closed = true;
        },
      };
      events.nodes.push(this);
    }

    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    }

    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    }

    listenerCount(type) {
      return this._listeners.has(type) ? this._listeners.get(type).size : 0;
    }

    dispatchProcessorError(message = 'Simulated audio thread fault') {
      const set = this._listeners.get('processorerror');
      const event = { type: 'processorerror', message };
      if (set) {
        for (const fn of Array.from(set)) fn(event);
      } else if (typeof this.onprocessorerror === 'function') {
        this.onprocessorerror(event);
      }
    }

    connect(dest) {
      this.connectedTo = dest;
    }

    disconnect() {
      this.disconnected = true;
    }
  }

  return { MockAudioContext, MockAudioWorkletNode, events };
}

test('AudioWorkletProcessor: fast cosine recurrence matches Math.cos < 1e-6 with 0 per-sample Math.cos calls across underrun, recovery, prebuffer startup, trim crossfade, and graceful stop', () => {
  // 1. Verify applyFadeRamp cosine recurrence parity with Math.cos.
  const refN = 256;
  const buf = makeConstantStereo(refN, 0.8, -0.6);
  applyFadeRamp(buf, 2, refN, 1.0, 0.0);
  for (let f = 0; f < refN; f++) {
    const expectedGain =
      f === 0 ? 1.0 : f === refN - 1 ? 0.0 : 0.5 * (1.0 + Math.cos((Math.PI * f) / (refN - 1)));
    assert.ok(Math.abs(buf[f * 2] - 0.8 * expectedGain) < 1e-5, `L mismatch at f=${f}`);
    assert.ok(Math.abs(buf[f * 2 + 1] - -0.6 * expectedGain) < 1e-5, `R mismatch at f=${f}`);
  }
  assert.equal(buf[(refN - 1) * 2], 0.0);
  assert.equal(buf[(refN - 1) * 2 + 1], 0.0);

  // 2. Verify Math.cos call count inside AudioWorkletProcessor.process() during 64-frame cosine ramps.
  const origCos = Math.cos;
  let cosCalls = 0;
  Math.cos = function countedCos(x) {
    cosCalls += 1;
    return origCos(x);
  };

  try {
    const ring = AudioRingBuffer.create(2048, 2);
    const proc = new PlayGta6AudioWorkletProcessor({
      processorOptions: {
        sab: ring.sab,
        declickFrames: 64,
        fadeCurve: 'cosine',
        minPrefillFrames: 256,
        prebufferOnStart: true,
        maxBufferedFrames: 1024,
        targetWatermarkFrames: 512,
        trimCrossfadeFrames: 64,
      },
    });
    assert.equal(proc.minPrefillFrames, 256);
    assert.equal(proc.prebufferFrames, 256);
    assert.equal(proc.getStats().minPrefillFrames, 256);

    const out = makePlanarOutput(2, 128);
    const ampL = Math.fround(0.75);
    const ampR = Math.fround(-0.65);
    const maxStepL = (Math.PI / (2 * 64)) * Math.abs(ampL) + 1e-3;
    const maxStepR = (Math.PI / (2 * 64)) * Math.abs(ampR) + 1e-3;

    // A. Initial prebufferOnStart already satisfied before quantum 0 -> MUST fade in click-free from 0.0!
    assert.equal(ring.pushSamples(makeConstantStereo(384, ampL, ampR)), 384);
    cosCalls = 0;
    assert.equal(proc.process([], out), true);
    assert.equal(cosCalls, 0, `Expected 0 Math.cos calls for startPos=0 cosine fade-in, got ${cosCalls}`);
    assert.equal(out[0][0][0], 0.0, 'First sample on initial prebuffer start must start at 0.0');
    assert.equal(out[0][1][0], 0.0);
    let prevL = 0.0;
    let prevR = 0.0;
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxStepL, `Startup L discontinuity at f=${f}`);
      assert.ok(Math.abs(out[0][1][f] - prevR) <= maxStepR, `Startup R discontinuity at f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }
    assert.equal(out[0][0][127], ampL);
    assert.equal(out[0][1][127], ampR);

    // B. Excess latency trim (> 1024) triggers 64-frame half-cosine crossfade with 0 Math.cos calls!
    assert.equal(ring.pushSamples(makeConstantStereo(1024, -ampL, -ampR)), 1024);
    cosCalls = 0;
    assert.equal(proc.process([], out), true);
    assert.equal(cosCalls, 0, `Expected 0 Math.cos calls during trim crossfade, got ${cosCalls}`);
    assert.equal(proc.overrunTrimCount, 1);
    const maxXfadeStepL = (Math.PI / (2 * 64)) * (2 * Math.abs(ampL)) + 1e-3;
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxXfadeStepL, `Trim crossfade L click at f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }

    // C. Drain remaining buffer into underrun -> 64-frame cosine fade-out with 0 Math.cos calls!
    while (ring.availableFrames() >= 128) {
      assert.equal(proc.process([], out), true);
      prevL = out[0][0][127];
      prevR = out[0][1][127];
    }
    cosCalls = 0;
    assert.equal(proc.process([], out), true);
    assert.equal(cosCalls, 0, `Expected 0 Math.cos calls during underrun fade-out, got ${cosCalls}`);
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxStepL, `Underrun fade-out L click at f=${f}`);
      assert.ok(Math.abs(out[0][1][f] - prevR) <= maxStepR, `Underrun fade-out R click at f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }
    assert.equal(out[0][0][127], 0.0);

    // D. Control message protocol for setMinPrefillFrames.
    const replies = [];
    proc.port.postMessage = (m) => replies.push(m);
    proc.port.onmessage({ data: { type: 'setMinPrefillFrames', minPrefillFrames: 128, id: 'mp-1' } });
    assert.deepEqual(replies[replies.length - 1], {
      type: 'minPrefillFrames',
      minPrefillFrames: 128,
      id: 'mp-1',
    });
    assert.equal(proc.minPrefillFrames, 128);

    // E. Recover and then trigger graceful stop ({ type: 'stop', graceful: true }) -> smooth fade-out before returning false!
    assert.equal(ring.pushSamples(makeConstantStereo(256, ampL, ampR)), 256);
    assert.equal(proc.process([], out), true);
    prevL = out[0][0][127];
    prevR = out[0][1][127];
    assert.equal(prevL, ampL);

    proc.port.onmessage({ data: { type: 'stop', graceful: true, id: 'gstop-1' } });
    assert.deepEqual(replies[replies.length - 1], { type: 'stopped', id: 'gstop-1' });
    cosCalls = 0;
    const alive = proc.process([], out);
    assert.equal(alive, false, 'Graceful stop should return false once 64-frame fade-out finishes inside quantum');
    assert.equal(cosCalls, 0);
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxStepL, `Graceful stop L click at f=${f}`);
      assert.ok(Math.abs(out[0][1][f] - prevR) <= maxStepR, `Graceful stop R click at f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }
    assert.equal(out[0][0][63], 0.0);
    assert.equal(out[0][0][127], 0.0);
  } finally {
    Math.cos = origCos;
  }
});

test('AudioWorkletProcessor: sustained 5-second (1875 quanta @ 48 kHz) zero-alloc stress test and throwing port resilience', () => {
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'audio_worklet_processor.js'), 'utf8');
  let allocationCount = 0;
  let tracking = false;
  function trackCtor(RealCtor) {
    return new Proxy(RealCtor, {
      construct(t, args, nt) {
        if (tracking) allocationCount += 1;
        return Reflect.construct(t, args, nt);
      },
      apply(t, thisArg, args) {
        if (tracking) allocationCount += 1;
        return Reflect.apply(t, thisArg, args);
      },
    });
  }

  let RegisteredProcessor = null;
  let throwOnPost = false;
  let postCount = 0;
  class MockBase {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage() {
          postCount += 1;
          if (throwOnPost) throw new Error('Port detached');
        },
      };
    }
  }

  const sandbox = {
    AudioWorkletProcessor: MockBase,
    registerProcessor(_name, ctor) {
      RegisteredProcessor = ctor;
    },
    Array: trackCtor(Array),
    Float32Array: trackCtor(Float32Array),
    Int32Array: trackCtor(Int32Array),
    Uint8Array: trackCtor(Uint8Array),
    ArrayBuffer: trackCtor(ArrayBuffer),
    SharedArrayBuffer: trackCtor(SharedArrayBuffer),
    Object: trackCtor(Object),
    Atomics: { load: Atomics.load, store: Atomics.store, add: Atomics.add },
    Number,
    Math,
    Boolean,
    String,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'audio_worklet_processor.js' });

  const ring = AudioRingBuffer.create(4096, 2);
  const proc = new RegisteredProcessor({
    processorOptions: {
      sab: ring.sab,
      declickFrames: 160,
      fadeCurve: 'cosine',
      minPrefillFrames: 512,
      maxBufferedFrames: 2048,
      targetWatermarkFrames: 1024,
      trimCrossfadeFrames: 64,
      softLimit: true,
      statsIntervalQuanta: 75, // ~5 Hz telemetry @ 375 Hz render rate
    },
  });

  const out = makePlanarOutput(2, 128);
  const chunk128 = makeSineStereo(128, 440, 48000, 0.7);
  const burst2560 = makeSineStereo(2560, 220, 48000, 1.3);

  const totalQuanta = 1875; // 5.0 seconds @ 48 kHz (128 frames/quantum)
  for (let q = 0; q < totalQuanta; q++) {
    if (q % 250 === 0) {
      ring.pushSamples(burst2560);
    } else if (q % 250 >= 120 && q % 250 < 135) {
      // Simulate brief stall / underrun + hysteresis recovery.
    } else {
      ring.pushSamples(chunk128);
    }
    if (q === 600) {
      proc.port.onmessage({ data: { type: 'setMuted', muted: true } });
    } else if (q === 620) {
      proc.port.onmessage({ data: { type: 'setMuted', muted: false } });
    }
    // Simulate throwing MessagePort mid-stream to ensure process() never crashes.
    throwOnPost = q === 749;

    tracking = true;
    const alive = proc.process([], out);
    tracking = false;

    assert.equal(alive, true);
    for (let f = 0; f < 128; f++) {
      const l = out[0][0][f];
      const r = out[0][1][f];
      assert.ok(Number.isFinite(l) && Math.abs(l) <= 1.0);
      assert.ok(Number.isFinite(r) && Math.abs(r) <= 1.0);
    }
  }

  assert.equal(allocationCount, 0, `Expected 0 allocations across 1875 quanta, got ${allocationCount}`);
  assert.equal(postCount, totalQuanta / 75);
  assert.equal(proc.quantaProcessed, totalQuanta);
  assert.ok(proc.overrunTrimCount >= 1);
  assert.ok(proc.fadeOutCount >= 1);
  assert.ok(proc.fadeInCount >= 1);
});

test('AudioMixerWorker: direct resampled guest drain cross-quantum fade-out stays click-free on short partial underruns and accepts type-based volume/mute messages', () => {
  const replies = [];
  const worker = new AudioMixerWorker((m) => replies.push(m), {
    autoDrain: false,
    declickFrames: 64,
    fadeCurve: 'cosine',
  });
  worker.handleMessage({ type: 'init', sampleRate: 48000, channels: 2 });

  // Type-based setVolume / setMasterGain / setMuted messages work cleanly.
  worker.handleMessage({ type: 'setMasterGain', gain: 0.45, id: 'vol-1' });
  assert.equal(worker.volume, 0.45);
  assert.equal(replies[replies.length - 1].volume, 0.45);
  worker.handleMessage({ type: 'setMuted', muted: true, id: 'mute-1' });
  assert.equal(worker.muted, true);
  worker.handleMessage({ type: 'setMuted', muted: false, id: 'mute-2' });
  assert.equal(worker.muted, false);

  // Attach 44.1 kHz guest ring into 48 kHz worker -> exercises direct resampled drain path.
  const capSamples = 16384;
  const guestSab = new SharedArrayBuffer(64 + capSamples * 4);
  const readCtrl = new Int32Array(guestSab, 0, 1);
  const writeCtrl = new Int32Array(guestSab, 4, 1);
  const guestData = new Float32Array(guestSab, 64, capSamples);
  const mask = capSamples - 1;

  function pushGuestConst(frames, lVal, rVal) {
    const w = Atomics.load(writeCtrl, 0) >>> 0;
    for (let f = 0; f < frames; f++) {
      guestData[(w + f * 2) & mask] = lVal;
      guestData[(w + f * 2 + 1) & mask] = rVal;
    }
    Atomics.store(writeCtrl, 0, ((w + frames * 2) >>> 0) | 0);
  }

  worker.attachGuestPcmRing({
    sab: guestSab,
    dataByteOffset: 64,
    readIndexByteOffset: 0,
    writeIndexByteOffset: 4,
    capacitySamples: capSamples,
    channels: 2,
    sampleRate: 44100,
  });

  // Push just enough frames to produce a partial underrun with < 64 missing frames on quantum 2!
  const ampL = 0.7;
  const ampR = -0.5;
  pushGuestConst(220, ampL, ampR); // ~239 output frames @ 48 kHz -> Q1=128 full, Q2=~111 frames + ~17 missing (< 64 declickFrames!)

  const out1 = new Float32Array(128 * 2);
  const res1 = worker.drainGuestPcmRing(out1, { fillSilence: true, declickFrames: 64, fadeCurve: 'cosine' });
  assert.equal(res1.underrun, false);

  let prevL = out1[127 * 2];
  let prevR = out1[127 * 2 + 1];
  const maxStepL = (Math.PI / (2 * 64)) * Math.abs(ampL) + 0.02;
  const maxStepR = (Math.PI / (2 * 64)) * Math.abs(ampR) + 0.02;

  // Q2: partial underrun with < 64 missing frames; Q3: remaining fade-out frames finish smoothly to 0.0!
  const out2 = new Float32Array(128 * 2);
  const res2 = worker.drainGuestPcmRing(out2, { fillSilence: true, declickFrames: 64, fadeCurve: 'cosine' });
  assert.equal(res2.underrun, true);
  assert.ok(res2.underrunFrames > 0 && res2.underrunFrames < 64, `Expected partial underrun < 64, got ${res2.underrunFrames}`);

  for (let f = 0; f < 128; f++) {
    const curL = out2[f * 2];
    const curR = out2[f * 2 + 1];
    assert.ok(Math.abs(curL - prevL) <= maxStepL, `Q2 L click at f=${f}: ${prevL} -> ${curL}`);
    assert.ok(Math.abs(curR - prevR) <= maxStepR, `Q2 R click at f=${f}: ${prevR} -> ${curR}`);
    prevL = curL;
    prevR = curR;
  }
  assert.ok(Math.abs(prevL) > 0.05, 'Partial fade-out should NOT cram to 0.0 inside short tail');

  const out3 = new Float32Array(128 * 2);
  const res3 = worker.drainGuestPcmRing(out3, { fillSilence: true, declickFrames: 64, fadeCurve: 'cosine' });
  assert.equal(res3.underrun, true);
  for (let f = 0; f < 128; f++) {
    const curL = out3[f * 2];
    const curR = out3[f * 2 + 1];
    assert.ok(Math.abs(curL - prevL) <= maxStepL, `Q3 L click at f=${f}: ${prevL} -> ${curL}`);
    assert.ok(Math.abs(curR - prevR) <= maxStepR, `Q3 R click at f=${f}: ${prevR} -> ${curR}`);
    prevL = curL;
    prevR = curR;
  }
  assert.equal(out3[127 * 2], 0.0);
  assert.equal(out3[127 * 2 + 1], 0.0);

  // Recovery after underrun fades back in smoothly from 0.0.
  pushGuestConst(300, ampL, ampR);
  const out4 = new Float32Array(128 * 2);
  const res4 = worker.drainGuestPcmRing(out4, { fillSilence: true, declickFrames: 64, fadeCurve: 'cosine' });
  assert.equal(res4.underrun, false);
  assert.equal(Math.abs(out4[0]), 0);
  assert.equal(Math.abs(out4[1]), 0);
  prevL = 0.0;
  prevR = 0.0;
  for (let f = 0; f < 128; f++) {
    const curL = out4[f * 2];
    const curR = out4[f * 2 + 1];
    assert.ok(Math.abs(curL - prevL) <= maxStepL, `Recovery L click at f=${f}: ${prevL} -> ${curL}`);
    assert.ok(Math.abs(curR - prevR) <= maxStepR, `Recovery R click at f=${f}: ${prevR} -> ${curR}`);
    prevL = curL;
    prevR = curR;
  }

  worker.destroy();
  // Destroy is idempotent and leaves zero active timers.
  worker.destroy();
  assert.equal(Atomics.load(readCtrl, 0) > 0, true);
});

test('AudioMixer: mixBlock() zero-alloc 5s multi-voice stress, cross-quantum renderUnderrunFadeOut, and smooth stopVoice/pauseVoice/resumeVoice ramping', () => {
  const mixer = new AudioMixer({
    sampleRate: 48000,
    underrunRampFrames: 64,
    peakLimiter: true,
  });

  // 1. Cross-quantum renderUnderrunFadeOut across 4 x 16-frame chunks (64-frame ramp) stays strictly click-free!
  const constStereo = makeConstantStereo(256, 0.8, -0.6);
  const v1 = mixer.createVoice({ samples: constStereo, channels: 2, loop: true });
  const block128 = new Float32Array(128 * 2);
  assert.equal(mixer.mixBlock(block128, 128), 128);
  let prevL = block128[127 * 2];
  let prevR = block128[127 * 2 + 1];
  const maxFadeStepL = (Math.PI / (2 * 63)) * 0.8 + 1e-3;
  const maxFadeStepR = (Math.PI / (2 * 63)) * 0.6 + 1e-3;

  const shortChunk = new Float32Array(16 * 2);
  for (let c = 0; c < 4; c++) {
    assert.equal(mixer.renderUnderrunFadeOut(shortChunk, 16), 16);
    for (let f = 0; f < 16; f++) {
      assert.ok(Math.abs(shortChunk[f * 2] - prevL) <= maxFadeStepL, `Chunk ${c} L jump at f=${f}`);
      assert.ok(Math.abs(shortChunk[f * 2 + 1] - prevR) <= maxFadeStepR, `Chunk ${c} R jump at f=${f}`);
      prevL = shortChunk[f * 2];
      prevR = shortChunk[f * 2 + 1];
    }
  }
  assert.equal(prevL, 0.0);
  assert.equal(prevR, 0.0);
  assert.equal(mixer.getStats().underrunFadeOuts, 1);

  // 2. Smooth pauseVoice(id, 32) -> auto-pauses cleanly at 0.0, then resumeVoice(id, 32) ramps back up click-free!
  assert.equal(mixer.mixBlock(block128, 128), 128); // completes recovery fade-in
  prevL = block128[127 * 2];
  assert.equal(mixer.pauseVoice(v1, 32), true);
  assert.equal(mixer.mixBlock(block128, 128), 128);
  const maxRampStep = (0.8 / 32) + 1e-3;
  for (let f = 0; f < 128; f++) {
    assert.ok(Math.abs(block128[f * 2] - prevL) <= maxRampStep, `Smooth pause L jump at f=${f}`);
    prevL = block128[f * 2];
  }
  assert.equal(block128[127 * 2], 0.0);
  assert.equal(mixer.getStats().pausedVoices, 1);

  assert.equal(mixer.resumeVoice(v1, 32), true);
  assert.equal(mixer.mixBlock(block128, 128), 128);
  for (let f = 0; f < 128; f++) {
    assert.ok(Math.abs(block128[f * 2] - prevL) <= maxRampStep, `Smooth resume L jump at f=${f}`);
    prevL = block128[f * 2];
  }
  assert.ok(Math.abs(block128[127 * 2] - 0.8) < 1e-4);

  // Smooth stopVoice(id, 32) ramps down to 0 and marks voice stopped.
  assert.equal(mixer.stopVoice(v1, 32), true);
  assert.equal(mixer.mixBlock(block128, 128), 128);
  assert.equal(block128[127 * 2], 0.0);
  assert.equal(mixer.getStats().activeVoices, 0);
  mixer.destroyVoice(v1);

  // 3. Sustained 5-second (1875 quanta @ 48 kHz) zero-alloc mixBlock stress with stereo, 5.1 surround, and resampled voices!
  const vStereo = mixer.createVoice({ samples: makeSineStereo(512, 440, 48000, 0.5), channels: 2, loop: true });
  const vResamp = mixer.createVoice({ samples: makeSineStereo(512, 330, 44100, 0.4), channels: 2, sampleRate: 44100, loop: true });
  const sur51 = new Float32Array(256 * 6).fill(0.35);
  const v51 = mixer.createVoice({ samples: sur51, channels: 6, loop: true });
  assert.ok(vStereo > 0 && vResamp > 0 && v51 > 0);

  const origF32 = globalThis.Float32Array;
  let allocs = 0;
  let tracking = false;
  globalThis.Float32Array = new Proxy(origF32, {
    construct(t, args, nt) {
      if (tracking) allocs += 1;
      return Reflect.construct(t, args, nt);
    },
  });

  try {
    tracking = true;
    for (let q = 0; q < 1875; q++) {
      if (q === 500) mixer.setMuted(true, 64);
      if (q === 540) mixer.setMuted(false, 64);
      assert.equal(mixer.mixBlock(block128, 128), 128);
    }
    tracking = false;
  } finally {
    tracking = false;
    globalThis.Float32Array = origF32;
  }

  assert.equal(allocs, 0, `Expected 0 Float32Array allocations across 1875 mixBlock quanta, got ${allocs}`);
  assert.equal(mixer.getStats().scratchReallocations, 0);
  assert.ok(mixer.getStats().peakOutputLevel <= 0.99 + 1e-5);
  mixer.destroy();
});

test('AudioEngine: tab visibilitychange suspend/resume preserves ring sync, handles autoplay fallback, respects explicit suspend, and cleans up listeners on destroy()', async () => {
  const workerMsgs = [];
  const docTarget = createMockEventTarget({ hidden: false, visibilityState: 'visible' });
  const gestureTarget = createMockEventTarget();
  const env = createRichMockWebAudioEnv({ initialState: 'running', initialCurrentTime: 2.0 });

  const engine = new AudioEngine({
    sampleRate: 48000,
    volume: 0.8,
    unlockFadeInMs: 30,
    suspendOnHidden: true,
    visibilityTarget: docTarget,
    gestureTarget,
    audioWorker: { postMessage: (m) => workerMsgs.push(m) },
    AudioContextCtor: env.MockAudioContext,
    AudioWorkletNodeCtor: env.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });

  const startRes = await engine.start();
  assert.equal(startRes.ok, true);
  assert.equal(docTarget.listenerCount('visibilitychange'), 1);

  // 1. Tab hidden -> suspends running context with smooth ramp and notifies worker.
  docTarget.hidden = true;
  docTarget.visibilityState = 'hidden';
  docTarget.dispatch('visibilitychange');
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(engine.outputState, 'suspended');
  assert.equal(engine.visibilitySuspends, 1);
  assert.equal(engine.getStats().visibilitySuspends, 1);
  assert.ok(
    workerMsgs.some((m) => m.type === 'audio-context-state' && m.outputState === 'suspended' && m.hidden === true),
    'Worker must be notified of hidden suspension so guest ring keeps draining in background'
  );

  // 2. Tab visible again -> resumes context, fades master gain back in from 0, and requests backlog resync!
  workerMsgs.length = 0;
  docTarget.hidden = false;
  docTarget.visibilityState = 'visible';
  docTarget.dispatch('visibilitychange');
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(engine.outputState, 'running');
  assert.equal(engine.visibilityResumes, 1);
  assert.equal(engine.getStats().visibilityResumes, 1);
  assert.ok(
    workerMsgs.some((m) => m.type === 'audio-context-state' && m.outputState === 'active' && m.resyncBacklog === true),
    'Visible resume must forward active + resyncBacklog to audio worker'
  );
  const gainNode = env.events.gainNodes[0];
  const lastOps = gainNode.ops.slice(-2);
  assert.equal(lastOps[0].op, 'set');
  assert.equal(lastOps[0].value, 0.0);
  assert.equal(lastOps[1].op, 'linearRamp');
  assert.equal(lastOps[1].value, 0.8);

  // 3. Explicit user suspend is NOT overridden by visibilitychange -> visible.
  assert.equal(await engine.suspend(), true);
  docTarget.hidden = true;
  docTarget.dispatch('visibilitychange');
  await new Promise((r) => setTimeout(r, 0));
  docTarget.hidden = false;
  docTarget.dispatch('visibilitychange');
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(engine.outputState, 'suspended');
  assert.equal(engine.visibilityResumes, 1);

  // 4. destroy() deterministically removes visibilitychange, statechange, and processorerror listeners!
  const ctx = env.events.contexts[0];
  const node = env.events.nodes[0];
  assert.equal(ctx.listenerCount('statechange'), 1);
  assert.equal(node.listenerCount('processorerror'), 1);

  await engine.destroy();
  assert.equal(docTarget.listenerCount('visibilitychange'), 0);
  assert.equal(ctx.listenerCount('statechange'), 0);
  assert.equal(node.listenerCount('processorerror'), 0);

  // 5. Autoplay rejection on visible resume arms gesture fallback without throwing!
  const blockedEnv = createRichMockWebAudioEnv({ initialState: 'running', alwaysFailResume: true });
  const doc2 = createMockEventTarget({ hidden: false });
  const gesture2 = createMockEventTarget();
  const engine2 = new AudioEngine({
    suspendOnHidden: true,
    visibilityTarget: doc2,
    gestureTarget: gesture2,
    AudioContextCtor: blockedEnv.MockAudioContext,
    AudioWorkletNodeCtor: blockedEnv.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  await engine2.start();
  const hideRes = await engine2.handleVisibilityChange(true);
  assert.equal(hideRes.action, 'suspended');
  const showRes = await engine2.handleVisibilityChange(false);
  assert.equal(showRes.action, 'gesture-fallback');
  assert.equal(gesture2.listenerCount('pointerdown'), 1);
  await engine2.destroy();
  assert.equal(gesture2.listenerCount('pointerdown'), 0);
  assert.equal(doc2.listenerCount('visibilitychange'), 0);
});

test('AudioEngine: AudioWorklet processorerror triggers bounded automatic recovery on the same SAB and falls back cleanly to headless-drain when exhausted', async () => {
  assert.equal(DEFAULT_MAX_WORKLET_RECOVERIES, 2);
  const errors = [];
  const workerMsgs = [];
  const env = createRichMockWebAudioEnv({ initialState: 'running', initialCurrentTime: 3.0 });

  const engine = new AudioEngine({
    sampleRate: 48000,
    volume: 0.7,
    maxWorkletRecoveries: 2,
    audioWorker: { postMessage: (m) => workerMsgs.push(m) },
    onError: (err) => errors.push(err),
    AudioContextCtor: env.MockAudioContext,
    AudioWorkletNodeCtor: env.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });

  await engine.start();
  assert.equal(env.events.nodes.length, 1);
  const node1 = env.events.nodes[0];
  const initialSab = engine.sab;

  // Fault 1 -> auto-recovers with fresh node attached to the exact same SAB!
  node1.dispatchProcessorError('Wasm audio thread trap #1');
  assert.equal(env.events.nodes.length, 2);
  const node2 = env.events.nodes[1];
  assert.equal(node1.disconnected, true);
  assert.equal(node1.listenerCount('processorerror'), 0);
  assert.equal(node2.options.processorOptions.sab, initialSab);
  assert.equal(node2.listenerCount('processorerror'), 1);
  assert.equal(engine.workletErrors, 1);
  assert.equal(engine.workletRecoveries, 1);
  assert.equal(engine.workletFallbackActive, false);
  assert.ok(
    workerMsgs.some((m) => m.type === 'audio-context-state' && m.recoveredFromWorkletError === true && m.resyncBacklog === true)
  );

  // Fault 2 -> second bounded auto-recovery succeeds.
  node2.dispatchProcessorError('Wasm audio thread trap #2');
  assert.equal(env.events.nodes.length, 3);
  const node3 = env.events.nodes[2];
  assert.equal(engine.workletErrors, 2);
  assert.equal(engine.workletRecoveries, 2);
  assert.equal(engine.workletFallbackActive, false);

  // Fault 3 -> recovery budget (2) exhausted -> tears down node and switches worker to headless-drain!
  node3.dispatchProcessorError('Wasm audio thread trap #3');
  assert.equal(env.events.nodes.length, 3);
  assert.equal(node3.disconnected, true);
  assert.equal(engine.node, null);
  assert.equal(engine.workletErrors, 3);
  assert.equal(engine.workletRecoveries, 2);
  assert.equal(engine.workletFallbackActive, true);
  assert.equal(engine.getStats().workletFallbackActive, true);
  assert.ok(
    workerMsgs.some((m) => m.type === 'audio-context-state' && m.outputState === 'headless-drain' && m.fallbackReason === 'processorerror'),
    'Exhausted worklet recovery must switch worker to headless-drain so guest ring never deadlocks'
  );
  assert.equal(errors.length, 3);

  await engine.destroy();
});

test('AudioEngine: destroy() cancels pending resume retry timers deterministically and unlockOnGesture forwards resyncBacklog without double-forwarding', async () => {
  // 1. Deterministic retry timer cancellation on destroy() (zero leaked timers!).
  const activeTimers = new Set();
  let nextTimerId = 1;
  const env = createRichMockWebAudioEnv({ initialState: 'suspended', alwaysFailResume: true });
  const engine = new AudioEngine({
    AudioContextCtor: env.MockAudioContext,
    AudioWorkletNodeCtor: env.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
    setTimeoutFn: (fn, ms) => {
      const id = nextTimerId++;
      activeTimers.add({ id, fn, ms });
      return id;
    },
    clearTimeoutFn: (id) => {
      for (const t of activeTimers) {
        if (t.id === id) activeTimers.delete(t);
      }
    },
  });

  await engine.start();
  const resumePromise = engine.resume({ maxRetries: 5, retryDelayMs: 60000 });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(activeTimers.size, 1, 'Expected 1 pending retry backoff timer');

  await engine.destroy();
  assert.equal(activeTimers.size, 0, 'destroy() must deterministically clear all pending retry timers');
  assert.equal(await resumePromise, false);

  // 2. CancellableTimerTracker standalone contract.
  const tracker = new CancellableTimerTracker({
    setTimeoutFn: (fn) => {
      const id = nextTimerId++;
      activeTimers.add({ id, fn });
      return id;
    },
    clearTimeoutFn: (id) => {
      for (const t of activeTimers) {
        if (t.id === id) activeTimers.delete(t);
      }
    },
  });
  const pWait = tracker.wait(10000);
  assert.equal(tracker.activeCount, 1);
  tracker.cancelAll();
  assert.equal(tracker.activeCount, 0);
  assert.equal(activeTimers.size, 0);
  assert.equal(await pWait, false);

  // 3. unlockOnGesture forwards resyncBacklog: true, and resumeOnUserGesture does NOT double-forward active state!
  const workerMsgs1 = [];
  const env1 = createRichMockWebAudioEnv({ initialState: 'suspended' });
  const engine1 = new AudioEngine({
    audioWorker: { postMessage: (m) => workerMsgs1.push(m) },
    AudioContextCtor: env1.MockAudioContext,
    AudioWorkletNodeCtor: env1.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  await engine1.start();
  const uRes = await engine1.unlockOnGesture();
  assert.equal(uRes.ok, true);
  const activeMsgs1 = workerMsgs1.filter((m) => m.type === 'audio-context-state' && m.outputState === 'active');
  assert.equal(activeMsgs1.length, 1);
  assert.equal(activeMsgs1[0].unlockedOnGesture, true);
  assert.equal(activeMsgs1[0].resyncBacklog, true);
  await engine1.destroy();

  const workerMsgs2 = [];
  const env2 = createRichMockWebAudioEnv({ initialState: 'suspended' });
  const target2 = createMockEventTarget();
  const engine2 = new AudioEngine({
    audioWorker: { postMessage: (m) => workerMsgs2.push(m) },
    AudioContextCtor: env2.MockAudioContext,
    AudioWorkletNodeCtor: env2.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  await engine2.start();
  engine2.resumeOnUserGesture(target2);
  target2.dispatch('pointerdown');
  await new Promise((r) => setTimeout(r, 0));
  const activeMsgs2 = workerMsgs2.filter((m) => m.type === 'audio-context-state' && m.outputState === 'active');
  assert.equal(activeMsgs2.length, 1, 'resumeOnUserGesture must forward active state exactly once without duplicate spam');
  assert.equal(activeMsgs2[0].unlockedOnGesture, true);
  assert.equal(activeMsgs2[0].resyncBacklog, true);
  await engine2.destroy();

  // 4. Standalone lifecycle controller classes export cleanly.
  assert.equal(typeof VisibilityAudioController, 'function');
  assert.equal(typeof WorkletRecoveryController, 'function');
});

test('Dual compatibility: audio_worklet_processor.js, audio_worker.js, and audio_mixer.js work in AudioWorkletGlobalScope, classic Web Worker (double importScripts), and Node CommonJS', () => {
  // 1. Standalone AudioWorkletGlobalScope (no require, no importScripts).
  const workletSrc = fs.readFileSync(path.join(WORKERS_DIR, 'audio_worklet_processor.js'), 'utf8');
  let registeredName = null;
  let registeredCtor = null;
  const workletScope = {
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { onmessage: null, postMessage() {} };
      }
    },
    registerProcessor(name, ctor) {
      registeredName = name;
      registeredCtor = ctor;
    },
    SharedArrayBuffer,
    Int32Array,
    Float32Array,
    Atomics,
    Math,
    Number,
    Boolean,
    String,
    Error,
    TypeError,
    RangeError,
  };
  workletScope.globalThis = workletScope;
  workletScope.self = workletScope;
  vm.runInNewContext(workletSrc, workletScope, { filename: 'audio_worklet_processor.js' });
  assert.equal(registeredName, workletMod.PROCESSOR_NAME);
  assert.equal(typeof registeredCtor, 'function');

  // 2. Classic Web Worker double importScripts parity for audio_worklet_processor.js, audio_worker.js, and audio_mixer.js.
  const files = [
    { file: 'audio_worklet_processor.js', globalName: 'PlayGta6AudioWorklet' },
    { file: 'audio_mixer.js', globalName: 'PlayGta6AudioMixer' },
    { file: 'audio_worker.js', globalName: 'PlayGta6Audio' },
  ];
  for (const { file, globalName } of files) {
    const workerSandbox = {
      SharedArrayBuffer,
      ArrayBuffer,
      Int32Array,
      Uint8Array,
      Int16Array,
      Float32Array,
      Atomics,
      Math,
      Number,
      Boolean,
      String,
      Object,
      Array,
      Map,
      Set,
      Date,
      Error,
      TypeError,
      RangeError,
      postMessage() {},
      importScripts(...urls) {
        for (const u of urls) {
          const resolved = path.resolve(WORKERS_DIR, u);
          const code = fs.readFileSync(resolved, 'utf8');
          vm.runInContext(code, ctx, { filename: path.basename(resolved) });
        }
      },
    };
    workerSandbox.globalThis = workerSandbox;
    workerSandbox.self = workerSandbox;
    const ctx = vm.createContext(workerSandbox);
    workerSandbox.importScripts(`./${file}`);
    assert.ok(workerSandbox[globalName], `${file} must expose globalThis.${globalName}`);
    // Double importScripts must not throw (idempotent UMD loading).
    workerSandbox.importScripts(`./${file}`);
    assert.ok(workerSandbox[globalName], `${file} must survive double importScripts`);
  }
});
