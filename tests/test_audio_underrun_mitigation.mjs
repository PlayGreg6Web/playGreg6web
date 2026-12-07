import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

import { AudioEngine } from '../web/audio/audio_engine.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const workletMod = require('../web/workers/audio_worklet_processor.js');
const workerMod = require('../web/workers/audio_worker.js');

const { PlayGta6AudioWorkletProcessor } = workletMod;
const { AudioRingBuffer, AudioMixerWorker, DEFAULT_ACTIVE_PUMP_INTERVAL_MS } = workerMod;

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
  const state = { contexts: [], nodes: [], processors: [], gainNodes: [] };

  class MockAudioContext {
    constructor(opts = {}) {
      this.sampleRate = actualSampleRate || opts.sampleRate || 48000;
      this.state = initialState;
      this.currentTime = 1.0;
      this.destination = { kind: 'destination' };
      this._listeners = new Map();
      this.audioWorklet = {
        addModule: async () => {},
      };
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

    _emit(type) {
      const set = this._listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) fn({ target: this });
    }

    createGain() {
      const node = {
        gain: {
          value: 1.0,
          cancelScheduledValues() {},
          setValueAtTime(v) {
            this.value = v;
          },
          linearRampToValueAtTime(v) {
            this.value = v;
          },
        },
        connect() {},
        disconnect() {},
      };
      state.gainNodes.push(node);
      return node;
    }

    async suspend() {
      this.state = 'suspended';
      this._emit('statechange');
    }

    async resume() {
      this.state = 'running';
      this._emit('statechange');
    }

    async close() {
      this.state = 'closed';
      this._emit('statechange');
    }
  }

  class MockAudioWorkletNode {
    constructor(context, name, nodeOpts = {}) {
      this.context = context;
      this.name = name;
      this.options = nodeOpts;
      this.postedMessages = [];
      const proc = new PlayGta6AudioWorkletProcessor(nodeOpts);
      this._processor = proc;
      this.port = {
        onmessage: null,
        postMessage: (msg) => {
          this.postedMessages.push(msg);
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

test('Silent/idle Chrome boot startup (35s = 13,125 quanta) produces 0 underruns and starts click-free once prefill watermark is met', async () => {
  const host = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine = new AudioEngine({
    AudioContextCtor: host.MockAudioContext,
    AudioWorkletNodeCtor: host.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  const startRes = await engine.start();
  assert.equal(startRes.ok, true);

  const proc = host.state.processors[0];
  const ring = new AudioRingBuffer(engine.sab);
  const out = makePlanarOutput(2, 128, 1.0);

  // 1. Simulate 35 seconds of Wasm boot / shader compilation before any guest audio arrives
  //    (35s * 48000 / 128 = 13,125 quanta). Previously this produced ~12,050+ phantom underruns!
  const bootIdleQuanta = 13125;
  for (let q = 0; q < bootIdleQuanta; q++) {
    assert.equal(proc.process([], out), true);
  }

  assert.equal(out[0][0][0], 0.0);
  assert.equal(out[0][1][127], 0.0);
  assert.equal(proc.inRebuffer, true);
  assert.equal(proc.inUnderrun, false, 'startup idle wait must not mark processor inUnderrun');
  assert.equal(proc.underruns, 0, 'startup boot wait must produce 0 underruns');
  assert.equal(proc.underrunCount, 0);
  assert.equal(proc.underrunFrames, 0);
  assert.equal(proc.idleQuanta, bootIdleQuanta);
  assert.equal(proc.rebufferQuanta, bootIdleQuanta);
  assert.equal(ring.underruns, 0);
  assert.equal(ring.underrunCount, 0);
  assert.equal(engine.getStats().underruns, 0);
  assert.equal(engine.getStats().underrunCount, 0);
  assert.equal(engine.getAudioStats().underrunCount, 0);

  // 2. Guest starts submitting 10 ms (480-frame) bursts: first 7 bursts (3360 < 3840 prebuffer)
  //    must hold silence cleanly with 0 underruns while building the 80 ms jitter cushion.
  const ampL = Math.fround(0.7);
  const ampR = Math.fround(-0.5);
  const burst480 = makeConstantStereo(480, ampL, ampR);
  for (let b = 0; b < 7; b++) {
    assert.equal(ring.pushSamples(burst480), 480);
    for (let q = 0; q < 4; q++) {
      assert.equal(proc.process([], out), true);
      assert.ok(out[0][0].every((v) => v === 0.0));
      assert.ok(out[0][1].every((v) => v === 0.0));
    }
  }
  assert.equal(proc.inRebuffer, true);
  assert.equal(proc.underruns, 0);
  assert.equal(proc.fadeInCount, 0);
  assert.equal(ring.availableFrames(), 3360);

  // 3. 8th burst reaches 3840 frames (80 ms prefill watermark): exits prebuffer hold ONCE
  //    with a click-free 160-frame half-cosine fade-in from 0.0 and lossless steady-state output.
  assert.equal(ring.pushSamples(burst480), 480);
  assert.equal(ring.availableFrames(), 3840);

  const maxStepL = (Math.PI / (2 * 160)) * Math.abs(ampL) + 1e-3;
  const maxStepR = (Math.PI / (2 * 160)) * Math.abs(ampR) + 1e-3;
  let prevL = 0.0;
  let prevR = 0.0;
  for (let q = 0; q < 3; q++) {
    assert.equal(proc.process([], out), true);
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxStepL, `Startup L click at q=${q} f=${f}`);
      assert.ok(Math.abs(out[0][1][f] - prevR) <= maxStepR, `Startup R click at q=${q} f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }
  }
  assert.equal(proc.inRebuffer, false);
  assert.equal(proc.rebufferCount, 1);
  assert.equal(proc.fadeInCount, 1);
  assert.equal(proc.underruns, 0);
  assert.equal(out[0][0][127], ampL);
  assert.equal(out[0][1][127], ampR);

  // 4. Sub-quantum first trickle (< 128 frames) on a fresh engine also enters prefill hold cleanly with 0 underruns.
  const host2 = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine2 = new AudioEngine({
    AudioContextCtor: host2.MockAudioContext,
    AudioWorkletNodeCtor: host2.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  await engine2.start();
  const proc2 = host2.state.processors[0];
  const ring2 = new AudioRingBuffer(engine2.sab);
  assert.equal(ring2.pushSamples(makeConstantStereo(64, 0.5, -0.5)), 64);
  assert.equal(proc2.process([], out), true);
  assert.equal(proc2.inRebuffer, true);
  assert.equal(proc2.inUnderrun, false);
  assert.equal(proc2.underruns, 0);
  assert.equal(ring2.availableFrames(), 64, 'sub-quantum startup trickle must stay buffered for prefill');

  await engine2.destroy();
  await engine.destroy();
});

test('Genuine mid-playback stall counts 1 underrun event (not 375/sec during stall/refill) with click-free cosine fade-out & recovery', async () => {
  const host = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine = new AudioEngine({
    AudioContextCtor: host.MockAudioContext,
    AudioWorkletNodeCtor: host.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
    prebufferOnStart: false,
  });
  await engine.start();

  const proc = host.state.processors[0];
  const ring = new AudioRingBuffer(engine.sab);
  const out = makePlanarOutput(2, 128);

  // Prime 100 ms (4800 frames) of lossless 48 kHz stereo sine and play 20 quanta steadily.
  const amp = 0.65;
  const sine = makeSineStereo(4800, 440, 48000, amp, 0);
  assert.equal(ring.pushSamples(sine), 4800);
  for (let q = 0; q < 20; q++) {
    assert.equal(proc.process([], out), true);
    // Bit-exact lossless stereo passthrough in steady state.
    for (let f = 0; f < 128; f++) {
      const idx = (q * 128 + f) * 2;
      assert.equal(out[0][0][f], sine[idx]);
      assert.equal(out[0][1][f], sine[idx + 1]);
    }
  }
  assert.equal(proc.underruns, 0);

  // Simulate a 1-second (375 quanta) heavy shader-compile / loading-screen stall where producer stops.
  // Remaining 2240 frames (17.5 quanta) drain smoothly, then ONE genuine underrun occurs with
  // 160-frame cosine fade-out, followed by 357 quanta of hysteresis hold with NO underrun spam!
  let prevL = out[0][0][127];
  let prevR = out[0][1][127];
  const maxAllowedDelta = 0.08;
  for (let q = 0; q < 375; q++) {
    assert.equal(proc.process([], out), true);
    for (let f = 0; f < 128; f++) {
      const curL = out[0][0][f];
      const curR = out[0][1][f];
      assert.ok(Number.isFinite(curL) && Number.isFinite(curR));
      assert.ok(Math.abs(curL - prevL) <= maxAllowedDelta, `L click at stall q=${q} f=${f}: ${prevL} -> ${curL}`);
      assert.ok(Math.abs(curR - prevR) <= maxAllowedDelta, `R click at stall q=${q} f=${f}: ${prevR} -> ${curR}`);
      prevL = curL;
      prevR = curR;
    }
  }

  assert.equal(prevL, 0.0);
  assert.equal(prevR, 0.0);
  assert.equal(proc.inUnderrun, true);
  assert.equal(proc.inRebuffer, true);
  assert.equal(proc.fadeOutCount, 1);
  assert.equal(proc.underruns, 1, 'a single continuous 1s stall must count as 1 underrun event, not 357+');
  assert.equal(ring.underrunCount, 1);
  assert.equal(engine.getStats().underrunCount, 1);
  assert.ok(proc.rebufferQuanta >= 350, `expected >= 350 rebufferQuanta during 1s stall, got ${proc.rebufferQuanta}`);

  // Trickle 8 bursts of 480 frames (3840 frames = 80 ms) to refill hysteresis cushion -> recovers ONCE click-free!
  const steadyConst = makeConstantStereo(480, Math.fround(0.6), Math.fround(-0.6));
  const maxRampStep = (Math.PI / (2 * 160)) * 0.6 + 1e-3;
  for (let b = 0; b < 7; b++) {
    ring.pushSamples(steadyConst);
    for (let q = 0; q < 3; q++) {
      proc.process([], out);
      assert.ok(out[0][0].every((v) => v === 0.0));
    }
  }
  assert.equal(proc.underruns, 1, 'refill hold quanta must not inflate underrunCount');
  assert.equal(proc.fadeInCount, 0);

  // 8th burst reaches 3840 frames -> exits rebuffer hold ONCE with smooth 160-frame cosine fade-in.
  ring.pushSamples(steadyConst);
  prevL = 0.0;
  prevR = 0.0;
  for (let q = 0; q < 3; q++) {
    proc.process([], out);
    for (let f = 0; f < 128; f++) {
      assert.ok(Math.abs(out[0][0][f] - prevL) <= maxRampStep, `Recovery L click at q=${q} f=${f}`);
      assert.ok(Math.abs(out[0][1][f] - prevR) <= maxRampStep, `Recovery R click at q=${q} f=${f}`);
      prevL = out[0][0][f];
      prevR = out[0][1][f];
    }
  }
  assert.equal(proc.inUnderrun, false);
  assert.equal(proc.inRebuffer, false);
  assert.equal(proc.fadeInCount, 1);
  assert.equal(proc.rebufferCount, 1);
  assert.equal(proc.underruns, 1);
  assert.equal(out[0][0][127], Math.fround(0.6));

  await engine.destroy();
});

test('AudioMixerWorker immediate active pump, <=8ms active cadence under high targetLatencyMs, and AudioEngine suspend/resume rebuffer avoid spurious underruns', async () => {
  let fakeNow = 1000;
  const timers = [];
  const worker = new AudioMixerWorker(() => {}, {
    now: () => fakeNow,
    autoDrain: true,
    declickFrames: 0,
    setIntervalFn: (fn, ms) => {
      const h = { fn, ms, cleared: false };
      timers.push(h);
      return h;
    },
    clearIntervalFn: (h) => {
      if (h) h.cleared = true;
    },
  });

  const host = createRealWorkletHost({ initialState: 'running', actualSampleRate: 48000 });
  const engine = new AudioEngine({
    audioWorker: worker,
    AudioContextCtor: host.MockAudioContext,
    AudioWorkletNodeCtor: host.MockAudioWorkletNode,
    listenTelemetryBroadcast: false,
  });
  await engine.start();
  const proc = host.state.processors[0];

  worker.handleMessage({
    type: 'init',
    sampleRate: 48000,
    channels: 2,
    ringSab: engine.sab,
  });

  // Setting high targetLatencyMs (120 ms -> drainIntervalMs 60 ms) must still keep active guest pump <= 8 ms!
  assert.equal(worker.setTargetLatencyMs(120), 120);
  assert.equal(worker.drainIntervalMs, 60);

  const guest = createSimulatedGuestPcmRing({ capacitySamples: 131072, sampleRate: 48000 });
  // Pre-queue 4800 frames (100 ms) BEFORE attaching guest ring -> immediate zero-delay pump on attach!
  guest.pushFrames(makeConstantStereo(4800, 0.5, -0.5));
  worker.attachGuestPcmRing({ ...guest.descriptor, autoPump: true });

  const activeTimer = timers.filter((t) => !t.cleared).pop();
  assert.ok(activeTimer);
  assert.equal(
    activeTimer.ms,
    DEFAULT_ACTIVE_PUMP_INTERVAL_MS,
    'active guest pump cadence must remain <= 8 ms even when targetLatencyMs is 120 ms'
  );
  assert.equal(
    engine.availableFrames(),
    4800,
    'attachGuestPcmRing in active mode must immediately pump queued guest frames without waiting for timer tick'
  );

  // Play steadily for 10 quanta (1280 frames).
  const out = makePlanarOutput(2, 128);
  for (let q = 0; q < 10; q++) {
    assert.equal(proc.process([], out), true);
  }
  assert.equal(proc.underruns, 0);

  // Suspend AudioEngine (tab hidden / background): posts { type: 'rebuffer' } to worklet,
  // switches worker to 'suspended', and background drain empties the SAB ring.
  assert.equal(await engine.suspend(), true);
  assert.equal(proc.inRebuffer, true, 'suspend must arm worklet rebuffer hold for click-free resume');
  assert.equal(worker.outputState, 'suspended');

  // Drain SAB ring while suspended (simulating background tab draining).
  worker.ring.discardFrames(worker.ring.availableFrames());
  assert.equal(engine.availableFrames(), 0);

  // Guest continues writing 8000 frames while suspended; resume() trims to 80 ms (3840 frames)
  // AND immediately pumps them into engine.sab on the same turn!
  guest.pushFrames(makeConstantStereo(8000, 0.4, -0.4));
  assert.equal(await engine.resume(), true);
  assert.equal(worker.outputState, 'active');
  assert.equal(
    engine.availableFrames(),
    3840,
    'setOutputState(active) must immediately pump fresh 80 ms cushion into SAB ring'
  );

  // Even if worklet processes before/after worker pump, 0 spurious resume underruns occur!
  for (let q = 0; q < 4; q++) {
    assert.equal(proc.process([], out), true);
  }
  assert.equal(proc.underruns, 0, 'suspend -> background drain -> resume must incur 0 spurious underruns');
  assert.equal(proc.inRebuffer, false);
  assert.equal(out[0][0][127], Math.fround(0.4));

  worker.destroy();
  await engine.destroy();
});

test('AudioWorkletProcessor.process() remains strictly zero-alloc across startup idle, prefill exit, steady state, underrun, rebuffer hold, and recovery', () => {
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'audio_worklet_processor.js'), 'utf8');
  let allocationCount = 0;
  let tracking = false;
  let waitCalls = 0;

  function trackCtor(RealCtor) {
    return new Proxy(RealCtor, {
      construct(target, args, newTarget) {
        if (tracking) allocationCount += 1;
        return Reflect.construct(target, args, newTarget);
      },
      apply(target, thisArg, args) {
        if (tracking) allocationCount += 1;
        return Reflect.apply(target, thisArg, args);
      },
    });
  }

  let RegisteredProcessor = null;
  class MockBase {
    constructor() {
      this.port = { onmessage: null, postMessage() {} };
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
    Atomics: {
      load: Atomics.load,
      store: Atomics.store,
      add: Atomics.add,
      wait() {
        waitCalls += 1;
        throw new Error('Atomics.wait must never be called on AudioWorklet thread');
      },
    },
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

  const ring = AudioRingBuffer.create(8192, 2);
  const proc = new RegisteredProcessor({
    processorOptions: {
      sab: ring.sab,
      declickFrames: 160,
      fadeCurve: 'cosine',
      prebufferFrames: 1024,
      maxBufferedFrames: 4096,
      targetWatermarkFrames: 2048,
      trimCrossfadeFrames: 64,
      softLimit: true,
      statsIntervalQuanta: 32,
    },
  });

  const out = makePlanarOutput(2, 128);
  const chunk128 = makeSineStereo(128, 440, 48000, 0.6);
  const prefill1024 = makeSineStereo(1024, 440, 48000, 0.6);

  // Phase 1: 64 startup idle quanta (empty ring) -> 0 allocs, 0 underruns.
  for (let q = 0; q < 64; q++) {
    tracking = true;
    assert.equal(proc.process([], out), true);
    tracking = false;
  }
  assert.equal(proc.underruns, 0);
  assert.equal(proc.idleQuanta, 64);

  // Phase 2: Reach prefill watermark -> exit initial prebuffer + steady-state playback.
  ring.pushSamples(prefill1024);
  for (let q = 0; q < 12; q++) {
    if (q < 4) ring.pushSamples(chunk128);
    tracking = true;
    assert.equal(proc.process([], out), true);
    tracking = false;
  }
  assert.equal(proc.underruns, 0);

  // Phase 3: Starve into 1 genuine underrun + 32 quanta hysteresis hold -> 0 allocs, still 1 underrun.
  for (let q = 0; q < 32; q++) {
    tracking = true;
    assert.equal(proc.process([], out), true);
    tracking = false;
  }
  assert.equal(proc.underruns, 1);

  // Phase 4: Refill prebuffer and recover click-free -> 0 allocs, still 1 underrun.
  ring.pushSamples(prefill1024);
  for (let q = 0; q < 8; q++) {
    tracking = true;
    assert.equal(proc.process([], out), true);
    tracking = false;
  }

  assert.equal(allocationCount, 0, `Expected 0 allocations in process(), got ${allocationCount}`);
  assert.equal(waitCalls, 0);
  assert.equal(proc.underruns, 1);
  assert.equal(proc.fadeOutCount, 1);
  assert.equal(proc.fadeInCount, 2); // 1 startup fade-in + 1 recovery fade-in
});
