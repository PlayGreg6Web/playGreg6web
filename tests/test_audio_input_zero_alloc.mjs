import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

import { AudioEngine, createAudioRingSab } from '../web/audio/audio_engine.js';
import {
  InputBridge,
  ScriptedInputPlayer,
  INPUT_BUTTONS,
  INPUT_WORD_INDICES,
} from '../web/input/input_bridge.js';
import {
  BUILTIN_PROFILES,
  applyRadialDeadzone,
  transformStickAxes,
} from '../web/input/input_profiles.js';

const require = createRequire(import.meta.url);
const {
  AudioMixerWorker,
  AudioRingBuffer,
} = require('../web/workers/audio_worker.js');
const {
  PlayGta6AudioWorkletProcessor,
} = require('../web/workers/audio_worklet_processor.js');

function createMockEventTarget() {
  const listeners = new Map();
  return {
    listeners,
    addEventListener(type, handler, options) {
      let list = listeners.get(type);
      if (!list) {
        list = [];
        listeners.set(type, list);
      }
      list.push({ handler, options });
    },
    removeEventListener(type, handler) {
      const list = listeners.get(type);
      if (!list) return;
      const idx = list.findIndex((entry) => entry.handler === handler);
      if (idx !== -1) list.splice(idx, 1);
    },
    dispatch(type, event = {}) {
      const list = listeners.get(type);
      if (!list) return;
      for (const entry of list.slice()) {
        entry.handler(event);
      }
    },
    listenerCount(type) {
      const list = listeners.get(type);
      return list ? list.length : 0;
    },
  };
}

function createGuestRingFixture(capacityFrames = 2048, sampleRate = 48000) {
  const capacitySamples = capacityFrames * 2;
  const baseOffset = 64;
  const writeOffset = baseOffset + capacitySamples * 4;
  const readOffset = writeOffset + 4;
  const sab = new SharedArrayBuffer(readOffset + 64);
  const data = new Float32Array(sab, baseOffset, capacitySamples);
  const writeCtrl = new Int32Array(sab, writeOffset, 1);
  const readCtrl = new Int32Array(sab, readOffset, 1);
  const mask = capacitySamples - 1;

  function writeStereoFrames(frames) {
    let w = Atomics.load(writeCtrl, 0) >>> 0;
    for (let i = 0; i < frames.length; i++) {
      data[(w + i) & mask] = frames[i];
    }
    Atomics.store(writeCtrl, 0, ((w + frames.length) >>> 0) | 0);
  }

  return {
    sab,
    descriptor: {
      sab,
      base: baseOffset,
      capacity: capacitySamples,
      writeIndexByteOffset: writeOffset,
      readIndexByteOffset: readOffset,
      sampleRate,
      channels: 2,
      autoPump: true,
    },
    writeStereoFrames,
  };
}

test('AudioWorkletProcessor caches SAB views on re-attach and delivers bit-exact 48 kHz stereo PCM with zero per-quantum allocations', () => {
  const sab = createAudioRingSab(1024, 2);
  const ring = new AudioRingBuffer(sab, { channels: 2 });
  const proc = new PlayGta6AudioWorkletProcessor({
    processorOptions: {
      sab,
      gain: 1.0,
      muted: false,
      declickFrames: 32,
      softLimit: false,
    },
  });

  const initialCtrl = proc._ctrl;
  const initialSamples = proc._samples;
  assert.ok(initialCtrl instanceof Int32Array);
  assert.ok(initialSamples instanceof Float32Array);

  // Re-attaching the exact same SAB with unchanged header reuses existing SAB views.
  proc._attachSab(sab);
  assert.strictEqual(proc._ctrl, initialCtrl, 'Int32Array header view must be reused');
  assert.strictEqual(proc._samples, initialSamples, 'Float32Array sample view must be reused');

  // Verify lossless stereo continuity across multiple 128-frame quanta including ring wrap-around.
  const outL = new Float32Array(128);
  const outR = new Float32Array(128);
  const outputs = [[outL, outR]];
  const inChunk = new Float32Array(128 * 2);

  // Also exercise 4ch -> 2ch channel count transition to ensure _lastTrackedChannels zeros excess slots.
  const out4 = [
    new Float32Array(128),
    new Float32Array(128),
    new Float32Array(128),
    new Float32Array(128),
  ];
  for (let f = 0; f < 128; f++) {
    inChunk[f * 2] = 0.25;
    inChunk[f * 2 + 1] = -0.25;
  }
  ring.pushSamples(inChunk);
  proc.process([], [out4]);
  assert.equal(proc._lastTrackedChannels, 4);

  // Run 24 consecutive 128-frame stereo quanta (3072 frames > 1024 capacity -> 3 full wraps).
  for (let q = 0; q < 24; q++) {
    for (let f = 0; f < 128; f++) {
      const idx = q * 128 + f;
      inChunk[f * 2] = Math.fround(Math.sin(idx * 0.05) * 0.75);
      inChunk[f * 2 + 1] = Math.fround(Math.cos(idx * 0.05) * 0.75);
    }
    const pushed = ring.pushSamples(inChunk);
    assert.equal(pushed, 128);

    const alive = proc.process([], outputs);
    assert.equal(alive, true);
    assert.equal(proc._lastTrackedChannels, 2);
    assert.equal(proc._lastSamples[2], 0);
    assert.equal(proc._lastSamples[3], 0);

    for (let f = 0; f < 128; f++) {
      assert.equal(outL[f], inChunk[f * 2], `L mismatch at q=${q}, f=${f}`);
      assert.equal(outR[f], inChunk[f * 2 + 1], `R mismatch at q=${q}, f=${f}`);
    }
  }

  // getStats(out) populates caller-supplied object identically to fresh getStats().
  const freshStats = proc.getStats();
  const reusedOut = {};
  const returned = proc.getStats(reusedOut);
  assert.strictEqual(returned, reusedOut);
  assert.deepEqual(reusedOut, freshStats);

  // Detaching clears SAB views cleanly; attaching a new SAB creates new views.
  proc._attachSab(null);
  assert.equal(proc._ctrl, null);
  assert.equal(proc._samples, null);
  const sab2 = createAudioRingSab(512, 2);
  proc._attachSab(sab2);
  assert.notStrictEqual(proc._ctrl, initialCtrl);
  assert.equal(proc._capacityFrames, 512);
});

test('AudioEngine caches input views/scratch, supports zero-alloc submit/pull/stats, and cleans up on reset()/destroy()', async () => {
  const engine = new AudioEngine({
    capacityFrames: 1024,
    channels: 2,
    listenTelemetryBroadcast: false,
  });

  // 1. SAB view caching on attachSab(sameSab).
  const initialSab = engine.sab;
  const initialCtrl = engine._ctrl;
  const initialSamples = engine._samples;
  engine.attachSab(initialSab);
  assert.strictEqual(engine._ctrl, initialCtrl);
  assert.strictEqual(engine._samples, initialSamples);

  // 2. Repeated ArrayBuffer submission reuses cached Float32Array view & produces exact PCM parity.
  const ab = new ArrayBuffer(64 * 2 * 4);
  const abFloats = new Float32Array(ab);
  for (let i = 0; i < abFloats.length; i++) {
    abFloats[i] = Math.fround((i - 64) / 128);
  }
  const sub1 = engine.submitPcm(ab, { reuse: true });
  const cachedView1 = engine._cachedInputView;
  assert.ok(cachedView1 instanceof Float32Array);
  assert.equal(sub1.acceptedFrames, 64);

  const sub2 = engine.submitPcm(ab, { reuse: true });
  assert.strictEqual(sub2, sub1, 'submitPcm({ reuse: true }) must reuse scratch result');
  assert.strictEqual(engine._cachedInputView, cachedView1, 'ArrayBuffer view must be cached');
  assert.equal(sub2.acceptedFrames, 64);

  const outBuf = new Float32Array(64 * 2);
  const pull1 = engine.pullPcm(outBuf, { reuse: true });
  assert.equal(pull1.framesRead, 64);
  for (let i = 0; i < outBuf.length; i++) {
    assert.equal(outBuf[i], abFloats[i]);
  }
  const pull2 = engine.pullPcm(outBuf, { reuse: true });
  assert.strictEqual(pull2, pull1, 'pullPcm({ reuse: true }) must reuse scratch result');
  assert.equal(pull2.framesRead, 64);

  // 3. Unaligned Uint8Array view reuses aligned scratch buffer across steady-state submissions.
  const rawBytes = new Uint8Array(2 + 32 * 2 * 4);
  const dv = new DataView(rawBytes.buffer, 2, 32 * 2 * 4);
  for (let i = 0; i < 64; i++) {
    dv.setFloat32(i * 4, Math.fround((i % 16) * 0.05), true);
  }
  const unalignedView = new Uint8Array(rawBytes.buffer, 2, 32 * 2 * 4);
  engine.submitPcm(unalignedView, { reuse: true });
  const alignedScratchRef = engine._alignedInputBytes;
  assert.ok(alignedScratchRef instanceof Uint8Array);
  engine.submitPcm(unalignedView, { reuse: true });
  assert.strictEqual(
    engine._alignedInputBytes,
    alignedScratchRef,
    'unaligned scratch buffer must be reused'
  );
  const unalignedOut = new Float32Array(32 * 2);
  engine.pullPcm(unalignedOut, { reuse: true });
  for (let i = 0; i < 64; i++) {
    assert.equal(unalignedOut[i], Math.fround((i % 16) * 0.05));
  }

  // 4. getTelemetry / getStats / getAudioStats reuse & parity.
  const tFresh = engine.getTelemetry();
  const tReuse = engine.getTelemetry({ reuse: true });
  assert.deepEqual(tReuse, tFresh);
  assert.strictEqual(engine.getTelemetry({ reuse: true }), tReuse);

  const sFresh = engine.getStats();
  const sReuse = engine.getStats({ reuse: true });
  assert.deepEqual(sReuse, sFresh);
  assert.strictEqual(engine.getStats({ reuse: true }), sReuse);

  const aFresh = engine.getAudioStats();
  const aReuse = engine.getAudioStats({ reuse: true });
  assert.deepEqual(aReuse, aFresh);
  assert.strictEqual(engine.getAudioStats({ reuse: true }), aReuse);

  // 5. reset() and destroy() clear cached input views/scratch cleanly.
  engine.reset();
  assert.equal(engine._cachedInputBuf, null);
  assert.equal(engine._cachedInputView, null);
  assert.equal(engine._alignedInputBytes, null);

  engine.submitPcm(ab, { reuse: true });
  assert.ok(engine._cachedInputView instanceof Float32Array);
  await engine.destroy();
  assert.equal(engine._cachedInputBuf, null);
  assert.equal(engine._cachedInputView, null);
  assert.equal(engine._alignedInputBytes, null);
});

test('AudioMixerWorker reuses SAB ring & scratch across steady-state ticks, pre-warms on sampleRate change, and cleans up on destroy()', () => {
  const ringSab = createAudioRingSab(4096, 2);
  const guest = createGuestRingFixture(2048, 48000);
  let clock = 1000;
  const posted = [];

  const worker = new AudioMixerWorker((msg) => posted.push(msg), {
    now: () => clock,
    autoDrain: false,
    outputState: 'active',
  });

  worker.attachRingSab(ringSab, { sampleRate: 48000, channels: 2, outputState: 'active' });
  const initialRing = worker.ring;
  assert.ok(initialRing instanceof AudioRingBuffer);

  // Re-attaching the same SAB with same channel count must reuse the AudioRingBuffer & its SAB views.
  worker.attachRingSab(ringSab, { sampleRate: 48000, channels: 2, outputState: 'active' });
  assert.strictEqual(worker.ring, initialRing, 'attachRingSab(sameSab) must reuse AudioRingBuffer');

  worker.attachGuestPcmRing(guest.descriptor);
  assert.ok(worker._guestHighWatermarkFrames > 0);
  assert.ok(worker._guestTargetWatermarkFrames > 0);

  // Warm up one pump tick and verify subsequent steady-state ticks cause ZERO scratch reallocations.
  const stereoBlock = new Float32Array(256 * 2);
  for (let f = 0; f < 256; f++) {
    stereoBlock[f * 2] = Math.fround(Math.sin(f * 0.1) * 0.5);
    stereoBlock[f * 2 + 1] = Math.fround(Math.cos(f * 0.1) * 0.5);
  }
  guest.writeStereoFrames(stereoBlock);
  clock += 8;
  const firstPumped = worker._pumpActiveGuestTick(clock);
  assert.equal(firstPumped, 256);

  const allocsAfterWarmup = worker.getStats().scratchAllocations;
  const pulled = new Float32Array(256 * 2);
  worker.pullSamples(pulled);
  for (let i = 0; i < stereoBlock.length; i++) {
    assert.equal(pulled[i], stereoBlock[i], `first block sample ${i} mismatch`);
  }

  // Pump 40 steady-state ticks (40 * 256 = 10240 frames) and verify lossless parity & zero new scratch allocs.
  for (let tick = 0; tick < 40; tick++) {
    for (let f = 0; f < 256; f++) {
      const n = tick * 256 + f;
      stereoBlock[f * 2] = Math.fround(Math.sin(n * 0.03) * 0.6);
      stereoBlock[f * 2 + 1] = Math.fround(Math.cos(n * 0.03) * 0.6);
    }
    guest.writeStereoFrames(stereoBlock);
    clock += 8;
    const pumped = worker._pumpActiveGuestTick(clock);
    assert.equal(pumped, 256);
    const read = worker.pullSamples(pulled);
    assert.equal(read, 256);
    for (let i = 0; i < stereoBlock.length; i++) {
      assert.equal(pulled[i], stereoBlock[i], `tick=${tick} sample=${i} mismatch`);
    }
  }
  assert.equal(
    worker.getStats().scratchAllocations,
    allocsAfterWarmup,
    'steady-state active pumping must allocate 0 new scratch buffers'
  );

  // drainGuestPcmRing({ reuse: true }) returns reusable scratch result with zero allocation.
  guest.writeStereoFrames(stereoBlock);
  const d1 = worker.drainGuestPcmRing({ maxFrames: 128, reuse: true });
  const d2 = worker.drainGuestPcmRing({ maxFrames: 128, reuse: true });
  assert.strictEqual(d2, d1);
  assert.equal(d1.framesDrained, 128);
  assert.equal(d2.framesDrained, 128);
  worker.pullSamples(pulled);

  // Varying packet sizes through pushPcm with softClip: true stay zero-alloc after initial max size.
  worker.handleMessage({ pushPcm: true, samples: new Float32Array(512 * 2), softClip: true });
  const allocsAfterLimitWarmup = worker.getStats().scratchAllocations;
  for (let len = 64; len <= 480; len += 32) {
    worker.handleMessage({ pushPcm: true, samples: new Float32Array(len * 2), softClip: true });
    worker.ring.discardFrames(len);
  }
  assert.equal(
    worker.getStats().scratchAllocations,
    allocsAfterLimitWarmup,
    'varying-length softClip pushPcm must reuse limit backing buffer with 0 new allocs'
  );

  // setSampleRate reconfiguration pre-warms resampler scratch so subsequent drain stays zero-alloc.
  worker.setSampleRate(44100);
  const allocsAfterRateChange = worker.getStats().scratchAllocations;
  guest.writeStereoFrames(stereoBlock);
  const resampledDrain = worker.drainGuestPcmRing({ maxFrames: 256, reuse: true });
  assert.equal(resampledDrain.zeroAlloc, true);
  assert.equal(worker.getStats().scratchAllocations, allocsAfterRateChange);

  // getStats({ reuse: true }) skips ring.getStats() and matches fresh getStats() field-for-field.
  let ringGetStatsCalls = 0;
  const origRingGetStats = worker.ring.getStats.bind(worker.ring);
  worker.ring.getStats = () => {
    ringGetStatsCalls += 1;
    return origRingGetStats();
  };
  const statsFresh = worker.getStats();
  const statsReuse = worker.getStats({ reuse: true });
  assert.equal(ringGetStatsCalls, 0, 'AudioMixerWorker.getStats must read AudioRingBuffer fields directly');
  assert.deepEqual(statsReuse, statsFresh);
  assert.strictEqual(worker.getStats({ reuse: true }), statsReuse);

  // destroy() clears scratch pool and retains zero stale PCM buffer references.
  worker.destroy();
  assert.equal(worker.getScratchStats().slotCount, 0);
  assert.equal(worker._extractResult.pcm, null);
  assert.equal(worker._pullPlanarResult.channels.length, 0);
  assert.equal(worker._guestRing, null);
});

test('InputBridge & ScriptedInputPlayer preserve lossless semantics with zero-alloc steady-state ticks, SAB view caching, and clean teardown', () => {
  const win = createMockEventTarget();
  const doc = createMockEventTarget();
  doc.hidden = false;
  doc.visibilityState = 'visible';
  doc.pointerLockElement = null;
  doc.hasFocus = () => true;
  const canvas = createMockEventTarget();

  let nowMs = 1000;
  let scheduledTimers = [];
  let nextTimerId = 1;
  const setTimeoutFn = (fn, delay) => {
    const id = nextTimerId++;
    scheduledTimers.push({ id, fn, delay, cleared: false });
    return id;
  };
  const clearTimeoutFn = (id) => {
    const entry = scheduledTimers.find((t) => t.id === id);
    if (entry) entry.cleared = true;
  };

  let activeGamepad = {
    index: 0,
    connected: true,
    mapping: 'standard',
    buttons: Array.from({ length: 17 }, () => ({ pressed: false, value: 0 })),
    axes: [0, 0, 0, 0],
  };
  const nav = {
    getGamepads: () => [activeGamepad],
  };

  const bridge = new InputBridge(canvas, {
    windowObj: win,
    documentObj: doc,
    navigatorObj: nav,
    nowFn: () => nowMs,
    setTimeoutFn,
    clearTimeoutFn,
    minPressHoldMs: 85,
    autoStart: false,
  });

  // 1. SAB views remain cached for the lifetime of the bridge.
  const origI32 = bridge.i32;
  const origU32 = bridge.u32;
  const origF32 = bridge.f32;
  const origView = bridge.view;

  // 2. Verify #1501 tap latching still holds rapid presses while skipping latch loop on analog-only motion.
  nowMs = 1000;
  win.dispatch('keydown', { code: 'Enter' });
  assert.equal(bridge.getSnapshot({ reuse: true }).buttons & INPUT_BUTTONS.A, INPUT_BUTTONS.A);
  nowMs = 1020; // released after 20 ms (< 85 ms minPressHoldMs) -> must stay latched!
  win.dispatch('keyup', { code: 'Enter' });
  assert.equal(bridge.getSnapshot({ reuse: true }).buttons & INPUT_BUTTONS.A, INPUT_BUTTONS.A);
  assert.equal(bridge._tapLatchesTriggered, 1);

  // Expire latch at 1085 ms.
  nowMs = 1085;
  const pendingLatch = scheduledTimers.find((t) => !t.cleared);
  assert.ok(pendingLatch);
  pendingLatch.fn();
  assert.equal(bridge.getSnapshot({ reuse: true }).buttons & INPUT_BUTTONS.A, 0);

  // Analog stick movement across 60 frames with no button changes must reuse scratch and keep SAB views stable.
  const snapScratch = bridge.getSnapshot({ reuse: true });
  for (let frame = 0; frame < 60; frame++) {
    activeGamepad.axes[0] = Math.sin(frame * 0.1) * 0.8;
    activeGamepad.axes[1] = -Math.cos(frame * 0.1) * 0.8;
    activeGamepad.axes[2] = Math.cos(frame * 0.07) * 0.5;
    activeGamepad.axes[3] = Math.sin(frame * 0.07) * 0.5;
    bridge.pollGamepads();
    const s = bridge.getSnapshot({ reuse: true });
    assert.strictEqual(s, snapScratch);
    assert.equal(s.seq & 1, 0, 'seqlock must always be even after commit');
  }
  assert.strictEqual(bridge.i32, origI32);
  assert.strictEqual(bridge.u32, origU32);
  assert.strictEqual(bridge.f32, origF32);
  assert.strictEqual(bridge.view, origView);

  // Reset gamepad axes to idle before testing scripted playback.
  activeGamepad.axes = [0, 0, 0, 0];
  bridge.pollGamepads();

  // 3. ScriptedInputPlayer steady-state step({ reuse: true }) & _tick() with active stick+trigger+button holds.
  const onSampleLog = [];
  const player = new ScriptedInputPlayer('menu-to-ingame', {
    nowFn: () => nowMs,
    setTimeoutFn,
    clearTimeoutFn,
    onSample: (sample) => onSampleLog.push(sample),
  });
  bridge.startScript(player, { startOn: 'immediate', yieldScriptOnUserInput: true });

  // Step through a 1000 ms active stick + trigger hold (55500..56500 ms in menu-to-ingame) at 60 Hz.
  const reusedStep = player.step(55500, { reuse: true });
  assert.equal(reusedStep.activeEventCount, 1);
  assert.equal(reusedStep.sticks.rx, 0.35);
  assert.equal(reusedStep.triggers.lt, 0.85);
  for (let t = 55516; t < 56500; t += 16) {
    const stepped = player.step(t, { reuse: true });
    assert.strictEqual(stepped, reusedStep, 'step({ reuse: true }) must reuse monomorphic scratch');
    assert.equal(stepped.sticks.rx, 0.35);
    assert.equal(stepped.triggers.lt, 0.85);
  }
  // Verify onSample received an un-mutated non-aliased copy even after stepping past the hold!
  const heldLogged = onSampleLog.find((s) => s.triggers && s.triggers.lt === 0.85);
  assert.ok(heldLogged, 'onSample must have received the stick+trigger sample');
  player.step(56600, { reuse: true });
  assert.equal(heldLogged.triggers.lt, 0.85, 'onSample copy must not be mutated by later scratch ticks');

  // Verify interactive yield still triggers cleanly on live keyboard input.
  const yieldPlayer = bridge.startScript('chrome-menu-flow-6', {
    startOn: 'immediate',
    nowFn: () => nowMs,
    setTimeoutFn,
    clearTimeoutFn,
  });
  assert.equal(bridge.isScriptYielded(), false);
  nowMs += 2000;
  yieldPlayer.step(2000, { reuse: true });
  assert.equal(bridge.getSnapshot({ reuse: true }).buttons & INPUT_BUTTONS.A, INPUT_BUTTONS.A);
  win.dispatch('keydown', { code: 'KeyW' });
  assert.equal(bridge.isScriptYielded(), true);
  assert.equal(bridge.yieldReason, 'keyboard');
  win.dispatch('keyup', { code: 'KeyW' });

  // 4. getStats / getScriptState zero-alloc reuse & parity.
  const statsFresh = bridge.getStats();
  const statsReused = bridge.getStats({ reuse: true });
  assert.deepEqual(statsReused, statsFresh);
  assert.strictEqual(bridge.getStats({ reuse: true }), statsReused);

  const scriptFresh = bridge.getScriptState();
  const scriptReused = bridge.getScriptState({ reuse: true });
  assert.deepEqual(scriptReused, scriptFresh);
  assert.strictEqual(bridge.getScriptState({ reuse: true }), scriptReused);

  // 5. applyRadialDeadzone idle fast path & transformStickAxes zero-alloc out reuse parity.
  const dzOut = { x: 1, y: 1 };
  assert.strictEqual(applyRadialDeadzone(0, 0, 0.15, 0.98, dzOut), dzOut);
  assert.equal(dzOut.x, 0);
  assert.equal(dzOut.y, 0);

  const stickOut = { lx: 0, ly: 0, rx: 0, ry: 0 };
  for (const profile of Object.values(BUILTIN_PROFILES)) {
    const fresh = transformStickAxes(0.4, -0.6, -0.25, 0.75, profile);
    const reused = transformStickAxes(0.4, -0.6, -0.25, 0.75, profile, stickOut);
    assert.strictEqual(reused, stickOut);
    assert.deepEqual(reused, fresh);
  }

  // 6. destroy() removes all listeners, clears pressed keys list & gamepad scratch, and zeros SAB.
  win.dispatch('keydown', { code: 'KeyD' });
  assert.equal(bridge._pressedKeysList.length, 1);
  bridge.destroy();
  assert.equal(bridge.disposed, true);
  assert.equal(bridge._pressedKeysList.length, 0);
  assert.equal(bridge._selectedGamepadScratch.pad, null);
  assert.equal(Atomics.load(bridge.u32, INPUT_WORD_INDICES.BUTTONS), 0);
  assert.equal(win.listenerCount('keydown'), 0);
  assert.equal(win.listenerCount('mousemove'), 0);
  assert.equal(doc.listenerCount('pointerlockchange'), 0);
});
