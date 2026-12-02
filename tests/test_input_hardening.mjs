import test from 'node:test';
import assert from 'node:assert/strict';

import {
  INPUT_STATE_BYTES,
  INPUT_OFFSETS,
  INPUT_BUTTONS,
  INPUT_SCRIPT_START_TRIGGERS,
  ScriptedInputPlayer,
  InputBridge,
} from '../web/input/input_bridge.js';

function approxEqual(actual, expected, eps = 1e-4) {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    `Expected ${actual} to be within ${eps} of ${expected}`
  );
}

class MockEventTarget {
  constructor() {
    this._handlers = new Map();
  }
  addEventListener(type, handler) {
    if (!this._handlers.has(type)) this._handlers.set(type, new Set());
    this._handlers.get(type).add(handler);
  }
  removeEventListener(type, handler) {
    const set = this._handlers.get(type);
    if (!set) return;
    set.delete(handler);
    if (set.size === 0) this._handlers.delete(type);
  }
  dispatch(type, event = {}) {
    const set = this._handlers.get(type);
    if (!set) return;
    for (const fn of [...set]) fn(event);
  }
}

function createFakeClockAndTimers(initialNow = 0) {
  let now = initialNow;
  let nextId = 1;
  const timeouts = new Map();

  function setTimeoutFn(cb, delay = 0) {
    const id = nextId++;
    timeouts.set(id, { id, cb, due: now + Math.max(0, delay) });
    return id;
  }
  function clearTimeoutFn(id) {
    timeouts.delete(id);
  }
  function advanceTo(targetMs) {
    assert.ok(targetMs >= now, `Cannot move fake clock backwards (${now} -> ${targetMs})`);
    while (true) {
      let nextDue = Infinity;
      let entry = null;
      for (const item of timeouts.values()) {
        if (item.due <= targetMs && item.due < nextDue) {
          nextDue = item.due;
          entry = item;
        }
      }
      if (!entry) break;
      now = nextDue;
      timeouts.delete(entry.id);
      entry.cb();
    }
    now = targetMs;
  }

  return {
    nowFn: () => now,
    setTimeoutFn,
    clearTimeoutFn,
    advanceTo,
    advanceBy(deltaMs) {
      advanceTo(now + deltaMs);
    },
    pendingTimeouts: () => timeouts.size,
  };
}

function createMockEnv({ gamepads = [], withRaf = true, focused = true } = {}) {
  const canvas = new MockEventTarget();
  canvas.requestPointerLock = () => Promise.resolve();
  const doc = new MockEventTarget();
  doc.pointerLockElement = null;
  doc.hidden = false;
  doc.visibilityState = 'visible';
  doc.activeElement = null;
  let isFocused = focused;
  doc.hasFocus = () => isFocused;

  const win = new MockEventTarget();
  let nextRafId = 1;
  const rafQueue = new Map();
  if (withRaf) {
    win.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    };
    win.cancelAnimationFrame = (id) => {
      rafQueue.delete(id);
    };
  }

  let currentPads = gamepads;
  const nav = { getGamepads: () => currentPads };

  return {
    canvas,
    doc,
    win,
    nav,
    setFocused(val) {
      isFocused = val;
    },
    setGamepads(pads) {
      currentPads = pads;
    },
    lockPointer() {
      doc.pointerLockElement = canvas;
      doc.dispatch('pointerlockchange');
    },
    unlockPointer() {
      doc.pointerLockElement = null;
      doc.dispatch('pointerlockchange');
    },
    flushRaf(ts = 16.67) {
      const entries = [...rafQueue.entries()];
      rafQueue.clear();
      for (const [, cb] of entries) cb(ts);
      return entries.length;
    },
    pendingRafCount: () => rafQueue.size,
  };
}

function makeStandardGamepad({ buttons = {}, axes = [0, 0, 0, 0], index = 0 } = {}) {
  const btnArray = Array.from({ length: 17 }, (_, i) => {
    const spec = buttons[i];
    if (typeof spec === 'number') {
      return { pressed: spec > 0.5, touched: spec > 0, value: spec };
    }
    if (spec && typeof spec === 'object') {
      return {
        pressed: Boolean(spec.pressed),
        touched: Boolean(spec.touched ?? spec.pressed),
        value: spec.value ?? (spec.pressed ? 1 : 0),
      };
    }
    return { pressed: false, touched: false, value: 0 };
  });
  return {
    id: `Xbox Wireless Controller #${index}`,
    index,
    connected: true,
    mapping: 'standard',
    buttons: btnArray,
    axes: axes.slice(),
  };
}

test('40-byte Xbox InputState SAB packs all fields accurately with even/odd seqlock and zero -0.0f bits', () => {
  const env = createMockEnv({ withRaf: false });
  const bridge = new InputBridge(env.canvas, {
    windowObj: env.win,
    documentObj: env.doc,
    navigatorObj: env.nav,
  });

  assert.equal(bridge.sab.byteLength, INPUT_STATE_BYTES);
  const dv = new DataView(bridge.sab);

  env.lockPointer();
  env.win.dispatch('keydown', { code: 'KeyW' });
  env.win.dispatch('keydown', { code: 'Enter' });
  env.win.dispatch('mousedown', { button: 0 }); // RT
  env.win.dispatch('mousedown', { button: 2 }); // LT
  env.win.dispatch('mousemove', { movementX: 14, movementY: -9 });
  env.setGamepads([
    makeStandardGamepad({
      buttons: { 2: 1, 5: 1, 12: 1 }, // X, RB, DPAD_UP
      axes: [0, 0, 0.6, -0.5], // right stick (+0.6, +0.5 after Y-up inversion)
    }),
  ]);
  bridge.pollGamepads();

  const seq = dv.getUint32(INPUT_OFFSETS.SEQ, true);
  assert.equal(seq & 1, 0, 'seqlock must settle on an even sequence number');
  assert.ok(seq >= 2);
  const buttons = dv.getUint32(INPUT_OFFSETS.BUTTONS, true);
  assert.equal(
    buttons,
    (INPUT_BUTTONS.MOVE_FORWARD | INPUT_BUTTONS.A | INPUT_BUTTONS.X | INPUT_BUTTONS.RB | INPUT_BUTTONS.DPAD_UP) >>> 0
  );
  assert.equal(dv.getInt32(INPUT_OFFSETS.MOUSE_DX, true), 14);
  assert.equal(dv.getInt32(INPUT_OFFSETS.MOUSE_DY, true), -9);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.LEFT_STICK_X, true), 0);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.LEFT_STICK_Y, true), 1.0);
  assert.ok(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_X, true) > 0.5);
  assert.ok(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true) > 0.4);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.LEFT_TRIGGER, true), 1.0);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.RIGHT_TRIGGER, true), 1.0);

  // Scripted -0.0 sticks must serialize as positive +0.0 (0x00000000), never -0.0 (0x80000000).
  bridge.reset();
  const seqAfterReset = dv.getUint32(INPUT_OFFSETS.SEQ, true);
  bridge._applyScriptSample({
    buttonsMask: 0,
    activeEventCount: 1,
    sticks: { lx: -0, ly: -0, rx: -0, ry: -0 },
    triggers: { lt: -0, rt: -0 },
  });
  assert.equal(
    dv.getUint32(INPUT_OFFSETS.SEQ, true),
    seqAfterReset,
    '-0.0f script sample must not trigger spurious SAB seqlock write'
  );
  for (const offset of [
    INPUT_OFFSETS.LEFT_STICK_X,
    INPUT_OFFSETS.LEFT_STICK_Y,
    INPUT_OFFSETS.RIGHT_STICK_X,
    INPUT_OFFSETS.RIGHT_STICK_Y,
    INPUT_OFFSETS.LEFT_TRIGGER,
    INPUT_OFFSETS.RIGHT_TRIGGER,
  ]) {
    assert.equal(dv.getUint32(offset, true), 0, `offset ${offset} must be +0.0f bits`);
  }

  bridge.destroy();
});

test('Pointer Lock 3D camera look preserves diagonal swipe angle and auto-decays to 0 even without bridge.start()', () => {
  const env = createMockEnv({ withRaf: true });
  const bridge = new InputBridge(env.canvas, {
    windowObj: env.win,
    documentObj: env.doc,
    navigatorObj: env.nav,
    mouseLookToRightStick: true,
    wheelToRightStickY: true,
    mouseLookPixelsForFullDeflection: 40,
  });

  // Notice bridge.start() is NOT called!
  assert.equal(bridge.running, false);
  env.lockPointer();

  // Fast 3:1 diagonal swipe (dx=120, dy=-40 -> unnormalized (3, 1) -> unit disk (3/sqrt(10), 1/sqrt(10))).
  env.win.dispatch('mousemove', { movementX: 120, movementY: -40 });
  const snap = bridge.getSnapshot();
  approxEqual(snap.rx, 3 / Math.hypot(3, 1), 1e-4);
  approxEqual(snap.ry, 1 / Math.hypot(3, 1), 1e-4);
  assert.equal(
    bridge.running,
    true,
    'mousemove with mouseLookToRightStick must auto-arm rAF decay so camera never spins forever'
  );
  assert.equal(env.pendingRafCount(), 1);

  // Decay over rAF ticks until 0, then auto-started loop stops cleanly with zero idle rAF!
  for (let i = 0; i < 25; i += 1) {
    if (env.pendingRafCount() === 0) break;
    env.flushRaf(i * 16.67);
  }
  const settled = bridge.getSnapshot();
  assert.equal(settled.rx, 0);
  assert.equal(settled.ry, 0);
  assert.equal(bridge.running, false, 'auto-started mouse-look decay loop must stop once settled');
  assert.equal(env.pendingRafCount(), 0);

  // Wheel pulse also auto-arms decay and settles cleanly back to 0.
  env.win.dispatch('wheel', { deltaY: 120 });
  approxEqual(bridge.getSnapshot().ry, -0.95);
  assert.equal(bridge.running, true);
  for (let i = 0; i < 25; i += 1) {
    if (env.pendingRafCount() === 0) break;
    env.flushRaf((30 + i) * 16.67);
  }
  assert.equal(bridge.getSnapshot().ry, 0);
  assert.equal(bridge.running, false);

  bridge.destroy();
});

test('stuck-input hardening covers silent focus loss, editable focusin, lock-entry mouse clear, mousemove buttons=0, and Meta keyup', () => {
  const env = createMockEnv({ withRaf: true, focused: true });
  const clock = createFakeClockAndTimers(1000);
  const bridge = new InputBridge(env.canvas, {
    windowObj: env.win,
    documentObj: env.doc,
    navigatorObj: env.nav,
    allowUnlockedMouseButtons: true,
    minPressHoldMs: 100,
    nowFn: clock.nowFn,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
  });

  // 1) Silent focus loss (hasFocus() flips false without window.blur) clears stuck inputs on next rAF tick.
  bridge.start();
  env.win.dispatch('keydown', { code: 'KeyW' });
  env.win.dispatch('keydown', { code: 'Enter' });
  assert.notEqual(bridge.getSnapshot().buttons, 0);
  env.setFocused(false);
  env.flushRaf(16.67);
  assert.equal(bridge.getSnapshot().buttons, 0);
  assert.equal(bridge.getSnapshot().ly, 0);
  const resetsAfterSilentLoss = bridge.getStats().stuckResetCount;
  assert.equal(resetsAfterSilentLoss, 1);

  // Subsequent unfocused ticks when already clean must NOT cause redundant resets/writes.
  const writesAfterClear = bridge.getStats().writesCount;
  env.flushRaf(33.34);
  assert.equal(bridge.getStats().stuckResetCount, resetsAfterSilentLoss);
  assert.equal(bridge.getStats().writesCount, writesAfterClear);
  env.setFocused(true);

  // 2) focusin into an editable <input> while holding KeyW / PageDown / latched Enter releases them cleanly.
  env.win.dispatch('keydown', { code: 'KeyW' });
  env.win.dispatch('keydown', { code: 'PageDown' });
  env.win.dispatch('keydown', { code: 'Enter' });
  clock.advanceBy(15);
  env.win.dispatch('keyup', { code: 'Enter' }); // latched!
  assert.notEqual(bridge.getSnapshot().buttons, 0);
  assert.equal(bridge.getSnapshot().ry, -1);

  env.doc.dispatch('focusin', { target: { tagName: 'INPUT' } });
  const afterFocusIn = bridge.getSnapshot();
  assert.equal(afterFocusIn.buttons, 0);
  assert.equal(afterFocusIn.ly, 0);
  assert.equal(afterFocusIn.ry, 0);
  assert.equal(bridge.getStats().latchedButtons, 0);

  // 3) Entering Pointer Lock clears stale mouse buttons held across the lock click.
  env.win.dispatch('mousedown', { button: 0 }); // unlocked LMB -> RT = 1
  assert.equal(bridge.getSnapshot().rt, 1);
  env.lockPointer();
  assert.equal(bridge.getSnapshot().rt, 0, 'lock entry must clear stale mouse triggers');

  // 4) mousemove with e.buttons === 0 clears stuck mouse trigger if mouseup was missed.
  env.win.dispatch('mousedown', { button: 2 }); // locked RMB -> LT = 1
  assert.equal(bridge.getSnapshot().lt, 1);
  env.win.dispatch('mousemove', { movementX: 4, movementY: 0, buttons: 0 });
  assert.equal(bridge.getSnapshot().lt, 0, 'mousemove with buttons=0 must release missed mouseup');

  // 5) macOS/Chrome MetaLeft keyup while unlocked clears swallowed held keys.
  env.unlockPointer();
  env.win.dispatch('keydown', { code: 'KeyD' });
  assert.equal(bridge.getSnapshot().buttons, INPUT_BUTTONS.MOVE_RIGHT);
  env.win.dispatch('keyup', { code: 'MetaLeft' });
  assert.equal(bridge.getSnapshot().buttons, 0);
  assert.equal(bridge.getSnapshot().lx, 0);

  bridge.destroy();
});

test('applyProfile propagates stickDeadzone and keeps tap-hold latches synchronized across profile switches', () => {
  const env = createMockEnv({ withRaf: false });
  const clock = createFakeClockAndTimers(1000);
  const bridge = new InputBridge(env.canvas, {
    windowObj: env.win,
    documentObj: env.doc,
    navigatorObj: env.nav,
    minPressHoldMs: 100,
    nowFn: clock.nowFn,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
  });

  // 1) applyProfile({ stickDeadzone: 0.35 }) applies to both left and right gamepad sticks.
  bridge.applyProfile({ stickDeadzone: 0.35 });
  env.setGamepads([makeStandardGamepad({ axes: [0.3, 0, 0.3, 0] })]);
  bridge.pollGamepads();
  assert.equal(bridge.getSnapshot().lx, 0);
  assert.equal(bridge.getSnapshot().rx, 0);

  env.setGamepads([makeStandardGamepad({ axes: [0.8, 0, -0.8, 0] })]);
  bridge.pollGamepads();
  assert.ok(bridge.getSnapshot().lx > 0.5);
  assert.ok(bridge.getSnapshot().rx < -0.5);
  env.setGamepads([]);
  bridge.pollGamepads();

  // 2) Switching profile while a key is held keeps _prevLiveButtons / latches in sync.
  env.win.dispatch('keydown', { code: 'KeyW' }); // MOVE_FORWARD in default
  assert.equal(bridge.getSnapshot().buttons, INPUT_BUTTONS.MOVE_FORWARD);
  clock.advanceBy(10);
  bridge.applyProfile('menu'); // KeyW is now DPAD_UP!
  assert.equal(bridge.getSnapshot().buttons, INPUT_BUTTONS.DPAD_UP);
  clock.advanceBy(10);
  env.win.dispatch('keyup', { code: 'KeyW' });
  // Because applyProfile synced latches, DPAD_UP latches cleanly for minPressHoldMs and expires!
  assert.equal(bridge.getSnapshot().buttons, INPUT_BUTTONS.DPAD_UP);
  clock.advanceBy(100);
  assert.equal(bridge.getSnapshot().buttons, 0);

  bridge.destroy();
});

test('chrome-to-ingame drives SAB cleanly from FIRST_VISIBLE_FRAME through Bink/Legal/Menus into 3D world movement and completes released', () => {
  const clock = createFakeClockAndTimers(0);
  const bridge = new InputBridge({
    windowObj: null,
    documentObj: null,
    navigatorObj: null,
  });
  const dv = new DataView(bridge.sab);

  bridge.startScript('chrome-to-ingame', {
    startOn: INPUT_SCRIPT_START_TRIGGERS.FIRST_VISIBLE_FRAME,
    swapchainProbeSupported: true,
    nowFn: clock.nowFn,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
  });

  // Black pre-BINK_OPEN boot: FIRST_PRESENT at 5s must NOT fire premature presses when probe is supported.
  clock.advanceTo(5000);
  assert.equal(bridge.notifyFirstPresent(), false);
  clock.advanceTo(35000);
  assert.equal(bridge.getScriptState().active, false);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), 0);

  // FIRST_VISIBLE_FRAME at 40s anchors chrome-to-ingame and schedules immediate 500ms Start Screen A press.
  clock.advanceTo(40000);
  assert.equal(bridge.notifyFirstVisibleFrame(), true);

  // 1) Initial anchored A press at +500 ms (t = 40500 ms) dismisses Start Screen / Bink2.
  clock.advanceTo(40500);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);
  assert.equal(dv.getUint32(INPUT_OFFSETS.SEQ, true) & 1, 0);

  // 2) Phase 2 LEGAL NOTICES cycle at +80s..+86.5s (t = 120000..126500 ms).
  clock.advanceTo(120000);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.DPAD_UP);
  clock.advanceTo(123000);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.DPAD_DOWN);
  clock.advanceTo(126500);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);

  // 3) Phase 3 Legal Terms full right-stick scroll (-1.0) at +212.7s (t = 252700 ms).
  clock.advanceTo(252700);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), -1.0);
  assert.equal(dv.getUint32(INPUT_OFFSETS.SEQ, true) & 1, 0);

  // 4) Phase 4a Main Menu A confirm at +280s (t = 320000 ms).
  clock.advanceTo(320000);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);

  // 5) Phase 4b 3D world forward walk + right-stick camera look sweep (+348.5s, +351.5s).
  clock.advanceTo(388500);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.LEFT_STICK_Y, true), 0.85);
  clock.advanceTo(391500);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_X, true), 0.7);
  approxEqual(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), 0.15);

  // 6) Clean completion after 418.22s (t = 459000 ms) with all inputs zeroed and zero pending timers.
  clock.advanceTo(459000);
  assert.equal(bridge.getScriptState().active, false);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), 0);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.LEFT_STICK_Y, true), 0);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_X, true), 0);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), 0);
  assert.equal(clock.pendingTimeouts(), 0);

  // Verify ScriptedInputPlayer never presses B anywhere in chrome-to-ingame.
  const player = new ScriptedInputPlayer('chrome-to-ingame');
  for (let t = 0; t <= 420000; t += 100) {
    assert.equal(player.sampleAt(t).buttonsMask & INPUT_BUTTONS.B, 0);
  }

  bridge.destroy();
});
