import test from 'node:test';
import assert from 'node:assert/strict';

import {
  INPUT_BUTTONS,
  INPUT_OFFSETS,
  MIN_SCRIPT_HOLD_MS,
  CHROME_MENU_FLOW_4_HOLD_MS,
  CHROME_LEGAL_TERMS_ACCEPT_OFFSETS,
  CHROME_LEGAL_TERMS_SCROLL_HOLD_MS,
  CHROME_LEGAL_TERMS_RECOVERY_SCROLL_HOLD_MS,
  CHROME_LEGAL_TERMS_FULL_SCROLL_PERIOD_MS,
  CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS,
  CHROME_LEGAL_TERMS_SLOW_SCROLL_HOLD_MS,
  CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS,
  INPUT_SCRIPT_PRESETS,
  INPUT_SCRIPT_START_TRIGGERS,
  ScriptedInputPlayer,
  InputBridge,
} from '../web/input/input_bridge.js';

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

/**
 * Deterministic state-machine simulator for ROCKSTAR GAMES LEGAL TERMS & POLICIES:
 *   Row 0: [ ] Privacy Policy   (SCROLL [R] / SELECT [A])
 *   Row 1: [ ] Terms of Service (SCROLL [R] / SELECT [A])
 *   Row 2: Confirm >            (enabled iff Row 0 and Row 1 are both checked)
 *
 * Models empirical live Chrome scroll speed (frame_0236.jpg at 45-60 FPS):
 *   ry = -0.95 for 900 ms scrolled ~15% down Terms of Service -> 0.15 / (900 * 0.95) progress per ms-unit.
 */
function simulateLegalTermsScreen(
  player,
  {
    startMs,
    endMs,
    stepMs = 20,
    initialRow = 0,
    initialChecked = [false, false],
    requireFullScroll = true,
    toggleCheckboxes = true,
    resetScrollOnRowChange = true,
    scrollRatePerMsAtFull = 0.15 / (900 * 0.95),
    dropConfirmAtMs = null,
  }
) {
  let row = initialRow;
  const checked = [Boolean(initialChecked[0]), Boolean(initialChecked[1])];
  const scroll = [0, 0];
  let prevButtons = 0;
  let passedAtMs = null;
  let maxScroll = [0, 0];
  let confirmAttempts = 0;

  for (let t = startMs; t <= endMs; t += stepMs) {
    const sample = player.sampleAt(t);
    const buttons = sample.buttonsMask >>> 0;
    const pressed = (buttons & ~prevButtons) >>> 0;
    prevButtons = buttons;

    const ry = sample.sticks ? sample.sticks.ry : 0;
    if (ry < -0.15 && (row === 0 || row === 1)) {
      scroll[row] = Math.min(1.0, scroll[row] + Math.abs(ry) * scrollRatePerMsAtFull * stepMs);
      if (scroll[row] > maxScroll[row]) maxScroll[row] = scroll[row];
    }

    if ((pressed & INPUT_BUTTONS.DPAD_UP) !== 0) {
      const nextRow = Math.max(0, row - 1);
      if (nextRow !== row && resetScrollOnRowChange && (nextRow === 0 || nextRow === 1)) {
        scroll[nextRow] = 0;
      }
      row = nextRow;
    }
    if ((pressed & INPUT_BUTTONS.DPAD_DOWN) !== 0) {
      const nextRow = Math.min(2, row + 1);
      if (nextRow !== row && resetScrollOnRowChange && (nextRow === 0 || nextRow === 1)) {
        scroll[nextRow] = 0;
      }
      row = nextRow;
    }
    if ((pressed & INPUT_BUTTONS.A) !== 0) {
      if (row === 0 || row === 1) {
        if (checked[row]) {
          if (toggleCheckboxes) {
            checked[row] = false;
          }
        } else if (!requireFullScroll || scroll[row] >= 1.0 - 1e-6) {
          checked[row] = true;
        }
      } else if (row === 2) {
        confirmAttempts += 1;
        const dropped =
          dropConfirmAtMs !== null && Math.abs(t - dropConfirmAtMs) <= stepMs;
        if (!dropped && checked[0] && checked[1]) {
          passedAtMs = t;
          break;
        }
      }
    }
  }

  return {
    passed: passedAtMs !== null,
    passedAtMs,
    finalRow: row,
    finalChecked: checked,
    maxScroll,
    confirmAttempts,
  };
}

test('CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS invariants: frozen, >= 200 ms holds, >= 250 ms gaps, full -1.0 scroll, zero B', () => {
  assert.equal(Object.isFrozen(CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS), true);
  assert.equal(CHROME_LEGAL_TERMS_SCROLL_HOLD_MS, 8500);
  assert.equal(CHROME_LEGAL_TERMS_RECOVERY_SCROLL_HOLD_MS, 7500);
  assert.equal(CHROME_LEGAL_TERMS_FULL_SCROLL_PERIOD_MS, 70000);
  assert.equal(CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.length, 48);

  let scrollEvents = 0;
  for (let i = 0; i < CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.length; i++) {
    const ev = CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS[i];
    assert.equal(Object.isFrozen(ev), true, `step ${i} must be frozen`);
    assert.ok(ev.holdMs >= MIN_SCRIPT_HOLD_MS, `step ${i} holdMs (${ev.holdMs}) >= 180 ms`);
    assert.ok(
      ev.holdMs >= CHROME_MENU_FLOW_4_HOLD_MS,
      `step ${i} holdMs (${ev.holdMs}) >= ${CHROME_MENU_FLOW_4_HOLD_MS} ms`
    );
    if (ev.button !== undefined) {
      assert.equal(ev.button & INPUT_BUTTONS.B, 0, `step ${i} must never press B`);
      assert.ok(
        ev.button === INPUT_BUTTONS.A ||
          ev.button === INPUT_BUTTONS.DPAD_UP ||
          ev.button === INPUT_BUTTONS.DPAD_DOWN,
        `step ${i} uses only A/DPAD_UP/DPAD_DOWN`
      );
    } else {
      scrollEvents += 1;
      assert.equal(Object.isFrozen(ev.sticks), true);
      assert.equal(ev.sticks.ry, -1.0, `step ${i} must scroll down at full deflection ry=-1.0`);
      assert.ok(
        ev.holdMs >= CHROME_LEGAL_TERMS_RECOVERY_SCROLL_HOLD_MS,
        `step ${i} scroll hold (${ev.holdMs} ms) must be >= 7500 ms to reach 100% bottom`
      );
    }
    if (i > 0) {
      const prev = CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS[i - 1];
      assert.ok(
        ev.offsetMs >= prev.offsetMs + prev.holdMs + 250,
        `step ${i} (+${ev.offsetMs}) must leave >= 250 ms release gap after step ${i - 1} (+${prev.offsetMs + prev.holdMs})`
      );
    }
  }
  assert.equal(scrollEvents, 5, '2 primary scrolls + 3 single-row recovery scrolls');

  const last =
    CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS[
      CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.length - 1
    ];
  assert.ok(
    CHROME_LEGAL_TERMS_FULL_SCROLL_PERIOD_MS - (last.offsetMs + last.holdMs) >= 2000,
    'cycle must leave >= 2000 ms clean wrap-around gap inside 70 s period'
  );
  assert.ok(
    210000 + last.offsetMs + last.holdMs < 280000 - 2000,
    'chrome-to-ingame Phase 3 must leave >= 2000 ms quiet gap before Phase 4a at 280 s'
  );

  // Verify 15 FPS (67 ms), 30 FPS (33 ms), and 60 FPS (16 ms) sampling sees >= 2 frames of every event.
  const player = new ScriptedInputPlayer({
    events: CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.map((step) => ({
      atMs: step.offsetMs,
      holdMs: step.holdMs,
      ...(step.button !== undefined ? { button: step.button } : null),
      ...(step.sticks !== undefined ? { sticks: step.sticks } : null),
    })),
  });
  for (const frameMs of [16, 33, 67]) {
    for (const step of CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS) {
      let seen = 0;
      const firstFrame = Math.ceil(step.offsetMs / frameMs) * frameMs;
      for (let f = firstFrame; f < step.offsetMs + step.holdMs; f += frameMs) {
        const s = player.sampleAt(f);
        if (step.button !== undefined && s.buttonsMask === step.button) seen += 1;
        else if (step.sticks !== undefined && s.sticks?.ry === step.sticks.ry) seen += 1;
      }
      assert.ok(
        seen >= 2,
        `offset +${step.offsetMs} (hold ${step.holdMs} ms) must span >= 2 frames at ${frameMs} ms/frame (got ${seen})`
      );
    }
  }
});

test('Regression proof: legacy 900 ms CHROME_LEGAL_TERMS_ACCEPT_OFFSETS fails full-scroll check and livelocks on out-of-phase (1,0)/(0,1) checkboxes', () => {
  const legacyPlayer = new ScriptedInputPlayer({
    loop: {
      startMs: 0,
      periodMs: 16000,
      events: CHROME_LEGAL_TERMS_ACCEPT_OFFSETS,
    },
  });

  // 1. At live Chrome scroll speed (15% per 900 ms), legacy 900 ms never reaches 100% and never passes.
  const scrollRequired = simulateLegalTermsScreen(legacyPlayer, {
    startMs: 0,
    endMs: 96000,
    initialChecked: [false, false],
    requireFullScroll: true,
    toggleCheckboxes: true,
  });
  assert.equal(scrollRequired.passed, false);
  assert.ok(scrollRequired.maxScroll[0] < 0.2, 'legacy 900 ms only scrolls ~15%');
  assert.ok(scrollRequired.maxScroll[1] < 0.2, 'legacy 900 ms only scrolls ~15%');

  // 2. Even without scroll requirement, legacy loop livelocks forever on out-of-phase (1,0) and (0,1).
  for (const outOfPhase of [
    [true, false],
    [false, true],
  ]) {
    const res = simulateLegalTermsScreen(legacyPlayer, {
      startMs: 0,
      endMs: 96000,
      initialChecked: outOfPhase,
      requireFullScroll: false,
      toggleCheckboxes: true,
    });
    assert.equal(res.passed, false, `legacy loop must livelock on ${JSON.stringify(outOfPhase)}`);
  }
});

test('chrome-to-ingame Phase 3 advances cleanly past Confirm > from ALL 4 checkbox states x 3 rows x 3 UI modes', () => {
  const player = new ScriptedInputPlayer('chrome-to-ingame');
  const modes = [
    { name: 'scroll-required+toggle', requireFullScroll: true, toggleCheckboxes: true },
    { name: 'scroll-optional+toggle', requireFullScroll: false, toggleCheckboxes: true },
    { name: 'scroll-required+monotonic', requireFullScroll: true, toggleCheckboxes: false },
  ];

  for (const mode of modes) {
    for (const initialRow of [0, 1, 2]) {
      for (const initialChecked of [
        [false, false],
        [true, false],
        [false, true],
        [true, true],
      ]) {
        const res = simulateLegalTermsScreen(player, {
          startMs: 209000,
          endMs: 342000,
          initialRow,
          initialChecked,
          requireFullScroll: mode.requireFullScroll,
          toggleCheckboxes: mode.toggleCheckboxes,
        });
        assert.equal(
          res.passed,
          true,
          `chrome-to-ingame must pass Confirm > (${mode.name}, row=${initialRow}, init=${JSON.stringify(initialChecked)})`
        );
        assert.ok(
          res.passedAtMs < 342000,
          `must advance before Phase 4a at 342 s (passed at ${res.passedAtMs} ms)`
        );
        // Fresh (0, 0) must pass immediately on Stage 1 (~256.5 s) without triggering recovery toggles.
        if (!initialChecked[0] && !initialChecked[1]) {
          assert.ok(
            res.passedAtMs <= 257000,
            `fresh (0,0) must pass on Stage 1 Confirm > (~256.5 s, got ${res.passedAtMs} ms)`
          );
          assert.equal(res.maxScroll[0], 1.0, 'Privacy Policy scrolled 100%');
          assert.equal(res.maxScroll[1], 1.0, 'Terms of Service scrolled 100%');
        }
      }
    }
  }

  // Safe Row-2 Confirm > retry: if first Confirm > at 256.5 s is dropped on a frame hitch,
  // 258.2 s retries Confirm > cleanly WITHOUT unchecking Row 0 or Row 1!
  const retryRes = simulateLegalTermsScreen(player, {
    startMs: 209000,
    endMs: 263000,
    initialRow: 0,
    initialChecked: [false, false],
    requireFullScroll: true,
    toggleCheckboxes: true,
    dropConfirmAtMs: 256500,
  });
  assert.equal(retryRes.passed, true);
  assert.ok(
    retryRes.passedAtMs >= 258180 && retryRes.passedAtMs <= 258450,
    `Confirm > retry must succeed at ~258.2 s without unchecking (got ${retryRes.passedAtMs} ms)`
  );
});

test('slow-menu accept pass: the generated table keeps the 8.5 s / 7.5 s layout and 20 s holds survive ~21-26 FPS menus (#3404)', () => {
  // The same sequence with only the scroll holds (and the steps after them) moved.
  assert.equal(CHROME_LEGAL_TERMS_SLOW_SCROLL_HOLD_MS, 20000);
  assert.equal(Object.isFrozen(CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS), true);
  assert.equal(CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS.length, CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.length);
  for (let i = 0; i < CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS.length; i++) {
    const fast = CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS[i];
    const slow = CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS[i];
    assert.equal(slow.button, fast.button, `step ${i} button`);
    assert.deepEqual(slow.sticks, fast.sticks, `step ${i} sticks`);
    assert.equal(slow.holdMs, fast.sticks ? CHROME_LEGAL_TERMS_SLOW_SCROLL_HOLD_MS : fast.holdMs, `step ${i} hold`);
  }
  assert.equal(CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS[47].offsetMs, 67200);
  assert.equal(CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS[47].offsetMs, 127700);

  // Scrolling advances per frame: at ~23 FPS (vs the 45-60 FPS calibration) it is ~0.45x as fast.
  const slowRate = (0.15 / (900 * 0.95)) * 0.45;
  const checkboxStates = [[false, false], [true, false], [false, true], [true, true]];
  const runPass = (offsets, initialChecked) =>
    simulateLegalTermsScreen(
      new ScriptedInputPlayer({ name: 'legal-terms-pass', events: offsets.map((step) => ({
        atMs: 1000 + step.offsetMs,
        holdMs: step.holdMs,
        ...(step.button !== undefined ? { button: step.button } : {}),
        ...(step.sticks !== undefined ? { sticks: step.sticks } : {}),
      })) }),
      {
        startMs: 0,
        endMs: 1000 + offsets[offsets.length - 1].offsetMs + 2000,
        initialRow: 0,
        initialChecked,
        requireFullScroll: true,
        toggleCheckboxes: true,
        scrollRatePerMsAtFull: slowRate,
      }
    );
  // The 8.5 s / 7.5 s holds never finish a scroll at this rate, so Confirm > stays disabled.
  for (const initialChecked of checkboxStates.slice(0, 3)) {
    assert.equal(runPass(CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS, initialChecked).passed, false);
  }
  for (const initialChecked of checkboxStates) {
    const res = runPass(CHROME_LEGAL_TERMS_SLOW_FULL_SCROLL_ACCEPT_OFFSETS, initialChecked);
    assert.equal(res.passed, true, `20 s holds must pass Confirm > from ${JSON.stringify(initialChecked)}`);
  }
});

test('chrome-menu-flow-5 and chrome-menu-flow-6 advance past Confirm > from all checkbox states and arbitrary mid-cycle arrivals', () => {
  for (const presetName of ['chrome-menu-flow-5', 'chrome-menu-flow-6']) {
    const spec = INPUT_SCRIPT_PRESETS[presetName];
    assert.equal(spec.loop.startMs, 85000);
    assert.equal(spec.loop.periodMs, CHROME_LEGAL_TERMS_FULL_SCROLL_PERIOD_MS);
    assert.equal(spec.loop.events, CHROME_LEGAL_TERMS_FULL_SCROLL_ACCEPT_OFFSETS);

    const player = new ScriptedInputPlayer(presetName);

    // 1. Clean arrival before 85 s: fresh (0, 0) passes on Stage 1 at ~108.5 s.
    const clean = simulateLegalTermsScreen(player, {
      startMs: 84000,
      endMs: 120000,
      initialRow: 0,
      initialChecked: [false, false],
      requireFullScroll: true,
      toggleCheckboxes: true,
    });
    assert.equal(clean.passed, true, `${presetName} clean arrival must pass`);
    assert.ok(clean.passedAtMs <= 109000, `${presetName} fresh (0,0) passes at ~108.5 s`);

    // 2. Mid-cycle arrival at every 5 s offset across an entire 70 s loop (85 s..155 s):
    //    must ALWAYS scroll both documents 100% and pass Confirm > without livelock!
    for (let arriveMs = 85000; arriveMs <= 155000; arriveMs += 5000) {
      const res = simulateLegalTermsScreen(player, {
        startMs: arriveMs,
        endMs: arriveMs + CHROME_LEGAL_TERMS_FULL_SCROLL_PERIOD_MS * 2,
        initialRow: 0,
        initialChecked: [false, false],
        requireFullScroll: true,
        toggleCheckboxes: true,
      });
      assert.equal(
        res.passed,
        true,
        `${presetName} mid-cycle arrival at ${arriveMs} ms must advance past Confirm >`
      );
    }
  }
});

test('InputBridge writes exact -1.0 float32 right_stick_y into 40-byte SAB and clears cleanly before checkbox A', () => {
  const clock = createFakeClockAndTimers(0);
  const bridge = new InputBridge({
    windowObj: null,
    documentObj: null,
    navigatorObj: null,
  });

  bridge.startScript('chrome-menu-flow-5', {
    startOn: INPUT_SCRIPT_START_TRIGGERS.FIRST_VISIBLE_FRAME,
    nowFn: clock.nowFn,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
  });

  const visibleAt = 95000;
  clock.advanceTo(visibleAt);
  assert.equal(bridge.notifyFirstVisibleFrame(), true);

  const dv = new DataView(bridge.sab);

  // Row 0 scroll: 85000 + 2700 = 87700..96200 ms -> exact -1.0 in SAB RIGHT_STICK_Y.
  clock.advanceTo(visibleAt + 87700);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), 0);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), -1.0);
  assert.equal(dv.getUint32(INPUT_OFFSETS.SEQ, true) % 2, 0);

  // Still scrolling at +8499 ms (96199 ms).
  clock.advanceTo(visibleAt + 96199);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), -1.0);

  // Released cleanly at 96200 ms before Row 0 checkbox A at 96600 ms.
  clock.advanceTo(visibleAt + 96200);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), 0);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), 0);

  clock.advanceTo(visibleAt + 96600);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), 0);

  // Row 1 scroll: 85000 + 13000 = 98000..106500 ms -> exact -1.0 in SAB RIGHT_STICK_Y.
  clock.advanceTo(visibleAt + 98000);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), -1.0);
  clock.advanceTo(visibleAt + 106499);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), -1.0);
  clock.advanceTo(visibleAt + 106500);
  assert.equal(dv.getFloat32(INPUT_OFFSETS.RIGHT_STICK_Y, true), 0);

  // Row 1 checkbox A at 106900 ms, Row 2 Confirm > at 108500 ms, safe retry at 110200 ms.
  clock.advanceTo(visibleAt + 106900);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);
  clock.advanceTo(visibleAt + 108500);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);
  clock.advanceTo(visibleAt + 110200);
  assert.equal(dv.getUint32(INPUT_OFFSETS.BUTTONS, true), INPUT_BUTTONS.A);

  bridge.destroy();
  assert.equal(clock.pendingTimeouts(), 0);
});
