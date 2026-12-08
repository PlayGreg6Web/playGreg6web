// Submit-size cap (#2419, on by default at 8): web/workers/gpu_submit_cap.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { DEFAULT_SUBMIT_CAP, resolveSubmitCap, limitsFor, installIfEnabled } = require('../web/workers/gpu_submit_cap.js');

test('resolveSubmitCap accepts 1..64 and rejects everything else', () => {
  assert.equal(resolveSubmitCap(8), 8);
  assert.equal(resolveSubmitCap('16'), 16);
  assert.equal(resolveSubmitCap(500), 64);
  for (const v of [0, -3, 1.5, 'abc', '', null, undefined, true, {}]) assert.equal(resolveSubmitCap(v), 0);
});

test('limitsFor scales passes and draws and clamps them to the defaults', () => {
  assert.deepEqual(limitsFor(8), { dispatches: 8, passes: 4, draws: 64 });
  assert.deepEqual(limitsFor(1), { dispatches: 1, passes: 1, draws: 8 });
  assert.deepEqual(limitsFor(64), { dispatches: 64, passes: 32, draws: 128 });
});

test('installIfEnabled: unset applies the default 8, 0 turns it off', () => {
  assert.equal(DEFAULT_SUBMIT_CAP, 8);
  for (const unset of [undefined, null]) {
    const d = {};
    assert.deepEqual(installIfEnabled(d, unset), { dispatches: 8, passes: 4, draws: 64 });
    assert.equal(d._submitChunkMaxDispatches, 8);
  }
  for (const off of [0, '0']) {
    const o = {};
    assert.equal(installIfEnabled(o, off), null);
    assert.deepEqual(o, {});
  }
  const bc = { _gpuBreadcrumbs: {} };
  assert.equal(installIfEnabled(bc, undefined), null, 'default leaves the breadcrumb split alone');
  assert.deepEqual(bc, { _gpuBreadcrumbs: {} });
});

test('installIfEnabled sets the dispatcher limits from an explicit value', () => {
  const p = {};
  assert.deepEqual(installIfEnabled(p, '8'), { dispatches: 8, passes: 4, draws: 64 });
  assert.equal(p._submitChunkMaxDispatches, 8);
  assert.equal(p._maxDispatchesPerComputePass, 8);
  assert.equal(p._submitChunkMaxPasses, 4);
  assert.equal(p._submitChunkMaxDraws, 64);
  assert.equal(installIfEnabled(null, 8), null);
});
