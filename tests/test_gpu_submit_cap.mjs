// Opt-in submit-size cap (#2419): web/workers/gpu_submit_cap.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { resolveSubmitCap, limitsFor, installIfEnabled } = require('../web/workers/gpu_submit_cap.js');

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

test('installIfEnabled sets the dispatcher limits only when on', () => {
  const off = {};
  assert.equal(installIfEnabled(off, undefined), null);
  assert.deepEqual(off, {});
  const p = {};
  assert.deepEqual(installIfEnabled(p, '8'), { dispatches: 8, passes: 4, draws: 64 });
  assert.equal(p._submitChunkMaxDispatches, 8);
  assert.equal(p._maxDispatchesPerComputePass, 8);
  assert.equal(p._submitChunkMaxPasses, 4);
  assert.equal(p._submitChunkMaxDraws, 64);
  assert.equal(installIfEnabled(null, 8), null);
});
