// #2419: a compute pass split (submit cap) or reopen (lazy twin refresh, copy run, indirect probe)
// rebinds the groups the pass had bound. An alias-remapped group whose dynamic uniform was copied
// to a scratch buffer was bound with that offset zeroed; the rebind must reuse the offsets the pass
// applied, not the guest's ring offsets (which overrun the scratch buffer and drop the submit).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');

function makeFixture() {
  const guestBg = { label: 'guest-g0' };
  const aliasBg = { label: 'alias-g0' };
  const guestBg1 = { label: 'guest-g1' };
  const pipe = { label: 'pipe' };
  const dispatch = new WgpuPassDispatch();
  const rebinds = [];
  dispatch._rebindActiveComputeBindGroups = (processor, pass, rsExt, remapped, remappedDyn) => {
    rebinds.push({
      remapped: remapped ? remapped.slice() : null,
      dyn: remappedDyn ? remappedDyn.map((d) => (d ? Array.from(d) : null)) : null,
    });
  };
  dispatch._flushPendingPostPassMerges = () => {};
  dispatch._maybeFlushSubmitChunkAtPassBoundary = () => false;
  dispatch._computePassHasPipeline = true;

  const activePassState = {
    bindGroups: [aliasBg, guestBg1, null, null],
    bindGroupDynamicOffsets: [
      { count: 2, values: [0, 256] },
      { count: 1, values: [512] },
      { count: 0, values: [] },
      { count: 0, values: [] },
    ],
  };
  const processor = {
    _maxDispatchesPerComputePass: 1,
    _activePassState: activePassState,
    _presentState: {
      allowMidFrameSubmitSplit: true,
      activePass: { end() {} },
      activePassKind: 'compute',
      encoder: { beginComputePass: () => ({ end() {} }) },
      activeComputePipeline: pipe,
      activeComputePipelineId: 7,
      computePassHasPipeline: true,
      activeGroupBindGroups: [guestBg, guestBg1, null, null],
      activeGroupDynamicOffsets: [[3455232, 256], [512], null, null],
    },
    _resetActivePassState() {
      for (const d of activePassState.bindGroupDynamicOffsets) d.count = 0;
      activePassState.bindGroups.fill(null);
    },
    _passSetPipeline() {},
    _recordOpValidationError(op, err) {
      throw new Error(`${op}: ${err}`);
    },
  };
  return { dispatch, processor, rebinds, aliasBg, guestBg1 };
}

test('compute pass split rebinds an alias-remapped group with the offsets the pass applied', () => {
  const { dispatch, processor, rebinds, aliasBg, guestBg1 } = makeFixture();
  assert.equal(dispatch._noteComputeDispatchAndMaybeSplitPass(processor, null), true);
  assert.equal(rebinds.length, 1);
  assert.strictEqual(rebinds[0].remapped[0], aliasBg);
  assert.strictEqual(rebinds[0].remapped[1], guestBg1);
  // Slot 0 keeps its zeroed scratch offset; slot 1 is the guest's own group (null: activeGroupDynamicOffsets).
  assert.deepEqual(rebinds[0].dyn, [[0, 256], null, null, null]);
});

test('compute pass reopen-around rebinds an alias-remapped group with the offsets the pass applied', () => {
  const { dispatch, processor, rebinds, aliasBg } = makeFixture();
  let between = 0;
  const pass = dispatch._reopenComputePassAround(processor, null, () => {
    between += 1;
    return true;
  });
  assert.ok(pass);
  assert.equal(between, 1);
  assert.equal(rebinds.length, 1);
  assert.strictEqual(rebinds[0].remapped[0], aliasBg);
  assert.deepEqual(rebinds[0].dyn, [[0, 256], null, null, null]);
});

test('split with only the guest groups bound passes no substitute offsets', () => {
  const { dispatch, processor, rebinds } = makeFixture();
  processor._activePassState.bindGroups[0] = processor._presentState.activeGroupBindGroups[0];
  assert.equal(dispatch._noteComputeDispatchAndMaybeSplitPass(processor, null), true);
  assert.equal(rebinds[0].dyn, null);
});
