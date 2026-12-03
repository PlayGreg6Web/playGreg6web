// #2419: kGpuOpcodeSubmitSplit (58) submits the passes queued so far before the packets that follow
// apply their buffer writes (runtime/gpu/ring_span_guard.h).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');

const OPCODE_SUBMIT_SPLIT = 58;

// The executor semantics the split exists for: a WriteBuffer lands at once, a pass reads at submit.
function makeProcessor() {
  const ring = new Map();
  const reads = [];
  const proc = {
    device: {},
    ctx: {},
    _destroyed: false,
    _deviceRecovering: false,
    _passCommands: [],
    flushes: [],
    writeRing(offset, value) {
      ring.set(offset, value);
    },
    queuePass(offset, expected) {
      this._passCommands.push({ type: 'draw', offset, expected });
    },
    _flushPresent(opts) {
      this.flushes.push(opts);
      for (const cmd of this._passCommands) reads.push(ring.get(cmd.offset) === cmd.expected);
    },
    _clearPassCommands() {
      this._passCommands.length = 0;
    },
  };
  return { proc, reads };
}

test('submit split flushes the queued passes without presenting before later ring writes', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, reads } = makeProcessor();
  proc.writeRing(0, 'a');
  proc.queuePass(0, 'a');
  assert.equal(dispatch.dispatchPacket(proc, OPCODE_SUBMIT_SPLIT, new DataView(new ArrayBuffer(8)), 8, 0), 0);
  assert.equal(proc._passCommands.length, 0);
  proc.writeRing(0, 'b'); // the ring wrapped: same offset, next lap
  proc.queuePass(0, 'b');
  proc._flushPresent({}); // the frame's Present
  assert.deepEqual(reads, [true, true]);
  assert.deepEqual(proc.flushes[0], { readbackOnly: true });
  assert.equal(dispatch._submitSplits, 1);
  assert.equal(dispatch._submitSplitFlushes, 1);
});

test('without the split the later write overwrites the earlier pass input (the #2419 bug)', () => {
  const { proc, reads } = makeProcessor();
  proc.writeRing(0, 'a');
  proc.queuePass(0, 'a');
  proc.writeRing(0, 'b');
  proc.queuePass(0, 'b');
  proc._flushPresent({});
  assert.deepEqual(reads, [false, true]);
});

test('submit split with nothing queued does not submit', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc } = makeProcessor();
  dispatch.dispatchPacket(proc, OPCODE_SUBMIT_SPLIT, new DataView(new ArrayBuffer(8)), 8, 0);
  assert.equal(proc.flushes.length, 0);
  assert.equal(dispatch._submitSplits, 1);
  assert.equal(dispatch._submitSplitFlushes, 0);
});

test('submit split is ignored while the device recovers', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc } = makeProcessor();
  proc._deviceRecovering = true;
  proc.queuePass(0, 'a');
  dispatch.dispatchPacket(proc, OPCODE_SUBMIT_SPLIT, new DataView(new ArrayBuffer(8)), 8, 0);
  assert.equal(proc.flushes.length, 0);
  assert.equal(proc._passCommands.length, 1);
});
