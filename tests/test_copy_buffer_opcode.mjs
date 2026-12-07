// #2419: kGpuOpcodeCopyBuffer (57) is one copyBufferToBuffer in stream order; a run of copies ends
// (and for compute reopens) the open pass once (web/workers/wgpu_pass_buffer_copy_ops.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');
const { OPCODE_COPY_BUFFER, COPY_BUFFER_PAYLOAD_BYTES } = require('../web/workers/wgpu_pass_buffer_copy_ops.js');

const COPY_SRC = 0x4;
const COPY_DST = 0x8;

function payload(dst, src, dstOffset, srcOffset, size) {
  const view = new DataView(new ArrayBuffer(8 + COPY_BUFFER_PAYLOAD_BYTES));
  const put64 = (off, v) => {
    view.setUint32(off, v % 0x100000000, true);
    view.setUint32(off + 4, Math.floor(v / 0x100000000), true);
  };
  view.setUint32(8, dst, true);
  view.setUint32(12, src, true);
  put64(16, dstOffset);
  put64(24, srcOffset);
  put64(32, size);
  return view;
}

function makeProcessor(buffers) {
  const errors = [];
  const copies = [];
  const encoder = {
    copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
      copies.push([src.name, srcOffset, dst.name, dstOffset, size]);
    },
  };
  const proc = {
    buffers: new Map(Object.entries(buffers).map(([id, b]) => [Number(id), b])),
    _bufferMeta: new Map(),
    _passCommands: [],
    _presentState: { encoder, activePass: null, activePassKind: null },
    ended: 0,
    _acquirePassCommand(type) {
      return { type, bufferId: 0, offset: 0, size: undefined, srcBufferId: 0, srcOffset: 0 };
    },
    _recordOpValidationError(op, err) {
      errors.push(`${op}: ${err}`);
    },
    _endPresentActivePass() {
      this.ended += 1;
      this._presentState.activePass = null;
      this._presentState.activePassKind = null;
    },
  };
  return { proc, errors, copies };
}

const buf = (name, size, usage = COPY_SRC | COPY_DST) => ({ name, size, usage });

test('a CopyBuffer packet queues one copyBuffer pass command with 64-bit offsets', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc } = makeProcessor({});
  const big = 5 * 0x100000000 + 256;
  dispatch.dispatchPacket(proc, OPCODE_COPY_BUFFER, payload(7, 9, big, 64, 1024), 8, COPY_BUFFER_PAYLOAD_BYTES);
  assert.equal(proc._passCommands.length, 1);
  const cmd = proc._passCommands[0];
  assert.deepEqual(
    [cmd.type, cmd.bufferId, cmd.srcBufferId, cmd.offset, cmd.srcOffset, cmd.size],
    ['copyBuffer', 7, 9, big, 64, 1024]
  );
  assert.equal(dispatch._copyBufferPackets, 1);
});

test('a truncated CopyBuffer packet is a validation error and queues nothing', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, errors } = makeProcessor({});
  dispatch.dispatchPacket(proc, OPCODE_COPY_BUFFER, payload(1, 2, 0, 0, 4), 8, 16);
  assert.equal(proc._passCommands.length, 0);
  assert.match(errors[0], /^CopyBuffer: truncated payload/);
});

test('a run of copies inside a compute pass reopens the pass once, copies in order', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, errors, copies } = makeProcessor({ 1: buf('a', 4096), 2: buf('b', 4096), 3: buf('c', 4096) });
  proc._presentState.activePass = {};
  proc._presentState.activePassKind = 'compute';
  let reopens = 0;
  dispatch._reopenComputePassAround = (p, rsExt, between) => {
    reopens += 1;
    assert.equal(between(p._presentState.encoder), true);
    return {};
  };
  for (const [dst, src, off] of [[2, 1, 0], [3, 1, 256]]) {
    dispatch.dispatchPacket(proc, OPCODE_COPY_BUFFER, payload(dst, src, off, off, 64), 8, COPY_BUFFER_PAYLOAD_BYTES);
  }
  proc._passCommands.push({ type: 'dispatchCompute' });
  const last = dispatch.encodeCopyBufferRun(proc, proc._passCommands, 0, null);
  assert.equal(last, 1);
  assert.equal(reopens, 1);
  assert.deepEqual(copies, [['a', 0, 'b', 0, 64], ['a', 256, 'c', 256, 64]]);
  assert.deepEqual(errors, []);
  assert.equal(dispatch._copyBufferRuns, 1);
  assert.equal(dispatch._copyBufferCopies, 2);
});

test('outside a compute pass the copy ends any open pass and goes on the encoder', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, copies } = makeProcessor({ 1: buf('a', 64), 2: buf('b', 64) });
  dispatch._reopenComputePassAround = () => assert.fail('no compute pass to reopen');
  proc._presentState.activePass = {};
  proc._presentState.activePassKind = 'render';
  const cmds = [{ type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 0, srcOffset: 0, size: 64 }];
  dispatch.encodeCopyBufferRun(proc, cmds, 0, null);
  assert.equal(proc.ended, 1);
  assert.deepEqual(copies, [['a', 0, 'b', 0, 64]]);
  proc.ended = 0;
  dispatch.encodeCopyBufferRun(proc, cmds, 0, null); // no pass open: nothing to end
  assert.equal(proc.ended, 0);
  assert.equal(copies.length, 2);
});

test('copies WebGPU would reject are skipped with a validation error', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, errors, copies } = makeProcessor({
    1: buf('a', 256),
    2: buf('b', 256),
    3: buf('nosrc', 256, COPY_DST),
    4: buf('nodst', 256, COPY_SRC),
    5: { name: 'gone', size: 256, usage: COPY_SRC | COPY_DST, destroyed: true },
  });
  const cases = [
    [2, 1, 0, 0, 256, null],
    [2, 2, 0, 128, 64, /one buffer/],
    [2, 3, 0, 0, 64, /lacks COPY_SRC/],
    [4, 1, 0, 0, 64, /lacks COPY_DST/],
    [2, 1, 0, 200, 64, /out of bounds/],
    [2, 1, 2, 0, 64, /multiples of 4/],
    [2, 5, 0, 0, 64, /unknown source/],
    [9, 1, 0, 0, 64, /unknown destination/],
  ];
  const cmds = cases.map(([dst, src, offset, srcOffset, size]) => ({
    type: 'copyBuffer', bufferId: dst, srcBufferId: src, offset, srcOffset, size,
  }));
  assert.equal(dispatch.encodeCopyBufferRun(proc, cmds, 0, null), cases.length - 1);
  assert.equal(copies.length, 1);
  assert.equal(errors.length, cases.length - 1);
  cases.slice(1).forEach(([, , , , , re], k) => assert.match(errors[k], re));
  assert.equal(dispatch._copyBufferErrors, cases.length - 1);
});

// The runtime does not send the compute pipeline or bind groups again after a run of copy packets
// (runtime/gpu/state_bridge.cpp prepare_ro_pack): the real reopen has to give the pass back its
// pipeline and every group, with the dynamic offsets, exactly as they were.
test('a copy run in a compute pass hands the reopened pass its pipeline and bind groups 0..3', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc, errors, copies } = makeProcessor({ 1: buf('a', 4096), 2: buf('b', 4096) });
  const log = [];
  const makePass = (name) => ({
    name,
    end: () => log.push(`${name}.end`),
  });
  const oldPass = makePass('old');
  const newPass = makePass('new');
  const pipeline = { label: 'stage' };
  const bgs = [{ label: 'g0' }, { label: 'g1' }, null, { label: 'g3' }];
  const dyn0 = [256];
  const ps = proc._presentState;
  Object.assign(ps, {
    activePass: oldPass,
    activePassKind: 'compute',
    activeComputePipeline: pipeline,
    activeComputePipelineId: 7,
    computePassHasPipeline: true,
    activeGroupBindGroups: bgs.slice(),
    activeGroupIds: [0, 0, 0, 0],
    activeGroupDescs: [null, null, null, null],
    activeGroupDynamicOffsets: [dyn0, null, null, null],
  });
  dispatch._computePassHasPipeline = true;
  ps.encoder.beginComputePass = () => {
    log.push('beginComputePass');
    return newPass;
  };
  const origCopy = ps.encoder.copyBufferToBuffer;
  ps.encoder.copyBufferToBuffer = (...args) => {
    log.push('copy');
    origCopy(...args);
  };
  Object.assign(proc, {
    computePipelines: new Map([[7, pipeline]]),
    _activePassState: { bindGroups: bgs.slice() },
    _resetActivePassState() {
      this._activePassState = { bindGroups: [null, null, null, null] };
    },
    _passSetPipeline: (pass, p) => log.push(`${pass.name}.setPipeline(${p.label})`),
    _passSetBindGroup: (pass, g, bg, dyn) => log.push(`${pass.name}.setBindGroup(${g},${bg.label},${dyn ? dyn.join('/') : '-'})`),
  });
  const cmds = [
    { type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 0, srcOffset: 0, size: 64 },
    { type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 64, srcOffset: 64, size: 64 },
  ];
  assert.equal(dispatch.encodeCopyBufferRun(proc, cmds, 0, null), 1);
  assert.deepEqual(log, [
    'old.end',
    'copy',
    'copy',
    'beginComputePass',
    'new.setPipeline(stage)',
    'new.setBindGroup(0,g0,256)',
    'new.setBindGroup(1,g1,-)',
    'new.setBindGroup(3,g3,-)',
  ]);
  assert.equal(copies.length, 2);
  assert.deepEqual(errors, []);
  assert.equal(ps.activeComputePipelineId, 7);
  assert.equal(ps.activeComputePipeline, pipeline);
  assert.equal(ps.computePassHasPipeline, true);
  assert.deepEqual(ps.activeGroupBindGroups, bgs);
  assert.equal(ps.activePass, newPass);
});
