// #2419: Unit & integration tests for zero-alloc encodeCopyBufferRun and lazy compute-pass
// reopen skipping when a CopyBuffer run is followed by BeginRenderPass, EndRenderPass, Present,
// or end-of-flush (while preserving full compute reopen for subsequent compute work).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');
const {
  OPCODE_COPY_BUFFER,
  COPY_BUFFER_PAYLOAD_BYTES,
  shouldSkipComputePassReopen,
} = require('../web/workers/wgpu_pass_buffer_copy_ops.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const USAGE_STORAGE = 0x80;
const USAGE_RENDER_ATTACHMENT = 0x10;

function encodePacket(opcode, payloadBytes, writePayload) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writePayload) writePayload(view, 8);
  return new Uint8Array(buf);
}

function copyBufferPacket(dst, src, dstOffset, srcOffset, size) {
  return encodePacket(OPCODE_COPY_BUFFER, COPY_BUFFER_PAYLOAD_BYTES, (v, o) => {
    v.setUint32(o, dst, true);
    v.setUint32(o + 4, src, true);
    v.setUint32(o + 8, dstOffset >>> 0, true);
    v.setUint32(o + 12, Math.floor(dstOffset / 0x100000000), true);
    v.setUint32(o + 16, srcOffset >>> 0, true);
    v.setUint32(o + 20, Math.floor(srcOffset / 0x100000000), true);
    v.setUint32(o + 24, size >>> 0, true);
    v.setUint32(o + 28, Math.floor(size / 0x100000000), true);
  });
}

function makeLightProcessor(buffers) {
  const log = [];
  const encoder = {
    copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
      log.push(`copy(${src.name}:${srcOffset}->${dst.name}:${dstOffset},${size})`);
    },
    beginComputePass() {
      log.push('beginComputePass');
      return { end: () => log.push('computePass.end') };
    },
  };
  const proc = {
    buffers: new Map(Object.entries(buffers).map(([k, v]) => [Number(k), v])),
    _bufferMeta: new Map(),
    _passCommands: [],
    _presentState: { encoder, activePass: null, activePassKind: null },
    _recordOpValidationError(op, err) {
      log.push(`error:${op}:${err}`);
    },
    _endPresentActivePass() {
      log.push('endPresentActivePass');
      if (this._presentState.activePass && this._presentState.activePass.end) {
        this._presentState.activePass.end();
      }
      this._presentState.activePass = null;
      this._presentState.activePassKind = null;
    },
  };
  return { proc, log };
}

test('shouldSkipComputePassReopen distinguishes render/end/present commands from compute work', () => {
  assert.equal(shouldSkipComputePassReopen(null, true), true);
  assert.equal(shouldSkipComputePassReopen(null, false), false);
  assert.equal(shouldSkipComputePassReopen({ type: 'renderState', _wgpuMeta: { kind: 'beginRenderPass' } }, false), true);
  assert.equal(shouldSkipComputePassReopen({ type: 'renderState', _wgpuMeta: { kind: 'endRenderPass' } }, false), true);
  assert.equal(shouldSkipComputePassReopen({ type: 'present' }, false), true);
  assert.equal(shouldSkipComputePassReopen({ type: 'readback' }, false), true);
  assert.equal(shouldSkipComputePassReopen({ type: 'setPipeline' }, false), true);
  assert.equal(shouldSkipComputePassReopen({ type: 'draw' }, false), true);

  // Compute work and bind-group updates must preserve full reopen behavior.
  assert.equal(shouldSkipComputePassReopen({ type: 'dispatchCompute' }, false), false);
  assert.equal(shouldSkipComputePassReopen({ type: 'dispatchIndirect' }, false), false);
  assert.equal(shouldSkipComputePassReopen({ type: 'setComputePipeline' }, false), false);
  assert.equal(shouldSkipComputePassReopen({ type: 'setBindGroup' }, false), false);
  assert.equal(shouldSkipComputePassReopen({ type: 'renderState', _wgpuMeta: { kind: 'setBindGroup2' } }, false), false);
});

test('encodeCopyBufferRun reuses one bound callback across runs (zero per-run closure allocation) and clears scratch on throw', () => {
  const dispatch = new WgpuPassDispatch();
  const { proc } = makeLightProcessor({
    1: { name: 'a', size: 1024, usage: COPY_SRC | COPY_DST },
    2: { name: 'b', size: 1024, usage: COPY_SRC | COPY_DST },
  });
  proc._presentState.activePass = { end() {} };
  proc._presentState.activePassKind = 'compute';

  const seenCallbacks = [];
  dispatch._reopenComputePassAround = (p, rsExt, cb) => {
    seenCallbacks.push(cb);
    cb(p._presentState.encoder);
    return p._presentState.activePass;
  };
  const cmds = [
    { type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 0, srcOffset: 0, size: 64 },
    { type: 'dispatchCompute' },
  ];
  dispatch.encodeCopyBufferRun(proc, cmds, 0, null);
  dispatch.encodeCopyBufferRun(proc, cmds, 0, null);
  assert.equal(seenCallbacks.length, 2);
  assert.strictEqual(seenCallbacks[0], seenCallbacks[1], 'callback function reference must be reused across runs');
  assert.equal(dispatch._copyRunProc, null, 'scratch processor ref cleared after run');
  assert.equal(dispatch._copyRunCmds, null, 'scratch cmds ref cleared after run');

  dispatch._reopenComputePassAround = () => { throw new Error('boom'); };
  assert.throws(() => dispatch.encodeCopyBufferRun(proc, cmds, 0, null), /boom/);
  assert.equal(dispatch._copyRunProc, null, 'scratch processor ref cleared in finally on throw');
  assert.equal(dispatch._copyRunCmds, null, 'scratch cmds ref cleared in finally on throw');
});

test('CopyBuffer run in compute pass skips reopening empty compute pass before BeginRenderPass, EndRenderPass, or end-of-flush', () => {
  for (const [label, nextCmd, endSkipsReopen] of [
    ['BeginRenderPass', { type: 'renderState', _wgpuMeta: { kind: 'beginRenderPass' } }, false],
    ['EndRenderPass', { type: 'renderState', _wgpuMeta: { kind: 'endRenderPass' } }, false],
    ['Present', { type: 'present' }, false],
    ['end-of-flush', null, true],
  ]) {
    const dispatch = new WgpuPassDispatch();
    const { proc, log } = makeLightProcessor({
      1: { name: 'src', size: 1024, usage: COPY_SRC | COPY_DST },
      2: { name: 'dst', size: 1024, usage: COPY_SRC | COPY_DST },
    });
    proc._presentState.activePass = { end: () => log.push('oldCompute.end') };
    proc._presentState.activePassKind = 'compute';
    dispatch._reopenComputePassAround = () => assert.fail(`${label}: must NOT reopen empty compute pass`);

    const cmds = [
      { type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 0, srcOffset: 0, size: 64 },
      { type: 'copyBuffer', bufferId: 2, srcBufferId: 1, offset: 64, srcOffset: 64, size: 64 },
    ];
    if (nextCmd) cmds.push(nextCmd);

    const last = dispatch.encodeCopyBufferRun(proc, cmds, 0, null, endSkipsReopen);
    assert.equal(last, 1, label);
    assert.deepEqual(log, [
      'endPresentActivePass',
      'oldCompute.end',
      'copy(src:0->dst:0,64)',
      'copy(src:64->dst:64,64)',
    ], label);
    assert.equal(proc._presentState.activePass, null, label);
    assert.equal(dispatch._copyBufferReopenSkips, 1, label);
  }
});

test('flushPresent integration: compute -> copyBuffer -> render/present opens 0 empty compute passes, while compute -> copyBuffer -> dispatch reopens once', () => {
  const events = [];
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256 },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc) { return { kind: 'GPUBuffer', size: desc.size, usage: desc.usage, destroyed: false }; },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture', width: desc.size?.width || 32, height: desc.size?.height || 32,
        depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, format: desc.format || 'bgra8unorm',
        dimension: '2d', usage: desc.usage || 0, destroyed: false,
        createView() { return { kind: 'GPUTextureView', texture: tex, format: tex.format }; },
      };
      return tex;
    },
    createComputePipeline(desc) { return { kind: 'GPUComputePipeline', desc, destroyed: false }; },
    createRenderPipeline(desc) { return { kind: 'GPURenderPipeline', desc, destroyed: false }; },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(src, so, dst, doff, sz) { events.push(`copy:${so}->${doff}:${sz}`); },
        beginComputePass() {
          events.push('beginComputePass');
          return {
            setPipeline() { events.push('cs.setPipeline'); },
            setBindGroup() { events.push('cs.setBindGroup'); },
            dispatchWorkgroups(x) { events.push(`cs.dispatch(${x})`); },
            end() { events.push('cs.end'); },
          };
        },
        beginRenderPass() {
          events.push('beginRenderPass');
          return {
            setPipeline() { events.push('rp.setPipeline'); },
            setBindGroup() {},
            draw(v) { events.push(`rp.draw(${v})`); },
            end() { events.push('rp.end'); },
          };
        },
        finish() { return { kind: 'GPUCommandBuffer' }; },
      };
    },
  };
  const swapTex = device.createTexture({ size: { width: 32, height: 32 }, format: 'bgra8unorm', usage: USAGE_RENDER_ATTACHMENT });
  const proc = new WgpuCommandProcessor(device, { getCurrentTexture: () => swapTex, canvas: { width: 32, height: 32 } }, {
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
    logger: null,
  });
  installRenderStatePackets(proc);
  proc.buffers.set(1, device.createBuffer({ size: 512, usage: COPY_SRC | COPY_DST | USAGE_STORAGE }));
  proc.buffers.set(2, device.createBuffer({ size: 512, usage: COPY_SRC | COPY_DST | USAGE_STORAGE }));
  proc.computePipelines.set(3, device.createComputePipeline({ label: 'c3' }));
  proc.pipelines.set(4, device.createRenderPipeline({ label: 'r4' }));
  proc._pipelineMeta.set(4, { colorFormats: ['bgra8unorm'], depthFormat: null, sampleCount: 1, expectsGroup0: false });

  // Frame 1: compute -> copyBuffer -> render draw -> present (NO empty compute pass after copy!).
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 3, true)));
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
  proc.executeCommandBuffer(copyBufferPacket(2, 1, 0, 0, 64));
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, 4, true)));
  proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.deepEqual(events, [
    'beginComputePass',
    'cs.setPipeline',
    'cs.dispatch(1)',
    'cs.end',
    'copy:0->0:64',
    'beginRenderPass',
    'rp.setPipeline',
    'rp.draw(3)',
    'rp.end',
  ]);

  // Frame 2: compute -> copyBuffer -> compute dispatch -> copyBuffer -> end-of-frame present
  events.length = 0;
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 3, true)));
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
  proc.executeCommandBuffer(copyBufferPacket(2, 1, 0, 0, 64));
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 2, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
  proc.executeCommandBuffer(copyBufferPacket(2, 1, 64, 64, 64));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  // First copy reopens compute pass for dispatch(2); trailing copy before Present skips empty reopen!
  assert.deepEqual(events, [
    'beginComputePass',
    'cs.setPipeline',
    'cs.dispatch(1)',
    'cs.end',
    'copy:0->0:64',
    'beginComputePass',
    'cs.setPipeline',
    'cs.dispatch(2)',
    'cs.end',
    'copy:64->64:64',
    'beginRenderPass',
    'rp.end',
  ]);
});
