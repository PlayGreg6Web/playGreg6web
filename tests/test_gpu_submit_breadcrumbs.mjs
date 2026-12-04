// Opt-in GPU submit breadcrumbs (#2419): web/workers/gpu_submit_breadcrumbs.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  DEFAULT_DISPATCHES_PER_SUBMIT,
  resolveDispatchesPerSubmit,
  GpuSubmitBreadcrumbs,
} = require('../web/workers/gpu_submit_breadcrumbs.js');

const tick = () => new Promise((resolve) => setImmediate(resolve));

function createDevice() {
  const pendingDone = [];
  let loseDevice = null;
  const queue = {
    submitted: 0,
    submit() {
      this.submitted += 1;
    },
    onSubmittedWorkDone() {
      return new Promise((resolve) => pendingDone.push(resolve));
    },
  };
  return {
    queue,
    lost: new Promise((resolve) => {
      loseDevice = resolve;
    }),
    completeNext: () => pendingDone.shift()(),
    lose: (message) => loseDevice({ reason: 'unknown', message }),
  };
}

test('resolveDispatchesPerSubmit: off by default, 1/true = default, N clamped', () => {
  assert.equal(resolveDispatchesPerSubmit(undefined), 0);
  assert.equal(resolveDispatchesPerSubmit(false), 0);
  assert.equal(resolveDispatchesPerSubmit(0), 0);
  assert.equal(resolveDispatchesPerSubmit(true), DEFAULT_DISPATCHES_PER_SUBMIT);
  assert.equal(resolveDispatchesPerSubmit(1), DEFAULT_DISPATCHES_PER_SUBMIT);
  assert.equal(resolveDispatchesPerSubmit('4'), 4);
  assert.equal(resolveDispatchesPerSubmit(500), 64);
});

test('device loss names the first unfinished submit, its shader hash, dispatch size and dummy bindings', async () => {
  const device = createDevice();
  let now = 0;
  const lines = [];
  const processor = {
    _boundBindGroups: new Map([[0, { bindGroupId: 7 }], [1, { bindGroupId: 9 }]]),
    _diagnosticsTracker: {
      _computePipelines: new Map([
        [11, { csHash: '0x1111111111111111' }],
        [12, { csHash: '0x2cda9016dd50a898' }],
      ]),
      _renderPipelines: new Map([[21, { vsHash: '0xaaaa', fsHash: '0xbbbb' }]]),
      getBindGroupFlags: (id) => (id === 9 ? 1 : 0),
    },
  };
  const bc = new GpuSubmitBreadcrumbs({ dispatchesPerSubmit: 4, now: () => now, log: (l) => lines.push(l) });
  assert.equal(bc.install(device, processor), true);
  assert.equal(processor._gpuBreadcrumbs, bc);
  assert.equal(processor._submitChunkMaxDispatches, 4);

  // Submit 1: a finished pass chunk (draws). Submit 2: an upload submit from elsewhere (no notes).
  bc.noteDraw(21);
  bc.noteDraw(21);
  bc.markPassSubmit('chunk');
  device.queue.submit([]);
  device.queue.submit([]);
  // Submit 3: the hanging dispatch.
  bc.noteDispatch(processor, 11, { type: 'dispatchCompute', workgroupX: 2, workgroupY: 1, workgroupZ: 1 });
  bc.noteDispatch(processor, 12, { type: 'dispatchIndirect', bufferId: 33, offset: 16 });
  bc.markPassSubmit('present');
  device.queue.submit([]);
  assert.equal(device.queue.submitted, 3);

  now = 10;
  device.completeNext();
  device.completeNext();
  await tick();
  now = 2500;
  device.lose('DXGI_ERROR_DEVICE_HUNG');
  await tick();

  assert.equal(lines.length, 1);
  assert.match(lines[0], /^\[gpu_breadcrumbs\] /);
  const dump = JSON.parse(lines[0].slice('[gpu_breadcrumbs] '.length));
  assert.equal(dump.submits, 3);
  assert.equal(dump.lastDoneSeq, 2);
  assert.equal(dump.notDone, 1);
  assert.equal(dump.reason, 'DXGI_ERROR_DEVICE_HUNG');
  const [hung] = dump.inflight;
  assert.equal(hung.seq, 3);
  assert.equal(hung.tag, 'present');
  assert.equal(hung.nDisp, 2);
  assert.deepEqual(hung.disp[0], { p: 11, wg: [2, 1, 1], bg: [7, [9, 1], 0, 0] });
  assert.deepEqual(hung.disp[1].ind, [33, 16]);
  assert.deepEqual(dump.pipelines['12'], { cs: '0x2cda9016dd50a898' });
  assert.deepEqual(dump.doneBefore.map((r) => r.tag), ['chunk', 'other']);
  assert.deepEqual(dump.doneBefore[0].draws, [[21, 2]]);
  assert.deepEqual(dump.pipelines['21'], { vs: '0xaaaa', fs: '0xbbbb' });
});

test('unfinished submits are kept past the ring size so the first one is still named', async () => {
  const device = createDevice();
  const lines = [];
  let now = 0;
  const bc = new GpuSubmitBreadcrumbs({ ringSize: 4, now: () => now, log: (l) => lines.push(l) });
  bc.install(device, {});
  for (let i = 0; i < 10; i += 1) device.queue.submit([]);
  device.completeNext();
  await tick();
  now = 3000;
  device.lose('hung');
  await tick();
  const dump = JSON.parse(lines[0].slice('[gpu_breadcrumbs] '.length));
  assert.equal(dump.evictedNotDone, 0);
  assert.equal(dump.inflight[0].seq, 2);
  assert.equal(dump.notDone, 9);
  assert.deepEqual(dump.doneBefore.map((r) => r.seq), [1]);
});

test('indirect dispatch arguments are read back from a copy submitted ahead of the dispatch', async () => {
  const device = createDevice();
  const created = [];
  device.createBuffer = (desc) => {
    const buf = {
      desc,
      destroyed: false,
      mapAsync: () => Promise.resolve(),
      getMappedRange: () => new Uint32Array([65535, 4, 1, 0]).buffer,
      unmap() {},
      destroy() {
        this.destroyed = true;
      },
    };
    created.push(buf);
    return buf;
  };
  const lines = [];
  let now = 0;
  const bc = new GpuSubmitBreadcrumbs({ now: () => now, log: (l) => lines.push(l) });
  bc.install(device, {});
  const copies = [];
  const encoder = { copyBufferToBuffer: (...a) => copies.push(a) };
  const indirect = { usage: 0x0100 | 0x0080 | 0x0004 };

  assert.equal(bc.canCaptureIndirectArgs({ usage: 0x0100 | 0x0008 }), false);  // no COPY_SRC
  assert.equal(bc.captureIndirectArgs(encoder, indirect, 200704), true);
  assert.equal(bc.canCaptureIndirectArgs(indirect), false);  // one capture in flight per dispatch
  assert.equal(copies.length, 1);
  assert.equal(copies[0][1], 200704);
  assert.equal(copies[0][4], 12);
  bc.markPassSubmit('chunk');
  device.queue.submit([]);  // the copy's own submit
  bc.noteDispatch(null, 5, { type: 'dispatchIndirect', bufferId: 323078, offset: 200704 });
  bc.markPassSubmit('chunk');
  device.queue.submit([]);  // the dispatch's submit, which hangs
  await tick();
  assert.equal(created[0].destroyed, true);
  assert.equal(bc.canCaptureIndirectArgs(indirect), true);

  device.completeNext();
  await tick();
  now = 3000;
  device.lose('hung');
  await tick();
  const dump = JSON.parse(lines[0].slice('[gpu_breadcrumbs] '.length));
  assert.equal(dump.inflight[0].seq, 2);
  assert.deepEqual(dump.inflight[0].disp[0].ind, [323078, 200704]);
  assert.deepEqual(dump.inflight[0].disp[0].args, [65535, 4, 1]);
  assert.equal(dump.argCapturesDropped, 1);
});

test('a submit that keeps the GPU busy past slowSubmitMs is logged without a device loss', async () => {
  const device = createDevice();
  let now = 0;
  const lines = [];
  const processor = {
    _diagnosticsTracker: { _computePipelines: new Map([[11, { csHash: '0x1111' }]]), _renderPipelines: new Map() },
  };
  const bc = new GpuSubmitBreadcrumbs({ dispatchesPerSubmit: 4, now: () => now, log: (l) => lines.push(l) });
  bc.install(device, processor);

  bc.noteDispatch(processor, 11, { type: 'dispatchCompute', workgroupX: 65535, workgroupY: 4, workgroupZ: 1 });
  bc.markPassSubmit('chunk');
  device.queue.submit([]);  // t=0
  now = 100;
  device.queue.submit([]);  // t=100, queued behind the first
  now = 200;
  device.completeNext();  // first: 200 ms of GPU time, not slow
  await tick();
  now = 1400;
  device.completeNext();  // second: 1400 - max(100, 200) = 1200 ms
  await tick();
  assert.equal(lines.length, 1, lines.join('\n'));
  assert.ok(lines[0].startsWith('[gpu_breadcrumbs_slow] '), lines[0]);
  const slow = JSON.parse(lines[0].slice('[gpu_breadcrumbs_slow] '.length));
  assert.equal(slow.submit.seq, 2);
  assert.equal(slow.submit.gpuMs, 1200);
  assert.equal(bc.slowSubmits, 1);

  // Slow submits carry their dispatch notes and shader hashes.
  bc.noteDispatch(processor, 11, { type: 'dispatchCompute', workgroupX: 65535, workgroupY: 4, workgroupZ: 1 });
  bc.markPassSubmit('chunk');
  device.queue.submit([]);
  now = 3000;
  device.completeNext();
  await tick();
  const second = JSON.parse(lines[1].slice('[gpu_breadcrumbs_slow] '.length));
  assert.deepEqual(second.submit.disp[0].wg, [65535, 4, 1]);
  assert.deepEqual(second.pipelines, { 11: { cs: '0x1111' } });
  assert.equal(Math.round(bc.maxSlowSubmitMs), 1600);
});
