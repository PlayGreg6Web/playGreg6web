import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { GpuPassTimestamps } = require('../web/workers/gpu_pass_timestamps.js');

// Mock GPU: passes record their calls; queue.submit runs encoder ops in order. A pass with timestampWrites
// takes the next duration from `durationsNs`; copies move bytes between mock buffers.
function createMockDevice(durationsNs) {
  let clock = 1_000_000n;
  const passes = [];
  const mkBuffer = (size, usage = 0) => {
    const bytes = new ArrayBuffer(size);
    return { bytes, usage, mapAsync: () => Promise.resolve(), getMappedRange: (off, len) => bytes.slice(off, off + len), unmap() {}, destroy() {} };
  };
  const device = {
    features: new Set(['timestamp-query']),
    lost: new Promise(() => {}),
    createQuerySet: ({ count }) => ({ values: new BigUint64Array(count), destroy() {} }),
    createBuffer: ({ size, usage }) => mkBuffer(size, usage),
    createCommandEncoder: () => {
      const ops = [];
      const begin = (desc) => {
        const op = { kind: 'pass', writes: desc && desc.timestampWrites, calls: [], ended: false };
        ops.push(op);
        passes.push(op);
        const rec = (name) => (...args) => {
          assert.equal(op.ended, false, `${name} on an ended pass`);
          op.calls.push([name, ...args]);
        };
        const pass = {};
        for (const name of ['setPipeline', 'setBindGroup', 'dispatchWorkgroups', 'dispatchWorkgroupsIndirect', 'pushDebugGroup', 'popDebugGroup', 'insertDebugMarker']) pass[name] = rec(name);
        pass.end = () => {
          op.ended = true;
        };
        return pass;
      };
      return {
        beginComputePass: begin,
        beginRenderPass: begin,
        resolveQuerySet: (qs, first, count, dst, off) => ops.push({ kind: 'resolve', qs, first, count, dst, off }),
        copyBufferToBuffer: (src, so, dst, dOff, size) => ops.push({ kind: 'copy', src, so, dst, dOff, size }),
        finish: () => ({ ops }),
      };
    },
    queue: {
      submit(list) {
        for (const cb of list) {
          for (const op of cb.ops) {
            if (op.kind === 'pass' && op.writes) {
              const d = BigInt(durationsNs.length > 0 ? durationsNs.shift() : 1000);
              op.writes.querySet.values[op.writes.beginningOfPassWriteIndex] = clock;
              clock += d;
              op.writes.querySet.values[op.writes.endOfPassWriteIndex] = clock;
              clock += 1000n;
            } else if (op.kind === 'resolve') {
              new BigUint64Array(op.dst.bytes, op.off, op.count).set(op.qs.values.subarray(op.first, op.first + op.count));
            } else if (op.kind === 'copy') {
              new Uint8Array(op.dst.bytes, op.dOff, op.size).set(new Uint8Array(op.src.bytes, op.so, op.size));
            }
          }
        }
      },
    },
  };
  return { device, passes, mkBuffer };
}

const settle = async () => {
  for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
};

function setup(durationsNs, splitArmed = true) {
  const { device, passes, mkBuffer } = createMockDevice(durationsNs);
  const pipeA = {};
  const pipeB = {};
  const processor = {
    computePipelines: new Map([[7, pipeA], [9, pipeB]]),
    pipelines: new Map(),
    _computePipelineMeta: new Map([[7, { csShaderId: 70 }], [9, { csShaderId: 90 }]]),
    _boundBindGroups: new Map([[0, { bindGroupId: 5 }]]),
    _diagnosticsTracker: { getBindGroupFlags: (id) => (id === 5 ? 1 : 0) },
  };
  const lines = [];
  const pt = new GpuPassTimestamps({ slowPassMs: 500, log: (l) => lines.push(l), summaryMs: 0, split: true, splitArmed });
  assert.equal(pt.install(device, processor), true);
  return { device, passes, mkBuffer, pipeA, pipeB, lines, pt };
}

test('gpu_pass_dispatch_split: an indirect-first pass is timed per dispatch with state and args', async () => {
  const { device, passes, mkBuffer, pipeA, pipeB, lines, pt } = setup([1000, 900_000_000, 3_000_000]);
  const args = mkBuffer(64, 0x0004 | 0x0100);
  new Uint32Array(args.bytes, 16, 3).set([65280, 1, 1]);
  const offsets = new Uint32Array([256]);

  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass({ label: 'x' });
  pass.pushDebugGroup('g');
  pass.setPipeline(pipeA);
  pass.setBindGroup(0, 'bg0', offsets);
  offsets[0] = 999;  // the caller reuses its scratch array: the replay must keep the copy
  pass.dispatchWorkgroupsIndirect(args, 16);
  pass.setPipeline(pipeB);
  pass.dispatchWorkgroups(10, 6, 68);
  pass.popDebugGroup();
  pass.end();
  device.queue.submit([enc.finish()]);
  await settle();

  assert.equal(passes.length, 3, 'state-only first pass + one pass per dispatch');
  assert.ok(passes.every((p) => p.ended));
  assert.deepEqual(passes[0].calls.map((c) => c[0]), ['pushDebugGroup', 'setPipeline', 'setBindGroup', 'popDebugGroup']);
  assert.deepEqual(passes[1].calls.map((c) => c[0]), ['setPipeline', 'setBindGroup', 'pushDebugGroup', 'dispatchWorkgroupsIndirect', 'setPipeline', 'popDebugGroup']);
  assert.deepEqual(passes[1].calls[1][3], new Uint32Array([256]));
  assert.deepEqual(passes[2].calls.map((c) => c[0]), ['setPipeline', 'setBindGroup', 'pushDebugGroup', 'dispatchWorkgroups', 'popDebugGroup']);
  assert.equal(passes[2].calls[0][1], pipeB);

  const logs = lines.filter((l) => l.startsWith('[gpu_dispatch_time] ')).map((l) => JSON.parse(l.slice(20)));
  assert.equal(logs.length, 1);
  const [d0, d1] = logs[0].d;
  assert.deepEqual([d0.p, d0.cs, d0.ind, d0.args, d0.ms, d0.bg[0]], [7, 70, 1, [65280, 1, 1], 900, [5, 1]]);
  assert.deepEqual([d1.p, d1.cs, d1.g, d1.ms], [9, 90, [10, 6, 68], 3]);
  assert.equal(logs[0].ms, 903);
  // The split pass counts once in the pass stats; the state-only pass is dropped.
  assert.equal(pt.timedPasses, 1);
  assert.equal(pt.slowPasses, 1);
  const s = pt.summary().split;
  assert.equal(s.splitPasses, 1);
  assert.equal(s.perPipeline[0].p, 7);
  assert.equal(s.perPipeline[0].maxWg, 65280);
});

test('gpu_pass_dispatch_split: unarmed until a slow indirect pass, then split at the first indirect dispatch', async () => {
  const { device, passes, pipeA, pipeB, lines, pt } = setup([600_000_000, 1000, 700_000_000], false);
  const buf = { usage: 0x0100 };  // no COPY_SRC: args are not copied
  const run = () => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass({});
    pass.setPipeline(pipeB);
    pass.dispatchWorkgroups(4);
    pass.dispatchWorkgroups(10, 6, 68);
    pass.setPipeline(pipeA);
    pass.dispatchWorkgroupsIndirect(buf, 0);
    pass.end();
    device.queue.submit([enc.finish()]);
  };
  run();
  await settle();
  assert.equal(passes.length, 1, 'not split before arming');
  assert.equal(pt.summary().split.armed, true);
  run();
  await settle();
  assert.equal(passes.length, 3, 'armed: direct prefix + the indirect dispatch');
  assert.deepEqual(passes[1].calls.map((c) => c[0]), ['setPipeline', 'dispatchWorkgroups', 'dispatchWorkgroups', 'setPipeline']);
  assert.deepEqual(passes[2].calls.map((c) => c[0]), ['setPipeline', 'dispatchWorkgroupsIndirect']);
  const log = JSON.parse(lines.find((l) => l.startsWith('[gpu_dispatch_time] ')).slice(20));
  assert.deepEqual(log.d.map((d) => [d.p, d.pre, d.ind, d.ms]), [[9, 2, undefined, 0.001], [7, undefined, 1, 700]]);
  assert.equal(log.d[1].args, undefined);
  assert.equal(pt.timedPasses, 2);
  assert.equal(pt.slowPasses, 2);
});
