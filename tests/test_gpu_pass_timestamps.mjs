import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  resolveSlowPassMs,
  requiredFeaturesFor,
  installIfEnabled,
  GpuPassTimestamps,
} = require('../web/workers/gpu_pass_timestamps.js');

// Mock GPU: encoders record ops, queue.submit runs them in order. A pass with timestampWrites writes
// begin/end from `durationsNs` (one entry per executed pass, in execution order).
function createMockDevice({ features = ['timestamp-query'], durationsNs = [] } = {}) {
  let clock = 1_000_000n;
  const submits = [];
  let lostResolve;
  const device = {
    features: new Set(features),
    lost: new Promise((resolve) => {
      lostResolve = resolve;
    }),
    createQuerySet: ({ count }) => ({ values: new BigUint64Array(count), destroy() {} }),
    createBuffer: ({ size }) => {
      const bytes = new ArrayBuffer(size);
      return {
        bytes,
        mapAsync: () => Promise.resolve(),
        getMappedRange: (off, len) => bytes.slice(off, off + len),
        unmap() {},
        destroy() {},
      };
    },
    createCommandEncoder: () => {
      const ops = [];
      const passEncoder = (desc) => {
        ops.push({ kind: 'pass', writes: desc && desc.timestampWrites });
        return {
          setPipeline() {},
          dispatchWorkgroups() {},
          dispatchWorkgroupsIndirect() {},
          draw() {},
          end() {},
        };
      };
      return {
        beginComputePass: passEncoder,
        beginRenderPass: passEncoder,
        resolveQuerySet: (qs, first, count, dst, off) => ops.push({ kind: 'resolve', qs, first, count, dst, off }),
        copyBufferToBuffer: (src, so, dst, dOff, size) => ops.push({ kind: 'copy', src, so, dst, dOff, size }),
        finish: () => ({ ops }),
      };
    },
    queue: {
      submit(list) {
        submits.push(list);
        for (const cb of list) {
          for (const op of cb.ops) {
            if (op.kind === 'pass' && op.writes) {
              const d = BigInt(durationsNs.length > 0 ? durationsNs.shift() : 1000);
              op.writes.querySet.values[op.writes.beginningOfPassWriteIndex] = clock;
              clock += d;
              op.writes.querySet.values[op.writes.endOfPassWriteIndex] = clock;
              clock += 1000n;
            } else if (op.kind === 'resolve') {
              const src = op.qs.values.subarray(op.first, op.first + op.count);
              new BigUint64Array(op.dst.bytes, op.off, op.count).set(src);
            } else if (op.kind === 'copy') {
              new Uint8Array(op.dst.bytes, op.dOff, op.size).set(new Uint8Array(op.src.bytes, op.so, op.size));
            }
          }
        }
      },
    },
  };
  return { device, submits, lose: (info) => lostResolve(info) };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

test('gpu_pass_timestamps: option parsing and feature request', () => {
  assert.equal(resolveSlowPassMs(undefined), 0);
  assert.equal(resolveSlowPassMs(0), 0);
  assert.equal(resolveSlowPassMs(1), 100);
  assert.equal(resolveSlowPassMs(true), 100);
  assert.equal(resolveSlowPassMs('250'), 250);
  assert.deepEqual(requiredFeaturesFor(null), []);
  assert.deepEqual(requiredFeaturesFor(50), ['timestamp-query']);
});

test('gpu_pass_timestamps: stays off without timestamp-query', () => {
  const { device } = createMockDevice({ features: [] });
  const create = device.createCommandEncoder;
  assert.equal(installIfEnabled(device, null, 100), null);
  assert.equal(device.createCommandEncoder, create);
});

test('gpu_pass_timestamps: times each pass on the GPU clock and names the slow one', async () => {
  const { device, submits } = createMockDevice({ durationsNs: [2_000_000, 750_000_000] });
  const pipeA = {};
  const pipeB = {};
  const processor = { computePipelines: new Map([[41, pipeA], [42, pipeB]]), pipelines: new Map() };
  const lines = [];
  const pt = new GpuPassTimestamps({ slowPassMs: 500, log: (l) => lines.push(l), summaryMs: 0 });
  assert.equal(pt.install(device, processor), true);

  const enc = device.createCommandEncoder();
  const p1 = enc.beginComputePass({});
  p1.setPipeline(pipeA);
  p1.dispatchWorkgroups(4, 2, 1);
  p1.end();
  const p2 = enc.beginComputePass({});
  p2.setPipeline(pipeB);
  p2.dispatchWorkgroups(124);
  p2.dispatchWorkgroupsIndirect({}, 0);
  p2.end();
  device.queue.submit([enc.finish()]);
  assert.equal(submits[0].length, 2, 'resolve command buffer appended to the same submit');
  await settle();
  await settle();

  assert.equal(pt.timedPasses, 2);
  assert.equal(pt.slowPasses, 1);
  assert.equal(Math.round(pt.maxPassMs), 750);
  const slow = lines.filter((l) => l.startsWith('[gpu_pass_time_slow] '));
  assert.equal(slow.length, 1);
  const rec = JSON.parse(slow[0].slice('[gpu_pass_time_slow] '.length));
  assert.equal(rec.k, 'c');
  assert.deepEqual(rec.p, [42]);
  assert.equal(rec.nDisp, 2);
  assert.equal(rec.nInd, 1);
  assert.equal(rec.wg, 124);
  assert.equal(rec.ms, 750);
  // Buckets: 2 ms -> [1, 10), 750 ms -> [500, 1000).
  assert.equal(pt.hist[1], 1);
  assert.equal(pt.hist[6], 1);
});

test('gpu_pass_timestamps: a slot is resolved by the submit of its own encoder only', async () => {
  const { device, submits } = createMockDevice({ durationsNs: [3_000_000, 5_000_000] });
  const pt = new GpuPassTimestamps({ slowPassMs: 100, log: () => {}, summaryMs: 0 });
  pt.install(device, null);

  const late = device.createCommandEncoder();
  late.beginComputePass({}).end();
  const early = device.createCommandEncoder();
  early.beginRenderPass({}).end();
  device.queue.submit([early.finish()]);
  await settle();
  await settle();
  assert.equal(pt.timedPasses, 1);
  assert.equal(pt.invalidPasses, 0);
  assert.equal(pt._recent[0].k, 'r');

  device.queue.submit([late.finish()]);
  await settle();
  await settle();
  assert.equal(pt.timedPasses, 2);
  assert.equal(pt._recent[1].k, 'c');
  // Plain submits without timed passes are passed through untouched.
  const plain = device.createCommandEncoder();
  const cb = plain.finish();
  device.queue.submit([cb]);
  assert.deepEqual(submits[2], [cb]);
});

test('gpu_pass_timestamps: passes with their own timestampWrites are left alone', () => {
  const { device } = createMockDevice();
  const pt = new GpuPassTimestamps({ log: () => {} });
  pt.install(device, null);
  const enc = device.createCommandEncoder();
  const own = { querySet: {}, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
  enc.beginRenderPass({ timestampWrites: own }).end();
  assert.equal(enc.finish().ops[0].writes, own);
  assert.equal(pt.untimedPasses, 0);
});

test('gpu_pass_timestamps: device loss logs the histogram and the last timed passes', async () => {
  const { device, lose } = createMockDevice({ durationsNs: [40_000_000] });
  const lines = [];
  const pt = new GpuPassTimestamps({ log: (l) => lines.push(l), summaryMs: 0 });
  pt.install(device, null);
  const enc = device.createCommandEncoder();
  enc.beginComputePass({}).end();
  device.queue.submit([enc.finish()]);
  await settle();
  await settle();
  lose({ reason: 'unknown', message: 'DXGI_ERROR_DEVICE_HUNG' });
  await settle();
  const dump = lines.find((l) => l.startsWith('[gpu_pass_time] '));
  assert.ok(dump);
  const body = JSON.parse(dump.slice('[gpu_pass_time] '.length));
  assert.equal(body.reason, 'DXGI_ERROR_DEVICE_HUNG');
  assert.equal(body.timed, 1);
  assert.equal(body.recent.length, 1);
  assert.equal(body.recent[0].ms, 40);
  assert.equal(body.top[0].ms, 40);
});
