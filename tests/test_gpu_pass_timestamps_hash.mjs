import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const api = require('../web/workers/gpu_pass_timestamps.js');
const {
  MAX_DISPATCHES_PER_PASS,
  MAX_SLOW_CANDIDATE_PIDS,
  installIfEnabled,
  GpuPassTimestamps,
} = api;

function createMockDevice({ durationsNs = [] } = {}) {
  let clock = 1_000_000n;
  const device = {
    features: new Set(['timestamp-query']),
    lost: new Promise(() => {}),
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
        return { setPipeline() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, draw() {}, end() {} };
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
  return { device };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const flush = async () => { await settle(); await settle(); };

test('backward compatibility: omitting resolvePipelineHash preserves existing slow-pass fields without h', async () => {
  const { device } = createMockDevice({ durationsNs: [2_000_000, 250_000_000] });
  const pipeA = {};
  const processor = { computePipelines: new Map([[41, pipeA]]), pipelines: new Map() };
  const lines = [];
  const pt = new GpuPassTimestamps({ slowPassMs: 100, log: (l) => lines.push(l), summaryMs: 0 });
  assert.equal(pt.install(device, processor), true);

  const enc = device.createCommandEncoder();
  const p1 = enc.beginComputePass({});
  p1.setPipeline(pipeA);
  p1.dispatchWorkgroups(2, 1, 1);
  p1.end();
  const p2 = enc.beginComputePass({});
  p2.setPipeline(pipeA);
  p2.dispatchWorkgroups(16, 4, 1);
  p2.end();
  device.queue.submit([enc.finish()]);
  await flush();

  const slow = lines.filter((l) => l.startsWith('[gpu_pass_time_slow] '));
  assert.equal(slow.length, 1);
  const rec = JSON.parse(slow[0].slice('[gpu_pass_time_slow] '.length));
  assert.equal(rec.k, 'c');
  assert.deepEqual(rec.p, [41]);
  assert.equal(rec.nDisp, 1);
  assert.equal(rec.nInd, 0);
  assert.equal(rec.wg, 64);
  assert.equal(rec.ms, 250);
  assert.equal('h' in rec, false, 'h omitted when no hash resolver or metadata is present');
  assert.equal('slowDispatches' in pt.summary(), false, 'slowDispatches omitted before any isolated sample');
  assert.equal(globalThis.PlayGta6GpuPassTimestamps, api, 'UMD classic-worker global is exported');
});

test('slow-pass telemetry includes csHash array (h) and bounded dispatches summary', async () => {
  const { device } = createMockDevice({ durationsNs: [639_000_000] });
  const p1Obj = {};
  const p2Obj = {};
  const processor = { computePipelines: new Map([[2259, p1Obj], [4707, p2Obj]]), pipelines: new Map() };
  const hashes = new Map([[2259, '0xaaaa1111'], [4707, '0xbbbb2222']]);
  const lines = [];
  const pt = new GpuPassTimestamps({
    slowPassMs: 100,
    log: (l) => lines.push(l),
    summaryMs: 0,
    resolvePipelineHash: (pid) => hashes.get(pid) || null,
  });
  pt.install(device, processor);

  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass({});
  pass.setPipeline(p1Obj);
  for (let i = 0; i < 20; i += 1) pass.dispatchWorkgroups(64, 64, 1);
  pass.setPipeline(p2Obj);
  pass.dispatchWorkgroupsIndirect({}, 0);
  pass.end();
  device.queue.submit([enc.finish()]);
  await flush();

  const rec = JSON.parse(lines[0].slice('[gpu_pass_time_slow] '.length));
  assert.deepEqual(rec.p, [2259, 4707]);
  assert.deepEqual(rec.h, ['0xaaaa1111', '0xbbbb2222']);
  assert.equal(rec.nDisp, 21);
  assert.equal(rec.nInd, 1);
  assert.equal(rec.wg, 4096);
  assert.equal(rec.dispatches.length, MAX_DISPATCHES_PER_PASS, 'dispatches capped at 16 entries');
  assert.deepEqual(rec.dispatches[0], { pid: 2259, h: '0xaaaa1111', x: 64, y: 64, z: 1, ind: false });

  // Also verify direct + indirect dispatch entries when under cap, plus processor metadata fallback.
  const { device: dev2 } = createMockDevice({ durationsNs: [150_000_000] });
  const lines2 = [];
  const proc2 = {
    computePipelines: new Map([[10, p1Obj], [11, p2Obj]]),
    _computePipelineMeta: new Map([[10, { csShaderId: 500 }]]),
    shaderModules: new Map([[500, { resolvedHash: '0xcafe0010' }]]),
    _resolveShaderHashForPipeline: (pid, kind) => (kind === 'compute' && pid === 11 ? 0xcafe0011n : 0n),
  };
  const pt2 = installIfEnabled(dev2, proc2, 100, { log: (l) => lines2.push(l), summaryMs: 0 });
  const enc2 = dev2.createCommandEncoder();
  const cp = enc2.beginComputePass({});
  cp.setPipeline(p1Obj);
  cp.dispatchWorkgroups(8, 4, 2);
  cp.setPipeline(p2Obj);
  cp.dispatchWorkgroupsIndirect({}, 64);
  cp.end();
  dev2.queue.submit([enc2.finish()]);
  await flush();

  const rec2 = JSON.parse(lines2[0].slice('[gpu_pass_time_slow] '.length));
  assert.deepEqual(rec2.h, ['0xcafe0010', '0xcafe0011']);
  assert.deepEqual(rec2.dispatches, [
    { pid: 10, h: '0xcafe0010', x: 8, y: 4, z: 2, ind: false },
    { pid: 11, h: '0xcafe0011', x: 0, y: 0, z: 0, ind: true },
  ]);
  assert.equal(pt2.resolvePipelineHash(10, 'c'), '0xcafe0010');
});

test('auto-isolation marks slow candidates, exhausts bounded budget, and aggregates summary', async () => {
  const durationsNs = [
    639_000_000, // Frame 1 batched slow pass (2259 + 4707)
    200_000,     // Frame 2 isolated 2259 (0.2 ms)
    465_000_000, // Frame 2 isolated 4707 (465 ms)
    300_000,     // Frame 3 isolated 2259 (0.3 ms) -> budget exhausted
    475_000_000, // Frame 3 isolated 4707 (475 ms, indirect) -> budget exhausted
    650_000_000, // Frame 4 batched slow pass -> must NOT re-arm exhausted PIDs
  ];
  const { device } = createMockDevice({ durationsNs });
  const pipeFast = {};
  const pipeSlow = {};
  const processor = { computePipelines: new Map([[2259, pipeFast], [4707, pipeSlow]]), pipelines: new Map() };
  const hashes = new Map([[2259, '0x1111'], [4707, '0x2222']]);
  const pt = new GpuPassTimestamps({
    slowPassMs: 100,
    log: () => {},
    summaryMs: 0,
    samplesPerCandidate: 2,
    maxIsolatedSamples: 32,
    resolvePipelineHash: (pid) => hashes.get(pid) || null,
  });
  pt.install(device, processor);

  assert.equal(pt.shouldIsolateComputePipeline(2259), false);
  assert.equal(pt.shouldIsolateDispatch(4707), false);

  // Frame 1: batched slow pass
  let enc = device.createCommandEncoder();
  let p = enc.beginComputePass({});
  p.setPipeline(pipeFast); p.dispatchWorkgroups(8, 8, 1);
  p.setPipeline(pipeSlow); p.dispatchWorkgroups(64, 64, 1);
  p.end();
  device.queue.submit([enc.finish()]);
  await flush();

  assert.equal(pt.shouldIsolateComputePipeline(2259), true);
  assert.equal(pt.shouldIsolateDispatch(4707), true);
  assert.equal(pt.shouldIsolateComputePipeline(9999), false);

  // Frame 2 & 3: two isolated samples each
  for (let sample = 0; sample < 2; sample += 1) {
    enc = device.createCommandEncoder();
    const a = enc.beginComputePass({});
    a.setPipeline(pipeFast); a.dispatchWorkgroups(8, 8, 1); a.end();
    const b = enc.beginComputePass({});
    b.setPipeline(pipeSlow);
    if (sample === 0) b.dispatchWorkgroups(64, 64, 1);
    else b.dispatchWorkgroupsIndirect({}, 0);
    b.end();
    device.queue.submit([enc.finish()]);
    await flush();
  }

  // Budget exhausted: zero steady-state pass splitting
  assert.equal(pt.shouldIsolateComputePipeline(2259), false);
  assert.equal(pt.shouldIsolateComputePipeline(4707), false);

  // Frame 4: another slow batched pass must NOT re-arm exhausted candidates
  enc = device.createCommandEncoder();
  p = enc.beginComputePass({});
  p.setPipeline(pipeFast); p.dispatchWorkgroups(8, 8, 1);
  p.setPipeline(pipeSlow); p.dispatchWorkgroups(64, 64, 1);
  p.end();
  device.queue.submit([enc.finish()]);
  await flush();
  assert.equal(pt.shouldIsolateComputePipeline(2259), false);
  assert.equal(pt.shouldIsolateComputePipeline(4707), false);

  const summary = pt.getSlowDispatchSummary();
  assert.equal(summary.totalIsolatedSamples, 4);
  assert.equal(summary.activeCandidates, 0);
  assert.equal(summary.byPipeline.length, 2);
  assert.equal(summary.byPipeline[0].pid, 4707);
  assert.equal(summary.byPipeline[0].h, '0x2222');
  assert.equal(summary.byPipeline[0].count, 2);
  assert.equal(summary.byPipeline[0].maxMs, 475);
  assert.equal(summary.byPipeline[0].totalMs, 940);
  assert.deepEqual(summary.byPipeline[0].lastGrid, { x: 0, y: 0, z: 0, ind: true });
  assert.equal(summary.byPipeline[1].pid, 2259);
  assert.equal(summary.byPipeline[1].maxMs, 0.3);
  assert.deepEqual(summary.byPipeline[1].lastGrid, { x: 8, y: 8, z: 1, ind: false });
  assert.equal(summary.byHash[0].h, '0x2222');
  assert.deepEqual(pt.summary().slowDispatches, summary);
});

test('explicit allowlist, noteSlowPass filtering, and global/candidate caps', async () => {
  const { device } = createMockDevice({ durationsNs: [20_000_000, 30_000_000] });
  const pA = {};
  const pB = {};
  const processor = { computePipelines: new Map([[100, pA], [101, pB]]), pipelines: new Map() };
  const pt = new GpuPassTimestamps({
    slowPassMs: 100,
    log: () => {},
    summaryMs: 0,
    maxIsolatedSamples: 2,
    isolatePipelines: [100],
    isolateHashes: ['0xDEADBEEF'],
    resolvePipelineHash: (pid) => (pid === 100 || pid === 101 ? '0xdeadbeef' : null),
  });
  pt.install(device, processor);

  assert.equal(pt.shouldIsolateComputePipeline(100), true, 'isolatePipelines allowlist matches');
  assert.equal(pt.shouldIsolateComputePipeline(101), true, 'isolateHashes matches case-insensitively');
  assert.equal(pt.noteSlowPass({ k: 'r', p: [200], ms: 500 }), 0, 'render passes ignored');
  assert.equal(pt.noteSlowPass({ k: 'c', p: [200], ms: 50 }), 0, 'sub-threshold passes ignored');

  // Consume global maxIsolatedSamples = 2 across two PIDs sharing one hash
  const enc = device.createCommandEncoder();
  const a = enc.beginComputePass({}); a.setPipeline(pA); a.dispatchWorkgroups(4, 2, 1); a.end();
  const b = enc.beginComputePass({}); b.setPipeline(pB); b.dispatchWorkgroups(8, 2, 1); b.end();
  device.queue.submit([enc.finish()]);
  await flush();

  assert.equal(pt.shouldIsolateComputePipeline(100), false, 'global maxIsolatedSamples cap stops isolation');
  assert.equal(pt.shouldIsolateComputePipeline(101), false);
  const sum = pt.getSlowDispatchSummary();
  assert.equal(sum.byHash.length, 1);
  assert.deepEqual(sum.byHash[0].pids, [100, 101]);
  assert.equal(sum.byHash[0].count, 2);
  assert.equal(sum.byHash[0].maxMs, 30);
  assert.equal(sum.byHash[0].totalMs, 50);

  // Verify candidate set cap (MAX_SLOW_CANDIDATE_PIDS = 32)
  const ptCap = new GpuPassTimestamps({ slowPassMs: 100, log: () => {} });
  const bigPids = Array.from({ length: 50 }, (_, i) => i + 1);
  assert.equal(ptCap.noteSlowPass({ k: 'c', p: bigPids, ms: 200 }), MAX_SLOW_CANDIDATE_PIDS);
  assert.equal(ptCap.getSlowDispatchSummary().candidates, MAX_SLOW_CANDIDATE_PIDS);
});
