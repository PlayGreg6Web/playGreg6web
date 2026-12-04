// Opt-in WebGPU call-site census (#2419): web/workers/gpu_call_site_census.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { GpuCallSiteCensus, parseFrames } = require('../web/workers/gpu_call_site_census.js');
const { GpuCallTiming } = require('../web/workers/gpu_call_timing.js');

const STACK_A = [
  'Error',
  '    at captureStack (http://h/workers/gpu_call_site_census.js:40:14)',
  '    at GpuCallTiming.record (http://h/workers/gpu_call_timing.js:235:20)',
  '    at GPUDevice.gpuCallTimed [as createBindGroup] (http://h/workers/gpu_call_timing.js:340:18)',
  '    at resolvePassAliases (http://h/workers/wgpu_pass_alias_resolver.js:2521:40)',
  '    at Proto._resolveAliasesBeforeComputeDispatch (http://h/workers/wgpu_pass_alias_reopen_ops.js:236:31)',
  '    at http://h/workers/wgpu_pass_dispatch.js:900:7',
  '    at Proto.flush [as flushPresent] (http://h/workers/other.js:1:1)',
].join('\n');

test('parseFrames drops diagnostics frames and keeps the first worker frames', () => {
  assert.deepEqual(parseFrames(STACK_A, 3), [
    'resolvePassAliases@wgpu_pass_alias_resolver.js:2521',
    'Proto._resolveAliasesBeforeComputeDispatch@wgpu_pass_alias_reopen_ops.js:236',
    '<anon>@wgpu_pass_dispatch.js:900',
  ]);
  assert.equal(parseFrames(STACK_A, 4)[3], 'Proto.flush [as flushPresent]@other.js:1');
  assert.deepEqual(parseFrames(undefined, 3), []);
});

test('census samples every Nth call of tracked methods and reports shares per present', () => {
  const census = new GpuCallSiteCensus({ sampleEvery: 2, depth: 1, summaryEveryMs: 100, captureStack: () => STACK_A });
  assert.equal(census.due(0, 10), false);
  for (let i = 0; i < 8; i += 1) census.note('device.createBindGroup');
  assert.equal(census.note('device.createBuffer'), false);
  assert.equal(census.due(50, 11), false);
  assert.equal(census.due(100, 12), true);
  const out = census.flush(100, 12);
  assert.equal(out.presents, 2);
  const m = out.methods['device.createBindGroup'];
  assert.equal(m.n, 8);
  assert.equal(m.perPresent, 4);
  assert.equal(m.sampled, 4);
  assert.deepEqual(m.sitesPct, { 'resolvePassAliases@wgpu_pass_alias_resolver.js:2521': 100 });
  assert.equal(out.methods['device.createBuffer'], undefined);
  assert.equal(census.flush(200, 12).presents, 0);
});

test('GpuCallTiming feeds the census and emits [gpu_call_sites] lines', () => {
  const lines = [];
  const sites = new GpuCallSiteCensus({ sampleEvery: 1, summaryEveryMs: 10, captureStack: () => STACK_A });
  const timing = new GpuCallTiming({ log: (l) => lines.push(l), summaryEveryMs: 0, sites });
  timing.record('device.createBindGroup', 0, 1, []);
  timing.record('device.createBindGroup', 5, 20, []);
  const siteLines = lines.filter((l) => l.startsWith('[gpu_call_sites] '));
  assert.equal(siteLines.length, 1);
  const obj = JSON.parse(siteLines[0].slice('[gpu_call_sites] '.length));
  assert.equal(obj.methods['device.createBindGroup'].n, 2);
});

test('census counts writeBuffer calls that continue the previous write on the same buffer', () => {
  const census = new GpuCallSiteCensus({ sampleEvery: 1000, summaryEveryMs: 10, captureStack: () => '' });
  const a = {};
  const b = {};
  census.due(0, 0);
  census.note('queue.writeBuffer', [a, 0, new Uint8Array(16)]);
  census.note('queue.writeBuffer', [a, 16, new Uint8Array(32)]);
  census.note('queue.writeBuffer', [a, 48, new Uint8Array(64), 0, 8]);
  census.note('queue.writeBuffer', [b, 56, new Uint8Array(8)]);
  census.note('device.createBindGroup', []);
  census.note('queue.writeBuffer', [b, 64, new Uint8Array(8)]);
  const out = census.flush(10, 1);
  assert.deepEqual(out.writeBuffer, { contiguous: 2, bytes: 16 + 32 + 8 + 8 + 8 });
  assert.deepEqual(census.flush(20, 1).writeBuffer, { contiguous: 0, bytes: 0 });
});
