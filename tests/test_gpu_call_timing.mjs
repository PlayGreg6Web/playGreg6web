// Opt-in WebGPU call timing (#2419): web/workers/gpu_call_timing.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  GpuCallTiming,
  CallHistogram,
  installIfEnabled,
  isEnabled,
  summarizeArgs,
} = require('../web/workers/gpu_call_timing.js');

function fakeGlobals(clock) {
  class GPUQueue {
    writeBuffer(buf, offset, data) {
      clock.t += data.byteLength >= 1 << 20 ? 600 : 0.05;
    }
    submit() {
      clock.t += 0.5;
    }
    get label() {
      return 'q';
    }
  }
  class GPUDevice {
    createBindGroup(desc) {
      clock.t += desc.slow ? 5000 : 0.02;
      return { desc };
    }
    // Nested WebGPU call: only the outer one is timed.
    createBuffer(desc) {
      this.queue.submit([]);
      return { size: desc.size };
    }
  }
  return { GPUQueue, GPUDevice };
}

function setup(opts = {}) {
  const clock = { t: 0 };
  const globals = fakeGlobals(clock);
  const lines = [];
  const processor = {
    frameCount: 7,
    ring: { readPos: 4096, writePos: 8192 },
    asyncPipelineCache: { _queue: [1, 2, 3], _inFlight: 2 },
    seen: [],
    _dispatchPacket(opcode) {
      this.seen.push(opcode);
      return 0;
    },
  };
  const timing = installIfEnabled(processor, true, {
    globals,
    now: () => clock.t,
    log: (l) => lines.push(l),
    ...opts,
  });
  const device = new globals.GPUDevice();
  device.queue = new globals.GPUQueue();
  return { clock, globals, lines, processor, timing, device };
}

test('installIfEnabled only installs for an explicit on value', () => {
  const p = { _dispatchPacket() {} };
  const own = p._dispatchPacket;
  assert.equal(installIfEnabled(p, undefined), null);
  assert.equal(installIfEnabled(p, '0'), null);
  assert.equal(p._dispatchPacket, own);
  assert.equal(p._gpuCallTiming, undefined);
  assert.equal(isEnabled('1'), true);
  assert.equal(isEnabled(false), false);
});

test('slow calls are logged with method, args, frame, opcode and ring position', () => {
  const { lines, processor, timing, device, clock } = setup({ summaryEveryMs: 0 });
  assert.ok(processor._gpuCallTiming === timing);
  assert.equal(timing.wrappedMethods, 4);
  assert.match(lines[0], /^\[gpu_call\] .*"installed":true/);
  processor._dispatchPacket(32);
  assert.deepEqual(processor.seen, [32]);
  device.createBindGroup({ entries: [1, 2], label: 'bg' });
  clock.t += 30;
  device.createBindGroup({ entries: [1, 2, 3], slow: true });
  const slow = lines.filter((l) => l.startsWith('[gpu_call_slow]')).map((l) => JSON.parse(l.slice(16)));
  assert.equal(slow.length, 1);
  assert.equal(slow[0].method, 'device.createBindGroup');
  assert.equal(slow[0].ms, 5000);
  assert.equal(slow[0].frame, 7);
  assert.equal(slow[0].opcode, 32);
  assert.equal(slow[0].sinceLastCallMs, 30);
  assert.deepEqual(slow[0].args, { entries: 3 });
  assert.deepEqual(slow[0].ring, { read: 4096, write: 8192 });
  assert.equal(slow[0].psoQueued, 3);
  assert.equal(slow[0].psoInFlight, 2);
  assert.equal(timing.slowTotal, 1);
});

test('per-second summary has histogram, top methods and resets; nested calls count once', () => {
  const { lines, timing, device, processor } = setup();
  device.queue.writeBuffer({ size: 64 }, 0, new Uint8Array(16));
  device.createBuffer({ size: 4 });
  device.queue.writeBuffer({ size: 4 << 20 }, 0, new Uint8Array(2 << 20)); // 600 ms
  processor.frameCount = 9;
  device.queue.writeBuffer({ size: 4 << 20 }, 0, new Uint8Array(2 << 20)); // crosses 1 s
  const sums = lines.filter((l) => l.startsWith('[gpu_call] {"windowMs"')).map((l) => JSON.parse(l.slice(11)));
  assert.equal(sums.length, 1);
  const s = sums[0];
  assert.equal(s.calls, 4);
  assert.equal(s.presents, 2);
  assert.equal(s.maxMethod, 'queue.writeBuffer');
  assert.deepEqual(s.hist, { '<=0.1': 1, '<=1': 1, '<=1000': 2 });
  assert.equal(s.top['queue.writeBuffer'].n, 3);
  assert.equal(s.top['device.createBuffer'].n, 1);
  assert.equal(s.top['queue.submit'], undefined);
  assert.equal(s.slowTotal, 2);
  assert.equal(timing.calls, 0);
  const slow = lines.filter((l) => l.startsWith('[gpu_call_slow]')).map((l) => JSON.parse(l.slice(16)));
  assert.deepEqual(slow[0].args, { size: 2 << 20, dataBytes: 2 << 20, offset: 0, bufSize: 4 << 20 });
});

test('prototypes are wrapped once and getters are left alone', () => {
  const clock = { t: 0 };
  const globals = fakeGlobals(clock);
  const t1 = installIfEnabled(null, true, { globals, now: () => clock.t, log: () => {} });
  const t2 = installIfEnabled(null, true, { globals, now: () => clock.t, log: () => {} });
  assert.equal(t1.wrappedMethods, 4);
  assert.equal(t2.wrappedMethods, 0);
  const q = new globals.GPUQueue();
  assert.equal(q.label, 'q');
  q.submit([]);
  assert.equal(t1.calls, 0);
  assert.equal(t2.calls, 1);
});

test('summarizeArgs never copies payloads', () => {
  assert.deepEqual(
    summarizeArgs('writeTexture', [
      { texture: { format: 'bc7-rgba-unorm' }, mipLevel: 2 },
      new Uint8Array(1024),
      { bytesPerRow: 256 },
      { width: 64, height: 16 },
    ]),
    { bytes: 1024, extent: '64x16x1', format: 'bc7-rgba-unorm', mip: 2, bytesPerRow: 256 }
  );
  assert.deepEqual(summarizeArgs('createShaderModule', [{ code: 'x'.repeat(10) }]), { codeBytes: 10, label: undefined });
  assert.equal(summarizeArgs('writeBuffer', [null]).size, undefined);
  const h = new CallHistogram();
  h.add(0.05);
  h.add(5000);
  assert.deepEqual(h.toObject(), { '<=0.1': 1, '>4000': 1 });
  assert.ok(new GpuCallTiming() instanceof GpuCallTiming);
});
