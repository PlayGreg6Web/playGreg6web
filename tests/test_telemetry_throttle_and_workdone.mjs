// Wave 7H (#2419): Unit tests for:
// 1. Consolidated queue.onSubmittedWorkDone() & empty/dead-queue skip in resource_table_lru.js
// 2. 1,000 ms default periodic telemetry throttle on drain-ring / execute-batch-queue
//    with immediate Frame-1 and on-demand request-gpu-telemetry emission in wgpu_worker_message_handler.js

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { ResourceTable, GPU_TEXTURE_USAGE, GPU_BUFFER_USAGE } = require('../web/workers/resource_table.js');
const lruMod = require('../web/workers/resource_table_lru.js');
const msgHandlerMod = require('../web/workers/wgpu_worker_message_handler.js');

const { createWgpuWorkerHandler, DEFAULT_RING_TELEMETRY_INTERVAL_MS } = msgHandlerMod;

function createMockDevice() {
  let workDoneCalls = 0;
  const pendingResolvers = [];

  const queue = {
    writeBuffer() {},
    writeTexture() {},
    submit() {},
    onSubmittedWorkDone() {
      workDoneCalls += 1;
      return new Promise((resolve, reject) => {
        pendingResolvers.push({ resolve, reject });
      });
    },
    getWorkDoneCallCount() {
      return workDoneCalls;
    },
    resolveAll() {
      while (pendingResolvers.length > 0) {
        pendingResolvers.shift().resolve();
      }
    },
    rejectNext(err) {
      if (pendingResolvers.length > 0) {
        pendingResolvers.shift().reject(err);
      }
    },
  };

  const device = {
    queue,
    createTexture(desc) {
      return {
        descriptor: desc,
        destroyed: false,
        destroyCount: 0,
        createView() {
          return { kind: 'GPUTextureView' };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
    },
    createBuffer(desc) {
      return {
        descriptor: desc,
        size: desc.size,
        destroyed: false,
        destroyCount: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
    },
    createSampler() {
      return { kind: 'GPUSampler' };
    },
  };

  return { device, queue };
}

function createFakeProcessor() {
  let frameCount = 0;
  let packetsProcessed = 0;
  let getStatsCalls = 0;
  return {
    get frameCount() {
      return frameCount;
    },
    get getStatsCalls() {
      return getStatsCalls;
    },
    drainRing() {
      frameCount += 1;
      packetsProcessed += 2;
      return {
        drainedBytes: 16,
        packetsProcessed: 2,
        presents: 1,
        frameCount,
      };
    },
    executeCommandBatches(batches) {
      const count = Array.isArray(batches) ? batches.length : 1;
      frameCount += count;
      packetsProcessed += count * 2;
      return {
        presents: count,
        frameCount,
        coalescedPresents: 0,
      };
    },
    getStats() {
      getStatsCalls += 1;
      return {
        framesPresented: frameCount,
        droppedFrames: 0,
        drawCalls: frameCount,
        realPackDrawCount: frameCount,
        fallbackDrawCount: 0,
        computeDispatches: 0,
        packetsProcessed,
      };
    },
    getMissingShaders() {
      return [];
    },
    getShaderFallbackStats() {
      return {
        totalLookups: 0,
        totalResolves: 0,
        packHits: 0,
        fallbackHits: 0,
        builtinHits: 0,
        hitRatePct: 0,
        uniqueMissing: 0,
        missingCount: 0,
        overflowMissingCount: 0,
      };
    },
  };
}

// ---------------------------------------------------------------------------
// 1. resource_table_lru.js: skip empty / dead queues & reuse shared fence
// ---------------------------------------------------------------------------

test('Wave 7H: endFrame skips queue.onSubmittedWorkDone() when deferred destroy queue is empty or already destroyed', () => {
  const { device, queue } = createMockDevice();
  const table = new ResourceTable(device);

  // Repeated Presents with empty deferred destroy queue must schedule 0 onSubmittedWorkDone calls.
  for (let i = 0; i < 10; i += 1) {
    table.beginFrame();
    const res = table.endFrame(queue);
    assert.equal(res, 0);
  }
  assert.equal(queue.getWorkDoneCallCount(), 0);
  assert.equal(table._workDoneFenceSkippedCount, 10);
  assert.equal(table._workDoneFenceIssuedCount, 0);

  // If queued entries were already destroyed (marked in _destroyedObjects), endFrame must still
  // skip queue.onSubmittedWorkDone() and cleanly drain bookkeeping.
  table.beginFrame();
  const tex = table.createTexture(100, {
    size: { width: 32, height: 32 },
    format: 'rgba8unorm',
    usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  table.destroyTexture(100);
  assert.equal(tex.destroyed, false);
  assert.equal(table._deferredDestroys.length, 1);

  // Simulate resource already destroyed elsewhere before endFrame.
  table._destroyedObjects.add(tex);
  const drained = table.endFrame(queue);
  assert.equal(drained, 0);
  assert.equal(queue.getWorkDoneCallCount(), 0);
  assert.equal(table._deferredDestroys.length, 0);
  assert.equal(table._deferredDestroySet.size, 0);
  assert.equal(table._pendingDeferredDestroyBytes, 0);
  assert.equal(table._workDoneFenceSkippedCount, 11);
});

test('Wave 7H: endFrame reuses shared workDoneFence thenable without issuing duplicate queue.onSubmittedWorkDone()', async () => {
  const { device, queue } = createMockDevice();
  const table = new ResourceTable(device);

  // 1) Direct thenable passed to table.endFrame(sharedFence).
  table.beginFrame();
  const tex1 = table.createTexture(1, {
    size: { width: 64, height: 64 },
    format: 'rgba8unorm',
    usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  table.destroyTexture(1);

  let resolveFence1;
  const sharedFence1 = new Promise((r) => {
    resolveFence1 = r;
  });

  const p1 = table.endFrame(sharedFence1);
  assert.equal(queue.getWorkDoneCallCount(), 0, 'must NOT call queue.onSubmittedWorkDone when shared fence is passed');
  assert.equal(tex1.destroyed, false);
  assert.equal(table._workDoneFenceReusedCount, 1);
  assert.equal(table._workDoneFenceIssuedCount, 0);

  resolveFence1();
  const destroyed1 = await p1;
  assert.equal(destroyed1, 1);
  assert.equal(tex1.destroyed, true);
  assert.equal(tex1.destroyCount, 1);

  // 2) Options object { queue, workDoneFence } passed to table.endFrame(...) reuses workDoneFence.
  table.beginFrame();
  const buf2 = table.createBuffer(2, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.destroyBuffer(2);

  let resolveFence2;
  const sharedFence2 = new Promise((r) => {
    resolveFence2 = r;
  });

  const p2 = table.endFrame({ queue, workDoneFence: sharedFence2 });
  assert.equal(queue.getWorkDoneCallCount(), 0);
  assert.equal(buf2.destroyed, false);
  assert.equal(table._workDoneFenceReusedCount, 2);

  resolveFence2();
  assert.equal(await p2, 1);
  assert.equal(buf2.destroyed, true);

  // 3) 3-arg endFrameOnTable(table, queue, sharedFence) reuses sharedFence even on rejection.
  table.beginFrame();
  const buf3 = table.createBuffer(3, { size: 128, usage: GPU_BUFFER_USAGE.VERTEX });
  table.destroyBuffer(3);

  let rejectFence3;
  const sharedFence3 = new Promise((_, rej) => {
    rejectFence3 = rej;
  });

  const p3 = lruMod.endFrameOnTable(table, queue, sharedFence3);
  assert.equal(queue.getWorkDoneCallCount(), 0);
  assert.equal(buf3.destroyed, false);
  assert.equal(table._workDoneFenceReusedCount, 3);

  rejectFence3(new Error('device lost'));
  assert.equal(await p3, 1);
  assert.equal(buf3.destroyed, true);

  // 4) Fallback: { queue, workDoneFence: null } with live deferred resource calls queue.onSubmittedWorkDone() once.
  table.beginFrame();
  const buf4 = table.createBuffer(4, { size: 64, usage: GPU_BUFFER_USAGE.STORAGE });
  table.destroyBuffer(4);

  const p4 = table.endFrame({ queue, workDoneFence: null });
  assert.equal(queue.getWorkDoneCallCount(), 1);
  assert.equal(buf4.destroyed, false);
  assert.equal(table._workDoneFenceIssuedCount, 1);

  queue.resolveAll();
  assert.equal(await p4, 1);
  assert.equal(buf4.destroyed, true);
});

// ---------------------------------------------------------------------------
// 2. wgpu_worker_message_handler.js: 1,000 ms default drain-ring telemetry cadence
// ---------------------------------------------------------------------------

test('Wave 7H: drain-ring throttles default periodic telemetry from 250ms to 1000ms while honoring Frame-1 and on-demand requests immediately', async () => {
  assert.equal(DEFAULT_RING_TELEMETRY_INTERVAL_MS, 1000);

  const processor = createFakeProcessor();
  const posted = [];
  let fakeNow = 10_000;

  const handler = createWgpuWorkerHandler({
    processor,
    postMessage: (msg) => posted.push(msg),
    now: () => fakeNow,
  });

  // Frame 1 via drain-ring emits immediately.
  await handler.handleMessage({ type: 'drain-ring' });
  let telemetries = posted.filter((m) => m.type === 'gpu-telemetry');
  assert.equal(telemetries.length, 1);
  assert.equal(telemetries[0].frameStats.framesPresented, 1);
  assert.equal(telemetries[0].timestamp, 10_000);
  assert.equal(processor.getStatsCalls, 1);

  // Subsequent frames at +250ms, +500ms, +750ms, +999ms must NOT emit periodic snapshots.
  for (const deltaMs of [16, 250, 500, 750, 999]) {
    fakeNow = 10_000 + deltaMs;
    await handler.handleMessage({ type: 'drain-ring' });
  }
  telemetries = posted.filter((m) => m.type === 'gpu-telemetry');
  assert.equal(telemetries.length, 1, 'periodic drain-ring telemetry must stay throttled below 1000ms');
  assert.equal(processor.getStatsCalls, 1, 'heavy getStats() snapshot must not run during throttle window');

  // Explicit on-demand request-gpu-telemetry responds immediately inside the 1000ms window!
  fakeNow = 10_600;
  await handler.handleMessage({ type: 'request-gpu-telemetry', id: 'req-42' });
  telemetries = posted.filter((m) => m.type === 'gpu-telemetry');
  assert.equal(telemetries.length, 2);
  assert.equal(telemetries[1].id, 'req-42');
  assert.equal(telemetries[1].frameStats.framesPresented, 6);
  assert.equal(telemetries[1].timestamp, 10_600);

  // Once >= 1000ms elapsed since last periodic emission (10_000 -> 11_000), next drain-ring emits!
  fakeNow = 11_000;
  await handler.handleMessage({ type: 'drain-ring' });
  telemetries = posted.filter((m) => m.type === 'gpu-telemetry');
  assert.equal(telemetries.length, 3);
  assert.equal(telemetries[2].frameStats.framesPresented, 7);
  assert.equal(telemetries[2].timestamp, 11_000);

  // Over 4 more seconds at ~60 Hz (240 frames), periodic emissions occur at 1 Hz (4 total), not 4 Hz (16).
  const beforeBurst = telemetries.length;
  for (let i = 1; i <= 240; i += 1) {
    fakeNow = 11_000 + Math.round((i * 4000) / 240);
    await handler.handleMessage({ drainRing: true });
  }
  const burstEmissions = posted.filter((m) => m.type === 'gpu-telemetry').length - beforeBurst;
  assert.equal(burstEmissions, 4, `expected 1 Hz (4 emissions over 4s), got ${burstEmissions}`);
});

test('Wave 7H: explicit telemetryIntervalMs overrides 1000ms drain-ring default and execute-batch-queue uses 1000ms default', async () => {
  // 1) Explicit telemetryIntervalMs: 100 overrides drain-ring default.
  {
    const processor = createFakeProcessor();
    const posted = [];
    let fakeNow = 5_000;
    const handler = createWgpuWorkerHandler({
      processor,
      postMessage: (msg) => posted.push(msg),
      telemetryIntervalMs: 100,
      now: () => fakeNow,
    });

    await handler.handleMessage({ drainRing: true });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 1);

    fakeNow = 5_099;
    await handler.handleMessage({ drainRing: true });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 1);

    fakeNow = 5_100;
    await handler.handleMessage({ drainRing: true });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 2);
  }

  // 2) execute-batch-queue also defaults to 1000ms cadence.
  {
    const processor = createFakeProcessor();
    const posted = [];
    let fakeNow = 20_000;
    const handler = createWgpuWorkerHandler({
      processor,
      postMessage: (msg) => posted.push(msg),
      now: () => fakeNow,
    });

    await handler.handleMessage({ type: 'execute-batch-queue', batches: [new ArrayBuffer(16)] });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 1);

    fakeNow = 20_500;
    await handler.handleMessage({ type: 'execute-batch-queue', batches: [new ArrayBuffer(16)] });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 1);

    fakeNow = 21_000;
    await handler.handleMessage({ type: 'execute-batch-queue', batches: [new ArrayBuffer(16)] });
    assert.equal(posted.filter((m) => m.type === 'gpu-telemetry').length, 2);
  }
});
