import test from 'node:test';
import assert from 'node:assert/strict';
import wgpuWorkerMod from '../web/workers/wgpu_worker.js';

const { WgpuCommandProcessor } = wgpuWorkerMod;

function createMockDevice() {
  const createdModules = [];
  const pendingInfos = [];
  return {
    createdModules,
    pendingInfos,
    createShaderModule(desc) {
      const code = desc && typeof desc.code === 'string' ? desc.code : '';
      let resolveInfo;
      const infoPromise = new Promise((r) => {
        resolveInfo = r;
      });
      const rec = {
        label: desc && desc.label,
        bytes: code.length,
        resolveInfo: () => resolveInfo({ messages: [] }),
        getCompilationInfoCalled: false,
      };
      createdModules.push(rec);
      return {
        getCompilationInfo() {
          rec.getCompilationInfoCalled = true;
          pendingInfos.push(rec);
          return infoPromise;
        },
      };
    },
    queue: { submit() {}, writeBuffer() {} },
    createCommandEncoder() {
      return { finish() { return {}; } };
    },
  };
}

function createMockCtx() {
  return {
    configure() {},
    getCurrentTexture() {
      return { createView() { return {}; } };
    },
  };
}

test('pumpRangedShaderCompileQueue defers while GPU readbacks are in flight and resumes once clear', async () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 2,
  });

  proc._inFlightReadbackMaps = 1;
  let ran = 0;
  const p = proc._enqueueRangedShaderCompile(
    () => {
      ran += 1;
      return { compilationPromise: null, finalize: () => 'ok' };
    },
    { stage: 1, byteLength: 4096 }
  );

  // Must defer while readback mapAsync is in flight.
  assert.equal(ran, 0);
  assert.equal(proc._rangedShaderWaitingForReadbacks, true);

  // Clearing readbacks allows the scheduled pump to execute the shader compile.
  proc._inFlightReadbackMaps = 0;
  const res = await p;
  assert.equal(res, 'ok');
  assert.equal(ran, 1);
  assert.equal(proc._rangedShaderWaitingForReadbacks, false);
  proc.destroy();
});

test('ranged mega-shaders (>= 256 KiB) serialize strictly and await getCompilationInfo when enabled', async () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 4,
  });
  proc._awaitMegaPackShaderCompilationInfo = true;
  proc._megaShaderCooldownMs = 10;

  let activeMega = 0;
  let peakMega = 0;
  const makeMegaJob = (idx) => {
    const code = `@compute @workgroup_size(1) fn cs_main() { /* ${'x'.repeat(300 * 1024)} */ }`;
    return proc._enqueueRangedShaderCompile(
      () => {
        activeMega += 1;
        if (activeMega > peakMega) peakMega = activeMega;
        const entry = {
          module: null,
          stage: 2,
          code,
          codeLen: code.length,
          source: 'pack',
          hashHex: `0x000000000000000${idx}`,
          resolvedHash: `0x000000000000000${idx}`,
        };
        const compiled = proc._compileShaderModuleEntry(1000 + idx, entry, false);
        return {
          compilationPromise: compiled && compiled._compilationInfoPromise,
          finalize: () => {
            activeMega -= 1;
            return idx;
          },
        };
      },
      { stage: 2, byteLength: code.length }
    );
  };

  const p1 = makeMegaJob(1);
  const p2 = makeMegaJob(2);

  // Only ONE mega-shader can compile at a time even though maxConcurrentShaderCompiles=4.
  assert.equal(device.createdModules.length, 1);
  assert.equal(device.createdModules[0].getCompilationInfoCalled, true);
  assert.equal(proc._rangedShaderMegaInFlight, true);

  // Resolve first mega-shader's getCompilationInfo(); second should start after cooldown.
  device.createdModules[0].resolveInfo();
  assert.equal(await p1, 1);
  assert.equal(proc._rangedShaderMegaInFlight, false);

  await new Promise((r) => setTimeout(r, 40));
  assert.equal(device.createdModules.length, 2);
  assert.equal(device.createdModules[1].getCompilationInfoCalled, true);
  device.createdModules[1].resolveInfo();
  assert.equal(await p2, 2);
  assert.equal(peakMega, 1, 'mega-shaders must never overlap in Dawn Tint parser');
  proc.destroy();
});

test('dequeueNextRangedShaderCompileJob interleaves non-mega compute shaders after 4 graphics shaders without promoting mega compute', () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });

  // Populate queue directly to test pure dequeue order deterministically.
  proc._rangedShaderCompileQueue = [];
  for (let i = 0; i < 10; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `g${i}`,
      isGraphics: true,
      byteLength: 10000 + i * 100,
      seq: i + 1,
    });
  }
  proc._rangedShaderCompileQueue.push(
    { id: 'c_mega', isGraphics: false, byteLength: 400 * 1024, seq: 20 },
    { id: 'c_visbuf', isGraphics: false, byteLength: 57 * 1024, seq: 21 },
    { id: 'c_lighting', isGraphics: false, byteLength: 67 * 1024, seq: 22 },
  );

  const order = [];
  while (proc._rangedShaderCompileQueue.length > 0) {
    const next = proc._dequeueNextRangedShaderCompileJob();
    order.push(next.id);
  }

  assert.deepEqual(order, [
    'g0', 'g1', 'g2', 'g3',
    'c_visbuf',
    'g4', 'g5', 'g6', 'g7',
    'c_lighting',
    'g8', 'g9',
    'c_mega',
  ]);

  // Verify explicit 2:1 browser graphics-to-compute quota interleaving.
  proc._consecutiveGraphicsRangedCompiles = 0;
  proc._maxConsecutiveGraphicsRangedShaders = 2;
  proc._rangedShaderCompileQueue = [];
  for (let i = 0; i < 6; i += 1) {
    proc._rangedShaderCompileQueue.push({
      id: `g${i}`,
      isGraphics: true,
      byteLength: 10000 + i * 100,
      seq: i + 1,
    });
  }
  proc._rangedShaderCompileQueue.push(
    { id: 'c_visbuf', isGraphics: false, byteLength: 57 * 1024, seq: 21 },
    { id: 'c_lighting', isGraphics: false, byteLength: 67 * 1024, seq: 22 },
  );
  const order2to1 = [];
  while (proc._rangedShaderCompileQueue.length > 0) {
    order2to1.push(proc._dequeueNextRangedShaderCompileJob().id);
  }
  assert.deepEqual(order2to1, [
    'g0', 'g1',
    'c_visbuf',
    'g2', 'g3',
    'c_lighting',
    'g4', 'g5',
  ]);
  proc.destroy();
});

test('promoting a pending ranged compute pipeline prioritizes its shader and auto-promotes its AsyncPipelineCache job on settle', () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });

  // Register a pending ranged compute pipeline (id=777) waiting on shaderId=501.
  proc._pendingRangedPipelines.set(777, {
    id: 777,
    kind: 'compute',
    opcode: 25, // CREATE_COMPUTE_PIPELINE2
    shaderIds: [501],
    payload: new Uint8Array(32),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: false,
    hadReadyShader: false,
  });

  proc._consecutiveGraphicsRangedCompiles = 4; // quota reached
  proc._rangedShaderCompileQueue = [
    { id: 'c_small_unpromoted', shaderId: 500, isGraphics: false, byteLength: 8 * 1024, seq: 1, demandPromoted: false },
    { id: 'c_active_dispatched', shaderId: 501, isGraphics: false, byteLength: 96 * 1024, seq: 2, demandPromoted: false },
  ];

  // Active DispatchCompute promotes pipeline 777 while it is still in _pendingRangedPipelines.
  proc._passDispatch._promotePendingAsyncPipeline(proc, 777, 'compute');

  assert.equal(proc._pendingRangedPipelines.get(777).promotedDemand, true);
  assert.equal(proc._rangedShaderCompileQueue[1].demandPromoted, true);

  // Dequeue must pick the actively-dispatched compute shader ahead of smaller unpromoted compute.
  const first = proc._dequeueNextRangedShaderCompileJob();
  assert.equal(first.id, 'c_active_dispatched');

  // Verify onRangedShaderSettled propagates promotedDemand to asyncPipelineCache.promoteOnDraw(777, 'compute').
  const promotedCalls = [];
  proc.shaderModules.set(501, { pendingRanged: false, rangedFailed: false, oversizedRejected: false });
  proc._dispatchExtensionPacket = () => {};
  proc.asyncPipelineCache = {
    promoteOnDraw(id, kind) {
      promotedCalls.push({ id, kind });
      return true;
    },
  };
  proc._onRangedShaderSettled(501, true);
  assert.deepEqual(promotedCalls, [{ id: 777, kind: 'compute' }]);
  proc.destroy();
});

test('a ranged pipeline whose shader is LRU-evicted while its batch builds is re-queued, not dropped', () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
  });
  const rec = (id, shaderIds) => ({
    id,
    kind: 'render2',
    opcode: 24, // CREATE_RENDER_PIPELINE2
    shaderIds,
    payload: new Uint8Array(392),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: true,
    hadReadyShader: false,
  });
  proc._pendingRangedPipelines.set(900, rec(900, [601]));
  proc._pendingRangedPipelines.set(901, rec(901, [601, 602]));
  proc.shaderModules.set(601, { module: {}, pendingRanged: false });
  const shared = { module: {}, pendingRanged: false };
  proc.shaderModules.set(602, shared);

  const built = [];
  const triggered = [];
  proc._dispatchExtensionPacket = (opcode, view) => {
    built.push(built.length === 0 ? 900 : 901);
    if (built.length === 1) {
      // Building 900 evicts 602 from the shader module LRU, which re-arms it as lazy ranged.
      shared.module = null;
      shared.pendingRanged = true;
      shared.lazyRanged = { stage: 'fragment' };
    }
  };
  proc._triggerLazyRangedShaderResolve = (id, entry) => {
    triggered.push(id);
    entry.lazyRanged = null;
  };

  proc._onRangedShaderSettled(601, true);
  assert.deepEqual(built, [900]);
  assert.deepEqual(triggered, [602]);
  assert.ok(proc._pendingRangedPipelines.has(901), 'pipeline 901 waits for the re-fetched shader');

  shared.module = {};
  shared.pendingRanged = false;
  proc._onRangedShaderSettled(602, true);
  assert.deepEqual(built, [900, 901]);
  assert.equal(proc._pendingRangedPipelines.has(901), false);
  proc.destroy();
});

test('compute2 pending ranged pipelines promote with kind="compute" and DEMAND compute shaders preempt speculative graphics shaders', () => {
  const device = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxConcurrentShaderCompiles: 1,
  });

  // Real CREATE_COMPUTE_PIPELINE2 packets register kind: 'compute2' (wgpu_pass_dispatch.js).
  proc._pendingRangedPipelines.set(888, {
    id: 888,
    kind: 'compute2',
    opcode: 25,
    shaderIds: [601],
    payload: new Uint8Array(32),
    deviceGeneration: proc._deviceGeneration,
    deferredOnly: false,
    hadReadyShader: false,
    promotedDemand: true,
  });

  // 1) A non-mega DEMAND compute shader must preempt speculative (non-DEMAND) graphics shaders,
  //    while symmetric 2:1 compute->graphics fairness prevents DEMAND compute bursts from starving graphics,
  //    and >= 256 KiB mega compute shaders stay strictly deferred behind all normal (< 256 KiB) shaders.
  proc._consecutiveGraphicsRangedCompiles = 0;
  proc._consecutiveComputeRangedCompiles = 0;
  proc._rangedShaderCompileQueue = [
    { id: 'g_spec_0', shaderId: 600, isGraphics: true, byteLength: 4 * 1024, seq: 1, demandPromoted: false },
    { id: 'c_demand_0', shaderId: 601, isGraphics: false, byteLength: 32 * 1024, seq: 2, demandPromoted: true },
    { id: 'c_demand_1', shaderId: 603, isGraphics: false, byteLength: 48 * 1024, seq: 3, demandPromoted: true },
    { id: 'c_demand_2', shaderId: 604, isGraphics: false, byteLength: 64 * 1024, seq: 4, demandPromoted: true },
    { id: 'c_demand_mega', shaderId: 602, isGraphics: false, byteLength: 400 * 1024, seq: 5, demandPromoted: true },
  ];
  const order = [];
  while (proc._rangedShaderCompileQueue.length > 0) {
    order.push(proc._dequeueNextRangedShaderCompileJob().id);
  }
  assert.deepEqual(order, [
    'c_demand_0',
    'c_demand_1',
    'g_spec_0',
    'c_demand_2',
    'c_demand_mega',
  ]);

  // 3) onRangedShaderSettled for kind='compute2' must pass targetKind='compute' (not 'render') to promoteOnDraw.
  const promotedCalls = [];
  proc.shaderModules.set(601, { pendingRanged: false, rangedFailed: false, oversizedRejected: false });
  proc._dispatchExtensionPacket = () => {};
  proc.asyncPipelineCache = {
    promoteOnDraw(id, kind) {
      promotedCalls.push({ id, kind });
      return true;
    },
  };
  proc._onRangedShaderSettled(601, true);
  assert.deepEqual(promotedCalls, [{ id: 888, kind: 'compute' }]);
  proc.destroy();
});
