import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

const {
  CompileConcurrencyGate,
  resolveDefaultCompileCap,
  resolveCompileCapPolicy,
  RAM_16GIB_CAP,
  RAM_32GIB_CAP,
  RAM_HIGH_CAP,
  DEFAULT_UNKNOWN_RAM_COMPILE_CAP,
} = require('../web/workers/compile_concurrency_gate.js');

const { WebGpuPipelineCache } = require('../web/workers/pipeline_cache.js');
const {
  WgpuCommandProcessor,
  buildGpuTelemetrySnapshot,
} = require('../web/workers/wgpu_worker.js');
const { WgpuResourceOps, STALL_VRAM_PRESSURE_BYTES } = require('../web/workers/wgpu_resource_ops.js');
const { GpuResourceRegistry } = require('../web/workers/resource_registry.js');

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function flushMicrotasks(turns = 6) {
  let p = Promise.resolve();
  for (let i = 0; i < turns; i += 1) {
    p = p.then(() => Promise.resolve());
  }
  return p;
}

test('CompileConcurrencyGate RAM policy matches #2629 with Dawn-safe Chromium deviceMemory=8 handling', () => {
  assert.equal(RAM_16GIB_CAP, 2);
  assert.equal(RAM_32GIB_CAP, 3);
  assert.equal(RAM_HIGH_CAP, 3);
  assert.equal(DEFAULT_UNKNOWN_RAM_COMPILE_CAP, 2);

  assert.equal(resolveDefaultCompileCap(4), 2);
  assert.equal(resolveDefaultCompileCap(8), 2);
  assert.equal(resolveDefaultCompileCap(8, 4), 2);
  assert.equal(resolveDefaultCompileCap(8, 12), 2);
  assert.equal(resolveDefaultCompileCap(8, 16), 3);
  assert.equal(resolveDefaultCompileCap(8, 24), 3);
  assert.equal(resolveDefaultCompileCap(16), 2);
  assert.equal(resolveDefaultCompileCap(32), 3);
  assert.equal(resolveDefaultCompileCap(64), 3);
  assert.equal(resolveDefaultCompileCap(null), 2);
  assert.equal(resolveDefaultCompileCap(undefined), 2);

  const p4 = resolveCompileCapPolicy({ deviceMemory: 4 });
  assert.deepEqual(p4, { cap: 2, source: 'ram', deviceMemoryGiB: 4 });

  const p8 = resolveCompileCapPolicy({ deviceMemory: 8 });
  assert.deepEqual(p8, { cap: 2, source: 'ram', deviceMemoryGiB: 8 });

  const p8LowCore = resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 4 });
  assert.deepEqual(p8LowCore, { cap: 2, source: 'ram', deviceMemoryGiB: 8 });

  const p8HighCore = resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 24 });
  assert.deepEqual(p8HighCore, { cap: 3, source: 'ram', deviceMemoryGiB: 8 });

  const p16 = resolveCompileCapPolicy({ deviceMemory: 16 });
  assert.deepEqual(p16, { cap: 2, source: 'ram', deviceMemoryGiB: 16 });

  const p32 = resolveCompileCapPolicy({ deviceMemory: 32 });
  assert.deepEqual(p32, { cap: 3, source: 'ram', deviceMemoryGiB: 32 });

  const p64 = resolveCompileCapPolicy({ deviceMemory: 64 });
  assert.deepEqual(p64, { cap: 3, source: 'ram', deviceMemoryGiB: 64 });

  const pUnknown = resolveCompileCapPolicy({ deviceMemory: null });
  assert.deepEqual(pUnknown, { cap: 2, source: 'unknown_ram', deviceMemoryGiB: null });

  const pExplicit = resolveCompileCapPolicy({ deviceMemory: 8, maxConcurrentCompiles: 5 });
  assert.deepEqual(pExplicit, { cap: 5, source: 'explicit', deviceMemoryGiB: 8 });

  const pUnbounded = resolveCompileCapPolicy({ deviceMemory: 8, maxConcurrentCompiles: 0 });
  assert.deepEqual(pUnbounded, { cap: 0, source: 'explicit', deviceMemoryGiB: 8 });
});

test('CompileConcurrencyGate enforces FIFO queueing, draw-needed bypass/promotion, error slot release, and reset draining', async () => {
  const gate = new CompileConcurrencyGate({ deviceMemory: 16 });
  assert.equal(gate.cap, 2);
  assert.equal(gate.capSource, 'ram');

  const started = [];
  const deferreds = new Map();
  const makeTask = (id) => () => {
    started.push(id);
    const d = createDeferred();
    deferreds.set(id, d);
    return d.promise;
  };

  // Enqueue 5 speculative compiles with cap=2: 2 start immediately, 3 wait in FIFO queue.
  const p0 = gate.run('k0', makeTask('k0'));
  const p1 = gate.run('k1', makeTask('k1'));
  const p2 = gate.run('k2', makeTask('k2'));
  const p3 = gate.run('k3', makeTask('k3'));
  const p4 = gate.run('k4', makeTask('k4'));

  assert.deepEqual(started, ['k0', 'k1']);
  assert.equal(gate.inFlight, 2);
  assert.equal(gate.queuedCount, 3);
  assert.equal(gate.isQueued('k3'), true);
  assert.equal(gate.getStats().compileGated, 3);
  assert.equal(gate.getStats().compileGatedForced, 0);
  assert.equal(gate.getStats().compileInflightMax, 2);

  // Draw-needed promotion bypasses the cap immediately for queued key 'k3'.
  assert.equal(gate.promote('k3'), true);
  assert.equal(gate.promote('k3'), false); // Already started
  assert.deepEqual(started, ['k0', 'k1', 'k3']);
  assert.equal(gate.inFlight, 3);
  assert.equal(gate.queuedCount, 2);
  assert.equal(gate.getStats().compileGatedForced, 1);
  assert.equal(gate.getStats().compileInflightMax, 3);

  // Direct forced/critical compile respects tight +1 hardCap (cap=2 -> hardCap=3),
  // queueing at CRITICAL priority ahead of k2/k4 and starting immediately when any slot frees!
  const pUrgent = gate.run('kUrgent', makeTask('kUrgent'), { priority: 'critical' });
  assert.deepEqual(started, ['k0', 'k1', 'k3']);
  assert.equal(gate.inFlight, 3);
  assert.equal(gate.hardCap, 3);
  assert.equal(gate.queuedCount, 3);
  assert.equal(gate.getStats().compileGatedForced, 1);
  assert.equal(gate.getStats().compileInflightMax, 3);

  // Reject 'k0': inFlight drops below hardCap=3 -> forced 'kUrgent' preempts 'k2'/'k4' immediately!
  deferreds.get('k0').reject(new Error('boom-k0'));
  await assert.rejects(p0, /boom-k0/);
  assert.deepEqual(started, ['k0', 'k1', 'k3', 'kUrgent']);
  assert.equal(gate.inFlight, 3);
  assert.equal(gate.queuedCount, 2);
  assert.equal(gate.getStats().compileGatedForced, 2);

  deferreds.get('k1').resolve('res-k1');
  deferreds.get('k3').resolve('res-k3');
  assert.equal(await p1, 'res-k1');
  assert.equal(await p3, 'res-k3');
  await flushMicrotasks();

  // Now inFlight was 1 ('kUrgent'), so 'k2' starts immediately (FIFO ahead of 'k4')!
  assert.deepEqual(started, ['k0', 'k1', 'k3', 'kUrgent', 'k2']);
  assert.equal(gate.inFlight, 2);
  assert.equal(gate.queuedCount, 1);

  // Sync throw inside taskFn must also release slot cleanly and start 'k4'.
  const syncThrowGate = new CompileConcurrencyGate({ maxConcurrentCompiles: 1 });
  const syncOrder = [];
  const pSyncFail = syncThrowGate.run('bad', () => {
    syncOrder.push('bad');
    throw new Error('sync-boom');
  });
  const pAfterSync = syncThrowGate.run('ok', () => {
    syncOrder.push('ok');
    return Promise.resolve('good');
  });
  await assert.rejects(pSyncFail, /sync-boom/);
  assert.equal(await pAfterSync, 'good');
  assert.deepEqual(syncOrder, ['bad', 'ok']);
  assert.equal(syncThrowGate.inFlight, 0);

  // Finish kUrgent and k2 -> k4 starts and completes.
  deferreds.get('kUrgent').resolve('res-u');
  deferreds.get('k2').resolve('res-k2');
  assert.equal(await pUrgent, 'res-u');
  assert.equal(await p2, 'res-k2');
  await flushMicrotasks();
  assert.deepEqual(started, ['k0', 'k1', 'k3', 'kUrgent', 'k2', 'k4']);
  deferreds.get('k4').resolve('res-k4');
  assert.equal(await p4, 'res-k4');
  assert.equal(gate.inFlight, 0);
  assert.equal(gate.queuedCount, 0);

  // Bounded queue capacity + reset/onDeviceLost drain without unhandled rejections.
  const boundedGate = new CompileConcurrencyGate({ maxConcurrentCompiles: 1, maxQueueSize: 2 });
  const hold = createDeferred();
  let neverInvoked = 0;
  const b0 = boundedGate.run('b0', () => hold.promise);
  const b1 = boundedGate.run('b1', () => {
    neverInvoked += 1;
    return Promise.resolve('b1');
  });
  const b2 = boundedGate.run('b2', () => {
    neverInvoked += 1;
    return Promise.resolve('b2');
  });
  await assert.rejects(
    boundedGate.run('b3', () => Promise.resolve('b3')),
    (err) => err && err.code === 'COMPILE_GATE_QUEUE_FULL'
  );

  boundedGate.onDeviceLost();
  assert.equal(boundedGate.inFlight, 0);
  assert.equal(boundedGate.queuedCount, 0);
  assert.equal(await b1, null);
  assert.equal(await b2, null);
  assert.equal(neverInvoked, 0);

  // Resolving stale pre-reset in-flight promise must not drive inFlight negative.
  hold.resolve('stale');
  assert.equal(await b0, 'stale');
  assert.equal(boundedGate.inFlight, 0);
});

test('WebGpuPipelineCache integrates CompileConcurrencyGate with RAM cap, draw promotion, and telemetry', async () => {
  const started = [];
  const resolvers = new Map();
  let inFlight = 0;
  let peakInFlight = 0;

  const device = {
    createRenderPipelineAsync(desc) {
      const label = desc.label;
      started.push(label);
      inFlight += 1;
      if (inFlight > peakInFlight) peakInFlight = inFlight;
      return new Promise((resolve) => {
        resolvers.set(label, () => {
          inFlight -= 1;
          resolve({ kind: 'GPURenderPipeline', label });
        });
      });
    },
    createComputePipelineAsync(desc) {
      const label = desc.label;
      started.push(label);
      inFlight += 1;
      if (inFlight > peakInFlight) peakInFlight = inFlight;
      return new Promise((resolve) => {
        resolvers.set(label, () => {
          inFlight -= 1;
          resolve({ kind: 'GPUComputePipeline', label });
        });
      });
    },
  };

  const cache = new WebGpuPipelineCache({ device, deviceMemory: 16 });
  assert.equal(cache.getCompileGateStats().compileCap, 2);

  const vs = { kind: 'GPUShaderModule', id: 'vs' };
  const cs = { kind: 'GPUShaderModule', id: 'cs' };

  const p0 = cache.getOrCreateRenderPipelineAsync(
    { label: 'r0', layout: 'auto', vertex: { module: vs, entryPoint: 'vs0' } },
    'key_r0'
  );
  const p1 = cache.getOrCreateRenderPipelineAsync(
    { label: 'r1', layout: 'auto', vertex: { module: vs, entryPoint: 'vs1' } },
    'key_r1'
  );
  const p2 = cache.getOrCreateComputePipelineAsync(
    { label: 'c2', layout: 'auto', compute: { module: cs, entryPoint: 'cs2' } },
    'key_c2'
  );
  const p3 = cache.getOrCreateRenderPipelineAsync(
    { label: 'r3', layout: 'auto', vertex: { module: vs, entryPoint: 'vs3' } },
    'key_r3'
  );

  // Only 2 speculative compiles started; c2 and r3 are gated in FIFO queue.
  assert.deepEqual(started, ['r0', 'r1']);
  assert.equal(peakInFlight, 2);
  assert.equal(cache.getStats().compileGated, 2);
  assert.equal(cache.getStats().compileGatedForced, 0);

  // Active draw requests 'key_r3' with drawn: true -> immediately promotes and deduplicates!
  const p3Draw = cache.getOrCreateRenderPipelineAsync(
    { label: 'r3', layout: 'auto', vertex: { module: vs, entryPoint: 'vs3' } },
    'key_r3',
    { drawn: true }
  );
  assert.equal(p3Draw, p3);
  assert.deepEqual(started, ['r0', 'r1', 'r3']);
  assert.equal(cache.getStats().compileGatedForced, 1);
  assert.equal(cache.getStats().compileInflightMax, 3);

  resolvers.get('r0')();
  resolvers.get('r1')();
  resolvers.get('r3')();
  await Promise.all([p0, p1, p3]);
  await flushMicrotasks();

  assert.deepEqual(started, ['r0', 'r1', 'r3', 'c2']);
  resolvers.get('c2')();
  const c2Pipe = await p2;
  assert.equal(c2Pipe.label, 'c2');
  assert.equal(cache.getCompileGateStats().inFlight, 0);
  assert.equal(cache.getCompileGateStats().queued, 0);
});

test('CompileConcurrencyGate + WebGpuPipelineCache dual-compatible in classic Web Worker VM sandbox', async () => {
  const workersDir = path.join(REPO_ROOT, 'web', 'workers');
  const loaded = [];
  const sandbox = {
    console,
    Promise,
    Map,
    Set,
    WeakMap,
    Float64Array,
    BigInt,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    RangeError,
    RegExp,
    navigator: { deviceMemory: 8 },
    importScripts(...relPaths) {
      for (const rel of relPaths) {
        const clean = rel.replace(/^\.\//, '');
        if (loaded.includes(clean)) continue;
        loaded.push(clean);
        const full = path.join(workersDir, clean);
        const code = fs.readFileSync(full, 'utf8');
        vm.runInContext(code, ctx, { filename: clean });
      }
    },
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);

  const beforeKeys = new Set(Object.keys(sandbox));
  sandbox.importScripts('./compile_concurrency_gate.js', './pipeline_key_codec.js', './pipeline_wgsl_compat.js', './pipeline_cache.js');

  assert.ok(sandbox.PlayGta6CompileConcurrencyGate);
  assert.equal(typeof sandbox.PlayGta6CompileConcurrencyGate.CompileConcurrencyGate, 'function');
  const addedKeys = Object.keys(sandbox).filter((k) => !beforeKeys.has(k)).sort();
  assert.deepEqual(addedKeys, [
    'PlayGta6CompileConcurrencyGate',
    'PlayGta6PipelineCache',
    'PlayGta6PipelineKeyCodec',
    'PlayGta6PipelineWgslCompat',
  ]);

  // navigator.deviceMemory = 8 (Chromium privacy cap, no core signal) -> balanced cap = 2 automatically inside the classic Worker VM.
  const gate = new sandbox.PlayGta6CompileConcurrencyGate.CompileConcurrencyGate();
  assert.equal(gate.cap, 2);
  assert.equal(gate.capSource, 'ram');
  assert.equal(gate.deviceMemoryGiB, 8);

  const device = {
    createRenderPipelineAsync: async (desc) => ({ kind: 'GPURenderPipeline', label: desc.label }),
  };
  const cache = new sandbox.PlayGta6PipelineCache.WebGpuPipelineCache({ device });
  assert.equal(cache.getCompileGateStats().compileCap, 2);
  assert.equal(cache.getCompileGateStats().compileCapSource, 'ram');
});

test('WgpuCommandProcessor wires RAM-aware compile cap and surfaces compileGateStats telemetry', () => {
  const mockDevice = {
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createCommandEncoder: () => ({ finish: () => ({}) }),
    createBuffer: () => ({ destroy() {} }),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({}),
    createRenderPipelineAsync: async () => ({}),
    createComputePipelineAsync: async () => ({}),
  };
  const mockCtx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };

  const proc32 = new WgpuCommandProcessor(mockDevice, mockCtx, {
    enablePipelineCache: true,
    deviceMemory: 32,
  });
  assert.equal(proc32.asyncPipelineCache.maxConcurrentCompiles, 3);
  assert.equal(proc32.getCompileGateStats().compileCap, 3);
  assert.equal(proc32.getCompileGateStats().compileCapSource, 'ram');

  const snap = buildGpuTelemetrySnapshot(proc32, { timestamp: 1234 });
  assert.equal(snap.compileGateStats.compileCap, 3);
  assert.equal(snap.compileGateStats.compileCapSource, 'ram');
  assert.equal(snap.compileGateStats.compileGated, 0);
  assert.equal(snap.compileGateStats.compileGatedForced, 0);
  assert.equal(snap.compileGateStats.compileInflightMax, 0);

  const proc64 = new WgpuCommandProcessor(mockDevice, mockCtx, {
    enablePipelineCache: true,
    deviceMemory: 64,
  });
  assert.equal(proc64.asyncPipelineCache.maxConcurrentCompiles, 3);
  assert.equal(proc64.getCompileGateStats().compileCap, 3);

  proc32.destroy();
  proc64.destroy();
});

test('WgpuResourceOps stall-time fence-driven VRAM reclamation bounds peak resident VRAM without Present (100% lossless)', async () => {
  const pendingFences = [];
  let createdTextures = 0;
  let destroyedTextures = 0;
  let liveAllocatedBytes = 0;
  let peakResidentBytes = 0;
  let rtReclaimCalls = 0;
  let rtReclaimedBytesTotal = 0;
  let shadowPressureCalls = 0;

  const mockDevice = {
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        const d = createDeferred();
        pendingFences.push(d);
        return d.promise;
      },
    },
    createCommandEncoder: () => ({
      copyBufferToTexture() {},
      finish: () => ({}),
    }),
    createBuffer: (desc) => ({ size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures += 1;
      const bytes = (desc.size.width || 1) * (desc.size.height || 1) * 4;
      liveAllocatedBytes += bytes;
      if (liveAllocatedBytes > peakResidentBytes) {
        peakResidentBytes = liveAllocatedBytes;
      }
      let destroyed = false;
      return {
        id: createdTextures,
        bytes,
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        mipLevelCount: desc.mipLevelCount || 1,
        get destroyed() {
          return destroyed;
        },
        createView() {
          return { kind: 'GPUTextureView' };
        },
        destroy() {
          if (!destroyed) {
            destroyed = true;
            destroyedTextures += 1;
            liveAllocatedBytes -= bytes;
          }
        },
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({}),
  };

  const mockCtx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };

  const registry = new GpuResourceRegistry({ framesInFlight: 3 });
  const mockRtPool = {
    isDestroyed: false,
    reclaimUnused(idleFrames) {
      rtReclaimCalls += 1;
      const bytes = idleFrames === 0 ? 16 * 1024 * 1024 : 4 * 1024 * 1024;
      rtReclaimedBytesTotal += bytes;
      return { reclaimedCount: 1, reclaimedBytes: bytes };
    },
  };
  const mockReplayShadows = {
    totalBytes: 32 * 1024 * 1024,
    onMemoryPressure(level) {
      shadowPressureCalls += 1;
      assert.equal(level, 'high');
      const freed = this.totalBytes;
      this.totalBytes = 0;
      return { reclaimedBytes: freed };
    },
  };

  // Sanity check default 1.25 GiB threshold constant.
  assert.equal(STALL_VRAM_PRESSURE_BYTES, Math.floor(1.25 * 1024 * 1024 * 1024));

  // Use a scaled 80 MiB pressure threshold with 16 MiB (2048x2048 rgba8) textures to simulate
  // 20 churned textures (320 MiB total allocations) during a single loading stall with ZERO Present!
  const proc = new WgpuCommandProcessor(mockDevice, mockCtx, {
    resourceRegistry: registry,
    rtPool: mockRtPool,
    enableAsyncPipelines: false,
    stallVramPressureBytes: 80 * 1024 * 1024,
    stallTextureChurnInterval: 8,
  });
  proc.replayShadows = mockReplayShadows;

  // Enter an active loading frame without ever calling Present/endFrame.
  proc.beginFrame(0);

  // Create 2 permanently live textures (32 MiB) that MUST NEVER be destroyed.
  const texDesc = {
    size: { width: 2048, height: 2048, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    format: 'rgba8unorm',
    usage: 0x06,
    dimension: '2d',
  };
  proc._createTrackedTexture(1, texDesc);
  proc._createTrackedTexture(2, texDesc);
  const liveTex1 = proc.textures.get(1);
  const liveTex2 = proc.textures.get(2);

  // Churn 18 transient loading textures (18 * 16 MiB = 288 MiB) by creating & destroying them
  // with NO Present calls; resolve submitted GPU fences between batches as Dawn executes.
  for (let i = 0; i < 18; i += 1) {
    const id = 100 + i;
    proc._createTrackedTexture(id, texDesc);
    proc._handleDestroyResource(id);
    while (pendingFences.length > 0) {
      pendingFences.shift().resolve();
    }
    await flushMicrotasks();
  }

  // Drain any final fence-sealed retirements.
  while (pendingFences.length > 0) {
    pendingFences.shift().resolve();
  }
  await flushMicrotasks();

  // All 18 transient textures were reclaimed without waiting for Present; both live textures remain untouched!
  assert.equal(liveTex1.destroyed, false, 'live texture 1 must NEVER be destroyed');
  assert.equal(liveTex2.destroyed, false, 'live texture 2 must NEVER be destroyed');
  assert.equal(liveTex1.width, 2048);
  assert.equal(liveTex1.height, 2048);
  assert.equal(liveTex1.mipLevelCount, 1);
  assert.equal(destroyedTextures, 18, 'all 18 transient textures must be destroyed via stall-time fence reclaim');
  assert.equal(liveAllocatedBytes, 32 * 1024 * 1024, 'resident VRAM matches live textures exactly');
  assert.ok(
    peakResidentBytes <= 112 * 1024 * 1024,
    `peak resident VRAM (${peakResidentBytes}) should stay tightly bounded far below 320 MiB churn`
  );
  assert.ok(rtReclaimCalls >= 1, 'rtPool.reclaimUnused should run during stall-time reclaim');
  assert.ok(rtReclaimedBytesTotal > 0);
  assert.ok(shadowPressureCalls >= 1, 'replayShadows.onMemoryPressure should trigger under pressure');

  const memStats = proc.getGpuMemoryStats();
  assert.equal(memStats.liveTextureBytes, 32 * 1024 * 1024);
  assert.ok(memStats.stallVramReclaimPasses >= 1);

  proc.destroy();
});

test('WgpuResourceOps stall-time reclaim also drains direct _deferredGpuDestroys without resourceRegistry', async () => {
  const ops = new WgpuResourceOps();
  const fences = [];
  let destroyed = 0;
  const proc = {
    _destroyed: false,
    _liveTextureBytes: 40 * 1024 * 1024,
    _liveBufferBytes: 0,
    _pendingDeferredDestroyBytes: 48 * 1024 * 1024,
    _deferredGpuDestroys: [],
    _deferredGpuDestroysSet: new Set(),
    _inFlightDeferredDestroys: new Set(),
    _deferredResourceBytes: new WeakMap(),
    _deferredDestroyCount: 0,
    _deferredHighWaterFlushes: 0,
    _stallTextureChurnOps: 0,
    _stallVramReclaimPasses: 0,
    _stallVramPressureBytes: 80 * 1024 * 1024,
    _stallTextureChurnInterval: 4,
    _pendingEncoder: null,
    _hasPendingUploadCommands: false,
    _passCommands: [],
    _getWorkDoneFence() {
      const d = createDeferred();
      fences.push(d);
      return d.promise;
    },
    _decrementDeferredDestroyBytes(res) {
      ops.decrementDeferredDestroyBytes(proc, res);
    },
    _drainDeferredGpuDestroys(fence, drainOpts) {
      return ops.drainDeferredGpuDestroys(proc, fence, drainOpts);
    },
  };

  for (let i = 0; i < 3; i += 1) {
    const tex = {
      destroy() {
        destroyed += 1;
      },
    };
    proc._deferredGpuDestroys.push(tex);
    proc._deferredGpuDestroysSet.add(tex);
    proc._deferredResourceBytes.set(tex, 16 * 1024 * 1024);
  }

  const res = ops.maybeReclaimStallTimeVram(proc);
  assert.ok(res && res.triggered && res.underPressure);
  assert.equal(res.directDrained, 3);
  assert.equal(fences.length, 1);
  assert.equal(destroyed, 0, 'deferred destroys wait for GPU work-done fence before calling destroy()');

  fences[0].resolve();
  await flushMicrotasks();
  assert.equal(destroyed, 3);
  assert.equal(proc._pendingDeferredDestroyBytes, 0);
});
