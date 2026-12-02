import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const psoPrewarmerMod = require('../web/workers/pso_prewarmer.js');
const prewarmBridgeMod = require('../web/workers/prewarm_bridge.js');
const packetCodecMod = require('../web/workers/pipeline_packet_codec.js');
const wgslCompatMod = require('../web/workers/pipeline_wgsl_compat.js');

const { PsoPrewarmer, sanitizePsoRecipe } = psoPrewarmerMod;
const {
  PREWARM_KIND_COMPUTE,
  PREWARM_KIND_GRAPHICS,
  PREWARM_MSG_REQUEST,
  PREWARM_MSG_RESULT,
  PREWARM_TASK_BYTES,
  PREWARM_PROGRESS_BYTES,
  decodePrewarmTasks,
  decodePrewarmProgress,
  serializeWarmList,
  attachPrewarmBridge,
  PrewarmBridge,
} = prewarmBridgeMod;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeComputeRecipe(n) {
  return sanitizePsoRecipe({
    kind: 'compute',
    csHash: `0x${(0x10000 + n).toString(16).padStart(16, '0')}`,
    computeEntry: 'cs_main',
    layoutKey: 'auto',
  });
}

function makeMockDevice(tag = 'dev1') {
  let seq = 0;
  let resolveLost = null;
  const lost = new Promise((r) => {
    resolveLost = r;
  });
  const modules = [];
  return {
    tag,
    lost,
    modules,
    features: new Set(),
    limits: { maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048 },
    createShaderModule(desc) {
      seq += 1;
      const mod = { __tag: tag, id: seq, label: desc.label || '', code: desc.code };
      modules.push(mod);
      return mod;
    },
    async createRenderPipelineAsync(desc) {
      seq += 1;
      return { __tag: tag, kind: 'render', id: seq, desc };
    },
    async createComputePipelineAsync(desc) {
      seq += 1;
      return { __tag: tag, kind: 'compute', id: seq, desc };
    },
    triggerLost(reason = 'destroyed') {
      if (resolveLost) {
        const fn = resolveLost;
        resolveLost = null;
        fn({ reason, message: 'simulated loss' });
      }
    },
  };
}

// ============================================================================
// 1. PsoPrewarmer: zero cancel-listener leaks, sync queue cap, async preemption
// ============================================================================

test('PsoPrewarmer: zero cancel-listener leaks over 500 compiles and bounded queue/dedup hygiene', async () => {
  const device = makeMockDevice('churn');
  const prewarmer = new PsoPrewarmer({ device, maxConcurrency: 4, maxQueueSize: 32 });
  const resolver = (recipe) => ({
    layout: 'auto',
    compute: { module: { hashHex: recipe.csHash }, entryPoint: recipe.computeEntry },
  });

  // High shader churn within a single epoch: cancel listeners must never accumulate.
  for (let batchIdx = 0; batchIdx < 25; batchIdx += 1) {
    const batch = [];
    for (let i = 0; i < 20; i += 1) {
      batch.push(makeComputeRecipe(batchIdx * 20 + i + 1));
    }
    const res = await prewarmer.prewarm(batch, resolver);
    assert.equal(res.ok, true);
    assert.equal(res.succeeded, 20);
    assert.equal(prewarmer._cancelListeners.size, 0, 'cancel listeners must drain to 0 after compiles');
  }

  // Queue-full + dedup hygiene:
  // maxConcurrency=1, maxQueueSize=1 -> slot 0 active, slot 1 queued;
  // duplicate of slot 0 still dedupes even when queue is full, while overflow duplicates
  // fail cleanly without inflating _pendingByKey or double-counting deduped+failed.
  const hold = createDeferred();
  let compileCalls = 0;
  const boundedPrewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 1,
    maxQueueSize: 1,
    compile: async (_kind, _desc, recipe) => {
      compileCalls += 1;
      if (compileCalls === 1) {
        await hold.promise;
      }
      return { key: recipe.key };
    },
  });

  const r1 = makeComputeRecipe(9001);
  const r2 = makeComputeRecipe(9002);
  const r3 = makeComputeRecipe(9003);
  const batchPromise = boundedPrewarmer.prewarm([r1, r2, r1, r3, r3], resolver);

  // Synchronously after launch: _pendingByKey is strictly bounded by maxConcurrency + maxQueueSize (2).
  assert.ok(
    boundedPrewarmer._pendingByKey.size <= 2,
    `_pendingByKey grew to ${boundedPrewarmer._pendingByKey.size}, expected <= 2`
  );
  assert.equal(boundedPrewarmer.getStats().queued, 1);

  hold.resolve();
  const summary = await batchPromise;
  assert.equal(summary.succeeded, 2); // r1, r2
  assert.equal(summary.deduped, 1); // second r1 coalesced
  assert.equal(summary.failed, 2); // both r3 rejected cleanly as prewarm_queue_full
  assert.equal(summary.results[2].status, 'deduped');
  assert.equal(summary.results[3].error, 'prewarm_queue_full');
  assert.equal(summary.results[4].error, 'prewarm_queue_full');
  assert.equal(compileCalls, 2);
  assert.equal(boundedPrewarmer.getStats().queued, 0);
  assert.equal(boundedPrewarmer._pendingByKey.size, 0);
  assert.equal(boundedPrewarmer._cancelListeners.size, 0);
});

test('PsoPrewarmer: re-checks isIdle() after async resolver and skips redundant compile if active frame cached PSO', async () => {
  const device = makeMockDevice('preempt');
  let idle = true;
  let compileCount = 0;
  const externalCache = new Set();
  const resolverGate = createDeferred();

  const prewarmer = new PsoPrewarmer({
    device,
    maxConcurrency: 1,
    isIdle: () => idle,
    yieldRetryMs: 8,
    isCached: (key) => externalCache.has(key),
    compile: async (_kind, _desc, recipe) => {
      compileCount += 1;
      externalCache.add(recipe.key);
      return { key: recipe.key };
    },
  });

  const r1 = makeComputeRecipe(777);
  const runPromise = prewarmer.prewarm([r1], async (recipe) => {
    await resolverGate.promise;
    return { layout: 'auto', compute: { module: { hashHex: recipe.csHash }, entryPoint: 'cs_main' } };
  });

  // Active 3D draw starts while resolver is still fetching from OPFS/pack.
  idle = false;
  resolverGate.resolve();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(compileCount, 0, 'must not compile while active draw frame is busy after async resolver');

  // Active draw compiles and caches the PSO on demand, then goes idle.
  externalCache.add(r1.key);
  idle = true;

  const summary = await runPromise;
  assert.equal(compileCount, 0, 'should skip GPU compile once active frame cached the PSO');
  assert.equal(summary.skippedCached, 1);
  assert.equal(summary.results[0].status, 'cached');
  prewarmer.destroy();
});

// ============================================================================
// 2. PrewarmBridge & attachPrewarmBridge: dedup, preemption, epoch & bounds
// ============================================================================

test('attachPrewarmBridge: deduplicates identical (kind, key0, key1), respects queue cap, and preempts behind pipelineCache', async () => {
  let compileCalls = 0;
  let cacheInFlight = 1;
  const compileGate = createDeferred();
  const replies = [];

  const proc = {
    device: makeMockDevice('worker-dev'),
    pipelineCache: {
      getInFlightCount: () => cacheInFlight,
    },
  };

  const bridge = attachPrewarmBridge(proc, {
    maxInFlight: 2,
    maxQueueSize: 4,
    yieldRetryMs: 8,
    postMessage: (msg) => replies.push(msg),
    buildTask: async (task) => {
      compileCalls += 1;
      if (compileCalls === 1) {
        await compileGate.promise;
      }
      return { ok: true, buildNs: 1234, key0: task.key0 };
    },
  });

  // Enqueue two identical tasks with different IDs while pipelineCache has an active demand compile.
  const p1 = bridge.executeTask({ id: 10, kind: PREWARM_KIND_COMPUTE, key0: 0xaa01n, key1: 0n });
  const p2 = bridge.executeTask({ id: 11, kind: PREWARM_KIND_COMPUTE, key0: 0xaa01n, key1: 0n });

  await new Promise((r) => setTimeout(r, 20));
  assert.equal(compileCalls, 0, 'prewarm must yield while pipelineCache.getInFlightCount() > 0');
  assert.equal(bridge.getStats().deduped, 1);
  assert.equal(bridge.getStats().queued, 1);

  // Active demand compile finishes -> prewarm starts once and coalesces both waiters.
  cacheInFlight = 0;
  compileGate.resolve();
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(compileCalls, 1, 'identical pending tasks must only compile once');
  assert.equal(r1.ok, true);
  assert.equal(r1.id, 10);
  assert.equal(r2.ok, true);
  assert.equal(r2.id, 11);
  assert.equal(replies.length, 2);
  assert.deepEqual(replies.map((m) => m.id).sort((a, b) => a - b), [10, 11]);

  // Verify _deviceLost blocks idle dispatch and onDeviceLost settles coalesced waiters cleanly.
  proc._deviceLost = true;
  const p3 = bridge.executeTask({ id: 20, kind: PREWARM_KIND_COMPUTE, key0: 0xbb02n, key1: 0n });
  const p4 = bridge.executeTask({ id: 21, kind: PREWARM_KIND_COMPUTE, key0: 0xbb02n, key1: 0n });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compileCalls, 1, 'must not dispatch prewarm while processor._deviceLost is true');
  bridge.onDeviceLost();
  const [r3, r4] = await Promise.all([p3, p4]);
  assert.equal(r3.ok, false);
  assert.equal(r3.error, 'prewarm device lost');
  assert.equal(r4.ok, false);
  assert.equal(r4.error, 'prewarm device lost');
  assert.equal(r4.id, 21);
  bridge.destroy();
});

test('PrewarmBridge: cross-epoch worker reply isolation, async loadPersistedList reset guard, and overflow-safe decoders', async () => {
  // 1) Overflow-safe decoders & zero-alloc reusable progress scratch.
  const taskBuf = new Uint8Array(PREWARM_TASK_BYTES * 2);
  assert.throws(
    () => decodePrewarmTasks(taskBuf, 0, Number.MAX_SAFE_INTEGER),
    RangeError
  );
  assert.throws(
    () => decodePrewarmTasks(taskBuf, Number.MAX_SAFE_INTEGER, 1),
    RangeError
  );
  const progBuf = new Uint8Array(PREWARM_PROGRESS_BYTES);
  const progDv = new DataView(progBuf.buffer);
  progDv.setUint32(0, 42, true);
  progDv.setUint32(12, 17, true);
  const scratchProg = {};
  const decodedProg = decodePrewarmProgress(progBuf, 0, scratchProg);
  assert.equal(decodedProg, scratchProg);
  assert.equal(decodedProg.total, 42);
  assert.equal(decodedProg.done, 17);
  assert.throws(
    () => decodePrewarmProgress(progBuf, Number.MAX_SAFE_INTEGER),
    RangeError
  );

  // 2) Cross-epoch worker reply isolation + late loadPersistedList after reset.
  const memBuf = new ArrayBuffer(64 * 1024);
  const dv = new DataView(memBuf);
  const completed = [];
  let nextTakeBatch = [{ id: 1, kind: PREWARM_KIND_COMPUTE, key0: 0x1111n, key1: 0n }];
  let nextAlloc = 256;
  const fakeWasm = {
    HEAPU8: new Uint8Array(memBuf),
    _malloc(sz) {
      const p = nextAlloc;
      nextAlloc = (nextAlloc + Number(sz) + 15) & ~15;
      return p;
    },
    _free() {},
    _playgta6_prewarm_load_list() {
      return 1;
    },
    _playgta6_prewarm_take(outPtr, maxTasks) {
      const n = Math.min(Number(maxTasks), nextTakeBatch.length);
      for (let i = 0; i < n; i += 1) {
        const t = nextTakeBatch.shift();
        const off = Number(outPtr) + i * PREWARM_TASK_BYTES;
        dv.setUint32(off, t.id, true);
        dv.setUint32(off + 4, t.kind, true);
        dv.setBigUint64(off + 8, t.key0, true);
        dv.setBigUint64(off + 16, t.key1, true);
      }
      return n;
    },
    _playgta6_prewarm_complete(id, ok, ns) {
      completed.push({ id: Number(id), ok: Boolean(ok), ns: Number(ns) });
      return 1;
    },
  };

  const posted = [];
  const storeGate = createDeferred();
  const pb = new PrewarmBridge({
    module: fakeWasm,
    gpuWorker: { postMessage: (msg) => posted.push(msg) },
    storage: {
      async load() {
        return storeGate.promise;
      },
      async save() {},
    },
  });

  // Start persisted warm list load, then trigger onDeviceLost() before storage resolves.
  const loadPromise = pb.loadPersistedList();
  pb.pump();
  assert.equal(posted.length, 1);
  assert.equal(posted[0].type, PREWARM_MSG_REQUEST);
  const epoch0 = posted[0].epoch;
  assert.equal(epoch0, 0);

  pb.onDeviceLost();
  storeGate.resolve(serializeWarmList([{ kind: PREWARM_KIND_COMPUTE, key0: 0x1111n, key1: 0n }]));
  const loadRes = await loadPromise;
  assert.equal(loadRes.ok, false);
  assert.equal(loadRes.error, 'prewarm epoch reset');

  // Re-dispatch task id 1 in epoch 1, then deliver stale failure from epoch 0 -> must be ignored!
  nextTakeBatch = [{ id: 1, kind: PREWARM_KIND_COMPUTE, key0: 0x2222n, key1: 0n }];
  pb.pump();
  assert.equal(posted.length, 2);
  assert.equal(posted[1].epoch, 1);

  const staleAccepted = pb.handleWorkerMessage({
    type: PREWARM_MSG_RESULT,
    epoch: epoch0,
    id: 1,
    ok: false,
    buildNs: 50,
    error: 'stale epoch 0 failure',
  });
  assert.equal(staleAccepted, false, 'stale cross-epoch reply must be rejected');
  assert.equal(pb.inFlightCount, 1);
  assert.equal(completed.length, 0);

  const freshAccepted = pb.handleWorkerMessage({
    type: PREWARM_MSG_RESULT,
    epoch: 1,
    id: 1,
    ok: true,
    buildNs: 99,
  });
  assert.equal(freshAccepted, true);
  assert.equal(pb.inFlightCount, 0);
  assert.equal(completed.length, 1);
  assert.equal(completed[0].ok, true);
  pb.destroy();
});

// ============================================================================
// 3. pipeline_packet_codec: strict bounds, detached buffers, device-loss caches
// ============================================================================

test('pipeline_packet_codec: rejects detached/truncated/overflow packets cleanly without throwing', () => {
  const {
    CREATE_RENDER_PIPELINE2_MIN_BYTES,
    CREATE_COMPUTE_PIPELINE2_MIN_BYTES,
    decodeCreateRenderPipeline2Header,
    decodeCreateComputePipeline2Header,
    buildRenderPipelineDescriptor,
    createRenderPipeline,
    createComputePipeline,
    handleV1CreateComputePipeline,
  } = packetCodecMod;

  const shortView = new DataView(new ArrayBuffer(8));
  assert.equal(decodeCreateRenderPipeline2Header(shortView, 0), null);
  assert.equal(decodeCreateComputePipeline2Header(shortView, 0), null);

  const okRenderBuf = new ArrayBuffer(CREATE_RENDER_PIPELINE2_MIN_BYTES);
  const okRenderView = new DataView(okRenderBuf);
  assert.equal(decodeCreateRenderPipeline2Header(okRenderView, -1), null);
  assert.equal(decodeCreateRenderPipeline2Header(okRenderView, 1), null);
  assert.equal(decodeCreateRenderPipeline2Header(okRenderView, Number.MAX_SAFE_INTEGER), null);
  assert.equal(decodeCreateRenderPipeline2Header(okRenderView, 0.5), null);

  // Detached buffer rejection (works on Node 20+ via structuredClone transfer).
  const detachBuf = (buf) => {
    if (typeof structuredClone === 'function') {
      structuredClone(buf, { transfer: [buf] });
    } else if (typeof buf.transfer === 'function') {
      buf.transfer();
    }
  };
  const detachedRenderBuf = new ArrayBuffer(CREATE_RENDER_PIPELINE2_MIN_BYTES);
  const detachedRenderView = new DataView(detachedRenderBuf);
  detachBuf(detachedRenderBuf);
  assert.equal(decodeCreateRenderPipeline2Header(detachedRenderView, 0), null);

  const detachedComputeBuf = new ArrayBuffer(CREATE_COMPUTE_PIPELINE2_MIN_BYTES);
  const detachedComputeView = new DataView(detachedComputeBuf);
  detachBuf(detachedComputeBuf);
  assert.equal(decodeCreateComputePipeline2Header(detachedComputeView, 0), null);

  // Packet handlers return null/false and set _packetError instead of throwing RangeError.
  const mockHandler = {
    _packetError: null,
    _lastBuiltRenderPipelineAutoLayout: null,
    _layoutFor: () => 'auto',
    _ensureShaderModule: () => null,
    buildRenderPipelineDescriptor: () => null,
  };
  assert.equal(buildRenderPipelineDescriptor(mockHandler, shortView, 0), null);
  assert.match(mockHandler._packetError, /truncated or invalid CreateRenderPipeline2/i);

  mockHandler._packetError = null;
  assert.equal(createRenderPipeline(mockHandler, shortView, 0), false);
  assert.match(mockHandler._packetError, /truncated or invalid CreateRenderPipeline2/i);

  mockHandler._packetError = null;
  assert.equal(createComputePipeline(mockHandler, shortView, 0), false);
  assert.match(mockHandler._packetError, /truncated or invalid CreateComputePipeline2/i);

  mockHandler._packetError = null;
  const tinyV1View = new DataView(new ArrayBuffer(4));
  let origCalled = false;
  handleV1CreateComputePipeline(mockHandler, () => { origCalled = true; }, tinyV1View, 0);
  assert.equal(origCalled, false);
  assert.match(mockHandler._packetError, /truncated or invalid v1 CreateComputePipeline/i);
});

test('pipeline_packet_codec: invalidates cached compat shader modules on device loss and supports hex WGSL literals', () => {
  const {
    resolveInterstageCompatModules,
    parseWgslBindingsByGroup,
    parseWgslBufferMinBindingSizes,
    parseWgslFragmentOutputLocations,
    resetParsedWgslCaches,
  } = packetCodecMod;

  resetParsedWgslCaches();

  // Hex @group/@binding/@location and array<vec4<f32>, 0x10u> support + Set mutation safety.
  const hexWgsl = `
struct Ubo {
  data: array<vec4<f32>, 0x10u>,
}
@group(0x0u) @binding(0x2u) var<uniform> ubo: Ubo;
@fragment
fn fs_main() -> @location(0x1u) vec4<f32> {
  return ubo.data[0];
}
`;
  const byGroup = parseWgslBindingsByGroup(hexWgsl);
  assert.deepEqual(byGroup.get(0), [{ binding: 2, kind: 'uniform' }]);
  const minSizes = parseWgslBufferMinBindingSizes(hexWgsl);
  assert.equal(minSizes.get(2), 256);

  const locs1 = parseWgslFragmentOutputLocations(hexWgsl, 'fs_main');
  assert.deepEqual(Array.from(locs1), [1]);
  locs1.add(7); // Mutating returned Set must never poison cached entry.
  const locs2 = parseWgslFragmentOutputLocations(hexWgsl, 'fs_main');
  assert.deepEqual(Array.from(locs2), [1]);

  // Device-loss invalidation for _interstageCompatCache: new device must never receive old device's GPUShaderModule.
  const vsWgsl = `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}
@vertex fn vs_main() -> VsOut {
  var o: VsOut;
  o.pos = vec4<f32>(0.0);
  o.uv = vec2<f32>(0.0);
  return o;
}
`;
  const psWgsl = `
@fragment fn fs_main(@location(0) @interpolate(flat) uv: vec2<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(uv, 0.0, 1.0);
}
`;
  const dev1 = makeMockDevice('dev1');
  const dev2 = makeMockDevice('dev2');
  const handler = { device: dev1, telemetry: {} };
  const vs = { module: { __tag: 'orig-vs' }, resolvedHash: '0x0000000000001111' };
  const fsEntry = { module: { __tag: 'orig-fs' }, resolvedHash: '0x0000000000002222' };

  const res1 = resolveInterstageCompatModules(
    handler, 1, vs, 'vs_main', 2, fsEntry, 'fs_main', null, null, vsWgsl, psWgsl
  );
  assert.equal(res1.patched, true);
  assert.equal(res1.vertexModule.__tag, 'dev1');

  // Switch device after device loss without manually clearing handler._interstageCompatCache.
  handler.device = dev2;
  const res2 = resolveInterstageCompatModules(
    handler, 1, vs, 'vs_main', 2, fsEntry, 'fs_main', null, null, vsWgsl, psWgsl
  );
  assert.equal(res2.patched, true);
  assert.equal(res2.vertexModule.__tag, 'dev2', 'must recompile on new device rather than returning lost-device module');
  assert.notEqual(res2.vertexModule, res1.vertexModule);
});

// ============================================================================
// 4. pipeline_wgsl_compat: bit-exactness, idempotency, BOM, comments, 37k bounds
// ============================================================================

test('pipeline_wgsl_compat: interstage & MRT patches are bit-exact, idempotent, BOM-safe, and ignore commented @early_depth_test', () => {
  const {
    patchInterstageWgsl,
    patchFragmentTargetsWgsl,
    parseInterstageInterface,
    detachInterstageInterface,
  } = wgslCompatMod;

  // 1) Bit-exact f32 <-> u32 bitcast + component widen + idempotency on 2nd pass.
  const vsFloat = `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0x0u) packed: vec2<f32>,
}
@vertex fn vs_main() -> VsOut {
  var o: VsOut;
  o.pos = vec4<f32>(0.0);
  o.packed = vec2<f32>(-0.0, 1.0);
  return o;
}
`;
  const psUint = `
@fragment fn fs_main(@location(0) @interpolate(flat) packed: vec4<u32>, @location(1) extra: vec2<f16>) -> @location(0) vec4<f32> {
  return vec4<f32>(f32(packed.x), f32(extra.x), 0.0, 1.0);
}
`;
  const pass1 = patchInterstageWgsl(`\uFEFF${vsFloat}`, psUint);
  assert.equal(pass1.patched, true);
  assert.ok(pass1.vsCode.startsWith('\uFEFFenable f16;\n'), 'BOM must remain at byte 0 before enable f16;');
  assert.match(pass1.vsCode, /bitcast<vec4<u32>>\(/, '32-bit float->uint conversion must use bit-exact bitcast');
  assert.match(pass1.vsCode, /@location\(0\)\s+@interpolate\(flat\)/);
  assert.match(pass1.vsCode, /@location\(1\)\s+_pg6_link_loc_1:\s*vec2<f16>/);

  // Strict idempotency: running patchInterstageWgsl on its own output must be a no-op!
  const pass2 = patchInterstageWgsl(pass1.vsCode, pass1.psCode);
  assert.equal(pass2.patched, false, 'patchInterstageWgsl must be idempotent on 2nd pass');
  assert.equal(pass2.vsCode, pass1.vsCode);
  assert.equal(pass2.psCode, pass1.psCode);

  // 2) Commented-out @early_depth_test must NEVER be uncommented/injected by patchFragmentTargetsWgsl,
  //    and MRT patching must be strictly idempotent!
  const fsWithCommentedAttr = `
// @early_depth_test(force)
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(uv, 0.0, 1.0);
}
`;
  const mrtTargets = [{ format: 'rgba32uint', writeMask: 0xf }];
  const mrt1 = patchFragmentTargetsWgsl(fsWithCommentedAttr, mrtTargets);
  assert.equal(mrt1.patched, true);
  assert.match(mrt1.psCode, /bitcast<vec4<u32>>\(/);
  assert.equal(
    /^\s*@early_depth_test/m.test(mrt1.psCode),
    false,
    'commented-out @early_depth_test must not be emitted as an active attribute'
  );

  const mrt2 = patchFragmentTargetsWgsl(mrt1.psCode, mrtTargets);
  assert.equal(mrt2.patched, false, 'patchFragmentTargetsWgsl must be idempotent on 2nd pass');
  assert.equal(mrt2.psCode, mrt1.psCode);

  // 3) detachInterstageInterface preserves detached attribute args (e.g. perspective, centroid).
  const psInterp = `
@fragment fn fs_main(@location(0) @interpolate(perspective, centroid) uv: vec2<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(uv, 0.0, 1.0);
}
`;
  const parsedIface = parseInterstageInterface(psInterp, 'fragment');
  const detached = detachInterstageInterface(parsedIface);
  const interpAttr = detached.locations.get(0).attrs.find((a) => a.name === 'interpolate');
  assert.ok(interpAttr);
  assert.equal(interpAttr.args, 'perspective, centroid');
});

test('pipeline_wgsl_compat: bounds global shader source LRU by entry count (37k-shader heap safety) and resets cleanly', () => {
  const {
    DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES,
    registerShaderModuleSource,
    getRegisteredShaderModuleSource,
    getRegisteredShaderModuleSummary,
    parseFragmentOutputs,
    resetCompatCaches,
  } = wgslCompatMod;

  resetCompatCaches();

  // Register 1,500 tiny 80-byte modules (< 150 KiB total, well below 8 MiB byte cap):
  // entry-count cap (1024) must still evict the oldest modules so 37k small shaders never pin handles.
  const tinyWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const mods = [];
  const total = DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES + 250;
  for (let i = 0; i < total; i += 1) {
    const mod = { id: i };
    mods.push(mod);
    registerShaderModuleSource(mod, tinyWgsl);
  }
  // Oldest module's raw source must have been evicted while its compact WeakMap summary stays intact.
  assert.equal(getRegisteredShaderModuleSource(mods[0]), null);
  assert.ok(getRegisteredShaderModuleSummary(mods[0]));
  // Newest module's raw source is still retained.
  assert.equal(getRegisteredShaderModuleSource(mods[total - 1]), tinyWgsl);

  // parseFragmentOutputs works repeatedly with dynamic entryPoint queries without unbounded bucket growth.
  for (let i = 0; i < 40; i += 1) {
    const out = parseFragmentOutputs(tinyWgsl, `ep_${i}`);
    assert.ok(out);
    assert.equal(out.locations.size, 1);
  }

  resetCompatCaches();
  assert.equal(getRegisteredShaderModuleSource(mods[total - 1]), null);
});

// ============================================================================
// 5. Classic Web Worker (importScripts) + Node CommonJS dual compatibility
// ============================================================================

test('all 4 hardened modules load cleanly (including double importScripts) in classic Web Worker VM with zero lexical leaks', () => {
  const workersDir = path.resolve(
    path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
    '../web/workers'
  );
  const sandbox = {
    performance,
    Date,
    TextEncoder,
    TextDecoder,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...urls) => {
    for (const u of urls) {
      const src = fs.readFileSync(path.join(workersDir, path.basename(u)), 'utf8');
      vm.runInContext(src, sandbox, { filename: path.basename(u) });
    }
  };
  vm.createContext(sandbox);

  const loadOrder = [
    './wgpu_enum_tables.js',
    './render_pass_packet_codec.js',
    './pipeline_wgsl_compat.js',
    './pipeline_packet_codec.js',
    './pso_prewarmer.js',
    './prewarm_bridge.js',
  ];
  // Load twice to verify classic Worker reload idempotency (no top-level const/let SyntaxError).
  sandbox.importScripts(...loadOrder);
  sandbox.importScripts(...loadOrder);

  assert.equal(typeof sandbox.PlayGta6PsoPrewarmer.PsoPrewarmer, 'function');
  assert.equal(typeof sandbox.PlayGta6PrewarmBridge.attachPrewarmBridge, 'function');
  assert.equal(typeof sandbox.PlayGta6PrewarmBridge.PrewarmBridge, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelinePacketCodec.decodeCreateRenderPipeline2Header, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelinePacketCodec.resetParsedWgslCaches, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWgslCompat.patchInterstageWgsl, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWgslCompat.patchFragmentTargetsWgsl, 'function');
  assert.equal(sandbox.PlayGta6PipelineWgslCompat.DEFAULT_MAX_RETAINED_WGSL_SOURCE_ENTRIES, 1024);

  // Zero leaked internal helpers on global scope.
  assert.equal(sandbox._scratchRenderHeader, undefined);
  assert.equal(sandbox.buildTaskDedupKey, undefined);
  assert.equal(sandbox.applyTextEditsDescending, undefined);
});
