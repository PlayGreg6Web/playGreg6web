// Regression tests for Chrome Iter 60 root causes:
//   1. Deferred-build render & compute pipelines whose ranged shaders are evicted by ShaderModuleLru
//      await `_inFlightRangedShaders` re-fetch, pin stage A immediately while stage B fetches,
//      compile cleanly, and are NEVER silently cancelled as DELETED.
//   2. Detached-module (`reattachDetachedStageModule` / `reattachDetachedStagesForStart`) also pins
//      stage A immediately upon arrival before Promise.all finishes waiting for stage B.
//   3. Genuine `rangedFailed`, `oversizedRejected`, or destroyed-token pipelines cleanly cancel
//      without hanging or leaking LRU pins.
//   4. Interstage-patched fragment shader modules preserve `__pg6Shader` (`hash` + `bytes`) so
//      AsyncPipelineCache logs exact metadata and detects mega-shaders (>= 64 KiB) properly.
//   5. `wgpu_worker_init.js` defaults `maxLivePackShaderModules` to 128 while preserving the
//      12 MiB WGSL byte cap and honoring explicit overrides (including `null` -> Infinity).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  SHADER_STAGE,
  formatHashHex,
  buildWgslPackBuffer,
  WgslPackCache,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const deferredWaiter = require('../web/workers/pipeline_deferred_stage_waiter.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { DEFAULT_MAX_LIVE_SHADER_MODULES, DEFAULT_MAX_WGSL_BYTES } = require('../web/workers/shader_module_lru.js');
const { WgpuCommandProcessor, createWgpuWorkerHandler, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

const { KEY_OFFSET, KEY_SIZE } = pipelineCodec;

function fmtCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  if (idx <= 0) throw new Error(`Unknown texture format: ${name}`);
  return idx;
}

const FMT = {
  RGBA8_UNORM: fmtCode('rgba8unorm'),
  RGBA16_FLOAT: fmtCode('rgba16float'),
};

function concat(...arrays) {
  const total = arrays.reduce((sum, a) => sum + a.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function packet(opcode, payload) {
  const p = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(8 + p.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, p.byteLength, true);
  buf.set(p, 8);
  return buf;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const v = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) {
    v.setUint32(i * 4, words[i], true);
  }
  return packet(opcode, new Uint8Array(buf));
}

function createShaderPacket(id, stage, text) {
  const enc = new TextEncoder().encode(text);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  v.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createRenderPipeline2Packet({ id, vsId, fsId = 0, layoutId = 0, targets = [{ format: FMT.RGBA8_UNORM }] }) {
  const p = new Uint8Array(KEY_OFFSET + KEY_SIZE);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  const k = KEY_OFFSET;
  v.setUint32(k + 20, targets.length, true);
  for (let i = 0; i < targets.length && i < 8; i += 1) {
    const tb = k + 24 + i * 12;
    v.setUint8(tb + 0, targets[i].format);
    v.setUint8(tb + 2, 0x0f);
  }
  v.setUint8(k + 152, 3); // triangle-list
  v.setUint32(k + 160, 1, true); // sampleCount
  v.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function createControlledDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createMockWebGpu({ asyncControlled = true } = {}) {
  let nextId = 1;
  const pendingAsync = [];
  const createdShaders = [];
  const createdRenderDescriptors = [];
  const createdComputeDescriptors = [];

  const device = {
    features: new Set(),
    limits: {},
    createShaderModule(desc) {
      const mod = { kind: 'GPUShaderModule', id: nextId++, label: desc.label || null, code: desc.code };
      createdShaders.push(mod);
      return mod;
    },
    createRenderPipeline(desc) {
      createdRenderDescriptors.push(desc);
      return { kind: 'GPURenderPipeline', id: nextId++, desc, getBindGroupLayout: (i) => ({ i }) };
    },
    createComputePipeline(desc) {
      createdComputeDescriptors.push(desc);
      return { kind: 'GPUComputePipeline', id: nextId++, desc, getBindGroupLayout: (i) => ({ i }) };
    },
    createRenderPipelineAsync(desc) {
      createdRenderDescriptors.push(desc);
      const pipeline = { kind: 'GPURenderPipeline', id: nextId++, desc, getBindGroupLayout: (i) => ({ i }) };
      if (!asyncControlled) return Promise.resolve(pipeline);
      const d = createControlledDeferred();
      pendingAsync.push({ kind: 'render', desc, pipeline, resolve: () => d.resolve(pipeline), reject: d.reject });
      return d.promise;
    },
    createComputePipelineAsync(desc) {
      createdComputeDescriptors.push(desc);
      const pipeline = { kind: 'GPUComputePipeline', id: nextId++, desc, getBindGroupLayout: (i) => ({ i }) };
      if (!asyncControlled) return Promise.resolve(pipeline);
      const d = createControlledDeferred();
      pendingAsync.push({ kind: 'compute', desc, pipeline, resolve: () => d.resolve(pipeline), reject: d.reject });
      return d.promise;
    },
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  return { device, ctx, pendingAsync, createdShaders, createdRenderDescriptors, createdComputeDescriptors };
}

/**
 * Controlled ranged WGSL pack cache double: supports `has()`, `getShaderMetadata()`, and
 * per-hash deferred `getWgslAsync(hash)` so tests can precisely interleave stage A arrival,
 * aggressive `ShaderModuleLru` eviction, and stage B arrival.
 */
function createControlledRangedPackCache(entriesByHex) {
  const deferreds = new Map();
  const fetchCounts = new Map();
  return {
    fetchCounts,
    getDeferred(hex) {
      return deferreds.get(hex) || null;
    },
    has(key) {
      return Object.prototype.hasOwnProperty.call(entriesByHex, key);
    },
    getShaderMetadata(key) {
      const rec = entriesByHex[key];
      return rec ? { length: rec.wgsl.length, stage: rec.stage } : null;
    },
    getWgslAsync(key) {
      fetchCounts.set(key, (fetchCounts.get(key) || 0) + 1);
      const d = createControlledDeferred();
      deferreds.set(key, d);
      return d.promise;
    },
  };
}

async function flushMicrotasks(turns = 6) {
  for (let i = 0; i < turns; i += 1) {
    await new Promise((r) => setTimeout(r, 0));
  }
}

// =============================================================================
// 1. Queued lazy render pipeline whose VS/FS ranged shaders were LRU-evicted
// =============================================================================

test('Fix 1 (render _deferredBuild): LRU-evicted ranged VS+FS await re-fetch, pin stage A while stage B fetches, and never cancel as DELETED', async () => {
  const VS_HEX = formatHashHex(0x1111000000000001n);
  const FS_HEX = formatHashHex(0x1111000000000002n);
  const VS_WGSL = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }\n';
  const FS_WGSL = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.5, 0.25, 1.0); }\n';

  const rangedPack = createControlledRangedPackCache({
    [VS_HEX]: { stage: SHADER_STAGE.VERTEX, wgsl: VS_WGSL },
    [FS_HEX]: { stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
  });

  // Also include one sync pack shader to saturate AsyncPipelineCache capacity=1.
  const SYNC_HASH = 0x2222000000000001n;
  const SYNC_HEX = formatHashHex(SYNC_HASH);
  const syncPack = new WgslPackCache();
  syncPack.loadPackBuffer(
    buildWgslPackBuffer([
      {
        hash: SYNC_HASH,
        stage: SHADER_STAGE.COMPUTE,
        wgsl: '@compute @workgroup_size(1) fn cs_main() {}\n',
      },
    ]),
    'blocker.wgsl.pack'
  );

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: rangedPack,
    asyncPipelineCache: asyncCache,
    enableShaderFallback: false,
    lazyShaderCompile: 'pack',
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Occupy the single compile slot so our render pipeline queues in `_deferredBuild` mode.
  const blockerJob = asyncCache.compileComputePipeline(9001, {
    layout: 'auto',
    compute: { module: gpu.device.createShaderModule({ code: '@compute @workgroup_size(1) fn cs_main() {}' }), entryPoint: 'cs_main' },
  });
  assert.equal(asyncCache.isAtCapacity(), true);

  // Register lazy pack shaders VS=10 and FS=11 (not yet materialized -> triggers `_deferredBuild` path).
  processor.shaderModules.set(10, {
    module: null,
    stage: SHADER_STAGE.VERTEX,
    code: VS_WGSL,
    codeLen: VS_WGSL.length,
    source: 'pack',
    hashHex: VS_HEX,
    requestedHash: VS_HEX,
    resolvedHash: VS_HEX,
    entryPoint: 'vs_main',
  });
  processor.shaderModules.set(11, {
    module: null,
    stage: SHADER_STAGE.FRAGMENT,
    code: FS_WGSL,
    codeLen: FS_WGSL.length,
    source: 'pack',
    hashHex: FS_HEX,
    requestedHash: FS_HEX,
    resolvedHash: FS_HEX,
    entryPoint: 'fs_main',
  });
  processor._shaderModuleGenerations.set(10, 1);
  processor._shaderModuleGenerations.set(11, 2);

  // Enqueue render pipeline 500 -> enters `_deferredBuild` because asyncCache is at capacity!
  processor.executeCommandBuffer(createRenderPipeline2Packet({ id: 500, vsId: 10, fsId: 11 }));
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.pendingAsyncRenderPipelines.has(500), true);

  // Simulate ShaderModuleLru having evicted BOTH VS=10 and FS=11 to ranged-lazy while pipe 500 sat in queue!
  for (const [sid, stage, hex] of [[10, SHADER_STAGE.VERTEX, VS_HEX], [11, SHADER_STAGE.FRAGMENT, FS_HEX]]) {
    const entry = processor.shaderModules.get(sid);
    entry.module = null;
    entry.code = null;
    entry._evictedByLru = true;
    entry.pendingRanged = true;
    entry.lazyRanged = {
      stage,
      lookupHashHex: hex,
      shaderGen: processor._shaderModuleGenerations.get(sid),
      packCache: rangedPack,
      lookupKey: hex,
    };
  }

  // Finish the blocker -> AsyncPipelineCache._pump() starts pipe 500's onStart -> _deferredBuild!
  assert.equal(gpu.pendingAsync.length, 1);
  gpu.pendingAsync[0].resolve();
  await blockerJob;
  await flushMicrotasks();

  // MUST NOT be cancelled! Both VS=10 and FS=11 must now be fetching in `_inFlightRangedShaders` and slot-boosted.
  assert.equal(handler.pendingAsyncRenderPipelines.has(500), true, 'pipeline 500 must stay pending while ranged shaders re-fetch');
  assert.equal(rangedPack.fetchCounts.get(VS_HEX), 1, 'VS ranged re-fetch triggered');
  assert.equal(rangedPack.fetchCounts.get(FS_HEX), 1, 'FS ranged re-fetch triggered');
  assert.ok(processor._slotAwaitedRangedShaderBoosts >= 2, 'both stages boosted via markRangedShaderAwaitedBySlot');

  // Resolve VS (stage A) FIRST while FS (stage B) is still in flight!
  rangedPack.getDeferred(VS_HEX).resolve(VS_WGSL);
  await flushMicrotasks();

  // Stage A MUST be pinned IMMEDIATELY upon arrival so aggressive LRU eviction cannot evict it while stage B fetches!
  assert.equal(processor._shaderModuleLru.isPinned(10), true, 'VS stage A must be pinned immediately upon arrival');
  processor._evictColdShaderModules(0);
  assert.ok(processor.shaderModules.get(10).module, 'pinned VS stage A must survive aggressive LRU eviction while FS fetches');

  // Now resolve FS (stage B) -> descriptor builds and createRenderPipelineAsync is issued!
  rangedPack.getDeferred(FS_HEX).resolve(FS_WGSL);
  await flushMicrotasks();

  assert.equal(gpu.pendingAsync.length, 2, 'pipe 500 must reach createRenderPipelineAsync');
  assert.equal(gpu.pendingAsync[1].kind, 'render');
  assert.equal(processor._shaderModuleLru.isPinned(10), true, 'VS pinned while createRenderPipelineAsync is in flight');
  assert.equal(processor._shaderModuleLru.isPinned(11), true, 'FS pinned while createRenderPipelineAsync is in flight');

  // Resolve createRenderPipelineAsync -> pipeline 500 installs and ALL pins drop to 0!
  gpu.pendingAsync[1].resolve();
  await asyncCache.whenIdle();
  await flushMicrotasks();

  assert.ok(processor.pipelines.has(500), 'pipeline 500 must be installed in processor.pipelines');
  assert.equal(handler.telemetry.asyncPipelineFailures, 0);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0, 'zero LRU pins may remain after settlement');

  processor.destroy();
});

// =============================================================================
// 2. Queued lazy compute pipeline whose CS ranged shader was LRU-evicted
// =============================================================================

test('Fix 1 (compute _deferredBuild): LRU-evicted ranged CS awaits re-fetch, compiles cleanly, and never cancels as DELETED', async () => {
  const CS_HEX = formatHashHex(0x3333000000000001n);
  const CS_WGSL = '@compute @workgroup_size(4) fn cs_main() {}\n';
  const rangedPack = createControlledRangedPackCache({
    [CS_HEX]: { stage: SHADER_STAGE.COMPUTE, wgsl: CS_WGSL },
  });

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: rangedPack,
    asyncPipelineCache: asyncCache,
    enableShaderFallback: false,
    lazyShaderCompile: 'pack',
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Occupy single slot so compute pipeline 600 queues with `_deferredBuild`.
  const blocker = asyncCache.compileComputePipeline(9002, {
    layout: 'auto',
    compute: { module: gpu.device.createShaderModule({ code: CS_WGSL }), entryPoint: 'cs_main' },
  });

  processor.shaderModules.set(20, {
    module: null,
    stage: SHADER_STAGE.COMPUTE,
    code: CS_WGSL,
    codeLen: CS_WGSL.length,
    source: 'pack',
    hashHex: CS_HEX,
    requestedHash: CS_HEX,
    resolvedHash: CS_HEX,
    entryPoint: 'cs_main',
  });
  processor._shaderModuleGenerations.set(20, 1);

  processor.executeCommandBuffer(createComputePipeline2Packet(600, 20, 0));
  assert.equal(handler.pendingAsyncComputePipelines.has(600), true);

  // Evict CS=20 to ranged-lazy before pipeline 600 starts.
  const csEntry = processor.shaderModules.get(20);
  csEntry.module = null;
  csEntry.code = null;
  csEntry._evictedByLru = true;
  csEntry.pendingRanged = true;
  csEntry.lazyRanged = {
    stage: SHADER_STAGE.COMPUTE,
    lookupHashHex: CS_HEX,
    shaderGen: 1,
    packCache: rangedPack,
    lookupKey: CS_HEX,
  };

  gpu.pendingAsync[0].resolve();
  await blocker;
  await flushMicrotasks();

  assert.equal(handler.pendingAsyncComputePipelines.has(600), true, 'compute pipeline 600 must await CS re-fetch');
  assert.equal(rangedPack.fetchCounts.get(CS_HEX), 1);

  rangedPack.getDeferred(CS_HEX).resolve(CS_WGSL);
  await flushMicrotasks();

  assert.equal(gpu.pendingAsync.length, 2);
  assert.equal(gpu.pendingAsync[1].kind, 'compute');
  assert.equal(processor._shaderModuleLru.isPinned(20), true);

  gpu.pendingAsync[1].resolve();
  await asyncCache.whenIdle();
  await flushMicrotasks();

  assert.ok(processor.computePipelines.has(600), 'compute pipeline 600 must be installed');
  assert.equal(handler.telemetry.asyncPipelineFailures, 0);
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  processor.destroy();
});

// =============================================================================
// 3. Detached-module reattach pins stage A immediately while stage B fetches
// =============================================================================

test('Fix 1 (reattachDetachedStagesForStart): pins stage A immediately on resolve so LRU cannot evict it while stage B fetches', async () => {
  const VS_HEX = formatHashHex(0x4444000000000001n);
  const FS_HEX = formatHashHex(0x4444000000000002n);
  const VS_WGSL = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }\n';
  const FS_WGSL = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.4, 0.6, 1.0); }\n';

  const rangedPack = createControlledRangedPackCache({
    [VS_HEX]: { stage: SHADER_STAGE.VERTEX, wgsl: VS_WGSL },
    [FS_HEX]: { stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
  });

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: rangedPack,
    asyncPipelineCache: asyncCache,
    enableShaderFallback: false,
    lazyShaderCompile: false,
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Occupy single slot.
  const blocker = asyncCache.compileComputePipeline(9003, {
    layout: 'auto',
    compute: { module: gpu.device.createShaderModule({ code: '@compute @workgroup_size(1) fn cs_main() {}' }), entryPoint: 'cs_main' },
  });

  // Compile VS=30 & FS=31 eagerly (live modules -> enters detached-descriptor path on queue!).
  const vsMod = gpu.device.createShaderModule({ code: VS_WGSL });
  const fsMod = gpu.device.createShaderModule({ code: FS_WGSL });
  const vsEntry = {
    module: vsMod, stage: SHADER_STAGE.VERTEX, code: VS_WGSL, codeLen: VS_WGSL.length,
    source: 'pack', hashHex: VS_HEX, requestedHash: VS_HEX, resolvedHash: VS_HEX, entryPoint: 'vs_main',
  };
  const fsEntry = {
    module: fsMod, stage: SHADER_STAGE.FRAGMENT, code: FS_WGSL, codeLen: FS_WGSL.length,
    source: 'pack', hashHex: FS_HEX, requestedHash: FS_HEX, resolvedHash: FS_HEX, entryPoint: 'fs_main',
  };
  processor.shaderModules.set(30, vsEntry);
  processor.shaderModules.set(31, fsEntry);
  processor._shaderModuleGenerations.set(30, 1);
  processor._shaderModuleGenerations.set(31, 2);
  processor._noteShaderModuleLive(30, vsEntry);
  processor._noteShaderModuleLive(31, fsEntry);

  // Enqueue render pipeline 700 -> stages are detached from queued descriptor.
  processor.executeCommandBuffer(createRenderPipeline2Packet({ id: 700, vsId: 30, fsId: 31 }));
  assert.equal(asyncCache._queue.length, 1);
  assert.equal(asyncCache._queue[0].descriptor.vertex.module, null);
  assert.equal(asyncCache._queue[0].descriptor.fragment.module, null);

  // Evict both stages to ranged-lazy via real ShaderModuleLru eviction!
  processor._evictColdShaderModules(0);
  assert.equal(vsEntry.module, null);
  assert.equal(fsEntry.module, null);
  assert.ok(vsEntry.lazyRanged);
  assert.ok(fsEntry.lazyRanged);

  // Release blocker -> pipe 700 starts reattaching both stages.
  gpu.pendingAsync[0].resolve();
  await blocker;
  await flushMicrotasks();

  // Resolve VS first while FS stays pending.
  rangedPack.getDeferred(VS_HEX).resolve(VS_WGSL);
  await flushMicrotasks();

  assert.equal(processor._shaderModuleLru.isPinned(30), true, 'detached VS must be pinned immediately upon arrival');
  processor._evictColdShaderModules(0);
  assert.ok(processor.shaderModules.get(30).module, 'pinned detached VS must not be evicted while FS is still fetching');

  // Resolve FS -> compiles and unpins cleanly!
  rangedPack.getDeferred(FS_HEX).resolve(FS_WGSL);
  await flushMicrotasks();

  assert.equal(gpu.pendingAsync.length, 2);
  gpu.pendingAsync[1].resolve();
  await asyncCache.whenIdle();
  await flushMicrotasks();

  assert.ok(processor.pipelines.has(700));
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  processor.destroy();
});

// =============================================================================
// 4. Genuine rangedFailed & destroyed-token pipelines cancel cleanly w/ 0 pin leaks
// =============================================================================

test('Fix 1 (cancellation & failure hygiene): rangedFailed and destroyed-token pipelines return { cancel: true } without hanging or leaking pins', async () => {
  const VS_HEX = formatHashHex(0x5555000000000001n);
  const FS_FAIL_HEX = formatHashHex(0x5555000000000002n);
  const FS_DESTROY_HEX = formatHashHex(0x5555000000000003n);
  const VS_WGSL = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }\n';
  const FS_WGSL = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n';

  const rangedPack = createControlledRangedPackCache({
    [VS_HEX]: { stage: SHADER_STAGE.VERTEX, wgsl: VS_WGSL },
    [FS_FAIL_HEX]: { stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
    [FS_DESTROY_HEX]: { stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
  });

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 1 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: rangedPack,
    asyncPipelineCache: asyncCache,
    enableShaderFallback: false,
    lazyShaderCompile: 'pack',
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 4,
  });
  const handler = installRenderStatePackets(processor);

  const blocker = asyncCache.compileComputePipeline(9004, {
    layout: 'auto',
    compute: { module: gpu.device.createShaderModule({ code: '@compute @workgroup_size(1) fn cs_main() {}' }), entryPoint: 'cs_main' },
  });

  const addLazy = (id, stage, hex, wgsl) => {
    processor.shaderModules.set(id, {
      module: null, stage, code: wgsl, codeLen: wgsl.length,
      source: 'pack', hashHex: hex, requestedHash: hex, resolvedHash: hex,
      entryPoint: stage === SHADER_STAGE.VERTEX ? 'vs_main' : 'fs_main',
    });
    processor._shaderModuleGenerations.set(id, id);
  };
  addLazy(40, SHADER_STAGE.VERTEX, VS_HEX, VS_WGSL);
  addLazy(41, SHADER_STAGE.FRAGMENT, FS_FAIL_HEX, FS_WGSL);
  addLazy(42, SHADER_STAGE.FRAGMENT, FS_DESTROY_HEX, FS_WGSL);

  // Queue pipeline 800 (will hit rangedFailed on FS=41) and pipeline 801 (will be destroyed mid-fetch).
  processor.executeCommandBuffer(
    concat(
      createRenderPipeline2Packet({ id: 800, vsId: 40, fsId: 41 }),
      createRenderPipeline2Packet({ id: 801, vsId: 40, fsId: 42 })
    )
  );

  // Arm all three as LRU-evicted ranged-lazy.
  for (const [sid, stage, hex] of [
    [40, SHADER_STAGE.VERTEX, VS_HEX],
    [41, SHADER_STAGE.FRAGMENT, FS_FAIL_HEX],
    [42, SHADER_STAGE.FRAGMENT, FS_DESTROY_HEX],
  ]) {
    const e = processor.shaderModules.get(sid);
    e.module = null;
    e.code = null;
    e._evictedByLru = true;
    e.pendingRanged = true;
    e.lazyRanged = { stage, lookupHashHex: hex, shaderGen: sid, packCache: rangedPack, lookupKey: hex };
  }

  // Release blocker -> pipeline 800 starts.
  gpu.pendingAsync[0].resolve();
  await blocker;
  await flushMicrotasks();

  // VS=40 arrives and gets pinned; FS=41 fetch rejects -> rangedFailed!
  rangedPack.getDeferred(VS_HEX).resolve(VS_WGSL);
  await flushMicrotasks();
  assert.equal(processor._shaderModuleLru.isPinned(40), true, 'VS=40 temporarily pinned while FS=41 is pending');

  rangedPack.getDeferred(FS_FAIL_HEX).reject(new Error('HTTP 404 ranged fetch failed'));
  await flushMicrotasks();

  // Pipeline 800 must cleanly cancel, NOT install, and immediately move on to pipeline 801!
  assert.equal(processor.pipelines.has(800), false, 'failed pipeline 800 must not install');
  assert.equal(handler.pendingAsyncRenderPipelines.has(800), false, 'pipeline 800 must be cleaned up');

  // Pipeline 801 is now awaiting FS=42 (with VS=40 already live and temp-pinned).
  assert.equal(processor._shaderModuleLru.isPinned(40), true, 'VS=40 pinned while pipeline 801 awaits FS=42');

  // Destroy pipeline 801 while FS=42 is STILL in flight!
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [801]));
  await flushMicrotasks();

  // Pin MUST be released cleanly (zero pin leaks even while FS=42 finishes later)!
  rangedPack.getDeferred(FS_DESTROY_HEX).resolve(FS_WGSL);
  await asyncCache.whenIdle();
  await flushMicrotasks();

  assert.equal(processor.pipelines.has(801), false, 'destroyed pipeline 801 must not install');
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0, 'zero LRU pins leaked after failure + destroy');

  processor.destroy();
});

// =============================================================================
// 5. Interstage-patched fragment shader preserves `__pg6Shader` & mega-shader detection
// =============================================================================

test('Fix 2: interstage-patched fragment shader preserves __pg6Shader (hash + bytes) on create & cache hit so AsyncPipelineCache detects >= 64 KiB mega-shaders', async () => {
  // VS outputs @location(0) vec4<f32>, FS expects @location(0) vec4<f32> AND missing @location(1) vec4<f32>
  // (forces patchInterstageWgsl to synthesize patchedFsModule) padded to > 120 KiB like HDR deferred lighting!
  const VS_WGSL = `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec4<f32>,
};
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  var o: VsOut;
  o.pos = vec4<f32>(f32(i), 0.0, 0.0, 1.0);
  o.uv = vec4<f32>(0.0);
  return o;
}
`;
  const padComment = `// ${'P'.repeat(128 * 1024)}\n`;
  const FS_WGSL = `${padComment}
@fragment fn fs_main(@location(0) uv: vec4<f32>, @location(1) extra_in: vec4<f32>) -> @location(0) vec4<f32> {
  return uv + extra_in;
}
`;
  const VS_HASH = 0x6666000000000001n;
  const FS_HASH = 0x6666000000000002n;
  const VS_HEX = formatHashHex(VS_HASH);
  const FS_HEX = formatHashHex(FS_HASH);

  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(
    buildWgslPackBuffer([
      { hash: VS_HASH, stage: SHADER_STAGE.VERTEX, wgsl: VS_WGSL },
      { hash: FS_HASH, stage: SHADER_STAGE.FRAGMENT, wgsl: FS_WGSL },
    ]),
    'hdr-interstage.wgsl.pack'
  );

  const gpu = createMockWebGpu({ asyncControlled: true });
  const asyncCache = new AsyncPipelineCache({
    device: gpu.device,
    maxConcurrentCompiles: 3,
    megaShaderWgslBytes: 64 * 1024,
  });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache: asyncCache,
    enableShaderFallback: false,
    lazyShaderCompile: false,
  });
  const handler = installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createShaderPacket(100, 0, VS_HEX),
      createShaderPacket(101, 1, FS_HEX),
      createRenderPipeline2Packet({ id: 1000, vsId: 100, fsId: 101, targets: [{ format: FMT.RGBA16_FLOAT }] }),
      // Second distinct pipeline using the SAME (VS, FS) pair -> exercises `_interstageCompatCache` cache hit!
      createRenderPipeline2Packet({ id: 1001, vsId: 100, fsId: 101, targets: [{ format: FMT.RGBA8_UNORM }] })
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.ok(handler.telemetry.interstagePatchedPipelines >= 2, 'both pipelines must use interstage-patched FS');
  assert.ok(handler.telemetry.interstageRemapCacheHits >= 1, 'second pipeline must hit _interstageCompatCache');

  // Because patchedFsModule preserves `__pg6Shader` (~128 KiB >= 64 KiB mega threshold), AsyncPipelineCache
  // MUST serialize the two mega-shader compiles (only 1 active in flight at a time, NOT 2 simultaneously!).
  assert.equal(gpu.pendingAsync.length, 1, 'mega-shader interstage-patched pipelines must serialize to 1 in-flight');
  const firstDesc = gpu.pendingAsync[0].desc;
  const patchedFsMod = firstDesc.fragment.module;
  assert.ok(patchedFsMod.__pg6Shader, 'interstage-patched FS module must carry __pg6Shader metadata');
  assert.equal(patchedFsMod.__pg6Shader.hash, FS_HEX);
  assert.ok(patchedFsMod.__pg6Shader.bytes >= 128 * 1024, `expected >= 128 KiB bytes, got ${patchedFsMod.__pg6Shader.bytes}`);

  // Verify AsyncPipelineCache recorded exact mega-shader stats and `fs=<FS_HEX>:<bytes>` (not `fs=?:?`).
  assert.equal(asyncCache._megaInFlight, 1);
  assert.equal(asyncCache._megaShaderCompiles, 1);
  const activeJob = asyncCache._entries.get(1000).job;
  assert.ok(
    typeof activeJob.shaders === 'string' && activeJob.shaders.includes(`fs=${FS_HEX}:${patchedFsMod.__pg6Shader.bytes}`),
    `expected job.shaders to include fs=${FS_HEX}:${patchedFsMod.__pg6Shader.bytes}, got ${activeJob.shaders}`
  );

  // Complete first pipeline -> second (cache-hit patched FS) starts and ALSO has identical `__pg6Shader`!
  gpu.pendingAsync[0].resolve();
  await flushMicrotasks();

  assert.equal(gpu.pendingAsync.length, 2);
  const cachedPatchedFsMod = gpu.pendingAsync[1].desc.fragment.module;
  assert.strictEqual(cachedPatchedFsMod, patchedFsMod, 'second pipeline reuses cached interstage-patched FS');
  assert.equal(cachedPatchedFsMod.__pg6Shader.hash, FS_HEX);
  assert.equal(cachedPatchedFsMod.__pg6Shader.bytes, patchedFsMod.__pg6Shader.bytes);
  assert.equal(asyncCache._megaShaderCompiles, 2);

  gpu.pendingAsync[1].resolve();
  await asyncCache.whenIdle();
  await flushMicrotasks();
  assert.ok(processor.pipelines.has(1000));
  assert.ok(processor.pipelines.has(1001));

  processor.destroy();
});

// =============================================================================
// 6. Fix 3: wgpu_worker_init defaults maxLivePackShaderModules=4096 & maxResidentWgslBytes=256 MiB
// =============================================================================

test('Fix 3: wgpu_worker_init passes maxLivePackShaderModules=4096 and 256 MiB WGSL cap by default while preserving explicit overrides', async () => {
  // Standalone ShaderModuleLru default remains untouched (32, 12 MiB).
  assert.equal(DEFAULT_MAX_LIVE_SHADER_MODULES, 32);
  assert.equal(DEFAULT_MAX_WGSL_BYTES, 12 * 1024 * 1024);

  const makeInit = async (initExtra = {}) => {
    const gpu = createMockWebGpu({ asyncControlled: false });
    const fakeAdapter = {
      features: new Set(),
      limits: {},
      info: { vendor: 'mock', architecture: 'test' },
      requestDevice: async () => gpu.device,
    };
    const fakeNavigator = {
      gpu: {
        requestAdapter: async () => fakeAdapter,
        getPreferredCanvasFormat: () => 'bgra8unorm',
      },
    };
    const fakeCanvas = {
      width: 1280,
      height: 720,
      getContext: () => gpu.ctx,
    };
    const posted = [];
    const workerHandler = createWgpuWorkerHandler({
      postMessage: (m) => posted.push(m),
      enableSwapchain: false,
      enableShaderFallback: false,
      enablePipelineCache: false,
      enableResourceReplay: false,
    });
    const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', {
      value: fakeNavigator,
      configurable: true,
      writable: true,
    });
    try {
      await workerHandler.handleMessage({ init: true, canvas: fakeCanvas, width: 1280, height: 720, ...initExtra });
    } finally {
      if (prevNavDesc) Object.defineProperty(globalThis, 'navigator', prevNavDesc);
      else delete globalThis.navigator;
    }
    return workerHandler.processor;
  };

  const defaultProc = await makeInit();
  const defaultStats = defaultProc.getShaderModuleLruStats();
  assert.equal(defaultStats.maxLive, 4096, 'live worker init should default ShaderModuleLru maxLive to 4096');
  assert.equal(defaultStats.maxWgslBytes, 256 * 1024 * 1024, 'live worker init should default WGSL byte budget to 256 MiB');
  defaultProc.destroy();

  const unlimitedProc = await makeInit({ maxLivePackShaderModules: null, maxResidentWgslBytes: null });
  assert.equal(unlimitedProc.getShaderModuleLruStats().maxLive, Infinity, 'explicit null must still mean Infinity');
  assert.equal(unlimitedProc.getShaderModuleLruStats().maxWgslBytes, Infinity, 'explicit null WGSL budget must mean Infinity');
  unlimitedProc.destroy();

  const customProc = await makeInit({ maxLivePackShaderModules: 48, maxResidentWgslBytes: 8 * 1024 * 1024 });
  assert.equal(customProc.getShaderModuleLruStats().maxLive, 48, 'explicit numeric override must be honored');
  assert.equal(customProc.getShaderModuleLruStats().maxWgslBytes, 8 * 1024 * 1024, 'explicit WGSL byte override must be honored');
  customProc.destroy();
});

// =============================================================================
// 7. Classic Web Worker UMD dual compatibility for pipeline_deferred_stage_waiter.js
// =============================================================================

test('UMD dual compatibility: pipeline_deferred_stage_waiter.js loads cleanly in classic Worker VM and is idempotent on double importScripts', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'pipeline_deferred_stage_waiter.js'), 'utf8');
  const ctx = vm.createContext({
    Map,
    Set,
    Promise,
    Object,
    Number,
    Math,
    Boolean,
  });
  ctx.globalThis = ctx;
  ctx.self = ctx;

  vm.runInContext(src, ctx, { filename: 'pipeline_deferred_stage_waiter.js' });
  const firstRef = ctx.PlayGta6PipelineDeferredStageWaiter;
  assert.ok(firstRef);
  assert.equal(Object.isFrozen(firstRef), true);
  assert.equal(typeof firstRef.runDeferredBuildWithStageWait, 'function');
  assert.equal(typeof firstRef.reattachDetachedStageModule, 'function');
  assert.equal(typeof firstRef.buildAsyncCompileLifecycleOptions, 'function');
  assert.equal(typeof firstRef.attachPg6ShaderMeta, 'function');

  // Double-load must preserve exact object identity.
  vm.runInContext(src, ctx, { filename: 'pipeline_deferred_stage_waiter.js' });
  assert.strictEqual(ctx.PlayGta6PipelineDeferredStageWaiter, firstRef);
  assert.equal(Object.isFrozen(deferredWaiter), true);
});
