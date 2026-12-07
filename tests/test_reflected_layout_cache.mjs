import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const reflectedLayoutCacheMod = require('../web/workers/reflected_layout_cache.js');
const reflectionLoaderMod = require('../web/workers/reflection_loader.js');
const reflectionLayoutBuilderMod = require('../web/workers/reflection_layout_builder.js');
const pipelineCacheMod = require('../web/workers/pipeline_cache.js');
const pipelineKeyCodecMod = require('../web/workers/pipeline_key_codec.js');
const layoutGuardsMod = require('../web/workers/bind_group_layout_guards.js');
const resourcePipelineOpsMod = require('../web/workers/wgpu_resource_pipeline_bindgroup_ops.js');

const {
  DEFAULT_MAX_PIPELINE_LAYOUTS,
  FROZEN_OK_LIMIT_RESULT,
  ReflectedLayoutCache,
  createReflectedLayoutCache,
  getOrCreateCachedPipelineLayout,
  getOrCreateCachedBindGroupLayout,
  getCachedLimitCheck,
  clearDevice,
  clear,
  getStats,
} = reflectedLayoutCacheMod;

const {
  ReflectionRegistry,
  SHADER_STAGE_BITS,
  computeBindGroupLayoutHash,
} = reflectionLoaderMod;

const { checkBindGroupLayoutDescriptorsLimits } = reflectionLayoutBuilderMod;
const { WebGpuPipelineCache } = pipelineCacheMod;
const {
  buildFastPipelineKey,
  hashDescriptorKey,
  computeFastDescriptorHash,
} = pipelineKeyCodecMod;

function createMockGpuDevice(limits = {}) {
  let nextId = 1;
  const calls = {
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createRenderPipeline: [],
    createComputePipeline: [],
    createShaderModule: [],
  };
  const device = {
    limits: {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxDynamicStorageBuffersPerPipelineLayout: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 8,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 4,
      ...limits,
    },
    createShaderModule(desc) {
      const mod = { kind: 'GPUShaderModule', id: nextId++, label: desc.label || '', code: desc.code || '' };
      calls.createShaderModule.push(desc);
      return mod;
    },
    createBindGroupLayout(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', id: nextId++, desc };
      calls.createBindGroupLayout.push(desc);
      return bgl;
    },
    createPipelineLayout(desc) {
      const pl = { kind: 'GPUPipelineLayout', id: nextId++, desc };
      calls.createPipelineLayout.push(desc);
      return pl;
    },
    createRenderPipeline(desc) {
      const rp = { kind: 'GPURenderPipeline', id: nextId++, desc };
      calls.createRenderPipeline.push(desc);
      return rp;
    },
    createComputePipeline(desc) {
      const cp = { kind: 'GPUComputePipeline', id: nextId++, desc };
      calls.createComputePipeline.push(desc);
      return cp;
    },
    calls,
  };
  return device;
}

function createClassicWorkerVm(extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint32Array,
    Uint8Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    TextEncoder,
    TextDecoder,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    RegExp,
    ...extraGlobals,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  return sandbox;
}

function runScriptInVm(sandbox, fileName) {
  const filePath = path.join(workersDir, fileName);
  const src = fs.readFileSync(filePath, 'utf8');
  vm.runInContext(src, sandbox, { filename: filePath });
}

function createSampleManifest() {
  const bglGroup0 = {
    entries: [
      {
        binding: 0,
        visibility: SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT,
        buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 },
      },
      {
        binding: 1,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
      },
      {
        binding: 2,
        visibility: SHADER_STAGE_BITS.FRAGMENT,
        sampler: { type: 'filtering' },
      },
    ],
  };
  const bglCompute0 = {
    entries: [
      {
        binding: 0,
        visibility: SHADER_STAGE_BITS.COMPUTE,
        buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 16 },
      },
    ],
  };
  const idG0 = computeBindGroupLayoutHash(bglGroup0);
  const idC0 = computeBindGroupLayoutHash(bglCompute0);
  return {
    schema_version: 1,
    bind_group_layouts: {
      [idG0]: bglGroup0,
      [idC0]: bglCompute0,
    },
    pipeline_layouts: {},
    shaders: {
      '0x0000000000001001': {
        stage: 'vertex',
        entry_point: 'vs_main',
        bind_group_layouts: [idG0],
        layout_complete: true,
        bindings: [{ group: 0, binding: 0, name: 'cb_view', resource: 'buffer', in_layout: true }],
      },
      '0x0000000000001002': {
        stage: 'fragment',
        entry_point: 'fs_main',
        bind_group_layouts: [idG0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 0, name: 'cb_view', resource: 'buffer', in_layout: true },
          { group: 0, binding: 1, name: 'tex_albedo', resource: 'texture', in_layout: true },
          { group: 0, binding: 2, name: 'smp_linear', resource: 'sampler', in_layout: true },
        ],
      },
      '0x0000000000002001': {
        stage: 'compute',
        entry_point: 'cs_main',
        bind_group_layouts: [idC0],
        layout_complete: true,
        bindings: [{ group: 0, binding: 0, name: 'rw_out', resource: 'buffer', in_layout: true }],
      },
    },
  };
}

test('UMD dual loading: reflected_layout_cache.js exposes globalThis + CJS, double-load safe, zero leaks', () => {
  assert.strictEqual(globalThis.PlayGta6ReflectedLayoutCache, reflectedLayoutCacheMod);
  assert.equal(DEFAULT_MAX_PIPELINE_LAYOUTS, 2048);
  assert.equal(Object.isFrozen(FROZEN_OK_LIMIT_RESULT), true);
  assert.equal(FROZEN_OK_LIMIT_RESULT.ok, true);

  const vmSandbox = createClassicWorkerVm();
  runScriptInVm(vmSandbox, 'reflected_layout_cache.js');
  const api = vmSandbox.PlayGta6ReflectedLayoutCache;
  assert.ok(api);
  assert.equal(typeof api.getOrCreateCachedPipelineLayout, 'function');
  assert.equal(typeof api.getOrCreateCachedBindGroupLayout, 'function');
  assert.equal(typeof api.getCachedLimitCheck, 'function');
  assert.equal(typeof api.createReflectedLayoutCache, 'function');
  assert.equal(typeof api.ReflectedLayoutCache, 'function');
  assert.equal(typeof api.clear, 'function');

  // Zero top-level lexical leaks
  assert.equal(vmSandbox.DEFAULT_MAX_PIPELINE_LAYOUTS, undefined);
  assert.equal(vmSandbox.ReflectedLayoutCache, undefined);
  assert.equal(vmSandbox.getOrCreateCachedPipelineLayout, undefined);

  // Double-load idempotency
  assert.doesNotThrow(() => runScriptInVm(vmSandbox, 'reflected_layout_cache.js'));
  assert.strictEqual(vmSandbox.PlayGta6ReflectedLayoutCache, api);
});

test('getOrCreateCachedPipelineLayout returns exact same GPUPipelineLayout reference, isolates devices, and enforces bounded LRU', () => {
  const cache = createReflectedLayoutCache({ maxPipelineLayouts: 2 });
  const dev1 = createMockGpuDevice();
  const dev2 = createMockGpuDevice();

  const bglA = dev1.createBindGroupLayout({ entries: [] });
  const bglB = dev1.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, buffer: {} }] });
  const bglC = dev1.createBindGroupLayout({ entries: [{ binding: 1, visibility: 2, sampler: {} }] });

  // Same tuple returns exact same reference even with different fallbackLabel args
  const plAB1 = cache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB]);
  const plAB2 = cache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB], 'ignored-on-hit');
  assert.strictEqual(plAB1, plAB2);
  assert.equal(dev1.calls.createPipelineLayout.length, 1);
  assert.match(plAB1.desc.label, /^reflected-pl:\d+\|\d+$/);

  // Order matters: [bglB, bglA] is a distinct tuple
  const plBA = cache.getOrCreateCachedPipelineLayout(dev1, [bglB, bglA]);
  assert.notStrictEqual(plBA, plAB1);
  assert.equal(dev1.calls.createPipelineLayout.length, 2);

  // Touch [bglA, bglB] so [bglB, bglA] becomes LRU, then insert [bglC] -> evicts [bglB, bglA]
  assert.strictEqual(cache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB]), plAB1);
  const plC = cache.getOrCreateCachedPipelineLayout(dev1, [bglC]);
  assert.ok(plC);
  assert.equal(cache.getStats(dev1).pipelineLayoutCount, 2);
  assert.equal(cache.getStats(dev1).pipelineLayoutEvictions, 1);

  // [bglA, bglB] is still cached; [bglB, bglA] was evicted and re-creates
  assert.strictEqual(cache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB]), plAB1);
  const plBARecreated = cache.getOrCreateCachedPipelineLayout(dev1, [bglB, bglA]);
  assert.notStrictEqual(plBARecreated, plBA);

  // Device isolation: dev2 never shares dev1's cached layouts
  const plDev2 = cache.getOrCreateCachedPipelineLayout(dev2, [bglA, bglB]);
  assert.notStrictEqual(plDev2, plAB1);
  assert.equal(dev2.calls.createPipelineLayout.length, 1);

  // Empty tuple & 5-group tuple work cleanly
  const bigCache = createReflectedLayoutCache({ maxPipelineLayouts: 16 });
  const empty1 = bigCache.getOrCreateCachedPipelineLayout(dev1, []);
  const empty2 = bigCache.getOrCreateCachedPipelineLayout(dev1, []);
  assert.strictEqual(empty1, empty2);
  assert.equal(empty1.desc.label, 'reflected-pl:empty');

  const five1 = bigCache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB, bglC, bglA, bglB]);
  const five2 = bigCache.getOrCreateCachedPipelineLayout(dev1, [bglA, bglB, bglC, bglA, bglB]);
  assert.strictEqual(five1, five2);

  // clearDevice(dev1) invalidates dev1 without touching dev2
  cache.clearDevice(dev1);
  assert.equal(cache.getStats(dev1).pipelineLayoutCount, 0);
  assert.strictEqual(cache.getOrCreateCachedPipelineLayout(dev2, [bglA, bglB]), plDev2);

  // clear() invalidates all devices
  cache.clear({ resetStats: true });
  assert.equal(cache.getStats(dev2).pipelineLayoutCount, 0);
  assert.equal(cache.getStats().pipelineLayoutHits, 0);

  // Top-level default singleton helpers work cleanly too
  clear({ resetStats: true });
  const top1 = getOrCreateCachedPipelineLayout(dev1, [bglA]);
  const top2 = getOrCreateCachedPipelineLayout(dev1, [bglA]);
  assert.strictEqual(top1, top2);
  assert.equal(getStats(dev1).pipelineLayoutHits, 1);
  clearDevice(dev1);
  clear({ resetStats: true });
});

test('getOrCreateCachedBindGroupLayout caches frozen descriptors per device, bypasses mutable objects, and never caches null', () => {
  const cache = createReflectedLayoutCache();
  const dev1 = createMockGpuDevice();
  const dev2 = createMockGpuDevice();

  const frozenDesc = Object.freeze({
    entries: Object.freeze([Object.freeze({ binding: 0, visibility: 1, buffer: Object.freeze({ type: 'uniform' }) })]),
  });
  const mutableDesc = { entries: [{ binding: 0, visibility: 1, buffer: { type: 'uniform' } }] };

  let calls = 0;
  const createOnDev = (desc, dev) => {
    calls += 1;
    return dev.createBindGroupLayout(desc);
  };

  // Frozen descriptor: 1st call misses, subsequent calls hit in O(1)
  const bgl1 = cache.getOrCreateCachedBindGroupLayout(dev1, frozenDesc, createOnDev, dev1);
  const bgl2 = cache.getOrCreateCachedBindGroupLayout(dev1, frozenDesc, createOnDev, dev1);
  assert.strictEqual(bgl1, bgl2);
  assert.equal(calls, 1);
  assert.equal(cache.getStats().bglHits, 1);
  assert.equal(cache.getStats().bglMisses, 1);

  // Different device gets its own BGL
  const bglDev2 = cache.getOrCreateCachedBindGroupLayout(dev2, frozenDesc, createOnDev, dev2);
  assert.notStrictEqual(bglDev2, bgl1);
  assert.equal(calls, 2);

  // Mutable descriptor bypasses WeakMap safely
  const m1 = cache.getOrCreateCachedBindGroupLayout(dev1, mutableDesc, createOnDev, dev1);
  const m2 = cache.getOrCreateCachedBindGroupLayout(dev1, mutableDesc, createOnDev, dev1);
  assert.notStrictEqual(m1, m2);
  assert.equal(calls, 4);

  // Null return never poisons cache
  const frozenFailDesc = Object.freeze({ entries: Object.freeze([]) });
  let failAttempts = 0;
  const nullFirst = cache.getOrCreateCachedBindGroupLayout(dev1, frozenFailDesc, () => {
    failAttempts += 1;
    return failAttempts === 1 ? null : dev1.createBindGroupLayout(frozenFailDesc);
  });
  assert.equal(nullFirst, null);
  const okSecond = cache.getOrCreateCachedBindGroupLayout(dev1, frozenFailDesc, () => {
    failAttempts += 1;
    return dev1.createBindGroupLayout(frozenFailDesc);
  });
  assert.ok(okSecond);
  assert.equal(failAttempts, 2);

  // Top-level singleton wrapper parity
  clear({ resetStats: true });
  let topCalls = 0;
  const tb1 = getOrCreateCachedBindGroupLayout(dev1, frozenDesc, () => {
    topCalls += 1;
    return dev1.createBindGroupLayout(frozenDesc);
  });
  const tb2 = getOrCreateCachedBindGroupLayout(dev1, frozenDesc, () => {
    topCalls += 1;
    return dev1.createBindGroupLayout(frozenDesc);
  });
  assert.strictEqual(tb1, tb2);
  assert.equal(topCalls, 1);
  clear({ resetStats: true });
});

test('getCachedLimitCheck memoizes immutable descriptor arrays per device and snapshots scratch results safely', () => {
  const cache = createReflectedLayoutCache();
  const lowDev = createMockGpuDevice({ maxStorageBuffersPerShaderStage: 2 });
  const highDev = createMockGpuDevice({ maxStorageBuffersPerShaderStage: 16 });
  const scratch = { ok: true, stage: null, category: null, count: 0, limit: 0, reason: null };

  const frozenDescs = Object.freeze([
    Object.freeze({
      entries: Object.freeze([
        Object.freeze({ binding: 0, visibility: 4, buffer: Object.freeze({ type: 'storage' }) }),
        Object.freeze({ binding: 1, visibility: 4, buffer: Object.freeze({ type: 'storage' }) }),
        Object.freeze({ binding: 2, visibility: 4, buffer: Object.freeze({ type: 'storage' }) }),
      ]),
    }),
  ]);

  let lowChecks = 0;
  let highChecks = 0;

  const rLow1 = cache.getCachedLimitCheck(lowDev, frozenDescs, () => {
    lowChecks += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, lowDev, null, scratch);
  });
  assert.equal(rLow1.ok, false);
  assert.equal(rLow1.stage, 'compute');
  assert.equal(rLow1.category, 'storageBuffers');
  assert.equal(rLow1.count, 3);
  assert.equal(rLow1.limit, 2);
  assert.equal(Object.isFrozen(rLow1), true);

  // Mutate shared scratch object (simulating another check): cached rLow1 MUST NOT be corrupted!
  scratch.ok = true;
  scratch.stage = 'vertex';
  scratch.category = 'uniformBuffers';
  scratch.count = 999;

  const rLow2 = cache.getCachedLimitCheck(lowDev, frozenDescs, () => {
    lowChecks += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, lowDev, null, scratch);
  });
  assert.strictEqual(rLow2, rLow1);
  assert.equal(rLow2.ok, false);
  assert.equal(rLow2.count, 3);
  assert.equal(lowChecks, 1);

  // Same frozen descriptors on highDev return shared FROZEN_OK_LIMIT_RESULT
  const rHigh1 = cache.getCachedLimitCheck(highDev, frozenDescs, () => {
    highChecks += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, highDev, null, scratch);
  });
  const rHigh2 = cache.getCachedLimitCheck(highDev, frozenDescs, () => {
    highChecks += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, highDev, null, scratch);
  });
  assert.strictEqual(rHigh1, FROZEN_OK_LIMIT_RESULT);
  assert.strictEqual(rHigh2, FROZEN_OK_LIMIT_RESULT);
  assert.equal(highChecks, 1);

  // Top-level singleton wrapper works cleanly
  clear({ resetStats: true });
  let singleCalls = 0;
  const s1 = getCachedLimitCheck(highDev, frozenDescs, () => {
    singleCalls += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, highDev, null, scratch);
  });
  const s2 = getCachedLimitCheck(highDev, frozenDescs, () => {
    singleCalls += 1;
    return checkBindGroupLayoutDescriptorsLimits(frozenDescs, highDev, null, scratch);
  });
  assert.strictEqual(s1, FROZEN_OK_LIMIT_RESULT);
  assert.strictEqual(s2, FROZEN_OK_LIMIT_RESULT);
  assert.equal(singleCalls, 1);
  clear({ resetStats: true });
});

test('ReflectionRegistry.buildPipelineLayout caches BGLs, PipelineLayouts, and limit checks with zero JSON.stringify/Object.keys and clean invalidation', () => {
  const device = createMockGpuDevice();
  const pipelineCache = new WebGpuPipelineCache({ device });
  const registry = new ReflectionRegistry();
  registry.loadManifest(createSampleManifest());

  const pl1 = registry.buildPipelineLayout(device, pipelineCache, [0x1001n, 0x1002n]);
  assert.ok(pl1);
  assert.equal(device.calls.createBindGroupLayout.length, 1);
  assert.equal(device.calls.createPipelineLayout.length, 1);

  // Steady-state repeated build hits limit check + BGL + GPUPipelineLayout caches with 0 JSON.stringify / Object.keys
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let stringifyCount = 0;
  let keysCount = 0;
  let entriesCount = 0;
  JSON.stringify = (...args) => { stringifyCount += 1; return origStringify(...args); };
  Object.keys = (...args) => { keysCount += 1; return origKeys(...args); };
  Object.entries = (...args) => { entriesCount += 1; return origEntries(...args); };
  try {
    for (let i = 0; i < 10; i += 1) {
      const plHit = registry.buildPipelineLayout(device, pipelineCache, [0x1002n, 0x1001n]);
      assert.strictEqual(plHit, pl1, `iteration ${i} must return exact cached GPUPipelineLayout reference`);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCount, 0);
  assert.equal(keysCount, 0);
  assert.equal(entriesCount, 0);
  assert.equal(device.calls.createBindGroupLayout.length, 1);
  assert.equal(device.calls.createPipelineLayout.length, 1);
  assert.equal(pipelineCache.getStats().layoutHits, 10);

  // pipelineCache.clear() triggers automatic device cache invalidation in ReflectionRegistry
  pipelineCache.clear();
  const plAfterCacheClear = registry.buildPipelineLayout(device, pipelineCache, [0x1001n, 0x1002n]);
  assert.notStrictEqual(plAfterCacheClear, pl1);
  assert.equal(device.calls.createBindGroupLayout.length, 2);
  assert.equal(device.calls.createPipelineLayout.length, 2);

  // registry.onDeviceLost() invalidates reflected layout caches cleanly
  registry.onDeviceLost();
  const plAfterLost = registry.buildPipelineLayout(device, null, [0x1001n, 0x1002n]);
  assert.notStrictEqual(plAfterLost, plAfterCacheClear);
  const plAfterLostHit = registry.buildPipelineLayout(device, null, [0x1001n, 0x1002n]);
  assert.strictEqual(plAfterLostHit, plAfterLost);
});

test('WgpuResourcePipelineBindGroupOps.buildReflectedPipelineLayout shares exact GPUPipelineLayout without per-PSO labels and enables 100% pipeline_key_codec dedupe', () => {
  const device = createMockGpuDevice();
  const pipelineCache = new WebGpuPipelineCache({ device });
  const registry = new ReflectionRegistry();
  registry.loadManifest(createSampleManifest());

  class DummyOps {}
  resourcePipelineOpsMod.installWgpuResourcePipelineBindGroupOps(DummyOps.prototype, {
    ADDRESS_MODE_NAMES: [],
    BIND_RESOURCE_TYPE: {},
    COMBINED_DEPTH_STENCIL_ASPECT_FORMATS: {},
    FILTER_MODE_NAMES: [],
    FROZEN_ASPECT_VIEW_DESC_DEPTH: Object.freeze({}),
    FROZEN_ASPECT_VIEW_DESC_STENCIL: Object.freeze({}),
    FROZEN_STORAGE_VIEW_DESCS: Object.freeze({}),
    FROZEN_VIEW_DIM_DESCS: Object.freeze({}),
    MAX_CACHED_BIND_GROUPS: 64,
    OPCODES: {},
    TEXTURE_USAGE: {},
    TOPOLOGY_NAMES: [],
  });

  const ops = new DummyOps();
  const processor = {
    device,
    pipelineCache,
    reflectionRegistry: registry,
  };

  const vsRefl = registry.getShaderReflection(0x1001n);
  const fsRefl = registry.getShaderReflection(0x1002n);
  const csRefl = registry.getShaderReflection(0x2001n);

  // Render pipeline layouts across multiple calls share exact GPUPipelineLayout reference & structural label
  const r1 = ops.buildReflectedPipelineLayout(processor, [vsRefl, fsRefl]);
  const r2 = ops.buildReflectedPipelineLayout(processor, [vsRefl, fsRefl]);
  assert.ok(r1 && r2);
  assert.strictEqual(r1.pipelineLayout, r2.pipelineLayout);
  assert.equal(r1.bindGroupLayouts.length, 1);
  assert.strictEqual(r1.bindGroupLayouts[0], r2.bindGroupLayouts[0]);
  assert.equal(r1.groupDescriptors.length, 1);
  assert.strictEqual(r1.groupDescriptors[0], r2.groupDescriptors[0]);
  assert.equal(device.calls.createPipelineLayout.length, 1);
  assert.equal(device.calls.createBindGroupLayout.length, 1);
  assert.doesNotMatch(r1.pipelineLayout.desc.label || '', /^render-pipeline-\d+$/);

  // Compute pipeline layouts share exact GPUPipelineLayout reference & structural label
  const c1 = ops.buildReflectedPipelineLayout(processor, [csRefl]);
  const c2 = ops.buildReflectedPipelineLayout(processor, [csRefl]);
  assert.ok(c1 && c2);
  assert.strictEqual(c1.pipelineLayout, c2.pipelineLayout);
  assert.equal(device.calls.createPipelineLayout.length, 2);
  assert.doesNotMatch(c1.pipelineLayout.desc.label || '', /^compute-pipeline-\d+$/);

  // 100% pipeline_key_codec + WebGpuPipelineCache deduplication via shared GPUPipelineLayout WeakId!
  const vsMod = device.createShaderModule({ label: 'wgpk:vertex:0x0000000000001001', code: 'vs' });
  const fsMod = device.createShaderModule({ label: 'wgpk:fragment:0x0000000000001002', code: 'fs' });
  const desc1 = {
    layout: r1.pipelineLayout,
    vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
    primitive: { topology: 'triangle-list' },
  };
  const desc2 = {
    layout: r2.pipelineLayout,
    vertex: { module: vsMod, entryPoint: 'vs_main', buffers: [] },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
    primitive: { topology: 'triangle-list' },
  };
  assert.equal(buildFastPipelineKey(desc1), buildFastPipelineKey(desc2));
  assert.equal(hashDescriptorKey(desc1), hashDescriptorKey(desc2));
  assert.equal(computeFastDescriptorHash(desc1), computeFastDescriptorHash(desc2));

  const pso1 = pipelineCache.getOrCreateRenderPipeline(desc1);
  const pso2 = pipelineCache.getOrCreateRenderPipeline(desc2);
  assert.strictEqual(pso1, pso2);
  assert.equal(device.calls.createRenderPipeline.length, 1);
});

test('checkBindGroupLayoutDescriptorsLimits performs single-pass traversal and preserves 100% per-stage limit parity', () => {
  // Instrument entries array element accesses with getters to prove single-pass walk (each entry read ONCE!)
  let entryReads = 0;
  const rawEntries = [
    { binding: 0, visibility: SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: SHADER_STAGE_BITS.FRAGMENT, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: SHADER_STAGE_BITS.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 3, visibility: SHADER_STAGE_BITS.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 4, visibility: SHADER_STAGE_BITS.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
  ];
  const trackedEntries = new Array(rawEntries.length);
  for (let i = 0; i < rawEntries.length; i += 1) {
    Object.defineProperty(trackedEntries, i, {
      enumerable: true,
      get() {
        entryReads += 1;
        return rawEntries[i];
      },
    });
  }
  const descriptors = [{ entries: trackedEntries }];
  const res = checkBindGroupLayoutDescriptorsLimits(descriptors, {
    maxUniformBuffersPerShaderStage: 12,
    maxStorageBuffersPerShaderStage: 8,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
    maxStorageTexturesPerShaderStage: 4,
  });
  assert.equal(res.ok, true);
  assert.equal(
    entryReads,
    rawEntries.length,
    `expected single-pass traversal (${rawEntries.length} reads), got ${entryReads}`
  );

  // Parity across all 5 per-stage categories vs bind_group_layout_guards.checkPerStageBindingLimits
  const cases = [
    {
      name: 'uniformBuffers',
      vis: SHADER_STAGE_BITS.VERTEX,
      stage: 'vertex',
      count: 13,
      limit: 12,
      make: (i) => ({ binding: i, visibility: SHADER_STAGE_BITS.VERTEX, buffer: { type: 'uniform' } }),
    },
    {
      name: 'storageBuffers',
      vis: SHADER_STAGE_BITS.COMPUTE,
      stage: 'compute',
      count: 9,
      limit: 8,
      make: (i) => ({ binding: i, visibility: SHADER_STAGE_BITS.COMPUTE, buffer: { type: 'storage' } }),
    },
    {
      name: 'sampledTextures',
      vis: SHADER_STAGE_BITS.FRAGMENT,
      stage: 'fragment',
      count: 17,
      limit: 16,
      make: (i) => ({ binding: i, visibility: SHADER_STAGE_BITS.FRAGMENT, texture: { sampleType: 'float' } }),
    },
    {
      name: 'samplers',
      vis: SHADER_STAGE_BITS.FRAGMENT,
      stage: 'fragment',
      count: 17,
      limit: 16,
      make: (i) => ({ binding: i, visibility: SHADER_STAGE_BITS.FRAGMENT, sampler: { type: 'filtering' } }),
    },
    {
      name: 'storageTextures',
      vis: SHADER_STAGE_BITS.COMPUTE,
      stage: 'compute',
      count: 5,
      limit: 4,
      make: (i) => ({
        binding: i,
        visibility: SHADER_STAGE_BITS.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba8unorm' },
      }),
    },
  ];

  for (const c of cases) {
    const descs = [{ entries: Array.from({ length: c.count }, (_, i) => c.make(i)) }];
    const singlePass = checkBindGroupLayoutDescriptorsLimits(descs, {});
    const guardRef = layoutGuardsMod.checkPerStageBindingLimits(descs, {});
    assert.equal(singlePass.ok, false, `${c.name}: expected limit failure`);
    assert.equal(singlePass.stage, guardRef.stage, `${c.name}: stage parity`);
    assert.equal(singlePass.category, guardRef.category, `${c.name}: category parity`);
    assert.equal(singlePass.count, guardRef.count, `${c.name}: count parity`);
    assert.equal(singlePass.limit, guardRef.limit, `${c.name}: limit parity`);
    assert.equal(singlePass.reason, guardRef.reason, `${c.name}: reason parity`);
  }
});
