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

const reflectionParser = require('../web/workers/reflection_parser.js');
const reflectionLayoutBuilder = require('../web/workers/reflection_layout_builder.js');
const reflectionLoader = require('../web/workers/reflection_loader.js');
const layoutGuards = require('../web/workers/bind_group_layout_guards.js');

const {
  SHADER_STAGE_BITS,
  ManifestValidationError,
  BindingConflictError,
  ReflectionError,
  VertexLayoutError,
  ReflectionRegistry,
  parseReflectionManifest,
  parseStageReflectionSidecar,
  buildBindGroupLayoutDescriptors,
  buildVertexBufferLayouts,
  checkBindGroupLayoutDescriptorsLimits,
  checkVertexBufferLayoutsLimits,
  createBoundedLayoutCache,
  DEFAULT_WEBGPU_LAYOUT_LIMITS,
  decodeJsonPayloadInput,
  clearParserCaches,
} = reflectionLoader;

function createClassicWorkerVm(extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    Uint32Array,
    Uint8Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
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

function runScriptInVm(sandbox, relFile) {
  const fullPath = path.join(workersDir, relFile);
  const src = fs.readFileSync(fullPath, 'utf8');
  vm.runInContext(src, sandbox, { filename: fullPath });
}

function makeLarge3dWorldSidecar() {
  // Complex PBR + GBuffer + Terrain + Mesh + Compute shaders with dense (0..63)
  // AND out-of-order overflow (>=64) bindings across groups 0..3.
  const stages = {};

  // PBR Vertex Shader: 40 bindings across groups 0..2 including binding 72, 65 (out of order)
  const pbrVsBindings = [];
  for (let i = 0; i < 6; i += 1) {
    pbrVsBindings.push({
      group: 0,
      binding: i,
      kind: 'uniform',
      min_binding_size_bytes: 64 + i * 16,
      source: { user_sgpr: 8, table_byte_offset: i * 32 },
    });
  }
  for (let i = 0; i < 6; i += 1) {
    pbrVsBindings.push({
      group: 1,
      binding: 30 + i,
      kind: 'read_only_storage',
      min_binding_size_bytes: 16,
      source: { user_sgpr: 9, table_byte_offset: i * 32 },
    });
  }
  // Overflow bindings >= 64 arriving out of order
  pbrVsBindings.push({
    group: 2,
    binding: 72,
    kind: 'texture',
    view_dimension: '2d-array',
    sample_type: 'float',
    source: { user_sgpr: 10, table_byte_offset: 32 },
  });
  pbrVsBindings.push({
    group: 2,
    binding: 65,
    kind: 'sampler',
    source: { static_sampler: 0 },
  });
  stages['0x000000000003d001'] = {
    stage: 'vertex',
    entry_point: 'vs_pbr_terrain',
    bindings: pbrVsBindings,
    vertex_inputs: [
      { location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x3' },
      { location: 1, vb_slot: 0, byte_offset: 12, fetch_format: 'float32x3' },
      { location: 2, vb_slot: 0, byte_offset: 24, fetch_format: 'float32x2' },
    ],
    vs_outputs: [
      { semantic_reg: 0, location: 0 },
      { semantic_reg: 1, location: 1 },
      { semantic_reg: 2, location: 2 },
    ],
  };

  // GBuffer Fragment Shader: overlaps bindings in groups 0..2 + adds overflow bindings 80, 64, 70
  const gbufFsBindings = [];
  for (let i = 0; i < 6; i += 1) {
    gbufFsBindings.push({
      group: 0,
      binding: i,
      kind: 'uniform',
      min_binding_size_bytes: 128 + i * 16,
      source: { user_sgpr: 8, table_byte_offset: i * 32 },
    });
  }
  for (let i = 0; i < 8; i += 1) {
    gbufFsBindings.push({
      group: 1,
      binding: 40 + i,
      kind: 'texture',
      view_dimension: '2d',
      sample_type: 'float',
      source: { user_sgpr: 9, table_byte_offset: (10 + i) * 32 },
    });
  }
  gbufFsBindings.push({
    group: 2,
    binding: 80,
    kind: 'texture',
    view_dimension: 'cube',
    sample_type: 'float',
    source: { user_sgpr: 10, table_byte_offset: 64 },
  });
  gbufFsBindings.push({
    group: 2,
    binding: 64,
    kind: 'sampler',
    source: { static_sampler: 1 },
  });
  gbufFsBindings.push({
    group: 2,
    binding: 72,
    kind: 'texture',
    view_dimension: '2d-array',
    sample_type: 'unfilterable-float',
    source: { user_sgpr: 10, table_byte_offset: 32 },
  });
  stages['0x000000000003d002'] = {
    stage: 'fragment',
    entry_point: 'fs_gbuffer_pbr',
    bindings: gbufFsBindings,
    ps_inputs: [
      { semantic_reg: 0, location: 0, mask: 15 },
      { semantic_reg: 1, location: 1, mask: 15 },
      { semantic_reg: 2, location: 2, mask: 3 },
    ],
  };

  // Compute Lighting/Culling Shader (3rd stage join test + compute workload)
  stages['0x000000000003d003'] = {
    stage: 'compute',
    entry_point: 'cs_cluster_light_cull',
    bindings: [
      { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 256, source: { user_sgpr: 4, table_byte_offset: 0 } },
      { group: 2, binding: 90, kind: 'storage', min_binding_size_bytes: 64, source: { user_sgpr: 5, table_byte_offset: 0 } },
      { group: 2, binding: 68, kind: 'storage_texture', view_dimension: '2d', storage_format: 'rgba16float', source: { user_sgpr: 5, table_byte_offset: 32 } },
    ],
  };

  // Extra 4th & 5th stages for N-stage cache-key sorting verification
  stages['0x000000000003d004'] = {
    stage: 'vertex',
    entry_point: 'vs_terrain_lod',
    bindings: [
      { group: 0, binding: 10, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
    ],
  };
  stages['0x000000000003d005'] = {
    stage: 'fragment',
    entry_point: 'fs_terrain_splat',
    bindings: [
      { group: 0, binding: 11, kind: 'sampler', source: { static_sampler: 2 } },
    ],
  };

  // Conflicting stage for scratch-cleanup-after-throw verification
  stages['0x000000000003dbad'] = {
    stage: 'fragment',
    entry_point: 'fs_conflict',
    bindings: [
      { group: 2, binding: 72, kind: 'texture', view_dimension: '3d', sample_type: 'float', source: { user_sgpr: 10, table_byte_offset: 32 } },
    ],
  };

  return {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages,
  };
}

test('3D-world multi-stage layout merging (dense 0..63 + out-of-order overflow >=64) is zero JSON.stringify/Object.keys/entries and cleans scratch on throw', () => {
  const sidecar = makeLarge3dWorldSidecar();
  const registry = new ReflectionRegistry({ maxLayoutDescriptorCacheSize: 64 });

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let stringifyCalls = 0;
  let keysCalls = 0;
  let entriesCalls = 0;

  JSON.stringify = (...args) => {
    stringifyCalls += 1;
    return origStringify(...args);
  };
  Object.keys = (...args) => {
    keysCalls += 1;
    return origKeys(...args);
  };
  Object.entries = (...args) => {
    entriesCalls += 1;
    return origEntries(...args);
  };

  let descVsFs;
  let descFsVs;
  let desc3A;
  let desc3B;
  let desc5A;
  let desc5B;

  try {
    registry.loadStageReflection(sidecar);

    // Order-independent 2-stage VS+FS merge with dense slots 30..47 and overflow 64, 65, 72, 80
    descVsFs = registry.buildBindGroupLayoutDescriptors([0x3d001n, 0x3d002n]);
    descFsVs = registry.buildBindGroupLayoutDescriptors([0x3d002n, 0x3d001n]);

    // Order-independent 3-stage join (exercises inline 3-way key sort)
    desc3A = registry.buildBindGroupLayoutDescriptors([0x3d003n, 0x3d001n, 0x3d002n]);
    desc3B = registry.buildBindGroupLayoutDescriptors([0x3d002n, 0x3d003n, 0x3d001n]);

    // Order-independent 5-stage join (exercises reusable N>3 scratch key sort)
    desc5A = registry.buildBindGroupLayoutDescriptors([0x3d005n, 0x3d003n, 0x3d001n, 0x3d004n, 0x3d002n]);
    desc5B = registry.buildBindGroupLayoutDescriptors([0x3d001n, 0x3d002n, 0x3d003n, 0x3d004n, 0x3d005n]);

    // Hot repeated fast lookups & limit check
    const limitOut = { ok: true, stage: null, category: null, count: 0, limit: 0, reason: null };
    for (let i = 0; i < 200; i += 1) {
      assert.ok(registry.getStageByHashFast(0x3d001n, 'vertex'));
      assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x3d001n, 0x3d002n]), descVsFs);
      const res = checkBindGroupLayoutDescriptorsLimits(
        descVsFs,
        { maxSampledTexturesPerShaderStage: 32, maxStorageBuffersPerShaderStage: 16 },
        null,
        limitOut
      );
      assert.equal(res.ok, true);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0, 'zero JSON.stringify on 3D-world steady-state hot paths');
  assert.equal(keysCalls, 0, 'zero Object.keys on 3D-world steady-state hot paths');
  assert.equal(entriesCalls, 0, 'zero Object.entries on 3D-world steady-state hot paths');

  // Strict reference equality from bounded LRU cache across stage orderings
  assert.strictEqual(descVsFs, descFsVs);
  assert.strictEqual(desc3A, desc3B);
  assert.strictEqual(desc5A, desc5B);

  // Verify exact merged bindings & ascending overflow sort (64, 65, 72, 80)
  assert.equal(descVsFs.length, 3);
  assert.deepEqual(
    descVsFs[2].entries.map((e) => e.binding),
    [64, 65, 72, 80]
  );
  // Binding 72 promoted unfilterable-float + float -> float with VERTEX | FRAGMENT visibility
  const b72 = descVsFs[2].entries[2];
  assert.equal(b72.visibility, SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT);
  assert.equal(b72.texture.sampleType, 'float');
  assert.equal(b72.texture.viewDimension, '2d-array');
  // Group 0 binding 0 took max minBindingSize (128 > 64)
  assert.equal(descVsFs[0].entries[0].buffer.minBindingSize, 128);

  // Verify 3-stage join sorted overflow bindings [64, 65, 68, 72, 80, 90]
  assert.deepEqual(
    desc3A[2].entries.map((e) => e.binding),
    [64, 65, 68, 72, 80, 90]
  );

  // Conflict mid-merge (on overflow binding 72) must clean reusable scratch so next merge is untouched
  assert.throws(
    () => registry.buildBindGroupLayoutDescriptors([0x3d001n, 0x3dbadn]),
    (err) => err instanceof BindingConflictError && err.group === 2 && err.binding === 72
  );
  const afterConflict = buildBindGroupLayoutDescriptors([
    registry.getStageReflection(0x3d004n),
    registry.getStageReflection(0x3d005n),
  ]);
  assert.equal(afterConflict.length, 1);
  assert.deepEqual(
    afterConflict[0].entries.map((e) => e.binding),
    [10, 11]
  );

  // Null options handled safely in standalone builder
  const nullOptsDesc = buildBindGroupLayoutDescriptors(registry.getStageReflection(0x3d004n), null);
  assert.equal(nullOptsDesc.length, 1);
  assert.equal(nullOptsDesc[0].entries[0].binding, 10);
});

test('Cross-GPU WebGPU limit guards validate bindGroups, bindingIndex, bindingsPerBindGroup, dynamic buffers, stage visibility, per-stage caps, and vertex limits', () => {
  const { VERTEX, FRAGMENT, COMPUTE } = SHADER_STAGE_BITS;
  const out = { ok: true, stage: null, category: null, count: 0, limit: 0, reason: null };

  // 1. maxBindGroups exceeded
  const fourGroups = [
    { entries: [] },
    { entries: [] },
    { entries: [] },
    { entries: [{ binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } }] },
  ];
  let r = checkBindGroupLayoutDescriptorsLimits(fourGroups, { maxBindGroups: 3 }, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'bindGroups');
  assert.equal(r.count, 4);
  assert.equal(r.limit, 3);

  // 2. maxBindingsPerBindGroup: binding index >= limit (1000 baseline, or custom 64)
  const highBindingIdx = [
    { entries: [{ binding: 1000, visibility: COMPUTE, buffer: { type: 'uniform' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(highBindingIdx, {}, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'bindingIndex');
  assert.equal(r.count, 1000);
  assert.equal(r.limit, DEFAULT_WEBGPU_LAYOUT_LIMITS.maxBindingsPerBindGroup);

  const customCapIdx = [
    { entries: [{ binding: 64, visibility: COMPUTE, buffer: { type: 'uniform' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(customCapIdx, { maxBindingsPerBindGroup: 64 }, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'bindingIndex');
  assert.equal(r.limit, 64);
  // Raising device limit allows binding 64 cleanly
  r = checkBindGroupLayoutDescriptorsLimits(customCapIdx, { maxBindingsPerBindGroup: 128 }, null, out);
  assert.equal(r.ok, true);

  // 3. maxBindingsPerBindGroup: entry count > limit
  const manyEntries = [
    {
      entries: Array.from({ length: 5 }, (_, i) => ({
        binding: i,
        visibility: FRAGMENT,
        buffer: { type: 'uniform' },
      })),
    },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(manyEntries, { maxBindingsPerBindGroup: 4 }, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'bindingsPerBindGroup');
  assert.equal(r.count, 5);
  assert.equal(r.limit, 4);

  // 4. maxDynamicUniformBuffersPerPipelineLayout & maxDynamicStorageBuffersPerPipelineLayout
  const dynUniforms = [
    {
      entries: Array.from({ length: 9 }, (_, i) => ({
        binding: i,
        visibility: FRAGMENT,
        buffer: { type: 'uniform', hasDynamicOffset: true },
      })),
    },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(dynUniforms, {}, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'dynamicUniformBuffers');
  assert.equal(r.count, 9);
  assert.equal(r.limit, 8);
  r = checkBindGroupLayoutDescriptorsLimits(
    dynUniforms,
    { maxDynamicUniformBuffersPerPipelineLayout: 12 },
    null,
    out
  );
  assert.equal(r.ok, true);

  const dynStorage = [
    {
      entries: Array.from({ length: 5 }, (_, i) => ({
        binding: i,
        visibility: COMPUTE,
        buffer: { type: 'read-only-storage', hasDynamicOffset: true },
      })),
    },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(dynStorage, {}, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'dynamicStorageBuffers');
  assert.equal(r.count, 5);
  assert.equal(r.limit, 4);

  // 5. Invalid stage visibility flags (0 or bits outside VERTEX|FRAGMENT|COMPUTE)
  r = checkBindGroupLayoutDescriptorsLimits(
    [{ entries: [{ binding: 0, visibility: 0, buffer: { type: 'uniform' } }] }],
    {},
    null,
    out
  );
  assert.equal(r.ok, false);
  assert.equal(r.category, 'stageVisibility');

  r = checkBindGroupLayoutDescriptorsLimits(
    [{ entries: [{ binding: 0, visibility: 0x10, buffer: { type: 'uniform' } }] }],
    {},
    null,
    out
  );
  assert.equal(r.ok, false);
  assert.equal(r.category, 'stageVisibility');

  // 6. WebGPU vertex writable-storage prohibition (storage buffer & write-only storageTexture)
  const vsWritableStorage = [
    { entries: [{ binding: 0, visibility: VERTEX, buffer: { type: 'storage' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(vsWritableStorage, {}, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.stage, 'vertex');
  assert.equal(r.category, 'stageVisibility');
  // Opt-in escape hatch works if needed
  r = checkBindGroupLayoutDescriptorsLimits(
    vsWritableStorage,
    {},
    { allowVertexWritableStorage: true },
    out
  );
  assert.equal(r.ok, true);

  // Read-only storage in VERTEX stage IS valid in WebGPU
  const vsRoStorage = [
    { entries: [{ binding: 0, visibility: VERTEX, buffer: { type: 'read-only-storage' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(vsRoStorage, {}, null, out);
  assert.equal(r.ok, true);

  // Writable storageTexture in VERTEX rejected; read-only storageTexture in VERTEX allowed
  const vsWriteTex = [
    { entries: [{ binding: 0, visibility: VERTEX, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(vsWriteTex, {}, null, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'stageVisibility');
  const vsReadTex = [
    { entries: [{ binding: 0, visibility: VERTEX, storageTexture: { access: 'read-only', format: 'rgba8unorm', viewDimension: '2d' } }] },
  ];
  r = checkBindGroupLayoutDescriptorsLimits(vsReadTex, {}, null, out);
  assert.equal(r.ok, true);

  // Invalid refl.visibility rejected cleanly in buildBindGroupLayoutDescriptors
  assert.throws(
    () =>
      buildBindGroupLayoutDescriptors({
        visibility: 0x20,
        bindGroupLayouts: [{ group: 0, entries: [] }],
      }),
    (err) => err instanceof ManifestValidationError
  );

  // Synthesized st_spill with omitted stage/visibility defaults to FRAGMENT|COMPUTE (never VERTEX)
  const stSpillNoStage = buildBindGroupLayoutDescriptors({
    hasStSpill: true,
    bindGroupLayouts: [],
  });
  assert.equal(stSpillNoStage[3].entries[0].visibility, FRAGMENT | COMPUTE);
  assert.equal(checkBindGroupLayoutDescriptorsLimits(stSpillNoStage, {}, null, out).ok, true);

  // 7. Vertex buffer layout limits & uint32 overflow guards
  const vbl = buildVertexBufferLayouts([
    { location: 0, format: 'float32x4' },
    { location: 1, format: 'float32x4' },
  ]);
  assert.equal(checkVertexBufferLayoutsLimits(vbl, { maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048 }, out).ok, true);
  r = checkVertexBufferLayoutsLimits(vbl, { maxVertexAttributes: 1 }, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'vertexAttributes');
  r = checkVertexBufferLayoutsLimits(vbl, { maxVertexBufferArrayStride: 16 }, out);
  assert.equal(r.ok, false);
  assert.equal(r.category, 'vertexBufferArrayStride');

  // Out-of-range offset overflow (0xffffffff + 16 > U32_MAX) rejected cleanly
  assert.throws(
    () => buildVertexBufferLayouts([{ location: 0, format: 'float32x4', offset: 0xffffffff }]),
    VertexLayoutError
  );
  // Unsafe integer stride (1e20) rejected cleanly
  assert.throws(
    () => buildVertexBufferLayouts([{ location: 0, format: 'float32x4' }], 1e20),
    VertexLayoutError
  );
});

test('ReflectionRegistry enforces device limits on BOTH cache hits and misses without poisoning cached descriptors, and supports onDeviceLost()', () => {
  const registry = new ReflectionRegistry({ maxLayoutDescriptorCacheSize: 16 });
  registry.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000009001': {
        stage: 'fragment',
        bindings: Array.from({ length: 18 }, (_, i) => ({
          group: 0,
          binding: i,
          kind: 'texture',
          view_dimension: '2d',
          sample_type: 'float',
          source: { user_sgpr: 8, table_byte_offset: i * 32 },
        })),
      },
    },
  });

  const lowDevice = {
    limits: { maxSampledTexturesPerShaderStage: 16 },
    createBindGroupLayout(d) {
      return { kind: 'bgl', d };
    },
    createPipelineLayout(d) {
      return { kind: 'pl', d };
    },
  };
  const highDevice = {
    limits: { maxSampledTexturesPerShaderStage: 32 },
    createBindGroupLayout(d) {
      return { kind: 'bgl', d };
    },
    createPipelineLayout(d) {
      return { kind: 'pl', d };
    },
  };

  // First call against lowDevice: rejected cleanly, cache entry NOT poisoned with null
  const exceededEvents = [];
  const lowRes = registry.buildBindGroupLayoutDescriptors(0x9001n, {
    device: lowDevice,
    onStageLimitExceeded: (info) => exceededEvents.push(info),
  });
  assert.equal(lowRes, null);
  assert.equal(exceededEvents.length, 1);
  assert.equal(exceededEvents[0].category, 'sampledTextures');
  assert.equal(registry.getStats().overLimitLayoutsSkipped, 1);

  // Second call against highDevice: hits cached frozen descriptors and succeeds!
  const highRes = registry.buildBindGroupLayoutDescriptors(0x9001n, { device: highDevice });
  assert.ok(highRes);
  assert.equal(highRes[0].entries.length, 18);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 1);

  // Third call against lowDevice again: cache HIT still enforces lowDevice limits!
  const lowResAgain = registry.buildBindGroupLayoutDescriptors(0x9001n, { device: lowDevice });
  assert.equal(lowResAgain, null);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 2);
  assert.equal(registry.getStats().overLimitLayoutsSkipped, 2);

  // buildPipelineLayout fires tracker/callback exactly ONCE on limit violation
  const tracker = layoutGuards.createStageLimitGuardTracker();
  const plLow = registry.buildPipelineLayout(lowDevice, null, 0x9001n, { stageLimitTracker: tracker });
  assert.equal(plLow, null);
  assert.equal(tracker.totalSkips, 1);
  assert.equal(registry.getStats().overLimitLayoutsSkipped, 3);
  const plHigh = registry.buildPipelineLayout(highDevice, null, 0x9001n);
  assert.ok(plHigh && plHigh.kind === 'pl');

  // onDeviceLost() clears layout & negative caches while keeping parsed CPU stages intact
  registry.getStageByHashFast(0xdeadbeefn);
  registry.getStageByHashFast(0xdeadbeefn);
  assert.equal(registry.getStats().negativeLookupHits, 1);

  registry.onDeviceLost();
  assert.equal(registry.getStats().stagesIndexed, 1, 'CPU stage metadata survives device.lost');
  const hitsBefore = registry.getStats().layoutDescriptorCacheHits;
  const rebuilt = registry.buildBindGroupLayoutDescriptors(0x9001n, { device: highDevice });
  assert.ok(rebuilt);
  assert.equal(
    registry.getStats().layoutDescriptorCacheHits,
    hitsBefore,
    'onDeviceLost() must invalidate cached descriptors'
  );

  // onDeviceLost({ clearReflections: true }) tears down everything
  registry.onDeviceLost({ clearReflections: true });
  assert.equal(registry.getStats().stagesIndexed, 0);
});

test('Bounded caches (createBoundedLayoutCache, lruMapSet, rememberBoundedNegativeKey, clearParserCaches) handle NaN/0 caps, LRU eviction, onDeviceLost, and destroy', () => {
  // lruMapSet & rememberBoundedNegativeKey reject NaN / <=0 caps (never unbounded)
  const m = new Map();
  reflectionLayoutBuilder.lruMapSet(m, 'a', 1, NaN);
  reflectionLayoutBuilder.lruMapSet(m, 'b', 2, 0);
  reflectionLayoutBuilder.lruMapSet(m, 'c', 3, -5);
  assert.equal(m.size, 0);

  const negSet = new Set();
  reflectionParser.rememberBoundedNegativeKey(negSet, 1n, NaN);
  reflectionParser.rememberBoundedNegativeKey(negSet, 2n, 0);
  reflectionParser.rememberBoundedNegativeKey(negSet, 3n, -1);
  assert.equal(negSet.size, 0);

  // Standalone createBoundedLayoutCache
  const cache = createBoundedLayoutCache(2);
  cache.set('k1', { id: 1 });
  cache.set('k2', { id: 2 });
  assert.deepEqual(cache.get('k1'), { id: 1 }); // promotes k1
  cache.set('k3', { id: 3 }); // evicts k2
  assert.equal(cache.has('k2'), false);
  assert.equal(cache.has('k1'), true);
  assert.equal(cache.has('k3'), true);
  assert.equal(cache.getStats().evictions, 1);
  assert.equal(cache.getStats().hits, 1);

  cache.onDeviceLost();
  assert.equal(cache.size, 0);
  assert.equal(cache.getStats().invalidations, 1);
  cache.set('k4', { id: 4 });
  assert.equal(cache.size, 1);

  cache.destroy();
  assert.equal(cache.destroyed, true);
  assert.equal(cache.size, 0);
  assert.equal(cache.set('k5', { id: 5 }), false);
  assert.equal(cache.get('k5'), undefined);

  // clearParserCaches clears module-level STAGE_PARAM_INFO_CACHE cleanly
  assert.doesNotThrow(() => clearParserCaches());
});

test('Malformed/truncated binary & JSON payloads, duplicate binding slots, and out-of-range offsets fail atomically with ManifestValidationError', () => {
  const enc = new TextEncoder();

  // Valid UTF-8 Uint8Array, ArrayBuffer, DataView slice, and BOM-prefixed JSON all parse cleanly
  const validSidecar = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000001234': {
        stage: 'compute',
        bindings: [{ group: 0, binding: 0, kind: 'uniform', source: { user_sgpr: 4, table_byte_offset: 0 } }],
      },
    },
  };
  const validJson = JSON.stringify(validSidecar);
  const validBytes = enc.encode(validJson);
  const parsedFromU8 = parseStageReflectionSidecar(validBytes);
  assert.equal(parsedFromU8.stageCount, 1);

  const paddedBuf = new ArrayBuffer(validBytes.length + 8);
  new Uint8Array(paddedBuf, 4, validBytes.length).set(validBytes);
  const dvSlice = new DataView(paddedBuf, 4, validBytes.length);
  const parsedFromDv = parseStageReflectionSidecar(dvSlice);
  assert.equal(parsedFromDv.stageCount, 1);

  const parsedFromBom = parseStageReflectionSidecar('\uFEFF' + validJson);
  assert.equal(parsedFromBom.stageCount, 1);

  // SharedArrayBuffer binary payload (copied cleanly before TextDecoder.decode)
  const sab = new SharedArrayBuffer(validBytes.length);
  new Uint8Array(sab).set(validBytes);
  const regSab = new ReflectionRegistry();
  regSab.loadManifest(new Uint8Array(sab));
  assert.equal(regSab.getStats().stagesIndexed, 1);

  // Truncated / empty / corrupt binary & JSON payloads rejected cleanly
  const badPayloads = [
    '',
    '   \n\t  ',
    validJson.slice(0, Math.floor(validJson.length / 2)),
    new Uint8Array(0),
    new ArrayBuffer(0),
    validBytes.subarray(0, 20), // truncated JSON bytes
    new Uint8Array([0x57, 0x47, 0x50, 0x4b, 0x02, 0x00, 0x00, 0x00]), // WGPK binary header
    new Uint8Array([0x7b, 0x22, 0xc3]), // truncated UTF-8 multi-byte sequence
    new Uint8Array([0xff, 0xfe, 0x00, 0x01]), // invalid UTF-8
  ];
  for (const bad of badPayloads) {
    assert.throws(() => decodeJsonPayloadInput(bad), ManifestValidationError);
    assert.throws(() => parseStageReflectionSidecar(bad), ManifestValidationError);
    assert.throws(() => parseReflectionManifest(bad), ManifestValidationError);
  }

  // isPlainObject rejects Uint8Array / ArrayBuffer / Map / Set while preserving cross-realm plain objects
  assert.equal(reflectionParser.isPlainObject(new Uint8Array(4)), false);
  assert.equal(reflectionParser.isPlainObject(new ArrayBuffer(4)), false);
  assert.equal(reflectionParser.isPlainObject(new Map()), false);
  assert.equal(reflectionParser.isPlainObject(new Set()), false);
  assert.equal(reflectionParser.isPlainObject(Object.create(null)), true);
  assert.equal(reflectionParser.isPlainObject(vm.runInNewContext('({ a: 1 })')), true);

  // Duplicate (group, binding) slots in S6 manifest rawShader.bindings rejected
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {},
        pipeline_layouts: {},
        shaders: {
          '0x000000000000aa10': {
            stage: 'compute',
            entry_point: 'cs_dup',
            bindings: [
              { group: 0, binding: 2, resource: 'buffer', in_layout: true },
              { group: 0, binding: 2, resource: 'buffer', in_layout: true },
            ],
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /duplicate binding at @group\(0\) @binding\(2\)/.test(err.message)
  );

  // Out-of-range group >= MAX_REFLECTED_GROUPS in S6 manifest bindings rejected
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {},
        pipeline_layouts: {},
        shaders: {
          '0x000000000000aa11': {
            stage: 'compute',
            entry_point: 'cs_oob_group',
            bindings: [{ group: 0xffffffff, binding: 0, resource: 'buffer', in_layout: true }],
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /exceeds reflection limit/.test(err.message)
  );

  // Duplicate rt_arena binding slot and rt_arena colliding with normal binding in sidecar rejected
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x000000000000aa12': {
            stage: 'compute',
            bindings: [
              { group: 3, binding: 16, kind: 'storage', source: { rt_arena: true } },
              { group: 3, binding: 16, kind: 'storage', source: { rt_arena: true } },
            ],
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /duplicate binding at @group\(3\) @binding\(16\)/.test(err.message)
  );
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x000000000000aa13': {
            stage: 'compute',
            bindings: [
              { group: 3, binding: 16, kind: 'storage', source: { rt_arena: true } },
              { group: 3, binding: 16, kind: 'storage', source: { user_sgpr: 4, table_byte_offset: 0 } },
            ],
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /duplicate binding at @group\(3\) @binding\(16\)/.test(err.message)
  );

  // Unsafe integer minBindingSize (1e20) rejected cleanly in normalizeLayoutEntry
  assert.throws(
    () =>
      reflectionParser.normalizeLayoutEntry(
        { binding: 0, visibility: 4, buffer: { type: 'uniform', minBindingSize: 1e20 } },
        'test.entry'
      ),
    ManifestValidationError
  );
});

test('In-flight fetch coalescing, retries, body-read/JSON failures, and clear()/destroy() mid-fetch leave zero poisoned cache entries', async () => {
  const validPayload = JSON.stringify({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000007777': {
        stage: 'compute',
        bindings: [{ group: 0, binding: 0, kind: 'uniform', source: { user_sgpr: 4, table_byte_offset: 0 } }],
      },
    },
  });

  // 1. Concurrent identical fetches coalesce into 1 network call
  let fetchCount = 0;
  let releaseResponse;
  const coalescedFetch = async () => {
    fetchCount += 1;
    await new Promise((resolve) => {
      releaseResponse = resolve;
    });
    return { ok: true, status: 200, text: async () => validPayload };
  };
  const reg1 = new ReflectionRegistry({ fetch: coalescedFetch });
  const pA = reg1.loadStageReflectionUrl('https://local.test/coalesce.reflect.json');
  const pB = reg1.loadStageReflectionUrl('https://local.test/coalesce.reflect.json');
  assert.strictEqual(pA, pB, 'concurrent identical fetches must coalesce');
  releaseResponse();
  const [resA, resB] = await Promise.all([pA, pB]);
  assert.strictEqual(resA, resB);
  assert.equal(fetchCount, 1);
  assert.equal(reg1.getStats().stagesIndexed, 1);

  // 2. Failed fetch (network error, truncated body, malformed JSON) NEVER poisons in-flight cache; retry succeeds
  let attempt = 0;
  const flakyFetch = async () => {
    attempt += 1;
    if (attempt === 1) throw new Error('ECONNRESET');
    if (attempt === 2) return { ok: true, status: 200, text: async () => { throw new Error('truncated stream'); } };
    if (attempt === 3) return { ok: true, status: 200, text: async () => '{"schema":"playgta6-stage-reflection",' };
    return { ok: true, status: 200, arrayBuffer: async () => new TextEncoder().encode(validPayload).buffer };
  };
  const reg2 = new ReflectionRegistry({ fetch: flakyFetch });
  await assert.rejects(reg2.loadStageReflectionUrl('https://local.test/flaky.reflect.json'), /ECONNRESET/);
  assert.equal(reg2.getStats().stagesIndexed, 0);
  await assert.rejects(reg2.loadStageReflectionUrl('https://local.test/flaky.reflect.json'), /truncated stream/);
  assert.equal(reg2.getStats().stagesIndexed, 0);
  await assert.rejects(reg2.loadStageReflectionUrl('https://local.test/flaky.reflect.json'), ManifestValidationError);
  assert.equal(reg2.getStats().stagesIndexed, 0);
  // 4th attempt succeeds via arrayBuffer() reader cleanly!
  await reg2.loadStageReflectionUrl('https://local.test/flaky.reflect.json');
  assert.equal(attempt, 4);
  assert.equal(reg2.getStats().stagesIndexed, 1);

  // 3. Opt-in retries recover from transient 503/network errors but never retry 404
  let retryCalls = 0;
  const reg3 = new ReflectionRegistry();
  await reg3.loadStageReflectionUrl(
    'https://local.test/transient.reflect.json',
    async () => {
      retryCalls += 1;
      if (retryCalls === 1) return { ok: false, status: 503, statusText: 'Service Unavailable' };
      if (retryCalls === 2) throw new Error('temporary disconnect');
      return { ok: true, status: 200, text: async () => validPayload };
    },
    { retries: 2, retryDelayMs: 0 }
  );
  assert.equal(retryCalls, 3);
  assert.equal(reg3.getStats().stagesIndexed, 1);

  let notFoundCalls = 0;
  await assert.rejects(
    reg3.loadStageReflectionUrl(
      'https://local.test/404.reflect.json',
      async () => {
        notFoundCalls += 1;
        return { ok: false, status: 404, statusText: 'Not Found' };
      },
      { retries: 3 }
    ),
    /HTTP 404/
  );
  assert.equal(notFoundCalls, 1, 'HTTP 404 must not be retried');

  // 4. clear() / destroy() during an in-flight fetch aborts registration so stale data never lands
  let releaseStale;
  const reg4 = new ReflectionRegistry({
    fetch: async () => {
      await new Promise((resolve) => {
        releaseStale = resolve;
      });
      return { ok: true, status: 200, text: async () => validPayload };
    },
  });
  const stalePromise = reg4.loadStageReflectionUrl('https://local.test/stale.reflect.json');
  reg4.clear();
  releaseStale();
  await assert.rejects(
    stalePromise,
    (err) => err instanceof ReflectionError && err.code === 'FETCH_ABORTED'
  );
  assert.equal(reg4.getStats().stagesIndexed, 0, 'aborted stale fetch must never populate cleared registry');
});

test('Dual classic Web Worker VM (including bare VM without bind_group_layout_guards.js) + Node CJS compatibility & exact export identity', () => {
  // Exact === identity for new & existing exports in Node CJS
  assert.strictEqual(reflectionLoader.decodeJsonPayloadInput, reflectionParser.decodeJsonPayloadInput);
  assert.strictEqual(reflectionLoader.clearParserCaches, reflectionParser.clearParserCaches);
  assert.strictEqual(reflectionLoader.DEFAULT_WEBGPU_LAYOUT_LIMITS, reflectionLayoutBuilder.DEFAULT_WEBGPU_LAYOUT_LIMITS);
  assert.strictEqual(reflectionLoader.createBoundedLayoutCache, reflectionLayoutBuilder.createBoundedLayoutCache);
  assert.strictEqual(reflectionLoader.checkBindGroupLayoutDescriptorsLimits, reflectionLayoutBuilder.checkBindGroupLayoutDescriptorsLimits);
  assert.strictEqual(reflectionLoader.checkVertexBufferLayoutsLimits, reflectionLayoutBuilder.checkVertexBufferLayoutsLimits);

  // Bare classic Worker VM (NO bind_group_layout_guards.js loaded): inline per-stage limit fallback still works!
  const bareVm = createClassicWorkerVm();
  runScriptInVm(bareVm, 'reflection_parser.js');
  runScriptInVm(bareVm, 'reflection_layout_builder.js');
  runScriptInVm(bareVm, 'reflection_loader.js');

  const bareBuilder = bareVm.PlayGta6ReflectionLayoutBuilder;
  const bareLoader = bareVm.PlayGta6ReflectionLoader;
  assert.strictEqual(bareLoader.createBoundedLayoutCache, bareBuilder.createBoundedLayoutCache);
  assert.strictEqual(bareLoader.checkBindGroupLayoutDescriptorsLimits, bareBuilder.checkBindGroupLayoutDescriptorsLimits);

  // Inline per-stage fallback rejects 9 storage buffers when limit is 8 even without bind_group_layout_guards.js
  const overStorage = [
    {
      entries: Array.from({ length: 9 }, (_, i) => ({
        binding: i,
        visibility: bareBuilder.SHADER_STAGE_BITS.COMPUTE,
        buffer: { type: 'storage' },
      })),
    },
  ];
  const bareLimitRes = bareBuilder.checkBindGroupLayoutDescriptorsLimits(overStorage, {
    maxStorageBuffersPerShaderStage: 8,
  });
  assert.equal(bareLimitRes.ok, false);
  assert.equal(bareLimitRes.stage, 'compute');
  assert.equal(bareLimitRes.category, 'storageBuffers');
  assert.equal(bareLimitRes.count, 9);
  assert.equal(bareLimitRes.limit, 8);

  // Double-load safety inside classic Worker VM
  assert.doesNotThrow(() => {
    runScriptInVm(bareVm, 'reflection_parser.js');
    runScriptInVm(bareVm, 'reflection_layout_builder.js');
    runScriptInVm(bareVm, 'reflection_loader.js');
  });
});
