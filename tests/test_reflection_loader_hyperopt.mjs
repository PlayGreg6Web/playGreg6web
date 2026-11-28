import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const reflectionMod = require('../web/workers/reflection_loader.js');
const pipelineCacheMod = require('../web/workers/pipeline_cache.js');

const {
  DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE,
  DEFAULT_VERTEX_LAYOUT_CACHE_SIZE,
  SHADER_STAGE_BITS,
  ReflectionError,
  ManifestValidationError,
  BindingConflictError,
  ShaderNotFoundError,
  VertexLayoutError,
  fnv1a64,
  normalizeShaderHash,
  formatShaderHash,
  computeBindGroupLayoutHash,
  computePipelineLayoutHash,
  parseBindingSource,
  parseMeshOutputLayout,
  parseReflectionManifest,
  parseStageReflectionSidecar,
  buildBindGroupLayoutDescriptors,
  buildVertexBufferLayouts,
  ReflectionRegistry,
} = reflectionMod;

const { WebGpuPipelineCache } = pipelineCacheMod;

function referenceFnv1a64BigInt(input) {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  let hash = 0xcbf29ce484222325n;
  for (let i = 0; i < bytes.length; i += 1) {
    hash ^= BigInt(bytes[i]);
    hash = (hash * 0x00000100000001b3n) & 0xffffffffffffffffn;
  }
  return hash;
}

function createMockGpuDevice() {
  let nextId = 1;
  return {
    bglCount: 0,
    plCount: 0,
    createBindGroupLayout(desc) {
      this.bglCount += 1;
      return { kind: 'GPUBindGroupLayout', id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      this.plCount += 1;
      return { kind: 'GPUPipelineLayout', id: nextId++, desc };
    },
  };
}

function buildMultiStageManifestFixture() {
  const bglVs0 = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 } },
      { binding: 1, visibility: SHADER_STAGE_BITS.VERTEX, texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false } },
    ],
  };
  const bglFs0 = {
    entries: [
      { binding: 1, visibility: SHADER_STAGE_BITS.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } },
      { binding: 2, visibility: SHADER_STAGE_BITS.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  };
  const bglFsAlt0 = {
    entries: [
      { binding: 1, visibility: SHADER_STAGE_BITS.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false } },
      { binding: 2, visibility: SHADER_STAGE_BITS.FRAGMENT, sampler: { type: 'comparison' } },
    ],
  };
  const bglCs0 = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.COMPUTE, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 16 } },
      { binding: 1, visibility: SHADER_STAGE_BITS.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  };
  const bglCsRo0 = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.COMPUTE, buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 16 } },
      { binding: 1, visibility: SHADER_STAGE_BITS.COMPUTE, storageTexture: { access: 'read-only', format: 'rgba16float', viewDimension: '2d-array' } },
    ],
  };
  const bglEmpty = { entries: [] };
  const bglGroup4 = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 16 } },
    ],
  };

  const idVs0 = computeBindGroupLayoutHash(bglVs0);
  const idFs0 = computeBindGroupLayoutHash(bglFs0);
  const idFsAlt0 = computeBindGroupLayoutHash(bglFsAlt0);
  const idCs0 = computeBindGroupLayoutHash(bglCs0);
  const idCsRo0 = computeBindGroupLayoutHash(bglCsRo0);
  const idEmpty = computeBindGroupLayoutHash(bglEmpty);
  const idGroup4 = computeBindGroupLayoutHash(bglGroup4);

  return {
    schema_version: 1,
    bind_group_layouts: {
      [idVs0]: bglVs0,
      [idFs0]: bglFs0,
      [idFsAlt0]: bglFsAlt0,
      [idCs0]: bglCs0,
      [idCsRo0]: bglCsRo0,
      [idEmpty]: bglEmpty,
      [idGroup4]: bglGroup4,
    },
    pipeline_layouts: {},
    shaders: {
      '0x0000000000001001': {
        stage: 'vertex',
        entry_point: 'vs_main',
        bind_group_layouts: [idVs0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 0, name: 'cb_cam', resource: 'buffer', in_layout: true },
          { group: 0, binding: 1, name: 'tex_v', resource: 'texture', in_layout: true },
        ],
        vertex_inputs: [
          { location: 0, type: 'vec3<f32>', format: 'float32x3' },
          { location: 1, type: 'vec2<f32>', format: 'float32x2' },
          { location: 2, type: 'vec4<f32>', format: 'float32x4' },
        ],
        vs_outputs: [
          { semantic_reg: 1, location: 0 },
          { semantic_reg: 2, location: 1 },
        ],
      },
      '0x0000000000001002': {
        stage: 'fragment',
        entry_point: 'fs_main',
        bind_group_layouts: [idFs0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 1, name: 'tex_f', resource: 'texture', in_layout: true },
          { group: 0, binding: 2, name: 'smp_f', resource: 'sampler', in_layout: true },
        ],
        ps_inputs: [{ semantic_reg: 2, location: 0, mask: 3 }],
      },
      '0x0000000000001003': {
        stage: 'fragment',
        entry_point: 'fs_depth_cmp',
        bind_group_layouts: [idFsAlt0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 1, name: 'tex_depth', resource: 'texture', in_layout: true },
          { group: 0, binding: 2, name: 'smp_cmp', resource: 'sampler', in_layout: true },
        ],
      },
      '0x0000000000001004': {
        stage: 'compute',
        entry_point: 'cs_rw',
        bind_group_layouts: [idCs0],
        layout_complete: true,
        workgroup_size: [64, 1, 1],
        bindings: [],
      },
      '0x0000000000001005': {
        stage: 'compute',
        entry_point: 'cs_ro',
        bind_group_layouts: [idCsRo0],
        layout_complete: true,
        workgroup_size: [8, 8, 1],
        bindings: [],
      },
      '0x0000000000001006': {
        stage: 'compute',
        entry_point: 'cs_incomplete',
        bind_group_layouts: [idCs0],
        layout_complete: false,
        bindings: [],
        requires_lowering: [{ kind: 'BindingArray', group: 0, binding: 2, detail: 'bindless' }],
      },
      '0x0000000000001007': {
        stage: 'compute',
        entry_point: 'cs_group4',
        bind_group_layouts: [idEmpty, idEmpty, idEmpty, idEmpty, idGroup4],
        layout_complete: true,
        bindings: [],
      },
    },
  };
}

test('fnv1a64 dual-u32 fast path matches BigInt reference across ASCII, UTF-8, and binary inputs', () => {
  const stringInputs = [
    '',
    'bgl:[]',
    'pl:[]',
    'bgl:[{"binding":0,"visibility":4,"buffer":{"type":"storage","hasDynamicOffset":false,"minBindingSize":4}}]',
    'a'.repeat(512),
    'rgba8unorm-srgb-unicode-\u00e9-\u2603-\ud83d\ude80',
  ];
  for (const s of stringInputs) {
    assert.equal(fnv1a64(s), referenceFnv1a64BigInt(s), `fnv1a64 mismatch for ${JSON.stringify(s)}`);
  }

  const bin = new Uint8Array([0, 1, 2, 127, 128, 254, 255, 0xde, 0xad, 0xbe, 0xef]);
  assert.equal(fnv1a64(bin), referenceFnv1a64BigInt(bin));
  assert.equal(fnv1a64(bin.buffer), referenceFnv1a64BigInt(bin));
  assert.equal(fnv1a64(new DataView(bin.buffer, 2, 5)), referenceFnv1a64BigInt(bin.subarray(2, 7)));

  // Pinned S6 content hash from shaders/src/reflect.rs
  assert.equal(
    computeBindGroupLayoutHash({
      entries: [
        {
          binding: 0,
          visibility: SHADER_STAGE_BITS.COMPUTE,
          buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 4 },
        },
      ],
    }),
    '0x472f25790659490f'
  );

  // Unsorted entries produce identical hash to sorted entries
  const e0 = { binding: 0, visibility: 1, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 } };
  const e2 = { binding: 2, visibility: 2, sampler: { type: 'filtering' } };
  const e5 = { binding: 5, visibility: 2, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } };
  assert.equal(
    computeBindGroupLayoutHash({ entries: [e5, e0, e2] }),
    computeBindGroupLayoutHash({ entries: [e0, e2, e5] })
  );
});

test('5,000-stage manifest + FSSM .interstage.json overlay registration and repeated lookups maintain exact parity', () => {
  const STAGE_COUNT = 5000;
  const BASE_HASH = 0x4000000000000000n;

  const bglVs = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 } },
    ],
  };
  const bglFs = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 128 } },
      { binding: 1, visibility: SHADER_STAGE_BITS.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } },
      { binding: 2, visibility: SHADER_STAGE_BITS.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  };
  const bglCs = {
    entries: [
      { binding: 0, visibility: SHADER_STAGE_BITS.COMPUTE, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 16 } },
    ],
  };

  const idVs = computeBindGroupLayoutHash(bglVs);
  const idFs = computeBindGroupLayoutHash(bglFs);
  const idCs = computeBindGroupLayoutHash(bglCs);

  const manifestShaders = {};
  const interstageStages = {};

  for (let i = 0; i < STAGE_COUNT; i += 1) {
    const hash = BASE_HASH + BigInt(i);
    const hashHex = `0x${hash.toString(16).padStart(16, '0')}`;
    const mod = i % 3;
    if (mod === 0) {
      manifestShaders[hashHex] = {
        stage: 'vertex',
        entry_point: `vs_${i}`,
        bind_group_layouts: [idVs],
        layout_complete: true,
        bindings: [{ group: 0, binding: 0, name: 'cb_vs', resource: 'buffer', in_layout: true }],
        vertex_inputs: [
          { location: 0, type: 'vec3<f32>', format: 'float32x3' },
          { location: 1, type: 'vec2<f32>', format: 'float32x2' },
        ],
      };
      // Overlay FSSM vs_outputs on every 2nd vertex stage via .interstage.json sidecar
      if (i % 6 === 0) {
        interstageStages[hashHex] = {
          stage: 'vertex',
          bindings: [
            { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
          ],
          vertex_inputs: [
            { location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x3' },
            { location: 1, vb_slot: 0, byte_offset: 12, fetch_format: 'float32x2' },
          ],
          vs_outputs: [
            { semantic_reg: 1, location: 0 },
            { semantic_reg: 2, location: 1 },
            { semantic_reg: 5, location: 2 },
          ],
        };
      }
    } else if (mod === 1) {
      manifestShaders[hashHex] = {
        stage: 'fragment',
        entry_point: `fs_${i}`,
        bind_group_layouts: [idFs],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 0, name: 'cb_fs', resource: 'buffer', in_layout: true },
          { group: 0, binding: 1, name: 'tex_0', resource: 'texture', in_layout: true },
          { group: 0, binding: 2, name: 'smp_0', resource: 'sampler', in_layout: true },
        ],
      };
      if (i % 6 === 1) {
        interstageStages[hashHex] = {
          stage: 'fragment',
          bindings: [
            { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 128, source: { user_sgpr: 8, table_byte_offset: 0 } },
            { group: 0, binding: 1, kind: 'texture', view_dimension: '2d', sample_type: 'float', source: { resource_heap: true } },
            { group: 0, binding: 2, kind: 'sampler', source: { inline_sampler: { sdwords: [146, 15728640, 139460608, 0] } } },
          ],
          ps_inputs: [
            { semantic_reg: 2, location: 0, mask: 3 },
            { semantic_reg: 5, location: 1, mask: 15 },
          ],
        };
      }
    } else {
      manifestShaders[hashHex] = {
        stage: 'compute',
        entry_point: `cs_${i}`,
        bind_group_layouts: [idCs],
        layout_complete: true,
        workgroup_size: [64, 1, 1],
        bindings: [{ group: 0, binding: 0, name: 'rw_buf', resource: 'buffer', in_layout: true }],
      };
    }
  }

  const manifest = {
    schema_version: 1,
    bind_group_layouts: { [idVs]: bglVs, [idFs]: bglFs, [idCs]: bglCs },
    pipeline_layouts: {},
    shaders: manifestShaders,
  };
  const interstageSidecar = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: interstageStages,
  };

  const registry = new ReflectionRegistry();
  registry.loadManifest(manifest);
  assert.equal(registry.getStats().shaderCount, STAGE_COUNT);

  // Overlay FSSM .interstage.json sidecar
  registry.loadStageReflection(interstageSidecar);
  assert.equal(registry.getStats().stageCount, STAGE_COUNT);

  // Repeated lookups across canonical hex, uppercase hex, bare 16-hex, BigInt, and fast hash
  for (let i = 0; i < STAGE_COUNT; i += 25) {
    const hash = BASE_HASH + BigInt(i);
    const hex = `0x${hash.toString(16).padStart(16, '0')}`;
    const bare = hex.slice(2);
    const upper = `0X${bare.toUpperCase()}`;

    const byHex = registry.getShaderReflection(hex);
    const byBare = registry.getShaderReflection(bare);
    const byUpper = registry.getShaderReflection(upper);
    const byFast = registry.getStageByHashFast(hash);

    assert.ok(byHex, `missing stage at index ${i}`);
    assert.strictEqual(byBare, byHex);
    assert.strictEqual(byUpper, byHex);
    assert.strictEqual(byFast, byHex);

    if (i % 6 === 0) {
      assert.equal(byHex.vsOutputs.length, 3);
      assert.equal(byHex.vs_outputs[2].semantic_reg, 5);
      assert.equal(byHex.vs_outputs[2].location, 2);
    } else if (i % 6 === 1) {
      assert.equal(byHex.psInputs.length, 2);
      assert.equal(byHex.ps_inputs[0].semantic_reg, 2);
      assert.equal(byHex.ps_inputs[0].mask, 3);
    }
  }

  // Merge VS (i=0, overlaid) + FS (i=1, overlaid) and verify parity against standalone builder
  const vs0 = registry.getStageByHashFast(BASE_HASH);
  const fs1 = registry.getStageByHashFast(BASE_HASH + 1n);
  const cachedMerged = registry.buildBindGroupLayoutDescriptors([vs0, fs1]);
  const cachedMergedAgain = registry.buildBindGroupLayoutDescriptors([fs1.hashHex, vs0.hash]);
  const uncachedMerged = buildBindGroupLayoutDescriptors([vs0, fs1]);

  assert.deepEqual(cachedMerged, uncachedMerged);
  assert.strictEqual(cachedMergedAgain, cachedMerged, 'reversed stage order must hit same cached immutable descriptors');
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 1);

  const cachedVbl = registry.buildVertexBufferLayouts(vs0, 32);
  const cachedVblAgain = registry.buildVertexBufferLayouts(vs0.hashHex, 32);
  const uncachedVbl = buildVertexBufferLayouts(vs0, 32);
  assert.deepEqual(cachedVbl, uncachedVbl);
  assert.strictEqual(cachedVblAgain, cachedVbl);
  assert.equal(registry.getStats().vertexLayoutCacheHits, 1);
});

test('buildBindGroupLayoutDescriptors and buildVertexBufferLayouts caches hit, stay immutable, never collide, evict via LRU, and invalidate on mutation', () => {
  assert.equal(DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE, 1024);
  assert.equal(DEFAULT_VERTEX_LAYOUT_CACHE_SIZE, 1024);

  const registry = new ReflectionRegistry({
    maxLayoutDescriptorCacheSize: 3,
    maxVertexLayoutCacheSize: 3,
  });
  registry.loadManifest(buildMultiStageManifestFixture());

  // 1. Bind group layout descriptor caching + order independence + deep freeze
  const d1 = registry.buildBindGroupLayoutDescriptors([0x1001n, 0x1002n]);
  const d1Hit = registry.buildBindGroupLayoutDescriptors(['fs_main', 'vs_main']);
  assert.strictEqual(d1Hit, d1);
  assert.equal(Object.isFrozen(d1), true);
  assert.equal(Object.isFrozen(d1[0]), true);
  assert.equal(Object.isFrozen(d1[0].entries), true);
  assert.equal(Object.isFrozen(d1[0].entries[0]), true);
  assert.equal(Object.isFrozen(d1[0].entries[0].buffer), true);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 1);

  // Exact parity against standalone builder
  const vsRec = registry.getShaderReflection(0x1001n);
  const fsRec = registry.getShaderReflection(0x1002n);
  assert.deepEqual(d1, buildBindGroupLayoutDescriptors([vsRec, fsRec]));

  // 2. No collisions across distinct binding types, visibilities, and options
  const dCsRw = registry.buildBindGroupLayoutDescriptors([0x1004n]);
  const dCsRo = registry.buildBindGroupLayoutDescriptors([0x1005n]);
  assert.notDeepEqual(dCsRw, dCsRo);
  assert.equal(dCsRw[0].entries[0].buffer.type, 'storage');
  assert.equal(dCsRo[0].entries[0].buffer.type, 'read-only-storage');
  assert.equal(dCsRw[0].entries[1].storageTexture.format, 'rgba8unorm');
  assert.equal(dCsRo[0].entries[1].storageTexture.format, 'rgba16float');

  // Distinct visibility/sampleType/samplerType between fs_main (0x1002) and fs_depth_cmp (0x1003)
  const dFsStd = registry.buildBindGroupLayoutDescriptors([0x1002n]);
  const dFsDepth = registry.buildBindGroupLayoutDescriptors([0x1003n]);
  assert.equal(dFsStd[0].entries[0].texture.sampleType, 'float');
  assert.equal(dFsDepth[0].entries[0].texture.sampleType, 'depth');
  assert.equal(dFsStd[0].entries[1].sampler.type, 'filtering');
  assert.equal(dFsDepth[0].entries[1].sampler.type, 'comparison');

  // Options sensitivity: incomplete layout allowed when requireLayoutComplete=false, rejected when true
  const dIncAllowed = registry.buildBindGroupLayoutDescriptors([0x1006n], { requireLayoutComplete: false });
  assert.equal(dIncAllowed.length, 1);
  assert.throws(
    () => registry.buildBindGroupLayoutDescriptors([0x1006n], { requireLayoutComplete: true }),
    (err) => err instanceof ReflectionError && err.code === 'INCOMPLETE_LAYOUT'
  );

  // Options sensitivity: group 4 allowed with maxBindGroups=8, rejected with maxBindGroups=4
  const dG4Allowed = registry.buildBindGroupLayoutDescriptors([0x1007n], { maxBindGroups: 8 });
  assert.equal(dG4Allowed.length, 5);
  assert.throws(
    () => registry.buildBindGroupLayoutDescriptors([0x1007n], { maxBindGroups: 4 }),
    (err) => err instanceof ReflectionError && err.code === 'GROUP_INDEX_OUT_OF_RANGE'
  );

  // 3. Bounded LRU eviction check (cap = 3)
  registry.clear({ resetStats: true });
  registry.loadManifest(buildMultiStageManifestFixture());

  const k1 = registry.buildBindGroupLayoutDescriptors([0x1001n]); // [1001]
  const k2 = registry.buildBindGroupLayoutDescriptors([0x1002n]); // [1001, 1002]
  const k3 = registry.buildBindGroupLayoutDescriptors([0x1004n]); // [1001, 1002, 1004]
  assert.equal(registry._layoutDescriptorCache.size, 3);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 0);

  // Touch k1 to make it MRU; k2 becomes LRU
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1001n]), k1);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 1);

  // Insert k4 -> evicts k2
  const k4 = registry.buildBindGroupLayoutDescriptors([0x1005n]);
  assert.equal(registry._layoutDescriptorCache.size, 3);
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1001n]), k1); // still cached -> hit 2
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1004n]), k3); // still cached -> hit 3
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1005n]), k4); // still cached -> hit 4
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 4);

  // k2 was evicted -> miss (returns equal value, new frozen instance), then hit on next call
  const k2Rebuilt = registry.buildBindGroupLayoutDescriptors([0x1002n]);
  assert.deepEqual(k2Rebuilt, k2);
  assert.notStrictEqual(k2Rebuilt, k2);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 4);
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1002n]), k2Rebuilt);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 5);

  // 4. Vertex buffer layout caching, distinct options, and LRU cap = 3
  const vAuto = registry.buildVertexBufferLayouts(0x1001n);
  const vAutoHit = registry.buildVertexBufferLayouts('vs_main');
  assert.strictEqual(vAutoHit, vAuto);
  assert.equal(Object.isFrozen(vAuto), true);
  assert.equal(Object.isFrozen(vAuto[0]), true);
  assert.equal(Object.isFrozen(vAuto[0].attributes), true);
  assert.equal(Object.isFrozen(vAuto[0].attributes[0]), true);
  assert.equal(vAuto[0].arrayStride, 36); // 12 + 8 + 16
  assert.equal(registry.getStats().vertexLayoutCacheHits, 1);

  const vStride48 = registry.buildVertexBufferLayouts(0x1001n, 48);
  const vInst = registry.buildVertexBufferLayouts(0x1001n, 48, { stepMode: 'instance' });
  assert.equal(vStride48[0].arrayStride, 48);
  assert.equal(vStride48[0].stepMode, 'vertex');
  assert.equal(vInst[0].stepMode, 'instance');
  assert.equal(registry._vertexLayoutCache.size, 3);

  // Format overrides & attribute offsets produce distinct cached layouts without collision
  const vFmtOverride = registry.buildVertexBufferLayouts(0x1001n, { formatOverrides: { 2: 'unorm8x4' } });
  assert.equal(vFmtOverride[0].arrayStride, 24); // 12 + 8 + 4
  assert.equal(vFmtOverride[0].attributes[2].format, 'unorm8x4');
  assert.strictEqual(
    registry.buildVertexBufferLayouts(0x1001n, { formatOverrides: { 2: 'unorm8x4' } }),
    vFmtOverride
  );
  const vOffOverride = registry.buildVertexBufferLayouts(0x1001n, {
    formatOverrides: { 2: 'unorm8x4' },
    attributeOffsets: { 2: 32 },
  });
  assert.equal(vOffOverride[0].arrayStride, 36);
  assert.equal(vOffOverride[0].attributes[2].offset, 32);
  assert.notStrictEqual(vOffOverride, vFmtOverride);

  // 5. Re-registering a stage invalidates BOTH layout caches immediately!
  const beforeReReg = registry.buildBindGroupLayoutDescriptors([0x1004n]);
  const beforeVbl = registry.buildVertexBufferLayouts(0x1001n);
  assert.equal(beforeReReg[0].entries[0].buffer.type, 'storage');
  assert.equal(beforeVbl[0].arrayStride, 36);

  registry.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000001004': {
        stage: 'compute',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 256, source: { user_sgpr: 4, table_byte_offset: 0 } },
        ],
      },
      '0x0000000000001001': {
        stage: 'vertex',
        bindings: [],
        vertex_inputs: [{ location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x4' }],
      },
    },
  });

  assert.equal(registry._layoutDescriptorCache.size, 0);
  assert.equal(registry._vertexLayoutCache.size, 0);

  const afterReReg = registry.buildBindGroupLayoutDescriptors([0x1004n]);
  const afterVbl = registry.buildVertexBufferLayouts(0x1001n);
  assert.equal(afterReReg[0].entries[0].buffer.type, 'uniform');
  assert.equal(afterReReg[0].entries[0].buffer.minBindingSize, 256);
  assert.equal(afterVbl[0].arrayStride, 16);
  assert.equal(afterVbl[0].attributes.length, 1);

  // 6. clear() invalidates both caches, resetStats() zeroes cache-hit counters
  assert.ok(registry._layoutDescriptorCache.size > 0);
  assert.ok(registry._vertexLayoutCache.size > 0);
  registry.resetStats();
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 0);
  assert.equal(registry.getStats().vertexLayoutCacheHits, 0);
  // Warm caches still hit after resetStats()
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors([0x1004n]), afterReReg);
  assert.strictEqual(registry.buildVertexBufferLayouts(0x1001n), afterVbl);
  assert.equal(registry.getStats().layoutDescriptorCacheHits, 1);
  assert.equal(registry.getStats().vertexLayoutCacheHits, 1);

  registry.clear();
  assert.equal(registry._layoutDescriptorCache.size, 0);
  assert.equal(registry._vertexLayoutCache.size, 0);

  // 7. Ad-hoc mutable reflection objects are NOT cached by registry
  const adHoc = {
    stage: 'compute',
    entryPoint: 'cs_adhoc',
    bindings: [{ group: 0, binding: 0, buffer: { type: 'uniform', minBindingSize: 16 } }],
    vertexInputs: [{ location: 0, format: 'float32x2' }],
  };
  const adHocLayout1 = registry.buildBindGroupLayoutDescriptors([adHoc]);
  assert.equal(adHocLayout1[0].entries[0].buffer.minBindingSize, 16);
  adHoc.bindings[0].buffer.minBindingSize = 64;
  const adHocLayout2 = registry.buildBindGroupLayoutDescriptors([adHoc]);
  assert.equal(adHocLayout2[0].entries[0].buffer.minBindingSize, 64);

  const adHocVbl1 = registry.buildVertexBufferLayouts(adHoc);
  assert.equal(adHocVbl1[0].arrayStride, 8);
  adHoc.vertexInputs[0].format = 'float32x4';
  const adHocVbl2 = registry.buildVertexBufferLayouts(adHoc);
  assert.equal(adHocVbl2[0].arrayStride, 16);

  // 8. Cache disable mode (0) and constructor validation
  const noCacheReg = new ReflectionRegistry({
    maxLayoutDescriptorCacheSize: 0,
    maxVertexLayoutCacheSize: 0,
  });
  noCacheReg.loadManifest(buildMultiStageManifestFixture());
  noCacheReg.buildBindGroupLayoutDescriptors([0x1001n, 0x1002n]);
  noCacheReg.buildBindGroupLayoutDescriptors([0x1001n, 0x1002n]);
  noCacheReg.buildVertexBufferLayouts(0x1001n);
  noCacheReg.buildVertexBufferLayouts(0x1001n);
  assert.equal(noCacheReg.getStats().layoutDescriptorCacheHits, 0);
  assert.equal(noCacheReg.getStats().vertexLayoutCacheHits, 0);

  assert.throws(() => new ReflectionRegistry({ maxLayoutDescriptorCacheSize: -1 }), RangeError);
  assert.throws(() => new ReflectionRegistry({ maxLayoutDescriptorCacheSize: 1.5 }), RangeError);
  assert.throws(() => new ReflectionRegistry({ maxVertexLayoutCacheSize: -1 }), RangeError);
  assert.throws(() => new ReflectionRegistry({ maxVertexLayoutCacheSize: NaN }), RangeError);
});

test('zero JSON.stringify and zero Object.keys calls during steady-state manifest/sidecar indexing, hashing, lookups, and layout builds', () => {
  const manifest = buildMultiStageManifestFixture();
  const sidecar = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000002001': {
        stage: 'vertex',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
        ],
        vertex_inputs: [
          { location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x3' },
          { location: 1, vb_slot: 0, byte_offset: 12, fetch_format: 'float32x2' },
        ],
        vs_outputs: [{ semantic_reg: 1, location: 0 }],
      },
      '0x0000000000002002': {
        stage: 'fragment',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 128, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 1, kind: 'texture', view_dimension: '2d', sample_type: 'float', source: { resource_heap: true } },
          { group: 0, binding: 2, kind: 'sampler', source: { inline_sampler: { sdwords: [146, 15728640, 139460608, 0] } } },
        ],
        ps_inputs: [{ semantic_reg: 1, location: 0, mask: 15 }],
      },
    },
  };

  const device = createMockGpuDevice();
  const pipelineCache = new WebGpuPipelineCache({ device });

  const origStringify = JSON.stringify;
  const origObjectKeys = Object.keys;
  const origObjectEntries = Object.entries;
  let stringifyCalls = 0;
  let objectKeysCalls = 0;
  let objectEntriesCalls = 0;

  JSON.stringify = function trappedStringify(...args) {
    stringifyCalls += 1;
    return origStringify.apply(this, args);
  };
  Object.keys = function trappedKeys(...args) {
    objectKeysCalls += 1;
    return origObjectKeys.apply(this, args);
  };
  Object.entries = function trappedEntries(...args) {
    objectEntriesCalls += 1;
    return origObjectEntries.apply(this, args);
  };

  try {
    const registry = new ReflectionRegistry();
    registry.loadManifest(manifest);
    registry.loadStageReflection(sidecar);

    // Hash normalization & BGL/PL hashing
    const h = normalizeShaderHash('0x0000000000002001');
    assert.equal(formatShaderHash(h), '0x0000000000002001');
    assert.equal(formatShaderHash('0x0000000000002001'), '0x0000000000002001');

    // Lookups (hits + canonical misses)
    const vs = registry.getShaderReflection('0x0000000000002001');
    const fs = registry.getStageByHashFast(0x2002n, 'fragment');
    assert.ok(vs && fs);
    assert.equal(registry.getShaderReflection('0x00000000deadbeef'), undefined);
    assert.equal(registry.getStageByHashFast(0xdeadbeefn), undefined);

    // Cold + cached bind group layout descriptor builds
    const d1 = registry.buildBindGroupLayoutDescriptors([vs, fs]);
    const d2 = registry.buildBindGroupLayoutDescriptors([fs, vs]);
    assert.strictEqual(d1, d2);
    assert.equal(computeBindGroupLayoutHash(d1[0]).length, 18);
    assert.equal(computePipelineLayoutHash([computeBindGroupLayoutHash(d1[0])]).length, 18);

    // Standalone cold buildBindGroupLayoutDescriptors & buildVertexBufferLayouts
    const standaloneBgl = buildBindGroupLayoutDescriptors([vs, fs]);
    assert.equal(standaloneBgl.length, 1);
    const standaloneVbl = buildVertexBufferLayouts(vs, 32, {
      formatOverrides: { 1: 'float16x2' },
      attributeOffsets: { 1: 16 },
    });
    assert.equal(standaloneVbl[0].arrayStride, 32);

    // Cached vertex buffer layout builds (with and without overrides)
    const v1 = registry.buildVertexBufferLayouts(vs, 32);
    const v2 = registry.buildVertexBufferLayouts(0x2001n, 32);
    assert.strictEqual(v1, v2);
    const v3 = registry.buildVertexBufferLayouts(vs, {
      stride: 32,
      formatOverrides: { 1: 'float16x2' },
      attributeOffsets: { 1: 16 },
    });
    const v4 = registry.buildVertexBufferLayouts(vs, {
      stride: 32,
      formatOverrides: { 1: 'float16x2' },
      attributeOffsets: { 1: 16 },
    });
    assert.strictEqual(v3, v4);

    // Build pipeline layout directly on device (bypassing pipelineCache internals)
    const pl = registry.buildPipelineLayout(device, null, [0x1001n, 0x1002n], { label: 'test_pl' });
    assert.equal(pl.kind, 'GPUPipelineLayout');
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origObjectKeys;
    Object.entries = origObjectEntries;
  }

  assert.equal(stringifyCalls, 0, 'steady-state reflection loading, hashing, and layout building must make 0 JSON.stringify calls');
  assert.equal(objectKeysCalls, 0, 'steady-state reflection loading, hashing, and layout building must make 0 Object.keys calls');
  assert.equal(objectEntriesCalls, 0, 'steady-state reflection loading, hashing, and layout building must make 0 Object.entries calls');

  // Verify pipelineCache integration works cleanly too
  const reg2 = new ReflectionRegistry();
  reg2.loadManifest(manifest);
  const plCached = reg2.buildPipelineLayout(device, pipelineCache, [0x1001n, 0x1002n]);
  assert.equal(plCached.kind, 'GPUPipelineLayout');
});

test('strictly preserves malformed-document validation errors, error classes, and exact error paths', () => {
  // Manifest errors
  assert.throws(
    () => parseReflectionManifest('{ bad'),
    (err) => err instanceof ManifestValidationError && /malformed JSON/.test(err.message)
  );
  assert.throws(
    () => parseReflectionManifest({ schema_version: 99, shaders: {} }),
    (err) => err instanceof ManifestValidationError && err.path === 'schema_version'
  );
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {
          '0x0000000000000001': {
            entries: [
              { binding: 0, visibility: 1, buffer: { type: 'bad_type' } },
            ],
          },
        },
        shaders: {},
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'bind_group_layouts["0x0000000000000001"].entries[0].buffer.type' &&
      /invalid buffer type/.test(err.message)
  );
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {
          '0x0000000000000001': {
            entries: [
              { binding: 0, visibility: 1, buffer: { type: 'uniform' }, sampler: { type: 'filtering' } },
            ],
          },
        },
        shaders: {},
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'bind_group_layouts["0x0000000000000001"].entries[0]' &&
      /found \[buffer, sampler\]/.test(err.message)
  );
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {},
        shaders: {
          '0x0000000000000001': {
            stage: 'vertex',
            entry_point: 'vs_main',
            bindings: [
              { group: 0, binding: 0, resource: 'sampler', source: { inline_sampler: { sdwords: [1, 2, -3, 4] } } },
            ],
          },
        },
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'shaders["0x0000000000000001"].bindings[0].source.inline_sampler.sdwords[2]'
  );

  // Sidecar v1/v2/v3 errors with exact paths
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x0000000000000001': {
            stage: 'fragment',
            bindings: [
              {
                group: 0,
                binding: 0,
                kind: 'texture',
                view_dimension: 'invalid_dim',
                source: { resource_heap: true },
              },
            ],
          },
        },
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'stages["0x0000000000000001"].bindings[0].view_dimension'
  );
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x0000000000000001': {
            stage: 'compute',
            bindings: [
              { group: 0, binding: 0, kind: 'storage', source: { unresolved: true } },
            ],
          },
        },
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'stages["0x0000000000000001"].bindings[0].source.unresolved'
  );
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x0000000000000001': {
            stage: 'vertex',
            bindings: [],
            vs_outputs: [{ semantic_reg: 1, location: 0 }, { semantic_reg: 300, location: 1 }],
          },
        },
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'stages["0x0000000000000001"].vs_outputs[1].semantic_reg'
  );
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x0000000000000001': {
            stage: 'compute',
            mesh_output: { max_vertices: 16, max_primitives: 16, vertex_words: 6 },
            bindings: [],
          },
        },
      }),
    (err) =>
      err instanceof ManifestValidationError &&
      err.path === 'stages["0x0000000000000001"].mesh_output.vertex_words'
  );

  // Vertex layout errors (including unsorted inputs with invalid format or duplicate location)
  assert.throws(
    () =>
      buildVertexBufferLayouts([
        { location: 2, format: 'float32x3' },
        { location: 0, format: 'float32x2' },
        { location: 1, format: 'not_a_format' },
      ]),
    (err) => err instanceof VertexLayoutError && /@location\(1\)/.test(err.message)
  );
  assert.throws(
    () =>
      buildVertexBufferLayouts([
        { location: 2, format: 'float32x3' },
        { location: 0, format: 'float32x2' },
        { location: 2, format: 'float32x4' },
      ]),
    (err) => err instanceof VertexLayoutError && /Duplicate vertex input @location\(2\)/.test(err.message)
  );
  assert.throws(
    () => buildVertexBufferLayouts([], -4),
    (err) => err instanceof VertexLayoutError && /non-negative integer/.test(err.message)
  );

  // BindingConflictError lazy side formatting preserves exact names, stages, and layoutJson
  const registry = new ReflectionRegistry();
  registry.loadManifest(buildMultiStageManifestFixture());
  assert.throws(
    () => registry.buildBindGroupLayoutDescriptors([0x1001n, 0x1003n]),
    (err) =>
      err instanceof BindingConflictError &&
      err.code === 'BINDING_CONFLICT' &&
      err.group === 0 &&
      err.binding === 1 &&
      /tex_v/.test(err.message) &&
      /tex_depth/.test(err.message) &&
      /unfilterable-float/.test(err.message) &&
      /depth/.test(err.message)
  );
  // Conflict is not cached and throws again on repeat call
  assert.throws(
    () => registry.buildBindGroupLayoutDescriptors([0x1001n, 0x1003n]),
    (err) => err instanceof BindingConflictError
  );
  assert.equal(registry.getStats().bindingConflicts, 2);

  // ShaderNotFoundError preserved
  assert.throws(
    () => registry.buildVertexBufferLayouts('0x00000000deadbeef'),
    (err) => err instanceof ShaderNotFoundError && err.code === 'SHADER_NOT_FOUND'
  );

  // Direct parseBindingSource & parseMeshOutputLayout path preservation
  assert.throws(
    () => parseBindingSource({ sampler_heap: { base_user_sgpr: 1, stride: 0, index: { user_sgpr: 2, shift: 4 } } }, 'custom.src'),
    (err) => err instanceof ManifestValidationError && err.path === 'custom.src.sampler_heap.stride'
  );
  assert.throws(
    () => parseMeshOutputLayout({ max_vertices: 999, max_primitives: 16, vertex_words: 8 }, 'custom.mesh'),
    (err) => err instanceof ManifestValidationError && err.path === 'custom.mesh.max_vertices'
  );
});
