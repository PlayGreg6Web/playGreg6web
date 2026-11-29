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

const PARSER_PATH = path.join(workersDir, 'reflection_parser.js');
const LAYOUT_BUILDER_PATH = path.join(workersDir, 'reflection_layout_builder.js');
const LOADER_PATH = path.join(workersDir, 'reflection_loader.js');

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

function runScriptInVm(sandbox, filePath) {
  const src = fs.readFileSync(filePath, 'utf8');
  vm.runInContext(src, sandbox, { filename: filePath });
}

function buildSampleManifestAndSidecar() {
  const bglVs0 = {
    entries: [
      {
        binding: 0,
        visibility: reflectionParser.SHADER_STAGE_BITS.VERTEX,
        buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 },
      },
      {
        binding: 1,
        visibility: reflectionParser.SHADER_STAGE_BITS.VERTEX,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
      },
    ],
  };
  const bglFs0 = {
    entries: [
      {
        binding: 1,
        visibility: reflectionParser.SHADER_STAGE_BITS.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
      },
      {
        binding: 2,
        visibility: reflectionParser.SHADER_STAGE_BITS.FRAGMENT,
        sampler: { type: 'filtering' },
      },
    ],
  };
  const bglFsConflict0 = {
    entries: [
      {
        binding: 1,
        visibility: reflectionParser.SHADER_STAGE_BITS.FRAGMENT,
        texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false },
      },
    ],
  };

  const idVs0 = reflectionParser.computeBindGroupLayoutHash(bglVs0);
  const idFs0 = reflectionParser.computeBindGroupLayoutHash(bglFs0);
  const idFsConflict0 = reflectionParser.computeBindGroupLayoutHash(bglFsConflict0);

  const manifest = {
    schema_version: 1,
    bind_group_layouts: {
      [idVs0]: bglVs0,
      [idFs0]: bglFs0,
      [idFsConflict0]: bglFsConflict0,
    },
    pipeline_layouts: {},
    shaders: {
      '0x000000000000aa01': {
        stage: 'vertex',
        entry_point: 'vs_main',
        bind_group_layouts: [idVs0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 0, name: 'cb_frame', resource: 'buffer', in_layout: true },
          { group: 0, binding: 1, name: 'tex_albedo', resource: 'texture', in_layout: true },
        ],
        vertex_inputs: [
          { location: 0, type: 'vec3<f32>', format: 'float32x3' },
          { location: 1, type: 'vec2<f32>', format: 'float32x2' },
        ],
        vs_outputs: [
          { semantic_reg: 1, location: 0 },
          { semantic_reg: 2, location: 1 },
        ],
      },
      '0x000000000000aa02': {
        stage: 'fragment',
        entry_point: 'fs_main',
        bind_group_layouts: [idFs0],
        layout_complete: true,
        bindings: [
          { group: 0, binding: 1, name: 'tex_albedo_fs', resource: 'texture', in_layout: true },
          { group: 0, binding: 2, name: 'smp_linear', resource: 'sampler', in_layout: true },
        ],
        ps_inputs: [{ semantic_reg: 2, location: 0, mask: 3 }],
      },
      '0x000000000000aa03': {
        stage: 'fragment',
        entry_point: 'fs_depth_conflict',
        bind_group_layouts: [idFsConflict0],
        layout_complete: true,
        bindings: [{ group: 0, binding: 1, name: 'tex_depth', resource: 'texture', in_layout: true }],
      },
    },
  };

  const sidecar = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000bb01': {
        stage: 'vertex',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'uniform',
            min_binding_size_bytes: 64,
            source: { user_sgpr: 8, table_byte_offset: 0 },
          },
        ],
        vertex_inputs: [
          { location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x3' },
          { location: 1, vb_slot: 0, byte_offset: 12, fetch_format: 'float32x2' },
        ],
        vs_outputs: [
          { semantic_reg: 1, location: 0 },
          { semantic_reg: 4, location: 1 },
        ],
      },
      '0x000000000000bb02': {
        stage: 'fragment',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'uniform',
            min_binding_size_bytes: 128,
            source: { user_sgpr: 8, table_byte_offset: 0 },
          },
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            view_dimension: '2d',
            sample_type: 'float',
            source: { resource_heap: true },
          },
          {
            group: 0,
            binding: 2,
            kind: 'sampler',
            source: { inline_sampler: { sdwords: [146, 15728640, 139460608, 0] } },
          },
        ],
        ps_inputs: [{ semantic_reg: 4, location: 0, mask: 15 }],
      },
    },
  };

  return { manifest, sidecar };
}

test('UMD dual loading: reflection_parser.js, reflection_layout_builder.js, and reflection_loader.js load standalone in Node and classic Worker VMs with double importScripts safety and zero global leaks', () => {
  assert.strictEqual(globalThis.PlayGta6ReflectionParser, reflectionParser);
  assert.strictEqual(globalThis.PlayGta6ReflectionLayoutBuilder, reflectionLayoutBuilder);
  assert.strictEqual(globalThis.PlayGta6ReflectionLoader, reflectionLoader);

  // 1. Standalone classic Worker VM for reflection_parser.js (no require, no importScripts)
  const parserVm = createClassicWorkerVm();
  runScriptInVm(parserVm, PARSER_PATH);
  assert.ok(parserVm.PlayGta6ReflectionParser, 'expected globalThis.PlayGta6ReflectionParser');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.fnv1a64, 'function');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.parseReflectionManifest, 'function');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.parseStageReflectionSidecar, 'function');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.parseBindingSource, 'function');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.parseMeshOutputLayout, 'function');
  assert.equal(typeof parserVm.PlayGta6ReflectionParser.resolveErrPath, 'function');
  // Zero leaked top-level lexical bindings
  assert.equal(parserVm.LAYOUT_MANIFEST_SCHEMA_VERSION, undefined);
  assert.equal(parserVm.fnv1a64, undefined);
  assert.equal(parserVm.parseReflectionManifest, undefined);
  assert.equal(parserVm.ReflectionError, undefined);
  // Double-load safety (zero SyntaxError)
  assert.doesNotThrow(() => runScriptInVm(parserVm, PARSER_PATH));

  // 2. Standalone classic Worker VM for reflection_layout_builder.js (bare: no require, no importScripts)
  const bareBuilderVm = createClassicWorkerVm();
  runScriptInVm(bareBuilderVm, LAYOUT_BUILDER_PATH);
  assert.ok(
    bareBuilderVm.PlayGta6ReflectionLayoutBuilder,
    'expected globalThis.PlayGta6ReflectionLayoutBuilder in bare VM'
  );
  assert.equal(typeof bareBuilderVm.PlayGta6ReflectionLayoutBuilder.buildBindGroupLayoutDescriptors, 'function');
  assert.equal(typeof bareBuilderVm.PlayGta6ReflectionLayoutBuilder.buildVertexBufferLayouts, 'function');
  assert.equal(typeof bareBuilderVm.PlayGta6ReflectionLayoutBuilder.lruMapGet, 'function');
  assert.equal(typeof bareBuilderVm.PlayGta6ReflectionLayoutBuilder.lruMapSet, 'function');
  assert.equal(bareBuilderVm.buildVertexBufferLayouts, undefined);
  assert.equal(bareBuilderVm.DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE, undefined);
  // Bare VM vertex buffer layout builder still works standalone
  const bareVbl = bareBuilderVm.PlayGta6ReflectionLayoutBuilder.buildVertexBufferLayouts([
    { location: 0, format: 'float32x3' },
    { location: 1, format: 'float32x2' },
  ]);
  assert.equal(bareVbl[0].arrayStride, 20);
  assert.equal(bareVbl[0].attributes.length, 2);
  // Double-load safety
  assert.doesNotThrow(() => runScriptInVm(bareBuilderVm, LAYOUT_BUILDER_PATH));

  // 3. Combined classic Worker VM loading reflection_loader.js via real importScripts
  const imported = [];
  const workerVm = createClassicWorkerVm();
  workerVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const resolved = path.resolve(workersDir, rel);
      runScriptInVm(workerVm, resolved);
    }
  };

  runScriptInVm(workerVm, LOADER_PATH);
  assert.deepEqual(imported, ['./reflection_parser.js', './reflection_layout_builder.js']);
  assert.ok(workerVm.PlayGta6ReflectionParser);
  assert.ok(workerVm.PlayGta6ReflectionLayoutBuilder);
  assert.ok(workerVm.PlayGta6ReflectionLoader);

  // Strict === identity inside classic Worker VM
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.fnv1a64,
    workerVm.PlayGta6ReflectionParser.fnv1a64
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.parseReflectionManifest,
    workerVm.PlayGta6ReflectionParser.parseReflectionManifest
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.parseStageReflectionSidecar,
    workerVm.PlayGta6ReflectionParser.parseStageReflectionSidecar
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.buildBindGroupLayoutDescriptors,
    workerVm.PlayGta6ReflectionLayoutBuilder.buildBindGroupLayoutDescriptors
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.buildVertexBufferLayouts,
    workerVm.PlayGta6ReflectionLayoutBuilder.buildVertexBufferLayouts
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLayoutBuilder.TRUSTED_LAYOUT_ENTRIES,
    workerVm.PlayGta6ReflectionParser.TRUSTED_LAYOUT_ENTRIES
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLayoutBuilder.BindingConflictError,
    workerVm.PlayGta6ReflectionParser.BindingConflictError
  );

  // Double importScripts of loader AND all 3 modules: zero SyntaxError, globalThis guard avoids re-import on loader reload
  const countBeforeSecondLoader = imported.length;
  assert.doesNotThrow(() => runScriptInVm(workerVm, LOADER_PATH));
  assert.equal(
    imported.length,
    countBeforeSecondLoader,
    'second load of reflection_loader.js must short-circuit via globalThis without re-running importScripts'
  );
  assert.doesNotThrow(() => {
    workerVm.importScripts(
      './reflection_parser.js',
      './reflection_layout_builder.js',
      './reflection_loader.js'
    );
    workerVm.importScripts(
      './reflection_parser.js',
      './reflection_layout_builder.js',
      './reflection_loader.js'
    );
  });

  // Zero top-level lexical binding leaks in combined Worker VM
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const LAYOUT_MANIFEST_SCHEMA_VERSION = 0;
      const DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE = 0;
      const ReflectionRegistry = null;
      const parseReflectionManifest = null;
      const buildBindGroupLayoutDescriptors = null;
      `,
      workerVm
    );
  });
});

test('Exact === export identity between reflection_loader.js, reflection_parser.js, and reflection_layout_builder.js in Node CommonJS', () => {
  const parserSharedExports = [
    'LAYOUT_MANIFEST_SCHEMA_VERSION',
    'STAGE_REFLECTION_SCHEMA',
    'STAGE_REFLECTION_VERSION',
    'STAGE_REFLECTION_MIN_VERSION',
    'STAGE_REFLECTION_VERSION_ROOT_TABLE_OFFSET',
    'STAGE_REFLECTION_VERSION_UNRESOLVED',
    'STAGE_REFLECTION_MAX_VERSION',
    'MAX_WEBGPU_BIND_GROUPS',
    'MAX_HEAP_INDEX_SHIFT',
    'MAX_LANE_INDEXED_WINDOW',
    'MAX_MESH_VERTICES',
    'MAX_MESH_PRIMITIVES',
    'MAX_MESH_ATTRIBUTES',
    'RT_ARENA_BIND_GROUP',
    'RT_ARENA_FIRST_BINDING',
    'RT_ARENA_LAST_BINDING',
    'RT_ARENA_FULL_MASK',
    'INLINE_SAMPLER_SDWORD_COUNT',
    'GRAPHICS_USER_DATA_BASE',
    'COMPUTE_USER_DATA_BASE',
    'MESH_USER_DATA_BASE',
    'TABLE_SLOT_BYTES',
    'UNIFORM_MIN_BINDING_SIZE_ALIGNMENT',
    'STORAGE_MIN_BINDING_SIZE_ALIGNMENT',
    'DEFAULT_NEGATIVE_LOOKUP_CACHE_SIZE',
    'DIAGNOSTIC_CODES',
    'SHADER_STAGE_BITS',
    'VERTEX_FORMAT_BYTE_SIZES',
    'ReflectionError',
    'ManifestValidationError',
    'BindingConflictError',
    'ShaderNotFoundError',
    'VertexLayoutError',
    'fnv1a64',
    'normalizeShaderHash',
    'formatShaderHash',
    'computeBindGroupLayoutHash',
    'computePipelineLayoutHash',
    'parseBindingSource',
    'parseMeshOutputLayout',
    'parseReflectionManifest',
    'parseStageReflectionSidecar',
  ];

  for (const key of parserSharedExports) {
    assert.strictEqual(
      reflectionLoader[key],
      reflectionParser[key],
      `reflectionLoader.${key} must be strictly === to reflection_parser.${key}`
    );
  }

  const layoutBuilderSharedExports = [
    'DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE',
    'DEFAULT_VERTEX_LAYOUT_CACHE_SIZE',
    'MAX_WEBGPU_BIND_GROUPS',
    'SHADER_STAGE_BITS',
    'VERTEX_FORMAT_BYTE_SIZES',
    'ReflectionError',
    'ManifestValidationError',
    'BindingConflictError',
    'VertexLayoutError',
    'buildBindGroupLayoutDescriptors',
    'buildVertexBufferLayouts',
  ];

  for (const key of layoutBuilderSharedExports) {
    assert.strictEqual(
      reflectionLoader[key],
      reflectionLayoutBuilder[key],
      `reflectionLoader.${key} must be strictly === to reflection_layout_builder.${key}`
    );
  }

  // Shared WeakSet for trusted pre-validated sidecar entries
  assert.strictEqual(
    reflectionLayoutBuilder.TRUSTED_LAYOUT_ENTRIES,
    reflectionParser.TRUSTED_LAYOUT_ENTRIES
  );

  // Loader-owned public exports remain present
  assert.equal(typeof reflectionLoader.diagnoseStageBindings, 'function');
  assert.equal(typeof reflectionLoader.synthesizeMissingStaticSamplers, 'function');
  assert.equal(typeof reflectionLoader.ReflectionRegistry, 'function');
});

test('Parser & layout-builder standalone parity with ReflectionRegistry and zero JSON.stringify / Object.keys steady state', () => {
  const { manifest, sidecar } = buildSampleManifestAndSidecar();

  const origStringify = JSON.stringify;
  const origObjectKeys = Object.keys;
  const origObjectEntries = Object.entries;
  let stringifyCalls = 0;
  let objectKeysCalls = 0;
  let objectEntriesCalls = 0;

  JSON.stringify = (...args) => {
    stringifyCalls += 1;
    return origStringify(...args);
  };
  Object.keys = (...args) => {
    objectKeysCalls += 1;
    return origObjectKeys(...args);
  };
  Object.entries = (...args) => {
    objectEntriesCalls += 1;
    return origObjectEntries(...args);
  };

  let parsedManifest;
  let parsedSidecar;
  let standaloneBgl;
  let registryBgl;
  let standaloneVbl;
  let registryVbl;

  try {
    parsedManifest = reflectionParser.parseReflectionManifest(manifest);
    parsedSidecar = reflectionParser.parseStageReflectionSidecar(sidecar);

    const vs = parsedManifest.shaders.get('0x000000000000aa01');
    const fsRec = parsedManifest.shaders.get('0x000000000000aa02');
    standaloneBgl = reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([vs, fsRec]);
    standaloneVbl = reflectionLayoutBuilder.buildVertexBufferLayouts(vs, 24);

    // Sidecar compact entries must be recognized by shared TRUSTED_LAYOUT_ENTRIES WeakSet
    const sidecarVs = parsedSidecar.getStageByHashFast(0xbb01n, 'vertex');
    const sidecarFs = parsedSidecar.getStageByHashFast(0xbb02n, 'fragment');
    assert.ok(sidecarVs && sidecarFs);
    assert.equal(
      reflectionLayoutBuilder.TRUSTED_LAYOUT_ENTRIES.has(sidecarVs.bindings[0].layoutEntry),
      true
    );
    const sidecarBgl = reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([sidecarVs, sidecarFs]);
    assert.equal(sidecarBgl.length, 1);
    assert.equal(sidecarBgl[0].entries.length, 3);
    assert.equal(sidecarBgl[0].entries[0].buffer.minBindingSize, 128);

    // LRU & deep-freeze helpers directly from reflection_layout_builder
    const lru = new Map();
    const frozenBgl = reflectionLayoutBuilder.deepFreezeBindGroupLayoutDescriptors(standaloneBgl);
    reflectionLayoutBuilder.lruMapSet(lru, 'k1', frozenBgl, 2);
    reflectionLayoutBuilder.lruMapSet(lru, 'k2', 'v2', 2);
    assert.strictEqual(reflectionLayoutBuilder.lruMapGet(lru, 'k1'), frozenBgl);
    reflectionLayoutBuilder.lruMapSet(lru, 'k3', 'v3', 2);
    assert.equal(lru.has('k2'), false);
    assert.strictEqual(lru.get('k1'), frozenBgl);

    // Parity with ReflectionRegistry
    const registry = new reflectionLoader.ReflectionRegistry();
    registry.loadManifest(manifest);
    registry.loadStageReflection(sidecar);
    registryBgl = registry.buildBindGroupLayoutDescriptors([0xaa01n, 0xaa02n]);
    registryVbl = registry.buildVertexBufferLayouts(0xaa01n, 24);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origObjectKeys;
    Object.entries = origObjectEntries;
  }

  assert.equal(stringifyCalls, 0, 'zero JSON.stringify calls in steady state');
  assert.equal(objectKeysCalls, 0, 'zero Object.keys calls in steady state');
  assert.equal(objectEntriesCalls, 0, 'zero Object.entries calls in steady state');

  assert.deepEqual(registryBgl, standaloneBgl);
  assert.deepEqual(registryVbl, standaloneVbl);
  assert.equal(Object.isFrozen(registryBgl), true);
  assert.equal(Object.isFrozen(registryVbl), true);

  // Conflict error thrown by layout builder matches loader & parser BindingConflictError via instanceof
  const vs = parsedManifest.shaders.get('0x000000000000aa01');
  const fsConflict = parsedManifest.shaders.get('0x000000000000aa03');
  assert.throws(
    () => reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([vs, fsConflict]),
    (err) =>
      err instanceof reflectionLayoutBuilder.BindingConflictError &&
      err instanceof reflectionParser.BindingConflictError &&
      err instanceof reflectionLoader.BindingConflictError &&
      err.group === 0 &&
      err.binding === 1
  );

  // Lazy error path resolver preserved in reflection_parser.js
  assert.equal(
    reflectionParser.resolveErrPath({ section: 'stages', key: '0x0000000000000001', field: 'bindings', index: 2, sub: 'source' }, '.user_sgpr'),
    'stages["0x0000000000000001"].bindings[2].source.user_sgpr'
  );
});
