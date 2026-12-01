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
const pipelineKeyCodec = require('../web/workers/pipeline_key_codec.js');

const {
  RO_PACK_BIND_GROUP,
  RO_PACK_BINDING,
  RO_PACK_MAX_ENTRIES,
  ST_SPILL_BIND_GROUP,
  ST_SPILL_BINDING,
  ST_SPILL_MAX_ENTRIES,
  RT_ARENA_BIND_GROUP,
  RT_ARENA_FIRST_BINDING,
  RT_ARENA_LAST_BINDING,
  SHADER_STAGE_BITS,
  DIAGNOSTIC_CODES,
  ManifestValidationError,
  ReflectionError,
  parseBindingSource,
  parseRoPackLayout,
  parseStSpillLayout,
  parseReflectionManifest,
  parseStageReflectionSidecar,
  buildBindGroupLayoutDescriptors,
  diagnoseStageBindings,
  ReflectionRegistry,
} = reflectionLoader;

function createClassicWorkerVm() {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    Uint32Array,
    Uint8Array,
    Int32Array,
    Float64Array,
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

test('ro_pack / st_spill constants and parsers export with strict === identity across parser, loader, and classic Worker VM', () => {
  assert.equal(RO_PACK_BIND_GROUP, 3);
  assert.equal(RO_PACK_BINDING, 5);
  assert.equal(RO_PACK_MAX_ENTRIES, 256);
  assert.equal(ST_SPILL_BIND_GROUP, 3);
  assert.equal(ST_SPILL_BINDING, 6);
  assert.equal(ST_SPILL_MAX_ENTRIES, 256);
  assert.equal(DIAGNOSTIC_CODES.RO_PACK_GROUP_CONFLICT, 'RO_PACK_GROUP_CONFLICT');
  assert.equal(DIAGNOSTIC_CODES.ST_SPILL_GROUP_CONFLICT, 'ST_SPILL_GROUP_CONFLICT');

  const shared = [
    'RO_PACK_BIND_GROUP',
    'RO_PACK_BINDING',
    'RO_PACK_MAX_ENTRIES',
    'ST_SPILL_BIND_GROUP',
    'ST_SPILL_BINDING',
    'ST_SPILL_MAX_ENTRIES',
    'parseRoPackLayout',
    'parseStSpillLayout',
  ];
  for (const key of shared) {
    assert.strictEqual(reflectionLoader[key], reflectionParser[key], `strict === mismatch for ${key}`);
  }

  // Classic Web Worker VM dual compatibility + double importScripts safety
  const workerVm = createClassicWorkerVm();
  workerVm.importScripts = (...urls) => {
    for (const rel of urls) {
      runScriptInVm(workerVm, path.resolve(workersDir, rel));
    }
  };
  runScriptInVm(workerVm, path.join(workersDir, 'reflection_loader.js'));
  runScriptInVm(workerVm, path.join(workersDir, 'pipeline_key_codec.js'));

  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.parseRoPackLayout,
    workerVm.PlayGta6ReflectionParser.parseRoPackLayout
  );
  assert.strictEqual(
    workerVm.PlayGta6ReflectionLoader.parseStSpillLayout,
    workerVm.PlayGta6ReflectionParser.parseStSpillLayout
  );
  assert.equal(typeof workerVm.PlayGta6PipelineKeyCodec.isRoPackReflectionBinding, 'function');
  assert.equal(typeof workerVm.PlayGta6PipelineKeyCodec.isStSpillReflectionBinding, 'function');
  assert.equal(typeof workerVm.PlayGta6PipelineKeyCodec.isRuntimeGroup3ReflectionBinding, 'function');
  // Double-load safety and zero global leaks
  assert.doesNotThrow(() => {
    runScriptInVm(workerVm, path.join(workersDir, 'reflection_parser.js'));
    runScriptInVm(workerVm, path.join(workersDir, 'reflection_layout_builder.js'));
    runScriptInVm(workerVm, path.join(workersDir, 'reflection_loader.js'));
    runScriptInVm(workerVm, path.join(workersDir, 'pipeline_key_codec.js'));
  });
  assert.equal(workerVm.RO_PACK_BIND_GROUP, undefined);
  assert.equal(workerVm.ST_SPILL_BIND_GROUP, undefined);
});

test('parseBindingSource parses and strictly validates ro_pack and st_spill sources', () => {
  assert.deepEqual(parseBindingSource({ ro_pack: true }), { kind: 'ro_pack', roPack: true });
  assert.deepEqual(parseBindingSource({ st_spill: true }), { kind: 'st_spill', stSpill: true });

  const invalidCases = [
    [{ ro_pack: false }, /ro_pack source must be true/],
    [{ ro_pack: 1 }, /ro_pack source must be true/],
    [{ st_spill: false }, /st_spill source must be true/],
    [{ st_spill: 'yes' }, /st_spill source must be true/],
    [{ ro_pack: true, st_spill: true }, /cannot be combined/],
    [{ ro_pack: true, rt_arena: true }, /cannot be combined/],
    [{ st_spill: true, rt_arena: true }, /cannot be combined/],
    [{ ro_pack: true, user_sgpr: 8, table_byte_offset: 0 }, /cannot be combined/],
    [{ st_spill: true, user_sgpr: 8, table_byte_offset: 0 }, /cannot be combined/],
    [{ ro_pack: true, unresolved: true }, /cannot be combined/],
    [{ st_spill: true, unresolved: true }, /cannot be combined/],
    [{ ro_pack: true, static_sampler: 0 }, /cannot be combined/],
    [{ st_spill: true, inline_sampler: { sdwords: [1, 2, 3, 4] } }, /cannot be combined/],
    [{ ro_pack: true, resource_heap: true }, /cannot be combined/],
    [
      {
        st_spill: true,
        cbv_indexed_resource_heap: {
          cbv: { user_sgpr: 8, root_descriptor: true },
          byte_offset: 0,
          shift: 5,
        },
      },
      /cannot be combined/,
    ],
  ];

  for (const [bad, pattern] of invalidCases) {
    assert.throws(
      () => parseBindingSource(bad, 'test.source'),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected ${JSON.stringify(bad)} to throw matching ${pattern}`
    );
  }
});

test('parseStageReflectionSidecar parses valid ro_pack, st_spill, and rect_list_expanded stages across v1/v2/v3', () => {
  const sidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000a001': {
        stage: 'vertex',
        rect_list_expanded: true,
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'uniform',
            min_binding_size_bytes: 64,
            source: { user_sgpr: 8, table_byte_offset: 0 },
          },
          {
            group: 3,
            binding: 5,
            kind: 'read_only_storage',
            source: { ro_pack: true },
          },
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [
            {
              slot: 0,
              kind: 'uniform',
              min_binding_size_bytes: 256,
              source: { user_sgpr: 8, table_byte_offset: 32 },
            },
            {
              slot: 1,
              kind: 'read_only_storage',
              source: { user_sgpr: 9, root_descriptor: true, table_byte_offset: 64 },
            },
            {
              slot: 2,
              kind: 'uniform',
              min_binding_size_bytes: 16,
              source: { unresolved: 'dynamic_cb_off' },
            },
            {
              slot: 3,
              kind: 'read_only_storage',
              min_binding_size_bytes: 0,
              source: {
                cbv_indexed_resource_heap: {
                  cbv: { user_sgpr: 10, root_descriptor: true },
                  byte_offset: 8,
                  shift: 5,
                },
              },
            },
          ],
        },
      },
      '0x000000000000a002': {
        stage: 'compute',
        rt_arena: true,
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'uniform',
            min_binding_size_bytes: 64,
            source: { user_sgpr: 4, root_constants: true },
          },
          {
            group: 3,
            binding: 5,
            kind: 'read_only_storage',
            source: { ro_pack: true },
          },
          {
            group: 3,
            binding: 6,
            kind: 'storage',
            source: { st_spill: true },
          },
          {
            group: 3,
            binding: 16,
            source: { rt_arena: true },
          },
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [
            {
              slot: 0,
              kind: 'uniform',
              min_binding_size_bytes: 64,
              source: { user_sgpr: 5, table_byte_offset: 0 },
            },
          ],
        },
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 0,
              view_dimension: '2d',
              storage_format: 22,
              source: { user_sgpr: 5, table_byte_offset: 32 },
            },
            {
              slot: 1,
              view_dimension: '3d',
              storage_format: 40,
              source: {
                resource_heap: {
                  base_user_sgpr: 0,
                  stride: 32,
                  index: { user_sgpr: 4, shift: 5 },
                },
              },
            },
          ],
        },
      },
      '0x000000000000a003': {
        stage: 'fragment',
        rect_list_expanded: false,
        bindings: [],
      },
    },
  });

  assert.equal(sidecar.stageCount, 3);
  assert.equal(sidecar.roPackStages, 2);
  assert.equal(sidecar.stSpillStages, 1);
  assert.equal(sidecar.rectListExpandedStages, 1);
  assert.equal(sidecar.rtArenaStages, 1);
  assert.equal(sidecar.unresolvedBindings, 1);
  assert.equal(sidecar.getStats().roPackStages, 2);
  assert.equal(sidecar.getStats().stSpillStages, 1);
  assert.equal(sidecar.getStats().rectListExpandedStages, 1);

  const vs = sidecar.getStageByHashFast(0xa001n, 'vertex');
  assert.equal(vs.rectListExpanded, true);
  assert.equal(vs.rect_list_expanded, true);
  assert.equal(vs.hasRoPack, true);
  assert.equal(vs.hasStSpill, false);
  assert.equal(vs.stSpill, null);
  assert.equal(vs.bindings.length, 1, 'ro_pack binding at @group(3) @binding(5) is runtime-owned and excluded from user bindings');
  assert.strictEqual(vs.roPack, vs.ro_pack);
  assert.equal(vs.roPack.group, 3);
  assert.equal(vs.roPack.binding, 5);
  assert.equal(vs.roPack.entries.length, 4);
  assert.equal(vs.roPack.entries[0].slot, 0);
  assert.equal(vs.roPack.entries[0].kind, 'uniform');
  assert.equal(vs.roPack.entries[0].minBindingSizeBytes, 256);
  assert.equal(vs.roPack.entries[1].minBindingSizeBytes, 0);
  assert.deepEqual(vs.roPack.entries[1].source, {
    kind: 'root_descriptor',
    userSgpr: 9,
    tableByteOffset: 64,
    rootTableOffsetGiven: true,
  });
  assert.deepEqual(vs.roPack.entries[2].source, {
    kind: 'unresolved',
    unresolved: true,
    reason: 'dynamic_cb_off',
  });
  assert.equal(Object.isFrozen(vs.roPack), true);
  assert.equal(Object.isFrozen(vs.roPack.entries), true);
  assert.equal(Object.isFrozen(vs.roPack.entries[0]), true);

  // Group 3 BGL on parsed stage includes binding 5 (read-only-storage)
  assert.equal(vs.bindGroupLayouts.length, 4);
  assert.deepEqual(vs.bindGroupLayouts[3].entries, [
    {
      binding: 5,
      visibility: SHADER_STAGE_BITS.VERTEX,
      buffer: {
        type: 'read-only-storage',
        hasDynamicOffset: false,
        minBindingSize: 0,
      },
    },
  ]);

  const cs = sidecar.getStageByHashFast(0xa002n, 'compute');
  assert.equal(cs.rectListExpanded, false);
  assert.equal(cs.hasRoPack, true);
  assert.equal(cs.hasStSpill, true);
  assert.equal(cs.hasRtArena, true);
  assert.equal(cs.bindings.length, 1);
  assert.strictEqual(cs.stSpill, cs.st_spill);
  assert.equal(cs.stSpill.group, 3);
  assert.equal(cs.stSpill.binding, 6);
  assert.equal(cs.stSpill.entries.length, 2);
  assert.equal(cs.stSpill.entries[0].viewDimension, '2d');
  assert.equal(cs.stSpill.entries[0].storageFormat, 22);
  assert.equal(cs.stSpill.entries[1].viewDimension, '3d');
  assert.equal(cs.stSpill.entries[1].storageFormat, 40);
  assert.equal(cs.bindGroupLayouts.length, 4);
  assert.deepEqual(cs.bindGroupLayouts[3].entries, [
    {
      binding: 5,
      visibility: SHADER_STAGE_BITS.COMPUTE,
      buffer: {
        type: 'read-only-storage',
        hasDynamicOffset: false,
        minBindingSize: 0,
      },
    },
    {
      binding: 6,
      visibility: SHADER_STAGE_BITS.COMPUTE,
      buffer: {
        type: 'storage',
        hasDynamicOffset: false,
        minBindingSize: 0,
      },
    },
  ]);

  const fsStage = sidecar.getStageByHashFast(0xa003n, 'fragment');
  assert.equal(fsStage.rectListExpanded, false);

  // Max-size boundary: 256 contiguous entries in both ro_pack and st_spill are accepted
  const maxRoEntries = [];
  const maxSpEntries = [];
  for (let i = 0; i < 256; i += 1) {
    maxRoEntries.push({
      slot: i,
      kind: i % 2 === 0 ? 'uniform' : 'read_only_storage',
      source: { user_sgpr: 4, table_byte_offset: i * 32 },
    });
    maxSpEntries.push({
      slot: i,
      view_dimension: i % 2 === 0 ? '2d' : '3d',
      storage_format: i,
      source: { user_sgpr: 4, table_byte_offset: i * 32 },
    });
  }
  const maxSidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000a256': {
        stage: 'compute',
        bindings: [
          { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
          { group: 3, binding: 6, kind: 'storage', source: { st_spill: true } },
        ],
        ro_pack: { group: 3, binding: 5, entries: maxRoEntries },
        st_spill: { group: 3, binding: 6, entries: maxSpEntries },
      },
    },
  });
  assert.equal(maxSidecar.getStage(0xa256n).roPack.entries.length, 256);
  assert.equal(maxSidecar.getStage(0xa256n).stSpill.entries.length, 256);
});

test('parseStageReflectionSidecar enforces strict ro_pack, st_spill, bidirectional, and rect_list_expanded rejection rules', () => {
  const validRoTable = {
    group: 3,
    binding: 5,
    entries: [{ slot: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 0 } }],
  };
  const validSpTable = {
    group: 3,
    binding: 6,
    entries: [
      {
        slot: 0,
        view_dimension: '2d',
        storage_format: 22,
        source: { user_sgpr: 4, table_byte_offset: 0 },
      },
    ],
  };

  const invalidStages = [
    // ro_pack binding contract violations
    [
      'ro_pack wrong group',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 2, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: validRoTable,
      },
      /ro_pack binding must be group 3, binding 5/,
    ],
    [
      'ro_pack wrong binding',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 6, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: validRoTable,
      },
      /ro_pack binding must be group 3, binding 5/,
    ],
    [
      'ro_pack wrong kind (uniform)',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'uniform', source: { ro_pack: true } }],
        ro_pack: validRoTable,
      },
      /must have kind "read_only_storage"/,
    ],
    [
      'ro_pack wrong kind (storage)',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'storage', source: { ro_pack: true } }],
        ro_pack: validRoTable,
      },
      /must have kind "read_only_storage"/,
    ],
    [
      'ro_pack binding without stage-level table',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
      },
      /requires a non-empty stage-level ro_pack table/,
    ],
    [
      'stage-level ro_pack table without ro_pack binding',
      3,
      {
        stage: 'fragment',
        bindings: [],
        ro_pack: validRoTable,
      },
      /requires an ro_pack binding/,
    ],
    [
      'ro_pack table empty entries',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: { group: 3, binding: 5, entries: [] },
      },
      /non-empty array/,
    ],
    [
      'ro_pack table > 256 entries',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: Array.from({ length: 257 }, (_, i) => ({
            slot: i,
            kind: 'uniform',
            source: { user_sgpr: 8, table_byte_offset: 0 },
          })),
        },
      },
      /at most 256/,
    ],
    [
      'ro_pack non-contiguous slots',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [
            { slot: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 0 } },
            { slot: 2, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 32 } },
          ],
        },
      },
      /contiguous 1/,
    ],
    [
      'ro_pack disallowed entry kind (storage)',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'storage', source: { user_sgpr: 8, table_byte_offset: 0 } }],
        },
      },
      /kind must be "uniform" or "read_only_storage"/,
    ],
    [
      'ro_pack disallowed nested source (ro_pack)',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'uniform', source: { ro_pack: true } }],
        },
      },
      /not allowed inside ro_pack/,
    ],
    [
      'ro_pack unresolved in v2 rejected',
      2,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'uniform', source: { unresolved: true } }],
        },
      },
      /version >= 3/,
    ],
    [
      'ro_pack null entry source rejected',
      3,
      {
        stage: 'fragment',
        bindings: [{ group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } }],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'uniform', source: null }],
        },
      },
      /source must be an object/,
    ],
    // st_spill binding contract violations
    [
      'st_spill wrong group',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 1, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: validSpTable,
      },
      /st_spill binding must be group 3, binding 6/,
    ],
    [
      'st_spill wrong binding',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 5, kind: 'storage', source: { st_spill: true } }],
        st_spill: validSpTable,
      },
      /st_spill binding must be group 3, binding 6/,
    ],
    [
      'st_spill wrong kind (read_only_storage)',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'read_only_storage', source: { st_spill: true } }],
        st_spill: validSpTable,
      },
      /must have kind "storage"/,
    ],
    [
      'st_spill binding without stage-level table',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
      },
      /requires a non-empty stage-level st_spill table/,
    ],
    [
      'stage-level st_spill table without st_spill binding',
      3,
      {
        stage: 'compute',
        bindings: [],
        st_spill: validSpTable,
      },
      /requires an st_spill binding/,
    ],
    [
      'st_spill bad view_dimension (2d-array)',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 0,
              view_dimension: '2d-array',
              storage_format: 22,
              source: { user_sgpr: 4, table_byte_offset: 0 },
            },
          ],
        },
      },
      /view_dimension must be "2d" or "3d"/,
    ],
    [
      'st_spill storage_format out of range (256)',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 0,
              view_dimension: '2d',
              storage_format: 256,
              source: { user_sgpr: 4, table_byte_offset: 0 },
            },
          ],
        },
      },
      /storage_format must be an integer in 0\.\.255/,
    ],
    [
      'st_spill entry unresolved source rejected in v3',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 0,
              view_dimension: '2d',
              storage_format: 22,
              source: { unresolved: true },
            },
          ],
        },
      },
      /cannot have an unresolved source/,
    ],
    [
      'st_spill entry null source rejected',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 0,
              view_dimension: '2d',
              storage_format: 22,
              source: null,
            },
          ],
        },
      },
      /cannot be null or missing/,
    ],
    [
      'st_spill non-contiguous slots rejected',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [
            {
              slot: 1,
              view_dimension: '2d',
              storage_format: 22,
              source: { user_sgpr: 4, table_byte_offset: 0 },
            },
          ],
        },
      },
      /contiguous 0/,
    ],
    [
      'st_spill > 256 entries rejected',
      3,
      {
        stage: 'compute',
        bindings: [{ group: 3, binding: 6, kind: 'storage', source: { st_spill: true } }],
        st_spill: {
          group: 3,
          binding: 6,
          entries: Array.from({ length: 257 }, (_, i) => ({
            slot: i,
            view_dimension: '2d',
            storage_format: 22,
            source: { user_sgpr: 4, table_byte_offset: 0 },
          })),
        },
      },
      /at most 256/,
    ],
    // rect_list_expanded contract violations
    [
      'rect_list_expanded true on fragment rejected',
      3,
      { stage: 'fragment', rect_list_expanded: true, bindings: [] },
      /only valid on vertex stages/,
    ],
    [
      'rect_list_expanded true on compute rejected',
      3,
      { stage: 'compute', rect_list_expanded: true, bindings: [] },
      /only valid on vertex stages/,
    ],
    [
      'rect_list_expanded non-boolean rejected',
      3,
      { stage: 'vertex', rect_list_expanded: 'true', bindings: [] },
      /rect_list_expanded must be a boolean/,
    ],
    [
      'rect_list_expanded null rejected',
      3,
      { stage: 'vertex', rect_list_expanded: null, bindings: [] },
      /rect_list_expanded must be a boolean/,
    ],
  ];

  for (const [label, version, stageObj, pattern] of invalidStages) {
    assert.throws(
      () =>
        parseStageReflectionSidecar({
          schema: 'playgta6-stage-reflection',
          version,
          stages: { '0x000000000000bad1': stageObj },
        }),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Case "${label}" should throw ManifestValidationError matching ${pattern}`
    );
  }

  // Standalone parseRoPackLayout / parseStSpillLayout & parseReflectionManifest rect_list_expanded
  assert.throws(() => parseRoPackLayout({ group: 2, binding: 5, entries: [] }), ManifestValidationError);
  assert.throws(() => parseStSpillLayout({ group: 3, binding: 7, entries: [] }), ManifestValidationError);
  assert.throws(
    () =>
      parseReflectionManifest({
        schema_version: 1,
        bind_group_layouts: {},
        pipeline_layouts: {},
        shaders: {
          '0x000000000000bad2': {
            stage: 'fragment',
            entry_point: 'fs_main',
            bind_group_layouts: [],
            bindings: [],
            rect_list_expanded: true,
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /only valid on vertex stages/.test(err.message)
  );
});

test('reflection_layout_builder builds group 3 BGL with ro_pack (@binding(5)), st_spill (@binding(6)), and rt_arena (16..21) cleanly coexisting', () => {
  const { VERTEX, FRAGMENT, COMPUTE } = SHADER_STAGE_BITS;

  const sidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000c001': {
        stage: 'vertex',
        rect_list_expanded: true,
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 32 } }],
        },
      },
      '0x000000000000c002': {
        stage: 'fragment',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 128, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
          { group: 3, binding: 6, kind: 'storage', source: { st_spill: true } },
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, table_byte_offset: 64 } }],
        },
        st_spill: {
          group: 3,
          binding: 6,
          entries: [{ slot: 0, view_dimension: '2d', storage_format: 22, source: { user_sgpr: 8, table_byte_offset: 96 } }],
        },
      },
    },
  });

  const vs = sidecar.getStage(0xc001n);
  const fs = sidecar.getStage(0xc002n);

  // Single-stage VS (fast path)
  const vsDesc = buildBindGroupLayoutDescriptors([vs]);
  assert.equal(vsDesc.length, 4);
  assert.equal(vsDesc[1].entries.length, 0);
  assert.equal(vsDesc[2].entries.length, 0);
  assert.deepEqual(vsDesc[3].entries, [
    {
      binding: 5,
      visibility: VERTEX,
      buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 0 },
    },
  ]);

  // Multi-stage VS + FS merge: binding 5 ORs visibility (VERTEX | FRAGMENT), binding 6 has FRAGMENT
  const gfxDesc = buildBindGroupLayoutDescriptors([vs, fs]);
  assert.equal(gfxDesc.length, 4);
  assert.equal(gfxDesc[0].entries[0].visibility, VERTEX | FRAGMENT);
  assert.equal(gfxDesc[0].entries[0].buffer.minBindingSize, 128);
  assert.deepEqual(gfxDesc[3].entries, [
    {
      binding: 5,
      visibility: VERTEX | FRAGMENT,
      buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 0 },
    },
    {
      binding: 6,
      visibility: FRAGMENT,
      buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 },
    },
  ]);

  // Coexistence with rt_arena bindings 16..21 in group 3 (ad-hoc / manifest reflection without pre-inserted 5/6)
  const rtArenaGroup3Entries = [];
  for (let b = RT_ARENA_FIRST_BINDING; b <= RT_ARENA_LAST_BINDING; b += 1) {
    rtArenaGroup3Entries.push({
      binding: b,
      visibility: COMPUTE,
      buffer: {
        type: b === 20 ? 'read-only-storage' : 'storage',
        hasDynamicOffset: false,
        minBindingSize: 0,
      },
    });
  }
  const combinedComputeRefl = {
    stage: 'compute',
    entryPoint: 'cs_rt_ro_st',
    hasRoPack: true,
    hasStSpill: true,
    rtArenaMask: 0x3f,
    bindGroupLayouts: [
      {
        group: 0,
        entries: [{ binding: 0, visibility: COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 } }],
      },
      { group: 1, entries: [] },
      { group: 2, entries: [] },
      { group: 3, entries: rtArenaGroup3Entries },
    ],
  };

  const combinedDesc = buildBindGroupLayoutDescriptors([combinedComputeRefl]);
  assert.equal(combinedDesc.length, 4);
  assert.deepEqual(
    combinedDesc[3].entries.map((e) => e.binding),
    [5, 6, 16, 17, 18, 19, 20, 21]
  );
  assert.equal(combinedDesc[3].entries[0].buffer.type, 'read-only-storage');
  assert.equal(combinedDesc[3].entries[1].buffer.type, 'storage');
  assert.equal(combinedDesc[3].entries[6].buffer.type, 'read-only-storage'); // binding 20 pg6_arena_dir

  // Raw bindings-only reflection object without bindGroupLayouts
  const rawBindingsRefl = {
    stage: 'compute',
    bindings: [
      { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
      { group: 3, binding: 6, kind: 'storage', source: { st_spill: true } },
    ],
  };
  const rawDesc = buildBindGroupLayoutDescriptors([rawBindingsRefl]);
  assert.equal(rawDesc.length, 4);
  assert.deepEqual(rawDesc[3].entries, [
    { binding: 5, visibility: COMPUTE, buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 0 } },
    { binding: 6, visibility: COMPUTE, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 } },
  ]);

  // Per-stage WebGPU binding limit guard passes cleanly on compacted ro_pack + st_spill stage
  const limitRes = reflectionLayoutBuilder.checkBindGroupLayoutDescriptorsLimits(gfxDesc, {
    maxUniformBuffersPerShaderStage: 12,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
  });
  assert.equal(limitRes.ok, true);

  // maxBindGroups < 4 rejects group 3 ro_pack / st_spill cleanly
  assert.throws(
    () => buildBindGroupLayoutDescriptors([vs], { maxBindGroups: 3 }),
    (err) => err instanceof ReflectionError && err.code === 'GROUP_INDEX_OUT_OF_RANGE'
  );
});

test('ReflectionRegistry & diagnoseStageBindings handle ro_pack, st_spill, rect_list_expanded telemetry and conflict checks', () => {
  const registry = new ReflectionRegistry();
  const doc = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000d001': {
        stage: 'vertex',
        rect_list_expanded: true,
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [{ slot: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 32 } }],
        },
      },
      '0x000000000000d002': {
        stage: 'compute',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', source: { user_sgpr: 4, table_byte_offset: 0 } },
          { group: 3, binding: 6, kind: 'storage', source: { st_spill: true } },
        ],
        st_spill: {
          group: 3,
          binding: 6,
          entries: [{ slot: 0, view_dimension: '2d', storage_format: 22, source: { user_sgpr: 4, table_byte_offset: 32 } }],
        },
      },
    },
  };

  registry.loadStageReflection(doc);
  let stats = registry.getStats();
  assert.equal(stats.roPackStages, 1);
  assert.equal(stats.stSpillStages, 1);
  assert.equal(stats.rectListExpandedStages, 1);

  // Overwriting a stage updates counters without drifting
  registry.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000d001': {
        stage: 'vertex',
        bindings: [],
      },
    },
  });
  stats = registry.getStats();
  assert.equal(stats.roPackStages, 0);
  assert.equal(stats.rectListExpandedStages, 0);
  assert.equal(stats.stSpillStages, 1);

  // Registry buildBindGroupLayoutDescriptors caches frozen descriptors including group 3 binding 6
  const cachedBgl = registry.buildBindGroupLayoutDescriptors(0xd002n);
  assert.equal(Object.isFrozen(cachedBgl), true);
  assert.equal(cachedBgl.length, 4);
  assert.equal(cachedBgl[3].entries[0].binding, 6);
  assert.equal(cachedBgl[3].entries[0].buffer.type, 'storage');
  assert.strictEqual(registry.buildBindGroupLayoutDescriptors(0xd002n), cachedBgl);

  // diagnoseStageBindings on valid ro_pack / st_spill stages
  const rs = {
    parameters: [
      { type: 'table', ranges: [{ type: 'cbv', count: 2, base_register: 0, space: 0 }, { type: 'uav', count: 2, base_register: 0, space: 0 }] },
    ],
  };
  const diagCompute = registry.diagnoseStageBindings(0xd002n, rs);
  assert.equal(diagCompute.ok, true);
  assert.equal(diagCompute.hasStSpill, true);
  assert.equal(diagCompute.hasRoPack, false);
  assert.equal(diagCompute.rectListExpanded, false);

  // Raw stage with misplaced ro_pack / st_spill bindings or user group 3 collision emits structured diagnostics
  const badDiag = diagnoseStageBindings(
    {
      stage: 'fragment',
      hasRoPack: true,
      hasStSpill: true,
      bindings: [
        { group: 2, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
        { group: 3, binding: 6, kind: 'read_only_storage', source: { st_spill: true } },
        { group: 3, binding: 0, kind: 'uniform', source: { user_sgpr: 8, table_byte_offset: 0 } },
      ],
    },
    rs
  );
  assert.equal(badDiag.ok, false);
  assert.equal(badDiag.diagnostics.some((d) => d.code === DIAGNOSTIC_CODES.RO_PACK_GROUP_CONFLICT), true);
  assert.equal(badDiag.diagnostics.some((d) => d.code === DIAGNOSTIC_CODES.ST_SPILL_GROUP_CONFLICT), true);

  registry.clear({ resetStats: true });
  stats = registry.getStats();
  assert.equal(stats.roPackStages, 0);
  assert.equal(stats.stSpillStages, 0);
  assert.equal(stats.rectListExpandedStages, 0);
});

test('pipeline_key_codec supports ro_pack, st_spill, and rect_list_expanded predicates, normalization, and distinct keys', () => {
  const {
    isRtArenaReflectionBinding,
    isRoPackReflectionBinding,
    isStSpillReflectionBinding,
    isRuntimeGroup3ReflectionBinding,
    normalizeReflectionBinding,
    normalizeRenderPipelineDescriptor,
    normalizeComputePipelineDescriptor,
    hashDescriptorKey,
    buildFastPipelineKey,
  } = pipelineKeyCodec;

  const rtRaw = { group: 3, binding: 16, source: { rt_arena: true } };
  const roRaw = { group: 3, binding: 5, kind: 'read_only_storage', visibility: 'fragment', source: { ro_pack: true } };
  const spRaw = { group: 3, binding: 6, kind: 'storage', visibility: 'compute', source: { st_spill: true } };
  const roNorm = { group: 3, binding: 5, source: { kind: 'ro_pack', roPack: true } };
  const spNorm = { group: 3, binding: 6, source: { kind: 'st_spill', stSpill: true } };
  const regular = { group: 0, binding: 0, source: { user_sgpr: 8, table_byte_offset: 0 } };

  assert.equal(isRtArenaReflectionBinding(rtRaw), true);
  assert.equal(isRtArenaReflectionBinding(roRaw), false);
  assert.equal(isRtArenaReflectionBinding(spRaw), false);

  assert.equal(isRoPackReflectionBinding(roRaw), true);
  assert.equal(isRoPackReflectionBinding(roNorm), true);
  assert.equal(isRoPackReflectionBinding(spRaw), false);

  assert.equal(isStSpillReflectionBinding(spRaw), true);
  assert.equal(isStSpillReflectionBinding(spNorm), true);
  assert.equal(isStSpillReflectionBinding(roRaw), false);

  assert.equal(isRuntimeGroup3ReflectionBinding(rtRaw), true);
  assert.equal(isRuntimeGroup3ReflectionBinding(roRaw), true);
  assert.equal(isRuntimeGroup3ReflectionBinding(spRaw), true);
  assert.equal(isRuntimeGroup3ReflectionBinding(regular), false);

  // normalizeReflectionBinding maps raw sidecar ro_pack / st_spill entries to proper WebGPU buffer entries
  assert.deepEqual(normalizeReflectionBinding(roRaw, 0), {
    binding: 5,
    visibility: SHADER_STAGE_BITS.FRAGMENT,
    buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 0 },
  });
  assert.deepEqual(normalizeReflectionBinding(spRaw, 1), {
    binding: 6,
    visibility: SHADER_STAGE_BITS.COMPUTE,
    buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 },
  });

  // Pipeline key hashing distinguishes rectListExpanded: true vs false deterministically
  const vsMod = { wgpkHash: 0x1111n };
  const fsMod = { wgpkHash: 0x2222n };
  const descPlain = {
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  };
  const descRect = {
    layout: 'auto',
    rectListExpanded: true,
    vertex: { module: vsMod, entryPoint: 'vs_main', rect_list_expanded: true },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
    ro_pack: { group: 3, binding: 5, entries: [] },
    st_spill: { group: 3, binding: 6, entries: [] },
  };

  assert.notEqual(hashDescriptorKey(descPlain), hashDescriptorKey(descRect));
  assert.notEqual(buildFastPipelineKey(descPlain), buildFastPipelineKey(descRect));

  // normalizeRenderPipelineDescriptor strips helper metadata cleanly with out-scratch parity
  const scratchRender = { reasons: [] };
  const normFresh = normalizeRenderPipelineDescriptor(descRect);
  const normScratch = normalizeRenderPipelineDescriptor(descRect, null, scratchRender);
  assert.deepEqual(normScratch, normFresh);
  assert.equal('rectListExpanded' in normFresh.descriptor, false);
  assert.equal('ro_pack' in normFresh.descriptor, false);
  assert.equal('st_spill' in normFresh.descriptor, false);
  assert.equal('rect_list_expanded' in normFresh.descriptor.vertex, false);
  assert.equal(descRect.rectListExpanded, true, 'caller descriptor must not be mutated');

  // normalizeComputePipelineDescriptor strips ro_pack / st_spill helper metadata cleanly
  const csMod = { wgpkHash: 0x3333n };
  const compDesc = {
    layout: 'auto',
    roPack: { group: 3, binding: 5, entries: [] },
    st_spill: { group: 3, binding: 6, entries: [] },
    compute: { module: csMod, entryPoint: 'cs_main', ro_pack: true, stSpill: true },
  };
  const scratchCompute = {};
  const compFresh = normalizeComputePipelineDescriptor(compDesc);
  const compScratch = normalizeComputePipelineDescriptor(compDesc, scratchCompute);
  assert.deepEqual(compScratch, compFresh);
  assert.equal('roPack' in compFresh.descriptor, false);
  assert.equal('st_spill' in compFresh.descriptor, false);
  assert.equal('ro_pack' in compFresh.descriptor.compute, false);
  assert.equal('stSpill' in compFresh.descriptor.compute, false);
  assert.equal(compDesc.compute.ro_pack, true, 'caller compute descriptor must not be mutated');
});

test('Zero JSON.stringify / Object.keys / Object.entries steady state at 1,534 ro_pack + 104 st_spill stage scale', () => {
  const RO_PACK_COUNT = 1534;
  const ST_SPILL_COUNT = 104;
  const stages = {};
  const BASE = 0x5000000000000000n;

  for (let i = 0; i < RO_PACK_COUNT; i += 1) {
    const hex = `0x${(BASE + BigInt(i)).toString(16).padStart(16, '0')}`;
    const isVs = i % 3 === 0;
    stages[hex] = {
      stage: isVs ? 'vertex' : 'fragment',
      rect_list_expanded: isVs && i % 6 === 0,
      bindings: [
        { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
        { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
      ],
      ro_pack: {
        group: 3,
        binding: 5,
        entries: [
          { slot: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 32 } },
          { slot: 1, kind: 'read_only_storage', min_binding_size_bytes: 16, source: { user_sgpr: 8, table_byte_offset: 64 } },
        ],
      },
    };
  }
  for (let i = 0; i < ST_SPILL_COUNT; i += 1) {
    const hex = `0x${(BASE + BigInt(RO_PACK_COUNT + i)).toString(16).padStart(16, '0')}`;
    stages[hex] = {
      stage: 'compute',
      bindings: [
        { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 4, table_byte_offset: 0 } },
        { group: 3, binding: 5, kind: 'read_only_storage', source: { ro_pack: true } },
        { group: 3, binding: 6, kind: 'storage', source: { st_spill: true } },
      ],
      ro_pack: {
        group: 3,
        binding: 5,
        entries: [
          { slot: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 4, table_byte_offset: 32 } },
        ],
      },
      st_spill: {
        group: 3,
        binding: 6,
        entries: [
          { slot: 0, view_dimension: '2d', storage_format: 22, source: { user_sgpr: 4, table_byte_offset: 64 } },
        ],
      },
    };
  }

  const sidecarDoc = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages,
  };

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let stringifyCalls = 0;
  let keysCalls = 0;
  let entriesCalls = 0;
  JSON.stringify = (...a) => {
    stringifyCalls += 1;
    return origStringify(...a);
  };
  Object.keys = (...a) => {
    keysCalls += 1;
    return origKeys(...a);
  };
  Object.entries = (...a) => {
    entriesCalls += 1;
    return origEntries(...a);
  };

  let registry;
  try {
    registry = new ReflectionRegistry();
    registry.loadStageReflection(sidecarDoc);

    for (let i = 0; i < 64; i += 1) {
      const vsHash = BASE + BigInt(i * 3);
      const fsHash = vsHash + 1n;
      const csHash = BASE + BigInt(RO_PACK_COUNT + i);
      const gfxDesc = registry.buildBindGroupLayoutDescriptors([vsHash, fsHash]);
      const csDesc = registry.buildBindGroupLayoutDescriptors(csHash);
      assert.equal(gfxDesc.length, 4);
      assert.equal(gfxDesc[3].entries.length, 1);
      assert.equal(csDesc.length, 4);
      assert.equal(csDesc[3].entries.length, 2);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0, 'zero JSON.stringify calls at 1,638-stage ro_pack/st_spill scale');
  assert.equal(keysCalls, 0, 'zero Object.keys calls at 1,638-stage ro_pack/st_spill scale');
  assert.equal(entriesCalls, 0, 'zero Object.entries calls at 1,638-stage ro_pack/st_spill scale');

  const stats = registry.getStats();
  assert.equal(stats.stagesIndexed, RO_PACK_COUNT + ST_SPILL_COUNT);
  assert.equal(stats.roPackStages, RO_PACK_COUNT + ST_SPILL_COUNT);
  assert.equal(stats.stSpillStages, ST_SPILL_COUNT);
  assert.equal(stats.rectListExpandedStages, Math.ceil(RO_PACK_COUNT / 6));
});
