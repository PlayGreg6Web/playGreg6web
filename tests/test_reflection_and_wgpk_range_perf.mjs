import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import * as wgslPackLoader from '../web/workers/wgsl_pack_loader.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const workersDir = path.resolve(__dirname, '../web/workers');
const require = createRequire(import.meta.url);

const reflectionParser = require('../web/workers/reflection_parser.js');
const reflectionLayoutBuilder = require('../web/workers/reflection_layout_builder.js');
const reflectionLoader = require('../web/workers/reflection_loader.js');
const wgpkBinaryFormat = require('../web/workers/wgpk_binary_format.js');
const wgpkRangeFetcher = require('../web/workers/wgpk_range_fetcher.js');

function referenceFnv1a64(input) {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= BigInt(bytes[i]);
    h = (h * 0x00000100000001b3n) & 0xffffffffffffffffn;
  }
  return h;
}

function createWorkerVm({ withImportScripts = true } = {}) {
  const imported = [];
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float64Array,
    BigUint64Array,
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
    TextEncoder,
    TextDecoder,
    AbortController,
    URL,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(workersDir, rel);
        const src = fs.readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }
  return { ctx, imported };
}

// =============================================================================
// 1. 15,000+ Shader Sidecar Parsing, Interning, Zero-Alloc Lookups & Teardown
// =============================================================================

test('15,000-stage v3 .reflect.json sidecar parsing deduplicates frozen sources/entries/BGLs/params with zero JSON.stringify or Object.keys/entries', () => {
  const STAGE_COUNT = 15000;
  const BASE = 0x9000000000000000n;
  const stages = {};

  for (let i = 0; i < STAGE_COUNT; i += 1) {
    const h = BASE + BigInt(i);
    const hex = `0x${h.toString(16).padStart(16, '0')}`;
    const kindIdx = i % 5;
    if (kindIdx === 0) {
      stages[hex] = {
        stage: 'vertex',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 256, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 1, kind: 'read_only_storage', min_binding_size_bytes: 16, source: { user_sgpr: 8, table_byte_offset: 32 } },
        ],
        vertex_inputs: [
          { location: 0, vb_slot: 0, byte_offset: 0, fetch_format: 'float32x3' },
          { location: 1, vb_slot: 0, byte_offset: 12, fetch_format: 'float32x2' },
        ],
        vs_outputs: [
          { semantic_reg: 1, location: 0 },
          { semantic_reg: 2, location: 1 },
        ],
      };
    } else if (kindIdx === 1) {
      stages[hex] = {
        stage: 'fragment',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 256, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 2, kind: 'texture', view_dimension: '2d', sample_type: 'float', source: { resource_heap: true } },
          { group: 0, binding: 3, kind: 'sampler', source: { static_sampler: 0 } },
        ],
        ps_inputs: [
          { semantic_reg: 1, location: 0, mask: 15 },
          { semantic_reg: 2, location: 1, mask: 3 },
        ],
      };
    } else if (kindIdx === 2) {
      stages[hex] = {
        stage: 'compute',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 4, root_constants: true } },
          { group: 0, binding: 1, kind: 'storage', min_binding_size_bytes: 16, source: { user_sgpr: 6, root_descriptor: true } },
          { group: 1, binding: 0, kind: 'storage_texture', storage_format: 'rgba16float', view_dimension: '2d', source: { user_sgpr: 8, table_byte_offset: 64 } },
        ],
      };
    } else if (kindIdx === 3) {
      stages[hex] = {
        stage: 'fragment',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 128, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 4, kind: 'comparison_sampler', source: { inline_sampler: { sdwords: [146, 15728640, 139460608, 0] } } },
          { group: 0, binding: 5, kind: 'texture', view_dimension: '2d-array', sample_type: 'depth', source: { unresolved: 'indirect_table' } },
        ],
      };
    } else {
      stages[hex] = {
        stage: 'vertex',
        mesh_output: { max_vertices: 64, max_primitives: 126, vertex_words: 8 },
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 16, table_byte_offset: 0 } },
          { group: 3, binding: 16, kind: 'read_only_storage', source: { rt_arena: true } },
        ],
      };
    }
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

  let parsed;
  let registry;
  try {
    parsed = reflectionParser.parseStageReflectionSidecar(sidecarDoc);
    registry = new reflectionLoader.ReflectionRegistry();
    registry.loadStageReflection(sidecarDoc);

    // Hot-path lookups + cached layout descriptor builds across VS+FS and CS
    for (let i = 0; i < 300; i += 1) {
      const vsHash = BASE + BigInt((i % 100) * 5);
      const fsHash = vsHash + 1n;
      const csHash = vsHash + 2n;
      assert.ok(registry.getStageByHashFast(vsHash, 'vertex'));
      assert.ok(registry.getStageByHashFast(fsHash, 'fragment'));
      assert.ok(registry.getStageByHashFast(csHash, 'compute'));
      const gfxDesc = registry.buildBindGroupLayoutDescriptors([vsHash, fsHash]);
      const csDesc = registry.buildBindGroupLayoutDescriptors(csHash);
      assert.equal(gfxDesc.length, 1);
      assert.equal(csDesc.length, 2);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0, 'zero JSON.stringify calls on 15K sidecar parse & hot lookups');
  assert.equal(keysCalls, 0, 'zero Object.keys calls on 15K sidecar parse & hot lookups');
  assert.equal(entriesCalls, 0, 'zero Object.entries calls on 15K sidecar parse & hot lookups');

  assert.equal(parsed.stageCount, STAGE_COUNT);
  assert.equal(registry.getStats().stagesIndexed, STAGE_COUNT);
  assert.equal(registry.getStats().meshOutputStages, STAGE_COUNT / 5);
  assert.equal(registry.getStats().rtArenaStages, STAGE_COUNT / 5);
  assert.equal(registry.getStats().unresolvedBindings, STAGE_COUNT / 5);

  // Verify frozen interned object sharing (=== identity) across stages
  const st0 = parsed.getStageByHashFast(BASE, 'vertex');
  const st5 = parsed.getStageByHashFast(BASE + 5n, 'vertex');
  assert.strictEqual(st0.bindings[0].source, st5.bindings[0].source);
  assert.strictEqual(st0.bindings[0].layoutEntry, st5.bindings[0].layoutEntry);
  assert.strictEqual(st0.bindGroupLayouts[0], st5.bindGroupLayouts[0]);
  assert.strictEqual(st0.bindGroupLayoutIds, st5.bindGroupLayoutIds);
  assert.strictEqual(st0.vsOutputs[0], st5.vsOutputs[0]);
  assert.equal(Object.isFrozen(st0.bindings[0].source), true);
  assert.equal(Object.isFrozen(st0.bindings[0].layoutEntry), true);
  assert.equal(Object.isFrozen(st0.bindGroupLayouts[0]), true);

  // Verify clean teardown on both sidecar and ReflectionRegistry
  parsed.destroy();
  assert.equal(parsed.stages.size, 0);
  assert.equal(parsed.stagesByHash.size, 0);
  assert.equal(parsed.getStageByHashFast(BASE, 'vertex'), undefined);

  registry.reset();
  assert.equal(registry.getStats().stagesIndexed, 0);
  assert.equal(registry.getStats().layoutsBuilt, 0);
  assert.equal(registry.getStats().lookupHits, 0);

  registry.loadStageReflection(sidecarDoc);
  assert.equal(registry.getStats().stagesIndexed, STAGE_COUNT);
  registry.destroy();
  assert.equal(registry.getStats().stagesIndexed, 0);
  assert.equal(registry._fetch, null);
});

// =============================================================================
// 2. Layout Building: All Binding Kinds, Visibility Masks, Dynamic Offsets,
//    Overflow Bindings (>=32), Copy-on-Write Freezing & Conflict/Malformed Cases
// =============================================================================

test('buildBindGroupLayoutDescriptors covers all 5 resource kinds, visibility OR-ing, dynamic offsets, overflow bindings >=32, and copy-on-write freezing', () => {
  const { VERTEX, FRAGMENT, COMPUTE } = reflectionParser.SHADER_STAGE_BITS;

  const vsRefl = {
    stage: 'vertex',
    entryPoint: 'vs_all',
    bindings: [
      { group: 0, binding: 0, name: 'dyn_ubo', buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
      { group: 0, binding: 1, name: 'ro_buf', buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 16 } },
      { group: 0, binding: 2, name: 'tex_unfilt', texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false } },
      { group: 0, binding: 40, name: 'high_slot_b', sampler: { type: 'non-filtering' } },
      { group: 0, binding: 35, name: 'high_slot_a', externalTexture: {} },
    ],
  };

  const fsRefl = {
    stage: 'fragment',
    entryPoint: 'fs_all',
    bindings: [
      { group: 0, binding: 0, name: 'dyn_ubo_fs', buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 256 } },
      { group: 0, binding: 2, name: 'tex_filt', texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } },
      { group: 0, binding: 3, name: 'cmp_smp', sampler: { type: 'comparison' } },
      { group: 0, binding: 35, name: 'high_slot_a_fs', externalTexture: {} },
      { group: 2, binding: 0, name: 'rw_tex', storageTexture: { access: 'read-write', format: 'rgba8unorm', viewDimension: '2d-array' } },
    ],
  };

  const csRefl = {
    stage: 'compute',
    entryPoint: 'cs_all',
    bindings: [
      { group: 0, binding: 1, name: 'ro_buf_cs', buffer: { type: 'read-only-storage', hasDynamicOffset: false, minBindingSize: 128 } },
      { group: 1, binding: 0, name: 'rw_buf', buffer: { type: 'storage', hasDynamicOffset: true, minBindingSize: 32 } },
    ],
  };

  const merged = reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([vsRefl, fsRefl, csRefl]);
  assert.equal(merged.length, 3);

  // Group 0 sorted ascending including overflow slots 35 and 40
  assert.deepEqual(
    merged[0].entries.map((e) => e.binding),
    [0, 1, 2, 3, 35, 40]
  );
  // Dynamic offset preserved & minBindingSize promoted to max
  assert.equal(merged[0].entries[0].visibility, VERTEX | FRAGMENT);
  assert.equal(merged[0].entries[0].buffer.hasDynamicOffset, true);
  assert.equal(merged[0].entries[0].buffer.minBindingSize, 256);

  // Read-only storage merged across VS | CS
  assert.equal(merged[0].entries[1].visibility, VERTEX | COMPUTE);
  assert.equal(merged[0].entries[1].buffer.minBindingSize, 128);

  // unfilterable-float + float promotes to float
  assert.equal(merged[0].entries[2].visibility, VERTEX | FRAGMENT);
  assert.equal(merged[0].entries[2].texture.sampleType, 'float');

  // Comparison sampler
  assert.equal(merged[0].entries[3].visibility, FRAGMENT);
  assert.equal(merged[0].entries[3].sampler.type, 'comparison');

  // Overflow bindings >= 32 merged & sorted ascending
  assert.equal(merged[0].entries[4].binding, 35);
  assert.equal(merged[0].entries[4].visibility, VERTEX | FRAGMENT);
  assert.deepEqual(merged[0].entries[4].externalTexture, {});
  assert.equal(merged[0].entries[5].binding, 40);
  assert.equal(merged[0].entries[5].sampler.type, 'non-filtering');

  // Group 1 & Group 2
  assert.equal(merged[1].entries[0].buffer.type, 'storage');
  assert.equal(merged[1].entries[0].buffer.hasDynamicOffset, true);
  assert.equal(merged[2].entries[0].storageTexture.access, 'read-write');
  assert.equal(merged[2].entries[0].storageTexture.viewDimension, '2d-array');

  // Copy-on-write frozen path shares trusted entries for unmerged slots and clones on merge
  const sidecar = reflectionParser.parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000002001': {
        stage: 'vertex',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 1, kind: 'texture', view_dimension: '2d', sample_type: 'float', source: { user_sgpr: 8, table_byte_offset: 32 } },
        ],
      },
      '0x0000000000002002': {
        stage: 'fragment',
        bindings: [
          { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 128, source: { user_sgpr: 8, table_byte_offset: 0 } },
          { group: 0, binding: 2, kind: 'sampler', source: { static_sampler: 0 } },
        ],
      },
    },
  });
  const sVs = sidecar.getStageByHashFast(0x2001n, 'vertex');
  const sFs = sidecar.getStageByHashFast(0x2002n, 'fragment');

  const frozenMerged = reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([sVs, sFs], { freeze: true });
  assert.equal(Object.isFrozen(frozenMerged), true);
  assert.equal(Object.isFrozen(frozenMerged[0]), true);
  // Binding 0 was merged (minBindingSize 64 -> 128, visibility VS|FS) without mutating sVs!
  assert.equal(frozenMerged[0].entries[0].buffer.minBindingSize, 128);
  assert.equal(frozenMerged[0].entries[0].visibility, VERTEX | FRAGMENT);
  assert.equal(sVs.bindings[0].layoutEntry.buffer.minBindingSize, 64);
  assert.equal(sVs.bindings[0].layoutEntry.visibility, VERTEX);
  // Unmerged trusted entries (binding 1 and 2) are shared directly without cloning!
  assert.strictEqual(frozenMerged[0].entries[1], sVs.bindings[1].layoutEntry);
  assert.strictEqual(frozenMerged[0].entries[2], sFs.bindings[1].layoutEntry);
});

test('buildBindGroupLayoutDescriptors lazy conflict scanning reports exact first/second sides and rejects edge/malformed entries', () => {
  const { VERTEX, FRAGMENT } = reflectionParser.SHADER_STAGE_BITS;

  // Dynamic offset mismatch across stages
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([
        {
          stage: 'vertex',
          entryPoint: 'vs_dyn',
          bindings: [{ group: 0, binding: 0, name: 'ubo_a', buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } }],
        },
        {
          stage: 'fragment',
          entryPoint: 'fs_static',
          bindings: [{ group: 0, binding: 0, name: 'ubo_b', buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 64 } }],
        },
      ]),
    (err) =>
      err instanceof reflectionLayoutBuilder.BindingConflictError &&
      err.group === 0 &&
      err.binding === 0 &&
      err.first.entryPoint === 'vs_dyn' &&
      err.first.name === 'ubo_a' &&
      err.second.entryPoint === 'fs_static' &&
      err.second.name === 'ubo_b' &&
      /hasDynamicOffset/.test(err.reason)
  );

  // Overflow binding (>= 32) conflict
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors([
        {
          stage: 'vertex',
          entryPoint: 'vs_ov',
          bindings: [{ group: 0, binding: 64, name: 'slot64_tex', texture: { sampleType: 'sint', viewDimension: '2d', multisampled: false } }],
        },
        {
          stage: 'fragment',
          entryPoint: 'fs_ov',
          bindings: [{ group: 0, binding: 64, name: 'slot64_u', texture: { sampleType: 'uint', viewDimension: '2d', multisampled: false } }],
        },
      ]),
    (err) =>
      err instanceof reflectionLayoutBuilder.BindingConflictError &&
      err.binding === 64 &&
      err.first.name === 'slot64_tex' &&
      err.second.name === 'slot64_u'
  );

  // Intra-stage duplicate conflicting binding
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors({
        stage: 'fragment',
        entryPoint: 'fs_dup',
        bindings: [
          { group: 0, binding: 5, name: 'first_dup', sampler: { type: 'filtering' } },
          { group: 0, binding: 5, name: 'second_dup', sampler: { type: 'comparison' } },
        ],
      }),
    (err) =>
      err instanceof reflectionLayoutBuilder.BindingConflictError &&
      err.first.name === 'first_dup' &&
      err.second.name === 'second_dup'
  );

  // Malformed entries: multi-member, invalid visibility, multisampled non-2d, bad group index
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors({
        stage: 'vertex',
        bindings: [{ group: 0, binding: 0, buffer: { type: 'uniform' }, sampler: { type: 'filtering' } }],
      }),
    reflectionParser.ManifestValidationError
  );
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors({
        bindings: [{ group: 0, binding: 0, visibility: 0, buffer: { type: 'uniform' } }],
      }),
    reflectionParser.ManifestValidationError
  );
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors({
        stage: 'fragment',
        bindings: [{ group: 0, binding: 0, texture: { sampleType: 'float', viewDimension: '3d', multisampled: true } }],
      }),
    reflectionParser.ManifestValidationError
  );
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors({
        stage: 'vertex',
        bindGroupLayouts: [
          { group: 4, entries: [{ binding: 0, visibility: VERTEX, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0 } }] },
        ],
      }),
    (err) => err instanceof reflectionParser.ReflectionError && err.code === 'GROUP_INDEX_OUT_OF_RANGE'
  );
  assert.throws(
    () =>
      reflectionLayoutBuilder.buildBindGroupLayoutDescriptors(
        {
          stage: 'fragment',
          layoutComplete: false,
          bindGroupLayouts: [{ group: 0, entries: [{ binding: 0, visibility: FRAGMENT, sampler: { type: 'filtering' } }] }],
        },
        { requireLayoutComplete: true }
      ),
    (err) => err instanceof reflectionParser.ReflectionError && err.code === 'INCOMPLETE_LAYOUT'
  );
});

test('diagnoseStageBindings & synthesizeMissingStaticSamplers handle canonical & non-canonical inputs with lazy key/lookup construction', () => {
  const stage = {
    stage: 'fragment',
    bindings: [
      { group: 0, binding: 0, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 8, table_byte_offset: 0 } },
      { group: 0, binding: 1, kind: 'texture', source: { user_sgpr: 8, table_byte_offset: 32 } },
      { group: 0, binding: 2, kind: 'sampler', source: { static_sampler: 0 } },
    ],
  };
  const rootSig = {
    parameters: [
      {
        type: 'TABLE',
        ranges: [
          { type: 'CBV', count: 1, base_register: 0 },
          { type: 'SRV', count: 1, base_register: 0 },
        ],
      },
    ],
    static_samplers: [{ type: 'filtering' }],
  };
  const okDiag = reflectionLoader.diagnoseStageBindings(stage, rootSig);
  assert.equal(okDiag.ok, true);
  assert.equal(okDiag.resolvedBindings.length, 3);

  // Missing static sampler synthesis & diagnostic
  const missingRs = { parameters: rootSig.parameters, static_samplers: [] };
  const synth = reflectionLoader.synthesizeMissingStaticSamplers(stage, missingRs);
  assert.equal(synth.needed, true);
  assert.equal(synth.filteringCount, 1);
  const badDiag = reflectionLoader.diagnoseStageBindings(stage, missingRs);
  assert.equal(badDiag.ok, false);
  assert.equal(badDiag.diagnostics[0].code, reflectionLoader.DIAGNOSTIC_CODES.STATIC_SAMPLER_MISSING);
  assert.match(badDiag.diagnostics[0].message, /@group\(0\) @binding\(2\) <- static sampler 0/);
});

// =============================================================================
// 3. WGPK v1/v2 (5.2 GB Scale) Binary TOC Codec, Compact Typed-Array TOC,
//    Zero-Slice Corruption Detector & Dual-U32 FNV-1a64
// =============================================================================

test('wgpk_binary_format: dual-u32 fnv1a64, zero-regex normalizeHash, and zero-slice looksLikeMidShaderCorruption parity', () => {
  const samples = [
    '',
    'vs_main',
    '@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
    'unicode-\u00e9-\u2603-\ud83d\ude80',
    new Uint8Array([0, 1, 127, 128, 255, 0xca, 0xfe, 0xba, 0xbe]),
  ];
  for (const s of samples) {
    assert.equal(wgpkBinaryFormat.fnv1a64(s), referenceFnv1a64(s));
  }

  // Canonical & non-canonical hash normalization / formatting
  assert.equal(wgpkBinaryFormat.normalizeHash('0x0123456789abcdef'), 0x0123456789abcdefn);
  assert.equal(wgpkBinaryFormat.normalizeHash('0123456789ABCDEF'), 0x0123456789abcdefn);
  assert.equal(wgpkBinaryFormat.normalizeHash('  0xAB  '), 0xabn);
  assert.equal(wgpkBinaryFormat.formatHashHex('0x0123456789abcdef'), '0x0123456789abcdef');
  assert.equal(wgpkBinaryFormat.formatHashPartsHex(0x01234567, 0x89abcdef), '0x0123456789abcdef');
  assert.throws(() => wgpkBinaryFormat.normalizeHash('0xzzzz'), RangeError);

  // Zero-slice mid-shader corruption checks (all 13 forbidden keywords, delimiters, NUL, nested comments)
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption(''), false);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('@vertex fn main() {}'), false);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('/* outer /* inner */ */ const letter = 1u;'), false);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('fn default_val() {}'), false);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('alias return_t = f32;'), false);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('const x = 1u;\0'), true);
  assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption('  // line comment\n  } fn broken() {}'), true);
  for (const kw of ['let', 'return', 'if', 'else', 'for', 'while', 'loop', 'switch', 'case', 'default', 'break', 'continue', 'discard']) {
    assert.equal(wgpkBinaryFormat.looksLikeMidShaderCorruption(`/* c */ ${kw} x;`), true, `expected ${kw} flagged`);
  }
});

test('wgpk_binary_format: 15,000-entry 5.2 GB WGPK v2 TOC parses via direct LE byte reads & compact typed-array binary search', () => {
  const ENTRY_COUNT = 15000;
  const FIVE_POINT_TWO_GB = Math.floor(5.2 * 1024 * 1024 * 1024);
  const BASE_OFFSET = FIVE_POINT_TWO_GB - ENTRY_COUNT * 4096;
  const entries = new Array(ENTRY_COUNT);
  for (let i = 0; i < ENTRY_COUNT; i += 1) {
    // Strictly ascending 64-bit hashes to exercise sorted binary search in parseWgpkTocCompact
    const hash = (0x10000001n << 32n) | BigInt(i * 17 + 3);
    entries[i] = {
      hash,
      stage: (i % 3) + 1,
      offset: BASE_OFFSET + i * 4096,
      length: 1024 + (i % 512),
    };
  }

  const tocBuf = wgpkBinaryFormat.buildWgpkTocBuffer(entries, { version: 2, flags: 3 });
  const header = wgpkBinaryFormat.parseWgpkHeader(tocBuf);
  assert.equal(header.version, 2);
  assert.equal(header.entryBytes, 24);
  assert.equal(header.entryCount, ENTRY_COUNT);
  assert.equal(header.flags, 3);

  const table = wgpkBinaryFormat.parseWgpkEntryTable(tocBuf, header, FIVE_POINT_TWO_GB + 4096);
  assert.equal(table.rawEntries.length, ENTRY_COUNT);
  assert.equal(table.rawEntries[ENTRY_COUNT - 1].offset, BASE_OFFSET + (ENTRY_COUNT - 1) * 4096);
  assert.equal(table.stageCounts.vertex, 5000);
  assert.equal(table.stageCounts.fragment, 5000);
  assert.equal(table.stageCounts.compute, 5000);

  // Compact flat typed-array TOC with O(log N) binary search
  const compact = wgpkBinaryFormat.parseWgpkTocCompact(tocBuf, { totalSize: FIVE_POINT_TWO_GB + 4096 });
  assert.equal(compact.sortedByHash, true);
  assert.equal(compact.entryCount, ENTRY_COUNT);
  assert.equal(compact.hashHi.length, ENTRY_COUNT);
  assert.equal(compact.offsets instanceof Float64Array, true);

  for (const probeIdx of [0, 1, 7500, ENTRY_COUNT - 2, ENTRY_COUNT - 1]) {
    const expected = table.rawEntries[probeIdx];
    const found = compact.lookupByHash(expected.hash);
    assert.deepEqual(found, expected);
  }
  assert.equal(compact.lookupByHash(0xdeadbeefcafebaben), null);

  // Unsorted hash TOC falls back cleanly to Map lookup
  const unsortedBuf = wgpkBinaryFormat.buildWgpkTocBuffer([entries[2], entries[0], entries[1]], { version: 2 });
  const unsortedCompact = wgpkBinaryFormat.parseWgpkTocCompact(unsortedBuf, { totalSize: FIVE_POINT_TWO_GB + 4096 });
  assert.equal(unsortedCompact.sortedByHash, false);
  assert.equal(unsortedCompact.lookupByHash(entries[0].hash).offset, entries[0].offset);
  assert.equal(unsortedCompact.lookupByHash(entries[2].hash).offset, entries[2].offset);

  // Zero-closure buffer payload + lazy re-decode & releaseAll parity
  const v1PackBuf = wgpkBinaryFormat.buildWgslPackBuffer([
    { hash: 0x101n, stage: 'vertex', wgsl: '@vertex fn v() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x102n, stage: 'fragment', wgsl: '@fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
  ]);
  const parsedBuf = wgpkBinaryFormat.parseWgpkBufferPayload(v1PackBuf, { lazyDecode: true });
  assert.equal(parsedBuf.getDecodedCount(), 0);
  assert.deepEqual(Object.keys(parsedBuf.entryList[0]), ['hash', 'hashHex', 'stage', 'stageCode', 'offset', 'length', 'wgsl']);
  assert.match(parsedBuf.entryList[0].wgsl, /@vertex/);
  assert.equal(parsedBuf.getDecodedCount(), 1);
  assert.equal(parsedBuf.bufferTextState.isCached(0x101n), true);
  assert.equal(parsedBuf.bufferTextState.isCached(0x102n), false);
  const rel = parsedBuf.bufferTextState.releaseAll();
  assert.equal(rel.releasedCount, 1);
  assert.equal(parsedBuf.bufferTextState.isCached(0x101n), false);
  // Lazy re-decode bumps lazyRedecodes
  assert.match(parsedBuf.entryList[0].wgsl, /@vertex/);
  assert.equal(parsedBuf.bufferTextState.lazyRedecodes, 1);
});

// =============================================================================
// 4. WGPK Range Fetcher: Zero-Regex Header Parsing, Coalescing, In-Flight
//    Dedup, Bounded LRU Eviction, and Clean Abort/Reset/Destroy Teardown
// =============================================================================

test('wgpk_range_fetcher: zero-regex Content-Range/int parsing, zero-Object.keys mergeRequestInit, and sorted-fast-path coalescing', () => {
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let keysCalls = 0;
  let entriesCalls = 0;
  Object.keys = (...a) => {
    keysCalls += 1;
    return origKeys(...a);
  };
  Object.entries = (...a) => {
    entriesCalls += 1;
    return origEntries(...a);
  };

  try {
    assert.deepEqual(wgpkRangeFetcher.parseContentRange('  bytes 0-65535/5583457484  '), {
      start: 0,
      end: 65535,
      total: 5583457484,
    });
    assert.deepEqual(wgpkRangeFetcher.parseContentRange('BYTES 100-199/*'), {
      start: 100,
      end: 199,
      total: null,
    });
    assert.equal(wgpkRangeFetcher.parseContentRange('bytes 200-100/500'), null);
    assert.equal(wgpkRangeFetcher.parseContentRange('bytes 0-100/50'), null);
    assert.equal(wgpkRangeFetcher.parseContentRangeTotal('bytes */5583457484'), 5583457484);
    assert.equal(wgpkRangeFetcher.parseNonNegativeInt('  4096 '), 4096);
    assert.equal(wgpkRangeFetcher.parseNonNegativeInt('-5'), null);
    assert.equal(wgpkRangeFetcher.parseNonNegativeInt('12x'), null);

    const hdrVal = wgpkRangeFetcher.getResponseHeader(
      { headers: { 'Content-Range': 'bytes 0-10/100', ETag: '"abc"' } },
      'content-range'
    );
    assert.equal(hdrVal, 'bytes 0-10/100');

    const init1 = wgpkRangeFetcher.mergeRequestInit(undefined, {
      cache: 'no-store',
      headers: { Range: 'bytes=0-1023' },
    });
    assert.equal(init1.cache, 'no-store');
    assert.equal(init1.headers.Range, 'bytes=0-1023');

    const init2 = wgpkRangeFetcher.mergeRequestInit(
      { headers: { range: 'bytes=0-1', 'X-Custom': '1' } },
      { headers: { Range: 'bytes=10-20' } }
    );
    assert.equal(init2.headers.Range, 'bytes=10-20');
    assert.equal(init2.headers.range, undefined);
    assert.equal(init2.headers['X-Custom'], '1');

    // Already-sorted coalescing fast path
    const spans = wgpkRangeFetcher.coalesceEntryRanges(
      [
        { offset: 1000, length: 200 },
        { offset: 1250, length: 0 }, // skipped
        { offset: 1500, length: 300 },
        { offset: 100000, length: 100 },
      ],
      { maxCoalesceGapBytes: 1024, maxCoalesceSpanBytes: 4096 }
    );
    assert.equal(spans.length, 2);
    assert.equal(spans[0].start, 1000);
    assert.equal(spans[0].end, 1800);
    assert.equal(spans[0].gapBytes, 300);
    assert.equal(spans[1].start, 100000);
  } finally {
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(keysCalls, 0, 'zero Object.keys calls on hot Range helpers');
  assert.equal(entriesCalls, 0, 'zero Object.entries calls on hot Range helpers');
});

test('wgpk_range_fetcher: clean abort/teardown on WgpkRangeSemaphore, WgpkHotLruCache, and in-flight ranged pack reset', async () => {
  // 1. WgpkRangeSemaphore.reset() / destroy() rejects queued waiters cleanly and resets counters
  const sem = new wgpkRangeFetcher.WgpkRangeSemaphore(1);
  assert.equal(sem.acquire(), null);
  const w1 = sem.acquire();
  const w2 = sem.acquire(true);
  assert.equal(sem.active, 1);
  assert.equal(sem.waiting, 2);

  const cancelled = sem.reset(new Error('device lost'));
  assert.equal(cancelled, 2);
  assert.equal(sem.active, 0);
  assert.equal(sem.waiting, 0);
  assert.equal(sem.peak, 0);
  await assert.rejects(w1, /device lost/);
  await assert.rejects(w2, /device lost/);

  // 2. WgpkHotLruCache.reset() / destroy() clears both evictable and pinned caches + pin set + eviction counter
  const lru = new wgpkRangeFetcher.WgpkHotLruCache({ maxCacheBytes: 16, maxCacheEntries: 2 });
  lru.pinHashes([1n]);
  lru.put(1n, 'aaaaaaaa', 8);
  lru.put(2n, 'bbbbbbbb', 8);
  lru.put(3n, 'cccccccc', 8); // evicts 2n
  assert.equal(lru.evictions, 1);
  assert.equal(lru.entryCount, 2);
  assert.equal(lru.isPinned(1n), true);

  lru.destroy();
  assert.equal(lru.entryCount, 0);
  assert.equal(lru.cachedBytes, 0);
  assert.equal(lru.pinnedBytes, 0);
  assert.equal(lru.evictions, 0);
  assert.equal(lru.isPinned(1n), false);

  // 3. abortAndResetPackRangeState guards in-flight fetches so late network responses NEVER repopulate cache
  const s1 = '@vertex fn v_abort() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const s2 = '@fragment fn f_abort() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const h1 = wgpkBinaryFormat.fnv1a64('v_abort');
  const h2 = wgpkBinaryFormat.fnv1a64('f_abort');
  const packBytes = new Uint8Array(
    wgpkBinaryFormat.buildWgslPackBuffer(
      [
        { hash: h1, stage: 'vertex', wgsl: s1 },
        { hash: h2, stage: 'fragment', wgsl: s2 },
      ],
      { version: 2 }
    )
  );

  let releasePendingFetch;
  let fetchCount = 0;
  const mockFetch = async (_url, init = {}) => {
    fetchCount += 1;
    const range = init.headers && (init.headers.Range || init.headers.range);
    const m = /^bytes=(\d+)-(\d+)$/.exec(range || '');
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), packBytes.byteLength - 1);
    const slice = packBytes.slice(start, end + 1);
    if (fetchCount === 2) {
      // Hold payload fetch open until after reset()
      await new Promise((r) => {
        releasePendingFetch = r;
      });
    }
    return {
      ok: true,
      status: 206,
      headers: {
        'content-range': `bytes ${start}-${end}/${packBytes.byteLength}`,
        etag: '"abort-v2"',
      },
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  };

  const pack = await wgslPackLoader.loadIndexFromUrl('/abort_v2.wgsl.pack', mockFetch, {
    maxConcurrentRangeFetches: 1,
  });

  // Launch 2 deduplicated callers for h1 + 1 queued caller for h2
  const p1a = pack.getWgslAsync(h1);
  const p1b = pack.getWgslAsync(h1);
  const p2 = pack.getWgslAsync(h2);
  await Promise.resolve();

  // Trigger clean teardown while fetch #2 is in-flight and p2 is queued in semaphore
  const tornDown = wgpkRangeFetcher.abortAndResetPackRangeState(pack, new Error('device-lost teardown'));
  assert.equal(tornDown.cancelledWaiters, 1);
  assert.equal(tornDown.clearedInFlight, 2);

  // Release the stale in-flight HTTP response
  releasePendingFetch();

  await assert.rejects(p1a, /device-lost teardown/);
  await assert.rejects(p1b, /device-lost teardown/);
  await assert.rejects(p2, /device-lost teardown/);

  // Verify stale response did NOT repopulate _wgslCache or leak _inFlightFetches
  assert.equal(pack._wgslCache.size, 0);
  assert.equal(pack._inFlightFetches.size, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
});

// =============================================================================
// 5. Classic Web Worker VM (Double importScripts Idempotency) + Node CJS Dual Compat
// =============================================================================

test('All 5 modules preserve classic Web Worker VM double-importScripts === identity, zero global lexical leaks, and Node CJS parity', () => {
  // Node CJS globals match require() exports
  assert.strictEqual(globalThis.PlayGta6ReflectionParser, reflectionParser);
  assert.strictEqual(globalThis.PlayGta6ReflectionLayoutBuilder, reflectionLayoutBuilder);
  assert.strictEqual(globalThis.PlayGta6ReflectionLoader, reflectionLoader);
  assert.strictEqual(globalThis.PlayGta6WgpkBinaryFormat, wgpkBinaryFormat);
  assert.strictEqual(globalThis.PlayGta6WgpkRangeFetcher, wgpkRangeFetcher);

  // Classic Web Worker VM: load all 5 via importScripts twice and check strict === identity
  const { ctx } = createWorkerVm({ withImportScripts: true });
  const scripts = [
    './reflection_parser.js',
    './reflection_layout_builder.js',
    './reflection_loader.js',
    './wgpk_binary_format.js',
    './wgpk_range_fetcher.js',
  ];

  ctx.importScripts(...scripts);
  const firstRefs = {
    parser: ctx.PlayGta6ReflectionParser,
    builder: ctx.PlayGta6ReflectionLayoutBuilder,
    loader: ctx.PlayGta6ReflectionLoader,
    bin: ctx.PlayGta6WgpkBinaryFormat,
    range: ctx.PlayGta6WgpkRangeFetcher,
  };
  assert.ok(firstRefs.parser && firstRefs.builder && firstRefs.loader && firstRefs.bin && firstRefs.range);

  // Second importScripts of all 5 must not throw and must keep strict === identity
  assert.doesNotThrow(() => ctx.importScripts(...scripts));
  assert.strictEqual(ctx.PlayGta6ReflectionParser, firstRefs.parser);
  assert.strictEqual(ctx.PlayGta6ReflectionLayoutBuilder, firstRefs.builder);
  assert.strictEqual(ctx.PlayGta6ReflectionLoader, firstRefs.loader);
  assert.strictEqual(ctx.PlayGta6WgpkBinaryFormat, firstRefs.bin);
  assert.strictEqual(ctx.PlayGta6WgpkRangeFetcher, firstRefs.range);

  // Zero top-level lexical binding leaks
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const HEX_CHAR_VALUES = null;
      const HEX_BYTES = null;
      const SOURCE_KEY_BITS = null;
      const EMPTY_GROUP_DESCRIPTOR = null;
      const ROOT_PARAM_TYPE_LOOKUP = null;
      const MID_SHADER_BAD_FIRST_CHARS = null;
      const WgpkRangeSemaphore = null;
      const WgpkHotLruCache = null;
      `,
      ctx
    );
  });

  // Smoke-verify end-to-end APIs inside classic Worker VM
  const sidecar = ctx.PlayGta6ReflectionParser.parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000000001': {
        stage: 'compute',
        bindings: [
          { group: 0, binding: 0, kind: 'storage', min_binding_size_bytes: 16, source: { user_sgpr: 4, table_byte_offset: 0 } },
        ],
      },
    },
  });
  const reg = new ctx.PlayGta6ReflectionLoader.ReflectionRegistry();
  reg.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000000001': {
        stage: 'compute',
        bindings: [
          { group: 0, binding: 0, kind: 'storage', min_binding_size_bytes: 16, source: { user_sgpr: 4, table_byte_offset: 0 } },
        ],
      },
    },
  });
  const desc = reg.buildBindGroupLayoutDescriptors(1n);
  assert.equal(desc.length, 1);
  assert.equal(desc[0].entries[0].buffer.type, 'storage');
  sidecar.destroy();
  reg.destroy();

  const toc = ctx.PlayGta6WgpkBinaryFormat.buildWgpkTocBuffer([
    { hash: 0x10n, stage: 'compute', offset: 5 * 1024 * 1024 * 1024, length: 64 },
  ]);
  const compact = ctx.PlayGta6WgpkBinaryFormat.parseWgpkTocCompact(toc);
  assert.equal(compact.lookupByHash(0x10n).offset, 5 * 1024 * 1024 * 1024);
});
