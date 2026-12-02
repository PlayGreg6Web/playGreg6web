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
const workersDir = path.join(repoRoot, 'web', 'workers');
const require = createRequire(import.meta.url);

const reflectionParser = require('../web/workers/reflection_parser.js');
const reflectionLoader = require('../web/workers/reflection_loader.js');

const {
  DIAGNOSTIC_CODES,
  ManifestValidationError,
  isValidCbvIndexStride,
  formatBindingSourceKey,
  scaleHeapIndex,
  evaluateCbvDword,
  evaluateCbvHeapByteOffset,
  parseBindingSource,
  parseRoPackLayout,
  parseStSpillLayout,
  parseStageReflectionSidecar,
  diagnoseStageBindings,
  ReflectionRegistry,
} = reflectionLoader;

test('parseBindingSource parses 2-level cbv_index_offset across cbv_indexed and lane_indexed sources and all CbvRefSource modes', () => {
  // Exact ABI example from PR #2834 / #2419 / #663
  const cbvRes = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 9, table_byte_offset: 0 },
      byte_offset: 304,
      shift: 5,
      bit_offset: 0,
      mask: 4294967295,
      stride: 32,
      cbv_index_offset: {
        cbv: { user_sgpr: 9, table_byte_offset: 96 },
        byte_offset: 120,
        bit_offset: 0,
        mask: 4294967295,
        stride: 304,
        index_offset: { user_sgpr: 14, stride: 1 },
      },
    },
  });
  assert.equal(cbvRes.kind, 'cbv_indexed_resource_heap');
  assert.deepEqual(cbvRes.cbv, { kind: 'table', userSgpr: 9, tableByteOffset: 0 });
  assert.equal(cbvRes.byteOffset, 304);
  assert.equal(cbvRes.bitOffset, 0);
  assert.equal(cbvRes.mask, 0xffffffff);
  assert.equal(cbvRes.shift, 5);
  assert.equal(cbvRes.stride, 32);
  assert.equal('indexOffset' in cbvRes, false);
  assert.equal('index_offset' in cbvRes, false);
  assert.deepEqual(cbvRes.cbvIndexOffset, {
    cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 96 },
    byteOffset: 120,
    bitOffset: 0,
    mask: 0xffffffff,
    stride: 304,
    indexOffset: { userSgpr: 14, user_sgpr: 14, stride: 1 },
    index_offset: { userSgpr: 14, user_sgpr: 14, stride: 1 },
  });
  assert.strictEqual(cbvRes.cbv_index_offset, cbvRes.cbvIndexOffset);
  assert.strictEqual(cbvRes.cbvIndexOffset.index_offset, cbvRes.cbvIndexOffset.indexOffset);

  // cbv_indexed_sampler_heap with outer root_descriptor and stride: 1 (s_and_b32(..., -4))
  const cbvSmp = parseBindingSource({
    cbv_indexed_sampler_heap: {
      cbv: { user_sgpr: 10, root_descriptor: true },
      byte_offset: 16,
      shift: 4,
      bit_offset: 16,
      mask: 0xffff,
      cbv_index_offset: {
        cbv: { user_sgpr: 12, root_descriptor: true },
        byte_offset: 8,
        bit_offset: 4,
        mask: 0xfff,
        stride: 1,
      },
    },
  });
  assert.equal(cbvSmp.kind, 'cbv_indexed_sampler_heap');
  assert.deepEqual(cbvSmp.cbvIndexOffset, {
    cbv: { kind: 'root_descriptor', userSgpr: 12 },
    byteOffset: 8,
    bitOffset: 4,
    mask: 0xfff,
    stride: 1,
  });
  assert.equal('indexOffset' in cbvSmp.cbvIndexOffset, false);

  // lane_indexed_resource_heap.window_base with outer root_constants + default bit_offset/mask
  const laneRes = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 16,
      shift: 5,
      stride: 32,
      window_base: {
        cbv: { user_sgpr: 8, table_byte_offset: 32 },
        byte_offset: 64,
        cbv_index_offset: {
          cbv: { user_sgpr: 14, root_constants: true },
          byte_offset: 4,
          stride: 24,
        },
      },
    },
  });
  assert.equal(laneRes.kind, 'lane_indexed_resource_heap');
  assert.equal(laneRes.hasWindowBase, true);
  assert.deepEqual(laneRes.windowBase.cbvIndexOffset, {
    cbv: { kind: 'root_constants', userSgpr: 14 },
    byteOffset: 4,
    bitOffset: 0,
    mask: 0xffffffff,
    stride: 24,
  });
  assert.strictEqual(laneRes.windowBase.cbv_index_offset, laneRes.windowBase.cbvIndexOffset);

  // lane_indexed_sampler_heap.window_base with outer table + outer index_offset
  const laneSmp = parseBindingSource({
    lane_indexed_sampler_heap: {
      max_count: 8,
      shift: 4,
      window_base: {
        cbv: { user_sgpr: 10, root_descriptor: true },
        byte_offset: 0,
        cbv_index_offset: {
          cbv: { user_sgpr: 8, table_byte_offset: 64 },
          byte_offset: 12,
          stride: 16,
          index_offset: { user_sgpr: 15, stride: 4 },
        },
      },
    },
  });
  assert.equal(laneSmp.kind, 'lane_indexed_sampler_heap');
  assert.deepEqual(laneSmp.windowBase.cbvIndexOffset.indexOffset, {
    userSgpr: 15,
    user_sgpr: 15,
    stride: 4,
  });
});

test('sidecar interning, deep freeze, ReflectionRegistry, and ro_pack / st_spill parity for cbv_index_offset', () => {
  const sidecarDoc = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000e101': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              lane_indexed_sampler_heap: {
                max_count: 4,
                shift: 4,
                window_base: {
                  cbv: { user_sgpr: 9, table_byte_offset: 0 },
                  byte_offset: 16,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 9, table_byte_offset: 96 },
                    byte_offset: 12,
                    stride: 1,
                  },
                },
              },
            },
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
        ],
        ro_pack: {
          group: 3,
          binding: 5,
          entries: [
            {
              slot: 0,
              kind: 'uniform',
              min_binding_size_bytes: 64,
              source: {
                cbv_indexed_resource_heap: {
                  cbv: { user_sgpr: 9, table_byte_offset: 0 },
                  byte_offset: 304,
                  shift: 5,
                  stride: 32,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 9, table_byte_offset: 96 },
                    byte_offset: 120,
                    stride: 304,
                    index_offset: { user_sgpr: 14, stride: 1 },
                  },
                },
              },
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
              storage_format: 10,
              source: {
                cbv_indexed_resource_heap: {
                  cbv: { user_sgpr: 9, table_byte_offset: 0 },
                  byte_offset: 64,
                  shift: 5,
                  stride: 32,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 10, root_descriptor: true },
                    byte_offset: 8,
                    stride: 24,
                  },
                },
              },
            },
          ],
        },
      },
      '0x000000000000e102': {
        stage: 'pixel',
        bindings: [
          // Identical to e101 binding 0 -> must intern to exact same object reference
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          // Different outer stride -> must NOT collide
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 24,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          // Different outer index_offset.stride -> must NOT collide
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 4 },
                },
              },
            },
          },
          // Different outer bit_offset / mask -> must NOT collide
          {
            group: 0,
            binding: 3,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  bit_offset: 8,
                  mask: 0xff,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          // Same inner without cbv_index_offset -> must NOT collide
          {
            group: 0,
            binding: 4,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
              },
            },
          },
          // Same lane_indexed as e101 binding 1 with different outer byte_offset -> must NOT collide
          {
            group: 0,
            binding: 5,
            kind: 'sampler',
            source: {
              lane_indexed_sampler_heap: {
                max_count: 4,
                shift: 4,
                window_base: {
                  cbv: { user_sgpr: 9, table_byte_offset: 0 },
                  byte_offset: 16,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 9, table_byte_offset: 96 },
                    byte_offset: 16,
                    stride: 1,
                  },
                },
              },
            },
          },
        ],
      },
    },
  };

  const parsed = parseStageReflectionSidecar(JSON.stringify(sidecarDoc));
  const s1 = parsed.getStage(0xe101n);
  const s2 = parsed.getStage(0xe102n);
  assert.ok(s1 && s2);

  // Exact identity deduplication across direct binding, ro_pack entry, and another stage
  assert.strictEqual(s1.bindings[0].source, s2.bindings[0].source);
  assert.strictEqual(s1.bindings[0].source, s1.roPack.entries[0].source);

  // Deep freeze checks
  assert.equal(Object.isFrozen(s1.bindings[0].source), true);
  assert.equal(Object.isFrozen(s1.bindings[0].source.cbvIndexOffset), true);
  assert.equal(Object.isFrozen(s1.bindings[0].source.cbvIndexOffset.cbv), true);
  assert.equal(Object.isFrozen(s1.bindings[0].source.cbvIndexOffset.indexOffset), true);
  assert.equal(Object.isFrozen(s1.bindings[1].source.windowBase.cbvIndexOffset), true);
  assert.equal(Object.isFrozen(s1.bindings[1].source.windowBase.cbvIndexOffset.cbv), true);

  // Non-collision checks
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[1].source);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[2].source);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[3].source);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[4].source);
  assert.notStrictEqual(s1.bindings[1].source, s2.bindings[5].source);
  assert.equal(s2.bindings[1].source.cbvIndexOffset.stride, 24);
  assert.equal(s2.bindings[2].source.cbvIndexOffset.indexOffset.stride, 4);
  assert.equal(s2.bindings[3].source.cbvIndexOffset.bitOffset, 8);
  assert.equal(s2.bindings[3].source.cbvIndexOffset.mask, 0xff);
  assert.equal('cbvIndexOffset' in s2.bindings[4].source, false);
  assert.equal('cbv_index_offset' in s2.bindings[4].source, false);

  // st_spill entry preserved
  assert.equal(s1.stSpill.entries[0].source.cbvIndexOffset.stride, 24);
  assert.equal(s1.stSpill.entries[0].source.cbvIndexOffset.cbv.kind, 'root_descriptor');

  // ReflectionRegistry auto-loads sidecar cleanly
  const reg = new ReflectionRegistry();
  reg.loadManifest(JSON.stringify(sidecarDoc));
  const regStage = reg.getStageByHashFast(0xe101n, 'pixel');
  assert.ok(regStage);
  assert.equal(regStage.bindings[0].source.cbvIndexOffset.stride, 304);
  assert.equal(regStage.roPack.entries[0].source.cbvIndexOffset.indexOffset.userSgpr, 14);
});

test('strict validation rejects mutual exclusion, nesting > depth 1, and malformed cbv_index_offset fields everywhere', () => {
  const validOuter = {
    cbv: { user_sgpr: 9, table_byte_offset: 96 },
    byte_offset: 120,
    stride: 304,
  };

  // 1. Mutual exclusion with index_offset across all 4 heap kinds + ro_pack + st_spill
  const mutuallyExclusiveBody = {
    cbv: { user_sgpr: 9, table_byte_offset: 0 },
    byte_offset: 304,
    index_offset: { user_sgpr: 14, stride: 4 },
    cbv_index_offset: validOuter,
  };
  for (const kind of ['cbv_indexed_resource_heap', 'cbv_indexed_sampler_heap']) {
    assert.throws(
      () => parseBindingSource({ [kind]: { ...mutuallyExclusiveBody, shift: 5 } }, `test.${kind}`),
      (err) => err instanceof ManifestValidationError && /mutually exclusive/.test(err.message)
    );
  }
  for (const kind of ['lane_indexed_resource_heap', 'lane_indexed_sampler_heap']) {
    assert.throws(
      () =>
        parseBindingSource(
          { [kind]: { max_count: 4, shift: 5, window_base: mutuallyExclusiveBody } },
          `test.${kind}`
        ),
      (err) => err instanceof ManifestValidationError && /mutually exclusive/.test(err.message)
    );
  }
  assert.throws(
    () =>
      parseRoPackLayout({
        group: 3,
        binding: 5,
        entries: [
          {
            slot: 0,
            kind: 'uniform',
            source: { cbv_indexed_resource_heap: { ...mutuallyExclusiveBody, shift: 5 } },
          },
        ],
      }),
    (err) => err instanceof ManifestValidationError && /mutually exclusive/.test(err.message)
  );
  assert.throws(
    () =>
      parseStSpillLayout({
        group: 3,
        binding: 6,
        entries: [
          {
            slot: 0,
            view_dimension: '2d',
            storage_format: 10,
            source: { cbv_indexed_resource_heap: { ...mutuallyExclusiveBody, shift: 5 } },
          },
        ],
      }),
    (err) => err instanceof ManifestValidationError && /mutually exclusive/.test(err.message)
  );

  // 2. Strictly max depth 1 (reject nested cbv_index_offset even if null or empty object)
  const nestedVariants = [
    { ...validOuter, cbv_index_offset: validOuter },
    { ...validOuter, cbv_index_offset: {} },
    { ...validOuter, cbv_index_offset: null },
  ];
  for (const nested of nestedVariants) {
    assert.throws(
      () =>
        parseBindingSource({
          cbv_indexed_resource_heap: {
            cbv: { user_sgpr: 9, table_byte_offset: 0 },
            byte_offset: 304,
            shift: 5,
            cbv_index_offset: nested,
          },
        }),
      (err) => err instanceof ManifestValidationError && /cannot be nested/.test(err.message)
    );
    assert.throws(
      () =>
        parseBindingSource({
          lane_indexed_resource_heap: {
            max_count: 4,
            shift: 5,
            window_base: {
              cbv: { user_sgpr: 9, table_byte_offset: 0 },
              byte_offset: 304,
              cbv_index_offset: nested,
            },
          },
        }),
      (err) => err instanceof ManifestValidationError && /cannot be nested/.test(err.message)
    );
  }

  // 3. Malformed cbv_index_offset shapes & field bounds
  const badOuterCases = [
    { val: null, pattern: /cbv_index_offset must be an object/ },
    { val: 304, pattern: /cbv_index_offset must be an object/ },
    { val: 'bad', pattern: /cbv_index_offset must be an object/ },
    { val: [], pattern: /cbv_index_offset must be an object/ },
    { val: { byte_offset: 0, stride: 4 }, pattern: /cbv must be an object/ },
    {
      val: { cbv: { user_sgpr: 9 }, byte_offset: 0, stride: 4 },
      pattern: /cbv must specify exactly one/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true, root_constants: true }, byte_offset: 0, stride: 4 },
      pattern: /cbv must specify exactly one/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 2, stride: 4 },
      pattern: /byte_offset must be a dword-aligned/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: -4, stride: 4 },
      pattern: /byte_offset must be a dword-aligned/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, bit_offset: 32, stride: 4 },
      pattern: /bit_offset must be an integer in 0\.\.31/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, mask: 0, stride: 4 },
      pattern: /mask must be a non-zero uint32/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 0 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 2 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 3 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 5 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 306 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: -4 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: { cbv: { user_sgpr: 9, root_descriptor: true }, byte_offset: 0, stride: 0x100000000 },
      pattern: /cbv_index_offset\.stride/,
    },
    {
      val: {
        cbv: { user_sgpr: 9, root_descriptor: true },
        byte_offset: 0,
        stride: 304,
        index_offset: { user_sgpr: 14, stride: 2 },
      },
      pattern: /index_offset\.stride/,
    },
    {
      val: {
        cbv: { user_sgpr: 9, root_descriptor: true },
        byte_offset: 0,
        stride: 304,
        index_offset: { user_sgpr: -1, stride: 1 },
      },
      pattern: /index_offset\.user_sgpr/,
    },
    {
      val: {
        cbv: { user_sgpr: 9, root_descriptor: true },
        byte_offset: 0,
        stride: 304,
        index_offset: null,
      },
      pattern: /index_offset must be an object/,
    },
  ];

  for (const { val, pattern } of badOuterCases) {
    assert.throws(
      () =>
        parseBindingSource({
          cbv_indexed_resource_heap: {
            cbv: { user_sgpr: 9, table_byte_offset: 0 },
            byte_offset: 304,
            shift: 5,
            cbv_index_offset: val,
          },
        }),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected cbv_index_offset=${JSON.stringify(val)} to fail ${pattern}`
    );
  }
});

test('formatBindingSourceKey matches C++ stage_reflection.cpp formatting for 2-level cbv_index_offset', () => {
  const s1 = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 9, table_byte_offset: 0 },
      byte_offset: 304,
      shift: 5,
      stride: 32,
      cbv_index_offset: {
        cbv: { user_sgpr: 9, table_byte_offset: 96 },
        byte_offset: 120,
        stride: 304,
        index_offset: { user_sgpr: 14, stride: 1 },
      },
    },
  });
  assert.equal(
    formatBindingSourceKey(0, 2, s1),
    '@group(0) @binding(2) <- resource heap[cb(table + 0 at s9)[304 + cb(table + 96 at s9)[120 + (s14 & ~3)] * 304] << 5]'
  );

  const s2 = parseBindingSource({
    cbv_indexed_sampler_heap: {
      cbv: { user_sgpr: 10, root_descriptor: true },
      byte_offset: 16,
      shift: 4,
      cbv_index_offset: {
        cbv: { user_sgpr: 12, root_constants: true },
        byte_offset: 8,
        stride: 1,
      },
    },
  });
  assert.equal(
    formatBindingSourceKey(1, 0, s2),
    '@group(1) @binding(0) <- sampler heap[cb(root CBV at s10)[16 + (cb(root constants at s12)[8] & ~3)] << 4]'
  );

  const s3 = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 8,
      shift: 5,
      window_base: {
        cbv: { user_sgpr: 9, table_byte_offset: 0 },
        byte_offset: 64,
        cbv_index_offset: {
          cbv: { user_sgpr: 10, root_descriptor: true },
          byte_offset: 4,
          stride: 24,
          index_offset: { user_sgpr: 15, stride: 16 },
        },
      },
    },
  });
  assert.equal(
    formatBindingSourceKey(0, 3, s3),
    '@group(0) @binding(3) <- resource heap[(cb(table + 0 at s9)[64 + cb(root CBV at s10)[4 + s15 * 16] * 24] + lane) << 5] x 8'
  );
});

test('diagnoseStageBindings validates inner + outer CBV and outer index_offset against root signature', () => {
  // Pixel root signature (base s8):
  //   p0: CBV table at s8 (1 dword) -> unused
  //   p1: CBV table at s9 (1 dword, 8 CBV slots -> table_byte_offset 0..224)
  //   p2: Root CBV at s10..s11 (2 dwords)
  //   p3: Root constants at s12..s17 (6 dwords -> s12=dword 0, s14=dword 2, s15=dword 3)
  const rs = {
    parameters: [
      { type: 'table', ranges: [{ type: 'srv', count: 4 }] }, // s8
      { type: 'table', ranges: [{ type: 'cbv', count: 8 }] }, // s9
      { type: 'cbv', shader_register: 0, register_space: 1 }, // s10..s11
      { type: 'constants', num_32bit_values: 6, shader_register: 1, register_space: 1 }, // s12..s17
    ],
  };

  const sidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000e201': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  bit_offset: 4,
                  mask: 0xff,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 10, root_descriptor: true },
                byte_offset: 16,
                shift: 4,
                cbv_index_offset: {
                  cbv: { user_sgpr: 12, root_constants: true },
                  byte_offset: 8,
                  stride: 1,
                },
              },
            },
          },
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 8,
                shift: 5,
                window_base: {
                  cbv: { user_sgpr: 9, table_byte_offset: 32 },
                  byte_offset: 64,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 10, root_descriptor: true },
                    byte_offset: 4,
                    stride: 24,
                    index_offset: { user_sgpr: 15, stride: 16 },
                  },
                },
              },
            },
          },
        ],
      },
    },
  });

  const okDiag = diagnoseStageBindings(sidecar.getStage(0xe201n), rs, { bindingArrays: true });
  assert.equal(okDiag.ok, true);
  assert.equal(okDiag.diagnostics.length, 0);
  assert.equal(okDiag.resolvedBindings.length, 3);

  assert.equal('indexOffset' in okDiag.resolvedBindings[0].heap, false);
  assert.deepEqual(okDiag.resolvedBindings[0].heap.cbvIndexOffset, {
    parameterIndex: 1,
    cbvSource: 'table',
    cbTableSlot: 3,
    byteOffset: 120,
    bitOffset: 4,
    mask: 0xff,
    stride: 304,
    indexOffset: {
      parameterIndex: 3,
      dwordOffset: 2,
      userSgpr: 14,
      user_sgpr: 14,
      stride: 1,
    },
    index_offset: {
      parameterIndex: 3,
      dwordOffset: 2,
      userSgpr: 14,
      user_sgpr: 14,
      stride: 1,
    },
  });
  assert.strictEqual(
    okDiag.resolvedBindings[0].heap.cbv_index_offset,
    okDiag.resolvedBindings[0].heap.cbvIndexOffset
  );

  assert.deepEqual(okDiag.resolvedBindings[1].heap.cbvIndexOffset, {
    parameterIndex: 3,
    cbvSource: 'root_constants',
    cbTableSlot: 0,
    byteOffset: 8,
    bitOffset: 0,
    mask: 0xffffffff,
    stride: 1,
  });

  assert.deepEqual(okDiag.resolvedBindings[2].heap.cbvIndexOffset, {
    parameterIndex: 2,
    cbvSource: 'root_descriptor',
    cbTableSlot: 0,
    byteOffset: 4,
    bitOffset: 0,
    mask: 0xffffffff,
    stride: 24,
    indexOffset: {
      parameterIndex: 3,
      dwordOffset: 3,
      userSgpr: 15,
      user_sgpr: 15,
      stride: 16,
    },
    index_offset: {
      parameterIndex: 3,
      dwordOffset: 3,
      userSgpr: 15,
      user_sgpr: 15,
      stride: 16,
    },
  });

  // Outer root-signature error cases
  const badOuterStage = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000e202': {
        stage: 'pixel',
        bindings: [
          // 0: outer cbv user_sgpr missing
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 0,
                shift: 5,
                cbv_index_offset: {
                  cbv: { user_sgpr: 30, root_descriptor: true },
                  byte_offset: 0,
                  stride: 4,
                },
              },
            },
          },
          // 1: outer cbv root_constants out of range (byte 24 => dword 6 >= 6)
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 0,
                shift: 5,
                cbv_index_offset: {
                  cbv: { user_sgpr: 12, root_constants: true },
                  byte_offset: 24,
                  stride: 4,
                },
              },
            },
          },
          // 2: outer cbv table_byte_offset unaligned (16 % 32 !== 0)
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 0,
                shift: 5,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 16 },
                  byte_offset: 0,
                  stride: 4,
                },
              },
            },
          },
          // 3: outer index_offset SGPR points to root CBV (s10), not root constants
          {
            group: 0,
            binding: 3,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 0,
                shift: 4,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 10, stride: 1 },
                },
              },
            },
          },
        ],
      },
    },
  }).getStage(0xe202n);

  const badDiag = diagnoseStageBindings(badOuterStage, rs);
  assert.equal(badDiag.ok, false);
  assert.equal(badDiag.diagnostics.length, 4);
  assert.equal(badDiag.diagnostics[0].code, DIAGNOSTIC_CODES.ROOT_PARAMETER_NOT_FOUND);
  assert.equal(badDiag.diagnostics[1].code, DIAGNOSTIC_CODES.ROOT_PARAMETER_TYPE_MISMATCH);
  assert.equal(badDiag.diagnostics[2].code, DIAGNOSTIC_CODES.TABLE_OFFSET_UNALIGNED);
  assert.equal(badDiag.diagnostics[3].code, DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT);
  assert.match(badDiag.diagnostics[3].message, /\[0 \+ cb\(table \+ 96 at s9\)\[120 \+ \(s10 & ~3\)\] \* 304\]/);

  // Forged pre-normalized sources bypassing parseBindingSource must be rejected as INVALID_SOURCE
  const forgedBadSources = [
    // Both indexOffset and cbvIndexOffset
    {
      kind: 'cbv_indexed_resource_heap',
      cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 0 },
      userSgpr: 9,
      byteOffset: 0,
      bitOffset: 0,
      mask: 0xffffffff,
      shift: 5,
      stride: 32,
      indexOffset: { userSgpr: 14, stride: 4 },
      cbvIndexOffset: {
        cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 96 },
        byteOffset: 0,
        bitOffset: 0,
        mask: 0xffffffff,
        stride: 304,
      },
    },
    // Nested cbvIndexOffset (depth 2)
    {
      kind: 'cbv_indexed_resource_heap',
      cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 0 },
      userSgpr: 9,
      byteOffset: 0,
      bitOffset: 0,
      mask: 0xffffffff,
      shift: 5,
      stride: 32,
      cbvIndexOffset: {
        cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 96 },
        byteOffset: 0,
        bitOffset: 0,
        mask: 0xffffffff,
        stride: 304,
        cbvIndexOffset: {
          cbv: { kind: 'root_descriptor', userSgpr: 10 },
          byteOffset: 0,
          bitOffset: 0,
          mask: 0xffffffff,
          stride: 4,
        },
      },
    },
    // Invalid outer stride (2)
    {
      kind: 'cbv_indexed_resource_heap',
      cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 0 },
      userSgpr: 9,
      byteOffset: 0,
      bitOffset: 0,
      mask: 0xffffffff,
      shift: 5,
      stride: 32,
      cbvIndexOffset: {
        cbv: { kind: 'table', userSgpr: 9, tableByteOffset: 96 },
        byteOffset: 0,
        bitOffset: 0,
        mask: 0xffffffff,
        stride: 2,
      },
    },
  ];
  for (const forged of forgedBadSources) {
    const diag = diagnoseStageBindings(
      { stage: 'pixel', bindings: [{ group: 0, binding: 0, kind: 'texture', source: forged }] },
      rs
    );
    assert.equal(diag.ok, false);
    assert.equal(diag.diagnostics[0].code, DIAGNOSTIC_CODES.INVALID_SOURCE);
  }
});

test('evaluateCbvDword & evaluateCbvHeapByteOffset match PR #2834 C++ evaluation semantics, unsigned bitfields, 32-bit heap wrap, and 64-bit overflow checks', () => {
  // 1. Exact prompt example:
  //    outer: table+96 at s9, byte_offset=120, index_offset={user_sgpr: 14, stride: 1}, stride=304
  //    rc[14] = 19 -> (19 & ~3) = 16 -> outer_eff = 120 + 16 = 136 -> outer_dword = 5
  //    scaled = 5 * 304 = 1520 -> inner_eff = 304 + 1520 = 1824 -> inner_dword = 42
  //    heap_byte_offset = (42 + 0) * 32 = 1344
  const promptSrc = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 9, table_byte_offset: 0 },
      byte_offset: 304,
      shift: 5,
      bit_offset: 0,
      mask: 4294967295,
      stride: 32,
      cbv_index_offset: {
        cbv: { user_sgpr: 9, table_byte_offset: 96 },
        byte_offset: 120,
        bit_offset: 0,
        mask: 4294967295,
        stride: 304,
        index_offset: { user_sgpr: 14, stride: 1 },
      },
    },
  });

  const reads = [];
  const readCbv = (cbv, byteOffset) => {
    reads.push({ kind: cbv.kind, userSgpr: cbv.userSgpr, tableByteOffset: cbv.tableByteOffset, byteOffset });
    if (cbv.kind === 'table' && cbv.userSgpr === 9 && cbv.tableByteOffset === 96 && byteOffset === 136) {
      return 5;
    }
    if (cbv.kind === 'table' && cbv.userSgpr === 9 && cbv.tableByteOffset === 0 && byteOffset === 1824) {
      return 42;
    }
    return null;
  };
  const readRc = (sgpr) => (sgpr === 14 ? 19 : null);

  assert.equal(evaluateCbvDword(promptSrc, readCbv, readRc), 42);
  assert.equal(evaluateCbvHeapByteOffset(promptSrc, readCbv, readRc), 42 * 32);
  assert.equal(evaluateCbvHeapByteOffset(promptSrc, readCbv, readRc, 3), 45 * 32);
  assert.deepEqual(reads.slice(0, 2), [
    { kind: 'table', userSgpr: 9, tableByteOffset: 96, byteOffset: 136 },
    { kind: 'table', userSgpr: 9, tableByteOffset: 0, byteOffset: 1824 },
  ]);

  // 2. Outer stride === 1 (dword-masked byte offset) + bitfield extraction + unsigned high bit
  const stride1Src = parseBindingSource({
    cbv_indexed_sampler_heap: {
      cbv: { user_sgpr: 10, root_descriptor: true },
      byte_offset: 16,
      bit_offset: 8,
      mask: 0xfff,
      shift: 4,
      stride: 0,
      cbv_index_offset: {
        cbv: { user_sgpr: 12, root_descriptor: true },
        byte_offset: 4,
        bit_offset: 0,
        mask: 0xffffffff,
        stride: 1,
      },
    },
  });
  // Unaligned outer dword 0x27 -> (0x27 & ~3) = 0x24 = 36 -> inner_eff = 16 + 36 = 52
  // Inner dword 0xdead0700 -> (>>> 8) & 0xfff = 0xd07 -> << 4 = 0xd070
  const readStride1 = (cbv, off) => {
    if (cbv.userSgpr === 12 && off === 4) return 0x27;
    if (cbv.userSgpr === 10 && off === 52) return 0xdead0700;
    return null;
  };
  assert.equal(evaluateCbvHeapByteOffset(stride1Src, readStride1), 0xd070);

  // High bit set (0x80000007): MUST stay unsigned (2147483652), NOT negative (-2147483644),
  // and 16 + 0x80000004 = 2147483668 (exact 64-bit non-wrapping offset!)
  let observedInnerOffset = -1;
  const readHighBit = (cbv, off) => {
    if (cbv.userSgpr === 12 && off === 4) return 0x80000007;
    if (cbv.userSgpr === 10) {
      observedInnerOffset = off;
      return 0x00000300;
    }
    return null;
  };
  assert.equal(evaluateCbvHeapByteOffset(stride1Src, readHighBit), 3 << 4);
  assert.equal(observedInnerOffset, 16 + 0x80000004);

  // 3. 64-bit addition exceeding uint32 without 32-bit wrap (inner.byteOffset + scaled > 0xFFFFFFFF)
  let observed64Offset = -1;
  const read64Bit = (cbv, off) => {
    if (cbv.userSgpr === 12 && off === 4) return 0xffffffff;
    if (cbv.userSgpr === 10) {
      observed64Offset = off;
      return null; // out of CBV bounds
    }
    return null;
  };
  assert.equal(evaluateCbvHeapByteOffset(stride1Src, read64Bit), null);
  assert.equal(observed64Offset, 16 + 0xfffffffc);

  // 4. Overflow guard when outer_val * outer.stride exceeds Number.MAX_SAFE_INTEGER - 4
  const overflowSrc = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 9, root_descriptor: true },
      byte_offset: 304,
      shift: 5,
      cbv_index_offset: {
        cbv: { user_sgpr: 10, root_descriptor: true },
        byte_offset: 0,
        stride: 0x10000000,
      },
    },
  });
  let innerCalledOnOverflow = false;
  const readOverflow = (cbv, off) => {
    if (cbv.userSgpr === 10 && off === 0) return 0x40000000; // 2^30 * 2^28 = 2^58 > MAX_SAFE_INTEGER
    innerCalledOnOverflow = true;
    return 1;
  };
  assert.equal(evaluateCbvHeapByteOffset(overflowSrc, readOverflow), null);
  assert.equal(innerCalledOnOverflow, false);

  // 5. lane_indexed_resource_heap with window_base.cbv_index_offset + bias (binding array elements)
  const laneSrc = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 8,
      shift: 5,
      stride: 32,
      window_base: {
        cbv: { user_sgpr: 9, table_byte_offset: 0 },
        byte_offset: 64,
        bit_offset: 16,
        mask: 0xffff,
        cbv_index_offset: {
          cbv: { user_sgpr: 10, root_descriptor: true },
          byte_offset: 8,
          bit_offset: 4,
          mask: 0xf,
          stride: 16,
        },
      },
    },
  });
  const readLane = (cbv, off) => {
    // outer_val = (0x30 >>> 4) & 0xf = 3 -> scaled = 3 * 16 = 48 -> inner_eff = 64 + 48 = 112
    if (cbv.userSgpr === 10 && off === 8) return 0x00000030;
    // inner_val = (0x000a1234 >>> 16) & 0xffff = 10
    if (cbv.userSgpr === 9 && off === 112) return 0x000a1234;
    return null;
  };
  assert.equal(evaluateCbvHeapByteOffset(laneSrc, readLane, null, 0), 10 * 32);
  assert.equal(evaluateCbvHeapByteOffset(laneSrc, readLane, null, 5), 15 * 32);

  // lane_indexed without window_base: pure constant 0 + bias
  const laneNoBase = parseBindingSource({
    lane_indexed_resource_heap: { max_count: 4, shift: 5, stride: 0 },
  });
  assert.equal(evaluateCbvHeapByteOffset(laneNoBase, () => null, null, 3), 3 << 5);

  // 6. RDNA2 32-bit wrap semantics on scaled_heap_index & (inner_val + bias)
  assert.equal(scaleHeapIndex(0x10000001, 5, 32), 32);
  assert.equal(scaleHeapIndex(0x08000001, 5, 0), 32);
  assert.equal(scaleHeapIndex(0x80000000, 0, 0), 0x80000000);
  const wrapSrc = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 9, root_descriptor: true },
      byte_offset: 0,
      shift: 5,
      stride: 32,
    },
  });
  // inner_val = 0xffffffff, bias = 2 -> (0xffffffff + 2) >>> 0 = 1 -> 1 * 32 = 32
  assert.equal(evaluateCbvHeapByteOffset(wrapSrc, () => 0xffffffff, null, 2), 32);

  // 7. Missing outer/inner CBV or root constant or invalid forged spec returns null cleanly
  assert.equal(evaluateCbvHeapByteOffset(promptSrc, readCbv, null), null); // missing readRootConstant
  assert.equal(evaluateCbvHeapByteOffset(promptSrc, () => null, readRc), null); // outer miss
  assert.equal(
    evaluateCbvHeapByteOffset(
      {
        ...promptSrc,
        indexOffset: { userSgpr: 14, stride: 4 }, // mutually exclusive forged
      },
      readCbv,
      readRc
    ),
    null
  );
});

test('backward compatibility: v1/v2/v3 sidecars without cbv_index_offset remain 100% identical', () => {
  const legacyCbv = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 8, root_descriptor: true },
      byte_offset: 12,
      shift: 5,
      stride: 32,
    },
  });
  assert.deepEqual(legacyCbv, {
    kind: 'cbv_indexed_resource_heap',
    cbv: { kind: 'root_descriptor', userSgpr: 8 },
    userSgpr: 8,
    byteOffset: 12,
    bitOffset: 0,
    mask: 0xffffffff,
    shift: 5,
    stride: 32,
  });
  assert.equal('cbvIndexOffset' in legacyCbv, false);
  assert.equal('cbv_index_offset' in legacyCbv, false);
  assert.equal('indexOffset' in legacyCbv, false);
  assert.equal('index_offset' in legacyCbv, false);

  const legacyWithIdx = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 8, table_byte_offset: 0 },
      byte_offset: 16,
      shift: 5,
      index_offset: { user_sgpr: 14, stride: 1 },
    },
  });
  assert.equal('cbvIndexOffset' in legacyWithIdx, false);
  assert.equal('cbv_index_offset' in legacyWithIdx, false);
  assert.deepEqual(legacyWithIdx.indexOffset, { userSgpr: 14, user_sgpr: 14, stride: 1 });
  assert.equal(
    formatBindingSourceKey(0, 0, legacyWithIdx),
    '@group(0) @binding(0) <- resource heap[cb(table + 0 at s8)[16 + (s14 & ~3)] << 5]'
  );
});

test('zero JSON.stringify / Object.keys / Object.entries on valid cbv_index_offset parse, diagnose, and evaluate hot paths', () => {
  const sidecarObj = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000e301': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              lane_indexed_sampler_heap: {
                max_count: 4,
                shift: 4,
                window_base: {
                  cbv: { user_sgpr: 9, table_byte_offset: 0 },
                  byte_offset: 16,
                  cbv_index_offset: {
                    cbv: { user_sgpr: 9, table_byte_offset: 96 },
                    byte_offset: 12,
                    stride: 1,
                  },
                },
              },
            },
          },
        ],
      },
    },
  };
  const rs = {
    parameters: [
      { type: 'table', ranges: [{ type: 'srv', count: 4 }] }, // s8
      { type: 'table', ranges: [{ type: 'cbv', count: 8 }] }, // s9
      { type: 'constants', num_32bit_values: 8 }, // s10..s17
    ],
  };

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let stringifyCalls = 0;
  let keysCalls = 0;
  let entriesCalls = 0;

  JSON.stringify = (...args) => {
    stringifyCalls += 1;
    return origStringify.apply(JSON, args);
  };
  Object.keys = (...args) => {
    keysCalls += 1;
    return origKeys.apply(Object, args);
  };
  Object.entries = (...args) => {
    entriesCalls += 1;
    return origEntries.apply(Object, args);
  };

  const readCbv = (cbv, off) => {
    if (cbv.tableByteOffset === 96 && off === 136) return 2;
    if (cbv.tableByteOffset === 0 && off === 304 + 608) return 11;
    if (cbv.tableByteOffset === 96 && off === 12) return 8;
    if (cbv.tableByteOffset === 0 && off === 24) return 3;
    return null;
  };
  const readRc = (sgpr) => (sgpr === 14 ? 17 : null);

  try {
    const parsed = parseStageReflectionSidecar(sidecarObj);
    const st = parsed.getStageByHashFast(0xe301n, 'pixel');
    const diag = diagnoseStageBindings(st, rs, { bindingArrays: true });
    assert.equal(diag.ok, true);
    assert.equal(evaluateCbvHeapByteOffset(st.bindings[0].source, readCbv, readRc), 11 * 32);
    assert.equal(evaluateCbvHeapByteOffset(st.bindings[1].source, readCbv, readRc, 2), (3 + 2) << 4);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0);
  assert.equal(keysCalls, 0);
  assert.equal(entriesCalls, 0);
});

test('classic Web Worker VM (importScripts) and Node CommonJS dual compatibility for cbv_index_offset', () => {
  assert.strictEqual(globalThis.PlayGta6ReflectionParser, reflectionParser);
  assert.strictEqual(globalThis.PlayGta6ReflectionLoader, reflectionLoader);
  assert.strictEqual(isValidCbvIndexStride, reflectionParser.isValidCbvIndexStride);

  const parserSrc = fs.readFileSync(path.join(workersDir, 'reflection_parser.js'), 'utf8');
  const layoutSrc = fs.readFileSync(path.join(workersDir, 'reflection_layout_builder.js'), 'utf8');
  const loaderSrc = fs.readFileSync(path.join(workersDir, 'reflection_loader.js'), 'utf8');

  const sandbox = {
    TextEncoder,
    console,
    importScripts(...relPaths) {
      for (const rel of relPaths) {
        const clean = rel.replace(/^\.\//, '');
        const src = fs.readFileSync(path.join(workersDir, clean), 'utf8');
        vm.runInContext(src, ctx, { filename: clean });
      }
    },
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);

  // Load reflection_loader.js via importScripts auto-loading siblings
  vm.runInContext(loaderSrc, ctx, { filename: 'reflection_loader.js' });
  // Double-load safety (zero SyntaxError / redeclaration)
  assert.doesNotThrow(() => vm.runInContext(parserSrc, ctx, { filename: 'reflection_parser.js' }));
  assert.doesNotThrow(() => vm.runInContext(layoutSrc, ctx, { filename: 'reflection_layout_builder.js' }));
  assert.doesNotThrow(() => vm.runInContext(loaderSrc, ctx, { filename: 'reflection_loader.js' }));

  const vmLoader = sandbox.PlayGta6ReflectionLoader;
  assert.ok(sandbox.PlayGta6ReflectionParser);
  assert.ok(vmLoader);
  assert.equal(typeof vmLoader.evaluateCbvDword, 'function');
  assert.equal(typeof vmLoader.evaluateCbvHeapByteOffset, 'function');
  assert.equal(typeof vmLoader.scaleHeapIndex, 'function');

  // Zero leaked top-level globals
  assert.equal(sandbox.evaluateCbvDword, undefined);
  assert.equal(sandbox.evaluateCbvHeapByteOffset, undefined);

  const vmParsed = vmLoader.parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000e401': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 9, table_byte_offset: 0 },
                byte_offset: 304,
                shift: 5,
                stride: 32,
                cbv_index_offset: {
                  cbv: { user_sgpr: 9, table_byte_offset: 96 },
                  byte_offset: 120,
                  stride: 304,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
        ],
      },
    },
  });
  const vmStage = vmParsed.getStage(0xe401n);
  assert.equal(vmStage.bindings[0].source.cbvIndexOffset.stride, 304);
  assert.equal(
    vmLoader.formatBindingSourceKey(0, 0, vmStage.bindings[0].source),
    '@group(0) @binding(0) <- resource heap[cb(table + 0 at s9)[304 + cb(table + 96 at s9)[120 + (s14 & ~3)] * 304] << 5]'
  );
  assert.equal(
    vmLoader.evaluateCbvHeapByteOffset(
      vmStage.bindings[0].source,
      (cbv, off) => (cbv.tableByteOffset === 96 && off === 124 ? 2 : cbv.tableByteOffset === 0 && off === 912 ? 7 : null),
      (sgpr) => (sgpr === 14 ? 5 : null)
    ),
    7 * 32
  );
});
