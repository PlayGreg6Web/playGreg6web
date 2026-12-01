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
const reflectionLoader = require('../web/workers/reflection_loader.js');

const {
  DIAGNOSTIC_CODES,
  ManifestValidationError,
  parseBindingSource,
  parseStageReflectionSidecar,
  diagnoseStageBindings,
  ReflectionRegistry,
} = reflectionLoader;

test('parseBindingSource and parseStageReflectionSidecar parse and preserve optional index_offset across cbv_indexed and lane_indexed sources', () => {
  const directCbvRes = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 4, table_byte_offset: 672 },
      byte_offset: 48,
      shift: 5,
      stride: 32,
      index_offset: { user_sgpr: 7, stride: 336 },
    },
  });
  assert.equal(directCbvRes.kind, 'cbv_indexed_resource_heap');
  assert.deepEqual(directCbvRes.cbv, { kind: 'table', userSgpr: 4, tableByteOffset: 672 });
  assert.equal(directCbvRes.byteOffset, 48);
  assert.equal(directCbvRes.shift, 5);
  assert.equal(directCbvRes.stride, 32);
  assert.deepEqual(directCbvRes.indexOffset, { userSgpr: 7, user_sgpr: 7, stride: 336 });
  assert.strictEqual(directCbvRes.index_offset, directCbvRes.indexOffset);

  const directCbvSmp = parseBindingSource({
    cbv_indexed_sampler_heap: {
      cbv: { user_sgpr: 5, root_descriptor: true },
      byte_offset: 16,
      shift: 4,
      bit_offset: 8,
      mask: 0xffff,
      index_offset: { user_sgpr: 7, stride: 336 },
    },
  });
  assert.equal(directCbvSmp.kind, 'cbv_indexed_sampler_heap');
  assert.deepEqual(directCbvSmp.indexOffset, { userSgpr: 7, user_sgpr: 7, stride: 336 });
  assert.strictEqual(directCbvSmp.index_offset, directCbvSmp.indexOffset);

  const directLaneRes = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 8,
      shift: 5,
      stride: 32,
      window_base: {
        cbv: { user_sgpr: 4, table_byte_offset: 672 },
        byte_offset: 52,
        bit_offset: 0,
        mask: 255,
        index_offset: { user_sgpr: 7, stride: 336 },
      },
    },
  });
  assert.equal(directLaneRes.kind, 'lane_indexed_resource_heap');
  assert.equal(directLaneRes.hasWindowBase, true);
  assert.deepEqual(directLaneRes.windowBase.indexOffset, {
    userSgpr: 7,
    user_sgpr: 7,
    stride: 336,
  });
  assert.strictEqual(directLaneRes.windowBase.index_offset, directLaneRes.windowBase.indexOffset);

  const directLaneSmp = parseBindingSource({
    lane_indexed_sampler_heap: {
      max_count: 4,
      shift: 4,
      window_base: {
        cbv: { user_sgpr: 7, root_constants: true },
        byte_offset: 0,
        index_offset: { user_sgpr: 0, stride: 4 },
      },
    },
  });
  assert.equal(directLaneSmp.kind, 'lane_indexed_sampler_heap');
  assert.deepEqual(directLaneSmp.windowBase.indexOffset, {
    userSgpr: 0,
    user_sgpr: 0,
    stride: 4,
  });

  // Full sidecar parsing + ReflectionRegistry loading + parse-local interning distinction
  const sidecarDoc = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000b601': {
        stage: 'compute',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 7, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 5, root_descriptor: true },
                byte_offset: 16,
                shift: 4,
                index_offset: { user_sgpr: 8, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 4,
                shift: 5,
                stride: 32,
                window_base: {
                  cbv: { user_sgpr: 4, table_byte_offset: 672 },
                  byte_offset: 52,
                  index_offset: { user_sgpr: 7, stride: 336 },
                },
              },
            },
          },
          {
            group: 0,
            binding: 3,
            kind: 'sampler',
            source: {
              lane_indexed_sampler_heap: {
                max_count: 2,
                shift: 4,
                window_base: {
                  cbv: { user_sgpr: 5, root_descriptor: true },
                  byte_offset: 20,
                  index_offset: { user_sgpr: 8, stride: 16 },
                },
              },
            },
          },
        ],
      },
      '0x000000000000b602': {
        stage: 'compute',
        bindings: [
          // Identical to b601 binding 0 -> must intern to exact same frozen object
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 7, stride: 336 },
              },
            },
          },
          // Same CBV/byte_offset/shift/stride but DIFFERENT index_offset.user_sgpr -> must NOT collide!
          {
            group: 0,
            binding: 1,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 9, stride: 336 },
              },
            },
          },
          // Same CBV/byte_offset/shift/stride but OMITTED index_offset -> must NOT collide!
          {
            group: 0,
            binding: 2,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
              },
            },
          },
          // Same lane_indexed as b601 binding 2 with DIFFERENT window_base.index_offset.stride -> must NOT collide!
          {
            group: 0,
            binding: 3,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 4,
                shift: 5,
                stride: 32,
                window_base: {
                  cbv: { user_sgpr: 4, table_byte_offset: 672 },
                  byte_offset: 52,
                  index_offset: { user_sgpr: 7, stride: 352 },
                },
              },
            },
          },
        ],
      },
    },
  };

  const parsed = parseStageReflectionSidecar(JSON.stringify(sidecarDoc));
  const s1 = parsed.getStage(0xb601n);
  const s2 = parsed.getStage(0xb602n);
  assert.ok(s1 && s2);
  assert.equal(parsed.cbvIndexedHeapBindings, 5);
  assert.equal(parsed.laneIndexedHeapBindings, 3);

  // Interned identical sources share identity and are deeply frozen
  assert.strictEqual(s1.bindings[0].source, s2.bindings[0].source);
  assert.equal(Object.isFrozen(s1.bindings[0].source), true);
  assert.equal(Object.isFrozen(s1.bindings[0].source.indexOffset), true);
  assert.equal(Object.isFrozen(s1.bindings[2].source.windowBase.indexOffset), true);

  // Distinct index_offset values or omitted index_offset must remain distinct
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[1].source);
  assert.equal(s2.bindings[1].source.indexOffset.userSgpr, 9);
  assert.equal(s2.bindings[1].source.indexOffset.stride, 336);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[2].source);
  assert.equal(s2.bindings[2].source.indexOffset, undefined);
  assert.equal(s2.bindings[2].source.index_offset, undefined);
  assert.notStrictEqual(s1.bindings[2].source, s2.bindings[3].source);
  assert.equal(s1.bindings[2].source.windowBase.indexOffset.stride, 336);
  assert.equal(s2.bindings[3].source.windowBase.indexOffset.stride, 352);

  // ReflectionRegistry.loadManifest auto-routes sidecar JSON cleanly
  const reg = new ReflectionRegistry();
  reg.loadManifest(JSON.stringify(sidecarDoc));
  const regStage = reg.getStageByHashFast(0xb601n, 'compute');
  assert.ok(regStage);
  assert.deepEqual(regStage.bindings[0].source.index_offset, {
    userSgpr: 7,
    user_sgpr: 7,
    stride: 336,
  });
});

test('backward compatibility when index_offset is omitted on cbv_indexed_*_heap and lane_indexed_*_heap', () => {
  const cbvLegacy = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 8, root_descriptor: true },
      byte_offset: 12,
      shift: 5,
      stride: 32,
    },
  });
  assert.deepEqual(cbvLegacy, {
    kind: 'cbv_indexed_resource_heap',
    cbv: { kind: 'root_descriptor', userSgpr: 8 },
    userSgpr: 8,
    byteOffset: 12,
    bitOffset: 0,
    mask: 0xffffffff,
    shift: 5,
    stride: 32,
  });
  assert.equal('indexOffset' in cbvLegacy, false);
  assert.equal('index_offset' in cbvLegacy, false);

  const laneLegacy = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 16,
      shift: 5,
      window_base: {
        cbv: { user_sgpr: 8, root_descriptor: true },
        byte_offset: 4,
      },
    },
  });
  assert.deepEqual(laneLegacy, {
    kind: 'lane_indexed_resource_heap',
    maxCount: 16,
    shift: 5,
    stride: 0,
    hasWindowBase: true,
    windowBase: {
      cbv: { kind: 'root_descriptor', userSgpr: 8 },
      byteOffset: 4,
      bitOffset: 0,
      mask: 0xffffffff,
    },
  });
  assert.equal('indexOffset' in laneLegacy.windowBase, false);
  assert.equal('index_offset' in laneLegacy.windowBase, false);
});

test('rejects malformed index_offset cleanly with descriptive ManifestValidationError', () => {
  const badIndexOffsets = [
    { val: { user_sgpr: 7, stride: 0 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: 3 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: 6 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: 338 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: -4 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: 4.5 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: '336' }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7, stride: 0x100000000 }, pattern: /index_offset\.stride/ },
    { val: { user_sgpr: 7 }, pattern: /index_offset\.stride/ },
    { val: { stride: 336 }, pattern: /index_offset\.user_sgpr/ },
    { val: { user_sgpr: -1, stride: 336 }, pattern: /index_offset\.user_sgpr/ },
    { val: { user_sgpr: 1.5, stride: 336 }, pattern: /index_offset\.user_sgpr/ },
    { val: { user_sgpr: '7', stride: 336 }, pattern: /index_offset\.user_sgpr/ },
    { val: { user_sgpr: 0x100000000, stride: 336 }, pattern: /index_offset\.user_sgpr/ },
    { val: null, pattern: /index_offset must be an object/ },
    { val: 336, pattern: /index_offset must be an object/ },
    { val: true, pattern: /index_offset must be an object/ },
    { val: 'bad', pattern: /index_offset must be an object/ },
    { val: [7, 336], pattern: /index_offset must be an object/ },
  ];

  for (const { val, pattern } of badIndexOffsets) {
    // 1. cbv_indexed_resource_heap
    assert.throws(
      () =>
        parseBindingSource(
          {
            cbv_indexed_resource_heap: {
              cbv: { user_sgpr: 4, root_descriptor: true },
              byte_offset: 0,
              shift: 5,
              index_offset: val,
            },
          },
          'test.source'
        ),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected cbv_indexed_resource_heap with index_offset=${JSON.stringify(val)} to fail ${pattern}`
    );

    // 2. cbv_indexed_sampler_heap
    assert.throws(
      () =>
        parseBindingSource(
          {
            cbv_indexed_sampler_heap: {
              cbv: { user_sgpr: 4, root_descriptor: true },
              byte_offset: 0,
              shift: 4,
              index_offset: val,
            },
          },
          'test.source'
        ),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected cbv_indexed_sampler_heap with index_offset=${JSON.stringify(val)} to fail ${pattern}`
    );

    // 3. lane_indexed_resource_heap.window_base
    assert.throws(
      () =>
        parseBindingSource(
          {
            lane_indexed_resource_heap: {
              max_count: 4,
              shift: 5,
              window_base: {
                cbv: { user_sgpr: 4, root_descriptor: true },
                byte_offset: 0,
                index_offset: val,
              },
            },
          },
          'test.source'
        ),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected lane_indexed_resource_heap.window_base with index_offset=${JSON.stringify(val)} to fail ${pattern}`
    );

    // 4. lane_indexed_sampler_heap.window_base via parseStageReflectionSidecar
    assert.throws(
      () =>
        parseStageReflectionSidecar({
          schema: 'playgta6-stage-reflection',
          version: 3,
          stages: {
            '0x000000000000bad1': {
              stage: 'compute',
              bindings: [
                {
                  group: 0,
                  binding: 0,
                  kind: 'sampler',
                  source: {
                    lane_indexed_sampler_heap: {
                      max_count: 4,
                      shift: 4,
                      window_base: {
                        cbv: { user_sgpr: 4, root_descriptor: true },
                        byte_offset: 0,
                        index_offset: val,
                      },
                    },
                  },
                },
              ],
            },
          },
        }),
      (err) => err instanceof ManifestValidationError && pattern.test(err.message),
      `Expected sidecar lane_indexed_sampler_heap.window_base with index_offset=${JSON.stringify(val)} to fail ${pattern}`
    );
  }
});

test('diagnoseStageBindings validates and preserves index_offset against root signature constants and formats diagnostic keys', () => {
  const sidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000b610': {
        stage: 'compute',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 8, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 5, root_descriptor: true },
                byte_offset: 16,
                shift: 4,
                index_offset: { user_sgpr: 9, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 4,
                shift: 5,
                stride: 32,
                window_base: {
                  cbv: { user_sgpr: 4, table_byte_offset: 672 },
                  byte_offset: 52,
                  index_offset: { user_sgpr: 8, stride: 336 },
                },
              },
            },
          },
          {
            group: 0,
            binding: 3,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 5, root_descriptor: true },
                byte_offset: 8,
                shift: 5,
              },
            },
          },
        ],
      },
    },
  });

  // Compute root signature (base s4):
  //   p0: CBV table at s4 (1 dword)
  //   p1: Root CBV at s5..s6 (2 dwords)
  //   p2: Root constants at s7..s14 (8 dwords -> s8 is dword 1, s9 is dword 2)
  const rs = {
    parameters: [
      { type: 'table', ranges: [{ type: 'cbv', count: 32, base_register: 0, space: 0 }] },
      { type: 'cbv', shader_register: 0, register_space: 1 },
      { type: 'constants', num_32bit_values: 8, shader_register: 1, register_space: 1 },
    ],
  };

  const stage = sidecar.getStage(0xb610n);
  const diag = diagnoseStageBindings(stage, rs, { bindingArrays: true });
  assert.equal(diag.ok, true);
  assert.equal(diag.resolvedBindings.length, 4);

  assert.deepEqual(diag.resolvedBindings[0].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 1,
    userSgpr: 8,
    user_sgpr: 8,
    stride: 336,
  });
  assert.strictEqual(
    diag.resolvedBindings[0].heap.index_offset,
    diag.resolvedBindings[0].heap.indexOffset
  );

  assert.deepEqual(diag.resolvedBindings[1].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 2,
    userSgpr: 9,
    user_sgpr: 9,
    stride: 336,
  });

  assert.deepEqual(diag.resolvedBindings[2].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 1,
    userSgpr: 8,
    user_sgpr: 8,
    stride: 336,
  });

  // Binding 3 omitted index_offset -> remains absent on resolvedHeap
  assert.equal('indexOffset' in diag.resolvedBindings[3].heap, false);

  // Reject index_offset.user_sgpr that does NOT fall inside a root-constants parameter (s5 is root CBV)
  const badSgprStage = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000b611': {
        stage: 'compute',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 5, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 4,
                shift: 5,
                window_base: {
                  cbv: { user_sgpr: 4, table_byte_offset: 672 },
                  byte_offset: 52,
                  index_offset: { user_sgpr: 20, stride: 336 },
                },
              },
            },
          },
        ],
      },
    },
  }).getStage(0xb611n);

  const badDiag = diagnoseStageBindings(badSgprStage, rs, { bindingArrays: true });
  assert.equal(badDiag.ok, false);
  assert.equal(badDiag.diagnostics.length, 2);
  assert.equal(badDiag.diagnostics[0].code, DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT);
  assert.match(badDiag.diagnostics[0].message, /\[48 \+ s5 \* 336\]/);
  assert.match(badDiag.diagnostics[0].message, /index_offset s5 is not inside a root-constants parameter/);
  assert.equal(badDiag.diagnostics[1].code, DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT);
  assert.match(badDiag.diagnostics[1].message, /\[52 \+ s20 \* 336\]/);
  assert.match(badDiag.diagnostics[1].message, /index_offset s20 is not inside a root-constants parameter/);

  // Corrupted pre-normalized source with invalid stride must fail with INVALID_SOURCE
  const corruptedDiag = diagnoseStageBindings(
    {
      stage: 'compute',
      bindings: [
        {
          group: 0,
          binding: 0,
          kind: 'storage',
          source: {
            kind: 'cbv_indexed_resource_heap',
            cbv: { kind: 'root_descriptor', userSgpr: 5 },
            byteOffset: 48,
            bitOffset: 0,
            mask: 0xffffffff,
            shift: 5,
            stride: 32,
            indexOffset: { userSgpr: 8, stride: 6 },
          },
        },
      ],
    },
    rs
  );
  assert.equal(corruptedDiag.ok, false);
  assert.equal(corruptedDiag.diagnostics[0].code, DIAGNOSTIC_CODES.INVALID_SOURCE);
});

test('PR #2573 / #2581 unresolved reason strings are accepted and preserved cleanly without breaking reflection loading', () => {
  const reasons = [
    'dynamic_offset_unbounded',
    'unsupported_salu_op',
    'desc_phi_divergent',
    'indirect_smem_ptr',
    'untraced_vgpr_desc',
    'dynamic_cbv_stride',
    'sgpr_from_valu_readfirstlane',
  ];

  const bindings = reasons.map((reason, idx) => ({
    group: 0,
    binding: idx,
    kind: idx % 3 === 0 ? 'texture' : idx % 3 === 1 ? 'read_only_storage' : 'sampler',
    source: { unresolved: reason },
  }));
  bindings.push({
    group: 0,
    binding: reasons.length,
    kind: 'uniform',
    source: { unresolved: true },
  });

  const parsed = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x0000000000002581': {
        stage: 'fragment',
        bindings,
      },
    },
  });

  const st = parsed.getStage(0x2581n);
  assert.ok(st);
  assert.equal(parsed.unresolvedBindings, reasons.length + 1);
  for (let i = 0; i < reasons.length; i += 1) {
    assert.deepEqual(st.bindings[i].source, {
      kind: 'unresolved',
      unresolved: true,
      reason: reasons[i],
    });
  }
  assert.deepEqual(st.bindings[reasons.length].source, {
    kind: 'unresolved',
    unresolved: true,
    reason: null,
  });

  // Diagnostics accept all read-only unresolved bindings cleanly
  const diag = diagnoseStageBindings(st, { parameters: [] });
  assert.equal(diag.ok, true);
  assert.equal(diag.summary.unresolvedBindings, reasons.length + 1);

  // Writable storage / storage_texture with a reason string must still be rejected
  assert.throws(
    () =>
      parseStageReflectionSidecar({
        schema: 'playgta6-stage-reflection',
        version: 3,
        stages: {
          '0x0000000000002582': {
            stage: 'compute',
            bindings: [
              {
                group: 0,
                binding: 0,
                kind: 'storage',
                source: { unresolved: 'dynamic_offset_unbounded' },
              },
            ],
          },
        },
      }),
    (err) => err instanceof ManifestValidationError && /cannot have an unresolved source/.test(err.message)
  );
});

test('zero JSON.stringify / Object.keys / Object.entries on valid index_offset parse and diagnose paths', () => {
  const sidecarObj = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000b620': {
        stage: 'compute',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 8, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: {
              lane_indexed_resource_heap: {
                max_count: 4,
                shift: 5,
                stride: 32,
                window_base: {
                  cbv: { user_sgpr: 4, table_byte_offset: 672 },
                  byte_offset: 52,
                  index_offset: { user_sgpr: 8, stride: 336 },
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
      { type: 'table', ranges: [{ type: 'cbv', count: 32, base_register: 0, space: 0 }] },
      { type: 'cbv', shader_register: 0, register_space: 1 },
      { type: 'constants', num_32bit_values: 8, shader_register: 1, register_space: 1 },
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

  try {
    const parsed = parseStageReflectionSidecar(sidecarObj);
    const st = parsed.getStageByHashFast(0xb620n, 'compute');
    const diag = diagnoseStageBindings(st, rs, { bindingArrays: true });
    assert.equal(diag.ok, true);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0, 'valid index_offset parse/diagnose must not call JSON.stringify');
  assert.equal(keysCalls, 0, 'valid index_offset parse/diagnose must not call Object.keys');
  assert.equal(entriesCalls, 0, 'valid index_offset parse/diagnose must not call Object.entries');
});

test('classic Web Worker VM (vm.runInNewContext) and Node CommonJS dual compatibility for index_offset', () => {
  assert.strictEqual(globalThis.PlayGta6ReflectionParser, reflectionParser);
  assert.strictEqual(globalThis.PlayGta6ReflectionLoader, reflectionLoader);
  assert.strictEqual(reflectionLoader.parseBindingSource, reflectionParser.parseBindingSource);
  assert.strictEqual(
    reflectionLoader.parseStageReflectionSidecar,
    reflectionParser.parseStageReflectionSidecar
  );

  const imported = [];
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    TextEncoder,
    TextDecoder,
    Uint32Array,
    Uint8Array,
    Int32Array,
    BigInt,
    Map,
    Set,
    WeakSet,
    Symbol,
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
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const resolved = path.resolve(workersDir, rel);
      const code = fs.readFileSync(resolved, 'utf8');
      vm.runInContext(code, sandbox, { filename: resolved });
    }
  };

  const loaderPath = path.join(workersDir, 'reflection_loader.js');
  const loaderCode = fs.readFileSync(loaderPath, 'utf8');
  vm.runInNewContext(loaderCode, sandbox, { filename: loaderPath });

  assert.deepEqual(imported, ['./reflection_parser.js', './reflection_layout_builder.js']);
  assert.ok(sandbox.PlayGta6ReflectionParser);
  assert.ok(sandbox.PlayGta6ReflectionLoader);

  const vmParsed = sandbox.PlayGta6ReflectionLoader.parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000b699': {
        stage: 'compute',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'storage',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 4, table_byte_offset: 672 },
                byte_offset: 48,
                shift: 5,
                stride: 32,
                index_offset: { user_sgpr: 7, stride: 336 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: { unresolved: 'dynamic_offset_unbounded' },
          },
        ],
      },
    },
  });

  const vmStage = vmParsed.getStage(0xb699n);
  assert.equal(vmStage.bindings[0].source.indexOffset.userSgpr, 7);
  assert.equal(vmStage.bindings[0].source.indexOffset.stride, 336);
  assert.equal(vmStage.bindings[0].source.index_offset.user_sgpr, 7);
  assert.equal(vmStage.bindings[1].source.reason, 'dynamic_offset_unbounded');

  // Invalid index_offset also throws cleanly inside classic Worker VM
  assert.throws(
    () =>
      sandbox.PlayGta6ReflectionLoader.parseBindingSource({
        cbv_indexed_resource_heap: {
          cbv: { user_sgpr: 4, root_descriptor: true },
          byte_offset: 0,
          shift: 5,
          index_offset: { user_sgpr: 7, stride: 6 },
        },
      }),
    /index_offset\.stride/
  );
});
