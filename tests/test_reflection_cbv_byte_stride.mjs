import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const reflectionParser = require('../web/workers/reflection_parser.js');
const reflectionLoader = require('../web/workers/reflection_loader.js');

const {
  ManifestValidationError,
  DIAGNOSTIC_CODES,
  isValidCbvIndexStride,
  formatBindingSourceKey,
  parseBindingSource,
  parseStageReflectionSidecar,
  diagnoseStageBindings,
  ReflectionRegistry,
} = reflectionLoader;

test('isValidCbvIndexStride accepts 1 and positive multiples of 4, rejects 0/2/3/5/6/7 and non-uint32 values', () => {
  assert.strictEqual(isValidCbvIndexStride, reflectionParser.isValidCbvIndexStride);
  for (const valid of [1, 4, 8, 12, 16, 32, 336, 0xfffffffc]) {
    assert.equal(isValidCbvIndexStride(valid), true, `expected stride ${valid} to be valid`);
  }
  for (const invalid of [0, 2, 3, 5, 6, 7, 9, 10, 11, 338, -1, -4, 1.5, NaN, Infinity, '1', null, undefined, 0x100000000]) {
    assert.equal(isValidCbvIndexStride(invalid), false, `expected stride ${String(invalid)} to be invalid`);
  }
});

test('parseBindingSource and parseStageReflectionSidecar accept stride: 1 across cbv_indexed and lane_indexed sources', () => {
  const cbvRes = parseBindingSource(
    {
      cbv_indexed_resource_heap: {
        cbv: { user_sgpr: 8, table_byte_offset: 0 },
        byte_offset: 16,
        shift: 5,
        index_offset: { user_sgpr: 14, stride: 1 },
      },
    },
    'test.cbvRes'
  );
  assert.equal(cbvRes.kind, 'cbv_indexed_resource_heap');
  assert.deepEqual(cbvRes.indexOffset, { userSgpr: 14, user_sgpr: 14, stride: 1 });
  assert.strictEqual(cbvRes.index_offset, cbvRes.indexOffset);

  const cbvSmp = parseBindingSource(
    {
      cbv_indexed_sampler_heap: {
        cbv: { user_sgpr: 10, root_descriptor: true },
        byte_offset: 0,
        shift: 4,
        index_offset: { user_sgpr: 15, stride: 1 },
      },
    },
    'test.cbvSmp'
  );
  assert.equal(cbvSmp.kind, 'cbv_indexed_sampler_heap');
  assert.deepEqual(cbvSmp.indexOffset, { userSgpr: 15, user_sgpr: 15, stride: 1 });

  const laneRes = parseBindingSource(
    {
      lane_indexed_resource_heap: {
        max_count: 8,
        shift: 5,
        window_base: {
          cbv: { user_sgpr: 8, table_byte_offset: 32 },
          byte_offset: 4,
          index_offset: { user_sgpr: 14, stride: 1 },
        },
      },
    },
    'test.laneRes'
  );
  assert.equal(laneRes.kind, 'lane_indexed_resource_heap');
  assert.equal(laneRes.hasWindowBase, true);
  assert.deepEqual(laneRes.windowBase.indexOffset, { userSgpr: 14, user_sgpr: 14, stride: 1 });

  const laneSmp = parseBindingSource(
    {
      lane_indexed_sampler_heap: {
        max_count: 4,
        shift: 4,
        window_base: {
          cbv: { user_sgpr: 10, root_descriptor: true },
          byte_offset: 12,
          index_offset: { user_sgpr: 14, stride: 1 },
        },
      },
    },
    'test.laneSmp'
  );
  assert.equal(laneSmp.kind, 'lane_indexed_sampler_heap');
  assert.deepEqual(laneSmp.windowBase.indexOffset, { userSgpr: 14, user_sgpr: 14, stride: 1 });

  // Sidecar interning: identical stride: 1 sources deduplicate; stride: 1 vs stride: 4 vs omitted stay distinct.
  const sidecarDoc = {
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000c101': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
                index_offset: { user_sgpr: 14, stride: 1 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 20,
                shift: 4,
                index_offset: { user_sgpr: 14, stride: 1 },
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
                window_base: {
                  cbv: { user_sgpr: 8, table_byte_offset: 0 },
                  byte_offset: 24,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
        ],
      },
      '0x000000000000c102': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
                index_offset: { user_sgpr: 14, stride: 1 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
                index_offset: { user_sgpr: 14, stride: 4 },
              },
            },
          },
          {
            group: 0,
            binding: 2,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
              },
            },
          },
        ],
      },
    },
  };
  const sidecar = parseStageReflectionSidecar(sidecarDoc);

  const s1 = sidecar.getStage(0xc101n);
  const s2 = sidecar.getStage(0xc102n);
  assert.ok(s1 && s2);
  assert.strictEqual(s1.bindings[0].source, s2.bindings[0].source);
  assert.equal(Object.isFrozen(s1.bindings[0].source.indexOffset), true);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[1].source);
  assert.notStrictEqual(s1.bindings[0].source, s2.bindings[2].source);
  assert.equal(s1.bindings[0].source.indexOffset.stride, 1);
  assert.equal(s2.bindings[1].source.indexOffset.stride, 4);
  assert.equal(s2.bindings[2].source.indexOffset, undefined);

  const registry = new ReflectionRegistry();
  registry.loadManifest(sidecarDoc);
  const regStage = registry.getStageByHashFast(0xc101n, 'pixel');
  assert.ok(regStage);
  assert.deepEqual(regStage.bindings[0].source.indexOffset, {
    userSgpr: 14,
    user_sgpr: 14,
    stride: 1,
  });
});

test('rejects invalid index_offset.stride values (0, 2, 3, 5, 6, 7) across all CBV & lane heap kinds', () => {
  const invalidStrides = [0, 2, 3, 5, 6, 7, 9, -1, 1.5, '1', 0x100000000];
  for (const stride of invalidStrides) {
    const idxOff = { user_sgpr: 14, stride };
    for (const kind of ['cbv_indexed_resource_heap', 'cbv_indexed_sampler_heap']) {
      assert.throws(
        () =>
          parseBindingSource(
            {
              [kind]: {
                cbv: { user_sgpr: 8, root_descriptor: true },
                byte_offset: 0,
                shift: 5,
                index_offset: idxOff,
              },
            },
            `test.${kind}`
          ),
        (err) => err instanceof ManifestValidationError && /index_offset\.stride/.test(err.message),
        `expected ${kind} stride=${String(stride)} to fail`
      );
    }
    for (const kind of ['lane_indexed_resource_heap', 'lane_indexed_sampler_heap']) {
      assert.throws(
        () =>
          parseBindingSource(
            {
              [kind]: {
                max_count: 4,
                shift: 5,
                window_base: {
                  cbv: { user_sgpr: 8, root_descriptor: true },
                  byte_offset: 0,
                  index_offset: idxOff,
                },
              },
            },
            `test.${kind}`
          ),
        (err) => err instanceof ManifestValidationError && /index_offset\.stride/.test(err.message),
        `expected ${kind}.window_base stride=${String(stride)} to fail`
      );
    }
  }
});

test('formatBindingSourceKey formats stride: 1 as + (sN & ~3) matching stage_reflection.cpp', () => {
  const cbvTex = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 8, table_byte_offset: 0 },
      byte_offset: 16,
      shift: 5,
      index_offset: { user_sgpr: 14, stride: 1 },
    },
  });
  assert.equal(
    formatBindingSourceKey(0, 2, cbvTex),
    '@group(0) @binding(2) <- resource heap[cb(table + 0 at s8)[16 + (s14 & ~3)] << 5]'
  );

  const cbvSmp = parseBindingSource({
    cbv_indexed_sampler_heap: {
      cbv: { user_sgpr: 10, root_descriptor: true },
      byte_offset: 0,
      shift: 4,
      index_offset: { user_sgpr: 15, stride: 1 },
    },
  });
  assert.equal(
    formatBindingSourceKey(1, 0, cbvSmp),
    '@group(1) @binding(0) <- sampler heap[cb(root CBV at s10)[0 + (s15 & ~3)] << 4]'
  );

  const laneTex = parseBindingSource({
    lane_indexed_resource_heap: {
      max_count: 8,
      shift: 5,
      window_base: {
        cbv: { user_sgpr: 8, table_byte_offset: 32 },
        byte_offset: 4,
        index_offset: { user_sgpr: 14, stride: 1 },
      },
    },
  });
  assert.equal(
    formatBindingSourceKey(0, 3, laneTex),
    '@group(0) @binding(3) <- resource heap[(cb(table + 32 at s8)[4 + (s14 & ~3)] + lane) << 5] x 8'
  );

  const cbvStruct = parseBindingSource({
    cbv_indexed_resource_heap: {
      cbv: { user_sgpr: 8, table_byte_offset: 0 },
      byte_offset: 16,
      shift: 5,
      index_offset: { user_sgpr: 14, stride: 336 },
    },
  });
  assert.equal(
    formatBindingSourceKey(0, 4, cbvStruct),
    '@group(0) @binding(4) <- resource heap[cb(table + 0 at s8)[16 + s14 * 336] << 5]'
  );
});

test('diagnoseStageBindings resolves stride: 1, rejects non-constant SGPRs with formatted key, and rejects invalid pre-normalized strides', () => {
  const rootSig = {
    parameters: [
      { type: 'table', ranges: [{ type: 'cbv', count: 4 }] }, // s8
      { type: 'cbv', shader_register: 1 }, // s9..s10
      { type: 'constants', num_32bit_values: 6 }, // s11..s16
    ],
  };

  const sidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000c201': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
                index_offset: { user_sgpr: 14, stride: 1 },
              },
            },
          },
          {
            group: 0,
            binding: 1,
            kind: 'sampler',
            source: {
              cbv_indexed_sampler_heap: {
                cbv: { user_sgpr: 9, root_descriptor: true },
                byte_offset: 0,
                shift: 4,
                index_offset: { user_sgpr: 15, stride: 1 },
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
                  cbv: { user_sgpr: 8, table_byte_offset: 0 },
                  byte_offset: 8,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          },
        ],
      },
    },
  });

  const okDiag = diagnoseStageBindings(sidecar.getStage(0xc201n), rootSig, { bindingArrays: true });
  assert.equal(okDiag.ok, true);
  assert.equal(okDiag.diagnostics.length, 0);
  assert.equal(okDiag.resolvedBindings.length, 3);
  assert.deepEqual(okDiag.resolvedBindings[0].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 3,
    userSgpr: 14,
    user_sgpr: 14,
    stride: 1,
  });
  assert.deepEqual(okDiag.resolvedBindings[1].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 4,
    userSgpr: 15,
    user_sgpr: 15,
    stride: 1,
  });
  assert.deepEqual(okDiag.resolvedBindings[2].heap.indexOffset, {
    parameterIndex: 2,
    dwordOffset: 3,
    userSgpr: 14,
    user_sgpr: 14,
    stride: 1,
  });

  // index_offset SGPR pointing to root CBV (s9) instead of root constants must fail with `+ (s9 & ~3)` key.
  const badSgprSidecar = parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000c202': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 12,
                shift: 5,
                index_offset: { user_sgpr: 9, stride: 1 },
              },
            },
          },
        ],
      },
    },
  });
  const badSgprDiag = diagnoseStageBindings(badSgprSidecar.getStage(0xc202n), rootSig);
  assert.equal(badSgprDiag.ok, false);
  assert.equal(badSgprDiag.diagnostics[0].code, DIAGNOSTIC_CODES.HEAP_INDEX_NOT_ROOT_CONSTANT);
  assert.ok(
    badSgprDiag.diagnostics[0].message.includes('[12 + (s9 & ~3)]'),
    `expected diagnostic key to format stride=1 as (s9 & ~3), got: ${badSgprDiag.diagnostics[0].message}`
  );

  // Pre-normalized source with invalid stride (e.g. 2 or 3 or 5) must NOT bypass isNormalizedIndexOffset.
  for (const badStride of [0, 2, 3, 5, 6, 7]) {
    const forgedStage = {
      stage: 'pixel',
      bindings: [
        {
          group: 0,
          binding: 0,
          kind: 'texture',
          source: {
            kind: 'cbv_indexed_resource_heap',
            cbv: { kind: 'table', userSgpr: 8, tableByteOffset: 0 },
            userSgpr: 8,
            byteOffset: 0,
            bitOffset: 0,
            mask: 0xffffffff,
            shift: 5,
            stride: 32,
            indexOffset: { userSgpr: 14, stride: badStride },
          },
        },
      ],
    };
    const diag = diagnoseStageBindings(forgedStage, rootSig);
    assert.equal(diag.ok, false);
    assert.equal(diag.diagnostics[0].code, DIAGNOSTIC_CODES.INVALID_SOURCE);
  }
});

test('zero JSON.stringify / Object.keys / Object.entries on valid stride: 1 parse & diagnose hot paths', () => {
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

  try {
    const parsed = parseStageReflectionSidecar({
      schema: 'playgta6-stage-reflection',
      version: 3,
      stages: {
        '0x000000000000c301': {
          stage: 'pixel',
          bindings: [
            {
              group: 0,
              binding: 0,
              kind: 'texture',
              source: {
                cbv_indexed_resource_heap: {
                  cbv: { user_sgpr: 8, table_byte_offset: 0 },
                  byte_offset: 16,
                  shift: 5,
                  index_offset: { user_sgpr: 14, stride: 1 },
                },
              },
            },
          ],
        },
      },
    });
    const diag = diagnoseStageBindings(parsed.getStage(0xc301n), {
      parameters: [
        { type: 'table', ranges: [{ type: 'cbv', count: 2 }] }, // s8
        { type: 'constants', num_32bit_values: 8 }, // s9..s16
      ],
    });
    assert.equal(diag.ok, true);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(stringifyCalls, 0);
  assert.equal(keysCalls, 0);
  assert.equal(entriesCalls, 0);
});

test('classic Web Worker VM (importScripts) and Node CommonJS dual compatibility for stride: 1', () => {
  assert.strictEqual(globalThis.PlayGta6ReflectionParser, reflectionParser);
  assert.strictEqual(globalThis.PlayGta6ReflectionLoader, reflectionLoader);

  const workersDir = path.resolve(process.cwd(), 'web', 'workers');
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

  vm.runInContext(parserSrc, ctx, { filename: 'reflection_parser.js' });
  vm.runInContext(layoutSrc, ctx, { filename: 'reflection_layout_builder.js' });
  vm.runInContext(loaderSrc, ctx, { filename: 'reflection_loader.js' });

  assert.ok(sandbox.PlayGta6ReflectionParser);
  assert.ok(sandbox.PlayGta6ReflectionLoader);
  assert.equal(sandbox.PlayGta6ReflectionLoader.isValidCbvIndexStride(1), true);
  assert.equal(sandbox.PlayGta6ReflectionLoader.isValidCbvIndexStride(2), false);

  const vmParsed = sandbox.PlayGta6ReflectionLoader.parseStageReflectionSidecar({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      '0x000000000000c401': {
        stage: 'pixel',
        bindings: [
          {
            group: 0,
            binding: 0,
            kind: 'texture',
            source: {
              cbv_indexed_resource_heap: {
                cbv: { user_sgpr: 8, table_byte_offset: 0 },
                byte_offset: 16,
                shift: 5,
                index_offset: { user_sgpr: 14, stride: 1 },
              },
            },
          },
        ],
      },
    },
  });
  const vmStage = vmParsed.getStage(0xc401n);
  assert.equal(vmStage.bindings[0].source.indexOffset.stride, 1);
  assert.equal(
    sandbox.PlayGta6ReflectionLoader.formatBindingSourceKey(0, 0, vmStage.bindings[0].source),
    '@group(0) @binding(0) <- resource heap[cb(table + 0 at s8)[16 + (s14 & ~3)] << 5]'
  );

  assert.throws(
    () =>
      sandbox.PlayGta6ReflectionLoader.parseBindingSource({
        cbv_indexed_resource_heap: {
          cbv: { user_sgpr: 8, root_descriptor: true },
          byte_offset: 0,
          shift: 5,
          index_offset: { user_sgpr: 14, stride: 2 },
        },
      }),
    /index_offset\.stride/
  );
});
