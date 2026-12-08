import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const parser = require('../web/workers/reflection_parser.js');
const builder = require('../web/workers/reflection_layout_builder.js');

test('#3378 parseRoPackLayout preserves and validates contiguous direct alternate bindings', () => {
  const parsed = parser.parseRoPackLayout({
    group: 3,
    binding: 5,
    entries: [
      { slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, root_descriptor: true } },
      { slot: 1, kind: 'uniform', min_binding_size_bytes: 64, source: { user_sgpr: 10, root_descriptor: true } },
    ],
    direct: [40, 41],
  });
  assert.deepEqual([...parsed.direct], [40, 41]);
  assert.ok(Object.isFrozen(parsed.direct));

  const withoutDirect = parser.parseRoPackLayout({
    group: 3,
    binding: 5,
    entries: [{ slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, root_descriptor: true } }],
  });
  assert.deepEqual([...withoutDirect.direct], []);

  // Reject non-contiguous direct bindings and count exceeding entries.length
  assert.throws(
    () =>
      parser.parseRoPackLayout({
        group: 3,
        binding: 5,
        entries: [{ slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, root_descriptor: true } }],
        direct: [41],
      }),
    /contiguous 40/
  );
  assert.throws(
    () =>
      parser.parseRoPackLayout({
        group: 3,
        binding: 5,
        entries: [{ slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, root_descriptor: true } }],
        direct: [40, 41],
      }),
    /exceeds max/
  );
});

test('#3378 reflection_layout_builder synthesizes ro_pack.direct @group(3) @binding(40+j) entries', () => {
  const refl = {
    stage: 'compute',
    entryPoint: 'cs_main',
    bindings: [],
    roPack: parser.parseRoPackLayout({
      group: 3,
      binding: 5,
      entries: [
        { slot: 0, kind: 'read_only_storage', source: { user_sgpr: 8, root_descriptor: true } },
        { slot: 1, kind: 'read_only_storage', source: { user_sgpr: 10, root_descriptor: true } },
      ],
      direct: [40, 41],
    }),
  };
  const layouts = builder.buildBindGroupLayoutDescriptors([refl]);
  assert.ok(layouts.length >= 4);
  const g3 = layouts[3].entries;
  assert.deepEqual(
    g3.map((e) => [e.binding, e.buffer?.type]),
    [
      [5, 'read-only-storage'],
      [40, 'read-only-storage'],
      [41, 'read-only-storage'],
    ]
  );
});
