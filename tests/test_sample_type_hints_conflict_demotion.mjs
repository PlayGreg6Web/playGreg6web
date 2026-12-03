import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHints = require('../web/workers/sample_type_hints.js');

const {
  SAMPLE_TYPE_HINTS_VERSION,
  MAX_NON_INTEGER_SLOTS,
  MAX_PIPELINES_PER_LAYOUT,
  SampleTypeHintsRecorder,
  createSampleTypeHints,
} = sampleTypeHints;

const H_LIGHT = '0x1111222233334444';
const H_TAA = '0x5555666677778888';
const H_VS = '0xaaaa0000aaaa0001';
const H_FS = '0xbbbb0000bbbb0002';

test('note followed by noteNonInteger immediately demotes poisoned hint and blocks future re-recording', () => {
  const rec = createSampleTypeHints();
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 2, 'rg32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 3, 'r32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 4, 'r32sint'), true);
  assert.equal(rec.size, 3);
  assert.equal(rec.count(), 3);

  // HDR/G-buffer float/depth formats demote binding 3 cleanly while keeping bindings 2 and 4 in order.
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 3, 'rgba16float'), true);
  assert.equal(rec.size, 2);
  assert.equal(rec.count(), 2);
  assert.deepEqual(rec.toArray(), [
    { hash: H_LIGHT, stage: 'compute', group: 0, binding: 2, sample_type: 'uint', format: 'rg32uint' },
    { hash: H_LIGHT, stage: 'compute', group: 0, binding: 4, sample_type: 'sint', format: 'r32sint' },
  ]);

  // Repeat non-integer observation on already-known slot is a steady-state no-op.
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 3, 'rgba8unorm'), false);
  assert.equal(rec.getNonIntegerSlots().length, 1);

  // Future integer observations on demoted slot are permanently blocked.
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 3, 'r32uint'), false);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 3, 'r32sint'), false);
  assert.equal(rec.size, 2);

  // Demote remaining formats (rg11b10ufloat, depth32float, r32float, default empty format).
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 2, 'rg11b10ufloat'), true);
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 4, 'depth32float'), true);
  assert.equal(rec.noteNonInteger(H_TAA, 'fragment', 0, 129, 'r32float'), true);
  assert.equal(rec.noteNonInteger(H_TAA, 'fragment', 0, 130), true);
  assert.equal(rec.size, 0);

  const summary = rec.getConflictSummary();
  assert.equal(summary.demotedCount, 3);
  assert.equal(summary.blockedCount, 2);
  assert.equal(summary.nonIntegerCount, 5);
  assert.equal(summary.truncated, false);
});

test('noteNonInteger before note prevents poisoned hint from ever being recorded without affecting sibling slots', () => {
  const rec = createSampleTypeHints();
  assert.equal(rec.noteNonInteger(H_TAA, 'compute', 0, 7, 'rgba8unorm'), true);
  // Blocked on exact (hash, stage, group, binding).
  assert.equal(rec.note(H_TAA, 'compute', 0, 7, 'r32uint'), false);
  assert.equal(rec.size, 0);

  // Different binding, group, stage, or hash remain recordable.
  assert.equal(rec.note(H_TAA, 'compute', 0, 8, 'r32uint'), true);
  assert.equal(rec.note(H_TAA, 'compute', 1, 7, 'r32uint'), true);
  assert.equal(rec.note(H_TAA, 'fragment', 0, 7, 'r32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 7, 'r32uint'), true);
  assert.equal(rec.size, 4);
  assert.equal(rec.getConflictSummary().blockedCount, 1);
  assert.equal(rec.getConflictSummary().demotedCount, 0);
});

test('noteNonInteger ignores integer formats and invalid inputs', () => {
  const rec = createSampleTypeHints();
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 1, 'r32uint'), true);

  for (const intFmt of ['r32uint', 'rg32uint', 'rgba8sint', 'stencil8', 'RG32UINT']) {
    assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 1, intFmt), false);
  }
  assert.equal(rec.noteNonInteger('0x0', 'compute', 0, 1, 'rgba8unorm'), false);
  assert.equal(rec.noteNonInteger(H_LIGHT, 'mesh', 0, 1, 'rgba8unorm'), false);
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', -1, 1, 'rgba8unorm'), false);
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, -1, 'rgba8unorm'), false);

  assert.equal(rec.size, 1);
  assert.equal(rec.getNonIntegerSlots().length, 0);
});

test('noteNonIntegerFromBindGroup mirrors render/compute slot routing, demotes even at maxHints, and skips steady-state repeats', () => {
  const rec = new SampleTypeHintsRecorder({ maxHints: 3 });
  assert.equal(rec.note(H_VS, 'vertex', 0, 5, 'r32uint'), true);
  assert.equal(rec.note(H_FS, 'fragment', 0, 130, 'rg32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 9, 'r32sint'), true);
  assert.equal(rec.size, 3); // At maxHints!

  // Null/empty fast path returns 0.
  assert.equal(rec.noteNonIntegerFromBindGroup(null, 0, { isCompute: true, csHash: H_LIGHT }), 0);
  assert.equal(rec.noteNonIntegerFromBindGroup([], 0, { isCompute: true, csHash: H_LIGHT }), 0);

  // Render group 0: binding 5 -> VS only, binding 130 -> FS only; integer entry at binding 131 skipped.
  const renderBindings = [
    { binding: 5, format: 'rgba16float', sampleType: 'float' },
    { binding: 130, format: 'depth32float', sampleType: 'depth' },
    { binding: 131, format: 'rg32uint', sampleType: 'uint' },
    { binding: 132, sampleType: 'sint' },
  ];
  const renderStage = { isCompute: false, vsHash: H_VS, fsHash: H_FS };
  assert.equal(rec.noteNonIntegerFromBindGroup(renderBindings, 0, renderStage), 2);
  // Steady-state repeat returns 0.
  assert.equal(rec.noteNonIntegerFromBindGroup(renderBindings, 0, renderStage), 0);

  // Compute demotes binding 9 even though recorder started at maxHints.
  assert.equal(
    rec.noteNonIntegerFromBindGroup(
      [
        { binding: 9, format: 'r32float' },
        { binding: 10, format: 'r32uint' },
      ],
      0,
      { isCompute: true, csHash: H_LIGHT }
    ),
    1
  );
  assert.equal(rec.size, 0);
  assert.equal(rec.getConflictSummary().demotedCount, 3);
  assert.deepEqual(rec.getNonIntegerSlots(), [
    { hash: H_VS, stage: 'vertex', group: 0, binding: 5, format: 'rgba16float' },
    { hash: H_FS, stage: 'fragment', group: 0, binding: 130, format: 'depth32float' },
    { hash: H_LIGHT, stage: 'compute', group: 0, binding: 9, format: 'r32float' },
  ]);
});

test('noteBindGroupLayoutNonInteger demotes existing pipeline hints and blocks future pipelines on shared BGL', () => {
  const rec = createSampleTypeHints();
  const cs1 = '0x0000000000000101';
  const cs2 = '0x0000000000000102';

  // cs1 registers on BGL 7 and receives an integer dummy at binding 4 and binding 8.
  rec.notePipelineLayout([7], { isCompute: true, csHash: cs1 });
  assert.equal(
    rec.noteBindGroupLayout(7, [
      { binding: 4, format: 'r32uint', sampleType: 'uint' },
      { binding: 8, format: 'rg32uint', sampleType: 'uint' },
    ]),
    2
  );
  assert.equal(rec.size, 2);

  // Later, a bind group on BGL 7 binds an HDR float texture at binding 4 -> demotes cs1 binding 4 immediately.
  assert.equal(
    rec.noteBindGroupLayoutNonInteger(7, [
      { binding: 4, format: 'rgba16float' },
      { binding: 8, format: 'rg32uint', sampleType: 'uint' }, // integer -> ignored
    ]),
    1
  );
  // Steady-state repeat returns 0.
  assert.equal(rec.noteBindGroupLayoutNonInteger(7, [{ binding: 4, format: 'rgba8unorm' }]), 0);
  assert.deepEqual(rec.toArray(), [
    { hash: cs1, stage: 'compute', group: 0, binding: 8, sample_type: 'uint', format: 'rg32uint' },
  ]);

  // cs2 registers later on the same BGL 7: binding 4 must NOT be poisoned, while binding 8 is recorded.
  assert.equal(rec.notePipelineLayout([7], { isCompute: true, csHash: cs2 }), 1);
  assert.deepEqual(rec.toArray(), [
    { hash: cs1, stage: 'compute', group: 0, binding: 8, sample_type: 'uint', format: 'rg32uint' },
    { hash: cs2, stage: 'compute', group: 0, binding: 8, sample_type: 'uint', format: 'rg32uint' },
  ]);
  assert.equal(rec.getNonIntegerSlots().length, 2);
});

test('notePipelineLayout records >64 compute pipelines (100 pipelines, bounded at MAX_PIPELINES_PER_LAYOUT = 512) on a shared BGL', () => {
  assert.equal(MAX_PIPELINES_PER_LAYOUT, 512);
  const rec = createSampleTypeHints();
  const sharedBgl = 42;

  // Register 100 distinct compute pipelines sharing the same root-signature BGL.
  for (let i = 1; i <= 100; i += 1) {
    const hash = `0x${i.toString(16).padStart(16, '0')}`;
    rec.notePipelineLayout([sharedBgl], { isCompute: true, csHash: hash });
  }
  assert.equal(
    rec.noteBindGroupLayout(sharedBgl, [
      { binding: 6, format: 'r32uint', sampleType: 'uint' },
      { binding: 7, format: 'rg32uint', sampleType: 'uint' },
    ]),
    200
  );
  assert.equal(rec.size, 200);

  // Demoting binding 6 on sharedBgl demotes all 100 pipelines!
  assert.equal(rec.noteBindGroupLayoutNonInteger(sharedBgl, [{ binding: 6, format: 'rgba16float' }]), 100);
  assert.equal(rec.size, 100);
  assert.equal(rec.getConflictSummary().demotedCount, 100);

  // Verify strict upper bound at MAX_PIPELINES_PER_LAYOUT (512).
  const capped = createSampleTypeHints();
  const bgl2 = 99;
  for (let i = 1; i <= MAX_PIPELINES_PER_LAYOUT + 40; i += 1) {
    const hash = `0x${(0x1000 + i).toString(16).padStart(16, '0')}`;
    capped.notePipelineLayout([bgl2], { isCompute: true, csHash: hash });
  }
  assert.equal(
    capped.noteBindGroupLayout(bgl2, [{ binding: 1, format: 'r32uint', sampleType: 'uint' }]),
    MAX_PIPELINES_PER_LAYOUT
  );
  assert.equal(capped.size, MAX_PIPELINES_PER_LAYOUT);
});

test('maxNonIntegerSlots bounds memory while still demoting existing hints, and toJSON/toJson/reset work cleanly', () => {
  const rec = new SampleTypeHintsRecorder({ maxNonIntegerSlots: 2 });
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 1, 'r32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 2, 'r32uint'), true);
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 3, 'r32uint'), true);

  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 1, 'rgba8unorm'), true);
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 2, 'rgba16float'), true);
  // Even at maxNonIntegerSlots cap, binding 3's poisoned hint is still demoted!
  assert.equal(rec.noteNonInteger(H_LIGHT, 'compute', 0, 3, 'depth32float'), true);
  assert.equal(rec.size, 0);
  assert.equal(rec.getNonIntegerSlots().length, 2);
  assert.equal(rec.getConflictSummary().truncated, true);
  assert.equal(rec.getConflictSummary().demotedCount, 3);

  // toJSON(), toDocument(), and toJson() serialize nonIntegerSlots cleanly.
  const fromToJSON = rec.toJSON();
  assert.equal(fromToJSON.version, SAMPLE_TYPE_HINTS_VERSION);
  assert.deepEqual(fromToJSON.hints, []);
  assert.equal(fromToJSON.nonIntegerSlots.length, 2);
  assert.deepEqual(JSON.parse(JSON.stringify(rec)), fromToJSON);
  assert.deepEqual(JSON.parse(rec.toJson()), fromToJSON);

  // reset() clears everything including conflict tracking state.
  rec.reset();
  assert.equal(rec.size, 0);
  assert.equal(rec.getNonIntegerSlots().length, 0);
  assert.deepEqual(rec.getConflictSummary(), {
    nonIntegerCount: 0,
    demotedCount: 0,
    blockedCount: 0,
    maxNonIntegerSlots: 2,
    truncated: false,
  });
  assert.equal(rec.toJson(), '{"version": 1, "hints": []}\n');
  // Previously blocked slot can now be recorded after reset().
  assert.equal(rec.note(H_LIGHT, 'compute', 0, 1, 'r32uint'), true);
});

test('UMD classic Web Worker exposes conflict demotion API and updated constants', () => {
  const src = fs.readFileSync(
    path.resolve(process.cwd(), 'web/workers/sample_type_hints.js'),
    'utf8'
  );
  const sandbox = {};
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'sample_type_hints.js' });

  const mod = sandbox.PlayGta6SampleTypeHints;
  assert.equal(mod.MAX_PIPELINES_PER_LAYOUT, 512);
  assert.equal(mod.MAX_NON_INTEGER_SLOTS, MAX_NON_INTEGER_SLOTS);
  const rec = mod.createSampleTypeHints();
  assert.equal(typeof rec.noteNonInteger, 'function');
  assert.equal(typeof rec.noteNonIntegerFromBindGroup, 'function');
  assert.equal(typeof rec.noteBindGroupLayoutNonInteger, 'function');
  assert.equal(typeof rec.getNonIntegerSlots, 'function');
  assert.equal(typeof rec.getConflictSummary, 'function');
  assert.equal(typeof rec.toJSON, 'function');
  assert.equal(typeof rec.reset, 'function');
});
