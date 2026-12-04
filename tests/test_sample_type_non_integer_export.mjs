import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const diagnosticsSummary = require('../web/workers/wgpu_diagnostics_summary.js');
const loaderFaultDiag = require('../web/workers/loader_fault_diagnostics.js');
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const telemetrySnapshotMod = require('../web/workers/wgpu_telemetry_snapshot.js');
const loader = require('../web/loader.js');

const { extractFullRenderStateStats, MAX_NON_INTEGER_SLOTS } = diagnosticsSummary;
const { sanitizeRenderStateStats } = loaderFaultDiag;
const { createSampleTypeHints } = sampleTypeHintsMod;
const { buildGpuTelemetrySnapshot } = telemetrySnapshotMod;

const H_CS_A = '0x1111222233334444';
const H_FS_B = '0xaaaa000000001234';
const H_VS_C = '0x00000000deadbeef';

test('extractFullRenderStateStats forwards sanitized, copy-safe sampleTypeHintsConflictSummary and nonIntegerSlots', () => {
  const srcConflict = {
    nonIntegerCount: 599,
    demotedCount: 12,
    blockedCount: 3,
    maxNonIntegerSlots: 16384,
    truncated: false,
    leakedHostPath: 'C:\\Users\\alice\\secret.bin',
  };
  const srcSlots = [
    { hash: H_CS_A, stage: 'compute', group: 0, binding: 4, format: 'RGBA16FLOAT', extra: 'drop' },
    { hash: 'wgpk:fragment:0xaaaa000000001234', stage: 'fs', group: 0, binding: 129, format: 'bc7-rgba-unorm' },
    { hash: '0xdeadbeef', stage: 'VS', group: 1, binding: 2, format: 'depth24plus-stencil8' },
    { hash: '0x00000000000000aa', stage: '', group: 0, binding: 7, format: 'C:\\Users\\alice\\bad.rpf' },
    // Invalid entries must be filtered out:
    { hash: '0x0000000000000000', stage: 'compute', group: 0, binding: 1, format: 'rgba8unorm' },
    { hash: H_CS_A, stage: 'bogus', group: 0, binding: 2, format: 'rgba8unorm' },
    { hash: H_CS_A, stage: 'compute', group: -1, binding: 3, format: 'rgba8unorm' },
    { hash: H_CS_A, stage: 'compute', group: 0, binding: 1.5, format: 'rgba8unorm' },
    { hash: H_CS_A, stage: 'compute', group: false, binding: 5, format: 'rgba8unorm' },
    null,
    'not-an-object',
  ];

  const diag = extractFullRenderStateStats({
    bindGroupValidationFallbacks: 599,
    bindGroupValidationFallbackReasons: {
      sample_type_mismatch: 599,
      sample_type_mismatch_reverse: 599,
    },
    sampleTypeHintsConflictSummary: srcConflict,
    nonIntegerSlots: srcSlots,
  });

  assert.deepEqual(diag.sampleTypeHintsConflictSummary, {
    nonIntegerCount: 599,
    demotedCount: 12,
    blockedCount: 3,
    maxNonIntegerSlots: 16384,
    truncated: false,
  });
  assert.deepEqual(diag.nonIntegerSlots, [
    { hash: H_CS_A, stage: 'compute', group: 0, binding: 4, format: 'rgba16float' },
    { hash: H_FS_B, stage: 'fragment', group: 0, binding: 129, format: 'bc7-rgba-unorm' },
    { hash: H_VS_C, stage: 'vertex', group: 1, binding: 2, format: 'depth24plus-stencil8' },
    { hash: '0x00000000000000aa', stage: '', group: 0, binding: 7, format: '' },
  ]);

  // Copy-safe: mutating output does not mutate input.
  diag.sampleTypeHintsConflictSummary.nonIntegerCount = 0;
  diag.nonIntegerSlots[0].binding = 999;
  assert.equal(srcConflict.nonIntegerCount, 599);
  assert.equal(srcSlots[0].binding, 4);

  // Omitted when absent / empty so pre-existing callers without these fields are unaffected.
  const emptyDiag = extractFullRenderStateStats({ autoLayoutFallbacks: 1 });
  assert.equal(Object.prototype.hasOwnProperty.call(emptyDiag, 'sampleTypeHintsConflictSummary'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(emptyDiag, 'nonIntegerSlots'), false);
});

test('sanitizeRenderStateStats preserves sanitized sampleTypeHintsConflictSummary and nonIntegerSlots', () => {
  const input = {
    computeDispatchCount: 10,
    computePipelineCount: 2,
    autoLayoutFallbacks: 1,
    bindGroupKindMismatches: 0,
    sampleTypeHintsConflictSummary: {
      nonIntegerCount: '599',
      demotedCount: 4.9,
      blockedCount: -5,
      maxNonIntegerSlots: 16384,
      truncated: 1,
      secretPath: '/home/user/game',
    },
    nonIntegerSlots: [
      { hash: '0x1111222233334444', stage: 'compute', group: 0, binding: 3, format: 'rgba16float', secret: '/tmp/x' },
      { hash: 'wgpk:fragment:0xaaaa000000001234', stage: 'ps', group: 0, binding: 130, format: 'depth32float' },
      { hash: '0xdeadbeef', stage: 0, group: 0, binding: 1, format: 'C:\\Users\\x\\y.bin' },
      // Invalid entries dropped:
      { hash: '0x0', stage: 'compute', group: 0, binding: 0, format: 'rgba8unorm' },
      { hash: H_CS_A, stage: 'unknown_stage', group: 0, binding: 1, format: 'rgba8unorm' },
      { hash: H_CS_A, stage: 'compute', group: 0, binding: -2, format: 'rgba8unorm' },
      { hash: H_CS_A, stage: 'compute', group: 0, binding: true, format: 'rgba8unorm' },
    ],
  };

  const sanitized = sanitizeRenderStateStats(input);
  assert.deepEqual(sanitized, {
    computeDispatchCount: 10,
    computePipelineCount: 2,
    autoLayoutFallbacks: 1,
    bindGroupKindMismatches: 0,
    sampleTypeHintsConflictSummary: {
      nonIntegerCount: 599,
      demotedCount: 4,
      blockedCount: 0,
      maxNonIntegerSlots: 16384,
      truncated: true,
    },
    nonIntegerSlots: [
      { hash: H_CS_A, stage: 'compute', group: 0, binding: 3, format: 'rgba16float' },
      { hash: H_FS_B, stage: 'fragment', group: 0, binding: 130, format: 'depth32float' },
      { hash: H_VS_C, stage: 'vertex', group: 0, binding: 1, format: '' },
    ],
  });

  // Copy-safe check.
  sanitized.sampleTypeHintsConflictSummary.demotedCount = 77;
  sanitized.nonIntegerSlots[0].group = 99;
  assert.equal(input.sampleTypeHintsConflictSummary.demotedCount, 4.9);
  assert.equal(input.nonIntegerSlots[0].group, 0);

  // Absent/invalid fields remain omitted.
  const minimal = sanitizeRenderStateStats({
    autoLayoutFallbacks: 3,
    sampleTypeHintsConflictSummary: null,
    nonIntegerSlots: [],
  });
  assert.deepEqual(minimal, {
    computeDispatchCount: 0,
    computePipelineCount: 0,
    autoLayoutFallbacks: 3,
    bindGroupKindMismatches: 0,
  });
});

test('extractFullRenderStateStats and sanitizeRenderStateStats bound nonIntegerSlots at 16384', () => {
  const count = MAX_NON_INTEGER_SLOTS + 25;
  const oversized = new Array(count);
  for (let i = 0; i < count; i += 1) {
    oversized[i] = {
      hash: H_CS_A,
      stage: 'compute',
      group: 0,
      binding: i,
      format: 'rgba16float',
    };
  }

  const fromExtract = extractFullRenderStateStats({ nonIntegerSlots: oversized });
  assert.equal(fromExtract.nonIntegerSlots.length, MAX_NON_INTEGER_SLOTS);
  assert.equal(fromExtract.nonIntegerSlots[0].binding, 0);
  assert.equal(fromExtract.nonIntegerSlots[MAX_NON_INTEGER_SLOTS - 1].binding, MAX_NON_INTEGER_SLOTS - 1);

  const fromSanitize = sanitizeRenderStateStats({ nonIntegerSlots: oversized });
  assert.equal(fromSanitize.nonIntegerSlots.length, MAX_NON_INTEGER_SLOTS);
  assert.equal(fromSanitize.nonIntegerSlots[MAX_NON_INTEGER_SLOTS - 1].binding, MAX_NON_INTEGER_SLOTS - 1);
});

test('SampleTypeHintsRecorder -> buildGpuTelemetrySnapshot -> loader forwardGpuWorkerMessage preserves conflict summary and nonIntegerSlots', () => {
  const hints = createSampleTypeHints();
  hints.note(H_CS_A, 'compute', 0, 2, 'r32uint');
  hints.noteNonInteger(H_CS_A, 'compute', 0, 2, 'rgba16float'); // demotes binding 2
  hints.noteNonInteger(H_FS_B, 'fragment', 0, 129, 'bc7-rgba-unorm');

  const rsTelemetry = {
    computeDispatchCount: 4,
    computePipelineCount: 1,
    autoLayoutFallbacks: 0,
    bindGroupKindMismatches: 0,
    bindGroupValidationFallbacks: 2,
    bindGroupValidationFallbackReasons: {
      sample_type_mismatch: 2,
      sample_type_mismatch_reverse: 2,
    },
    sampleTypeHintsCount: hints.size,
    sampleTypeHintsConflictSummary: hints.getConflictSummary(),
    nonIntegerSlots: hints.getNonIntegerSlots(),
    warnings: [],
  };

  const mockProcessor = {
    frameCount: 10,
    drawCount: 20,
    realPackDrawCount: 20,
    fallbackDrawCount: 0,
    packetsProcessed: 100,
    _renderStatePackets: {
      getTelemetry() {
        return rsTelemetry;
      },
    },
    getStats() {
      return {
        frameCount: 10,
        drawCount: 20,
        realPackDrawCount: 20,
        fallbackDrawCount: 0,
        packetsProcessed: 100,
        renderState: rsTelemetry,
      };
    },
  };

  const snapshot = buildGpuTelemetrySnapshot(mockProcessor);
  assert.ok(snapshot.renderStateDiagnostics);
  assert.deepEqual(snapshot.renderStateDiagnostics.sampleTypeHintsConflictSummary, {
    nonIntegerCount: 2,
    demotedCount: 1,
    blockedCount: 0,
    maxNonIntegerSlots: 16384,
    truncated: false,
  });
  assert.deepEqual(snapshot.renderStateDiagnostics.nonIntegerSlots, [
    { hash: H_CS_A, stage: 'compute', group: 0, binding: 2, format: 'rgba16float' },
    { hash: H_FS_B, stage: 'fragment', group: 0, binding: 129, format: 'bc7-rgba-unorm' },
  ]);

  const posted = [];
  const forwarded = loader.forwardGpuWorkerMessage(
    {
      ...snapshot,
      renderStateStats: {
        ...snapshot.renderStateStats,
        sampleTypeHintsConflictSummary: rsTelemetry.sampleTypeHintsConflictSummary,
        nonIntegerSlots: rsTelemetry.nonIntegerSlots,
      },
    },
    (msg) => posted.push(msg)
  );
  assert.equal(posted.length, 1);
  assert.deepEqual(
    forwarded.renderStateDiagnostics.sampleTypeHintsConflictSummary,
    snapshot.renderStateDiagnostics.sampleTypeHintsConflictSummary
  );
  assert.deepEqual(
    forwarded.renderStateDiagnostics.nonIntegerSlots,
    snapshot.renderStateDiagnostics.nonIntegerSlots
  );
  assert.deepEqual(
    forwarded.renderStateStats.sampleTypeHintsConflictSummary,
    snapshot.renderStateDiagnostics.sampleTypeHintsConflictSummary
  );
  assert.deepEqual(
    forwarded.renderStateStats.nonIntegerSlots,
    snapshot.renderStateDiagnostics.nonIntegerSlots
  );
});
