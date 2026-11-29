import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const diagSummary = require('../web/workers/wgpu_diagnostics_summary.js');
const { WgpuDiagnosticsTracker, extractFullRenderStateStats } = diagSummary;
const { WgpuCommandProcessor, buildGpuTelemetrySnapshot } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { CrashReporter } = await import('../web/telemetry/crash_report.js');

test('wgpu_diagnostics_summary.js loads cleanly in classic Web Worker VM without ES module syntax', () => {
  const src = fs.readFileSync(new URL('../web/workers/wgpu_diagnostics_summary.js', import.meta.url), 'utf8');
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox);
  const api = sandbox.globalThis.PlayGta6WgpuDiagnosticsSummary;
  assert.ok(api && typeof api.WgpuDiagnosticsTracker === 'function');
  assert.equal(typeof api.extractFullRenderStateStats, 'function');
});

test('WgpuDiagnosticsTracker surfaces rare issue pipelines, respects LRU bounds, and keeps retired drawn pipelines', () => {
  const tracker = new WgpuDiagnosticsTracker({
    maxRenderPipelines: 3,
    maxRetiredPipelines: 4,
    maxBindGroupFlags: 4,
  });

  tracker.recordRenderPipeline(1, {
    vsHash: '0x1111111111111111',
    fsHash: '0x2222222222222222',
    isRealPack: true,
    format: 'bgra8unorm',
    topology: 'triangle-list',
    colorTargetCount: 1,
  });
  tracker.recordRenderPipeline(2, {
    vsHash: '0x5fe7a88d9cb680b3',
    fsHash: '0x56214b8d3b10a108',
    isRealPack: true,
    autoLayoutRemap: true,
    interstagePatched: true,
    format: 'rgba8unorm',
    topology: 'triangle-strip',
    colorTargetCount: 1,
  });
  tracker.recordBindGroupFlags(77, 1, 0);
  assert.equal(tracker.getBindGroupFlags(77), 1);

  for (let i = 0; i < 5000; i += 1) {
    tracker.recordDraw(1, false, 0);
  }
  tracker.recordDraw(2, false, tracker.getBindGroupFlags(77));
  tracker.recordDraw(2, true, 0);

  // Destroy pipeline 2; because it had draws, it must remain visible in retired stats.
  tracker.removeResource(2);
  assert.equal(tracker.getBindGroupFlags(77), 1);
  tracker.removeResource(77);
  assert.equal(tracker.getBindGroupFlags(77), 0);

  // Exceed live render cap to verify bounded LRU eviction.
  tracker.recordRenderPipeline(3, { vsHash: '0x3333333333333333', isRealPack: true });
  tracker.recordRenderPipeline(4, { vsHash: '0x4444444444444444', isRealPack: true });
  tracker.recordRenderPipeline(5, { vsHash: '0x5555555555555555', isRealPack: true });
  assert.equal(tracker._renderPipelines.size, 3);

  const summary = tracker.buildSummary();
  assert.equal(summary.pipelinesWithDummyDraws, 1);
  assert.equal(summary.pipelinesWithSkippedDraws, 1);
  assert.equal(summary.topIssuePipelines.length, 1);
  assert.equal(summary.topIssuePipelines[0].id, 2);
  assert.equal(summary.topIssuePipelines[0].vsHash, '0x5fe7a88d9cb680b3');
  assert.equal(summary.topIssuePipelines[0].fsHash, '0x56214b8d3b10a108');
  assert.equal(summary.topIssuePipelines[0].drawsWithDummyBindings, 1);
  assert.equal(summary.topIssuePipelines[0].skippedDraws, 1);
  assert.equal(summary.topIssuePipelines[0].interstagePatched, true);
});

test('extractFullRenderStateStats redacts host paths and CrashReporter preserves full renderStateStats & pipelineDiagnostics', () => {
  const rsStats = extractFullRenderStateStats({
    computeDispatchCount: 12,
    autoLayoutFallbacks: 3,
    bindGroupValidationFallbacks: 7,
    missingResourceFallbacks: 2,
    undersizedBufferZeroPads: 5,
    paddedBufferWriteSyncs: 19,
    interstagePatchedPipelines: 4,
    interstageLocationRemapFixes: 9,
    warnings: [
      'bind group 12: binding 0 copied 64B into zero-padded 256B buffer',
      'failed loading C:\\Users\\secret\\game\\foo.bin and /home/alice/bar.rpf',
    ],
  });

  assert.equal(rsStats.bindGroupValidationFallbacks, 7);
  assert.equal(rsStats.undersizedBufferZeroPads, 5);
  assert.equal(rsStats.paddedBufferWriteSyncs, 19);
  assert.equal(rsStats.interstageLocationRemapFixes, 9);
  assert.equal(rsStats.warnings.length, 2);
  assert.ok(!rsStats.warnings[1].includes('secret'));
  assert.ok(!rsStats.warnings[1].includes('alice'));

  const reporter = new CrashReporter({ appVersion: 'test' });
  reporter.setGpuTelemetry({
    backend: 'webgpu',
    framesPresented: 100,
    drawCalls: 500,
    renderStateStats: rsStats,
    pipelineDiagnostics: {
      liveRenderPipelines: 2,
      drawnRenderPipelines: 2,
      pipelinesWithDummyDraws: 1,
      topIssuePipelines: [
        {
          id: 99,
          vsHash: '0x5fe7a88d9cb680b3',
          fsHash: '0x56214b8d3b10a108',
          draws: 42,
          drawsWithDummyBindings: 42,
          isRealPack: true,
        },
      ],
    },
  });

  const report = reporter.buildReport();
  const gpuTel = report.bootDiagnostics.gpuTelemetry;
  assert.equal(gpuTel.renderStateStats.undersizedBufferZeroPads, 5);
  assert.equal(gpuTel.renderStateStats.paddedBufferWriteSyncs, 19);
  assert.equal(gpuTel.renderStateStats.warnings.length, 2);
  assert.equal(gpuTel.pipelineDiagnostics.pipelinesWithDummyDraws, 1);
  assert.equal(gpuTel.pipelineDiagnostics.topIssuePipelines[0].vsHash, '0x5fe7a88d9cb680b3');
});

test('buildGpuTelemetrySnapshot emits full renderStateStats and pipelineDiagnostics from live processor', () => {
  const device = {
    features: new Set(),
    limits: {},
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 1280, height: 720, format: 'bgra8unorm', createView: () => ({}) }),
  };
  const proc = new WgpuCommandProcessor(device, ctx, { format: 'bgra8unorm', enableShaderFallback: false });
  const rs = installRenderStatePackets(proc);
  rs.telemetry.bindGroupValidationFallbacks = 4;
  rs.telemetry.missingResourceFallbacks = 1;
  proc._diagnosticsTracker.recordRenderPipeline(42, {
    vsHash: '0xaaaa1111bbbb2222',
    fsHash: '0xcccc3333dddd4444',
    isRealPack: true,
  });
  proc._diagnosticsTracker.recordDraw(42, false, 0);

  const snap = buildGpuTelemetrySnapshot(proc);
  assert.equal(snap.renderStateDiagnostics.bindGroupValidationFallbacks, 4);
  assert.equal(snap.renderStateDiagnostics.missingResourceFallbacks, 1);
  assert.equal(snap.pipelineDiagnostics.drawnRenderPipelines, 1);
  assert.equal(snap.pipelineDiagnostics.topRenderPipelines[0].vsHash, '0xaaaa1111bbbb2222');

  rs.destroy();
  proc.destroy();
});

test('forwardGpuWorkerMessage preserves renderStateDiagnostics and pipelineDiagnostics alongside renderStateStats', () => {
  const loaderMod = require('../web/loader.js');
  const forwarded = [];
  const sampleDiag = {
    bindGroupValidationFallbacks: 7,
    missingResourceFallbacks: 2,
    undersizedBufferZeroPads: 3,
    warnings: ['sample warning'],
  };
  const samplePipes = {
    liveRenderPipelines: 4,
    drawnRenderPipelines: 3,
    pipelinesWithDummyDraws: 1,
    topIssuePipelines: [{ id: 11, vsHash: '0x1111', fsHash: '0x2222', draws: 10, drawsWithDummyBindings: 10 }],
  };
  const res = loaderMod.forwardGpuWorkerMessage(
    {
      type: 'gpu-telemetry',
      framesPresented: 10,
      drawCalls: 50,
      renderStateStats: {
        computeDispatchCount: 5,
        computePipelineCount: 2,
        autoLayoutFallbacks: 1,
        bindGroupKindMismatches: 0,
      },
      renderStateDiagnostics: sampleDiag,
      pipelineDiagnostics: samplePipes,
    },
    (msg) => forwarded.push(msg),
  );
  assert.ok(res);
  assert.equal(forwarded.length, 1);
  assert.deepEqual(forwarded[0].renderStateStats, {
    computeDispatchCount: 5,
    computePipelineCount: 2,
    autoLayoutFallbacks: 1,
    bindGroupKindMismatches: 0,
  });
  assert.deepEqual(forwarded[0].renderStateDiagnostics, sampleDiag);
  assert.deepEqual(forwarded[0].pipelineDiagnostics, samplePipes);
});
