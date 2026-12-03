import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const fb = require('../web/workers/wgpu_frame_breakdown.js');
const {
  SAFE_SKIP_SHADERS,
  FRAME_BREAKDOWN_PHASE,
  PASS_CMD_KIND,
  parseShaderHashHex,
  normalizeShaderHashHex,
  parseSkipShaderList,
  ShaderQuarantine,
  FrameBreakdownTracker,
  MemoryTimeline,
} = fb;
const { WgpuDiagnosticsTracker } = require('../web/workers/wgpu_diagnostics_summary.js');
const { WgpuCommandProcessor, buildGpuTelemetrySnapshot } = require('../web/workers/wgpu_worker.js');

function encodePacket(opcode, payloadBytes, writePayload) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (typeof writePayload === 'function') {
    writePayload(view, 8);
  }
  return new Uint8Array(buf);
}

function concatBytes(chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

test('wgpu_frame_breakdown.js + wgpu_diagnostics_summary.js load cleanly in classic Web Worker VM', () => {
  const fbSrc = fs.readFileSync(new URL('../web/workers/wgpu_frame_breakdown.js', import.meta.url), 'utf8');
  const diagSrc = fs.readFileSync(new URL('../web/workers/wgpu_diagnostics_summary.js', import.meta.url), 'utf8');
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(fbSrc, sandbox);
  vm.runInNewContext(diagSrc, sandbox);

  const fbApi = sandbox.globalThis.PlayGta6WgpuFrameBreakdown;
  const diagApi = sandbox.globalThis.PlayGta6WgpuDiagnosticsSummary;
  assert.ok(fbApi && typeof fbApi.ShaderQuarantine === 'function');
  assert.ok(fbApi && typeof fbApi.FrameBreakdownTracker === 'function');
  assert.ok(fbApi && typeof fbApi.MemoryTimeline === 'function');
  assert.deepEqual(Array.from(fbApi.SAFE_SKIP_SHADERS), ['0x1d5ef96dc60f41ea']);
  assert.ok(diagApi && typeof diagApi.WgpuDiagnosticsTracker === 'function');

  const tracker = new diagApi.WgpuDiagnosticsTracker({ safeSkips: true });
  const summary = tracker.buildSummary();
  assert.equal(summary.shader_quarantine.enabled, true);
  assert.equal(summary.shader_quarantine.safeSkipsEnabled, true);
  assert.deepEqual(Array.from(summary.shader_quarantine.quarantinedHashes), ['0x1d5ef96dc60f41ea']);
});

test('ShaderQuarantine preserves 64-bit hash precision via BigInt and matches SAFE_SKIP_SHADERS', () => {
  assert.deepEqual(Array.from(SAFE_SKIP_SHADERS), ['0x1d5ef96dc60f41ea']);

  // Distinct 64-bit hashes above Number.MAX_SAFE_INTEGER (2^53 - 1) must never collide.
  const hMax = '0xffffffffffffffff';
  const hMaxMinus1 = '0xfffffffffffffffe';
  const hHighBit = '0x8000000000000001';

  assert.equal(normalizeShaderHashHex(hMax), hMax);
  assert.equal(normalizeShaderHashHex(hMaxMinus1), hMaxMinus1);
  assert.equal(normalizeShaderHashHex('DEADBEEF'), '0x00000000deadbeef');
  assert.equal(normalizeShaderHashHex(0x1d5ef96dc60f41ean), '0x1d5ef96dc60f41ea');
  assert.equal(normalizeShaderHashHex('0x0'), null);
  assert.equal(normalizeShaderHashHex(0n), null);
  assert.equal(normalizeShaderHashHex('not-a-hash'), null);
  assert.equal(normalizeShaderHashHex('0x1234567890abcdef0'), null); // 17 hex digits

  const parsedZero = parseShaderHashHex('0x0');
  assert.ok(parsedZero && parsedZero.isZero === true);

  const parsedList = parseSkipShaderList(
    ['0XFFFFFFFFFFFFFFFF, 0xdeadbeef', '0x0', 'bad_tok', 0x8000000000000001n],
    { safeSkips: true }
  );
  assert.deepEqual(parsedList.hashes, [
    '0x1d5ef96dc60f41ea',
    '0xffffffffffffffff',
    '0x00000000deadbeef',
    '0x8000000000000001',
  ]);
  assert.deepEqual(parsedList.invalid, ['bad_tok']);

  const q = new ShaderQuarantine({
    safeSkips: true,
    skipShaders: `${hMax}, ${hHighBit}, 0xdeadbeef`,
  });
  assert.equal(q.isShaderQuarantined('0x1d5ef96dc60f41ea'), true);
  assert.equal(q.isShaderQuarantined(0x1d5ef96dc60f41ean), true);
  assert.equal(q.isShaderQuarantined(hMax), true);
  assert.equal(q.isShaderQuarantined(hMaxMinus1), false);
  assert.equal(q.isShaderQuarantined('0xdeadbeef'), true);
  assert.equal(q.isShaderQuarantined('0x00000000deadbeef'), true);
  assert.equal(q.isShaderQuarantined('0x0'), false);
  assert.equal(q.isShaderQuarantined(null), false);

  assert.equal(q.isPipelineQuarantined('0x1111', '0x1d5ef96dc60f41ea', null), true);
  assert.equal(q.isPipelineQuarantined('0x1111', '0x2222', hHighBit), true);
  assert.equal(q.isPipelineQuarantined('0x1111', '0x2222', hMaxMinus1), false);

  q.recordSkippedDraw('0x1111', '0x1d5ef96dc60f41ea');
  q.recordSkippedDraw('0x1111', '0x1d5ef96dc60f41ea');
  q.recordSkippedDispatch(hHighBit);

  const summary = q.getSummary();
  assert.equal(summary.enabled, true);
  assert.equal(summary.safeSkipsEnabled, true);
  assert.equal(summary.quarantinedCount, 4);
  assert.equal(summary.quarantinedDrawsSkipped, 2);
  assert.equal(summary.quarantinedDispatchesSkipped, 1);
  assert.equal(summary.totalSkipped, 3);
  assert.deepEqual(summary.perHashCounts['0x1d5ef96dc60f41ea'], {
    draws: 2,
    dispatches: 0,
    total: 2,
  });
  assert.deepEqual(summary.perHashCounts[hHighBit], {
    draws: 0,
    dispatches: 1,
    total: 1,
  });
});

test('FrameBreakdownTracker accumulates phases, passCmdMs, worstFrame, and bounded rollingWorstFrame', () => {
  const fbTracker = new FrameBreakdownTracker({ rollingWindowFrames: 4 });

  // Frame 1: huge spike (12.5 ms total)
  fbTracker.beginFrame(1, 0);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.PACKET_DECODE, 1.0);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.BIND_GROUPS, 2.5);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.UPLOADS_AND_CLEARS, 1.5);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.PASS_ENCODE, 5.0);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.PRESENT_ACQUIRE, 1.0);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.QUEUE_SUBMIT, 1.5);
  fbTracker.recordPassCmd(PASS_CMD_KIND.DRAWS, 3.0, 10);
  fbTracker.recordPassCmd(PASS_CMD_KIND.DISPATCHES, 1.0, 2);
  fbTracker.recordPassCmd(PASS_CMD_KIND.BIND_GROUPS, 0.5, 5);
  fbTracker.recordPassCmd(PASS_CMD_KIND.PIPELINE_SETS, 0.25, 4);
  fbTracker.recordPassCmd(PASS_CMD_KIND.COPIES_AND_CLEARS, 1.25, 3);
  // Non-finite / negative values must be ignored cleanly.
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.PACKET_DECODE, -5);
  fbTracker.recordPhase(FRAME_BREAKDOWN_PHASE.PACKET_DECODE, Number.NaN);
  fbTracker.endFrame(1, 12.5);

  // Frames 2..6: lightweight frames (1.0 ms each, frame 4 has 3.0 ms) -> evicts frame 1 from 4-frame rolling window!
  for (let f = 2; f <= 6; f += 1) {
    fbTracker.beginFrame(f, f * 16);
    fbTracker.recordPhase('passEncodeMs', f === 4 ? 3.0 : 1.0);
    fbTracker.endFrame(f, f * 16 + (f === 4 ? 3.0 : 1.0));
  }

  const summary = fbTracker.getFrameBreakdownSummary();
  assert.equal(summary.frames, 6);
  assert.equal(summary.rollingWindowFrames, 4);
  assert.equal(summary.cumulativeMs.packetDecodeMs, 1);
  assert.equal(summary.cumulativeMs.bindGroupsMs, 2.5);
  assert.equal(summary.cumulativeMs.uploadsAndClearsMs, 1.5);
  assert.equal(summary.cumulativeMs.passEncodeMs, 12);
  assert.equal(summary.cumulativeMs.presentAcquireMs, 1);
  assert.equal(summary.cumulativeMs.queueSubmitMs, 1.5);
  assert.equal(summary.cumulativeMs.totalMs, 19.5);
  assert.equal(summary.lastFrame.frame, 6);
  assert.equal(summary.lastFrame.totalMs, 1);
  // Overall worst frame is still frame 1 (12.5 ms).
  assert.equal(summary.worstFrame.frame, 1);
  assert.equal(summary.worstFrame.totalMs, 12.5);
  assert.equal(summary.worstFrame.draws, 10);
  assert.equal(summary.worstFrame.dispatches, 2);
  // Rolling worst frame over last 4 frames [3, 4, 5, 6] is frame 4 (3.0 ms).
  assert.equal(summary.rollingWorstFrame.frame, 4);
  assert.equal(summary.rollingWorstFrame.totalMs, 3);

  const passCmd = fbTracker.getPassCmdSummary();
  assert.equal(passCmd.totalCount, 24);
  assert.equal(passCmd.totalMs, 6);
  assert.deepEqual(passCmd.draws, { totalMs: 3, count: 10, avgMs: 0.3 });
  assert.deepEqual(passCmd.dispatches, { totalMs: 1, count: 2, avgMs: 0.5 });
  assert.deepEqual(passCmd.bindGroups, { totalMs: 0.5, count: 5, avgMs: 0.1 });
  assert.deepEqual(passCmd.pipelineSets, { totalMs: 0.25, count: 4, avgMs: 0.063 });
  assert.deepEqual(passCmd.copiesAndClears, { totalMs: 1.25, count: 3, avgMs: 0.417 });
});

test('MemoryTimeline enforces fixed capacity via even thinning and preserves peak VRAM', () => {
  const tl = new MemoryTimeline({ capacity: 16, intervalMs: 1000, frameStride: 60 });

  // First sample is always due; immediate subsequent frame is skipped (zero-alloc gate).
  assert.equal(tl.shouldSample(0, 0), true);
  let providerCalls = 0;
  assert.equal(
    tl.maybeRecordSample(0, 0, () => {
      providerCalls += 1;
      return {
        tMs: 0,
        frame: 0,
        liveBindGroups: 2,
        liveTextures: 3,
        liveBuffers: 4,
        liveViews: 5,
        liveDummies: 1,
        vramBytes: 1024 * 1024,
        jsHeapUsedBytes: 16 * 1024 * 1024,
      };
    }),
    true
  );
  assert.equal(providerCalls, 1);

  // Within intervalMs (500ms < 1000ms) and frameStride (10 < 60): provider must NOT be called.
  assert.equal(
    tl.maybeRecordSample(10, 500, () => {
      providerCalls += 1;
      return { tMs: 500, frame: 10 };
    }),
    false
  );
  assert.equal(providerCalls, 1);

  // Push 1,000 samples across time; length must stay strictly < capacity (thins at capacity).
  for (let i = 1; i <= 1000; i += 1) {
    const vram = i === 333 ? 512 * 1024 * 1024 : i * 1024;
    tl.recordSample({
      tMs: i * 1000,
      frame: i * 60,
      liveBindGroups: i % 50,
      liveTextures: 10,
      liveBuffers: 20,
      liveViews: 12,
      liveDummies: 2,
      vramBytes: vram,
      jsHeapUsedBytes: 32 * 1024 * 1024,
    });
    assert.ok(tl.length <= 16, `MemoryTimeline exceeded capacity: ${tl.length}`);
  }

  // Tagged samples are kept apart and never thinned.
  tl.recordSample(
    {
      tMs: 1001000,
      frame: 60060,
      liveBindGroups: 99,
      liveTextures: 10,
      liveBuffers: 20,
      liveViews: 12,
      liveDummies: 2,
      vramBytes: 64 * 1024 * 1024,
      jsHeapUsedBytes: 40 * 1024 * 1024,
    },
    { tag: 'device_lost' }
  );

  const summary = tl.getSummary();
  assert.equal(summary.capacity, 16);
  assert.ok(summary.sampleCount > 0 && summary.sampleCount <= 16);
  assert.equal(summary.totalSamplesRecorded, 1002);
  assert.ok(summary.thinnedCount > 0);
  assert.ok(summary.intervalMs > 1000);
  assert.ok(summary.frameStride > 60);
  // Peak must preserve the 512 MiB spike at i=333 even though periodic samples were thinned.
  assert.equal(summary.peak.vramBytes, 512 * 1024 * 1024);
  assert.equal(summary.peak.frame, 333 * 60);
  assert.equal(summary.taggedSamples.length, 1);
  assert.equal(summary.taggedSamples[0].tag, 'device_lost');
});

test('WgpuCommandProcessor skips quarantined draws/dispatches and exports breakdown/timeline/quarantine telemetry', () => {
  let drawCalls = 0;
  let dispatchCalls = 0;
  let nowCounter = 1000;
  const device = {
    features: new Set(),
    limits: {},
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {},
        setBindGroup() {},
        setVertexBuffer() {},
        setIndexBuffer() {},
        setViewport() {},
        setScissorRect() {},
        setBlendConstant() {},
        setStencilReference() {},
        draw() {
          drawCalls += 1;
        },
        drawIndexed() {
          drawCalls += 1;
        },
        end() {},
      }),
      beginComputePass: () => ({
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups() {
          dispatchCalls += 1;
        },
        end() {},
      }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 1280, height: 720, format: 'bgra8unorm', createView: () => ({}) }),
  };

  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    safeSkips: true,
    skipShaders: '0xaaaa1111bbbb2222',
    now: () => {
      nowCounter += 0.5;
      return nowCounter;
    },
  });

  // Register a quarantined render pipeline (uses SAFE_SKIP_SHADERS hash) and a safe render pipeline.
  proc.pipelines.set(10, { label: 'quarantined-render' });
  proc._pipelineMeta.set(10, { isRealPack: true, expectsGroup0: false });
  proc._diagnosticsTracker.recordRenderPipeline(10, {
    vsHash: '0x1d5ef96dc60f41ea',
    fsHash: '0x9999888877776666',
    isRealPack: true,
  });

  proc.pipelines.set(11, { label: 'safe-render' });
  proc._pipelineMeta.set(11, { isRealPack: true, expectsGroup0: false });
  proc._diagnosticsTracker.recordRenderPipeline(11, {
    vsHash: '0x1111222233334444',
    fsHash: '0x5555666677778888',
    isRealPack: true,
  });

  // Register a quarantined compute pipeline.
  proc.computePipelines.set(20, { label: 'quarantined-compute' });
  proc._diagnosticsTracker.recordComputePipeline(20, {
    csHash: '0xaaaa1111bbbb2222',
  });

  // Execute a command buffer containing:
  //   SET_PIPELINE(10) -> DRAW (must be skipped!)
  //   SET_PIPELINE(11) -> DRAW (must execute!)
  //   SET_COMPUTE_PIPELINE(20) -> DISPATCH_COMPUTE (must be skipped!)
  //   PRESENT
  const stream = concatBytes([
    encodePacket(1, 0), // BEGIN_FRAME
    encodePacket(9, 4, (v, o) => v.setUint32(o, 10, true)), // SET_PIPELINE 10
    encodePacket(6, 16, (v, o) => {
      v.setUint32(o, 3, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 0, true);
    }), // DRAW
    encodePacket(9, 4, (v, o) => v.setUint32(o, 11, true)), // SET_PIPELINE 11
    encodePacket(6, 16, (v, o) => {
      v.setUint32(o, 3, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 0, true);
    }), // DRAW
    encodePacket(20, 4, (v, o) => v.setUint32(o, 20, true)), // SET_COMPUTE_PIPELINE 20
    encodePacket(21, 12, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 1, true);
    }), // DISPATCH_COMPUTE
    encodePacket(7, 0), // PRESENT
  ]);

  proc.executeCommandBuffer(stream);

  assert.equal(drawCalls, 1, 'quarantined draw must be skipped while safe draw executes');
  assert.equal(dispatchCalls, 0, 'quarantined compute dispatch must be skipped');

  const snap = buildGpuTelemetrySnapshot(proc);
  assert.ok(snap.frame_breakdown && snap.frame_breakdown.frames >= 1);
  assert.ok(snap.pass_cmd_ms && snap.pass_cmd_ms.draws.count === 1);
  assert.ok(snap.pass_cmd_ms.pipelineSets.count >= 3);
  assert.ok(snap.memory_timeline && snap.memory_timeline.sampleCount >= 1);
  assert.equal(snap.shader_quarantine.enabled, true);
  assert.equal(snap.shader_quarantine.safeSkipsEnabled, true);
  assert.equal(snap.shader_quarantine.quarantinedDrawsSkipped, 1);
  assert.equal(snap.shader_quarantine.quarantinedDispatchesSkipped, 1);
  assert.equal(snap.shader_quarantine.totalSkipped, 2);
  assert.equal(snap.shader_quarantine.perHashCounts['0x1d5ef96dc60f41ea'].draws, 1);
  assert.equal(snap.shader_quarantine.perHashCounts['0xaaaa1111bbbb2222'].dispatches, 1);

  // Additive fields are also present inside pipelineDiagnostics for backward-compatible transport.
  assert.deepEqual(snap.pipelineDiagnostics.shader_quarantine, snap.shader_quarantine);
  assert.deepEqual(snap.pipelineDiagnostics.frame_breakdown, snap.frame_breakdown);
  assert.deepEqual(snap.pipelineDiagnostics.pass_cmd_ms, snap.pass_cmd_ms);
  assert.deepEqual(snap.pipelineDiagnostics.memory_timeline, snap.memory_timeline);

  proc.destroy();
});

test('FrameBreakdownTracker reports present-to-present wall time and flags phase sums above it (#2419)', () => {
  const t = new FrameBreakdownTracker({ rollingWindowFrames: 4 });
  // No beginFrame(): wall time comes from consecutive endFrame() timestamps; totalMs stays the phase sum.
  t.recordPhase(FRAME_BREAKDOWN_PHASE.PASS_ENCODE, 2);
  t.endFrame(1, 1000);
  t.recordPhase(FRAME_BREAKDOWN_PHASE.BIND_GROUPS, 5);
  t.endFrame(2, 1016);
  // A phantom frame: 60 s of bind-group time inside a 2 s present gap.
  t.recordPhase(FRAME_BREAKDOWN_PHASE.BIND_GROUPS, 60000);
  t.endFrame(3, 3016);
  t.recordPhase(FRAME_BREAKDOWN_PHASE.UPLOADS_AND_CLEARS, 4);
  t.endFrame(4, 7016);

  const s = t.getFrameBreakdownSummary();
  assert.equal(s.lastFrame.wallMs, 4000);
  assert.equal(s.lastFrame.totalMs, 4);
  assert.equal(s.worstFrame.frame, 3);
  assert.equal(s.worstFrame.totalMs, 60000);
  assert.equal(s.worstFrame.wallMs, 2000);
  assert.deepEqual(s.worstWallFrame, { frame: 4, wallMs: 4000, phaseSumMs: 4 });
  assert.equal(s.phaseOverWallFrames, 1);

  t.reset();
  const empty = t.getFrameBreakdownSummary();
  assert.equal(empty.worstWallFrame, null);
  assert.equal(empty.phaseOverWallFrames, 0);
  t.endFrame(1, 50);
  assert.equal(t.getFrameBreakdownSummary().lastFrame.wallMs, null);
});
