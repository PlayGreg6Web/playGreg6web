import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const diagSummaryMod = require('../web/workers/wgpu_diagnostics_summary.js');
const { WgpuDiagnosticsTracker, DEFAULT_PACKET_TIMING_SAMPLE_STRIDE } = diagSummaryMod;
const gpuTimerMod = require('../web/workers/gpu_timer.js');
const {
  GpuPassTimer,
  PREINTERNED_RENDER_PASS_NAMES,
  PREINTERNED_COMPUTE_PASS_NAMES,
  getInternedPassName,
} = gpuTimerMod;
const { WgpuCommandProcessor, buildGpuTelemetrySnapshot } = require('../web/workers/wgpu_worker.js');
const { GpuPassTimestamps } = require('../web/workers/gpu_pass_timestamps.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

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

function createMockWebGpu({ timestampQuery = true } = {}) {
  const calls = {
    beginRenderPass: [],
    beginComputePass: [],
    resolveQuerySet: 0,
    copyBufferToBuffer: 0,
    mapAsync: 0,
    draws: 0,
    dispatches: 0,
  };
  const device = {
    features: new Set(timestampQuery ? ['timestamp-query'] : []),
    limits: {},
    createQuerySet: (desc) => ({
      ...desc,
      destroyed: false,
      destroy() {
        this.destroyed = true;
      },
    }),
    createBuffer: (desc) => {
      const backing = new ArrayBuffer(Math.max(desc.size || 64, 64));
      const u64 = new BigUint64Array(backing);
      for (let i = 0; i < u64.length; i += 2) {
        u64[i] = BigInt(1000 + i * 1000);
        u64[i + 1] = BigInt(1500 + i * 1000);
      }
      return {
        size: desc.size,
        usage: desc.usage,
        mapState: 'unmapped',
        destroyed: false,
        async mapAsync() {
          calls.mapAsync += 1;
          this.mapState = 'mapped';
        },
        getMappedRange(offset = 0, size = backing.byteLength) {
          return backing.slice(offset, offset + size);
        },
        unmap() {
          this.mapState = 'unmapped';
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createCommandEncoder: () => ({
      beginRenderPass: (desc) => {
        calls.beginRenderPass.push({
          hasTs: Boolean(desc && desc.timestampWrites),
          timestampWrites: desc && desc.timestampWrites ? { ...desc.timestampWrites } : null,
        });
        return {
          setPipeline() {},
          setBindGroup() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          setViewport() {},
          setScissorRect() {},
          setBlendConstant() {},
          setStencilReference() {},
          draw() {
            calls.draws += 1;
          },
          drawIndexed() {
            calls.draws += 1;
          },
          end() {},
        };
      },
      beginComputePass: (desc) => {
        calls.beginComputePass.push({
          hasTs: Boolean(desc && desc.timestampWrites),
          timestampWrites: desc && desc.timestampWrites ? { ...desc.timestampWrites } : null,
        });
        return {
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups() {
            calls.dispatches += 1;
          },
          end() {},
        };
      },
      resolveQuerySet() {
        calls.resolveQuerySet += 1;
      },
      copyBufferToBuffer() {
        calls.copyBufferToBuffer += 1;
      },
      finish: () => ({}),
    }),
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({
      width: 1280,
      height: 720,
      format: 'bgra8unorm',
      createView: () => ({}),
    }),
  };
  return { device, ctx, calls };
}

test('Classic Web Worker VM exports packet timing gate and pre-interned pass label tables', () => {
  const diagSrc = fs.readFileSync(
    new URL('../web/workers/wgpu_diagnostics_summary.js', import.meta.url),
    'utf8'
  );
  const timerSrc = fs.readFileSync(new URL('../web/workers/gpu_timer.js', import.meta.url), 'utf8');
  const drawOpsSrc = fs.readFileSync(
    new URL('../web/workers/wgpu_pass_draw_ops.js', import.meta.url),
    'utf8'
  );
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(diagSrc, sandbox);
  vm.runInNewContext(timerSrc, sandbox);
  vm.runInNewContext(drawOpsSrc, sandbox);

  const diagApi = sandbox.globalThis.PlayGta6WgpuDiagnosticsSummary;
  const timerApi = sandbox.globalThis.PlayGta6GpuTimer;
  const drawOpsApi = sandbox.globalThis.PlayGta6WgpuPassDrawOps;

  assert.equal(diagApi.DEFAULT_PACKET_TIMING_SAMPLE_STRIDE, 60);
  assert.equal(timerApi.PREINTERNED_RENDER_PASS_NAMES.length, 32);
  assert.equal(timerApi.PREINTERNED_COMPUTE_PASS_NAMES.length, 32);
  assert.equal(timerApi.getInternedPassName('render', 7), 'render_7');
  assert.equal(timerApi.getInternedPassName('compute', 31), 'compute_31');
  assert.equal(typeof drawOpsApi.installWgpuPassDrawOps, 'function');
});

test('WgpuDiagnosticsTracker gates packet/draw timing across default-sampled, opt-out, and opt-in modes', () => {
  const heavyOpcodes = [4, 13, 15, 22, 32, 62, 63];
  const dispatchOpcodes = [21, 38];

  // 1. Default sampled mode (stride = 60): frame 0 active, frames 1..59 inactive, frame 60 active.
  assert.equal(DEFAULT_PACKET_TIMING_SAMPLE_STRIDE, 60);
  const sampled = new WgpuDiagnosticsTracker();
  assert.equal(sampled.detailedPacketTiming, null);
  assert.equal(sampled.packetTimingSampleStride, 60);
  assert.equal(sampled.timingActiveThisFrame, true);
  assert.equal(sampled.needsDrawTiming(), true);
  for (const op of heavyOpcodes) {
    assert.equal(sampled.needsPacketTiming(op), true, `frame 0 heavy opcode ${op} must time`);
  }
  for (const op of dispatchOpcodes) {
    assert.equal(
      sampled.needsPacketTiming(op),
      false,
      `dispatch enqueue opcode ${op} must short-circuit unless explicit detailed mode`
    );
  }

  for (let f = 0; f < 59; f += 1) {
    sampled.recordPresentFlush({ frameCount: f + 1 }, f * 16, f * 16 + 1);
    assert.equal(sampled.timingActiveThisFrame, false, `frame ${f + 1} must skip timing`);
    assert.equal(sampled.needsDrawTiming(), false);
    for (const op of [...heavyOpcodes, ...dispatchOpcodes]) {
      assert.equal(sampled.needsPacketTiming(op), false);
    }
  }

  // Frame 60 becomes active again.
  sampled.recordPresentFlush({ frameCount: 60 }, 60 * 16, 60 * 16 + 1);
  assert.equal(sampled.timingActiveThisFrame, true, 'frame 60 must re-enable sampled timing');
  assert.equal(sampled.needsDrawTiming(), true);
  assert.equal(sampled.needsPacketTiming(4), true);
  assert.equal(sampled.needsPacketTiming(21), false);

  // reset() restarts at frame 0 (active).
  sampled.recordPresentFlush({ frameCount: 61 }, 61 * 16, 61 * 16 + 1);
  assert.equal(sampled.timingActiveThisFrame, false);
  sampled.reset();
  assert.equal(sampled.timingActiveThisFrame, true);

  // 2. Explicit opt-out: never active on any frame.
  const disabled = new WgpuDiagnosticsTracker({ enableDetailedPacketTiming: false });
  assert.equal(disabled.detailedPacketTiming, false);
  assert.equal(disabled.timingActiveThisFrame, false);
  assert.equal(disabled.needsDrawTiming(), false);
  for (const op of [...heavyOpcodes, ...dispatchOpcodes]) {
    assert.equal(disabled.needsPacketTiming(op), false);
  }
  disabled.recordPresentFlush({ frameCount: 1 }, 0, 1);
  assert.equal(disabled.timingActiveThisFrame, false);

  // 3. Explicit opt-in: active on every frame, including DISPATCH_COMPUTE / DISPATCH_INDIRECT.
  const detailed = new WgpuDiagnosticsTracker({ enableDetailedPacketTiming: true });
  assert.equal(detailed.detailedPacketTiming, true);
  for (let f = 0; f < 5; f += 1) {
    assert.equal(detailed.timingActiveThisFrame, true);
    assert.equal(detailed.needsDrawTiming(), true);
    for (const op of [...heavyOpcodes, ...dispatchOpcodes]) {
      assert.equal(detailed.needsPacketTiming(op), true);
    }
    detailed.recordPresentFlush({ frameCount: f + 1 }, f * 16, f * 16 + 1);
  }

  // Runtime toggle via setDetailedPacketTiming.
  detailed.setDetailedPacketTiming(false);
  assert.equal(detailed.timingActiveThisFrame, false);
  assert.equal(detailed.needsPacketTiming(4), false);
  detailed.setDetailedPacketTiming(null, 5);
  assert.equal(detailed.packetTimingSampleStride, 5);
  assert.equal(detailed.timingActiveThisFrame, true); // frame index is 5 -> 5 % 5 === 0
});

test('WgpuCommandProcessor eliminates 98.3% of per-packet/per-draw performance.now() calls while keeping counts intact', () => {
  const buildFrameStream = () =>
    concatBytes([
      encodePacket(1, 0), // BEGIN_FRAME
      encodePacket(4, 16, (v, o) => {
        v.setUint32(o, 1, true);
        v.setUint32(o + 4, 0, true);
      }), // WRITE_BUFFER
      encodePacket(20, 4, (v, o) => v.setUint32(o, 20, true)), // SET_COMPUTE_PIPELINE
      encodePacket(21, 12, (v, o) => {
        v.setUint32(o, 1, true);
        v.setUint32(o + 4, 1, true);
        v.setUint32(o + 8, 1, true);
      }), // DISPATCH_COMPUTE
      encodePacket(9, 4, (v, o) => v.setUint32(o, 10, true)), // SET_PIPELINE
      encodePacket(6, 16, (v, o) => {
        v.setUint32(o, 3, true);
        v.setUint32(o + 4, 1, true);
        v.setUint32(o + 8, 0, true);
        v.setUint32(o + 12, 0, true);
      }), // DRAW
      encodePacket(6, 16, (v, o) => {
        v.setUint32(o, 3, true);
        v.setUint32(o + 4, 1, true);
        v.setUint32(o + 8, 0, true);
        v.setUint32(o + 12, 0, true);
      }), // DRAW
      encodePacket(7, 0), // PRESENT
    ]);

  const runFrames = (procOpts, frameCount) => {
    const mock = createMockWebGpu({ timestampQuery: false });
    const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
      format: 'bgra8unorm',
      enableShaderFallback: false,
      enablePassTimer: false,
      ...procOpts,
    });
    proc.buffers.set(1, { size: 64, usage: 0x08, destroy() {} });
    proc.pipelines.set(10, { label: 'render-10' });
    proc._pipelineMeta.set(10, { isRealPack: true, expectsGroup0: false });
    proc.computePipelines.set(20, { label: 'compute-20' });

    const stream = buildFrameStream();
    const origNow = performance.now.bind(performance);
    const perFrameCalls = [];
    let currentCalls = 0;
    let fakeClock = 1000;
    performance.now = () => {
      currentCalls += 1;
      fakeClock += 0.1;
      return fakeClock;
    };
    try {
      for (let f = 0; f < frameCount; f += 1) {
        currentCalls = 0;
        proc.executeCommandBuffer(stream);
        perFrameCalls.push(currentCalls);
      }
    } finally {
      performance.now = origNow;
    }
    const snap = buildGpuTelemetrySnapshot(proc);
    proc.destroy();
    return { perFrameCalls, snap };
  };

  // Sampled default mode across 60 frames: frame 0 times WRITE_BUFFER + 2 DRAWs + PRESENT;
  // frames 1..59 only time PRESENT flush (no per-packet or per-draw clock calls).
  const sampledRes = runFrames({}, 60);
  const detailedRes = runFrames({ enableDetailedPacketTiming: true }, 60);
  const disabledRes = runFrames({ enableDetailedPacketTiming: false }, 60);

  assert.ok(
    sampledRes.perFrameCalls[0] > sampledRes.perFrameCalls[1],
    `frame 0 (${sampledRes.perFrameCalls[0]}) must time packets+draws while frame 1 (${sampledRes.perFrameCalls[1]}) skips them`
  );
  // On frames 1..59, sampled mode must match explicit disabled mode (0 per-packet / per-draw clock calls).
  for (let f = 1; f < 60; f += 1) {
    assert.equal(
      sampledRes.perFrameCalls[f],
      disabledRes.perFrameCalls[f],
      `sampled frame ${f} must have zero per-packet/draw performance.now() calls`
    );
  }
  // Detailed mode must call performance.now() more often than sampled mode on every frame (even frame 0 includes DISPATCH_COMPUTE).
  assert.ok(
    detailedRes.perFrameCalls[0] >= sampledRes.perFrameCalls[0] + 2,
    'detailed mode also times DISPATCH_COMPUTE on frame 0'
  );
  assert.ok(
    detailedRes.perFrameCalls[1] >= sampledRes.perFrameCalls[1] + 8,
    'detailed mode times WRITE_BUFFER + DISPATCH_COMPUTE + 2 DRAWs on frame 1'
  );

  // Counts in pass_cmd_ms remain 100% accurate across all 60 frames in ALL modes!
  for (const res of [sampledRes, disabledRes, detailedRes]) {
    assert.equal(res.snap.frame_breakdown.frames, 60);
    assert.equal(res.snap.pass_cmd_ms.draws.count, 120);
    assert.equal(res.snap.pass_cmd_ms.dispatches.count, 60);
    assert.equal(res.snap.pass_cmd_ms.copiesAndClears.count, 60);
  }
});

test('GpuPassTimer provides zero-alloc hasSlot()/hasCapacity(), pre-interned labels, and sampleStride gating', () => {
  assert.equal(Object.isFrozen(PREINTERNED_RENDER_PASS_NAMES), true);
  assert.equal(Object.isFrozen(PREINTERNED_COMPUTE_PASS_NAMES), true);
  assert.equal(PREINTERNED_RENDER_PASS_NAMES.length, 32);
  assert.equal(PREINTERNED_COMPUTE_PASS_NAMES.length, 32);
  assert.equal(getInternedPassName('render', 0), PREINTERNED_RENDER_PASS_NAMES[0]);
  assert.equal(getInternedPassName('compute', 31), PREINTERNED_COMPUTE_PASS_NAMES[31]);

  const mock = createMockWebGpu({ timestampQuery: true });
  const timer = new GpuPassTimer({ device: mock.device, maxPassesPerFrame: 4 });
  assert.equal(timer.sampleStride, 1);
  assert.equal(timer.hasSlot(), true);
  assert.equal(timer.hasCapacity(), true);
  for (let i = 0; i < 4; i += 1) {
    assert.strictEqual(timer.getPassLabel('render', i), PREINTERNED_RENDER_PASS_NAMES[i]);
    assert.strictEqual(timer.getPassLabel('compute', i), PREINTERNED_COMPUTE_PASS_NAMES[i]);
    assert.equal(timer.hasSlot(), true);
    assert.ok(timer.getPassTimestampWrites(timer.getPassLabel('render', i), 'render'));
  }
  assert.equal(timer.hasSlot(), false);
  assert.equal(timer.hasCapacity(), false);

  // New frame restores capacity.
  timer.beginFrame();
  assert.equal(timer.hasSlot(), true);

  // Device loss disables capacity; rebindDevice restores it.
  timer.onDeviceLost();
  assert.equal(timer.hasSlot(), false);
  const mock2 = createMockWebGpu({ timestampQuery: true });
  assert.equal(timer.rebindDevice(mock2.device), true);
  assert.equal(timer.hasSlot(), true);

  timer.destroy();
  assert.equal(timer.hasSlot(), false);

  // Larger maxPassesPerFrame (> 32) pre-interns full range at construction.
  const largeTimer = new GpuPassTimer({ device: mock2.device, maxPassesPerFrame: 48 });
  assert.strictEqual(largeTimer.getPassLabel('compute', 0), PREINTERNED_COMPUTE_PASS_NAMES[0]);
  assert.equal(largeTimer.getPassLabel('compute', 47), 'compute_47');
  assert.strictEqual(largeTimer.getPassLabel('compute', 47), largeTimer.getPassLabel('compute', 47));
  largeTimer.destroy();

  // sampleStride: 4 samples frame 0, skips frames 1..3 cleanly without counting droppedPasses, then samples frame 4.
  const strided = new GpuPassTimer({ device: mock2.device, maxPassesPerFrame: 4, sampleStride: 4 });
  assert.equal(strided.sampleStride, 4);
  for (let f = 0; f < 5; f += 1) {
    strided.beginFrame();
    const expectedActive = f % 4 === 0;
    assert.equal(strided.isSamplingFrame, expectedActive, `frame ${f} sampling state`);
    assert.equal(strided.hasSlot(), expectedActive);
    const ts = strided.getPassTimestampWrites(strided.getPassLabel('compute', 0), 'compute');
    assert.equal(Boolean(ts), expectedActive);
    const resolved = strided.resolveFrame(mock2.device.createCommandEncoder());
    assert.equal(resolved, expectedActive);
  }
  assert.equal(strided.getStats().droppedPasses, 0, 'unsampled frames must not increment droppedPasses');
  assert.equal(strided.getGpuTimeStats().passes_skipped, 0);
  strided.destroy();

  // CPU fallback mode respects hasSlot() up to maxPassesPerFrame.
  const cpuTimer = new GpuPassTimer({ device: null, maxPassesPerFrame: 2 });
  assert.equal(cpuTimer.supported, false);
  assert.equal(cpuTimer.hasSlot(), true);
  cpuTimer.beginPass('p0', 'render');
  cpuTimer.endPass();
  assert.equal(cpuTimer.hasSlot(), true);
  cpuTimer.beginPass('p1', 'render');
  cpuTimer.endPass();
  assert.equal(cpuTimer.hasSlot(), false);
  cpuTimer.beginFrame();
  assert.equal(cpuTimer.hasSlot(), true);
  cpuTimer.destroy();
});

test('wgpu_pass_draw_ops short-circuits via hasSlot() past 32-pass capacity and passes pre-interned labels', () => {
  const mock = createMockWebGpu({ timestampQuery: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enablePassTimer: true,
    passTimerOptions: { maxPassesPerFrame: 32 },
  });
  proc.pipelines.set(10, { label: 'render-10' });
  proc._pipelineMeta.set(10, { isRealPack: true, expectsGroup0: false });
  proc.computePipelines.set(20, { label: 'compute-20' });

  const capturedLabels = [];
  const origGetTs = proc.passTimer.getPassTimestampWrites.bind(proc.passTimer);
  proc.passTimer.getPassTimestampWrites = (label, kind, hash) => {
    capturedLabels.push({ label, kind });
    return origGetTs(label, kind, hash);
  };
  let hashResolveCalls = 0;
  const origResolveHash = proc._resolveShaderHashForPipeline.bind(proc);
  proc._resolveShaderHashForPipeline = (...args) => {
    hashResolveCalls += 1;
    return origResolveHash(...args);
  };

  // Build 1 frame alternating 40 compute passes + 40 render passes = 80 passes (> 32 timer capacity).
  installRenderStatePackets(proc);
  const pkts = [encodePacket(1, 0)]; // BEGIN_FRAME
  for (let i = 0; i < 40; i += 1) {
    pkts.push(encodePacket(20, 4, (v, o) => v.setUint32(o, 20, true))); // SET_COMPUTE_PIPELINE
    pkts.push(
      encodePacket(21, 12, (v, o) => {
        v.setUint32(o, 1, true);
        v.setUint32(o + 4, 1, true);
        v.setUint32(o + 8, 1, true);
      })
    );
    pkts.push(encodePacket(9, 4, (v, o) => v.setUint32(o, 10, true))); // SET_PIPELINE
    pkts.push(
      encodePacket(6, 16, (v, o) => {
        v.setUint32(o, 3, true);
        v.setUint32(o + 4, 1, true);
        v.setUint32(o + 8, 0, true);
        v.setUint32(o + 12, 0, true);
      })
    );
  }
  pkts.push(encodePacket(7, 0)); // PRESENT

  proc.executeCommandBuffer(concatBytes(pkts));

  assert.equal(mock.calls.beginComputePass.length, 40);
  assert.equal(mock.calls.beginRenderPass.length, 40);
  assert.equal(
    capturedLabels.length,
    32,
    'hasSlot() must short-circuit passes #33..#80 before calling getPassTimestampWrites'
  );
  assert.equal(
    hashResolveCalls,
    32,
    'hasSlot() must short-circuit passes #33..#80 before resolving shader hashes'
  );
  let cIdx = 0;
  let rIdx = 0;
  for (const entry of capturedLabels) {
    if (entry.kind === 'compute') {
      assert.strictEqual(entry.label, PREINTERNED_COMPUTE_PASS_NAMES[cIdx]);
      cIdx += 1;
    } else {
      assert.strictEqual(entry.label, PREINTERNED_RENDER_PASS_NAMES[rIdx]);
      rIdx += 1;
    }
  }
  assert.equal(cIdx, 16);
  assert.equal(rIdx, 16);
  proc.destroy();
});

test('Auto-enabled GpuPassTimer defaults to 1-in-60 frame sampling and stays compatible with GpuPassTimestamps (?gpuPassTime)', () => {
  const mock = createMockWebGpu({ timestampQuery: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
  });
  assert.ok(proc.passTimer instanceof GpuPassTimer);
  assert.equal(proc.passTimer.sampleStride, 60);

  proc.pipelines.set(10, { label: 'render-10' });
  proc._pipelineMeta.set(10, { isRealPack: true, expectsGroup0: false });
  proc.computePipelines.set(20, { label: 'compute-20' });

  const frame = concatBytes([
    encodePacket(1, 0), // BEGIN_FRAME
    encodePacket(20, 4, (v, o) => v.setUint32(o, 20, true)),
    encodePacket(21, 12, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 1, true);
    }),
    encodePacket(9, 4, (v, o) => v.setUint32(o, 10, true)),
    encodePacket(6, 16, (v, o) => {
      v.setUint32(o, 3, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 0, true);
    }),
    encodePacket(7, 0), // PRESENT
  ]);

  // Frame 0: sampled by auto passTimer (resolveQuerySet + mapAsync run once).
  proc.executeCommandBuffer(frame);
  assert.equal(mock.calls.resolveQuerySet, 1);
  assert.equal(mock.calls.mapAsync, 1);
  assert.equal(mock.calls.beginComputePass[0].hasTs, true);
  assert.equal(mock.calls.beginRenderPass[0].hasTs, true);

  // Frames 1 & 2: unsampled -> zero resolveQuerySet / zero mapAsync!
  proc.executeCommandBuffer(frame);
  proc.executeCommandBuffer(frame);
  assert.equal(mock.calls.resolveQuerySet, 1);
  assert.equal(mock.calls.mapAsync, 1);
  assert.equal(mock.calls.beginComputePass[1].hasTs, false);
  assert.equal(mock.calls.beginRenderPass[1].hasTs, false);

  // Installing GpuPassTimestamps (?gpuPassTime=N) still timestamps passes on unsampled frames!
  const ts = new GpuPassTimestamps({ slowPassMs: 50, log: () => {} });
  assert.equal(ts.install(mock.device, proc), true);
  proc.executeCommandBuffer(frame);
  assert.ok(ts.submits >= 1);
  assert.equal(mock.calls.beginComputePass[3].hasTs, true);
  assert.equal(mock.calls.beginRenderPass[3].hasTs, true);

  proc.destroy();
});

test('beginExtensionRenderPass uses pre-interned labels, short-circuits past capacity, and supports legacy mock passTimer without hasSlot()', () => {
  const mock = createMockWebGpu({ timestampQuery: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enablePassTimer: true,
    passTimerOptions: { maxPassesPerFrame: 4 },
  });
  const captured = [];
  const origGetTs = proc.passTimer.getPassTimestampWrites.bind(proc.passTimer);
  proc.passTimer.getPassTimestampWrites = (label, kind, hash) => {
    captured.push(label);
    return origGetTs(label, kind, hash);
  };
  const ps = proc._presentState;
  ps.encoder = mock.device.createCommandEncoder();
  ps.timerSupported = true;
  ps.renderPassIdx = 0;

  for (let i = 0; i < 8; i += 1) {
    const desc = { colorAttachments: [{ view: {}, loadOp: 'load', storeOp: 'store' }] };
    proc._beginExtensionRenderPass(desc);
    proc._endPresentActivePass();
    assert.equal(Boolean(desc.timestampWrites), i < 4);
  }
  assert.equal(captured.length, 4, 'beginExtensionRenderPass must short-circuit past capacity');
  for (let i = 0; i < 4; i += 1) {
    assert.strictEqual(captured[i], PREINTERNED_RENDER_PASS_NAMES[i]);
  }

  // Legacy mock passTimer without hasSlot() / getPassLabel() continues to work seamlessly.
  const legacyLabels = [];
  proc.passTimer = {
    supported: true,
    getPassTimestampWrites(label) {
      legacyLabels.push(label);
      return { querySet: {}, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    },
  };
  ps.renderPassIdx = 0;
  const desc = { colorAttachments: [{ view: {}, loadOp: 'load', storeOp: 'store' }] };
  proc._beginExtensionRenderPass(desc);
  proc._endPresentActivePass();
  assert.ok(desc.timestampWrites);
  assert.deepEqual(legacyLabels, ['render_0']);

  proc.destroy();
});
