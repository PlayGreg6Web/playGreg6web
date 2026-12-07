import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const FGT = require('../web/workers/frame_graph_tracer.js');
const {
  DEFAULT_TRIGGER_PRESENT,
  DEFAULT_TRIGGER_DELAY_MS,
  LIGHT_FRAME_MAX_PASSES,
  HEAVY_3D_MIN_PASSES,
  HEAVY_3D_MIN_DRAWS_DISPATCHES,
  MAX_DAG_DEPTH,
  MAX_PROBE_TARGETS,
  BYTES_PER_BLOCK_SLICE,
  DISABLED_TRACER,
  resolveFrameGraphTraceConfig,
  isCopyCompatibleColorFormat,
  computeProbeRegions,
  computePixelLumaStats,
  estimateFrameComplexity,
  probeWrittenTargets,
  walkBackwardsFromSwapchain,
  sanitizeTraceReport,
  formatTraceLogLine,
  createFrameGraphTracer,
  installIfEnabled,
} = FGT;

// Encode JS float to IEEE-754 binary16 bits for RGBA16F tests.
function floatToHalfBits(val) {
  if (Number.isNaN(val)) return 0x7e00;
  if (val === Infinity) return 0x7c00;
  if (val === -Infinity) return 0xfc00;
  if (val === 0) return Object.is(val, -0) ? 0x8000 : 0x0000;
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const bits = u32[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = (bits >>> 13) & 0x03ff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}

function createMockReadbackDevice({ pixelFillByTexture, errorTextures = new Set() } = {}) {
  const buffersCreated = [];
  const copiedTextures = [];
  let submitCount = 0;
  let workDoneCount = 0;
  let mapCount = 0;
  const scopeStack = [];

  const device = {
    lost: new Promise(() => {}),
    pushErrorScope(filter) {
      scopeStack.push({ filter, error: null });
    },
    popErrorScope() {
      const top = scopeStack.pop();
      return Promise.resolve(top ? top.error : null);
    },
    createBuffer(desc) {
      const backing = new ArrayBuffer(desc.size);
      const buf = {
        size: desc.size,
        usage: desc.usage,
        label: desc.label,
        destroyed: false,
        _backing: backing,
        mapAsync: async () => {
          mapCount += 1;
        },
        getMappedRange: (off = 0, len = desc.size) => backing.slice(off, off + len),
        unmap() {},
        destroy() {
          this.destroyed = true;
        },
      };
      buffersCreated.push(buf);
      return buf;
    },
    createCommandEncoder() {
      const copies = [];
      return {
        copyTextureToBuffer(src, dst, size) {
          copiedTextures.push(src.texture);
          if (errorTextures.has(src.texture) && scopeStack.length > 0) {
            scopeStack[scopeStack.length - 1].error = { message: 'mock validation error' };
          }
          copies.push({ src, dst, size });
        },
        finish() {
          return { copies };
        },
      };
    },
    queue: {
      submit(cmdBuffers) {
        submitCount += 1;
        for (const cb of cmdBuffers) {
          for (const c of cb.copies) {
            if (errorTextures.has(c.src.texture)) continue;
            const filler = pixelFillByTexture ? pixelFillByTexture.get(c.src.texture) : null;
            if (typeof filler === 'function') {
              filler(new DataView(c.dst.buffer._backing), c.dst.offset, c.dst.bytesPerRow, c.size.width, c.size.height);
            }
          }
        }
      },
      async onSubmittedWorkDone() {
        workDoneCount += 1;
      },
    },
  };

  return {
    device,
    getStats: () => ({
      buffersCreated: buffersCreated.length,
      buffers: buffersCreated,
      copiedTextures,
      submitCount,
      workDoneCount,
      mapCount,
    }),
  };
}

test('disabled mode is a zero-cost no-op and does not mutate processor or passDispatch', async () => {
  for (const off of [undefined, null, false, 0, -1, '', '0', 'false', 'invalid']) {
    assert.equal(resolveFrameGraphTraceConfig(off), null);
  }

  const t0 = createFrameGraphTracer();
  const t1 = createFrameGraphTracer({ enabled: false });
  assert.equal(t0, DISABLED_TRACER);
  assert.equal(t1, DISABLED_TRACER);
  assert.equal(t0.enabled, false);
  assert.equal(t0.isEnabled(), false);
  assert.equal(t0.isArmed(), false);
  assert.equal(t0.isCapturing(), false);
  assert.equal(t0.shouldTrigger(99999, 9999999), false);
  assert.equal(t0.beginFrameCapture(), false);
  assert.equal(t0.beginPass({ kind: 'render' }), null);
  assert.equal(t0.recordPass({ kind: 'render' }), null);
  assert.equal(await t0.finishFrameCapture(), null);
  assert.equal(t0.getLastReport(), null);

  const origFlush = () => 'ok';
  const passDispatch = { flushPresent: origFlush };
  const processor = { _passDispatch: passDispatch };
  assert.equal(installIfEnabled({}, processor, 0), null);
  assert.equal(passDispatch.flushPresent, origFlush);
  assert.equal(processor._frameGraphTracer, undefined);
});

test('config resolution supports default trigger (1 => 360s or #4000) and explicit present N', () => {
  const defCfg = resolveFrameGraphTraceConfig(1);
  assert.equal(defCfg.mode, 'default');
  assert.equal(defCfg.triggerPresent, DEFAULT_TRIGGER_PRESENT);
  assert.equal(defCfg.triggerDelayMs, DEFAULT_TRIGGER_DELAY_MS);
  assert.equal(defCfg.count, 1);

  const defTracer = createFrameGraphTracer(1);
  assert.equal(defTracer.shouldTrigger(100, 1000), false);
  assert.equal(defTracer.shouldTrigger(DEFAULT_TRIGGER_PRESENT, 1000), true);
  assert.equal(defTracer.shouldTrigger(5, DEFAULT_TRIGGER_DELAY_MS), true);

  const expCfg = resolveFrameGraphTraceConfig('42');
  assert.equal(expCfg.mode, 'explicit');
  assert.equal(expCfg.triggerPresent, 42);
  assert.equal(expCfg.triggerDelayMs, Infinity);

  const expTracer = createFrameGraphTracer(42);
  assert.equal(expTracer.shouldTrigger(41, 9999999), false);
  assert.equal(expTracer.shouldTrigger(42, 0), true);
});

test('multi-pass DAG walk from swapchain pinpoints firstZeroOutputPasses and nonZeroProducers', () => {
  const passes = [
    // Pass 0: compute writes buffer 500
    {
      index: 0,
      kind: 'compute',
      pipelineId: 10,
      csHash: '0x1111aaaa',
      dispatchCount: 4,
      writtenBuffers: [500],
      readBuffers: [499],
    },
    // Pass 1: G-buffer render reads buffer 500, writes color 101 + depth 102 (probed NON-ZERO)
    {
      index: 1,
      kind: 'render',
      pipelineId: 20,
      vsHash: '0x2222bbbb',
      fsHash: '0x3333cccc',
      drawCount: 32,
      colorAttachments: [{ textureId: 101, format: 'rgba8unorm', width: 1280, height: 720, loadOp: 'clear', storeOp: 'store' }],
      depthAttachment: { textureId: 102, format: 'depth32float' },
      readBuffers: [500],
      readTextures: [],
    },
    // Pass 2: lighting render reads 101 + 102, writes HDR 103 (probed ALL ZERO!)
    {
      index: 2,
      kind: 'render',
      pipelineId: 30,
      vsHash: '0x4444dddd',
      fsHash: '0x5555eeee',
      drawCount: 1,
      colorAttachments: [{ textureId: 103, format: 'rgba16float', width: 1280, height: 720, loadOp: 'clear', storeOp: 'store' }],
      readTextures: [101, 102],
    },
    // Pass 3: swapchain blit reads 103, writes swapchain (probed ALL ZERO downstream of pass 2)
    {
      index: 3,
      kind: 'render',
      pipelineId: 40,
      vsHash: '0x6666ffff',
      fsHash: '0x77770000',
      drawCount: 1,
      colorAttachments: [{ textureId: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, loadOp: 'clear', storeOp: 'store' }],
      readTextures: [103],
    },
    // Pass 4: unrelated offscreen pass not feeding swapchain
    {
      index: 4,
      kind: 'render',
      pipelineId: 50,
      vsHash: '0x88881111',
      fsHash: '0x99992222',
      drawCount: 5,
      colorAttachments: [{ textureId: 999, format: 'rgba8unorm', width: 256, height: 256, loadOp: 'clear', storeOp: 'store' }],
    },
  ];

  const targetProbes = {
    '101': { textureId: 101, format: 'rgba8unorm', width: 1280, height: 720, nonZeroPixels: 240, totalPixels: 320, minLuma: 0.05, maxLuma: 0.85, hasNaN: false },
    '103': { textureId: 103, format: 'rgba16float', width: 1280, height: 720, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
    swapchain: { textureId: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
    '999': { textureId: 999, format: 'rgba8unorm', width: 256, height: 256, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
  };

  const dag = walkBackwardsFromSwapchain(passes, targetProbes);
  assert.deepEqual(dag.swapchainPassIndices, [3]);
  assert.deepEqual(
    dag.swapchainChain.map((n) => n.passIndex),
    [0, 1, 2, 3]
  );
  assert.equal(dag.maxDepthReached, 3);
  assert.equal(dag.cyclesSkipped, 0);
  assert.deepEqual(
    dag.nonZeroProducers.map((p) => p.passIndex),
    [1]
  );
  // Pinpoints lighting pass 2 (transition from non-zero pass 1 -> zero pass 2), not downstream blit pass 3
  assert.deepEqual(
    dag.firstZeroOutputPasses.map((p) => p.passIndex),
    [2]
  );
  assert.deepEqual(dag.firstZeroOutputPasses[0].reasons, ['all_zero_output']);
  assert.equal(dag.firstZeroOutputPasses[0].fsHash, '0x5555eeee');

  // If swapchain blit also has dummy bindings or skipped draws, it is flagged too.
  passes[3].dummyBindings = 2;
  passes[3].skippedDraws = 1;
  const dag2 = walkBackwardsFromSwapchain(passes, targetProbes);
  assert.deepEqual(
    dag2.firstZeroOutputPasses.map((p) => p.passIndex),
    [2, 3]
  );
  assert.ok(dag2.firstZeroOutputPasses[1].reasons.includes('dummy_bindings'));
  assert.ok(dag2.firstZeroOutputPasses[1].reasons.includes('skipped_draws'));
});

test('backwards DAG walk is cycle-safe and enforces depth <= 12', () => {
  // Feedback cycle: pass 0 reads T2 -> writes T1; pass 1 reads T1 -> writes T2; pass 2 reads T2 -> writes swapchain.
  const cyclicPasses = [
    { index: 0, kind: 'render', colorAttachments: [{ textureId: 1 }], readTextures: [2] },
    { index: 1, kind: 'render', colorAttachments: [{ textureId: 2 }], readTextures: [1] },
    { index: 2, kind: 'render', colorAttachments: [{ textureId: 'swapchain' }], readTextures: [2] },
  ];
  const cycDag = walkBackwardsFromSwapchain(cyclicPasses, {});
  assert.deepEqual(
    cycDag.swapchainChain.map((n) => n.passIndex),
    [0, 1, 2]
  );
  assert.ok(cycDag.cyclesSkipped >= 1);

  // Deep chain of 20 passes must cap at MAX_DAG_DEPTH (12).
  const deepPasses = [];
  for (let i = 0; i < 20; i += 1) {
    deepPasses.push({
      index: i,
      kind: 'render',
      colorAttachments: [{ textureId: i === 19 ? 'swapchain' : i + 100 }],
      readTextures: i > 0 ? [i - 1 + 100] : [],
    });
  }
  const deepDag = walkBackwardsFromSwapchain(deepPasses, {});
  assert.equal(deepDag.maxDepthReached, MAX_DAG_DEPTH);
  assert.equal(deepDag.swapchainChain.length, MAX_DAG_DEPTH + 1);
  assert.equal(deepDag.swapchainChain[0].passIndex, 19 - MAX_DAG_DEPTH);
});

test('pixel luma/nonZero/NaN stats for RGBA8, BGRA8, and RGBA16F formats', () => {
  // 1. RGBA8 black opaque clear (0,0,0,255) -> 0 non-zero pixels, luma 0
  const blackRgba8 = new Uint8Array(2 * 256); // 2 rows padded to 256 bytesPerRow, 2x2 pixels
  for (let y = 0; y < 2; y += 1) {
    for (let x = 0; x < 2; x += 1) {
      blackRgba8[y * 256 + x * 4 + 3] = 255;
    }
  }
  const blackStats = computePixelLumaStats(blackRgba8, 'rgba8unorm', 2, 2, 256);
  assert.deepEqual(blackStats, {
    nonZeroPixels: 0,
    totalPixels: 4,
    minLuma: 0,
    maxLuma: 0,
    hasNaN: false,
  });

  // 2. RGBA8 with 1 pure red (255,0,0,255) and 1 pure white (255,255,255,255)
  blackRgba8[0] = 255; // (0,0) red -> luma 0.2126
  blackRgba8[256] = 255;
  blackRgba8[257] = 255;
  blackRgba8[258] = 255; // (0,1) white -> luma 1.0
  const colorStats = computePixelLumaStats(blackRgba8, 'rgba8unorm', 2, 2, 256);
  assert.equal(colorStats.nonZeroPixels, 2);
  assert.equal(colorStats.totalPixels, 4);
  assert.equal(colorStats.minLuma, 0);
  assert.equal(colorStats.maxLuma, 1);
  assert.equal(colorStats.hasNaN, false);

  // 3. BGRA8 blue vs red swap check
  const bgra = new Uint8Array([0, 0, 255, 255]); // B=0, G=0, R=255 -> luma 0.2126
  const bgraStats = computePixelLumaStats(bgra, 'bgra8unorm', 1, 1, 4);
  assert.equal(bgraStats.nonZeroPixels, 1);
  assert.equal(bgraStats.minLuma, 0.2126);
  assert.equal(bgraStats.maxLuma, 0.2126);

  // 4. RGBA16F with HDR pixel (2.0, 2.0, 2.0, 1.0), black (-0.0, 0, 0, 1.0), and NaN pixel
  const f16Buf = new ArrayBuffer(3 * 8);
  const f16View = new DataView(f16Buf);
  // Pixel 0: (-0, 0, 0, 1) -> zero
  f16View.setUint16(0, floatToHalfBits(-0), true);
  f16View.setUint16(2, floatToHalfBits(0), true);
  f16View.setUint16(4, floatToHalfBits(0), true);
  f16View.setUint16(6, floatToHalfBits(1), true);
  // Pixel 1: HDR (2.0, 2.0, 2.0, 1.0) -> luma 2.0
  f16View.setUint16(8, floatToHalfBits(2.0), true);
  f16View.setUint16(10, floatToHalfBits(2.0), true);
  f16View.setUint16(12, floatToHalfBits(2.0), true);
  f16View.setUint16(14, floatToHalfBits(1.0), true);
  // Pixel 2: NaN in R channel
  f16View.setUint16(16, floatToHalfBits(NaN), true);
  f16View.setUint16(18, floatToHalfBits(0), true);
  f16View.setUint16(20, floatToHalfBits(0), true);
  f16View.setUint16(22, floatToHalfBits(1.0), true);

  const f16Stats = computePixelLumaStats(f16Buf, 'rgba16float', 3, 1, 24);
  assert.equal(f16Stats.totalPixels, 3);
  assert.equal(f16Stats.nonZeroPixels, 1);
  assert.equal(f16Stats.minLuma, 0);
  assert.equal(f16Stats.maxLuma, 2);
  assert.equal(f16Stats.hasNaN, true);

  // 5. All-NaN RGBA16F buffer -> minLuma/maxLuma null, hasNaN true
  const allNanBuf = new ArrayBuffer(8);
  new DataView(allNanBuf).setUint16(0, 0x7e00, true);
  const allNanStats = computePixelLumaStats(allNanBuf, 'rgba16float', 1, 1, 8);
  assert.deepEqual(allNanStats, { nonZeroPixels: 0, totalPixels: 1, minLuma: null, maxLuma: null, hasNaN: true });
});

test('probeWrittenTargets skips depth/MSAA/compressed/no-COPY_SRC, reuses 1 staging buffer, caps at 24', async () => {
  assert.equal(isCopyCompatibleColorFormat('rgba16float'), true);
  assert.equal(isCopyCompatibleColorFormat('depth32float'), false);
  assert.equal(isCopyCompatibleColorFormat('bc7-rgba-unorm'), false);
  assert.equal(computeProbeRegions(1280, 720).length, 5);
  assert.equal(computeProbeRegions(4, 4).length, 1);

  const validTex = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const badScopeTex = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const depthTex = { format: 'depth32float', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const msaaTex = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 4, dimension: '2d' };
  const noCopySrcTex = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x10, sampleCount: 1, dimension: '2d' };
  const bcTex = { format: 'bc7-rgba-unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };

  const fillMap = new Map();
  fillMap.set(validTex, (dv, offset) => {
    // Write one bright pixel in each copied block
    dv.setUint8(offset, 255);
    dv.setUint8(offset + 1, 255);
    dv.setUint8(offset + 2, 255);
    dv.setUint8(offset + 3, 255);
  });
  const mock = createMockReadbackDevice({ pixelFillByTexture: fillMap, errorTextures: new Set([badScopeTex]) });

  const targets = [
    { textureId: 1, texture: validTex },
    { textureId: 2, texture: badScopeTex },
    { textureId: 3, texture: depthTex },
    { textureId: 4, texture: msaaTex },
    { textureId: 5, texture: noCopySrcTex },
    { textureId: 6, texture: bcTex },
  ];
  // Add 30 more valid textures to verify the 24-target cap
  for (let id = 100; id < 130; id += 1) {
    targets.push({ textureId: id, texture: { format: 'rgba8unorm', width: 8, height: 8, usage: 0x11, sampleCount: 1, dimension: '2d' } });
  }

  const res = await probeWrittenTargets(mock.device, targets);
  const stats = mock.getStats();
  assert.equal(stats.buffersCreated, 1); // single reusable staging buffer
  assert.equal(stats.submitCount, 1);
  assert.equal(stats.workDoneCount, 1);
  assert.equal(stats.mapCount, 1);
  assert.ok(!stats.copiedTextures.includes(depthTex));
  assert.ok(!stats.copiedTextures.includes(msaaTex));
  assert.ok(!stats.copiedTextures.includes(noCopySrcTex));
  assert.ok(!stats.copiedTextures.includes(bcTex));
  // 24 planned minus 1 validation-error texture = 23 probed
  assert.equal(res.probedCount, MAX_PROBE_TARGETS - 1);
  assert.equal(res.targetProbes['1'].nonZeroPixels, 5); // 1 bright pixel in each of 5 blocks
  assert.equal(res.targetProbes['1'].totalPixels, 320); // 5 * 8 * 8
  assert.equal(res.targetProbes['2'], undefined); // isolated validation error skipped cleanly
  assert.ok(res.stagingBuffer.size >= MAX_PROBE_TARGETS * 5 * BYTES_PER_BLOCK_SLICE);
});

test('sanitized JSON formatting strips unsafe strings and auto-disarms after 1 capture', async () => {
  const logs = [];
  const tracer = createFrameGraphTracer({
    enabled: true,
    triggerPresent: 10,
    count: 1,
    logFn: (line) => logs.push(line),
    now: () => 5000,
  });

  assert.equal(tracer.isArmed(), true);
  assert.equal(tracer.beginFrameCapture({ frameIndex: 10, presentCount: 10, elapsedMs: 5000 }), true);
  tracer.recordPass({
    kind: 'render',
    pipelineId: 7,
    vsHash: '0xdeadbeef',
    fsHash: 'C:\\secret\\game_shader_name.hlsl', // unsafe non-hex string MUST be stripped!
    drawCount: 3,
    colorAttachments: [
      { textureId: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, loadOp: 'clear', storeOp: 'store', label: 'SECRET_GAME_RT' },
    ],
    readTextures: [11, 11, 12],
    readBuffers: [21, 21],
  });

  const report = await tracer.finishFrameCapture(null, null, {
    targetProbes: {
      swapchain: { textureId: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
    },
  });

  assert.equal(logs.length, 1);
  assert.ok(logs[0].startsWith('[frame_graph_trace] '));
  assert.equal(logs[0].includes('SECRET_GAME_RT'), false);
  assert.equal(logs[0].includes('game_shader_name'), false);
  const parsed = JSON.parse(logs[0].slice('[frame_graph_trace] '.length));
  assert.equal(parsed.passes[0].vsHash, '0xdeadbeef');
  assert.equal(parsed.passes[0].fsHash, null);
  assert.deepEqual(parsed.passes[0].readTextures, [11, 12]);
  assert.deepEqual(parsed.passes[0].readBuffers, [21]);
  assert.equal(parsed.firstZeroOutputPasses.length, 1);
  assert.equal(report.passCount, 1);

  // Auto-disarmed after 1 capture
  assert.equal(tracer.isArmed(), false);
  assert.equal(tracer.shouldTrigger(11, 999999), false);
  assert.equal(tracer.beginFrameCapture(), false);

  // Direct formatTraceLogLine + sanitizeTraceReport sanity check
  const directLine = formatTraceLogLine(sanitizeTraceReport(parsed));
  assert.ok(directLine.startsWith('[frame_graph_trace] '));
});

test('installIfEnabled hooks processor._passDispatch for target present, reads GPU targets, and restores hooks on disarm', async () => {
  const logs = [];
  const offscreenTex = { format: 'rgba16float', width: 32, height: 32, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const swapTex = { format: 'bgra8unorm', width: 32, height: 32, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const fillMap = new Map();
  // Offscreen RT 77 has non-zero HDR pixels; swapchain is all black!
  fillMap.set(offscreenTex, (dv, offset) => {
    dv.setUint16(offset, floatToHalfBits(0.75), true);
    dv.setUint16(offset + 2, floatToHalfBits(0.5), true);
    dv.setUint16(offset + 4, floatToHalfBits(0.25), true);
    dv.setUint16(offset + 6, floatToHalfBits(1.0), true);
  });
  const mock = createMockReadbackDevice({ pixelFillByTexture: fillMap });

  class MockPassDispatch {
    constructor() {
      this._frameGraphTracer = null;
      this._viewDimGuardTracker = { viewDimDummySubstitutions: 0, sampleTypeDummySubstitutions: 0 };
      this._noPipelineDispatchSkips = 0;
      this._overLimitDispatchSkips = 0;
      this._bglMismatchDispatchSkips = 0;
      this._indirectValidationSkips = 0;
    }
    attachFrameGraphTracer(t) {
      this._frameGraphTracer = t && t.enabled ? t : null;
      return this._frameGraphTracer;
    }
    ensurePresentComputePass(proc) {
      const pass = { dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
      proc._presentState.activePass = pass;
      proc._presentState.activePassKind = 'compute';
      return pass;
    }
    beginExtensionRenderPass(proc) {
      const pass = { draw() {}, drawIndexed() {}, drawIndirect() {}, drawIndexedIndirect() {}, end() {} };
      proc._presentState.activePass = pass;
      proc._presentState.activePassKind = 'render';
      return pass;
    }
    ensurePresentRenderPass(proc) {
      const pass = { draw() {}, drawIndexed() {}, drawIndirect() {}, drawIndexedIndirect() {}, end() {} };
      proc._presentState.activePass = pass;
      proc._presentState.activePassKind = 'render';
      return pass;
    }
    executePresentRenderDraw(proc, _op, _cmd, _idx, indBuf) {
      const pass = proc._presentState.activePass;
      if (proc._simulateSkipNextDraw) {
        proc._simulateSkipNextDraw = false;
        return;
      }
      if (indBuf) pass.drawIndirect();
      else pass.draw();
      proc._drawCallCount += 1;
    }
    passSetBindGroup() {}
    endPresentActivePass(proc) {
      proc._presentState.activePass = null;
      proc._presentState.activePassKind = null;
    }
    flushPresent(proc) {
      proc.frameCount += 1;
      proc._presentCount += 1;
      const target = proc._presentSurface.acquirePresentTarget();
      proc._presentState.swapchainTexture = target.canvasTexture;

      // 1. Compute pass writing buffer 900
      proc._presentState.activeComputePipelineId = 1;
      proc._presentState.activeGroupIds = [10, 0, 0, 0];
      proc._presentState.activeGroupDescs = [{ entries: [{ bufferId: 900, type: 'storage' }] }, null, null, null];
      const cp = this.ensurePresentComputePass(proc, 1);
      cp.dispatchWorkgroups(8, 8, 1);
      this.endPresentActivePass(proc);

      // 2. Offscreen render pass reading buffer 900, writing tex 77 (non-zero!)
      proc._presentState.activePipelineId = 2;
      proc._presentState.activeGroupIds = [11, 0, 0, 0];
      proc._presentState.activeGroupDescs = [{ entries: [{ bufferId: 900, type: 'read-only-storage' }] }, null, null, null];
      this.beginExtensionRenderPass(proc, {
        colorAttachments: [{ textureId: 77, view: { texture: offscreenTex }, loadOp: 'clear', storeOp: 'store' }],
      });
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);

      // 3. Swapchain blit reading tex 77 with 1 dummy binding -> produces black swapchain!
      proc._presentState.activePipelineId = 3;
      proc._presentState.activeGroupIds = [12, 0, 0, 0];
      proc._presentState.activeGroupDescs = [
        { entries: [{ textureId: 77, type: 'texture' }, { binding: 2, entryUsedDummy: true }] },
        null,
        null,
        null,
      ];
      this.ensurePresentRenderPass(proc, 3);
      this.passSetBindGroup(proc, proc._presentState.activePass, 0, null, null);
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);
    }
  }

  const passDispatch = new MockPassDispatch();
  const processor = {
    device: mock.device,
    frameCount: 0,
    _presentCount: 0,
    _drawCallCount: 0,
    _skippedDrawCount: 0,
    _pendingAsyncPipelineSkips: 0,
    _passDispatch: passDispatch,
    _presentSurface: { acquirePresentTarget: () => ({ canvasTexture: swapTex, swapchainTexture: swapTex }) },
    _presentState: {
      activePass: null,
      activePassKind: null,
      activePipelineId: null,
      activeComputePipelineId: null,
      activeGroupIds: [0, 0, 0, 0],
      activeGroupDescs: [null, null, null, null],
      activeGroupBindGroups: [null, null, null, null],
      activeRenderPassAttachments: [],
      swapchainTexture: null,
      renderPassOpened: false,
    },
    textures: new Map([[77, offscreenTex]]),
    buffers: new Map([[900, {}]]),
    _pipelineMeta: new Map([
      [2, { vsHash: '0xaaaa0002', fsHash: '0xbbbb0002' }],
      [3, { vsHash: '0xaaaa0003', fsHash: '0xbbbb0003' }],
    ]),
    _computePipelineMeta: new Map([[1, { csHash: '0xcccc0001' }]]),
  };

  const tracer = installIfEnabled(mock.device, processor, 3, { logFn: (line) => logs.push(line), now: () => 1234 });
  assert.ok(tracer && tracer.enabled);
  assert.equal(passDispatch._frameGraphTracer, tracer);

  // Presents 1 & 2 should not trigger capture
  passDispatch.flushPresent(processor);
  passDispatch.flushPresent(processor);
  assert.equal(logs.length, 0);
  assert.equal(tracer.isArmed(), true);

  // Present 3 triggers 1-frame capture
  passDispatch.flushPresent(processor);
  assert.ok(processor._lastFrameGraphTracePromise);
  const report = await processor._lastFrameGraphTracePromise;
  assert.ok(report);
  assert.equal(logs.length, 1);
  assert.equal(report.passCount, 3);
  assert.equal(report.passes[0].kind, 'compute');
  assert.equal(report.passes[0].csHash, '0xcccc0001');
  assert.equal(report.passes[0].dispatchCount, 1);
  assert.equal(report.passes[1].colorAttachments[0].textureId, 77);
  assert.equal(report.passes[1].drawCount, 1);
  assert.equal(report.passes[2].colorAttachments[0].textureId, 'swapchain');
  assert.equal(report.passes[2].dummyBindings, 1); // deduplicated despite multiple bind group snapshots!
  assert.deepEqual(
    report.nonZeroProducers.map((p) => p.passIndex),
    [1]
  );
  assert.deepEqual(
    report.firstZeroOutputPasses.map((p) => p.passIndex),
    [2]
  );
  assert.ok(report.firstZeroOutputPasses[0].reasons.includes('all_zero_output'));
  assert.ok(report.firstZeroOutputPasses[0].reasons.includes('dummy_bindings'));

  // Automatically disarmed: hook removed from passDispatch, staging buffer destroyed, present 4 is a no-op
  assert.equal(tracer.isArmed(), false);
  assert.equal(Object.prototype.hasOwnProperty.call(passDispatch, 'flushPresent'), false);
  assert.equal(passDispatch._frameGraphTracer, null);
  assert.equal(mock.getStats().buffers[0].destroyed, true);

  passDispatch.flushPresent(processor);
  assert.equal(logs.length, 1);
});

test('swapchain sentinel textureId === 0, isSwapchain, and null-format 0x0 attachments drive full backwards DAG walk', () => {
  // Mirrors live overnight-wave2-run1c pass structure where pass #5 wrote textureId: 0 (format: null, 0x0)
  // and read textures [4, 2] written by earlier passes.
  const passes = [
    {
      index: 0,
      kind: 'render',
      pipelineId: 11,
      vsHash: '0x11110001',
      fsHash: '0x22220001',
      drawCount: 4,
      colorAttachments: [{ texId: 4, format: 'rgba8unorm', width: 3840, height: 2160, loadOp: 'clear', storeOp: 'store' }],
    },
    {
      index: 1,
      kind: 'render',
      pipelineId: 12,
      vsHash: '0x11110002',
      fsHash: '0x22220002',
      drawCount: 2,
      colorAttachments: [{ viewTexId: 2, format: 'rgba8unorm', width: 3840, height: 2160, loadOp: 'clear', storeOp: 'store' }],
      readTextures: [4],
    },
    {
      index: 5,
      kind: 'render',
      pipelineId: 15,
      vsHash: '0x11110005',
      fsHash: '0x22220005',
      drawCount: 1,
      colorAttachments: [{ textureId: 0, format: null, width: 0, height: 0, loadOp: 'clear', storeOp: 'store' }],
      readTextures: [4, 2],
    },
  ];
  const targetProbes = {
    '4': { textureId: 4, format: 'rgba8unorm', width: 3840, height: 2160, nonZeroPixels: 128, totalPixels: 320, minLuma: 0.1, maxLuma: 0.9, hasNaN: false },
    '2': { textureId: 2, format: 'rgba8unorm', width: 3840, height: 2160, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
    '0': { textureId: 0, format: 'bgra8unorm', width: 3840, height: 2160, nonZeroPixels: 0, totalPixels: 320, minLuma: 0, maxLuma: 0, hasNaN: false },
  };

  const dag = walkBackwardsFromSwapchain(passes, targetProbes);
  assert.deepEqual(dag.swapchainPassIndices, [5]);
  assert.deepEqual(dag.swapchainChain.map((n) => n.passIndex), [0, 1, 5]);
  assert.deepEqual(dag.nonZeroProducers.map((p) => p.passIndex), [0]);
  assert.deepEqual(dag.firstZeroOutputPasses.map((p) => p.passIndex), [1, 5]);

  const sanitized = sanitizeTraceReport({ passes, targetProbes });
  assert.equal(sanitized.probedTargetCount, 3);
  assert.deepEqual(sanitized.swapchainPassIndices, [5]);
  assert.equal(sanitized.passes[0].colorAttachments[0].textureId, 4);
  assert.equal(sanitized.passes[1].colorAttachments[0].textureId, 2);
  assert.equal(sanitized.passes[2].colorAttachments[0].textureId, 'swapchain');
  assert.ok(sanitized.targetProbes.swapchain);

  // Explicit isSwapchain: true and omitted-id null-format 0x0 attachments also classify as swapchain.
  const dagFlag = walkBackwardsFromSwapchain(
    [
      { index: 0, kind: 'render', colorAttachments: [{ id: 88, format: 'rgba8unorm', width: 64, height: 64 }] },
      { index: 1, kind: 'render', colorAttachments: [{ textureId: 99, isSwapchain: true }], readTextures: [88] },
      { index: 2, kind: 'render', colorAttachments: [{ format: null, width: 0, height: 0 }], readTextures: [88] },
    ],
    {}
  );
  assert.deepEqual(dagFlag.swapchainPassIndices, [1, 2]);
  assert.deepEqual(dagFlag.swapchainChain.map((n) => n.passIndex), [0, 1, 2]);
});

test('real BeginRenderPass descriptors from wgpu_pass_dispatch resolve real non-zero textureIds and swapchain pass', async () => {
  const logs = [];
  const tex4 = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const tex2 = { format: 'rgba8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const tex4128 = { format: 'rgba16float', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const depthTex = { format: 'depth32float', width: 64, height: 64, usage: 0x10, sampleCount: 1, dimension: '2d' };
  const swapTex = { format: 'bgra8unorm', width: 64, height: 64, usage: 0x11, sampleCount: 1, dimension: '2d' };
  // Native-style swapchainView has no .texture or .textureId properties (matches Chrome getCurrentTexture().createView()).
  const swapView = { label: 'native_swapchain_view' };
  // Real attachTextureViewOwner view: only non-enumerable _wgpuOwnerTexture / texture, NO textureId!
  const viewTex4 = {};
  Object.defineProperty(viewTex4, '_wgpuOwnerTexture', { value: tex4, enumerable: false });
  const viewDepth = {};
  Object.defineProperty(viewDepth, '_wgpuOwnerTexture', { value: depthTex, enumerable: false });
  const bareViewTex2 = { label: 'native_view_tex2' };

  const fillMap = new Map();
  // Texture 4 is bright; textures 2, 4128, and swapchain are black!
  fillMap.set(tex4, (dv, offset) => {
    dv.setUint8(offset, 200);
    dv.setUint8(offset + 1, 180);
    dv.setUint8(offset + 2, 160);
    dv.setUint8(offset + 3, 255);
  });
  const mock = createMockReadbackDevice({ pixelFillByTexture: fillMap });

  class RealShapePassDispatch {
    constructor() {
      this._frameGraphTracer = null;
    }
    attachFrameGraphTracer(t) {
      this._frameGraphTracer = t && t.enabled ? t : null;
      return this._frameGraphTracer;
    }
    beginExtensionRenderPass(proc, _descriptor) {
      const pass = { draw() {}, drawIndexed() {}, end() {} };
      proc._presentState.activePass = pass;
      proc._presentState.activePassKind = 'render';
      // Matches real wgpu_pass_draw_ops.js: activeRenderPassAttachments is empty until
      // _updatePassFormatsFromDecodedBeginRenderPass runs right after beginExtensionRenderPass!
      proc._presentState.activeRenderPassAttachments = [];
      return pass;
    }
    _updatePassFormatsFromDecodedBeginRenderPass(proc, decoded) {
      const atts = [];
      if (decoded && Array.isArray(decoded.colors)) {
        for (const c of decoded.colors) {
          atts.push({ isColor: true, textureId: c.textureId, texture: proc.textures.get(c.textureId) || null });
        }
      }
      proc._presentState.activeRenderPassAttachments = atts;
    }
    ensurePresentRenderPass(proc) {
      const pass = { draw() {}, end() {} };
      proc._presentState.activePass = pass;
      proc._presentState.activePassKind = 'render';
      return pass;
    }
    ensurePresentComputePass() { return null; }
    executePresentRenderDraw(proc) {
      proc._presentState.activePass.draw();
      proc._drawCallCount += 1;
    }
    passSetBindGroup() {}
    endPresentActivePass(proc) {
      proc._presentState.activePass = null;
      proc._presentState.activePassKind = null;
    }
    flushPresent(proc) {
      proc.frameCount += 1;
      proc._presentCount += 1;
      const target = proc._presentSurface.acquirePresentTarget();
      proc._presentState.swapchainTexture = target.swapchainTexture;
      proc._presentState.swapchainView = target.swapchainView;

      // Pass 0: native view with _wgpuOwnerTexture only (no textureId on descriptor) -> resolves real ID 4 + depth 4129 via texRev!
      proc._presentState.activePipelineId = 101;
      proc._presentState.activeGroupDescs = [null, null, null, null];
      this.beginExtensionRenderPass(proc, {
        colorAttachments: [{ view: viewTex4, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: viewDepth },
      });
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);

      // Pass 1: bare native view (no .texture) whose real textureId 2 arrives via _updatePassFormatsFromDecodedBeginRenderPass!
      proc._presentState.activePipelineId = 102;
      proc._presentState.activeGroupDescs = [{ entries: [{ textureId: 4, type: 'texture' }] }, null, null, null];
      this.beginExtensionRenderPass(proc, {
        colorAttachments: [{ view: bareViewTex2, loadOp: 'clear', storeOp: 'store' }],
      });
      this._updatePassFormatsFromDecodedBeginRenderPass(proc, {
        colors: [{ textureId: 2, loadOp: 'clear', storeOp: 'store', view: {} }],
        depthStencil: null,
      });
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);

      // Pass 2: descriptor using texId / viewTexId aliases -> resolves 4128!
      proc._presentState.activePipelineId = 103;
      proc._presentState.activeGroupDescs = [{ entries: [{ textureId: 2, type: 'texture' }] }, null, null, null];
      this.beginExtensionRenderPass(proc, {
        colorAttachments: [{ viewTexId: 4128, view: { label: 'hdr_view' }, loadOp: 'clear', storeOp: 'store' }],
      });
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);

      // Pass 3: swapchain composite via BeginRenderPass using native swapView (no .texture, no .textureId) + decoded 0xffffffff!
      proc._presentState.activePipelineId = 104;
      proc._presentState.activeGroupDescs = [{ entries: [{ textureId: 4, type: 'texture' }, { textureId: 2, type: 'texture' }] }, null, null, null];
      this.beginExtensionRenderPass(proc, {
        colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store' }],
      });
      this._updatePassFormatsFromDecodedBeginRenderPass(proc, {
        colors: [{ textureId: 0xffffffff, loadOp: 'clear', storeOp: 'store', view: {} }],
        depthStencil: null,
      });
      this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
      this.endPresentActivePass(proc);
    }
  }

  const passDispatch = new RealShapePassDispatch();
  const processor = {
    device: mock.device,
    frameCount: 0,
    _presentCount: 0,
    _drawCallCount: 0,
    _viewportWidth: 64,
    _viewportHeight: 64,
    _swapchainFormat: 'bgra8unorm',
    _passDispatch: passDispatch,
    _presentSurface: {
      acquirePresentTarget: () => ({ canvasTexture: swapTex, swapchainTexture: swapTex, canvasView: swapView, swapchainView: swapView }),
    },
    _presentState: {
      activePass: null, activePassKind: null, activePipelineId: null, activeComputePipelineId: null,
      activeGroupIds: [0, 0, 0, 0], activeGroupDescs: [null, null, null, null], activeGroupBindGroups: [null, null, null, null],
      activeRenderPassAttachments: [], swapchainTexture: null, swapchainView: null, renderPassOpened: false,
    },
    textures: new Map([[2, tex2], [4, tex4], [4128, tex4128], [4129, depthTex]]),
    buffers: new Map(),
    _pipelineMeta: new Map([
      [101, { vsHash: '0x0000a101', fsHash: '0x0000b101' }],
      [102, { vsHash: '0x0000a102', fsHash: '0x0000b102' }],
      [103, { vsHash: '0x0000a103', fsHash: '0x0000b103' }],
      [104, { vsHash: '0x0000a104', fsHash: '0x0000b104' }],
    ]),
  };

  installIfEnabled(mock.device, processor, 2, { logFn: (line) => logs.push(line), now: () => 2000 });
  passDispatch.flushPresent(processor);
  assert.equal(logs.length, 0);
  passDispatch.flushPresent(processor);
  const report = await processor._lastFrameGraphTracePromise;
  assert.ok(report);
  assert.equal(report.passCount, 4);
  assert.equal(report.passes[0].colorAttachments[0].textureId, 4);
  assert.equal(report.passes[0].depthAttachment.textureId, 4129);
  assert.equal(report.passes[1].colorAttachments[0].textureId, 2);
  assert.equal(report.passes[2].colorAttachments[0].textureId, 4128);
  assert.equal(report.passes[3].colorAttachments[0].textureId, 'swapchain');
  assert.equal(report.passes[3].colorAttachments[0].format, 'bgra8unorm');
  assert.equal(report.passes[3].colorAttachments[0].width, 64);
  assert.deepEqual(report.swapchainPassIndices, [3]);
  assert.equal(report.probedTargetCount, 4); // swapchain, 4128, 2, 4
  assert.deepEqual(report.nonZeroProducers.map((p) => p.passIndex), [0]);
  assert.deepEqual(report.firstZeroOutputPasses.map((p) => p.passIndex), [1, 3]);
});

test('default ?frameGraphTrace=1 re-arms once for first heavy 3D frame (passCount >= 20) after light UI capture and disarms after 3D capture', async () => {
  assert.equal(LIGHT_FRAME_MAX_PASSES, 15);
  assert.equal(HEAVY_3D_MIN_PASSES, 20);
  assert.equal(HEAVY_3D_MIN_DRAWS_DISPATCHES, 50);

  const logs = [];
  const tex4 = { format: 'rgba8unorm', width: 16, height: 16, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const swapTex = { format: 'bgra8unorm', width: 16, height: 16, usage: 0x11, sampleCount: 1, dimension: '2d' };
  const swapView = { label: 'swap_view' };
  const fillMap = new Map();
  fillMap.set(tex4, (dv, offset) => {
    dv.setUint8(offset, 255); dv.setUint8(offset + 1, 255); dv.setUint8(offset + 2, 255); dv.setUint8(offset + 3, 255);
  });
  const mock = createMockReadbackDevice({ pixelFillByTexture: fillMap });

  const makePassCmds = (nPasses) => {
    const cmds = [];
    for (let i = 0; i < nPasses; i += 1) {
      cmds.push({ type: 'renderState', kind: 'beginRenderPass', _wgpuMeta: { kind: 'beginRenderPass' } });
      cmds.push({ type: 'draw' });
    }
    return cmds;
  };

  let nextFramePasses = 6;
  class MultiPhasePassDispatch {
    constructor() { this._frameGraphTracer = null; }
    attachFrameGraphTracer(t) { this._frameGraphTracer = t && t.enabled ? t : null; return this._frameGraphTracer; }
    beginExtensionRenderPass(proc) {
      const pass = { draw() {}, end() {} };
      proc._presentState.activePass = pass; proc._presentState.activePassKind = 'render';
      return pass;
    }
    ensurePresentRenderPass(proc) { return this.beginExtensionRenderPass(proc); }
    ensurePresentComputePass() { return null; }
    executePresentRenderDraw(proc) { proc._presentState.activePass.draw(); proc._drawCallCount += 1; }
    passSetBindGroup() {}
    endPresentActivePass(proc) { proc._presentState.activePass = null; proc._presentState.activePassKind = null; }
    flushPresent(proc) {
      proc.frameCount += 1;
      proc._presentCount += 1;
      const target = proc._presentSurface.acquirePresentTarget();
      proc._presentState.swapchainTexture = target.swapchainTexture;
      proc._presentState.swapchainView = target.swapchainView;
      for (let i = 0; i < nextFramePasses; i += 1) {
        const isLast = i === nextFramePasses - 1;
        proc._presentState.activePipelineId = isLast ? 2 : 1;
        proc._presentState.activeGroupDescs = isLast ? [{ entries: [{ textureId: 4, type: 'texture' }] }, null, null, null] : [null, null, null, null];
        this.beginExtensionRenderPass(proc, isLast
          ? { colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store' }] }
          : { colorAttachments: [{ textureId: 4, view: { texture: tex4 }, loadOp: 'clear', storeOp: 'store' }] });
        this.executePresentRenderDraw(proc, 'Draw', {}, false, null);
        this.endPresentActivePass(proc);
      }
    }
  }

  const passDispatch = new MultiPhasePassDispatch();
  const processor = {
    device: mock.device,
    frameCount: 3999,
    _presentCount: 3999,
    _drawCallCount: 0,
    _passCommands: makePassCmds(6),
    _passDispatch: passDispatch,
    _presentSurface: { acquirePresentTarget: () => ({ canvasTexture: swapTex, swapchainTexture: swapTex, canvasView: swapView, swapchainView: swapView }) },
    _presentState: {
      activePass: null, activePassKind: null, activePipelineId: null, activeComputePipelineId: null,
      activeGroupIds: [0, 0, 0, 0], activeGroupDescs: [null, null, null, null], activeGroupBindGroups: [null, null, null, null],
      activeRenderPassAttachments: [], swapchainTexture: null, swapchainView: null, renderPassOpened: false,
    },
    textures: new Map([[4, tex4]]),
    buffers: new Map(),
    _pipelineMeta: new Map([[1, { vsHash: '0xaa01', fsHash: '0xbb01' }], [2, { vsHash: '0xaa02', fsHash: '0xbb02' }]]),
  };

  const tracer = installIfEnabled(mock.device, processor, 1, { logFn: (line) => logs.push(line), now: () => 163000 });
  assert.equal(tracer.config.mode, 'default');
  assert.equal(tracer.config.autoFollowup3d, true);
  assert.equal(tracer.isAwaiting3d(), false);

  // Present 4000: light 6-pass UI frame -> captures #1 AND auto-rearms once for 3D!
  passDispatch.flushPresent(processor);
  const uiReport = await processor._lastFrameGraphTracePromise;
  assert.equal(logs.length, 1);
  assert.equal(uiReport.captureIndex, 1);
  assert.equal(uiReport.passCount, 6);
  assert.deepEqual(uiReport.swapchainPassIndices, [5]);
  assert.ok(uiReport.probedTargetCount >= 2);
  assert.equal(tracer.isArmed(), true);
  assert.equal(tracer.isAwaiting3d(), true);

  // Presents 4001 & 4002: still light UI frames -> zero overhead, no capture!
  processor._lastFrameGraphTracePromise = null;
  passDispatch.flushPresent(processor);
  passDispatch.flushPresent(processor);
  assert.equal(logs.length, 1);
  assert.equal(processor._lastFrameGraphTracePromise, null);
  assert.equal(tracer.isArmed(), true);

  // Present 4003: first heavy 3D frame (22 passes) -> triggers capture #2, then disarms completely!
  nextFramePasses = 22;
  processor._passCommands = makePassCmds(22);
  passDispatch.flushPresent(processor);
  const worldReport = await processor._lastFrameGraphTracePromise;
  assert.equal(logs.length, 2);
  assert.equal(worldReport.captureIndex, 2);
  assert.equal(worldReport.passCount, 22);
  assert.deepEqual(worldReport.swapchainPassIndices, [21]);
  assert.ok(worldReport.probedTargetCount >= 2);
  assert.equal(tracer.isArmed(), false);
  assert.equal(tracer.isAwaiting3d(), false);
  assert.equal(Object.prototype.hasOwnProperty.call(passDispatch, 'flushPresent'), false);
  assert.equal(mock.getStats().buffersCreated, 1); // reused 1 staging buffer across both captures
  assert.equal(mock.getStats().buffers[0].destroyed, true);

  // Subsequent 3D frames are complete no-ops
  passDispatch.flushPresent(processor);
  assert.equal(logs.length, 2);
});

test('?frameGraphTrace=3d mode and estimateFrameComplexity trigger on first heavy 3D frame only', async () => {
  const cfg3d = resolveFrameGraphTraceConfig('3d');
  assert.equal(cfg3d.mode, '3d');
  assert.equal(cfg3d.autoFollowup3d, false);
  assert.equal(cfg3d.minPassCount3d, 20);
  assert.equal(cfg3d.minDrawDispatch3d, 50);
  assert.equal(resolveFrameGraphTraceConfig('3D').mode, '3d');

  // estimateFrameComplexity checks both >= 20 passes and >= 50 draws+dispatches
  assert.equal(estimateFrameComplexity({ _passCommands: [{ type: 'renderState', kind: 'beginRenderPass' }, { type: 'draw' }] }).isHeavy3d, false);
  const drawHeavyCmds = [{ type: 'renderState', kind: 'beginRenderPass' }];
  for (let i = 0; i < 30; i += 1) drawHeavyCmds.push({ type: 'drawIndexed' });
  for (let i = 0; i < 20; i += 1) drawHeavyCmds.push({ type: 'dispatchCompute' });
  assert.equal(estimateFrameComplexity({ _passCommands: drawHeavyCmds }).isHeavy3d, true);

  const logs = [];
  const tracer3d = createFrameGraphTracer('3d', { logFn: (line) => logs.push(line), now: () => 5000 });
  assert.equal(tracer3d.isArmed(), true);
  assert.equal(tracer3d.isAwaiting3d(), true);
  assert.equal(tracer3d.shouldTrigger(4000, 999999, { passCount: 6, drawCount: 10 }), false);
  assert.equal(tracer3d.shouldTrigger(12, 1000, { passCount: 20, drawCount: 1 }), true);
  assert.equal(tracer3d.shouldTrigger(12, 1000, { passCount: 4, drawCount: 30, dispatchCount: 20 }), true);

  tracer3d.beginFrameCapture({ presentCount: 12, frameIndex: 12, elapsedMs: 1000 });
  tracer3d.recordPass({ kind: 'render', drawCount: 50, colorAttachments: [{ textureId: 0, format: null, width: 0, height: 0 }] });
  const rep = await tracer3d.finishFrameCapture(null, null, { targetProbes: {} });
  assert.equal(logs.length, 1);
  assert.deepEqual(rep.swapchainPassIndices, [0]);
  assert.equal(tracer3d.isArmed(), false);

  // Default mode does NOT re-arm when capture #1 already has >= 15 passes
  const logs2 = [];
  const defHeavy = createFrameGraphTracer(1, { logFn: (line) => logs2.push(line), now: () => 1000 });
  defHeavy.beginFrameCapture({ presentCount: 4000, frameIndex: 4000, elapsedMs: 1000 });
  for (let i = 0; i < 16; i += 1) {
    defHeavy.recordPass({ kind: 'render', colorAttachments: [{ textureId: i === 15 ? 'swapchain' : i + 10 }] });
  }
  await defHeavy.finishFrameCapture(null, null, { targetProbes: {} });
  assert.equal(logs2.length, 1);
  assert.equal(defHeavy.isArmed(), false);
  assert.equal(defHeavy.isAwaiting3d(), false);
});
