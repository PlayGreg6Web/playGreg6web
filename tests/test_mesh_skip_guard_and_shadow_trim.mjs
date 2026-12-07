// Wave 7C (R21 P0 #4 + R26 Rank 2 safe half, refs #2419):
//   1. Guard mesh-draw (`pipeMeta.isMeshDraw`) against stale `ms_out` after any skipped
//      `dispatchCompute` / `dispatchIndirect` in both `flushPresent` and `coalesceIntermediatePresent`.
//   2. Skip redundant CPU shadow-buffer copies in `WgpuReplayShadows` for pure staging / upload
//      buffers (`MAP_WRITE`, `MAP_READ`, or copy/query-only without GPU-bindable usage) with
//      `skippedStagingWrites` telemetry and zero regressions on GPU-bindable recovery buffers.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE: WORKER_BUFFER_USAGE,
} = require('../web/workers/wgpu_worker.js');
const {
  WgpuReplayShadows,
  createWgpuReplayShadows,
  isStagingOnlyBufferUsage,
  BUFFER_USAGE,
} = require('../web/workers/wgpu_replay_shadows.js');

// ---------------------------------------------------------------------------
// Mock WebGPU helpers
// ---------------------------------------------------------------------------

function createMockDevice({ throwOnDispatch = false, throwOnDispatchIndirect = false } = {}) {
  const drawCalls = [];
  const dispatchCalls = [];
  const createRenderPass = () => ({
    setPipeline() {},
    setBindGroup() {},
    setVertexBuffer() {},
    setIndexBuffer() {},
    setViewport() {},
    setScissorRect() {},
    draw(v, i, fv, fi) {
      drawCalls.push({ kind: 'draw', v, i, fv, fi });
    },
    drawIndexed(ic, i, fi, bv, fins) {
      drawCalls.push({ kind: 'drawIndexed', ic, i, fi, bv, fins });
    },
    drawIndirect(buf, off) {
      drawCalls.push({ kind: 'drawIndirect', buf, off });
    },
    drawIndexedIndirect(buf, off) {
      drawCalls.push({ kind: 'drawIndexedIndirect', buf, off });
    },
    end() {},
  });
  const createComputePass = () => ({
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups(x, y, z) {
      if (throwOnDispatch) {
        throw new Error('simulated dispatchWorkgroups failure');
      }
      dispatchCalls.push({ kind: 'dispatch', x, y, z });
    },
    dispatchWorkgroupsIndirect(buf, off) {
      if (throwOnDispatchIndirect) {
        throw new Error('simulated dispatchWorkgroupsIndirect failure');
      }
      dispatchCalls.push({ kind: 'dispatchIndirect', buf, off });
    },
    end() {},
  });

  const device = {
    label: 'mock-mesh-guard-device',
    features: new Set(),
    limits: { maxBindGroups: 4, maxComputeWorkgroupsPerDimension: 65535 },
    lost: new Promise(() => {}),
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      return {
        kind: 'GPUTexture',
        desc,
        destroyed: false,
        createView: () => ({ kind: 'GPUTextureView' }),
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createCommandEncoder() {
      return {
        beginRenderPass: () => createRenderPass(),
        beginComputePass: () => createComputePass(),
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    addEventListener() {},
    removeEventListener() {},
    destroy() {},
  };

  return { device, drawCalls, dispatchCalls };
}

function createMockContext() {
  return {
    configure() {},
    getCurrentTexture: () => ({
      width: 640,
      height: 360,
      format: 'bgra8unorm',
      createView: () => ({ kind: 'GPUTextureView' }),
    }),
  };
}

function makeProcessor(deviceOpts = {}) {
  const mock = createMockDevice(deviceOpts);
  const proc = new WgpuCommandProcessor(mock.device, createMockContext(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
  });
  return { proc, ...mock };
}

function registerRenderPipeline(proc, id, { isMeshDraw = false, isRealPack = true } = {}) {
  const pipe = {
    kind: 'GPURenderPipeline',
    id,
    destroyed: false,
    getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
  };
  proc.pipelines.set(id, pipe);
  const meta = { isRealPack };
  if (isMeshDraw) {
    meta.isMeshDraw = true;
  }
  proc._pipelineMeta.set(id, meta);
  return pipe;
}

function registerComputePipeline(proc, id) {
  const pipe = {
    kind: 'GPUComputePipeline',
    id,
    destroyed: false,
    getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
  };
  proc.computePipelines.set(id, pipe);
  return pipe;
}

function registerIndirectBuffer(proc, id, size = 64) {
  const buf = {
    kind: 'GPUBuffer',
    id,
    size,
    usage: WORKER_BUFFER_USAGE.INDIRECT | WORKER_BUFFER_USAGE.STORAGE | WORKER_BUFFER_USAGE.COPY_DST,
    destroyed: false,
  };
  proc.buffers.set(id, buf);
  return buf;
}

function makeOffscreenBeginRenderPassCmd(proc) {
  const offscreenView = { kind: 'GPUTextureView', id: 'offscreen' };
  const desc = {
    colorAttachments: [{ view: offscreenView, loadOp: 'clear', storeOp: 'store' }],
  };
  return {
    type: 'renderState',
    _wgpuMeta: { kind: 'beginRenderPass' },
    _decoded: { colorAttachments: [{ format: 'rgba8unorm' }], depthStencilAttachment: null },
    run() {
      proc._beginExtensionRenderPass(desc);
    },
  };
}

// ===========================================================================
// 1. R21 P0 #4 — Guard mesh-draw against stale `ms_out` after skipped compute
// ===========================================================================

test('R21 P0 #4 (flushPresent): skipped pending-async mesh compute skips paired mesh Draw & DrawIndirect, keeps non-mesh draws, and clears after successful dispatch', () => {
  const { proc, drawCalls, dispatchCalls } = makeProcessor();
  try {
    const meshDrawPipeId = 101;
    const regularDrawPipeId = 102;
    const pendingComputeId = 201;
    const readyComputeId = 202;

    registerRenderPipeline(proc, meshDrawPipeId, { isMeshDraw: true });
    registerRenderPipeline(proc, regularDrawPipeId, { isMeshDraw: false });
    registerComputePipeline(proc, readyComputeId);
    const indirectBuf = registerIndirectBuffer(proc, 301, 64);

    // Mark compute pipeline 201 as pending async compilation.
    proc.isAsyncPipelinePending = (id) => id === pendingComputeId;

    const diagRecords = [];
    proc._diagnosticsTracker = {
      recordDraw(pipeId, skipped, flags) {
        diagRecords.push({ pipeId, skipped, flags });
      },
    };

    // Frame 1:
    //   1) Pending compute dispatch (201) -> SKIPPED => ps.lastMeshStageSkipped = true
    //   2) Paired mesh Draw (101) -> MUST BE SKIPPED (never draw stale ms_out!)
    //   3) Paired mesh DrawIndirect (101) -> MUST BE SKIPPED too!
    //   4) Regular non-mesh Draw (102) -> MUST STILL EXECUTE!
    //   5) Ready compute dispatch (202) -> SUCCEEDS => ps.lastMeshStageSkipped = false
    //   6) Mesh Draw (101) -> MUST NOW EXECUTE!
    proc._passCommands.push(
      { type: 'setComputePipeline', pipelineId: pendingComputeId },
      { type: 'dispatchCompute', workgroupX: 4, workgroupY: 1, workgroupZ: 1 },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 36, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'drawIndirect', bufferId: indirectBuf.id, offset: 0 },
      { type: 'setPipeline', pipelineId: regularDrawPipeId },
      { type: 'draw', vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'setComputePipeline', pipelineId: readyComputeId },
      { type: 'dispatchCompute', workgroupX: 2, workgroupY: 1, workgroupZ: 1 },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 12, instanceCount: 1, firstVertex: 0, firstInstance: 0 }
    );

    proc._flushPresent();

    // Only the ready compute dispatch ran.
    assert.equal(dispatchCalls.length, 1);
    assert.deepEqual(dispatchCalls[0], { kind: 'dispatch', x: 2, y: 1, z: 1 });

    // Only the regular draw (6 verts) and post-recovery mesh draw (12 verts) ran.
    assert.equal(drawCalls.length, 2);
    assert.equal(drawCalls[0].kind, 'draw');
    assert.equal(drawCalls[0].v, 6);
    assert.equal(drawCalls[1].kind, 'draw');
    assert.equal(drawCalls[1].v, 12);

    // 1 pending compute skip + 2 stale-ms_out mesh draw skips = 3 pending skips, 2 skipped draws.
    assert.equal(proc._pendingAsyncPipelineSkips, 3);
    assert.equal(proc._skippedDrawCount, 2);
    assert.equal(proc._presentState.lastMeshStageSkipped, false);

    // Diagnostics tracker recorded 2 skipped draws (101) + 2 executed draws (102, 101).
    assert.equal(diagRecords.length, 4);
    assert.deepEqual(
      diagRecords.map((r) => [r.pipeId, r.skipped]),
      [
        [meshDrawPipeId, true],
        [meshDrawPipeId, true],
        [regularDrawPipeId, false],
        [meshDrawPipeId, false],
      ]
    );
  } finally {
    proc.destroy();
  }
});

test('R21 P0 #4 (flushPresent): skipped dispatchIndirect (missing pipeline, over-limit, invalid buffer, thrown error) guards mesh Draw and resets at next frame start', () => {
  const { proc, drawCalls, dispatchCalls } = makeProcessor({ throwOnDispatchIndirect: true });
  try {
    const meshDrawPipeId = 110;
    const readyComputeId = 210;
    registerRenderPipeline(proc, meshDrawPipeId, { isMeshDraw: true });
    registerComputePipeline(proc, readyComputeId);
    const indirectBuf = registerIndirectBuffer(proc, 310, 64);

    // Frame 1: dispatchIndirect throws -> ps.lastMeshStageSkipped stays true -> mesh Draw skipped.
    proc._passCommands.push(
      { type: 'setComputePipeline', pipelineId: readyComputeId },
      { type: 'dispatchIndirect', bufferId: indirectBuf.id, offset: 0 },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 9, instanceCount: 1, firstVertex: 0, firstInstance: 0 }
    );
    proc._flushPresent();

    assert.equal(dispatchCalls.length, 0);
    assert.equal(drawCalls.length, 0);
    assert.equal(proc._skippedDrawCount, 1);
    assert.equal(proc._pendingAsyncPipelineSkips, 1);
    assert.equal(proc._presentState.lastMeshStageSkipped, true);

    // Frame 2: fresh frame start MUST reset ps.lastMeshStageSkipped = false so a mesh draw
    // without a skipped compute in the new frame executes normally.
    proc._passCommands.push(
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 9, instanceCount: 1, firstVertex: 0, firstInstance: 0 }
    );
    proc._flushPresent();

    assert.equal(proc._presentState.lastMeshStageSkipped, false);
    assert.equal(drawCalls.length, 1);
    assert.equal(drawCalls[0].v, 9);

    // Frame 3: missing compute pipeline on dispatchIndirect -> guards mesh DrawIndexed.
    proc._passCommands.push(
      { type: 'setComputePipeline', pipelineId: 9999 },
      { type: 'dispatchIndirect', bufferId: indirectBuf.id, offset: 0 },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'drawIndexed', indexCount: 15, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }
    );
    proc._flushPresent();

    assert.equal(proc._presentState.lastMeshStageSkipped, true);
    assert.equal(drawCalls.length, 1, 'mesh DrawIndexed must be skipped after missing compute pipeline dispatchIndirect');
    assert.equal(proc._skippedDrawCount, 2);
  } finally {
    proc.destroy();
  }
});

test('R21 P0 #4 (flushPresent): over-limit and BGL-mismatch compute skips set lastMeshStageSkipped and block subsequent mesh draw even after a prior valid draw watermark', () => {
  const { proc, drawCalls, dispatchCalls } = makeProcessor();
  try {
    const meshDrawPipeId = 120;
    const readyComputeId = 220;
    registerRenderPipeline(proc, meshDrawPipeId, { isMeshDraw: true });
    registerComputePipeline(proc, readyComputeId);

    // Valid compute + valid mesh draw (stamps render draw watermark on meshDrawPipeId),
    // followed by a second dispatchCompute skipped due to overLimitGroupsMask,
    // followed by another mesh draw on the SAME pipeline -> guard MUST still skip!
    proc._passCommands.push(
      { type: 'setComputePipeline', pipelineId: readyComputeId },
      { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'setComputePipeline', pipelineId: readyComputeId },
      {
        type: 'renderState',
        run() {
          proc._presentState.overLimitGroupsMask = 1;
        },
      },
      { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
      {
        type: 'renderState',
        run() {
          proc._presentState.overLimitGroupsMask = 0;
        },
      },
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 }
    );

    proc._flushPresent();

    assert.equal(dispatchCalls.length, 1);
    assert.equal(drawCalls.length, 1, 'second mesh draw must be skipped despite prior draw watermark');
    assert.equal(proc._presentState.lastMeshStageSkipped, true);
    assert.equal(proc._skippedDrawCount, 1);
    assert.equal(proc._pendingAsyncPipelineSkips, 1);
    assert.equal(proc._passDispatch._overLimitDispatchSkips, 1);

    // Also verify BGL-mismatch compute skip sets lastMeshStageSkipped and blocks mesh draw.
    const origCompat = proc._passDispatch._ensureExplicitLayoutGroupsCompatible;
    proc._passDispatch._ensureExplicitLayoutGroupsCompatible = () => false;
    try {
      proc._passCommands.push(
        { type: 'setComputePipeline', pipelineId: readyComputeId },
        { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
        { type: 'setPipeline', pipelineId: meshDrawPipeId },
        { type: 'draw', vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }
      );
      proc._flushPresent();
    } finally {
      proc._passDispatch._ensureExplicitLayoutGroupsCompatible = origCompat;
    }

    assert.equal(dispatchCalls.length, 1, 'BGL-mismatched dispatchCompute must be skipped');
    assert.equal(drawCalls.length, 1, 'mesh draw after BGL-mismatched compute must be skipped');
    assert.equal(proc._presentState.lastMeshStageSkipped, true);
    assert.equal(proc._passDispatch._bglMismatchDispatchSkips, 1);
    assert.equal(proc._skippedDrawCount, 2);
    assert.equal(proc._pendingAsyncPipelineSkips, 2);
  } finally {
    proc.destroy();
  }
});

test('R21 P0 #4 (coalesceIntermediatePresent): skipped compute dispatch guards offscreen mesh draw and clears on successful compute dispatch', () => {
  const { proc, drawCalls, dispatchCalls } = makeProcessor();
  try {
    const meshDrawPipeId = 130;
    const regularDrawPipeId = 131;
    const readyComputeId = 230;
    const missingComputeId = 231;

    registerRenderPipeline(proc, meshDrawPipeId, { isMeshDraw: true });
    registerRenderPipeline(proc, regularDrawPipeId, { isMeshDraw: false });
    registerComputePipeline(proc, readyComputeId);
    const indirectBuf = registerIndirectBuffer(proc, 330, 64);

    proc._passCommands.push(
      // Skipped compute (missing pipeline) -> lastMeshStageSkipped = true
      { type: 'setComputePipeline', pipelineId: missingComputeId },
      { type: 'dispatchCompute', workgroupX: 2, workgroupY: 1, workgroupZ: 1 },
      // Offscreen render pass with mesh draw (must skip) + regular draw (must run)
      makeOffscreenBeginRenderPassCmd(proc),
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 18, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'setPipeline', pipelineId: regularDrawPipeId },
      { type: 'draw', vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'renderState', _wgpuMeta: { kind: 'endRenderPass' }, run: () => proc._endPresentActivePass() },
      // Successful dispatchIndirect -> clears lastMeshStageSkipped = false
      { type: 'setComputePipeline', pipelineId: readyComputeId },
      { type: 'dispatchIndirect', bufferId: indirectBuf.id, offset: 0 },
      // Second offscreen render pass with mesh draw (must now execute!)
      makeOffscreenBeginRenderPassCmd(proc),
      { type: 'setPipeline', pipelineId: meshDrawPipeId },
      { type: 'draw', vertexCount: 24, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { type: 'renderState', _wgpuMeta: { kind: 'endRenderPass' }, run: () => proc._endPresentActivePass() }
    );

    proc._coalesceIntermediatePresent();

    assert.equal(dispatchCalls.length, 1);
    assert.equal(dispatchCalls[0].kind, 'dispatchIndirect');
    assert.equal(drawCalls.length, 2);
    assert.equal(drawCalls[0].v, 6, 'regular offscreen draw must execute');
    assert.equal(drawCalls[1].v, 24, 'mesh draw after valid dispatchIndirect must execute');
    assert.equal(proc._skippedDrawCount, 1);
    assert.equal(proc._pendingAsyncPipelineSkips, 1);
    assert.equal(proc._presentState.lastMeshStageSkipped, false);
  } finally {
    proc.destroy();
  }
});

// ===========================================================================
// 2. R26 Rank 2 — Skip redundant upload-heap / staging-only shadow copies
// ===========================================================================

test('R26 Rank 2: isStagingOnlyBufferUsage accurately classifies upload/staging vs GPU-bindable buffers', () => {
  // Pure staging / upload / readback / copy-only / query-resolve -> SKIP (true)
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.MAP_WRITE), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.MAP_READ), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.COPY_SRC), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.COPY_DST), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC), true);
  assert.equal(isStagingOnlyBufferUsage(0), true);

  // GPU-bindable buffers -> KEEP (false)
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isStagingOnlyBufferUsage(BUFFER_USAGE.INDIRECT | BUFFER_USAGE.COPY_DST), false);
  assert.equal(
    isStagingOnlyBufferUsage(BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST),
    false
  );
  assert.equal(
    isStagingOnlyBufferUsage(BUFFER_USAGE.VERTEX | BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST),
    false
  );

  // Omitted / non-numeric usage preserves backward-compatible shadowing (false)
  assert.equal(isStagingOnlyBufferUsage(undefined), false);
  assert.equal(isStagingOnlyBufferUsage(null), false);
  assert.equal(isStagingOnlyBufferUsage(NaN), false);
  assert.equal(WgpuReplayShadows.isStagingOnlyBufferUsage, isStagingOnlyBufferUsage);
});

test('R26 Rank 2: WgpuReplayShadows skips staging/upload buffers via recordCreateBuffer and explicit usage with zero allocations and tracks skippedStagingWrites', () => {
  const shadows = createWgpuReplayShadows({
    maxEntryBytes: 1024,
    maxTotalBytes: 4096,
  });

  // Register staging vs GPU-bindable buffers via recordCreateBuffer.
  assert.equal(shadows.recordCreateBuffer(1, BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC, 256), false);
  assert.equal(shadows.recordCreateBuffer(2, BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST, 256), false);
  assert.equal(shadows.recordCreateBuffer(3, BUFFER_USAGE.COPY_DST, 256), false);
  assert.equal(shadows.recordCreateBuffer(4, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 256), false);
  assert.equal(shadows.recordCreateBuffer(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256), true);
  assert.equal(shadows.recordCreateBuffer(11, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 256), true);

  assert.equal(shadows.isStagingBuffer(1), true);
  assert.equal(shadows.isStagingBuffer(2), true);
  assert.equal(shadows.isStagingBuffer(10), false);

  const src = new Uint8Array(64).fill(0xab);

  // Writes to registered staging buffers via BOTH recordWrite and recordWriteView are skipped cleanly.
  assert.equal(shadows.recordWrite(1, 0, src, 256), false);
  assert.equal(shadows.recordWriteView(2, 0, 256, src.buffer, 0, 64), false);
  assert.equal(shadows.recordWrite(3, 0, src, 256), false);
  assert.equal(shadows.recordWriteView(4, 0, 256, src.buffer, 0, 64), false);

  // Direct usage argument also skips unregistered staging buffers (zero Set lookup).
  assert.equal(
    shadows.recordWrite(50, 0, src, 256, BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC),
    false
  );
  assert.equal(
    shadows.recordWriteView(51, 0, 256, src.buffer, 0, 64, BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST),
    false
  );

  // Zero shadow bytes allocated, zero LRU churn, exact skippedStagingWrites count.
  assert.equal(shadows.size, 0);
  assert.equal(shadows.totalBytes, 0);
  assert.equal(shadows.evictions, 0);
  assert.equal(shadows.skippedStagingWrites, 6);
  assert.equal(shadows.getStats().skippedStagingWrites, 6);
  assert.equal(shadows.getStats().writes, 0);

  // GPU-bindable buffers still mirror exact bytes!
  assert.equal(shadows.recordWrite(10, 0, src, 256), true);
  assert.equal(
    shadows.recordWriteView(11, 0, 256, src.buffer, 0, 64, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST),
    true
  );
  // Legacy callers without usage or recordCreateBuffer still mirror exact bytes!
  assert.equal(shadows.recordWrite(12, 0, src, 128), true);

  assert.equal(shadows.size, 3);
  assert.equal(shadows.totalBytes, 256 + 256 + 128);
  assert.equal(shadows.get(10).data[0], 0xab);
  assert.equal(shadows.get(11).data[0], 0xab);
  assert.equal(shadows.get(12).data[0], 0xab);
  assert.equal(shadows.getStats().writes, 3);
  assert.equal(shadows.getStats().skippedStagingWrites, 6);

  // Re-creating a previously shadowed GPU buffer ID as staging evicts stale shadow bytes.
  const staleEntry = shadows.get(10);
  assert.equal(shadows.recordCreateBuffer(10, BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST, 256), false);
  assert.equal(shadows.has(10), false);
  assert.equal(staleEntry.data, null, 'stale shadow ArrayBuffer must be released');
  assert.equal(shadows.isStagingBuffer(10), true);
  assert.equal(shadows.recordWrite(10, 0, src, 256), false);
  assert.equal(shadows.skippedStagingWrites, 7);

  // Destroying a staging buffer ID clears staging tracking so future reuse works cleanly.
  assert.equal(shadows.destroyResource(1), false, 'destroyResource returns false when no shadow entry existed');
  assert.equal(shadows.isStagingBuffer(1), false);
  assert.equal(shadows.recordWrite(1, 0, src, 64), true, 'reused ID without staging flag records normally');
  assert.equal(shadows.has(1), true);

  // Re-creating a staging ID as GPU-bindable clears staging tracking even without prior destroy.
  assert.equal(shadows.recordCreateBuffer(2, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 64), true);
  assert.equal(shadows.isStagingBuffer(2), false);
  assert.equal(shadows.recordWrite(2, 0, src, 64), true);
  assert.equal(shadows.has(2), true);

  // resetStats zeroes skippedStagingWrites while keeping live shadows intact.
  shadows.resetStats();
  assert.equal(shadows.skippedStagingWrites, 0);
  assert.equal(shadows.getStats().skippedStagingWrites, 0);
  assert.equal(shadows.size, 4);

  // clear() / destroy() clears both entries and staging ID tracking.
  shadows.clear();
  assert.equal(shadows.size, 0);
  assert.equal(shadows.isStagingBuffer(10), false);
  shadows.destroy();
  assert.equal(shadows.recordCreateBuffer(99, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64), false);
});

test('R26 Rank 2: invalid/empty staging writes do not inflate skippedStagingWrites and staging writes never evict live GPU shadows', () => {
  const shadows = new WgpuReplayShadows({
    maxEntryBytes: 128,
    maxTotalBytes: 128,
  });

  // Fill entire budget with one critical GPU-bindable uniform buffer (128B).
  const important = new Uint8Array(128).fill(0x5a);
  assert.equal(shadows.recordCreateBuffer(100, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 128), true);
  assert.equal(shadows.recordWrite(100, 0, important, 128), true);
  assert.equal(shadows.totalBytes, 128);

  // Flood with 1000 transient upload-heap / staging writes: MUST NOT evict buffer 100!
  shadows.recordCreateBuffer(200, BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC, 128);
  const stagingPayload = new Uint8Array(128).fill(0xee);
  for (let i = 0; i < 1000; i += 1) {
    assert.equal(shadows.recordWriteView(200, 0, 128, stagingPayload.buffer, 0, 128), false);
  }

  assert.equal(shadows.has(100), true, 'live GPU shadow must not be evicted by staging writes');
  assert.equal(shadows.get(100).data[0], 0x5a);
  assert.equal(shadows.evictions, 0);
  assert.equal(shadows.skippedStagingWrites, 1000);

  // Empty / negative-offset / invalid writes do not increment skippedStagingWrites.
  assert.equal(shadows.recordWrite(200, 0, new Uint8Array(0), 128), false);
  assert.equal(shadows.recordWrite(200, -4, stagingPayload, 128), false);
  assert.equal(shadows.recordWriteView(200, 0, 128, stagingPayload.buffer, 0, 0), false);
  assert.equal(shadows.skippedStagingWrites, 1000);
});

test('Classic Web Worker (importScripts / globalThis) compatibility for all modified modules', () => {
  const modules = [
    ['wgpu_replay_shadows.js', 'PlayGta6WgpuReplayShadows'],
    ['wgpu_pass_present_flush_ops.js', 'PlayGta6WgpuPassPresentFlushOps'],
    ['wgpu_pass_coalesce_ops.js', 'PlayGta6WgpuPassCoalesceOps'],
    ['wgpu_pass_draw_ops.js', 'PlayGta6WgpuPassDrawOps'],
  ];

  for (const [filename, globalName] of modules) {
    const src = readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
    const sandbox = {
      Map,
      Set,
      Uint8Array,
      Int32Array,
      Uint32Array,
      DataView,
      ArrayBuffer,
      Object,
      Array,
      Math,
      Number,
      Boolean,
      String,
      RangeError,
      TypeError,
      Symbol,
      console,
    };
    sandbox.self = sandbox;
    sandbox.globalThis = sandbox;
    vm.runInNewContext(src, sandbox, { filename });
    assert.ok(sandbox[globalName], `${filename} must export globalThis.${globalName} in classic Web Worker`);
  }
});
