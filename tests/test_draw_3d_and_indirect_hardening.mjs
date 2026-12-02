import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const DrawExecutorMod = require('../web/workers/draw_executor.js');
const DrawPassStateMod = require('../web/workers/draw_pass_state.js');
const IndirectDrawMod = require('../web/workers/indirect_draw.js');
const IndirectCodecMod = require('../web/workers/indirect_command_codec.js');
const IndirectClampMod = require('../web/workers/indirect_clamp_shaders.js');

const { DrawExecutor } = DrawExecutorMod;
const { BUFFER_USAGE, INDIRECT_KIND, INDIRECT_CLAMP_KIND, GpuIndirectClampPass } = IndirectDrawMod;
const VERTEX_USAGE = 0x0020;
const INDEX_USAGE = 0x0010;

function makeMockDevice(opts = {}) {
  const maxWg = opts.maxComputeWorkgroupsPerDimension || 65535;
  let nextBufId = 1;
  let nextBgId = 1;
  let nextPipeId = 1;
  const createdBuffers = [];
  const createdBindGroups = [];
  const queueWrites = [];

  const device = {
    features: new Set(opts.features || []),
    limits: {
      maxComputeWorkgroupsPerDimension: maxWg,
      minUniformBufferOffsetAlignment: 256,
    },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset, size) {
        queueWrites.push({ buffer, offset, dataOffset, size });
      },
    },
    createShaderModule(desc) {
      return { _kind: 'shaderModule', code: desc.code, label: desc.label };
    },
    createBindGroupLayout(desc) {
      return { _kind: 'bgl', entries: desc.entries, label: desc.label };
    },
    createPipelineLayout(desc) {
      return { _kind: 'pipelineLayout', layouts: desc.bindGroupLayouts, label: desc.label };
    },
    createComputePipeline(desc) {
      return {
        _kind: 'computePipeline',
        id: nextPipeId++,
        desc,
        getBindGroupLayout() {
          return { _kind: 'autoBgl' };
        },
      };
    },
    createBindGroup(desc) {
      const bg = { _kind: 'bindGroup', id: nextBgId++, layout: desc.layout, entries: desc.entries };
      createdBindGroups.push(bg);
      return bg;
    },
    createBuffer(desc) {
      const buf = {
        _kind: 'buffer',
        id: nextBufId++,
        size: desc.size,
        usage: desc.usage,
        label: desc.label || '',
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
  };

  return { device, createdBuffers, createdBindGroups, queueWrites };
}

function makeMockRenderPipeline(id = 1) {
  return {
    _kind: 'renderPipeline',
    id,
    getBindGroupLayout() {
      return { _kind: 'bgl', pipeId: id };
    },
  };
}

function makeMockRenderPass() {
  const calls = [];
  return {
    calls,
    setPipeline(p) {
      calls.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn) {
      calls.push(dyn ? ['setBindGroup', slot, bg, Array.from(dyn)] : ['setBindGroup', slot, bg]);
    },
    setVertexBuffer(slot, buf, off, size) {
      calls.push(['setVertexBuffer', slot, buf, off, size]);
    },
    setIndexBuffer(buf, fmt, off, size) {
      calls.push(['setIndexBuffer', buf, fmt, off, size]);
    },
    draw(vc, ic, fv, fi) {
      calls.push(['draw', vc, ic, fv, fi]);
    },
    drawIndexed(ic, inst, fi, bv, finst) {
      calls.push(['drawIndexed', ic, inst, fi, bv, finst]);
    },
    drawIndirect(buf, off) {
      calls.push(['drawIndirect', buf, off]);
    },
    drawIndexedIndirect(buf, off) {
      calls.push(['drawIndexedIndirect', buf, off]);
    },
    end() {
      calls.push(['end']);
    },
  };
}

function makeMockComputePass() {
  const calls = [];
  return {
    calls,
    setPipeline(p) {
      calls.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn) {
      calls.push(dyn ? ['setBindGroup', slot, bg, Array.from(dyn)] : ['setBindGroup', slot, bg]);
    },
    dispatchWorkgroups(x, y, z) {
      calls.push(['dispatchWorkgroups', x, y, z]);
    },
    dispatchWorkgroupsIndirect(buf, off) {
      calls.push(['dispatchWorkgroupsIndirect', buf, off]);
    },
    end() {
      calls.push(['end']);
    },
  };
}

function makeMockEncoder() {
  const computePasses = [];
  const renderPasses = [];
  return {
    computePasses,
    renderPasses,
    beginComputePass() {
      const p = makeMockComputePass();
      computePasses.push(p);
      return p;
    },
    beginRenderPass() {
      const p = makeMockRenderPass();
      renderPasses.push(p);
      return p;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Indirect codec & buffer validation guards
// ---------------------------------------------------------------------------

test('Indirect codec rejects NaN/fractional shadow byteOffset and non-object dispatch counts', () => {
  const shadow = new Uint8Array(64);
  // Zero-filled buffer at valid offset 0 -> true
  assert.equal(IndirectCodecMod.isZeroCountShadowAt(INDIRECT_KIND.DRAW, shadow, 0), true);
  // Invalid offsets must NEVER falsely elide as zero-count
  assert.equal(IndirectCodecMod.isZeroCountShadowAt(INDIRECT_KIND.DRAW, shadow, NaN), false);
  assert.equal(IndirectCodecMod.isZeroCountShadowAt(INDIRECT_KIND.DRAW, shadow, 1.5), false);
  assert.equal(IndirectCodecMod.isZeroCountShadowAt(INDIRECT_KIND.DRAW, shadow, -4), false);
  assert.equal(IndirectCodecMod.isZeroCountShadowAt(INDIRECT_KIND.DRAW, shadow, Infinity), false);

  assert.throws(() => IndirectCodecMod.validateDispatchCounts(null), TypeError);
  assert.throws(() => IndirectCodecMod.validateDispatchCounts(undefined), TypeError);
  assert.throws(() => IndirectCodecMod.validateDispatchCounts(123), TypeError);
});

// ---------------------------------------------------------------------------
// 2. GpuIndirectClampPass hardening (usage, size, aliasing, workgroup limit, ring retire, invalidateBuffer)
// ---------------------------------------------------------------------------

test('GpuIndirectClampPass enforces STORAGE/INDIRECT usage, >=4B size, NaN offset, and read-write aliasing', () => {
  const { device } = makeMockDevice({ maxComputeWorkgroupsPerDimension: 4 });
  const clamp = new GpuIndirectClampPass({ device, workgroupSize: 64 });
  const enc = makeMockEncoder();

  const goodSrc = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const goodDst = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const noStorageSrc = device.createBuffer({ size: 256, usage: BUFFER_USAGE.INDIRECT });
  const noIndirectDst = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE });
  const noStorageDst = device.createBuffer({ size: 256, usage: BUFFER_USAGE.INDIRECT });
  const zeroBuf = device.createBuffer({ size: 0, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const tinyBuf = device.createBuffer({ size: 2, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const noStorageCount = device.createBuffer({ size: 16, usage: BUFFER_USAGE.COPY_DST });

  // Missing STORAGE on srcBuffer
  let res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: noStorageSrc, commandCount: 1 });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_SRC_BUFFER');

  // 0-byte and <4B srcBuffer
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: zeroBuf, commandCount: 1 });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'OUT_OF_BOUNDS');
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: tinyBuf, commandCount: 1 });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'OUT_OF_BOUNDS');

  // NaN in options.offset must not coerce to 0
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: goodSrc, offset: NaN, commandCount: 1 });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'MISALIGNED_OFFSET');

  // Missing STORAGE on countBuffer
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    countBuffer: noStorageCount,
    commandCount: 1,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_COUNT_BUFFER');

  // Missing INDIRECT or STORAGE on dstBuffer
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    dstBuffer: noIndirectDst,
    commandCount: 1,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_DST_BUFFER');

  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    dstBuffer: noStorageDst,
    commandCount: 1,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_DST_BUFFER');

  // Read-write aliasing: dstBuffer === srcBuffer
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    dstBuffer: goodSrc,
    commandCount: 1,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'ALIASED_BUFFER');

  // Read-write aliasing: dstBuffer === countBuffer
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    countBuffer: goodDst,
    dstBuffer: goodDst,
    commandCount: 1,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'ALIASED_BUFFER');

  // maxComputeWorkgroupsPerDimension = 4, workgroupSize = 64 -> max 256 commands per dispatch
  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    commandCount: 500,
    maxIndirectBatchCount: 1000,
    clampBatch: false,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'BATCH_LIMIT_EXCEEDED');

  res = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, {
    srcBuffer: goodSrc,
    commandCount: 500,
    maxIndirectBatchCount: 1000,
    clampBatch: true,
  });
  assert.equal(res.ok, true);
  assert.equal(res.commandCount, 256);
  assert.equal(res.workgroupsX, 4);

  clamp.destroy();
});

test('GpuIndirectClampPass retires old output ring safely until resetFrame and invalidates buffer cache', () => {
  const { device, createdBindGroups } = makeMockDevice();
  const clamp = new GpuIndirectClampPass({ device, outputRingBytes: 64 });
  const enc = makeMockEncoder();
  const srcA = device.createBuffer({ size: 4096, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });

  // First encode uses initial 64B output ring
  const r1 = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: srcA, commandCount: 2 });
  assert.equal(r1.ok, true);
  const firstRing = r1.dstBuffer;
  assert.equal(firstRing.destroyed, false);

  // Second encode requires >64B output -> grows ring, retires firstRing WITHOUT destroying it mid-frame
  const r2 = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: srcA, commandCount: 32 });
  assert.equal(r2.ok, true);
  assert.notEqual(r2.dstBuffer, firstRing);
  assert.equal(firstRing.destroyed, false, 'previous ring must stay alive until frame submission/reset');

  // resetFrame destroys retired buffers
  clamp.resetFrame();
  assert.equal(firstRing.destroyed, true, 'retired ring should be destroyed on resetFrame()');

  // invalidateBuffer evicts cached bind groups referencing srcA
  const bgCountBefore = createdBindGroups.length;
  const r3 = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: srcA, commandCount: 1 });
  assert.equal(r3.ok, true);
  const bgCountAfterCacheWarm = createdBindGroups.length;
  assert.equal(bgCountAfterCacheWarm, bgCountBefore, 'should hit warm bind-group cache before invalidate');

  const evicted = clamp.invalidateBuffer(srcA);
  assert.ok(evicted >= 1, 'invalidateBuffer should evict cached entries for srcA');

  const r4 = clamp.encodeClamp(enc, INDIRECT_CLAMP_KIND.DRAW, { srcBuffer: srcA, commandCount: 1 });
  assert.equal(r4.ok, true);
  assert.equal(createdBindGroups.length, bgCountAfterCacheWarm + 1, 'must recreate bind group after invalidateBuffer');

  clamp.destroy();
});

test('WGSL clamp shaders use overflow-safe bounds checks and overflow-safe DISPATCH_MESH math', () => {
  for (const kind of Object.values(INDIRECT_CLAMP_KIND)) {
    const wgsl = IndirectClampMod.generateIndirectClampWgsl(kind, 64);
    assert.match(wgsl, /params\.dst_word >= dst_len \|\| i >= \(dst_len - params\.dst_word\) \/ out_words/);
    assert.match(wgsl, /params\.stride_words >= in_words/);
    assert.match(wgsl, /i <= \(src_len - params\.src_word - in_words\) \/ params\.stride_words/);
  }
  const meshWgsl = IndirectClampMod.generateIndirectClampWgsl(INDIRECT_CLAMP_KIND.DISPATCH_MESH, 64);
  assert.match(meshWgsl, /max_groups_before_cap = params\.max_instance_count \/ params\.max_element_count/);
  assert.match(meshWgsl, /out_gx = select\(0u, gx, vertex_count > 0u\)/);
  assert.match(meshWgsl, /out_gy = select\(0u, gy, vertex_count > 0u\)/);
  assert.match(meshWgsl, /out_gz = select\(0u, gz, vertex_count > 0u\)/);
});

// ---------------------------------------------------------------------------
// 3. Direct compute clamping & mesh-as-compute state/bounds hardening
// ---------------------------------------------------------------------------

test('DrawExecutor.executeCompute clamps direct x/y/z to maxComputeWorkgroupsPerDimension and guards negative groupIndex', () => {
  const { device } = makeMockDevice({ maxComputeWorkgroupsPerDimension: 128 });
  const exec = new DrawExecutor({ device, fallbackRouter: null });
  const pass = makeMockComputePass();
  const pipe = device.createComputePipeline({});
  const bg0 = { _kind: 'bindGroup', id: 10 };
  const bgNeg = { _kind: 'bindGroup', id: 11 };

  const res = exec.executeCompute(pass, {
    pipeline: pipe,
    x: 999999,
    y: 256,
    z: 129,
    bindGroups: [
      { groupIndex: -1, bindGroup: bgNeg },
      { groupIndex: 0, bindGroup: bg0 },
    ],
  });
  assert.equal(res.executed, true);
  assert.equal(res.skipped, false);

  const bgCalls = pass.calls.filter((c) => c[0] === 'setBindGroup');
  assert.equal(bgCalls.length, 1);
  assert.equal(bgCalls[0][1], 0);
  const disp = pass.calls.find((c) => c[0] === 'dispatchWorkgroups');
  assert.deepEqual(disp, ['dispatchWorkgroups', 128, 128, 128]);
});

test('executeMeshComputeDraw invalidates tracked compute pass after shared-pass clamp and preserves pre-staged bindings across consecutive draws', () => {
  const { device } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null });

  const meshPipe = device.createComputePipeline({ label: 'meshPipe' });
  const renderPipeA = makeMockRenderPipeline(1);
  const renderPipeB = makeMockRenderPipeline(2);
  const globalBg0 = { _kind: 'bindGroup', id: 100 };
  const meshBg0 = { _kind: 'bindGroup', id: 101 };
  const meshLocalRenderBg1 = { _kind: 'bindGroup', id: 102 };
  const globalVb0 = device.createBuffer({ size: 256, usage: VERTEX_USAGE | BUFFER_USAGE.COPY_DST });
  const meshLocalVb1 = device.createBuffer({ size: 256, usage: VERTEX_USAGE | BUFFER_USAGE.STORAGE });
  const meshLocalIb = device.createBuffer({ size: 256, usage: INDEX_USAGE | BUFFER_USAGE.STORAGE });
  const dispBuf = device.createBuffer({ size: 64, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const drawBuf = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });

  // Pre-stage global render state on the executor
  exec.setBindGroup(0, globalBg0);
  exec.setVertexBuffer(0, globalVb0, 0);

  // Share the SAME computePass for clamp + mesh compute to verify tracked pass invalidation
  const sharedComputePass = makeMockComputePass();
  // Pre-bind meshPipe on the tracked compute pass before executeMeshComputeDraw runs
  exec.executeCompute(sharedComputePass, { pipeline: meshPipe, x: 1, y: 1, z: 1, bindGroups: [meshBg0] });
  const preCalls = sharedComputePass.calls.length;

  const renderPass = makeMockRenderPass();
  const enc = makeMockEncoder();

  // First mesh draw: overrides renderPipeline, bindGroup[1], vertexBuffer[1], indexBuffer, and clamps drawCount
  const r1 = exec.executeMeshComputeDraw(enc, {
    computePass: sharedComputePass,
    clampComputePass: sharedComputePass,
    renderPass,
    meshPipeline: meshPipe,
    meshBindGroups: [meshBg0],
    dispatchIndirectBuffer: dispBuf,
    drawIndirectBuffer: drawBuf,
    drawCount: 10,
    maxIndirectBatchCount: 3, // clamp will cap commandCount to 3!
    indexed: true,
    renderPipeline: renderPipeA,
    renderBindGroups: [{ groupIndex: 1, bindGroup: meshLocalRenderBg1 }],
    vertexBuffers: [{ slot: 1, buffer: meshLocalVb1, offset: 0, stride: 32 }],
    indexBuffer: { buffer: meshLocalIb, format: 'uint32', offset: 0 },
  });

  assert.equal(r1.ok, true);
  assert.equal(r1.drawsIssued, 3, 'Stage 4 must respect clamped commandCount (3), not raw drawCount (10)');

  // Verify Stage 2 re-bound meshPipe AFTER the clamp pass ran on the same tracked computePass
  const newComputeCalls = sharedComputePass.calls.slice(preCalls);
  const setPipeCalls = newComputeCalls.filter((c) => c[0] === 'setPipeline');
  assert.ok(setPipeCalls.length >= 2, 'clamp pipeline + re-bound mesh pipeline must both be set');
  assert.equal(setPipeCalls[setPipeCalls.length - 1][1], meshPipe, 'meshPipeline must be re-bound after clamp pass');

  // Verify mesh-local overrides were restored and DID NOT leak onto executor staged state
  assert.equal(exec._stagedBgGroups[0], globalBg0, 'global BG0 must be preserved');
  assert.equal(exec._stagedBgGroups[1], null, 'mesh-local BG1 must NOT leak after mesh draw');
  assert.equal(exec._stagedVbBuffers[0], globalVb0, 'global VB0 must be preserved');
  assert.equal(exec._stagedVbBuffers[1], null, 'mesh-local VB1 must NOT leak after mesh draw');
  assert.equal(exec._stagedIbBuffer, null, 'mesh-local IB must NOT leak after mesh draw');

  // Second consecutive mesh draw (non-indexed, no local BG1/VB1) inherits global BG0 & VB0 cleanly
  const r2 = exec.executeMeshComputeDraw(enc, {
    renderPass,
    meshPipeline: meshPipe,
    meshBindGroups: [meshBg0],
    workgroupCountX: 2,
    drawIndirectBuffer: drawBuf,
    drawCount: 1,
    indexed: false,
    renderPipeline: renderPipeB,
  });
  assert.equal(r2.ok, true);
  assert.equal(r2.drawsIssued, 1);
  assert.equal(exec._stagedBgGroups[0], globalBg0);
});

test('encodeMeshComputeThenDraw rejects destroyed pipelines, invalid VBs/IBs, and respects clamped count & zero-count elision', () => {
  const { device } = makeMockDevice();
  const meshPipe = device.createComputePipeline({});
  const renderPipe = { _kind: 'renderPipeline', id: 1 };
  const drawBuf = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const goodVb = device.createBuffer({ size: 64, usage: BUFFER_USAGE.STORAGE });
  const goodIb = device.createBuffer({ size: 64, usage: BUFFER_USAGE.STORAGE });

  // Destroyed pipeline rejected
  let res = IndirectDrawMod.encodeMeshComputeThenDraw(makeMockEncoder(), {
    device,
    meshPipeline: { ...meshPipe, destroyed: true },
    renderPipeline: renderPipe,
    workgroupCountX: 1,
    drawIndirectBuffer: drawBuf,
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'DESTROYED_MESH_PIPELINE');

  // Misaligned VB offset rejected and owned render pass still ended cleanly
  const encVb = makeMockEncoder();
  res = IndirectDrawMod.encodeMeshComputeThenDraw(encVb, {
    device,
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 1,
    drawIndirectBuffer: drawBuf,
    vertexBuffers: [{ slot: 0, buffer: goodVb, offset: 2 }],
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_VERTEX_BUFFER');
  assert.equal(encVb.renderPasses.length, 1);
  assert.deepEqual(encVb.renderPasses[0].calls.at(-1), ['end']);

  // Misaligned uint32 IB offset (2 instead of 4) rejected and owned render pass ended cleanly
  const encIb = makeMockEncoder();
  res = IndirectDrawMod.encodeMeshComputeThenDraw(encIb, {
    device,
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 1,
    indexed: true,
    drawIndirectBuffer: drawBuf,
    vertexBuffers: [{ slot: 0, buffer: goodVb, offset: 0 }],
    indexBuffer: { buffer: goodIb, format: 'uint32', offset: 2 },
  });
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'INVALID_INDEX_BUFFER');
  assert.equal(encIb.renderPasses.length, 1);
  assert.deepEqual(encIb.renderPasses[0].calls.at(-1), ['end']);

  // Valid uint16 IB at 2-byte aligned offset succeeds
  const encOk = makeMockEncoder();
  res = IndirectDrawMod.encodeMeshComputeThenDraw(encOk, {
    device,
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 1,
    indexed: true,
    drawIndirectBuffer: drawBuf,
    vertexBuffers: [{ slot: 0, buffer: goodVb, offset: 0 }],
    indexBuffer: { buffer: goodIb, format: 'uint16', offset: 2, size: 12 },
  });
  assert.equal(res.ok, true);
  assert.equal(res.drawsIssued, 1);
});

// ---------------------------------------------------------------------------
// 4. DrawPassState dirty-bit correctness, IB/VB validation, baseVertex & U32_MAX, invalidation
// ---------------------------------------------------------------------------

test('Repeated fallback/direct binds NEVER clear staged dirty bits when bound != staged (BG, VB, IB)', () => {
  const { device } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null });
  const pass = makeMockRenderPass();
  const realPipe = makeMockRenderPipeline(1);
  const stagedBg = { _kind: 'bindGroup', id: 1 };
  const fallbackBg = { _kind: 'bindGroup', id: 2 };
  const stagedVb = device.createBuffer({ size: 256, usage: VERTEX_USAGE | BUFFER_USAGE.COPY_DST });
  const fallbackVb = device.createBuffer({ size: 256, usage: VERTEX_USAGE | BUFFER_USAGE.COPY_DST });
  const stagedIb = device.createBuffer({ size: 256, usage: INDEX_USAGE | BUFFER_USAGE.COPY_DST });
  const fallbackIb = device.createBuffer({ size: 256, usage: INDEX_USAGE | BUFFER_USAGE.COPY_DST });

  exec.beginPass(pass);
  exec.setPipeline(realPipe);
  exec.setBindGroup(0, stagedBg);
  exec.setVertexBuffer(0, stagedVb, 0);
  exec.setIndexBuffer(stagedIb, 'uint32', 0);

  // Simulate TWO consecutive fallback/direct binds of DIFFERENT resources on the same pass
  DrawPassStateMod.bindBindGroupOnPass(exec, pass, 0, fallbackBg, null);
  DrawPassStateMod.bindBindGroupOnPass(exec, pass, 0, fallbackBg, null);
  DrawPassStateMod.bindVertexBufferOnPass(exec, pass, 0, fallbackVb, 0, undefined);
  DrawPassStateMod.bindVertexBufferOnPass(exec, pass, 0, fallbackVb, 0, undefined);
  DrawPassStateMod.bindIndexBufferOnPass(exec, pass, fallbackIb, 'uint32', 0, undefined);
  DrawPassStateMod.bindIndexBufferOnPass(exec, pass, fallbackIb, 'uint32', 0, undefined);

  // Dirty bits MUST still be set because bound !== staged!
  assert.notEqual(exec._dirtyBgMask & 1, 0, 'BG0 dirty bit must remain set');
  assert.notEqual(exec._dirtyVbMask & 1, 0, 'VB0 dirty bit must remain set');
  assert.equal(exec._dirtyIb, true, 'IB dirty flag must remain set');

  const beforeNormal = pass.calls.length;
  const r = exec.drawIndexed(pass, 3, 1, 0, 0, 0);
  assert.equal(r.executed, true);

  const normalCalls = pass.calls.slice(beforeNormal);
  assert.ok(
    normalCalls.some((c) => c[0] === 'setBindGroup' && c[1] === 0 && c[2] === stagedBg),
    'normal 3D draw MUST re-bind staged BG0 instead of eliding with fallbackBg'
  );
  assert.ok(
    normalCalls.some((c) => c[0] === 'setVertexBuffer' && c[1] === 0 && c[2] === stagedVb),
    'normal 3D draw MUST re-bind staged VB0 instead of eliding with fallbackVb'
  );
  assert.ok(
    normalCalls.some((c) => c[0] === 'setIndexBuffer' && c[1] === stagedIb),
    'normal 3D draw MUST re-bind staged IB instead of eliding with fallbackIb'
  );
});

test('setIndexBuffer + drawIndexed enforce alignment/bounds/NaN, signed i32 baseVertex, and U32_MAX range guards', () => {
  const { device } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null });
  const pass = makeMockRenderPass();
  const pipe = makeMockRenderPipeline(1);
  const ib = device.createBuffer({ size: 64, usage: INDEX_USAGE | BUFFER_USAGE.COPY_DST });
  const unsizedIb = { _kind: 'buffer', destroyed: false };

  exec.beginPass(pass);
  exec.setPipeline(pipe);

  // NaN offset must fail validation (not silently become 0)
  exec.setIndexBuffer(ib, 'uint32', NaN);
  let r = exec.drawIndexed(pass, 3, 1, 0, 0, 0);
  assert.equal(r.executed, false);
  assert.equal(r.reason, 'invalid-index-buffer');

  // Odd offset for uint16 must fail
  exec.setIndexBuffer(ib, 'uint16', 1);
  r = exec.drawIndexed(pass, 3, 1, 0, 0, 0);
  assert.equal(r.executed, false);
  assert.equal(r.reason, 'invalid-index-buffer');

  // Negative explicit size on unsized buffer must fail
  exec.setIndexBuffer(unsizedIb, 'uint32', 0, -16);
  r = exec.drawIndexed(pass, 3, 1, 0, 0, 0);
  assert.equal(r.executed, false);
  assert.equal(r.reason, 'invalid-index-buffer');

  // Valid uint16 at 2-byte aligned offset + negative baseVertex works and normalizes i32
  exec.setIndexBuffer(ib, 'uint16', 2, 12);
  r = exec.drawIndexed(pass, 6, 1, 0, -5, 0);
  assert.equal(r.executed, true);
  const diCall = pass.calls.find((c) => c[0] === 'drawIndexed');
  assert.deepEqual(diCall, ['drawIndexed', 6, 1, 0, -5, 0]);

  // Changing format on the same buffer MUST re-bind setIndexBuffer (not elide)
  const beforeFmtChange = pass.calls.length;
  exec.setIndexBuffer(ib, 'uint32', 4, 24);
  r = exec.drawIndexed(pass, 6, 1, 0, 0, 0);
  assert.equal(r.executed, true);
  assert.ok(
    pass.calls.slice(beforeFmtChange).some((c) => c[0] === 'setIndexBuffer' && c[2] === 'uint32' && c[3] === 4),
    'format/offset change on same IB must re-emit setIndexBuffer'
  );

  // > U32_MAX draw arguments must be skipped safely with invalid-draw-range
  const invalidRangeBefore = exec.getStats().skippedInvalidRange;
  r = exec.draw(pass, 0x100000000, 1, 0, 0);
  assert.equal(r.executed, false);
  assert.equal(r.reason, 'invalid-draw-range');
  r = exec.draw(pass, 3, 1, 0x100000000, 0);
  assert.equal(r.executed, false);
  assert.equal(r.reason, 'invalid-draw-range');
  assert.equal(exec.getStats().skippedInvalidRange - invalidRangeBefore, 2);
  assert.equal(exec.getStats().skippedByReason['invalid-draw-range'], 2);
});

test('DrawExecutor indirect draw/dispatch guards enforce 4B alignment, 16B/20B/12B bounds, safe ints, and INDIRECT usage', () => {
  const { device } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null });
  const renderPass = makeMockRenderPass();
  const computePass = makeMockComputePass();
  const renderPipe = makeMockRenderPipeline(1);
  const computePipe = device.createComputePipeline({});
  const ib = device.createBuffer({ size: 64, usage: INDEX_USAGE | BUFFER_USAGE.COPY_DST });

  const exact16 = device.createBuffer({ size: 16, usage: BUFFER_USAGE.INDIRECT });
  const exact12 = device.createBuffer({ size: 12, usage: BUFFER_USAGE.INDIRECT });
  const exact20 = device.createBuffer({ size: 20, usage: BUFFER_USAGE.INDIRECT });
  const noIndirect = device.createBuffer({ size: 64, usage: BUFFER_USAGE.STORAGE });

  exec.beginPass(renderPass);
  exec.setPipeline(renderPipe);
  exec.setIndexBuffer(ib, 'uint32', 0);

  // drawIndirect requires >=16B, 4B aligned, INDIRECT usage
  assert.equal(exec.executeDrawIndirect(renderPass, { indirectBuffer: exact12, indirectOffset: 0 }).executed, false);
  assert.equal(exec.executeDrawIndirect(renderPass, { indirectBuffer: exact16, indirectOffset: 2 }).executed, false);
  assert.equal(exec.executeDrawIndirect(renderPass, { indirectBuffer: exact16, indirectOffset: NaN }).executed, false);
  assert.equal(exec.executeDrawIndirect(renderPass, { indirectBuffer: noIndirect, indirectOffset: 0 }).executed, false);
  assert.equal(exec.executeDrawIndirect(renderPass, { indirectBuffer: exact16, indirectOffset: 0 }).executed, true);

  // drawIndexedIndirect requires >=20B
  assert.equal(exec.executeDrawIndexedIndirect(renderPass, { indirectBuffer: exact16, indirectOffset: 0 }).executed, false);
  assert.equal(exec.executeDrawIndexedIndirect(renderPass, { indirectBuffer: exact20, indirectOffset: 0 }).executed, true);

  // dispatchWorkgroupsIndirect requires >=12B, 4B aligned, INDIRECT usage
  assert.equal(
    exec.executeCompute(computePass, { pipeline: computePipe, indirectBuffer: exact12, indirectOffset: 2 }).executed,
    false
  );
  assert.equal(
    exec.executeCompute(computePass, { pipeline: computePipe, indirectBuffer: exact12, indirectOffset: 4 }).executed,
    false
  );
  assert.equal(
    exec.executeCompute(computePass, { pipeline: computePipe, indirectBuffer: noIndirect, indirectOffset: 0 }).executed,
    false
  );
  assert.equal(
    exec.executeCompute(computePass, { pipeline: computePipe, indirectBuffer: exact12, indirectOffset: 0 }).executed,
    true
  );

  // executeMultiPassInstancedDraw without clamping must NOT inflate clampedIndirectDraws
  const mpRes = exec.executeMultiPassInstancedDraw(renderPass, {
    draws: [
      { indirectBuffer: exact16, indirectOffset: 0, clamp: false },
      { indirectBuffer: exact16, indirectOffset: 0, clamp: false },
    ],
  });
  assert.equal(mpRes.ok, true);
  assert.equal(mpRes.executed, 2);
  assert.equal(mpRes.clamped, 0);
  assert.equal(exec.getStats().clampedIndirectDraws, 0);
});

test('invalidateResource invalidates bound pipeline, bound VBs/IB, and GPU clamp bind-group cache', () => {
  const { device, createdBindGroups } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null });
  const pass = makeMockRenderPass();
  const pipe = makeMockRenderPipeline(1);
  const bg0 = { _kind: 'bindGroup', id: 1 };
  const indirectBuf = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });

  exec.beginPass(pass);
  exec.setPipeline(pipe);
  exec.setBindGroup(0, bg0);
  const d0 = exec.draw(pass, 3, 1, 0, 0);
  assert.equal(d0.executed, true);

  // Warm the GPU clamp executor bind-group cache with indirectBuf
  const enc = makeMockEncoder();
  const c1 = exec.clampIndirectArgs(enc, INDIRECT_CLAMP_KIND.DRAW, indirectBuf, 0, { commandCount: 1 });
  assert.equal(c1.ok, true);
  const bgCountAfterWarm = createdBindGroups.length;

  // Invalidate pipeline -> next draw must re-emit setPipeline & setBindGroup
  exec.invalidateResource(pipe);
  const beforeRedraw = pass.calls.length;
  const d1 = exec.draw(pass, 3, 1, 0, 0);
  assert.equal(d1.executed, true);
  const redrawCalls = pass.calls.slice(beforeRedraw);
  assert.ok(redrawCalls.some((c) => c[0] === 'setPipeline' && c[1] === pipe));
  assert.ok(redrawCalls.some((c) => c[0] === 'setBindGroup' && c[2] === bg0));

  // Invalidate indirectBuf -> next clamp must recreate its bind group
  exec.invalidateResource(indirectBuf);
  const c2 = exec.clampIndirectArgs(enc, INDIRECT_CLAMP_KIND.DRAW, indirectBuf, 0, { commandCount: 1 });
  assert.equal(c2.ok, true);
  assert.equal(createdBindGroups.length, bgCountAfterWarm + 1);
});

// ---------------------------------------------------------------------------
// 5. Zero-alloc hot path & classic Web Worker dual-compatibility checks
// ---------------------------------------------------------------------------

test('Zero-alloc hot paths: zero JSON.stringify / Object.keys / Object.entries across 3D draws, mesh draws, and clamp passes', () => {
  const { device } = makeMockDevice();
  const exec = new DrawExecutor({ device, fallbackRouter: null, reuseDrawResult: true });
  const pass = makeMockRenderPass();
  const pipe = makeMockRenderPipeline(1);
  const meshPipe = device.createComputePipeline({});
  const bg0 = { _kind: 'bindGroup', id: 1 };
  const vb0 = device.createBuffer({ size: 256, usage: VERTEX_USAGE | BUFFER_USAGE.COPY_DST });
  const ib0 = device.createBuffer({ size: 256, usage: INDEX_USAGE | BUFFER_USAGE.COPY_DST });
  const drawBuf = device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });
  const mockTex = {
    _kind: 'texture',
    dimension: '2d',
    depthOrArrayLayers: 1,
    createView(desc) {
      return { _kind: 'textureView', desc };
    },
  };
  const enc = makeMockEncoder();

  // Warm up caches first
  exec.beginPass(pass);
  exec.setPipeline(pipe);
  exec.setBindGroup(0, bg0);
  exec.setVertexBuffer(0, vb0, 0);
  exec.setIndexBuffer(ib0, 'uint32', 0);
  assert.equal(exec.drawIndexed(pass, 3, 1, 0, 0, 0).executed, true);
  exec.getOrCreateTextureView(mockTex, { dimension: '2d' });
  assert.equal(exec.clampIndirectArgs(enc, INDIRECT_CLAMP_KIND.DRAW, drawBuf, 0, { commandCount: 1 }).ok, true);
  assert.equal(
    exec.executeMeshComputeDraw(enc, {
      renderPass: pass,
      meshPipeline: meshPipe,
      meshBindGroups: [bg0],
      workgroupCountX: 1,
      drawIndirectBuffer: drawBuf,
      drawCount: 1,
      renderPipeline: pipe,
    }).ok,
    true
  );

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbiddenCalls = 0;
  JSON.stringify = () => {
    forbiddenCalls += 1;
    return origStringify.apply(JSON, arguments);
  };
  Object.keys = (o) => {
    forbiddenCalls += 1;
    return origKeys(o);
  };
  Object.entries = (o) => {
    forbiddenCalls += 1;
    return origEntries(o);
  };

  try {
    const outScratch = {};
    for (let i = 0; i < 100; i += 1) {
      exec.drawIndexed(pass, 3, 1, 0, 0, 0);
      exec.getOrCreateTextureView(mockTex, { dimension: '2d' });
      exec.clampIndirectArgs(enc, INDIRECT_CLAMP_KIND.DRAW, drawBuf, 0, { commandCount: 1 }, outScratch);
      exec.executeMeshComputeDraw(
        enc,
        {
          renderPass: pass,
          meshPipeline: meshPipe,
          meshBindGroups: [bg0],
          workgroupCountX: 1,
          drawIndirectBuffer: drawBuf,
          drawCount: 1,
          renderPipeline: pipe,
        },
        outScratch
      );
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(forbiddenCalls, 0, 'Hot 3D draw/view/clamp/mesh loop must never call JSON.stringify/Object.keys/Object.entries');
});

test('Classic Web Worker importScripts dual compatibility for all 6 hardened draw & indirect modules', () => {
  const workersDir = path.resolve(process.cwd(), 'web', 'workers');
  const scriptOrder = [
    'indirect_command_codec.js',
    'indirect_clamp_shaders.js',
    'indirect_draw.js',
    'draw_pass_state.js',
    'draw_mesh_indirect.js',
    'draw_executor.js',
  ];

  const sandbox = {
    console,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    DataView,
    ArrayBuffer,
    Error,
    TypeError,
    RangeError,
    Reflect,
    Symbol,
    JSON,
    Boolean,
    String,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(workersDir, rel);
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  const ctx = vm.createContext(sandbox);

  // Load all 6 scripts twice (double importScripts must remain clean)
  for (let pass = 0; pass < 2; pass += 1) {
    for (const file of scriptOrder) {
      sandbox.importScripts(file);
    }
  }

  assert.equal(typeof sandbox.PlayGta6IndirectCommandCodec.isZeroCountShadowAt, 'function');
  assert.equal(typeof sandbox.PlayGta6IndirectClampShaders.GpuIndirectClampPass.prototype.invalidateBuffer, 'function');
  assert.equal(typeof sandbox.PlayGta6IndirectDraw.encodeMeshComputeThenDraw, 'function');
  assert.equal(typeof sandbox.PlayGta6DrawPassState.invalidateBoundPipeline, 'function');
  assert.equal(typeof sandbox.PlayGta6DrawMeshIndirect.executeMeshComputeDraw, 'function');
  assert.equal(typeof sandbox.PlayGta6DrawExecutor.DrawExecutor, 'function');
});
