import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const DrawExecutorMod = require('../web/workers/draw_executor.js');
const DrawMeshIndirectMod = require('../web/workers/draw_mesh_indirect.js');
const IndirectDrawMod = require('../web/workers/indirect_draw.js');
const LayoutGuardsMod = require('../web/workers/bind_group_layout_guards.js');

const { DrawExecutor } = DrawExecutorMod;
const {
  BUFFER_USAGE,
  INDIRECT_KIND,
  INDIRECT_CLAMP_KIND,
  IndirectArgsBuffer,
  IndirectDrawError,
} = IndirectDrawMod;

const VERTEX_USAGE = 0x0020;
const INDEX_USAGE = 0x0010;

function createMock3DDevice(opts = {}) {
  const maxWg = opts.maxComputeWorkgroupsPerDimension || 65535;
  let nextId = 1;
  const buffers = [];
  const bindGroups = [];
  const writes = [];
  let submitCount = 0;

  const device = {
    label: opts.label || 'mock-3d-device',
    features: new Set(opts.features || []),
    limits: {
      maxComputeWorkgroupsPerDimension: maxWg,
      minUniformBufferOffsetAlignment: 256,
    },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset, size) {
        if (opts.failWriteBuffer) {
          throw new Error('simulated writeBuffer failure');
        }
        const bytes =
          data instanceof Uint8Array
            ? dataOffset !== undefined && size !== undefined
              ? data.slice(dataOffset, dataOffset + size)
              : data.slice()
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
        if (buffer && buffer._bytes) {
          buffer._bytes.set(bytes, offset);
        }
        writes.push({ buffer, offset, bytes, dataOffset, size });
      },
      writeTexture() {},
      submit(cmds) {
        if (opts.failSubmit) {
          throw new Error('simulated queue.submit failure');
        }
        submitCount += 1;
        return cmds;
      },
    },
    createShaderModule(desc) {
      return { _kind: 'shaderModule', id: nextId++, code: desc.code, label: desc.label };
    },
    createBindGroupLayout(desc) {
      return { _kind: 'bgl', id: nextId++, entries: desc.entries, label: desc.label };
    },
    createPipelineLayout(desc) {
      return { _kind: 'pipelineLayout', id: nextId++, layouts: desc.bindGroupLayouts };
    },
    createComputePipeline(desc) {
      return {
        _kind: 'computePipeline',
        id: nextId++,
        desc,
        destroyed: false,
        getBindGroupLayout(idx) {
          return { _kind: 'bgl', owner: this.id, idx };
        },
      };
    },
    createRenderPipeline(desc) {
      return {
        _kind: 'renderPipeline',
        id: nextId++,
        desc,
        destroyed: false,
        getBindGroupLayout(idx) {
          return { _kind: 'bgl', owner: this.id, idx };
        },
      };
    },
    createBindGroup(desc) {
      if (opts.failCreateBindGroup) {
        throw new Error('simulated createBindGroup failure');
      }
      const bg = {
        _kind: 'bindGroup',
        kind: 'GPUBindGroup',
        id: nextId++,
        layout: desc.layout,
        entries: desc.entries,
        destroyed: false,
      };
      bindGroups.push(bg);
      return bg;
    },
    createBuffer(desc) {
      const buf = {
        _kind: 'buffer',
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        label: desc.label || '',
        _bytes: new Uint8Array(desc.size),
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      return {
        _kind: 'texture',
        id: nextId++,
        desc,
        dimension: desc.dimension || '2d',
        format: desc.format || 'rgba8unorm',
        destroyed: false,
        createView(viewDesc) {
          return { _kind: 'textureView', id: nextId++, desc: viewDesc, destroyed: false };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createSampler(desc) {
      return { _kind: 'sampler', id: nextId++, desc, destroyed: false };
    },
    createCommandEncoder(desc) {
      const copies = [];
      const computePasses = [];
      const renderPasses = [];
      return {
        label: desc && desc.label,
        copies,
        computePasses,
        renderPasses,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copies.push({ src, srcOff, dst, dstOff, size });
          if (src._bytes && dst._bytes) {
            dst._bytes.set(src._bytes.subarray(srcOff, srcOff + size), dstOff);
          }
        },
        beginComputePass(passDesc) {
          const p = createMockComputePass({
            label: passDesc && passDesc.label,
            throwOnDispatch: opts.throwOnComputeDispatch,
          });
          computePasses.push(p);
          return p;
        },
        beginRenderPass(passDesc) {
          const p = createMockRenderPass({
            label: passDesc && passDesc.label,
            throwOnSetPipeline: opts.throwOnRenderSetPipeline,
          });
          renderPasses.push(p);
          return p;
        },
        finish() {
          return { _kind: 'commandBuffer', copies, computePasses, renderPasses };
        },
      };
    },
  };

  return {
    device,
    buffers,
    bindGroups,
    writes,
    getSubmitCount: () => submitCount,
  };
}

function createMockRenderPass(opts = {}) {
  const calls = [];
  let ended = 0;
  return {
    label: opts.label || 'render-pass',
    calls,
    get ended() {
      return ended;
    },
    setPipeline(p) {
      if (opts.throwOnSetPipeline) {
        throw new Error('simulated render setPipeline failure');
      }
      calls.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn, start, len) {
      calls.push(['setBindGroup', slot, bg, dyn ? Array.from(dyn) : null, start, len]);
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
    multiDrawIndirect(buf, off, count) {
      calls.push(['multiDrawIndirect', buf, off, count]);
    },
    multiDrawIndexedIndirect(buf, off, count) {
      calls.push(['multiDrawIndexedIndirect', buf, off, count]);
    },
    end() {
      ended += 1;
      calls.push(['end']);
    },
  };
}

function createMockComputePass(opts = {}) {
  const calls = [];
  let ended = 0;
  return {
    label: opts.label || 'compute-pass',
    calls,
    get ended() {
      return ended;
    },
    setPipeline(p) {
      calls.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn, start, len) {
      calls.push(['setBindGroup', slot, bg, dyn ? Array.from(dyn) : null, start, len]);
    },
    dispatchWorkgroups(x, y, z) {
      if (opts.throwOnDispatch) {
        throw new Error('simulated compute dispatch failure');
      }
      calls.push(['dispatchWorkgroups', x, y, z]);
    },
    dispatchWorkgroupsIndirect(buf, off) {
      if (opts.throwOnDispatch) {
        throw new Error('simulated compute indirect dispatch failure');
      }
      calls.push(['dispatchWorkgroupsIndirect', buf, off]);
    },
    end() {
      ended += 1;
      calls.push(['end']);
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Multi-command clamped drawIndirect/drawIndexedIndirect & stale-ref hygiene
// ---------------------------------------------------------------------------

test('executeClampedDrawIndirect / DrawIndexedIndirect issues all clamped commands and clears stale refs on reused results', () => {
  const env = createMock3DDevice();
  const exec = new DrawExecutor({ device: env.device, reuseDrawResult: true });
  const enc = env.device.createCommandEncoder();
  const pass = createMockRenderPass();
  const pipe = env.device.createRenderPipeline({});
  const ib = env.device.createBuffer({ size: 512, usage: INDEX_USAGE });
  const srcIndirect = env.device.createBuffer({
    size: 512,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
  });

  exec.beginPass();
  exec.setPipeline(pipe);
  exec.setIndexBuffer(ib, 'uint32', 0);

  // Multi-command clamped indexed indirect draw (4 commands) must issue ALL 4 draws, not drop 1..3!
  const clampedRes = exec.executeClampedDrawIndexedIndirect(enc, pass, {
    indirectBuffer: srcIndirect,
    indirectOffset: 0,
    commandCount: 4,
    maxIndexCount: 1024,
    maxInstanceCount: 16,
  });
  assert.equal(clampedRes.executed, true);
  assert.equal(clampedRes.clamped, true);
  assert.equal(clampedRes.drawsIssued, 4);
  assert.equal(clampedRes.zeroedFirstInstance, true);
  assert.ok(clampedRes.clampedBuffer);
  assert.equal(exec._scratchClampResult.dstBuffer, null, '_scratchClampResult must not retain dstBuffer');

  const indexedIndirectCalls = pass.calls.filter((c) => c[0] === 'drawIndexedIndirect');
  assert.equal(indexedIndirectCalls.length, 4);
  assert.deepEqual(
    indexedIndirectCalls.map((c) => c[2]),
    [
      clampedRes.clampedOffset,
      clampedRes.clampedOffset + 20,
      clampedRes.clampedOffset + 40,
      clampedRes.clampedOffset + 60,
    ]
  );
  assert.equal(exec.getStats().clampedIndirectDraws, 4);

  // Subsequent UNCLAMPED indirect draw reusing the same result object must reset clamped/clampedBuffer!
  const unclampedRes = exec.drawIndexedIndirect(pass, srcIndirect, 0);
  assert.strictEqual(unclampedRes, clampedRes);
  assert.equal(unclampedRes.executed, true);
  assert.equal(unclampedRes.clamped, false);
  assert.equal(unclampedRes.clampedBuffer, null);
  assert.equal(unclampedRes.zeroedFirstInstance, false);

  // Clamped indirect compute dispatch clears bound pass state after ending owned pass
  const computePipe = env.device.createComputePipeline({});
  exec.setComputePipeline(computePipe);
  const compClamped = exec.executeClampedDispatchIndirect(enc, null, {
    indirectBuffer: srcIndirect,
    indirectOffset: 0,
    maxWorkgroupsX: 256,
  });
  assert.equal(compClamped.executed, true);
  assert.equal(compClamped.clamped, true);
  assert.equal(exec._boundPass, null, 'owned compute pass end must clear tracked bound pass');

  // Reused compute result resets all stale fields on failed clamp
  const compFailed = exec.executeClampedDispatchIndirect(enc, null, {
    indirectBuffer: null,
    indirectOffset: 0,
  });
  assert.strictEqual(compFailed, compClamped);
  assert.equal(compFailed.executed, false);
  assert.equal(compFailed.skipped, true);
  assert.equal(compFailed.clamped, false);
  assert.equal(compFailed.clampedBuffer, null);
  assert.equal(compFailed.clampedOffset, 0);

  exec.destroy();
});

// ---------------------------------------------------------------------------
// 2. Mesh-compute -> render-pass handoff, unclamped bounds, and owned-pass cleanup
// ---------------------------------------------------------------------------

test('executeMeshComputeDraw enforces unclamped batch caps, aborts on renderBindGroups error, and always ends owned passes on throw', () => {
  const env = createMock3DDevice();
  const exec = new DrawExecutor({ device: env.device });
  const meshPipe = env.device.createComputePipeline({});
  const renderPipe = env.device.createRenderPipeline({});
  const drawBuf = env.device.createBuffer({
    size: 512,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
  });

  // 1. Unclamped mesh draw respects maxIndirectBatchCount (rejects when clampBatch: false, clamps when true)
  const encReject = env.device.createCommandEncoder();
  const resReject = exec.executeMeshComputeDraw(encReject, {
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 2,
    drawIndirectBuffer: drawBuf,
    drawCount: 20,
    clampDrawIndirect: false,
    maxIndirectBatchCount: 4,
    clampBatch: false,
  });
  assert.equal(resReject.ok, false);
  assert.equal(resReject.reason, 'BATCH_LIMIT_EXCEEDED');

  const encClamp = env.device.createCommandEncoder();
  const resClamp = exec.executeMeshComputeDraw(encClamp, {
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 2,
    drawIndirectBuffer: drawBuf,
    drawCount: 20,
    clampDrawIndirect: false,
    maxIndirectBatchCount: 3,
    clampBatch: true,
  });
  assert.equal(resClamp.ok, true);
  assert.equal(resClamp.drawsIssued, 3);
  assert.equal(encClamp.computePasses[0].ended, 1);
  assert.equal(encClamp.renderPasses[0].ended, 1);

  // 2. Render bind-group build failure aborts Stage 4 without issuing draws or leaking staged state
  const failBgEnv = createMock3DDevice({ failCreateBindGroup: true });
  const failExec = new DrawExecutor({ device: failBgEnv.device });
  const globalBg0 = { kind: 'GPUBindGroup', id: 999 };
  failExec.setBindGroup(0, globalBg0);
  const encBgFail = failBgEnv.device.createCommandEncoder();
  const resBgFail = failExec.executeMeshComputeDraw(encBgFail, {
    meshPipeline: failBgEnv.device.createComputePipeline({}),
    renderPipeline: failBgEnv.device.createRenderPipeline({}),
    workgroupCountX: 1,
    drawIndirectBuffer: failBgEnv.device.createBuffer({
      size: 128,
      usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
    }),
    clampDrawIndirect: false,
    renderBindGroups: [
      { groupIndex: 0, entries: [{ binding: 0, resource: { buffer: drawBuf, offset: 0, size: 64 } }] },
    ],
  });
  assert.equal(resBgFail.ok, false);
  assert.equal(resBgFail.drawsIssued, 0);
  assert.equal(resBgFail.reason, 'render-bindgroup-failed');
  assert.equal(encBgFail.renderPasses[0].ended, 1, 'owned render pass must still be ended');
  assert.equal(failExec._stagedBgGroups[0], globalBg0, 'pre-staged BG0 must be restored');

  // 3. Unexpected exception inside Stage 4 still ends owned render pass and clears scratch refs
  const encThrow = env.device.createCommandEncoder();
  const origSetPipeline = exec.setPipeline.bind(exec);
  let throwOnce = true;
  exec.setPipeline = (p) => {
    if (throwOnce) {
      throwOnce = false;
      throw new Error('simulated stage 4 throw');
    }
    return origSetPipeline(p);
  };
  assert.throws(
    () =>
      exec.executeMeshComputeDraw(encThrow, {
        meshPipeline: meshPipe,
        renderPipeline: renderPipe,
        workgroupCountX: 1,
        drawIndirectBuffer: drawBuf,
        clampDrawIndirect: false,
      }),
    /simulated stage 4 throw/
  );
  assert.equal(encThrow.renderPasses[0].ended, 1, 'owned render pass must end even on exception');
  assert.equal(exec._scratchMeshDrawArgs.pipeline, null);
  assert.equal(exec._scratchMeshDrawArgs.indirectBuffer, null);

  failExec.destroy();
  exec.destroy();
});

test('encodeMeshComputeThenDraw ends owned passes on throw, forwards batch options, and supports 5-arg dynamic offsets', () => {
  // 1. Owned compute pass ends cleanly even if dispatchWorkgroups throws
  const throwCompEnv = createMock3DDevice({ throwOnComputeDispatch: true });
  const encCompThrow = throwCompEnv.device.createCommandEncoder();
  assert.throws(
    () =>
      IndirectDrawMod.encodeMeshComputeThenDraw(encCompThrow, {
        device: throwCompEnv.device,
        meshPipeline: throwCompEnv.device.createComputePipeline({}),
        renderPipeline: throwCompEnv.device.createRenderPipeline({}),
        workgroupCountX: 1,
        drawIndirectBuffer: throwCompEnv.device.createBuffer({
          size: 128,
          usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
        }),
        clampDrawIndirect: false,
      }),
    /simulated compute dispatch failure/
  );
  assert.equal(encCompThrow.computePasses[0].ended, 1, 'owned compute pass must end on throw');

  // 2. Owned render pass ends cleanly even if setPipeline throws
  const throwRenEnv = createMock3DDevice({ throwOnRenderSetPipeline: true });
  const encRenThrow = throwRenEnv.device.createCommandEncoder();
  assert.throws(
    () =>
      IndirectDrawMod.encodeMeshComputeThenDraw(encRenThrow, {
        device: throwRenEnv.device,
        meshPipeline: throwRenEnv.device.createComputePipeline({}),
        renderPipeline: throwRenEnv.device.createRenderPipeline({}),
        workgroupCountX: 1,
        drawIndirectBuffer: throwRenEnv.device.createBuffer({
          size: 128,
          usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
        }),
        clampDrawIndirect: false,
      }),
    /simulated render setPipeline failure/
  );
  assert.equal(encRenThrow.renderPasses[0].ended, 1, 'owned render pass must end on throw');

  // 3. 5-arg dynamicOffsets slicing & unclamped batch options forwarding
  const env = createMock3DDevice();
  const enc = env.device.createCommandEncoder();
  const dynArr = new Uint32Array([0, 256, 512, 768]);
  const meshBg = { kind: 'GPUBindGroup', id: 1 };
  const renderBg = { kind: 'GPUBindGroup', id: 2 };
  const drawBuf = env.device.createBuffer({
    size: 16 * 5,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
  });
  const out = {};
  const res = IndirectDrawMod.encodeMeshComputeThenDraw(
    enc,
    {
      device: env.device,
      meshPipeline: env.device.createComputePipeline({}),
      renderPipeline: env.device.createRenderPipeline({}),
      meshBindGroups: [
        { groupIndex: 0, bindGroup: meshBg, dynamicOffsets: dynArr, dynamicOffsetsDataStart: 1, dynamicOffsetsDataLength: 2 },
      ],
      renderBindGroups: [
        { groupIndex: 0, bindGroup: renderBg, dynamicOffsets: dynArr, dynamicOffsetsDataStart: 2, dynamicOffsetsDataLength: 1 },
      ],
      workgroupCountX: 4,
      drawIndirectBuffer: drawBuf,
      drawCount: 5,
      clampDrawIndirect: false,
      maxIndirectBatchCount: 3,
      clampBatch: true,
    },
    out
  );
  assert.strictEqual(res, out);
  assert.equal(res.ok, true);
  assert.equal(res.drawsIssued, 3, 'unclamped batch must honor maxIndirectBatchCount: 3');
  const compBgCall = enc.computePasses[0].calls.find((c) => c[0] === 'setBindGroup');
  assert.equal(compBgCall[4], 1);
  assert.equal(compBgCall[5], 2);
  const renBgCall = enc.renderPasses[0].calls.find((c) => c[0] === 'setBindGroup');
  assert.equal(renBgCall[4], 2);
  assert.equal(renBgCall[5], 1);

  IndirectDrawMod.onDeviceLost(env.device);
});

// ---------------------------------------------------------------------------
// 3. Zero-count draw early-outs & multi-pass instanced all-elided correctness
// ---------------------------------------------------------------------------

test('Zero-count early-outs preserve staged pass state and all-elided executeMultiPassInstancedDraw returns ok: true', () => {
  const env = createMock3DDevice();
  const exec = new DrawExecutor({ device: env.device });
  const pass = createMockRenderPass();
  const pipeA = env.device.createRenderPipeline({});
  const pipeB = env.device.createRenderPipeline({});
  const bgA = { kind: 'GPUBindGroup', id: 10 };
  const bgB = { kind: 'GPUBindGroup', id: 11 };
  const vbA = env.device.createBuffer({ size: 256, usage: VERTEX_USAGE });
  const vbB = env.device.createBuffer({ size: 256, usage: VERTEX_USAGE });

  exec.beginPass();
  exec.setPipeline(pipeA);
  exec.setBindGroup(0, bgA);
  exec.setVertexBuffer(0, vbA, 0);
  assert.equal(exec.draw(pass, 3, 1, 0, 0).executed, true);

  // Stage new state, then issue zero-count direct & indexed draws — must early-out WITHOUT corrupting dirty bits
  exec.setPipeline(pipeB);
  exec.setBindGroup(0, bgB);
  exec.setVertexBuffer(0, vbB, 0);
  const callsBeforeZero = pass.calls.length;
  const z1 = exec.draw(pass, 0, 1, 0, 0);
  const z2 = exec.draw(pass, 3, 0, 0, 0);
  const z3 = exec.drawIndexed(pass, 0, 1, 0, 0, 0);
  assert.equal(z1.skipped, true);
  assert.equal(z2.skipped, true);
  assert.equal(z3.skipped, true);
  assert.equal(pass.calls.length, callsBeforeZero, 'zero-count draws must emit zero WebGPU pass calls');

  // Next non-zero draw MUST still emit pipeB, bgB, vbB!
  assert.equal(exec.draw(pass, 6, 2, 0, 0).executed, true);
  const afterZeroCalls = pass.calls.slice(callsBeforeZero);
  assert.ok(afterZeroCalls.some((c) => c[0] === 'setPipeline' && c[1] === pipeB));
  assert.ok(afterZeroCalls.some((c) => c[0] === 'setBindGroup' && c[2] === bgB));
  assert.ok(afterZeroCalls.some((c) => c[0] === 'setVertexBuffer' && c[2] === vbB));

  // executeMultiPassInstancedDraw with ONLY zero-count draws must return ok: true (clean elision)
  const mpOut = {};
  const mpAllZero = exec.executeMultiPassInstancedDraw(
    pass,
    {
      draws: [
        { vertexCount: 0, instanceCount: 1 },
        { indexed: true, indexCount: 0, instanceCount: 4 },
        { vertexCount: 12, instanceCount: 0 },
      ],
    },
    mpOut
  );
  assert.strictEqual(mpAllZero, mpOut);
  assert.equal(mpAllZero.ok, true, 'all-elided zero-count multi-pass batch must report ok: true');
  assert.equal(mpAllZero.executed, 0);
  assert.equal(mpAllZero.elided, 3);
  assert.equal(mpAllZero.skipped, 3);

  exec.destroy();
});

// ---------------------------------------------------------------------------
// 4. Bounded caches, IndirectArgsBuffer dirty-range caps, failed-grow cleanup, & device-lost teardown
// ---------------------------------------------------------------------------

test('IndirectArgsBuffer bounds dirty ranges, enforces maxCapacity, cleans up failed grow, and recovers onDeviceLost', () => {
  const env = createMock3DDevice();
  const argsBuf = new IndirectArgsBuffer({
    device: env.device,
    kind: INDIRECT_KIND.DRAW_INDEXED,
    capacity: 16,
    maxCapacity: 32,
  });

  // Allocate 16 slots and hammer non-adjacent alternating updates 1,000 times before flush
  for (let i = 0; i < 16; i += 1) {
    argsBuf.allocate({ indexCount: 36, instanceCount: 1 });
  }
  for (let i = 0; i < 1000; i += 1) {
    argsBuf.setArgs(0, { indexCount: 36 + i, instanceCount: 1 });
    argsBuf.setArgs(8, { indexCount: 72 + i, instanceCount: 2 });
    argsBuf.setArgs(15, { indexCount: 108 + i, instanceCount: 3 });
  }
  assert.ok(
    argsBuf.dirty.length <= 256,
    `dirty range array must stay strictly bounded, got ${argsBuf.dirty.length}`
  );
  const writes = argsBuf.flush();
  assert.ok(writes >= 1);
  assert.equal(argsBuf.dirty.length, 0);
  // Exact latest values written to GPU shadow & buffer bytes
  assert.equal(argsBuf.getArgs(0).indexCount, 36 + 999);
  assert.equal(argsBuf.getArgs(8).indexCount, 72 + 999);
  assert.equal(argsBuf.getArgs(15).indexCount, 108 + 999);

  // maxCapacity (32) enforcement
  for (let i = 0; i < 16; i += 1) {
    argsBuf.allocate({ indexCount: 6, instanceCount: 1 });
  }
  assert.equal(argsBuf.capacity, 32);
  assert.throws(
    () => argsBuf.allocate({ indexCount: 6, instanceCount: 1 }),
    (err) => err instanceof IndirectDrawError && err.code === 'FULL'
  );

  // Failed grow destroys newly allocated GPU buffer (zero GPU leak)
  const failEnv = createMock3DDevice({ failSubmit: true });
  const leakBuf = new IndirectArgsBuffer({
    device: failEnv.device,
    kind: INDIRECT_KIND.DRAW,
    capacity: 4,
    maxCapacity: 16,
  });
  const initialBuf = leakBuf.buffer;
  assert.throws(() => leakBuf.grow(8), /simulated queue\.submit failure/);
  assert.equal(leakBuf.buffer, initialBuf);
  assert.equal(leakBuf.capacity, 4);
  assert.equal(failEnv.buffers.length, 2);
  assert.equal(failEnv.buffers[1].destroyed, true, 'aborted grow buffer must be destroyed');
  leakBuf.destroy();

  // onDeviceLost(nextDevice) destroys old GPU buffer, clears state, and creates fresh GPU buffer
  const oldGpuBuf = argsBuf.buffer;
  const env2 = createMock3DDevice({ label: 'recovered-device' });
  argsBuf.onDeviceLost(env2.device);
  assert.equal(oldGpuBuf.destroyed, true, 'old GPU buffer must be destroyed onDeviceLost');
  assert.equal(argsBuf.destroyed, false);
  assert.equal(argsBuf.liveCount, 0);
  assert.notEqual(argsBuf.buffer, oldGpuBuf);
  assert.equal(argsBuf.buffer.destroyed, false);
  const s0 = argsBuf.allocate({ indexCount: 12, instanceCount: 2 });
  assert.equal(s0, 0);
  assert.equal(argsBuf.flush(), 1);

  // onDeviceLost() without replacement device marks buffer destroyed & destroys GPU buffer
  const recoveredGpuBuf = argsBuf.buffer;
  argsBuf.onDeviceLost();
  assert.equal(recoveredGpuBuf.destroyed, true);
  assert.equal(argsBuf.destroyed, true);
  assert.throws(() => argsBuf.allocate(), (err) => err instanceof IndirectDrawError && err.code === 'DESTROYED');
});

test('DrawExecutor reset({ caches: true }), onDeviceLost(), and destroy() release clamp & scratch GPU buffers cleanly', () => {
  const env = createMock3DDevice();
  const exec = new DrawExecutor({ device: env.device, reuseDrawResult: true });
  const enc = env.device.createCommandEncoder();
  const pass = createMockRenderPass();
  const pipe = env.device.createRenderPipeline({});
  const srcIndirect = env.device.createBuffer({
    size: 512,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT,
  });

  exec.beginPass();
  exec.setPipeline(pipe);
  const r1 = exec.executeClampedDrawIndirect(enc, pass, {
    indirectBuffer: srcIndirect,
    commandCount: 2,
    maxVertexCount: 512,
  });
  assert.equal(r1.executed, true);
  const clampExec = exec.getIndirectClampExecutor();
  const paramsBuf = clampExec._paramsBuffer;
  const ringBuf = clampExec._outputRingBuffer;
  assert.ok(paramsBuf && !paramsBuf.destroyed);
  assert.ok(ringBuf && !ringBuf.destroyed);

  // reset({ caches: true }) destroys owned clamp GPU buffers and clears reusable result refs
  exec.reset({ caches: true });
  assert.equal(paramsBuf.destroyed, true, 'reset({ caches: true }) must destroy clamp params buffer');
  assert.equal(ringBuf.destroyed, true, 'reset({ caches: true }) must destroy clamp output ring');
  assert.equal(exec._reusableIndirectResult.clampedBuffer, null);
  assert.equal(exec._reusableComputeResult.clampedBuffer, null);
  assert.equal(exec._lastResolvedTextureSource, null);

  // Overflow bind-group layout cache stays strictly bounded (<= 64)
  const overflowPipe = {
    getBindGroupLayout(idx) {
      return { id: idx };
    },
  };
  for (let i = 4; i < 120; i += 1) {
    exec._getPipelineBindGroupLayout(overflowPipe, i);
  }
  const slots = exec._bindGroupLayoutCache.get(overflowPipe);
  assert.ok(slots && slots[4] instanceof Map);
  assert.ok(slots[4].size <= 64, `overflow BGL cache must be bounded <= 64, got ${slots[4].size}`);

  // Recreate clamp resources, then verify onDeviceLost() destroys them
  const r2 = exec.executeClampedDrawIndirect(enc, pass, {
    indirectBuffer: srcIndirect,
    commandCount: 1,
    maxVertexCount: 256,
  });
  assert.equal(r2.executed, true);
  const paramsBuf2 = exec._indirectClampExecutor._paramsBuffer;
  const ringBuf2 = exec._indirectClampExecutor._outputRingBuffer;
  exec.onDeviceLost();
  assert.equal(paramsBuf2.destroyed, true);
  assert.equal(ringBuf2.destroyed, true);
  assert.equal(exec._indirectClampExecutor, null);

  exec.destroy();
});

// ---------------------------------------------------------------------------
// 5. Zero-alloc hot paths (coerced views, fallback shader router, 3D draw/mesh/indirect)
// ---------------------------------------------------------------------------

test('Zero-alloc hot paths: coerced texture views, fallback shader router, and dense 3D draw/mesh/indirect loop', () => {
  const env = createMock3DDevice();
  const fakeRouter = {
    resolve(hash, stage) {
      return {
        wgsl:
          stage === 'vertex'
            ? '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }'
            : '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
        source: 'builtin',
        entryPoint: stage === 'vertex' ? 'vs_main' : 'fs_main',
        profile: 'default',
      };
    },
  };
  const exec = new DrawExecutor({
    device: env.device,
    shaderFallbackRouter: fakeRouter,
    reuseDrawResult: true,
  });

  // Verify resolveCompatibleTextureView coerces 2d-array -> 2d with extra descriptor fields & hits cache
  const tex2dArray = {
    dimension: '2d',
    depthOrArrayLayers: 4,
    format: 'rgba8unorm',
    createViewCalls: 0,
    lastDesc: null,
    createView(desc) {
      this.createViewCalls += 1;
      this.lastDesc = desc;
      return { _kind: 'textureView', desc };
    },
  };
  const layout2dEntry = { texture: { viewDimension: '2d', sampleType: 'float', multisampled: false } };
  const extraViewDesc = { dimension: '2d-array', baseArrayLayer: 1, arrayLayerCount: 2, format: 'rgba8unorm', baseMipLevel: 0, mipLevelCount: 1 };

  const v1 = exec.resolveCompatibleTextureView(tex2dArray, layout2dEntry, extraViewDesc);
  assert.ok(v1);
  assert.equal(tex2dArray.createViewCalls, 1);
  assert.notEqual(tex2dArray.lastDesc, exec._scratchCoercedFullViewDesc, 'cache miss must pass non-aliased descriptor');
  assert.equal(tex2dArray.lastDesc.dimension, '2d');
  assert.equal(tex2dArray.lastDesc.format, 'rgba8unorm');

  // Public resolveFallbackShaders returns fresh standalone objects (does not alias internal scratch)
  const pubRes = exec.resolveFallbackShaders({ vertexCount: 3 });
  assert.ok(pubRes && pubRes.vertex && pubRes.fragment);
  assert.notStrictEqual(pubRes.vertex, exec._scratchRouterVs);
  assert.notStrictEqual(pubRes.fragment, exec._scratchRouterFs);

  // Warm up hot paths
  const pass = createMockRenderPass();
  const enc = env.device.createCommandEncoder();
  const pipe = env.device.createRenderPipeline({});
  const meshPipe = env.device.createComputePipeline({});
  const bg0 = { kind: 'GPUBindGroup', id: 1 };
  const vb0 = env.device.createBuffer({ size: 512, usage: VERTEX_USAGE });
  const ib0 = env.device.createBuffer({ size: 512, usage: INDEX_USAGE });
  const indBuf = env.device.createBuffer({ size: 512, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.INDIRECT });

  exec.beginPass();
  exec.setPipeline(pipe);
  exec.setBindGroup(0, bg0);
  exec.setVertexBuffer(0, vb0, 0);
  exec.setIndexBuffer(ib0, 'uint32', 0);
  exec.drawIndexed(pass, 36, 4, 0, -4, 0);
  exec.executeClampedDrawIndexedIndirect(enc, pass, { indirectBuffer: indBuf, commandCount: 2 });
  exec.executeDraw(pass, { pipeline: { isFallback: true }, vertexCount: 3 });

  // Guard against forbidden allocations in hot loop
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  const origValues = Object.values;
  let forbiddenCalls = 0;
  JSON.stringify = (...a) => {
    forbiddenCalls += 1;
    return origStringify(...a);
  };
  Object.keys = (o) => {
    forbiddenCalls += 1;
    return origKeys(o);
  };
  Object.entries = (o) => {
    forbiddenCalls += 1;
    return origEntries(o);
  };
  Object.values = (o) => {
    forbiddenCalls += 1;
    return origValues(o);
  };

  try {
    const outScratch = {};
    const meshSpec = {
      renderPass: pass,
      meshPipeline: meshPipe,
      meshBindGroups: [bg0],
      workgroupCountX: 2,
      drawIndirectBuffer: indBuf,
      drawCount: 2,
      indexed: true,
      renderPipeline: pipe,
    };
    const batchOpts = { indexed: true, count: 4, baseOffset: 0, stride: 20, out: outScratch };
    for (let i = 0; i < 100; i += 1) {
      exec.resolveCompatibleTextureView(tex2dArray, layout2dEntry, extraViewDesc);
      exec.drawIndexed(pass, 36, 4, 0, -4, 0);
      exec.executeDraw(pass, { pipeline: { isFallback: true }, vertexCount: 3 });
      exec.executeMeshComputeDraw(enc, meshSpec, outScratch);
      IndirectDrawMod.dispatchIndirectBatch(pass, indBuf, batchOpts, outScratch);
    }
    assert.equal(tex2dArray.createViewCalls, 1, 'coerced texture view must stay 100% cache-hit');
    assert.equal(forbiddenCalls, 0, 'zero JSON.stringify / Object.keys / Object.entries / Object.values on hot paths');
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
    Object.values = origValues;
  }

  assert.ok(LayoutGuardsMod);
  exec.destroy();
});

// ---------------------------------------------------------------------------
// 6. Dual classic Web Worker (importScripts + globalThis.PlayGta6*) + Node CommonJS
// ---------------------------------------------------------------------------

test('Classic Web Worker importScripts + Node CommonJS dual compatibility for hardened 3D draw/mesh/indirect modules', () => {
  const files = ['draw_executor.js', 'draw_mesh_indirect.js', 'indirect_draw.js'];
  for (const name of files) {
    const src = fs.readFileSync(path.join(workersDir, name), 'utf8');
    assert.ok(!/^\s*(import|export)\b/m.test(src), `${name} must remain classic-worker compatible (no ESM syntax)`);
  }

  // Node CommonJS exports match globals
  assert.strictEqual(globalThis.PlayGta6DrawExecutor, DrawExecutorMod);
  assert.strictEqual(globalThis.PlayGta6DrawMeshIndirect, DrawMeshIndirectMod);
  assert.strictEqual(globalThis.PlayGta6IndirectDraw, IndirectDrawMod);
  assert.equal(typeof DrawMeshIndirectMod.unwrapRouterResultInto, 'function');
  assert.equal(typeof IndirectDrawMod.clearCaches, 'function');
  assert.equal(typeof IndirectDrawMod.onDeviceLost, 'function');
  assert.equal(typeof IndirectDrawMod.IndirectArgsBuffer.prototype.onDeviceLost, 'function');

  // Isolated classic Web Worker VM loading via importScripts (plus double-load safety)
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    ArrayBuffer,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    RegExp,
    Reflect,
    Symbol,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  sandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      const abs = path.resolve(workersDir, rel);
      vm.runInContext(fs.readFileSync(abs, 'utf8'), sandbox, { filename: abs });
    }
  };

  sandbox.importScripts('./indirect_draw.js', './draw_executor.js');
  // Double importScripts must not throw
  assert.doesNotThrow(() => sandbox.importScripts('./indirect_draw.js', './draw_mesh_indirect.js', './draw_executor.js'));

  assert.ok(sandbox.PlayGta6DrawExecutor);
  assert.ok(sandbox.PlayGta6DrawMeshIndirect);
  assert.ok(sandbox.PlayGta6IndirectDraw);
  assert.equal(typeof sandbox.PlayGta6IndirectDraw.onDeviceLost, 'function');
  assert.equal(typeof sandbox.PlayGta6DrawMeshIndirect.unwrapRouterResultInto, 'function');

  // End-to-end 3D mesh + indirect + device-lost inside the Worker VM
  const env = createMock3DDevice();
  const vmExec = new sandbox.PlayGta6DrawExecutor.DrawExecutor({ device: env.device, reuseDrawResult: true });
  const vmBuf = new sandbox.PlayGta6IndirectDraw.IndirectArgsBuffer({
    device: env.device,
    kind: 'drawIndexed',
    capacity: 8,
    maxCapacity: 16,
  });
  const slot = vmBuf.allocate({ indexCount: 24, instanceCount: 2 });
  assert.equal(slot, 0);
  assert.equal(vmBuf.flush(), 1);
  const enc = env.device.createCommandEncoder();
  const pass = createMockRenderPass();
  const meshRes = vmExec.executeMeshComputeDraw(enc, {
    renderPass: pass,
    meshPipeline: env.device.createComputePipeline({}),
    renderPipeline: env.device.createRenderPipeline({}),
    workgroupCountX: 2,
    drawIndirectBuffer: vmBuf.buffer,
    drawCount: 1,
    indexed: true,
    indexBuffer: { buffer: env.device.createBuffer({ size: 128, usage: INDEX_USAGE }), format: 'uint32' },
  });
  assert.equal(meshRes.ok, true);
  assert.equal(meshRes.drawsIssued, 1);

  vmBuf.onDeviceLost();
  vmExec.onDeviceLost();
  sandbox.PlayGta6IndirectDraw.onDeviceLost(env.device);
  vmExec.destroy();
});
