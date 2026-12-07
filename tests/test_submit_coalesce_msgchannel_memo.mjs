'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const workerMod = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const perfHelpers = require('../web/workers/wgpu_pass_perf_helpers.js');
const aliasHelpers = require('../web/workers/wgpu_pass_alias_helpers.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');
const slicerMod = require('../web/workers/ring_drain_slicer.js');
const submitCapMod = require('../web/workers/gpu_submit_cap.js');

const { WgpuCommandProcessor, OPCODES } = workerMod;

const STAGE = Object.freeze({ VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
const BUF_USAGE = Object.freeze({
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
});

function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return packet(opcode, new Uint8Array(buf));
}

function concat(...parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function createBufferPacket(id, usage, size) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage >>> 0, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function createShaderPacket(id, stage, wgsl) {
  const code = new TextEncoder().encode(wgsl);
  const buf = new ArrayBuffer(16 + code.byteLength);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, code.byteLength, true);
  dv.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(code);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 0, true);
  dv.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 24 + i * 24;
    dv.setUint32(b, e.binding, true);
    dv.setUint32(b + 4, e.visibility, true);
    dv.setUint8(b + 8, e.type);
    dv.setUint8(b + 9, e.subtype || 0);
    dv.setUint8(b + 10, e.dimension || 0);
    dv.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
    dv.setUint32(b + 12, e.storageFormat || 0, true);
    dv.setBigUint64(b + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    dv.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
}

function createBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 16 + i * 48;
    dv.setUint32(b, e.binding, true);
    dv.setUint32(b + 4, e.type, true);
    dv.setUint32(b + 8, e.id, true);
    dv.setBigUint64(b + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(b + 24, BigInt(e.size || 0), true);
  }
  return packet(OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function createRenderPipelinePacket(id, vsId, fsId) {
  const buf = new ArrayBuffer(24);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, 0, true);
  dv.setUint32(16, 0, true);
  dv.setUint32(20, 0, true);
  return packet(OPCODES.CREATE_RENDER_PIPELINE, new Uint8Array(buf));
}

function createMockGpu() {
  let nextHandle = 1;
  const submitArgs = [];
  const submitSnapshots = [];
  const dispatches = [];
  const draws = [];
  const drawIndexedCalls = [];
  const setBindGroupCalls = [];
  const setViewportCalls = [];

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxVertexBuffers: 8,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createBuffer(desc) {
      return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) {
      return {
        handle: nextHandle++,
        width: desc.size.width || desc.size[0],
        height: desc.size.height || desc.size[1],
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView() { return { handle: nextHandle++ }; },
        destroy() { this.destroyed = true; },
      };
    },
    createShaderModule(desc) {
      return { handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { handle: nextHandle++, entries: (desc.entries || []).slice() };
    },
    createPipelineLayout(desc) {
      return { handle: nextHandle++, bindGroupLayouts: (desc.bindGroupLayouts || []).slice() };
    },
    createBindGroup(desc) {
      return { handle: nextHandle++, layout: desc.layout, entries: (desc.entries || []).slice(), desc };
    },
    createComputePipeline(desc) {
      return {
        handle: nextHandle++,
        desc,
        getBindGroupLayout(g) { return desc.layout?.bindGroupLayouts?.[g] || { handle: 900 + g }; },
      };
    },
    createRenderPipeline(desc) {
      return {
        handle: nextHandle++,
        desc,
        getBindGroupLayout(g) { return desc.layout?.bindGroupLayouts?.[g] || { handle: 800 + g }; },
      };
    },
    createCommandEncoder() {
      const id = nextHandle++;
      return {
        id,
        beginRenderPass() {
          const passId = nextHandle++;
          return {
            passId,
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup(slot, bg, dyn) { setBindGroupCalls.push({ passId, slot, bg, dyn }); },
            setViewport(x, y, w, h, minD, maxD) { setViewportCalls.push({ passId, x, y, w, h, minD, maxD }); },
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw(vc, ic, fv, fi) { draws.push({ passId, vc, ic, fv, fi }); },
            drawIndexed(ic, inst, fi, bv, finst) { drawIndexedCalls.push({ passId, ic, inst, fi, bv, finst }); },
            end() {},
          };
        },
        beginComputePass() {
          const passId = nextHandle++;
          return {
            passId,
            setPipeline() {},
            setBindGroup(slot, bg, dyn) { setBindGroupCalls.push({ passId, slot, bg, dyn }); },
            dispatchWorkgroups(x, y, z) { dispatches.push({ passId, x, y, z }); },
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() { return { encoderId: id }; },
      };
    },
    queue: {
      _noRetainSubmitList: true,
      submit(cbs) {
        submitArgs.push(cbs);
        submitSnapshots.push(cbs.slice());
      },
      writeBuffer() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return {
        width: 1280,
        height: 720,
        format: 'bgra8unorm',
        createView() { return { handle: nextHandle++ }; },
      };
    },
  };

  return { device, ctx, submitArgs, submitSnapshots, dispatches, draws, drawIndexedCalls, setBindGroupCalls, setViewportCalls };
}

function buildComputeSetup() {
  const cs = `
    @group(0) @binding(0) var<storage, read_write> buf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { buf[0] = buf[0] + 1u; }
  `;
  return concat(
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(10, 2, cs),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
    createPipelineLayoutPacket(21, [20]),
    createComputePipeline2Packet(22, 10, 21),
    createBindGroup2Packet(23, 20, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }])
  );
}

// =============================================================================
// 1. Adaptive Warm vs Cold Submit Chunking & _scratchSubmitList Reuse
// =============================================================================

test('Adaptive submit chunking: warm frame batches 200 dispatches in 1 submit; cold compile splits at 64 & reuses _scratchSubmitList', () => {
  // Warm steady-state frame (no active compiles): 200 dispatches < 512 warm limit -> 1 submit.
  const gpuWarm = createMockGpu();
  const procWarm = new WgpuCommandProcessor(gpuWarm.device, gpuWarm.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(procWarm);

  const build200Dispatches = () => {
    const parts = [
      buildComputeSetup(),
      packet(OPCODES.BEGIN_FRAME),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    ];
    for (let i = 1; i <= 200; i += 1) {
      parts.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [i, 1, 1]));
    }
    parts.push(packet(OPCODES.PRESENT));
    return concat(...parts);
  };

  procWarm.executeCommandBuffer(build200Dispatches());
  assert.equal(gpuWarm.dispatches.length, 200, 'all 200 warm dispatches execute losslessly');
  assert.equal(gpuWarm.submitSnapshots.length, 1, 'warm steady-state frame avoids mid-frame splits for 200 dispatches');
  assert.equal(procWarm._passDispatch.getGuardStats().midFrameSubmitChunks, 0);
  assert.equal(gpuWarm.submitArgs[0], procWarm._passDispatch._scratchSubmitList, 'reuses _scratchSubmitList');
  assert.equal(procWarm._passDispatch._scratchSubmitList[0], null, 'clears _scratchSubmitList[0] after submit');
  procWarm.destroy();

  // Cold frame (active async pipeline compile in flight): splits at 64 -> 3 mid-frame + 1 final submit.
  const gpuCold = createMockGpu();
  const procCold = new WgpuCommandProcessor(gpuCold.device, gpuCold.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(procCold);
  procCold.asyncPipelineCache = { _inFlight: 1, _queue: [] };

  procCold.executeCommandBuffer(build200Dispatches());
  assert.equal(gpuCold.dispatches.length, 200, 'all 200 cold dispatches execute losslessly');
  assert.equal(gpuCold.submitSnapshots.length, 4, 'cold compile splits 200 dispatches into 3 chunks of 64 + 1 final submit');
  assert.equal(procCold._passDispatch.getGuardStats().midFrameSubmitChunks, 3);
  assert.equal(procCold._passDispatch.getGuardStats().computePassChunkSplits, 3);
  for (let i = 0; i < gpuCold.submitArgs.length; i += 1) {
    assert.equal(gpuCold.submitArgs[i], procCold._passDispatch._scratchSubmitList, `submit #${i} reuses _scratchSubmitList`);
  }
  assert.equal(procCold._passDispatch._scratchSubmitList[0], null);
  procCold.destroy();
});

test('Adaptive submit chunking: honors explicit ?submitCap overrides and elapsed encode-time TDR bound', () => {
  const gpuCap = createMockGpu();
  const procCap = new WgpuCommandProcessor(gpuCap.device, gpuCap.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(procCap);
  submitCapMod.installIfEnabled(procCap, 10);

  const limits = perfHelpers.resolveAdaptiveSubmitChunkLimits(procCap);
  assert.equal(limits.isCold, false);
  assert.equal(limits.maxDispatches, 10);
  assert.equal(limits.maxDispatchesPerComputePass, 10);
  assert.equal(limits.maxPasses, 5);
  assert.equal(limits.maxDraws, 80);

  // Elapsed encode-time TDR bound forces a mid-frame flush even on a warm frame with only 2 passes.
  let fakeNow = 1000;
  procCap._getNowMs = () => fakeNow;
  procCap._submitChunkMaxPasses = undefined;
  procCap._submitChunkMaxDispatches = undefined;
  procCap._submitChunkMaxDraws = undefined;
  procCap._maxDispatchesPerComputePass = undefined;
  const ps = {
    chunkPassCount: 2,
    chunkDispatchCount: 2,
    chunkDrawCount: 2,
    chunkStartMs: 1000,
  };
  const scratch = {};
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(procCap, ps, scratch, false), false);
  fakeNow = 1260; // > DEFAULT_SUBMIT_CHUNK_MAX_ENCODE_MS (250 ms)
  assert.equal(perfHelpers.shouldFlushSubmitChunkAtPassBoundary(procCap, ps, scratch, false), true);
  procCap.destroy();
});

// =============================================================================
// 2. RingDrainSlicer MessageChannel Zero-Delay Continuation & 256-Batch Cap
// =============================================================================

test('RingDrainSlicer: defaults to 12 ms slice & MessageChannel-only (no 4ms setTimeout storms) while honoring explicit timerYieldEvery', () => {
  assert.equal(slicerMod.DEFAULT_SLICE_MS, 12);
  assert.equal(slicerMod.DEFAULT_TIMER_YIELD_EVERY, 0);
  assert.equal(slicerMod.resolveSliceMs(undefined), 12);
  assert.equal(slicerMod.resolveTimerYieldEvery(undefined), 0);
  assert.equal(slicerMod.resolveTimerYieldEvery(true), 32);
  assert.equal(slicerMod.resolveTimerYieldEvery(4), 4);
  assert.equal(passDispatchMod.MAX_ZERO_ALLOC_RING_DRAIN_BATCHES, 256);

  let bytes = 2000;
  const ring = {
    availableBytes: () => bytes,
    consume: (n) => { const d = Math.min(bytes, n); bytes -= d; return d; },
  };
  const channelQueue = [];
  const timerCalls = [];
  const slicer = new slicerMod.RingDrainSlicer({ ring, _destroyed: false }, 12, {
    schedule: (fn) => channelQueue.push(fn),
    setTimeout: (fn, ms) => { timerCalls.push({ fn, ms }); return timerCalls.length; },
    clearTimeout: () => {},
  });

  let slices = 0;
  const continueDrain = () => {
    slices += 1;
    const bytesDrained = ring.consume(100);
    slicer.afterDrain({ bytesDrained }, continueDrain);
  };
  continueDrain();
  while (channelQueue.length > 0) {
    channelQueue.shift()();
  }
  assert.equal(slices, 20);
  assert.equal(timerCalls.length, 0, 'default MessageChannel mode must schedule 0 setTimeout(0) calls');
  assert.equal(slicer.stats.timerYields, 0);
  assert.equal(slicer.stats.yields, 19);

  // Explicit timerYieldEvery: 3 override still works as expected.
  bytes = 700;
  const timerQueue = [];
  const slicerExplicit = new slicerMod.RingDrainSlicer({ ring, _destroyed: false }, 12, {
    timerYieldEvery: 3,
    schedule: (fn) => channelQueue.push(fn),
    setTimeout: (fn, ms) => { timerQueue.push({ fn, ms }); return timerQueue.length; },
    clearTimeout: () => {},
  });
  let explicitSlices = 0;
  const continueExplicit = () => {
    explicitSlices += 1;
    const bytesDrained = ring.consume(100);
    slicerExplicit.afterDrain({ bytesDrained }, continueExplicit);
  };
  continueExplicit();
  for (let guard = 0; guard < 20 && (channelQueue.length > 0 || timerQueue.length > 0); guard += 1) {
    if (channelQueue.length > 0) channelQueue.shift()();
    else timerQueue.shift().fn();
  }
  assert.equal(explicitSlices, 7);
  assert.equal(slicerExplicit.stats.timerYields, 2, 'explicit timerYieldEvery=3 fires 2 timer yields across 7 slices');
});

test('wgpu_pass_stream_ops: MAX_ZERO_ALLOC_RING_DRAIN_BATCHES=256 drains 100 batches in a single drainRing call', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  let remaining = 100;
  proc.attachRing({
    drainInto(_cb) {
      if (remaining <= 0) return { bytes: 0, remainingBytes: 0 };
      remaining -= 1;
      return { bytes: 16, remainingBytes: remaining * 16 };
    },
  }, { preferDrainInto: true });

  const res = proc.drainRing();
  assert.equal(remaining, 0, 'all 100 batches (> old cap 64) drained in one drainRing() call');
  assert.equal(res.bytesDrained, 1600);
  proc.destroy();
});

// =============================================================================
// 3. BGL Compatibility Memo Hits, Invalidation & Bounded Eviction
// =============================================================================

test('areBglEntriesCompatible: memoizes results, invalidates on recreate/destroy/device-lost, and stays bounded', () => {
  const bglA = {
    layout: { handle: 1 },
    entries: [{ binding: 0, visibility: STAGE.COMPUTE, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 } }],
  };
  const bglB = {
    layout: { handle: 2 },
    entries: [{ binding: 0, visibility: STAGE.COMPUTE, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 } }],
  };
  const bglC = {
    layout: { handle: 3 },
    entries: [{ binding: 0, visibility: STAGE.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0 } }],
  };
  const rsExt = {
    bindGroupLayouts: new Map([
      [10, bglA],
      [20, bglB],
      [30, bglC],
    ]),
  };

  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), true);
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 30), false);
  const memo = perfHelpers.getBglCompatMemo(rsExt);
  assert.ok(memo);
  assert.equal(memo.misses, 2);
  assert.equal(memo.hits, 0);

  // Repeated checks hit memo without re-walking entries.
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), true);
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 30), false);
  assert.equal(memo.hits, 2);
  assert.equal(memo.misses, 2);

  // Overwriting BGL 20 with incompatible entries invalidates stale cache automatically AND explicitly.
  rsExt.bindGroupLayouts.set(20, bglC);
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), false);
  assert.equal(memo.misses, 3);
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), false);
  assert.equal(memo.hits, 3);

  // Explicit invalidation for BGL ID 20 removes only entries referencing 20.
  assert.equal(perfHelpers.invalidateBglCompatMemoForId(rsExt, 9999), false);
  assert.equal(perfHelpers.invalidateBglCompatMemoForId(rsExt, 20), true);
  assert.equal(memo.size, 1, 'pair (10, 30) stays cached while (10, 20) is invalidated');

  // Clear wipes all memo entries (device-lost path).
  perfHelpers.clearBglCompatMemo(rsExt);
  assert.equal(memo.size, 0);

  // Bounded eviction check on small BglCompatMemo.
  const smallMemo = new perfHelpers.BglCompatMemo(4);
  const rec = { entries: [] };
  for (let i = 1; i <= 10; i += 1) {
    smallMemo.set(i, i + 100, rec, rec, true);
  }
  assert.equal(smallMemo.size, 4, 'bounded memo never exceeds maxEntries');
  assert.equal(smallMemo.evictions, 6);
});

test('BGL compat memo integrates with CREATE_BIND_GROUP_LAYOUT overwrite, DESTROY_RESOURCE, and onDeviceLost', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const rsExt = installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    concat(
      createBindGroupLayoutPacket(10, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
      createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }])
    )
  );
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), true);
  const memo = perfHelpers.getBglCompatMemo(rsExt);
  assert.equal(memo.size, 1);

  // Recreating BGL 20 with uniform buffer invalidates (10, 20) immediately.
  proc.executeCommandBuffer(
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 0 }])
  );
  assert.equal(memo.size, 0, 'CREATE_BIND_GROUP_LAYOUT invalidated BGL 20 memo entries');
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), false);
  assert.equal(memo.size, 1);

  // DESTROY_RESOURCE invalidates tracked BGL entry cleanly.
  proc.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [20]));
  assert.equal(memo.size, 0);

  // Recreate, cache, then verify onDeviceLost clears memo.
  proc.executeCommandBuffer(
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }])
  );
  assert.equal(aliasHelpers.areBglEntriesCompatible(rsExt, 10, 20), true);
  assert.equal(memo.size, 1);
  proc._passDispatch.onDeviceLost(proc);
  assert.equal(memo.size, 0);
  proc.destroy();
});

// =============================================================================
// 4. Draw-State Watermark & Compute Dispatch Watermark
// =============================================================================

test('Draw-state watermark: consecutive identical draws skip redundant validation/usage/hints, invalidate on state change, and keep IB bounds checks', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);

  const vs = `@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fs = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }`;

  const pd = proc._passDispatch;
  let recordUsageCalls = 0;
  let sampleHintsCalls = 0;
  let explicitCompatCalls = 0;
  const origRecordUsage = pd._recordDrawPassResourceUsages.bind(pd);
  const origHints = pd._noteSampleTypeHintsForActivePass.bind(pd);
  const origExplicit = pd._ensureExplicitLayoutGroupsCompatible.bind(pd);
  pd._recordDrawPassResourceUsages = (...args) => { recordUsageCalls += 1; return origRecordUsage(...args); };
  pd._noteSampleTypeHintsForActivePass = (...args) => { sampleHintsCalls += 1; return origHints(...args); };
  pd._ensureExplicitLayoutGroupsCompatible = (...args) => { explicitCompatCalls += 1; return origExplicit(...args); };

  // Build 1 render pipeline + index buffer of 12 bytes (6 uint16 indices) and 6 identical draws.
  const setIbPacket = (() => {
    const b = new ArrayBuffer(16);
    const dv = new DataView(b);
    dv.setUint32(0, 5, true); // bufferId 5
    dv.setUint32(4, 0, true); // uint16
    dv.setBigUint64(8, 0n, true);
    return packet(OPCODES.SET_INDEX_BUFFER, new Uint8Array(b));
  })();

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(5, BUF_USAGE.INDEX, 12),
      createShaderPacket(1, 0, vs),
      createShaderPacket(2, 1, fs),
      createRenderPipelinePacket(100, 1, 2),
      createRenderPipelinePacket(101, 1, 2),
      packet(OPCODES.BEGIN_FRAME),
      u32Packet(OPCODES.SET_PIPELINE, [100]),
      setIbPacket,
      // 4 consecutive identical valid indexed draws (indices 0..6 fit in 12B)
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      // 5th draw has out-of-bounds indexCount=10 (20B > 12B) -> MUST still be caught even on watermark hit!
      u32Packet(OPCODES.DRAW_INDEXED, [10, 1, 0, 0, 0]),
      // Switch pipeline -> invalidates watermark -> runs validation once for pipeline 101 across 3 draws
      u32Packet(OPCODES.SET_PIPELINE, [101]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
      packet(OPCODES.PRESENT)
    )
  );

  assert.equal(gpu.drawIndexedCalls.length, 7, '4 valid draws on pipe 100 + 3 valid draws on pipe 101; OOB draw skipped');
  assert.equal(pd.getGuardStats().indexBufferValidationSkips, 1, 'OOB indexed draw still caught on watermark hit');
  assert.equal(recordUsageCalls, 2, '_recordDrawPassResourceUsages ran once per distinct pipeline state (2 vs 7)');
  assert.equal(sampleHintsCalls, 2, '_noteSampleTypeHintsForActivePass ran once per distinct pipeline state (2 vs 7)');
  assert.equal(explicitCompatCalls, 2, '_ensureExplicitLayoutGroupsCompatible ran once per distinct pipeline state (2 vs 7)');

  // Storage-texture write hazard safety: watermark must return false whenever renderPassWriteTex is non-empty,
  // and vertex-buffer generation bump invalidates watermark cleanly.
  const fakePass = { passId: 1 };
  const fakePipe = { handle: 1, destroyed: false };
  const ps = proc._presentState;
  ps.activePassId = 5;
  ps.bindGroupStateGen = 3;
  ps.vbStateGen = 2;
  ps.specializedActiveKey = null;
  ps.deferredRenderBindGroupsMask = 0;
  ps.overLimitGroupsMask = 0;
  ps.renderPassWriteTex.clear();
  proc._activePassState.pipeline = fakePipe;
  perfHelpers.stampRenderDrawWatermark(proc, ps, fakePass, 100, fakePipe);
  assert.equal(perfHelpers.isRenderDrawWatermarkValid(proc, ps, fakePass, 100, fakePipe), true);

  // Vertex buffer state change invalidates watermark.
  ps.vbStateGen += 1;
  assert.equal(perfHelpers.isRenderDrawWatermarkValid(proc, ps, fakePass, 100, fakePipe), false);
  perfHelpers.stampRenderDrawWatermark(proc, ps, fakePass, 100, fakePipe);
  assert.equal(perfHelpers.isRenderDrawWatermarkValid(proc, ps, fakePass, 100, fakePipe), true);

  // Storage texture write in pass disables watermark so cross-draw WAW pass splits still run.
  ps.renderPassWriteTex.add(42);
  assert.equal(perfHelpers.isRenderDrawWatermarkValid(proc, ps, fakePass, 100, fakePipe), false);
  ps.renderPassWriteTex.clear();
  proc.destroy();
});

test('Compute dispatch watermark skips redundant _noteSampleTypeHintsForActivePass across consecutive dispatches', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);

  const pd = proc._passDispatch;
  let hintsCalls = 0;
  const origHints = pd._noteSampleTypeHintsForActivePass.bind(pd);
  pd._noteSampleTypeHintsForActivePass = (...args) => { hintsCalls += 1; return origHints(...args); };

  const parts = [
    buildComputeSetup(),
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
  ];
  for (let i = 1; i <= 10; i += 1) {
    parts.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [i, 1, 1]));
  }
  parts.push(packet(OPCODES.PRESENT));

  proc.executeCommandBuffer(concat(...parts));
  assert.equal(gpu.dispatches.length, 10);
  assert.equal(hintsCalls, 1, 'sample-type hints noted once across 10 identical compute dispatches');
  proc.destroy();
});

// =============================================================================
// 5. Scratch Compat Result, Device maxVertexBuffers Cache, Pass Target Size Cache
// =============================================================================

test('_resolvePassCompatibleRenderPipeline reuses outResult scratch without aliasing direct callers', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const pd = proc._passDispatch;
  const pipeA = { handle: 1 };
  const pipeB = { handle: 2 };

  // Direct callers (no outResult) receive distinct fresh objects.
  const r1 = pd._resolvePassCompatibleRenderPipeline(proc, 1, pipeA, null);
  const r2 = pd._resolvePassCompatibleRenderPipeline(proc, 2, pipeB, null);
  assert.notEqual(r1, r2);
  assert.equal(r1.pipeline, pipeA);
  assert.equal(r2.pipeline, pipeB);

  // Hot-path callers passing scratch reuse the exact same object.
  const s1 = pd._resolvePassCompatibleRenderPipeline(proc, 1, pipeA, null, pd._scratchPassCompatResult);
  assert.equal(s1, pd._scratchPassCompatResult);
  assert.equal(s1.status, 'ok');
  assert.equal(s1.pipeline, pipeA);
  const s2 = pd._resolvePassCompatibleRenderPipeline(proc, 2, pipeB, null, pd._scratchPassCompatResult);
  assert.equal(s2, pd._scratchPassCompatResult);
  assert.equal(s2.pipeline, pipeB);
  proc.destroy();
});

test('maxVertexBuffers cached per device & invalidated on invalidateDeviceGuards', () => {
  let limitsGetterCalls = 0;
  const fakeDevice = {
    get limits() {
      limitsGetterCalls += 1;
      return { maxVertexBuffers: 12 };
    },
  };
  assert.equal(perfHelpers.resolveCachedMaxVertexBuffers(fakeDevice), 12);
  assert.equal(perfHelpers.resolveCachedMaxVertexBuffers(fakeDevice), 12);
  assert.equal(perfHelpers.resolveCachedMaxVertexBuffers(fakeDevice), 12);
  assert.equal(limitsGetterCalls, 1, 'device.limits getter invoked once and cached');

  perfHelpers.invalidateCachedMaxVertexBuffers(fakeDevice);
  assert.equal(perfHelpers.resolveCachedMaxVertexBuffers(fakeDevice), 12);
  assert.equal(limitsGetterCalls, 2, 'cache refreshed after invalidation');
});

test('Active render-pass target size cached on ps at beginRenderPass and cleared on endPresentActivePass', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const pd = proc._passDispatch;
  const ps = proc._presentState;

  ps.encoder = gpu.device.createCommandEncoder();
  ps.swapchainTexture = { width: 1920, height: 1080, format: 'bgra8unorm' };
  ps.swapchainView = { handle: 55 };

  const pass = pd.ensurePresentRenderPass(proc);
  assert.ok(pass);
  assert.equal(ps.cachedPassTargetPass, pass);
  assert.equal(ps.cachedPassTargetW, 1920);
  assert.equal(ps.cachedPassTargetH, 1080);

  const out = { width: 0, height: 0 };
  const resolved = pd._resolveActivePassTargetSize(proc, pass, out);
  assert.equal(resolved, out);
  assert.equal(out.width, 1920);
  assert.equal(out.height, 1080);

  pd.endPresentActivePass(proc);
  assert.equal(ps.cachedPassTargetPass, null);
  assert.equal(ps.cachedPassTargetW, 0);
  assert.equal(ps.cachedPassTargetH, 0);
  proc.destroy();
});

test('_flushDeferredRenderBindGroups relies on passSetBindGroup equality instead of redundant _invalidateActivePassBindGroup', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const rsExt = installRenderStatePackets(proc);
  const pd = proc._passDispatch;
  const ps = proc._presentState;

  const bg = { handle: 77, destroyed: false };
  const pass = gpu.device.createCommandEncoder().beginRenderPass({ colorAttachments: [] });
  proc._passSetBindGroup(pass, 0, bg, null);
  assert.equal(gpu.setBindGroupCalls.length, 1);

  // Mark slot 0 deferred from V2 with the exact same bind group, even when rsExt elision is disabled.
  rsExt.elideRedundantState = false;
  ps.activeGroupBindGroups[0] = bg;
  ps.activeGroupIds[0] = 77;
  ps.activeGroupDynamicOffsets[0] = null;
  ps.deferredRenderBindGroupsMask = 1;
  ps.deferredRenderBindGroupFromV2Mask = 1;
  ps.deferredRenderBindGroupIsRemappedMask = 0;

  pd._flushDeferredRenderBindGroups(proc, pass, rsExt);
  assert.equal(
    gpu.setBindGroupCalls.length,
    1,
    'passSetBindGroup exact equality check elides redundant pass.setBindGroup without forced invalidation'
  );
  proc.destroy();
});
