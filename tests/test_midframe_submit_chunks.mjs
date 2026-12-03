'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const workerMod = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = workerMod;

const STAGE = Object.freeze({ COMPUTE: 4 });
const BUF_USAGE = Object.freeze({
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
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

function createStrictMockGpu() {
  let nextHandle = 1;
  const submits = [];
  const encoders = [];
  const validationErrors = [];
  const dispatches = [];

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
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
      return { handle: nextHandle++, layout: desc.layout, entries: (desc.entries || []).slice() };
    },
    createComputePipeline(desc) {
      return {
        handle: nextHandle++,
        desc,
        getBindGroupLayout(g) { return desc.layout.bindGroupLayouts[g]; },
      };
    },
    createCommandEncoder() {
      const enc = {
        id: encoders.length + 1,
        finished: false,
        passes: [],
        beginRenderPass() {
          if (enc.finished) validationErrors.push(`beginRenderPass on finished encoder #${enc.id}`);
          const p = { kind: 'render', ended: false };
          enc.passes.push(p);
          return {
            setPipeline() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            draw() {},
            end() { p.ended = true; },
          };
        },
        beginComputePass() {
          if (enc.finished) validationErrors.push(`beginComputePass on finished encoder #${enc.id}`);
          let pipe = null;
          const bgs = [null, null, null, null];
          const p = { kind: 'compute', ended: false, dispatches: 0 };
          enc.passes.push(p);
          return {
            setPipeline(cp) { pipe = cp; },
            setBindGroup(slot, bg) { bgs[slot] = bg; },
            dispatchWorkgroups(x, y, z) {
              if (!pipe) validationErrors.push(`dispatchWorkgroups without pipeline on encoder #${enc.id}`);
              if (!bgs[0]) validationErrors.push(`dispatchWorkgroups without group 0 on encoder #${enc.id}`);
              p.dispatches += 1;
              dispatches.push({ encId: enc.id, x, y, z });
            },
            end() { p.ended = true; },
          };
        },
        copyBufferToBuffer() {
          if (enc.finished) validationErrors.push(`copyBufferToBuffer on finished encoder #${enc.id}`);
        },
        finish() {
          if (enc.finished) validationErrors.push(`double finish() on encoder #${enc.id}`);
          for (const p of enc.passes) {
            if (!p.ended) validationErrors.push(`encoder #${enc.id} finished with open ${p.kind} pass`);
          }
          enc.finished = true;
          return { encoderId: enc.id, passes: enc.passes.length };
        },
      };
      encoders.push(enc);
      return enc;
    },
    queue: {
      submit(cbs) {
        submits.push(cbs.slice());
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

  return { device, ctx, submits, encoders, validationErrors, dispatches };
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

test('Monolithic heavy compute pass splits into bounded mid-frame queue.submit() chunks with pipeline & bind groups preserved', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);
  proc._maxDispatchesPerComputePass = 4;
  proc._submitChunkMaxDispatches = 4;
  proc._submitChunkMaxPasses = 64;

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

  assert.deepEqual(gpu.validationErrors, [], `unexpected GPU errors: ${gpu.validationErrors.join('; ')}`);
  assert.equal(gpu.dispatches.length, 10, 'all 10 dispatches must execute losslessly');
  assert.deepEqual(gpu.dispatches.map((d) => d.x), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.equal(gpu.submits.length, 3, '10 dispatches @ chunk=4 must produce 2 mid-frame submits + 1 final submit');
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 2);
  assert.equal(proc._passDispatch.getGuardStats().computePassChunkSplits, 2);
  proc.destroy();
});

test('Small/normal frames stay at a single queue.submit() with zero mid-frame chunk overhead', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    concat(
      buildComputeSetup(),
      packet(OPCODES.BEGIN_FRAME),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
      packet(OPCODES.PRESENT)
    )
  );

  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.dispatches.length, 2);
  assert.equal(gpu.submits.length, 1, 'normal frame must use exactly 1 queue.submit()');
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 0);
  proc.destroy();
});

test('Coalesced intermediate present also splits heavy compute frames into bounded chunks without double-finishing encoder', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);
  proc._maxDispatchesPerComputePass = 3;
  proc._submitChunkMaxDispatches = 3;

  const frame1 = [
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
  ];
  for (let i = 1; i <= 7; i += 1) {
    frame1.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [i, 1, 1]));
  }
  frame1.push(packet(OPCODES.PRESENT));

  const frame2 = [
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [99, 1, 1]),
    packet(OPCODES.PRESENT),
  ];

  proc.executeCommandBuffer(concat(buildComputeSetup(), ...frame1, ...frame2), { coalescePresents: true });

  assert.deepEqual(gpu.validationErrors, [], `unexpected GPU errors: ${gpu.validationErrors.join('; ')}`);
  assert.deepEqual(gpu.dispatches.map((d) => d.x), [1, 2, 3, 4, 5, 6, 7, 99]);
  assert.ok(gpu.submits.length >= 4, `expected >=4 submits (2 mid-frame + 1 coalesced final + 1 frame2 final), got ${gpu.submits.length}`);
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 2);
  proc.destroy();
});

test('Heavy pending upload/detile encoder flushes as its own submit before 3D passes start', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);

  proc.executeCommandBuffer(concat(buildComputeSetup(), packet(OPCODES.BEGIN_FRAME)));

  // Simulate in-frame pre-pass GPU detile work accumulated on _pendingEncoder before Present.
  const pendingEnc = proc._ensurePendingEncoder();
  assert.ok(pendingEnc);
  proc._hasPendingUploadCommands = true;
  proc._hasPendingGpuDetile = true;
  proc._pendingUploadOpCount = 5;

  proc.executeCommandBuffer(
    concat(
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [7, 1, 1]),
      packet(OPCODES.PRESENT)
    )
  );

  assert.deepEqual(gpu.validationErrors, [], `unexpected GPU errors: ${gpu.validationErrors.join('; ')}`);
  assert.equal(gpu.dispatches.length, 1);
  assert.equal(gpu.submits.length, 2, 'heavy detile pendingEncoder must submit separately before frame passes');
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 1);
  assert.equal(proc._pendingUploadOpCount, 0);
  proc.destroy();
});

test('Staging helper tracks _pendingUploadOpCount without mid-frame _flushPendingUploads and splits at Present', () => {
  const gpu = createStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);
  proc._pendingUploadSplitOps = 4;

  let midFrameFlushes = 0;
  const origFlush = proc._flushPendingUploads.bind(proc);
  proc._flushPendingUploads = (retire) => {
    midFrameFlushes += 1;
    return origFlush(retire);
  };

  proc.executeCommandBuffer(concat(buildComputeSetup(), packet(OPCODES.BEGIN_FRAME)));
  midFrameFlushes = 0;

  proc._ensurePendingEncoder();
  proc._hasPendingUploadCommands = true;
  for (let i = 0; i < 4; i += 1) {
    proc._stagingHelper._notePendingUploadOp(proc);
  }
  assert.equal(midFrameFlushes, 0, '_notePendingUploadOp must NOT flush/drain destroys mid-frame');
  assert.equal(proc._pendingUploadOpCount, 4);

  proc.executeCommandBuffer(
    concat(
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [5, 1, 1]),
      packet(OPCODES.PRESENT)
    )
  );
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(proc._pendingUploadOpCount, 0);
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 1);
  assert.equal(gpu.submits.length, 2, 'heavy upload count splits cleanly at Present before 3D passes');
  proc.destroy();
});
