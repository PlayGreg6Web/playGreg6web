// PR 6A (#2419): Wire-level non-blocking readbacks (GpuPacketHeader::flags bit 0),
// separate blocking vs total in-flight readback map counters for compile unblocking,
// immediate mid-frame chunk submit mapAsync start, and RingDrainSlicer yield blocking flushes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const gateMod = require('../web/workers/compile_concurrency_gate.js');
const { AsyncPipelineCache, PIPELINE_STATUS, PIPELINE_PRIORITY_LANE } = require('../web/workers/async_pipeline_cache.js');
const rbTraceMod = require('../web/workers/readback_stall_trace.js');
const submitBatchMod = require('../web/workers/gpu_submit_batch.js');
const slabBatcherMod = require('../web/workers/readback_slab_batcher.js');

const GPU_PACKET_FLAG_NON_BLOCKING_READBACK = 1;
const DONE_SEQ_MAGIC = 0x51534252;
const STAGE_COMPUTE = 4;
const BUF_USAGE = Object.freeze({ COPY_SRC: 0x04, COPY_DST: 0x08, STORAGE: 0x80 });
const tick = () => new Promise((r) => setTimeout(r, 0));

function encodePacket(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes =
    payload instanceof Uint8Array
      ? payload
      : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
  const out = new Uint8Array(8 + bytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, flags & 0xffff, true);
  dv.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function concatBytes(...parts) {
  const list = parts.flat();
  let total = 0;
  for (const p of list) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of list) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function makeReadbackBufferPkt({ seq, bufferId, srcOffset = 0, size, dstAddr, doneAddr, flags = 0 }) {
  const buf = new ArrayBuffer(40);
  const dv = new DataView(buf);
  dv.setUint32(0, seq, true);
  dv.setUint32(4, bufferId, true);
  dv.setBigUint64(8, BigInt(srcOffset), true);
  dv.setBigUint64(16, BigInt(size), true);
  dv.setBigUint64(24, BigInt(dstAddr), true);
  dv.setBigUint64(32, BigInt(doneAddr), true);
  return encodePacket(OPCODES.READBACK_BUFFER, new Uint8Array(buf), flags);
}

function makeReadbackTexturePkt(f, flags = 0) {
  const buf = new ArrayBuffer(72);
  const dv = new DataView(buf);
  const u32 = [
    f.seq, f.textureId, f.mipLevel || 0, f.originX || 0, f.originY || 0, f.originZ || 0,
    f.width, f.height, f.depth || 1, f.bytesPerRow, f.rowsPerImage, 0,
  ];
  u32.forEach((v, i) => dv.setUint32(4 * i, v, true));
  dv.setBigUint64(48, BigInt(f.dstAddr), true);
  dv.setBigUint64(56, BigInt(f.doneAddr), true);
  dv.setBigUint64(64, BigInt(f.size), true);
  return encodePacket(OPCODES.READBACK_TEXTURE, new Uint8Array(buf), flags);
}

function makeDrawPkt(vc = 3, ic = 1) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, vc, true);
  dv.setUint32(4, ic, true);
  return encodePacket(OPCODES.DRAW, p);
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return encodePacket(opcode, new Uint8Array(buf));
}

function createBufferPacket(id, usage, size) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage >>> 0, true);
  dv.setBigUint64(8, BigInt(size), true);
  return encodePacket(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function createShaderPacket(id, stage, wgsl) {
  const code = new TextEncoder().encode(wgsl);
  const buf = new ArrayBuffer(16 + code.byteLength);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, code.byteLength, true);
  new Uint8Array(buf, 16).set(code);
  return encodePacket(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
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
  return encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) dv.setUint32(24 + i * 4, bglIds[i], true);
  return encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return encodePacket(OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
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
  return encodePacket(OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function initDoneBlock(memory, doneAddr, slots = 64) {
  const head = new Uint32Array(memory, doneAddr, 4);
  head[0] = 0;
  head[1] = DONE_SEQ_MAGIC;
  head[2] = slots;
  head[3] = 0;
  return { head, slotsView: new Uint32Array(memory, doneAddr + 16, slots) };
}

function createFullMockGpu() {
  let nextHandle = 1;
  const events = [];
  const pendingMaps = [];
  const submits = [];
  let swapchainAcquires = 0;

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createBuffer(desc) {
      const b = {
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        contents: new Uint8Array(desc.size),
        destroyed: false,
        mapAsync(mode, offset = 0, size = b.size - offset) {
          events.push({ op: 'mapAsync', handle: b.handle, offset, size });
          return new Promise((resolve, reject) => {
            pendingMaps.push({ buffer: b, resolve, reject });
          });
        },
        getMappedRange(offset = 0, size = b.size - offset) {
          return b.contents.slice(offset, offset + size).buffer;
        },
        unmap() {},
        destroy() { b.destroyed = true; },
      };
      return b;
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
      return { handle: nextHandle++, code: desc.code, getCompilationInfo: () => Promise.resolve({ messages: [] }) };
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
      const encId = nextHandle++;
      return {
        id: encId,
        beginRenderPass() {
          return {
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            draw(vc) { events.push({ op: 'draw', encId, vc }); },
            drawIndexed() {},
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { events.push({ op: 'dispatch', encId, x, y, z }); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          events.push({ op: 'copyBufferToBuffer', encId, srcOffset, dstOffset, size });
          dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
        },
        copyTextureToBuffer(src, dst, size) {
          const dstOffset = dst.offset || 0;
          events.push({ op: 'copyTextureToBuffer', encId, dstOffset, width: size.width, height: size.height });
          const t = src.texture;
          for (let y = 0; y < size.height; y += 1) {
            const from = (src.origin.y + y) * t.rowBytes + src.origin.x * t.texelBytes;
            dst.buffer.contents.set(
              t.contents.subarray(from, from + size.width * t.texelBytes),
              dstOffset + y * dst.bytesPerRow
            );
          }
        },
        finish() {
          events.push({ op: 'finish', encId });
          return { encId };
        },
      };
    },
    queue: {
      submit(cbs) {
        submits.push(cbs.slice());
        events.push({ op: 'submit', count: cbs.length, encIds: cbs.map((c) => c.encId) });
      },
      writeBuffer() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      swapchainAcquires += 1;
      events.push({ op: 'getCurrentTexture' });
      return { width: 1280, height: 720, format: 'bgra8unorm', createView() { return { view: true }; } };
    },
  };

  return {
    device,
    ctx,
    events,
    submits,
    pendingMaps,
    getSwapchainAcquires: () => swapchainAcquires,
    resolveNextMap() {
      const m = pendingMaps.shift();
      if (m) m.resolve();
      return Boolean(m);
    },
    resolveAllMaps() {
      pendingMaps.splice(0).forEach((m) => m.resolve());
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Wire-level non-blocking flag decoding & routing
// ---------------------------------------------------------------------------

test('wire flag bit 0 routes non-blocking buffer & texture readbacks onto the next Present without early flush', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const mem = new SharedArrayBuffer(16384);
  proc.attachGuestMemory(mem);
  const { head, slotsView } = initDoneBlock(mem, 64, 64);

  const srcBuf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.set([0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44], 0);
  proc.buffers.set(5, srcBuf);

  const tex = { format: 'rgba8unorm', rowBytes: 64, texelBytes: 4, contents: new Uint8Array(64 * 2).fill(0x6d) };
  proc.textures.set(8, tex);

  // Batch 1 (no Present): non-blocking buffer + non-blocking texture readbacks MUST NOT trigger early flush.
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 1, bufferId: 5, srcOffset: 0, size: 8, dstAddr: 512, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    makeReadbackTexturePkt({ seq: 2, textureId: 8, width: 16, height: 2, bytesPerRow: 256, rowsPerImage: 2, dstAddr: 1024, doneAddr: 64, size: 256 + 64 }, GPU_PACKET_FLAG_NON_BLOCKING_READBACK),
  ));

  assert.equal(gpu.submits.length, 0, 'non-blocking readbacks must NOT trigger premature queue.submit');
  assert.equal(proc._readbackFlushWanted, false);
  assert.equal(proc._hasPendingBlockingReadback, false);
  assert.equal(proc._earlyReadbackFlushes || 0, 0);
  assert.equal(proc._passCommands.length, 2, 'both non-blocking readbacks stay queued in _passCommands');
  assert.equal(proc._passCommands[0].nonBlocking, true);
  assert.equal(proc._passCommands[1].nonBlocking, true);

  // Batch 2 (Present): submits both non-blocking readbacks in ONE shared slab + Present.
  const res = proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT));
  assert.equal(res.presents, 1);
  assert.equal(gpu.submits.length, 1, 'non-blocking readbacks ride in the single Present submit');
  assert.equal(gpu.pendingMaps.length, 1, 'both non-blocking readbacks share ONE slab mapAsync');
  assert.equal(proc._inFlightReadbackMaps, 1);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0, 'non-blocking slab must NOT increment _inFlightBlockingReadbackMaps');
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);

  gpu.resolveAllMaps();
  await tick();

  assert.equal(proc._inFlightReadbackMaps, 0);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 0);
  assert.deepEqual([...new Uint8Array(mem, 512, 8)], [0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44]);
  assert.equal(new Uint8Array(mem, 1024 + 256, 64).every((v) => v === 0x6d), true);
  assert.equal(Atomics.load(head, 0), 2);
  assert.equal(slotsView[1], 1);
  assert.equal(slotsView[2], 2);

  // Batch 3: Blocking readback (flags=0) and unrelated flag bit (flags=2) still trigger immediate flush!
  proc.executeCommandBuffer(
    makeReadbackBufferPkt({ seq: 3, bufferId: 5, srcOffset: 4, size: 4, dstAddr: 600, doneAddr: 64, flags: 0x0002 })
  );
  assert.equal(gpu.submits.length, 2);
  assert.equal(proc._earlyReadbackFlushes, 1);
  assert.equal(proc._inFlightReadbackMaps, 1);
  assert.equal(proc._inFlightBlockingReadbackMaps, 1);
  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 600, 4)], [0x11, 0x22, 0x33, 0x44]);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  proc.destroy();
});

test('non-blocking readback allows intermediate Present coalescing (zero swapchain acquire) and still delivers losslessly', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const { head, slotsView } = initDoneBlock(mem, 64, 64);

  const srcBuf = gpu.device.createBuffer({ size: 32, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.set([0xde, 0xad, 0xbe, 0xef], 0);
  proc.buffers.set(3, srcBuf);

  // 2 frames with coalescePresents:true; frame 1 has a NON-BLOCKING readback before Present 1.
  const stream = concatBytes(
    makeReadbackBufferPkt({ seq: 10, bufferId: 3, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    encodePacket(OPCODES.PRESENT),
    encodePacket(OPCODES.PRESENT),
  );
  const res = proc.executeCommandBuffer(stream, { coalescePresents: true });
  assert.equal(res.presents, 1, 'intermediate Present with non-blocking readback coalesces');
  assert.equal(proc._coalescedPresents, 1);
  assert.equal(gpu.getSwapchainAcquires(), 1, 'only the final kept Present acquires the swapchain');
  assert.equal(proc._inFlightReadbackMaps, 1);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);

  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0xde, 0xad, 0xbe, 0xef]);
  assert.equal(Atomics.load(head, 0), 1);
  assert.equal(slotsView[10], 10);

  // Contrast: a BLOCKING readback before Present 1 MUST still prevent Present coalescing!
  const beforeCoalesced = proc._coalescedPresents;
  const beforeAcquires = gpu.getSwapchainAcquires();
  const blockingStream = concatBytes(
    makeReadbackBufferPkt({ seq: 11, bufferId: 3, srcOffset: 0, size: 4, dstAddr: 320, doneAddr: 64, flags: 0 }),
    encodePacket(OPCODES.PRESENT),
    encodePacket(OPCODES.PRESENT),
  );
  const res2 = proc.executeCommandBuffer(blockingStream, { coalescePresents: true });
  assert.equal(res2.presents, 2, 'blocking readback prevents coalescing Present 1');
  assert.equal(proc._coalescedPresents, beforeCoalesced);
  assert.equal(gpu.getSwapchainAcquires(), beforeAcquires + 2);
  gpu.resolveAllMaps();
  await tick();
  assert.equal(Atomics.load(head, 0), 2);
  assert.equal(slotsView[11], 11);
  proc.destroy();
});

test('_flushReadbacksNow flushes up to the last blocking readback and leaves trailing non-blocking readbacks for Present', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const srcBuf = gpu.device.createBuffer({ size: 32, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.set([1, 2, 3, 4, 5, 6, 7, 8], 0);
  proc.buffers.set(7, srcBuf);

  // Batch has: blocking RB (seq 1) -> draw -> non-blocking RB (seq 2).
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 1, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 128, doneAddr: 64, flags: 0 }),
    makeDrawPkt(3, 1),
    makeReadbackBufferPkt({ seq: 2, bufferId: 7, srcOffset: 4, size: 4, dstAddr: 144, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
  ));

  assert.equal(gpu.submits.length, 1);
  assert.equal(proc._passCommands.length, 2, 'draw + trailing non-blocking readback stay queued for Present');
  assert.equal(proc._passCommands[0].type, 'draw');
  assert.equal(proc._passCommands[1].type, 'readback');
  assert.equal(proc._passCommands[1].nonBlocking, true);
  assert.equal(proc._inFlightBlockingReadbackMaps, 1);

  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 128, 4)], [1, 2, 3, 4]);
  assert.deepEqual([...new Uint8Array(mem, 144, 4)], [0, 0, 0, 0]);

  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT));
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightReadbackMaps, 1);
  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 144, 4)], [5, 6, 7, 8]);
  assert.equal(Atomics.load(new Uint32Array(mem, 64, 1), 0), 2);
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 2. Separate blocking vs total in-flight counters & compile unblocking
// ---------------------------------------------------------------------------

test('non-blocking readbacks never stall AsyncPipelineCache or ranged shader compiles; blocking maps wake waiters immediately on settle', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const srcBuf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.fill(0x55);
  proc.buffers.set(1, srcBuf);

  const pipeCalls = [];
  const pipeDev = {
    createRenderPipelineAsync(desc) {
      return new Promise((resolve) => pipeCalls.push({ desc, resolve }));
    },
    createComputePipelineAsync(desc) {
      return new Promise((resolve) => pipeCalls.push({ desc, resolve }));
    },
  };
  const cache = new AsyncPipelineCache({
    device: pipeDev,
    maxConcurrentCompiles: 3,
    shouldDeferStart: gateMod.createReadbackDeferPredicate(proc),
    deferStartRetryMs: 16,
    maxDeferStartMs: 250,
  });
  proc.asyncPipelineCache = cache;

  // 1) Launch a non-blocking readback slab and keep its mapAsync in flight.
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 1, bufferId: 1, size: 8, dstAddr: 256, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    makeReadbackBufferPkt({ seq: 2, bufferId: 1, size: 8, dstAddr: 272, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    encodePacket(OPCODES.PRESENT),
  ));
  assert.equal(proc._inFlightReadbackMaps, 1);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
  assert.equal(slabBatcherMod.hasBlockingReadbacks(proc), false);

  // Speculative/background pipeline compile MUST launch immediately (not deferred!).
  const pSpecPipe = cache.compileRenderPipeline('spec_nb', { label: 'spec_nb' }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  assert.equal(pipeCalls.length, 1, 'non-blocking readback must NOT defer speculative pipeline compile');
  pipeCalls.shift().resolve({ label: 'spec_nb' });
  assert.equal((await pSpecPipe).status, PIPELINE_STATUS.READY);

  // Speculative & mega ranged shader compiles MUST launch immediately too!
  const ranShaders = [];
  const pSpecShader = proc._enqueueRangedShaderCompile(
    () => { ranShaders.push('spec_nb'); return { compilationPromise: null, finalize: () => 'spec_nb' }; },
    { stage: 1, byteLength: 4096, shaderId: 'spec_nb' }
  );
  assert.equal(await pSpecShader, 'spec_nb');
  assert.deepEqual(ranShaders, ['spec_nb']);
  assert.equal(proc._rangedShaderWaitingForReadbacks, false);

  // 2) Now launch a BLOCKING readback while the non-blocking slab is STILL in flight!
  proc.executeCommandBuffer(
    makeReadbackBufferPkt({ seq: 3, bufferId: 1, size: 8, dstAddr: 288, doneAddr: 64, flags: 0 })
  );
  assert.equal(proc._inFlightReadbackMaps, 2, '1 non-blocking + 1 blocking map in flight');
  assert.equal(proc._inFlightBlockingReadbackMaps, 1);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
  assert.equal(slabBatcherMod.hasBlockingReadbacks(proc), true);

  // Speculative pipeline & shader MUST defer while the blocking map is in flight.
  const pBlockedPipe = cache.compileRenderPipeline('spec_blk', { label: 'spec_blk' }, { priority: PIPELINE_PRIORITY_LANE.BACKGROUND });
  assert.equal(pipeCalls.length, 0, 'blocking readback defers speculative pipeline compile');

  const pBlockedShader = proc._enqueueRangedShaderCompile(
    () => { ranShaders.push('spec_blk'); return { compilationPromise: null, finalize: () => 'spec_blk' }; },
    { stage: 1, byteLength: 4096, shaderId: 'spec_blk' }
  );
  assert.deepEqual(ranShaders, ['spec_nb']);
  assert.equal(proc._rangedShaderWaitingForReadbacks, true);

  // 3) Resolve ONLY the blocking map (pendingMaps[1]) while the non-blocking map (pendingMaps[0]) stays pending!
  assert.equal(gpu.pendingMaps.length, 2);
  gpu.pendingMaps.splice(1, 1)[0].resolve();
  await tick();

  assert.equal(proc._inFlightReadbackMaps, 1, 'non-blocking map is still in flight');
  assert.equal(proc._inFlightBlockingReadbackMaps, 0, 'blocking count hit 0');
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
  assert.equal(pipeCalls.length, 1, 'speculative pipeline wakes immediately once blocking map settles');
  pipeCalls.shift().resolve({ label: 'spec_blk' });
  assert.equal((await pBlockedPipe).status, PIPELINE_STATUS.READY);
  assert.equal(await pBlockedShader, 'spec_blk');

  // Resolve remaining non-blocking map cleanly.
  gpu.resolveAllMaps();
  await tick();
  assert.equal(proc._inFlightReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 0);
  proc.destroy();
});

test('mixed slab counts only blocking entries in _inFlightBlockingReadbackMaps and fallback single-buffer path matches', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const srcBuf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.fill(0x33);
  proc.buffers.set(1, srcBuf);

  // Isolated slabs: 2 non-blocking + 2 blocking readbacks in ONE Present -> 2 slab maps (1 blocking w/ 2 entries + 1 non-blocking).
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 1, bufferId: 1, size: 8, dstAddr: 128, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    makeReadbackBufferPkt({ seq: 2, bufferId: 1, size: 8, dstAddr: 144, doneAddr: 64, flags: 0 }),
    makeReadbackBufferPkt({ seq: 3, bufferId: 1, size: 8, dstAddr: 160, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    makeReadbackBufferPkt({ seq: 4, bufferId: 1, size: 8, dstAddr: 176, doneAddr: 64, flags: 0 }),
    encodePacket(OPCODES.PRESENT),
  ));
  assert.equal(proc._inFlightReadbackMaps, 2);
  assert.equal(proc._inFlightBlockingReadbackMaps, 2);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
  gpu.resolveAllMaps();
  await tick();
  assert.equal(proc._inFlightReadbackMaps, 0);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 0);

  // Device-loss reset zeroes all three counters cleanly.
  proc.executeCommandBuffer(
    makeReadbackBufferPkt({ seq: 5, bufferId: 1, size: 8, dstAddr: 192, doneAddr: 64, flags: 0 })
  );
  assert.equal(proc._inFlightBlockingReadbackMaps, 1);
  proc._presentSurface.resetForDeviceLoss(proc);
  assert.equal(proc._inFlightReadbackMaps, 0);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 0);
  gpu.resolveAllMaps();
  await tick();

  // Fallback path (no slab batcher): tracks blocking vs non-blocking counters accurately too.
  proc._presentSurface._getReadbackSlabBatcher = () => null;
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 6, bufferId: 1, size: 8, dstAddr: 208, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    encodePacket(OPCODES.PRESENT),
  ));
  assert.equal(proc._inFlightReadbackMaps, 1);
  assert.equal(proc._inFlightBlockingReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
  gpu.resolveAllMaps();
  await tick();
  assert.equal(proc._inFlightReadbackMaps, 0);
  assert.equal(proc._inFlightNonBlockingReadbackMaps, 0);

  // Plain-object predicate compatibility: legacy mock vs explicit blocking-count mock.
  const legacyPred = gateMod.createReadbackDeferPredicate({ _inFlightReadbackMaps: 2, _recordedReadbacks: [] });
  assert.equal(legacyPred(), true, 'legacy mock without _inFlightBlockingReadbackMaps falls back to _inFlightReadbackMaps');
  const explicitZeroPred = gateMod.createReadbackDeferPredicate({
    _inFlightReadbackMaps: 3,
    _inFlightBlockingReadbackMaps: 0,
    _recordedReadbacks: [{ req: { nonBlocking: true } }],
  });
  assert.equal(explicitZeroPred(), false, 'explicit _inFlightBlockingReadbackMaps === 0 + non-blocking recorded does not defer');
  proc.destroy();
});

test('readback_stall_trace forwards nonBlocking flag and reports blocking/nonBlocking decoded counts', async () => {
  let fakeNow = 100;
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const trace = rbTraceMod.installIfEnabled(proc, true, { now: () => fakeNow, summaryEveryMs: 0 });
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const srcBuf = gpu.device.createBuffer({ size: 32, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.fill(0x7a);
  proc.buffers.set(1, srcBuf);

  // With rbTrace installed, non-blocking flag MUST still survive handleReadbackTraced!
  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 1, bufferId: 1, size: 4, dstAddr: 128, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
    makeReadbackBufferPkt({ seq: 2, bufferId: 1, size: 4, dstAddr: 144, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
  ));
  assert.equal(gpu.submits.length, 0, 'rbTrace wrapper must preserve nonBlocking=true');
  assert.equal(proc._readbackFlushWanted, false);

  proc.executeCommandBuffer(concatBytes(
    makeReadbackBufferPkt({ seq: 3, bufferId: 1, size: 4, dstAddr: 160, doneAddr: 64, flags: 0 }),
    encodePacket(OPCODES.PRESENT),
  ));
  trace.drainEnd(proc, 100, 256);
  fakeNow = 120;
  gpu.resolveAllMaps();
  await tick();

  const summary = trace.takeSummary(proc, fakeNow);
  assert.equal(summary.readbacks.decoded, 3);
  assert.equal(summary.readbacks.blockingDecoded, 1);
  assert.equal(summary.readbacks.nonBlockingDecoded, 2);
  assert.equal(summary.readbacks.blockingMapsInFlightMax, 1);
  assert.equal(summary.readbacks.submitted, 3);
  assert.equal(summary.readbacks.delivered, 3);
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 3. Immediate mapAsync start at mid-frame chunk submit
// ---------------------------------------------------------------------------

function buildComputeSetup() {
  const cs = `
    @group(0) @binding(0) var<storage, read_write> buf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { buf[0] = buf[0] + 1u; }
  `;
  return concatBytes(
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(10, 2, cs),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE_COMPUTE, type: 0, subtype: 1 }]),
    createPipelineLayoutPacket(21, [20]),
    createComputePipeline2Packet(22, 10, 21),
    createBindGroup2Packet(23, 20, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
  );
}

test('_maybeFlushSubmitChunkAtPassBoundary starts recorded readback mapAsync immediately on mid-frame chunk submit', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  installRenderStatePackets(proc);
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  const { head, slotsView } = initDoneBlock(mem, 64, 64);

  // Split after 2 compute dispatches (chunk #1 holds dispatches 1..2 + readback #1; chunk #2 holds dispatches 3..4 + readback #2).
  proc._maxDispatchesPerComputePass = 2;
  proc._submitChunkMaxDispatches = 2;
  proc._submitChunkMaxPasses = 64;

  proc.executeCommandBuffer(buildComputeSetup());
  const buf1 = proc.buffers.get(1);
  buf1.contents.set([0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80], 0);
  gpu.events.length = 0;

  proc.executeCommandBuffer(concatBytes(
    encodePacket(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    makeReadbackBufferPkt({ seq: 1, bufferId: 1, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 0 }),
    // Re-enter compute pass; dispatches 2 & 3 hit chunk limit -> chunk #1 submits mid-frame!
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [3, 1, 1]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [4, 1, 1]),
    makeReadbackBufferPkt({ seq: 2, bufferId: 1, srcOffset: 4, size: 4, dstAddr: 272, doneAddr: 64, flags: 0 }),
    encodePacket(OPCODES.PRESENT),
  ));

  const submitIdxs = [];
  const mapIdxs = [];
  let dispatch4Idx = -1;
  for (let i = 0; i < gpu.events.length; i += 1) {
    const e = gpu.events[i];
    if (e.op === 'submit') submitIdxs.push(i);
    if (e.op === 'mapAsync') mapIdxs.push(i);
    if (e.op === 'dispatch' && e.x === 4) dispatch4Idx = i;
  }

  assert.ok(submitIdxs.length >= 2, `expected mid-frame chunk submit + final submit, got ${submitIdxs.length}`);
  assert.equal(mapIdxs.length, 2, 'chunk #1 and chunk #2 each started mapAsync');
  assert.ok(dispatch4Idx >= 0, 'dispatch 4 executed in chunk #2');
  assert.ok(
    mapIdxs[0] > submitIdxs[0] && mapIdxs[0] < dispatch4Idx,
    `chunk #1 mapAsync (${mapIdxs[0]}) must start immediately after chunk #1 submit (${submitIdxs[0]}) and BEFORE chunk #2 dispatch 4 (${dispatch4Idx})`
  );
  assert.ok(mapIdxs[1] > submitIdxs[submitIdxs.length - 1], 'chunk #2 mapAsync starts after final Present submit');

  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0x10, 0x20, 0x30, 0x40]);
  assert.deepEqual([...new Uint8Array(mem, 272, 4)], [0x50, 0x60, 0x70, 0x80]);
  assert.equal(Atomics.load(head, 0), 2);
  assert.equal(slotsView[1], 1);
  assert.equal(slotsView[2], 2);
  proc.destroy();
});

test('_maybeFlushSubmitChunkAtPassBoundary does NOT map early when SubmitBatcher defers chunk #1', async () => {
  const gpu = createFullMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  installRenderStatePackets(proc);
  const mem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(mem);
  submitBatchMod.installIfEnabled(gpu.device, proc, 4, { log: () => {} });

  proc._maxDispatchesPerComputePass = 2;
  proc._submitChunkMaxDispatches = 2;
  proc._submitChunkMaxPasses = 64;

  proc.executeCommandBuffer(buildComputeSetup());
  proc.buffers.get(1).contents.set([1, 2, 3, 4], 0);
  gpu.events.length = 0;

  proc.executeCommandBuffer(concatBytes(
    encodePacket(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    makeReadbackBufferPkt({ seq: 1, bufferId: 1, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 0 }),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [3, 1, 1]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [4, 1, 1]),
    encodePacket(OPCODES.PRESENT),
  ));

  // #2419: one cut right after the blocking read-back's copy, one at the dispatch limit.
  assert.equal(proc._passDispatch.getGuardStats().midFrameSubmitChunks, 2, 'mid-frame chunks were deferred into SubmitBatcher');
  const firstSubmitIdx = gpu.events.findIndex((e) => e.op === 'submit');
  const firstMapIdx = gpu.events.findIndex((e) => e.op === 'mapAsync');
  assert.ok(firstSubmitIdx >= 0 && firstMapIdx > firstSubmitIdx, 'mapAsync must only start AFTER SubmitBatcher submits');

  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 256, 4)], [1, 2, 3, 4]);
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 4. Blocking readback flush at RingDrainSlicer yield boundaries
// ---------------------------------------------------------------------------

for (const useDrainInto of [true, false]) {
  test(`drainRing (useDrainInto=${useDrainInto}): flushes blocking readback on slicer yield, keeps non-blocking deferred to Present`, async () => {
    const gpu = createFullMockGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
      enableRtPool: false, enableResourceReplay: false,
    });
    const mem = new SharedArrayBuffer(8192);
    proc.attachGuestMemory(mem);
    const { head, slotsView } = initDoneBlock(mem, 64, 64);
    const srcBuf = gpu.device.createBuffer({ size: 32, usage: BUF_USAGE.COPY_SRC });
    srcBuf.contents.set([0xca, 0xfe, 0xba, 0xbe, 0xde, 0xad, 0xf0, 0x0d], 0);
    proc.buffers.set(7, srcBuf);

    const ring = GpuRingBuffer.create(8192);
    proc.attachRing(ring);
    proc._drainIntoOpts = { maxPackets: 2, reuseResult: true };
    proc._zeroAllocDrainOpts = { maxPackets: 2, reuseResult: true, directView: true };

    // A) Blocking readback (flags=0) followed by unread packets + slicer expiry -> MUST flush immediately!
    let expireCount = 0;
    proc._drainSlicer = { expired() { expireCount += 1; return expireCount === 1; } };
    assert.equal(
      ring.writeBytes(concatBytes(
        makeDrawPkt(3, 1),
        makeReadbackBufferPkt({ seq: 1, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 0 }),
        makeDrawPkt(6, 1),
        encodePacket(OPCODES.PRESENT),
      )),
      true
    );

    const s1 = proc.drainRing({ useDrainInto });
    assert.equal(s1.presents, 0);
    assert.ok(ring.availableBytes() > 0, 'unread packets remain in ring after slicer yield');
    assert.equal(gpu.submits.length, 1, 'blocking readback flushed immediately at slicer yield boundary');
    assert.equal(proc._earlyReadbackFlushes, 1);
    assert.equal(proc._readbackFlushWanted, false);
    assert.equal(proc._inFlightBlockingReadbackMaps, 1);

    const s2 = proc.drainRing({ useDrainInto });
    assert.equal(s2.presents, 1);
    assert.equal(gpu.submits.length, 2);
    gpu.resolveAllMaps();
    await tick();
    assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0xca, 0xfe, 0xba, 0xbe]);
    assert.equal(slotsView[1], 1);

    // B) Non-blocking readback (flags=1) followed by unread packets + slicer expiry -> MUST NOT flush early!
    expireCount = 0;
    assert.equal(
      ring.writeBytes(concatBytes(
        makeDrawPkt(3, 1),
        makeReadbackBufferPkt({ seq: 2, bufferId: 7, srcOffset: 4, size: 4, dstAddr: 272, doneAddr: 64, flags: GPU_PACKET_FLAG_NON_BLOCKING_READBACK }),
        makeDrawPkt(6, 1),
        encodePacket(OPCODES.PRESENT),
      )),
      true
    );

    const nb1 = proc.drainRing({ useDrainInto });
    assert.equal(nb1.presents, 0);
    assert.ok(ring.availableBytes() > 0);
    assert.equal(gpu.submits.length, 2, 'non-blocking readback did NOT flush early on slicer yield');
    assert.equal(proc._earlyReadbackFlushes, 1);
    assert.equal(proc._readbackFlushWanted, false);

    const nb2 = proc.drainRing({ useDrainInto });
    assert.equal(nb2.presents, 1);
    assert.equal(gpu.submits.length, 3, 'non-blocking readback rode into the frame Present');
    assert.equal(proc._inFlightBlockingReadbackMaps, 0);
    assert.equal(proc._inFlightReadbackMaps, 1);
    gpu.resolveAllMaps();
    await tick();
    assert.deepEqual([...new Uint8Array(mem, 272, 4)], [0xde, 0xad, 0xf0, 0x0d]);
    assert.equal(Atomics.load(head, 0), 2);
    assert.equal(slotsView[2], 2);

    proc.destroy();
    ring.destroy();
  });
}
