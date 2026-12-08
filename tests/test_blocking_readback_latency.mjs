// Immediate blocking-readback priority flush, drainRing early break-out,
// SubmitBatcher 'readback' cut, and blocking/non-blocking slab isolation (#2419).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const submitBatchMod = require('../web/workers/gpu_submit_batch.js');
const {
  createReadbackSlabBatcher, deliverSlabEntries, GuestMemoryViewCache, MIN_SLAB_BYTES, MID_SLAB_BYTES,
} = require('../web/workers/readback_slab_batcher.js');

const FLAG_NB = 1;
const DONE_SEQ_MAGIC = 0x51534252;
const BUF_USAGE = Object.freeze({ COPY_SRC: 0x04, COPY_DST: 0x08, STORAGE: 0x80 });
const PROC_OPTS = Object.freeze({
  enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
  enableRtPool: false, enableResourceReplay: false,
});
const tick = () => new Promise((r) => setTimeout(r, 0));

function encodePacket(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
  const out = new Uint8Array(8 + bytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true); dv.setUint16(2, flags & 0xffff, true); dv.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function concatBytes(...parts) {
  const list = parts.flat();
  let total = 0;
  for (const p of list) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of list) { out.set(p, off); off += p.byteLength; }
  return out;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return encodePacket(opcode, new Uint8Array(buf));
}

function makeWriteBufferPkt(bufferId, dstOffset, dataBytes) {
  const buf = new ArrayBuffer(16 + dataBytes.byteLength);
  const dv = new DataView(buf);
  dv.setUint32(0, bufferId, true); dv.setUint32(4, dstOffset, true); dv.setUint32(8, dataBytes.byteLength, true);
  new Uint8Array(buf, 16).set(dataBytes);
  return encodePacket(OPCODES.WRITE_BUFFER, new Uint8Array(buf));
}

function makeReadbackBufferPkt({ seq, bufferId, srcOffset = 0, size, dstAddr, doneAddr, flags = 0 }) {
  const buf = new ArrayBuffer(40);
  const dv = new DataView(buf);
  dv.setUint32(0, seq, true); dv.setUint32(4, bufferId, true);
  dv.setBigUint64(8, BigInt(srcOffset), true); dv.setBigUint64(16, BigInt(size), true);
  dv.setBigUint64(24, BigInt(dstAddr), true); dv.setBigUint64(32, BigInt(doneAddr), true);
  return encodePacket(OPCODES.READBACK_BUFFER, new Uint8Array(buf), flags);
}

function makeDrawPkt(vc = 3, ic = 1) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, vc, true); dv.setUint32(4, ic, true);
  return encodePacket(OPCODES.DRAW, p);
}

function makeComputeSetup() {
  const code = new TextEncoder().encode(
    '@group(0) @binding(0) var<storage, read_write> b: array<u32>; @compute @workgroup_size(1) fn cs_main() { b[0] = b[0] + 1u; }'
  );
  const cb = new ArrayBuffer(16); const cbDv = new DataView(cb);
  cbDv.setUint32(0, 1, true); cbDv.setUint32(4, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, true); cbDv.setBigUint64(8, 256n, true);
  const sh = new ArrayBuffer(16 + code.byteLength); const shDv = new DataView(sh);
  shDv.setUint32(0, 10, true); shDv.setUint32(4, 2, true); shDv.setUint32(8, code.byteLength, true); new Uint8Array(sh, 16).set(code);
  const bgl = new ArrayBuffer(48); const bglDv = new DataView(bgl);
  bglDv.setUint32(0, 20, true); bglDv.setUint32(4, 1, true); bglDv.setUint32(28, 4, true); bglDv.setUint8(33, 1);
  const pl = new ArrayBuffer(28); const plDv = new DataView(pl);
  plDv.setUint32(0, 21, true); plDv.setUint32(4, 1, true); plDv.setUint32(24, 20, true);
  const cp = new ArrayBuffer(32); const cpDv = new DataView(cp);
  cpDv.setUint32(0, 22, true); cpDv.setUint32(4, 10, true); cpDv.setUint32(8, 21, true);
  const bg = new ArrayBuffer(64); const bgDv = new DataView(bg);
  bgDv.setUint32(0, 23, true); bgDv.setUint32(4, 20, true); bgDv.setUint32(8, 1, true); bgDv.setUint32(24, 1, true); bgDv.setBigUint64(40, 256n, true);
  return concatBytes(
    encodePacket(OPCODES.CREATE_BUFFER, new Uint8Array(cb)),
    encodePacket(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(sh)),
    encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(bgl)),
    encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(pl)),
    encodePacket(OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(cp)),
    encodePacket(OPCODES.CREATE_BIND_GROUP2, new Uint8Array(bg)),
  );
}

function initDoneBlock(memory, doneAddr, slots = 64) {
  const head = new Uint32Array(memory, doneAddr, 4);
  head[0] = 0; head[1] = DONE_SEQ_MAGIC; head[2] = slots; head[3] = 0;
  return { head, slotsView: new Uint32Array(memory, doneAddr + 16, slots) };
}

function createMockGpu() {
  let nextHandle = 1;
  const events = []; const submits = []; const pendingMaps = []; const mapCalls = []; const writeBufferCalls = [];
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456, maxComputeWorkgroupsPerDimension: 65535 },
    createBuffer(desc) {
      const b = {
        handle: nextHandle++, size: desc.size, usage: desc.usage, contents: new Uint8Array(desc.size), destroyed: false,
        mapAsync(mode, offset = 0, size = b.size - offset) {
          mapCalls.push({ buffer: b, mode, offset, size });
          events.push({ op: 'mapAsync', handle: b.handle, size });
          return new Promise((resolve, reject) => pendingMaps.push({ buffer: b, size, resolve, reject }));
        },
        getMappedRange(offset = 0, size = b.size - offset) { return b.contents.slice(offset, offset + size).buffer; },
        unmap() {}, destroy() { b.destroyed = true; },
      };
      return b;
    },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, entries: (desc.entries || []).slice() }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, bindGroupLayouts: (desc.bindGroupLayouts || []).slice() }; },
    createBindGroup(desc) { return { handle: nextHandle++, layout: desc.layout, entries: (desc.entries || []).slice() }; },
    createComputePipeline(desc) {
      return { handle: nextHandle++, desc, getBindGroupLayout(g) { return desc.layout.bindGroupLayouts[g]; } };
    },
    createCommandEncoder() {
      const encId = nextHandle++;
      return {
        id: encId,
        beginRenderPass() {
          return {
            setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {}, setViewport() {}, setScissorRect() {},
            draw(vc) { events.push({ op: 'draw', encId, vc }); }, drawIndexed() {}, end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {}, setBindGroup() {},
            dispatchWorkgroups(x, y, z) { events.push({ op: 'dispatch', encId, x, y, z }); }, end() {},
          };
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          events.push({ op: 'copyBufferToBuffer', encId, srcOffset, dstOffset, size });
          dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
        },
        finish() { events.push({ op: 'finish', encId }); return { encId }; },
      };
    },
    queue: {
      submit(cbs) { submits.push(cbs.slice()); events.push({ op: 'submit', count: cbs.length, encIds: cbs.map((c) => c.encId) }); },
      writeBuffer(buffer, dstOffset, data, dataOffset = 0, byteLen) {
        const src = data instanceof ArrayBuffer
          ? new Uint8Array(data, dataOffset, byteLen)
          : new Uint8Array(data.buffer, data.byteOffset + dataOffset, byteLen ?? (data.byteLength - dataOffset));
        buffer.contents.set(src, dstOffset);
        writeBufferCalls.push({ buffer, dstOffset, byteLen: src.byteLength });
        events.push({ op: 'writeBuffer', dstOffset, byteLen: src.byteLength });
      },
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() { return { width: 1280, height: 720, format: 'bgra8unorm', createView() { return { view: true }; } }; },
  };
  return {
    device, ctx, events, submits, pendingMaps, mapCalls, writeBufferCalls,
    resolveAllMaps() { pendingMaps.splice(0).forEach((m) => m.resolve()); },
  };
}

// 1. drainRing breaks immediately on blocking readback & NEVER defers when ringHasUnreadBytes
test('Test 1: drainRing breaks immediately on blocking readback and flushes even when ringHasUnreadBytes is true', async () => {
  // 1a) drainInto: stops at the EXACT blocking-readback packet boundary BEFORE trailing WriteBuffer/Present.
  {
    const gpu = createMockGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, PROC_OPTS);
    const mem = new SharedArrayBuffer(8192);
    proc.attachGuestMemory(mem);
    const { head, slotsView } = initDoneBlock(mem, 64, 64);
    const buf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST });
    proc.buffers.set(7, buf);
    const ring = GpuRingBuffer.create(8192);
    proc.attachRing(ring);
    proc._drainSlicer = null;
    proc._drainIntoOpts = { maxPackets: 64, reuseResult: true };
    assert.equal(ring.writeBytes(concatBytes(
      makeWriteBufferPkt(7, 0, new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd])),
      makeReadbackBufferPkt({ seq: 1, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 0 }),
      makeWriteBufferPkt(7, 0, new Uint8Array([0x11, 0x22, 0x33, 0x44])),
      makeDrawPkt(3, 1),
      encodePacket(OPCODES.PRESENT),
    )), true);
    const r1 = proc.drainRing({ useDrainInto: true });
    assert.equal(r1.presents, 0, 'drainInto broke before trailing Present');
    assert.ok(ring.availableBytes() > 0, 'trailing packets remain unread in ring (zero bytes dropped)');
    assert.equal(proc._deferredReadbackFlushes || 0, 0, 'NEVER defers blocking readback when ringHasUnreadBytes');
    assert.equal(proc._readbackFlushWanted, false);
    assert.equal(proc._earlyReadbackFlushes, 1);
    assert.equal(gpu.submits.length, 1);
    assert.equal(gpu.writeBufferCalls.length, 1, 'trailing WriteBuffer(B) was NOT drained before readback');
    gpu.resolveAllMaps(); await tick();
    assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0xaa, 0xbb, 0xcc, 0xdd], 'readback saw A before B');
    assert.equal(Atomics.load(head, 0), 1);
    assert.equal(slotsView[1], 1);
    const r2 = proc.drainRing({ useDrainInto: true });
    assert.equal(r2.presents, 1);
    assert.equal(ring.availableBytes(), 0);
    assert.deepEqual([...buf.contents.subarray(0, 4)], [0x11, 0x22, 0x33, 0x44]);
    proc.destroy(); ring.destroy();
  }
  // 1b) drainBatchZeroAlloc: breaks batch loop right after blocking-readback batch & flushes despite unread bytes.
  {
    const gpu = createMockGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, PROC_OPTS);
    const mem = new SharedArrayBuffer(8192);
    proc.attachGuestMemory(mem);
    const buf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST });
    buf.contents.set([0xde, 0xad, 0xbe, 0xef], 0);
    proc.buffers.set(7, buf);
    const ring = GpuRingBuffer.create(8192);
    proc.attachRing(ring);
    proc._drainSlicer = null;
    proc._zeroAllocDrainOpts = { maxPackets: 2, reuseResult: true, directView: true };
    assert.equal(ring.writeBytes(concatBytes(
      makeDrawPkt(3, 1),
      makeReadbackBufferPkt({ seq: 2, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 0 }),
      makeDrawPkt(6, 1),
      encodePacket(OPCODES.PRESENT),
    )), true);
    const r1 = proc.drainRing({ useDrainInto: false });
    assert.equal(r1.presents, 0, 'drainBatchZeroAlloc broke outer batch loop after blocking-readback batch');
    assert.ok(ring.availableBytes() > 0, 'remaining batch untouched in ring');
    assert.equal(proc._readbackFlushWanted, false, 'blocking readback flushed immediately');
    assert.equal(proc._earlyReadbackFlushes, 1);
    assert.equal(gpu.submits.length, 1);
    gpu.resolveAllMaps(); await tick();
    assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0xde, 0xad, 0xbe, 0xef]);
    const r2 = proc.drainRing({ useDrainInto: false });
    assert.equal(r2.presents, 1);
    assert.equal(ring.availableBytes(), 0);
    proc.destroy(); ring.destroy();
  }
  // 1c) Legacy drainTo fallback: flushes blocking readback immediately even when ring.availableBytes() > 0.
  {
    const gpu = createMockGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, PROC_OPTS);
    const mem = new SharedArrayBuffer(4096);
    proc.attachGuestMemory(mem);
    const buf = gpu.device.createBuffer({ size: 32, usage: BUF_USAGE.COPY_SRC });
    buf.contents.set([1, 2, 3, 4], 0);
    proc.buffers.set(7, buf);
    const pkt = makeReadbackBufferPkt({ seq: 3, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 128, doneAddr: 64, flags: 0 });
    proc.attachRing({ drainTo(cb) { cb(pkt); return pkt.byteLength; }, availableBytes() { return 512; } });
    proc.drainRing();
    assert.equal(proc._readbackFlushWanted, false);
    assert.equal(proc._earlyReadbackFlushes, 1);
    assert.equal(gpu.submits.length, 1);
    gpu.resolveAllMaps(); await tick();
    assert.deepEqual([...new Uint8Array(mem, 128, 4)], [1, 2, 3, 4]);
    proc.destroy();
  }
});

// 2. Non-blocking readbacks do NOT break drainRing early or trigger immediate flush
for (const useDrainInto of [true, false]) {
  test(`Test 2 (useDrainInto=${useDrainInto}): non-blocking readback does not break drainRing early or trigger blocking flush`, async () => {
    const gpu = createMockGpu();
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, PROC_OPTS);
    const mem = new SharedArrayBuffer(8192);
    proc.attachGuestMemory(mem);
    const buf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST });
    buf.contents.set([0x5a, 0x6b, 0x7c, 0x8d], 0);
    proc.buffers.set(7, buf);
    const ring = GpuRingBuffer.create(8192);
    proc.attachRing(ring);
    proc._drainSlicer = null;
    proc._drainIntoOpts = { maxPackets: 2, reuseResult: true };
    proc._zeroAllocDrainOpts = { maxPackets: 2, reuseResult: true, directView: true };
    assert.equal(ring.writeBytes(concatBytes(
      makeDrawPkt(3, 1),
      makeReadbackBufferPkt({ seq: 10, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: FLAG_NB }),
      makeDrawPkt(6, 1),
      encodePacket(OPCODES.PRESENT),
    )), true);
    const res = proc.drainRing({ useDrainInto });
    assert.equal(res.presents, 1, 'drains through all batches to Present in one drainRing call');
    assert.equal(ring.availableBytes(), 0);
    assert.equal(proc._earlyReadbackFlushes || 0, 0);
    assert.equal(proc._readbackFlushWanted, false);
    assert.equal(gpu.submits.length, 1);
    assert.equal(proc._inFlightBlockingReadbackMaps, 0);
    assert.equal(proc._inFlightNonBlockingReadbackMaps, 1);
    gpu.resolveAllMaps(); await tick();
    assert.deepEqual([...new Uint8Array(mem, 256, 4)], [0x5a, 0x6b, 0x7c, 0x8d]);
    proc.destroy(); ring.destroy();
  });
}

// 3. SubmitBatcher (?submitBatch=8) flushes immediately on blocking readback chunks
test('Test 3: SubmitBatcher (?submitBatch=8) flushes immediately with reason=readback on blocking chunks while batching non-blocking chunks up to 8', async () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    ...PROC_OPTS, format: 'bgra8unorm', enableShaderFallback: false, useAsyncPipelines: false,
  });
  installRenderStatePackets(proc);
  const mem = new SharedArrayBuffer(16384);
  proc.attachGuestMemory(mem);
  const { head, slotsView } = initDoneBlock(mem, 64, 64);
  const batcher = submitBatchMod.installIfEnabled(gpu.device, proc, 8, { log: () => {} });

  proc._maxDispatchesPerComputePass = 2;
  proc._submitChunkMaxDispatches = 2;
  proc._submitChunkMaxPasses = 64;
  proc.executeCommandBuffer(makeComputeSetup());
  proc.buffers.get(1).contents.set([10, 20, 30, 40, 50, 60, 70, 80], 0);
  gpu.events.length = 0; gpu.submits.length = 0;

  // 3a) Non-blocking chunks batch cleanly up to 8 (0 'readback' cuts, 1 combined submit at Present).
  const makeFrame = (seq, srcOffset, dstAddr, flags) => {
    const parts = [
      encodePacket(OPCODES.BEGIN_FRAME),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      makeReadbackBufferPkt({ seq, bufferId: 1, srcOffset, size: 4, dstAddr, doneAddr: 64, flags }),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
      u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
    ];
    for (let i = 2; i <= 9; i += 1) parts.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [i, 1, 1]));
    parts.push(encodePacket(OPCODES.PRESENT));
    return concatBytes(...parts);
  };

  proc.executeCommandBuffer(makeFrame(1, 0, 256, FLAG_NB));
  assert.equal(batcher.totals.cuts.readback || 0, 0, 'non-blocking readback must NOT cut SubmitBatcher');
  assert.equal(gpu.submits.length, 1, 'non-blocking chunks batched into 1 submit at Present');
  assert.ok(gpu.submits[0].length >= 4);
  gpu.resolveAllMaps();
  await tick();

  // 3b) Blocking readback chunk cuts SubmitBatcher IMMEDIATELY (reason='readback') before subsequent chunks run!
  gpu.events.length = 0; gpu.submits.length = 0;
  proc.executeCommandBuffer(makeFrame(2, 4, 272, 0));
  assert.equal(batcher.totals.cuts.readback, 1, 'blocking readback chunk triggered immediate readback cut');
  assert.equal(gpu.submits.length, 2, 'blocking chunk submitted immediately, later chunks batched to Present');
  assert.equal(gpu.submits[0].length, 1);

  const firstSubmitIdx = gpu.events.findIndex((e) => e.op === 'submit');
  const firstMapIdx = gpu.events.findIndex((e) => e.op === 'mapAsync');
  const dispatch6Idx = gpu.events.findIndex((e) => e.op === 'dispatch' && e.x === 6);
  assert.ok(firstSubmitIdx >= 0 && firstMapIdx > firstSubmitIdx && firstMapIdx < dispatch6Idx);

  gpu.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(mem, 272, 4)], [50, 60, 70, 80]);
  assert.equal(Atomics.load(head, 0), 2);
  assert.equal(slotsView[2], 2);

  // 3c) Direct unit check: defer(cb, false) batches up to 8; defer(cb, true) flushes immediately with 'readback'.
  const submittedBatches = [];
  const b8 = new submitBatchMod.SubmitBatcher({ submit(cbs) { submittedBatches.push(cbs.slice()); } }, 8);
  for (let i = 0; i < 7; i += 1) assert.equal(b8.defer(`nb${i}`, false), false);
  assert.equal(submittedBatches.length, 0);
  assert.equal(b8.defer('nb7', false), true);
  assert.equal(b8.totals.cuts.full, 1);
  assert.equal(b8.defer('blk0', true), true);
  assert.equal(b8.totals.cuts.readback, 1);
  assert.deepEqual(submittedBatches[1], ['blk0']);
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 4. ReadbackSlabBatcher blocking/non-blocking slab isolation, hasBlockingPending, & blocking-first delivery
// ---------------------------------------------------------------------------

test('Test 4: ReadbackSlabBatcher isolates blocking vs non-blocking slabs, tracks hasBlockingPending, and prioritizes blocking delivery', async () => {
  const gpu = createMockGpu();
  const batcher = createReadbackSlabBatcher();
  const enc = gpu.device.createCommandEncoder();
  const mem = new SharedArrayBuffer(2 * 1024 * 1024);
  const dBlk = initDoneBlock(mem, 64, 64);
  const dNb = initDoneBlock(mem, 512, 64);
  const host = {
    _guestMemory: mem, _inFlightReadbackMaps: 0, _inFlightBlockingReadbackMaps: 0, _inFlightNonBlockingReadbackMaps: 0,
    readbackStats: { requested: 0, delivered: 0, failed: 0, bytes: 0 },
  };

  assert.equal(batcher.hasBlockingPending(), false);

  // 1) Large 512 KiB non-blocking SpeculativeComputeTexture readback -> 1 MiB non-blocking slab.
  const nbSize = 512 * 1024;
  const nbReq1 = { kind: 'buffer', seq: 1, size: nbSize, dstAddr: 4096, doneAddr: 512, nonBlocking: true };
  const aNb1 = batcher.allocate(gpu.device, enc, nbReq1, { skip: 0, stagingSize: nbSize }, 256);
  assert.equal(aNb1.slab.nonBlocking, true);
  assert.equal(aNb1.slab.capacity, MID_SLAB_BYTES);
  assert.equal(batcher.hasBlockingPending(), false);

  // 2) Small 64 B blocking readback on the SAME encoder -> isolated 256 KiB blocking slab!
  const blkReq1 = { kind: 'buffer', seq: 2, size: 64, dstAddr: 1024, doneAddr: 64, nonBlocking: false };
  const aBlk1 = batcher.allocate(gpu.device, enc, blkReq1, { skip: 0, stagingSize: 64 }, 4);
  assert.equal(aBlk1.slab.nonBlocking, false);
  assert.equal(aBlk1.slab.capacity, MIN_SLAB_BYTES);
  assert.notStrictEqual(aBlk1.slab, aNb1.slab, 'blocking must NOT share slab with large non-blocking');
  assert.equal(batcher.hasBlockingPending(), true);

  // 3) Interleaved second non-blocking + second blocking pack into their own active slabs (zero thrashing).
  const nbReq2 = { kind: 'buffer', seq: 3, size: 256, dstAddr: 4096 + nbSize, doneAddr: 512, nonBlocking: true };
  const aNb2 = batcher.allocate(gpu.device, enc, nbReq2, { skip: 0, stagingSize: 256 }, 256);
  assert.strictEqual(aNb2.slab, aNb1.slab);

  const blkReq2 = { kind: 'buffer', seq: 4, size: 128, dstAddr: 1280, doneAddr: 64, nonBlocking: false };
  const aBlk2 = batcher.allocate(gpu.device, enc, blkReq2, { skip: 0, stagingSize: 128 }, 4);
  assert.strictEqual(aBlk2.slab, aBlk1.slab);

  batcher.evictEntry(aBlk2.slab, aBlk2.slabEntry);
  assert.equal(batcher.hasBlockingPending(), true, '1 live blocking entry remains');

  aBlk1.buffer.contents.fill(0xab, aBlk1.offset, aBlk1.offset + 64);
  aNb1.buffer.contents.fill(0xcd, aNb1.offset, aNb1.offset + nbSize);
  aNb2.buffer.contents.fill(0xef, aNb2.offset, aNb2.offset + 256);

  // startBatch: non-blocking listed FIRST, blocking SECOND -> blocking slab mapAsync MUST launch FIRST!
  batcher.startBatch(host, [
    { req: nbReq1, slab: aNb1.slab, slabEntry: aNb1.slabEntry, encoder: enc },
    { req: blkReq1, slab: aBlk1.slab, slabEntry: aBlk1.slabEntry, encoder: enc },
    { req: nbReq2, slab: aNb2.slab, slabEntry: aNb2.slabEntry, encoder: enc },
    { req: blkReq2, slab: aBlk2.slab, slabEntry: aBlk2.slabEntry, encoder: enc },
  ], true, null);
  assert.equal(batcher.hasBlockingPending(), false);
  assert.equal(gpu.mapCalls.length, 2);
  assert.equal(gpu.mapCalls[0].buffer, aBlk1.buffer, 'small blocking slab maps FIRST');
  assert.equal(gpu.mapCalls[0].size, 192);
  assert.equal(gpu.mapCalls[1].buffer, aNb1.buffer, 'large non-blocking slab maps SECOND');

  // Resolve ONLY the small blocking slab while the large non-blocking slab is STILL in flight!
  gpu.pendingMaps.shift().resolve();
  await tick();
  assert.equal(host._inFlightBlockingReadbackMaps, 0);
  assert.equal(host._inFlightNonBlockingReadbackMaps, 1);
  assert.equal(new Uint8Array(mem, 1024, 64).every((v) => v === 0xab), true);
  assert.equal(Atomics.load(dBlk.head, 0), 1);
  assert.equal(dBlk.slotsView[2], 2);
  assert.equal(Atomics.load(dNb.head, 0), 0);

  gpu.resolveAllMaps();
  await tick();
  assert.equal(host._inFlightReadbackMaps, 0);
  assert.equal(Atomics.load(dNb.head, 0), 2);
  assert.equal(new Uint8Array(mem, 4096 + nbSize, 256).every((v) => v === 0xef), true);

  // 4) deliverSlabEntries on a mixed slab delivers & Atomics.notify's blocking entry BEFORE non-blocking!
  const notifyOrder = [];
  const origNotify = Atomics.notify;
  Atomics.notify = function (typedArray, index, ...rest) {
    notifyOrder.push(index * 4);
    return origNotify.call(this, typedArray, index, ...rest);
  };
  try {
    const views = new GuestMemoryViewCache().resolve(mem);
    const mixedMapped = new Uint8Array(64);
    mixedMapped.fill(0x22, 0, 16); mixedMapped.fill(0x99, 16, 32);
    const delivered = deliverSlabEntries(host, views, [
      { req: { kind: 'buffer', seq: 20, size: 16, dstAddr: 2048, doneAddr: 512, nonBlocking: true }, layout: { skip: 0, stagingSize: 16 }, slabOffset: 0, evicted: false },
      { req: { kind: 'buffer', seq: 21, size: 16, dstAddr: 2112, doneAddr: 64, nonBlocking: false }, layout: { skip: 0, stagingSize: 16 }, slabOffset: 16, evicted: false },
    ], mixedMapped, [], []);
    assert.equal(delivered, 2);
    assert.deepEqual(notifyOrder, [64, 512], 'blocking doneAddr notified BEFORE non-blocking doneAddr');
  } finally {
    Atomics.notify = origNotify;
  }

  const aSolo = batcher.allocate(gpu.device, enc, { kind: 'buffer', seq: 30, size: 16, dstAddr: 1024, doneAddr: 64, nonBlocking: false }, { skip: 0, stagingSize: 16 }, 4);
  assert.equal(batcher.hasBlockingPending(), true);
  batcher.evictEntry(aSolo.slab, aSolo.slabEntry);
  assert.equal(batcher.hasBlockingPending(), false);
  batcher.destroyAll();
});
