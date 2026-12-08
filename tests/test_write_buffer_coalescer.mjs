import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const COALESCER_PATH = fileURLToPath(new URL('../web/workers/write_buffer_coalescer.js', import.meta.url));
const {
  WriteBufferCoalescer,
  createWriteBufferCoalescer,
  DEFAULT_COALESCER_CAPACITY_BYTES,
} = require('../web/workers/write_buffer_coalescer.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40, STORAGE: 0x80 };

function createMockBuffer(id, size, fillByte = 0xee) {
  const contents = new Uint8Array(size).fill(fillByte);
  return {
    id, size, contents, destroyed: false,
    destroy() { this.destroyed = true; },
  };
}

function createMockQueue({ rejectSab = true, supportsRange = true } = {}) {
  const calls = [];
  const queue = {};
  const checkSab = (data) => {
    if (rejectSab && typeof SharedArrayBuffer !== 'undefined' && data && data.buffer instanceof SharedArrayBuffer) {
      throw new TypeError('WebGPU: SharedArrayBuffer rejected in queue.writeBuffer');
    }
  };
  if (supportsRange) {
    queue._supportsWriteBufferRange = true;
    queue.writeBuffer = function writeBuffer5(buffer, dstOffset, data, dataOffset, size) {
      checkSab(data);
      const off = dataOffset !== undefined ? dataOffset : 0;
      const len = size !== undefined ? size : data.byteLength - off;
      const src = data instanceof Uint8Array
        ? data.subarray(off, off + len)
        : new Uint8Array(data.buffer, (data.byteOffset || 0) + off, len);
      const copy = src.slice();
      if (buffer && buffer.contents) buffer.contents.set(copy, dstOffset);
      calls.push({ buffer, dstOffset, byteLen: len, bytes: copy });
    };
  } else {
    queue.writeBuffer = function writeBuffer3(buffer, dstOffset, data) {
      checkSab(data);
      const src = data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset || 0, data.byteLength);
      const copy = src.slice();
      if (buffer && buffer.contents) buffer.contents.set(copy, dstOffset);
      calls.push({ buffer, dstOffset, byteLen: copy.byteLength, bytes: copy });
    };
  }
  return { queue, calls };
}

function encodePacket(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
  const out = new Uint8Array(8 + bytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, flags, true);
  dv.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function concatPackets(list, shared = false) {
  let total = 0;
  for (const item of list) total += item.byteLength;
  const out = new Uint8Array(shared ? new SharedArrayBuffer(total) : new ArrayBuffer(total));
  let off = 0;
  for (const item of list) { out.set(item, off); off += item.byteLength; }
  return out;
}

function makeCreateBufferPkt(id, usage, byteSize) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, usage, true); dv.setBigUint64(8, BigInt(byteSize), true);
  return encodePacket(OPCODES.CREATE_BUFFER, p);
}

function makeWriteBufferPkt(id, dstOffset, bytes) {
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const p = new Uint8Array(16 + src.byteLength);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, dstOffset, true); dv.setUint32(8, src.byteLength, true);
  p.set(src, 16);
  return encodePacket(OPCODES.WRITE_BUFFER, p);
}

function makeDestroyPkt(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return encodePacket(OPCODES.DESTROY_RESOURCE, p);
}

function makeDrawPkt(vc = 3, ic = 1) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, vc, true); dv.setUint32(4, ic, true);
  return encodePacket(OPCODES.DRAW, p);
}

function makeReadbackBufferPkt({ seq, bufferId, srcOffset, size, dstAddr, doneAddr, flags = 0 }) {
  const p = new Uint8Array(40);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, seq, true); dv.setUint32(4, bufferId, true);
  dv.setBigUint64(8, BigInt(srcOffset), true); dv.setBigUint64(16, BigInt(size), true);
  dv.setBigUint64(24, BigInt(dstAddr), true); dv.setBigUint64(32, BigInt(doneAddr), true);
  return encodePacket(OPCODES.READBACK_BUFFER, p, flags);
}

function createFullMockWebGpu({ rejectSab = true } = {}) {
  const ops = [];
  const pendingMaps = [];
  const { queue, calls: writeBufferCalls } = createMockQueue({ rejectSab, supportsRange: true });
  let submitCount = 0;
  queue.submit = () => { submitCount += 1; ops.push({ op: 'submit', submitCount }); };
  let nextId = 1;
  const device = {
    createBuffer(desc) {
      const b = createMockBuffer(nextId++, desc.size, 0);
      b.usage = desc.usage;
      b.mapAsync = () => new Promise((resolve) => pendingMaps.push(() => resolve()));
      b.getMappedRange = () => b.contents.slice().buffer;
      b.unmap = () => {};
      const origDestroy = b.destroy.bind(b);
      b.destroy = () => { ops.push({ op: 'destroyBuffer', id: b.id }); origDestroy(); };
      return b;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
            draw(vc, ic) { ops.push({ op: 'draw', vc, ic }); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          ops.push({ op: 'copyBufferToBuffer', srcOffset, size });
          dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
        },
        finish() { return { kind: 'GPUCommandBuffer' }; },
      };
    },
    queue,
  };
  const ctx = { getCurrentTexture: () => ({ width: 1280, height: 720, createView: () => ({ view: true }) }) };
  return {
    device, ctx, ops, writeBufferCalls,
    getSubmitCount: () => submitCount,
    resolveMaps: () => pendingMaps.splice(0).forEach((fn) => fn()),
  };
}

test('UMD classic Web Worker global export is idempotent across double-load', () => {
  const src = readFileSync(COALESCER_PATH, 'utf8');
  const ctx = vm.createContext({ globalThis: null, Uint8Array, ArrayBuffer, SharedArrayBuffer, Object, Number, Math });
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.runInContext(src, ctx);
  const first = ctx.PlayGta6WriteBufferCoalescer;
  assert.ok(first && typeof first.WriteBufferCoalescer === 'function');
  assert.equal(first.DEFAULT_COALESCER_CAPACITY_BYTES, DEFAULT_COALESCER_CAPACITY_BYTES);
  vm.runInContext(src, ctx);
  assert.strictEqual(ctx.PlayGta6WriteBufferCoalescer, first);
});

test('WriteBufferCoalescer merges contiguous forward & backward writes into 1 queue.writeBuffer', () => {
  const { queue, calls } = createMockQueue();
  const buf = createMockBuffer(1, 64, 0xaa);
  const c = createWriteBufferCoalescer({ capacityBytes: 128 });

  c.enqueue(queue, buf, 8, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));
  c.enqueue(queue, buf, 16, new Uint8Array([9, 10, 11, 12, 13, 14, 15, 16]));
  c.enqueue(queue, buf, 24, new Uint8Array([17, 18, 19, 20]));
  c.enqueue(queue, buf, 4, new Uint8Array([0xf1, 0xf2, 0xf3, 0xf4]));

  assert.equal(calls.length, 0);
  assert.equal(c.hasPending, true);
  assert.equal(c.pendingBytes, 24);
  assert.equal(c.flush(), 1);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].dstOffset, 4);
  assert.equal(calls[0].byteLen, 24);
  assert.deepEqual(
    Array.from(calls[0].bytes),
    [0xf1, 0xf2, 0xf3, 0xf4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
  );
  assert.deepEqual(Array.from(buf.contents.subarray(0, 4)), [0xaa, 0xaa, 0xaa, 0xaa]);
  assert.deepEqual(Array.from(buf.contents.subarray(28, 32)), [0xaa, 0xaa, 0xaa, 0xaa]);
  assert.deepEqual(
    { packetsIn: c.packetsIn, flushesOut: c.flushesOut, mergedPackets: c.mergedPackets, bytesCoalesced: c.bytesCoalesced },
    { packetsIn: 4, flushesOut: 1, mergedPackets: 3, bytesCoalesced: 16 }
  );
});

test('WriteBufferCoalescer preserves exact last-writer-wins semantics on overlapping ranges', () => {
  const { queue, calls } = createMockQueue();
  const buf = createMockBuffer(1, 64, 0x00);
  const c = new WriteBufferCoalescer({ capacityBytes: 128 });

  c.enqueue(queue, buf, 16, new Uint8Array([16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]));
  c.enqueue(queue, buf, 20, new Uint8Array([0xa1, 0xa2, 0xa3, 0xa4]));
  c.enqueue(queue, buf, 28, new Uint8Array([0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8]));
  c.enqueue(queue, buf, 12, new Uint8Array([0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8]));

  assert.equal(c.flush(), 1);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].dstOffset, 12);
  assert.deepEqual(Array.from(calls[0].bytes), [
    0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8,
    0xa1, 0xa2, 0xa3, 0xa4, 24, 25, 26, 27,
    0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8,
  ]);
});

test('WriteBufferCoalescer flushes on non-contiguous gap (> 0) without clobbering gap bytes', () => {
  const { queue, calls } = createMockQueue();
  const buf = createMockBuffer(1, 64, 0x77);
  const c = new WriteBufferCoalescer({ capacityBytes: 128 });

  c.enqueue(queue, buf, 0, new Uint8Array([1, 2, 3, 4]));
  c.enqueue(queue, buf, 8, new Uint8Array([5, 6, 7, 8]));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].dstOffset, 0);
  c.flush();
  assert.equal(calls.length, 2);
  assert.deepEqual(Array.from(buf.contents.subarray(0, 12)), [1, 2, 3, 4, 0x77, 0x77, 0x77, 0x77, 5, 6, 7, 8]);
  assert.equal(c.mergedPackets, 0);
});

test('WriteBufferCoalescer flushes cleanly on buffer switch, capacity overflow, oversized writes, and reset', () => {
  const { queue, calls } = createMockQueue();
  const bufA = createMockBuffer(1, 256, 0);
  const bufB = createMockBuffer(2, 256, 0);
  const c = new WriteBufferCoalescer({ capacityBytes: 32 });

  c.enqueue(queue, bufA, 0, new Uint8Array(16).fill(0x11));
  c.enqueue(queue, bufB, 0, new Uint8Array(16).fill(0x22));
  assert.equal(calls.length, 1);
  assert.strictEqual(calls[0].buffer, bufA);

  // Merged overflow: 16 + 24 = 40 > 32 -> flushes [0..16), buffers [16..40).
  c.enqueue(queue, bufB, 16, new Uint8Array(24).fill(0x33));
  assert.equal(calls.length, 2);
  assert.equal(calls[1].byteLen, 16);

  // Oversized SAB write (52B > 32B cap) flushes [16..40) then chunks 32B + 20B.
  const bigSab = new Uint8Array(new SharedArrayBuffer(52));
  for (let i = 0; i < 52; i += 1) bigSab[i] = i + 1;
  c.enqueue(queue, bufB, 64, bigSab);
  assert.equal(calls.length, 5);
  assert.deepEqual(Array.from(bufB.contents.subarray(64, 116)), Array.from(bigSab));

  // Device-loss reset discards pending without writing to queue.
  c.enqueue(queue, bufB, 0, new Uint8Array([9, 9, 9, 9]));
  c.reset(true);
  assert.equal(c.hasPending, false);
  assert.equal(c.flush(), 0);
  assert.equal(calls.length, 5);
});

test('WgpuStagingPool + WgpuCommandProcessor coalesces Chrome SAB fallback writes and flushes before GPU ops/destroy', () => {
  const gpu = createFullMockWebGpu({ rejectSab: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });

  // Non-SAB ArrayBuffer write bypasses coalescer completely (zero overhead).
  const nonSabStream = concatPackets([
    makeCreateBufferPkt(9, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 64),
    makeWriteBufferPkt(9, 0, [1, 2, 3, 4]),
  ], false);
  proc.executeCommandBuffer(nonSabStream);
  assert.equal(proc._stagingHelper._writeCoalescer, null);
  gpu.writeBufferCalls.length = 0;

  // SAB fallback stream: 4 contiguous writes coalesce before Draw; 2 coalesce before DestroyResource.
  const sabStream = concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 128),
    makeWriteBufferPkt(1, 0, [1, 2, 3, 4]),
    makeWriteBufferPkt(1, 4, [5, 6, 7, 8]),
    makeWriteBufferPkt(1, 8, [9, 10, 11, 12]),
    makeWriteBufferPkt(1, 12, [13, 14, 15, 16]),
    makeDrawPkt(3, 1),
    makeWriteBufferPkt(1, 32, [0x21, 0x22, 0x23, 0x24]),
    makeWriteBufferPkt(1, 36, [0x25, 0x26, 0x27, 0x28]),
    makeDestroyPkt(1),
  ], true);
  proc.executeCommandBuffer(sabStream);

  assert.equal(gpu.writeBufferCalls.length, 2);
  assert.deepEqual(Array.from(gpu.writeBufferCalls[0].bytes), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
  assert.deepEqual(Array.from(gpu.writeBufferCalls[1].bytes), [0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28]);
  assert.equal(proc.buffers.has(1), false);

  // Immediate destroy with 0 pending pass commands flushes BEFORE buffer.destroy() runs.
  proc._passCommands.length = 0;
  proc.executeCommandBuffer(concatPackets([
    makeCreateBufferPkt(2, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 64),
    makeWriteBufferPkt(2, 0, [0x41, 0x42, 0x43, 0x44]),
    makeWriteBufferPkt(2, 4, [0x45, 0x46, 0x47, 0x48]),
    makeDestroyPkt(2),
  ], true));
  assert.equal(gpu.writeBufferCalls.length, 3);
  assert.deepEqual(Array.from(gpu.writeBufferCalls[2].bytes), [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48]);
  assert.equal(gpu.writeBufferCalls[2].buffer.destroyed, true);
  const cStats = proc._stagingHelper.getStats().writeCoalescer;
  assert.deepEqual({ packetsIn: cStats.packetsIn, flushesOut: cStats.flushesOut, mergedPackets: cStats.mergedPackets },
    { packetsIn: 8, flushesOut: 3, mergedPackets: 5 });
  proc.destroy();
});

test('wgpu_pass_stream_ops defers mid-frame readback flush when Present follows, and still flushes on drain-to-empty', async () => {
  const gpu = createFullMockWebGpu({ rejectSab: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  const guestMem = new SharedArrayBuffer(8192);
  proc.attachGuestMemory(guestMem);

  const srcBuf = gpu.device.createBuffer({ size: 64, usage: BUF_USAGE.COPY_SRC });
  srcBuf.contents.set([0xde, 0xad, 0xbe, 0xef], 0);
  proc.buffers.set(7, srcBuf);

  // 1) Multi-batch executeCommandBatches: Present in batch 1 avoids mid-frame split after batch 0.
  const batch0 = concatPackets([
    makeDrawPkt(3, 1),
    makeReadbackBufferPkt({ seq: 1, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 128, doneAddr: 64 }),
  ]);
  const batch1 = concatPackets([makeDrawPkt(6, 1), encodePacket(OPCODES.PRESENT)]);
  assert.equal(proc.executeCommandBatches([batch0, batch1]).presents, 1);
  // #2419: the blocking read-back's copy ends its own chunk inside the Present replay (2 submits).
  assert.equal(gpu.getSubmitCount(), 2);
  assert.equal(proc._earlyReadbackFlushes || 0, 0);
  gpu.resolveMaps();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([...new Uint8Array(guestMem, 128, 4)], [0xde, 0xad, 0xbe, 0xef]);

  // 2a) Time-sliced drainRing with NON-BLOCKING readback (flags=1): rides across slicer yield to Present.
  const ring = GpuRingBuffer.create(8192);
  proc.attachRing(ring);
  proc._drainIntoOpts = { maxPackets: 2, reuseResult: true };
  let expiredOnce = false;
  proc._drainSlicer = { expired() { if (!expiredOnce) { expiredOnce = true; return true; } return false; } };
  assert.equal(ring.writeBytes(concatPackets([
    makeDrawPkt(3, 1),
    makeReadbackBufferPkt({ seq: 2, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 256, doneAddr: 64, flags: 1 }),
    makeDrawPkt(9, 1),
    encodePacket(OPCODES.PRESENT),
  ])), true);

  const slice1 = proc.drainRing({ useDrainInto: true });
  assert.equal(slice1.presents, 0);
  assert.equal(gpu.getSubmitCount(), 2, 'non-blocking readback rides across slicer yield without early submit');
  assert.equal(proc._readbackFlushWanted, false);

  const slice2 = proc.drainRing({ useDrainInto: true });
  assert.equal(slice2.presents, 1);
  assert.equal(gpu.getSubmitCount(), 3, 'Present submits deferred non-blocking readback + frame together');
  assert.equal(proc._earlyReadbackFlushes || 0, 0);
  gpu.resolveMaps();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([...new Uint8Array(guestMem, 256, 4)], [0xde, 0xad, 0xbe, 0xef]);

  // 2b) Time-sliced drainRing with BLOCKING readback (flags=0): flushes immediately on slicer yield so fence never stalls.
  expiredOnce = false;
  assert.equal(ring.writeBytes(concatPackets([
    makeDrawPkt(3, 1),
    makeReadbackBufferPkt({ seq: 3, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 320, doneAddr: 64, flags: 0 }),
    makeDrawPkt(9, 1),
    encodePacket(OPCODES.PRESENT),
  ])), true);
  const blkSlice1 = proc.drainRing({ useDrainInto: true });
  assert.equal(blkSlice1.presents, 0);
  assert.equal(gpu.getSubmitCount(), 4, 'blocking readback flushes immediately when slicer yields');
  assert.equal(proc._earlyReadbackFlushes, 1);
  assert.equal(proc._readbackFlushWanted, false);
  const blkSlice2 = proc.drainRing({ useDrainInto: true });
  assert.equal(blkSlice2.presents, 1);
  assert.equal(gpu.getSubmitCount(), 5);
  gpu.resolveMaps();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([...new Uint8Array(guestMem, 320, 4)], [0xde, 0xad, 0xbe, 0xef]);

  // 3) Loading-screen drain-to-empty (0 Presents): flushes immediately so guest never hangs.
  proc._drainSlicer = null;
  assert.equal(ring.writeBytes(makeReadbackBufferPkt({ seq: 4, bufferId: 7, srcOffset: 0, size: 4, dstAddr: 384, doneAddr: 64 })), true);
  assert.equal(proc.drainRing({ useDrainInto: true }).presents, 0);
  assert.equal(gpu.getSubmitCount(), 6);
  assert.equal(proc._earlyReadbackFlushes, 2);
  assert.equal(proc._readbackFlushWanted, false);
  gpu.resolveMaps();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([...new Uint8Array(guestMem, 384, 4)], [0xde, 0xad, 0xbe, 0xef]);
  assert.equal(Atomics.load(new Uint32Array(guestMem, 64, 1), 0), 4);

  proc.destroy();
  ring.destroy();
});
