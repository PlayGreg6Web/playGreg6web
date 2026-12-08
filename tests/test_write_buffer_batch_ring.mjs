import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const RING_PATH = fileURLToPath(new URL('../web/workers/write_buffer_batch_ring.js', import.meta.url));
const {
  WriteBufferBatchRing,
  createWriteBufferBatchRing,
  DEFAULT_SLOT_COUNT,
  DEFAULT_SLOT_CAPACITY_BYTES,
  DEFAULT_MAX_NEW_WRITE_BYTES,
} = require('../web/workers/write_buffer_batch_ring.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const OPCODE_COPY_BUFFER = 57;
const OPCODE_SUBMIT_SPLIT = 58;
const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40, STORAGE: 0x80 };

function createMockBuffer(id, size, fillByte = 0xee) {
  const contents = new Uint8Array(size).fill(fillByte);
  return {
    id, size, contents, destroyed: false,
    destroy() { this.destroyed = true; },
  };
}

function createModern5ArgQueue({ rejectSab = false } = {}) {
  const calls = [];
  const queue = {
    _supportsWriteBufferRange: true,
    writeBuffer(buffer, dstOffset, data, dataOffset, size) {
      const isSab =
        typeof SharedArrayBuffer !== 'undefined' &&
        (data instanceof SharedArrayBuffer || (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer));
      if (rejectSab && isSab) {
        throw new TypeError('WebGPU: SharedArrayBuffer rejected in queue.writeBuffer');
      }
      const off = dataOffset !== undefined ? dataOffset : 0;
      const len = size !== undefined ? size : data.byteLength - off;
      assert.equal(dstOffset % 4, 0, 'dstOffset must be 4B aligned');
      assert.equal(len % 4, 0, 'size must be 4B aligned');
      const src = data instanceof Uint8Array
        ? data.subarray(off, off + len)
        : new Uint8Array(data.buffer, (data.byteOffset || 0) + off, len);
      const copy = src.slice();
      if (buffer && buffer.contents && dstOffset + len <= buffer.contents.byteLength) {
        buffer.contents.set(copy, dstOffset);
      }
      calls.push({ buffer, dstOffset, byteLen: len, isSab, bytes: copy });
    },
  };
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

function concatPackets(list, shared = true) {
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

function makeDrawIndexedPkt(ic = 6, inst = 1) {
  const p = new Uint8Array(20);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, ic, true); dv.setUint32(4, inst, true);
  return encodePacket(OPCODES.DRAW_INDEXED, p);
}

function makeDispatchPkt(x = 1, y = 1, z = 1) {
  const p = new Uint8Array(12);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, x, true); dv.setUint32(4, y, true); dv.setUint32(8, z, true);
  return encodePacket(OPCODES.DISPATCH_COMPUTE, p);
}

function makeCopyBufferPkt(dstId, srcId, dstOff, srcOff, size) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, dstId, true);
  dv.setUint32(4, srcId, true);
  dv.setBigUint64(8, BigInt(dstOff), true);
  dv.setBigUint64(16, BigInt(srcOff), true);
  dv.setBigUint64(24, BigInt(size), true);
  return encodePacket(OPCODE_COPY_BUFFER, p);
}

function makeBeginRenderPassPkt() {
  // 368-byte GpuBeginRenderPassPayload with swapchain color attachment 0 (textureId = 0xffffffff).
  const p = new Uint8Array(368);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, 1, true); // colorCount = 1
  dv.setUint32(16, 0xffffffff, true); // color[0].textureId = swapchain
  return encodePacket(V2_OPCODES.BEGIN_RENDER_PASS, p);
}

function makeCreateBindGroupLayoutPkt(id) {
  // 24-byte header + 1 x 24-byte buffer entry (binding 0, visibility all, type uniform buffer)
  const p = new Uint8Array(48);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, 1, true);
  dv.setUint32(24, 0, true); // binding
  dv.setUint32(28, 7, true); // visibility
  dv.setUint32(32, 0, true); // kind = buffer
  dv.setUint32(36, 0, true); // buffer type = uniform
  return encodePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function makeCreateBindGroup2Pkt(id, layoutId, bufId, size = 256) {
  // 16-byte header + 1 x 48-byte entry
  const p = new Uint8Array(64);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, 1, true);
  dv.setUint32(16, 0, true); // binding
  dv.setUint32(20, 0, true); // resourceType = BUFFER
  dv.setUint32(24, bufId, true);
  dv.setBigUint64(32, 0n, true); // offset
  dv.setBigUint64(40, BigInt(size), true); // size
  return encodePacket(V2_OPCODES.CREATE_BIND_GROUP2, p);
}

function makeSetBindGroup2Pkt(slot, bgId) {
  const p = new Uint8Array(16);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, slot, true);
  dv.setUint32(4, bgId, true);
  return encodePacket(V2_OPCODES.SET_BIND_GROUP2, p);
}

function createFullMockWebGpu({ rejectSab = false } = {}) {
  const ops = [];
  const { queue, calls: writeBufferCalls } = createModern5ArgQueue({ rejectSab });
  let submitCount = 0;
  queue.submit = () => { submitCount += 1; ops.push({ op: 'submit', submitCount }); };
  let nextHandle = 1;
  const device = {
    createBuffer(desc) {
      const b = createMockBuffer(nextHandle++, desc.size, 0);
      b.usage = desc.usage;
      const origDestroy = b.destroy.bind(b);
      b.destroy = () => { ops.push({ op: 'destroyBuffer', handle: b.id }); origDestroy(); };
      return b;
    },
    createBindGroupLayout(desc) { return { kind: 'BGL', handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { kind: 'BG', handle: nextHandle++, desc }; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          ops.push({ op: 'beginRenderPass' });
          return {
            setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
            draw(vc, ic) { ops.push({ op: 'draw', vc, ic }); },
            drawIndexed(ic, inst) { ops.push({ op: 'drawIndexed', ic, inst }); },
            end() { ops.push({ op: 'endRenderPass' }); },
          };
        },
        beginComputePass() {
          return {
            setPipeline() {}, setBindGroup() {},
            dispatchWorkgroups(x, y, z) { ops.push({ op: 'dispatch', x, y, z }); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ op: 'copyBufferToBuffer', srcHandle: src.id, dstHandle: dst.id, srcOff, dstOff, size });
          dst.contents.set(src.contents.subarray(srcOff, srcOff + size), dstOff);
        },
        finish() { return { kind: 'GPUCommandBuffer' }; },
      };
    },
    queue,
  };
  const ctx = { getCurrentTexture: () => ({ width: 1280, height: 720, createView: () => ({ view: true }) }) };
  return { device, ctx, ops, writeBufferCalls, getSubmitCount: () => submitCount };
}

test('UMD classic Web Worker export is idempotent across double-load', () => {
  const src = readFileSync(RING_PATH, 'utf8');
  const ctx = vm.createContext({ globalThis: null, Uint8Array, ArrayBuffer, SharedArrayBuffer, Object, Number, Math });
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.runInContext(src, ctx);
  const first = ctx.PlayGta6WriteBufferBatchRing;
  assert.ok(first && typeof first.WriteBufferBatchRing === 'function');
  assert.equal(first.DEFAULT_SLOT_COUNT, DEFAULT_SLOT_COUNT);
  assert.equal(first.DEFAULT_SLOT_CAPACITY_BYTES, DEFAULT_SLOT_CAPACITY_BYTES);
  assert.equal(first.DEFAULT_MAX_NEW_WRITE_BYTES, DEFAULT_MAX_NEW_WRITE_BYTES);
  vm.runInContext(src, ctx);
  assert.strictEqual(ctx.PlayGta6WriteBufferBatchRing, first);
});

test('WriteBufferBatchRing coalesces K=8 interleaved buffers concurrently and evicts strictly LRU on 9th', () => {
  const { queue, calls } = createModern5ArgQueue();
  const ring = createWriteBufferBatchRing({ slotCount: 8, slotCapacityBytes: 256 });
  const bufs = Array.from({ length: 9 }, (_, i) => createMockBuffer(i + 1, 256, 0xee));

  // Interleave 4 contiguous 16-byte writes across 8 distinct buffers = 32 packets -> 0 IPCs until flush!
  for (let round = 0; round < 4; round += 1) {
    for (let b = 0; b < 8; b += 1) {
      const data = new Uint8Array(16).fill((b + 1) * 10 + round);
      assert.equal(ring.enqueue(queue, bufs[b], round * 16, data, 0, 16, b + 1), true);
    }
  }
  assert.equal(calls.length, 0, 'all 8 interleaved buffers stay buffered without evicting each other');
  assert.equal(ring.activeSlotCount, 8);
  assert.equal(ring.pendingBytes, 8 * 64);

  // Touch buffer 0 so buffer 1 becomes the LRU victim.
  ring.enqueue(queue, bufs[0], 64, new Uint8Array(16).fill(0x99), 0, 16, 1);
  assert.equal(calls.length, 0);

  // Enqueue 9th buffer -> must evict ONLY buffer 1 (LRU), leaving the other 7 buffered!
  ring.enqueue(queue, bufs[8], 0, new Uint8Array(16).fill(0xaa), 0, 16, 9);
  assert.equal(calls.length, 1);
  assert.strictEqual(calls[0].buffer, bufs[1], 'LRU slot (buffer 1) evicted first');
  assert.equal(calls[0].byteLen, 64);
  assert.equal(ring.evictions, 1);

  // Targeted flushBuffer by numeric bufferId flushes ONLY buffer 3 (id=4).
  assert.equal(ring.flushBuffer(4), 1);
  assert.equal(calls.length, 2);
  assert.strictEqual(calls[1].buffer, bufs[3]);
  assert.equal(ring.activeSlotCount, 7);

  // Targeted flushBuffer by GPUBuffer object flushes ONLY buffer 5.
  assert.equal(ring.flushBuffer(bufs[5]), 1);
  assert.equal(calls.length, 3);
  assert.strictEqual(calls[2].buffer, bufs[5]);
  assert.equal(ring.activeSlotCount, 6);

  // Final flush emits the remaining 6 slots.
  assert.equal(ring.flush(), 6);
  assert.equal(calls.length, 9);
  assert.equal(ring.hasPending, false);

  for (let b = 0; b < 8; b += 1) {
    for (let round = 0; round < 4; round += 1) {
      const expected = new Uint8Array(16).fill((b + 1) * 10 + round);
      assert.deepEqual(bufs[b].contents.subarray(round * 16, (round + 1) * 16), expected);
    }
  }
  assert.deepEqual(bufs[0].contents.subarray(64, 80), new Uint8Array(16).fill(0x99));
  assert.deepEqual(bufs[8].contents.subarray(0, 16), new Uint8Array(16).fill(0xaa));
});

test('WriteBufferBatchRing handles exact-overlap, backward prepend, gap isolation, and oversized chunks losslessly', () => {
  const { queue, calls } = createModern5ArgQueue();
  const bufA = createMockBuffer(1, 256, 0x55);
  const bufB = createMockBuffer(2, 256, 0x66);
  const ring = new WriteBufferBatchRing({ slotCount: 4, slotCapacityBytes: 64 });

  // Buffer B stays untouched while buffer A tests interior overwrite, backward prepend, and gap flush.
  ring.enqueue(queue, bufB, 0, new Uint8Array([0xb1, 0xb2, 0xb3, 0xb4]), 0, 4, 2);

  ring.enqueue(queue, bufA, 16, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), 0, 12, 1);
  // Exact interior overwrite [20..24)
  ring.enqueue(queue, bufA, 20, new Uint8Array([0xe1, 0xe2, 0xe3, 0xe4]), 0, 4, 1);
  // Backward contiguous prepend [12..16)
  ring.enqueue(queue, bufA, 12, new Uint8Array([0xd1, 0xd2, 0xd3, 0xd4]), 0, 4, 1);
  assert.equal(calls.length, 0);

  // Non-contiguous gap [40..44) on bufA flushes ONLY bufA (bufB stays pending!), preserving [28..40) gap bytes.
  ring.enqueue(queue, bufA, 40, new Uint8Array([0xf1, 0xf2, 0xf3, 0xf4]), 0, 4, 1);
  assert.equal(calls.length, 1);
  assert.strictEqual(calls[0].buffer, bufA);
  assert.equal(calls[0].dstOffset, 12);
  assert.deepEqual(Array.from(calls[0].bytes), [
    0xd1, 0xd2, 0xd3, 0xd4, 1, 2, 3, 4, 0xe1, 0xe2, 0xe3, 0xe4, 9, 10, 11, 12,
  ]);
  assert.equal(ring.activeSlotCount, 2, 'bufB must remain buffered when bufA flushes on gap');

  // Oversized write (> 64B slot capacity) on bufA flushes bufA then chunks safely without disturbing bufB.
  const big = new Uint8Array(80);
  for (let i = 0; i < 80; i += 1) big[i] = i + 1;
  ring.enqueue(queue, bufA, 64, big, 0, 80, 1);
  assert.equal(calls.length, 4); // [40..44) + 64B chunk + 16B chunk
  assert.deepEqual(bufA.contents.subarray(64, 144), big);
  assert.deepEqual(Array.from(bufA.contents.subarray(28, 40)), new Array(12).fill(0x55));
  assert.equal(ring.activeSlotCount, 1, 'bufB still buffered');

  assert.equal(ring.flush(), 1);
  assert.deepEqual(Array.from(bufB.contents.subarray(0, 4)), [0xb1, 0xb2, 0xb3, 0xb4]);
});

test('Chrome SAB bypass fix + no premature flushes on DRAW/DISPATCH/CREATE_BUFFER/CREATE_BIND_GROUP2/RENDER_PASS', () => {
  // Modern Chrome queue: rejectSab = false (AllowSharedBufferSource supported!) + 5-arg writeBuffer.
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  installRenderStatePackets(proc);

  // Setup buffers 1, 2, 3 + BGL 100.
  proc.executeCommandBuffer(concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 65536),
    makeCreateBufferPkt(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 65536),
    makeCreateBufferPkt(3, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 65536),
    makeCreateBindGroupLayoutPkt(100),
  ], true));
  gpu.writeBufferCalls.length = 0;

  // Interleave 4 contiguous writes per buffer across buffers 1 & 2, separated by ALL formerly-flushing
  // hot opcodes (CREATE_BUFFER, DRAW, DRAW_INDEXED, DISPATCH_COMPUTE, CREATE_BIND_GROUP2,
  // SET_BIND_GROUP2, BEGIN_RENDER_PASS, END_RENDER_PASS) — ending in PRESENT!
  const stream = concatPackets([
    makeWriteBufferPkt(1, 0, new Uint8Array(64).fill(0x11)),
    makeCreateBufferPkt(4, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 256),
    makeWriteBufferPkt(2, 0, new Uint8Array(64).fill(0x21)),
    makeCreateBindGroup2Pkt(200, 100, 1, 256),
    makeBeginRenderPassPkt(),
    makeSetBindGroup2Pkt(0, 200),
    makeWriteBufferPkt(1, 64, new Uint8Array(64).fill(0x12)),
    makeDrawPkt(3, 1),
    makeWriteBufferPkt(2, 64, new Uint8Array(64).fill(0x22)),
    makeDrawIndexedPkt(6, 1),
    encodePacket(V2_OPCODES.END_RENDER_PASS),
    makeWriteBufferPkt(1, 128, new Uint8Array(64).fill(0x13)),
    makeDispatchPkt(1, 1, 1),
    makeWriteBufferPkt(2, 128, new Uint8Array(64).fill(0x23)),
    makeWriteBufferPkt(1, 192, new Uint8Array(64).fill(0x14)),
    makeWriteBufferPkt(2, 192, new Uint8Array(64).fill(0x24)),
    // Destroy buffer 4 (unrelated to buffers 1 & 2!) must NOT flush buffers 1 & 2!
    makeDestroyPkt(4),
    // Large >16 KiB non-contiguous SAB write to buffer 3 uses direct zero-copy SAB path!
    makeWriteBufferPkt(3, 0, new Uint8Array(20480).fill(0x33)),
    encodePacket(OPCODES.PRESENT),
  ], true);

  proc.executeCommandBuffer(stream);

  // Expected writeBuffer calls:
  // 1) Direct zero-copy SAB 20 KiB write to buffer 3 (isSab === true)
  // 2) Coalesced 256B write to buffer 1 at PRESENT
  // 3) Coalesced 256B write to buffer 2 at PRESENT
  // Total = 3 calls instead of 9!
  assert.equal(gpu.writeBufferCalls.length, 3, `expected 3 writeBuffer IPCs (1 direct >16KiB + 2 coalesced), got ${gpu.writeBufferCalls.length}`);
  const buf1 = proc.buffers.get(1);
  const buf2 = proc.buffers.get(2);
  const buf3 = proc.buffers.get(3);
  const call1 = gpu.writeBufferCalls.find((c) => c.buffer === buf1);
  const call2 = gpu.writeBufferCalls.find((c) => c.buffer === buf2);
  const call3 = gpu.writeBufferCalls.find((c) => c.buffer === buf3);
  assert.ok(call1 && call1.byteLen === 256 && call1.isSab === false);
  assert.ok(call2 && call2.byteLen === 256 && call2.isSab === false);
  assert.ok(call3 && call3.byteLen === 20480 && call3.isSab === true, '>16 KiB non-extending SAB write uses zero-copy direct SAB');
  assert.deepEqual(buf1.contents.subarray(0, 64), new Uint8Array(64).fill(0x11));
  assert.deepEqual(buf1.contents.subarray(64, 128), new Uint8Array(64).fill(0x12));
  assert.deepEqual(buf1.contents.subarray(128, 192), new Uint8Array(64).fill(0x13));
  assert.deepEqual(buf1.contents.subarray(192, 256), new Uint8Array(64).fill(0x14));
  assert.deepEqual(buf2.contents.subarray(0, 64), new Uint8Array(64).fill(0x21));
  assert.deepEqual(buf2.contents.subarray(192, 256), new Uint8Array(64).fill(0x24));
  assert.deepEqual(buf3.contents.subarray(0, 20480), new Uint8Array(20480).fill(0x33));

  const stats = proc._stagingHelper.getStats().writeCoalescer;
  assert.equal(stats.packetsIn, 8);
  assert.equal(stats.mergedPackets, 6);
  assert.equal(stats.flushesOut, 2);
  proc.destroy();
});

test('Targeted flush safety: DestroyResource(id), CopyBuffer, and SubmitSplit preserve exact ordering', () => {
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });

  proc.executeCommandBuffer(concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.STORAGE, 256),
    makeCreateBufferPkt(2, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.STORAGE, 256),
    makeCreateBufferPkt(3, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.STORAGE, 256),
    makeCreateBufferPkt(4, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.STORAGE, 256),
  ], true));
  gpu.writeBufferCalls.length = 0;

  // Write to 1, 2, 3, 4 -> CopyBuffer(dst=2, src=1) flushes ONLY 1 & 2 (3 & 4 keep coalescing!)
  // -> DestroyResource(4) flushes ONLY 4 BEFORE destroy (3 keeps coalescing!)
  // -> Contiguous write to 3 merges into slot 3 -> SubmitSplit flushes 3 & executes CopyBuffer -> DestroyResource(1) -> Present
  proc.executeCommandBuffer(concatPackets([
    makeWriteBufferPkt(1, 0, [1, 2, 3, 4]),
    makeWriteBufferPkt(2, 0, [5, 6, 7, 8]),
    makeWriteBufferPkt(3, 0, [9, 10, 11, 12]),
    makeWriteBufferPkt(4, 0, [21, 22, 23, 24]),
    makeCopyBufferPkt(2, 1, 16, 0, 4),
    makeDestroyPkt(4),
    makeWriteBufferPkt(3, 4, [13, 14, 15, 16]),
    encodePacket(OPCODE_SUBMIT_SPLIT),
    makeDestroyPkt(1),
    encodePacket(OPCODES.PRESENT),
  ], true));

  const buf2 = proc.buffers.get(2);
  const buf3 = proc.buffers.get(3);
  assert.equal(gpu.writeBufferCalls.length, 4, 'buf1 & buf2 at CopyBuffer, buf4 at DestroyResource(4), buf3 coalesced across both into 1 call at SubmitSplit');
  const call3 = gpu.writeBufferCalls.find((c) => c.buffer === buf3);
  assert.deepEqual(Array.from(call3.bytes), [9, 10, 11, 12, 13, 14, 15, 16]);
  assert.deepEqual(Array.from(buf2.contents.subarray(16, 20)), [1, 2, 3, 4], 'CopyBuffer saw flushed bytes from buf1');
  assert.equal(proc.buffers.has(4), false);
  assert.equal(proc.buffers.has(1), false);
  proc.destroy();
});

test('Coalesced shadow-buffer mirroring cuts shadow writes and survives mid-batch device loss & buffer recreation', () => {
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: true,
  });

  // Spy on replayShadows.recordWriteView call count to verify coalesced shadowing.
  let shadowWriteCalls = 0;
  const origRecordWriteView = proc.replayShadows.recordWriteView.bind(proc.replayShadows);
  proc.replayShadows.recordWriteView = function (...args) {
    shadowWriteCalls += 1;
    return origRecordWriteView(...args);
  };

  const pkts = [
    makeCreateBufferPkt(10, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 1024),
    makeCreateBufferPkt(20, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 1024),
  ];
  for (let i = 0; i < 16; i += 1) {
    pkts.push(makeWriteBufferPkt(10, i * 64, new Uint8Array(64).fill((i + 1) & 0xff)));
    pkts.push(makeWriteBufferPkt(20, i * 64, new Uint8Array(64).fill((0x80 + i) & 0xff)));
  }
  pkts.push(encodePacket(OPCODES.PRESENT));

  proc.executeCommandBuffer(concatPackets(pkts, true));

  assert.equal(shadowWriteCalls, 2, '32 raw WriteBuffer packets mirrored into replayShadows in only 2 coalesced calls');
  const s10 = proc.replayShadows.get(10);
  const s20 = proc.replayShadows.get(20);
  assert.ok(s10 && s20);
  for (let i = 0; i < 16; i += 1) {
    assert.deepEqual(s10.data.subarray(i * 64, (i + 1) * 64), new Uint8Array(64).fill((i + 1) & 0xff));
    assert.deepEqual(s20.data.subarray(i * 64, (i + 1) * 64), new Uint8Array(64).fill((0x80 + i) & 0xff));
  }
  const cStats = proc._stagingHelper.getStats().writeCoalescer;
  assert.equal(cStats.shadowFlushes, 2);
  assert.equal(cStats.shadowMergedPackets, 30);

  // Recreating buffer 10 mid-stream after buffered writes MUST flush/drop old shadow and never leak old bytes!
  proc.executeCommandBuffer(concatPackets([
    makeWriteBufferPkt(10, 0, new Uint8Array(16).fill(0xee)),
    makeCreateBufferPkt(10, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 256),
    makeWriteBufferPkt(10, 0, new Uint8Array(8).fill(0x42)),
  ], true));
  const recreatedShadow = proc.replayShadows.get(10);
  assert.equal(recreatedShadow.data.byteLength, 256);
  assert.deepEqual(Array.from(recreatedShadow.data.subarray(0, 16)), [
    0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42,
    0, 0, 0, 0, 0, 0, 0, 0,
  ]);

  // Mid-batch device loss: enqueue directly into batch ring with shadowHost, then trigger resetForDeviceLoss()
  // BEFORE flush -> flushShadowsOnly() must preserve the coalesced bytes in replayShadows!
  const buf20 = proc.buffers.get(20);
  const batchRing = proc._stagingHelper._getWriteCoalescer();
  batchRing.enqueue(gpu.device.queue, buf20, 0, new Uint8Array(16).fill(0xab), 0, 16, 20, proc);
  assert.equal(batchRing.hasPending, true);
  proc._stagingHelper.resetForDeviceLoss();
  assert.equal(batchRing.hasPending, false);
  assert.deepEqual(proc.replayShadows.get(20).data.subarray(0, 16), new Uint8Array(16).fill(0xab));

  proc.destroy();
});

test('drainRing (drainInto SAB ring) coalesces interleaved writes across packets and flushes cleanly at drain end', () => {
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: true,
  });
  const ring = GpuRingBuffer.create(65536);
  proc.attachRing(ring);

  ring.writeBytes(concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 1024),
    makeCreateBufferPkt(2, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 1024),
    makeWriteBufferPkt(1, 0, [1, 2, 3, 4]),
    makeWriteBufferPkt(2, 0, [10, 20, 30, 40]),
    makeWriteBufferPkt(1, 4, [5, 6, 7, 8]),
    makeWriteBufferPkt(2, 4, [50, 60, 70, 80]),
    makeDrawPkt(3, 1),
    makeWriteBufferPkt(1, 8, [9, 10, 11, 12]),
    makeWriteBufferPkt(2, 8, [90, 100, 110, 120]),
  ], false));

  const res = proc.drainRing({ useDrainInto: true });
  assert.equal(res.presents, 0);
  assert.equal(gpu.writeBufferCalls.length, 2, '6 interleaved SAB ring writes across 2 buffers + Draw -> 2 writeBuffer calls at drain end');
  assert.deepEqual(Array.from(proc.buffers.get(1).contents.subarray(0, 12)), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  assert.deepEqual(Array.from(proc.buffers.get(2).contents.subarray(0, 12)), [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
  assert.deepEqual(Array.from(proc.replayShadows.get(1).data.subarray(0, 12)), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  assert.deepEqual(Array.from(proc.replayShadows.get(2).data.subarray(0, 12)), [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);

  proc.destroy();
  ring.destroy();
});
