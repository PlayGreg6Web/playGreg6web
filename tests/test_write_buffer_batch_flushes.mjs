// #2419: Worker WriteBufferBatchRing multi-run coalescing & premature-flush elimination tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  WriteBufferBatchRing,
  createWriteBufferBatchRing,
  DEFAULT_WORKER_SLOT_COUNT,
  DEFAULT_WORKER_MAX_RUNS_PER_BUFFER,
} = require('../web/workers/write_buffer_batch_ring.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');

const OPCODE_COPY_BUFFER = 57;
const OPCODE_SUBMIT_SPLIT = 58;
const OPCODE_COPY_TEXTURE = 62;
const OPCODE_CLEAR_TEXTURE = 63;
const BUF_USAGE = { COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40, STORAGE: 0x80 };
const TEX_USAGE = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };

function createMockBuffer(id, size, fillByte = 0xee) {
  const contents = new Uint8Array(size).fill(fillByte);
  return {
    id, size, contents, destroyed: false,
    destroy() { this.destroyed = true; },
  };
}

function createModern5ArgQueue({ rejectSab = false } = {}) {
  const calls = [];
  const texCalls = [];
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
    writeTexture(dst, data, layout, size) {
      texCalls.push({ dst, byteLen: data.byteLength, layout, size });
    },
  };
  return { queue, calls, texCalls };
}

function encodePacket(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes = payload instanceof Uint8Array
    ? payload
    : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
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

function makeCopyBufferPkt(dstId, srcId, dstOff, srcOff, size) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, dstId, true); dv.setUint32(4, srcId, true);
  dv.setBigUint64(8, BigInt(dstOff), true);
  dv.setBigUint64(16, BigInt(srcOff), true);
  dv.setBigUint64(24, BigInt(size), true);
  return encodePacket(OPCODE_COPY_BUFFER, p);
}

function makeCreateTexturePkt(id, width, height, format = 1, usage = TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST | TEX_USAGE.TEXTURE_BINDING) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, 1, true); // depthOrArrayLayers
  dv.setUint32(16, 1, true); // mipLevelCount
  dv.setUint32(20, format, true); // rgba8unorm
  dv.setUint32(24, usage, true);
  dv.setUint32(28, 1, true); // 2d
  return encodePacket(OPCODES.CREATE_TEXTURE, p);
}

function makeWriteTexturePkt(texId, width, height, bytes) {
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const p = new Uint8Array(48 + src.byteLength);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, texId, true);
  dv.setUint32(4, 0, true); // mipLevel
  dv.setUint32(8, 0, true); dv.setUint32(12, 0, true); dv.setUint32(16, 0, true); // origin
  dv.setUint32(20, width, true); dv.setUint32(24, height, true); dv.setUint32(28, 1, true);
  dv.setUint32(32, width * 4, true); // bytesPerRow
  dv.setUint32(36, height, true); // rowsPerImage
  dv.setUint32(40, src.byteLength, true);
  p.set(src, 48);
  return encodePacket(OPCODES.WRITE_TEXTURE, p);
}

function makeCopyTexturePkt(dstTexId, srcTexId, width, height) {
  const p = new Uint8Array(56);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, dstTexId, true);
  dv.setUint32(4, srcTexId, true);
  dv.setUint32(44, width, true);
  dv.setUint32(48, height, true);
  dv.setUint32(52, 1, true);
  return encodePacket(OPCODE_COPY_TEXTURE, p);
}

function makeClearTexturePkt(texId) {
  const p = new Uint8Array(8);
  new DataView(p.buffer).setUint32(0, texId, true);
  return encodePacket(OPCODE_CLEAR_TEXTURE, p);
}

function makeCreateBindGroupLayoutPkt(id) {
  const p = new Uint8Array(48);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, 1, true);
  dv.setUint32(24, 0, true); dv.setUint32(28, 7, true); dv.setUint32(32, 0, true); dv.setUint32(36, 0, true);
  return encodePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function makeCreatePipelineLayoutPkt(id, bglIds) {
  const p = new Uint8Array(16 + bglIds.length * 4);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) dv.setUint32(16 + i * 4, bglIds[i], true);
  return encodePacket(V2_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}

function makeCreateSampler2Pkt(id) {
  const p = new Uint8Array(40);
  new DataView(p.buffer).setUint32(0, id, true);
  return encodePacket(V2_OPCODES.CREATE_SAMPLER2, p);
}

function makeCreateShaderPkt(id, wgsl) {
  const enc = new TextEncoder().encode(wgsl);
  const p = new Uint8Array(16 + enc.byteLength);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, 2, true); // compute stage
  dv.setUint32(8, enc.byteLength, true);
  p.set(enc, 16);
  return encodePacket(OPCODES.CREATE_SHADER_MODULE, p);
}

function makeCreateComputePipeline2Pkt(id, shaderId, layoutId) {
  const p = new Uint8Array(32);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, shaderId, true);
  dv.setUint32(8, layoutId, true);
  return encodePacket(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function makeCreateRenderPipeline2Pkt(id, vsId, fsId, layoutId) {
  const p = new Uint8Array(24 + 376);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, layoutId, true);
  return encodePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}

function makeReadbackBufferPkt({ seq, bufferId, srcOffset, size, dstAddr, doneAddr, flags = 0 }) {
  const p = new Uint8Array(40);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, seq, true); dv.setUint32(4, bufferId, true);
  dv.setBigUint64(8, BigInt(srcOffset), true); dv.setBigUint64(16, BigInt(size), true);
  dv.setBigUint64(24, BigInt(dstAddr), true); dv.setBigUint64(32, BigInt(doneAddr), true);
  return encodePacket(OPCODES.READBACK_BUFFER, p, flags);
}

function createFullMockWebGpu({ rejectSab = false } = {}) {
  const ops = [];
  const pendingMaps = [];
  const { queue, calls: writeBufferCalls, texCalls } = createModern5ArgQueue({ rejectSab });
  let submitCount = 0;
  queue.submit = () => { submitCount += 1; ops.push({ op: 'submit', submitCount }); };
  let nextHandle = 1;
  const device = {
    createBuffer(desc) {
      const b = createMockBuffer(nextHandle++, desc.size, 0);
      b.usage = desc.usage;
      b.mapAsync = () => new Promise((resolve) => pendingMaps.push(() => resolve()));
      b.getMappedRange = () => b.contents.slice().buffer;
      b.unmap = () => {};
      const origDestroy = b.destroy.bind(b);
      b.destroy = () => { ops.push({ op: 'destroyBuffer', handle: b.id }); origDestroy(); };
      return b;
    },
    createTexture(desc) {
      const t = {
        id: nextHandle++, width: desc.size.width, height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        format: desc.format, usage: desc.usage, dimension: desc.dimension || '2d',
        destroyed: false,
        createView() { return { texId: t.id }; },
        destroy() { this.destroyed = true; },
      };
      return t;
    },
    createSampler(desc) { return { kind: 'Sampler', handle: nextHandle++, desc }; },
    createShaderModule(desc) { return { kind: 'Shader', handle: nextHandle++, desc }; },
    createBindGroupLayout(desc) { return { kind: 'BGL', handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { kind: 'PL', handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { kind: 'BG', handle: nextHandle++, desc }; },
    createComputePipeline(desc) { return { kind: 'CP', handle: nextHandle++, desc }; },
    createRenderPipeline(desc) { return { kind: 'RP', handle: nextHandle++, desc }; },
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
        copyBufferToTexture(src, dst, size) {
          ops.push({ op: 'copyBufferToTexture', texId: dst.texture.id, size });
        },
        copyTextureToTexture(src, dst, size) {
          ops.push({ op: 'copyTextureToTexture', srcTexId: src.texture.id, dstTexId: dst.texture.id, size });
        },
        finish() { return { kind: 'GPUCommandBuffer' }; },
      };
    },
    queue,
  };
  const ctx = { getCurrentTexture: () => ({ width: 1280, height: 720, createView: () => ({ view: true }) }) };
  return {
    device, ctx, ops, writeBufferCalls, texCalls,
    getSubmitCount: () => submitCount,
    resolveMaps: () => pendingMaps.splice(0).forEach((fn) => fn()),
  };
}

test('WriteBufferBatchRing multi-run per buffer holds disjoint runs, coalesces each, and bridges losslessly', () => {
  const { queue, calls } = createModern5ArgQueue();
  const bufA = createMockBuffer(1, 512, 0xaa);
  const bufB = createMockBuffer(2, 512, 0xbb);
  const ring = createWriteBufferBatchRing({ slotCount: 8, maxRunsPerBuffer: 8, slotCapacityBytes: 128 });

  // 3 disjoint sparse runs on the SAME buffer bufA + 1 run on bufB -> ZERO flushes!
  ring.enqueue(queue, bufA, 64, new Uint8Array(8).fill(0x22), 0, 8, 1);  // run mid [64..72)
  ring.enqueue(queue, bufA, 0, new Uint8Array(8).fill(0x11), 0, 8, 1);   // run left [0..8)
  ring.enqueue(queue, bufB, 16, new Uint8Array(8).fill(0x99), 0, 8, 2);  // unrelated bufB
  ring.enqueue(queue, bufA, 128, new Uint8Array(8).fill(0x33), 0, 8, 1); // run far [128..136)
  assert.equal(calls.length, 0, 'disjoint runs on same buffer must not flush each other');
  assert.equal(ring.activeSlotCount, 4);

  // Append contiguously to run left [8..16) and prepend to run mid [56..64) -> still 0 flushes!
  ring.enqueue(queue, bufA, 8, new Uint8Array(8).fill(0x12), 0, 8, 1);
  ring.enqueue(queue, bufA, 56, new Uint8Array(8).fill(0x21), 0, 8, 1);
  assert.equal(calls.length, 0);
  assert.equal(ring.activeSlotCount, 4);

  // Bridge write [12..60) overlaps BOTH run left [0..16) and run mid [56..72) -> coalesces into 1 slot!
  // Note: run mid [56..72) was allocated in slot 0 BEFORE run left [0..16) in slot 1 (tests non-leftmost dstSlot shift!).
  const bridge = new Uint8Array(48).fill(0x77);
  ring.enqueue(queue, bufA, 12, bridge, 0, 48, 1);
  assert.equal(calls.length, 0, 'bridge coalescing merges 2 slots in-place without flushing');
  assert.equal(ring.activeSlotCount, 3, '4 slots -> 3 slots after bridging 2 runs into 1');
  assert.equal(ring.bridgeMerges, 1);

  // Targeted flushBuffer(bufA) flushes BOTH remaining runs of bufA in chronological order, leaving bufB pending!
  assert.equal(ring.flushBuffer(bufA), 2);
  assert.equal(calls.length, 2);
  assert.equal(ring.activeSlotCount, 1, 'bufB remains buffered');
  // Chronological order: [128..136) was touched at gen=4, bridged [0..72) at gen=7 -> [128..136) first, [0..72) second.
  assert.equal(calls[0].dstOffset, 128);
  assert.equal(calls[0].byteLen, 8);
  assert.equal(calls[1].dstOffset, 0);
  assert.equal(calls[1].byteLen, 72);

  // Exact last-writer-wins byte verification on bridged run [0..72) and gap [72..128) untouched!
  assert.deepEqual(bufA.contents.subarray(0, 8), new Uint8Array(8).fill(0x11));
  assert.deepEqual(bufA.contents.subarray(8, 12), new Uint8Array(4).fill(0x12));
  assert.deepEqual(bufA.contents.subarray(12, 60), new Uint8Array(48).fill(0x77));
  assert.deepEqual(bufA.contents.subarray(60, 64), new Uint8Array(4).fill(0x21));
  assert.deepEqual(bufA.contents.subarray(64, 72), new Uint8Array(8).fill(0x22));
  assert.deepEqual(bufA.contents.subarray(72, 128), new Uint8Array(56).fill(0xaa));
  assert.deepEqual(bufA.contents.subarray(128, 136), new Uint8Array(8).fill(0x33));

  assert.equal(ring.flush(), 1);
  assert.deepEqual(bufB.contents.subarray(16, 24), new Uint8Array(8).fill(0x99));
});

test('WriteBufferBatchRing bridge overflow & oversized write preserve exact chronological write-after-write order', () => {
  const { queue, calls } = createModern5ArgQueue();
  const buf = createMockBuffer(1, 512, 0x00);
  const other = createMockBuffer(2, 128, 0xee);
  const ring = new WriteBufferBatchRing({ slotCount: 8, multiRunPerBuffer: true, slotCapacityBytes: 64 });

  // Hold an unrelated buffer plus 2 runs whose bridge union [0..80) exceeds 64B slotCapacity.
  ring.enqueue(queue, other, 0, new Uint8Array(4).fill(0xee), 0, 4, 2);
  ring.enqueue(queue, buf, 0, new Uint8Array(32).fill(0x11), 0, 32, 1);   // [0..32)
  ring.enqueue(queue, buf, 48, new Uint8Array(32).fill(0x22), 0, 32, 1);  // [48..80)
  assert.equal(calls.length, 0);

  // Overlapping bridge [16..64) cannot merge (80B > 64B cap): MUST flush [0..32) and [48..80) BEFORE [16..64)!
  ring.enqueue(queue, buf, 16, new Uint8Array(48).fill(0x55), 0, 48, 1);
  assert.equal(calls.length, 2, 'both earlier overlapping runs flushed before new write');
  assert.equal(calls[0].dstOffset, 0);
  assert.equal(calls[1].dstOffset, 48);
  assert.equal(ring.activeSlotCount, 2, 'other + new [16..64) buffered');

  // Add a 2nd run on buf [128..136), then an oversized 80B write on buf [16..96) -> flushes ALL buf runs first!
  ring.enqueue(queue, buf, 128, new Uint8Array(8).fill(0x66), 0, 8, 1);
  const big = new Uint8Array(80);
  for (let i = 0; i < 80; i += 1) big[i] = (i + 1) & 0xff;
  ring.enqueue(queue, buf, 16, big, 0, 80, 1);
  assert.equal(calls.length, 6, '2 prior + 2 flushed buf runs + 2 oversized chunks');
  assert.equal(ring.activeSlotCount, 1, 'unrelated buffer stays buffered across oversized write');
  assert.deepEqual(buf.contents.subarray(0, 16), new Uint8Array(16).fill(0x11));
  assert.deepEqual(buf.contents.subarray(16, 96), big);
  assert.deepEqual(buf.contents.subarray(128, 136), new Uint8Array(8).fill(0x66));

  // Verify shouldCoalesce finds contiguous extension on 2nd run of same buffer when > maxNewWriteBytes.
  const ring2 = new WriteBufferBatchRing({ slotCount: 4, maxRunsPerBuffer: 4, slotCapacityBytes: 256, maxNewWriteBytes: 32 });
  ring2.enqueue(queue, buf, 0, new Uint8Array(16).fill(1), 0, 16, 1);
  ring2.enqueue(queue, buf, 128, new Uint8Array(16).fill(2), 0, 16, 1);
  assert.equal(ring2.shouldCoalesce(buf, 144, 64), true, 'matches 2nd run [128..144) + 64B <= 256B');
  assert.equal(ring2.shouldCoalesce(buf, 200, 64), false, 'disjoint > maxNewWriteBytes returns false');
  assert.equal(ring.flush(), 1);
});

test('OPCODE_COPY_BUFFER does not flush params_ring mid-stream; ro_pack writes coalesce into 1 IPC before Present', () => {
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });

  proc.executeCommandBuffer(concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.UNIFORM, 4096), // params_ring
    makeCreateBufferPkt(2, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.STORAGE, 4096), // ro_pack dst
  ], true));
  gpu.writeBufferCalls.length = 0;

  // Classic ro_pack pattern: 4 consecutive (WriteBuffer params_ring + CopyBuffer dst<-params_ring) pairs -> Present!
  const pkts = [];
  for (let i = 0; i < 4; i += 1) {
    pkts.push(makeWriteBufferPkt(1, i * 64, new Uint8Array(64).fill(0x40 + i)));
    pkts.push(makeCopyBufferPkt(2, 1, i * 64, i * 64, 64));
  }
  pkts.push(encodePacket(OPCODES.PRESENT));
  proc.executeCommandBuffer(concatPackets(pkts, true));

  assert.equal(gpu.writeBufferCalls.length, 1, 'all 4 params_ring writes across CopyBuffers coalesce into 1 queue.writeBuffer');
  assert.equal(gpu.writeBufferCalls[0].byteLen, 256);
  const dstBuf = proc.buffers.get(2);
  for (let i = 0; i < 4; i += 1) {
    assert.deepEqual(dstBuf.contents.subarray(i * 64, (i + 1) * 64), new Uint8Array(64).fill(0x40 + i));
  }
  proc.destroy();
});

test('WRITE_TEXTURE, COPY_TEXTURE, CLEAR_TEXTURE, and v2 create opcodes do not prematurely flush WriteBufferBatchRing', () => {
  const gpu = createFullMockWebGpu({ rejectSab: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
    enableRtPool: false, enableResourceReplay: false,
  });
  installRenderStatePackets(proc);

  proc.executeCommandBuffer(concatPackets([
    makeCreateBufferPkt(1, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 4096),
    makeCreateTexturePkt(10, 4, 4),
    makeCreateTexturePkt(11, 4, 4),
    makeCreateShaderPkt(50, '@compute @workgroup_size(1) fn main() {}'),
  ], true));
  gpu.writeBufferCalls.length = 0;
  gpu.texCalls.length = 0;

  // Interleave contiguous writes to buffer 1 with ALL formerly-flushing texture & v2 create opcodes!
  const stream = concatPackets([
    makeWriteBufferPkt(1, 0, new Uint8Array(16).fill(0x11)),
    makeWriteTexturePkt(10, 4, 4, new Uint8Array(4 * 4 * 4).fill(0xaa)),
    makeWriteBufferPkt(1, 16, new Uint8Array(16).fill(0x12)),
    makeCopyTexturePkt(11, 10, 4, 4),
    makeWriteBufferPkt(1, 32, new Uint8Array(16).fill(0x13)),
    makeClearTexturePkt(11),
    makeWriteBufferPkt(1, 48, new Uint8Array(16).fill(0x14)),
    makeCreateBindGroupLayoutPkt(100),
    makeWriteBufferPkt(1, 64, new Uint8Array(16).fill(0x15)),
    makeCreatePipelineLayoutPkt(101, [100]),
    makeWriteBufferPkt(1, 80, new Uint8Array(16).fill(0x16)),
    makeCreateSampler2Pkt(102),
    makeWriteBufferPkt(1, 96, new Uint8Array(16).fill(0x17)),
    makeCreateComputePipeline2Pkt(103, 50, 101),
    makeWriteBufferPkt(1, 112, new Uint8Array(16).fill(0x18)),
    makeCreateRenderPipeline2Pkt(104, 50, 50, 101),
    makeWriteBufferPkt(1, 128, new Uint8Array(16).fill(0x19)),
    // Also a non-adjacent 2nd run on buffer 1 (verifying worker default multi-run-per-buffer = 16)!
    makeWriteBufferPkt(1, 512, new Uint8Array(16).fill(0x99)),
    encodePacket(OPCODES.PRESENT),
  ], true);

  proc.executeCommandBuffer(stream);

  assert.equal(gpu.writeBufferCalls.length, 2, '9 contiguous writes -> 1 call + 1 sparse run -> 1 call (zero premature flushes!)');
  assert.equal(gpu.writeBufferCalls[0].dstOffset, 0);
  assert.equal(gpu.writeBufferCalls[0].byteLen, 144);
  assert.equal(gpu.writeBufferCalls[1].dstOffset, 512);
  assert.equal(gpu.writeBufferCalls[1].byteLen, 16);
  assert.ok(gpu.texCalls.length >= 1, 'WRITE_TEXTURE still executed');

  const stats = proc._stagingHelper.getStats().writeCoalescer;
  assert.equal(stats.slotCount, DEFAULT_WORKER_SLOT_COUNT);
  assert.equal(stats.maxRunsPerBuffer, DEFAULT_WORKER_MAX_RUNS_PER_BUFFER);

  // Safety check: an unknown opcode in default: MUST still flush pending writes!
  gpu.writeBufferCalls.length = 0;
  proc.executeCommandBuffer(concatPackets([
    makeWriteBufferPkt(1, 0, new Uint8Array(8).fill(0xa1)),
    encodePacket(55, new Uint8Array(4)), // unknown opcode -> hits default:
    makeWriteBufferPkt(1, 8, new Uint8Array(8).fill(0xa2)),
    encodePacket(OPCODES.PRESENT),
  ], true));
  assert.equal(gpu.writeBufferCalls.length, 2, 'unknown opcode in default: still flushes conservatively');
  proc.destroy();
});

test('Time-sliced drainRing (drainInto & drainBatchZeroAlloc) and executeCommandBatches defer mid-frame flushes cleanly', async () => {
  for (const useDrainInto of [true, false]) {
    const gpu = createFullMockWebGpu({ rejectSab: false });
    const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      enableStagingPool: false, enableUniformRing: false, enablePassTimer: false,
      enableRtPool: false, enableResourceReplay: true,
    });
    const guestMem = new SharedArrayBuffer(4096);
    proc.attachGuestMemory(guestMem);

    const ring = GpuRingBuffer.create(65536);
    proc.attachRing(ring);
    proc._drainIntoOpts = { maxPackets: 2, reuseResult: true };
    proc._zeroAllocDrainOpts = { maxPackets: 2, reuseResult: true, directView: true };

    // Slice 1 processes CreateBuffer + WriteBuffer[0..16), yields via slicer; Slice 2 processes WriteBuffer[16..32) + Present.
    let expiredOnce = false;
    proc._drainSlicer = { expired() { if (!expiredOnce) { expiredOnce = true; return true; } return false; } };
    ring.writeBytes(concatPackets([
      makeCreateBufferPkt(1, BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST | BUF_USAGE.UNIFORM, 1024),
      makeWriteBufferPkt(1, 0, new Uint8Array(16).fill(0x31)),
      makeWriteBufferPkt(1, 16, new Uint8Array(16).fill(0x32)),
      encodePacket(OPCODES.PRESENT),
    ], false));

    const s1 = proc.drainRing({ useDrainInto });
    assert.equal(s1.presents, 0);
    assert.equal(gpu.writeBufferCalls.length, 0, `useDrainInto=${useDrainInto}: slice yield with unread bytes defers flush`);

    const s2 = proc.drainRing({ useDrainInto });
    assert.equal(s2.presents, 1);
    assert.equal(gpu.writeBufferCalls.length, 1, `useDrainInto=${useDrainInto}: writes across slicer yield coalesce into 1 IPC`);
    assert.equal(gpu.writeBufferCalls[0].byteLen, 32);
    assert.deepEqual(proc.buffers.get(1).contents.subarray(0, 16), new Uint8Array(16).fill(0x31));
    assert.deepEqual(proc.buffers.get(1).contents.subarray(16, 32), new Uint8Array(16).fill(0x32));
    assert.deepEqual(proc.replayShadows.get(1).data.subarray(0, 16), new Uint8Array(16).fill(0x31));
    assert.deepEqual(proc.replayShadows.get(1).data.subarray(16, 32), new Uint8Array(16).fill(0x32));

    // Blocking readback at slicer yield MUST still flush coalesced writes before readback copy!
    gpu.writeBufferCalls.length = 0;
    expiredOnce = false;
    ring.writeBytes(concatPackets([
      makeWriteBufferPkt(1, 0, new Uint8Array([0xde, 0xad, 0xbe, 0xef])),
      makeReadbackBufferPkt({ seq: 1, bufferId: 1, srcOffset: 0, size: 4, dstAddr: 128, doneAddr: 64, flags: 0 }),
      makeWriteBufferPkt(1, 4, new Uint8Array([1, 2, 3, 4])),
      encodePacket(OPCODES.PRESENT),
    ], false));
    proc.drainRing({ useDrainInto });
    assert.equal(gpu.writeBufferCalls.length, 1, 'blocking readback flushed coalesced write before readback submit');
    gpu.resolveMaps();
    await new Promise((r) => setTimeout(r, 0));
    assert.deepEqual([...new Uint8Array(guestMem, 128, 4)], [0xde, 0xad, 0xbe, 0xef]);

    // Finish slice 2, then verify executeCommandBatches coalesces across batches!
    proc.drainRing({ useDrainInto });
    gpu.writeBufferCalls.length = 0;
    proc._drainSlicer = null;
    const b0 = concatPackets([makeWriteBufferPkt(1, 64, new Uint8Array(16).fill(0x51))], true);
    const b1 = concatPackets([makeWriteBufferPkt(1, 80, new Uint8Array(16).fill(0x52)), encodePacket(OPCODES.PRESENT)], true);
    proc.executeCommandBatches([b0, b1]);
    assert.equal(gpu.writeBufferCalls.length, 1, 'executeCommandBatches coalesces contiguous writes across batches');
    assert.equal(gpu.writeBufferCalls[0].dstOffset, 64);
    assert.equal(gpu.writeBufferCalls[0].byteLen, 32);

    proc.destroy();
    ring.destroy();
  }
});
