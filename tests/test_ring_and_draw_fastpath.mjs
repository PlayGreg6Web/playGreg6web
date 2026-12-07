import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const require = createRequire(import.meta.url);
const { GpuRingBuffer, GPU_PACKET_HEADER_BYTES } = require('../web/workers/gpu_ring.js');
const { BindGroupCache } = require('../web/workers/bind_group_cache.js');
const DrawPassStateMod = require('../web/workers/draw_pass_state.js');
const { DrawExecutor } = require('../web/workers/draw_executor.js');
const IndirectDrawMod = require('../web/workers/indirect_draw.js');
const IndirectCodecMod = require('../web/workers/indirect_command_codec.js');

const {
  BUFFER_USAGE,
  INDIRECT_KIND,
  IndirectArgsBuffer,
  encodeIndirectDraw,
  encodeIndirectDrawIndexed,
  encodeIndirectDispatch,
  encodeMultiDraw,
  encodeMultiDispatchIndirect,
  executeIndirect,
  dispatchIndirectDraw,
  dispatchIndexedIndirectDraw,
  dispatchIndirectBatch,
  encodeMeshComputeThenDraw,
} = IndirectDrawMod;

const { checkIndirectRange, validateIndirectBufferArgs } = IndirectCodecMod;

// ---------------------------------------------------------------------------
// 1. gpu_ring.js: Direct Uint32Array header reads, wrap > 256B, destroy safety
// ---------------------------------------------------------------------------

test('GpuRingBuffer: direct Uint32Array header reads + unaligned DataView fallback bit-exactness', () => {
  const ring = GpuRingBuffer.create(4096);
  const payloads = [
    { opcode: 0x0001, flags: 0xabcd, data: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]) }, // aligned -> next aligned
    { opcode: 0x0007, flags: 0x1234, data: new Uint8Array([9, 10, 11]) }, // aligned, 3B payload -> next UNALIGNED (off+11)
    { opcode: 0x8002, flags: 0xffff, data: new Uint8Array([12, 13, 14, 15, 16]) }, // unaligned, 5B payload -> next ALIGNED
    { opcode: 0x0007, flags: 0x0000, data: new Uint8Array(0) }, // aligned, 0B payload
    { opcode: 0x4242, flags: 0x7777, data: new Uint8Array([42]) }, // aligned, 1B payload -> next unaligned
    { opcode: 0x0009, flags: 0x0003, data: new Uint8Array([99, 100, 101]) }, // unaligned, 3B payload -> aligned
  ];

  // Verify drainBatch (both aligned u32 path and unaligned DataView fallback)
  for (const p of payloads) {
    assert.equal(ring.writePacket(p.opcode, p.flags, p.data, false), true);
  }
  const seenBatch = [];
  const resBatch = ring.drainBatch((pkt) => {
    seenBatch.push({
      opcode: pkt.opcode,
      flags: pkt.flags,
      payloadBytes: pkt.payloadBytes,
      data: Array.from(pkt.payload),
    });
  }, 64);
  assert.equal(resBatch.packets, payloads.length);
  for (let i = 0; i < payloads.length; i += 1) {
    assert.equal(seenBatch[i].opcode, payloads[i].opcode);
    assert.equal(seenBatch[i].flags, payloads[i].flags);
    assert.equal(seenBatch[i].payloadBytes, payloads[i].data.length);
    assert.deepEqual(seenBatch[i].data, Array.from(payloads[i].data));
  }

  // Verify drainInto
  for (const p of payloads) {
    assert.equal(ring.writePacket(p.opcode, p.flags, p.data, false), true);
  }
  const seenInto = [];
  const resInto = ring.drainInto((view, meta) => {
    seenInto.push({
      opcode: meta.opcode,
      flags: meta.flags,
      payloadBytes: meta.payloadBytes,
      data: Array.from(view.subarray(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes)),
    });
  }, { directView: true, reuseResult: true });
  assert.equal(resInto.packets, payloads.length);
  for (let i = 0; i < payloads.length; i += 1) {
    assert.equal(seenInto[i].opcode, payloads[i].opcode);
    assert.equal(seenInto[i].flags, payloads[i].flags);
    assert.equal(seenInto[i].payloadBytes, payloads[i].data.length);
    assert.deepEqual(seenInto[i].data, Array.from(payloads[i].data));
  }

  // Verify drainBatchZeroAlloc scans presentCount and span byteLength across aligned + unaligned packets
  for (const p of payloads) {
    assert.equal(ring.writePacket(p.opcode, p.flags, p.data, false), true);
  }
  let spanPkts = 0;
  let spanPresents = 0;
  let spanBytes = 0;
  const resZero = ring.drainBatchZeroAlloc((_bytes, _off, len, span) => {
    spanPkts = span.packets;
    spanPresents = span.presentCount;
    spanBytes = len;
  }, { maxPackets: 64, reuseResult: true });
  const expectedTotal = payloads.reduce((acc, p) => acc + GPU_PACKET_HEADER_BYTES + p.data.length, 0);
  assert.equal(resZero.packets, payloads.length);
  assert.equal(spanPkts, payloads.length);
  assert.equal(spanPresents, 2);
  assert.equal(spanBytes, expectedTotal);
  ring.destroy();
});

test('GpuRingBuffer: wrap-around spans > 256 B use TypedArray.set with bit-exact parity', () => {
  const cap = 2048;
  const ring = GpuRingBuffer.create(cap);

  // Advance read/write cursor to offset 1500 so next large packet wraps with firstLen = 548 (>256) and secondLen > 256.
  const prime = new Uint8Array(1500 - GPU_PACKET_HEADER_BYTES);
  assert.equal(ring.writePacket(1, 0, prime, false), true);
  assert.equal(ring.drainTo(() => {}), 1500);

  const bigPayloadLen = 1024; // total = 1032B: firstLen = 548 (>256), secondLen = 484 (>256)
  const bigPayload = new Uint8Array(bigPayloadLen);
  for (let i = 0; i < bigPayloadLen; i += 1) {
    bigPayload[i] = ((i * 73) ^ (i >>> 3) ^ 0xa5) & 0xff;
  }

  // Test drainBatchZeroAlloc wrap-around (>256B both halves)
  assert.equal(ring.writePacket(0x1337, 0x0042, bigPayload, false), true);
  let capturedSpan = null;
  const rz = ring.drainBatchZeroAlloc((bytes, off, len, span) => {
    assert.equal(span.wrapped, true);
    assert.equal(span.zeroCopy, false);
    capturedSpan = bytes.slice(off, off + len);
  }, { maxPackets: 16 });
  assert.equal(rz.packets, 1);
  assert.equal(rz.wrapped, true);
  assert.equal(capturedSpan.byteLength, GPU_PACKET_HEADER_BYTES + bigPayloadLen);
  const dv = new DataView(capturedSpan.buffer, capturedSpan.byteOffset, capturedSpan.byteLength);
  assert.equal(dv.getUint16(0, true), 0x1337);
  assert.equal(dv.getUint16(2, true), 0x0042);
  assert.equal(dv.getUint32(4, true), bigPayloadLen);
  assert.deepEqual(capturedSpan.subarray(8), bigPayload);

  // Test unaligned wrap boundary with firstLen > 256 and secondLen > 256 via drainInto
  // Current readPos = 1500 + 1032 = 2532 -> offset = 484. Write 1117 bytes -> offset = 1601 (unaligned!)
  const pad = new Uint8Array(1117 - GPU_PACKET_HEADER_BYTES);
  assert.equal(ring.writePacket(2, 0, pad, false), true);
  assert.equal(ring.drainTo(() => {}), 1117);
  // Now offset = 1601: firstLen = 447 (>256, unaligned), payload = 900 -> total 908 -> secondLen = 461 (>256)
  const unalignedPayload = new Uint8Array(900);
  for (let i = 0; i < unalignedPayload.length; i += 1) {
    unalignedPayload[i] = (i * 19 + 7) & 0xff;
  }
  assert.equal(ring.writePacket(0x2222, 0x9999, unalignedPayload, false), true);
  let capturedInto = null;
  const ri = ring.drainInto((view, meta) => {
    assert.equal(meta.wrapped, true);
    assert.equal(meta.opcode, 0x2222);
    assert.equal(meta.flags, 0x9999);
    assert.equal(meta.payloadBytes, 900);
    capturedInto = view.slice(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes);
  });
  assert.equal(ri.packets, 1);
  assert.equal(ri.wrapped, true);
  assert.deepEqual(capturedInto, unalignedPayload);
  ring.destroy();
});

test('GpuRingBuffer: destroy() and reset() inside drainBatch/drainInto callbacks remain exact', () => {
  const ringA = GpuRingBuffer.create(1024);
  for (let i = 0; i < 4; i += 1) {
    ringA.writePacket(i + 1, 0, new Uint8Array([i, i + 1, i + 2, i + 3]), false);
  }
  let seenA = 0;
  const rA = ringA.drainBatch((pkt) => {
    seenA += 1;
    if (pkt.opcode === 2) {
      ringA.destroy();
    }
  }, 10);
  assert.equal(seenA, 2);
  assert.equal(rA.packets, 2);
  assert.throws(() => ringA.drainBatch(() => {}), /destroyed/);

  const ringB = GpuRingBuffer.create(1024);
  for (let i = 0; i < 4; i += 1) {
    ringB.writePacket(i + 1, 0, new Uint8Array([i, i + 1, i + 2, i + 3]), false);
  }
  let seenB = 0;
  const rB = ringB.drainInto((_view, meta) => {
    seenB += 1;
    if (meta.opcode === 2) {
      ringB.reset();
    }
  });
  assert.equal(seenB, 2);
  assert.equal(rB.packets, 2);
  assert.equal(ringB.readPos, 0);
  assert.equal(ringB.writePos, 0);
  ringB.destroy();
});

// ---------------------------------------------------------------------------
// 2. bind_group_cache.js: Single ResourceMeta + singleNode -> Set promotion
// ---------------------------------------------------------------------------

function makeMockBgDevice() {
  let nextId = 1;
  return {
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', id: nextId++, desc, destroyed: false };
    },
  };
}

test('BindGroupCache: singleNode fast slot -> Set promotion, invalidation, LRU eviction, and clear', () => {
  const device = makeMockBgDevice();
  const cache = new BindGroupCache({ device, maxEntries: 4 });
  const layout = { id: 'layout0', destroyed: false };
  const sharedBuf = { id: 'sharedBuf', destroyed: false };
  const buf1 = { id: 'buf1', destroyed: false };
  const buf2 = { id: 'buf2', destroyed: false };
  const buf3 = { id: 'buf3', destroyed: false };

  // 1st bind group referencing sharedBuf -> inline singleNode slot, NO Set allocated!
  const bg1 = cache.getOrCreate(layout, [
    { binding: 0, resource: { buffer: sharedBuf, offset: 0, size: 256 } },
    { binding: 1, resource: { buffer: buf1, offset: 0, size: 256 } },
  ]);
  assert.ok(bg1);
  assert.equal(cache.size, 1);
  const sharedMeta = cache._resourceMeta.get(sharedBuf);
  const buf1Meta = cache._resourceMeta.get(buf1);
  assert.ok(sharedMeta);
  assert.ok(sharedMeta.singleNode !== null, 'single-BG resource must use inline singleNode slot');
  assert.equal(sharedMeta.nodes, null, 'single-BG resource must not allocate Set');
  assert.ok(buf1Meta.singleNode !== null);
  assert.equal(buf1Meta.nodes, null);

  // Cache hit returns identical bg1 with zero allocations
  const bg1Hit = cache.getOrCreate(layout, [
    { binding: 0, resource: { buffer: sharedBuf, offset: 0, size: 256 } },
    { binding: 1, resource: { buffer: buf1, offset: 0, size: 256 } },
  ]);
  assert.strictEqual(bg1Hit, bg1);
  assert.equal(cache.lastLookupHit, true);

  // 2nd bind group referencing sharedBuf -> promotes sharedMeta to Set(2), while buf2 stays singleNode!
  const bg2 = cache.getOrCreate(layout, [
    { binding: 0, resource: { buffer: sharedBuf, offset: 0, size: 256 } },
    { binding: 1, resource: { buffer: buf2, offset: 0, size: 256 } },
  ]);
  assert.ok(bg2);
  assert.notStrictEqual(bg2, bg1);
  assert.equal(sharedMeta.singleNode, null, 'promoted resource clears singleNode');
  assert.ok(sharedMeta.nodes instanceof Set, '2-BG resource upgrades to Set');
  assert.equal(sharedMeta.nodes.size, 2);
  const buf2Meta = cache._resourceMeta.get(buf2);
  assert.ok(buf2Meta.singleNode !== null);
  assert.equal(buf2Meta.nodes, null);

  // 3rd bind group referencing sharedBuf -> Set grows to 3
  const bg3 = cache.getOrCreate(layout, [
    { binding: 0, resource: { buffer: sharedBuf, offset: 0, size: 256 } },
    { binding: 1, resource: { buffer: buf3, offset: 0, size: 256 } },
  ]);
  assert.equal(sharedMeta.nodes.size, 3);

  // Single-node invalidation on buf2 evicts only bg2
  const evBuf2 = cache.invalidateResource(buf2);
  assert.equal(evBuf2, 1);
  assert.equal(cache.size, 2);
  assert.equal(cache.isBindGroupValid(bg2), false);
  assert.equal(cache.isBindGroupValid(bg1), true);
  assert.equal(cache.isBindGroupValid(bg3), true);
  assert.equal(buf2Meta.singleNode, null);
  assert.equal(sharedMeta.nodes.size, 2);

  // Multi-node Set invalidation on sharedBuf evicts both bg1 & bg3 and drops empty Set
  const evShared = cache.invalidateResource(sharedBuf);
  assert.equal(evShared, 2);
  assert.equal(cache.size, 0);
  assert.equal(sharedMeta.nodes, null);
  assert.equal(sharedMeta.singleNode, null);
  assert.equal(cache.isBindGroupValid(bg1), false);
  assert.equal(cache.isBindGroupValid(bg3), false);

  // LRU-evicted bind group still validates freshness via ResourceMeta without WeakMap lookups
  const smallCache = new BindGroupCache({ device, maxEntries: 1 });
  const aBuf = { id: 'aBuf', destroyed: false };
  const bBuf = { id: 'bBuf', destroyed: false };
  const bgA = smallCache.getOrCreate(layout, [{ binding: 0, resource: { buffer: aBuf, offset: 0, size: 64 } }]);
  const bgB = smallCache.getOrCreate(layout, [{ binding: 0, resource: { buffer: bBuf, offset: 0, size: 64 } }]);
  assert.equal(smallCache.size, 1);
  // bgA was LRU-evicted, still live until aBuf is invalidated
  assert.equal(smallCache.isBindGroupValid(bgA), true);
  assert.equal(smallCache.isBindGroupValid(bgB), true);
  smallCache.invalidateResource(aBuf);
  assert.equal(smallCache.isBindGroupValid(bgA), false, 'LRU-evicted bgA must report invalid after aBuf invalidation');
  assert.equal(smallCache.isBindGroupValid(bgB), true);

  // clear() cleans inline singleNode & Set refs while preserving monotonic IDs & generations
  const prevId = smallCache.getResourceId(bBuf);
  const prevGen = smallCache.getResourceGeneration(aBuf);
  smallCache.clear();
  assert.equal(smallCache._resourceMeta.get(bBuf).singleNode, null);
  assert.equal(smallCache._resourceMeta.get(bBuf).nodes, null);
  assert.equal(smallCache.getResourceId(bBuf), prevId);
  assert.equal(smallCache.getResourceGeneration(aBuf), prevGen);
  smallCache.destroy();
  cache.destroy();
});

// ---------------------------------------------------------------------------
// 3. DrawPassState / DrawExecutor / DrawMeshIndirect fast paths
// ---------------------------------------------------------------------------

function makeMockGpuEnv(maxWorkgroups = 256) {
  let limitReads = 0;
  let nextBgId = 1;
  const limits = {
    get maxComputeWorkgroupsPerDimension() {
      limitReads += 1;
      return maxWorkgroups;
    },
  };
  const device = {
    features: new Set(),
    limits,
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', id: nextBgId++, desc, destroyed: false };
    },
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
  };
  return {
    device,
    getLimitReads: () => limitReads,
  };
}

function makePassRecorder() {
  const ops = [];
  return {
    ops,
    setPipeline(p) {
      ops.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn, start, len) {
      ops.push(['setBindGroup', slot, bg, dyn ? Array.from(dyn) : null, start, len]);
    },
    setVertexBuffer(slot, buf, off, sz) {
      ops.push(['setVertexBuffer', slot, buf, off, sz]);
    },
    setIndexBuffer(buf, fmt, off, sz) {
      ops.push(['setIndexBuffer', buf, fmt, off, sz]);
    },
    draw(v, i, fv, fi) {
      ops.push(['draw', v, i, fv, fi]);
    },
    drawIndirect(buf, off) {
      ops.push(['drawIndirect', buf, off]);
    },
    dispatchWorkgroups(x, y, z) {
      ops.push(['dispatchWorkgroups', x, y, z]);
    },
    dispatchWorkgroupsIndirect(buf, off) {
      ops.push(['dispatchWorkgroupsIndirect', buf, off]);
    },
  };
}

test('DrawExecutor compute pass: _dirtyBgMask elision, skipLiveCheck, and cached _cachedMaxComputeWorkgroups', () => {
  const env = makeMockGpuEnv(128);
  const exec = new DrawExecutor({ device: env.device, enableShaderFallback: false, reuseDrawResult: true });
  assert.equal(exec._cachedMaxComputeWorkgroups, 128);
  const readsAfterInit = env.getLimitReads();
  assert.equal(readsAfterInit, 1, 'should read device.limits.maxComputeWorkgroupsPerDimension once at init');

  const pass = makePassRecorder();
  const pipe = { kind: 'GPUComputePipeline', id: 'cp1', destroyed: false };
  const layout = { id: 'cl0', destroyed: false };
  const buf0 = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const buf1 = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const bg0 = exec.getOrCreateBindGroup(layout, [{ binding: 0, resource: { buffer: buf0, offset: 0, size: 256 } }]);
  const bg1 = exec.getOrCreateBindGroup(layout, [{ binding: 0, resource: { buffer: buf1, offset: 0, size: 256 } }]);
  const dynOffsets = new Uint32Array([0, 256]);

  exec.setComputePipeline(pipe);
  exec.setBindGroup(0, bg0);
  exec.setBindGroup(1, bg1, dynOffsets);

  // Instrument _isBindGroupLive to verify no double-checks per slot!
  let liveCheckCount = 0;
  const origIsLive = exec._isBindGroupLive.bind(exec);
  exec._isBindGroupLive = (bg) => {
    liveCheckCount += 1;
    return origIsLive(bg);
  };

  // First dispatch binds pipeline + bg0 + bg1 and clamps x=500 -> 128 using cached limit
  const r1 = exec.dispatchWorkgroups(pass, 500, 2, 1);
  assert.equal(r1.executed, true);
  assert.equal(r1.workgroupCountX, 128);
  assert.equal(r1.pipelineElided, false);
  assert.equal(r1.bindGroupsElided, 0);
  assert.equal(liveCheckCount, 2, 'each staged slot checked once (no double _isBindGroupLive)');
  assert.equal(env.getLimitReads(), readsAfterInit, 'dispatchWorkgroups must not re-probe device.limits');
  assert.equal(exec._dirtyBgMask, 0, '_dirtyBgMask cleared after binding');

  // 10 repeated dispatches elide pipeline & BOTH bind groups via _dirtyBgMask fast path!
  const opsBefore = pass.ops.length;
  liveCheckCount = 0;
  for (let i = 0; i < 10; i += 1) {
    const r = exec.dispatchWorkgroups(pass, 64, 1, 1);
    assert.equal(r.executed, true);
    assert.equal(r.pipelineElided, true);
    assert.equal(r.bindGroupsElided, 2);
  }
  const newOps = pass.ops.slice(opsBefore);
  assert.equal(newOps.filter((o) => o[0] === 'setBindGroup').length, 0);
  assert.equal(newOps.filter((o) => o[0] === 'setPipeline').length, 0);
  assert.equal(newOps.filter((o) => o[0] === 'dispatchWorkgroups').length, 10);
  assert.equal(liveCheckCount, 20, 'exactly 1 liveness check per slot per dispatch');
  assert.equal(env.getLimitReads(), readsAfterInit, 'still zero extra device.limits probes');

  // Mutating dynamic offsets in-place triggers rebind ONLY for slot 1 (slot 0 stays elided)
  dynOffsets[0] = 512;
  const opsBeforeDyn = pass.ops.length;
  const rDyn = exec.dispatchWorkgroups(pass, 8, 1, 1);
  assert.equal(rDyn.executed, true);
  assert.equal(rDyn.bindGroupsElided, 1, 'slot 0 elided, slot 1 re-emitted');
  const dynOps = pass.ops.slice(opsBeforeDyn).filter((o) => o[0] === 'setBindGroup');
  assert.equal(dynOps.length, 1);
  assert.equal(dynOps[0][1], 1);

  // Indirect compute dispatch also elides both bind groups and invokes pass.dispatchWorkgroupsIndirect directly
  const indBuf = env.device.createBuffer({ size: 64, usage: BUFFER_USAGE.INDIRECT });
  const opsBeforeInd = pass.ops.length;
  const rInd = exec.dispatchWorkgroupsIndirect(pass, indBuf, 16);
  assert.equal(rInd.executed, true);
  assert.equal(rInd.indirect, true);
  assert.equal(rInd.pipelineElided, true);
  assert.equal(rInd.bindGroupsElided, 2);
  assert.deepEqual(pass.ops.slice(opsBeforeInd), [['dispatchWorkgroupsIndirect', indBuf, 16]]);

  // setDevice() refreshes _cachedMaxComputeWorkgroups
  const env2 = makeMockGpuEnv(512);
  exec.setDevice(env2.device);
  assert.equal(exec._cachedMaxComputeWorkgroups, 512);
  assert.equal(env2.getLimitReads(), 1);
  exec.destroy();
});

test('DrawExecutor: non-nuclear invalidateBindGroupResource preserves unrelated bound slots', () => {
  const env = makeMockGpuEnv(256);
  const exec = new DrawExecutor({ device: env.device, enableShaderFallback: false });
  const pass = makePassRecorder();
  const pipe = { kind: 'GPURenderPipeline', getBindGroupLayout: () => ({}), alphaBlended: true, destroyed: false };
  const layout = { id: 'l0', destroyed: false };
  const bufA = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const bufB = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const bgA = exec.getOrCreateBindGroup(layout, [{ binding: 0, resource: { buffer: bufA, offset: 0, size: 256 } }]);
  const bgB = exec.getOrCreateBindGroup(layout, [{ binding: 0, resource: { buffer: bufB, offset: 0, size: 256 } }]);

  exec.setPipeline(pipe);
  exec.setBindGroup(0, bgA);
  exec.setBindGroup(1, bgB);
  const d0 = exec.draw(pass, 3, 1, 0, 0);
  assert.equal(d0.executed, true);
  assert.strictEqual(exec.getBoundPassState().bindGroups[0].bindGroup, bgA);
  assert.strictEqual(exec.getBoundPassState().bindGroups[1].bindGroup, bgB);

  // Invalidate ONLY bufA: slot 0 must be cleared while slot 1 stays bound!
  const evicted = exec.invalidateBindGroupResource(bufA);
  assert.equal(evicted, 1);
  const boundAfter = exec.getBoundPassState().bindGroups;
  assert.equal(boundAfter[0], undefined, 'slot 0 referencing bufA must be invalidated');
  assert.strictEqual(boundAfter[1].bindGroup, bgB, 'unrelated slot 1 (bufB) must remain bound');

  // Rebind replacement on slot 0 -> next draw emits setBindGroup ONLY for slot 0 and elides slot 1!
  const bgAFresh = exec.getOrCreateBindGroup(layout, [{ binding: 0, resource: { buffer: bufA, offset: 0, size: 256 } }]);
  exec.setBindGroup(0, bgAFresh);
  const opsBefore = pass.ops.length;
  const d1 = exec.draw(pass, 3, 1, 0, 0);
  assert.equal(d1.executed, true);
  assert.equal(d1.bindGroupsElided, 1, 'slot 1 must be elided on redraw');
  const setBgOps = pass.ops.slice(opsBefore).filter((o) => o[0] === 'setBindGroup');
  assert.equal(setBgOps.length, 1);
  assert.equal(setBgOps[0][1], 0);
  assert.strictEqual(setBgOps[0][2], bgAFresh);

  // Verify DrawPassState caches _boundPassIsNative and _boundPassHas5ArgSetBg on pass sync
  assert.equal(exec._boundPassIsNative, false);
  assert.equal(exec._boundPassHas5ArgSetBg, true);
  exec.endPass();
  assert.equal(exec._boundPassIsNative, false);
  assert.equal(exec._boundPassHas5ArgSetBg, false);

  // Verify indirect draw forwards pipeFlags cleanly (only 1 _getPipelineMetaFlags call per draw)
  const indBuf = env.device.createBuffer({ size: 64, usage: BUFFER_USAGE.INDIRECT });
  let metaCalls = 0;
  const origMeta = exec._getPipelineMetaFlags.bind(exec);
  exec._getPipelineMetaFlags = (p) => {
    metaCalls += 1;
    return origMeta(p);
  };
  const dInd = exec.drawIndirect(pass, indBuf, 0);
  assert.equal(dInd.executed, true);
  assert.equal(metaCalls, 1, 'executeDrawIndirectCore must compute and forward pipeFlags once');
  assert.equal(exec.getStats().alphaBlendedDraws, 3);
  exec.destroy();
});

test('DrawPassState.bindBindGroupOnPass: skipLiveCheck avoids redundant liveness probe', () => {
  let validCalls = 0;
  const state = DrawPassStateMod.createDrawPassState({
    isBindGroupValid: () => {
      validCalls += 1;
      return true;
    },
  });
  const pass = makePassRecorder();
  const bg = { id: 'bg0', destroyed: false };

  assert.equal(state.bindBindGroupOnPass(pass, 0, bg, null, 0, -1, false), true);
  assert.equal(validCalls, 0, 'first bind on empty slot does not need live check for elision');

  // Second bind with skipLiveCheck=false probes isBindGroupValid
  assert.equal(state.bindBindGroupOnPass(pass, 0, bg, null, 0, -1, false), false);
  assert.equal(validCalls, 1);

  // Third bind with skipLiveCheck=true elides without re-probing isBindGroupValid
  assert.equal(state.bindBindGroupOnPass(pass, 0, bg, null, 0, -1, true), false);
  assert.equal(validCalls, 1);
  state.destroy();
});

// ---------------------------------------------------------------------------
// 4. indirect_draw.js & indirect_command_codec.js fast paths
// ---------------------------------------------------------------------------

test('IndirectArgsBuffer.setArgs: Uint32Array word writes bit-exact parity + grow + fallback', () => {
  const env = makeMockGpuEnv(256);
  env.device.queue = { writeBuffer() {}, submit() {} };
  env.device.createCommandEncoder = () => ({
    copyBufferToBuffer() {},
    finish() {
      return {};
    },
  });

  // 1. Non-indexed draw (16B records)
  const drawBuf = new IndirectArgsBuffer({ device: env.device, kind: INDIRECT_KIND.DRAW, capacity: 2, indirectFirstInstance: true });
  assert.ok(drawBuf._shadowU32 instanceof Uint32Array, 'LE host should allocate aligned _shadowU32 view');
  const s0 = drawBuf.allocate({ vertexCount: 36, instanceCount: 4, firstVertex: 12, firstInstance: 0xffffffff });
  assert.deepEqual(drawBuf.getArgs(s0), { vertexCount: 36, instanceCount: 4, firstVertex: 12, firstInstance: 0xffffffff });
  const dv0 = new DataView(drawBuf.shadow.buffer, drawBuf.shadow.byteOffset, drawBuf.shadow.byteLength);
  assert.equal(dv0.getUint32(0, true), 36);
  assert.equal(dv0.getUint32(4, true), 4);
  assert.equal(dv0.getUint32(8, true), 12);
  assert.equal(dv0.getUint32(12, true), 0xffffffff);

  // 2. Indexed draw (20B records, signed i32 baseVertex edge values)
  const idxBuf = new IndirectArgsBuffer({ device: env.device, kind: INDIRECT_KIND.DRAW_INDEXED, capacity: 2, indirectFirstInstance: true });
  const i0 = idxBuf.allocate({ indexCount: 120, instanceCount: 2, firstIndex: 6, baseVertex: -12345, firstInstance: 7 });
  const i1 = idxBuf.allocate({ indexCount: 60, instanceCount: 1, firstIndex: 0, baseVertex: -0x80000000, firstInstance: 0 });
  // Trigger grow() and verify _shadowU32 tracks the new backing buffer
  const i2 = idxBuf.allocate({ indexCount: 18, instanceCount: 3, firstIndex: 9, baseVertex: 0x7fffffff, firstInstance: 2 });
  assert.equal(idxBuf._shadowU32.buffer, idxBuf.shadow.buffer);
  assert.deepEqual(idxBuf.getArgs(i0), { indexCount: 120, instanceCount: 2, firstIndex: 6, baseVertex: -12345, firstInstance: 7 });
  assert.deepEqual(idxBuf.getArgs(i1), { indexCount: 60, instanceCount: 1, firstIndex: 0, baseVertex: -0x80000000, firstInstance: 0 });
  assert.deepEqual(idxBuf.getArgs(i2), { indexCount: 18, instanceCount: 3, firstIndex: 9, baseVertex: 0x7fffffff, firstInstance: 2 });

  // Verify DataView LE byte exactness on grown buffer
  const dvIdx = new DataView(idxBuf.shadow.buffer, idxBuf.shadow.byteOffset, idxBuf.shadow.byteLength);
  assert.equal(dvIdx.getInt32(0 * 20 + 12, true), -12345);
  assert.equal(dvIdx.getInt32(1 * 20 + 12, true), -0x80000000);
  assert.equal(dvIdx.getInt32(2 * 20 + 12, true), 0x7fffffff);

  // Verify fallback path when _shadowU32 is null (simulating big-endian or unaligned shadow)
  idxBuf._shadowU32 = null;
  idxBuf.setArgs(i0, { indexCount: 99, instanceCount: 5, firstIndex: 3, baseVertex: -1, firstInstance: 4 });
  assert.deepEqual(idxBuf.getArgs(i0), { indexCount: 99, instanceCount: 5, firstIndex: 3, baseVertex: -1, firstInstance: 4 });

  drawBuf.destroy();
  idxBuf.destroy();
});

test('Indirect validation & multi-draw/dispatch: single resolveEffectiveBufferSizeFast lookup + monomorphic loops', () => {
  function makeTrackedBuffer(byteSize) {
    let sizeReads = 0;
    const buf = {
      usage: BUFFER_USAGE.INDIRECT,
      destroyed: false,
      get size() {
        sizeReads += 1;
        return byteSize;
      },
    };
    return { buf, getReads: () => sizeReads, reset: () => { sizeReads = 0; } };
  }

  const tracked = makeTrackedBuffer(128);
  const rCheck = checkIndirectRange(tracked.buf, 0, 16);
  assert.equal(rCheck.ok, true);
  assert.equal(tracked.getReads(), 1, 'checkIndirectRange must read buffer.size exactly once');

  tracked.reset();
  const rVal = validateIndirectBufferArgs(INDIRECT_KIND.DRAW, tracked.buf, 0);
  assert.equal(rVal.ok, true);
  assert.equal(tracked.getReads(), 1, 'validateIndirectBufferArgs must read buffer.size exactly once');

  const pass = {
    calls: [],
    drawIndirect(_b, off) { this.calls.push(['drawIndirect', off]); },
    drawIndexedIndirect(_b, off) { this.calls.push(['drawIndexedIndirect', off]); },
    dispatchWorkgroupsIndirect(_b, off) { this.calls.push(['dispatchWorkgroupsIndirect', off]); },
    multiDrawIndirect(_b, off, count) { this.calls.push(['multiDrawIndirect', off, count]); },
    multiDrawIndexedIndirect(_b, off, count) { this.calls.push(['multiDrawIndexedIndirect', off, count]); },
  };

  tracked.reset();
  const md = encodeMultiDraw(pass, tracked.buf, { indexed: false, count: 10, clampToBuffer: true });
  assert.equal(md.draws, 8);
  assert.equal(tracked.getReads(), 1, 'encodeMultiDraw(clampToBuffer) must read buffer.size exactly once');

  tracked.reset();
  const mdisp = encodeMultiDispatchIndirect(pass, tracked.buf, { count: 20, clampToBuffer: true });
  assert.equal(mdisp.dispatches, 10);
  assert.equal(tracked.getReads(), 1, 'encodeMultiDispatchIndirect(clampToBuffer) must read buffer.size exactly once');

  // Monomorphic direct calls across single, multi, native, batch, and mesh orchestration
  pass.calls.length = 0;
  encodeIndirectDraw(pass, tracked.buf, 0);
  encodeIndirectDrawIndexed(pass, tracked.buf, 20);
  encodeIndirectDispatch(pass, tracked.buf, 12);
  executeIndirect(pass, INDIRECT_KIND.DRAW_INDEXED, tracked.buf, 0, { count: 2, useNative: true });
  dispatchIndirectDraw(pass, tracked.buf, 16);
  dispatchIndexedIndirectDraw(pass, tracked.buf, 40);
  dispatchIndirectBatch(pass, tracked.buf, { kind: INDIRECT_KIND.DRAW, count: 3, useNative: true });
  assert.deepEqual(pass.calls, [
    ['drawIndirect', 0],
    ['drawIndexedIndirect', 20],
    ['dispatchWorkgroupsIndirect', 12],
    ['multiDrawIndexedIndirect', 0, 2],
    ['drawIndirect', 16],
    ['drawIndexedIndirect', 40],
    ['multiDrawIndirect', 0, 3],
  ]);

  // Verify encodeMeshComputeThenDraw uses dedicated monomorphic single & batch scratch objects
  const computePass = makePassRecorder();
  const renderPass = makePassRecorder();
  const meshPipe = { id: 'mp', destroyed: false };
  const renderPipe = { id: 'rp', destroyed: false };
  const m1 = encodeMeshComputeThenDraw(null, {
    computePass,
    renderPass,
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 4,
    drawIndirectBuffer: tracked.buf,
    drawCount: 1,
    clampDrawIndirect: false,
  });
  assert.equal(m1.ok, true);
  assert.equal(m1.drawsIssued, 1);

  const m2 = encodeMeshComputeThenDraw(null, {
    computePass,
    renderPass,
    meshPipeline: meshPipe,
    renderPipeline: renderPipe,
    workgroupCountX: 4,
    drawIndirectBuffer: tracked.buf,
    drawCount: 2,
    clampDrawIndirect: false,
  });
  assert.equal(m2.ok, true);
  assert.equal(m2.drawsIssued, 2);
});

test('Classic Web Worker VM compatibility: all 7 modified worker modules load via importScripts', () => {
  const ctx = {
    console,
    setTimeout,
    clearTimeout,
    SharedArrayBuffer,
    Atomics,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    BigInt,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    RangeError,
    Promise,
  };
  ctx.globalThis = ctx;
  ctx.self = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const file = path.resolve(WORKERS_DIR, rel);
      const code = fs.readFileSync(file, 'utf8');
      vm.runInContext(code, ctx, { filename: file });
    }
  };
  vm.createContext(ctx);
  ctx.importScripts(
    './gpu_ring.js',
    './bind_group_cache.js',
    './draw_pass_state.js',
    './draw_mesh_indirect.js',
    './draw_executor.js',
    './indirect_command_codec.js',
    './indirect_clamp_shaders.js',
    './indirect_draw.js'
  );
  assert.equal(typeof ctx.PlayGta6GpuRing.GpuRingBuffer, 'function');
  assert.equal(typeof ctx.PlayGta6BindGroupCache.BindGroupCache, 'function');
  assert.equal(typeof ctx.PlayGta6DrawPassState.invalidateBoundBindGroupsByResource, 'function');
  assert.equal(typeof ctx.PlayGta6DrawMeshIndirect.executeComputeCore, 'function');
  assert.equal(typeof ctx.PlayGta6DrawExecutor.DrawExecutor, 'function');
  assert.equal(typeof ctx.PlayGta6IndirectCommandCodec.fastCheckIndirectRangeWithSize, 'function');
  assert.equal(typeof ctx.PlayGta6IndirectDraw.IndirectArgsBuffer, 'function');
});

