// Shared-slab GPU->CPU readback batcher, zero-alloc delivery, SubmitBatcher immediate map start,
// and narrow readbackFlushNeedsSwapchain tests (#2419).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const batcherMod = require('../web/workers/readback_slab_batcher.js');
const {
  ReadbackSlabBatcher,
  createReadbackSlabBatcher,
  GuestMemoryViewCache,
  alignUp,
  selectSlabSize,
  MIN_SLAB_BYTES,
  MID_SLAB_BYTES,
  MAX_SLAB_BYTES,
} = batcherMod;
const stagingPoolMod = require('../web/workers/readback_staging_pool.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { readbackFlushNeedsSwapchain } = require('../web/workers/wgpu_pass_dispatch.js');
const submitBatchMod = require('../web/workers/gpu_submit_batch.js');
const rbTraceMod = require('../web/workers/readback_stall_trace.js');

const DONE_SEQ_MAGIC = 0x51534252;
const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
const tick = () => new Promise((r) => setTimeout(r, 0));

function bufferPayload({ seq, bufferId, srcOffset, size, dstAddr, doneAddr }) {
  const view = new DataView(new ArrayBuffer(40));
  view.setUint32(0, seq, true);
  view.setUint32(4, bufferId, true);
  view.setBigUint64(8, BigInt(srcOffset), true);
  view.setBigUint64(16, BigInt(size), true);
  view.setBigUint64(24, BigInt(dstAddr), true);
  view.setBigUint64(32, BigInt(doneAddr), true);
  return view;
}

function texturePayload(f) {
  const view = new DataView(new ArrayBuffer(72));
  const u32 = [
    f.seq, f.textureId, f.mipLevel || 0, f.originX || 0, f.originY || 0, f.originZ || 0,
    f.width, f.height, f.depth || 1, f.bytesPerRow, f.rowsPerImage, 0,
  ];
  u32.forEach((v, i) => view.setUint32(4 * i, v, true));
  view.setBigUint64(48, BigInt(f.dstAddr), true);
  view.setBigUint64(56, BigInt(f.doneAddr), true);
  view.setBigUint64(64, BigInt(f.size), true);
  return view;
}

function initDoneBlock(memory, doneAddr, slots = 64) {
  const head = new Uint32Array(memory, doneAddr, 4);
  head[0] = 0;
  head[1] = DONE_SEQ_MAGIC;
  head[2] = slots;
  head[3] = 0;
  return { head, slotsView: new Uint32Array(memory, doneAddr + 16, slots) };
}

function createSlabMockDevice() {
  const createdBuffers = [];
  const mapCalls = [];
  const getMappedRangeCalls = [];
  const pendingMaps = [];
  const copyBufferCalls = [];
  const copyTextureCalls = [];
  let nextId = 1;

  const device = {
    createBuffer(desc) {
      const b = {
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        contents: new Uint8Array(desc.size),
        mapState: 'unmapped',
        destroyed: false,
        unmapCalls: 0,
        destroyCalls: 0,
        mapAsync(mode, offset = 0, size = b.size - offset) {
          mapCalls.push({ buffer: b, mode, offset, size });
          b.mapState = 'pending';
          return new Promise((resolve, reject) => {
            pendingMaps.push({
              buffer: b,
              resolve: () => {
                b.mapState = 'mapped';
                resolve();
              },
              reject: (err) => {
                b.mapState = 'unmapped';
                reject(err);
              },
            });
          });
        },
        getMappedRange(offset = 0, size = b.size - offset) {
          getMappedRangeCalls.push({ buffer: b, offset, size });
          return b.contents.slice(offset, offset + size).buffer;
        },
        unmap() {
          b.mapState = 'unmapped';
          b.unmapCalls += 1;
        },
        destroy() {
          b.destroyed = true;
          b.destroyCalls += 1;
        },
      };
      createdBuffers.push(b);
      return b;
    },
    queue: { submit() {}, writeBuffer() {} },
  };

  function makeEncoder(tag = 'enc') {
    return {
      tag,
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        copyBufferCalls.push({ src, srcOffset, dst, dstOffset, size });
        dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
      },
      copyTextureToBuffer(src, dst, size) {
        const dstOffset = dst.offset || 0;
        copyTextureCalls.push({ src, dstOffset, bytesPerRow: dst.bytesPerRow, rowsPerImage: dst.rowsPerImage, size });
        const t = src.texture;
        const depth = size.depthOrArrayLayers || 1;
        for (let z = 0; z < depth; z += 1) {
          for (let y = 0; y < size.height; y += 1) {
            const from = ((src.origin.z + z) * t.height + (src.origin.y + y)) * t.rowBytes + src.origin.x * t.texelBytes;
            const to = dstOffset + (z * dst.rowsPerImage + y) * dst.bytesPerRow;
            dst.buffer.contents.set(t.contents.subarray(from, from + size.width * t.texelBytes), to);
          }
        }
      },
      finish() { return { tag }; },
    };
  }

  return {
    device,
    makeEncoder,
    createdBuffers,
    mapCalls,
    getMappedRangeCalls,
    pendingMaps,
    copyBufferCalls,
    copyTextureCalls,
    resolveAllMaps() {
      pendingMaps.splice(0).forEach((m) => m.resolve());
    },
  };
}

// ---------------------------------------------------------------------------
// 1. UMD dual compatibility & classic Web Worker importScripts VM
// ---------------------------------------------------------------------------

test('readback_slab_batcher.js: UMD dual export, zero ES syntax, double importScripts, zero lexical leaks', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'readback_slab_batcher.js'), 'utf8');
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false);
  assert.equal(globalThis.PlayGta6ReadbackSlabBatcher, batcherMod);
  assert.equal(Object.isFrozen(batcherMod), true);
  assert.equal(typeof stagingPoolMod.createReadbackSlabPool, 'function');

  const sandbox = {
    console, ArrayBuffer, SharedArrayBuffer, Uint8Array, Uint32Array, Int32Array,
    Map, WeakMap, Atomics, Promise,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  assert.doesNotThrow(() => {
    ctx.importScripts('./readback_slab_batcher.js');
    ctx.importScripts('./readback_slab_batcher.js');
  });
  assert.ok(ctx.PlayGta6ReadbackSlabBatcher);
  assert.equal(typeof ctx.PlayGta6ReadbackSlabBatcher.createReadbackSlabBatcher, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const ReadbackSlabBatcher = null; const MIN_SLAB_BYTES = 0; const exportedApi = {};', ctx);
  });
});

// ---------------------------------------------------------------------------
// 2. Slab sizing & alignment
// ---------------------------------------------------------------------------

test('selectSlabSize & alignUp choose 256 KiB / 1 MiB / 4 MiB tiers and bypass > 4 MiB', () => {
  assert.equal(alignUp(0, 4), 0);
  assert.equal(alignUp(1, 4), 4);
  assert.equal(alignUp(12, 256), 256);
  assert.equal(alignUp(256, 256), 256);
  assert.equal(alignUp(257, 256), 512);

  assert.equal(selectSlabSize(0), 0);
  assert.equal(selectSlabSize(-1), 0);
  assert.equal(selectSlabSize(16), MIN_SLAB_BYTES);
  assert.equal(selectSlabSize(MIN_SLAB_BYTES), MIN_SLAB_BYTES);
  assert.equal(selectSlabSize(MIN_SLAB_BYTES + 1), MID_SLAB_BYTES);
  assert.equal(selectSlabSize(MID_SLAB_BYTES), MID_SLAB_BYTES);
  assert.equal(selectSlabSize(MID_SLAB_BYTES + 1), MAX_SLAB_BYTES);
  assert.equal(selectSlabSize(MAX_SLAB_BYTES), MAX_SLAB_BYTES);
  assert.equal(selectSlabSize(MAX_SLAB_BYTES + 1), 0);
});

// ---------------------------------------------------------------------------
// 3. Shared-slab batching: 41 mixed buffer + texture readbacks -> ONE mapAsync
// ---------------------------------------------------------------------------

test('41 mixed buffer (4B aligned) + texture (256B aligned) readbacks share ONE slab and ONE mapAsync IPC', async () => {
  const mock = createSlabMockDevice();
  const encoder = mock.makeEncoder('frame1');
  const processor = new WgpuCommandProcessor(mock.device, null, {});
  const memory = new SharedArrayBuffer(256 * 1024);
  processor.attachGuestMemory(memory);
  const { head, slotsView } = initDoneBlock(memory, 64, 64);

  const srcBuf = mock.device.createBuffer({ size: 4096, usage: 0 });
  for (let i = 0; i < srcBuf.contents.length; i += 1) srcBuf.contents[i] = (i * 7 + 3) & 0xff;
  processor.buffers.set(10, srcBuf);

  const tex = { format: 'rgba8unorm', width: 16, height: 4, rowBytes: 64, texelBytes: 4, contents: new Uint8Array(64 * 4) };
  for (let i = 0; i < tex.contents.length; i += 1) tex.contents[i] = (0xa0 + (i % 64)) & 0xff;
  processor.textures.set(20, tex);

  const initialBufs = mock.createdBuffers.length;
  let dstCursor = 4096;
  const expectedBuffers = [];
  const expectedTextures = [];

  for (let seq = 1; seq <= 41; seq += 1) {
    if (seq % 5 === 0) {
      const dstAddr = dstCursor;
      dstCursor += 256 * 4;
      expectedTextures.push({ seq, dstAddr });
      processor._handleReadback(
        OPCODES.READBACK_TEXTURE,
        texturePayload({
          seq, textureId: 20, width: 16, height: 4, depth: 1,
          bytesPerRow: 256, rowsPerImage: 4, dstAddr, doneAddr: 64, size: 256 * 3 + 64,
        }),
        0,
        72
      );
    } else {
      const srcOffset = (seq * 3) % 256;
      const size = 10 + (seq % 17);
      const dstAddr = dstCursor;
      dstCursor += 64;
      expectedBuffers.push({ seq, srcOffset, size, dstAddr });
      processor._handleReadback(
        OPCODES.READBACK_BUFFER,
        bufferPayload({ seq, bufferId: 10, srcOffset, size, dstAddr, doneAddr: 64 }),
        0,
        40
      );
    }
  }

  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) {
    c.run({ encoder, endPass: () => {} });
  }
  processor._startRecordedReadbacks(true);

  // ALL 41 readbacks must pack into ONE 256 KiB slab with ONE mapAsync(READ, 0, usedBytes)!
  assert.equal(mock.createdBuffers.length - initialBufs, 1, '41 readbacks allocate only 1 slab GPUBuffer');
  assert.equal(mock.mapCalls.length, 1, '41 readbacks issue only 1 mapAsync IPC');
  assert.equal(mock.mapCalls[0].offset, 0);
  assert.ok(mock.mapCalls[0].size > 0 && mock.mapCalls[0].size % 4 === 0 && mock.mapCalls[0].size <= MIN_SLAB_BYTES);
  assert.equal(processor._inFlightReadbackMaps, 1, 'only 1 map in flight for 41 batched readbacks');

  // Verify alignment of every copy offset into the slab.
  for (const call of mock.copyBufferCalls) assert.equal(call.dstOffset % 4, 0);
  for (const call of mock.copyTextureCalls) assert.equal(call.dstOffset % 256, 0);

  // Spy on Atomics.add / Atomics.notify to verify coalescing to 1 atomic update per unique doneAddr!
  let atomicAddCalls = 0;
  let atomicNotifyCalls = 0;
  const origAdd = Atomics.add;
  const origNotify = Atomics.notify;
  Atomics.add = function (...args) { atomicAddCalls += 1; return origAdd.apply(this, args); };
  Atomics.notify = function (...args) { atomicNotifyCalls += 1; return origNotify.apply(this, args); };
  try {
    mock.resolveAllMaps();
    await tick();
  } finally {
    Atomics.add = origAdd;
    Atomics.notify = origNotify;
  }

  assert.equal(mock.getMappedRangeCalls.length, 1, 'ONE getMappedRange per slab');
  assert.equal(atomicAddCalls, 1, '41 entries sharing 1 doneAddr coalesce into 1 Atomics.add');
  assert.equal(atomicNotifyCalls, 1, '41 entries sharing 1 doneAddr coalesce into 1 Atomics.notify');
  assert.equal(processor._inFlightReadbackMaps, 0);
  assert.equal(Atomics.load(head, 0), 41);
  assert.equal(Atomics.load(head, 3), 1);
  for (let seq = 1; seq <= 41; seq += 1) {
    assert.equal(slotsView[seq & 63], seq, `seq ${seq} must be reported in its DoneBlock slot`);
  }
  for (const e of expectedBuffers) {
    assert.deepEqual(
      [...new Uint8Array(memory, e.dstAddr, e.size)],
      [...srcBuf.contents.subarray(e.srcOffset, e.srcOffset + e.size)]
    );
  }
  for (const e of expectedTextures) {
    for (let r = 0; r < 4; r += 1) {
      assert.deepEqual(
        [...new Uint8Array(memory, e.dstAddr + r * 256, 64)],
        [...tex.contents.subarray(r * 64, (r + 1) * 64)]
      );
      if (r < 3) {
        assert.equal(new Uint8Array(memory, e.dstAddr + r * 256 + 64, 192).every((v) => v === 0), true);
      }
    }
  }
  assert.equal(processor.readbackStats.delivered, 41);
  assert.equal(processor.readbackStats.failed, 0);

  // Second batch must reuse the pooled slab with ZERO new GPUBuffer allocations!
  const slabBuf = mock.createdBuffers[initialBufs];
  assert.equal(slabBuf.unmapCalls, 1);
  assert.equal(slabBuf.destroyed, false);
  processor._passCommands = [];
  for (let seq = 42; seq <= 45; seq += 1) {
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      bufferPayload({ seq, bufferId: 10, srcOffset: 0, size: 16, dstAddr: 8192 + (seq - 42) * 32, doneAddr: 64 }),
      0,
      40
    );
  }
  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) {
    c.run({ encoder, endPass: () => {} });
  }
  processor._startRecordedReadbacks(true);
  assert.equal(mock.createdBuffers.length - initialBufs, 1, 'second batch reuses pooled slab');
  assert.equal(mock.mapCalls.length, 2);
  mock.resolveAllMaps();
  await tick();
  assert.equal(Atomics.load(head, 0), 45);
  processor.destroy();
  assert.equal(slabBuf.destroyed, true, 'processor.destroy() destroys pooled slabs');
});

// ---------------------------------------------------------------------------
// 4. Slab overflow sealing, encoder switch sealing & oversize (>4 MiB) fallback
// ---------------------------------------------------------------------------

test('slab overflow seals current slab and opens fresh slab; >4 MiB falls back to ReadbackStagingPool', async () => {
  const mock = createSlabMockDevice();
  const enc1 = mock.makeEncoder('enc1');
  const enc2 = mock.makeEncoder('enc2');
  const batcher = createReadbackSlabBatcher({ minSlabBytes: 1024, maxSlabBytes: 4096, maxTotalBytes: 16384 });
  const memory = new SharedArrayBuffer(32768);
  const host = {
    _guestMemory: memory,
    _inFlightReadbackMaps: 0,
    readbackStats: { requested: 0, delivered: 0, failed: 0, bytes: 0 },
  };

  // Two 600 B requests on enc1: first opens 1024 B slab (0..600), second overflows -> seals slab 1, opens slab 2.
  const a1 = batcher.allocate(mock.device, enc1, { kind: 'buffer', seq: 1, size: 600, dstAddr: 256, doneAddr: 0 }, { skip: 0, stagingSize: 600 }, 4);
  const a2 = batcher.allocate(mock.device, enc1, { kind: 'buffer', seq: 2, size: 600, dstAddr: 1024, doneAddr: 0 }, { skip: 0, stagingSize: 600 }, 4);
  assert.ok(a1 && a2);
  assert.notStrictEqual(a1.slab, a2.slab, 'overflow seals first slab and opens fresh slab');
  assert.equal(a1.offset, 0);
  assert.equal(a2.offset, 0);

  // Switching to enc2 seals slab 2 and opens slab 3.
  const a3 = batcher.allocate(mock.device, enc2, { kind: 'buffer', seq: 3, size: 100, dstAddr: 2048, doneAddr: 0 }, { skip: 0, stagingSize: 100 }, 4);
  assert.notStrictEqual(a3.slab, a2.slab, 'different encoder seals prior slab');

  // Oversize (> maxSlabBytes = 4096) cleanly returns null so caller uses single-buffer fallback.
  const over = batcher.allocate(mock.device, enc2, { kind: 'buffer', seq: 4, size: 8192, dstAddr: 4096, doneAddr: 0 }, { skip: 0, stagingSize: 8192 }, 4);
  assert.equal(over, null);
  assert.equal(batcher.getStats().oversizeFallbacks, 1);

  // Fill slab contents and deliver via startBatch.
  a1.buffer.contents.fill(0x11, 0, 600);
  a2.buffer.contents.fill(0x22, 0, 600);
  a3.buffer.contents.fill(0x33, 0, 100);
  const entries = [
    { req: a1.slabEntry.req, slab: a1.slab, slabEntry: a1.slabEntry },
    { req: a2.slabEntry.req, slab: a2.slab, slabEntry: a2.slabEntry },
    { req: a3.slabEntry.req, slab: a3.slab, slabEntry: a3.slabEntry },
  ];
  batcher.startBatch(host, entries, true, null);
  assert.equal(mock.mapCalls.length, 3);
  assert.equal(host._inFlightReadbackMaps, 3);
  mock.resolveAllMaps();
  await tick();

  assert.equal(host._inFlightReadbackMaps, 0);
  assert.equal(host.readbackStats.delivered, 3);
  assert.equal(Atomics.load(new Uint32Array(memory, 0, 1), 0), 3);
  assert.equal(new Uint8Array(memory, 256, 600).every((v) => v === 0x11), true);
  assert.equal(new Uint8Array(memory, 1024, 600).every((v) => v === 0x22), true);
  assert.equal(new Uint8Array(memory, 2048, 100).every((v) => v === 0x33), true);
  batcher.destroyAll();
});

// ---------------------------------------------------------------------------
// 5. GuestMemoryViewCache invalidation & multi-doneAddr coalescing
// ---------------------------------------------------------------------------

test('GuestMemoryViewCache invalidates on buffer identity change and Wasm memory growth; coalesces multiple doneAddrs', async () => {
  const cache = new GuestMemoryViewCache();
  const ab1 = new ArrayBuffer(256);
  const v1 = cache.resolve(ab1);
  const u8First = v1._u8;
  assert.strictEqual(cache.resolve(ab1)._u8, u8First, 'same buffer reuses cached Uint8Array');

  const ab2 = new ArrayBuffer(256);
  assert.notStrictEqual(cache.resolve(ab2)._u8, u8First, 'new buffer identity invalidates cache');

  // Growable SharedArrayBuffer (Wasm memory.grow simulation)
  const growSab = new SharedArrayBuffer(1024, { maxByteLength: 4096 });
  const vg1 = cache.resolve(growSab);
  assert.equal(vg1._u8.byteLength, 1024);
  growSab.grow(2048);
  const vg2 = cache.resolve(growSab);
  assert.equal(vg2._u8.byteLength, 2048, 'grown SharedArrayBuffer invalidates cached views');

  // Coalesce across 2 distinct doneAddrs in one slab batch.
  const mock = createSlabMockDevice();
  const enc = mock.makeEncoder('multi-done');
  const batcher = createReadbackSlabBatcher();
  const host = {
    _guestMemory: growSab,
    _inFlightReadbackMaps: 0,
    readbackStats: { requested: 0, delivered: 0, failed: 0, bytes: 0 },
  };
  const d1 = initDoneBlock(growSab, 0, 16);
  const d2 = initDoneBlock(growSab, 128, 16);
  const entries = [];
  for (let i = 1; i <= 6; i += 1) {
    const doneAddr = i % 2 === 0 ? 128 : 0;
    const req = { kind: 'buffer', seq: i, size: 8, dstAddr: 512 + i * 16, doneAddr };
    const alloc = batcher.allocate(mock.device, enc, req, { skip: 0, stagingSize: 8 }, 4);
    alloc.buffer.contents.fill(i, alloc.offset, alloc.offset + 8);
    entries.push({ req, slab: alloc.slab, slabEntry: alloc.slabEntry });
  }
  batcher.startBatch(host, entries, true, null);
  mock.resolveAllMaps();
  await tick();
  assert.equal(Atomics.load(d1.head, 0), 3);
  assert.equal(Atomics.load(d2.head, 0), 3);
  assert.equal(d1.slotsView[1], 1);
  assert.equal(d1.slotsView[3], 3);
  assert.equal(d1.slotsView[5], 5);
  assert.equal(d2.slotsView[2], 2);
  assert.equal(d2.slotsView[4], 4);
  assert.equal(d2.slotsView[6], 6);
  batcher.destroyAll();
});

// ---------------------------------------------------------------------------
// 6. readback_stall_trace.js compatibility + error/eviction/device-loss handling
// ---------------------------------------------------------------------------

test('readback_stall_trace.js tracks batched entries accurately with _inFlightReadbackMaps === 1', async () => {
  let fakeNow = 100;
  const mock = createSlabMockDevice();
  const enc = mock.makeEncoder('traced');
  const processor = new WgpuCommandProcessor(mock.device, null, {});
  const trace = rbTraceMod.installIfEnabled(processor, true, { now: () => fakeNow, summaryEveryMs: 0 });
  const memory = new SharedArrayBuffer(16384);
  processor.attachGuestMemory(memory);
  const src = mock.device.createBuffer({ size: 256, usage: 0 });
  src.contents.fill(0x7e);
  processor.buffers.set(1, src);

  for (let seq = 1; seq <= 12; seq += 1) {
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      bufferPayload({ seq, bufferId: 1, srcOffset: 0, size: 8, dstAddr: 256 + seq * 16, doneAddr: 64 }),
      0,
      40
    );
  }
  fakeNow = 110;
  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) c.run({ encoder: enc, endPass: () => {} });
  processor._startRecordedReadbacks(true);
  assert.equal(processor._inFlightReadbackMaps, 1);

  // Enter idle drain end so maps gap is recorded, then land the single slab map.
  trace.drainEnd(processor, 105, 512);
  fakeNow = 135;
  mock.resolveAllMaps();
  await tick();
  fakeNow = 235;
  trace.drainStart(processor);

  const summary = trace.takeSummary(processor, fakeNow);
  assert.equal(summary.readbacks.decoded, 12);
  assert.equal(summary.readbacks.submitted, 12);
  assert.equal(summary.readbacks.delivered, 12);
  assert.equal(summary.readbacks.mapsInFlightMax, 1);
  assert.equal(summary.gapMs.maps, 25, 'maps gap ends as soon as the single slab map lands');
  assert.equal(summary.gapMs.none, 100, 'remaining idle time re-classified as none');
  processor.destroy();
});

test('slab batcher handles submitted=false, mapAsync rejection, partial eviction, and device loss safely', async () => {
  const mock = createSlabMockDevice();
  const enc = mock.makeEncoder('err');
  const processor = new WgpuCommandProcessor(mock.device, null, {});
  const memory = new SharedArrayBuffer(16384);
  processor.attachGuestMemory(memory);
  const { head, slotsView } = initDoneBlock(memory, 64, 32);
  const src = mock.device.createBuffer({ size: 256, usage: 0 });
  processor.buffers.set(1, src);

  // 1. submitted=false completes all entries as failed and destroys the slab buffer.
  for (let seq = 1; seq <= 3; seq += 1) {
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      bufferPayload({ seq, bufferId: 1, srcOffset: 0, size: 8, dstAddr: 512 + seq * 16, doneAddr: 64 }),
      0,
      40
    );
  }
  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) c.run({ encoder: enc, endPass: () => {} });
  const slabBuf1 = mock.createdBuffers[mock.createdBuffers.length - 1];
  processor._startRecordedReadbacks(false);
  assert.equal(slabBuf1.destroyed, true);
  assert.equal(Atomics.load(head, 0), 3);
  assert.equal(processor.readbackStats.failed, 3);

  // 2. mapAsync rejection fails all entries and destroys the slab.
  processor._passCommands = [];
  for (let seq = 4; seq <= 6; seq += 1) {
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      bufferPayload({ seq, bufferId: 1, srcOffset: 0, size: 8, dstAddr: 512 + seq * 16, doneAddr: 64 }),
      0,
      40
    );
  }
  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) c.run({ encoder: enc, endPass: () => {} });
  const slabBuf2 = mock.createdBuffers[mock.createdBuffers.length - 1];
  processor._startRecordedReadbacks(true);
  mock.pendingMaps.splice(0).forEach((m) => m.reject(new Error('device lost')));
  await tick();
  assert.equal(slabBuf2.destroyed, true);
  assert.equal(Atomics.load(head, 0), 6);
  assert.equal(slotsView[5], 5);
  assert.equal(processor._inFlightReadbackMaps, 0);

  // 3. Stale-generation in-flight slab after resetForDeviceLoss is destroyed instead of re-pooled.
  processor._passCommands = [];
  for (let seq = 7; seq <= 8; seq += 1) {
    processor._handleReadback(
      OPCODES.READBACK_BUFFER,
      bufferPayload({ seq, bufferId: 1, srcOffset: 0, size: 8, dstAddr: 512 + seq * 16, doneAddr: 64 }),
      0,
      40
    );
  }
  for (const c of processor._passCommands.filter((c) => c.type === 'readback')) c.run({ encoder: enc, endPass: () => {} });
  const slabBuf3 = mock.createdBuffers[mock.createdBuffers.length - 1];
  processor._startRecordedReadbacks(true);
  processor._presentSurface.resetForDeviceLoss(processor);
  mock.resolveAllMaps();
  await tick();
  assert.equal(slabBuf3.destroyed, true, 'stale-generation slab must be destroyed, not re-pooled');
  assert.equal(processor._readbackSlabBatcher.getStats().poolStats.pooledCount, 0);
  processor.destroy();
});

// ---------------------------------------------------------------------------
// 7. SubmitBatcher.flush() immediate readback map start
// ---------------------------------------------------------------------------

test('SubmitBatcher.flush() starts recorded readbacks immediately on mid-frame submit and skips open-encoder readbacks on write cut', () => {
  const events = [];
  const queue = {
    submit(cbs) { events.push(`submit:${cbs.join(',')}`); },
    writeBuffer() { events.push('writeBuffer'); },
  };
  const openEncoder = { id: 'openEnc' };
  const finishedEncoder = { id: 'finishedEnc' };
  const proc = {
    frameCount: 0,
    _presentState: { encoder: finishedEncoder, lastFinishedEncoder: null },
    _recordedReadbacks: [{ req: { seq: 1 }, encoder: finishedEncoder }],
    _startRecordedReadbacks(submitted) {
      events.push(`startReadbacks:${submitted}:${this._recordedReadbacks.length}`);
      this._recordedReadbacks = [];
    },
    _flushPresent() {},
    _drainDeferredGpuDestroys() {},
  };

  const batcher = submitBatchMod.installIfEnabled({ queue }, proc, 2, { log: () => {} });
  batcher.defer('cb1');
  assert.deepEqual(events, [], 'cb1 held until batch hits maxBuffers=2');
  batcher.defer('cb2'); // triggers flush('full')
  assert.deepEqual(events, ['submit:cb1,cb2', 'startReadbacks:true:1'], 'flush(full) starts readbacks right after submit');

  // If writeBuffer forces flush('write') while openEncoder holds an unsubmitted readback, do NOT map early!
  events.length = 0;
  proc._presentState.encoder = openEncoder;
  proc._presentState.lastFinishedEncoder = finishedEncoder;
  proc._recordedReadbacks = [{ req: { seq: 2 }, encoder: openEncoder }];
  batcher.defer('cb3');
  queue.writeBuffer();
  assert.deepEqual(events, ['submit:cb3', 'writeBuffer'], 'write cut skips unsubmitted open-encoder readback');
  assert.equal(proc._recordedReadbacks.length, 1);

  // Once only finished-encoder readbacks are pending, flush('write') starts them right away!
  events.length = 0;
  proc._recordedReadbacks = [{ req: { seq: 3 }, encoder: finishedEncoder }];
  batcher.defer('cb4');
  queue.writeBuffer();
  assert.deepEqual(events, ['submit:cb4', 'startReadbacks:true:1', 'writeBuffer']);
});

// ---------------------------------------------------------------------------
// 8. Narrow readbackFlushNeedsSwapchain
// ---------------------------------------------------------------------------

test('readbackFlushNeedsSwapchain returns false for non-swapchain helper ops and true for swapchain work', () => {
  const proc = { _bindGroupKinds: new Map([[10, 'compute']]) };

  // Offscreen copies, clears, query resolves, compute, and offscreen render pass -> NO swapchain needed!
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'copyBuffer' },
      { type: 'copyTexture', copyParams: { srcId: 1, dstId: 2 }, run() {} },
      { type: 'copyBufferToTexture', _wgpuMeta: { kind: 'OrderedWriteTexture' }, run() {} },
      { type: 'clearTexture', textureId: 3, _wgpuMeta: { kind: 'ClearTexture' }, run() {} },
      { type: 'resolveQuerySet', run() {} },
      { type: 'visualProbePendingSkip' },
      { type: 'setComputePipeline', pipelineId: 1 },
      { type: 'setBindGroup', bindGroupId: 10 },
      { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
      { type: 'renderState', _wgpuMeta: { kind: 'beginRenderPass' }, _decoded: { colors: [{ textureId: 5 }], depthStencil: null } },
      { type: 'setPipeline', pipelineId: 2 },
      { type: 'draw', vertexCount: 3 },
      { type: 'renderState', _wgpuMeta: { kind: 'endRenderPass' } },
      { type: 'readback', run() {} },
    ]),
    false
  );

  // Swapchain-targeted render pass -> needs swapchain!
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'renderState', _wgpuMeta: { kind: 'beginRenderPass' }, _decoded: { colors: [{ textureId: SWAPCHAIN_TEXTURE_ID }] } },
      { type: 'readback', run() {} },
    ]),
    true
  );

  // Unguarded draw (implicit swapchain pass) -> needs swapchain!
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'copyTexture', copyParams: { srcId: 1, dstId: 2 }, run() {} },
      { type: 'draw', vertexCount: 3 },
      { type: 'readback', run() {} },
    ]),
    true
  );

  // Swapchain-targeted copyTexture / clearTexture -> needs swapchain!
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'copyTexture', copyParams: { srcId: 1, dstId: SWAPCHAIN_TEXTURE_ID }, run() {} },
      { type: 'readback', run() {} },
    ]),
    true
  );
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'clearTexture', textureId: SWAPCHAIN_TEXTURE_ID, run() {} },
      { type: 'readback', run() {} },
    ]),
    true
  );

  // Unknown custom run() callback stays conservative -> true.
  assert.equal(
    readbackFlushNeedsSwapchain(proc, [
      { type: 'customOp', run() {} },
      { type: 'readback', run() {} },
    ]),
    true
  );
});

test('readbackOnly _flushPresent with copyTexture/clearTexture/copyBufferToTexture never calls ctx.getCurrentTexture()', async () => {
  const mock = createSlabMockDevice();
  mock.device.createCommandEncoder = () => mock.makeEncoder('rb-only');
  let swapchainAcquires = 0;
  const ctx = {
    getCurrentTexture() {
      swapchainAcquires += 1;
      return { width: 1280, height: 720, createView: () => ({}) };
    },
  };
  const processor = new WgpuCommandProcessor(mock.device, ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  const memory = new SharedArrayBuffer(4096);
  processor.attachGuestMemory(memory);
  const src = mock.device.createBuffer({ size: 64, usage: 0 });
  src.contents.set([1, 2, 3, 4], 0);
  processor.buffers.set(9, src);

  processor._passCommands.push(
    { type: 'copyTexture', copyParams: { srcId: 1, dstId: 2 }, run(pc) { pc.endPass(); } },
    { type: 'copyBufferToTexture', _wgpuMeta: { kind: 'OrderedWriteTexture' }, run(pc) { pc.endPass(); } },
    { type: 'clearTexture', textureId: 2, _wgpuMeta: { kind: 'ClearTexture' }, run(pc) { pc.endPass(); } }
  );
  processor._handleReadback(
    OPCODES.READBACK_BUFFER,
    bufferPayload({ seq: 1, bufferId: 9, srcOffset: 0, size: 4, dstAddr: 128, doneAddr: 32 }),
    0,
    40
  );
  processor._flushReadbacksNow();
  assert.equal(swapchainAcquires, 0, 'offscreen copies/clears before readback must not acquire swapchain');
  mock.resolveAllMaps();
  await tick();
  assert.deepEqual([...new Uint8Array(memory, 128, 4)], [1, 2, 3, 4]);
  processor.destroy();
});
