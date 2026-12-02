import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  WorkerPool,
  PRIORITY,
  DEFAULT_MAX_QUEUE,
  DEFAULT_MAX_BLOCKED,
  PoolTerminatedError,
  QueueFullError,
  JobAbortedError,
  WorkerStallError,
  serveWorkerPool,
} from '../web/workers/worker_pool.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const workerPoolCjs = require('../web/workers/worker_pool.js');
const gpuRecorderMod = require('../web/workers/gpu_recorder.js');
const clearTrackerMod = require('../web/workers/texture_clear_tracker.js');

const {
  GpuFrameRecorder,
  GpuTraceReplayer,
  OPCODES,
  splitTraceIntoFrames,
} = gpuRecorderMod;

const {
  DIRTY_BY,
  WRITE_CLEAR_ACTION,
  TEXTURE_USAGE_RENDER_ATTACHMENT,
  DEFAULT_MAX_TRACKED_TEXTURES,
  DEFAULT_MAX_PENDING_CLEARS,
  PendingTextureClear,
  TextureClearTracker,
} = clearTrackerMod;

function makePacket(opcode, payloadBytes = 0, fillByte = 0) {
  const out = new Uint8Array(8 + payloadBytes);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (payloadBytes > 0 && fillByte !== 0) {
    out.fill(fillByte, 8);
  }
  return out;
}

function makeHeaderOnly(opcode, payloadBytes) {
  const out = new Uint8Array(8);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  return out;
}

function concatBytes(parts) {
  let total = 0;
  for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (let i = 0; i < parts.length; i++) {
    out.set(parts[i], offset);
    offset += parts[i].byteLength;
  }
  return out;
}

function makeWriteTexturePacket(textureId, texelBytes) {
  const payloadBytes = 48 + texelBytes;
  const out = new Uint8Array(8 + payloadBytes);
  const view = new DataView(out.buffer);
  view.setUint16(0, OPCODES.WRITE_TEXTURE, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  view.setUint32(8, textureId, true);
  view.setUint32(12, 0, true); // mipLevel
  view.setUint32(28, 16, true); // width
  view.setUint32(32, 16, true); // height
  view.setUint32(36, 1, true); // depthOrArrayLayers
  view.setUint32(40, 256, true); // bytesPerRow
  view.setUint32(44, 16, true); // rowsPerImage
  view.setUint32(48, texelBytes, true); // dataLen
  return out;
}

function createFakeClock() {
  let nowMs = 1000;
  let nextId = 1;
  const timers = new Map();
  return {
    now: () => nowMs,
    get pending() {
      return timers.size;
    },
    setTimeout(fn, ms) {
      const id = nextId++;
      timers.set(id, { fn, at: nowMs + Math.max(0, ms || 0), interval: null });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    setInterval(fn, ms) {
      const id = nextId++;
      const step = Math.max(1, ms || 1);
      timers.set(id, { fn, at: nowMs + step, interval: step });
      return id;
    },
    clearInterval(id) {
      timers.delete(id);
    },
    advance(ms) {
      const target = nowMs + ms;
      for (;;) {
        let soonestId = null;
        let soonest = null;
        for (const [id, entry] of timers) {
          if (entry.at <= target && (!soonest || entry.at < soonest.at)) {
            soonestId = id;
            soonest = entry;
          }
        }
        if (!soonest) break;
        nowMs = soonest.at;
        if (soonest.interval !== null) {
          soonest.at = nowMs + soonest.interval;
        } else {
          timers.delete(soonestId);
        }
        soonest.fn();
      }
      nowMs = target;
    },
  };
}

function createMockWorker(opts = {}) {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    get listenerCount() {
      let total = 0;
      for (const set of listeners.values()) total += set.size;
      return total;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (set) set.delete(fn);
    },
    emit(type, ev) {
      const set = listeners.get(type);
      if (!set) return;
      for (const fn of [...set]) fn(ev);
    },
    reply(data) {
      this.emit('message', { data });
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
      if (opts.autoPong && msg && msg.__watchdogPing === true) {
        this.reply({ __watchdogPong: true, pingId: msg.pingId });
      }
    },
    terminate() {
      terminated = true;
      if (opts.rejectTerminate) {
        return Promise.reject(new Error('worker terminate rejected'));
      }
    },
  };
}

function detachArrayBufferNode20Safe(ab) {
  // structuredClone with transfer works identically in Node 20 and Node 24+ (no Node 21+ .transfer()).
  structuredClone(ab, { transfer: [ab] });
  return ab;
}

// ============================================================================
// 1. texture_clear_tracker.js hardening
// ============================================================================

test('texture_clear_tracker: bounded maxTrackedTextures & maxPendingClears evictions stay lossless and release GPUTexture refs', () => {
  assert.equal(DEFAULT_MAX_TRACKED_TEXTURES, 16384);
  assert.equal(DEFAULT_MAX_PENDING_CLEARS, 4096);
  assert.throws(() => new TextureClearTracker({ maxTrackedTextures: 0 }), RangeError);
  assert.throws(() => new TextureClearTracker({ maxPendingClears: -1 }), RangeError);

  const evictedPendingIds = [];
  const tracker = new TextureClearTracker({
    maxTrackedTextures: 4,
    maxPendingClears: 2,
    onEvictPendingClear(id, pending) {
      evictedPendingIds.push({ id, hadInfo: pending.info !== null });
    },
  });

  // Register 6 clean textures -> bounded at 4, evicted textures conservatively report isClean === false.
  for (let id = 1; id <= 6; id += 1) {
    tracker.registerTexture(id, { usage: 0x06 });
  }
  assert.equal(tracker.trackedCount, 4);
  assert.equal(tracker.getStats().trackedEvictions, 2);
  assert.equal(tracker.isClean(1), false, 'evicted texture must conservatively report unclean');
  assert.equal(tracker.isClean(2), false);
  assert.equal(tracker.isClean(6), true);

  // Schedule 3 pending clears with maxPendingClears=2 -> oldest pending clear evicted, info ref broken, ID marked dirty.
  const gpuTexA = { handle: 'A' };
  const gpuTexB = { handle: 'B' };
  const gpuTexC = { handle: 'C' };
  tracker.markDirty(3, DIRTY_BY.CPU_WRITE);
  tracker.markDirty(4, DIRTY_BY.CPU_WRITE);
  tracker.markDirty(5, DIRTY_BY.CPU_WRITE);

  const s3 = tracker.scheduleClear(3, { width: 8, height: 8, info: { texture: gpuTexA } });
  const s4 = tracker.scheduleClear(4, { width: 8, height: 8, info: { texture: gpuTexB } });
  const s5 = tracker.scheduleClear(5, { width: 8, height: 8, info: { texture: gpuTexC } });
  assert.equal(s3.scheduled, true);
  assert.equal(s4.scheduled, true);
  assert.equal(s5.scheduled, true);

  assert.equal(tracker.pendingCount, 2);
  assert.equal(tracker.hasPendingClear(3), false);
  assert.equal(tracker.hasPendingClear(4), true);
  assert.equal(tracker.hasPendingClear(5), true);
  assert.equal(s3.pending.info, null, 'evicted pending clear must null info reference');
  assert.equal(tracker.isClean(3), false, 'evicted pending clear texture must remain dirty');
  assert.deepEqual(evictedPendingIds, [{ id: 3, hadInfo: true }]);
  assert.equal(tracker.getStats().pendingClearEvictions, 1);

  // When _states evicts, it prefers evicting entries without pending clears (so 4 and 5 stay tracked).
  tracker.registerTexture(7, { usage: 0x06 });
  tracker.registerTexture(8, { usage: 0x06 });
  assert.equal(tracker.trackedCount, 4);
  assert.equal(tracker.hasPendingClear(4), true);
  assert.equal(tracker.hasPendingClear(5), true);
});

test('texture_clear_tracker: destroyTexture(id), same-ID re-creation, onDeviceLost(), clear(), and post-destroy guards', () => {
  const tracker = new TextureClearTracker();
  const mockTex1 = { label: 'tex1' };
  const mockTex2 = { label: 'tex2' };

  tracker.registerTexture(42, { usage: 0x06 });
  tracker.markDirty(42, DIRTY_BY.CPU_WRITE);
  const sched1 = tracker.scheduleClear(42, { width: 16, height: 16, info: { texture: mockTex1 } });
  assert.equal(tracker.hasPendingClear(42), true);

  // Same-ID re-creation without explicit destroy must drop stale pending clear, release info, and reset clean state.
  tracker.registerTexture(42, { usage: 0x06 });
  assert.equal(tracker.hasPendingClear(42), false);
  assert.equal(sched1.pending.info, null);
  assert.equal(tracker.isClean(42), true);
  assert.equal(tracker.getDirtyMask(42), DIRTY_BY.NONE);

  // Re-creation as GPU-writable marks GPU_WRITABLE immediately.
  tracker.registerTexture(42, { usage: TEXTURE_USAGE_RENDER_ATTACHMENT });
  assert.equal(tracker.isClean(42), false);
  assert.equal(tracker.getDirtyMask(42), DIRTY_BY.GPU_WRITABLE);

  // destroyTexture(id) removes both state and pending clear and releases info reference.
  const sched2 = tracker.scheduleClear(42, {
    width: 16,
    height: 16,
    usage: TEXTURE_USAGE_RENDER_ATTACHMENT,
    info: { texture: mockTex2 },
  });
  assert.equal(tracker.pendingCount, 1);
  tracker.destroyTexture(42);
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(sched2.pending.info, null);
  assert.equal(tracker.isClean(42), false);

  // onDeviceLost() resets all state + pending clears, breaks info refs, increments deviceLostResets, and stays usable.
  tracker.registerTexture(100, { usage: 0x06 });
  tracker.markDirty(100, DIRTY_BY.CPU_WRITE);
  const schedLost = tracker.scheduleClear(100, { width: 8, height: 8, info: { texture: { id: 100 } } });
  tracker.onDeviceLost();
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(schedLost.pending.info, null);
  assert.equal(tracker.getStats().deviceLostResets, 1);

  // Usable on replacement GPUDevice after onDeviceLost().
  tracker.registerTexture(100, { usage: 0x06 });
  assert.equal(tracker.isClean(100), true);

  // clear() resets tracked states & pending clears cleanly.
  tracker.clear({ resetCounters: true });
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(tracker.getStats().deviceLostResets, 0);

  // destroy() permanently prevents further state/pending-clear insertion.
  tracker.destroy();
  tracker.registerTexture(200, { usage: 0x06 });
  tracker.markDirty(200, DIRTY_BY.CPU_WRITE);
  const evalAfterDestroy = tracker.evaluateClear(200, { width: 8, height: 8 });
  const schedAfterDestroy = tracker.scheduleClear(200, { width: 8, height: 8 });
  assert.equal(evalAfterDestroy.reason, 'destroyed');
  assert.equal(schedAfterDestroy.scheduled, false);
  assert.equal(schedAfterDestroy.reason, 'destroyed');
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
});

test('texture_clear_tracker: zero-alloc O(1) subresource coverage for 3D, cubemap, 2D array & mip chains + buffer reuse', () => {
  // 1) Cubemap (dimension='cube' defaults to 6 faces) with 3 mips = 18 subresources.
  const cube = new PendingTextureClear({
    dimension: 'cube',
    width: 16,
    height: 16,
    mipLevelCount: 3,
  });
  assert.equal(cube.depthOrArrayLayers, 6);
  assert.equal(cube.subresourceCount(), 18);
  assert.equal(cube.pendingSubresources(), 18);
  assert.equal(cube.isPending(), true);

  // Negative/NaN origins conservatively request flush without corrupting _covered.
  assert.equal(cube.noteWrite(0, -1, 0, 0, 16, 16, 1, false), false);
  assert.equal(cube.noteWrite(0, 0, NaN, 0, 16, 16, 1, false), false);
  assert.equal(cube.pendingSubresources(), 18);

  // Cover all 6 faces across all 3 mips; duplicate writes must never double-decrement!
  for (let mip = 0; mip < 3; mip += 1) {
    const dim = 16 >>> mip;
    for (let face = 0; face < 6; face += 1) {
      assert.equal(cube.noteWrite(mip, 0, 0, face, dim, dim, 1, true), true);
      // Duplicate write to same face/mip is a no-op.
      assert.equal(cube.noteWrite(mip, 0, 0, face, dim, dim, 1, true), true);
    }
  }
  assert.equal(cube.pendingSubresources(), 0);
  assert.equal(cube.isPending(), false);
  assert.equal(cube.planZeroCopies().copies.length, 0);

  // Re-resetting to a smaller 2D array reuses the existing Uint32Array with zero reallocation!
  const backingBefore = cube._covered;
  cube.reset({
    dimension: '2d-array',
    width: 8,
    height: 8,
    depthOrArrayLayers: 4,
    mipLevelCount: 2,
  });
  assert.equal(cube._covered, backingBefore, 'reset to smaller subresource count must reuse _covered Uint32Array');
  assert.equal(cube.pendingSubresources(), 8);

  // Row-by-row prefix coverage on 2D array layers 0..3 of mip 0, then full mip 1.
  assert.equal(cube.noteWrite(0, 0, 0, 0, 8, 4, 4, false), true);
  assert.equal(cube.pendingSubresources(), 8, 'half-covered layers are still pending');
  assert.equal(cube.noteWrite(0, 0, 4, 0, 8, 4, 4, false), true);
  assert.equal(cube.pendingSubresources(), 4, '4 mip-0 layers finished');
  assert.equal(cube.noteWrite(1, 0, 0, 0, 4, 4, 4, false), true);
  assert.equal(cube.pendingSubresources(), 0);
  assert.equal(cube.isPending(), false);

  // 2) 3D texture mip chain (8x8x4, 3 mips -> depths 4, 2, 1).
  const tracker = new TextureClearTracker();
  tracker.registerTexture(9, { usage: 0x06 });
  tracker.markDirty(9, DIRTY_BY.CPU_WRITE);
  const s3d = tracker.scheduleClear(9, {
    dimension: '3d',
    width: 8,
    height: 8,
    depthOrArrayLayers: 4,
    mipLevelCount: 3,
    info: { texture: { id: 9 } },
  });
  assert.equal(s3d.pending.pendingSubresources(), 3);
  // Slice-by-slice coverage on mip 0 (0..2 then 2..4), full on mip 1 (depth 2), full on mip 2 (depth 1).
  assert.equal(tracker.noteWriteArgs(9, 0, 0, 0, 0, 8, 8, 2, false), WRITE_CLEAR_ACTION.ELIDED_PARTIAL);
  assert.equal(s3d.pending.pendingSubresources(), 3);
  assert.equal(tracker.noteWriteArgs(9, 0, 0, 0, 2, 8, 8, 2, false), WRITE_CLEAR_ACTION.ELIDED_PARTIAL);
  assert.equal(s3d.pending.pendingSubresources(), 2);
  assert.equal(tracker.noteWriteArgs(9, 1, 0, 0, 0, 4, 4, 2, false), WRITE_CLEAR_ACTION.ELIDED_PARTIAL);
  assert.equal(s3d.pending.pendingSubresources(), 1);
  assert.equal(tracker.noteWriteArgs(9, 2, 0, 0, 0, 2, 2, 1, false), WRITE_CLEAR_ACTION.ELIDED_ALL);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(s3d.pending.info, null, 'ELIDED_ALL must release strong info ref');

  // 3) Malformed giant mipLevelCount is safely clamped without OOM allocation.
  const clamped = new PendingTextureClear({ width: 64, height: 64, mipLevelCount: 999999, depthOrArrayLayers: 1 });
  assert.ok(clamped.mipLevelCount <= 32);
  assert.ok(clamped._covered.length <= 32);
});

// ============================================================================
// 2. gpu_recorder.js hardening
// ============================================================================

test('gpu_recorder: strictly bounded pending/ring memory against oversized BeginFrame, out-of-frame & skip-frame floods', () => {
  // 1) Ring mode: 100 MiB oversized BeginFrame header split across chunks must NEVER buffer in _pendingChunks.
  const ringRec = new GpuFrameRecorder({ autoStart: true, maxFrames: 4, maxBytes: 4096 });
  const hugeBeginHeader = makeHeaderOnly(OPCODES.BEGIN_FRAME, 100 * 1024 * 1024);
  const filler64k = new Uint8Array(65536);

  // Split header 4 + 4 bytes, followed by filler chunks (no RAM accumulation).
  ringRec.recordChunk(hugeBeginHeader.subarray(0, 4));
  assert.equal(ringRec._pendingBytes, 4);
  ringRec.recordChunk(concatBytes([hugeBeginHeader.subarray(4), filler64k]));
  assert.equal(ringRec._pendingBytes, 0, 'oversized BeginFrame must stream-skip instead of buffering in _pendingChunks');
  assert.equal(ringRec._skipBytesRemaining, 100 * 1024 * 1024 - 65536);
  assert.equal(ringRec.getStats().recordedBytes, 0);

  // 2) stopOnBudget: true with giant out-of-frame packet (before BeginFrame) must NOT buffer in _pendingChunks.
  const budgetRec = new GpuFrameRecorder();
  budgetRec.startCapture({ startFrame: 0, maxFrames: 2, maxBytes: 2048, stopOnBudget: true });
  const hugeOutOfFrameHeader = makeHeaderOnly(OPCODES.WRITE_BUFFER, 50 * 1024 * 1024);
  budgetRec.recordChunk(concatBytes([hugeOutOfFrameHeader, filler64k]));
  assert.equal(budgetRec._pendingBytes, 0, 'out-of-frame packet in stopOnBudget mode must stream-skip');
  assert.equal(budgetRec._skipBytesRemaining, 50 * 1024 * 1024 - 65536);

  // 3) stopOnBudget: true with startFrame: 2 and giant skipped-frame WriteBuffer must NOT buffer in _pendingChunks.
  const skipRec = new GpuFrameRecorder();
  skipRec.startCapture({ startFrame: 2, maxFrames: 2, maxBytes: 2048, stopOnBudget: true });
  const skipFrameStart = concatBytes([
    makePacket(OPCODES.BEGIN_FRAME, 0),
    makeHeaderOnly(OPCODES.WRITE_BUFFER, 25 * 1024 * 1024),
    filler64k,
  ]);
  skipRec.recordChunk(skipFrameStart);
  assert.equal(skipRec._pendingBytes, 0, 'skipped-frame packet in stopOnBudget mode must stream-skip');
  assert.equal(skipRec._skipBytesRemaining, 25 * 1024 * 1024 - 65536);
  assert.equal(skipRec.getStats().recordedBytes, 0);

  // 4) Coalesced contiguous packet copy preserves byte-exact trace across multi-frame chunks + skipped large uploads.
  const exactRec = new GpuFrameRecorder({
    autoStart: true,
    maxFrames: 4,
    maxBytes: 16384,
    skipWriteTextureAboveBytes: 128,
  });
  const begin = makePacket(OPCODES.BEGIN_FRAME, 0);
  const draw1 = makePacket(OPCODES.DRAW, 16, 0xaa);
  const draw2 = makePacket(OPCODES.DRAW, 16, 0xbb);
  const hugeTex = makeWriteTexturePacket(7, 512);
  const present = makePacket(OPCODES.PRESENT, 0);
  const unclosedBegin = makePacket(OPCODES.BEGIN_FRAME, 0);
  const unclosedDraw = makePacket(OPCODES.DRAW, 16, 0xcc);

  // Unclosed frame followed by real frame with large upload in the middle -> exact frame bytes minus hugeTex.
  const stream = concatBytes([unclosedBegin, unclosedDraw, begin, draw1, hugeTex, draw2, present]);
  const res = exactRec.recordChunk(stream);
  assert.equal(res.completedFrames, 1);
  assert.equal(res.skippedLargeUploadPackets, 1);
  assert.deepEqual(exactRec.exportTraceBytes(), concatBytes([begin, draw1, draw2, present]));
});

test('gpu_recorder: Node-20-safe detached ArrayBuffer / Uint8Array / DataView handling across inactive, active, spike & replay paths', () => {
  // Real detached ArrayBuffer + views (using structuredClone transfer, Node 20 safe).
  const ab1 = new ArrayBuffer(64);
  const u8Detached = new Uint8Array(ab1);
  const dvDetached = new DataView(ab1);
  detachArrayBufferNode20Safe(ab1);

  // Simulate Node 20 detached ArrayBuffer where `.detached` property does not exist!
  const ab2 = new ArrayBuffer(32);
  const dvNode20 = new DataView(ab2);
  detachArrayBufferNode20Safe(ab2);
  Object.defineProperty(ab2, 'detached', { value: undefined, configurable: true });

  const rec = new GpuFrameRecorder({ maxBytes: 4096 });

  // 1) Inactive fast path must never throw on detached DataView / ArrayBuffer / Uint8Array and returns frozen singleton.
  const r1 = rec.recordChunk(dvDetached);
  const r2 = rec.recordChunk(dvNode20);
  const r3 = rec.recordChunk(ab1);
  const r4 = rec.recordChunk(ab2);
  const r5 = rec.recordChunk(u8Detached);
  assert.equal(Object.isFrozen(r1), true);
  assert.equal(r1, r2);
  assert.equal(r2, r3);
  assert.equal(r3, r4);
  assert.equal(r4, r5);
  assert.equal(rec.getStats().bypassedPackets, 0, 'detached 0-byte buffers must not count as bypassed packets');

  // 2) Active recording mode treats detached buffers safely as 0-byte no-op without throwing.
  rec.start();
  assert.equal(rec.recordChunk(ab1).recordedBytes, 0);
  assert.equal(rec.recordChunk(ab2).recordedBytes, 0);
  assert.equal(rec.recordChunk(dvDetached).recordedBytes, 0);
  assert.equal(rec.recordChunk(dvNode20).recordedBytes, 0);
  assert.equal(rec.recordChunk(u8Detached).recordedBytes, 0);
  rec.stop();

  // 3) Spike-trigger mode treats detached buffers safely without throwing.
  rec.enableSpikeTrigger({ budgetMs: 33.333, maxSnapshots: 2 });
  rec.beginFrame();
  assert.equal(rec.recordChunk(dvNode20).recordedBytes, 0);
  assert.equal(rec.recordChunk(ab2).recordedBytes, 0);
  assert.equal(rec.endFrame(50).captured, false);
  rec.disableSpikeTrigger();

  // 4) Interceptor handles detached DataView cleanly in both inactive and active modes.
  let execCalls = 0;
  const proc = {
    executeCommandBuffer() {
      execCalls += 1;
      return 'ok';
    },
  };
  const interceptor = rec.createInterceptor(proc);
  assert.equal(proc.executeCommandBuffer(dvNode20), 'ok');
  rec.start();
  assert.equal(proc.executeCommandBuffer(dvDetached), 'ok');
  assert.equal(execCalls, 2);
  interceptor.detach();

  // 5) splitTraceIntoFrames & GpuTraceReplayer.loadTrace handle detached buffers safely.
  assert.deepEqual(splitTraceIntoFrames(ab1), []);
  assert.deepEqual(splitTraceIntoFrames(dvNode20), []);
  const replayer = new GpuTraceReplayer();
  replayer.loadTrace(dvNode20);
  assert.equal(replayer.getFrameCount(), 0);
});

test('gpu_recorder: onDeviceLost() preserves completed frames while dropping partial buffers; destroy() detaches interceptors & blocks reuse; replayer error cap', () => {
  const rec = new GpuFrameRecorder({ autoStart: true, maxFrames: 4, maxBytes: 4096 });
  const frame1 = concatBytes([makePacket(OPCODES.BEGIN_FRAME), makePacket(OPCODES.DRAW, 16), makePacket(OPCODES.PRESENT)]);
  const partialFrame2 = concatBytes([makePacket(OPCODES.BEGIN_FRAME), makePacket(OPCODES.DRAW, 16)]);

  rec.recordChunk(frame1);
  rec.recordChunk(partialFrame2);
  assert.equal(rec.getStats().frameCount, 1);
  assert.ok(rec._activeFrame !== null);

  // onDeviceLost discards partial mid-frame state while preserving frame1 for post-mortem export!
  rec.onDeviceLost();
  assert.equal(rec._activeFrame, null);
  assert.equal(rec._pendingBytes, 0);
  assert.equal(rec._spikeStagingBuf, null);
  assert.equal(rec.getStats().frameCount, 1);
  assert.deepEqual(rec.exportTraceBytes(), frame1);

  // Attach an interceptor, then call destroy() -> interceptor auto-detaches & post-destroy methods are no-ops.
  const origExec = () => 'executed';
  const proc = { executeCommandBuffer: origExec };
  const handle = rec.createInterceptor(proc);
  assert.equal(handle.isAttached(), true);
  assert.notEqual(proc.executeCommandBuffer, origExec);

  rec.destroy();
  assert.equal(handle.isAttached(), false);
  assert.equal(proc.executeCommandBuffer, origExec, 'destroy() must restore intercepted processor method');

  rec.start();
  rec.startCapture({ maxFrames: 10 });
  rec.enableSpikeTrigger({ budgetMs: 16 });
  rec.beginFrame();
  assert.equal(rec.isRecording(), false);
  assert.equal(rec.isSpikeTriggerEnabled(), false);
  assert.equal(rec.recordChunk(frame1).recordedBytes, 0);
  const lateHandle = rec.createInterceptor(proc);
  assert.equal(lateHandle.isAttached(), false);
  assert.equal(proc.executeCommandBuffer, origExec);

  // GpuTraceReplayer caps _replayErrors to avoid unbounded growth under repeated failures.
  const replayer = new GpuTraceReplayer();
  replayer.loadTrace(frame1);
  const failingProc = {
    executeBatch() {
      throw new Error('boom');
    },
  };
  for (let i = 0; i < 400; i += 1) {
    replayer.replayFrame(0, failingProc);
  }
  const summary = replayer.getSummary();
  assert.equal(summary.replay.failedFrames, 400);
  assert.equal(summary.replay.errors.length, 256);
});

// ============================================================================
// 3. worker_pool.js hardening
// ============================================================================

test('worker_pool: bounded default maxQueue & maxBlocked caps, O(1) blocked queue admission & abort removal', async () => {
  assert.equal(DEFAULT_MAX_QUEUE, 4096);
  assert.equal(DEFAULT_MAX_BLOCKED, 4096);

  // Verify CJS require and ESM import expose identical constructors/constants.
  assert.equal(workerPoolCjs.WorkerPool, WorkerPool);
  assert.equal(workerPoolCjs.DEFAULT_MAX_QUEUE, DEFAULT_MAX_QUEUE);
  assert.equal(workerPoolCjs.DEFAULT_MAX_BLOCKED, DEFAULT_MAX_BLOCKED);
  assert.equal(globalThis.PlayGta6WorkerPool.WorkerPool, WorkerPool);

  assert.throws(() => new WorkerPool({ workerFactory: () => createMockWorker(), maxQueue: 1.5 }), RangeError);
  assert.throws(() => new WorkerPool({ workerFactory: () => createMockWorker(), maxBlocked: -1 }), RangeError);

  // Bounded overflow='wait' enforces maxBlocked cleanly instead of growing unboundedly.
  const workers = [];
  const pool = new WorkerPool({
    workerFactory: () => {
      const w = createMockWorker();
      workers.push(w);
      return w;
    },
    maxWorkers: 1,
    maxQueue: 1,
    maxBlocked: 2,
    overflow: 'wait',
  });

  const p1 = pool.submit('job', 'run-1');
  const p2 = pool.submit('job', 'queued-2');
  const ac3 = new AbortController();
  const p3 = pool.submit('job', 'blocked-3', { signal: ac3.signal });
  const p4 = pool.submit('job', 'blocked-4');
  assert.equal(pool.stats().queued, 1);
  assert.equal(pool.stats().blocked, 2);

  // 5th job exceeds maxBlocked=2 -> rejects cleanly with QueueFullError(2).
  await assert.rejects(
    pool.submit('job', 'overflow-5'),
    (err) => err instanceof QueueFullError && err.limit === 2
  );
  assert.equal(pool.stats().rejected, 1);

  // Aborting head blocked job (p3) removes it cleanly without breaking p4 admission!
  ac3.abort('cancel-blocked-head');
  await assert.rejects(p3, JobAbortedError);
  assert.equal(pool.stats().blocked, 1);

  // Complete p1 -> p2 runs, p4 admits to queued -> complete p2 -> p4 runs -> complete p4.
  workers[0].reply({ id: 1, ok: true, result: 'R1' });
  assert.equal(await p1, 'R1');
  assert.equal(pool.stats().blocked, 0);
  assert.equal(pool.stats().queued, 1);
  workers[0].reply({ id: 2, ok: true, result: 'R2' });
  assert.equal(await p2, 'R2');
  assert.equal(pool.stats().queued, 0);
  workers[0].reply({ id: 4, ok: true, result: 'R4' });
  assert.equal(await p4, 'R4');

  await pool.terminateAll();
  assert.equal(pool.getHealthSnapshot().activeTimers, 0);
});

test('worker_pool: timeout-based watchdog graceful terminate completing mid-stall leaks zero timers; rejecting terminate() causes zero unhandled rejections', async () => {
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);

  try {
    const clock = createFakeClock();
    const workers = [];

    // Supply custom setTimeout WITHOUT setInterval to exercise _watchdogTimeoutCb path!
    const pool = new WorkerPool({
      workerFactory: () => {
        const w = createMockWorker({ rejectTerminate: true });
        workers.push(w);
        return w;
      },
      maxWorkers: 1,
      watchdogIntervalMs: 50,
      stallTimeoutMs: 100,
      now: clock.now,
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const jobPromise = pool.submit('slow', 'payload');
    // Start graceful shutdown while job is running on a worker that will stall.
    const termPromise = pool.terminate({ graceful: true });

    // Tick 1 (t+50): watchdog sends ping.
    clock.advance(50);
    // Tick 2 (t+100): missed ping 1 (wait 50ms < 100ms).
    clock.advance(50);
    // Tick 3 (t+150): stallTimeoutMs exceeded -> worker stalls -> job fails -> _checkIdle -> _finishImmediate!
    clock.advance(50);

    await assert.rejects(jobPromise, WorkerStallError);
    await termPromise;

    // Crucial regression assertion: _watchdogTimeoutCb MUST NOT have re-armed after graceful terminate finished!
    assert.equal(clock.pending, 0, 'zero leaked watchdog or retry timers after graceful terminate on stall');
    assert.equal(pool.getHealthSnapshot().activeTimers, 0);
    assert.equal(workers[0].listenerCount, 0);
    assert.equal(workers[0].terminated, true);

    // Calling terminate({ graceful: false }) after completion must be an idempotent no-op.
    await pool.terminate({ graceful: false });
    assert.equal(clock.pending, 0);

    // Flush microtasks to verify rejecting worker.terminate() did NOT surface an unhandledRejection.
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(unhandled.length, 0, `unexpected unhandled rejections: ${unhandled.join(', ')}`);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

test('worker_pool: re-entrant destroy() inside onWorkerCrash & onWorkerStall callbacks never throws or leaks timers', async () => {
  const clock = createFakeClock();
  let poolRef = null;
  const pool = new WorkerPool({
    workerFactory() {
      throw new Error('permanent spawn failure');
    },
    maxWorkers: 1,
    maxBootRetries: 0,
    respawnBackoffBaseMs: 25,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    onWorkerCrash() {
      if (poolRef) poolRef.destroy();
    },
  });
  poolRef = pool;

  const p1 = pool.submit('t', 1);
  const p2 = pool.submit('t', 2);
  await assert.rejects(p1, PoolTerminatedError);
  await assert.rejects(p2, PoolTerminatedError);
  assert.equal(clock.pending, 0);
  assert.equal(pool.getHealthSnapshot().activeTimers, 0);

  // Also test re-entrant destroy() inside onWorkerStall callback.
  const clock2 = createFakeClock();
  let pool2Ref = null;
  const pool2 = new WorkerPool({
    workerFactory: () => createMockWorker(),
    maxWorkers: 1,
    watchdogIntervalMs: 20,
    stallTimeoutMs: 40,
    now: clock2.now,
    setTimeout: clock2.setTimeout,
    clearTimeout: clock2.clearTimeout,
    onWorkerStall() {
      if (pool2Ref) pool2Ref.destroy();
    },
  });
  pool2Ref = pool2;

  const pStall = pool2.submit('t', 1);
  clock2.advance(100);
  await assert.rejects(pStall, PoolTerminatedError);
  assert.equal(clock2.pending, 0);
  assert.equal(pool2.getHealthSnapshot().activeTimers, 0);
});

test('worker_pool: serveWorkerPool supports Node EventEmitter scopes (on/off) and stops posting after dispose', async () => {
  const handlers = new Map();
  const sent = [];
  const nodeStyleScope = {
    on(ev, fn) {
      if (!handlers.has(ev)) handlers.set(ev, new Set());
      handlers.get(ev).add(fn);
    },
    off(ev, fn) {
      const set = handlers.get(ev);
      if (set) set.delete(fn);
    },
    emit(ev, value) {
      const set = handlers.get(ev);
      if (!set) return;
      for (const fn of [...set]) fn(value);
    },
    postMessage(msg) {
      sent.push(msg);
    },
  };

  let releasePending;
  const dispose = serveWorkerPool(
    {
      echo: (x) => x * 2,
      slow: () => new Promise((resolve) => {
        releasePending = () => resolve('late-result');
      }),
    },
    { scope: nodeStyleScope }
  );

  nodeStyleScope.emit('message', { __watchdogPing: true, pingId: 9 });
  nodeStyleScope.emit('message', { id: 1, type: 'echo', payload: 21 });
  nodeStyleScope.emit('message', { id: 2, type: 'slow', payload: null });

  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(sent[0], { __watchdogPong: true, pingId: 9 });
  assert.deepEqual(sent[1], { id: 1, ok: true, result: 42 });

  // Dispose while job 2 is in flight -> listener removed and late resolution posts nothing.
  dispose();
  assert.equal(handlers.get('message').size, 0);
  const countAfterDispose = sent.length;
  releasePending();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(sent.length, countAfterDispose, 'disposed serveWorkerPool must not post after teardown');
});

// ============================================================================
// 4. Classic Web Worker VM dual compatibility & Node 20 API safety audit
// ============================================================================

test('all 3 hardened worker modules load twice in a classic Web Worker VM with zero lexical collisions and no Node 21+-only transfer()', async () => {
  const files = [
    { file: 'worker_pool.js', globalName: 'PlayGta6WorkerPool' },
    { file: 'gpu_recorder.js', globalName: 'PlayGta6GpuRecorder' },
    { file: 'texture_clear_tracker.js', globalName: 'PlayGta6TextureClearTracker' },
  ];

  const vmCtx = vm.createContext({
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    AbortController,
    performance,
  });
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;

  for (const { file, globalName } of files) {
    const src = readFileSync(path.join(WORKERS_DIR, file), 'utf8');
    // Static Node 20 CI guard: never call ArrayBuffer.prototype.transfer() in worker modules.
    assert.equal(
      /\.transfer\s*\(/.test(src.replace(/ctx\.transfer\s*\(/g, '').replace(/transfer\s*\(\.\.\./g, '')),
      false,
      `${file} must not use Node 21+-only ArrayBuffer.prototype.transfer()`
    );

    assert.doesNotThrow(() => {
      vm.runInContext(src, vmCtx, { filename: file });
      vm.runInContext(src, vmCtx, { filename: file });
    }, `${file} must load cleanly twice via classic importScripts`);
    assert.ok(vmCtx[globalName], `${file} must publish globalThis.${globalName}`);
  }

  // Smoke-test all 3 globals inside the classic Web Worker VM context.
  const tracker = new vmCtx.PlayGta6TextureClearTracker.TextureClearTracker({ maxTrackedTextures: 8 });
  tracker.registerTexture(1, { usage: 0x06 });
  assert.equal(tracker.isClean(1), true);
  tracker.onDeviceLost();
  assert.equal(tracker.trackedCount, 0);
  tracker.destroy();

  const recorder = new vmCtx.PlayGta6GpuRecorder.GpuFrameRecorder({ maxBytes: 4096 });
  assert.equal(recorder.recordChunk(new Uint8Array(16)).recordedBytes, 0);
  recorder.destroy();

  const vmPool = new vmCtx.PlayGta6WorkerPool.WorkerPool({
    workerFactory: () => createMockWorker(),
    maxWorkers: 1,
    maxQueue: 2,
  });
  assert.equal(vmPool.stats().workers, 0);
  await vmPool.destroy();
  assert.equal(vmPool.getHealthSnapshot().activeTimers, 0);
});
