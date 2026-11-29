import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const {
  DEFAULT_SOFT_LIMIT_BYTES,
  DEFAULT_HARD_LIMIT_BYTES,
  PRESSURE_LEVEL,
  MemoryPressureController,
  createMemoryPressureController,
} = require('../web/workers/memory_pressure.js');

const {
  DEFAULT_MAX_ENTRY_BYTES,
  DEFAULT_MAX_TOTAL_BYTES,
  computeShadowWriteLength,
  WgpuReplayShadows,
  createWgpuReplayShadows,
} = require('../web/workers/wgpu_replay_shadows.js');

const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
  OPCODES,
  BUFFER_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_USAGE,
  resolveMemoryPressureApi,
  resolveReplayShadowsApi,
} = require('../web/workers/wgpu_worker.js');

const { GpuStagingPool } = require('../web/workers/staging_pool.js');

/**
 * Minimal binary command stream builder matching wgpu_worker.js ABI v1.
 */
class CommandStreamBuilder {
  constructor() {
    this._packets = [];
  }

  _push(opcode, payloadBytes) {
    this._packets.push({ opcode, payload: payloadBytes });
    return this;
  }

  createBuffer(id, usage, byteSize) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, usage, true);
    view.setBigUint64(8, BigInt(byteSize), true);
    return this._push(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
  }

  writeBuffer(id, dstOffset, data) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const buf = new ArrayBuffer(16 + bytes.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, dstOffset, true);
    view.setUint32(8, bytes.byteLength, true);
    view.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(bytes);
    return this._push(OPCODES.WRITE_BUFFER, new Uint8Array(buf));
  }

  createTexture(id, width, height, depthOrLayers, mipLevelCount, format, usage) {
    const buf = new ArrayBuffer(32);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevelCount, true);
    view.setUint32(20, format, true);
    view.setUint32(24, usage, true);
    view.setUint32(28, 1, true); // 2d
    return this._push(OPCODES.CREATE_TEXTURE, new Uint8Array(buf));
  }

  destroyResource(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this._push(OPCODES.DESTROY_RESOURCE, new Uint8Array(buf));
  }

  finish() {
    let total = 0;
    for (let i = 0; i < this._packets.length; i += 1) {
      total += 8 + this._packets[i].payload.byteLength;
    }
    const out = new Uint8Array(total);
    const view = new DataView(out.buffer);
    let offset = 0;
    for (let i = 0; i < this._packets.length; i += 1) {
      const p = this._packets[i];
      view.setUint16(offset, p.opcode, true);
      view.setUint16(offset + 2, 0, true);
      view.setUint32(offset + 4, p.payload.byteLength, true);
      out.set(p.payload, offset + 8);
      offset += 8 + p.payload.byteLength;
    }
    return out;
  }
}

function createMockDevice(tag = 'dev-1') {
  const buffers = [];
  const textures = [];
  const bufferWrites = [];
  let nextHandle = 1;

  const device = {
    label: tag,
    features: new Set(),
    createBuffer(desc) {
      const b = {
        kind: 'GPUBuffer',
        tag,
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        mapState: desc.mappedAtCreation ? 'mapped' : 'unmapped',
        getMappedRange: () => new ArrayBuffer(desc.size),
        unmap() {
          b.mapState = 'unmapped';
        },
        destroy() {
          b.destroyed = true;
        },
      };
      buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        kind: 'GPUTexture',
        tag,
        handle: nextHandle++,
        size: desc.size,
        mipLevelCount: desc.mipLevelCount,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView: () => ({ kind: 'GPUTextureView', textureHandle: t.handle }),
        destroy() {
          t.destroyed = true;
        },
      };
      textures.push(t);
      return t;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer(buffer, dstOffset, data, dataOffset = 0, size = undefined) {
        const view =
          data instanceof Uint8Array
            ? data
            : ArrayBuffer.isView(data)
              ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
              : new Uint8Array(data);
        const len = size !== undefined ? size : view.byteLength - dataOffset;
        const copy = view.slice(dataOffset, dataOffset + len);
        bufferWrites.push({ buffer, dstOffset, bytes: copy, length: len });
      },
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };

  const ctx = {
    configured: null,
    configure(cfg) {
      this.configured = cfg;
    },
    getCurrentTexture: () => ({
      createView: () => ({ kind: 'swapchainView' }),
    }),
  };

  return { device, ctx, buffers, textures, bufferWrites };
}

// ---------------------------------------------------------------------------
// 1. MemoryPressureController standalone tests
// ---------------------------------------------------------------------------

test('MemoryPressureController: defaults, UMD export, validation, and lossless invariants', () => {
  assert.equal(DEFAULT_SOFT_LIMIT_BYTES, 64 * 1024 * 1024);
  assert.equal(DEFAULT_HARD_LIMIT_BYTES, 96 * 1024 * 1024);
  assert.ok(globalThis.PlayGta6MemoryPressure);
  assert.equal(globalThis.PlayGta6MemoryPressure.MemoryPressureController, MemoryPressureController);

  const mp = createMemoryPressureController();
  assert.equal(mp.softLimitBytes, DEFAULT_SOFT_LIMIT_BYTES);
  assert.equal(mp.hardLimitBytes, DEFAULT_HARD_LIMIT_BYTES);
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL);

  const stats = mp.getStats();
  assert.equal(stats.totalBytes, 0);
  assert.equal(stats.softLimitBytes, DEFAULT_SOFT_LIMIT_BYTES);
  assert.equal(stats.hardLimitBytes, DEFAULT_HARD_LIMIT_BYTES);
  assert.equal(stats.trimPasses, 0);
  assert.equal(stats.bytesReclaimed, 0);
  assert.equal(stats.pressureEvents, 0);
  assert.equal(stats.losslessOnly, true);
  assert.equal(stats.visualDowngradeAllowed, false);
  assert.deepEqual(stats.poolBreakdown, {});

  assert.throws(() => new MemoryPressureController({ softLimitBytes: 1024, hardLimitBytes: 512 }), RangeError);
  assert.throws(() => mp.applyPressure('bogus'), RangeError);
  assert.throws(() => mp.registerPool({ name: '', getBytes: () => 0, trimToBytes: () => 0 }), TypeError);
});

test('MemoryPressureController: priority-ordered trimming across soft/hard budgets and pressure levels', () => {
  const trimOrder = [];
  let shadowBytes = 4000;
  let stagingBytes = 4000;
  let auxBytes = 2000;

  const mp = new MemoryPressureController({
    softLimitBytes: 6000,
    hardLimitBytes: 9000,
  });

  // Register intentionally out of priority order to verify deterministic priority sorting.
  mp.registerPool({
    name: 'aux-scratch',
    priority: 10,
    getBytes: () => auxBytes,
    trimToBytes(target) {
      trimOrder.push({ name: 'aux-scratch', target });
      const reclaimed = Math.max(0, auxBytes - target);
      auxBytes = Math.min(auxBytes, target);
      return reclaimed;
    },
  });
  mp.registerPool({
    name: 'replay-shadows',
    priority: 100,
    getBytes: () => shadowBytes,
    trimToBytes(target) {
      trimOrder.push({ name: 'replay-shadows', target });
      const reclaimed = Math.max(0, shadowBytes - target);
      shadowBytes = Math.min(shadowBytes, target);
      return reclaimed;
    },
  });
  mp.registerPool({
    name: 'staging-pool-idle',
    priority: 50,
    getBytes: () => stagingBytes,
    trimToBytes(target) {
      trimOrder.push({ name: 'staging-pool-idle', target });
      const reclaimed = Math.max(0, stagingBytes - target);
      stagingBytes = Math.min(stagingBytes, target);
      return reclaimed;
    },
  });

  // Total is 10000 > hardLimitBytes (9000): notifyAllocation trims down to softLimitBytes (6000)
  // using ONLY highest-priority pool ('replay-shadows') because 4000 bytes is enough!
  const reclaimed1 = mp.notifyAllocation(2000);
  assert.equal(reclaimed1, 4000);
  assert.equal(shadowBytes, 0);
  assert.equal(stagingBytes, 4000, 'lower-priority staging pool must remain untouched when shadows suffice');
  assert.equal(auxBytes, 2000);
  assert.equal(trimOrder.length, 1);
  assert.equal(trimOrder[0].name, 'replay-shadows');

  // Steady-state notifyAllocation when total (6000) <= softLimitBytes (6000) returns 0 without trimming.
  const reclaimedSteady = mp.notifyAllocation(0);
  assert.equal(reclaimedSteady, 0);
  assert.equal(trimOrder.length, 1);

  // Refill shadows to 1000 (total 7000). Apply 'moderate' pressure -> target = 50% of softLimit (3000).
  // Must trim replay-shadows (1000 -> 0) first, then staging-pool-idle (4000 -> 1000), leaving aux untouched.
  shadowBytes = 1000;
  const modRes = mp.applyPressure('moderate');
  assert.equal(modRes.trimmed, true);
  assert.equal(modRes.bytesBefore, 7000);
  assert.equal(modRes.bytesAfter, 3000);
  assert.equal(modRes.bytesReclaimed, 4000);
  assert.equal(modRes.poolsTrimmed, 2);
  assert.equal(shadowBytes, 0);
  assert.equal(stagingBytes, 1000);
  assert.equal(auxBytes, 2000);
  assert.deepEqual(
    trimOrder.slice(1).map((t) => t.name),
    ['replay-shadows', 'staging-pool-idle']
  );

  // Apply 'critical' pressure -> target = 0 -> drains remaining staging and aux pools in priority order.
  const critRes = mp.applyPressure('critical');
  assert.equal(critRes.trimmed, true);
  assert.equal(critRes.bytesAfter, 0);
  assert.equal(critRes.bytesReclaimed, 3000);
  assert.equal(stagingBytes, 0);
  assert.equal(auxBytes, 0);

  const stats = mp.getStats();
  assert.equal(stats.totalBytes, 0);
  assert.equal(stats.trimPasses, 3);
  assert.equal(stats.bytesReclaimed, 11000);
  assert.equal(stats.pressureEvents, 3); // 1 hard-limit breach + 1 moderate + 1 critical
  assert.equal(stats.hardLimitEvents, 1);
  assert.equal(stats.poolBreakdown['replay-shadows'].reclaimedBytes, 5000);
  assert.equal(stats.poolBreakdown['staging-pool-idle'].reclaimedBytes, 4000);
  assert.equal(stats.poolBreakdown['aux-scratch'].reclaimedBytes, 2000);
});

test('MemoryPressureController: tolerates throwing pools and supports unregister/reset/destroy', () => {
  const warnings = [];
  let goodBytes = 5000;
  const mp = new MemoryPressureController({
    softLimitBytes: 2000,
    hardLimitBytes: 4000,
    onWarning: (msg, meta) => warnings.push({ msg, meta }),
  });

  mp.registerPool({
    name: 'bad-pool',
    priority: 200,
    getBytes: () => 1000,
    trimToBytes() {
      throw new Error('trim boom');
    },
  });
  mp.registerPool({
    name: 'good-pool',
    priority: 100,
    getBytes: () => goodBytes,
    trimToBytes(target) {
      const reclaimed = Math.max(0, goodBytes - target);
      goodBytes = Math.min(goodBytes, target);
      return reclaimed;
    },
  });

  const res = mp.enforceBudget(2000);
  assert.equal(res.trimmed, true);
  assert.equal(goodBytes, 1000, 'good-pool still trimmed even though higher-priority bad-pool threw');
  assert.equal(warnings.length, 1);

  assert.equal(mp.unregisterPool('bad-pool'), true);
  assert.equal(mp.hasPool('bad-pool'), false);
  mp.reset({ resetCounters: true });
  assert.equal(mp.getStats().bytesReclaimed, 0);
  assert.equal(mp.getStats().trimPasses, 0);

  mp.destroy();
  assert.equal(mp.destroyed, true);
  assert.equal(mp.poolCount, 0);
  assert.equal(mp.notifyAllocation(9999), 0);
});

// ---------------------------------------------------------------------------
// 2. WgpuReplayShadows standalone tests
// ---------------------------------------------------------------------------

test('WgpuReplayShadows: UMD export, partial writes, copy isolation, and 4-byte alignment', () => {
  assert.equal(DEFAULT_MAX_ENTRY_BYTES, 2 * 1024 * 1024);
  assert.equal(DEFAULT_MAX_TOTAL_BYTES, 64 * 1024 * 1024);
  assert.ok(globalThis.PlayGta6WgpuReplayShadows);
  assert.equal(globalThis.PlayGta6WgpuReplayShadows.WgpuReplayShadows, WgpuReplayShadows);

  const shadows = createWgpuReplayShadows({
    maxEntryBytes: 128,
    maxTotalBytes: 256,
  });

  // Partial write at offset 4, then later write at offset 16 (grows dynamically).
  const srcA = new Uint8Array([10, 20, 30, 40]);
  assert.equal(shadows.recordWrite(1, 4, srcA), true);
  // Mutate caller buffer to confirm copy isolation.
  srcA.fill(0xff);

  const entry1 = shadows.get(1);
  assert.ok(entry1);
  assert.equal(entry1.data.byteLength, 8);
  assert.deepEqual(Array.from(entry1.data), [0, 0, 0, 0, 10, 20, 30, 40]);
  assert.equal(entry1.dirtyEnd, 8);
  assert.equal(shadows.totalBytes, 8);

  // Grow entry 1 with a second partial write at offset 12..17 (5 bytes -> dirtyEnd = 17).
  assert.equal(shadows.recordWrite(1, 12, new Uint8Array([1, 2, 3, 4, 5])), true);
  assert.equal(shadows.get(1).data.byteLength, 17);
  assert.equal(shadows.get(1).dirtyEnd, 17);
  assert.equal(shadows.totalBytes, 17);
  // 4-byte-aligned write length is clamped to floor(17/4)*4 = 16.
  assert.equal(computeShadowWriteLength(shadows.get(1)), 16);

  // Known-size GPU buffer write (64 bytes, 5 dirty bytes -> aligned to 8).
  assert.equal(shadows.recordWrite(2, 0, new Uint8Array([7, 8, 9, 10, 11]), 64), true);
  assert.equal(shadows.get(2).data.byteLength, 64);
  assert.equal(shadows.get(2).dirtyEnd, 5);
  assert.equal(shadows.getWriteLength(2), 8);
  assert.equal(shadows.totalBytes, 17 + 64);
});

test('WgpuReplayShadows: per-entry cap, total cap LRU ordering, trimToBytes, delete, and clear', () => {
  const shadows = new WgpuReplayShadows({
    maxEntryBytes: 64,
    maxTotalBytes: 128,
  });

  // Oversized entry (> 64 bytes) is skipped cleanly.
  assert.equal(shadows.recordWrite(99, 0, new Uint8Array(65)), false);
  assert.equal(shadows.size, 0);
  assert.equal(shadows.getStats().skippedOversized, 1);

  // Insert 1 (64B) and 2 (64B) -> total = 128B (at cap).
  assert.equal(shadows.recordWrite(1, 0, new Uint8Array(64).fill(1)), true);
  assert.equal(shadows.recordWrite(2, 0, new Uint8Array(64).fill(2)), true);
  assert.equal(shadows.totalBytes, 128);

  // Touch buffer 1 -> LRU order becomes [2 (oldest), 1 (MRU)].
  assert.equal(shadows.recordWrite(1, 0, new Uint8Array([11, 12, 13, 14])), true);

  // Insert 3 (64B) -> evicts oldest (buffer 2), keeping [1, 3].
  assert.equal(shadows.recordWrite(3, 0, new Uint8Array(64).fill(3)), true);
  assert.equal(shadows.has(2), false);
  assert.equal(shadows.has(1), true);
  assert.equal(shadows.has(3), true);
  assert.equal(shadows.totalBytes, 128);
  assert.equal(shadows.evictions, 1);
  assert.deepEqual(Array.from(shadows.keys()), [1, 3]);

  // trimToBytes(64) evicts oldest remaining (buffer 1), keeping buffer 3.
  const trimRes = shadows.trimToBytes(64);
  assert.equal(trimRes.evictedCount, 1);
  assert.equal(trimRes.reclaimedBytes, 64);
  assert.equal(trimRes.remainingBytes, 64);
  assert.equal(trimRes.remainingCount, 1);
  assert.equal(shadows.has(1), false);
  assert.equal(shadows.has(3), true);

  // delete(3) drops remaining entry cleanly.
  assert.equal(shadows.delete(3), true);
  assert.equal(shadows.delete(3), false);
  assert.equal(shadows.size, 0);
  assert.equal(shadows.totalBytes, 0);

  // Re-insert and clear().
  shadows.recordWrite(4, 0, new Uint8Array(32).fill(4));
  const clearRes = shadows.clear();
  assert.equal(clearRes.clearedCount, 1);
  assert.equal(clearRes.clearedBytes, 32);
  assert.equal(shadows.size, 0);
  assert.equal(shadows.totalBytes, 0);

  const stats = shadows.getStats();
  assert.equal(stats.count, 0);
  assert.equal(stats.evictions, 2);
  assert.equal(stats.trimmedCount, 1);
  assert.equal(stats.trimmedBytes, 64);
  assert.equal(stats.peakBytes, 192);
});

// ---------------------------------------------------------------------------
// 3. WgpuCommandProcessor integration tests
// ---------------------------------------------------------------------------

test('WgpuCommandProcessor: wires WgpuReplayShadows + MemoryPressureController and enforces lossless priority trimming', () => {
  assert.ok(resolveMemoryPressureApi());
  assert.ok(resolveReplayShadowsApi());

  const { device, ctx, textures } = createMockDevice('gpu-1');
  const stagingPool = new GpuStagingPool({
    device,
    chunkSize: 1024,
    maxPoolBytes: 64 * 1024,
    framesInFlight: 2,
    minWarmChunks: 0,
    mode: 'writeBuffer',
  });

  const processor = new WgpuCommandProcessor(device, ctx, {
    stagingPool,
    shadowBufferMaxBytes: 4096,
    shadowBufferTotalMaxBytes: 16384,
    memoryPressureOptions: {
      softLimitBytes: 10240,
      hardLimitBytes: 16384,
      moderateTargetBytes: 5120,
      criticalTargetBytes: 0,
    },
  });

  assert.ok(processor.replayShadows instanceof WgpuReplayShadows);
  assert.ok(processor.memoryPressure instanceof MemoryPressureController);
  assert.strictEqual(processor._shadowBuffers, processor.replayShadows.map);

  // Create a full-mip 1024x1024 texture to verify 100% lossless invariant (never capped/destroyed).
  // Also create 2 buffers (4096B each) and write distinct payloads (stages 1x 1024B std chunk).
  const payload1 = new Uint8Array(64).fill(0x11);
  const payload2 = new Uint8Array(64).fill(0x22);
  const stream = new CommandStreamBuilder()
    .createTexture(100, 1024, 1024, 1, 11, TEXTURE_FORMAT.RGBA8_UNORM, TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST)
    .createBuffer(1, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 4096)
    .writeBuffer(1, 0, payload1)
    .createBuffer(2, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 4096)
    .writeBuffer(2, 0, payload2)
    .finish();
  processor.executeCommandBuffer(stream);

  assert.equal(processor.replayShadows.size, 2);
  assert.equal(processor._shadowBufferBytes, 8192);
  assert.equal(processor.getResourceReplayStats().shadowBufferCount, 2);
  assert.equal(processor.getResourceReplayStats().shadowBufferBytes, 8192);

  // Allocate a 4096B oversized staging slab and recycle across frames so staging-pool-idle holds
  // 1024B (standard chunk from writeBuffer) + 4096B (oversized slab) = 5120B.
  stagingPool.beginFrame(0);
  stagingPool.allocate(4096);
  stagingPool.endFrame();
  stagingPool.beginFrame(1);
  stagingPool.endFrame();
  stagingPool.beginFrame(2);
  stagingPool.endFrame();

  const beforeStats = processor.getMemoryPressureStats();
  assert.equal(beforeStats.poolBreakdown['replay-shadows'].bytes, 8192);
  assert.equal(beforeStats.poolBreakdown['staging-pool-idle'].bytes, 5120);
  assert.equal(beforeStats.totalBytes, 13312);

  // Moderate pressure trims down to 5120B -> evicts redundant replay-shadows FIRST (8192 -> 0),
  // leaving staging-pool-idle (5120B) completely untouched!
  const modRes = processor.applyMemoryPressure('moderate');
  assert.equal(modRes.trimmed, true);
  assert.equal(processor._shadowBufferBytes, 0);
  assert.equal(processor.replayShadows.size, 0);
  assert.equal(processor.getMemoryPressureStats().poolBreakdown['staging-pool-idle'].bytes, 5120);

  // Critical pressure trims remaining idle staging capacity down to 0.
  const critRes = processor.applyMemoryPressure('critical');
  assert.equal(critRes.trimmed, true);
  assert.equal(processor.getMemoryPressureStats().totalBytes, 0);

  // Verify 100% lossless visual guarantee: live GPU texture and buffers are completely intact!
  const liveTex = processor.textures.get(100);
  assert.ok(liveTex);
  assert.equal(liveTex.destroyed, false);
  assert.equal(liveTex.mipLevelCount, 11);
  assert.deepEqual(liveTex.size, { width: 1024, height: 1024, depthOrArrayLayers: 1 });
  assert.equal(textures.length, 1);
  assert.equal(processor.buffers.get(1).destroyed, false);
  assert.equal(processor.buffers.get(2).destroyed, false);

  // Stats surface both memoryPressure and replayShadows cleanly.
  const fullStats = processor.getStats();
  assert.ok(fullStats.memoryPressure);
  assert.equal(fullStats.memoryPressure.losslessOnly, true);
  assert.ok(fullStats.replayShadows);
  assert.equal(fullStats.replayShadows.trimmedCount, 2);

  processor.destroy();
  assert.equal(processor.replayShadows.size, 0);
  assert.equal(processor.memoryPressure.destroyed, true);
});

test('WgpuCommandProcessor: pressure-trimmed shadows still replay surviving shadows accurately after device loss', () => {
  const first = createMockDevice('dev-first');
  const second = createMockDevice('dev-second');

  const processor = new WgpuCommandProcessor(first.device, first.ctx, {
    shadowBufferMaxBytes: 1024,
    shadowBufferTotalMaxBytes: 4096,
    memoryPressureOptions: {
      softLimitBytes: 4096,
      hardLimitBytes: 6144,
      moderateTargetBytes: 2048,
      criticalTargetBytes: 0,
    },
  });

  const data1 = new Uint8Array([0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]);
  const data2 = new Uint8Array([0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28]);
  const data3 = new Uint8Array([0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38]);

  const stream = new CommandStreamBuilder()
    .createBuffer(1, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 1024)
    .writeBuffer(1, 0, data1)
    .createBuffer(2, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 1024)
    .writeBuffer(2, 0, data2)
    .createBuffer(3, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 1024)
    .writeBuffer(3, 0, data3)
    .finish();
  processor.executeCommandBuffer(stream);

  assert.equal(processor.replayShadows.size, 3);
  assert.equal(processor._shadowBufferBytes, 3072);

  // Moderate pressure trims 3072 -> <= 2048, evicting oldest shadow (buffer 1) while preserving 2 & 3.
  const modRes = processor.applyMemoryPressure('moderate');
  assert.equal(modRes.trimmed, true);
  assert.equal(processor.replayShadows.size, 2);
  assert.equal(processor.replayShadows.has(1), false);
  assert.equal(processor.replayShadows.has(2), true);
  assert.equal(processor.replayShadows.has(3), true);

  // Simulate device loss + rebindDevice + replayRecordedResources.
  processor.beginDeviceRecovery();
  processor.rebindDevice(second.device, second.ctx);
  assert.equal(processor.memoryPressure.level, PRESSURE_LEVEL.NORMAL);

  const replaySummary = processor.replayRecordedResources();
  processor.endDeviceRecovery(true);

  assert.equal(replaySummary.replayedResources, 3, 'all 3 buffer resources recreated on recovered device');
  assert.equal(replaySummary.replayedBufferWrites, 2, 'surviving shadows 2 and 3 replayed cleanly');

  const buf2 = processor.buffers.get(2);
  const buf3 = processor.buffers.get(3);
  assert.equal(buf2.tag, 'dev-second');
  assert.equal(buf3.tag, 'dev-second');

  const write2 = second.bufferWrites.find((w) => w.buffer === buf2);
  const write3 = second.bufferWrites.find((w) => w.buffer === buf3);
  assert.ok(write2, 'buffer 2 shadow bytes replayed to second device');
  assert.ok(write3, 'buffer 3 shadow bytes replayed to second device');
  assert.deepEqual(Array.from(write2.bytes), Array.from(data2));
  assert.deepEqual(Array.from(write3.bytes), Array.from(data3));

  // Optional clearReplayShadows on rebind drops shadows cleanly.
  const third = createMockDevice('dev-third');
  processor.rebindDevice(third.device, third.ctx, { clearReplayShadows: true });
  assert.equal(processor.replayShadows.size, 0);
  assert.equal(processor._shadowBufferBytes, 0);

  processor.destroy();
});

test('createWgpuWorkerHandler: memory-pressure message with explicit level invokes applyMemoryPressure', async () => {
  const { device, ctx } = createMockDevice('handler-dev');
  const processor = new WgpuCommandProcessor(device, ctx, {
    shadowBufferMaxBytes: 1024,
    shadowBufferTotalMaxBytes: 4096,
    memoryPressureOptions: {
      softLimitBytes: 4096,
      hardLimitBytes: 8192,
      moderateTargetBytes: 1024,
      criticalTargetBytes: 0,
    },
  });

  const stream = new CommandStreamBuilder()
    .createBuffer(1, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 1024)
    .writeBuffer(1, 0, new Uint8Array(16).fill(0xaa))
    .createBuffer(2, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 1024)
    .writeBuffer(2, 0, new Uint8Array(16).fill(0xbb))
    .finish();
  processor.executeCommandBuffer(stream);
  assert.equal(processor._shadowBufferBytes, 2048);

  const posted = [];
  const handler = createWgpuWorkerHandler({
    processor,
    postMessage: (m) => posted.push(m),
  });

  await handler.handleMessage({ type: 'memory-pressure', level: 'critical', id: 'mp-crit-1' });
  const reply = posted.find((m) => m.id === 'mp-crit-1');
  assert.ok(reply);
  assert.equal(reply.type, 'memory-pressure');
  assert.ok(reply.pressureResult);
  assert.equal(reply.pressureResult.trimmed, true);
  assert.equal(reply.pressureResult.bytesReclaimed, 2048);
  assert.ok(reply.memoryPressure);
  assert.equal(reply.memoryPressure.totalBytes, 0);
  assert.equal(processor._shadowBufferBytes, 0);

  processor.destroy();
});

// ---------------------------------------------------------------------------
// 4. Classic Web Worker (importScripts) UMD isolation test
// ---------------------------------------------------------------------------

test('Classic WorkerGlobalScope (importScripts): loads memory_pressure.js and wgpu_replay_shadows.js cleanly without require/module', () => {
  const importedScripts = [];
  const postedMessages = [];
  const mock = createMockDevice('classic-worker');

  const sandbox = {
    console,
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
    postMessage(msg) {
      postedMessages.push(msg);
    },
  };
  const vmCtx = vm.createContext(sandbox);
  vmCtx.self = vmCtx;
  vmCtx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const source = readFileSync(fullPath, 'utf8');
      importedScripts.push(rel);
      vm.runInContext(source, vmCtx, { filename: fullPath });
    }
  };

  assert.equal(typeof vmCtx.module, 'undefined');
  assert.equal(typeof vmCtx.require, 'undefined');

  const workerSrc = readFileSync(path.resolve(WORKERS_DIR, './wgpu_worker.js'), 'utf8');
  vm.runInContext(workerSrc, vmCtx, { filename: path.resolve(WORKERS_DIR, './wgpu_worker.js') });

  // Construct WgpuCommandProcessor inside the classic Worker realm -> triggers importScripts auto-load.
  vmCtx.__mockDevice = mock.device;
  vmCtx.__mockCtx = mock.ctx;
  const result = vm.runInContext(
    `(() => {
      const proc = new PlayGta6Wgpu.WgpuCommandProcessor(__mockDevice, __mockCtx, {
        shadowBufferMaxBytes: 1024,
        shadowBufferTotalMaxBytes: 4096,
        memoryPressureOptions: { softLimitBytes: 2048, hardLimitBytes: 4096, moderateTargetBytes: 1024 },
      });
      const hasShadowGlobal = Boolean(globalThis.PlayGta6WgpuReplayShadows && globalThis.PlayGta6WgpuReplayShadows.WgpuReplayShadows);
      const hasMpGlobal = Boolean(globalThis.PlayGta6MemoryPressure && globalThis.PlayGta6MemoryPressure.MemoryPressureController);
      proc.replayShadows.recordWrite(1, 0, new Uint8Array(1024).fill(5));
      proc.replayShadows.recordWrite(2, 0, new Uint8Array(1024).fill(6));
      const beforeBytes = proc.getMemoryPressureStats().totalBytes;
      const trimRes = proc.applyMemoryPressure('moderate');
      const afterBytes = proc.getMemoryPressureStats().totalBytes;
      proc.destroy();
      return { hasShadowGlobal, hasMpGlobal, beforeBytes, afterBytes, trimmed: trimRes.trimmed };
    })()`,
    vmCtx
  );

  assert.equal(result.hasShadowGlobal, true);
  assert.equal(result.hasMpGlobal, true);
  assert.equal(result.beforeBytes, 2048);
  assert.equal(result.afterBytes, 1024);
  assert.equal(result.trimmed, true);
  assert.ok(importedScripts.includes('./wgpu_replay_shadows.js'));
  assert.ok(importedScripts.includes('./memory_pressure.js'));
  assert.deepEqual(postedMessages.filter((m) => m && m.error), []);
});
