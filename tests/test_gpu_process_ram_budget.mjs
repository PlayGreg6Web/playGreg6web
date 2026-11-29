import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const WORKER_DIR = path.resolve(import.meta.dirname, '..', 'web', 'workers');

const stagingPoolMod = require('../web/workers/wgpu_staging_pool.js');
const resourceTableMod = require('../web/workers/resource_table.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

const {
  WgpuStagingPool,
  createWgpuStagingPool,
  MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
  MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES,
  LOW_RAM_WRITE_BUFFER_CHUNK_BYTES,
  LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES,
  PRESSURE_BUDGET_RATIOS,
  MEMORY_PROFILES,
} = stagingPoolMod;

const {
  ResourceTable,
  GPU_BUFFER_USAGE,
  DEFAULT_MAX_WRITE_CHUNK_BYTES,
  MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES,
  LOW_RAM_MAX_WRITE_CHUNK_BYTES,
} = resourceTableMod;

const { WgpuResourceOps, createWgpuResourceOps } = resourceOpsMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function createTrackingGpuDevice({ maxAllowedWriteBufferBytes = Infinity, allocateBacking = true } = {}) {
  const createdBuffers = [];
  const destroyedBuffers = [];
  const createdTextures = [];
  const destroyedTextures = [];
  const writeBufferCalls = [];
  const writeTextureCalls = [];
  const submittedEncoders = [];

  const queue = {
    writeBuffer(buffer, bufferOffset, data, dataOffset = 0, size) {
      const view =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      const byteLen = size !== undefined ? size : view.byteLength - dataOffset;
      if (byteLen > maxAllowedWriteBufferBytes) {
        throw new RangeError(
          `queue.writeBuffer exceeded cap: ${byteLen} > ${maxAllowedWriteBufferBytes}`
        );
      }
      assert.equal(byteLen % 4, 0, `queue.writeBuffer byteLength (${byteLen}) must be 4-byte aligned`);
      assert.equal(bufferOffset % 4, 0, `queue.writeBuffer offset (${bufferOffset}) must be 4-byte aligned`);
      assert.equal(
        typeof SharedArrayBuffer !== 'undefined' && view.buffer instanceof SharedArrayBuffer,
        false,
        'queue.writeBuffer must never receive a raw SharedArrayBuffer view'
      );

      const slice = view.subarray(dataOffset, dataOffset + byteLen);
      writeBufferCalls.push({
        buffer,
        bufferOffset,
        byteLength: byteLen,
        dataBuffer: view.buffer,
      });

      if (buffer && buffer._data) {
        buffer._data.set(slice, bufferOffset);
      }
    },
    writeTexture(dst, data, dataLayout, size) {
      const view =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      assert.equal(
        typeof SharedArrayBuffer !== 'undefined' && view.buffer instanceof SharedArrayBuffer,
        false,
        'queue.writeTexture must never receive a raw SharedArrayBuffer view'
      );
      writeTextureCalls.push({
        texture: dst.texture,
        mipLevel: dst.mipLevel,
        origin: { x: dst.origin.x, y: dst.origin.y, z: dst.origin.z },
        bytesPerRow: dataLayout.bytesPerRow,
        rowsPerImage: dataLayout.rowsPerImage,
        size: {
          width: size.width,
          height: size.height,
          depthOrArrayLayers: size.depthOrArrayLayers,
        },
        byteLength: view.byteLength,
        bytes: view.slice(),
      });
    },
    submit(commandBuffers) {
      submittedEncoders.push(commandBuffers);
    },
  };

  const device = {
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 128 * MiB },
    queue,
    createBuffer(desc) {
      const buf = {
        id: createdBuffers.length + 1,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        _data: allocateBacking && desc.size <= 32 * MiB ? new Uint8Array(desc.size) : null,
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          destroyedBuffers.push(this);
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        id: createdTextures.length + 1,
        desc,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        createView(viewDesc) {
          return { texture: this, viewDesc: viewDesc || null, destroyed: false };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          destroyedTextures.push(this);
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler(desc) {
      return { kind: 'sampler', desc };
    },
    createShaderModule(desc) {
      return { kind: 'shader', code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'bgl', desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'pl', desc };
    },
    createComputePipeline(desc) {
      return { kind: 'computePipeline', desc, getBindGroupLayout: () => ({ kind: 'bgl' }) };
    },
    createRenderPipeline(desc) {
      return { kind: 'renderPipeline', desc, getBindGroupLayout: () => ({ kind: 'bgl' }) };
    },
    createBindGroup(desc) {
      return { kind: 'bindGroup', layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        copies: [],
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          this.copies.push({ src, srcOff, dst, dstOff, size });
        },
        finish() {
          return { kind: 'cmdBuf' };
        },
      };
    },
  };

  return {
    device,
    queue,
    createdBuffers,
    destroyedBuffers,
    createdTextures,
    destroyedTextures,
    writeBufferCalls,
    writeTextureCalls,
    submittedEncoders,
  };
}

function makePatternBytes(length, seed = 17, shared = false) {
  const backing = shared ? new SharedArrayBuffer(length) : new ArrayBuffer(length);
  const out = new Uint8Array(backing);
  for (let i = 0; i < length; i += 1) {
    out[i] = (i * 31 + seed + ((i >>> 8) & 0xff)) & 0xff;
  }
  return out;
}

function makeCreateBufferPacket(id, usage, byteSize) {
  const buf = new ArrayBuffer(24);
  const view = new DataView(buf);
  view.setUint16(0, 3, true); // CREATE_BUFFER
  view.setUint32(4, 16, true);
  view.setUint32(8, id, true);
  view.setUint32(12, usage, true);
  view.setBigUint64(16, BigInt(byteSize), true);
  return { view, payloadOffset: 8, payloadBytes: 16 };
}

function makeWriteBufferPacket(id, dstOffset, bytes, useSab = false) {
  const payloadBytes = 16 + bytes.byteLength;
  const backing = useSab ? new SharedArrayBuffer(8 + payloadBytes) : new ArrayBuffer(8 + payloadBytes);
  const out = new Uint8Array(backing);
  const view = new DataView(backing);
  view.setUint16(0, 4, true); // WRITE_BUFFER
  view.setUint32(4, payloadBytes, true);
  view.setUint32(8, id, true);
  view.setUint32(12, dstOffset, true);
  view.setUint32(16, bytes.byteLength, true);
  view.setUint32(20, 0, true);
  out.set(bytes, 24);
  return { view, payloadOffset: 8, payloadBytes };
}

// =============================================================================
// 1. Bounded chunked writeBuffer splitting (ResourceTable & WgpuStagingPool)
// =============================================================================

test('#2392 ResourceTable bounds queue.writeBuffer chunks (profile-aware, bit-exact, non-4-byte tails, single reused scratch)', () => {
  assert.equal(DEFAULT_MAX_WRITE_CHUNK_BYTES, 4 * MiB);
  assert.equal(MODERATE_PRESSURE_MAX_WRITE_CHUNK_BYTES, 2 * MiB);
  assert.equal(LOW_RAM_MAX_WRITE_CHUNK_BYTES, 1 * MiB);

  // 1a. Explicit non-4-byte-aligned cap normalizes down to 4-byte multiple (1026 -> 1024).
  const gpu = createTrackingGpuDevice({ maxAllowedWriteBufferBytes: 1024 });
  const table = new ResourceTable(gpu.device, { maxWriteBufferChunkBytes: 1026 });
  assert.equal(table.maxWriteBufferChunkBytes, 1024);

  const dstBuf = table.createBuffer(1, {
    size: 16 * KiB,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  });

  // Upload 5123 bytes (5 chunks: 1024*5 + 3-byte odd tail -> 4-byte padded tail) at offset 64 from SAB!
  const payloadLen = 5 * 1024 + 3;
  const srcSab = makePatternBytes(payloadLen, 0x3a, true);
  const dstOffset = 64;
  dstBuf._data.fill(0xee);

  assert.equal(table.writeBuffer(1, dstOffset, srcSab), true);
  assert.equal(gpu.writeBufferCalls.length, 6, '5123B at 1024B cap must emit 6 bounded chunks');
  assert.ok(
    gpu.writeBufferCalls.every((c) => c.byteLength <= 1024),
    'every queue.writeBuffer call must be <= 1024B'
  );

  // Verify 100% bit-exact reconstruction at every single byte + zero-padded tail!
  for (let i = 0; i < payloadLen; i += 1) {
    assert.equal(
      dstBuf._data[dstOffset + i],
      srcSab[i],
      `mismatch at byte offset ${i}`
    );
  }
  assert.equal(dstBuf._data[dstOffset + payloadLen], 0x00, 'odd tail pad byte must be 0');
  assert.equal(dstBuf._data[dstOffset + payloadLen + 1], 0xee, 'byte past aligned tail must stay untouched');

  // Verify single bounded scratch was allocated ONCE and reused across all chunks!
  assert.ok(table._writeScratch instanceof Uint8Array);
  assert.equal(table._writeScratch.byteLength, 1024);
  const uniqueScratchBuffers = new Set(gpu.writeBufferCalls.map((c) => c.dataBuffer));
  assert.equal(uniqueScratchBuffers.size, 1, 'all SAB chunks must reuse a single bounded scratch ArrayBuffer');
  assert.equal(table.getStats().chunkedWrites, 1);
  assert.equal(table.getStats().writeChunkCalls, 6);
  assert.equal(table.getStats().peakWriteBufferCallBytes, 1024);

  // 1b. Low-RAM 16 GB profile defaults to 1 MiB chunk cap and pressure dynamically throttles & trims scratch!
  const lowRamGpu = createTrackingGpuDevice({ maxAllowedWriteBufferBytes: 1 * MiB });
  const lowRamTable = new ResourceTable(lowRamGpu.device, { memoryProfile: '16gb' });
  assert.equal(lowRamTable.memoryProfile, '16gb');
  assert.equal(lowRamTable.maxWriteBufferChunkBytes, 1 * MiB);

  const bigBuf = lowRamTable.createBuffer(7, {
    size: 4 * MiB,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  });
  const bigData = makePatternBytes(3 * MiB + 1, 0x55, false);
  assert.equal(lowRamTable.writeBuffer(7, 0, bigData), true);
  assert.equal(lowRamGpu.writeBufferCalls.length, 4);
  assert.ok(lowRamGpu.writeBufferCalls.every((c) => c.byteLength <= 1 * MiB));
  assert.equal(bigBuf._data[0], bigData[0]);
  assert.equal(bigBuf._data[1 * MiB], bigData[1 * MiB]);
  assert.equal(bigBuf._data[2 * MiB], bigData[2 * MiB]);
  assert.equal(bigBuf._data[3 * MiB], bigData[3 * MiB]);
  assert.equal(bigBuf._data[3 * MiB + 1], 0x00);

  // Dynamic pressure adjustment on default-profile table (4 MiB -> 2 MiB moderate -> 1 MiB high/critical -> 4 MiB normal).
  const defaultGpu = createTrackingGpuDevice();
  const defaultTable = new ResourceTable(defaultGpu.device);
  assert.equal(defaultTable.maxWriteBufferChunkBytes, 4 * MiB);
  defaultTable.onMemoryPressure('moderate');
  assert.equal(defaultTable.maxWriteBufferChunkBytes, 2 * MiB);
  defaultTable.onMemoryPressure('high');
  assert.equal(defaultTable.maxWriteBufferChunkBytes, 1 * MiB);
  defaultTable.onMemoryPressure('critical');
  assert.equal(defaultTable.maxWriteBufferChunkBytes, 1 * MiB);
  assert.equal(defaultTable._writeScratch, null);
  defaultTable.onMemoryPressure('normal');
  assert.equal(defaultTable.maxWriteBufferChunkBytes, 4 * MiB);
});

test('#2392 WgpuStagingPool.writeBuffer splits large uploads <= maxWriteBufferChunkBytes with bit-exact tails and reused scratch', () => {
  assert.equal(MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES, 4 * MiB);
  assert.equal(MODERATE_PRESSURE_WRITE_BUFFER_CHUNK_BYTES, 2 * MiB);
  assert.equal(LOW_RAM_WRITE_BUFFER_CHUNK_BYTES, 1 * MiB);
  assert.equal(LOW_RAM_WRITE_TEXTURE_CHUNK_BYTES, 1 * MiB);
  assert.equal(MEMORY_PROFILES['16gb'].maxWriteBufferChunkBytes, 1 * MiB);

  // Non-4-byte-aligned cap (2050) must align down to 2048 so chunk offsets stay 4-byte aligned.
  const gpu = createTrackingGpuDevice({ maxAllowedWriteBufferBytes: 2048 });
  const pool = createWgpuStagingPool({
    device: gpu.device,
    maxWriteBufferChunkBytes: 2050,
  });
  assert.equal(pool.maxWriteBufferChunkBytes, 2048);

  const dst = gpu.device.createBuffer({ size: 16 * KiB, usage: GPU_BUFFER_USAGE.COPY_DST });
  dst._data.fill(0xcc);

  // 7001 bytes from SharedArrayBuffer at offset 128 -> 4 chunks (2048, 2048, 2048, 857->860).
  const srcLen = 7001;
  const srcSab = makePatternBytes(srcLen, 0x91, true);
  pool.writeBuffer(gpu.device, dst, 128, srcSab);

  assert.equal(gpu.writeBufferCalls.length, 4);
  assert.ok(gpu.writeBufferCalls.every((c) => c.byteLength <= 2048));
  for (let i = 0; i < srcLen; i += 1) {
    assert.equal(dst._data[128 + i], srcSab[i], `staging writeBuffer mismatch at ${i}`);
  }
  assert.equal(dst._data[128 + srcLen], 0x00);
  assert.equal(dst._data[128 + srcLen + 1], 0x00);
  assert.equal(dst._data[128 + srcLen + 2], 0x00);
  assert.equal(dst._data[128 + srcLen + 3], 0xcc);

  // Single bounded scratch buffer reused across all 4 chunks.
  const scratchRef = pool._directWriteScratch;
  assert.ok(scratchRef instanceof Uint8Array);
  assert.equal(scratchRef.byteLength, 2048);
  assert.equal(new Set(gpu.writeBufferCalls.map((c) => c.dataBuffer)).size, 1);

  // Lowering cap dynamically shrinks oversized scratch immediately.
  assert.equal(pool.setMaxWriteBufferChunkBytes(512), 512);
  assert.equal(pool._directWriteScratch, null);
  pool.destroy();
});

test('#2392 WgpuStagingPool.writeTexture chunks large SAB 2D & array textures without allocating a full-size copy', () => {
  const gpu = createTrackingGpuDevice();
  const pool = createWgpuStagingPool({
    device: gpu.device,
    memoryProfile: '16gb',
    maxWriteBufferChunkBytes: 4 * KiB,
    maxDirectWriteTextureChunkBytes: 4 * KiB,
  });

  const tex2d = gpu.device.createTexture({
    size: { width: 256, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x02,
  });
  const fakeHost = {
    device: gpu.device,
    stagingPool: null,
    _textureMeta: new Map([[1, { format: 'rgba8unorm' }]]),
  };

  // 256x64 RGBA8 = 64 KiB SAB texture, chunk cap = 4 KiB -> 16 strips of 4 rows each, scratch <= 4 KiB!
  const bytesPerRow = 256 * 4; // 1024 bytes/row
  const sabPixels = makePatternBytes(bytesPerRow * 64, 0x22, true);

  pool.writeTexture(fakeHost, tex2d, 1, sabPixels, {
    mipLevel: 0,
    originX: 0,
    originY: 0,
    originZ: 0,
    width: 256,
    height: 64,
    depthOrArrayLayers: 1,
    bytesPerRow,
    rowsPerImage: 64,
  });

  assert.equal(gpu.writeTextureCalls.length, 16);
  assert.ok(gpu.writeTextureCalls.every((c) => c.byteLength <= 4 * KiB));
  assert.ok(pool._directWriteScratch instanceof Uint8Array);
  assert.ok(
    pool._directWriteScratch.byteLength <= 4 * KiB,
    'SAB texture chunking must never allocate a 64 KiB temporary copy'
  );

  // Reconstruct full 2D texture from strips and verify 100% bit-exactness.
  const reconstructed = new Uint8Array(bytesPerRow * 64);
  for (const call of gpu.writeTextureCalls) {
    reconstructed.set(call.bytes, call.origin.y * bytesPerRow);
  }
  assert.deepEqual(reconstructed, new Uint8Array(sabPixels));

  // Array texture (4 layers * 2 KiB = 8 KiB SAB) at 4 KiB cap -> 2 slice batches of 2 layers!
  gpu.writeTextureCalls.length = 0;
  const texArr = gpu.device.createTexture({
    size: { width: 64, height: 8, depthOrArrayLayers: 4 },
    format: 'rgba8unorm',
    usage: 0x02,
  });
  const arrBytesPerRow = 64 * 4; // 256 B/row -> 2048 B/slice
  const arrSab = makePatternBytes(arrBytesPerRow * 8 * 4, 0x77, true);
  pool.writeTexture(fakeHost, texArr, 2, arrSab, {
    mipLevel: 0,
    originX: 0,
    originY: 0,
    originZ: 0,
    width: 64,
    height: 8,
    depthOrArrayLayers: 4,
    bytesPerRow: arrBytesPerRow,
    rowsPerImage: 8,
  });
  assert.equal(gpu.writeTextureCalls.length, 2);
  assert.deepEqual(gpu.writeTextureCalls.map((c) => c.origin.z), [0, 2]);
  assert.deepEqual(gpu.writeTextureCalls.map((c) => c.size.depthOrArrayLayers), [2, 2]);
  assert.ok(pool._directWriteScratch.byteLength <= 4 * KiB);
  pool.destroy();
});

// =============================================================================
// 2. WgpuStagingPool.trimIdleSlabs & onMemoryPressure (in-use destroy-on-release)
// =============================================================================

test('#2392 WgpuStagingPool.trimIdleSlabs and onMemoryPressure reclaim idle slabs by budget and mark in-use slabs destroy-on-release', () => {
  assert.equal(PRESSURE_BUDGET_RATIOS.moderate, 0.5);
  assert.equal(PRESSURE_BUDGET_RATIOS.high, 0.25);
  assert.equal(PRESSURE_BUDGET_RATIOS.critical, 0.0);

  const gpu = createTrackingGpuDevice({ allocateBacking: false });
  const pool = createWgpuStagingPool({
    device: gpu.device,
    maxPoolBytes: 16 * MiB,
    maxIdleSlabs: 16,
  });

  // Allocate 4 slabs: 1 MiB, 2 MiB, 4 MiB, 8 MiB (total 15 MiB).
  const s1 = pool.acquire(1 * MiB);
  const s2 = pool.acquire(2 * MiB);
  const s4 = pool.acquire(4 * MiB);
  const s8 = pool.acquire(8 * MiB);

  // Release s1, s4, s8 to idle (13 MiB idle), keep s2 active (2 MiB in-use).
  assert.equal(pool.release(s1), true);
  assert.equal(pool.release(s4), true);
  assert.equal(pool.release(s8), true);
  assert.equal(pool.idleBytes, 13 * MiB);
  assert.equal(pool.activeBytes, 2 * MiB);

  // 1) 'moderate' pressure -> 50% of 16 MiB = 8 MiB target; largest idle slab (s8 = 8 MiB) is destroyed!
  //    Remaining idle = 5 MiB (s1 + s4) <= 8 MiB, chunk cap <= 2 MiB.
  const modRes = pool.onMemoryPressure('moderate');
  assert.equal(modRes.level, 'moderate');
  assert.equal(modRes.slabsTrimmed, 1);
  assert.equal(modRes.bytesReclaimed, 8 * MiB);
  assert.equal(s8.buffer.destroyed, true, 'largest idle slab must be destroyed first');
  assert.equal(s4.buffer.destroyed, false);
  assert.equal(s1.buffer.destroyed, false);
  assert.equal(s2.buffer.destroyed, false, 'in-use slab must never be destroyed early');
  assert.equal(pool.idleBytes, 5 * MiB);
  assert.equal(pool.maxWriteBufferChunkBytes, 2 * MiB);

  // 2) 'high' pressure -> 25% of 16 MiB = 4 MiB target; s4 (4 MiB) is destroyed, leaving s1 (1 MiB) <= 4 MiB.
  //    Chunk cap drops to 1 MiB.
  const highRes = pool.onMemoryPressure('high');
  assert.equal(highRes.level, 'high');
  assert.equal(highRes.slabsTrimmed, 1);
  assert.equal(highRes.bytesReclaimed, 4 * MiB);
  assert.equal(s4.buffer.destroyed, true);
  assert.equal(s1.buffer.destroyed, false);
  assert.equal(s2.buffer.destroyed, false);
  assert.equal(pool.idleBytes, 1 * MiB);
  assert.equal(pool.maxWriteBufferChunkBytes, 1 * MiB);

  // 3) 'critical' pressure -> 0 byte target:
  //    - s1 (1 MiB idle) AND idle aux GPU buffers (clearZero + detileSrc) destroyed immediately!
  //    - active s2 (2 MiB) is NOT destroyed yet, but marked destroyOnRelease = true!
  const auxDetile = pool.acquireGpuDetileSrcBuffer(gpu.device, 2 * MiB);
  assert.ok(auxDetile && !auxDetile.destroyed);
  const critRes = pool.onMemoryPressure('critical');
  assert.equal(critRes.level, 'critical');
  assert.equal(critRes.slabsTrimmed, 1);
  assert.equal(critRes.bytesReclaimed, 1 * MiB + 2 * MiB);
  assert.equal(critRes.activeMarkedForDestroy, 1);
  assert.equal(s1.buffer.destroyed, true);
  assert.equal(auxDetile.destroyed, true, 'idle detile src buffer must be reclaimed under critical pressure');
  assert.equal(s2.buffer.destroyed, false, 'in-use slab must NEVER be destroyed before release()');
  assert.equal(s2.destroyOnRelease, true);
  assert.equal(pool.idleBytes, 0);
  assert.equal(pool.getStats().pendingDestroyOnReleaseSlabs, 1);

  // 4) Releasing the marked in-use slab s2 destroys it immediately on release and updates telemetry!
  assert.equal(pool.release(s2), true);
  assert.equal(s2.buffer.destroyed, true, 'marked in-use slab must be destroyed immediately upon release()');
  assert.equal(pool.idleBytes, 0);
  assert.equal(pool.activeBytes, 0);

  const stats = pool.getStats();
  assert.equal(stats.slabsTrimmed, 4, 'slabsTrimmed must count all 3 idle trims + 1 destroy-on-release');
  assert.equal(stats.bytesReclaimed, 8 * MiB + 4 * MiB + 1 * MiB + 2 * MiB + 2 * MiB);
  assert.equal(stats.pendingDestroyOnReleaseSlabs, 0);

  // 5) Returning to 'normal' restores maxPoolBytes and 4 MiB chunk cap.
  const normRes = pool.onMemoryPressure('normal');
  assert.equal(normRes.level, 'normal');
  assert.equal(pool.effectiveMaxPoolBytes, 16 * MiB);
  assert.equal(pool.maxWriteBufferChunkBytes, 4 * MiB);

  // Invalid pressure level throws RangeError.
  assert.throws(() => pool.onMemoryPressure('bogus'), RangeError);

  pool.destroy();
});

test('#2392 WgpuStagingPool.trimIdleSlabs direct call & post-submit flushPendingUploads trim', () => {
  const gpu = createTrackingGpuDevice({ allocateBacking: false });
  const pool = createWgpuStagingPool({
    device: gpu.device,
    maxPoolBytes: 8 * MiB,
  });

  const a = pool.acquire(2 * MiB);
  const b = pool.acquire(2 * MiB);
  pool.release(a);

  // Direct trimIdleSlabs(0) destroys idle `a` and marks active `b` for destroy-on-release.
  const res = pool.trimIdleSlabs(0);
  assert.equal(res.slabsTrimmed, 1);
  assert.equal(res.bytesReclaimed, 2 * MiB);
  assert.equal(res.activeMarkedForDestroy, 1);
  assert.equal(a.buffer.destroyed, true);
  assert.equal(b.buffer.destroyed, false);
  pool.release(b);
  assert.equal(b.buffer.destroyed, true);

  // Post-submit trim in flushPendingUploads trims idle slabs exceeding effectiveMaxPoolBytes.
  const c = pool.acquire(2 * MiB);
  pool.release(c);
  pool._effectiveMaxPoolBytes = 1 * MiB; // simulate tightened pressure budget
  const fakeHost = {
    device: gpu.device,
    _pendingEncoder: gpu.device.createCommandEncoder(),
    _hasPendingUploadCommands: true,
    _hasPendingGpuDetile: false,
    _gpuStallWarnMs: 0,
    stagingPool: null,
    _drainDeferredGpuDestroys() {},
  };
  assert.equal(pool.flushPendingUploads(fakeHost, true), true);
  assert.equal(c.buffer.destroyed, true, 'flushPendingUploads must reclaim idle slabs above effective budget');
  assert.equal(pool.idleBytes, 0);
  pool.destroy();
});

// =============================================================================
// 3. ResourceTable .destroy() hygiene & opt-in maxEagerBufferBytes lazy buffers
// =============================================================================

test('#2392 ResourceTable immediately destroys replaced & destroyed GPUBuffers and supports opt-in maxEagerBufferBytes', () => {
  const gpu = createTrackingGpuDevice({ allocateBacking: true });
  const table = new ResourceTable(gpu.device, {
    maxEagerBufferBytes: 16 * KiB,
  });
  assert.equal(table.maxEagerBufferBytes, 16 * KiB);

  // 1) Small buffer (<= 16 KiB) materializes eagerly; replacing same ID destroys old GPUBuffer immediately.
  const b1 = table.createBuffer(10, { size: 4 * KiB, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST });
  assert.equal(gpu.createdBuffers.length, 1);
  assert.equal(b1.destroyed, false);

  const b2 = table.createBuffer(10, { size: 8 * KiB, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST });
  assert.equal(b1.destroyed, true, 'replaced buffer must be .destroy()ed immediately');
  assert.equal(b1.destroyCount, 1);
  assert.equal(b2.destroyed, false);
  assert.equal(table.getStats().liveBufferBytes, 8 * KiB);

  assert.equal(table.destroyBuffer(10), true);
  assert.equal(b2.destroyed, true, 'destroyed buffer must be .destroy()ed immediately');
  assert.equal(b2.destroyCount, 1);
  assert.equal(table.getStats().liveBufferBytes, 0);

  // 2) Oversized buffer (> 16 KiB) defers GPU allocation; destroying untouched saves 100% of VRAM commit!
  const beforeCreates = gpu.createdBuffers.length;
  const lazyHandle1 = table.createBuffer(20, {
    size: 4 * MiB,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  });
  assert.equal(lazyHandle1.__deferredBuffer, true);
  assert.equal(gpu.createdBuffers.length, beforeCreates, 'lazy buffer must not call device.createBuffer eagerly');
  assert.equal(table.hasBuffer(20), true);
  assert.equal(table.getBufferMeta(20).materialized, false);
  assert.equal(table.getStats().deferredBuffersActive, 1);
  assert.equal(table.getStats().deferredBufferBytes, 4 * MiB);
  assert.equal(table.getStats().liveBufferBytes, 0);

  assert.equal(table.destroyBuffer(20), true);
  assert.equal(gpu.createdBuffers.length, beforeCreates, 'destroying untouched lazy buffer must allocate 0 GPUBuffers');
  assert.equal(table.hasBuffer(20), false);
  assert.equal(table.getStats().deferredBuffersActive, 0);
  assert.equal(table.getStats().deferredBufferBytes, 0);
  assert.equal(table.getStats().lazyBuffersDestroyedUnmaterialized, 1);
  assert.equal(table.getStats().deferredBufferBytesSaved, 4 * MiB);

  // 3) Writing to a lazy buffer materializes it transparently with 100% lossless data, and destroyBuffer frees it!
  table.createBuffer(21, {
    size: 64 * KiB,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  });
  assert.equal(gpu.createdBuffers.length, beforeCreates);
  const pattern = makePatternBytes(32 * KiB + 3, 0x44, false);
  assert.equal(table.writeBuffer(21, 0, pattern), true);
  assert.equal(gpu.createdBuffers.length, beforeCreates + 1, 'writeBuffer must materialize lazy buffer');
  assert.equal(table.getBufferMeta(21).materialized, true);
  assert.equal(table.getStats().lazyBuffersMaterialized, 1);
  const liveBuf21 = table.getBuffer(21);
  assert.equal(liveBuf21._data[0], pattern[0]);
  assert.equal(liveBuf21._data[32 * KiB + 2], pattern[32 * KiB + 2]);
  assert.equal(liveBuf21._data[32 * KiB + 3], 0x00);

  // 4) resolveSlot() also materializes a lazy buffer cleanly.
  table.createBuffer(22, { size: 32 * KiB, usage: GPU_BUFFER_USAGE.STORAGE });
  table.setSlot(0, { kind: 'buffer', handle: 22 });
  assert.equal(table.getBufferMeta(22).materialized, false);
  const resolved = table.resolveSlot(0);
  assert.ok(resolved && resolved.size === 32 * KiB);
  assert.equal(table.getBufferMeta(22).materialized, true);

  table.destroyAll();
  assert.equal(liveBuf21.destroyed, true);
  assert.equal(resolved.destroyed, true);
  assert.equal(
    gpu.destroyedBuffers.length,
    gpu.createdBuffers.length,
    'every created GPUBuffer must be destroyed with zero leaks'
  );
});

// =============================================================================
// 4. WgpuResourceOps .destroy() hygiene, shadow/meta cleanup & chunked detile upload
// =============================================================================

test('#2392 WgpuResourceOps destroys replaced/destroyed buffers, drops shadow & bindGroupMeta refs, and trims over-budget staging', () => {
  const gpu = createTrackingGpuDevice({ maxAllowedWriteBufferBytes: 4 * KiB, allocateBacking: true });
  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };

  const stagingHelper = createWgpuStagingPool({
    device: gpu.device,
    maxPoolBytes: 4 * MiB,
    maxWriteBufferChunkBytes: 4 * KiB,
  });
  const processor = new WgpuCommandProcessor(gpu.device, ctx, {
    wgpuStagingPool: stagingHelper,
    stagingPool: null,
  });

  // 1) Create buffer 1, write via handleWriteBuffer (>4 KiB -> chunked <=4 KiB!), bind in bind group, seed replay shadow.
  const create1 = makeCreateBufferPacket(1, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, 16 * KiB);
  processor._resourceOps.handleCreateBuffer(processor, create1.view, create1.payloadOffset);
  const firstBuf = processor.buffers.get(1);
  assert.ok(firstBuf && !firstBuf.destroyed);

  const payload = makePatternBytes(10 * KiB + 2, 0x6b, true);
  const writePkt = makeWriteBufferPacket(1, 0, payload, true);
  processor._resourceOps.handleWriteBuffer(
    processor,
    writePkt.view,
    writePkt.payloadOffset,
    writePkt.payloadBytes
  );
  assert.equal(gpu.writeBufferCalls.length, 3, '10 KiB + 2B at 4 KiB cap must emit 3 bounded chunks');
  assert.ok(gpu.writeBufferCalls.every((c) => c.byteLength <= 4 * KiB));
  for (let i = 0; i < payload.byteLength; i += 1) {
    assert.equal(firstBuf._data[i], payload[i], `handleWriteBuffer mismatch at ${i}`);
  }
  assert.equal(firstBuf._data[payload.byteLength], 0x00);
  assert.equal(firstBuf._data[payload.byteLength + 1], 0x00);

  // Seed replay shadow & bind group referencing buffer 1.
  if (processor.replayShadows && typeof processor.replayShadows.recordWrite === 'function') {
    processor.replayShadows.recordWrite(1, 0, new Uint8Array(1024), 16 * KiB);
    assert.ok(processor.replayShadows.has(1));
  }
  // Create a dummy render pipeline + bind group referencing buffer 1 so _bindGroupMeta tracks it.
  processor.pipelines.set(50, {
    getBindGroupLayout: () => ({ kind: 'bgl' }),
  });
  const bgPayload = new ArrayBuffer(16 + 32);
  const bgView = new DataView(bgPayload);
  bgView.setUint32(0, 100, true); // bg id
  bgView.setUint32(4, 50, true); // pipelineId
  bgView.setUint32(8, 0, true); // groupIndex
  bgView.setUint32(12, 1, true); // entryCount
  bgView.setUint32(16, 0, true); // binding 0
  bgView.setUint32(20, 0, true); // BUFFER
  bgView.setUint32(24, 1, true); // buffer id 1
  bgView.setBigUint64(32, 0n, true);
  bgView.setBigUint64(40, 256n, true);
  processor._resourceOps.handleCreateBindGroup(processor, bgView, 0, bgPayload.byteLength);
  assert.equal(processor._bindGroupMeta.get(100).entries.length, 1);
  assert.strictEqual(processor._bindGroupMeta.get(100).entries[0].resource.buffer, firstBuf);

  // 2) Replacing buffer 1 immediately destroys firstBuf, evicts its replay shadow, and clears stale _bindGroupMeta reference!
  const create1b = makeCreateBufferPacket(1, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, 8 * KiB);
  processor._resourceOps.handleCreateBuffer(processor, create1b.view, create1b.payloadOffset);
  const secondBuf = processor.buffers.get(1);
  assert.equal(firstBuf.destroyed, true, 'replaced GPUBuffer must have .destroy() called immediately');
  assert.equal(firstBuf.destroyCount, 1);
  assert.notStrictEqual(secondBuf, firstBuf);
  if (processor.replayShadows && typeof processor.replayShadows.has === 'function') {
    assert.equal(processor.replayShadows.has(1), false, 'replaced buffer shadow must be dropped immediately');
  }
  assert.equal(
    processor._bindGroupMeta.get(100).entries.length,
    0,
    'stale GPUBuffer reference in _bindGroupMeta must be released immediately on replace'
  );

  // 3) Seed an idle staging slab above tightened budget, then destroy buffer 1 via handleDestroyResource:
  //    must destroy secondBuf AND trigger idle staging slab trim!
  const idleSlab = stagingHelper.acquire(1 * MiB);
  stagingHelper.release(idleSlab);
  stagingHelper._effectiveMaxPoolBytes = 256 * KiB;
  assert.equal(idleSlab.buffer.destroyed, false);

  processor._resourceOps.handleDestroyResource(processor, 1);
  assert.equal(secondBuf.destroyed, true, 'destroyed GPUBuffer must have .destroy() called immediately');
  assert.equal(processor.buffers.has(1), false);
  assert.equal(processor._bufferMeta.has(1), false);
  assert.equal(
    idleSlab.buffer.destroyed,
    true,
    'handleDestroyResource must trigger staging trim when idle slabs exceed effective budget'
  );
  assert.equal(stagingHelper.idleBytes, 0);

  // 4) WgpuResourceOps.onMemoryPressure coordinates _stagingHelper + resourceTable + replayShadows cleanly.
  stagingHelper.onMemoryPressure('normal');
  const slabForMp = stagingHelper.acquire(512 * KiB);
  stagingHelper.release(slabForMp);
  assert.equal(slabForMp.buffer.destroyed, false);
  const mpRes = processor._resourceOps.onMemoryPressure(processor, 'critical');
  assert.equal(mpRes.level, 'critical');
  assert.ok(mpRes.slabsTrimmed >= 1);
  assert.ok(mpRes.bytesReclaimed >= 512 * KiB);
  assert.equal(slabForMp.buffer.destroyed, true);

  processor.destroy();
});

test('#2392 WgpuResourceOps.writeTiledTextureToGpu chunks large SAB tiled srcBuffer uploads <= maxWriteBufferChunkBytes', () => {
  const gpu = createTrackingGpuDevice({ maxAllowedWriteBufferBytes: 4 * KiB, allocateBacking: true });
  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };

  const stagingHelper = createWgpuStagingPool({
    device: gpu.device,
    maxWriteBufferChunkBytes: 4 * KiB,
  });
  const processor = new WgpuCommandProcessor(gpu.device, ctx, {
    wgpuStagingPool: stagingHelper,
    stagingPool: null,
  });

  // Register texture 5 and inject a mock GPU detiler that verifies srcBuffer bytes.
  const tex = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x06,
  });
  processor.textures.set(5, tex);
  processor._textureMeta.set(5, {
    texture: tex,
    width: 64,
    height: 64,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    format: 'rgba8unorm',
    dimension: '2d',
    usage: 0x06,
  });

  let capturedSrcBuffer = null;
  processor._gpuDetiler = {
    isDestroyed: false,
    canDetile: () => true,
    detileToTexture(_encoder, desc) {
      capturedSrcBuffer = desc.srcBuffer;
      return { ok: true, bytesDetiled: 16 * KiB, bytesPerRow: 256, rowsPerImage: 64 };
    },
  };

  // 12 KiB + 1 byte SAB tiled input -> must split into 4 chunked queue.writeBuffer calls <= 4 KiB!
  const tiledSab = makePatternBytes(12 * KiB + 1, 0x19, true);
  const res = processor._resourceOps.writeTiledTextureToGpu(processor, 5, tiledSab, {
    blocksX: 64,
    blocksY: 48,
    bytesPerBlock: 4,
    swizzleMode: 1,
  });

  assert.equal(res.ok, true);
  assert.equal(res.usedGpu, true);
  assert.equal(gpu.writeBufferCalls.length, 4, '12 KiB + 1B tiled src upload must split into 4 chunks <= 4 KiB');
  assert.ok(gpu.writeBufferCalls.every((c) => c.byteLength <= 4 * KiB));
  assert.ok(capturedSrcBuffer && capturedSrcBuffer._data);
  for (let i = 0; i < tiledSab.byteLength; i += 1) {
    assert.equal(capturedSrcBuffer._data[i], tiledSab[i], `tiled srcBuffer mismatch at ${i}`);
  }
  assert.equal(capturedSrcBuffer._data[tiledSab.byteLength], 0x00);
  assert.ok(stagingHelper._directWriteScratch.byteLength <= 4 * KiB);

  processor.destroy();
});

// =============================================================================
// 5. Dual classic Web Worker (importScripts) + CommonJS compatibility
// =============================================================================

test('#2392 classic Web Worker VM importScripts exposes new RAM-budget APIs identically with zero lexical leaks', () => {
  const ctx = {
    console,
    Math,
    Date,
    Number,
    BigInt,
    Uint8Array,
    Uint32Array,
    Float64Array,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Error,
    TypeError,
    RangeError,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    TextDecoder,
    setTimeout,
    clearTimeout,
  };
  ctx.globalThis = ctx;
  ctx.self = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKER_DIR, rel);
      const code = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(code, ctx, { filename: path.basename(fullPath) });
    }
  };
  vm.createContext(ctx);

  ctx.importScripts(
    './wgpu_staging_pool.js',
    './resource_table_codec.js',
    './resource_table_lru.js',
    './resource_table.js',
    './wgpu_resource_ops.js'
  );

  // Double-load idempotency.
  ctx.importScripts('./wgpu_staging_pool.js', './resource_table.js', './wgpu_resource_ops.js');

  assert.equal(ctx.PlayGta6WgpuStagingPool.LOW_RAM_WRITE_BUFFER_CHUNK_BYTES, 1 * MiB);
  assert.equal(ctx.PlayGta6ResourceTable.LOW_RAM_MAX_WRITE_CHUNK_BYTES, 1 * MiB);
  assert.equal(typeof ctx.PlayGta6WgpuStagingPool.WgpuStagingPool.prototype.trimIdleSlabs, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuStagingPool.WgpuStagingPool.prototype.onMemoryPressure, 'function');
  assert.equal(typeof ctx.PlayGta6ResourceTable.ResourceTable.prototype.onMemoryPressure, 'function');
  assert.equal(typeof ctx.PlayGta6ResourceTable.ResourceTable.prototype.materializeBuffer, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps.prototype.onMemoryPressure, 'function');
});
