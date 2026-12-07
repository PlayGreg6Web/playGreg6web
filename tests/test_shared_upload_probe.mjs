import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const probe = require('../web/workers/shared_upload_probe.js');
const { WgpuStagingPool } = require('../web/workers/wgpu_staging_pool.js');
const { ResourceTable, GPU_BUFFER_USAGE } = require('../web/workers/resource_table.js');
const { GpuStagingPool } = require('../web/workers/staging_pool.js');

function makePatternBytes(length, seed = 17, shared = false) {
  const buf = shared ? new SharedArrayBuffer(length) : new ArrayBuffer(length);
  const view = new Uint8Array(buf);
  for (let i = 0; i < length; i += 1) {
    view[i] = (i * 31 + seed + (i >>> 8)) & 0xff;
  }
  return view;
}

function createWebGpuMock({
  rejectSabWriteBuffer = false,
  rejectSabWriteTexture = false,
  crossRealmTypeError = false,
  throwNonTypeErrorWriteBuffer = false,
  throwNonTypeErrorWriteTexture = false,
  supportsRange = false,
} = {}) {
  let writeBufferAttempts = 0;
  let writeBufferSabThrows = 0;
  let writeTextureAttempts = 0;
  let writeTextureSabThrows = 0;
  const writeBufferCalls = [];
  const writeTextureCalls = [];
  let nextId = 1;

  function makeTypeError(msg) {
    if (crossRealmTypeError) {
      return vm.runInNewContext(`new TypeError(${JSON.stringify(msg)})`);
    }
    return new TypeError(msg);
  }

  function handleWriteBuffer(buffer, bufferOffset, data, dataOffset, size) {
    writeBufferAttempts += 1;
    if (throwNonTypeErrorWriteBuffer) {
      throw new RangeError('mock non-TypeError writeBuffer failure');
    }
    const isSab = probe.isSharedBufferSource(data);
    if (rejectSabWriteBuffer && isSab) {
      writeBufferSabThrows += 1;
      throw makeTypeError('mock queue.writeBuffer rejects SharedArrayBuffer');
    }
    const bytes =
      data instanceof Uint8Array
        ? data
        : ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : new Uint8Array(data);
    const start = dataOffset === undefined ? 0 : dataOffset;
    const len = size === undefined ? bytes.byteLength - start : size;
    assert.equal(bufferOffset % 4, 0, 'writeBuffer dstOffset must be 4-byte aligned');
    assert.equal(len % 4, 0, 'writeBuffer byteLength must be 4-byte aligned');
    const slice = bytes.subarray(start, start + len);
    if (buffer && buffer._data) {
      // WebGPU §19.2 copies synchronously on the content timeline before returning.
      buffer._data.set(slice, bufferOffset);
    }
    writeBufferCalls.push({
      buffer,
      bufferOffset,
      byteLength: len,
      dataOffset: start,
      isSab,
      snapshot: slice.slice(),
    });
  }

  const queue = {
    writeBuffer: supportsRange
      ? function writeBuffer5(buffer, bufferOffset, data, dataOffset, size) {
          return handleWriteBuffer(buffer, bufferOffset, data, dataOffset, size);
        }
      : function writeBuffer3(buffer, bufferOffset, data) {
          return handleWriteBuffer(buffer, bufferOffset, data, undefined, undefined);
        },
    writeTexture(dst, data, layout, size) {
      writeTextureAttempts += 1;
      if (throwNonTypeErrorWriteTexture) {
        throw new RangeError('mock non-TypeError writeTexture failure');
      }
      const isSab = probe.isSharedBufferSource(data);
      if (rejectSabWriteTexture && isSab) {
        writeTextureSabThrows += 1;
        throw makeTypeError('mock queue.writeTexture rejects SharedArrayBuffer');
      }
      const bytes =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      writeTextureCalls.push({
        texture: dst.texture,
        mipLevel: dst.mipLevel,
        origin: { x: dst.origin.x, y: dst.origin.y, z: dst.origin.z },
        layout: { ...layout },
        size: { ...size },
        isSab,
        byteLength: bytes.byteLength,
        snapshot: bytes.slice(),
      });
    },
    submit() {},
  };

  const device = {
    features: new Set(['texture-compression-bc']),
    queue,
    createBuffer(desc) {
      const id = nextId++;
      return {
        kind: 'GPUBuffer',
        id,
        size: desc.size,
        usage: desc.usage,
        _data: new Uint8Array(desc.size),
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const id = nextId++;
      return {
        kind: 'GPUTexture',
        id,
        format: desc.format,
        dimension: desc.dimension || '2d',
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        usage: desc.usage ?? 0x06,
        sampleCount: desc.sampleCount ?? 1,
        destroyed: false,
        createView() {
          return { kind: 'GPUTextureView', id };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
  };

  return {
    device,
    queue,
    writeBufferCalls,
    writeTextureCalls,
    getStats() {
      return {
        writeBufferAttempts,
        writeBufferSabThrows,
        writeTextureAttempts,
        writeTextureSabThrows,
      };
    },
  };
}

function createMockEncoder() {
  const bufferCopies = [];
  const textureCopies = [];
  return {
    bufferCopies,
    textureCopies,
    copyBufferToBuffer(srcBuffer, srcOffset, dstBuffer, dstOffset, size) {
      const slice = srcBuffer._data.subarray(srcOffset, srcOffset + size);
      if (dstBuffer && dstBuffer._data) {
        dstBuffer._data.set(slice, dstOffset);
      }
      bufferCopies.push({ srcBuffer, srcOffset, dstBuffer, dstOffset, size, snapshot: slice.slice() });
    },
    copyBufferToTexture(source, destination, copySize) {
      const rows = (source.rowsPerImage || copySize.height) * (copySize.depthOrArrayLayers || 1);
      const total = source.bytesPerRow * rows;
      const snapshot = source.buffer._data.slice(source.offset, source.offset + total);
      textureCopies.push({
        source: { ...source },
        destination: { ...destination, origin: { ...destination.origin } },
        copySize: { ...copySize },
        snapshot,
      });
    },
    finish() {
      return { kind: 'GPUCommandBuffer' };
    },
  };
}

// =============================================================================
// 1. UMD + CommonJS loading, isSharedBufferSource, and direct probe caching
// =============================================================================

test('shared_upload_probe: CommonJS & UMD classic Web Worker export and isSharedBufferSource safety', () => {
  assert.equal(typeof probe.tryWriteBufferShared, 'function');
  assert.equal(typeof probe.tryWriteTextureShared, 'function');
  assert.equal(typeof probe.isSharedBufferSource, 'function');
  assert.equal(globalThis.PlayGta6SharedUploadProbe, probe);

  const sab = new SharedArrayBuffer(16);
  const ab = new ArrayBuffer(16);
  assert.equal(probe.isSharedBufferSource(sab), true);
  assert.equal(probe.isSharedBufferSource(new Uint8Array(sab)), true);
  assert.equal(probe.isSharedBufferSource(new DataView(sab, 4, 8)), true);
  assert.equal(probe.isSharedBufferSource(ab), false);
  assert.equal(probe.isSharedBufferSource(new Uint8Array(ab)), false);
  assert.equal(probe.isSharedBufferSource(null), false);
  assert.equal(probe.isSharedBufferSource(undefined), false);
  assert.equal(probe.isSharedBufferSource(42), false);

  // Classic Web Worker UMD sandbox without SharedArrayBuffer defined
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'shared_upload_probe.js'), 'utf8');
  const sandbox = {
    self: null,
    ArrayBuffer,
    Uint8Array,
    WeakMap,
    TypeError,
    Object,
    SharedArrayBuffer: undefined,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'shared_upload_probe.js' });
  const workerProbe = sandbox.PlayGta6SharedUploadProbe;
  assert.ok(workerProbe);
  assert.equal(workerProbe.isSharedBufferSource(new Uint8Array(8)), false);
  assert.equal(workerProbe.isSharedBufferSource(new SharedArrayBuffer(8)), true);
});

test('shared_upload_probe: caches per-queue capability, skips repeat TypeError throws, rethrows non-TypeError', () => {
  const modern = createWebGpuMock({ supportsRange: true });
  const legacy = createWebGpuMock({
    rejectSabWriteBuffer: true,
    rejectSabWriteTexture: true,
    crossRealmTypeError: true,
  });
  const broken = createWebGpuMock({
    throwNonTypeErrorWriteBuffer: true,
    throwNonTypeErrorWriteTexture: true,
  });

  const dstBuf = modern.device.createBuffer({ size: 256, usage: GPU_BUFFER_USAGE.COPY_DST });
  const dstTex = modern.device.createTexture({
    size: { width: 8, height: 4, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
  });
  const sabView = makePatternBytes(64, 5, true);

  // Modern queue accepts both writeBuffer (3-arg & 5-arg) and writeTexture
  assert.equal(probe.getWriteBufferSharedSupport(modern.queue), null);
  assert.equal(probe.tryWriteBufferShared(modern.queue, dstBuf, 0, sabView), true);
  assert.equal(probe.getWriteBufferSharedSupport(modern.queue), true);
  assert.equal(probe.tryWriteBufferShared(modern.queue, dstBuf, 64, sabView, 16, 32), true);
  assert.deepEqual(dstBuf._data.subarray(64, 96), sabView.subarray(16, 48));

  assert.equal(probe.getWriteTextureSharedSupport(modern.queue), null);
  assert.equal(
    probe.tryWriteTextureShared(
      modern.queue,
      { texture: dstTex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
      sabView,
      { offset: 0, bytesPerRow: 32, rowsPerImage: 2 },
      { width: 8, height: 2, depthOrArrayLayers: 1 }
    ),
    true
  );
  assert.equal(probe.getWriteTextureSharedSupport(modern.queue), true);

  // Legacy queue rejects once with cross-realm TypeError, caches false, skips future throws
  assert.equal(probe.tryWriteBufferShared(legacy.queue, dstBuf, 0, sabView), false);
  assert.equal(probe.getWriteBufferSharedSupport(legacy.queue), false);
  assert.equal(probe.tryWriteBufferShared(legacy.queue, dstBuf, 0, sabView), false);
  assert.equal(probe.tryWriteBufferShared(legacy.queue, dstBuf, 0, sabView), false);
  assert.equal(legacy.getStats().writeBufferAttempts, 1, 'must probe legacy writeBuffer only once');
  assert.equal(legacy.getStats().writeBufferSabThrows, 1);

  const texDst = { texture: dstTex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } };
  const texLayout = { offset: 0, bytesPerRow: 32, rowsPerImage: 2 };
  const texSize = { width: 8, height: 2, depthOrArrayLayers: 1 };
  assert.equal(probe.tryWriteTextureShared(legacy.queue, texDst, sabView, texLayout, texSize), false);
  assert.equal(probe.getWriteTextureSharedSupport(legacy.queue), false);
  assert.equal(probe.tryWriteTextureShared(legacy.queue, texDst, sabView, texLayout, texSize), false);
  assert.equal(legacy.getStats().writeTextureAttempts, 1, 'must probe legacy writeTexture only once');
  assert.equal(legacy.getStats().writeTextureSabThrows, 1);

  // resetQueueSharedSupport clears cache for that queue only
  probe.resetQueueSharedSupport(legacy.queue);
  assert.equal(probe.getWriteBufferSharedSupport(legacy.queue), null);
  assert.equal(probe.getWriteTextureSharedSupport(legacy.queue), null);
  assert.equal(probe.getWriteBufferSharedSupport(modern.queue), true);

  // Non-TypeError errors must be re-thrown and NOT cached as false
  assert.throws(() => probe.tryWriteBufferShared(broken.queue, dstBuf, 0, sabView), RangeError);
  assert.equal(probe.getWriteBufferSharedSupport(broken.queue), null);
  assert.throws(
    () => probe.tryWriteTextureShared(broken.queue, texDst, sabView, texLayout, texSize),
    RangeError
  );
  assert.equal(probe.getWriteTextureSharedSupport(broken.queue), null);
});

// =============================================================================
// 2. WgpuStagingPool: unchunked + chunked writeBuffer, writeBufferRange, writeTexture
// =============================================================================

test('WgpuStagingPool: chunked & unchunked writeBuffer / writeBufferRange zero-copy SAB + tail + TypeError fallback', () => {
  // Modern queue supporting 5-arg writeBufferRange
  const modern = createWebGpuMock({ supportsRange: true });
  const pool = new WgpuStagingPool({
    device: modern.device,
    maxWriteBufferChunkBytes: 1024,
  });
  const dst = modern.device.createBuffer({ size: 8192, usage: GPU_BUFFER_USAGE.COPY_DST });

  // 2a. Chunked aligned SAB writeBuffer (3072B -> 3 x 1024B direct SAB calls, zero scratch)
  const sab3k = makePatternBytes(3072, 11, true);
  const expected3k = sab3k.slice();
  pool.writeBuffer(modern.device, dst, 0, sab3k);
  sab3k.fill(0x00); // mutate SAB immediately to verify synchronous snapshot
  assert.equal(modern.writeBufferCalls.length, 3);
  assert.ok(modern.writeBufferCalls.every((c) => c.isSab === true));
  assert.equal(pool._directWriteScratch, null, 'chunked aligned SAB writeBuffer allocates zero scratch');
  assert.deepEqual(dst._data.subarray(0, 3072), expected3k);

  // 2b. Chunked SAB writeBufferRange (2048B + 3B tail at non-zero srcByteOffset=64)
  modern.writeBufferCalls.length = 0;
  const sabRange = makePatternBytes(4096, 23, true);
  const sliceExpected = sabRange.slice(64, 64 + 2051);
  dst._data.fill(0xaa);
  pool.writeBufferRange(modern.device, dst, 128, sabRange.buffer, 64, 2051);
  assert.equal(modern.writeBufferCalls.length, 3);
  assert.equal(modern.writeBufferCalls[0].isSab, true, 'first aligned range chunk is zero-copy SAB');
  assert.equal(modern.writeBufferCalls[1].isSab, true, 'second aligned range chunk is zero-copy SAB');
  assert.equal(modern.writeBufferCalls[2].isSab, false, 'unaligned 3-byte tail uses scratch pad');
  assert.equal(modern.writeBufferCalls[2].byteLength, 4);
  assert.deepEqual(dst._data.subarray(128, 128 + 2051), sliceExpected);
  assert.equal(dst._data[128 + 2051], 0x00, 'padded tail byte must be zero');
  assert.equal(dst._data[128 + 2052], 0xaa, 'byte past aligned tail untouched');

  // 2c. Legacy SAB-rejecting queue falls back cleanly on chunked writeBuffer & writeBufferRange
  const legacy = createWebGpuMock({
    rejectSabWriteBuffer: true,
    crossRealmTypeError: true,
    supportsRange: true,
  });
  const legacyPool = new WgpuStagingPool({
    device: legacy.device,
    maxWriteBufferChunkBytes: 1024,
  });
  const legacyDst = legacy.device.createBuffer({ size: 8192, usage: GPU_BUFFER_USAGE.COPY_DST });
  const sabLegacy = makePatternBytes(2500, 37, true);
  legacyPool.writeBuffer(legacy.device, legacyDst, 0, sabLegacy);
  legacyPool.writeBufferRange(legacy.device, legacyDst, 4096, sabLegacy.buffer, 0, 2500);
  assert.equal(legacy.getStats().writeBufferSabThrows, 1, 'probed legacy queue only once across all chunks');
  assert.equal(legacyPool.getStats().sharedWriteBufferFallbackCount, 1);
  assert.ok(legacy.writeBufferCalls.every((c) => c.isSab === false));
  assert.deepEqual(legacyDst._data.subarray(0, 2500), new Uint8Array(sabLegacy));
  assert.deepEqual(legacyDst._data.subarray(4096, 4096 + 2500), new Uint8Array(sabLegacy));

  // 2d. Non-TypeError propagates from chunked writeBuffer
  const errGpu = createWebGpuMock({ throwNonTypeErrorWriteBuffer: true });
  const errPool = new WgpuStagingPool({ device: errGpu.device, maxWriteBufferChunkBytes: 1024 });
  const errDst = errGpu.device.createBuffer({ size: 4096, usage: GPU_BUFFER_USAGE.COPY_DST });
  assert.throws(() => errPool.writeBuffer(errGpu.device, errDst, 0, sabLegacy), RangeError);

  pool.destroy();
  legacyPool.destroy();
  errPool.destroy();
});

test('WgpuStagingPool.writeTexture: whole, chunked layers, and chunked strips use zero-copy SAB and fallback on TypeError', () => {
  // 1) Modern SAB-accepting queue
  const modern = createWebGpuMock();
  const pool = new WgpuStagingPool({
    device: modern.device,
    maxWriteBufferChunkBytes: 4096,
    maxDirectWriteTextureChunkBytes: 4096,
  });
  const host = {
    device: modern.device,
    stagingPool: null,
    _textureMeta: new Map(),
  };

  // Whole texture (<= 4096B): 16x16 RGBA8 = 1024B
  const texSmall = modern.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x02,
  });
  host._textureMeta.set(1, { format: 'rgba8unorm', width: 16, height: 16, depthOrArrayLayers: 1, mipLevelCount: 1, usage: 0x02, sampleCount: 1 });
  const smallSab = makePatternBytes(1024, 3, true);
  pool.writeTexture(host, texSmall, 1, smallSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 16, height: 16, depthOrArrayLayers: 1, bytesPerRow: 64, rowsPerImage: 16,
  });
  assert.equal(modern.writeTextureCalls.length, 1);
  assert.equal(modern.writeTextureCalls[0].isSab, true);
  assert.equal(pool._directWriteScratch, null);

  // Chunked array layers: 4 layers * 2048B = 8192B at 4096B cap -> 2 batches of 2 layers
  modern.writeTextureCalls.length = 0;
  const texArr = modern.device.createTexture({
    size: { width: 64, height: 8, depthOrArrayLayers: 4 },
    format: 'rgba8unorm',
    usage: 0x02,
  });
  host._textureMeta.set(2, { format: 'rgba8unorm', width: 64, height: 8, depthOrArrayLayers: 4, mipLevelCount: 1, usage: 0x02, sampleCount: 1 });
  const arrSab = makePatternBytes(8192, 9, true);
  pool.writeTexture(host, texArr, 2, arrSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 64, height: 8, depthOrArrayLayers: 4, bytesPerRow: 256, rowsPerImage: 8,
  });
  assert.equal(modern.writeTextureCalls.length, 2);
  assert.ok(modern.writeTextureCalls.every((c) => c.isSab === true));
  assert.equal(pool._directWriteScratch, null);

  // Chunked 2D strips: 256x16 RGBA8 = 16384B (1024B/row) at 4096B cap -> 4 strips of 4 rows
  modern.writeTextureCalls.length = 0;
  const texStrip = modern.device.createTexture({
    size: { width: 256, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x02,
  });
  host._textureMeta.set(3, { format: 'rgba8unorm', width: 256, height: 16, depthOrArrayLayers: 1, mipLevelCount: 1, usage: 0x02, sampleCount: 1 });
  const stripSab = makePatternBytes(16384, 15, true);
  pool.writeTexture(host, texStrip, 3, stripSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 256, height: 16, depthOrArrayLayers: 1, bytesPerRow: 1024, rowsPerImage: 16,
  });
  assert.equal(modern.writeTextureCalls.length, 4);
  assert.ok(modern.writeTextureCalls.every((c) => c.isSab === true));
  assert.equal(pool._directWriteScratch, null, 'whole + chunked layers + chunked strips allocate 0 scratch on modern queue');

  // 2) Legacy TypeError SAB-rejecting queue falls back cleanly across all 3 paths and probes only once
  const legacy = createWebGpuMock({ rejectSabWriteTexture: true, crossRealmTypeError: true });
  const legacyPool = new WgpuStagingPool({
    device: legacy.device,
    maxWriteBufferChunkBytes: 4096,
    maxDirectWriteTextureChunkBytes: 4096,
  });
  const legacyHost = { device: legacy.device, stagingPool: null, _textureMeta: host._textureMeta };
  legacyPool.writeTexture(legacyHost, texSmall, 1, smallSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 16, height: 16, depthOrArrayLayers: 1, bytesPerRow: 64, rowsPerImage: 16,
  });
  legacyPool.writeTexture(legacyHost, texArr, 2, arrSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 64, height: 8, depthOrArrayLayers: 4, bytesPerRow: 256, rowsPerImage: 8,
  });
  legacyPool.writeTexture(legacyHost, texStrip, 3, stripSab, {
    mipLevel: 0, originX: 0, originY: 0, originZ: 0,
    width: 256, height: 16, depthOrArrayLayers: 1, bytesPerRow: 1024, rowsPerImage: 16,
  });
  assert.equal(legacy.getStats().writeTextureSabThrows, 1, 'legacy writeTexture probed only once');
  assert.equal(legacy.writeTextureCalls.length, 7);
  assert.ok(legacy.writeTextureCalls.every((c) => c.isSab === false));
  const rebuilt = new Uint8Array(16384);
  for (const c of legacy.writeTextureCalls.slice(3)) {
    rebuilt.set(c.snapshot, c.origin.y * 1024);
  }
  assert.deepEqual(rebuilt, new Uint8Array(stripSab));

  // 3) Non-TypeError propagates from writeTexture
  const errGpu = createWebGpuMock({ throwNonTypeErrorWriteTexture: true });
  const errPool = new WgpuStagingPool({ device: errGpu.device });
  assert.throws(
    () =>
      errPool.writeTexture({ device: errGpu.device, stagingPool: null, _textureMeta: host._textureMeta }, texSmall, 1, smallSab, {
        mipLevel: 0, originX: 0, originY: 0, originZ: 0,
        width: 16, height: 16, depthOrArrayLayers: 1, bytesPerRow: 64, rowsPerImage: 16,
      }),
    RangeError
  );

  pool.destroy();
  legacyPool.destroy();
  errPool.destroy();
});

// =============================================================================
// 3. ResourceTable.writeBuffer: unchunked + chunked SAB direct & TypeError fallback
// =============================================================================

test('ResourceTable.writeBuffer: unchunked & chunked aligned SAB direct writes, odd-tail pad, and TypeError fallback', () => {
  const modern = createWebGpuMock();
  const table = new ResourceTable(modern.device, { maxWriteBufferChunkBytes: 1024 });
  const dst = table.createBuffer(1, { size: 8192, usage: GPU_BUFFER_USAGE.COPY_DST });

  // Unchunked aligned SAB (512B) -> zero scratch
  const sab512 = makePatternBytes(512, 41, true);
  assert.equal(table.writeBuffer(1, 0, sab512), true);
  assert.equal(modern.writeBufferCalls.length, 1);
  assert.equal(modern.writeBufferCalls[0].isSab, true);
  assert.equal(table._writeScratch, null);
  assert.deepEqual(dst._data.subarray(0, 512), new Uint8Array(sab512));

  // Chunked aligned SAB (3072B at 1024B cap) -> 3 zero-copy SAB writes, still zero scratch
  modern.writeBufferCalls.length = 0;
  const sab3k = makePatternBytes(3072, 53, true);
  assert.equal(table.writeBuffer(1, 512, sab3k), true);
  assert.equal(modern.writeBufferCalls.length, 3);
  assert.ok(modern.writeBufferCalls.every((c) => c.isSab === true));
  assert.equal(table._writeScratch, null);
  assert.deepEqual(dst._data.subarray(512, 512 + 3072), new Uint8Array(sab3k));

  // Chunked SAB with non-4-byte tail (2051B) -> first 2 chunks zero-copy SAB, tail padded via scratch
  modern.writeBufferCalls.length = 0;
  const sabOdd = makePatternBytes(2051, 67, true);
  dst._data.fill(0xdd, 4096);
  assert.equal(table.writeBuffer(1, 4096, sabOdd), true);
  assert.equal(modern.writeBufferCalls.length, 3);
  assert.equal(modern.writeBufferCalls[0].isSab, true);
  assert.equal(modern.writeBufferCalls[1].isSab, true);
  assert.equal(modern.writeBufferCalls[2].isSab, false);
  assert.equal(modern.writeBufferCalls[2].byteLength, 4);
  assert.deepEqual(dst._data.subarray(4096, 4096 + 2051), new Uint8Array(sabOdd));
  assert.equal(dst._data[4096 + 2051], 0x00);
  assert.equal(dst._data[4096 + 2052], 0xdd);

  // Legacy TypeError queue probes once and falls back to scratch
  const legacy = createWebGpuMock({ rejectSabWriteBuffer: true, crossRealmTypeError: true });
  const legacyTable = new ResourceTable(legacy.device, { maxWriteBufferChunkBytes: 1024 });
  const legacyDst = legacyTable.createBuffer(2, { size: 4096, usage: GPU_BUFFER_USAGE.COPY_DST });
  assert.equal(legacyTable.writeBuffer(2, 0, sab512), true);
  assert.equal(legacyTable.writeBuffer(2, 512, sab3k), true);
  assert.equal(legacy.getStats().writeBufferSabThrows, 1, 'legacy ResourceTable probes SAB once');
  assert.ok(legacy.writeBufferCalls.every((c) => c.isSab === false));
  assert.deepEqual(legacyDst._data.subarray(0, 512), new Uint8Array(sab512));
  assert.deepEqual(legacyDst._data.subarray(512, 512 + 3072), new Uint8Array(sab3k));

  // Non-TypeError propagates
  const errGpu = createWebGpuMock({ throwNonTypeErrorWriteBuffer: true });
  const errTable = new ResourceTable(errGpu.device, { maxWriteBufferChunkBytes: 1024 });
  errTable.createBuffer(3, { size: 4096, usage: GPU_BUFFER_USAGE.COPY_DST });
  assert.throws(() => errTable.writeBuffer(3, 0, sab512), RangeError);
});

// =============================================================================
// 4. GpuStagingPool: stageBufferUpload & stageTextureUpload zero-copy SAB & fallback
// =============================================================================

test('GpuStagingPool: stageBufferUpload & stageTextureUpload achieve sabCopyCount===0 on SAB-accepting queue and fallback on TypeError', () => {
  // 4a. Modern SAB-accepting queue
  const modern = createWebGpuMock();
  const pool = new GpuStagingPool({
    device: modern.device,
    chunkSize: 4096,
    maxPoolBytes: 65536,
    maxWriteChunkBytes: 1024,
    framesInFlight: 2,
  });
  const encoder = createMockEncoder();
  const dstBuf = modern.device.createBuffer({ size: 8192, usage: GPU_BUFFER_USAGE.COPY_DST });
  const dstTex = modern.device.createTexture({
    size: { width: 64, height: 8, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
  });

  pool.beginFrame(0);

  // Unchunked aligned SAB buffer (256B)
  const sabBufSmall = makePatternBytes(256, 7, true);
  pool.stageBufferUpload(encoder, dstBuf, 0, sabBufSmall);
  assert.deepEqual(dstBuf._data.subarray(0, 256), new Uint8Array(sabBufSmall));

  // Chunked aligned SAB buffer (3072B at 1024B cap)
  const sabBufBig = makePatternBytes(3072, 13, true);
  pool.stageBufferUpload(encoder, dstBuf, 512, sabBufBig);
  assert.deepEqual(dstBuf._data.subarray(512, 512 + 3072), new Uint8Array(sabBufBig));

  // Unchunked 256B-aligned SAB texture (256B * 2 rows = 512B)
  const sabTexSmall = makePatternBytes(512, 29, true);
  pool.stageTextureUpload(encoder, dstTex, sabTexSmall, {
    width: 64, height: 2, bytesPerRow: 256,
  });

  // Chunked 256B-aligned SAB texture (256B * 8 rows = 2048B at 1024B cap)
  const sabTexBig = makePatternBytes(2048, 31, true);
  pool.stageTextureUpload(encoder, dstTex, sabTexBig, {
    width: 64, height: 8, bytesPerRow: 256,
  });

  assert.equal(pool.getStats().sabCopyCount, 0, 'aligned SAB buffer & texture staging achieves sabCopyCount === 0');
  assert.equal(pool._uploadScratch, null, 'zero CPU upload scratch allocated for aligned SAB uploads');
  assert.ok(modern.writeBufferCalls.every((c) => c.isSab === true));
  assert.deepEqual(encoder.textureCopies[0].snapshot, new Uint8Array(sabTexSmall));
  assert.deepEqual(encoder.textureCopies[1].snapshot, new Uint8Array(sabTexBig));

  // Non-4B tail buffer & unaligned-row texture still pad cleanly via scratch
  const sabOdd = makePatternBytes(1027, 43, true);
  pool.stageBufferUpload(encoder, dstBuf, 4096, sabOdd);
  assert.deepEqual(dstBuf._data.subarray(4096, 4096 + 1027), new Uint8Array(sabOdd));
  assert.equal(dstBuf._data[4096 + 1027], 0);
  assert.equal(pool.getStats().sabCopyCount, 1);
  assert.equal(pool.getStats().alignPadCount, 1);

  const sabTexUnaligned = makePatternBytes(16 * 2, 59, true);
  pool.stageTextureUpload(encoder, dstTex, sabTexUnaligned, {
    width: 4, height: 2, bytesPerRow: 16,
  });
  assert.equal(pool.getStats().sabCopyCount, 2);
  assert.equal(encoder.textureCopies[2].snapshot[0], sabTexUnaligned[0]);
  assert.equal(encoder.textureCopies[2].snapshot[16], 0);

  pool.endFrame();
  pool.destroy();

  // 4b. Strict TypeError SAB-rejecting queue falls back cleanly & caches false
  const legacy = createWebGpuMock({ rejectSabWriteBuffer: true, crossRealmTypeError: true });
  const legacyPool = new GpuStagingPool({
    device: legacy.device,
    chunkSize: 4096,
    maxPoolBytes: 65536,
    maxWriteChunkBytes: 1024,
    framesInFlight: 2,
  });
  const legacyEnc = createMockEncoder();
  const legacyDst = legacy.device.createBuffer({ size: 8192, usage: GPU_BUFFER_USAGE.COPY_DST });

  legacyPool.beginFrame(0);
  legacyPool.stageBufferUpload(legacyEnc, legacyDst, 0, sabBufSmall);
  legacyPool.stageBufferUpload(legacyEnc, legacyDst, 512, sabBufBig);
  legacyPool.stageTextureUpload(legacyEnc, dstTex, sabTexSmall, { width: 64, height: 2, bytesPerRow: 256 });
  legacyPool.stageTextureUpload(legacyEnc, dstTex, sabTexBig, { width: 64, height: 8, bytesPerRow: 256 });
  assert.equal(legacy.getStats().writeBufferSabThrows, 1, 'legacy GpuStagingPool probes SAB only once');
  assert.equal(legacyPool.getStats().sabCopyCount, 4);
  assert.ok(legacy.writeBufferCalls.every((c) => c.isSab === false));
  assert.deepEqual(legacyDst._data.subarray(0, 256), new Uint8Array(sabBufSmall));
  assert.deepEqual(legacyDst._data.subarray(512, 512 + 3072), new Uint8Array(sabBufBig));
  legacyPool.endFrame();
  legacyPool.destroy();

  // 4c. Non-TypeError propagates from stageBufferUpload & stageTextureUpload
  const errGpu = createWebGpuMock({ throwNonTypeErrorWriteBuffer: true });
  const errPool = new GpuStagingPool({ device: errGpu.device, chunkSize: 4096, maxPoolBytes: 16384 });
  errPool.beginFrame(0);
  assert.throws(() => errPool.stageBufferUpload(legacyEnc, legacyDst, 0, sabBufSmall), RangeError);
  assert.throws(
    () => errPool.stageTextureUpload(legacyEnc, dstTex, sabTexSmall, { width: 64, height: 2, bytesPerRow: 256 }),
    RangeError
  );
  errPool.destroy();
});

// =============================================================================
// 5. Classic Web Worker inline fallback (when shared_upload_probe.js is NOT preloaded)
// =============================================================================

test('classic Web Worker inline WeakMap fallback works when shared_upload_probe.js is not preloaded', () => {
  const sandbox = {
    self: null,
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    DataView,
    Map,
    Set,
    WeakMap,
    Math,
    Number,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Promise,
    performance: { now: () => 0 },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;

  // Load sibling prerequisites for resource_table.js, plus all 3 modules WITHOUT shared_upload_probe.js
  for (const name of [
    'resource_table_codec.js',
    'resource_table_lru.js',
    'resource_table.js',
    'wgpu_staging_pool.js',
    'staging_pool.js',
  ]) {
    const code = fs.readFileSync(path.join(WORKERS_DIR, name), 'utf8');
    vm.runInNewContext(code, sandbox, { filename: name });
  }

  assert.equal(sandbox.PlayGta6SharedUploadProbe, undefined, 'probe module intentionally not preloaded');

  const modern = createWebGpuMock();
  const legacy = createWebGpuMock({ rejectSabWriteBuffer: true, rejectSabWriteTexture: true });
  const sab = makePatternBytes(256, 71, true);

  // WgpuStagingPool inline fallback
  const wPoolModern = new sandbox.PlayGta6WgpuStagingPool.WgpuStagingPool({ device: modern.device });
  const dst1 = modern.device.createBuffer({ size: 512, usage: GPU_BUFFER_USAGE.COPY_DST });
  wPoolModern.writeBuffer(modern.device, dst1, 0, sab);
  assert.equal(modern.writeBufferCalls[0].isSab, true);
  assert.equal(wPoolModern._directWriteScratch, null);

  const wPoolLegacy = new sandbox.PlayGta6WgpuStagingPool.WgpuStagingPool({ device: legacy.device });
  const dst2 = legacy.device.createBuffer({ size: 512, usage: GPU_BUFFER_USAGE.COPY_DST });
  wPoolLegacy.writeBuffer(legacy.device, dst2, 0, sab);
  wPoolLegacy.writeBuffer(legacy.device, dst2, 256, sab);
  assert.equal(legacy.getStats().writeBufferSabThrows, 1);

  // ResourceTable inline fallback
  const rt = new sandbox.PlayGta6ResourceTable.ResourceTable(modern.device);
  rt.createBuffer(1, { size: 512, usage: GPU_BUFFER_USAGE.COPY_DST });
  assert.equal(rt.writeBuffer(1, 0, sab), true);
  assert.equal(rt._writeScratch, null);

  // GpuStagingPool inline fallback
  const sp = new sandbox.PlayGta6StagingPool.GpuStagingPool({
    device: modern.device,
    chunkSize: 4096,
    maxPoolBytes: 16384,
  });
  const enc = createMockEncoder();
  sp.beginFrame(0);
  sp.stageBufferUpload(enc, dst1, 0, sab);
  assert.equal(sp.getStats().sabCopyCount, 0);
  sp.destroy();
  wPoolModern.destroy();
  wPoolLegacy.destroy();
});
